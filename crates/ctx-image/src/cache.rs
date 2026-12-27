//! The engine-binary cache: engine CLIs are fetched host-side from their
//! official release channels, verified against the channel's checksum
//! source, and published under `<state>/image/bin/<engine>/<version>/`
//! for read-only mounting into sandboxes. Each engine's channel is one
//! [`Source`]: where the checksum and artifacts come from, and how each
//! file comes out of its download. A source publishes the binary under
//! the engine's name and may publish companion files beside it.
//!
//! Writes are atomic: every download lands in a temp file inside the
//! version directory, the sidecar record is written first, and the rename
//! that publishes the binary comes last. An entry is valid iff the
//! record names exactly the companions the engine's channel publishes,
//! and the binary and every companion exist with the recorded sizes.
//! Concurrent fetchers (the daemon, `ctx stdio` children, the `ctx image
//! fetch` CLI) share the same protocol: the first rename wins, a fetcher
//! finding a complete entry succeeds as a no-op, and a corrupt or stale
//! entry is replaced through the same temp-and-rename path, so the
//! binary is never absent from a directory a live sandbox has mounted.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::io;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tokio::io::AsyncWriteExt;

use crate::config::EngineConfig;
use ctx_sandbox::valid_name;
use ctx_wire::wire::ErrorCode;

/// The built-in claude binary pin, bumped with ctx releases;
/// `[engines.claude] version` overrides it.
pub const CLAUDE_PIN: &str = "2.1.358";

/// The built-in codex binary pin, bumped with ctx releases;
/// `[engines.codex] version` overrides it.
pub const CODEX_PIN: &str = "0.180.0";

/// The built-in opencode binary pin, bumped with ctx releases;
/// `[engines.opencode] version` overrides it.
pub const OPENCODE_PIN: &str = "2.6.7";

/// The built-in grok binary pin, bumped with ctx releases;
/// `[engines.grok] version` overrides it, though an overridden version
/// fails checksum verification until `GROK_SHA256` is re-pinned.
pub const GROK_PIN: &str = "1.0.116";

/// The pinned grok binary's sha256, recorded beside the pin at bump
/// time; grok's channel publishes no checksum of its own.
const GROK_SHA256: &str = "96b7d436d7405eb8b4da5ad5fd9f97c900b8d63175682aa41db119a5ec1c29c0";

/// The built-in antigravity binary pin, bumped with ctx releases. It is
/// the only version that can be fetched: the channel names a release by
/// version and execution id and publishes no checksum for an older one,
/// so `[engines.antigravity] version` with any other value is refused.
pub const ANTIGRAVITY_PIN: &str = "1.6.4";

/// The build the pinned antigravity version is published under, part of
/// its download path.
const ANTIGRAVITY_EXECUTION_ID: &str = "4620199824064512";

/// The sha256 of the pinned antigravity archive, recorded beside the pin
/// at bump time.
const ANTIGRAVITY_SHA256: &str = "67034c90fbd89a50bf474a1031c2aef8a4af9233ee9bab085a103636cd417ff0";

/// claude's official release channel.
const CLAUDE_BASE_URL: &str = "https://downloads.claude.ai/claude-code-releases";

/// codex's official release channel: the GitHub API host carrying
/// `openai/codex` release metadata and asset digests.
const CODEX_BASE_URL: &str = "https://api.github.com";

/// The codex release asset holding the linux binary.
const CODEX_ASSET: &str = "codex-x86_64-unknown-linux-musl.tar.gz";

/// The codex tarball's single entry, published as `codex`.
const CODEX_ENTRY: &str = "codex-x86_64-unknown-linux-musl";

/// The codex release asset holding the code-mode host, which codex
/// resolves beside its own binary; code-mode-only models fail closed
/// without it.
const CODEX_HOST_ASSET: &str = "codex-code-mode-host-x86_64-unknown-linux-musl.tar.gz";

/// The code-mode host tarball's single entry.
const CODEX_HOST_ENTRY: &str = "codex-code-mode-host-x86_64-unknown-linux-musl";

/// The code-mode host's published name, the one codex looks up.
const CODEX_HOST_NAME: &str = "codex-code-mode-host";

/// opencode's official release channel: the GitHub API host carrying
/// `anomalyco/opencode` release metadata and asset digests.
const OPENCODE_BASE_URL: &str = "https://api.github.com";

/// The opencode release asset holding the linux binary.
const OPENCODE_ASSET: &str = "opencode-linux-x64.tar.gz";

/// The opencode tarball's single entry, already named `opencode`.
const OPENCODE_ENTRY: &str = "opencode";

/// grok's official release channel.
const GROK_BASE_URL: &str = "https://x.ai/cli";

/// antigravity's official release channel.
const ANTIGRAVITY_BASE_URL: &str =
    "https://storage.googleapis.com/antigravity-public/antigravity-cli";

/// The antigravity release asset holding the linux binary.
const ANTIGRAVITY_ASSET: &str = "cli_linux_x64.tar.gz";

/// The antigravity tarball's single entry, already named `antigravity`.
const ANTIGRAVITY_ENTRY: &str = "antigravity";

/// The User-Agent on every channel request; the GitHub API rejects
/// requests without one.
const USER_AGENT: &str = concat!("ctx/", env!("CARGO_PKG_VERSION"));

/// Installs the process-level rustls crypto provider reqwest's TLS stack
/// requires; the client is built with no provider of its own.
pub fn ensure_tls_provider() {
    static INSTALL: std::sync::Once = std::sync::Once::new();
    INSTALL.call_once(|| {
        let _ = rustls::crypto::ring::default_provider().install_default();
    });
}

/// The cache root, relative to the state directory: inside the image
/// build context, excluded from build-context assembly.
const BIN_DIR: &str = "image/bin";

/// The sidecar record's file name inside a version directory.
const RECORD_FILE: &str = "meta.json";

/// A download's connect deadline.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// A download's end-to-end deadline, sized for a few-hundred-MiB binary.
const TOTAL_TIMEOUT: Duration = Duration::from_mins(10);

/// How many downloaded bytes between progress reports.
const PROGRESS_STEP: u64 = 64 * 1024 * 1024;

/// The resolved binary pin per engine: the built-in pins, overridden by
/// each engine's configured `version`.
pub fn resolved_pins(engines: &BTreeMap<String, EngineConfig>) -> BTreeMap<String, String> {
    let mut pins: BTreeMap<String, String> = [
        ("claude".to_owned(), CLAUDE_PIN.to_owned()),
        ("codex".to_owned(), CODEX_PIN.to_owned()),
        ("opencode".to_owned(), OPENCODE_PIN.to_owned()),
        ("grok".to_owned(), GROK_PIN.to_owned()),
        ("antigravity".to_owned(), ANTIGRAVITY_PIN.to_owned()),
    ]
    .into();
    for (engine, config) in engines {
        if let Some(version) = &config.version {
            pins.insert(engine.clone(), version.clone());
        }
    }
    pins
}

/// A fetch request naming no resolvable (engine, version) target.
#[derive(Debug, thiserror::Error)]
pub enum TargetError {
    #[error("version requires engine")]
    VersionWithoutEngine,
    #[error("no pinned version for engine {engine}")]
    NoPin { engine: String },
}

/// Resolves a fetch request to the (engine, version) set it covers: the
/// named engine at the named or pinned version, or every pinned engine.
///
/// # Errors
///
/// Returns [`TargetError::VersionWithoutEngine`] for a version with no
/// engine, and [`TargetError::NoPin`] for an engine with neither a named
/// version nor a pin.
pub fn fetch_targets(
    pins: &BTreeMap<String, String>,
    engine: Option<&str>,
    version: Option<&str>,
) -> Result<Vec<(String, String)>, TargetError> {
    match (engine, version) {
        (None, Some(_)) => Err(TargetError::VersionWithoutEngine),
        (None, None) => Ok(pins
            .iter()
            .map(|(engine, version)| (engine.clone(), version.clone()))
            .collect()),
        (Some(engine), version) => {
            let Some(version) = version
                .map(str::to_owned)
                .or_else(|| pins.get(engine).cloned())
            else {
                return Err(TargetError::NoPin {
                    engine: engine.to_owned(),
                });
            };
            Ok(vec![(engine.to_owned(), version)])
        }
    }
}

/// One version's cache directory, the sandbox's read-only
/// `/ctx/engine-bin/<engine>` mount source.
pub fn version_dir(state_dir: &Path, engine: &str, version: &str) -> PathBuf {
    state_dir.join(BIN_DIR).join(engine).join(version)
}

/// A failure to fetch or verify an engine binary.
#[derive(Debug, thiserror::Error)]
pub enum FetchError {
    #[error("no binary channel for engine {engine}")]
    UnknownEngine { engine: String },
    #[error("invalid version {version:?}")]
    InvalidVersion { version: String },
    #[error(
        "engine {engine} {version} cannot be verified: only the pinned version {pinned} can be"
    )]
    Unverifiable {
        engine: String,
        version: String,
        pinned: String,
    },
    #[error("engine {engine} has no release {version}")]
    VersionNotFound { engine: String, version: String },
    #[error("release {version} of engine {engine} has no asset {asset}")]
    AssetNotFound {
        engine: String,
        version: String,
        asset: String,
    },
    #[error("manifest fetch failed for {url}: {detail}")]
    Manifest { url: String, detail: String },
    #[error("download into {} failed: {detail}", path.display())]
    Download { path: PathBuf, detail: String },
    #[error(
        "checksum mismatch for {}: channel says {expected}, downloaded {actual}",
        path.display()
    )]
    Checksum {
        path: PathBuf,
        expected: String,
        actual: String,
    },
    #[error("unpacking {} failed: {detail}", path.display())]
    Archive { path: PathBuf, detail: String },
    #[error("io error at {}", path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
}

impl FetchError {
    /// The wire error code this failure maps onto.
    pub fn wire_code(&self) -> ErrorCode {
        match self {
            Self::UnknownEngine { .. }
            | Self::InvalidVersion { .. }
            | Self::Unverifiable { .. } => ErrorCode::Invalid,
            Self::VersionNotFound { .. } | Self::AssetNotFound { .. } => ErrorCode::NotFound,
            Self::Manifest { .. }
            | Self::Download { .. }
            | Self::Checksum { .. }
            | Self::Archive { .. }
            | Self::Io { .. } => ErrorCode::Engine,
        }
    }
}

fn io_err(path: &Path, source: io::Error) -> FetchError {
    FetchError::Io {
        path: path.to_owned(),
        source,
    }
}

/// The sidecar record published alongside a cached binary. An entry is
/// valid iff this record lists exactly the companions the engine's
/// channel publishes, and the binary and every companion exist with
/// their recorded sizes.
#[derive(Debug, Serialize, Deserialize)]
struct Record {
    version: String,
    size: u64,
    checksum: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    companions: Vec<CompanionRecord>,
}

/// One companion file's entry in the sidecar record.
#[derive(Debug, Serialize, Deserialize)]
struct CompanionRecord {
    name: String,
    size: u64,
    checksum: String,
}

/// One engine's release channel: where its pinned binary and checksum
/// come from, and the shape each release artifact arrives in.
enum Source {
    /// claude's channel: `<base>/<version>/manifest.json` carries the
    /// linux-x64 checksum and `<base>/<version>/linux-x64/claude` is the
    /// bare binary.
    Claude { base_url: String },
    /// codex's channel: the GitHub release tagged `rust-v<version>`
    /// carries the linux-musl tarball asset, the code-mode host tarball
    /// asset published beside the binary, and their sha256 digests.
    Codex { base_url: String },
    /// opencode's channel: the GitHub release tagged `v<version>`
    /// carries the linux-x64 tarball asset and its sha256 digest.
    Opencode { base_url: String },
    /// grok's channel: `<base>/grok-<version>-linux-x86_64` is the bare
    /// binary. The channel publishes no checksum, so the sha256 pinned
    /// beside the version pin verifies the download.
    Grok { base_url: String, checksum: String },
    /// antigravity's channel:
    /// `<base>/<version>-<execution id>/linux-x64/cli_linux_x64.tar.gz`
    /// is the gzipped tarball holding the binary. The channel publishes
    /// a checksum for its latest version alone, so the execution id and
    /// the sha256 pinned beside the version are the only release it
    /// serves.
    Antigravity {
        base_url: String,
        version: String,
        execution_id: String,
        checksum: String,
    },
}

impl Source {
    fn set_base_url(&mut self, base_url: &str) {
        match self {
            Self::Claude { base_url: base }
            | Self::Codex { base_url: base }
            | Self::Opencode { base_url: base }
            | Self::Grok { base_url: base, .. }
            | Self::Antigravity { base_url: base, .. } => {
                base_url.clone_into(base);
            }
        }
    }

    /// The companion names this channel publishes beside the binary. A
    /// valid entry's record lists exactly these.
    fn companions(&self) -> &'static [&'static str] {
        match self {
            Self::Claude { .. }
            | Self::Opencode { .. }
            | Self::Grok { .. }
            | Self::Antigravity { .. } => &[],
            Self::Codex { .. } => &[CODEX_HOST_NAME],
        }
    }

    /// The one version this channel can verify, where it is bound to one.
    fn only_version(&self) -> Option<&str> {
        match self {
            Self::Antigravity { version, .. } => Some(version),
            Self::Claude { .. }
            | Self::Codex { .. }
            | Self::Opencode { .. }
            | Self::Grok { .. } => None,
        }
    }

    /// Resolves one version's release: the binary artifact and any
    /// companion artifacts, each with its download URL, the checksum the
    /// channel promises for it, and its layout.
    async fn resolve(
        &self,
        client: &reqwest::Client,
        engine: &str,
        version: &str,
    ) -> Result<Release, FetchError> {
        match self {
            Self::Claude { base_url } => {
                let checksum = fetch_claude_checksum(client, base_url, engine, version).await?;
                Ok(Release {
                    binary: Artifact {
                        url: format!("{base_url}/{version}/linux-x64/{engine}"),
                        checksum,
                        layout: Layout::Binary,
                        missing_release: None,
                    },
                    companions: Vec::new(),
                })
            }
            Self::Codex { base_url } => {
                fetch_codex_release(client, base_url, engine, version).await
            }
            Self::Opencode { base_url } => {
                fetch_opencode_release(client, base_url, engine, version).await
            }
            Self::Grok { base_url, checksum } => Ok(Release {
                binary: Artifact {
                    url: format!("{base_url}/{engine}-{version}-linux-x86_64"),
                    checksum: checksum.clone(),
                    layout: Layout::Binary,
                    missing_release: Some(MissingRelease {
                        engine: engine.to_owned(),
                        version: version.to_owned(),
                    }),
                },
                companions: Vec::new(),
            }),
            Self::Antigravity {
                base_url,
                version,
                execution_id,
                checksum,
            } => Ok(Release {
                binary: Artifact {
                    url: format!(
                        "{base_url}/{version}-{execution_id}/linux-x64/{ANTIGRAVITY_ASSET}"
                    ),
                    checksum: checksum.clone(),
                    layout: Layout::TarGz {
                        entry: ANTIGRAVITY_ENTRY,
                    },
                    missing_release: Some(MissingRelease {
                        engine: engine.to_owned(),
                        version: version.clone(),
                    }),
                },
                companions: Vec::new(),
            }),
        }
    }
}

/// One version's resolved release: the binary, published under the
/// engine's name, and the companions published beside it.
struct Release {
    binary: Artifact,
    companions: Vec<Companion>,
}

/// A companion file published in the version directory next to the
/// binary, under `name`.
struct Companion {
    name: &'static str,
    artifact: Artifact,
}

/// One resolved release artifact.
struct Artifact {
    /// The download URL.
    url: String,
    /// The sha256 hex digest the channel promises for the download.
    checksum: String,
    /// How the file comes out of the download.
    layout: Layout,
    /// The release a 404 on the download reports missing. Set by a
    /// channel that resolves releases without contacting the origin,
    /// where the download is the first request that can discover the
    /// version has no release.
    missing_release: Option<MissingRelease>,
}

/// The (engine, version) release a download 404 reports missing.
struct MissingRelease {
    engine: String,
    version: String,
}

/// The shape a release artifact arrives in.
enum Layout {
    /// The artifact is the file itself.
    Binary,
    /// A gzipped tarball whose single `entry` is the file.
    TarGz { entry: &'static str },
}

/// The engine-binary cache under one state directory.
pub struct BinaryCache {
    state_dir: PathBuf,
    /// Release channel per engine.
    sources: BTreeMap<String, Source>,
}

impl BinaryCache {
    /// A cache rooted at the given state directory, with the built-in
    /// release channels.
    pub fn new(state_dir: impl Into<PathBuf>) -> Self {
        Self {
            state_dir: state_dir.into(),
            sources: [
                (
                    "claude".to_owned(),
                    Source::Claude {
                        base_url: CLAUDE_BASE_URL.to_owned(),
                    },
                ),
                (
                    "codex".to_owned(),
                    Source::Codex {
                        base_url: CODEX_BASE_URL.to_owned(),
                    },
                ),
                (
                    "opencode".to_owned(),
                    Source::Opencode {
                        base_url: OPENCODE_BASE_URL.to_owned(),
                    },
                ),
                (
                    "grok".to_owned(),
                    Source::Grok {
                        base_url: GROK_BASE_URL.to_owned(),
                        checksum: GROK_SHA256.to_owned(),
                    },
                ),
                (
                    "antigravity".to_owned(),
                    Source::Antigravity {
                        base_url: ANTIGRAVITY_BASE_URL.to_owned(),
                        version: ANTIGRAVITY_PIN.to_owned(),
                        execution_id: ANTIGRAVITY_EXECUTION_ID.to_owned(),
                        checksum: ANTIGRAVITY_SHA256.to_owned(),
                    },
                ),
            ]
            .into(),
        }
    }

    /// Overrides an engine's release-channel base URL.
    #[doc(hidden)]
    #[must_use]
    pub fn with_base_url(mut self, engine: &str, base_url: &str) -> Self {
        self.sources
            .get_mut(engine)
            .expect("the engine should have a built-in channel")
            .set_base_url(base_url);
        self
    }

    /// Overrides an engine's pinned checksum; the grok and antigravity
    /// channels pin one.
    #[doc(hidden)]
    #[must_use]
    pub fn with_checksum(mut self, engine: &str, checksum: &str) -> Self {
        let pinned = match self.sources.get_mut(engine) {
            Some(Source::Grok { checksum, .. } | Source::Antigravity { checksum, .. }) => {
                Some(checksum)
            }
            _ => None,
        }
        .expect("the engine's channel should pin a checksum");
        checksum.clone_into(pinned);
        self
    }

    /// One version's cache directory.
    pub fn version_dir(&self, engine: &str, version: &str) -> PathBuf {
        version_dir(&self.state_dir, engine, version)
    }

    /// The cached binary's path inside its version directory.
    pub fn binary_path(&self, engine: &str, version: &str) -> PathBuf {
        self.version_dir(engine, version).join(engine)
    }

    /// Whether the cache holds a valid entry: a sidecar naming exactly
    /// the companions the engine's channel publishes, and the binary and
    /// every companion present at their recorded sizes. An engine with no
    /// channel has no valid entry. Checksums are verified on fetch only;
    /// a published entry is never modified.
    pub async fn valid(&self, engine: &str, version: &str) -> bool {
        if !valid_name(engine) || !valid_name(version) {
            return false;
        }
        let Some(source) = self.sources.get(engine) else {
            return false;
        };
        let dir = self.version_dir(engine, version);
        let Ok(data) = tokio::fs::read(dir.join(RECORD_FILE)).await else {
            return false;
        };
        let Ok(record) = serde_json::from_slice::<Record>(&data) else {
            return false;
        };
        if record.version != version {
            return false;
        }
        let recorded: BTreeSet<&str> = record
            .companions
            .iter()
            .map(|companion| companion.name.as_str())
            .collect();
        if recorded != source.companions().iter().copied().collect() {
            return false;
        }
        if !file_has_size(&self.binary_path(engine, version), record.size).await {
            return false;
        }
        for companion in &record.companions {
            if !file_has_size(&dir.join(&companion.name), companion.size).await {
                return false;
            }
        }
        true
    }

    /// Ensures the version is cached: a complete entry succeeds as a
    /// no-op; anything else is downloaded from the engine's release
    /// channel, checksum-verified against its checksum source, and
    /// published atomically. Returns the version directory. `progress`
    /// receives human-readable fetch progress lines.
    ///
    /// # Errors
    ///
    /// Returns [`FetchError::UnknownEngine`] for an engine with no
    /// release channel, [`FetchError::Unverifiable`] for a version the
    /// channel has no checksum for, [`FetchError::VersionNotFound`] for a
    /// version with no upstream release, [`FetchError::AssetNotFound`] for a
    /// release lacking one of its linux assets, and download, checksum,
    /// and io errors otherwise.
    pub async fn ensure(
        &self,
        engine: &str,
        version: &str,
        mut progress: impl FnMut(String),
    ) -> Result<PathBuf, FetchError> {
        if !valid_name(engine) || !self.sources.contains_key(engine) {
            return Err(FetchError::UnknownEngine {
                engine: engine.to_owned(),
            });
        }
        if !valid_name(version) {
            return Err(FetchError::InvalidVersion {
                version: version.to_owned(),
            });
        }
        let source = &self.sources[engine];
        if let Some(pinned) = source.only_version()
            && pinned != version
        {
            return Err(FetchError::Unverifiable {
                engine: engine.to_owned(),
                version: version.to_owned(),
                pinned: pinned.to_owned(),
            });
        }
        let dir = self.version_dir(engine, version);
        if self.valid(engine, version).await {
            return Ok(dir);
        }
        let binary = self.binary_path(engine, version);
        if any_exists(
            std::iter::once(binary.clone())
                .chain(source.companions().iter().map(|name| dir.join(name))),
        )
        .await
        {
            progress(format!(
                "replacing corrupt cache entry at {}",
                dir.display()
            ));
        }
        tokio::fs::create_dir_all(&dir)
            .await
            .map_err(|e| io_err(&dir, e))?;

        ensure_tls_provider();
        let client = reqwest::Client::builder()
            .user_agent(USER_AGENT)
            .connect_timeout(CONNECT_TIMEOUT)
            .timeout(TOTAL_TIMEOUT)
            .build()
            .map_err(|e| FetchError::Download {
                path: dir.clone(),
                detail: format!("http client failed: {e}"),
            })?;

        let release = source.resolve(&client, engine, version).await?;

        // Every file is downloaded, verified, and staged before anything
        // is published; a failure on any of them discards the whole batch.
        let label = format!("{engine} {version}");
        let binary_file = stage_verified(
            &client,
            &release.binary,
            engine,
            &dir,
            &label,
            &mut progress,
        )
        .await?;
        let mut companion_files = Vec::with_capacity(release.companions.len());
        for companion in &release.companions {
            let label = format!("{engine} {version} {}", companion.name);
            let file = stage_verified(
                &client,
                &companion.artifact,
                companion.name,
                &dir,
                &label,
                &mut progress,
            )
            .await;
            match file {
                Ok(file) => companion_files.push(file),
                Err(e) => {
                    discard(&binary_file, &companion_files).await;
                    return Err(e);
                }
            }
        }
        if let Err(e) = publish(
            &dir,
            &binary,
            version,
            &release,
            &binary_file,
            &companion_files,
        )
        .await
        {
            discard(&binary_file, &companion_files).await;
            return Err(e);
        }
        let total = binary_file.size + companion_files.iter().map(|file| file.size).sum::<u64>();
        progress(format!("fetched {engine} {version} ({total} bytes)"));
        Ok(dir)
    }
}

/// Whether `path` is a regular file of exactly `size` bytes.
async fn file_has_size(path: &Path, size: u64) -> bool {
    tokio::fs::metadata(path)
        .await
        .is_ok_and(|meta| meta.is_file() && meta.len() == size)
}

/// Whether any of the paths exists.
async fn any_exists(paths: impl Iterator<Item = PathBuf>) -> bool {
    for path in paths {
        if tokio::fs::try_exists(&path).await.unwrap_or(false) {
            return true;
        }
    }
    false
}

/// A verified file staged in the version directory, waiting for the
/// rename that publishes it.
struct StagedFile {
    temp: PathBuf,
    size: u64,
}

/// Removes staged files that will not be published.
async fn discard(binary: &StagedFile, companions: &[StagedFile]) {
    for file in std::iter::once(binary).chain(companions) {
        let _ = tokio::fs::remove_file(&file.temp).await;
    }
}

/// Publishes the staged files: the sidecar record goes first, then the
/// renames that publish the companions (staged in the release's order),
/// and the binary's rename last. Validity requires all of them, so a
/// crash anywhere in between leaves the entry invalid, never
/// half-published.
async fn publish(
    dir: &Path,
    binary: &Path,
    version: &str,
    release: &Release,
    binary_file: &StagedFile,
    companion_files: &[StagedFile],
) -> Result<(), FetchError> {
    let record = Record {
        version: version.to_owned(),
        size: binary_file.size,
        checksum: release.binary.checksum.clone(),
        companions: companion_files
            .iter()
            .zip(&release.companions)
            .map(|(file, companion)| CompanionRecord {
                name: companion.name.to_owned(),
                size: file.size,
                checksum: companion.artifact.checksum.clone(),
            })
            .collect(),
    };
    let record_bytes = serde_json::to_vec(&record).map_err(|e| FetchError::Download {
        path: dir.to_owned(),
        detail: format!("sidecar record failed to serialize: {e}"),
    })?;
    let record_temp = dir.join(format!(".{RECORD_FILE}.tmp-{}", random_suffix()));
    let renames = async {
        tokio::fs::write(&record_temp, &record_bytes)
            .await
            .map_err(|e| io_err(&record_temp, e))?;
        tokio::fs::rename(&record_temp, dir.join(RECORD_FILE))
            .await
            .map_err(|e| io_err(dir, e))?;
        for (file, companion) in companion_files.iter().zip(&record.companions) {
            let target = dir.join(&companion.name);
            tokio::fs::rename(&file.temp, &target)
                .await
                .map_err(|e| io_err(&target, e))?;
        }
        tokio::fs::rename(&binary_file.temp, binary)
            .await
            .map_err(|e| io_err(binary, e))
    };
    let result = renames.await;
    if result.is_err() {
        let _ = tokio::fs::remove_file(&record_temp).await;
    }
    result
}

/// Downloads the artifact into the version directory, verifies it, and
/// stages the file it holds under a temp name; the download temp is
/// removed on every path and the staged temp on failure. `label` names
/// the file in progress lines.
async fn stage_verified(
    client: &reqwest::Client,
    artifact: &Artifact,
    name: &str,
    dir: &Path,
    label: &str,
    progress: &mut impl FnMut(String),
) -> Result<StagedFile, FetchError> {
    progress(format!("fetching {label} from {}", artifact.url));
    let temp = dir.join(format!(".{name}.tmp-{}", random_suffix()));
    let download = download_verified(client, artifact, &temp, &mut |bytes| {
        progress(format!("fetching {label}: {bytes} bytes so far"));
    })
    .await;
    let downloaded = match download {
        Ok(size) => size,
        Err(e) => {
            let _ = tokio::fs::remove_file(&temp).await;
            return Err(e);
        }
    };
    let (temp, size) = stage(&artifact.layout, name, dir, temp, downloaded).await?;
    Ok(StagedFile { temp, size })
}

/// Reads claude's release manifest and returns the linux-x64 checksum.
async fn fetch_claude_checksum(
    client: &reqwest::Client,
    base: &str,
    engine: &str,
    version: &str,
) -> Result<String, FetchError> {
    let url = format!("{base}/{version}/manifest.json");
    let manifest_err = |detail: String| FetchError::Manifest {
        url: url.clone(),
        detail,
    };
    let response = client
        .get(&url)
        .send()
        .await
        .map_err(|e| manifest_err(e.to_string()))?;
    if response.status() == reqwest::StatusCode::NOT_FOUND {
        return Err(FetchError::VersionNotFound {
            engine: engine.to_owned(),
            version: version.to_owned(),
        });
    }
    if !response.status().is_success() {
        return Err(manifest_err(format!("status {}", response.status())));
    }
    let body = response
        .bytes()
        .await
        .map_err(|e| manifest_err(e.to_string()))?;
    let manifest: serde_json::Value =
        serde_json::from_slice(&body).map_err(|e| manifest_err(e.to_string()))?;
    manifest
        .get("platforms")
        .and_then(|p| p.get("linux-x64"))
        .and_then(|p| p.get("checksum"))
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| manifest_err("no platforms[\"linux-x64\"].checksum".to_owned()))
}

/// Resolves codex's release from the GitHub API: the release tagged
/// `rust-v<version>`, its linux-musl tarball asset, the code-mode host
/// tarball asset, and their sha256 digests.
async fn fetch_codex_release(
    client: &reqwest::Client,
    base: &str,
    engine: &str,
    version: &str,
) -> Result<Release, FetchError> {
    let url = format!("{base}/repos/openai/codex/releases/tags/rust-v{version}");
    let release = fetch_github_release(client, &url, engine, version).await?;
    Ok(Release {
        binary: github_asset(&release, &url, engine, version, CODEX_ASSET, CODEX_ENTRY)?,
        companions: vec![Companion {
            name: CODEX_HOST_NAME,
            artifact: github_asset(
                &release,
                &url,
                engine,
                version,
                CODEX_HOST_ASSET,
                CODEX_HOST_ENTRY,
            )?,
        }],
    })
}

/// Resolves opencode's release from the GitHub API: the release tagged
/// `v<version>`, its linux-x64 tarball asset, and that asset's sha256
/// digest.
async fn fetch_opencode_release(
    client: &reqwest::Client,
    base: &str,
    engine: &str,
    version: &str,
) -> Result<Release, FetchError> {
    let url = format!("{base}/repos/anomalyco/opencode/releases/tags/v{version}");
    let release = fetch_github_release(client, &url, engine, version).await?;
    Ok(Release {
        binary: github_asset(
            &release,
            &url,
            engine,
            version,
            OPENCODE_ASSET,
            OPENCODE_ENTRY,
        )?,
        companions: Vec::new(),
    })
}

/// Reads the release the GitHub API `url` names by tag.
async fn fetch_github_release(
    client: &reqwest::Client,
    url: &str,
    engine: &str,
    version: &str,
) -> Result<serde_json::Value, FetchError> {
    let manifest_err = |detail: String| FetchError::Manifest {
        url: url.to_owned(),
        detail,
    };
    let response = client
        .get(url)
        .header(reqwest::header::ACCEPT, "application/vnd.github+json")
        .header("X-GitHub-Api-Version", "2022-11-28")
        .send()
        .await
        .map_err(|e| manifest_err(e.to_string()))?;
    if response.status() == reqwest::StatusCode::NOT_FOUND {
        return Err(FetchError::VersionNotFound {
            engine: engine.to_owned(),
            version: version.to_owned(),
        });
    }
    if !response.status().is_success() {
        return Err(manifest_err(format!("status {}", response.status())));
    }
    let body = response
        .bytes()
        .await
        .map_err(|e| manifest_err(e.to_string()))?;
    serde_json::from_slice(&body).map_err(|e| manifest_err(e.to_string()))
}

/// Resolves the `asset_name` tarball asset of a GitHub release read from
/// `url`, with the sha256 digest the API reports for it.
fn github_asset(
    release: &serde_json::Value,
    url: &str,
    engine: &str,
    version: &str,
    asset_name: &str,
    entry: &'static str,
) -> Result<Artifact, FetchError> {
    let manifest_err = |detail: String| FetchError::Manifest {
        url: url.to_owned(),
        detail,
    };
    let Some(asset) = release
        .get("assets")
        .and_then(serde_json::Value::as_array)
        .into_iter()
        .flatten()
        .find(|asset| asset.get("name").and_then(serde_json::Value::as_str) == Some(asset_name))
    else {
        return Err(FetchError::AssetNotFound {
            engine: engine.to_owned(),
            version: version.to_owned(),
            asset: asset_name.to_owned(),
        });
    };
    let digest = asset
        .get("digest")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| manifest_err(format!("no digest on {asset_name}")))?;
    let checksum = digest
        .strip_prefix("sha256:")
        .ok_or_else(|| manifest_err(format!("digest {digest:?} is not sha256")))?;
    let download = asset
        .get("browser_download_url")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| manifest_err(format!("no browser_download_url on {asset_name}")))?;
    Ok(Artifact {
        url: download.to_owned(),
        checksum: checksum.to_owned(),
        layout: Layout::TarGz { entry },
        missing_release: None,
    })
}

/// Turns the verified download at `temp` into the file staged for
/// publication under `name`, per the artifact's layout, returning the
/// staged path and the file's size. `temp` is consumed either way.
async fn stage(
    layout: &Layout,
    name: &str,
    dir: &Path,
    temp: PathBuf,
    downloaded: u64,
) -> Result<(PathBuf, u64), FetchError> {
    match layout {
        Layout::Binary => Ok((temp, downloaded)),
        Layout::TarGz { entry } => {
            let out = dir.join(format!(".{name}.tmp-{}", random_suffix()));
            let unpack = {
                let archive = temp.clone();
                let out = out.clone();
                let entry = *entry;
                tokio::task::spawn_blocking(move || extract_tar_gz(&archive, entry, &out))
            }
            .await
            .unwrap_or_else(|e| {
                Err(FetchError::Archive {
                    path: temp.clone(),
                    detail: format!("unpack task failed: {e}"),
                })
            });
            let _ = tokio::fs::remove_file(&temp).await;
            match unpack {
                Ok(size) => Ok((out, size)),
                Err(e) => {
                    let _ = tokio::fs::remove_file(&out).await;
                    Err(e)
                }
            }
        }
    }
}

/// Extracts the tarball's single expected `entry` to `out` (mode 0755),
/// returning its size; any other archive shape is rejected.
fn extract_tar_gz(archive: &Path, entry_name: &str, out: &Path) -> Result<u64, FetchError> {
    let archive_err = |detail: String| FetchError::Archive {
        path: archive.to_owned(),
        detail,
    };
    let file = std::fs::File::open(archive).map_err(|e| io_err(archive, e))?;
    let mut tar = tar::Archive::new(flate2::read::GzDecoder::new(file));
    let mut entries = tar.entries().map_err(|e| archive_err(e.to_string()))?;
    let mut entry = entries
        .next()
        .ok_or_else(|| archive_err("empty archive".to_owned()))?
        .map_err(|e| archive_err(e.to_string()))?;
    let path = entry.path().map_err(|e| archive_err(e.to_string()))?;
    if &*path != Path::new(entry_name) || !entry.header().entry_type().is_file() {
        return Err(archive_err(format!(
            "expected the single entry {entry_name}, found {}",
            path.display()
        )));
    }
    let mut file = std::fs::File::create(out).map_err(|e| io_err(out, e))?;
    let size = std::io::copy(&mut entry, &mut file).map_err(|e| archive_err(e.to_string()))?;
    // The published record promises the bytes behind the size guard, so
    // they must be durable before either rename.
    file.sync_data().map_err(|e| io_err(out, e))?;
    drop(file);
    if entries.next().is_some() {
        return Err(archive_err(format!(
            "more than the single entry {entry_name}"
        )));
    }
    std::fs::set_permissions(out, std::fs::Permissions::from_mode(0o755))
        .map_err(|e| io_err(out, e))?;
    Ok(size)
}

/// Streams the artifact into `temp` (mode 0755), hashing as it goes, and
/// returns its size once the digest matches the artifact's checksum.
async fn download_verified(
    client: &reqwest::Client,
    artifact: &Artifact,
    temp: &Path,
    progress: &mut impl FnMut(u64),
) -> Result<u64, FetchError> {
    let download_err = |detail: String| FetchError::Download {
        path: temp.to_owned(),
        detail,
    };
    let mut response = client
        .get(&artifact.url)
        .send()
        .await
        .map_err(|e| download_err(e.to_string()))?;
    if response.status() == reqwest::StatusCode::NOT_FOUND
        && let Some(missing) = &artifact.missing_release
    {
        return Err(FetchError::VersionNotFound {
            engine: missing.engine.clone(),
            version: missing.version.clone(),
        });
    }
    if !response.status().is_success() {
        return Err(download_err(format!("status {}", response.status())));
    }
    let mut file = tokio::fs::File::create(temp)
        .await
        .map_err(|e| io_err(temp, e))?;
    let mut digest = ring::digest::Context::new(&ring::digest::SHA256);
    let mut size: u64 = 0;
    let mut next_report = PROGRESS_STEP;
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|e| download_err(e.to_string()))?
    {
        digest.update(&chunk);
        size += chunk.len() as u64;
        file.write_all(&chunk).await.map_err(|e| io_err(temp, e))?;
        if size >= next_report {
            progress(size);
            next_report += PROGRESS_STEP;
        }
    }
    // The last write still runs in the background, and only a flush
    // reports that it failed.
    file.flush().await.map_err(|e| io_err(temp, e))?;
    // The published record promises the bytes behind the size guard, so
    // they must be durable before either rename.
    file.sync_data().await.map_err(|e| io_err(temp, e))?;
    drop(file);
    let actual = hex(digest.finish().as_ref());
    if !actual.eq_ignore_ascii_case(&artifact.checksum) {
        return Err(FetchError::Checksum {
            path: temp.to_owned(),
            expected: artifact.checksum.clone(),
            actual,
        });
    }
    tokio::fs::set_permissions(temp, std::fs::Permissions::from_mode(0o755))
        .await
        .map_err(|e| io_err(temp, e))?;
    Ok(size)
}

fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn random_suffix() -> String {
    let mut bytes = [0u8; 8];
    getrandom::fill(&mut bytes).expect("the OS randomness source should be available");
    hex(&bytes)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::Path;

    use super::{
        ANTIGRAVITY_PIN, CLAUDE_PIN, CODEX_PIN, FetchError, GROK_PIN, OPENCODE_PIN, TargetError,
        fetch_targets, resolved_pins, version_dir,
    };
    use crate::config::EngineConfig;
    use ctx_wire::wire::ErrorCode;

    #[test]
    fn a_configured_version_overrides_the_builtin_pin() {
        let engines = BTreeMap::from([
            (
                "claude".to_owned(),
                EngineConfig {
                    default_model: Some("opus".to_owned()),
                    version: Some("9.9.9".to_owned()),
                    ..EngineConfig::default()
                },
            ),
            (
                "codex".to_owned(),
                EngineConfig {
                    default_model: Some("gpt-5.5".to_owned()),
                    version: None,
                    ..EngineConfig::default()
                },
            ),
        ]);
        let pins = resolved_pins(&engines);
        assert_eq!(pins.get("claude").map(String::as_str), Some("9.9.9"));
        assert_eq!(pins.get("codex").map(String::as_str), Some(CODEX_PIN));
    }

    #[test]
    fn an_empty_config_resolves_the_builtin_pins() {
        let pins = resolved_pins(&BTreeMap::new());
        assert_eq!(pins.len(), 5);
        assert_eq!(pins.get("claude").map(String::as_str), Some(CLAUDE_PIN));
        assert_eq!(pins.get("codex").map(String::as_str), Some(CODEX_PIN));
        assert_eq!(pins.get("opencode").map(String::as_str), Some(OPENCODE_PIN));
        assert_eq!(pins.get("grok").map(String::as_str), Some(GROK_PIN));
        assert_eq!(
            pins.get("antigravity").map(String::as_str),
            Some(ANTIGRAVITY_PIN)
        );
    }

    #[test]
    fn fetch_targets_cover_every_pin_or_the_named_engine() {
        let pins = BTreeMap::from([("claude".to_owned(), "1.0.0".to_owned())]);
        assert_eq!(
            fetch_targets(&pins, None, None).ok(),
            Some(vec![("claude".to_owned(), "1.0.0".to_owned())])
        );
        assert_eq!(
            fetch_targets(&pins, Some("claude"), Some("2.0.0")).ok(),
            Some(vec![("claude".to_owned(), "2.0.0".to_owned())])
        );
        assert_eq!(
            fetch_targets(&pins, Some("claude"), None).ok(),
            Some(vec![("claude".to_owned(), "1.0.0".to_owned())])
        );
        assert!(matches!(
            fetch_targets(&pins, None, Some("2.0.0")),
            Err(TargetError::VersionWithoutEngine)
        ));
        assert!(matches!(
            fetch_targets(&pins, Some("codex"), None),
            Err(TargetError::NoPin { .. })
        ));
    }

    #[test]
    fn version_dirs_live_under_the_image_build_context() {
        assert_eq!(
            version_dir(Path::new("/state"), "claude", "2.1.201"),
            Path::new("/state/image/bin/claude/2.1.201")
        );
    }

    #[test]
    fn fetch_errors_map_onto_the_closed_code_set() {
        let unknown = FetchError::UnknownEngine {
            engine: "nope".to_owned(),
        };
        assert_eq!(unknown.wire_code(), ErrorCode::Invalid);
        let unverifiable = FetchError::Unverifiable {
            engine: "antigravity".to_owned(),
            version: "0.0.0".to_owned(),
            pinned: ANTIGRAVITY_PIN.to_owned(),
        };
        assert_eq!(unverifiable.wire_code(), ErrorCode::Invalid);
        let missing = FetchError::VersionNotFound {
            engine: "claude".to_owned(),
            version: "0.0.0".to_owned(),
        };
        assert_eq!(missing.wire_code(), ErrorCode::NotFound);
        let missing_asset = FetchError::AssetNotFound {
            engine: "codex".to_owned(),
            version: "0.0.0".to_owned(),
            asset: "codex-x86_64-unknown-linux-musl.tar.gz".to_owned(),
        };
        assert_eq!(missing_asset.wire_code(), ErrorCode::NotFound);
        let failed = FetchError::Download {
            path: "/state/image/bin/claude/2.1.201".into(),
            detail: "offline".to_owned(),
        };
        assert_eq!(failed.wire_code(), ErrorCode::Engine);
    }
}
