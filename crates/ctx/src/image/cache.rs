//! The engine-binary cache: engine CLIs are fetched host-side from their
//! official release channels, verified against the channel's manifest
//! checksum, and published under `<state>/image/bin/<engine>/<version>/`
//! for read-only mounting into sandboxes.
//!
//! Writes are atomic: the download lands in a temp file inside the
//! version directory, the sidecar record is written first, and the rename
//! that publishes the binary comes last. An entry is valid iff both files
//! exist and the binary's size matches the record. Concurrent fetchers
//! (the daemon, `ctx stdio` children, the `ctx image fetch` CLI) share
//! the same protocol: the first rename wins, a fetcher finding a complete
//! entry succeeds as a no-op, and a corrupt entry is replaced through the
//! same temp-and-rename path, so the binary is never absent from a
//! directory a live sandbox has mounted.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tokio::io::AsyncWriteExt;

use crate::config::EngineConfig;
use crate::store::valid_name;
use crate::wire::ErrorCode;

/// The built-in claude binary pin, bumped with ctx releases;
/// `[engines.claude] version` overrides it.
pub const CLAUDE_PIN: &str = "2.1.201";

/// claude's official release channel.
const CLAUDE_BASE_URL: &str = "https://downloads.claude.ai/claude-code-releases";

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
    let mut pins: BTreeMap<String, String> = [("claude".to_owned(), CLAUDE_PIN.to_owned())].into();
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
    #[error("engine {engine} has no release {version} (no upstream manifest)")]
    VersionNotFound { engine: String, version: String },
    #[error("manifest fetch failed for {url}: {detail}")]
    Manifest { url: String, detail: String },
    #[error("download into {} failed: {detail}", path.display())]
    Download { path: PathBuf, detail: String },
    #[error(
        "checksum mismatch for {}: manifest says {expected}, downloaded {actual}",
        path.display()
    )]
    Checksum {
        path: PathBuf,
        expected: String,
        actual: String,
    },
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
            Self::UnknownEngine { .. } | Self::InvalidVersion { .. } => ErrorCode::Invalid,
            Self::VersionNotFound { .. } => ErrorCode::NotFound,
            Self::Manifest { .. }
            | Self::Download { .. }
            | Self::Checksum { .. }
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
/// valid iff the binary and this record both exist and the binary's size
/// matches `size`.
#[derive(Debug, Serialize, Deserialize)]
struct Record {
    version: String,
    size: u64,
    checksum: String,
}

/// The engine-binary cache under one state directory.
pub struct BinaryCache {
    state_dir: PathBuf,
    /// Release-channel base URL per engine.
    sources: BTreeMap<String, String>,
}

impl BinaryCache {
    /// A cache rooted at the given state directory, with the built-in
    /// release channels.
    pub fn new(state_dir: impl Into<PathBuf>) -> Self {
        Self {
            state_dir: state_dir.into(),
            sources: [("claude".to_owned(), CLAUDE_BASE_URL.to_owned())].into(),
        }
    }

    /// Overrides an engine's release-channel base URL.
    #[doc(hidden)]
    #[must_use]
    pub fn with_base_url(mut self, engine: &str, base_url: &str) -> Self {
        self.sources.insert(engine.to_owned(), base_url.to_owned());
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

    /// Whether the cache holds a valid entry: binary and sidecar both
    /// present, and the binary's size matching the record. Checksums are
    /// verified on fetch only; a published entry is never modified.
    pub async fn valid(&self, engine: &str, version: &str) -> bool {
        if !valid_name(engine) || !valid_name(version) {
            return false;
        }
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
        tokio::fs::metadata(self.binary_path(engine, version))
            .await
            .is_ok_and(|meta| meta.is_file() && meta.len() == record.size)
    }

    /// Ensures the version is cached: a complete entry succeeds as a
    /// no-op; anything else is downloaded from the engine's release
    /// channel, checksum-verified against its manifest, and published
    /// atomically. Returns the version directory. `progress` receives
    /// human-readable fetch progress lines.
    ///
    /// # Errors
    ///
    /// Returns [`FetchError::UnknownEngine`] for an engine with no
    /// release channel, [`FetchError::VersionNotFound`] for a version
    /// with no upstream manifest, and download, checksum, and io errors
    /// otherwise.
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
        let dir = self.version_dir(engine, version);
        if self.valid(engine, version).await {
            return Ok(dir);
        }
        let binary = self.binary_path(engine, version);
        if tokio::fs::try_exists(&binary).await.unwrap_or(false) {
            progress(format!(
                "replacing corrupt cache entry at {}",
                binary.display()
            ));
        }
        tokio::fs::create_dir_all(&dir)
            .await
            .map_err(|e| io_err(&dir, e))?;

        crate::harness::ensure_tls_provider();
        let client = reqwest::Client::builder()
            .connect_timeout(CONNECT_TIMEOUT)
            .timeout(TOTAL_TIMEOUT)
            .build()
            .map_err(|e| FetchError::Download {
                path: dir.clone(),
                detail: format!("http client failed: {e}"),
            })?;

        let base = &self.sources[engine];
        let checksum = fetch_checksum(&client, base, engine, version).await?;
        let url = format!("{base}/{version}/linux-x64/{engine}");
        progress(format!("fetching {engine} {version} from {url}"));

        let temp = dir.join(format!(".{engine}.tmp-{}", random_suffix()));
        let download = download_verified(&client, &url, &temp, &checksum, &mut |bytes| {
            progress(format!("fetching {engine} {version}: {bytes} bytes so far"));
        })
        .await;
        let size = match download {
            Ok(size) => size,
            Err(e) => {
                let _ = tokio::fs::remove_file(&temp).await;
                return Err(e);
            }
        };

        // The sidecar goes first, then the rename that publishes the
        // binary; validity requires both, so a crash between the two
        // leaves the entry invalid, never half-published.
        let record = Record {
            version: version.to_owned(),
            size,
            checksum,
        };
        let record_temp = dir.join(format!(".{RECORD_FILE}.tmp-{}", random_suffix()));
        let publish = async {
            let record_bytes = serde_json::to_vec(&record).map_err(|e| FetchError::Download {
                path: dir.clone(),
                detail: format!("sidecar record failed to serialize: {e}"),
            })?;
            tokio::fs::write(&record_temp, &record_bytes)
                .await
                .map_err(|e| io_err(&record_temp, e))?;
            tokio::fs::rename(&record_temp, dir.join(RECORD_FILE))
                .await
                .map_err(|e| io_err(&dir, e))?;
            tokio::fs::rename(&temp, &binary)
                .await
                .map_err(|e| io_err(&binary, e))
        };
        if let Err(e) = publish.await {
            let _ = tokio::fs::remove_file(&record_temp).await;
            let _ = tokio::fs::remove_file(&temp).await;
            return Err(e);
        }
        progress(format!("fetched {engine} {version} ({size} bytes)"));
        Ok(dir)
    }
}

/// Reads the release manifest and returns the linux-x64 checksum.
async fn fetch_checksum(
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

/// Streams the binary into `temp` (mode 0755), hashing as it goes, and
/// returns its size once the digest matches `expected`.
async fn download_verified(
    client: &reqwest::Client,
    url: &str,
    temp: &Path,
    expected: &str,
    progress: &mut impl FnMut(u64),
) -> Result<u64, FetchError> {
    let download_err = |detail: String| FetchError::Download {
        path: temp.to_owned(),
        detail,
    };
    let mut response = client
        .get(url)
        .send()
        .await
        .map_err(|e| download_err(e.to_string()))?;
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
    // The published record promises the bytes behind the size guard, so
    // they must be durable before either rename.
    file.sync_data().await.map_err(|e| io_err(temp, e))?;
    drop(file);
    let actual = hex(digest.finish().as_ref());
    if !actual.eq_ignore_ascii_case(expected) {
        return Err(FetchError::Checksum {
            path: temp.to_owned(),
            expected: expected.to_owned(),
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

    use super::{CLAUDE_PIN, FetchError, TargetError, fetch_targets, resolved_pins, version_dir};
    use crate::config::EngineConfig;
    use crate::wire::ErrorCode;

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
        assert_eq!(pins.get("codex"), None);
    }

    #[test]
    fn an_empty_config_resolves_the_builtin_pins() {
        let pins = resolved_pins(&BTreeMap::new());
        assert_eq!(pins.len(), 1);
        assert_eq!(pins.get("claude").map(String::as_str), Some(CLAUDE_PIN));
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
        let missing = FetchError::VersionNotFound {
            engine: "claude".to_owned(),
            version: "0.0.0".to_owned(),
        };
        assert_eq!(missing.wire_code(), ErrorCode::NotFound);
        let failed = FetchError::Download {
            path: "/state/image/bin/claude/2.1.201".into(),
            detail: "offline".to_owned(),
        };
        assert_eq!(failed.wire_code(), ErrorCode::Engine);
    }
}
