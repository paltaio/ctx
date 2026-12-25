//! The sandbox image: builds the canonical Dockerfile through the Docker
//! Engine API from an in-process tar context, and inspects the local tag
//! for presence and its build label. The image is the environment only;
//! engine binaries live in the [`cache`] and mount at run time.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use bollard::Docker;
use bollard::query_parameters::BuildImageOptionsBuilder;
use futures_util::StreamExt;

pub mod cache;
pub mod config;

/// The tag the sandbox image builds as unless overridden.
pub const DEFAULT_TAG: &str = "ctx-sandbox:latest";

/// The build context directory a build uses unless overridden.
pub const DEFAULT_CONTEXT: &str = "image";

/// The shim binary path a build uses unless overridden.
pub const DEFAULT_SHIM: &str = "target/x86_64-unknown-linux-musl/release/ctx-shim";

/// The image label carrying the environment build version.
pub const VERSION_LABEL: &str = "ctx.image.version";

/// The environment version this binary expects; a present image whose
/// label differs is stale and should be rebuilt.
pub const EXPECTED_VERSION: &str = "8";

/// The name the injected shim binary gets inside the build context.
pub const SHIM_ENTRY: &str = "ctx-shim";

/// The image's `PATH`, which an exec inherits unless its env sets one.
pub const SANDBOX_PATH: &str =
    "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/ctx/bin";

/// The image directory holding the command-guard `rm`, a symlink to the
/// shim; a guarded exec puts it first on `PATH`, and the image's
/// `/etc/profile.d/ctx-guard.sh` puts it back first in a login shell.
pub const GUARD_DIR: &str = "/usr/local/lib/ctx/guard";

/// The first image label whose login shells keep the command-guard `rm`
/// first on `PATH`.
pub const GUARD_SINCE_VERSION: u32 = 8;

/// The engine-binary cache directory inside a state-dir build context,
/// excluded from context assembly.
const CACHE_ENTRY: &str = "bin";

/// Maximum silence between build-progress items before the build is
/// aborted.
const BUILD_IDLE_TIMEOUT: Duration = Duration::from_mins(5);

/// A failure while building or inspecting the sandbox image.
#[derive(Debug, thiserror::Error)]
pub enum ImageError {
    #[error(
        "shim binary not found at {path}; build it with \
         `cargo build -p ctx-shim --release --target x86_64-unknown-linux-musl`"
    )]
    ShimMissing { path: PathBuf },
    #[error("assembling the build context")]
    Context(#[source] std::io::Error),
    #[error("context assembly task failed")]
    ContextTask(#[from] tokio::task::JoinError),
    #[error("image build failed: {message}")]
    Build { message: String },
    #[error("image build stalled: no progress for {0:?}")]
    BuildStalled(Duration),
    #[error("docker engine api error")]
    Api(#[from] bollard::errors::Error),
}

/// What one image build needs: the tag to produce, the directory holding
/// the Dockerfile, and the shim binary to inject into the context.
#[derive(Debug, Clone)]
pub struct BuildRequest {
    pub tag: String,
    pub context_dir: PathBuf,
    pub shim: PathBuf,
}

impl Default for BuildRequest {
    fn default() -> Self {
        Self {
            tag: DEFAULT_TAG.to_owned(),
            context_dir: PathBuf::from(DEFAULT_CONTEXT),
            shim: PathBuf::from(DEFAULT_SHIM),
        }
    }
}

/// What `image.status` reports about the local tag.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StatusReport {
    pub present: bool,
    pub id: Option<String>,
    /// The `ctx.image.version` label value.
    pub label: Option<String>,
    /// Present but labeled something other than [`EXPECTED_VERSION`].
    pub stale: bool,
}

impl StatusReport {
    /// Whether the image is present but unlabeled or labeled older than
    /// [`GUARD_SINCE_VERSION`]: its sandboxes have no command-guard `rm`,
    /// or one that a login shell misses.
    pub fn lacks_guard(&self) -> bool {
        let guarded = self
            .label
            .as_deref()
            .and_then(|label| label.parse::<u32>().ok())
            .is_some_and(|version| version >= GUARD_SINCE_VERSION);
        self.present && !guarded
    }
}

/// Builds and inspects the sandbox image through the Docker Engine API.
pub struct ImageBuilder {
    docker: Docker,
}

impl ImageBuilder {
    /// Connects to the daemon `DOCKER_HOST` names, or the default local
    /// socket when the variable is unset.
    ///
    /// # Errors
    ///
    /// Returns an error when the endpoint cannot be parsed.
    pub fn connect() -> Result<Self, ImageError> {
        Ok(Self {
            docker: Docker::connect_with_defaults()?,
        })
    }

    /// Connects to the daemon at the given endpoint (`unix://`,
    /// `tcp://`, ...).
    ///
    /// # Errors
    ///
    /// Returns an error when the endpoint cannot be parsed.
    pub fn connect_host(host: &str) -> Result<Self, ImageError> {
        Ok(Self {
            docker: Docker::connect_with_host(host)?,
        })
    }

    /// Builds the image, feeding each daemon progress line (without its
    /// trailing newline) to `progress`.
    ///
    /// # Errors
    ///
    /// Returns an error when the shim binary is missing, the context
    /// cannot be read, or the daemon reports a build failure.
    pub async fn build(
        &self,
        request: &BuildRequest,
        progress: impl FnMut(&str),
    ) -> Result<(), ImageError> {
        let context_dir = request.context_dir.clone();
        let shim = request.shim.clone();
        let context =
            tokio::task::spawn_blocking(move || build_context(&context_dir, &shim)).await??;

        let options = BuildImageOptionsBuilder::default().t(&request.tag).build();
        let stream =
            self.docker
                .build_image(options, None, Some(bollard::body_full(context.into())));
        drain_build_stream(stream, BUILD_IDLE_TIMEOUT, progress).await
    }

    /// Inspects the local tag.
    ///
    /// # Errors
    ///
    /// Returns an error when the daemon cannot be queried; an absent tag
    /// is a `present: false` report, not an error.
    pub async fn status(&self, tag: &str) -> Result<StatusReport, ImageError> {
        match self.docker.inspect_image(tag).await {
            Ok(inspect) => {
                let mut labels = inspect.config.and_then(|config| config.labels);
                let label = labels
                    .as_mut()
                    .and_then(|labels| labels.remove(VERSION_LABEL));
                Ok(StatusReport {
                    present: true,
                    id: inspect.id,
                    stale: label.as_deref() != Some(EXPECTED_VERSION),
                    label,
                })
            }
            Err(bollard::errors::Error::DockerResponseServerError {
                status_code: 404, ..
            }) => Ok(StatusReport {
                present: false,
                id: None,
                label: None,
                stale: false,
            }),
            Err(err) => Err(err.into()),
        }
    }
}

/// Consumes a Docker build progress stream, feeding each daemon line to
/// `progress`, and aborts if the daemon falls silent for longer than
/// `idle` between items. bollard's client timeout covers response headers
/// only, not the body stream, so this idle bound is what keeps a stalled
/// build from hanging the caller forever.
async fn drain_build_stream(
    stream: impl futures_util::Stream<Item = Result<bollard::models::BuildInfo, bollard::errors::Error>>,
    idle: Duration,
    mut progress: impl FnMut(&str),
) -> Result<(), ImageError> {
    tokio::pin!(stream);
    while let Some(item) = tokio::time::timeout(idle, stream.next())
        .await
        .map_err(|_| ImageError::BuildStalled(idle))?
    {
        let info = item?;
        if let Some(detail) = info.error_detail {
            return Err(ImageError::Build {
                message: detail.message.unwrap_or_default(),
            });
        }
        if let Some(line) = &info.stream {
            let line = line.trim_end_matches('\n');
            if !line.is_empty() {
                progress(line);
            }
        }
        if let Some(status) = &info.status {
            match &info.id {
                Some(id) => progress(&format!("{id}: {status}")),
                None => progress(status),
            }
        }
    }
    Ok(())
}

/// Assembles the build context tar: every regular file under `dir` at its
/// path relative to `dir`, plus the shim binary as the executable
/// `ctx-shim` entry.
fn build_context(dir: &Path, shim: &Path) -> Result<Vec<u8>, ImageError> {
    let shim_bytes = match fs::read(shim) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Err(ImageError::ShimMissing {
                path: shim.to_owned(),
            });
        }
        Err(err) => return Err(ImageError::Context(err)),
    };
    let mut builder = tar::Builder::new(Vec::new());
    append_dir(&mut builder, dir, Path::new("")).map_err(ImageError::Context)?;
    append_entry(&mut builder, Path::new(SHIM_ENTRY), 0o755, &shim_bytes)
        .map_err(ImageError::Context)?;
    builder.into_inner().map_err(ImageError::Context)
}

/// Appends `dir`'s regular files under `prefix`, recursing into
/// subdirectories, in name order so the archive is deterministic. A root
/// `ctx-shim` file is skipped (the injected shim owns that entry), as is
/// a root `bin` directory (the engine-binary cache, which mounts at run
/// time and does not belong in the image).
fn append_dir(
    builder: &mut tar::Builder<Vec<u8>>,
    dir: &Path,
    prefix: &Path,
) -> std::io::Result<()> {
    let mut entries: Vec<_> = fs::read_dir(dir)?.collect::<Result<_, _>>()?;
    entries.sort_by_key(std::fs::DirEntry::file_name);
    for entry in entries {
        let path = entry.path();
        let name = prefix.join(entry.file_name());
        if path.is_dir() {
            if name != Path::new(CACHE_ENTRY) {
                append_dir(builder, &path, &name)?;
            }
        } else if name != Path::new(SHIM_ENTRY) {
            append_entry(builder, &name, 0o644, &fs::read(&path)?)?;
        }
    }
    Ok(())
}

fn append_entry(
    builder: &mut tar::Builder<Vec<u8>>,
    name: &Path,
    mode: u32,
    bytes: &[u8],
) -> std::io::Result<()> {
    let mut header = tar::Header::new_gnu();
    header.set_size(bytes.len() as u64);
    header.set_mode(mode);
    header.set_mtime(0);
    builder.append_data(&mut header, name, bytes)
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

    use std::io::Read;
    use std::time::Duration;

    use super::{
        EXPECTED_VERSION, GUARD_DIR, ImageError, SANDBOX_PATH, StatusReport, VERSION_LABEL,
        build_context, drain_build_stream,
    };

    fn info_line(stream: &str) -> bollard::models::BuildInfo {
        bollard::models::BuildInfo {
            stream: Some(stream.to_owned()),
            ..Default::default()
        }
    }

    fn entries(archive: &[u8]) -> Vec<(String, u32, Vec<u8>)> {
        let mut out = Vec::new();
        for entry in tar::Archive::new(archive).entries().unwrap() {
            let mut entry = entry.unwrap();
            let path = entry.path().unwrap().to_string_lossy().into_owned();
            let mode = entry.header().mode().unwrap();
            let mut bytes = Vec::new();
            entry.read_to_end(&mut bytes).unwrap();
            out.push((path, mode, bytes));
        }
        out
    }

    #[test]
    fn the_expected_version_matches_the_dockerfile_label() {
        let dockerfile = include_str!("../../../image/Dockerfile");
        let label = dockerfile
            .lines()
            .find_map(|line| {
                line.strip_prefix("LABEL ")?
                    .strip_prefix(VERSION_LABEL)?
                    .strip_prefix('=')
            })
            .map(str::trim)
            .unwrap();
        assert_eq!(label, EXPECTED_VERSION);
    }

    #[test]
    fn the_sandbox_path_matches_the_dockerfile_env() {
        let dockerfile = include_str!("../../../image/Dockerfile");
        let path = dockerfile
            .lines()
            .find_map(|line| line.strip_prefix("ENV PATH="))
            .map(str::trim)
            .unwrap();
        assert_eq!(path, SANDBOX_PATH);
    }

    #[test]
    fn an_image_older_than_the_guard_label_lacks_the_guard() {
        let status = |present: bool, label: Option<&str>| StatusReport {
            present,
            id: None,
            label: label.map(str::to_owned),
            stale: false,
        };
        assert!(status(true, Some("6")).lacks_guard());
        assert!(status(true, None).lacks_guard());
        assert!(status(true, Some("dev")).lacks_guard());
        assert!(status(true, Some("7")).lacks_guard());
        assert!(!status(true, Some("8")).lacks_guard());
        assert!(!status(true, Some("9")).lacks_guard());
        assert!(!status(false, None).lacks_guard());
    }

    #[test]
    fn the_dockerfile_links_the_guard_rm_to_the_shim() {
        let dockerfile = include_str!("../../../image/Dockerfile");
        let link = format!("ln -s /usr/local/bin/ctx-shim {GUARD_DIR}/rm");
        assert!(dockerfile.contains(&link), "missing `{link}`");
    }

    #[test]
    fn the_dockerfile_installs_the_guard_profile_script() {
        let dockerfile = include_str!("../../../image/Dockerfile");
        let copy = "COPY ctx-guard.sh /etc/profile.d/ctx-guard.sh";
        assert!(dockerfile.lines().any(|line| line == copy));
    }

    /// Sources the profile script under `set -eu` with the given
    /// `CTX_GUARD` and `PATH`, and returns the `PATH` it leaves.
    fn path_after_profile_script(guard: Option<&str>, path: &str) -> String {
        let script = concat!(env!("CARGO_MANIFEST_DIR"), "/../../image/ctx-guard.sh");
        let mut shell = std::process::Command::new("/bin/sh");
        shell
            .args(["-euc", ". \"$0\"; printf %s \"$PATH\"", script])
            .env_clear()
            .env("PATH", path);
        if let Some(guard) = guard {
            shell.env("CTX_GUARD", guard);
        }
        let output = shell.output().unwrap();
        assert!(output.status.success(), "{output:?}");
        assert!(output.stderr.is_empty(), "{output:?}");
        String::from_utf8(output.stdout).unwrap()
    }

    #[test]
    fn the_profile_script_puts_the_guard_dir_first_once() {
        let guarded = format!("{GUARD_DIR}:/usr/bin:/bin");
        for path in ["/usr/bin:/bin", &guarded] {
            assert_eq!(path_after_profile_script(Some("1"), path), guarded);
        }
        for path in ["", GUARD_DIR] {
            assert_eq!(path_after_profile_script(Some("1"), path), GUARD_DIR);
        }
    }

    #[test]
    fn the_profile_script_leaves_an_unguarded_path_alone() {
        for guard in [None, Some(""), Some("0"), Some("11"), Some("1 ")] {
            assert_eq!(
                path_after_profile_script(guard, "/usr/bin:/bin"),
                "/usr/bin:/bin",
                "CTX_GUARD {guard:?}"
            );
        }
    }

    #[test]
    fn the_context_carries_the_dockerfile_and_the_executable_shim() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("Dockerfile"), "FROM debian:stable-slim\n").unwrap();
        let shim = dir.path().join("shim-binary");
        std::fs::write(&shim, b"\x7fELF-shim").unwrap();

        let tar = build_context(dir.path(), &shim).unwrap();
        let entries = entries(&tar);
        assert_eq!(
            entries
                .iter()
                .map(|(path, ..)| path.as_str())
                .collect::<Vec<_>>(),
            ["Dockerfile", "shim-binary", "ctx-shim"]
        );

        let dockerfile = &entries[0];
        assert_eq!(dockerfile.1, 0o644);
        assert_eq!(dockerfile.2, b"FROM debian:stable-slim\n");

        let shim_entry = &entries[2];
        assert_eq!(shim_entry.1, 0o755);
        assert_eq!(shim_entry.2, b"\x7fELF-shim");
    }

    #[test]
    fn nested_context_files_keep_their_relative_paths() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("Dockerfile"), "FROM scratch\n").unwrap();
        std::fs::create_dir(dir.path().join("etc")).unwrap();
        std::fs::write(dir.path().join("etc/motd"), "hi\n").unwrap();
        let shim = tempfile::NamedTempFile::new().unwrap();

        let tar = build_context(dir.path(), shim.path()).unwrap();
        let paths: Vec<_> = entries(&tar).into_iter().map(|(path, ..)| path).collect();
        assert_eq!(paths, ["Dockerfile", "etc/motd", "ctx-shim"]);
    }

    #[test]
    fn the_engine_binary_cache_stays_out_of_the_context() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("Dockerfile"), "FROM scratch\n").unwrap();
        std::fs::create_dir_all(dir.path().join("bin/claude/2.1.201")).unwrap();
        std::fs::write(dir.path().join("bin/claude/2.1.201/claude"), b"huge").unwrap();
        std::fs::create_dir(dir.path().join("etc")).unwrap();
        std::fs::write(dir.path().join("etc/bin"), b"not the cache").unwrap();
        let shim = tempfile::NamedTempFile::new().unwrap();

        let tar = build_context(dir.path(), shim.path()).unwrap();
        let paths: Vec<_> = entries(&tar).into_iter().map(|(path, ..)| path).collect();
        assert_eq!(paths, ["Dockerfile", "etc/bin", "ctx-shim"]);
    }

    #[test]
    fn a_context_file_named_ctx_shim_yields_to_the_injected_shim() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("Dockerfile"), "FROM scratch\n").unwrap();
        std::fs::write(dir.path().join("ctx-shim"), b"stale").unwrap();
        let shim = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(shim.path(), b"fresh").unwrap();

        let tar = build_context(dir.path(), shim.path()).unwrap();
        let shims: Vec<_> = entries(&tar)
            .into_iter()
            .filter(|(path, ..)| path == "ctx-shim")
            .collect();
        assert_eq!(shims.len(), 1);
        assert_eq!(shims[0].2, b"fresh");
    }

    #[tokio::test(start_paused = true)]
    async fn a_stalled_build_stream_aborts_instead_of_hanging() {
        let idle = Duration::from_secs(1);
        let fake = futures_util::stream::unfold(0u32, move |n| async move {
            match n {
                0 => Some((Ok(info_line("step one\n")), 1)),
                1 => {
                    tokio::time::sleep(idle * 600).await;
                    Some((Ok(info_line("too late\n")), 2))
                }
                _ => None,
            }
        });
        let err = drain_build_stream(fake, idle, |_| {}).await.unwrap_err();
        assert!(matches!(err, ImageError::BuildStalled(_)));
    }

    #[tokio::test(start_paused = true)]
    async fn a_steady_build_stream_drains_to_completion() {
        let mut lines = Vec::new();
        let fake = futures_util::stream::iter(vec![
            Ok(info_line("step one\n")),
            Ok(info_line("step two\n")),
        ]);
        drain_build_stream(fake, Duration::from_secs(1), |line| {
            lines.push(line.to_owned());
        })
        .await
        .unwrap();
        assert_eq!(lines, ["step one", "step two"]);
    }

    #[test]
    fn a_missing_shim_names_the_path_and_the_musl_build() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("no-such-shim");
        let err = build_context(dir.path(), &missing).unwrap_err();
        assert!(matches!(err, ImageError::ShimMissing { .. }));
        let message = err.to_string();
        assert!(message.contains("no-such-shim"));
        assert!(message.contains("--target x86_64-unknown-linux-musl"));
    }
}
