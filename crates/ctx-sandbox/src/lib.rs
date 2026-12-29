//! The sandbox seam: one container per session, created, execed into, and
//! destroyed through a driver trait so alternative isolation backends can
//! carry the same session logic.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;

mod docker;
pub mod hostread;
pub mod hostwrite;
mod proctree;
pub mod proxy;
mod registry;

pub use docker::DockerDriver;
pub use proctree::ProcessTree;
pub use registry::{SandboxProvisioner, SandboxRegistry, remove_disposable};

/// The sessions root under the state directory.
pub const SESSIONS_DIR: &str = "sessions";

/// A session's run directory (sockets), under its session directory.
pub const RUN_DIR: &str = "run";

/// A session's workspace directory, under its session directory.
pub const WORKSPACE_DIR: &str = "workspace";

/// A session's per-engine state root, under its session directory.
pub const ENGINE_DIR: &str = "engine";

/// Whether a name is safe as a single path component: nonempty, not a
/// dot dir, and free of separators. Colons are rejected because names
/// splice into docker bind strings, whose `host:container:mode` fields
/// split on `:`.
pub fn valid_name(name: &str) -> bool {
    !name.is_empty() && name != "." && name != ".." && !name.contains(['/', '\\', ':'])
}

/// The container label carrying the owning session's id.
pub const SESSION_LABEL: &str = "ctx.session";

/// The container label carrying the sandbox-relevant config hash.
pub const STATE_LABEL: &str = "ctx.state";

/// The container label carrying the owning deployment's state-dir
/// digest.
pub const STATE_DIR_LABEL: &str = "ctx.state_dir";

/// What a disposable sandbox, one outside any session, is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Purpose {
    /// A login on a profile.
    Login,
    /// A question to an engine's CLI, like the models it offers.
    Query,
}

impl Purpose {
    /// Every purpose.
    pub const ALL: [Self; 2] = [Self::Login, Self::Query];

    /// The name, which is also that of the directory under the state
    /// directory that holds the run directories.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Login => "login",
            Self::Query => "query",
        }
    }

    /// The key of the container label. Its value is the engine's id.
    pub fn label(self) -> String {
        format!("ctx.{}", self.as_str())
    }
}

/// The first 12 lowercase hex characters of the SHA-256 of `bytes`.
pub fn digest12(bytes: &[u8]) -> String {
    use std::fmt::Write;

    let digest = ring::digest::digest(&ring::digest::SHA256, bytes);
    let mut hex = String::with_capacity(12);
    for b in &digest.as_ref()[..6] {
        let _ = write!(hex, "{b:02x}");
    }
    hex
}

/// One deployment's discovery scope: the state dir it owns and the
/// digest of that path, stamped on every container the deployment
/// creates and matched against the `ctx.state_dir` label so no list or
/// destroy path touches another deployment's containers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeploymentScope {
    /// The canonicalized state-dir path.
    pub state_dir: PathBuf,
    /// The first 12 lowercase hex characters of the SHA-256 of the
    /// canonicalized path's bytes: the `ctx.state_dir` label value.
    pub digest: String,
}

impl DeploymentScope {
    /// Resolves the scope of the deployment owning `state_dir`. The path
    /// is canonicalized (falling back to lexical absolutization while the
    /// directory does not exist yet), so the digest is stable across
    /// symlinked spellings of the same directory. Blocking; call off the
    /// runtime.
    pub fn resolve(state_dir: &Path) -> Self {
        let canonical = std::fs::canonicalize(state_dir)
            .or_else(|_| std::path::absolute(state_dir))
            .unwrap_or_else(|_| state_dir.to_owned());
        // Components-normalize so a trailing separator never changes the
        // digest.
        let state_dir: PathBuf = canonical.components().collect();
        let digest = digest12(state_dir.as_os_str().as_encoded_bytes());
        Self { state_dir, digest }
    }
}

/// The non-root uid every sandbox process runs as.
pub const SANDBOX_UID: u32 = 1000;

/// Hands a host path a sandbox will use - a directory that mounts into
/// it, or a file inside such a mount - to the sandbox user, so the
/// sandbox's non-root processes can access it when the daemon runs as
/// another uid (root in a container). Best-effort: a daemon already
/// running as the sandbox uid changes nothing, and one that may not
/// chown warns and leaves ownership as is.
pub fn grant_to_sandbox_user(path: &Path) {
    if let Err(e) = std::os::unix::fs::chown(path, Some(SANDBOX_UID), None) {
        tracing::warn!(path = %path.display(), error = %e, "could not hand path to sandbox user");
    }
}

/// A failure in a sandbox operation.
#[derive(Debug, thiserror::Error)]
pub enum SandboxError {
    #[error("exec spec has no process to run")]
    NoProcess,
    #[error("exec attached without an output stream")]
    Detached,
    #[error("exec exit code unavailable")]
    NoExitCode,
    #[error("exec has no writable stdin")]
    NoStdin,
    #[error("no sandbox for session {sid}")]
    NoSandbox { sid: String },
    #[error("sandbox not removed within {} s", registry::REMOVAL_WAIT.as_secs())]
    RemovalTimeout,
    #[error("sandbox lookup failed: {detail}")]
    Lookup { detail: String },
    #[error("sandbox provisioning failed: {detail}")]
    Provision { detail: String },
    #[error("docker engine api error")]
    Api(#[from] bollard::errors::Error),
}

/// Names one created sandbox container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SandboxId(String);

impl SandboxId {
    /// Wraps a container id.
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// The container id as a string.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// How a bind mount is mounted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MountMode {
    ReadOnly,
    ReadWrite,
}

/// One host path bind-mounted into the sandbox.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BindMount {
    pub host: PathBuf,
    pub container: String,
    pub mode: MountMode,
}

/// What a session's container is created from. The driver mounts exactly
/// what the spec lists; composing the mount table is the caller's job.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SandboxSpec {
    pub image: String,
    /// The owning session's id, stamped as the `ctx.session` label.
    pub session: String,
    /// The sandbox-relevant config hash, stamped as the `ctx.state` label.
    pub state_hash: String,
    /// The owning deployment's state-dir digest, stamped as the
    /// `ctx.state_dir` label. Every container ctx creates carries it;
    /// empty stamps none.
    pub state_dir_digest: String,
    /// The container's pid 1.
    pub command: Vec<String>,
    pub mounts: Vec<BindMount>,
    pub memory_mib: u32,
    pub pids: u32,
    /// Labels stamped in addition to `ctx.session` and `ctx.state`.
    pub extra_labels: Vec<(String, String)>,
}

impl SandboxSpec {
    /// A spec with the default pid 1 (`ctx-shim init`), resource limits
    /// (2048 MiB memory, 512 pids), and no mounts.
    pub fn new(
        image: impl Into<String>,
        session: impl Into<String>,
        state_hash: impl Into<String>,
    ) -> Self {
        Self {
            image: image.into(),
            session: session.into(),
            state_hash: state_hash.into(),
            state_dir_digest: String::new(),
            command: vec!["ctx-shim".to_owned(), "init".to_owned()],
            mounts: Vec::new(),
            memory_mib: 2048,
            pids: 512,
            extra_labels: Vec::new(),
        }
    }
}

/// One labeled container, as orphan reconciliation sees it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SandboxInfo {
    pub id: SandboxId,
    /// The `ctx.session` label value.
    pub session: Option<String>,
    /// The `ctx.state_dir` label value; a pre-scheme container has none.
    pub state_dir: Option<String>,
    /// The container's bind-mount host source paths.
    pub mounts: Vec<PathBuf>,
    pub running: bool,
}

/// Creates and drives session sandboxes.
#[async_trait]
pub trait SandboxDriver: Send + Sync {
    /// Creates and starts a labeled container.
    ///
    /// # Errors
    ///
    /// Returns an error when the container cannot be created or started.
    async fn create(&self, spec: &SandboxSpec) -> Result<SandboxId, SandboxError>;

    /// Runs one process in the container.
    ///
    /// When the start fails, a process it left is stopped the way
    /// [`ExecHandle::kill`] stops one, before the error returns. The wait
    /// for that is bounded; after it, and when the future is dropped, the
    /// stop goes on in the background for a limited time.
    ///
    /// # Errors
    ///
    /// Returns an error when the spec carries no process or the exec
    /// cannot start.
    async fn exec(&self, id: &SandboxId, e: &ExecSpec)
    -> Result<Box<dyn ExecHandle>, SandboxError>;

    /// Force-removes the container. Containers are disposable: durable
    /// state lives on host mounts. One that is already gone counts as
    /// removed.
    ///
    /// # Errors
    ///
    /// Returns an error when removal fails.
    async fn destroy(&self, id: &SandboxId) -> Result<(), SandboxError>;

    /// The containers matching every label filter, running or exited.
    /// Each filter is a key-presence (`ctx.session`) or key=value
    /// (`ctx.session=abc`) term; a container must match all of them.
    ///
    /// # Errors
    ///
    /// Returns an error when the daemon cannot be queried.
    async fn list(&self, label_filters: &[String]) -> Result<Vec<SandboxInfo>, SandboxError>;
}

/// One live exec: streamed output, an exit code, and escalating kill.
#[async_trait]
pub trait ExecHandle: Send {
    /// The next output chunk, or `None` at EOF. Cancel-safe.
    ///
    /// # Errors
    ///
    /// Returns an error when reading the stream fails.
    async fn next_chunk(&mut self) -> Result<Option<ExecChunk>, SandboxError>;

    /// Writes more bytes to an interactive exec's stdin. The write queues,
    /// and waits only while the queue is full. Cancel-safe: a write that
    /// did not finish sends nothing.
    ///
    /// # Errors
    ///
    /// Returns an error when the exec is not interactive or its stdin
    /// is gone.
    async fn write_stdin(&mut self, bytes: &[u8]) -> Result<(), SandboxError> {
        let _ = bytes;
        Err(SandboxError::NoStdin)
    }

    /// Waits for the attached stdin writer to write and flush the bytes.
    /// Cancelling the wait does not retract a queued write.
    ///
    /// # Errors
    ///
    /// Returns an error if the writer cannot confirm the write.
    async fn write_stdin_confirmed(&mut self, _bytes: &[u8]) -> Result<(), SandboxError> {
        Err(SandboxError::NoStdin)
    }

    /// Closes an interactive exec's stdin, so a process reading it sees
    /// EOF after the bytes written so far. Does not wait for the process
    /// to get them. Output can still be read; a later write fails.
    ///
    /// The process's descendants are not looked up here. If the process
    /// ends before [`wait`](Self::wait) or [`kill`](Self::kill) looks them
    /// up, those it leaves can be missed and keep running. In a container
    /// that lives on, call one of the two right after the close.
    ///
    /// # Errors
    ///
    /// Returns an error when the exec is not interactive or its stdin
    /// is gone.
    fn close_stdin(&mut self) -> Result<(), SandboxError> {
        Err(SandboxError::NoStdin)
    }

    /// Waits for the process to exit and returns its exit code. An
    /// interactive exec's stdin is closed first if it is still open, so a
    /// process reading it sees EOF. Unread output is drained and discarded.
    ///
    /// The process's descendants are looked up before this closes stdin, and
    /// those left after the exit are killed. The lookup follows parent
    /// links, so it misses the descendants of a process that ended before
    /// it, the exec's own process included.
    ///
    /// # Errors
    ///
    /// Returns an error when the exec cannot be inspected.
    async fn wait(&mut self) -> Result<i64, SandboxError>;

    /// Terminates the process, by SIGTERM and then by SIGKILL after a
    /// grace period, and kills what is left of its descendants. The lookup
    /// follows parent links, so it misses the descendants of a process
    /// that ended before it, and those keep running. A process that called
    /// `setsid` is found as long as its parent runs.
    async fn kill(&mut self);
}

/// A piece of exec output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecChunk {
    pub stream: ExecStream,
    pub bytes: Vec<u8>,
}

/// Which stream an output chunk came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecStream {
    Stdout,
    Stderr,
}

impl fmt::Display for ExecStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Stdout => "stdout",
            Self::Stderr => "stderr",
        })
    }
}

/// How a turn executes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecSpec {
    /// A process exec inside the session sandbox.
    Sandbox {
        argv: Vec<String>,
        env: Vec<(String, String)>,
        /// The working directory; the execution environment's default
        /// when `None`.
        cwd: Option<String>,
        /// Written to the process's stdin once started; `None` leaves
        /// stdin empty. The claude, codex, and opencode prompts ride
        /// here, never argv; grok's prompt rides a session-owned file
        /// whose path rides argv. Unless `interactive` is set, stdin
        /// closes after the payload.
        stdin: Option<String>,
        /// Keeps stdin open after the payload, fed through
        /// [`ExecHandle::write_stdin`].
        interactive: bool,
        /// Allocates a pseudo-TTY for the process.
        tty: bool,
    },
    /// A turn the engine runs host-side with no sandbox process, for an
    /// engine that speaks provider APIs directly instead of wrapping a
    /// CLI.
    HostTask,
}

/// The seam engine health checks reach the session sandbox through. The
/// sandbox driver provides its operations.
#[async_trait]
pub trait Sandbox: Send + Sync {
    /// Runs one process in the sandbox.
    ///
    /// # Errors
    ///
    /// Returns an error when the spec carries no process or the exec
    /// cannot start.
    async fn exec(&self, spec: &ExecSpec) -> Result<Box<dyn ExecHandle>, SandboxError>;
}

/// One created sandbox bound to its driver: the engine-facing view.
pub struct DriverSandbox {
    driver: Arc<dyn SandboxDriver>,
    id: SandboxId,
}

impl DriverSandbox {
    /// Binds a created sandbox to the driver that owns it.
    pub fn new(driver: Arc<dyn SandboxDriver>, id: SandboxId) -> Self {
        Self { driver, id }
    }
}

#[async_trait]
impl Sandbox for DriverSandbox {
    async fn exec(&self, spec: &ExecSpec) -> Result<Box<dyn ExecHandle>, SandboxError> {
        self.driver.exec(&self.id, spec).await
    }
}

#[cfg(test)]
mod tests {
    use super::DeploymentScope;

    #[test]
    fn the_state_dir_digest_is_stable_and_distinguishes_paths() {
        let a = tempfile::tempdir().expect("tempdir");
        let b = tempfile::tempdir().expect("tempdir");
        let scope = DeploymentScope::resolve(a.path());
        assert_eq!(scope.digest.len(), 12);
        assert!(
            scope
                .digest
                .chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
            "not lowercase hex: {}",
            scope.digest
        );
        assert_eq!(scope, DeploymentScope::resolve(a.path()));
        assert_ne!(scope.digest, DeploymentScope::resolve(b.path()).digest);
    }

    #[test]
    fn a_trailing_separator_does_not_change_the_digest() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut trailing = dir.path().as_os_str().to_owned();
        trailing.push("/");
        assert_eq!(
            DeploymentScope::resolve(dir.path()).digest,
            DeploymentScope::resolve(trailing.as_ref()).digest
        );
    }
}
