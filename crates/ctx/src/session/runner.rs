//! The process seam turns execute through: a trait over "spawn this exec
//! and stream its stdout lines", with a local child-process implementation
//! for turns that run on the host and a sandbox implementation for turns
//! that exec inside a session's container.

use std::io;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdout, Command};

use crate::engine::ExecSpec;
use crate::sandbox::{ExecHandle, ExecStream, SandboxDriver, SandboxId, SandboxRegistry};

/// The grace a terminated process gets between SIGTERM and SIGKILL.
const TERM_GRACE: Duration = Duration::from_secs(2);

/// A failure to start or drive a turn process.
#[derive(Debug, thiserror::Error)]
pub enum ProcessError {
    #[error("exec spec has no process to run")]
    NoProcess,
    #[error("cannot spawn {argv0}")]
    Spawn {
        argv0: String,
        #[source]
        source: io::Error,
    },
    #[error("process io failed")]
    Io(#[from] io::Error),
}

/// Spawns turn processes. The session manager drives every turn through
/// this seam, so tests and future sandbox drivers substitute the execution
/// environment without touching turn logic.
#[async_trait]
pub trait ProcessRunner: Send + Sync {
    /// Starts the process an [`ExecSpec`] describes, for a turn of the
    /// named session. Runners bound to one execution environment ignore
    /// the session id; a manager-global runner routes by it.
    ///
    /// # Errors
    ///
    /// Returns an error when the spec carries no process or the spawn
    /// fails.
    async fn spawn(
        &self,
        sid: &str,
        spec: &ExecSpec,
    ) -> Result<Box<dyn RunningProcess>, ProcessError>;

    /// Discards the session's execution environment so the next
    /// [`Self::spawn`] rebuilds it. Runners with no per-session
    /// environment do nothing; the sandbox runner destroys the bound
    /// container, and the next turn reprovisions from fresh session
    /// meta. Returns whether an environment was torn down.
    async fn recycle(&self, sid: &str) -> bool {
        let _ = sid;
        false
    }
}

/// One live turn process: a line-by-line stdout stream, an exit status,
/// and escalating termination.
#[async_trait]
pub trait RunningProcess: Send {
    /// The next stdout line, or `None` at EOF. Cancel-safe.
    ///
    /// # Errors
    ///
    /// Returns an error when reading the stream fails.
    async fn next_line(&mut self) -> io::Result<Option<String>>;

    /// Waits for the process to exit and reports whether it succeeded.
    /// Cancel-safe: dropping the future leaves the process running, and
    /// [`Self::terminate`] still applies afterwards.
    ///
    /// # Errors
    ///
    /// Returns an error when the wait fails.
    async fn wait(&mut self) -> io::Result<bool>;

    /// Terminates the process: SIGTERM, then SIGKILL after a grace period.
    async fn terminate(&mut self);
}

/// Runs turns as local child processes.
#[derive(Debug, Default)]
pub struct LocalProcessRunner {
    /// Resolves bare program names against this directory when set.
    bin_dir: Option<PathBuf>,
}

impl LocalProcessRunner {
    /// A runner resolving programs through `PATH`.
    pub fn new() -> Self {
        Self::default()
    }

    /// A runner resolving bare program names against a directory.
    pub fn with_bin_dir(bin_dir: impl Into<PathBuf>) -> Self {
        Self {
            bin_dir: Some(bin_dir.into()),
        }
    }
}

#[async_trait]
impl ProcessRunner for LocalProcessRunner {
    async fn spawn(
        &self,
        _sid: &str,
        spec: &ExecSpec,
    ) -> Result<Box<dyn RunningProcess>, ProcessError> {
        let ExecSpec::Sandbox {
            argv,
            env,
            cwd,
            stdin,
            ..
        } = spec
        else {
            return Err(ProcessError::NoProcess);
        };
        let Some(argv0) = argv.first() else {
            return Err(ProcessError::NoProcess);
        };
        let program = match &self.bin_dir {
            Some(dir) if !argv0.contains('/') => dir.join(argv0),
            _ => PathBuf::from(argv0),
        };
        let mut command = Command::new(program);
        if let Some(dir) = cwd {
            command.current_dir(dir);
        }
        let mut child = command
            .args(&argv[1..])
            .envs(env.iter().map(|(k, v)| (k, v)))
            .stdin(if stdin.is_some() {
                Stdio::piped()
            } else {
                Stdio::null()
            })
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .map_err(|source| ProcessError::Spawn {
                argv0: argv0.clone(),
                source,
            })?;
        // Written concurrently with the stdout reads: a child that emits
        // output before draining its stdin must not deadlock the spawn.
        let writer = stdin.clone().map(|payload| {
            let mut sink = child.stdin.take().expect("stdin was requested piped");
            tokio::spawn(async move {
                let _ = sink.write_all(payload.as_bytes()).await;
                let _ = sink.shutdown().await;
            })
        });
        let stdout = child.stdout.take().ok_or(ProcessError::NoProcess)?;
        let lines = BufReader::new(stdout).lines();
        Ok(Box::new(LocalProcess {
            child,
            lines,
            writer,
        }))
    }
}

/// A local child process and its stdout line stream.
struct LocalProcess {
    child: Child,
    lines: Lines<BufReader<ChildStdout>>,
    /// The stdin writer; it ends on its own once the payload is written
    /// or the child closes the pipe.
    writer: Option<tokio::task::JoinHandle<()>>,
}

#[async_trait]
impl RunningProcess for LocalProcess {
    async fn next_line(&mut self) -> io::Result<Option<String>> {
        self.lines.next_line().await
    }

    async fn wait(&mut self) -> io::Result<bool> {
        let status = self.child.wait().await?;
        if let Some(writer) = self.writer.take() {
            let _ = writer.await;
        }
        Ok(status.success())
    }

    async fn terminate(&mut self) {
        if let Some(writer) = self.writer.take() {
            writer.abort();
        }
        if let Some(pid) = self.child.id() {
            let pid = nix::unistd::Pid::from_raw(pid.cast_signed());
            let _ = nix::sys::signal::kill(pid, nix::sys::signal::Signal::SIGTERM);
            if tokio::time::timeout(TERM_GRACE, self.child.wait())
                .await
                .is_ok()
            {
                return;
            }
        }
        let _ = self.child.start_kill();
        let _ = self.child.wait().await;
    }
}

/// Runs turns as execs inside one session's sandbox container.
pub struct SandboxProcessRunner {
    driver: Arc<dyn SandboxDriver>,
    sandbox: SandboxId,
}

impl SandboxProcessRunner {
    /// A runner execing turns in the given sandbox.
    pub fn new(driver: Arc<dyn SandboxDriver>, sandbox: SandboxId) -> Self {
        Self { driver, sandbox }
    }
}

#[async_trait]
impl ProcessRunner for SandboxProcessRunner {
    async fn spawn(
        &self,
        _sid: &str,
        spec: &ExecSpec,
    ) -> Result<Box<dyn RunningProcess>, ProcessError> {
        let ExecSpec::Sandbox { argv, .. } = spec else {
            return Err(ProcessError::NoProcess);
        };
        let argv0 = argv.first().ok_or(ProcessError::NoProcess)?.clone();
        let handle = self
            .driver
            .exec(&self.sandbox, spec)
            .await
            .map_err(|source| ProcessError::Spawn {
                argv0,
                source: io::Error::other(source),
            })?;
        Ok(Box::new(SandboxProcess {
            handle,
            buffered: Vec::new(),
            eof: false,
        }))
    }
}

/// Runs turns as execs in each session's registered sandbox, one runner
/// for the whole manager: the binding registry routes every exec to the
/// session's container and provisions one lazily when none is bound.
pub struct SessionSandboxRunner {
    registry: Arc<SandboxRegistry>,
}

impl SessionSandboxRunner {
    /// A runner routing turns through a binding registry.
    pub fn new(registry: Arc<SandboxRegistry>) -> Self {
        Self { registry }
    }
}

#[async_trait]
impl ProcessRunner for SessionSandboxRunner {
    async fn spawn(
        &self,
        sid: &str,
        spec: &ExecSpec,
    ) -> Result<Box<dyn RunningProcess>, ProcessError> {
        let ExecSpec::Sandbox { argv, .. } = spec else {
            return Err(ProcessError::NoProcess);
        };
        let argv0 = argv.first().ok_or(ProcessError::NoProcess)?.clone();
        let handle = self
            .registry
            .exec(sid, spec)
            .await
            .map_err(|source| ProcessError::Spawn {
                argv0,
                source: io::Error::other(source),
            })?;
        Ok(Box::new(SandboxProcess {
            handle,
            buffered: Vec::new(),
            eof: false,
        }))
    }

    async fn recycle(&self, sid: &str) -> bool {
        self.registry.destroy_session(sid).await.unwrap_or(false)
    }
}

/// One sandbox exec adapted to a line stream: stdout chunks buffer until
/// a line boundary, stderr chunks are dropped.
struct SandboxProcess {
    handle: Box<dyn ExecHandle>,
    /// Stdout bytes received but not yet consumed as complete lines.
    buffered: Vec<u8>,
    eof: bool,
}

impl SandboxProcess {
    /// Takes the next buffered line, without its terminator.
    fn take_line(&mut self) -> Option<String> {
        let pos = self.buffered.iter().position(|b| *b == b'\n')?;
        let rest = self.buffered.split_off(pos + 1);
        let mut line = std::mem::replace(&mut self.buffered, rest);
        line.pop();
        if line.last() == Some(&b'\r') {
            line.pop();
        }
        Some(String::from_utf8_lossy(&line).into_owned())
    }
}

#[async_trait]
impl RunningProcess for SandboxProcess {
    async fn next_line(&mut self) -> io::Result<Option<String>> {
        loop {
            if let Some(line) = self.take_line() {
                return Ok(Some(line));
            }
            if self.eof {
                if self.buffered.is_empty() {
                    return Ok(None);
                }
                let line = std::mem::take(&mut self.buffered);
                return Ok(Some(String::from_utf8_lossy(&line).into_owned()));
            }
            // Chunks land in the buffer before any further await, so a
            // cancelled read loses nothing.
            match self.handle.next_chunk().await {
                Ok(Some(chunk)) => {
                    if chunk.stream == ExecStream::Stdout {
                        self.buffered.extend(chunk.bytes);
                    }
                }
                Ok(None) => self.eof = true,
                Err(source) => return Err(io::Error::other(source)),
            }
        }
    }

    async fn wait(&mut self) -> io::Result<bool> {
        let code = self.handle.wait().await.map_err(io::Error::other)?;
        Ok(code == 0)
    }

    async fn terminate(&mut self) {
        self.handle.kill().await;
    }
}
