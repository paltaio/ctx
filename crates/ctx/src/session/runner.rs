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
use tokio::process::{Child, ChildStderr, ChildStdout, Command};

use crate::engine::ExecSpec;
use crate::sandbox::{ExecHandle, ExecStream, SandboxDriver, SandboxId, SandboxRegistry};

/// The grace a terminated process gets between SIGTERM and SIGKILL.
const TERM_GRACE: Duration = Duration::from_secs(2);

/// The total time stderr is drained after stdout EOF ends a local turn
/// stream. An exiting engine's final stderr lines are already in the
/// pipe by the time its stdout closes; the bound keeps a process that
/// parks holding stderr open from wedging the turn.
const STDERR_DRAIN: Duration = Duration::from_millis(100);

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

/// One line of a turn process's output, tagged with the stream it came
/// from. Stdout carries the engine's event stream; stderr is recorded
/// and normalized separately.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutputLine {
    pub stream: ExecStream,
    pub text: String,
}

/// One live turn process: a line-by-line output stream, an exit status,
/// and escalating termination.
#[async_trait]
pub trait RunningProcess: Send {
    /// The next output line, stdout and stderr interleaved in arrival
    /// order, or `None` once the stream is over: stdout EOF ends it,
    /// after already-written stderr drains. Cancel-safe.
    ///
    /// # Errors
    ///
    /// Returns an error when reading the streams fails.
    async fn next_line(&mut self) -> io::Result<Option<OutputLine>>;

    /// Writes bytes to an interactive process's stdin.
    ///
    /// # Errors
    ///
    /// Returns an error when the process has no writable stdin.
    async fn write_stdin(&mut self, bytes: &[u8]) -> io::Result<()> {
        let _ = bytes;
        Err(io::Error::other("process stdin is not writable"))
    }

    /// Waits for the process to exit and reports whether it succeeded.
    /// An interactive process's stdin is closed first, so a process
    /// reading it sees EOF. Cancel-safe: dropping the future leaves the
    /// process running, and [`Self::terminate`] still applies afterwards.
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
            interactive,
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
            .stdin(if stdin.is_some() || *interactive {
                Stdio::piped()
            } else {
                Stdio::null()
            })
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .map_err(|source| ProcessError::Spawn {
                argv0: argv0.clone(),
                source,
            })?;
        // Written concurrently with the stdout reads: a child that emits
        // output before draining its stdin must not deadlock the spawn.
        // An interactive stdin stays open behind a write queue; dropping
        // the queue closes it.
        let mut stdin_tx = None;
        let writer = if *interactive {
            let mut sink = child.stdin.take().expect("stdin was requested piped");
            let (tx, mut rx) = tokio::sync::mpsc::channel::<Vec<u8>>(64);
            stdin_tx = Some(tx);
            let payload = stdin.clone();
            Some(tokio::spawn(async move {
                if let Some(payload) = payload
                    && sink.write_all(payload.as_bytes()).await.is_err()
                {
                    return;
                }
                while let Some(bytes) = rx.recv().await {
                    if sink.write_all(&bytes).await.is_err() {
                        return;
                    }
                }
                let _ = sink.shutdown().await;
            }))
        } else {
            stdin.clone().map(|payload| {
                let mut sink = child.stdin.take().expect("stdin was requested piped");
                tokio::spawn(async move {
                    let _ = sink.write_all(payload.as_bytes()).await;
                    let _ = sink.shutdown().await;
                })
            })
        };
        let stdout = child.stdout.take().ok_or(ProcessError::NoProcess)?;
        let stderr = child.stderr.take().ok_or(ProcessError::NoProcess)?;
        Ok(Box::new(LocalProcess {
            child,
            out: BufReader::new(stdout).lines(),
            err: BufReader::new(stderr).lines(),
            out_eof: false,
            err_eof: false,
            drain_deadline: None,
            writer,
            stdin_tx,
        }))
    }
}

/// A local child process and its output line streams.
struct LocalProcess {
    child: Child,
    out: Lines<BufReader<ChildStdout>>,
    err: Lines<BufReader<ChildStderr>>,
    out_eof: bool,
    err_eof: bool,
    /// When the post-stdout-EOF stderr drain gives up, set as the drain
    /// starts; one deadline bounds the whole drain, however many lines
    /// trickle in under it.
    drain_deadline: Option<tokio::time::Instant>,
    /// The stdin writer; it ends on its own once the payload is written
    /// (interactive: once the write queue closes) or the child closes
    /// the pipe.
    writer: Option<tokio::task::JoinHandle<()>>,
    /// The interactive write queue; dropping it closes the child's
    /// stdin.
    stdin_tx: Option<tokio::sync::mpsc::Sender<Vec<u8>>>,
}

#[async_trait]
impl RunningProcess for LocalProcess {
    async fn next_line(&mut self) -> io::Result<Option<OutputLine>> {
        loop {
            if self.out_eof {
                // Stdout EOF ends the turn stream; what stderr already
                // carries still drains, inside the bound.
                if self.err_eof {
                    return Ok(None);
                }
                let deadline = *self
                    .drain_deadline
                    .get_or_insert_with(|| tokio::time::Instant::now() + STDERR_DRAIN);
                let Ok(line) = tokio::time::timeout_at(deadline, self.err.next_line()).await else {
                    return Ok(None);
                };
                match line? {
                    Some(text) => {
                        return Ok(Some(OutputLine {
                            stream: ExecStream::Stderr,
                            text,
                        }));
                    }
                    None => self.err_eof = true,
                }
                continue;
            }
            // next_line is cancel-safe, so whichever branch loses the
            // race leaves its stream intact for the next call.
            tokio::select! {
                line = self.out.next_line() => match line? {
                    Some(text) => {
                        return Ok(Some(OutputLine {
                            stream: ExecStream::Stdout,
                            text,
                        }));
                    }
                    None => self.out_eof = true,
                },
                line = self.err.next_line(), if !self.err_eof => match line? {
                    Some(text) => {
                        return Ok(Some(OutputLine {
                            stream: ExecStream::Stderr,
                            text,
                        }));
                    }
                    None => self.err_eof = true,
                },
            }
        }
    }

    async fn write_stdin(&mut self, bytes: &[u8]) -> io::Result<()> {
        let Some(tx) = &self.stdin_tx else {
            return Err(io::Error::other("process stdin is not writable"));
        };
        tx.send(bytes.to_vec())
            .await
            .map_err(|_| io::Error::other("process stdin is closed"))
    }

    async fn wait(&mut self) -> io::Result<bool> {
        // Close an interactive stdin first: a process blocked on it must
        // see EOF to exit.
        drop(self.stdin_tx.take());
        let status = self.child.wait().await?;
        if let Some(writer) = self.writer.take() {
            let _ = writer.await;
        }
        Ok(status.success())
    }

    async fn terminate(&mut self) {
        drop(self.stdin_tx.take());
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
        Ok(Box::new(SandboxProcess::new(handle)))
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
        Ok(Box::new(SandboxProcess::new(handle)))
    }

    async fn recycle(&self, sid: &str) -> bool {
        self.registry.destroy_session(sid).await.unwrap_or(false)
    }
}

/// One sandbox exec adapted to a line stream: stdout and stderr chunks
/// buffer per stream until a line boundary.
struct SandboxProcess {
    handle: Box<dyn ExecHandle>,
    /// Stdout bytes received but not yet consumed as complete lines.
    out: Vec<u8>,
    /// Stderr bytes received but not yet consumed as complete lines.
    err: Vec<u8>,
    eof: bool,
}

impl SandboxProcess {
    fn new(handle: Box<dyn ExecHandle>) -> Self {
        Self {
            handle,
            out: Vec::new(),
            err: Vec::new(),
            eof: false,
        }
    }

    /// The next buffered line from either stream, stdout first.
    fn buffered_line(&mut self) -> Option<OutputLine> {
        if let Some(text) = take_line(&mut self.out) {
            return Some(OutputLine {
                stream: ExecStream::Stdout,
                text,
            });
        }
        take_line(&mut self.err).map(|text| OutputLine {
            stream: ExecStream::Stderr,
            text,
        })
    }

    /// Drains an unterminated remainder at EOF, stdout first.
    fn remainder(&mut self) -> Option<OutputLine> {
        for (buf, stream) in [
            (&mut self.out, ExecStream::Stdout),
            (&mut self.err, ExecStream::Stderr),
        ] {
            if !buf.is_empty() {
                let line = std::mem::take(buf);
                return Some(OutputLine {
                    stream,
                    text: String::from_utf8_lossy(&line).into_owned(),
                });
            }
        }
        None
    }
}

/// Splits the next complete line off a chunk buffer, without its
/// terminator.
fn take_line(buf: &mut Vec<u8>) -> Option<String> {
    let pos = buf.iter().position(|b| *b == b'\n')?;
    let rest = buf.split_off(pos + 1);
    let mut line = std::mem::replace(buf, rest);
    line.pop();
    if line.last() == Some(&b'\r') {
        line.pop();
    }
    Some(String::from_utf8_lossy(&line).into_owned())
}

#[async_trait]
impl RunningProcess for SandboxProcess {
    async fn next_line(&mut self) -> io::Result<Option<OutputLine>> {
        loop {
            if let Some(line) = self.buffered_line() {
                return Ok(Some(line));
            }
            if self.eof {
                return Ok(self.remainder());
            }
            // Chunks land in the buffer before any further await, so a
            // cancelled read loses nothing.
            match self.handle.next_chunk().await {
                Ok(Some(chunk)) => match chunk.stream {
                    ExecStream::Stdout => self.out.extend(chunk.bytes),
                    ExecStream::Stderr => self.err.extend(chunk.bytes),
                },
                Ok(None) => self.eof = true,
                Err(source) => return Err(io::Error::other(source)),
            }
        }
    }

    async fn write_stdin(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.handle
            .write_stdin(bytes)
            .await
            .map_err(io::Error::other)
    }

    async fn wait(&mut self) -> io::Result<bool> {
        let code = self.handle.wait().await.map_err(io::Error::other)?;
        Ok(code == 0)
    }

    async fn terminate(&mut self) {
        self.handle.kill().await;
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests unwrap on failure")]
mod tests {
    use std::collections::VecDeque;

    use super::*;
    use crate::sandbox::{ExecChunk, SandboxError};

    /// An exec handle playing a fixed chunk sequence.
    struct ScriptedExec {
        chunks: VecDeque<ExecChunk>,
    }

    #[async_trait]
    impl ExecHandle for ScriptedExec {
        async fn next_chunk(&mut self) -> Result<Option<ExecChunk>, SandboxError> {
            Ok(self.chunks.pop_front())
        }

        async fn wait(&mut self) -> Result<i64, SandboxError> {
            Ok(0)
        }

        async fn kill(&mut self) {}
    }

    fn chunk(stream: ExecStream, bytes: &str) -> ExecChunk {
        ExecChunk {
            stream,
            bytes: bytes.as_bytes().to_vec(),
        }
    }

    fn line(stream: ExecStream, text: &str) -> OutputLine {
        OutputLine {
            stream,
            text: text.to_owned(),
        }
    }

    #[tokio::test]
    async fn sandbox_lines_tag_both_streams_with_the_same_framing() {
        let mut process = SandboxProcess::new(Box::new(ScriptedExec {
            chunks: VecDeque::from([
                chunk(ExecStream::Stdout, "a\nb"),
                chunk(ExecStream::Stderr, "e1\r\ne2"),
                chunk(ExecStream::Stdout, "c\n"),
            ]),
        }));
        let mut lines = Vec::new();
        while let Some(next) = process.next_line().await.unwrap() {
            lines.push(next);
        }
        assert_eq!(
            lines,
            vec![
                line(ExecStream::Stdout, "a"),
                line(ExecStream::Stderr, "e1"),
                line(ExecStream::Stdout, "bc"),
                // Unterminated remainders drain at EOF.
                line(ExecStream::Stderr, "e2"),
            ]
        );
    }
}
