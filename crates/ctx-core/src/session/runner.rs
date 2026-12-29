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
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStderr, ChildStdout, Command};
use tokio::sync::{mpsc, oneshot};

use ctx_engine::ExecSpec;
use ctx_sandbox::{ExecHandle, ExecStream, ProcessTree, SandboxDriver, SandboxId, SandboxRegistry};

/// The longest line a turn process may write, without its newline.
const LINE_CAP_MIB: usize = 16;

/// How long a killed process may take to be reaped.
const REAP_WAIT: Duration = Duration::from_secs(1);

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
    #[error("a {stream} line is over the {LINE_CAP_MIB} MiB cap")]
    LineTooLong { stream: ExecStream },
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
    ///
    /// # Errors
    ///
    /// Returns an error when the environment may still be there: the next
    /// spawn would run in it.
    async fn recycle(&self, sid: &str) -> io::Result<bool> {
        let _ = sid;
        Ok(false)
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
    /// Returns [`ProcessError::LineTooLong`] for a line over 16 MiB, whose
    /// text is dropped, and another error when reading the streams fails.
    async fn next_line(&mut self) -> Result<Option<OutputLine>, ProcessError>;

    /// Writes bytes to an interactive process's stdin. The write queues,
    /// and waits only while the queue is full. Cancel-safe: a write that
    /// did not finish sends nothing.
    ///
    /// # Errors
    ///
    /// Returns an error when the process has no writable stdin.
    async fn write_stdin(&mut self, bytes: &[u8]) -> io::Result<()> {
        let _ = bytes;
        Err(io::Error::other("process stdin is not writable"))
    }

    /// Waits for the stdin writer to write and flush the bytes. Cancellation
    /// after queueing leaves delivery uncertain.
    ///
    /// # Errors
    ///
    /// Returns an error when the writer cannot confirm the write.
    async fn write_stdin_confirmed(&mut self, _bytes: &[u8]) -> io::Result<()> {
        Err(io::Error::other("process cannot confirm stdin writes"))
    }

    /// Waits for the process to exit and reports whether it succeeded.
    /// An interactive process's stdin is closed first, so a process
    /// reading it sees EOF. Cancel-safe: dropping the future leaves the
    /// process running, and [`Self::terminate`] still applies afterwards.
    ///
    /// The process's descendants are looked up before stdin closes, and
    /// those left after the exit are killed. The lookup follows parent
    /// links, so it misses the descendants of a process that ended before
    /// it, the turn process included.
    ///
    /// # Errors
    ///
    /// Returns an error when the wait fails.
    async fn wait(&mut self) -> io::Result<bool>;

    /// Terminates the process, by SIGTERM and then by SIGKILL after a
    /// grace period, and kills what is left of its descendants. The lookup
    /// follows parent links, so it misses the descendants of a process
    /// that ended before it, and those keep running. A process that called
    /// `setsid` is found as long as its parent runs.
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
            let (tx, mut rx) = mpsc::channel::<StdinWrite>(64);
            stdin_tx = Some(tx);
            let payload = stdin.clone();
            Some(tokio::spawn(async move {
                if let Some(payload) = payload
                    && sink.write_all(payload.as_bytes()).await.is_err()
                {
                    return;
                }
                while let Some(write) = rx.recv().await {
                    if sink.write_all(&write.bytes).await.is_err() {
                        return;
                    }
                    if let Some(done) = write.done {
                        if sink.flush().await.is_err() {
                            return;
                        }
                        let _ = done.send(());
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
            out: LineReader::new(stdout, ExecStream::Stdout),
            err: LineReader::new(stderr, ExecStream::Stderr),
            out_eof: false,
            err_eof: false,
            drain_deadline: None,
            writer,
            stdin_tx,
            tree: None,
        }))
    }
}

struct StdinWrite {
    bytes: Vec<u8>,
    done: Option<oneshot::Sender<()>>,
}

/// A local child process and its output line streams.
struct LocalProcess {
    child: Child,
    out: LineReader<ChildStdout>,
    err: LineReader<ChildStderr>,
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
    stdin_tx: Option<mpsc::Sender<StdinWrite>>,
    /// The child and its descendants, once [`Self::collect`] has found
    /// them.
    tree: Option<ProcessTree>,
}

impl LocalProcess {
    async fn queue_stdin(
        &mut self,
        bytes: &[u8],
        done: Option<oneshot::Sender<()>>,
    ) -> io::Result<()> {
        let Some(tx) = &self.stdin_tx else {
            return Err(io::Error::other("process stdin is not writable"));
        };
        let slot = tx
            .reserve()
            .await
            .map_err(|_| io::Error::other("process stdin is closed"))?;
        // The writer can still be waiting on the queue after the child exits.
        if self.child.try_wait()?.is_some() {
            return Err(io::Error::other("process stdin is closed"));
        }
        slot.send(StdinWrite {
            bytes: bytes.to_vec(),
            done,
        });
        Ok(())
    }

    async fn collect(&mut self) {
        if self.tree.is_none()
            && let Some(pid) = self.child.id()
        {
            match ProcessTree::find(pid.cast_signed(), None).await {
                Ok(tree) => self.tree = tree,
                Err(error) => {
                    tracing::warn!(pid, %error, "cannot look up the descendants of a process");
                }
            }
        }
        if let Some(tree) = &mut self.tree {
            tree.refresh().await;
        }
    }
}

#[async_trait]
impl RunningProcess for LocalProcess {
    async fn next_line(&mut self) -> Result<Option<OutputLine>, ProcessError> {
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
                    Some(line) => return Ok(Some(line)),
                    None => self.err_eof = true,
                }
                continue;
            }
            // next_line is cancel-safe, so whichever branch loses the
            // race leaves its stream intact for the next call.
            tokio::select! {
                line = self.out.next_line() => match line? {
                    Some(line) => return Ok(Some(line)),
                    None => self.out_eof = true,
                },
                line = self.err.next_line(), if !self.err_eof => match line? {
                    Some(line) => return Ok(Some(line)),
                    None => self.err_eof = true,
                },
            }
        }
    }

    async fn write_stdin(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.queue_stdin(bytes, None).await
    }

    async fn write_stdin_confirmed(&mut self, bytes: &[u8]) -> io::Result<()> {
        let (done, written) = oneshot::channel();
        self.queue_stdin(bytes, Some(done)).await?;
        written
            .await
            .map_err(|_| io::Error::other("process stdin is closed"))
    }

    async fn wait(&mut self) -> io::Result<bool> {
        // The descendants are out of reach once the process has exited, so
        // they are looked up while an interactive stdin still holds it.
        // Then stdin has to close: a process blocked on it needs the EOF.
        self.collect().await;
        drop(self.stdin_tx.take());
        let status = self.child.wait().await?;
        if let Some(tree) = &mut self.tree {
            tree.kill().await;
        }
        if let Some(writer) = self.writer.take() {
            let _ = writer.await;
        }
        Ok(status.success())
    }

    async fn terminate(&mut self) {
        self.collect().await;
        drop(self.stdin_tx.take());
        if let Some(writer) = self.writer.take() {
            writer.abort();
        }
        if let Some(tree) = &mut self.tree {
            tree.stop().await;
        }
        let _ = self.child.start_kill();
        let _ = tokio::time::timeout(REAP_WAIT, self.child.wait()).await;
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

    async fn recycle(&self, sid: &str) -> io::Result<bool> {
        let destroyed = self.registry.destroy_session(sid).await;
        destroyed.map_err(io::Error::other)
    }
}

/// Cuts the bytes of one stream into lines, each without its line ending
/// and with invalid UTF-8 replaced.
struct LineSplitter {
    stream: ExecStream,
    buf: Vec<u8>,
    /// Where the first line not yet returned starts.
    start: usize,
    /// How far the search for a newline has come.
    searched: usize,
}

impl LineSplitter {
    fn new(stream: ExecStream) -> Self {
        Self {
            stream,
            buf: Vec::new(),
            start: 0,
            searched: 0,
        }
    }

    fn push(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    /// The next complete line, or `None` until more bytes arrive. A line
    /// over the cap is an error, complete or not, and empties the buffer.
    fn next_line(&mut self) -> Result<Option<OutputLine>, ProcessError> {
        let newline = self.buf[self.searched..].iter().position(|b| *b == b'\n');
        let end = newline.map_or(self.buf.len(), |at| self.searched + at);
        if end - self.start > LINE_CAP_MIB << 20 {
            *self = Self::new(self.stream);
            return Err(ProcessError::LineTooLong {
                stream: self.stream,
            });
        }
        if newline.is_none() {
            // The rest moves to a buffer of its own size, so a long line
            // does not hold its memory after it was returned.
            if self.start > 0 {
                self.buf = self.buf.split_off(self.start);
                self.start = 0;
            }
            self.searched = self.buf.len();
            return Ok(None);
        }
        let line = &self.buf[self.start..end];
        let line = self.line(line.strip_suffix(b"\r").unwrap_or(line));
        self.start = end + 1;
        self.searched = self.start;
        Ok(Some(line))
    }

    /// What is left at the end of the stream, once [`Self::next_line`]
    /// has returned `None`.
    fn remainder(&mut self) -> Option<OutputLine> {
        let rest = std::mem::replace(self, Self::new(self.stream));
        (!rest.buf.is_empty()).then(|| rest.line(&rest.buf))
    }

    fn line(&self, bytes: &[u8]) -> OutputLine {
        OutputLine {
            stream: self.stream,
            text: String::from_utf8_lossy(bytes).into_owned(),
        }
    }
}

/// The lines of one pipe of a local process.
struct LineReader<R> {
    pipe: BufReader<R>,
    lines: LineSplitter,
}

impl<R: AsyncRead + Unpin> LineReader<R> {
    fn new(pipe: R, stream: ExecStream) -> Self {
        Self {
            pipe: BufReader::new(pipe),
            lines: LineSplitter::new(stream),
        }
    }

    /// The next line, or `None` at the end of the pipe. Cancel-safe: the
    /// bytes move to the splitter without an await in between.
    async fn next_line(&mut self) -> Result<Option<OutputLine>, ProcessError> {
        loop {
            if let Some(line) = self.lines.next_line()? {
                return Ok(Some(line));
            }
            let bytes = self.pipe.fill_buf().await?;
            if bytes.is_empty() {
                return Ok(self.lines.remainder());
            }
            self.lines.push(bytes);
            let read = bytes.len();
            self.pipe.consume(read);
        }
    }
}

/// One sandbox exec adapted to a line stream: stdout and stderr chunks
/// buffer per stream until a line boundary.
struct SandboxProcess {
    handle: Box<dyn ExecHandle>,
    out: LineSplitter,
    err: LineSplitter,
    eof: bool,
}

impl SandboxProcess {
    fn new(handle: Box<dyn ExecHandle>) -> Self {
        Self {
            handle,
            out: LineSplitter::new(ExecStream::Stdout),
            err: LineSplitter::new(ExecStream::Stderr),
            eof: false,
        }
    }
}

#[async_trait]
impl RunningProcess for SandboxProcess {
    async fn next_line(&mut self) -> Result<Option<OutputLine>, ProcessError> {
        loop {
            for lines in [&mut self.out, &mut self.err] {
                if let Some(line) = lines.next_line()? {
                    return Ok(Some(line));
                }
            }
            if self.eof {
                return Ok(self.out.remainder().or_else(|| self.err.remainder()));
            }
            // Chunks land in the buffer before any further await, so a
            // cancelled read loses nothing.
            match self.handle.next_chunk().await {
                Ok(Some(chunk)) => match chunk.stream {
                    ExecStream::Stdout => self.out.push(&chunk.bytes),
                    ExecStream::Stderr => self.err.push(&chunk.bytes),
                },
                Ok(None) => self.eof = true,
                Err(source) => return Err(io::Error::other(source).into()),
            }
        }
    }

    async fn write_stdin(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.handle
            .write_stdin(bytes)
            .await
            .map_err(io::Error::other)
    }

    async fn write_stdin_confirmed(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.handle
            .write_stdin_confirmed(bytes)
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
    use ctx_sandbox::{ExecChunk, SandboxError};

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

    const CAP: usize = 16 << 20;

    /// Every line the chunks make, up to the end or the first error.
    async fn read(chunks: Vec<ExecChunk>) -> Result<Vec<OutputLine>, String> {
        let mut process = SandboxProcess::new(Box::new(ScriptedExec {
            chunks: chunks.into(),
        }));
        let mut lines = Vec::new();
        while let Some(next) = process.next_line().await.map_err(|e| e.to_string())? {
            lines.push(next);
        }
        Ok(lines)
    }

    #[tokio::test]
    async fn lines_split_the_same_one_byte_at_a_time() {
        let text = "\u{f1}\u{20ac}\r\n\n\u{1f980} b\nrest\u{20ac}";
        let expected: Vec<_> = ["\u{f1}\u{20ac}", "", "\u{1f980} b", "rest\u{20ac}"]
            .map(|text| line(ExecStream::Stdout, text))
            .into();
        for size in 1..=text.len() {
            let chunks = text.as_bytes().chunks(size).map(|bytes| ExecChunk {
                stream: ExecStream::Stdout,
                bytes: bytes.to_vec(),
            });
            assert_eq!(read(chunks.collect()).await.unwrap(), expected, "{size}");
        }
    }

    #[tokio::test]
    async fn a_line_may_reach_the_cap_and_not_pass_it() {
        for stream in [ExecStream::Stdout, ExecStream::Stderr] {
            for end in ["", "\n"] {
                let full = "x".repeat(CAP);
                for size in [CAP + 1, 65_536] {
                    let chunks = |text: &str| {
                        let chunks = text.as_bytes().chunks(size).map(<[u8]>::to_vec);
                        chunks.map(|bytes| ExecChunk { stream, bytes }).collect()
                    };
                    let lines = read(chunks(&format!("a\n{full}{end}"))).await.unwrap();
                    assert_eq!(lines.len(), 2);
                    assert!(lines[1] == line(stream, &full));

                    let refused = read(chunks(&format!("{full}x{end}"))).await.unwrap_err();
                    assert!(refused.contains("16 MiB"), "{refused}");
                }
            }
        }
    }

    #[tokio::test]
    async fn a_local_line_may_reach_the_cap_and_not_pass_it() {
        for (bytes, redirect) in [(CAP, ""), (CAP + 1, ""), (CAP, ">&2"), (CAP + 1, ">&2")] {
            let script = format!("head -c {bytes} /dev/zero | tr '\\0' x {redirect}; echo >&2");
            let spec = ExecSpec::Sandbox {
                argv: vec!["sh".to_owned(), "-c".to_owned(), script],
                env: Vec::new(),
                cwd: None,
                stdin: None,
                interactive: false,
                tty: false,
            };
            let mut process = LocalProcessRunner::new().spawn("s1", &spec).await.unwrap();
            let read = loop {
                match process.next_line().await {
                    Ok(Some(line)) if line.text.is_empty() => {}
                    read => break read,
                }
            };
            if bytes == CAP {
                assert_eq!(read.unwrap().unwrap().text.len(), CAP);
            } else {
                assert!(read.unwrap_err().to_string().contains("16 MiB"));
            }
            process.terminate().await;
        }
    }

    #[tokio::test]
    async fn invalid_utf8_from_a_local_process_is_replaced() {
        let spec = ExecSpec::Sandbox {
            argv: vec![
                "sh".to_owned(),
                "-c".to_owned(),
                "printf 'a\\377b\\nnext\\n'".to_owned(),
            ],
            env: Vec::new(),
            cwd: None,
            stdin: None,
            interactive: false,
            tty: false,
        };
        let mut process = LocalProcessRunner::new().spawn("s1", &spec).await.unwrap();
        for text in ["a\u{fffd}b", "next"] {
            let next = process.next_line().await.unwrap();
            assert_eq!(next, Some(line(ExecStream::Stdout, text)));
        }
        assert_eq!(process.next_line().await.unwrap(), None);
    }
}
