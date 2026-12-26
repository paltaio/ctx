//! A recording in-memory [`SandboxDriver`] for fast recovery tests:
//! creates hand out sequential ids, destroys and execs are recorded, and
//! `list` returns a scripted inventory. Engine execs run the local
//! `ctx-fake-engine` binary so turns stream real output; anything else
//! (the quiesce shell, probes) is recorded and completes instantly
//! instead of running on the host.

use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use async_trait::async_trait;
use ctx::engine::ExecSpec;
use ctx::engine::fake::SCRIPT_ENV;
use ctx::sandbox::{
    ExecChunk, ExecHandle, ExecStream, SandboxDriver, SandboxError, SandboxId, SandboxInfo,
    SandboxSpec,
};
use std::sync::Arc;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, ChildStderr, ChildStdout, Command};
use tokio::sync::Semaphore;
use tokio::sync::mpsc;

pub(crate) struct FakeDriver {
    bin_dir: PathBuf,
    next: AtomicU64,
    pub(crate) created: Mutex<Vec<SandboxSpec>>,
    pub(crate) destroyed: Mutex<Vec<String>>,
    /// Every exec, as (sandbox id, spec), in invocation order.
    pub(crate) execs: Mutex<Vec<(String, ExecSpec)>>,
    /// What `list` reports.
    pub(crate) listing: Mutex<Vec<SandboxInfo>>,
    /// A fake-engine script played for execs that name another binary,
    /// so engine login flows run hermetically; without one such execs
    /// exit instantly.
    login_script: Mutex<Option<String>>,
    /// When set, `create` blocks on this semaphore, so a test can hold a
    /// session in provisioning. Opt-in; unset creates return at once. The
    /// gate has no permits, so creates wait until the test closes it.
    create_gate: Mutex<Option<Arc<Semaphore>>>,
}

impl FakeDriver {
    pub(crate) fn new() -> Self {
        let mut bin_dir = std::env::current_exe().unwrap();
        bin_dir.pop();
        bin_dir.pop();
        Self {
            bin_dir,
            next: AtomicU64::new(1),
            created: Mutex::new(Vec::new()),
            destroyed: Mutex::new(Vec::new()),
            execs: Mutex::new(Vec::new()),
            listing: Mutex::new(Vec::new()),
            login_script: Mutex::new(None),
            create_gate: Mutex::new(None),
        }
    }

    /// Arms the script played for execs that name another binary.
    pub(crate) fn set_login_script(&self, script: &str) {
        *self.login_script.lock().unwrap() = Some(script.to_owned());
    }

    /// Makes `create` block until the returned gate is released, so a test
    /// can hold a session in provisioning. Call [`Semaphore::close`] on the
    /// handle to let blocked (and later) creates through.
    pub(crate) fn gate_creates(&self) -> Arc<Semaphore> {
        let gate = Arc::new(Semaphore::new(0));
        *self.create_gate.lock().unwrap() = Some(Arc::clone(&gate));
        gate
    }

    pub(crate) fn destroyed_ids(&self) -> Vec<String> {
        self.destroyed.lock().unwrap().clone()
    }

    /// The execs recorded against one sandbox, as argv vectors.
    pub(crate) fn exec_argvs(&self, sandbox: &str) -> Vec<Vec<String>> {
        self.execs
            .lock()
            .unwrap()
            .iter()
            .filter(|(id, _)| id == sandbox)
            .filter_map(|(_, spec)| match spec {
                ExecSpec::Sandbox { argv, .. } => Some(argv.clone()),
                ExecSpec::HostTask => None,
            })
            .collect()
    }

    /// How many execs ran the fake engine, across every sandbox.
    pub(crate) fn engine_execs(&self) -> usize {
        self.execs
            .lock()
            .unwrap()
            .iter()
            .filter(|(_, spec)| {
                matches!(spec, ExecSpec::Sandbox { argv, .. }
                    if argv.first().is_some_and(|a| a == "ctx-fake-engine"))
            })
            .count()
    }
}

#[async_trait]
impl SandboxDriver for FakeDriver {
    async fn create(&self, spec: &SandboxSpec) -> Result<SandboxId, SandboxError> {
        let gate = self.create_gate.lock().unwrap().clone();
        if let Some(gate) = gate {
            // Closing the gate wakes waiters and lets later creates through;
            // the acquire result is irrelevant, only the blocking is.
            let _ = gate.acquire().await;
        }
        let id = format!("sb{}", self.next.fetch_add(1, Ordering::Relaxed));
        self.created.lock().unwrap().push(spec.clone());
        Ok(SandboxId::new(id))
    }

    async fn exec(
        &self,
        id: &SandboxId,
        e: &ExecSpec,
    ) -> Result<Box<dyn ExecHandle>, SandboxError> {
        self.execs
            .lock()
            .unwrap()
            .push((id.as_str().to_owned(), e.clone()));
        let ExecSpec::Sandbox { argv, env, .. } = e else {
            return Err(SandboxError::NoProcess);
        };
        let is_fake = argv.first().map(String::as_str) == Some("ctx-fake-engine");
        let script = if is_fake {
            None
        } else {
            let Some(script) = self.login_script.lock().unwrap().clone() else {
                return Ok(Box::new(InstantExit));
            };
            Some(script)
        };
        let interactive = matches!(
            e,
            ExecSpec::Sandbox {
                interactive: true,
                ..
            }
        );
        let mut command = Command::new(self.bin_dir.join("ctx-fake-engine"));
        match script {
            Some(script) => {
                command.env(SCRIPT_ENV, script);
            }
            None => {
                command
                    .args(&argv[1..])
                    .envs(env.iter().map(|(k, v)| (k, v)));
            }
        }
        let mut child = command
            .stdin(if interactive {
                Stdio::piped()
            } else {
                Stdio::null()
            })
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .map_err(|_| SandboxError::NoProcess)?;
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        // Mirrors the docker driver: writes ride a channel into a copier
        // task, and dropping the sender closes the child's stdin.
        let stdin_tx = child.stdin.take().map(|mut stdin| {
            let (tx, mut rx) = mpsc::channel::<Vec<u8>>(16);
            tokio::spawn(async move {
                while let Some(bytes) = rx.recv().await {
                    if stdin.write_all(&bytes).await.is_err() {
                        break;
                    }
                    let _ = stdin.flush().await;
                }
                let _ = stdin.shutdown().await;
            });
            tx
        });
        Ok(Box::new(ChildExec {
            child,
            stdout,
            stderr,
            stdin_tx,
        }))
    }

    async fn destroy(&self, id: &SandboxId) -> Result<(), SandboxError> {
        self.destroyed.lock().unwrap().push(id.as_str().to_owned());
        Ok(())
    }

    async fn list(&self, _label_filters: &[String]) -> Result<Vec<SandboxInfo>, SandboxError> {
        Ok(self.listing.lock().unwrap().clone())
    }
}

/// A recorded exec with no process behind it: no output, exit 0.
struct InstantExit;

#[async_trait]
impl ExecHandle for InstantExit {
    async fn next_chunk(&mut self) -> Result<Option<ExecChunk>, SandboxError> {
        Ok(None)
    }

    async fn wait(&mut self) -> Result<i64, SandboxError> {
        Ok(0)
    }

    async fn kill(&mut self) {}
}

/// Reads an output that is still open, and waits forever on one that has
/// ended.
async fn read_open(
    output: &mut Option<impl AsyncRead + Unpin>,
    buf: &mut [u8],
) -> std::io::Result<usize> {
    match output {
        Some(output) => output.read(buf).await,
        None => std::future::pending().await,
    }
}

/// A local child process adapted to the exec-handle stream.
struct ChildExec {
    child: Child,
    stdout: Option<ChildStdout>,
    stderr: Option<ChildStderr>,
    stdin_tx: Option<mpsc::Sender<Vec<u8>>>,
}

#[async_trait]
impl ExecHandle for ChildExec {
    async fn write_stdin(&mut self, bytes: &[u8]) -> Result<(), SandboxError> {
        let Some(tx) = &self.stdin_tx else {
            return Err(SandboxError::NoStdin);
        };
        tx.send(bytes.to_vec())
            .await
            .map_err(|_| SandboxError::NoStdin)
    }

    fn close_stdin(&mut self) -> Result<(), SandboxError> {
        match self.stdin_tx.take() {
            Some(tx) if !tx.is_closed() => Ok(()),
            _ => Err(SandboxError::NoStdin),
        }
    }

    async fn next_chunk(&mut self) -> Result<Option<ExecChunk>, SandboxError> {
        // Like Docker's, the stream ends once both outputs have ended.
        while self.stdout.is_some() || self.stderr.is_some() {
            let mut out = vec![0u8; 4096];
            let mut err = vec![0u8; 4096];
            let (stream, mut bytes, read) = tokio::select! {
                read = read_open(&mut self.stdout, &mut out) => (ExecStream::Stdout, out, read),
                read = read_open(&mut self.stderr, &mut err) => (ExecStream::Stderr, err, read),
            };
            let n = read.map_err(|_| SandboxError::NoExitCode)?;
            if n > 0 {
                bytes.truncate(n);
                return Ok(Some(ExecChunk { stream, bytes }));
            }
            match stream {
                ExecStream::Stdout => self.stdout = None,
                ExecStream::Stderr => self.stderr = None,
            }
        }
        Ok(None)
    }

    async fn wait(&mut self) -> Result<i64, SandboxError> {
        drop(self.stdin_tx.take());
        let status = self
            .child
            .wait()
            .await
            .map_err(|_| SandboxError::NoExitCode)?;
        Ok(i64::from(status.code().unwrap_or(-1)))
    }

    async fn kill(&mut self) {
        drop(self.stdin_tx.take());
        let _ = self.child.start_kill();
        let _ = self.child.wait().await;
    }
}
