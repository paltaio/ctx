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
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, ChildStdout, Command};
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
        }
    }

    /// Arms the script played for execs that name another binary.
    pub(crate) fn set_login_script(&self, script: &str) {
        *self.login_script.lock().unwrap() = Some(script.to_owned());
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
}

#[async_trait]
impl SandboxDriver for FakeDriver {
    async fn create(&self, spec: &SandboxSpec) -> Result<SandboxId, SandboxError> {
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
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .map_err(|_| SandboxError::NoProcess)?;
        let stdout = child.stdout.take();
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
            stdin_tx,
        }))
    }

    async fn destroy(&self, id: &SandboxId) -> Result<(), SandboxError> {
        self.destroyed.lock().unwrap().push(id.as_str().to_owned());
        Ok(())
    }

    async fn list(&self, _label_filter: &str) -> Result<Vec<SandboxInfo>, SandboxError> {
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

/// A local child process adapted to the exec-handle stream.
struct ChildExec {
    child: Child,
    stdout: Option<ChildStdout>,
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

    async fn next_chunk(&mut self) -> Result<Option<ExecChunk>, SandboxError> {
        let Some(stdout) = self.stdout.as_mut() else {
            return Ok(None);
        };
        let mut buf = vec![0u8; 4096];
        let n = stdout
            .read(&mut buf)
            .await
            .map_err(|_| SandboxError::NoExitCode)?;
        if n == 0 {
            self.stdout = None;
            return Ok(None);
        }
        buf.truncate(n);
        Ok(Some(ExecChunk {
            stream: ExecStream::Stdout,
            bytes: buf,
        }))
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
