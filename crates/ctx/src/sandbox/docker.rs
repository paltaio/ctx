//! The Docker sandbox driver: bollard over the daemon `DOCKER_HOST`
//! names, defaulting to the local socket.

use std::collections::HashMap;
use std::path::PathBuf;
use std::pin::Pin;
use std::time::Duration;

use async_trait::async_trait;
use bollard::Docker;
use bollard::container::LogOutput;
use bollard::exec::StartExecResults;
use bollard::models::{ContainerCreateBody, ContainerSummaryStateEnum, ExecConfig, HostConfig};
use bollard::query_parameters::{
    CreateContainerOptions, ListContainersOptionsBuilder, RemoveContainerOptionsBuilder,
    StartContainerOptions,
};
use futures_util::{Stream, StreamExt};
use tokio::io::AsyncWriteExt;
use tokio::sync::mpsc;
use tokio::time::{Instant, sleep};

use super::{
    ExecChunk, ExecHandle, ExecStream, SANDBOX_UID, SESSION_LABEL, STATE_DIR_LABEL, STATE_LABEL,
    SandboxDriver, SandboxError, SandboxId, SandboxInfo, SandboxSpec,
};
use crate::engine::ExecSpec;

/// The grace a killed exec gets between SIGTERM and SIGKILL.
const TERM_GRACE: Duration = Duration::from_secs(2);

/// How often a signaled exec is re-inspected while it is dying.
const KILL_POLL: Duration = Duration::from_millis(50);

/// How long a kill waits for the daemon to report a just-started exec's
/// pid before giving up.
const PID_WAIT: Duration = Duration::from_secs(5);

/// How many stdin writes may queue on an interactive exec.
const STDIN_QUEUE: usize = 16;

/// Drives sandboxes through the Docker Engine API.
pub struct DockerDriver {
    docker: Docker,
}

impl DockerDriver {
    /// Connects to the daemon `DOCKER_HOST` names, or the default local
    /// socket when the variable is unset.
    ///
    /// # Errors
    ///
    /// Returns an error when the endpoint cannot be parsed.
    pub fn connect() -> Result<Self, SandboxError> {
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
    pub fn connect_host(host: &str) -> Result<Self, SandboxError> {
        Ok(Self {
            docker: Docker::connect_with_host(host)?,
        })
    }
}

#[async_trait]
impl SandboxDriver for DockerDriver {
    async fn create(&self, spec: &SandboxSpec) -> Result<SandboxId, SandboxError> {
        let created = self
            .docker
            .create_container(None::<CreateContainerOptions>, container_body(spec))
            .await?;
        if let Err(err) = self
            .docker
            .start_container(&created.id, None::<StartContainerOptions>)
            .await
        {
            let _ = self
                .docker
                .remove_container(&created.id, Some(force_remove()))
                .await;
            return Err(err.into());
        }
        Ok(SandboxId::new(created.id))
    }

    async fn exec(
        &self,
        id: &SandboxId,
        e: &ExecSpec,
    ) -> Result<Box<dyn ExecHandle>, SandboxError> {
        let exec = self
            .docker
            .create_exec(id.as_str(), exec_config(e)?)
            .await?;
        let StartExecResults::Attached { output, mut input } =
            self.docker.start_exec(&exec.id, None).await?
        else {
            return Err(SandboxError::Detached);
        };
        // Written concurrently with the output reads: a process that
        // emits output before draining its stdin must not stall the
        // stream. Shutting the writer down closes the exec's stdin.
        let payload = stdin_payload(e);
        let mut stdin_tx = None;
        let writer = if is_interactive(e) {
            let (tx, mut rx) = mpsc::channel::<Vec<u8>>(STDIN_QUEUE);
            if let Some(payload) = payload {
                // The queue is fresh, so this first send cannot block.
                let _ = tx.send(payload.into_bytes()).await;
            }
            stdin_tx = Some(tx);
            Some(tokio::spawn(async move {
                while let Some(bytes) = rx.recv().await {
                    if input.write_all(&bytes).await.is_err() {
                        break;
                    }
                    let _ = input.flush().await;
                }
                let _ = input.shutdown().await;
            }))
        } else {
            payload.map(|payload| {
                tokio::spawn(async move {
                    let _ = input.write_all(payload.as_bytes()).await;
                    let _ = input.shutdown().await;
                })
            })
        };
        Ok(Box::new(DockerExec {
            docker: self.docker.clone(),
            exec_id: exec.id,
            output,
            writer,
            stdin_tx,
        }))
    }

    async fn destroy(&self, id: &SandboxId) -> Result<(), SandboxError> {
        self.docker
            .remove_container(id.as_str(), Some(force_remove()))
            .await?;
        Ok(())
    }

    async fn list(&self, label_filters: &[String]) -> Result<Vec<SandboxInfo>, SandboxError> {
        let terms: Vec<&str> = label_filters.iter().map(String::as_str).collect();
        let filters = HashMap::from([("label", terms)]);
        let options = ListContainersOptionsBuilder::default()
            .all(true)
            .filters(&filters)
            .build();
        let summaries = self.docker.list_containers(Some(options)).await?;
        Ok(summaries
            .into_iter()
            .filter_map(|summary| {
                let id = summary.id?;
                let label = |key: &str| {
                    summary
                        .labels
                        .as_ref()
                        .and_then(|labels| labels.get(key).cloned())
                };
                Some(SandboxInfo {
                    id: SandboxId::new(id),
                    session: label(SESSION_LABEL),
                    state_dir: label(STATE_DIR_LABEL),
                    mounts: summary
                        .mounts
                        .iter()
                        .flatten()
                        .filter(|m| m.typ.as_deref() == Some("bind"))
                        .filter_map(|m| m.source.as_deref().map(PathBuf::from))
                        .collect(),
                    running: summary.state == Some(ContainerSummaryStateEnum::RUNNING),
                })
            })
            .collect())
    }
}

/// Translates a spec into a container create body.
fn container_body(spec: &SandboxSpec) -> ContainerCreateBody {
    let mut labels = HashMap::from([
        (SESSION_LABEL.to_owned(), spec.session.clone()),
        (STATE_LABEL.to_owned(), spec.state_hash.clone()),
    ]);
    if !spec.state_dir_digest.is_empty() {
        labels.insert(STATE_DIR_LABEL.to_owned(), spec.state_dir_digest.clone());
    }
    labels.extend(spec.extra_labels.iter().cloned());
    let binds = spec
        .mounts
        .iter()
        .map(|m| {
            let mode = match m.mode {
                super::MountMode::ReadOnly => "ro",
                super::MountMode::ReadWrite => "rw",
            };
            format!("{}:{}:{mode}", m.host.display(), m.container)
        })
        .collect();
    ContainerCreateBody {
        image: Some(spec.image.clone()),
        cmd: Some(spec.command.clone()),
        user: Some(SANDBOX_UID.to_string()),
        labels: Some(labels),
        host_config: Some(HostConfig {
            network_mode: Some("none".to_owned()),
            binds: Some(binds),
            // exec because engines extract bundled native libraries into
            // /tmp and dlopen them; Docker's default flags add noexec.
            tmpfs: Some(HashMap::from([(
                "/tmp".to_owned(),
                "rw,exec,nosuid,nodev".to_owned(),
            )])),
            memory: Some(i64::from(spec.memory_mib) * 1024 * 1024),
            pids_limit: Some(i64::from(spec.pids)),
            ..Default::default()
        }),
        ..Default::default()
    }
}

/// Translates an [`ExecSpec`] into an attached, streaming exec.
fn exec_config(spec: &ExecSpec) -> Result<ExecConfig, SandboxError> {
    let ExecSpec::Sandbox {
        argv,
        env,
        cwd,
        stdin,
        interactive,
        tty,
    } = spec
    else {
        return Err(SandboxError::NoProcess);
    };
    if argv.is_empty() {
        return Err(SandboxError::NoProcess);
    }
    Ok(ExecConfig {
        attach_stdin: (stdin.is_some() || *interactive).then_some(true),
        attach_stdout: Some(true),
        attach_stderr: Some(true),
        tty: (*tty).then_some(true),
        cmd: Some(argv.clone()),
        env: Some(env.iter().map(|(k, v)| format!("{k}={v}")).collect()),
        working_dir: cwd.clone(),
        ..Default::default()
    })
}

/// The stdin payload of a sandbox exec spec, if any.
fn stdin_payload(spec: &ExecSpec) -> Option<String> {
    match spec {
        ExecSpec::Sandbox { stdin, .. } => stdin.clone(),
        ExecSpec::HostTask => None,
    }
}

/// Whether a spec asks for an open, writable stdin.
fn is_interactive(spec: &ExecSpec) -> bool {
    matches!(
        spec,
        ExecSpec::Sandbox {
            interactive: true,
            ..
        }
    )
}

fn force_remove() -> bollard::query_parameters::RemoveContainerOptions {
    RemoveContainerOptionsBuilder::default().force(true).build()
}

/// One attached exec and the demultiplexed output stream Docker returns
/// for it.
struct DockerExec {
    docker: Docker,
    exec_id: String,
    output: Pin<Box<dyn Stream<Item = Result<LogOutput, bollard::errors::Error>> + Send>>,
    /// The stdin writer; it ends on its own once the payload is written
    /// (interactive: once the write queue closes) or the exec stream
    /// closes.
    writer: Option<tokio::task::JoinHandle<()>>,
    /// The interactive write queue; dropping it closes the exec's stdin.
    stdin_tx: Option<mpsc::Sender<Vec<u8>>>,
}

/// The exec process's pid while it runs, in the daemon host's pid
/// namespace, or `None` when the process is already gone.
///
/// The daemon reports `Running` before it fills in `Pid`, and pid 0 must
/// never reach `kill(2)` (it would signal this process's own group), so
/// this polls until a positive pid or a finished exec appears.
async fn live_host_pid(docker: &Docker, exec_id: &str) -> Option<i32> {
    let deadline = Instant::now() + PID_WAIT;
    loop {
        let inspect = docker.inspect_exec(exec_id).await.ok()?;
        if let Some(pid) = inspect.pid
            && pid > 0
        {
            if inspect.running == Some(true) {
                return i32::try_from(pid).ok();
            }
            return None;
        }
        if inspect.running != Some(true) || Instant::now() >= deadline {
            return None;
        }
        sleep(KILL_POLL).await;
    }
}

async fn running(docker: &Docker, exec_id: &str) -> bool {
    docker
        .inspect_exec(exec_id)
        .await
        .is_ok_and(|inspect| inspect.running == Some(true))
}

#[async_trait]
impl ExecHandle for DockerExec {
    async fn next_chunk(&mut self) -> Result<Option<ExecChunk>, SandboxError> {
        loop {
            return match self.output.next().await {
                None => Ok(None),
                Some(Err(err)) => Err(err.into()),
                Some(Ok(LogOutput::StdOut { message } | LogOutput::Console { message })) => {
                    Ok(Some(ExecChunk {
                        stream: ExecStream::Stdout,
                        bytes: message.into(),
                    }))
                }
                Some(Ok(LogOutput::StdErr { message })) => Ok(Some(ExecChunk {
                    stream: ExecStream::Stderr,
                    bytes: message.into(),
                })),
                Some(Ok(LogOutput::StdIn { .. })) => continue,
            };
        }
    }

    async fn write_stdin(&mut self, bytes: &[u8]) -> Result<(), SandboxError> {
        let Some(tx) = &self.stdin_tx else {
            return Err(SandboxError::NoStdin);
        };
        tx.send(bytes.to_vec())
            .await
            .map_err(|_| SandboxError::NoStdin)
    }

    async fn wait(&mut self) -> Result<i64, SandboxError> {
        // Close an interactive stdin first: a process blocked on it
        // would otherwise never exit, and the writer never end.
        drop(self.stdin_tx.take());
        while self.next_chunk().await?.is_some() {}
        if let Some(writer) = self.writer.take() {
            let _ = writer.await;
        }
        loop {
            let inspect = self.docker.inspect_exec(&self.exec_id).await?;
            if inspect.running != Some(true) {
                return inspect.exit_code.ok_or(SandboxError::NoExitCode);
            }
            sleep(KILL_POLL).await;
        }
    }

    // Docker has no exec-kill endpoint. The inspect-reported pid lives in
    // the daemon host's pid namespace and belongs to the same uid the exec
    // runs as, so a driver on that host signals it directly.
    async fn kill(&mut self) {
        drop(self.stdin_tx.take());
        if let Some(writer) = self.writer.take() {
            writer.abort();
        }
        let Some(pid) = live_host_pid(&self.docker, &self.exec_id).await else {
            return;
        };
        signal(pid, nix::sys::signal::Signal::SIGTERM);
        let deadline = Instant::now() + TERM_GRACE;
        while Instant::now() < deadline {
            if !running(&self.docker, &self.exec_id).await {
                return;
            }
            sleep(KILL_POLL).await;
        }
        signal(pid, nix::sys::signal::Signal::SIGKILL);
    }
}

fn signal(pid: i32, sig: nix::sys::signal::Signal) {
    let _ = nix::sys::signal::kill(nix::unistd::Pid::from_raw(pid), sig);
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::{container_body, exec_config};
    use crate::engine::ExecSpec;
    use crate::sandbox::{BindMount, MountMode, SandboxError, SandboxSpec};

    fn spec() -> SandboxSpec {
        SandboxSpec::new("ctx-sandbox:latest", "s-42", "hash-7")
    }

    #[test]
    fn the_container_is_isolated_no_network_non_root_limited() {
        let body = container_body(&spec());
        assert_eq!(body.image.as_deref(), Some("ctx-sandbox:latest"));
        assert_eq!(
            body.cmd,
            Some(vec!["ctx-shim".to_owned(), "init".to_owned()])
        );
        assert_eq!(body.user.as_deref(), Some("1000"));

        let host = body.host_config.expect("host config should be set");
        assert_eq!(host.network_mode.as_deref(), Some("none"));
        assert_eq!(host.memory, Some(2048 * 1024 * 1024));
        assert_eq!(host.pids_limit, Some(512));
        assert_eq!(
            host.tmpfs.expect("tmpfs should be set").get("/tmp"),
            Some(&"rw,exec,nosuid,nodev".to_owned())
        );
        assert_eq!(host.cap_add, None);
    }

    #[test]
    fn labels_carry_session_state_deployment_and_extras() {
        let mut s = spec();
        s.state_dir_digest = "0011aabbccdd".to_owned();
        s.extra_labels.push(("ctx.test".to_owned(), "1".to_owned()));
        let body = container_body(&s);
        let labels = body.labels.expect("labels should be set");
        assert_eq!(labels.get("ctx.session").map(String::as_str), Some("s-42"));
        assert_eq!(labels.get("ctx.state").map(String::as_str), Some("hash-7"));
        assert_eq!(
            labels.get("ctx.state_dir").map(String::as_str),
            Some("0011aabbccdd")
        );
        assert_eq!(labels.get("ctx.test").map(String::as_str), Some("1"));
    }

    #[test]
    fn mounts_render_as_binds_with_their_mode() {
        let mut s = spec();
        s.mounts = vec![
            BindMount {
                host: PathBuf::from("/data/ws"),
                container: "/workspace".to_owned(),
                mode: MountMode::ReadWrite,
            },
            BindMount {
                host: PathBuf::from("/data/bin"),
                container: "/ctx/bin".to_owned(),
                mode: MountMode::ReadOnly,
            },
        ];
        let host = container_body(&s)
            .host_config
            .expect("host config should be set");
        assert_eq!(
            host.binds,
            Some(vec![
                "/data/ws:/workspace:rw".to_owned(),
                "/data/bin:/ctx/bin:ro".to_owned(),
            ])
        );
    }

    #[test]
    fn an_exec_spec_becomes_an_attached_streaming_exec() {
        let config = exec_config(&ExecSpec::Sandbox {
            argv: vec!["claude".to_owned(), "-p".to_owned()],
            env: vec![("CTX_AGENT".to_owned(), "tok-1".to_owned())],
            cwd: Some("/workspace".to_owned()),
            stdin: None,
            interactive: false,
            tty: false,
        })
        .expect("a sandbox spec should translate");
        assert_eq!(config.attach_stdin, None);
        assert_eq!(config.attach_stdout, Some(true));
        assert_eq!(config.attach_stderr, Some(true));
        assert_eq!(config.tty, None);
        assert_eq!(config.cmd, Some(vec!["claude".to_owned(), "-p".to_owned()]));
        assert_eq!(config.env, Some(vec!["CTX_AGENT=tok-1".to_owned()]));
        assert_eq!(config.working_dir.as_deref(), Some("/workspace"));
    }

    #[test]
    fn a_stdin_payload_attaches_the_exec_stdin() {
        let config = exec_config(&ExecSpec::Sandbox {
            argv: vec!["claude".to_owned(), "-p".to_owned()],
            env: vec![],
            cwd: None,
            stdin: Some("count the machines".to_owned()),
            interactive: false,
            tty: false,
        })
        .expect("a sandbox spec should translate");
        assert_eq!(config.attach_stdin, Some(true));
    }

    #[test]
    fn an_interactive_exec_attaches_stdin_and_a_tty_when_asked() {
        let config = exec_config(&ExecSpec::Sandbox {
            argv: vec!["claude".to_owned(), "login".to_owned()],
            env: vec![],
            cwd: None,
            stdin: None,
            interactive: true,
            tty: true,
        })
        .expect("a sandbox spec should translate");
        assert_eq!(config.attach_stdin, Some(true));
        assert_eq!(config.tty, Some(true));
    }

    #[test]
    fn a_processless_spec_is_rejected() {
        assert!(matches!(
            exec_config(&ExecSpec::HostTask),
            Err(SandboxError::NoProcess)
        ));
        assert!(matches!(
            exec_config(&ExecSpec::Sandbox {
                argv: vec![],
                env: vec![],
                cwd: None,
                stdin: None,
                interactive: false,
                tty: false,
            }),
            Err(SandboxError::NoProcess)
        ));
    }
}
