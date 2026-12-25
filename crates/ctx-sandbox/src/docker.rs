//! The Docker sandbox driver: bollard over the daemon `DOCKER_HOST`
//! names, defaulting to the local socket.

use std::collections::HashMap;
use std::io;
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
use tokio::time::error::Elapsed;
use tokio::time::{Instant, sleep, timeout};
use tokio_util::task::AbortOnDropHandle;

use super::{
    ExecChunk, ExecHandle, ExecSpec, ExecStream, ProcessTree, SANDBOX_UID, SESSION_LABEL,
    STATE_DIR_LABEL, STATE_LABEL, SandboxDriver, SandboxError, SandboxId, SandboxInfo, SandboxSpec,
};

/// How often an exec is inspected again while its state settles.
const INSPECT_POLL: Duration = Duration::from_millis(50);

/// How long Docker may take to answer one look at an exec before the look
/// is repeated.
const ANSWER_WAIT: Duration = Duration::from_secs(3);

/// The pause after a look that failed.
const RETRY_WAIT: Duration = Duration::from_millis(500);

/// How long the search for an exec's process goes on.
const SEARCH_LIMIT: Duration = Duration::from_mins(1);

/// How long a kill waits for the search.
const KILL_SEARCH: Duration = Duration::from_secs(6);

/// The same for a wait, which closes stdin only after it and has callers
/// that give the exit five seconds.
const WAIT_SEARCH: Duration = Duration::from_secs(2);

/// How long an exec whose process is gone may still be reported as running.
const END_WAIT: Duration = Duration::from_millis(500);

/// How long an exec whose output has ended may be reported as not running
/// and without an exit code.
const CODE_WAIT: Duration = Duration::from_secs(1);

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
        let target = Target {
            docker: self.docker.clone(),
            container: id.as_str().to_owned(),
            exec: exec.id,
        };
        Ok(Box::new(DockerExec {
            search: Some(target.start_search()),
            target,
            output,
            writer,
            stdin_tx,
            tree: None,
            warned: false,
        }))
    }

    async fn destroy(&self, id: &SandboxId) -> Result<(), SandboxError> {
        let removed = self
            .docker
            .remove_container(id.as_str(), Some(force_remove()))
            .await;
        match removed {
            Err(bollard::errors::Error::DockerResponseServerError {
                status_code: 404, ..
            }) => Ok(()),
            removed => Ok(removed?),
        }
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
    target: Target,
    output: Pin<Box<dyn Stream<Item = Result<LogOutput, bollard::errors::Error>> + Send>>,
    /// The stdin writer; it ends on its own once the payload is written
    /// (interactive: once the write queue closes) or the exec stream
    /// closes.
    writer: Option<tokio::task::JoinHandle<()>>,
    /// The interactive write queue; dropping it closes the exec's stdin.
    stdin_tx: Option<mpsc::Sender<Vec<u8>>>,
    /// The search for the exec's process. It starts with the exec, while
    /// Docker is known to answer, and ends with this handle.
    search: Option<AbortOnDropHandle<Result<Search, Elapsed>>>,
    /// The exec's processes, once the search has found them.
    tree: Option<ProcessTree>,
    /// Whether a failed search has been logged.
    warned: bool,
}

impl DockerExec {
    /// Brings the tree up to date, waiting for the search within the
    /// limit. Returns whether the search is still without an answer.
    async fn collect(&mut self, limit: Duration) -> bool {
        if self.tree.is_none() {
            let answer = async {
                loop {
                    let search = self
                        .search
                        .get_or_insert_with(|| self.target.start_search());
                    let found = search.await;
                    self.search = None;
                    match found {
                        // Docker may have reported the exec's end only
                        // after the search.
                        Ok(Ok(Search::Hidden)) => {
                            return match self.target.look().await {
                                Ok(Look::Found(tree)) => Search::Found(tree),
                                Ok(Look::Over) => Search::Over,
                                _ => Search::Hidden,
                            };
                        }
                        Ok(Ok(found)) => return found,
                        // An earlier search that gave up says nothing
                        // about Docker now.
                        Ok(Err(_)) | Err(_) => {}
                    }
                }
            };
            match timeout(limit, answer).await {
                Ok(Search::Found(tree)) => self.tree = Some(tree),
                Ok(Search::Over) => {}
                Ok(Search::Hidden) if self.warned => {}
                Ok(Search::Hidden) => {
                    self.warned = true;
                    self.target.warn_unfound();
                }
                Err(_) => return true,
            }
        }
        if let Some(tree) = &mut self.tree {
            tree.refresh().await;
        }
        false
    }
}

/// How the search for an exec's process ends.
enum Search {
    Found(ProcessTree),
    /// The exec is over.
    Over,
    /// The exec runs, and its process is not among those this one sees.
    Hidden,
}

/// What one look at an exec shows.
enum Look {
    Found(ProcessTree),
    /// Docker answers the start request before it reports the exec as
    /// running, and reports that before it knows the pid.
    Starting,
    /// No process of the container has the pid.
    Missing,
    /// The exec has an exit code, or its record is gone.
    Over,
}

/// Names an exec to Docker, which has no endpoint to kill one and reports
/// its pid in the pid namespace of its own host. Only a daemon that sees
/// that namespace can find the process.
#[derive(Clone)]
struct Target {
    docker: Docker,
    container: String,
    exec: String,
}

impl Target {
    fn start_search(&self) -> AbortOnDropHandle<Result<Search, Elapsed>> {
        let target = self.clone();
        AbortOnDropHandle::new(tokio::spawn(async move { target.search().await }))
    }

    /// Looks until there is an answer or [`SEARCH_LIMIT`] is reached.
    async fn search(&self) -> Result<Search, Elapsed> {
        timeout(SEARCH_LIMIT, async {
            let mut missing_since = None;
            loop {
                match timeout(ANSWER_WAIT, self.look()).await {
                    Ok(Ok(Look::Found(tree))) => return Search::Found(tree),
                    Ok(Ok(Look::Over)) => return Search::Over,
                    Ok(Ok(Look::Starting)) => sleep(INSPECT_POLL).await,
                    Ok(Ok(Look::Missing)) => {
                        let since = *missing_since.get_or_insert_with(Instant::now);
                        if since.elapsed() >= END_WAIT {
                            return Search::Hidden;
                        }
                        sleep(INSPECT_POLL).await;
                    }
                    Ok(Err(_)) | Err(_) => sleep(RETRY_WAIT).await,
                }
            }
        })
        .await
    }

    async fn look(&self) -> io::Result<Look> {
        let inspect = match self.docker.inspect_exec(&self.exec).await {
            // The record goes away with the container.
            Err(bollard::errors::Error::DockerResponseServerError {
                status_code: 404, ..
            }) => return Ok(Look::Over),
            inspect => inspect.map_err(io::Error::other)?,
        };
        if inspect.running != Some(true) {
            return Ok(if inspect.exit_code.is_some() {
                Look::Over
            } else {
                Look::Starting
            });
        }
        let Some(pid) = inspect.pid.filter(|pid| *pid > 0) else {
            return Ok(Look::Starting);
        };
        let container = self
            .docker
            .inspect_container(&self.container, None)
            .await
            .map_err(io::Error::other)?;
        let init = container.state.and_then(|state| state.pid).unwrap_or(0);
        let cgroup = match tokio::fs::read_to_string(format!("/proc/{init}/cgroup")).await {
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Look::Missing),
            cgroup => cgroup?,
        };
        if !names_container(&cgroup, &self.container) {
            return Ok(Look::Missing);
        }
        let pid = i32::try_from(pid).map_err(io::Error::other)?;
        let tree = ProcessTree::find(pid, Some(cgroup)).await?;
        Ok(tree.map_or(Look::Missing, Look::Found))
    }

    /// Stops the exec once Docker answers again.
    async fn stop_later(self) {
        match self.search().await {
            Ok(Search::Found(mut tree)) => tree.stop().await,
            Ok(Search::Over) => {}
            Ok(Search::Hidden) | Err(_) => self.warn_unfound(),
        }
    }

    fn warn_unfound(&self) {
        tracing::warn!(
            exec = %self.exec,
            container = %self.container,
            "cannot find the exec's process in its container, so it is not signalled"
        );
    }
}

/// Whether a `/proc/<pid>/cgroup` text is that of a process of the
/// container. Inside another container every process can read as being in
/// the root cgroup, which proves nothing.
fn names_container(cgroup: &str, container: &str) -> bool {
    !container.is_empty() && cgroup.contains(container)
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
        // The descendants are out of reach once the process has exited, so
        // they are looked up while an interactive stdin still holds it.
        // Then stdin has to close: a process blocked on it would never
        // exit, and the writer never end.
        self.collect(WAIT_SEARCH).await;
        drop(self.stdin_tx.take());
        while self.next_chunk().await?.is_some() {}
        if let Some(writer) = self.writer.take() {
            let _ = writer.await;
        }
        let drained = Instant::now();
        loop {
            let inspect = self.target.docker.inspect_exec(&self.target.exec).await?;
            if inspect.running != Some(true)
                && (inspect.exit_code.is_some() || drained.elapsed() >= CODE_WAIT)
            {
                if let Some(tree) = &mut self.tree {
                    tree.kill().await;
                }
                return inspect.exit_code.ok_or(SandboxError::NoExitCode);
            }
            sleep(INSPECT_POLL).await;
        }
    }

    async fn kill(&mut self) {
        let unanswered = self.collect(KILL_SEARCH).await;
        drop(self.stdin_tx.take());
        if let Some(writer) = self.writer.take() {
            writer.abort();
        }
        if let Some(tree) = &mut self.tree {
            tree.stop().await;
        } else if unanswered {
            // Left alone, the exec would run beside the next one.
            tokio::spawn(self.target.clone().stop_later());
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::UnixListener;

    use super::{DockerDriver, container_body, exec_config, names_container};
    use crate::{
        BindMount, ExecSpec, MountMode, SandboxDriver, SandboxError, SandboxId, SandboxSpec,
    };

    /// What a removal comes to when Docker answers it with that status.
    async fn removal_answered(status: &str) -> Result<(), SandboxError> {
        let dir = tempfile::tempdir().expect("the socket dir should create");
        let socket = dir.path().join("docker.sock");
        let listener = UnixListener::bind(&socket).expect("the socket should bind");
        let driver = DockerDriver::connect_host(&format!("unix://{}", socket.display()))
            .expect("the endpoint should parse");
        let answer = format!(
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: 15\r\n\
             Connection: close\r\n\r\n{{\"message\":\"m\"}}"
        );
        let docker = async {
            let (mut client, _) = listener.accept().await.expect("the driver should connect");
            let mut request = [0; 4096];
            let read = client.read(&mut request).await.expect("a request");
            assert!(request[..read].starts_with(b"DELETE "));
            client
                .write_all(answer.as_bytes())
                .await
                .expect("the answer should go out");
        };
        let id = SandboxId::new("c1");
        let (removed, ()) = tokio::join!(driver.destroy(&id), docker);
        removed
    }

    #[tokio::test]
    async fn a_container_that_is_gone_counts_as_removed() {
        removal_answered("404 Not Found")
            .await
            .expect("nothing is left to remove");
        removal_answered("500 Internal Server Error")
            .await
            .expect_err("the container may still be there");
    }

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
    fn only_a_cgroup_that_names_the_container_is_the_containers() {
        let id = "3f1c".repeat(16);
        let other = "a07b".repeat(16);
        let scope = |id: &str| format!("0::/system.slice/docker-{id}.scope\n");
        assert!(names_container(&scope(&id), &id));
        assert!(names_container(&format!("0::/docker/{id}\n"), &id));
        assert!(!names_container(&scope(&other), &id));
        assert!(!names_container("0::/\n", &id));
        assert!(!names_container("0::/\n", ""));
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
