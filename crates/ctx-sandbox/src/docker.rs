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
use tokio::sync::{mpsc, oneshot};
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

/// How long a kill waits for the search, and so does a failed start.
const KILL_SEARCH: Duration = Duration::from_secs(6);

/// The same for a wait, which closes stdin only after it and has callers
/// that give the exit five seconds.
const WAIT_SEARCH: Duration = Duration::from_secs(2);

/// How long a failed start waits while Docker reports no process for the
/// exec.
const START_WAIT: Duration = Duration::from_secs(1);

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
        let target = Target {
            docker: self.docker.clone(),
            container: id.as_str().to_owned(),
            exec: exec.id,
        };
        // Docker can start the process and its reply not get here. A task
        // of its own stops the process, since the caller can drop this
        // future at any point; that drops `started` unsent.
        let (started, start) = oneshot::channel();
        let abandoned = target.clone();
        let stop = tokio::spawn(async move {
            if start.await.is_err() {
                abandoned.stop_start().await;
            }
        });
        let attached = match self.docker.start_exec(&target.exec, None).await {
            Ok(StartExecResults::Attached { output, input }) => Ok((output, input)),
            Ok(StartExecResults::Detached) => Err(SandboxError::Detached),
            Err(err) if never_started(&err) => {
                let _ = started.send(());
                return Err(err.into());
            }
            Err(err) => Err(err.into()),
        };
        let (output, mut input) = match attached {
            Ok(attached) => attached,
            Err(err) => {
                drop(started);
                let _ = stop.await;
                return Err(err);
            }
        };
        // Written concurrently with the output reads: a process that
        // emits output before draining its stdin must not stall the
        // stream. Shutting the writer down closes the exec's stdin.
        let payload = stdin_payload(e);
        let mut stdin_tx = None;
        let writer = if is_interactive(e) {
            let (tx, mut rx) = mpsc::channel::<StdinWrite>(STDIN_QUEUE);
            if let Some(payload) = payload {
                // The queue is fresh, so this first send cannot block.
                let _ = tx
                    .send(StdinWrite {
                        bytes: payload.into_bytes(),
                        done: None,
                    })
                    .await;
            }
            stdin_tx = Some(tx);
            Some(tokio::spawn(async move {
                while let Some(write) = rx.recv().await {
                    if input.write_all(&write.bytes).await.is_err() || input.flush().await.is_err()
                    {
                        break;
                    }
                    if let Some(done) = write.done {
                        let _ = done.send(());
                    }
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
        let exec = Box::new(DockerExec {
            search: Some(target.start_search()),
            target,
            output,
            writer,
            stdin_tx,
            tree: None,
            warned: false,
        });
        let _ = started.send(());
        Ok(exec)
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

/// Whether a failed start request cannot have started a process: it did
/// not reach Docker, or Docker refused it. A 5xx status can come from a
/// gateway that lost Docker's reply.
fn never_started(err: &bollard::errors::Error) -> bool {
    match err {
        bollard::errors::Error::HyperLegacyError { err } => err.is_connect(),
        bollard::errors::Error::DockerResponseServerError { status_code, .. } => {
            (400..500).contains(status_code)
        }
        _ => false,
    }
}

fn force_remove() -> bollard::query_parameters::RemoveContainerOptions {
    RemoveContainerOptionsBuilder::default().force(true).build()
}

struct StdinWrite {
    bytes: Vec<u8>,
    done: Option<oneshot::Sender<()>>,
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
    stdin_tx: Option<mpsc::Sender<StdinWrite>>,
    /// The search for the exec's process. It starts with the exec, while
    /// Docker is known to answer, and ends with this handle.
    search: Option<AbortOnDropHandle<Result<Search, GaveUp>>>,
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

/// What a search without an answer saw last.
enum GaveUp {
    /// Docker had not started the exec.
    NotStarted,
    /// Docker did not answer, or the exec may be running.
    Unknown,
}

/// What one look at an exec shows.
enum Look {
    Found(ProcessTree),
    /// Docker has not started the exec. It can report that for a while
    /// after it has answered the start request.
    NotStarted,
    /// The exec runs, and Docker does not know its pid yet.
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
    fn start_search(&self) -> AbortOnDropHandle<Result<Search, GaveUp>> {
        let target = self.clone();
        AbortOnDropHandle::new(tokio::spawn(async move {
            target.search(SEARCH_LIMIT, SEARCH_LIMIT).await
        }))
    }

    /// Looks until there is an answer, the limit is reached, or Docker has
    /// reported no process for `start_wait`.
    async fn search(&self, limit: Duration, start_wait: Duration) -> Result<Search, GaveUp> {
        let mut not_started = false;
        let search = async {
            let mut starting_since = None;
            let mut missing_since = None;
            loop {
                let look = timeout(ANSWER_WAIT, self.look()).await;
                not_started = matches!(look, Ok(Ok(Look::NotStarted)));
                match look {
                    Ok(Ok(Look::Found(tree))) => return Some(Search::Found(tree)),
                    Ok(Ok(Look::Over)) => return Some(Search::Over),
                    Ok(Ok(Look::NotStarted | Look::Starting)) => {
                        let since = *starting_since.get_or_insert_with(Instant::now);
                        if since.elapsed() >= start_wait {
                            return None;
                        }
                        sleep(INSPECT_POLL).await;
                    }
                    Ok(Ok(Look::Missing)) => {
                        let since = *missing_since.get_or_insert_with(Instant::now);
                        if since.elapsed() >= END_WAIT {
                            return Some(Search::Hidden);
                        }
                        sleep(INSPECT_POLL).await;
                    }
                    Ok(Err(_)) | Err(_) => sleep(RETRY_WAIT).await,
                }
            }
        };
        let found = timeout(limit, search).await.ok().flatten();
        found.ok_or(if not_started {
            GaveUp::NotStarted
        } else {
            GaveUp::Unknown
        })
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
                Look::NotStarted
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

    /// Stops whatever process Docker started or still starts for a start
    /// request without a reply. Ends after [`KILL_SEARCH`] without an
    /// answer, or [`START_WAIT`] without a process, and leaves the rest to
    /// [`Self::stop_later`].
    async fn stop_start(self) {
        if self.stop_within(KILL_SEARCH, START_WAIT).await.is_err() {
            tokio::spawn(self.stop_later(SEARCH_LIMIT));
        }
    }

    /// Stops the exec once Docker answers again, or gives up at the limit.
    async fn stop_later(self, limit: Duration) {
        match self.stop_within(limit, limit).await {
            Ok(()) => {}
            Err(GaveUp::NotStarted) => {
                tracing::debug!(exec = %self.exec, "docker did not start the exec");
            }
            Err(GaveUp::Unknown) => self.warn_unfound(),
        }
    }

    /// Stops the exec if the search finds its process.
    async fn stop_within(&self, limit: Duration, start_wait: Duration) -> Result<(), GaveUp> {
        match self.search(limit, start_wait).await? {
            Search::Found(mut tree) => tree.stop().await,
            Search::Over => {}
            Search::Hidden => self.warn_unfound(),
        }
        Ok(())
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
        tx.send(StdinWrite {
            bytes: bytes.to_vec(),
            done: None,
        })
        .await
        .map_err(|_| SandboxError::NoStdin)
    }

    async fn write_stdin_confirmed(&mut self, bytes: &[u8]) -> Result<(), SandboxError> {
        let tx = self.stdin_tx.as_ref().ok_or(SandboxError::NoStdin)?;
        let (done, written) = oneshot::channel();
        tx.send(StdinWrite {
            bytes: bytes.to_vec(),
            done: Some(done),
        })
        .await
        .map_err(|_| SandboxError::NoStdin)?;
        written.await.map_err(|_| SandboxError::NoStdin)
    }

    fn close_stdin(&mut self) -> Result<(), SandboxError> {
        match self.stdin_tx.take() {
            Some(tx) if !tx.is_closed() => Ok(()),
            _ => Err(SandboxError::NoStdin),
        }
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
            tokio::spawn(self.target.clone().stop_later(SEARCH_LIMIT));
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
    use std::time::Duration;

    use bollard::{API_DEFAULT_VERSION, Docker};
    use tokio::io::{AsyncReadExt, AsyncWriteExt, copy, sink};
    use tokio::net::{UnixListener, UnixStream};
    use tokio::process::{Child, Command};
    use tokio::time::{Instant, sleep, timeout};
    use tokio_util::task::AbortOnDropHandle;

    use super::{DockerDriver, Target, container_body, exec_config, names_container};
    use crate::{
        BindMount, ExecSpec, MountMode, ProcessTree, SandboxDriver, SandboxError, SandboxId,
        SandboxSpec,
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

    /// What becomes of the start request of a [`Scripted`] exec.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Start {
        /// Accept one frame, then close the attached stream.
        OneFrame,
        /// The connection closes without a reply.
        Dropped,
        /// No reply, on a connection that stays open.
        Held,
        /// A reply with status 409.
        Rejected,
        /// No connection is accepted once the exec is created.
        Refused,
        /// The same once the request has arrived and its connection closed.
        DroppedThenRefused,
    }

    /// A stand-in for Docker with one exec, whose process is a child of the
    /// test.
    struct Scripted {
        start: Start,
        /// The exec's pid; 0 until Docker has started it, and negative when
        /// it runs under a pid that Docker does not know yet.
        pid: AtomicI32,
        inspected: AtomicUsize,
    }

    impl Scripted {
        async fn serve(self: Arc<Self>, listener: UnixListener) {
            let mut connections = Vec::new();
            while let Ok((client, _)) = listener.accept().await {
                if self.answer(client, &mut connections).await {
                    return;
                }
            }
        }

        /// Answers one request and returns whether it was the last.
        async fn answer(
            &self,
            mut client: UnixStream,
            connections: &mut Vec<AbortOnDropHandle<()>>,
        ) -> bool {
            let mut request = [0; 4096];
            let read = client.read(&mut request).await.unwrap_or(0);
            let request = String::from_utf8_lossy(&request[..read]).into_owned();
            let line = request.lines().next().unwrap_or_default();
            let mut last = false;
            let answer = if line.contains("/start") {
                match self.start {
                    Start::OneFrame => {
                        client.write_all(b"HTTP/1.1 101 Switching Protocols\r\nConnection: Upgrade\r\nUpgrade: tcp\r\n\r\n")
                            .await.expect("the stream should attach");
                        let mut frame = [0; 6];
                        client
                            .read_exact(&mut frame)
                            .await
                            .expect("the first write should arrive");
                        assert_eq!(&frame, b"first\n");
                        return false;
                    }
                    Start::Dropped => return false,
                    Start::DroppedThenRefused => return true,
                    Start::Rejected => {
                        Some(("409 Conflict", r#"{"message":"not running"}"#.to_owned()))
                    }
                    Start::Held | Start::Refused => None,
                }
            } else if line.starts_with("POST ") {
                last = self.start == Start::Refused;
                Some(("201 Created", r#"{"Id":"e1"}"#.to_owned()))
            } else if line.contains("/exec/") {
                self.inspected.fetch_add(1, Ordering::SeqCst);
                let pid = self.pid.load(Ordering::SeqCst);
                let running = pid != 0;
                let pid = pid.max(0);
                let state = format!(r#"{{"Running":{running},"ExitCode":null,"Pid":{pid}}}"#);
                Some(("200 OK", state))
            } else {
                let init = std::process::id();
                Some(("200 OK", format!(r#"{{"State":{{"Pid":{init}}}}}"#)))
            };
            if let Some((status, body)) = answer {
                let length = body.len();
                let answer = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\n\
                     Content-Length: {length}\r\nConnection: close\r\n\r\n{body}"
                );
                let _ = client.write_all(answer.as_bytes()).await;
            }
            connections.push(AbortOnDropHandle::new(tokio::spawn(async move {
                let _ = copy(&mut client, &mut sink()).await;
            })));
            last
        }
    }

    /// The driver of a [`Scripted`] Docker.
    struct Rig {
        driver: DockerDriver,
        docker: Arc<Scripted>,
        serving: AbortOnDropHandle<()>,
        _dir: tempfile::TempDir,
    }

    impl Rig {
        fn new(start: Start, pid: i32) -> Self {
            let dir = tempfile::tempdir().expect("the socket dir should create");
            let socket = dir.path().join("docker.sock");
            let listener = UnixListener::bind(&socket).expect("the socket should bind");
            let docker = Arc::new(Scripted {
                start,
                pid: AtomicI32::new(pid),
                inspected: AtomicUsize::new(0),
            });
            let serving = tokio::spawn(Arc::clone(&docker).serve(listener));
            let socket = socket.to_str().expect("the path should be UTF-8");
            // Requests time out after a second.
            let client = Docker::connect_with_unix(socket, 1, API_DEFAULT_VERSION)
                .expect("the socket should be found");
            Self {
                driver: DockerDriver { docker: client },
                docker,
                serving: AbortOnDropHandle::new(serving),
                _dir: dir,
            }
        }

        /// Runs the exec, which has to fail, and returns the time it took.
        async fn fail(&self) -> Duration {
            let started = Instant::now();
            let started_exec = self.exec().await;
            assert!(started_exec.is_err(), "the start should fail");
            started.elapsed()
        }

        async fn exec(&self) -> Result<Box<dyn crate::ExecHandle>, SandboxError> {
            // Every cgroup file holds a colon, so the test's own names this
            // container.
            let container = SandboxId::new(":");
            let spec = ExecSpec::Sandbox {
                argv: vec!["engine".to_owned()],
                env: vec![],
                cwd: None,
                stdin: None,
                interactive: false,
                tty: false,
            };
            self.driver.exec(&container, &spec).await
        }
    }

    #[tokio::test]
    async fn confirmed_stdin_reports_a_closed_attachment() {
        let rig = Rig::new(Start::OneFrame, 0);
        let spec = ExecSpec::Sandbox {
            argv: vec!["engine".into()],
            env: Vec::new(),
            cwd: None,
            stdin: None,
            interactive: true,
            tty: false,
        };
        let mut exec = rig
            .driver
            .exec(&SandboxId::new(":"), &spec)
            .await
            .expect("the exec should attach");
        exec.write_stdin_confirmed(b"first\n")
            .await
            .expect("the first write should flush");
        let eof = timeout(Duration::from_secs(2), exec.next_chunk())
            .await
            .expect("the stream should close");
        assert!(matches!(eof, Ok(None)));
        assert!(matches!(
            exec.write_stdin_confirmed(b"late\n").await,
            Err(SandboxError::NoStdin)
        ));
    }

    /// Starts the process of a [`Scripted`] exec, which SIGTERM ends.
    fn engine() -> (Child, i32) {
        let child = Command::new("sleep")
            .arg("600")
            .kill_on_drop(true)
            .spawn()
            .expect("sleep should start");
        let pid = child.id().expect("the child should be running");
        (child, pid.cast_signed())
    }

    async fn runs(pid: i32) -> bool {
        let found = ProcessTree::find(pid, None).await;
        found.expect("/proc should read").is_some()
    }

    async fn assert_ends(pid: i32) {
        let ended = async {
            while runs(pid).await {
                sleep(Duration::from_millis(5)).await;
            }
        };
        let ended = timeout(Duration::from_secs(10), ended).await;
        ended.expect("the process should end");
    }

    #[tokio::test]
    async fn an_exec_is_stopped_before_its_start_fails_without_a_reply() {
        for start in [Start::Dropped, Start::Held] {
            let (_child, pid) = engine();
            Rig::new(start, pid).fail().await;
            assert!(!runs(pid).await, "the process should have ended");
        }
    }

    #[tokio::test]
    async fn an_exec_dropped_before_its_start_reply_is_stopped() {
        // After a dropped connection the driver looks for the process.
        for start in [Start::Held, Start::Dropped] {
            let rig = Rig::new(start, 0);
            let given = timeout(Duration::from_millis(300), rig.exec()).await;
            assert!(given.is_err(), "the exec should still be starting");
            let (_child, pid) = engine();
            rig.docker.pid.store(pid, Ordering::SeqCst);
            assert_ends(pid).await;
        }
    }

    #[tokio::test]
    async fn an_exec_docker_starts_after_the_error_is_stopped() {
        let rig = Rig::new(Start::Dropped, 0);
        let elapsed = rig.fail().await;
        assert!(elapsed < Duration::from_secs(3), "took {elapsed:?}");
        sleep(Duration::from_secs(1)).await;
        let (_child, pid) = engine();
        rig.docker.pid.store(pid, Ordering::SeqCst);
        assert_ends(pid).await;
    }

    #[tokio::test]
    async fn a_start_docker_never_took_up_fails_without_a_search() {
        for start in [Start::Rejected, Start::Refused] {
            let rig = Rig::new(start, 0);
            let elapsed = rig.fail().await;
            assert!(elapsed < Duration::from_millis(900), "took {elapsed:?}");
            sleep(Duration::from_millis(200)).await;
            assert_eq!(rig.docker.inspected.load(Ordering::SeqCst), 0);
        }
    }

    #[tokio::test]
    async fn a_docker_that_is_gone_does_not_hold_a_failed_start_for_long() {
        let elapsed = Rig::new(Start::DroppedThenRefused, 0).fail().await;
        let limit = Duration::from_secs(5)..Duration::from_secs(8);
        assert!(limit.contains(&elapsed), "took {elapsed:?}");
    }

    #[tokio::test]
    async fn a_search_warns_unless_docker_says_the_exec_has_not_started() {
        let unknown = -1;
        let of_no_process = i32::MAX;
        for (pid, docker_leaves, warnings) in [
            (0, false, 0),
            (0, true, 1),
            (unknown, false, 1),
            (of_no_process, false, 1),
        ] {
            let dir = tempfile::tempdir().expect("the log dir should create");
            let log = dir.path().join("log");
            let writer = Arc::new(File::create(&log).expect("the log should create"));
            let subscriber = tracing_subscriber::fmt().with_writer(writer).finish();
            let logged = tracing::subscriber::set_default(subscriber);

            let rig = Rig::new(Start::Held, pid);
            let target = Target {
                docker: rig.driver.docker.clone(),
                container: ":".to_owned(),
                exec: "e1".to_owned(),
            };
            let leave = async {
                sleep(Duration::from_millis(500)).await;
                if docker_leaves {
                    rig.serving.abort();
                }
            };
            tokio::join!(target.stop_later(Duration::from_secs(2)), leave);
            drop(logged);
            assert!(rig.docker.inspected.load(Ordering::SeqCst) > 0);
            let log = std::fs::read_to_string(log).expect("the log should read");
            let warned = log.matches("not signalled").count();
            assert_eq!(warned, warnings, "pid {pid}, {docker_leaves}: {log}");
        }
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
