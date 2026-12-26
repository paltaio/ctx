//! Live Docker driver tests against the local daemon, ignored by default.
//!
//! Run explicitly:
//! `cargo test -p ctx --test docker -- --ignored --test-threads 1`
//!
//! Every test creates only containers labeled with its own random session
//! id plus a `ctx.test` marker, lists only through that label, and removes
//! its containers even when an assertion fails. Nothing else on the daemon
//! is touched.
//!
//! The process tree checks also run against local processes, which needs
//! no daemon.

use std::collections::BTreeMap;
use std::future::Future;
use std::os::unix::fs::MetadataExt;
use std::panic::AssertUnwindSafe;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use bollard::Docker;
use bollard::models::{ContainerCreateBody, HostConfig};
use bollard::query_parameters::{CreateContainerOptions, StartContainerOptions};
use ctx::engine::ExecSpec;
use ctx::engine::fake::SCRIPT_ENV;
use ctx::profiles;
use ctx::sandbox::{
    BindMount, DockerDriver, MountMode, SESSION_LABEL, SandboxDriver, SandboxError, SandboxId,
    SandboxSpec,
};
use ctx::session::{
    LocalProcessRunner, ProcessError, ProcessRunner, RunningProcess, SandboxProcessRunner,
};
use futures_util::FutureExt;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::Notify;
use tokio::time::timeout;

#[path = "common/exec.rs"]
#[expect(dead_code, reason = "this binary uses only the drain helper")]
mod common_exec;
#[path = "common/process.rs"]
#[expect(dead_code, reason = "this binary counts no descriptors or tasks")]
mod common_process;
#[path = "common/sandbox.rs"]
mod common_sandbox;
#[path = "common/shim.rs"]
#[expect(dead_code, reason = "this binary builds only the fake engine")]
mod common_shim;
use common_exec::drain;
use common_process::{Listed, Process, assert_alive, assert_gone, listed, listed_in_container};
use common_sandbox::{IMAGE, ensure_image, test_sid};
use common_shim::build_static;

const TEST_LABEL: (&str, &str) = ("ctx.test", "1");

/// The tests only need a long-lived pid 1, so busybox sleep suffices.
const PID1: [&str; 2] = ["sleep", "300"];

fn test_spec(sid: &str) -> SandboxSpec {
    let mut spec = SandboxSpec::new(IMAGE, sid, "test-state");
    spec.command = PID1.iter().map(ToString::to_string).collect();
    spec.extra_labels
        .push((TEST_LABEL.0.to_owned(), TEST_LABEL.1.to_owned()));
    spec
}

fn sh(script: &str) -> ExecSpec {
    ExecSpec::Sandbox {
        argv: vec!["/bin/sh".to_owned(), "-c".to_owned(), script.to_owned()],
        env: vec![],
        cwd: None,
        stdin: None,
        interactive: false,
        tty: false,
    }
}

/// Creates a sandbox from the spec, runs the test body, and destroys
/// the sandbox even when the body panics.
async fn with_sandbox<F, Fut>(spec: SandboxSpec, body: F)
where
    F: FnOnce(DockerDriver, SandboxId) -> Fut,
    Fut: Future<Output = ()>,
{
    ensure_image().await;
    let driver = DockerDriver::connect().expect("the daemon endpoint should parse");
    let id = driver
        .create(&spec)
        .await
        .expect("the sandbox should create and start");

    let cleanup_driver = DockerDriver::connect().expect("the daemon endpoint should parse");
    let cleanup_id = id.clone();
    let result = AssertUnwindSafe(body(driver, id)).catch_unwind().await;
    let destroyed = cleanup_driver.destroy(&cleanup_id).await;

    if let Err(panic) = result {
        std::panic::resume_unwind(panic);
    }
    destroyed.expect("the sandbox should be destroyed");
}

#[tokio::test]
#[ignore = "requires the local docker daemon"]
async fn an_exec_streams_both_outputs_and_reports_the_exit_code() {
    with_sandbox(test_spec(&test_sid()), |driver, id| async move {
        let mut handle = driver
            .exec(&id, &sh("echo out; echo err 1>&2; exit 7"))
            .await
            .expect("the exec should start");
        let (stdout, stderr) = drain(handle.as_mut()).await;
        assert_eq!(stdout, b"out\n");
        assert_eq!(stderr, b"err\n");
        let code = handle.wait().await.expect("the exit code should report");
        assert_eq!(code, 7);
    })
    .await;
}

#[tokio::test]
#[ignore = "requires the local docker daemon"]
async fn an_exec_carries_its_env_and_working_dir() {
    with_sandbox(test_spec(&test_sid()), |driver, id| async move {
        let spec = ExecSpec::Sandbox {
            argv: vec![
                "/bin/sh".to_owned(),
                "-c".to_owned(),
                "printf '%s %s' \"$CTX_AGENT\" \"$(pwd)\"".to_owned(),
            ],
            env: vec![("CTX_AGENT".to_owned(), "tok-1".to_owned())],
            cwd: Some("/tmp".to_owned()),
            stdin: None,
            interactive: false,
            tty: false,
        };
        let mut handle = driver
            .exec(&id, &spec)
            .await
            .expect("the exec should start");
        let (stdout, _) = drain(handle.as_mut()).await;
        assert_eq!(stdout, b"tok-1 /tmp");
        assert_eq!(handle.wait().await.expect("the exit code should report"), 0);
    })
    .await;
}

#[tokio::test]
#[ignore = "requires the local docker daemon"]
async fn an_exec_receives_its_stdin_payload_and_sees_eof() {
    with_sandbox(test_spec(&test_sid()), |driver, id| async move {
        let spec = ExecSpec::Sandbox {
            argv: vec!["cat".to_owned()],
            env: vec![],
            cwd: None,
            stdin: Some("fed on stdin".to_owned()),
            interactive: false,
            tty: false,
        };
        let mut handle = driver
            .exec(&id, &spec)
            .await
            .expect("the exec should start");
        // cat exits only at stdin EOF, so a drained stream proves the
        // payload arrived and the writer's shutdown closed stdin.
        let (stdout, _) = drain(handle.as_mut()).await;
        assert_eq!(stdout, b"fed on stdin");
        assert_eq!(handle.wait().await.expect("the exit code should report"), 0);
    })
    .await;
}

#[tokio::test]
#[ignore = "requires the local docker daemon"]
async fn an_interactive_exec_accepts_stdin_writes_until_wait_closes_it() {
    with_sandbox(test_spec(&test_sid()), |driver, id| async move {
        let spec = ExecSpec::Sandbox {
            argv: vec!["cat".to_owned()],
            env: vec![],
            cwd: None,
            stdin: Some("first ".to_owned()),
            interactive: true,
            tty: false,
        };
        let mut handle = driver
            .exec(&id, &spec)
            .await
            .expect("the exec should start");
        handle
            .write_stdin(b"second")
            .await
            .expect("an interactive stdin should accept writes");
        let expected = b"first second";
        let mut seen = Vec::new();
        while seen.len() < expected.len() {
            let chunk = handle
                .next_chunk()
                .await
                .expect("the stream should read")
                .expect("output should arrive before EOF");
            seen.extend(chunk.bytes);
        }
        assert_eq!(seen, expected);
        // wait closes the interactive stdin, so cat sees EOF and exits.
        assert_eq!(handle.wait().await.expect("the exit code should report"), 0);
    })
    .await;
}

#[tokio::test]
#[ignore = "requires the local docker daemon"]
async fn a_closed_stdin_ends_a_process_that_reads_to_the_end_of_input() {
    with_sandbox(test_spec(&test_sid()), |driver, id| async move {
        let mut spec = sh("input=$(cat); echo \"read $input\"; exit 3");
        if let ExecSpec::Sandbox { interactive, .. } = &mut spec {
            *interactive = true;
        }
        let mut handle = driver
            .exec(&id, &spec)
            .await
            .expect("the exec should start");
        handle
            .write_stdin(b"a key\n")
            .await
            .expect("an interactive stdin should accept writes");
        let early = timeout(Duration::from_secs(1), handle.next_chunk()).await;
        assert!(early.is_err(), "an open stdin holds the process: {early:?}");

        handle.close_stdin().expect("an open stdin should close");
        assert!(matches!(
            handle.write_stdin(b"more").await,
            Err(SandboxError::NoStdin)
        ));
        assert!(matches!(handle.close_stdin(), Err(SandboxError::NoStdin)));
        let output = timeout(Duration::from_secs(10), drain(handle.as_mut()));
        let (stdout, _) = output.await.expect("the process should end");
        assert_eq!(stdout, b"read a key\n");
        assert_eq!(handle.wait().await.expect("the exit code should report"), 3);
    })
    .await;
}

#[tokio::test]
#[ignore = "requires the local docker daemon"]
async fn kill_terminates_a_cooperative_process_within_the_grace() {
    with_sandbox(test_spec(&test_sid()), |driver, id| async move {
        let mut handle = driver
            .exec(&id, &sh("sleep 300"))
            .await
            .expect("the exec should start");
        let started = Instant::now();
        handle.kill().await;
        let code = handle.wait().await.expect("the exit code should report");
        assert_ne!(code, 0);
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "SIGTERM should end the process before the grace expires, took {:?}",
            started.elapsed()
        );
    })
    .await;
}

#[tokio::test]
#[ignore = "requires the local docker daemon"]
async fn kill_escalates_to_sigkill_when_sigterm_is_ignored() {
    with_sandbox(test_spec(&test_sid()), |driver, id| async move {
        let mut handle = driver
            .exec(&id, &sh("trap '' TERM; sleep 300"))
            .await
            .expect("the exec should start");
        let started = Instant::now();
        handle.kill().await;
        let code = handle.wait().await.expect("the exit code should report");
        let elapsed = started.elapsed();
        assert_ne!(code, 0);
        assert!(
            elapsed >= Duration::from_secs(2),
            "SIGKILL should only fire after the grace, took {elapsed:?}"
        );
        assert!(
            elapsed < Duration::from_secs(10),
            "SIGKILL should end the process promptly, took {elapsed:?}"
        );
    })
    .await;
}

/// A spec mounted like a session sandbox: the session mount table
/// composed from the state dir, every host source pre-created.
fn session_spec(state: &Path, sid: &str, kit: Option<&str>) -> SandboxSpec {
    let mut spec = test_spec(sid);
    spec.mounts = profiles::session_mounts(
        state,
        sid,
        None,
        &BTreeMap::new(),
        &BTreeMap::new(),
        kit,
        None,
    )
    .expect("the mount table should compose");
    for mount in &spec.mounts {
        std::fs::create_dir_all(&mount.host).expect("the mount source should create");
    }
    spec
}

#[tokio::test]
#[ignore = "requires the local docker daemon"]
async fn a_kit_sandbox_mounts_the_memory_directory_read_write() {
    let state = tempfile::tempdir().expect("the state dir should create");
    std::fs::create_dir_all(state.path().join("kits/notes")).expect("the kit dir should create");
    std::fs::write(state.path().join("kits/notes/kit.toml"), "")
        .expect("the manifest should write");
    let memory =
        ctx::kits::ensure_memory(state.path(), "notes").expect("the memory dir should create");

    let sid = test_sid();
    with_sandbox(
        session_spec(state.path(), &sid, Some("notes")),
        |driver, id| {
            let memory = memory.clone();
            async move {
                let mut handle = driver
                    .exec(
                        &id,
                        &sh("test -w /ctx/memory && echo persisted > /ctx/memory/note.txt"),
                    )
                    .await
                    .expect("the exec should start");
                drain(handle.as_mut()).await;
                let code = handle.wait().await.expect("the exit code should report");
                assert_eq!(code, 0, "/ctx/memory should exist and be writable");
                let text = std::fs::read_to_string(memory.join("note.txt"))
                    .expect("the in-sandbox write should land host-side");
                assert_eq!(text, "persisted\n");
            }
        },
    )
    .await;
}

#[tokio::test]
#[ignore = "requires the local docker daemon"]
async fn a_kit_less_sandbox_has_no_memory_mount() {
    let state = tempfile::tempdir().expect("the state dir should create");
    let sid = test_sid();
    with_sandbox(
        session_spec(state.path(), &sid, None),
        |driver, id| async move {
            let mut handle = driver
                .exec(&id, &sh("test -e /ctx/memory"))
                .await
                .expect("the exec should start");
            drain(handle.as_mut()).await;
            let code = handle.wait().await.expect("the exit code should report");
            assert_ne!(code, 0, "/ctx/memory should not exist without a kit");
        },
    )
    .await;
}

#[tokio::test]
#[ignore = "requires the local docker daemon"]
async fn list_by_label_sees_the_sandbox_until_it_is_destroyed() {
    ensure_image().await;
    let driver = DockerDriver::connect().expect("the daemon endpoint should parse");
    let sid = test_sid();
    let filter = format!("{SESSION_LABEL}={sid}");
    let id = driver
        .create(&test_spec(&sid))
        .await
        .expect("the sandbox should create and start");

    let result = AssertUnwindSafe(async {
        let infos = driver
            .list(std::slice::from_ref(&filter))
            .await
            .expect("list should succeed");
        assert_eq!(infos.len(), 1);
        assert_eq!(infos[0].id, id);
        assert_eq!(infos[0].session.as_deref(), Some(sid.as_str()));
        assert!(infos[0].running);
    })
    .catch_unwind()
    .await;

    let destroyed = driver.destroy(&id).await;
    if let Err(panic) = result {
        std::panic::resume_unwind(panic);
    }
    destroyed.expect("the sandbox should be destroyed");
    let again = driver.destroy(&id).await;
    again.expect("a sandbox that is gone counts as destroyed");

    let infos = driver
        .list(std::slice::from_ref(&filter))
        .await
        .expect("list should succeed");
    assert!(
        infos.is_empty(),
        "a destroyed sandbox should leave no labeled container"
    );
}

/// Starts the fake engine and a detached child in the sandbox, both
/// ignoring SIGTERM, and returns the host pid of the sandbox's first
/// process with the two processes.
async fn stubborn_pair(driver: &DockerDriver, id: &SandboxId, out: &Path) -> (i32, Listed) {
    let script = "#ignore-term\n#pid /out/pids\n\
        #child /out/pids setsid ignore-term\n#sleep 600000\n";
    let spec = ExecSpec::Sandbox {
        argv: vec!["/ctx-fake-engine".to_owned()],
        env: vec![(SCRIPT_ENV.to_owned(), script.to_owned())],
        cwd: None,
        stdin: None,
        interactive: false,
        tty: false,
    };
    driver.exec(id, &spec).await.expect("the exec should start");
    let init = first_process(id).await;
    let pair = listed_in_container(init, &out.join("pids"), 2).await;
    (init, pair)
}

/// The host pid of the sandbox's first process.
async fn first_process(id: &SandboxId) -> i32 {
    let docker = Docker::connect_with_defaults().expect("the daemon endpoint should parse");
    let inspect = docker
        .inspect_container(id.as_str(), None)
        .await
        .expect("the container should inspect");
    inspect
        .state
        .and_then(|state| state.pid)
        .and_then(|pid| i32::try_from(pid).ok())
        .expect("a running container should report its first process")
}

#[tokio::test]
#[ignore = "requires the local docker daemon"]
async fn a_container_pid_resolves_to_the_process_in_that_container_alone() {
    let engine = build_static("ctx-fake-engine");
    let spec = |out: &Path| {
        let mut spec = test_spec(&test_sid());
        for (host, container, mode) in [
            (engine.as_path(), "/ctx-fake-engine", MountMode::ReadOnly),
            (out, "/out", MountMode::ReadWrite),
        ] {
            spec.mounts.push(BindMount {
                host: host.to_owned(),
                container: container.to_owned(),
                mode,
            });
        }
        spec
    };
    let killed_out = tempfile::tempdir().expect("the out dir should create");
    let sibling_out = tempfile::tempdir().expect("the out dir should create");
    let sibling_spec = spec(sibling_out.path());
    let sibling_out = sibling_out.path();
    let out = killed_out.path();
    with_sandbox(spec(out), |driver, id| async move {
        with_sandbox(sibling_spec, |sibling_driver, sibling_id| async move {
            let (init, pair) = stubborn_pair(&driver, &id, out).await;
            let (sibling_init, sibling) =
                stubborn_pair(&sibling_driver, &sibling_id, sibling_out).await;

            // Both containers have a pid 1.
            for init in [init, sibling_init] {
                let first = Process::find_in_container(init, 1);
                assert_eq!(first, Process::find(init));
            }
            for process in pair.iter().chain(sibling.iter()) {
                let name = std::fs::read_to_string(format!("/proc/{}/comm", process.pid))
                    .expect("the process should be running");
                assert_eq!(name, "ctx-fake-engine\n");
            }
            assert!(pair.iter().all(|process| !sibling.contains(process)));

            let killed = pair.to_vec();
            drop(pair);
            assert_gone(&killed).await;
            assert_alive(&sibling);
        })
        .await;
    })
    .await;
}

/// Runs a program that appends its pid to the file named by `$0`.
const RUN: &str = "export RUN='echo $$ >> $0; exec sleep 600'\n";

/// A command and its own child in a new session, both ignoring SIGTERM.
const COMMAND: &str = "trap '' TERM\n\
    sh -c 'setsid sh -c \"$RUN\" tree & eval \"$RUN\"' tree &\n\
    trap - TERM\n";

/// No descendant of the engine once the subshell that starts it has ended.
const DETACHED: &str = "(setsid sh -c \"$RUN\" detached &)\n";

/// Where the scripts of a process tree check run.
struct Place<'a> {
    runner: &'a dyn ProcessRunner,
    /// The working directory of the scripts, and the same directory as
    /// this process sees it.
    cwd: &'a str,
    out: &'a Path,
    /// The host pid of the container's first process; `None` on the host.
    init: Option<i32>,
}

impl Place<'_> {
    async fn start(&self, script: &str) -> Box<dyn RunningProcess> {
        self.spawn(script).await.expect("the script should start")
    }

    async fn spawn(&self, script: &str) -> Result<Box<dyn RunningProcess>, ProcessError> {
        let spec = ExecSpec::Sandbox {
            argv: ["sh", "-c", &format!("{RUN}{script}")]
                .map(str::to_owned)
                .to_vec(),
            env: vec![],
            cwd: Some(self.cwd.to_owned()),
            stdin: None,
            interactive: true,
            tty: false,
        };
        self.runner.spawn("s1", &spec).await
    }

    async fn listed(&self, file: &str, count: usize) -> Listed {
        let file = self.out.join(file);
        match self.init {
            Some(init) => listed_in_container(init, &file, count).await,
            None => listed(&file, count).await,
        }
    }

    async fn check_kill(&self) {
        let _running = self.start("eval \"$RUN\"").await;
        let sibling = self.listed("sh", 1).await;

        // The engine answers SIGTERM by starting one more process, and
        // stays.
        let mut engine = self
            .start(&format!(
                "{DETACHED}{COMMAND}\
                 trap 'sh -c \"$RUN\" forked & trap \"\" TERM' TERM\n\
                 echo $$ >> tree\n\
                 while :; do sleep 0.1; done"
            ))
            .await;
        let tree = self.listed("tree", 3).await;
        let detached = self.listed("detached", 1).await;
        let ((), forked) = tokio::join!(engine.terminate(), self.listed("forked", 1));
        assert_gone(&tree).await;
        assert_gone(&forked).await;

        // This one ends at SIGTERM, before its command is looked at.
        let mut engine = self
            .start("sh -c 'trap \"\" TERM; eval \"$RUN\"' cooperative & wait")
            .await;
        let command = self.listed("cooperative", 1).await;
        engine.terminate().await;
        assert_gone(&command).await;

        // This one starts another process at SIGTERM and then ends by
        // itself, within the grace.
        let mut engine = self
            .start(
                "trap 'sh -c \"$RUN\" late & sleep 1; exit' TERM; echo $$ >> up; sleep 600 & wait",
            )
            .await;
        let _up = self.listed("up", 1).await;
        let ((), late) = tokio::join!(engine.terminate(), self.listed("late", 1));
        assert_gone(&late).await;

        assert_alive(&detached);
        assert_alive(&sibling);
    }

    async fn check_wait(&self) {
        let mut engine = self.start(&format!("{DETACHED}{COMMAND}cat > input")).await;
        let tree = self.listed("tree", 2).await;
        let detached = self.listed("detached", 1).await;
        let started = Instant::now();
        assert!(engine.wait().await.expect("the exit should report"));
        // A turn gives the exit five seconds before it kills.
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "took {:?}",
            started.elapsed()
        );
        assert_gone(&tree).await;
        assert_alive(&detached);
    }
}

/// A sandbox whose `/out` is the directory.
fn out_spec(out: &Path) -> SandboxSpec {
    let mut spec = test_spec(&test_sid());
    spec.mounts.push(BindMount {
        host: out.to_owned(),
        container: "/out".to_owned(),
        mode: MountMode::ReadWrite,
    });
    spec
}

/// Runs a check in a sandbox whose `/out` this process can read.
async fn in_sandbox(check: impl AsyncFnOnce(&Place<'_>)) {
    let out = tempfile::tempdir().expect("the out dir should create");
    with_sandbox(out_spec(out.path()), |driver, id| async move {
        let init = first_process(&id).await;
        check(&Place {
            runner: &SandboxProcessRunner::new(Arc::new(driver), id),
            cwd: "/out",
            out: out.path(),
            init: Some(init),
        })
        .await;
    })
    .await;
}

/// Runs a check on this machine.
async fn locally(check: impl AsyncFnOnce(&Place<'_>)) {
    let out = tempfile::tempdir().expect("the out dir should create");
    check(&Place {
        runner: &LocalProcessRunner::new(),
        cwd: out.path().to_str().expect("the path should be UTF-8"),
        out: out.path(),
        init: None,
    })
    .await;
}

#[tokio::test]
#[ignore = "requires the local docker daemon"]
async fn kill_stops_the_tree_and_nothing_else() {
    in_sandbox(async |place| place.check_kill().await).await;
}

#[tokio::test]
async fn kill_stops_a_local_tree_and_nothing_else() {
    locally(async |place| place.check_kill().await).await;
}

#[tokio::test]
#[ignore = "requires the local docker daemon"]
async fn an_engine_that_exits_at_stdin_eof_leaves_no_command() {
    in_sandbox(async |place| place.check_wait().await).await;
}

#[tokio::test]
async fn a_local_engine_that_exits_at_stdin_eof_leaves_no_command() {
    locally(async |place| place.check_wait().await).await;
}

#[tokio::test]
async fn a_command_that_keeps_forking_is_stopped() {
    locally(async |place| {
        let mut engine = place
            .start(
                "trap '' TERM\nsh -c 'echo $$ >> forker; for _ in $(seq 300); do\n\
                 sh -c \"echo \\$\\$ >> storm; exec sleep 20\" & sleep 0.01\ndone; wait' &\nwait",
            )
            .await;
        let forker = place.listed("forker", 1).await;
        while !place.out.join("storm").exists() {
            assert_alive(&forker);
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        engine.terminate().await;
        assert_gone(&forker).await;
        let storm = std::fs::read_to_string(place.out.join("storm")).expect("the list should read");
        let left: Vec<Process> = storm
            .lines()
            .filter_map(|pid| Process::find(pid.parse().expect("the file should list pids")))
            .collect();
        assert_gone(&left).await;
    })
    .await;
}

#[tokio::test]
#[ignore = "requires the local docker daemon"]
async fn an_endless_line_from_a_container_is_refused() {
    in_sandbox(async |place| {
        for (redirect, stream) in [("", "stdout"), (" >&2", "stderr")] {
            let mut engine = place
                .start(&format!(
                    "echo $$ >> {stream}\nhead -c 20971520 /dev/zero | tr '\\0' x{redirect}\nsleep 600"
                ))
                .await;
            let tree = place.listed(stream, 1).await;
            let read = tokio::time::timeout(Duration::from_secs(20), engine.next_line()).await;
            let refused = read
                .expect("the read should end")
                .expect_err("the line should be refused")
                .to_string();
            assert!(refused.contains(stream) && refused.contains("16 MiB"), "{refused}");
            engine.terminate().await;
            assert_gone(&tree).await;
        }
    })
    .await;
}

/// Processes of root cannot be signalled by the user the tests run as.
#[tokio::test]
#[ignore = "requires the local docker daemon"]
async fn a_kill_that_is_not_permitted_ends_in_time() {
    ensure_image().await;
    let docker = Docker::connect_with_defaults().expect("the daemon endpoint should parse");
    let created = docker
        .create_container(
            None::<CreateContainerOptions>,
            ContainerCreateBody {
                image: Some(IMAGE.to_owned()),
                cmd: Some(PID1.map(str::to_owned).to_vec()),
                user: Some("0".to_owned()),
                labels: Some([(TEST_LABEL.0.to_owned(), TEST_LABEL.1.to_owned())].into()),
                host_config: Some(HostConfig {
                    network_mode: Some("none".to_owned()),
                    ..Default::default()
                }),
                ..Default::default()
            },
        )
        .await
        .expect("the container should create");
    let driver = DockerDriver::connect().expect("the daemon endpoint should parse");
    let id = SandboxId::new(created.id);
    let result = AssertUnwindSafe(async {
        docker
            .start_container(id.as_str(), None::<StartContainerOptions>)
            .await
            .expect("the container should start");
        let mut handle = driver
            .exec(&id, &sh("sleep 600 & echo $$; wait"))
            .await
            .expect("the exec should start");
        let pid = handle.next_chunk().await.expect("the stream should read");
        let pid = String::from_utf8(pid.expect("output should arrive").bytes)
            .expect("the pid should be text");
        let pid = pid.trim().parse().expect("the output should be a pid");
        let process = Process::find_in_container(first_process(&id).await, pid)
            .expect("the process should be running");
        let started = Instant::now();
        handle.kill().await;
        let elapsed = started.elapsed();
        assert!(
            (Duration::from_secs(2)..Duration::from_secs(8)).contains(&elapsed),
            "took {elapsed:?}"
        );
        assert_alive(&[process]);
    })
    .catch_unwind()
    .await;
    let destroyed = driver.destroy(&id).await;
    if let Err(panic) = result {
        std::panic::resume_unwind(panic);
    }
    destroyed.expect("the sandbox should be destroyed");
}

/// A stand-in for the Docker socket that passes everything on, until it
/// is told to stall. Then GET requests, which all inspections are, get no
/// answer.
struct Proxy {
    socket: PathBuf,
    stalled: AtomicBool,
    /// How many of the next exec inspections are answered with
    /// [`NOT_STARTED`].
    not_started: AtomicUsize,
    /// How many unanswered requests the client still waits for.
    waiting: AtomicUsize,
    /// How many container inspections were passed on.
    inspected: AtomicUsize,
    /// What goes wrong with the starts of execs from now on.
    fault: OnceLock<StartFault>,
    /// Whether a start request has arrived.
    start_seen: AtomicBool,
    /// Lets a fault that waits go on.
    go_on: Notify,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StartFault {
    /// The connection closes in place of the reply, once told to go on.
    ReplyLost,
    ReplyHeld,
    /// Docker gets the request only once told to go on, even when the
    /// client has left by then.
    RequestHeld,
    /// No connection is accepted once the exec is created.
    Refused,
}

/// What Docker says about an exec until it marks it as running, which can
/// be after it has answered the start request.
const NOT_STARTED: &str = r#"{"Running":false,"ExitCode":null,"Pid":0}"#;

impl Proxy {
    fn start(dir: &Path) -> Arc<Self> {
        let proxy = Arc::new(Self {
            socket: dir.join("docker.sock"),
            stalled: AtomicBool::new(false),
            not_started: AtomicUsize::new(0),
            waiting: AtomicUsize::new(0),
            inspected: AtomicUsize::new(0),
            fault: OnceLock::new(),
            start_seen: AtomicBool::new(false),
            go_on: Notify::new(),
        });
        let listener = UnixListener::bind(&proxy.socket).expect("the socket should bind");
        let accepting = Arc::clone(&proxy);
        tokio::spawn(async move {
            while let Ok((client, _)) = listener.accept().await {
                tokio::spawn(Arc::clone(&accepting).pass_on(client));
            }
        });
        proxy
    }

    fn driver(&self) -> DockerDriver {
        DockerDriver::connect_host(&format!("unix://{}", self.socket.display()))
            .expect("the endpoint should parse")
    }

    fn stall(&self, stalled: bool) {
        self.stalled.store(stalled, Ordering::SeqCst);
    }

    fn break_starts(&self, fault: StartFault) {
        assert!(self.fault.set(fault).is_ok(), "one fault per proxy");
    }

    /// Whether the request is an exec inspection to be answered with
    /// [`NOT_STARTED`], which it then counts.
    fn hides_start(&self, request: &[u8]) -> bool {
        let line = String::from_utf8_lossy(&request[..request.len().min(64)]);
        line.starts_with("GET ")
            && line.contains("/exec/")
            && self
                .not_started
                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
                .is_ok()
    }

    async fn pass_on(self: Arc<Self>, client: UnixStream) {
        let docker = UnixStream::connect(docker_socket())
            .await
            .expect("the daemon should accept");
        let (mut requests, mut to_client) = client.into_split();
        let (mut answers, mut to_docker) = docker.into_split();
        let proxy = Arc::clone(&self);
        let copy = tokio::spawn(async move {
            let mut first = vec![0; 1 << 16];
            let n = answers.read(&mut first).await.unwrap_or(0);
            // Docker answers no other request like this.
            if first.starts_with(b"HTTP/1.1 101 ") {
                match proxy.fault.get() {
                    Some(StartFault::ReplyLost) => {
                        proxy.go_on.notified().await;
                        return None;
                    }
                    Some(StartFault::ReplyHeld) => return Some(to_client),
                    _ => {}
                }
            }
            if to_client.write_all(&first[..n]).await.is_ok() {
                let _ = tokio::io::copy(&mut answers, &mut to_client).await;
            }
            Some(to_client)
        });
        let mut unanswered = 0;
        let mut hidden = false;
        let mut buf = vec![0; 1 << 16];
        while let Ok(n @ 1..) = requests.read(&mut buf).await {
            if buf.starts_with(b"GET ") && self.stalled.load(Ordering::SeqCst) {
                unanswered += 1;
                self.waiting.fetch_add(1, Ordering::SeqCst);
                continue;
            }
            // The client opens a connection for each request, so no answer
            // of the daemon is due on this one.
            hidden = self.hides_start(&buf[..n]);
            if hidden {
                break;
            }
            let line = buf[..n].split(|byte| *byte == b'\r').next();
            let line = String::from_utf8_lossy(line.unwrap_or_default()).into_owned();
            let fault = self.fault.get();
            if line.contains("/start ") {
                self.start_seen.store(true, Ordering::SeqCst);
                if fault == Some(&StartFault::RequestHeld) {
                    self.go_on.notified().await;
                    let _ = to_docker.write_all(&buf[..n]).await;
                    let _ = copy.await;
                    return;
                }
            }
            if line.contains("/containers/") && fault == Some(&StartFault::Refused) {
                let _ = std::fs::remove_file(&self.socket);
            }
            if to_docker.write_all(&buf[..n]).await.is_err() {
                break;
            }
            if line.contains("/containers/") {
                self.inspected.fetch_add(1, Ordering::SeqCst);
            }
        }
        self.waiting.fetch_sub(unanswered, Ordering::SeqCst);
        drop(to_docker);
        if let Ok(Some(mut to_client)) = copy.await
            && hidden
        {
            let answer = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                 Content-Length: {}\r\nConnection: close\r\n\r\n{NOT_STARTED}",
                NOT_STARTED.len()
            );
            let _ = to_client.write_all(answer.as_bytes()).await;
        }
    }
}

fn docker_socket() -> String {
    let host = std::env::var("DOCKER_HOST").unwrap_or_default();
    host.strip_prefix("unix://")
        .unwrap_or("/var/run/docker.sock")
        .to_owned()
}

async fn eventually(what: &str, mut holds: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !holds() {
        assert!(Instant::now() < deadline, "{what}");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// Runs a check in a sandbox that is driven through a [`Proxy`].
async fn behind_proxy(check: impl AsyncFnOnce(&Place<'_>, &Proxy)) {
    let dir = tempfile::tempdir().expect("the socket dir should create");
    let proxy = Proxy::start(dir.path());
    let out = tempfile::tempdir().expect("the out dir should create");
    with_sandbox(out_spec(out.path()), |_, id| async {
        let init = first_process(&id).await;
        let place = Place {
            runner: &SandboxProcessRunner::new(Arc::new(proxy.driver()), id),
            cwd: "/out",
            out: out.path(),
            init: Some(init),
        };
        check(&place, &proxy).await;
    })
    .await;
}

#[tokio::test]
#[ignore = "requires the local docker daemon"]
async fn a_kill_works_while_docker_hangs() {
    behind_proxy(async |place, proxy| {
        // Creating the exec names the container too.
        let mut engine = place.start(&format!("{COMMAND}trap '' TERM; wait")).await;
        eventually("the exec should be looked up", || {
            proxy.inspected.load(Ordering::SeqCst) >= 2
        })
        .await;
        let tree = place.listed("tree", 2).await;
        // The answer to the inspection is on its way.
        tokio::time::sleep(Duration::from_millis(300)).await;

        proxy.stall(true);
        let started = Instant::now();
        engine.terminate().await;
        let elapsed = started.elapsed();
        assert!(elapsed < Duration::from_secs(5), "took {elapsed:?}");
        assert_gone(&tree).await;
    })
    .await;
}

#[tokio::test]
#[ignore = "requires the local docker daemon"]
async fn an_exec_docker_never_described_is_stopped_once_it_does() {
    behind_proxy(async |place, proxy| {
        proxy.stall(true);
        let mut engine = place
            .start("echo $$ >> engine; cat; echo >> eof; exec sleep 600")
            .await;
        let process = place.listed("engine", 1).await;

        // The time a turn gives the exit before it kills.
        let waited = tokio::time::timeout(Duration::from_secs(5), engine.wait()).await;
        assert!(waited.is_err(), "the exit cannot be known: {waited:?}");
        let eof = place.out.join("eof");
        assert!(eof.exists(), "stdin should have closed");

        let started = Instant::now();
        engine.terminate().await;
        let elapsed = started.elapsed();
        assert!(elapsed < Duration::from_secs(8), "took {elapsed:?}");
        drop(engine);
        assert_alive(&process);
        proxy.stall(false);
        assert_gone(&process).await;
    })
    .await;
}

#[tokio::test]
#[ignore = "requires the local docker daemon"]
async fn the_search_for_an_execs_process_ends_with_its_handle() {
    behind_proxy(async |place, proxy| {
        proxy.stall(true);
        let engine = place.start("sleep 600").await;
        let waiting = || proxy.waiting.load(Ordering::SeqCst);
        eventually("the search should start", || waiting() == 1).await;
        drop(engine);
        eventually("the search should end", || waiting() == 0).await;
        tokio::time::sleep(Duration::from_secs(1)).await;
        assert_eq!(waiting(), 0, "the search should not go on");
    })
    .await;
}

#[tokio::test]
#[ignore = "requires the local docker daemon"]
async fn a_kill_stops_an_exec_first_reported_as_not_running() {
    behind_proxy(async |place, proxy| {
        proxy.not_started.store(1, Ordering::SeqCst);
        let mut engine = place
            .start(&format!("{COMMAND}echo $$ >> tree; echo up; wait"))
            .await;
        let up = engine.next_line().await.expect("the stream should read");
        assert!(up.is_some(), "output should arrive");
        let tree = place.listed("tree", 3).await;
        let left = || proxy.not_started.load(Ordering::SeqCst);
        eventually("the exec should be inspected", || left() == 0).await;
        engine.terminate().await;
        assert_gone(&tree).await;
    })
    .await;
}

#[tokio::test]
#[ignore = "requires the local docker daemon"]
async fn a_wait_outlasts_an_exec_reported_as_not_running() {
    behind_proxy(async |place, proxy| {
        let mut engine = place.start("cat").await;
        // Creating the exec names the container too, and the search
        // inspects the exec no more once it has looked at the container.
        eventually("the exec should be looked up", || {
            proxy.inspected.load(Ordering::SeqCst) >= 2
        })
        .await;
        proxy.not_started.store(3, Ordering::SeqCst);
        assert!(engine.wait().await.expect("the exit should report"));
        assert_eq!(proxy.not_started.load(Ordering::SeqCst), 0);

        // An exec that never starts, within the time a turn gives the exit.
        proxy.not_started.store(usize::MAX, Ordering::SeqCst);
        let mut engine = place.start("true").await;
        let waited = tokio::time::timeout(Duration::from_secs(5), engine.wait()).await;
        let error = waited
            .expect("the wait should end")
            .expect_err("the exit code should be unknown")
            .to_string();
        assert!(error.contains("exit code unavailable"), "{error}");
    })
    .await;
}

/// A process that ignores SIGTERM, with a command that does too.
const STUBBORN: &str = "trap '' TERM\n\
    sh -c 'setsid sh -c \"$RUN\" tree & eval \"$RUN\"' tree &\n\
    echo $$ >> tree; wait";

#[tokio::test]
#[ignore = "requires the local docker daemon"]
async fn an_exec_whose_start_reply_is_lost_is_gone_when_the_error_returns() {
    behind_proxy(async |place, proxy| {
        let _running = place.start("eval \"$RUN\"").await;
        let sibling = place.listed("sh", 1).await;

        proxy.break_starts(StartFault::ReplyLost);
        let (spawned, tree) = tokio::join!(place.spawn(STUBBORN), async {
            let tree = place.listed("tree", 3).await;
            proxy.go_on.notify_one();
            tree
        });
        assert!(spawned.is_err(), "the start has no reply");
        let left: Vec<_> = tree.iter().filter(|process| process.alive()).collect();
        assert!(left.is_empty(), "still running: {left:?}");
        assert_alive(&sibling);
    })
    .await;
}

#[tokio::test]
#[ignore = "requires the local docker daemon"]
async fn a_spawn_cancelled_before_the_start_reply_leaves_no_process() {
    behind_proxy(async |place, proxy| {
        proxy.break_starts(StartFault::ReplyHeld);
        let tree = tokio::select! {
            _ = place.spawn(STUBBORN) => None,
            tree = place.listed("tree", 3) => Some(tree),
        };
        let tree = tree.expect("the spawn should wait for the reply");
        assert_gone(&tree).await;
    })
    .await;
}

#[tokio::test]
#[ignore = "requires the local docker daemon"]
async fn an_exec_docker_starts_after_its_spawn_was_cancelled_is_stopped() {
    behind_proxy(async |place, proxy| {
        proxy.break_starts(StartFault::RequestHeld);
        let seen = eventually("the start should be requested", || {
            proxy.start_seen.load(Ordering::SeqCst)
        });
        let cancelled = tokio::select! {
            _ = place.spawn(STUBBORN) => false,
            () = seen => true,
        };
        assert!(cancelled, "the spawn should wait for the reply");
        tokio::time::sleep(Duration::from_secs(2)).await;

        // Keeps the process unknown until the test has seen it.
        proxy.stall(true);
        proxy.go_on.notify_one();
        let tree = place.listed("tree", 3).await;
        proxy.stall(false);
        assert_gone(&tree).await;
    })
    .await;
}

#[tokio::test]
#[ignore = "requires the local docker daemon"]
async fn a_refused_start_fails_at_once() {
    behind_proxy(async |place, proxy| {
        proxy.break_starts(StartFault::Refused);
        let started = Instant::now();
        let spawned = place.spawn(STUBBORN).await;
        let elapsed = started.elapsed();
        assert!(spawned.is_err(), "nothing accepts the start request");
        assert!(elapsed < Duration::from_millis(500), "took {elapsed:?}");
        assert!(!place.out.join("tree").exists(), "nothing should have run");
    })
    .await;
}

/// Names the sandbox to the copy of the test that runs in a container.
const SANDBOX: &str = "CTX_TEST_SANDBOX";

#[tokio::test]
#[ignore = "requires the local docker daemon"]
async fn a_driver_in_another_pid_namespace_signals_nothing() {
    if let Ok(id) = std::env::var(SANDBOX) {
        tracing_subscriber::fmt().init();
        let driver = DockerDriver::connect().expect("the daemon endpoint should parse");
        let exec = sh("echo $$ >> /out/engine; echo up; exec sleep 600");
        let mut handle = driver
            .exec(&SandboxId::new(id), &exec)
            .await
            .expect("the exec should start");
        let up = handle.next_chunk().await.expect("the stream should read");
        assert_eq!(up.expect("output should arrive").bytes, b"up\n");
        handle.kill().await;
        handle.kill().await;
        return;
    }
    let out = tempfile::tempdir().expect("the out dir should create");
    with_sandbox(out_spec(out.path()), |_, id| async move {
        let init = first_process(&id).await;
        let test = std::env::current_exe().expect("the path should be known");
        let socket = docker_socket();
        let group = std::fs::metadata(&socket)
            .expect("the socket should exist")
            .gid();
        let mut docker = tokio::process::Command::new("docker");
        docker.args(["run", "--rm", "--network", "none", "--label", "ctx.test=1"]);
        docker.args(["--user", "1000", "--group-add", &group.to_string()]);
        docker.args(["--env", &format!("{SANDBOX}={}", id.as_str())]);
        docker.args(["--volume", &format!("{socket}:/var/run/docker.sock")]);
        docker.args(["--volume", &format!("{}:/driver:ro", test.display())]);
        // The loader and the libraries of the test binary.
        for dir in ["/nix/store", "/lib", "/lib64", "/usr/lib"] {
            if Path::new(dir).exists() {
                docker.args(["--volume", &format!("{dir}:{dir}:ro")]);
            }
        }
        docker.args([IMAGE, "/driver", "--ignored", "--exact", "--nocapture"]);
        docker.arg("a_driver_in_another_pid_namespace_signals_nothing");
        let output = docker.output().await.expect("docker should run");
        let printed = String::from_utf8_lossy(&output.stdout);
        let errors = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{printed}{errors}");
        assert_eq!(
            printed.matches("it is not signalled").count(),
            1,
            "{printed}"
        );
        let engine = listed_in_container(init, &out.path().join("engine"), 1).await;
        assert_alive(&engine);
    })
    .await;
}
