//! Live Docker driver tests against the local daemon, ignored by default.
//!
//! Run explicitly:
//! `cargo test -p ctx --test docker -- --ignored --test-threads 1`
//!
//! Every test creates only containers labeled with its own random session
//! id plus a `ctx.test` marker, lists only through that label, and removes
//! its containers even when an assertion fails. Nothing else on the daemon
//! is touched.

use std::collections::BTreeMap;
use std::future::Future;
use std::panic::AssertUnwindSafe;
use std::path::Path;
use std::time::{Duration, Instant};

use bollard::Docker;
use ctx::engine::ExecSpec;
use ctx::engine::fake::SCRIPT_ENV;
use ctx::profiles;
use ctx::sandbox::{
    BindMount, DockerDriver, MountMode, SESSION_LABEL, SandboxDriver, SandboxId, SandboxSpec,
};
use futures_util::FutureExt;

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
use common_process::{Listed, Process, assert_alive, assert_gone, listed_in_container};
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
    let docker = Docker::connect_with_defaults().expect("the daemon endpoint should parse");
    let inspect = docker
        .inspect_container(id.as_str(), None)
        .await
        .expect("the container should inspect");
    let init = inspect
        .state
        .and_then(|state| state.pid)
        .and_then(|pid| i32::try_from(pid).ok())
        .expect("a running container should report its first process");
    let pair = listed_in_container(init, &out.join("pids"), 2).await;
    (init, pair)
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
