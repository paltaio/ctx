//! Live Docker driver tests against the local daemon, ignored by default.
//!
//! Run explicitly:
//! `cargo test -p ctx --test docker -- --ignored --test-threads 1`
//!
//! Every test creates only containers labeled with its own random session
//! id plus a `ctx.test` marker, lists only through that label, and removes
//! its containers even when an assertion fails. Nothing else on the daemon
//! is touched.

use std::future::Future;
use std::panic::AssertUnwindSafe;
use std::time::{Duration, Instant};

use bollard::Docker;
use bollard::query_parameters::CreateImageOptionsBuilder;
use ctx::engine::ExecSpec;
use ctx::sandbox::{
    DockerDriver, ExecHandle, ExecStream, SESSION_LABEL, SandboxDriver, SandboxId, SandboxSpec,
};
use futures_util::{FutureExt, TryStreamExt};

const IMAGE: &str = "busybox:latest";
const TEST_LABEL: (&str, &str) = ("ctx.test", "1");

/// The tests only need a long-lived pid 1, so busybox sleep suffices.
const PID1: [&str; 2] = ["sleep", "300"];

fn test_sid() -> String {
    use std::fmt::Write as _;

    let mut bytes = [0u8; 8];
    getrandom::fill(&mut bytes).expect("the OS randomness source should be available");
    let mut sid = String::from("test-");
    for b in bytes {
        let _ = write!(sid, "{b:02x}");
    }
    sid
}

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
    }
}

async fn ensure_image() {
    let docker = Docker::connect_with_defaults().expect("the daemon endpoint should parse");
    docker
        .create_image(
            Some(
                CreateImageOptionsBuilder::default()
                    .from_image(IMAGE)
                    .build(),
            ),
            None,
            None,
        )
        .try_collect::<Vec<_>>()
        .await
        .expect("the test image should pull");
}

/// Creates a sandbox, runs the test body, and destroys the sandbox even
/// when the body panics.
async fn with_sandbox<F, Fut>(body: F)
where
    F: FnOnce(DockerDriver, SandboxId) -> Fut,
    Fut: Future<Output = ()>,
{
    ensure_image().await;
    let driver = DockerDriver::connect().expect("the daemon endpoint should parse");
    let sid = test_sid();
    let id = driver
        .create(&test_spec(&sid))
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

/// Drains a handle, returning the concatenated stdout and stderr bytes.
async fn drain(handle: &mut dyn ExecHandle) -> (Vec<u8>, Vec<u8>) {
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    while let Some(chunk) = handle
        .next_chunk()
        .await
        .expect("the exec stream should read")
    {
        match chunk.stream {
            ExecStream::Stdout => stdout.extend(chunk.bytes),
            ExecStream::Stderr => stderr.extend(chunk.bytes),
        }
    }
    (stdout, stderr)
}

#[tokio::test]
#[ignore = "requires the local docker daemon"]
async fn an_exec_streams_both_outputs_and_reports_the_exit_code() {
    with_sandbox(|driver, id| async move {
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
    with_sandbox(|driver, id| async move {
        let spec = ExecSpec::Sandbox {
            argv: vec![
                "/bin/sh".to_owned(),
                "-c".to_owned(),
                "printf '%s %s' \"$CTX_AGENT\" \"$(pwd)\"".to_owned(),
            ],
            env: vec![("CTX_AGENT".to_owned(), "tok-1".to_owned())],
            cwd: Some("/tmp".to_owned()),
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
async fn kill_terminates_a_cooperative_process_within_the_grace() {
    with_sandbox(|driver, id| async move {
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
    with_sandbox(|driver, id| async move {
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
        let infos = driver.list(&filter).await.expect("list should succeed");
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

    let infos = driver.list(&filter).await.expect("list should succeed");
    assert!(
        infos.is_empty(),
        "a destroyed sandbox should leave no labeled container"
    );
}
