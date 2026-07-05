//! Live sandbox-image test against the local daemon, ignored by default:
//! builds the canonical image through the Engine API builder, then runs
//! the pinned claude CLI and the ctx shim inside a container created
//! from it.
//!
//! Run explicitly (the first build downloads the claude binary):
//! ```sh
//! cargo build -p ctx-shim --release --target x86_64-unknown-linux-musl
//! cargo test -p ctx --test image_live -- --ignored --test-threads 1
//! ```
//!
//! The test builds only the dedicated `ctx-sandbox-test:latest` tag (so
//! layer cache persists across runs), creates only containers labeled
//! with its own random session id plus a `ctx.test` marker, and removes
//! its containers even when an assertion fails. Nothing else on the
//! daemon is touched and no image is removed.

#![expect(
    clippy::print_stderr,
    reason = "build progress and probe output go to the test log"
)]

use std::panic::AssertUnwindSafe;
use std::path::{Path, PathBuf};

use ctx::engine::ExecSpec;
use ctx::image::{BuildRequest, ImageBuilder};
use ctx::sandbox::{DockerDriver, ExecHandle, ExecStream, SandboxDriver, SandboxSpec};
use futures_util::FutureExt;

#[path = "common/sandbox.rs"]
#[expect(dead_code, reason = "this binary uses only the sid helper")]
mod common_sandbox;
use common_sandbox::test_sid;

const TEST_TAG: &str = "ctx-sandbox-test:latest";

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Drains a handle, returning the concatenated stdout and stderr bytes.
async fn drain(handle: &mut dyn ExecHandle) -> (String, String) {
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
    (
        String::from_utf8_lossy(&stdout).into_owned(),
        String::from_utf8_lossy(&stderr).into_owned(),
    )
}

async fn exec(
    driver: &DockerDriver,
    id: &ctx::sandbox::SandboxId,
    argv: &[&str],
) -> (String, String, i64) {
    let spec = ExecSpec::Sandbox {
        argv: argv.iter().map(ToString::to_string).collect(),
        env: vec![("DISABLE_AUTOUPDATER".to_owned(), "1".to_owned())],
        cwd: None,
    };
    let mut handle = driver.exec(id, &spec).await.expect("the exec should start");
    let (stdout, stderr) = drain(handle.as_mut()).await;
    let code = handle.wait().await.expect("the exit code should report");
    (stdout, stderr, code)
}

#[tokio::test]
#[ignore = "requires the local docker daemon and downloads the claude binary"]
async fn the_built_image_runs_claude_and_the_shim_as_the_agent_user() {
    let root = repo_root();
    let request = BuildRequest {
        tag: TEST_TAG.to_owned(),
        context_dir: root.join("image"),
        shim: root.join("target/x86_64-unknown-linux-musl/release/ctx-shim"),
    };

    let builder = ImageBuilder::connect().expect("the daemon endpoint should parse");
    builder
        .build(&request, |line| eprintln!("{line}"))
        .await
        .expect("the image should build");

    let status = builder
        .status(TEST_TAG)
        .await
        .expect("status should inspect");
    assert!(status.present, "the built tag should be present");
    let labeled_version = status
        .claude_version
        .expect("the image label should carry the pinned claude version");
    eprintln!("labeled claude version -> {labeled_version}");

    let driver = DockerDriver::connect().expect("the daemon endpoint should parse");
    let sid = test_sid();
    let mut spec = SandboxSpec::new(TEST_TAG, &sid, "test-state");
    spec.command = vec!["sleep".to_owned(), "300".to_owned()];
    spec.extra_labels
        .push(("ctx.test".to_owned(), "1".to_owned()));
    let id = driver
        .create(&spec)
        .await
        .expect("the sandbox should create and start");

    let result = AssertUnwindSafe(async {
        let (uid, _, code) = exec(&driver, &id, &["id", "-u"]).await;
        eprintln!("id -u -> {} (exit {code})", uid.trim());
        assert_eq!(code, 0);
        assert_eq!(uid.trim(), "1000", "execs should run as the agent uid");

        let (version, stderr, code) = exec(&driver, &id, &["claude", "--version"]).await;
        eprintln!("claude --version -> {} (exit {code})", version.trim());
        assert_eq!(code, 0, "claude --version should exit 0, stderr: {stderr}");
        assert!(
            version.contains(&labeled_version),
            "the claude binary should report the labeled version {labeled_version}, got: {version}"
        );

        let (_, usage, code) = exec(&driver, &id, &["ctx"]).await;
        assert_eq!(code, 2, "the bare ctx helper should exit 2");
        assert!(
            usage.contains("usage: ctx"),
            "the ctx symlink should reach the shim's helper usage, got: {usage}"
        );

        let (link, _, code) = exec(&driver, &id, &["readlink", "/usr/local/bin/ctx"]).await;
        assert_eq!(code, 0);
        assert_eq!(link.trim(), "/usr/local/bin/ctx-shim");
    })
    .catch_unwind()
    .await;

    let destroyed = driver.destroy(&id).await;
    if let Err(panic) = result {
        std::panic::resume_unwind(panic);
    }
    destroyed.expect("the sandbox should be destroyed");
}
