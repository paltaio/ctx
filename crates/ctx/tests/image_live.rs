//! Live sandbox-image test against the local daemon, ignored by default:
//! builds the environment-only image through the Engine API builder,
//! then runs the ctx shim and the cached claude binary from a read-only
//! engine-bin mount inside a container created from it.
//!
//! Run explicitly (the first run downloads the claude binary into the
//! shared test cache):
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

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::panic::AssertUnwindSafe;

use ctx::engine::ExecSpec;
use ctx::image::cache::{BinaryCache, CLAUDE_PIN};
use ctx::image::{BuildRequest, ImageBuilder};
use ctx::sandbox::{BindMount, DockerDriver, MountMode, SandboxDriver, SandboxId, SandboxSpec};
use futures_util::FutureExt;

#[path = "common/exec.rs"]
mod common_exec;
#[path = "common/image.rs"]
mod common_image;
#[path = "common/sandbox.rs"]
#[expect(dead_code, reason = "this binary uses only the sid helper")]
mod common_sandbox;
use common_image::{TEST_TAG, repo_root, seed_engine_cache};
use common_sandbox::test_sid;

/// Runs argv in the sandbox with the autoupdater disabled, returning the
/// exit code and both output streams.
async fn exec(driver: &DockerDriver, id: &SandboxId, argv: &[&str]) -> (i64, String, String) {
    let spec = ExecSpec::Sandbox {
        argv: argv.iter().map(ToString::to_string).collect(),
        env: vec![("DISABLE_AUTOUPDATER".to_owned(), "1".to_owned())],
        cwd: None,
        stdin: None,
        interactive: false,
        tty: false,
    };
    common_exec::run(driver, id, &spec).await
}

#[tokio::test]
#[ignore = "requires the local docker daemon and downloads the claude binary"]
async fn the_built_image_runs_the_shim_and_the_mounted_claude_binary() {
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
    let label = status
        .label
        .expect("the image should carry its build label");
    eprintln!("image label -> {label}");

    let state = tempfile::tempdir().expect("the state dir should create");
    seed_engine_cache(state.path(), "claude", CLAUDE_PIN).await;

    let driver = DockerDriver::connect().expect("the daemon endpoint should parse");
    let sid = test_sid();
    let mut spec = SandboxSpec::new(TEST_TAG, &sid, "test-state");
    spec.command = vec!["sleep".to_owned(), "300".to_owned()];
    spec.extra_labels
        .push(("ctx.test".to_owned(), "1".to_owned()));
    spec.mounts = vec![BindMount {
        host: BinaryCache::new(state.path()).version_dir("claude", CLAUDE_PIN),
        container: "/ctx/engine-bin/claude".to_owned(),
        mode: MountMode::ReadOnly,
    }];
    let id = driver
        .create(&spec)
        .await
        .expect("the sandbox should create and start");

    let result = AssertUnwindSafe(async {
        let (code, uid, _) = exec(&driver, &id, &["id", "-u"]).await;
        eprintln!("id -u -> {} (exit {code})", uid.trim());
        assert_eq!(code, 0);
        assert_eq!(uid.trim(), "1000", "execs should run as the agent uid");

        // The image is the environment only: no engine CLI on PATH.
        let (code, _, _) = exec(&driver, &id, &["sh", "-c", "command -v claude"]).await;
        assert_ne!(code, 0, "the image should carry no claude binary");

        // The pinned binary executes from the read-only mount.
        let bin = "/ctx/engine-bin/claude/claude";
        let (code, version, stderr) = exec(&driver, &id, &[bin, "--version"]).await;
        eprintln!("{bin} --version -> {} (exit {code})", version.trim());
        assert_eq!(code, 0, "claude --version should exit 0, stderr: {stderr}");
        assert!(
            version.contains(CLAUDE_PIN),
            "the mounted binary should report the pinned version {CLAUDE_PIN}, got: {version}"
        );

        // The mount is read-only from inside.
        let (code, _, _) = exec(&driver, &id, &["touch", "/ctx/engine-bin/claude/x"]).await;
        assert_ne!(code, 0, "the engine-bin mount should refuse writes");

        let (code, _, usage) = exec(&driver, &id, &["ctx"]).await;
        assert_eq!(code, 2, "the bare ctx helper should exit 2");
        assert!(
            usage.contains("usage: ctx"),
            "the ctx symlink should reach the shim's helper usage, got: {usage}"
        );

        let (code, link, _) = exec(&driver, &id, &["readlink", "/usr/local/bin/ctx"]).await;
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

#[tokio::test]
#[ignore = "requires the local docker daemon"]
async fn a_helpers_dir_mount_resolves_by_bare_name_on_path() {
    let root = repo_root();
    let builder = ImageBuilder::connect().expect("the daemon endpoint should parse");
    builder
        .build(
            &BuildRequest {
                tag: TEST_TAG.to_owned(),
                context_dir: root.join("image"),
                shim: root.join("target/x86_64-unknown-linux-musl/release/ctx-shim"),
            },
            |line| eprintln!("{line}"),
        )
        .await
        .expect("the image should build");

    // Rootless UID remapping shows the host-owned dir as root-owned
    // inside, so the sandbox user needs world traverse and exec bits.
    let helpers = tempfile::tempdir().expect("the helpers dir should create");
    fs::set_permissions(helpers.path(), fs::Permissions::from_mode(0o755))
        .expect("the helpers dir permissions should set");
    let script = helpers.path().join("ctx-hello");
    fs::write(&script, "#!/bin/sh\necho helper-ok\n").expect("the helper should write");
    fs::set_permissions(&script, fs::Permissions::from_mode(0o755))
        .expect("the helper permissions should set");

    let driver = DockerDriver::connect().expect("the daemon endpoint should parse");
    let sid = test_sid();
    let mut spec = SandboxSpec::new(TEST_TAG, &sid, "test-state");
    spec.command = vec!["sleep".to_owned(), "300".to_owned()];
    spec.extra_labels
        .push(("ctx.test".to_owned(), "1".to_owned()));
    spec.mounts = vec![BindMount {
        host: helpers.path().to_owned(),
        container: "/ctx/bin".to_owned(),
        mode: MountMode::ReadOnly,
    }];
    let id = driver
        .create(&spec)
        .await
        .expect("the sandbox should create and start");

    let result = AssertUnwindSafe(async {
        let (code, path, _) = exec(&driver, &id, &["sh", "-c", "printf %s \"$PATH\""]).await;
        eprintln!("PATH -> {path} (exit {code})");
        assert_eq!(code, 0);
        assert!(
            path.ends_with(":/ctx/bin"),
            "/ctx/bin should sit at the end of the image PATH, got: {path}"
        );

        // The helper resolves by bare name through the image PATH.
        let (code, out, stderr) = exec(&driver, &id, &["ctx-hello"]).await;
        assert_eq!(code, 0, "the helper should run, stderr: {stderr}");
        assert_eq!(out.trim(), "helper-ok");

        // The mount is read-only from inside.
        let (code, _, _) = exec(&driver, &id, &["touch", "/ctx/bin/x"]).await;
        assert_ne!(code, 0, "the helpers mount should refuse writes");
    })
    .catch_unwind()
    .await;

    let destroyed = driver.destroy(&id).await;
    if let Err(panic) = result {
        std::panic::resume_unwind(panic);
    }
    destroyed.expect("the sandbox should be destroyed");
}
