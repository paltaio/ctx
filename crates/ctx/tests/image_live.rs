//! Live sandbox-image tests against the local daemon, ignored by
//! default: builds the environment-only image through the Engine API
//! builder, then runs the ctx shim and the cached claude binary from a
//! read-only engine-bin mount inside a container created from it;
//! sibling tests run the cached codex, opencode, grok, and antigravity
//! binaries the same way.
//!
//! Run explicitly (the first run downloads the claude, codex, opencode,
//! grok, and antigravity binaries into the shared test cache):
//! `cargo test -p ctx --test image_live -- --ignored --test-threads 1`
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
use ctx::image::cache::{
    ANTIGRAVITY_PIN, BinaryCache, CLAUDE_PIN, CODEX_PIN, GROK_PIN, OPENCODE_PIN,
};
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
#[path = "common/shim.rs"]
#[expect(dead_code, reason = "this binary uses only the shim builder")]
mod common_shim;
use common_image::{TEST_TAG, repo_root, seed_engine_cache};
use common_sandbox::test_sid;
use common_shim::build_shim;

/// Runs argv in the sandbox with the autoupdater disabled, returning the
/// exit code and both output streams.
async fn exec(driver: &DockerDriver, id: &SandboxId, argv: &[&str]) -> (i64, String, String) {
    exec_env(
        driver,
        id,
        argv,
        &[("DISABLE_AUTOUPDATER".to_owned(), "1".to_owned())],
    )
    .await
}

/// Runs argv in the sandbox with the given env, returning the exit code
/// and both output streams.
async fn exec_env(
    driver: &DockerDriver,
    id: &SandboxId,
    argv: &[&str],
    env: &[(String, String)],
) -> (i64, String, String) {
    let spec = ExecSpec::Sandbox {
        argv: argv.iter().map(ToString::to_string).collect(),
        env: env.to_vec(),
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
        shim: build_shim(),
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

        let (code, usage, _) = exec(&driver, &id, &["ctx"]).await;
        assert_eq!(code, 0, "the bare ctx helper should print usage and exit 0");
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

/// The codex binary and its code-mode host companion - both static musl
/// ELFs - execute from the read-only engine-bin mount as uid 1000 and
/// report the pin; the mount refuses writes.
#[tokio::test]
#[ignore = "requires the local docker daemon and downloads the codex binary"]
async fn the_built_image_runs_the_mounted_codex_binary() {
    let root = repo_root();
    let builder = ImageBuilder::connect().expect("the daemon endpoint should parse");
    builder
        .build(
            &BuildRequest {
                tag: TEST_TAG.to_owned(),
                context_dir: root.join("image"),
                shim: build_shim(),
            },
            |line| eprintln!("{line}"),
        )
        .await
        .expect("the image should build");

    let state = tempfile::tempdir().expect("the state dir should create");
    seed_engine_cache(state.path(), "codex", CODEX_PIN).await;

    let driver = DockerDriver::connect().expect("the daemon endpoint should parse");
    let sid = test_sid();
    let mut spec = SandboxSpec::new(TEST_TAG, &sid, "test-state");
    spec.command = vec!["sleep".to_owned(), "300".to_owned()];
    spec.extra_labels
        .push(("ctx.test".to_owned(), "1".to_owned()));
    spec.mounts = vec![BindMount {
        host: BinaryCache::new(state.path()).version_dir("codex", CODEX_PIN),
        container: "/ctx/engine-bin/codex".to_owned(),
        mode: MountMode::ReadOnly,
    }];
    let id = driver
        .create(&spec)
        .await
        .expect("the sandbox should create and start");

    let env = [("HOME".to_owned(), "/home/agent".to_owned())];
    let result = AssertUnwindSafe(async {
        let (code, uid, _) = exec(&driver, &id, &["id", "-u"]).await;
        assert_eq!(code, 0);
        assert_eq!(uid.trim(), "1000", "execs should run as the agent uid");

        // The image is the environment only: no engine CLI on PATH.
        let (code, _, _) = exec(&driver, &id, &["sh", "-c", "command -v codex"]).await;
        assert_ne!(code, 0, "the image should carry no codex binary");

        // The pinned binary executes from the read-only mount.
        let bin = "/ctx/engine-bin/codex/codex";
        let (code, version, stderr) = exec_env(&driver, &id, &[bin, "--version"], &env).await;
        eprintln!("{bin} --version -> {} (exit {code})", version.trim());
        assert_eq!(code, 0, "codex --version should exit 0, stderr: {stderr}");
        assert!(
            version.contains(CODEX_PIN),
            "the mounted binary should report the pinned version {CODEX_PIN}, got: {version}"
        );

        // The code-mode companion sits beside the binary and is
        // executable by the sandbox user.
        let companion = "/ctx/engine-bin/codex/codex-code-mode-host";
        let (code, _, stderr) = exec(&driver, &id, &["test", "-x", companion]).await;
        assert_eq!(
            code, 0,
            "{companion} should be present and executable as uid 1000, stderr: {stderr}"
        );

        // The mount is read-only from inside.
        let (code, _, _) = exec(&driver, &id, &["touch", "/ctx/engine-bin/codex/x"]).await;
        assert_ne!(code, 0, "the engine-bin mount should refuse writes");
    })
    .catch_unwind()
    .await;

    let destroyed = driver.destroy(&id).await;
    if let Err(panic) = result {
        std::panic::resume_unwind(panic);
    }
    destroyed.expect("the sandbox should be destroyed");
}

/// The opencode binary - a Bun single-file executable linked against
/// glibc alone - executes from the read-only engine-bin mount and
/// reports the pin. It creates its config, data, state, and cache roots
/// under `HOME` on any invocation, so the exec names the image user's
/// home; the mount itself refuses writes.
#[tokio::test]
#[ignore = "requires the local docker daemon and downloads the opencode binary"]
async fn the_built_image_runs_the_mounted_opencode_binary() {
    let root = repo_root();
    let builder = ImageBuilder::connect().expect("the daemon endpoint should parse");
    builder
        .build(
            &BuildRequest {
                tag: TEST_TAG.to_owned(),
                context_dir: root.join("image"),
                shim: build_shim(),
            },
            |line| eprintln!("{line}"),
        )
        .await
        .expect("the image should build");

    let state = tempfile::tempdir().expect("the state dir should create");
    seed_engine_cache(state.path(), "opencode", OPENCODE_PIN).await;

    let driver = DockerDriver::connect().expect("the daemon endpoint should parse");
    let sid = test_sid();
    let mut spec = SandboxSpec::new(TEST_TAG, &sid, "test-state");
    spec.command = vec!["sleep".to_owned(), "300".to_owned()];
    spec.extra_labels
        .push(("ctx.test".to_owned(), "1".to_owned()));
    spec.mounts = vec![BindMount {
        host: BinaryCache::new(state.path()).version_dir("opencode", OPENCODE_PIN),
        container: "/ctx/engine-bin/opencode".to_owned(),
        mode: MountMode::ReadOnly,
    }];
    let id = driver
        .create(&spec)
        .await
        .expect("the sandbox should create and start");

    let env = [
        ("HOME".to_owned(), "/home/agent".to_owned()),
        ("OPENCODE_DISABLE_AUTOUPDATE".to_owned(), "1".to_owned()),
        ("OPENCODE_DISABLE_MODELS_FETCH".to_owned(), "1".to_owned()),
        (
            "OPENCODE_DISABLE_DEFAULT_PLUGINS".to_owned(),
            "1".to_owned(),
        ),
    ];
    let result = AssertUnwindSafe(async {
        // The image is the environment only: no engine CLI on PATH.
        let (code, _, _) = exec(&driver, &id, &["sh", "-c", "command -v opencode"]).await;
        assert_ne!(code, 0, "the image should carry no opencode binary");

        // The pinned binary executes from the read-only mount.
        let bin = "/ctx/engine-bin/opencode/opencode";
        let (code, version, stderr) = exec_env(&driver, &id, &[bin, "--version"], &env).await;
        eprintln!("{bin} --version -> {} (exit {code})", version.trim());
        assert_eq!(
            code, 0,
            "opencode --version should exit 0, stderr: {stderr}"
        );
        assert_eq!(
            version.trim(),
            format!("opencode v{OPENCODE_PIN}"),
            "the mounted binary should report the pinned version"
        );

        // The mount is read-only from inside.
        let (code, _, _) = exec(&driver, &id, &["touch", "/ctx/engine-bin/opencode/x"]).await;
        assert_ne!(code, 0, "the engine-bin mount should refuse writes");
    })
    .catch_unwind()
    .await;

    let destroyed = driver.destroy(&id).await;
    if let Err(panic) = result {
        std::panic::resume_unwind(panic);
    }
    destroyed.expect("the sandbox should be destroyed");
}

/// The grok binary - a single static-pie ELF with no companions -
/// executes from the read-only engine-bin mount and reports the pin.
/// The exec names the image user's home so the version run's bootstrap
/// writes land outside the mount; the mount itself refuses writes.
#[tokio::test]
#[ignore = "requires the local docker daemon and downloads the grok binary"]
async fn the_built_image_runs_the_mounted_grok_binary() {
    let root = repo_root();
    let builder = ImageBuilder::connect().expect("the daemon endpoint should parse");
    builder
        .build(
            &BuildRequest {
                tag: TEST_TAG.to_owned(),
                context_dir: root.join("image"),
                shim: build_shim(),
            },
            |line| eprintln!("{line}"),
        )
        .await
        .expect("the image should build");

    let state = tempfile::tempdir().expect("the state dir should create");
    seed_engine_cache(state.path(), "grok", GROK_PIN).await;

    let driver = DockerDriver::connect().expect("the daemon endpoint should parse");
    let sid = test_sid();
    let mut spec = SandboxSpec::new(TEST_TAG, &sid, "test-state");
    spec.command = vec!["sleep".to_owned(), "300".to_owned()];
    spec.extra_labels
        .push(("ctx.test".to_owned(), "1".to_owned()));
    spec.mounts = vec![BindMount {
        host: BinaryCache::new(state.path()).version_dir("grok", GROK_PIN),
        container: "/ctx/engine-bin/grok".to_owned(),
        mode: MountMode::ReadOnly,
    }];
    let id = driver
        .create(&spec)
        .await
        .expect("the sandbox should create and start");

    let env = [("HOME".to_owned(), "/home/agent".to_owned())];
    let result = AssertUnwindSafe(async {
        // The image is the environment only: no engine CLI on PATH.
        let (code, _, _) = exec(&driver, &id, &["sh", "-c", "command -v grok"]).await;
        assert_ne!(code, 0, "the image should carry no grok binary");

        // The pinned binary executes from the read-only mount. The
        // check is `--version`: `version --json` fails intermittently
        // on a cold home.
        let bin = "/ctx/engine-bin/grok/grok";
        let (code, version, stderr) = exec_env(&driver, &id, &[bin, "--version"], &env).await;
        eprintln!("{bin} --version -> {} (exit {code})", version.trim());
        assert_eq!(code, 0, "grok --version should exit 0, stderr: {stderr}");
        assert!(
            version.contains(GROK_PIN),
            "the mounted binary should report the pinned version {GROK_PIN}, got: {version}"
        );

        // The mount is read-only from inside.
        let (code, _, _) = exec(&driver, &id, &["touch", "/ctx/engine-bin/grok/x"]).await;
        assert_ne!(code, 0, "the engine-bin mount should refuse writes");
    })
    .catch_unwind()
    .await;

    let destroyed = driver.destroy(&id).await;
    if let Err(panic) = result {
        std::panic::resume_unwind(panic);
    }
    destroyed.expect("the sandbox should be destroyed");
}

/// The antigravity binary - one glibc executable with no companions -
/// executes from the read-only engine-bin mount as uid 1000 and reports
/// the pin. The exec turns the updater off and names the image user's
/// home for whatever the CLI unpacks; the mount itself refuses writes.
#[tokio::test]
#[ignore = "requires the local docker daemon and downloads the antigravity binary"]
async fn the_built_image_runs_the_mounted_antigravity_binary() {
    let root = repo_root();
    let builder = ImageBuilder::connect().expect("the daemon endpoint should parse");
    builder
        .build(
            &BuildRequest {
                tag: TEST_TAG.to_owned(),
                context_dir: root.join("image"),
                shim: build_shim(),
            },
            |line| eprintln!("{line}"),
        )
        .await
        .expect("the image should build");

    let state = tempfile::tempdir().expect("the state dir should create");
    seed_engine_cache(state.path(), "antigravity", ANTIGRAVITY_PIN).await;

    let driver = DockerDriver::connect().expect("the daemon endpoint should parse");
    let sid = test_sid();
    let mut spec = SandboxSpec::new(TEST_TAG, &sid, "test-state");
    spec.command = vec!["sleep".to_owned(), "300".to_owned()];
    spec.extra_labels
        .push(("ctx.test".to_owned(), "1".to_owned()));
    spec.mounts = vec![BindMount {
        host: BinaryCache::new(state.path()).version_dir("antigravity", ANTIGRAVITY_PIN),
        container: "/ctx/engine-bin/antigravity".to_owned(),
        mode: MountMode::ReadOnly,
    }];
    let id = driver
        .create(&spec)
        .await
        .expect("the sandbox should create and start");

    let env = [
        ("HOME".to_owned(), "/home/agent".to_owned()),
        ("AGY_CLI_DISABLE_AUTO_UPDATE".to_owned(), "true".to_owned()),
    ];
    let result = AssertUnwindSafe(async {
        let (code, uid, _) = exec(&driver, &id, &["id", "-u"]).await;
        assert_eq!(code, 0);
        assert_eq!(uid.trim(), "1000", "execs should run as the agent uid");

        // The image is the environment only: no engine CLI on PATH.
        let (code, _, _) = exec(&driver, &id, &["sh", "-c", "command -v antigravity"]).await;
        assert_ne!(code, 0, "the image should carry no antigravity binary");

        // The pinned binary executes from the read-only mount.
        let bin = "/ctx/engine-bin/antigravity/antigravity";
        let (code, version, stderr) = exec_env(&driver, &id, &[bin, "--version"], &env).await;
        eprintln!("{bin} --version -> {} (exit {code})", version.trim());
        assert_eq!(
            code, 0,
            "antigravity --version should exit 0, stderr: {stderr}"
        );
        assert_eq!(
            version.trim(),
            ANTIGRAVITY_PIN,
            "the mounted binary should report the pinned version"
        );

        // The mount is read-only from inside.
        let (code, _, _) = exec(&driver, &id, &["touch", "/ctx/engine-bin/antigravity/x"]).await;
        assert_ne!(code, 0, "the engine-bin mount should refuse writes");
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
                shim: build_shim(),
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
