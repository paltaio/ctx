//! Live egress-policy tests, ignored by default: allowlist and open
//! sessions exercised end to end through the real sandbox image
//! (curl -> shim net bridge -> proxy socket -> host proxy -> target),
//! including a CONNECT tunnel to a non-443 port. The proxy dials targets
//! from the host, so host-loopback origins stand in for the outside
//! world and no external network is needed.
//!
//! Run explicitly:
//! ```sh
//! cargo build -p ctx-shim --release --target x86_64-unknown-linux-musl
//! cargo test -p ctx --test egress_live -- --ignored --test-threads 1
//! ```
//!
//! The tests build only the dedicated `ctx-sandbox-test:latest` tag (so
//! layer cache persists across runs), create only containers labeled
//! with their own random session id plus a `ctx.test` marker, and remove
//! them even when an assertion fails. Nothing else on the daemon is
//! touched and no image is removed.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]
#![expect(clippy::print_stderr, reason = "build progress goes to the test log")]

use std::os::unix::fs::PermissionsExt;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;

use ctx::egress::proxy::EgressProxy;
use ctx::egress::{EgressMode, EgressPolicy};
use ctx::engine::ExecSpec;
use ctx::image::{BuildRequest, ImageBuilder};
use ctx::sandbox::{BindMount, DockerDriver, MountMode, SandboxDriver, SandboxId, SandboxSpec};
use futures_util::FutureExt;

#[path = "common/exec.rs"]
mod common_exec;
#[path = "common/http.rs"]
#[expect(dead_code, reason = "this binary uses only the fixed-body origin")]
mod common_http;
#[path = "common/image.rs"]
#[expect(dead_code, reason = "this binary uses only the tag and repo root")]
mod common_image;
#[path = "common/sandbox.rs"]
#[expect(dead_code, reason = "this binary uses only the sid helper")]
mod common_sandbox;
#[path = "common/shim.rs"]
mod common_shim;
use common_http::origin;
use common_image::{TEST_TAG, repo_root};
use common_sandbox::test_sid;
use common_shim::{BRIDGE_PROXY_URL, build_shim};

/// A live sandbox wired to a host proxy under one session policy: the
/// real image with its baked-in shim as pid 1 and the session run dir
/// mounted at `/ctx/sock`.
struct Rig {
    driver: DockerDriver,
    id: SandboxId,
    proxy: Arc<EgressProxy>,
    /// Holds the run dir (and its proxy socket) for the rig's lifetime.
    _state: tempfile::TempDir,
}

/// Builds the shim and the test image, binds a session proxy under the
/// given policy, and starts a sandbox whose shim bridges onto it.
async fn rig(policy: EgressPolicy) -> Rig {
    let shim = build_shim();
    let builder = ImageBuilder::connect().expect("the daemon endpoint should parse");
    builder
        .build(
            &BuildRequest {
                tag: TEST_TAG.to_owned(),
                context_dir: repo_root().join("image"),
                shim,
            },
            |line| eprintln!("{line}"),
        )
        .await
        .expect("the image should build");

    let state = tempfile::tempdir().expect("the state dir should create");
    let run_dir = state.path().join("run");
    std::fs::create_dir(&run_dir).expect("the run dir should create");
    // The production scheme: a world-connectable socket confined by an
    // owner-only run dir.
    std::fs::set_permissions(&run_dir, std::fs::Permissions::from_mode(0o700))
        .expect("the run dir permissions should set");

    let proxy = Arc::new(EgressProxy::new());
    let sid = test_sid();
    proxy
        .serve_session(&sid, &run_dir, policy)
        .await
        .expect("the session proxy should bind");

    let driver = DockerDriver::connect().expect("the daemon endpoint should parse");
    let mut spec = SandboxSpec::new(TEST_TAG, &sid, "test-state");
    spec.command = vec!["/usr/local/bin/ctx-shim".to_owned(), "init".to_owned()];
    spec.extra_labels
        .push(("ctx.test".to_owned(), "1".to_owned()));
    spec.mounts = vec![BindMount {
        host: run_dir,
        container: "/ctx/sock".to_owned(),
        mode: MountMode::ReadWrite,
    }];
    let id = driver
        .create(&spec)
        .await
        .expect("the sandbox should create and start");
    Rig {
        driver,
        id,
        proxy,
        _state: state,
    }
}

/// Composes a policy with no providers and no deny list.
fn policy(mode: EgressMode, allow: &[&str]) -> EgressPolicy {
    EgressPolicy::compose(
        std::iter::empty::<String>(),
        mode,
        &allow.iter().map(ToString::to_string).collect::<Vec<_>>(),
        &[],
    )
    .unwrap()
}

/// Runs a shell script in the sandbox with the engines' proxy env set,
/// returning the exit code and both output streams.
async fn run(driver: &DockerDriver, id: &SandboxId, script: &str) -> (i64, String, String) {
    let spec = ExecSpec::Sandbox {
        argv: vec!["/bin/sh".to_owned(), "-c".to_owned(), script.to_owned()],
        env: vec![
            ("http_proxy".to_owned(), BRIDGE_PROXY_URL.to_owned()),
            ("HTTP_PROXY".to_owned(), BRIDGE_PROXY_URL.to_owned()),
        ],
        cwd: None,
        stdin: None,
        interactive: false,
        tty: false,
    };
    common_exec::run(driver, id, &spec).await
}

/// A script that retries a proxied curl of the origin until the shim's
/// bridge is listening, printing the body it fetched.
fn probe_script(origin_port: u16) -> String {
    format!(
        "i=0; while [ $i -lt 50 ]; do \
           out=\"$(curl -sf http://127.0.0.1:{origin_port}/hello)\" \
             && {{ printf '%s' \"$out\"; exit 0; }}; \
           i=$((i+1)); sleep 0.1; \
         done; echo bridge timeout >&2; exit 1"
    )
}

#[tokio::test]
#[ignore = "requires the local docker daemon"]
async fn an_allowlist_session_serves_allowed_origins_and_403s_unlisted_hosts() {
    let origin_port = origin("allowlisted hello").await;
    let rig = rig(policy(EgressMode::Allowlist, &["127.0.0.1"])).await;

    let result = AssertUnwindSafe(async {
        // The allowlisted origin answers through the whole chain.
        let (code, stdout, stderr) = run(&rig.driver, &rig.id, &probe_script(origin_port)).await;
        assert_eq!(code, 0, "stdout: {stdout}, stderr: {stderr}");
        assert_eq!(stdout, "allowlisted hello");

        // An unlisted host is a 403 whose body is exactly the contract
        // wording.
        let (code, stdout, stderr) = run(
            &rig.driver,
            &rig.id,
            "curl -s -w '|%{http_code}' http://denied.example/",
        )
        .await;
        assert_eq!(code, 0, "stdout: {stdout}, stderr: {stderr}");
        assert_eq!(
            stdout,
            "domain denied.example is not in the egress allowlist|403"
        );
    })
    .catch_unwind()
    .await;

    let destroyed = rig.driver.destroy(&rig.id).await;
    rig.proxy.shutdown();
    if let Err(panic) = result {
        std::panic::resume_unwind(panic);
    }
    destroyed.expect("the sandbox should be destroyed");
}

#[tokio::test]
#[ignore = "requires the local docker daemon"]
async fn an_open_session_reaches_unlisted_origins_and_tunnels_connect_off_443() {
    let origin_port = origin("open hello").await;
    let rig = rig(policy(EgressMode::Open, &[])).await;

    let result = AssertUnwindSafe(async {
        // The origin sits on no list, so reaching it is the open-mode
        // forward under test.
        let (code, stdout, stderr) = run(&rig.driver, &rig.id, &probe_script(origin_port)).await;
        assert_eq!(code, 0, "stdout: {stdout}, stderr: {stderr}");
        assert_eq!(stdout, "open hello");

        // A CONNECT tunnel to the origin's non-443 port carries the
        // request out and the body back through the raw tunnel.
        let script = format!(
            "curl -s --proxytunnel -w '|%{{http_code}}' http://127.0.0.1:{origin_port}/hello"
        );
        let (code, stdout, stderr) = run(&rig.driver, &rig.id, &script).await;
        assert_eq!(code, 0, "stdout: {stdout}, stderr: {stderr}");
        assert_eq!(stdout, "open hello|200");
    })
    .catch_unwind()
    .await;

    let destroyed = rig.driver.destroy(&rig.id).await;
    rig.proxy.shutdown();
    if let Err(panic) = result {
        std::panic::resume_unwind(panic);
    }
    destroyed.expect("the sandbox should be destroyed");
}
