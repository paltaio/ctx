//! Live claude login-flow test against the local daemon, ignored by
//! default: a real `claude auth login` starts in a disposable sandbox,
//! its login URL is relayed as a prompt, and cancellation removes the
//! sandbox. No login is completed and no credentials are needed.
//!
//! Run explicitly (needs the sandbox image build context):
//! `cargo test -p ctx --test login_live -- --ignored --test-threads 1`

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]
#![expect(clippy::print_stderr, reason = "build progress goes to the test log")]

use std::sync::Arc;
use std::time::Duration;

use ctx::egress::proxy::EgressProxy;
use ctx::engine::claude::ClaudeEngine;
use ctx::engine::{Engine, LoginCtx, LoginEnv, LoginInputs, LoginSink};
use ctx::image::cache::{BinaryCache, CLAUDE_PIN};
use ctx::profiles;
use ctx::sandbox::{DockerDriver, SandboxDriver};
use tokio::sync::mpsc;
use tokio::time::timeout;
use tokio_util::sync::CancellationToken;

#[path = "common/credentials.rs"]
mod common_credentials;
#[path = "common/exec.rs"]
mod common_exec;
#[path = "common/image.rs"]
mod common_image;
#[path = "common/live.rs"]
#[expect(dead_code, reason = "this binary uses only the image builder")]
mod common_live;
#[path = "common/sandbox.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_sandbox;
#[path = "common/shim.rs"]
#[expect(dead_code, reason = "this binary uses only the shim builder")]
mod common_shim;
use common_image::{TEST_TAG, seed_engine_cache};
use common_live::build_test_image;

const WAIT: Duration = Duration::from_mins(2);

#[tokio::test]
#[ignore = "requires the local docker daemon"]
async fn a_live_login_prompts_a_claude_url_and_cancel_removes_the_sandbox() {
    build_test_image().await;
    let state = tempfile::tempdir().unwrap();
    seed_engine_cache(state.path(), "claude", CLAUDE_PIN).await;
    let profile = profiles::ensure(state.path(), "claude", "default").unwrap();

    let driver: Arc<dyn SandboxDriver> =
        Arc::new(DockerDriver::connect().expect("the daemon endpoint should parse"));
    let proxy = Arc::new(EgressProxy::new());
    let engine = ClaudeEngine::new().with_login(LoginEnv {
        driver: Arc::clone(&driver),
        image: TEST_TAG.to_owned(),
        binaries: Arc::new(BinaryCache::new(state.path())),
        version: CLAUDE_PIN.to_owned(),
        proxy: Arc::clone(&proxy),
        state_dir: state.path().to_owned(),
    });

    let (prompt_tx, mut prompts) = mpsc::channel(4);
    let (_input_tx, input_rx) = mpsc::channel(4);
    let cancel = CancellationToken::new();
    let flow = engine
        .login(LoginCtx {
            profile: &profile,
            method: "oauth",
            cancel: cancel.clone(),
            events: LoginSink::new(prompt_tx),
            input: LoginInputs::new(input_rx),
        })
        .await
        .expect("the login flow should start");
    let task = tokio::spawn(flow.task);

    let prompt = timeout(WAIT, prompts.recv())
        .await
        .expect("a prompt in time")
        .expect("a prompt");
    let url = prompt.url.expect("the prompt carries the login url");
    assert!(url.contains("claude.com"), "unexpected login url: {url}");

    cancel.cancel();
    let result = timeout(WAIT, task).await.expect("timely teardown").unwrap();
    assert!(result.is_err(), "a cancelled login does not succeed");

    let leftovers = driver.list("ctx.login=claude").await.unwrap();
    assert!(
        leftovers.is_empty(),
        "login sandboxes leaked: {leftovers:?}"
    );
    let run_dirs = std::fs::read_dir(state.path().join("login")).map(Iterator::count);
    assert_eq!(run_dirs.unwrap_or(0), 0, "login run dirs leaked");
    proxy.shutdown();
}
