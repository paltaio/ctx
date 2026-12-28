//! Live login-flow tests against the local daemon, ignored by default.
//!
//! The claude test starts a real `claude auth login` in a disposable
//! sandbox, verifies its login URL is relayed as a prompt, and cancels;
//! no login is completed and no credentials are needed. Run it
//! explicitly (needs the sandbox image build context):
//! `cargo test -p ctx --test login_live a_live -- --ignored --test-threads 1`
//!
//! The codex test drives a real `codex login --device-auth` to
//! completion: the relayed verification URL and one-time code print to
//! the test log (grep for `CODEX DEVICE AUTH:`), and a human must open
//! the URL and approve within the code's 15-minute lifetime. Run it
//! alone, unbuffered so the prompt is visible as it arrives:
//! `cargo test -p ctx --test login_live b_live -- --ignored --nocapture --test-threads 1`
//!
//! The claude exchange test drives the same flow as the first test past
//! the prompt: it submits a bogus code, the CLI's token exchange is
//! rejected upstream, and the flow settles as a failure with no
//! credentials written. It needs the docker daemon but no human and no
//! credentials:
//! `cargo test -p ctx --test login_live c_live -- --ignored --test-threads 1`
//!
//! The codex API-key test feeds a made-up key to a real `codex login
//! --with-api-key`, which stores it without asking the provider. It needs
//! the docker daemon but no human and no credentials:
//! `cargo test -p ctx --test login_live e_live -- --ignored --test-threads 1`
//!
//! The grok test drives a real `grok login --device-auth` to
//! completion into a scratch profile: the relayed verification URL and
//! one-time code print to the test log (grep for `GROK DEVICE AUTH:`),
//! and a human must open the URL and confirm the code. Run it alone,
//! unbuffered so the prompt is visible as it arrives:
//! `cargo test -p ctx --test login_live d_live -- --ignored --nocapture --test-threads 1`

#![expect(clippy::unwrap_used, clippy::panic, reason = "tests fail loudly")]
#![expect(
    clippy::print_stderr,
    reason = "build progress and the operator-facing device-auth prompt go to the test log"
)]

use std::os::unix::fs::PermissionsExt;
use std::sync::Arc;
use std::time::Duration;

use ctx::egress::proxy::EgressProxy;
use ctx::engine::claude::ClaudeEngine;
use ctx::engine::codex::CodexEngine;
use ctx::engine::grok::GrokEngine;
use ctx::engine::{
    AuthStatus, Engine, EngineError, LOGIN_SILENCE_TIMEOUT, LoginCtx, LoginEnv, LoginInputs,
    LoginSink,
};
use ctx::image::cache::{BinaryCache, CLAUDE_PIN, CODEX_PIN, GROK_PIN};
use ctx::profiles;
use ctx::sandbox::{DeploymentScope, DockerDriver, STATE_DIR_LABEL, SandboxDriver};
use tokio::sync::mpsc;
use tokio::time::timeout;
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;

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

/// Comfortably past the codex device code's 15-minute lifetime; the CLI
/// polls internally and exits on its own at expiry.
const DEVICE_AUTH_WAIT: Duration = Duration::from_mins(20);

#[tokio::test]
#[ignore = "requires the local docker daemon"]
async fn a_live_login_prompts_a_claude_url_and_cancel_removes_the_sandbox() {
    build_test_image().await;
    let state = tempfile::tempdir().unwrap();
    seed_engine_cache(state.path(), "claude", CLAUDE_PIN).await;
    let profile = profiles::ensure(
        state.path(),
        "claude",
        "default",
        ClaudeEngine::new().shadow_entries(),
    )
    .unwrap();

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
        state_dir_digest: DeploymentScope::resolve(state.path()).digest,
        cancel: CancellationToken::new(),
        tasks: TaskTracker::new(),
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
    assert!(
        url.contains("claude.ai") || url.contains("claude.com"),
        "unexpected login url: {url}"
    );

    cancel.cancel();
    let result = timeout(WAIT, task).await.expect("timely teardown").unwrap();
    assert!(result.is_err(), "a cancelled login does not succeed");

    let digest = DeploymentScope::resolve(state.path()).digest;
    let leftovers = driver
        .list(&[
            "ctx.login=claude".to_owned(),
            format!("{STATE_DIR_LABEL}={digest}"),
        ])
        .await
        .unwrap();
    assert!(
        leftovers.is_empty(),
        "login sandboxes leaked: {leftovers:?}"
    );
    let run_dirs = std::fs::read_dir(state.path().join("login")).map(Iterator::count);
    assert_eq!(run_dirs.unwrap_or(0), 0, "login run dirs leaked");
    proxy.shutdown();
}

#[tokio::test]
#[ignore = "requires the local docker daemon"]
async fn c_live_claude_rejected_code_fails_the_login_without_credentials() {
    build_test_image().await;
    let state = tempfile::tempdir().unwrap();
    seed_engine_cache(state.path(), "claude", CLAUDE_PIN).await;
    let profile = profiles::ensure(
        state.path(),
        "claude",
        "default",
        ClaudeEngine::new().shadow_entries(),
    )
    .unwrap();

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
        state_dir_digest: DeploymentScope::resolve(state.path()).digest,
        cancel: CancellationToken::new(),
        tasks: TaskTracker::new(),
    });

    let (prompt_tx, mut prompts) = mpsc::channel(4);
    let (input_tx, input_rx) = mpsc::channel(4);
    let flow = engine
        .login(LoginCtx {
            profile: &profile,
            method: "oauth",
            cancel: CancellationToken::new(),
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
    assert!(
        url.contains("claude.ai") || url.contains("claude.com"),
        "unexpected login url: {url}"
    );

    input_tx
        .send("bogus-test-code-1234567890#deadbeef".to_owned())
        .await
        .expect("the flow accepts the pasted code");

    let result = timeout(WAIT, task).await.expect("a timely settle").unwrap();
    let Err(EngineError::Failed { message }) = result else {
        panic!("expected a failed login, got {result:?}");
    };
    assert!(
        message.contains("claude login failed (exit 1)"),
        "detail: {message}"
    );
    // The rejection must come from the provider through the tunnel; a
    // transport-level detail (ECONNRESET, a dead proxy hop) means the
    // egress path itself is broken.
    assert!(
        message.contains("That code wasn't accepted") || message.contains("status code 400"),
        "expected the upstream rejection, got a transport failure: {message}"
    );
    assert!(
        !message.contains("bogus-test-code"),
        "the pasted code leaked into the detail"
    );

    assert!(
        !profile.dir.join(".credentials.json").exists(),
        "a failed login must not write credentials"
    );
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        AuthStatus::Unauthenticated,
        "the profile stays unauthenticated"
    );

    let digest = DeploymentScope::resolve(state.path()).digest;
    let leftovers = driver
        .list(&[
            "ctx.login=claude".to_owned(),
            format!("{STATE_DIR_LABEL}={digest}"),
        ])
        .await
        .unwrap();
    assert!(
        leftovers.is_empty(),
        "login sandboxes leaked: {leftovers:?}"
    );
    let run_dirs = std::fs::read_dir(state.path().join("login")).map(Iterator::count);
    assert_eq!(run_dirs.unwrap_or(0), 0, "login run dirs leaked");
    proxy.shutdown();
}

/// A real grok device-auth login into a scratch profile: the prompt
/// relays the verification URL and one-time code, a human confirms in
/// a browser, and the flow settles on the credential artifact. Once
/// the prompt is out the CLI polls silently and the flow's wait is
/// unbounded; the timeout here is the operator's budget.
#[tokio::test]
#[ignore = "requires the local docker daemon and a human confirming the device code in a browser"]
async fn d_live_grok_device_auth_completes_and_authenticates() {
    build_test_image().await;
    let state = tempfile::tempdir().unwrap();
    seed_engine_cache(state.path(), "grok", GROK_PIN).await;
    let profile = profiles::ensure(
        state.path(),
        "grok",
        "default",
        GrokEngine::new().shadow_entries(),
    )
    .unwrap();

    let driver: Arc<dyn SandboxDriver> =
        Arc::new(DockerDriver::connect().expect("the daemon endpoint should parse"));
    let proxy = Arc::new(EgressProxy::new());
    let engine = GrokEngine::new().with_login(LoginEnv {
        driver: Arc::clone(&driver),
        image: TEST_TAG.to_owned(),
        binaries: Arc::new(BinaryCache::new(state.path())),
        version: GROK_PIN.to_owned(),
        proxy: Arc::clone(&proxy),
        state_dir: state.path().to_owned(),
        state_dir_digest: DeploymentScope::resolve(state.path()).digest,
        cancel: CancellationToken::new(),
        tasks: TaskTracker::new(),
    });

    let (prompt_tx, mut prompts) = mpsc::channel(4);
    let (_input_tx, input_rx) = mpsc::channel(4);
    let flow = engine
        .login(LoginCtx {
            profile: &profile,
            method: "device-auth",
            cancel: CancellationToken::new(),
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
    let url = prompt.url.expect("the prompt carries the verification url");
    let code = prompt
        .user_code
        .expect("the prompt carries the one-time code");
    eprintln!("GROK DEVICE AUTH: open {url} and confirm code {code}");

    let result = timeout(DEVICE_AUTH_WAIT, task)
        .await
        .expect("a human must confirm the code within the wait budget")
        .unwrap();
    if let Err(e) = result {
        panic!("the device-auth login failed: {e}");
    }

    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        AuthStatus::Authenticated,
        "the fresh profile reports authenticated"
    );
    let auth = std::fs::metadata(profile.dir.join("auth.json"))
        .expect("auth.json lands in the profile dir");
    assert_eq!(
        auth.permissions().mode() & 0o777,
        0o600,
        "auth.json is owner-only"
    );

    let digest = DeploymentScope::resolve(state.path()).digest;
    let leftovers = driver
        .list(&[
            "ctx.login=grok".to_owned(),
            format!("{STATE_DIR_LABEL}={digest}"),
        ])
        .await
        .unwrap();
    assert!(
        leftovers.is_empty(),
        "login sandboxes leaked: {leftovers:?}"
    );
    let run_dirs = std::fs::read_dir(state.path().join("login")).map(Iterator::count);
    assert_eq!(run_dirs.unwrap_or(0), 0, "login run dirs leaked");
    proxy.shutdown();
}

#[tokio::test]
#[ignore = "requires the local docker daemon and a human approving the device code in a browser"]
async fn b_live_codex_device_auth_completes_and_authenticates() {
    build_test_image().await;
    let state = tempfile::tempdir().unwrap();
    seed_engine_cache(state.path(), "codex", CODEX_PIN).await;
    let profile = profiles::ensure(
        state.path(),
        "codex",
        "default",
        CodexEngine::new().shadow_entries(),
    )
    .unwrap();

    let driver: Arc<dyn SandboxDriver> =
        Arc::new(DockerDriver::connect().expect("the daemon endpoint should parse"));
    let proxy = Arc::new(EgressProxy::new());
    let engine = CodexEngine::new().with_login(LoginEnv {
        driver: Arc::clone(&driver),
        image: TEST_TAG.to_owned(),
        binaries: Arc::new(BinaryCache::new(state.path())),
        version: CODEX_PIN.to_owned(),
        proxy: Arc::clone(&proxy),
        state_dir: state.path().to_owned(),
        state_dir_digest: DeploymentScope::resolve(state.path()).digest,
        cancel: CancellationToken::new(),
        tasks: TaskTracker::new(),
    });

    let (prompt_tx, mut prompts) = mpsc::channel(4);
    let (_input_tx, input_rx) = mpsc::channel(4);
    let flow = engine
        .login(LoginCtx {
            profile: &profile,
            method: "device-auth",
            cancel: CancellationToken::new(),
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
    let url = prompt.url.expect("the prompt carries the verification url");
    let code = prompt
        .user_code
        .expect("the prompt carries the one-time code");
    eprintln!("CODEX DEVICE AUTH: open {url} and enter code {code}");

    let result = timeout(DEVICE_AUTH_WAIT, task)
        .await
        .expect("the CLI self-expires at 15 minutes, so the flow settles well before this")
        .unwrap();
    if let Err(e) = result {
        let message = e.to_string();
        assert!(
            !message.contains("device auth timed out"),
            "the device code expired unapproved - a human must open the URL \
             and enter the code within 15 minutes: {message}"
        );
        panic!("the device-auth login failed mechanically: {message}");
    }

    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        AuthStatus::Authenticated,
        "the fresh profile reports authenticated"
    );
    let auth = std::fs::metadata(profile.dir.join("auth.json"))
        .expect("auth.json lands in the profile dir");
    assert_eq!(
        auth.permissions().mode() & 0o777,
        0o600,
        "auth.json is owner-only"
    );

    let digest = DeploymentScope::resolve(state.path()).digest;
    let leftovers = driver
        .list(&[
            "ctx.login=codex".to_owned(),
            format!("{STATE_DIR_LABEL}={digest}"),
        ])
        .await
        .unwrap();
    assert!(
        leftovers.is_empty(),
        "login sandboxes leaked: {leftovers:?}"
    );
    let run_dirs = std::fs::read_dir(state.path().join("login")).map(Iterator::count);
    assert_eq!(run_dirs.unwrap_or(0), 0, "login run dirs leaked");
    proxy.shutdown();
}

#[tokio::test]
#[ignore = "requires the local docker daemon"]
async fn e_live_codex_api_key_login_ends_and_stores_the_key() {
    const KEY: &str = "sk-made-up-key-0123456789";
    build_test_image().await;
    let state = tempfile::tempdir().unwrap();
    seed_engine_cache(state.path(), "codex", CODEX_PIN).await;
    let profile = profiles::ensure(
        state.path(),
        "codex",
        "default",
        CodexEngine::new().shadow_entries(),
    )
    .unwrap();

    let driver: Arc<dyn SandboxDriver> =
        Arc::new(DockerDriver::connect().expect("the daemon endpoint should parse"));
    let proxy = Arc::new(EgressProxy::new());
    let digest = DeploymentScope::resolve(state.path()).digest;
    let engine = CodexEngine::new().with_login(LoginEnv {
        driver: Arc::clone(&driver),
        image: TEST_TAG.to_owned(),
        binaries: Arc::new(BinaryCache::new(state.path())),
        version: CODEX_PIN.to_owned(),
        proxy: Arc::clone(&proxy),
        state_dir: state.path().to_owned(),
        state_dir_digest: digest.clone(),
        cancel: CancellationToken::new(),
        tasks: TaskTracker::new(),
    });

    let (prompt_tx, mut prompts) = mpsc::channel(4);
    let (input_tx, input_rx) = mpsc::channel(4);
    let flow = engine
        .login(LoginCtx {
            profile: &profile,
            method: "api-key",
            cancel: CancellationToken::new(),
            events: LoginSink::new(prompt_tx),
            input: LoginInputs::new(input_rx),
        })
        .await
        .expect("the login flow should start");
    let task = tokio::spawn(flow.task);

    timeout(WAIT, prompts.recv())
        .await
        .expect("a prompt in time")
        .expect("a prompt");
    input_tx
        .send(KEY.to_owned())
        .await
        .expect("the flow accepts the pasted key");
    let result = timeout(LOGIN_SILENCE_TIMEOUT / 2, task)
        .await
        .expect("the login ends well before the silence limit")
        .unwrap();
    assert_eq!(result.expect("codex takes any key"), None);

    let auth = std::fs::read(profile.dir.join("auth.json")).unwrap();
    let auth: serde_json::Value = serde_json::from_slice(&auth).unwrap();
    assert_eq!(auth["OPENAI_API_KEY"], KEY, "the key without its newline");
    assert_eq!(
        engine.auth_status(&profile).await.unwrap(),
        AuthStatus::Authenticated
    );

    let leftovers = driver
        .list(&[
            "ctx.login=codex".to_owned(),
            format!("{STATE_DIR_LABEL}={digest}"),
        ])
        .await
        .unwrap();
    assert!(
        leftovers.is_empty(),
        "login sandboxes leaked: {leftovers:?}"
    );
    let run_dirs = std::fs::read_dir(state.path().join("login")).map(Iterator::count);
    assert_eq!(run_dirs.unwrap_or(0), 0, "login run dirs leaked");
    proxy.shutdown();
}
