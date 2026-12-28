//! Shared login-flow scaffolding: the scripted driver environment, the
//! operator-side channel ends, and the run-dir leak check.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use ctx::egress::proxy::EgressProxy;
use ctx::engine::{LoginEnv, LoginInputs, LoginPromptDetail, LoginSink};
use ctx::image::cache::BinaryCache;
use ctx::sandbox::{DeploymentScope, SandboxDriver};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;

use crate::common_driver::FakeDriver;

pub(crate) const LOGIN_WAIT: Duration = Duration::from_secs(5);

pub(crate) fn login_env(driver: Arc<dyn SandboxDriver>, state: &Path) -> LoginEnv {
    LoginEnv {
        driver,
        image: "ctx-sandbox:test".to_owned(),
        binaries: Arc::new(BinaryCache::new(state)),
        version: "0".to_owned(),
        proxy: Arc::new(EgressProxy::new()),
        state_dir: state.to_owned(),
        state_dir_digest: DeploymentScope::resolve(state).digest,
        cancel: CancellationToken::new(),
        tasks: TaskTracker::new(),
    }
}

/// A scripted flow's fixed pieces: driver, state dir, profile dir, and
/// the operator-side channel ends.
pub(crate) struct LoginRig {
    pub(crate) state: tempfile::TempDir,
    pub(crate) profile: PathBuf,
    pub(crate) driver: Arc<FakeDriver>,
    pub(crate) env: LoginEnv,
    pub(crate) prompts: mpsc::Receiver<LoginPromptDetail>,
    pub(crate) sink: LoginSink,
    pub(crate) input_tx: mpsc::Sender<String>,
    pub(crate) inputs: LoginInputs,
    pub(crate) cancel: CancellationToken,
}

pub(crate) fn login_rig(script: &str) -> LoginRig {
    let state = tempfile::tempdir().unwrap();
    let profile = state.path().join("profile");
    fs::create_dir_all(&profile).unwrap();
    let driver = Arc::new(FakeDriver::new());
    driver.set_login_script(script);
    let env = login_env(Arc::clone(&driver) as Arc<dyn SandboxDriver>, state.path());
    let (prompt_tx, prompts) = mpsc::channel(4);
    let (input_tx, input_rx) = mpsc::channel(4);
    LoginRig {
        state,
        profile,
        driver,
        env,
        prompts,
        sink: LoginSink::new(prompt_tx),
        input_tx,
        inputs: LoginInputs::new(input_rx),
        cancel: CancellationToken::new(),
    }
}

/// The flow's per-run directory tree is gone once the flow returns.
pub(crate) fn assert_run_dir_cleaned(state: &Path) {
    let leftover = fs::read_dir(state.join("login")).map(Iterator::count);
    assert_eq!(leftover.unwrap_or(0), 0, "the login run dir leaked");
}
