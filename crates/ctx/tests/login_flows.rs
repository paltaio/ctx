//! The login flows that take a pasted value, against a CLI that reads its
//! input to the end before it does anything else.

#![expect(clippy::unwrap_used, clippy::panic, reason = "tests fail loudly")]

use std::fs;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use ctx::engine::codex::{LoginMethod, run_login_flow};
use ctx::engine::{EngineError, LOGIN_SILENCE_TIMEOUT, LoginEnv, LoginInputs, LoginSink};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio::time::{advance, pause, resume, sleep, timeout};
use tokio_util::sync::CancellationToken;

#[path = "common/driver.rs"]
#[expect(dead_code, reason = "this binary uses only the login half")]
mod common_driver;
#[path = "common/login.rs"]
#[expect(dead_code, reason = "this binary has its own time limit")]
mod common_login;
use common_driver::FakeDriver;
use common_login::{LoginRig, assert_run_dir_cleaned, login_rig};

/// Far below the silence limit, so a flow that ends by it is told apart.
const WAIT: Duration = Duration::from_secs(30);

const SECRET: &str = "sk-synthetic-key";

type Login = Result<Option<String>, EngineError>;

type RunLogin = fn(
    LoginEnv,
    PathBuf,
    LoginSink,
    LoginInputs,
    CancellationToken,
) -> Pin<Box<dyn Future<Output = Login> + Send>>;

/// One engine's login with a pasted value.
struct Flow {
    engine: &'static str,
    run: RunLogin,
    /// The file a finished login leaves in the profile.
    credentials: &'static str,
    /// What the CLI reads when `SECRET` is pasted.
    input: &'static str,
}

const FLOWS: [Flow; 1] = [Flow {
    engine: "codex",
    run: |env, profile, sink, mut inputs, cancel| {
        Box::pin(async move {
            let binary = Path::new("/nonexistent-bin");
            let method = LoginMethod::ApiKey;
            run_login_flow(&env, method, binary, &profile, &sink, &mut inputs, &cancel).await
        })
    },
    credentials: "auth.json",
    input: "sk-synthetic-key\n",
}];

/// A login whose value has been pasted.
struct Pasted {
    engine: &'static str,
    state: tempfile::TempDir,
    driver: Arc<FakeDriver>,
    cancel: CancellationToken,
    task: JoinHandle<Login>,
    /// Kept open: the flow takes a closed channel for a cancellation.
    _input: mpsc::Sender<String>,
}

impl Pasted {
    /// Runs the flow against a CLI that saves its whole input as the
    /// credentials file, writes its pid to `read` and plays the rest of
    /// the script.
    async fn start(flow: &Flow, rest: &str) -> Self {
        let LoginRig {
            state,
            profile,
            driver,
            env,
            mut prompts,
            sink,
            input_tx,
            inputs,
            cancel,
        } = login_rig("");
        driver.set_login_script(&format!(
            "#record {}\n#drain\n#pid {}\n{rest}",
            profile.join(flow.credentials).display(),
            state.path().join("read").display(),
        ));
        let task = tokio::spawn((flow.run)(env, profile, sink, inputs, cancel.clone()));
        let prompt = timeout(WAIT, prompts.recv()).await;
        prompt.expect("a prompt in time").expect("a prompt");
        input_tx.send(SECRET.to_owned()).await.unwrap();
        Self {
            engine: flow.engine,
            state,
            driver,
            cancel,
            task,
            _input: input_tx,
        }
    }

    /// Waits until the CLI has seen the end of its input, and returns its
    /// pid.
    async fn read(&self) -> String {
        let file = self.state.path().join("read");
        let read = async {
            loop {
                match fs::read_to_string(&file) {
                    Ok(pid) if pid.ends_with('\n') => return pid.trim_end().to_owned(),
                    _ => sleep(Duration::from_millis(5)).await,
                }
            }
        };
        let read = timeout(WAIT, read).await;
        read.unwrap_or_else(|_| panic!("{}: the input never ended", self.engine))
    }

    /// The flow's result, once its sandbox and its directory are gone.
    async fn end(self) -> Result<Option<String>, String> {
        let result = timeout(WAIT, self.task).await;
        let result = result
            .unwrap_or_else(|_| panic!("{}: the login does not end", self.engine))
            .unwrap();
        assert_eq!(self.driver.destroyed_ids(), ["sb1"], "{}", self.engine);
        assert_run_dir_cleaned(self.state.path());
        result.map_err(|err| {
            let shown = format!("{err} {err:?}");
            assert!(!shown.contains(SECRET), "{}: {shown}", self.engine);
            err.to_string()
        })
    }
}

fn runs(pid: &str) -> bool {
    Path::new("/proc").join(pid).exists()
}

#[tokio::test]
async fn login_flows_settle_per_engine() {
    for flow in &FLOWS {
        let engine = flow.engine;

        let accepted = Pasted::start(flow, "Logged in\n#exit 0\n").await;
        accepted.read().await;
        let saved = accepted.state.path().join("profile").join(flow.credentials);
        assert_eq!(fs::read_to_string(saved).unwrap(), flow.input, "{engine}");
        assert_eq!(accepted.end().await, Ok(None), "{engine}");

        let refusal = format!("#stderr Refused\n#stderr bad value {SECRET}\n#exit 1\n");
        let refused = Pasted::start(flow, &refusal).await;
        let detail = refused.end().await.unwrap_err();
        assert!(detail.ends_with("(exit 1): Refused"), "{engine}: {detail}");

        let cancelled = Pasted::start(flow, "#sleep 600000\n").await;
        let pid = cancelled.read().await;
        cancelled.cancel.cancel();
        let detail = cancelled.end().await.unwrap_err();
        assert!(detail.contains("cancelled"), "{engine}: {detail}");
        assert!(!runs(&pid), "{engine}: the process outlives its login");

        let silent = Pasted::start(flow, "#sleep 600000\n").await;
        let pid = silent.read().await;
        pause();
        advance(LOGIN_SILENCE_TIMEOUT / 2).await;
        assert!(!silent.task.is_finished(), "{engine}: ended early");
        advance(LOGIN_SILENCE_TIMEOUT / 2).await;
        resume();
        let detail = silent.end().await.unwrap_err();
        assert!(
            detail.contains("no engine output for 120s"),
            "{engine}: {detail}"
        );
        assert!(!runs(&pid), "{engine}: the process outlives its login");
    }
}
