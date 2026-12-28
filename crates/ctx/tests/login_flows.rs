//! The login flows that take a pasted value, against a CLI that reads its
//! input to the end before it does anything else.

#![expect(clippy::unwrap_used, clippy::panic, reason = "tests fail loudly")]

use std::fs;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use ctx::engine::antigravity;
use ctx::engine::codex::{self, LoginMethod};
use ctx::engine::{
    EngineError, LOGIN_SILENCE_TIMEOUT, LoginEnv, LoginInputs, LoginSink, Scaffold, ScratchState,
    SessionFile, run_scaffold,
};
use ctx::sandbox::Purpose;
use nix::sys::stat::Mode;
use nix::unistd::mkfifo;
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

type Login = Result<Option<String>, EngineError>;

type RunLogin = fn(
    LoginEnv,
    PathBuf,
    LoginSink,
    LoginInputs,
    CancellationToken,
) -> Pin<Box<dyn Future<Output = Login> + Send>>;

/// The files of one login.
struct Files {
    /// What a finished login leaves in the profile.
    credentials: PathBuf,
    /// All the CLI read.
    input: PathBuf,
}

/// One engine's login with a pasted value.
struct Flow {
    name: &'static str,
    run: RunLogin,
    /// Where in the profile the credentials are.
    credentials: &'static str,
    /// The script up to the point where the CLI has the pasted value.
    reads: fn(&Files) -> String,
    pasted: &'static str,
    /// The part of the pasted value that no error may show.
    secret: &'static str,
    /// The script of an accepted value, after `reads`.
    accepts: fn(&Files) -> String,
    /// What the CLI prints for a refused value, and what is shown of it.
    refuses: (&'static str, &'static str),
}

const TOKEN_FILE: &str = ".gemini/antigravity-cli/antigravity-oauth-token";

const TOKEN: &str = r#"{"token":{"access_token":"AT-1","token_type":"Bearer","refresh_token":"RT-1","expiry":"2099-01-01T00:00:00Z"},"auth_method":"consumer","id_token_email":"dev@example.com"}"#;

const CODEX: Flow = Flow {
    name: "codex",
    run: |env, profile, sink, mut inputs, cancel| {
        Box::pin(async move {
            let binary = Path::new("/nonexistent-bin");
            let method = LoginMethod::ApiKey;
            codex::run_login_flow(&env, method, binary, &profile, &sink, &mut inputs, &cancel).await
        })
    },
    credentials: "auth.json",
    // It reads its input to the end.
    reads: |files| format!("#record {}\n#drain\n", files.input.display()),
    pasted: "sk-synthetic-key",
    secret: "sk-synthetic-key",
    accepts: |files| format!("#write {} {{}}\n", files.credentials.display()),
    refuses: (
        "#stderr Refused\n#stderr bad value sk-synthetic-key\n#exit 1\n",
        "(exit 1): Refused",
    ),
};

const ANTIGRAVITY: Flow = Flow {
    name: "antigravity code",
    run: |env, profile, sink, mut inputs, cancel| {
        Box::pin(async move {
            let binary = Path::new("/nonexistent-bin");
            let accept = || true;
            antigravity::run_login_flow(&env, binary, &profile, &sink, &mut inputs, &cancel, accept)
                .await
        })
    },
    credentials: TOKEN_FILE,
    // It reads one line and repeats it, as a terminal would.
    reads: |files| {
        format!(
            "#stderr I1227 23:36:54.159043 1 browser.go:58] starting\n\
             Open this link in a browser to log in with Google:\n\n  \
             https://accounts.google.com/o/oauth2/auth?access_type=offline&state=s1\n\n\
             Then paste the authorization code, or the full URL of the page you land on, and \
             press Enter:\n#record {}\n#stdin\n",
            files.input.display()
        )
    },
    pasted: "4/0Asynthetic-code",
    secret: "0Asynthetic-code",
    accepts: |files| {
        format!(
            "#write {} {TOKEN}\nLogged in as dev@example.com.\n",
            files.credentials.display()
        )
    },
    refuses: (
        "\ncouldn't log in: token exchange failed: oauth2: cannot fetch token: 500 Internal \
         Server Error\nResponse: <html>\nbad 4/0Asynthetic-code\n</html>\n#exit 1\n",
        "(exit 1): couldn't log in: token exchange failed: oauth2: cannot fetch token: 500 \
         Internal Server Error",
    ),
};

const FLOWS: [Flow; 3] = [
    CODEX,
    ANTIGRAVITY,
    Flow {
        name: "antigravity address",
        pasted: "https://antigravity.google/oauth-callback?code=4%2F0Asynthetic-code&state=s1",
        refuses: (
            "\ncouldn't log in: token exchange failed: oauth2: \"invalid_grant\" \"Malformed \
             auth code.\"\n#exit 1\n",
            "(exit 1): couldn't log in: token exchange failed: oauth2: \"invalid_grant\" \
             \"Malformed auth code.\"",
        ),
        ..ANTIGRAVITY
    },
];

/// A login whose value has been pasted.
struct Pasted {
    name: &'static str,
    secret: &'static str,
    files: Files,
    state: tempfile::TempDir,
    driver: Arc<FakeDriver>,
    cancel: CancellationToken,
    task: JoinHandle<Login>,
    /// Kept open: the flow takes a closed channel for a cancellation.
    _input: mpsc::Sender<String>,
}

impl Pasted {
    /// Runs the flow against a CLI that takes the pasted value, writes its
    /// pid to `read` and plays the rest of the script.
    async fn start(flow: &Flow, rest: impl FnOnce(&Files) -> String) -> Self {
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
        let files = Files {
            credentials: profile.join(flow.credentials),
            input: state.path().join("input"),
        };
        fs::create_dir_all(files.credentials.parent().unwrap()).unwrap();
        driver.set_login_script(&format!(
            "{}#pid {}\n{}",
            (flow.reads)(&files),
            state.path().join("read").display(),
            rest(&files),
        ));
        let task = tokio::spawn((flow.run)(env, profile, sink, inputs, cancel.clone()));
        let prompt = timeout(WAIT, prompts.recv()).await;
        prompt.expect("a prompt in time").expect("a prompt");
        input_tx.send(flow.pasted.to_owned()).await.unwrap();
        Self {
            name: flow.name,
            secret: flow.secret,
            files,
            state,
            driver,
            cancel,
            task,
            _input: input_tx,
        }
    }

    /// Waits until the CLI has the pasted value, and returns its pid.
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
        let pid = timeout(WAIT, read).await;
        pid.unwrap_or_else(|_| panic!("{}: the value never arrived", self.name))
    }

    /// Moves the clock until the flow gives up on a CLI that went silent.
    /// The flow can still have output from before the silence to read, and
    /// waits the whole limit from there.
    async fn fall_silent(&self) {
        const STEP: Duration = Duration::from_secs(10);
        let mut silent = Duration::ZERO;
        pause();
        while !self.task.is_finished() && silent < LOGIN_SILENCE_TIMEOUT * 3 {
            advance(STEP).await;
            silent += STEP;
            let early = self.task.is_finished() && silent <= LOGIN_SILENCE_TIMEOUT / 2;
            assert!(!early, "{}: ended early", self.name);
        }
        resume();
    }

    /// The flow's result, once its sandbox and its directory are gone.
    async fn end(self) -> Result<Option<String>, String> {
        let result = timeout(WAIT, self.task).await;
        let result = result
            .unwrap_or_else(|_| panic!("{}: the login does not end", self.name))
            .unwrap();
        assert_eq!(self.driver.destroyed_ids(), ["sb1"], "{}", self.name);
        assert_run_dir_cleaned(self.state.path());
        result.map_err(|err| {
            let shown = format!("{err} {err:?}");
            assert!(!shown.contains(self.secret), "{}: {shown}", self.name);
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
        let name = flow.name;

        let accepted = Pasted::start(flow, flow.accepts).await;
        accepted.read().await;
        let input = fs::read_to_string(&accepted.files.input).unwrap();
        assert_eq!(input, format!("{}\n", flow.pasted), "{name}");
        assert_eq!(accepted.end().await, Ok(None), "{name}");

        let (output, shown) = flow.refuses;
        let refused = Pasted::start(flow, |_| output.to_owned()).await;
        let detail = refused.end().await.unwrap_err();
        assert!(detail.ends_with(shown), "{name}: {detail}");

        let cancelled = Pasted::start(flow, |_| "#sleep 600000\n".to_owned()).await;
        let pid = cancelled.read().await;
        cancelled.cancel.cancel();
        let detail = cancelled.end().await.unwrap_err();
        assert!(detail.contains("cancelled"), "{name}: {detail}");
        assert!(!runs(&pid), "{name}: the process outlives its login");

        let silent = Pasted::start(flow, |_| "#sleep 600000\n".to_owned()).await;
        let pid = silent.read().await;
        silent.fall_silent().await;
        let detail = silent.end().await.unwrap_err();
        assert!(
            detail.contains("no engine output for 120s"),
            "{name}: {detail}"
        );
        assert!(!runs(&pid), "{name}: the process outlives its login");
    }
}

/// A login whose task is aborted, while its sandbox is created and while
/// the CLI runs. The directory is a mount of the sandbox, so it stays as
/// long as the sandbox can still start.
#[tokio::test]
async fn an_aborted_login_removes_its_directory_after_its_sandbox() {
    for held in [true, false] {
        let LoginRig {
            state,
            profile,
            driver,
            env,
            mut prompts,
            sink,
            input_tx: _input,
            inputs,
            cancel,
        } = login_rig("#sleep 600000\n");
        let gate = held.then(|| driver.gate_creates());
        let tasks = env.tasks.clone();
        let login = tokio::spawn((CODEX.run)(env, profile, sink, inputs, cancel));
        let run_dirs = || fs::read_dir(state.path().join("login")).unwrap().count();
        if held {
            timeout(WAIT, driver.create_held()).await.unwrap();
        } else {
            timeout(WAIT, prompts.recv()).await.unwrap().unwrap();
        }
        login.abort();
        assert!(login.await.unwrap_err().is_cancelled());
        if let Some(gate) = gate {
            sleep(Duration::from_millis(50)).await;
            assert_eq!(run_dirs(), 1, "gone before the sandbox");
            assert_eq!(driver.destroyed_ids(), Vec::<String>::new());
            gate.close();
        }
        tasks.close();
        timeout(WAIT, tasks.wait()).await.unwrap();
        assert_eq!(driver.destroyed_ids(), ["sb1"]);
        assert_run_dir_cleaned(state.path());
    }
}

/// A command aborted while its scratch state is written. The directory goes
/// only after the last write, which would otherwise create files in it again.
#[tokio::test]
async fn an_aborted_command_removes_its_directory_after_the_last_write() {
    let rig = login_rig("");
    // Opening it for writing blocks until the test reads.
    let gate = rig.state.path().join("gate");
    mkfifo(&gate, Mode::S_IRWXU).unwrap();
    let file = |name: &str| SessionFile {
        name: name.to_owned(),
        content: String::new(),
    };
    let files = vec![file(gate.to_str().unwrap()), file("late/file")];
    let (env, profile) = (rig.env.clone(), rig.profile.clone());
    let command = tokio::spawn(async move {
        let scaffold = Scaffold {
            engine: "fake",
            purpose: Purpose::Query,
            profile_mount: "/ctx/profile/fake",
            profile_dir: &profile,
            binary_dir: Path::new("/nonexistent-bin"),
            domains: &[],
            state: Some(ScratchState { shadow: &[], files }),
            limit: None,
        };
        run_scaffold(&env, &scaffold, async |_, _| Ok(())).await
    });
    let run_dir = || {
        let mut dirs = fs::read_dir(rig.state.path().join("query")).ok()?;
        Some(dirs.next()?.unwrap().path())
    };
    let writing = async {
        while !run_dir().is_some_and(|dir| dir.join("engine").exists()) {
            sleep(Duration::from_millis(5)).await;
        }
    };
    timeout(WAIT, writing).await.unwrap();
    command.abort();
    assert!(command.await.unwrap_err().is_cancelled());
    sleep(Duration::from_millis(50)).await;
    let kept = run_dir().is_some();
    tokio::task::spawn_blocking(move || fs::read(gate).unwrap())
        .await
        .unwrap();
    assert!(kept, "gone while a file was being written");
    rig.env.tasks.close();
    timeout(WAIT, rig.env.tasks.wait()).await.unwrap();
    assert_eq!(run_dir(), None);
}
