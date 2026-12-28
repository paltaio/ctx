//! The stored login of the antigravity engine: the commands that run on it
//! outside a session, and what a session makes of one that is no longer
//! valid. The CLI alone reads the token, so ctx keeps the file whatever the
//! CLI says about it.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use ctx::config::Config;
use ctx::engine::antigravity::AntigravityEngine;
use ctx::engine::{
    AuthStatus, Engine, EngineError, ExecSpec, LoginCtx, LoginEnv, LoginInputs, LoginSink,
    ModelInfo, Profile, UsageInfo,
};
use ctx::image::cache::{ANTIGRAVITY_PIN, BinaryCache};
use ctx::profiles::{self, ProfileEnv, ProfileKind};
use ctx::sandbox::SandboxDriver;
use ctx::wire::{EngineDeathPolicy, Event, Policies, SessionState};
use ctx::{Ctx, CtxError, Session, SessionSpec};
use nix::sys::stat::Mode;
use nix::unistd::mkfifo;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixStream;
use tokio::sync::{Semaphore, mpsc};
use tokio::task::{JoinHandle, spawn_blocking};
use tokio::time::{Instant, advance, pause, resume, sleep, timeout};
use tokio_util::sync::CancellationToken;

#[path = "common/antigravity.rs"]
#[expect(dead_code, reason = "this binary plays few kinds of turns")]
mod common_antigravity;
#[path = "common/archive.rs"]
mod common_archive;
#[path = "common/driver.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_driver;
#[path = "common/http.rs"]
#[expect(dead_code, reason = "this binary uses one release origin")]
mod common_http;
#[path = "common/login.rs"]
#[expect(dead_code, reason = "this binary uses only the environment")]
mod common_login;

use common_antigravity::{
    done, ended_unmetered, error, failure, initialized, resume_handshake, resumed_done,
};
use common_archive::{sha256_hex, tar_gz};
use common_driver::{FakeDriver, Removal};
use common_http::{Fault, Origin, Until, antigravity_release_origin};
use common_login::login_env;

/// The bound on every wait for something that should happen.
const WAIT: Duration = Duration::from_secs(20);

/// The most time a command gets.
const LIMIT: Duration = Duration::from_secs(30);

/// The most time the removal of a sandbox gets.
const REMOVAL_WAIT: Duration = Duration::from_secs(15);

const HANGS: &str = "#stderr Fetching available models...\n#sleep 600000\n";

/// The start of a login, up to the pasted value.
const LINK: &str = "https://accounts.google.com/o/oauth2/auth?state=s1\n";

const TOKEN_FILE: &str = ".gemini/antigravity-cli/antigravity-oauth-token";

const MODELS: &str = "#stderr Fetching available models...\n\
    gemini-4-neon-high\tGemini 4 Neon (High)\n\
    gemini-3.6-flash-low\tGemini 3.6 Flash (Low)\n";

const SIGNED_OUT: &str = "#stderr Fetching available models...\n\
    #stderr Error: Please sign in to view available models. Launch the CLI without arguments to \
    sign in.\n#exit 1\n";

fn token(n: u32) -> String {
    json!({
        "token": {
            "access_token": format!("AT-{n}"),
            "token_type": "Bearer",
            "refresh_token": format!("RT-{n}"),
            "expiry": "2099-01-01T00:00:00Z",
        },
        "auth_method": "consumer",
        "id_token_email": "dev@example.com",
    })
    .to_string()
}

/// The report inside the output of `antigravity usage --json`.
fn report() -> Value {
    json!({"description": "summary", "groups": [{
        "name": "Gemini Models",
        "description": "Gemini group",
        "buckets": [
            {"id": "gemini-5h", "name": "Five Hour Limit", "window": "5h",
                "remaining_fraction": 0.75, "reset_time": "2099-01-01T00:00:00Z"},
            {"id": "gemini-weekly", "name": "Weekly Limit", "window": "weekly",
                "remaining_fraction": 0.5, "reset_time": "2099-01-01T00:00:00Z"},
        ],
    }]})
}

fn usage_script() -> String {
    usage_output(&report())
}

fn usage_output(report: &Value) -> String {
    let output = json!({
        "conversation_id": "",
        "status": "SUCCESS",
        "response": "Gemini Models\tFive Hour Limit\t75%",
        "command": {"name": "usage", "data": report},
    });
    format!("{output}\n")
}

/// Puts the pinned binary into the cache, so that nothing is fetched.
fn seed_binary(state: &Path) {
    let dir = state.join("image/bin/antigravity").join(ANTIGRAVITY_PIN);
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("antigravity"), "binary").unwrap();
    let record = json!({"version": ANTIGRAVITY_PIN, "size": 6, "checksum": "seeded",
        "companions": []});
    fs::write(dir.join("meta.json"), record.to_string()).unwrap();
}

/// An engine with a profile that is logged in, on a driver that plays
/// scripts.
struct Rig {
    state: tempfile::TempDir,
    driver: Arc<FakeDriver>,
    engine: AntigravityEngine,
    profile: Profile,
}

type Models = JoinHandle<Result<Vec<ModelInfo>, EngineError>>;

type Usage = JoinHandle<Result<UsageInfo, EngineError>>;

type Login = JoinHandle<Result<Option<String>, EngineError>>;

impl Rig {
    fn new() -> Self {
        let state = tempfile::tempdir().unwrap();
        seed_binary(state.path());
        let cache = BinaryCache::new(state.path());
        Self::with_cache(state, cache)
    }

    fn with_cache(state: tempfile::TempDir, cache: BinaryCache) -> Self {
        let driver = Arc::new(FakeDriver::new());
        let env = LoginEnv {
            version: ANTIGRAVITY_PIN.to_owned(),
            binaries: Arc::new(cache),
            ..login_env(Arc::clone(&driver) as Arc<dyn SandboxDriver>, state.path())
        };
        let engine = AntigravityEngine::new().with_login(env);
        let shadow = engine.shadow_entries();
        let profile = profiles::ensure(state.path(), "antigravity", "work", shadow).unwrap();
        let rig = Self {
            state,
            driver,
            engine,
            profile,
        };
        rig.save_token(0);
        rig
    }

    fn token_file(&self) -> PathBuf {
        self.profile.dir.join(TOKEN_FILE)
    }

    /// Replaces the token file, as another process of the CLI does.
    fn save_token(&self, n: u32) {
        let staged = self.token_file().with_extension("staged");
        fs::write(&staged, token(n)).unwrap();
        fs::rename(staged, self.token_file()).unwrap();
    }

    fn play(&self, script: &str) {
        let pid = self.state.path().join("pid");
        let _ = fs::remove_file(&pid);
        self.driver
            .set_login_script(&format!("#pid {}\n{script}", pid.display()));
    }

    /// The pid of the command, once it runs.
    async fn started(&self) -> String {
        let file = self.state.path().join("pid");
        until("the command never ran", || {
            fs::read_to_string(&file).is_ok_and(|pid| pid.ends_with('\n'))
        })
        .await;
        fs::read_to_string(file).unwrap().trim_end().to_owned()
    }

    fn models(&self) -> Models {
        let (engine, profile) = (self.engine.clone(), self.profile.clone());
        tokio::spawn(async move { engine.models(&profile).await })
    }

    fn usage(&self) -> Usage {
        let (engine, profile) = (self.engine.clone(), self.profile.clone());
        tokio::spawn(async move { engine.usage(&profile).await })
    }

    /// Logs the profile in again, on a CLI that saves the token.
    async fn log_in(&self, n: u32) {
        let file = self.token_file();
        self.play(&format!(
            "{LINK}#stdin\n#write {} {}\n",
            file.display(),
            token(n)
        ));
        let (login, input) = start_login(&self.engine, &self.profile).await;
        self.started().await;
        input.send("4/0Asynthetic-code".to_owned()).await.unwrap();
        end(login).await.unwrap();
        assert_eq!(fs::read_to_string(file).unwrap(), token(n) + "\n");
    }

    fn logout(&self) -> JoinHandle<Result<(), EngineError>> {
        let (engine, profile) = (self.engine.clone(), self.profile.clone());
        tokio::spawn(async move { engine.logout(&profile).await })
    }

    fn created(&self) -> usize {
        self.driver.created.lock().unwrap().len()
    }

    /// The directories of the commands that run.
    fn run_dirs(&self) -> Vec<PathBuf> {
        let Ok(dirs) = fs::read_dir(self.state.path().join("query")) else {
            return Vec::new();
        };
        dirs.map(|dir| dir.unwrap().path()).collect()
    }

    /// Every sandbox so far is gone, and so are the directories.
    fn assert_clean(&self) {
        let sandboxes: Vec<String> = (1..=self.created()).map(|n| format!("sb{n}")).collect();
        assert_eq!(self.driver.destroyed_ids(), sandboxes);
        assert_eq!(self.run_dirs(), Vec::<PathBuf>::new());
    }
}

/// Starts a login in a task of its own. It takes a closed input for a
/// cancellation.
async fn start_login(engine: &dyn Engine, profile: &Profile) -> (Login, mpsc::Sender<String>) {
    let (prompts, mut shown) = mpsc::channel(4);
    let (input, inputs) = mpsc::channel(4);
    let login = engine.login(LoginCtx {
        profile,
        method: "oauth",
        cancel: CancellationToken::new(),
        events: LoginSink::new(prompts),
        input: LoginInputs::new(inputs),
    });
    let flow = login.await.unwrap();
    tokio::spawn(async move { while shown.recv().await.is_some() {} });
    (tokio::spawn(flow.task), input)
}

async fn until(what: &str, mut done: impl FnMut() -> bool) {
    let wait = async {
        while !done() {
            sleep(Duration::from_millis(5)).await;
        }
    };
    timeout(WAIT, wait).await.expect(what);
}

async fn end<T>(task: JoinHandle<T>) -> T {
    timeout(WAIT, task).await.expect("no end").unwrap()
}

/// Lets a command that hangs run into its limit, and nothing before it.
async fn pass_the_limit<T>(task: &JoinHandle<T>) {
    pause();
    advance(LIMIT / 2).await;
    assert!(!task.is_finished(), "ended early");
    advance(LIMIT / 2).await;
    resume();
}

/// The process is gone, or killed and about to be reaped.
async fn assert_ended(pid: &str) {
    let process = Path::new("/proc").join(pid);
    until("the process outlives its command", || !process.exists()).await;
}

fn text(result: Result<impl std::fmt::Debug, EngineError>) -> String {
    result.unwrap_err().to_string()
}

#[tokio::test]
async fn antigravity_queries_are_bounded() {
    let timed_out = |err: &str| err.contains("did not answer within 30s");

    // A command that hangs ends at the limit, and the failure is served
    // again without another sandbox. After a minute the command runs again,
    // and so is its answer.
    let rig = Rig::new();
    rig.play(HANGS);
    let hung = rig.models();
    let pid = rig.started().await;
    pass_the_limit(&hung).await;
    let err = text(end(hung).await);
    assert!(timed_out(&err), "{err}");
    rig.assert_clean();
    assert_ended(&pid).await;
    assert_eq!(text(rig.engine.models(&rig.profile).await), err);
    assert_eq!(rig.created(), 1);
    pause();
    advance(Duration::from_secs(61)).await;
    resume();
    rig.play(MODELS);
    let models = rig.engine.models(&rig.profile).await.unwrap();
    assert_eq!(rig.engine.models(&rig.profile).await.unwrap(), models);
    assert_eq!(rig.created(), 2);
    rig.assert_clean();

    let rig = Rig::new();
    rig.play("#sleep 600000\n");
    let hung = rig.usage();
    rig.started().await;
    pass_the_limit(&hung).await;
    let err = text(end(hung).await);
    assert!(timed_out(&err), "{err}");
    rig.assert_clean();

    // The caller goes away while the command hangs.
    let rig = Rig::new();
    rig.play(HANGS);
    let gone = rig.models();
    let pid = rig.started().await;
    gone.abort();
    assert!(gone.await.unwrap_err().is_cancelled());
    assert_eq!(rig.run_dirs().len(), 1);
    pause();
    advance(LIMIT).await;
    resume();
    until("the sandbox stays", || {
        !rig.driver.destroyed_ids().is_empty() && rig.run_dirs().is_empty()
    })
    .await;
    rig.assert_clean();
    assert_ended(&pid).await;

    // The next caller gets what the one that went away asked for.
    let rig = Rig::new();
    rig.play(&format!("#sleep 200\n{MODELS}"));
    let gone = rig.models();
    rig.started().await;
    gone.abort();
    assert_eq!(rig.engine.models(&rig.profile).await.unwrap(), models);
    assert_eq!(rig.created(), 1);
    rig.assert_clean();

    // Two callers share one command, and two commands take turns.
    let rig = Rig::new();
    rig.play(&format!("#sleep 100\n{MODELS}"));
    let (a, b) = (rig.models(), rig.models());
    assert_eq!(end(a).await.unwrap(), models);
    assert_eq!(end(b).await.unwrap(), models);
    assert_eq!(rig.created(), 1);
    let rig = Rig::new();
    rig.play(HANGS);
    let first = rig.models();
    rig.started().await;
    rig.play(&usage_script());
    let second = rig.usage();
    sleep(Duration::from_millis(50)).await;
    assert_eq!(rig.created(), 1);
    pass_the_limit(&first).await;
    assert!(timed_out(&text(end(first).await)));
    assert_eq!(end(second).await.unwrap().detail, report());
    assert_eq!(rig.created(), 2);
    rig.assert_clean();

    // The sandbox itself takes too long, and is removed once it is there.
    let rig = Rig::new();
    let gate = rig.driver.gate_creates();
    let hung = rig.models();
    timeout(WAIT, rig.driver.create_held()).await.unwrap();
    pass_the_limit(&hung).await;
    let err = text(end(hung).await);
    assert!(timed_out(&err), "{err}");
    assert_eq!(rig.created(), 0);
    // The sandbox still mounts the directory.
    sleep(Duration::from_millis(50)).await;
    assert_eq!(rig.run_dirs().len(), 1);
    gate.close();
    until("the directory of the late sandbox stays", || {
        let gone = rig.run_dirs().is_empty();
        assert!(!gone || rig.driver.destroyed_ids() == ["sb1"]);
        gone
    })
    .await;
    rig.assert_clean();
    // The command never ran, so there is no failure of it to serve again.
    rig.play(MODELS);
    assert_eq!(rig.engine.models(&rig.profile).await.unwrap(), models);

    // A removal that is refused once is tried again.
    let rig = Rig::new();
    rig.driver.set_removal(Removal::FailsOnce);
    rig.play(MODELS);
    assert_eq!(rig.engine.models(&rig.profile).await.unwrap(), models);
    assert_eq!(rig.driver.removals.load(Ordering::SeqCst), 2);
    rig.assert_clean();

    for removal in [Removal::Fails, Removal::Hangs] {
        a_stuck_removal_ends_at_its_limit(removal).await;
    }
}

/// A removal that never works, or never ends, holds up neither the caller
/// nor a logout behind it for longer than its own limit. The command is
/// killed before, and the directory stays with the sandbox that mounts it.
async fn a_stuck_removal_ends_at_its_limit(removal: Removal) {
    let rig = Rig::new();
    rig.driver.set_removal(removal);
    rig.play(HANGS);
    let hung = rig.models();
    let pid = rig.started().await;
    let logout = rig.logout();
    until("the token stays", || !rig.token_file().exists()).await;
    pass_the_limit(&hung).await;
    let removals = || rig.driver.removals.load(Ordering::SeqCst);
    until("no removal", || removals() > 0).await;
    assert_eq!(rig.driver.kills.load(Ordering::SeqCst), 1, "{removal:?}");
    assert_ended(&pid).await;
    if removal == Removal::Hangs {
        assert!(!hung.is_finished() && !logout.is_finished());
        pause();
        advance(REMOVAL_WAIT).await;
        resume();
    }
    let from = Instant::now();
    let err = text(end(hung).await);
    assert!(err.ends_with("did not answer within 30s"), "{err}");
    end(logout).await.unwrap();
    assert!(from.elapsed() < REMOVAL_WAIT / 2, "{removal:?}");
    assert!(rig.driver.destroyed_ids().is_empty());
    assert_eq!(rig.run_dirs().len(), 1, "{removal:?}");
}

/// A rig whose binary is not there yet: the download is silent until the
/// gate closes.
async fn stalled_rig() -> (Rig, Arc<AtomicUsize>, Arc<Semaphore>, Origin) {
    let archive = tar_gz(&[("antigravity", b"binary")]);
    let digest = sha256_hex(&archive);
    let (base, downloads) =
        antigravity_release_origin(ANTIGRAVITY_PIN, "4620199824064512", archive).await;
    let gate = Arc::new(Semaphore::new(0));
    let stall = Fault::Silent(Until::Closed(Arc::clone(&gate)));
    base.inject("cli_linux_x64.tar.gz", [stall]);
    let state = tempfile::tempdir().unwrap();
    let cache = BinaryCache::new(state.path())
        .with_base_url("antigravity", &base)
        .with_checksum("antigravity", &digest);
    let rig = Rig::with_cache(state, cache);
    rig.play(MODELS);
    (rig, downloads, gate, base)
}

/// A download that stalls takes no longer than a command may, holds up no
/// logout, and serves a later query once it is through.
#[tokio::test]
async fn a_stalled_download_ends_the_query_and_not_the_logout() {
    let (rig, downloads, gate, _origin) = stalled_rig().await;
    let from = Instant::now();
    let stalled = rig.models();
    until("no download", || downloads.load(Ordering::Relaxed) == 1).await;
    let logout = timeout(WAIT, rig.engine.logout(&rig.profile)).await;
    logout.expect("the logout waits for the download").unwrap();
    assert!(!stalled.is_finished());

    // Nothing but timers is left, so the paused clock runs to the next one.
    pause();
    let err = text(stalled.await.unwrap());
    assert!(err.contains("was not fetched within 30s"), "{err}");
    assert!(from.elapsed() <= LIMIT + Duration::from_secs(1));
    // Later queries wait for the same download, as long.
    rig.save_token(1);
    for _ in 0..2 {
        let from = Instant::now();
        let err = text(rig.engine.models(&rig.profile).await);
        assert!(err.contains("was not fetched within 30s"), "{err}");
        assert!(from.elapsed() >= LIMIT, "a failed download is served again");
        assert!(from.elapsed() <= LIMIT + Duration::from_secs(1));
    }
    resume();
    assert_eq!(rig.created(), 0);

    gate.close();
    until("the download never ends", || {
        rig.state
            .path()
            .join("image/bin/antigravity")
            .join(ANTIGRAVITY_PIN)
            .join("antigravity")
            .exists()
    })
    .await;
    // The login is the one the last failure had.
    rig.engine.models(&rig.profile).await.unwrap();
    assert_eq!(downloads.load(Ordering::Relaxed), 1);
    rig.assert_clean();
}

/// A download that ends just in time leaves none for the command.
#[tokio::test]
async fn a_slow_download_does_not_start_a_command_that_cannot_finish() {
    let (rig, downloads, gate, _origin) = stalled_rig().await;
    let slow = rig.models();
    until("no download", || downloads.load(Ordering::Relaxed) == 1).await;
    pause();
    advance(Duration::from_secs(27)).await;
    resume();
    gate.close();
    let err = text(end(slow).await);
    assert!(err.contains("left no time"), "{err}");
    assert_eq!(rig.created(), 0);
    rig.engine.models(&rig.profile).await.unwrap();
    assert_eq!(rig.created(), 1);
}

/// The login or the whole profile goes while a query waits for its binary.
#[tokio::test]
async fn a_query_that_waited_looks_at_its_profile_again() {
    let key = BTreeMap::from([("GEMINI_API_KEY".to_owned(), "synthetic-key".to_owned())]);
    for (deleted, is_env) in [(false, false), (true, false), (true, true)] {
        let (rig, downloads, gate, _origin) = stalled_rig().await;
        let waiting = if is_env {
            let (engine, profile, key) = (rig.engine.clone(), rig.profile.clone(), key.clone());
            tokio::spawn(async move { engine.env_models(&profile, &key).await })
        } else {
            rig.models()
        };
        until("no download", || downloads.load(Ordering::Relaxed) == 1).await;
        let expected = if deleted {
            profiles::delete(rig.state.path(), "antigravity", "work").unwrap();
            "does not exist"
        } else {
            rig.engine.logout(&rig.profile).await.unwrap();
            "no usable login"
        };
        gate.close();
        let err = text(end(waiting).await);
        assert!(err.contains(expected), "{err}");
        assert_eq!(rig.created(), 0);
        assert_eq!(rig.profile.dir.exists(), !deleted);
    }
}

/// A logout waits for a command that hangs, and a new login completes in
/// the meantime.
#[tokio::test]
async fn a_waiting_logout_keeps_a_login_made_after_it() {
    let rig = Rig::new();
    rig.play(HANGS);
    let hung = rig.models();
    rig.started().await;
    let logout = rig.logout();
    until("the token stays", || !rig.token_file().exists()).await;
    rig.log_in(1).await;
    assert!(!logout.is_finished(), "nothing to wait for");
    pass_the_limit(&hung).await;
    assert!(end(hung).await.is_err());
    end(logout).await.unwrap();
    assert_eq!(
        fs::read_to_string(rig.token_file()).unwrap(),
        token(1) + "\n"
    );
    let status = rig.engine.auth_status(&rig.profile).await.unwrap();
    assert_eq!(status, AuthStatus::Authenticated);

    // A logout after the login removes it.
    rig.engine.logout(&rig.profile).await.unwrap();
    assert!(!rig.token_file().exists());
}

/// The profile moves to another account while a report on the first one is
/// under way.
#[tokio::test]
async fn a_report_is_not_served_to_the_next_login() {
    let rig = Rig::new();
    let gate = rig.state.path().join("gate");
    mkfifo(&gate, Mode::S_IRWXU).unwrap();
    rig.play(&format!("#replay {}\n", gate.display()));
    let slow = rig.usage();
    rig.started().await;
    rig.log_in(1).await;
    spawn_blocking(move || fs::write(gate, usage_script()).unwrap())
        .await
        .unwrap();
    assert_eq!(end(slow).await.unwrap().detail, report());

    let mut other = report();
    other["groups"][0]["buckets"][0]["remaining_fraction"] = json!(0.25);
    rig.play(&usage_output(&other));
    let usage = rig.engine.usage(&rig.profile).await.unwrap();
    assert_eq!(usage.detail, other);
    assert_eq!(rig.created(), 3);
}

/// The answers, and what each command gets: a scratch state behind the
/// links of the profile, the provider hosts alone, and a key only when the
/// profile has one.
#[tokio::test]
async fn a_listing_and_a_report_come_from_the_cli() {
    let rig = Rig::new();
    let held = |script: &str| format!("#sleep 300\n{script}");
    let key = BTreeMap::from([
        ("GEMINI_API_KEY".to_owned(), "synthetic-key".to_owned()),
        ("OTHER".to_owned(), "unrelated".to_owned()),
    ]);
    for (command, args) in [
        ("models", vec!["models"]),
        ("env models", vec!["models"]),
        ("usage", vec!["usage", "--json"]),
    ] {
        rig.driver.created.lock().unwrap().clear();
        rig.driver.execs.lock().unwrap().clear();
        let is_env = command == "env models";
        let asked = async {
            if command == "usage" {
                rig.play(&held(&usage_script()));
                let usage = rig.engine.usage(&rig.profile).await.unwrap();
                assert_eq!(usage.detail, report());
                assert!(usage.fetched_at > 0);
                return;
            }
            rig.play(&held(MODELS));
            let models = if is_env {
                rig.engine.env_models(&rig.profile, &key).await
            } else {
                rig.engine.models(&rig.profile).await
            };
            let models: Vec<_> = models
                .unwrap()
                .into_iter()
                .map(|m| (m.id, m.display_name.unwrap()))
                .collect();
            let listed = [
                ("gemini-4-neon-high", "Gemini 4 Neon (High)"),
                ("gemini-3.6-flash-low", "Gemini 3.6 Flash (Low)"),
            ]
            .map(|(id, name)| (id.to_owned(), name.to_owned()));
            assert_eq!(models, listed);
        };
        let seen = async {
            rig.started().await;
            let dirs = rig.run_dirs();
            assert_eq!(dirs.len(), 1);
            let engine = dirs[0].join("engine");
            for entry in rig.engine.shadow_entries() {
                assert!(engine.join(entry.name).exists(), "{}", entry.name);
            }
            let settings = engine.join(".gemini/antigravity-cli/settings.json");
            let settings: Value =
                serde_json::from_str(&fs::read_to_string(settings).unwrap()).unwrap();
            let provider = is_env.then(|| json!("gemini"));
            assert_eq!(settings.get("modelProvider"), provider.as_ref());
            let refused = dial(&dirs[0].join("proxy.sock"), "play.googleapis.com").await;
            assert!(refused.starts_with("HTTP/1.1 403"), "{refused}");
            engine
        };
        let ((), engine) = tokio::join!(asked, seen);

        let mounts = rig.driver.created.lock().unwrap()[0].mounts.clone();
        for (container, host) in [
            ("/ctx/profile/antigravity", &rig.profile.dir),
            ("/ctx/engine/antigravity", &engine),
        ] {
            let mount = mounts.iter().find(|m| m.container == container).unwrap();
            assert_eq!(&mount.host, host, "{command}");
        }
        let execs = rig.driver.execs.lock().unwrap();
        let ExecSpec::Sandbox { argv, env, .. } = &execs[0].1 else {
            panic!("{command} runs on the host");
        };
        assert_eq!(argv[0], "/ctx/engine-bin/antigravity/antigravity");
        assert_eq!(argv[1..], args, "{command}");
        let env: BTreeMap<_, _> = env.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        assert_eq!(env["HOME"], "/ctx/profile/antigravity");
        assert_eq!(env["AGY_CLI_DISABLE_AUTO_UPDATE"], "true");
        let expected = is_env.then_some("synthetic-key");
        assert_eq!(env.get("GEMINI_API_KEY").copied(), expected, "{command}");
        assert!(!env.contains_key("OTHER"));
    }
}

/// Asks the egress proxy for a host and returns the head of its answer.
async fn dial(socket: &Path, host: &str) -> String {
    let mut conn = UnixStream::connect(socket).await.unwrap();
    let request = format!("CONNECT {host}:443 HTTP/1.1\r\nHost: {host}:443\r\n\r\n");
    conn.write_all(request.as_bytes()).await.unwrap();
    let mut answer = vec![0; 256];
    let n = timeout(WAIT, conn.read(&mut answer))
        .await
        .unwrap()
        .unwrap();
    String::from_utf8_lossy(&answer[..n]).into_owned()
}

#[tokio::test]
async fn no_sandbox_starts_without_a_login_or_a_key() {
    let rig = Rig::new();
    fs::remove_file(rig.token_file()).unwrap();
    for err in [
        text(rig.engine.models(&rig.profile).await),
        text(rig.engine.usage(&rig.profile).await),
    ] {
        assert!(err.contains("no usable login"), "{err}");
    }
    let empty = BTreeMap::from([("GEMINI_API_KEY".to_owned(), String::new())]);
    let err = text(rig.engine.env_models(&rig.profile, &empty).await);
    assert!(err.contains("GEMINI_API_KEY"), "{err}");
    let bare = AntigravityEngine::new();
    for err in [
        text(bare.models(&rig.profile).await),
        text(bare.usage(&rig.profile).await),
    ] {
        assert!(err.contains("does not support"), "{err}");
    }
    assert_eq!(rig.created(), 0);
}

/// A command that runs during a logout can save a renewed token.
#[tokio::test]
async fn a_logout_outlasts_a_running_command() {
    let rig = Rig::new();
    let renews = format!("#write {} {}", rig.token_file().display(), token(1));
    rig.play(&format!("#sleep 200\n{renews}\n{MODELS}"));
    let running = rig.models();
    rig.started().await;
    rig.engine.logout(&rig.profile).await.unwrap();
    end(running).await.unwrap();
    assert!(!rig.token_file().exists());
    let status = rig.engine.auth_status(&rig.profile).await.unwrap();
    assert_eq!(status, AuthStatus::Unauthenticated);
    rig.assert_clean();
}

/// The caller of a logout goes away while it waits for a command that then
/// saves a renewed token.
#[tokio::test]
async fn a_logout_whose_caller_is_gone_still_removes_a_renewed_token() {
    let rig = Rig::new();
    let renewed = rig.state.path().join("renewed");
    rig.play(&format!(
        "#sleep 300\n#write {} {}\n#pid {}\n{MODELS}",
        rig.token_file().display(),
        token(1),
        renewed.display()
    ));
    let running = rig.models();
    rig.started().await;
    let logout = rig.logout();
    until("the token stays", || !rig.token_file().exists()).await;
    assert!(!renewed.exists(), "the command was too fast");
    logout.abort();
    assert!(logout.await.unwrap_err().is_cancelled());
    end(running).await.unwrap();
    assert!(renewed.exists());
    until("the renewed token stays", || !rig.token_file().exists()).await;
    rig.assert_clean();
}

/// A core that shuts down removes the sandbox of a running query before it
/// returns, and does not wait forever for one that never starts.
#[tokio::test]
async fn a_shutdown_waits_for_the_sandbox_of_a_query() {
    let state = tempfile::tempdir().unwrap();
    let (ctx, driver) = core(state.path()).await;
    log_in(&ctx, state.path());
    let ask = || {
        let ctx = ctx.clone();
        tokio::spawn(async move { ctx.engine_models("antigravity", "default").await })
    };
    let query_dirs = || {
        let dirs = fs::read_dir(state.path().join("query"));
        dirs.map_or(0, Iterator::count)
    };
    driver.set_login_script("#sleep 600000\n");
    let hung = ask();
    until("the command never ran", || {
        !driver.execs.lock().unwrap().is_empty()
    })
    .await;
    assert_eq!(query_dirs(), 1);
    // As when the connection that asked is cut at shutdown.
    hung.abort();
    ctx.shutdown().await;
    assert_eq!(driver.destroyed_ids(), ["sb1"]);
    assert_eq!(query_dirs(), 0);

    // Nothing starts afterwards.
    let err = end(ask()).await.unwrap_err().to_string();
    assert!(err.contains("shutting down"), "{err}");
    assert_eq!(driver.created.lock().unwrap().len(), 1);

    let state = tempfile::tempdir().unwrap();
    let (ctx, driver) = core(state.path()).await;
    log_in(&ctx, state.path());
    let _gate = driver.gate_creates();
    let query = {
        let ctx = ctx.clone();
        tokio::spawn(async move { ctx.engine_models("antigravity", "default").await })
    };
    timeout(WAIT, driver.create_held()).await.unwrap();
    pause();
    let from = Instant::now();
    ctx.shutdown().await;
    assert_eq!(from.elapsed().as_secs(), 2);
    resume();
    assert!(end(query).await.is_err());
}

/// A login counts as running from its start, whoever drives it, and before
/// it has a sandbox.
#[tokio::test]
async fn a_shutdown_waits_for_the_sandbox_of_a_login() {
    let state = tempfile::tempdir().unwrap();
    let (ctx, driver) = core(state.path()).await;
    let profile = log_in(&ctx, state.path());
    let engine = ctx.manager().engine("antigravity").unwrap();
    driver.set_login_script("#sleep 600000\n");
    let (login, _input) = start_login(&*engine, &profile).await;
    until("the login never ran", || {
        !driver.execs.lock().unwrap().is_empty()
    })
    .await;
    ctx.shutdown().await;
    assert_eq!(driver.destroyed_ids(), ["sb1"]);
    assert_eq!(fs::read_dir(state.path().join("login")).unwrap().count(), 0);
    let err = text(end(login).await);
    assert!(err.contains("shutting down"), "{err}");

    let state = tempfile::tempdir().unwrap();
    let (ctx, driver) = core(state.path()).await;
    let profile = log_in(&ctx, state.path());
    let engine = ctx.manager().engine("antigravity").unwrap();
    let gate = driver.gate_creates();
    let (login, _input) = start_login(&*engine, &profile).await;
    timeout(WAIT, driver.create_held()).await.unwrap();
    pause();
    let from = Instant::now();
    ctx.shutdown().await;
    assert_eq!(from.elapsed().as_secs(), 2);
    resume();
    let err = text(end(login).await);
    assert!(err.contains("shutting down"), "{err}");
    gate.close();
    until("the late sandbox stays", || {
        driver.destroyed_ids() == ["sb1"]
    })
    .await;
}

/// A full core with the engine as it is configured by default.
async fn core(state: &Path) -> (Ctx, Arc<FakeDriver>) {
    seed_binary(state);
    let driver = Arc::new(FakeDriver::new());
    let config = Config {
        state_dir: state.to_owned(),
        ..Config::default()
    };
    let ctx = Ctx::builder()
        .config(config)
        .driver(Arc::clone(&driver) as Arc<dyn SandboxDriver>)
        .build();
    (ctx.await.unwrap(), driver)
}

fn log_in(ctx: &Ctx, state: &Path) -> Profile {
    let shadow = ctx
        .manager()
        .engine("antigravity")
        .unwrap()
        .shadow_entries();
    let profile = profiles::ensure(state, "antigravity", "default", shadow).unwrap();
    fs::write(profile.dir.join(TOKEN_FILE), token(0)).unwrap();
    profile
}

fn spec(prompt: &str, resume_attempts: Option<u32>) -> SessionSpec {
    SessionSpec {
        engine: "antigravity".to_owned(),
        model: Some("gemini-3.6-flash".to_owned()),
        prompt: prompt.to_owned(),
        profiles: BTreeMap::from([("antigravity".to_owned(), "default".to_owned())]),
        policies: resume_attempts.map(|resume_attempts| Policies {
            engine_death: Some(EngineDeathPolicy { resume_attempts }),
            ..Policies::default()
        }),
        ..SessionSpec::default()
    }
}

/// The log of a session, once it has come to rest `rests` times.
async fn rested(session: &Session, rests: usize) -> Vec<Event> {
    let mut events = session.events();
    let mut seen = Vec::new();
    let read = async {
        let mut rested = 0;
        while rested < rests {
            let event = events.next().await.expect("the log ended");
            if let Event::SessionState(s) = &event
                && matches!(s.state, SessionState::Completed | SessionState::Failed)
            {
                rested += 1;
            }
            seen.push(event);
        }
    };
    let done = timeout(WAIT, read).await;
    assert!(done.is_ok(), "{seen:#?}");
    seen
}

fn errors(events: &[Event]) -> Vec<&str> {
    let errors = events.iter().filter_map(|event| match event {
        Event::Log(log) if log.level == "error" => Some(log.message.as_str()),
        _ => None,
    });
    errors.collect()
}

const EXPIRED: &str =
    "antigravity login expired or was refused: log in again, or replace the API key";

/// A login that ends during a session, and one that two processes renew at
/// once.
#[tokio::test]
async fn antigravity_auth_faults() {
    // The token runs out during a turn, or is refused when the next turn
    // starts. The turn fails and says so, the file stays as it is, and a
    // send after a new login goes on in the same conversation.
    let mut expires = resume_handshake();
    expires.push(failure(1, "Authentication expired. Please log back in."));
    expires.push(ended_unmetered());
    let refused = vec![
        initialized(),
        "#await session/resume 3".to_owned(),
        error(3, -32000, "Authentication required"),
        "#await session/load 4".to_owned(),
        error(4, -32000, "Authentication required"),
    ];
    for (mut turn, cause) in [
        (expires, "Authentication expired. Please log back in."),
        (refused, "Authentication required"),
    ] {
        turn.push("#drain".to_owned());
        let state = tempfile::tempdir().unwrap();
        let (ctx, driver) = core(state.path()).await;
        let profile = log_in(&ctx, state.path());
        let file = profile.dir.join(TOKEN_FILE);
        let written = fs::metadata(&file).unwrap().modified().unwrap();
        driver.queue_engine_scripts([done("one"), turn.join("\n") + "\n", resumed_done("three")]);

        let session = ctx.create_session(spec("one", Some(0))).await.unwrap();
        rested(&session, 1).await;
        session.send("two").await.unwrap();
        let events = rested(&session, 2).await;
        let errors = errors(&events);
        assert_eq!(errors.len(), 2, "{errors:?}");
        assert!(errors[0].contains(cause), "{errors:?}");
        assert_eq!(errors[1], EXPIRED);
        assert!(events.iter().any(|e| matches!(e, Event::EngineDied(_))));

        assert_eq!(fs::read_to_string(&file).unwrap(), token(0));
        assert_eq!(fs::metadata(&file).unwrap().modified().unwrap(), written);

        fs::write(&file, token(1)).unwrap();
        session.send("three").await.unwrap();
        let events = rested(&session, 3).await;
        let answered = |event: &Event| matches!(event, Event::AgentText(t) if t.text == "three");
        assert!(events.iter().any(answered), "{events:#?}");
    }

    // Two turns start with one token that has to be renewed. The provider
    // takes it once: one process saves the new token, the other is refused,
    // and its next attempt runs on the new one.
    let state = tempfile::tempdir().unwrap();
    let (ctx, driver) = core(state.path()).await;
    let profile = log_in(&ctx, state.path());
    let file = profile.dir.join(TOKEN_FILE);
    let wins = format!("#write {} {}\n{}", file.display(), token(1), done("won"));
    let loses = [
        initialized(),
        "#await session/new 2".to_owned(),
        error(2, -32000, "Authentication required"),
        "#drain\n".to_owned(),
    ];
    driver.queue_engine_scripts([wins, loses.join("\n"), done("again")]);
    let (a, b) = tokio::join!(
        ctx.create_session(spec("one", None)),
        ctx.create_session(spec("two", None)),
    );
    let (a, b) = (a.unwrap(), b.unwrap());
    let (a, b) = tokio::join!(rested(&a, 1), rested(&b, 1));
    let mut refusals = [errors(&a), errors(&b)];
    refusals.sort_by_key(Vec::len);
    assert_eq!(refusals[0], [""; 0]);
    assert_eq!(refusals[1].len(), 2, "{refusals:?}");
    assert_eq!(refusals[1][1], EXPIRED);
    for events in [&a, &b] {
        let state = events.iter().rev().find_map(|event| match event {
            Event::SessionState(s) => Some(s.state),
            _ => None,
        });
        assert_eq!(state, Some(SessionState::Completed), "{events:#?}");
    }
    assert_eq!(fs::read_to_string(&file).unwrap(), token(1) + "\n");

    // The same for a command outside a session: the refusal is not served
    // again once another process has saved a new token.
    let rig = Rig::new();
    rig.play(&format!("#sleep 200\n{SIGNED_OUT}"));
    let refused = rig.models();
    rig.started().await;
    rig.save_token(1);
    let err = text(end(refused).await);
    assert!(err.contains("log the profile in again"), "{err}");
    assert_eq!(fs::read_to_string(rig.token_file()).unwrap(), token(1));
    rig.play(MODELS);
    assert_eq!(rig.engine.models(&rig.profile).await.unwrap().len(), 2);
    assert_eq!(rig.created(), 2);

    // A refusal without a new token is served again.
    let rig = Rig::new();
    rig.play(SIGNED_OUT);
    let err = text(rig.engine.models(&rig.profile).await);
    assert_eq!(text(rig.engine.models(&rig.profile).await), err);
    assert_eq!(rig.created(), 1);
    assert_eq!(fs::read_to_string(rig.token_file()).unwrap(), token(0));
}

#[tokio::test]
async fn an_env_profile_lists_models_and_has_no_usage_report() {
    let state = tempfile::tempdir().unwrap();
    let (ctx, driver) = core(state.path()).await;
    log_in(&ctx, state.path());
    let env = ProfileEnv {
        kind: ProfileKind::Env,
        env: BTreeMap::from([("GEMINI_API_KEY".to_owned(), "synthetic-key".to_owned())]),
    };
    profiles::save_env(state.path(), "antigravity", "default", &env).unwrap();
    driver.queue_engine_scripts([MODELS.to_owned()]);
    let models = ctx.engine_models("antigravity", "default").await.unwrap();
    assert_eq!(models.len(), 2);
    let err = ctx.engine_usage("antigravity", "default").await;
    let Err(CtxError::Engine(EngineError::Unsupported { op })) = err else {
        panic!("{err:?}");
    };
    assert_eq!(op, "usage on an env profile");
    assert_eq!(driver.created.lock().unwrap().len(), 1);
}
