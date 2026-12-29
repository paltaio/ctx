//! Shared scaffold for live engine-in-sandbox tests: builds the sandbox
//! image, wires a session's profile, credentials, store, egress proxy,
//! and sandbox, waits for the shim's net bridge, and destroys the
//! sandbox even when the test body panics. Everything engine-specific
//! rides a [`LiveEngine`] descriptor.
//!
//! Including binaries must also declare the sibling `common_*` modules
//! this scaffold builds on.

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::os::unix::fs::PermissionsExt;
use std::panic::AssertUnwindSafe;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock};
use std::time::Duration;

use async_trait::async_trait;
use ctx::egress::proxy::EgressProxy;
use ctx::egress::{EgressPolicy, EnvAdmission, admission_from_url};
use ctx::engine::antigravity::AntigravityEngine;
use ctx::engine::claude::ClaudeEngine;
use ctx::engine::codex::CodexEngine;
use ctx::engine::grok::GrokEngine;
use ctx::engine::opencode::OpencodeEngine;
use ctx::engine::{Engine, ExecSpec, ShadowEntry, TurnOutcome, TurnSpec};
use ctx::image::cache::{ANTIGRAVITY_PIN, CLAUDE_PIN, CODEX_PIN, GROK_PIN, OPENCODE_PIN};
use ctx::image::{BuildRequest, ImageBuilder};
use ctx::profiles;
use ctx::profiles::{ProfileEnv, ProfileKind};
use ctx::sandbox::{DeploymentScope, DockerDriver, SandboxDriver, SandboxId, SandboxSpec};
use ctx::session::{ProcessError, ProcessRunner, RunningProcess};
use ctx::store::{FsStore, SessionMeta, Store};
use ctx::wire::{Event, EventFrame, SessionCreate, SessionState};
use futures_util::FutureExt;
use serde_json::Value;
use tokio::sync::watch;

use crate::common_credentials::{
    FileLogin, HostLogin, LoginLease, seed_credential_file, seed_credentials,
    write_back_credential_file,
};
use crate::common_exec::run;
use crate::common_image::{TEST_TAG, repo_root, seed_engine_cache};
use crate::common_sandbox::test_sid;
use crate::common_shim::build_shim;

/// The resume-turn prompt proving context recall on the same engine
/// session.
pub(crate) const RECALL_PROMPT: &str = "What is the name of the file you created in /workspace \
    earlier in this session? Reply with just the file name.";

/// Runs one adapter-built turn to completion and feeds its stream
/// through the parser the engine builds for the spec.
pub(crate) async fn run_turn(
    driver: &DockerDriver,
    id: &SandboxId,
    engine: &dyn Engine,
    spec: &TurnSpec,
) -> (Vec<Event>, TurnOutcome) {
    run_turn_env(driver, id, engine, spec, &[]).await
}

/// Runs one adapter-built turn with extra env pairs on the exec, the
/// seam the session manager uses to layer a profile's env map onto
/// every turn, and feeds its stream through the parser the engine
/// builds for the spec.
pub(crate) async fn run_turn_env(
    driver: &DockerDriver,
    id: &SandboxId,
    engine: &dyn Engine,
    spec: &TurnSpec,
    extra_env: &[(String, String)],
) -> (Vec<Event>, TurnOutcome) {
    let mut exec = engine.turn_command(spec);
    if let ExecSpec::Sandbox { env, .. } = &mut exec {
        env.extend(extra_env.iter().cloned());
    }
    let (code, stdout, stderr) =
        tokio::time::timeout(Duration::from_mins(5), run(driver, id, &exec))
            .await
            .expect("the turn should finish within five minutes");
    assert_eq!(code, 0, "the engine should exit 0; stderr: {stderr}");
    let mut parser = engine.turn_parser(spec);
    let mut events = Vec::new();
    for line in stdout.lines() {
        events.extend(parser.feed_line(line));
    }
    (events, parser.finish())
}

/// How a live profile gets its auth: an oauth-kind profile seeded by
/// copying a host login's credential file, an env-kind profile whose
/// stored env map carries the named keys from the test process env, an
/// env-kind profile carrying an env map the descriptor built, an
/// oauth-kind profile seeded from a dedicated ctx-owned credential file
/// named by a process env var and written back after the run, or the one
/// fixed profile of a leased login.
pub(crate) enum LiveLogin {
    Host(HostLogin),
    Env(&'static [&'static str]),
    EnvMap(BTreeMap<String, String>),
    File(FileLogin),
    Lease(LoginLease),
}

/// The claude model live turns pin unless `CTX_LIVE_CLAUDE_MODEL`
/// replaces it.
pub(crate) const CLAUDE_MODEL: &str = "claude-sonnet-5-5";

/// The codex model live turns pin, always at low reasoning effort.
pub(crate) const CODEX_MODEL: &str = "gpt-6-luna";

/// The model claude live turns pin: `CTX_LIVE_CLAUDE_MODEL` when set,
/// otherwise [`CLAUDE_MODEL`].
pub(crate) fn claude_model() -> &'static str {
    static MODEL: LazyLock<String> = LazyLock::new(|| {
        std::env::var("CTX_LIVE_CLAUDE_MODEL")
            .ok()
            .filter(|model| !model.is_empty())
            .unwrap_or_else(|| CLAUDE_MODEL.to_owned())
    });
    MODEL.as_str()
}

/// Whether claude live runs authenticate through an Anthropic-compatible
/// proxy: true when `CTX_LIVE_CLAUDE_AUTH_TOKEN` and
/// `CTX_LIVE_CLAUDE_BASE_URL` are both set.
pub(crate) fn claude_proxied() -> bool {
    claude_proxy_env().is_some()
}

/// The claude proxy's bearer token and base URL from the test process
/// env, the URL without a trailing slash.
fn claude_proxy_env() -> Option<(String, String)> {
    let token = std::env::var("CTX_LIVE_CLAUDE_AUTH_TOKEN").ok()?;
    let base_url = std::env::var("CTX_LIVE_CLAUDE_BASE_URL").ok()?;
    Some((token, base_url.trim_end_matches('/').to_owned()))
}

/// The proxy opencode live turns go through: `OPENROUTER_BASE_URL` of the
/// test process, when it is set.
pub(crate) fn openrouter_base_url() -> Option<String> {
    let url = std::env::var("OPENROUTER_BASE_URL").ok()?;
    (!url.is_empty()).then_some(url)
}

/// The egress allow entry admitting a base URL's host: the bare host on
/// the default TLS port, `host:port` otherwise.
fn allow_entry(base_url: &str) -> String {
    let admission = admission_from_url(base_url).expect("a base URL should be http or https");
    match admission {
        EnvAdmission::Connect { host, port } if port != 443 => format!("{host}:{port}"),
        EnvAdmission::Connect { host, .. } | EnvAdmission::Forward { host } => host,
    }
}

/// The per-engine knobs the live scaffold turns on: the engine's id,
/// the cheap model live turns pin, the adapter's provider domains, the
/// binary pin, and where the profile's auth comes from.
pub(crate) struct LiveEngine {
    pub(crate) id: &'static str,
    /// The model every live turn pins.
    pub(crate) model: &'static str,
    /// The hosts seeding the session's egress allowlist: the adapter's
    /// provider domains, plus the proxy host on a proxied claude run.
    pub(crate) domains: Vec<String>,
    /// The adapter's shadow entries.
    pub(crate) shadow: &'static [ShadowEntry],
    /// The engine binary version live sessions record and run.
    pub(crate) pin: &'static str,
    /// Where the profile's auth comes from.
    pub(crate) login: LiveLogin,
}

impl LiveEngine {
    /// The claude live descriptor, pinned to [`claude_model`]. With the
    /// proxy env set (see [`claude_proxied`]) the profile is env-kind,
    /// carrying the token as `ANTHROPIC_AUTH_TOKEN` and the base URL as
    /// `ANTHROPIC_BASE_URL`, and the proxy host joins the egress
    /// allowlist; otherwise the host login seeds it.
    pub(crate) fn claude() -> Self {
        let host = Self {
            model: claude_model(),
            ..Self::claude_host()
        };
        let Some((token, base_url)) = claude_proxy_env() else {
            return host;
        };
        let mut domains = host.domains;
        domains.push(allow_entry(&base_url));
        Self {
            domains,
            login: LiveLogin::EnvMap(BTreeMap::from([
                ("ANTHROPIC_AUTH_TOKEN".to_owned(), token),
                ("ANTHROPIC_BASE_URL".to_owned(), base_url),
            ])),
            ..host
        }
    }

    /// The claude live descriptor on the host login and [`CLAUDE_MODEL`]
    /// whatever the proxy env says, for tests of the oauth credential
    /// file itself and tests that bring their own auth.
    pub(crate) fn claude_host() -> Self {
        Self {
            id: "claude",
            model: CLAUDE_MODEL,
            domains: ClaudeEngine::new().provider_domains(),
            shadow: ClaudeEngine::new().shadow_entries(),
            pin: CLAUDE_PIN,
            login: LiveLogin::Host(HostLogin {
                dir_var: "CLAUDE_CONFIG_DIR",
                default_dir: ".claude",
                file: ".credentials.json",
            }),
        }
    }

    /// The codex live descriptor.
    pub(crate) fn codex() -> Self {
        Self {
            id: "codex",
            model: CODEX_MODEL,
            domains: CodexEngine::new().provider_domains(),
            shadow: CodexEngine::new().shadow_entries(),
            pin: CODEX_PIN,
            login: LiveLogin::Host(HostLogin {
                dir_var: "CODEX_HOME",
                default_dir: ".codex",
                file: "auth.json",
            }),
        }
    }

    /// The grok live descriptor: an oauth profile seeded from the
    /// dedicated credential file `GROK_LIVE_AUTH_FILE` names, never
    /// from a user's own `~/.grok` login - a grok refresh rotates both
    /// tokens, so a copied user credential would fork a live token
    /// family. The scaffold copies a rotated file back over the source
    /// after each session.
    pub(crate) fn grok() -> Self {
        Self {
            id: "grok",
            model: "grok-4.5",
            domains: GrokEngine::new().provider_domains(),
            shadow: GrokEngine::new().shadow_entries(),
            pin: GROK_PIN,
            login: LiveLogin::File(FileLogin {
                path_var: "GROK_LIVE_AUTH_FILE",
                file: "auth.json",
            }),
        }
    }

    /// The env-kind grok live descriptor: the API key alone
    /// authenticates, and no credential file enters the profile.
    pub(crate) fn grok_env() -> Self {
        Self {
            login: LiveLogin::Env(&["XAI_API_KEY"]),
            ..Self::grok()
        }
    }

    /// The antigravity live descriptor, which holds the lease of its login:
    /// the sign-in in the directory `ANTIGRAVITY_LIVE_HOME` names, used in
    /// the profile directory `ANTIGRAVITY_LIVE_PROFILE` names. No live run
    /// copies the login anywhere else, since the CLI renews it in place. The
    /// descriptor has to outlive every sandbox on the profile.
    pub(crate) fn antigravity() -> Self {
        let [home, profile] = ["ANTIGRAVITY_LIVE_HOME", "ANTIGRAVITY_LIVE_PROFILE"].map(|var| {
            let dir = std::env::var_os(var);
            assert!(dir.is_some(), "{var} must name a directory of the login");
            PathBuf::from(dir.unwrap())
        });
        Self {
            id: "antigravity",
            model: "gemini-helium-low",
            domains: AntigravityEngine::new().provider_domains(),
            shadow: AntigravityEngine::new().shadow_entries(),
            pin: ANTIGRAVITY_PIN,
            login: LiveLogin::Lease(LoginLease::take(
                &home,
                &profile,
                ".gemini/antigravity-cli/antigravity-oauth-token",
            )),
        }
    }

    /// The opencode live descriptor: env-kind auth only, no credential
    /// file exists on any opencode path. With `OPENROUTER_BASE_URL` set the
    /// profile carries it, and its host joins the egress allowlist.
    pub(crate) fn opencode() -> Self {
        let mut domains = OpencodeEngine::new().provider_domains();
        let mut keys: &[&str] = &["OPENROUTER_API_KEY"];
        if let Some(url) = openrouter_base_url() {
            domains.push(allow_entry(&url));
            keys = &["OPENROUTER_API_KEY", "OPENROUTER_BASE_URL"];
        }
        Self {
            id: "opencode",
            model: "openrouter/openai/gpt-4.1-nano",
            domains,
            shadow: OpencodeEngine::new().shadow_entries(),
            pin: OPENCODE_PIN,
            login: LiveLogin::Env(keys),
        }
    }

    /// How long the token of a leased login is still good.
    pub(crate) fn token_left(&self) -> Option<Duration> {
        match &self.login {
            LiveLogin::Lease(lease) => Some(lease.time_left()),
            _ => None,
        }
    }

    /// The pins a live session records.
    pub(crate) fn pins(&self) -> BTreeMap<String, String> {
        BTreeMap::from([(self.id.to_owned(), self.pin.to_owned())])
    }
}

/// One live session wired end to end: state dir, profile, egress
/// proxy, and a running sandbox.
pub(crate) struct LiveSession {
    pub(crate) state: tempfile::TempDir,
    pub(crate) profile_dir: PathBuf,
    pub(crate) sid: String,
    pub(crate) driver: DockerDriver,
    pub(crate) sandbox: SandboxId,
    proxy: Arc<EgressProxy>,
}

fn session_meta(
    engine: &LiveEngine,
    prompt: &str,
    profiles: &BTreeMap<String, String>,
) -> SessionMeta {
    SessionMeta {
        owner: None,
        lineage: None,
        ending: None,
        config: SessionCreate {
            engine: engine.id.into(),
            model: Some(engine.model.into()),
            effort: None,
            prompt: prompt.into(),
            profiles: profiles.clone(),
            env: BTreeMap::new(),
            workspace: None,
            caps: None,
            policies: None,
            agents: None,
            deltas: None,
            result_schema: None,
            egress_extra: None,
            egress: None,
            system_prompt_extra: None,
            context: None,
            kit: None,
        },
        state: SessionState::Created,
        applied_seq: 0,
        stop_cause: None,
        agents: BTreeMap::new(),
        pins: engine.pins(),
        kit: None,
    }
}

/// A runner that delegates to the sandbox runner once the sandbox
/// exists; the root turn spawned at session creation waits here until
/// the container is up.
pub(crate) struct LateRunner {
    pub(crate) rx: watch::Receiver<Option<Arc<dyn ProcessRunner>>>,
}

#[async_trait]
impl ProcessRunner for LateRunner {
    async fn spawn(
        &self,
        sid: &str,
        spec: &ExecSpec,
    ) -> Result<Box<dyn RunningProcess>, ProcessError> {
        let mut rx = self.rx.clone();
        let runner = rx
            .wait_for(Option::is_some)
            .await
            .map_err(|e| ProcessError::Io(io::Error::other(e)))?
            .clone()
            .expect("waited for a runner");
        runner.spawn(sid, spec).await
    }
}

fn decode(frames: &[EventFrame]) -> Vec<Event> {
    frames
        .iter()
        .map(|f| Event::decode(&f.r#type, &f.data).unwrap())
        .collect()
}

/// Polls the persisted log until the predicate holds; panics past the
/// deadline.
pub(crate) async fn wait_until(
    store: &FsStore,
    sid: &str,
    deadline: Duration,
    pred: impl Fn(&[Event]) -> bool,
) -> Vec<Event> {
    let end = tokio::time::Instant::now() + deadline;
    loop {
        let events = decode(&store.events_after(sid, 0).unwrap());
        if pred(&events) {
            return events;
        }
        assert!(
            tokio::time::Instant::now() < end,
            "timed out waiting on the event log; got: {events:#?}"
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

/// The first session.result event's text and structured payload.
pub(crate) fn session_result(events: &[Event]) -> Option<(String, Option<Value>)> {
    events.iter().find_map(|e| match e {
        Event::SessionResult(r) => Some((r.text.clone(), r.structured.clone())),
        _ => None,
    })
}

/// Polls until the shim's net bridge accepts connections.
pub(crate) fn bridge_wait_exec() -> ExecSpec {
    ExecSpec::Sandbox {
        argv: vec![
            "bash".to_owned(),
            "-c".to_owned(),
            "for i in $(seq 1 100); do \
               (exec 3<>/dev/tcp/127.0.0.1/18080) 2>/dev/null && exit 0; \
               sleep 0.1; \
             done; exit 1"
                .to_owned(),
        ],
        env: vec![],
        cwd: None,
        stdin: None,
        interactive: false,
        tty: false,
    }
}

/// Builds the shim and the dedicated test image tag.
pub(crate) async fn build_test_image() {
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
}

/// Creates a state dir holding the engine's seeded default profile and
/// its pinned binary in the engine-bin cache, returning the dir and the
/// profile directory.
pub(crate) async fn seed_state(engine: &LiveEngine) -> (tempfile::TempDir, PathBuf) {
    let state = tempfile::tempdir().unwrap();
    let profile_dir = seed_engine(state.path(), engine).await;
    (state, profile_dir)
}

/// Seeds one engine's default profile, its auth, and its pinned binary
/// into an existing state dir, returning the profile directory; a
/// cross-engine session seeds every engine it names this way.
pub(crate) async fn seed_engine(state: &Path, engine: &LiveEngine) -> PathBuf {
    if let LiveLogin::Lease(lease) = &engine.login {
        link_profile(state, engine.id, &lease.profile);
    }
    let profile = profiles::ensure(state, engine.id, "default", engine.shadow).unwrap();
    match &engine.login {
        LiveLogin::Host(login) => seed_credentials(login, &profile.dir),
        LiveLogin::Env(keys) => seed_profile_env(state, engine.id, process_env(engine.id, keys)),
        LiveLogin::EnvMap(env) => seed_profile_env(state, engine.id, env.clone()),
        LiveLogin::File(login) => seed_credential_file(login, &profile.dir),
        LiveLogin::Lease(_) => {}
    }
    seed_engine_cache(state, engine.id, engine.pin).await;
    profile.dir
}

/// Makes a directory outside the state dir the engine's default profile.
fn link_profile(state: &Path, engine: &str, dir: &Path) {
    let profile = profiles::profile(state, engine, "default").unwrap().dir;
    fs::create_dir_all(profile.parent().unwrap()).unwrap();
    std::os::unix::fs::symlink(dir, profile).unwrap();
}

/// The named keys read from the test process env, panicking with
/// instructions when one is unset.
fn process_env(engine: &str, keys: &[&str]) -> BTreeMap<String, String> {
    keys.iter()
        .map(|key| {
            let value = std::env::var(key);
            assert!(
                value.is_ok(),
                "{key} must be exported in the test process env for a live {engine} run"
            );
            ((*key).to_owned(), value.unwrap())
        })
        .collect()
}

/// Marks the engine's default profile env-kind and stores the env map,
/// the state `profile.create` kind `env` plus `profile.set_env`
/// produce. The values land only in the profile's host-side env file;
/// they are never printed.
fn seed_profile_env(state: &Path, engine: &str, env: BTreeMap<String, String>) {
    profiles::save_env(
        state,
        engine,
        "default",
        &ProfileEnv {
            kind: ProfileKind::Env,
            env,
        },
    )
    .unwrap();
}

/// The stored env map of the engine's seeded default profile as exec
/// env pairs, the layer the session manager merges into every turn
/// exec on the engine.
pub(crate) fn profile_env(state: &Path, engine: &LiveEngine) -> Vec<(String, String)> {
    profiles::load_env(state, engine.id, "default")
        .unwrap()
        .env
        .into_iter()
        .collect()
}

/// Restricts the run dir to its owner and binds the session's egress
/// proxy socket inside it.
pub(crate) async fn serve_proxy(
    engine: &LiveEngine,
    proxy: &Arc<EgressProxy>,
    sid: &str,
    run_dir: &Path,
) {
    // The production scheme: world-connectable sockets confined by an
    // owner-only run dir.
    fs::set_permissions(run_dir, fs::Permissions::from_mode(0o700)).unwrap();
    proxy
        .serve_session(sid, run_dir, EgressPolicy::new(engine.domains.clone()))
        .await
        .unwrap();
}

/// Creates and starts a test-labeled sandbox wired with the session's
/// profile mounts.
pub(crate) async fn create_sandbox(
    engine: &LiveEngine,
    driver: &DockerDriver,
    state: &Path,
    sid: &str,
    profile_map: &BTreeMap<String, String>,
) -> SandboxId {
    let mut spec = SandboxSpec::new(TEST_TAG, sid, "test-state");
    spec.state_dir_digest = DeploymentScope::resolve(state).digest;
    spec.extra_labels
        .push(("ctx.test".to_owned(), "1".to_owned()));
    spec.mounts =
        profiles::session_mounts(state, sid, None, profile_map, &engine.pins(), None, None)
            .unwrap();
    driver
        .create(&spec)
        .await
        .expect("the sandbox should create and start")
}

async fn create(engine: &LiveEngine, prompt: &str) -> LiveSession {
    build_test_image().await;
    let (state, profile_dir) = seed_state(engine).await;

    let profile_map = BTreeMap::from([(engine.id.to_owned(), "default".to_owned())]);
    let sid = test_sid();
    let store = FsStore::open(state.path()).unwrap();
    store
        .create_session(
            &sid,
            &session_meta(engine, prompt, &profile_map),
            &BTreeMap::from([(engine.id.to_owned(), engine.shadow)]),
        )
        .unwrap();
    let run_dir = store.run_dir(&sid).unwrap();

    let proxy = Arc::new(EgressProxy::new());
    serve_proxy(engine, &proxy, &sid, &run_dir).await;

    let driver = DockerDriver::connect().expect("the daemon endpoint should parse");
    let sandbox = create_sandbox(engine, &driver, state.path(), &sid, &profile_map).await;

    LiveSession {
        state,
        profile_dir,
        sid,
        driver,
        sandbox,
        proxy,
    }
}

/// Wires one live session on the engine, runs the body against it once
/// the shim bridge is up, and destroys the sandbox even when the body
/// panics.
pub(crate) async fn with_live_session(
    engine: &LiveEngine,
    prompt: &str,
    body: impl AsyncFnOnce(&LiveSession),
) {
    let live = create(engine, prompt).await;
    let result = AssertUnwindSafe(async {
        let (code, _, _) = run(&live.driver, &live.sandbox, &bridge_wait_exec()).await;
        assert_eq!(code, 0, "the shim bridge should come up");
        body(&live).await;
    })
    .catch_unwind()
    .await;
    let destroyed = live.driver.destroy(&live.sandbox).await;
    live.proxy.shutdown();
    preserve_rotated_credentials(engine, live.state, &live.profile_dir);
    if let Err(panic) = result {
        std::panic::resume_unwind(panic);
    }
    destroyed.expect("the sandbox should be destroyed");
}

/// Copies a rotated file-login credential back over its env-named
/// source after the session, pass or fail: a live turn can refresh the
/// profile's credential file with rotated tokens, superseding the
/// source's refresh token, so the freshest copy must not die with the
/// session's temp state dir. When the copy-back fails, the state dir
/// is kept so the rotated file survives for manual recovery.
pub(crate) fn preserve_rotated_credentials(
    engine: &LiveEngine,
    state: tempfile::TempDir,
    profile_dir: &Path,
) {
    let LiveLogin::File(login) = &engine.login else {
        return;
    };
    if let Err(e) = write_back_credential_file(login, profile_dir) {
        let _ = state.keep();
        eprintln!(
            "credential write-back onto {} failed: {e}; the rotated file is kept at {}",
            login.path_var,
            profile_dir.join(login.file).display()
        );
    }
}
