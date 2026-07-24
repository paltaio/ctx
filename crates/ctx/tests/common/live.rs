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
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use ctx::egress::EgressPolicy;
use ctx::egress::proxy::EgressProxy;
use ctx::engine::claude::ClaudeEngine;
use ctx::engine::codex::CodexEngine;
use ctx::engine::{Engine, ExecSpec, TurnOutcome, TurnSpec};
use ctx::image::cache::{CLAUDE_PIN, CODEX_PIN};
use ctx::image::{BuildRequest, ImageBuilder};
use ctx::profiles;
use ctx::sandbox::{DeploymentScope, DockerDriver, SandboxDriver, SandboxId, SandboxSpec};
use ctx::session::{ProcessError, ProcessRunner, RunningProcess};
use ctx::store::{FsStore, SessionMeta, Store};
use ctx::wire::{Event, EventFrame, SessionCreate, SessionState};
use futures_util::FutureExt;
use serde_json::Value;
use tokio::sync::watch;

use crate::common_credentials::{HostLogin, seed_credentials};
use crate::common_exec::run;
use crate::common_image::{TEST_TAG, repo_root, seed_engine_cache};
use crate::common_sandbox::test_sid;
use crate::common_shim::build_shim;

/// The resume-turn prompt proving context recall on the same engine
/// session.
pub(crate) const RECALL_PROMPT: &str = "What is the name of the file you created in /workspace \
    earlier in this session? Reply with just the file name.";

/// Runs one adapter-built turn to completion and feeds its stream
/// through a fresh parser.
pub(crate) async fn run_turn(
    driver: &DockerDriver,
    id: &SandboxId,
    engine: &dyn Engine,
    spec: &TurnSpec,
) -> (Vec<Event>, TurnOutcome) {
    let exec = engine.turn_command(spec);
    let (code, stdout, stderr) =
        tokio::time::timeout(Duration::from_mins(5), run(driver, id, &exec))
            .await
            .expect("the turn should finish within five minutes");
    assert_eq!(code, 0, "the engine should exit 0; stderr: {stderr}");
    let mut parser = engine.parser();
    let mut events = Vec::new();
    for line in stdout.lines() {
        events.extend(parser.feed_line(line));
    }
    (events, parser.finish())
}

/// The per-engine knobs the live scaffold turns on: the engine's id,
/// the cheap model live turns pin, the adapter's provider domains, the
/// binary pin, and where the host login's credentials come from.
pub(crate) struct LiveEngine {
    pub(crate) id: &'static str,
    /// The model every live turn pins.
    pub(crate) model: &'static str,
    /// The provider domains seeding the session's egress allowlist.
    pub(crate) domains: Vec<String>,
    /// The engine binary version live sessions record and run.
    pub(crate) pin: &'static str,
    /// The host login the profile's credentials are copied from.
    pub(crate) login: HostLogin,
}

impl LiveEngine {
    /// The claude live descriptor.
    pub(crate) fn claude() -> Self {
        Self {
            id: "claude",
            model: "haiku",
            domains: ClaudeEngine::new().provider_domains(),
            pin: CLAUDE_PIN,
            login: HostLogin {
                dir_var: "CLAUDE_CONFIG_DIR",
                default_dir: ".claude",
                file: ".credentials.json",
            },
        }
    }

    /// The codex live descriptor.
    pub(crate) fn codex() -> Self {
        Self {
            id: "codex",
            model: "gpt-5.4-mini",
            domains: CodexEngine::new().provider_domains(),
            pin: CODEX_PIN,
            login: HostLogin {
                dir_var: "CODEX_HOME",
                default_dir: ".codex",
                file: "auth.json",
            },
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

/// Seeds one engine's default profile, credentials, and pinned binary
/// into an existing state dir, returning the profile directory; a
/// cross-engine session seeds every engine it names this way.
pub(crate) async fn seed_engine(state: &Path, engine: &LiveEngine) -> PathBuf {
    let profile = profiles::ensure(state, engine.id, "default").unwrap();
    seed_credentials(&engine.login, &profile.dir);
    seed_engine_cache(state, engine.id, engine.pin).await;
    profile.dir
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
        .create_session(&sid, &session_meta(engine, prompt, &profile_map))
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
    if let Err(panic) = result {
        std::panic::resume_unwind(panic);
    }
    destroyed.expect("the sandbox should be destroyed");
}
