//! Shared scaffold for fake-engine tests: a scriptable [`Engine`] that
//! records the turns it is asked to run, a recording process runner, a
//! rig wiring manager, harness, and store over a temp dir, script
//! builders for the `ctx-fake-engine` CLI, and event-log polling.

use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use ctx::engine::fake::{FakeParser, SCRIPT_ENV};
use ctx::engine::{
    AuthStatus, Engine, EngineError, EngineId, ExecSpec, HealthReport, LoginCtx, LoginFlow,
    ModelInfo, Profile, Sandbox, SteerFiles, TurnParser, TurnSpec, UsageInfo,
};
use ctx::harness::{HarnessConfig, HarnessServer};
use ctx::server::EventHub;
use ctx::session::{
    LocalProcessRunner, ManagerConfig, ProcessError, ProcessRunner, RunningProcess, SessionManager,
    SpawnSpec,
};
use ctx::store::{FsStore, Store};
use ctx::wire::{Event, EventFrame, SessionCreate, SessionState};

/// An engine whose turns play queued scripts through the fake engine CLI,
/// recording every [`TurnSpec`] it is asked to run.
pub(crate) struct ScriptEngine {
    id: String,
    domains: Vec<String>,
    /// The context window reported for every model; `None` arms no
    /// context-budget ladder.
    window: Option<u64>,
    /// Whether the engine claims a steer-file channel for mid-turn
    /// escalation delivery.
    steer: bool,
    scripts: Mutex<VecDeque<String>>,
    specs: Mutex<Vec<TurnSpec>>,
}

impl ScriptEngine {
    pub(crate) fn new(scripts: &[String]) -> Arc<Self> {
        Self::configured("fake", &[], scripts)
    }

    /// An engine with its own id and provider domains.
    pub(crate) fn configured(id: &str, domains: &[&str], scripts: &[String]) -> Arc<Self> {
        Arc::new(Self {
            id: id.to_owned(),
            domains: domains.iter().map(|d| (*d).to_owned()).collect(),
            window: None,
            steer: false,
            scripts: Mutex::new(scripts.iter().cloned().collect()),
            specs: Mutex::new(Vec::new()),
        })
    }

    /// An engine reporting a fixed context window, optionally claiming a
    /// steer-file channel.
    pub(crate) fn windowed(window: u64, steer: bool, scripts: &[String]) -> Arc<Self> {
        Arc::new(Self {
            id: "fake".to_owned(),
            domains: Vec::new(),
            window: Some(window),
            steer,
            scripts: Mutex::new(scripts.iter().cloned().collect()),
            specs: Mutex::new(Vec::new()),
        })
    }

    pub(crate) fn specs(&self) -> Vec<TurnSpec> {
        self.specs.lock().unwrap().clone()
    }
}

#[async_trait]
impl Engine for ScriptEngine {
    fn id(&self) -> EngineId {
        EngineId::new(&self.id)
    }

    fn provider_domains(&self) -> Vec<String> {
        self.domains.clone()
    }

    fn turn_command(&self, t: &TurnSpec) -> ExecSpec {
        self.specs.lock().unwrap().push(t.clone());
        let script = self
            .scripts
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or_else(|| lines(&[EXIT_OK]));
        let mut argv = vec!["ctx-fake-engine".to_owned()];
        if let Some(session) = &t.engine_session {
            argv.push("--resume".to_owned());
            argv.push(session.clone());
        }
        ExecSpec::Sandbox {
            argv,
            env: vec![(SCRIPT_ENV.to_owned(), script)],
            cwd: None,
            stdin: None,
            interactive: false,
            tty: false,
        }
    }

    fn parser(&self) -> Box<dyn TurnParser> {
        Box::new(FakeParser::default())
    }

    fn context_window(&self, _model: &str) -> Option<u64> {
        self.window
    }

    fn steer_files(&self, agent: &str) -> Option<SteerFiles> {
        if !self.steer {
            return None;
        }
        Some(SteerFiles {
            settings_name: format!("ladder-{agent}.settings.json"),
            settings: "{}".to_owned(),
            state_name: format!("ladder-{agent}.state.json"),
            ack_name: format!("ladder-{agent}.ack.json"),
            settings_container: format!("/ctx/sock/ladder-{agent}.settings.json"),
        })
    }

    async fn login(&self, _l: LoginCtx<'_>) -> Result<LoginFlow, EngineError> {
        Err(EngineError::Unsupported {
            op: "login".to_owned(),
        })
    }

    async fn auth_status(&self, _p: &Profile) -> Result<AuthStatus, EngineError> {
        Ok(AuthStatus::Authenticated)
    }

    async fn models(&self) -> Result<Vec<ModelInfo>, EngineError> {
        Ok(Vec::new())
    }

    async fn usage(&self, _p: &Profile) -> Result<UsageInfo, EngineError> {
        Ok(UsageInfo::default())
    }

    async fn health(&self, _s: &dyn Sandbox) -> Result<HealthReport, EngineError> {
        Ok(HealthReport {
            ok: true,
            detail: None,
        })
    }
}

/// Runs turns locally while recording every [`ExecSpec`], so tests can
/// assert what reached the exec env.
pub(crate) struct RecordingRunner {
    inner: LocalProcessRunner,
    specs: Mutex<Vec<ExecSpec>>,
}

impl RecordingRunner {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: LocalProcessRunner::with_bin_dir(bin_dir()),
            specs: Mutex::new(Vec::new()),
        })
    }

    pub(crate) fn specs(&self) -> Vec<ExecSpec> {
        self.specs.lock().unwrap().clone()
    }
}

#[async_trait]
impl ProcessRunner for RecordingRunner {
    async fn spawn(
        &self,
        sid: &str,
        spec: &ExecSpec,
    ) -> Result<Box<dyn RunningProcess>, ProcessError> {
        self.specs.lock().unwrap().push(spec.clone());
        self.inner.spawn(sid, spec).await
    }
}

/// The workspace binary directory the test executable was built into.
fn bin_dir() -> PathBuf {
    let mut dir = std::env::current_exe().unwrap();
    dir.pop();
    dir.pop();
    dir
}

pub(crate) struct Rig {
    pub(crate) manager: Arc<SessionManager>,
    pub(crate) harness: Arc<HarnessServer>,
    pub(crate) store: Arc<FsStore>,
    pub(crate) engine: Arc<ScriptEngine>,
    pub(crate) runner: Arc<RecordingRunner>,
    _dir: tempfile::TempDir,
}

/// One policy second in test blocking windows.
pub(crate) const BLOCK_UNIT: Duration = Duration::from_millis(20);

pub(crate) fn rig(scripts: &[String]) -> Rig {
    rig_with(
        ScriptEngine::new(scripts),
        ManagerConfig::default(),
        HarnessConfig::default(),
    )
}

pub(crate) fn rig_with(
    engine: Arc<ScriptEngine>,
    manager_config: ManagerConfig,
    harness_config: HarnessConfig,
) -> Rig {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(FsStore::open(dir.path()).unwrap());
    let runner = RecordingRunner::new();
    let manager = Arc::new(SessionManager::new(
        Arc::clone(&store) as Arc<dyn Store>,
        Arc::new(EventHub::default()),
        Arc::clone(&runner) as Arc<dyn ProcessRunner>,
        manager_config,
    ));
    manager.register_engine(Arc::clone(&engine) as Arc<dyn Engine>);
    let harness = Arc::new(HarnessServer::new(
        Arc::clone(&manager),
        Arc::clone(&store) as Arc<dyn Store>,
        harness_config,
    ));
    Rig {
        manager,
        harness,
        store,
        engine,
        runner,
        _dir: dir,
    }
}

impl Rig {
    /// Creates a session, waits for its first turn, binds its harness
    /// socket, and returns the session id, socket path, and root token.
    pub(crate) async fn start(&self, spec: SessionCreate) -> (String, PathBuf, String) {
        let sid = self.manager.create_session(spec).await.unwrap();
        wait_state(&self.store, &sid, SessionState::Running).await;
        let socket = self.harness.serve_session(&sid).await.unwrap();
        let token = self.manager.agent_token(&sid, "a1").unwrap();
        (sid, socket, token)
    }
}

pub(crate) fn create_spec(prompt: &str) -> SessionCreate {
    SessionCreate {
        engine: "fake".to_owned(),
        model: Some("fake-1".to_owned()),
        prompt: prompt.to_owned(),
        profiles: BTreeMap::from([("fake".to_owned(), "default".to_owned())]),
        workspace: None,
        caps: None,
        policies: None,
        deltas: None,
        result_schema: None,
        egress_extra: None,
        system_prompt_extra: None,
        context: None,
    }
}

pub(crate) fn spawn_spec(prompt: &str) -> SpawnSpec {
    SpawnSpec {
        engine: "fake".to_owned(),
        model: Some("fake-1".to_owned()),
        effort: None,
        prompt: prompt.to_owned(),
    }
}

// Script building. One line per record, played by ctx-fake-engine.

pub(crate) const EXIT_OK: &str = r#"{"exit":"completed"}"#;

pub(crate) fn lines<T: AsRef<str>>(parts: &[T]) -> String {
    let mut script = parts
        .iter()
        .map(AsRef::as_ref)
        .collect::<Vec<_>>()
        .join("\n");
    script.push('\n');
    script
}

pub(crate) fn final_line(text: &str) -> String {
    format!(r#"{{"final":"{text}"}}"#)
}

pub(crate) fn sleep_line(ms: u64) -> String {
    format!("#sleep {ms}")
}

pub(crate) fn occupancy_line(tokens: u64) -> String {
    format!(r#"{{"occupancy":{tokens}}}"#)
}

pub(crate) fn long_turn() -> String {
    lines(&[sleep_line(30_000), EXIT_OK.to_owned()])
}

/// A turn that idles long enough for helper calls, then ends cleanly.
pub(crate) fn slow_turn(text: &str) -> String {
    lines(&[sleep_line(800), final_line(text), EXIT_OK.to_owned()])
}

// Event log inspection.

pub(crate) fn decode(frames: &[EventFrame]) -> Vec<Event> {
    frames
        .iter()
        .map(|f| Event::decode(&f.r#type, &f.data).unwrap())
        .collect()
}

/// Polls the persisted log until the predicate holds, returning the
/// decoded events; panics after ten seconds.
pub(crate) async fn wait_until(
    store: &FsStore,
    sid: &str,
    pred: impl Fn(&[Event]) -> bool,
) -> Vec<Event> {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let events = decode(&store.events_after(sid, 0).unwrap());
        if pred(&events) {
            return events;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting on the event log; got: {events:#?}"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

pub(crate) async fn wait_state(store: &FsStore, sid: &str, state: SessionState) -> Vec<Event> {
    wait_until(store, sid, |events| {
        events
            .iter()
            .any(|e| matches!(e, Event::SessionState(s) if s.state == state))
    })
    .await
}
