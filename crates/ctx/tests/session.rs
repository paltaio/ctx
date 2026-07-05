//! The session state machine against the fake engine, asserting
//! transition sequences from the persisted event log. Turns run the
//! `ctx-fake-engine` binary as real child processes.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use ctx::engine::fake::{FakeParser, SCRIPT_ENV};
use ctx::engine::{
    AuthStatus, Engine, EngineError, EngineId, ExecSpec, HealthReport, LoginCtx, LoginFlow,
    ModelInfo, Profile, Sandbox, TurnParser, TurnSpec, UsageInfo,
};
use ctx::server::EventHub;
use ctx::session::{
    LocalProcessRunner, ManagerConfig, PendingKind, PendingResolution, SessionError,
    SessionManager, SpawnSpec,
};
use ctx::store::{FsStore, Store};
use ctx::wire::{
    AgentStatus, Caps, EngineDeathPolicy, Event, EventFrame, Policies, SessionCreate, SessionState,
};
use serde_json::json;

/// An engine whose turns play queued scripts through the fake engine CLI,
/// recording every [`TurnSpec`] it is asked to run.
struct ScriptEngine {
    scripts: Mutex<VecDeque<String>>,
    specs: Mutex<Vec<TurnSpec>>,
}

impl ScriptEngine {
    fn new(scripts: &[String]) -> Arc<Self> {
        Arc::new(Self {
            scripts: Mutex::new(scripts.iter().cloned().collect()),
            specs: Mutex::new(Vec::new()),
        })
    }

    fn specs(&self) -> Vec<TurnSpec> {
        self.specs.lock().unwrap().clone()
    }
}

#[async_trait]
impl Engine for ScriptEngine {
    fn id(&self) -> EngineId {
        EngineId::new("fake")
    }

    fn provider_domains(&self) -> Vec<String> {
        Vec::new()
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
        }
    }

    fn parser(&self) -> Box<dyn TurnParser> {
        Box::new(FakeParser::default())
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

struct Rig {
    manager: SessionManager,
    store: Arc<FsStore>,
    engine: Arc<ScriptEngine>,
    _dir: tempfile::TempDir,
}

fn rig_with(scripts: &[String], config: ManagerConfig) -> Rig {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(FsStore::open(dir.path()).unwrap());
    let engine = ScriptEngine::new(scripts);
    let runner = LocalProcessRunner::with_bin_dir(bin_dir());
    let manager = SessionManager::new(
        Arc::clone(&store) as Arc<dyn Store>,
        Arc::new(EventHub::default()),
        Arc::new(runner),
        config,
    );
    manager.register_engine(Arc::clone(&engine) as Arc<dyn Engine>);
    Rig {
        manager,
        store,
        engine,
        _dir: dir,
    }
}

fn rig(scripts: &[String]) -> Rig {
    rig_with(scripts, ManagerConfig::default())
}

/// The workspace binary directory the test executable was built into.
fn bin_dir() -> PathBuf {
    let mut dir = std::env::current_exe().unwrap();
    dir.pop();
    dir.pop();
    dir
}

fn create_spec(prompt: &str) -> SessionCreate {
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

#[expect(
    clippy::unnecessary_wraps,
    reason = "builds the Option-typed caps field"
)]
fn caps(f: impl FnOnce(&mut Caps)) -> Option<Caps> {
    let mut caps = Caps::default();
    f(&mut caps);
    Some(caps)
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "builds the Option-typed policies field"
)]
fn death_policy(resume_attempts: u32) -> Option<Policies> {
    Some(Policies {
        engine_death: Some(EngineDeathPolicy { resume_attempts }),
        ..Policies::default()
    })
}

// Script building. One line per record, played by ctx-fake-engine.

const EXIT_OK: &str = r#"{"exit":"completed"}"#;

fn lines<T: AsRef<str>>(parts: &[T]) -> String {
    let mut script = parts
        .iter()
        .map(AsRef::as_ref)
        .collect::<Vec<_>>()
        .join("\n");
    script.push('\n');
    script
}

fn session_line(id: &str) -> String {
    format!(r#"{{"session":"{id}"}}"#)
}

fn text_line(text: &str) -> String {
    format!(
        r#"{{"emit":{{"type":"agent.text","data":{{"agent_id":"engine","text":"{text}","final":true}}}}}}"#
    )
}

fn final_line(text: &str) -> String {
    format!(r#"{{"final":"{text}"}}"#)
}

fn usage_line(cost: f64) -> String {
    format!(r#"{{"usage":{{"input_tokens":3,"output_tokens":2,"cost_usd":{cost}}}}}"#)
}

fn sleep_line(ms: u64) -> String {
    format!("#sleep {ms}")
}

// Event log inspection.

fn decode(frames: &[EventFrame]) -> Vec<Event> {
    frames
        .iter()
        .map(|f| Event::decode(&f.r#type, &f.data).unwrap())
        .collect()
}

fn state_seq(events: &[Event]) -> Vec<(SessionState, Option<String>)> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::SessionState(s) => Some((s.state, s.reason.clone())),
            _ => None,
        })
        .collect()
}

fn states_only(events: &[Event]) -> Vec<SessionState> {
    state_seq(events).into_iter().map(|(s, _)| s).collect()
}

fn results(events: &[Event]) -> Vec<(String, Option<serde_json::Value>)> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::SessionResult(r) => Some((r.text.clone(), r.structured.clone())),
            _ => None,
        })
        .collect()
}

fn finishes(events: &[Event]) -> Vec<(String, AgentStatus, Option<String>)> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::AgentFinished(f) => Some((f.agent_id.clone(), f.status, f.message.clone())),
            _ => None,
        })
        .collect()
}

/// Polls the persisted log until the predicate holds, returning the
/// decoded events; panics after ten seconds.
async fn wait_until(store: &FsStore, sid: &str, pred: impl Fn(&[Event]) -> bool) -> Vec<Event> {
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

fn reached(state: SessionState) -> impl Fn(&[Event]) -> bool {
    move |events| states_only(events).contains(&state)
}

async fn wait_state(store: &FsStore, sid: &str, state: SessionState) -> Vec<Event> {
    wait_until(store, sid, reached(state)).await
}

#[tokio::test]
async fn a_single_quiet_turn_completes_the_session() {
    let rig = rig(&[lines(&[
        session_line("es1"),
        text_line("done"),
        usage_line(0.01),
        final_line("done"),
        EXIT_OK.to_owned(),
    ])]);
    let sid = rig
        .manager
        .create_session(create_spec("do it"))
        .await
        .unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(
        state_seq(&events),
        vec![
            (SessionState::Created, Some("session created".to_owned())),
            (SessionState::Running, Some("turn started".to_owned())),
            (
                SessionState::Completed,
                Some("root turn ended with the session quiet".to_owned())
            ),
        ]
    );
    assert_eq!(results(&events), vec![("done".to_owned(), None)]);
    assert_eq!(
        finishes(&events),
        vec![("a1".to_owned(), AgentStatus::Completed, None)]
    );
    // Stream events carry the manager's agent attribution, not the
    // engine's own id.
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::AgentText(t) if t.agent_id == "a1" && t.text == "done"))
    );
    assert!(
        events.iter().any(
            |e| matches!(e, Event::Usage(u) if u.agent_id == "a1" && u.cost_usd == Some(0.01))
        )
    );

    let meta = rig.store.read_meta(&sid).unwrap();
    assert_eq!(meta.state, SessionState::Completed);
    assert_eq!(
        meta.agents["a1"].engine_session.as_deref(),
        Some("es1"),
        "the engine session id is the recoverable reference"
    );
    assert_eq!(meta.agents["a1"].status, Some(AgentStatus::Completed));
}

#[tokio::test]
async fn a_live_child_defers_completion_until_its_summary_round_trip() {
    let rig = rig(&[
        // Root turn 1: ends while the child still runs.
        lines(&[sleep_line(300), final_line("phase one"), EXIT_OK.to_owned()]),
        // Child: outlives the root turn, then completes.
        lines(&[
            sleep_line(600),
            final_line("child done"),
            EXIT_OK.to_owned(),
        ]),
        // Root turn 2: the summary follow-up; quiet end.
        lines(&[final_line("all done"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("orchestrate"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.manager
        .spawn_agent(
            &sid,
            "a1",
            SpawnSpec {
                engine: "fake".to_owned(),
                model: Some("fake-1".to_owned()),
                effort: None,
                prompt: "help out".to_owned(),
            },
        )
        .await
        .unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    // The root turn ended first, but the live child held completion open.
    let fins = finishes(&events);
    assert_eq!(
        fins,
        vec![
            ("a2".to_owned(), AgentStatus::Completed, None),
            ("a1".to_owned(), AgentStatus::Completed, None),
        ]
    );
    assert_eq!(results(&events), vec![("all done".to_owned(), None)]);
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 3);
    assert_eq!(specs[2].prompt, "Agent a2 completed: child done");
}

#[tokio::test]
async fn armed_completion_ends_the_session_and_kills_live_descendants() {
    let rig = rig(&[
        lines(&[sleep_line(400), final_line("submitted"), EXIT_OK.to_owned()]),
        lines(&[sleep_line(30_000), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("produce a result"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.manager
        .spawn_agent(
            &sid,
            "a1",
            SpawnSpec {
                engine: "fake".to_owned(),
                model: Some("fake-1".to_owned()),
                effort: None,
                prompt: "slow work".to_owned(),
            },
        )
        .await
        .unwrap();
    rig.manager
        .arm_completion(&sid, Some(json!({"ok": true})))
        .await
        .unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(
        finishes(&events),
        vec![
            (
                "a2".to_owned(),
                AgentStatus::Killed,
                Some("session completed".to_owned())
            ),
            ("a1".to_owned(), AgentStatus::Completed, None),
        ]
    );
    assert_eq!(
        results(&events),
        vec![("submitted".to_owned(), Some(json!({"ok": true})))]
    );
    let (_, reason) = state_seq(&events).pop().unwrap();
    assert_eq!(
        reason.as_deref(),
        Some("result submitted and root turn ended")
    );
}

#[tokio::test]
async fn send_reopens_a_completed_session_and_the_latest_result_wins() {
    let rig = rig(&[
        lines(&[
            session_line("es1"),
            final_line("first answer"),
            EXIT_OK.to_owned(),
        ]),
        lines(&[final_line("second answer"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("answer"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    rig.manager
        .send(&sid, None, "one more thing", true)
        .await
        .unwrap();
    let events = wait_until(&rig.store, &sid, |e| results(e).len() == 2).await;
    assert_eq!(
        states_only(&events),
        vec![
            SessionState::Created,
            SessionState::Running,
            SessionState::Completed,
            SessionState::Running,
            SessionState::Completed,
        ]
    );
    assert_eq!(state_seq(&events)[3].1.as_deref(), Some("reopened by send"));
    let all = results(&events);
    assert_eq!(all[0].0, "first answer");
    assert_eq!(all[1].0, "second answer", "the latest result wins");

    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert_eq!(
        specs[1].engine_session.as_deref(),
        Some("es1"),
        "the reopening turn resumes the stored engine session"
    );
    assert_eq!(specs[1].prompt, "one more thing");
}

#[tokio::test]
async fn send_reopens_a_failed_session_through_the_stored_engine_session() {
    // The first turn's stream ends mid-turn (EOF, exit 0, no turn end)
    // with resumes disabled, so the session fails outright.
    let mut spec = create_spec("fragile");
    spec.policies = death_policy(0);
    let rig = rig(&[
        lines(&[session_line("es9")]),
        lines(&[final_line("recovered"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig.manager.create_session(spec).await.unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Failed).await;
    assert!(events.iter().any(|e| matches!(
        e,
        Event::EngineDied(d) if d.agent_id == "a1" && d.detail == "engine stream ended mid-turn"
    )));
    assert_eq!(
        finishes(&events),
        vec![(
            "a1".to_owned(),
            AgentStatus::Failed,
            Some("engine stream ended mid-turn".to_owned())
        )]
    );

    rig.manager
        .send(&sid, None, "try again", true)
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(results(&events), vec![("recovered".to_owned(), None)]);
    let specs = rig.engine.specs();
    assert_eq!(specs[1].engine_session.as_deref(), Some("es9"));
}

#[tokio::test]
async fn kill_terminates_a_running_turn_and_later_sends_error() {
    let rig = rig(&[lines(&[sleep_line(30_000), EXIT_OK.to_owned()])]);
    let sid = rig
        .manager
        .create_session(create_spec("long haul"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;

    rig.manager.kill(&sid).await.unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Killed).await;
    assert_eq!(
        finishes(&events),
        vec![(
            "a1".to_owned(),
            AgentStatus::Killed,
            Some("session killed".to_owned())
        )]
    );
    assert_eq!(
        state_seq(&events).pop().unwrap().1.as_deref(),
        Some("killed by caller")
    );

    let err = rig
        .manager
        .send(&sid, None, "hello?", true)
        .await
        .unwrap_err();
    assert!(matches!(err, SessionError::Killed { .. }), "got {err:?}");
    // Killed is terminal: no reopen, no further transitions.
    let after = decode(&rig.store.events_after(&sid, 0).unwrap());
    assert_eq!(states_only(&after).pop(), Some(SessionState::Killed));
}

#[tokio::test]
async fn sends_during_a_turn_batch_into_one_follow_up() {
    let rig = rig(&[
        lines(&[sleep_line(400), final_line("busy"), EXIT_OK.to_owned()]),
        lines(&[final_line("caught up"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;

    rig.manager.send(&sid, None, "alpha", true).await.unwrap();
    rig.manager.send(&sid, None, "beta", true).await.unwrap();

    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2, "two messages, one follow-up turn");
    assert_eq!(specs[1].prompt, "alpha\n\nbeta");
}

#[tokio::test]
async fn a_detached_wait_suspends_the_session_and_a_late_answer_resumes_it() {
    let rig = rig(&[
        lines(&[sleep_line(400), final_line("asked"), EXIT_OK.to_owned()]),
        lines(&[final_line("acted on answer"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("ask around"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;

    rig.manager
        .register_pending(&sid, "a1", PendingKind::Question, "q7")
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::WaitingInput).await;
    assert_eq!(
        state_seq(&events).pop().unwrap().1.as_deref(),
        Some("wait registered")
    );

    rig.manager.detach_pending(&sid, "q7").await.unwrap();
    // The turn keeps executing after the window lapses, then the session
    // suspends once no engine process runs.
    let events = wait_state(&rig.store, &sid, SessionState::Suspended).await;
    assert_eq!(
        states_only(&events),
        vec![
            SessionState::Created,
            SessionState::Running,
            SessionState::WaitingInput,
            SessionState::Running,
            SessionState::Suspended,
        ]
    );

    let resolution = rig
        .manager
        .resolve_pending(&sid, "q7", "yes, ship it")
        .await
        .unwrap();
    assert_eq!(resolution, PendingResolution::Injected);
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let specs = rig.engine.specs();
    assert_eq!(specs[1].prompt, "Answer to question q7: yes, ship it");
}

#[tokio::test]
async fn an_answer_inside_the_blocking_window_injects_nothing() {
    let rig = rig(&[lines(&[
        sleep_line(400),
        final_line("all set"),
        EXIT_OK.to_owned(),
    ])]);
    let sid = rig
        .manager
        .create_session(create_spec("quick question"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;

    rig.manager
        .register_pending(&sid, "a1", PendingKind::Question, "q1")
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::WaitingInput).await;
    let resolution = rig.manager.resolve_pending(&sid, "q1", "no").await.unwrap();
    assert_eq!(resolution, PendingResolution::Blocking);

    wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(rig.engine.specs().len(), 1, "the answer rode the open turn");
}

fn spawn_spec(prompt: &str) -> SpawnSpec {
    SpawnSpec {
        engine: "fake".to_owned(),
        model: Some("fake-1".to_owned()),
        effort: None,
        prompt: prompt.to_owned(),
    }
}

#[tokio::test]
async fn spawns_beyond_depth_or_live_agent_caps_are_refused() {
    let mut spec = create_spec("orchestrate");
    spec.caps = caps(|c| {
        c.max_depth = 1;
        c.max_live_agents = 2;
    });
    let rig = rig(&[
        lines(&[sleep_line(30_000), EXIT_OK.to_owned()]),
        lines(&[sleep_line(30_000), EXIT_OK.to_owned()]),
    ]);
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;

    rig.manager
        .spawn_agent(&sid, "a1", spawn_spec("first child"))
        .await
        .unwrap();
    let err = rig
        .manager
        .spawn_agent(&sid, "a2", spawn_spec("grandchild"))
        .await
        .unwrap_err();
    assert!(
        matches!(err, SessionError::DepthExceeded { max: 1 }),
        "got {err:?}"
    );
    let err = rig
        .manager
        .spawn_agent(&sid, "a1", spawn_spec("third live agent"))
        .await
        .unwrap_err();
    assert!(
        matches!(err, SessionError::LiveAgentsExceeded { max: 2 }),
        "got {err:?}"
    );
}

#[tokio::test]
async fn spawns_beyond_the_total_spawn_cap_are_refused() {
    let mut spec = create_spec("orchestrate");
    spec.caps = caps(|c| c.max_total_spawns = 1);
    let rig = rig(&[
        lines(&[sleep_line(30_000), EXIT_OK.to_owned()]),
        lines(&[sleep_line(30_000), EXIT_OK.to_owned()]),
    ]);
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;

    rig.manager
        .spawn_agent(&sid, "a1", spawn_spec("only child"))
        .await
        .unwrap();
    let err = rig
        .manager
        .spawn_agent(&sid, "a1", spawn_spec("one too many"))
        .await
        .unwrap_err();
    assert!(
        matches!(err, SessionError::TotalSpawnsExceeded { max: 1 }),
        "got {err:?}"
    );
}

#[tokio::test]
async fn turn_allowance_passes_through_and_exhaustion_finishes_the_agent() {
    let mut spec = create_spec("capped");
    spec.caps = caps(|c| c.max_turns_per_agent = Some(2));
    let rig = rig(&[
        lines(&[sleep_line(400), final_line("one"), EXIT_OK.to_owned()]),
        lines(&[sleep_line(400), final_line("two"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.manager.send(&sid, None, "more", true).await.unwrap();
    wait_until(&rig.store, &sid, |_| rig.engine.specs().len() == 2).await;
    rig.manager
        .send(&sid, None, "even more", true)
        .await
        .unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Failed).await;
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2, "no invocation past the cap");
    assert_eq!(specs[0].max_turns, Some(2));
    assert_eq!(specs[1].max_turns, Some(1), "only the remaining allowance");
    assert_eq!(
        finishes(&events),
        vec![(
            "a1".to_owned(),
            AgentStatus::CapExceeded,
            Some("turn cap exhausted".to_owned())
        )]
    );
    assert_eq!(
        state_seq(&events).pop().unwrap().1.as_deref(),
        Some("root agent: turn cap exhausted")
    );
}

#[tokio::test]
async fn budget_allowance_passes_through_and_exhaustion_finishes_the_agent() {
    let mut spec = create_spec("metered");
    spec.caps = caps(|c| c.max_budget_usd = Some(0.05));
    let rig = rig(&[
        lines(&[
            usage_line(0.04),
            sleep_line(400),
            final_line("one"),
            EXIT_OK.to_owned(),
        ]),
        lines(&[
            usage_line(0.02),
            sleep_line(400),
            final_line("two"),
            EXIT_OK.to_owned(),
        ]),
    ]);
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.manager.send(&sid, None, "more", true).await.unwrap();
    wait_until(&rig.store, &sid, |_| rig.engine.specs().len() == 2).await;
    rig.manager
        .send(&sid, None, "even more", true)
        .await
        .unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Failed).await;
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert!((specs[0].max_budget_usd.unwrap() - 0.05).abs() < 1e-9);
    assert!(
        (specs[1].max_budget_usd.unwrap() - 0.01).abs() < 1e-9,
        "only the unspent budget passes through, got {:?}",
        specs[1].max_budget_usd
    );
    assert_eq!(
        finishes(&events),
        vec![(
            "a1".to_owned(),
            AgentStatus::CapExceeded,
            Some("budget cap exhausted".to_owned())
        )]
    );
}

#[tokio::test]
async fn engine_death_resumes_with_a_nudge_then_fails_the_session() {
    let mut spec = create_spec("crashy");
    spec.policies = death_policy(1);
    let rig = rig(&[
        lines(&[session_line("es-dead"), "#exit 1".to_owned()]),
        lines(&["#exit 1".to_owned()]),
    ]);
    let sid = rig.manager.create_session(spec).await.unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Failed).await;
    let cycle: Vec<(&str, u32)> = events
        .iter()
        .filter_map(|e| match e {
            Event::EngineDied(a) => Some(("died", a.attempt)),
            Event::EngineResumed(a) => Some(("resumed", a.attempt)),
            _ => None,
        })
        .collect();
    assert_eq!(
        cycle,
        vec![("died", 1), ("resumed", 1), ("died", 2)],
        "one resume, then the second death is final"
    );
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert_eq!(
        specs[1].engine_session.as_deref(),
        Some("es-dead"),
        "the resume targets the harvested engine session"
    );
    assert_eq!(
        specs[1].prompt,
        "Your previous turn ended unexpectedly. Continue the task from where it stopped."
    );
    assert_eq!(
        finishes(&events),
        vec![(
            "a1".to_owned(),
            AgentStatus::Failed,
            Some("engine process exited with failure".to_owned())
        )]
    );
    let meta = rig.store.read_meta(&sid).unwrap();
    assert_eq!(meta.state, SessionState::Failed);
    assert_eq!(meta.agents["a1"].engine_session.as_deref(), Some("es-dead"));
}

#[tokio::test]
async fn a_stalled_turn_is_engine_death() {
    let mut spec = create_spec("silent");
    spec.policies = death_policy(1);
    let config = ManagerConfig {
        stall_timeout: Duration::from_millis(150),
        ..ManagerConfig::default()
    };
    let rig = rig_with(
        &[
            lines(&[session_line("es-slow"), sleep_line(30_000)]),
            lines(&[sleep_line(30_000)]),
        ],
        config,
    );
    let sid = rig.manager.create_session(spec).await.unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Failed).await;
    let deaths: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            Event::EngineDied(a) => Some(a.detail.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(deaths.len(), 2);
    assert!(
        deaths.iter().all(|d| d.contains("no output for")),
        "got {deaths:?}"
    );
    let specs = rig.engine.specs();
    assert_eq!(specs[1].engine_session.as_deref(), Some("es-slow"));
    assert_eq!(
        finishes(&events)[0].1,
        AgentStatus::Failed,
        "the second stall exhausts the resume attempts"
    );
}
