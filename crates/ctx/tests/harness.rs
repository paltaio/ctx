//! The harness server driven by raw unix-socket JSONL clients against
//! fake-engine sessions: token auth, blocking and detaching asks, the
//! answer path, and the agent-management ops.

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
use ctx::harness::{AnswerError, HarnessConfig, HarnessServer};
use ctx::server::EventHub;
use ctx::session::{
    AGENT_TOKEN_ENV, LocalProcessRunner, ManagerConfig, PendingResolution, ProcessError,
    ProcessRunner, RunningProcess, SessionManager, SpawnSpec,
};
use ctx::store::{FsStore, Store};
use ctx::wire::{
    EngineDeathPolicy, Event, EventFrame, Policies, QuestionPolicy, SessionCreate, SessionState,
};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixStream;

/// An engine whose turns play queued scripts through the fake engine CLI,
/// recording every [`TurnSpec`] it is asked to run.
struct ScriptEngine {
    id: String,
    scripts: Mutex<VecDeque<String>>,
    specs: Mutex<Vec<TurnSpec>>,
}

impl ScriptEngine {
    fn new(id: &str, scripts: &[String]) -> Arc<Self> {
        Arc::new(Self {
            id: id.to_owned(),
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
        EngineId::new(&self.id)
    }

    fn turn_command(&self, t: &TurnSpec) -> ExecSpec {
        self.specs.lock().unwrap().push(t.clone());
        let script = self
            .scripts
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or_else(|| lines(&[EXIT_OK]));
        ExecSpec::Sandbox {
            argv: vec!["ctx-fake-engine".to_owned()],
            env: vec![(SCRIPT_ENV.to_owned(), script)],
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

/// Runs turns locally while recording every [`ExecSpec`], so tests can
/// assert what reached the exec env.
struct RecordingRunner {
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

    fn specs(&self) -> Vec<ExecSpec> {
        self.specs.lock().unwrap().clone()
    }
}

#[async_trait]
impl ProcessRunner for RecordingRunner {
    async fn spawn(&self, spec: &ExecSpec) -> Result<Box<dyn RunningProcess>, ProcessError> {
        self.specs.lock().unwrap().push(spec.clone());
        self.inner.spawn(spec).await
    }
}

/// The workspace binary directory the test executable was built into.
fn bin_dir() -> PathBuf {
    let mut dir = std::env::current_exe().unwrap();
    dir.pop();
    dir.pop();
    dir
}

struct Rig {
    manager: Arc<SessionManager>,
    harness: Arc<HarnessServer>,
    store: Arc<FsStore>,
    engine: Arc<ScriptEngine>,
    runner: Arc<RecordingRunner>,
    _dir: tempfile::TempDir,
}

/// One policy second in test blocking windows.
const BLOCK_UNIT: Duration = Duration::from_millis(20);

fn rig(scripts: &[String]) -> Rig {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(FsStore::open(dir.path()).unwrap());
    let engine = ScriptEngine::new("fake", scripts);
    let runner = RecordingRunner::new();
    let manager = Arc::new(SessionManager::new(
        Arc::clone(&store) as Arc<dyn Store>,
        Arc::new(EventHub::default()),
        Arc::clone(&runner) as Arc<dyn ProcessRunner>,
        ManagerConfig::default(),
    ));
    manager.register_engine(Arc::clone(&engine) as Arc<dyn Engine>);
    let harness = Arc::new(HarnessServer::new(
        Arc::clone(&manager),
        Arc::clone(&store) as Arc<dyn Store>,
        HarnessConfig {
            block_unit: BLOCK_UNIT,
        },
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
    async fn start(&self, spec: SessionCreate) -> (String, PathBuf, String) {
        let sid = self.manager.create_session(spec).await.unwrap();
        wait_state(&self.store, &sid, SessionState::Running).await;
        let socket = self.harness.serve_session(&sid).await.unwrap();
        let token = self.manager.agent_token(&sid, "a1").unwrap();
        (sid, socket, token)
    }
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

fn question_policy(block_s: u64) -> Option<Policies> {
    Some(Policies {
        question: Some(QuestionPolicy { block_s }),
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

fn final_line(text: &str) -> String {
    format!(r#"{{"final":"{text}"}}"#)
}

fn sleep_line(ms: u64) -> String {
    format!("#sleep {ms}")
}

fn long_turn() -> String {
    lines(&[sleep_line(30_000), EXIT_OK.to_owned()])
}

// Raw JSONL clients.

fn request(op: &str, token: &str, args: Value) -> String {
    json!({"op": op, "token": token, "args": args}).to_string()
}

/// Connects, writes the given lines, and reads every response line until
/// the server closes the connection.
async fn call_raw(socket: PathBuf, payload: String) -> Vec<Value> {
    let mut stream = UnixStream::connect(&socket).await.unwrap();
    stream.write_all(payload.as_bytes()).await.unwrap();
    let mut buf = String::new();
    stream.read_to_string(&mut buf).await.unwrap();
    buf.lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

/// One helper invocation: one request line, one response line.
async fn call(socket: PathBuf, line: String) -> Value {
    let mut responses = call_raw(socket, line + "\n").await;
    assert_eq!(responses.len(), 1, "expected one response: {responses:?}");
    responses.pop().unwrap()
}

fn is_ok(response: &Value) -> bool {
    response["ok"].as_bool().unwrap()
}

fn err_code(response: &Value) -> &str {
    assert!(!is_ok(response), "expected an error: {response}");
    response["error"]["code"].as_str().unwrap()
}

fn err_message(response: &Value) -> &str {
    response["error"]["message"].as_str().unwrap()
}

// Event log inspection.

fn decode(frames: &[EventFrame]) -> Vec<Event> {
    frames
        .iter()
        .map(|f| Event::decode(&f.r#type, &f.data).unwrap())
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

async fn wait_state(store: &FsStore, sid: &str, state: SessionState) -> Vec<Event> {
    wait_until(store, sid, |events| {
        events
            .iter()
            .any(|e| matches!(e, Event::SessionState(s) if s.state == state))
    })
    .await
}

fn asked_ids(events: &[Event]) -> Vec<String> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::QuestionAsked(q) => Some(q.question_id.clone()),
            _ => None,
        })
        .collect()
}

fn notify_count(events: &[Event]) -> usize {
    events
        .iter()
        .filter(|e| matches!(e, Event::Notify(_)))
        .count()
}

#[tokio::test]
async fn unknown_and_foreign_tokens_are_rejected() {
    let rig = rig(&[long_turn(), long_turn()]);
    let (_, socket_one, token_one) = rig.start(create_spec("one")).await;
    let (_, socket_two, _) = rig.start(create_spec("two")).await;

    let response = call(
        socket_one.clone(),
        request("notify", "bogus", json!({"message": "hi"})),
    )
    .await;
    assert_eq!(err_code(&response), "denied");
    assert_eq!(err_message(&response), "unknown agent token");

    // A real token presented on another session's socket is just as
    // unknown: attribution is per session.
    let response = call(
        socket_two,
        request("notify", &token_one, json!({"message": "hi"})),
    )
    .await;
    assert_eq!(err_code(&response), "denied");
}

#[tokio::test]
async fn a_valid_token_attributes_the_call_and_rides_the_exec_env() {
    let rig = rig(&[long_turn()]);
    let (sid, socket, token) = rig.start(create_spec("notify me")).await;

    let response = call(
        socket,
        request(
            "notify",
            &token,
            json!({"level": "warn", "message": "3 of 5 machines patched"}),
        ),
    )
    .await;
    assert!(is_ok(&response), "got {response}");
    let events = wait_until(&rig.store, &sid, |e| notify_count(e) == 1).await;
    assert!(events.iter().any(|e| matches!(
        e,
        Event::Notify(n)
            if n.agent_id == "a1" && n.level == "warn" && n.message == "3 of 5 machines patched"
    )));

    // The same token the harness resolved is what the agent's engine exec
    // was given.
    let env: Vec<(String, String)> = rig
        .runner
        .specs()
        .into_iter()
        .filter_map(|spec| match spec {
            ExecSpec::Sandbox { env, .. } => Some(env),
            ExecSpec::HostTask => None,
        })
        .flatten()
        .collect();
    assert!(env.contains(&(AGENT_TOKEN_ENV.to_owned(), token)));
}

#[tokio::test]
async fn an_ask_answered_inside_the_window_returns_the_answer() {
    let rig = rig(&[long_turn()]);
    let (sid, socket, token) = rig.start(create_spec("ask away")).await;

    let ask = tokio::spawn(call(
        socket,
        request(
            "ask",
            &token,
            json!({
                "prompt": "Deploy to staging too?",
                "options": ["yes", "no"],
                "allow_other": false,
            }),
        ),
    ));
    let events = wait_until(&rig.store, &sid, |e| !asked_ids(e).is_empty()).await;
    let id = asked_ids(&events).pop().unwrap();
    assert!(events.iter().any(|e| matches!(
        e,
        Event::QuestionAsked(q)
            if q.question_id == id
                && q.agent_id == "a1"
                && q.prompt == "Deploy to staging too?"
                && q.options == Some(vec!["yes".to_owned(), "no".to_owned()])
    )));

    let resolution = rig.harness.answer_question(&id, "yes").await.unwrap();
    assert_eq!(resolution, PendingResolution::Blocking);
    let response = ask.await.unwrap();
    assert!(is_ok(&response), "got {response}");
    assert_eq!(response["data"]["answer"], "yes");
}

#[tokio::test]
async fn a_lapsed_window_detaches_and_a_late_answer_injects_and_serves_wait() {
    let mut spec = create_spec("slow answer");
    spec.policies = question_policy(2);
    let rig = rig(&[
        lines(&[sleep_line(500), final_line("asked"), EXIT_OK.to_owned()]),
        lines(&[sleep_line(500), final_line("acted"), EXIT_OK.to_owned()]),
    ]);
    let (sid, socket, token) = rig.start(spec).await;

    // The 2-policy-second window lapses long before anyone answers.
    let response = call(
        socket.clone(),
        request("ask", &token, json!({"prompt": "Proceed?"})),
    )
    .await;
    assert!(is_ok(&response), "got {response}");
    let id = response["detached"].as_str().unwrap().to_owned();
    let events = decode(&rig.store.events_after(&sid, 0).unwrap());
    assert_eq!(asked_ids(&events), vec![id.clone()]);

    // Waiting on the still-unanswered id times out into the same notice.
    let response = call(
        socket.clone(),
        request("wait", &token, json!({"id": id, "timeout_s": 1})),
    )
    .await;
    assert_eq!(response["detached"].as_str(), Some(id.as_str()));

    // The turn ends, nothing runs, and the detached wait suspends the
    // session; the late answer is injected and resumes it.
    wait_state(&rig.store, &sid, SessionState::Suspended).await;
    let resolution = rig.harness.answer_question(&id, "go ahead").await.unwrap();
    assert_eq!(resolution, PendingResolution::Injected);

    // A wait after resolution picks the answer up immediately, while the
    // resumed turn still runs.
    let response = call(
        socket,
        request("wait", &token, json!({"id": id, "timeout_s": 1})),
    )
    .await;
    assert!(is_ok(&response), "got {response}");
    assert_eq!(response["data"]["answer"], "go ahead");

    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert_eq!(
        specs[1].prompt,
        format!("Answer to question {id}: go ahead")
    );
}

#[tokio::test]
async fn a_duplicate_answer_is_stale_and_an_unknown_id_is_not_found() {
    let rig = rig(&[long_turn()]);
    let (sid, socket, token) = rig.start(create_spec("ask twice")).await;

    let ask = tokio::spawn(call(
        socket,
        request("ask", &token, json!({"prompt": "Sure?"})),
    ));
    wait_until(&rig.store, &sid, |e| !asked_ids(e).is_empty()).await;

    rig.harness.answer_question("q1", "yes").await.unwrap();
    let err = rig.harness.answer_question("q1", "no").await.unwrap_err();
    assert!(matches!(err, AnswerError::Stale { .. }), "got {err:?}");
    let err = rig.harness.answer_question("q9", "no").await.unwrap_err();
    assert!(matches!(err, AnswerError::NotFound { .. }), "got {err:?}");

    let response = ask.await.unwrap();
    assert_eq!(response["data"]["answer"], "yes", "the first answer stands");
}

#[tokio::test]
async fn spawn_starts_an_agent_and_agents_lists_the_tree() {
    let rig = rig(&[long_turn(), long_turn()]);
    let (sid, socket, token) = rig.start(create_spec("orchestrate")).await;

    let response = call(
        socket.clone(),
        request(
            "spawn",
            &token,
            json!({"engine": "fake", "model": "fake-1", "prompt": "help out"}),
        ),
    )
    .await;
    assert!(is_ok(&response), "got {response}");
    assert_eq!(response["data"]["agent"], "a2");
    wait_until(&rig.store, &sid, |events| {
        events.iter().any(|e| {
            matches!(
                e,
                Event::AgentStarted(a) if a.agent_id == "a2" && a.parent_id.as_deref() == Some("a1")
            )
        })
    })
    .await;

    let response = call(socket, request("agents", &token, json!({}))).await;
    assert!(is_ok(&response), "got {response}");
    let rows = response["data"]["agents"].as_array().unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["id"], "a1");
    assert_eq!(rows[0]["engine"], "fake");
    assert_eq!(rows[0]["model"], "fake-1");
    assert_eq!(rows[0]["state"], "running");
    assert_eq!(rows[0]["parent"], Value::Null);
    assert_eq!(rows[1]["id"], "a2");
    assert_eq!(rows[1]["parent"], "a1");
}

#[tokio::test]
async fn spawn_violations_surface_as_readable_error_lines() {
    let rig = rig(&[long_turn(), long_turn()]);
    rig.manager
        .register_engine(ScriptEngine::new("other", &[]) as Arc<dyn Engine>);

    // A session capped to one live agent refuses any spawn.
    let mut capped = create_spec("greedy");
    capped.caps = Some(ctx::wire::Caps {
        max_live_agents: 1,
        ..ctx::wire::Caps::default()
    });
    let (_, socket, token) = rig.start(capped).await;
    let response = call(
        socket,
        request("spawn", &token, json!({"engine": "fake", "prompt": "x"})),
    )
    .await;
    assert_eq!(err_code(&response), "denied");
    assert_eq!(
        err_message(&response),
        "spawn would exceed max live agents 1"
    );

    // An uncapped session still refuses engines it has no profile for,
    // and engines that do not exist.
    let (_, socket, token) = rig.start(create_spec("roomy")).await;
    let spawn = |engine: &str| request("spawn", &token, json!({"engine": engine, "prompt": "x"}));
    let response = call(socket.clone(), spawn("other")).await;
    assert_eq!(err_code(&response), "denied");
    assert_eq!(
        err_message(&response),
        "no profile mounted for engine other"
    );
    let response = call(socket, spawn("codex")).await;
    assert_eq!(err_code(&response), "not_found");
    assert_eq!(err_message(&response), "no engine codex");
}

#[tokio::test]
async fn send_queues_an_injection_at_the_targets_turn_boundary() {
    let rig = rig(&[
        long_turn(),
        lines(&[sleep_line(500), final_line("busy"), EXIT_OK.to_owned()]),
        lines(&[final_line("refocused"), EXIT_OK.to_owned()]),
    ]);
    let (sid, socket, token) = rig.start(create_spec("coordinate")).await;
    rig.manager
        .spawn_agent(
            &sid,
            "a1",
            SpawnSpec {
                engine: "fake".to_owned(),
                model: Some("fake-1".to_owned()),
                effort: None,
                prompt: "start broad".to_owned(),
            },
        )
        .await
        .unwrap();

    let response = call(
        socket.clone(),
        request(
            "send",
            &token,
            json!({"agent": "a2", "text": "focus on the flaky suite only"}),
        ),
    )
    .await;
    assert!(is_ok(&response), "got {response}");
    wait_until(&rig.store, &sid, |_| rig.engine.specs().len() == 3).await;
    assert_eq!(
        rig.engine.specs()[2].prompt,
        "focus on the flaky suite only"
    );

    let response = call(
        socket,
        request("send", &token, json!({"agent": "a9", "text": "hello"})),
    )
    .await;
    assert_eq!(err_code(&response), "not_found");
}

#[tokio::test]
async fn stop_reaches_descendants_only() {
    let rig = rig(&[long_turn(), long_turn(), long_turn(), long_turn()]);
    let (sid, socket, token_root) = rig.start(create_spec("tree")).await;
    let spawn = |parent: &'static str, prompt: &'static str| {
        let manager = Arc::clone(&rig.manager);
        let sid = sid.clone();
        async move {
            manager
                .spawn_agent(
                    &sid,
                    parent,
                    SpawnSpec {
                        engine: "fake".to_owned(),
                        model: Some("fake-1".to_owned()),
                        effort: None,
                        prompt: prompt.to_owned(),
                    },
                )
                .await
                .unwrap()
        }
    };
    assert_eq!(spawn("a1", "left").await, "a2");
    assert_eq!(spawn("a1", "right").await, "a3");
    assert_eq!(spawn("a2", "grandchild").await, "a4");
    let token_a2 = rig.manager.agent_token(&sid, "a2").unwrap();

    let stop = |token: &str, target: &str| request("stop", token, json!({"agent": target}));

    // Ancestors and siblings are out of reach.
    let response = call(socket.clone(), stop(&token_a2, "a1")).await;
    assert_eq!(err_code(&response), "denied");
    assert_eq!(
        err_message(&response),
        "agent a1 is not a descendant of the caller"
    );
    let response = call(socket.clone(), stop(&token_a2, "a3")).await;
    assert_eq!(err_code(&response), "denied");
    let response = call(socket.clone(), stop(&token_a2, "a9")).await;
    assert_eq!(err_code(&response), "not_found");

    // Own descendants stop, direct or transitive.
    let response = call(socket.clone(), stop(&token_a2, "a4")).await;
    assert!(is_ok(&response), "got {response}");
    let response = call(socket, stop(&token_root, "a2")).await;
    assert!(is_ok(&response), "got {response}");
    let events = wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .filter(|e| matches!(e, Event::AgentFinished(_)))
            .count()
            == 2
    })
    .await;
    assert!(events.iter().any(|e| matches!(
        e,
        Event::AgentFinished(f)
            if f.agent_id == "a4" && f.message.as_deref() == Some("stopped by agent a2")
    )));
    assert!(events.iter().any(|e| matches!(
        e,
        Event::AgentFinished(f)
            if f.agent_id == "a2" && f.message.as_deref() == Some("stopped by agent a1")
    )));
}

#[tokio::test]
async fn a_connection_carries_exactly_one_request() {
    let rig = rig(&[long_turn()]);
    let (sid, socket, token) = rig.start(create_spec("chatty")).await;

    let first = request("notify", &token, json!({"message": "first"}));
    let second = request("notify", &token, json!({"message": "second"}));
    let responses = call_raw(socket, format!("{first}\n{second}\n")).await;
    assert_eq!(responses.len(), 1, "one response, then the server closes");
    assert!(is_ok(&responses[0]));

    // The second line was never executed.
    wait_until(&rig.store, &sid, |e| notify_count(e) == 1).await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    let events = decode(&rig.store.events_after(&sid, 0).unwrap());
    assert_eq!(notify_count(&events), 1);
    assert!(events.iter().any(|e| matches!(
        e,
        Event::Notify(n) if n.message == "first"
    )));
}

#[tokio::test]
async fn reserved_and_unknown_ops_answer_unsupported() {
    let rig = rig(&[long_turn()]);
    let (_, socket, token) = rig.start(create_spec("early")).await;

    for op in ["result", "tool", "fetch"] {
        let response = call(socket.clone(), request(op, &token, json!({}))).await;
        assert_eq!(err_code(&response), "unsupported", "op {op}");
        assert_eq!(err_message(&response), "not yet available", "op {op}");
    }
    let response = call(socket, request("dance", &token, json!({}))).await;
    assert_eq!(err_code(&response), "unsupported");
    assert_eq!(err_message(&response), "unknown op dance");
}

#[tokio::test]
async fn ask_and_wait_windows_are_capped_by_the_policy_ceiling() {
    let mut spec = create_spec("impatient");
    spec.policies = question_policy(2);
    let rig = rig(&[long_turn()]);
    let (_, socket, token) = rig.start(spec).await;

    // A huge requested window still detaches at the 2-policy-second
    // ceiling; an uncapped window would hold this call for years.
    let response = tokio::time::timeout(
        Duration::from_secs(5),
        call(
            socket.clone(),
            request(
                "ask",
                &token,
                json!({"prompt": "Proceed?", "block_s": 1_000_000_u64}),
            ),
        ),
    )
    .await
    .expect("the ask should detach at the policy ceiling");
    let id = response["detached"].as_str().unwrap().to_owned();

    // The same ceiling bounds a wait's requested timeout.
    let response = tokio::time::timeout(
        Duration::from_secs(5),
        call(
            socket,
            request(
                "wait",
                &token,
                json!({"id": id, "timeout_s": 1_000_000_u64}),
            ),
        ),
    )
    .await
    .expect("the wait should time out at the policy ceiling");
    assert_eq!(response["detached"].as_str(), Some(id.as_str()));
}

#[tokio::test]
async fn harness_send_cannot_reopen_a_finished_session() {
    // The root turn's stream ends mid-turn with resumes disabled, so the
    // session fails while a spawned child keeps running.
    let mut spec = create_spec("fragile");
    spec.policies = Some(Policies {
        engine_death: Some(EngineDeathPolicy { resume_attempts: 0 }),
        ..Policies::default()
    });
    let rig = rig(&[
        lines(&[sleep_line(400)]),
        long_turn(),
        lines(&[final_line("recovered"), EXIT_OK.to_owned()]),
    ]);
    let (sid, socket, _) = rig.start(spec).await;
    rig.manager
        .spawn_agent(
            &sid,
            "a1",
            SpawnSpec {
                engine: "fake".to_owned(),
                model: Some("fake-1".to_owned()),
                effort: None,
                prompt: "keep going".to_owned(),
            },
        )
        .await
        .unwrap();
    let token_a2 = rig.manager.agent_token(&sid, "a2").unwrap();
    wait_state(&rig.store, &sid, SessionState::Failed).await;

    // The surviving child cannot resurrect the session.
    let response = call(
        socket,
        request("send", &token_a2, json!({"agent": "a1", "text": "wake up"})),
    )
    .await;
    assert_eq!(err_code(&response), "conflict");
    assert_eq!(err_message(&response), format!("session {sid} is finished"));

    // The wire path still recovers it.
    rig.manager.send(&sid, None, "recover", true).await.unwrap();
    wait_until(&rig.store, &sid, |events| {
        events.iter().any(|e| {
            matches!(
                e,
                Event::SessionState(s) if s.reason.as_deref() == Some("reopened by send")
            )
        })
    })
    .await;
}

#[tokio::test]
async fn a_finished_agents_token_no_longer_authenticates() {
    let rig = rig(&[
        long_turn(),
        lines(&[final_line("child done"), EXIT_OK.to_owned()]),
    ]);
    let (sid, socket, _) = rig.start(create_spec("short-lived child")).await;
    rig.manager
        .spawn_agent(
            &sid,
            "a1",
            SpawnSpec {
                engine: "fake".to_owned(),
                model: Some("fake-1".to_owned()),
                effort: None,
                prompt: "one and done".to_owned(),
            },
        )
        .await
        .unwrap();
    let token_a2 = rig.manager.agent_token(&sid, "a2").unwrap();
    wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .any(|e| matches!(e, Event::AgentFinished(f) if f.agent_id == "a2"))
    })
    .await;

    assert_eq!(rig.manager.agent_token(&sid, "a2"), None);
    let response = call(
        socket,
        request("notify", &token_a2, json!({"message": "still here"})),
    )
    .await;
    assert_eq!(err_code(&response), "denied");
    assert_eq!(err_message(&response), "unknown agent token");
}

#[tokio::test]
async fn stop_session_tears_down_the_listener_and_purges_questions() {
    let mut spec = create_spec("teardown");
    spec.policies = question_policy(2);
    let rig = rig(&[lines(&[
        sleep_line(400),
        final_line("asked"),
        EXIT_OK.to_owned(),
    ])]);
    let (sid, socket, token) = rig.start(spec).await;
    let response = call(
        socket.clone(),
        request("ask", &token, json!({"prompt": "Anyone?"})),
    )
    .await;
    let id = response["detached"].as_str().unwrap().to_owned();

    rig.manager.kill(&sid).await.unwrap();
    rig.harness.stop_session(&sid).await;

    assert!(
        tokio::fs::metadata(&socket).await.is_err(),
        "the socket file is unlinked"
    );
    assert!(UnixStream::connect(&socket).await.is_err());
    let err = rig.harness.answer_question(&id, "late").await.unwrap_err();
    assert!(matches!(err, AnswerError::NotFound { .. }), "got {err:?}");
}
