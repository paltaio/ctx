//! Typed results and the fetch helper op: root-only submits, schema
//! validation and its retry budget, completion arming, the nudge turn,
//! the egress allowlist, the body cap, and proxy approval gating.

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
use ctx::harness::{FETCH_BODY_CAP, FETCH_INJECT_CAP, HarnessConfig, HarnessServer};
use ctx::server::EventHub;
use ctx::session::{
    LocalProcessRunner, ManagerConfig, ProcessRunner, SessionError, SessionManager, SpawnSpec,
};
use ctx::store::{FsStore, Store};
use ctx::wire::{
    ApprovalMode, ApprovalPolicy, ApprovalRequested, ApprovalTimeout, Caps, Event, EventFrame,
    Policies, SessionCreate, SessionState, ToolFinished, ToolStarted,
};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixStream;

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
        vec!["127.0.0.1".to_owned()]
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
    _dir: tempfile::TempDir,
}

/// One policy second in test blocking windows.
const BLOCK_UNIT: Duration = Duration::from_millis(20);

fn rig(scripts: &[String]) -> Rig {
    rig_with(
        scripts,
        HarnessConfig {
            block_unit: BLOCK_UNIT,
            ..HarnessConfig::default()
        },
    )
}

fn rig_with(scripts: &[String], config: HarnessConfig) -> Rig {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(FsStore::open(dir.path()).unwrap());
    let engine = ScriptEngine::new(scripts);
    let manager = Arc::new(SessionManager::new(
        Arc::clone(&store) as Arc<dyn Store>,
        Arc::new(EventHub::default()),
        Arc::new(LocalProcessRunner::with_bin_dir(bin_dir())) as Arc<dyn ProcessRunner>,
        ManagerConfig::default(),
    ));
    manager.register_engine(Arc::clone(&engine) as Arc<dyn Engine>);
    let harness = Arc::new(HarnessServer::new(
        Arc::clone(&manager),
        Arc::clone(&store) as Arc<dyn Store>,
        config,
    ));
    Rig {
        manager,
        harness,
        store,
        engine,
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

/// A schema demanding exactly `{"ok": <bool>}`.
fn ok_schema() -> Value {
    json!({
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": false,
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

/// A turn that idles long enough for helper calls, then ends cleanly.
fn slow_turn(text: &str) -> String {
    lines(&[sleep_line(800), final_line(text), EXIT_OK.to_owned()])
}

// Raw JSONL clients.

#[expect(
    clippy::needless_pass_by_value,
    reason = "call sites hand over fresh json! values"
)]
fn request(op: &str, token: &str, args: Value) -> String {
    json!({"op": op, "token": token, "args": args}).to_string()
}

/// One helper invocation: one request line, one response line.
async fn call(socket: PathBuf, line: String) -> Value {
    let mut stream = UnixStream::connect(&socket).await.unwrap();
    stream.write_all((line + "\n").as_bytes()).await.unwrap();
    let mut buf = String::new();
    stream.read_to_string(&mut buf).await.unwrap();
    let mut responses: Vec<Value> = buf
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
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

fn session_result(events: &[Event]) -> Option<(String, Option<Value>)> {
    events.iter().find_map(|e| match e {
        Event::SessionResult(r) => Some((r.text.clone(), r.structured.clone())),
        _ => None,
    })
}

fn approval_requests(events: &[Event]) -> Vec<ApprovalRequested> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::ApprovalRequested(a) => Some(a.clone()),
            _ => None,
        })
        .collect()
}

fn tool_started(events: &[Event]) -> Vec<ToolStarted> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::ToolStarted(t) => Some(t.clone()),
            _ => None,
        })
        .collect()
}

fn tool_finished(events: &[Event]) -> Vec<ToolFinished> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::ToolFinished(t) => Some(t.clone()),
            _ => None,
        })
        .collect()
}

// A local HTTP server; no test touches the real network.

struct TestServer {
    port: u16,
    requests: Arc<Mutex<Vec<String>>>,
}

impl TestServer {
    fn requests(&self) -> Vec<String> {
        self.requests.lock().unwrap().clone()
    }
}

/// Serves every connection one fixed 200 response, recording the request
/// head it received.
async fn serve_http(body: Vec<u8>) -> TestServer {
    let mut response = format!(
        "HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
        body.len()
    )
    .into_bytes();
    response.extend_from_slice(&body);
    serve_raw(response).await
}

/// Serves every connection one fixed raw HTTP response, recording the
/// request head it received.
async fn serve_raw(response: Vec<u8>) -> TestServer {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let requests = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&requests);
    tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let response = response.clone();
            let seen = Arc::clone(&seen);
            tokio::spawn(async move {
                let mut head = Vec::new();
                let mut buf = [0u8; 4096];
                loop {
                    let n = stream.read(&mut buf).await.unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    head.extend_from_slice(&buf[..n]);
                    if head.windows(4).any(|w| w == b"\r\n\r\n") {
                        break;
                    }
                }
                seen.lock()
                    .unwrap()
                    .push(String::from_utf8_lossy(&head).into_owned());
                let _ = stream.write_all(&response).await;
                let _ = stream.shutdown().await;
            });
        }
    });
    TestServer { port, requests }
}

/// Accepts connections and never responds, holding each socket open.
async fn serve_tarpit() -> TestServer {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let requests = Arc::new(Mutex::new(Vec::new()));
    tokio::spawn(async move {
        let mut held = Vec::new();
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            held.push(stream);
        }
    });
    TestServer { port, requests }
}

// Typed results.

#[tokio::test]
async fn result_is_root_agent_only() {
    let rig = rig(&[long_turn(), long_turn()]);
    let mut spec = create_spec("delegate");
    spec.result_schema = Some(ok_schema());
    let (sid, socket, _) = rig.start(spec).await;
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
    let token_a2 = rig.manager.agent_token(&sid, "a2").unwrap();

    let response = call(
        socket,
        request("result", &token_a2, json!({"payload": {"ok": true}})),
    )
    .await;
    assert_eq!(err_code(&response), "denied");
    assert_eq!(err_message(&response), "root agent only");
}

#[tokio::test]
async fn a_valid_submit_arms_completion_and_the_result_carries_the_payload() {
    let mut spec = create_spec("typed work");
    spec.result_schema = Some(ok_schema());
    let rig = rig(&[slow_turn("wrapped up")]);
    let (sid, socket, token) = rig.start(spec).await;

    let response = call(
        socket,
        request("result", &token, json!({"payload": {"ok": true}})),
    )
    .await;
    assert!(is_ok(&response), "got {response}");

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    let (text, structured) = session_result(&events).expect("a session.result event");
    assert_eq!(text, "wrapped up");
    assert_eq!(structured, Some(json!({"ok": true})));
}

#[tokio::test]
async fn an_invalid_submit_errors_with_the_validation_detail_and_a_retry_succeeds() {
    let mut spec = create_spec("second try");
    spec.result_schema = Some(ok_schema());
    let rig = rig(&[slow_turn("eventually")]);
    let (sid, socket, token) = rig.start(spec).await;

    let response = call(
        socket.clone(),
        request("result", &token, json!({"payload": {"ok": "yes"}})),
    )
    .await;
    assert_eq!(err_code(&response), "invalid");
    assert!(
        err_message(&response).contains("ok"),
        "the error names the failing property: {response}"
    );
    let events = wait_until(&rig.store, &sid, |events| {
        events.iter().any(
            |e| matches!(e, Event::Log(l) if l.level == "warn" && l.message.contains("result")),
        )
    })
    .await;
    assert!(session_result(&events).is_none());

    // The retry is just another submit; this one validates.
    let response = call(
        socket,
        request("result", &token, json!({"payload": {"ok": false}})),
    )
    .await;
    assert!(is_ok(&response), "got {response}");
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    let (_, structured) = session_result(&events).expect("a session.result event");
    assert_eq!(structured, Some(json!({"ok": false})));
}

#[tokio::test]
async fn exhausted_result_retries_fail_the_session() {
    let mut spec = create_spec("hopeless");
    spec.result_schema = Some(ok_schema());
    spec.caps = Some(Caps {
        max_result_retries: 2,
        ..Caps::default()
    });
    let rig = rig(&[long_turn()]);
    let (sid, socket, token) = rig.start(spec).await;

    for _ in 0..2 {
        let response = call(
            socket.clone(),
            request("result", &token, json!({"payload": {"nope": 1}})),
        )
        .await;
        assert_eq!(err_code(&response), "invalid");
    }

    let events = wait_state(&rig.store, &sid, SessionState::Failed).await;
    assert!(events.iter().any(|e| matches!(
        e,
        Event::AgentFinished(f)
            if f.agent_id == "a1"
                && f.message.as_deref() == Some("result retries exhausted")
    )));
    assert!(session_result(&events).is_none());
}

#[tokio::test]
async fn a_duplicate_valid_submit_is_already_submitted() {
    let mut spec = create_spec("double tap");
    spec.result_schema = Some(ok_schema());
    let rig = rig(&[long_turn()]);
    let (_, socket, token) = rig.start(spec).await;

    let submit = request("result", &token, json!({"payload": {"ok": true}}));
    let response = call(socket.clone(), submit.clone()).await;
    assert!(is_ok(&response), "got {response}");

    let response = call(socket, submit).await;
    assert_eq!(err_code(&response), "stale");
    assert_eq!(err_message(&response), "already submitted");
}

#[tokio::test]
async fn a_no_schema_submit_arms_completion_with_the_payload_as_text() {
    let rig = rig(&[slow_turn("chatty")]);
    let (sid, socket, token) = rig.start(create_spec("untyped")).await;

    let response = call(
        socket,
        request("result", &token, json!({"payload": {"answer": 42}})),
    )
    .await;
    assert!(is_ok(&response), "got {response}");

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    let (text, structured) = session_result(&events).expect("a session.result event");
    assert_eq!(text, r#"{"answer":42}"#);
    assert_eq!(structured, None);
}

#[tokio::test]
async fn a_final_turn_without_a_result_gets_one_nudge_then_fails() {
    let mut spec = create_spec("forgetful");
    spec.result_schema = Some(ok_schema());
    let rig = rig(&[
        lines(&[final_line("forgot"), EXIT_OK.to_owned()]),
        lines(&[final_line("still nothing"), EXIT_OK.to_owned()]),
    ]);
    // Both turns end on their own; no helper call is involved.
    let sid = rig.manager.create_session(spec).await.unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Failed).await;
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2, "exactly one nudge turn ran");
    assert!(
        specs[1].prompt.contains("ctx result"),
        "the nudge demands the result: {}",
        specs[1].prompt
    );
    assert!(events.iter().any(|e| matches!(
        e,
        Event::AgentFinished(f)
            if f.agent_id == "a1"
                && f.message.as_deref() == Some("no valid result after the nudge turn")
    )));
    assert!(session_result(&events).is_none());
}

#[tokio::test]
async fn an_uncompilable_result_schema_is_rejected_at_create() {
    let rig = rig(&[]);
    let mut spec = create_spec("bad schema");
    spec.result_schema = Some(json!({"type": 42}));
    let err = rig.manager.create_session(spec).await.unwrap_err();
    assert!(
        matches!(err, SessionError::InvalidSchema { .. }),
        "got {err:?}"
    );
}

// The fetch helper.

#[tokio::test]
async fn fetch_round_trips_an_allowlisted_host_and_emits_tool_events() {
    let server = serve_http(b"hello world".to_vec()).await;
    let rig = rig(&[long_turn()]);
    let (sid, socket, token) = rig.start(create_spec("fetch things")).await;

    // 127.0.0.1 is the fake engine's provider domain.
    let url = format!("http://127.0.0.1:{}/hello", server.port);
    let response = call(socket, request("fetch", &token, json!({"url": url}))).await;
    assert!(is_ok(&response), "got {response}");
    assert_eq!(response["data"]["status"], 200);
    assert_eq!(response["data"]["body"], "hello world");
    assert_eq!(response["data"]["truncated"], false);
    assert_eq!(response["data"]["headers"]["content-type"], "text/plain");
    assert!(server.requests()[0].starts_with("GET /hello"));

    let events = wait_until(&rig.store, &sid, |e| !tool_finished(e).is_empty()).await;
    let started = tool_started(&events).pop().unwrap();
    assert_eq!(started.tool, "fetch");
    assert_eq!(started.agent_id, "a1");
    assert_eq!(started.args["url"].as_str().unwrap(), url);
    let finished = tool_finished(&events).pop().unwrap();
    assert_eq!(finished.call_id, started.call_id);
    assert!(finished.ok);
    assert_eq!(finished.result.as_ref().unwrap()["status"], 200);
}

#[tokio::test]
async fn a_non_allowlisted_domain_is_denied_naming_it() {
    let rig = rig(&[long_turn()]);
    let (sid, socket, token) = rig.start(create_spec("blocked")).await;

    let response = call(
        socket,
        request("fetch", &token, json!({"url": "http://example.com/x"})),
    )
    .await;
    assert_eq!(err_code(&response), "denied");
    assert_eq!(
        err_message(&response),
        "domain example.com is not in the egress allowlist"
    );

    // The denial happened before the operation started.
    let events = decode(&rig.store.events_after(&sid, 0).unwrap());
    assert!(tool_started(&events).is_empty());
}

#[tokio::test]
async fn egress_extra_extends_the_allowlist() {
    let server = serve_http(b"extra".to_vec()).await;
    let mut spec = create_spec("extended");
    spec.egress_extra = Some(vec!["localhost".to_owned()]);
    let rig = rig(&[long_turn()]);
    let (_, socket, token) = rig.start(spec).await;

    let url = format!("http://localhost:{}/", server.port);
    let response = call(socket, request("fetch", &token, json!({"url": url}))).await;
    assert!(is_ok(&response), "got {response}");
    assert_eq!(response["data"]["status"], 200);
    assert_eq!(response["data"]["body"], "extra");
}

#[tokio::test]
async fn the_body_cap_truncates_long_responses() {
    let server = serve_http(vec![b'x'; FETCH_BODY_CAP + 4096]).await;
    let rig = rig(&[long_turn()]);
    let (_, socket, token) = rig.start(create_spec("hoarder")).await;

    let url = format!("http://127.0.0.1:{}/big", server.port);
    let response = call(socket, request("fetch", &token, json!({"url": url}))).await;
    assert!(is_ok(&response), "got {response}");
    assert_eq!(response["data"]["truncated"], true);
    assert_eq!(
        response["data"]["body"].as_str().unwrap().len(),
        FETCH_BODY_CAP
    );
}

#[tokio::test]
async fn a_proxy_fetch_is_approval_gated_and_rides_the_proxy() {
    let proxy = serve_http(b"proxied".to_vec()).await;
    let mut spec = create_spec("tunneled");
    spec.policies = Some(Policies {
        approval: Some(ApprovalPolicy {
            block_s: 1000,
            on_timeout: ApprovalTimeout::Deny,
            ops: BTreeMap::new(),
        }),
        ..Policies::default()
    });
    let rig = rig(&[long_turn()]);
    let (sid, socket, token) = rig.start(spec).await;

    // The target is outside the allowlist; the proxy path skips the
    // allowlist but must be approved.
    let args = json!({
        "url": "http://blocked.example/x",
        "proxy": format!("http://127.0.0.1:{}", proxy.port),
    });
    let fetch = tokio::spawn(call(socket.clone(), request("fetch", &token, args.clone())));
    let events = wait_until(&rig.store, &sid, |e| !approval_requests(e).is_empty()).await;
    let approval = approval_requests(&events).pop().unwrap();
    assert_eq!(approval.op, "fetch");
    assert_eq!(approval.args["url"], "http://blocked.example/x");
    assert!(approval.args["proxy"].as_str().is_some());

    rig.harness
        .answer_approval(&approval.approval_id, true, None)
        .unwrap();
    let response = fetch.await.unwrap();
    assert!(is_ok(&response), "got {response}");
    assert_eq!(response["data"]["body"], "proxied");
    // An HTTP proxy sees the absolute target in the request line.
    assert!(proxy.requests()[0].contains("http://blocked.example/x"));

    // A denied proxy fetch never runs.
    let fetch = tokio::spawn(call(socket, request("fetch", &token, args)));
    let events = wait_until(&rig.store, &sid, |e| approval_requests(e).len() == 2).await;
    let approval = approval_requests(&events).pop().unwrap();
    rig.harness
        .answer_approval(&approval.approval_id, false, Some("not that way"))
        .unwrap();
    let response = fetch.await.unwrap();
    assert_eq!(err_code(&response), "denied");
    assert_eq!(err_message(&response), "denied: not that way");
    assert_eq!(proxy.requests().len(), 1);
}

#[tokio::test]
async fn an_ask_policy_gates_allowlisted_fetches_too() {
    let server = serve_http(b"vetted".to_vec()).await;
    let mut spec = create_spec("cautious");
    spec.policies = Some(Policies {
        approval: Some(ApprovalPolicy {
            block_s: 1000,
            on_timeout: ApprovalTimeout::Deny,
            ops: BTreeMap::from([("fetch".to_owned(), ApprovalMode::Ask)]),
        }),
        ..Policies::default()
    });
    let rig = rig(&[long_turn()]);
    let (sid, socket, token) = rig.start(spec).await;

    let url = format!("http://127.0.0.1:{}/vetted", server.port);
    let fetch = tokio::spawn(call(socket, request("fetch", &token, json!({"url": url}))));
    let events = wait_until(&rig.store, &sid, |e| !approval_requests(e).is_empty()).await;
    let approval = approval_requests(&events).pop().unwrap();
    assert_eq!(approval.op, "fetch");

    rig.harness
        .answer_approval(&approval.approval_id, true, None)
        .unwrap();
    let response = fetch.await.unwrap();
    assert!(is_ok(&response), "got {response}");
    assert_eq!(response["data"]["body"], "vetted");
}

#[tokio::test]
async fn a_redirect_comes_back_unfollowed() {
    let target = serve_http(b"leaked".to_vec()).await;
    // localhost resolves locally but is outside the allowlist; following
    // the redirect would reach it without a check.
    let redirect = serve_raw(
        format!(
            "HTTP/1.1 302 Found\r\nlocation: http://localhost:{}/\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
            target.port
        )
        .into_bytes(),
    )
    .await;
    let rig = rig(&[long_turn()]);
    let (_, socket, token) = rig.start(create_spec("redirected")).await;

    let url = format!("http://127.0.0.1:{}/", redirect.port);
    let response = call(socket, request("fetch", &token, json!({"url": url}))).await;
    assert!(is_ok(&response), "got {response}");
    assert_eq!(response["data"]["status"], 302);
    assert!(
        response["data"]["headers"]["location"]
            .as_str()
            .unwrap()
            .starts_with("http://localhost:")
    );
    assert!(target.requests().is_empty());
}

#[tokio::test]
async fn a_stalled_server_times_the_fetch_out() {
    let tarpit = serve_tarpit().await;
    let rig = rig_with(
        &[long_turn()],
        HarnessConfig {
            block_unit: BLOCK_UNIT,
            fetch_timeout: Duration::from_millis(200),
            ..HarnessConfig::default()
        },
    );
    let (_, socket, token) = rig.start(create_spec("stuck")).await;

    let url = format!("http://127.0.0.1:{}/", tarpit.port);
    let response = call(socket, request("fetch", &token, json!({"url": url}))).await;
    assert_eq!(err_code(&response), "internal");
    assert!(
        err_message(&response).starts_with("fetch failed:"),
        "got {response}"
    );
}

#[tokio::test]
async fn an_egress_extra_entry_with_a_port_or_scheme_is_rejected() {
    let rig = rig(&[]);
    let mut spec = create_spec("widened");
    spec.egress_extra = Some(vec!["internal.example:8443".to_owned()]);
    let err = rig.manager.create_session(spec).await.unwrap_err();
    assert!(
        matches!(err, SessionError::InvalidEgress { .. }),
        "got {err:?}"
    );
    assert!(err.to_string().contains("carries a port"), "got {err}");

    let mut spec = create_spec("schemed");
    spec.egress_extra = Some(vec!["https://internal.example".to_owned()]);
    let err = rig.manager.create_session(spec).await.unwrap_err();
    assert!(
        matches!(err, SessionError::InvalidEgress { .. }),
        "got {err:?}"
    );
    assert!(
        err.to_string().contains("carries a scheme or path"),
        "got {err}"
    );
}

#[tokio::test]
async fn a_detached_fetch_injects_a_capped_body() {
    let server = serve_http(vec![b'x'; FETCH_INJECT_CAP + 4096]).await;
    let mut spec = create_spec("detached fetch");
    spec.policies = Some(Policies {
        approval: Some(ApprovalPolicy {
            block_s: 2,
            on_timeout: ApprovalTimeout::Wait,
            ops: BTreeMap::from([("fetch".to_owned(), ApprovalMode::Ask)]),
        }),
        ..Policies::default()
    });
    let rig = rig(&[
        lines(&[sleep_line(500), final_line("asked"), EXIT_OK.to_owned()]),
        lines(&[final_line("resumed"), EXIT_OK.to_owned()]),
    ]);
    let (sid, socket, token) = rig.start(spec).await;

    let url = format!("http://127.0.0.1:{}/big", server.port);
    let response = call(socket, request("fetch", &token, json!({"url": url}))).await;
    assert!(is_ok(&response), "got {response}");
    let id = response["detached"].as_str().unwrap().to_owned();

    wait_state(&rig.store, &sid, SessionState::Suspended).await;
    rig.harness.answer_approval(&id, true, None).unwrap();

    wait_until(&rig.store, &sid, |_| rig.engine.specs().len() == 2).await;
    let prompt = rig.engine.specs()[1].prompt.clone();
    assert!(prompt.contains("fetch completed"), "got {prompt:.120}");
    assert!(
        prompt.contains("body truncated for injection: status 200,"),
        "no truncation note"
    );
    assert!(
        prompt.len() < FETCH_INJECT_CAP + 4096,
        "injected {} bytes",
        prompt.len()
    );
}
