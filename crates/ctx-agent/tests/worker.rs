//! The `worker` subcommand, driven over its pipes the way a supervisor
//! drives it, on a session created through the store, against the fake
//! provider.

use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, ExitStatus, Stdio};
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::{Duration, Instant};

use ctx_agent::config::{CacheTtl, Compaction, Limits, Retry};
use ctx_agent::internal::{self, Init, InitConfig, ResolvedProvider};
use ctx_agent::protocol::{
    CallbackTool, Capabilities, Dialect, Effort, Frame as WireFrame, InlineProvider, Origin,
    Secret, SessionState, Stop, Thinking, Usage,
};
use ctx_agent::store::{
    AssistantRecord, InputPart, Item, Meta, Native, NeutralPart, NewProvider, NewSession,
    QueuedInput, StateDir, StateRecord, StoredPart, StoredSystem, StoredSystemMode, SupervisorLock,
    SupervisorMode, ToolResultRecord, Totals, UserRecord, WorkerSession, read_history,
};
use nix::sys::signal::{Signal, kill};
use nix::unistd::Pid;
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use rustls::{ServerConfig, ServerConnection, StreamOwned};
use serde_json::{Value, json};
use tempfile::TempDir;

#[path = "../src/provider/fake.rs"]
#[expect(
    dead_code,
    reason = "these tests use the Anthropic and Chat parts of the fake provider"
)]
mod fake;

#[path = "worker/callback.rs"]
mod callback;

#[path = "worker/subagent.rs"]
mod subagent;

use fake::{
    Block, FakeProvider, Frame, Reply, Tokens, anthropic_error, anthropic_stream, chat_stream,
    responses_stream,
};

const WAIT: Duration = Duration::from_secs(10);
/// Token counts every scripted step reports.
const TOKENS: Tokens = Tokens {
    input: 10,
    output: 4,
    cache_read: 0,
    cache_write: 0,
    reasoning: 0,
};
/// A pause no test outlasts.
const LONG: Duration = Duration::from_mins(1);
/// The tools a root session with subagents offers, in send order.
const TOOL_NAMES: [&str; 8] = [
    "read",
    "write",
    "edit",
    "shell",
    "agent_spawn",
    "agent_status",
    "agent_send",
    "agent_cancel",
];

/// A state directory with one session in it.
struct Setup {
    tmp: TempDir,
    lock: Option<SupervisorLock>,
    state: StateDir,
    sid: String,
}

fn setup(input: Option<&str>) -> Setup {
    setup_with("fake-model", input)
}

/// A session on `model` whose pending input is `input`.
fn setup_with(model: &str, input: Option<&str>) -> Setup {
    setup_at(model, None, input)
}

/// A session on `model` at `effort` whose pending input is `input`.
fn setup_at(model: &str, effort: Option<Effort>, input: Option<&str>) -> Setup {
    setup_on(NewProvider::Profile("fake".into()), model, effort, input)
}

/// A session bound to `provider` and `model` at `effort` whose pending
/// input is `input`.
fn setup_on(
    provider: NewProvider,
    model: &str,
    effort: Option<Effort>,
    input: Option<&str>,
) -> Setup {
    setup_with_tools(provider, model, effort, input, Vec::new())
}

/// [`setup_on`] with the callback tools `tools`.
fn setup_with_tools(
    provider: NewProvider,
    model: &str,
    effort: Option<Effort>,
    input: Option<&str>,
    tools: Vec<CallbackTool>,
) -> Setup {
    setup_in(
        tempfile::tempdir().expect("temp dir"),
        provider,
        model,
        effort,
        input,
        tools,
        None,
    )
}

fn setup_in(
    tmp: TempDir,
    provider: NewProvider,
    model: &str,
    effort: Option<Effort>,
    input: Option<&str>,
    tools: Vec<CallbackTool>,
    initial: Option<(String, ctx_agent::store::Told)>,
) -> Setup {
    let (context, initial_told) = initial.unwrap_or_else(|| {
        (
            "<environment>\n</environment>".into(),
            ctx_agent::store::Told::default(),
        )
    });
    let state = StateDir::new(tmp.path().join("state"));
    let lock = SupervisorLock::acquire(state.clone(), SupervisorMode::Stdio).expect("state lock");
    let created = lock
        .create_session(NewSession {
            initial_told,
            initial_listener: ctx_agent::store::ListenerState::default(),
            parent: None,
            root: None,
            depth: 0,
            cwd: tmp.path().to_owned(),
            provider,
            model: model.into(),
            effort,
            system: StoredSystem {
                mode: StoredSystemMode::Default,
                text: None,
            },
            compaction: true,
            subagents: true,
            tools,
            title: None,
            context,
            input: input.map(|text| vec![InputPart::Text(text.into())]),
        })
        .expect("session is created");
    let sid = created.summary.session().to_owned();
    Setup {
        tmp,
        lock: Some(lock),
        state,
        sid,
    }
}

impl Setup {
    fn records(&self) -> Vec<Value> {
        let path = self
            .state
            .session(&self.sid)
            .expect("session id")
            .join("transcript.jsonl");
        fs::read_to_string(path)
            .expect("transcript reads")
            .lines()
            .map(|line| serde_json::from_str(line).expect("every line is JSON"))
            .collect()
    }

    fn records_of(&self, kind: &str) -> Vec<Value> {
        self.records()
            .into_iter()
            .filter(|r| r["k"] == kind)
            .collect()
    }

    fn last_state_or_none(&self) -> Option<Value> {
        self.records().into_iter().rev().find(|r| r["k"] == "state")
    }

    fn last_state(&self) -> Value {
        self.last_state_or_none().expect("a state record")
    }

    fn dir(&self) -> PathBuf {
        self.state.session(&self.sid).expect("session id")
    }

    /// The ids of the entries of `credentials.json`.
    fn credential_ids(&self) -> Vec<String> {
        let text = fs::read(self.dir().join("credentials.json")).expect("credentials");
        let entries: Value = serde_json::from_slice(&text).expect("JSON");
        entries
            .as_object()
            .expect("an object")
            .keys()
            .cloned()
            .collect()
    }
}

/// The `fake` profile on the Anthropic dialect at `base_url`.
fn profile(base_url: &str) -> ResolvedProvider {
    ResolvedProvider {
        name: "fake".into(),
        provider: InlineProvider {
            dialect: Dialect::Anthropic,
            base_url: base_url.into(),
            allow_http: false,
            api_key: None,
            auth: None,
            headers: BTreeMap::new(),
            default_model: Some("fake-model".into()),
            capabilities: None,
            models: BTreeMap::new(),
        },
    }
}

/// A profile no request reaches.
fn unreached() -> ResolvedProvider {
    profile("http://127.0.0.1:9")
}

fn limits() -> Limits {
    Limits {
        max_store_bytes: Some(8 << 20),
        ..Limits::default()
    }
}

fn init_frame(
    setup: &Setup,
    provider: Option<ResolvedProvider>,
    provider_error: Option<&str>,
    limits: Limits,
) -> Value {
    let init = Init {
        config_dir: setup.tmp.path().join("config"),
        config_path: None,
        listener: None,
        proto: 1,
        session: setup.sid.clone(),
        provider,
        provider_error: provider_error.map(str::to_owned),
        limits,
        config: InitConfig {
            compaction: Compaction::default(),
            retry: Retry::default(),
            show_reasoning: true,
            cache_ttl: CacheTtl::FiveMinutes,
        },
        resume: false,
        resume_provider: None,
        resume_provider_error: None,
    };
    let frame = internal::request("w0", &init).expect("init encodes");
    serde_json::to_value(WireFrame::Req(frame)).expect("frame encodes")
}

/// `internal.init` for `fake`.
fn init_for(setup: &Setup, fake: &FakeProvider) -> Value {
    init_frame(setup, Some(profile(&fake.base_url())), None, limits())
}

/// `internal.init` for `provider` with `retry` as the retry settings.
fn init_retry(setup: &Setup, provider: ResolvedProvider, retry: &Retry) -> Value {
    let mut frame = init_frame(setup, Some(provider), None, limits());
    frame["data"]["config"]["retry"] = serde_json::to_value(retry).expect("retry encodes");
    frame
}

/// One step that answers `text`.
fn text(text: &str) -> Reply {
    Reply::sse(anthropic_stream(
        &[Block::text(&[text])],
        "end_turn",
        TOKENS,
    ))
}

/// A step that sends `"working"`, stays quiet for `pause`, then sends
/// `" more"` and ends.
fn held(pause: Duration) -> Reply {
    let mut frames = anthropic_stream(&[Block::text(&["working", " more"])], "end_turn", TOKENS);
    frames.insert(4, Frame::pause(pause));
    Reply::sse(frames)
}

/// The usage every scripted step reports, as events and records carry it.
fn step_usage() -> Value {
    json!({"input_tokens": 10, "output_tokens": 4, "cache_read_tokens": 0, "cache_write_tokens": 0})
}

/// A running process and the frames it writes.
struct Worker {
    child: Child,
    stdin: Option<ChildStdin>,
    frames: Receiver<Value>,
}

fn spawn(setup: &Setup) -> Worker {
    spawn_with(setup, |_| {})
}

fn spawn_with(setup: &Setup, configure: impl FnOnce(&mut Command)) -> Worker {
    let mut command = Command::new(env!("CARGO_BIN_EXE_ctx-agent"));
    command
        .arg("worker")
        .arg("--state-dir")
        .arg(setup.state.path())
        .args(["--session", &setup.sid, "--log-level", "debug"]);
    configure(&mut command);
    piped(command)
}

fn piped(mut command: Command) -> Worker {
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("process starts");
    let stdout = child.stdout.take().expect("stdout is piped");
    let (tx, frames) = mpsc::channel();
    thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            let Ok(line) = line else {
                return;
            };
            let frame: Value = serde_json::from_str(&line).expect("the worker writes JSON lines");
            if tx.send(frame).is_err() {
                return;
            }
        }
    });
    Worker {
        stdin: child.stdin.take(),
        child,
        frames,
    }
}

fn is_res(id: &str) -> impl Fn(&Value) -> bool + '_ {
    move |frame| frame["kind"] == "res" && frame["id"] == id
}

fn is_event(wire_type: &str) -> impl Fn(&Value) -> bool + '_ {
    move |frame| frame["kind"] == "event" && frame["type"] == wire_type
}

fn is_slot_request(frame: &Value) -> bool {
    frame["kind"] == "req" && frame["type"] == "internal.slot"
}

fn has_type(frames: &[Value], wire_type: &str) -> bool {
    frames.iter().any(|f| f["type"] == wire_type)
}

impl Worker {
    fn send(&mut self, frame: &Value) {
        let stdin = self.stdin.as_mut().expect("stdin is open");
        writeln!(stdin, "{frame}").expect("worker reads");
    }

    fn request(&mut self, id: &str, wire_type: &str, data: &Value) {
        self.send(&json!({"v": 1, "kind": "req", "id": id, "type": wire_type, "data": data}));
    }

    /// Reads frames until one matches; returns it and the frames before it.
    fn until(&mut self, what: &str, matches: impl Fn(&Value) -> bool) -> (Value, Vec<Value>) {
        self.until_within(WAIT, what, matches)
    }

    /// [`Worker::until`] with `wait` in place of [`WAIT`].
    fn until_within(
        &mut self,
        wait: Duration,
        what: &str,
        matches: impl Fn(&Value) -> bool,
    ) -> (Value, Vec<Value>) {
        let deadline = Instant::now() + wait;
        let mut before = Vec::new();
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            let frame = self
                .frames
                .recv_timeout(left)
                .unwrap_or_else(|_| unreachable!("no {what} within {wait:?}; read {before:#?}"));
            if matches(&frame) {
                return (frame, before);
            }
            before.push(frame);
        }
    }

    /// The data of the response to request `id`, which must be ok.
    fn ok(&mut self, id: &str) -> Value {
        let (res, _) = self.until(id, is_res(id));
        assert_eq!(res["ok"], true, "{res}");
        res.get("data").cloned().unwrap_or(Value::Null)
    }

    /// Sends `internal.init` and waits for its answer.
    fn init(&mut self, frame: &Value) {
        self.send(frame);
        self.ok("w0");
    }

    /// Reads frames until the report that makes the worker idle: no turn,
    /// nothing pending, and `grants` grants covered.
    fn idle(&mut self, grants: u64) {
        self.until("the idle report", |f| {
            is_event("internal.state")(f)
                && matches!(
                    f["data"]["state"].as_str(),
                    Some("created" | "completed" | "failed")
                )
                && f["data"]["queued"] == 0
                && f["data"]["grants"] == grants
        });
    }

    /// Waits for the first text delta: the step is streaming.
    fn streaming(&mut self) -> Value {
        let (delta, _) = self.until("a text delta", |f| {
            is_event("agent.text")(f) && f["data"].get("final").is_none()
        });
        delta
    }

    /// Answers the next `internal.slot` with ok.
    fn grant_slot(&mut self) {
        let (slot, _) = self.until("a slot request", is_slot_request);
        self.grant(&slot);
    }

    /// Answers the `internal.slot` request `slot` with ok.
    fn grant(&mut self, slot: &Value) {
        let id = slot["id"].as_str().expect("slot id");
        self.send(&json!({"v": 1, "kind": "res", "id": id, "ok": true}));
    }

    /// The worker's threads named `provider`: its running attempts.
    fn attempt_threads(&self) -> usize {
        self.named_threads("provider")
    }

    fn named_threads(&self, name: &str) -> usize {
        let tasks = format!("/proc/{}/task", self.child.id());
        fs::read_dir(tasks).map_or(0, |entries| {
            entries
                .filter_map(Result::ok)
                .filter(|task| {
                    fs::read_to_string(task.path().join("comm"))
                        .is_ok_and(|comm| comm.trim() == name)
                })
                .count()
        })
    }

    fn kill(&mut self) {
        let pid = Pid::from_raw(self.child.id().try_into().expect("pid"));
        kill(pid, Signal::SIGKILL).expect("kill the worker");
        let _ = self.wait_exit();
    }

    fn wait_exit(&mut self) -> ExitStatus {
        let deadline = Instant::now() + WAIT;
        loop {
            if let Some(status) = self.child.try_wait().expect("try_wait") {
                return status;
            }
            assert!(Instant::now() < deadline, "the worker did not exit");
            thread::sleep(Duration::from_millis(20));
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn zero_usage() -> Value {
    serde_json::to_value(Usage::default()).expect("usage encodes")
}

/// The text of every text part of `item`.
fn item_text(item: &Value) -> String {
    item["parts"]
        .as_array()
        .or_else(|| item["content"].as_array())
        .into_iter()
        .flatten()
        .filter(|p| p["type"] == "text")
        .filter_map(|p| p["text"].as_str())
        .collect()
}

#[test]
fn init_runs_the_pending_input_then_goes_idle() {
    let setup = setup(Some("hi"));
    let fake = FakeProvider::start([text("hello")]);
    let mut worker = spawn(&setup);
    worker.init(&init_for(&setup, &fake));
    let (state, _) = worker.until("the first report", is_event("internal.state"));
    assert_eq!(state["data"]["grants"], 0);
    assert_eq!(state["data"]["queued"], 1);
    assert_eq!(state["data"]["state"], "created");
    let (started, before) = worker.until("turn start", is_event("turn.started"));
    assert!(has_type(&before, "session.state"));
    assert_eq!(
        started["data"],
        json!({"agent_id": setup.sid, "turn": 1, "cause": "input", "inputs": [2]})
    );
    let (added, _) = worker.until("the user item", is_event("item.added"));
    assert_eq!(
        added["data"]["item"]["content"],
        json!([{"type": "text", "text": "hi"}])
    );
    let (delta, _) = worker.until("the delta", is_event("agent.text"));
    assert_eq!(
        delta["data"],
        json!({"agent_id": setup.sid, "text": "hello"})
    );
    let (last, _) = worker.until("the final text", is_event("agent.text"));
    assert_eq!(
        last["data"],
        json!({"agent_id": setup.sid, "text": "hello", "final": true})
    );
    let (report, _) = worker.until("the assistant item report", is_event("internal.state"));
    assert_eq!(report["data"]["last_item"], 3);
    let (added, _) = worker.until("the assistant item", is_event("item.added"));
    assert_eq!(added["data"]["item"]["kind"], "assistant");
    assert_eq!(added["data"]["item"]["stop"], "end");
    assert_eq!(item_text(&added["data"]["item"]), "hello");
    let (usage, before) = worker.until("the step usage", is_event("usage"));
    assert!(before.is_empty(), "{before:#?}");
    let mut expected = step_usage();
    for (name, value) in [
        ("agent_id", json!(setup.sid)),
        ("provider", json!("fake")),
        ("model", json!("fake-model")),
        ("estimated", json!(false)),
    ] {
        expected[name] = value;
    }
    assert_eq!(usage["data"], expected);
    let (context, before) = worker.until("the context usage", is_event("context.usage"));
    assert!(before.is_empty(), "{before:#?}");
    assert_eq!(context["data"]["tokens"], 14);
    assert_eq!(context["data"]["window"], 128_000);
    assert_eq!(context["data"]["estimated"], false);
    let (state, _) = worker.until("the end report", |f| {
        is_event("internal.state")(f) && f["data"]["state"] == "completed"
    });
    assert_eq!(state["data"]["grants"], 1);
    assert_eq!(state["data"]["queued"], 0);
    assert_eq!(state["data"]["totals"]["turns"], 1);
    assert_eq!(state["data"]["context"]["tokens"], 14);
    let (finished, _) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["status"], "completed");
    assert_eq!(finished["data"]["stop"], "end");
    assert_eq!(finished["data"]["usage"], step_usage());

    let records = setup.records();
    let kinds: Vec<_> = records.iter().map(|r| r["k"].as_str()).collect();
    assert_eq!(
        kinds,
        [
            Some("header"),
            Some("user"),
            Some("queued"),
            Some("state"),
            Some("user"),
            Some("assistant"),
            Some("state")
        ]
    );
    assert_eq!(records[3]["state"], "running");
    assert_eq!(records[3]["totals"]["turns"], 1);
    assert_eq!(records[4]["q"], json!([1]));
    assert_eq!(records[5]["step"], 1);
    assert_eq!(records[5]["dialect"], "anthropic");
    assert_eq!(records[6]["status"], "completed");
    assert_eq!(records[6]["usage"], step_usage());

    let sent = fake.requests()[0].json();
    assert_eq!(sent["model"], "fake-model");
    assert_eq!(sent["stream"], true);
    let system = sent["system"][0]["text"].as_str().unwrap_or_default();
    assert!(system.starts_with("You are ctx-agent"), "{system}");
    assert_eq!(
        sent["messages"],
        json!([
            {"role": "user", "content": [{"type": "text", "text": "<environment>\n</environment>"}]},
            {"role": "user", "content": [{"type": "text", "text": "hi"}]}
        ])
    );

    worker.request("w1", "internal.shutdown", &json!({"reason": "idle"}));
    worker.ok("w1");
    assert!(worker.wait_exit().success());
}

#[test]
fn agent_model_reports_the_binding_after_queued_switches() {
    let setup = setup(None);
    let sid = setup.sid.clone();
    let mut worker = spawn(&setup);
    worker.init(&init_frame(&setup, Some(unreached()), None, limits()));
    worker.idle(1);
    worker.request(
        "w1",
        "session.send",
        &json!({"session": sid, "text": "a", "model": "other-model"}),
    );
    assert_eq!(worker.ok("w1"), json!({"queued": true, "position": 1}));
    worker.until("the first switch", is_event("agent.model"));
    worker.request(
        "w2",
        "session.send",
        &json!({"session": sid, "text": "b", "effort": "high"}),
    );
    assert_eq!(worker.ok("w2"), json!({"queued": true, "position": 2}));
    let (model, _) = worker.until("the second switch", is_event("agent.model"));
    assert_eq!(model["data"]["model"], "other-model");
    assert_eq!(model["data"]["effort"], "high");
    assert_eq!(model["data"]["provider"], "fake");
}

#[test]
fn a_granted_send_runs_now_and_one_without_a_grant_asks_for_a_slot() {
    let setup = setup(None);
    let sid = setup.sid.clone();
    let fake = FakeProvider::start([text("one"), text("two")]);
    let mut worker = spawn(&setup);
    worker.init(&init_for(&setup, &fake));
    worker.idle(1);

    worker.request(
        "w1",
        "session.send",
        &json!({"session": sid, "text": "a", "grant": true}),
    );
    assert_eq!(worker.ok("w1"), json!({"queued": false}));
    worker.until("the report of two grants", |f| {
        is_event("internal.state")(f)
            && f["data"]["grants"] == 2
            && f["data"]["state"] == "completed"
    });
    worker.until("turn end", is_event("turn.finished"));

    worker.request("w2", "session.send", &json!({"session": sid, "text": "b"}));
    assert_eq!(worker.ok("w2"), json!({"queued": true, "position": 1}));
    let (slot, before) = worker.until("a slot request", is_slot_request);
    assert_eq!(slot["data"], json!({"cause": "input"}));
    assert!(!has_type(&before, "turn.started"));
    worker.grant(&slot);
    let (started, _) = worker.until("turn start", is_event("turn.started"));
    assert_eq!(started["data"]["turn"], 2);
    worker.until("the report of three grants", |f| {
        is_event("internal.state")(f)
            && f["data"]["grants"] == 3
            && f["data"]["state"] == "completed"
    });

    worker.request(
        "w3",
        "session.update",
        &json!({"session": sid, "title": "Two turns"}),
    );
    let (res, before) = worker.until("the update answer", is_res("w3"));
    assert_eq!(res["ok"], true);
    let state = before
        .iter()
        .find(|f| f["type"] == "internal.state" && f["data"]["title"] == "Two turns")
        .expect("a report after the meta record");
    assert_eq!(state["data"]["title"], "Two turns");
    worker.request("w5", "internal.shutdown", &json!({"reason": "idle"}));
    worker.ok("w5");
    assert!(worker.wait_exit().success());
    let users: Vec<Value> = setup
        .records_of("user")
        .into_iter()
        .filter(|r| r["origin"] == "client")
        .collect();
    assert_eq!(users.len(), 2);
    assert!(users[0].get("q").is_none());
    assert_eq!(users[1]["q"], json!([1]));
    let second = fake.requests()[1].json();
    let roles: Vec<&str> = second["messages"]
        .as_array()
        .expect("messages")
        .iter()
        .filter_map(|m| m["role"].as_str())
        .collect();
    assert_eq!(roles, ["user", "user", "assistant", "user"]);
}

#[test]
fn interrupt_ends_the_turn_and_a_grant_during_it_lapses() {
    let setup = setup(Some("go"));
    let sid = setup.sid.clone();
    let fake = FakeProvider::start([held(LONG), held(LONG)]);
    let mut worker = spawn(&setup);
    worker.init(&init_for(&setup, &fake));
    worker.streaming();

    worker.request(
        "w1",
        "session.send",
        &json!({"session": sid, "text": "more", "grant": true}),
    );
    assert_eq!(worker.ok("w1"), json!({"queued": true, "position": 1}));
    worker.until("the lapsed grant", |f| {
        is_event("internal.state")(f) && f["data"]["grants"] == 2 && f["data"]["state"] == "running"
    });
    worker.request("w2", "session.attach", &json!({"session": sid}));
    let snapshot = worker.ok("w2");
    assert_eq!(snapshot["state"], "running");
    assert_eq!(snapshot["seq"], 0);
    assert_eq!(snapshot["queued"], 1);
    assert_eq!(snapshot["context"], Value::Null);
    assert_eq!(
        snapshot["inflight"],
        json!({"step": 1, "text": "working", "reasoning": "", "text_omitted": 0,
               "reasoning_omitted": 0, "tools": []})
    );
    assert_eq!(snapshot["pending"], json!([]));

    worker.request("w3", "session.interrupt", &json!({"session": sid}));
    let (res, before) = worker.until("the interrupt answer", is_res("w3"));
    assert_eq!(res["ok"], true);
    assert!(has_type(&before, "turn.interrupted"));
    let finished = before
        .iter()
        .find(|f| f["type"] == "turn.finished")
        .expect("turn end");
    assert_eq!(finished["data"]["status"], "interrupted");
    assert!(finished["data"].get("stop").is_none());
    assert!(before.iter().any(|f| f["type"] == "session.state"
        && f["data"] == json!({"state": "completed", "reason": "interrupted"})));
    let slot = before
        .iter()
        .find(|f| f["type"] == "internal.slot")
        .expect("the pending input asks for a slot");
    let last = setup.last_state();
    assert_eq!(last["state"], "completed");
    assert_eq!(last["reason"], "interrupted");
    assert_eq!(last["status"], "interrupted");
    assert!(setup.records_of("assistant").is_empty());

    worker.grant(slot);
    worker.streaming();
    worker.request("w4", "internal.shutdown", &json!({"reason": "stop"}));
    worker.ok("w4");
    assert!(worker.wait_exit().success());
    let last = setup.last_state();
    assert_eq!(last["state"], "running");
    assert_eq!(last["turn"], 2);
}

#[test]
fn end_records_killed_and_exits() {
    let setup = setup(Some("go"));
    let sid = setup.sid.clone();
    let fake = FakeProvider::start([held(LONG)]);
    let mut worker = spawn(&setup);
    worker.init(&init_for(&setup, &fake));
    worker.streaming();
    worker.request("w1", "session.end", &json!({"session": sid}));
    let (res, before) = worker.until("the end answer", is_res("w1"));
    assert_eq!(res["ok"], true);
    let types: Vec<_> = before
        .iter()
        .filter(|f| f["kind"] == "event" && !f["type"].as_str().is_some_and(internal::is_internal))
        .map(|f| f["type"].as_str())
        .collect();
    assert_eq!(
        types,
        [
            Some("turn.interrupted"),
            Some("turn.finished"),
            Some("session.state")
        ]
    );
    assert!(worker.wait_exit().success());
    let last = setup.last_state();
    assert_eq!(last["state"], "killed");
    assert_eq!(last["status"], "interrupted");
}

#[test]
fn stdin_end_leaves_the_turn_open() {
    let setup = setup(Some("go"));
    let fake = FakeProvider::start([held(LONG)]);
    let mut worker = spawn(&setup);
    worker.init(&init_for(&setup, &fake));
    worker.streaming();
    drop(worker.stdin.take());
    assert!(worker.wait_exit().success());
    assert_eq!(setup.last_state()["state"], "running");
}

#[test]
fn a_start_closes_an_open_turn() {
    let setup = setup(None);
    append_state(&setup, state_record(SessionState::Running, 1));
    let mut worker = spawn(&setup);
    worker.init(&init_frame(&setup, Some(unreached()), None, limits()));
    let (finished, _) = worker.until("the closed turn", is_event("turn.finished"));
    assert_eq!(finished["data"]["turn"], 1);
    assert_eq!(finished["data"]["status"], "interrupted");
    assert_eq!(finished["data"]["usage"], zero_usage());
    let (state, _) = worker.until("the state", is_event("session.state"));
    assert_eq!(
        state["data"],
        json!({"state": "completed", "reason": "interrupted"})
    );
    let last = setup.last_state();
    assert_eq!(last["state"], "completed");
    assert_eq!(last["status"], "interrupted");
    assert_eq!(last["turn"], 1);
    assert!(last.get("usage").is_none());
}

#[test]
fn an_unresolved_profile_fails_the_turn() {
    let setup = setup(Some("go"));
    let mut worker = spawn(&setup);
    let message = "profile fake: environment variable FAKE_KEY is not set";
    worker.init(&init_frame(&setup, None, Some(message), limits()));
    let (finished, before) = worker.until("turn end", is_event("turn.finished"));
    assert!(has_type(&before, "item.added"));
    assert_eq!(finished["data"]["status"], "failed");
    assert_eq!(
        finished["data"]["error"],
        json!({"kind": "provider_unavailable", "message": message})
    );
    let (state, _) = worker.until("the state", |f| {
        is_event("session.state")(f) && f["data"]["state"] == "failed"
    });
    assert_eq!(state["data"]["reason"], "provider_unavailable");
}

#[test]
fn a_binding_that_fails_the_capability_checks_fails_the_turn() {
    let setup = setup(Some("go"));
    let mut worker = spawn(&setup);
    let mut narrow = unreached();
    narrow.provider.models = BTreeMap::from([(
        "fake-*".to_owned(),
        Capabilities {
            window: Some(8192),
            ..Capabilities::default()
        },
    )]);
    worker.init(&init_frame(&setup, Some(narrow), None, limits()));
    let (finished, _) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["status"], "failed");
    assert_eq!(
        finished["data"]["error"],
        json!({
            "kind": "provider_unavailable",
            "message": "model fake-model: window 8192 must be greater than max_tokens 8192 + 8192"
        })
    );
}

#[test]
fn client_sends_over_the_queue_cap_are_refused() {
    let setup = setup(Some("go"));
    let sid = setup.sid.clone();
    let fake = FakeProvider::start([held(LONG)]);
    let mut worker = spawn(&setup);
    let limits = Limits {
        max_queued_inputs: 1,
        ..limits()
    };
    worker.init(&init_frame(
        &setup,
        Some(profile(&fake.base_url())),
        None,
        limits,
    ));
    worker.streaming();
    worker.request("w1", "session.send", &json!({"session": sid, "text": "a"}));
    assert_eq!(worker.ok("w1"), json!({"queued": true, "position": 1}));
    worker.request("w2", "session.send", &json!({"session": sid, "text": "b"}));
    let (res, _) = worker.until("the refusal", is_res("w2"));
    assert_eq!(res["error"]["code"], "denied");
    assert_eq!(res["error"]["reason"], "at_capacity");
    worker.request("w3", "internal.shutdown", &json!({"reason": "stop"}));
    worker.ok("w3");
    assert!(worker.wait_exit().success());
}

#[test]
fn a_refused_interrupt_leaves_the_turn_to_complete() {
    let setup = setup(Some("go"));
    let fake = FakeProvider::start([held(Duration::from_secs(1))]);
    let mut worker = spawn(&setup);
    worker.init(&init_for(&setup, &fake));
    worker.streaming();
    worker.request("w1", "session.interrupt", &json!({}));
    let (res, _) = worker.until("the invalid interrupt", is_res("w1"));
    assert_eq!(res["error"]["code"], "invalid");
    let (finished, _) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["status"], "completed");
    assert_eq!(setup.last_state()["status"], "completed");
    let assistant = &setup.records_of("assistant")[0];
    assert_eq!(item_text(assistant), "working more");
}

#[test]
fn interrupts_around_a_send_leave_the_next_turn_to_complete() {
    let setup = setup(Some("go"));
    let sid = setup.sid.clone();
    let fake = FakeProvider::start([held(Duration::from_secs(1)), text("two")]);
    let mut worker = spawn(&setup);
    worker.init(&init_for(&setup, &fake));
    worker.streaming();
    worker.request("w1", "session.interrupt", &json!({"session": sid}));
    worker.request(
        "w2",
        "session.send",
        &json!({"session": sid, "text": "next"}),
    );
    worker.request("w3", "session.interrupt", &json!({"session": sid}));
    let (_, before) = worker.until("the first interrupt", is_res("w1"));
    let finished = before
        .iter()
        .find(|f| f["type"] == "turn.finished")
        .expect("turn 1 end");
    assert_eq!(finished["data"]["status"], "interrupted");
    assert_eq!(worker.ok("w2"), json!({"queued": true, "position": 1}));
    let (slot, _) = worker.until("a slot request", is_slot_request);
    worker.ok("w3");
    worker.grant(&slot);
    let (started, _) = worker.until("turn 2 start", is_event("turn.started"));
    assert_eq!(started["data"]["turn"], 2);
    let (finished, _) = worker.until("turn 2 end", is_event("turn.finished"));
    assert_eq!(finished["data"]["turn"], 2);
    assert_eq!(finished["data"]["status"], "completed");
}

#[test]
fn a_malformed_resolved_profile_fails_the_send_and_its_grant_lapses() {
    let setup = setup(None);
    let sid = setup.sid.clone();
    let mut worker = spawn(&setup);
    worker.init(&init_frame(&setup, Some(unreached()), None, limits()));
    worker.idle(1);
    worker.request(
        "w1",
        "session.send",
        &json!({"session": sid, "text": "a", "grant": true, "resolved": {"name": "x"}}),
    );
    let (res, _) = worker.until("the refusal", is_res("w1"));
    assert_eq!(res["error"]["code"], "internal");
    worker.idle(2);
    assert_eq!(setup.last_state_or_none(), None);
}

/// Reads up to the report that shows the turn running with `grants`
/// settled. Fails if an earlier report already covered `grants` in a state
/// other than running, since the supervisor frees the slot on such a
/// report.
fn running_without_release(worker: &mut Worker, grants: u64) {
    let (_, before) = worker.until("the running report", |f| {
        is_event("internal.state")(f)
            && f["data"]["state"] == "running"
            && f["data"]["grants"] == grants
    });
    for frame in &before {
        if is_event("internal.state")(frame) {
            assert!(
                frame["data"]["state"] == "running" || frame["data"]["grants"] != grants,
                "a report released the slot before the turn ran: {frame}"
            );
        }
    }
}

#[test]
fn the_init_grant_settles_at_running_after_closing_an_open_turn() {
    let setup = setup(Some("go"));
    append_state(&setup, state_record(SessionState::Running, 1));
    let fake = FakeProvider::start([text("ok")]);
    let mut worker = spawn(&setup);
    worker.init(&init_for(&setup, &fake));
    running_without_release(&mut worker, 1);
    let (finished, _) = worker.until("turn 2 end", |f| {
        is_event("turn.finished")(f) && f["data"]["turn"] == 2
    });
    assert_eq!(finished["data"]["status"], "completed");
}

#[test]
fn a_granted_send_that_switches_model_settles_at_running() {
    let setup = setup(None);
    let sid = setup.sid.clone();
    let fake = FakeProvider::start([text("ok")]);
    let mut worker = spawn(&setup);
    worker.init(&init_for(&setup, &fake));
    worker.idle(1);
    worker.request(
        "w1",
        "session.send",
        &json!({"session": sid, "text": "a", "model": "other-model", "grant": true}),
    );
    running_without_release(&mut worker, 2);
    assert_eq!(worker.ok("w1"), json!({"queued": false}));
    worker.idle(2);
    assert!(
        setup
            .records()
            .iter()
            .any(|r| r["k"] == "config" && r["model"] == "other-model")
    );
    assert_eq!(fake.requests()[0].json()["model"], "other-model");
}

#[test]
fn a_slot_answer_that_switches_model_settles_at_running() {
    let setup = setup(None);
    let sid = setup.sid.clone();
    let fake = FakeProvider::start([text("ok")]);
    let mut worker = spawn(&setup);
    worker.init(&init_for(&setup, &fake));
    worker.idle(1);
    worker.request(
        "w1",
        "session.send",
        &json!({"session": sid, "text": "a", "model": "other-model"}),
    );
    assert_eq!(worker.ok("w1"), json!({"queued": true, "position": 1}));
    worker.grant_slot();
    running_without_release(&mut worker, 2);
    worker.idle(2);
}

#[test]
fn the_no_effort_control_warning_goes_out_once_per_model() {
    let setup = setup(None);
    let sid = setup.sid.clone();
    let fake = FakeProvider::start([text("one"), text("two"), text("three")]);
    let mut worker = spawn(&setup);
    worker.init(&init_for(&setup, &fake));
    worker.idle(1);
    let sends = [
        json!({"session": sid, "text": "a", "effort": "high", "grant": true}),
        json!({"session": sid, "text": "b", "model": "other-model", "grant": true}),
        json!({"session": sid, "text": "c", "model": "fake-model", "grant": true}),
    ];
    let mut warnings = Vec::new();
    for (n, send) in sends.iter().enumerate() {
        let id = format!("w{}", n + 1);
        worker.request(&id, "session.send", send);
        let (_, before) = worker.until("turn end", is_event("turn.finished"));
        warnings.push(
            before
                .iter()
                .filter(|f| is_event("log")(f) && f["data"]["level"] == "warn")
                .filter_map(|f| f["data"]["message"].as_str().map(str::to_owned))
                .collect::<Vec<_>>(),
        );
    }
    assert_eq!(
        warnings,
        [
            vec!["model fake-model has no effort control; the session's effort is not sent"],
            vec!["model other-model has no effort control; the session's effort is not sent"],
            vec![],
        ]
    );
    assert_eq!(fake.requests().len(), 3);
}

/// The context size and the warnings of three turns on a chat profile at
/// the fake whose `capabilities` are `caps`, the third on another model;
/// the first turn sends a history of about 3,000 tokens and the fake
/// reports 14 on each.
fn three_chat_turns(caps: Capabilities) -> (Vec<u64>, Vec<String>) {
    let setup = setup(Some(&"word ".repeat(2400)));
    let sid = setup.sid.clone();
    let reply = || Reply::sse(chat_stream(&[Block::text(&["ok"])], "stop", TOKENS));
    let fake = FakeProvider::start([reply(), reply(), reply()]);
    let mut provider = profile_on(&fake.base_url(), Dialect::Chat);
    provider.provider.capabilities = Some(caps);
    let mut worker = spawn(&setup);
    worker.init(&init_frame(&setup, Some(provider), None, limits()));
    let (_, mut frames) = worker.until("turn end", is_event("turn.finished"));
    let sends = [
        json!({"session": sid, "text": "again", "grant": true}),
        json!({"session": sid, "text": "more", "model": "other-model", "grant": true}),
    ];
    for (n, send) in sends.iter().enumerate() {
        worker.request(&format!("w{}", n + 1), "session.send", send);
        let (_, turn) = worker.until("turn end", is_event("turn.finished"));
        frames.extend(turn);
    }
    let tokens = data_of(&frames, "context.usage")
        .iter()
        .filter_map(|c| c["tokens"].as_u64())
        .collect();
    let warnings = data_of(&frames, "log")
        .iter()
        .filter(|l| l["level"] == "warn")
        .filter_map(|l| l["message"].as_str().map(str::to_owned))
        .collect();
    (tokens, warnings)
}

#[test]
fn a_server_that_truncates_silently_is_counted_by_the_history_and_warned_about_once_per_model() {
    let truncating = Capabilities {
        silent_truncation: Some(true),
        ..Capabilities::default()
    };
    let (tokens, warnings) = three_chat_turns(truncating);
    assert_eq!(tokens.len(), 3);
    assert!(tokens.iter().all(|&t| t >= 3000), "{tokens:?}");
    let warning = |model| {
        format!(
            "model {model}: the server drops old messages without an error; set max_tokens and \
             set window to the server context size"
        )
    };
    assert_eq!(warnings, [warning("fake-model"), warning("other-model")]);
    let capped = Capabilities {
        silent_truncation: Some(true),
        max_tokens: Some(1024),
        ..Capabilities::default()
    };
    let (tokens, warnings) = three_chat_turns(capped);
    assert!(tokens.iter().all(|&t| t >= 3000), "{tokens:?}");
    assert!(warnings.is_empty(), "{warnings:?}");
    let (tokens, warnings) = three_chat_turns(Capabilities::default());
    assert_eq!(tokens, [14, 14, 14]);
    assert!(warnings.is_empty(), "{warnings:?}");
}

/// `internal.init` with `resume: true` for `provider`.
fn resume_frame(setup: &Setup, provider: ResolvedProvider) -> Value {
    resume_frame_with(setup, provider, limits())
}

fn resume_frame_with(setup: &Setup, provider: ResolvedProvider, limits: Limits) -> Value {
    let mut frame = init_frame(setup, Some(provider), None, limits);
    frame["data"]["resume"] = json!(true);
    frame
}

/// A state record of turn `turn`, the `turn`th of the session.
fn state_record(state: SessionState, turn: u64) -> StateRecord {
    StateRecord {
        at: String::new(),
        state,
        turn,
        reason: None,
        status: None,
        usage: None,
        totals: Totals {
            turns: u32::try_from(turn).expect("turn range"),
            usage: Usage::default(),
        },
        compact: false,
        wake: true,
    }
}

fn append_state(setup: &Setup, record: StateRecord) {
    let (mut session, _) = WorkerSession::open(&setup.state, &setup.sid).expect("session opens");
    session.append_state(record).expect("state record");
}

/// Turns the session's compaction off, as `session.update` does.
fn compaction_off(setup: &Setup) {
    let (mut session, _) = WorkerSession::open(&setup.state, &setup.sid).expect("session opens");
    session
        .append_meta(Meta {
            at: String::new(),
            title: None,
            compaction: Some(false),
        })
        .expect("meta record");
}

fn append_item(setup: &Setup, item: Item) {
    let (mut session, _) = WorkerSession::open(&setup.state, &setup.sid).expect("session opens");
    session.append_item(item).expect("item");
}

fn queue_text(setup: &Setup, text: &str) {
    let (mut session, _) = WorkerSession::open(&setup.state, &setup.sid).expect("session opens");
    session
        .queue_input(QueuedInput {
            origin: Origin::Client,
            parts: vec![InputPart::Text(text.into())],
            provider: None,
            model: None,
            effort: None,
            wake: None,
        })
        .expect("queued");
}

fn user_item(turn: u64, q: Vec<u64>) -> Item {
    Item::User(UserRecord {
        told: ctx_agent::store::Told::default(),
        listener: None,
        for_step: None,
        continuation: None,
        at: String::new(),
        id: 0,
        turn,
        origin: Origin::Client,
        content: vec![StoredPart::Text { text: "x".into() }],
        q,
        child: None,
        child_turn: None,
    })
}

#[test]
fn a_resumed_start_continues_the_turn_a_killed_worker_left_open() {
    let setup = setup(Some("go"));
    let fake = FakeProvider::start([held(LONG), text("resumed")]);
    let mut first = spawn(&setup);
    first.init(&init_for(&setup, &fake));
    first.streaming();
    first.kill();

    let mut worker = spawn(&setup);
    worker.init(&resume_frame(&setup, profile(&fake.base_url())));
    let (state, _) = worker.until("the first report", is_event("internal.state"));
    assert_eq!(state["data"]["state"], "running");
    assert_eq!(state["data"]["grants"], 1);
    let (started, _) = worker.until("the resumed turn", is_event("turn.started"));
    assert_eq!(
        started["data"],
        json!({"agent_id": setup.sid, "turn": 1, "cause": "resume", "inputs": [2]})
    );
    let (finished, _) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["turn"], 1);
    assert_eq!(finished["data"]["status"], "completed");

    let states = setup.records_of("state");
    assert_eq!(states.len(), 2, "{states:#?}");
    assert_eq!(states[0]["state"], "running");
    assert_eq!(states[1]["state"], "completed");
    assert_eq!(states[1]["turn"], 1);
    assert_eq!(states[1]["totals"]["turns"], 1);
    let assistants = setup.records_of("assistant");
    assert_eq!(assistants.len(), 1);
    assert_eq!(item_text(&assistants[0]), "resumed");
    assert_eq!(assistants[0]["step"], 1);
}

#[test]
fn a_resumed_start_cut_off_before_its_user_items_takes_its_inputs() {
    let setup = setup(Some("first"));
    append_state(&setup, state_record(SessionState::Running, 1));
    queue_text(&setup, "later");
    let fake = FakeProvider::start([text("ok")]);

    let mut worker = spawn(&setup);
    worker.init(&resume_frame(&setup, profile(&fake.base_url())));
    let (started, _) = worker.until("the resumed turn", is_event("turn.started"));
    assert_eq!(
        started["data"],
        json!({"agent_id": setup.sid, "turn": 1, "cause": "resume", "inputs": [2]})
    );
    let (added, _) = worker.until("the user item", is_event("item.added"));
    assert_eq!(
        added["data"]["item"]["content"],
        json!([{"type": "text", "text": "first"}])
    );
    let (finished, _) = worker.until("turn 1 end", is_event("turn.finished"));
    assert_eq!(finished["data"]["turn"], 1);
    let (slot, _) = worker.until("a slot request for the later input", is_slot_request);
    assert_eq!(slot["data"], json!({"cause": "input"}));

    let users: Vec<Value> = setup
        .records_of("user")
        .into_iter()
        .filter(|r| r["origin"] == "client")
        .collect();
    assert_eq!(users.len(), 1);
    assert_eq!(users[0]["turn"], 1);
    assert_eq!(users[0]["q"], json!([1]));
}

#[test]
fn a_resumed_start_of_a_waiting_turn_records_running_and_settles_there() {
    let setup = setup(Some("go"));
    let fake = FakeProvider::start([text("one"), text("two")]);
    let mut first = spawn(&setup);
    first.init(&init_for(&setup, &fake));
    first.idle(1);
    drop(first);
    append_state(&setup, state_record(SessionState::Running, 2));
    append_item(&setup, user_item(2, Vec::new()));
    append_state(&setup, state_record(SessionState::WaitingInput, 2));

    let mut worker = spawn(&setup);
    worker.init(&resume_frame(&setup, profile(&fake.base_url())));
    let (state, _) = worker.until("the first report", is_event("internal.state"));
    assert_eq!(state["data"]["state"], "waiting_input");
    assert_eq!(state["data"]["grants"], 0);
    running_without_release(&mut worker, 1);
    let (started, before) = worker.until("the resumed turn", is_event("turn.started"));
    assert!(
        before
            .iter()
            .any(|f| f["type"] == "session.state" && f["data"] == json!({"state": "running"}))
    );
    assert_eq!(started["data"]["cause"], "resume");
    assert_eq!(started["data"]["turn"], 2);
    let (finished, _) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["turn"], 2);

    let states = setup.records_of("state");
    let resumed = &states[states.len() - 2];
    assert_eq!(resumed["state"], "running");
    assert_eq!(resumed["turn"], 2);
    assert_eq!(resumed["totals"]["turns"], 2);
}

#[test]
fn a_resumed_start_closes_an_open_turn_with_nothing_on_disk_and_runs_later_input() {
    let setup = setup(None);
    append_state(&setup, state_record(SessionState::Running, 1));
    queue_text(&setup, "after");
    let fake = FakeProvider::start([text("ok")]);
    let mut worker = spawn(&setup);
    worker.init(&resume_frame(&setup, profile(&fake.base_url())));
    let (finished, _) = worker.until("the closed turn", is_event("turn.finished"));
    assert_eq!(finished["data"]["turn"], 1);
    assert_eq!(finished["data"]["status"], "interrupted");
    let (started, _) = worker.until("the next turn", is_event("turn.started"));
    assert_eq!(started["data"]["turn"], 2);
    assert_eq!(started["data"]["cause"], "input");
    let (finished, _) = worker.until("turn 2 end", is_event("turn.finished"));
    assert_eq!(finished["data"]["status"], "completed");
}

#[test]
fn an_open_compact_turn_is_closed_and_takes_no_inputs() {
    let setup = setup(Some("before"));
    append_state(
        &setup,
        StateRecord {
            compact: true,
            ..state_record(SessionState::Running, 1)
        },
    );
    let fake = FakeProvider::start([text("ok")]);
    let mut worker = spawn(&setup);
    worker.init(&resume_frame(&setup, profile(&fake.base_url())));
    let (finished, _) = worker.until("the closed turn", is_event("turn.finished"));
    assert_eq!(finished["data"]["turn"], 1);
    assert_eq!(finished["data"]["status"], "interrupted");
    let (started, _) = worker.until("the next turn", is_event("turn.started"));
    assert_eq!(started["data"]["turn"], 2);
    assert_eq!(started["data"]["cause"], "input");
    let users: Vec<Value> = setup
        .records_of("user")
        .into_iter()
        .filter(|r| r["origin"] == "client")
        .collect();
    assert_eq!(users.len(), 1);
    assert_eq!(users[0]["turn"], 2);
}

#[test]
fn a_resumed_turn_whose_profile_does_not_resolve_fails() {
    let setup = setup(Some("go"));
    append_state(&setup, state_record(SessionState::Running, 1));
    let message = "profile old: not in the config file";
    let mut frame = resume_frame(&setup, unreached());
    frame["data"]["resume_provider_error"] = json!(message);
    let mut worker = spawn(&setup);
    worker.init(&frame);
    let (started, _) = worker.until("the resumed turn", is_event("turn.started"));
    assert_eq!(started["data"]["cause"], "resume");
    let (finished, _) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["status"], "failed");
    assert_eq!(finished["data"]["error"]["kind"], "provider_unavailable");
    assert_eq!(finished["data"]["error"]["message"], message);
}

#[test]
fn a_resumed_turn_counts_the_usage_of_steps_stored_before() {
    let setup = setup(Some("go"));
    append_state(&setup, state_record(SessionState::Running, 1));
    append_item(&setup, user_item(1, vec![1]));
    let usage = Usage {
        input_tokens: 10,
        output_tokens: 5,
        cache_read_tokens: 2,
        cache_write_tokens: 1,
        reasoning_tokens: None,
    };
    append_item(
        &setup,
        Item::Assistant(AssistantRecord {
            cut_call: false,
            boot_id: None,
            at: String::new(),
            id: 0,
            turn: 1,
            step: 1,
            provider: "fake".into(),
            dialect: Dialect::Chat,
            base_url: "http://127.0.0.1:9/v1".into(),
            model: "fake-model".into(),
            parts: vec![NeutralPart::ToolCall {
                call_id: "call_1".into(),
                name: "shell".into(),
                args: "{}".into(),
            }],
            native: Native {
                dialect: Dialect::Chat,
                json: json!({}),
            },
            stop: Stop::ToolUse,
            usage,
            cred: None,
        }),
    );
    let fake = FakeProvider::start([text("ok")]);
    let mut worker = spawn(&setup);
    worker.init(&resume_frame(&setup, profile(&fake.base_url())));
    let (finished, _) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["status"], "completed");
    let expected = json!({"input_tokens": 20, "output_tokens": 9, "cache_read_tokens": 2,
                          "cache_write_tokens": 1});
    assert_eq!(finished["data"]["usage"], expected);
    let last = setup.last_state();
    assert_eq!(last["usage"], expected);
    assert_eq!(last["totals"]["usage"], expected);
    assert_eq!(last["totals"]["turns"], 1);
    let steps: Vec<Value> = setup
        .records_of("assistant")
        .iter()
        .map(|a| a["step"].clone())
        .collect();
    assert_eq!(steps, [json!(1), json!(2)]);
}

/// The `provider.retrying` and `rate.limited` events of `frames`.
fn retry_events(frames: &[Value]) -> Vec<Value> {
    frames
        .iter()
        .filter(|f| f["type"] == "provider.retrying" || f["type"] == "rate.limited")
        .map(|f| {
            let mut data = f["data"].clone();
            if let Some(data) = data.as_object_mut() {
                data.remove("agent_id");
                data.insert("type".into(), f["type"].clone());
            }
            data
        })
        .collect()
}

/// The frames of one turn from its start through its `turn.finished`.
fn run_turn(setup: &Setup, init: &Value) -> (Value, Vec<Value>) {
    let mut worker = spawn(setup);
    worker.init(init);
    worker.until("turn end", is_event("turn.finished"))
}

#[test]
fn thinking_and_its_signature_are_replayed_verbatim_on_the_next_request() {
    let setup = setup(Some("first"));
    let sid = setup.sid.clone();
    let blocks = [
        Block::thinking(&["weigh ", "it"], "sig-abc"),
        Block::text(&["One."]),
    ];
    let fake = FakeProvider::start([
        Reply::sse(anthropic_stream(&blocks, "end_turn", TOKENS)),
        text("Two."),
    ]);
    let mut worker = spawn(&setup);
    worker.init(&init_for(&setup, &fake));
    let (finished, before) = worker.until("turn 1 end", is_event("turn.finished"));
    assert_eq!(finished["data"]["status"], "completed");
    let reasoning: Vec<&Value> = before
        .iter()
        .filter(|f| f["type"] == "agent.reasoning")
        .map(|f| &f["data"])
        .collect();
    assert_eq!(
        reasoning,
        [
            &json!({"agent_id": sid, "summary": "weigh "}),
            &json!({"agent_id": sid, "summary": "it"}),
            &json!({"agent_id": sid, "summary": "weigh it", "final": true}),
        ]
    );
    let added = before
        .iter()
        .find(|f| f["type"] == "item.added" && f["data"]["item"]["kind"] == "assistant")
        .expect("the assistant item");
    assert_eq!(
        added["data"]["item"]["parts"],
        json!([{"type": "reasoning", "summary": "weigh it"}, {"type": "text", "text": "One."}])
    );
    worker.request(
        "w1",
        "session.send",
        &json!({"session": sid, "text": "second", "grant": true}),
    );
    worker.until("turn 2 end", |f| {
        is_event("turn.finished")(f) && f["data"]["turn"] == 2
    });
    let second = fake.requests()[1].json();
    assert_eq!(
        second["messages"][2],
        json!({"role": "assistant", "content": [
            {"type": "thinking", "thinking": "weigh it", "signature": "sig-abc"},
            {"type": "text", "text": "One."}
        ]})
    );
    let stored = &setup.records_of("assistant")[0];
    assert_eq!(stored["native"]["json"], second["messages"][2]["content"]);
}

#[test]
fn retryable_failures_are_sent_again_and_a_partial_attempt_is_discarded() {
    let setup = setup(Some("go"));
    let mut partial = anthropic_stream(&[Block::text(&["partial"])], "end_turn", TOKENS);
    partial.truncate(4);
    let fake = FakeProvider::start([
        Reply::json(529, &anthropic_error("overloaded_error", "Overloaded")),
        Reply::sse(partial),
        text("whole"),
    ]);
    let (finished, before) = run_turn(&setup, &init_for(&setup, &fake));
    assert_eq!(finished["data"]["status"], "completed");
    let retries = retry_events(&before);
    assert_eq!(retries.len(), 2, "{retries:#?}");
    assert_eq!(
        (
            &retries[0]["attempt"],
            &retries[0]["reason"],
            &retries[0]["discard_partial"]
        ),
        (&json!(2), &json!("overloaded"), &json!(false))
    );
    assert_eq!(
        (
            &retries[1]["attempt"],
            &retries[1]["reason"],
            &retries[1]["discard_partial"]
        ),
        (&json!(3), &json!("network"), &json!(true))
    );
    assert!(retries[0]["delay_ms"].as_u64().is_some_and(|d| d <= 1000));
    assert!(retries[1]["delay_ms"].as_u64().is_some_and(|d| d <= 2000));
    let partial_at = before
        .iter()
        .position(|f| f["type"] == "agent.text" && f["data"]["text"] == "partial")
        .expect("the partial delta");
    let discard_at = before
        .iter()
        .position(|f| f["type"] == "provider.retrying" && f["data"]["discard_partial"] == true)
        .expect("the discard");
    assert!(partial_at < discard_at);
    let usages: Vec<&Value> = before.iter().filter(|f| f["type"] == "usage").collect();
    assert_eq!(usages.len(), 1);
    let assistants = setup.records_of("assistant");
    assert_eq!(assistants.len(), 1);
    assert_eq!(item_text(&assistants[0]), "whole");
    assert_eq!(fake.requests().len(), 3);
}

#[test]
fn a_429_is_waited_out_with_rate_limited_events() {
    let setup = setup(Some("go"));
    let fake = FakeProvider::start([
        Reply::json(429, &anthropic_error("rate_limit_error", "slow down"))
            .header("retry-after", "1"),
        text("ok"),
    ]);
    let started = Instant::now();
    let (finished, before) = run_turn(&setup, &init_for(&setup, &fake));
    assert!(started.elapsed() >= Duration::from_secs(1));
    assert_eq!(finished["data"]["status"], "completed");
    let retries = retry_events(&before);
    assert_eq!(retries.len(), 2, "{retries:#?}");
    assert_eq!(retries[0]["type"], "provider.retrying");
    assert_eq!(retries[0]["reason"], "rate_limited");
    assert!(retries[0]["delay_ms"].as_u64().is_some_and(|d| d >= 1000));
    assert_eq!(retries[1]["type"], "rate.limited");
    assert_eq!(retries[1]["action"], "waiting");
    assert_eq!(retries[1]["engine"], "ctx-agent");
    assert_eq!(retries[1]["profile"], "fake");
    assert!(
        retries[1]["reset_at"]
            .as_str()
            .is_some_and(|t| t.ends_with('Z'))
    );
}

#[test]
fn exhausted_attempts_fail_the_turn_with_the_last_failure() {
    let retry = Retry {
        max_attempts: 2,
        ..Retry::default()
    };
    let setup_503 = setup(Some("go"));
    let fake = FakeProvider::start([
        Reply::json(503, &anthropic_error("api_error", "down")),
        Reply::json(503, &anthropic_error("api_error", "still down")),
    ]);
    let (finished, before) = run_turn(
        &setup_503,
        &init_retry(&setup_503, profile(&fake.base_url()), &retry),
    );
    assert_eq!(finished["data"]["status"], "failed");
    assert_eq!(
        finished["data"]["error"],
        json!({"kind": "provider", "message": "after 2 attempts: still down", "http_status": 503})
    );
    let retries = retry_events(&before);
    assert_eq!(retries.len(), 1);
    assert_eq!(retries[0]["reason"], "server");
    assert_eq!(setup_503.last_state()["reason"], "provider");

    let setup_429 = setup(Some("go"));
    let fake = FakeProvider::start([
        Reply::json(429, &anthropic_error("rate_limit_error", "a")),
        Reply::json(429, &anthropic_error("rate_limit_error", "b")),
    ]);
    let (finished, before) = run_turn(
        &setup_429,
        &init_retry(&setup_429, profile(&fake.base_url()), &retry),
    );
    assert_eq!(
        finished["data"]["error"],
        json!({"kind": "rate_limited", "message": "after 2 attempts: b", "http_status": 429})
    );
    let actions: Vec<Value> = retry_events(&before)
        .into_iter()
        .filter(|e| e["type"] == "rate.limited")
        .map(|e| e["action"].clone())
        .collect();
    assert_eq!(actions, [json!("waiting"), json!("failing")]);
}

#[test]
fn a_retry_after_above_max_wait_ends_the_turn() {
    let setup = setup(Some("go"));
    let fake =
        FakeProvider::start([
            Reply::json(429, &anthropic_error("rate_limit_error", "later"))
                .header("retry-after", "600"),
        ]);
    let (finished, before) = run_turn(&setup, &init_for(&setup, &fake));
    assert_eq!(
        finished["data"]["error"],
        json!({"kind": "rate_limited", "message": "after 1 attempt: later", "http_status": 429})
    );
    let retries = retry_events(&before);
    assert_eq!(retries.len(), 1);
    assert_eq!(retries[0]["type"], "rate.limited");
    assert_eq!(retries[0]["action"], "failing");
}

/// The environment that makes each second of a wait before a retry last
/// `ms` milliseconds.
fn quick_retries(ms: u32) -> impl FnOnce(&mut Command) {
    move |command| {
        command.env("CTX_AGENT_TEST_RETRY_MS", ms.to_string());
    }
}

/// A worker whose provider answered one step and is gone before the next,
/// and the address it was at.
fn provider_lost(
    setup: &Setup,
    limits: Limits,
    configure: impl FnOnce(&mut Command),
) -> (Worker, std::net::SocketAddr) {
    let wait = r#"{"command": "until [ -e gone ]; do sleep 0.02; done"}"#;
    let fake = FakeProvider::start([tool_step(&[("w1", "shell", wait)])]);
    let mut worker = spawn_with(setup, configure);
    let provider = profile(&fake.base_url());
    worker.init(&init_frame(setup, Some(provider), None, limits));
    worker.until("the shell call", is_event("tool.started"));
    let addr = fake.base_url().trim_start_matches("http://").parse();
    drop(fake);
    fs::write(setup.tmp.path().join("gone"), "").expect("the marker");
    (worker, addr.expect("an address"))
}

#[test]
fn an_outage_of_a_provider_that_has_answered_is_waited_out() {
    let setup = setup(Some("go"));
    let (mut worker, addr) = provider_lost(&setup, limits(), quick_retries(2));
    for n in 2..=13 {
        let (retrying, _) = worker.until("a retry", is_event("provider.retrying"));
        let data = &retrying["data"];
        assert_eq!(
            (&data["attempt"], &data["reason"]),
            (&json!(n), &json!("network"))
        );
        let message = data["message"].as_str().expect("the cause");
        assert!(message.contains("refused"), "{message}");
    }
    let fake = FakeProvider::start_at(addr, [text("back")]);
    let (finished, _) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["status"], "completed");
    assert_eq!(fake.requests().len(), 1);
}

#[test]
fn a_provider_that_never_answered_and_refuses_ends_the_turn_after_six_attempts() {
    let setup = setup(Some("go"));
    let mut worker = spawn_with(&setup, quick_retries(1));
    worker.init(&init_frame(&setup, Some(unreached()), None, limits()));
    let (finished, _) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["error"]["kind"], "provider");
    let message = finished["data"]["error"]["message"].as_str().expect("text");
    assert!(message.starts_with("after 6 attempts: "), "{message}");
    assert!(message.contains("refused"), "{message}");
}

#[test]
fn a_turn_that_times_out_in_an_outage_names_the_failure() {
    let setup = setup(Some("go"));
    let limits = Limits {
        turn_max_s: 1,
        ..limits()
    };
    let (mut worker, _) = provider_lost(&setup, limits, |_| {});
    let (finished, _) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["error"]["kind"], "turn_timeout");
    let message = finished["data"]["error"]["message"].as_str().expect("text");
    let start = "the turn ran longer than turn_max_s (1 s); the last provider attempt failed: ";
    assert!(
        message.starts_with(start) && message.contains("refused"),
        "{message}"
    );
}

#[test]
fn an_interrupt_cuts_the_wait_for_a_connection_and_for_a_first_byte() {
    let interrupted = |mut worker: Worker, sid: &str| {
        let sent = Instant::now();
        worker.request("i1", "session.interrupt", &json!({"session": sid}));
        let (finished, _) = worker.until("turn end", is_event("turn.finished"));
        assert_eq!(finished["data"]["status"], "interrupted");
        assert!(
            sent.elapsed() < Duration::from_secs(1),
            "{:?}",
            sent.elapsed()
        );
    };
    let lost = setup(Some("go"));
    let (mut worker, _) = provider_lost(&lost, limits(), |_| {});
    let (retrying, _) = worker.until("a retry", is_event("provider.retrying"));
    assert_eq!(retrying["data"]["delay_ms"], 5000);
    interrupted(worker, &lost.sid);

    let silent = setup(Some("go"));
    let fake = FakeProvider::start([text("late").delay(LONG)]);
    let mut worker = spawn(&silent);
    worker.init(&init_for(&silent, &fake));
    assert_eq!(fake.wait_requests(1, WAIT).len(), 1);
    interrupted(worker, &silent.sid);
}

#[test]
fn a_stream_longer_than_max_total_s_that_breaks_is_sent_again() {
    let setup = setup(Some("go"));
    let mut broken = anthropic_stream(&[Block::text(&["partial"])], "end_turn", TOKENS);
    broken.truncate(4);
    broken.push(Frame::pause(Duration::from_millis(1500)));
    let fake = FakeProvider::start([Reply::sse(broken).cut_after(1 << 20), text("whole")]);
    let retry = Retry {
        max_total_s: 1,
        ..Retry::default()
    };
    let mut worker = spawn_with(&setup, quick_retries(1));
    worker.init(&init_retry(&setup, profile(&fake.base_url()), &retry));
    let (finished, _) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["status"], "completed", "{finished}");
    assert_eq!(fake.requests().len(), 2);
}

#[test]
fn a_stream_that_stalls_after_its_output_began_is_sent_again_three_times() {
    let setup = setup(Some("go"));
    let fake = FakeProvider::start((0..6).map(|_| held(LONG)));
    let mut worker = spawn_with(&setup, |command| {
        quick_retries(1)(command);
        command.env("CTX_AGENT_TEST_IDLE_MS", "100");
    });
    worker.init(&init_for(&setup, &fake));
    let (finished, before) = worker.until("turn end", is_event("turn.finished"));
    let message = finished["data"]["error"]["message"].as_str().expect("text");
    assert!(
        message.starts_with("after 4 attempts: the provider sent nothing"),
        "{message}"
    );
    let retries = retry_events(&before);
    assert_eq!(retries.len(), 3);
    assert!(
        retries
            .iter()
            .all(|r| r["reason"] == "idle_timeout" && r["discard_partial"] == true)
    );
}

#[test]
fn a_large_request_gets_time_to_upload_before_its_first_byte_is_due() {
    let late = || text("late").delay(Duration::from_millis(700));
    for (input, attempts) in [("go".to_owned(), 2), ("x".repeat(70_000), 1)] {
        let setup = setup(Some(&input));
        let fake = FakeProvider::start([late(), text("at once")]);
        let mut worker = spawn_with(&setup, |command| {
            quick_retries(1)(command);
            command.env("CTX_AGENT_TEST_IDLE_MS", "300");
        });
        worker.init(&init_for(&setup, &fake));
        let (finished, _) = worker.until("turn end", is_event("turn.finished"));
        assert_eq!(finished["data"]["status"], "completed", "{finished}");
        assert_eq!(fake.requests().len(), attempts);
    }
}

/// A device that boots with its clock behind: the resumed turn's requests
/// fail on the certificate until the clock is set.
#[test]
fn a_turn_resumed_before_the_clock_is_set_goes_on_once_it_is() {
    let setup = setup(Some("go"));
    let fake = FakeProvider::start([held(LONG), text("resumed")]);
    let mut first = spawn(&setup);
    first.init(&init_for(&setup, &fake));
    first.streaming();
    first.kill();

    let target = fake.base_url().trim_start_matches("http://").to_owned();
    let front = TlsFront::early(target, 12);
    let mut worker = spawn_with(&setup, |command| {
        quick_retries(1)(command);
        command.env("SSL_CERT_FILE", fixture("test-ca.pem"));
    });
    let https = profile(&format!("https://localhost:{}", front.port));
    worker.init(&resume_frame(&setup, https));
    let (finished, before) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["status"], "completed", "{finished}");
    let retries = retry_events(&before);
    assert_eq!(retries.len(), 12);
    assert!(retries.iter().all(|r| {
        r["message"]
            .as_str()
            .is_some_and(|m| m.contains("the system clock reads"))
    }));
}

#[test]
fn errors_that_are_not_retried_end_the_turn_by_class() {
    let refusal = Reply::sse([
        Frame::event(
            "message_start",
            &json!({"type": "message_start", "message": {"usage": {"input_tokens": 3, "output_tokens": 0}}}),
        ),
        Frame::event(
            "message_delta",
            &json!({"type": "message_delta",
                    "delta": {"stop_reason": "refusal", "stop_details": {"category": "cyber"}},
                    "usage": {"output_tokens": 1}}),
        ),
        Frame::event("message_stop", &json!({"type": "message_stop"})),
    ]);
    let cases = [
        (
            Reply::json(
                401,
                &anthropic_error("authentication_error", "invalid x-api-key"),
            ),
            json!({"kind": "auth", "message": "invalid x-api-key", "http_status": 401}),
        ),
        (
            Reply::json(
                404,
                &anthropic_error("not_found_error", "model: fake-model"),
            ),
            json!({"kind": "provider", "message": "model: fake-model", "http_status": 404}),
        ),
        (
            Reply::json(
                402,
                &anthropic_error("billing_error", "credit balance is too low"),
            ),
            json!({"kind": "rate_limited", "message": "credit balance is too low", "http_status": 402}),
        ),
        (
            Reply::json(
                400,
                &anthropic_error(
                    "invalid_request_error",
                    "prompt is too long: 200001 tokens > 200000 maximum",
                ),
            ),
            json!({"kind": "context_overflow",
                   "message": "prompt is too long: 200001 tokens > 200000 maximum",
                   "http_status": 400}),
        ),
        (
            refusal,
            json!({"kind": "refusal", "message": "the model refused the request (category cyber)"}),
        ),
    ];
    for (reply, error) in cases {
        let setup = setup(Some("go"));
        compaction_off(&setup);
        let fake = FakeProvider::start([reply]);
        let (finished, before) = run_turn(&setup, &init_for(&setup, &fake));
        assert_eq!(finished["data"]["status"], "failed");
        assert_eq!(finished["data"]["error"], error);
        assert!(
            retry_events(&before)
                .iter()
                .all(|e| e["type"] == "rate.limited")
        );
        assert!(setup.records_of("assistant").is_empty());
        assert_eq!(setup.last_state()["reason"], error["kind"]);
        assert_eq!(fake.requests().len(), 1);
    }
}

#[test]
fn a_moderation_refusal_after_a_tool_call_has_no_stop() {
    let body = json!({"type": "error", "error": {"code": 403, "message": "flagged",
        "metadata": {"error_type": "content_policy_violation"}}});
    check_tool_then_refusal(Reply::json(403, &body), Some(403));
}

#[test]
fn a_stream_refusal_after_a_tool_call_has_no_stop() {
    let mut frames = anthropic_stream(
        &[Block::call(
            "extra",
            "shell",
            &[r#"{"command":"touch unexpected"}"#],
        )],
        "tool_use",
        TOKENS,
    );
    frames.truncate(frames.len() - 2);
    frames.push(Frame::event(
        "error",
        &json!({"type": "error", "error_type": "refusal", "error": {"message": "flagged"}}),
    ));
    check_tool_then_refusal(Reply::sse(frames), None);
}

fn check_tool_then_refusal(reply: Reply, status: Option<u16>) {
    let setup = setup(Some("go"));
    let fake = FakeProvider::start([
        shell_step("first", "printf ran", 10),
        reply,
        text("unexpected"),
    ]);
    let (finished, frames) = run_turn(&setup, &init_for(&setup, &fake));
    let data = &finished["data"];
    assert_eq!(data["status"], "failed");
    assert_eq!(data["error"]["kind"], "refusal");
    assert_eq!(data["error"]["message"], "flagged");
    let http_status = status.map(Value::from);
    assert_eq!(data["error"].get("http_status"), http_status.as_ref());
    assert!(data.get("stop").is_none(), "{data}");
    assert!(retry_events(&frames).is_empty());
    assert_eq!(fake.requests().len(), 2);
    assert_eq!(setup.records_of("assistant").len(), 1);
    let results = setup.records_of("tool_result");
    assert_eq!(results.len(), 1);
    assert_eq!(results[0]["call_id"], "first");
    assert!(!setup.tmp.path().join("unexpected").exists());
}

#[test]
fn a_refused_step_still_reports_its_usage() {
    let setup = setup(Some("go"));
    let fake = FakeProvider::start([Reply::sse(anthropic_stream(&[], "refusal", TOKENS))]);
    let (finished, before) = run_turn(&setup, &init_for(&setup, &fake));
    assert_eq!(finished["data"]["error"]["kind"], "refusal");
    assert_eq!(finished["data"]["usage"], step_usage());
    assert!(has_type(&before, "usage"));
    assert_eq!(setup.last_state()["usage"], step_usage());
}

#[test]
fn output_cap_resolution_and_overrides() {
    const WINDOW: u64 = 80_000;
    let budget_model = "claude-sonnet-4-5";
    let adaptive_model = "claude-sonnet-5-5";
    for (model, max_output, max_tokens, expected) in [
        (adaptive_model, None, None, 64_000),
        (budget_model, None, None, 32_000),
        ("gpt-5.5-mini", None, None, 32_000),
        ("unknown", Some(128_000), None, 8192),
        (adaptive_model, Some(64_000), None, 32_000),
        (adaptive_model, None, Some(48_000), 48_000),
        (budget_model, Some(20_480), None, 20_480),
        (budget_model, Some(20_480), Some(8192), 20_480),
        (budget_model, Some(24_000), Some(96_000), 24_000),
    ] {
        let setup = setup_at(model, Some(Effort::High), Some("go"));
        let fake = FakeProvider::start([text("ok")]);
        let mut provider = profile(&fake.base_url());
        provider.provider.capabilities = Some(Capabilities {
            window: Some(WINDOW),
            max_output,
            max_tokens,
            ..Capabilities::default()
        });
        let (finished, frames) =
            run_turn(&setup, &init_frame(&setup, Some(provider), None, limits()));
        assert_eq!(finished["data"]["status"], "completed", "{finished}");
        let requests = fake.requests();
        assert_eq!(requests.len(), 1);
        let body = requests[0].json();
        assert_eq!(body["max_tokens"], expected, "{model}");
        if model == budget_model {
            assert_eq!(body["thinking"]["budget_tokens"], 16_384);
        }
        let usage = data_of(&frames, "context.usage");
        assert_eq!(usage[0]["ceiling"], WINDOW - expected - 4096, "{model}");
    }

    for (model, max_output) in [
        (budget_model, 16_383),
        (budget_model, 16_384),
        (budget_model, 20_479),
        (adaptive_model, 20_479),
    ] {
        let setup = setup_at(model, Some(Effort::High), Some("go"));
        let fake = FakeProvider::start([reject_adaptive(), text("ok")]);
        let mut provider = profile(&fake.base_url());
        provider.provider.capabilities = Some(Capabilities {
            max_output: Some(max_output),
            ..Capabilities::default()
        });
        let mut worker = spawn(&setup);
        worker.init(&init_frame(&setup, Some(provider), None, limits()));
        let (finished, frames) = worker.until("turn end", is_event("turn.finished"));
        assert_eq!(finished["data"]["status"], "failed", "{finished}");
        assert!(!has_type(&frames, "provider.retrying"));
        let error = &finished["data"]["error"];
        assert_eq!(error["kind"], "provider_unavailable");
        let message = error["message"].as_str().expect("binding error");
        assert!(
            message.contains(&format!("max_output is {max_output}")),
            "{message}"
        );
        assert!(message.contains("20480"), "{message}");
        let requests = fake.requests();
        if model == adaptive_model {
            assert_eq!(requests.len(), 1);
            assert_eq!(requests[0].json()["thinking"]["type"], "adaptive");
            worker.request(
                "w1",
                "session.compact",
                &json!({"session": setup.sid, "grant": true}),
            );
            let (compact, _) = worker.until("compact turn end", is_event("turn.finished"));
            assert_eq!(compact["data"]["error"], *error);
            worker.request(
                "w2",
                "session.send",
                &json!({"session": setup.sid, "text": "again", "effort": "low", "grant": true}),
            );
            let (next, _) = worker.until("next turn end", is_event("turn.finished"));
            assert_eq!(next["data"]["status"], "completed", "{next}");
            let requests = fake.requests();
            assert_eq!(requests.len(), 2);
            assert_eq!(requests[1].json()["thinking"]["budget_tokens"], 2048);
        } else {
            assert!(requests.is_empty());
        }
    }
}

fn reject_adaptive() -> Reply {
    Reply::json(
        400,
        &anthropic_error(
            "invalid_request_error",
            "adaptive thinking is not supported on this model",
        ),
    )
}

#[test]
fn a_reloaded_profile_can_disable_thinking_after_a_rejected_budget() {
    let model = "claude-sonnet-5-5";
    let setup = setup_at(model, Some(Effort::High), Some("go"));
    let fake = FakeProvider::start([reject_adaptive(), text("ok")]);
    let mut provider = profile(&fake.base_url());
    provider.provider.capabilities = Some(Capabilities {
        max_output: Some(20_479),
        ..Capabilities::default()
    });
    let mut worker = spawn(&setup);
    worker.init(&init_frame(&setup, Some(provider.clone()), None, limits()));
    let (finished, frames) = worker.until("turn end", is_event("turn.finished"));
    let error = &finished["data"]["error"];
    assert_eq!(error["kind"], "provider_unavailable");
    let message = error["message"].as_str().expect("budget error");
    assert!(message.contains("20480"), "{message}");
    assert!(!has_type(&frames, "provider.retrying"));
    assert_eq!(fake.requests()[0].json()["thinking"]["type"], "adaptive");

    let caps = provider.provider.capabilities.as_mut().expect("caps");
    caps.thinking = Some(Thinking::None);
    run_send(
        &mut worker,
        "w1",
        json!({"session": setup.sid, "text": "again", "model": model,
               "provider": "fake", "resolved": provider}),
    );
    let requests = fake.requests();
    assert_eq!(requests.len(), 2);
    assert!(requests[1].json().get("thinking").is_none());
}

#[test]
fn a_queued_profile_reload_keeps_the_running_turn_on_its_corrected_mode() {
    let model = "claude-sonnet-5-5";
    let setup = setup_at(model, Some(Effort::High), Some("go"));
    let gate = setup.tmp.path().join("continue");
    let call = Block::call("c1", "read", &[r#"{"path":"continue"}"#]);
    let mut frames = anthropic_stream(&[call], "tool_use", TOKENS);
    frames.insert(0, Frame::gate(&gate));
    let fake = FakeProvider::start([
        reject_adaptive(),
        Reply::sse(frames),
        text("first"),
        text("second"),
    ]);
    let mut worker = spawn(&setup);
    worker.init(&init_for(&setup, &fake));
    assert_eq!(fake.wait_requests(2, WAIT).len(), 2);
    let mut provider = profile(&fake.base_url());
    provider.provider.capabilities = Some(Capabilities {
        thinking: Some(Thinking::None),
        ..Capabilities::default()
    });
    worker.request(
        "w1",
        "session.send",
        &json!({"session": setup.sid, "text": "again", "model": model,
                "provider": "fake", "resolved": provider}),
    );
    assert_eq!(worker.ok("w1")["queued"], true);
    fs::write(gate, "ok").expect("release the tool call");
    let (first, _) = worker.until("first turn end", is_event("turn.finished"));
    assert_eq!(first["data"]["status"], "completed");
    worker.grant_slot();
    let (second, _) = worker.until("second turn end", is_event("turn.finished"));
    assert_eq!(second["data"]["status"], "completed");
    let requests = fake.requests();
    assert_eq!(requests.len(), 4);
    assert_eq!(requests[2].json()["thinking"]["budget_tokens"], 16_384);
    assert!(requests[3].json().get("thinking").is_none());
}

#[test]
fn an_explicit_inline_send_checks_the_learned_budget_before_persisting() {
    let model = "claude-sonnet-5-5";
    let fake = FakeProvider::start([reject_adaptive(), text("done")]);
    let mut provider = profile(&fake.base_url()).provider;
    provider.capabilities = Some(Capabilities {
        max_output: Some(20_000),
        ..Capabilities::default()
    });
    let setup = setup_on(
        NewProvider::Inline(Box::new(provider.clone())),
        model,
        Some(Effort::Low),
        Some("go"),
    );
    let mut worker = spawn(&setup);
    worker.init(&init_frame(&setup, None, None, limits()));
    let (end, _) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(end["data"]["status"], "completed");
    let requests = fake.requests();
    assert_eq!(requests[0].json()["thinking"]["type"], "adaptive");
    assert_eq!(requests[1].json()["thinking"]["budget_tokens"], 2048);
    let before = setup.records();
    let credentials = setup.credential_ids();
    worker.request(
        "w1",
        "session.send",
        &json!({"session": setup.sid, "text": "again", "model": model,
                "effort": "high", "provider": provider, "grant": true}),
    );
    let (res, _) = worker.until("send response", is_res("w1"));
    assert_eq!(res["error"]["code"], "invalid", "{res}");
    assert!(
        res["error"]["message"]
            .as_str()
            .expect("budget error")
            .contains("20480")
    );
    assert_eq!(setup.records(), before);
    assert_eq!(setup.credential_ids(), credentials);
    assert_eq!(fake.requests().len(), 2);
}

#[test]
fn thinking_corrections_stay_with_the_provider_for_the_same_model() {
    let model = "claude-sonnet-5-5";
    let first = FakeProvider::start([reject_adaptive(), text("ok")]);
    let second = FakeProvider::start([text("ok")]);
    let setup = setup_on(
        NewProvider::Inline(Box::new(profile(&first.base_url()).provider)),
        model,
        Some(Effort::High),
        Some("go"),
    );
    let mut worker = spawn(&setup);
    worker.init(&init_frame(&setup, None, None, limits()));
    let (finished, frames) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["status"], "completed", "{finished}");
    let retries = data_of(&frames, "provider.retrying");
    assert_eq!(retries.len(), 1);
    assert_eq!(retries[0]["reason"], "thinking_mode");
    let requests = first.requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0].json()["thinking"]["type"], "adaptive");
    assert_eq!(requests[1].json()["thinking"]["budget_tokens"], 16_384);

    let frames = run_send(
        &mut worker,
        "w1",
        json!({"session": setup.sid, "text": "again", "model": model, "effort": "high",
            "provider": {"dialect": "anthropic", "base_url": second.base_url(),
                "capabilities": {"thinking": "adaptive", "max_output": 16_384}}}),
    );
    assert!(!has_type(&frames, "provider.retrying"));
    let requests = second.requests();
    assert_eq!(requests.len(), 1);
    let body = requests[0].json();
    assert_eq!(body["model"], model);
    assert_eq!(body["thinking"]["type"], "adaptive");
    assert_eq!(body["max_tokens"], 16_384);

    for i in 0..4 {
        let target = if i % 2 == 0 { &first } else { &second };
        target.push(text("ok"));
        run_send(
            &mut worker,
            &format!("switch{i}"),
            json!({"session": setup.sid, "text": "again", "model": model,
                   "provider": profile(&target.base_url()).provider}),
        );
        let requests = target.requests();
        let body = requests.last().expect("request").json();
        if i % 2 == 0 {
            assert_eq!(body["thinking"]["budget_tokens"], 16_384);
        } else {
            assert_eq!(body["thinking"]["type"], "adaptive");
        }
    }
}

#[test]
fn thinking_corrections_must_leave_room_in_the_window_for_steps_and_summaries() {
    for summary in [false, true] {
        let setup = setup_at(
            "claude-sonnet-5-5",
            Some(Effort::Xhigh),
            (!summary).then_some("go"),
        );
        if summary {
            answered_turns(&setup, 2);
        }
        let fake = FakeProvider::start([reject_adaptive(), text("ok")]);
        let mut provider = profile(&fake.base_url());
        provider.provider.capabilities = Some(Capabilities {
            window: Some(32_768),
            max_tokens: Some(8192),
            max_output: Some(32_768),
            ..Capabilities::default()
        });
        let mut worker = spawn(&setup);
        worker.init(&init_compaction(&setup, provider, &keep_nothing()));
        if summary {
            worker.idle(1);
            worker.request(
                "w1",
                "session.compact",
                &json!({"session": setup.sid, "grant": true}),
            );
        }
        let (finished, frames) = worker.until("turn end", is_event("turn.finished"));
        let requests = fake.requests();
        assert_eq!(requests.len(), 1);
        let body = requests[0].json();
        assert_eq!(is_summary(&body), summary);
        assert_eq!(body["thinking"]["type"], "adaptive");
        assert_eq!(body["max_tokens"], 8192);
        assert!(!has_type(&frames, "provider.retrying"));
        assert_eq!(finished["data"]["status"], "failed");
        let error = &finished["data"]["error"];
        assert_eq!(error["kind"], "provider_unavailable");
        let message = error["message"].as_str().expect("window error");
        assert!(message.contains("window 32768"), "{message}");
        assert!(message.contains("max_tokens 28672"), "{message}");

        run_send(
            &mut worker,
            "w2",
            json!({"session": setup.sid, "text": "again", "effort": "low"}),
        );
        let requests = fake.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[1].json()["thinking"]["budget_tokens"], 2048);
    }
}

#[test]
fn a_thinking_mode_error_is_sent_again_once_with_the_mode_it_names() {
    let setup = setup(Some("go"));
    let enabled = anthropic_error(
        "invalid_request_error",
        "\"thinking.type.enabled\" is not supported for this model",
    );
    let fake = FakeProvider::start([Reply::json(400, &enabled), text("ok")]);
    let (finished, before) = run_turn(&setup, &init_for(&setup, &fake));
    assert_eq!(finished["data"]["status"], "completed");
    let retries = retry_events(&before);
    assert_eq!(
        retries,
        [
            json!({"type": "provider.retrying", "attempt": 2, "delay_ms": 0,
                "reason": "thinking_mode", "discard_partial": false,
                "message": "\"thinking.type.enabled\" is not supported for this model"})
        ]
    );
    let requests = fake.requests();
    assert!(requests[0].json().get("thinking").is_none());
    assert_eq!(requests[1].json()["thinking"]["type"], "adaptive");
}

#[test]
fn a_mid_stream_error_is_retried_as_its_type() {
    let setup = setup(Some("go"));
    let mut broken = anthropic_stream(&[Block::text(&["par"])], "end_turn", TOKENS);
    broken.truncate(4);
    broken.push(Frame::event(
        "error",
        &anthropic_error("overloaded_error", "Overloaded"),
    ));
    let fake = FakeProvider::start([Reply::sse(broken), text("ok")]);
    let (finished, before) = run_turn(&setup, &init_for(&setup, &fake));
    assert_eq!(finished["data"]["status"], "completed");
    let retries = retry_events(&before);
    assert_eq!(retries.len(), 1);
    assert_eq!(
        (&retries[0]["reason"], &retries[0]["discard_partial"]),
        (&json!("overloaded"), &json!(true))
    );
}

#[test]
fn the_attach_snapshot_and_an_interrupt_are_served_while_the_stream_is_quiet() {
    let setup = setup(Some("go"));
    let sid = setup.sid.clone();
    let fake = FakeProvider::start([held(LONG)]);
    let mut worker = spawn(&setup);
    worker.init(&init_for(&setup, &fake));
    worker.streaming();
    assert_eq!(worker.attempt_threads(), 1);
    thread::sleep(Duration::from_millis(200));

    let asked = Instant::now();
    worker.request("w1", "session.attach", &json!({"session": sid}));
    let snapshot = worker.ok("w1");
    assert!(asked.elapsed() < Duration::from_secs(1));
    assert_eq!(snapshot["inflight"]["step"], 1);
    assert_eq!(snapshot["inflight"]["text"], "working");

    let asked = Instant::now();
    worker.request("w2", "session.interrupt", &json!({"session": sid}));
    let (res, before) = worker.until("the interrupt answer", is_res("w2"));
    assert!(
        asked.elapsed() < Duration::from_secs(1),
        "{:?}",
        asked.elapsed()
    );
    assert_eq!(res["ok"], true);
    assert!(finished_interrupted(&before));
    let deadline = Instant::now() + Duration::from_secs(1);
    while worker.attempt_threads() > 0 {
        assert!(Instant::now() < deadline, "the attempt thread still runs");
        thread::sleep(Duration::from_millis(10));
    }
    assert!(worker.child.try_wait().expect("try_wait").is_none());
    assert_eq!(setup.last_state()["status"], "interrupted");
}

fn finished_interrupted(frames: &[Value]) -> bool {
    frames
        .iter()
        .any(|f| f["type"] == "turn.finished" && f["data"]["status"] == "interrupted")
}

#[test]
fn a_step_over_64_kib_shows_its_tail_and_the_bytes_left_out() {
    let setup = setup(Some("go"));
    let sid = setup.sid.clone();
    let piece = "0123456789abcdef".repeat(64);
    let mut fragments: Vec<String> = (0..80).map(|_| piece.clone()).collect();
    fragments[16].insert(23, 'é');
    fragments[79].push_str(" end of the first part");
    let first: Vec<&str> = fragments.iter().map(String::as_str).collect();
    let later = ["tail one", " tail two"];
    let mut frames = anthropic_stream(
        &[Block::text(&[first.as_slice(), &later[..]].concat())],
        "end_turn",
        TOKENS,
    );
    frames.insert(3 + first.len(), Frame::pause(Duration::from_secs(1)));
    let fake = FakeProvider::start([Reply::sse(frames)]);
    let whole: String = first.iter().chain(&later).copied().collect();
    let streamed: String = first.concat();

    let mut worker = spawn(&setup);
    worker.init(&init_for(&setup, &fake));
    worker.until("the last delta before the pause", |f| {
        is_event("agent.text")(f) && f["data"]["text"] == first[first.len() - 1]
    });
    worker.request("w1", "session.attach", &json!({"session": sid}));
    let snapshot = worker.ok("w1");
    let inflight = &snapshot["inflight"];
    let omitted = usize::try_from(inflight["text_omitted"].as_u64().expect("omitted count"))
        .expect("an omitted count in range");
    let shown = inflight["text"].as_str().expect("text");
    assert_eq!(omitted, 16_409);
    assert_eq!(omitted + shown.len(), streamed.len());
    assert!(shown.len() <= 64 << 10);
    assert_eq!(&streamed[omitted..], shown);
    assert_eq!(inflight["reasoning_omitted"], 0);

    let (added, before) = worker.until("the assistant item", |f| {
        is_event("item.added")(f) && f["data"]["item"]["kind"] == "assistant"
    });
    let mut rebuilt = shown.to_owned();
    for frame in &before {
        if is_event("agent.text")(frame) && frame["data"].get("final").is_none() {
            rebuilt.push_str(frame["data"]["text"].as_str().expect("delta"));
        }
    }
    assert_eq!(rebuilt, &whole[omitted..]);
    assert_eq!(item_text(&added["data"]["item"]), whole);
}

const EMPTY_NOTE: &str =
    "Your previous response was empty. Continue the task or provide your final answer.";
const LENGTH_NOTE: &str = "Your previous response hit the output token limit before finishing. Continue from where it stopped.";
const CUT_NOTE: &str = "[your last tool call was cut off by the output limit; make smaller calls]";

fn notes(setup: &Setup) -> Vec<Value> {
    setup
        .records_of("user")
        .into_iter()
        .filter(|r| r["origin"] == "note" && r.get("listener").is_none())
        .collect()
}

fn recovered_messages(setup: &Setup, body: &Value) -> Vec<Value> {
    let mut sent = messages(body);
    let before = sent.len();
    for record in setup.records_of("user").iter().rev() {
        if record["origin"] == "note"
            && record["listener"]["active"].is_string()
            && sent
                .last()
                .is_some_and(|m| message_text(m) == item_text(record))
        {
            assert_eq!(sent.pop().expect("listener update")["role"], "user");
        }
    }
    assert!(sent.len() < before, "missing listener update");
    sent
}

fn check_continuation_cap(reply: Reply, reason: &str, stop: &str, note: &str) {
    let setup = setup(Some("go"));
    let fake = FakeProvider::start(vec![reply; 4]);
    fake.push(text("unexpected fifth request"));
    let (finished, _) = run_turn(&setup, &init_for(&setup, &fake));
    assert_eq!(finished["data"]["status"], "failed");
    assert_eq!(finished["data"]["error"]["kind"], reason);
    assert_eq!(finished["data"]["stop"], stop);
    assert_eq!(finished["data"]["usage"]["output_tokens"], 16);
    assert_eq!(setup.last_state()["reason"], reason);
    let requests = fake.requests();
    assert_eq!(requests.len(), 4);
    let notes = notes(&setup);
    assert_eq!(notes.len(), 3);
    for (i, row) in notes.iter().enumerate() {
        assert_eq!(row["for_step"], i + 1);
        assert_eq!(row["continuation"], i + 1);
        assert_eq!(item_text(row), note);
        let sent = messages(&requests[i + 1].json());
        let last = sent.last().expect("continuation");
        assert_eq!(last["role"], "user");
        assert!(message_text(last).ends_with(note));
    }
}

fn empty_reply() -> Reply {
    Reply::sse(anthropic_stream(&[], "end_turn", TOKENS))
}

fn length(blocks: &[Block]) -> Reply {
    Reply::sse(anthropic_stream(blocks, "max_tokens", TOKENS))
}

fn complete_call() -> Block {
    Block::call("whole", "shell", &[r#"{"command":"printf ran"}"#])
}

#[test]
fn empty_reply_fails_after_three_continuations() {
    check_continuation_cap(empty_reply(), "empty_reply", "end", EMPTY_NOTE);
    for (dialect, first, failed, reason) in [
        (
            Dialect::Anthropic,
            anthropic_stream(&[complete_call()], "tool_use", TOKENS),
            anthropic_stream(&[], "refusal", TOKENS),
            "refusal",
        ),
        (
            Dialect::Chat,
            chat_stream(&[complete_call()], "tool_calls", TOKENS),
            chat_stream(
                &[
                    Block::text(&["partial"]),
                    Block::call("error", "shell", &[r#"{"command":"touch unexpected"}"#]),
                ],
                "error",
                TOKENS,
            ),
            "provider",
        ),
    ] {
        let setup = setup(Some("go"));
        let fake = FakeProvider::start([Reply::sse(first), Reply::sse(failed), text("unexpected")]);
        let provider = profile_on(&fake.base_url(), dialect);
        let (finished, _) = run_turn(&setup, &init_frame(&setup, Some(provider), None, limits()));
        assert_eq!(finished["data"]["status"], "failed");
        assert_eq!(finished["data"]["error"]["kind"], reason);
        assert!(finished["data"].get("stop").is_none());
        assert_eq!(fake.requests().len(), 2);
        assert!(notes(&setup).is_empty());
        assert_eq!(setup.records_of("assistant").len(), 1);
        assert_eq!(setup.records_of("tool_result").len(), 1);
        assert!(!setup.tmp.path().join("unexpected").exists());
    }
}

#[test]
fn output_limit_fails_after_three_continuations() {
    for block in [
        Block::thinking(&["thinking"], "sig"),
        Block::text(&["partial"]),
    ] {
        check_continuation_cap(length(&[block]), "output_limit", "length", LENGTH_NOTE);
    }
    let setup = setup(Some("go"));
    let fake = FakeProvider::start([
        empty_reply(),
        length(&[complete_call()]),
        empty_reply(),
        text("done"),
    ]);
    let (finished, _) = run_turn(&setup, &init_for(&setup, &fake));
    assert_eq!(finished["data"]["status"], "completed");
    let notes = notes(&setup);
    assert_eq!(notes.len(), 2);
    assert_eq!(notes[0]["for_step"], 1);
    assert_eq!(notes[1]["for_step"], 3);
    assert_eq!(notes[1]["continuation"], 1);
    let requests = fake.requests();
    assert_eq!(requests.len(), 4);
    assert!(sent_result(&requests[2].json(), "whole").contains("ran"));
}

fn crash_step(setup: &Setup, fake: &FakeProvider, boundary: &str) {
    use std::os::unix::process::ExitStatusExt;

    let mut worker = spawn_with(setup, |cmd| {
        cmd.env("CTX_AGENT_TEST_CRASH_AFTER", boundary);
    });
    worker.send(&init_for(setup, fake));
    assert_eq!(worker.wait_exit().signal(), Some(9), "{boundary}");
    assert_eq!(setup.last_state()["state"], "running");
}

fn recover_with_supervisor(setup: &mut Setup, fake: &FakeProvider, pause: bool) {
    drop(setup.lock.take());
    let config = setup.tmp.path().join("config.toml");
    fs::write(
        &config,
        format!(
            r#"default_provider = "fake"
[providers.fake]
dialect = "anthropic"
base_url = "{}"
default_model = "fake-model"
"#,
            fake.base_url()
        ),
    )
    .expect("config");
    fs::set_permissions(&config, fs::Permissions::from_mode(0o600)).expect("private config");
    let requests = fake.requests().len();
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_ctx-agent"));
    cmd.args(["serve", "--listen", "127.0.0.1:0", "--config"])
        .arg(config)
        .arg("--state-dir")
        .arg(setup.state.path())
        .env("HOME", setup.tmp.path());
    let mut supervisor = piped(cmd);
    if pause {
        assert_eq!(fake.wait_requests(requests + 1, WAIT).len(), requests + 1);
    } else {
        let deadline = Instant::now() + WAIT;
        while setup.last_state()["state"] == "running" {
            assert!(supervisor.child.try_wait().expect("status").is_none());
            assert!(Instant::now() < deadline, "turn did not finish");
            thread::sleep(Duration::from_millis(10));
        }
    }
    let pid = Pid::from_raw(supervisor.child.id().try_into().expect("pid"));
    kill(pid, Signal::SIGTERM).expect("stop supervisor");
    assert!(supervisor.wait_exit().success());
}

fn check_recovered_note(reply: Reply, boundary: &str, note: Option<&str>, has_call: bool) {
    let mut setup = setup(Some("go"));
    let fake = FakeProvider::start([reply, held(LONG), text("done")]);
    crash_step(&setup, &fake, boundary);
    assert_eq!(fake.requests().len(), 1);
    assert!(notes(&setup).is_empty());
    let before = setup.records();
    let last = before.last().expect("step");
    if has_call && boundary != "assistant_calls" {
        assert_eq!(last["k"], "tool_result");
        assert_eq!(last["ok"], true);
    } else {
        assert_eq!(last["step"], 1);
        if last["k"] == "step_outcome" {
            let pending = match note {
                Some(CUT_NOTE) => "cut_call",
                Some(LENGTH_NOTE) => "output_limit",
                _ => "empty_reply",
            };
            assert_eq!(last["pending"], pending);
            assert_eq!(last["usage"], step_usage());
        } else {
            assert_eq!(last["k"], "assistant");
            assert_eq!(last["cut_call"], note == Some(CUT_NOTE));
        }
    }
    recover_with_supervisor(&mut setup, &fake, true);
    assert_eq!(setup.records_of("recovery")[0]["kind"], "attempt");
    let first = notes(&setup);
    assert_eq!(first.len(), usize::from(note.is_some()));
    if let Some(text) = note {
        assert_eq!(item_text(&first[0]), text);
        assert_eq!(first[0]["for_step"], 1);
        if text == CUT_NOTE {
            assert!(first[0].get("continuation").is_none());
        } else {
            assert_eq!(first[0]["continuation"], 1);
        }
    }
    if has_call {
        let results = setup.records_of("tool_result");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0]["call_id"], "whole");
        if boundary == "assistant_calls" {
            assert_eq!(item_text(&results[0]), INTERRUPTED_CALL);
        }
        if let Some(note) = first.first() {
            assert!(results[0]["id"].as_u64() < note["id"].as_u64());
        }
    }
    recover_with_supervisor(&mut setup, &fake, false);
    assert_eq!(setup.records_of("recovery")[1]["kind"], "graceful_stop");
    assert_eq!(setup.records_of("recovery")[2]["kind"], "graceful_resume");
    assert_eq!(notes(&setup), first);
    assert_eq!(setup.last_state()["state"], "completed");
    assert_eq!(setup.last_state()["usage"]["output_tokens"], 8);
    assert_eq!(
        setup.records_of("assistant").last().expect("answer")["step"],
        2
    );
    let requests = fake.requests();
    assert_eq!(requests.len(), 3);
    for request in &requests[1..] {
        let body = request.json();
        let sent = recovered_messages(&setup, &body);
        let last = sent.last().expect("resumed prompt");
        assert_eq!(last["role"], "user");
        if let Some(text) = note {
            assert!(message_text(last).ends_with(text));
        }
        if has_call {
            assert!(results_follow_their_calls(&body));
            assert!(!sent_result(&body, "whole").is_empty());
        }
    }
}

#[test]
fn resume_after_truncated_length_and_cut_call_recovery() {
    let cut = Block::call("cut", "write", &[r#"{"path":"unfinished"#]);
    for (blocks, has_call) in [
        (vec![cut.clone()], false),
        (vec![Block::text(&["Writing it."]), cut.clone()], false),
        (vec![complete_call(), cut.clone()], true),
    ] {
        check_recovered_note(length(&blocks), "step_1", Some(CUT_NOTE), has_call);
    }
    check_recovered_note(
        length(&[complete_call(), cut]),
        "assistant_calls",
        Some(CUT_NOTE),
        true,
    );
    check_recovered_note(length(&[complete_call()]), "assistant_calls", None, true);
    check_recovered_note(length(&[complete_call()]), "tool_result", None, true);
    for (reply, note, reason) in [
        (
            length(&[Block::text(&["partial"])]),
            LENGTH_NOTE,
            "output_limit",
        ),
        (
            length(&[Block::thinking(&["thinking"], "sig")]),
            LENGTH_NOTE,
            "output_limit",
        ),
        (empty_reply(), EMPTY_NOTE, "empty_reply"),
    ] {
        check_recovered_note(reply.clone(), "step_1", Some(note), false);
        for damaged in [false, true] {
            let mut setup = setup(Some("go"));
            let fake = FakeProvider::start(vec![reply.clone(); 4]);
            fake.push(text("unexpected fifth request"));
            crash_step(&setup, &fake, "step_4");
            assert_eq!(setup.records().last().expect("step")["step"], 4);
            assert_eq!(notes(&setup).len(), 3);
            if damaged {
                let path = setup.dir().join("transcript.jsonl");
                let original = fs::read_to_string(&path).expect("transcript");
                let corrupt = original.replace(r#""continuation":3"#, r#""continuation":"bad""#);
                assert_ne!(original, corrupt);
                fs::write(path, corrupt).expect("damage the third note");
            }
            recover_with_supervisor(&mut setup, &fake, false);
            assert_eq!(setup.records_of("recovery")[0]["kind"], "attempt");
            assert_eq!(fake.requests().len(), 4, "{reason}, damaged={damaged}");
            assert_eq!(setup.last_state()["reason"], reason);
            assert_eq!(setup.last_state()["usage"]["output_tokens"], 16);
            assert_eq!(notes(&setup).len(), 3);
        }
    }
}

fn recover_copied_continuation(count: usize) {
    let mut setup = setup(Some("go"));
    finished_turn(&setup, 1, &[12_000]);
    let partial = Block::text(&["partial"]);
    let fake = FakeProvider::start(vec![length(std::slice::from_ref(&partial)); count - 1]);
    fake.push(Reply::sse(anthropic_stream(
        &[partial],
        "max_tokens",
        usage_of(21_000, 20),
    )));
    fake.push(answer("SUMMARY", 300));
    fake.push(held(LONG));
    fake.push(text("done"));
    let provider = windowed(&fake.base_url(), 32_768, 8192, false);
    let config = Compaction {
        keep_recent_tokens: 1_000,
        ..Compaction::default()
    };
    let mut worker = spawn(&setup);
    worker.init(&init_compaction(&setup, provider, &config));
    assert_eq!(fake.wait_requests(count + 2, WAIT).len(), count + 2);
    worker.kill();
    let compaction = &setup.records_of("compaction")[0];
    assert_eq!(compaction["turn_continuations"], count);
    assert_eq!(compaction["turn_step"], count);
    let last = setup.records_of("assistant").pop().expect("retained text");
    assert_eq!(last["step"], count);
    assert_eq!(last["stop"], "length");
    let path = setup.dir().join("transcript.jsonl");
    let original = fs::read_to_string(&path).expect("transcript");
    let damaged = original.replace(
        &format!(r#""continuation":{count}"#),
        r#""continuation":"bad""#,
    );
    assert_ne!(original, damaged);
    fs::write(path, damaged).expect("damage copied note");

    recover_with_supervisor(&mut setup, &fake, false);
    let requests = fake.requests();
    assert_eq!(requests.len(), count + 3);
    let restored = notes(&setup).pop().expect("restored note");
    assert_eq!(restored["for_step"], count);
    assert_eq!(restored["continuation"], count);
    assert_eq!(item_text(&restored), LENGTH_NOTE);
    assert_eq!(
        recovered_messages(&setup, &requests[count + 2].json()),
        messages(&requests[count + 1].json())
    );
    assert_eq!(setup.last_state()["state"], "completed");
    assert_eq!(
        setup.records_of("assistant").pop().expect("answer")["step"],
        count + 1
    );
}

#[test]
fn recovery_restores_the_first_copied_continuation() {
    recover_copied_continuation(1);
}

#[test]
fn recovery_restores_the_third_copied_continuation() {
    recover_copied_continuation(3);
}

#[test]
fn recovery_counts_a_step_note_even_when_its_continuation_regresses() {
    let mut setup = setup(Some("go"));
    let fake = FakeProvider::start([
        empty_reply(),
        empty_reply(),
        empty_reply(),
        held(LONG),
        empty_reply(),
        text("unexpected fifth step"),
    ]);
    let mut worker = spawn(&setup);
    worker.init(&init_for(&setup, &fake));
    assert_eq!(fake.wait_requests(4, WAIT).len(), 4);
    worker.kill();

    let path = setup.dir().join("transcript.jsonl");
    let original = fs::read_to_string(&path).expect("transcript");
    let damaged = original.replace(r#""continuation":3"#, r#""continuation":2"#);
    assert_ne!(original, damaged);
    fs::write(path, damaged).expect("lower the third count");
    let before = notes(&setup);
    assert_eq!(before[2]["for_step"], 3);
    assert_eq!(before[2]["continuation"], 2);

    recover_with_supervisor(&mut setup, &fake, false);
    let requests = fake.requests();
    assert_eq!(requests.len(), 5, "only the interrupted request is retried");
    assert_eq!(
        messages(&requests[3].json()),
        recovered_messages(&setup, &requests[4].json())
    );
    assert_eq!(setup.last_state()["reason"], "empty_reply");
    assert_eq!(setup.last_state()["status"], "failed");
    assert_eq!(setup.records_of("step_outcome").len(), 4);
    assert_eq!(notes(&setup), before);
}

#[test]
fn recovery_sends_a_repaired_result_before_a_surviving_note() {
    let mut setup = setup(Some("go"));
    let fake = FakeProvider::start([
        Reply::sse(anthropic_stream(&[complete_call()], "tool_use", TOKENS)),
        empty_reply(),
        held(LONG),
        held(LONG),
        text("done"),
    ]);
    let mut worker = spawn(&setup);
    worker.init(&init_for(&setup, &fake));
    assert_eq!(fake.wait_requests(3, WAIT).len(), 3);
    worker.kill();

    let before = notes(&setup);
    assert_eq!(before[0]["for_step"], 2);
    let path = setup.dir().join("transcript.jsonl");
    let original = fs::read_to_string(&path).expect("transcript");
    let damaged = original.replace(r#""ok":true"#, r#""ok":null"#);
    assert_ne!(original, damaged);
    fs::write(&path, &damaged).expect("damage the tool result");

    recover_with_supervisor(&mut setup, &fake, true);
    recover_with_supervisor(&mut setup, &fake, false);
    assert_eq!(setup.last_state()["state"], "completed");
    assert!(
        fs::read_to_string(path)
            .expect("transcript")
            .starts_with(&damaged)
    );
    assert_eq!(notes(&setup), before);
    let results = setup.records_of("tool_result");
    assert_eq!(results.len(), 2);
    assert_eq!(item_text(&results[1]), INTERRUPTED_CALL);
    assert!(results[1]["id"].as_u64() > before[0]["id"].as_u64());
    let requests = fake.requests();
    assert_eq!(requests.len(), 5);
    for request in &requests[3..] {
        let sent = recovered_messages(&setup, &request.json());
        let [call, result, note] = sent.last_chunk().expect("tool exchange and note");
        assert_eq!(call["role"], "assistant");
        assert_eq!(call["content"][0]["type"], "tool_use");
        assert_eq!(call["content"][0]["id"], "whole");
        assert_eq!(result["role"], "user");
        assert_eq!(result["content"][0]["type"], "tool_result");
        assert_eq!(result["content"][0]["tool_use_id"], "whole");
        assert_eq!(result["content"][0]["is_error"], true);
        assert_eq!(message_text(result), INTERRUPTED_CALL);
        assert_eq!(note["role"], "user");
        assert_eq!(message_text(note), EMPTY_NOTE);
    }
}

#[test]
fn a_cut_call_waits_for_durable_results_before_retrying() {
    for boundary in ["cut_call_note", "interrupted_calls"] {
        let setup = setup(Some("go"));
        let cut = Block::call("cut", "write", &["{"]);
        let fake = FakeProvider::start([length(&[complete_call(), cut]), text("done")]);
        let provider = profile(&fake.base_url());
        let interrupted = boundary == "interrupted_calls";
        if interrupted {
            crash_step(&setup, &fake, "assistant_calls");
        }
        let mut worker = spawn_with(&setup, |cmd| {
            cmd.env("CTX_AGENT_TEST_SYNC_EIO", boundary);
        });
        if interrupted {
            worker.send(&resume_frame(&setup, provider.clone()));
            let (init, _) = worker.until("init failure", is_res("w0"));
            assert_eq!(init["ok"], false);
            assert!(!worker.wait_exit().success());
        } else {
            worker.init(&init_for(&setup, &fake));
            let (end, _) = worker.until("storage failure", is_event("turn.finished"));
            assert_eq!(end["data"]["error"]["kind"], "storage");
            assert!(worker.wait_exit().success());
        }
        assert!(notes(&setup).is_empty());
        assert_eq!(fake.requests().len(), 1);
        assert_eq!(setup.records_of("tool_result").len(), 1);
        let (end, _) = run_turn(&setup, &resume_frame(&setup, provider));
        assert_eq!(end["data"]["status"], "completed");
        assert_eq!(setup.records_of("tool_result").len(), 1);
        assert_eq!(notes(&setup).len(), 1);
        assert_eq!(item_text(&notes(&setup)[0]), CUT_NOTE);
        assert_eq!(fake.requests().len(), 2);
    }
}

/// A step that writes `text`, then a tool call the output limit cuts.
fn cut_call(text: &str) -> Reply {
    let event = |data: Value| Frame::event(data["type"].as_str().unwrap_or_default(), &data);
    Reply::sse([
        event(
            json!({"type": "message_start", "message": {"usage": {"input_tokens": 10, "output_tokens": 1}}}),
        ),
        event(
            json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        ),
        event(
            json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}}),
        ),
        event(json!({"type": "content_block_stop", "index": 0})),
        event(json!({"type": "content_block_start", "index": 1,
                     "content_block": {"type": "tool_use", "id": "toolu_x", "name": "write", "input": {}}})),
        event(json!({"type": "content_block_delta", "index": 1,
                     "delta": {"type": "input_json_delta", "partial_json": "{\"path\": \"/tmp/a"}})),
        event(json!({"type": "content_block_stop", "index": 1})),
        event(
            json!({"type": "message_delta", "delta": {"stop_reason": "max_tokens"}, "usage": {"output_tokens": 4}}),
        ),
        event(json!({"type": "message_stop"})),
    ])
}

#[test]
fn a_cut_call_runs_another_step_and_the_step_cap_holds_across_a_kill() {
    let setup = setup(Some("go"));
    let limits = Limits {
        max_steps_per_turn: 2,
        ..limits()
    };
    let fake = FakeProvider::start([cut_call("one"), held(LONG), cut_call("two")]);
    let mut first = spawn(&setup);
    first.init(&init_frame(
        &setup,
        Some(profile(&fake.base_url())),
        None,
        limits.clone(),
    ));
    let (note, _) = first.until("the note", |f| {
        is_event("item.added")(f) && f["data"]["item"]["origin"] == "note"
    });
    assert_eq!(
        note["data"]["item"]["content"],
        json!([{"type": "text", "text": CUT_NOTE}])
    );
    first.streaming();
    first.request("w1", "session.attach", &json!({"session": setup.sid}));
    assert_eq!(first.ok("w1")["inflight"]["step"], 2);
    first.kill();

    let mut worker = spawn(&setup);
    worker.init(&resume_frame_with(
        &setup,
        profile(&fake.base_url()),
        limits,
    ));
    let (finished, _) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["status"], "failed");
    assert_eq!(
        finished["data"]["error"],
        json!({"kind": "step_limit", "message": "the turn reached max_steps_per_turn (2 steps)"})
    );
    assert_eq!(finished["data"]["stop"], "length");
    let steps: Vec<(Value, String)> = setup
        .records_of("assistant")
        .iter()
        .map(|a| (a["step"].clone(), item_text(a)))
        .collect();
    assert_eq!(
        steps,
        [(json!(1), "one".to_owned()), (json!(2), "two".to_owned())]
    );
    let stored = &setup.records_of("assistant")[0];
    assert_eq!(stored["parts"].as_array().map(Vec::len), Some(1));
    let requests = fake.requests();
    assert_eq!(requests.len(), 3);
    let resumed = requests[2].json();
    let messages = resumed["messages"].as_array().expect("messages");
    assert_eq!(
        messages.last().map(|m| m["content"][0]["text"].clone()),
        Some(json!(
            "[your last tool call was cut off by the output limit; make smaller calls]"
        ))
    );
    assert_eq!(setup.last_state()["reason"], "step_limit");
}

#[test]
fn a_turn_over_turn_max_s_times_out() {
    let setup = setup(Some("go"));
    let fake = FakeProvider::start([held(LONG)]);
    let limits = Limits {
        turn_max_s: 1,
        ..limits()
    };
    let (finished, _) = run_turn(
        &setup,
        &init_frame(&setup, Some(profile(&fake.base_url())), None, limits),
    );
    assert_eq!(finished["data"]["status"], "timeout");
    assert_eq!(
        finished["data"]["error"],
        json!({"kind": "turn_timeout", "message": "the turn ran longer than turn_max_s (1 s)"})
    );
    assert_eq!(setup.last_state()["reason"], "turn_timeout");
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// Terminates TLS with the test server certificate and passes each
/// request on to `target` over plain TCP, the response back.
struct TlsFront {
    port: u16,
}

impl TlsFront {
    fn start(target: String) -> Self {
        Self::early(target, 0)
    }

    /// The first `early` connections get a certificate that is valid from
    /// the year 2100: the client's clock is behind until then.
    fn early(target: String, early: usize) -> Self {
        let config = |cert: &str| {
            let certs: Vec<CertificateDer<'static>> = CertificateDer::pem_file_iter(fixture(cert))
                .expect("cert file")
                .map(|c| c.expect("cert"))
                .collect();
            let key = PrivateKeyDer::from_pem_file(fixture("test-server-key.pem")).expect("key");
            let provider = Arc::new(rustls::crypto::ring::default_provider());
            let config = ServerConfig::builder_with_provider(provider)
                .with_safe_default_protocol_versions()
                .expect("versions")
                .with_no_client_auth()
                .with_single_cert(certs, key)
                .expect("server config");
            Arc::new(config)
        };
        let configs = [
            config("test-server-cert.pem"),
            config("test-server-cert-2100.pem"),
        ];
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("a loopback port");
        let port = listener.local_addr().expect("address").port();
        thread::spawn(move || {
            for (at, stream) in listener.incoming().enumerate() {
                let Ok(stream) = stream else {
                    return;
                };
                let config = Arc::clone(&configs[usize::from(at < early)]);
                let target = target.clone();
                thread::spawn(move || {
                    let Ok(conn) = ServerConnection::new(config) else {
                        return;
                    };
                    let _ = relay(StreamOwned::new(conn, stream), &target);
                });
            }
        });
        Self { port }
    }
}

/// Reads one request off `tls`, sends it to `target` and copies the
/// response back until `target` closes.
fn relay(mut tls: StreamOwned<ServerConnection, TcpStream>, target: &str) -> std::io::Result<()> {
    let mut request = Vec::new();
    let mut byte = [0; 1];
    while !request.ends_with(b"\r\n\r\n") {
        if tls.read(&mut byte)? == 0 {
            return Ok(());
        }
        request.push(byte[0]);
    }
    let head = String::from_utf8_lossy(&request).to_ascii_lowercase();
    let length: usize = head
        .lines()
        .find_map(|line| line.strip_prefix("content-length:"))
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(0);
    let mut body = vec![0; length];
    tls.read_exact(&mut body)?;
    let mut upstream = TcpStream::connect(target)?;
    upstream.write_all(&request)?;
    upstream.write_all(&body)?;
    let mut chunk = [0; 8192];
    loop {
        let n = upstream.read(&mut chunk)?;
        if n == 0 {
            break;
        }
        tls.write_all(&chunk[..n])?;
        tls.flush()?;
    }
    tls.conn.send_close_notify();
    tls.flush()?;
    let _ = tls.sock.shutdown(Shutdown::Both);
    Ok(())
}

#[test]
fn a_provider_over_https_is_trusted_through_ssl_cert_file() {
    let fake = FakeProvider::start([text("secure")]);
    let target = fake.base_url().trim_start_matches("http://").to_owned();
    let front = TlsFront::start(target);
    let https = profile(&format!("https://localhost:{}", front.port));

    let trusted = setup(Some("go"));
    let mut worker = spawn_with(&trusted, |c| {
        c.env("SSL_CERT_FILE", fixture("test-ca.pem"));
    });
    worker.init(&init_frame(&trusted, Some(https.clone()), None, limits()));
    let (finished, _) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["status"], "completed");
    assert_eq!(item_text(&trusted.records_of("assistant")[0]), "secure");
    assert_eq!(fake.requests().len(), 1);

    let untrusted = setup(Some("go"));
    let empty = untrusted.tmp.path().join("empty.pem");
    fs::write(&empty, "").expect("empty bundle");
    let retry = Retry {
        max_attempts: 1,
        ..Retry::default()
    };
    let frame = init_retry(&untrusted, https, &retry);
    let mut worker = spawn_with(&untrusted, |c| {
        c.env("SSL_CERT_FILE", &empty);
    });
    worker.init(&frame);
    let (finished, _) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["status"], "failed");
    let message = finished["data"]["error"]["message"]
        .as_str()
        .expect("message");
    assert!(message.contains("certificate"), "{message}");
    assert_eq!(fake.requests().len(), 1);
}

/// The origin and key of a proxy that serves the Messages and Responses
/// APIs: `CTX_LIVE_PROXY_ORIGIN` is its origin, without `/v1`, and
/// `CTX_LIVE_PROXY_KEY` its key.
fn live_proxy() -> (String, String) {
    let origin = std::env::var("CTX_LIVE_PROXY_ORIGIN")
        .unwrap_or_else(|_| unreachable!("set CTX_LIVE_PROXY_ORIGIN to the proxy origin"));
    let key = std::env::var("CTX_LIVE_PROXY_KEY")
        .unwrap_or_else(|_| unreachable!("set CTX_LIVE_PROXY_KEY to the proxy key"));
    (origin, key)
}

#[test]
#[ignore = "calls a live provider"]
fn anthropic_text_turn() {
    let (origin, key) = live_proxy();
    let setup = live_setup();
    let mut live = profile(&origin);
    live.provider.api_key = Some(Secret::new(key));
    live.provider.default_model = Some("claude-sonnet-5-5".into());
    let mut worker = spawn(&setup);
    worker.init(&init_frame(&setup, Some(live), None, limits()));
    let (finished, before) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["status"], "completed", "{finished}");
    let usage = before
        .iter()
        .find(|f| f["type"] == "usage")
        .expect("a usage event");
    assert_eq!(usage["data"]["model"], "claude-sonnet-5-5");
    assert!(
        usage["data"]["output_tokens"]
            .as_u64()
            .is_some_and(|n| n > 0)
    );
    assert_eq!(usage["data"]["estimated"], false);
    let assistant = &setup.records_of("assistant")[0];
    assert!(!item_text(assistant).trim().is_empty());
}

/// A read the model is told to do and the edit after it, on a live
/// provider: the file changes as asked and the turn completes.
#[test]
#[ignore = "calls a live provider"]
fn anthropic_tool_turn() {
    let (origin, key) = live_proxy();
    let setup = setup_with(
        "claude-sonnet-5-5",
        Some(
            "Read notes.txt, then use the edit tool to replace beta with gamma in it. Then reply done.",
        ),
    );
    let notes = setup.tmp.path().join("notes.txt");
    fs::write(&notes, "alpha\nbeta\n").expect("notes");
    let mut live = profile(&origin);
    live.provider.api_key = Some(Secret::new(key));
    live.provider.default_model = Some("claude-sonnet-5-5".into());
    let mut worker = spawn(&setup);
    worker.init(&init_frame(&setup, Some(live), None, limits()));
    let (finished, _) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["status"], "completed", "{finished}");
    assert_eq!(fs::read_to_string(&notes).expect("notes"), "alpha\ngamma\n");
    let results = setup.records_of("tool_result");
    let ran = |tool: &str| results.iter().any(|r| r["name"] == tool && r["ok"] == true);
    assert!(ran("read") && ran("edit"), "{results:#?}");
}

/// The `fake` profile on `dialect` at `base_url`.
fn profile_on(base_url: &str, dialect: Dialect) -> ResolvedProvider {
    let mut resolved = profile(base_url);
    resolved.provider.dialect = dialect;
    resolved
}

/// The types of the events from the turn's start on, without the internal
/// frames and the session states.
fn turn_events(frames: &[Value]) -> Vec<String> {
    let start = frames
        .iter()
        .position(|f| f["type"] == "turn.started")
        .expect("turn start");
    frames[start..]
        .iter()
        .filter_map(|f| f["type"].as_str())
        .filter(|t| !t.starts_with("internal.") && *t != "session.state")
        .map(str::to_owned)
        .collect()
}

/// The data of the text and reasoning events, in order.
fn shown(frames: &[Value]) -> Vec<Value> {
    frames
        .iter()
        .filter(|f| f["type"] == "agent.text" || f["type"] == "agent.reasoning")
        .map(|f| f["data"].clone())
        .collect()
}

#[test]
fn a_chat_binding_runs_a_tool_turn_with_events_in_order() {
    let setup = setup(Some("what do the notes say"));
    fs::write(setup.tmp.path().join("notes.txt"), "alpha\n").expect("notes");
    let fake = FakeProvider::start([
        Reply::sse(chat_stream(
            &[
                Block::thinking(&["look"], ""),
                Block::call("call_r", "read", &[r#"{"path": "#, r#""notes.txt"}"#]),
            ],
            "tool_calls",
            TOKENS,
        )),
        Reply::sse(chat_stream(&[Block::text(&["al", "pha"])], "stop", TOKENS)),
    ]);
    let mut worker = spawn(&setup);
    worker.init(&init_frame(
        &setup,
        Some(profile_on(&fake.base_url(), Dialect::Chat)),
        None,
        limits(),
    ));
    let (finished, frames) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["status"], "completed", "{finished}");
    assert_eq!(finished["data"]["stop"], "end");
    assert_eq!(
        turn_events(&frames),
        [
            "turn.started",
            "item.added",
            "agent.reasoning",
            "agent.reasoning",
            "item.added",
            "usage",
            "context.usage",
            "tool.started",
            "tool.finished",
            "item.added",
            "agent.text",
            "agent.text",
            "agent.text",
            "item.added",
            "usage",
            "context.usage",
        ]
    );
    assert_eq!(
        shown(&frames),
        [
            json!({"agent_id": setup.sid, "summary": "look"}),
            json!({"agent_id": setup.sid, "summary": "look", "final": true}),
            json!({"agent_id": setup.sid, "text": "al"}),
            json!({"agent_id": setup.sid, "text": "pha"}),
            json!({"agent_id": setup.sid, "text": "alpha", "final": true}),
        ]
    );
    assert_eq!(
        finished_call(&frames, "call_r"),
        json!({"call_id": "call_r", "ok": true, "result": "     1\talpha"})
    );
    let assistant = &setup.records_of("assistant")[0];
    assert_eq!(assistant["dialect"], "chat");
    assert_eq!(assistant["stop"], "tool_use");
    assert_eq!(
        assistant["native"]["json"],
        json!({"role": "assistant", "content": null, "reasoning_content": "look",
               "tool_calls": [{"id": "call_r", "type": "function",
                               "function": {"name": "read", "arguments": "{\"path\": \"notes.txt\"}"}}]})
    );
    check_chat_requests(&fake);
}

/// The Chat requests of the turn: the tools wrapped as functions, the
/// usage option, and the call and its result replayed in the second.
fn check_chat_requests(fake: &FakeProvider) {
    let requests = fake.requests();
    assert_eq!(requests.len(), 2);
    for request in &requests {
        assert_eq!(request.path, "/chat/completions");
        let body = request.json();
        let names: Vec<&str> = body["tools"]
            .as_array()
            .expect("tools")
            .iter()
            .filter_map(|t| t["function"]["name"].as_str())
            .collect();
        assert_eq!(names, TOOL_NAMES);
        assert_eq!(body["tool_choice"], "auto");
        assert_eq!(body["stream_options"], json!({"include_usage": true}));
    }
    let second = requests[1].json();
    let messages = second["messages"].as_array().expect("messages");
    assert_eq!(messages[0]["role"], "system");
    assert!(
        messages[0]["content"]
            .as_str()
            .is_some_and(|s| s.starts_with("You are ctx-agent"))
    );
    assert_eq!(
        messages[1..],
        [
            json!({"role": "user", "content": "<environment>\n</environment>"}),
            json!({"role": "user", "content": "what do the notes say"}),
            json!({"role": "assistant", "content": null, "tool_calls": [
                {"id": "call_r", "type": "function",
                 "function": {"name": "read", "arguments": "{\"path\": \"notes.txt\"}"}}]}),
            json!({"role": "tool", "tool_call_id": "call_r", "content": "     1\talpha"}),
        ]
    );
}

/// A read the model is told to do and the answer after it, on the Chat
/// dialect at `openrouter.ai`: `OPENROUTER_API_KEY` is the key.
#[test]
#[ignore = "calls a live provider"]
fn chat_tool_turn() {
    let key = std::env::var("OPENROUTER_API_KEY")
        .unwrap_or_else(|_| unreachable!("set OPENROUTER_API_KEY to an OpenRouter API key"));
    let model = "openai/gpt-4.1-nano";
    let setup = setup_with(
        model,
        Some("Use the read tool to read notes.txt, then reply with the word it contains."),
    );
    fs::write(setup.tmp.path().join("notes.txt"), "pineapple\n").expect("notes");
    let mut live = profile_on("https://openrouter.ai/api/v1", Dialect::Chat);
    live.provider.api_key = Some(Secret::new(key));
    live.provider.default_model = Some(model.into());
    let mut worker = spawn(&setup);
    worker.init(&init_frame(&setup, Some(live), None, limits()));
    let (finished, _) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["status"], "completed", "{finished}");
    let results = setup.records_of("tool_result");
    assert!(
        results
            .iter()
            .any(|r| r["name"] == "read" && r["ok"] == true),
        "{results:#?}"
    );
    let assistants = setup.records_of("assistant");
    assert!(assistants.iter().all(|a| a["dialect"] == "chat"));
    let answer = assistants.last().expect("an answer");
    assert!(!item_text(answer).trim().is_empty(), "{answer:#?}");
}

/// One Responses step that reasons `summary` and calls `read` on `path`.
fn reasoned_read(summary: &str, encrypted: &str, call_id: &str, path: &str) -> Reply {
    let args = format!(r#"{{"path": "{path}"}}"#);
    Reply::sse(responses_stream(
        &[
            Block::thinking(&[summary], encrypted),
            Block::call(call_id, "read", &[&args]),
        ],
        TOKENS,
    ))
}

#[test]
fn a_responses_binding_runs_two_tool_rounds_with_events_in_order() {
    let setup = setup(Some("what do the notes say"));
    fs::write(setup.tmp.path().join("notes.txt"), "see more.txt\n").expect("notes");
    fs::write(setup.tmp.path().join("more.txt"), "alpha\n").expect("more");
    let fake = FakeProvider::start([
        reasoned_read("look", "enc-1", "call_1", "notes.txt"),
        reasoned_read("again", "enc-2", "call_2", "more.txt"),
        Reply::sse(responses_stream(&[Block::text(&["al", "pha"])], TOKENS)),
    ]);
    let mut worker = spawn(&setup);
    worker.init(&init_frame(
        &setup,
        Some(profile_on(&fake.base_url(), Dialect::Responses)),
        None,
        limits(),
    ));
    let (finished, frames) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["status"], "completed", "{finished}");
    assert_eq!(finished["data"]["stop"], "end");
    let round = [
        "agent.reasoning",
        "agent.reasoning",
        "item.added",
        "usage",
        "context.usage",
        "tool.started",
        "tool.finished",
        "item.added",
    ];
    let answer = [
        "agent.text",
        "agent.text",
        "agent.text",
        "item.added",
        "usage",
        "context.usage",
    ];
    let expected: Vec<&str> = ["turn.started", "item.added"]
        .into_iter()
        .chain(round)
        .chain(round)
        .chain(answer)
        .collect();
    assert_eq!(turn_events(&frames), expected);
    let sid = &setup.sid;
    assert_eq!(
        shown(&frames),
        [
            json!({"agent_id": sid, "summary": "look"}),
            json!({"agent_id": sid, "summary": "look", "final": true}),
            json!({"agent_id": sid, "summary": "again"}),
            json!({"agent_id": sid, "summary": "again", "final": true}),
            json!({"agent_id": sid, "text": "al"}),
            json!({"agent_id": sid, "text": "pha"}),
            json!({"agent_id": sid, "text": "alpha", "final": true}),
        ]
    );
    assert_eq!(
        finished_call(&frames, "call_2"),
        json!({"call_id": "call_2", "ok": true, "result": "     1\talpha"})
    );
    let assistants = setup.records_of("assistant");
    assert_eq!(assistants.len(), 3);
    assert!(assistants.iter().all(|a| a["dialect"] == "responses"));
    check_responses_requests(&fake, &assistants);
}

/// The Responses requests of the turn: the tools as functions, nothing
/// stored on the server, and each step's stored items replayed as they
/// were received, each round's call followed by its output.
fn check_responses_requests(fake: &FakeProvider, assistants: &[Value]) {
    let requests = fake.requests();
    assert_eq!(requests.len(), 3);
    for request in &requests {
        assert_eq!(request.path, "/responses");
        let body = request.json();
        let names: Vec<&str> = body["tools"]
            .as_array()
            .expect("tools")
            .iter()
            .filter(|t| t["type"] == "function" && t["strict"] == false)
            .filter_map(|t| t["name"].as_str())
            .collect();
        assert_eq!(names, TOOL_NAMES);
        assert_eq!(body["tool_choice"], "auto");
        assert_eq!(body["store"], false);
        assert_eq!(body["include"], json!(["reasoning.encrypted_content"]));
        assert!(
            body["instructions"]
                .as_str()
                .is_some_and(|s| s.starts_with("You are ctx-agent"))
        );
    }
    let native = |n: usize| {
        assistants[n]["native"]["json"]
            .as_array()
            .expect("items")
            .clone()
    };
    let output = |call_id: &str, text: &str| json!({"type": "function_call_output", "call_id": call_id, "output": text});
    let mut expected = vec![
        json!({"type": "message", "role": "user", "content": "<environment>\n</environment>"}),
        json!({"type": "message", "role": "user", "content": "what do the notes say"}),
    ];
    expected.extend(native(0));
    expected.push(output("call_1", "     1\tsee more.txt"));
    assert_eq!(requests[1].json()["input"], json!(expected));
    expected.extend(native(1));
    expected.push(output("call_2", "     1\talpha"));
    assert_eq!(requests[2].json()["input"], json!(expected));
    assert_eq!(
        native(0)[0],
        json!({"id": "rs_0", "type": "reasoning", "encrypted_content": "enc-1",
               "summary": [{"type": "summary_text", "text": "look"}]})
    );
    assert_eq!(
        native(1)[1],
        json!({"id": "fc_1", "type": "function_call", "status": "completed",
               "call_id": "call_2", "name": "read", "arguments": "{\"path\": \"more.txt\"}"})
    );
}

/// A turn on the live Responses endpoint of the proxy in which the model
/// reads a file, then the file it names, then answers.
#[test]
#[ignore = "calls a live provider"]
fn responses_tool_turn() {
    let (origin, key) = live_proxy();
    let model = "gpt-6-luna";
    let setup = setup_at(
        model,
        Some(Effort::Low),
        Some(
            "Use the read tool to read notes.txt. It names a second file: read that file with \
             the read tool too, then reply with the word the second file contains.",
        ),
    );
    fs::write(
        setup.tmp.path().join("notes.txt"),
        "The word is in more.txt.\n",
    )
    .expect("notes");
    fs::write(setup.tmp.path().join("more.txt"), "pineapple\n").expect("more");
    let mut live = profile_on(&format!("{origin}/v1"), Dialect::Responses);
    live.provider.api_key = Some(Secret::new(key));
    live.provider.default_model = Some(model.into());
    let mut worker = spawn(&setup);
    worker.init(&init_frame(&setup, Some(live), None, limits()));
    let (finished, _) = worker.until_within(
        Duration::from_mins(3),
        "turn end",
        is_event("turn.finished"),
    );
    assert_eq!(finished["data"]["status"], "completed", "{finished}");
    let assistants = setup.records_of("assistant");
    assert!(assistants.iter().all(|a| a["dialect"] == "responses"));
    let rounds = assistants
        .iter()
        .filter(|a| a["stop"] == "tool_use")
        .count();
    assert!(rounds >= 2, "{assistants:#?}");
    let read: Vec<String> = setup
        .records_of("tool_result")
        .iter()
        .filter(|r| r["name"] == "read" && r["ok"] == true)
        .map(item_text)
        .collect();
    assert!(
        read.iter().any(|text| text.contains("pineapple")),
        "{read:#?}"
    );
    let reasoning: Vec<&Value> = assistants
        .iter()
        .filter_map(|a| a["native"]["json"].as_array())
        .flatten()
        .filter(|item| item["type"] == "reasoning")
        .collect();
    assert!(
        reasoning.iter().all(|item| item["encrypted_content"]
            .as_str()
            .is_some_and(|c| !c.is_empty())),
        "{reasoning:#?}"
    );
    let answer = assistants.last().expect("an answer");
    assert!(!item_text(answer).trim().is_empty(), "{answer:#?}");
}

/// Sends `data` as a granted `session.send`, which must run at once, and
/// returns the frames up to its turn's end, that end included.
fn run_send(worker: &mut Worker, id: &str, mut data: Value) -> Vec<Value> {
    data["grant"] = true.into();
    worker.request(id, "session.send", &data);
    let (finished, mut frames) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["status"], "completed", "{finished}");
    frames.push(finished);
    frames
}

/// The `agent.model` event among `frames`.
fn model_event(frames: &[Value]) -> Value {
    frames
        .iter()
        .find(|f| is_event("agent.model")(f))
        .map(|f| f["data"].clone())
        .expect("an agent.model event")
}

/// An inline provider on `dialect` at `base_url` with `key`.
fn inline_json(dialect: &str, base_url: &str, key: &str) -> Value {
    json!({"dialect": dialect, "base_url": base_url, "api_key": key})
}

#[test]
fn a_switch_from_anthropic_to_chat_sends_the_earlier_turn_neutral() {
    let setup = setup(Some("read the notes"));
    let sid = setup.sid.clone();
    fs::write(setup.tmp.path().join("notes.txt"), "alpha\n").expect("notes");
    let fake = FakeProvider::start([
        Reply::sse(anthropic_stream(
            &[
                Block::thinking(&["plan"], "sig-1"),
                Block::call("toolu_01", "read", &[r#"{"path": "notes.txt"}"#]),
            ],
            "tool_use",
            TOKENS,
        )),
        text("noted"),
        Reply::sse(chat_stream(&[Block::text(&["switched"])], "stop", TOKENS)),
    ]);
    let mut worker = spawn(&setup);
    worker.init(&init_for(&setup, &fake));
    let (finished, _) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["status"], "completed", "{finished}");

    let chat = inline_json("chat", &fake.base_url(), "sk-chat");
    let frames = run_send(
        &mut worker,
        "w1",
        json!({"session": sid, "text": "again", "provider": chat, "model": "chat-model"}),
    );
    assert_eq!(
        model_event(&frames),
        json!({"agent_id": sid, "model": "chat-model", "provider": "inline"})
    );
    let requests = fake.requests();
    assert_eq!(requests[2].path, "/chat/completions");
    assert_eq!(requests[2].header("authorization"), Some("Bearer sk-chat"));
    let body = requests[2].json();
    assert_eq!(
        body["messages"].as_array().expect("messages")[1..],
        [
            json!({"role": "user", "content": "<environment>\n</environment>"}),
            json!({"role": "user", "content": "read the notes"}),
            json!({"role": "assistant", "content": null, "tool_calls": [
                {"id": "toolu_01", "type": "function",
                 "function": {"name": "read", "arguments": "{\"path\": \"notes.txt\"}"}}]}),
            json!({"role": "tool", "tool_call_id": "toolu_01", "content": "     1\talpha"}),
            json!({"role": "assistant", "content": "noted"}),
            json!({"role": "user", "content": "again"}),
        ]
    );
    let configs = setup.records_of("config");
    assert_eq!(configs.len(), 1);
    assert_eq!(
        configs[0]["provider"],
        json!({"inline": {"dialect": "chat", "base_url": fake.base_url(), "cred": "1"}})
    );
    assert_eq!(configs[0]["model"], "chat-model");
    let assistants = setup.records_of("assistant");
    let last = assistants.last().expect("the chat answer");
    assert_eq!(
        (&last["dialect"], &last["provider"], &last["cred"]),
        (&json!("chat"), &json!("inline"), &json!("1"))
    );
    assert!(assistants[0].get("cred").is_none());
    assert_eq!(setup.credential_ids(), ["1"]);
}

#[test]
fn a_switch_from_anthropic_to_responses_sends_the_earlier_turn_neutral() {
    let setup = setup(Some("read the notes"));
    let sid = setup.sid.clone();
    fs::write(setup.tmp.path().join("notes.txt"), "alpha\n").expect("notes");
    let fake = FakeProvider::start([
        Reply::sse(anthropic_stream(
            &[
                Block::thinking(&["plan"], "sig-1"),
                Block::call("toolu_01", "read", &[r#"{"path": "notes.txt"}"#]),
            ],
            "tool_use",
            TOKENS,
        )),
        text("noted"),
        Reply::sse(responses_stream(&[Block::text(&["switched"])], TOKENS)),
    ]);
    let mut worker = spawn(&setup);
    worker.init(&init_for(&setup, &fake));
    let (finished, _) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["status"], "completed", "{finished}");

    let responses = inline_json("responses", &fake.base_url(), "sk-resp");
    run_send(
        &mut worker,
        "w1",
        json!({"session": sid, "text": "again", "provider": responses, "model": "resp-model"}),
    );
    let requests = fake.requests();
    assert_eq!(requests[2].path, "/responses");
    let body = requests[2].json();
    let input = body["input"].as_array().expect("input");
    let of_type =
        |kind: &str| -> Vec<&Value> { input.iter().filter(|item| item["type"] == kind).collect() };
    assert!(of_type("reasoning").is_empty(), "{body:#}");
    let call = json!({"type": "function_call", "call_id": "toolu_01", "name": "read",
                      "arguments": "{\"path\": \"notes.txt\"}"});
    assert_eq!(of_type("function_call"), [&call]);
    let output = json!({"type": "function_call_output", "call_id": "toolu_01",
                        "output": "     1\talpha"});
    assert_eq!(of_type("function_call_output"), [&output]);
    let last = setup.records_of("assistant").pop().expect("the answer");
    assert_eq!(last["dialect"], "responses");
}

#[test]
fn calls_without_ids_get_ids_unique_across_steps_and_a_switch() {
    let setup = setup(Some("read a.txt twice"));
    let sid = setup.sid.clone();
    fs::write(setup.tmp.path().join("a.txt"), "alpha\n").expect("a.txt");
    let read = || {
        Reply::sse(chat_stream(
            &[Block::call("", "read", &[r#"{"path": "a.txt"}"#])],
            "tool_calls",
            TOKENS,
        ))
    };
    let fake = FakeProvider::start([
        read(),
        read(),
        Reply::sse(chat_stream(&[Block::text(&["done"])], "stop", TOKENS)),
        text("ok"),
    ]);
    let mut worker = spawn(&setup);
    worker.init(&init_frame(
        &setup,
        Some(profile_on(&fake.base_url(), Dialect::Chat)),
        None,
        limits(),
    ));
    let (finished, _) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["status"], "completed", "{finished}");
    let anthropic = inline_json("anthropic", &fake.base_url(), "sk-ant");
    run_send(
        &mut worker,
        "w1",
        json!({"session": sid, "text": "again", "provider": anthropic, "model": "fake-model"}),
    );
    let stored: Vec<Value> = setup
        .records_of("assistant")
        .iter()
        .filter_map(|a| a["native"]["json"]["tool_calls"][0].get("id").cloned())
        .collect();
    assert_eq!(stored, [json!("call_1_1_1"), json!("call_1_2_1")]);
    let body = fake.requests()[3].json();
    let blocks: Vec<&Value> = body["messages"]
        .as_array()
        .expect("messages")
        .iter()
        .flat_map(|m| m["content"].as_array().into_iter().flatten())
        .collect();
    let uses: Vec<&Value> = blocks
        .iter()
        .filter(|b| b["type"] == "tool_use")
        .map(|b| &b["id"])
        .collect();
    let results: Vec<&Value> = blocks
        .iter()
        .filter(|b| b["type"] == "tool_result")
        .map(|b| &b["tool_use_id"])
        .collect();
    assert_eq!(uses, ["call_1_1_1", "call_1_2_1"]);
    assert_eq!(results, uses);
}

/// One Responses step that reasons `summary` and answers `answer`.
fn reasoned_answer(summary: &str, encrypted: &str, answer: &str) -> Reply {
    Reply::sse(responses_stream(
        &[
            Block::thinking(&[summary], encrypted),
            Block::text(&[answer]),
        ],
        TOKENS,
    ))
}

/// Whether a Responses request sends a reasoning item.
fn sends_reasoning(request: &Value) -> bool {
    request["input"]
        .as_array()
        .expect("input")
        .iter()
        .any(|item| item["type"] == "reasoning")
}

#[test]
fn a_second_profile_on_the_same_endpoint_and_model_gets_the_items_neutral() {
    let setup = setup(Some("hi"));
    let sid = setup.sid.clone();
    let fake = FakeProvider::start([
        reasoned_answer("look", "enc-1", "one"),
        Reply::sse(responses_stream(&[Block::text(&["two"])], TOKENS)),
    ]);
    let first = profile_on(&fake.base_url(), Dialect::Responses);
    let mut worker = spawn(&setup);
    worker.init(&init_frame(&setup, Some(first.clone()), None, limits()));
    worker.until("turn end", is_event("turn.finished"));
    let second = ResolvedProvider {
        name: "second".into(),
        ..first
    };
    let frames = run_send(
        &mut worker,
        "w1",
        json!({"session": sid, "text": "again", "provider": "second", "model": "fake-model",
               "resolved": second}),
    );
    assert_eq!(model_event(&frames)["provider"], "second");
    let request = fake.requests()[1].json();
    assert!(!sends_reasoning(&request), "{request:#}");
    assert_eq!(
        request["input"][2],
        json!({"role": "assistant", "content": "one"})
    );
}

#[test]
fn an_inline_provider_sent_again_keeps_native_replay_and_another_key_does_not() {
    let fake = FakeProvider::start([
        reasoned_answer("look", "enc-1", "one"),
        reasoned_answer("again", "enc-2", "two"),
        Reply::sse(responses_stream(&[Block::text(&["three"])], TOKENS)),
    ]);
    let one = inline_json("responses", &fake.base_url(), "sk-one");
    let inline: InlineProvider = serde_json::from_value(one.clone()).expect("inline provider");
    let setup = setup_on(
        NewProvider::Inline(Box::new(inline)),
        "fake-model",
        None,
        Some("hi"),
    );
    let sid = setup.sid.clone();
    let mut worker = spawn(&setup);
    worker.init(&init_frame(&setup, None, None, limits()));
    let (finished, _) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["status"], "completed", "{finished}");

    let frames = run_send(
        &mut worker,
        "w1",
        json!({"session": sid, "text": "again", "provider": one, "model": "fake-model"}),
    );
    assert_eq!(model_event(&frames)["provider"], "inline");
    assert!(setup.records_of("config").is_empty());
    assert_eq!(setup.credential_ids(), ["1"]);
    let second = fake.requests()[1].json();
    assert_eq!(second["input"][2]["encrypted_content"], "enc-1");

    let two = inline_json("responses", &fake.base_url(), "sk-two");
    run_send(
        &mut worker,
        "w2",
        json!({"session": sid, "text": "third", "provider": two, "model": "fake-model"}),
    );
    let configs = setup.records_of("config");
    assert_eq!(configs.len(), 1);
    assert_eq!(configs[0]["provider"]["inline"]["cred"], "2");
    let third = fake.wait_requests(3, WAIT)[2].json();
    assert_eq!(
        third["input"][2],
        json!({"role": "assistant", "content": "one"})
    );
    assert!(!sends_reasoning(&third), "{third:#}");
    let creds: Vec<Value> = setup
        .records_of("assistant")
        .iter()
        .map(|a| a["cred"].clone())
        .collect();
    assert_eq!(creds, ["1", "1", "2"]);
}

/// The base64 of the eight bytes every PNG starts with.
const PNG_BASE64: &str = "iVBORw0KGgo=";

#[test]
fn an_image_goes_out_in_each_dialect_native_form_typed_by_its_bytes() {
    let cases = [
        (Dialect::Anthropic, text("seen")),
        (
            Dialect::Responses,
            Reply::sse(responses_stream(&[Block::text(&["seen"])], TOKENS)),
        ),
        (
            Dialect::Chat,
            Reply::sse(chat_stream(&[Block::text(&["seen"])], "stop", TOKENS)),
        ),
    ];
    let image = json!({"type": "image", "media_type": "image/jpeg", "data": PNG_BASE64});
    for (dialect, reply) in cases {
        let setup = setup(None);
        let fake = FakeProvider::start([reply]);
        let mut viewing = profile_on(&fake.base_url(), dialect);
        viewing.provider.capabilities = Some(Capabilities {
            image_input: Some(true),
            ..Capabilities::default()
        });
        let mut worker = spawn(&setup);
        worker.init(&init_frame(&setup, Some(viewing), None, limits()));
        worker.idle(1);
        run_send(
            &mut worker,
            "w1",
            json!({"session": setup.sid, "content": [{"type": "text", "text": "look"}, image]}),
        );
        let user = setup.records_of("user").pop().expect("the user item");
        assert_eq!(
            user["content"][1],
            json!({"type": "image", "media_type": "image/png", "file": "files/2-2-image.png"}),
            "{dialect:?}"
        );
        let body = fake.requests()[0].json();
        let url = format!("data:image/png;base64,{PNG_BASE64}");
        let (sent, native) = match dialect {
            Dialect::Anthropic => (
                &body["messages"][1]["content"][1],
                json!({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                   "data": PNG_BASE64}}),
            ),
            Dialect::Responses => (
                &body["input"][1]["content"][1],
                json!({"type": "input_image", "image_url": url}),
            ),
            Dialect::Chat => (
                &body["messages"][2]["content"][1],
                json!({"type": "image_url", "image_url": {"url": url}}),
            ),
        };
        assert_eq!(sent, &native, "{dialect:?}");
    }
}

#[test]
fn a_send_with_image_bytes_of_no_accepted_type_is_refused_as_invalid() {
    let setup = setup(None);
    let fake = FakeProvider::start([]);
    let mut worker = spawn(&setup);
    worker.init(&init_for(&setup, &fake));
    worker.idle(1);
    worker.request(
        "w1",
        "session.send",
        &json!({"session": setup.sid, "content": [{"type": "image", "media_type": "image/png",
                                                   "data": "aGk="}]}),
    );
    let (refused, _) = worker.until("the refusal", is_res("w1"));
    assert_eq!(refused["error"]["code"], "invalid", "{refused}");
}

/// A tool turn on the live Messages endpoint of the proxy, then a send
/// that switches to `gpt-6-luna` on its Responses endpoint for one turn.
#[test]
#[ignore = "calls a live provider"]
fn switch_anthropic_to_responses() {
    let (origin, key) = live_proxy();
    let setup = setup_with(
        "claude-sonnet-5-5",
        Some("Use the read tool to read notes.txt, then reply with the word it contains."),
    );
    let sid = setup.sid.clone();
    fs::write(setup.tmp.path().join("notes.txt"), "pineapple\n").expect("notes");
    let mut live = profile(&origin);
    live.provider.api_key = Some(Secret::new(key.clone()));
    live.provider.default_model = Some("claude-sonnet-5-5".into());
    let mut worker = spawn(&setup);
    worker.init(&init_frame(&setup, Some(live), None, limits()));
    let (finished, _) = worker.until_within(
        Duration::from_mins(3),
        "the first turn's end",
        is_event("turn.finished"),
    );
    assert_eq!(finished["data"]["status"], "completed", "{finished}");
    let results = setup.records_of("tool_result");
    let read = |r: &Value| r["name"] == "read" && r["ok"] == true;
    assert!(results.iter().any(read), "{results:#?}");

    let responses = inline_json("responses", &format!("{origin}/v1"), &key);
    worker.request(
        "w1",
        "session.send",
        &json!({"session": sid, "text": "Reply with the single word ready. Do not use any tools.",
                "provider": responses, "model": "gpt-6-luna", "effort": "low", "grant": true}),
    );
    let (finished, _) = worker.until_within(
        Duration::from_mins(3),
        "the second turn's end",
        is_event("turn.finished"),
    );
    assert_eq!(finished["data"]["status"], "completed", "{finished}");
    let answer = setup.records_of("assistant").pop().expect("an answer");
    assert_eq!(answer["dialect"], "responses");
}

/// A session on `claude-sonnet-5-5` whose input asks for a short answer
/// without tools.
fn live_setup() -> Setup {
    setup_with(
        "claude-sonnet-5-5",
        Some("Reply with the single word ready. Do not use any tools."),
    )
}

/// One step that calls each `(id, tool, arguments)` in order.
fn tool_step(calls: &[(&str, &str, &str)]) -> Reply {
    let blocks: Vec<Block> = calls
        .iter()
        .map(|(id, name, args)| Block::call(id, name, &[args]))
        .collect();
    Reply::sse(anthropic_stream(&blocks, "tool_use", TOKENS))
}

/// The types of the frames from `call_id`'s `tool.started`, or from the
/// first frame naming it, through its result's `item.added`.
fn call_order(frames: &[Value], call_id: &str) -> Vec<String> {
    let names =
        |f: &Value| f["data"]["call_id"] == call_id || f["data"]["item"]["call_id"] == call_id;
    let Some(start) = frames.iter().position(names) else {
        return Vec::new();
    };
    let mut order = Vec::new();
    for frame in &frames[start..] {
        order.push(frame["type"].as_str().unwrap_or_default().to_owned());
        if frame["type"] == "item.added" && frame["data"]["item"]["call_id"] == call_id {
            break;
        }
    }
    order
}

/// The result of `call_id` as `tool.finished` carried it.
fn finished_call(frames: &[Value], call_id: &str) -> Value {
    frames
        .iter()
        .find(|f| f["type"] == "tool.finished" && f["data"]["call_id"] == call_id)
        .map_or_else(
            || unreachable!("no tool.finished for {call_id}"),
            |f| f["data"].clone(),
        )
}

/// The stored result text of each tool call, by call id, in order.
fn result_texts(setup: &Setup) -> Vec<(String, bool, String)> {
    setup
        .records_of("tool_result")
        .iter()
        .map(|r| {
            (
                r["call_id"].as_str().unwrap_or_default().to_owned(),
                r["ok"] == true,
                item_text(r),
            )
        })
        .collect()
}

fn gated_worker(setup: &Setup, fake: &FakeProvider, variable: &str) -> (Worker, UnixListener) {
    let socket = setup.tmp.path().join("gate");
    let listener = UnixListener::bind(&socket).expect("bind gate");
    let mut worker = spawn_with(setup, |cmd| {
        cmd.env(variable, &socket);
    });
    worker.init(&init_for(setup, fake));
    (worker, listener)
}

fn wait_for_gate(listener: &UnixListener) -> UnixStream {
    use std::os::fd::AsFd;

    use nix::poll::{PollFd, PollFlags, poll};

    let mut fds = [PollFd::new(listener.as_fd(), PollFlags::POLLIN)];
    let timeout = u16::try_from(WAIT.as_millis()).expect("timeout");
    assert_eq!(poll(&mut fds, timeout).expect("wait for worker"), 1);
    listener.accept().expect("worker ready").0
}

fn change_during_file_call(
    setup: &Setup,
    fake: &FakeProvider,
    variable: &str,
    change: impl FnOnce(u32),
) -> u32 {
    let (mut worker, listener) = gated_worker(setup, fake, variable);
    let mut gate = wait_for_gate(&listener);
    drop(listener);
    change(worker.child.id());
    gate.write_all(b"1").expect("resume worker");
    let (end, _) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(end["data"]["status"], "completed");
    worker.child.id()
}

#[test]
fn a_replacement_after_rename_does_not_inherit_write_access() {
    let setup = setup(Some("write twice"));
    let path = setup.tmp.path().join("a");
    let external = setup.tmp.path().join("other");
    fs::write(&external, "external bytes").expect("external file");
    let fake = FakeProvider::start([
        tool_step(&[
            ("create", "write", r#"{"path":"a","content":"first"}"#),
            ("overwrite", "write", r#"{"path":"a","content":"second"}"#),
        ]),
        text("done"),
    ]);
    change_during_file_call(&setup, &fake, "CTX_AGENT_TEST_AFTER_RENAME", |_| {
        assert_eq!(fs::read(&path).expect("first write"), b"first");
        fs::rename(&external, &path).expect("replace destination");
    });
    assert_eq!(fs::read(path).expect("external file"), b"external bytes");
    let results = result_texts(&setup);
    assert!(results[0].1);
    assert_eq!(
        results[1],
        (
            "overwrite".into(),
            false,
            "a has not been read in this session. Read it before editing.".into()
        )
    );
}

const EDIT_A: &str = r#"{"path":"a","old_string":"old","new_string":"edited"}"#;

#[test]
fn a_swapped_temp_file_cannot_replace_the_target() {
    let setup = setup(Some("edit a"));
    let path = setup.tmp.path().join("a");
    fs::write(&path, "old").expect("file");
    let fake = FakeProvider::start([tool_step(&[("edit", "edit", EDIT_A)]), text("done")]);
    let pid = change_during_file_call(&setup, &fake, "CTX_AGENT_TEST_BEFORE_RENAME", |pid| {
        let other = path.with_file_name("other");
        fs::write(&other, "foreign").expect("other file");
        fs::rename(
            other,
            path.with_file_name(format!(".a.ctx-agent.{pid}.tmp")),
        )
        .expect("swap");
    });
    assert_eq!(fs::read(&path).expect("original"), b"old");
    assert!(!result_texts(&setup)[0].1);
    assert_eq!(
        fs::read(path.with_file_name(format!(".a.ctx-agent.{pid}.tmp"))).expect("other file"),
        b"foreign"
    );
}

#[test]
fn retry_after_sigkill_removes_the_abandoned_temp() {
    use std::assert_matches;

    let setup = setup(Some("edit a"));
    let dir = setup.tmp.path();
    let path = dir.join("a");
    fs::write(&path, "old").expect("file");
    let fake = FakeProvider::start([
        tool_step(&[("edit", "edit", EDIT_A)]),
        tool_step(&[("retry", "edit", EDIT_A)]),
        text("done"),
    ]);
    let (mut worker, listener) = gated_worker(&setup, &fake, "CTX_AGENT_TEST_BEFORE_RENAME");
    let _gate = wait_for_gate(&listener);
    let temp = dir.join(format!(".a.ctx-agent.{}.tmp", worker.child.id()));
    assert_eq!(fs::read(&temp).expect("pending edit"), b"edited");
    let pending = fs::File::open(&temp).expect("open pending edit");
    assert_matches!(pending.try_lock(), Err(fs::TryLockError::WouldBlock));
    worker.kill();
    pending.try_lock().expect("worker released its lock");
    drop(pending);
    assert_eq!(fs::read(&path).expect("original"), b"old");
    assert_eq!(fs::read(&temp).expect("abandoned temp"), b"edited");

    let mut retry = spawn(&setup);
    retry.init(&resume_frame(&setup, profile(&fake.base_url())));
    let (end, _) = retry.until("turn end", is_event("turn.finished"));
    assert_eq!(end["data"]["status"], "completed");
    let results = result_texts(&setup);
    assert_eq!(results[0], ("edit".into(), false, INTERRUPTED_CALL.into()));
    assert_eq!(results[1].0, "retry");
    assert!(results[1].1);
    assert_eq!(fs::read(path).expect("edited"), b"edited");
    assert_no_edit_temps(dir);
}

fn assert_no_edit_temps(dir: &Path) {
    for entry in fs::read_dir(dir).expect("list files") {
        let name = entry.expect("file").file_name();
        let name = name.to_string_lossy();
        assert!(
            !(name.contains(".ctx-agent.") && name.ends_with(".tmp")),
            "{name}"
        );
    }
}

#[test]
fn sigkill_after_stale_rename_recovers_without_replaying_the_edit() {
    let mut setup = setup(Some("edit a"));
    let path = setup.tmp.path().join("a");
    fs::write(&path, "old").expect("file");
    let write = r#"{"path":"a","content":"lost"}"#;
    let fake = FakeProvider::start([
        tool_step(&[
            ("read", "read", r#"{"path":"a"}"#),
            (
                "change",
                "shell",
                r#"{"command":"printf '\\nnext\\n' >> a"}"#,
            ),
            (
                "edit",
                "edit",
                r#"{"path":"a","old_string":"old","new_string":"old edited"}"#,
            ),
        ]),
        tool_step(&[
            ("unread", "write", write),
            ("partial", "read", r#"{"path":"a","limit":1}"#),
            ("incomplete", "write", write),
            ("full", "read", r#"{"path":"a"}"#),
            (
                "replace",
                "write",
                r#"{"path":"a","content":"old edited\nnext\n"}"#,
            ),
        ]),
        text("done"),
    ]);
    let (mut worker, listener) = gated_worker(&setup, &fake, "CTX_AGENT_TEST_AFTER_RENAME");
    let _gate = wait_for_gate(&listener);
    worker.kill();
    assert_eq!(result_texts(&setup).len(), 2);
    assert_eq!(fs::read(&path).expect("edited"), b"old edited\nnext\n");
    assert_no_edit_temps(setup.tmp.path());

    recover_with_supervisor(&mut setup, &fake, false);
    assert_eq!(setup.last_state()["state"], "completed");
    let results = result_texts(&setup);
    assert_eq!(results.len(), 8);
    assert_eq!(results[2], ("edit".into(), false, INTERRUPTED_CALL.into()));
    assert!(sent_result(&fake.requests()[1].json(), "edit").contains(INTERRUPTED_CALL));
    assert!(!results[3].1);
    assert_eq!(
        results[3].2,
        "a has not been read in this session. Read it before editing."
    );
    assert!(results[4].1);
    assert!(!results[5].1);
    assert_eq!(results[5].2, partial_read_error("a"));
    assert!(results[6].1);
    assert_eq!(results[6].2, "     1\told edited\n     2\tnext");
    assert!(results[7].1);
    assert_eq!(fs::read(path).expect("recovered"), b"old edited\nnext\n");
    assert_no_edit_temps(setup.tmp.path());
}

#[test]
fn a_validated_stale_edit_excludes_current_edits_and_writes() {
    let first = setup(Some("edit"));
    let second = setup(Some("replace"));
    let path = first.tmp.path().join("a");
    fs::write(&path, "old").expect("file");
    std::os::unix::fs::symlink(&path, second.tmp.path().join("a")).expect("shared file");
    let stale = FakeProvider::start([
        tool_step(&[
            ("read", "read", r#"{"path":"a"}"#),
            ("change", "shell", r#"{"command":"printf ' version' >> a"}"#),
            ("edit", "edit", EDIT_A),
        ]),
        text("done"),
    ]);
    let current = FakeProvider::start([
        tool_step(&[
            ("read", "read", r#"{"path":"a"}"#),
            (
                "edit",
                "edit",
                r#"{"path":"a","old_string":"old","new_string":"other"}"#,
            ),
            ("write", "write", r#"{"path":"a","content":"replacement"}"#),
        ]),
        text("done"),
    ]);
    change_during_file_call(&first, &stale, "CTX_AGENT_TEST_AFTER_VALIDATE", |_| {
        let (end, _) = run_turn(&second, &init_for(&second, &current));
        assert_eq!(end["data"]["status"], "completed");
    });
    let results = result_texts(&second);
    assert_eq!(
        (results[0].1, results[1].1, results[2].1),
        (true, false, false)
    );
    assert!(result_texts(&first)[2].1);
    assert_eq!(fs::read(path).expect("winner"), b"edited version");
    assert_no_edit_temps(first.tmp.path());
}

#[test]
fn concurrent_creators_must_read_the_winning_file_before_replacing_it() {
    let first = setup(Some("create"));
    let second = setup(Some("create"));
    let path = first.tmp.path().join("a");
    let other = json!({"path": path, "content": "second"}).to_string();
    let read = json!({"path": path}).to_string();
    let a = FakeProvider::start([
        tool_step(&[("create", "write", r#"{"path":"a","content":"first"}"#)]),
        text("done"),
    ]);
    let b = FakeProvider::start([
        tool_step(&[("create", "write", &other)]),
        text("done"),
        tool_step(&[
            ("retry", "write", &other),
            ("read", "read", &read),
            ("replace", "write", &other),
        ]),
        text("done"),
    ]);
    let (mut winner, ready) = gated_worker(&first, &a, "CTX_AGENT_TEST_BEFORE_CREATE");
    let (mut loser, waiting) = gated_worker(&second, &b, "CTX_AGENT_TEST_BEFORE_CREATE");
    let mut first_gate = wait_for_gate(&ready);
    let mut second_gate = wait_for_gate(&waiting);
    assert!(!path.exists());
    first_gate.write_all(b"1").expect("release first");
    winner.until("first creation", is_event("turn.finished"));
    second_gate.write_all(b"1").expect("release second");
    loser.until("second creation", is_event("turn.finished"));
    assert!(result_texts(&first)[0].1);
    let results = result_texts(&second);
    assert!(!results[0].1, "{results:?}");
    assert!(results[0].2.contains("File exists"));
    assert_eq!(fs::read(&path).expect("winner"), b"first");
    assert_no_edit_temps(first.tmp.path());
    run_send(
        &mut loser,
        "w1",
        json!({"session": second.sid, "text": "retry"}),
    );
    let results = result_texts(&second);
    assert!(!results[1].1);
    assert!(results[1].2.contains("has not been read"));
    assert!(results[2].1 && results[3].1);
    assert_eq!(fs::read(path).expect("replacement"), b"second");
}

#[test]
fn concurrent_stale_edits_cannot_both_replace_one_version() {
    let first = setup(Some("read a"));
    let second = setup(Some("read a"));
    let path = first.tmp.path().join("a");
    fs::write(&path, "old").expect("file");
    std::os::unix::fs::symlink(&path, second.tmp.path().join("a")).expect("shared target");
    let script = |edit| {
        FakeProvider::start([
            tool_step(&[("read", "read", r#"{"path":"a"}"#)]),
            text("ready"),
            tool_step(&[("edit", "edit", edit)]),
            text("done"),
        ])
    };
    let a = script(EDIT_A);
    let b = script(r#"{"path":"a","old_string":"old","new_string":"other"}"#);
    let (mut winner, listener) = gated_worker(&first, &a, "CTX_AGENT_TEST_AFTER_VALIDATE");
    let mut contender = spawn(&second);
    contender.init(&init_for(&second, &b));
    for worker in [&mut winner, &mut contender] {
        worker.until("initial read", is_event("turn.finished"));
    }
    fs::write(&path, "old version").expect("external change");
    winner.request(
        "w1",
        "session.send",
        &json!({"session":first.sid,"text":"edit","grant":true}),
    );
    let mut gate = wait_for_gate(&listener);
    run_send(
        &mut contender,
        "w1",
        json!({"session":second.sid,"text":"edit"}),
    );
    gate.write_all(b"1").expect("finish rename");
    winner.until("first edit", is_event("turn.finished"));
    assert!(result_texts(&first)[1].1);
    assert_eq!(
        result_texts(&second)[1],
        (
            "edit".into(),
            false,
            "a changed on disk since it was last read. Read it again before editing.".into()
        )
    );
    assert_eq!(fs::read(path).expect("winner"), b"edited version");
    assert_no_edit_temps(first.tmp.path());
}

#[test]
fn a_stale_exact_miss_on_repeated_lines_returns_promptly() {
    let setup = setup(Some("edit a"));
    let path = setup.tmp.path().join("a");
    fs::write(&path, "old").expect("file");
    let repeated = "x\n".repeat(250_000);
    fs::write(setup.tmp.path().join("changed"), &repeated).expect("changed file");
    let edit = json!({"path":"a","old_string": "x\n".repeat(1024) + "y","new_string":"z"});
    let fake = FakeProvider::start([
        tool_step(&[
            ("read", "read", r#"{"path":"a"}"#),
            ("change", "shell", r#"{"command":"cat changed > a"}"#),
            ("edit", "edit", &edit.to_string()),
        ]),
        text("done"),
    ]);
    let mut worker = spawn(&setup);
    worker.init(&init_for(&setup, &fake));
    worker.until("edit start", |f| {
        is_event("tool.started")(f) && f["data"]["call_id"] == "edit"
    });
    worker.until_within(
        Duration::from_secs(2),
        "stale refusal",
        is_event("tool.finished"),
    );
    worker.until("turn end", is_event("turn.finished"));
    assert_eq!(
        result_texts(&setup)[2],
        (
            "edit".into(),
            false,
            "a changed on disk since it was last read. Read it again before editing.".into()
        )
    );
    assert_eq!(fs::read_to_string(path).expect("unchanged"), repeated);
}

fn interrupted_stale_edit(change_target: bool) {
    let setup = setup(Some("edit the file"));
    let path = setup.tmp.path().join("a");
    fs::write(&path, "old").expect("file");
    let fake = FakeProvider::start([
        tool_step(&[
            ("read", "read", r#"{"path":"a"}"#),
            ("change", "shell", r#"{"command":"printf changed > a"}"#),
            (
                "edit",
                "edit",
                r#"{"path":"a","old_string":"changed","new_string":"edited"}"#,
            ),
        ]),
        text("done"),
    ]);
    let temp = |pid| path.with_file_name(format!(".a.ctx-agent.{pid}.tmp"));
    let pid = change_during_file_call(&setup, &fake, "CTX_AGENT_TEST_BEFORE_RENAME", |pid| {
        assert_eq!(fs::read(temp(pid)).expect("pending edit"), b"edited");
        if change_target {
            fs::write(&path, "external change").expect("race");
        } else {
            fs::remove_file(temp(pid)).expect("force rename failure");
        }
    });
    let results = result_texts(&setup);
    assert_eq!(
        results[2],
        (
            "edit".into(),
            false,
            "a changed on disk since it was last read. Read it again before editing.".into()
        )
    );
    let expected = if change_target {
        "external change"
    } else {
        "changed"
    };
    assert_eq!(
        fs::read_to_string(&path).expect("surviving change"),
        expected
    );
    assert!(!temp(pid).try_exists().expect("check pending edit"));
}

#[test]
fn stale_exact_unique_edit_and_unstamped_followup() {
    use std::fmt::Write as _;
    use std::os::unix::fs::MetadataExt;

    let setup = setup(Some("update notes"));
    let dir = setup.tmp.path();
    let path = dir.join("notes");
    let mut original = String::new();
    for i in 1..=80 {
        writeln!(original, "line {i}").expect("numbered line");
    }
    fs::write(&path, &original).expect("notes");
    let changed = original.replace("line 5\n", "external\n");
    fs::write(dir.join("changed"), &changed).expect("change");
    let before = fs::metadata(&path).expect("stat").ino();
    fs::write(dir.join("a"), "one").expect("linked file");
    fs::hard_link(dir.join("a"), dir.join("b")).expect("link");
    let fuzzy = r#"{"path":"notes","old_string":"last\n","new_string":"fixed\n"}"#;
    let all = r#"{"path":"notes","old_string":"line ","new_string":"row ","replace_all":true}"#;
    let fake = FakeProvider::start([
        tool_step(&[
            ("read", "read", r#"{"path":"notes"}"#),
            ("change", "shell", r#"{"command":"cat changed > notes"}"#),
            (
                "exact",
                "edit",
                r#"{"path":"notes","old_string":"line 80","new_string":"last  "}"#,
            ),
            ("fuzzy", "edit", fuzzy),
            ("all", "edit", all),
            ("replace", "write", r#"{"path":"notes","content":"lost"}"#),
            ("linked", "read", r#"{"path":"b"}"#),
            (
                "link_edit",
                "edit",
                r#"{"path":"a","old_string":"one","new_string":"two"}"#,
            ),
        ]),
        text("done"),
        tool_step(&[
            ("again", "read", r#"{"path":"notes"}"#),
            ("retry_fuzzy", "edit", fuzzy),
            ("retry_all", "edit", all),
            (
                "retry_write",
                "write",
                r#"{"path":"notes","content":"done"}"#,
            ),
        ]),
        text("done"),
    ]);
    let mut worker = spawn(&setup);
    worker.init(&init_for(&setup, &fake));
    let (end, _) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(end["data"]["status"], "completed");
    let results = result_texts(&setup);
    assert!(results[2].1);
    assert_eq!(
        results[2].2,
        "Edited notes: 1 replacement(s) at line(s) 80\nNote: notes changed on disk since your last read; exact match applied."
    );
    for (id, ok, message) in &results[3..6] {
        assert!(!ok, "{id}");
        assert_eq!(
            message,
            "notes has not been read in this session. Read it before editing."
        );
    }
    assert_ne!(fs::metadata(&path).expect("stat").ino(), before);
    assert_eq!(
        fs::read_to_string(&path).expect("notes"),
        changed.replace("line 80", "last  ")
    );
    assert!(results[7].1);
    for name in ["a", "b"] {
        assert_eq!(fs::read(dir.join(name)).expect("linked content"), b"two");
        assert_eq!(fs::metadata(dir.join(name)).expect("stat").nlink(), 2);
    }
    run_send(
        &mut worker,
        "w1",
        json!({"session":setup.sid,"text":"read again"}),
    );
    let results = result_texts(&setup);
    assert_eq!(results.len(), 12);
    for (id, ok, message) in &results[8..] {
        assert!(*ok, "{id}: {message}");
    }
    assert_eq!(fs::read(&path).expect("replacement"), b"done");
    interrupted_stale_edit(true);
    interrupted_stale_edit(false);
}

fn partial_read_error(path: &str) -> String {
    format!(
        "{path} was only partially read in this session. Read the full file before replacing it with write."
    )
}

#[test]
fn read_racing_an_in_place_write() {
    let setup = setup(Some("replace a"));
    let path = setup.tmp.path().join("a");
    fs::write(&path, "one\ntwo\n").expect("file");
    let fuzzy = r#"{"path":"a","old_string":"changed\n","new_string":"edited\n"}"#;
    let all = r#"{"path":"a","old_string":"row","new_string":"line","replace_all":true}"#;
    let write = r#"{"path":"a","content":"new"}"#;
    let fake = FakeProvider::start([
        tool_step(&[
            ("read", "read", r#"{"path":"a"}"#),
            ("fuzzy", "edit", fuzzy),
            ("all", "edit", all),
            ("write", "write", write),
            ("again", "read", r#"{"path":"a"}"#),
            ("retry_fuzzy", "edit", fuzzy),
            ("retry_all", "edit", all),
            ("retry_write", "write", write),
        ]),
        text("done"),
    ]);
    let (mut worker, listener) = gated_worker(&setup, &fake, "CTX_AGENT_TEST_AFTER_SCAN");
    let mut first = wait_for_gate(&listener);
    let changed = "changed  \nrow\nrow\n";
    fs::write(&path, changed).expect("race");
    first.write_all(b"1").expect("resume");
    let mut second = wait_for_gate(&listener);
    assert_eq!(
        fs::read_to_string(&path).expect("surviving change"),
        changed
    );
    second.write_all(b"1").expect("resume reread");
    let (end, _) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(end["data"]["status"], "completed");
    let results = result_texts(&setup);
    assert_eq!(results.len(), 8);
    assert_eq!(results[0].2, "     1\tone\n     2\ttwo");
    for (id, ok, message) in &results[1..3] {
        assert!(!ok, "{id}: {message}");
        assert_eq!(
            message,
            "a changed on disk since it was last read. Read it again before editing."
        );
    }
    assert_eq!(results[3], ("write".into(), false, partial_read_error("a")));
    for (id, ok, message) in &results[4..] {
        assert!(*ok, "{id}: {message}");
    }
    assert_eq!(fs::read(path).expect("replacement"), b"new");
}

#[test]
fn write_contiguous_full_read_and_truncation_guard() {
    let setup = setup(Some("replace files"));
    let dir = setup.tmp.path();
    let long = "x".repeat(3000);
    fs::write(dir.join("long"), &long).expect("long line");
    fs::write(dir.join("empty"), "").expect("empty file");
    fs::write(dir.join("partial"), "one\ntwo\n").expect("partial file");
    let large = format!("first\n{}", format!("{}\n", "x".repeat(1000)).repeat(100));
    for name in ["forward", "reverse"] {
        fs::write(dir.join(name), &large).expect("large file");
    }
    let fake = FakeProvider::start([
        tool_step(&[
            ("create", "write", r#"{"path":"self","content":"old"}"#),
            ("self", "write", r#"{"path":"self","content":"new"}"#),
            ("zero", "read", r#"{"path":"empty"}"#),
            ("empty", "write", r#"{"path":"empty","content":"new"}"#),
            ("start", "read", r#"{"path":"forward"}"#),
            ("end", "read", r#"{"path":"forward","offset":52}"#),
            (
                "edit",
                "edit",
                r#"{"path":"forward","old_string":"first","new_string":"start"}"#,
            ),
            ("forward", "write", r#"{"path":"forward","content":"new"}"#),
            ("tail", "read", r#"{"path":"reverse","offset":52}"#),
            ("head", "read", r#"{"path":"reverse"}"#),
            ("reverse", "write", r#"{"path":"reverse","content":"new"}"#),
            ("part", "read", r#"{"path":"partial","limit":1}"#),
            (
                "part_edit",
                "edit",
                r#"{"path":"partial","old_string":"one","new_string":"1"}"#,
            ),
            ("partial", "write", r#"{"path":"partial","content":"new"}"#),
            ("cut", "read", r#"{"path":"long"}"#),
            ("long", "write", r#"{"path":"long","content":"new"}"#),
        ]),
        text("done"),
    ]);
    let (end, _) = run_turn(&setup, &init_for(&setup, &fake));
    assert_eq!(end["data"]["status"], "completed");
    let results = result_texts(&setup);
    assert_eq!(results.len(), 16);
    for (id, ok, output) in results {
        if matches!(id.as_str(), "partial" | "long") {
            assert!(!ok);
            assert_eq!(output, partial_read_error(&id));
            continue;
        }
        assert!(ok, "{id}: {output}");
        match id.as_str() {
            "zero" => assert_eq!(output, "[empty file]"),
            "cut" => assert!(output.ends_with(" [line truncated]")),
            "start" | "head" => assert!(output.ends_with("Read more with offset=52.]")),
            _ => {}
        }
    }
    for name in ["self", "empty", "forward", "reverse"] {
        assert_eq!(fs::read(dir.join(name)).expect("replacement"), b"new");
    }
    assert_eq!(fs::read(dir.join("partial")).expect("edit"), b"1\ntwo\n");
    assert_eq!(
        fs::read_to_string(dir.join("long")).expect("long line"),
        long
    );
}

#[test]
fn a_tool_turn_reads_edits_and_runs_a_shell_with_events_in_order() {
    let setup = setup(Some("fix the notes"));
    let notes = setup.tmp.path().join("notes.txt");
    fs::write(&notes, "alpha\nbeta\n").expect("notes");
    let command = "echo started; sleep 1; cat notes.txt";
    let shell_args = json!({"command": command}).to_string();
    let fake = FakeProvider::start([
        tool_step(&[("toolu_r", "read", r#"{"path": "notes.txt"}"#)]),
        tool_step(&[(
            "toolu_e",
            "edit",
            r#"{"path": "notes.txt", "old_string": "beta", "new_string": "gamma"}"#,
        )]),
        tool_step(&[("toolu_s", "shell", shell_args.as_str())]),
        text("done"),
    ]);
    let mut worker = spawn(&setup);
    worker.init(&init_for(&setup, &fake));
    let (output, mut frames) = worker.until("shell output", |f| {
        is_event("tool.output")(f) && f["data"]["call_id"] == "toolu_s"
    });
    assert_eq!(output["data"]["chunk"], "started\n");
    frames.push(output);
    worker.request("w1", "session.attach", &json!({"session": setup.sid}));
    let (snapshot, before) = worker.until("the snapshot", is_res("w1"));
    frames.extend(before);
    let inflight = &snapshot["data"]["inflight"];
    assert_eq!(inflight["step"], 3);
    assert_eq!(inflight["text"], "");
    assert_eq!(
        inflight["tools"],
        json!([{"call_id": "toolu_s", "tool": "shell", "args": {"command": command},
                "output_tail": "started\n"}])
    );
    let (finished, rest) = worker.until("turn end", is_event("turn.finished"));
    frames.extend(rest);
    assert_eq!(finished["data"]["status"], "completed");
    assert_eq!(finished["data"]["stop"], "end");
    assert_eq!(fs::read_to_string(&notes).expect("notes"), "alpha\ngamma\n");
    check_tool_turn_frames(&setup, &frames);
    check_tool_turn_records(&setup);
    check_tool_turn_requests(&fake);
    worker.request("w2", "session.attach", &json!({"session": setup.sid}));
    assert_eq!(worker.ok("w2")["inflight"], Value::Null);
}

/// The calls' events: arguments, order within a call and after the
/// step's usage, the group reports, and what `tool.finished` carries.
fn check_tool_turn_frames(setup: &Setup, frames: &[Value]) {
    let started = frames
        .iter()
        .find(|f| f["type"] == "tool.started" && f["data"]["call_id"] == "toolu_r")
        .expect("read started");
    assert_eq!(
        started["data"],
        json!({"agent_id": setup.sid, "call_id": "toolu_r", "tool": "read",
               "args": {"path": "notes.txt"}})
    );
    assert_eq!(
        call_order(frames, "toolu_r"),
        [
            "tool.started",
            "internal.state",
            "tool.finished",
            "item.added"
        ]
    );
    let shell_order = call_order(frames, "toolu_s");
    assert_eq!(
        shell_order.first().map(String::as_str),
        Some("tool.started")
    );
    assert_eq!(
        shell_order[shell_order.len() - 3..],
        ["internal.state", "tool.finished", "item.added"]
    );
    assert!(shell_order.iter().any(|t| t == "tool.output"));
    let pgids: Vec<bool> = frames
        .iter()
        .filter(|f| f["type"] == "internal.tool_pgid")
        .map(|f| f["data"]["running"] == true)
        .collect();
    assert_eq!(pgids, [true, false]);
    let usage_at = frames
        .iter()
        .position(|f| f["type"] == "usage")
        .expect("step usage");
    let first_call = frames
        .iter()
        .position(|f| f["type"] == "tool.started")
        .expect("first call");
    assert!(usage_at < first_call);
    assert_eq!(
        finished_call(frames, "toolu_r"),
        json!({"call_id": "toolu_r", "ok": true, "result": "     1\talpha\n     2\tbeta"})
    );
    assert_eq!(
        finished_call(frames, "toolu_e"),
        json!({"call_id": "toolu_e", "ok": true,
               "result": "Edited notes.txt: 1 replacement(s) at line(s) 2"})
    );
}

/// The results stored in call order, between the assistant items.
fn check_tool_turn_records(setup: &Setup) {
    assert_eq!(
        result_texts(setup),
        [
            ("toolu_r".into(), true, "     1\talpha\n     2\tbeta".into()),
            (
                "toolu_e".into(),
                true,
                "Edited notes.txt: 1 replacement(s) at line(s) 2".into()
            ),
            (
                "toolu_s".into(),
                true,
                "started\nalpha\ngamma\n[exit code: 0]".into()
            ),
        ]
    );
    let kinds: Vec<String> = setup
        .records()
        .iter()
        .map(|r| r["k"].as_str().unwrap_or_default().to_owned())
        .collect();
    assert_eq!(
        kinds,
        [
            "header",
            "user",
            "queued",
            "state",
            "user",
            "assistant",
            "tool_result",
            "assistant",
            "tool_result",
            "assistant",
            "tool_result",
            "assistant",
            "state"
        ]
    );
}

/// Every request offers the same four tools and no `tool_choice`; the
/// next request carries the result.
fn check_tool_turn_requests(fake: &FakeProvider) {
    let requests = fake.requests();
    assert_eq!(requests.len(), 4);
    let tools = requests[0].json()["tools"].clone();
    let names: Vec<&str> = tools
        .as_array()
        .expect("tools")
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    assert_eq!(names, TOOL_NAMES);
    for request in &requests {
        let body = request.json();
        assert_eq!(body["tools"], tools);
        assert!(body.get("tool_choice").is_none());
    }
    let second = requests[1].json();
    let messages = second["messages"].as_array().expect("messages");
    assert_eq!(
        messages.last().map(|m| m["content"].clone()),
        Some(json!([{"type": "tool_result", "tool_use_id": "toolu_r",
                     "content": [{"type": "text", "text": "     1\talpha\n     2\tbeta"}]}]))
    );
}

#[test]
fn unknown_tools_and_bad_arguments_get_error_results_and_the_turn_goes_on() {
    let setup = setup(Some("go"));
    let fake = FakeProvider::start([
        tool_step(&[
            ("t1", "grep", "{}"),
            ("t2", "read", r#"{"path": "a"#),
            ("t3", "read", "{}"),
            ("t4", "write", r#"{"path": "new.txt", "content": "hi"}"#),
        ]),
        text("done"),
    ]);
    let (finished, frames) = run_turn(&setup, &init_for(&setup, &fake));
    assert_eq!(finished["data"]["status"], "completed");
    let unknown = format!("unknown tool grep; the tools are {}", TOOL_NAMES.join(", "));
    let invalid = r#"{"INVALID_JSON":"{\"path\": \"a"}"#;
    assert_eq!(
        result_texts(&setup),
        [
            ("t1".into(), false, unknown.clone()),
            ("t2".into(), false, invalid.into()),
            ("t3".into(), false, "missing required field path".into()),
            (
                "t4".into(),
                true,
                "Wrote 2 bytes to new.txt (new file)".into()
            ),
        ]
    );
    assert_eq!(
        finished_call(&frames, "t1"),
        json!({"call_id": "t1", "ok": false, "error": unknown})
    );
    for id in ["t1", "t2", "t3", "t4"] {
        assert_eq!(
            call_order(&frames, id),
            [
                "tool.started",
                "internal.state",
                "tool.finished",
                "item.added"
            ],
            "{id}"
        );
    }
    let started_t2 = frames
        .iter()
        .find(|f| f["type"] == "tool.started" && f["data"]["call_id"] == "t2")
        .expect("t2 started");
    assert_eq!(started_t2["data"]["args"], r#"{"path": "a"#);
    assert_eq!(
        fs::read_to_string(setup.tmp.path().join("new.txt")).expect("new file"),
        "hi"
    );
    let second = fake.requests()[1].json();
    let results = second["messages"]
        .as_array()
        .and_then(|m| m.last())
        .map(|m| m["content"].clone())
        .expect("results");
    assert_eq!(results[0]["is_error"], true);
    assert_eq!(results[0]["content"][0]["text"], unknown);
    assert!(results[3].get("is_error").is_none());
}

#[test]
fn the_shell_gets_its_three_streams_its_environment_and_the_working_directory() {
    let setup = setup(Some("go"));
    let command = r#"ls /proc/$$/fd; echo "$PAGER $GIT_PAGER $TERM $NO_COLOR $CTX_AGENT_SESSION"; pwd -P; echo oops >&2; exit 3"#;
    let args = json!({"command": command}).to_string();
    let fake = FakeProvider::start([tool_step(&[("s1", "shell", args.as_str())]), text("done")]);
    run_turn(&setup, &init_for(&setup, &fake));
    let cwd = fs::canonicalize(setup.tmp.path()).expect("cwd");
    assert_eq!(
        result_texts(&setup),
        [(
            "s1".into(),
            true,
            format!(
                "0\n1\n2\ncat cat dumb 1 {}\n{}\noops\n[exit code: 3]",
                setup.sid,
                cwd.display()
            )
        )]
    );
}

#[test]
fn a_shell_runs_without_a_terminal_and_sets_git_defaults_only_when_unset() {
    let parent_sid = nix::unistd::getsid(None).expect("parent sid").as_raw();
    let command = r#"
read -r _ rest < /proc/$$/stat
rest=${rest##*) }
set -- $rest
tty=$5
pgid=$3
sid=$4
tty_err=ok
if (read -r _ </dev/tty) 2>/dev/null; then tty_err=read; else tty_err=fail; fi
printf '%s %s %s %s %s %s %s\n' "$$" "$pgid" "$sid" "$tty" "$tty_err" "$GIT_EDITOR" "$GIT_TERMINAL_PROMPT"
"#;
    let args = json!({"command": command}).to_string();

    let defaults = setup(Some("go"));
    let fake = FakeProvider::start([tool_step(&[("s1", "shell", args.as_str())]), text("done")]);
    let mut worker = spawn_with(&defaults, |cmd| {
        cmd.env_remove("GIT_EDITOR")
            .env_remove("GIT_TERMINAL_PROMPT");
    });
    worker.init(&init_for(&defaults, &fake));
    let (finished, _) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["status"], "completed");
    let out = &result_texts(&defaults)[0].2;
    let line = out.lines().next().expect("output line");
    let fields: Vec<&str> = line.split(' ').collect();
    assert_eq!(fields.len(), 7, "{out}");
    let pid: i32 = fields[0].parse().expect("pid");
    let group: i32 = fields[1].parse().expect("pgid");
    let session: i32 = fields[2].parse().expect("sid");
    assert_eq!(group, pid, "shell leads its own process group: {out}");
    assert_ne!(
        session, parent_sid,
        "worker detached into its own session: {out}"
    );
    assert_ne!(
        session, group,
        "shell group is distinct from worker session: {out}"
    );
    assert_eq!(fields[3], "0", "no controlling terminal: {out}");
    assert_eq!(fields[4], "fail", "/dev/tty must fail at once: {out}");
    assert_eq!(fields[5], "true");
    assert_eq!(fields[6], "0");

    let custom = setup(Some("go"));
    let fake = FakeProvider::start([tool_step(&[("s1", "shell", args.as_str())]), text("done")]);
    let mut worker = spawn_with(&custom, |cmd| {
        cmd.env("GIT_EDITOR", "custom-editor")
            .env("GIT_TERMINAL_PROMPT", "1");
    });
    worker.init(&init_for(&custom, &fake));
    let (finished, _) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["status"], "completed");
    let out = &result_texts(&custom)[0].2;
    let fields: Vec<&str> = out.lines().next().expect("line").split(' ').collect();
    assert_eq!(fields[5], "custom-editor");
    assert_eq!(fields[6], "1");
}

#[test]
fn a_shell_past_its_timeout_is_killed_with_its_group() {
    let setup = setup(Some("go"));
    let args = json!({"command": "echo before; sleep 30 & sleep 30", "timeout_s": 1}).to_string();
    let fake = FakeProvider::start([tool_step(&[("s1", "shell", args.as_str())]), text("done")]);
    let started = Instant::now();
    let (finished, frames) = run_turn(&setup, &init_for(&setup, &fake));
    assert!(started.elapsed() < Duration::from_secs(8));
    assert_eq!(finished["data"]["status"], "completed");
    let text = "before\n[timed out after 1 s; process group killed]";
    assert_eq!(
        finished_call(&frames, "s1"),
        json!({"call_id": "s1", "ok": false, "error": text})
    );
    assert_eq!(result_texts(&setup), [("s1".into(), false, text.into())]);
}

#[test]
fn a_background_process_holding_the_output_is_drained_for_two_seconds() {
    let setup = setup(Some("go"));
    let args = json!({"command": "(sleep 5; echo late) & echo now"}).to_string();
    let fake = FakeProvider::start([tool_step(&[("s1", "shell", args.as_str())]), text("done")]);
    let mut worker = spawn(&setup);
    worker.init(&init_for(&setup, &fake));
    worker.until("the shell start", is_event("tool.started"));
    let started = Instant::now();
    worker.until("the shell end", is_event("tool.finished"));
    let took = started.elapsed();
    assert!(
        took >= Duration::from_secs(2) && took < Duration::from_secs(5),
        "{took:?}"
    );
    worker.until("turn end", is_event("turn.finished"));
    assert_eq!(
        result_texts(&setup),
        [(
            "s1".into(),
            true,
            "now\n[a background process still held the output 2 s after sh exited; its later output is lost and its next write gets SIGPIPE. Redirect background output to a file.]\n[exit code: 0]".into()
        )]
    );
}

#[test]
fn a_shell_whose_timeout_falls_while_its_output_drains_keeps_its_exit_code() {
    let setup = setup(Some("go"));
    let args = json!({"command": "(sleep 5; echo late) & echo now", "timeout_s": 1}).to_string();
    let fake = FakeProvider::start([tool_step(&[("s1", "shell", args.as_str())]), text("done")]);
    let (finished, _) = run_turn(&setup, &init_for(&setup, &fake));
    assert_eq!(finished["data"]["status"], "completed");
    assert_eq!(
        result_texts(&setup),
        [(
            "s1".into(),
            true,
            "now\n[a background process still held the output 2 s after sh exited; its later output is lost and its next write gets SIGPIPE. Redirect background output to a file.]\n[exit code: 0]".into()
        )]
    );
}

#[test]
fn shell_output_over_32_kib_is_spilled_to_a_file_named_by_turn_step_and_call() {
    let setup = setup(Some("go"));
    let command = "i=0; while [ $i -lt 1000 ]; do echo 0123456789012345678901234567890123456789; i=$((i+1)); done";
    let args = json!({"command": command}).to_string();
    let fake = FakeProvider::start([
        tool_step(&[
            ("s1", "shell", r#"{"command": "true"}"#),
            ("s2", "shell", args.as_str()),
        ]),
        text("done"),
    ]);
    run_turn(&setup, &init_for(&setup, &fake));
    let results = setup.records_of("tool_result");
    assert_eq!(results[0].get("spill"), None);
    assert_eq!(results[1]["spill"], "spill/t1-s1-c2.txt");
    let session = setup.state.session(&setup.sid).expect("session dir");
    let path = session.join("spill/t1-s1-c2.txt");
    assert_eq!(fs::metadata(&path).expect("spill file").len(), 41_000);
    let text = item_text(&results[1]);
    let marker = format!(
        "\n[... {} bytes omitted; full output (41000 bytes) saved to {} ...]\n",
        41_000 - 2 * 8192,
        path.display()
    );
    assert!(text.contains(&marker), "{text}");
    assert!(text.ends_with("0123456789\n[exit code: 0]"));
}

#[test]
fn an_interrupt_kills_the_running_shell_and_the_calls_after_it_do_not_run() {
    let setup = setup(Some("go"));
    fs::write(setup.tmp.path().join("a.txt"), "a\n").expect("file");
    let args = json!({"command": "echo started; sleep 30"}).to_string();
    let fake = FakeProvider::start([tool_step(&[
        ("s1", "shell", args.as_str()),
        ("r1", "read", r#"{"path": "a.txt"}"#),
    ])]);
    let mut worker = spawn(&setup);
    worker.init(&init_for(&setup, &fake));
    worker.until("shell output", is_event("tool.output"));
    worker.request("w1", "session.interrupt", &json!({"session": setup.sid}));
    let (res, frames) = worker.until("the interrupt answer", is_res("w1"));
    assert_eq!(res["ok"], true);
    let text = "started\n[interrupted; process group killed]";
    assert_eq!(
        finished_call(&frames, "s1"),
        json!({"call_id": "s1", "ok": false, "error": text})
    );
    assert_eq!(call_order(&frames, "r1"), ["item.added"]);
    assert!(
        !frames
            .iter()
            .any(|f| f["type"] == "tool.started" && f["data"]["call_id"] == "r1")
    );
    let finished = frames
        .iter()
        .find(|f| f["type"] == "turn.finished")
        .expect("turn end");
    assert_eq!(finished["data"]["status"], "interrupted");
    assert_eq!(finished["data"]["stop"], "tool_use");
    assert_eq!(
        result_texts(&setup),
        [
            ("s1".into(), false, text.into()),
            (
                "r1".into(),
                false,
                "[not run: the turn was interrupted]".into()
            ),
        ]
    );
    let records = setup.records();
    let last_two: Vec<&str> = records[records.len() - 2..]
        .iter()
        .map(|r| r["k"].as_str().unwrap_or_default())
        .collect();
    assert_eq!(last_two, ["tool_result", "state"]);
}

#[test]
fn a_turn_timeout_during_the_calls_gives_them_timeout_results() {
    let setup = setup(Some("go"));
    let args = json!({"command": "sleep 30"}).to_string();
    let fake = FakeProvider::start([tool_step(&[
        ("s1", "shell", args.as_str()),
        ("s2", "shell", args.as_str()),
    ])]);
    let limits = Limits {
        turn_max_s: 2,
        ..limits()
    };
    let (finished, _) = run_turn(
        &setup,
        &init_frame(&setup, Some(profile(&fake.base_url())), None, limits),
    );
    assert_eq!(finished["data"]["status"], "timeout");
    assert_eq!(
        result_texts(&setup),
        [
            (
                "s1".into(),
                false,
                "[no output]\n[the turn timed out; process group killed]".into()
            ),
            ("s2".into(), false, "[not run: the turn timed out]".into()),
        ]
    );
}

#[test]
fn a_call_repeated_five_times_is_warned_and_a_sixth_ends_the_turn() {
    let setup = setup(Some("go"));
    fs::write(setup.tmp.path().join("a.txt"), "a\n").expect("file");
    let read = r#"{"path": "a.txt"}"#;
    let same = r#"{"path":"a.txt"}"#;
    let mut replies: Vec<Reply> = (1..=5)
        .map(|i| {
            let id = format!("r{i}");
            let args = if i % 2 == 0 { same } else { read };
            tool_step(&[(id.as_str(), "read", args)])
        })
        .collect();
    replies.push(tool_step(&[
        ("r6", "read", read),
        ("s7", "shell", r#"{"command": "true"}"#),
    ]));
    let fake = FakeProvider::start(replies);
    let (finished, frames) = run_turn(&setup, &init_for(&setup, &fake));
    assert_eq!(finished["data"]["status"], "failed");
    assert_eq!(
        finished["data"]["error"],
        json!({"kind": "loop_detected",
               "message": "the same tool calls repeated after a loop warning"})
    );
    assert_eq!(finished["data"]["stop"], "tool_use");
    let note = "\n\n[ctx-agent: this call returned the same result 5 times in a row. Stop repeating it; check whether it makes progress and change approach.]";
    let results = result_texts(&setup);
    assert_eq!(results.len(), 7);
    for (i, (id, ok, text)) in results.iter().enumerate().take(6) {
        assert!(ok, "{id}");
        assert_eq!(text.ends_with(note), i == 4, "{id}: {text}");
    }
    assert_eq!(
        results[6],
        (
            "s7".into(),
            false,
            "[not run: the turn ended after a repeated tool call]".into()
        )
    );
    assert!(
        finished_call(&frames, "r5")["result"]
            .as_str()
            .is_some_and(|t| t.ends_with(note))
    );
    assert_eq!(setup.last_state()["reason"], "loop_detected");
}

/// A build in the background, polled with one command more often than a
/// loop may go on.
#[test]
fn polling_a_build_whose_output_changes_does_not_end_the_turn() {
    let setup = setup(Some("go"));
    let poll = r#"{"command": "echo step >> build.log; wc -l < build.log"}"#;
    let mut replies: Vec<Reply> = (1..=12)
        .map(|i| tool_step(&[(format!("p{i}").as_str(), "shell", poll)]))
        .collect();
    replies.push(text("built"));
    let fake = FakeProvider::start(replies);
    let (finished, _) = run_turn(&setup, &init_for(&setup, &fake));
    assert_eq!(finished["data"]["status"], "completed", "{finished}");
    let results = result_texts(&setup);
    assert_eq!(results.len(), 12);
    assert_eq!(results[11].2, "12\n[exit code: 0]");
}

#[expect(clippy::similar_names, reason = "step and stop name the record fields")]
fn assistant_item(turn: u64, step: u64, parts: Vec<NeutralPart>, stop: Stop) -> Item {
    Item::Assistant(AssistantRecord {
        cut_call: false,
        boot_id: None,
        at: String::new(),
        id: 0,
        turn,
        step,
        provider: "fake".into(),
        dialect: Dialect::Chat,
        base_url: "http://127.0.0.1:9/v1".into(),
        model: "fake-model".into(),
        parts,
        native: Native {
            dialect: Dialect::Chat,
            json: json!({}),
        },
        stop,
        usage: Usage {
            input_tokens: 10,
            output_tokens: 4,
            cache_read_tokens: 0,
            cache_write_tokens: 0,
            reasoning_tokens: None,
        },
        cred: None,
    })
}

fn shell_call(id: &str) -> NeutralPart {
    NeutralPart::ToolCall {
        call_id: id.into(),
        name: "shell".into(),
        args: r#"{"command": "ls"}"#.into(),
    }
}

const INTERRUPTED_CALL: &str = "[interrupted: the agent process restarted before this call finished; it may have partly run. Check its effects before retrying.]";

#[test]
fn a_resumed_turn_whose_final_answer_is_stored_ends_without_a_step() {
    let setup = setup(Some("go"));
    append_state(&setup, state_record(SessionState::Running, 1));
    append_item(&setup, user_item(1, vec![1]));
    append_item(
        &setup,
        assistant_item(
            1,
            1,
            vec![NeutralPart::Text {
                text: "all done".into(),
            }],
            Stop::End,
        ),
    );
    let mut worker = spawn(&setup);
    worker.init(&resume_frame(&setup, unreached()));
    let (started, _) = worker.until("the resumed turn", is_event("turn.started"));
    assert_eq!(
        started["data"],
        json!({"agent_id": setup.sid, "turn": 1, "cause": "resume", "inputs": [2]})
    );
    let (finished, before) = worker.until("turn end", is_event("turn.finished"));
    assert!(!has_type(&before, "provider.retrying"));
    assert!(!has_type(&before, "item.added"));
    assert!(before.iter().any(|f| {
        is_event("internal.state")(f)
            && f["data"]["state"] == "completed"
            && f["data"]["grants"] == 1
    }));
    assert_eq!(finished["data"]["status"], "completed");
    assert_eq!(finished["data"]["stop"], "end");
    assert_eq!(finished["data"]["usage"], step_usage());
    let last = setup.last_state();
    assert_eq!(last["state"], "completed");
    assert_eq!(last["usage"], step_usage());
    assert_eq!(setup.records_of("assistant").len(), 1);
}

#[test]
fn calls_left_by_a_killed_turn_get_their_results_after_its_end_record() {
    let setup = setup(Some("go"));
    append_state(&setup, state_record(SessionState::Running, 1));
    append_item(&setup, user_item(1, vec![1]));
    append_item(
        &setup,
        assistant_item(
            1,
            1,
            vec![shell_call("c1"), shell_call("c2")],
            Stop::ToolUse,
        ),
    );
    let mut end = setup.last_state();
    end["state"] = json!("completed");
    end["reason"] = json!("interrupted");
    end["status"] = json!("interrupted");
    let transcript = setup
        .state
        .session(&setup.sid)
        .expect("session dir")
        .join("transcript.jsonl");
    let mut file = fs::OpenOptions::new()
        .append(true)
        .open(&transcript)
        .expect("transcript");
    writeln!(file, "{end}").expect("the kill path's end record");
    let mut worker = spawn(&setup);
    worker.init(&init_frame(&setup, Some(unreached()), None, limits()));
    let (_, before) = worker.until("the idle report", |f| {
        is_event("internal.state")(f) && f["data"]["grants"] == 1
    });
    assert!(!has_type(&before, "turn.finished"));
    assert!(!has_type(&before, "item.added"));
    let records = setup.records();
    let tail: Vec<(&str, Value)> = records[records.len() - 3..]
        .iter()
        .map(|r| (r["k"].as_str().unwrap_or_default(), r["turn"].clone()))
        .collect();
    assert_eq!(
        tail,
        [
            ("state", json!(1)),
            ("tool_result", json!(1)),
            ("tool_result", json!(1))
        ]
    );
    assert_eq!(
        result_texts(&setup),
        [
            ("c1".into(), false, INTERRUPTED_CALL.into()),
            (
                "c2".into(),
                false,
                ctx_agent::store::NOT_STARTED_CALL.into()
            ),
        ]
    );
}

#[test]
fn a_resumed_turn_cut_during_a_call_sends_the_next_step_with_its_repaired_result() {
    let setup = setup(Some("go"));
    append_state(&setup, state_record(SessionState::Running, 1));
    append_item(&setup, user_item(1, vec![1]));
    append_item(
        &setup,
        assistant_item(1, 1, vec![shell_call("c1")], Stop::ToolUse),
    );
    let fake = FakeProvider::start([text("after")]);
    let mut worker = spawn(&setup);
    worker.init(&resume_frame(&setup, profile(&fake.base_url())));
    let (finished, _) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["status"], "completed");
    assert_eq!(
        result_texts(&setup),
        [("c1".into(), false, INTERRUPTED_CALL.into())]
    );
    let steps: Vec<Value> = setup
        .records_of("assistant")
        .iter()
        .map(|a| a["step"].clone())
        .collect();
    assert_eq!(steps, [json!(1), json!(2)]);
    let sent = fake.requests()[0].json();
    let last = sent["messages"]
        .as_array()
        .and_then(|m| m.last())
        .cloned()
        .expect("a last message");
    assert_eq!(
        last["content"],
        json!([{"type": "tool_result", "tool_use_id": "c1", "is_error": true,
                "content": [{"type": "text", "text": INTERRUPTED_CALL}]}])
    );
}

const SUMMARY_OPENING: &str = "This session is being compacted to free context.";
const CLEARED: &str =
    "[output cleared by ctx-agent to save context; run the tool again if you need it]";
const TOO_LARGE: &str =
    "The earlier part of this session was too large to summarize and was removed from context.";
/// The ceiling of a 32,768-token window whose requests cap output at
/// 8,192 tokens: the window less the cap and 4,096.
const CEILING_32K: u64 = 32_768 - 8192 - 4096;

/// The `fake` profile with a window of `window` tokens and an output cap
/// of `max_tokens`; `binding` binds thinking to the unchanged prefix.
fn windowed(base_url: &str, window: u64, max_tokens: u64, binding: bool) -> ResolvedProvider {
    let mut resolved = profile(base_url);
    resolved.provider.capabilities = Some(Capabilities {
        window: Some(window),
        max_tokens: Some(max_tokens),
        binding: Some(binding),
        ..Capabilities::default()
    });
    resolved
}

/// `internal.init` for `provider` with `compaction` as the compaction
/// settings.
fn init_compaction(setup: &Setup, provider: ResolvedProvider, compaction: &Compaction) -> Value {
    let mut frame = init_frame(setup, Some(provider), None, limits());
    frame["data"]["config"]["compaction"] =
        serde_json::to_value(compaction).expect("compaction encodes");
    frame
}

fn usage_of(input: u64, output: u64) -> Tokens {
    Tokens {
        input,
        output,
        ..TOKENS
    }
}

/// A step that runs `command` in the shell as call `id` and reports
/// `input` input tokens.
fn shell_step(id: &str, command: &str, input: u64) -> Reply {
    shell_steps(&[(id, command)], input)
}

/// A step that runs one shell command per `(id, command)` and reports
/// `input` input tokens.
fn shell_steps(calls: &[(&str, &str)], input: u64) -> Reply {
    let args: Vec<String> = calls
        .iter()
        .map(|(_, command)| json!({ "command": command }).to_string())
        .collect();
    let blocks: Vec<Block> = calls
        .iter()
        .zip(&args)
        .map(|((id, _), args)| Block::call(id, "shell", &[args]))
        .collect();
    Reply::sse(anthropic_stream(&blocks, "tool_use", usage_of(input, 10)))
}

/// One step that answers `text` and reports `input` input and 10 output
/// tokens.
fn answer(text: &str, input: u64) -> Reply {
    Reply::sse(anthropic_stream(
        &[Block::text(&[text])],
        "end_turn",
        usage_of(input, 10),
    ))
}

/// The answer to a request over the window.
fn too_long() -> Reply {
    Reply::json(
        400,
        &anthropic_error(
            "invalid_request_error",
            "prompt is too long: 40000 tokens > 32768 maximum",
        ),
    )
}

fn shell_result(turn: u64, call_id: &str, bytes: usize) -> Item {
    Item::ToolResult(ToolResultRecord {
        told: ctx_agent::store::Told::default(),
        at: String::new(),
        id: 0,
        turn,
        call_id: call_id.into(),
        name: "shell".into(),
        ok: true,
        content: vec![StoredPart::Text {
            text: "a".repeat(bytes),
        }],
        spill: None,
    })
}

fn text_part(text: &str) -> NeutralPart {
    NeutralPart::Text { text: text.into() }
}

/// Finished turn `turn` on disk: an input, a shell call per entry of
/// `results` with an output of that many bytes, then a final answer.
fn finished_turn(setup: &Setup, turn: u64, results: &[usize]) {
    let (mut session, _) = WorkerSession::open(&setup.state, &setup.sid).expect("session opens");
    session
        .append_state(state_record(SessionState::Running, turn))
        .expect("state record");
    let mut items = vec![user_item(turn, Vec::new())];
    for (step, &bytes) in (1..).zip(results) {
        let id = format!("t{turn}c{step}");
        items.push(assistant_item(
            turn,
            step,
            vec![shell_call(&id)],
            Stop::ToolUse,
        ));
        items.push(shell_result(turn, &id, bytes));
    }
    let last = u64::try_from(results.len()).expect("step count") + 1;
    items.push(assistant_item(
        turn,
        last,
        vec![text_part("done")],
        Stop::End,
    ));
    for item in items {
        session.append_item(item).expect("item");
    }
    session
        .append_state(state_record(SessionState::Completed, turn))
        .expect("state record");
}

/// The messages of an Anthropic request body.
fn messages(body: &Value) -> Vec<Value> {
    body["messages"].as_array().cloned().unwrap_or_default()
}

/// Every `tool_result` block of `body` follows a `tool_use` block with its
/// id.
fn results_follow_their_calls(body: &Value) -> bool {
    let mut calls = Vec::new();
    for message in messages(body) {
        for block in message["content"].as_array().into_iter().flatten() {
            match block["type"].as_str() {
                Some("tool_use") => calls.push(block["id"].clone()),
                Some("tool_result") if !calls.contains(&block["tool_use_id"]) => return false,
                _ => {}
            }
        }
    }
    true
}

/// The text of every text block of a message, tool results included.
fn message_text(message: &Value) -> String {
    let mut text = String::new();
    for block in message["content"].as_array().into_iter().flatten() {
        if let Some(t) = block["text"].as_str() {
            text.push_str(t);
        }
        for inner in block["content"].as_array().into_iter().flatten() {
            text.push_str(inner["text"].as_str().unwrap_or_default());
        }
    }
    text
}

/// Whether `body` is a summary request: its last message holds the
/// summary prompt.
fn is_summary(body: &Value) -> bool {
    messages(body)
        .last()
        .is_some_and(|m| message_text(m).starts_with(SUMMARY_OPENING))
}

/// The text of the tool result for `call_id` in `body`.
fn sent_result(body: &Value, call_id: &str) -> String {
    messages(body)
        .iter()
        .flat_map(|m| m["content"].as_array().cloned().unwrap_or_default())
        .find(|b| b["type"] == "tool_result" && b["tool_use_id"] == call_id)
        .map(|b| message_text(&json!({ "content": [b] })))
        .unwrap_or_default()
}

fn data_of<'a>(frames: &'a [Value], wire_type: &str) -> Vec<&'a Value> {
    frames
        .iter()
        .filter(|f| f["type"] == wire_type)
        .map(|f| &f["data"])
        .collect()
}

#[test]
fn thinking_only_output_counts_toward_usage_but_keeps_tool_results() {
    let setup = setup(Some("go"));
    finished_turn(&setup, 1, &[30_000, 2_000]);
    let fake = FakeProvider::start([
        Reply::sse(anthropic_stream(
            &[Block::thinking(&["thinking"], "sig")],
            "max_tokens",
            usage_of(14_000, 8192),
        )),
        text("done"),
        text("unexpected"),
    ]);
    let provider = windowed(&fake.base_url(), 32_768, 8192, false);
    let compaction = Compaction {
        keep_tool_results: 0,
        ..Compaction::default()
    };
    let (finished, frames) = run_turn(&setup, &init_compaction(&setup, provider, &compaction));
    assert_eq!(finished["data"]["status"], "completed");
    assert_eq!(data_of(&frames, "usage")[0]["output_tokens"], 8192);
    assert_eq!(finished["data"]["usage"]["output_tokens"], 8196);
    assert!(data_of(&frames, "agent.compacted").is_empty());
    assert!(setup.records_of("clear").is_empty());
    assert!(setup.records_of("compaction").is_empty());
    let context = data_of(&frames, "context.usage");
    assert_eq!(context[0]["ceiling"], CEILING_32K);
    assert_eq!(context[0]["tokens"], 14_000);
    let requests = fake.requests();
    assert_eq!(requests.len(), 2);
    let second = requests[1].json();
    assert_eq!(sent_result(&second, "t1c1"), "a".repeat(30_000));
    assert!(message_text(messages(&second).last().expect("note")).ends_with(LENGTH_NOTE));
}

#[test]
fn a_32k_window_clears_read_tool_output_and_keeps_the_unread() {
    let setup = setup(Some("go"));
    finished_turn(&setup, 1, &[30_000, 2_000]);
    let fake = FakeProvider::start([shell_step("new", "echo fresh", 21_000), answer("ok", 100)]);
    let compaction = Compaction {
        keep_tool_results: 0,
        ..Compaction::default()
    };
    let provider = windowed(&fake.base_url(), 32_768, 8192, false);
    let (finished, frames) = run_turn(&setup, &init_compaction(&setup, provider, &compaction));
    assert_eq!(finished["data"]["status"], "completed");
    let compacted = data_of(&frames, "agent.compacted");
    assert_eq!(compacted.len(), 1, "{compacted:#?}");
    let compacted = compacted[0];
    assert_eq!(compacted["trigger"], "auto");
    assert_eq!(compacted["window"], 32_768);
    assert_eq!(compacted["elision"], json!({"cleared_tool_results": 2}));
    let before = compacted["tokens_before"].as_u64().expect("before");
    let after = compacted["tokens_after"].as_u64().expect("after");
    assert!(before > CEILING_32K, "{before}");
    assert!(after * 4 <= CEILING_32K * 3, "{after}");
    let context = data_of(&frames, "context.usage");
    assert_eq!(context[0]["ceiling"], CEILING_32K);

    let clears = setup.records_of("clear");
    assert_eq!(clears.len(), 1);
    assert_eq!(clears[0]["items"], json!([4, 6]));
    assert_eq!(clears[0]["first"], 4);
    assert_eq!(clears[0]["rewrite"], 11);
    assert!(setup.records_of("compaction").is_empty());

    let requests = fake.requests();
    assert_eq!(requests.len(), 2);
    let second = requests[1].json();
    assert_eq!(sent_result(&second, "t1c1"), CLEARED);
    assert_eq!(sent_result(&second, "t1c2"), CLEARED);
    assert!(sent_result(&second, "new").contains("fresh"));
}

/// The answer of a model that binds thinking to the messages before it, to
/// a request that changed one of them.
fn bound() -> Reply {
    Reply::json(
        400,
        &anthropic_error(
            "invalid_request_error",
            "messages.3.content.0: Invalid `signature` in `thinking` block. The block is bound to a different conversation.",
        ),
    )
}

/// The signatures of the thinking blocks `body` sends.
fn signatures(body: &Value) -> Vec<Value> {
    messages(body)
        .iter()
        .flat_map(|m| m["content"].as_array().cloned().unwrap_or_default())
        .filter(|b| b["type"] == "thinking")
        .map(|b| b["signature"].clone())
        .collect()
}

/// Runs a turn on a model taken for one that does not bind thinking. Its
/// second step clears the output of the first, and `replies` answer the
/// requests that follow.
fn turn_that_clears_before_thinking(replies: Vec<Reply>) -> (Value, Vec<Value>, FakeProvider) {
    let setup = setup(Some("go"));
    let step = |signature: &str, id: &str, command: &str, input: u64| {
        let args = json!({ "command": command }).to_string();
        Reply::sse(anthropic_stream(
            &[
                Block::thinking(&["plan"], signature),
                Block::call(id, "shell", &[&args]),
            ],
            "tool_use",
            usage_of(input, 10),
        ))
    };
    let mut script = vec![
        step("sig-1", "c1", "head -c 30000 /dev/zero | tr '\\0' a", 100),
        step("sig-2", "c2", "echo fresh", 21_000),
    ];
    script.extend(replies);
    let fake = FakeProvider::start(script);
    let mut provider = windowed(&fake.base_url(), 32_768, 8192, false);
    if let Some(caps) = &mut provider.provider.capabilities {
        caps.thinking = Some(Thinking::Adaptive);
    }
    let compaction = Compaction {
        keep_tool_results: 0,
        ..Compaction::default()
    };
    let (finished, frames) = run_turn(&setup, &init_compaction(&setup, provider, &compaction));
    (finished, frames, fake)
}

#[test]
fn a_model_that_turns_out_to_bind_thinking_gets_the_step_again_without_it() {
    let (finished, frames, fake) =
        turn_that_clears_before_thinking(vec![bound(), answer("ok", 100)]);
    assert_eq!(finished["data"]["status"], "completed", "{finished:#}");
    assert_eq!(data_of(&frames, "agent.compacted").len(), 1);
    assert_eq!(
        retry_events(&frames),
        [
            json!({"type": "provider.retrying", "attempt": 2, "delay_ms": 0,
                "reason": "thinking_mode", "discard_partial": false,
                "message": "messages.3.content.0: Invalid `signature` in `thinking` block. The block is bound to a different conversation."})
        ]
    );
    let requests = fake.requests();
    assert_eq!(requests.len(), 4);
    let (refused, sent) = (&requests[2], &requests[3]);
    assert_eq!(sent_result(&refused.json(), "c1"), CLEARED);
    assert_eq!(signatures(&refused.json()), ["sig-1", "sig-2"]);
    assert_eq!(refused.header("anthropic-beta"), None);
    // The block before the cleared output still holds.
    assert_eq!(signatures(&sent.json()), ["sig-1"]);
    assert!(sent.header("anthropic-beta").is_some());
    assert_eq!(
        sent.json()["thinking"]["block_binding"]["prefix_mismatch_behavior"],
        "drop_block"
    );
}

#[test]
fn thinking_refused_as_bound_twice_ends_the_turn() {
    let (finished, _, fake) = turn_that_clears_before_thinking(vec![bound(), bound()]);
    assert_eq!(finished["data"]["status"], "failed");
    assert_eq!(finished["data"]["error"]["kind"], "provider");
    assert_eq!(fake.requests().len(), 4);
}

#[test]
fn a_32k_window_summarizes_when_clearing_falls_short() {
    let setup = setup(Some("go"));
    finished_turn(&setup, 1, &[30_000, 2_000]);
    let fake = FakeProvider::start([
        shell_step("new", "echo fresh", 21_000),
        answer("SUMMARY", 300),
        answer("ok", 100),
    ]);
    let provider = windowed(&fake.base_url(), 32_768, 8192, false);
    let init = init_compaction(&setup, provider, &Compaction::default());
    let (finished, frames) = run_turn(&setup, &init);
    assert_eq!(finished["data"]["status"], "completed");
    assert_eq!(
        finished["data"]["usage"],
        json!({"input_tokens": 21_400, "output_tokens": 30, "cache_read_tokens": 0,
               "cache_write_tokens": 0})
    );

    let requests = fake.requests();
    assert_eq!(requests.len(), 3);
    let summary = requests[1].json();
    assert!(is_summary(&summary));
    assert!(summary["tools"].as_array().is_some_and(|t| !t.is_empty()));
    assert!(summary.get("tool_choice").is_none());
    assert_eq!(
        message_text(&messages(&summary)[0]),
        "<environment>\n</environment>"
    );
    assert!(results_follow_their_calls(&summary));
    let step = requests[2].json();
    assert!(!is_summary(&step));
    assert!(results_follow_their_calls(&step));
    let sent = messages(&step);
    assert_eq!(
        message_text(&sent[1]),
        "[Summary of earlier work in this session; items 2-4 were compacted.]\n\nSUMMARY\n\n[Client message 2]\nx"
    );

    let at = frames
        .iter()
        .position(|f| f["type"] == "agent.compacted")
        .expect("agent.compacted");
    let usage = frames[..at]
        .iter()
        .rev()
        .find(|f| f["type"] == "usage")
        .expect("the summary's usage");
    assert_eq!(usage["data"]["input_tokens"], 300);
    assert!(
        data_of(&frames, "agent.text")
            .iter()
            .all(|t| t["text"] != "SUMMARY")
    );
    assert_eq!(frames[at - 1]["type"], "internal.state");
    let compacted = &frames[at]["data"];
    assert_eq!(compacted["trigger"], "auto");
    assert_eq!(
        compacted["elision"],
        json!({"cleared_tool_results": 0, "summarized": {"from": 2, "to": 4}})
    );
    assert_eq!(frames[at + 1]["type"], "item.added");
    assert_eq!(frames[at + 1]["data"]["item"]["kind"], "compaction");
    assert_eq!(frames[at + 1]["data"]["item"].get("turn_step"), None);
    assert_eq!(frames[at + 2]["type"], "context.usage");
    assert_eq!(frames[at + 2]["data"]["estimated"], true);
    assert_eq!(frames[at + 2]["data"]["tokens"], compacted["tokens_after"]);

    assert!(setup.dir().join("transcript.1.jsonl").exists());
    let records = setup.records();
    assert_eq!(records[0]["segment"], 2);
    let kinds: Vec<&str> = records
        .iter()
        .map(|r| r["k"].as_str().unwrap_or_default())
        .collect();
    assert_eq!(
        kinds[..8],
        [
            "header",
            "user",
            "compaction",
            "assistant",
            "tool_result",
            "assistant",
            "user",
            "assistant"
        ]
    );
    let compaction = &records[2];
    assert_eq!(compaction["replaces"], json!({"from": 2, "to": 4}));
    assert_eq!(compaction["turn_step"], 1);
    assert_eq!(
        compaction["turn_usage"],
        json!({"input_tokens": 21_300, "output_tokens": 20, "cache_read_tokens": 0,
               "cache_write_tokens": 0})
    );
    let id = compaction["id"].as_u64().expect("id");
    let (ids, info) = read_history(&setup.state, &setup.sid, 0, Vec::new, |ids, item| {
        ids.push(item.id());
        true
    })
    .expect("history");
    assert_eq!(ids, (1..=id + 1).collect::<Vec<u64>>());
    assert_eq!(info.first_item, 1);
}

#[test]
fn a_1m_window_compacts_at_85_percent() {
    let setup = setup(Some("go"));
    finished_turn(&setup, 1, &[100_000]);
    let fake = FakeProvider::start([
        shell_step("one", "echo one", 849_000),
        shell_step("two", "echo two", 851_000),
        answer("SUMMARY", 300),
        answer("ok", 100),
    ]);
    let provider = windowed(&fake.base_url(), 1_000_000, 32_000, false);
    let init = init_compaction(&setup, provider, &Compaction::default());
    let (finished, frames) = run_turn(&setup, &init);
    assert_eq!(finished["data"]["status"], "completed");
    let contexts = data_of(&frames, "context.usage");
    assert_eq!(contexts[0]["window"], 1_000_000);
    assert_eq!(contexts[0]["ceiling"], 850_000);
    assert_eq!(contexts[0]["tokens"], 849_010);
    let compacted = data_of(&frames, "agent.compacted");
    assert_eq!(compacted.len(), 1);
    assert!(compacted[0]["tokens_before"].as_u64() > Some(850_000));
    assert!(compacted[0]["elision"]["summarized"].is_object());
    let summaries: Vec<bool> = fake
        .requests()
        .iter()
        .map(|r| is_summary(&r.json()))
        .collect();
    assert_eq!(summaries, [false, false, true, false]);
}

#[test]
fn a_step_that_overflows_after_its_summarize_fails_the_turn() {
    let setup = setup(Some("go"));
    finished_turn(&setup, 1, &[30_000]);
    let big = "head -c 30000 /dev/zero | tr '\\0' a";
    let fake = FakeProvider::start([
        shell_steps(&[("b1", big), ("b2", big), ("b3", big)], 21_000),
        answer("SUMMARY", 300),
        too_long(),
        too_long(),
    ]);
    let provider = windowed(&fake.base_url(), 32_768, 8192, false);
    let init = init_compaction(&setup, provider, &Compaction::default());
    let (finished, frames) = run_turn(&setup, &init);
    assert_eq!(finished["data"]["status"], "failed");
    assert_eq!(finished["data"]["error"]["kind"], "context_overflow");
    let compacted = data_of(&frames, "agent.compacted");
    assert_eq!(compacted.len(), 1);
    assert!(compacted[0]["tokens_after"].as_u64() > Some(CEILING_32K));
    let summaries: Vec<bool> = fake
        .requests()
        .iter()
        .map(|r| is_summary(&r.json()))
        .collect();
    assert_eq!(summaries, [false, true, false, false]);
    let retries = retry_events(&frames);
    assert_eq!(
        retries,
        [
            json!({"type": "provider.retrying", "attempt": 2, "delay_ms": 0,
                "reason": "context_overflow", "discard_partial": false,
                "message": "prompt is too long: 40000 tokens > 32768 maximum"})
        ]
    );
    let logs = data_of(&frames, "log");
    assert!(
        logs.iter()
            .any(|l| l["level"] == "info" && l["message"] == "nothing to compact"),
        "{logs:#?}"
    );
}

/// Waits until `path` exists.
fn wait_for_file(path: &Path) {
    let deadline = Instant::now() + WAIT;
    while !path.exists() {
        assert!(
            Instant::now() < deadline,
            "{} never appeared",
            path.display()
        );
        thread::sleep(Duration::from_millis(5));
    }
}

/// A turn whose step after a tool call summarizes on a binding model, so
/// the call's exchange is summarized too; the worker is killed while it
/// rotates the transcript, when `file` appears, and `active` says whether
/// the active segment is then in place. The next worker resumes the turn.
fn crash_during_rewrite(file: &str, active: bool) -> (Setup, FakeProvider, Value) {
    let setup = setup(Some("go"));
    let fake = FakeProvider::start([shell_step("c1", "echo hi", 25_000), answer("SUMMARY", 300)]);
    let provider = windowed(&fake.base_url(), 32_768, 8192, true);
    let mut first = spawn_with(&setup, |command| {
        command.env("CTX_AGENT_TEST_ROTATE_PAUSE_MS", "2000");
    });
    first.init(&init_compaction(
        &setup,
        provider.clone(),
        &Compaction::default(),
    ));
    wait_for_file(&setup.dir().join(file));
    first.kill();
    assert!(setup.dir().join("transcript.jsonl.tmp").exists());
    assert_eq!(setup.dir().join("transcript.jsonl").exists(), active);
    fake.push(answer("after", 100));
    let mut worker = spawn(&setup);
    worker.init(&resume_frame(&setup, provider));
    let (finished, _) = worker.until("turn end", is_event("turn.finished"));
    (setup, fake, finished)
}

#[test]
fn a_crash_before_the_first_rename_resumes_from_the_old_segment() {
    let (setup, fake, finished) = crash_during_rewrite("transcript.jsonl.tmp", true);
    assert_eq!(finished["data"]["status"], "completed");
    assert!(!setup.dir().join("transcript.jsonl.tmp").exists());
    assert!(!setup.dir().join("transcript.1.jsonl").exists());
    assert_eq!(setup.records()[0]["segment"], 1);
    let steps: Vec<Value> = setup
        .records_of("assistant")
        .iter()
        .map(|a| a["step"].clone())
        .collect();
    assert_eq!(steps, [json!(1), json!(2)]);
    assert_eq!(
        finished["data"]["usage"],
        json!({"input_tokens": 25_100, "output_tokens": 20, "cache_read_tokens": 0,
               "cache_write_tokens": 0})
    );
    assert_eq!(fake.requests().len(), 3);
}

#[test]
fn a_crash_after_the_first_rename_resumes_from_the_compacted_segment() {
    let (setup, fake, finished) = crash_during_rewrite("transcript.1.jsonl", false);
    assert_eq!(finished["data"]["status"], "completed");
    let records = setup.records();
    assert_eq!(records[0]["segment"], 2);
    assert_eq!(records[0]["first_client_id"], 2);
    let compaction = &setup.records_of("compaction")[0];
    assert_eq!(compaction["replaces"], json!({"from": 2, "to": 4}));
    assert_eq!(compaction["turn_step"], 1);
    let assistants = setup.records_of("assistant");
    assert_eq!(assistants.len(), 1);
    assert_eq!(assistants[0]["step"], 2);
    assert_eq!(
        finished["data"]["usage"],
        json!({"input_tokens": 25_400, "output_tokens": 30, "cache_read_tokens": 0,
               "cache_write_tokens": 0})
    );
    let last = setup.last_state();
    assert_eq!(last["state"], "completed");
    assert_eq!(last["totals"]["usage"]["input_tokens"], 25_400);
    let step = fake.requests()[2].json();
    let sent = messages(&step);
    assert_eq!(sent.len(), 2);
    assert!(message_text(&sent[1]).starts_with("[Summary of earlier work"));
}

/// Finished turns, each an input and its answer, for a manual compaction.
fn answered_turns(setup: &Setup, turns: u64) {
    for turn in 1..=turns {
        finished_turn(setup, turn, &[]);
    }
}

/// Runs `session.compact` as a granted request on an idle worker and
/// returns the frames through the compact turn's end.
fn compact_turn(setup: &Setup, init: &Value, instructions: Option<&str>) -> Vec<Value> {
    let mut worker = spawn(setup);
    worker.init(init);
    worker.idle(1);
    let mut data = json!({"session": setup.sid, "grant": true});
    if let Some(instructions) = instructions {
        data["instructions"] = instructions.into();
    }
    worker.request("w1", "session.compact", &data);
    let (res, before) = worker.until("the compact answer", is_res("w1"));
    assert_eq!(res["ok"], true, "{res}");
    assert!(
        before
            .iter()
            .any(|f| f["type"] == "internal.state" && f["data"]["state"] == "running")
    );
    let (finished, mut frames) = worker.until("turn end", is_event("turn.finished"));
    frames.push(finished);
    frames
}

/// Compaction that keeps only the newest group.
fn keep_nothing() -> Compaction {
    Compaction {
        keep_recent_tokens: 0,
        ..Compaction::default()
    }
}

#[cfg(debug_assertions)]
#[test]
fn invalid_summary_ranges_send_nothing_and_leave_the_segment_intact() {
    let setup = setup(None);
    answered_turns(&setup, 3);
    let before = setup.records();
    let fake = FakeProvider::start([rejection(400, "invalid request")]);
    let mut worker = spawn_with(&setup, |cmd| {
        cmd.env("CTX_AGENT_TEST_INVALID_SUMMARY_RANGE", "past_end");
    });
    worker.init(&init_compaction(
        &setup,
        profile(&fake.base_url()),
        &keep_nothing(),
    ));
    worker.idle(1);
    worker.request(
        "w1",
        "session.compact",
        &json!({"session": setup.sid, "grant": true}),
    );
    let (end, _) = worker.until("compact turn end", is_event("turn.finished"));
    assert!(fake.requests().is_empty(), "sent an incomplete summary");
    assert_eq!(end["data"]["error"]["kind"], "compaction_failed");
    assert!(setup.records().starts_with(&before));
    assert!(setup.records_of("compaction").is_empty());
    assert!(!setup.dir().join("transcript.1.jsonl").exists());
}

#[test]
fn compaction_cache_prompt_and_cut_retry_fails_closed() {
    {
        let setup = setup(None);
        finished_turn(&setup, 1, &[110_000]);
        let fake = FakeProvider::start([text("summary")]);
        let provider = windowed(&fake.base_url(), 32_768, 8192, true);
        let config = Compaction {
            keep_tool_results: 0,
            ..keep_nothing()
        };
        compact_turn(&setup, &init_compaction(&setup, provider, &config), None);
        let request = fake.requests()[0].json();
        assert_eq!(sent_result(&request, "t1c1"), CLEARED);
        assert_eq!(message_text(&messages(&request)[1]), "x");
        assert!(!request.to_string().contains("oldest part"));
    }
    for (twice, thinking_only) in [(false, false), (true, false), (true, true)] {
        let setup = setup(None);
        finished_turn(&setup, 1, &[2000]);
        let original = setup.records();
        let cut = || {
            if thinking_only {
                length(&[Block::thinking(&["plan"], "sig")])
            } else {
                length(&[Block::text(&["unfinished"])])
            }
        };
        let fake = FakeProvider::start([cut(), if twice { cut() } else { text("short") }]);
        let init = init_compaction(&setup, profile(&fake.base_url()), &keep_nothing());
        let frames = compact_turn(&setup, &init, Some("Keep paths."));
        let requests = fake.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(data_of(&frames, "usage").len(), 2);
        assert!(retry_events(&frames).is_empty());
        let retry = messages(&requests[1].json());
        let prompt = message_text(retry.last().expect("prompt"));
        assert!(prompt.contains("shorter"));
        assert!(prompt.ends_with("Keep paths."));
        assert!(
            prompt.len()
                <= message_text(
                    messages(&requests[0].json())
                        .last()
                        .expect("original prompt")
                )
                .len()
        );
        assert_eq!(
            &retry[..retry.len() - 1],
            &messages(&requests[0].json())[..retry.len() - 1]
        );
        if twice {
            let end = data_of(&frames, "turn.finished")[0];
            assert_eq!(end["error"]["kind"], "compaction_failed");
            assert!(data_of(&frames, "agent.compacted").is_empty());
            assert!(setup.records().starts_with(&original));
            assert!(setup.records_of("compaction").is_empty());
        } else {
            assert_eq!(setup.records_of("compaction")[0]["summary"], "short");
        }
    }

    check_empty_summary_overflow();
    let setup = setup(Some("keep this exact request\n  including spaces"));
    finished_turn(&setup, 1, &[2000]);
    let fake = FakeProvider::start([
        shell_step("open", "echo fresh", 21_000),
        too_long(),
        too_long(),
        text("summary"),
        text("done"),
    ]);
    let provider = windowed(&fake.base_url(), 32_768, 8192, true);
    let config = Compaction {
        keep_tool_results: 0,
        ..keep_nothing()
    };
    let (end, _) = run_turn(&setup, &init_compaction(&setup, provider, &config));
    assert_eq!(end["data"]["status"], "completed");
    let requests = fake.requests();
    assert_eq!(requests.len(), 5);
    let first = requests[1].json();
    let live = messages(&requests[0].json());
    assert_eq!(
        message_text(live.last().expect("client")),
        "keep this exact request\n  including spaces"
    );
    assert_eq!(&messages(&first)[..live.len()], live);
    assert_eq!(sent_result(&first, "t1c1"), "a".repeat(2000));
    assert!(sent_result(&first, "open").contains("fresh"));
    let prompt = message_text(messages(&first).last().expect("prompt"));
    assert!(prompt.starts_with(SUMMARY_OPENING));
    assert!(!prompt.contains("except the most recent messages"));
    let cleared = requests[2].json();
    assert_eq!(sent_result(&cleared, "t1c1"), CLEARED);
    assert_eq!(messages(&cleared).len(), messages(&first).len());
    assert!(messages(&requests[3].json()).len() < messages(&cleared).len());
}

fn check_empty_summary_overflow() {
    let setup = setup(None);
    finished_turn(&setup, 1, &[2000]);
    let fake = FakeProvider::start([
        Reply::sse(anthropic_stream(&[], "max_tokens", usage_of(30, 0))),
        text("summary"),
    ]);
    let config = Compaction {
        keep_tool_results: 0,
        ..keep_nothing()
    };
    let init = init_compaction(&setup, profile(&fake.base_url()), &config);
    let frames = compact_turn(&setup, &init, None);
    let retries = data_of(&frames, "provider.retrying");
    assert_eq!(retries.len(), 1);
    assert_eq!(retries[0]["reason"], "context_overflow");
    assert_eq!(data_of(&frames, "usage").len(), 1);
    assert_eq!(data_of(&frames, "turn.finished")[0]["usage"], step_usage());
    let requests = fake.requests();
    assert_eq!(requests.len(), 2);
    let first = requests[0].json();
    let retry = requests[1].json();
    assert_eq!(sent_result(&first, "t1c1"), "a".repeat(2000));
    assert_eq!(sent_result(&retry, "t1c1"), CLEARED);
    assert_eq!(messages(&first).last(), messages(&retry).last());
    assert!(!message_text(messages(&retry).last().expect("prompt")).contains("shorter"));
}

fn check_summary_prefix(binding: bool, keep_tool_results: u32) {
    let setup = setup(None);
    let fake = FakeProvider::start([too_long(), rejection(404, "summary rejected"), text("done")]);
    let (mut session, _) = WorkerSession::open(&setup.state, &setup.sid).expect("session");
    session.append_item(user_item(1, vec![])).expect("input");
    for (step, id) in [(1, "first"), (2, "second")] {
        let Item::Assistant(mut call) =
            assistant_item(1, step, vec![shell_call(id)], Stop::ToolUse)
        else {
            unreachable!()
        };
        call.base_url = fake.base_url();
        call.dialect = Dialect::Anthropic;
        call.native = Native {
            dialect: Dialect::Anthropic,
            json: json!([
                {"type":"thinking","thinking":"plan","signature":id},
                {"type":"redacted_thinking","data":id},
                {"type":"tool_use","id":id,"name":"shell","input":{"command":"ls"}}
            ]),
        };
        session.append_item(Item::Assistant(call)).expect("call");
        session
            .append_item(shell_result(1, id, 200))
            .expect("result");
    }
    session
        .append_item(assistant_item(1, 3, vec![text_part("done")], Stop::End))
        .expect("answer");
    drop(session);
    let provider = windowed(&fake.base_url(), 32_768, 8192, binding);
    let config = Compaction {
        keep_tool_results,
        ..keep_nothing()
    };
    let mut worker = spawn(&setup);
    worker.init(&init_compaction(&setup, provider, &config));
    worker.idle(1);
    worker.request(
        "w1",
        "session.compact",
        &json!({"session":setup.sid,"grant":true}),
    );
    worker.ok("w1");
    let (end, _) = worker.until("compact turn", is_event("turn.finished"));
    assert_eq!(end["data"]["error"]["kind"], "compaction_failed");
    run_send(
        &mut worker,
        "w2",
        json!({"session":setup.sid,"text":"continue"}),
    );
    assert!(setup.records_of("stripped").is_empty());
    assert!(setup.records_of("compaction").is_empty());
    let requests = fake.requests();
    assert_eq!(requests.len(), 3);
    let first = requests[0].json();
    let retry = requests[1].json();
    let live = requests[2].json();
    assert!(is_summary(&first) && is_summary(&retry) && !is_summary(&live));
    let check = |body: &Value, expected: &[&str]| {
        let redacted: Vec<_> = messages(body)
            .iter()
            .flat_map(|m| m["content"].as_array().into_iter().flatten())
            .filter(|b| b["type"] == "redacted_thinking")
            .map(|b| b["data"].clone())
            .collect();
        assert_eq!(signatures(body), expected);
        assert_eq!(redacted, expected);
    };
    check(&first, &["first", "second"]);
    check(&live, &["first", "second"]);
    assert_eq!(sent_result(&first, "first"), "a".repeat(200));
    assert_eq!(sent_result(&live, "first"), "a".repeat(200));
    assert!(results_follow_their_calls(&retry));
    if keep_tool_results == 0 {
        assert_eq!(sent_result(&retry, "first"), CLEARED);
        assert_eq!(sent_result(&retry, "second"), CLEARED);
        check(
            &retry,
            if binding {
                &["first"]
            } else {
                &["first", "second"]
            },
        );
    } else {
        assert!(sent_result(&retry, "first").is_empty());
        assert_eq!(sent_result(&retry, "second"), "a".repeat(200));
        check(&retry, if binding { &[] } else { &["second"] });
    }
}

#[test]
fn clearing_summary_results_invalidates_only_later_bound_thinking() {
    check_summary_prefix(false, 0);
    check_summary_prefix(true, 0);
}

#[test]
fn dropping_summary_groups_invalidates_all_remaining_bound_thinking() {
    check_summary_prefix(false, 2);
    check_summary_prefix(true, 2);
}

#[test]
fn retained_clients_survive_session_rotation() {
    use ctx_agent::protocol::{CompactionTrigger, ItemRange, RetainedClientMessage};
    use ctx_agent::store::{NewCompaction, Record};

    let setup = setup(None);
    let id = append_parts(&setup, vec![InputPart::Text("first".into())]);
    let (mut session, _) = WorkerSession::open(&setup.state, &setup.sid).expect("open");
    let new = NewCompaction {
        turn: 1,
        replaces: ItemRange { from: id, to: id },
        summary: "finished".into(),
        retained_client_messages: vec![RetainedClientMessage {
            id,
            text: "first".into(),
        }],
        trigger: CompactionTrigger::Manual,
        tokens_before: 900,
        tokens_after: 100,
        provider: "fake".into(),
        model: "fake-model".into(),
        turn_continuations: 0,
        turn_stop: None,
        turn_step: 0,
        turn_usage: Usage::default(),
    };
    let saved = session.rewrite(new, vec![]).expect("rewrite").item;
    assert_eq!(saved.retained_client_messages[0].text, "first");
    drop(session);
    let (_, loaded) = WorkerSession::open(&setup.state, &setup.sid).expect("reload");
    assert_eq!(loaded.records[1], Record::Compaction(saved));
}

#[test]
fn a_dropped_first_client_leaves_later_clients_in_newest_first_priority() {
    let setup = setup(None);
    let fake = FakeProvider::start([text("first summary"), text("second summary")]);
    let compact = |keep_user_tokens| {
        let provider = windowed(&fake.base_url(), 32_768, 8192, true);
        let config = Compaction {
            keep_user_tokens,
            ..keep_nothing()
        };
        compact_turn(&setup, &init_compaction(&setup, provider, &config), None);
    };
    append_parts(&setup, vec![InputPart::Text("original".into())]);
    append_item(
        &setup,
        assistant_item(1, 1, vec![text_part("done")], Stop::End),
    );
    let earlier = append_parts(&setup, vec![InputPart::Text("earlier".into())]);
    compact(0);
    let first = &setup.records_of("compaction")[0];
    assert!(first.get("retained_client_messages").is_none());
    assert_eq!(setup.records_of("user")[1]["id"], earlier);

    let stop = append_parts(&setup, vec![InputPart::Text("stop".into())]);
    append_item(
        &setup,
        assistant_item(2, 1, vec![text_part("done")], Stop::End),
    );
    compact(7);
    assert_eq!(
        setup.records_of("compaction")[0]["retained_client_messages"],
        json!([{"id": stop, "text": "stop"}])
    );
}

fn check_retained_rotations() {
    use ctx_agent::provider::{Estimate, item_estimate};

    let setup = setup(None);
    let first = append_parts(
        &setup,
        vec![
            InputPart::Text("first\n  task".into()),
            input_image(),
            escaped_attachment(),
            InputPart::Text(" ending".into()),
        ],
    );
    let first_text = "first\n  task[attachment: image/png][attachment: lines.txt] ending";
    append_parts(&setup, vec![InputPart::Text("middle".repeat(100))]);
    let recent = append_parts(&setup, vec![InputPart::Text("recent".into())]);
    append_item(
        &setup,
        assistant_item(1, 1, vec![text_part("done")], Stop::End),
    );
    let tail = append_parts(&setup, vec![InputPart::Text("tail one".into())]);
    let fake = FakeProvider::start([
        text("first summary"),
        text("reply"),
        text("second summary"),
        text("end"),
    ]);
    let mut provider = windowed(&fake.base_url(), 32_768, 8192, true);
    provider
        .provider
        .capabilities
        .as_mut()
        .expect("caps")
        .image_input = Some(true);
    let config = Compaction {
        keep_user_tokens: 48,
        ..keep_nothing()
    };
    let init = init_compaction(&setup, provider, &config);
    let first_frames = compact_turn(&setup, &init, None);
    let first_record = &setup.records_of("compaction")[0];
    let first_messages = json!([{"id":first, "text":first_text}, {"id":recent, "text":"recent"}]);
    assert_eq!(first_record["retained_client_messages"], first_messages);
    assert_eq!(
        data_of(&first_frames, "item.added")[0]["item"]["retained_client_messages"],
        first_messages
    );

    queue_text(&setup, "next task");
    assert_eq!(run_turn(&setup, &init).0["data"]["status"], "completed");
    let last = append_parts(&setup, vec![InputPart::Text("tail two".into())]);
    let frames = compact_turn(&setup, &init, None);
    let record = &setup.records_of("compaction")[0];
    let retained = &record["retained_client_messages"];
    assert_eq!(
        retained,
        &json!([
            {"id":first,"text":first_text}, {"id":recent,"text":"recent"},
            {"id":tail,"text":"tail one"}, {"id":tail + 2,"text":"next task"}
        ])
    );
    assert_eq!(setup.records_of("user").last().expect("tail")["id"], last);
    let stored = serde_json::from_value(record.clone()).expect("compaction");
    let cost = item_estimate(&setup.dir(), &Item::Compaction(stored), false);
    let requests = fake.requests();
    let live = requests[1].json();
    let summary = requests[2].json();
    assert_eq!(
        &messages(&summary)[..messages(&live).len()],
        messages(&live)
    );
    assert!(message_text(&messages(&live)[1]).contains(first_text));
    let mut total = Estimate::default();
    total.json(&summary["system"][0]["text"]);
    total.json(&summary["tools"]);
    for user in setup.records_of("user") {
        total.json(&user);
    }
    total.add(cost);
    assert_eq!(record["tokens_after"], total.tokens());
    assert_eq!(
        data_of(&frames, "agent.compacted")[0]["tokens_after"],
        total.tokens()
    );
    queue_text(&setup, "continue");
    assert_eq!(run_turn(&setup, &init).0["data"]["status"], "completed");
    let sent = messages(&fake.requests()[3].json());
    let rendered = message_text(&sent[1]);
    assert_eq!(cost.tokens(), (rendered.len() as u64).div_ceil(4));
    let mut rest = rendered.as_str();
    for needle in [
        "second summary",
        first_text,
        "recent",
        "tail one",
        "next task",
    ] {
        assert_eq!(rendered.matches(needle).count(), 1);
        rest = rest.split_once(needle).expect("chronological").1;
    }
    assert!(!rendered.contains("tail two"));
    assert_eq!(message_text(&sent[2]), "tail two");
}

fn check_retention_limits() {
    for summary_bytes in [10, 70_000, 90_000] {
        let setup = setup(None);
        let task = "\u{754c}".repeat(10_000);
        append_parts(&setup, vec![InputPart::Text(task.clone())]);
        append_item(
            &setup,
            assistant_item(1, 1, vec![text_part("done")], Stop::End),
        );
        let fake = FakeProvider::start([text(&"s".repeat(summary_bytes))]);
        let provider = windowed(&fake.base_url(), 32_768, 8192, true);
        compact_turn(
            &setup,
            &init_compaction(&setup, provider, &keep_nothing()),
            None,
        );
        let record = &setup.records_of("compaction")[0];
        let after = record["tokens_after"].as_u64().expect("tokens");
        if summary_bytes == 90_000 {
            assert!(after > CEILING_32K);
            assert!(record.get("retained_client_messages").is_none());
        } else {
            let kept = record["retained_client_messages"][0]["text"]
                .as_str()
                .expect("task");
            assert!(task.starts_with(kept));
            let bytes = (kept.len() + "\n\n[Client message 2]\n".len()) as u64;
            assert!(bytes <= CEILING_32K);
            assert!(after <= CEILING_32K);
            if summary_bytes == 10 {
                assert!(bytes + 3 > CEILING_32K);
            } else {
                assert!(bytes < CEILING_32K);
                assert!(after + 2 >= CEILING_32K);
            }
        }
    }

    let setup = setup(Some(&"t".repeat(90_000)));
    finished_turn(&setup, 1, &[]);
    let fake = FakeProvider::start([text("small"), too_long(), too_long()]);
    let provider = windowed(&fake.base_url(), 32_768, 8192, true);
    let (end, frames) = run_turn(&setup, &init_compaction(&setup, provider, &keep_nothing()));
    assert_eq!(end["data"]["error"]["kind"], "context_overflow");
    assert_eq!(data_of(&frames, "agent.compacted").len(), 1);
    let record = &setup.records_of("compaction")[0];
    assert!(record["tokens_after"].as_u64() > Some(CEILING_32K));
    assert!(record.get("retained_client_messages").is_none());
    assert_eq!(
        fake.requests()
            .iter()
            .map(|r| is_summary(&r.json()))
            .collect::<Vec<_>>(),
        [true, false, false]
    );
}

fn check_compaction_frames() {
    const MAX: usize = 1 << 20;
    const LIMIT: usize = MAX - 65_536;
    const MARKER: &str = "\n[summary truncated to fit frame limit]";
    let mut setup = setup(None);
    finished_turn(&setup, 1, &[]);
    drop(setup.lock.take());
    let summary = "\"\n\u{754c}".repeat(160_000);
    assert!(summary.len() <= LIMIT);
    let fake = FakeProvider::start([text(&summary), text("done")]);
    let config = setup.tmp.path().join("config.toml");
    fs::write(
        &config,
        format!(
            "[limits]\nmax_frame_bytes = {MAX}\n[compaction]\nkeep_recent_tokens = 0\n\
         [providers.fake]\ndialect = \"anthropic\"\nbase_url = \"{}\"\n\
         default_model = \"fake-model\"\ncapabilities.window = 1000000\n",
            fake.base_url()
        ),
    )
    .expect("config");
    fs::set_permissions(&config, fs::Permissions::from_mode(0o600)).expect("private config");
    let mut command = Command::new(env!("CARGO_BIN_EXE_ctx-agent"));
    command
        .arg("stdio")
        .arg("--config")
        .arg(config)
        .arg("--state-dir")
        .arg(setup.state.path())
        .env("HOME", setup.tmp.path());
    let mut client = piped(command);
    client.request("h", "hello", &json!({"proto":[1]}));
    client.ok("h");
    client.request("a", "session.attach", &json!({"session":setup.sid}));
    client.ok("a");
    client.request("c", "session.compact", &json!({"session":setup.sid}));
    client.ok("c");
    let (end, frames) = client.until("compacted", is_event("turn.finished"));
    assert_eq!(end["data"]["status"], "completed");
    let event = frames
        .iter()
        .find(|f| is_event("item.added")(f))
        .expect("item.added");
    assert!(event.to_string().len() <= MAX);
    let item = &event["data"]["item"];
    assert_eq!(item["kind"], "compaction");
    assert!(item.to_string().len() <= LIMIT);
    let wire = item["summary"].as_str().expect("summary");
    let prefix = wire.strip_suffix(MARKER).expect("truncation marker");
    assert!(summary.starts_with(prefix) && !prefix.is_empty());
    assert!(item.get("retained_client_messages").is_none());
    let mut full = item.clone();
    full["summary"] = json!(summary);
    assert!(full.to_string().len() > LIMIT);
    let stored = &setup.records_of("compaction")[0];
    assert!(stored["summary"] == summary);
    assert!(stored["retained_client_messages"].is_array());
    client.request(
        "p",
        "session.history",
        &json!({"session":setup.sid,"after":3,"limit_bytes":LIMIT}),
    );
    let (page, _) = client.until("history", is_res("p"));
    assert_eq!(page["ok"], true);
    assert!(page.to_string().len() <= MAX);
    assert!(&page["data"]["items"][0] == item);
    client.request(
        "s",
        "session.send",
        &json!({"session":setup.sid,"text":"continue"}),
    );
    client.ok("s");
    client.until("next turn", is_event("turn.finished"));
    assert!(message_text(&messages(&fake.requests()[1].json())[1]).contains(&summary));
    drop(client.stdin.take());
    assert!(client.wait_exit().success());
}

#[test]
fn compaction_verbatim_client_messages_budget_and_dedup() {
    check_retained_rotations();
    check_retention_limits();
    check_compaction_frames();
}

#[test]
fn a_compact_on_an_idle_session_runs_as_its_own_turn() {
    let setup = setup(None);
    answered_turns(&setup, 2);
    let fake = FakeProvider::start([answer("SUMMARY", 300)]);
    let init = init_compaction(&setup, profile(&fake.base_url()), &keep_nothing());
    let frames = compact_turn(&setup, &init, Some("Keep the paths."));
    let started = data_of(&frames, "turn.started");
    assert_eq!(
        started[0],
        &json!({"agent_id": setup.sid, "turn": 3, "cause": "compact", "inputs": []})
    );
    let finished = frames.last().expect("turn.finished");
    assert_eq!(finished["data"]["status"], "completed");
    assert!(finished["data"].get("stop").is_none());
    assert_eq!(finished["data"]["usage"]["input_tokens"], 300);
    let compacted = data_of(&frames, "agent.compacted");
    assert_eq!(compacted[0]["trigger"], "manual");
    let summary = fake.requests()[0].json();
    assert!(
        message_text(messages(&summary).last().expect("prompt"))
            .ends_with("Additional instructions for this summary: Keep the paths.")
    );
    let states = setup.records_of("state");
    let start = states
        .iter()
        .find(|s| s["turn"] == 3)
        .expect("the compact turn's start");
    assert_eq!(start["compact"], true);
    assert_eq!(setup.records_of("compaction")[0]["trigger"], "manual");
}

#[test]
fn an_overflowed_summary_request_is_sent_again_with_half_its_span() {
    let setup = setup(None);
    answered_turns(&setup, 8);
    let fake = FakeProvider::start([too_long(), answer("SUMMARY", 300)]);
    let init = init_compaction(&setup, profile(&fake.base_url()), &keep_nothing());
    let frames = compact_turn(&setup, &init, None);
    assert_eq!(frames.last().expect("end")["data"]["status"], "completed");
    assert_eq!(
        retry_events(&frames),
        [
            json!({"type": "provider.retrying", "attempt": 2, "delay_ms": 0,
                "reason": "context_overflow", "discard_partial": false,
                "message": "prompt is too long: 40000 tokens > 32768 maximum"})
        ]
    );
    let requests = fake.requests();
    let first = messages(&requests[0].json());
    let second = messages(&requests[1].json());
    assert_eq!(first.len(), 17, "{first:#?}");
    assert_eq!(second.len(), 9, "{second:#?}");
    assert!(
        message_text(second.last().expect("prompt"))
            .contains("The oldest part of the session was too long to include here")
    );
    assert!(!message_text(first.last().expect("prompt")).contains("too long to include here"));
    let compaction = &setup.records_of("compaction")[0];
    assert_eq!(compaction["replaces"], json!({"from": 2, "to": 16}));
    assert_eq!(compaction["summary"], "SUMMARY");
}

#[test]
fn a_summary_request_that_keeps_overflowing_fails_the_compaction() {
    let setup = setup(None);
    answered_turns(&setup, 8);
    let fake = FakeProvider::start([too_long(), too_long(), too_long(), too_long()]);
    let init = init_compaction(&setup, profile(&fake.base_url()), &keep_nothing());
    let frames = compact_turn(&setup, &init, None);
    let finished = frames.last().expect("end");
    assert_eq!(finished["data"]["status"], "failed");
    assert_eq!(finished["data"]["error"]["kind"], "compaction_failed");
    assert_eq!(fake.requests().len(), 4);
    assert_eq!(retry_events(&frames).len(), 3);
    assert!(setup.records_of("compaction").is_empty());
    assert!(!setup.dir().join("transcript.1.jsonl").exists());
}

#[test]
fn a_span_with_no_group_left_to_send_gets_the_fixed_summary() {
    let setup = setup(None);
    answered_turns(&setup, 1);
    let fake = FakeProvider::start([too_long()]);
    let init = init_compaction(&setup, profile(&fake.base_url()), &keep_nothing());
    let frames = compact_turn(&setup, &init, None);
    assert_eq!(frames.last().expect("end")["data"]["status"], "completed");
    assert_eq!(fake.requests().len(), 1);
    assert!(retry_events(&frames).is_empty());
    let compaction = &setup.records_of("compaction")[0];
    assert_eq!(compaction["summary"], TOO_LARGE);
    assert_eq!(compaction["replaces"], json!({"from": 2, "to": 2}));
}

#[test]
fn a_summary_with_no_text_is_asked_again_without_tools() {
    let tool_only = |dialect| match dialect {
        Dialect::Chat => Reply::sse(chat_stream(
            &[Block::call("x1", "shell", &["{}"])],
            "tool_calls",
            TOKENS,
        )),
        _ => tool_step(&[("x1", "shell", "{}")]),
    };
    let summary = |dialect| match dialect {
        Dialect::Chat => Reply::sse(chat_stream(&[Block::text(&["S"])], "stop", TOKENS)),
        _ => text("S"),
    };
    for dialect in [Dialect::Anthropic, Dialect::Chat] {
        let setup = setup(None);
        answered_turns(&setup, 2);
        let fake = FakeProvider::start([tool_only(dialect), summary(dialect)]);
        let init = init_compaction(
            &setup,
            profile_on(&fake.base_url(), dialect),
            &keep_nothing(),
        );
        let frames = compact_turn(&setup, &init, None);
        assert_eq!(
            frames.last().expect("end")["data"]["status"],
            "completed",
            "{dialect:?}"
        );
        let requests = fake.requests();
        assert_eq!(requests.len(), 2);
        let (first, second) = (requests[0].json(), requests[1].json());
        if dialect == Dialect::Chat {
            assert_eq!(first["tool_choice"], "auto");
            assert_eq!(second["tool_choice"], "none");
        } else {
            assert!(first.get("tool_choice").is_none());
            assert_eq!(second["tool_choice"], json!({"type": "none"}));
        }
        assert_eq!(setup.records_of("compaction")[0]["summary"], "S");
        assert_eq!(data_of(&frames, "usage").len(), 2);
    }

    let setup = setup(None);
    answered_turns(&setup, 2);
    let empty = || Reply::sse(anthropic_stream(&[], "end_turn", TOKENS));
    let fake = FakeProvider::start([empty(), empty()]);
    let init = init_compaction(&setup, profile(&fake.base_url()), &keep_nothing());
    let frames = compact_turn(&setup, &init, None);
    let finished = frames.last().expect("end");
    assert_eq!(finished["data"]["status"], "failed");
    assert_eq!(
        finished["data"]["error"],
        json!({"kind": "compaction_failed", "message": "the summary response has no text"})
    );
    assert!(setup.records_of("compaction").is_empty());
}

#[test]
fn a_length_stop_with_no_output_is_an_overflow_on_every_dialect() {
    let responses = Reply::sse(
        [
            json!({"type": "response.created", "sequence_number": 0,
                   "response": {"id": "resp_fake", "status": "in_progress", "output": []}}),
            json!({"type": "response.incomplete", "sequence_number": 1,
                   "response": {"id": "resp_fake", "status": "incomplete", "output": [],
                                "incomplete_details": {"reason": "max_output_tokens"},
                                "usage": null}}),
        ]
        .iter()
        .map(|event| Frame::event(event["type"].as_str().unwrap_or_default(), event)),
    );
    let cases = [
        (
            Dialect::Anthropic,
            Reply::sse(anthropic_stream(&[], "max_tokens", usage_of(30, 0))),
        ),
        (
            Dialect::Chat,
            Reply::sse(chat_stream(&[], "length", usage_of(30, 0))),
        ),
        (Dialect::Responses, responses),
    ];
    for (dialect, reply) in cases {
        let setup = setup(Some("go"));
        compaction_off(&setup);
        let fake = FakeProvider::start([reply]);
        let init = init_frame(
            &setup,
            Some(profile_on(&fake.base_url(), dialect)),
            None,
            limits(),
        );
        let (finished, before) = run_turn(&setup, &init);
        assert_eq!(finished["data"]["status"], "failed", "{dialect:?}");
        assert_eq!(
            finished["data"]["error"],
            json!({"kind": "context_overflow",
                   "message": "the response ended at the length limit with no output"}),
            "{dialect:?}"
        );
        assert!(!has_type(&before, "usage"), "{dialect:?}");
        assert!(setup.records_of("assistant").is_empty());
    }
}

#[test]
fn a_length_stop_with_no_output_summarizes_and_resends_with_compaction_on() {
    let setup = setup(Some("go"));
    answered_turns(&setup, 2);
    let fake = FakeProvider::start([
        Reply::sse(anthropic_stream(&[], "max_tokens", usage_of(30, 0))),
        answer("SUMMARY", 300),
        answer("ok", 100),
    ]);
    let init = init_compaction(&setup, profile(&fake.base_url()), &keep_nothing());
    let (finished, frames) = run_turn(&setup, &init);
    assert_eq!(finished["data"]["status"], "completed");
    let retrying = retry_events(&frames);
    assert_eq!(retrying[0]["reason"], "context_overflow");
    let at_retry = frames
        .iter()
        .position(|f| f["type"] == "provider.retrying")
        .expect("retrying");
    let at_compacted = frames
        .iter()
        .position(|f| f["type"] == "agent.compacted")
        .expect("compacted");
    assert!(at_retry < at_compacted);
    assert_eq!(frames[at_compacted]["data"]["trigger"], "overflow");
    let compaction = &setup.records_of("compaction")[0];
    assert_eq!(compaction["trigger"], "overflow");
    assert_eq!(compaction["turn_step"], 1);
    let steps: Vec<Value> = setup
        .records_of("assistant")
        .iter()
        .map(|a| a["step"].clone())
        .collect();
    assert_eq!(steps.last(), Some(&json!(1)));
}

#[test]
fn overflow_resend_preserves_the_step_cap_and_last_tool_stop_after_a_crash() {
    for overflow in [
        too_long(),
        Reply::sse(anthropic_stream(&[], "max_tokens", usage_of(30, 0))),
    ] {
        let setup = setup(Some("go"));
        answered_turns(&setup, 2);
        let fake = FakeProvider::start([
            shell_step("first", "printf ran", 10),
            overflow,
            answer("SUMMARY", 300),
            held(LONG),
            text("unexpected"),
        ]);
        let provider = profile(&fake.base_url());
        let limits = Limits {
            max_steps_per_turn: 2,
            ..limits()
        };
        let mut init = init_frame(&setup, Some(provider.clone()), None, limits.clone());
        init["data"]["config"]["compaction"] = json!(keep_nothing());
        let mut first = spawn(&setup);
        first.init(&init);
        assert_eq!(fake.wait_requests(4, WAIT).len(), 4);
        first.kill();
        let compaction = &setup.records_of("compaction")[0];
        assert_eq!(compaction["trigger"], "overflow");
        assert_eq!(compaction["turn_step"], 2);
        let (finished, _) = run_turn(&setup, &resume_frame_with(&setup, provider, limits));
        assert_eq!(finished["data"]["error"]["kind"], "step_limit");
        assert_eq!(finished["data"]["stop"], "tool_use");
        assert_eq!(fake.requests().len(), 4);
    }
}

#[test]
fn automatic_compaction_preserves_a_thinking_only_stop_on_resume_and_interrupt() {
    let setup = setup(Some("go"));
    answered_turns(&setup, 2);
    let fake = FakeProvider::start([
        Reply::sse(anthropic_stream(
            &[Block::thinking(&["thinking"], "sig")],
            "max_tokens",
            usage_of(21_000, 20),
        )),
        answer("SUMMARY", 300),
        text("late").delay(LONG),
        text("late").delay(LONG),
    ]);
    let provider = windowed(&fake.base_url(), 32_768, 8192, false);
    let mut first = spawn(&setup);
    first.init(&init_compaction(&setup, provider.clone(), &keep_nothing()));
    assert_eq!(fake.wait_requests(3, WAIT).len(), 3);
    first.kill();
    let compaction = &setup.records_of("compaction")[0];
    assert_eq!(compaction["trigger"], "auto");
    assert_eq!(compaction["turn_continuations"], 1);
    assert!(setup.records_of("step_outcome").is_empty());
    let mut worker = spawn(&setup);
    worker.init(&resume_frame(&setup, provider));
    assert_eq!(fake.wait_requests(4, WAIT).len(), 4);
    worker.request("w1", "session.interrupt", &json!({"session": setup.sid}));
    let (finished, _) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["status"], "interrupted");
    assert_eq!(finished["data"]["stop"], "length");
    assert_eq!(compaction["turn_stop"], "length");
    assert_eq!(notes(&setup).len(), 1);
}

#[test]
fn resume_counts_an_empty_step_resent_after_overflow() {
    use std::os::unix::process::ExitStatusExt;

    let setup = setup(Some("go"));
    answered_turns(&setup, 2);
    let fake = FakeProvider::start([
        Reply::sse(anthropic_stream(&[], "max_tokens", usage_of(30, 0))),
        answer("SUMMARY", 300),
        empty_reply(),
        text("done"),
    ]);
    let mut worker = spawn_with(&setup, |cmd| {
        cmd.env("CTX_AGENT_TEST_CRASH_AFTER", "step_1");
    });
    worker.send(&init_compaction(
        &setup,
        profile(&fake.base_url()),
        &keep_nothing(),
    ));
    assert_eq!(worker.wait_exit().signal(), Some(9));
    let compaction = &setup.records_of("compaction")[0];
    assert_eq!(compaction["turn_step"], 1);
    assert_eq!(setup.records_of("step_outcome")[0]["step"], 1);
    let (finished, _) = run_turn(&setup, &resume_frame(&setup, profile(&fake.base_url())));
    assert_eq!(finished["data"]["status"], "completed");
    let before = compaction["turn_usage"]["output_tokens"]
        .as_u64()
        .expect("usage");
    assert_eq!(finished["data"]["usage"]["output_tokens"], before + 8);
    assert_eq!(notes(&setup).len(), 1);
    assert_eq!(fake.requests().len(), 4);
}

#[test]
fn compact_is_busy_during_a_turn_and_with_inputs_waiting() {
    let setup = setup(Some("go"));
    let fake = FakeProvider::start([held(LONG)]);
    let mut worker = spawn(&setup);
    worker.init(&init_for(&setup, &fake));
    worker.streaming();
    worker.request(
        "w1",
        "session.compact",
        &json!({"session": setup.sid, "grant": true}),
    );
    let (res, _) = worker.until("the busy answer", is_res("w1"));
    assert_eq!(res["error"]["code"], "conflict");
    assert_eq!(res["error"]["reason"], "busy");
    worker.until("the lapsed grant", |f| {
        is_event("internal.state")(f) && f["data"]["grants"] == 2
    });
    worker.request("w2", "session.interrupt", &json!({"session": setup.sid}));
    worker.ok("w2");

    worker.request(
        "w3",
        "session.send",
        &json!({"session": setup.sid, "text": "b"}),
    );
    worker.ok("w3");
    worker.request("w4", "session.compact", &json!({"session": setup.sid}));
    let (res, _) = worker.until("the busy answer", is_res("w4"));
    assert_eq!(res["error"]["reason"], "busy");
}

#[test]
fn a_response_without_usage_is_estimated_from_the_request_not_its_base64() {
    let setup = setup(None);
    let mut stream = chat_stream(&[Block::text(&["seen"])], "stop", TOKENS);
    stream.remove(stream.len() - 2);
    let fake = FakeProvider::start([Reply::sse(stream)]);
    let mut viewing = profile_on(&fake.base_url(), Dialect::Chat);
    viewing.provider.capabilities = Some(Capabilities {
        image_input: Some(true),
        ..Capabilities::default()
    });
    let mut worker = spawn(&setup);
    worker.init(&init_frame(&setup, Some(viewing), None, limits()));
    worker.idle(1);
    let png = format!("iVBORw0KGgoA{}", "AAAA".repeat(1_000_000));
    let frames = run_send(
        &mut worker,
        "w1",
        json!({"session": setup.sid, "content": [
            {"type": "text", "text": "look"},
            {"type": "image", "media_type": "image/png", "data": png}
        ]}),
    );
    let usage = data_of(&frames, "usage")[0];
    assert_eq!(usage["estimated"], true);
    let input = usage["input_tokens"].as_u64().expect("input tokens");
    assert!(input > 1600 && input < 20_000, "{input}");
    assert!(fake.requests()[0].body.len() > 4_000_000);
}

#[test]
fn a_compact_without_a_grant_waits_for_a_slot() {
    let setup = setup(None);
    let fake = FakeProvider::start([]);
    let mut worker = spawn(&setup);
    worker.init(&init_for(&setup, &fake));
    worker.idle(1);
    worker.request("w1", "session.compact", &json!({"session": setup.sid}));
    worker.grant_slot();
    let (res, before) = worker.until("the compact answer", is_res("w1"));
    assert_eq!(res["ok"], true);
    assert!(!has_type(&before, "turn.started"));
    let (finished, frames) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["status"], "completed");
    assert_eq!(finished["data"]["usage"], zero_usage());
    let logs = data_of(&frames, "log");
    assert_eq!(
        logs,
        [&json!({"level": "info", "message": "nothing to compact"})]
    );
    assert!(fake.requests().is_empty());
    assert!(setup.records_of("compaction").is_empty());
}

#[test]
fn nul_sanitization_shell_and_read() {
    let setup = setup(Some("inspect the files"));
    let dir = setup.tmp.path();
    fs::write(dir.join("binary"), b"bad\0data").expect("binary file");
    let line = format!("{}\n", "a".repeat(1023));
    let long = format!("{}\0after\n{}", line.repeat(12), line.repeat(5));
    fs::write(dir.join("long"), long).expect("text file");
    let fake = FakeProvider::start([
        tool_step(&[
            ("out", "shell", r#"{"command":"printf 'before\\000after'"}"#),
            ("bin", "read", r#"{"path":"binary"}"#),
            ("txt", "read", r#"{"path":"long"}"#),
        ]),
        text("done"),
    ]);
    let (finished, frames) = run_turn(&setup, &init_for(&setup, &fake));
    assert_eq!(finished["data"]["status"], "completed");
    let results = result_texts(&setup);
    assert_eq!(results.len(), 3);
    assert!(results[0].1 && results[0].2.contains("before\u{fffd}after"));
    assert!(!results[1].1 && results[1].2.contains("looks binary"));
    assert!(results[2].1 && results[2].2.contains("13\t\u{fffd}after"));
    let body = fake.requests()[1].json();
    for (id, _, text) in &results {
        assert!(!text.contains('\0'));
        assert!(sent_result(&body, id).contains(text));
    }
    let chunks: String = data_of(&frames, "tool.output")
        .iter()
        .filter_map(|data| data["chunk"].as_str())
        .collect();
    assert_eq!(chunks, "before\u{fffd}after");
}

fn rejection(status: u16, message: &str) -> Reply {
    Reply::json(status, &anthropic_error("invalid_request_error", message))
}

fn check_reasoning_retry(dialect: Dialect, binding: bool) {
    let setup = setup(Some("continue"));
    let (native, reply) = match dialect {
        Dialect::Anthropic => (
            json!([
                {"type":"thinking","thinking":"plan","signature":"sig"},
                {"type":"redacted_thinking","data":"hidden"},
                {"type":"text","text":"answer"}
            ]),
            text("done"),
        ),
        Dialect::Responses => (
            json!([
                {"type":"reasoning","encrypted_content":"opaque"},
                {"type":"message","role":"assistant","content":"answer"}
            ]),
            Reply::sse(responses_stream(&[Block::text(&["done"])], TOKENS)),
        ),
        Dialect::Chat => (
            json!({"role":"assistant","content":"answer",
            "reasoning_content":"plan","reasoning":"plan","reasoning_details":[{"text":"plan"}]}),
            Reply::sse(chat_stream(&[Block::text(&["done"])], "stop", TOKENS)),
        ),
    };
    let fake = FakeProvider::start([
        rejection(400, "invalid history"),
        rejection(500, "busy"),
        reply,
    ]);
    let mut provider = profile_on(&fake.base_url(), dialect);
    provider.provider.capabilities = Some(Capabilities {
        binding: Some(binding),
        reasoning_echo: Some(ctx_agent::protocol::ReasoningEcho::ReasoningContent),
        reasoning_required: Some(true),
        ..Capabilities::default()
    });
    let Item::Assistant(mut prior) = assistant_item(1, 1, vec![text_part("answer")], Stop::End)
    else {
        unreachable!()
    };
    prior.dialect = dialect;
    prior.base_url = fake.base_url();
    prior.native = Native {
        dialect,
        json: native.clone(),
    };
    append_item(&setup, Item::Assistant(prior));
    let mut worker = spawn_with(&setup, quick_retries(1));
    worker.init(&init_frame(&setup, Some(provider), None, limits()));
    let (finished, _) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["status"], "completed", "{finished}");
    let requests = fake.requests();
    assert_eq!(requests.len(), 3);
    assert_eq!(requests[1].body, requests[2].body);
    let first = requests[0].json();
    let reduced = requests[1].json();
    let assistant = |body: &Value| {
        messages(body)
            .into_iter()
            .find(|m| m["role"] == "assistant")
            .expect("assistant")
    };
    match dialect {
        Dialect::Anthropic => {
            assert_eq!(assistant(&first)["content"], native);
            assert_eq!(
                assistant(&reduced)["content"],
                json!([{"type":"text","text":"answer"}])
            );
        }
        Dialect::Responses => {
            assert!(sends_reasoning(&first));
            assert!(!sends_reasoning(&reduced));
            assert!(
                reduced["input"]
                    .as_array()
                    .expect("items")
                    .contains(&native[1])
            );
        }
        Dialect::Chat => {
            assert_eq!(assistant(&first)["reasoning_content"], "plan");
            assert_eq!(
                assistant(&reduced),
                json!({"role":"assistant","content":"answer","reasoning_content":""})
            );
        }
    }
    assert_eq!(setup.records_of("assistant")[0]["native"]["json"], native);
    assert_eq!(setup.records_of("stripped")[0]["stripped_through"], 3);
}

fn input_image() -> InputPart {
    InputPart::Image {
        media_type: "image/png".into(),
        file: ctx_agent::store::Attachment {
            n: 1,
            name: "image.png".into(),
            data: b"\x89PNG\r\n\x1a\n".to_vec(),
        },
    }
}

fn append_parts(setup: &Setup, parts: Vec<InputPart>) -> u64 {
    let (mut session, _) = WorkerSession::open(&setup.state, &setup.sid).expect("session");
    session
        .append_input(1, Origin::Client, parts, None)
        .expect("input")
        .id()
}

fn viewing(fake: &FakeProvider, dialect: Dialect) -> ResolvedProvider {
    let mut provider = profile_on(&fake.base_url(), dialect);
    provider.provider.capabilities = Some(Capabilities {
        image_input: Some(true),
        pdf_input: Some(true),
        ..Capabilities::default()
    });
    provider
}

const OMITTED_IMAGE: &str = "[attachment omitted after provider 400: image/png]";

fn check_native_media_retry() {
    for (dialect, reply) in [
        (Dialect::Anthropic, text("done")),
        (
            Dialect::Responses,
            Reply::sse(responses_stream(&[Block::text(&["done"])], TOKENS)),
        ),
        (
            Dialect::Chat,
            Reply::sse(chat_stream(&[Block::text(&["done"])], "stop", TOKENS)),
        ),
    ] {
        let setup = setup(Some("look"));
        append_parts(&setup, vec![input_image()]);
        let fake =
            FakeProvider::start([rejection(400, "bad image"), reply, rejection(400, "again")]);
        let init = init_frame(&setup, Some(viewing(&fake, dialect)), None, limits());
        let (finished, _) = run_turn(&setup, &init);
        assert_eq!(finished["data"]["status"], "completed");
        let requests = fake.requests();
        assert_eq!(requests.len(), 2);
        assert!(requests[0].json().to_string().contains(PNG_BASE64));
        let reduced = requests[1].json().to_string();
        assert!(reduced.contains(OMITTED_IMAGE) && !reduced.contains(PNG_BASE64));
        queue_text(&setup, "continue");
        let (failed, _) = run_turn(&setup, &init);
        assert_eq!(
            failed["data"]["error"],
            json!({"kind":"provider","message":"again","http_status":400})
        );
        assert_eq!(fake.requests().len(), 3);
        assert!(
            fake.requests()[2]
                .json()
                .to_string()
                .contains(OMITTED_IMAGE)
        );
    }
}

fn check_terminal_rejections() {
    let inline = InputPart::File {
        name: "notes.txt".into(),
        media_type: "text/plain".into(),
        file: ctx_agent::store::Attachment {
            n: 1,
            name: "notes.txt".into(),
            data: b"inline text".to_vec(),
        },
    };
    for (parts, visible, status, attempts) in [
        (vec![inline], "inline text", 400, 1),
        (vec![InputPart::Text("plain".into())], "plain", 400, 1),
        (vec![input_image()], PNG_BASE64, 404, 1),
        (vec![input_image()], PNG_BASE64, 400, 2),
    ] {
        let setup = setup(Some("inspect"));
        append_parts(&setup, parts);
        let mut replies = Vec::new();
        if attempts == 2 {
            replies.push(rejection(400, "first rejection"));
        }
        replies.push(rejection(status, "terminal rejection"));
        replies.push(text("unexpected retry"));
        let fake = FakeProvider::start(replies);
        let init = init_frame(
            &setup,
            Some(viewing(&fake, Dialect::Anthropic)),
            None,
            limits(),
        );
        let (finished, _) = run_turn(&setup, &init);
        assert_eq!(
            finished["data"]["error"],
            json!({"kind":"provider","message":"terminal rejection","http_status":status})
        );
        let requests = fake.requests();
        assert_eq!(requests.len(), attempts);
        assert!(requests[0].json().to_string().contains(visible));
        assert!(setup.records_of("stripped").is_empty());
    }
}

fn check_synthetic_error_and_rejected_summary() {
    let setup = setup(Some("inspect"));
    append_parts(&setup, vec![input_image()]);
    let fake = FakeProvider::start([
        rejection(200, "stream error"),
        rejection(400, "rejected"),
        rejection(400, "still rejected"),
        text("unexpected retry"),
    ]);
    let init = init_compaction(&setup, viewing(&fake, Dialect::Anthropic), &keep_nothing());
    let (failed, _) = run_turn(&setup, &init);
    assert_eq!(
        failed["data"]["error"],
        json!({"kind":"provider","message":"stream error"})
    );
    assert_eq!(fake.requests().len(), 1);
    finished_turn(&setup, 2, &[]);
    let frames = compact_turn(&setup, &init, None);
    let end = frames.last().expect("turn end");
    assert_eq!(
        end["data"]["error"],
        json!({"kind":"provider","message":"still rejected","http_status":400})
    );
    let requests = fake.requests();
    assert_eq!(requests.len(), 3);
    assert!(requests[1].json().to_string().contains(PNG_BASE64));
    assert!(requests[2].json().to_string().contains(OMITTED_IMAGE));
    assert!(setup.records_of("stripped").is_empty());
    assert!(setup.records_of("compaction").is_empty());
}

fn check_summary_watermark() {
    let setup = setup(Some("review"));
    append_parts(&setup, vec![InputPart::Text("early".repeat(3000))]);
    append_parts(&setup, vec![input_image()]);
    let fake = FakeProvider::start([
        rejection(400, "image rejected"),
        Reply::sse(anthropic_stream(
            &[
                Block::thinking(&["plan"], "fresh"),
                Block::text(&["answer"]),
            ],
            "end_turn",
            TOKENS,
        )),
        text("first summary"),
        rejection(400, "history rejected"),
        text("second summary"),
        text("done"),
    ]);
    let provider = viewing(&fake, Dialect::Anthropic);
    let init = init_compaction(&setup, provider.clone(), &keep_nothing());
    let (finished, _) = run_turn(&setup, &init);
    assert_eq!(finished["data"]["status"], "completed");
    assert_eq!(setup.records_of("stripped")[0]["stripped_through"], 4);
    let tail = append_parts(&setup, vec![input_image()]);
    let keep = Compaction {
        keep_recent_tokens: 2000,
        ..Compaction::default()
    };
    let first = compact_turn(&setup, &init_compaction(&setup, provider, &keep), None);
    assert_eq!(data_of(&first, "agent.compacted").len(), 1);
    assert_eq!(setup.records()[0]["stripped_through"], 4);
    assert!(
        setup.records_of("compaction")[0]["id"]
            .as_u64()
            .expect("id")
            > tail
    );
    let second = compact_turn(&setup, &init, None);
    assert_eq!(data_of(&second, "agent.compacted").len(), 1);
    let active = setup.records();
    assert_eq!(active[0]["segment"], 3);
    assert_eq!(active[0]["stripped_through"], 4);
    assert!(
        active
            .iter()
            .any(|r| r["id"] == tail && r["content"][0]["type"] == "image")
    );
    queue_text(&setup, "continue");
    let (finished, _) = run_turn(&setup, &init);
    assert_eq!(finished["data"]["status"], "completed");
    let requests = fake.requests();
    assert_eq!(requests.len(), 6);
    for request in &requests[2..5] {
        assert!(is_summary(&request.json()));
        assert!(!request.json().to_string().contains(PNG_BASE64));
    }
    let rejected = requests[3].json();
    assert!(rejected.to_string().contains(OMITTED_IMAGE));
    assert_eq!(signatures(&rejected), ["fresh"]);
    assert!(signatures(&requests[4].json()).is_empty());
    let live = requests[5].json();
    assert!(!is_summary(&live));
    assert!(live.to_string().contains("second summary"));
    assert!(live.to_string().contains(PNG_BASE64));
}

#[test]
fn unknown_400_dialect_stripping_watermark_and_summary() {
    check_reasoning_retry(Dialect::Anthropic, false);
    check_reasoning_retry(Dialect::Anthropic, true);
    check_reasoning_retry(Dialect::Responses, false);
    check_reasoning_retry(Dialect::Chat, false);
    check_native_media_retry();
    check_terminal_rejections();
    check_synthetic_error_and_rejected_summary();
    check_summary_watermark();
}

#[test]
fn a_summary_rejection_fails_compaction() {
    for status in [404, 400] {
        let setup = setup(None);
        answered_turns(&setup, 2);
        let fake = FakeProvider::start([rejection(status, "summary rejected")]);
        let init = init_compaction(&setup, profile(&fake.base_url()), &keep_nothing());
        let frames = compact_turn(&setup, &init, None);
        assert_eq!(
            frames.last().expect("turn end")["data"]["error"],
            json!({"kind":"compaction_failed","message":"summary rejected","http_status":status})
        );
        assert_eq!(fake.requests().len(), 1);
        assert!(is_summary(&fake.requests()[0].json()));
        assert!(setup.records_of("compaction").is_empty());
    }
}

#[test]
fn a_reduced_moderation_rejection_clears_the_tool_stop() {
    let setup = setup(Some("inspect"));
    let fake = FakeProvider::start([
        Reply::sse(anthropic_stream(
            &[
                Block::thinking(&["plan"], "sig"),
                Block::call("first", "shell", &[r#"{"command":"printf ran"}"#]),
            ],
            "tool_use",
            TOKENS,
        )),
        rejection(400, "bad history"),
        Reply::json(
            400,
            &json!({"error_type":"refusal","error":{"message":"flagged"}}),
        ),
    ]);
    let (finished, _) = run_turn(&setup, &init_for(&setup, &fake));
    assert_eq!(
        finished["data"]["error"],
        json!({"kind":"provider","message":"flagged","http_status":400})
    );
    assert!(finished["data"].get("stop").is_none(), "{finished}");
    let requests = fake.requests();
    assert_eq!(requests.len(), 3);
    assert_eq!(signatures(&requests[1].json()), ["sig"]);
    assert!(signatures(&requests[2].json()).is_empty());
}

fn check_broken_error_body(status: u16, reply: Reply, message: &str) {
    let setup = setup(Some("inspect"));
    append_parts(&setup, vec![input_image()]);
    let mut replies = Vec::new();
    if status == 400 {
        replies.push(rejection(400, "bad image"));
    }
    replies.extend([reply, text("unexpected retry")]);
    let fake = FakeProvider::start(replies);
    let mut worker = spawn_with(&setup, |command| {
        quick_retries(1)(command);
        command.env("CTX_AGENT_TEST_IDLE_MS", "300");
    });
    worker.init(&init_frame(
        &setup,
        Some(viewing(&fake, Dialect::Anthropic)),
        None,
        limits(),
    ));
    let (finished, _) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(
        finished["data"]["error"],
        json!({"kind":"provider","message":message,"http_status":status})
    );
    let requests = fake.requests();
    assert_eq!(requests.len(), if status == 400 { 2 } else { 1 });
    assert!(requests[0].json().to_string().contains(PNG_BASE64));
    if status == 400 {
        assert!(requests[1].json().to_string().contains(OMITTED_IMAGE));
    }
    assert!(setup.records_of("stripped").is_empty());
}

#[test]
fn a_truncated_404_keeps_the_status_and_body_prefix() {
    check_broken_error_body(404, Reply::json(404, &json!(12345)).cut_after(4), "1234");
}

#[test]
fn a_truncated_second_400_ends_the_reduced_attempt() {
    check_broken_error_body(400, Reply::json(400, &json!(12345)).cut_after(4), "1234");
}

#[test]
fn a_stalled_error_body_keeps_the_status() {
    check_broken_error_body(
        404,
        Reply::fixed(
            404,
            [Frame::raw("1234"), Frame::pause(LONG), Frame::raw("5")],
        ),
        "1234",
    );
}

#[test]
fn a_failed_watermark_sync_prevents_tool_effects_and_preserves_media() {
    let setup = setup(Some("inspect"));
    append_parts(&setup, vec![input_image()]);
    let fake = FakeProvider::start([
        rejection(400, "bad image"),
        shell_step("write", "printf ran > effect", 10),
        text("done"),
    ]);
    let init = init_frame(
        &setup,
        Some(viewing(&fake, Dialect::Anthropic)),
        None,
        limits(),
    );
    let mut worker = spawn_with(&setup, |cmd| {
        cmd.env("CTX_AGENT_TEST_SYNC_EIO", "stripped");
    });
    worker.init(&init);
    let (end, frames) = worker.until("storage failure", is_event("turn.finished"));
    assert_eq!(end["data"]["error"]["kind"], "storage");
    assert!(worker.wait_exit().success());
    assert!(!has_type(&frames, "tool.started"));
    assert!(!setup.tmp.path().join("effect").exists());
    for kind in ["assistant", "tool_result", "stripped"] {
        assert!(setup.records_of(kind).is_empty(), "{kind}");
    }
    let requests = fake.requests();
    assert_eq!(requests.len(), 2);
    assert!(requests[1].json().to_string().contains(OMITTED_IMAGE));
    let (session, loaded) = WorkerSession::open(&setup.state, &setup.sid).expect("reopen");
    assert_eq!(loaded.stripped_through, 0);
    assert_eq!(session.summary().stripped_through(), 0);
    drop(session);

    let mut worker = spawn(&setup);
    worker.init(&init);
    let (closed, _) = worker.until("interrupted turn", is_event("turn.finished"));
    assert_eq!(closed["data"]["status"], "interrupted");
    run_send(
        &mut worker,
        "w1",
        json!({"session":setup.sid, "content":[
            {"type":"text","text":"again"},
            {"type":"image","media_type":"image/png","data":PNG_BASE64}
        ]}),
    );
    let requests = fake.requests();
    assert_eq!(requests.len(), 3);
    let body = requests[2].json().to_string();
    assert_eq!(body.matches(PNG_BASE64).count(), 2);
    assert!(!body.contains(OMITTED_IMAGE));
}

fn escaped_attachment() -> InputPart {
    InputPart::File {
        name: "lines.txt".into(),
        media_type: "text/plain".into(),
        file: ctx_agent::store::Attachment {
            n: 2,
            name: "lines.txt".into(),
            data: vec![b'\n'; 44 << 10],
        },
    }
}

fn after_successful_reduction(reopen: bool, extra: usize) -> (u64, bool) {
    let setup = setup(Some("inspect"));
    append_parts(&setup, vec![input_image(), escaped_attachment()]);
    let fake = FakeProvider::start([
        rejection(400, "bad image"),
        chat_without_usage(),
        chat_without_usage(),
        chat_without_usage(),
    ]);
    let mut provider = viewing(&fake, Dialect::Chat);
    let caps = provider.provider.capabilities.as_mut().expect("caps");
    caps.window = Some(32_768);
    caps.max_tokens = Some(8192);
    let init = init_compaction(&setup, provider, &keep_nothing());
    let mut worker = spawn(&setup);
    worker.init(&init);
    let (end, frames) = worker.until("reduced turn", is_event("turn.finished"));
    assert_eq!(end["data"]["status"], "completed");
    let usage = data_of(&frames, "usage")[0];
    assert_eq!(usage["estimated"], true);
    let input = usage["input_tokens"].as_u64().expect("input");
    assert!((11_264..CEILING_32K).contains(&input), "{input}");
    if reopen {
        drop(worker);
        worker = spawn(&setup);
        worker.init(&init);
        worker.idle(1);
    }
    let frames = run_send(
        &mut worker,
        "w1",
        json!({"session":setup.sid,"text":"x".repeat(extra)}),
    );
    let requests = fake.requests();
    assert!(requests[0].json().to_string().contains(PNG_BASE64));
    for request in &requests[1..=2] {
        assert!(request.json().to_string().contains(OMITTED_IMAGE));
    }
    let compacted = data_of(&frames, "agent.compacted");
    let tokens = if let Some(event) = compacted.first() {
        assert_eq!(event["trigger"], "auto");
        &event["tokens_before"]
    } else {
        &data_of(&frames, "usage")[0]["input_tokens"]
    };
    (tokens.as_u64().expect("projection"), !compacted.is_empty())
}

#[test]
fn a_reduced_request_without_usage_projects_the_same_after_reopen() {
    for extra in [1, 40 << 10] {
        let reopened = after_successful_reduction(true, extra);
        assert_eq!(reopened.1, extra > 1);
        assert_eq!(after_successful_reduction(false, extra), reopened);
    }
}

#[test]
fn a_reduced_summary_counts_inline_bytes_before_json_escaping() {
    let setup = setup(None);
    append_parts(&setup, vec![input_image(), escaped_attachment()]);
    finished_turn(&setup, 1, &[]);
    let fake = FakeProvider::start([rejection(400, "bad image"), chat_without_usage()]);
    let init = init_compaction(&setup, viewing(&fake, Dialect::Chat), &keep_nothing());
    let frames = compact_turn(&setup, &init, None);
    assert_eq!(data_of(&frames, "agent.compacted").len(), 1);
    let requests = fake.requests();
    assert_eq!(requests.len(), 2);
    assert!(requests[1].json().to_string().contains(OMITTED_IMAGE));
    let usage = data_of(&frames, "usage")[0];
    assert_eq!(usage["estimated"], true);
    let input = usage["input_tokens"].as_u64().expect("input");
    assert!((11_264..CEILING_32K).contains(&input), "{input}");
}

fn utf8_pdf() -> InputPart {
    let mut data = b"%PDF-plain text".to_vec();
    data.resize(200 << 10, b'x');
    InputPart::File {
        name: "doc.pdf".into(),
        media_type: "application/pdf".into(),
        file: ctx_agent::store::Attachment {
            n: 2,
            name: "doc.pdf".into(),
            data,
        },
    }
}

#[test]
fn reloading_pdf_input_recalculates_the_compaction_projection() {
    let setup = setup(Some("inspect"));
    append_parts(&setup, vec![utf8_pdf()]);
    let reply = || Reply::sse(chat_stream(&[Block::text(&["done"])], "stop", TOKENS));
    let fake = FakeProvider::start([reply(), reply(), reply()]);
    let mut provider = viewing(&fake, Dialect::Chat);
    let caps = provider.provider.capabilities.as_mut().expect("caps");
    caps.window = Some(131_072);
    caps.compact_at = Some(CEILING_32K);
    let mut worker = spawn(&setup);
    worker.init(&init_compaction(&setup, provider.clone(), &keep_nothing()));
    let (end, _) = worker.until("first turn", is_event("turn.finished"));
    assert_eq!(end["data"]["status"], "completed");
    provider
        .provider
        .capabilities
        .as_mut()
        .expect("caps")
        .pdf_input = Some(false);
    let frames = run_send(
        &mut worker,
        "w1",
        json!({"session":setup.sid,"text":"again","model":"fake-model",
               "provider":"fake","resolved":provider}),
    );
    let requests = fake.requests();
    assert!(!requests[0].json().to_string().contains("%PDF-plain text"));
    assert!(requests[1].json().to_string().contains("%PDF-plain text"));
    let compacted = data_of(&frames, "agent.compacted");
    assert_eq!(compacted.len(), 1);
    assert_eq!(compacted[0]["trigger"], "auto");
    assert!(compacted[0]["tokens_before"].as_u64() >= Some(51_200));
    assert_eq!(requests.len(), 3);
}

fn chat_without_usage() -> Reply {
    let mut stream = chat_stream(&[Block::text(&["seen"])], "stop", TOKENS);
    stream.remove(stream.len() - 2);
    Reply::sse(stream)
}

#[test]
fn a_pdf_sent_as_inline_text_keeps_its_cost_after_reduction_and_reload() {
    let setup = setup(Some("inspect"));
    append_parts(&setup, vec![input_image(), utf8_pdf()]);
    let fake = FakeProvider::start([
        rejection(400, "bad image"),
        chat_without_usage(),
        chat_without_usage(),
    ]);
    let mut provider = viewing(&fake, Dialect::Chat);
    provider
        .provider
        .capabilities
        .as_mut()
        .expect("caps")
        .pdf_input = Some(false);
    let init = init_frame(&setup, Some(provider), None, limits());
    let (finished, _) = run_turn(&setup, &init);
    assert_eq!(finished["data"]["status"], "completed");
    queue_text(&setup, "again");
    let (_, frames) = run_turn(&setup, &init);
    let requests = fake.requests();
    assert_eq!(requests.len(), 3);
    for request in &requests[1..] {
        let body = request.json().to_string();
        assert!(body.contains("%PDF-plain text") && body.contains(OMITTED_IMAGE));
    }
    let usage = data_of(&frames, "usage")[0];
    assert_eq!(usage["estimated"], true);
    assert!(usage["input_tokens"].as_u64() >= Some(51_200), "{usage}");
}

fn after_failed_reduction(stop: &str, reopen: bool) -> u64 {
    let setup = setup(Some("inspect"));
    for _ in 0..8 {
        append_parts(&setup, vec![input_image()]);
    }
    finished_turn(&setup, 1, &[]);
    let answer = || Reply::sse(chat_stream(&[Block::text(&["done"])], "stop", TOKENS));
    let fake = FakeProvider::start([
        rejection(400, "bad image"),
        Reply::sse(chat_stream(&[], stop, TOKENS)),
        answer(),
        answer(),
    ]);
    let mut provider = viewing(&fake, Dialect::Chat);
    let caps = provider.provider.capabilities.as_mut().expect("caps");
    caps.window = Some(32_768);
    caps.max_tokens = Some(8192);
    let init = init_compaction(&setup, provider, &keep_nothing());
    let mut worker = spawn(&setup);
    worker.init(&init);
    let (failed, frames) = worker.until("failed reduction", is_event("turn.finished"));
    let reason = if stop == "error" {
        "provider"
    } else {
        "refusal"
    };
    assert_eq!(failed["data"]["error"]["kind"], reason);
    let usage = data_of(&frames, "usage")[0];
    for (name, count) in [
        ("input_tokens", TOKENS.input),
        ("output_tokens", TOKENS.output),
    ] {
        assert_eq!(failed["data"]["usage"][name], count);
        assert_eq!(usage[name], count);
    }
    assert!(setup.records_of("stripped").is_empty());
    if reopen {
        drop(worker);
        worker = spawn(&setup);
        worker.init(&init);
        worker.idle(1);
    }
    let frames = run_send(
        &mut worker,
        "w1",
        json!({"session":setup.sid, "text":"x".repeat(32_768)}),
    );
    let requests = fake.requests();
    assert_eq!(requests.len(), 4);
    assert!(requests[1].json().to_string().contains(OMITTED_IMAGE));
    assert!(requests[2].json().to_string().contains(PNG_BASE64));
    let compacted = data_of(&frames, "agent.compacted");
    assert_eq!(compacted[0]["trigger"], "auto");
    compacted[0]["tokens_before"].as_u64().expect("projection")
}

#[test]
fn failed_reduced_steps_restore_the_full_projection() {
    for stop in ["content_filter", "error"] {
        let reopened = after_failed_reduction(stop, true);
        assert!(reopened > CEILING_32K);
        assert_eq!(after_failed_reduction(stop, false), reopened);
    }
}

#[test]
fn inflated_watermarks_cannot_strip_new_media_across_rotation() {
    for rotated in [false, true] {
        let setup = setup(None);
        answered_turns(&setup, 2);
        let fake = FakeProvider::start([]);
        let init = init_compaction(&setup, viewing(&fake, Dialect::Anthropic), &keep_nothing());
        let path = setup.dir().join("transcript.jsonl");
        if rotated {
            fake.push(text("first summary"));
            compact_turn(&setup, &init, None);
            let segment = fs::read_to_string(&path).expect("segment");
            let inflated =
                segment.replacen(r#""stripped_through":0"#, r#""stripped_through":99"#, 1);
            assert_ne!(inflated, segment);
            fs::write(&path, inflated).expect("damaged header");
        } else {
            let mut file = fs::OpenOptions::new()
                .append(true)
                .open(&path)
                .expect("segment");
            writeln!(
                file,
                "{}",
                json!({"k":"stripped", "at":"2026-01-01T00:00:00Z", "stripped_through":99})
            )
            .expect("damaged watermark");
        }
        append_parts(&setup, vec![input_image()]);
        fake.push(text("next summary"));
        let frames = compact_turn(&setup, &init, None);
        assert_eq!(data_of(&frames, "agent.compacted").len(), 1);
        assert_eq!(setup.records()[0]["stripped_through"], 0);
        queue_text(&setup, "inspect");
        fake.push(text("seen"));
        let (finished, _) = run_turn(&setup, &init);
        assert_eq!(finished["data"]["status"], "completed");
        let live = fake
            .requests()
            .pop()
            .expect("live request")
            .json()
            .to_string();
        assert!(live.contains(PNG_BASE64) && !live.contains(OMITTED_IMAGE));
    }
}

fn instruction_setup() -> (Setup, FakeProvider) {
    let tmp = tempfile::tempdir().expect("temp dir");
    let config = tmp.path().join("config");
    fs::create_dir(&config).expect("config");
    fs::write(config.join("AGENTS.md"), "global A").expect("global");
    fs::write(tmp.path().join("AGENTS.md"), "workspace A").expect("workspace");
    let initial = ctx_agent::store::context_item(tmp.path(), &config, "2026-01-01", None);
    let setup = setup_in(
        tmp,
        NewProvider::Profile("fake".into()),
        "fake-model",
        None,
        None,
        Vec::new(),
        Some(initial),
    );
    let fake = FakeProvider::start([]);
    fake.set_default(Some(text("done")));
    (setup, fake)
}

fn instruction_turn(setup: &Setup, fake: &FakeProvider, input: &str) -> String {
    queue_text(setup, input);
    let (end, _) = run_turn(setup, &init_for(setup, fake));
    assert_eq!(end["data"]["status"], "completed");
    let turn = setup.last_state()["turn"].clone();
    let notes: Vec<_> = setup
        .records_of("user")
        .into_iter()
        .filter(|r| r["turn"] == turn && r["origin"] == "note")
        .collect();
    assert!(notes.len() <= 1);
    let Some(note) = notes.first() else {
        return String::new();
    };
    let delta = item_text(note);
    assert!(delta.len() <= 32 << 10);
    assert!(note["told"].to_string().len() <= 16 << 10);
    let request = fake.requests().pop().expect("provider request").json();
    assert!(
        messages(&request)
            .iter()
            .any(|m| message_text(m).contains(&delta))
    );
    delta
}

fn rotate_instructions(setup: &Setup, fake: &FakeProvider, keep: u64) -> Vec<Value> {
    let compaction = Compaction {
        keep_recent_tokens: keep,
        ..Compaction::default()
    };
    let init = init_compaction(setup, profile(&fake.base_url()), &compaction);
    let before = setup.records();
    let frames = compact_turn(setup, &init, None);
    assert_eq!(data_of(&frames, "agent.compacted").len(), 1);
    let after = setup.records();
    assert_eq!(before[1], after[1]);
    assert_eq!(before[0]["initial_told"], after[0]["initial_told"]);
    assert!(after[2]["represented"].is_object());
    assert!(after[2]["represented"].to_string().len() <= 16 << 10);
    after
        .into_iter()
        .filter(|r| r["origin"] == "note")
        .collect()
}

fn check_instruction_tail(deleted: bool) {
    let (setup, fake) = instruction_setup();
    let workspace = setup.tmp.path().join("AGENTS.md");
    assert!(instruction_turn(&setup, &fake, &"old ".repeat(1500)).is_empty());
    fs::write(&workspace, "workspace B").expect("edit");
    let b = instruction_turn(&setup, &fake, "edit");
    assert!(b.contains("workspace B"));
    let gate = setup.tmp.path().join("summary");
    let mut frames = anthropic_stream(&[Block::text(&["summary"])], "end_turn", TOKENS);
    frames.insert(0, Frame::gate(&gate));
    fake.push(Reply::sse(frames));
    let notes = thread::scope(|scope| {
        let rotation = scope.spawn(|| rotate_instructions(&setup, &fake, 500));
        let requests = fake.wait_requests(3, WAIT);
        if deleted {
            fs::remove_file(&workspace).expect("delete");
        } else {
            fs::write(&workspace, "workspace A").expect("restore");
        }
        fs::write(&gate, "").expect("finish summary");
        assert_eq!(requests.len(), 3);
        assert!(is_summary(&requests[2].json()));
        rotation.join().expect("compaction")
    });
    assert_eq!(notes.len(), 2);
    assert_eq!(item_text(&notes[0]), b);
    let correction = item_text(&notes[1]);
    assert!(correction.contains(if deleted {
        "<removed_instructions"
    } else {
        "workspace A"
    }));
    assert!(correction.contains(workspace.to_str().expect("path")));
    assert!(notes[1]["id"].as_u64() > setup.records()[2]["id"].as_u64());
    assert!(instruction_turn(&setup, &fake, "check").is_empty());
}

fn check_instruction_recovery() {
    let (setup, fake) = instruction_setup();
    let workspace = setup.tmp.path().join("AGENTS.md");
    let global = setup.tmp.path().join("config/AGENTS.md");
    let dir = setup.tmp.path().join("skill");
    fs::create_dir(&dir).expect("skill directory");
    let skill = dir.join("SKILL.md");
    fake.push(tool_step(&[
        (
            "create",
            "write",
            r#"{"path":"skill/SKILL.md","content":"one\ntwo\n"}"#,
        ),
        ("partial", "read", r#"{"path":"skill/SKILL.md","limit":1}"#),
    ]));
    assert!(instruction_turn(&setup, &fake, "partial").is_empty());
    let results = setup.records_of("tool_result");
    assert_eq!(results[1]["ok"], true);
    assert!(item_text(&results[1]).contains("[PARTIAL:"));
    assert!(results[1].get("told").is_none());
    fs::write(&skill, "three\nfour\n").expect("edit");
    fake.push(tool_step(&[(
        "full",
        "read",
        r#"{"path":"skill/SKILL.md"}"#,
    )]));
    assert!(instruction_turn(&setup, &fake, "full").is_empty());
    assert!(setup.records_of("tool_result")[2]["told"].is_object());
    fs::write(&skill, "changed skill").expect("change");
    fs::write(&global, "global B").expect("edit");
    fs::write(&workspace, "workspace B").expect("edit");
    let edits = instruction_turn(&setup, &fake, "edits");
    assert!(edits.contains("origin=\"global\">\nglobal B"));
    assert!(edits.contains("origin=\"workspace\">\nworkspace B"));
    assert!(edits.contains("origin=\"workspace\">\nchanged skill"));
    fs::write(&global, "é".repeat(20 << 10)).expect("oversized");
    let big = instruction_turn(&setup, &fake, "oversized");
    assert!(big.contains(&format!(
        "\n[truncated: {} exceeds 32 KiB instruction budget]",
        global.display()
    )));
    assert!(!big.contains('\u{fffd}'));
    assert!(instruction_turn(&setup, &fake, "unchanged").is_empty());
    let notes = rotate_instructions(&setup, &fake, 0);
    assert_eq!(notes.len(), 1);
    assert_eq!(item_text(&notes[0]), big);
    let deferred = instruction_turn(&setup, &fake, "deferred");
    assert!(deferred.contains("workspace B"));
    assert!(deferred.contains("changed skill"));
    fs::write(&global, "global A").expect("return to original");
    assert!(instruction_turn(&setup, &fake, "restored global").contains("global A"));
    fs::set_permissions(&skill, fs::Permissions::from_mode(0o000)).expect("deny read");
    let denied = match fs::read(&skill) {
        Ok(_) if nix::unistd::geteuid().is_root() => false,
        Err(e) => {
            assert_eq!(e.kind(), std::io::ErrorKind::PermissionDenied);
            true
        }
        Ok(_) => unreachable!("mode 000 still allows reads"),
    };
    let notes = rotate_instructions(&setup, &fake, 0);
    assert_eq!(notes.len(), 1);
    assert!(item_text(&notes[0]).contains("workspace B"));
    assert_eq!(item_text(&notes[0]).contains("SKILL.md"), !denied);
    assert!(instruction_turn(&setup, &fake, "unchanged permissions").is_empty());
    fs::set_permissions(&skill, fs::Permissions::from_mode(0o600)).expect("restore access");
    let restored = instruction_turn(&setup, &fake, "readable");
    assert_eq!(restored.contains("changed skill"), denied);
    assert!(!restored.contains("workspace B"));
    fs::remove_file(&skill).expect("remove");
    if denied {
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o100)).expect("search only");
        assert_eq!(
            fs::read_dir(&dir).expect_err("permission denied").kind(),
            std::io::ErrorKind::PermissionDenied
        );
        assert!(instruction_turn(&setup, &fake, "unknown").is_empty());
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).expect("restore");
    }
    let removed = instruction_turn(&setup, &fake, "delete");
    assert!(removed.contains("<removed_instructions") && removed.contains("SKILL.md"));
    assert!(instruction_turn(&setup, &fake, "removed").is_empty());
}

fn check_long_skill_paths() {
    let (setup, fake) = instruction_setup();
    let mut reads = Vec::new();
    let mut paths = Vec::new();
    for n in 0..20 {
        let mut dir = setup.tmp.path().join(format!("skill-{n:02}"));
        for _ in 0..5 {
            dir.push("d".repeat(200));
        }
        fs::create_dir_all(&dir).expect("skill directory");
        let path = dir.join("SKILL.md");
        fs::write(&path, format!("skill {n}")).expect("skill");
        reads.push((format!("read-{n}"), json!({"path":path}).to_string()));
        paths.push(path);
    }
    let calls: Vec<_> = reads
        .iter()
        .map(|(id, args)| (id.as_str(), "read", args.as_str()))
        .collect();
    fake.push(tool_step(&calls));
    assert!(instruction_turn(&setup, &fake, "read").is_empty());
    let results = setup.records_of("tool_result");
    assert_eq!(results.len(), 20);
    assert!(
        results
            .iter()
            .all(|r| r["ok"] == true && r["told"].is_object())
    );
    fs::write(&paths[0], "evicted version").expect("oldest");
    fs::write(&paths[19], "recent version").expect("newest");
    let delta = instruction_turn(&setup, &fake, "recent");
    assert!(!delta.contains("evicted version"));
    assert!(delta.contains("recent version"));
    rotate_instructions(&setup, &fake, 0);
    let compaction = &setup.records_of("compaction")[0];
    let tracked = compaction["represented"].as_object().expect("tracked");
    assert!(tracked.len() < paths.len());
    assert!(!tracked.contains_key(paths[0].to_str().expect("path")));
    assert!(tracked.contains_key(paths[19].to_str().expect("path")));
}

#[test]
fn live_instruction_updates_budget_and_degraded_io() {
    check_instruction_tail(false);
    check_instruction_tail(true);
    check_instruction_recovery();
    check_long_skill_paths();
}

#[test]
fn compaction_budgets_the_restored_instructions_and_listener_before_client_text() {
    use ctx_agent::provider::{Estimate, item_estimate};

    let (setup, fake) = instruction_setup();
    let task = "task ".repeat(6000);
    let policy = "current policy ".repeat(800);
    fs::write(setup.tmp.path().join("AGENTS.md"), &policy).expect("edit");
    let mut init = init_for(&setup, &fake);
    init["data"]["listener"] = "127.0.0.1:9001".into();
    queue_text(&setup, &task);
    assert_eq!(run_turn(&setup, &init).0["data"]["status"], "completed");
    append_parts(&setup, vec![InputPart::Text("tail".into())]);
    fake.push(text(&"s".repeat(60_000)));
    let mut compact = init_compaction(
        &setup,
        windowed(&fake.base_url(), 32_768, 8192, true),
        &keep_nothing(),
    );
    compact["data"]["listener"] = init["data"]["listener"].clone();
    let frames = compact_turn(&setup, &compact, None);
    let record = &setup.records_of("compaction")[0];
    let kept = record["retained_client_messages"][0]["text"]
        .as_str()
        .expect("kept");
    assert!(task.starts_with(kept) && !kept.is_empty());
    assert!(kept.len() < usize::try_from(CEILING_32K / 2).expect("small ceiling"));
    let users = setup.records_of("user");
    assert_eq!(users.len(), 4);
    assert_eq!(users[2]["listener"]["active"], init["data"]["listener"]);
    assert!(item_text(&users[3]).contains(&policy));
    let mut total = Estimate::default();
    let stored = serde_json::from_value(record.clone()).expect("compaction");
    total.add(item_estimate(
        &setup.dir(),
        &Item::Compaction(stored),
        false,
    ));
    for user in &users {
        total.json(user);
    }
    queue_text(&setup, "continue");
    assert_eq!(run_turn(&setup, &init).0["data"]["status"], "completed");
    let request = fake.requests().pop().expect("next request").json();
    total.json(&request["system"][0]["text"]);
    total.json(&request["tools"]);
    assert_eq!(record["tokens_after"], total.tokens());
    assert_eq!(
        data_of(&frames, "agent.compacted")[0]["tokens_after"],
        total.tokens()
    );
    assert!((CEILING_32K - 2..=CEILING_32K).contains(&total.tokens()));
    let sent = messages(&request);
    assert!(message_text(&sent[1]).contains(kept));
    assert_eq!(message_text(&sent[3]), item_text(&users[2]));
    assert_eq!(message_text(&sent[4]), item_text(&users[3]));
    assert_eq!(sent.len(), 6);
}

#[test]
fn an_evicted_skill_can_be_read_again_in_windows() {
    let (setup, fake) = instruction_setup();
    let mut reads = Vec::new();
    for n in 0..33 {
        let dir = setup.tmp.path().join(n.to_string());
        fs::create_dir(&dir).expect("dir");
        let path = dir.join("SKILL.md");
        fs::write(&path, "one\ntwo\n").expect("skill");
        reads.push((format!("read-{n}"), json!({"path":path}).to_string()));
    }
    let calls: Vec<_> = reads
        .iter()
        .map(|(id, args)| (id.as_str(), "read", args.as_str()))
        .collect();
    fake.push(tool_step(&calls));
    fake.push(tool_step(&[
        ("first", "read", r#"{"path":"0/SKILL.md","limit":1}"#),
        ("second", "read", r#"{"path":"0/SKILL.md","offset":2}"#),
    ]));
    assert!(instruction_turn(&setup, &fake, "read").is_empty());
    let results = setup.records_of("tool_result");
    assert_eq!(results.len(), 35);
    assert!(results[33].get("told").is_none());
    let path = setup.tmp.path().join("0/SKILL.md");
    assert_eq!(
        results[34]["told"][path.to_str().expect("path")]["windows"],
        json!([results[33]["id"], results[34]["id"]])
    );
    fs::write(&path, "read again").expect("edit");
    fs::write(setup.tmp.path().join("1/SKILL.md"), "evicted").expect("edit");
    let delta = instruction_turn(&setup, &fake, "check");
    assert!(delta.contains("read again"));
    assert!(!delta.contains("evicted"));
}

#[test]
fn a_stalled_instruction_read_uses_bounded_readers_and_recovers() {
    let (setup, fake) = instruction_setup();
    fs::write(setup.tmp.path().join("config/AGENTS.md"), "pending edit").expect("edit");
    queue_text(&setup, "start");
    let (mut worker, listener) = gated_worker(&setup, &fake, "CTX_AGENT_TEST_INSTRUCTION_READ");
    let mut gate = wait_for_gate(&listener);
    worker.until_within(
        Duration::from_secs(2),
        "turn end",
        is_event("turn.finished"),
    );
    let send = |worker: &mut Worker, id: &str| {
        run_send(worker, id, json!({"session":setup.sid, "text":id}));
    };
    for id in ["again", "retry"] {
        send(&mut worker, id);
        assert_eq!(worker.named_threads("instructions"), 2);
    }
    assert!(
        !setup
            .records_of("user")
            .iter()
            .any(|r| r["origin"] == "note")
    );
    gate.write_all(b"1").expect("release reader");
    assert_eq!(gate.read(&mut [0]).expect("gate closed"), 0);
    drop(listener);
    send(&mut worker, "restored");
    let request = fake.requests().pop().expect("request").json();
    assert!(
        messages(&request)
            .iter()
            .any(|m| message_text(m).contains("pending edit"))
    );
    send(&mut worker, "unchanged");
    assert_eq!(
        setup
            .records_of("user")
            .iter()
            .filter(|r| r["origin"] == "note")
            .count(),
        1
    );
}

#[test]
fn manual_compaction_reports_a_deleted_late_instruction_after_rotation() {
    let setup = setup(None);
    let fake = FakeProvider::start([]);
    fake.set_default(Some(text("done")));
    let file = setup.tmp.path().join("AGENTS.md");
    fs::write(&file, "late policy").expect("policy");
    assert!(instruction_turn(&setup, &fake, "start").contains("late policy"));
    fs::remove_file(&file).expect("delete");
    let frames = compact_turn(
        &setup,
        &init_compaction(&setup, profile(&fake.base_url()), &keep_nothing()),
        None,
    );
    let added = data_of(&frames, "item.added");
    assert_eq!(added.len(), 2);
    assert!(added[0]["item"]["summary"].is_string());
    let notes = setup.records_of("user");
    let last = notes.last().expect("removal");
    assert!(item_text(last).contains("<removed_instructions"));
    assert!(last["id"].as_u64() > setup.records_of("compaction")[0]["id"].as_u64());
    assert!(instruction_turn(&setup, &fake, "check").is_empty());
}

fn check_skill_replay(count: usize, depth: usize, offline: bool) {
    let (setup, fake) = instruction_setup();
    let mut files = Vec::new();
    for n in 1..=count + 1 {
        let mut dir = setup.tmp.path().join(format!("skill-{n:02}"));
        if offline && n >= count {
            // Backslashes count twice in the encoded tracking map.
            for _ in 0..19 {
                dir.push("\\".repeat(200));
            }
        } else {
            for _ in 0..depth {
                dir.push("d".repeat(200));
            }
        }
        fs::create_dir_all(&dir).expect("directory");
        let path = dir.join("SKILL.md");
        fs::write(&path, format!("policy {n:02}")).expect("skill");
        let link = setup.tmp.path().join(format!("link-{n}"));
        std::os::unix::fs::symlink(dir, &link).expect("short path");
        files.push((
            format!("read-{n}"),
            json!({"path":link.join("SKILL.md")}).to_string(),
            path,
        ));
    }
    let calls: Vec<_> = files
        .iter()
        .map(|(id, args, _)| (id.as_str(), "read", args.as_str()))
        .collect();
    fake.push(tool_step(&calls[..count - 1]));
    assert!(instruction_turn(&setup, &fake, "first reads").is_empty());
    instruction_turn(&setup, &fake, &"earlier ".repeat(8_000));
    fake.push(tool_step(&calls[count - 1..count]));
    assert!(instruction_turn(&setup, &fake, "last read").is_empty());
    fs::remove_file(&files[count - 1].2).expect("remove");
    fake.push(tool_step(&calls[count..]));
    assert!(instruction_turn(&setup, &fake, "replacement").contains("<removed_instructions"));

    let first = &files[0].2;
    let dir = first.parent().expect("skill directory");
    let hidden = setup.tmp.path().join("offline");
    if offline {
        fs::rename(dir, &hidden).expect("disconnect");
    }
    let notes = rotate_instructions(&setup, &fake, 12_000);
    let results = setup.records_of("tool_result");
    assert_eq!(results.len(), 2);
    assert_eq!(results[0]["call_id"], files[count - 1].0);
    assert_eq!(results[1]["call_id"], files[count].0);
    assert!(item_text(&notes[0]).contains("<removed_instructions"));
    let tracked = &setup.records_of("compaction")[0]["represented"];
    assert!(tracked[first.to_str().expect("path")].is_object());
    assert!(tracked[files[count - 1].2.to_str().expect("path")].is_null());
    assert_eq!(
        notes
            .iter()
            .skip(1)
            .any(|note| item_text(note).contains("policy 01")),
        !offline
    );
    assert!(instruction_turn(&setup, &fake, "reopen").is_empty());
    if offline {
        fs::rename(hidden, dir).expect("restore");
    }
    fs::write(first, "edited first skill").expect("edit");
    assert!(instruction_turn(&setup, &fake, "check").contains("edited first skill"));
}

#[test]
fn a_removed_tail_read_cannot_evict_a_skill_at_the_count_limit() {
    check_skill_replay(32, 0, false);
}

#[test]
fn a_removed_tail_read_cannot_evict_a_skill_at_the_byte_limit() {
    check_skill_replay(4, 17, false);
    check_skill_replay(32, 0, true);
}

#[test]
fn a_complete_skill_read_survives_workspace_alias_removal_and_reopen() {
    let (setup, fake) = instruction_setup();
    let alias = setup.tmp.path().join("AGENTS.md");
    let skill = setup.tmp.path().join("SKILL.md");
    fs::write(&skill, "shared policy").expect("skill");
    fs::remove_file(&alias).expect("remove");
    std::os::unix::fs::symlink(&skill, &alias).expect("alias");
    fake.push(tool_step(&[("read", "read", r#"{"path":"SKILL.md"}"#)]));
    assert!(instruction_turn(&setup, &fake, "read").contains("shared policy"));
    fs::remove_file(&alias).expect("unlink");
    let delta = instruction_turn(&setup, &fake, "unlink");
    assert!(!delta.contains("<removed_instructions"));
    fs::write(&skill, "edited policy").expect("edit");
    let delta = instruction_turn(&setup, &fake, "reopen");
    assert!(delta.contains("origin=\"workspace\">\nedited policy"));
    assert!(instruction_turn(&setup, &fake, "unchanged").is_empty());
}

#[test]
fn a_stalled_skill_does_not_block_healthy_instruction_updates() {
    let setup = setup(None);
    let fake = FakeProvider::start([tool_step(&[("read", "read", r#"{"path":"SKILL.md"}"#)])]);
    fake.set_default(Some(text("done")));
    let skill = setup.tmp.path().join("SKILL.md");
    fs::write(&skill, "first").expect("skill");
    assert!(instruction_turn(&setup, &fake, "read").is_empty());
    fs::write(&skill, "skill edit").expect("edit");
    queue_text(&setup, "start");
    let (mut worker, listener) = gated_worker(&setup, &fake, "CTX_AGENT_TEST_INSTRUCTION_READ");
    let mut gate = wait_for_gate(&listener);
    worker.until_within(
        Duration::from_secs(2),
        "turn end",
        is_event("turn.finished"),
    );
    let config = setup.tmp.path().join("config");
    fs::create_dir(&config).expect("config");
    for id in ["second", "third"] {
        let global = format!("global {id}");
        let local = format!("workspace {id}");
        fs::write(config.join("AGENTS.md"), &global).expect("global");
        fs::write(setup.tmp.path().join("AGENTS.md"), &local).expect("workspace");
        run_send(&mut worker, id, json!({"session":setup.sid, "text":id}));
        let body = fake.requests().pop().expect("request").json();
        assert!(
            messages(&body)
                .iter()
                .any(|m| message_text(m).contains(&global))
        );
        assert!(
            messages(&body)
                .iter()
                .any(|m| message_text(m).contains(&local))
        );
        assert!(!body.to_string().contains("skill edit"));
        assert!(worker.named_threads("instructions") <= 2);
    }
    gate.write_all(b"1").expect("release");
    assert_eq!(gate.read(&mut [0]).expect("gate closed"), 0);
    run_send(
        &mut worker,
        "retry",
        json!({"session":setup.sid, "text":"retry"}),
    );
    assert!(
        fake.requests()
            .pop()
            .expect("request")
            .json()
            .to_string()
            .contains("skill edit")
    );
}

#[test]
fn clearing_old_output_preserves_every_active_skill_window() {
    let setup = setup(Some("go"));
    finished_turn(&setup, 1, &[30_000, 2_000]);
    fs::write(
        setup.tmp.path().join("SKILL.md"),
        "first line\nsecond line\n",
    )
    .expect("skill");
    let fake = FakeProvider::start([
        tool_step(&[
            ("first", "read", r#"{"path":"SKILL.md","limit":1}"#),
            ("second", "read", r#"{"path":"SKILL.md","offset":2}"#),
        ]),
        shell_step("new", "echo fresh", 21_000),
        answer("ok", 100),
    ]);
    let compaction = Compaction {
        keep_tool_results: 0,
        ..Compaction::default()
    };
    let provider = windowed(&fake.base_url(), 32_768, 8192, false);
    let (end, _) = run_turn(&setup, &init_compaction(&setup, provider, &compaction));
    assert_eq!(end["data"]["status"], "completed");
    assert_eq!(setup.records_of("clear")[0]["items"], json!([4, 6]));
    let request = fake.requests().pop().expect("request").json();
    assert_eq!(sent_result(&request, "t1c1"), CLEARED);
    assert!(sent_result(&request, "first").contains("first line"));
    assert!(sent_result(&request, "second").contains("second line"));
}

#[test]
fn an_instruction_reader_retries_after_a_thread_limit_is_lifted() {
    if nix::unistd::geteuid().is_root() {
        return;
    }
    let (setup, fake) = instruction_setup();
    let mut worker = spawn(&setup);
    worker.init(&init_for(&setup, &fake));
    worker.idle(1);
    fs::write(setup.tmp.path().join("AGENTS.md"), "waiting policy").expect("edit");
    let pid = worker.child.id().to_string();
    let limit = |arg: &str| {
        let output = Command::new("prlimit")
            .args(["--pid", &pid, arg, "--output", "SOFT", "--noheadings"])
            .output()
            .expect("prlimit");
        assert!(output.status.success());
        String::from_utf8(output.stdout).expect("limit")
    };
    let original = limit("--nproc");
    limit("--nproc=1:");
    worker.request(
        "limited",
        "session.send",
        &json!({"session":setup.sid, "text":"first", "grant":true}),
    );
    let (end, _) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(end["data"]["status"], "failed");
    assert_eq!(worker.named_threads("instructions"), 0);
    limit(&format!("--nproc={}:", original.trim()));
    run_send(
        &mut worker,
        "retry",
        json!({"session":setup.sid, "text":"second"}),
    );
    let request = fake.requests().pop().expect("request").json();
    assert!(
        messages(&request)
            .iter()
            .any(|m| message_text(m).contains("waiting policy"))
    );
}

#[test]
fn learned_binding_during_summary_closes_the_open_exchange() {
    let setup = setup(Some("work"));
    let fake = FakeProvider::start([
        Reply::sse(anthropic_stream(
            &[Block::thinking(&["plan"], "sig"), complete_call()],
            "tool_use",
            usage_of(21_000, 10),
        )),
        bound(),
        text("summary"),
        text("done"),
    ]);
    let provider = windowed(&fake.base_url(), 32_768, 8192, false);
    let (end, _) = run_turn(&setup, &init_compaction(&setup, provider, &keep_nothing()));
    assert_eq!(end["data"]["status"], "completed");
    let requests = fake.requests();
    assert_eq!(requests.len(), 4);
    let first = messages(&requests[1].json());
    assert!(
        message_text(first.last().expect("prompt")).contains("except the most recent messages")
    );
    let retry = messages(&requests[2].json());
    assert!(
        !message_text(retry.last().expect("prompt")).contains("except the most recent messages")
    );
    assert!(results_follow_their_calls(&requests[2].json()));
    assert!(
        retry
            .iter()
            .any(|m| m["content"][0]["tool_use_id"] == "whole")
    );
    let live = messages(&requests[3].json());
    assert_eq!(live.len(), 2);
    assert!(message_text(&live[1]).contains("summary"));
    assert!(setup.records_of("tool_result").is_empty());
}

#[test]
fn reduced_overflow_budgets_the_refused_request_and_resend() {
    use ctx_agent::provider::Estimate;
    let setup = setup(Some("look"));
    let task = "task ".repeat(6000);
    append_parts(&setup, vec![InputPart::Text(task.clone())]);
    append_item(
        &setup,
        assistant_item(1, 1, vec![text_part("done")], Stop::End),
    );
    append_parts(&setup, vec![input_image()]);
    let fake = FakeProvider::start([
        rejection(400, "bad image"),
        rejection(413, "Too many tokens"),
        text(&"s".repeat(70_000)),
        text("done"),
    ]);
    let mut provider = windowed(&fake.base_url(), 32_768, 8192, false);
    provider
        .provider
        .capabilities
        .as_mut()
        .expect("caps")
        .image_input = Some(true);
    let (end, frames) = run_turn(&setup, &init_compaction(&setup, provider, &keep_nothing()));
    assert_eq!(end["data"]["status"], "completed");
    let requests = fake.requests();
    assert_eq!(requests.len(), 4);
    assert!(requests[0].json().to_string().contains(PNG_BASE64));
    assert!(requests[1].json().to_string().contains(OMITTED_IMAGE));
    assert!(is_summary(&requests[2].json()));
    let resend = requests[3].json();
    assert!(resend.to_string().contains(OMITTED_IMAGE));
    let mut tail = Estimate::default();
    tail.json(&resend["system"][0]["text"]);
    tail.json(&resend["tools"]);
    for user in setup.records_of("user") {
        tail.json(&user);
    }
    tail.json(&OMITTED_IMAGE);
    let mut before = tail;
    let original = fs::read_to_string(setup.dir().join("transcript.1.jsonl")).expect("archive");
    for line in original.lines() {
        let record: Value = serde_json::from_str(line).expect("record");
        if record["id"] == 2 {
            before.json(&record);
        } else if record["id"] == 3 {
            before.json(&record["native"]["json"]);
        }
    }
    let mut after = tail;
    after.bytes(message_text(&messages(&resend)[1]).len() as u64);
    let record = &setup.records_of("compaction")[0];
    let event = data_of(&frames, "agent.compacted")[0];
    for report in [record, event] {
        assert_eq!(report["tokens_before"], before.tokens());
        assert_eq!(report["tokens_after"], after.tokens());
    }
    let kept = record["retained_client_messages"][0]["text"]
        .as_str()
        .expect("retained");
    assert!(task.starts_with(kept) && !kept.is_empty());
    assert!((CEILING_32K - 2..=CEILING_32K).contains(&after.tokens()));
}

#[test]
fn rotation_applies_workspace_removals_before_admitting_skills() {
    let tmp = tempfile::tempdir().expect("directory");
    let config = tmp.path().join("config");
    fs::create_dir(&config).expect("config");
    let link = |name: &str, root: &Path| {
        let mut dir = tmp.path().join(name);
        for _ in 0..19 {
            dir.push("\\".repeat(200));
        }
        fs::create_dir_all(&dir).expect("long directory");
        let workspace = dir.join("AGENTS.md");
        fs::write(&workspace, name).expect("instructions");
        std::os::unix::fs::symlink(&workspace, root.join("AGENTS.md")).expect("link");
        workspace
    };
    link("global", &config);
    let workspace = link("local", tmp.path());
    let initial = ctx_agent::store::context_item(tmp.path(), &config, "2026-01-01", None);
    assert!(serde_json::to_vec(&initial.1).expect("metadata").len() > 15 << 10);
    let setup = setup_in(
        tmp,
        NewProvider::Profile("fake".into()),
        "fake-model",
        None,
        None,
        Vec::new(),
        Some(initial),
    );
    let fake = FakeProvider::start([]);
    fake.set_default(Some(text("done")));
    instruction_turn(&setup, &fake, &"earlier ".repeat(8000));
    fs::remove_file(workspace).expect("remove workspace instructions");
    let mut dir = setup.tmp.path().to_owned();
    for _ in 0..6 {
        dir.push("d".repeat(200));
    }
    fs::create_dir_all(&dir).expect("directory");
    let skill = dir.join("SKILL.md");
    fs::write(&skill, "first policy").expect("skill");
    let args = json!({"path":skill}).to_string();
    fake.push(tool_step(&[("policy", "read", &args)]));
    assert!(instruction_turn(&setup, &fake, "read").contains("<removed_instructions"));
    let notes = rotate_instructions(&setup, &fake, 12_000);
    assert!(item_text(&notes[0]).contains("<removed_instructions"));
    assert_eq!(setup.records_of("tool_result")[0]["call_id"], "policy");
    assert!(instruction_turn(&setup, &fake, "reopen").is_empty());
    fs::write(skill, "changed policy").expect("edit");
    assert!(instruction_turn(&setup, &fake, "check").contains("changed policy"));
}

#[test]
fn repaired_tail_paginates_in_id_order_after_archive_eviction() {
    let setup = setup(Some("go"));
    let fake = FakeProvider::start([
        Reply::sse(anthropic_stream(&[complete_call()], "tool_use", TOKENS)),
        empty_reply(),
        held(LONG),
        too_long(),
        text("summary"),
        held(LONG),
        text("done"),
    ]);
    let mut worker = spawn(&setup);
    worker.init(&init_for(&setup, &fake));
    assert_eq!(fake.wait_requests(3, WAIT).len(), 3);
    worker.kill();
    let path = setup.dir().join("transcript.jsonl");
    let original = fs::read_to_string(&path).expect("segment");
    let damaged = original.replace(r#""ok":true"#, r#""ok":null"#);
    assert_ne!(original, damaged);
    fs::write(path, damaged).expect("damage result");
    let mut init = init_compaction(&setup, profile(&fake.base_url()), &keep_nothing());
    init["data"]["resume"] = json!(true);
    let mut resumed = spawn(&setup);
    resumed.init(&init);
    assert_eq!(fake.wait_requests(6, WAIT).len(), 6);
    resumed.kill();
    fs::remove_file(setup.dir().join("transcript.1.jsonl")).expect("evict archive");
    let (page, info) =
        ctx_agent::store::read_history(&setup.state, &setup.sid, 5, Vec::new, |ids, item| {
            ids.push(item.id());
            true
        })
        .expect("history");
    let ids: Vec<_> = setup
        .records()
        .iter()
        .skip(3)
        .filter_map(|r| r["id"].as_u64())
        .collect();
    assert_eq!((ids, page), (vec![3, 5, 6], vec![6, 7]));
    assert!(info.unordered.is_none());
    let (end, _) = run_turn(&setup, &init);
    assert_eq!(end["data"]["status"], "completed");
    let requests = fake.requests();
    let live = messages(&requests[5].json());
    assert_eq!(messages(&requests[6].json()), live);
    assert_eq!(message_text(&live[3]), INTERRUPTED_CALL);
    assert_eq!(message_text(&live[4]), EMPTY_NOTE);
}

#[test]
fn stripped_rollback_preserves_media_when_truncation_fails() {
    let setup = setup(Some("inspect"));
    append_parts(&setup, vec![input_image()]);
    let fake = FakeProvider::start([rejection(400, "bad image"), text("done")]);
    let init = init_frame(
        &setup,
        Some(viewing(&fake, Dialect::Anthropic)),
        None,
        limits(),
    );
    let mut worker = spawn_with(&setup, |cmd| {
        cmd.env("CTX_AGENT_TEST_SYNC_EIO", "stripped")
            .env("CTX_AGENT_TEST_TRUNCATE_READ_ONLY", "1");
    });
    worker.init(&init);
    let (end, _) = worker.until("storage failure", is_event("turn.finished"));
    assert_eq!(end["data"]["error"]["kind"], "storage");
    assert!(worker.wait_exit().success());
    let (_, loaded) = WorkerSession::open(&setup.state, &setup.sid).expect("reopen");
    assert_eq!(loaded.stripped_through, 0);
    assert_eq!(setup.records_of("user").len(), 3);
}
