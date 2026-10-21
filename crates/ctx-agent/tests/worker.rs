//! The `worker` subcommand, driven over its pipes the way a supervisor
//! drives it, on a session created through the store.

use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, ExitStatus, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::{Duration, Instant};

use ctx_agent::config::{CacheTtl, Compaction, Limits, Retry};
use ctx_agent::internal::{self, Init, InitConfig, ResolvedProvider};
use ctx_agent::protocol::{Dialect, Frame, InlineProvider, SessionState, Usage};
use ctx_agent::store::{
    InputPart, NewProvider, NewSession, StateDir, StateRecord, StoredSystem, StoredSystemMode,
    SupervisorLock, SupervisorMode, Totals, WorkerSession,
};
use nix::errno::Errno;
use nix::sys::signal::kill;
use nix::unistd::Pid;
use serde_json::{Value, json};
use tempfile::TempDir;

const WAIT: Duration = Duration::from_secs(10);
const HOLD_VAR: &str = "CTX_AGENT_TEST_PLACEHOLDER_HOLD_S";
const NO_HOLD: &str = "0";
const SHORT_HOLD: &str = "1";
const LONG_HOLD: &str = "30";

/// A state directory with one session in it.
struct Setup {
    _tmp: TempDir,
    _lock: SupervisorLock,
    state: StateDir,
    sid: String,
}

fn setup(input: Option<&str>) -> Setup {
    let tmp = tempfile::tempdir().expect("temp dir");
    let state = StateDir::new(tmp.path().join("state"));
    let lock = SupervisorLock::acquire(state.clone(), SupervisorMode::Stdio).expect("state lock");
    let created = lock
        .create_session(NewSession {
            parent: None,
            root: None,
            depth: 0,
            cwd: tmp.path().to_owned(),
            provider: NewProvider::Profile("fake".into()),
            model: "fake-model".into(),
            effort: None,
            system: StoredSystem {
                mode: StoredSystemMode::Default,
                text: None,
            },
            compaction: true,
            subagents: true,
            tools: Vec::new(),
            title: None,
            context: "<environment>\n</environment>".into(),
            input: input.map(|text| vec![InputPart::Text(text.into())]),
        })
        .expect("session is created");
    let sid = created.summary.session().to_owned();
    Setup {
        _tmp: tmp,
        _lock: lock,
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

    fn last_state_or_none(&self) -> Option<Value> {
        self.records().into_iter().rev().find(|r| r["k"] == "state")
    }

    fn last_state(&self) -> Value {
        self.last_state_or_none().expect("a state record")
    }
}

fn fake() -> ResolvedProvider {
    ResolvedProvider {
        name: "fake".into(),
        provider: InlineProvider {
            dialect: Dialect::Chat,
            base_url: "http://127.0.0.1:9/v1".into(),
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
    };
    let frame = internal::request("w0", &init).expect("init encodes");
    serde_json::to_value(Frame::Req(frame)).expect("frame encodes")
}

/// A running `ctx-agent worker` and the frames it writes.
struct Worker {
    child: Child,
    stdin: Option<ChildStdin>,
    frames: Receiver<Value>,
}

fn spawn(setup: &Setup, hold: &str) -> Worker {
    let mut child = Command::new(env!("CARGO_BIN_EXE_ctx-agent"))
        .arg("worker")
        .arg("--state-dir")
        .arg(setup.state.path())
        .args(["--session", &setup.sid, "--log-level", "debug"])
        .env(HOLD_VAR, hold)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("worker starts");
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
        let deadline = Instant::now() + WAIT;
        let mut before = Vec::new();
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            let frame = self
                .frames
                .recv_timeout(left)
                .unwrap_or_else(|_| unreachable!("no {what} within {WAIT:?}; read {before:#?}"));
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

    /// The pgid of the next tool group the worker starts.
    fn group(&mut self) -> i32 {
        let (frame, _) = self.until("a tool group", |f| {
            is_event("internal.tool_pgid")(f) && f["data"]["running"] == true
        });
        let pgid = frame["data"]["pgid"].as_i64().expect("pgid");
        i32::try_from(pgid).expect("pid range")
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

fn wait_gone(pid: i32) {
    let deadline = Instant::now() + WAIT;
    while kill(Pid::from_raw(pid), None) != Err(Errno::ESRCH) {
        assert!(Instant::now() < deadline, "process {pid} still runs");
        thread::sleep(Duration::from_millis(20));
    }
}

fn zero_usage() -> Value {
    serde_json::to_value(Usage::default()).expect("usage encodes")
}

#[test]
fn init_runs_the_pending_input_then_goes_idle() {
    let setup = setup(Some("hi"));
    let mut worker = spawn(&setup, NO_HOLD);
    worker.init(&init_frame(&setup, Some(fake()), None, limits()));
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
    let (state, _) = worker.until("the end report", |f| {
        is_event("internal.state")(f) && f["data"]["state"] == "completed"
    });
    assert_eq!(state["data"]["grants"], 1);
    assert_eq!(state["data"]["queued"], 0);
    assert_eq!(state["data"]["totals"]["turns"], 1);
    let (finished, _) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["status"], "completed");
    assert_eq!(finished["data"]["usage"], zero_usage());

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
            Some("state")
        ]
    );
    assert_eq!(records[3]["state"], "running");
    assert_eq!(records[3]["totals"]["turns"], 1);
    assert_eq!(records[4]["q"], json!([1]));
    assert_eq!(records[5]["status"], "completed");

    worker.request("w1", "internal.shutdown", &json!({"reason": "idle"}));
    worker.ok("w1");
    assert!(worker.wait_exit().success());
}

#[test]
fn a_granted_send_runs_now_and_one_without_a_grant_asks_for_a_slot() {
    let setup = setup(None);
    let sid = setup.sid.clone();
    let mut worker = spawn(&setup, NO_HOLD);
    worker.init(&init_frame(&setup, Some(fake()), None, limits()));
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
    let (slot, before) = worker.until("a slot request", |f| {
        f["kind"] == "req" && f["type"] == "internal.slot"
    });
    assert_eq!(slot["data"], json!({"cause": "input"}));
    assert!(!has_type(&before, "turn.started"));
    let slot_id = slot["id"].as_str().expect("slot id").to_owned();
    worker.send(&json!({"v": 1, "kind": "res", "id": slot_id, "ok": true}));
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
        .find(|f| f["type"] == "internal.state")
        .expect("a report after the meta record");
    assert_eq!(state["data"]["title"], "Two turns");
    worker.request(
        "w4",
        "session.attach",
        &json!({"session": "s0000000000000000000a"}),
    );
    let (res, _) = worker.until("not found", is_res("w4"));
    assert_eq!(res["error"]["code"], "not_found");

    worker.request("w5", "internal.shutdown", &json!({"reason": "idle"}));
    worker.ok("w5");
    assert!(worker.wait_exit().success());
    let users: Vec<Value> = setup
        .records()
        .into_iter()
        .filter(|r| r["k"] == "user" && r["origin"] == "client")
        .collect();
    assert_eq!(users.len(), 2);
    assert!(users[0].get("q").is_none());
    assert_eq!(users[1]["q"], json!([1]));
}

#[test]
fn interrupt_ends_the_turn_and_a_grant_during_it_lapses() {
    let setup = setup(Some("go"));
    let sid = setup.sid.clone();
    let mut worker = spawn(&setup, LONG_HOLD);
    worker.init(&init_frame(&setup, Some(fake()), None, limits()));
    let first = worker.group();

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
    assert_eq!(snapshot["inflight"], Value::Null);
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
    assert!(before.iter().any(|f| f["type"] == "session.state"
        && f["data"] == json!({"state": "completed", "reason": "interrupted"})));
    assert!(before.iter().any(|f| f["type"] == "internal.tool_pgid"
        && f["data"] == json!({"pgid": first, "running": false})));
    let slot = before
        .iter()
        .find(|f| f["type"] == "internal.slot")
        .expect("the pending input asks for a slot");
    wait_gone(first);
    let last = setup.last_state();
    assert_eq!(last["state"], "completed");
    assert_eq!(last["reason"], "interrupted");
    assert_eq!(last["status"], "interrupted");

    let slot_id = slot["id"].as_str().expect("slot id").to_owned();
    worker.send(&json!({"v": 1, "kind": "res", "id": slot_id, "ok": true}));
    let second = worker.group();
    worker.request("w4", "internal.shutdown", &json!({"reason": "stop"}));
    let (_, before) = worker.until("the stop answer", is_res("w4"));
    assert!(before.iter().any(|f| f["type"] == "internal.tool_pgid"
        && f["data"] == json!({"pgid": second, "running": false})));
    assert!(worker.wait_exit().success());
    wait_gone(second);
    let last = setup.last_state();
    assert_eq!(last["state"], "running");
    assert_eq!(last["turn"], 2);
}

#[test]
fn end_records_killed_and_exits() {
    let setup = setup(Some("go"));
    let sid = setup.sid.clone();
    let mut worker = spawn(&setup, LONG_HOLD);
    worker.init(&init_frame(&setup, Some(fake()), None, limits()));
    let group = worker.group();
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
    wait_gone(group);
    let last = setup.last_state();
    assert_eq!(last["state"], "killed");
    assert_eq!(last["status"], "interrupted");
}

#[test]
fn stdin_end_leaves_the_turn_open() {
    let setup = setup(Some("go"));
    let mut worker = spawn(&setup, LONG_HOLD);
    worker.init(&init_frame(&setup, Some(fake()), None, limits()));
    let group = worker.group();
    drop(worker.stdin.take());
    assert!(worker.wait_exit().success());
    wait_gone(group);
    assert_eq!(setup.last_state()["state"], "running");
}

#[test]
fn a_start_closes_an_open_turn() {
    let setup = setup(None);
    let (mut session, _) = WorkerSession::open(&setup.state, &setup.sid).expect("session opens");
    session
        .append_state(StateRecord {
            at: String::new(),
            state: SessionState::Running,
            turn: 1,
            reason: None,
            status: None,
            usage: None,
            totals: Totals {
                turns: 1,
                usage: Usage::default(),
            },
        })
        .expect("running");
    drop(session);
    let mut worker = spawn(&setup, NO_HOLD);
    worker.init(&init_frame(&setup, Some(fake()), None, limits()));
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
    let mut worker = spawn(&setup, NO_HOLD);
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
fn client_sends_over_the_queue_cap_are_refused() {
    let setup = setup(Some("go"));
    let sid = setup.sid.clone();
    let mut worker = spawn(&setup, LONG_HOLD);
    let limits = Limits {
        max_queued_inputs: 1,
        ..limits()
    };
    worker.init(&init_frame(&setup, Some(fake()), None, limits));
    worker.group();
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
fn refused_interrupts_leave_the_turn_to_complete() {
    let setup = setup(Some("go"));
    let mut worker = spawn(&setup, SHORT_HOLD);
    worker.init(&init_frame(&setup, Some(fake()), None, limits()));
    worker.group();
    worker.request("w1", "session.interrupt", &json!({}));
    worker.request(
        "w2",
        "session.interrupt",
        &json!({"session": "s0000000000000000000a"}),
    );
    let (res, _) = worker.until("the invalid interrupt", is_res("w1"));
    assert_eq!(res["error"]["code"], "invalid");
    let (res, _) = worker.until("the misaddressed interrupt", is_res("w2"));
    assert_eq!(res["error"]["code"], "not_found");
    let (finished, _) = worker.until("turn end", is_event("turn.finished"));
    assert_eq!(finished["data"]["status"], "completed");
    assert_eq!(setup.last_state()["status"], "completed");
}

#[test]
fn interrupts_around_a_send_leave_the_next_turn_to_complete() {
    let setup = setup(Some("go"));
    let sid = setup.sid.clone();
    let mut worker = spawn(&setup, SHORT_HOLD);
    worker.init(&init_frame(&setup, Some(fake()), None, limits()));
    worker.group();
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
    let (slot, _) = worker.until("a slot request", |f| {
        f["kind"] == "req" && f["type"] == "internal.slot"
    });
    worker.ok("w3");
    let slot_id = slot["id"].as_str().expect("slot id").to_owned();
    worker.send(&json!({"v": 1, "kind": "res", "id": slot_id, "ok": true}));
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
    let mut worker = spawn(&setup, NO_HOLD);
    worker.init(&init_frame(&setup, Some(fake()), None, limits()));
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
    let (mut session, _) = WorkerSession::open(&setup.state, &setup.sid).expect("session opens");
    session
        .append_state(StateRecord {
            at: String::new(),
            state: SessionState::Running,
            turn: 1,
            reason: None,
            status: None,
            usage: None,
            totals: Totals {
                turns: 1,
                usage: Usage::default(),
            },
        })
        .expect("running");
    drop(session);
    let mut worker = spawn(&setup, NO_HOLD);
    worker.init(&init_frame(&setup, Some(fake()), None, limits()));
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
    let mut worker = spawn(&setup, NO_HOLD);
    worker.init(&init_frame(&setup, Some(fake()), None, limits()));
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
}

#[test]
fn a_slot_answer_that_switches_model_settles_at_running() {
    let setup = setup(None);
    let sid = setup.sid.clone();
    let mut worker = spawn(&setup, NO_HOLD);
    worker.init(&init_frame(&setup, Some(fake()), None, limits()));
    worker.idle(1);
    worker.request(
        "w1",
        "session.send",
        &json!({"session": sid, "text": "a", "model": "other-model"}),
    );
    assert_eq!(worker.ok("w1"), json!({"queued": true, "position": 1}));
    let (slot, _) = worker.until("a slot request", |f| {
        f["kind"] == "req" && f["type"] == "internal.slot"
    });
    let slot_id = slot["id"].as_str().expect("slot id").to_owned();
    worker.send(&json!({"v": 1, "kind": "res", "id": slot_id, "ok": true}));
    running_without_release(&mut worker, 2);
    worker.idle(2);
}
