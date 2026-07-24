//! The client bridge over the wire server: routing to the most recently
//! attached bridge-capable connection, the client policy verdicts, the
//! fail-fast and settlement rules, chunk validation, and the audit
//! events on the persisted log.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]

use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use ctx::config::Config;
use ctx::engine::fake::FakeEngine;
use ctx::sandbox::SandboxDriver;
use ctx::server::{ServeError, Server};
use ctx::wire::{
    BRIDGE_CHUNK_MAX, BridgeAnswer, BridgeData, BridgePolicy, BridgeResult, ErrorCode, EventFrame,
    Frame, Hello, Policies, ReqFrame, Request, ResFrame, SessionAttach, SessionKill,
};
use ctx::{Ctx, SessionSpec};
use futures_util::SinkExt;
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::net::UnixStream;
use tokio::net::unix::{OwnedReadHalf, OwnedWriteHalf};
use tokio::task::JoinHandle;
use tokio::time::timeout;

#[path = "common/core.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_core;
#[path = "common/driver.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_driver;
#[path = "common/wire.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_wire;

use common_core::{harness_socket, root_token};
use common_driver::FakeDriver;
use common_wire::Client;

const WAIT: Duration = Duration::from_secs(5);

/// One fake turn that idles long enough to serve bridge calls.
const LONG_SCRIPT: &str = "#sleep 120000\n{\"final\":\"done\"}\n{\"exit\":\"completed\"}\n";

struct Daemon {
    _dir: TempDir,
    socket: PathBuf,
    ctx: Ctx,
    _task: JoinHandle<Result<(), ServeError>>,
}

async fn daemon() -> Daemon {
    let dir = TempDir::new().unwrap();
    let socket = dir.path().join("ctx.sock");
    let config = Config {
        state_dir: dir.path().join("state"),
        ..Config::default()
    };
    let ctx = Ctx::builder()
        .config(config)
        .driver(Arc::new(FakeDriver::new()) as Arc<dyn SandboxDriver>)
        .engine(Arc::new(FakeEngine::new(LONG_SCRIPT)))
        .build()
        .await
        .unwrap();
    let server = Server::with_core(&ctx);
    let task = {
        let socket = socket.clone();
        tokio::spawn(async move { server.serve_unix(&socket).await })
    };
    for _ in 0..1000 {
        if socket.exists() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    Daemon {
        _dir: dir,
        socket,
        ctx,
        _task: task,
    }
}

/// One wire connection buffering bridge frames that interleave with
/// responses and session events.
struct Conn {
    client: Client<UnixStream>,
    pending: VecDeque<EventFrame>,
    next_id: u64,
}

impl Conn {
    /// Connects and negotiates, advertising the given capabilities.
    async fn open(socket: &Path, caps: &[&str]) -> Self {
        let client = common_wire::connect(socket).await;
        let mut conn = Self {
            client,
            pending: VecDeque::new(),
            next_id: 0,
        };
        let hello = Request::Hello(Hello {
            proto: vec![3],
            key: None,
            caps: caps.iter().map(ToString::to_string).collect(),
        });
        let res = conn.request(&hello).await;
        assert!(res.ok, "hello failed: {res:?}");
        conn
    }

    /// Sends one request and returns its response, buffering interleaved
    /// bridge frames.
    async fn request(&mut self, request: &Request) -> ResFrame {
        self.next_id += 1;
        let id = format!("r{}", self.next_id);
        let frame = Frame::Req(ReqFrame::new(id.clone(), request).unwrap());
        self.client.send(&frame).await.unwrap();
        loop {
            match common_wire::next_frame(&mut self.client, WAIT).await {
                Frame::Res(res) => {
                    assert_eq!(res.id, id);
                    return res;
                }
                Frame::Event(event) => {
                    if event.r#type.starts_with("bridge.") {
                        self.pending.push_back(event);
                    }
                }
                other @ Frame::Req(_) => panic!("unexpected frame {other:?}"),
            }
        }
    }

    /// The next `bridge.*` frame, buffered or read, skipping session
    /// events.
    async fn next_bridge(&mut self) -> EventFrame {
        if let Some(event) = self.pending.pop_front() {
            return event;
        }
        loop {
            match common_wire::next_frame(&mut self.client, WAIT).await {
                Frame::Event(event) if event.r#type.starts_with("bridge.") => return event,
                Frame::Event(_) => {}
                other => panic!("expected an event frame, got {other:?}"),
            }
        }
    }
}

/// Creates a session over its own host connection and waits for the
/// root agent's token; the creating connection is dropped so it never
/// serves bridge calls.
async fn ready_session(d: &Daemon, policies: Option<Policies>) -> (String, String) {
    let mut host = Conn::open(&d.socket, &[]).await;
    let create = Request::SessionCreate(Box::new(SessionSpec {
        engine: "fake".into(),
        model: Some("fake-1".into()),
        effort: None,
        prompt: "do the thing".into(),
        profiles: BTreeMap::from([("fake".into(), "default".into())]),
        policies,
        ..SessionSpec::default()
    }));
    let res = host.request(&create).await;
    assert!(res.ok, "create failed: {res:?}");
    let sid = res.data.unwrap()["session"].as_str().unwrap().to_owned();
    let token = root_token(&d.ctx, &sid).await;
    (sid, token)
}

/// A bridge-capable connection attached to the session.
async fn attached_bridge(d: &Daemon, sid: &str) -> Conn {
    let mut conn = Conn::open(&d.socket, &["bridge"]).await;
    let res = conn
        .request(&Request::SessionAttach(SessionAttach {
            session: sid.to_owned(),
            after_seq: 0,
        }))
        .await;
    assert!(res.ok, "attach failed: {res:?}");
    conn
}

/// Opens one `ctx client` helper call on the session's harness socket.
async fn open_call(
    d: &Daemon,
    sid: &str,
    token: &str,
    args: Value,
) -> (OwnedWriteHalf, Lines<BufReader<OwnedReadHalf>>) {
    let socket = harness_socket(&d.ctx, sid);
    let stream = UnixStream::connect(&socket).await.unwrap();
    let (reader, mut writer) = stream.into_split();
    let mut line = json!({ "op": "client", "token": token, "args": args }).to_string();
    line.push('\n');
    writer.write_all(line.as_bytes()).await.unwrap();
    (writer, BufReader::new(reader).lines())
}

/// The next line the harness writes to the helper.
async fn helper_line(lines: &mut Lines<BufReader<OwnedReadHalf>>) -> Value {
    let line = timeout(WAIT, lines.next_line())
        .await
        .expect("timed out waiting for a helper line")
        .unwrap()
        .expect("the harness closed the helper connection");
    serde_json::from_str(&line).unwrap()
}

fn answer(bridge: &str, allow: bool, reason: Option<&str>) -> Request {
    Request::BridgeAnswer(BridgeAnswer {
        bridge: bridge.to_owned(),
        allow,
        reason: reason.map(str::to_owned),
    })
}

fn data(bridge: &str, stream: &str, bytes: &[u8], eof: bool) -> Request {
    Request::BridgeData(BridgeData {
        bridge: bridge.to_owned(),
        stream: stream.to_owned(),
        data: ctx::base64::encode(bytes),
        eof,
    })
}

fn result_exit(bridge: &str, exit: i32) -> Request {
    Request::BridgeResult(BridgeResult {
        bridge: bridge.to_owned(),
        exit: Some(exit),
        error: None,
    })
}

fn error_code(res: &ResFrame) -> ErrorCode {
    assert!(!res.ok, "expected an error res: {res:?}");
    res.error.as_ref().unwrap().code
}

/// The persisted event frames of a session.
fn persisted(d: &Daemon, sid: &str) -> Vec<EventFrame> {
    d.ctx.store().events_after(sid, 0).unwrap()
}

/// Polls the persisted log until an event matches; the audit pair lands
/// moments after the helper's terminal line.
async fn wait_persisted(
    d: &Daemon,
    sid: &str,
    what: &str,
    pred: impl Fn(&EventFrame) -> bool,
) -> Vec<EventFrame> {
    let deadline = tokio::time::Instant::now() + WAIT;
    loop {
        let events = persisted(d, sid);
        if events.iter().any(&pred) {
            return events;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "no {what} in the log: {events:#?}"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[tokio::test]
async fn an_allowed_exec_streams_output_and_passes_the_exit_code_through() {
    let d = daemon().await;
    let (sid, token) = ready_session(&d, None).await;
    let mut client = attached_bridge(&d, &sid).await;

    let (_writer, mut lines) = open_call(
        &d,
        &sid,
        &token,
        json!({ "op": "exec", "argv": ["echo", "hi"], "cwd": "/somewhere" }),
    )
    .await;
    let request = client.next_bridge().await;
    assert_eq!(request.r#type, "bridge.request");
    assert_eq!(request.seq, 1);
    let bridge = request.sid.clone();
    assert!(bridge.starts_with('b'), "unexpected bridge id {bridge}");
    assert_eq!(request.data["session"], json!(sid));
    assert_eq!(request.data["agent_id"], json!("a1"));
    assert_eq!(request.data["op"], json!("exec"));
    assert_eq!(request.data["exec"]["argv"], json!(["echo", "hi"]));
    assert_eq!(request.data["exec"]["cwd"], json!("/somewhere"));
    // The default bridge policy window rides the request.
    assert_eq!(request.data["exec"]["timeout_s"], json!(600));

    let res = client.request(&answer(&bridge, true, None)).await;
    assert!(res.ok, "answer failed: {res:?}");
    let res = client
        .request(&data(&bridge, "stdout", b"out-bytes", false))
        .await;
    assert!(res.ok, "stdout chunk failed: {res:?}");
    let res = client
        .request(&data(&bridge, "stderr", b"err", false))
        .await;
    assert!(res.ok, "stderr chunk failed: {res:?}");
    let res = client.request(&result_exit(&bridge, 7)).await;
    assert!(res.ok, "result failed: {res:?}");

    let line = helper_line(&mut lines).await;
    assert_eq!(line["stream"], json!("stdout"));
    assert_eq!(
        ctx::base64::decode(line["data"].as_str().unwrap()).unwrap(),
        b"out-bytes"
    );
    let line = helper_line(&mut lines).await;
    assert_eq!(line["stream"], json!("stderr"));
    let line = helper_line(&mut lines).await;
    assert_eq!(line, json!({ "exit": 7 }));

    // Frames after settlement are stale.
    let res = client
        .request(&data(&bridge, "stdout", b"late", false))
        .await;
    assert_eq!(error_code(&res), ErrorCode::Stale);
    let res = client.request(&result_exit(&bridge, 0)).await;
    assert_eq!(error_code(&res), ErrorCode::Stale);

    // The audit pair rides the persisted log with byte counts and no
    // payload; the bridge.* frames themselves are never persisted.
    let events = wait_persisted(&d, &sid, "client_exec audit pair", |e| {
        e.r#type == "tool.finished" && e.data["result"].get("stdout_bytes").is_some()
    })
    .await;
    assert!(events.iter().all(|e| !e.r#type.starts_with("bridge.")));
    let started = events
        .iter()
        .find(|e| e.r#type == "tool.started" && e.data["tool"] == json!("client_exec"))
        .expect("a client_exec tool.started");
    assert_eq!(started.data["args"]["argv"], json!(["echo", "hi"]));
    assert_eq!(started.data["args"]["cwd"], json!("/somewhere"));
    assert_eq!(started.data["args"]["timeout_s"], json!(600));
    let call_id = started.data["call_id"].as_str().unwrap();
    let finished = events
        .iter()
        .find(|e| e.r#type == "tool.finished" && e.data["call_id"] == json!(call_id))
        .expect("the matching tool.finished");
    assert_eq!(finished.data["ok"], json!(true));
    assert_eq!(
        finished.data["result"],
        json!({ "exit": 7, "stdout_bytes": 9, "stderr_bytes": 3 })
    );
    let log = serde_json::to_string(&events).unwrap();
    assert!(
        !log.contains("out-bytes"),
        "payload bytes leaked into the log"
    );

    // Killing the session purges its tombstones: the settled id becomes
    // simply unknown.
    let res = client
        .request(&Request::SessionKill(SessionKill {
            session: sid.clone(),
        }))
        .await;
    assert!(res.ok, "kill failed: {res:?}");
    let res = client.request(&result_exit(&bridge, 0)).await;
    assert_eq!(error_code(&res), ErrorCode::NotFound);
}

#[tokio::test]
async fn a_remote_exit_of_125_passes_through_without_an_error_line() {
    let d = daemon().await;
    let (sid, token) = ready_session(&d, None).await;
    let mut client = attached_bridge(&d, &sid).await;

    let (_writer, mut lines) =
        open_call(&d, &sid, &token, json!({ "op": "exec", "argv": ["false"] })).await;
    let request = client.next_bridge().await;
    let bridge = request.sid.clone();
    client.request(&answer(&bridge, true, None)).await;
    client.request(&result_exit(&bridge, 125)).await;

    // The terminal line is the exit alone: the stderr prefix line, not
    // the code, discriminates a bridge-layer failure, and there is none.
    let line = helper_line(&mut lines).await;
    assert_eq!(line, json!({ "exit": 125 }));
}

#[tokio::test]
async fn a_denied_call_fails_with_the_clients_reason() {
    let d = daemon().await;
    let (sid, token) = ready_session(&d, None).await;
    let mut client = attached_bridge(&d, &sid).await;

    let (_writer, mut lines) = open_call(
        &d,
        &sid,
        &token,
        json!({ "op": "read", "path": "/etc/hosts" }),
    )
    .await;
    let request = client.next_bridge().await;
    assert_eq!(request.data["op"], json!("read"));
    assert_eq!(request.data["read"]["path"], json!("/etc/hosts"));
    let bridge = request.sid.clone();
    let res = client
        .request(&answer(&bridge, false, Some("not on my machine")))
        .await;
    assert!(res.ok, "deny failed: {res:?}");

    let line = helper_line(&mut lines).await;
    assert_eq!(line, json!({ "error": "bridge denied: not on my machine" }));
    let events = wait_persisted(&d, &sid, "failed tool.finished", |e| {
        e.r#type == "tool.finished" && e.data["error"].is_string()
    })
    .await;
    let finished = events
        .iter()
        .find(|e| e.r#type == "tool.finished" && e.data["error"].is_string())
        .expect("the failed tool.finished");
    assert_eq!(
        finished.data["error"],
        json!("bridge denied: not on my machine")
    );
}

#[tokio::test]
async fn no_capable_client_fails_immediately() {
    let d = daemon().await;
    let (sid, token) = ready_session(&d, None).await;

    let (_writer, mut lines) =
        open_call(&d, &sid, &token, json!({ "op": "exec", "argv": ["true"] })).await;
    let line = helper_line(&mut lines).await;
    assert_eq!(
        line,
        json!({ "error": "bridge unavailable: no client with bridge capability attached" })
    );
}

#[tokio::test]
async fn a_non_bridge_connection_never_serves_bridge_calls() {
    let d = daemon().await;
    let (sid, token) = ready_session(&d, None).await;
    // Attached with no capabilities: attachment alone never makes a
    // connection a bridge target.
    let mut plain = Conn::open(&d.socket, &[]).await;
    let res = plain
        .request(&Request::SessionAttach(SessionAttach {
            session: sid.clone(),
            after_seq: 0,
        }))
        .await;
    assert!(res.ok);

    let (_writer, mut lines) =
        open_call(&d, &sid, &token, json!({ "op": "exec", "argv": ["true"] })).await;
    let line = helper_line(&mut lines).await;
    assert_eq!(
        line,
        json!({ "error": "bridge unavailable: no client with bridge capability attached" })
    );
}

#[tokio::test]
async fn a_target_disconnect_mid_call_fails_the_helper() {
    let d = daemon().await;
    let (sid, token) = ready_session(&d, None).await;
    let mut client = attached_bridge(&d, &sid).await;

    let (_writer, mut lines) =
        open_call(&d, &sid, &token, json!({ "op": "exec", "argv": ["true"] })).await;
    let request = client.next_bridge().await;
    assert_eq!(request.r#type, "bridge.request");
    drop(client);

    let line = helper_line(&mut lines).await;
    assert_eq!(
        line,
        json!({ "error": "bridge unavailable: client disconnected" })
    );
}

#[tokio::test]
async fn a_lapsed_window_cancels_the_client_and_times_the_helper_out() {
    let d = daemon().await;
    let (sid, token) = ready_session(&d, None).await;
    let mut client = attached_bridge(&d, &sid).await;

    // --timeout shortens the 600-second policy ceiling to one second.
    let (_writer, mut lines) = open_call(
        &d,
        &sid,
        &token,
        json!({ "op": "exec", "argv": ["sleep", "60"], "timeout_s": 1 }),
    )
    .await;
    let request = client.next_bridge().await;
    let bridge = request.sid.clone();
    assert_eq!(request.data["exec"]["timeout_s"], json!(1));

    let line = helper_line(&mut lines).await;
    assert_eq!(
        line,
        json!({ "error": "bridge timeout: no result within 1s" })
    );
    let cancel = client.next_bridge().await;
    assert_eq!(cancel.r#type, "bridge.cancel");
    assert_eq!(cancel.sid, bridge);
    assert_eq!(cancel.seq, 2);

    // A result landing after the lapse is stale.
    let res = client.request(&result_exit(&bridge, 0)).await;
    assert_eq!(error_code(&res), ErrorCode::Stale);
}

#[tokio::test]
async fn a_lapse_while_the_helper_stops_reading_output_still_cancels() {
    let d = daemon().await;
    let (sid, token) = ready_session(&d, None).await;
    let mut client = attached_bridge(&d, &sid).await;

    let (_writer, _lines) = open_call(
        &d,
        &sid,
        &token,
        json!({ "op": "exec", "argv": ["sleep", "60"], "timeout_s": 1 }),
    )
    .await;
    let request = client.next_bridge().await;
    let bridge = request.sid.clone();
    client.request(&answer(&bridge, true, None)).await;

    // The helper never reads its lines, so the relay wedges writing
    // output to it; the window must still lapse and cancel.
    let chunk = vec![9u8; BRIDGE_CHUNK_MAX];
    for _ in 0..8 {
        let res = client
            .request(&data(&bridge, "stdout", &chunk, false))
            .await;
        assert!(res.ok, "chunk failed: {res:?}");
    }

    let cancel = client.next_bridge().await;
    assert_eq!(cancel.r#type, "bridge.cancel");
    assert_eq!(cancel.sid, bridge);
    let res = client.request(&result_exit(&bridge, 0)).await;
    assert_eq!(error_code(&res), ErrorCode::Stale);
}

#[tokio::test]
async fn a_lapse_during_a_stalled_write_relay_still_times_the_helper_out() {
    let d = daemon().await;
    let (sid, token) = ready_session(&d, None).await;
    let mut client = attached_bridge(&d, &sid).await;

    let (mut writer, mut lines) = open_call(
        &d,
        &sid,
        &token,
        json!({ "op": "write", "path": "/tmp/stalled", "timeout_s": 1 }),
    )
    .await;
    let request = client.next_bridge().await;
    let bridge = request.sid.clone();
    client.request(&answer(&bridge, true, None)).await;
    let line = helper_line(&mut lines).await;
    assert_eq!(line, json!({ "ready": true }));

    // The client stops reading, so its outbox and socket fill as the
    // helper streams, wedging the relay mid-send; the window must still
    // lapse and fail the helper.
    let chunk = ctx::base64::encode(&vec![7u8; 32 * 1024]);
    let feeder = tokio::spawn(async move {
        for _ in 0..64 {
            let mut line = json!({ "data": chunk, "eof": false }).to_string();
            line.push('\n');
            if writer.write_all(line.as_bytes()).await.is_err() {
                break;
            }
        }
        writer
    });

    let line = helper_line(&mut lines).await;
    assert_eq!(
        line,
        json!({ "error": "bridge timeout: no result within 1s" })
    );
    feeder.abort();
}

#[tokio::test]
async fn a_shortened_policy_window_binds_the_whole_session() {
    let d = daemon().await;
    let policies = Policies {
        bridge: Some(BridgePolicy { block_s: 1 }),
        ..Policies::default()
    };
    let (sid, token) = ready_session(&d, Some(policies)).await;
    let mut client = attached_bridge(&d, &sid).await;

    // A helper timeout above the policy ceiling never extends it.
    let (_writer, mut lines) = open_call(
        &d,
        &sid,
        &token,
        json!({ "op": "exec", "argv": ["true"], "timeout_s": 30 }),
    )
    .await;
    let request = client.next_bridge().await;
    assert_eq!(request.data["exec"]["timeout_s"], json!(1));
    let line = helper_line(&mut lines).await;
    assert_eq!(
        line,
        json!({ "error": "bridge timeout: no result within 1s" })
    );
}

#[tokio::test]
async fn a_zero_bridge_window_is_rejected_at_create() {
    let d = daemon().await;
    let mut host = Conn::open(&d.socket, &[]).await;
    let create = Request::SessionCreate(Box::new(SessionSpec {
        engine: "fake".into(),
        prompt: "p".into(),
        profiles: BTreeMap::from([("fake".into(), "default".into())]),
        policies: Some(Policies {
            bridge: Some(BridgePolicy { block_s: 0 }),
            ..Policies::default()
        }),
        ..SessionSpec::default()
    }));
    let res = host.request(&create).await;
    assert_eq!(error_code(&res), ErrorCode::Invalid);
    assert!(
        res.error.unwrap().message.contains("bridge block_s"),
        "unexpected refusal"
    );
}

#[tokio::test]
async fn an_oversize_chunk_is_invalid_and_settles_nothing() {
    let d = daemon().await;
    let (sid, token) = ready_session(&d, None).await;
    let mut client = attached_bridge(&d, &sid).await;

    let (_writer, mut lines) =
        open_call(&d, &sid, &token, json!({ "op": "exec", "argv": ["true"] })).await;
    let request = client.next_bridge().await;
    let bridge = request.sid.clone();
    client.request(&answer(&bridge, true, None)).await;

    let oversize = vec![0u8; BRIDGE_CHUNK_MAX + 1];
    let res = client
        .request(&data(&bridge, "stdout", &oversize, false))
        .await;
    assert_eq!(error_code(&res), ErrorCode::Invalid);
    // A stream the operation does not produce is invalid too.
    let res = client.request(&data(&bridge, "data", b"x", false)).await;
    assert_eq!(error_code(&res), ErrorCode::Invalid);

    // The call is still live and settles normally.
    let res = client.request(&result_exit(&bridge, 0)).await;
    assert!(res.ok, "result failed: {res:?}");
    let line = helper_line(&mut lines).await;
    assert_eq!(line, json!({ "exit": 0 }));
}

#[tokio::test]
async fn only_the_most_recent_capable_connection_serves_a_call() {
    let d = daemon().await;
    let (sid, token) = ready_session(&d, None).await;
    let mut first = attached_bridge(&d, &sid).await;
    let mut second = attached_bridge(&d, &sid).await;

    let (_writer, mut lines) =
        open_call(&d, &sid, &token, json!({ "op": "exec", "argv": ["true"] })).await;
    // The call routes to the most recently attached capable connection.
    let request = second.next_bridge().await;
    let bridge = request.sid.clone();

    // Any other connection speaking for the call is denied.
    let res = first.request(&answer(&bridge, true, None)).await;
    assert_eq!(error_code(&res), ErrorCode::Denied);
    let res = first.request(&result_exit(&bridge, 0)).await;
    assert_eq!(error_code(&res), ErrorCode::Denied);
    // An unknown bridge id is not_found.
    let res = second.request(&answer("b-none", true, None)).await;
    assert_eq!(error_code(&res), ErrorCode::NotFound);

    let res = second.request(&answer(&bridge, true, None)).await;
    assert!(res.ok);
    let res = second.request(&result_exit(&bridge, 3)).await;
    assert!(res.ok);
    let line = helper_line(&mut lines).await;
    assert_eq!(line, json!({ "exit": 3 }));
}

#[tokio::test]
async fn helper_loss_settles_the_call_and_cancels_the_client() {
    let d = daemon().await;
    let (sid, token) = ready_session(&d, None).await;
    let mut client = attached_bridge(&d, &sid).await;

    let (writer, lines) = open_call(
        &d,
        &sid,
        &token,
        json!({ "op": "exec", "argv": ["sleep", "60"] }),
    )
    .await;
    let request = client.next_bridge().await;
    let bridge = request.sid.clone();
    client.request(&answer(&bridge, true, None)).await;

    // The helper's connection drops before any result: an engine
    // shell-tool timeout killing the shell call looks exactly like this.
    drop(writer);
    drop(lines);

    let cancel = client.next_bridge().await;
    assert_eq!(cancel.r#type, "bridge.cancel");
    assert_eq!(cancel.sid, bridge);
    let res = client.request(&result_exit(&bridge, 0)).await;
    assert_eq!(error_code(&res), ErrorCode::Stale);
}

#[tokio::test]
async fn helper_loss_after_the_payloads_eof_cancels_the_write() {
    let d = daemon().await;
    let (sid, token) = ready_session(&d, None).await;
    let mut client = attached_bridge(&d, &sid).await;

    let (mut writer, mut lines) = open_call(
        &d,
        &sid,
        &token,
        json!({ "op": "write", "path": "/tmp/half" }),
    )
    .await;
    let request = client.next_bridge().await;
    let bridge = request.sid.clone();
    client.request(&answer(&bridge, true, None)).await;
    let line = helper_line(&mut lines).await;
    assert_eq!(line, json!({ "ready": true }));
    writer
        .write_all(b"{\"data\":\"\",\"eof\":true}\n")
        .await
        .unwrap();
    let chunk = client.next_bridge().await;
    assert_eq!(chunk.r#type, "bridge.data");
    assert_eq!(chunk.data["eof"], json!(true));

    // The helper dies between its payload eof and the client's result.
    drop(writer);
    drop(lines);

    let cancel = client.next_bridge().await;
    assert_eq!(cancel.r#type, "bridge.cancel");
    assert_eq!(cancel.sid, bridge);
    let res = client.request(&result_exit(&bridge, 0)).await;
    assert_eq!(error_code(&res), ErrorCode::Stale);
}

#[tokio::test]
async fn a_multi_chunk_write_round_trips_byte_identical() {
    let d = daemon().await;
    let (sid, token) = ready_session(&d, None).await;
    let mut client = attached_bridge(&d, &sid).await;

    let payload: Vec<u8> = (0..(2 * BRIDGE_CHUNK_MAX + 4096))
        .map(|i| u8::try_from(i % 251).unwrap())
        .collect();
    let (mut writer, mut lines) = open_call(
        &d,
        &sid,
        &token,
        json!({ "op": "write", "path": "/tmp/landed" }),
    )
    .await;
    let request = client.next_bridge().await;
    assert_eq!(request.data["op"], json!("write"));
    assert_eq!(request.data["write"]["path"], json!("/tmp/landed"));
    let bridge = request.sid.clone();
    client.request(&answer(&bridge, true, None)).await;

    // Once allowed, the host tells the helper to stream its stdin.
    let line = helper_line(&mut lines).await;
    assert_eq!(line, json!({ "ready": true }));
    for part in payload.chunks(BRIDGE_CHUNK_MAX) {
        let mut line = json!({ "data": ctx::base64::encode(part), "eof": false }).to_string();
        line.push('\n');
        writer.write_all(line.as_bytes()).await.unwrap();
    }
    writer
        .write_all(b"{\"data\":\"\",\"eof\":true}\n")
        .await
        .unwrap();

    // The payload arrives as bridge.data events, per-call seq from 2,
    // and reassembles byte-identical.
    let mut landed = Vec::new();
    let mut seq = 1;
    loop {
        let chunk = client.next_bridge().await;
        assert_eq!(chunk.r#type, "bridge.data");
        assert_eq!(chunk.sid, bridge);
        seq += 1;
        assert_eq!(chunk.seq, seq);
        landed.extend(ctx::base64::decode(chunk.data["data"].as_str().unwrap()).unwrap());
        if chunk.data["eof"] == json!(true) {
            break;
        }
    }
    assert_eq!(landed, payload);

    let res = client
        .request(&Request::BridgeResult(BridgeResult {
            bridge: bridge.clone(),
            exit: None,
            error: None,
        }))
        .await;
    assert!(res.ok, "result failed: {res:?}");
    let line = helper_line(&mut lines).await;
    assert_eq!(line, json!({ "ok": true }));

    let events = wait_persisted(&d, &sid, "client_write tool.finished", |e| {
        e.r#type == "tool.finished" && e.data["result"].get("bytes").is_some()
    })
    .await;
    let finished = events
        .iter()
        .find(|e| e.r#type == "tool.finished" && e.data["result"].get("bytes").is_some())
        .expect("the client_write tool.finished");
    assert_eq!(finished.data["result"]["bytes"], json!(payload.len()));
}

#[tokio::test]
async fn a_client_side_failure_reaches_the_helper_prefixed() {
    let d = daemon().await;
    let (sid, token) = ready_session(&d, None).await;
    let mut client = attached_bridge(&d, &sid).await;

    let (_writer, mut lines) = open_call(
        &d,
        &sid,
        &token,
        json!({ "op": "read", "path": "/missing" }),
    )
    .await;
    let request = client.next_bridge().await;
    let bridge = request.sid.clone();
    client.request(&answer(&bridge, true, None)).await;
    let res = client
        .request(&Request::BridgeResult(BridgeResult {
            bridge,
            exit: None,
            error: Some("cannot read /missing: no such file".to_owned()),
        }))
        .await;
    assert!(res.ok);

    let line = helper_line(&mut lines).await;
    assert_eq!(
        line,
        json!({ "error": "bridge failed: cannot read /missing: no such file" })
    );
}

#[tokio::test]
async fn session_attach_on_a_bridge_id_is_not_found() {
    let d = daemon().await;
    let (sid, token) = ready_session(&d, None).await;
    let mut client = attached_bridge(&d, &sid).await;

    let (_writer, _lines) =
        open_call(&d, &sid, &token, json!({ "op": "exec", "argv": ["true"] })).await;
    let request = client.next_bridge().await;
    let bridge = request.sid.clone();

    let mut other = Conn::open(&d.socket, &[]).await;
    let res = other
        .request(&Request::SessionAttach(SessionAttach {
            session: bridge,
            after_seq: 0,
        }))
        .await;
    assert_eq!(error_code(&res), ErrorCode::NotFound);
}
