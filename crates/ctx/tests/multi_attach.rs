//! Multi-attach over the WS transport: every attached connection shares
//! one identical event stream, blocking questions resolve
//! first-answer-wins across connections, and bridge traffic reaches only
//! the capability-advertising target.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]

use std::collections::VecDeque;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use ctx::config::Config;
use ctx::engine::fake::FakeEngine;
use ctx::sandbox::SandboxDriver;
use ctx::server::{ServeError, Server, WsConfig};
use ctx::wire::{
    AccountAssign, BridgeAnswer, BridgeResult, ErrorCode, EventFrame, Frame, Hello, KeyCreate,
    KeyCreateOk, ProfileCreate, QuestionAnswer, ReqFrame, Request, ResFrame, SessionAttach,
    SessionList,
};
use ctx::{Ctx, SessionSpec};
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::net::unix::{OwnedReadHalf, OwnedWriteHalf};
use tokio::net::{TcpStream, UnixStream};
use tokio::task::JoinHandle;
use tokio::time::timeout;
use tokio_tungstenite::WebSocketStream;
use tokio_tungstenite::tungstenite::Message;

#[path = "common/core.rs"]
mod common_core;
#[path = "common/driver.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_driver;
#[path = "common/helper.rs"]
mod common_helper;
#[path = "common/wire.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_wire;

use common_core::{SLOW_SCRIPT, harness_socket, root_token};
use common_driver::FakeDriver;

const WAIT: Duration = Duration::from_secs(5);

/// One fake turn that idles long enough to serve answers and bridge
/// calls.
const LONG_SCRIPT: &str = "#sleep 120000\n{\"final\":\"done\"}\n{\"exit\":\"completed\"}\n";

/// A daemon over a full fake core serving the host unix socket and a
/// loopback WS listener.
struct Daemon {
    _dir: TempDir,
    socket: PathBuf,
    addr: SocketAddr,
    ctx: Ctx,
    _unix: JoinHandle<Result<(), ServeError>>,
    _ws: JoinHandle<Result<(), ServeError>>,
}

async fn daemon(script: &str) -> Daemon {
    let dir = TempDir::new().unwrap();
    let socket = dir.path().join("ctx.sock");
    let config = Config {
        state_dir: dir.path().join("state"),
        ..Config::default()
    };
    let ctx = Ctx::builder()
        .config(config)
        .driver(Arc::new(FakeDriver::new()) as Arc<dyn SandboxDriver>)
        .engine(Arc::new(FakeEngine::new(script)))
        .build()
        .await
        .unwrap();
    let server = Server::with_core(&ctx);
    let unix = {
        let server = server.clone();
        let socket = socket.clone();
        tokio::spawn(async move { server.serve_unix(&socket).await })
    };
    wait_for_socket(&socket).await;
    let listener = server
        .bind_ws(WsConfig {
            bind: "127.0.0.1:0".to_owned(),
            external: false,
            trust_forwarded: false,
        })
        .await
        .unwrap();
    let addr = listener.local_addr().unwrap();
    let ws = tokio::spawn(listener.run());
    // Keyed creates resolve profile "default" through its account
    // binding; materialize the fake account and bind it host-side.
    host_ok(
        &socket,
        "pc",
        &Request::ProfileCreate(ProfileCreate {
            engine: "fake".into(),
            name: "default".into(),
            kind: None,
        }),
    )
    .await;
    host_ok(
        &socket,
        "aa",
        &Request::AccountAssign(AccountAssign {
            profile: "default".into(),
            engine: "fake".into(),
            account: Some("default".into()),
        }),
    )
    .await;
    Daemon {
        _dir: dir,
        socket,
        addr,
        ctx,
        _unix: unix,
        _ws: ws,
    }
}

async fn wait_for_socket(socket: &Path) {
    for _ in 0..1000 {
        if socket.exists() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!("server socket never appeared");
}

/// One host-authority request over the unix socket, asserted ok.
async fn host_ok(socket: &Path, id: &str, req: &Request) {
    let mut c = common_wire::connect(socket).await;
    common_wire::hello(&mut c, WAIT).await;
    common_wire::send_req(&mut c, id, req).await;
    let res = common_wire::next_res(&mut c, WAIT).await;
    assert!(res.ok, "{id} failed: {res:?}");
}

/// Mints a key over the host-authority unix socket.
async fn mint_key(d: &Daemon, scopes: &[&str], profile: Option<&str>) -> KeyCreateOk {
    let mut c = common_wire::connect(&d.socket).await;
    common_wire::hello(&mut c, WAIT).await;
    let create = Request::KeyCreate(KeyCreate {
        name: None,
        scopes: scopes.iter().map(|s| (*s).to_owned()).collect(),
        profile: profile.map(str::to_owned),
    });
    common_wire::send_req(&mut c, "mint", &create).await;
    let res = common_wire::next_res(&mut c, WAIT).await;
    assert!(res.ok, "key.create failed: {res:?}");
    serde_json::from_value(res.data.unwrap()).unwrap()
}

/// One keyed WS connection, buffering session events and bridge frames
/// separately so either can interleave with request responses.
struct WsConn {
    ws: WebSocketStream<TcpStream>,
    events: VecDeque<EventFrame>,
    bridge: VecDeque<EventFrame>,
    next_id: u64,
}

impl WsConn {
    /// Connects and negotiates, advertising the given capabilities.
    async fn open(addr: SocketAddr, token: &str, caps: &[&str]) -> Self {
        let stream = TcpStream::connect(addr).await.unwrap();
        let (ws, _) = tokio_tungstenite::client_async(format!("ws://{addr}/ws"), stream)
            .await
            .unwrap();
        let mut conn = Self {
            ws,
            events: VecDeque::new(),
            bridge: VecDeque::new(),
            next_id: 0,
        };
        let hello = Request::Hello(Hello {
            proto: vec![3],
            key: Some(token.to_owned()),
            caps: caps.iter().map(ToString::to_string).collect(),
        });
        let res = conn.request(&hello).await;
        assert!(res.ok, "hello failed: {res:?}");
        conn
    }

    /// The next frame from the socket, skipping control messages.
    async fn read_frame(&mut self) -> Frame {
        loop {
            match timeout(WAIT, self.ws.next())
                .await
                .expect("timed out waiting for a ws message")
            {
                Some(Ok(Message::Text(text))) => return serde_json::from_str(&text).unwrap(),
                Some(Ok(Message::Ping(_) | Message::Pong(_))) => {}
                Some(Ok(other)) => panic!("unexpected ws message {other:?}"),
                Some(Err(e)) => panic!("ws read failed: {e}"),
                None => panic!("connection closed"),
            }
        }
    }

    fn buffer(&mut self, event: EventFrame) {
        if event.r#type.starts_with("bridge.") {
            self.bridge.push_back(event);
        } else {
            self.events.push_back(event);
        }
    }

    /// Sends one request and returns its response, buffering interleaved
    /// events.
    async fn request(&mut self, request: &Request) -> ResFrame {
        self.next_id += 1;
        let id = format!("r{}", self.next_id);
        let frame = Frame::Req(ReqFrame::new(id.clone(), request).unwrap());
        self.ws
            .send(Message::text(serde_json::to_string(&frame).unwrap()))
            .await
            .unwrap();
        loop {
            match self.read_frame().await {
                Frame::Res(res) => {
                    assert_eq!(res.id, id);
                    return res;
                }
                Frame::Event(event) => self.buffer(event),
                other @ Frame::Req(_) => panic!("unexpected frame {other:?}"),
            }
        }
    }

    /// The next session event, buffered or read.
    async fn next_event(&mut self) -> EventFrame {
        loop {
            if let Some(event) = self.events.pop_front() {
                return event;
            }
            match self.read_frame().await {
                Frame::Event(event) => self.buffer(event),
                other => panic!("expected an event frame, got {other:?}"),
            }
        }
    }

    /// Reads session events until one of the given type arrives.
    async fn next_event_of(&mut self, r#type: &str) -> EventFrame {
        loop {
            let event = self.next_event().await;
            if event.r#type == r#type {
                return event;
            }
        }
    }

    /// The next `bridge.*` frame, buffered or read.
    async fn next_bridge(&mut self) -> EventFrame {
        loop {
            if let Some(event) = self.bridge.pop_front() {
                return event;
            }
            match self.read_frame().await {
                Frame::Event(event) => self.buffer(event),
                other => panic!("expected an event frame, got {other:?}"),
            }
        }
    }
}

/// A keyed create names no profiles; the key's binding selects them.
fn fake_create() -> Request {
    Request::SessionCreate(Box::new(SessionSpec {
        engine: "fake".into(),
        model: Some("fake-1".into()),
        prompt: "do the thing".into(),
        ..SessionSpec::default()
    }))
}

async fn create_session(conn: &mut WsConn) -> String {
    let res = conn.request(&fake_create()).await;
    assert!(res.ok, "create failed: {res:?}");
    res.data.unwrap()["session"].as_str().unwrap().to_owned()
}

async fn attach(conn: &mut WsConn, sid: &str) {
    let res = conn
        .request(&Request::SessionAttach(SessionAttach {
            session: sid.to_owned(),
            after_seq: 0,
        }))
        .await;
    assert!(res.ok, "attach failed: {res:?}");
}

/// Collects one session's events, in order, through its completed state.
async fn collect_until_completed(conn: &mut WsConn, sid: &str) -> Vec<EventFrame> {
    let mut frames = Vec::new();
    loop {
        let event = conn.next_event().await;
        assert_eq!(event.sid, sid);
        let completed =
            event.r#type == "session.state" && event.data["state"] == json!("completed");
        frames.push(event);
        if completed {
            return frames;
        }
    }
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

/// Two keys that see one session - its owner and an admin - attach to
/// it and read frame-identical streams: same types, same seqs, gapless
/// from 1, backfill and live alike.
#[tokio::test]
async fn every_attached_connection_receives_one_identical_stream() {
    let d = daemon(SLOW_SCRIPT).await;
    let owner = mint_key(&d, &["sessions", "read"], Some("default")).await;
    let admin = mint_key(&d, &["admin"], None).await;

    let mut a = WsConn::open(d.addr, &owner.token, &[]).await;
    let sid = create_session(&mut a).await;
    let mut b = WsConn::open(d.addr, &admin.token, &[]).await;
    attach(&mut b, &sid).await;

    let a_frames = collect_until_completed(&mut a, &sid).await;
    let b_frames = collect_until_completed(&mut b, &sid).await;

    for (i, frame) in a_frames.iter().enumerate() {
        assert_eq!(frame.seq, u64::try_from(i).unwrap() + 1, "gapless from 1");
    }
    assert!(
        a_frames.iter().any(|f| f.r#type == "agent.started"),
        "{a_frames:#?}"
    );
    assert!(
        a_frames.iter().any(|f| f.r#type == "session.result"),
        "{a_frames:#?}"
    );
    assert_eq!(a_frames, b_frames);
}

/// A question asked mid-turn reaches every attached connection; the
/// first `question.answer` resolves it and every later one is stale.
#[tokio::test]
async fn the_first_answer_wins_and_a_second_connections_answer_is_stale() {
    let d = daemon(LONG_SCRIPT).await;
    let owner = mint_key(&d, &["sessions", "read"], Some("default")).await;
    let admin = mint_key(&d, &["admin"], None).await;

    let mut a = WsConn::open(d.addr, &owner.token, &[]).await;
    let sid = create_session(&mut a).await;
    let mut b = WsConn::open(d.addr, &admin.token, &[]).await;
    attach(&mut b, &sid).await;

    // The agent asks through its helper while the turn idles.
    let token = root_token(&d.ctx, &sid).await;
    let ask = tokio::spawn(common_helper::call(
        harness_socket(&d.ctx, &sid),
        common_helper::request("ask", &token, common_helper::single_freeform("Continue?")),
    ));

    // Both connections see the same question frame.
    let asked_a = a.next_event_of("question.asked").await;
    let asked_b = b.next_event_of("question.asked").await;
    assert_eq!(asked_a, asked_b);
    let question_id = asked_a.data["question_id"].as_str().unwrap().to_owned();

    // The first answer resolves the question and unblocks the helper.
    let res = a
        .request(&Request::QuestionAnswer(QuestionAnswer {
            question_id: question_id.clone(),
            answers: json!("proceed"),
        }))
        .await;
    assert!(res.ok, "first answer failed: {res:?}");
    let response = ask.await.unwrap();
    assert_eq!(response["ok"], json!(true));
    assert_eq!(
        response["data"]["answers"],
        json!({"q": {"text": "proceed", "source": "operator"}})
    );

    // The other connection's answer to the same question is stale.
    let res = b
        .request(&Request::QuestionAnswer(QuestionAnswer {
            question_id,
            answers: json!("overrule"),
        }))
        .await;
    assert_eq!(res.error.unwrap().code, ErrorCode::Stale);
}

/// A bridge call routes to the capability-advertising connection alone:
/// connections without the cap never see a `bridge.*` frame, even one
/// attached more recently than the target.
#[tokio::test]
async fn bridge_requests_reach_only_the_capability_advertising_connection() {
    let d = daemon(LONG_SCRIPT).await;
    let key = mint_key(&d, &["sessions", "read"], Some("default")).await;

    let mut creator = WsConn::open(d.addr, &key.token, &[]).await;
    let sid = create_session(&mut creator).await;
    let mut capable = WsConn::open(d.addr, &key.token, &["bridge"]).await;
    attach(&mut capable, &sid).await;
    // Attached last, without the cap: recency alone never makes a
    // connection the target.
    let mut plain = WsConn::open(d.addr, &key.token, &[]).await;
    attach(&mut plain, &sid).await;

    let token = root_token(&d.ctx, &sid).await;
    let (_writer, mut lines) =
        open_call(&d, &sid, &token, json!({ "op": "exec", "argv": ["true"] })).await;

    let request = capable.next_bridge().await;
    assert_eq!(request.r#type, "bridge.request");
    assert_eq!(request.data["session"], json!(sid));
    assert_eq!(request.data["op"], json!("exec"));
    let bridge = request.sid.clone();

    let res = capable
        .request(&Request::BridgeAnswer(BridgeAnswer {
            bridge: bridge.clone(),
            allow: true,
            reason: None,
        }))
        .await;
    assert!(res.ok, "answer failed: {res:?}");
    let res = capable
        .request(&Request::BridgeResult(BridgeResult {
            bridge,
            exit: Some(0),
            error: None,
        }))
        .await;
    assert!(res.ok, "result failed: {res:?}");
    let line = helper_line(&mut lines).await;
    assert_eq!(line, json!({ "exit": 0 }));

    // The call settled; a request round-trip on each incapable
    // connection drains anything already delivered, and neither ever
    // saw a bridge frame.
    for conn in [&mut creator, &mut plain] {
        let res = conn
            .request(&Request::SessionList(SessionList { filter: None }))
            .await;
        assert!(res.ok, "session.list failed: {res:?}");
        assert!(
            conn.bridge.is_empty(),
            "a bridge frame leaked: {:?}",
            conn.bridge
        );
    }
}
