//! The WS transport: key authentication on the hello frame, per-message
//! JSON framing in front of the connection core, the auth-failure
//! throttle, the external-bind opt-in, revocation dropping live
//! connections, and the admin-scoped key lifecycle.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use ctx::config::Config;
use ctx::engine::fake::FakeEngine;
use ctx::sandbox::SandboxDriver;
use ctx::server::{ServeError, Server, WsConfig};
use ctx::wire::{
    AccountAssign, ErrorCode, Frame, Hello, KeyCreate, KeyCreateOk, KeyList, KeyListOk, KeyRevoke,
    ProfileCreate, ReqFrame, Request, ResFrame, SessionList,
};
use ctx::{Ctx, SessionSpec};
use futures_util::{SinkExt, StreamExt};
use serde_json::json;
use tempfile::TempDir;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpStream, UnixStream};
use tokio::task::JoinHandle;
use tokio::time::timeout;
use tokio_tungstenite::WebSocketStream;
use tokio_tungstenite::tungstenite::{Bytes, Message};

#[path = "common/driver.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_driver;
#[path = "common/wire.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_wire;

use common_driver::FakeDriver;

const WAIT: Duration = Duration::from_secs(5);

/// One fake turn that finishes immediately.
const FAST_SCRIPT: &str = "{\"final\":\"done\"}\n{\"exit\":\"completed\"}\n";

/// A daemon over a full core with the fake engine and driver, serving
/// both the unix socket and a loopback WS listener.
struct Daemon {
    _dir: TempDir,
    socket: PathBuf,
    addr: SocketAddr,
    _unix: JoinHandle<Result<(), ServeError>>,
    _ws: JoinHandle<Result<(), ServeError>>,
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
        .engine(Arc::new(FakeEngine::new(FAST_SCRIPT)))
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
        _unix: unix,
        _ws: ws,
    }
}

/// One host-authority request over the unix socket, asserted ok.
async fn host_ok(socket: &Path, id: &str, req: &Request) {
    let mut c = common_wire::connect(socket).await;
    common_wire::hello(&mut c, WAIT).await;
    common_wire::send_req(&mut c, id, req).await;
    let res = common_wire::next_res(&mut c, WAIT).await;
    assert!(res.ok, "{id} failed: {res:?}");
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

/// Mints a key over the host-authority unix socket.
async fn mint_key(d: &Daemon, scopes: &[&str]) -> KeyCreateOk {
    let mut c = common_wire::connect(&d.socket).await;
    common_wire::hello(&mut c, WAIT).await;
    let create = Request::KeyCreate(KeyCreate {
        name: None,
        scopes: scopes.iter().map(|s| (*s).to_owned()).collect(),
        profile: Some("default".to_owned()),
    });
    common_wire::send_req(&mut c, "mint", &create).await;
    let res = common_wire::next_res(&mut c, WAIT).await;
    assert!(res.ok, "key.create failed: {res:?}");
    serde_json::from_value(res.data.unwrap()).unwrap()
}

/// Revokes a key over the host-authority unix socket.
async fn revoke_key(d: &Daemon, id: &str) {
    let mut c = common_wire::connect(&d.socket).await;
    common_wire::hello(&mut c, WAIT).await;
    let revoke = Request::KeyRevoke(KeyRevoke { key: id.to_owned() });
    common_wire::send_req(&mut c, "revoke", &revoke).await;
    let res = common_wire::next_res(&mut c, WAIT).await;
    assert!(res.ok, "key.revoke failed: {res:?}");
}

type WsClient = WebSocketStream<TcpStream>;

async fn ws_connect(addr: SocketAddr) -> WsClient {
    let stream = TcpStream::connect(addr).await.unwrap();
    let (ws, _) = tokio_tungstenite::client_async(format!("ws://{addr}/ws"), stream)
        .await
        .unwrap();
    ws
}

fn hello_text(id: &str, key: Option<&str>) -> String {
    let hello = Request::Hello(Hello {
        proto: vec![2],
        key: key.map(str::to_owned),
        caps: Vec::new(),
    });
    serde_json::to_string(&Frame::Req(ReqFrame::new(id, &hello).unwrap())).unwrap()
}

async fn send_text(ws: &mut WsClient, text: String) {
    ws.send(Message::text(text)).await.unwrap();
}

/// The next text message, skipping control frames; `None` once closed.
async fn next_text(ws: &mut WsClient) -> Option<String> {
    loop {
        match timeout(WAIT, ws.next())
            .await
            .expect("timed out waiting for a ws message")
        {
            Some(Ok(Message::Text(text))) => return Some(text.to_string()),
            Some(Ok(Message::Ping(_) | Message::Pong(_))) => {}
            Some(Ok(Message::Close(_)) | Err(_)) | None => return None,
            Some(Ok(other)) => panic!("unexpected ws message {other:?}"),
        }
    }
}

async fn next_frame(ws: &mut WsClient) -> Frame {
    let text = next_text(ws).await.expect("connection closed");
    serde_json::from_str(&text).unwrap()
}

async fn next_res(ws: &mut WsClient) -> ResFrame {
    match next_frame(ws).await {
        Frame::Res(res) => res,
        other => panic!("expected a res frame, got {other:?}"),
    }
}

async fn assert_closed(ws: &mut WsClient) {
    assert_eq!(next_text(ws).await, None, "expected the close");
}

/// A keyed WS connection past its hello.
async fn keyed_ws(addr: SocketAddr, token: &str) -> WsClient {
    let mut ws = ws_connect(addr).await;
    send_text(&mut ws, hello_text("h", Some(token))).await;
    let res = next_res(&mut ws).await;
    assert!(res.ok, "keyed hello failed: {res:?}");
    ws
}

/// Sends one request and returns its response, skipping interleaved
/// event frames from streamed sessions.
async fn request(ws: &mut WsClient, id: &str, req: &Request) -> ResFrame {
    send_text(
        ws,
        serde_json::to_string(&Frame::Req(ReqFrame::new(id, req).unwrap())).unwrap(),
    )
    .await;
    loop {
        match next_frame(ws).await {
            Frame::Res(res) => {
                assert_eq!(res.id, id);
                return res;
            }
            Frame::Event(_) => {}
            Frame::Req(other) => panic!("unexpected req frame {other:?}"),
        }
    }
}

/// Reads the creating connection's stream until the session completes.
async fn wait_completed(ws: &mut WsClient, sid: &str) {
    loop {
        let Frame::Event(event) = next_frame(ws).await else {
            panic!("expected an event frame");
        };
        if event.sid == sid
            && event.r#type == "session.state"
            && event.data["state"] == json!("completed")
        {
            return;
        }
    }
}

/// One denied hello on a fresh connection, returning the raw reply text.
async fn denied_hello(addr: SocketAddr, key: Option<&str>) -> String {
    let mut ws = ws_connect(addr).await;
    send_text(&mut ws, hello_text("h", key)).await;
    let text = next_text(&mut ws).await.expect("no reply");
    assert_closed(&mut ws).await;
    text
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

#[tokio::test]
async fn an_authorized_key_runs_a_session_end_to_end_over_ws() {
    let d = daemon().await;
    let minted = mint_key(&d, &["sessions", "read"]).await;

    let mut ws = ws_connect(d.addr).await;
    // A trailing newline on the message payload is tolerated.
    send_text(&mut ws, hello_text("h", Some(&minted.token)) + "\n").await;
    let res = next_res(&mut ws).await;
    assert_eq!(res.id, "h");
    assert!(res.ok, "hello failed: {res:?}");
    assert_eq!(
        res.data.unwrap(),
        json!({"proto": 2, "build": env!("CARGO_PKG_VERSION")})
    );

    let create =
        serde_json::to_string(&Frame::Req(ReqFrame::new("c1", &fake_create()).unwrap())).unwrap();
    send_text(&mut ws, create).await;
    let res = next_res(&mut ws).await;
    assert_eq!(res.id, "c1");
    assert!(res.ok, "create failed: {res:?}");
    assert_eq!(res.data.unwrap(), json!({"session": "s1"}));

    // The whole stream follows from seq 1, with no separate attach.
    let mut types = Vec::new();
    let mut next_seq = 1;
    loop {
        let Frame::Event(event) = next_frame(&mut ws).await else {
            panic!("expected an event frame");
        };
        assert_eq!(event.sid, "s1");
        assert_eq!(event.seq, next_seq);
        next_seq += 1;
        let completed =
            event.r#type == "session.state" && event.data["state"] == json!("completed");
        types.push(event.r#type);
        if completed {
            break;
        }
    }
    assert!(types.iter().any(|t| t == "agent.started"), "{types:?}");
    assert!(types.iter().any(|t| t == "session.result"), "{types:?}");
}

#[tokio::test]
async fn every_auth_failure_class_gets_one_uniform_denial_and_the_close() {
    let d = daemon().await;
    let minted = mint_key(&d, &["read"]).await;
    revoke_key(&d, &minted.key.id).await;

    let unknown = denied_hello(d.addr, Some(&format!("ctx_{}", "0".repeat(64)))).await;
    let revoked = denied_hello(d.addr, Some(&minted.token)).await;
    let malformed = denied_hello(d.addr, Some("not-a-token")).await;
    let missing = denied_hello(d.addr, None).await;

    // One shape for every class: nothing on the wire distinguishes an
    // unknown key from a revoked or malformed or absent one.
    assert_eq!(unknown, revoked);
    assert_eq!(unknown, malformed);
    assert_eq!(unknown, missing);
    let res: ResFrame = serde_json::from_str(&unknown).unwrap();
    assert!(!res.ok);
    let error = res.error.unwrap();
    assert_eq!(error.code, ErrorCode::Denied);
    assert_eq!(error.message, "authentication failed");

    // The unix socket keeps host authority without a key...
    let mut c = common_wire::connect(&d.socket).await;
    common_wire::hello(&mut c, WAIT).await;
    // ...and denies a bad key with the same uniform reply, then closes.
    let mut c = common_wire::connect(&d.socket).await;
    let hello = Request::Hello(Hello {
        proto: vec![2],
        key: Some(minted.token.clone()),
        caps: Vec::new(),
    });
    common_wire::send_req(&mut c, "h", &hello).await;
    let res = common_wire::next_res(&mut c, WAIT).await;
    assert!(!res.ok);
    assert_eq!(res.error.unwrap().code, ErrorCode::Denied);
    let item = timeout(WAIT, c.next()).await.expect("timed out");
    assert!(item.is_none(), "expected EOF, got {item:?}");
}

#[tokio::test]
async fn the_ws_hello_reply_matches_the_unix_transports_bytes() {
    let d = daemon().await;
    let minted = mint_key(&d, &["read"]).await;

    let mut ws = ws_connect(d.addr).await;
    send_text(&mut ws, hello_text("h", Some(&minted.token))).await;
    let ws_reply = next_text(&mut ws).await.expect("no ws reply");

    let stream = UnixStream::connect(&d.socket).await.unwrap();
    let (read, mut write) = stream.into_split();
    let mut line = hello_text("h", Some(&minted.token));
    line.push('\n');
    write.write_all(line.as_bytes()).await.unwrap();
    let mut unix_reply = String::new();
    timeout(WAIT, BufReader::new(read).read_line(&mut unix_reply))
        .await
        .expect("timed out")
        .unwrap();

    assert_eq!(ws_reply, unix_reply.trim_end_matches('\n'));
}

#[tokio::test]
async fn a_sixth_failure_from_one_address_holds_the_reply() {
    let d = daemon().await;
    let wrong = format!("ctx_{}", "0".repeat(64));

    for _ in 0..5 {
        denied_hello(d.addr, Some(&wrong)).await;
    }
    // The sixth consecutive failure is held min(2^(6-5), 60) = 2 s
    // before its denied close.
    let started = Instant::now();
    denied_hello(d.addr, Some(&wrong)).await;
    let elapsed = started.elapsed();
    assert!(
        elapsed >= Duration::from_millis(1500),
        "sixth reply was not held: {elapsed:?}"
    );
}

#[tokio::test]
async fn a_non_loopback_bind_requires_the_external_opt_in() {
    let dir = TempDir::new().unwrap();
    let store = Arc::new(ctx::store::FsStore::open(dir.path()).unwrap());
    let server = Server::new(store as Arc<dyn ctx::store::Store>);

    // Refused at startup, naming the bind and the flag.
    let refused = server
        .bind_ws(WsConfig {
            bind: "0.0.0.0:0".to_owned(),
            external: false,
            trust_forwarded: false,
        })
        .await;
    let Err(e) = refused else {
        panic!("non-loopback bind without the opt-in was accepted");
    };
    assert!(matches!(e, ServeError::WsExternal { .. }));
    let message = e.to_string();
    assert!(message.contains("0.0.0.0:0"), "{message}");
    assert!(message.contains("ws_external"), "{message}");

    // With the opt-in the same bind starts and serves.
    let listener = server
        .bind_ws(WsConfig {
            bind: "0.0.0.0:0".to_owned(),
            external: true,
            trust_forwarded: false,
        })
        .await
        .unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(listener.run());
    let addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
    // A store-only server holds no keys, so the reachable proof is the
    // uniform denial arriving over the accepted connection.
    let denied = denied_hello(addr, Some(&format!("ctx_{}", "1".repeat(64)))).await;
    let res: ResFrame = serde_json::from_str(&denied).unwrap();
    assert_eq!(res.error.unwrap().code, ErrorCode::Denied);
}

#[tokio::test]
async fn revoking_a_key_drops_its_live_connections() {
    let d = daemon().await;
    let minted = mint_key(&d, &["sessions", "read"]).await;

    let mut ws = ws_connect(d.addr).await;
    send_text(&mut ws, hello_text("h", Some(&minted.token))).await;
    assert!(next_res(&mut ws).await.ok);

    revoke_key(&d, &minted.key.id).await;
    assert_closed(&mut ws).await;
}

#[tokio::test]
async fn an_admin_key_runs_the_key_lifecycle_over_ws() {
    let d = daemon().await;
    let admin = mint_key(&d, &["admin"]).await;
    let mut adm = keyed_ws(d.addr, &admin.token).await;

    // The admin connection mints a tenant key; the token rides this
    // response.
    let res = request(
        &mut adm,
        "mint",
        &Request::KeyCreate(KeyCreate {
            name: Some("tenant".to_owned()),
            scopes: vec!["sessions".to_owned(), "read".to_owned()],
            profile: Some("default".to_owned()),
        }),
    )
    .await;
    assert!(res.ok, "keyed key.create failed: {res:?}");
    let tenant: KeyCreateOk = serde_json::from_value(res.data.unwrap()).unwrap();
    assert!(tenant.token.starts_with("ctx_"));

    // The minted token authenticates and works within its scopes...
    let mut ten = keyed_ws(d.addr, &tenant.token).await;
    let res = request(&mut ten, "c1", &fake_create()).await;
    assert!(res.ok, "tenant create failed: {res:?}");
    let sid = res.data.unwrap()["session"].as_str().unwrap().to_owned();
    wait_completed(&mut ten, &sid).await;

    // ...and key management stays outside them.
    let res = request(&mut ten, "kl", &Request::KeyList(KeyList {})).await;
    assert_eq!(res.error.unwrap().code, ErrorCode::Denied);

    // The admin lists both keys, ordered by created then id, with no
    // token anywhere in the response.
    let res = request(&mut adm, "list", &Request::KeyList(KeyList {})).await;
    assert!(res.ok, "keyed key.list failed: {res:?}");
    let raw = res.data.unwrap();
    assert!(
        !serde_json::to_string(&raw).unwrap().contains(&tenant.token),
        "list echoed the token"
    );
    let listed: KeyListOk = serde_json::from_value(raw).unwrap();
    let ids: Vec<&str> = listed.keys.iter().map(|k| k.id.as_str()).collect();
    let mut expected = [admin.key.id.as_str(), tenant.key.id.as_str()];
    expected.sort_unstable();
    let mut sorted = ids.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, expected, "both keys listed: {ids:?}");

    // The admin revokes the tenant: its connection drains to the
    // close and its token never authenticates again.
    let res = request(
        &mut adm,
        "rv",
        &Request::KeyRevoke(KeyRevoke {
            key: tenant.key.id.clone(),
        }),
    )
    .await;
    assert!(res.ok, "keyed key.revoke failed: {res:?}");
    while next_text(&mut ten).await.is_some() {}
    let denied = denied_hello(d.addr, Some(&tenant.token)).await;
    let res: ResFrame = serde_json::from_str(&denied).unwrap();
    assert_eq!(res.error.unwrap().code, ErrorCode::Denied);

    // The admin's own connection is untouched and sees the revocation
    // timestamp on the listed row.
    let res = request(&mut adm, "list2", &Request::KeyList(KeyList {})).await;
    assert!(res.ok, "post-revoke key.list failed: {res:?}");
    let listed: KeyListOk = serde_json::from_value(res.data.unwrap()).unwrap();
    let row = listed
        .keys
        .iter()
        .find(|k| k.id == tenant.key.id)
        .expect("revoked rows stay listed");
    assert!(row.revoked.is_some());
}

#[tokio::test]
async fn a_non_admin_key_is_denied_key_management_over_ws() {
    let d = daemon().await;
    let minted = mint_key(&d, &["sessions", "read"]).await;
    let mut ws = keyed_ws(d.addr, &minted.token).await;

    let denied = [
        (
            "mint",
            Request::KeyCreate(KeyCreate {
                name: None,
                scopes: vec!["read".to_owned()],
                profile: None,
            }),
        ),
        ("list", Request::KeyList(KeyList {})),
        (
            "rv",
            Request::KeyRevoke(KeyRevoke {
                key: minted.key.id.clone(),
            }),
        ),
    ];
    for (id, req) in denied {
        let res = request(&mut ws, id, &req).await;
        assert_eq!(res.error.unwrap().code, ErrorCode::Denied, "{id}");
    }

    // The refusals leave the connection and the key intact.
    let res = request(
        &mut ws,
        "ls",
        &Request::SessionList(SessionList { filter: None }),
    )
    .await;
    assert!(res.ok, "session.list failed: {res:?}");
}

#[tokio::test]
async fn a_binary_frame_is_answered_invalid_and_closed() {
    let d = daemon().await;
    let minted = mint_key(&d, &["read"]).await;

    let mut ws = ws_connect(d.addr).await;
    send_text(&mut ws, hello_text("h", Some(&minted.token))).await;
    assert!(next_res(&mut ws).await.ok);

    ws.send(Message::Binary(Bytes::from_static(b"\x00\x01")))
        .await
        .unwrap();
    let res = next_res(&mut ws).await;
    assert_eq!(res.id, "");
    assert_eq!(res.error.unwrap().code, ErrorCode::Invalid);
    assert_closed(&mut ws).await;
}
