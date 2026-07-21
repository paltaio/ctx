//! The WS transport: key authentication on the hello frame, per-message
//! JSON framing in front of the connection core, the auth-failure
//! throttle, the external-bind opt-in, revocation dropping live
//! connections, the admin-scoped key lifecycle, and remote account-add
//! over `account.login`.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use std::os::unix::fs::PermissionsExt;

use ctx::config::Config;
use ctx::engine::fake::{self, FakeEngine};
use ctx::profiles::ProfileKind;
use ctx::remote::AccountOwner;
use ctx::sandbox::SandboxDriver;
use ctx::server::{ServeError, Server, WsConfig};
use ctx::wire::{
    AccountAssign, AccountList, AccountListOk, AccountLogin, AccountLoginOk, ErrorCode, EventFrame,
    Frame, FsEntryKind, FsList, FsListOk, FsRead, FsReadOk, Hello, KeyCreate, KeyCreateOk, KeyList,
    KeyListOk, KeyRevoke, LoginInput, ProfileCreate, ReqFrame, Request, ResFrame, SessionAttach,
    SessionList,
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

/// The code the fake engine's login flow accepts.
const LOGIN_CODE: &str = "FAKE-OK";

/// A daemon over a full core with the fake engine and driver, serving
/// both the unix socket and a loopback WS listener.
struct Daemon {
    dir: TempDir,
    socket: PathBuf,
    addr: SocketAddr,
    _unix: JoinHandle<Result<(), ServeError>>,
    _ws: JoinHandle<Result<(), ServeError>>,
}

impl Daemon {
    fn state_dir(&self) -> PathBuf {
        self.dir.path().join("state")
    }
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
        .engine(Arc::new(
            FakeEngine::new(FAST_SCRIPT).with_login_code(LOGIN_CODE),
        ))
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
        dir,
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

/// Mints a key over the host-authority unix socket, bound to profile
/// `default`.
async fn mint_key(d: &Daemon, scopes: &[&str]) -> KeyCreateOk {
    mint_key_for(d, scopes, Some("default")).await
}

/// Mints a key over the host-authority unix socket, bound to the given
/// profile.
async fn mint_key_for(d: &Daemon, scopes: &[&str], profile: Option<&str>) -> KeyCreateOk {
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

/// The next event frame on the connection.
async fn next_event(ws: &mut WsClient) -> EventFrame {
    match next_frame(ws).await {
        Frame::Event(event) => event,
        other => panic!("expected an event frame, got {other:?}"),
    }
}

/// Sends one request and returns its response, recording the raw text
/// of every frame received, interleaved events included.
async fn request_capturing(
    ws: &mut WsClient,
    id: &str,
    req: &Request,
    transcript: &mut Vec<String>,
) -> ResFrame {
    send_text(
        ws,
        serde_json::to_string(&Frame::Req(ReqFrame::new(id, req).unwrap())).unwrap(),
    )
    .await;
    loop {
        let text = next_text(ws).await.expect("connection closed");
        let frame: Frame = serde_json::from_str(&text).unwrap();
        transcript.push(text);
        match frame {
            Frame::Res(res) => {
                assert_eq!(res.id, id);
                return res;
            }
            Frame::Event(_) => {}
            Frame::Req(other) => panic!("unexpected req frame {other:?}"),
        }
    }
}

/// The next event frame, its raw text recorded.
async fn next_event_capturing(ws: &mut WsClient, transcript: &mut Vec<String>) -> EventFrame {
    let text = next_text(ws).await.expect("connection closed");
    let frame: Frame = serde_json::from_str(&text).unwrap();
    transcript.push(text);
    match frame {
        Frame::Event(event) => event,
        other => panic!("expected an event frame, got {other:?}"),
    }
}

/// Drives one `account.login` api-key flow to its done event, returning
/// the landed account name.
async fn run_api_key_flow(
    ws: &mut WsClient,
    id: &str,
    account: Option<&str>,
    value: &str,
) -> String {
    let res = request(
        ws,
        id,
        &Request::AccountLogin(AccountLogin {
            engine: "fake".into(),
            method: "api_key".into(),
            account: account.map(str::to_owned),
            owner: None,
        }),
    )
    .await;
    assert!(res.ok, "account.login failed: {res:?}");
    let ok: AccountLoginOk = serde_json::from_value(res.data.unwrap()).unwrap();
    let prompt = next_event(ws).await;
    assert_eq!(prompt.r#type, "login.prompt");
    let res = request(
        ws,
        &format!("{id}-in"),
        &Request::LoginInput(LoginInput {
            login_id: ok.login.clone(),
            value: value.into(),
        }),
    )
    .await;
    assert!(res.ok, "login.input failed: {res:?}");
    let done = next_event(ws).await;
    assert_eq!(done.r#type, "login.done");
    assert_eq!(done.data["ok"], json!(true), "{done:?}");
    ok.account
}

/// One `account.list` over the connection.
async fn account_list(ws: &mut WsClient, id: &str) -> AccountListOk {
    let res = request(ws, id, &Request::AccountList(AccountList {})).await;
    assert!(res.ok, "account.list failed: {res:?}");
    serde_json::from_value(res.data.unwrap()).unwrap()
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

/// Asserts an api-key value reached exactly the 0600 env sidecar:
/// present there under the fake engine's declared key, absent from
/// every captured frame and from the registry file.
fn assert_secret_write_only(d: &Daemon, account: &str, secret: &str, transcript: &[String]) {
    let env_path = d
        .state_dir()
        .join("profiles")
        .join("fake")
        .join(format!("{account}.env.json"));
    let env_raw = std::fs::read_to_string(&env_path).unwrap();
    assert!(env_raw.contains(secret));
    assert!(env_raw.contains(fake::API_KEY_ENV));
    let mode = std::fs::metadata(&env_path).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o600);
    for text in transcript {
        assert!(!text.contains(secret), "a frame leaked the key: {text}");
    }
    let remote = std::fs::read_to_string(d.state_dir().join("remote.json")).unwrap();
    assert!(!remote.contains(secret), "remote.json leaked the key");
}

#[tokio::test]
async fn an_api_key_login_lands_a_private_env_account_over_ws() {
    const SECRET: &str = "sk-test-9f8e7d6c5b4a";
    let d = daemon().await;
    let minted = mint_key_for(&d, &["accounts"], Some("tenant")).await;
    let mut ws = keyed_ws(d.addr, &minted.token).await;
    let mut transcript = Vec::new();

    // The flow opens and the minted account name comes back.
    let res = request_capturing(
        &mut ws,
        "al",
        &Request::AccountLogin(AccountLogin {
            engine: "fake".into(),
            method: "api_key".into(),
            account: None,
            owner: None,
        }),
        &mut transcript,
    )
    .await;
    assert!(res.ok, "account.login failed: {res:?}");
    let ok: AccountLoginOk = serde_json::from_value(res.data.unwrap()).unwrap();
    assert_eq!(ok.engine, "fake");
    let suffix = ok.account.strip_prefix("fake-").expect("minted prefix");
    assert_eq!(suffix.len(), 6);
    assert!(
        suffix
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
        "{}",
        ok.account
    );

    // One prompt asking for the key, on this connection, sid = the flow
    // id, per-flow seq from 1.
    let prompt = next_event_capturing(&mut ws, &mut transcript).await;
    assert_eq!(prompt.sid, ok.login);
    assert_eq!(prompt.seq, 1);
    assert_eq!(prompt.r#type, "login.prompt");
    assert_eq!(prompt.data["engine"], json!("fake"));
    assert_eq!(prompt.data["profile"], json!(ok.account));
    let instructions = prompt.data["instructions"].as_str().unwrap();
    assert!(instructions.contains(fake::API_KEY_ENV), "{instructions}");

    // Another connection's login.input answers not_found: the flow
    // belongs to the connection that opened it.
    let stranger_key = mint_key_for(&d, &["accounts"], Some("tenant")).await;
    let mut stranger = keyed_ws(d.addr, &stranger_key.token).await;
    let res = request(
        &mut stranger,
        "sin",
        &Request::LoginInput(LoginInput {
            login_id: ok.login.clone(),
            value: SECRET.into(),
        }),
    )
    .await;
    assert_eq!(res.error.unwrap().code, ErrorCode::NotFound);

    // The opener pastes the key and the flow closes ok.
    let res = request_capturing(
        &mut ws,
        "in",
        &Request::LoginInput(LoginInput {
            login_id: ok.login.clone(),
            value: SECRET.into(),
        }),
        &mut transcript,
    )
    .await;
    assert!(res.ok, "login.input failed: {res:?}");
    let done = next_event_capturing(&mut ws, &mut transcript).await;
    assert_eq!(done.sid, ok.login);
    assert_eq!(done.seq, 2);
    assert_eq!(done.r#type, "login.done");
    assert_eq!(done.data["ok"], json!(true), "{done:?}");

    // The account is private to the key's profile, env kind, and bound
    // as the profile's account for the engine.
    let listed = account_list(&mut ws, "ls").await;
    let entry = listed
        .accounts
        .iter()
        .find(|a| a.name == ok.account)
        .expect("landed account listed");
    assert_eq!(entry.owner, AccountOwner::Profile("tenant".to_owned()));
    assert_eq!(entry.kind, Some(ProfileKind::Env));
    assert_eq!(
        listed.profiles.get("tenant"),
        Some(&[("fake".to_owned(), ok.account.clone())].into())
    );

    // The value reached the 0600 env sidecar and nothing else: no
    // frame of the flow and not the registry file.
    assert_secret_write_only(&d, &ok.account, SECRET, &transcript);

    // session.attach on the flow id stays not_found: flows are never
    // persisted as sessions.
    let mut host = common_wire::connect(&d.socket).await;
    common_wire::hello(&mut host, WAIT).await;
    common_wire::send_req(
        &mut host,
        "at",
        &Request::SessionAttach(SessionAttach {
            session: ok.login.clone(),
            after_seq: 0,
        }),
    )
    .await;
    let res = common_wire::next_res(&mut host, WAIT).await;
    assert_eq!(res.error.unwrap().code, ErrorCode::NotFound);
}

#[tokio::test]
async fn scoped_account_logins_reject_owner_and_need_a_profile_binding() {
    let d = daemon().await;
    let minted = mint_key_for(&d, &["accounts"], Some("tenant")).await;
    let mut ws = keyed_ws(d.addr, &minted.token).await;

    // Any owner is refused under the accounts scope, the key's own
    // profile included.
    for (id, owner) in [
        ("pool", AccountOwner::Pool),
        ("own", AccountOwner::Profile("tenant".to_owned())),
    ] {
        let res = request(
            &mut ws,
            id,
            &Request::AccountLogin(AccountLogin {
                engine: "fake".into(),
                method: "api_key".into(),
                account: None,
                owner: Some(owner),
            }),
        )
        .await;
        let e = res.error.unwrap();
        assert_eq!(e.code, ErrorCode::Invalid, "{id}");
        assert!(e.message.contains("owner"), "{id}: {e:?}");
    }

    // A key with no profile binding cannot add accounts.
    let unbound = mint_key_for(&d, &["accounts"], None).await;
    let mut u = keyed_ws(d.addr, &unbound.token).await;
    let res = request(
        &mut u,
        "nb",
        &Request::AccountLogin(AccountLogin {
            engine: "fake".into(),
            method: "api_key".into(),
            account: None,
            owner: None,
        }),
    )
    .await;
    let e = res.error.unwrap();
    assert_eq!(e.code, ErrorCode::Invalid);
    assert!(e.message.contains("profile binding"), "{e:?}");

    // account.login sits outside the sessions scope.
    let sessions = mint_key_for(&d, &["sessions"], Some("default")).await;
    let mut s = keyed_ws(d.addr, &sessions.token).await;
    let res = request(
        &mut s,
        "sc",
        &Request::AccountLogin(AccountLogin {
            engine: "fake".into(),
            method: "api_key".into(),
            account: None,
            owner: None,
        }),
    )
    .await;
    assert_eq!(res.error.unwrap().code, ErrorCode::Denied);
}

#[tokio::test]
async fn account_logins_mint_unique_names_and_relogin_replaces_in_place() {
    let d = daemon().await;
    let minted = mint_key_for(&d, &["accounts"], Some("tenant")).await;
    let mut ws = keyed_ws(d.addr, &minted.token).await;

    let first = run_api_key_flow(&mut ws, "a1", None, "secret-one").await;
    let second = run_api_key_flow(&mut ws, "a2", None, "secret-two").await;
    assert_ne!(first, second, "minted names are unique within the engine");

    // Re-login naming the first account lands in place: no third
    // account appears, the stored value is replaced, and the binding
    // follows the latest login.
    let again = run_api_key_flow(&mut ws, "a3", Some(&first), "secret-three").await;
    assert_eq!(again, first);
    let listed = account_list(&mut ws, "ls").await;
    let mut names: Vec<&str> = listed.accounts.iter().map(|a| a.name.as_str()).collect();
    names.sort_unstable();
    let mut expected = [first.as_str(), second.as_str()];
    expected.sort_unstable();
    assert_eq!(names, expected);
    assert_eq!(
        listed.profiles.get("tenant"),
        Some(&[("fake".to_owned(), first.clone())].into())
    );
    let env_raw = std::fs::read_to_string(
        d.state_dir()
            .join("profiles")
            .join("fake")
            .join(format!("{first}.env.json")),
    )
    .unwrap();
    assert!(env_raw.contains("secret-three"));
    assert!(!env_raw.contains("secret-one"));

    // Naming an account outside the owner answers exactly as a missing
    // one: the pool's `default` account and a ghost read the same.
    for (id, name) in [("fo", "default"), ("nx", "ghost")] {
        let res = request(
            &mut ws,
            id,
            &Request::AccountLogin(AccountLogin {
                engine: "fake".into(),
                method: "api_key".into(),
                account: Some(name.to_owned()),
                owner: None,
            }),
        )
        .await;
        let e = res.error.unwrap();
        assert_eq!(e.code, ErrorCode::Invalid, "{id}");
        assert!(e.message.contains("no account"), "{id}: {e:?}");
    }
}

/// Drives one `account.login` oauth flow through the fake engine's
/// prompt and code to its done event, returning the ok payload.
async fn run_oauth_flow(
    ws: &mut WsClient,
    id: &str,
    owner: Option<AccountOwner>,
) -> AccountLoginOk {
    let res = request(
        ws,
        id,
        &Request::AccountLogin(AccountLogin {
            engine: "fake".into(),
            method: "oauth".into(),
            account: None,
            owner,
        }),
    )
    .await;
    assert!(res.ok, "account.login failed: {res:?}");
    let ok: AccountLoginOk = serde_json::from_value(res.data.unwrap()).unwrap();
    let prompt = next_event(ws).await;
    assert_eq!(prompt.r#type, "login.prompt");
    assert_eq!(prompt.data["url"], json!(fake::LOGIN_URL));
    let res = request(
        ws,
        &format!("{id}-in"),
        &Request::LoginInput(LoginInput {
            login_id: ok.login.clone(),
            value: LOGIN_CODE.into(),
        }),
    )
    .await;
    assert!(res.ok, "login.input failed: {res:?}");
    let done = next_event(ws).await;
    assert_eq!(done.r#type, "login.done");
    assert_eq!(done.data["ok"], json!(true), "{done:?}");
    ok
}

/// One host-authority `account.list` over the unix socket.
async fn host_account_list(d: &Daemon, id: &str) -> AccountListOk {
    let mut host = common_wire::connect(&d.socket).await;
    common_wire::hello(&mut host, WAIT).await;
    common_wire::send_req(&mut host, id, &Request::AccountList(AccountList {})).await;
    let res = common_wire::next_res(&mut host, WAIT).await;
    assert!(res.ok, "account.list failed: {res:?}");
    serde_json::from_value(res.data.unwrap()).unwrap()
}

#[tokio::test]
async fn an_oauth_account_login_lands_artifacts_ownership_and_binding() {
    let d = daemon().await;
    let admin = mint_key_for(&d, &["admin"], None).await;
    let mut adm = keyed_ws(d.addr, &admin.token).await;

    // An admin add into a named profile runs the engine's own login
    // flow against the target account directory.
    let ok = run_oauth_flow(
        &mut adm,
        "al",
        Some(AccountOwner::Profile("tenant".to_owned())),
    )
    .await;

    // The credential artifact landed under the account's directory,
    // and the registry holds the ownership row and binding.
    assert!(
        d.state_dir()
            .join("profiles")
            .join("fake")
            .join(&ok.account)
            .join(fake::CREDENTIALS_FILE)
            .exists()
    );
    let listed = host_account_list(&d, "ls").await;
    let entry = listed
        .accounts
        .iter()
        .find(|a| a.name == ok.account)
        .expect("landed account listed");
    assert_eq!(entry.owner, AccountOwner::Profile("tenant".to_owned()));
    assert_eq!(entry.kind, Some(ProfileKind::Oauth));
    assert_eq!(
        listed.profiles.get("tenant"),
        Some(&[("fake".to_owned(), ok.account.clone())].into())
    );
}

#[tokio::test]
async fn a_pool_account_login_lands_an_unbound_pool_account() {
    let d = daemon().await;
    let admin = mint_key_for(&d, &["admin"], None).await;
    let mut adm = keyed_ws(d.addr, &admin.token).await;

    // The default owner is the pool; the landed account binds no
    // profile.
    let pool = run_oauth_flow(&mut adm, "pl", None).await;
    let listed = host_account_list(&d, "ls").await;
    let entry = listed
        .accounts
        .iter()
        .find(|a| a.name == pool.account)
        .expect("pool account listed");
    assert_eq!(entry.owner, AccountOwner::Pool);
    assert!(
        !listed
            .profiles
            .values()
            .any(|bindings| bindings.values().any(|bound| bound == &pool.account)),
        "{listed:?}"
    );
}

/// Decodes standard base64 independently of the server's encoder.
fn debase64(data: &str) -> Vec<u8> {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let value = |c: u8| {
        u8::try_from(
            ALPHABET
                .iter()
                .position(|&a| a == c)
                .expect("a base64 character"),
        )
        .unwrap()
    };
    let mut out = Vec::new();
    for chunk in data.as_bytes().chunks(4) {
        let [first, second, third, fourth] = chunk else {
            panic!("base64 length is a multiple of four");
        };
        let mut group = (u32::from(value(*first)) << 18) | (u32::from(value(*second)) << 12);
        if *third != b'=' {
            group |= u32::from(value(*third)) << 6;
        }
        if *fourth != b'=' {
            group |= u32::from(value(*fourth));
        }
        out.push(u8::try_from((group >> 16) & 255).unwrap());
        if *third != b'=' {
            out.push(u8::try_from((group >> 8) & 255).unwrap());
        }
        if *fourth != b'=' {
            out.push(u8::try_from(group & 255).unwrap());
        }
    }
    out
}

fn fs_list(session: &str, path: Option<&str>) -> Request {
    Request::FsList(FsList {
        session: session.to_owned(),
        path: path.map(str::to_owned),
    })
}

fn fs_read(session: &str, path: &str, offset: Option<u64>, len: Option<u64>) -> Request {
    Request::FsRead(FsRead {
        session: session.to_owned(),
        path: path.to_owned(),
        offset,
        len,
    })
}

/// The handshake a browser WebSocket client can perform: no headers
/// beyond the upgrade's own, the key riding the first text frame. A
/// valid key completes hello and serves a request; a bad key gets the
/// uniform denial and the close.
#[tokio::test]
async fn a_browser_shaped_handshake_completes_hello_and_a_request() {
    let d = daemon().await;
    let minted = mint_key(&d, &["sessions", "read"]).await;

    let mut ws = ws_connect(d.addr).await;
    send_text(&mut ws, hello_text("h", Some(&minted.token))).await;
    let res = next_res(&mut ws).await;
    assert_eq!(res.id, "h");
    assert!(res.ok, "hello failed: {res:?}");

    let res = request(
        &mut ws,
        "ls",
        &Request::SessionList(SessionList { filter: None }),
    )
    .await;
    assert!(res.ok, "session.list failed: {res:?}");

    let denied = denied_hello(d.addr, Some(&format!("ctx_{}", "f".repeat(64)))).await;
    let res: ResFrame = serde_json::from_str(&denied).unwrap();
    assert!(!res.ok);
    let error = res.error.unwrap();
    assert_eq!(error.code, ErrorCode::Denied);
    assert_eq!(error.message, "authentication failed");
}

/// The keyed workspace read surface end to end: a session's owner lists
/// its workspace and downloads a file over repeated `fs.read` windows,
/// byte-identical.
#[tokio::test]
async fn fs_list_and_windowed_fs_read_serve_a_session_workspace() {
    let d = daemon().await;
    let minted = mint_key(&d, &["sessions", "read"]).await;
    let mut ws = keyed_ws(d.addr, &minted.token).await;

    let res = request(&mut ws, "c1", &fake_create()).await;
    assert!(res.ok, "create failed: {res:?}");
    let sid = res.data.unwrap()["session"].as_str().unwrap().to_owned();
    wait_completed(&mut ws, &sid).await;

    let workspace = d.state_dir().join("sessions").join(&sid).join("workspace");
    let blob: Vec<u8> = (0..1500u32)
        .map(|n| u8::try_from(n % 251).unwrap())
        .collect();
    std::fs::create_dir(workspace.join("sub")).unwrap();
    std::fs::write(workspace.join("sub/inner.md"), b"# inner").unwrap();
    std::fs::write(workspace.join("blob.bin"), &blob).unwrap();

    // The root listing: entries ordered by name, kinds and sizes as on
    // disk, mtimes RFC 3339.
    let res = request(&mut ws, "l1", &fs_list(&sid, None)).await;
    assert!(res.ok, "fs.list failed: {res:?}");
    let listed: FsListOk = serde_json::from_value(res.data.unwrap()).unwrap();
    let names: Vec<&str> = listed.entries.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(names, ["blob.bin", "sub"]);
    assert_eq!(listed.entries[0].kind, FsEntryKind::File);
    assert_eq!(listed.entries[0].size, 1500);
    assert_eq!(listed.entries[1].kind, FsEntryKind::Dir);
    assert_eq!(listed.entries[1].size, 0);
    assert!(listed.entries[0].mtime.contains('T'), "{listed:?}");

    // One level down.
    let res = request(&mut ws, "l2", &fs_list(&sid, Some("sub"))).await;
    let listed: FsListOk = serde_json::from_value(res.data.unwrap()).unwrap();
    assert_eq!(listed.entries.len(), 1);
    assert_eq!(listed.entries[0].name, "inner.md");

    // A download is repeated windows until eof; the bytes round-trip.
    let mut collected = Vec::new();
    let mut offset = 0;
    loop {
        let res = request(
            &mut ws,
            &format!("r{offset}"),
            &fs_read(&sid, "blob.bin", Some(offset), Some(512)),
        )
        .await;
        assert!(res.ok, "fs.read failed: {res:?}");
        let window: FsReadOk = serde_json::from_value(res.data.unwrap()).unwrap();
        assert_eq!(window.size, 1500);
        let bytes = debase64(&window.data);
        offset += u64::try_from(bytes.len()).unwrap();
        collected.extend(bytes);
        if window.eof {
            break;
        }
    }
    assert_eq!(collected, blob, "windowed read round-trips the bytes");

    // An offset at or past the end reads empty with eof.
    let res = request(&mut ws, "re", &fs_read(&sid, "blob.bin", Some(9000), None)).await;
    let window: FsReadOk = serde_json::from_value(res.data.unwrap()).unwrap();
    assert_eq!(window.data, "");
    assert!(window.eof);
}

/// Workspace reads hold the path and visibility lines: traversal and
/// escaping symlinks answer invalid, and another tenant's key reads the
/// session as missing.
#[tokio::test]
async fn fs_requests_refuse_traversal_and_foreign_sessions() {
    let d = daemon().await;
    let minted = mint_key(&d, &["sessions", "read"]).await;
    let mut ws = keyed_ws(d.addr, &minted.token).await;

    let res = request(&mut ws, "c1", &fake_create()).await;
    assert!(res.ok, "create failed: {res:?}");
    let sid = res.data.unwrap()["session"].as_str().unwrap().to_owned();
    wait_completed(&mut ws, &sid).await;

    let workspace = d.state_dir().join("sessions").join(&sid).join("workspace");
    std::fs::write(workspace.join("a.txt"), b"alpha").unwrap();
    std::fs::write(d.state_dir().join("secret.txt"), b"top secret").unwrap();
    std::os::unix::fs::symlink(d.state_dir().join("secret.txt"), workspace.join("leak")).unwrap();

    for (id, req) in [
        ("t1", fs_list(&sid, Some("../"))),
        ("t2", fs_list(&sid, Some("/etc"))),
        ("t3", fs_read(&sid, "../secret.txt", None, None)),
        ("t4", fs_read(&sid, "a/../a.txt", None, None)),
        ("t5", fs_read(&sid, "leak", None, None)),
    ] {
        let res = request(&mut ws, id, &req).await;
        let error = res.error.unwrap();
        assert_eq!(error.code, ErrorCode::Invalid, "{id}");
        assert!(!error.message.contains("secret"), "{id}: {error:?}");
    }

    // A missing path is not_found, not an error class that leaks shape.
    let res = request(&mut ws, "nf", &fs_read(&sid, "ghost.txt", None, None)).await;
    assert_eq!(res.error.unwrap().code, ErrorCode::NotFound);

    // Another tenant's key gets exactly the missing-session answer; an
    // admin key sees the session.
    let foreign = mint_key(&d, &["sessions", "read"]).await;
    let mut other = keyed_ws(d.addr, &foreign.token).await;
    let res = request(&mut other, "f1", &fs_list(&sid, None)).await;
    assert_eq!(res.error.unwrap().code, ErrorCode::NotFound);

    let admin = mint_key(&d, &["admin"]).await;
    let mut adm = keyed_ws(d.addr, &admin.token).await;
    let res = request(&mut adm, "a1", &fs_read(&sid, "a.txt", None, None)).await;
    assert!(res.ok, "admin fs.read failed: {res:?}");
    let window: FsReadOk = serde_json::from_value(res.data.unwrap()).unwrap();
    assert_eq!(debase64(&window.data), b"alpha");
    assert!(window.eof);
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
