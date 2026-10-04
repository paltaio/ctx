//! Scope enforcement, per-key session ownership and visibility, and the
//! session-capacity ceiling, exercised over keyed unix-socket
//! connections against a full core with the fake engine.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use ctx::config::Config;
use ctx::engine::fake::FakeEngine;
use ctx::sandbox::SandboxDriver;
use ctx::server::{ServeError, Server};
use ctx::wire::{
    AccountAssign, EngineLogin, EngineLoginOk, EngineStatus, ErrorCode, Frame, Hello, KeyCreate,
    KeyCreateOk, KeyRevoke, LoginCancel, LoginInput, Policies, ProfileCreate, RateLimitAction,
    RateLimitPolicy, Request, ResFrame, SessionAttach, SessionKill, SessionListOk, SessionSend,
    SessionSetProfile, SessionState, WireError,
};
use ctx::{Ctx, SessionSpec};
use futures_util::StreamExt;
use serde_json::json;
use tempfile::TempDir;
use tokio::net::UnixStream;
use tokio::task::JoinHandle;

#[path = "common/driver.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_driver;
#[path = "common/wire.rs"]
mod common_wire;

use common_driver::FakeDriver;
use common_wire::{Client, connect};

const WAIT: Duration = Duration::from_secs(10);

/// One fake turn that finishes immediately.
const FAST_SCRIPT: &str = "{\"final\":\"done\"}\n{\"exit\":\"completed\"}\n";

/// One fake turn that holds its session running well past the test.
const SLOW_SCRIPT: &str = "#sleep 30000\n{\"exit\":\"completed\"}\n";

/// The code the fake engine's login flow accepts.
const LOGIN_CODE: &str = "FAKE-OK";

/// A daemon over a full core with the fake engine and driver, on a unix
/// socket.
struct Daemon {
    _dir: TempDir,
    socket: PathBuf,
    _task: JoinHandle<Result<(), ServeError>>,
}

async fn daemon(script: &str, max_sessions: Option<u32>) -> Daemon {
    let dir = TempDir::new().unwrap();
    let socket = dir.path().join("ctx.sock");
    let ctx = build_ctx(dir.path().join("state"), script).await;
    let server = Server::with_core(&ctx).with_max_sessions(max_sessions);
    let task = {
        let socket = socket.clone();
        tokio::spawn(async move { server.serve_unix(&socket).await })
    };
    wait_for_socket(&socket).await;
    bind_default_account(&socket).await;
    Daemon {
        _dir: dir,
        socket,
        _task: task,
    }
}

/// Materializes the fake engine's `default` account and binds it as
/// profile `default`'s account, so keyed creates resolve.
async fn bind_default_account(socket: &Path) {
    let mut c = host_client(socket).await;
    let res = request(
        &mut c,
        "pc",
        &Request::ProfileCreate(ProfileCreate {
            engine: "fake".into(),
            name: "default".into(),
            kind: None,
        }),
    )
    .await;
    assert!(res.ok, "profile.create failed: {res:?}");
    let res = request(
        &mut c,
        "aa",
        &Request::AccountAssign(AccountAssign {
            profile: "default".into(),
            engine: "fake".into(),
            account: Some("default".into()),
        }),
    )
    .await;
    assert!(res.ok, "account.assign failed: {res:?}");
}

async fn build_ctx(state_dir: PathBuf, script: &str) -> Ctx {
    let config = Config {
        state_dir,
        ..Config::default()
    };
    Ctx::builder()
        .config(config)
        .driver(Arc::new(FakeDriver::new()) as Arc<dyn SandboxDriver>)
        .engine(Arc::new(
            FakeEngine::new(script).with_login_code(LOGIN_CODE),
        ))
        .build()
        .await
        .unwrap()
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

/// A host-authority connection: hello with no key.
async fn host_client(socket: &Path) -> Client<UnixStream> {
    let mut client = connect(socket).await;
    common_wire::hello(&mut client, WAIT).await;
    client
}

/// A keyed connection: hello carrying the token.
async fn keyed_client(socket: &Path, token: &str) -> Client<UnixStream> {
    let mut client = connect(socket).await;
    common_wire::send_req(
        &mut client,
        "h",
        &Request::Hello(Hello {
            proto: vec![3],
            key: Some(token.to_owned()),
            caps: Vec::new(),
        }),
    )
    .await;
    let res = common_wire::next_res(&mut client, WAIT).await;
    assert!(res.ok, "keyed hello failed: {res:?}");
    client
}

/// Sends one request and returns its response, skipping interleaved
/// event frames from streamed sessions.
async fn request(client: &mut Client<UnixStream>, id: &str, req: &Request) -> ResFrame {
    common_wire::send_req(client, id, req).await;
    let mut events = Vec::new();
    let res = common_wire::next_res_collecting(client, &mut events, WAIT).await;
    assert_eq!(res.id, id);
    res
}

/// Mints a key over a host-authority connection.
async fn mint_key(socket: &Path, scopes: &[&str], profile: Option<&str>) -> KeyCreateOk {
    let mut c = host_client(socket).await;
    let res = request(
        &mut c,
        "mint",
        &Request::KeyCreate(KeyCreate {
            name: None,
            scopes: scopes.iter().map(|s| (*s).to_owned()).collect(),
            profile: profile.map(str::to_owned),
        }),
    )
    .await;
    assert!(res.ok, "key.create failed: {res:?}");
    serde_json::from_value(res.data.unwrap()).unwrap()
}

fn create_req(spec: SessionSpec) -> Request {
    Request::SessionCreate(Box::new(spec))
}

/// A keyed create: no profiles map (the key's binding selects them), no
/// workspace, no kit.
fn keyed_create() -> Request {
    create_req(SessionSpec {
        engine: "fake".into(),
        model: Some("fake-1".into()),
        prompt: "do the thing".into(),
        ..SessionSpec::default()
    })
}

/// A host create naming the fake profile explicitly, as local callers do.
fn host_create() -> Request {
    create_req(SessionSpec {
        engine: "fake".into(),
        model: Some("fake-1".into()),
        prompt: "do the thing".into(),
        profiles: [("fake".to_owned(), "default".to_owned())].into(),
        ..SessionSpec::default()
    })
}

fn error(res: &ResFrame) -> &WireError {
    assert!(!res.ok, "expected an error res: {res:?}");
    res.error.as_ref().unwrap()
}

async fn list_sessions(client: &mut Client<UnixStream>, id: &str) -> SessionListOk {
    let res = request(
        client,
        id,
        &Request::SessionList(ctx::wire::SessionList { filter: None }),
    )
    .await;
    assert!(res.ok, "session.list failed: {res:?}");
    serde_json::from_value(res.data.unwrap()).unwrap()
}

/// Creates a session on the connection and returns its id; the creating
/// connection keeps streaming the session's events.
async fn create_session(client: &mut Client<UnixStream>, id: &str, req: &Request) -> String {
    let res = request(client, id, req).await;
    assert!(res.ok, "session.create failed: {res:?}");
    res.data.unwrap()["session"].as_str().unwrap().to_owned()
}

/// Reads the creating connection's stream until the session completes.
async fn wait_completed(client: &mut Client<UnixStream>, sid: &str) {
    loop {
        let Frame::Event(event) = common_wire::next_frame(client, WAIT).await else {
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

#[tokio::test]
async fn a_read_key_lists_but_touches_nothing_else() {
    let d = daemon(FAST_SCRIPT, None).await;
    let minted = mint_key(&d.socket, &["read"], Some("default")).await;
    let mut c = keyed_client(&d.socket, &minted.token).await;

    let listed = list_sessions(&mut c, "list").await;
    assert!(listed.sessions.is_empty());

    let denied = [
        ("create", keyed_create()),
        (
            "send",
            Request::SessionSend(SessionSend {
                session: "s1".into(),
                text: "hi".into(),
                agent: None,
                model: None,
                effort: None,
                engine: None,
                restart: false,
            }),
        ),
        (
            "mint",
            Request::KeyCreate(KeyCreate {
                name: None,
                scopes: vec!["read".into()],
                profile: None,
            }),
        ),
        (
            "status",
            Request::EngineStatus(EngineStatus {
                engine: "fake".into(),
                profile: None,
            }),
        ),
    ];
    for (id, req) in denied {
        let res = request(&mut c, id, &req).await;
        assert_eq!(error(&res).code, ErrorCode::Denied, "{id}: {res:?}");
    }
}

#[tokio::test]
async fn tenants_see_and_reach_exactly_their_own_sessions() {
    let d = daemon(FAST_SCRIPT, None).await;
    let key_a = mint_key(&d.socket, &["sessions"], Some("default")).await;
    let key_b = mint_key(&d.socket, &["sessions"], Some("default")).await;
    let admin = mint_key(&d.socket, &["admin"], None).await;

    let mut a = keyed_client(&d.socket, &key_a.token).await;
    let sid = create_session(&mut a, "c1", &keyed_create()).await;
    wait_completed(&mut a, &sid).await;

    // The owner lists its session; host and admin see it too.
    let listed = list_sessions(&mut a, "la").await;
    assert_eq!(listed.sessions.len(), 1);
    assert_eq!(listed.sessions[0].session, sid);
    let mut host = host_client(&d.socket).await;
    assert_eq!(list_sessions(&mut host, "lh").await.sessions.len(), 1);
    let mut adm = keyed_client(&d.socket, &admin.token).await;
    assert_eq!(list_sessions(&mut adm, "lm").await.sessions.len(), 1);

    // A second tenant sees nothing, and addressing the session answers
    // exactly as a session that does not exist.
    let mut b = keyed_client(&d.socket, &key_b.token).await;
    assert!(list_sessions(&mut b, "lb").await.sessions.is_empty());
    for (id, target) in [("k1", sid.as_str()), ("k2", "s999")] {
        let res = request(
            &mut b,
            id,
            &Request::SessionAttach(SessionAttach {
                session: target.into(),
                after_seq: 0,
            }),
        )
        .await;
        let e = error(&res);
        assert_eq!(e.code, ErrorCode::NotFound);
        assert_eq!(e.message, format!("session {target} not found"));
    }
    let res = request(
        &mut b,
        "send",
        &Request::SessionSend(SessionSend {
            session: sid.clone(),
            text: "hi".into(),
            agent: None,
            model: None,
            effort: None,
            engine: None,
            restart: false,
        }),
    )
    .await;
    assert_eq!(error(&res).code, ErrorCode::NotFound);
    let res = request(
        &mut b,
        "kill",
        &Request::SessionKill(SessionKill {
            session: sid.clone(),
        }),
    )
    .await;
    assert_eq!(error(&res).code, ErrorCode::NotFound);

    // The owner attaches, sends, and kills its own.
    let res = request(
        &mut a,
        "at",
        &Request::SessionAttach(SessionAttach {
            session: sid.clone(),
            after_seq: 0,
        }),
    )
    .await;
    assert!(res.ok, "owner attach failed: {res:?}");
    let res = request(
        &mut a,
        "sd",
        &Request::SessionSend(SessionSend {
            session: sid.clone(),
            text: "again".into(),
            agent: None,
            model: None,
            effort: None,
            engine: None,
            restart: false,
        }),
    )
    .await;
    assert!(res.ok, "owner send failed: {res:?}");
    let res = request(
        &mut a,
        "kl",
        &Request::SessionKill(SessionKill {
            session: sid.clone(),
        }),
    )
    .await;
    assert!(res.ok, "owner kill failed: {res:?}");
}

#[tokio::test]
async fn keyed_creates_reject_profiles_workspace_and_kit() {
    let d = daemon(FAST_SCRIPT, None).await;
    let minted = mint_key(&d.socket, &["sessions"], Some("default")).await;
    let mut c = keyed_client(&d.socket, &minted.token).await;

    let with_profiles = SessionSpec {
        profiles: [("fake".to_owned(), "default".to_owned())].into(),
        engine: "fake".into(),
        model: Some("fake-1".into()),
        prompt: "p".into(),
        ..SessionSpec::default()
    };
    let res = request(&mut c, "p", &create_req(with_profiles)).await;
    assert_eq!(error(&res).code, ErrorCode::Invalid);

    let with_workspace = SessionSpec {
        workspace: Some("/tmp".into()),
        engine: "fake".into(),
        model: Some("fake-1".into()),
        prompt: "p".into(),
        ..SessionSpec::default()
    };
    let res = request(&mut c, "w", &create_req(with_workspace)).await;
    assert_eq!(error(&res).code, ErrorCode::Invalid);

    let with_kit = SessionSpec {
        kit: Some("secrets".into()),
        engine: "fake".into(),
        model: Some("fake-1".into()),
        prompt: "p".into(),
        ..SessionSpec::default()
    };
    let res = request(&mut c, "k", &create_req(with_kit)).await;
    assert_eq!(error(&res).code, ErrorCode::Denied);

    let res = request(
        &mut c,
        "sp",
        &Request::SessionSetProfile(SessionSetProfile {
            session: "s1".into(),
            engine: "fake".into(),
            profile: "default".into(),
        }),
    )
    .await;
    assert_eq!(error(&res).code, ErrorCode::Denied);

    // A key with no profile binding cannot create sessions at all.
    let unbound = mint_key(&d.socket, &["sessions"], None).await;
    let mut u = keyed_client(&d.socket, &unbound.token).await;
    let res = request(&mut u, "nb", &keyed_create()).await;
    assert_eq!(error(&res).code, ErrorCode::Invalid);
}

#[tokio::test]
async fn keyed_creates_reject_failover_rate_limit_actions() {
    let d = daemon(FAST_SCRIPT, None).await;
    let minted = mint_key(&d.socket, &["sessions"], Some("default")).await;
    let mut c = keyed_client(&d.socket, &minted.token).await;

    let with_rate_limit = |policy| {
        create_req(SessionSpec {
            engine: "fake".into(),
            model: Some("fake-1".into()),
            prompt: "p".into(),
            policies: Some(Policies {
                rate_limit: Some(policy),
                ..Policies::default()
            }),
            ..SessionSpec::default()
        })
    };

    let all = RateLimitPolicy::All(RateLimitAction::Failover("backup".into()));
    let per_engine = RateLimitPolicy::PerEngine(
        [
            (
                "fake".to_owned(),
                RateLimitAction::Failover("backup".into()),
            ),
            ("other".to_owned(), RateLimitAction::Wait),
        ]
        .into(),
    );
    for (id, policy) in [("fa", all), ("fp", per_engine)] {
        let res = request(&mut c, id, &with_rate_limit(policy)).await;
        assert_eq!(error(&res).code, ErrorCode::Invalid, "{id}: {res:?}");
    }

    // The rejections happen before any session exists.
    let mut host = host_client(&d.socket).await;
    assert!(list_sessions(&mut host, "lh").await.sessions.is_empty());

    // A wait action stays available to keyed creates.
    let sid = create_session(
        &mut c,
        "cw",
        &with_rate_limit(RateLimitPolicy::All(RateLimitAction::Wait)),
    )
    .await;
    wait_completed(&mut c, &sid).await;
}

#[tokio::test]
async fn login_flows_answer_only_their_own_connection() {
    let d = daemon(FAST_SCRIPT, None).await;
    let mut opener = host_client(&d.socket).await;
    let mut stranger = host_client(&d.socket).await;

    let res = request(
        &mut opener,
        "lg",
        &Request::EngineLogin(EngineLogin {
            engine: "fake".into(),
            profile: "default".into(),
            method: "oauth".into(),
        }),
    )
    .await;
    assert!(res.ok, "engine.login failed: {res:?}");
    let flow: EngineLoginOk = serde_json::from_value(res.data.unwrap()).unwrap();
    let login_id = flow.login_id;

    // Another connection, host authority and all, gets not_found: the
    // flow belongs to the connection that opened it.
    let res = request(
        &mut stranger,
        "in",
        &Request::LoginInput(LoginInput {
            login_id: login_id.clone(),
            value: LOGIN_CODE.into(),
        }),
    )
    .await;
    assert_eq!(error(&res).code, ErrorCode::NotFound);
    let res = request(
        &mut stranger,
        "cn",
        &Request::LoginCancel(LoginCancel {
            login_id: login_id.clone(),
        }),
    )
    .await;
    assert_eq!(error(&res).code, ErrorCode::NotFound);

    // The opener feeds the code and the flow completes.
    let res = request(
        &mut opener,
        "ok",
        &Request::LoginInput(LoginInput {
            login_id,
            value: LOGIN_CODE.into(),
        }),
    )
    .await;
    assert!(res.ok, "owner login.input failed: {res:?}");
}

#[tokio::test]
async fn the_capacity_ceiling_denies_at_capacity_and_a_kill_frees_a_slot() {
    let d = daemon(SLOW_SCRIPT, Some(2)).await;
    let minted = mint_key(&d.socket, &["sessions"], Some("default")).await;
    let mut host = host_client(&d.socket).await;

    let s1 = create_session(&mut host, "c1", &host_create()).await;
    create_session(&mut host, "c2", &host_create()).await;

    // The ceiling holds across every transport and owner.
    let mut keyed = keyed_client(&d.socket, &minted.token).await;
    for (client, id) in [(&mut keyed, "k3"), (&mut host, "c3")] {
        let res = request(client, id, &keyed_create()).await;
        let e = error(&res);
        assert_eq!(e.code, ErrorCode::Denied, "{id}: {res:?}");
        assert_eq!(e.reason.as_deref(), Some("at_capacity"), "{id}: {res:?}");
    }

    // A terminal session frees its slot.
    let res = request(
        &mut host,
        "kl",
        &Request::SessionKill(SessionKill { session: s1 }),
    )
    .await;
    assert!(res.ok, "kill failed: {res:?}");
    let res = request(&mut keyed, "k4", &keyed_create()).await;
    assert!(res.ok, "post-kill create failed: {res:?}");
}

#[tokio::test]
async fn revoking_a_key_kills_its_live_sessions() {
    let d = daemon(SLOW_SCRIPT, None).await;
    let minted = mint_key(&d.socket, &["sessions"], Some("default")).await;
    let mut keyed = keyed_client(&d.socket, &minted.token).await;
    let sid = create_session(&mut keyed, "c1", &keyed_create()).await;

    let mut host = host_client(&d.socket).await;
    let res = request(
        &mut host,
        "rv",
        &Request::KeyRevoke(KeyRevoke {
            key: minted.key.id.clone(),
        }),
    )
    .await;
    assert!(res.ok, "key.revoke failed: {res:?}");

    // The revoke response returns after the owned session is dead.
    let listed = list_sessions(&mut host, "ls").await;
    let row = listed
        .sessions
        .iter()
        .find(|s| s.session == sid)
        .expect("revoked tenant's session stays stored");
    assert_eq!(row.state, SessionState::Killed);
}

#[tokio::test]
async fn revoking_a_key_drops_its_connection_and_kills_its_session() {
    let d = daemon(SLOW_SCRIPT, None).await;
    let minted = mint_key(&d.socket, &["sessions"], Some("default")).await;

    // The tenant creates and attaches on one live keyed connection.
    let mut keyed = keyed_client(&d.socket, &minted.token).await;
    let sid = create_session(&mut keyed, "c1", &keyed_create()).await;
    let res = request(
        &mut keyed,
        "at",
        &Request::SessionAttach(SessionAttach {
            session: sid.clone(),
            after_seq: 0,
        }),
    )
    .await;
    assert!(res.ok, "attach failed: {res:?}");
    // The connection streams the live session.
    let Frame::Event(event) = common_wire::next_frame(&mut keyed, WAIT).await else {
        panic!("expected an event frame");
    };
    assert_eq!(event.sid, sid);

    // A host connection revokes the key and the revoke answers ok.
    let mut host = host_client(&d.socket).await;
    let res = request(
        &mut host,
        "rv",
        &Request::KeyRevoke(KeyRevoke {
            key: minted.key.id.clone(),
        }),
    )
    .await;
    assert!(res.ok, "key.revoke failed: {res:?}");

    // The tenant's connection is dropped: its stream drains to EOF.
    while tokio::time::timeout(WAIT, keyed.next())
        .await
        .expect("timed out waiting for the tenant close")
        .is_some()
    {}

    // The session ends killed, seen from the host.
    let listed = list_sessions(&mut host, "ls").await;
    let row = listed
        .sessions
        .iter()
        .find(|s| s.session == sid)
        .expect("revoked tenant's session stays stored");
    assert_eq!(row.state, SessionState::Killed);
}

#[tokio::test]
async fn a_keyed_sessions_owner_survives_a_daemon_restart() {
    let dir = TempDir::new().unwrap();
    let state_dir = dir.path().join("state");
    let (minted, sid) = {
        let socket = dir.path().join("ctx1.sock");
        let ctx = build_ctx(state_dir.clone(), FAST_SCRIPT).await;
        let server = Server::with_core(&ctx);
        let task = {
            let server = server.clone();
            let socket = socket.clone();
            tokio::spawn(async move { server.serve_unix(&socket).await })
        };
        wait_for_socket(&socket).await;
        bind_default_account(&socket).await;
        let minted = mint_key(&socket, &["sessions"], Some("default")).await;
        let mut keyed = keyed_client(&socket, &minted.token).await;
        let sid = create_session(&mut keyed, "c1", &keyed_create()).await;
        wait_completed(&mut keyed, &sid).await;
        server.shutdown();
        task.await.unwrap().unwrap();
        (minted, sid)
    };

    // The owner rides the meta projection on disk.
    let meta =
        std::fs::read_to_string(state_dir.join("sessions").join(&sid).join("meta.json")).unwrap();
    assert!(
        meta.contains(&format!("\"owner\": \"{}\"", minted.key.id)),
        "owner missing from meta.json: {meta}"
    );

    let socket = dir.path().join("ctx2.sock");
    let ctx = build_ctx(state_dir, FAST_SCRIPT).await;
    let server = Server::with_core(&ctx);
    let _task = {
        let socket = socket.clone();
        tokio::spawn(async move { server.serve_unix(&socket).await })
    };
    wait_for_socket(&socket).await;
    let mut keyed = keyed_client(&socket, &minted.token).await;
    let listed = list_sessions(&mut keyed, "ls").await;
    assert_eq!(listed.sessions.len(), 1);
    assert_eq!(listed.sessions[0].session, sid);
}
