#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]

use std::collections::BTreeMap;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use ctx::config::Config;
use ctx::engine::fake::{self, FakeEngine};
use ctx::engine::{AccountInfo, Engine};
use ctx::image::cache::ANTIGRAVITY_PIN;
use ctx::profiles::ProfileKind;
use ctx::sandbox::{SandboxDriver, SandboxId, SandboxInfo, SandboxSpec};
use ctx::server::{ServeError, Server};
use ctx::store::{AgentMeta, FsStore, RetryMeta, SessionMeta, Store};
use ctx::wire::{
    EngineHealth, EngineLogin, EngineLogout, EngineModels, EngineStatus, EngineUsage, ErrorCode,
    Event, EventFrame, Frame, FrameCodec, Hello, ImageBuild, ImageFetch, KitList, Log, LoginCancel,
    LoginInput, ProfileCreate, ProfileDelete, ProfileEnv, ProfileList, ProfileSetEnv,
    QuestionAnswer, ReqFrame, Request, ResFrame, SessionAttach, SessionCreate, SessionDelete,
    SessionDetach, SessionInterrupt, SessionKill, SessionList, SessionRun, SessionSend,
    SessionSetProfile, SessionState, SessionSteer, Shutdown, ToolRegister, ToolResult, ToolSpec,
};
use ctx::{Ctx, SessionSpec};
use futures_util::{SinkExt, StreamExt};
use serde_json::json;
use tempfile::TempDir;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::UnixStream;
use tokio::task::JoinHandle;
use tokio::time::timeout;
use tokio_util::codec::Framed;

#[path = "common/core.rs"]
mod common_core;
#[path = "common/driver.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_driver;
#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
#[path = "common/helper.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_helper;
#[path = "common/http.rs"]
#[expect(dead_code, reason = "this binary uses one origin")]
mod common_http;
#[path = "common/store.rs"]
mod common_store;
#[path = "common/wire.rs"]
mod common_wire;
use common_core::{SLOW_SCRIPT, harness_socket, root_token};
use common_driver::FakeDriver;
use common_fake::write_kit;
use common_helper::{call, request};
use common_store::CreateBare;
use common_wire::{Client, connect, send_req};

const WAIT: Duration = Duration::from_secs(5);
const QUIET: Duration = Duration::from_millis(100);

struct Daemon {
    dir: TempDir,
    socket: PathBuf,
    store: Arc<FsStore>,
    server: Server,
    task: JoinHandle<Result<(), ServeError>>,
}

async fn daemon() -> Daemon {
    let dir = TempDir::new().unwrap();
    let socket = dir.path().join("ctx.sock");
    let store = Arc::new(FsStore::open(dir.path().join("state")).unwrap());
    let server = Server::new(Arc::clone(&store) as Arc<dyn Store>);
    let task = {
        let server = server.clone();
        let socket = socket.clone();
        tokio::spawn(async move { server.serve_unix(&socket).await })
    };
    wait_for_socket(&socket).await;
    Daemon {
        dir,
        socket,
        store,
        server,
        task,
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

async fn next_res<T: AsyncRead + AsyncWrite + Unpin>(client: &mut Client<T>) -> ResFrame {
    common_wire::next_res(client, WAIT).await
}

async fn next_event<T: AsyncRead + AsyncWrite + Unpin>(client: &mut Client<T>) -> EventFrame {
    match next_frame(client).await {
        Frame::Event(event) => event,
        other => panic!("expected an event frame, got {other:?}"),
    }
}

async fn next_frame<T: AsyncRead + AsyncWrite + Unpin>(client: &mut Client<T>) -> Frame {
    common_wire::next_frame(client, WAIT).await
}

async fn assert_closed<T: AsyncRead + AsyncWrite + Unpin>(client: &mut Client<T>) {
    let item = timeout(WAIT, client.next()).await.expect("timed out");
    assert!(item.is_none(), "expected EOF, got {item:?}");
}

async fn assert_quiet<T: AsyncRead + AsyncWrite + Unpin>(client: &mut Client<T>) {
    let item = timeout(QUIET, client.next()).await;
    assert!(item.is_err(), "unexpected frame: {item:?}");
}

async fn hello<T: AsyncRead + AsyncWrite + Unpin>(client: &mut Client<T>) {
    common_wire::hello(client, WAIT).await;
}

fn error_code(res: &ResFrame) -> ErrorCode {
    assert!(!res.ok, "expected an error res: {res:?}");
    res.error.as_ref().unwrap().code
}

fn meta(state: SessionState) -> SessionMeta {
    SessionMeta {
        owner: None,
        lineage: None,
        ending: None,
        config: SessionCreate {
            engine: "claude".into(),
            model: Some("haiku".into()),
            effort: None,
            prompt: "count the machines".into(),
            profiles: BTreeMap::from([("claude".into(), "default".into())]),
            env: BTreeMap::new(),
            workspace: None,
            caps: None,
            policies: None,
            agents: None,
            deltas: None,
            result_schema: None,
            egress_extra: None,
            egress: None,
            system_prompt_extra: None,
            context: None,
            kit: None,
        },
        state,
        applied_seq: 0,
        stop_cause: None,
        agents: BTreeMap::new(),
        pins: BTreeMap::from([("claude".into(), "2.1.201".into())]),
        kit: None,
    }
}

/// A live root agent row on the fake engine, resumable from
/// `engine_session`.
fn fake_root(engine_session: &str) -> AgentMeta {
    AgentMeta {
        parent_id: None,
        engine: "fake".into(),
        model: "fake-1".into(),
        effort: None,
        definition: None,
        tools: None,
        max_turns: None,
        system_prompt_extra: None,
        depth: 0,
        status: None,
        handoff_triggered: false,
        stop_cause: None,
        engine_sessions: BTreeMap::from([("fake".into(), engine_session.into())]),
        engine_marks: BTreeMap::new(),
        turns_used: 0,
        spent_usd: 0.0,
        native: None,
        anchors: Vec::new(),
        usage_baselines: BTreeMap::new(),
        queue: Vec::new(),
        retry: None,
        rate_waited_s: 0,
        rate_backoff: 0,
        overload_waited_s: 0,
        overload_backoff: 0,
        input_turn: None,
        held: 0,
        unanchored: Vec::new(),
        ..AgentMeta::default()
    }
}

fn log_event(message: &str) -> Event {
    Event::Log(Log {
        level: "info".into(),
        message: message.into(),
    })
}

fn seed(store: &FsStore, sid: &str, state: SessionState, events: usize) {
    store.create_bare(sid, &meta(state)).unwrap();
    for i in 1..=events {
        store
            .append_event(sid, &log_event(&format!("event {i}")))
            .unwrap();
    }
}

/// Appends one more event and publishes it through the hub, as the session
/// manager does after a persisted append.
fn publish_next(d: &Daemon, sid: &str, message: &str) -> EventFrame {
    let frame = d.store.append_event(sid, &log_event(message)).unwrap();
    d.server.hub().publish(&frame);
    frame
}

/// One fake turn that finishes immediately.
const FAST_SCRIPT: &str = "{\"final\":\"done\"}\n{\"exit\":\"completed\"}\n";

/// The value the fake engine's login flow accepts.
const LOGIN_CODE: &str = "sesame";

/// A daemon over a full core: fake engine, fake driver, real store.
struct CoreDaemon {
    dir: TempDir,
    socket: PathBuf,
    ctx: Ctx,
    driver: Arc<FakeDriver>,
    _task: JoinHandle<Result<(), ServeError>>,
}

async fn core_daemon(script: &str) -> CoreDaemon {
    fake_daemon(FakeEngine::new(script).with_login_code(LOGIN_CODE)).await
}

async fn fake_daemon(engine: FakeEngine) -> CoreDaemon {
    daemon_with(vec![Arc::new(engine)]).await
}

async fn daemon_with(engines: Vec<Arc<dyn Engine>>) -> CoreDaemon {
    let dir = TempDir::new().unwrap();
    let socket = dir.path().join("ctx.sock");
    let config = Config {
        state_dir: dir.path().join("state"),
        ..Config::default()
    };
    let driver = Arc::new(FakeDriver::new());
    let mut builder = Ctx::builder()
        .config(config)
        .driver(Arc::clone(&driver) as Arc<dyn SandboxDriver>);
    for engine in engines {
        builder = builder.engine(engine);
    }
    let ctx = builder.build().await.unwrap();
    let server = Server::with_core(&ctx);
    let task = {
        let socket = socket.clone();
        tokio::spawn(async move { server.serve_unix(&socket).await })
    };
    wait_for_socket(&socket).await;
    CoreDaemon {
        dir,
        socket,
        ctx,
        driver,
        _task: task,
    }
}

/// A core daemon whose store is wrapped in a fault injector, so a test can
/// force the event-log failure that breaks a session over the wire.
async fn faulted_core_daemon(script: &str) -> (CoreDaemon, Arc<common_fake::FaultStore>) {
    let dir = TempDir::new().unwrap();
    let socket = dir.path().join("ctx.sock");
    let state_dir = dir.path().join("state");
    let config = Config {
        state_dir: state_dir.clone(),
        ..Config::default()
    };
    let inner = Arc::new(FsStore::open(&state_dir).unwrap());
    let fault = common_fake::FaultStore::new(inner);
    let driver = Arc::new(FakeDriver::new());
    let ctx = Ctx::builder()
        .config(config)
        .store(Arc::clone(&fault) as Arc<dyn Store>)
        .engine(Arc::new(
            FakeEngine::new(script).with_login_code(LOGIN_CODE),
        ))
        .driver(Arc::clone(&driver) as Arc<dyn SandboxDriver>)
        .build()
        .await
        .unwrap();
    let server = Server::with_core(&ctx);
    let task = {
        let socket = socket.clone();
        tokio::spawn(async move { server.serve_unix(&socket).await })
    };
    wait_for_socket(&socket).await;
    (
        CoreDaemon {
            dir,
            socket,
            ctx,
            driver,
            _task: task,
        },
        fault,
    )
}

/// Polls the manager until the session reports its broken reason.
async fn wait_broken(ctx: &Ctx, sid: &str) -> String {
    let deadline = tokio::time::Instant::now() + WAIT;
    loop {
        if let Ok(Some(reason)) = ctx.manager().session_broken(sid).await {
            return reason;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "session never broke"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

fn fake_create() -> Request {
    Request::SessionCreate(Box::new(SessionSpec {
        engine: "fake".into(),
        model: Some("fake-1".into()),
        effort: None,
        prompt: "do the thing".into(),
        profiles: BTreeMap::from([("fake".into(), "default".into())]),
        ..SessionSpec::default()
    }))
}

/// Creates a session over the wire and returns its id.
async fn create_session<T: AsyncRead + AsyncWrite + Unpin>(client: &mut Client<T>) -> String {
    send_req(client, "create", &fake_create()).await;
    let res = next_res(client).await;
    assert!(res.ok, "create failed: {res:?}");
    res.data.unwrap()["session"].as_str().unwrap().to_owned()
}

async fn next_res_collecting<T: AsyncRead + AsyncWrite + Unpin>(
    client: &mut Client<T>,
    events: &mut Vec<EventFrame>,
) -> ResFrame {
    common_wire::next_res_collecting(client, events, WAIT).await
}

/// Reads frames until an event of the given type arrives, skipping other
/// events.
async fn next_event_of<T: AsyncRead + AsyncWrite + Unpin>(
    client: &mut Client<T>,
    r#type: &str,
) -> EventFrame {
    loop {
        match next_frame(client).await {
            Frame::Event(event) if event.r#type == r#type => return event,
            Frame::Event(_) => {}
            other => panic!("expected an event frame, got {other:?}"),
        }
    }
}

/// Reads events until the session reaches the given state.
async fn wait_state_frame<T: AsyncRead + AsyncWrite + Unpin>(client: &mut Client<T>, state: &str) {
    loop {
        let event = next_event_of(client, "session.state").await;
        if event.data["state"] == json!(state) {
            return;
        }
    }
}

/// Reads frames until the connection goes quiet, pushing events.
async fn drain_events<T: AsyncRead + AsyncWrite + Unpin>(
    client: &mut Client<T>,
    events: &mut Vec<EventFrame>,
) {
    loop {
        match timeout(QUIET, client.next()).await {
            Err(_) => return,
            Ok(Some(Ok(Ok(Frame::Event(event))))) => events.push(event),
            Ok(other) => panic!("unexpected item {other:?}"),
        }
    }
}

#[tokio::test]
async fn hello_negotiates_version_and_build() {
    let d = daemon().await;
    let mut client = connect(&d.socket).await;
    send_req(
        &mut client,
        "c1",
        &Request::Hello(Hello {
            proto: vec![3],
            ..Hello::default()
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert_eq!(res.id, "c1");
    assert!(res.ok);
    assert_eq!(res.v, 3);
    assert_eq!(
        res.data.unwrap(),
        json!({"proto": 3, "build": env!("CARGO_PKG_VERSION")})
    );
}

#[tokio::test]
async fn hello_selects_the_spoken_version_from_a_mixed_offer() {
    let d = daemon().await;
    let mut client = connect(&d.socket).await;
    send_req(
        &mut client,
        "c1",
        &Request::Hello(Hello {
            proto: vec![2, 3],
            ..Hello::default()
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert!(res.ok);
    assert_eq!(res.data.unwrap()["proto"], 3);
}

#[tokio::test]
async fn unsupported_proto_version_is_rejected() {
    let d = daemon().await;
    let mut client = connect(&d.socket).await;
    send_req(
        &mut client,
        "c1",
        &Request::Hello(Hello {
            proto: vec![2],
            ..Hello::default()
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert_eq!(error_code(&res), ErrorCode::Unsupported);
    assert_eq!(res.error.unwrap().message, "no common protocol version");
    assert_closed(&mut client).await;
}

#[tokio::test]
async fn first_frame_not_hello_is_rejected() {
    let d = daemon().await;
    let mut client = connect(&d.socket).await;
    send_req(
        &mut client,
        "c1",
        &Request::SessionList(SessionList { filter: None }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert_eq!(res.id, "c1");
    assert_eq!(error_code(&res), ErrorCode::Invalid);
    assert_closed(&mut client).await;
}

#[tokio::test]
async fn unknown_and_unimplemented_ops_are_unsupported() {
    let d = daemon().await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;

    let unknown = Frame::Req(ReqFrame {
        v: 3,
        id: "c1".into(),
        r#type: "bogus.op".into(),
        data: json!({}),
    });
    client.send(&unknown).await.unwrap();
    let res = next_res(&mut client).await;
    assert_eq!(res.id, "c1");
    assert_eq!(error_code(&res), ErrorCode::Unsupported);

    send_req(
        &mut client,
        "c2",
        &Request::SessionSend(SessionSend {
            session: "s1".into(),
            text: "hi".into(),
            agent: None,
            model: None,
            effort: None,
            engine: None,
            restart: false,
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert_eq!(error_code(&res), ErrorCode::Unsupported);

    // The connection survives both.
    send_req(
        &mut client,
        "c3",
        &Request::SessionList(SessionList { filter: None }),
    )
    .await;
    assert!(next_res(&mut client).await.ok);
}

#[tokio::test]
async fn session_list_returns_seeded_session_with_state() {
    let d = daemon().await;
    seed(&d.store, "s1", SessionState::Running, 2);
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;
    send_req(
        &mut client,
        "c1",
        &Request::SessionList(SessionList { filter: None }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert!(res.ok);
    assert_eq!(
        res.data.unwrap(),
        json!({"sessions": [{"session": "s1", "state": "running", "engine": "claude", "pins": {"claude": "2.1.201"}, "profiles": {"claude": "default"}}]})
    );
}

#[tokio::test]
async fn session_list_never_carries_session_env_values() {
    let d = daemon().await;
    let mut meta = meta(SessionState::Running);
    meta.config.env = BTreeMap::from([("APP_KEY".into(), "env-secret".into())]);
    d.store.create_bare("s1", &meta).unwrap();
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;
    send_req(
        &mut client,
        "c1",
        &Request::SessionList(SessionList { filter: None }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert!(res.ok);
    // The row shape is exactly the summary; env never rides a response.
    assert_eq!(
        res.data.unwrap(),
        json!({"sessions": [{"session": "s1", "state": "running", "engine": "claude", "pins": {"claude": "2.1.201"}, "profiles": {"claude": "default"}}]})
    );
}

#[tokio::test]
async fn session_list_carries_the_kit_name_from_the_config() {
    let d = daemon().await;
    let mut kitted = meta(SessionState::Running);
    kitted.config.kit = Some("tools".into());
    d.store.create_bare("s1", &kitted).unwrap();
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;
    send_req(
        &mut client,
        "c1",
        &Request::SessionList(SessionList { filter: None }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert!(res.ok);
    assert_eq!(res.data.unwrap()["sessions"][0]["kit"], json!("tools"));
}

#[tokio::test]
async fn kit_list_reports_redacted_rows_ordered_by_name() {
    let d = core_daemon(FAST_SCRIPT).await;
    let state = d.dir.path().join("state");
    write_kit(
        &state,
        "beta",
        "[env]\nAPP_KEY = \"env-secret\"\n\n[[skills]]\nname = \"react\"\n\n\
         [[mcp]]\nname = \"exa\"\ntransport = \"http\"\n\
         url = \"https://user:pass@mcp.exa.ai/mcp?token=query-secret\"\n\
         headers = { Authorization = \"Bearer header-secret\" }\negress = [\"mcp.exa.ai\"]\n",
    );
    std::fs::create_dir_all(state.join("kits/beta/skills/react")).unwrap();
    // A broken kit is listed with its resolve error, not omitted.
    write_kit(
        &state,
        "alpha",
        "[[mcp]]\nname = \"c7\"\ntransport = \"stdio\"\n",
    );
    // Outside the kit grammar: invisible to the wire.
    std::fs::create_dir_all(state.join("kits/.stage-x.1")).unwrap();

    let mut client = connect(&d.socket).await;
    hello(&mut client).await;
    send_req(&mut client, "c1", &Request::KitList(KitList {})).await;
    let res = next_res(&mut client).await;
    assert!(res.ok, "{res:?}");
    let data = res.data.unwrap();
    let kits = data["kits"].as_array().unwrap();
    assert_eq!(kits.len(), 2, "{kits:?}");
    assert_eq!(kits[0]["name"], json!("alpha"));
    assert!(kits[0].get("kit").is_none(), "{:?}", kits[0]);
    assert!(
        kits[0]["error"]
            .as_str()
            .unwrap()
            .contains("stdio requires command"),
        "{:?}",
        kits[0]
    );
    assert_eq!(
        kits[1],
        json!({
            "name": "beta",
            "kit": {
                "skills": [{"name": "react"}],
                "mcp": [{"name": "exa", "transport": "http",
                         "url": "https://mcp.exa.ai/mcp",
                         "egress": ["mcp.exa.ai"],
                         "header_keys": ["Authorization"]}],
                "env_keys": ["APP_KEY"],
            },
        })
    );
    let raw = data.to_string();
    assert!(!raw.contains("secret"), "a manifest value rode the wire");
}

#[tokio::test]
async fn kit_list_is_unsupported_without_a_core() {
    let d = daemon().await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;
    send_req(&mut client, "c1", &Request::KitList(KitList {})).await;
    let res = next_res(&mut client).await;
    assert_eq!(error_code(&res), ErrorCode::Unsupported);
}

#[tokio::test]
async fn a_toml_parse_error_rides_the_wire_without_the_manifest_line() {
    let d = core_daemon(FAST_SCRIPT).await;
    // An unterminated string: the parse error points at the line
    // carrying the literal secret.
    write_kit(
        &d.dir.path().join("state"),
        "tools",
        "[env]\nAPI_KEY = \"sk-supersecret-12345\n",
    );

    let mut client = connect(&d.socket).await;
    hello(&mut client).await;
    send_req(&mut client, "c1", &Request::KitList(KitList {})).await;
    let res = next_res(&mut client).await;
    assert!(res.ok, "{res:?}");
    let error = res.data.unwrap()["kits"][0]["error"]
        .as_str()
        .unwrap()
        .to_owned();
    assert!(error.contains("invalid toml"), "{error}");
    assert!(!error.contains("sk-supersecret"), "{error}");

    send_req(
        &mut client,
        "c2",
        &Request::SessionCreate(Box::new(SessionSpec {
            engine: "fake".into(),
            model: Some("fake-1".into()),
            prompt: "do the thing".into(),
            profiles: BTreeMap::from([("fake".into(), "default".into())]),
            kit: Some("tools".into()),
            ..SessionSpec::default()
        })),
    )
    .await;
    let res = next_res(&mut client).await;
    assert_eq!(error_code(&res), ErrorCode::Invalid);
    let message = res.error.unwrap().message;
    assert!(!message.contains("sk-supersecret"), "{message}");
}

#[tokio::test]
async fn create_with_a_kit_streams_session_kit_before_the_root_start() {
    let d = core_daemon(FAST_SCRIPT).await;
    write_kit(
        &d.dir.path().join("state"),
        "tools",
        "[env]\nAPP_KEY = \"v\"\n",
    );

    let mut client = connect(&d.socket).await;
    hello(&mut client).await;
    send_req(
        &mut client,
        "c1",
        &Request::SessionCreate(Box::new(SessionSpec {
            engine: "fake".into(),
            model: Some("fake-1".into()),
            prompt: "do the thing".into(),
            profiles: BTreeMap::from([("fake".into(), "default".into())]),
            kit: Some("tools".into()),
            ..SessionSpec::default()
        })),
    )
    .await;
    let res = next_res(&mut client).await;
    assert!(res.ok, "create failed: {res:?}");

    let mut types = Vec::new();
    loop {
        let event = next_event(&mut client).await;
        if event.r#type == "session.kit" {
            assert_eq!(event.data["name"], json!("tools"));
            assert_eq!(event.data["kit"]["env_keys"], json!(["APP_KEY"]));
        }
        let started = event.r#type == "agent.started";
        types.push(event.r#type);
        if started {
            break;
        }
    }
    assert!(
        types.iter().any(|t| t == "session.kit"),
        "no session.kit ahead of the root start: {types:?}"
    );
}

#[tokio::test]
async fn attach_backfills_then_streams_live_without_gaps_or_duplicates() {
    let d = daemon().await;
    seed(&d.store, "s1", SessionState::Running, 5);
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;

    send_req(
        &mut client,
        "c1",
        &Request::SessionAttach(SessionAttach {
            session: "s1".into(),
            after_seq: 2,
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert!(res.ok);
    assert_eq!(res.data.unwrap(), json!({"last_seq": 5}));
    for expected in 3..=5 {
        let event = next_event(&mut client).await;
        assert_eq!(event.sid, "s1");
        assert_eq!(event.seq, expected);
        assert_eq!(event.v, 3);
    }

    let published = publish_next(&d, "s1", "live one");
    let event = next_event(&mut client).await;
    assert_eq!(event.seq, 6);
    assert_eq!(event.v, 3);
    assert_eq!(event, published);
    assert_quiet(&mut client).await;
}

#[tokio::test]
async fn reattach_does_not_duplicate_events() {
    let d = daemon().await;
    seed(&d.store, "s1", SessionState::Running, 3);
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;

    send_req(
        &mut client,
        "c1",
        &Request::SessionAttach(SessionAttach {
            session: "s1".into(),
            after_seq: 0,
        }),
    )
    .await;
    assert!(next_res(&mut client).await.ok);
    for expected in 1..=3 {
        assert_eq!(next_event(&mut client).await.seq, expected);
    }

    // Queue live frames behind the first attach, then re-attach without
    // reading them.
    for i in 4..=6 {
        publish_next(&d, "s1", &format!("queued {i}"));
    }
    send_req(
        &mut client,
        "c2",
        &Request::SessionAttach(SessionAttach {
            session: "s1".into(),
            after_seq: 0,
        }),
    )
    .await;

    // Frames written before the re-attach was processed belong to the
    // first attach; everything from the res on must be duplicate-free.
    let res = loop {
        match next_frame(&mut client).await {
            Frame::Event(event) => assert!(event.seq >= 4 && event.seq <= 6),
            Frame::Res(res) => break res,
            other @ Frame::Req(_) => panic!("unexpected frame {other:?}"),
        }
    };
    assert_eq!(res.id, "c2");
    assert!(res.ok);
    assert_eq!(res.data.unwrap(), json!({"last_seq": 6}));
    for expected in 1..=6 {
        assert_eq!(next_event(&mut client).await.seq, expected);
    }
    let live = publish_next(&d, "s1", "after reattach");
    assert_eq!(next_event(&mut client).await, live);
    assert_quiet(&mut client).await;
}

#[tokio::test]
async fn attach_replays_a_stored_flat_question_asked_frame_verbatim() {
    let d = daemon().await;
    d.store
        .create_bare("s1", &meta(SessionState::Running))
        .unwrap();

    // A question.asked frame stored before the event carried a questions
    // array uses the flat shape under its original v stamp. Attach replays
    // stored frames as they are, so the old frame reaches the wire unchanged.
    let flat_data = json!({
        "question_id": "q-1",
        "agent_id": "root",
        "prompt": "pick a color",
        "options": ["red", "blue"],
        "multi": false,
        "allow_other": true,
    });
    let line = serde_json::to_string(&json!({
        "v": 1,
        "sid": "s1",
        "seq": 1,
        "type": "question.asked",
        "data": flat_data.clone(),
    }))
    .unwrap();
    let events_path = d
        .dir
        .path()
        .join("state")
        .join("sessions")
        .join("s1")
        .join("events.jsonl");
    std::fs::write(&events_path, format!("{line}\n")).unwrap();
    d.store.append_event("s1", &log_event("current")).unwrap();

    let mut client = connect(&d.socket).await;
    hello(&mut client).await;
    send_req(
        &mut client,
        "c1",
        &Request::SessionAttach(SessionAttach {
            session: "s1".into(),
            after_seq: 0,
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert!(res.ok);
    assert_eq!(res.data.unwrap(), json!({"last_seq": 2}));

    let old = next_event(&mut client).await;
    assert_eq!(old.v, 1);
    assert_eq!(old.sid, "s1");
    assert_eq!(old.seq, 1);
    assert_eq!(old.r#type, "question.asked");
    assert_eq!(old.data, flat_data);

    let current = next_event(&mut client).await;
    assert_eq!(current.seq, 2);
    assert_eq!(current.v, 3);
    assert_quiet(&mut client).await;
}

#[tokio::test]
async fn session_list_with_filter_is_invalid() {
    let d = daemon().await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;
    send_req(
        &mut client,
        "c1",
        &Request::SessionList(SessionList {
            filter: Some(json!({"state": "running"})),
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert_eq!(res.id, "c1");
    assert_eq!(error_code(&res), ErrorCode::Invalid);
}

#[tokio::test]
async fn second_server_on_a_live_socket_is_refused() {
    let d = daemon().await;
    let dir = TempDir::new().unwrap();
    let store = Arc::new(FsStore::open(dir.path()).unwrap());
    let second = Server::new(store as Arc<dyn Store>);
    let err = second.serve_unix(&d.socket).await.unwrap_err();
    assert!(matches!(err, ServeError::AlreadyRunning { .. }));

    // The first server is untouched.
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;
}

/// The daemon that runs can have a login or a query under way, and the
/// recovery at start would take their sandboxes.
#[tokio::test]
async fn a_second_daemon_on_a_live_socket_removes_nothing() {
    let d = daemon().await;
    let state = d.dir.path().join("state");
    for run_dir in ["login/login-1", "query/query-1"] {
        std::fs::create_dir_all(state.join(run_dir)).unwrap();
    }
    // A Docker endpoint that lists one container and removes any.
    let heads = Arc::new(std::sync::Mutex::new(Vec::new()));
    let recorded = Arc::clone(&heads);
    let port = common_http::responding_origin(move |head| {
        recorded.lock().unwrap().push(head.to_owned());
        if head.starts_with("GET") {
            (
                "200 OK".to_owned(),
                r#"[{"Id":"c-live","State":"running"}]"#.to_owned(),
            )
        } else {
            ("204 No Content".to_owned(), String::new())
        }
    })
    .await;
    let config = format!("[sandbox]\ndocker_host = \"tcp://127.0.0.1:{port}\"\n");
    std::fs::write(state.join("config.toml"), config).unwrap();

    let second = tokio::process::Command::new(env!("CARGO_BIN_EXE_ctx"))
        .arg("serve")
        .arg("--socket")
        .arg(&d.socket)
        .arg("--state-dir")
        .arg(&state)
        .kill_on_drop(true)
        .output();
    let output = timeout(Duration::from_secs(20), second)
        .await
        .unwrap()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("already listening"), "{stderr}");
    assert_eq!(*heads.lock().unwrap(), Vec::<String>::new());
    assert!(state.join("login/login-1").exists());
    assert!(state.join("query/query-1").exists());

    let mut client = connect(&d.socket).await;
    hello(&mut client).await;
}

#[tokio::test]
async fn attach_to_missing_session_is_not_found() {
    let d = daemon().await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;
    send_req(
        &mut client,
        "c1",
        &Request::SessionAttach(SessionAttach {
            session: "nope".into(),
            after_seq: 0,
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert_eq!(error_code(&res), ErrorCode::NotFound);

    send_req(
        &mut client,
        "c2",
        &Request::SessionDetach(SessionDetach {
            session: "nope".into(),
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert_eq!(error_code(&res), ErrorCode::NotFound);
}

#[tokio::test]
async fn detach_stops_the_live_stream() {
    let d = daemon().await;
    seed(&d.store, "s1", SessionState::Running, 0);
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;

    send_req(
        &mut client,
        "c1",
        &Request::SessionAttach(SessionAttach {
            session: "s1".into(),
            after_seq: 0,
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert!(res.ok);
    assert_eq!(res.data.unwrap(), json!({"last_seq": 0}));

    send_req(
        &mut client,
        "c2",
        &Request::SessionDetach(SessionDetach {
            session: "s1".into(),
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert!(res.ok);
    assert_eq!(res.data, None);

    publish_next(&d, "s1", "after detach");
    assert_quiet(&mut client).await;
}

#[tokio::test]
async fn two_connections_both_receive_a_live_event() {
    let d = daemon().await;
    seed(&d.store, "s1", SessionState::Running, 2);
    let mut a = connect(&d.socket).await;
    let mut b = connect(&d.socket).await;
    for client in [&mut a, &mut b] {
        hello(client).await;
        send_req(
            client,
            "c1",
            &Request::SessionAttach(SessionAttach {
                session: "s1".into(),
                after_seq: 2,
            }),
        )
        .await;
        assert!(next_res(client).await.ok);
    }

    let published = publish_next(&d, "s1", "fan out");
    assert_eq!(next_event(&mut a).await, published);
    assert_eq!(next_event(&mut b).await, published);
}

#[tokio::test]
async fn socket_file_is_mode_0600() {
    let d = daemon().await;
    // The mode is set between the bind and the first accept.
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;
    let mode = std::fs::metadata(&d.socket).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o600);
}

#[tokio::test]
async fn shutdown_replies_then_stops_the_daemon() {
    let d = daemon().await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;
    send_req(&mut client, "c1", &Request::Shutdown(Shutdown {})).await;
    let res = next_res(&mut client).await;
    assert!(res.ok);
    assert_eq!(res.data, None);
    assert_closed(&mut client).await;

    let served = timeout(WAIT, d.task)
        .await
        .expect("serve future never exited");
    served.unwrap().unwrap();
    assert!(!d.socket.exists());
    assert!(UnixStream::connect(&d.socket).await.is_err());
}

#[tokio::test]
async fn connection_handler_runs_over_an_in_memory_stream() {
    let dir = TempDir::new().unwrap();
    let store = Arc::new(FsStore::open(dir.path()).unwrap());
    seed(&store, "s1", SessionState::Completed, 1);
    let server = Server::new(Arc::clone(&store) as Arc<dyn Store>);

    let (client_io, server_io) = tokio::io::duplex(4096);
    let (reader, writer) = tokio::io::split(server_io);
    let task = {
        let server = server.clone();
        tokio::spawn(async move { server.serve_connection(reader, writer).await })
    };

    let mut client = Framed::new(client_io, FrameCodec);
    send_req(
        &mut client,
        "h",
        &Request::Hello(Hello {
            proto: vec![3],
            ..Hello::default()
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert!(res.ok);
    assert_eq!(
        res.data.unwrap(),
        json!({"proto": 3, "build": env!("CARGO_PKG_VERSION")})
    );

    send_req(
        &mut client,
        "c1",
        &Request::SessionList(SessionList { filter: None }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert!(res.ok);
    assert_eq!(
        res.data.unwrap(),
        json!({"sessions": [{"session": "s1", "state": "completed", "engine": "claude", "pins": {"claude": "2.1.201"}, "profiles": {"claude": "default"}}]})
    );

    drop(client);
    timeout(WAIT, task).await.unwrap().unwrap().unwrap();
}

#[tokio::test]
async fn create_streams_the_sessions_events_to_the_creator() {
    let d = core_daemon(FAST_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;

    send_req(&mut client, "c1", &fake_create()).await;
    let res = next_res(&mut client).await;
    assert_eq!(res.id, "c1");
    assert!(res.ok, "create failed: {res:?}");
    assert_eq!(
        res.data.unwrap(),
        json!({"session": "s1", "steer": {"fake": {"main": null, "native": null}}})
    );

    // The whole stream follows from seq 1, with no separate attach.
    let first = next_event(&mut client).await;
    assert_eq!(first.sid, "s1");
    assert_eq!(first.seq, 1);
    let mut types = vec![first.r#type];
    loop {
        let event = next_event(&mut client).await;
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

/// Appends and publishes one event on an already-stored session through
/// the core's hub, as the session manager does after a persisted append.
fn publish_core(d: &CoreDaemon, sid: &str, message: &str) -> EventFrame {
    let frame = d
        .ctx
        .store()
        .append_event(sid, &log_event(message))
        .unwrap();
    d.ctx.hub().publish(&frame);
    frame
}

/// A `session.create` blocked in provisioning must not stall the rest of
/// the connection: the loop keeps draining an attached session's live
/// stream and keeps answering later fast requests while the create is
/// outstanding, then finalizes the create from seq 0 once it completes.
#[tokio::test]
async fn a_slow_create_does_not_block_other_work_on_the_connection() {
    let d = core_daemon(FAST_SCRIPT).await;
    // An already-running session to attach and stream live events from.
    d.ctx
        .store()
        .create_bare("sa", &meta(SessionState::Running))
        .unwrap();

    let mut client = connect(&d.socket).await;
    hello(&mut client).await;
    send_req(
        &mut client,
        "att",
        &Request::SessionAttach(SessionAttach {
            session: "sa".into(),
            after_seq: 0,
        }),
    )
    .await;
    assert!(next_res(&mut client).await.ok);

    // Arm the provisioning gate, then create B: its handler parks in
    // driver.create off the loop.
    let gate = d.driver.gate_creates();
    send_req(&mut client, "cb", &fake_create()).await;

    // While the create is outstanding, the loop still drains A's live
    // stream...
    let published = publish_core(&d, "sa", "live during create");
    let event = next_event(&mut client).await;
    assert_eq!(event, published, "A's live event was blocked by the create");

    // ...and still answers a later fast request on the same connection.
    send_req(
        &mut client,
        "ls",
        &Request::SessionList(SessionList { filter: None }),
    )
    .await;
    let mut events = Vec::new();
    let res = next_res_collecting(&mut client, &mut events).await;
    assert_eq!(res.id, "ls");
    assert!(res.ok, "session.list blocked behind the create: {res:?}");

    // Releasing the gate lets B finish: its create response arrives, then
    // its event stream from seq 0.
    gate.close();
    let res = next_res_collecting(&mut client, &mut events).await;
    assert_eq!(res.id, "cb");
    assert!(res.ok, "create failed: {res:?}");
    let sid_b = res.data.unwrap()["session"].as_str().unwrap().to_owned();
    assert_ne!(sid_b, "sa");

    let first = loop {
        let event = next_event(&mut client).await;
        if event.sid == sid_b {
            break event;
        }
        // Any trailing frame belongs to A's stream, never a third session.
        assert_eq!(event.sid, "sa");
    };
    assert_eq!(first.seq, 1, "B must stream from seq 0 onward");
}

#[tokio::test]
async fn question_answer_round_trips_and_a_duplicate_is_stale() {
    let d = core_daemon(SLOW_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;
    let sid = create_session(&mut client).await;

    // The agent asks through its helper while the turn idles.
    let token = root_token(&d.ctx, &sid).await;
    let ask = tokio::spawn(call(
        harness_socket(&d.ctx, &sid),
        request(
            "ask",
            &token,
            json!({"questions": [
                {"id": "go", "prompt": "Continue?", "options": [{"label": "yes"}, {"label": "no"}]},
            ]}),
        ),
    ));
    let question = next_event_of(&mut client, "question.asked").await;
    let question_id = question.data["question_id"].as_str().unwrap().to_owned();
    assert_eq!(question.data["questions"][0]["id"], json!("go"));

    // The answers object resolves the form and the blocked helper gets
    // the stamped object.
    send_req(
        &mut client,
        "c2",
        &Request::QuestionAnswer(QuestionAnswer {
            question_id: question_id.clone(),
            answers: json!({"go": {"selected": ["yes"]}}),
        }),
    )
    .await;
    let mut events = Vec::new();
    let res = next_res_collecting(&mut client, &mut events).await;
    assert!(res.ok, "answer failed: {res:?}");
    let response = ask.await.unwrap();
    assert_eq!(response["ok"], json!(true));
    assert_eq!(
        response["data"]["answers"],
        json!({"go": {"selected": ["yes"], "source": "operator"}})
    );

    // Answering again mutates nothing and reports stale.
    send_req(
        &mut client,
        "c3",
        &Request::QuestionAnswer(QuestionAnswer {
            question_id,
            answers: json!({"go": {"selected": ["no"]}}),
        }),
    )
    .await;
    let res = next_res_collecting(&mut client, &mut events).await;
    assert_eq!(error_code(&res), ErrorCode::Stale);
}

#[tokio::test]
async fn question_answer_surfaces_the_error_codes_and_takes_the_shorthand() {
    let d = core_daemon(SLOW_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;
    let sid = create_session(&mut client).await;

    let token = root_token(&d.ctx, &sid).await;
    let ask = tokio::spawn(call(
        harness_socket(&d.ctx, &sid),
        request(
            "ask",
            &token,
            json!({"questions": [{"id": "ref", "prompt": "Ticket?", "freeform": true}]}),
        ),
    ));
    let question = next_event_of(&mut client, "question.asked").await;
    let question_id = question.data["question_id"].as_str().unwrap().to_owned();

    let mut events = Vec::new();

    // An unknown id is not_found and invalid answers name the failing
    // field; the question stays open through both.
    send_req(
        &mut client,
        "c2",
        &Request::QuestionAnswer(QuestionAnswer {
            question_id: "q99".to_owned(),
            answers: json!("lost"),
        }),
    )
    .await;
    let res = next_res_collecting(&mut client, &mut events).await;
    assert_eq!(error_code(&res), ErrorCode::NotFound);
    send_req(
        &mut client,
        "c3",
        &Request::QuestionAnswer(QuestionAnswer {
            question_id: question_id.clone(),
            answers: json!({"ref": {"selected": ["x"]}}),
        }),
    )
    .await;
    let res = next_res_collecting(&mut client, &mut events).await;
    assert_eq!(error_code(&res), ErrorCode::Invalid);
    assert!(
        res.error
            .as_ref()
            .unwrap()
            .message
            .contains("invalid answers.ref"),
        "got {res:?}"
    );

    // The removed `answer` field is an ordinary missing-answers failure.
    let old_shape = Frame::Req(ReqFrame {
        v: 3,
        id: "c4".into(),
        r#type: "question.answer".into(),
        data: json!({"question_id": question_id, "answer": "OPS-441"}),
    });
    client.send(&old_shape).await.unwrap();
    let res = next_res_collecting(&mut client, &mut events).await;
    assert_eq!(error_code(&res), ErrorCode::Invalid);
    assert!(
        res.error.as_ref().unwrap().message.contains("answers"),
        "got {res:?}"
    );

    // The single-freeform form takes the bare-string shorthand.
    send_req(
        &mut client,
        "c5",
        &Request::QuestionAnswer(QuestionAnswer {
            question_id,
            answers: json!("OPS-441"),
        }),
    )
    .await;
    let res = next_res_collecting(&mut client, &mut events).await;
    assert!(res.ok, "shorthand answer failed: {res:?}");
    let response = ask.await.unwrap();
    assert_eq!(
        response["data"]["answers"],
        json!({"ref": {"text": "OPS-441", "source": "operator"}})
    );
}

#[tokio::test]
async fn send_reopens_a_completed_session() {
    let d = core_daemon(FAST_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;
    let sid = create_session(&mut client).await;
    wait_state_frame(&mut client, "completed").await;

    send_req(
        &mut client,
        "c2",
        &Request::SessionSend(SessionSend {
            session: sid,
            text: "go again".into(),
            agent: None,
            model: None,
            effort: None,
            engine: None,
            restart: false,
        }),
    )
    .await;
    let mut events = Vec::new();
    let res = next_res_collecting(&mut client, &mut events).await;
    assert!(res.ok, "send failed: {res:?}");

    // The session runs a fresh turn and completes again.
    wait_state_frame(&mut client, "running").await;
    wait_state_frame(&mut client, "completed").await;
}

#[tokio::test]
async fn restart_requests_answer_whether_they_interrupted() {
    let d = core_daemon(SLOW_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;
    let sid = create_session(&mut client).await;
    let reads = FsStore::open(d.dir.path().join("state")).unwrap();
    let turns = |events: &[Event]| {
        events
            .iter()
            .filter(|e| matches!(e, Event::TurnStarted(_)))
            .count()
    };
    common_fake::wait_until(&reads, &sid, |events| turns(events) == 1).await;
    let send = |text: &str, restart: bool| {
        Request::SessionSend(SessionSend {
            session: sid.clone(),
            text: text.into(),
            agent: None,
            model: None,
            effort: None,
            engine: None,
            restart,
        })
    };

    // Without restart the reply carries no data.
    send_req(&mut client, "c2", &send("queued behind", false)).await;
    let mut events = Vec::new();
    let res = next_res_collecting(&mut client, &mut events).await;
    assert!(res.ok, "send failed: {res:?}");
    assert_eq!(res.data, None);

    send_req(&mut client, "c3", &send("restart now", true)).await;
    let res = next_res_collecting(&mut client, &mut events).await;
    assert!(res.ok, "restart send failed: {res:?}");
    assert_eq!(res.data, Some(json!({"interrupted": true})));
    common_fake::wait_until(&reads, &sid, |events| {
        common_fake::interrupts(events).len() == 1 && turns(events) == 2
    })
    .await;

    send_req(
        &mut client,
        "c4",
        &Request::SessionSteer(SessionSteer {
            session: sid.clone(),
            agent: None,
            text: "steer now".into(),
            restart: true,
        }),
    )
    .await;
    let res = next_res_collecting(&mut client, &mut events).await;
    assert!(res.ok, "restart steer failed: {res:?}");
    assert_eq!(
        res.data,
        Some(json!({"delivery": "queued", "interrupted": true}))
    );
    common_fake::wait_until(&reads, &sid, |events| {
        common_fake::interrupts(events).len() == 2 && turns(events) == 3
    })
    .await;
}

/// The collected `agent.engine` frame, or the next one on the stream.
async fn rebind_frame<T: AsyncRead + AsyncWrite + Unpin>(
    client: &mut Client<T>,
    events: &[EventFrame],
) -> EventFrame {
    match events.iter().find(|e| e.r#type == "agent.engine") {
        Some(frame) => frame.clone(),
        None => next_event_of(client, "agent.engine").await,
    }
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "one choreography drives the send, the run, and their rebind assertions"
)]
async fn a_send_and_a_run_rebind_the_engine_over_the_wire() {
    let alpha = common_fake::ScriptEngine::configured(
        "alpha",
        &[],
        &[common_fake::lines(&[
            common_fake::final_line("done on alpha"),
            common_fake::EXIT_OK.to_owned(),
        ])],
    );
    let beta = common_fake::ScriptEngine::configured(
        "beta",
        &[],
        &[common_fake::lines(&[
            common_fake::final_line("done on beta"),
            common_fake::EXIT_OK.to_owned(),
        ])],
    );
    let d = daemon_with(vec![Arc::clone(&alpha) as _, Arc::clone(&beta) as _]).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;

    send_req(
        &mut client,
        "create",
        &Request::SessionCreate(Box::new(SessionSpec {
            engine: "alpha".into(),
            model: Some("fake-1".into()),
            prompt: "start on alpha".into(),
            profiles: BTreeMap::from([
                ("alpha".into(), "default".into()),
                ("beta".into(), "default".into()),
            ]),
            ..SessionSpec::default()
        })),
    )
    .await;
    let res = next_res(&mut client).await;
    assert!(res.ok, "create failed: {res:?}");
    let sid = res.data.unwrap()["session"].as_str().unwrap().to_owned();
    wait_state_frame(&mut client, "completed").await;

    // A send carrying an engine rebinds the idle root: the caller sees
    // agent.engine with the resolved model, and the revival turn runs
    // on the new engine.
    send_req(
        &mut client,
        "c2",
        &Request::SessionSend(SessionSend {
            session: sid.clone(),
            text: "switch to beta".into(),
            agent: None,
            model: Some("fake-2".into()),
            effort: None,
            engine: Some("beta".into()),
            restart: false,
        }),
    )
    .await;
    let mut events = Vec::new();
    let res = next_res_collecting(&mut client, &mut events).await;
    assert!(res.ok, "engine send failed: {res:?}");
    let rebind = rebind_frame(&mut client, &events).await;
    assert_eq!(rebind.data["agent_id"], json!("a1"));
    assert_eq!(rebind.data["engine"], json!("beta"));
    assert_eq!(rebind.data["model"], json!("fake-2"));
    wait_state_frame(&mut client, "completed").await;
    assert_eq!(alpha.specs().len(), 1, "alpha ran only the first turn");
    let b = beta.specs();
    assert_eq!(b.len(), 1, "the revival turn runs on beta");
    assert_eq!(b[0].model, "fake-2");

    // An empty-batch run is the minimal binding carrier: no turn runs,
    // and on the completed root the switch-back applies at accept,
    // emitting agent.engine.
    send_req(
        &mut client,
        "c3",
        &Request::SessionRun(SessionRun {
            session: sid.clone(),
            agent: None,
            messages: Vec::new(),
            model: Some("fake-1".into()),
            effort: None,
            engine: Some("alpha".into()),
            restart: false,
        }),
    )
    .await;
    let mut events = Vec::new();
    let res = next_res_collecting(&mut client, &mut events).await;
    assert!(res.ok, "engine run failed: {res:?}");
    let rebind = rebind_frame(&mut client, &events).await;
    assert_eq!(rebind.data["agent_id"], json!("a1"));
    assert_eq!(rebind.data["engine"], json!("alpha"));
    assert_eq!(rebind.data["model"], json!("fake-1"));

    // The binding applied at accept: the meta projection lands on alpha
    // with nothing queued, and the empty batch started no turn.
    let deadline = tokio::time::Instant::now() + WAIT;
    loop {
        let meta = d.ctx.store().read_meta(&sid).unwrap();
        let agent = &meta.agents["a1"];
        if agent.engine == "alpha" && agent.queue.is_empty() {
            assert_eq!(agent.model, "fake-1");
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "the run's rebind never applied: {agent:?}"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(alpha.specs().len(), 1, "the empty batch runs no turn");
    assert_eq!(beta.specs().len(), 1);
}

#[tokio::test]
async fn attach_to_a_broken_session_replays_backfill_then_the_seq_zero_broken_frame() {
    let (d, fault) = faulted_core_daemon(FAST_SCRIPT).await;
    let mut creator = connect(&d.socket).await;
    hello(&mut creator).await;
    let sid = create_session(&mut creator).await;
    wait_state_frame(&mut creator, "completed").await;

    // Arm the raw-log fault, then reopen: the reopening turn cannot open
    // its raw log, so the session breaks.
    fault.fail_raw_turns();
    send_req(
        &mut creator,
        "c2",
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
    let reason = wait_broken(&d.ctx, &sid).await;
    assert_eq!(reason, "raw log open failed at turn start");

    // The log is now frozen; every persisted seq must reach the attacher
    // before the broken marker.
    let persisted = d.ctx.store().events_after(&sid, 0).unwrap();
    let persisted_seqs: Vec<u64> = persisted.iter().map(|f| f.seq).collect();
    assert!(
        !persisted_seqs.is_empty(),
        "the log has no persisted events"
    );
    assert!(
        persisted.iter().all(|f| f.r#type != "session.broken"),
        "the broken frame is never persisted"
    );

    // A fresh attach replays the persisted backfill in order, then one
    // seq-0 session.broken carrying the same reason, then goes quiet.
    let mut watcher = connect(&d.socket).await;
    hello(&mut watcher).await;
    send_req(
        &mut watcher,
        "a1",
        &Request::SessionAttach(SessionAttach {
            session: sid.clone(),
            after_seq: 0,
        }),
    )
    .await;
    assert!(next_res(&mut watcher).await.ok);

    let mut received_seqs = Vec::new();
    let broken = loop {
        let event = next_event(&mut watcher).await;
        if event.r#type == "session.broken" {
            break event;
        }
        received_seqs.push(event.seq);
    };
    // Broken is strictly last: it arrives only after every persisted event,
    // in order.
    assert_eq!(
        received_seqs, persisted_seqs,
        "the whole persisted log must precede the broken frame, in order"
    );
    assert_eq!(broken.seq, 0, "the broken signal reserves seq 0");
    assert_eq!(
        broken.data["reason"],
        json!("raw log open failed at turn start")
    );
    assert_quiet(&mut watcher).await;

    // A second fresh attach gets it too, proving re-delivery happens on
    // every attach rather than only the first.
    let mut second = connect(&d.socket).await;
    hello(&mut second).await;
    send_req(
        &mut second,
        "a1",
        &Request::SessionAttach(SessionAttach {
            session: sid,
            after_seq: 0,
        }),
    )
    .await;
    assert!(next_res(&mut second).await.ok);
    let broken = next_event_of(&mut second, "session.broken").await;
    assert_eq!(broken.seq, 0);
    assert_eq!(
        broken.data["reason"],
        json!("raw log open failed at turn start")
    );
    // Exactly one broken frame: nothing more follows it.
    assert_quiet(&mut second).await;
}

#[tokio::test]
async fn a_break_while_attached_delivers_the_seq_zero_broken_frame_live() {
    let (d, fault) = faulted_core_daemon(FAST_SCRIPT).await;
    let mut creator = connect(&d.socket).await;
    hello(&mut creator).await;
    let sid = create_session(&mut creator).await;
    wait_state_frame(&mut creator, "completed").await;

    // A watcher attaches while the session is still healthy, so its live
    // forwarder is the only source that can carry the break signal.
    let mut watcher = connect(&d.socket).await;
    hello(&mut watcher).await;
    send_req(
        &mut watcher,
        "a1",
        &Request::SessionAttach(SessionAttach {
            session: sid.clone(),
            after_seq: 0,
        }),
    )
    .await;
    assert!(next_res(&mut watcher).await.ok);

    // Break the session: the reopening turn cannot open its raw log. The
    // watcher is already attached, so it receives the seq-0 broken frame
    // live over its forwarder without reattaching.
    fault.fail_raw_turns();
    send_req(
        &mut creator,
        "c2",
        &Request::SessionSend(SessionSend {
            session: sid,
            text: "again".into(),
            agent: None,
            model: None,
            effort: None,
            engine: None,
            restart: false,
        }),
    )
    .await;

    let broken = next_event_of(&mut watcher, "session.broken").await;
    assert_eq!(broken.seq, 0, "the broken signal reserves seq 0");
    assert_eq!(
        broken.data["reason"],
        json!("raw log open failed at turn start")
    );
    // Exactly one broken frame reaches the already-attached connection.
    assert_quiet(&mut watcher).await;
}

#[tokio::test]
async fn attach_to_a_broken_session_replays_the_full_log_past_a_stale_snapshot() {
    let (d, fault) = faulted_core_daemon(FAST_SCRIPT).await;
    let mut creator = connect(&d.socket).await;
    hello(&mut creator).await;
    let sid = create_session(&mut creator).await;
    wait_state_frame(&mut creator, "completed").await;

    // Grow the healthy log so its tail sits well past a truncated snapshot.
    for _ in 0..5 {
        if d.ctx.store().events_after(&sid, 0).unwrap().len() >= 7 {
            break;
        }
        send_req(
            &mut creator,
            "grow",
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
        wait_state_frame(&mut creator, "completed").await;
    }

    // Break the session; the log freezes at its full tail.
    fault.fail_raw_turns();
    send_req(
        &mut creator,
        "brk",
        &Request::SessionSend(SessionSend {
            session: sid.clone(),
            text: "boom".into(),
            agent: None,
            model: None,
            effort: None,
            engine: None,
            restart: false,
        }),
    )
    .await;
    let reason = wait_broken(&d.ctx, &sid).await;
    assert_eq!(reason, "raw log open failed at turn start");

    let persisted = d.ctx.store().events_after(&sid, 0).unwrap();
    let persisted_seqs: Vec<u64> = persisted.iter().map(|f| f.seq).collect();
    let tail = *persisted_seqs.last().unwrap();

    // Cap the attach's backfill snapshot behind the true tail: begin_stream
    // reads only 1..=cap, so its threshold is cap, and the frozen-log tail
    // read must supply cap+1..=tail in order before the broken marker.
    let cap = persisted_seqs[4];
    assert!(cap < tail, "the cap must sit behind the true tail");
    fault.cap_next_backfill(cap);

    let mut watcher = connect(&d.socket).await;
    hello(&mut watcher).await;
    send_req(
        &mut watcher,
        "a1",
        &Request::SessionAttach(SessionAttach {
            session: sid,
            after_seq: 0,
        }),
    )
    .await;
    assert!(next_res(&mut watcher).await.ok);

    let mut received_seqs = Vec::new();
    let broken = loop {
        let event = next_event(&mut watcher).await;
        if event.r#type == "session.broken" {
            break event;
        }
        received_seqs.push(event.seq);
    };
    // The full frozen log arrives in order before the marker even though the
    // backfill snapshot was capped at `cap`: the tail read carried the rest.
    assert_eq!(
        received_seqs, persisted_seqs,
        "the tail read must supply the events past the capped snapshot"
    );
    assert!(
        *received_seqs.last().unwrap() > cap,
        "without the tail read the watcher would stop at the capped snapshot"
    );
    assert_eq!(broken.seq, 0, "the broken signal reserves seq 0");
    assert_eq!(
        broken.data["reason"],
        json!("raw log open failed at turn start")
    );
    assert_quiet(&mut watcher).await;
}

#[tokio::test]
async fn tool_callbacks_reach_only_the_owner_and_any_attached_connection_answers() {
    let d = core_daemon(SLOW_SCRIPT).await;
    let mut owner = connect(&d.socket).await;
    hello(&mut owner).await;
    let sid = create_session(&mut owner).await;

    // A second connection attaches but does not own the tool.
    let mut other = connect(&d.socket).await;
    hello(&mut other).await;
    send_req(
        &mut other,
        "a1",
        &Request::SessionAttach(SessionAttach {
            session: sid.clone(),
            after_seq: 0,
        }),
    )
    .await;
    let mut other_events = Vec::new();
    let res = next_res_collecting(&mut other, &mut other_events).await;
    assert!(res.ok, "attach failed: {res:?}");

    send_req(
        &mut owner,
        "c2",
        &Request::ToolRegister(ToolRegister {
            session: sid.clone(),
            tools: vec![ToolSpec {
                name: "lookup".into(),
                description: "echoes its arguments".into(),
                json_schema: json!({"type": "object"}),
                ask_first: None,
            }],
        }),
    )
    .await;
    let mut owner_events = Vec::new();
    let res = next_res_collecting(&mut owner, &mut owner_events).await;
    assert!(res.ok, "register failed: {res:?}");

    // The agent invokes the tool; the callback reaches the owner.
    let token = root_token(&d.ctx, &sid).await;
    let invocation = tokio::spawn(call(
        harness_socket(&d.ctx, &sid),
        request("tool", &token, json!({"name": "lookup", "args": {"q": 1}})),
    ));
    let callback = next_event_of(&mut owner, "tool.callback").await;
    let call_id = callback.data["call_id"].as_str().unwrap().to_owned();

    // The non-owner connection is attached, so its result is accepted.
    send_req(
        &mut other,
        "a2",
        &Request::ToolResult(ToolResult {
            call_id: call_id.clone(),
            result: Some(json!({"echo": 1})),
            error: None,
        }),
    )
    .await;
    let res = next_res_collecting(&mut other, &mut other_events).await;
    assert!(res.ok, "tool.result failed: {res:?}");
    let response = invocation.await.unwrap();
    assert_eq!(response["ok"], json!(true), "got {response}");
    assert_eq!(response["data"]["result"]["echo"], json!(1));

    // A second result for the same call is stale.
    send_req(
        &mut owner,
        "c3",
        &Request::ToolResult(ToolResult {
            call_id,
            result: Some(json!({"echo": 2})),
            error: None,
        }),
    )
    .await;
    let res = next_res_collecting(&mut owner, &mut owner_events).await;
    assert_eq!(error_code(&res), ErrorCode::Stale);

    // The non-owner connection saw the session's stream, but never the
    // callback.
    drain_events(&mut other, &mut other_events).await;
    assert!(!other_events.is_empty());
    assert!(
        other_events.iter().all(|e| e.r#type != "tool.callback"),
        "callback leaked to a non-owner connection"
    );
}

#[tokio::test]
async fn send_resumes_an_orphaned_session_and_rebinds_its_sockets() {
    let d = core_daemon(SLOW_SCRIPT).await;

    // A stored session that was live when its daemon died: running meta,
    // one live root agent, and a discoverable labeled container.
    let meta = SessionMeta {
        owner: None,
        lineage: None,
        ending: None,
        config: SessionSpec {
            engine: "fake".into(),
            model: Some("fake-1".into()),
            effort: None,
            prompt: "recover me".into(),
            profiles: BTreeMap::from([("fake".into(), "default".into())]),
            ..SessionSpec::default()
        },
        state: SessionState::Running,
        applied_seq: 0,
        stop_cause: None,
        agents: BTreeMap::from([("a1".to_owned(), fake_root("es-orph"))]),
        pins: BTreeMap::new(),
        kit: None,
    };
    d.ctx.store().create_bare("s-orph", &meta).unwrap();
    *d.driver.listing.lock().unwrap() = vec![SandboxInfo {
        id: SandboxId::new("c1"),
        session: Some("s-orph".into()),
        state_dir: Some(d.ctx.registry().scope().digest.clone()),
        mounts: Vec::new(),
        running: true,
    }];
    let orphaned = d
        .ctx
        .manager()
        .reconcile_orphans(&d.ctx.registry())
        .await
        .unwrap();
    assert_eq!(orphaned, vec!["s-orph".to_owned()]);

    let mut client = connect(&d.socket).await;
    hello(&mut client).await;
    send_req(
        &mut client,
        "a1",
        &Request::SessionAttach(SessionAttach {
            session: "s-orph".into(),
            after_seq: 0,
        }),
    )
    .await;
    let mut events = Vec::new();
    assert!(next_res_collecting(&mut client, &mut events).await.ok);

    send_req(
        &mut client,
        "c1",
        &Request::SessionSend(SessionSend {
            session: "s-orph".into(),
            text: "carry on".into(),
            agent: None,
            model: None,
            effort: None,
            engine: None,
            restart: false,
        }),
    )
    .await;
    let res = next_res_collecting(&mut client, &mut events).await;
    assert!(res.ok, "send failed: {res:?}");
    wait_state_frame(&mut client, "running").await;

    // The container was quiesced before the resume turn execed in it.
    let argvs = d.driver.exec_argvs("c1");
    assert_eq!(argvs[0][0], "sh");
    assert!(argvs[0][2].contains("kill -TERM"));
    assert_eq!(argvs[1][0], "ctx-fake-engine");

    // The re-bound harness socket answers helper calls while the resumed
    // turn runs.
    let token = root_token(&d.ctx, "s-orph").await;
    let response = call(
        harness_socket(&d.ctx, "s-orph"),
        request("agents", &token, json!({})),
    )
    .await;
    assert_eq!(response["ok"], json!(true), "got {response}");
    wait_state_frame(&mut client, "completed").await;
}

/// A stored session on the fake engine whose root sits out a 60 s wait
/// already overdue, 100 s charged in all: armed, it fires at once.
fn overdue_wait(state: SessionState) -> SessionMeta {
    let mut meta = meta(state);
    meta.agents.insert(
        "a1".to_owned(),
        AgentMeta {
            retry: Some(RetryMeta {
                kind: "rate_limit".into(),
                due_ms: ctx::engine::now_unix_ms() - 5_000,
                charged_s: 60,
                undelivered: 0,
                nudge: None,
            }),
            rate_waited_s: 100,
            rate_backoff: 1,
            ..fake_root("es-wait")
        },
    );
    meta.config.engine = "fake".into();
    meta.config.model = Some("fake-1".into());
    meta.config.profiles = BTreeMap::from([("fake".into(), "default".into())]);
    meta
}

#[tokio::test]
async fn a_wire_kill_of_a_stored_session_never_arms_its_pending_retry() {
    let d = core_daemon(SLOW_SCRIPT).await;
    // An orphaned session: armed, its retry would read running again.
    d.ctx
        .store()
        .create_bare("s-wait", &overdue_wait(SessionState::Orphaned))
        .unwrap();

    let mut client = connect(&d.socket).await;
    hello(&mut client).await;
    send_req(
        &mut client,
        "k1",
        &Request::SessionKill(SessionKill {
            session: "s-wait".into(),
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert!(res.ok, "kill failed: {res:?}");

    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(d.driver.engine_execs(), 0, "the retry never fired");
    let stored = d.ctx.store().read_meta("s-wait").unwrap();
    assert_eq!(stored.state, SessionState::Killed);
    assert_eq!(stored.agents["a1"].retry, None);
    let states: Vec<SessionState> =
        common_fake::decode(&d.ctx.store().events_after("s-wait", 0).unwrap())
            .into_iter()
            .filter_map(|e| match e {
                Event::SessionState(s) => Some(s.state),
                _ => None,
            })
            .collect();
    assert_eq!(
        states,
        vec![SessionState::Killed],
        "nothing re-armed the wait"
    );
}

#[tokio::test]
async fn a_wire_interrupt_of_a_stored_session_cancels_its_overdue_retry_and_refunds_it() {
    let d = core_daemon(SLOW_SCRIPT).await;
    d.ctx
        .store()
        .create_bare("s-cut", &overdue_wait(SessionState::Running))
        .unwrap();

    let mut client = connect(&d.socket).await;
    hello(&mut client).await;
    send_req(
        &mut client,
        "i1",
        &Request::SessionInterrupt(SessionInterrupt {
            session: "s-cut".into(),
            agent: None,
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert!(res.ok, "interrupt failed: {res:?}");

    // The interrupt reached the retry before anything armed it.
    let row = d.ctx.store().read_meta("s-cut").unwrap().agents["a1"].clone();
    assert_eq!(row.retry, None);
    assert_eq!((row.rate_waited_s, row.rate_backoff), (40, 1));
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(d.driver.engine_execs(), 0, "no nudge turn started");
    let events = common_fake::decode(&d.ctx.store().events_after("s-cut", 0).unwrap());
    assert_eq!(common_fake::interrupts(&events), vec!["a1"]);
    assert!(!events.iter().any(|e| matches!(e, Event::TurnStarted(_))));
}

#[tokio::test]
async fn a_reserved_tool_name_fails_the_register_request() {
    let d = core_daemon(SLOW_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;
    let sid = create_session(&mut client).await;

    send_req(
        &mut client,
        "c2",
        &Request::ToolRegister(ToolRegister {
            session: sid.clone(),
            tools: vec![
                ToolSpec {
                    name: "lookup".into(),
                    description: "echoes its arguments".into(),
                    json_schema: json!({"type": "object"}),
                    ask_first: None,
                },
                ToolSpec {
                    name: "bash".into(),
                    description: "shadows a harness tool".into(),
                    json_schema: json!({"type": "object"}),
                    ask_first: None,
                },
            ],
        }),
    )
    .await;
    let mut events = Vec::new();
    let res = next_res_collecting(&mut client, &mut events).await;
    assert_eq!(error_code(&res), ErrorCode::Invalid);
    assert!(
        res.error
            .as_ref()
            .unwrap()
            .message
            .contains("invalid tools[1].name: \"bash\" is a reserved harness tool name"),
        "got {res:?}"
    );
}

#[tokio::test]
async fn tool_register_adopts_a_stored_session() {
    let d = core_daemon(SLOW_SCRIPT).await;

    // A stored session from a previous process: no live task, and a
    // labeled container the registry has no binding for yet.
    let meta = SessionMeta {
        owner: None,
        lineage: None,
        ending: None,
        config: SessionSpec {
            engine: "fake".into(),
            model: Some("fake-1".into()),
            effort: None,
            prompt: "recover me".into(),
            profiles: BTreeMap::from([("fake".into(), "default".into())]),
            ..SessionSpec::default()
        },
        state: SessionState::Running,
        applied_seq: 0,
        stop_cause: None,
        agents: BTreeMap::from([("a1".to_owned(), fake_root("es-reg"))]),
        pins: BTreeMap::new(),
        kit: None,
    };
    d.ctx.store().create_bare("s-reg", &meta).unwrap();
    *d.driver.listing.lock().unwrap() = vec![SandboxInfo {
        id: SandboxId::new("c1"),
        session: Some("s-reg".into()),
        state_dir: Some(d.ctx.registry().scope().digest.clone()),
        mounts: Vec::new(),
        running: true,
    }];

    // Re-registering tools is the first step of the reattach handshake,
    // before any resuming send; it must adopt like send does.
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;
    send_req(
        &mut client,
        "c1",
        &Request::ToolRegister(ToolRegister {
            session: "s-reg".into(),
            tools: vec![ToolSpec {
                name: "lookup".into(),
                description: "echoes its arguments".into(),
                json_schema: json!({"type": "object"}),
                ask_first: None,
            }],
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert!(res.ok, "register failed: {res:?}");

    // The session now has a live task, and the discovered container was
    // quiesced before anything could exec in it.
    d.ctx.manager().session_state("s-reg").await.unwrap();
    let argvs = d.driver.exec_argvs("c1");
    assert_eq!(argvs[0][0], "sh");
    assert!(argvs[0][2].contains("kill -TERM"));
}

#[tokio::test]
async fn adoption_never_binds_another_deployments_container() {
    let d = core_daemon(SLOW_SCRIPT).await;

    // A stored session whose sid another deployment's container also
    // carries: adoption must not bind, quiesce, or exec in it.
    let meta = SessionMeta {
        owner: None,
        lineage: None,
        ending: None,
        config: SessionSpec {
            engine: "fake".into(),
            model: Some("fake-1".into()),
            prompt: "recover me".into(),
            profiles: BTreeMap::from([("fake".into(), "default".into())]),
            ..SessionSpec::default()
        },
        state: SessionState::Running,
        applied_seq: 0,
        stop_cause: None,
        agents: BTreeMap::from([("a1".to_owned(), fake_root("es-foreign"))]),
        pins: BTreeMap::new(),
        kit: None,
    };
    d.ctx.store().create_bare("s-shared", &meta).unwrap();
    *d.driver.listing.lock().unwrap() = vec![SandboxInfo {
        id: SandboxId::new("c-foreign"),
        session: Some("s-shared".into()),
        state_dir: Some("ffffffffffff".into()),
        mounts: Vec::new(),
        running: true,
    }];

    d.ctx.adopt_session("s-shared").await.unwrap();
    assert_eq!(
        d.ctx.registry().binding("s-shared"),
        None,
        "the foreign container was never bound"
    );
    assert!(
        d.driver.exec_argvs("c-foreign").is_empty(),
        "the foreign container was never quiesced"
    );
}

#[tokio::test]
async fn image_build_names_the_missing_state_context() {
    let d = core_daemon(FAST_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;

    send_req(&mut client, "c1", &Request::ImageBuild(ImageBuild {})).await;
    let res = next_res(&mut client).await;
    assert_eq!(error_code(&res), ErrorCode::Sandbox);
    let expected = d.dir.path().join("state/image");
    let message = res.error.unwrap().message;
    assert!(
        message.contains(expected.to_str().unwrap()),
        "the error does not name the state context: {message}"
    );
}

#[tokio::test]
async fn image_fetch_rejects_a_version_without_an_engine() {
    let d = core_daemon(FAST_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;

    send_req(
        &mut client,
        "c1",
        &Request::ImageFetch(ImageFetch {
            engine: None,
            version: Some("2.1.201".into()),
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert_eq!(error_code(&res), ErrorCode::Invalid);
}

#[tokio::test]
async fn image_fetch_rejects_an_engine_with_no_binary_channel() {
    let d = core_daemon(FAST_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;

    // The fake engine has no release channel and no pin, whether or not
    // an explicit version is named.
    for (id, version) in [("c1", None), ("c2", Some("1.0.0".to_owned()))] {
        send_req(
            &mut client,
            id,
            &Request::ImageFetch(ImageFetch {
                engine: Some("fake".into()),
                version,
            }),
        )
        .await;
        let res = next_res(&mut client).await;
        assert_eq!(error_code(&res), ErrorCode::Invalid, "{res:?}");
    }
}

#[tokio::test]
async fn delete_refuses_a_live_session_and_removes_a_finished_one() {
    let d = core_daemon(SLOW_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;
    let sid = create_session(&mut client).await;

    // The first turn is still running.
    send_req(
        &mut client,
        "c2",
        &Request::SessionDelete(SessionDelete {
            session: sid.clone(),
        }),
    )
    .await;
    let mut events = Vec::new();
    let res = next_res_collecting(&mut client, &mut events).await;
    assert_eq!(error_code(&res), ErrorCode::Conflict);

    wait_state_frame(&mut client, "completed").await;
    send_req(
        &mut client,
        "c3",
        &Request::SessionDelete(SessionDelete {
            session: sid.clone(),
        }),
    )
    .await;
    let res = next_res_collecting(&mut client, &mut events).await;
    assert!(res.ok, "delete failed: {res:?}");

    // The session is gone from the store.
    send_req(
        &mut client,
        "c4",
        &Request::SessionAttach(SessionAttach {
            session: sid,
            after_seq: 0,
        }),
    )
    .await;
    let res = next_res_collecting(&mut client, &mut events).await;
    assert_eq!(error_code(&res), ErrorCode::NotFound);
    send_req(
        &mut client,
        "c5",
        &Request::SessionList(SessionList { filter: None }),
    )
    .await;
    let res = next_res_collecting(&mut client, &mut events).await;
    assert!(res.ok);
    assert_eq!(res.data.unwrap(), json!({"sessions": []}));
}

#[tokio::test]
async fn profile_list_reports_materialized_profiles() {
    let d = core_daemon(FAST_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;
    create_session(&mut client).await;

    send_req(
        &mut client,
        "c2",
        &Request::ProfileList(ProfileList { engine: None }),
    )
    .await;
    let mut events = Vec::new();
    let res = next_res_collecting(&mut client, &mut events).await;
    assert!(res.ok, "profile.list failed: {res:?}");
    assert_eq!(
        res.data.unwrap(),
        json!({"profiles": [{"engine": "fake", "name": "default", "kind": "oauth"}]})
    );
}

#[tokio::test]
async fn profile_create_conflicts_on_an_existing_profile_and_rejects_bad_input() {
    let d = core_daemon(FAST_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;

    let create = |name: &str| {
        Request::ProfileCreate(ProfileCreate {
            engine: "fake".into(),
            name: name.into(),
            kind: None,
        })
    };
    send_req(&mut client, "c1", &create("work")).await;
    let res = next_res(&mut client).await;
    assert!(res.ok, "create failed: {res:?}");
    assert!(res.data.is_none(), "create echoes nothing: {res:?}");
    // The directory a login or mount would use is materialized.
    assert!(d.dir.path().join("state/profiles/fake/work").is_dir());

    send_req(&mut client, "c2", &create("work")).await;
    let res = next_res(&mut client).await;
    assert_eq!(error_code(&res), ErrorCode::Conflict);

    send_req(&mut client, "c3", &create("bad/name")).await;
    let res = next_res(&mut client).await;
    assert_eq!(error_code(&res), ErrorCode::Invalid);

    send_req(
        &mut client,
        "c4",
        &Request::ProfileCreate(ProfileCreate {
            engine: "ghost".into(),
            name: "work".into(),
            kind: None,
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert_eq!(error_code(&res), ErrorCode::Invalid);
}

#[tokio::test]
async fn profile_list_reports_each_profiles_kind() {
    let d = core_daemon(FAST_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;

    send_req(
        &mut client,
        "c1",
        &Request::ProfileCreate(ProfileCreate {
            engine: "fake".into(),
            name: "auth".into(),
            kind: None,
        }),
    )
    .await;
    assert!(next_res(&mut client).await.ok);
    send_req(
        &mut client,
        "c2",
        &Request::ProfileCreate(ProfileCreate {
            engine: "fake".into(),
            name: "keys".into(),
            kind: Some(ProfileKind::Env),
        }),
    )
    .await;
    assert!(next_res(&mut client).await.ok);

    send_req(
        &mut client,
        "c3",
        &Request::ProfileList(ProfileList { engine: None }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert!(res.ok, "profile.list failed: {res:?}");
    assert_eq!(
        res.data.unwrap(),
        json!({"profiles": [
            {"engine": "fake", "name": "auth", "kind": "oauth"},
            {"engine": "fake", "name": "keys", "kind": "env"},
        ]})
    );
}

#[tokio::test]
async fn profile_set_env_replaces_the_map_and_profile_env_reports_names_only() {
    let d = core_daemon(FAST_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;

    send_req(
        &mut client,
        "c1",
        &Request::ProfileCreate(ProfileCreate {
            engine: "fake".into(),
            name: "keys".into(),
            kind: Some(ProfileKind::Env),
        }),
    )
    .await;
    assert!(next_res(&mut client).await.ok);

    let set_env = |env: &[(&str, &str)]| {
        Request::ProfileSetEnv(ProfileSetEnv {
            engine: "fake".into(),
            name: "keys".into(),
            env: env
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                .collect(),
        })
    };
    let get_env = Request::ProfileEnv(ProfileEnv {
        engine: "fake".into(),
        name: "keys".into(),
    });

    send_req(
        &mut client,
        "c2",
        &set_env(&[("A", "secret-1"), ("B", "secret-2")]),
    )
    .await;
    let res = next_res(&mut client).await;
    assert!(res.ok, "set_env failed: {res:?}");
    assert!(res.data.is_none(), "set_env echoes nothing: {res:?}");

    // Key names only, sorted; the values never appear on the wire.
    send_req(&mut client, "c3", &get_env).await;
    let res = next_res(&mut client).await;
    assert!(res.ok, "profile.env failed: {res:?}");
    assert_eq!(res.data.unwrap(), json!({"keys": ["A", "B"]}));

    // A second set replaces the whole map: the old keys are gone.
    send_req(&mut client, "c4", &set_env(&[("C", "secret-3")])).await;
    assert!(next_res(&mut client).await.ok);
    send_req(&mut client, "c5", &get_env).await;
    let res = next_res(&mut client).await;
    assert_eq!(res.data.unwrap(), json!({"keys": ["C"]}));

    // The stored kind survives every replace.
    send_req(
        &mut client,
        "c6",
        &Request::ProfileList(ProfileList {
            engine: Some("fake".into()),
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert_eq!(
        res.data.unwrap(),
        json!({"profiles": [{"engine": "fake", "name": "keys", "kind": "env"}]})
    );
}

#[tokio::test]
async fn profile_set_env_rejects_reserved_and_unparseable_base_url_keys_by_name() {
    let engine: Arc<dyn Engine> =
        common_fake::ScriptEngine::new(&[]).with_base_url_keys(&["FAKE_BASE_URL"]);
    let d = daemon_with(vec![engine]).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;

    send_req(
        &mut client,
        "c1",
        &Request::ProfileCreate(ProfileCreate {
            engine: "fake".into(),
            name: "keys".into(),
            kind: Some(ProfileKind::Env),
        }),
    )
    .await;
    assert!(next_res(&mut client).await.ok);

    let set_env = |name: &str, key: &str, value: &str| {
        Request::ProfileSetEnv(ProfileSetEnv {
            engine: "fake".into(),
            name: name.into(),
            env: BTreeMap::from([(key.to_owned(), value.to_owned())]),
        })
    };

    // An adapter-declared reserved key, refused by name.
    send_req(&mut client, "c2", &set_env("keys", fake::SCRIPT_ENV, "x")).await;
    let res = next_res(&mut client).await;
    assert_eq!(error_code(&res), ErrorCode::Invalid);
    assert!(
        res.error
            .as_ref()
            .unwrap()
            .message
            .contains(fake::SCRIPT_ENV),
        "rejection must name the key: {res:?}"
    );

    // The core's reserved keys, same shape.
    for key in ["HTTP_PROXY", "CTX_GUARD"] {
        send_req(&mut client, "c3", &set_env("keys", key, "1")).await;
        let res = next_res(&mut client).await;
        assert_eq!(error_code(&res), ErrorCode::Invalid);
        assert!(res.error.as_ref().unwrap().message.contains(key));
    }

    // An unparseable value in a declared base-URL key, refused by name.
    send_req(
        &mut client,
        "c4",
        &set_env("keys", "FAKE_BASE_URL", "not a url"),
    )
    .await;
    let res = next_res(&mut client).await;
    assert_eq!(error_code(&res), ErrorCode::Invalid);
    assert!(
        res.error
            .as_ref()
            .unwrap()
            .message
            .contains("FAKE_BASE_URL"),
        "rejection must name the key: {res:?}"
    );

    // A parseable base URL is accepted.
    send_req(
        &mut client,
        "c5",
        &set_env("keys", "FAKE_BASE_URL", "https://proxy.example"),
    )
    .await;
    assert!(next_res(&mut client).await.ok);

    // An unknown profile is not_found; an unknown engine is invalid.
    send_req(&mut client, "c6", &set_env("ghost", "A", "1")).await;
    let res = next_res(&mut client).await;
    assert_eq!(error_code(&res), ErrorCode::NotFound);
    send_req(
        &mut client,
        "c7",
        &Request::ProfileSetEnv(ProfileSetEnv {
            engine: "ghost".into(),
            name: "keys".into(),
            env: BTreeMap::new(),
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert_eq!(error_code(&res), ErrorCode::Invalid);
}

#[tokio::test]
async fn opencode_profile_set_env_rejects_the_reserved_floor_and_accepts_the_auth_key() {
    let d = core_daemon(FAST_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;

    send_req(
        &mut client,
        "c1",
        &Request::ProfileCreate(ProfileCreate {
            engine: "opencode".into(),
            name: "keys".into(),
            kind: Some(ProfileKind::Env),
        }),
    )
    .await;
    assert!(next_res(&mut client).await.ok);

    let set_env = |key: &str, value: &str| {
        Request::ProfileSetEnv(ProfileSetEnv {
            engine: "opencode".into(),
            name: "keys".into(),
            env: BTreeMap::from([(key.to_owned(), value.to_owned())]),
        })
    };

    // The adapter's own env floor, refused by name: the shadow-home
    // mount and the inline config carrier.
    for key in ["HOME", "OPENCODE_CONFIG_CONTENT"] {
        send_req(&mut client, "c2", &set_env(key, "x")).await;
        let res = next_res(&mut client).await;
        assert_eq!(error_code(&res), ErrorCode::Invalid, "{key}: {res:?}");
        assert!(
            res.error.as_ref().unwrap().message.contains(key),
            "rejection must name the key: {res:?}"
        );
    }

    // The auth key env-kind profiles exist to set stays unreserved.
    send_req(&mut client, "c3", &set_env("OPENROUTER_API_KEY", "sk-or-x")).await;
    assert!(next_res(&mut client).await.ok);
}

#[tokio::test]
async fn grok_profile_set_env_rejects_the_reserved_floor_and_accepts_the_auth_key() {
    let d = core_daemon(FAST_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;

    send_req(
        &mut client,
        "c1",
        &Request::ProfileCreate(ProfileCreate {
            engine: "grok".into(),
            name: "keys".into(),
            kind: Some(ProfileKind::Env),
        }),
    )
    .await;
    assert!(next_res(&mut client).await.ok);

    let set_env = |key: &str, value: &str| {
        Request::ProfileSetEnv(ProfileSetEnv {
            engine: "grok".into(),
            name: "keys".into(),
            env: BTreeMap::from([(key.to_owned(), value.to_owned())]),
        })
    };

    // The adapter's own env floor, refused by name: the home pair the
    // exec sets, the auth and config overlays, the log redirect, and
    // the lowercase proxy leg the engine's HTTP stack reads.
    for key in [
        "HOME",
        "GROK_HOME",
        "GROK_AUTH",
        "GROK_CONFIG",
        "RUST_LOG",
        "https_proxy",
    ] {
        send_req(&mut client, "c2", &set_env(key, "x")).await;
        let res = next_res(&mut client).await;
        assert_eq!(error_code(&res), ErrorCode::Invalid, "{key}: {res:?}");
        assert!(
            res.error.as_ref().unwrap().message.contains(key),
            "rejection must name the key: {res:?}"
        );
    }

    // The auth key env-kind profiles exist to set stays unreserved.
    send_req(&mut client, "c3", &set_env("XAI_API_KEY", "xai-x")).await;
    assert!(next_res(&mut client).await.ok);
}

#[tokio::test]
async fn antigravity_profile_set_env_rejects_the_reserved_floor_and_accepts_the_auth_pair() {
    let d = core_daemon(FAST_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;
    create_env_profile(&mut client, "antigravity", "keys", &[]).await;

    let set_env = |key: &str, value: &str| {
        Request::ProfileSetEnv(ProfileSetEnv {
            engine: "antigravity".into(),
            name: "keys".into(),
            env: BTreeMap::from([(key.to_owned(), value.to_owned())]),
        })
    };
    for key in [
        "HOME",
        "AGY_CLI_DISABLE_AUTO_UPDATE",
        "AGY_CLI_AUTO_COMPACT_OVERRIDE",
        "AGY_ADC_AUTH",
        "AGY_UNIFIED_LOGIN",
        "AGY_CLI_MODEL_API_MAX_RETRIES",
    ] {
        send_req(&mut client, "c1", &set_env(key, "x")).await;
        let res = next_res(&mut client).await;
        assert_eq!(error_code(&res), ErrorCode::Invalid, "{key}: {res:?}");
        assert!(
            res.error.as_ref().unwrap().message.contains(key),
            "rejection must name the key: {res:?}"
        );
    }
    for (key, value) in [
        ("GEMINI_API_KEY", "key-test"),
        ("GOOGLE_GEMINI_BASE_URL", "https://gemini-proxy.example"),
    ] {
        send_req(&mut client, "c2", &set_env(key, value)).await;
        let res = next_res(&mut client).await;
        assert!(res.ok, "{key}: {res:?}");
    }
}

#[tokio::test]
async fn profile_env_is_not_found_on_a_missing_profile() {
    let d = core_daemon(FAST_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;

    send_req(
        &mut client,
        "c1",
        &Request::ProfileEnv(ProfileEnv {
            engine: "fake".into(),
            name: "ghost".into(),
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert_eq!(error_code(&res), ErrorCode::NotFound);
}

#[tokio::test]
async fn profile_delete_removes_the_sibling_env_file_and_a_recreate_starts_clean() {
    let d = core_daemon(FAST_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;

    send_req(
        &mut client,
        "c1",
        &Request::ProfileCreate(ProfileCreate {
            engine: "fake".into(),
            name: "keys".into(),
            kind: Some(ProfileKind::Env),
        }),
    )
    .await;
    assert!(next_res(&mut client).await.ok);
    send_req(
        &mut client,
        "c2",
        &Request::ProfileSetEnv(ProfileSetEnv {
            engine: "fake".into(),
            name: "keys".into(),
            env: BTreeMap::from([("A".to_owned(), "secret".to_owned())]),
        }),
    )
    .await;
    assert!(next_res(&mut client).await.ok);
    let env_file = d.dir.path().join("state/profiles/fake/keys.env.json");
    assert!(env_file.is_file());

    send_req(
        &mut client,
        "c3",
        &Request::ProfileDelete(ProfileDelete {
            engine: "fake".into(),
            name: "keys".into(),
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert!(res.ok, "delete failed: {res:?}");
    assert!(!env_file.exists(), "the sibling env file must go too");
    assert!(!d.dir.path().join("state/profiles/fake/keys").exists());

    // A recreated profile inherits neither kind nor env.
    send_req(
        &mut client,
        "c4",
        &Request::ProfileCreate(ProfileCreate {
            engine: "fake".into(),
            name: "keys".into(),
            kind: None,
        }),
    )
    .await;
    assert!(next_res(&mut client).await.ok);
    send_req(
        &mut client,
        "c5",
        &Request::ProfileList(ProfileList {
            engine: Some("fake".into()),
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert_eq!(
        res.data.unwrap(),
        json!({"profiles": [{"engine": "fake", "name": "keys", "kind": "oauth"}]})
    );
    send_req(
        &mut client,
        "c6",
        &Request::ProfileEnv(ProfileEnv {
            engine: "fake".into(),
            name: "keys".into(),
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert_eq!(res.data.unwrap(), json!({"keys": []}));
}

#[tokio::test]
async fn an_unsupported_login_answers_unsupported_and_unknown_flows_not_found() {
    let d = core_daemon(FAST_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;

    // The claude adapter supports only the oauth login method.
    send_req(
        &mut client,
        "c1",
        &Request::EngineLogin(EngineLogin {
            engine: "claude".into(),
            profile: "default".into(),
            method: "token".into(),
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert_eq!(error_code(&res), ErrorCode::Unsupported);
    // The refusal comes from the adapter, after the profile it would log
    // in to got its links.
    assert_eq!(
        std::fs::read_link(d.dir.path().join("state/profiles/claude/default/sessions")).unwrap(),
        Path::new("/ctx/engine/claude/sessions")
    );

    send_req(
        &mut client,
        "c2",
        &Request::LoginInput(LoginInput {
            login_id: "l999".into(),
            value: "code".into(),
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert_eq!(error_code(&res), ErrorCode::NotFound);

    send_req(
        &mut client,
        "c2b",
        &Request::LoginCancel(LoginCancel {
            login_id: "l999".into(),
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert_eq!(error_code(&res), ErrorCode::NotFound);

    // The rest of the engine management family stays unsupported.
    send_req(
        &mut client,
        "c3",
        &Request::EngineHealth(EngineHealth {
            engine: "fake".into(),
            profile: None,
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert_eq!(error_code(&res), ErrorCode::Unsupported);
}

#[tokio::test]
async fn engine_models_answers_the_adapter_list_for_the_default_profile() {
    let d = core_daemon(FAST_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;

    send_req(
        &mut client,
        "c1",
        &Request::EngineModels(EngineModels {
            engine: "fake".into(),
            profile: None,
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert!(res.ok, "engine.models failed: {res:?}");
    assert_eq!(
        res.data.unwrap(),
        json!({
            "engine": "fake",
            "profile": "default",
            "models": [{"id": "fake-1", "display_name": "Fake 1"}],
        })
    );

    send_req(
        &mut client,
        "c2",
        &Request::EngineModels(EngineModels {
            engine: "nope".into(),
            profile: None,
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert_eq!(error_code(&res), ErrorCode::Invalid);
}

#[tokio::test]
async fn engine_logout_discards_the_default_profiles_credentials() {
    let d = core_daemon(FAST_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;

    // A logged-in default profile, as a fake login flow leaves it.
    let profile_dir = d.dir.path().join("state/profiles/fake/default");
    std::fs::create_dir_all(&profile_dir).unwrap();
    std::fs::write(profile_dir.join(fake::CREDENTIALS_FILE), "ok").unwrap();

    // An absent profile field targets the default profile; the ok
    // carries no data.
    send_req(
        &mut client,
        "c1",
        &Request::EngineLogout(EngineLogout {
            engine: "fake".into(),
            profile: None,
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert!(res.ok, "engine.logout failed: {res:?}");
    assert!(res.data.is_none(), "unexpected data: {res:?}");
    assert!(!profile_dir.join(fake::CREDENTIALS_FILE).exists());

    // The credentials are gone, so the profile reads unauthenticated.
    // The exact shape also proves the fake engine reports no account
    // email: the optional field stays off the wire.
    send_req(
        &mut client,
        "c2",
        &Request::EngineStatus(EngineStatus {
            engine: "fake".into(),
            profile: Some("default".into()),
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert!(res.ok, "engine.status failed: {res:?}");
    assert_eq!(
        res.data.unwrap(),
        json!({"engine": "fake", "profiles": [{"name": "default", "status": "unauthenticated"}]})
    );

    // Logging out the logged-out profile stays ok.
    send_req(
        &mut client,
        "c3",
        &Request::EngineLogout(EngineLogout {
            engine: "fake".into(),
            profile: None,
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert!(res.ok, "repeated engine.logout failed: {res:?}");
}

#[tokio::test]
async fn engine_status_carries_the_account_identity_the_engine_reports() {
    let d = fake_daemon(
        FakeEngine::new(FAST_SCRIPT)
            .with_login_code(LOGIN_CODE)
            .with_account(AccountInfo {
                email: Some("dev@example.com".into()),
                plan: Some("plus".into()),
                paid_until: Some("2027-01-01T00:00:00Z".into()),
                subscribed_since: Some("2026-01-01T00:00:00Z".into()),
            }),
    )
    .await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;

    let profile_dir = d.dir.path().join("state/profiles/fake/default");
    std::fs::create_dir_all(&profile_dir).unwrap();
    std::fs::write(profile_dir.join(fake::CREDENTIALS_FILE), "ok").unwrap();

    send_req(
        &mut client,
        "c1",
        &Request::EngineStatus(EngineStatus {
            engine: "fake".into(),
            profile: Some("default".into()),
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert!(res.ok, "engine.status failed: {res:?}");
    assert_eq!(
        res.data.unwrap(),
        json!({"engine": "fake", "profiles": [{
            "name": "default",
            "status": "authenticated",
            "email": "dev@example.com",
            "plan": "plus",
            "paid_until": "2027-01-01T00:00:00Z",
            "subscribed_since": "2026-01-01T00:00:00Z",
        }]})
    );
}

#[tokio::test]
async fn engine_logout_is_a_no_op_on_a_missing_profile_and_invalid_on_an_unknown_engine() {
    let d = core_daemon(FAST_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;

    send_req(
        &mut client,
        "c1",
        &Request::EngineLogout(EngineLogout {
            engine: "fake".into(),
            profile: Some("ghost".into()),
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert!(res.ok, "engine.logout failed: {res:?}");

    send_req(
        &mut client,
        "c2",
        &Request::EngineLogout(EngineLogout {
            engine: "nope".into(),
            profile: None,
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert_eq!(error_code(&res), ErrorCode::Invalid);
}

/// Creates an env-kind profile over the wire and replaces its env map.
async fn create_env_profile<T: AsyncRead + AsyncWrite + Unpin>(
    client: &mut Client<T>,
    engine: &str,
    name: &str,
    env: &[(&str, &str)],
) {
    send_req(
        client,
        "env-create",
        &Request::ProfileCreate(ProfileCreate {
            engine: engine.into(),
            name: name.into(),
            kind: Some(ProfileKind::Env),
        }),
    )
    .await;
    let res = next_res(client).await;
    assert!(res.ok, "profile.create failed: {res:?}");
    if env.is_empty() {
        return;
    }
    send_req(
        client,
        "env-set",
        &Request::ProfileSetEnv(ProfileSetEnv {
            engine: engine.into(),
            name: name.into(),
            env: env
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                .collect(),
        }),
    )
    .await;
    let res = next_res(client).await;
    assert!(res.ok, "profile.set_env failed: {res:?}");
}

#[tokio::test]
async fn profile_create_validates_the_kind_against_the_engines_declaration() {
    let d = core_daemon(FAST_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;

    // opencode declares env alone: the wire-default oauth kind and an
    // explicit oauth request both fail invalid naming the supported
    // kinds, and neither materializes the profile.
    for kind in [None, Some(ProfileKind::Oauth)] {
        send_req(
            &mut client,
            "c1",
            &Request::ProfileCreate(ProfileCreate {
                engine: "opencode".into(),
                name: "work".into(),
                kind,
            }),
        )
        .await;
        let res = next_res(&mut client).await;
        assert_eq!(error_code(&res), ErrorCode::Invalid, "{res:?}");
        let message = &res.error.as_ref().unwrap().message;
        assert!(
            message.contains("oauth") && message.contains("supported kinds: env"),
            "{res:?}"
        );
    }
    assert!(!d.dir.path().join("state/profiles/opencode/work").exists());

    // The declared kind passes.
    send_req(
        &mut client,
        "c2",
        &Request::ProfileCreate(ProfileCreate {
            engine: "opencode".into(),
            name: "work".into(),
            kind: Some(ProfileKind::Env),
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert!(res.ok, "profile.create failed: {res:?}");

    // Engines declaring both kinds still take the defaulted oauth.
    for (engine, entry) in [
        ("claude", "sessions"),
        ("codex", "sessions"),
        ("grok", "sessions"),
        ("antigravity", ".gemini/antigravity-cli/conversations"),
    ] {
        send_req(
            &mut client,
            "c3",
            &Request::ProfileCreate(ProfileCreate {
                engine: engine.into(),
                name: "work".into(),
                kind: None,
            }),
        )
        .await;
        let res = next_res(&mut client).await;
        assert!(res.ok, "{engine}: profile.create failed: {res:?}");
        let profile = d
            .dir
            .path()
            .join("state/profiles")
            .join(engine)
            .join("work");
        assert_eq!(
            std::fs::read_link(profile.join(entry)).unwrap(),
            Path::new("/ctx/engine").join(engine).join(entry)
        );
    }

    // grok and antigravity declare both kinds, so each passes explicitly.
    for engine in ["grok", "antigravity"] {
        for (name, kind) in [("browser", ProfileKind::Oauth), ("keys", ProfileKind::Env)] {
            send_req(
                &mut client,
                "c4",
                &Request::ProfileCreate(ProfileCreate {
                    engine: engine.into(),
                    name: name.into(),
                    kind: Some(kind),
                }),
            )
            .await;
            let res = next_res(&mut client).await;
            assert!(res.ok, "{engine} {name}: profile.create failed: {res:?}");
        }
    }
}

#[tokio::test]
async fn engine_login_on_an_oauth_less_engine_is_invalid_and_materializes_nothing() {
    let d = core_daemon(FAST_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;

    // opencode declares env alone: a login naming a profile that does
    // not exist yet is refused invalid without minting the
    // oauth-by-absence profile the kind gate at profile.create refuses.
    send_req(
        &mut client,
        "l1",
        &Request::EngineLogin(EngineLogin {
            engine: "opencode".into(),
            profile: "fresh".into(),
            method: "oauth".into(),
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert_eq!(error_code(&res), ErrorCode::Invalid, "{res:?}");
    assert!(
        res.error
            .as_ref()
            .unwrap()
            .message
            .contains("no login flow"),
        "{res:?}"
    );
    assert!(!d.dir.path().join("state/profiles/opencode/fresh").exists());
}

#[tokio::test]
async fn engine_login_on_an_oauth_grok_profile_reaches_the_adapter() {
    let d = core_daemon(FAST_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;

    send_req(
        &mut client,
        "c1",
        &Request::ProfileCreate(ProfileCreate {
            engine: "grok".into(),
            name: "work".into(),
            kind: Some(ProfileKind::Oauth),
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert!(res.ok, "profile.create failed: {res:?}");

    // The oauth kind gate passes and the request lands in the adapter,
    // which rejects a method grok does not offer. The grok adapter
    // supports only the device-auth login method.
    send_req(
        &mut client,
        "c2",
        &Request::EngineLogin(EngineLogin {
            engine: "grok".into(),
            profile: "work".into(),
            method: "token".into(),
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert_eq!(error_code(&res), ErrorCode::Unsupported, "{res:?}");
    assert!(
        res.error
            .as_ref()
            .unwrap()
            .message
            .contains("login method token"),
        "{res:?}"
    );
}

/// Puts the pinned antigravity binary into the cache, so that nothing is
/// fetched.
fn seed_antigravity(state: &Path) {
    let dir = state.join("image/bin/antigravity").join(ANTIGRAVITY_PIN);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("antigravity"), "binary").unwrap();
    let record = json!({"version": ANTIGRAVITY_PIN, "size": 6, "checksum": "seeded",
        "companions": []});
    std::fs::write(dir.join("meta.json"), record.to_string()).unwrap();
}

/// A login, the listing, the report and a logout over the socket, on the
/// engine as the daemon builds it.
#[tokio::test]
async fn an_antigravity_profile_is_managed_over_the_socket() {
    const LINK: &str = "https://accounts.google.com/o/oauth2/auth?state=s1";
    let d = core_daemon(FAST_SCRIPT).await;
    seed_antigravity(&d.dir.path().join("state"));
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;
    let login = |method: &str| {
        Request::EngineLogin(EngineLogin {
            engine: "antigravity".into(),
            profile: "work".into(),
            method: method.into(),
        })
    };
    let profile = Some("work".to_owned());
    let engine = "antigravity".to_owned();

    send_req(&mut client, "c1", &login("token")).await;
    let res = next_res(&mut client).await;
    assert_eq!(error_code(&res), ErrorCode::Unsupported, "{res:?}");

    let token = "state/profiles/antigravity/work/.gemini/antigravity-cli/antigravity-oauth-token";
    let token = d.dir.path().join(token);
    let saved = json!({"token": {"access_token": "AT-1", "refresh_token": "RT-1",
        "expiry": "2099-01-01T00:00:00Z"}, "id_token_email": "dev@example.com"});
    let report = json!({"groups": [{"name": "Gemini Models", "buckets": [
        {"id": "gemini-5h", "window": "5h", "remaining_fraction": 0.75}]}]});
    d.driver.queue_engine_scripts([
        format!(
            "Open this link:\n\n  {LINK}\n\n#stdin\n#write {} {saved}\nLogged in as \
             dev@example.com.\n",
            token.display()
        ),
        "gemini-3.6-flash-low\tGemini 3.6 Flash (Low)\n".to_owned(),
        format!(
            "{}\n",
            json!({"command": {"name": "usage", "data": report}})
        ),
    ]);

    send_req(&mut client, "c2", &login("oauth")).await;
    let res = next_res(&mut client).await;
    assert!(res.ok, "{res:?}");
    let login_id = res.data.unwrap()["login_id"].as_str().unwrap().to_owned();
    let prompt = next_event(&mut client).await;
    assert_eq!(prompt.r#type, "login.prompt");
    assert_eq!(prompt.data["url"], json!(LINK));
    let value = "4/0Asynthetic-code".to_owned();
    let input = Request::LoginInput(LoginInput { login_id, value });
    send_req(&mut client, "c3", &input).await;
    let mut events = Vec::new();
    let res = next_res_collecting(&mut client, &mut events).await;
    assert!(res.ok, "{res:?}");
    let done = match events.pop() {
        Some(done) => done,
        None => next_event(&mut client).await,
    };
    assert_eq!(done.r#type, "login.done");
    assert_eq!(done.data["ok"], json!(true), "{done:?}");

    let status = Request::EngineStatus(EngineStatus {
        engine: engine.clone(),
        profile: profile.clone(),
    });
    let models = Request::EngineModels(EngineModels {
        engine: engine.clone(),
        profile: profile.clone(),
    });
    let usage = Request::EngineUsage(EngineUsage {
        engine: engine.clone(),
        profile: profile.clone(),
    });
    let logout = Request::EngineLogout(EngineLogout { engine, profile });
    let mut ask = async |request: &Request| {
        send_req(&mut client, "c4", request).await;
        next_res(&mut client).await
    };
    let row = |status: &str| json!({"name": "work", "status": status});
    let mut logged_in = row("authenticated");
    logged_in["email"] = json!("dev@example.com");
    assert_eq!(
        ask(&status).await.data.unwrap()["profiles"],
        json!([logged_in])
    );
    assert_eq!(
        ask(&models).await.data.unwrap()["models"],
        json!([{"id": "gemini-3.6-flash-low", "display_name": "Gemini 3.6 Flash (Low)"}])
    );
    assert_eq!(ask(&usage).await.data.unwrap()["usage"], report);

    let res = ask(&logout).await;
    assert!(res.ok, "{res:?}");
    assert!(!token.exists());
    assert_eq!(
        ask(&status).await.data.unwrap()["profiles"],
        json!([row("unauthenticated")])
    );
    // Nothing is served from before the logout.
    for request in [&models, &usage] {
        let res = ask(request).await;
        assert_eq!(error_code(&res), ErrorCode::Engine, "{res:?}");
    }
    assert_eq!(d.driver.destroyed_ids(), ["sb1", "sb2", "sb3"]);
}

#[tokio::test]
async fn engine_login_is_invalid_on_an_env_profile() {
    let d = core_daemon(FAST_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;

    for (engine, method) in [
        ("claude", "oauth"),
        ("codex", "device-auth"),
        ("opencode", "oauth"),
        ("grok", "device-auth"),
        ("antigravity", "oauth"),
    ] {
        create_env_profile(&mut client, engine, "keys", &[]).await;
        send_req(
            &mut client,
            "c1",
            &Request::EngineLogin(EngineLogin {
                engine: engine.into(),
                profile: "keys".into(),
                method: method.into(),
            }),
        )
        .await;
        let res = next_res(&mut client).await;
        assert_eq!(error_code(&res), ErrorCode::Invalid, "{engine}: {res:?}");
        assert!(
            res.error.as_ref().unwrap().message.contains("login"),
            "{engine}: {res:?}"
        );
    }
}

#[tokio::test]
async fn engine_logout_is_invalid_on_an_env_profile_and_keeps_its_env() {
    let d = core_daemon(FAST_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;

    for (engine, key) in [("claude", "ANTHROPIC_API_KEY"), ("codex", "OPENAI_API_KEY")] {
        create_env_profile(&mut client, engine, "keys", &[(key, "sk-test")]).await;
        send_req(
            &mut client,
            "c1",
            &Request::EngineLogout(EngineLogout {
                engine: engine.into(),
                profile: Some("keys".into()),
            }),
        )
        .await;
        let res = next_res(&mut client).await;
        assert_eq!(error_code(&res), ErrorCode::Invalid, "{engine}: {res:?}");

        // The refusal left the env map alone.
        send_req(
            &mut client,
            "c2",
            &Request::ProfileEnv(ProfileEnv {
                engine: engine.into(),
                name: "keys".into(),
            }),
        )
        .await;
        let res = next_res(&mut client).await;
        assert_eq!(res.data.unwrap(), json!({"keys": [key]}), "{engine}");
    }
}

#[tokio::test]
async fn engine_usage_is_unsupported_on_an_env_profile() {
    let d = core_daemon(FAST_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;

    for engine in ["claude", "codex", "antigravity"] {
        create_env_profile(&mut client, engine, "keys", &[]).await;
        send_req(
            &mut client,
            "c1",
            &Request::EngineUsage(EngineUsage {
                engine: engine.into(),
                profile: Some("keys".into()),
            }),
        )
        .await;
        let res = next_res(&mut client).await;
        assert_eq!(
            error_code(&res),
            ErrorCode::Unsupported,
            "{engine}: {res:?}"
        );
        assert!(
            res.error.as_ref().unwrap().message.contains("env profile"),
            "{engine}: {res:?}"
        );
    }
}

#[tokio::test]
async fn engine_models_is_unsupported_on_an_env_profile() {
    let d = core_daemon(FAST_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;

    for engine in ["claude", "codex"] {
        create_env_profile(&mut client, engine, "keys", &[]).await;
        send_req(
            &mut client,
            "c1",
            &Request::EngineModels(EngineModels {
                engine: engine.into(),
                profile: Some("keys".into()),
            }),
        )
        .await;
        let res = next_res(&mut client).await;
        assert_eq!(
            error_code(&res),
            ErrorCode::Unsupported,
            "{engine}: {res:?}"
        );
        assert!(
            res.error.as_ref().unwrap().message.contains("env profile"),
            "{engine}: {res:?}"
        );
    }
}

#[tokio::test]
async fn engine_status_reads_an_env_profiles_auth_from_its_env_map() {
    let d = core_daemon(FAST_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;

    // Any declared auth key suffices; an empty value or an undeclared
    // key does not authenticate.
    let cases = [
        (
            "claude",
            "primary",
            "ANTHROPIC_API_KEY",
            "sk-test",
            "authenticated",
        ),
        (
            "claude",
            "token",
            "CLAUDE_CODE_OAUTH_TOKEN",
            "tok",
            "authenticated",
        ),
        (
            "claude",
            "blank",
            "ANTHROPIC_API_KEY",
            "",
            "unauthenticated",
        ),
        ("claude", "other", "SOME_OTHER_KEY", "x", "unauthenticated"),
        (
            "codex",
            "primary",
            "OPENAI_API_KEY",
            "sk-test",
            "authenticated",
        ),
        ("codex", "alt", "CODEX_API_KEY", "sk-test", "authenticated"),
        ("codex", "blank", "OPENAI_API_KEY", "", "unauthenticated"),
        (
            "opencode",
            "primary",
            "OPENROUTER_API_KEY",
            "sk-test",
            "authenticated",
        ),
        (
            "opencode",
            "blank",
            "OPENROUTER_API_KEY",
            "",
            "unauthenticated",
        ),
        ("grok", "primary", "XAI_API_KEY", "sk-test", "authenticated"),
        ("grok", "blank", "XAI_API_KEY", "", "unauthenticated"),
        (
            "antigravity",
            "primary",
            "GEMINI_API_KEY",
            "key-test",
            "authenticated",
        ),
        (
            "antigravity",
            "blank",
            "GEMINI_API_KEY",
            "",
            "unauthenticated",
        ),
    ];
    for (engine, name, key, value, status) in cases {
        create_env_profile(&mut client, engine, name, &[(key, value)]).await;
        send_req(
            &mut client,
            "c1",
            &Request::EngineStatus(EngineStatus {
                engine: engine.into(),
                profile: Some(name.into()),
            }),
        )
        .await;
        let res = next_res(&mut client).await;
        assert!(res.ok, "{engine}/{name}: engine.status failed: {res:?}");
        // The exact shape also pins the account fields empty: none of
        // the optional fields reach the wire.
        assert_eq!(
            res.data.unwrap(),
            json!({"engine": engine, "profiles": [{"name": name, "status": status}]}),
            "{engine}/{name}"
        );
    }
}

#[tokio::test]
async fn engine_status_sweeps_env_profiles_beside_oauth_profiles() {
    let d = core_daemon(FAST_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;

    // An oauth profile with live credential artifacts and an account
    // identity.
    send_req(
        &mut client,
        "c1",
        &Request::ProfileCreate(ProfileCreate {
            engine: "claude".into(),
            name: "legacy".into(),
            kind: None,
        }),
    )
    .await;
    assert!(next_res(&mut client).await.ok);
    let legacy_dir = d.dir.path().join("state/profiles/claude/legacy");
    let credentials = json!({"claudeAiOauth": {
        "accessToken": "x",
        "refreshToken": "r",
        "expiresAt": 4_102_444_800_000_i64,
        "subscriptionType": "max",
    }});
    std::fs::write(
        legacy_dir.join(".credentials.json"),
        credentials.to_string(),
    )
    .unwrap();
    let config = json!({"oauthAccount": {
        "emailAddress": "dev@example.com",
        "subscriptionCreatedAt": "2026-01-05T12:00:00.000Z",
    }});
    std::fs::write(legacy_dir.join(".claude.json"), config.to_string()).unwrap();

    // Two env profiles beside it: one authenticated, one without any
    // auth key.
    create_env_profile(
        &mut client,
        "claude",
        "proxy",
        &[("ANTHROPIC_API_KEY", "sk-test")],
    )
    .await;
    create_env_profile(&mut client, "claude", "empty", &[]).await;

    send_req(
        &mut client,
        "c2",
        &Request::EngineStatus(EngineStatus {
            engine: "claude".into(),
            profile: None,
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert!(res.ok, "engine.status failed: {res:?}");
    assert_eq!(
        res.data.unwrap(),
        json!({"engine": "claude", "profiles": [
            {"name": "empty", "status": "unauthenticated"},
            {
                "name": "legacy",
                "status": "authenticated",
                "email": "dev@example.com",
                "plan": "max",
                "subscribed_since": "2026-01-05T12:00:00.000Z",
            },
            {"name": "proxy", "status": "authenticated"},
        ]})
    );
}

#[tokio::test]
async fn engine_status_reads_a_grok_oauth_profiles_artifact() {
    let d = core_daemon(FAST_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;

    // An oauth profile whose auth.json carries an unlapsed token, and
    // one that never logged in.
    for name in ["browser", "fresh"] {
        send_req(
            &mut client,
            "c1",
            &Request::ProfileCreate(ProfileCreate {
                engine: "grok".into(),
                name: name.into(),
                kind: Some(ProfileKind::Oauth),
            }),
        )
        .await;
        assert!(next_res(&mut client).await.ok);
    }
    let scopes = json!({"https://auth.x.ai::placeholder-client-id": {
        "key": "placeholder-access-token",
        "expires_at": "2099-01-01T00:00:00.123456789Z",
        "refresh_token": "placeholder-refresh",
        "email": "dev@example.com",
    }});
    std::fs::write(
        d.dir.path().join("state/profiles/grok/browser/auth.json"),
        scopes.to_string(),
    )
    .unwrap();

    send_req(
        &mut client,
        "c2",
        &Request::EngineStatus(EngineStatus {
            engine: "grok".into(),
            profile: None,
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert!(res.ok, "engine.status failed: {res:?}");
    // The account surface maps the scope entry's email and nothing
    // else; a profile without the artifact reads unauthenticated.
    assert_eq!(
        res.data.unwrap(),
        json!({"engine": "grok", "profiles": [
            {
                "name": "browser",
                "status": "authenticated",
                "email": "dev@example.com",
            },
            {"name": "fresh", "status": "unauthenticated"},
        ]})
    );
}

#[tokio::test]
async fn engine_status_reads_an_antigravity_oauth_profiles_token_file() {
    let d = core_daemon(FAST_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;

    for name in ["browser", "fresh"] {
        send_req(
            &mut client,
            "c1",
            &Request::ProfileCreate(ProfileCreate {
                engine: "antigravity".into(),
                name: name.into(),
                kind: Some(ProfileKind::Oauth),
            }),
        )
        .await;
        assert!(next_res(&mut client).await.ok);
    }
    let login = json!({
        "token": {
            "access_token": "placeholder-access-token",
            "token_type": "Bearer",
            "refresh_token": "placeholder-refresh",
            "expiry": "2099-01-01T00:00:00.002713121Z",
            "expires_in": 3599,
        },
        "auth_method": "consumer",
        "id_token_email": "dev@example.com",
    });
    std::fs::write(
        d.dir.path().join(
            "state/profiles/antigravity/browser/.gemini/antigravity-cli/antigravity-oauth-token",
        ),
        login.to_string(),
    )
    .unwrap();

    send_req(
        &mut client,
        "c2",
        &Request::EngineStatus(EngineStatus {
            engine: "antigravity".into(),
            profile: None,
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert!(res.ok, "engine.status failed: {res:?}");
    assert_eq!(
        res.data.unwrap(),
        json!({"engine": "antigravity", "profiles": [
            {
                "name": "browser",
                "status": "authenticated",
                "email": "dev@example.com",
            },
            {"name": "fresh", "status": "unauthenticated"},
        ]})
    );
}

#[tokio::test]
async fn a_login_flow_streams_its_events_to_the_issuing_connection_only() {
    let d = core_daemon(FAST_SCRIPT).await;
    let mut issuer = connect(&d.socket).await;
    hello(&mut issuer).await;
    let mut bystander = connect(&d.socket).await;
    hello(&mut bystander).await;

    send_req(
        &mut issuer,
        "c1",
        &Request::EngineLogin(EngineLogin {
            engine: "fake".into(),
            profile: "work".into(),
            method: "oauth".into(),
        }),
    )
    .await;
    let res = next_res(&mut issuer).await;
    assert!(res.ok, "engine.login failed: {res:?}");
    let login_id = res.data.unwrap()["login_id"].as_str().unwrap().to_owned();

    // The prompt rides the event envelope with sid = the flow id and
    // seq counted per flow from 1.
    let prompt = next_event(&mut issuer).await;
    assert_eq!(prompt.sid, login_id);
    assert_eq!(prompt.seq, 1);
    assert_eq!(prompt.r#type, "login.prompt");
    assert_eq!(prompt.data["login_id"], json!(login_id));
    assert_eq!(prompt.data["engine"], json!("fake"));
    assert_eq!(prompt.data["profile"], json!("work"));
    assert_eq!(prompt.data["url"], json!(fake::LOGIN_URL));
    assert_eq!(prompt.data["user_code"], json!(fake::LOGIN_USER_CODE));

    send_req(
        &mut issuer,
        "c2",
        &Request::LoginInput(LoginInput {
            login_id: login_id.clone(),
            value: LOGIN_CODE.into(),
        }),
    )
    .await;
    let res = next_res(&mut issuer).await;
    assert!(res.ok, "login.input failed: {res:?}");
    let done = next_event(&mut issuer).await;
    assert_eq!(done.sid, login_id);
    assert_eq!(done.seq, 2);
    assert_eq!(done.r#type, "login.done");
    assert_eq!(done.data["ok"], json!(true));

    // The other connection saw none of it.
    assert_quiet(&mut bystander).await;

    // Nothing was persisted: the flow id is unknown to the store and
    // cannot be attached.
    assert!(d.ctx.store().last_seq(&login_id).is_err());
    send_req(
        &mut issuer,
        "c3",
        &Request::SessionAttach(SessionAttach {
            session: login_id.clone(),
            after_seq: 0,
        }),
    )
    .await;
    let res = next_res(&mut issuer).await;
    assert_eq!(error_code(&res), ErrorCode::NotFound);

    // The finished flow's registry entry is gone.
    send_req(
        &mut issuer,
        "c4",
        &Request::LoginInput(LoginInput {
            login_id,
            value: "again".into(),
        }),
    )
    .await;
    let res = next_res(&mut issuer).await;
    assert_eq!(error_code(&res), ErrorCode::NotFound);

    // engine.status reflects the credentials the flow wrote.
    send_req(
        &mut issuer,
        "c5",
        &Request::EngineStatus(EngineStatus {
            engine: "fake".into(),
            profile: Some("work".into()),
        }),
    )
    .await;
    let res = next_res(&mut issuer).await;
    assert!(res.ok, "engine.status failed: {res:?}");
    assert_eq!(
        res.data.unwrap(),
        json!({"engine": "fake", "profiles": [{"name": "work", "status": "authenticated"}]})
    );
}

#[tokio::test]
async fn a_rejected_login_code_finishes_the_flow_not_ok() {
    let d = core_daemon(FAST_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;

    send_req(
        &mut client,
        "c1",
        &Request::EngineLogin(EngineLogin {
            engine: "fake".into(),
            profile: "bad".into(),
            method: "oauth".into(),
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert!(res.ok, "engine.login failed: {res:?}");
    let login_id = res.data.unwrap()["login_id"].as_str().unwrap().to_owned();
    let prompt = next_event(&mut client).await;
    assert_eq!(prompt.r#type, "login.prompt");

    send_req(
        &mut client,
        "c2",
        &Request::LoginInput(LoginInput {
            login_id,
            value: "wrong".into(),
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert!(res.ok);
    let done = next_event(&mut client).await;
    assert_eq!(done.r#type, "login.done");
    assert_eq!(done.data["ok"], json!(false));
    assert!(done.data["detail"].is_string());

    // No credentials landed; the profile-less status form lists every
    // materialized profile of the engine.
    send_req(
        &mut client,
        "c3",
        &Request::EngineStatus(EngineStatus {
            engine: "fake".into(),
            profile: None,
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert!(res.ok, "engine.status failed: {res:?}");
    assert_eq!(
        res.data.unwrap(),
        json!({"engine": "fake", "profiles": [{"name": "bad", "status": "unauthenticated"}]})
    );
}

#[tokio::test]
async fn login_cancel_ends_the_flow_and_its_registry_entry() {
    let d = core_daemon(FAST_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;

    send_req(
        &mut client,
        "c1",
        &Request::EngineLogin(EngineLogin {
            engine: "fake".into(),
            profile: "halt".into(),
            method: "oauth".into(),
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert!(res.ok, "engine.login failed: {res:?}");
    let login_id = res.data.unwrap()["login_id"].as_str().unwrap().to_owned();
    let prompt = next_event(&mut client).await;
    assert_eq!(prompt.r#type, "login.prompt");

    send_req(
        &mut client,
        "c2",
        &Request::LoginCancel(LoginCancel {
            login_id: login_id.clone(),
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert!(res.ok, "login.cancel failed: {res:?}");

    // The cancelled flow still ends with its login.done.
    let done = next_event(&mut client).await;
    assert_eq!(done.r#type, "login.done");
    assert_eq!(done.data["ok"], json!(false));

    // The fake flow ran its cancellation path against the profile.
    let marker = d
        .dir
        .path()
        .join("state/profiles/fake/halt")
        .join(fake::CANCELLED_FILE);
    assert!(marker.exists(), "the flow was not cancelled");

    // The registry entry is gone.
    send_req(
        &mut client,
        "c3",
        &Request::LoginInput(LoginInput {
            login_id,
            value: "late".into(),
        }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert_eq!(error_code(&res), ErrorCode::NotFound);
}

#[tokio::test]
async fn dropping_the_connection_cancels_a_live_login_flow() {
    let d = core_daemon(FAST_SCRIPT).await;
    let mut issuer = connect(&d.socket).await;
    hello(&mut issuer).await;

    send_req(
        &mut issuer,
        "c1",
        &Request::EngineLogin(EngineLogin {
            engine: "fake".into(),
            profile: "gone".into(),
            method: "oauth".into(),
        }),
    )
    .await;
    let res = next_res(&mut issuer).await;
    assert!(res.ok, "engine.login failed: {res:?}");
    let prompt = next_event(&mut issuer).await;
    assert_eq!(prompt.r#type, "login.prompt");
    drop(issuer);

    // The cancelled fake flow leaves its marker in the profile.
    let marker = d
        .dir
        .path()
        .join("state/profiles/fake/gone")
        .join(fake::CANCELLED_FILE);
    let deadline = tokio::time::Instant::now() + WAIT;
    while !marker.exists() {
        assert!(
            tokio::time::Instant::now() < deadline,
            "the flow was never cancelled"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// A fake turn that records an engine session id, then completes.
const SWITCH_SCRIPT: &str =
    "{\"session\":\"es-1\"}\n{\"final\":\"done\"}\n{\"exit\":\"completed\"}\n";

/// Marks a fake profile authenticated by planting its credential file,
/// which the fake engine's `auth_status` keys on.
fn authenticate(d: &CoreDaemon, engine: &str, name: &str) {
    let dir = d.dir.path().join("state/profiles").join(engine).join(name);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join(fake::CREDENTIALS_FILE), b"ok").unwrap();
}

/// The host path bound at a container mount point in a recorded spec.
fn mount_host(spec: &SandboxSpec, container: &str) -> String {
    spec.mounts
        .iter()
        .find(|m| m.container == container)
        .unwrap_or_else(|| panic!("no mount at {container}"))
        .host
        .display()
        .to_string()
}

async fn set_profile<T: AsyncRead + AsyncWrite + Unpin>(
    client: &mut Client<T>,
    id: &str,
    session: &str,
    engine: &str,
    profile: &str,
    events: &mut Vec<EventFrame>,
) -> ResFrame {
    send_req(
        client,
        id,
        &Request::SessionSetProfile(SessionSetProfile {
            session: session.into(),
            engine: engine.into(),
            profile: profile.into(),
        }),
    )
    .await;
    next_res_collecting(client, events).await
}

#[tokio::test]
async fn set_profile_switches_the_mount_and_resumes_the_same_conversation() {
    let d = core_daemon(SWITCH_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;
    let sid = create_session(&mut client).await;
    wait_state_frame(&mut client, "completed").await;

    // The first turn provisioned one container mounting the default
    // credential profile.
    let first = d.driver.created.lock().unwrap().clone();
    assert_eq!(first.len(), 1);
    assert!(mount_host(&first[0], "/ctx/profile/fake").ends_with("profiles/fake/default"));

    authenticate(&d, "fake", "acct2");
    let mut events = Vec::new();
    let res = set_profile(&mut client, "sp", &sid, "fake", "acct2", &mut events).await;
    assert!(res.ok, "set_profile failed: {res:?}");

    // The switch persisted into meta, destroyed the live container, and
    // recorded a session.profile timeline event.
    let switched = match events.iter().find(|e| e.r#type == "session.profile") {
        Some(e) => e.clone(),
        None => next_event_of(&mut client, "session.profile").await,
    };
    assert_eq!(switched.data, json!({"engine": "fake", "profile": "acct2"}));
    let meta = d.ctx.store().read_meta(&sid).unwrap();
    assert_eq!(meta.config.profiles["fake"], "acct2");
    assert!(
        !d.driver.destroyed_ids().is_empty(),
        "the live container survived the switch"
    );
    // The engine session is untouched: the conversation carries over.
    assert_eq!(
        meta.agents["a1"]
            .engine_sessions
            .get("fake")
            .map(String::as_str),
        Some("es-1")
    );

    // The next turn reprovisions under the new profile and resumes the
    // same engine session.
    send_req(
        &mut client,
        "go",
        &Request::SessionSend(SessionSend {
            session: sid.clone(),
            text: "carry on".into(),
            agent: None,
            model: None,
            effort: None,
            engine: None,
            restart: false,
        }),
    )
    .await;
    let res = next_res_collecting(&mut client, &mut events).await;
    assert!(res.ok, "send failed: {res:?}");
    wait_state_frame(&mut client, "completed").await;

    let created = d.driver.created.lock().unwrap().clone();
    assert_eq!(created.len(), 2, "the next turn should reprovision");
    assert!(mount_host(&created[1], "/ctx/profile/fake").ends_with("profiles/fake/acct2"));
    assert_eq!(
        d.driver.exec_argvs("sb2")[0],
        vec!["ctx-fake-engine", "--resume", "es-1"]
    );

    // The session-owned engine-state dir is not touched by the switch.
    assert!(
        d.dir
            .path()
            .join("state/sessions")
            .join(&sid)
            .join("engine/fake")
            .is_dir()
    );
}

#[tokio::test]
async fn set_profile_rejects_unauthenticated_unknown_and_invalid_targets() {
    let d = core_daemon(FAST_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;
    let sid = create_session(&mut client).await;
    wait_state_frame(&mut client, "completed").await;
    let mut events = Vec::new();

    // A profile with no credentials is signed out: denied.
    let res = set_profile(&mut client, "e1", &sid, "fake", "signedout", &mut events).await;
    assert_eq!(error_code(&res), ErrorCode::Denied);

    // An unknown session is not_found.
    let res = set_profile(&mut client, "e2", "nope", "fake", "acct", &mut events).await;
    assert_eq!(error_code(&res), ErrorCode::NotFound);

    // An unregistered engine is invalid.
    let res = set_profile(&mut client, "e3", &sid, "ghost", "acct", &mut events).await;
    assert_eq!(error_code(&res), ErrorCode::Invalid);

    // A path-ish profile name is invalid.
    let res = set_profile(&mut client, "e4", &sid, "fake", "../evil", &mut events).await;
    assert_eq!(error_code(&res), ErrorCode::Invalid);

    // The session never switched.
    assert_eq!(
        d.ctx.store().read_meta(&sid).unwrap().config.profiles["fake"],
        "default"
    );
}

#[tokio::test]
async fn set_profile_while_running_applies_at_the_turn_boundary() {
    let d = core_daemon(SLOW_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;
    let sid = create_session(&mut client).await;
    wait_state_frame(&mut client, "running").await;
    authenticate(&d, "fake", "acct2");

    let mut events = Vec::new();
    let res = set_profile(&mut client, "sp", &sid, "fake", "acct2", &mut events).await;
    assert!(res.ok, "set_profile failed: {res:?}");

    // The running turn is not interrupted: its container stays up and no
    // switch event has landed yet.
    assert!(
        d.driver.destroyed_ids().is_empty(),
        "the switch destroyed the container mid-turn"
    );
    assert!(
        !events.iter().any(|e| e.r#type == "session.profile"),
        "the switch applied mid-turn"
    );

    // Once the turn ends, the boundary applies the switch. The switch
    // event follows the completed transition, so reaching it proves the
    // turn ran to its boundary first.
    let switched = next_event_of(&mut client, "session.profile").await;
    assert_eq!(switched.data, json!({"engine": "fake", "profile": "acct2"}));
    assert!(
        !d.driver.destroyed_ids().is_empty(),
        "the container was not recycled at the boundary"
    );
    // The event goes ahead of the write.
    let stored = || d.ctx.store().read_meta(&sid).unwrap().config.profiles;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while stored()["fake"] != "acct2" {
        assert!(tokio::time::Instant::now() < deadline, "never stored");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

#[tokio::test]
async fn session_create_resolves_its_kit_and_rejects_an_unknown_one() {
    let d = core_daemon(FAST_SCRIPT).await;
    let mut client = connect(&d.socket).await;
    hello(&mut client).await;

    let create = |kit: &str| {
        Request::SessionCreate(Box::new(SessionSpec {
            engine: "fake".into(),
            model: Some("fake-1".into()),
            prompt: "do the thing".into(),
            profiles: BTreeMap::from([("fake".into(), "default".into())]),
            kit: Some(kit.into()),
            ..SessionSpec::default()
        }))
    };
    send_req(&mut client, "c1", &create("ghost")).await;
    let res = next_res(&mut client).await;
    assert_eq!(error_code(&res), ErrorCode::NotFound);

    let kit_dir = d.dir.path().join("state/kits/tools");
    std::fs::create_dir_all(&kit_dir).unwrap();
    std::fs::write(
        kit_dir.join("kit.toml"),
        "[kit]\nprologue = \"KIT RULES\"\n",
    )
    .unwrap();
    send_req(&mut client, "c2", &create("tools")).await;
    let res = next_res(&mut client).await;
    assert!(res.ok, "create failed: {res:?}");
    let sid = res.data.unwrap()["session"].as_str().unwrap().to_owned();

    let meta_path = d.dir.path().join(format!("state/sessions/{sid}/meta.json"));
    let meta: SessionMeta =
        serde_json::from_str(&std::fs::read_to_string(meta_path).unwrap()).unwrap();
    assert_eq!(meta.config.kit.as_deref(), Some("tools"));
    let kit = meta.kit.expect("the resolved kit rides the meta");
    assert_eq!(kit.name, "tools");
    assert_eq!(kit.manifest.kit.prologue.as_deref(), Some("KIT RULES"));
}

/// A hello advertising the given capability strings.
async fn hello_with<T: AsyncRead + AsyncWrite + Unpin>(client: &mut Client<T>, caps: &[&str]) {
    send_req(
        client,
        "h",
        &Request::Hello(Hello {
            proto: vec![3],
            caps: caps.iter().map(|cap| (*cap).to_owned()).collect(),
            ..Hello::default()
        }),
    )
    .await;
    let res = next_res(client).await;
    assert!(res.ok, "hello failed: {res:?}");
}

/// One request round-trip; its response proves every earlier request on
/// the connection, attach streaming included, has been fully handled.
async fn settle<T: AsyncRead + AsyncWrite + Unpin>(client: &mut Client<T>, id: &str) {
    send_req(
        client,
        id,
        &Request::SessionList(SessionList { filter: None }),
    )
    .await;
    let mut events = Vec::new();
    let res = next_res_collecting(client, &mut events).await;
    assert!(res.ok, "list failed: {res:?}");
}

#[tokio::test]
async fn bridge_capable_attaches_route_to_the_most_recent_connection() {
    let d = core_daemon(SLOW_SCRIPT).await;
    let bridge = d.ctx.manager().bridge_clients();

    // The creating connection advertises bridge alongside an unknown
    // capability, which the hello ignores; its create-time watch stream
    // makes it the session's target.
    let mut first = connect(&d.socket).await;
    hello_with(&mut first, &["bridge", "carrier-pigeon"]).await;
    let sid = create_session(&mut first).await;
    settle(&mut first, "s1").await;
    let first_target = bridge
        .target(&sid)
        .expect("the creating connection is the target");

    // A later bridge-capable attach takes over as the target.
    let mut second = connect(&d.socket).await;
    hello_with(&mut second, &["bridge"]).await;
    send_req(
        &mut second,
        "a1",
        &Request::SessionAttach(SessionAttach {
            session: sid.clone(),
            after_seq: 0,
        }),
    )
    .await;
    let mut events = Vec::new();
    let res = next_res_collecting(&mut second, &mut events).await;
    assert!(res.ok, "attach failed: {res:?}");
    settle(&mut second, "s2").await;
    let second_target = bridge.target(&sid).unwrap();
    assert_ne!(second_target, first_target);

    // A connection without the capability attaches without becoming the
    // target.
    let mut plain = connect(&d.socket).await;
    hello(&mut plain).await;
    send_req(
        &mut plain,
        "a2",
        &Request::SessionAttach(SessionAttach {
            session: sid.clone(),
            after_seq: 0,
        }),
    )
    .await;
    let res = next_res_collecting(&mut plain, &mut events).await;
    assert!(res.ok, "attach failed: {res:?}");
    settle(&mut plain, "s3").await;
    assert_eq!(bridge.target(&sid).unwrap(), second_target);

    // Detaching the current target falls back to the previous one.
    send_req(
        &mut second,
        "d1",
        &Request::SessionDetach(SessionDetach {
            session: sid.clone(),
        }),
    )
    .await;
    let res = next_res_collecting(&mut second, &mut events).await;
    assert!(res.ok, "detach failed: {res:?}");
    assert_eq!(bridge.target(&sid).unwrap(), first_target);

    // Closing the remaining capable connection clears the target.
    drop(first);
    let deadline = tokio::time::Instant::now() + WAIT;
    while bridge.target(&sid).is_some() {
        assert!(
            tokio::time::Instant::now() < deadline,
            "the dropped connection's bridge record never cleared"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}
