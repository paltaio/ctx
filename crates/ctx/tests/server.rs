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

use ctx::server::{ServeError, Server};
use ctx::store::{FsStore, SessionMeta, Store};
use ctx::wire::{
    ErrorCode, Event, EventFrame, Frame, FrameCodec, Hello, Log, ReqFrame, Request, ResFrame,
    SessionAttach, SessionCreate, SessionDetach, SessionList, SessionSend, SessionState, Shutdown,
};
use futures_util::{SinkExt, StreamExt};
use serde_json::json;
use tempfile::TempDir;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::UnixStream;
use tokio::task::JoinHandle;
use tokio::time::timeout;
use tokio_util::codec::Framed;

const WAIT: Duration = Duration::from_secs(5);
const QUIET: Duration = Duration::from_millis(100);

struct Daemon {
    _dir: TempDir,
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
    for _ in 0..1000 {
        if socket.exists() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(socket.exists(), "server socket never appeared");
    Daemon {
        _dir: dir,
        socket,
        store,
        server,
        task,
    }
}

type Client<T> = Framed<T, FrameCodec>;

async fn connect(socket: &Path) -> Client<UnixStream> {
    let stream = UnixStream::connect(socket).await.unwrap();
    Framed::new(stream, FrameCodec)
}

async fn send_req<T: AsyncRead + AsyncWrite + Unpin>(
    client: &mut Client<T>,
    id: &str,
    request: &Request,
) {
    let frame = Frame::Req(ReqFrame::new(id, request).unwrap());
    client.send(&frame).await.unwrap();
}

async fn next_res<T: AsyncRead + AsyncWrite + Unpin>(client: &mut Client<T>) -> ResFrame {
    match next_frame(client).await {
        Frame::Res(res) => res,
        other => panic!("expected a res frame, got {other:?}"),
    }
}

async fn next_event<T: AsyncRead + AsyncWrite + Unpin>(client: &mut Client<T>) -> EventFrame {
    match next_frame(client).await {
        Frame::Event(event) => event,
        other => panic!("expected an event frame, got {other:?}"),
    }
}

async fn next_frame<T: AsyncRead + AsyncWrite + Unpin>(client: &mut Client<T>) -> Frame {
    timeout(WAIT, client.next())
        .await
        .expect("timed out waiting for a frame")
        .expect("connection closed")
        .unwrap()
        .unwrap()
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
    send_req(client, "h", &Request::Hello(Hello { proto: vec![1] })).await;
    let res = next_res(client).await;
    assert!(res.ok, "hello failed: {res:?}");
}

fn error_code(res: &ResFrame) -> ErrorCode {
    assert!(!res.ok, "expected an error res: {res:?}");
    res.error.as_ref().unwrap().code
}

fn meta(state: SessionState) -> SessionMeta {
    SessionMeta {
        config: SessionCreate {
            engine: "claude".into(),
            model: Some("haiku".into()),
            prompt: "count the machines".into(),
            profiles: BTreeMap::from([("claude".into(), "default".into())]),
            workspace: None,
            caps: None,
            policies: None,
            deltas: None,
            result_schema: None,
            egress_extra: None,
            system_prompt_extra: None,
            context: None,
        },
        state,
        agents: BTreeMap::new(),
    }
}

fn log_event(message: &str) -> Event {
    Event::Log(Log {
        level: "info".into(),
        message: message.into(),
    })
}

fn seed(store: &FsStore, sid: &str, state: SessionState, events: usize) {
    store.create_session(sid, &meta(state)).unwrap();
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

#[tokio::test]
async fn hello_negotiates_version_and_build() {
    let d = daemon().await;
    let mut client = connect(&d.socket).await;
    send_req(
        &mut client,
        "c1",
        &Request::Hello(Hello { proto: vec![1, 2] }),
    )
    .await;
    let res = next_res(&mut client).await;
    assert_eq!(res.id, "c1");
    assert!(res.ok);
    assert_eq!(
        res.data.unwrap(),
        json!({"proto": 1, "build": env!("CARGO_PKG_VERSION")})
    );
}

#[tokio::test]
async fn unsupported_proto_version_is_rejected() {
    let d = daemon().await;
    let mut client = connect(&d.socket).await;
    send_req(&mut client, "c1", &Request::Hello(Hello { proto: vec![2] })).await;
    let res = next_res(&mut client).await;
    assert_eq!(error_code(&res), ErrorCode::Unsupported);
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
        v: 1,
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
        json!({"sessions": [{"session": "s1", "state": "running", "engine": "claude"}]})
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
    }

    let published = publish_next(&d, "s1", "live one");
    let event = next_event(&mut client).await;
    assert_eq!(event.seq, 6);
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
    send_req(&mut client, "h", &Request::Hello(Hello { proto: vec![1] })).await;
    let res = next_res(&mut client).await;
    assert!(res.ok);
    assert_eq!(
        res.data.unwrap(),
        json!({"proto": 1, "build": env!("CARGO_PKG_VERSION")})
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
        json!({"sessions": [{"session": "s1", "state": "completed", "engine": "claude"}]})
    );

    drop(client);
    timeout(WAIT, task).await.unwrap().unwrap().unwrap();
}
