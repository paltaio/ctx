//! Console tests without docker: login handlers over parameterized
//! paths, static serving with the SPA fallback, and the WebSocket bridge
//! against a store-only wire server.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use ctx::server::Server;
use ctx::store::{FsStore, SessionMeta, Store};
use ctx::wire::{self, Frame, ReqFrame, SessionCreate, SessionState};
use futures_util::{SinkExt, StreamExt};
use serde_json::Value;
use tempfile::TempDir;
use tokio_tungstenite::tungstenite::Message;
use tower::ServiceExt;

struct Console {
    state: TempDir,
    home: TempDir,
    store: Arc<FsStore>,
    app: Router,
}

impl Console {
    fn state_dir(&self) -> &Path {
        self.state.path()
    }

    fn home_dir(&self) -> &Path {
        self.home.path()
    }
}

/// A console over a store-only wire server, a fresh state dir, and a
/// fake `HOME`; `web_dir` may not exist.
fn console(web_dir: &Path) -> Console {
    let state = TempDir::new().unwrap();
    let home = TempDir::new().unwrap();
    let store = Arc::new(FsStore::open(state.path()).unwrap());
    let server = Server::new(Arc::clone(&store) as Arc<dyn Store>);
    let login = ctx_console::LoginPaths {
        state_dir: state.path().to_owned(),
        claude_config_dir: None,
        home: Some(home.path().to_owned()),
    };
    let app = ctx_console::router(server, login, web_dir);
    Console {
        state,
        home,
        store,
        app,
    }
}

async fn get_json(app: &Router, uri: &str) -> Value {
    let request = Request::builder().uri(uri).body(Body::empty()).unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 16)
        .await
        .unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

async fn post_json(app: &Router, uri: &str) -> Value {
    let request = Request::builder()
        .method("POST")
        .uri(uri)
        .body(Body::empty())
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 16)
        .await
        .unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

fn profile_credentials(state_dir: &Path) -> PathBuf {
    state_dir
        .join("profiles")
        .join("claude")
        .join("default")
        .join(".credentials.json")
}

#[tokio::test]
async fn login_status_starts_empty() {
    let missing = TempDir::new().unwrap();
    let console = console(&missing.path().join("dist"));
    let status = get_json(&console.app, "/api/login").await;
    assert_eq!(status["profile"], "default");
    assert_eq!(status["logged_in"], false);
    assert_eq!(status["host_login_available"], false);
}

#[tokio::test]
async fn import_copies_the_host_credential_at_0600() {
    let missing = TempDir::new().unwrap();
    let console = console(&missing.path().join("dist"));
    let host_dir = console.home_dir().join(".claude");
    std::fs::create_dir_all(&host_dir).unwrap();
    std::fs::write(host_dir.join(".credentials.json"), b"{\"k\":\"v\"}").unwrap();

    let status = get_json(&console.app, "/api/login").await;
    assert_eq!(status["logged_in"], false);
    assert_eq!(status["host_login_available"], true);

    let imported = post_json(&console.app, "/api/login/import").await;
    assert_eq!(imported["ok"], true);
    let target = profile_credentials(console.state_dir());
    assert_eq!(std::fs::read(&target).unwrap(), b"{\"k\":\"v\"}");
    let mode = std::fs::metadata(&target).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o600);

    let status = get_json(&console.app, "/api/login").await;
    assert_eq!(status["logged_in"], true);
}

#[tokio::test]
async fn import_prefers_claude_config_dir() {
    let missing = TempDir::new().unwrap();
    let state = TempDir::new().unwrap();
    let config_dir = TempDir::new().unwrap();
    std::fs::write(config_dir.path().join(".credentials.json"), b"cfg").unwrap();
    let store = Arc::new(FsStore::open(state.path()).unwrap());
    let login = ctx_console::LoginPaths {
        state_dir: state.path().to_owned(),
        claude_config_dir: Some(config_dir.path().to_owned()),
        home: None,
    };
    let app = ctx_console::router(
        Server::new(store as Arc<dyn Store>),
        login,
        &missing.path().join("dist"),
    );

    let status = get_json(&app, "/api/login").await;
    assert_eq!(status["host_login_available"], true);
    let imported = post_json(&app, "/api/login/import").await;
    assert_eq!(imported["ok"], true);
    assert_eq!(
        std::fs::read(profile_credentials(state.path())).unwrap(),
        b"cfg"
    );
}

#[tokio::test]
async fn import_without_a_host_credential_reports_the_failure() {
    let missing = TempDir::new().unwrap();
    let console = console(&missing.path().join("dist"));
    let imported = post_json(&console.app, "/api/login/import").await;
    assert_eq!(imported["ok"], false);
    assert_eq!(imported["error"], "no host credential to import");
}

#[tokio::test]
async fn logout_removes_only_the_credential_file() {
    let missing = TempDir::new().unwrap();
    let console = console(&missing.path().join("dist"));
    let host_dir = console.home_dir().join(".claude");
    std::fs::create_dir_all(&host_dir).unwrap();
    std::fs::write(host_dir.join(".credentials.json"), b"c").unwrap();
    assert_eq!(
        post_json(&console.app, "/api/login/import").await["ok"],
        true
    );

    let out = post_json(&console.app, "/api/logout").await;
    assert_eq!(out["ok"], true);
    let target = profile_credentials(console.state_dir());
    assert!(!target.exists());
    assert!(target.parent().unwrap().is_dir(), "profile dir survives");
    assert_eq!(
        get_json(&console.app, "/api/login").await["logged_in"],
        false
    );

    // A second logout is a no-op, not an error.
    assert_eq!(post_json(&console.app, "/api/logout").await["ok"], true);
}

async fn get_text(app: &Router, uri: &str) -> String {
    let request = Request::builder().uri(uri).body(Body::empty()).unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 16)
        .await
        .unwrap();
    String::from_utf8(bytes.to_vec()).unwrap()
}

#[tokio::test]
async fn static_files_serve_with_an_spa_fallback() {
    let web = TempDir::new().unwrap();
    std::fs::create_dir(web.path().join("assets")).unwrap();
    std::fs::write(web.path().join("index.html"), "<html>app</html>").unwrap();
    std::fs::write(web.path().join("assets/app.js"), "console.log(1)").unwrap();
    let console = console(web.path());

    assert_eq!(get_text(&console.app, "/").await, "<html>app</html>");
    assert_eq!(
        get_text(&console.app, "/assets/app.js").await,
        "console.log(1)"
    );
    assert_eq!(
        get_text(&console.app, "/sessions/s1").await,
        "<html>app</html>",
        "unknown paths fall back to index.html"
    );
}

#[tokio::test]
async fn a_missing_web_dir_serves_a_build_hint() {
    let missing = TempDir::new().unwrap();
    let web_dir = missing.path().join("dist");
    let console = console(&web_dir);
    let hint = get_text(&console.app, "/").await;
    assert!(
        hint.contains(web_dir.to_str().unwrap()),
        "hint was {hint:?}"
    );
}

fn running_meta() -> SessionMeta {
    SessionMeta {
        config: SessionCreate {
            engine: "claude".into(),
            model: None,
            prompt: "p".into(),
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
        state: SessionState::Running,
        agents: BTreeMap::new(),
        pins: BTreeMap::new(),
    }
}

async fn serve(app: Router) -> SocketAddr {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    addr
}

fn request_line(id: &str, request: &wire::Request) -> Message {
    let frame = Frame::Req(ReqFrame::new(id, request).unwrap());
    Message::text(serde_json::to_string(&frame).unwrap())
}

async fn next_frame<S>(ws: &mut S) -> Frame
where
    S: StreamExt<Item = Result<Message, tokio_tungstenite::tungstenite::Error>> + Unpin,
{
    let message = ws.next().await.unwrap().unwrap();
    serde_json::from_str(message.into_text().unwrap().as_str()).unwrap()
}

#[tokio::test]
async fn the_websocket_bridge_speaks_the_wire_protocol() {
    let missing = TempDir::new().unwrap();
    let console = console(&missing.path().join("dist"));
    console.store.create_session("s1", &running_meta()).unwrap();
    let addr = serve(console.app.clone()).await;

    let (mut ws, _) = tokio_tungstenite::connect_async(format!("ws://{addr}/ws"))
        .await
        .unwrap();
    let hello = wire::Request::Hello(wire::Hello { proto: vec![1] });
    ws.send(request_line("h", &hello)).await.unwrap();
    match next_frame(&mut ws).await {
        Frame::Res(res) => {
            assert_eq!(res.id, "h");
            assert!(res.ok, "hello failed: {res:?}");
            assert_eq!(res.data.unwrap()["proto"], 1);
        }
        other => panic!("unexpected frame {other:?}"),
    }

    let list = wire::Request::SessionList(wire::SessionList { filter: None });
    ws.send(request_line("l", &list)).await.unwrap();
    match next_frame(&mut ws).await {
        Frame::Res(res) => {
            assert_eq!(res.id, "l");
            assert!(res.ok, "list failed: {res:?}");
            let sessions = res.data.unwrap()["sessions"].clone();
            assert_eq!(sessions[0]["session"], "s1");
        }
        other => panic!("unexpected frame {other:?}"),
    }
    ws.close(None).await.unwrap();
}

#[tokio::test]
async fn the_bridge_requires_hello_first() {
    let missing = TempDir::new().unwrap();
    let console = console(&missing.path().join("dist"));
    let addr = serve(console.app.clone()).await;

    let (mut ws, _) = tokio_tungstenite::connect_async(format!("ws://{addr}/ws"))
        .await
        .unwrap();
    let list = wire::Request::SessionList(wire::SessionList { filter: None });
    ws.send(request_line("l", &list)).await.unwrap();
    match next_frame(&mut ws).await {
        Frame::Res(res) => {
            assert!(!res.ok);
            assert_eq!(res.error.unwrap().message, "first frame must be hello");
        }
        other => panic!("unexpected frame {other:?}"),
    }
    // The wire server closes the connection after a failed negotiation.
    assert!(matches!(
        ws.next().await,
        None | Some(Ok(Message::Close(_)))
    ));
}
