//! Console tests without docker: login handlers over parameterized
//! paths, static serving with the SPA fallback, the WebSocket bridge
//! against a store-only wire server, and the session workspace file API.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]

use std::collections::{BTreeMap, BTreeSet};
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
        config_dirs: BTreeMap::new(),
        home: Some(home.path().to_owned()),
    };
    let workspaces = ctx_console::Workspaces::new(
        Arc::clone(&store) as Arc<dyn Store>,
        state.path().to_owned(),
    );
    let kits = ctx_console::Kits::new(state.path().to_owned(), BTreeSet::new());
    let app = ctx_console::router(server, login, workspaces, kits, web_dir);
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

/// The status entry for one engine.
fn engine_status<'a>(status: &'a Value, engine: &str) -> &'a Value {
    status["engines"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["engine"] == engine)
        .unwrap()
}

#[tokio::test]
async fn login_status_starts_empty() {
    let missing = TempDir::new().unwrap();
    let console = console(&missing.path().join("dist"));
    let status = get_json(&console.app, "/api/login").await;
    assert_eq!(status["profile"], "default");
    for engine in ["claude", "codex"] {
        let entry = engine_status(&status, engine);
        assert_eq!(entry["logged_in"], false, "{engine}");
        assert_eq!(entry["host_login_available"], false, "{engine}");
    }
}

#[tokio::test]
async fn import_copies_the_host_credential_at_0600() {
    let missing = TempDir::new().unwrap();
    let console = console(&missing.path().join("dist"));
    let host_dir = console.home_dir().join(".claude");
    std::fs::create_dir_all(&host_dir).unwrap();
    std::fs::write(host_dir.join(".credentials.json"), b"{\"k\":\"v\"}").unwrap();

    let status = get_json(&console.app, "/api/login").await;
    assert_eq!(engine_status(&status, "claude")["logged_in"], false);
    assert_eq!(
        engine_status(&status, "claude")["host_login_available"],
        true
    );

    let imported = post_json(&console.app, "/api/login/import").await;
    assert_eq!(imported["ok"], true);
    let target = profile_credentials(console.state_dir());
    assert_eq!(std::fs::read(&target).unwrap(), b"{\"k\":\"v\"}");
    let mode = std::fs::metadata(&target).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o600);

    let status = get_json(&console.app, "/api/login").await;
    assert_eq!(engine_status(&status, "claude")["logged_in"], true);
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
        config_dirs: BTreeMap::from([("claude".to_owned(), config_dir.path().to_owned())]),
        home: None,
    };
    let store = store as Arc<dyn Store>;
    let workspaces = ctx_console::Workspaces::new(Arc::clone(&store), state.path().to_owned());
    let kits = ctx_console::Kits::new(state.path().to_owned(), BTreeSet::new());
    let app = ctx_console::router(
        Server::new(store),
        login,
        workspaces,
        kits,
        &missing.path().join("dist"),
    );

    let status = get_json(&app, "/api/login").await;
    assert_eq!(
        engine_status(&status, "claude")["host_login_available"],
        true
    );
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
    assert_eq!(imported["error"], "no host claude credential to import");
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
    let status = get_json(&console.app, "/api/login").await;
    assert_eq!(engine_status(&status, "claude")["logged_in"], false);

    // A second logout is a no-op, not an error.
    assert_eq!(post_json(&console.app, "/api/logout").await["ok"], true);
}

#[tokio::test]
async fn import_and_logout_target_the_named_profile() {
    let missing = TempDir::new().unwrap();
    let console = console(&missing.path().join("dist"));
    let host_dir = console.home_dir().join(".claude");
    std::fs::create_dir_all(&host_dir).unwrap();
    std::fs::write(host_dir.join(".credentials.json"), b"c").unwrap();

    let imported = post_json(&console.app, "/api/login/import?profile=work").await;
    assert_eq!(imported["ok"], true);
    let work = console
        .state_dir()
        .join("profiles/claude/work/.credentials.json");
    assert_eq!(std::fs::read(&work).unwrap(), b"c");
    assert!(
        !profile_credentials(console.state_dir()).exists(),
        "the default profile is untouched"
    );

    let out = post_json(&console.app, "/api/logout?profile=work").await;
    assert_eq!(out["ok"], true);
    assert!(!work.exists());
}

#[tokio::test]
async fn a_path_escaping_profile_name_is_rejected() {
    let missing = TempDir::new().unwrap();
    let console = console(&missing.path().join("dist"));
    let host_dir = console.home_dir().join(".claude");
    std::fs::create_dir_all(&host_dir).unwrap();
    std::fs::write(host_dir.join(".credentials.json"), b"c").unwrap();

    // "..%2Fevil" decodes to "../evil"; the profile layer refuses it.
    let imported = post_json(&console.app, "/api/login/import?profile=..%2Fevil").await;
    assert_eq!(imported["ok"], false);
    assert!(
        imported["error"].as_str().unwrap().contains("invalid name"),
        "unexpected error: {imported}"
    );
    let out = post_json(&console.app, "/api/logout?profile=..%2Fevil").await;
    assert_eq!(out["ok"], false);
}

#[tokio::test]
async fn codex_import_status_and_logout_manage_auth_json() {
    let missing = TempDir::new().unwrap();
    let console = console(&missing.path().join("dist"));
    let host_dir = console.home_dir().join(".codex");
    std::fs::create_dir_all(&host_dir).unwrap();
    std::fs::write(host_dir.join("auth.json"), b"{\"tokens\":{}}").unwrap();

    let status = get_json(&console.app, "/api/login").await;
    assert_eq!(engine_status(&status, "codex")["logged_in"], false);
    assert_eq!(
        engine_status(&status, "codex")["host_login_available"],
        true
    );
    assert_eq!(
        engine_status(&status, "claude")["host_login_available"],
        false
    );

    let imported = post_json(&console.app, "/api/login/import?engine=codex").await;
    assert_eq!(imported["ok"], true);
    let target = console.state_dir().join("profiles/codex/default/auth.json");
    assert_eq!(std::fs::read(&target).unwrap(), b"{\"tokens\":{}}");
    let mode = std::fs::metadata(&target).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o600);
    assert!(
        !profile_credentials(console.state_dir()).exists(),
        "the claude profile is untouched"
    );

    let status = get_json(&console.app, "/api/login").await;
    assert_eq!(engine_status(&status, "codex")["logged_in"], true);
    assert_eq!(engine_status(&status, "claude")["logged_in"], false);

    let out = post_json(&console.app, "/api/logout?engine=codex").await;
    assert_eq!(out["ok"], true);
    assert!(!target.exists());
    let status = get_json(&console.app, "/api/login").await;
    assert_eq!(engine_status(&status, "codex")["logged_in"], false);
}

#[tokio::test]
async fn an_unknown_engine_is_rejected() {
    let missing = TempDir::new().unwrap();
    let console = console(&missing.path().join("dist"));
    for uri in [
        "/api/login/import?engine=gemini",
        "/api/logout?engine=gemini",
    ] {
        let out = post_json(&console.app, uri).await;
        assert_eq!(out["ok"], false, "{uri}");
        assert_eq!(out["error"], "unknown engine \"gemini\"", "{uri}");
    }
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
        owner: None,
        config: SessionCreate {
            engine: "claude".into(),
            model: None,
            effort: None,
            prompt: "p".into(),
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
        state: SessionState::Running,
        agents: BTreeMap::new(),
        pins: BTreeMap::new(),
        kit: None,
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
    let hello = wire::Request::Hello(wire::Hello {
        proto: vec![2],
        ..wire::Hello::default()
    });
    ws.send(request_line("h", &hello)).await.unwrap();
    match next_frame(&mut ws).await {
        Frame::Res(res) => {
            assert_eq!(res.id, "h");
            assert!(res.ok, "hello failed: {res:?}");
            assert_eq!(res.data.unwrap()["proto"], 2);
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

/// The create frame the web frontend sends, decoded exactly as the wire
/// server decodes it, lands its egress policy in the `SessionSpec`.
#[test]
fn a_create_frame_carries_the_egress_policy_into_the_session_spec() {
    let frame: Frame = serde_json::from_str(
        r#"{"kind":"req","v":2,"id":"c1","type":"session.create","data":{
            "engine":"claude","prompt":"p","profiles":{"claude":"default"},"deltas":true,
            "egress":{"mode":"open","allow":["example.com","*.internal.example:8443"],
            "deny":["tracker.example"]}}}"#,
    )
    .unwrap();
    let Frame::Req(req) = frame else {
        panic!("not a request frame");
    };
    let request = wire::Request::decode(&req.r#type, &req.data).unwrap();
    let wire::Request::SessionCreate(create) = request else {
        panic!("not a session.create");
    };
    let spec: ctx::SessionSpec = *create;
    let egress = spec.egress.unwrap();
    assert_eq!(egress.mode, Some(ctx::egress::EgressMode::Open));
    assert_eq!(egress.allow, ["example.com", "*.internal.example:8443"]);
    assert_eq!(egress.deny, ["tracker.example"]);
    assert_eq!(spec.egress_extra, None);
}

/// The create frame the web frontend sends carries the effort and kit
/// pins into the `SessionSpec`.
#[test]
fn a_create_frame_carries_effort_and_kit_into_the_session_spec() {
    let frame: Frame = serde_json::from_str(
        r#"{"kind":"req","v":2,"id":"c2","type":"session.create","data":{
            "engine":"claude","model":"haiku","effort":"low","kit":"docs",
            "prompt":"p","profiles":{"claude":"default"},"deltas":true}}"#,
    )
    .unwrap();
    let Frame::Req(req) = frame else {
        panic!("not a request frame");
    };
    let request = wire::Request::decode(&req.r#type, &req.data).unwrap();
    let wire::Request::SessionCreate(create) = request else {
        panic!("not a session.create");
    };
    let spec: ctx::SessionSpec = *create;
    assert_eq!(spec.model.as_deref(), Some("haiku"));
    assert_eq!(spec.effort.as_deref(), Some("low"));
    assert_eq!(spec.kit.as_deref(), Some("docs"));
}

/// The send frame the web frontend sends decodes its model and effort
/// rebinds.
#[test]
fn a_send_frame_carries_model_and_effort_rebinds() {
    let frame: Frame = serde_json::from_str(
        r#"{"kind":"req","v":2,"id":"s1","type":"session.send","data":{
            "session":"s1","text":"t","model":"haiku","effort":"high"}}"#,
    )
    .unwrap();
    let Frame::Req(req) = frame else {
        panic!("not a request frame");
    };
    let request = wire::Request::decode(&req.r#type, &req.data).unwrap();
    let wire::Request::SessionSend(send) = request else {
        panic!("not a session.send");
    };
    assert_eq!(send.model.as_deref(), Some("haiku"));
    assert_eq!(send.effort.as_deref(), Some("high"));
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

async fn get_response(app: &Router, uri: &str) -> (StatusCode, axum::http::HeaderMap, Vec<u8>) {
    let request = Request::builder().uri(uri).body(Body::empty()).unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let headers = response.headers().clone();
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
        .await
        .unwrap();
    (status, headers, bytes.to_vec())
}

fn workspace_dir(state_dir: &Path, sid: &str) -> PathBuf {
    state_dir.join("sessions").join(sid).join("workspace")
}

/// A console with one session whose workspace holds `sub/inner.md`,
/// `a.txt`, and `b.png`.
fn console_with_workspace() -> Console {
    let missing = TempDir::new().unwrap();
    let console = console(&missing.path().join("dist"));
    console.store.create_session("s1", &running_meta()).unwrap();
    let ws = workspace_dir(console.state_dir(), "s1");
    std::fs::create_dir(ws.join("sub")).unwrap();
    std::fs::write(ws.join("sub/inner.md"), b"# inner").unwrap();
    std::fs::write(ws.join("a.txt"), b"alpha").unwrap();
    std::fs::write(ws.join("b.png"), b"\x89PNG").unwrap();
    console
}

#[tokio::test]
async fn listing_shows_workspace_entries_dirs_first() {
    let console = console_with_workspace();
    let listing = get_json(&console.app, "/api/sessions/s1/files").await;
    assert_eq!(listing["path"], "");
    let entries = listing["entries"].as_array().unwrap();
    let names: Vec<&str> = entries
        .iter()
        .map(|e| e["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["sub", "a.txt", "b.png"]);
    assert_eq!(entries[0]["kind"], "dir");
    assert_eq!(entries[0]["size"], 0);
    assert_eq!(entries[1]["kind"], "file");
    assert_eq!(entries[1]["size"], 5);
    assert!(entries[1]["mtime"].as_u64().unwrap() > 0);
}

#[tokio::test]
async fn listing_descends_into_subdirectories() {
    let console = console_with_workspace();
    let listing = get_json(&console.app, "/api/sessions/s1/files?path=sub").await;
    assert_eq!(listing["path"], "sub");
    let entries = listing["entries"].as_array().unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0]["name"], "inner.md");
    assert_eq!(entries[0]["kind"], "file");
}

#[tokio::test]
async fn raw_serves_bytes_with_a_content_type() {
    let console = console_with_workspace();
    let (status, headers, body) =
        get_response(&console.app, "/api/sessions/s1/files/raw?path=sub/inner.md").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(headers["content-type"], "text/markdown; charset=utf-8");
    assert_eq!(body, b"# inner");

    let (_, headers, body) =
        get_response(&console.app, "/api/sessions/s1/files/raw?path=b.png").await;
    assert_eq!(headers["content-type"], "image/png");
    assert_eq!(body, b"\x89PNG");

    let (_, headers, _) = get_response(&console.app, "/api/sessions/s1/files/raw?path=a.txt").await;
    assert_eq!(headers["content-type"], "text/plain; charset=utf-8");
}

#[tokio::test]
async fn download_adds_an_attachment_disposition() {
    let console = console_with_workspace();
    let (status, headers, _) = get_response(
        &console.app,
        "/api/sessions/s1/files/raw?path=sub/inner.md&download=1",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        headers["content-disposition"],
        "attachment; filename=\"inner.md\""
    );

    let (_, headers, _) =
        get_response(&console.app, "/api/sessions/s1/files/raw?path=sub/inner.md").await;
    assert!(!headers.contains_key("content-disposition"));
}

#[tokio::test]
async fn an_unknown_session_is_404() {
    let missing = TempDir::new().unwrap();
    let console = console(&missing.path().join("dist"));
    for uri in [
        "/api/sessions/nope/files",
        "/api/sessions/nope/files/raw?path=a.txt",
    ] {
        let (status, _, _) = get_response(&console.app, uri).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{uri}");
    }
}

#[tokio::test]
async fn traversal_paths_are_rejected_with_400() {
    let console = console_with_workspace();
    for uri in [
        "/api/sessions/s1/files?path=../secret",
        "/api/sessions/s1/files?path=sub/../../secret",
        "/api/sessions/s1/files?path=/etc",
        "/api/sessions/s1/files/raw?path=../secret",
        "/api/sessions/s1/files/raw?path=/etc/passwd",
    ] {
        let (status, _, _) = get_response(&console.app, uri).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{uri}");
    }
}

#[tokio::test]
async fn an_escaping_symlink_is_rejected() {
    let console = console_with_workspace();
    std::fs::write(console.state_dir().join("secret.txt"), b"top secret").unwrap();
    let ws = workspace_dir(console.state_dir(), "s1");
    std::os::unix::fs::symlink(console.state_dir().join("secret.txt"), ws.join("leak")).unwrap();
    std::os::unix::fs::symlink(console.state_dir(), ws.join("outdir")).unwrap();

    // The listing may show the links as plain entries.
    let listing = get_json(&console.app, "/api/sessions/s1/files").await;
    let names: Vec<&str> = listing["entries"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["name"].as_str().unwrap())
        .collect();
    assert!(names.contains(&"leak"));

    // Reading through them must fail: the resolved target escapes.
    let (status, _, body) =
        get_response(&console.app, "/api/sessions/s1/files/raw?path=leak").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert!(!body.windows(6).any(|w| w == b"secret"), "leaked contents");
    let (status, _, _) = get_response(&console.app, "/api/sessions/s1/files?path=outdir").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

async fn post_bytes(app: &Router, uri: &str, body: &[u8]) -> (StatusCode, Value) {
    let request = Request::builder()
        .method("POST")
        .uri(uri)
        .body(Body::from(body.to_vec()))
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 16)
        .await
        .unwrap();
    let value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, value)
}

#[tokio::test]
async fn uploads_land_in_the_workspace_uploads_dir() {
    let console = console_with_workspace();
    let (status, body) = post_bytes(
        &console.app,
        "/api/sessions/s1/files/upload?name=notes.txt",
        b"dropped",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["path"], "uploads/notes.txt");
    let ws = workspace_dir(console.state_dir(), "s1");
    assert_eq!(
        std::fs::read(ws.join("uploads/notes.txt")).unwrap(),
        b"dropped"
    );

    // A second upload under the same name gets a numbered variant.
    let (status, body) = post_bytes(
        &console.app,
        "/api/sessions/s1/files/upload?name=notes.txt",
        b"again",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["path"], "uploads/notes-1.txt");
    assert_eq!(
        std::fs::read(ws.join("uploads/notes.txt")).unwrap(),
        b"dropped"
    );
    assert_eq!(
        std::fs::read(ws.join("uploads/notes-1.txt")).unwrap(),
        b"again"
    );
}

#[tokio::test]
async fn upload_names_must_be_bare_filenames() {
    let console = console_with_workspace();
    for uri in [
        "/api/sessions/s1/files/upload?name=..",
        "/api/sessions/s1/files/upload?name=sub%2Fx.txt",
        "/api/sessions/s1/files/upload?name=%2Fetc%2Fowned",
        "/api/sessions/s1/files/upload?name=",
    ] {
        let (status, _) = post_bytes(&console.app, uri, b"x").await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{uri}");
    }
    let (status, _) = post_bytes(
        &console.app,
        "/api/sessions/nope/files/upload?name=a.txt",
        b"x",
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn an_uploads_symlink_cannot_redirect_writes() {
    let console = console_with_workspace();
    let outside = console.state_dir().join("outside");
    std::fs::create_dir(&outside).unwrap();
    let ws = workspace_dir(console.state_dir(), "s1");
    std::os::unix::fs::symlink(&outside, ws.join("uploads")).unwrap();

    let (status, _) = post_bytes(
        &console.app,
        "/api/sessions/s1/files/upload?name=a.txt",
        b"x",
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(std::fs::read_dir(&outside).unwrap().next().is_none());
}

async fn post_kit(app: &Router, body: &Value) -> Value {
    let request = Request::builder()
        .method("POST")
        .uri("/api/kits")
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_vec(body).unwrap()))
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 16)
        .await
        .unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

/// The names of the entries under the state directory's `kits/`.
fn kits_entries(state_dir: &Path) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(state_dir.join("kits")) else {
        return Vec::new();
    };
    let mut names: Vec<String> = entries
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

#[tokio::test]
async fn kit_create_validates_the_name_before_touching_the_filesystem() {
    let missing = TempDir::new().unwrap();
    let console = console(&missing.path().join("dist"));
    for name in ["", "../evil", "a/b", "dot.name", ".stage-x", "sp ace"] {
        let out = post_kit(&console.app, &serde_json::json!({ "name": name })).await;
        assert_eq!(out["ok"], false, "{name:?}");
        assert!(
            out["error"].as_str().unwrap().contains("invalid name"),
            "unexpected error for {name:?}: {out}"
        );
    }
    assert!(
        !console.state_dir().join("kits").exists(),
        "a rejected name must not create the kits root"
    );
}

#[tokio::test]
async fn kit_create_publishes_an_atomically_renamed_valid_kit() {
    let missing = TempDir::new().unwrap();
    let console = console(&missing.path().join("dist"));
    let body = serde_json::json!({
        "name": "research",
        "prologue": "extra prologue",
        "env": { "KIT_FLAG": "on" },
        "skills": [{
            "name": "docs",
            "engines": ["claude"],
            "files": [
                { "path": "SKILL.md", "content": "# docs skill" },
                { "path": "ref/notes.md", "content": "notes" }
            ]
        }],
        "mcp": [{
            "name": "context7",
            "transport": "http",
            "url": "https://mcp.example.com/mcp",
            "headers": { "Authorization": "Bearer kit-header-secret" },
            "egress": ["mcp.example.com"]
        }]
    });
    let out = post_kit(&console.app, &body).await;
    assert_eq!(out["ok"], true, "create failed: {out}");

    let dir = console.state_dir().join("kits/research");
    assert_eq!(
        std::fs::read_to_string(dir.join("skills/docs/SKILL.md")).unwrap(),
        "# docs skill"
    );
    assert_eq!(
        std::fs::read_to_string(dir.join("skills/docs/ref/notes.md")).unwrap(),
        "notes"
    );
    assert!(dir.join("memory").is_dir());
    assert_eq!(
        kits_entries(console.state_dir()),
        ["research"],
        "no stage leftovers"
    );

    // The published directory resolves through the same validator the
    // daemon runs at session create.
    let resolved = ctx::kits::resolve(console.state_dir(), "research", &BTreeSet::new()).unwrap();
    assert_eq!(
        resolved.manifest.kit.prologue.as_deref(),
        Some("extra prologue")
    );
    assert_eq!(resolved.manifest.env["KIT_FLAG"], "on");
    assert_eq!(resolved.manifest.skills.len(), 1);
    assert_eq!(
        resolved.manifest.mcp[0].headers["Authorization"],
        "Bearer kit-header-secret"
    );
}

#[tokio::test]
async fn kit_create_refuses_an_existing_kit_even_an_empty_broken_one() {
    let missing = TempDir::new().unwrap();
    let console = console(&missing.path().join("dist"));
    let body = serde_json::json!({ "name": "twice" });
    assert_eq!(post_kit(&console.app, &body).await["ok"], true);
    let out = post_kit(&console.app, &body).await;
    assert_eq!(out["ok"], false);
    assert!(
        out["error"].as_str().unwrap().contains("already exists"),
        "unexpected error: {out}"
    );

    // An empty kit directory (a broken kit an operator created by hand)
    // is a rename(2) target that would be silently replaced; the
    // existence check must refuse it instead.
    let empty = console.state_dir().join("kits/empty");
    std::fs::create_dir_all(&empty).unwrap();
    let out = post_kit(&console.app, &serde_json::json!({ "name": "empty" })).await;
    assert_eq!(out["ok"], false);
    assert!(out["error"].as_str().unwrap().contains("already exists"));
    assert!(
        std::fs::read_dir(&empty).unwrap().next().is_none(),
        "the existing directory is untouched"
    );
}

#[tokio::test]
async fn kit_create_rejects_an_invalid_manifest_without_echoing_values() {
    let missing = TempDir::new().unwrap();
    let console = console(&missing.path().join("dist"));
    // http transport forbids env; the value must not ride the error
    let out = post_kit(
        &console.app,
        &serde_json::json!({
            "name": "leaky",
            "mcp": [{
                "name": "srv",
                "transport": "http",
                "url": "https://example.com/mcp",
                "env": { "TOKEN": "kit-env-secret" }
            }]
        }),
    )
    .await;
    assert_eq!(out["ok"], false);
    let error = out["error"].as_str().unwrap();
    assert!(
        error.contains("env is stdio-only"),
        "unexpected error: {error}"
    );
    assert!(
        !error.contains("kit-env-secret"),
        "error echoes a value: {error}"
    );

    let out = post_kit(
        &console.app,
        &serde_json::json!({
            "name": "badengine",
            "skills": [{
                "name": "s",
                "engines": ["gemini"],
                "files": [{ "path": "SKILL.md", "content": "x" }]
            }]
        }),
    )
    .await;
    assert_eq!(out["ok"], false);
    assert!(out["error"].as_str().unwrap().contains("unknown engine"));

    // Failed creates leave no kit directory and no stage behind.
    assert_eq!(kits_entries(console.state_dir()), Vec::<String>::new());
}

#[tokio::test]
async fn kit_create_rejects_a_wrong_typed_body_without_echoing_values() {
    let missing = TempDir::new().unwrap();
    let console = console(&missing.path().join("dist"));
    // Wrong-typed fields whose values a serde deserialization error would
    // quote back; the response must stay value-free.
    let raw = br#"{"name":"k","skills":"kit-body-secret","env":{"TOKEN":5551234}}"#;
    let request = Request::builder()
        .method("POST")
        .uri("/api/kits")
        .header("content-type", "application/json")
        .body(Body::from(raw.to_vec()))
        .unwrap();
    let response = console.app.clone().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 16)
        .await
        .unwrap();
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    assert!(
        !text.contains("kit-body-secret") && !text.contains("5551234"),
        "response echoes a body value: {text}"
    );
    let out: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(out["ok"], false);
    assert_eq!(out["error"], "invalid request body");
}

#[tokio::test]
async fn kit_create_rejects_escaping_skill_names_and_file_paths() {
    let missing = TempDir::new().unwrap();
    let console = console(&missing.path().join("dist"));
    let out = post_kit(
        &console.app,
        &serde_json::json!({
            "name": "esc",
            "skills": [{ "name": "../up", "files": [{ "path": "SKILL.md", "content": "x" }] }]
        }),
    )
    .await;
    assert_eq!(out["ok"], false);
    assert!(out["error"].as_str().unwrap().contains("skill name"));

    for path in ["../../evil.md", "/etc/owned", "a/../b.md", ""] {
        let out = post_kit(
            &console.app,
            &serde_json::json!({
                "name": "esc",
                "skills": [{ "name": "ok", "files": [{ "path": path, "content": "x" }] }]
            }),
        )
        .await;
        assert_eq!(out["ok"], false, "{path:?}");
        assert!(
            out["error"].as_str().unwrap().contains("invalid file path"),
            "unexpected error for {path:?}: {out}"
        );
    }
    assert_eq!(kits_entries(console.state_dir()), Vec::<String>::new());
}

#[tokio::test]
async fn kit_create_stages_under_a_fresh_nonce_and_startup_sweeps_orphans() {
    let missing = TempDir::new().unwrap();
    let console = console(&missing.path().join("dist"));
    // an orphan from a crashed create of the same name does not collide
    let orphan = console.state_dir().join("kits/.stage-mine.deadbeef");
    std::fs::create_dir_all(&orphan).unwrap();
    let out = post_kit(&console.app, &serde_json::json!({ "name": "mine" })).await;
    assert_eq!(out["ok"], true, "create failed: {out}");
    assert_eq!(
        kits_entries(console.state_dir()),
        [".stage-mine.deadbeef", "mine"],
        "the orphan is left for the startup sweep"
    );

    let kits = ctx_console::Kits::new(console.state_dir().to_owned(), BTreeSet::new());
    assert_eq!(kits.sweep_stages(), 1);
    assert_eq!(
        kits_entries(console.state_dir()),
        ["mine"],
        "published kits survive the sweep"
    );
}

/// The picker falls back to free-text entry when the daemon does not
/// serve `kit.list`; the store-only bridge answers it unsupported.
#[tokio::test]
async fn the_store_only_bridge_answers_kit_list_unsupported() {
    let missing = TempDir::new().unwrap();
    let console = console(&missing.path().join("dist"));
    let addr = serve(console.app.clone()).await;

    let (mut ws, _) = tokio_tungstenite::connect_async(format!("ws://{addr}/ws"))
        .await
        .unwrap();
    let hello = wire::Request::Hello(wire::Hello {
        proto: vec![2],
        ..wire::Hello::default()
    });
    ws.send(request_line("h", &hello)).await.unwrap();
    let Frame::Res(res) = next_frame(&mut ws).await else {
        panic!("no hello response");
    };
    assert!(res.ok);

    let list = wire::Request::KitList(wire::KitList {});
    ws.send(request_line("k", &list)).await.unwrap();
    match next_frame(&mut ws).await {
        Frame::Res(res) => {
            assert_eq!(res.id, "k");
            assert!(!res.ok);
            assert_eq!(res.error.unwrap().code, wire::ErrorCode::Unsupported);
        }
        other => panic!("unexpected frame {other:?}"),
    }
    ws.close(None).await.unwrap();
}

#[tokio::test]
async fn an_explicit_workspace_session_resolves_the_recorded_path() {
    let missing = TempDir::new().unwrap();
    let external = TempDir::new().unwrap();
    std::fs::write(external.path().join("art.txt"), b"made outside").unwrap();
    let console = console(&missing.path().join("dist"));
    let mut meta = running_meta();
    meta.config.workspace = Some(external.path().to_str().unwrap().to_owned());
    console.store.create_session("s2", &meta).unwrap();

    let listing = get_json(&console.app, "/api/sessions/s2/files").await;
    assert_eq!(listing["entries"][0]["name"], "art.txt");
    let (status, _, body) =
        get_response(&console.app, "/api/sessions/s2/files/raw?path=art.txt").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body, b"made outside");
}
