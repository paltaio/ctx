//! Console tests: static serving with the SPA fallback is the whole
//! HTTP surface - `/ws` and every `/api` path answer 404 - and the
//! frames the web frontend sends decode exactly as the wire server
//! decodes them.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use ctx::wire::{self, Frame};
use tempfile::TempDir;
use tower::ServiceExt;

async fn get_text(app: &Router, uri: &str) -> String {
    let request = Request::builder().uri(uri).body(Body::empty()).unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 16)
        .await
        .unwrap();
    String::from_utf8(bytes.to_vec()).unwrap()
}

async fn status_of(app: &Router, method: &str, uri: &str) -> StatusCode {
    let request = Request::builder()
        .method(method)
        .uri(uri)
        .body(Body::empty())
        .unwrap();
    app.clone().oneshot(request).await.unwrap().status()
}

/// A router over a web dir holding an index and one asset.
fn spa_router() -> (TempDir, Router) {
    let web = TempDir::new().unwrap();
    std::fs::create_dir(web.path().join("assets")).unwrap();
    std::fs::write(web.path().join("index.html"), "<html>app</html>").unwrap();
    std::fs::write(web.path().join("assets/app.js"), "console.log(1)").unwrap();
    let app = ctx_console::router(web.path());
    (web, app)
}

#[tokio::test]
async fn static_files_serve_with_an_spa_fallback() {
    let (_web, app) = spa_router();

    assert_eq!(get_text(&app, "/").await, "<html>app</html>");
    assert_eq!(get_text(&app, "/assets/app.js").await, "console.log(1)");
    assert_eq!(
        get_text(&app, "/sessions/s1").await,
        "<html>app</html>",
        "unknown paths fall back to index.html"
    );
}

#[tokio::test]
async fn a_missing_web_dir_serves_a_build_hint() {
    let missing = TempDir::new().unwrap();
    let web_dir = missing.path().join("dist");
    let app = ctx_console::router(&web_dir);
    let hint = get_text(&app, "/").await;
    assert!(
        hint.contains(web_dir.to_str().unwrap()),
        "hint was {hint:?}"
    );
}

/// Every route the console once served answers 404: the SPA fallback is
/// the only surface, and no path reaches daemon state or operations.
#[tokio::test]
async fn every_former_api_route_answers_404() {
    let (_web, app) = spa_router();
    let routes = [
        ("GET", "/ws"),
        ("GET", "/api/login"),
        ("POST", "/api/login/import"),
        ("POST", "/api/login/import?engine=claude&profile=default"),
        ("POST", "/api/logout"),
        ("POST", "/api/kits"),
        ("GET", "/api/sessions/s1/files"),
        ("GET", "/api/sessions/s1/files/raw?path=a.txt"),
        ("POST", "/api/sessions/s1/files/upload?name=a.txt"),
        ("GET", "/api"),
    ];
    for (method, uri) in routes {
        assert_eq!(
            status_of(&app, method, uri).await,
            StatusCode::NOT_FOUND,
            "{method} {uri}"
        );
    }
}

/// A WebSocket upgrade against the console is refused: no bridge exists
/// and the frontend dials the daemon's listener directly.
#[tokio::test]
async fn a_ws_upgrade_against_the_console_is_refused() {
    let (_web, app) = spa_router();
    let request = Request::builder()
        .uri("/ws")
        .header("connection", "upgrade")
        .header("upgrade", "websocket")
        .header("sec-websocket-version", "13")
        .header("sec-websocket-key", "dGhlIHNhbXBsZSBub25jZQ==")
        .body(Body::empty())
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
}

/// The hello frame the web frontend sends carries its key into the
/// typed payload the listener authenticates.
#[test]
fn a_hello_frame_carries_the_key_into_the_typed_payload() {
    let frame: Frame = serde_json::from_str(
        r#"{"kind":"req","v":2,"id":"1","type":"hello","data":{
            "proto":[2],"key":"ctx_0123"}}"#,
    )
    .unwrap();
    let Frame::Req(req) = frame else {
        panic!("not a request frame");
    };
    let request = wire::Request::decode(&req.r#type, &req.data).unwrap();
    let wire::Request::Hello(hello) = request else {
        panic!("not a hello");
    };
    assert_eq!(hello.proto, [2]);
    assert_eq!(hello.key.as_deref(), Some("ctx_0123"));
    assert!(hello.caps.is_empty());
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
