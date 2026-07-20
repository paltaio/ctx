//! The browser bridge for ctx: the wire protocol over WebSocket, engine
//! credential management for the default profile, session workspace
//! browsing and uploads, and static serving of the web frontend.

use std::path::Path;
use std::sync::Arc;

use axum::Router;
use axum::extract::DefaultBodyLimit;
use axum::routing::{get, post};
use ctx::server::Server;
use tower_http::services::{ServeDir, ServeFile};

mod files;
pub mod keepalive;
mod kits;
mod login;
mod ws;

pub use files::Workspaces;
pub use kits::Kits;
pub use login::LoginPaths;

/// Shared handler state: the wire server sockets bridge into, the paths
/// login handlers operate on, the workspace resolver file handlers read
/// through, and the kit author.
#[derive(Clone)]
struct AppState {
    server: Server,
    login: Arc<LoginPaths>,
    files: Arc<Workspaces>,
    kits: Arc<Kits>,
}

/// Builds the console app. Unrouted paths serve the frontend from
/// `web_dir` with an SPA fallback to its `index.html`; a `web_dir`
/// without one serves a plain-text build hint instead.
pub fn router(
    server: Server,
    login: LoginPaths,
    workspaces: Workspaces,
    kits: Kits,
    web_dir: &Path,
) -> Router {
    let state = AppState {
        server,
        login: Arc::new(login),
        files: Arc::new(workspaces),
        kits: Arc::new(kits),
    };
    let router = Router::new()
        .route("/ws", get(ws::upgrade))
        .route("/api/login", get(login::status))
        .route("/api/login/import", post(login::import))
        .route("/api/logout", post(login::logout))
        .route(
            "/api/kits",
            post(kits::create).layer(DefaultBodyLimit::max(kits::KIT_BODY_LIMIT)),
        )
        .route("/api/sessions/{sid}/files", get(files::list))
        .route("/api/sessions/{sid}/files/raw", get(files::raw))
        .route(
            "/api/sessions/{sid}/files/upload",
            post(files::upload).layer(DefaultBodyLimit::max(files::UPLOAD_BODY_LIMIT)),
        )
        .with_state(state);
    let index = web_dir.join("index.html");
    if index.is_file() {
        router.fallback_service(ServeDir::new(web_dir).fallback(ServeFile::new(index)))
    } else {
        let hint = format!(
            "ctx-console: no frontend at {}; build the web app into that directory\n",
            web_dir.display()
        );
        router.fallback(move || {
            let hint = hint.clone();
            async move { hint }
        })
    }
}
