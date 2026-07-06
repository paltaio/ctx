//! The browser bridge for ctx: the wire protocol over WebSocket, claude
//! credential management for the default profile, and static serving of
//! the web frontend.

use std::path::Path;
use std::sync::Arc;

use axum::Router;
use axum::routing::{get, post};
use ctx::server::Server;
use tower_http::services::{ServeDir, ServeFile};

mod login;
mod ws;

pub use login::LoginPaths;

/// Shared handler state: the wire server sockets bridge into and the
/// paths login handlers operate on.
#[derive(Clone)]
struct AppState {
    server: Server,
    login: Arc<LoginPaths>,
}

/// Builds the console app: `/ws` bridges to the wire server, `/api/*`
/// answers login requests, and everything else serves the frontend from
/// `web_dir` with an SPA fallback to its `index.html`. A `web_dir`
/// without an `index.html` serves a plain-text build hint instead.
pub fn router(server: Server, login: LoginPaths, web_dir: &Path) -> Router {
    let state = AppState {
        server,
        login: Arc::new(login),
    };
    let router = Router::new()
        .route("/ws", get(ws::upgrade))
        .route("/api/login", get(login::status))
        .route("/api/login/import", post(login::import))
        .route("/api/logout", post(login::logout))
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
