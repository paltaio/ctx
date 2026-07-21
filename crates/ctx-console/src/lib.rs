//! The ctx web console process: static serving of the web frontend,
//! plus the claude usage keepalive loop. The frontend speaks to the
//! daemon's WebSocket listener directly; this process exposes no daemon
//! state or operation.

use std::path::Path;

use axum::Router;
use axum::http::StatusCode;
use axum::routing::any;
use tower_http::services::{ServeDir, ServeFile};

pub mod keepalive;

/// Builds the console app. `/ws` and `/api` paths answer 404 rather
/// than falling back to the SPA, so a stale client gets a clean failure
/// instead of HTML; every other path serves the frontend from `web_dir`
/// with an SPA fallback to its `index.html`. A `web_dir` without one
/// serves a plain-text build hint instead.
pub fn router(web_dir: &Path) -> Router {
    let router = Router::new()
        .route("/ws", any(not_found))
        .route("/api", any(not_found))
        .route("/api/{*rest}", any(not_found));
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

async fn not_found() -> StatusCode {
    StatusCode::NOT_FOUND
}
