//! Login state for engine profiles: status reports each engine's
//! `default` profile credential, import copies a host credential into a
//! profile, and logout removes a profile credential. Import and logout
//! target the engine and profile named by their query parameters,
//! `claude` and `default` when absent.
//!
//! Credential contents are never read into memory as text, logged, or
//! echoed in responses; the handlers move bytes and report paths only.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions, Permissions};
use std::io;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::Json;
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use ctx::profiles::{self, ProfileError};
use ctx::wire::error_chain;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::AppState;

const PROFILE: &str = "default";

/// The engine an operation targets when the query names none.
const DEFAULT_ENGINE: &str = "claude";

/// One engine the console manages credentials for: the artifact its CLI
/// writes on login, the env var naming a host config dir to import
/// from, and the home-relative fallback dir.
struct EngineLogin {
    id: &'static str,
    credentials_file: &'static str,
    config_dir_env: &'static str,
    home_dir: &'static str,
}

/// The managed engines. Adding an engine here is the whole change: the
/// handlers below are data-driven off this list.
const ENGINES: &[EngineLogin] = &[
    EngineLogin {
        id: "claude",
        credentials_file: ".credentials.json",
        config_dir_env: "CLAUDE_CONFIG_DIR",
        home_dir: ".claude",
    },
    EngineLogin {
        id: "codex",
        credentials_file: "auth.json",
        config_dir_env: "CODEX_HOME",
        home_dir: ".codex",
    },
];

fn engine_login(id: &str) -> Result<&'static EngineLogin, LoginError> {
    ENGINES
        .iter()
        .find(|engine| engine.id == id)
        .ok_or_else(|| LoginError::UnknownEngine {
            engine: id.to_owned(),
        })
}

/// The engine and profile a login operation targets. Profile names are
/// validated by the profile layer, so path-ish values are rejected
/// before any filesystem access; engine names must be on the managed
/// list.
#[derive(Deserialize)]
pub(crate) struct ProfileQuery {
    #[serde(default = "default_engine")]
    engine: String,
    #[serde(default = "default_profile")]
    profile: String,
}

fn default_engine() -> String {
    DEFAULT_ENGINE.to_owned()
}

fn default_profile() -> String {
    PROFILE.to_owned()
}

/// Where login state lives: the ctx state directory holding the
/// profiles, and the host locations credentials can be imported from.
pub struct LoginPaths {
    pub state_dir: PathBuf,
    /// Host engine config dirs by engine id, from each engine's config
    /// dir env var.
    pub config_dirs: BTreeMap<String, PathBuf>,
    pub home: Option<PathBuf>,
}

impl LoginPaths {
    /// Reads the host locations from each engine's config dir env var
    /// (`CLAUDE_CONFIG_DIR`, `CODEX_HOME`) and `HOME`.
    pub fn from_env(state_dir: PathBuf) -> Self {
        let config_dirs = ENGINES
            .iter()
            .filter_map(|engine| {
                std::env::var_os(engine.config_dir_env)
                    .map(|dir| (engine.id.to_owned(), PathBuf::from(dir)))
            })
            .collect();
        Self {
            state_dir,
            config_dirs,
            home: std::env::var_os("HOME").map(PathBuf::from),
        }
    }

    fn profile_credentials(
        &self,
        engine: &EngineLogin,
        profile: &str,
    ) -> Result<PathBuf, ProfileError> {
        let profile = profiles::profile(&self.state_dir, engine.id, profile)?;
        Ok(profile.dir.join(engine.credentials_file))
    }

    /// The first host credential file present for an engine, in config
    /// dir then home dir order.
    fn host_credentials(&self, engine: &EngineLogin) -> Option<PathBuf> {
        let candidates = [
            self.config_dirs
                .get(engine.id)
                .map(|dir| dir.join(engine.credentials_file)),
            self.home
                .as_deref()
                .map(|home| home.join(engine.home_dir).join(engine.credentials_file)),
        ];
        candidates.into_iter().flatten().find(|path| path.is_file())
    }

    fn status(&self) -> LoginStatus {
        let engines = ENGINES
            .iter()
            .map(|engine| EngineStatus {
                engine: engine.id,
                logged_in: self
                    .profile_credentials(engine, PROFILE)
                    .is_ok_and(|path| path.is_file()),
                host_login_available: self.host_credentials(engine).is_some(),
            })
            .collect();
        LoginStatus {
            profile: PROFILE,
            engines,
        }
    }

    fn import(&self, engine: &str, profile: &str) -> Result<(), LoginError> {
        let engine = engine_login(engine)?;
        let host = self
            .host_credentials(engine)
            .ok_or(LoginError::NoHostCredential { engine: engine.id })?;
        let profile = profiles::ensure(&self.state_dir, engine.id, profile)?;
        copy_private(&host, &profile.dir.join(engine.credentials_file))
    }

    fn logout(&self, engine: &str, profile: &str) -> Result<(), LoginError> {
        let engine = engine_login(engine)?;
        let path = self.profile_credentials(engine, profile)?;
        match std::fs::remove_file(&path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(source) => Err(LoginError::Io { path, source }),
        }
    }
}

#[derive(Serialize)]
struct LoginStatus {
    profile: &'static str,
    engines: Vec<EngineStatus>,
}

#[derive(Serialize)]
struct EngineStatus {
    engine: &'static str,
    logged_in: bool,
    host_login_available: bool,
}

#[derive(Debug, thiserror::Error)]
enum LoginError {
    #[error("unknown engine {engine:?}")]
    UnknownEngine { engine: String },
    #[error("no host {engine} credential to import")]
    NoHostCredential { engine: &'static str },
    #[error(transparent)]
    Profile(#[from] ProfileError),
    #[error("io error at {}", path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
}

/// Copies a credential file byte-for-byte into a file that is mode 0600
/// from creation.
fn copy_private(from: &Path, to: &Path) -> Result<(), LoginError> {
    let io_err = |path: &Path| {
        let path = path.to_owned();
        move |source| LoginError::Io { path, source }
    };
    let mut src = File::open(from).map_err(io_err(from))?;
    let mut dst = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(to)
        .map_err(io_err(to))?;
    io::copy(&mut src, &mut dst).map_err(io_err(to))?;
    // `mode` applies only at creation; a re-import over an existing file
    // must still end at 0600.
    dst.set_permissions(Permissions::from_mode(0o600))
        .map_err(io_err(to))?;
    Ok(())
}

pub(crate) async fn status(State(state): State<AppState>) -> Response {
    let login = Arc::clone(&state.login);
    match tokio::task::spawn_blocking(move || login.status()).await {
        Ok(status) => Json(status).into_response(),
        Err(_) => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    }
}

pub(crate) async fn import(
    State(state): State<AppState>,
    Query(query): Query<ProfileQuery>,
) -> Response {
    let login = Arc::clone(&state.login);
    outcome(tokio::task::spawn_blocking(move || login.import(&query.engine, &query.profile)).await)
}

pub(crate) async fn logout(
    State(state): State<AppState>,
    Query(query): Query<ProfileQuery>,
) -> Response {
    let login = Arc::clone(&state.login);
    outcome(tokio::task::spawn_blocking(move || login.logout(&query.engine, &query.profile)).await)
}

fn outcome(joined: Result<Result<(), LoginError>, tokio::task::JoinError>) -> Response {
    let body: Value = match joined {
        Ok(Ok(())) => json!({"ok": true}),
        Ok(Err(e)) => json!({"ok": false, "error": error_chain(&e)}),
        Err(_) => json!({"ok": false, "error": "login task failed"}),
    };
    Json(body).into_response()
}
