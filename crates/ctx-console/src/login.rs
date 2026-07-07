//! Login state for claude profiles: status is the presence of the
//! `default` profile's credential file, import copies a host credential
//! into a profile, and logout removes a profile credential. Import and
//! logout target the profile named by their `profile` query parameter,
//! `default` when absent.
//!
//! Credential contents are never read into memory as text, logged, or
//! echoed in responses; the handlers move bytes and report paths only.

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

const ENGINE: &str = "claude";
const PROFILE: &str = "default";
const CREDENTIALS_FILE: &str = ".credentials.json";

/// The profile a login operation targets. Names are validated by the
/// profile layer, so path-ish values are rejected before any
/// filesystem access.
#[derive(Deserialize)]
pub(crate) struct ProfileQuery {
    #[serde(default = "default_profile")]
    profile: String,
}

fn default_profile() -> String {
    PROFILE.to_owned()
}

/// Where login state lives: the ctx state directory holding the profile,
/// and the host locations a credential can be imported from.
pub struct LoginPaths {
    pub state_dir: PathBuf,
    pub claude_config_dir: Option<PathBuf>,
    pub home: Option<PathBuf>,
}

impl LoginPaths {
    /// Reads the host locations from `CLAUDE_CONFIG_DIR` and `HOME`.
    pub fn from_env(state_dir: PathBuf) -> Self {
        Self {
            state_dir,
            claude_config_dir: std::env::var_os("CLAUDE_CONFIG_DIR").map(PathBuf::from),
            home: std::env::var_os("HOME").map(PathBuf::from),
        }
    }

    fn profile_credentials(&self, profile: &str) -> Result<PathBuf, ProfileError> {
        let profile = profiles::profile(&self.state_dir, ENGINE, profile)?;
        Ok(profile.dir.join(CREDENTIALS_FILE))
    }

    /// The first host credential file present, in `CLAUDE_CONFIG_DIR`
    /// then `~/.claude` order.
    fn host_credentials(&self) -> Option<PathBuf> {
        let candidates = [
            self.claude_config_dir
                .as_deref()
                .map(|dir| dir.join(CREDENTIALS_FILE)),
            self.home
                .as_deref()
                .map(|home| home.join(".claude").join(CREDENTIALS_FILE)),
        ];
        candidates.into_iter().flatten().find(|path| path.is_file())
    }

    fn status(&self) -> LoginStatus {
        LoginStatus {
            profile: PROFILE,
            logged_in: self
                .profile_credentials(PROFILE)
                .is_ok_and(|path| path.is_file()),
            host_login_available: self.host_credentials().is_some(),
        }
    }

    fn import(&self, profile: &str) -> Result<(), LoginError> {
        let host = self
            .host_credentials()
            .ok_or(LoginError::NoHostCredential)?;
        let profile = profiles::ensure(&self.state_dir, ENGINE, profile)?;
        copy_private(&host, &profile.dir.join(CREDENTIALS_FILE))
    }

    fn logout(&self, profile: &str) -> Result<(), LoginError> {
        let path = self.profile_credentials(profile)?;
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
    logged_in: bool,
    host_login_available: bool,
}

#[derive(Debug, thiserror::Error)]
enum LoginError {
    #[error("no host credential to import")]
    NoHostCredential,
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
    outcome(tokio::task::spawn_blocking(move || login.import(&query.profile)).await)
}

pub(crate) async fn logout(
    State(state): State<AppState>,
    Query(query): Query<ProfileQuery>,
) -> Response {
    let login = Arc::clone(&state.login);
    outcome(tokio::task::spawn_blocking(move || login.logout(&query.profile)).await)
}

fn outcome(joined: Result<Result<(), LoginError>, tokio::task::JoinError>) -> Response {
    let body: Value = match joined {
        Ok(Ok(())) => json!({"ok": true}),
        Ok(Err(e)) => json!({"ok": false, "error": error_chain(&e)}),
        Err(_) => json!({"ok": false, "error": "login task failed"}),
    };
    Json(body).into_response()
}
