//! Browsing and uploads for a session's workspace: directory listings,
//! raw file bytes, and file uploads into `uploads/`, resolved through
//! the same workspace resolution the session's sandbox uses.

use std::fs;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::UNIX_EPOCH;

use axum::Json;
use axum::body::Bytes;
use axum::extract::{Path as UrlPath, Query, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use ctx::profiles;
use ctx::store::{Store, StoreError};
use ctx::wire::error_chain;
use nix::errno::Errno;
use nix::fcntl::{OFlag, open, openat};
use nix::sys::stat::Mode;
use nix::unistd::{UnlinkatFlags, unlinkat};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::AppState;

/// The container path the session workspace mounts at; identifies the
/// workspace row in the session's mount table.
const WORKSPACE_MOUNT: &str = "/workspace";

/// The workspace directory uploaded files land in.
const UPLOAD_SUBDIR: &str = "uploads";

/// Most bytes accepted for one uploaded file.
pub(crate) const UPLOAD_BODY_LIMIT: usize = 100 * 1024 * 1024;

/// Resolves session workspace roots from recorded session meta and
/// serves read-only filesystem views under them.
pub struct Workspaces {
    store: Arc<dyn Store>,
    state_dir: PathBuf,
}

#[derive(Debug, thiserror::Error)]
enum FilesError {
    #[error("session not found")]
    UnknownSession,
    #[error("invalid path")]
    InvalidPath,
    #[error("not found")]
    NotFound,
    #[error("{0}")]
    Internal(String),
}

impl IntoResponse for FilesError {
    fn into_response(self) -> Response {
        let status = match &self {
            Self::InvalidPath => StatusCode::BAD_REQUEST,
            Self::UnknownSession | Self::NotFound => StatusCode::NOT_FOUND,
            Self::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
        };
        (status, Json(json!({ "error": self.to_string() }))).into_response()
    }
}

/// One directory entry in a listing response.
#[derive(Serialize)]
struct Entry {
    name: String,
    kind: &'static str,
    size: u64,
    mtime: u64,
}

/// A directory listing response: the requested path and its entries.
#[derive(Serialize)]
struct Listing {
    path: String,
    entries: Vec<Entry>,
}

impl Workspaces {
    pub fn new(store: Arc<dyn Store>, state_dir: PathBuf) -> Self {
        Self { store, state_dir }
    }

    /// The session's workspace host directory, resolved as the sandbox
    /// resolves it: an explicit `workspace` in the recorded config wins,
    /// otherwise the session-owned directory.
    fn root(&self, sid: &str) -> Result<PathBuf, FilesError> {
        let meta = match self.store.read_meta(sid) {
            Ok(meta) => meta,
            Err(StoreError::NotFound { .. } | StoreError::InvalidName { .. }) => {
                return Err(FilesError::UnknownSession);
            }
            Err(e) => return Err(FilesError::Internal(error_chain(&e))),
        };
        let mounts = profiles::session_mounts(
            &self.state_dir,
            sid,
            meta.config.workspace.as_deref().map(Path::new),
            &meta.config.profiles,
            &meta.pins,
            None,
            None,
        )
        .map_err(|e| FilesError::Internal(error_chain(&e)))?;
        mounts
            .into_iter()
            .find(|mount| mount.container == WORKSPACE_MOUNT)
            .map(|mount| mount.host)
            .ok_or_else(|| FilesError::Internal("no workspace mount".to_owned()))
    }

    /// Resolves a workspace-relative path to a real filesystem path.
    /// Rejects absolute paths and any non-plain component before touching
    /// the filesystem, then canonicalizes and re-checks containment so a
    /// symlink planted inside the workspace cannot lead outside it.
    fn resolve(&self, sid: &str, rel: &str) -> Result<PathBuf, FilesError> {
        let rel = Path::new(rel);
        if rel.is_absolute()
            || !rel
                .components()
                .all(|part| matches!(part, Component::Normal(_)))
        {
            return Err(FilesError::InvalidPath);
        }
        let root = self
            .root(sid)?
            .canonicalize()
            .map_err(|_| FilesError::NotFound)?;
        let target = root
            .join(rel)
            .canonicalize()
            .map_err(|_| FilesError::NotFound)?;
        if !target.starts_with(&root) {
            return Err(FilesError::NotFound);
        }
        Ok(target)
    }

    /// Lists a workspace directory: directories first, then by name.
    /// Entries that vanish or turn unreadable mid-listing are skipped.
    fn list_dir(&self, sid: &str, rel: &str) -> Result<Vec<Entry>, FilesError> {
        let dir = self.resolve(sid, rel)?;
        if !dir.is_dir() {
            return Err(FilesError::NotFound);
        }
        let mut entries = Vec::new();
        for entry in fs::read_dir(&dir).map_err(|_| FilesError::NotFound)? {
            let Ok(entry) = entry else { continue };
            // DirEntry::metadata does not follow symlinks: a link shows
            // up as a plain entry instead of erroring when broken.
            let Ok(meta) = entry.metadata() else { continue };
            let kind = if meta.is_dir() { "dir" } else { "file" };
            let mtime = meta
                .modified()
                .ok()
                .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
                .map_or(0, |since| since.as_secs());
            entries.push(Entry {
                name: entry.file_name().to_string_lossy().into_owned(),
                kind,
                size: if meta.is_dir() { 0 } else { meta.len() },
                mtime,
            });
        }
        entries.sort_by(|a, b| {
            (a.kind != "dir", a.name.as_str()).cmp(&(b.kind != "dir", b.name.as_str()))
        });
        Ok(entries)
    }

    /// Reads a workspace file's bytes.
    fn read_file(&self, sid: &str, rel: &str) -> Result<Vec<u8>, FilesError> {
        let file = self.resolve(sid, rel)?;
        if !file.is_file() {
            return Err(FilesError::NotFound);
        }
        fs::read(&file).map_err(|_| FilesError::NotFound)
    }

    /// Writes uploaded bytes into the workspace `uploads/` directory.
    /// The name must be a bare filename; when it is already taken the
    /// upload gets a numbered variant instead of clobbering. Returns
    /// the workspace-relative path written.
    fn save_upload(&self, sid: &str, name: &str, bytes: &[u8]) -> Result<String, FilesError> {
        let mut components = Path::new(name).components();
        if !matches!(components.next(), Some(Component::Normal(part)) if part == name)
            || components.next().is_some()
        {
            return Err(FilesError::InvalidPath);
        }
        let root = self
            .root(sid)?
            .canonicalize()
            .map_err(|_| FilesError::NotFound)?;
        fs::create_dir_all(root.join(UPLOAD_SUBDIR))
            .map_err(|e| FilesError::Internal(e.to_string()))?;
        // Canonicalize after creation so an `uploads` symlink planted
        // inside the workspace cannot redirect the write outside it.
        let dir = root
            .join(UPLOAD_SUBDIR)
            .canonicalize()
            .map_err(|e| FilesError::Internal(e.to_string()))?;
        if !dir.starts_with(&root) {
            return Err(FilesError::InvalidPath);
        }
        // The held fd pins the checked directory: files are created
        // relative to it, so swapping `uploads` for a symlink after the
        // check cannot steer the write elsewhere.
        let dirfd = open(
            &dir,
            OFlag::O_DIRECTORY | OFlag::O_NOFOLLOW | OFlag::O_RDONLY | OFlag::O_CLOEXEC,
            Mode::empty(),
        )
        .map_err(|e| FilesError::Internal(e.to_string()))?;
        let (stem, ext) = match name.rsplit_once('.') {
            Some((stem, ext)) if !stem.is_empty() => (stem, Some(ext)),
            _ => (name, None),
        };
        for attempt in 0..1000_u32 {
            let candidate = match (attempt, ext) {
                (0, _) => name.to_owned(),
                (n, Some(ext)) => format!("{stem}-{n}.{ext}"),
                (n, None) => format!("{stem}-{n}"),
            };
            let opened = openat(
                &dirfd,
                Path::new(&candidate),
                OFlag::O_CREAT
                    | OFlag::O_EXCL
                    | OFlag::O_WRONLY
                    | OFlag::O_NOFOLLOW
                    | OFlag::O_CLOEXEC,
                Mode::from_bits_truncate(0o644),
            );
            match opened {
                Ok(fd) => {
                    let mut file = fs::File::from(fd);
                    if let Err(e) = file.write_all(bytes) {
                        let _ = unlinkat(&dirfd, Path::new(&candidate), UnlinkatFlags::NoRemoveDir);
                        return Err(FilesError::Internal(e.to_string()));
                    }
                    return Ok(format!("{UPLOAD_SUBDIR}/{candidate}"));
                }
                Err(Errno::EEXIST) => {}
                Err(e) => return Err(FilesError::Internal(e.to_string())),
            }
        }
        Err(FilesError::Internal(
            "too many upload name collisions".to_owned(),
        ))
    }
}

#[derive(Deserialize)]
pub(crate) struct FilesQuery {
    #[serde(default)]
    path: String,
    #[serde(default)]
    download: Option<String>,
}

pub(crate) async fn list(
    State(state): State<AppState>,
    UrlPath(sid): UrlPath<String>,
    Query(query): Query<FilesQuery>,
) -> Response {
    let files = Arc::clone(&state.files);
    let joined = tokio::task::spawn_blocking(move || {
        files.list_dir(&sid, &query.path).map(|entries| Listing {
            path: query.path,
            entries,
        })
    })
    .await;
    match joined {
        Ok(Ok(listing)) => Json(listing).into_response(),
        Ok(Err(e)) => e.into_response(),
        Err(_) => FilesError::Internal("files task failed".to_owned()).into_response(),
    }
}

pub(crate) async fn raw(
    State(state): State<AppState>,
    UrlPath(sid): UrlPath<String>,
    Query(query): Query<FilesQuery>,
) -> Response {
    let download = query.download.as_deref() == Some("1");
    let content_type = content_type(&query.path);
    let filename = Path::new(&query.path)
        .file_name()
        .map(|name| name.to_string_lossy().into_owned());
    let files = Arc::clone(&state.files);
    let rel = query.path;
    let joined = tokio::task::spawn_blocking(move || files.read_file(&sid, &rel)).await;
    let bytes = match joined {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(e)) => return e.into_response(),
        Err(_) => return FilesError::Internal("files task failed".to_owned()).into_response(),
    };
    let mut response = ([(header::CONTENT_TYPE, content_type)], bytes).into_response();
    if download
        && let Some(name) = filename
        && let Ok(value) = HeaderValue::from_str(&format!(
            "attachment; filename=\"{}\"",
            disposition_name(&name)
        ))
    {
        response
            .headers_mut()
            .insert(header::CONTENT_DISPOSITION, value);
    }
    response
}

#[derive(Deserialize)]
pub(crate) struct UploadQuery {
    name: String,
}

pub(crate) async fn upload(
    State(state): State<AppState>,
    UrlPath(sid): UrlPath<String>,
    Query(query): Query<UploadQuery>,
    body: Bytes,
) -> Response {
    let files = Arc::clone(&state.files);
    let joined =
        tokio::task::spawn_blocking(move || files.save_upload(&sid, &query.name, &body)).await;
    match joined {
        Ok(Ok(path)) => Json(json!({ "path": path })).into_response(),
        Ok(Err(e)) => e.into_response(),
        Err(_) => FilesError::Internal("files task failed".to_owned()).into_response(),
    }
}

/// The response content type, from the requested name's extension.
fn content_type(rel: &str) -> &'static str {
    let ext = Path::new(rel)
        .extension()
        .and_then(|ext| ext.to_str())
        .map(str::to_ascii_lowercase);
    match ext.as_deref() {
        Some("html" | "htm") => "text/html; charset=utf-8",
        Some("css") => "text/css; charset=utf-8",
        Some("js" | "mjs") => "text/javascript; charset=utf-8",
        Some("json") => "application/json",
        Some("md" | "markdown") => "text/markdown; charset=utf-8",
        Some("png") => "image/png",
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("gif") => "image/gif",
        Some("svg") => "image/svg+xml",
        Some("webp") => "image/webp",
        _ => "text/plain; charset=utf-8",
    }
}

/// A filename made safe for a quoted Content-Disposition value: quote,
/// backslash, and non-printable or non-ASCII characters become `_`.
fn disposition_name(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_graphic() && c != '"' && c != '\\' {
                c
            } else {
                '_'
            }
        })
        .collect()
}
