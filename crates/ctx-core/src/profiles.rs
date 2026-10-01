//! Credential profiles: the per-engine directories holding real
//! credential files, the shadow-home symlinks that redirect an engine's
//! session state into session-owned storage, and the mount table wiring
//! both into a session's sandbox.
//!
//! A profile mounts at `/ctx/profile/<engine>` and is the engine's home
//! (`CLAUDE_CONFIG_DIR`, `CODEX_HOME`). Credential files stay real files
//! there so in-place rewrites propagate to the host. Everything else the
//! engine writes under its home is redirected by symlinks planted at
//! profile creation, each pointing at the container-absolute
//! `/ctx/engine/<engine>/<entry>` - so the same profile resolves to a
//! different session's state in every container.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt, symlink};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use ctx_engine::Profile;

use crate::store::{ENGINE_DIR, RUN_DIR, SESSIONS_DIR, WORKSPACE_DIR, valid_name};
use ctx_sandbox::{BindMount, MountMode, grant_to_sandbox_user};
pub use ctx_wire::profiles::ProfileKind;

/// The profiles root under the state directory, sibling of `sessions/`.
const PROFILES_DIR: &str = "profiles";

/// The suffix a profile's name takes to form its env-file name.
const ENV_FILE_SUFFIX: &str = ".env.json";

/// Where the session workspace mounts in the sandbox.
pub const WORKSPACE_MOUNT: &str = "/workspace";

/// Where the session run directory (sockets) mounts in the sandbox.
const SOCK_MOUNT: &str = "/ctx/sock";

/// Where the embedder helpers directory mounts in the sandbox.
const HELPERS_MOUNT: &str = "/ctx/bin";

/// Where a kit's persistent memory directory mounts in the sandbox.
const MEMORY_MOUNT: &str = "/ctx/memory";

/// A failure in a profile operation.
#[derive(Debug, thiserror::Error)]
pub enum ProfileError {
    #[error("invalid name {name:?}")]
    InvalidName { name: String },
    #[error("no profile {engine}/{name}")]
    NotFound { engine: String, name: String },
    #[error("profile {engine}/{name} already exists")]
    Exists { engine: String, name: String },
    #[error("{} does not fit the shadow-home layout", path.display())]
    ShadowOccupied { path: PathBuf },
    #[error("io error at {}", path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("invalid json in {}", path.display())]
    Json {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
}

fn io_err(path: &Path, source: io::Error) -> ProfileError {
    ProfileError::Io {
        path: path.to_owned(),
        source,
    }
}

fn json_err(path: &Path, source: serde_json::Error) -> ProfileError {
    ProfileError::Json {
        path: path.to_owned(),
        source,
    }
}

/// Whether a shadow entry is a directory or a file under the engine home.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShadowKind {
    Dir,
    File,
}

/// One engine-home entry redirected into session-owned state. `name`
/// is a path relative to the engine home, nesting allowed; a nested
/// entry's intermediate parents materialize as real directories in the
/// profile, never symlinks, since a parent can hold profile-owned
/// credential files beside symlinked children.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShadowEntry {
    pub name: &'static str,
    pub kind: ShadowKind,
}

const fn dir(name: &'static str) -> ShadowEntry {
    ShadowEntry {
        name,
        kind: ShadowKind::Dir,
    }
}

const fn file(name: &'static str) -> ShadowEntry {
    ShadowEntry {
        name,
        kind: ShadowKind::File,
    }
}

/// Everything claude writes under `CLAUDE_CONFIG_DIR` besides the
/// profile-owned credential artifacts (`.credentials.json`,
/// `.claude.json`, `backups/`).
const CLAUDE_SHADOW: &[ShadowEntry] = &[
    dir("projects"),
    dir("sessions"),
    dir("session-env"),
    dir("shell-snapshots"),
    dir("statsig"),
    dir("telemetry"),
    dir("logs"),
    dir("file-history"),
    file("history.jsonl"),
    file(".last-cleanup"),
];

/// Everything codex writes under `CODEX_HOME` besides the profile-owned
/// credential artifacts (`auth.json`, `models_cache.json`,
/// `installation_id`).
///
/// The sqlite `-wal`/`-shm` sidecars need no entries: sqlite resolves
/// the main db symlink and creates its journals next to the resolved
/// file, so shadowing the main db is sufficient. The sqlite basenames
/// carry a schema-version suffix tied to the pinned codex; a codex
/// version bump must re-verify these names.
const CODEX_SHADOW: &[ShadowEntry] = &[
    dir("sessions"),
    dir("shell_snapshots"),
    dir("skills"),
    dir("log"),
    dir("tmp"),
    file("config.toml"),
    file("AGENTS.md"),
    file("state_5.sqlite"),
    file("goals_1.sqlite"),
    file("logs_2.sqlite"),
    file("memories_1.sqlite"),
    file("queue_1.sqlite"),
    file("thread_history_1.sqlite"),
    dir("thread-writer-locks"),
];

/// Everything opencode writes under its `HOME` besides the
/// profile-owned artifacts (`auth.json`, `mcp-auth.json`, the
/// `.config/opencode` tree, `.cache/opencode`), which live beside the
/// symlinked entries, so `.local/share/opencode` is a real directory.
///
/// Every directory target must exist before the engine runs: opencode
/// crashes at startup on a dangling directory symlink (a non-recursive
/// mkdir dying EEXIST). The sqlite `-wal`/`-shm` sidecars need no
/// entries: sqlite resolves the main db symlink and creates its
/// journals next to the resolved file.
const OPENCODE_SHADOW: &[ShadowEntry] = &[
    dir(".local/share/opencode/log"),
    dir(".local/share/opencode/repos"),
    dir(".local/share/opencode/storage"),
    dir(".local/share/opencode/snapshot"),
    dir(".local/share/opencode/worktree"),
    dir(".local/share/opencode/plans"),
    dir(".local/share/opencode/tool-output"),
    dir(".local/state/opencode"),
    file(".local/share/opencode/opencode.db"),
];

/// Everything grok writes under its home besides the profile-owned
/// artifacts (`agent_id`, `auth.json` and its `.lock`,
/// `.metadata_version`, `.config-init.lock`, `managed_config.lock`,
/// `installed-plugins/registry.lock`, `README.md`, `docs/`,
/// `models_cache.json`, `version.json`, `bundled/`).
///
/// The session search index (`sessions/session_search.sqlite`) rides
/// the `sessions` dir symlink; sqlite creates its `-wal`/`-shm`
/// sidecars next to the resolved file. The two `grove` dirs hold
/// `pin_gc_orphans.json`, rewritten on every new session by temp-file
/// rename, which would replace a file symlink with a real file, so
/// the dirs carry the entries. Every target must exist before the
/// engine runs: grok follows a dangling symlink into nothing silently,
/// losing state with no error.
const GROK_SHADOW: &[ShadowEntry] = &[
    dir("sessions"),
    dir("logs"),
    dir("memtrace"),
    dir("worktrees"),
    dir("memory"),
    dir("trace-exports"),
    dir("crash"),
    dir("debug"),
    dir("grove"),
    dir(".local/share/grove"),
    file("config.toml"),
    file("worktrees.db"),
];

/// The engine-home entries redirected into session-owned state; empty
/// for engines with no shadow scheme.
pub fn shadow_entries(engine: &str) -> &'static [ShadowEntry] {
    match engine {
        "claude" => CLAUDE_SHADOW,
        "codex" => CODEX_SHADOW,
        "opencode" => OPENCODE_SHADOW,
        "grok" => GROK_SHADOW,
        _ => &[],
    }
}

/// The named profile, without touching the filesystem.
///
/// # Errors
///
/// Returns [`ProfileError::InvalidName`] when a component would escape
/// the profiles root.
pub fn profile(state_dir: &Path, engine: &str, name: &str) -> Result<Profile, ProfileError> {
    check_name(engine)?;
    check_name(name)?;
    Ok(Profile {
        name: name.to_owned(),
        dir: state_dir.join(PROFILES_DIR).join(engine).join(name),
    })
}

/// Materializes a profile: creates its directory (mode 0700, handed to
/// the sandbox user that runs the engine against it) and plants
/// the engine's shadow-home symlinks, each targeting the
/// container-absolute `/ctx/engine/<engine>/<entry>`. A nested entry's
/// intermediate parents are created first as real directories.
/// Idempotent: existing symlinks are left (retargeted if wrong), and a
/// real file or directory at a shadow path - or anything but a real
/// directory at a parent path - is refused rather than deleted.
///
/// # Errors
///
/// Returns an error for an invalid component, an occupied shadow path,
/// or a filesystem failure.
pub fn ensure(state_dir: &Path, engine: &str, name: &str) -> Result<Profile, ProfileError> {
    let profile = profile(state_dir, engine, name)?;
    fs::create_dir_all(&profile.dir).map_err(|e| io_err(&profile.dir, e))?;
    fs::set_permissions(&profile.dir, fs::Permissions::from_mode(0o700))
        .map_err(|e| io_err(&profile.dir, e))?;
    grant_to_sandbox_user(&profile.dir);
    for entry in shadow_entries(engine) {
        let link = profile.dir.join(entry.name);
        let target = PathBuf::from(engine_state_mount(engine)).join(entry.name);
        materialize_parents(&profile.dir, entry.name)?;
        match fs::symlink_metadata(&link) {
            Ok(meta) if meta.file_type().is_symlink() => {
                if fs::read_link(&link).map_err(|e| io_err(&link, e))? == target {
                    continue;
                }
                fs::remove_file(&link).map_err(|e| io_err(&link, e))?;
                symlink(&target, &link).map_err(|e| io_err(&link, e))?;
            }
            Ok(_) => return Err(ProfileError::ShadowOccupied { path: link }),
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                symlink(&target, &link).map_err(|e| io_err(&link, e))?;
            }
            Err(e) => return Err(io_err(&link, e)),
        }
    }
    Ok(profile)
}

/// Materializes a nested shadow entry's intermediate parents as real
/// directories in the profile, each handed to the sandbox user. A
/// parent is never a symlink - it can hold profile-owned credential
/// files beside symlinked children - so anything else at a parent path
/// is refused. Flat entry names have no parents and pass through.
fn materialize_parents(profile_dir: &Path, entry_name: &str) -> Result<(), ProfileError> {
    let Some(parent) = Path::new(entry_name).parent() else {
        return Ok(());
    };
    let mut dir = profile_dir.to_owned();
    for component in parent.components() {
        dir.push(component);
        match fs::symlink_metadata(&dir) {
            Ok(meta) if meta.is_dir() => {}
            Ok(_) => return Err(ProfileError::ShadowOccupied { path: dir }),
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                fs::create_dir(&dir).map_err(|e| io_err(&dir, e))?;
                grant_to_sandbox_user(&dir);
            }
            Err(e) => return Err(io_err(&dir, e)),
        }
    }
    Ok(())
}

/// Creates an empty profile of the given kind, materialized exactly as
/// a login target ([`ensure`]) so a later login or mount finds the same
/// directory. An `env`-kind profile persists its kind through the
/// sibling env file with an empty map; an `oauth` profile writes no env
/// file, absence meaning `oauth`, and removes any stale sibling env
/// file an interrupted delete left behind.
///
/// # Errors
///
/// Returns [`ProfileError::Exists`] when the profile already exists,
/// and an error for an invalid component or a filesystem failure.
pub fn create(
    state_dir: &Path,
    engine: &str,
    name: &str,
    kind: ProfileKind,
) -> Result<Profile, ProfileError> {
    let profile = profile(state_dir, engine, name)?;
    if profile.dir.exists() {
        return Err(ProfileError::Exists {
            engine: engine.to_owned(),
            name: name.to_owned(),
        });
    }
    let profile = ensure(state_dir, engine, name)?;
    match kind {
        ProfileKind::Env => save_env(
            state_dir,
            engine,
            name,
            &ProfileEnv {
                kind,
                env: BTreeMap::new(),
            },
        )?,
        ProfileKind::Oauth => {
            // Absence of the env file is what marks the profile oauth,
            // so a stale one left by an interrupted delete must go.
            let env_path = env_file(state_dir, engine, name)?;
            match fs::remove_file(&env_path) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return Err(io_err(&env_path, e)),
            }
        }
    }
    Ok(profile)
}

/// Lists materialized profiles as engine and name pairs, sorted; with an
/// engine, only that engine's. Missing directories list as empty.
///
/// # Errors
///
/// Returns an error for an invalid engine name or an unreadable
/// profiles directory.
pub fn list(state_dir: &Path, engine: Option<&str>) -> Result<Vec<(String, String)>, ProfileError> {
    let root = state_dir.join(PROFILES_DIR);
    let engines = match engine {
        Some(engine) => {
            check_name(engine)?;
            vec![engine.to_owned()]
        }
        None => dir_names(&root)?,
    };
    let mut profiles = Vec::new();
    for engine in engines {
        for name in dir_names(&root.join(&engine))? {
            profiles.push((engine.clone(), name));
        }
    }
    profiles.sort();
    Ok(profiles)
}

/// Deletes one profile: its directory tree, credentials included, and
/// its sibling env file, so a later profile of the same name inherits
/// neither kind nor env. The env file is removed even when the
/// directory is already gone.
///
/// # Errors
///
/// Returns [`ProfileError::NotFound`] when the profile does not exist.
pub fn delete(state_dir: &Path, engine: &str, name: &str) -> Result<(), ProfileError> {
    let profile = profile(state_dir, engine, name)?;
    let removed = match fs::remove_dir_all(&profile.dir) {
        Ok(()) => true,
        Err(e) if e.kind() == io::ErrorKind::NotFound => false,
        Err(e) => return Err(io_err(&profile.dir, e)),
    };
    let env_path = env_file(state_dir, engine, name)?;
    match fs::remove_file(&env_path) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(io_err(&env_path, e)),
    }
    if removed {
        Ok(())
    } else {
        Err(ProfileError::NotFound {
            engine: engine.to_owned(),
            name: name.to_owned(),
        })
    }
}

/// A profile's host-side metadata: its kind and env map. Stored at
/// `profiles/<engine>/<name>.env.json`, a sibling of the profile
/// directory, so no sandbox mount ever contains it; only the daemon
/// reads the values.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProfileEnv {
    #[serde(default)]
    pub kind: ProfileKind,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
}

/// The profile's env-file path: `profiles/<engine>/<name>.env.json`.
fn env_file(state_dir: &Path, engine: &str, name: &str) -> Result<PathBuf, ProfileError> {
    check_name(engine)?;
    check_name(name)?;
    Ok(state_dir
        .join(PROFILES_DIR)
        .join(engine)
        .join(format!("{name}{ENV_FILE_SUFFIX}")))
}

/// Reads a profile's env file. A profile without one is kind `oauth`
/// with an empty map.
///
/// # Errors
///
/// Returns an error for an invalid component, an unreadable file, or
/// invalid json.
pub fn load_env(state_dir: &Path, engine: &str, name: &str) -> Result<ProfileEnv, ProfileError> {
    let path = env_file(state_dir, engine, name)?;
    let data = match fs::read(&path) {
        Ok(data) => data,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(ProfileEnv::default()),
        Err(e) => return Err(io_err(&path, e)),
    };
    serde_json::from_slice(&data).map_err(|e| json_err(&path, e))
}

/// Writes a profile's env file, mode 0600, creating the engine
/// directory if missing.
///
/// # Errors
///
/// Returns an error for an invalid component or a filesystem failure.
pub fn save_env(
    state_dir: &Path,
    engine: &str,
    name: &str,
    env: &ProfileEnv,
) -> Result<(), ProfileError> {
    let path = env_file(state_dir, engine, name)?;
    let dir = state_dir.join(PROFILES_DIR).join(engine);
    fs::create_dir_all(&dir).map_err(|e| io_err(&dir, e))?;
    let tmp = dir.join(format!("{name}{ENV_FILE_SUFFIX}.tmp"));
    let mut data = serde_json::to_vec_pretty(env).map_err(|e| json_err(&path, e))?;
    data.push(b'\n');
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(&tmp)
        .map_err(|e| io_err(&tmp, e))?;
    // The open mode applies only on creation; a tmp file left by a
    // crashed save keeps its old permissions, so clamp before the
    // values land.
    file.set_permissions(fs::Permissions::from_mode(0o600))
        .map_err(|e| io_err(&tmp, e))?;
    file.write_all(&data).map_err(|e| io_err(&tmp, e))?;
    // Synced before the rename so the rename can never publish a
    // partial file under the env-file name.
    file.sync_data().map_err(|e| io_err(&tmp, e))?;
    drop(file);
    fs::rename(&tmp, &path).map_err(|e| io_err(&path, e))
}

/// Replaces a profile's env map in full, keeping its stored kind.
///
/// # Errors
///
/// Returns [`ProfileError::NotFound`] when the profile does not exist,
/// and an error for an invalid component, an unreadable env file, or a
/// filesystem failure.
pub fn set_env(
    state_dir: &Path,
    engine: &str,
    name: &str,
    env: BTreeMap<String, String>,
) -> Result<(), ProfileError> {
    let mut stored = existing_env(state_dir, engine, name)?;
    stored.env = env;
    save_env(state_dir, engine, name, &stored)
}

/// The names of a profile's env keys, sorted; the values stay in the
/// host-side file.
///
/// # Errors
///
/// Returns [`ProfileError::NotFound`] when the profile does not exist,
/// and an error for an invalid component or an unreadable env file.
pub fn env_names(state_dir: &Path, engine: &str, name: &str) -> Result<Vec<String>, ProfileError> {
    Ok(existing_env(state_dir, engine, name)?
        .env
        .into_keys()
        .collect())
}

/// Loads the env of a profile that must already be materialized.
fn existing_env(state_dir: &Path, engine: &str, name: &str) -> Result<ProfileEnv, ProfileError> {
    let profile = profile(state_dir, engine, name)?;
    if !profile.dir.is_dir() {
        return Err(ProfileError::NotFound {
            engine: engine.to_owned(),
            name: name.to_owned(),
        });
    }
    load_env(state_dir, engine, name)
}

/// The names of a directory's subdirectories; a missing directory has
/// none.
fn dir_names(dir: &Path) -> Result<Vec<String>, ProfileError> {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(io_err(dir, e)),
    };
    let mut names = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| io_err(dir, e))?;
        if entry.path().is_dir() {
            names.push(entry.file_name().to_string_lossy().into_owned());
        }
    }
    Ok(names)
}

/// The bind mounts for one session's container: the workspace (the
/// external path when the session was created with one, the session-owned
/// directory otherwise), the run directory, and, per engine in the
/// session's profiles map, one profile mount, one session-owned
/// engine-state mount, and, when `pins` carries the engine, a read-only
/// engine-binary mount of the pinned version's cache directory. A `kit`
/// adds a read-write mount of the kit's memory directory at
/// `/ctx/memory`; a `helpers_dir` adds a read-only mount of that
/// directory at `/ctx/bin`.
///
/// # Errors
///
/// Returns [`ProfileError::InvalidName`] when a component would escape
/// the state directory.
pub fn session_mounts(
    state_dir: &Path,
    sid: &str,
    workspace: Option<&Path>,
    profiles: &BTreeMap<String, String>,
    pins: &BTreeMap<String, String>,
    kit: Option<&str>,
    helpers_dir: Option<&Path>,
) -> Result<Vec<BindMount>, ProfileError> {
    check_name(sid)?;
    let session = state_dir.join(SESSIONS_DIR).join(sid);
    let mut mounts = vec![
        BindMount {
            host: workspace.map_or_else(|| session.join(WORKSPACE_DIR), Path::to_path_buf),
            container: WORKSPACE_MOUNT.to_owned(),
            mode: MountMode::ReadWrite,
        },
        BindMount {
            host: session.join(RUN_DIR),
            container: SOCK_MOUNT.to_owned(),
            mode: MountMode::ReadWrite,
        },
    ];
    for (engine, name) in profiles {
        mounts.push(BindMount {
            host: profile(state_dir, engine, name)?.dir,
            container: format!("/ctx/profile/{engine}"),
            mode: MountMode::ReadWrite,
        });
        mounts.push(BindMount {
            host: session.join(ENGINE_DIR).join(engine),
            container: engine_state_mount(engine),
            mode: MountMode::ReadWrite,
        });
        if let Some(version) = pins.get(engine) {
            check_name(version)?;
            // The directory, not the binary file: a single-file bind
            // pins the inode, and a corrupt-entry replacement would
            // strand the mount.
            mounts.push(BindMount {
                host: ctx_image::cache::version_dir(state_dir, engine, version),
                container: format!("/ctx/engine-bin/{engine}"),
                mode: MountMode::ReadOnly,
            });
        }
    }
    if let Some(name) = kit {
        check_name(name)?;
        mounts.push(BindMount {
            host: crate::kits::memory_dir(state_dir, name),
            container: MEMORY_MOUNT.to_owned(),
            mode: MountMode::ReadWrite,
        });
    }
    if let Some(dir) = helpers_dir {
        mounts.push(BindMount {
            host: dir.to_owned(),
            container: HELPERS_MOUNT.to_owned(),
            mode: MountMode::ReadOnly,
        });
    }
    Ok(mounts)
}

/// Where a session's engine-owned state mounts in the sandbox: the
/// target root of the profile's shadow symlinks.
fn engine_state_mount(engine: &str) -> String {
    format!("/ctx/engine/{engine}")
}

/// Whether a name fits the profile-name grammar: a safe single path
/// component that cannot alias a profile's sibling env file.
pub(crate) fn valid_profile_name(name: &str) -> bool {
    valid_name(name) && !name.ends_with(ENV_FILE_SUFFIX)
}

fn check_name(name: &str) -> Result<(), ProfileError> {
    if !valid_profile_name(name) {
        return Err(ProfileError::InvalidName {
            name: name.to_owned(),
        });
    }
    Ok(())
}
