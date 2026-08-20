//! Credential seeding for live tests: copies a host login's or a
//! dedicated file's credential artifact into a profile directory, and
//! copies a rotated artifact back over its dedicated source. The
//! files' contents are never read or printed.

use std::fs;
use std::io;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Where an engine's host login lives: the env var overriding the
/// config dir, the default config dir under `$HOME`, and the credential
/// artifact inside it (which doubles as the profile's file name).
pub(crate) struct HostLogin {
    pub(crate) dir_var: &'static str,
    pub(crate) default_dir: &'static str,
    pub(crate) file: &'static str,
}

/// Copies the host login's credential artifact into the profile
/// directory with mode 0600, panicking with instructions when no host
/// login exists.
pub(crate) fn seed_credentials(login: &HostLogin, profile_dir: &Path) {
    let config_dir = std::env::var_os(login.dir_var).map_or_else(
        || {
            let home = std::env::var_os("HOME").expect("HOME should be set");
            PathBuf::from(home).join(login.default_dir)
        },
        PathBuf::from,
    );
    let source = config_dir.join(login.file);
    assert!(
        source.is_file(),
        "no credentials at {}; log in with the engine's CLI first or point {} at a logged-in config dir",
        source.display(),
        login.dir_var
    );
    install_credential(&source, &profile_dir.join(login.file));
}

/// Where a dedicated live credential file lives: a ctx-owned artifact
/// at the path a process env var names, never a user's own login. The
/// engine's refresh rotates both tokens, so a copy of a user credential
/// forks a live token family; this file is its own lineage, seeded into
/// the profile before a run and written back after it.
pub(crate) struct FileLogin {
    /// The env var whose value is the source file's path.
    pub(crate) path_var: &'static str,
    /// The credential artifact's name inside the profile.
    pub(crate) file: &'static str,
}

/// Copies the env-named credential file into the profile directory with
/// mode 0600, panicking with instructions when the var is unset or
/// names no file.
pub(crate) fn seed_credential_file(login: &FileLogin, profile_dir: &Path) {
    let source = std::env::var_os(login.path_var);
    assert!(
        source.is_some(),
        "{} must name the dedicated live credential file for this engine; \
         export it before a live run",
        login.path_var
    );
    let source = PathBuf::from(source.unwrap());
    assert!(
        source.is_file(),
        "no credential file at {}; check {}",
        source.display(),
        login.path_var
    );
    install_credential(&source, &profile_dir.join(login.file));
}

/// Copies the profile's credential artifact back over the env-named
/// source when the run left it newer: an engine refresh rewrites the
/// profile copy with rotated tokens, superseding the source's refresh
/// token, so the newest copy is the lineage. A missing profile copy or
/// an already-newer source is a no-op. Returns the copy error so the
/// caller decides what a failed write-back costs; the bytes are moved
/// opaquely, never read.
pub(crate) fn write_back_credential_file(
    login: &FileLogin,
    profile_dir: &Path,
) -> Result<(), io::Error> {
    let Some(source) = std::env::var_os(login.path_var) else {
        return Ok(());
    };
    let source = PathBuf::from(source);
    let rotated = profile_dir.join(login.file);
    let Some(rotated_mtime) = mtime(&rotated) else {
        return Ok(());
    };
    if mtime(&source).is_some_and(|source_mtime| source_mtime >= rotated_mtime) {
        return Ok(());
    }
    fs::copy(&rotated, &source)?;
    fs::set_permissions(&source, fs::Permissions::from_mode(0o600))
}

fn mtime(path: &Path) -> Option<SystemTime> {
    fs::metadata(path).ok()?.modified().ok()
}

/// Installs a credential file copy with mode 0600.
fn install_credential(source: &Path, target: &Path) {
    fs::copy(source, target).expect("the credential file should copy");
    fs::set_permissions(target, fs::Permissions::from_mode(0o600))
        .expect("the credential file mode should set");
    // A sandboxed login writes this artifact as the sandbox user; match
    // that ownership so the engine can read it under a root daemon.
    let _ = std::os::unix::fs::chown(target, Some(ctx::sandbox::SANDBOX_UID), None);
}
