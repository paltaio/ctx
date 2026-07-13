//! Credential seeding for live tests: copies a host login's credential
//! artifact into a profile directory. The file's contents are never
//! read or printed.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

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
    let target = profile_dir.join(login.file);
    fs::copy(&source, &target).expect("the credential file should copy");
    fs::set_permissions(&target, fs::Permissions::from_mode(0o600))
        .expect("the credential file mode should set");
    // A sandboxed login writes this artifact as the sandbox user; match
    // that ownership so the engine can read it under a root daemon.
    let _ = std::os::unix::fs::chown(&target, Some(ctx::sandbox::SANDBOX_UID), None);
}
