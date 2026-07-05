//! Credential seeding for live claude tests: copies the host login's
//! `.credentials.json` into a profile directory. The file's contents are
//! never read or printed.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

const CREDENTIALS_FILE: &str = ".credentials.json";

/// Copies the host claude login's `.credentials.json` into the profile
/// directory with mode 0600, panicking with instructions when no host
/// login exists.
pub(crate) fn seed_claude_credentials(profile_dir: &Path) {
    let config_dir = std::env::var_os("CLAUDE_CONFIG_DIR").map_or_else(
        || {
            let home = std::env::var_os("HOME").expect("HOME should be set");
            PathBuf::from(home).join(".claude")
        },
        PathBuf::from,
    );
    let source = config_dir.join(CREDENTIALS_FILE);
    assert!(
        source.is_file(),
        "no claude credentials at {}; log in with the claude CLI first or point CLAUDE_CONFIG_DIR at a logged-in config dir",
        source.display()
    );
    let target = profile_dir.join(CREDENTIALS_FILE);
    fs::copy(&source, &target).expect("the credential file should copy");
    fs::set_permissions(&target, fs::Permissions::from_mode(0o600))
        .expect("the credential file mode should set");
}
