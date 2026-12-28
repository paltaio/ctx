//! Shared fork file handling: a transcript is looked up in the parent's
//! engine-state dir, and a verified prefix of it lands at its anchored
//! relative path under a fork's.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use ctx_engine::{EngineError, ForkPrefix, failed};
use ctx_sandbox::grant_to_sandbox_user;
use ctx_sandbox::hostread::open_beneath;

/// `rel` when it is a regular file under `state_dir`. The sandbox writes
/// there, so a path with a symlink in it is none.
pub(crate) fn regular_file(state_dir: &Path, rel: PathBuf) -> Option<PathBuf> {
    open_beneath(state_dir, &rel).is_ok().then_some(rel)
}

/// Writes a fork prefix at its anchored relative path under
/// `dst_state_dir` and returns the preserved native id. The write is
/// temp-file-and-rename, so no torn transcript is ever visible under
/// its final name, and every directory created on the way plus the
/// planted file are handed to the sandbox user, so the engine can read
/// and append to them when the daemon runs as another uid.
pub(crate) fn plant_prefix(
    prefix: &ForkPrefix,
    dst_state_dir: &Path,
) -> Result<String, EngineError> {
    let mut dir = dst_state_dir.to_owned();
    if let Some(parent) = prefix.path.parent() {
        for part in parent.components() {
            dir.push(part);
            match fs::create_dir(&dir) {
                Ok(()) => grant_to_sandbox_user(&dir),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
                Err(e) => return Err(failed(format!("cannot create {}: {e}", dir.display()))),
            }
        }
    }
    let path = dst_state_dir.join(&prefix.path);
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, &prefix.bytes)
        .map_err(|e| failed(format!("cannot write {}: {e}", tmp.display())))?;
    fs::rename(&tmp, &path)
        .map_err(|e| failed(format!("cannot rename into {}: {e}", path.display())))?;
    grant_to_sandbox_user(&path);
    Ok(prefix.native_id.clone())
}
