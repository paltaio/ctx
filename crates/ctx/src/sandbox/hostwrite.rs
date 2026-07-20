//! Guarded host-side writes into sandbox-writable mounts. The
//! directories these helpers write into bind read-write into session
//! sandboxes, so between authoring passes any entry - a target file, a
//! managed directory level, a scratch path - may have been replaced
//! from inside the sandbox with a symlink pointing elsewhere or with a
//! directory that wedges a plain create-and-rename. Every helper treats
//! what it finds as disposable: nothing is written through an existing
//! entry, and a planted obstruction is removed and replaced instead of
//! surfacing as a write failure.

use std::io;
use std::io::Write as _;
use std::os::unix::fs::{OpenOptionsExt as _, PermissionsExt as _};
use std::path::{Path, PathBuf};

use super::SANDBOX_UID;

/// Hands an already-open file or directory to the sandbox user through
/// its fd, so a path entry swapped for a symlink after the open can
/// never redirect the ownership change. Best-effort, like
/// [`grant_to_sandbox_user`](super::grant_to_sandbox_user): a failure
/// warns and leaves ownership as is. `path` only labels the warning.
pub(crate) fn grant_fd_to_sandbox_user(path: &Path, file: &std::fs::File) {
    if let Err(e) = std::os::unix::fs::fchown(file, Some(SANDBOX_UID), None) {
        tracing::warn!(path = %path.display(), error = %e, "could not hand path to sandbox user");
    }
}

/// Opens the real directory at `path`: `O_DIRECTORY` refuses anything
/// that is not a directory and `O_NOFOLLOW` refuses a symlink planted
/// at the leaf.
fn open_real_dir(path: &Path) -> io::Result<std::fs::File> {
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(nix::libc::O_DIRECTORY | nix::libc::O_NOFOLLOW)
        .open(path)
}

/// Hands the directory at `path` - inside a sandbox-writable mount, so
/// the entry may have been swapped since it was created - to the
/// sandbox user, changing ownership through an `O_NOFOLLOW` fd: a
/// symlink planted at the path fails the open and is never followed.
/// Best-effort: a failure warns and leaves ownership as is.
pub(crate) fn grant_dir_to_sandbox_user(path: &Path) {
    match open_real_dir(path) {
        Ok(dir) => grant_fd_to_sandbox_user(path, &dir),
        Err(e) => {
            tracing::warn!(path = %path.display(), error = %e, "could not hand path to sandbox user");
        }
    }
}

/// Removes whatever sits at `path` - a file, a directory tree, or a
/// symlink itself, never its target; absence is fine.
pub(crate) fn remove_any(path: &Path) -> io::Result<()> {
    let result = match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.is_dir() => std::fs::remove_dir_all(path),
        Ok(_) => std::fs::remove_file(path),
        Err(e) => Err(e),
    };
    match result {
        Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

/// Ensures `path` is a real directory, not a symlink to one: a missing
/// entry is created, anything else is removed and replaced. Returns
/// whether the directory was created, so callers can hand fresh levels
/// to the sandbox user. The parent must already exist.
pub(crate) fn ensure_real_dir(path: &Path) -> io::Result<bool> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.is_dir() => return Ok(false),
        Ok(_) => remove_any(path)?,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    std::fs::create_dir(path)?;
    Ok(true)
}

/// Renames `from` onto `to`, clearing a directory planted at the
/// destination: a plain rename already replaces a file or a symlink
/// without following it, so only the error kinds a directory at either
/// end of the destination produces (POSIX allows `EEXIST` where Linux
/// gives `ENOTEMPTY`) trigger the remove-and-retry.
pub(crate) fn rename_replacing(from: &Path, to: &Path) -> io::Result<()> {
    let Err(e) = std::fs::rename(from, to) else {
        return Ok(());
    };
    if !matches!(
        e.kind(),
        io::ErrorKind::IsADirectory
            | io::ErrorKind::DirectoryNotEmpty
            | io::ErrorKind::AlreadyExists
            | io::ErrorKind::NotADirectory
    ) {
        return Err(e);
    }
    remove_any(to)?;
    std::fs::rename(from, to)
}

/// Writes `content` at `path` through an exclusive create of a sibling
/// `<path>.tmp` and a rename: whatever occupies the scratch path is
/// removed first, the exclusive create refuses to follow a symlink
/// appearing after that, and the data is synced before the rename so
/// the rename can never publish a partial file. `mode` applies at
/// create time and is re-applied umask-free before the file lands.
pub(crate) fn write_replacing(path: &Path, content: &[u8], mode: Option<u32>) -> io::Result<()> {
    stage_and_publish(path, content, mode, false)
}

/// [`write_replacing`], additionally handing the file to the sandbox
/// user through the open fd before it lands.
pub(crate) fn write_replacing_granted(
    path: &Path,
    content: &[u8],
    mode: Option<u32>,
) -> io::Result<()> {
    stage_and_publish(path, content, mode, true)
}

fn stage_and_publish(
    path: &Path,
    content: &[u8],
    mode: Option<u32>,
    grant: bool,
) -> io::Result<()> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    remove_any(&tmp)?;
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    if let Some(mode) = mode {
        opts.mode(mode);
    }
    let mut out = opts.open(&tmp)?;
    out.write_all(content)?;
    if let Some(mode) = mode {
        out.set_permissions(std::fs::Permissions::from_mode(mode))?;
    }
    if grant {
        grant_fd_to_sandbox_user(path, &out);
    }
    out.sync_data()?;
    drop(out);
    rename_replacing(&tmp, path)
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests unwrap on failure")]
mod tests {
    use std::fs;
    use std::os::unix::fs::symlink;

    use tempfile::TempDir;

    use super::*;

    #[test]
    fn ensure_real_dir_creates_a_missing_directory() {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path().join("d");
        assert!(ensure_real_dir(&dir).unwrap());
        assert!(fs::symlink_metadata(&dir).unwrap().is_dir());
    }

    #[test]
    fn ensure_real_dir_keeps_an_existing_directory_and_its_content() {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path().join("d");
        fs::create_dir(&dir).unwrap();
        fs::write(dir.join("keep"), "kept\n").unwrap();
        assert!(!ensure_real_dir(&dir).unwrap());
        assert_eq!(fs::read_to_string(dir.join("keep")).unwrap(), "kept\n");
    }

    #[test]
    fn ensure_real_dir_replaces_a_file() {
        let tmp = TempDir::new().unwrap();
        let dir = tmp.path().join("d");
        fs::write(&dir, "occupied").unwrap();
        assert!(ensure_real_dir(&dir).unwrap());
        assert!(fs::symlink_metadata(&dir).unwrap().is_dir());
    }

    #[test]
    fn ensure_real_dir_removes_a_symlink_without_touching_its_target() {
        let tmp = TempDir::new().unwrap();
        let target = tmp.path().join("target");
        fs::create_dir(&target).unwrap();
        fs::write(target.join("canary"), "safe\n").unwrap();
        let dir = tmp.path().join("d");
        symlink(&target, &dir).unwrap();
        assert!(ensure_real_dir(&dir).unwrap());
        let meta = fs::symlink_metadata(&dir).unwrap();
        assert!(meta.is_dir() && !meta.file_type().is_symlink());
        assert_eq!(fs::read_to_string(target.join("canary")).unwrap(), "safe\n");
    }

    #[test]
    fn remove_any_removes_a_symlink_not_its_target() {
        let tmp = TempDir::new().unwrap();
        let target = tmp.path().join("target");
        fs::create_dir(&target).unwrap();
        fs::write(target.join("canary"), "safe\n").unwrap();
        let link = tmp.path().join("link");
        symlink(&target, &link).unwrap();
        remove_any(&link).unwrap();
        assert!(!link.exists());
        assert_eq!(fs::read_to_string(target.join("canary")).unwrap(), "safe\n");
    }

    #[test]
    fn write_replacing_writes_and_overwrites() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("f");
        write_replacing(&path, b"one\n", None).unwrap();
        write_replacing(&path, b"two\n", None).unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), "two\n");
        assert!(!tmp.path().join("f.tmp").exists());
    }

    #[test]
    fn write_replacing_clears_a_directory_planted_at_the_scratch_path() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("f");
        fs::create_dir(tmp.path().join("f.tmp")).unwrap();
        fs::write(tmp.path().join("f.tmp/keep"), "x").unwrap();
        write_replacing(&path, b"real\n", None).unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), "real\n");
    }

    #[test]
    fn write_replacing_clears_a_directory_planted_at_the_destination() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("f");
        fs::create_dir(&path).unwrap();
        fs::write(path.join("keep"), "x").unwrap();
        write_replacing(&path, b"real\n", None).unwrap();
        assert!(fs::symlink_metadata(&path).unwrap().is_file());
        assert_eq!(fs::read_to_string(&path).unwrap(), "real\n");
    }

    #[test]
    fn write_replacing_replaces_symlinks_without_writing_through_them() {
        let tmp = TempDir::new().unwrap();
        let canary = tmp.path().join("canary");
        fs::write(&canary, "safe\n").unwrap();
        let path = tmp.path().join("f");
        symlink(&canary, &path).unwrap();
        symlink(&canary, tmp.path().join("f.tmp")).unwrap();
        write_replacing(&path, b"real\n", None).unwrap();
        let meta = fs::symlink_metadata(&path).unwrap();
        assert!(meta.is_file() && !meta.file_type().is_symlink());
        assert_eq!(fs::read_to_string(&path).unwrap(), "real\n");
        assert_eq!(fs::read_to_string(&canary).unwrap(), "safe\n");
    }

    #[test]
    fn write_replacing_sets_the_requested_mode() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("f");
        write_replacing(&path, b"x", Some(0o666)).unwrap();
        let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o666);
    }

    #[test]
    fn the_grant_open_refuses_symlinks_and_non_directories() {
        let tmp = TempDir::new().unwrap();
        let target = tmp.path().join("target");
        fs::create_dir(&target).unwrap();
        let link = tmp.path().join("link");
        symlink(&target, &link).unwrap();
        let file = tmp.path().join("file");
        fs::write(&file, "x").unwrap();

        assert!(open_real_dir(&target).is_ok());
        assert!(
            open_real_dir(&link).is_err(),
            "a symlink at the grant path is never followed"
        );
        assert!(open_real_dir(&file).is_err());
    }

    #[test]
    fn rename_replacing_clears_a_directory_in_the_way_of_a_directory() {
        let tmp = TempDir::new().unwrap();
        let from = tmp.path().join("from");
        fs::create_dir(&from).unwrap();
        fs::write(from.join("real"), "real\n").unwrap();
        let to = tmp.path().join("to");
        fs::create_dir(&to).unwrap();
        fs::write(to.join("planted"), "x").unwrap();
        rename_replacing(&from, &to).unwrap();
        assert_eq!(fs::read_to_string(to.join("real")).unwrap(), "real\n");
        assert!(!to.join("planted").exists());
    }
}
