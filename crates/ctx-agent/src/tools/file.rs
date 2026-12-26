//! What read, write and edit share: opening a file without blocking, the
//! read ledger, and replacing a file's content.

use std::collections::HashMap;
use std::ffi::OsString;
use std::fs::{self, DirBuilder, File, Metadata, OpenOptions, Permissions};
use std::io::{self, Read, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

use nix::fcntl::OFlag;
use nix::unistd::geteuid;

/// The largest file edit reads and the largest content write takes.
pub(super) const MAX_FILE_BYTES: u64 = 4 << 20;

/// The path a tool argument names: relative to `cwd` unless absolute.
pub(super) fn resolve(cwd: &Path, path: &str) -> PathBuf {
    cwd.join(path)
}

/// Opens `path` for reading without blocking on a FIFO or a device.
pub(super) fn open_nonblocking(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .read(true)
        .custom_flags(OFlag::O_NONBLOCK.bits())
        .open(path)
}

/// Reads into `buf`; a read that would block counts as the end of the
/// data.
pub(super) fn read_some(file: &mut impl Read, buf: &mut [u8]) -> io::Result<usize> {
    loop {
        match file.read(buf) {
            Ok(n) => return Ok(n),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => return Ok(0),
            Err(e) => return Err(e),
        }
    }
}

/// Reads the whole of `file`, at most `limit` bytes.
pub(super) fn read_all(file: &mut File, limit: u64) -> io::Result<Vec<u8>> {
    let limit = usize::try_from(limit).unwrap_or(usize::MAX);
    let mut data = Vec::new();
    let mut buf = vec![0; 64 << 10];
    while data.len() < limit {
        let want = (limit - data.len()).min(buf.len());
        let n = read_some(file, &mut buf[..want])?;
        if n == 0 {
            break;
        }
        data.extend_from_slice(&buf[..n]);
    }
    Ok(data)
}

/// Whether `path` is a symlink whose target is missing, for a path that
/// was not found.
pub(super) fn dangling(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_symlink())
}

/// `text` split into lines: on `\n`, one trailing `\r` removed from each;
/// a final `\n` does not start another line.
pub(super) fn lines(text: &str) -> Vec<&str> {
    let body = text.strip_suffix('\n').unwrap_or(text);
    if text.is_empty() {
        return Vec::new();
    }
    body.split('\n')
        .map(|line| line.strip_suffix('\r').unwrap_or(line))
        .collect()
}

/// The files read in this session: `(dev, ino)` to `(mtime_ns, size)` as
/// the last read or write left them.
#[derive(Debug, Default)]
pub(crate) struct Ledger {
    files: HashMap<(u64, u64), (i128, u64)>,
}

fn key(meta: &Metadata) -> (u64, u64) {
    (meta.dev(), meta.ino())
}

fn stamp(meta: &Metadata) -> (i128, u64) {
    let ns = i128::from(meta.mtime()) * 1_000_000_000 + i128::from(meta.mtime_nsec());
    (ns, meta.size())
}

/// Where a file stands in [`Ledger`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum State {
    Unread,
    Current,
    Stale,
}

impl Ledger {
    pub(super) fn record(&mut self, meta: &Metadata) {
        self.files.insert(key(meta), stamp(meta));
    }

    pub(super) fn state(&self, meta: &Metadata) -> State {
        match self.files.get(&key(meta)) {
            None => State::Unread,
            Some(seen) if *seen != stamp(meta) => State::Stale,
            Some(_) => State::Current,
        }
    }

    /// Refuses a change to a file not read in this session, or changed on
    /// disk since.
    pub(super) fn check(&self, path: &str, meta: &Metadata) -> Result<(), String> {
        match self.state(meta) {
            State::Unread => Err(format!(
                "{path} has not been read in this session. Read it before editing."
            )),
            State::Stale => Err(format!(
                "{path} changed on disk since it was last read. Read it again before editing."
            )),
            State::Current => Ok(()),
        }
    }
}

/// Where new content goes.
#[derive(Debug)]
pub(super) enum Target {
    /// An existing regular file, `meta` its status.
    Existing { path: PathBuf, meta: Metadata },
    /// A file to create at `path`.
    New { path: PathBuf },
}

/// Puts `content` at `target` and returns the status of the file written.
/// `shown` is the path as the call gave it, for error texts.
///
/// The content goes to a temp file next to the resolved target, which is
/// renamed over it, so a symlink stays a symlink and its target is
/// replaced. A file with more than one link, or whose directory refuses
/// the temp file, is written in place.
pub(super) fn store(shown: &str, target: &Target, content: &[u8]) -> Result<Metadata, String> {
    let cannot = |e: io::Error| format!("cannot write {shown}: {e}");
    let (resolved, meta) = match target {
        Target::Existing { path, meta } => (fs::canonicalize(path).map_err(cannot)?, Some(meta)),
        Target::New { path } => (new_target(shown, path)?, None),
    };
    if meta.is_some_and(|m| m.nlink() > 1) {
        return in_place(&resolved, content).map_err(cannot);
    }
    let name = resolved.file_name().map(OsString::from).unwrap_or_default();
    let mut temp_name = OsString::from(".");
    temp_name.push(&name);
    temp_name.push(format!(".ctx-agent.{}.tmp", std::process::id()));
    let temp = resolved.with_file_name(temp_name);
    let file = match create_temp(&temp) {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::PermissionDenied => {
            return in_place(&resolved, content).map_err(cannot);
        }
        Err(e) => return Err(cannot(e)),
    };
    let written = fill(file, content, meta).and_then(|()| fs::rename(&temp, &resolved));
    if let Err(e) = written {
        let _ = fs::remove_file(&temp);
        return Err(cannot(e));
    }
    fs::metadata(&resolved).map_err(cannot)
}

/// The resolved path of a new file at `path`, its parent directories
/// created first.
fn new_target(shown: &str, path: &Path) -> Result<PathBuf, String> {
    let parent = path.parent().unwrap_or(Path::new("/"));
    DirBuilder::new()
        .recursive(true)
        .mode(0o755)
        .create(parent)
        .map_err(|e| format!("cannot create directory {}: {e}", parent.display()))?;
    let parent = fs::canonicalize(parent).map_err(|e| format!("cannot write {shown}: {e}"))?;
    Ok(match path.file_name() {
        Some(name) => parent.join(name),
        None => parent,
    })
}

/// Creates the temp file; a leftover from an earlier run is removed and
/// the create tried once more.
fn create_temp(temp: &Path) -> io::Result<File> {
    let create = || {
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o644)
            .custom_flags(OFlag::O_NOFOLLOW.bits())
            .open(temp)
    };
    match create() {
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
            fs::remove_file(temp)?;
            create()
        }
        other => other,
    }
}

/// Writes the temp file and gives it the replaced file's owner and mode.
/// The owner goes first: a change of owner clears set-id bits, which the
/// mode then restores.
fn fill(mut file: File, content: &[u8], replaced: Option<&Metadata>) -> io::Result<()> {
    file.write_all(content)?;
    if let Some(meta) = replaced {
        if geteuid().is_root() {
            std::os::unix::fs::fchown(&file, Some(meta.uid()), Some(meta.gid()))?;
        }
        file.set_permissions(Permissions::from_mode(meta.mode() & 0o7777))?;
    }
    file.sync_all()
}

fn in_place(path: &Path, content: &[u8]) -> io::Result<Metadata> {
    let mut file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o644)
        .open(path)?;
    file.write_all(content)?;
    file.metadata()
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::symlink;

    use super::*;

    #[test]
    fn lines_drop_one_cr_and_a_final_newline_starts_nothing() {
        assert!(lines("").is_empty());
        assert_eq!(lines("\n"), [""]);
        assert_eq!(lines("a\r\nb\n"), ["a", "b"]);
        assert_eq!(lines("a\r\r\nb"), ["a\r", "b"]);
        assert_eq!(lines("a\n\n"), ["a", ""]);
    }

    fn written(dir: &Path, name: &str, content: &str) -> PathBuf {
        let path = dir.join(name);
        fs::write(&path, content).expect("write the file");
        path
    }

    fn existing(path: &Path) -> Target {
        Target::Existing {
            path: path.to_owned(),
            meta: fs::metadata(path).expect("stat"),
        }
    }

    fn temp_of(path: &Path) -> PathBuf {
        let name = path.file_name().expect("name").to_string_lossy();
        path.with_file_name(format!(".{name}.ctx-agent.{}.tmp", std::process::id()))
    }

    #[test]
    fn a_symlink_keeps_pointing_at_its_replaced_target() {
        let dir = tempfile::tempdir().expect("temp dir");
        let real = dir.path().join("real");
        fs::create_dir(&real).expect("mkdir");
        let target = written(&real, "a.txt", "old");
        let link = dir.path().join("link.txt");
        symlink(&target, &link).expect("symlink");
        store("link.txt", &existing(&link), b"new").expect("written");
        assert!(
            fs::symlink_metadata(&link)
                .expect("lstat")
                .file_type()
                .is_symlink()
        );
        assert_eq!(fs::read_to_string(&target).expect("read"), "new");
        assert!(!temp_of(&target).exists());
        assert!(!temp_of(&link).exists());
    }

    #[test]
    fn the_mode_and_its_set_id_bits_are_kept() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = written(dir.path(), "tool", "#!/bin/sh\n");
        fs::set_permissions(&path, Permissions::from_mode(0o4751)).expect("chmod");
        let before = fs::metadata(&path).expect("stat");
        let after = store("tool", &existing(&path), b"#!/bin/sh\nexit 0\n").expect("written");
        assert_eq!(after.mode() & 0o7777, 0o4751);
        assert_ne!(after.ino(), before.ino());
    }

    #[test]
    fn a_leftover_temp_file_is_replaced_and_never_followed() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = written(dir.path(), "a.txt", "old");
        let elsewhere = written(dir.path(), "elsewhere", "keep");
        symlink(&elsewhere, temp_of(&path)).expect("leftover temp as a symlink");
        store("a.txt", &existing(&path), b"new").expect("written");
        assert_eq!(fs::read_to_string(&path).expect("read"), "new");
        assert_eq!(fs::read_to_string(&elsewhere).expect("read"), "keep");
        assert!(fs::symlink_metadata(temp_of(&path)).is_err());
    }

    #[test]
    fn a_file_with_two_links_is_written_in_place() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = written(dir.path(), "a.txt", "old");
        let other = dir.path().join("b.txt");
        fs::hard_link(&path, &other).expect("link");
        let before = fs::metadata(&path).expect("stat");
        let after = store("a.txt", &existing(&path), b"new").expect("written");
        assert_eq!(after.ino(), before.ino());
        assert_eq!(fs::read_to_string(&other).expect("read"), "new");
    }

    #[test]
    fn a_new_file_gets_its_parents() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("x/y/z.txt");
        let meta = store("x/y/z.txt", &Target::New { path: path.clone() }, b"hi").expect("written");
        assert_eq!(meta.mode() & 0o777 & !0o644, 0);
        assert_eq!(fs::read_to_string(&path).expect("read"), "hi");
        let blocked = written(dir.path(), "file", "");
        let under = blocked.join("sub/new.txt");
        let refused =
            store("file/sub/new.txt", &Target::New { path: under }, b"x").expect_err("refused");
        assert_eq!(
            refused,
            format!(
                "cannot create directory {}: Not a directory (os error 20)",
                blocked.join("sub").display()
            )
        );
    }

    #[test]
    fn the_ledger_refuses_unread_and_changed_files() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = written(dir.path(), "a.txt", "one");
        let mut ledger = Ledger::default();
        let meta = fs::metadata(&path).expect("stat");
        assert_eq!(
            ledger.check("a.txt", &meta),
            Err("a.txt has not been read in this session. Read it before editing.".into())
        );
        ledger.record(&meta);
        assert_eq!(ledger.check("a.txt", &meta), Ok(()));
        fs::write(&path, "three").expect("change");
        let changed = fs::metadata(&path).expect("stat");
        assert_eq!(
            ledger.check("a.txt", &changed),
            Err(
                "a.txt changed on disk since it was last read. Read it again before editing."
                    .into()
            )
        );
    }
}
