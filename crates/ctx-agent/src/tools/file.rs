//! What read, write and edit share: opening a file without blocking, the
//! read ledger, and replacing a file's content.

use std::collections::HashMap;
use std::ffi::OsString;
use std::fs::{self, DirBuilder, File, Metadata, OpenOptions, Permissions};
use std::io::{self, Read, Write};
use std::ops::Range;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::time::Duration;

use nix::errno::Errno;
use nix::fcntl::OFlag;
use nix::sys::signal::kill;
use nix::unistd::{Pid, geteuid};

use crate::store::{Fingerprint, MAX_SKILLS};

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

/// Read coverage by device and inode, shared across hard links.
#[derive(Debug, Default)]
pub(crate) struct Ledger {
    files: HashMap<(u64, u64), Entry>,
    skills: HashMap<PathBuf, SkillWindows>,
}

#[derive(Debug)]
struct SkillWindows {
    stamp: (i128, u64),
    key: (u64, u64),
    fingerprint: Fingerprint,
    coverage: Coverage,
    ids: Vec<u64>,
}

#[derive(Debug)]
struct Entry {
    stamp: (i128, u64),
    coverage: Coverage,
}

#[derive(Debug)]
enum Coverage {
    /// The closing stamp identifies the version that needs a stable reread.
    Unstable,
    /// Disjoint ranges of rendered lines, numbered from zero.
    Partial(Vec<Range<u64>>),
    /// A file written here can be replaced even before all lines are read.
    Written(Vec<Range<u64>>),
    Full,
}

impl Coverage {
    fn cover(&mut self, mut lines: Range<u64>, eof: u64) {
        let (Self::Partial(ranges) | Self::Written(ranges)) = self else {
            return;
        };
        let start = ranges.partition_point(|r| r.end < lines.start);
        let end = ranges.partition_point(|r| r.start <= lines.end);
        for range in ranges.drain(start..end) {
            lines.start = lines.start.min(range.start);
            lines.end = lines.end.max(range.end);
        }
        if lines == (0..eof) {
            *self = Self::Full;
        } else {
            ranges.insert(start, lines);
        }
    }
}

fn key(meta: &Metadata) -> (u64, u64) {
    (meta.dev(), meta.ino())
}

fn stamp(meta: &Metadata) -> (i128, u64) {
    let ns = i128::from(meta.mtime()) * 1_000_000_000 + i128::from(meta.mtime_nsec());
    (ns, meta.size())
}

pub(super) fn unchanged(a: &Metadata, b: &Metadata) -> bool {
    key(a) == key(b) && stamp(a) == stamp(b)
}

fn stale(path: &str) -> String {
    format!("{path} changed on disk since it was last read. Read it again before editing.")
}

/// Where a file stands in [`Ledger`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum State {
    Unread,
    Current,
    Stale,
}

impl Ledger {
    pub(super) fn record(&mut self, meta: &Metadata, full: bool) {
        let coverage = if full {
            Coverage::Written(Vec::new())
        } else {
            Coverage::Partial(Vec::new())
        };
        self.set_coverage(meta, coverage);
    }

    fn set_coverage(&mut self, meta: &Metadata, coverage: Coverage) {
        self.files.insert(
            key(meta),
            Entry {
                stamp: stamp(meta),
                coverage,
            },
        );
    }

    pub(super) fn record_read(
        &mut self,
        opening: &Metadata,
        closing: &Metadata,
        lines: Option<Range<u64>>,
        eof: u64,
    ) {
        if !unchanged(opening, closing) {
            self.set_coverage(closing, Coverage::Unstable);
            return;
        }
        if self.state(closing) != State::Current {
            self.record(closing, false);
        }
        if let Some(lines) = lines
            && let Some(entry) = self.files.get_mut(&key(closing))
        {
            entry.coverage.cover(lines, eof);
        }
    }

    /// Each complete read starts a fresh set of windows. Write eligibility
    /// lasts for the entire file version.
    pub(super) fn skill_window(
        &mut self,
        path: &Path,
        meta: &Metadata,
        fingerprint: &Fingerprint,
        lines: Range<u64>,
        eof: u64,
        id: u64,
    ) -> Option<Vec<u64>> {
        if lines == (0..eof) {
            self.skills.remove(path);
            return Some(vec![id]);
        }
        let version = stamp(meta);
        let inode = key(meta);
        if self.skills.get(path).is_some_and(|read| {
            read.stamp != version || read.key != inode || read.fingerprint != *fingerprint
        }) {
            self.skills.remove(path);
        }
        if self.skills.len() == MAX_SKILLS
            && !self.skills.contains_key(path)
            && let Some((oldest, _)) = self.skills.iter().min_by_key(|(_, read)| read.ids.last())
        {
            let oldest = oldest.clone();
            self.skills.remove(&oldest);
        }
        let read = self
            .skills
            .entry(path.to_owned())
            .or_insert_with(|| SkillWindows {
                stamp: version,
                key: inode,
                fingerprint: fingerprint.clone(),
                coverage: Coverage::Partial(Vec::new()),
                ids: Vec::new(),
            });
        if let Coverage::Partial(ranges) = &read.coverage
            && ranges
                .iter()
                .any(|r| r.start <= lines.start && lines.end <= r.end)
        {
            return None;
        }
        read.ids.push(id);
        read.coverage.cover(lines, eof);
        if matches!(read.coverage, Coverage::Full) {
            return self.skills.remove(path).map(|read| read.ids);
        }
        None
    }

    pub(crate) fn retain_windows(&mut self, visible: impl Fn(u64) -> bool) {
        self.skills
            .retain(|_, read| read.ids.iter().all(|&id| visible(id)));
    }

    fn coverage(&self, meta: &Metadata) -> Option<&Coverage> {
        self.files
            .get(&key(meta))
            .filter(|entry| entry.stamp == stamp(meta))
            .map(|entry| &entry.coverage)
    }

    pub(super) fn full(&self, meta: &Metadata) -> bool {
        matches!(
            self.coverage(meta),
            Some(Coverage::Full | Coverage::Written(_))
        )
    }

    pub(super) fn check_write(&self, path: &str, meta: &Metadata) -> Result<(), String> {
        match self.coverage(meta) {
            Some(Coverage::Full | Coverage::Written(_)) => Ok(()),
            Some(Coverage::Partial(_) | Coverage::Unstable) => Err(format!(
                "{path} was only partially read in this session. Read the full file before replacing it with write."
            )),
            None => self.check(path, meta),
        }
    }

    pub(super) fn state(&self, meta: &Metadata) -> State {
        match self.files.get(&key(meta)) {
            None => State::Unread,
            Some(seen) if seen.stamp != stamp(meta) => State::Stale,
            Some(seen) if matches!(seen.coverage, Coverage::Unstable) => State::Stale,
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
            State::Stale => Err(stale(path)),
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
/// A new file is linked into place only if its path is still free. Existing
/// files are replaced by rename, except for hard links and directories
/// that deny temp creation, where the write runs in place.
pub(super) fn store(shown: &str, target: &Target, content: &[u8]) -> Result<Metadata, String> {
    let cannot = |e: io::Error| format!("cannot write {shown}: {e}");
    let (resolved, meta) = match target {
        Target::Existing { path, meta } => (fs::canonicalize(path).map_err(cannot)?, Some(meta)),
        Target::New { path } => {
            test_pause("CTX_AGENT_TEST_BEFORE_CREATE").map_err(cannot)?;
            (new_target(shown, path)?, None)
        }
    };
    if meta.is_some_and(|m| m.nlink() > 1) {
        return in_place(&resolved, content).map_err(cannot);
    }
    // The stale edit path holds the same lock from validation through rename.
    let destination = meta
        .map(|_| open_nonblocking(&resolved))
        .transpose()
        .map_err(cannot)?;
    if let Some(file) = &destination {
        file.try_lock().map_err(|e| cannot(e.into()))?;
    }
    let temp = match create_temp(&resolved) {
        Ok(temp) => temp,
        Err(e) if e.kind() == io::ErrorKind::PermissionDenied => {
            if meta.is_some() {
                return in_place(&resolved, content).map_err(cannot);
            }
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o644)
                .open(&resolved)
                .map_err(cannot)?;
            let written = fill(&mut file, content, None).map_err(cannot)?;
            sync_parent(shown, &resolved)?;
            return Ok(written);
        }
        Err(e) => return Err(cannot(e)),
    };
    let committed = replace(temp, &resolved, content, meta, || {
        if let Some(opening) = meta
            && !unchanged(opening, &fs::symlink_metadata(&resolved)?)
        {
            return Err(io::ErrorKind::InvalidData.into());
        }
        Ok(())
    })
    .map_err(cannot)?;
    drop(destination);
    committed.finish(shown, &resolved)
}

/// A stale edit must leave the target intact if it cannot replace it atomically.
pub(super) fn store_stale(
    shown: &str,
    path: &Path,
    destination: File,
    opening: &Metadata,
    content: &[u8],
    ledger: &mut Ledger,
) -> Result<(), String> {
    if opening.nlink() > 1 {
        return Err(stale(shown));
    }
    let resolved = fs::canonicalize(path).map_err(|_| stale(shown))?;
    let temp = create_temp(&resolved).map_err(|_| stale(shown))?;
    let committed = replace(temp, &resolved, content, Some(opening), || {
        test_pause("CTX_AGENT_TEST_BEFORE_RENAME")?;
        destination.try_lock()?;
        let current = fs::symlink_metadata(&resolved)?;
        if current.nlink() > 1
            || !unchanged(opening, &current)
            || !unchanged(opening, &fs::metadata(path)?)
        {
            return Err(io::ErrorKind::InvalidData.into());
        }
        test_pause("CTX_AGENT_TEST_AFTER_VALIDATE")
    })
    .map_err(|_| stale(shown))?;
    drop(destination);
    // The filesystem can reuse an inode from a previous edit.
    ledger.files.remove(&key(opening));
    ledger.files.remove(&key(&committed.written));
    committed.finish(shown, &resolved).map(|_| ())
}

pub(crate) fn test_pause(variable: &str) -> io::Result<()> {
    if cfg!(debug_assertions)
        && let Some(socket) = std::env::var_os(variable)
    {
        let mut gate = UnixStream::connect(socket)?;
        gate.set_read_timeout(Some(Duration::from_secs(10)))?;
        gate.read_exact(&mut [0])?;
    }
    Ok(())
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

fn remove_temp(path: &Path, file: &File) -> io::Result<()> {
    if key(&fs::symlink_metadata(path)?) == key(&file.metadata()?) {
        fs::remove_file(path)?;
    }
    Ok(())
}

fn cleanup_temps(dir: &Path, prefix: &[u8]) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(pid) = name
            .as_bytes()
            .strip_prefix(prefix)
            .and_then(|s| s.strip_suffix(b".tmp"))
            .filter(|s| matches!(s.first(), Some(b'1'..=b'9')))
            .and_then(|s| str::from_utf8(s).ok())
            .and_then(|s| s.parse::<i32>().ok())
        else {
            continue;
        };
        if !entry.file_type().is_ok_and(|t| t.is_file()) {
            continue;
        }
        let path = entry.path();
        if let Ok(file) = OpenOptions::new()
            .read(true)
            .custom_flags((OFlag::O_NOFOLLOW | OFlag::O_NONBLOCK).bits())
            .open(&path)
            // A live writer may have created its temp but not locked it yet.
            && kill(Pid::from_raw(pid), None) == Err(Errno::ESRCH)
            && file.try_lock().is_ok()
        {
            let _ = remove_temp(&path, &file);
        }
    }
}

fn create_temp(resolved: &Path) -> io::Result<(PathBuf, File)> {
    let mut name = OsString::from(".");
    name.push(resolved.file_name().unwrap_or_default());
    name.push(".ctx-agent.");
    if let Some(dir) = resolved.parent() {
        cleanup_temps(dir, name.as_bytes());
    }
    name.push(format!("{}.tmp", std::process::id()));
    let temp = resolved.with_file_name(name);
    let create = || {
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o644)
            .custom_flags(OFlag::O_NOFOLLOW.bits())
            .open(&temp)
    };
    let file = match create() {
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists && temp.is_symlink() => {
            fs::remove_file(&temp)?;
            create()?
        }
        other => other?,
    };
    Ok((temp, file))
}

fn sync_parent(shown: &str, resolved: &Path) -> Result<(), String> {
    if let Some(parent) = resolved.parent() {
        File::open(parent)
            .and_then(|dir| dir.sync_all())
            .map_err(|e| format!("wrote {shown} but could not sync its directory: {e}"))?;
    }
    Ok(())
}

/// Once the destination is visible, a cleanup or sync failure cannot undo it.
#[derive(Debug)]
struct Committed {
    written: Metadata,
    cleanup: io::Result<()>,
}

impl Committed {
    fn finish(self, shown: &str, resolved: &Path) -> Result<Metadata, String> {
        sync_parent(shown, resolved)?;
        self.cleanup
            .map_err(|e| format!("wrote {shown} but could not remove its temporary file: {e}"))?;
        test_pause("CTX_AGENT_TEST_AFTER_RENAME").map_err(|e| format!("wrote {shown}: {e}"))?;
        Ok(self.written)
    }
}

fn replace(
    (temp, mut file): (PathBuf, File),
    resolved: &Path,
    content: &[u8],
    replaced: Option<&Metadata>,
    validate: impl FnOnce() -> io::Result<()>,
) -> io::Result<Committed> {
    let result = (|| {
        file.try_lock()?;
        let written = fill(&mut file, content, replaced)?;
        validate()?;
        let pending = fs::symlink_metadata(&temp)?;
        if pending.nlink() != 1 || !unchanged(&written, &pending) {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let cleanup = if replaced.is_some() {
            fs::rename(&temp, resolved)?;
            Ok(())
        } else {
            fs::hard_link(&temp, resolved)?;
            remove_temp(&temp, &file)
        };
        Ok(Committed { written, cleanup })
    })();
    if result.is_err() {
        let _ = remove_temp(&temp, &file);
    }
    result
}

/// Writes the temp file and gives it the replaced file's owner and mode.
/// The owner goes first: a change of owner clears set-id bits, which the
/// mode then restores.
fn fill(file: &mut File, content: &[u8], replaced: Option<&Metadata>) -> io::Result<Metadata> {
    file.write_all(content)?;
    if let Some(meta) = replaced {
        if geteuid().is_root() {
            std::os::unix::fs::fchown(&*file, Some(meta.uid()), Some(meta.gid()))?;
        }
        file.set_permissions(Permissions::from_mode(meta.mode() & 0o7777))?;
    }
    file.sync_all()?;
    file.metadata()
}

fn in_place(path: &Path, content: &[u8]) -> io::Result<Metadata> {
    let mut file = OpenOptions::new().write(true).truncate(true).open(path)?;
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
    fn cleanup_skips_live_pids_locked_temps_and_unrelated_names() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = written(dir.path(), "a", "old");
        let mut child = std::process::Command::new("true").spawn().expect("spawn");
        let sibling = format!(".a.ctx-agent.{}.tmp", child.id());
        child.wait().expect("reap");
        let locked = written(dir.path(), &sibling, "busy");
        let live = format!(".a.ctx-agent.{}.tmp", nix::unistd::getppid());
        let pending = written(dir.path(), &live, "pending");
        let other = written(dir.path(), ".b.ctx-agent.12345.tmp", "different target");
        let unrelated = written(dir.path(), ".a.ctx-agent.notes.tmp", "unrelated");
        let file = File::open(&locked).expect("open");
        file.try_lock().expect("lock");
        store("a", &existing(&path), b"first").expect("write");
        assert_eq!(fs::read(&locked).expect("live temp"), b"busy");
        drop(file);
        store("a", &existing(&path), b"second").expect("retry");
        assert!(!locked.try_exists().expect("orphan"));
        assert_eq!(fs::read(pending).expect("live temp"), b"pending");
        assert_eq!(fs::read(other).expect("other temp"), b"different target");
        assert_eq!(fs::read(unrelated).expect("unrelated"), b"unrelated");
    }

    #[test]
    fn replacement_respects_a_locked_destination() {
        let dir = tempfile::tempdir().expect("directory");
        let path = written(dir.path(), "a", "old");
        let lock = File::open(&path).expect("destination");
        lock.try_lock().expect("lock");
        assert!(store("a", &existing(&path), b"new").is_err());
        assert_eq!(fs::read(&path).expect("unchanged"), b"old");
        assert!(!temp_of(&path).exists());
        drop(lock);
        store("a", &existing(&path), b"new").expect("retry");
    }

    #[test]
    fn replacement_reports_an_inaccessible_directory_after_rename() {
        if geteuid().is_root() {
            return;
        }
        let dir = tempfile::tempdir().expect("directory");
        let path = written(dir.path(), "a", "old");
        fs::set_permissions(dir.path(), Permissions::from_mode(0o300))
            .expect("deny directory read");
        let result = store("a", &existing(&path), b"new");
        fs::set_permissions(dir.path(), Permissions::from_mode(0o700)).expect("restore");
        assert_eq!(fs::read(&path).expect("renamed"), b"new");
        assert!(result.is_err());
    }

    #[test]
    fn a_stale_edit_reports_a_committed_change_when_directory_sync_fails() {
        if geteuid().is_root() {
            return;
        }
        let dir = tempfile::tempdir().expect("directory");
        let path = written(dir.path(), "a", "old");
        let mut ledger = Ledger::default();
        ledger.record(&fs::metadata(&path).expect("initial"), true);
        fs::write(&path, "old version").expect("external change");
        let file = File::open(&path).expect("open");
        let opening = file.metadata().expect("stat");
        assert_eq!(ledger.state(&opening), State::Stale);
        fs::set_permissions(dir.path(), Permissions::from_mode(0o300)).expect("deny read");
        let result = store_stale(
            "a",
            &path,
            file,
            &opening,
            b"old edited version",
            &mut ledger,
        );
        fs::set_permissions(dir.path(), Permissions::from_mode(0o700)).expect("restore");
        assert_eq!(fs::read(&path).expect("edited"), b"old edited version");
        let error = result.expect_err("directory sync");
        assert_ne!(error, stale("a"));
        assert!(
            error.contains("wrote a") && error.contains("sync"),
            "{error}"
        );
        assert_eq!(
            ledger.state(&fs::metadata(&path).expect("stat")),
            State::Unread
        );
        assert!(ledger.files.is_empty());
        assert!(!temp_of(&path).exists());
    }

    #[test]
    fn a_new_file_fallback_never_truncates_a_concurrent_creation() {
        if geteuid().is_root() {
            return;
        }
        let dir = tempfile::tempdir().expect("directory");
        let path = written(dir.path(), "a", "winner");
        fs::set_permissions(dir.path(), Permissions::from_mode(0o500)).expect("deny creation");
        let result = store("a", &Target::New { path: path.clone() }, b"loser");
        fs::set_permissions(dir.path(), Permissions::from_mode(0o700)).expect("restore");
        assert!(result.is_err());
        assert_eq!(fs::read(path).expect("winner"), b"winner");
    }

    #[test]
    fn a_failed_temp_lock_removes_the_pending_file() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = written(dir.path(), "a", "old");
        let temp = create_temp(&path).expect("temp");
        let other = File::open(&temp.0).expect("second handle");
        other.try_lock().expect("lock");
        let error = replace(temp, &path, b"new", None, || Ok(())).expect_err("busy");
        assert_eq!(error.kind(), io::ErrorKind::WouldBlock);
        assert!(!temp_of(&path).try_exists().expect("temp"));
        assert_eq!(fs::read(path).expect("unchanged"), b"old");
    }

    #[test]
    fn a_directory_that_denies_temp_creation_allows_an_in_place_write() {
        if geteuid().is_root() {
            return;
        }
        let dir = tempfile::tempdir().expect("temp dir");
        let path = written(dir.path(), "a", "old");
        let before = fs::metadata(&path).expect("stat");
        fs::set_permissions(dir.path(), Permissions::from_mode(0o500)).expect("restrict directory");
        let result = store("a", &existing(&path), b"new");
        fs::set_permissions(dir.path(), Permissions::from_mode(0o700)).expect("restore directory");
        assert_eq!(result.expect("write").ino(), before.ino());
        assert_eq!(fs::read(path).expect("read"), b"new");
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
    fn stale_replacement_refuses_a_changed_target_or_a_hard_link() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = written(dir.path(), "a", "old");
        let opening = fs::metadata(&path).expect("open");
        let mut ledger = Ledger::default();
        fs::write(&path, "changed").expect("external change");
        let replace = |meta: &Metadata, ledger: &mut Ledger| {
            let file = File::open(&path).expect("open");
            assert_eq!(
                store_stale("a", &path, file, meta, b"new", ledger),
                Err(stale("a"))
            );
            assert_eq!(fs::read(&path).expect("unchanged"), b"changed");
            assert!(!temp_of(&path).exists());
        };
        replace(&opening, &mut ledger);
        let link = dir.path().join("link");
        fs::hard_link(&path, &link).expect("link");
        replace(&fs::metadata(&path).expect("stat"), &mut ledger);
        assert_eq!(fs::read(link).expect("link content"), b"changed");
    }

    #[test]
    fn a_blocked_temp_file_never_falls_back_to_an_in_place_stale_edit() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = written(dir.path(), "a", "original");
        let opening = fs::metadata(&path).expect("stat");
        let mut ledger = Ledger::default();
        fs::create_dir(temp_of(&path)).expect("block temp");
        let file = File::open(&path).expect("open");
        assert_eq!(
            store_stale("a", &path, file, &opening, b"new", &mut ledger),
            Err(stale("a"))
        );
        assert_eq!(fs::read(&path).expect("unchanged"), b"original");
        fs::remove_dir(temp_of(&path)).expect("unblock");
        let file = File::open(&path).expect("reopen");
        store_stale("a", &path, file, &opening, b"new", &mut ledger).expect("retry");
        assert_eq!(fs::read(&path).expect("edited"), b"new");
    }

    #[test]
    fn coverage_merges_overlaps_and_gaps_only_within_one_stamp() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = written(dir.path(), "a", "a\nb\nc\nd\ne\nf");
        let mut ledger = Ledger::default();
        let meta = fs::metadata(&path).expect("stat");
        for range in [4..6, 0..2, 0..2, 3..5] {
            ledger.record_read(&meta, &meta, Some(range), 6);
            assert!(!ledger.full(&meta));
        }
        ledger.record_read(&meta, &meta, Some(2..3), 6);
        assert!(ledger.full(&meta));
        fs::write(&path, "first\nb\nc\nd\ne\nf").expect("change");
        let new = fs::metadata(&path).expect("stat");
        ledger.record_read(&new, &new, Some(1..6), 6);
        assert!(!ledger.full(&new));
        ledger.record_read(&new, &new, Some(0..1), 6);
        assert!(ledger.full(&new));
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
        ledger.record(&meta, true);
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
