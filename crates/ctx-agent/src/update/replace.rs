//! Staging a downloaded binary next to the running one, testing it and
//! renaming it over the running one.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use nix::errno::Errno;
use nix::sys::signal::{Signal, kill};
use nix::sys::statvfs::{FsFlags, statvfs};
use nix::unistd::Pid;
use ring::digest::{Context, SHA256};

use super::UpdateError;
use crate::hex::push_hex;
use crate::tools::group::ProcessGroup;

const TEMP_PREFIX: &str = ".ctx-agent.update.";
/// Free space needed beyond the artifact's size.
const SPARE: u64 = 64 << 10;
pub(super) const TEST_RUN: Duration = Duration::from_secs(10);
/// How often the test run is checked for an exit.
const POLL: Duration = Duration::from_millis(10);
/// The part of the test run's output a failure shows.
const SHOWN: usize = 200;
/// The test run's output kept for the comparison; the rest is read and
/// dropped.
const KEPT: usize = 4096;
const CHUNK: usize = 8 << 10;

/// The running binary, from `current_exe`, which on Linux has its symlinks
/// resolved.
pub(super) fn binary_path(exe: io::Result<PathBuf>) -> Result<PathBuf, UpdateError> {
    let path = exe.map_err(UpdateError::Exe)?;
    if path.as_os_str().as_encoded_bytes().ends_with(b" (deleted)") {
        return Err(UpdateError::Replaced);
    }
    Ok(path)
}

/// The directory of `binary`, where the new binary is staged.
pub(super) fn directory(binary: &Path) -> &Path {
    binary.parent().unwrap_or(Path::new("/"))
}

/// Removes every temp file in `dir` that no live process can still be
/// writing. A file named with this process's pid was left by an earlier
/// process with the same pid. Failures are left to the checks that follow.
pub(super) fn remove_stale(dir: &Path) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let own = std::process::id();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(pid) = name
            .to_str()
            .and_then(|name| name.strip_prefix(TEMP_PREFIX))
            .and_then(|pid| pid.parse::<u32>().ok())
        else {
            continue;
        };
        let dead = pid == own
            || i32::try_from(pid)
                .is_ok_and(|pid| kill(Pid::from_raw(pid), None) == Err(Errno::ESRCH));
        if dead {
            let _ = fs::remove_file(entry.path());
        }
    }
}

/// Fails when `dir` is on a read-only filesystem or has less than `size`
/// plus 64 KiB available.
pub(super) fn check_space(dir: &Path, size: u64) -> Result<(), UpdateError> {
    let vfs = statvfs(dir).map_err(|e| UpdateError::Io {
        path: dir.to_owned(),
        source: e.into(),
    })?;
    if vfs.flags().contains(FsFlags::ST_RDONLY) {
        return Err(UpdateError::ReadOnly(dir.to_owned()));
    }
    let free = widen(vfs.blocks_available()).saturating_mul(widen(vfs.fragment_size()));
    let needed = size.saturating_add(SPARE);
    if free < needed {
        return Err(UpdateError::NoSpace {
            dir: dir.to_owned(),
            free,
            needed,
        });
    }
    Ok(())
}

/// The `statvfs` field types differ by target.
fn widen<T: TryInto<u64>>(value: T) -> u64 {
    value.try_into().unwrap_or(u64::MAX)
}

/// A temp file that is removed when dropped, unless it was renamed.
#[derive(Debug)]
pub(super) struct Staged {
    path: PathBuf,
    renamed: bool,
}

impl Staged {
    /// Writes `body` to a new `<dir>/.ctx-agent.update.<pid>` (mode 0700;
    /// an existing file of that name fails) while hashing it, and checks
    /// its size and SHA-256. Reading stops as soon as the body passes
    /// `size`. The file is then made executable, synced and closed, so no
    /// open writer keeps it from running.
    pub(super) fn write(
        dir: &Path,
        body: impl Read,
        url: &str,
        size: u64,
        sha256: &str,
    ) -> Result<Self, UpdateError> {
        let path = dir.join(format!("{TEMP_PREFIX}{}", std::process::id()));
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o700)
            .open(&path)
            .map_err(|source| UpdateError::Io {
                path: path.clone(),
                source,
            })?;
        let staged = Self {
            path,
            renamed: false,
        };
        let got = copy(body, &mut file, &staged.path, url, size)?;
        if got != sha256 {
            return Err(UpdateError::Hash {
                got,
                expected: sha256.to_owned(),
            });
        }
        file.set_permissions(fs::Permissions::from_mode(0o755))
            .and_then(|()| file.sync_all())
            .map_err(|e| staged.io(e))?;
        drop(file);
        Ok(staged)
    }

    pub(super) fn path(&self) -> &Path {
        &self.path
    }

    fn io(&self, source: io::Error) -> UpdateError {
        UpdateError::Io {
            path: self.path.clone(),
            source,
        }
    }

    /// Renames the file over `binary`, then syncs the directory. A failed
    /// sync leaves the rename in place and is returned as the error to
    /// warn about.
    pub(super) fn replace(mut self, binary: &Path) -> Result<Option<io::Error>, UpdateError> {
        fs::rename(&self.path, binary).map_err(|source| UpdateError::Rename {
            path: binary.to_owned(),
            source,
        })?;
        self.renamed = true;
        let dir = directory(binary);
        Ok(File::open(dir).and_then(|d| d.sync_all()).err())
    }
}

impl Drop for Staged {
    fn drop(&mut self) {
        if !self.renamed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Copies `body` to `file` at `path`, at most `size` bytes and exactly
/// that many, and returns the SHA-256 of what was copied in lowercase hex.
fn copy(
    mut body: impl Read,
    file: &mut File,
    path: &Path,
    url: &str,
    size: u64,
) -> Result<String, UpdateError> {
    let mut hash = Context::new(&SHA256);
    let mut written: u64 = 0;
    let mut chunk = vec![0; CHUNK];
    loop {
        let n = match body.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => {
                return Err(UpdateError::Fetch {
                    url: url.to_owned(),
                    reason: e.to_string(),
                });
            }
        };
        written += n as u64;
        if written > size {
            return Err(UpdateError::TooLarge { size });
        }
        hash.update(&chunk[..n]);
        file.write_all(&chunk[..n])
            .map_err(|source| UpdateError::Io {
                path: path.to_owned(),
                source,
            })?;
    }
    if written != size {
        return Err(UpdateError::Size {
            got: written,
            expected: size,
        });
    }
    let mut hex = String::new();
    push_hex(&mut hex, hash.finish().as_ref());
    Ok(hex)
}

/// Why a test run failed.
#[derive(Debug)]
pub enum TestRunError {
    Spawn(io::Error),
    Wait(io::Error),
    /// The exit status and the start of standard output.
    Output {
        status: ExitStatus,
        shown: Vec<u8>,
    },
    TimedOut(Duration),
}

impl std::fmt::Display for TestRunError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Spawn(e) => write!(f, "{e}"),
            Self::Wait(e) => write!(f, "waiting for it failed: {e}"),
            Self::Output { status, shown } => {
                write!(f, "{status}, output {:?}", String::from_utf8_lossy(shown))
            }
            Self::TimedOut(limit) => write!(f, "timed out after {} s", limit.as_secs()),
        }
    }
}

/// Runs `<binary> version` as the leader of a new process group, with
/// stdin from `/dev/null` and stderr dropped. It passes when the leader
/// exits 0 within `limit` and prints exactly `expected`. When the run
/// ends, whatever is left of the group gets SIGKILL and the leader is
/// reaped.
pub(super) fn test_run(binary: &Path, expected: &str, limit: Duration) -> Result<(), TestRunError> {
    let deadline = Instant::now() + limit;
    let mut group = ProcessGroup::spawn(
        Command::new(binary)
            .arg("version")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null()),
    )
    .map_err(TestRunError::Spawn)?;
    let Some(stdout) = group.take_stdout() else {
        let _ = stop(group);
        return Err(TestRunError::Spawn(io::Error::other(
            "the child has no stdout pipe",
        )));
    };
    let (tx, rx) = mpsc::channel();
    let reader = thread::Builder::new()
        .name("test-run".to_owned())
        .spawn(move || {
            let _ = tx.send(read_kept(stdout));
        });
    if let Err(e) = reader {
        let _ = stop(group);
        return Err(TestRunError::Spawn(e));
    }
    loop {
        match group.leader_exit() {
            Ok(Some(_)) => break,
            Ok(None) if Instant::now() < deadline => thread::sleep(POLL),
            Ok(None) => {
                let _ = stop(group);
                return Err(TestRunError::TimedOut(limit));
            }
            Err(e) => {
                let _ = stop(group);
                return Err(TestRunError::Wait(e));
            }
        }
    }
    let status = stop(group).map_err(TestRunError::Wait)?;
    // With the group gone the pipe has no writer left, unless the child
    // handed it to a process outside the group.
    let left = deadline.saturating_duration_since(Instant::now());
    let Ok((kept, whole)) = rx.recv_timeout(left.max(POLL)) else {
        return Err(TestRunError::TimedOut(limit));
    };
    if status.success() && whole && kept == expected.as_bytes() {
        return Ok(());
    }
    let mut shown = kept;
    shown.truncate(SHOWN);
    Err(TestRunError::Output { status, shown })
}

/// SIGKILL to every process of the group, then reaps the leader.
fn stop(group: ProcessGroup) -> io::Result<ExitStatus> {
    let _ = group.signal(Signal::SIGKILL);
    group.release()
}

/// The first 4 KiB of `out`, and whether that is all of it. Reading goes
/// on to the end so the child never blocks on a full pipe.
fn read_kept(mut out: impl Read) -> (Vec<u8>, bool) {
    let mut kept = Vec::new();
    let mut total = 0usize;
    let mut chunk = vec![0; CHUNK];
    loop {
        match out.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                total = total.saturating_add(n);
                let room = KEPT.saturating_sub(kept.len()).min(n);
                kept.extend_from_slice(&chunk[..room]);
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(_) => break,
        }
    }
    let whole = total == kept.len();
    (kept, whole)
}

#[cfg(test)]
mod tests {
    use std::process::Command;
    use std::sync::{PoisonError, RwLockWriteGuard};

    use super::*;

    fn forks() -> RwLockWriteGuard<'static, ()> {
        crate::FORKS.write().unwrap_or_else(PoisonError::into_inner)
    }

    /// Writes an executable script from a child process, so no forked
    /// child of this test process can hold it open for writing when it
    /// runs.
    fn script(dir: &Path, name: &str, body: &str) -> PathBuf {
        let path = dir.join(name);
        let forks = forks();
        let mut child = Command::new("/bin/sh")
            .args(["-c", "cat > \"$1\" && chmod 755 \"$1\"", "sh"])
            .arg(&path)
            .stdin(Stdio::piped())
            .spawn()
            .expect("sh starts");
        drop(forks);
        child
            .stdin
            .take()
            .expect("stdin is piped")
            .write_all(body.as_bytes())
            .expect("write script");
        assert!(child.wait().expect("sh exits").success());
        path
    }

    const LINE: &str = "ctx-agent 0.2.0 mipsel-unknown-linux-musl\n";

    fn run(body: &str) -> Result<(), TestRunError> {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = script(dir.path(), "bin", body);
        let _forks = forks();
        test_run(&path, LINE, TEST_RUN)
    }

    #[test]
    fn the_exact_line_and_exit_0_pass() {
        run("#!/bin/sh\n[ \"$1\" = version ] || exit 9\nprintf 'ctx-agent 0.2.0 mipsel-unknown-linux-musl\\n'\n")
            .expect("passes");
    }

    #[test]
    fn stdin_is_empty_and_stderr_is_not_compared() {
        run("#!/bin/sh\nread x && exit 3\necho noise >&2\necho 'ctx-agent 0.2.0 mipsel-unknown-linux-musl'\n")
            .expect("passes");
    }

    #[test]
    fn a_wrong_line_or_status_fails_with_both() {
        let cases = [
            (
                "echo 'ctx-agent 0.1.0 mipsel-unknown-linux-musl'",
                "exit status: 0, output \"ctx-agent 0.1.0 mipsel-unknown-linux-musl\\n\"",
            ),
            (
                "printf 'ctx-agent 0.2.0 mipsel-unknown-linux-musl'",
                "exit status: 0, output \"ctx-agent 0.2.0 mipsel-unknown-linux-musl\"",
            ),
            (
                "echo 'ctx-agent 0.2.0 mipsel-unknown-linux-musl'; echo more",
                "exit status: 0, output \"ctx-agent 0.2.0 mipsel-unknown-linux-musl\\nmore\\n\"",
            ),
            (
                "echo 'ctx-agent 0.2.0 mipsel-unknown-linux-musl'; exit 4",
                "exit status: 4, output \"ctx-agent 0.2.0 mipsel-unknown-linux-musl\\n\"",
            ),
        ];
        for (body, reason) in cases {
            let err = run(&format!("#!/bin/sh\n{body}\n")).expect_err(body);
            assert_eq!(err.to_string(), reason);
        }
    }

    #[test]
    fn a_failure_shows_the_first_200_bytes() {
        let err = run("#!/bin/sh\nhead -c 5000 /dev/zero | tr '\\0' x\n").expect_err("long output");
        let TestRunError::Output { shown, .. } = &err else {
            unreachable!("expected an output failure, got {err:?}");
        };
        assert_eq!(shown, &vec![b'x'; 200]);
    }

    #[test]
    fn a_file_the_kernel_cannot_run_fails_to_spawn() {
        let err = run("\x7fELF not really\n").expect_err("not executable");
        let TestRunError::Spawn(e) = &err else {
            unreachable!("expected a spawn failure, got {err:?}");
        };
        assert_eq!(e.raw_os_error(), Some(Errno::ENOEXEC as i32), "{e}");
    }

    #[test]
    fn a_hanging_child_is_killed_at_the_limit() {
        let dir = tempfile::tempdir().expect("temp dir");
        let pid_file = dir.path().join("pid");
        let body = format!(
            "#!/bin/sh\necho $$ > {}\nexec sleep 30\n",
            pid_file.display()
        );
        let path = script(dir.path(), "bin", &body);
        let start = Instant::now();
        let forks = forks();
        let err = test_run(&path, LINE, Duration::from_secs(1)).expect_err("hangs");
        drop(forks);
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "{:?}",
            start.elapsed()
        );
        assert_eq!(err.to_string(), "timed out after 1 s");
        let pid: i32 = fs::read_to_string(&pid_file)
            .expect("pid written")
            .trim()
            .parse()
            .expect("pid");
        assert_eq!(kill(Pid::from_raw(pid), None), Err(Errno::ESRCH));
        assert_eq!(
            TestRunError::TimedOut(TEST_RUN).to_string(),
            "timed out after 10 s"
        );
    }

    #[test]
    fn a_process_left_holding_stdout_ends_with_the_run() {
        let dir = tempfile::tempdir().expect("temp dir");
        let pid_file = dir.path().join("pid");
        let body = format!(
            "#!/bin/sh\nsleep 30 &\necho $! > {}\necho 'ctx-agent 0.2.0 mipsel-unknown-linux-musl'\n",
            pid_file.display()
        );
        let path = script(dir.path(), "bin", &body);
        let start = Instant::now();
        let forks = forks();
        test_run(&path, LINE, TEST_RUN).expect("passes");
        drop(forks);
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "{:?}",
            start.elapsed()
        );
        let pid: i32 = fs::read_to_string(&pid_file)
            .expect("pid written")
            .trim()
            .parse()
            .expect("pid");
        let until = Instant::now() + Duration::from_secs(5);
        while kill(Pid::from_raw(pid), None) != Err(Errno::ESRCH) {
            assert!(Instant::now() < until, "sleep {pid} is still running");
            thread::sleep(POLL);
        }
    }

    #[test]
    fn stale_temp_files_of_dead_processes_are_removed() {
        let dir = tempfile::tempdir().expect("temp dir");
        let forks = forks();
        let mut exited = Command::new("/bin/true").spawn().expect("true starts");
        drop(forks);
        let dead = exited.id();
        exited.wait().expect("true exits");
        let names = [
            format!("{TEMP_PREFIX}{dead}"),
            format!("{TEMP_PREFIX}{}", std::process::id()),
            format!("{TEMP_PREFIX}1"),
            format!("{TEMP_PREFIX}x"),
            "ctx-agent".to_owned(),
        ];
        for name in &names {
            fs::write(dir.path().join(name), "").expect("write");
        }
        remove_stale(dir.path());
        let left: Vec<bool> = names.iter().map(|n| dir.path().join(n).exists()).collect();
        assert_eq!(left, [false, false, true, true, true]);
    }

    #[test]
    fn a_staged_file_is_removed_unless_renamed() {
        let dir = tempfile::tempdir().expect("temp dir");
        let body = b"#!/bin/sh\n";
        let mut sha = String::new();
        push_hex(&mut sha, ring::digest::digest(&SHA256, body).as_ref());
        let write = |size, sha256: &str| Staged::write(dir.path(), &body[..], "u", size, sha256);
        let names = || -> Vec<_> {
            fs::read_dir(dir.path())
                .expect("read dir")
                .map(|e| e.expect("entry").file_name())
                .collect()
        };

        let err = write(3, &sha).expect_err("too large");
        assert_eq!(err.to_string(), "artifact is larger than 3 bytes");
        let err = write(11, &sha).expect_err("short");
        assert_eq!(err.to_string(), "artifact is 10 bytes, expected 11");
        let wrong = "0".repeat(64);
        let err = write(10, &wrong).expect_err("hash");
        assert_eq!(
            err.to_string(),
            format!("artifact sha256 is {sha}, expected {wrong}")
        );
        assert!(names().is_empty());

        let staged = write(10, &sha).expect("write");
        assert_eq!(
            fs::metadata(staged.path())
                .expect("staged")
                .permissions()
                .mode()
                & 0o777,
            0o755
        );
        assert!(write(10, &sha).is_err(), "the name is taken");
        let path = staged.path().to_owned();
        drop(staged);
        assert!(!path.exists());

        let binary = dir.path().join("ctx-agent");
        fs::write(&binary, "old").expect("write");
        let staged = write(10, &sha).expect("write");
        assert_eq!(
            staged
                .replace(&binary)
                .expect("replace")
                .map(|e| e.to_string()),
            None
        );
        assert_eq!(fs::read(&binary).expect("read"), body);
        assert_eq!(
            fs::metadata(&binary).expect("meta").permissions().mode() & 0o777,
            0o755
        );
        assert_eq!(names(), ["ctx-agent"]);
    }

    #[test]
    fn the_space_check_needs_the_size_plus_64_kib() {
        let dir = tempfile::tempdir().expect("temp dir");
        check_space(dir.path(), 1).expect("room for one byte");
        let size = u64::MAX / 2;
        let err = check_space(dir.path(), size).expect_err("no room");
        let UpdateError::NoSpace {
            dir: named, needed, ..
        } = &err
        else {
            unreachable!("expected a free-space failure, got {err:?}");
        };
        assert_eq!(named, dir.path());
        assert_eq!(*needed, size + 65536);
    }

    #[test]
    fn a_deleted_binary_is_refused() {
        let err = binary_path(Ok("/usr/bin/ctx-agent (deleted)".into())).expect_err("deleted");
        assert_eq!(
            err.to_string(),
            "the running binary was replaced; run update again"
        );
        assert_eq!(
            binary_path(Ok("/usr/bin/ctx-agent".into())).expect("path"),
            Path::new("/usr/bin/ctx-agent")
        );
    }
}
