//! Tailing of native-node transcript sources. A node whose `Open` op
//! names a transcript path gets its file tailed host-side under the
//! session's engine-state dir while the node is open: the turn driver
//! polls for complete new lines and feeds them through the parser's
//! transcript feed, and at node close the unread remainder backfills
//! ahead of the close. A file that never appears, cannot be read, or
//! stops parsing produces nothing - the node stays at its lifecycle
//! floor and the turn never fails over it.
//!
//! The engine-state dir is bind-mounted writable into the sandbox and
//! transcript paths are engine-reported, so every read treats both as
//! hostile: paths resolve strictly beneath the dir with symlinks
//! refused at every component, only regular files are read, opens
//! never block, and one poll reads a bounded slice. A path that fails
//! confinement kills its tail permanently instead of the turn.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::os::fd::AsFd;
use std::path::{Component, Path, PathBuf};

use nix::errno::Errno;
use nix::fcntl::{OFlag, OpenHow, ResolveFlag, openat2};

/// Byte budget for one read of one tail: a fast-growing file yields
/// its backlog across polls instead of monopolizing one.
const READ_CAP: u64 = 1 << 20;

/// Ceiling on one line's length. A full capped read with no newline is
/// one oversized line, so the read extends toward its newline; a line
/// still unterminated at this size is hostile and kills its tail.
const MAX_LINE: u64 = 16 << 20;

/// Ceiling on a close-time drain's total bytes. A remainder past this
/// at node close is hostile and kills its tail instead of pulling the
/// whole file into memory; the node keeps its lifecycle floor with the
/// transcript absent.
const DRAIN_CAP: u64 = 128 << 20;

/// The per-turn set of native-node transcript tails, keyed by the
/// engine-side node key.
pub(super) struct TranscriptTails {
    /// The session's engine-state dir transcript paths resolve under;
    /// `None` disables tailing for the turn.
    root: Option<PathBuf>,
    tails: HashMap<String, Tail>,
}

/// One node's tail: the path relative to the engine-state dir and how
/// far into the file complete lines have been consumed.
struct Tail {
    rel: PathBuf,
    offset: u64,
    /// Set when the path failed confinement or a read bound tripped. A
    /// dead tail stays registered so its close still resolves, but
    /// never reads again.
    dead: bool,
}

/// Why a read yielded nothing: a transient miss retries on the next
/// poll, a refusal is permanent.
enum ReadFail {
    Transient,
    Refused(&'static str),
}

impl TranscriptTails {
    pub(super) fn new(root: Option<PathBuf>) -> Self {
        Self {
            root,
            tails: HashMap::new(),
        }
    }

    /// Whether any live tail remains, gating the turn driver's poll.
    pub(super) fn active(&self) -> bool {
        self.tails.values().any(|tail| !tail.dead)
    }

    /// Registers a node's transcript source. The path is
    /// engine-reported, so anything but plain relative components is
    /// refused here, and the open itself re-verifies that resolution
    /// stays beneath the engine-state dir.
    pub(super) fn open(&mut self, key: &str, rel: &str) {
        if self.root.is_none() {
            return;
        }
        let rel = Path::new(rel);
        if !rel.components().all(|c| matches!(c, Component::Normal(_))) {
            tracing::warn!(key, path = %rel.display(), "transcript path refused");
            return;
        }
        self.tails.insert(
            key.to_owned(),
            Tail {
                rel: rel.to_path_buf(),
                offset: 0,
                dead: false,
            },
        );
    }

    /// Polls every tail once, returning each node's new complete lines
    /// in key order. A torn trailing line - the file mid-write - is
    /// left unconsumed and re-read whole once its newline lands; absent
    /// and unreadable files yield nothing.
    pub(super) async fn read_new(&mut self) -> Vec<(String, Vec<String>)> {
        let Some(root) = self.root.as_deref() else {
            return Vec::new();
        };
        let mut batches = Vec::new();
        for (key, tail) in &mut self.tails {
            let lines = tail.read_complete(root).await;
            if !lines.is_empty() {
                batches.push((key.clone(), lines));
            }
        }
        batches.sort_by(|(a, _), (b, _)| a.cmp(b));
        batches
    }

    /// Ends a node's tail at its close, returning every line not yet
    /// read - a trailing line missing its newline included, since the
    /// writer is done. `None` when no tail is registered under the key.
    pub(super) async fn finish(&mut self, key: &str) -> Option<Vec<String>> {
        let mut tail = self.tails.remove(key)?;
        let root = self.root.as_deref()?;
        Some(tail.read_rest(root).await)
    }
}

impl Tail {
    /// New complete lines past the consumed offset; bytes past the last
    /// newline - a torn line, or a capped read's cut - stay for the
    /// next read.
    async fn read_complete(&mut self, root: &Path) -> Vec<String> {
        self.read_complete_bounded(root, READ_CAP, MAX_LINE).await
    }

    /// [`read_complete`](Self::read_complete) with the bounds explicit.
    /// A full `read_cap` read holding no newline is one oversized line,
    /// so the read extends toward its newline; a line still
    /// unterminated at `max_line` bytes kills the tail.
    async fn read_complete_bounded(
        &mut self,
        root: &Path,
        read_cap: u64,
        max_line: u64,
    ) -> Vec<String> {
        let Some(mut buf) = self.read_at(root, self.offset, read_cap).await else {
            return Vec::new();
        };
        loop {
            if let Some(last_newline) = buf.iter().rposition(|b| *b == b'\n') {
                self.consume(last_newline + 1);
                return split_lines(&buf[..last_newline]);
            }
            let len = u64::try_from(buf.len()).unwrap_or(u64::MAX);
            if len < read_cap {
                // A torn trailing line mid-write: wait for its newline.
                return Vec::new();
            }
            if len >= max_line {
                self.kill("line exceeds the line cap");
                return Vec::new();
            }
            let next = self.read_at(root, self.offset.saturating_add(len), read_cap);
            match next.await {
                Some(more) => buf.extend_from_slice(&more),
                // The oversized line's newline has not landed yet:
                // leave it unconsumed and reassemble on the next poll.
                None => return Vec::new(),
            }
        }
    }

    /// Everything past the consumed offset as lines, a final
    /// newline-less line included; capped reads repeat until the file
    /// is drained.
    async fn read_rest(&mut self, root: &Path) -> Vec<String> {
        self.read_rest_bounded(root, READ_CAP, DRAIN_CAP).await
    }

    /// [`read_rest`](Self::read_rest) with the bounds explicit. A drain
    /// reaching `drain_cap` total bytes kills the tail and yields
    /// nothing: the node keeps its lifecycle floor with the transcript
    /// absent rather than the whole remainder held in memory.
    async fn read_rest_bounded(
        &mut self,
        root: &Path,
        read_cap: u64,
        drain_cap: u64,
    ) -> Vec<String> {
        let mut rest = Vec::new();
        while let Some(buf) = self.read_at(root, self.offset, read_cap).await {
            self.consume(buf.len());
            rest.extend_from_slice(&buf);
            if u64::try_from(rest.len()).unwrap_or(u64::MAX) >= drain_cap {
                self.kill("close drain exceeds the drain cap");
                return Vec::new();
            }
            if u64::try_from(buf.len()).unwrap_or(u64::MAX) < read_cap {
                break;
            }
        }
        split_lines(&rest)
    }

    fn consume(&mut self, bytes: usize) {
        // On the unreachable u64 overflow arm, pin the offset at MAX so
        // the tail halts instead of re-reading the same bytes forever.
        let bytes = u64::try_from(bytes).unwrap_or(u64::MAX);
        self.offset = self.offset.saturating_add(bytes);
    }

    /// Kills the tail permanently: the node stays at its lifecycle
    /// floor and the turn goes on.
    fn kill(&mut self, reason: &'static str) {
        tracing::warn!(path = %self.rel.display(), reason, "transcript tail killed");
        self.dead = true;
    }

    /// Up to `cap` of the file's bytes past `offset`; `None` when the
    /// tail is dead, the file is absent or unreadable, or nothing new
    /// landed. A path that fails confinement kills the tail.
    async fn read_at(&mut self, root: &Path, offset: u64, cap: u64) -> Option<Vec<u8>> {
        if self.dead {
            return None;
        }
        let root = root.to_path_buf();
        let rel = self.rel.clone();
        let read = tokio::task::spawn_blocking(move || read_beneath(&root, &rel, offset, cap))
            .await
            .unwrap_or(Err(ReadFail::Refused("read task died")));
        match read {
            Ok(buf) => (!buf.is_empty()).then_some(buf),
            Err(ReadFail::Transient) => None,
            Err(ReadFail::Refused(reason)) => {
                self.kill(reason);
                None
            }
        }
    }
}

/// Opens `rel` strictly beneath `root` and reads up to `cap` bytes
/// from `offset`. `openat2` with `RESOLVE_BENEATH` and
/// `RESOLVE_NO_SYMLINKS` refuses symlinks at every component, so a
/// link planted in the sandbox-writable tree cannot pull host files
/// into the read; `O_NONBLOCK` keeps a fifo from wedging the open, and
/// the fstat on the opened descriptor pins the target to a regular
/// file, whose reads never block.
fn read_beneath(root: &Path, rel: &Path, offset: u64, cap: u64) -> Result<Vec<u8>, ReadFail> {
    let dir = File::open(root).map_err(|_| ReadFail::Transient)?;
    let how = OpenHow::new()
        .flags(OFlag::O_RDONLY | OFlag::O_NOFOLLOW | OFlag::O_NONBLOCK | OFlag::O_CLOEXEC)
        .resolve(ResolveFlag::RESOLVE_BENEATH | ResolveFlag::RESOLVE_NO_SYMLINKS);
    let fd = match openat2(dir.as_fd(), rel, how) {
        Ok(fd) => fd,
        // ENOENT: not written yet. EAGAIN: openat2 detected a rename
        // race during RESOLVE_BENEATH resolution and asks for a retry.
        Err(Errno::ENOENT | Errno::EAGAIN) => return Err(ReadFail::Transient),
        Err(Errno::ELOOP) => return Err(ReadFail::Refused("symlink in path")),
        // Under RESOLVE_BENEATH, EXDEV is any resolution that would
        // leave the root: an absolute or `..` path, or a mount crossed.
        Err(Errno::EXDEV) => return Err(ReadFail::Refused("path escapes engine-state root")),
        Err(_) => return Err(ReadFail::Refused("unopenable path")),
    };
    let mut file = File::from(fd);
    let regular = file
        .metadata()
        .map(|meta| meta.file_type().is_file())
        .map_err(|_| ReadFail::Transient)?;
    if !regular {
        return Err(ReadFail::Refused("not a regular file"));
    }
    file.seek(SeekFrom::Start(offset))
        .map_err(|_| ReadFail::Transient)?;
    let mut buf = Vec::new();
    file.take(cap)
        .read_to_end(&mut buf)
        .map_err(|_| ReadFail::Transient)?;
    Ok(buf)
}

/// Newline-split, empty lines dropped; a trailing newline in the slice
/// yields no empty tail entry.
fn split_lines(buf: &[u8]) -> Vec<String> {
    buf.split(|b| *b == b'\n')
        .filter(|line| !line.is_empty())
        .map(|line| String::from_utf8_lossy(line).into_owned())
        .collect()
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "tests fail loudly")]

    use super::*;

    async fn seeded(dir: &Path, name: &str, content: &str) -> TranscriptTails {
        let mut tails = TranscriptTails::new(Some(dir.to_path_buf()));
        tails.open("n1", name);
        tokio::fs::write(dir.join(name), content).await.unwrap();
        tails
    }

    async fn append(dir: &Path, name: &str, content: &str) {
        use tokio::io::AsyncWriteExt;
        let mut file = tokio::fs::OpenOptions::new()
            .append(true)
            .open(dir.join(name))
            .await
            .unwrap();
        file.write_all(content.as_bytes()).await.unwrap();
        // The write is only queued on the blocking pool until the flush.
        file.flush().await.unwrap();
    }

    fn batch(batches: Vec<(String, Vec<String>)>) -> Vec<String> {
        batches.into_iter().flat_map(|(_, lines)| lines).collect()
    }

    #[tokio::test]
    async fn a_growing_file_yields_each_new_line_exactly_once() {
        let dir = tempfile::tempdir().unwrap();
        let mut tails = seeded(dir.path(), "t.jsonl", "one\ntwo\n").await;

        assert_eq!(batch(tails.read_new().await), ["one", "two"]);
        assert!(tails.read_new().await.is_empty(), "nothing new to read");

        append(dir.path(), "t.jsonl", "three\n").await;
        assert_eq!(batch(tails.read_new().await), ["three"]);
    }

    #[tokio::test]
    async fn a_torn_trailing_line_waits_and_is_reread_whole() {
        let dir = tempfile::tempdir().unwrap();
        let mut tails = seeded(dir.path(), "t.jsonl", "one\n{\"par").await;

        assert_eq!(batch(tails.read_new().await), ["one"]);
        assert!(
            tails.read_new().await.is_empty(),
            "the torn tail is not consumed"
        );

        append(dir.path(), "t.jsonl", "tial\":1}\n").await;
        assert_eq!(batch(tails.read_new().await), ["{\"partial\":1}"]);
    }

    #[tokio::test]
    async fn an_absent_file_yields_nothing_and_finishes_empty() {
        let dir = tempfile::tempdir().unwrap();
        let mut tails = TranscriptTails::new(Some(dir.path().to_path_buf()));
        tails.open("n1", "never/appears.jsonl");

        assert!(tails.read_new().await.is_empty());
        assert_eq!(tails.finish("n1").await, Some(Vec::new()));
        assert!(!tails.active(), "the finished tail is gone");
    }

    #[tokio::test]
    async fn finish_returns_the_unread_remainder_torn_tail_included() {
        let dir = tempfile::tempdir().unwrap();
        let mut tails = seeded(dir.path(), "t.jsonl", "one\ntwo\n").await;
        assert_eq!(batch(tails.read_new().await), ["one", "two"]);

        append(dir.path(), "t.jsonl", "three\nfour").await;
        assert_eq!(
            tails.finish("n1").await,
            Some(vec!["three".to_owned(), "four".to_owned()])
        );
        assert_eq!(tails.finish("n1").await, None, "one finish per tail");
    }

    #[tokio::test]
    async fn an_escaping_path_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let mut tails = TranscriptTails::new(Some(dir.path().to_path_buf()));
        tails.open("n1", "../outside.jsonl");
        tails.open("n2", "/etc/passwd");

        assert!(!tails.active(), "no escaping tail registered");
    }

    #[tokio::test]
    async fn no_root_disables_tailing() {
        let mut tails = TranscriptTails::new(None);
        tails.open("n1", "t.jsonl");
        assert!(!tails.active());
        assert_eq!(tails.finish("n1").await, None);
    }

    #[tokio::test]
    async fn a_symlink_at_the_tailed_path_is_never_followed() {
        let dir = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let secret = outside.path().join("secret");
        tokio::fs::write(&secret, "secret\n").await.unwrap();
        let mut tails = TranscriptTails::new(Some(dir.path().to_path_buf()));
        tails.open("n1", "t.jsonl");
        std::os::unix::fs::symlink(&secret, dir.path().join("t.jsonl")).unwrap();

        assert!(tails.read_new().await.is_empty(), "the link is refused");
        assert!(!tails.active(), "the refused tail is dead");

        // The kill is permanent: a regular file swapped in later stays
        // unread, and the close still resolves to nothing.
        tokio::fs::remove_file(dir.path().join("t.jsonl"))
            .await
            .unwrap();
        tokio::fs::write(dir.path().join("t.jsonl"), "late\n")
            .await
            .unwrap();
        assert!(tails.read_new().await.is_empty());
        assert_eq!(tails.finish("n1").await, Some(Vec::new()));
    }

    #[tokio::test]
    async fn a_symlinked_directory_component_is_never_followed() {
        let dir = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        tokio::fs::write(outside.path().join("t.jsonl"), "secret\n")
            .await
            .unwrap();
        let mut tails = TranscriptTails::new(Some(dir.path().to_path_buf()));
        tails.open("n1", "sub/t.jsonl");
        std::os::unix::fs::symlink(outside.path(), dir.path().join("sub")).unwrap();

        assert!(tails.read_new().await.is_empty(), "the link is refused");
        assert_eq!(tails.finish("n1").await, Some(Vec::new()));
    }

    #[tokio::test]
    async fn a_fifo_at_the_tailed_path_yields_nothing_without_blocking() {
        let dir = tempfile::tempdir().unwrap();
        let mut tails = TranscriptTails::new(Some(dir.path().to_path_buf()));
        tails.open("n1", "t.jsonl");
        nix::unistd::mkfifo(&dir.path().join("t.jsonl"), nix::sys::stat::Mode::S_IRWXU).unwrap();

        let read = tokio::time::timeout(std::time::Duration::from_secs(5), tails.read_new())
            .await
            .expect("a fifo must not wedge the poll");
        assert!(read.is_empty());
        assert!(!tails.active(), "the fifo tail is dead");
    }

    #[tokio::test]
    async fn a_capped_read_carries_the_remainder_to_the_next_poll() {
        let dir = tempfile::tempdir().unwrap();
        // 1100 lines of 1024 bytes each: the first poll's 1 MiB budget
        // lands exactly on a newline after 1024 lines.
        let line = "a".repeat(1023) + "\n";
        let mut tails = seeded(dir.path(), "t.jsonl", &line.repeat(1100)).await;

        assert_eq!(tails.read_new().await[0].1.len(), 1024);
        assert_eq!(tails.read_new().await[0].1.len(), 76);
        assert!(tails.read_new().await.is_empty());
    }

    #[tokio::test]
    async fn finish_drains_past_the_read_cap() {
        let dir = tempfile::tempdir().unwrap();
        let line = "a".repeat(1023) + "\n";
        let mut tails = seeded(dir.path(), "t.jsonl", &line.repeat(1100)).await;

        assert_eq!(tails.finish("n1").await.unwrap().len(), 1100);
    }

    fn fresh_tail(rel: &str) -> Tail {
        Tail {
            rel: PathBuf::from(rel),
            offset: 0,
            dead: false,
        }
    }

    #[tokio::test]
    async fn a_close_drain_past_the_drain_cap_kills_the_tail() {
        let dir = tempfile::tempdir().unwrap();
        let line = "a".repeat(99) + "\n";
        tokio::fs::write(dir.path().join("t.jsonl"), line.repeat(100))
            .await
            .unwrap();
        let mut tail = fresh_tail("t.jsonl");

        let drained = tail.read_rest_bounded(dir.path(), 1024, 4096).await;
        assert!(drained.is_empty(), "the over-cap drain yields nothing");
        assert!(tail.dead, "the over-cap drain kills the tail");
        assert!(
            tail.read_rest_bounded(dir.path(), 1024, 4096)
                .await
                .is_empty(),
            "a dead tail never reads again"
        );
    }

    #[tokio::test]
    async fn a_line_past_the_read_cap_assembles_across_capped_reads() {
        let dir = tempfile::tempdir().unwrap();
        let long = "x".repeat(200);
        tokio::fs::write(dir.path().join("t.jsonl"), format!("{long}\nnext\n"))
            .await
            .unwrap();
        let mut tail = fresh_tail("t.jsonl");

        let lines = tail.read_complete_bounded(dir.path(), 64, 1024).await;
        assert_eq!(lines, vec![long, "next".to_owned()]);
        assert!(
            tail.read_complete_bounded(dir.path(), 64, 1024)
                .await
                .is_empty(),
            "the assembled line is consumed exactly once"
        );
        assert!(!tail.dead);
    }

    #[tokio::test]
    async fn an_unterminated_oversized_line_waits_for_its_newline() {
        let dir = tempfile::tempdir().unwrap();
        let long = "x".repeat(100);
        tokio::fs::write(dir.path().join("t.jsonl"), &long)
            .await
            .unwrap();
        let mut tail = fresh_tail("t.jsonl");

        assert!(
            tail.read_complete_bounded(dir.path(), 64, 1024)
                .await
                .is_empty()
        );
        assert!(!tail.dead, "an in-flight oversized line is not hostile");

        append(dir.path(), "t.jsonl", "yy\n").await;
        assert_eq!(
            tail.read_complete_bounded(dir.path(), 64, 1024).await,
            vec![format!("{long}yy")]
        );
    }

    #[tokio::test]
    async fn a_line_past_the_line_cap_kills_the_tail() {
        let dir = tempfile::tempdir().unwrap();
        tokio::fs::write(dir.path().join("t.jsonl"), "x".repeat(300) + "\nafter\n")
            .await
            .unwrap();
        let mut tail = fresh_tail("t.jsonl");

        assert!(
            tail.read_complete_bounded(dir.path(), 64, 256)
                .await
                .is_empty()
        );
        assert!(tail.dead, "the over-cap line kills the tail");
        assert!(
            tail.read_rest_bounded(dir.path(), 64, 256).await.is_empty(),
            "the close backfills nothing after the kill"
        );
    }
}
