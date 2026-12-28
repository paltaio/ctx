//! Tailing of transcript files. A node whose `Open` op names a
//! transcript path gets its file tailed host-side under the session's
//! engine-state dir while the node is open: the turn driver polls for
//! complete new lines and feeds them through the parser's transcript
//! feed, and at node close the unread remainder backfills ahead of the
//! close, up to what one turn may read that way. A file that never
//! appears, cannot be read, or stops parsing
//! produces nothing - the node stays at its lifecycle floor and the turn
//! never fails over it. The transcript of the turn itself is tailed the
//! same way for as long as the turn runs.
//!
//! The engine-state dir is bind-mounted writable into the sandbox and
//! transcript paths are engine-reported, so every read treats both as
//! hostile: paths resolve strictly beneath the dir with symlinks
//! refused at every component, only regular files are read, opens
//! never block, and one poll reads a bounded slice. A path that fails
//! confinement kills its tail permanently instead of the turn; any other
//! error leaves the tail to its next read. A file that shrank below the
//! read position, or is another file than before, is read from its start.

use std::collections::HashMap;
use std::io::{self, Read, Seek, SeekFrom};
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use tokio::time::sleep;

use ctx_engine::OWN_TRANSCRIPT_KEY;
use ctx_sandbox::hostread::{OpenError, open_beneath};

/// Byte budget for one read of one tail: a fast-growing file yields
/// its backlog across polls instead of monopolizing one.
pub(super) const READ_CAP: u64 = 1 << 20;

/// Ceiling on one line's length. A full capped read with no newline is
/// one oversized line, so the read extends toward its newline; a line
/// still unterminated at this size is hostile and kills its tail.
const MAX_LINE: u64 = 16 << 20;

/// Ceiling on what one turn reads of its nodes' transcripts as they close
/// and after its process is gone, over all nodes together. A sandbox can
/// name any number of nodes and link one big file under all of them, so a
/// limit for each node alone would bound nothing. A read starts only while
/// some of it is left, and goes past it by one read at most.
const BACKFILL_CAP: u64 = 128 << 20;

/// How often a read that has no later poll to retry it is tried again
/// after an error that can pass, and the pause before each retry.
const RETRIES: u32 = 4;
const RETRY_WAIT: Duration = Duration::from_millis(25);

/// The per-turn set of transcript tails: those of native nodes, keyed by
/// the engine-side node key, and the turn's own.
pub(super) struct TranscriptTails {
    /// The session's engine-state dir transcript paths resolve under;
    /// `None` disables tailing for the turn.
    root: Option<PathBuf>,
    tails: HashMap<String, Tail>,
    own: Option<Tail>,
    /// What is left of [`BACKFILL_CAP`].
    backfill: u64,
    /// Whether a read was skipped because nothing was left.
    spent: bool,
}

/// One tail: the path relative to the engine-state dir and how far into
/// the file complete lines have been consumed.
struct Tail {
    rel: PathBuf,
    offset: u64,
    /// The file last read, by device and inode.
    file: Option<(u64, u64)>,
    /// Set when the path failed confinement, a read bound tripped, or the
    /// close reached the end of the file. A dead tail stays registered so
    /// its close still resolves, but never reads again.
    dead: bool,
    /// Whether a read error has been logged.
    warned: bool,
    /// How many bytes were read, those read twice included.
    taken: u64,
}

/// Why a read yielded nothing: a missing file and an error that can pass
/// are retried, a refusal is permanent.
enum ReadFail {
    Missing,
    Transient(io::Error),
    Refused(&'static str),
}

/// What one read found.
struct Chunk {
    bytes: Vec<u8>,
    /// The length of the whole file.
    len: u64,
    file: (u64, u64),
    /// The file was truncated or replaced, so the bytes are its first.
    restarted: bool,
}

impl TranscriptTails {
    pub(super) fn new(root: Option<PathBuf>) -> Self {
        Self {
            root,
            tails: HashMap::new(),
            own: None,
            backfill: BACKFILL_CAP,
            spent: false,
        }
    }

    /// Whether any live tail remains, gating the turn driver's poll.
    pub(super) fn active(&self) -> bool {
        self.root.is_some() && self.tails.values().chain(&self.own).any(|tail| !tail.dead)
    }

    /// Registers a node's transcript source. The path is
    /// engine-reported, so anything but plain relative components is
    /// refused here, and the open itself re-verifies that resolution
    /// stays beneath the engine-state dir.
    pub(super) fn open(&mut self, key: &str, rel: &str) {
        if self.root.is_none() {
            return;
        }
        let mut tail = Tail::new(rel);
        if key == OWN_TRANSCRIPT_KEY {
            tail.kill("reserved node key");
        }
        self.tails.insert(key.to_owned(), tail);
    }

    /// Registers the turn's own transcript, to be read from its start. A
    /// path already registered keeps its position.
    pub(super) fn open_own(&mut self, rel: &str) {
        if self
            .own
            .as_ref()
            .is_none_or(|own| own.rel != Path::new(rel))
        {
            self.own = Some(Tail::new(rel));
        }
    }

    /// Registers the turn's own transcript, to be read from where the file
    /// ends now. A file whose end cannot be found is not read at all: its
    /// old lines would pass for lines of this turn.
    pub(super) async fn open_own_at_end(&mut self, rel: &str) {
        self.open_own(rel);
        if let (Some(root), Some(own)) = (&self.root, &mut self.own)
            && let Err(error) = own.seek_end(root).await
        {
            tracing::warn!(path = rel, %error, "cannot find the end of a transcript");
            own.dead = true;
        }
    }

    /// The keys of the nodes with a tail, in order.
    pub(super) fn nodes(&self) -> Vec<String> {
        let mut keys: Vec<String> = self.tails.keys().cloned().collect();
        keys.sort();
        keys
    }

    /// Polls one node's tail once, returning its new complete lines. A torn
    /// trailing line - the file mid-write - is left unconsumed and re-read
    /// whole once its newline lands; absent and unreadable files yield
    /// nothing.
    pub(super) async fn read_node(&mut self, key: &str) -> Vec<String> {
        match (&self.root, self.tails.get_mut(key)) {
            (Some(root), Some(tail)) => tail.read_complete(root).await,
            _ => Vec::new(),
        }
    }

    /// [`Self::read_node`] for a turn whose process is gone. It counts
    /// against what the turn may read.
    pub(super) async fn read_node_last(&mut self, key: &str) -> Vec<String> {
        if !self.may_backfill(key) {
            return Vec::new();
        }
        let before = self.taken(key);
        let lines = self.read_node(key).await;
        self.charge(self.taken(key) - before);
        lines
    }

    /// Polls the turn's own transcript once, as [`Self::read_node`] polls
    /// that of a node.
    pub(super) async fn read_own(&mut self) -> Vec<String> {
        match (&self.root, &mut self.own) {
            (Some(root), Some(own)) => own.read_complete(root).await,
            _ => Vec::new(),
        }
    }

    /// The next lines a closing node's transcript still holds, about
    /// [`READ_CAP`] bytes at a time, a trailing line missing its newline
    /// included, since the writer is done. `None` once there are no more,
    /// and when the turn has read all it may.
    pub(super) async fn read_rest(&mut self, key: &str) -> Option<Vec<String>> {
        if !self.may_backfill(key) {
            return None;
        }
        let root = self.root.as_deref()?;
        let tail = self.tails.get_mut(key)?;
        let before = tail.taken;
        let lines = tail.read_rest(root).await;
        let taken = tail.taken - before;
        self.charge(taken);
        lines
    }

    /// Ends a node's tail, whatever its file still holds.
    pub(super) fn close(&mut self, key: &str) {
        self.tails.remove(key);
    }

    /// Whether the node has a file to read and the turn may still read it.
    /// The first read skipped for the turn's limit is logged.
    fn may_backfill(&mut self, key: &str) -> bool {
        let Some(tail) = self.tails.get(key).filter(|tail| !tail.dead) else {
            return false;
        };
        if self.backfill > 0 {
            return true;
        }
        if !self.spent {
            self.spent = true;
            tracing::warn!(
                path = %tail.rel.display(),
                cap = BACKFILL_CAP,
                "the transcripts of closing nodes exceed what one turn reads; the rest is skipped"
            );
        }
        false
    }

    fn taken(&self, key: &str) -> u64 {
        self.tails.get(key).map_or(0, |tail| tail.taken)
    }

    fn charge(&mut self, bytes: u64) {
        self.backfill = self.backfill.saturating_sub(bytes);
    }
}

impl Tail {
    fn new(rel: &str) -> Self {
        let mut tail = Self {
            rel: PathBuf::from(rel),
            offset: 0,
            file: None,
            dead: false,
            warned: false,
            taken: 0,
        };
        let plain = |c| matches!(c, Component::Normal(_));
        if !tail.rel.components().all(plain) {
            tail.kill("not a plain relative path");
        }
        tail
    }

    /// Moves to the end of the file; a missing file ends at 0. The error
    /// is one that outlasted its retries.
    async fn seek_end(&mut self, root: &Path) -> io::Result<()> {
        let mut retries = 0;
        loop {
            match self.read_at(root, 0, 0).await {
                Ok(chunk) => {
                    self.offset = chunk.len;
                    return Ok(());
                }
                Err(ReadFail::Missing | ReadFail::Refused(_)) => return Ok(()),
                Err(ReadFail::Transient(_)) if retries < RETRIES => {
                    retries += 1;
                    sleep(RETRY_WAIT).await;
                }
                Err(ReadFail::Transient(error)) => return Err(error),
            }
        }
    }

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
        let mut buf = Vec::new();
        loop {
            let from = self.offset.saturating_add(byte_count(&buf));
            let read = match self.read_at(root, from, read_cap).await {
                Ok(chunk) => {
                    if chunk.restarted && !buf.is_empty() {
                        // The next poll starts over, so a file replaced
                        // time and again cannot hold this one up.
                        return Vec::new();
                    }
                    buf.extend_from_slice(&chunk.bytes);
                    byte_count(&chunk.bytes)
                }
                // What is missing of an oversized line is read again with
                // the rest of it on the next poll.
                Err(_) => return Vec::new(),
            };
            if let Some(last_newline) = buf.iter().rposition(|b| *b == b'\n') {
                self.consume(last_newline + 1);
                return split_lines(&buf[..last_newline]);
            }
            if byte_count(&buf) >= max_line {
                self.kill("line exceeds the line cap");
                return Vec::new();
            }
            if read < read_cap {
                // A torn trailing line mid-write: wait for its newline.
                return Vec::new();
            }
        }
    }

    /// The next lines past the consumed offset, a final newline-less line
    /// included; `None` at the end of the file.
    async fn read_rest(&mut self, root: &Path) -> Option<Vec<String>> {
        self.read_rest_bounded(root, READ_CAP, MAX_LINE).await
    }

    /// [`read_rest`](Self::read_rest) with the bounds explicit, which are
    /// those of [`read_complete_bounded`](Self::read_complete_bounded).
    async fn read_rest_bounded(
        &mut self,
        root: &Path,
        read_cap: u64,
        max_line: u64,
    ) -> Option<Vec<String>> {
        let mut buf = Vec::new();
        let mut retries = 0;
        loop {
            let from = self.offset.saturating_add(byte_count(&buf));
            let chunk = match self.read_at(root, from, read_cap).await {
                Ok(chunk) => chunk,
                Err(ReadFail::Missing | ReadFail::Refused(_)) => break,
                Err(ReadFail::Transient(_)) if retries < RETRIES => {
                    retries += 1;
                    sleep(RETRY_WAIT).await;
                    continue;
                }
                Err(ReadFail::Transient(error)) => {
                    tracing::warn!(
                        path = %self.rel.display(),
                        offset = from,
                        %error,
                        "the rest of a transcript is lost"
                    );
                    break;
                }
            };
            if chunk.restarted && !buf.is_empty() {
                // What the old file ended with is a line of its own, and
                // the next call reads the new one from its start.
                return Some(split_lines(&buf));
            }
            buf.extend_from_slice(&chunk.bytes);
            if byte_count(&chunk.bytes) < read_cap {
                break;
            }
            if let Some(last_newline) = buf.iter().rposition(|b| *b == b'\n') {
                self.consume(last_newline + 1);
                return Some(split_lines(&buf[..last_newline]));
            }
            if byte_count(&buf) >= max_line {
                self.kill("line exceeds the line cap");
                return None;
            }
        }
        self.dead = true;
        let lines = split_lines(&buf);
        (!lines.is_empty()).then_some(lines)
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

    /// Up to `cap` of the file's bytes from `from` on, or from its start
    /// when it was truncated or replaced since the last read; the consumed
    /// offset is then back at 0. A dead tail reads as a missing file, and a
    /// path that fails confinement kills the tail.
    async fn read_at(&mut self, root: &Path, from: u64, cap: u64) -> Result<Chunk, ReadFail> {
        if self.dead {
            return Err(ReadFail::Missing);
        }
        let root = root.to_path_buf();
        let rel = self.rel.clone();
        let known = self.file;
        let read = tokio::task::spawn_blocking(move || read_beneath(&root, &rel, known, from, cap))
            .await
            .unwrap_or_else(|died| Err(ReadFail::Transient(died.into())));
        match &read {
            Ok(chunk) => {
                if chunk.restarted {
                    self.offset = 0;
                }
                self.file = Some(chunk.file);
                self.taken = self.taken.saturating_add(byte_count(&chunk.bytes));
            }
            Err(ReadFail::Missing) => {}
            Err(ReadFail::Transient(error)) => {
                if !self.warned {
                    self.warned = true;
                    tracing::warn!(path = %self.rel.display(), %error, "cannot read a transcript");
                }
            }
            Err(ReadFail::Refused(reason)) => self.kill(reason),
        }
        read
    }
}

/// Opens the regular file `rel` strictly beneath `root` and reads up to
/// `cap` bytes from `from`, or from the start when the file is not the
/// `known` one or is shorter than that.
fn read_beneath(
    root: &Path,
    rel: &Path,
    known: Option<(u64, u64)>,
    from: u64,
    cap: u64,
) -> Result<Chunk, ReadFail> {
    let mut file = open_beneath(root, rel)?;
    let meta = file.metadata()?;
    let id = (meta.dev(), meta.ino());
    let restarted = known.is_some_and(|known| known != id) || meta.len() < from;
    file.seek(SeekFrom::Start(if restarted { 0 } else { from }))?;
    let mut bytes = Vec::new();
    file.take(cap).read_to_end(&mut bytes)?;
    Ok(Chunk {
        bytes,
        len: meta.len(),
        file: id,
        restarted,
    })
}

impl From<io::Error> for ReadFail {
    fn from(error: io::Error) -> Self {
        if error.kind() == io::ErrorKind::NotFound {
            Self::Missing
        } else {
            Self::Transient(error)
        }
    }
}

impl From<OpenError> for ReadFail {
    fn from(error: OpenError) -> Self {
        match error {
            OpenError::Refused(reason) => Self::Refused(reason),
            OpenError::Io(error) => error.into(),
        }
    }
}

fn byte_count(bytes: &[u8]) -> u64 {
    u64::try_from(bytes.len()).unwrap_or(u64::MAX)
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

    use std::fs::File;

    use super::*;

    impl TranscriptTails {
        /// Polls every node once.
        async fn read_new(&mut self) -> Vec<(String, Vec<String>)> {
            let mut batches = Vec::new();
            for key in self.nodes() {
                let lines = self.read_node(&key).await;
                if !lines.is_empty() {
                    batches.push((key, lines));
                }
            }
            batches
        }

        /// Closes a node, returning every line not yet read; `None` when
        /// there is none under the key.
        async fn finish(&mut self, key: &str) -> Option<Vec<String>> {
            self.tails.get(key)?;
            let mut lines = Vec::new();
            while let Some(more) = self.read_rest(key).await {
                lines.extend(more);
            }
            self.close(key);
            Some(lines)
        }
    }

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

    #[tokio::test]
    async fn a_truncated_file_is_read_from_its_start() {
        let dir = tempfile::tempdir().unwrap();
        let mut tails = seeded(dir.path(), "t.jsonl", "one\ntwo\n").await;
        assert_eq!(batch(tails.read_new().await), ["one", "two"]);

        tokio::fs::write(dir.path().join("t.jsonl"), "new\n")
            .await
            .unwrap();
        assert_eq!(batch(tails.read_new().await), ["new"]);

        tokio::fs::write(dir.path().join("t.jsonl"), "a\n")
            .await
            .unwrap();
        assert_eq!(tails.finish("n1").await.unwrap(), ["a"]);
    }

    #[tokio::test]
    async fn a_replaced_file_is_read_from_its_start() {
        let dir = tempfile::tempdir().unwrap();
        let mut tails = seeded(dir.path(), "t.jsonl", "one\n").await;
        assert_eq!(batch(tails.read_new().await), ["one"]);

        let replace = async |content: &str| {
            let new = dir.path().join("new");
            tokio::fs::write(&new, content).await.unwrap();
            tokio::fs::rename(new, dir.path().join("t.jsonl"))
                .await
                .unwrap();
        };
        replace("longer than the first\nnext\n").await;
        assert_eq!(
            batch(tails.read_new().await),
            ["longer than the first", "next"]
        );
        replace("a third file, longer than both before it\n").await;
        assert_eq!(
            tails.finish("n1").await.unwrap(),
            ["a third file, longer than both before it"]
        );
    }

    /// Set in the process that runs a test under a low descriptor limit.
    const AGAIN: &str = "CTX_TEST_DESCRIPTOR_LIMIT";

    /// Runs one of these tests in a process of its own that may open 64
    /// files. True in that process.
    fn limited(test: &str) -> bool {
        if std::env::var_os(AGAIN).is_some() {
            return true;
        }
        let output = std::process::Command::new("sh")
            .args(["-c", "ulimit -n 64; exec \"$0\" \"$@\""])
            .arg(std::env::current_exe().unwrap())
            .args([&format!("session::transcript::tests::{test}"), "--exact"])
            .env(AGAIN, "1")
            .output()
            .unwrap();
        let printed = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && printed.contains("1 passed"),
            "{printed}"
        );
        false
    }

    #[tokio::test]
    async fn finish_logs_what_it_cannot_read() {
        if !limited("finish_logs_what_it_cannot_read") {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let mut tails = seeded(dir.path(), "t.jsonl", "one\ntwo\n").await;
        assert_eq!(batch(tails.read_new().await), ["one", "two"]);
        append(dir.path(), "t.jsonl", "three\n").await;
        let log = dir.path().join("log");
        let writer = std::sync::Arc::new(File::create(&log).unwrap());
        let subscriber = tracing_subscriber::fmt().with_writer(writer).finish();
        let logged = tracing::subscriber::set_default(subscriber);

        let files = descriptors_but(1);
        assert_eq!(tails.finish("n1").await.unwrap(), [""; 0]);
        drop((files, logged));
        let log = std::fs::read_to_string(log).unwrap();
        let lost: Vec<_> = log.lines().filter(|line| line.contains("lost")).collect();
        assert_eq!(lost.len(), 1, "{log}");
        assert!(
            lost[0].contains("t.jsonl") && lost[0].contains("offset=8"),
            "{log}"
        );
    }

    #[tokio::test]
    async fn an_own_transcript_skips_what_the_file_held_before() {
        let dir = tempfile::tempdir().unwrap();
        let mut tails = seeded(dir.path(), "t.jsonl", "one\ntorn").await;
        tails.open_own_at_end("t.jsonl").await;
        assert!(tails.read_own().await.is_empty());

        append(dir.path(), "t.jsonl", " end\ntwo\n").await;
        tails.open_own("t.jsonl");
        assert_eq!(tails.read_own().await, [" end", "two"]);
        assert_eq!(batch(tails.read_new().await), ["one", "torn end", "two"]);

        // One that appears later is new.
        tails.open_own_at_end("later.jsonl").await;
        tokio::fs::write(dir.path().join("later.jsonl"), "first\n")
            .await
            .unwrap();
        assert_eq!(tails.read_own().await, ["first"]);
    }

    #[tokio::test]
    async fn an_own_transcript_replaced_before_its_first_read_is_read_whole() {
        let dir = tempfile::tempdir().unwrap();
        let mut tails = seeded(dir.path(), "t.jsonl", "old\n").await;
        tails.open_own_at_end("t.jsonl").await;
        let new = dir.path().join("new");
        std::fs::write(&new, "longer than the old one\nnext\n").unwrap();
        std::fs::rename(new, dir.path().join("t.jsonl")).unwrap();
        assert_eq!(tails.read_own().await, ["longer than the old one", "next"]);
    }

    #[test]
    fn a_line_never_joins_the_bytes_of_two_files() {
        // With one thread for blocking work, the swap runs after the first
        // read is done and before the second one can start.
        let runtime = tokio::runtime::Builder::new_current_thread()
            .max_blocking_threads(1)
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            let dir = tempfile::tempdir().unwrap();
            let (file, new) = (dir.path().join("t.jsonl"), dir.path().join("new"));
            std::fs::write(&file, "a".repeat(100) + "\n").unwrap();
            std::fs::write(&new, "b".repeat(200) + "\n").unwrap();
            let mut tail = Tail::new("t.jsonl");
            {
                let mut read = std::pin::pin!(tail.read_complete_bounded(dir.path(), 64, 1024));
                let first = std::future::poll_fn(|cx| {
                    std::task::Poll::Ready(read.as_mut().poll(cx).is_pending())
                });
                assert!(first.await);
                tokio::task::spawn_blocking(move || std::fs::rename(new, file).unwrap())
                    .await
                    .unwrap();
                assert_eq!(read.await, [""; 0]);
            }
            let next = tail.read_complete_bounded(dir.path(), 64, 1024).await;
            assert_eq!(next, ["b".repeat(200)]);
        });
    }

    #[tokio::test]
    async fn an_own_transcript_without_a_known_end_is_not_read() {
        if !limited("an_own_transcript_without_a_known_end_is_not_read") {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let mut tails = seeded(dir.path(), "t.jsonl", "old\n").await;
        let files = descriptors_but(1);
        tails.open_own_at_end("t.jsonl").await;
        drop(files);
        tails.open_own("t.jsonl");
        append(dir.path(), "t.jsonl", "new\n").await;
        assert!(tails.read_own().await.is_empty());
    }

    #[tokio::test]
    async fn no_node_reads_under_the_key_of_the_own_transcript() {
        let dir = tempfile::tempdir().unwrap();
        tokio::fs::write(dir.path().join("t.jsonl"), "one\n")
            .await
            .unwrap();
        let mut tails = TranscriptTails::new(Some(dir.path().to_path_buf()));
        tails.open(OWN_TRANSCRIPT_KEY, "t.jsonl");
        assert!(tails.read_new().await.is_empty());
        assert_eq!(tails.finish(OWN_TRANSCRIPT_KEY).await, Some(Vec::new()));
    }

    /// Opens files until no more than `left` can be opened.
    fn descriptors_but(left: usize) -> Vec<File> {
        let mut files: Vec<File> = std::iter::from_fn(|| File::open("/dev/null").ok()).collect();
        files.truncate(files.len() - left);
        files
    }

    #[tokio::test]
    async fn a_tail_outlives_a_lack_of_descriptors() {
        if !limited("a_tail_outlives_a_lack_of_descriptors") {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let mut tails = seeded(dir.path(), "t.jsonl", "one\n").await;
        // With one descriptor the directory opens and the file does not.
        for left in [0, 1] {
            let files = descriptors_but(left);
            assert!(tails.read_new().await.is_empty());
            assert!(tails.active(), "{left} left");
            drop(files);
        }
        assert_eq!(batch(tails.read_new().await), ["one"]);
    }

    #[tokio::test]
    async fn finish_waits_out_a_short_lack_of_descriptors() {
        if !limited("finish_waits_out_a_short_lack_of_descriptors") {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        for left in [0, 1] {
            let mut tails = seeded(dir.path(), "t.jsonl", "one\ntwo\n").await;
            let files = descriptors_but(left);
            let free = async {
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                drop(files);
            };
            let (rest, ()) = tokio::join!(tails.finish("n1"), free);
            assert_eq!(rest.unwrap(), ["one", "two"], "{left} left");
        }
    }

    #[tokio::test]
    async fn a_close_reads_its_file_in_pieces_of_the_read_cap() {
        let dir = tempfile::tempdir().unwrap();
        let line = "a".repeat(99) + "\n";
        let text = line.repeat(25) + &"b".repeat(1500) + "\n\n\ntorn";
        std::fs::write(dir.path().join("t.jsonl"), text).unwrap();
        let mut tail = Tail::new("t.jsonl");

        let mut pieces = Vec::new();
        while let Some(lines) = tail.read_rest_bounded(dir.path(), 1024, 4096).await {
            pieces.push(lines);
        }
        let sizes: Vec<usize> = pieces.iter().map(Vec::len).collect();
        assert_eq!(sizes, [10, 10, 5, 2]);
        assert_eq!(pieces[3], ["b".repeat(1500), "torn".to_owned()]);
    }

    #[tokio::test]
    async fn blank_lines_do_not_end_a_close() {
        let dir = tempfile::tempdir().unwrap();
        let text = "\n".repeat(300) + "last\n";
        std::fs::write(dir.path().join("t.jsonl"), text).unwrap();
        let mut tail = Tail::new("t.jsonl");
        let mut lines = Vec::new();
        while let Some(more) = tail.read_rest_bounded(dir.path(), 64, 256).await {
            lines.extend(more);
        }
        assert_eq!(lines, ["last"]);
    }

    /// The limit covers every node of the turn, and the last poll with them.
    #[tokio::test]
    async fn closing_nodes_share_one_limit() {
        let dir = tempfile::tempdir().unwrap();
        let mut tails = TranscriptTails::new(Some(dir.path().to_path_buf()));
        for key in ["n1", "n2", "n3"] {
            std::fs::write(dir.path().join(key), "one\ntwo\n").unwrap();
            tails.open(key, key);
        }
        tails.backfill = 9;
        assert_eq!(tails.finish("n1").await.unwrap(), ["one", "two"]);
        assert_eq!(tails.read_node_last("n2").await, ["one", "two"]);
        assert!(tails.read_node_last("n3").await.is_empty());
        assert_eq!(tails.finish("n3").await.unwrap(), [""; 0]);
        // A poll during the turn is not part of it.
        tails.open("n1", "n1");
        assert_eq!(tails.read_node("n1").await, ["one", "two"]);
    }

    #[tokio::test]
    async fn a_line_past_the_read_cap_assembles_across_capped_reads() {
        let dir = tempfile::tempdir().unwrap();
        let long = "x".repeat(200);
        tokio::fs::write(dir.path().join("t.jsonl"), format!("{long}\nnext\n"))
            .await
            .unwrap();
        let mut tail = Tail::new("t.jsonl");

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
        let mut tail = Tail::new("t.jsonl");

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
        let mut tail = Tail::new("t.jsonl");

        assert!(
            tail.read_complete_bounded(dir.path(), 64, 256)
                .await
                .is_empty()
        );
        assert!(tail.dead, "the over-cap line kills the tail");
        assert!(
            tail.read_rest_bounded(dir.path(), 64, 256).await.is_none(),
            "the close backfills nothing after the kill"
        );
    }
}
