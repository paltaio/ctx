//! Tailing of native-node transcript sources. A node whose `Open` op
//! names a transcript path gets its file tailed host-side under the
//! session's engine-state dir while the node is open: the turn driver
//! polls for complete new lines and feeds them through the parser's
//! transcript feed, and at node close the unread remainder backfills
//! ahead of the close. A file that never appears, cannot be read, or
//! stops parsing produces nothing - the node stays at its lifecycle
//! floor and the turn never fails over it.

use std::collections::HashMap;
use std::io::SeekFrom;
use std::path::{Component, Path, PathBuf};

use tokio::io::{AsyncReadExt, AsyncSeekExt};

/// The per-turn set of native-node transcript tails, keyed by the
/// engine-side node key.
pub(super) struct TranscriptTails {
    /// The session's engine-state dir transcript paths resolve under;
    /// `None` disables tailing for the turn.
    root: Option<PathBuf>,
    tails: HashMap<String, Tail>,
}

/// One node's tail: the resolved file path and how far into it
/// complete lines have been consumed.
struct Tail {
    path: PathBuf,
    offset: u64,
}

impl TranscriptTails {
    pub(super) fn new(root: Option<PathBuf>) -> Self {
        Self {
            root,
            tails: HashMap::new(),
        }
    }

    /// Whether any tail is registered, gating the turn driver's poll.
    pub(super) fn active(&self) -> bool {
        !self.tails.is_empty()
    }

    /// Registers a node's transcript source. The path is
    /// engine-reported, so anything but plain relative components is
    /// refused: a tail never reaches outside the engine-state dir.
    pub(super) fn open(&mut self, key: &str, rel: &str) {
        let Some(root) = &self.root else {
            return;
        };
        let rel = Path::new(rel);
        if !rel.components().all(|c| matches!(c, Component::Normal(_))) {
            tracing::warn!(key, path = %rel.display(), "transcript path refused");
            return;
        }
        self.tails.insert(
            key.to_owned(),
            Tail {
                path: root.join(rel),
                offset: 0,
            },
        );
    }

    /// Polls every tail once, returning each node's new complete lines
    /// in key order. A torn trailing line - the file mid-write - is
    /// left unconsumed and re-read whole once its newline lands; absent
    /// and unreadable files yield nothing.
    pub(super) async fn read_new(&mut self) -> Vec<(String, Vec<String>)> {
        let mut batches = Vec::new();
        for (key, tail) in &mut self.tails {
            let lines = tail.read_complete().await;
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
        Some(tail.read_rest().await)
    }
}

impl Tail {
    /// New complete lines past the consumed offset; bytes past the last
    /// newline stay for the next read.
    async fn read_complete(&mut self) -> Vec<String> {
        let Some(buf) = self.read_from_offset().await else {
            return Vec::new();
        };
        let Some(last_newline) = buf.iter().rposition(|b| *b == b'\n') else {
            return Vec::new();
        };
        self.consume(last_newline + 1);
        split_lines(&buf[..last_newline])
    }

    /// Everything past the consumed offset as lines, a final
    /// newline-less line included.
    async fn read_rest(&mut self) -> Vec<String> {
        let Some(buf) = self.read_from_offset().await else {
            return Vec::new();
        };
        self.consume(buf.len());
        split_lines(&buf)
    }

    fn consume(&mut self, bytes: usize) {
        // On the unreachable u64 overflow arm, pin the offset at MAX so
        // the tail halts instead of re-reading the same bytes forever.
        let bytes = u64::try_from(bytes).unwrap_or(u64::MAX);
        self.offset = self.offset.saturating_add(bytes);
    }

    /// The file's bytes past the offset; `None` when the file is
    /// absent, unreadable, or has nothing new.
    async fn read_from_offset(&self) -> Option<Vec<u8>> {
        let mut file = tokio::fs::File::open(&self.path).await.ok()?;
        file.seek(SeekFrom::Start(self.offset)).await.ok()?;
        let mut buf = Vec::new();
        file.read_to_end(&mut buf).await.ok()?;
        (!buf.is_empty()).then_some(buf)
    }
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
}
