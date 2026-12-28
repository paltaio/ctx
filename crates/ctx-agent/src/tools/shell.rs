//! Shell output: what the model gets (the whole output, or its head and
//! tail with the rest in a spill file), the live tail clients see, and the
//! thread that reads the pipe.

use std::collections::VecDeque;
use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{self, PipeReader, Read, Write};
use std::os::fd::AsFd;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant, SystemTime};

use nix::errno::Errno;
use nix::poll::{PollFd, PollFlags, poll};

use crate::store::SpillCaps;

/// Output up to this size goes to the model whole.
const INLINE_BYTES: usize = 32 << 10;
/// Above it, the model gets this much of the head and of the tail.
const PART_BYTES: usize = 8 << 10;
/// The live tail holds at most this much output not yet sent.
const LIVE_BYTES: usize = 4 << 10;
/// Between two `tool.output` events of one call.
const LIVE_EVERY: Duration = Duration::from_millis(100);
/// The reader thread checks its stop flag at least this often.
const READER_WAKE_MS: u16 = 100;
/// The reader thread reads at most this much at a time.
const READ_BYTES: usize = 8 << 10;
/// Readers stop reading while this much output waits in the worker's queue.
const BACKLOG_BYTES: usize = 1 << 20;
/// How long a reader waits before it checks a full backlog again.
const BACKLOG_WAIT: Duration = Duration::from_millis(10);

/// The length of an incomplete UTF-8 sequence at the end of `bytes`.
fn incomplete_suffix(bytes: &[u8]) -> usize {
    let start = bytes.len().saturating_sub(3);
    for at in (start..bytes.len()).rev() {
        let b = bytes[at];
        if b & 0xC0 == 0x80 {
            continue;
        }
        let needed = match b {
            0xC0..=0xDF => 2,
            0xE0..=0xEF => 3,
            0xF0..=0xF7 => 4,
            _ => return 0,
        };
        return if bytes.len() - at < needed {
            bytes.len() - at
        } else {
            0
        };
    }
    0
}

/// `bytes` cut back so it does not end inside a UTF-8 sequence.
fn cut_back(bytes: &[u8]) -> &[u8] {
    &bytes[..bytes.len() - incomplete_suffix(bytes)]
}

/// `bytes` cut forward past continuation bytes at its start, at most 3.
fn cut_forward(bytes: &[u8]) -> &[u8] {
    let skip = bytes
        .iter()
        .take(3)
        .take_while(|b| *b & 0xC0 == 0x80)
        .count();
    &bytes[skip..]
}

/// The regular files in spill directory `dir`, measured into `files` the
/// first time they are needed.
fn measure<'a>(
    dir: &Path,
    files: &'a mut Option<Vec<(String, SystemTime, u64)>>,
) -> &'a mut Vec<(String, SystemTime, u64)> {
    files.get_or_insert_with(|| {
        let mut files: Vec<_> = fs::read_dir(dir)
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .filter_map(|entry| {
                let meta = entry.metadata().ok()?;
                meta.is_file().then(|| {
                    (
                        entry.file_name().to_string_lossy().into_owned(),
                        meta.modified().unwrap_or(SystemTime::UNIX_EPOCH),
                        meta.len(),
                    )
                })
            })
            .collect();
        files.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        files
    })
}

/// A session's spill directory and the size of what it holds, measured
/// the first time a call spills in the worker's life.
#[derive(Debug)]
pub(crate) struct Spill {
    dir: PathBuf,
    caps: SpillCaps,
    /// Regular files in the directory: name, modification time and size,
    /// oldest first once measured.
    files: Option<Vec<(String, SystemTime, u64)>>,
}

impl Spill {
    pub(crate) fn new(session_dir: &Path, caps: SpillCaps) -> Self {
        let session_dir = std::path::absolute(session_dir).unwrap_or_else(|_| session_dir.into());
        Self {
            dir: session_dir.join("spill"),
            caps,
            files: None,
        }
    }

    fn create(&mut self, name: &str) -> io::Result<File> {
        if let Err(e) = DirBuilder::new().mode(0o700).create(&self.dir)
            && e.kind() != io::ErrorKind::AlreadyExists
        {
            return Err(e);
        }
        let files = measure(&self.dir, &mut self.files);
        files.retain(|f| f.0 != name);
        files.push((name.to_owned(), SystemTime::now(), 0));
        OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(self.dir.join(name))
    }

    /// Makes room for `n` more bytes in file `name`: other spill files are
    /// deleted, oldest first, while the directory would pass the
    /// per-session cap.
    fn reserve(&mut self, name: &str, n: u64) {
        let cap = self.caps.per_session;
        let files = measure(&self.dir, &mut self.files);
        let mut total: u64 = files.iter().map(|f| f.2).sum();
        while total + n > cap {
            let Some(at) = files.iter().position(|f| f.0 != name) else {
                return;
            };
            let (old, _, size) = files.remove(at);
            let _ = fs::remove_file(self.dir.join(old));
            total -= size;
        }
    }

    fn grew(&mut self, name: &str, n: u64) {
        if let Some(file) = measure(&self.dir, &mut self.files)
            .iter_mut()
            .find(|f| f.0 == name)
        {
            file.2 += n;
        }
    }

    fn forget(&mut self, name: &str) {
        let _ = fs::remove_file(self.dir.join(name));
        measure(&self.dir, &mut self.files).retain(|f| f.0 != name);
    }
}

#[derive(Debug)]
enum SpillState {
    /// The output has not passed the inline size.
    None,
    Writing {
        file: File,
        written: u64,
    },
    /// The per-file cap stopped the writing.
    Capped {
        written: u64,
    },
    Failed {
        error: String,
    },
}

/// The output of one shell call as the model gets it.
#[derive(Debug)]
pub(crate) struct Capture {
    /// The spill file's name in the spill directory.
    name: String,
    total: u64,
    /// The whole output up to the inline size, then its head.
    head: Vec<u8>,
    tail: VecDeque<u8>,
    spill: SpillState,
}

impl Capture {
    /// The capture of call `call` (1-based among the step's calls) of step
    /// `step` of turn `turn`.
    pub(crate) fn new(turn: u64, step: u64, call: usize) -> Self {
        Self {
            name: format!("t{turn}-s{step}-c{call}.txt"),
            total: 0,
            head: Vec::new(),
            tail: VecDeque::new(),
            spill: SpillState::None,
        }
    }

    pub(crate) fn add(&mut self, data: &[u8], spill: &mut Spill) {
        self.total += data.len() as u64;
        if matches!(self.spill, SpillState::None) {
            if self.head.len() + data.len() <= INLINE_BYTES {
                self.head.extend_from_slice(data);
                return;
            }
            let mut start = std::mem::take(&mut self.head);
            self.keep_tail(&start);
            self.keep_tail(data);
            self.start_spill(&start, spill);
            self.write_spill(data, spill);
            let wanted = PART_BYTES.saturating_sub(start.len()).min(data.len());
            start.extend_from_slice(&data[..wanted]);
            start.truncate(PART_BYTES);
            self.head = start;
            return;
        }
        self.keep_tail(data);
        self.write_spill(data, spill);
    }

    fn keep_tail(&mut self, data: &[u8]) {
        let data = &data[data.len().saturating_sub(PART_BYTES)..];
        let over = (self.tail.len() + data.len()).saturating_sub(PART_BYTES);
        self.tail.drain(..over);
        self.tail.extend(data);
    }

    fn start_spill(&mut self, held: &[u8], spill: &mut Spill) {
        self.spill = match spill.create(&self.name) {
            Ok(file) => SpillState::Writing { file, written: 0 },
            Err(e) => {
                spill.forget(&self.name);
                SpillState::Failed {
                    error: e.to_string(),
                }
            }
        };
        self.write_spill(held, spill);
    }

    fn write_spill(&mut self, data: &[u8], spill: &mut Spill) {
        let SpillState::Writing { file, written } = &mut self.spill else {
            return;
        };
        let room = spill.caps.per_file.saturating_sub(*written);
        let take = data.len().min(usize::try_from(room).unwrap_or(usize::MAX));
        if take > 0 {
            spill.reserve(&self.name, take as u64);
            if let Err(e) = file.write_all(&data[..take]) {
                spill.forget(&self.name);
                self.spill = SpillState::Failed {
                    error: e.to_string(),
                };
                return;
            }
            *written += take as u64;
            spill.grew(&self.name, take as u64);
        }
        if take < data.len() {
            self.spill = SpillState::Capped { written: *written };
        }
    }

    /// The output part of the result and the spill file kept, relative to
    /// the session directory.
    pub(crate) fn render(&self, spill: &Spill) -> (String, Option<String>) {
        if matches!(self.spill, SpillState::None) {
            return (output_text(&self.head), None);
        }
        let head = cut_back(&self.head[..self.head.len().min(PART_BYTES)]);
        let tail: Vec<u8> = self.tail.iter().copied().collect();
        let tail = cut_forward(&tail);
        let omitted = self.total - head.len() as u64 - tail.len() as u64;
        let total = self.total;
        let path = spill.dir.join(&self.name);
        let path = path.display();
        let (marker, kept) = match &self.spill {
            SpillState::Writing { .. } | SpillState::None => (
                format!(
                    "[... {omitted} bytes omitted; full output ({total} bytes) saved to {path} ...]"
                ),
                true,
            ),
            SpillState::Capped { written } => (
                format!(
                    "[... {omitted} bytes omitted; the first {written} of {total} bytes saved to {path} ...]"
                ),
                true,
            ),
            SpillState::Failed { error } => (
                format!(
                    "[... {omitted} bytes omitted; the full output ({total} bytes) could not be saved: {error} ...]"
                ),
                false,
            ),
        };
        let mut text = output_text(head);
        end_line(&mut text);
        text.push_str(&marker);
        text.push('\n');
        text.push_str(&output_text(tail));
        (text, kept.then(|| format!("spill/{}", self.name)))
    }
}

fn output_text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).replace('\0', "\u{fffd}")
}

/// Ends `text` with a newline unless it is empty or has one.
fn end_line(text: &mut String) {
    if !text.is_empty() && !text.ends_with('\n') {
        text.push('\n');
    }
}

/// Follows the output when the drain after `sh` exited ended without end
/// of file.
const HELD_OPEN: &str = "[a background process still held the output 2 s after sh exited; its later output is lost and its next write gets SIGPIPE. Redirect background output to a file.]";

/// How a shell call ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Status {
    Exit(i32),
    Signal(i32),
    /// The call ran past its timeout, in seconds.
    TimedOut(u32),
    /// The turn ran past `turn_max_s`.
    TurnTimedOut,
    /// The turn ended any other way.
    Interrupted,
}

impl Status {
    /// A command that ran to its end, whatever its exit, is a normal
    /// result.
    pub(crate) fn ok(self) -> bool {
        matches!(self, Self::Exit(_) | Self::Signal(_))
    }

    fn line(self) -> String {
        match self {
            Self::Exit(code) => format!("[exit code: {code}]"),
            Self::Signal(signal) => format!("[killed by signal {signal}]"),
            Self::TimedOut(s) => format!("[timed out after {s} s; process group killed]"),
            Self::TurnTimedOut => "[the turn timed out; process group killed]".to_owned(),
            Self::Interrupted => "[interrupted; process group killed]".to_owned(),
        }
    }
}

/// The result text: the output, or `[no output]`; the drain line when a
/// background process held the output open; the status line.
pub(crate) fn result_text(output: String, held_open: bool, status: Status) -> String {
    let mut text = if output.is_empty() {
        "[no output]".to_owned()
    } else {
        output
    };
    end_line(&mut text);
    if held_open {
        text.push_str(HELD_OPEN);
        text.push('\n');
    }
    text.push_str(&status.line());
    text
}

/// The output clients see while a call runs: at most the last 4 KiB not
/// sent yet, coalesced into one `tool.output` per 100 ms.
#[derive(Debug, Default)]
pub(crate) struct LiveTail {
    unsent: Vec<u8>,
    /// An incomplete UTF-8 sequence held for the next read.
    carry: Vec<u8>,
    last_sent: Option<Instant>,
    /// The last 4 KiB of the chunks sent.
    sent_tail: String,
}

impl LiveTail {
    pub(crate) fn add(&mut self, data: &[u8]) {
        let mut bytes = std::mem::take(&mut self.carry);
        bytes.extend_from_slice(data);
        let keep = bytes.len() - incomplete_suffix(&bytes);
        self.carry = bytes.split_off(keep);
        self.unsent.extend_from_slice(&bytes);
        let over = self.unsent.len().saturating_sub(LIVE_BYTES);
        self.unsent.drain(..over);
    }

    /// When the next chunk is due, if there is output to send: at once for
    /// the call's first chunk.
    pub(crate) fn due_at(&self) -> Option<Instant> {
        if self.unsent.is_empty() {
            return None;
        }
        Some(
            self.last_sent
                .map_or_else(Instant::now, |at| at + LIVE_EVERY),
        )
    }

    /// The chunk to send now, if one is due. `last`: the call is over, and
    /// everything held goes out.
    pub(crate) fn take(&mut self, now: Instant, last: bool) -> Option<String> {
        if last {
            let carry = std::mem::take(&mut self.carry);
            self.unsent.extend_from_slice(&carry);
        } else if self.last_sent.is_some_and(|at| now < at + LIVE_EVERY) {
            return None;
        }
        if self.unsent.is_empty() {
            return None;
        }
        let bytes = std::mem::take(&mut self.unsent);
        let mut chunk = output_text(cut_forward(&bytes));
        trim_live_tail(&mut chunk);
        self.last_sent = Some(now);
        self.sent_tail.push_str(&chunk);
        trim_live_tail(&mut self.sent_tail);
        Some(chunk)
    }

    /// The last 4 KiB of the chunks sent, for the attach snapshot.
    pub(crate) fn sent_tail(&self) -> &str {
        &self.sent_tail
    }
}

fn trim_live_tail(text: &mut String) {
    let over = text.len().saturating_sub(LIVE_BYTES);
    text.drain(..text.ceil_char_boundary(over));
}

/// The bytes of shell output a worker's readers queued and its main loop
/// has not taken off the queue yet. Clones share the count.
#[derive(Debug, Clone, Default)]
pub(crate) struct Backlog(Arc<AtomicUsize>);

impl Backlog {
    /// `n` bytes were taken off the queue, whether or not a call wanted
    /// them.
    pub(crate) fn taken(&self, n: usize) {
        self.0.fetch_sub(n, Ordering::SeqCst);
    }

    fn queued(&self, n: usize) {
        self.0.fetch_add(n, Ordering::SeqCst);
    }

    fn full(&self) -> bool {
        self.0.load(Ordering::SeqCst) >= BACKLOG_BYTES
    }
}

/// Starts the thread that reads `pipe` and hands each read to `send`,
/// then `None` at end of file or a read error. Each read is counted into
/// `backlog` before it is sent, and nothing is read while `backlog` is
/// full. It wakes at least every 100 ms; once `stop` is set it closes the
/// pipe and exits without sending more. It also exits when `send` returns
/// false.
pub(crate) fn spawn_reader(
    pipe: PipeReader,
    stop: Arc<AtomicBool>,
    backlog: Backlog,
    stack: usize,
    send: impl Fn(Option<Vec<u8>>) -> bool + Send + 'static,
) -> io::Result<()> {
    crate::spawn("tool-output", stack, move || {
        read_pipe(pipe, &stop, &backlog, &send);
    })
    .map(drop)
}

fn read_pipe(
    mut pipe: PipeReader,
    stop: &AtomicBool,
    backlog: &Backlog,
    send: &impl Fn(Option<Vec<u8>>) -> bool,
) {
    let mut buf = vec![0; READ_BYTES];
    loop {
        if stop.load(Ordering::SeqCst) {
            return;
        }
        if backlog.full() {
            thread::sleep(BACKLOG_WAIT);
            continue;
        }
        let ready = {
            let mut fds = [PollFd::new(pipe.as_fd(), PollFlags::POLLIN)];
            poll(&mut fds, READER_WAKE_MS)
        };
        match ready {
            Ok(0) | Err(Errno::EINTR) => continue,
            Ok(_) => {}
            Err(_) => {
                send(None);
                return;
            }
        }
        if stop.load(Ordering::SeqCst) {
            return;
        }
        match pipe.read(&mut buf) {
            Ok(0) => {
                send(None);
                return;
            }
            Ok(n) => {
                backlog.queued(n);
                if !send(Some(buf[..n].to_vec())) {
                    return;
                }
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(_) => {
                send(None);
                return;
            }
        }
    }
}

#[test]
fn nul_in_the_head_and_tail_is_replaced_only_in_rendered_output() {
    let dir = tempfile::tempdir().expect("temp dir");
    let mut spill = Spill::new(
        dir.path(),
        SpillCaps {
            per_session: 1 << 20,
            per_file: 1 << 20,
        },
    );
    let mut capture = Capture::new(1, 1, 1);
    capture.add(b"\0start", &mut spill);
    assert_eq!(capture.render(&spill).0, "\u{fffd}start");
    capture.add(&vec![b'x'; INLINE_BYTES], &mut spill);
    capture.add(b"end\0", &mut spill);
    let (text, path) = capture.render(&spill);
    assert!(text.starts_with("\u{fffd}start") && text.ends_with("end\u{fffd}"));
    let raw = fs::read(dir.path().join(path.expect("spill"))).expect("bytes");
    assert!(raw.starts_with(b"\0start") && raw.ends_with(b"end\0"));
}

#[test]
fn live_output_caps_sanitized_bytes_at_a_character_boundary() {
    let mut live = LiveTail::default();
    live.add(&[0; 4096]);
    let chunk = live.take(Instant::now(), true).expect("live output");
    assert!(chunk.len() <= 4096, "{} bytes", chunk.len());
    assert_eq!(chunk, "\u{fffd}".repeat(4096 / 3));
    assert_eq!(live.sent_tail(), chunk);
}

#[cfg(test)]
mod tests;
