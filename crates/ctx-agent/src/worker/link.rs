//! The worker's two pipes to its supervisor: frames in on stdin, read on a
//! thread of their own, and frames out on stdout. The stdin thread, the
//! provider attempt threads and the shell output readers feed one queue.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc::Sender;
use std::thread::{self, JoinHandle};

use crate::log;
use crate::protocol::Frame;
use crate::provider::http::AttemptEvent;

/// What the stdin thread and the attempt threads hand to the worker.
#[derive(Debug)]
pub(super) enum Msg {
    Frame(Frame),
    /// stdin ended: the supervisor is gone.
    Eof,
    /// An event of provider request attempt `attempt`.
    Provider {
        attempt: u64,
        event: AttemptEvent,
    },
    /// Output of shell call `call`, or `None` at its end of file.
    Tool {
        call: u64,
        data: Option<Vec<u8>>,
    },
}

/// Requests that stop the work in progress. The stdin thread counts each
/// one into the cancel count as soon as it reads it; the worker counts it
/// out when it takes the request off its queue.
pub(super) const CANCELS: [&str; 3] = ["session.interrupt", "session.end", "internal.shutdown"];

/// Starts the thread that reads frames from `input` into `tx`. It adds 1 to
/// `cancel` for every request in [`CANCELS`], and 1 that stays at end of
/// input.
pub(super) fn spawn(
    input: impl Read + Send + 'static,
    tx: Sender<Msg>,
    cancel: Arc<AtomicU32>,
    stack: usize,
) -> io::Result<JoinHandle<()>> {
    thread::Builder::new()
        .name("worker-stdin".to_owned())
        .stack_size(stack)
        .spawn(move || read(input, &tx, &cancel))
}

fn read(input: impl Read, tx: &Sender<Msg>, cancel: &AtomicU32) {
    let mut input = BufReader::new(input);
    let mut line = Vec::new();
    loop {
        line.clear();
        match input.read_until(b'\n', &mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        if line.trim_ascii().is_empty() {
            continue;
        }
        let frame = match serde_json::from_slice::<Frame>(&line) {
            Ok(frame) => frame,
            Err(e) => {
                log::warn(format_args!("worker: skipped a malformed frame: {e}"));
                continue;
            }
        };
        if let Frame::Req(req) = &frame
            && CANCELS.contains(&req.r#type.as_str())
        {
            cancel.fetch_add(1, Ordering::SeqCst);
        }
        if tx.send(Msg::Frame(frame)).is_err() {
            return;
        }
    }
    cancel.fetch_add(1, Ordering::SeqCst);
    let _ = tx.send(Msg::Eof);
}

/// Writes frames to stdout, one per line. After a failed write it writes
/// nothing more and reports itself broken.
#[derive(Debug)]
pub(super) struct Output {
    out: io::Stdout,
    broken: bool,
}

impl Output {
    pub(super) fn new() -> Self {
        Self {
            out: io::stdout(),
            broken: false,
        }
    }

    pub(super) fn send(&mut self, frame: &Frame) {
        if self.broken {
            return;
        }
        let mut line = match serde_json::to_vec(frame) {
            Ok(line) => line,
            Err(e) => {
                log::error(format_args!("worker: cannot encode a frame: {e}"));
                return;
            }
        };
        line.push(b'\n');
        let mut out = self.out.lock();
        if out.write_all(&line).and_then(|()| out.flush()).is_err() {
            self.broken = true;
        }
    }

    /// A write failed: the supervisor no longer reads.
    pub(super) fn is_broken(&self) -> bool {
        self.broken
    }
}
