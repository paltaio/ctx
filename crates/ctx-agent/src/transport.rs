//! Client connections: the WebSocket listener, the connect-out link, the
//! stdio pair, and the framing and `hello` rules they share.
//!
//! A connection reads on the thread that serves it and writes on a thread
//! of its own. Requests that arrive after a successful `hello` go to a
//! handler; frames go out through an [`Outbound`] handle that any thread may
//! hold.

mod conn;
mod dial;
mod hello;
mod stdio;
mod tls;
pub mod upgrade;
pub mod ws;

#[cfg(test)]
pub(crate) mod tests;

use std::collections::VecDeque;
use std::fmt;
use std::io;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::Duration;

pub use conn::{ServeError, serve_ws};
pub use dial::{DialError, Dialer, dial};
pub use stdio::serve_stdio;

use serde::Serialize;

use crate::config;
use crate::protocol::{Frame, Hello, Limits, ReqFrame, ResFrame};
use hello::Verdict;
use ws::CloseCode;

/// Connection timers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Timeouts {
    /// From accept until the HTTP head is read, and from the upgrade until
    /// the first message arrives. A dial's timers use it too.
    pub hello: Duration,
    /// Between two pings.
    pub ping: Duration,
    /// How long the peer may send nothing, not even part of a frame,
    /// before the connection closes.
    pub silence: Duration,
    /// After a close frame is sent, for the peer to finish.
    pub linger: Duration,
}

impl Default for Timeouts {
    fn default() -> Self {
        Self {
            hello: Duration::from_secs(10),
            ping: Duration::from_secs(30),
            silence: Duration::from_secs(90),
            linger: Duration::from_secs(2),
        }
    }
}

/// Limits, timers and thread stack size for every connection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Settings {
    /// Sent in the `hello` response. `max_frame_bytes` also bounds every
    /// outbound frame and the inbound frames after `hello` succeeds.
    pub limits: Limits,
    pub timeouts: Timeouts,
    /// Bytes of text frames queued for a connection and not yet taken by
    /// its writer. A frame sent while the queue holds this much or more,
    /// the frame the writer takes next left out, marks the connection a
    /// slow consumer.
    pub outbound_queue_bytes: u64,
    /// Stack size of the threads a connection spawns.
    pub thread_stack_bytes: usize,
}

impl Settings {
    pub fn new(limits: &config::Limits) -> Self {
        Self {
            limits: Limits {
                max_frame_bytes: limits.max_frame_bytes,
                max_outstanding_requests: limits.max_outstanding_requests,
                max_queued_inputs: limits.max_queued_inputs,
            },
            timeouts: Timeouts::default(),
            outbound_queue_bytes: limits.outbound_queue_bytes,
            thread_stack_bytes: usize::try_from(limits.thread_stack_bytes).unwrap_or(usize::MAX),
        }
    }
}

/// What a connection hands to its handler, in this order: `Ready` at most
/// once, then any number of `Request`s, then `Closed` exactly once. A
/// connection whose `hello` never succeeds delivers `Closed` alone.
#[derive(Debug)]
pub enum Inbound {
    /// `hello` succeeded and its response is queued ahead of anything sent
    /// through `outbound`.
    Ready { hello: Hello, outbound: Outbound },
    /// A request other than `hello`, with an id of 1 to 64 bytes. The
    /// session layer answers it.
    Request(ReqFrame),
    /// No more requests will arrive.
    Closed,
}

#[derive(Debug)]
enum Out {
    Text(Arc<String>),
    Ping,
    /// A pong is pending; its payload is in the connection's pong slot.
    Pong,
    /// A close frame with an empty reason; without a code its payload is
    /// empty.
    Close(Option<CloseCode>),
    /// The reading side is done; stop writing.
    Done,
    /// The connection became a slow consumer; wakes the writer.
    Slow,
    /// TLS records made by the reading side wait to be written.
    Flush,
}

/// The text frames a connection's writer has not taken yet.
#[derive(Debug, Default)]
struct Backlog {
    /// The size of each, oldest first: the writer takes the front one next.
    frames: VecDeque<u64>,
    bytes: u64,
    /// A frame arrived with the backlog at the cap: the connection takes
    /// no further frames and its writer discards what is queued.
    slow: bool,
}

/// The backlog a connection's sending handles and its writer share.
#[derive(Debug)]
struct Queue {
    cap: u64,
    backlog: Mutex<Backlog>,
}

impl Queue {
    fn lock(&self) -> std::sync::MutexGuard<'_, Backlog> {
        self.backlog.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn is_slow(&self) -> bool {
        self.lock().slow
    }

    /// The writer took the oldest text frame off the queue.
    fn taken(&self) {
        let mut backlog = self.lock();
        if let Some(bytes) = backlog.frames.pop_front() {
            backlog.bytes = backlog.bytes.saturating_sub(bytes);
        }
    }
}

/// Sends frames to one connection, in the order they are queued.
#[derive(Debug, Clone)]
pub struct Outbound {
    tx: Sender<Out>,
    max_frame_bytes: u64,
    queue: Arc<Queue>,
}

impl Outbound {
    fn new(settings: &Settings) -> (Self, Receiver<Out>) {
        let (tx, rx) = mpsc::channel();
        (
            Self {
                tx,
                max_frame_bytes: settings.limits.max_frame_bytes,
                queue: Arc::new(Queue {
                    cap: settings.outbound_queue_bytes,
                    backlog: Mutex::new(Backlog::default()),
                }),
            },
            rx,
        )
    }

    /// Queues one frame. A frame that arrives while the frames queued
    /// before it and not yet written, the one the writer takes next left
    /// out, hold `outbound_queue_bytes` or more is refused with
    /// [`SendError::SlowConsumer`], and so is every frame after it: a
    /// WebSocket closes with 1008 without writing what was queued, and
    /// stdio stops writing.
    pub fn send(&self, frame: &Frame) -> Result<(), SendError> {
        let frame = Encoded::new(frame).map_err(SendError::Encode)?;
        Ok(self.send_encoded(&frame)?)
    }

    /// Queues a frame serialized once for several connections, under the
    /// rules of [`Outbound::send`].
    pub fn send_encoded(&self, frame: &Encoded) -> Result<(), QueueError> {
        let len = frame.0.len();
        let bytes = len as u64;
        if bytes > self.max_frame_bytes {
            return Err(QueueError::TooLarge { bytes: len });
        }
        let mut backlog = self.queue.lock();
        if backlog.slow {
            return Err(QueueError::SlowConsumer);
        }
        let head = backlog.frames.front().copied().unwrap_or(0);
        if backlog.bytes.saturating_sub(head) >= self.queue.cap {
            backlog.slow = true;
            let _ = self.push(Out::Slow);
            return Err(QueueError::SlowConsumer);
        }
        // Queued under the lock, so the sizes stay in the writer's order.
        self.push(Out::Text(Arc::clone(&frame.0)))?;
        backlog.frames.push_back(bytes);
        backlog.bytes += bytes;
        Ok(())
    }

    /// Whether the connection stopped taking frames because its peer did
    /// not read them fast enough.
    pub fn is_slow(&self) -> bool {
        self.queue.is_slow()
    }

    /// Closes the connection after the frames already queued: WebSocket
    /// with 1000, stdio by no longer writing.
    pub fn close(&self) {
        let _ = self.push(Out::Close(Some(CloseCode::NORMAL)));
    }

    fn push(&self, out: Out) -> Result<(), QueueError> {
        self.tx.send(out).map_err(|_| QueueError::Closed)
    }
}

/// A frame serialized once; queuing it on a connection shares the text.
#[derive(Debug, Clone)]
pub struct Encoded(Arc<String>);

impl Encoded {
    pub fn new(frame: &impl Serialize) -> Result<Self, serde_json::Error> {
        serde_json::to_string(frame).map(Self::from_string)
    }

    /// A frame already serialized as one JSON object.
    pub fn from_string(text: String) -> Self {
        Self(Arc::new(text))
    }

    /// The serialized frame.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Why an encoded frame was not queued.
#[derive(Debug)]
pub enum QueueError {
    /// The frame is over `max_frame_bytes`; nothing was sent.
    TooLarge { bytes: usize },
    /// The connection stopped writing.
    Closed,
    /// The peer did not read fast enough; the connection takes no further
    /// frames.
    SlowConsumer,
}

impl fmt::Display for QueueError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooLarge { bytes } => write!(f, "frame of {bytes} bytes is over max_frame_bytes"),
            Self::Closed => f.write_str("connection is closed"),
            Self::SlowConsumer => f.write_str("slow consumer"),
        }
    }
}

impl std::error::Error for QueueError {}

#[derive(Debug)]
pub enum SendError {
    /// The encoded frame is over `max_frame_bytes`; nothing was sent.
    TooLarge {
        bytes: usize,
    },
    /// The connection stopped writing.
    Closed,
    /// The peer did not read fast enough; the connection takes no further
    /// frames.
    SlowConsumer,
    Encode(serde_json::Error),
}

impl From<QueueError> for SendError {
    fn from(e: QueueError) -> Self {
        match e {
            QueueError::TooLarge { bytes } => Self::TooLarge { bytes },
            QueueError::Closed => Self::Closed,
            QueueError::SlowConsumer => Self::SlowConsumer,
        }
    }
}

impl fmt::Display for SendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooLarge { bytes } => write!(f, "frame of {bytes} bytes is over max_frame_bytes"),
            Self::Closed => f.write_str("connection is closed"),
            Self::SlowConsumer => f.write_str("slow consumer"),
            Self::Encode(e) => write!(f, "cannot encode frame: {e}"),
        }
    }
}

impl std::error::Error for SendError {}

/// Sends a verdict's response and hands requests to `handler`. A refusal's
/// response is returned unsent, for the transport to deal with.
fn deliver(
    verdict: Verdict,
    outbound: &Outbound,
    handler: &mut impl FnMut(Inbound),
) -> Option<ResFrame> {
    match verdict {
        Verdict::Reply(res) => {
            let _ = outbound.send(&Frame::Res(res));
        }
        Verdict::Refuse(res) => return Some(res),
        Verdict::Ready(hello, res) => {
            let _ = outbound.send(&Frame::Res(res));
            handler(Inbound::Ready {
                hello,
                outbound: outbound.clone(),
            });
        }
        Verdict::Forward(req) => handler(Inbound::Request(req)),
        Verdict::Skip => {}
    }
    None
}

fn spawn(
    name: &str,
    stack: usize,
    f: impl FnOnce() + Send + 'static,
) -> io::Result<JoinHandle<()>> {
    thread::Builder::new()
        .name(name.to_owned())
        .stack_size(stack)
        .spawn(f)
}
