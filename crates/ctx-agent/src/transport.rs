//! Client connections: the WebSocket listener, the stdio pair, and the
//! framing and `hello` rules they share.
//!
//! A connection reads on the thread that serves it and writes on a thread
//! of its own. Requests that arrive after a successful `hello` go to a
//! handler; frames go out through an [`Outbound`] handle that any thread may
//! hold.

mod conn;
mod hello;
mod stdio;
pub mod upgrade;
pub mod ws;

#[cfg(test)]
pub(crate) mod tests;

use std::fmt;
use std::io;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, JoinHandle};
use std::time::Duration;

pub use conn::{ServeError, serve_ws};
pub use stdio::serve_stdio;

use crate::config;
use crate::protocol::{Frame, Hello, Limits, ReqFrame, ResFrame};
use hello::Verdict;
use ws::CloseCode;

/// Connection timers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Timeouts {
    /// From accept until the HTTP head is read, and from the upgrade until
    /// the first message arrives.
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
    Text(String),
    Ping,
    /// A pong is pending; its payload is in the connection's pong slot.
    Pong,
    /// A close frame with an empty reason; without a code its payload is
    /// empty.
    Close(Option<CloseCode>),
    /// The reading side is done; stop writing.
    Done,
}

/// Sends frames to one connection, in the order they are queued.
#[derive(Debug, Clone)]
pub struct Outbound {
    tx: Sender<Out>,
    max_frame_bytes: u64,
}

impl Outbound {
    fn new(max_frame_bytes: u64) -> (Self, Receiver<Out>) {
        let (tx, rx) = mpsc::channel();
        (
            Self {
                tx,
                max_frame_bytes,
            },
            rx,
        )
    }

    /// Queues one frame.
    pub fn send(&self, frame: &Frame) -> Result<(), SendError> {
        let text = serde_json::to_string(frame).map_err(SendError::Encode)?;
        if text.len() as u64 > self.max_frame_bytes {
            return Err(SendError::TooLarge { bytes: text.len() });
        }
        self.push(Out::Text(text))
    }

    /// Closes the connection after the frames already queued: WebSocket
    /// with 1000, stdio by no longer writing.
    pub fn close(&self) {
        let _ = self.push(Out::Close(Some(CloseCode::NORMAL)));
    }

    fn push(&self, out: Out) -> Result<(), SendError> {
        self.tx.send(out).map_err(|_| SendError::Closed)
    }
}

#[derive(Debug)]
pub enum SendError {
    /// The encoded frame is over `max_frame_bytes`; nothing was sent.
    TooLarge {
        bytes: usize,
    },
    /// The connection stopped writing.
    Closed,
    Encode(serde_json::Error),
}

impl fmt::Display for SendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooLarge { bytes } => write!(f, "frame of {bytes} bytes is over max_frame_bytes"),
            Self::Closed => f.write_str("connection is closed"),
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
