//! The supervisor: it owns the client connections, the session index, the
//! worker processes and the run queue.
//!
//! One thread, the hub, holds all of that state. Connection threads, the
//! threads that read each worker's stdout, the listener and the signal
//! thread only send messages to it; timers live in the hub's own loop.

mod accept;
mod conn;
mod connect;
mod end;
mod hub;
mod listen;
mod recovery;
mod route;
mod rows;
mod signals;
mod wake;
mod workers;

use std::fmt;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::AtomicU32;
use std::sync::{Arc, Mutex, PoisonError};

use crate::config::{ConfigFile, Live, Start};
use crate::log::Level;
use crate::protocol::{ErrorCode, ErrorReason, Frame, ReqFrame, WireError};
use crate::store::StoreError;
use crate::token::Token;
use crate::transport::Outbound;

/// What a supervisor starts with, read and checked by the command line.
#[derive(Debug)]
pub struct Options {
    pub mode: Mode,
    pub config: ConfigFile,
    /// The start settings, command-line overrides applied.
    pub start: Start,
    /// The reload settings as read at start.
    pub live: Live,
    /// Absolute.
    pub state_dir: PathBuf,
    /// Passed to every worker.
    pub log_level: Level,
}

#[derive(Debug)]
pub enum Mode {
    /// The listener is on when the token is present; the connect-out link
    /// runs when `connect` is.
    Serve {
        token: Option<Token>,
        connect: Option<ConnectOut>,
    },
    Stdio,
}

/// The identity the connect-out link presents, settled at start.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConnectOut {
    /// `connect.id`, else the hostname.
    pub id: String,
    pub hostname: String,
}

/// Runs a supervisor until it stops, and returns the process exit code.
pub fn run(options: Options) -> ExitCode {
    match hub::Hub::start(options) {
        Ok(hub) => hub.serve(),
        Err(code) => code,
    }
}

/// A client connection: the stdio pair, or one listener connection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct ConnId(u64);

/// One worker process, counted from 1 for the life of the supervisor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct WorkerId(u64);

impl fmt::Display for ConnId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl fmt::Display for WorkerId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// The stdio connection's id; listener and connect-out connections count
/// up from 1.
const STDIO_CONN: ConnId = ConnId(0);
/// Requests a worker sends are answered as if from a connection whose id
/// is its worker id with this bit set.
const WORKER_CONNS: u64 = 1 << 63;

/// The connection a worker's requests are answered on.
fn worker_conn(wid: WorkerId) -> ConnId {
    ConnId(WORKER_CONNS | wid.0)
}

fn is_worker_conn(conn: ConnId) -> bool {
    conn.0 & WORKER_CONNS != 0
}

/// Hands out the ids of listener and connect-out connections.
#[derive(Debug, Default)]
struct ConnIds(Mutex<u64>);

impl ConnIds {
    fn next(&self) -> ConnId {
        let mut last = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        *last += 1;
        ConnId(*last)
    }
}

/// A `u32` limit as a count to compare against.
fn cap(limit: u32) -> usize {
    usize::try_from(limit).unwrap_or(usize::MAX)
}

/// A count as the `u32` the wire carries.
fn count(n: usize) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}

/// What the other threads send the hub.
#[derive(Debug)]
enum Msg {
    /// A connection's `hello` succeeded.
    Ready {
        conn: ConnId,
        deltas: bool,
        outbound: Outbound,
        /// Requests read from the connection and not yet answered.
        outstanding: Arc<AtomicU32>,
    },
    Request {
        conn: ConnId,
        req: ReqFrame,
    },
    Closed {
        conn: ConnId,
    },
    /// A frame a worker wrote.
    Worker {
        worker: WorkerId,
        frame: Frame,
    },
    /// A worker's stdout ended.
    WorkerEof {
        worker: WorkerId,
    },
    /// SIGTERM or SIGINT.
    Signal,
}

fn wire(code: ErrorCode, reason: Option<ErrorReason>, message: impl Into<String>) -> WireError {
    WireError {
        code,
        message: message.into(),
        reason,
    }
}

fn invalid(message: impl Into<String>) -> WireError {
    wire(ErrorCode::Invalid, None, message)
}

fn internal_error(message: impl Into<String>) -> WireError {
    wire(ErrorCode::Internal, None, message)
}

fn not_found(sid: &str) -> WireError {
    wire(ErrorCode::NotFound, None, format!("no session {sid}"))
}

fn conflict(reason: ErrorReason, message: impl Into<String>) -> WireError {
    wire(ErrorCode::Conflict, Some(reason), message)
}

fn denied(message: impl Into<String>) -> WireError {
    wire(ErrorCode::Denied, None, message)
}

fn at_capacity(message: impl Into<String>) -> WireError {
    wire(ErrorCode::Denied, Some(ErrorReason::AtCapacity), message)
}

/// The session's worker went away before a request reached it.
fn gone() -> WireError {
    internal_error("the session's worker is gone")
}

fn ended(sid: &str) -> WireError {
    conflict(ErrorReason::Ended, format!("session {sid} has ended"))
}

/// Another process holds the session's lock.
fn owned_elsewhere(sid: &str) -> WireError {
    store_error(&StoreError::OwnedElsewhere {
        session: sid.to_owned(),
    })
}

fn store_error(e: &StoreError) -> WireError {
    match e {
        StoreError::OwnedElsewhere { .. } => conflict(ErrorReason::OwnedElsewhere, e.to_string()),
        StoreError::NotFound { .. } | StoreError::Incomplete { .. } => {
            wire(ErrorCode::NotFound, None, e.to_string())
        }
        StoreError::Ended { session } => ended(session),
        StoreError::BadFileName { .. } => invalid(e.to_string()),
        _ => internal_error(e.to_string()),
    }
}
