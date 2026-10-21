//! The WebSocket listener: one thread accepts, one thread serves each
//! connection, and connection slots are counted at the upgrade.

use std::io;
use std::net::{SocketAddr, TcpListener};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::Sender;
use std::thread;
use std::time::Duration;

use super::conn::handler;
use super::{ConnId, Msg};
use crate::log;
use crate::token::Token;
use crate::transport::{ServeError, Settings, serve_ws};

/// Pause after a failed accept, so a full file table does not spin.
const ACCEPT_BACKOFF: Duration = Duration::from_millis(50);

#[derive(Debug)]
pub(super) struct Listener {
    pub(super) addr: SocketAddr,
    pub(super) token: Token,
    pub(super) settings: Settings,
    /// Listener connections admitted at once.
    pub(super) limit: u32,
    pub(super) max_outstanding: u32,
    pub(super) stack: usize,
    /// Cleared when the supervisor stops; new connections are then closed
    /// at once.
    pub(super) accepting: Arc<AtomicBool>,
}

/// Binds the address and starts the accept thread. The bound address is
/// logged.
pub(super) fn start(listener: Listener, tx: Sender<Msg>) -> io::Result<()> {
    let socket = TcpListener::bind(listener.addr)?;
    log::info(format_args!("listening on {}", socket.local_addr()?));
    let stack = listener.stack;
    thread::Builder::new()
        .name("ws-accept".to_owned())
        .stack_size(stack)
        .spawn(move || accept(&socket, listener, &tx))?;
    Ok(())
}

fn accept(socket: &TcpListener, listener: Listener, tx: &Sender<Msg>) {
    let Listener {
        token,
        settings,
        limit,
        max_outstanding,
        stack,
        accepting,
        ..
    } = listener;
    let token = Arc::new(token);
    let open = Arc::new(AtomicU32::new(0));
    let mut next: u64 = 0;
    for stream in socket.incoming() {
        let stream = match stream {
            Ok(stream) => stream,
            Err(e) => {
                log::warn(format_args!("accept: {e}"));
                thread::sleep(ACCEPT_BACKOFF);
                continue;
            }
        };
        if !accepting.load(Ordering::SeqCst) {
            continue;
        }
        next += 1;
        let conn = ConnId(next);
        let token = Arc::clone(&token);
        let open = Arc::clone(&open);
        let tx = tx.clone();
        let spawned = thread::Builder::new()
            .name(format!("ws-{conn}"))
            .stack_size(stack)
            .spawn(move || {
                let admit = || {
                    open.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| {
                        (n < limit).then_some(n + 1)
                    })
                    .is_ok()
                };
                let handler = handler(conn, tx, max_outstanding, Some(Arc::clone(&open)));
                match serve_ws(stream, &token, &settings, admit, handler) {
                    Ok(()) | Err(ServeError::Rejected(_)) => {}
                    Err(e) => log::debug(format_args!("connection {conn}: {e}")),
                }
            });
        if let Err(e) = spawned {
            log::warn(format_args!("cannot serve a connection: {e}"));
        }
    }
}
