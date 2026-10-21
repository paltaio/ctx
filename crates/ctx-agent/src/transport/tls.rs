//! TLS for the connect-out link: the handshake's connection split into a
//! read half and a write half that run on different threads.
//!
//! Only the writer thread writes to the socket, so TLS records go out in
//! the order they were made. Records the read half produces, such as an
//! answer to a key update, wake the writer with [`Out::Flush`].

use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use rustls::ClientConnection;

use super::Out;
use super::conn::Timed;

/// Raw bytes read from the socket at a time.
const CHUNK: usize = 8192;

type Shared = Arc<Mutex<ClientConnection>>;

fn lock(conn: &Shared) -> MutexGuard<'_, ClientConnection> {
    conn.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Splits a connection whose handshake is done into its two halves.
pub(super) fn split(conn: ClientConnection, input: Timed, socket: TcpStream) -> (Reader, Writer) {
    let conn = Arc::new(Mutex::new(conn));
    (
        Reader {
            conn: Arc::clone(&conn),
            input,
            pending: Vec::new(),
            waker: None,
        },
        Writer {
            conn,
            socket,
            out: Vec::new(),
        },
    )
}

/// The read half: decrypts what `input` reads. The socket is read with the
/// connection unlocked, so the writer is never held up by a read.
pub(super) struct Reader {
    conn: Shared,
    input: Timed,
    /// Bytes read from the socket and not yet handed to TLS.
    pending: Vec<u8>,
    waker: Option<Sender<Out>>,
}

impl Reader {
    pub(super) fn get_mut(&mut self) -> &mut Timed {
        &mut self.input
    }

    /// Records the read half produces are sent by waking the writer
    /// through `waker`.
    pub(super) fn wake_with(&mut self, waker: Sender<Out>) {
        self.waker = Some(waker);
    }
}

impl Read for Reader {
    /// Returns 0 at a `close_notify` and when the socket ends.
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        loop {
            {
                let mut conn = lock(&self.conn);
                match conn.reader().read(buf) {
                    Ok(n) => return Ok(n),
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
                    Err(e) => return Err(e),
                }
                if !self.pending.is_empty() {
                    let mut rest = self.pending.as_slice();
                    let taken = conn.read_tls(&mut rest)?;
                    self.pending.drain(..taken);
                    let processed = conn.process_new_packets();
                    if conn.wants_write()
                        && let Some(waker) = &self.waker
                    {
                        let _ = waker.send(Out::Flush);
                    }
                    processed.map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                    if taken > 0 {
                        continue;
                    }
                    if !self.pending.is_empty() {
                        return Err(io::Error::other(
                            "rustls took none of the buffered TLS bytes",
                        ));
                    }
                }
            }
            let start = self.pending.len();
            self.pending.resize(start + CHUNK, 0);
            let n = match self.input.read(&mut self.pending[start..]) {
                Ok(n) => n,
                Err(e) => {
                    self.pending.truncate(start);
                    return Err(e);
                }
            };
            self.pending.truncate(start + n);
            if n == 0 {
                return Ok(0);
            }
        }
    }
}

/// The write half: encrypts under the lock and writes the records with
/// the connection unlocked.
pub(super) struct Writer {
    conn: Shared,
    socket: TcpStream,
    /// Records taken off the connection and not yet written.
    out: Vec<u8>,
}

impl Writer {
    pub(super) fn socket(&self) -> &TcpStream {
        &self.socket
    }

    /// Sends `close_notify`.
    pub(super) fn close_notify(&mut self) -> io::Result<()> {
        {
            let mut conn = lock(&self.conn);
            conn.send_close_notify();
            take_records(&mut conn, &mut self.out)?;
        }
        self.send()
    }

    fn send(&mut self) -> io::Result<()> {
        let sent = (&self.socket).write_all(&self.out);
        self.out.clear();
        sent
    }
}

fn take_records(conn: &mut ClientConnection, out: &mut Vec<u8>) -> io::Result<()> {
    while conn.wants_write() {
        conn.write_tls(out)?;
    }
    Ok(())
}

impl Write for Writer {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = {
            let mut conn = lock(&self.conn);
            let n = conn.writer().write(buf)?;
            take_records(&mut conn, &mut self.out)?;
            n
        };
        self.send()?;
        Ok(n)
    }

    /// Also sends the records the read half produced.
    fn flush(&mut self) -> io::Result<()> {
        take_records(&mut lock(&self.conn), &mut self.out)?;
        self.send()
    }
}
