//! TLS for the connect-out link: the client configuration and its roots,
//! the handshake, and a connection split into a read half and a write half
//! that run on different threads.
//!
//! Only the writer thread writes to the socket, so TLS records go out in
//! the order they were made. Records the read half produces, such as an
//! answer to a key update, wake the writer with [`Out::Flush`].

use std::fs;
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use rustls::pki_types::CertificateDer;
use rustls::pki_types::pem::PemObject;
use rustls::{ClientConfig, ClientConnection, RootCertStore};

use super::Out;
use super::conn::Timed;
use crate::log;

/// Read when `SSL_CERT_FILE` is unset or unreadable.
const SYSTEM_BUNDLE: &str = "/etc/ssl/certs/ca-certificates.crt";

/// Raw bytes read from the socket at a time.
const CHUNK: usize = 8192;

/// A client configuration on the ring provider, trusting the roots of
/// [`roots`].
pub(super) fn client_config() -> Result<Arc<ClientConfig>, rustls::Error> {
    let file = std::env::var_os("SSL_CERT_FILE").map(PathBuf::from);
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let config = ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()?
        .with_root_certificates(roots(file.as_deref(), Path::new(SYSTEM_BUNDLE)))
        .with_no_client_auth();
    Ok(Arc::new(config))
}

/// The first source that is readable and holds at least one certificate:
/// `file` (`SSL_CERT_FILE`), then `system`, then the roots built into the
/// binary. Without built-in roots the store is empty and every handshake
/// fails. The source used is logged.
fn roots(file: Option<&Path>, system: &Path) -> RootCertStore {
    if let Some(file) = file {
        match bundle(file) {
            Ok(store) => return store,
            Err(problem) => log::warn(format_args!(
                "SSL_CERT_FILE {}: {problem}; trying {}",
                file.display(),
                system.display()
            )),
        }
    }
    if let Ok(store) = bundle(system) {
        return store;
    }
    embedded_roots()
}

/// The certificates of a PEM file, when it has any.
fn bundle(path: &Path) -> Result<RootCertStore, String> {
    let pem = fs::read(path).map_err(|e| format!("cannot read it: {e}"))?;
    let mut store = RootCertStore::empty();
    let (added, _) = store
        .add_parsable_certificates(CertificateDer::pem_slice_iter(&pem).filter_map(Result::ok));
    if added == 0 {
        return Err("it holds no certificate".to_owned());
    }
    log::info(format_args!(
        "TLS roots: {}, certificates: {added}",
        path.display()
    ));
    Ok(store)
}

#[cfg(feature = "embedded-roots")]
fn embedded_roots() -> RootCertStore {
    log::info("TLS roots: built-in roots");
    RootCertStore {
        roots: webpki_roots::TLS_SERVER_ROOTS.to_vec(),
    }
}

#[cfg(not(feature = "embedded-roots"))]
fn embedded_roots() -> RootCertStore {
    log::warn("TLS roots: none found; every wss connection will fail");
    RootCertStore::empty()
}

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

#[cfg(test)]
mod tests {
    use super::*;

    fn ca() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/test-ca.pem")
    }

    #[test]
    fn the_first_bundle_with_a_certificate_is_used() {
        let dir = tempfile::tempdir().expect("temp dir");
        let empty = dir.path().join("empty.pem");
        fs::write(&empty, "not a certificate").expect("write");
        let missing = dir.path().join("missing.pem");
        assert_eq!(roots(Some(&ca()), &missing).len(), 1);
        assert_eq!(roots(Some(&empty), &ca()).len(), 1);
        assert_eq!(roots(Some(&missing), &ca()).len(), 1);
        assert_eq!(roots(None, &ca()).len(), 1);
        assert_eq!(roots(Some(&empty), &missing).len(), embedded_roots().len());
    }

    #[cfg(feature = "embedded-roots")]
    #[test]
    fn the_built_in_roots_come_last() {
        assert!(embedded_roots().len() > 100);
    }
}
