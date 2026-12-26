//! One provider request attempt on a thread of its own. The thread
//! connects, sends the request and hands over the response head, every
//! body chunk as read and the end of the body or the failure; it parses
//! nothing. The caller can abandon the attempt at any time by shutting its
//! socket down, which ends a read that would otherwise wait for as long as
//! the provider stays quiet.

use std::fmt;
use std::io::{self, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpStream};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use rustls::pki_types::ServerName;
use rustls::{ClientConnection, HandshakeKind, StreamOwned};
use ureq::config::ConfigBuilder;
use ureq::typestate::AgentScope;
use ureq::unversioned::resolver::DefaultResolver;
use ureq::unversioned::transport::{
    Buffers, ConnectionDetails, Connector, Either, LazyBuffers, NextTimeout, Transport,
    TransportAdapter,
};
use ureq::{Agent, Timeout};

use crate::ClockBehind;
use crate::log;

/// Connecting, TLS included, must finish within this.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
/// The largest body chunk handed over at once.
const CHUNK: usize = 8 << 10;
/// The buffer a request is written from, one TLS record. ureq writes each
/// line of the head whole, so [`run`] raises it for a longer one.
const OUTPUT_BUFFER: usize = 16 << 10;
/// The buffer a response is read into. ureq takes a head of up to 64 KiB,
/// and one byte more tells a longer head from a connection that ended.
const INPUT_BUFFER: usize = (64 << 10) + 1;
/// The part of an error body that is read.
const ERROR_BODY: usize = 64 << 10;

/// A request as it goes on the wire.
#[derive(Clone, PartialEq, Eq)]
pub struct HttpRequest {
    pub url: String,
    /// In order; values may hold secrets.
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl fmt::Debug for HttpRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names: Vec<&str> = self.headers.iter().map(|(name, _)| name.as_str()).collect();
        f.debug_struct("HttpRequest")
            .field("url", &self.url)
            .field("headers", &names)
            .field("body_bytes", &self.body.len())
            .finish()
    }
}

/// The response head: the status and the headers the retry rules read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Head {
    pub status: u16,
    pub content_type: Option<String>,
    pub retry_after: Option<String>,
}

/// What an attempt thread hands over, in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AttemptEvent {
    Head(Head),
    Chunk(Vec<u8>),
    /// The body ended; for an error status, after its first 64 KiB.
    End,
    /// No connection was made, so nothing was sent.
    Unreached(String),
    /// The server's certificate was refused, or sending or reading failed.
    Failed(String),
}

/// The socket of an attempt, as the caller sees it.
#[derive(Debug)]
enum Socket {
    Connecting,
    /// Connected over TCP; `ready` once requests can be sent.
    Open {
        stream: TcpStream,
        ready: bool,
    },
    Abandoned,
}

/// A running attempt. Dropping it leaves the thread running; abandon it
/// first.
#[derive(Debug)]
pub struct Attempt {
    socket: Arc<Mutex<Socket>>,
}

fn lock(socket: &Mutex<Socket>) -> MutexGuard<'_, Socket> {
    socket.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Attempt {
    /// Shuts the socket down in both directions. The thread's read returns
    /// and the thread exits; one still connecting exits once it connects.
    pub fn abandon(&self) {
        let mut socket = lock(&self.socket);
        if let Socket::Open { stream, .. } = &*socket {
            let _ = stream.shutdown(Shutdown::Both);
        }
        *socket = Socket::Abandoned;
    }
}

/// Starts `request` on a thread with a `stack`-byte stack. `deliver` takes
/// each event; when it returns false the thread stops.
pub fn start(
    request: HttpRequest,
    stack: usize,
    deliver: impl FnMut(AttemptEvent) -> bool + Send + 'static,
) -> io::Result<Attempt> {
    let socket = Arc::new(Mutex::new(Socket::Connecting));
    let connector = ProviderConnector {
        socket: Arc::clone(&socket),
        body_len: Some(request.body.len()),
    };
    crate::spawn("provider", stack, move || run(&request, connector, deliver))?;
    Ok(Attempt { socket })
}

/// The agent settings every request shares: no proxy, no redirect
/// followed, and every status handed back as a response.
fn config() -> ConfigBuilder<AgentScope> {
    Agent::config_builder()
        .http_status_as_error(false)
        .proxy(None)
        .max_redirects(0)
        .max_redirects_will_error(false)
        .input_buffer_size(INPUT_BUFFER)
        .output_buffer_size(OUTPUT_BUFFER)
}

/// An agent on the provider connector, with the timeouts `timeouts` sets
/// on the shared settings.
pub(crate) fn agent(
    timeouts: impl FnOnce(ConfigBuilder<AgentScope>) -> ConfigBuilder<AgentScope>,
) -> Agent {
    let connector = ProviderConnector {
        socket: Arc::new(Mutex::new(Socket::Connecting)),
        body_len: None,
    };
    Agent::with_parts(
        timeouts(config()).build(),
        connector,
        DefaultResolver::default(),
    )
}

fn run(
    request: &HttpRequest,
    connector: ProviderConnector,
    mut deliver: impl FnMut(AttemptEvent) -> bool,
) {
    let line = request
        .headers
        .iter()
        .map(|(name, value)| name.len() + value.len());
    let longest = line.max().unwrap_or(0).max(request.url.len());
    let config = config()
        .timeout_connect(Some(CONNECT_TIMEOUT))
        .output_buffer_size(OUTPUT_BUFFER.max(longest + 64))
        .build();
    let socket = Arc::clone(&connector.socket);
    let agent = Agent::with_parts(config, connector, DefaultResolver::default());
    let mut builder = agent.post(&request.url);
    for (name, value) in &request.headers {
        builder = builder.header(name, value);
    }
    let response = match builder.send(&request.body[..]) {
        Ok(response) => response,
        Err(e) => {
            let sent = matches!(*lock(&socket), Socket::Open { ready: true, .. });
            let text = error_text(&e);
            deliver(if sent || refused_certificate(&e) {
                AttemptEvent::Failed(text)
            } else {
                AttemptEvent::Unreached(text)
            });
            return;
        }
    };
    let (parts, body) = response.into_parts();
    let header = |name: &str| {
        parts
            .headers
            .get(name)
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned)
    };
    let status = parts.status.as_u16();
    let head = Head {
        status,
        content_type: header("content-type"),
        retry_after: header("retry-after"),
    };
    if !deliver(AttemptEvent::Head(head)) {
        return;
    }
    let mut left = (status != 200).then_some(ERROR_BODY);
    let mut reader = body.into_reader();
    loop {
        let size = left.map_or(CHUNK, |left| left.min(CHUNK));
        if size == 0 {
            deliver(AttemptEvent::End);
            return;
        }
        let mut chunk = vec![0; size];
        let event = match reader.read(&mut chunk) {
            Ok(0) => AttemptEvent::End,
            Ok(n) => {
                chunk.truncate(n);
                if let Some(left) = &mut left {
                    *left -= n;
                }
                AttemptEvent::Chunk(chunk)
            }
            Err(e) => AttemptEvent::Failed(e.to_string()),
        };
        let last = !matches!(event, AttemptEvent::Chunk(_));
        if !deliver(event) || last {
            return;
        }
    }
}

/// Connects over TCP, keeps a handle on the socket for [`Attempt::abandon`],
/// and runs the TLS handshake on the process's client configuration for
/// `https`.
#[derive(Debug)]
struct ProviderConnector {
    socket: Arc<Mutex<Socket>>,
    body_len: Option<usize>,
}

impl ProviderConnector {
    /// Logs how the connection to `host` went: `how`, then the request
    /// body's length for a provider attempt.
    fn log(&self, host: &str, how: fmt::Arguments<'_>) {
        match self.body_len {
            Some(bytes) => log::debug(format_args!(
                "provider request to {host}: {how}; request body {bytes} bytes"
            )),
            None => log::debug(format_args!("connection to {host}: {how}")),
        }
    }

    fn ready(&self) {
        if let Socket::Open { ready, .. } = &mut *lock(&self.socket) {
            *ready = true;
        }
    }
}

impl Connector for ProviderConnector {
    type Out = Either<TcpTransport, TlsTransport>;

    fn connect(
        &self,
        details: &ConnectionDetails<'_>,
        _: Option<()>,
    ) -> Result<Option<Self::Out>, ureq::Error> {
        let reason = details.timeout.reason;
        let deadline = details
            .timeout
            .not_zero()
            .map(|after| Instant::now() + *after);
        let host = details
            .uri
            .host()
            .unwrap_or_default()
            .trim_start_matches('[')
            .trim_end_matches(']');
        let stream = match tcp(&details.addrs, deadline, reason) {
            Ok(stream) => stream,
            Err(e) => {
                self.log(host, format_args!("cannot connect"));
                return Err(e);
            }
        };
        stream.set_nodelay(true)?;
        {
            let mut socket = lock(&self.socket);
            if matches!(*socket, Socket::Abandoned) {
                let _ = stream.shutdown(Shutdown::Both);
                return Err(io::Error::from(io::ErrorKind::ConnectionAborted).into());
            }
            *socket = Socket::Open {
                stream: stream.try_clone()?,
                ready: false,
            };
        }
        let config = details.config;
        let buffers = || LazyBuffers::new(config.input_buffer_size(), config.output_buffer_size());
        let transport = |stream| TcpTransport {
            stream,
            buffers: buffers(),
            read_timeout: None,
            write_timeout: None,
        };
        if !details.needs_tls() {
            self.log(host, format_args!("no TLS"));
            self.ready();
            return Ok(Some(Either::A(transport(stream))));
        }
        let tls = crate::tls::client_config()?;
        let name = ServerName::try_from(host.to_owned())
            .map_err(|_| ureq::Error::Tls("the host is not a valid TLS server name"))?;
        let mut conn = ClientConnection::new(tls, name)?;
        let started = Instant::now();
        let handshake = conn.complete_io(&mut Bounded {
            stream: &stream,
            deadline,
        });
        let ms = started.elapsed().as_millis();
        if handshake.is_ok() {
            let kind = handshake_name(conn.handshake_kind());
            self.log(host, format_args!("TLS handshake {kind}, {ms} ms"));
        } else {
            self.log(host, format_args!("TLS handshake failed after {ms} ms"));
        }
        // The transport starts with no socket timeouts and sets them only
        // when a read or write asks for different ones.
        stream.set_read_timeout(None)?;
        stream.set_write_timeout(None)?;
        handshake.map_err(|e| handshake_error(e, reason))?;
        self.ready();
        Ok(Some(Either::B(TlsTransport {
            buffers: buffers(),
            stream: StreamOwned {
                conn,
                sock: TransportAdapter::new(transport(stream).boxed()),
            },
        })))
    }
}

fn handshake_name(kind: Option<HandshakeKind>) -> &'static str {
    match kind {
        Some(HandshakeKind::Full) => "full",
        Some(HandshakeKind::FullWithHelloRetryRequest) => "full after a retry request",
        Some(HandshakeKind::Resumed) => "resumed",
        None => "unknown",
    }
}

/// The least time one address gets to connect.
const MIN_SHARE: Duration = Duration::from_millis(10);

/// The part of `left` an address gets to connect: half of it, all of it
/// for the last address.
fn share(left: Duration, last: bool) -> Duration {
    if last {
        left
    } else {
        (left / 2).max(MIN_SHARE).min(left)
    }
}

/// Connects to `addrs` in order until one answers, each address with its
/// share of the time left before `deadline`.
fn tcp(
    addrs: &[SocketAddr],
    deadline: Option<Instant>,
    reason: Timeout,
) -> Result<TcpStream, ureq::Error> {
    let mut last = None;
    for (i, addr) in addrs.iter().enumerate() {
        let connected = match deadline {
            Some(deadline) => {
                let left = deadline.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    return Err(ureq::Error::Timeout(reason));
                }
                TcpStream::connect_timeout(addr, share(left, i + 1 == addrs.len()))
            }
            None => TcpStream::connect(addr),
        };
        match connected {
            Ok(stream) => return Ok(stream),
            Err(e) => last = Some(e),
        }
    }
    match last {
        Some(e) => Err(timed(e, reason)),
        None => Err(io::Error::new(io::ErrorKind::NotFound, "the host has no address").into()),
    }
}

/// The socket of a TLS handshake, every read and write bounded by what is
/// left before `deadline`.
struct Bounded<'a> {
    stream: &'a TcpStream,
    deadline: Option<Instant>,
}

impl Bounded<'_> {
    fn arm(&self, apply: fn(&TcpStream, Option<Duration>) -> io::Result<()>) -> io::Result<()> {
        let Some(deadline) = self.deadline else {
            return Ok(());
        };
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(io::ErrorKind::TimedOut.into());
        }
        apply(self.stream, Some(left))
    }
}

impl Read for Bounded<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.arm(TcpStream::set_read_timeout)?;
        self.stream.read(buf)
    }
}

impl Write for Bounded<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.arm(TcpStream::set_write_timeout)?;
        self.stream.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.stream.flush()
    }
}

/// A TCP connection with the socket timeouts of each read and write.
struct TcpTransport {
    stream: TcpStream,
    buffers: LazyBuffers,
    read_timeout: Option<Duration>,
    write_timeout: Option<Duration>,
}

impl fmt::Debug for TcpTransport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TcpTransport")
            .field("peer", &self.stream.peer_addr().ok())
            .finish_non_exhaustive()
    }
}

/// Sets a socket timeout when it changed.
fn update(
    stream: &TcpStream,
    timeout: NextTimeout,
    set: &mut Option<Duration>,
    apply: fn(&TcpStream, Option<Duration>) -> io::Result<()>,
) -> io::Result<()> {
    let wanted = timeout.not_zero().map(|after| *after);
    if wanted != *set {
        apply(stream, wanted)?;
        *set = wanted;
    }
    Ok(())
}

/// A failed handshake: rustls reports its own errors inside an
/// `InvalidData` I/O error.
fn handshake_error(e: io::Error, reason: Timeout) -> ureq::Error {
    let clock = e
        .get_ref()
        .and_then(|inner| inner.downcast_ref::<rustls::Error>())
        .and_then(ClockBehind::of);
    match clock {
        Some(clock) => ureq::Error::Other(Box::new(clock)),
        None => timed(e, reason),
    }
}

/// The text of a failed request. A certificate that is not valid yet by
/// the system clock reads as [`ClockBehind`] alone.
pub(crate) fn error_text(e: &ureq::Error) -> String {
    if let ureq::Error::Other(inner) = e
        && let Some(clock) = inner.downcast_ref::<ClockBehind>()
    {
        return clock.to_string();
    }
    e.to_string()
}

/// Whether the handshake failed on the server's certificate, the clock
/// aside: trying again does not help.
fn refused_certificate(e: &ureq::Error) -> bool {
    matches!(e, ureq::Error::Io(e) if matches!(
        e.get_ref().and_then(|inner| inner.downcast_ref()),
        Some(rustls::Error::InvalidCertificate(_))
    ))
}

/// A socket timeout surfaces as `WouldBlock` or `TimedOut`.
fn timed(e: io::Error, reason: Timeout) -> ureq::Error {
    match e.kind() {
        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut => ureq::Error::Timeout(reason),
        _ => e.into(),
    }
}

impl Transport for TcpTransport {
    fn buffers(&mut self) -> &mut dyn Buffers {
        &mut self.buffers
    }

    fn transmit_output(&mut self, amount: usize, timeout: NextTimeout) -> Result<(), ureq::Error> {
        update(
            &self.stream,
            timeout,
            &mut self.write_timeout,
            TcpStream::set_write_timeout,
        )?;
        let output = &self.buffers.output()[..amount];
        self.stream
            .write_all(output)
            .map_err(|e| timed(e, timeout.reason))
    }

    fn await_input(&mut self, timeout: NextTimeout) -> Result<bool, ureq::Error> {
        update(
            &self.stream,
            timeout,
            &mut self.read_timeout,
            TcpStream::set_read_timeout,
        )?;
        let input = self.buffers.input_append_buf();
        let amount = self
            .stream
            .read(input)
            .map_err(|e| timed(e, timeout.reason))?;
        self.buffers.input_appended(amount);
        Ok(amount > 0)
    }

    /// Every attempt has its own connection, which is never reused.
    fn is_open(&mut self) -> bool {
        false
    }
}

/// A TLS connection over the TCP transport.
struct TlsTransport {
    buffers: LazyBuffers,
    stream: StreamOwned<ClientConnection, TransportAdapter>,
}

impl fmt::Debug for TlsTransport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TlsTransport").finish_non_exhaustive()
    }
}

impl Transport for TlsTransport {
    fn buffers(&mut self) -> &mut dyn Buffers {
        &mut self.buffers
    }

    fn transmit_output(&mut self, amount: usize, timeout: NextTimeout) -> Result<(), ureq::Error> {
        self.stream.get_mut().set_timeout(timeout);
        let output = &self.buffers.output()[..amount];
        self.stream.write_all(output)?;
        Ok(())
    }

    fn await_input(&mut self, timeout: NextTimeout) -> Result<bool, ureq::Error> {
        self.stream.get_mut().set_timeout(timeout);
        let input = self.buffers.input_append_buf();
        let amount = self.stream.read(input)?;
        self.buffers.input_appended(amount);
        Ok(amount > 0)
    }

    /// Every attempt has its own connection, which is never reused.
    fn is_open(&mut self) -> bool {
        false
    }

    fn is_tls(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;
    use std::net::TcpListener;

    use super::*;

    #[test]
    fn a_not_yet_valid_certificate_names_the_clock() {
        let rustls = |e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                rustls::Error::InvalidCertificate(e),
            )
        };
        let e = handshake_error(
            rustls(rustls::CertificateError::NotValidYet),
            Timeout::Connect,
        );
        let ureq::Error::Other(inner) = &e else {
            unreachable!("expected the clock error, got {e:?}");
        };
        let clock = inner
            .downcast_ref::<ClockBehind>()
            .expect("the clock error");
        assert_eq!(error_text(&e), clock.to_string());
        assert!(!refused_certificate(&e));
        let e = handshake_error(rustls(rustls::CertificateError::Expired), Timeout::Connect);
        assert_matches!(e, ureq::Error::Io(_));
        assert!(refused_certificate(&e));
        let e = handshake_error(io::ErrorKind::TimedOut.into(), Timeout::Connect);
        assert_matches!(e, ureq::Error::Timeout(Timeout::Connect));
    }

    /// The events of one request with `header` to a server that sends
    /// `response`, and what the server read of the request head.
    fn exchange(header: &str, response: String) -> (Vec<AttemptEvent>, usize) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("local address");
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept");
            let mut head = Vec::new();
            let mut buf = [0; 4096];
            while !head.windows(4).any(|w| w == b"\r\n\r\n") {
                match stream.read(&mut buf) {
                    Ok(n) if n > 0 => head.extend_from_slice(&buf[..n]),
                    _ => return head.len(),
                }
            }
            let _ = stream.write_all(response.as_bytes());
            head.len()
        });
        let request = HttpRequest {
            url: format!("http://{addr}/"),
            headers: vec![("x-api-key".to_owned(), header.to_owned())],
            body: Vec::new(),
        };
        let (tx, rx) = std::sync::mpsc::channel();
        start(request, 256 << 10, move |event| tx.send(event).is_ok()).expect("start");
        (rx.iter().collect(), server.join().expect("server"))
    }

    #[test]
    fn a_header_longer_than_the_output_buffer_is_sent_whole() {
        for len in [OUTPUT_BUFFER - 64, OUTPUT_BUFFER, 60_000] {
            let ok = "HTTP/1.1 200 OK\r\ncontent-length: 0\r\n\r\n";
            let (events, read) = exchange(&"k".repeat(len), ok.to_owned());
            assert_matches!(events[..], [AttemptEvent::Head(_), AttemptEvent::End]);
            assert!(read > len, "{read} of {len}");
        }
    }

    #[test]
    fn a_response_head_over_the_limit_is_named() {
        let long = format!("HTTP/1.1 200 OK\r\nx: {}\r\n\r\n", "v".repeat(70_000));
        let (events, _) = exchange("k", long);
        let [AttemptEvent::Failed(text)] = &events[..] else {
            unreachable!("expected one failure, got {} events", events.len());
        };
        assert!(text.contains("header is too big"), "{text}");
    }

    #[test]
    fn each_address_but_the_last_gets_half_of_what_is_left() {
        let ms = Duration::from_millis;
        assert_eq!(share(ms(15_000), false), ms(7_500));
        assert_eq!(share(ms(7_500), true), ms(7_500));
        assert_eq!(share(ms(15), false), ms(10));
        assert_eq!(share(ms(4), false), ms(4));
    }

    /// A listener whose accept queue is full: the kernel drops the SYN of
    /// every further connect, which then times out.
    fn full_listener() -> (TcpListener, Vec<TcpStream>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("local address");
        let mut held = Vec::new();
        loop {
            match TcpStream::connect_timeout(&addr, Duration::from_millis(500)) {
                Ok(stream) => held.push(stream),
                Err(e) if e.kind() == io::ErrorKind::TimedOut => return (listener, held),
                Err(e) => unreachable!("connecting to the listener failed: {e}"),
            }
            assert!(held.len() < 8192, "the accept queue never filled");
        }
    }

    #[test]
    fn an_address_that_times_out_leaves_the_rest_of_the_budget_to_the_next() {
        let (full, _held) = full_listener();
        let open = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addrs = [
            full.local_addr().expect("local address"),
            open.local_addr().expect("local address"),
        ];
        let start = Instant::now();
        let stream = tcp(
            &addrs,
            Some(start + Duration::from_secs(2)),
            Timeout::Connect,
        )
        .expect("the second address answers");
        let elapsed = start.elapsed();
        assert_eq!(stream.peer_addr().expect("peer"), addrs[1]);
        assert!(elapsed >= Duration::from_millis(900), "{elapsed:?}");
        assert!(elapsed < Duration::from_secs(2), "{elapsed:?}");
    }

    #[test]
    fn a_budget_spent_on_addresses_that_time_out_is_a_connect_timeout() {
        let (full, _held) = full_listener();
        let addr = full.local_addr().expect("local address");
        let start = Instant::now();
        let failed = tcp(
            &[addr, addr],
            Some(start + Duration::from_millis(300)),
            Timeout::Connect,
        );
        assert_matches!(failed, Err(ureq::Error::Timeout(Timeout::Connect)));
        assert!(start.elapsed() < Duration::from_secs(1));
    }
}
