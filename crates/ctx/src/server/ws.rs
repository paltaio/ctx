//! The WS transport: a TCP listener whose one HTTP endpoint is the GET
//! upgrade at `/ws`, key authentication on the hello frame, and
//! per-message JSON framing in front of the transport-generic connection
//! core. One WS text message carries exactly one JSON frame object - the
//! message boundary replaces the byte transports' newline delimiter, and
//! a trailing newline is tolerated. ctx speaks plain WS only; TLS is a
//! reverse proxy's job.

use std::collections::HashMap;
use std::io;
use std::net::{IpAddr, SocketAddr};
use std::pin::Pin;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::task::{Context, Poll};
use std::time::Duration;

use futures_util::stream::{SplitSink, SplitStream};
use futures_util::{Sink, SinkExt, Stream, StreamExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc;
use tokio::task::JoinSet;
use tokio::time::{Instant, MissedTickBehavior, timeout};
use tokio_tungstenite::WebSocketStream;
use tokio_tungstenite::accept_hdr_async;
use tokio_tungstenite::tungstenite::handshake::server::{
    ErrorResponse, Request as HttpRequest, Response as HttpResponse,
};
use tokio_tungstenite::tungstenite::http::StatusCode;
use tokio_tungstenite::tungstenite::{Bytes, Message};
use tokio_util::sync::PollSender;

use super::{
    AUTH_FAILED, AuthClass, ConnIdentity, FrameItem, SHUTDOWN_GRACE, ServeError, Server, hello_res,
    log_auth_failure,
};
use crate::wire::{ErrorCode, Frame, FramingError, Request, ResFrame};

/// The port a bare-IP bind takes.
const DEFAULT_PORT: u16 = 7433;

/// The WS listener's settings, resolved from the `[remote]` table and
/// the serve flags.
#[derive(Debug, Clone)]
pub struct WsConfig {
    /// The bind address, `ip:port` or a bare IP taking port 7433.
    pub bind: String,
    /// Permits a non-loopback bind.
    pub external: bool,
    /// Take each connection's client address from the last
    /// `X-Forwarded-For` hop instead of the TCP peer.
    pub trust_forwarded: bool,
}

/// The listener's protocol clocks. The defaults are the wire contract;
/// unit tests shrink them.
#[derive(Debug, Clone, Copy)]
struct Timings {
    /// Accept-to-hello deadline: a connection whose hello frame has not
    /// arrived in time is closed without a frame. A throttle hold
    /// delays only the reply and runs after this clock has stopped.
    handshake: Duration,
    /// WS ping cadence.
    ping: Duration,
    /// A connection silent this long is closed.
    idle: Duration,
    /// Deadline for one outbound socket send: a peer that stops
    /// draining parks the send and with it the ping cadence, so a send
    /// still unfinished when this lapses closes the connection.
    write: Duration,
}

impl Default for Timings {
    fn default() -> Self {
        Self {
            handshake: Duration::from_secs(10),
            ping: Duration::from_secs(30),
            idle: Duration::from_secs(90),
            write: Duration::from_secs(90),
        }
    }
}

impl Server {
    /// Binds the WS listener. A non-loopback bind without the external
    /// opt-in refuses to start.
    ///
    /// # Errors
    ///
    /// Returns an error for an unparseable bind address, a non-loopback
    /// bind without the opt-in, or a failed TCP bind - each naming the
    /// address.
    pub async fn bind_ws(&self, config: WsConfig) -> Result<WsListener, ServeError> {
        let addr = parse_bind(&config.bind)?;
        if !addr.ip().is_loopback() && !config.external {
            return Err(ServeError::WsExternal { addr });
        }
        let listener = TcpListener::bind(addr)
            .await
            .map_err(|source| ServeError::WsBind { addr, source })?;
        Ok(WsListener {
            server: self.clone(),
            listener,
            trust_forwarded: config.trust_forwarded,
            timings: Timings::default(),
            throttle: Arc::new(Throttle::default()),
        })
    }
}

/// A bound WS listener, accepting connections once run.
pub struct WsListener {
    server: Server,
    listener: TcpListener,
    trust_forwarded: bool,
    timings: Timings,
    throttle: Arc<Throttle>,
}

impl WsListener {
    /// The bound address.
    ///
    /// # Errors
    ///
    /// Returns an error if the socket cannot report it.
    pub fn local_addr(&self) -> io::Result<SocketAddr> {
        self.listener.local_addr()
    }

    /// Accepts connections until the server shuts down; connections then
    /// get the shutdown grace to finish in-flight writes.
    ///
    /// # Errors
    ///
    /// Returns an error if an accept fails.
    pub async fn run(self) -> Result<(), ServeError> {
        let Self {
            server,
            listener,
            trust_forwarded,
            timings,
            throttle,
        } = self;
        if let Ok(addr) = listener.local_addr() {
            tracing::info!(%addr, "ws listener listening");
        }
        let mut connections = JoinSet::new();
        let result = loop {
            tokio::select! {
                biased;
                () = server.cancel.cancelled() => break Ok(()),
                accepted = listener.accept() => {
                    let (stream, peer) = match accepted {
                        Ok(accepted) => accepted,
                        Err(e) => break Err(ServeError::Accept(e)),
                    };
                    let conn = WsConnection {
                        server: server.clone(),
                        trust_forwarded,
                        timings,
                        throttle: Arc::clone(&throttle),
                    };
                    connections.spawn(conn.serve(stream, peer));
                }
                Some(_) = connections.join_next(), if !connections.is_empty() => {}
            }
        };
        drop(listener);
        let drained = timeout(SHUTDOWN_GRACE, async {
            while connections.join_next().await.is_some() {}
        })
        .await;
        if drained.is_err() {
            connections.abort_all();
            while connections.join_next().await.is_some() {}
        }
        result
    }
}

/// One accepted connection's context.
struct WsConnection {
    server: Server,
    trust_forwarded: bool,
    timings: Timings,
    throttle: Arc<Throttle>,
}

impl WsConnection {
    async fn serve(self, stream: TcpStream, peer: SocketAddr) {
        tracing::debug!(%peer, "ws connection accepted");
        let Some((ws, identity)) = self.handshake(stream, peer).await else {
            tracing::debug!(%peer, "ws connection closed at handshake");
            return;
        };
        let clean = self.bridge(ws, identity).await;
        tracing::debug!(%peer, clean, "ws connection closed");
    }

    /// Upgrades and authenticates one connection: the deadline covers
    /// receipt of the hello frame, the key is verified against the
    /// registry, and every auth failure gets one uniform `denied` then
    /// the close - held by the per-IP throttle once an address keeps
    /// failing.
    #[expect(
        clippy::result_large_err,
        reason = "the upgrade callback's error type is tungstenite's Callback contract"
    )]
    async fn handshake(
        &self,
        stream: TcpStream,
        peer: SocketAddr,
    ) -> Option<(WebSocketStream<TcpStream>, ConnIdentity)> {
        let mut forwarded = None;
        let upgraded = timeout(self.timings.handshake, async {
            let callback = |request: &HttpRequest, response: HttpResponse| {
                if request.uri().path() != "/ws" {
                    let mut refused = ErrorResponse::new(None);
                    *refused.status_mut() = StatusCode::NOT_FOUND;
                    return Err(refused);
                }
                forwarded = forwarded_ip(request);
                Ok(response)
            };
            let mut ws = accept_hdr_async(stream, callback).await.ok()?;
            loop {
                match ws.next().await? {
                    Ok(Message::Text(text)) => return Some((ws, Some(text))),
                    Ok(Message::Binary(_)) => return Some((ws, None)),
                    Ok(_) => {}
                    Err(_) => return None,
                }
            }
        })
        .await;
        // A missed deadline or a failed upgrade closes without a frame.
        let (mut ws, text) = upgraded.ok().flatten()?;
        let Some(text) = text else {
            self.refuse(&mut ws, binary_frame_res()).await;
            return None;
        };
        let req = match serde_json::from_str::<Frame>(&text) {
            Ok(Frame::Req(req)) => req,
            Ok(_) => {
                self.refuse(
                    &mut ws,
                    ResFrame::error("", ErrorCode::Invalid, "first frame must be hello"),
                )
                .await;
                return None;
            }
            Err(_) => {
                self.refuse(
                    &mut ws,
                    ResFrame::error("", ErrorCode::Invalid, "unparseable frame"),
                )
                .await;
                return None;
            }
        };
        let Ok(Request::Hello(hello)) = Request::decode(&req.r#type, &req.data) else {
            self.refuse(
                &mut ws,
                ResFrame::error(req.id, ErrorCode::Invalid, "first frame must be hello"),
            )
            .await;
            return None;
        };
        // The throttle keys on the TCP peer, or the forwarded client
        // address when the operator trusts the proxy in front to set it.
        let ip = match forwarded {
            Some(client) if self.trust_forwarded => client,
            _ => peer.ip(),
        };
        match self.server.authenticate_hello(&hello, false) {
            Ok(identity) => {
                self.throttle.success(ip);
                let res = hello_res(&req.id, &hello);
                if !res.ok {
                    self.refuse(&mut ws, res).await;
                    return None;
                }
                let text = serde_json::to_string(&Frame::Res(res)).ok()?;
                ws.send(Message::text(text)).await.ok()?;
                Some((ws, identity))
            }
            Err(failure) => {
                let failures = self.throttle.failure(ip);
                match hold(failures) {
                    Some(delay) => {
                        log_auth_failure(Some(ip), AuthClass::Throttled, failure.hint.as_deref());
                        tokio::time::sleep(delay).await;
                    }
                    None => log_auth_failure(Some(ip), failure.class, failure.hint.as_deref()),
                }
                self.refuse(
                    &mut ws,
                    ResFrame::error(req.id, ErrorCode::Denied, AUTH_FAILED),
                )
                .await;
                None
            }
        }
    }

    /// Writes one response frame and closes the socket.
    async fn refuse(&self, ws: &mut WebSocketStream<TcpStream>, res: ResFrame) {
        if let Ok(text) = serde_json::to_string(&Frame::Res(res)) {
            let _ = ws.send(Message::text(text)).await;
        }
        let _ = ws.close(None).await;
    }

    /// Runs the connection core over the socket. A channel pair carries
    /// frames between the core and the two socket halves - the read half
    /// owns the idle clock, the write half the ping cadence - so a full
    /// channel in one direction never stalls the other. Any part ending
    /// tears the whole connection down through the channels: the read
    /// half ending starves the core's frame stream, the core ending
    /// drops its sink, and the write half closes the socket once every
    /// outbound sender is gone.
    async fn bridge(&self, ws: WebSocketStream<TcpStream>, identity: ConnIdentity) -> bool {
        let (in_tx, in_rx) = mpsc::channel::<Result<Frame, serde_json::Error>>(64);
        let (out_tx, out_rx) = mpsc::channel::<Message>(64);
        let (ws_tx, ws_rx) = ws.split();
        let serve = {
            let server = self.server.clone();
            let out_tx = out_tx.clone();
            tokio::spawn(async move {
                let mut frames = WsFrames { rx: in_rx };
                let mut sink = WsSink {
                    tx: PollSender::new(out_tx),
                };
                server.serve_frames(&mut frames, &mut sink, identity).await
            })
        };
        let writer = tokio::spawn(write_socket(
            ws_tx,
            out_rx,
            self.timings.ping,
            self.timings.write,
        ));
        read_socket(ws_rx, in_tx, out_tx, self.timings.idle).await;
        let _ = writer.await;
        match serve.await {
            Ok(result) => result.is_ok(),
            Err(_) => false,
        }
    }
}

/// The socket's read half: inbound text messages become frame items for
/// the core, a connection silent past the idle deadline is closed, and
/// the core ending (shutdown, revocation, transport error) ends the
/// read so the connection tears down without waiting on the client.
async fn read_socket(
    mut ws_rx: SplitStream<WebSocketStream<TcpStream>>,
    in_tx: mpsc::Sender<Result<Frame, serde_json::Error>>,
    out_tx: mpsc::Sender<Message>,
    idle: Duration,
) {
    let deadline = tokio::time::sleep(idle);
    tokio::pin!(deadline);
    loop {
        tokio::select! {
            () = in_tx.closed() => return,
            message = ws_rx.next() => {
                deadline.as_mut().reset(Instant::now() + idle);
                match message {
                    Some(Ok(Message::Text(text))) => {
                        if in_tx.send(serde_json::from_str(&text)).await.is_err() {
                            return;
                        }
                    }
                    // Binary frames are protocol errors: one invalid
                    // response with an empty id, then the close.
                    Some(Ok(Message::Binary(_))) => {
                        if let Ok(text) = serde_json::to_string(&Frame::Res(binary_frame_res())) {
                            let _ = out_tx.send(Message::text(text)).await;
                        }
                        return;
                    }
                    Some(Ok(Message::Ping(_) | Message::Pong(_) | Message::Frame(_))) => {}
                    Some(Ok(Message::Close(_)) | Err(_)) | None => return,
                }
            }
            () = &mut deadline => return,
        }
    }
}

/// The socket's write half: frames from the core go out as text
/// messages, pings go out on the cadence, and the socket closes once
/// every outbound sender is gone. Each send runs under the write
/// deadline, so a peer that stops draining tears the connection down
/// instead of parking the pump and the pings with it.
async fn write_socket(
    mut ws_tx: SplitSink<WebSocketStream<TcpStream>, Message>,
    mut out_rx: mpsc::Receiver<Message>,
    ping: Duration,
    write: Duration,
) {
    let mut ticks = tokio::time::interval_at(Instant::now() + ping, ping);
    ticks.set_missed_tick_behavior(MissedTickBehavior::Delay);
    loop {
        let message = tokio::select! {
            item = out_rx.recv() => match item {
                Some(message) => message,
                None => break,
            },
            _ = ticks.tick() => Message::Ping(Bytes::new()),
        };
        match timeout(write, ws_tx.send(message)).await {
            Ok(Ok(())) => {}
            Ok(Err(_)) | Err(_) => return,
        }
    }
    let _ = timeout(write, ws_tx.send(Message::Close(None))).await;
}

fn binary_frame_res() -> ResFrame {
    ResFrame::error("", ErrorCode::Invalid, "binary frames are not supported")
}

/// Resolves the configured bind address: `ip:port`, or a bare IP taking
/// the default port.
fn parse_bind(bind: &str) -> Result<SocketAddr, ServeError> {
    if let Ok(addr) = bind.parse::<SocketAddr>() {
        return Ok(addr);
    }
    if let Ok(ip) = bind.parse::<IpAddr>() {
        return Ok(SocketAddr::new(ip, DEFAULT_PORT));
    }
    Err(ServeError::WsBindAddress {
        bind: bind.to_owned(),
    })
}

/// The client address from the last `X-Forwarded-For` hop: the rightmost
/// entry of the header's last occurrence. Absent or unparseable, the
/// caller falls back to the TCP peer.
fn forwarded_ip(request: &HttpRequest) -> Option<IpAddr> {
    let value = request
        .headers()
        .get_all("x-forwarded-for")
        .iter()
        .next_back()?;
    value.to_str().ok()?.rsplit(',').next()?.trim().parse().ok()
}

/// Per-IP consecutive handshake-failure counters. Process memory only;
/// counters die with the daemon.
#[derive(Debug, Default)]
struct Throttle {
    counts: Mutex<HashMap<IpAddr, u32>>,
}

impl Throttle {
    /// Records a failure, returning the consecutive count including it.
    fn failure(&self, ip: IpAddr) -> u32 {
        let mut counts = self.lock();
        let count = counts.entry(ip).or_insert(0);
        *count = count.saturating_add(1);
        *count
    }

    /// One success resets the address's counter.
    fn success(&self, ip: IpAddr) {
        self.lock().remove(&ip);
    }

    fn lock(&self) -> MutexGuard<'_, HashMap<IpAddr, u32>> {
        self.counts.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The reply hold for the nth consecutive failure from one address:
/// nothing through the fifth, then `min(2^(n-5), 60)` seconds.
fn hold(failures: u32) -> Option<Duration> {
    if failures <= 5 {
        return None;
    }
    let exponent = failures - 5;
    let secs = if exponent >= 6 {
        60
    } else {
        (1u64 << exponent).min(60)
    };
    Some(Duration::from_secs(secs))
}

/// The core-facing frame stream: one item per WS text message, ending
/// when the socket pump stops.
struct WsFrames {
    rx: mpsc::Receiver<Result<Frame, serde_json::Error>>,
}

impl Stream for WsFrames {
    type Item = FrameItem;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.rx.poll_recv(cx).map(|item| item.map(Ok))
    }
}

/// The core-facing frame sink: serializes each frame into one WS text
/// message for the socket pump.
struct WsSink {
    tx: PollSender<Message>,
}

fn pump_gone() -> FramingError {
    FramingError::Io(io::Error::new(
        io::ErrorKind::BrokenPipe,
        "ws connection closed",
    ))
}

impl Sink<&Frame> for WsSink {
    type Error = FramingError;

    fn poll_ready(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.tx.poll_reserve(cx).map_err(|_| pump_gone())
    }

    fn start_send(mut self: Pin<&mut Self>, frame: &Frame) -> Result<(), Self::Error> {
        let text = serde_json::to_string(frame).map_err(FramingError::Json)?;
        self.tx
            .send_item(Message::text(text))
            .map_err(|_| pump_gone())
    }

    fn poll_flush(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn poll_close(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.tx.close();
        Poll::Ready(Ok(()))
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests unwrap on failure")]
mod tests {
    use tokio::io::AsyncReadExt;
    use tokio_tungstenite::tungstenite::protocol::Role;

    use super::*;
    use crate::store::{FsStore, Store};

    #[test]
    fn the_hold_engages_after_five_failures_and_caps_at_sixty() {
        for n in 1..=5 {
            assert_eq!(hold(n), None, "failure {n} is not held");
        }
        assert_eq!(hold(6), Some(Duration::from_secs(2)));
        assert_eq!(hold(7), Some(Duration::from_secs(4)));
        assert_eq!(hold(10), Some(Duration::from_secs(32)));
        assert_eq!(hold(11), Some(Duration::from_mins(1)));
        assert_eq!(hold(60), Some(Duration::from_mins(1)));
    }

    #[test]
    fn bind_addresses_parse_with_the_default_port() {
        assert_eq!(
            parse_bind("127.0.0.1:9000").unwrap(),
            "127.0.0.1:9000".parse::<SocketAddr>().unwrap()
        );
        assert_eq!(
            parse_bind("127.0.0.1").unwrap(),
            "127.0.0.1:7433".parse::<SocketAddr>().unwrap()
        );
        assert_eq!(
            parse_bind("::1").unwrap(),
            "[::1]:7433".parse::<SocketAddr>().unwrap()
        );
        assert!(matches!(
            parse_bind("example.com:1"),
            Err(ServeError::WsBindAddress { .. })
        ));
    }

    async fn short_deadline_listener() -> (tempfile::TempDir, SocketAddr) {
        let dir = tempfile::tempdir().unwrap();
        let store = Arc::new(FsStore::open(dir.path()).unwrap());
        let server = Server::new(store as Arc<dyn Store>);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let ws = WsListener {
            server,
            listener,
            trust_forwarded: false,
            timings: Timings {
                handshake: Duration::from_millis(200),
                ..Timings::default()
            },
            throttle: Arc::new(Throttle::default()),
        };
        tokio::spawn(ws.run());
        (dir, addr)
    }

    /// A peer that stops reading parks the outbound send, which would
    /// also silence the pings; the write deadline tears the connection
    /// down instead.
    #[tokio::test]
    async fn a_send_the_peer_never_drains_hits_the_write_deadline() {
        // Small kernel buffers so a few messages wedge the socket; the
        // accepted socket inherits the listener's send buffer.
        let listen = tokio::net::TcpSocket::new_v4().unwrap();
        listen.set_send_buffer_size(4096).unwrap();
        listen.bind("127.0.0.1:0".parse().unwrap()).unwrap();
        let listener = listen.listen(1).unwrap();
        let addr = listener.local_addr().unwrap();

        let connect = tokio::net::TcpSocket::new_v4().unwrap();
        connect.set_recv_buffer_size(4096).unwrap();
        let client = connect.connect(addr).await.unwrap();
        let (stream, _) = listener.accept().await.unwrap();
        let ws = WebSocketStream::from_raw_socket(stream, Role::Server, None).await;
        let (ws_tx, ws_rx) = ws.split();

        let (out_tx, out_rx) = mpsc::channel::<Message>(64);
        let writer = tokio::spawn(write_socket(
            ws_tx,
            out_rx,
            Duration::from_secs(30),
            Duration::from_millis(200),
        ));

        // The peer never reads: enough outbound data fills both socket
        // buffers and parks a send until the deadline fires.
        let payload = "x".repeat(64 * 1024);
        for _ in 0..64 {
            if out_tx.send(Message::text(payload.clone())).await.is_err() {
                break;
            }
        }
        timeout(Duration::from_secs(5), writer)
            .await
            .expect("the write deadline never tore the connection down")
            .unwrap();
        drop(ws_rx);
        drop(client);
    }

    /// A connection whose hello has not arrived by the handshake
    /// deadline is closed without a frame - covering receipt of the
    /// hello, upgrade included.
    #[tokio::test]
    async fn a_silent_connection_closes_at_the_deadline_without_a_frame() {
        let (_dir, addr) = short_deadline_listener().await;

        // Never upgrades: the raw TCP peer stays silent.
        let mut stream = TcpStream::connect(addr).await.unwrap();
        let mut buf = [0u8; 64];
        let read = timeout(Duration::from_secs(5), stream.read(&mut buf))
            .await
            .expect("the deadline never closed the connection")
            .unwrap();
        assert_eq!(read, 0, "closed without a frame");

        // Upgrades, then goes silent before the hello.
        let stream = TcpStream::connect(addr).await.unwrap();
        let (mut ws, _) = tokio_tungstenite::client_async(format!("ws://{addr}/ws"), stream)
            .await
            .unwrap();
        let next = timeout(Duration::from_secs(5), ws.next())
            .await
            .expect("the deadline never closed the connection");
        assert!(
            !matches!(next, Some(Ok(Message::Text(_)))),
            "no frame before the close, got {next:?}"
        );
    }
}
