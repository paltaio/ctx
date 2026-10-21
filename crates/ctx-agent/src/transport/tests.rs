use std::assert_matches;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::sync::mpsc::{self, Receiver};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use super::upgrade::{self, Rejection};
use super::ws::tests::raw;
use super::ws::{self, CloseCode, CloseFrame, Endpoint, FrameReader, Message, Opcode, ReadError};
use super::*;
use crate::protocol::ResFrame;
use crate::token::Token;

pub(crate) const TOKEN: &str =
    "cta_0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

/// A token file holding [`TOKEN`], and the token read from it.
pub(crate) fn token() -> (tempfile::TempDir, Token) {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = Token::path(dir.path());
    std::fs::write(&path, format!("{TOKEN}\n")).expect("write token");
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).expect("chmod");
    let token = Token::load(&path).expect("token loads");
    (dir, token)
}

/// The sample handshake key and accept value of RFC 6455 section 1.3.
pub(crate) const SAMPLE_KEY: &str = "dGhlIHNhbXBsZSBub25jZQ==";
pub(crate) const SAMPLE_ACCEPT: &str = "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=";
const WAIT: Duration = Duration::from_secs(5);

fn settings() -> Settings {
    Settings {
        limits: Limits {
            max_frame_bytes: 1 << 20,
            max_outstanding_requests: 32,
            max_queued_inputs: 16,
        },
        timeouts: Timeouts::default(),
        outbound_queue_bytes: u64::MAX,
        thread_stack_bytes: 256 << 10,
    }
}

/// One listener connection served on its own thread; what it hands the
/// handler arrives on `inbound`.
struct Server {
    addr: SocketAddr,
    inbound: Receiver<Inbound>,
    done: JoinHandle<Result<(), ServeError>>,
}

fn server(settings: Settings, admit: bool) -> Server {
    server_with(settings, admit, |_| {})
}

/// Like [`server`], with `hook` running in the handler before each event
/// is passed on.
fn server_with(
    settings: Settings,
    admit: bool,
    mut hook: impl FnMut(&Inbound) + Send + 'static,
) -> Server {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("local addr");
    let (tx, inbound) = mpsc::channel();
    let done = thread::spawn(move || {
        let (_dir, token) = token();
        let (stream, _) = listener.accept().expect("accept");
        serve_ws(
            stream,
            &token,
            &settings,
            || admit,
            |event| {
                hook(&event);
                let _ = tx.send(event);
            },
        )
    });
    Server {
        addr,
        inbound,
        done,
    }
}

impl Server {
    fn next(&self) -> Inbound {
        self.inbound.recv_timeout(WAIT).expect("handler event")
    }

    fn finish(self) -> Result<(), ServeError> {
        self.done.join().expect("server thread")
    }
}

struct Client {
    stream: TcpStream,
    frames: FrameReader<BufReader<TcpStream>>,
}

impl Client {
    /// Connects and upgrades with the RFC 6455 sample key.
    fn connect(addr: SocketAddr) -> Self {
        let mut stream = TcpStream::connect(addr).expect("connect");
        stream.set_read_timeout(Some(WAIT)).expect("timeout");
        let request = upgrade::client_request(&addr.to_string(), "/ws", SAMPLE_KEY, &[]);
        stream.write_all(request.as_bytes()).expect("send request");
        let mut input = BufReader::new(stream.try_clone().expect("clone"));
        let head = upgrade::read_head(&mut input).expect("response head");
        upgrade::parse_response(&head, SAMPLE_KEY).expect("valid 101");
        Self {
            stream,
            frames: FrameReader::new(input, Endpoint::Client, 1 << 20),
        }
    }

    fn send(&mut self, text: &str) {
        ws::write_frame(
            &mut self.stream,
            Endpoint::Client,
            Opcode::Text,
            text.as_bytes(),
        )
        .expect("send");
    }

    fn send_raw(&mut self, bytes: &[u8]) {
        self.stream.write_all(bytes).expect("send");
    }

    fn recv(&mut self) -> Message {
        self.frames.read_message().expect("frame from server")
    }

    fn recv_json(&mut self) -> Value {
        match self.recv() {
            Message::Text(text) => serde_json::from_str(&text).expect("server sends JSON"),
            other => unreachable!("expected text, got {other:?}"),
        }
    }

    fn expect_close(&mut self, code: CloseCode) {
        assert_matches!(
            self.recv(),
            Message::Close(Some(CloseFrame { code: got, .. })) if got == code
        );
        self.expect_end();
    }

    /// The server closes the socket without sending anything more; the
    /// client then closes its side.
    fn expect_end(&mut self) {
        assert_matches!(
            self.frames.read_message(),
            Err(ReadError::Io(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof
        );
        let _ = self.stream.shutdown(std::net::Shutdown::Both);
    }

    fn hello(&mut self, server: &Server) -> Outbound {
        self.send(&hello_text("h", TOKEN));
        let res = self.recv_json();
        assert_eq!(res["ok"], true, "{res}");
        match server.next() {
            Inbound::Ready { outbound, .. } => outbound,
            other => unreachable!("expected ready, got {other:?}"),
        }
    }
}

fn hello_text(id: &str, token: &str) -> String {
    json!({"v": 1, "kind": "req", "id": id, "type": "hello",
           "data": {"proto": [1], "token": token, "client": {"name": "test", "version": "1"}}})
    .to_string()
}

fn masked(fin: bool, rsv: u8, opcode: u8, payload: &[u8]) -> Vec<u8> {
    raw(fin, rsv, opcode, true, payload)
}

fn list_text(id: &str) -> String {
    json!({"v": 1, "kind": "req", "id": id, "type": "session.list", "data": {}}).to_string()
}

fn too_large_json(limit: u64) -> Value {
    json!({"v": 1, "kind": "res", "id": "", "ok": false,
           "error": {"code": "invalid", "message": format!("frame over {limit} bytes")}})
}

const FLOOD_FRAMES: usize = 256;

/// Queues 16 MiB of responses with ids `<prefix>0` and up, more than the
/// loopback socket buffers take while the client reads nothing, so the
/// writer blocks.
fn flood(outbound: &Outbound, prefix: &str) {
    let pad = "x".repeat(64 << 10);
    for i in 0..FLOOD_FRAMES {
        outbound
            .send(&Frame::Res(ResFrame::ok(
                format!("{prefix}{i}"),
                Some(json!(pad)),
            )))
            .expect("queue");
    }
}

/// Queues 64 KiB responses with ids `<prefix>0` and up until the connection
/// refuses one as a slow consumer, and returns how many it took.
fn fill(outbound: &Outbound, prefix: &str) -> usize {
    let pad = "x".repeat(64 << 10);
    for i in 0..FLOOD_FRAMES * 4 {
        let frame = Frame::Res(ResFrame::ok(format!("{prefix}{i}"), Some(json!(pad))));
        match outbound.send(&frame) {
            Ok(()) => {}
            Err(SendError::SlowConsumer) => return i,
            Err(e) => unreachable!("expected a slow consumer, got {e}"),
        }
    }
    unreachable!("the queue never reached its cap");
}

#[test]
fn upgrade_hello_and_requests() {
    let server = server(settings(), true);
    let mut client = Client::connect(server.addr);
    client.send(&hello_text("h1", TOKEN));
    assert_eq!(
        client.recv_json(),
        json!({"v": 1, "kind": "res", "id": "h1", "ok": true, "data": {
            "proto": 1, "build": crate::BUILD, "mode": "listen",
            "limits": {"max_frame_bytes": 1 << 20, "max_outstanding_requests": 32,
                       "max_queued_inputs": 16}}})
    );
    let Inbound::Ready { hello, outbound } = server.next() else {
        unreachable!("hello hands the connection on");
    };
    assert_eq!(hello.token, None);
    assert_eq!(hello.client.map(|c| c.name), Some("test".to_owned()));

    client.send(r#"{"v":1,"kind":"req","id":"l1","type":"session.list","data":{}}"#);
    assert_matches!(server.next(), Inbound::Request(req) if req.id == "l1");
    outbound
        .send(&Frame::Res(ResFrame::ok(
            "l1",
            Some(json!({"sessions": []})),
        )))
        .expect("queue response");
    assert_eq!(client.recv_json()["id"], "l1");

    client.send(&hello_text("h2", TOKEN));
    let res = client.recv_json();
    assert_eq!(
        (res["id"].clone(), res["error"]["code"].clone()),
        (json!("h2"), json!("invalid"))
    );

    let big = "x".repeat(1 << 20);
    assert_matches!(
        outbound.send(&Frame::Res(ResFrame::ok("big", Some(json!(big))))),
        Err(SendError::TooLarge { .. })
    );

    ws::write_close(&mut client.stream, Endpoint::Client, CloseCode(4001), "bye").expect("close");
    client.expect_close(CloseCode(4001));
    assert_matches!(server.next(), Inbound::Closed);
    server.finish().expect("clean end");
    assert_matches!(
        outbound.send(&Frame::Res(ResFrame::ok("late", None))),
        Err(SendError::Closed)
    );
}

fn http(addr: SocketAddr, request: &str) -> String {
    let mut stream = TcpStream::connect(addr).expect("connect");
    stream.set_read_timeout(Some(WAIT)).expect("timeout");
    stream.write_all(request.as_bytes()).expect("send");
    let mut response = String::new();
    stream
        .read_to_string(&mut response)
        .expect("response until close");
    response
}

#[test]
fn other_requests_get_http_errors_with_empty_bodies() {
    let upgrade = upgrade::client_request("x", "/ws", SAMPLE_KEY, &[]);
    for (request, admit, status, rejection) in [
        (
            "GET / HTTP/1.1\r\nHost: x\r\n\r\n".to_owned(),
            true,
            "404",
            Rejection::NotFound,
        ),
        (
            upgrade.replacen("GET", "POST", 1),
            true,
            "404",
            Rejection::NotFound,
        ),
        (
            upgrade.replace("/ws", "/api"),
            true,
            "404",
            Rejection::NotFound,
        ),
        (
            upgrade.replace("Upgrade: websocket\r\n", ""),
            true,
            "400",
            Rejection::BadRequest,
        ),
        (
            upgrade.replace(SAMPLE_KEY, "c2hvcnQ="),
            true,
            "400",
            Rejection::BadRequest,
        ),
        (
            upgrade.replace("Version: 13", "Version: 7"),
            true,
            "400",
            Rejection::UnsupportedVersion,
        ),
        (upgrade.clone(), false, "503", Rejection::Unavailable),
    ] {
        let server = server(settings(), admit);
        let response = http(server.addr, &request);
        assert!(
            response.starts_with(&format!("HTTP/1.1 {status} ")),
            "{response}"
        );
        assert!(response.ends_with("Content-Length: 0\r\nConnection: close\r\n\r\n"));
        assert_matches!(server.finish(), Err(ServeError::Rejected(r)) if r == rejection);
    }
}

/// Upgrades, sends `bytes` as the first thing after the upgrade, and
/// returns the client for the checks.
fn after_upgrade(settings: Settings, bytes: &[u8]) -> (Server, Client) {
    let server = server(settings, true);
    let mut client = Client::connect(server.addr);
    client.send_raw(bytes);
    (server, client)
}

#[test]
fn framing_violations_close_the_connection() {
    for (bytes, code, case) in [
        (
            raw(true, 0, 1, false, b"{}"),
            CloseCode::PROTOCOL_ERROR,
            "unmasked",
        ),
        (masked(true, 4, 1, b"{}"), CloseCode::PROTOCOL_ERROR, "rsv"),
        (
            masked(true, 0, 0xB, b""),
            CloseCode::PROTOCOL_ERROR,
            "opcode",
        ),
        (
            masked(false, 0, 9, b""),
            CloseCode::PROTOCOL_ERROR,
            "fragmented ping",
        ),
        (
            masked(true, 0, 9, &[0; 126]),
            CloseCode::PROTOCOL_ERROR,
            "long ping",
        ),
        (
            masked(true, 0, 1, b"\xff"),
            CloseCode::INVALID_PAYLOAD,
            "invalid UTF-8",
        ),
        (
            masked(true, 0, 2, b"{}"),
            CloseCode::UNSUPPORTED_DATA,
            "binary",
        ),
    ] {
        let (server, mut client) = after_upgrade(settings(), &bytes);
        client.expect_close(code);
        assert_matches!(server.next(), Inbound::Closed, "{case}");
        server.finish().expect(case);
    }
}

#[test]
fn first_message_over_64_kib_gets_invalid_then_1009() {
    let (server, mut client) = after_upgrade(settings(), &masked(true, 0, 1, &vec![b' '; 65_537]));
    assert_eq!(client.recv_json(), too_large_json(65_536));
    client.expect_close(CloseCode::MESSAGE_TOO_BIG);
    assert_matches!(server.next(), Inbound::Closed);

    let mut fragments = masked(false, 0, 1, &vec![b' '; 65_000]);
    fragments.extend(masked(true, 0, 0, &[b' '; 537]));
    let (server, mut client) = after_upgrade(settings(), &fragments);
    assert_eq!(client.recv_json(), too_large_json(65_536));
    client.expect_close(CloseCode::MESSAGE_TOO_BIG);
    assert_matches!(server.next(), Inbound::Closed);

    let (server, mut client) = after_upgrade(settings(), &masked(true, 0, 1, &vec![b' '; 65_536]));
    assert_eq!(
        client.recv_json()["error"]["message"],
        "malformed frame",
        "65,536 bytes is not oversize"
    );
    client.expect_close(CloseCode::POLICY_VIOLATION);
    assert_matches!(server.next(), Inbound::Closed);
}

#[test]
fn max_frame_bytes_applies_after_hello() {
    let server = server(settings(), true);
    let mut client = Client::connect(server.addr);
    client.hello(&server);
    let big = json!({"v": 1, "kind": "req", "id": "big", "type": "session.list",
                     "data": {"pad": "x".repeat(100_000)}});
    client.send(&big.to_string());
    assert_matches!(server.next(), Inbound::Request(req) if req.id == "big");

    client.send_raw(&masked(true, 0, 1, &vec![b' '; (1 << 20) + 1]));
    assert_eq!(client.recv_json(), too_large_json(1 << 20));
    client.expect_close(CloseCode::MESSAGE_TOO_BIG);
    assert_matches!(server.next(), Inbound::Closed);
}

#[test]
fn fragments_reassemble_with_a_ping_between() {
    let text = hello_text("h", TOKEN);
    let (a, b) = text.split_at(10);
    let mut bytes = masked(false, 0, 1, a.as_bytes());
    bytes.extend(masked(true, 0, 9, b"p1"));
    bytes.extend(masked(false, 0, 0, &b.as_bytes()[..5]));
    bytes.extend(masked(true, 0, 0, &b.as_bytes()[5..]));
    let (server, mut client) = after_upgrade(settings(), &bytes);
    assert_eq!(client.recv(), Message::Pong(b"p1".to_vec()));
    assert_eq!(client.recv_json()["ok"], true);
    assert_matches!(server.next(), Inbound::Ready { .. });

    let mut bad = masked(false, 0, 1, b"{");
    bad.extend(masked(false, 0, 8, &1000u16.to_be_bytes()));
    client.send_raw(&bad);
    client.expect_close(CloseCode::PROTOCOL_ERROR);
    assert_matches!(server.next(), Inbound::Closed);
}

#[test]
fn bad_first_frames_are_answered_then_closed_1008() {
    let denied = |id: &str| {
        json!({"v": 1, "kind": "res", "id": id, "ok": false,
               "error": {"code": "denied", "message": "authentication failed"}})
    };
    let wrong = TOKEN.replace("cta_0", "cta_f");
    for (text, expected) in [
        (hello_text("h1", &wrong), denied("h1")),
        (
            r#"{"v":1,"kind":"req","id":"h2","type":"hello","data":{"proto":[1]}}"#.to_owned(),
            denied("h2"),
        ),
        (hello_text("h3", "cta_short"), denied("h3")),
        (
            r#"{"v":1,"kind":"req","id":"c4","type":"session.list","data":{}}"#.to_owned(),
            json!({"v": 1, "kind": "res", "id": "c4", "ok": false,
                   "error": {"code": "invalid", "message": "the first request must be hello"}}),
        ),
        (
            "hello?".to_owned(),
            json!({"v": 1, "kind": "res", "id": "", "ok": false,
                   "error": {"code": "invalid", "message": "malformed frame"}}),
        ),
    ] {
        let server = server(settings(), true);
        let mut client = Client::connect(server.addr);
        client.send(&text);
        assert_eq!(client.recv_json(), expected, "{text}");
        client.expect_close(CloseCode::POLICY_VIOLATION);
        assert_matches!(server.next(), Inbound::Closed, "{text}");
    }
}

#[test]
fn silent_client_is_dropped_at_the_hello_deadline() {
    let mut settings = settings();
    settings.timeouts.hello = Duration::from_millis(200);
    let server = server(settings, true);
    let mut client = Client::connect(server.addr);
    let start = Instant::now();
    client.expect_end();
    assert!(start.elapsed() >= Duration::from_millis(150));
    assert_matches!(server.next(), Inbound::Closed);
}

#[test]
fn pings_flow_and_silence_closes() {
    let mut settings = settings();
    settings.timeouts.ping = Duration::from_millis(100);
    settings.timeouts.silence = Duration::from_millis(500);
    let server = server(settings, true);
    let mut client = Client::connect(server.addr);
    client.hello(&server);
    let start = Instant::now();
    while start.elapsed() < Duration::from_millis(1200) {
        assert_eq!(client.recv(), Message::Ping(Vec::new()));
        ws::write_frame(&mut client.stream, Endpoint::Client, Opcode::Pong, &[]).expect("pong");
    }
    let quiet = Instant::now();
    loop {
        match client.frames.read_message() {
            Ok(Message::Ping(_)) => {}
            Err(ReadError::Io(_)) => break,
            other => unreachable!("expected pings then the end, got {other:?}"),
        }
    }
    let waited = quiet.elapsed();
    assert!(
        waited >= Duration::from_millis(400) && waited < Duration::from_secs(3),
        "{waited:?}"
    );
    assert_matches!(server.next(), Inbound::Closed);
}

#[test]
fn a_slow_frame_is_not_silence() {
    let mut settings = settings();
    settings.timeouts.silence = Duration::from_millis(400);
    let server = server(settings, true);
    let mut client = Client::connect(server.addr);
    client.stream.set_nodelay(true).expect("nodelay");
    client.hello(&server);
    let frame = masked(
        true,
        0,
        1,
        br#"{"v":1,"kind":"req","id":"slow","type":"session.list","data":{}}"#,
    );
    let start = Instant::now();
    for chunk in frame.chunks(6) {
        client.send_raw(chunk);
        thread::sleep(Duration::from_millis(100));
    }
    assert!(start.elapsed() > Duration::from_millis(900));
    assert_matches!(server.next(), Inbound::Request(req) if req.id == "slow");
    ws::write_close(&mut client.stream, Endpoint::Client, CloseCode::NORMAL, "").expect("close");
    client.expect_close(CloseCode::NORMAL);
    assert_matches!(server.next(), Inbound::Closed);
    server.finish().expect("clean end");
}

#[test]
fn server_close_sends_1000() {
    let server = server(settings(), true);
    let mut client = Client::connect(server.addr);
    let outbound = client.hello(&server);
    outbound
        .send(&Frame::Res(ResFrame::ok("x", None)))
        .expect("queue");
    outbound.close();
    assert_eq!(client.recv_json()["id"], "x");
    assert_matches!(
        client.recv(),
        Message::Close(Some(CloseFrame {
            code: CloseCode::NORMAL,
            ..
        }))
    );
    ws::write_close(&mut client.stream, Endpoint::Client, CloseCode::NORMAL, "").expect("close");
    client.expect_end();
    assert_matches!(server.next(), Inbound::Closed);
    server.finish().expect("clean end");
}

#[test]
fn time_in_the_handler_is_not_silence() {
    let mut settings = settings();
    settings.timeouts.silence = Duration::from_millis(300);
    let (started, handler_started) = mpsc::channel();
    let server = server_with(settings, true, move |event| {
        if let Inbound::Request(req) = event
            && req.id == "slow"
        {
            let _ = started.send(());
            thread::sleep(Duration::from_millis(800));
        }
    });
    let mut client = Client::connect(server.addr);
    client.hello(&server);
    client.send(&list_text("slow"));
    handler_started.recv_timeout(WAIT).expect("handler runs");
    client.send(&list_text("next"));
    assert_matches!(server.next(), Inbound::Request(req) if req.id == "slow");
    assert_matches!(server.next(), Inbound::Request(req) if req.id == "next");
    ws::write_close(&mut client.stream, Endpoint::Client, CloseCode::NORMAL, "").expect("close");
    client.expect_close(CloseCode::NORMAL);
    assert_matches!(server.next(), Inbound::Closed);
    server.finish().expect("clean end");
}

#[test]
fn pings_go_out_while_the_queue_stays_busy() {
    let mut settings = settings();
    settings.timeouts.ping = Duration::from_millis(50);
    let server = server(settings, true);
    let mut client = Client::connect(server.addr);
    let outbound = client.hello(&server);
    // The writer cannot finish the first flood before the client reads, so
    // the whole second flood is queued before the writer reaches it.
    flood(&outbound, "a");
    flood(&outbound, "b");
    let last = format!("b{}", FLOOD_FRAMES - 1);
    let mut in_second = false;
    let mut pings = 0;
    loop {
        match client.recv() {
            Message::Text(text) => {
                let id = serde_json::from_str::<Value>(&text).expect("JSON")["id"].clone();
                if id == last.as_str() {
                    break;
                }
                in_second |= id == "b0";
                if in_second {
                    thread::sleep(Duration::from_millis(1));
                }
            }
            Message::Ping(_) if in_second => pings += 1,
            Message::Ping(_) => {}
            other => unreachable!("expected responses and pings, got {other:?}"),
        }
    }
    assert!(pings > 0, "no ping while the queue stayed busy");
    drop(client);
    assert_matches!(server.next(), Inbound::Closed);
}

#[test]
fn pings_behind_an_unsent_pong_leave_one_pong() {
    let server = server(settings(), true);
    let mut client = Client::connect(server.addr);
    let outbound = client.hello(&server);
    flood(&outbound, "f");
    let burst: Vec<u8> = (0..10_000u32)
        .flat_map(|i| masked(true, 0, 9, &i.to_be_bytes()))
        .collect();
    client.send_raw(&burst);
    client.send(&list_text("last"));
    assert_matches!(server.next(), Inbound::Request(req) if req.id == "last");

    let mut texts = 0;
    let mut pongs = Vec::new();
    while texts < FLOOD_FRAMES {
        match client.recv() {
            Message::Text(_) => texts += 1,
            Message::Pong(payload) => pongs.push(payload),
            other => unreachable!("expected responses and pongs, got {other:?}"),
        }
    }
    ws::write_close(&mut client.stream, Endpoint::Client, CloseCode::NORMAL, "").expect("close");
    loop {
        match client.recv() {
            Message::Pong(payload) => pongs.push(payload),
            Message::Close(_) => break,
            other => unreachable!("expected pongs and the close, got {other:?}"),
        }
    }
    assert_eq!(pongs, [9_999u32.to_be_bytes().to_vec()]);
    client.expect_end();
    assert_matches!(server.next(), Inbound::Closed);
}

#[test]
fn a_client_that_never_reads_is_dropped_at_the_write_timeout() {
    let mut settings = settings();
    settings.timeouts.silence = Duration::from_millis(400);
    let server = server(settings, true);
    let mut client = Client::connect(server.addr);
    let outbound = client.hello(&server);
    let mut stream = client.stream.try_clone().expect("clone");
    let (stop, stopped) = mpsc::channel::<()>();
    let pinger = thread::spawn(move || {
        while let Err(mpsc::RecvTimeoutError::Timeout) =
            stopped.recv_timeout(Duration::from_millis(50))
        {
            if ws::write_frame(&mut stream, Endpoint::Client, Opcode::Ping, &[]).is_err() {
                return;
            }
        }
    });
    let start = Instant::now();
    flood(&outbound, "f");
    assert_matches!(
        server.inbound.recv_timeout(Duration::from_secs(3)),
        Ok(Inbound::Closed)
    );
    assert!(start.elapsed() >= Duration::from_millis(350));
    drop(stop);
    pinger.join().expect("pinger");
    server.finish().expect("clean end");
}

type Lines = std::io::Lines<BufReader<std::io::PipeReader>>;

/// `serve_stdio` running over pipes.
struct Stdio {
    input: std::io::PipeWriter,
    lines: Lines,
    events: Receiver<Inbound>,
    done: JoinHandle<std::io::Result<()>>,
}

fn stdio(settings: Settings) -> Stdio {
    let (input, input_writer) = std::io::pipe().expect("pipe");
    let (output_reader, output) = std::io::pipe().expect("pipe");
    let (tx, events) = mpsc::channel();
    let done = thread::spawn(move || {
        serve_stdio(input, output, &settings, |event| {
            let _ = tx.send(event);
        })
    });
    Stdio {
        input: input_writer,
        lines: BufReader::new(output_reader).lines(),
        events,
        done,
    }
}

fn next_json(lines: &mut Lines) -> Value {
    let line = lines.next().expect("a line").expect("readable");
    serde_json::from_str(&line).expect("JSON line")
}

#[test]
fn stdio_wants_hello_first_and_ignores_the_token() {
    let Stdio {
        mut input,
        mut lines,
        events,
        done,
    } = stdio(settings());
    let list = r#"{"v":1,"kind":"req","id":"l1","type":"session.list","data":{}}"#;
    writeln!(input, "{list}").expect("write");
    let res = next_json(&mut lines);
    assert_eq!(
        (res["id"].clone(), res["error"]["code"].clone()),
        (json!("l1"), json!("invalid"))
    );
    writeln!(input, "\n{}", hello_text("h", "not checked")).expect("write");
    let res = next_json(&mut lines);
    assert_eq!(res["data"]["mode"], "stdio");
    let Ok(Inbound::Ready { outbound, .. }) = events.recv_timeout(WAIT) else {
        unreachable!("hello hands the connection on");
    };
    writeln!(input, "{list}").expect("write");
    assert_matches!(events.recv_timeout(WAIT), Ok(Inbound::Request(req)) if req.id == "l1");
    drop(input);
    assert_matches!(events.recv_timeout(WAIT), Ok(Inbound::Closed));
    outbound
        .send(&Frame::Res(ResFrame::ok("l1", None)))
        .expect("output outlives input");
    assert_eq!(next_json(&mut lines)["id"], "l1");
    drop(outbound);
    done.join().expect("stdio thread").expect("clean end");
    assert!(lines.next().is_none());
}

#[test]
fn stdio_drops_long_lines_and_keeps_going() {
    let Stdio {
        mut input,
        mut lines,
        events,
        done,
    } = stdio(settings());
    let long = "x".repeat(65_537);
    writeln!(input, "{long}\n{}", hello_text("h", "")).expect("write");
    assert_eq!(next_json(&mut lines), too_large_json(65_536));
    assert_eq!(next_json(&mut lines)["id"], "h");
    let Ok(Inbound::Ready { outbound, .. }) = events.recv_timeout(WAIT) else {
        unreachable!("hello after the long line succeeds");
    };
    let big = json!({"v": 1, "kind": "req", "id": "big", "type": "session.list",
                     "data": {"pad": "x".repeat(100_000)}});
    writeln!(input, "{big}").expect("write");
    assert_matches!(events.recv_timeout(WAIT), Ok(Inbound::Request(req)) if req.id == "big");
    writeln!(input, "{}", "x".repeat((1 << 20) + 1)).expect("write");
    assert_eq!(next_json(&mut lines), too_large_json(1 << 20));
    input.write_all(b"\xff\n").expect("write");
    assert_eq!(next_json(&mut lines)["error"]["code"], "invalid");
    drop((input, outbound));
    assert_matches!(events.recv_timeout(WAIT), Ok(Inbound::Closed));
    done.join().expect("stdio thread").expect("clean end");
}

#[test]
fn a_slow_websocket_consumer_is_closed_with_1008() {
    let mut settings = settings();
    settings.outbound_queue_bytes = 256 << 10;
    let server = server(settings, true);
    let mut client = Client::connect(server.addr);
    let outbound = client.hello(&server);
    let queued = fill(&outbound, "f");
    assert!(outbound.is_slow());
    assert_matches!(
        outbound.send(&Frame::Res(ResFrame::ok("late", None))),
        Err(SendError::SlowConsumer)
    );
    client.send(&list_text("after"));
    let mut texts = 0;
    let close = loop {
        match client.recv() {
            Message::Text(_) => texts += 1,
            Message::Ping(_) => {}
            Message::Close(frame) => break frame,
            other => unreachable!("expected responses and the close, got {other:?}"),
        }
    };
    assert!(
        texts < queued,
        "{texts} of {queued} queued frames were written"
    );
    let close = close.expect("the close carries a code");
    assert_eq!(close.code, CloseCode::POLICY_VIOLATION);
    assert_eq!(close.reason, "");
    client.expect_end();
    assert_matches!(server.next(), Inbound::Closed);
    server.finish().expect("clean end");
}

/// A response of about `bytes` bytes.
fn sized(id: &str, bytes: usize) -> Frame {
    Frame::Res(ResFrame::ok(id, Some(json!("x".repeat(bytes)))))
}

/// The writer takes the next frame off the queue.
fn take(outbound: &Outbound, queued: &Receiver<Out>) {
    assert_matches!(queued.recv_timeout(WAIT), Ok(Out::Text(_)));
    outbound.queue.taken();
}

#[test]
fn the_frame_the_writer_takes_next_does_not_count_toward_the_cap() {
    let mut settings = settings();
    settings.outbound_queue_bytes = 1000;
    let (outbound, queued) = Outbound::new(&settings);
    outbound
        .send(&sized("written", 5000))
        .expect("an empty queue takes it");
    take(&outbound, &queued);
    outbound
        .send(&sized("head", 5000))
        .expect("an empty queue takes it");
    outbound
        .send(&sized("a", 100))
        .expect("only the head is queued");
    outbound
        .send(&sized("b", 100))
        .expect("the head is left out");
    outbound
        .send(&sized("big", 5000))
        .expect("under the cap without the head");
    assert_matches!(
        outbound.send(&sized("late", 10)),
        Err(SendError::SlowConsumer)
    );
    assert!(outbound.is_slow());

    let (outbound, queued) = Outbound::new(&settings);
    outbound
        .send(&sized("first", 5000))
        .expect("an empty queue takes it");
    outbound
        .send(&sized("second", 5000))
        .expect("only the head is queued");
    take(&outbound, &queued);
    outbound
        .send(&sized("third", 5000))
        .expect("only the head is queued");
    assert_matches!(
        outbound.send(&sized("fourth", 10)),
        Err(SendError::SlowConsumer)
    );
}

#[test]
fn a_slow_stdio_consumer_gets_nothing_more() {
    let mut settings = settings();
    settings.outbound_queue_bytes = 256 << 10;
    let Stdio {
        mut input,
        lines,
        events,
        done,
    } = stdio(settings);
    writeln!(input, "{}", hello_text("h", "")).expect("write");
    let Ok(Inbound::Ready { outbound, .. }) = events.recv_timeout(WAIT) else {
        unreachable!("hello hands the connection on");
    };
    let queued = fill(&outbound, "f");
    assert_matches!(
        outbound.send(&Frame::Res(ResFrame::ok("late", None))),
        Err(SendError::SlowConsumer)
    );
    let written = lines
        .map(|line| line.expect("readable"))
        .filter(|line| line.contains("\"id\":\"f"))
        .count();
    assert!(
        written < queued,
        "{written} of {queued} queued frames were written"
    );
    writeln!(input, "{}", list_text("after")).expect("write");
    drop((input, outbound));
    assert_matches!(events.recv_timeout(WAIT), Ok(Inbound::Closed));
    done.join().expect("stdio thread").expect("clean end");
}

#[test]
fn settings_follow_the_config_limits() {
    let limits = crate::config::Limits {
        max_frame_bytes: 2 << 20,
        max_outstanding_requests: 5,
        max_queued_inputs: 3,
        thread_stack_bytes: 128 << 10,
        outbound_queue_bytes: 4096,
        ..crate::config::Limits::default()
    };
    let settings = Settings::new(&limits);
    assert_eq!(
        settings.limits,
        Limits {
            max_frame_bytes: 2 << 20,
            max_outstanding_requests: 5,
            max_queued_inputs: 3,
        }
    );
    assert_eq!(settings.thread_stack_bytes, 128 << 10);
    assert_eq!(settings.outbound_queue_bytes, 4096);
}
