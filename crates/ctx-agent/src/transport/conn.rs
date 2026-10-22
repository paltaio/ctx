//! A WebSocket connection: upgrade, `hello`, keepalive and close.

use std::fmt;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::net::{Shutdown, TcpStream};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use super::hello::{Gate, PRE_HELLO_FRAME_BYTES, Verdict, too_large};
use super::upgrade::{self, HeadError, Rejection};
use super::ws::{self, CloseCode, CloseFrame, Endpoint, FrameReader, Message, Opcode, ReadError};
use super::{Inbound, Out, Outbound, Queue, Settings, Timeouts, deliver, spawn, tls};
use crate::protocol::{Frame, Mode, ResFrame};
use crate::token::Token;

/// A connection that ended before it was upgraded, or could not start.
#[derive(Debug)]
pub enum ServeError {
    Io(io::Error),
    /// The request got this HTTP error response.
    Rejected(Rejection),
}

impl From<io::Error> for ServeError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl fmt::Display for ServeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "connection failed: {e}"),
            Self::Rejected(rejection) => write!(f, "upgrade refused: {rejection}"),
        }
    }
}

impl std::error::Error for ServeError {}

/// Serves one accepted listener connection on the calling thread until it
/// ends.
///
/// The HTTP head must arrive within the hello timeout. `admit` runs once
/// the request is a valid upgrade; when it returns false the request gets
/// HTTP 503. Once `admit` returned true, `handler` receives
/// [`Inbound::Closed`] before this returns, whatever happens after.
///
/// `handler` runs on the calling thread, which also reads the socket. When
/// it returns after the silence timer has run out, one last read with the
/// shortest timeout picks up any bytes the peer sent meanwhile, so time
/// spent in the handler does not count against the peer. A write that
/// makes no progress for the silence limit closes the connection.
pub fn serve_ws(
    stream: TcpStream,
    token: &Token,
    settings: &Settings,
    admit: impl FnOnce() -> bool,
    mut handler: impl FnMut(Inbound),
) -> Result<(), ServeError> {
    let timeouts = settings.timeouts;
    let Sockets {
        control: socket,
        input,
        output,
    } = sockets(stream, timeouts)?;
    let output = Output::Plain(output);
    let mut input = BufReader::new(Input::Plain(input));
    let request = match upgrade::read_head(&mut input) {
        Ok(head) => upgrade::parse_request(&head),
        Err(HeadError::TooLong) => Err(Rejection::BadRequest),
        Err(HeadError::Io(e)) => return Err(ServeError::Io(e)),
    };
    let request = request.and_then(|request| {
        if admit() {
            Ok(request)
        } else {
            Err(Rejection::Unavailable)
        }
    });
    let request = match request {
        Ok(request) => request,
        Err(rejection) => {
            (&socket).write_all(rejection.response().as_bytes())?;
            let _ = socket.shutdown(Shutdown::Write);
            discard(&mut input, timeouts.linger);
            return Err(ServeError::Rejected(rejection));
        }
    };
    let gate = Gate::new(Mode::Listen, Some(token), settings.limits);
    let started = (&socket)
        .write_all(upgrade::switching_response(&request.key).as_bytes())
        .and_then(|()| {
            let upgraded = Upgraded {
                socket,
                input,
                output,
                endpoint: Endpoint::Server,
            };
            run(upgraded, gate, None, settings, &mut handler)
        });
    handler(Inbound::Closed);
    started.map_err(ServeError::Io)
}

/// The handles of one socket.
pub(super) struct Sockets {
    /// Shut down to end the connection.
    pub(super) control: TcpStream,
    /// Reads time out after the hello timeout until a deadline is set.
    pub(super) input: Timed,
    pub(super) output: TcpStream,
}

/// Prepares an accepted or dialed socket: no Nagle delay, and the silence
/// limit as its write timeout.
pub(super) fn sockets(stream: TcpStream, timeouts: Timeouts) -> io::Result<Sockets> {
    stream.set_nodelay(true)?;
    stream.set_write_timeout(Some(timeouts.silence))?;
    Ok(Sockets {
        control: stream.try_clone()?,
        output: stream.try_clone()?,
        input: Timed::new(stream, timeouts.hello),
    })
}

/// The read side of a connection: the socket, or TLS over it.
pub(super) enum Input {
    Plain(Timed),
    Tls(tls::Reader),
}

impl Input {
    fn timed(&mut self) -> &mut Timed {
        match self {
            Self::Plain(timed) => timed,
            Self::Tls(reader) => reader.get_mut(),
        }
    }
}

impl Read for Input {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Plain(timed) => timed.read(buf),
            Self::Tls(reader) => reader.read(buf),
        }
    }
}

/// The write side of a connection.
pub(super) enum Output {
    Plain(TcpStream),
    Tls(tls::Writer),
}

impl Output {
    fn socket(&self) -> &TcpStream {
        match self {
            Self::Plain(stream) => stream,
            Self::Tls(writer) => writer.socket(),
        }
    }

    /// Ends TLS with `close_notify`; nothing to do on a plain socket.
    fn close_notify(&mut self) -> io::Result<()> {
        match self {
            Self::Plain(_) => Ok(()),
            Self::Tls(writer) => writer.close_notify(),
        }
    }
}

impl Write for Output {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::Plain(stream) => stream.write(buf),
            Self::Tls(writer) => writer.write(buf),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Plain(stream) => stream.flush(),
            Self::Tls(writer) => writer.flush(),
        }
    }
}

/// A connection past its HTTP upgrade. Bytes the peer sent after the
/// upgrade head may wait in `input`'s buffer.
pub(super) struct Upgraded {
    /// Shut down to end the connection.
    pub(super) socket: TcpStream,
    pub(super) input: BufReader<Input>,
    pub(super) output: Output,
    pub(super) endpoint: Endpoint,
}

/// Runs an upgraded connection until it ends, sending `first` before any
/// response. Fails when `first` cannot be queued or the writer thread
/// cannot start.
pub(super) fn run(
    upgraded: Upgraded,
    mut gate: Gate<'_>,
    first: Option<&Frame>,
    settings: &Settings,
    handler: &mut impl FnMut(Inbound),
) -> io::Result<()> {
    let Upgraded {
        socket,
        mut input,
        output,
        endpoint,
    } = upgraded;
    let stream = &socket;
    let timeouts = settings.timeouts;
    let (outbound, rx) = Outbound::new(settings);
    if let Input::Tls(reader) = input.get_mut() {
        reader.wake_with(outbound.tx.clone());
    }
    if let Some(frame) = first {
        outbound
            .send(frame)
            .map_err(|e| io::Error::other(format!("cannot queue the first frame: {e}")))?;
    }
    let pong = Arc::new(Mutex::new(None));
    let writer_pong = Arc::clone(&pong);
    let queue = Arc::clone(&outbound.queue);
    let writer = spawn("ws-writer", settings.thread_stack_bytes, move || {
        write_frames(output, &rx, &writer_pong, &queue, endpoint, timeouts);
    })?;
    let mut frames = FrameReader::new(input, endpoint, PRE_HELLO_FRAME_BYTES);
    match read_frames(&mut frames, &mut gate, &outbound, &pong, handler, settings) {
        End::Quiet => {
            let _ = stream.shutdown(Shutdown::Both);
            let _ = outbound.push(Out::Done);
        }
        End::Close { code, reply } => {
            if let Some(res) = reply {
                let _ = outbound.send(&Frame::Res(res));
            }
            let _ = outbound.push(Out::Close(Some(code)));
            discard(frames.get_mut(), timeouts.linger);
            let _ = outbound.push(Out::Done);
            let _ = stream.shutdown(Shutdown::Both);
        }
        End::PeerClosed(frame) => {
            let _ = outbound.push(Out::Close(frame.map(|f| f.code)));
            let _ = outbound.push(Out::Done);
        }
        End::Slow => {
            // The writer sends the close once a write in progress ends, then
            // waits out the linger and shuts the socket down, which ends
            // this drain.
            discard(frames.get_mut(), timeouts.silence + timeouts.linger);
            let _ = outbound.push(Out::Done);
            let _ = stream.shutdown(Shutdown::Both);
        }
    }
    let _ = writer.join();
    Ok(())
}

enum End {
    /// The peer went away, failed or stayed silent past a deadline: no
    /// close frame is sent.
    Quiet,
    /// Close with `code`, after `reply` when there is one.
    Close {
        code: CloseCode,
        reply: Option<ResFrame>,
    },
    /// The peer sent a close frame; its code is echoed.
    PeerClosed(Option<CloseFrame>),
    /// The peer did not read fast enough; the writer sends the close.
    Slow,
}

/// The latest unanswered ping payload, shared by a connection's reader and
/// writer. Holding one payload keeps at most one pong pending, however
/// fast pings arrive.
type PongSlot = Mutex<Option<Vec<u8>>>;

fn take_pong(slot: &PongSlot) -> Option<Vec<u8>> {
    slot.lock().unwrap_or_else(PoisonError::into_inner).take()
}

fn read_frames(
    frames: &mut FrameReader<BufReader<Input>>,
    gate: &mut Gate<'_>,
    outbound: &Outbound,
    pong: &PongSlot,
    handler: &mut impl FnMut(Inbound),
    settings: &Settings,
) -> End {
    let timed = frames.get_mut().get_mut().timed();
    timed.deadline = Some(Instant::now() + settings.timeouts.hello);
    timed.silence = Some(Silence::new(settings.timeouts.silence));
    let mut limit = PRE_HELLO_FRAME_BYTES;
    loop {
        let message = match frames.read_message() {
            Ok(message) => message,
            Err(ReadError::Io(_)) => return End::Quiet,
            Err(ReadError::Violation { code, .. }) => {
                let reply = (code == CloseCode::MESSAGE_TOO_BIG).then(|| too_large(limit));
                return End::Close { code, reply };
            }
        };
        let text = match message {
            Message::Text(text) => text,
            Message::Ping(payload) => {
                queue_pong(pong, outbound, payload);
                continue;
            }
            Message::Close(frame) => return End::PeerClosed(frame),
            Message::Pong(_) | Message::Fragment => continue,
        };
        if outbound.is_slow() {
            return End::Slow;
        }
        frames.get_mut().get_mut().timed().deadline = None;
        let verdict = gate.on_text(&text);
        if matches!(verdict, Verdict::Ready(..)) {
            limit = settings.limits.max_frame_bytes;
            frames.set_max_message(limit);
        }
        if let Some(res) = deliver(verdict, outbound, handler) {
            return End::Close {
                code: CloseCode::POLICY_VIOLATION,
                reply: Some(res),
            };
        }
    }
}

/// Stores `payload` as the pending pong, replacing an unsent one, and
/// wakes the writer when no pong was pending.
fn queue_pong(slot: &PongSlot, outbound: &Outbound, payload: Vec<u8>) {
    let pending = slot
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .replace(payload)
        .is_some();
    if !pending {
        let _ = outbound.push(Out::Pong);
    }
}

/// Writes queued frames and a ping every `timeouts.ping`, also while the
/// queue never runs empty. After a close frame it stops writing, waits up
/// to `timeouts.linger` for the reader to finish, then shuts the socket
/// down so the reader stops too. Once the connection is a slow consumer,
/// the next frame written is a close with 1008 and the queued frames are
/// dropped. A failed write shuts the socket down at once, without a close
/// frame.
fn write_frames(
    output: Output,
    rx: &Receiver<Out>,
    pong: &PongSlot,
    queue: &Queue,
    endpoint: Endpoint,
    timeouts: Timeouts,
) {
    let mut w = BufWriter::new(output);
    let mut next_ping = Instant::now() + timeouts.ping;
    loop {
        let out = match rx.recv_timeout(next_ping.saturating_duration_since(Instant::now())) {
            Ok(out) => out,
            Err(RecvTimeoutError::Timeout) => {
                next_ping = Instant::now() + timeouts.ping;
                Out::Ping
            }
            Err(RecvTimeoutError::Disconnected) => return,
        };
        let out = if queue.is_slow() {
            Out::Close(Some(CloseCode::POLICY_VIOLATION))
        } else {
            out
        };
        let written = match out {
            Out::Text(text) => {
                queue.taken();
                ws::write_frame(&mut w, endpoint, Opcode::Text, text.as_bytes())
            }
            Out::Ping => ws::write_frame(&mut w, endpoint, Opcode::Ping, &[]),
            Out::Pong => match take_pong(pong) {
                Some(payload) => ws::write_frame(&mut w, endpoint, Opcode::Pong, &payload),
                None => Ok(()),
            },
            Out::Close(code) => {
                let _ = match code {
                    Some(code) => ws::write_close(&mut w, endpoint, code, ""),
                    None => ws::write_frame(&mut w, endpoint, Opcode::Close, &[]),
                }
                .and_then(|()| w.flush())
                .and_then(|()| w.get_mut().close_notify());
                let _ = w.get_ref().socket().shutdown(Shutdown::Write);
                linger(rx, timeouts.linger);
                let _ = w.get_ref().socket().shutdown(Shutdown::Both);
                return;
            }
            Out::Done => return,
            Out::Slow | Out::Flush => Ok(()),
        };
        let written = written.and_then(|()| {
            let now = Instant::now();
            if now < next_ping {
                return Ok(());
            }
            next_ping = now + timeouts.ping;
            ws::write_frame(&mut w, endpoint, Opcode::Ping, &[])
        });
        if written.and_then(|()| w.flush()).is_err() {
            let _ = w.get_ref().socket().shutdown(Shutdown::Both);
            return;
        }
    }
}

/// Waits until the reader is done or `limit` passes, dropping frames
/// queued after the close.
fn linger(rx: &Receiver<Out>, limit: Duration) {
    let until = Instant::now() + limit;
    while let Ok(out) = rx.recv_timeout(until.saturating_duration_since(Instant::now())) {
        if matches!(out, Out::Done) {
            return;
        }
    }
}

/// Reads and drops input until the peer closes or `limit` passes, so
/// unread input does not turn the close into a reset that loses the frames
/// sent last.
fn discard(input: &mut BufReader<Input>, limit: Duration) {
    let timed = input.get_mut().timed();
    timed.deadline = Some(Instant::now() + limit);
    timed.silence = None;
    let _ = io::copy(input, &mut io::sink());
}

/// The longest single wait on the socket while a deadline or the silence
/// timer runs. A long receive timeout can fire seconds late, so the reader
/// wakes at least this often to check its timers.
const READ_WAIT_MAX: Duration = Duration::from_secs(1);

/// A socket whose reads fail with `TimedOut` once `deadline` or the
/// silence timer runs out, whichever comes first, less than
/// [`READ_WAIT_MAX`] after it. With neither set, reads wait without a
/// limit. A read that starts after the silence timer ran out still returns
/// bytes that have already arrived.
pub(super) struct Timed {
    stream: TcpStream,
    deadline: Option<Instant>,
    silence: Option<Silence>,
}

/// A timer that restarts whenever bytes arrive.
struct Silence {
    limit: Duration,
    until: Instant,
}

impl Silence {
    fn new(limit: Duration) -> Self {
        Self {
            limit,
            until: Instant::now() + limit,
        }
    }
}

impl Timed {
    pub(super) fn new(stream: TcpStream, limit: Duration) -> Self {
        Self {
            stream,
            deadline: Some(Instant::now() + limit),
            silence: None,
        }
    }
}

impl Read for Timed {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        loop {
            let now = Instant::now();
            if self.deadline.is_some_and(|deadline| deadline <= now) {
                return Err(io::ErrorKind::TimedOut.into());
            }
            let silent = self.silence.as_ref().is_some_and(|s| s.until <= now);
            let left = if silent {
                // The reader may have been busy in the handler while bytes
                // arrived. std refuses a zero read timeout, so the last read
                // waits the shortest time it can.
                Some(Duration::from_micros(1))
            } else {
                read_wait(now, self.deadline, self.silence.as_ref().map(|s| s.until))
            };
            self.stream.set_read_timeout(left)?;
            match self.stream.read(buf) {
                Ok(n) => {
                    if n > 0
                        && let Some(silence) = &mut self.silence
                    {
                        silence.until = Instant::now() + silence.limit;
                    }
                    return Ok(n);
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                    ) =>
                {
                    if silent {
                        return Err(io::ErrorKind::TimedOut.into());
                    }
                }
                Err(e) => return Err(e),
            }
        }
    }
}

/// How long one read waits on the socket at `now`.
fn read_wait(
    now: Instant,
    deadline: Option<Instant>,
    silent_at: Option<Instant>,
) -> Option<Duration> {
    [deadline, silent_at]
        .into_iter()
        .flatten()
        .min()
        .map(|until| until.saturating_duration_since(now).min(READ_WAIT_MAX))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_waits_are_capped_at_read_wait_max() {
        let now = Instant::now();
        let at = |ms| Some(now + Duration::from_millis(ms));
        assert_eq!(read_wait(now, at(90_000), None), Some(READ_WAIT_MAX));
        assert_eq!(read_wait(now, None, at(90_000)), Some(READ_WAIT_MAX));
        assert_eq!(
            read_wait(now, at(300), at(90_000)),
            Some(Duration::from_millis(300))
        );
        assert_eq!(
            read_wait(now, at(10_000), at(300)),
            Some(Duration::from_millis(300))
        );
        assert_eq!(read_wait(now, None, None), None);
    }
}
