//! WebSocket framing (RFC 6455): text messages, continuation, ping, pong and
//! close. No extension is ever negotiated, so every RSV bit must be clear.
//! Binary messages are refused.

use std::fmt;
use std::io::{self, Read, Write};

/// Which side of the connection this end is. Clients mask every frame they
/// send; servers never do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Endpoint {
    Server,
    Client,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Opcode {
    Continuation,
    Text,
    Binary,
    Close,
    Ping,
    Pong,
}

impl Opcode {
    fn from_bits(bits: u8) -> Option<Self> {
        match bits {
            0x0 => Some(Self::Continuation),
            0x1 => Some(Self::Text),
            0x2 => Some(Self::Binary),
            0x8 => Some(Self::Close),
            0x9 => Some(Self::Ping),
            0xA => Some(Self::Pong),
            _ => None,
        }
    }

    fn bits(self) -> u8 {
        match self {
            Self::Continuation => 0x0,
            Self::Text => 0x1,
            Self::Binary => 0x2,
            Self::Close => 0x8,
            Self::Ping => 0x9,
            Self::Pong => 0xA,
        }
    }

    fn is_control(self) -> bool {
        matches!(self, Self::Close | Self::Ping | Self::Pong)
    }
}

/// A close status code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CloseCode(pub u16);

impl CloseCode {
    pub const NORMAL: Self = Self(1000);
    pub const PROTOCOL_ERROR: Self = Self(1002);
    pub const UNSUPPORTED_DATA: Self = Self(1003);
    pub const INVALID_PAYLOAD: Self = Self(1007);
    pub const POLICY_VIOLATION: Self = Self(1008);
    pub const MESSAGE_TOO_BIG: Self = Self(1009);

    /// Codes a peer may put on the wire: the defined ones, the registered
    /// ones, and the ranges reserved for libraries and applications.
    fn may_be_sent(self) -> bool {
        matches!(self.0, 1000..=1003 | 1007..=1014 | 3000..=4999)
    }
}

impl fmt::Display for CloseCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// The payload of a close frame that carries one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CloseFrame {
    pub code: CloseCode,
    pub reason: String,
}

/// The largest payload of a control frame.
pub const MAX_CONTROL_PAYLOAD: usize = 125;

/// What [`FrameReader::read_message`] read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Message {
    /// A complete text message, reassembled from its fragments.
    Text(String),
    Ping(Vec<u8>),
    Pong(Vec<u8>),
    /// `None` when the close frame has no payload.
    Close(Option<CloseFrame>),
    /// A fragment of a text message that is not complete yet.
    Fragment,
}

/// A failed read. After either variant the stream is unusable.
#[derive(Debug)]
pub enum ReadError {
    Io(io::Error),
    /// The peer broke the protocol; the connection closes with `code`.
    Violation {
        code: CloseCode,
        reason: &'static str,
    },
}

impl From<io::Error> for ReadError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl fmt::Display for ReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "read failed: {e}"),
            Self::Violation { code, reason } => write!(f, "{reason} (close {code})"),
        }
    }
}

impl std::error::Error for ReadError {}

fn violation<T>(code: CloseCode, reason: &'static str) -> Result<T, ReadError> {
    Err(ReadError::Violation { code, reason })
}

struct Header {
    fin: bool,
    rsv: u8,
    opcode: u8,
    mask: Option<[u8; 4]>,
    len: u64,
}

/// Reads frames and reassembles fragmented text messages of at most
/// `max_message` bytes.
pub struct FrameReader<R> {
    inner: R,
    endpoint: Endpoint,
    max_message: u64,
    partial: Option<Vec<u8>>,
}

impl<R: Read> FrameReader<R> {
    pub fn new(inner: R, endpoint: Endpoint, max_message: u64) -> Self {
        Self {
            inner,
            endpoint,
            max_message,
            partial: None,
        }
    }

    pub fn get_mut(&mut self) -> &mut R {
        &mut self.inner
    }

    /// Sets the message size limit for the messages that start after this.
    pub fn set_max_message(&mut self, max_message: u64) {
        self.max_message = max_message;
    }

    /// Reads one frame. Control frames are returned as they arrive, also
    /// between the fragments of a text message.
    pub fn read_message(&mut self) -> Result<Message, ReadError> {
        let header = self.read_header()?;
        if header.rsv != 0 {
            return violation(CloseCode::PROTOCOL_ERROR, "reserved bits set");
        }
        let Some(opcode) = Opcode::from_bits(header.opcode) else {
            return violation(CloseCode::PROTOCOL_ERROR, "unknown opcode");
        };
        match (self.endpoint, header.mask.is_some()) {
            (Endpoint::Server, false) => {
                return violation(CloseCode::PROTOCOL_ERROR, "client frame is not masked");
            }
            (Endpoint::Client, true) => {
                return violation(CloseCode::PROTOCOL_ERROR, "server frame is masked");
            }
            _ => {}
        }
        if opcode.is_control() {
            if !header.fin {
                return violation(CloseCode::PROTOCOL_ERROR, "fragmented control frame");
            }
            if header.len > MAX_CONTROL_PAYLOAD as u64 {
                return violation(CloseCode::PROTOCOL_ERROR, "control frame over 125 bytes");
            }
            let mut payload = Vec::new();
            self.read_payload(&mut payload, header.len, header.mask)?;
            return match opcode {
                Opcode::Ping => Ok(Message::Ping(payload)),
                Opcode::Pong => Ok(Message::Pong(payload)),
                _ => parse_close(&payload).map(Message::Close),
            };
        }
        let mut buf = match (opcode, self.partial.take()) {
            (Opcode::Continuation, Some(buf)) => buf,
            (Opcode::Continuation, None) => {
                return violation(CloseCode::PROTOCOL_ERROR, "continuation without a message");
            }
            (_, Some(_)) => {
                return violation(
                    CloseCode::PROTOCOL_ERROR,
                    "new message inside a fragmented message",
                );
            }
            (Opcode::Binary, None) => {
                return violation(
                    CloseCode::UNSUPPORTED_DATA,
                    "binary messages are not accepted",
                );
            }
            (_, None) => Vec::new(),
        };
        if header.len > self.max_message.saturating_sub(buf.len() as u64) {
            return violation(CloseCode::MESSAGE_TOO_BIG, "message over the size limit");
        }
        self.read_payload(&mut buf, header.len, header.mask)?;
        if !header.fin {
            self.partial = Some(buf);
            return Ok(Message::Fragment);
        }
        match String::from_utf8(buf) {
            Ok(text) => Ok(Message::Text(text)),
            Err(_) => violation(
                CloseCode::INVALID_PAYLOAD,
                "text message is not valid UTF-8",
            ),
        }
    }

    fn read_header(&mut self) -> Result<Header, ReadError> {
        let mut head = [0u8; 2];
        self.inner.read_exact(&mut head)?;
        let [b0, b1] = head;
        let len = match b1 & 0x7F {
            126 => {
                let mut ext = [0u8; 2];
                self.inner.read_exact(&mut ext)?;
                u64::from(u16::from_be_bytes(ext))
            }
            127 => {
                let mut ext = [0u8; 8];
                self.inner.read_exact(&mut ext)?;
                let len = u64::from_be_bytes(ext);
                if len >> 63 != 0 {
                    return violation(CloseCode::PROTOCOL_ERROR, "payload length over 2^63");
                }
                len
            }
            short => u64::from(short),
        };
        let mask = if b1 & 0x80 == 0 {
            None
        } else {
            let mut key = [0u8; 4];
            self.inner.read_exact(&mut key)?;
            Some(key)
        };
        Ok(Header {
            fin: b0 & 0x80 != 0,
            rsv: b0 & 0x70,
            opcode: b0 & 0x0F,
            mask,
            len,
        })
    }

    /// Appends `len` payload bytes to `buf`, unmasked. The buffer grows as
    /// bytes arrive, so a peer announcing a large frame and sending little
    /// costs little memory.
    fn read_payload(
        &mut self,
        buf: &mut Vec<u8>,
        len: u64,
        mask: Option<[u8; 4]>,
    ) -> Result<(), ReadError> {
        let start = buf.len();
        let got = (&mut self.inner).take(len).read_to_end(buf)?;
        if (got as u64) < len {
            return Err(ReadError::Io(io::ErrorKind::UnexpectedEof.into()));
        }
        if let Some(key) = mask {
            apply_mask(&mut buf[start..], key);
        }
        Ok(())
    }
}

fn apply_mask(bytes: &mut [u8], key: [u8; 4]) {
    for (byte, k) in bytes.iter_mut().zip(key.iter().cycle()) {
        *byte ^= k;
    }
}

fn parse_close(payload: &[u8]) -> Result<Option<CloseFrame>, ReadError> {
    let [hi, lo, reason @ ..] = payload else {
        return if payload.is_empty() {
            Ok(None)
        } else {
            violation(CloseCode::PROTOCOL_ERROR, "close payload of one byte")
        };
    };
    let code = CloseCode(u16::from_be_bytes([*hi, *lo]));
    if !code.may_be_sent() {
        return violation(CloseCode::PROTOCOL_ERROR, "invalid close code");
    }
    match std::str::from_utf8(reason) {
        Ok(reason) => Ok(Some(CloseFrame {
            code,
            reason: reason.to_owned(),
        })),
        Err(_) => violation(
            CloseCode::INVALID_PAYLOAD,
            "close reason is not valid UTF-8",
        ),
    }
}

/// Writes one unfragmented frame; a client masks it with a fresh random
/// key. The caller flushes.
pub fn write_frame(
    w: &mut impl Write,
    endpoint: Endpoint,
    opcode: Opcode,
    payload: &[u8],
) -> io::Result<()> {
    let mut head = [0u8; 14];
    head[0] = 0x80 | opcode.bits();
    let mut n = 2;
    let len = payload.len() as u64;
    if let Ok(short @ 0..=125) = u8::try_from(len) {
        head[1] = short;
    } else if let Ok(medium) = u16::try_from(len) {
        head[1] = 126;
        head[2..4].copy_from_slice(&medium.to_be_bytes());
        n = 4;
    } else {
        head[1] = 127;
        head[2..10].copy_from_slice(&len.to_be_bytes());
        n = 10;
    }
    match endpoint {
        Endpoint::Server => {
            w.write_all(&head[..n])?;
            w.write_all(payload)
        }
        Endpoint::Client => {
            let mut key = [0u8; 4];
            getrandom::fill(&mut key).map_err(io::Error::other)?;
            head[1] |= 0x80;
            head[n..n + 4].copy_from_slice(&key);
            let mut frame = Vec::with_capacity(n + 4 + payload.len());
            frame.extend_from_slice(&head[..n + 4]);
            let start = frame.len();
            frame.extend_from_slice(payload);
            apply_mask(&mut frame[start..], key);
            w.write_all(&frame)
        }
    }
}

/// Writes a close frame with `code` and a reason cut to fit a control
/// frame.
pub fn write_close(
    w: &mut impl Write,
    endpoint: Endpoint,
    code: CloseCode,
    reason: &str,
) -> io::Result<()> {
    let mut payload = code.0.to_be_bytes().to_vec();
    let end = reason.floor_char_boundary(MAX_CONTROL_PAYLOAD - 2);
    payload.extend_from_slice(&reason.as_bytes()[..end]);
    write_frame(w, endpoint, Opcode::Close, &payload)
}

#[cfg(test)]
pub(crate) mod tests {
    use std::assert_matches;

    use super::*;

    const KEY: [u8; 4] = [0x37, 0xfa, 0x21, 0x3d];

    /// A raw frame; `mask` masks the payload with [`KEY`].
    pub(crate) fn raw(fin: bool, rsv: u8, opcode: u8, mask: bool, payload: &[u8]) -> Vec<u8> {
        let mut out = vec![(u8::from(fin) << 7) | (rsv << 4) | opcode];
        let mask_bit = if mask { 0x80 } else { 0 };
        let len = payload.len();
        if len < 126 {
            out.push(mask_bit | u8::try_from(len).expect("short length"));
        } else if let Ok(len) = u16::try_from(len) {
            out.push(mask_bit | 0x7E);
            out.extend_from_slice(&len.to_be_bytes());
        } else {
            out.push(mask_bit | 0x7F);
            out.extend_from_slice(&(len as u64).to_be_bytes());
        }
        let mut body = payload.to_vec();
        if mask {
            out.extend_from_slice(&KEY);
            apply_mask(&mut body, KEY);
        }
        out.extend_from_slice(&body);
        out
    }

    fn server_reads(bytes: &[u8], max: u64) -> Vec<Result<Message, ReadError>> {
        let mut reader = FrameReader::new(bytes, Endpoint::Server, max);
        let mut out = Vec::new();
        loop {
            let next = reader.read_message();
            let stop = next.is_err();
            out.push(next);
            if stop {
                return out;
            }
        }
    }

    fn violation_code(bytes: &[u8], max: u64) -> u16 {
        match server_reads(bytes, max).pop() {
            Some(Err(ReadError::Violation { code, .. })) => code.0,
            other => unreachable!("expected a violation, got {other:?}"),
        }
    }

    #[test]
    fn masked_text_is_unmasked() {
        let reads = server_reads(&raw(true, 0, 1, true, b"{\"a\":1}"), 1024);
        assert_matches!(&reads[0], Ok(Message::Text(t)) if t == "{\"a\":1}");
        assert_matches!(&reads[1], Err(ReadError::Io(e)) if e.kind() == io::ErrorKind::UnexpectedEof);
    }

    #[test]
    fn fragments_reassemble_around_control_frames() {
        let mut bytes = raw(false, 0, 1, true, "{\"t\":\"ñ".as_bytes());
        bytes.extend(raw(true, 0, 9, true, b"hi"));
        bytes.extend(raw(false, 0, 0, true, &"é".as_bytes()[..1]));
        bytes.extend(raw(true, 0, 0, true, &"é\"}".as_bytes()[1..]));
        let reads = server_reads(&bytes, 1024);
        assert_matches!(&reads[0], Ok(Message::Fragment));
        assert_matches!(&reads[1], Ok(Message::Ping(p)) if p == b"hi");
        assert_matches!(&reads[2], Ok(Message::Fragment));
        assert_matches!(&reads[3], Ok(Message::Text(t)) if t == "{\"t\":\"ñé\"}");
    }

    #[test]
    fn framing_violations_close_with_their_codes() {
        let text = |fin, rsv, op, mask| raw(fin, rsv, op, mask, b"x");
        for (bytes, code, case) in [
            (text(true, 0, 1, false), 1002, "unmasked client frame"),
            (text(true, 4, 1, true), 1002, "rsv1"),
            (text(true, 1, 1, true), 1002, "rsv3"),
            (text(true, 0, 3, true), 1002, "reserved data opcode"),
            (text(true, 0, 0xB, true), 1002, "reserved control opcode"),
            (text(false, 0, 9, true), 1002, "fragmented ping"),
            (
                raw(true, 0, 9, true, &[0; 126]),
                1002,
                "ping over 125 bytes",
            ),
            (
                text(true, 0, 0, true),
                1002,
                "continuation without a message",
            ),
            (
                [text(false, 0, 1, true), text(true, 0, 1, true)].concat(),
                1002,
                "text inside a fragmented message",
            ),
            (text(true, 0, 2, true), 1003, "binary"),
            (
                [text(false, 0, 1, true), text(true, 0, 2, true)].concat(),
                1002,
                "binary inside a fragmented message",
            ),
            (raw(true, 0, 1, true, &[0xC3, 0x28]), 1007, "invalid UTF-8"),
            (raw(true, 0, 1, true, &[0xC3]), 1007, "truncated UTF-8"),
            (raw(true, 0, 8, true, &[3]), 1002, "one-byte close payload"),
            (
                raw(true, 0, 8, true, &[0x03, 0xED]),
                1002,
                "close code 1005",
            ),
            (
                raw(true, 0, 8, true, &[0x03, 0xE8, 0xFF]),
                1007,
                "close reason",
            ),
        ] {
            assert_eq!(violation_code(&bytes, 1024), code, "{case}");
        }
    }

    #[test]
    fn length_with_the_top_bit_set_is_refused() {
        let mut bytes = vec![0x81, 0x80 | 127];
        bytes.extend_from_slice(&(1u64 << 63).to_be_bytes());
        bytes.extend_from_slice(&KEY);
        assert_eq!(violation_code(&bytes, u64::MAX), 1002);
    }

    #[test]
    fn oversize_messages_fail_before_their_payload_is_read() {
        assert_eq!(
            violation_code(&raw(true, 0, 1, true, &[b'a'; 11]), 10),
            1009
        );
        let mut bytes = raw(true, 0, 1, true, &[b'a'; 10]);
        bytes.extend(raw(false, 0, 1, true, &[b'a'; 6]));
        bytes.extend(raw(true, 0, 0, true, &[b'a'; 5]));
        let reads = server_reads(&bytes, 10);
        assert_matches!(&reads[0], Ok(Message::Text(t)) if t.len() == 10);
        assert_matches!(&reads[1], Ok(Message::Fragment));
        assert_matches!(
            &reads[2],
            Err(ReadError::Violation { code, .. }) if *code == CloseCode::MESSAGE_TOO_BIG
        );
        let mut header_only = vec![0x81, 0x80 | 127];
        header_only.extend_from_slice(&(1u64 << 40).to_be_bytes());
        header_only.extend_from_slice(&KEY);
        assert_eq!(violation_code(&header_only, 8 << 20), 1009);
    }

    #[test]
    fn close_frames_parse() {
        let reads = server_reads(&raw(true, 0, 8, true, &[]), 16);
        assert_matches!(&reads[0], Ok(Message::Close(None)));
        let reads = server_reads(&raw(true, 0, 8, true, b"\x0f\xa0bye"), 16);
        assert_matches!(
            &reads[0],
            Ok(Message::Close(Some(CloseFrame { code: CloseCode(4000), reason }))) if reason == "bye"
        );
    }

    #[test]
    fn written_frames_read_back_on_the_other_side() {
        for len in [0, 125, 126, 65_535, 65_536] {
            let payload = vec![b'x'; len];
            let mut wire = Vec::new();
            write_frame(&mut wire, Endpoint::Client, Opcode::Text, &payload).expect("write");
            assert_ne!(wire[1] & 0x80, 0, "client frames are masked");
            let mut reader = FrameReader::new(wire.as_slice(), Endpoint::Server, 1 << 20);
            assert_matches!(reader.read_message(), Ok(Message::Text(t)) if t.len() == len);

            let mut wire = Vec::new();
            write_frame(&mut wire, Endpoint::Server, Opcode::Text, &payload).expect("write");
            assert_eq!(wire[1] & 0x80, 0, "server frames are not masked");
            let mut reader = FrameReader::new(wire.as_slice(), Endpoint::Client, 1 << 20);
            assert_matches!(reader.read_message(), Ok(Message::Text(t)) if t.len() == len);
        }
        let mut wire = Vec::new();
        write_close(
            &mut wire,
            Endpoint::Server,
            CloseCode::POLICY_VIOLATION,
            &"é".repeat(100),
        )
        .expect("write");
        assert_eq!(wire.len(), 2 + 124);
        let mut reader = FrameReader::new(wire.as_slice(), Endpoint::Client, 16);
        assert_matches!(
            reader.read_message(),
            Ok(Message::Close(Some(CloseFrame { code: CloseCode::POLICY_VIOLATION, reason })))
                if reason.len() == 122
        );
    }

    #[test]
    fn a_client_refuses_masked_server_frames() {
        let frame = raw(true, 0, 1, true, b"x");
        let mut reader = FrameReader::new(frame.as_slice(), Endpoint::Client, 16);
        assert_matches!(
            reader.read_message(),
            Err(ReadError::Violation {
                code: CloseCode::PROTOCOL_ERROR,
                ..
            })
        );
    }
}
