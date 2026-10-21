//! The HTTP/1.1 upgrade that opens a WebSocket: the server's request parser
//! and responses, and the client's request and response check.

use std::fmt;
use std::io::{self, BufRead, Read};

/// The longest request or response head read, empty line included.
pub const MAX_HEAD_BYTES: usize = 8192;

/// The only path that upgrades.
pub const PATH: &str = "/ws";

const GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

/// Why a request does not upgrade, and the response it gets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rejection {
    /// A method other than `GET` or a path other than `/ws`.
    NotFound,
    /// `GET /ws` without a valid upgrade, or a malformed head.
    BadRequest,
    /// `Sec-WebSocket-Version` other than 13.
    UnsupportedVersion,
    /// The connection limit is reached.
    Unavailable,
}

impl Rejection {
    /// The complete response, with an empty body.
    pub fn response(self) -> &'static str {
        match self {
            Self::NotFound => {
                "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            }
            Self::BadRequest => {
                "HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            }
            Self::UnsupportedVersion => {
                "HTTP/1.1 400 Bad Request\r\nSec-WebSocket-Version: 13\r\nContent-Length: 0\r\n\
                 Connection: close\r\n\r\n"
            }
            Self::Unavailable => {
                "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            }
        }
    }
}

impl fmt::Display for Rejection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::NotFound => "not GET /ws",
            Self::BadRequest => "not a valid WebSocket upgrade",
            Self::UnsupportedVersion => "unsupported WebSocket version",
            Self::Unavailable => "connection limit reached",
        })
    }
}

/// A head that could not be read.
#[derive(Debug)]
pub enum HeadError {
    Io(io::Error),
    /// The head is longer than [`MAX_HEAD_BYTES`].
    TooLong,
}

impl fmt::Display for HeadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "cannot read the HTTP head: {e}"),
            Self::TooLong => write!(f, "HTTP head over {MAX_HEAD_BYTES} bytes"),
        }
    }
}

impl std::error::Error for HeadError {}

/// Reads up to and including the empty line that ends an HTTP head. Bytes
/// after it stay in the reader.
pub fn read_head(r: &mut impl BufRead) -> Result<Vec<u8>, HeadError> {
    let mut head = Vec::new();
    loop {
        let line_start = head.len();
        let limit = (MAX_HEAD_BYTES - line_start) as u64;
        let n = (&mut *r)
            .take(limit)
            .read_until(b'\n', &mut head)
            .map_err(HeadError::Io)?;
        if n == 0 || !head.ends_with(b"\n") {
            return Err(if head.len() >= MAX_HEAD_BYTES {
                HeadError::TooLong
            } else {
                HeadError::Io(io::ErrorKind::UnexpectedEof.into())
            });
        }
        if matches!(&head[line_start..], b"\r\n" | b"\n") {
            return Ok(head);
        }
    }
}

/// A head split into its start line and header fields. Every line ends in
/// CRLF, field names are tokens, values hold no control character other
/// than tab, and folded lines are refused.
struct Head<'a> {
    start: &'a str,
    fields: Vec<(&'a [u8], &'a [u8])>,
}

impl<'a> Head<'a> {
    fn parse(bytes: &'a [u8]) -> Option<Self> {
        let body = bytes.strip_suffix(b"\r\n")?;
        if !body.ends_with(b"\r\n") {
            return None;
        }
        let mut lines = body
            .split_inclusive(|&b| b == b'\n')
            .map(|line| line.strip_suffix(b"\r\n"));
        let start = lines.next()??;
        if !start.iter().all(|&b| (b' '..=b'~').contains(&b)) {
            return None;
        }
        let start = std::str::from_utf8(start).ok()?;
        let mut fields = Vec::new();
        for line in lines {
            let line = line?;
            let colon = line.iter().position(|&b| b == b':')?;
            let (name, value) = line.split_at(colon);
            let value = &value[1..];
            let value_ok = value
                .iter()
                .all(|&b| b == b'\t' || (b >= b' ' && b != 0x7F));
            if name.is_empty() || !name.iter().copied().all(is_tchar) || !value_ok {
                return None;
            }
            fields.push((name, trim_ows(value)));
        }
        Some(Self { start, fields })
    }

    /// Every value of the fields named `name`.
    fn values(&self, name: &str) -> impl Iterator<Item = &'a [u8]> {
        self.fields
            .iter()
            .filter(move |(n, _)| n.eq_ignore_ascii_case(name.as_bytes()))
            .map(|(_, v)| *v)
    }

    /// The value of a field that must appear exactly once.
    fn single(&self, name: &str) -> Option<&'a [u8]> {
        let mut values = self.values(name);
        let value = values.next()?;
        values.next().is_none().then_some(value)
    }

    /// Whether the comma-separated lists of the fields named `name` hold
    /// `token`, compared case-insensitively.
    fn lists(&self, name: &str, token: &str) -> bool {
        self.values(name)
            .flat_map(|v| v.split(|&b| b == b','))
            .any(|t| trim_ows(t).eq_ignore_ascii_case(token.as_bytes()))
    }
}

fn trim_ows(mut bytes: &[u8]) -> &[u8] {
    while let [b' ' | b'\t', rest @ ..] = bytes {
        bytes = rest;
    }
    while let [rest @ .., b' ' | b'\t'] = bytes {
        bytes = rest;
    }
    bytes
}

fn is_tchar(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b)
}

/// A valid upgrade request for `/ws`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpgradeRequest {
    /// `Sec-WebSocket-Key`.
    pub key: String,
}

/// Checks a request head read by [`read_head`]. A method other than `GET`
/// or a path other than `/ws` (any query aside) is not found; everything
/// else wrong is a bad request.
pub fn parse_request(head: &[u8]) -> Result<UpgradeRequest, Rejection> {
    let head = Head::parse(head).ok_or(Rejection::BadRequest)?;
    let mut parts = head.start.split(' ');
    let (Some(method), Some(target), Some(version), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(Rejection::BadRequest);
    };
    let path = target.split_once('?').map_or(target, |(path, _)| path);
    if method != "GET" || path != PATH {
        return Err(Rejection::NotFound);
    }
    let upgrade = version == "HTTP/1.1"
        && head.single("host").is_some()
        && head.lists("upgrade", "websocket")
        && head.lists("connection", "upgrade");
    if !upgrade {
        return Err(Rejection::BadRequest);
    }
    let key = head
        .single("sec-websocket-key")
        .and_then(|key| std::str::from_utf8(key).ok())
        .filter(|key| base64_decode(key).is_some_and(|bytes| bytes.len() == 16))
        .ok_or(Rejection::BadRequest)?;
    match head.single("sec-websocket-version") {
        Some(b"13") => {}
        Some(_) => return Err(Rejection::UnsupportedVersion),
        None => return Err(Rejection::BadRequest),
    }
    Ok(UpgradeRequest {
        key: key.to_owned(),
    })
}

/// `Sec-WebSocket-Accept` for a `Sec-WebSocket-Key`.
pub fn accept_key(key: &str) -> String {
    let mut sha1 = ring::digest::Context::new(&ring::digest::SHA1_FOR_LEGACY_USE_ONLY);
    sha1.update(key.as_bytes());
    sha1.update(GUID.as_bytes());
    base64_encode(sha1.finish().as_ref())
}

/// The 101 response accepting `key`.
pub fn switching_response(key: &str) -> String {
    format!(
        "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\
         Sec-WebSocket-Accept: {}\r\n\r\n",
        accept_key(key)
    )
}

/// A fresh `Sec-WebSocket-Key`: 16 random bytes in base64.
pub fn new_key() -> io::Result<String> {
    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes).map_err(io::Error::other)?;
    Ok(base64_encode(&bytes))
}

/// A client's upgrade request. `headers` follow the fixed ones; the caller
/// checks their names and values.
pub fn client_request(host: &str, target: &str, key: &str, headers: &[(&str, &str)]) -> String {
    let mut out = format!(
        "GET {target} HTTP/1.1\r\nHost: {host}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\
         Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n"
    );
    for (name, value) in headers {
        out.push_str(name);
        out.push_str(": ");
        out.push_str(value);
        out.push_str("\r\n");
    }
    out.push_str("\r\n");
    out
}

/// A server response that does not complete the upgrade.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResponseError {
    Malformed,
    /// A status other than 101.
    Status(u16),
    /// `Upgrade` or `Connection` does not name the upgrade.
    NotUpgraded,
    /// `Sec-WebSocket-Accept` does not match the key sent.
    Accept,
    /// The server picked an extension or subprotocol that was not offered.
    Unrequested(&'static str),
}

impl fmt::Display for ResponseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Malformed => f.write_str("malformed HTTP response"),
            Self::Status(status) => write!(f, "server answered HTTP {status}"),
            Self::NotUpgraded => f.write_str("server response does not upgrade to WebSocket"),
            Self::Accept => f.write_str("Sec-WebSocket-Accept does not match the key"),
            Self::Unrequested(field) => write!(f, "server sent {field}, which was not requested"),
        }
    }
}

impl std::error::Error for ResponseError {}

/// Checks a server's response head to a request sent with `key`.
pub fn parse_response(head: &[u8], key: &str) -> Result<(), ResponseError> {
    let head = Head::parse(head).ok_or(ResponseError::Malformed)?;
    let mut parts = head.start.splitn(3, ' ');
    let (Some("HTTP/1.1"), Some(status)) = (parts.next(), parts.next()) else {
        return Err(ResponseError::Malformed);
    };
    if status.len() != 3 {
        return Err(ResponseError::Malformed);
    }
    let status: u16 = status.parse().map_err(|_| ResponseError::Malformed)?;
    if status != 101 {
        return Err(ResponseError::Status(status));
    }
    if !head.lists("upgrade", "websocket") || !head.lists("connection", "upgrade") {
        return Err(ResponseError::NotUpgraded);
    }
    if head.single("sec-websocket-accept") != Some(accept_key(key).as_bytes()) {
        return Err(ResponseError::Accept);
    }
    for field in ["Sec-WebSocket-Extensions", "Sec-WebSocket-Protocol"] {
        if head.values(field).next().is_some() {
            return Err(ResponseError::Unrequested(field));
        }
    }
    Ok(())
}

const BASE64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn base64_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = [
            chunk[0],
            chunk.get(1).copied().unwrap_or(0),
            chunk.get(2).copied().unwrap_or(0),
        ];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(char::from(BASE64[(n >> (18 - 6 * i)) as usize & 0x3F]));
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// Strict padded base64: no whitespace, padding only at the end, and zero
/// bits after the last byte.
fn base64_decode(text: &str) -> Option<Vec<u8>> {
    let bytes = text.as_bytes();
    if !bytes.len().is_multiple_of(4) {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    let quads = bytes.len() / 4;
    for (index, quad) in bytes.chunks(4).enumerate() {
        let pad = quad.iter().rev().take_while(|&&b| b == b'=').count();
        if pad > 2 || (pad > 0 && index + 1 != quads) {
            return None;
        }
        let mut n = 0u32;
        for &b in &quad[..4 - pad] {
            let value = BASE64.iter().position(|&c| c == b)?;
            n = (n << 6) | u32::try_from(value).ok()?;
        }
        n <<= 6 * pad;
        let decoded = n.to_be_bytes();
        let keep = 3 - pad;
        if decoded[1 + keep..].iter().any(|&b| b != 0) {
            return None;
        }
        out.extend_from_slice(&decoded[1..=keep]);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::*;
    use crate::transport::tests::{SAMPLE_ACCEPT, SAMPLE_KEY};

    fn request(lines: &[&str]) -> Vec<u8> {
        let mut head = lines.join("\r\n");
        head.push_str("\r\n\r\n");
        head.into_bytes()
    }

    fn valid() -> Vec<&'static str> {
        vec![
            "GET /ws HTTP/1.1",
            "Host: 127.0.0.1:7420",
            "Upgrade: websocket",
            "Connection: Upgrade",
            "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==",
            "Sec-WebSocket-Version: 13",
        ]
    }

    fn with(replace: &str, line: &'static str) -> Vec<u8> {
        let lines: Vec<_> = valid()
            .into_iter()
            .map(|l| if l.starts_with(replace) { line } else { l })
            .collect();
        request(&lines)
    }

    fn without(prefix: &str) -> Vec<u8> {
        let lines: Vec<_> = valid()
            .into_iter()
            .filter(|l| !l.starts_with(prefix))
            .collect();
        request(&lines)
    }

    #[test]
    fn sample_key_gives_the_sample_accept() {
        assert_eq!(accept_key(SAMPLE_KEY), SAMPLE_ACCEPT);
        assert!(switching_response(SAMPLE_KEY).contains(SAMPLE_ACCEPT));
    }

    #[test]
    fn valid_requests_upgrade() {
        let key = Ok(UpgradeRequest {
            key: SAMPLE_KEY.into(),
        });
        assert_eq!(parse_request(&request(&valid())), key);
        assert_eq!(parse_request(&with("GET", "GET /ws?v=1 HTTP/1.1")), key);
        assert_eq!(
            parse_request(&with("Connection", "connection:keep-alive, UPGRADE")),
            key
        );
        assert_eq!(
            parse_request(&with("Upgrade", "UPGRADE:  WebSocket\t")),
            key
        );
        let mut lines = valid();
        lines.push("Sec-WebSocket-Protocol: chat");
        lines.push("Origin: https://example.com");
        assert_eq!(parse_request(&request(&lines)), key);
    }

    #[test]
    fn other_methods_and_paths_are_not_found() {
        for start in [
            "POST /ws HTTP/1.1",
            "get /ws HTTP/1.1",
            "GET / HTTP/1.1",
            "GET /ws/ HTTP/1.1",
            "GET /wss HTTP/1.1",
            "GET /other HTTP/1.0",
        ] {
            let lines: Vec<_> = valid()
                .into_iter()
                .map(|l| if l.starts_with("GET") { start } else { l })
                .collect();
            assert_eq!(
                parse_request(&request(&lines)),
                Err(Rejection::NotFound),
                "{start}"
            );
        }
    }

    #[test]
    fn bad_upgrades_are_bad_requests() {
        let mut duplicate_key = valid();
        duplicate_key.push("Sec-WebSocket-Key: AAAAAAAAAAAAAAAAAAAAAA==");
        let mut duplicate_host = valid();
        duplicate_host.push("Host: other");
        let mut folded = valid();
        folded.insert(2, " continued");
        for (head, case) in [
            (without("Upgrade"), "no Upgrade"),
            (with("Upgrade", "Upgrade: h2c"), "other Upgrade"),
            (without("Connection"), "no Connection"),
            (
                with("Connection", "Connection: keep-alive"),
                "Connection without upgrade",
            ),
            (without("Host"), "no Host"),
            (request(&duplicate_host), "two Host fields"),
            (without("Sec-WebSocket-Key"), "no key"),
            (request(&duplicate_key), "two keys"),
            (
                with("Sec-WebSocket-Key", "Sec-WebSocket-Key: c2hvcnQ="),
                "short key",
            ),
            (
                with(
                    "Sec-WebSocket-Key",
                    "Sec-WebSocket-Key: not base64!!!!!!!!!!!==",
                ),
                "key",
            ),
            (without("Sec-WebSocket-Version"), "no version"),
            (with("GET", "GET /ws HTTP/1.0"), "HTTP/1.0"),
            (with("GET", "GET  /ws HTTP/1.1"), "two spaces"),
            (with("Host", "Host : x"), "space before colon"),
            (with("Host", "Host: \u{1}"), "control character"),
            (request(&folded), "folded line"),
            (b"GET /ws HTTP/1.1\nHost: x\n\n".to_vec(), "bare LF"),
            (b"\r\n\r\n".to_vec(), "empty"),
        ] {
            assert_eq!(parse_request(&head), Err(Rejection::BadRequest), "{case}");
        }
        assert_eq!(
            parse_request(&with("Sec-WebSocket-Version", "Sec-WebSocket-Version: 8")),
            Err(Rejection::UnsupportedVersion)
        );
        let mut lines = valid();
        lines[4] = "Sec-WebSocket-Key: c2hvcnQ=";
        lines[5] = "Sec-WebSocket-Version: 8";
        assert_eq!(
            parse_request(&request(&lines)),
            Err(Rejection::BadRequest),
            "the key is checked before the version"
        );
        assert!(
            Rejection::UnsupportedVersion
                .response()
                .contains("Sec-WebSocket-Version: 13")
        );
    }

    #[test]
    fn heads_end_at_the_empty_line() {
        let mut input = request(&valid());
        input.extend_from_slice(b"\x81\x80rest");
        let mut reader = io::BufReader::new(input.as_slice());
        assert_eq!(read_head(&mut reader).expect("head"), request(&valid()));
        let mut rest = Vec::new();
        reader.read_to_end(&mut rest).expect("rest");
        assert_eq!(rest, b"\x81\x80rest");

        let long = format!(
            "GET /ws HTTP/1.1\r\nX: {}\r\n\r\n",
            "a".repeat(MAX_HEAD_BYTES)
        );
        let mut reader = io::BufReader::new(long.as_bytes());
        assert_matches!(read_head(&mut reader), Err(HeadError::TooLong));
        let mut reader = io::BufReader::new(&b"GET /ws HTTP/1.1\r\n"[..]);
        assert_matches!(read_head(&mut reader), Err(HeadError::Io(_)));
    }

    #[test]
    fn client_request_round_trips_through_the_server_checks() {
        let text = client_request("h:1", "/ws", SAMPLE_KEY, &[("X-Ctx-Agent-Id", "kvm")]);
        assert_eq!(
            parse_request(text.as_bytes()),
            Ok(UpgradeRequest {
                key: SAMPLE_KEY.into()
            })
        );
        assert!(text.contains("\r\nX-Ctx-Agent-Id: kvm\r\n"));
        assert_eq!(
            parse_response(switching_response(SAMPLE_KEY).as_bytes(), SAMPLE_KEY),
            Ok(())
        );
    }

    #[test]
    fn bad_responses_are_refused() {
        let ok = switching_response(SAMPLE_KEY);
        let other_key = new_key().expect("random key");
        assert_eq!(
            parse_response(ok.as_bytes(), &other_key),
            Err(ResponseError::Accept)
        );
        assert_eq!(
            parse_response(Rejection::Unavailable.response().as_bytes(), SAMPLE_KEY),
            Err(ResponseError::Status(503))
        );
        let extension = ok.replace("\r\n\r\n", "\r\nSec-WebSocket-Extensions: x\r\n\r\n");
        assert_eq!(
            parse_response(extension.as_bytes(), SAMPLE_KEY),
            Err(ResponseError::Unrequested("Sec-WebSocket-Extensions"))
        );
        let no_upgrade = ok.replace("Upgrade: websocket\r\n", "");
        assert_eq!(
            parse_response(no_upgrade.as_bytes(), SAMPLE_KEY),
            Err(ResponseError::NotUpgraded)
        );
        assert_eq!(
            parse_response(b"HTTP/1.1 1010 x\r\n\r\n", SAMPLE_KEY),
            Err(ResponseError::Malformed)
        );
    }

    #[test]
    fn base64_round_trips_and_is_strict() {
        for len in 0u8..20 {
            let bytes: Vec<u8> = (0..len)
                .map(|i| i.wrapping_mul(37).wrapping_add(11))
                .collect();
            let text = base64_encode(&bytes);
            assert_eq!(base64_decode(&text), Some(bytes), "{text}");
        }
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        for bad in ["Zm8", "Zm9=", "Z===", "Zm==Zm8=", "Zm8 ", "Zm8!"] {
            assert_eq!(base64_decode(bad), None, "{bad}");
        }
        assert_eq!(new_key().expect("random key").len(), 24);
    }
}
