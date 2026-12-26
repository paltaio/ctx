//! The connect-out dial: TCP, TLS for `wss`, the HTTP upgrade and
//! `agent.hello`; after that the link runs as a listener connection does.

use std::fmt;
use std::io::{self, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant};

use rustls::ClientConnection;

use super::conn::{Input, Output, Sockets, Upgraded, run, sockets};
use super::hello::Gate;
use super::tls;
use super::upgrade::{self, HeadError, ResponseError};
use super::ws::Endpoint;
use super::{Inbound, Settings};
use crate::ClockBehind;
use crate::config::WsUrl;
use crate::log;
use crate::protocol::{Frame, Mode};

/// What every dial of one link sends.
pub struct Dialer {
    url: WsUrl,
    /// Sent after `Host` and the WebSocket fields of the upgrade request.
    headers: Vec<(String, String)>,
    /// `agent.hello`, the first frame on every connection.
    hello: Frame,
}

impl Dialer {
    pub fn new(url: WsUrl, headers: Vec<(String, String)>, hello: Frame) -> Self {
        Self {
            url,
            headers,
            hello,
        }
    }

    pub fn url(&self) -> &WsUrl {
        &self.url
    }
}

/// A dial that did not reach an upgraded connection.
#[derive(Debug)]
pub enum DialError {
    Resolve(io::Error),
    /// Every address of the host failed; the error is the last one's.
    Connect(io::Error),
    /// The TLS configuration could not be built.
    Setup(rustls::Error),
    Tls(rustls::Error),
    ClockBehind(ClockBehind),
    Io(io::Error),
    Head(HeadError),
    Upgrade(ResponseError),
}

impl fmt::Display for DialError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Resolve(e) => write!(f, "cannot resolve the host: {e}"),
            Self::Connect(e) => write!(f, "cannot connect: {e}"),
            Self::Setup(e) => write!(f, "cannot set up TLS: {e}"),
            Self::Tls(e) => write!(f, "TLS handshake failed: {e}"),
            Self::ClockBehind(e) => write!(f, "{e}"),
            Self::Io(e) => write!(f, "connection failed: {e}"),
            Self::Head(e) => write!(f, "{e}"),
            Self::Upgrade(e) => write!(f, "upgrade refused: {e}"),
        }
    }
}

impl std::error::Error for DialError {}

/// Dials the URL and, once the server accepts the upgrade, sends
/// `agent.hello` and serves the connection on the calling thread until it
/// ends, under the rules of a listener connection except the token check.
///
/// Each address of the host gets the hello timeout to connect; TLS and the
/// HTTP response then get the hello timeout together. `handler` hears
/// nothing before the upgrade succeeds, and [`Inbound::Closed`] last after
/// it. Returns how long the connection was up.
pub fn dial(
    dialer: &mut Dialer,
    settings: &Settings,
    mut handler: impl FnMut(Inbound),
) -> Result<Duration, DialError> {
    let stream = connect(&dialer.url, settings.timeouts.hello)?;
    let Sockets {
        control,
        mut input,
        output,
    } = sockets(stream, settings.timeouts).map_err(DialError::Io)?;
    let (input, mut output) = match dialer.url.server_name().cloned() {
        Some(name) => {
            let config = crate::tls::client_config().map_err(DialError::Setup)?;
            let mut conn = ClientConnection::new(config, name).map_err(DialError::Tls)?;
            handshake(&mut conn, &mut input, &output)?;
            let (reader, writer) = tls::split(conn, input, output);
            (Input::Tls(reader), Output::Tls(writer))
        }
        None => (Input::Plain(input), Output::Plain(output)),
    };
    let (host, path) = (dialer.url.authority(), dialer.url.path());
    let input = ask_upgrade(input, &mut output, host, path, &dialer.headers)?;
    let up = Instant::now();
    log::info(format_args!("connect-out link to {} is up", dialer.url));
    let upgraded = Upgraded {
        socket: control,
        input,
        output,
        endpoint: Endpoint::Client,
    };
    let gate = Gate::new(Mode::Connect, None, settings.limits);
    let ran = run(upgraded, gate, Some(&dialer.hello), settings, &mut handler);
    handler(Inbound::Closed);
    ran.map_err(DialError::Io)?;
    Ok(up.elapsed())
}

/// Sends the upgrade request and checks the answer. Bytes the server sent
/// after it wait in the returned buffer.
pub(super) fn ask_upgrade(
    input: Input,
    output: &mut Output,
    host: &str,
    path: &str,
    headers: &[(String, String)],
) -> Result<BufReader<Input>, DialError> {
    let key = upgrade::new_key().map_err(DialError::Io)?;
    let headers = headers
        .iter()
        .map(|(name, value)| (name.as_str(), value.as_str()));
    let request = upgrade::client_request(host, path, &key, headers);
    output
        .write_all(request.as_bytes())
        .and_then(|()| output.flush())
        .map_err(DialError::Io)?;
    let mut input = BufReader::new(input);
    let head = upgrade::read_head(&mut input).map_err(DialError::Head)?;
    upgrade::parse_response(&head, &key).map_err(DialError::Upgrade)?;
    Ok(input)
}

/// Connects to the host's addresses in turn until one answers.
fn connect(url: &WsUrl, limit: Duration) -> Result<TcpStream, DialError> {
    let addrs = (url.host(), url.port())
        .to_socket_addrs()
        .map_err(DialError::Resolve)?;
    let mut last = None;
    for addr in addrs {
        match TcpStream::connect_timeout(&addr, limit) {
            Ok(stream) => return Ok(stream),
            Err(e) => last = Some(e),
        }
    }
    Err(DialError::Connect(last.unwrap_or_else(|| {
        io::Error::new(io::ErrorKind::NotFound, "the host has no address")
    })))
}

/// Runs the TLS handshake, reading through `input` and writing to
/// `socket`.
fn handshake(
    conn: &mut ClientConnection,
    input: &mut impl Read,
    mut socket: &TcpStream,
) -> Result<(), DialError> {
    loop {
        while conn.wants_write() {
            conn.write_tls(&mut socket).map_err(DialError::Io)?;
        }
        if !conn.is_handshaking() {
            return Ok(());
        }
        if conn.read_tls(input).map_err(DialError::Io)? == 0 {
            return Err(DialError::Io(io::ErrorKind::UnexpectedEof.into()));
        }
        if let Err(e) = conn.process_new_packets() {
            // Best effort: send the alert that names the failure.
            while conn.wants_write() && conn.write_tls(&mut socket).is_ok() {}
            return Err(tls_error(e));
        }
    }
}

fn tls_error(e: rustls::Error) -> DialError {
    match ClockBehind::of(&e) {
        Some(clock) => DialError::ClockBehind(clock),
        None => DialError::Tls(e),
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use rustls::CertificateError;

    use super::*;

    #[test]
    fn a_not_yet_valid_certificate_names_the_clock() {
        let certificate = |e| tls_error(rustls::Error::InvalidCertificate(e));
        assert_matches!(
            certificate(CertificateError::NotValidYet),
            DialError::ClockBehind(_)
        );
        assert_matches!(certificate(CertificateError::Expired), DialError::Tls(_));
    }
}
