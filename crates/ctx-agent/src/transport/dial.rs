//! The connect-out dial: TCP, TLS for `wss`, the HTTP upgrade and
//! `agent.hello`; after that the link runs as a listener connection does.

use std::fmt;
use std::io::{self, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::Arc;
use std::time::{Duration, Instant};

use rustls::{CertificateError, ClientConfig, ClientConnection};

use super::conn::{Input, Output, Sockets, Upgraded, run, sockets};
use super::hello::Gate;
use super::tls;
use super::upgrade::{self, HeadError, ResponseError};
use super::ws::Endpoint;
use super::{Inbound, Settings};
use crate::config::WsUrl;
use crate::log;
use crate::protocol::{Frame, Mode};

/// What every dial of one link sends, and its TLS configuration once
/// built.
pub struct Dialer {
    url: WsUrl,
    /// Sent after `Host` and the WebSocket fields of the upgrade request.
    headers: Vec<(String, String)>,
    /// `agent.hello`, the first frame on every connection.
    hello: Frame,
    tls: Option<Arc<ClientConfig>>,
}

impl Dialer {
    pub fn new(url: WsUrl, headers: Vec<(String, String)>, hello: Frame) -> Self {
        Self {
            url,
            headers,
            hello,
            tls: None,
        }
    }

    pub fn url(&self) -> &WsUrl {
        &self.url
    }

    /// Built at the first `wss` dial and kept.
    fn tls_config(&mut self) -> Result<Arc<ClientConfig>, DialError> {
        if let Some(config) = &self.tls {
            return Ok(Arc::clone(config));
        }
        let config = tls::client_config().map_err(DialError::Setup)?;
        self.tls = Some(Arc::clone(&config));
        Ok(config)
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
    /// The certificate is not valid yet by the system clock, which reads
    /// `now`.
    ClockBehind {
        now: String,
    },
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
            Self::ClockBehind { now } => write!(
                f,
                "TLS certificate not yet valid: the system clock reads {now}; set the clock or \
                 wait for NTP"
            ),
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
            let config = dialer.tls_config()?;
            let mut conn = ClientConnection::new(config, name).map_err(DialError::Tls)?;
            handshake(&mut conn, &mut input, &output)?;
            let (reader, writer) = tls::split(conn, input, output);
            (Input::Tls(reader), Output::Tls(writer))
        }
        None => (Input::Plain(input), Output::Plain(output)),
    };
    let key = upgrade::new_key().map_err(DialError::Io)?;
    let headers = dialer
        .headers
        .iter()
        .map(|(name, value)| (name.as_str(), value.as_str()));
    let request = upgrade::client_request(dialer.url.authority(), dialer.url.path(), &key, headers);
    output
        .write_all(request.as_bytes())
        .and_then(|()| output.flush())
        .map_err(DialError::Io)?;
    let mut input = BufReader::new(input);
    let head = upgrade::read_head(&mut input).map_err(DialError::Head)?;
    upgrade::parse_response(&head, &key).map_err(DialError::Upgrade)?;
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
    match e {
        rustls::Error::InvalidCertificate(
            CertificateError::NotValidYet | CertificateError::NotValidYetContext { .. },
        ) => DialError::ClockBehind {
            now: crate::store::now(),
        },
        e => DialError::Tls(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_not_yet_valid_certificate_names_the_clock() {
        let e = tls_error(rustls::Error::InvalidCertificate(
            CertificateError::NotValidYet,
        ));
        assert!(
            e.to_string()
                .starts_with("TLS certificate not yet valid: the system clock reads "),
            "{e}"
        );
        assert!(e.to_string().ends_with("; set the clock or wait for NTP"));
    }
}
