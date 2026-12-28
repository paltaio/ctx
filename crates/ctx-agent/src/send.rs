//! `ctx-agent send`: gives one message from a program on this device to a
//! session of the running `serve`, marked as an event.

use std::fmt;
use std::io::{self, Read};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::path::Path;
use std::time::Duration;

use serde_json::Value;

use crate::config::{ConfigFile, Reader, SOCKET_ADDR_EXPECTED};
use crate::protocol::{
    Content, ErrorCode, ErrorReason, Hello, Origin, PROTO_VERSION, Request, SessionList,
    SessionListOk, SessionRow, SessionSend, decode_data, wire_name,
};
use crate::token::{Token, TokenError};
use crate::transport::upgrade::ResponseError;
use crate::transport::{Client, DialError};

/// Bytes of one message.
const MAX_TEXT_BYTES: usize = 32 << 10;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
/// From the connect until the last answer. A send can wait for a worker to
/// exit, which takes up to 5 s, and for the next one to start.
const ANSWER_TIMEOUT: Duration = Duration::from_secs(30);
/// Sessions an error lists.
const MAX_LISTED: usize = 10;

/// Why a message was not accepted, or not known to be. The text of the
/// message and the token are never part of it.
#[derive(Debug)]
pub struct SendError {
    usage: bool,
    message: String,
}

impl SendError {
    /// A usage or configuration error; nothing was sent.
    pub fn is_usage(&self) -> bool {
        self.usage
    }
}

impl fmt::Display for SendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for SendError {}

fn usage(message: impl fmt::Display) -> SendError {
    SendError {
        usage: true,
        message: single_line(&message.to_string()),
    }
}

fn undelivered(message: impl fmt::Display) -> SendError {
    SendError {
        usage: false,
        message: single_line(&message.to_string()),
    }
}

/// Flattens line breaks so every error stays on one line of stderr.
fn single_line(text: &str) -> String {
    text.replace(['\r', '\n'], " ")
}

/// Sends `text`, or stdin when it is `-`, to the session with the id or
/// title `session`. Returns once the session has it on disk.
pub fn run(
    config: Option<&Path>,
    listen: Option<SocketAddr>,
    session: &str,
    text: &str,
) -> Result<(), SendError> {
    if session.is_empty() {
        return Err(usage("the session is empty"));
    }
    let arg_text = (text != "-")
        .then(|| check_text(text.as_bytes()))
        .transpose()?;
    let config_env = std::env::var_os("CTX_AGENT_CONFIG");
    let config = config.or_else(|| config_env.as_deref().map(Path::new));
    let listen = match listen {
        Some(addr) => Some(addr),
        None => std::env::var_os("CTX_AGENT_LISTEN")
            .map(|value| {
                value
                    .to_str()
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| usage(format!("CTX_AGENT_LISTEN: {SOCKET_ADDR_EXPECTED}")))
            })
            .transpose()?,
    };
    let file = ConfigFile::locate(config, Reader::Supervisor).map_err(usage)?;
    let start = file.load().map_err(usage)?.start;
    let path = file.path().display();
    if listen.is_none() && !start.listen.enabled {
        return Err(usage(format!(
            "the listener is off; set listen.enabled = true in {path} and restart serve"
        )));
    }
    let token = Token::load(&Token::path(file.dir())).map_err(|e| match &e {
        TokenError::Read { source, .. } if source.kind() == io::ErrorKind::NotFound => {
            usage(format!("{e}; serve keeps its token beside its config file"))
        }
        _ => usage(e),
    })?;
    let text = match arg_text {
        Some(text) => text,
        None => read_stdin()?,
    };
    let addr = reachable(listen.unwrap_or(start.listen.addr));
    let max_message = start.limits.max_frame_bytes;
    let mut client =
        Client::open(addr, CONNECT_TIMEOUT, ANSWER_TIMEOUT, max_message).map_err(|e| match e {
            DialError::Connect(e) if listen.is_some() => undelivered(format!(
                "cannot reach serve at {addr}: {e}. Start ctx-agent serve or check the address \
                 in --listen or CTX_AGENT_LISTEN"
            )),
            DialError::Connect(e) => undelivered(format!(
                "cannot reach serve at {addr}: {e}; start `ctx-agent serve`, or set listen.addr \
                 in {path} to the address it listens on"
            )),
            DialError::Upgrade(ResponseError::Status(503)) => undelivered(format!(
                "serve at {addr} has no connection free (limits.max_connections)"
            )),
            e => undelivered(format!("no answer from serve at {addr}: {e}")),
        })?;
    let hello = Hello {
        proto: vec![PROTO_VERSION],
        token: Some(token.expose().to_owned()),
        client: None,
        deltas: false,
    };
    call(&mut client, &Request::Hello(hello))?;
    let rows = call(&mut client, &Request::SessionList(SessionList::All))?;
    let rows = decode_data::<SessionListOk>(rows).map_err(undelivered)?;
    let send = Request::SessionSend(SessionSend {
        session: find(session, &rows.sessions)?,
        input: Content::Text(text),
        origin: Origin::Event,
        provider: None,
        model: None,
        effort: None,
    });
    let lost = match client.request(&send) {
        Ok(res) => match res.error {
            None => return Ok(()),
            // These can also come after the message was stored.
            Some(e)
                if e.code == ErrorCode::Internal
                    || e.reason == Some(ErrorReason::OwnedElsewhere) =>
            {
                e.message
            }
            Some(e) => return Err(undelivered(e.message)),
        },
        Err(e) => e.to_string(),
    };
    Err(undelivered(format!(
        "delivery unknown: {lost}; the session may have the message, so look before sending it \
         again"
    )))
}

fn read_stdin() -> Result<String, SendError> {
    let mut bytes = Vec::new();
    io::stdin()
        .take(MAX_TEXT_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| undelivered(format!("cannot read stdin: {e}")))?;
    check_text(&bytes)
}

fn check_text(bytes: &[u8]) -> Result<String, SendError> {
    if bytes.len() > MAX_TEXT_BYTES {
        return Err(usage(format!("the text is over {MAX_TEXT_BYTES} bytes")));
    }
    let text = String::from_utf8_lossy(bytes).into_owned();
    if text.trim().is_empty() {
        return Err(usage("the text is empty"));
    }
    Ok(text)
}

/// Where a listener bound to `addr` is reached from this device.
pub(crate) fn reachable(mut addr: SocketAddr) -> SocketAddr {
    match addr.ip() {
        IpAddr::V4(ip) if ip.is_unspecified() => addr.set_ip(Ipv4Addr::LOCALHOST.into()),
        IpAddr::V6(ip) if ip.is_unspecified() => addr.set_ip(Ipv6Addr::LOCALHOST.into()),
        _ => {}
    }
    addr
}

/// The data of the answer to a request that changes nothing.
fn call(client: &mut Client, request: &Request) -> Result<Value, SendError> {
    let res = client
        .request(request)
        .map_err(|e| undelivered(format!("lost serve before sending: {e}")))?;
    match res.error {
        None => Ok(res.data.unwrap_or_default()),
        Some(e) => Err(undelivered(format!("serve refused: {}", e.message))),
    }
}

/// The id of the one session whose id or title is `wanted`.
fn find(wanted: &str, rows: &[SessionRow]) -> Result<String, SendError> {
    if let Some(row) = rows.iter().find(|row| row.session == wanted) {
        return Ok(row.session.clone());
    }
    let titled = |row: &&SessionRow| row.title.as_deref() == Some(wanted);
    let titled: Vec<&SessionRow> = rows.iter().filter(titled).collect();
    let (problem, candidates) = match titled.as_slice() {
        [row] => return Ok(row.session.clone()),
        [] => ("no session has that id or title", rows.iter().collect()),
        _ => ("several sessions have that title, use an id", titled),
    };
    let mut listed: Vec<String> = candidates
        .iter()
        .take(MAX_LISTED)
        .map(|row| {
            let title = row.title.as_deref().unwrap_or_default();
            format!("{} {title:?} ({})", row.session, wire_name(&row.state))
        })
        .collect();
    match candidates.len() {
        0 => listed.push("none".to_owned()),
        n if n > MAX_LISTED => listed.push(format!("and {} more", n - MAX_LISTED)),
        _ => {}
    }
    Err(undelivered(format!(
        "{problem}; sessions: {}",
        listed.join(", ")
    )))
}
