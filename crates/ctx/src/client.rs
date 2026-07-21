//! The wire client behind every client-mode command: one connection to
//! a daemon - the local unix socket, or a remote daemon's WS endpoint -
//! with the hello handshake and the frame transport behind one surface,
//! so every command above it is transport-agnostic.
//!
//! On the WS transport one text message carries exactly one JSON frame
//! object, and the hello frame's data carries the remote's key. The key
//! rides only there; no error or output this module produces carries
//! it. Inbound pings are answered below this surface: tungstenite
//! queues the pong reply and flushes it as the stream is polled.

use std::io;
use std::path::{Path, PathBuf};
use std::time::Duration;

use ctx::wire::{
    Frame, FrameCodec, FramingError, Hello, PROTO_VERSION, ReqFrame, Request, ResFrame,
};
use futures_util::{SinkExt, StreamExt};
use tokio::net::{TcpStream, UnixStream};
use tokio_tungstenite::tungstenite::{self, Message};
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream};
use tokio_util::codec::Framed;

use crate::remotes::RemoteKey;

/// A failure connecting to a daemon or moving frames. No variant
/// carries key material.
#[derive(Debug, thiserror::Error)]
pub(crate) enum ClientError {
    #[error("cannot connect to {}; is a daemon serving that socket?", path.display())]
    Connect {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("cannot connect to {url}")]
    ConnectWs {
        url: String,
        #[source]
        source: Box<tungstenite::Error>,
    },
    #[error("hello failed {detail}")]
    Hello { detail: String },
    #[error("cannot encode the request")]
    Encode(#[source] serde_json::Error),
    #[error("unparseable frame from the daemon")]
    Decode(#[source] serde_json::Error),
    #[error("transport error")]
    Unix(#[source] FramingError),
    #[error("transport error")]
    Ws(#[source] Box<tungstenite::Error>),
    #[error("the daemon closed the connection")]
    Closed,
    #[error("unexpected {kind} frame from the daemon")]
    Unexpected { kind: &'static str },
}

impl ClientError {
    /// Whether the failure is a dropped or unreachable connection - the
    /// class a reconnecting caller redials - rather than a protocol or
    /// authentication failure, which no retry can fix.
    pub(crate) fn is_disconnect(&self) -> bool {
        matches!(
            self,
            Self::Connect { .. }
                | Self::ConnectWs { .. }
                | Self::Unix(_)
                | Self::Ws(_)
                | Self::Closed
        )
    }
}

/// Exponential redial delays: each draw doubles the next one, up to the
/// cap.
pub(crate) struct Backoff {
    next: Duration,
    cap: Duration,
}

impl Backoff {
    pub(crate) fn new(base: Duration, cap: Duration) -> Self {
        Self { next: base, cap }
    }

    /// The delay to wait before the next attempt.
    pub(crate) fn next_delay(&mut self) -> Duration {
        let delay = self.next;
        self.next = (delay * 2).min(self.cap);
        delay
    }
}

/// The frame transport under a client connection.
enum Transport {
    Unix(Framed<UnixStream, FrameCodec>),
    Ws(Box<WebSocketStream<MaybeTlsStream<TcpStream>>>),
}

/// One wire connection to a running daemon, past its hello handshake.
pub(crate) struct Client {
    transport: Transport,
}

impl Client {
    /// Connects to the daemon's unix socket under host authority,
    /// advertising the given capabilities for the connection's life.
    /// The daemon owns the state dir; a socket nobody serves is an
    /// error, not a fallback.
    pub(crate) async fn connect_unix(socket: &Path, caps: &[String]) -> Result<Self, ClientError> {
        let stream = UnixStream::connect(socket)
            .await
            .map_err(|source| ClientError::Connect {
                path: socket.to_owned(),
                source,
            })?;
        let mut client = Self {
            transport: Transport::Unix(Framed::new(stream, FrameCodec)),
        };
        client.hello(None, caps).await?;
        Ok(client)
    }

    /// Connects to a remote daemon's WS endpoint and authenticates with
    /// its key, advertising the given capabilities for the connection's
    /// life.
    pub(crate) async fn connect_ws(
        url: &str,
        key: &RemoteKey,
        caps: &[String],
    ) -> Result<Self, ClientError> {
        let endpoint = ws_endpoint(url);
        let (ws, _) = tokio_tungstenite::connect_async(&endpoint)
            .await
            .map_err(|source| ClientError::ConnectWs {
                url: endpoint.clone(),
                source: Box::new(source),
            })?;
        let mut client = Self {
            transport: Transport::Ws(Box::new(ws)),
        };
        client.hello(Some(key.secret()), caps).await?;
        Ok(client)
    }

    /// The hello negotiation; a key rides the frame's data when the
    /// target requires one.
    async fn hello(&mut self, key: Option<&str>, caps: &[String]) -> Result<(), ClientError> {
        let hello = Request::Hello(Hello {
            proto: vec![PROTO_VERSION],
            key: key.map(str::to_owned),
            caps: caps.to_vec(),
        });
        let res = self.round_trip("hello", &hello).await?;
        if !res.ok {
            let detail = match &res.error {
                Some(error) => format!("({}): {}", error.code, error.message),
                None => "with no error detail".to_owned(),
            };
            return Err(ClientError::Hello { detail });
        }
        Ok(())
    }

    /// Sends one frame.
    pub(crate) async fn send(&mut self, frame: &Frame) -> Result<(), ClientError> {
        match &mut self.transport {
            Transport::Unix(framed) => framed.send(frame).await.map_err(ClientError::Unix),
            Transport::Ws(ws) => {
                let text = serde_json::to_string(frame).map_err(ClientError::Encode)?;
                ws.send(Message::text(text))
                    .await
                    .map_err(|e| ClientError::Ws(Box::new(e)))
            }
        }
    }

    /// The next frame; a closed connection is an error, since every
    /// client command still expects frames when it reads.
    pub(crate) async fn next(&mut self) -> Result<Frame, ClientError> {
        match &mut self.transport {
            Transport::Unix(framed) => match framed.next().await {
                None => Err(ClientError::Closed),
                Some(Err(e)) => Err(ClientError::Unix(e)),
                Some(Ok(Err(e))) => Err(ClientError::Decode(e)),
                Some(Ok(Ok(frame))) => Ok(frame),
            },
            Transport::Ws(ws) => loop {
                match ws.next().await {
                    None | Some(Ok(Message::Close(_))) => return Err(ClientError::Closed),
                    Some(Err(e)) => return Err(ClientError::Ws(Box::new(e))),
                    Some(Ok(Message::Text(text))) => {
                        return serde_json::from_str(text.as_str().trim_end())
                            .map_err(ClientError::Decode);
                    }
                    Some(Ok(Message::Binary(_))) => {
                        return Err(ClientError::Unexpected { kind: "binary" });
                    }
                    Some(Ok(Message::Ping(_) | Message::Pong(_) | Message::Frame(_))) => {}
                }
            },
        }
    }

    /// Sends one request and returns its response, skipping interleaved
    /// event frames.
    pub(crate) async fn round_trip(
        &mut self,
        id: &str,
        request: &Request,
    ) -> Result<ResFrame, ClientError> {
        let frame = Frame::Req(ReqFrame::new(id, request).map_err(ClientError::Encode)?);
        self.send(&frame).await?;
        loop {
            match self.next().await? {
                Frame::Res(res) => return Ok(res),
                Frame::Event(_) => {}
                Frame::Req(_) => return Err(ClientError::Unexpected { kind: "request" }),
            }
        }
    }
}

/// The URL the WS connect dials: the configured one, its path
/// defaulting to `/ws` when absent.
fn ws_endpoint(url: &str) -> String {
    let rest = url
        .strip_prefix("ws://")
        .or_else(|| url.strip_prefix("wss://"))
        .unwrap_or(url);
    match rest.find('/') {
        None => format!("{url}/ws"),
        Some(at) if at + 1 == rest.len() => format!("{url}ws"),
        Some(_) => url.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bare_authority_gains_the_ws_path() {
        assert_eq!(ws_endpoint("ws://host:7433"), "ws://host:7433/ws");
        assert_eq!(ws_endpoint("wss://host"), "wss://host/ws");
        assert_eq!(ws_endpoint("wss://host/"), "wss://host/ws");
        assert_eq!(ws_endpoint("wss://host/ws"), "wss://host/ws");
        assert_eq!(ws_endpoint("ws://host:1/custom"), "ws://host:1/custom");
    }

    #[test]
    fn backoff_doubles_each_delay_up_to_the_cap() {
        let mut backoff = Backoff::new(Duration::from_millis(250), Duration::from_secs(4));
        let delays: Vec<u128> = (0..7).map(|_| backoff.next_delay().as_millis()).collect();
        assert_eq!(delays, [250, 500, 1000, 2000, 4000, 4000, 4000]);
    }

    #[test]
    fn only_dropped_connections_class_as_disconnects() {
        assert!(ClientError::Closed.is_disconnect());
        assert!(
            ClientError::Connect {
                path: PathBuf::from("/tmp/none.sock"),
                source: io::Error::from(io::ErrorKind::ConnectionRefused),
            }
            .is_disconnect()
        );
        assert!(
            !ClientError::Hello {
                detail: "(denied): authentication failed".to_owned()
            }
            .is_disconnect()
        );
        assert!(!ClientError::Unexpected { kind: "binary" }.is_disconnect());
    }
}
