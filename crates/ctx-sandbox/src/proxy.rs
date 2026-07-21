//! The egress proxy: the host end of the sandbox's only network path.
//!
//! Each session gets one listener on `proxy.sock` in its run directory,
//! bound to that session's [`EgressPolicy`]. The in-sandbox net bridge
//! relays TCP connections onto the socket, so every connection here is
//! an HTTP client speaking proxy requests. Absolute-form requests to
//! allowed hosts are forwarded and their responses relayed;
//! `CONNECT host:port` opens a raw tunnel after the policy's tunnel
//! check, which pins the port per allow entry in allowlist mode and
//! frees it in open mode. Denials are 403s carrying the policy's
//! refusal wording, so failures stay legible in engine output;
//! unreachable targets are 502s, never hangs.

use std::collections::HashMap;
use std::convert::Infallible;
use std::io;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use bytes::Bytes;
use http_body_util::combinators::BoxBody;
use http_body_util::{BodyExt, Empty, Full};
use hyper::body::Incoming;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use tokio::net::{TcpStream, UnixListener, UnixStream};
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;

use ctx_wire::egress::EgressPolicy;

/// The socket file name inside a session's run directory.
const SOCKET_NAME: &str = "proxy.sock";

/// A fetch's connect deadline.
pub const FETCH_CONNECT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

/// The response body every proxy path produces: relayed upstream bodies
/// and synthesized denial pages behind one type.
type ProxyBody = BoxBody<Bytes, hyper::Error>;

/// A failure to stand up a session's proxy listener.
#[derive(Debug, thiserror::Error)]
pub enum ProxyError {
    #[error("a proxy is already listening at {}", path.display())]
    AlreadyRunning { path: PathBuf },
    #[error("cannot bind proxy socket at {}", path.display())]
    Bind {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
}

/// Serves proxied egress for every session, one unix listener per
/// session socket, each bound to that session's allowlist.
#[derive(Default)]
pub struct EgressProxy {
    /// One live listener per session: its cancel handle and socket path.
    listeners: Mutex<HashMap<String, Listener>>,
    cancel: CancellationToken,
    tasks: TaskTracker,
}

/// One session's accept loop, as seen from teardown.
struct Listener {
    cancel: CancellationToken,
    socket: PathBuf,
    /// The live policy the accept loop reads per connection;
    /// [`EgressProxy::update_policy`] swaps it.
    policy: Arc<Mutex<Arc<EgressPolicy>>>,
}

impl EgressProxy {
    /// Builds an idle proxy server.
    pub fn new() -> Self {
        Self::default()
    }

    /// Binds `proxy.sock` in the session's run directory and proxies
    /// connections under the given policy until
    /// [`EgressProxy::stop_session`] or [`EgressProxy::shutdown`]. A
    /// dead socket file at the path is replaced; a live one is refused.
    /// Returns the socket path.
    ///
    /// # Errors
    ///
    /// Returns an error when another listener holds the socket or the
    /// bind fails.
    pub async fn serve_session(
        self: &Arc<Self>,
        sid: &str,
        run_dir: &Path,
        policy: EgressPolicy,
    ) -> Result<PathBuf, ProxyError> {
        let socket = run_dir.join(SOCKET_NAME);
        let bind = |source| ProxyError::Bind {
            path: socket.clone(),
            source,
        };
        if UnixStream::connect(&socket).await.is_ok() {
            return Err(ProxyError::AlreadyRunning { path: socket });
        }
        if let Err(e) = tokio::fs::remove_file(&socket).await
            && e.kind() != io::ErrorKind::NotFound
        {
            return Err(bind(e));
        }
        let listener = UnixListener::bind(&socket).map_err(bind)?;
        // Rootless uid remapping presents the socket to the sandbox's
        // non-root user as a foreign uid, so it must be world-connectable;
        // host-side access stays confined by the run directory.
        tokio::fs::set_permissions(&socket, std::fs::Permissions::from_mode(0o666))
            .await
            .map_err(bind)?;
        let cancel = self.cancel.child_token();
        let policy = Arc::new(Mutex::new(Arc::new(policy)));
        self.listeners().insert(
            sid.to_owned(),
            Listener {
                cancel: cancel.clone(),
                socket: socket.clone(),
                policy: Arc::clone(&policy),
            },
        );
        let server = Arc::clone(self);
        let path = socket.clone();
        self.tasks
            .spawn(async move { server.accept_loop(listener, policy, path, cancel).await });
        Ok(socket)
    }

    /// Swaps the policy a session's listener enforces; connections
    /// accepted after the swap see the new policy. A session with no
    /// listener is a no-op.
    pub fn update_policy(&self, sid: &str, policy: EgressPolicy) {
        if let Some(listener) = self.listeners().get(sid) {
            *listener
                .policy
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = Arc::new(policy);
        }
    }

    /// Stops all listeners and severs open connections and tunnels.
    pub fn shutdown(&self) {
        self.cancel.cancel();
    }

    /// Tears one session down: stops its accept loop, severs its
    /// connections and tunnels, and unlinks its socket. Idempotent.
    pub async fn stop_session(&self, sid: &str) {
        let listener = self.listeners().remove(sid);
        if let Some(listener) = listener {
            listener.cancel.cancel();
            let _ = tokio::fs::remove_file(&listener.socket).await;
        }
    }

    async fn accept_loop(
        self: Arc<Self>,
        listener: UnixListener,
        policy: Arc<Mutex<Arc<EgressPolicy>>>,
        socket: PathBuf,
        cancel: CancellationToken,
    ) {
        loop {
            tokio::select! {
                biased;
                () = cancel.cancelled() => break,
                accepted = listener.accept() => {
                    let stream = match accepted {
                        Ok((stream, _)) => stream,
                        // A transient accept failure (fd pressure, a
                        // client racing the handshake) must not end the
                        // session's egress; the pause keeps a persistent
                        // failure from spinning the loop hot.
                        Err(e) => {
                            tracing::warn!(error = %e, socket = %socket.display(), "proxy accept failed");
                            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                            continue;
                        }
                    };
                    let server = Arc::clone(&self);
                    let policy = Arc::clone(&*policy.lock().unwrap_or_else(PoisonError::into_inner));
                    let cancel = cancel.clone();
                    self.tasks
                        .spawn(async move { server.handle_connection(stream, policy, cancel).await });
                }
            }
        }
        drop(listener);
        let _ = tokio::fs::remove_file(&socket).await;
    }

    /// Serves proxy requests on one connection until the client closes
    /// or the session stops.
    async fn handle_connection(
        self: &Arc<Self>,
        stream: UnixStream,
        policy: Arc<EgressPolicy>,
        cancel: CancellationToken,
    ) {
        let server = Arc::clone(self);
        let session_cancel = cancel.clone();
        let service = service_fn(move |req| {
            let server = Arc::clone(&server);
            let policy = Arc::clone(&policy);
            let cancel = session_cancel.clone();
            async move { Ok::<_, Infallible>(server.route(req, &policy, cancel).await) }
        });
        let connection = hyper::server::conn::http1::Builder::new()
            .preserve_header_case(true)
            .title_case_headers(true)
            .serve_connection(TokioIo::new(stream), service)
            .with_upgrades();
        tokio::select! {
            biased;
            () = cancel.cancelled() => {}
            _ = connection => {}
        }
    }

    async fn route(
        self: &Arc<Self>,
        req: Request<Incoming>,
        policy: &EgressPolicy,
        cancel: CancellationToken,
    ) -> Response<ProxyBody> {
        if req.method() == Method::CONNECT {
            self.connect(req, policy, cancel).await
        } else {
            self.forward(req, policy).await
        }
    }

    /// Gates and opens one CONNECT tunnel. The target must accept the
    /// connection before the 200 goes out, so a dead target is a 502
    /// instead of a tunnel that opens and immediately closes.
    async fn connect(
        self: &Arc<Self>,
        req: Request<Incoming>,
        policy: &EgressPolicy,
        cancel: CancellationToken,
    ) -> Response<ProxyBody> {
        let Some(authority) = req.uri().authority().cloned() else {
            return reply(StatusCode::BAD_REQUEST, "CONNECT requires host:port");
        };
        let Some(port) = authority.port_u16() else {
            return reply(StatusCode::BAD_REQUEST, "CONNECT requires host:port");
        };
        let host = authority.host();
        if let Err(refusal) = policy.check_connect(host, port) {
            return reply(StatusCode::FORBIDDEN, refusal.to_string());
        }
        let target = match dial(host, port).await {
            Ok(target) => target,
            Err(response) => return response,
        };
        self.spawn_tunnel(req, target, cancel);
        Response::new(empty())
    }

    /// Copies tunnel bytes both ways once the client's upgrade lands,
    /// until either side closes or the session stops.
    fn spawn_tunnel(
        &self,
        req: Request<Incoming>,
        mut target: TcpStream,
        cancel: CancellationToken,
    ) {
        self.tasks.spawn(async move {
            let upgraded = tokio::select! {
                biased;
                () = cancel.cancelled() => return,
                upgraded = hyper::upgrade::on(req) => match upgraded {
                    Ok(upgraded) => upgraded,
                    Err(_) => return,
                },
            };
            let mut upgraded = TokioIo::new(upgraded);
            tokio::select! {
                biased;
                () = cancel.cancelled() => {}
                _ = tokio::io::copy_bidirectional(&mut upgraded, &mut target) => {}
            }
        });
    }

    /// Forwards one absolute-form request to its origin and relays the
    /// response.
    async fn forward(
        self: &Arc<Self>,
        req: Request<Incoming>,
        policy: &EgressPolicy,
    ) -> Response<ProxyBody> {
        let Some(host) = req.uri().host().map(str::to_owned) else {
            return reply(
                StatusCode::BAD_REQUEST,
                "proxy requests must carry an absolute url",
            );
        };
        let port = req.uri().port_u16().unwrap_or(80);
        if let Err(refusal) = policy.check_forward(&host, port) {
            return reply(StatusCode::FORBIDDEN, refusal.to_string());
        }
        let target = match dial(&host, port).await {
            Ok(target) => target,
            Err(response) => return response,
        };
        let handshake = hyper::client::conn::http1::Builder::new()
            .preserve_header_case(true)
            .title_case_headers(true)
            .handshake(TokioIo::new(target))
            .await;
        let (mut sender, conn) = match handshake {
            Ok(handshake) => handshake,
            Err(e) => {
                return reply(
                    StatusCode::BAD_GATEWAY,
                    format!("upstream {host} failed: {e}"),
                );
            }
        };
        // The connection driver lives exactly as long as the exchange.
        self.tasks.spawn(async move {
            let _ = conn.await;
        });
        match sender.send_request(req).await {
            Ok(response) => response.map(BodyExt::boxed),
            Err(e) => reply(
                StatusCode::BAD_GATEWAY,
                format!("upstream {host} failed: {e}"),
            ),
        }
    }

    fn listeners(&self) -> MutexGuard<'_, HashMap<String, Listener>> {
        self.listeners
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }
}

/// Opens the target TCP connection within the connect deadline; a
/// refusal or a lapse is the 502 the client sees.
async fn dial(host: &str, port: u16) -> Result<TcpStream, Response<ProxyBody>> {
    let bare = host.trim_start_matches('[').trim_end_matches(']');
    match tokio::time::timeout(FETCH_CONNECT_TIMEOUT, TcpStream::connect((bare, port))).await {
        Ok(Ok(stream)) => Ok(stream),
        Ok(Err(e)) => Err(reply(
            StatusCode::BAD_GATEWAY,
            format!("cannot connect to {host}:{port}: {e}"),
        )),
        Err(_elapsed) => Err(reply(
            StatusCode::BAD_GATEWAY,
            format!("connecting to {host}:{port} timed out"),
        )),
    }
}

fn reply(status: StatusCode, message: impl Into<Bytes>) -> Response<ProxyBody> {
    let mut response = Response::new(full(message));
    *response.status_mut() = status;
    response
}

fn empty() -> ProxyBody {
    Empty::<Bytes>::new()
        .map_err(|never| match never {})
        .boxed()
}

fn full(chunk: impl Into<Bytes>) -> ProxyBody {
    Full::new(chunk.into())
        .map_err(|never| match never {})
        .boxed()
}
