//! The wire server: the per-connection protocol over any frame transport,
//! the unix-socket accept loop, the stdio single-connection mode, and the
//! authenticated WS listener.

use std::collections::{BTreeMap, HashMap};
use std::io::{self, Read as _, Seek as _, SeekFrom};
use std::net::{IpAddr, SocketAddr};
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use futures_util::{Sink, SinkExt, Stream, StreamExt};
use serde::Serialize;
use serde_json::Value;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::mpsc;
use tokio::task::{JoinHandle, JoinSet};
use tokio_util::sync::CancellationToken;

use crate::api::{Ctx, CtxError, Session};
use crate::engine::{
    AuthStatus, Engine, EngineError, LoginCtx, LoginFlow, LoginInputs, LoginPromptDetail,
    LoginSink, Profile, reserved_env_union,
};
use crate::harness::{self, AnswerError};
use crate::image::cache::fetch_targets;
use crate::image::{BuildRequest, ImageBuilder, ImageError, StatusReport};
use crate::kits;
use crate::profiles::{self, ProfileError, ProfileKind};
use crate::remote::{AccountOwner, KeyRow, Registry, RemoteError, Scope, Verification};
use crate::session::SessionError;
use crate::store::{Store, StoreError};
use crate::wire::{
    AccountAssign, AccountEntry, AccountIdentity, AccountListOk, AccountLogin, AccountLoginOk,
    BridgeAnswer, BridgeData, BridgeResult, EngineBinaryStatus, EngineLogin, EngineLoginOk,
    EngineLogout, EngineModels, EngineModelsOk, EngineStatus, EngineStatusOk, EngineUsage,
    EngineUsageOk, ErrorCode, Event, EventFrame, FetchedBinary, Frame, FrameCodec, FrameReader,
    FrameWriter, FramingError, FsEntry, FsEntryKind, FsList, FsListOk, FsRead, FsReadOk, Hello,
    HelloOk, ImageFetch, ImageFetchOk, ImageReport, ImageStatusOk, KeyCreate, KeyCreateOk, KeyInfo,
    KeyListOk, KeySummary, KitListOk, KitRow, KitSurface, Lineage, LoginCancel, LoginDone,
    LoginInput, LoginPrompt, ModelSummary, PROTO_VERSION, ProfileAuth, ProfileAuthState,
    ProfileCreate, ProfileEnv, ProfileEnvOk, ProfileListOk, ProfileSetEnv, ProfileSummary,
    RateLimitAction, RateLimitPolicy, ReqFrame, Request, ResFrame, SessionAttach, SessionAttachOk,
    SessionBroken, SessionCreate, SessionCreateOk, SessionFork, SessionForkOk, SessionListOk,
    SessionRun, SessionSend, SessionSendOk, SessionSetProfile, SessionState, SessionSteer,
    SessionSteerOk, SessionSummary, SteerCapability, ToolResult, ToolSpec, error_chain,
};

use ctx_core::bridge::BridgeClients;
pub use ctx_core::hub::{EventHub, Subscription};

mod ws;
pub use ws::{WsConfig, WsListener};

/// Time connections get to finish in-flight writes after shutdown before
/// they are aborted.
const SHUTDOWN_GRACE: Duration = Duration::from_secs(2);

/// The wire type of `tool.callback` event frames, which reach only the
/// connection owning the tool.
const TOOL_CALLBACK_TYPE: &str = "tool.callback";

/// Mints per-connection tool-owner ids. Process-wide, so owners stay
/// unique even across servers sharing one core.
static NEXT_OWNER: AtomicU64 = AtomicU64::new(1);

/// Mints login flow ids. Process-wide and prefixed `l`, disjoint from
/// session ids (`s<n>`), so a flow id never resolves as a session.
static NEXT_LOGIN: AtomicU64 = AtomicU64::new(1);

/// How many prompts and inputs may queue per login flow.
const LOGIN_QUEUE: usize = 16;

/// A server-level failure. Per-connection failures end that connection and
/// are not fatal to the daemon.
#[derive(Debug, thiserror::Error)]
pub enum ServeError {
    #[error("a server is already listening at {}", path.display())]
    AlreadyRunning { path: PathBuf },
    #[error("cannot bind socket at {}", path.display())]
    Bind {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("accept failed")]
    Accept(#[source] io::Error),
    #[error("connection transport failed")]
    Transport(#[from] FramingError),
    #[error("invalid ws bind address {bind:?}: expected ip or ip:port")]
    WsBindAddress { bind: String },
    #[error(
        "non-loopback ws bind {addr} requires the external opt-in \
         (--ws-external or [remote] ws_external)"
    )]
    WsExternal { addr: SocketAddr },
    #[error("cannot bind ws listener at {addr}")]
    WsBind {
        addr: SocketAddr,
        #[source]
        source: io::Error,
    },
}

/// The wire server: routes requests against the embedded core and the
/// store, and streams session events to attached connections.
#[derive(Clone)]
pub struct Server {
    store: Arc<dyn Store>,
    hub: Arc<EventHub>,
    /// The embedded core behind session, answer, tool, image, and
    /// profile requests; a store-only server answers those with
    /// `unsupported`.
    core: Option<Ctx>,
    cancel: CancellationToken,
    /// Live keyed connections, so revocation can drop them.
    connections: Arc<Connections>,
    /// The daemon-wide non-terminal session ceiling; `None` is
    /// unbounded.
    capacity: Option<Arc<Capacity>>,
}

impl Server {
    /// Builds a store-only server over a store, with its own hub: list,
    /// attach, and detach answer from the persisted log; requests that
    /// need a live core answer `unsupported`.
    pub fn new(store: Arc<dyn Store>) -> Self {
        Self::with_hub(store, Arc::new(EventHub::default()))
    }

    /// Builds a store-only server publishing through an existing hub, so
    /// live events from a session manager sharing that hub reach attached
    /// callers.
    pub fn with_hub(store: Arc<dyn Store>, hub: Arc<EventHub>) -> Self {
        Self {
            store,
            hub,
            core: None,
            cancel: CancellationToken::new(),
            connections: Arc::new(Connections::default()),
            capacity: None,
        }
    }

    /// Builds a server routing the full request surface against an
    /// embedded core, over the core's store and hub.
    pub fn with_core(core: &Ctx) -> Self {
        Self {
            store: core.store(),
            hub: core.hub(),
            core: Some(core.clone()),
            cancel: CancellationToken::new(),
            connections: Arc::new(Connections::default()),
            capacity: None,
        }
    }

    /// Sets the daemon-wide ceiling on non-terminal sessions, the
    /// `[remote] max_sessions` key: a `session.create` that would exceed
    /// it fails `denied` with error reason `at_capacity`. `None` leaves
    /// the ceiling unbounded.
    #[must_use]
    pub fn with_max_sessions(mut self, max_sessions: Option<u32>) -> Self {
        self.capacity = max_sessions.map(|max| Arc::new(Capacity::new(max)));
        self
    }

    /// The hub live events fan out through. Publishers must append to the
    /// store first; see [`EventHub`].
    pub fn hub(&self) -> Arc<EventHub> {
        Arc::clone(&self.hub)
    }

    /// Signals a graceful stop, as the `shutdown` request does: the accept
    /// loop stops, connections finish in-flight writes, and the serve
    /// futures return.
    pub fn shutdown(&self) {
        self.cancel.cancel();
    }

    /// Accepts connections on a unix socket until shutdown. The socket
    /// file is created mode 0600, a dead file at the path is replaced (a
    /// path something still answers on is refused), and connections from
    /// peers whose uid differs from the process uid are dropped without a
    /// frame.
    ///
    /// # Errors
    ///
    /// Returns an error if another server holds the path, if the socket
    /// cannot be bound, or if an accept fails.
    pub async fn serve_unix(&self, socket: &Path) -> Result<(), ServeError> {
        let bind = |source| ServeError::Bind {
            path: socket.to_owned(),
            source,
        };
        if UnixStream::connect(socket).await.is_ok() {
            return Err(ServeError::AlreadyRunning {
                path: socket.to_owned(),
            });
        }
        if let Err(e) = tokio::fs::remove_file(socket).await
            && e.kind() != io::ErrorKind::NotFound
        {
            return Err(bind(e));
        }
        let listener = UnixListener::bind(socket).map_err(bind)?;
        tokio::fs::set_permissions(socket, std::fs::Permissions::from_mode(0o600))
            .await
            .map_err(bind)?;
        // The listener just created the socket file, so its owner is the
        // uid accepted peers must present.
        let uid = tokio::fs::metadata(socket).await.map_err(bind)?.uid();
        tracing::info!(socket = %socket.display(), "wire server listening");

        let mut connections = JoinSet::new();
        let result = loop {
            tokio::select! {
                biased;
                () = self.cancel.cancelled() => break Ok(()),
                accepted = listener.accept() => {
                    let stream = match accepted {
                        Ok((stream, _)) => stream,
                        Err(e) => break Err(ServeError::Accept(e)),
                    };
                    match stream.peer_cred() {
                        Ok(cred) if cred.uid() == uid => {
                            tracing::debug!("wire connection accepted");
                            let server = self.clone();
                            connections.spawn(async move {
                                let (reader, writer) = stream.into_split();
                                let result = server.serve_connection(reader, writer).await;
                                tracing::debug!(clean = result.is_ok(), "wire connection closed");
                            });
                        }
                        Ok(cred) => {
                            tracing::warn!(
                                peer_uid = cred.uid(),
                                "wire connection rejected: peer uid mismatch"
                            );
                            drop(stream);
                        }
                        Err(e) => {
                            tracing::warn!(
                                error = %e,
                                "wire connection rejected: peer credentials unreadable"
                            );
                            drop(stream);
                        }
                    }
                }
                Some(_) = connections.join_next(), if !connections.is_empty() => {}
            }
        };
        drop(listener);
        let _ = tokio::fs::remove_file(socket).await;
        let drained = tokio::time::timeout(SHUTDOWN_GRACE, async {
            while connections.join_next().await.is_some() {}
        })
        .await;
        if drained.is_err() {
            connections.abort_all();
            while connections.join_next().await.is_some() {}
        }
        result
    }

    /// Serves one connection over stdin and stdout.
    ///
    /// # Errors
    ///
    /// Returns an error if the transport fails.
    pub async fn serve_stdio(&self) -> Result<(), ServeError> {
        self.serve_connection(tokio::io::stdin(), tokio::io::stdout())
            .await
    }

    /// Runs the per-connection protocol over any byte transport: hello
    /// negotiation first, then request routing and the live event stream.
    ///
    /// # Errors
    ///
    /// Returns an error if the transport fails.
    pub async fn serve_connection<R, W>(&self, reader: R, writer: W) -> Result<(), ServeError>
    where
        R: AsyncRead + Unpin,
        W: AsyncWrite + Unpin,
    {
        let mut frames = FrameReader::new(reader, FrameCodec);
        let mut sink = FrameWriter::new(writer, FrameCodec);
        let Some(identity) = self.negotiate(&mut frames, &mut sink).await? else {
            return Ok(());
        };
        self.serve_frames(&mut frames, &mut sink, identity).await
    }

    /// Runs the post-hello protocol over any frame transport: request
    /// routing and the live event stream. A keyed connection is
    /// registered under its key id so revocation can drop it.
    async fn serve_frames<S, K>(
        &self,
        frames: &mut S,
        sink: &mut K,
        identity: ConnIdentity,
    ) -> Result<(), ServeError>
    where
        S: Stream<Item = FrameItem> + Unpin,
        K: for<'a> Sink<&'a Frame, Error = FramingError> + Unpin,
    {
        let guard = match &identity.authority {
            Authority::Key { id, .. } => Some(self.connections.register(id)),
            Authority::Host => None,
        };
        let dropped = guard
            .as_ref()
            .map_or_else(CancellationToken::new, ConnGuard::token);
        // A revoke landing after the hello's key check but before the
        // registration above finds no token to fire; re-checking the row
        // here closes that window, and the cancelled token drops the
        // connection exactly as a revoke against a registered one does.
        if let Authority::Key { id, .. } = &identity.authority
            && let Some(core) = &self.core
            && core.key_registry().is_revoked(id)
        {
            dropped.cancel();
        }
        // Live frames from attach forwarders funnel through one channel so
        // all writes happen here, after the responses they must follow.
        let (live_tx, mut live_rx) = mpsc::channel::<LiveItem>(64);
        let mut conn = Connection {
            owner: format!("conn{}", NEXT_OWNER.fetch_add(1, Ordering::Relaxed)),
            authority: identity.authority,
            caps: identity.caps,
            live_tx,
            attached: HashMap::new(),
            logins: HashMap::new(),
            next_generation: 0,
            registered_tools: false,
        };
        if let Authority::Key { id, scopes, .. } = &conn.authority {
            tracing::debug!(key = %id, ?scopes, caps = ?conn.caps, "keyed connection open");
        }
        // A bridge-capable connection gets an outbox: `bridge.*` frames
        // for calls targeting it arrive there and go out on this sink,
        // never through the hub or the store.
        let mut bridge_rx = match &self.core {
            Some(core) if bridge_capable(&conn.caps, &conn.authority) => {
                Some(core.harness().register_bridge_outbox(&conn.owner))
            }
            _ => None,
        };
        let bridged = bridge_rx.is_some();
        // Slow, connection-free handler prefixes run here so the loop keeps
        // draining `live_rx`, serving later requests, and observing cancel
        // while they run; each task returns an outcome the loop finalizes.
        // Dropped on loop exit, which aborts anything still pending.
        let mut tasks: JoinSet<HandlerOutcome> = JoinSet::new();
        let result = loop {
            tokio::select! {
                biased;
                () = self.cancel.cancelled() => break Ok(()),
                () = dropped.cancelled() => break Ok(()),
                item = frames.next() => match item {
                    None => break Ok(()),
                    Some(Err(e)) => break Err(ServeError::Transport(e)),
                    Some(Ok(Err(_))) => {
                        let res = ResFrame::error("", ErrorCode::Invalid, "unparseable frame");
                        if let Err(e) = sink.send(&Frame::Res(res)).await {
                            break Err(ServeError::Transport(e));
                        }
                    }
                    Some(Ok(Ok(Frame::Req(req)))) => {
                        if let Err(e) = self.dispatch(req, sink, &mut conn, &mut tasks).await {
                            break Err(e);
                        }
                    }
                    // Stray res/event frames from a caller carry no id to
                    // answer under; skip them.
                    Some(Ok(Ok(_))) => {}
                },
                item = live_rx.recv() => match self.forward_live(item, sink, &mut conn).await {
                    Ok(true) => {}
                    Ok(false) => break Ok(()),
                    Err(e) => break Err(e),
                },
                frame = recv_bridge(&mut bridge_rx), if bridge_rx.is_some() => match frame {
                    Some(frame) => {
                        if let Err(e) = sink.send(&Frame::Event(frame)).await {
                            break Err(ServeError::Transport(e));
                        }
                    }
                    None => bridge_rx = None,
                },
                outcome = tasks.join_next(), if !tasks.is_empty() => match outcome {
                    Some(Ok(outcome)) => {
                        if let Err(e) = self.finalize_outcome(outcome, sink, &mut conn).await {
                            break Err(e);
                        }
                    }
                    // A panicked task loses its id; log it and keep the
                    // connection up rather than unwrap.
                    Some(Err(join)) => {
                        tracing::warn!(error = %join, "offloaded handler task failed");
                    }
                    None => {}
                },
            }
        };
        // The outbox goes first so live bridge calls targeting this
        // connection settle with the disconnect error before the routing
        // record is detached.
        if bridged && let Some(core) = &self.core {
            core.harness().drop_bridge_outbox(&conn.owner);
        }
        // Dropping `tasks` here aborts any still-pending offloaded prefix,
        // so no spawned handler outlives the connection.
        self.close_connection(conn, live_rx).await;
        result
    }

    /// Disposes one funnel item on the connection loop; `Ok(false)`
    /// closes the connection.
    async fn forward_live<K>(
        &self,
        item: Option<LiveItem>,
        sink: &mut K,
        conn: &mut Connection,
    ) -> Result<bool, ServeError>
    where
        K: for<'a> Sink<&'a Frame, Error = FramingError> + Unpin,
    {
        match item {
            // Items queued by a forwarder that a re-attach or detach has
            // since replaced carry a stale generation; only the session's
            // current generation counts.
            Some(LiveItem::Event(generation, frame)) => {
                if conn
                    .attached
                    .get(&frame.sid)
                    .is_some_and(|a| a.generation == generation)
                    && self.frame_visible(&conn.owner, &frame)
                {
                    sink.send(&Frame::Event(frame)).await?;
                }
            }
            // The hub dropped this connection's subscription for lag: its
            // view of the session is no longer gapless, so close the
            // connection and let the caller reconnect and backfill.
            Some(LiveItem::Lagged {
                generation,
                session,
            }) if conn
                .attached
                .get(&session)
                .is_some_and(|a| a.generation == generation) =>
            {
                conn.attached.remove(&session);
                if let Some(bridge) = self.bridge_clients() {
                    bridge.detach(&session, &conn.owner);
                }
                return Ok(false);
            }
            // Login frames are bound to this connection, not an attach
            // generation; they always go out.
            Some(LiveItem::Login(frame)) => {
                sink.send(&Frame::Event(frame)).await?;
            }
            Some(LiveItem::LoginEnded { login_id }) => {
                conn.logins.remove(&login_id);
            }
            // A stale sentinel is dropped like any stale frame.
            Some(LiveItem::Lagged { .. }) | None => {}
        }
        Ok(true)
    }

    /// Tears a closed connection down: releases its tool owner, aborts its
    /// attach forwarders, and cancels its login flows, giving each driver
    /// the shutdown grace to run the adapter's teardown before aborting.
    async fn close_connection(&self, mut conn: Connection, live_rx: mpsc::Receiver<LiveItem>) {
        // A dropped tool owner's pending callbacks run on the grace clock
        // until the tools are re-registered from a new connection.
        if conn.registered_tools
            && let Some(core) = &self.core
        {
            core.harness().mark_owner_gone(&conn.owner);
        }
        let bridge = self.bridge_clients();
        for (session, attached) in conn.attached.drain() {
            attached.forwarder.abort();
            if let Some(bridge) = &bridge {
                bridge.detach(&session, &conn.owner);
            }
        }
        // The funnel receiver goes first so pending event sends fail fast
        // instead of filling the queue.
        let mut login_drivers = Vec::new();
        for (_, entry) in conn.logins.drain() {
            entry.cancel.cancel();
            login_drivers.push(entry.driver);
        }
        drop(live_rx);
        if !login_drivers.is_empty() {
            let drained = tokio::time::timeout(SHUTDOWN_GRACE, async {
                for driver in &mut login_drivers {
                    let _ = driver.await;
                }
            })
            .await;
            if drained.is_err() {
                for driver in &login_drivers {
                    driver.abort();
                }
            }
        }
    }

    /// Whether a frame may reach this connection: `tool.callback` events
    /// are delivered only to the connection owning the tool; every other
    /// event flows to every attached connection.
    fn frame_visible(&self, owner: &str, frame: &EventFrame) -> bool {
        if frame.r#type != TOOL_CALLBACK_TYPE {
            return true;
        }
        let Some(core) = &self.core else {
            return false;
        };
        frame
            .data
            .get("tool")
            .and_then(Value::as_str)
            .and_then(|tool| core.harness().tool_owner(&frame.sid, tool))
            .is_some_and(|tool_owner| tool_owner == owner)
    }

    /// Handles the mandatory first frame on the local transports, where
    /// an absent hello key means host authority and a presented key is
    /// honored exactly as on the WS transport. Returns the connection's
    /// identity once negotiated; on anything else the reply is already
    /// written and the connection must close.
    async fn negotiate<S, K>(
        &self,
        frames: &mut S,
        sink: &mut K,
    ) -> Result<Option<ConnIdentity>, ServeError>
    where
        S: Stream<Item = FrameItem> + Unpin,
        K: for<'a> Sink<&'a Frame, Error = FramingError> + Unpin,
    {
        let item = tokio::select! {
            biased;
            () = self.cancel.cancelled() => return Ok(None),
            item = frames.next() => item,
        };
        let res = match item {
            None => return Ok(None),
            Some(Err(e)) => return Err(ServeError::Transport(e)),
            Some(Ok(Err(_))) => ResFrame::error("", ErrorCode::Invalid, "unparseable frame"),
            Some(Ok(Ok(Frame::Req(req)))) => match Request::decode(&req.r#type, &req.data) {
                Ok(Request::Hello(hello)) => match self.authenticate_hello(&hello, true) {
                    Ok(identity) => {
                        let res = hello_res(&req.id, &hello);
                        let ok = res.ok;
                        sink.send(&Frame::Res(res)).await?;
                        return Ok(ok.then_some(identity));
                    }
                    Err(failure) => {
                        log_auth_failure(None, failure.class, failure.hint.as_deref());
                        ResFrame::error(req.id, ErrorCode::Denied, AUTH_FAILED)
                    }
                },
                Ok(_) | Err(_) => {
                    ResFrame::error(req.id, ErrorCode::Invalid, "first frame must be hello")
                }
            },
            Some(Ok(Ok(_))) => ResFrame::error("", ErrorCode::Invalid, "first frame must be hello"),
        };
        sink.send(&Frame::Res(res)).await?;
        Ok(None)
    }

    /// Checks a hello's credentials. `keyless_ok` is the local-transport
    /// stance: an absent key means host authority; the WS transport
    /// requires one. Every failure class gets the same uniform wire
    /// reply; the class and hint here feed only the failure log.
    fn authenticate_hello(
        &self,
        hello: &Hello,
        keyless_ok: bool,
    ) -> Result<ConnIdentity, AuthFailure> {
        let caps = known_caps(&hello.caps);
        let Some(token) = hello.key.as_deref() else {
            if keyless_ok {
                return Ok(ConnIdentity {
                    authority: Authority::Host,
                    caps,
                });
            }
            return Err(AuthFailure {
                class: AuthClass::Malformed,
                hint: None,
            });
        };
        let Some(hint) = token_hint(token) else {
            return Err(AuthFailure {
                class: AuthClass::Malformed,
                hint: None,
            });
        };
        let verdict = match &self.core {
            Some(core) => core.key_registry().verify(token),
            None => Verification::Unknown,
        };
        match verdict {
            Verification::Valid(row) => Ok(ConnIdentity {
                authority: Authority::Key {
                    id: row.id,
                    scopes: row.scopes,
                    profile: row.profile,
                },
                caps,
            }),
            Verification::Revoked(row) => Err(AuthFailure {
                class: AuthClass::Revoked,
                hint: Some(row.hint),
            }),
            Verification::Unknown => Err(AuthFailure {
                class: AuthClass::Unknown,
                hint: Some(hint),
            }),
        }
    }

    /// Decodes an inbound request and routes it: the slow, connection-free
    /// prefixes (`session.create`, `image.build`, `image.fetch`, and the
    /// `engine.login` setup) go to the `JoinSet` and are finalized on the
    /// loop; everything else is answered inline.
    async fn dispatch<K>(
        &self,
        req: ReqFrame,
        sink: &mut K,
        conn: &mut Connection,
        tasks: &mut JoinSet<HandlerOutcome>,
    ) -> Result<(), ServeError>
    where
        K: for<'a> Sink<&'a Frame, Error = FramingError> + Unpin,
    {
        let id = req.id;
        let request = match decode_request(&id, &req.r#type, &req.data) {
            Ok(request) => request,
            Err(res) => return Ok(sink.send(&Frame::Res(res)).await?),
        };
        // Every request passes the authority gate before any handler,
        // inline or offloaded, sees it.
        if let Some(res) = self.gate(&id, &request, conn).await {
            return Ok(sink.send(&Frame::Res(res)).await?);
        }
        // The offloaded prefixes need only a cloned core; the loop returns
        // to select right after spawning. A store-only server keeps the
        // inline path, which answers these with `not implemented`.
        match (&self.core, request) {
            (Some(core), Request::SessionCreate(spec)) => {
                let mut spec = *spec;
                let owner = conn.authority.key_id().map(str::to_owned);
                if let Err(res) = resolve_keyed_profiles(core, &id, &conn.authority, &mut spec) {
                    return Ok(sink.send(&Frame::Res(res)).await?);
                }
                let core = core.clone();
                let capacity = self.capacity.clone();
                let store = Arc::clone(&self.store);
                tasks.spawn(async move {
                    let reservation = match admit(capacity.as_ref(), &store, &id).await {
                        Ok(reservation) => reservation,
                        Err(res) => return HandlerOutcome::Simple { res },
                    };
                    let steer = core.manager().steer_capabilities(spec.profiles.keys());
                    let result = core.create_session_owned(spec, owner).await;
                    // The reservation covers the create until its session
                    // is on disk, where the next admission's count sees it.
                    drop(reservation);
                    HandlerOutcome::Create { id, steer, result }
                });
                Ok(())
            }
            (Some(core), Request::SessionFork(spec)) => {
                let owner = conn.authority.key_id().map(str::to_owned);
                let core = core.clone();
                let capacity = self.capacity.clone();
                let store = Arc::clone(&self.store);
                tasks.spawn(fork_outcome(core, capacity, store, id, spec, owner));
                Ok(())
            }
            (Some(core), Request::ImageBuild(_)) => {
                let core = core.clone();
                tasks.spawn(async move {
                    HandlerOutcome::Simple {
                        res: image_build_res(&core, &id).await,
                    }
                });
                Ok(())
            }
            (Some(core), Request::ImageFetch(fetch)) => {
                let core = core.clone();
                tasks.spawn(async move {
                    HandlerOutcome::Simple {
                        res: image_fetch_res(&core, &id, fetch).await,
                    }
                });
                Ok(())
            }
            (Some(core), Request::EngineLogin(login)) => {
                let core = core.clone();
                tasks.spawn(async move {
                    let result = login_setup(&core, &id, login).await;
                    HandlerOutcome::Login {
                        id,
                        kind: LoginKind::Engine,
                        result,
                    }
                });
                Ok(())
            }
            (Some(core), Request::AccountLogin(mut login)) => {
                // The target owner is authority-shaped; resolve it here
                // where the connection is at hand, and offload the rest.
                let owner = match account_login_owner(&id, &conn.authority, login.owner.take()) {
                    Ok(owner) => owner,
                    Err(res) => return Ok(sink.send(&Frame::Res(res)).await?),
                };
                let core = core.clone();
                tasks.spawn(async move {
                    let result = account_login_setup(&core, &id, login, owner).await;
                    HandlerOutcome::Login {
                        id,
                        kind: LoginKind::Account,
                        result,
                    }
                });
                Ok(())
            }
            (_, request) => self.handle_request(id, request, sink, conn).await,
        }
    }

    /// Gates one decoded request against the connection's authority, at
    /// the one seam every request passes through. Host authority passes
    /// everything. A keyed connection is checked scope-first (a miss is
    /// `denied`), then a non-admin key gets the keyed `session.create`
    /// restrictions and session visibility: a request naming a session
    /// the key does not own is answered `not_found` here, byte-identical
    /// to a session that does not exist. Returns the refusal to answer
    /// with, or `None` to let the request through.
    async fn gate(&self, id: &str, request: &Request, conn: &Connection) -> Option<ResFrame> {
        let Authority::Key {
            id: key,
            scopes,
            profile,
        } = &conn.authority
        else {
            return None;
        };
        if !scopes_allow(scopes, required_grant(request)) {
            return Some(ResFrame::error(
                id,
                ErrorCode::Denied,
                format!("{} is outside the key's scopes", request.wire_type()),
            ));
        }
        // Admin sees every session and creates as the host does.
        if scopes.contains(&Scope::Admin) {
            return None;
        }
        if let Request::SessionCreate(spec) = request
            && let Some(refusal) = keyed_create_refusal(id, spec, profile.is_some())
        {
            return Some(refusal);
        }
        // A keyed fork inherits the parent's resolved profiles; the
        // key's profile binding stays the only credential selector.
        // `workspace` is a mode, not a host path, so it stays open.
        if let Request::SessionFork(spec) = request
            && !spec.profiles.is_empty()
        {
            return Some(ResFrame::error(
                id,
                ErrorCode::Invalid,
                "profiles is not accepted on a keyed fork; the key's profile binding \
                 selects credentials",
            ));
        }
        if let Some(sid) = addressed_session(request)
            && !self.session_visible(key, sid).await
        {
            return Some(ResFrame::error(
                id,
                ErrorCode::NotFound,
                format!("session {sid} not found"),
            ));
        }
        // Answers address a session through a pending id; resolve it here
        // so another tenant's id answers exactly as an unknown one.
        if let Some(core) = &self.core {
            let harness = core.harness();
            match request {
                Request::QuestionAnswer(answer) => {
                    if let Some(sid) = harness.question_session(&answer.question_id)
                        && !self.session_visible(key, &sid).await
                    {
                        let miss = AnswerError::NotFound {
                            id: answer.question_id.clone(),
                        };
                        return Some(ResFrame::error(id, ErrorCode::NotFound, error_chain(&miss)));
                    }
                }
                Request::ApprovalAnswer(answer) => {
                    if let Some(sid) = harness.approval_session(&answer.approval_id)
                        && !self.session_visible(key, &sid).await
                    {
                        let miss = AnswerError::NotFound {
                            id: answer.approval_id.clone(),
                        };
                        return Some(ResFrame::error(id, ErrorCode::NotFound, error_chain(&miss)));
                    }
                }
                Request::ToolResult(result) => {
                    if let Some(sid) = harness.callback_session(&result.call_id)
                        && !self.session_visible(key, &sid).await
                    {
                        return Some(ResFrame::error(
                            id,
                            ErrorCode::NotFound,
                            format!("no pending call {}", result.call_id),
                        ));
                    }
                }
                _ => {}
            }
        }
        None
    }

    /// Whether the key may see the session: the session's meta records
    /// the key as owner. A missing session, a foreign owner, and an
    /// unreadable meta all read invisible, so the answer never discloses
    /// existence.
    async fn session_visible(&self, key: &str, sid: &str) -> bool {
        let store = Arc::clone(&self.store);
        let owned = sid.to_owned();
        match run_store(move || store.read_meta(&owned)).await {
            Ok(meta) => meta.owner.as_deref() == Some(key),
            Err(_) => false,
        }
    }

    /// Finalizes an offloaded handler on the loop: writes its response and
    /// mutates the connection, so the single-writer and within-request
    /// ordering invariants hold across the async boundary.
    async fn finalize_outcome<K>(
        &self,
        outcome: HandlerOutcome,
        sink: &mut K,
        conn: &mut Connection,
    ) -> Result<(), ServeError>
    where
        K: for<'a> Sink<&'a Frame, Error = FramingError> + Unpin,
    {
        match outcome {
            HandlerOutcome::Simple { res } => {
                sink.send(&Frame::Res(res)).await?;
            }
            HandlerOutcome::Create { id, steer, result } => match result {
                Ok(session) => {
                    let sid = session.id().to_owned();
                    let res = ok_res(
                        &id,
                        &SessionCreateOk {
                            session: sid.clone(),
                            steer,
                        },
                    );
                    sink.send(&Frame::Res(res)).await?;
                    match self.begin_stream(conn, &sid, 0).await {
                        Ok(start) => self.stream_events(sid, 0, start, sink, conn).await?,
                        Err(failure) => {
                            tracing::warn!(
                                sid,
                                error = %error_chain(&failure),
                                "created session's event stream failed"
                            );
                        }
                    }
                }
                Err(e) => sink.send(&Frame::Res(ctx_res(&id, &e))).await?,
            },
            HandlerOutcome::Login { id, kind, result } => match result {
                Err(res) => sink.send(&Frame::Res(res)).await?,
                Ok(setup) => {
                    let LoginSetup {
                        engine,
                        profile,
                        flow,
                        prompts,
                        input,
                        cancel,
                    } = setup;
                    let login_id = format!("l{}", NEXT_LOGIN.fetch_add(1, Ordering::Relaxed));
                    let res = match kind {
                        LoginKind::Engine => ok_res(
                            &id,
                            &EngineLoginOk {
                                login_id: login_id.clone(),
                            },
                        ),
                        LoginKind::Account => ok_res(
                            &id,
                            &AccountLoginOk {
                                login: login_id.clone(),
                                engine: engine.clone(),
                                account: profile.clone(),
                            },
                        ),
                    };
                    let driver = tokio::spawn(drive_login(
                        LoginIdentity {
                            login_id: login_id.clone(),
                            engine,
                            profile,
                        },
                        flow,
                        prompts,
                        conn.live_tx.clone(),
                    ));
                    conn.logins.insert(
                        login_id,
                        LoginEntry {
                            input,
                            cancel,
                            driver,
                        },
                    );
                    sink.send(&Frame::Res(res)).await?;
                }
            },
        }
        Ok(())
    }

    async fn handle_request<K>(
        &self,
        id: String,
        request: Request,
        sink: &mut K,
        conn: &mut Connection,
    ) -> Result<(), ServeError>
    where
        K: for<'a> Sink<&'a Frame, Error = FramingError> + Unpin,
    {
        match request {
            Request::Hello(hello) => {
                let res = hello_res(&id, &hello);
                sink.send(&Frame::Res(res)).await?;
            }
            // A core-backed create is offloaded before it reaches here, so
            // only the store-only path remains.
            Request::SessionCreate(_) => {
                let res = ResFrame::error(&id, ErrorCode::Unsupported, "not implemented");
                sink.send(&Frame::Res(res)).await?;
            }
            Request::SessionList(list) => {
                if list.filter.is_some() {
                    // No filter shape exists in the contract yet.
                    let res = ResFrame::error(id, ErrorCode::Invalid, "filter is not supported");
                    return Ok(sink.send(&Frame::Res(res)).await?);
                }
                let store = Arc::clone(&self.store);
                // A tenant's listing is exactly its own sessions; host
                // and admin see every session, ownerless ones included.
                let tenant = conn.authority.tenant_key().map(str::to_owned);
                let res = match run_store(move || store.list_sessions()).await {
                    Ok(listing) => {
                        let sessions = listing
                            .sessions
                            .into_iter()
                            .filter(|(_, meta)| match &tenant {
                                Some(key) => meta.owner.as_deref() == Some(key),
                                None => true,
                            })
                            .map(|(sid, meta)| SessionSummary {
                                session: sid,
                                state: meta.state,
                                profiles: meta.config.profiles,
                                engine: meta.config.engine,
                                pins: meta.pins,
                                kit: meta.config.kit,
                                lineage: meta.lineage,
                            })
                            .collect();
                        ok_res(&id, &SessionListOk { sessions })
                    }
                    Err(failure) => failure.into_res(&id),
                };
                sink.send(&Frame::Res(res)).await?;
            }
            Request::SessionAttach(attach) => {
                self.attach(&id, attach, sink, conn).await?;
            }
            Request::SessionDetach(detach) => {
                let res = if let Some(attached) = conn.attached.remove(&detach.session) {
                    attached.forwarder.abort();
                    if let Some(bridge) = self.bridge_clients() {
                        bridge.detach(&detach.session, &conn.owner);
                    }
                    ResFrame::ok_empty(&id)
                } else {
                    // Not streaming this session; detach is a no-op when it
                    // exists and not_found when it does not.
                    let store = Arc::clone(&self.store);
                    let sid = detach.session;
                    match run_store(move || store.read_meta(&sid)).await {
                        Ok(_) => ResFrame::ok_empty(&id),
                        Err(failure) => failure.into_res(&id),
                    }
                };
                sink.send(&Frame::Res(res)).await?;
            }
            Request::Shutdown(_) => {
                sink.send(&Frame::Res(ResFrame::ok_empty(&id))).await?;
                self.cancel.cancel();
            }
            request => {
                let res = match &self.core {
                    Some(core) => self.answer_core(core, &id, request, conn).await,
                    None => ResFrame::error(&id, ErrorCode::Unsupported, "not implemented"),
                };
                sink.send(&Frame::Res(res)).await?;
            }
        }
        Ok(())
    }

    /// Answers a core-backed request that replies with a single frame;
    /// the streaming requests are handled in
    /// [`Server::handle_request`] directly.
    async fn answer_core(
        &self,
        core: &Ctx,
        id: &str,
        request: Request,
        conn: &mut Connection,
    ) -> ResFrame {
        match request {
            Request::SessionSend(send) => match send_routed(core, &send).await {
                Ok(interrupted) => send_res(id, send.restart, interrupted),
                Err(e) => ctx_res(id, &e),
            },
            Request::SessionRun(run) => {
                let restart = run.restart;
                match run_routed(core, run).await {
                    Ok(interrupted) => send_res(id, restart, interrupted),
                    Err(e) => ctx_res(id, &e),
                }
            }
            Request::SessionSteer(steer) => match steer_routed(core, &steer).await {
                Ok(ok) => ok_res(id, &ok),
                Err(e) => ctx_res(id, &e),
            },
            Request::SessionInterrupt(interrupt) => {
                match interrupt_routed(core, &interrupt.session, interrupt.agent.as_deref()).await {
                    Ok(()) => ResFrame::ok_empty(id),
                    Err(e) => ctx_res(id, &e),
                }
            }
            Request::SessionKill(kill) => match kill_routed(core, &kill.session, None).await {
                Ok(()) => ResFrame::ok_empty(id),
                Err(e) => ctx_res(id, &e),
            },
            Request::SessionSetProfile(switch) => set_profile_res(core, id, switch).await,
            Request::SessionDelete(delete) => match core.delete_session(&delete.session).await {
                Ok(()) => ResFrame::ok_empty(id),
                Err(e) => ctx_res(id, &e),
            },
            Request::ImageStatus(_) => image_status_res(core, id).await,
            Request::QuestionAnswer(answer) => {
                let result = core
                    .harness()
                    .answer_question(&answer.question_id, answer.answers)
                    .await;
                answer_res(id, result.map(|_| ()))
            }
            Request::ApprovalAnswer(answer) => {
                let result = core.harness().answer_approval(
                    &answer.approval_id,
                    answer.allow,
                    answer.reason.as_deref(),
                );
                answer_res(id, result)
            }
            Request::ToolRegister(register) => {
                let result =
                    register_routed(core, &register.session, &conn.owner, register.tools).await;
                match result {
                    Ok(()) => {
                        // A returning owner's re-register cancels grace
                        // clocks on its pending callbacks.
                        core.harness().owner_returned(&conn.owner);
                        conn.registered_tools = true;
                        ResFrame::ok_empty(id)
                    }
                    Err(e) => ctx_res(id, &e),
                }
            }
            Request::ToolResult(result) => tool_result_res(core, id, result, conn).await,
            Request::BridgeAnswer(answer) => bridge_answer_res(core, id, answer, conn).await,
            Request::BridgeData(data) => bridge_data_res(core, id, data, conn).await,
            Request::BridgeResult(result) => bridge_result_res(core, id, result, conn).await,
            Request::ProfileCreate(create) => profile_create_res(core, id, create).await,
            Request::ProfileSetEnv(set) => profile_set_env_res(core, id, set).await,
            Request::ProfileEnv(env) => profile_env_res(core, id, env).await,
            Request::ProfileList(list) => profile_list_res(core, id, list.engine).await,
            Request::ProfileDelete(delete) => {
                profile_delete_res(core, id, delete.engine, delete.name).await
            }
            Request::KitList(_) => kit_list_res(core, id).await,
            Request::FsList(list) => fs_list_res(core, &self.store, id, list).await,
            Request::FsRead(read) => fs_read_res(core, &self.store, id, read).await,
            Request::AccountList(_) => account_list_res(core, id, &conn.authority).await,
            Request::AccountAssign(assign) => account_assign_res(core, id, assign).await,
            Request::KeyCreate(create) => key_create_res(core, id, create).await,
            Request::KeyList(_) => key_list_res(core, id),
            Request::KeyRevoke(revoke) => {
                key_revoke_res(core, &self.connections, id, revoke.key).await
            }
            Request::LoginInput(input) => login_input_res(id, input, conn).await,
            Request::LoginCancel(cancel) => login_cancel_res(id, &cancel, conn),
            Request::EngineStatus(status) => engine_status_res(core, id, status).await,
            Request::EngineModels(models) => engine_models_res(core, id, models).await,
            Request::EngineUsage(usage) => engine_usage_res(core, id, usage).await,
            Request::EngineLogout(logout) => engine_logout_res(core, id, logout).await,
            // engine.health has no host-side implementation yet; the
            // server answers it with unsupported.
            _ => ResFrame::error(id, ErrorCode::Unsupported, "not implemented"),
        }
    }

    /// Attaches the connection to a session with no gap and no duplicate
    /// between backfill and live: subscribe first, then read the backfill
    /// from the store, then forward live frames discarding seq at or below
    /// the last one the caller already has.
    async fn attach<K>(
        &self,
        id: &str,
        attach: SessionAttach,
        sink: &mut K,
        conn: &mut Connection,
    ) -> Result<(), ServeError>
    where
        K: for<'a> Sink<&'a Frame, Error = FramingError> + Unpin,
    {
        let SessionAttach { session, after_seq } = attach;
        let start = match self.begin_stream(conn, &session, after_seq).await {
            Ok(start) => start,
            Err(failure) => return Ok(sink.send(&Frame::Res(failure.into_res(id))).await?),
        };
        let res = ok_res(
            id,
            &SessionAttachOk {
                last_seq: start.last_seq,
                lineage: start.lineage.clone(),
            },
        );
        sink.send(&Frame::Res(res)).await?;
        self.stream_events(session, after_seq, start, sink, conn)
            .await
    }

    /// Opens an attach-like stream: any previous forwarder for the
    /// session goes first (so anything it still queues carries a stale
    /// generation and is dropped at the write site), then subscribe, then
    /// read the backfill from the store.
    async fn begin_stream(
        &self,
        conn: &mut Connection,
        session: &str,
        after_seq: u64,
    ) -> Result<StreamStart, StoreFailure> {
        if let Some(previous) = conn.attached.remove(session) {
            previous.forwarder.abort();
            if let Some(bridge) = self.bridge_clients() {
                bridge.detach(session, &conn.owner);
            }
        }
        let sub = self.hub.subscribe(session);
        let store = Arc::clone(&self.store);
        let sid = session.to_owned();
        let (last, backfill, lineage) = run_store(move || {
            let lineage = store.read_meta(&sid)?.lineage;
            let last = store.last_seq(&sid)?;
            let backfill = store.events_after(&sid, after_seq)?;
            Ok((last, backfill, lineage))
        })
        .await?;
        // Events may land between the two reads above; the backfill then
        // carries them, so its tail is the freshest persisted seq.
        let last_seq = backfill.last().map_or(last, |frame| frame.seq);
        Ok(StreamStart {
            sub,
            backfill,
            last_seq,
            lineage,
        })
    }

    /// Writes an opened stream's backfill and hands its subscription to a
    /// forwarder, so live frames follow with no gap and no duplicate.
    async fn stream_events<K>(
        &self,
        session: String,
        after_seq: u64,
        start: StreamStart,
        sink: &mut K,
        conn: &mut Connection,
    ) -> Result<(), ServeError>
    where
        K: for<'a> Sink<&'a Frame, Error = FramingError> + Unpin,
    {
        let StreamStart {
            sub,
            backfill,
            last_seq,
            lineage: _,
        } = start;
        let mut threshold = after_seq.max(last_seq);
        for frame in backfill {
            if self.frame_visible(&conn.owner, &frame) {
                sink.send(&Frame::Event(frame)).await?;
            }
        }
        // A session broken at attach time re-delivers its seq-0
        // `session.broken` as the last frame, after every persisted event
        // that preceded the break. The break froze the log (emission is
        // gated once broken), so a single tail read past the backfill
        // snapshot catches events that landed between the snapshot and the
        // break, which the subscription would otherwise deliver out of order
        // after the marker. Delivery is exactly-once across these direct
        // writes and the forwarder: the advanced threshold drops the
        // re-delivered tail, and `broken_delivered` drops the buffered
        // seq-0. Never zero: a tail-read failure only skips the catch-up,
        // the broken marker still goes out.
        let mut broken_delivered = false;
        let broken_reason = match &self.core {
            Some(core) => core.manager().session_broken(&session).await.ok().flatten(),
            None => None,
        };
        if let Some(reason) = broken_reason {
            let store = Arc::clone(&self.store);
            let sid = session.clone();
            let bound = threshold;
            match run_store(move || store.events_after(&sid, bound)).await {
                Ok(tail) => {
                    for frame in tail {
                        threshold = threshold.max(frame.seq);
                        if self.frame_visible(&conn.owner, &frame) {
                            sink.send(&Frame::Event(frame)).await?;
                        }
                    }
                }
                Err(e) => {
                    tracing::warn!(
                        session = %session,
                        error = %e,
                        "broken-attach tail read failed; skipping catch-up"
                    );
                }
            }
            if let Ok(frame) = EventFrame::new(
                session.as_str(),
                0,
                &Event::SessionBroken(SessionBroken { reason }),
            ) && self.frame_visible(&conn.owner, &frame)
            {
                sink.send(&Frame::Event(frame)).await?;
                broken_delivered = true;
            }
        }
        let generation = conn.next_generation;
        conn.next_generation += 1;
        let live_tx = conn.live_tx.clone();
        let forwarder = tokio::spawn(forward(
            sub,
            session.clone(),
            generation,
            threshold,
            broken_delivered,
            live_tx,
        ));
        if bridge_capable(&conn.caps, &conn.authority)
            && let Some(bridge) = self.bridge_clients()
        {
            bridge.attach(&session, &conn.owner);
        }
        conn.attached.insert(
            session,
            Attached {
                forwarder,
                generation,
            },
        );
        Ok(())
    }

    /// The core's bridge-client record; `None` on a store-only server,
    /// which runs no sessions to author prologues for.
    fn bridge_clients(&self) -> Option<Arc<BridgeClients>> {
        self.core
            .as_ref()
            .map(|core| core.manager().bridge_clients())
    }
}

/// An opened attach-like stream: the live subscription, the persisted
/// backfill, the seq the caller is complete through after it, and the
/// session's ancestry from meta.
struct StreamStart {
    sub: Subscription,
    backfill: Vec<EventFrame>,
    last_seq: u64,
    lineage: Option<Lineage>,
}

/// Runs a request against a stored session without a live task: the
/// session is adopted with any restored retry left unarmed, the request
/// runs, and the retry arms afterwards whatever the request returned, so
/// a request that cancels the retry lands before it can fire. A session
/// with an outdated engine is refused before anything touches it.
async fn adopted<T>(
    core: &Ctx,
    sid: &str,
    request: impl Future<Output = Result<T, CtxError>>,
) -> Result<T, CtxError> {
    core.manager().check_supported(sid).await?;
    core.adopt_unarmed(sid).await?;
    let result = request.await;
    if let Err(e) = core.manager().arm_retries(sid).await {
        tracing::warn!(sid, error = %e, "restored retry not armed");
    }
    result
}

/// Routes a wire send: a session with a live task takes it directly; a
/// stored session without one (orphaned, or written by an earlier
/// process) is adopted first - quiesced, re-tasked, sockets re-bound -
/// and then sent to.
async fn send_routed(core: &Ctx, send: &SessionSend) -> Result<bool, CtxError> {
    let manager = core.manager();
    let sid = &send.session;
    let agent = send.agent.as_deref();
    let text = &send.text;
    let model = send.model.as_deref();
    let effort = send.effort.as_deref();
    let engine = send.engine.as_deref();
    let restart = send.restart;
    match manager
        .send(sid, agent, text, model, effort, engine, true, restart)
        .await
    {
        Err(SessionError::NotFound { .. }) => {
            adopted(core, sid, async {
                Ok(manager
                    .send(sid, agent, text, model, effort, engine, true, restart)
                    .await?)
            })
            .await
        }
        result => Ok(result?),
    }
}

/// The ok reply to a send or run: no data, or with `restart` whether it
/// cancelled a running turn or a pending retry.
fn send_res(id: &str, restart: bool, interrupted: bool) -> ResFrame {
    if restart {
        ok_res(id, &SessionSendOk { interrupted })
    } else {
        ResFrame::ok_empty(id)
    }
}

/// Routes a wire steer the same way as a send: adoption first when the
/// session has no live task, then the manager classifies and performs
/// the delivery.
async fn steer_routed(core: &Ctx, steer: &SessionSteer) -> Result<SessionSteerOk, CtxError> {
    let manager = core.manager();
    let sid = &steer.session;
    let agent = steer.agent.as_deref();
    let restart = steer.restart;
    match manager.steer(sid, agent, &steer.text, restart).await {
        Err(SessionError::NotFound { .. }) => {
            adopted(core, sid, async {
                Ok(manager.steer(sid, agent, &steer.text, restart).await?)
            })
            .await
        }
        result => Ok(result?),
    }
}

/// Routes a wire batch run the same way as a send: adoption first when
/// the session has no live task, then the manager queues every message
/// and starts a turn on the queued input when the agent is idle.
async fn run_routed(core: &Ctx, run: SessionRun) -> Result<bool, CtxError> {
    let manager = core.manager();
    let sid = &run.session;
    let agent = run.agent.as_deref();
    let model = run.model.as_deref();
    let effort = run.effort.as_deref();
    let engine = run.engine.as_deref();
    let restart = run.restart;
    match manager
        .run(
            sid,
            agent,
            run.messages.clone(),
            model,
            effort,
            engine,
            true,
            restart,
        )
        .await
    {
        Err(SessionError::NotFound { .. }) => {
            adopted(core, sid, async {
                Ok(manager
                    .run(
                        sid,
                        agent,
                        run.messages,
                        model,
                        effort,
                        engine,
                        true,
                        restart,
                    )
                    .await?)
            })
            .await
        }
        result => Ok(result?),
    }
}

/// Routes a wire interrupt to the session task, adopting a stored
/// session without a live task first so a known session answers ok
/// (nothing runs to interrupt) rather than `not_found`. A session with an
/// outdated engine is refused instead.
async fn interrupt_routed(core: &Ctx, sid: &str, agent: Option<&str>) -> Result<(), CtxError> {
    let manager = core.manager();
    match manager.interrupt(sid, agent).await {
        Err(SessionError::NotFound { .. }) => {
            adopted(core, sid, async {
                Ok(manager.interrupt(sid, agent).await?)
            })
            .await
        }
        result => Ok(result?),
    }
}

/// Routes a wire tool registration: a session with a live task takes it
/// directly; a stored session without one is adopted first, so the
/// reattach handshake can re-register tools before the resuming send.
async fn register_routed(
    core: &Ctx,
    sid: &str,
    owner: &str,
    tools: Vec<ToolSpec>,
) -> Result<(), CtxError> {
    let harness = core.harness();
    match harness.register_tools(sid, owner, tools.clone()).await {
        Err(SessionError::NotFound { .. }) => {
            adopted(core, sid, async {
                Ok(harness.register_tools(sid, owner, tools).await?)
            })
            .await
        }
        result => Ok(result?),
    }
}

/// Validates and applies a credential-profile switch: the engine must
/// be registered, the profile name valid, and the target profile
/// authenticated (never let the operator switch onto a signed-out or
/// expired account), then the session records the switch for its next
/// turn boundary.
async fn set_profile_res(core: &Ctx, id: &str, switch: SessionSetProfile) -> ResFrame {
    let SessionSetProfile {
        session,
        engine,
        profile,
    } = switch;
    let Some(adapter) = core.manager().engine(&engine) else {
        return ResFrame::error(id, ErrorCode::Invalid, format!("unknown engine {engine}"));
    };
    let resolved = match profiles::profile(core.state_dir(), &engine, &profile) {
        Ok(resolved) => resolved,
        Err(e) => return ResFrame::error(id, profile_code(&e), error_chain(&e)),
    };
    // The session must exist and be switchable before the target account
    // is probed, so an unknown session reads as not_found rather than the
    // profile's auth state.
    let meta = {
        let store = core.store();
        let sid = session.clone();
        match run_store(move || store.read_meta(&sid)).await {
            Ok(meta) => meta,
            Err(failure) => return failure.into_res(id),
        }
    };
    if let Err(e) = core.manager().check_supported(&session).await {
        return ctx_res(id, &e.into());
    }
    if meta.state == SessionState::Killed {
        return ResFrame::error(
            id,
            ErrorCode::Conflict,
            format!("session {session} is killed"),
        );
    }
    if !meta.config.profiles.contains_key(&engine) {
        return ResFrame::error(
            id,
            ErrorCode::Invalid,
            format!("session does not use engine {engine}"),
        );
    }
    let stored = match stored_profile_env(core, id, &engine, &profile).await {
        Ok(stored) => stored,
        Err(res) => return res,
    };
    let auth = match stored.kind {
        ProfileKind::Env => Ok(env_auth_status(adapter.as_ref(), &stored.env)),
        ProfileKind::Oauth => adapter.auth_status(&resolved).await,
    };
    match auth {
        Ok(AuthStatus::Authenticated) => {}
        Ok(_) => {
            return ResFrame::error(
                id,
                ErrorCode::Denied,
                format!("profile {profile} is not authenticated"),
            );
        }
        Err(e) => return ResFrame::error(id, engine_code(&e), error_chain(&e)),
    }
    match set_profile_routed(core, &session, &engine, &profile).await {
        Ok(()) => ResFrame::ok_empty(id),
        Err(e) => ctx_res(id, &e),
    }
}

/// Routes a validated switch to the session task, adopting a stored
/// session that has no live task first.
async fn set_profile_routed(
    core: &Ctx,
    sid: &str,
    engine: &str,
    profile: &str,
) -> Result<(), CtxError> {
    let manager = core.manager();
    match manager.set_profile(sid, engine, profile).await {
        Err(SessionError::NotFound { .. }) => {
            adopted(core, sid, async {
                Ok(manager.set_profile(sid, engine, profile).await?)
            })
            .await
        }
        result => Ok(result?),
    }
}

/// Routes a wire kill through the crate teardown, which adopts a stored
/// session without a live task first and treats one already killed as a
/// no-op. A reason, when given, is recorded on the killed transition.
async fn kill_routed(core: &Ctx, sid: &str, reason: Option<&str>) -> Result<(), CtxError> {
    let session = core.session(sid).await?;
    match reason {
        Some(reason) => session.kill_with_reason(reason).await,
        None => session.kill().await,
    }
}

/// The build-context directory under the state dir the wire `image.build`
/// reads, holding the files of the repository's `image/` directory and
/// the shim binary.
const IMAGE_CONTEXT_DIR: &str = "image";

/// Connects an image builder to the core's configured Docker endpoint.
fn image_builder(core: &Ctx) -> Result<ImageBuilder, ImageError> {
    let host = &core.sandbox_config().docker_host;
    if host.is_empty() {
        ImageBuilder::connect()
    } else {
        ImageBuilder::connect_host(host)
    }
}

/// Builds the sandbox image from the state directory's build context,
/// tagged as the configured sandbox image; daemon progress lines go to
/// the debug log, and the response waits for the build.
async fn image_build_res(core: &Ctx, id: &str) -> ResFrame {
    let context_dir = core.state_dir().join(IMAGE_CONTEXT_DIR);
    let present = tokio::fs::metadata(&context_dir)
        .await
        .is_ok_and(|meta| meta.is_dir());
    if !present {
        return ResFrame::error(
            id,
            ErrorCode::Sandbox,
            format!("no image build context at {}", context_dir.display()),
        );
    }
    let request = BuildRequest {
        tag: core.sandbox_config().image.clone(),
        shim: context_dir.join(crate::image::SHIM_ENTRY),
        context_dir,
    };
    let build = async {
        image_builder(core)?
            .build(&request, |line| {
                tracing::debug!(line, "image build");
            })
            .await
    };
    match build.await {
        Ok(()) => ResFrame::ok_empty(id),
        Err(e) => ResFrame::error(id, ErrorCode::Sandbox, error_chain(&e)),
    }
}

/// Inspects the configured environment image tag and the engine-binary
/// cache at each configured engine's resolved pin.
async fn image_status_res(core: &Ctx, id: &str) -> ResFrame {
    let tag = core.sandbox_config().image.clone();
    let status = async { image_builder(core)?.status(&tag).await };
    let image = match status.await {
        Ok(StatusReport {
            present,
            label,
            stale,
            ..
        }) => ImageReport {
            present,
            label,
            stale,
        },
        Err(e) => return ResFrame::error(id, ErrorCode::Sandbox, error_chain(&e)),
    };
    let cache = core.binary_cache();
    let mut engines = Vec::new();
    for (engine, version) in core.pins() {
        engines.push(EngineBinaryStatus {
            engine: engine.clone(),
            version: version.clone(),
            present: cache.valid(engine, version).await,
        });
    }
    ok_res(id, &ImageStatusOk { image, engines })
}

/// Fetches engine binaries into the host cache: the named engine (at the
/// named or pinned version), or every configured engine at its resolved
/// pin. Already-cached versions succeed as no-ops and are listed.
async fn image_fetch_res(core: &Ctx, id: &str, fetch: ImageFetch) -> ResFrame {
    let targets = match fetch_targets(
        core.pins(),
        fetch.engine.as_deref(),
        fetch.version.as_deref(),
    ) {
        Ok(targets) => targets,
        Err(e) => return ResFrame::error(id, ErrorCode::Invalid, e.to_string()),
    };
    let cache = core.binary_cache();
    let mut fetched = Vec::new();
    for (engine, version) in targets {
        let result = cache
            .ensure(&engine, &version, |line| {
                tracing::debug!(engine, version, line, "image fetch");
            })
            .await;
        if let Err(e) = result {
            return ResFrame::error(id, e.wire_code(), error_chain(&e));
        }
        fetched.push(FetchedBinary { engine, version });
    }
    ok_res(id, &ImageFetchOk { fetched })
}

/// Lists materialized profiles with their kinds.
async fn profile_list_res(core: &Ctx, id: &str, engine: Option<String>) -> ResFrame {
    let state_dir = core.state_dir().to_owned();
    let joined = tokio::task::spawn_blocking(move || {
        let listed = profiles::list(&state_dir, engine.as_deref())?;
        let mut rows = Vec::new();
        for (engine, name) in listed {
            // A hand-corrupted env file degrades its row to the default
            // kind; one bad profile never fails the whole enumeration.
            let kind = profiles::load_env(&state_dir, &engine, &name).map_or_else(
                |e| {
                    tracing::warn!(engine, name, error = %e, "profile env unreadable; kind reads oauth");
                    ProfileKind::default()
                },
                |env| env.kind,
            );
            rows.push(ProfileSummary { engine, name, kind });
        }
        Ok::<_, ProfileError>(rows)
    })
    .await;
    match joined {
        Ok(Ok(profiles)) => ok_res(id, &ProfileListOk { profiles }),
        Ok(Err(e)) => ResFrame::error(id, profile_code(&e), error_chain(&e)),
        Err(_) => ResFrame::error(id, ErrorCode::Internal, "profile task failed"),
    }
}

/// Lists the kits under the state directory, ordered by name: each row
/// carries the redacted capability surface, or the resolve failure for
/// a broken kit.
async fn kit_list_res(core: &Ctx, id: &str) -> ResFrame {
    let state_dir = core.state_dir().to_owned();
    let registered = core.manager().registered_engines();
    let joined = tokio::task::spawn_blocking(move || kits::list(&state_dir, &registered)).await;
    match joined {
        Ok(Ok(rows)) => {
            let kits = rows
                .into_iter()
                .map(|(name, resolved)| match resolved {
                    Ok(kit) => KitRow {
                        name,
                        kit: Some(KitSurface::from(&kit)),
                        error: None,
                    },
                    Err(e) => KitRow {
                        name,
                        kit: None,
                        error: Some(error_chain(&e)),
                    },
                })
                .collect();
            ok_res(id, &KitListOk { kits })
        }
        Ok(Err(e)) => ResFrame::error(id, ErrorCode::Internal, error_chain(&e)),
        Err(_) => ResFrame::error(id, ErrorCode::Internal, "kit task failed"),
    }
}

/// Mints an API key in the registry. The token rides this response and
/// never appears again: not in the registry file, not in `key.list`,
/// not in any log.
async fn key_create_res(core: &Ctx, id: &str, create: KeyCreate) -> ResFrame {
    let registry = Arc::clone(core.key_registry());
    let joined = tokio::task::spawn_blocking(move || {
        registry.create(
            create.name.as_deref(),
            &create.scopes,
            create.profile.as_deref(),
        )
    })
    .await;
    match joined {
        Ok(Ok(minted)) => ok_res(
            id,
            &KeyCreateOk {
                key: key_info(minted.key),
                token: minted.token,
            },
        ),
        Ok(Err(e)) => ResFrame::error(id, remote_code(&e), error_chain(&e)),
        Err(_) => ResFrame::error(id, ErrorCode::Internal, "registry task failed"),
    }
}

/// Lists every key row, revoked included, ordered by created then id.
fn key_list_res(core: &Ctx, id: &str) -> ResFrame {
    let mut rows = core.key_registry().keys();
    rows.sort_by(|a, b| a.created.cmp(&b.created).then_with(|| a.id.cmp(&b.id)));
    let keys = rows.into_iter().map(key_summary).collect();
    ok_res(id, &KeyListOk { keys })
}

/// Revokes a key by id, in order: the revoked row is persisted, then
/// every live connection the key authenticated is closed, then every
/// non-terminal session the key owns is killed, then this answers - so
/// a crash never resurrects the token and a revoked tenant spends
/// nothing further.
async fn key_revoke_res(core: &Ctx, connections: &Connections, id: &str, key: String) -> ResFrame {
    let registry = Arc::clone(core.key_registry());
    let joined = tokio::task::spawn_blocking(move || registry.revoke(&key)).await;
    match joined {
        Ok(Ok(row)) => {
            connections.close_key(&row.id);
            kill_revoked_sessions(core, &row.id).await;
            ResFrame::ok_empty(id)
        }
        Ok(Err(e)) => ResFrame::error(id, remote_code(&e), error_chain(&e)),
        Err(_) => ResFrame::error(id, ErrorCode::Internal, "registry task failed"),
    }
}

/// Kills every non-terminal session a revoked key owns, exactly as
/// `session.kill` kills them, the killed transition's reason naming the
/// revocation. A session whose kill fails is logged and left as it is;
/// the revocation itself already holds.
async fn kill_revoked_sessions(core: &Ctx, key_id: &str) {
    let store = core.store();
    let listing = match run_store(move || store.list_sessions()).await {
        Ok(listing) => listing,
        Err(e) => {
            tracing::warn!(key = key_id, error = %e, "revoked key's sessions not enumerable");
            return;
        }
    };
    let reason = format!("key {key_id} revoked");
    for (sid, meta) in listing.sessions {
        if meta.owner.as_deref() != Some(key_id) || is_terminal(meta.state) {
            continue;
        }
        if let Err(e) = kill_routed(core, &sid, Some(&reason)).await {
            tracing::warn!(sid, key = key_id, error = %error_chain(&e), "revoked session kill failed");
        }
    }
}

/// A minted key's public wire fields.
fn key_info(row: KeyRow) -> KeyInfo {
    let scopes = scope_strings(&row);
    KeyInfo {
        id: row.id,
        name: row.name,
        hint: row.hint,
        scopes,
        profile: row.profile,
        created: row.created,
    }
}

/// A registry row's wire projection: everything but the hash.
fn key_summary(row: KeyRow) -> KeySummary {
    let scopes = scope_strings(&row);
    KeySummary {
        id: row.id,
        name: row.name,
        hint: row.hint,
        scopes,
        profile: row.profile,
        created: row.created,
        revoked: row.revoked,
    }
}

fn scope_strings(row: &KeyRow) -> Vec<String> {
    row.scopes
        .iter()
        .map(|scope| scope.as_str().to_owned())
        .collect()
}

fn remote_code(e: &RemoteError) -> ErrorCode {
    match e {
        RemoteError::UnknownScope { .. }
        | RemoteError::EmptyScopes
        | RemoteError::InvalidProfile { .. }
        | RemoteError::InvalidEngine { .. }
        | RemoteError::InvalidAccount { .. } => ErrorCode::Invalid,
        RemoteError::ForeignAccount { .. } => ErrorCode::Denied,
        RemoteError::NotFound { .. } => ErrorCode::NotFound,
        RemoteError::Io { .. } | RemoteError::Json { .. } | RemoteError::Corrupt { .. } => {
            ErrorCode::Internal
        }
    }
}

/// Creates an empty profile of the requested kind, validated against
/// the engine's declared profile kinds: the requested (or defaulted
/// oauth) kind must be one the adapter supports, refused as invalid
/// naming the supported kinds otherwise.
async fn profile_create_res(core: &Ctx, id: &str, create: ProfileCreate) -> ResFrame {
    let Some(adapter) = core.manager().engine(&create.engine) else {
        return ResFrame::error(
            id,
            ErrorCode::Invalid,
            format!("unknown engine {}", create.engine),
        );
    };
    let kind = create.kind.unwrap_or_default();
    let supported = adapter.supported_profile_kinds();
    if !supported.contains(&kind) {
        let names: Vec<&str> = supported.iter().copied().map(kind_name).collect();
        return ResFrame::error(
            id,
            ErrorCode::Invalid,
            format!(
                "engine {} does not support {} profiles; supported kinds: {}",
                create.engine,
                kind_name(kind),
                names.join(", ")
            ),
        );
    }
    let state_dir = core.state_dir().to_owned();
    let joined = tokio::task::spawn_blocking(move || {
        let shadow = adapter.shadow_entries();
        profiles::create(&state_dir, &create.engine, &create.name, kind, shadow)
    })
    .await;
    match joined {
        Ok(Ok(_)) => ResFrame::ok_empty(id),
        Ok(Err(e)) => ResFrame::error(id, profile_code(&e), error_chain(&e)),
        Err(_) => ResFrame::error(id, ErrorCode::Internal, "profile task failed"),
    }
}

/// A profile kind's wire name.
fn kind_name(kind: ProfileKind) -> &'static str {
    match kind {
        ProfileKind::Oauth => "oauth",
        ProfileKind::Env => "env",
    }
}

/// Replaces a profile's env map in full, validated against the
/// profile's own engine: a reserved key or an unparseable value in a
/// declared base-URL key is refused naming the key. The stored kind is
/// untouched, and the values never appear on any response.
async fn profile_set_env_res(core: &Ctx, id: &str, set: ProfileSetEnv) -> ResFrame {
    let Some(adapter) = core.manager().engine(&set.engine) else {
        return ResFrame::error(
            id,
            ErrorCode::Invalid,
            format!("unknown engine {}", set.engine),
        );
    };
    let reserved = reserved_env_union(adapter.as_ref());
    for key in set.env.keys() {
        if reserved.contains(key) {
            return ResFrame::error(
                id,
                ErrorCode::Invalid,
                format!("invalid env: {key} is reserved"),
            );
        }
    }
    for key in adapter.base_url_keys() {
        if let Some(value) = set.env.get(*key)
            && let Err(detail) = crate::egress::admission_from_url(value)
        {
            return ResFrame::error(
                id,
                ErrorCode::Invalid,
                format!("invalid env: {key}: {detail}"),
            );
        }
    }
    let state_dir = core.state_dir().to_owned();
    let joined = tokio::task::spawn_blocking(move || {
        profiles::set_env(&state_dir, &set.engine, &set.name, set.env)
    })
    .await;
    match joined {
        Ok(Ok(())) => ResFrame::ok_empty(id),
        Ok(Err(e)) => ResFrame::error(id, profile_code(&e), error_chain(&e)),
        Err(_) => ResFrame::error(id, ErrorCode::Internal, "profile task failed"),
    }
}

/// Reports a profile's env key names; the values stay host-side.
async fn profile_env_res(core: &Ctx, id: &str, env: ProfileEnv) -> ResFrame {
    let state_dir = core.state_dir().to_owned();
    let joined = tokio::task::spawn_blocking(move || {
        profiles::env_names(&state_dir, &env.engine, &env.name)
    })
    .await;
    match joined {
        Ok(Ok(keys)) => ok_res(id, &ProfileEnvOk { keys }),
        Ok(Err(e)) => ResFrame::error(id, profile_code(&e), error_chain(&e)),
        Err(_) => ResFrame::error(id, ErrorCode::Internal, "profile task failed"),
    }
}

/// Deletes one profile, then drops its account ownership row and clears
/// every profile binding naming it, persisted before the response. The
/// credential directory goes first: an ownership row over a missing
/// directory is inert, while a surviving private directory with no row
/// would rejoin the pool. A repeated delete after a crash between the
/// two steps completes the registry cleanup and answers ok.
async fn profile_delete_res(core: &Ctx, id: &str, engine: String, name: String) -> ResFrame {
    let state_dir = core.state_dir().to_owned();
    let registry = Arc::clone(core.key_registry());
    let joined = tokio::task::spawn_blocking(move || {
        let removed = profiles::delete(&state_dir, &engine, &name);
        let forgotten = match &removed {
            Ok(()) | Err(ProfileError::NotFound { .. }) => registry.forget_account(&engine, &name),
            Err(_) => Ok(false),
        };
        (removed, forgotten)
    })
    .await;
    let Ok((removed, forgotten)) = joined else {
        return ResFrame::error(id, ErrorCode::Internal, "profile task failed");
    };
    let forgotten = match forgotten {
        Ok(forgotten) => forgotten,
        Err(e) => return ResFrame::error(id, remote_code(&e), error_chain(&e)),
    };
    match removed {
        Ok(()) => ResFrame::ok_empty(id),
        Err(ProfileError::NotFound { .. }) if forgotten => ResFrame::ok_empty(id),
        Err(e) => ResFrame::error(id, profile_code(&e), error_chain(&e)),
    }
}

/// Binds or clears a profile's account for one engine. A bound account
/// must exist as a credential directory and be pool-owned or private to
/// the same profile; another profile's private account is refused.
async fn account_assign_res(core: &Ctx, id: &str, assign: AccountAssign) -> ResFrame {
    if let Some(account) = &assign.account {
        let dir = match profiles::profile(core.state_dir(), &assign.engine, account) {
            Ok(profile) => profile.dir,
            Err(e) => return ResFrame::error(id, profile_code(&e), error_chain(&e)),
        };
        match tokio::task::spawn_blocking(move || dir.is_dir()).await {
            Ok(true) => {}
            Ok(false) => {
                return ResFrame::error(
                    id,
                    ErrorCode::Invalid,
                    format!("no account {}/{account}", assign.engine),
                );
            }
            Err(_) => return ResFrame::error(id, ErrorCode::Internal, "account task failed"),
        }
    }
    let registry = Arc::clone(core.key_registry());
    let joined = tokio::task::spawn_blocking(move || {
        registry.assign(&assign.profile, &assign.engine, assign.account.as_deref())
    })
    .await;
    match joined {
        Ok(Ok(())) => ResFrame::ok_empty(id),
        Ok(Err(e)) => ResFrame::error(id, remote_code(&e), error_chain(&e)),
        Err(_) => ResFrame::error(id, ErrorCode::Internal, "registry task failed"),
    }
}

/// The caller's view over the account surface.
enum AccountView {
    /// Host authority: every account and profile, unredacted.
    Full,
    /// Admin scope: every account and profile, private accounts
    /// reduced to existence.
    Admin,
    /// `accounts` scope: the key's own profile; a key with no profile
    /// binding sees nothing.
    Tenant(Option<String>),
}

/// Answers `account.list`: the accounts on disk ordered by engine then
/// name, filtered and redacted by the caller's view, plus the visible
/// profile bindings. An ownership row over a missing directory is inert
/// and never listed.
async fn account_list_res(core: &Ctx, id: &str, authority: &Authority) -> ResFrame {
    let view = match authority {
        Authority::Host => AccountView::Full,
        Authority::Key {
            scopes, profile, ..
        } => {
            if scopes.contains(&Scope::Admin) {
                AccountView::Admin
            } else {
                AccountView::Tenant(profile.clone())
            }
        }
    };
    let state_dir = core.state_dir().to_owned();
    let joined = tokio::task::spawn_blocking(move || {
        let mut rows = Vec::new();
        for (engine, name) in profiles::list(&state_dir, None)? {
            let Ok(profile) = profiles::profile(&state_dir, &engine, &name) else {
                continue;
            };
            // A hand-corrupted env file degrades its row to the default
            // kind; one bad account never fails the whole enumeration.
            let kind = profiles::load_env(&state_dir, &engine, &name).map_or_else(
                |e| {
                    tracing::warn!(engine, name, error = %e, "account env unreadable; kind reads oauth");
                    ProfileKind::default()
                },
                |env| env.kind,
            );
            let created = std::fs::metadata(&profile.dir)
                .map_or_else(|_| rfc3339_secs(0), |meta| dir_created(&meta));
            rows.push((engine, name, kind, created));
        }
        Ok::<_, ProfileError>(rows)
    })
    .await;
    let rows = match joined {
        Ok(Ok(rows)) => rows,
        Ok(Err(e)) => return ResFrame::error(id, profile_code(&e), error_chain(&e)),
        Err(_) => return ResFrame::error(id, ErrorCode::Internal, "account task failed"),
    };
    let registry = core.key_registry();
    let mut accounts = Vec::new();
    for (engine, name, kind, created) in rows {
        let owner = registry.account_owner(&engine, &name);
        let (visible, redacted) = match (&view, &owner) {
            (AccountView::Full, _) | (AccountView::Admin, AccountOwner::Pool) => (true, false),
            (AccountView::Admin, AccountOwner::Profile(_)) => (true, true),
            (AccountView::Tenant(Some(profile)), AccountOwner::Profile(holder)) => {
                (holder == profile, false)
            }
            (AccountView::Tenant(_), _) => (false, false),
        };
        if !visible {
            continue;
        }
        let account = if redacted || kind == ProfileKind::Env {
            // An env account has no credential artifacts to read.
            None
        } else if let Some(adapter) = core.manager().engine(&engine)
            && let Ok(profile) = profiles::profile(core.state_dir(), &engine, &name)
        {
            let info = adapter.account(&profile).await;
            Some(AccountIdentity {
                email: info.email,
                plan: info.plan,
                paid_until: info.paid_until,
                subscribed_since: info.subscribed_since,
            })
        } else {
            None
        };
        accounts.push(AccountEntry {
            engine,
            name,
            owner,
            created,
            kind: (!redacted).then_some(kind),
            account,
        });
    }
    let profiles = match &view {
        AccountView::Full | AccountView::Admin => registry.profiles(),
        AccountView::Tenant(Some(profile)) => {
            BTreeMap::from([(profile.clone(), registry.profile_bindings(profile))])
        }
        AccountView::Tenant(None) => BTreeMap::new(),
    };
    ok_res(id, &AccountListOk { accounts, profiles })
}

/// The directory's creation instant, RFC 3339; filesystems without a
/// birth time fall back to the modification time.
fn dir_created(meta: &std::fs::Metadata) -> String {
    let time = meta
        .created()
        .or_else(|_| meta.modified())
        .unwrap_or(std::time::UNIX_EPOCH);
    let secs = time
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    rfc3339_secs(secs)
}

fn rfc3339_secs(secs: u64) -> String {
    crate::engine::rfc3339_utc(i64::try_from(secs).unwrap_or(i64::MAX))
}

/// The default `fs.read` window length in bytes.
const FS_READ_DEFAULT_LEN: u64 = 262_144;

/// The ceiling on one `fs.read` window, pre-encoding; larger requests
/// are clamped to it.
const FS_READ_MAX_LEN: u64 = 1_048_576;

/// A workspace read failure and the code it answers with.
#[derive(Debug, thiserror::Error)]
enum FsError {
    #[error("no such session")]
    UnknownSession,
    #[error("invalid name {name:?}")]
    InvalidSession { name: String },
    #[error("invalid path")]
    InvalidPath,
    #[error("not found")]
    NotFound,
    #[error("{0}")]
    Internal(String),
}

impl FsError {
    fn into_res(self, id: &str) -> ResFrame {
        let code = match &self {
            Self::InvalidSession { .. } | Self::InvalidPath => ErrorCode::Invalid,
            Self::UnknownSession | Self::NotFound => ErrorCode::NotFound,
            Self::Internal(_) => ErrorCode::Internal,
        };
        ResFrame::error(id, code, self.to_string())
    }
}

/// Runs a blocking workspace read off the runtime.
async fn run_fs<T, F>(op: F) -> Result<T, FsError>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, FsError> + Send + 'static,
{
    match tokio::task::spawn_blocking(op).await {
        Ok(result) => result,
        Err(_) => Err(FsError::Internal("fs task failed".to_owned())),
    }
}

/// The session's workspace host directory, resolved as the sandbox
/// resolves it: an explicit `workspace` in the recorded config wins,
/// otherwise the session-owned directory.
fn workspace_root(state_dir: &Path, store: &Arc<dyn Store>, sid: &str) -> Result<PathBuf, FsError> {
    let meta = match store.read_meta(sid) {
        Ok(meta) => meta,
        Err(StoreError::NotFound { .. }) => return Err(FsError::UnknownSession),
        Err(StoreError::InvalidName { name }) => return Err(FsError::InvalidSession { name }),
        Err(e) => return Err(FsError::Internal(error_chain(&e))),
    };
    let mounts = profiles::session_mounts(
        state_dir,
        sid,
        meta.config.workspace.as_deref().map(Path::new),
        &meta.config.profiles,
        &meta.pins,
        None,
        None,
    )
    .map_err(|e| FsError::Internal(error_chain(&e)))?;
    mounts
        .into_iter()
        .find(|mount| mount.container == ctx_core::profiles::WORKSPACE_MOUNT)
        .map(|mount| mount.host)
        .ok_or_else(|| FsError::Internal("no workspace mount".to_owned()))
}

/// Resolves a workspace-relative path to a real filesystem path.
/// Absolute paths and non-plain components are refused before any
/// filesystem access; the target is then canonicalized and re-checked
/// for containment, so a symlink planted inside the workspace cannot
/// lead outside it.
fn resolve_workspace_path(root: &Path, rel: &str) -> Result<PathBuf, FsError> {
    let rel = Path::new(rel);
    if rel.is_absolute()
        || !rel
            .components()
            .all(|part| matches!(part, Component::Normal(_)))
    {
        return Err(FsError::InvalidPath);
    }
    let root = root.canonicalize().map_err(|_| FsError::NotFound)?;
    let target = root
        .join(rel)
        .canonicalize()
        .map_err(|_| FsError::NotFound)?;
    if !target.starts_with(&root) {
        return Err(FsError::InvalidPath);
    }
    Ok(target)
}

/// Answers `fs.list`: one level of the session's workspace, entries
/// ordered by name and classified without following symlinks. Entries
/// that vanish or turn unreadable mid-listing are skipped.
async fn fs_list_res(core: &Ctx, store: &Arc<dyn Store>, id: &str, list: FsList) -> ResFrame {
    let state_dir = core.state_dir().to_owned();
    let store = Arc::clone(store);
    let listed = run_fs(move || {
        let root = workspace_root(&state_dir, &store, &list.session)?;
        let dir = resolve_workspace_path(&root, list.path.as_deref().unwrap_or(""))?;
        if !dir.is_dir() {
            return Err(FsError::NotFound);
        }
        let mut entries = Vec::new();
        for entry in std::fs::read_dir(&dir).map_err(|_| FsError::NotFound)? {
            let Ok(entry) = entry else { continue };
            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            // DirEntry::metadata does not follow symlinks, so a broken
            // link still lists.
            let Ok(meta) = entry.metadata() else { continue };
            let kind = if file_type.is_symlink() {
                FsEntryKind::Symlink
            } else if file_type.is_dir() {
                FsEntryKind::Dir
            } else if file_type.is_file() {
                FsEntryKind::File
            } else {
                FsEntryKind::Other
            };
            let mtime = meta
                .modified()
                .ok()
                .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |since| since.as_secs());
            entries.push(FsEntry {
                name: entry.file_name().to_string_lossy().into_owned(),
                kind,
                size: if kind == FsEntryKind::File {
                    meta.len()
                } else {
                    0
                },
                mtime: rfc3339_secs(mtime),
            });
        }
        entries.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(FsListOk { entries })
    })
    .await;
    match listed {
        Ok(ok) => ok_res(id, &ok),
        Err(e) => e.into_res(id),
    }
}

/// Answers `fs.read`: one window of a workspace file's bytes, base64.
/// The window is `len` bytes from `offset`; an offset at or past the
/// end reads empty with `eof` true. Reads are best-effort snapshots
/// racing live agent writes.
async fn fs_read_res(core: &Ctx, store: &Arc<dyn Store>, id: &str, read: FsRead) -> ResFrame {
    let state_dir = core.state_dir().to_owned();
    let store = Arc::clone(store);
    let window = run_fs(move || {
        let root = workspace_root(&state_dir, &store, &read.session)?;
        let path = resolve_workspace_path(&root, &read.path)?;
        if !path.is_file() {
            return Err(FsError::NotFound);
        }
        let mut file = std::fs::File::open(&path).map_err(|_| FsError::NotFound)?;
        let size = file
            .metadata()
            .map_err(|e| FsError::Internal(e.to_string()))?
            .len();
        let offset = read.offset.unwrap_or(0);
        let len = read.len.unwrap_or(FS_READ_DEFAULT_LEN).min(FS_READ_MAX_LEN);
        if offset >= size {
            return Ok(FsReadOk {
                data: String::new(),
                eof: true,
                size,
            });
        }
        file.seek(SeekFrom::Start(offset))
            .map_err(|e| FsError::Internal(e.to_string()))?;
        let want = usize::try_from(len.min(size - offset))
            .map_err(|e| FsError::Internal(e.to_string()))?;
        let mut bytes = vec![0u8; want];
        let mut filled = 0;
        while filled < bytes.len() {
            match file.read(&mut bytes[filled..]) {
                Ok(0) => break,
                Ok(n) => filled += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(FsError::Internal(e.to_string())),
            }
        }
        bytes.truncate(filled);
        let eof = offset + u64::try_from(filled).unwrap_or(u64::MAX) >= size;
        Ok(FsReadOk {
            data: crate::base64::encode(&bytes),
            eof,
            size,
        })
    })
    .await;
    match window {
        Ok(ok) => ok_res(id, &ok),
        Err(e) => e.into_res(id),
    }
}

/// Maps a core failure onto the closed error-code set.
fn ctx_res(id: &str, e: &CtxError) -> ResFrame {
    let code = match e {
        CtxError::Config { .. } | CtxError::Store(StoreError::InvalidName { .. }) => {
            ErrorCode::Invalid
        }
        CtxError::Store(StoreError::NotFound { .. }) => ErrorCode::NotFound,
        CtxError::Session(e) => e.wire_code(),
        CtxError::Sandbox(_) => ErrorCode::Sandbox,
        CtxError::Profile(e) => profile_code(e),
        CtxError::Remote(e) => remote_code(e),
        CtxError::Engine(e) => engine_code(e),
        CtxError::Answer(e) => answer_code(e),
        CtxError::Fork(_) => ErrorCode::Invalid,
        CtxError::Store(_) | CtxError::Harness(_) | CtxError::Proxy(_) | CtxError::Task => {
            ErrorCode::Internal
        }
    };
    let message = match e {
        // The text tells the caller what to do; it goes out as it is.
        CtxError::Session(refusal @ SessionError::EngineOutdated { .. }) => refusal.to_string(),
        e => error_chain(e),
    };
    ResFrame::error(id, code, message)
}

fn profile_code(e: &ProfileError) -> ErrorCode {
    match e {
        ProfileError::InvalidName { .. } => ErrorCode::Invalid,
        ProfileError::NotFound { .. } => ErrorCode::NotFound,
        ProfileError::Exists { .. } => ErrorCode::Conflict,
        ProfileError::ShadowOccupied { .. }
        | ProfileError::Io { .. }
        | ProfileError::Json { .. } => ErrorCode::Internal,
    }
}

fn answer_code(e: &AnswerError) -> ErrorCode {
    match e {
        AnswerError::Stale { .. } => ErrorCode::Stale,
        AnswerError::NotFound { .. } => ErrorCode::NotFound,
        AnswerError::Invalid { .. } => ErrorCode::Invalid,
        AnswerError::Session(e) => e.wire_code(),
    }
}

/// Answers for a routed question, approval, or callback resolution.
fn answer_res(id: &str, result: Result<(), AnswerError>) -> ResFrame {
    match result {
        Ok(()) => ResFrame::ok_empty(id),
        Err(e) => ResFrame::error(id, answer_code(&e), error_chain(&e)),
    }
}

/// Routes a client's `bridge.answer` under its connection identity.
async fn bridge_answer_res(
    core: &Ctx,
    id: &str,
    answer: BridgeAnswer,
    conn: &Connection,
) -> ResFrame {
    let result = core
        .harness()
        .bridge_answer(&conn.owner, &answer.bridge, answer.allow, answer.reason)
        .await;
    bridge_res(id, result)
}

/// Routes a client's `bridge.data` chunk under its connection identity.
async fn bridge_data_res(core: &Ctx, id: &str, data: BridgeData, conn: &Connection) -> ResFrame {
    let result = core
        .harness()
        .bridge_data(
            &conn.owner,
            &data.bridge,
            &data.stream,
            &data.data,
            data.eof,
        )
        .await;
    bridge_res(id, result)
}

/// Routes a client's `bridge.result` under its connection identity.
async fn bridge_result_res(
    core: &Ctx,
    id: &str,
    result: BridgeResult,
    conn: &Connection,
) -> ResFrame {
    let routed = core
        .harness()
        .bridge_result(&conn.owner, &result.bridge, result.exit, result.error)
        .await;
    bridge_res(id, routed)
}

/// Answers a routed `bridge.answer`, `bridge.data`, or `bridge.result`.
fn bridge_res(id: &str, result: Result<(), harness::BridgeRefusal>) -> ResFrame {
    match result {
        Ok(()) => ResFrame::ok_empty(id),
        Err(e) => {
            let code = match &e {
                harness::BridgeRefusal::NotFound { .. } => ErrorCode::NotFound,
                harness::BridgeRefusal::Denied => ErrorCode::Denied,
                harness::BridgeRefusal::Stale { .. } => ErrorCode::Stale,
                harness::BridgeRefusal::Invalid { .. } => ErrorCode::Invalid,
            };
            ResFrame::error(id, code, e.to_string())
        }
    }
}

/// Resolves a callback tool call. A result is accepted from any
/// connection attached to the call's session, not just the tool's
/// owner.
async fn tool_result_res(core: &Ctx, id: &str, result: ToolResult, conn: &Connection) -> ResFrame {
    let Some(sid) = core.harness().callback_session(&result.call_id) else {
        return ResFrame::error(
            id,
            ErrorCode::NotFound,
            format!("no pending call {}", result.call_id),
        );
    };
    if !conn.attached.contains_key(&sid) {
        return ResFrame::error(id, ErrorCode::Denied, "not attached to the call's session");
    }
    let outcome = match (result.result, result.error) {
        (_, Some(error)) => Err(error),
        (value, None) => Ok(value.unwrap_or(Value::Null)),
    };
    let applied = core.harness().tool_result(&result.call_id, outcome).await;
    answer_res(id, applied.map(|_| ()))
}

/// Feeds a pasted value into a live login flow this connection issued.
async fn login_input_res(id: &str, input: LoginInput, conn: &Connection) -> ResFrame {
    let unknown = || {
        ResFrame::error(
            id,
            ErrorCode::NotFound,
            format!("no login flow {}", input.login_id),
        )
    };
    let Some(entry) = conn.logins.get(&input.login_id) else {
        return unknown();
    };
    // A closed feed means the flow just finished; to the caller that is
    // the same unknown flow.
    if entry.input.send(input.value).await.is_err() {
        return unknown();
    }
    ResFrame::ok_empty(id)
}

/// Cancels a live login flow this connection issued: the flow's token
/// fires, the adapter tears down what it holds, and the flow still ends
/// with its `login.done` event.
fn login_cancel_res(id: &str, cancel: &LoginCancel, conn: &Connection) -> ResFrame {
    let Some(entry) = conn.logins.get(&cancel.login_id) else {
        return ResFrame::error(
            id,
            ErrorCode::NotFound,
            format!("no login flow {}", cancel.login_id),
        );
    };
    entry.cancel.cancel();
    ResFrame::ok_empty(id)
}

/// Reads a profile's stored kind and env map off the loop; a profile
/// without an env file is `oauth` with an empty map. The error side is
/// the response frame to write.
async fn stored_profile_env(
    core: &Ctx,
    id: &str,
    engine: &str,
    name: &str,
) -> Result<profiles::ProfileEnv, ResFrame> {
    let state_dir = core.state_dir().to_owned();
    let engine = engine.to_owned();
    let name = name.to_owned();
    let joined =
        tokio::task::spawn_blocking(move || profiles::load_env(&state_dir, &engine, &name)).await;
    match joined {
        Ok(Ok(stored)) => Ok(stored),
        Ok(Err(e)) => Err(ResFrame::error(id, profile_code(&e), error_chain(&e))),
        Err(_) => Err(ResFrame::error(
            id,
            ErrorCode::Internal,
            "profile task failed",
        )),
    }
}

/// Refuses a management operation on an env-kind profile with the
/// given code and message; an oauth profile passes through. The error
/// side is the response frame to write.
async fn refuse_env_profile(
    core: &Ctx,
    id: &str,
    engine: &str,
    name: &str,
    refusal: ErrorCode,
    message: impl FnOnce() -> String,
) -> Result<(), ResFrame> {
    match stored_profile_env(core, id, engine, name).await {
        Ok(stored) if stored.kind == ProfileKind::Env => {
            Err(ResFrame::error(id, refusal, message()))
        }
        Ok(_) => Ok(()),
        Err(res) => Err(res),
    }
}

/// An env-kind profile's auth state: authenticated when any of the
/// adapter's declared auth keys is present non-empty in the profile's
/// env map. The adapter's artifact-reading inspection is never
/// consulted; an env profile has no credential artifacts.
fn env_auth_status(adapter: &dyn Engine, env: &BTreeMap<String, String>) -> AuthStatus {
    let authenticated = adapter
        .required_auth_keys()
        .iter()
        .any(|key| env.get(*key).is_some_and(|value| !value.is_empty()));
    if authenticated {
        AuthStatus::Authenticated
    } else {
        AuthStatus::Unauthenticated
    }
}

/// Answers `engine.status` from token-free inspection: the named
/// profile, or every materialized profile of the engine. An oauth
/// profile answers from the adapter's credential artifacts; an env
/// profile answers from its env map, with the account fields unknown.
async fn engine_status_res(core: &Ctx, id: &str, status: EngineStatus) -> ResFrame {
    let Some(engine) = core.manager().engine(&status.engine) else {
        return ResFrame::error(
            id,
            ErrorCode::Invalid,
            format!("unknown engine {}", status.engine),
        );
    };
    let names = if let Some(name) = status.profile {
        vec![name]
    } else {
        let state_dir = core.state_dir().to_owned();
        let engine_id = status.engine.clone();
        let joined =
            tokio::task::spawn_blocking(move || profiles::list(&state_dir, Some(&engine_id))).await;
        match joined {
            Ok(Ok(profiles)) => profiles.into_iter().map(|(_, name)| name).collect(),
            Ok(Err(e)) => return ResFrame::error(id, profile_code(&e), error_chain(&e)),
            Err(_) => return ResFrame::error(id, ErrorCode::Internal, "profile task failed"),
        }
    };
    let mut rows = Vec::new();
    for name in names {
        let profile = match profiles::profile(core.state_dir(), &status.engine, &name) {
            Ok(profile) => profile,
            Err(e) => return ResFrame::error(id, profile_code(&e), error_chain(&e)),
        };
        let stored = match stored_profile_env(core, id, &status.engine, &name).await {
            Ok(stored) => stored,
            Err(res) => return res,
        };
        if stored.kind == ProfileKind::Env {
            rows.push(ProfileAuth {
                name,
                status: auth_state(env_auth_status(engine.as_ref(), &stored.env)),
                email: None,
                plan: None,
                paid_until: None,
                subscribed_since: None,
            });
            continue;
        }
        match engine.auth_status(&profile).await {
            Ok(auth) => {
                let account = engine.account(&profile).await;
                rows.push(ProfileAuth {
                    name,
                    status: auth_state(auth),
                    email: account.email,
                    plan: account.plan,
                    paid_until: account.paid_until,
                    subscribed_since: account.subscribed_since,
                });
            }
            Err(e) => return ResFrame::error(id, engine_code(&e), error_chain(&e)),
        }
    }
    ok_res(
        id,
        &EngineStatusOk {
            engine: status.engine,
            profiles: rows,
        },
    )
}

/// The profile targeted when `engine.models`, `engine.usage`, or
/// `engine.logout` names none.
const DEFAULT_PROFILE: &str = "default";

async fn engine_models_res(core: &Ctx, id: &str, models: EngineModels) -> ResFrame {
    let profile = models.profile.as_deref().unwrap_or(DEFAULT_PROFILE);
    if let Err(res) = refuse_env_profile(
        core,
        id,
        &models.engine,
        profile,
        ErrorCode::Unsupported,
        || format!("env profile {profile} has no model listing"),
    )
    .await
    {
        return res;
    }
    match core.engine_models(&models.engine, profile).await {
        Ok(list) => ok_res(
            id,
            &EngineModelsOk {
                engine: models.engine,
                profile: profile.to_owned(),
                models: list
                    .into_iter()
                    .map(|m| ModelSummary {
                        id: m.id,
                        display_name: m.display_name,
                    })
                    .collect(),
            },
        ),
        // Invalid to match engine.status's unknown-engine answer.
        Err(CtxError::Session(SessionError::UnknownEngine { engine })) => {
            ResFrame::error(id, ErrorCode::Invalid, format!("unknown engine {engine}"))
        }
        Err(e) => ctx_res(id, &e),
    }
}

async fn engine_usage_res(core: &Ctx, id: &str, usage: EngineUsage) -> ResFrame {
    let profile = usage.profile.as_deref().unwrap_or(DEFAULT_PROFILE);
    if let Err(res) = refuse_env_profile(
        core,
        id,
        &usage.engine,
        profile,
        ErrorCode::Unsupported,
        || format!("env profile {profile} has no usage report"),
    )
    .await
    {
        return res;
    }
    match core.engine_usage(&usage.engine, profile).await {
        Ok(info) => ok_res(
            id,
            &EngineUsageOk {
                engine: usage.engine,
                profile: profile.to_owned(),
                usage: info.detail,
                fetched_at: info.fetched_at,
            },
        ),
        // Invalid to match engine.status's unknown-engine answer.
        Err(CtxError::Session(SessionError::UnknownEngine { engine })) => {
            ResFrame::error(id, ErrorCode::Invalid, format!("unknown engine {engine}"))
        }
        Err(e) => ctx_res(id, &e),
    }
}

/// Answers `engine.logout` with the adapter's host-side credential
/// removal; a profile already logged out answers ok all the same. An
/// env profile refuses: it has no credential artifacts, and its env
/// map is removed only by `profile.delete`.
async fn engine_logout_res(core: &Ctx, id: &str, logout: EngineLogout) -> ResFrame {
    let profile = logout.profile.as_deref().unwrap_or(DEFAULT_PROFILE);
    if let Err(res) = refuse_env_profile(
        core,
        id,
        &logout.engine,
        profile,
        ErrorCode::Invalid,
        || format!("env profile {profile} has no logout; profile.delete removes it"),
    )
    .await
    {
        return res;
    }
    match core.engine_logout(&logout.engine, profile).await {
        Ok(()) => ResFrame::ok_empty(id),
        // Invalid to match engine.status's unknown-engine answer.
        Err(CtxError::Session(SessionError::UnknownEngine { engine })) => {
            ResFrame::error(id, ErrorCode::Invalid, format!("unknown engine {engine}"))
        }
        Err(e) => ctx_res(id, &e),
    }
}

fn auth_state(auth: AuthStatus) -> ProfileAuthState {
    match auth {
        AuthStatus::Authenticated => ProfileAuthState::Authenticated,
        AuthStatus::Unauthenticated => ProfileAuthState::Unauthenticated,
        AuthStatus::Expired => ProfileAuthState::Expired,
    }
}

fn engine_code(e: &EngineError) -> ErrorCode {
    match e {
        EngineError::Unsupported { .. } => ErrorCode::Unsupported,
        EngineError::Failed { .. } => ErrorCode::Engine,
    }
}

/// The connection-free prefix of an engine login: materializes the
/// profile and builds the adapter's flow. Runs off the loop; the loop
/// finalizes the result. On success it hands back the built flow plus the
/// channels, token, and identity the loop needs to start driving it; the
/// error side is already the response frame to write.
async fn login_setup(core: &Ctx, id: &str, login: EngineLogin) -> Result<LoginSetup, ResFrame> {
    let Some(engine) = core.manager().engine(&login.engine) else {
        return Err(ResFrame::error(
            id,
            ErrorCode::Invalid,
            format!("unknown engine {}", login.engine),
        ));
    };
    refuse_env_profile(
        core,
        id,
        &login.engine,
        &login.profile,
        ErrorCode::Invalid,
        || format!("env profile {} has no login flow", login.profile),
    )
    .await?;
    adapter_login_setup(
        core,
        id,
        &engine,
        &login.engine,
        &login.profile,
        &login.method,
    )
    .await
}

/// Materializes the target credential directory and builds the
/// adapter's login flow with its prompt, input, and cancel wiring;
/// shared by `engine.login` and the non-api-key arm of `account.login`.
/// An engine whose declared profile kinds exclude `oauth` has no login
/// flow at all - a login fills oauth credential artifacts - so the
/// request is refused before it can materialize a profile of a kind
/// `profile.create` would reject.
async fn adapter_login_setup(
    core: &Ctx,
    id: &str,
    engine: &Arc<dyn Engine>,
    engine_id: &str,
    name: &str,
    method: &str,
) -> Result<LoginSetup, ResFrame> {
    if !engine
        .supported_profile_kinds()
        .contains(&ProfileKind::Oauth)
    {
        return Err(ResFrame::error(
            id,
            ErrorCode::Invalid,
            format!("engine {engine_id} does not support oauth profiles and has no login flow"),
        ));
    }
    let profile = ensure_profile(core, id, engine.as_ref(), name).await?;
    let (prompt_tx, prompt_rx) = mpsc::channel(LOGIN_QUEUE);
    let (input_tx, input_rx) = mpsc::channel(LOGIN_QUEUE);
    let cancel = CancellationToken::new();
    let flow = engine
        .login(LoginCtx {
            profile: &profile,
            method,
            cancel: cancel.clone(),
            events: LoginSink::new(prompt_tx),
            input: LoginInputs::new(input_rx),
        })
        .await;
    let flow = match flow {
        Ok(flow) => flow,
        Err(e) => return Err(ResFrame::error(id, engine_code(&e), error_chain(&e))),
    };
    Ok(LoginSetup {
        engine: engine_id.to_owned(),
        profile: profile.name,
        flow,
        prompts: prompt_rx,
        input: input_tx,
        cancel,
    })
}

/// Materializes a credential directory off the loop; the error side is
/// the response frame to write.
async fn ensure_profile(
    core: &Ctx,
    id: &str,
    engine: &dyn Engine,
    name: &str,
) -> Result<Profile, ResFrame> {
    let state_dir = core.state_dir().to_owned();
    let shadow = engine.shadow_entries();
    let engine = engine.id();
    let name = name.to_owned();
    let joined = tokio::task::spawn_blocking(move || {
        profiles::ensure(&state_dir, engine.as_str(), &name, shadow)
    })
    .await;
    match joined {
        Ok(Ok(profile)) => Ok(profile),
        Ok(Err(e)) => Err(ResFrame::error(id, profile_code(&e), error_chain(&e))),
        Err(_) => Err(ResFrame::error(
            id,
            ErrorCode::Internal,
            "profile task failed",
        )),
    }
}

/// Resolves the owner an `account.login` lands under. Host authority
/// and admin keys take the requested owner, defaulting to the pool; an
/// `accounts`-scoped key adds only to its own profile, so a requested
/// owner is refused and the key's profile binding is required.
fn account_login_owner(
    id: &str,
    authority: &Authority,
    requested: Option<AccountOwner>,
) -> Result<AccountOwner, ResFrame> {
    let Authority::Key {
        scopes, profile, ..
    } = authority
    else {
        return Ok(requested.unwrap_or(AccountOwner::Pool));
    };
    if scopes.contains(&Scope::Admin) {
        return Ok(requested.unwrap_or(AccountOwner::Pool));
    }
    if requested.is_some() {
        return Err(ResFrame::error(
            id,
            ErrorCode::Invalid,
            "owner is not accepted under the accounts scope; the account lands in the \
             key's own profile",
        ));
    }
    match profile {
        Some(profile) => Ok(AccountOwner::Profile(profile.clone())),
        None => Err(ResFrame::error(
            id,
            ErrorCode::Invalid,
            "the key has no profile binding",
        )),
    }
}

/// The connection-free prefix of an account login: resolves the target
/// account name under the owner, builds the method's flow, and arms
/// the success landing that records ownership and binding.
async fn account_login_setup(
    core: &Ctx,
    id: &str,
    login: AccountLogin,
    owner: AccountOwner,
) -> Result<LoginSetup, ResFrame> {
    let Some(engine) = core.manager().engine(&login.engine) else {
        return Err(ResFrame::error(
            id,
            ErrorCode::Invalid,
            format!("unknown engine {}", login.engine),
        ));
    };
    let account = match &login.account {
        Some(name) => {
            let profile = match profiles::profile(core.state_dir(), &login.engine, name) {
                Ok(profile) => profile,
                Err(e) => return Err(ResFrame::error(id, profile_code(&e), error_chain(&e))),
            };
            let exists = tokio::fs::metadata(&profile.dir)
                .await
                .is_ok_and(|meta| meta.is_dir());
            // One answer for a missing account and a foreign one, so
            // the refusal discloses nothing about other owners'
            // accounts.
            if !exists || core.key_registry().account_owner(&login.engine, name) != owner {
                return Err(ResFrame::error(
                    id,
                    ErrorCode::Invalid,
                    format!("no account {}/{name} of the target owner", login.engine),
                ));
            }
            name.clone()
        }
        None => mint_unique_account(core, id, &login.engine).await?,
    };
    let setup = if login.method == "api_key" {
        api_key_login_setup(core, id, engine.as_ref(), &login.engine, &account).await?
    } else {
        refuse_env_profile(
            core,
            id,
            &login.engine,
            &account,
            ErrorCode::Invalid,
            || format!("env account {account} has no login flow"),
        )
        .await?;
        adapter_login_setup(core, id, &engine, &login.engine, &account, &login.method).await?
    };
    Ok(arm_landing(setup, Arc::clone(core.key_registry()), owner))
}

/// Mints an account name unique within the engine: one whose credential
/// directory does not exist yet.
async fn mint_unique_account(core: &Ctx, id: &str, engine: &str) -> Result<String, ResFrame> {
    for _ in 0..32 {
        let name = crate::remote::mint_account_name(engine);
        let profile = match profiles::profile(core.state_dir(), engine, &name) {
            Ok(profile) => profile,
            Err(e) => return Err(ResFrame::error(id, profile_code(&e), error_chain(&e))),
        };
        if tokio::fs::metadata(&profile.dir).await.is_err() {
            return Ok(name);
        }
    }
    Err(ResFrame::error(
        id,
        ErrorCode::Internal,
        format!("cannot mint a unique account name for engine {engine}"),
    ))
}

/// Builds the sandbox-free api-key flow: one prompt asking for the
/// key, one input carrying it, and the value landing in the account's
/// env file under the adapter's first declared auth key. The value is
/// write-only: it reaches the 0600 host-side env file and nothing
/// else - no event, response, or log carries it.
async fn api_key_login_setup(
    core: &Ctx,
    id: &str,
    engine: &dyn Engine,
    engine_id: &str,
    account: &str,
) -> Result<LoginSetup, ResFrame> {
    let Some(env_key) = engine.required_auth_keys().first().copied() else {
        return Err(ResFrame::error(
            id,
            ErrorCode::Unsupported,
            format!("engine {engine_id} declares no auth env keys"),
        ));
    };
    ensure_profile(core, id, engine, account).await?;
    let (prompt_tx, prompt_rx) = mpsc::channel(LOGIN_QUEUE);
    let (input_tx, input_rx) = mpsc::channel(LOGIN_QUEUE);
    let cancel = CancellationToken::new();
    let events = LoginSink::new(prompt_tx);
    let mut input = LoginInputs::new(input_rx);
    let state_dir = core.state_dir().to_owned();
    let flow_engine = engine_id.to_owned();
    let flow_account = account.to_owned();
    let flow_cancel = cancel.clone();
    let flow = LoginFlow {
        task: Box::pin(async move {
            events
                .prompt(LoginPromptDetail {
                    url: None,
                    user_code: None,
                    instructions: format!("paste the api key to store as {env_key}"),
                })
                .await;
            let value = tokio::select! {
                () = flow_cancel.cancelled() => None,
                value = input.recv() => value,
            };
            let Some(value) = value else {
                return Err(EngineError::Failed {
                    message: "login cancelled".to_owned(),
                });
            };
            let joined = tokio::task::spawn_blocking(move || {
                let mut stored = profiles::load_env(&state_dir, &flow_engine, &flow_account)?;
                stored.kind = ProfileKind::Env;
                stored.env.insert(env_key.to_owned(), value);
                profiles::save_env(&state_dir, &flow_engine, &flow_account, &stored)
            })
            .await;
            match joined {
                Ok(Ok(())) => Ok(Some(format!("api key stored as {env_key}"))),
                Ok(Err(e)) => Err(EngineError::Failed {
                    message: error_chain(&e),
                }),
                Err(_) => Err(EngineError::Failed {
                    message: "env task failed".to_owned(),
                }),
            }
        }),
    };
    Ok(LoginSetup {
        engine: engine_id.to_owned(),
        profile: account.to_owned(),
        flow,
        prompts: prompt_rx,
        input: input_tx,
        cancel,
    })
}

/// Arms a flow's success landing: after the flow's own task succeeds
/// (the credential artifacts are on disk), the ownership row and, for
/// a profile owner, the profile's engine binding are persisted before
/// the flow resolves - so `login.done` never reports an account the
/// registry does not hold.
fn arm_landing(mut setup: LoginSetup, registry: Arc<Registry>, owner: AccountOwner) -> LoginSetup {
    let engine = setup.engine.clone();
    let account = setup.profile.clone();
    let task = setup.flow.task;
    setup.flow = LoginFlow {
        task: Box::pin(async move {
            let detail = task.await?;
            let joined = tokio::task::spawn_blocking(move || {
                registry.record_account(&engine, &account, &owner)
            })
            .await;
            match joined {
                Ok(Ok(())) => Ok(detail),
                Ok(Err(e)) => Err(EngineError::Failed {
                    message: format!("account not recorded: {}", error_chain(&e)),
                }),
                Err(_) => Err(EngineError::Failed {
                    message: "account not recorded: registry task failed".to_owned(),
                }),
            }
        }),
    };
    setup
}

/// The built login flow and everything the loop needs to start driving
/// it. Discarded when the connection closes before finalize: dropping the
/// unpolled [`LoginFlow`] runs none of its body, so no sandbox or proxy
/// listener is ever provisioned.
struct LoginSetup {
    engine: String,
    profile: String,
    flow: LoginFlow,
    prompts: mpsc::Receiver<LoginPromptDetail>,
    input: mpsc::Sender<String>,
    cancel: CancellationToken,
}

/// The result of an offloaded handler prefix, tagged with its request id
/// so the loop can finalize it (write the sink, mutate the connection).
enum HandlerOutcome {
    /// A handler whose whole response, id and all, was computed off the
    /// loop.
    Simple { res: ResFrame },
    /// A created session, to be answered then streamed from seq 0, or the
    /// core failure to answer with.
    Create {
        id: String,
        /// The steer capability block for the create's profiled engines.
        steer: BTreeMap<String, SteerCapability>,
        result: Result<Session, CtxError>,
    },
    /// A built login flow to answer then drive, or the response frame to
    /// write on a setup failure.
    Login {
        id: String,
        kind: LoginKind,
        result: Result<LoginSetup, ResFrame>,
    },
}

/// Which request opened a login flow, deciding the ok payload shape.
enum LoginKind {
    Engine,
    Account,
}

/// The identifiers stamped into one flow's `login.*` events.
struct LoginIdentity {
    login_id: String,
    engine: String,
    profile: String,
}

/// Streams one login flow: prompts as they arrive, then the completion,
/// as `login.*` event frames with `sid` = the flow id and `seq` counted
/// from 1, into the issuing connection's funnel only - never the store
/// or the hub.
async fn drive_login(
    who: LoginIdentity,
    flow: LoginFlow,
    mut prompts: mpsc::Receiver<LoginPromptDetail>,
    tx: mpsc::Sender<LiveItem>,
) {
    let mut task = flow.task;
    let mut seq = 0;
    let mut open = true;
    let result = loop {
        tokio::select! {
            result = task.as_mut() => break result,
            prompt = prompts.recv(), if open => match prompt {
                Some(prompt) => {
                    seq += 1;
                    send_login_event(&tx, &who, seq, prompt_event(&who, prompt)).await;
                }
                None => open = false,
            },
        }
    };
    // The flow owned the prompt sender; dropping the finished task ends
    // the stream so its queued tail drains before the done event.
    drop(task);
    while let Some(prompt) = prompts.recv().await {
        seq += 1;
        send_login_event(&tx, &who, seq, prompt_event(&who, prompt)).await;
    }
    let (ok, detail) = match result {
        Ok(detail) => (true, detail),
        Err(e) => (false, Some(error_chain(&e))),
    };
    seq += 1;
    let done = Event::LoginDone(LoginDone {
        login_id: who.login_id.clone(),
        ok,
        detail,
    });
    send_login_event(&tx, &who, seq, done).await;
    let _ = tx
        .send(LiveItem::LoginEnded {
            login_id: who.login_id,
        })
        .await;
}

fn prompt_event(who: &LoginIdentity, prompt: LoginPromptDetail) -> Event {
    Event::LoginPrompt(LoginPrompt {
        login_id: who.login_id.clone(),
        engine: who.engine.clone(),
        profile: who.profile.clone(),
        url: prompt.url,
        user_code: prompt.user_code,
        instructions: prompt.instructions,
    })
}

/// Queues one `login.*` frame for the issuing connection. A failed send
/// means the connection is gone; the flow is being cancelled and the
/// remaining events have no audience.
async fn send_login_event(
    tx: &mpsc::Sender<LiveItem>,
    who: &LoginIdentity,
    seq: u64,
    event: Event,
) {
    if let Ok(frame) = EventFrame::new(who.login_id.as_str(), seq, &event) {
        let _ = tx.send(LiveItem::Login(frame)).await;
    }
}

/// The next frame from a connection's bridge outbox; pends forever when
/// the connection has none.
async fn recv_bridge(rx: &mut Option<mpsc::Receiver<EventFrame>>) -> Option<EventFrame> {
    match rx {
        Some(rx) => rx.recv().await,
        None => std::future::pending().await,
    }
}

/// One item from a frame transport: a transport failure, or a frame that
/// may itself have failed to parse.
type FrameItem = Result<Result<Frame, serde_json::Error>, FramingError>;

/// The uniform wire message for every authentication failure class, so
/// the reply never distinguishes unknown from revoked.
const AUTH_FAILED: &str = "authentication failed";

/// The authority a connection acts with, fixed at hello.
#[derive(Debug)]
enum Authority {
    /// A local same-uid connection with no key: passes every scope and
    /// visibility check.
    Host,
    /// A key-authenticated connection.
    Key {
        id: String,
        scopes: Vec<Scope>,
        /// The key's bound profile name; a keyed non-admin
        /// `session.create` resolves its credential profiles from it.
        profile: Option<String>,
    },
}

impl Authority {
    /// The key id acting through this connection; `None` for host
    /// authority.
    fn key_id(&self) -> Option<&str> {
        match self {
            Self::Host => None,
            Self::Key { id, .. } => Some(id),
        }
    }

    /// The key id whose visibility bounds this connection: `None` for
    /// host authority and admin-scoped keys, which see every session.
    fn tenant_key(&self) -> Option<&str> {
        match self {
            Self::Host => None,
            Self::Key { id, scopes, .. } => {
                if scopes.contains(&Scope::Admin) {
                    None
                } else {
                    Some(id)
                }
            }
        }
    }
}

/// A connection's authenticated authority and advertised capabilities.
struct ConnIdentity {
    authority: Authority,
    caps: Vec<String>,
}

/// The least grant a request needs under a keyed connection.
#[derive(Debug, Clone, Copy)]
enum Grant {
    /// Not scope-gated: hello re-negotiation, and the login drive ops,
    /// which follow flow ownership - each connection reaches exactly
    /// the flows it opened, and any other flow id is `not_found`.
    Any,
    Read,
    Sessions,
    Accounts,
    Admin,
}

/// The grant table. Requests granted to no non-admin scope are
/// admin-or-host-only; the wildcard arm keeps that the default for
/// anything added later.
fn required_grant(request: &Request) -> Grant {
    match request {
        Request::Hello(_) | Request::LoginInput(_) | Request::LoginCancel(_) => Grant::Any,
        Request::SessionList(_)
        | Request::SessionAttach(_)
        | Request::SessionDetach(_)
        | Request::FsList(_)
        | Request::FsRead(_) => Grant::Read,
        Request::SessionCreate(_)
        | Request::SessionFork(_)
        | Request::SessionSend(_)
        | Request::SessionSteer(_)
        | Request::SessionRun(_)
        | Request::SessionInterrupt(_)
        | Request::SessionKill(_)
        | Request::SessionDelete(_)
        | Request::QuestionAnswer(_)
        | Request::ApprovalAnswer(_)
        | Request::ToolRegister(_)
        | Request::ToolResult(_)
        | Request::BridgeAnswer(_)
        | Request::BridgeData(_)
        | Request::BridgeResult(_) => Grant::Sessions,
        Request::AccountList(_) | Request::AccountLogin(_) => Grant::Accounts,
        // session.set_profile and account.assign name credential
        // profiles by name, which a tenant must not do; the rest is
        // server management.
        _ => Grant::Admin,
    }
}

/// Whether a key's scopes satisfy a grant: `admin` implies everything,
/// and `sessions` implies `read`.
fn scopes_allow(scopes: &[Scope], grant: Grant) -> bool {
    if scopes.contains(&Scope::Admin) {
        return true;
    }
    match grant {
        Grant::Any => true,
        Grant::Read => scopes.contains(&Scope::Read) || scopes.contains(&Scope::Sessions),
        Grant::Sessions => scopes.contains(&Scope::Sessions),
        Grant::Accounts => scopes.contains(&Scope::Accounts),
        Grant::Admin => false,
    }
}

/// Whether a connection can serve client-bridge calls for the sessions
/// it attaches: it advertised the `bridge` capability at hello and its
/// authority covers the bridge answer surface.
fn bridge_capable(caps: &[String], authority: &Authority) -> bool {
    caps.iter().any(|cap| cap == "bridge")
        && match authority {
            Authority::Host => true,
            Authority::Key { scopes, .. } => scopes_allow(scopes, Grant::Sessions),
        }
}

/// The session a request addresses, when it addresses one by id.
fn addressed_session(request: &Request) -> Option<&str> {
    match request {
        Request::SessionFork(r) => Some(&r.session),
        Request::SessionSend(r) => Some(&r.session),
        Request::SessionSteer(r) => Some(&r.session),
        Request::SessionRun(r) => Some(&r.session),
        Request::SessionInterrupt(r) => Some(&r.session),
        Request::SessionAttach(r) => Some(&r.session),
        Request::SessionDetach(r) => Some(&r.session),
        Request::SessionSetProfile(r) => Some(&r.session),
        Request::SessionKill(r) => Some(&r.session),
        Request::SessionDelete(r) => Some(&r.session),
        Request::ToolRegister(r) => Some(&r.session),
        Request::FsList(r) => Some(&r.session),
        Request::FsRead(r) => Some(&r.session),
        _ => None,
    }
}

/// Decodes a request frame's payload; the error side is the response
/// frame to write.
fn decode_request(id: &str, wire_type: &str, data: &Value) -> Result<Request, ResFrame> {
    match Request::decode(wire_type, data) {
        Ok(request) => Ok(request),
        Err(crate::wire::DecodeError::UnknownType(t)) => Err(ResFrame::error(
            id,
            ErrorCode::Unsupported,
            format!("unknown type {t}"),
        )),
        Err(crate::wire::DecodeError::Payload(e)) => {
            Err(ResFrame::error(id, ErrorCode::Invalid, e.to_string()))
        }
    }
}

/// Resolves a keyed non-admin create's credential profiles: a tenant's
/// credential selector is its key's profile, whose registry bindings
/// become the per-engine profiles map local callers pass explicitly.
/// The gate already refused an explicit map and a profile-less key; an
/// engine the session needs with no binding fails here, before any
/// sandbox work.
fn resolve_keyed_profiles(
    core: &Ctx,
    id: &str,
    authority: &Authority,
    spec: &mut SessionCreate,
) -> Result<(), ResFrame> {
    let Authority::Key {
        scopes,
        profile: Some(profile),
        ..
    } = authority
    else {
        return Ok(());
    };
    if scopes.contains(&Scope::Admin) {
        return Ok(());
    }
    let bindings = core.key_registry().profile_bindings(profile);
    if !bindings.contains_key(&spec.engine) {
        return Err(ResFrame::error(
            id,
            ErrorCode::Invalid,
            format!(
                "profile {profile} binds no account for engine {}",
                spec.engine
            ),
        ));
    }
    spec.profiles = bindings;
    Ok(())
}

/// The keyed non-admin `session.create` restrictions: the spec may not
/// select credentials, mount host paths, or pull kit secrets; the key's
/// profile binding must exist to resolve credentials.
fn keyed_create_refusal(id: &str, spec: &SessionCreate, bound: bool) -> Option<ResFrame> {
    if !spec.profiles.is_empty() {
        return Some(ResFrame::error(
            id,
            ErrorCode::Invalid,
            "profiles is not accepted on a keyed create; the key's profile binding \
             selects credentials",
        ));
    }
    if spec.workspace.is_some() {
        return Some(ResFrame::error(
            id,
            ErrorCode::Invalid,
            "workspace is not accepted on a keyed create",
        ));
    }
    if spec.kit.is_some() {
        return Some(ResFrame::error(
            id,
            ErrorCode::Denied,
            "kit is not available to a keyed create",
        ));
    }
    let failover = spec
        .policies
        .as_ref()
        .and_then(|policies| policies.rate_limit.as_ref())
        .is_some_and(|rate_limit| match rate_limit {
            RateLimitPolicy::All(action) => matches!(action, RateLimitAction::Failover(_)),
            RateLimitPolicy::PerEngine(actions) => actions
                .values()
                .any(|action| matches!(action, RateLimitAction::Failover(_))),
        });
    if failover {
        return Some(ResFrame::error(
            id,
            ErrorCode::Invalid,
            "a failover rate-limit action is not available to a keyed create; \
             failover names accounts",
        ));
    }
    if !bound {
        return Some(ResFrame::error(
            id,
            ErrorCode::Invalid,
            "the key has no profile binding",
        ));
    }
    None
}

/// The error reason a create refused by the capacity ceiling carries.
const AT_CAPACITY: &str = "at_capacity";

/// Runs an offloaded `session.fork`: capacity admission first, exactly
/// as a create, then the core's resolution and validation. The
/// reservation covers the fork until its session is on disk, where the
/// next admission's count sees it; a failed fork releases the slot
/// here.
async fn fork_outcome(
    core: Ctx,
    capacity: Option<Arc<Capacity>>,
    store: Arc<dyn Store>,
    id: String,
    spec: SessionFork,
    owner: Option<String>,
) -> HandlerOutcome {
    let reservation = match admit(capacity.as_ref(), &store, &id).await {
        Ok(reservation) => reservation,
        Err(res) => return HandlerOutcome::Simple { res },
    };
    let result = core.fork_session_owned(spec, owner).await;
    drop(reservation);
    let res = match result {
        Ok(fork) => ok_res(
            &id,
            &SessionForkOk {
                session: fork.session.id().to_owned(),
                seq: fork.seq,
                mechanism: fork.mechanism,
                engine: fork.engine,
                model: fork.model,
            },
        ),
        Err(e) => ctx_res(&id, &e),
    };
    HandlerOutcome::Simple { res }
}

/// Admits one session-creating request (`session.create`,
/// `session.fork`) against the capacity ceiling: the reservation to
/// hold until the new session is on disk, or the refusal to answer
/// with. No ceiling admits without a reservation.
async fn admit(
    capacity: Option<&Arc<Capacity>>,
    store: &Arc<dyn Store>,
    id: &str,
) -> Result<Option<CapacityReservation>, ResFrame> {
    let Some(capacity) = capacity else {
        return Ok(None);
    };
    match capacity.reserve(store).await {
        Ok(Some(reservation)) => Ok(Some(reservation)),
        Ok(None) => Err(ResFrame::error_with_reason(
            id,
            ErrorCode::Denied,
            format!("at capacity: {} non-terminal sessions", capacity.max),
            AT_CAPACITY,
        )),
        Err(failure) => Err(failure.into_res(id)),
    }
}

/// Whether a session state stops counting against the capacity ceiling.
fn is_terminal(state: SessionState) -> bool {
    matches!(
        state,
        SessionState::Completed | SessionState::Failed | SessionState::Killed
    )
}

/// The `[remote] max_sessions` ceiling: a daemon-wide cap on
/// non-terminal sessions (`created`, `running`, `waiting_input`,
/// `suspended`, `orphaned`), counted across every owner and transport.
/// An admitted create holds a reservation until its session's meta is
/// on disk, so concurrent creates cannot slip past the ceiling
/// together.
#[derive(Debug)]
struct Capacity {
    max: u32,
    /// Creates admitted but not yet visible in the store.
    reserved: Mutex<u32>,
}

impl Capacity {
    fn new(max: u32) -> Self {
        Self {
            max,
            reserved: Mutex::new(0),
        }
    }

    /// Admits one create against the ceiling: counts the store's
    /// non-terminal sessions and reserves a slot while the count plus
    /// outstanding reservations stays below the ceiling. `None` means
    /// at capacity.
    ///
    /// # Errors
    ///
    /// Returns an error when the store cannot be enumerated.
    async fn reserve(
        self: &Arc<Self>,
        store: &Arc<dyn Store>,
    ) -> Result<Option<CapacityReservation>, StoreFailure> {
        let store = Arc::clone(store);
        let listing = run_store(move || store.list_sessions()).await?;
        let live = listing
            .sessions
            .iter()
            .filter(|(_, meta)| !is_terminal(meta.state))
            .count();
        let live = u32::try_from(live).unwrap_or(u32::MAX);
        let mut reserved = self.lock();
        if live.saturating_add(*reserved) >= self.max {
            return Ok(None);
        }
        *reserved += 1;
        drop(reserved);
        Ok(Some(CapacityReservation {
            capacity: Arc::clone(self),
        }))
    }

    fn lock(&self) -> MutexGuard<'_, u32> {
        self.reserved.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// One admitted create's slot; released on drop.
struct CapacityReservation {
    capacity: Arc<Capacity>,
}

impl Drop for CapacityReservation {
    fn drop(&mut self) {
        let mut reserved = self.capacity.lock();
        *reserved = reserved.saturating_sub(1);
    }
}

/// The logged class of an authentication failure; the wire reply never
/// distinguishes them.
#[derive(Debug, Clone, Copy)]
enum AuthClass {
    Malformed,
    Unknown,
    Revoked,
    Throttled,
}

impl AuthClass {
    fn as_str(self) -> &'static str {
        match self {
            Self::Malformed => "malformed",
            Self::Unknown => "unknown",
            Self::Revoked => "revoked",
            Self::Throttled => "throttled",
        }
    }
}

/// A refused hello: the class and hint feed the failure log; the wire
/// reply is the uniform `denied`.
struct AuthFailure {
    class: AuthClass,
    hint: Option<String>,
}

/// One warn line per authentication failure: source address when the
/// transport has one, failure class, and the token's hint when it
/// parses. Never the token.
fn log_auth_failure(ip: Option<IpAddr>, class: AuthClass, hint: Option<&str>) {
    let class = class.as_str();
    let hint = hint.unwrap_or("");
    if let Some(ip) = ip {
        tracing::warn!(%ip, class, hint, "connection authentication failed");
    } else {
        tracing::warn!(class, hint, "connection authentication failed");
    }
}

/// The capability strings the protocol defines; hellos advertising
/// anything else have those entries ignored.
const KNOWN_CAPS: &[&str] = &["bridge"];

fn known_caps(advertised: &[String]) -> Vec<String> {
    let mut caps: Vec<String> = advertised
        .iter()
        .filter(|cap| KNOWN_CAPS.contains(&cap.as_str()))
        .cloned()
        .collect();
    caps.dedup();
    caps
}

/// The loggable hint of a well-formed token: `ctx_` plus its first 8 hex
/// characters. `None` when the token does not parse, so a log line never
/// carries arbitrary caller bytes.
fn token_hint(token: &str) -> Option<String> {
    let hex = token.strip_prefix("ctx_")?;
    let well_formed = hex.len() == 64
        && hex
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase());
    well_formed.then(|| token[..12].to_owned())
}

/// Live keyed connections, by key id: each registers a cancellation
/// token at hello and deregisters when it closes. Revocation drops a
/// key's connections by firing every token it holds.
#[derive(Debug, Default)]
struct Connections {
    next: AtomicU64,
    by_key: Mutex<HashMap<String, HashMap<u64, CancellationToken>>>,
}

impl Connections {
    fn register(self: &Arc<Self>, key_id: &str) -> ConnGuard {
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let token = CancellationToken::new();
        self.lock()
            .entry(key_id.to_owned())
            .or_default()
            .insert(id, token.clone());
        ConnGuard {
            connections: Arc::clone(self),
            key_id: key_id.to_owned(),
            id,
            token,
        }
    }

    /// Cancels every live connection the key authenticated.
    fn close_key(&self, key_id: &str) {
        let tokens = self.lock().remove(key_id);
        if let Some(tokens) = tokens {
            for token in tokens.into_values() {
                token.cancel();
            }
        }
    }

    fn lock(&self) -> MutexGuard<'_, HashMap<String, HashMap<u64, CancellationToken>>> {
        self.by_key.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// One keyed connection's registration; deregisters on drop.
struct ConnGuard {
    connections: Arc<Connections>,
    key_id: String,
    id: u64,
    token: CancellationToken,
}

impl ConnGuard {
    /// The token revocation fires to drop this connection.
    fn token(&self) -> CancellationToken {
        self.token.clone()
    }
}

impl Drop for ConnGuard {
    fn drop(&mut self) {
        let mut by_key = self.connections.lock();
        if let Some(tokens) = by_key.get_mut(&self.key_id) {
            tokens.remove(&self.id);
            if tokens.is_empty() {
                by_key.remove(&self.key_id);
            }
        }
    }
}

/// Per-connection routing state: the funnel live frames are written
/// through, and one forwarder per attached session.
struct Connection {
    /// The tool-owner id callback tools registered on this connection are
    /// held under: unique per connection (`conn<n>`), disjoint from the
    /// `crate` owner in-process registrations use.
    owner: String,
    /// The authority the hello authenticated, fixed for the
    /// connection's life.
    authority: Authority,
    /// The recognized capability strings the hello advertised.
    caps: Vec<String>,
    live_tx: mpsc::Sender<LiveItem>,
    attached: HashMap<String, Attached>,
    /// Live login flows issued by this connection, by flow id.
    logins: HashMap<String, LoginEntry>,
    next_generation: u64,
    /// Whether this connection registered callback tools, and so must be
    /// marked gone when it closes.
    registered_tools: bool,
}

/// One live login flow: the operator-input feed, the cancellation the
/// flow reacts to, and the driver task streaming its events.
struct LoginEntry {
    input: mpsc::Sender<String>,
    cancel: CancellationToken,
    driver: JoinHandle<()>,
}

/// One attached session: its forwarder and the generation whose funnel
/// items are current at the write site.
struct Attached {
    forwarder: JoinHandle<()>,
    generation: u64,
}

/// One item in a connection's live funnel, tagged with the generation of
/// the forwarder that queued it.
enum LiveItem {
    /// A live frame to write to the caller.
    Event(u64, EventFrame),
    /// A login flow's event frame, bound to this connection rather than
    /// an attach generation.
    Login(EventFrame),
    /// A login flow ended; its registry entry can go.
    LoginEnded { login_id: String },
    /// The forwarder's hub subscription ended without a detach: the hub
    /// dropped it for lag.
    Lagged { generation: u64, session: String },
}

/// Forwards live frames from a hub subscription into a connection,
/// discarding everything the backfill already delivered. When the hub
/// drops the subscription for lag, a sentinel tells the write site; an
/// aborted forwarder (detach, re-attach) never reaches that point, and if
/// it somehow queued one its stale generation is dropped there anyway.
async fn forward(
    mut sub: Subscription,
    session: String,
    generation: u64,
    threshold: u64,
    broken_delivered: bool,
    tx: mpsc::Sender<LiveItem>,
) {
    while let Some(frame) = sub.recv().await {
        // seq 0 is the reserved, never-persisted `session.broken` frame; it
        // is dropped only when the attach handshake already delivered it
        // directly, otherwise it bypasses the backfill-dedupe threshold that
        // discards already-delivered persisted frames.
        if (frame.seq == 0 && broken_delivered) || (frame.seq != 0 && frame.seq <= threshold) {
            continue;
        }
        if tx.send(LiveItem::Event(generation, frame)).await.is_err() {
            return;
        }
    }
    let _ = tx
        .send(LiveItem::Lagged {
            generation,
            session,
        })
        .await;
}

fn hello_res(id: &str, hello: &Hello) -> ResFrame {
    if hello.proto.contains(&PROTO_VERSION) {
        ok_res(
            id,
            &HelloOk {
                proto: PROTO_VERSION,
                build: env!("CARGO_PKG_VERSION").to_owned(),
            },
        )
    } else {
        ResFrame::error(id, ErrorCode::Unsupported, "no common protocol version")
    }
}

fn ok_res<T: Serialize>(id: &str, payload: &T) -> ResFrame {
    match serde_json::to_value(payload) {
        Ok(data) => ResFrame::ok(id, data),
        Err(e) => ResFrame::error(id, ErrorCode::Internal, e.to_string()),
    }
}

/// A store operation that did not produce a value: the store failed, or
/// its blocking task did.
#[derive(Debug, thiserror::Error)]
enum StoreFailure {
    #[error(transparent)]
    Store(StoreError),
    #[error("store task failed")]
    Task,
}

impl StoreFailure {
    fn into_res(self, id: &str) -> ResFrame {
        match self {
            Self::Store(StoreError::NotFound { .. }) => {
                ResFrame::error(id, ErrorCode::NotFound, "no such session")
            }
            Self::Store(StoreError::InvalidName { name }) => {
                ResFrame::error(id, ErrorCode::Invalid, format!("invalid name {name:?}"))
            }
            Self::Store(e) => ResFrame::error(id, ErrorCode::Internal, e.to_string()),
            Self::Task => ResFrame::error(id, ErrorCode::Internal, "store task failed"),
        }
    }
}

/// Runs a store operation off the runtime.
async fn run_store<T, F>(op: F) -> Result<T, StoreFailure>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, StoreError> + Send + 'static,
{
    match tokio::task::spawn_blocking(op).await {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(e)) => Err(StoreFailure::Store(e)),
        Err(_) => Err(StoreFailure::Task),
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]
mod tests {
    use std::collections::BTreeMap;

    use tokio_util::codec::Framed;

    use super::*;
    use crate::config::Config;
    use crate::engine::ExecSpec;
    use crate::sandbox::{
        ExecHandle, SandboxDriver, SandboxError, SandboxId, SandboxInfo, SandboxSpec,
    };
    use crate::store::{FsStore, SessionMeta};
    use crate::wire::{Event, Log, SessionCreate, SessionState};

    /// A driver for tests that never touch a sandbox.
    struct NullDriver;

    #[async_trait::async_trait]
    impl SandboxDriver for NullDriver {
        async fn create(&self, _: &SandboxSpec) -> Result<SandboxId, SandboxError> {
            Err(SandboxError::Provision {
                detail: "no sandboxes in this test".to_owned(),
            })
        }

        async fn exec(
            &self,
            _: &SandboxId,
            _: &ExecSpec,
        ) -> Result<Box<dyn ExecHandle>, SandboxError> {
            Err(SandboxError::NoProcess)
        }

        async fn destroy(&self, _: &SandboxId) -> Result<(), SandboxError> {
            Ok(())
        }

        async fn list(&self, _: &[String]) -> Result<Vec<SandboxInfo>, SandboxError> {
            Ok(Vec::new())
        }
    }

    #[test]
    fn unknown_hello_caps_are_ignored() {
        let advertised = ["bridge", "carrier-pigeon", "bridge"].map(str::to_owned);
        assert_eq!(known_caps(&advertised), vec!["bridge".to_owned()]);
        assert!(known_caps(&["carrier-pigeon".to_owned()]).is_empty());
        assert!(known_caps(&[]).is_empty());
    }

    #[test]
    fn bridge_capability_requires_the_sessions_grant() {
        let caps = vec!["bridge".to_owned()];
        let key = |scopes: &[Scope]| Authority::Key {
            id: "k1".to_owned(),
            scopes: scopes.to_vec(),
            profile: None,
        };
        assert!(bridge_capable(&caps, &Authority::Host));
        assert!(bridge_capable(&caps, &key(&[Scope::Sessions])));
        assert!(bridge_capable(&caps, &key(&[Scope::Admin])));
        assert!(!bridge_capable(&caps, &key(&[Scope::Read])));
        assert!(!bridge_capable(&[], &Authority::Host));
    }

    fn running_meta() -> SessionMeta {
        SessionMeta {
            config: SessionCreate {
                engine: "claude".into(),
                model: None,
                effort: None,
                prompt: "p".into(),
                profiles: BTreeMap::from([("claude".into(), "default".into())]),
                env: BTreeMap::new(),
                kit: None,
                workspace: None,
                caps: None,
                policies: None,
                agents: None,
                deltas: None,
                result_schema: None,
                egress_extra: None,
                egress: None,
                system_prompt_extra: None,
                context: None,
            },
            state: SessionState::Running,
            agents: BTreeMap::new(),
            pins: BTreeMap::new(),
            kit: None,
            owner: None,
            lineage: None,
        }
    }

    async fn assert_res_ok(client: &mut Framed<tokio::io::DuplexStream, FrameCodec>) {
        match client.next().await {
            Some(Ok(Ok(Frame::Res(res)))) => assert!(res.ok, "request failed: {res:?}"),
            other => panic!("unexpected item {other:?}"),
        }
    }

    /// A revoke that lands after the hello's key check but before the
    /// connection registers finds no token to fire; the re-check at
    /// registration must still drop the connection. Registering a key
    /// already revoked stands in for that ordering.
    #[tokio::test]
    async fn a_key_revoked_before_registration_drops_at_registration() {
        let dir = tempfile::tempdir().unwrap();
        let config = Config {
            state_dir: dir.path().join("state"),
            ..Config::default()
        };
        let ctx = Ctx::builder()
            .config(config)
            .driver(Arc::new(NullDriver) as Arc<dyn SandboxDriver>)
            .build()
            .await
            .unwrap();
        let minted = ctx
            .key_registry()
            .create(None, &["read".to_owned()], None)
            .unwrap();
        ctx.key_registry().revoke(&minted.key.id).unwrap();
        let server = Server::with_core(&ctx);

        let identity = ConnIdentity {
            authority: Authority::Key {
                id: minted.key.id.clone(),
                scopes: minted.key.scopes.clone(),
                profile: None,
            },
            caps: Vec::new(),
        };
        // The frame stream never yields, so only the revocation check can
        // end the connection.
        let mut frames = futures_util::stream::pending::<FrameItem>();
        let mut sink = FrameWriter::new(tokio::io::sink(), FrameCodec);
        let outcome = tokio::time::timeout(
            Duration::from_secs(5),
            server.serve_frames(&mut frames, &mut sink, identity),
        )
        .await;
        assert!(
            matches!(outcome, Ok(Ok(()))),
            "the revoked key's connection did not drop: {outcome:?}"
        );
    }

    /// A subscription the hub drops for lag must close the attached
    /// connection, so the caller notices and reconnects with a backfill
    /// instead of trusting a silently gapped stream.
    #[tokio::test]
    async fn lag_drop_closes_the_attached_connection() {
        let dir = tempfile::tempdir().unwrap();
        let store = Arc::new(FsStore::open(dir.path()).unwrap());
        store
            .create_session("s1", &running_meta(), &BTreeMap::new())
            .unwrap();
        let server = Server::new(Arc::clone(&store) as Arc<dyn Store>);

        let (client_io, server_io) = tokio::io::duplex(1 << 20);
        let (reader, writer) = tokio::io::split(server_io);
        let task = {
            let server = server.clone();
            tokio::spawn(async move { server.serve_connection(reader, writer).await })
        };

        let mut client = Framed::new(client_io, FrameCodec);
        let hello = Request::Hello(Hello {
            proto: vec![3],
            ..Hello::default()
        });
        client
            .send(&Frame::Req(ReqFrame::new("h", &hello).unwrap()))
            .await
            .unwrap();
        assert_res_ok(&mut client).await;
        let attach = Request::SessionAttach(SessionAttach {
            session: "s1".into(),
            after_seq: 0,
        });
        client
            .send(&Frame::Req(ReqFrame::new("a", &attach).unwrap()))
            .await
            .unwrap();
        assert_res_ok(&mut client).await;

        // On this single-threaded test runtime the forwarder cannot drain
        // between publishes, so the subscription overflows and the hub
        // drops it.
        let hub = server.hub();
        let event = Event::Log(Log {
            level: "info".into(),
            message: "m".into(),
        });
        for seq in 1..=(ctx_core::hub::HUB_QUEUE as u64 + 1) {
            hub.publish(&EventFrame::new("s1", seq, &event).unwrap());
        }

        // The frames queued before the drop arrive, then the lag sentinel
        // closes the connection.
        let mut last = 0;
        loop {
            match client.next().await {
                Some(Ok(Ok(Frame::Event(frame)))) => {
                    assert_eq!(frame.seq, last + 1);
                    last = frame.seq;
                }
                None => break,
                other => panic!("unexpected item {other:?}"),
            }
        }
        assert_eq!(last, ctx_core::hub::HUB_QUEUE as u64);
        task.await.unwrap().unwrap();
    }
}
