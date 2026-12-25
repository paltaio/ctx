//! The harness server: the host end of the in-sandbox helper CLI.
//!
//! Every helper invocation connects to its session's `harness.sock`,
//! authenticates with the agent token from its exec env, sends one JSONL
//! request, reads the response, and closes. All policy lives here on the
//! host: the sandbox side only relays lines.
//!
//! Request line: `{"op": "...", "token": "...", "args": {...}}`.
//! Response line, exactly one of:
//!
//! - `{"ok": true, "data": {...}}` (data may be absent)
//! - `{"ok": true, "detached": "<id>"}` - a blocking window lapsed; the
//!   answer will arrive later and can be polled with the `wait` op. The
//!   `wait` op's own detach is always an array of the still-pending ids.
//! - `{"ok": false, "error": {"code": "...", "message": "..."}}`
//!
//! The shapes are internal to ctx and versionless; unknown fields are
//! ignored on both sides.

mod bridge;

pub use bridge::BridgeRefusal;

use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::io;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::{oneshot, watch};
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;

use ctx_core::history::{self, HistoryScope, PageQuery};
use ctx_core::session::{
    AgentJoin, AskSpec, PendingResolution, SessionError, SessionManager, SpawnSpec,
};
use ctx_core::store::{Store, StoreError};
use ctx_wire::waits::{Approval, Question, QuestionOutcome, Verdict, Waits};
use ctx_wire::wire::{
    ApprovalMode, ApprovalTimeout, ErrorCode, Policies, QuestionOption, QuestionSpec,
    RESERVED_TOOL_NAMES, ToolSpec, WireError,
};

/// The socket file name inside a session's run directory.
const SOCKET_NAME: &str = "harness.sock";

/// The most response-body bytes a `fetch` returns; longer bodies are
/// truncated at this boundary and flagged.
pub const FETCH_BODY_CAP: usize = 2 * 1024 * 1024;

/// The most response-body bytes a detached fetch injects into its
/// owner's next turn; the rest is dropped behind a truncation note.
pub const FETCH_INJECT_CAP: usize = 64 * 1024;

/// A fetch's end-to-end deadline.
pub const FETCH_TIMEOUT: Duration = Duration::from_mins(2);

pub use ctx_sandbox::proxy::FETCH_CONNECT_TIMEOUT;

/// Harness tuning.
#[derive(Debug, Clone)]
pub struct HarnessConfig {
    /// The real duration of one policy second in blocking windows. Tests
    /// shrink it so windows lapse without real waits.
    pub block_unit: Duration,
    /// A fetch's end-to-end deadline; tests shrink it.
    pub fetch_timeout: Duration,
    /// A fetch's connect deadline; tests shrink it.
    pub fetch_connect_timeout: Duration,
}

impl Default for HarnessConfig {
    fn default() -> Self {
        Self {
            block_unit: Duration::from_secs(1),
            fetch_timeout: FETCH_TIMEOUT,
            fetch_connect_timeout: FETCH_CONNECT_TIMEOUT,
        }
    }
}

/// A failure to stand up a session's harness listener.
#[derive(Debug, thiserror::Error)]
pub enum HarnessError {
    #[error("a harness is already listening at {}", path.display())]
    AlreadyRunning { path: PathBuf },
    #[error("cannot bind harness socket at {}", path.display())]
    Bind {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("store failed")]
    Store(#[from] StoreError),
    #[error("harness task failed: {detail}")]
    Internal { detail: String },
}

/// Why an answer could not be applied to a question, approval, or
/// callback.
#[derive(Debug, thiserror::Error)]
pub enum AnswerError {
    /// The wait was already resolved; nothing was mutated.
    #[error("{id} already resolved")]
    Stale { id: String },
    #[error("no pending wait {id}")]
    NotFound { id: String },
    /// The answers value failed validation against the form; nothing was
    /// mutated.
    #[error("{message}")]
    Invalid { message: String },
    #[error("session failed the answer")]
    Session(#[source] SessionError),
}

/// What the gated operation does once a detached approval is allowed;
/// returns the outcome text injected for the agent.
type ApprovalAction = Box<dyn FnOnce() -> Pin<Box<dyn Future<Output = String> + Send>> + Send>;

/// How the approval gate disposed of an operation.
enum Gate {
    Allowed,
    Denied {
        message: String,
    },
    /// The window lapsed under `on_timeout: wait`; the operation runs (or
    /// is denied) later, when the answer arrives.
    Detached {
        id: String,
    },
    Failed(Response),
}

/// One registered callback tool: its registration and the connection that
/// currently serves it.
#[derive(Debug, Clone)]
struct ToolEntry {
    spec: ToolSpec,
    owner: String,
}

/// A callback's answer: the tool's result value or its failure text.
type CallbackOutcome = Result<Value, String>;

/// One outstanding callback invocation.
#[derive(Debug)]
struct Callback {
    sid: String,
    agent: String,
    tool: String,
    args: Value,
    /// The result watch; blocking helpers subscribe to it.
    result: watch::Sender<Option<CallbackOutcome>>,
    /// The grace deadline, armed while the owning connection is gone.
    grace: watch::Sender<Option<Instant>>,
    /// The real grace window, captured at invocation.
    grace_window: Duration,
}

/// Serves helper operations for every session, one unix listener per
/// session socket over one shared question registry and answer path.
pub struct HarnessServer {
    manager: Arc<SessionManager>,
    store: Arc<dyn Store>,
    config: HarnessConfig,
    /// The question and approval watches, shared with the manager's
    /// session tasks so an engine switch claims them under the same
    /// locks the harness clocks use.
    waits: Arc<Waits>,
    /// Registered callback tools, keyed by session and tool name.
    tools: Mutex<HashMap<(String, String), ToolEntry>>,
    /// Outstanding callback invocations, keyed by call id.
    callbacks: Mutex<HashMap<String, Callback>>,
    /// Owning connections currently gone; their tools' callbacks run on
    /// the grace clock.
    gone_owners: Mutex<HashSet<String>>,
    /// One live listener per session: its cancel handle and socket path.
    listeners: Mutex<HashMap<String, Listener>>,
    /// Per-connection bridge outboxes, keyed by connection owner id.
    bridge_outboxes: Mutex<HashMap<String, tokio::sync::mpsc::Sender<ctx_wire::wire::EventFrame>>>,
    /// Live bridge calls, keyed by bridge call id.
    bridge_calls: Mutex<HashMap<String, bridge::BridgeCall>>,
    /// Settled bridge call ids, each keyed to its session; later frames
    /// naming them read `stale` until the session is purged.
    bridge_settled: Mutex<HashMap<String, String>>,
    /// One queue per session for `history` reads, so a session runs at
    /// most one host-side log scan at a time.
    history_reads: Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>,
    next_question: AtomicU64,
    next_approval: AtomicU64,
    next_call: AtomicU64,
    next_bridge: AtomicU64,
    cancel: CancellationToken,
    tasks: TaskTracker,
}

/// One session's accept loop, as seen from teardown.
struct Listener {
    cancel: CancellationToken,
    socket: PathBuf,
}

impl HarnessServer {
    /// Builds a harness over a session manager and its store.
    pub fn new(manager: Arc<SessionManager>, store: Arc<dyn Store>, config: HarnessConfig) -> Self {
        Self {
            waits: manager.waits(),
            manager,
            store,
            config,
            tools: Mutex::new(HashMap::new()),
            callbacks: Mutex::new(HashMap::new()),
            gone_owners: Mutex::new(HashSet::new()),
            listeners: Mutex::new(HashMap::new()),
            bridge_outboxes: Mutex::new(HashMap::new()),
            bridge_calls: Mutex::new(HashMap::new()),
            bridge_settled: Mutex::new(HashMap::new()),
            history_reads: Mutex::new(HashMap::new()),
            next_question: AtomicU64::new(1),
            next_approval: AtomicU64::new(1),
            next_call: AtomicU64::new(1),
            next_bridge: AtomicU64::new(1),
            cancel: CancellationToken::new(),
            tasks: TaskTracker::new(),
        }
    }

    /// Binds `harness.sock` in the session's run directory and accepts
    /// helper connections until [`HarnessServer::shutdown`]. A dead socket
    /// file at the path is replaced; a live one is refused. Returns the
    /// socket path.
    ///
    /// # Errors
    ///
    /// Returns an error when the session does not exist, another listener
    /// holds the socket, or the bind fails.
    pub async fn serve_session(self: &Arc<Self>, sid: &str) -> Result<PathBuf, HarnessError> {
        let store = Arc::clone(&self.store);
        let owned = sid.to_owned();
        let run_dir = tokio::task::spawn_blocking(move || store.run_dir(&owned))
            .await
            .map_err(|_| HarnessError::Internal {
                detail: "store task failed".to_owned(),
            })??;
        let socket = run_dir.join(SOCKET_NAME);
        let bind = |source| HarnessError::Bind {
            path: socket.clone(),
            source,
        };
        if UnixStream::connect(&socket).await.is_ok() {
            return Err(HarnessError::AlreadyRunning { path: socket });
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
        self.listeners().insert(
            sid.to_owned(),
            Listener {
                cancel: cancel.clone(),
                socket: socket.clone(),
            },
        );
        let server = Arc::clone(self);
        let sid = sid.to_owned();
        let path = socket.clone();
        self.tasks
            .spawn(async move { server.accept_loop(listener, sid, path, cancel).await });
        Ok(socket)
    }

    /// Stops all listeners; open connections finish their one request.
    pub fn shutdown(&self) {
        self.cancel.cancel();
    }

    /// Tears one session down: stops its accept loop, unlinks its socket,
    /// and purges its questions, approvals, tools, and pending callbacks.
    /// Idempotent; a session with no listener still has its registries
    /// purged.
    pub async fn stop_session(&self, sid: &str) {
        let listener = self.listeners().remove(sid);
        if let Some(listener) = listener {
            listener.cancel.cancel();
            let _ = tokio::fs::remove_file(&listener.socket).await;
        }
        self.questions().retain(|_, q| q.sid != sid);
        self.approvals().retain(|_, a| a.sid != sid);
        self.tools().retain(|(tool_sid, _), _| tool_sid != sid);
        self.callbacks().retain(|_, c| c.sid != sid);
        self.history_reads().remove(sid);
        self.purge_session_bridge(sid);
        self.prune_gone_owners();
    }

    /// Routes an answer into a question form's pending state. `answers`
    /// is an object keyed by question id, or a bare string when the form
    /// is a single freeform question; it is validated against the stored
    /// form spec and every delivered answer object is stamped with
    /// `"source": "operator"`. Inside the blocking window the waiting
    /// helper connection is unblocked with the stamped object; after a
    /// detach its rendered text is injected as a message for the asking
    /// agent's next turn.
    ///
    /// # Errors
    ///
    /// Returns [`AnswerError::Stale`] for an already answered question,
    /// [`AnswerError::NotFound`] for an unknown one,
    /// [`AnswerError::Invalid`] for answers the form refuses, and the
    /// session error when the session refuses the resolution.
    pub async fn answer_question(
        &self,
        id: &str,
        answers: Value,
    ) -> Result<PendingResolution, AnswerError> {
        // Claim first, resolve second: setting the watch under the lock
        // makes exactly one answer win, and it makes the claim visible
        // before the manager consumes the pending - so a helper whose
        // window lapses concurrently always finds the answer on its
        // post-detach recheck instead of losing it.
        let (sid, rendered) = {
            let questions = self.questions();
            let Some(question) = questions.get(id) else {
                return Err(AnswerError::NotFound { id: id.to_owned() });
            };
            if question.tx.borrow().is_some() {
                return Err(AnswerError::Stale { id: id.to_owned() });
            }
            let delivered = validate_answers(&question.questions, &answers)
                .map_err(|message| AnswerError::Invalid { message })?;
            let rendered = render_answers(&question.questions, &delivered);
            question
                .tx
                .send_replace(Some(QuestionOutcome::Answer(delivered)));
            (question.sid.clone(), rendered)
        };
        // The manager's pending state decides blocking vs injected and
        // performs the injection itself; the watch only delivers the
        // answers object to whoever is blocked on this connection or
        // polling.
        self.manager
            .resolve_pending(&sid, id, &rendered)
            .await
            .map_err(AnswerError::Session)
    }

    /// Routes an answer into an approval's pending state. The waiting side
    /// (a blocked helper connection, or the waiter of a detached approval)
    /// consumes the verdict, runs or denies the gated operation, and
    /// settles the pending wait.
    ///
    /// # Errors
    ///
    /// Returns [`AnswerError::Stale`] for an already answered approval and
    /// [`AnswerError::NotFound`] for an unknown one.
    pub fn answer_approval(
        &self,
        id: &str,
        allow: bool,
        reason: Option<&str>,
    ) -> Result<(), AnswerError> {
        let approvals = self.approvals();
        let Some(approval) = approvals.get(id) else {
            return Err(AnswerError::NotFound { id: id.to_owned() });
        };
        if approval.tx.borrow().is_some() {
            return Err(AnswerError::Stale { id: id.to_owned() });
        }
        approval.tx.send_replace(Some(Verdict {
            allow,
            reason: reason.map(str::to_owned),
        }));
        Ok(())
    }

    /// Gates one operation on an approval: emits `approval.requested`,
    /// blocks up to the approval window, and disposes per the answer or
    /// the `on_timeout` policy. Under `wait`, a lapsed window detaches and
    /// `action` runs later if the answer allows; its outcome is injected
    /// as a message.
    async fn request_approval(
        self: &Arc<Self>,
        sid: &str,
        agent: &str,
        op: &str,
        args: Value,
        policies: &Policies,
        action: ApprovalAction,
    ) -> Gate {
        let policy = policies.approval.clone().unwrap_or_default();
        let id = format!("ap{}", self.next_approval.fetch_add(1, Ordering::Relaxed));
        let (tx, mut rx) = watch::channel(None);
        self.approvals().insert(
            id.clone(),
            Approval {
                sid: sid.to_owned(),
                tx,
            },
        );
        if let Err(e) = self
            .manager
            .request_approval(sid, agent, &id, op, args)
            .await
        {
            self.approvals().remove(&id);
            return Gate::Failed(session_err(&e));
        }
        // The deny_after clock is anchored at the request and spans the
        // blocking window and the detached wait alike.
        let requested = Instant::now();
        let deny_after_deadline = policy.deny_after_s.map(|s| requested + self.window(s));
        let block_deadline = requested + self.window(policy.block_s);
        // Block until the earlier of the block window and the deny_after
        // ceiling.
        let wait_deadline = deny_after_deadline.map_or(block_deadline, |d| d.min(block_deadline));
        let answered = match tokio::time::timeout_at(wait_deadline, rx.wait_for(Option::is_some))
            .await
        {
            Ok(Ok(verdict)) => Some(verdict.clone().expect("waited for an answer")),
            Ok(Err(_)) => {
                return Gate::Failed(Response::err(ErrorCode::Internal, "approval state dropped"));
            }
            Err(_elapsed) => None,
        };
        if let Some(verdict) = answered {
            return self.settle_approval(sid, &id, &verdict).await;
        }
        // The deny_after ceiling lapsed inside (or at the end of) the
        // blocking window: resolve as the standard timeout deny here, even
        // under `wait`.
        if deny_after_deadline.is_some_and(|d| d <= block_deadline) {
            let verdict = self.waits.claim_timeout_deny(&id);
            return self.settle_approval(sid, &id, &verdict).await;
        }
        match policy.on_timeout {
            ApprovalTimeout::Deny => {
                let verdict = self.waits.claim_timeout_deny(&id);
                self.settle_approval(sid, &id, &verdict).await
            }
            ApprovalTimeout::Wait => {
                if self.manager.detach_pending(sid, &id).await.is_ok() {
                    self.spawn_approval_waiter(sid, &id, rx, action, deny_after_deadline);
                    Gate::Detached { id }
                } else {
                    // The pending is already gone: an answer raced the
                    // window's end (settle on it), or the agent was
                    // finished (detach notice; nothing will run).
                    let verdict = rx.borrow().clone();
                    match verdict {
                        Some(verdict) => self.settle_approval(sid, &id, &verdict).await,
                        None => Gate::Detached { id },
                    }
                }
            }
        }
    }

    /// Consumes an approval verdict on behalf of the blocked helper:
    /// removes the pending wait and maps the verdict onto the gate.
    async fn settle_approval(&self, sid: &str, id: &str, verdict: &Verdict) -> Gate {
        let text = verdict.text();
        // Inside the blocking window this resolves as blocking and injects
        // nothing; the gated operation's own response reaches the helper.
        let _ = self.manager.resolve_pending(sid, id, &text).await;
        if verdict.allow {
            Gate::Allowed
        } else {
            Gate::Denied { message: text }
        }
    }

    /// Awaits a detached approval's answer, runs or denies the operation,
    /// and resolves the pending wait so the outcome is injected. A
    /// `deadline` is the `deny_after_s` ceiling: when it passes with no
    /// answer the waiter claims the standard timeout deny and injects it;
    /// absent, the waiter holds open indefinitely.
    fn spawn_approval_waiter(
        self: &Arc<Self>,
        sid: &str,
        id: &str,
        mut rx: watch::Receiver<Option<Verdict>>,
        action: ApprovalAction,
        deadline: Option<Instant>,
    ) {
        let server = Arc::clone(self);
        let sid = sid.to_owned();
        let id = id.to_owned();
        self.tasks.spawn(async move {
            // With no deadline this yields `Ready(None)`, which the `Some(())`
            // arm pattern rejects, so the ceiling arm stays disabled and the
            // waiter holds open until an answer or cancellation.
            let deny_after =
                futures_util::future::OptionFuture::from(deadline.map(tokio::time::sleep_until));
            let verdict = tokio::select! {
                biased;
                () = server.cancel.cancelled() => return,
                verdict = rx.wait_for(Option::is_some) => match verdict {
                    Ok(verdict) => verdict.clone().expect("waited for an answer"),
                    Err(_) => return,
                },
                Some(()) = deny_after => server.waits.claim_timeout_deny(&id),
            };
            let outcome = if verdict.allow {
                action().await
            } else {
                verdict.text()
            };
            let _ = server.manager.resolve_pending(&sid, &id, &outcome).await;
        });
    }

    /// Registers callback tools for a session, owned by one connection.
    /// Names are unique per session: re-registering replaces the spec and
    /// transfers ownership, and pending calls for that tool are
    /// re-announced to the new owner with their grace clocks cancelled.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing session or a reserved tool name.
    pub async fn register_tools(
        &self,
        sid: &str,
        owner: &str,
        specs: Vec<ToolSpec>,
    ) -> Result<(), SessionError> {
        // Session existence is checked first so an unknown session reads
        // as not_found, letting the wire path adopt a stored session and
        // retry before names are validated.
        if !self.manager.has_session(sid) {
            return Err(SessionError::NotFound {
                sid: sid.to_owned(),
            });
        }
        // Reserved names fail the whole batch before anything registers.
        for (index, spec) in specs.iter().enumerate() {
            if RESERVED_TOOL_NAMES.contains(&spec.name.as_str()) {
                return Err(SessionError::ReservedToolName {
                    index,
                    name: spec.name.clone(),
                });
            }
        }
        // The session task's copy feeds turn prologues.
        self.manager
            .register_session_tools(sid, specs.clone())
            .await?;
        let reemits: Vec<(String, String, String, Value)> = {
            let mut tools = self.tools();
            let callbacks = self.callbacks();
            let mut names = HashSet::new();
            for spec in specs {
                names.insert(spec.name.clone());
                tools.insert(
                    (sid.to_owned(), spec.name.clone()),
                    ToolEntry {
                        spec,
                        owner: owner.to_owned(),
                    },
                );
            }
            callbacks
                .iter()
                .filter(|(_, callback)| {
                    callback.sid == sid
                        && names.contains(&callback.tool)
                        && callback.result.borrow().is_none()
                })
                .map(|(call_id, callback)| {
                    callback.grace.send_replace(None);
                    (
                        call_id.clone(),
                        callback.agent.clone(),
                        callback.tool.clone(),
                        callback.args.clone(),
                    )
                })
                .collect()
        };
        // Ownership may have moved off a gone connection; owners no tool
        // names anymore are forgotten.
        self.prune_gone_owners();
        for (call_id, agent, name, args) in reemits {
            let _ = self
                .manager
                .emit_tool_callback(sid, &agent, &call_id, &name, args, false)
                .await;
        }
        Ok(())
    }

    /// The owner currently serving a session's callback tool.
    pub fn tool_owner(&self, sid: &str, tool: &str) -> Option<String> {
        self.tools()
            .get(&(sid.to_owned(), tool.to_owned()))
            .map(|entry| entry.owner.clone())
    }

    /// The session a callback invocation belongs to, resolved or not.
    pub fn callback_session(&self, call_id: &str) -> Option<String> {
        self.callbacks()
            .get(call_id)
            .map(|callback| callback.sid.clone())
    }

    /// The session a pending question belongs to.
    pub fn question_session(&self, id: &str) -> Option<String> {
        self.questions().get(id).map(|q| q.sid.clone())
    }

    /// The session a pending approval belongs to.
    pub fn approval_session(&self, id: &str) -> Option<String> {
        self.approvals().get(id).map(|a| a.sid.clone())
    }

    /// Drops gone-owner entries no registered tool names anymore.
    fn prune_gone_owners(&self) {
        let tools = self.tools();
        let mut gone = self.gone_owners();
        gone.retain(|owner| tools.values().any(|entry| entry.owner == *owner));
    }

    /// Marks a tool-owning connection gone: every pending callback served
    /// by it gets a grace deadline capping its remaining wait.
    pub fn mark_owner_gone(&self, owner: &str) {
        self.gone_owners().insert(owner.to_owned());
        self.set_grace(owner, |callback| {
            Some(Instant::now() + callback.grace_window)
        });
    }

    /// Marks a tool-owning connection back: grace clocks on its pending
    /// callbacks are cancelled.
    pub fn owner_returned(&self, owner: &str) {
        self.gone_owners().remove(owner);
        self.set_grace(owner, |_| None);
    }

    fn set_grace(&self, owner: &str, deadline: impl Fn(&Callback) -> Option<Instant>) {
        let tools = self.tools();
        let callbacks = self.callbacks();
        for ((sid, name), entry) in tools.iter() {
            if entry.owner != owner {
                continue;
            }
            for callback in callbacks.values() {
                if callback.sid == *sid
                    && callback.tool == *name
                    && callback.result.borrow().is_none()
                {
                    callback.grace.send_replace(deadline(callback));
                }
            }
        }
    }

    /// Routes a tool's result or error into its callback's pending state.
    /// Inside the blocking window the waiting helper connection delivers
    /// it; after a detach it is injected as a message.
    ///
    /// # Errors
    ///
    /// Returns [`AnswerError::Stale`] for an already resolved call,
    /// [`AnswerError::NotFound`] for an unknown one, and the session error
    /// when the session refuses the resolution.
    pub async fn tool_result(
        &self,
        call_id: &str,
        outcome: CallbackOutcome,
    ) -> Result<PendingResolution, AnswerError> {
        let (sid, text) = {
            let callbacks = self.callbacks();
            let Some(callback) = callbacks.get(call_id) else {
                return Err(AnswerError::NotFound {
                    id: call_id.to_owned(),
                });
            };
            if callback.result.borrow().is_some() {
                return Err(AnswerError::Stale {
                    id: call_id.to_owned(),
                });
            }
            let text = match &outcome {
                Ok(value) => value.to_string(),
                Err(error) => format!("failed: {error}"),
            };
            callback.result.send_replace(Some(outcome));
            (callback.sid.clone(), text)
        };
        self.manager
            .resolve_pending(&sid, call_id, &text)
            .await
            .map_err(AnswerError::Session)
    }

    /// Fails a still-unresolved callback: a blocked helper gets the error
    /// line, a detached one gets the failure injected as a message.
    async fn fail_callback(&self, call_id: &str, reason: &str) {
        let sid = {
            let callbacks = self.callbacks();
            let Some(callback) = callbacks.get(call_id) else {
                return;
            };
            if callback.result.borrow().is_some() {
                return;
            }
            callback.result.send_replace(Some(Err(reason.to_owned())));
            callback.sid.clone()
        };
        let _ = self.manager.resolve_pending(&sid, call_id, reason).await;
    }

    async fn accept_loop(
        self: Arc<Self>,
        listener: UnixListener,
        sid: String,
        socket: PathBuf,
        cancel: CancellationToken,
    ) {
        loop {
            tokio::select! {
                biased;
                () = cancel.cancelled() => break,
                accepted = listener.accept() => {
                    let Ok((stream, _)) = accepted else { break };
                    let server = Arc::clone(&self);
                    let sid = sid.clone();
                    self.tasks
                        .spawn(async move { server.handle_connection(stream, &sid).await });
                }
            }
        }
        drop(listener);
        let _ = tokio::fs::remove_file(&socket).await;
    }

    /// Serves one helper invocation: exactly one request line is read and
    /// answered, then the connection closes. The `client` op instead
    /// takes over the connection for its streaming relay, and the
    /// `native_tool` op watches it for the hook going away. Anything sent
    /// after a one-line op's request is ignored.
    async fn handle_connection(self: &Arc<Self>, stream: UnixStream, sid: &str) {
        let (reader, mut writer) = stream.into_split();
        let mut lines = BufReader::new(reader).lines();
        let line = tokio::select! {
            biased;
            () = self.cancel.cancelled() => return,
            line = lines.next_line() => match line {
                Ok(Some(line)) => line,
                Ok(None) | Err(_) => return,
            },
        };
        let response = match serde_json::from_str::<HelperRequest>(&line) {
            Err(_) => Some(Response::err(ErrorCode::Invalid, "unparseable request")),
            // Attribution: the token names the agent, and it must belong
            // to the session whose socket the call arrived on.
            Ok(request) => match self.manager.resolve_agent_token(&request.token) {
                Some((token_sid, agent)) if token_sid == sid => match request.op.as_str() {
                    "client" => {
                        self.client_op(sid, &agent, request.args, &mut lines, &mut writer)
                            .await;
                        None
                    }
                    "native_tool" => {
                        // The hook sends nothing after its request, so the
                        // read side ends only when the hook process is gone.
                        let closed =
                            async move { while let Ok(Some(_)) = lines.next_line().await {} };
                        self.op_native_tool(sid, &agent, request.args, closed).await
                    }
                    _ => Some(self.dispatch(sid, &agent, request).await),
                },
                _ => Some(Response::err(ErrorCode::Denied, "unknown agent token")),
            },
        };
        if let Some(response) = response
            && let Ok(mut out) = serde_json::to_vec(&response)
        {
            out.push(b'\n');
            let _ = writer.write_all(&out).await;
        }
        let _ = writer.shutdown().await;
    }

    async fn dispatch(
        self: &Arc<Self>,
        sid: &str,
        agent: &str,
        request: HelperRequest,
    ) -> Response {
        match request.op.as_str() {
            "ask" => self.op_ask(sid, agent, request.args).await,
            "notify" => self.op_notify(sid, agent, request.args).await,
            "send" => self.op_send(sid, agent, request.args).await,
            "agents" => self.op_agents(sid).await,
            "history" => self.op_history(sid, agent, request.args).await,
            "stop" => self.op_stop(sid, agent, request.args).await,
            "spawn" => self.op_spawn(sid, agent, request.args).await,
            "wait" => self.op_wait(sid, agent, request.args).await,
            "tool" => self.op_tool(sid, agent, request.args).await,
            "result" => self.op_result(sid, agent, request.args).await,
            "fetch" => self.op_fetch(sid, agent, request.args).await,
            "guard" => self.op_guard(sid, agent, request.args).await,
            other => Response::err(ErrorCode::Unsupported, format!("unknown op {other}")),
        }
    }

    /// Asks the caller's question form and blocks the connection for the
    /// outcome, up to the question blocking window; a lapsed window detaches
    /// the wait and reports the question id instead. A ttl caps the whole
    /// wait from the ask - the smaller of the `ttl_s` arg and the session
    /// policy: a ttl that lapses inside the blocking window expires the
    /// question here (nonzero), and a ttl outliving the window is armed to
    /// expire the detached wait.
    async fn op_ask(self: &Arc<Self>, sid: &str, agent: &str, args: Value) -> Response {
        let args: AskArgs = match parse(args) {
            Ok(args) => args,
            Err(response) => return response,
        };
        let questions = match validate_questions(args.questions.as_ref(), args.ttl_s) {
            Ok(questions) => questions,
            Err(message) => return Response::err(ErrorCode::Invalid, message),
        };
        let id = format!("q{}", self.next_question.fetch_add(1, Ordering::Relaxed));
        let (tx, mut rx) = watch::channel(None);
        self.questions().insert(
            id.clone(),
            Question {
                sid: sid.to_owned(),
                questions: questions.clone(),
                tx,
            },
        );
        let spec = AskSpec { questions };
        let (policy_block, policy_ttl) =
            match self.manager.ask_question(sid, agent, &id, spec).await {
                Ok(policy) => policy,
                Err(e) => {
                    self.questions().remove(&id);
                    return session_err(&e);
                }
            };
        // The policy ttl is a ceiling: a request may tighten it, never
        // loosen it; either side alone applies as given.
        let ttl_s = match (args.ttl_s, policy_ttl) {
            (Some(arg), Some(policy)) => Some(arg.min(policy)),
            (arg, policy) => arg.or(policy),
        };
        // The ttl clock is anchored at the ask and spans the blocking
        // window and the detached wait alike.
        let started = Instant::now();
        let ttl_deadline = ttl_s.map(|s| started + self.window(s));
        // The policy window is a ceiling: a request may shorten it, never
        // extend it.
        let block_deadline =
            started + self.window(args.block_s.map_or(policy_block, |b| b.min(policy_block)));
        // Block until the earlier of the block window and the ttl.
        let wait_deadline = ttl_deadline.map_or(block_deadline, |ttl| ttl.min(block_deadline));
        let outcome =
            match tokio::time::timeout_at(wait_deadline, rx.wait_for(Option::is_some)).await {
                Ok(Ok(outcome)) => Some(outcome.clone().expect("waited for an outcome")),
                Ok(Err(_)) => return Response::err(ErrorCode::Internal, "question state dropped"),
                Err(_elapsed) => None,
            };
        if let Some(outcome) = outcome {
            return render_question_outcome(&id, outcome);
        }
        // The ttl lapsed inside (or at the end of) the blocking window:
        // expire the question on this connection.
        if ttl_deadline.is_some_and(|ttl| ttl <= block_deadline) {
            return self.expire_in_window(sid, &id, &mut rx).await;
        }
        match self.manager.detach_pending(sid, &id).await {
            Ok(()) => {
                // The block window lapsed but the ttl (if any) has time
                // left: arm the detached expiry for the remaining ttl.
                if let Some(ttl) = ttl_deadline {
                    self.spawn_question_expiry(sid, &id, ttl, rx);
                }
                Response::detached(id)
            }
            // The pending is already gone: an answer raced the window's
            // end (deliver it), or the agent was finished (detach notice;
            // nothing will arrive, and the turn is over anyway).
            Err(_) => match rx.borrow().clone() {
                Some(outcome) => render_question_outcome(&id, outcome),
                None => Response::detached(id),
            },
        }
    }

    /// Claims a `ttl_s` expiry inside the blocking window: marks the watch
    /// expired if still unclaimed, drives the manager expiry, and renders
    /// the nonzero expiry notice. An answer that raced in first wins.
    async fn expire_in_window(
        &self,
        sid: &str,
        id: &str,
        rx: &mut watch::Receiver<Option<QuestionOutcome>>,
    ) -> Response {
        if !self.waits.claim_expiry(id) {
            return match rx.borrow().clone() {
                Some(outcome) => render_question_outcome(id, outcome),
                None => Response::detached(id.to_owned()),
            };
        }
        let _ = self.manager.expire_question(sid, id).await;
        Response::expired(id)
    }

    /// Arms a detached question's `ttl_s` clock: when the deadline passes
    /// with no answer, claims the expiry and drives the manager expiry so
    /// the notice is injected. An answer resolving first stands down the
    /// timer.
    fn spawn_question_expiry(
        self: &Arc<Self>,
        sid: &str,
        id: &str,
        deadline: Instant,
        mut rx: watch::Receiver<Option<QuestionOutcome>>,
    ) {
        let server = Arc::clone(self);
        let sid = sid.to_owned();
        let id = id.to_owned();
        self.tasks.spawn(async move {
            tokio::select! {
                biased;
                () = server.cancel.cancelled() => return,
                resolved = rx.wait_for(Option::is_some) => {
                    let _ = resolved;
                    return;
                }
                () = tokio::time::sleep_until(deadline) => {}
            }
            if server.waits.claim_expiry(&id) {
                let _ = server.manager.expire_question(&sid, &id).await;
            }
        });
    }

    async fn op_notify(self: &Arc<Self>, sid: &str, agent: &str, args: Value) -> Response {
        let args: NotifyArgs = match parse(args) {
            Ok(args) => args,
            Err(response) => return response,
        };
        if args.id.as_deref() == Some("") {
            return Response::err(ErrorCode::Invalid, "invalid id: must not be empty");
        }
        let mut gate_args = json!({"level": args.level, "message": args.message});
        if let Some(id) = &args.id {
            gate_args["id"] = json!(id);
        }
        if let Some(response) = self
            .gate_op(sid, agent, "notify", gate_args, {
                let manager = Arc::clone(&self.manager);
                let sid = sid.to_owned();
                let agent = agent.to_owned();
                let level = args.level.clone();
                let message = args.message.clone();
                let id = args.id.clone();
                Box::new(move || {
                    Box::pin(async move {
                        match manager
                            .notify(&sid, &agent, &level, &message, id.as_deref())
                            .await
                        {
                            Ok(()) => "notification sent".to_owned(),
                            Err(e) => format!("notify failed: {e}"),
                        }
                    })
                })
            })
            .await
        {
            return response;
        }
        match self
            .manager
            .notify(sid, agent, &args.level, &args.message, args.id.as_deref())
            .await
        {
            Ok(()) => Response::ok_empty(),
            Err(e) => session_err(&e),
        }
    }

    /// Raises a `native_tool` approval for an engine permission hook
    /// (`ctx-shim permission`) and blocks the connection for the answer.
    /// The window is exactly the session's `approval.block_s`: the engine
    /// waits inside its permission check, so the approval never detaches
    /// and nothing is injected. A lapse is the timeout deny. The
    /// approval is bound to this connection: when `closed` resolves
    /// first, the hook is gone, and the approval is cancelled with no
    /// event and no response. The response data is `{"allow": true}` or
    /// `{"allow": false, "message"}`, the message naming the denial for
    /// the model.
    async fn op_native_tool(
        self: &Arc<Self>,
        sid: &str,
        agent: &str,
        args: Value,
        closed: impl Future<Output = ()>,
    ) -> Option<Response> {
        let args: NativeToolArgs = match parse(args) {
            Ok(args) => args,
            Err(response) => return Some(response),
        };
        let id = format!("ap{}", self.next_approval.fetch_add(1, Ordering::Relaxed));
        let (tx, mut rx) = watch::channel(None);
        self.approvals().insert(
            id.clone(),
            Approval {
                sid: sid.to_owned(),
                tx,
            },
        );
        let mut payload = json!({
            "tool": args.tool,
            "command": args.command,
            "cwd": args.cwd,
        });
        if let Some(description) = args.description {
            payload["description"] = json!(description);
        }
        let block_s = match self
            .manager
            .request_native_approval(sid, agent, &id, payload)
            .await
        {
            Ok(block_s) => block_s,
            Err(e) => {
                self.approvals().remove(&id);
                return Some(session_err(&e));
            }
        };
        let deadline = Instant::now() + self.window(block_s);
        // The verdict is cloned out inside the wait, so no watch borrow
        // is held across the awaits below.
        let wait = async { rx.wait_for(Option::is_some).await.map(|v| v.clone()) };
        let verdict = tokio::select! {
            biased;
            () = self.cancel.cancelled() => return None,
            () = closed => {
                // The hook is gone. Claiming the watch makes any later
                // answer stale; the pending was never detached, so
                // resolving it injects nothing.
                let _ = self.waits.claim_timeout_deny(&id);
                let _ = self.manager.resolve_pending(sid, &id, "cancelled").await;
                return None;
            }
            answered = tokio::time::timeout_at(deadline, wait) => match answered {
                Ok(Ok(verdict)) => verdict,
                Ok(Err(_)) => {
                    return Some(Response::err(ErrorCode::Internal, "approval state dropped"));
                }
                Err(_elapsed) => self.waits.claim_lapse(&id),
            },
        };
        // A native approval never detaches, so its resolution injects
        // nothing and the text goes unused. A pending already gone was
        // cancelled when the agent's turn ended.
        let settled = self.manager.resolve_pending(sid, &id, "resolved").await;
        if matches!(settled, Err(SessionError::PendingNotFound { .. })) {
            return Some(Response::ok(json!({
                "allow": false,
                "message": "the turn ended before an answer; the command was not run",
            })));
        }
        Some(Response::ok(match verdict {
            Some(verdict) if verdict.allow => json!({"allow": true}),
            Some(verdict) => {
                let message = match verdict.reason.filter(|reason| !reason.is_empty()) {
                    Some(reason) => format!("the operator denied this command: {reason}"),
                    None => "the operator denied this command".to_owned(),
                };
                json!({"allow": false, "message": message})
            }
            None => json!({
                "allow": false,
                "message": format!("no approval within {block_s}s; the command was not run"),
            }),
        }))
    }

    /// Records a command-guard refusal: the shim's guard `rm` reports
    /// each refused invocation here, and the session surfaces it as
    /// `tool.denied` of kind `guard`. Accepted only from an agent whose
    /// engine runs under the guard.
    async fn op_guard(&self, sid: &str, agent: &str, args: Value) -> Response {
        let args: GuardArgs = match parse(args) {
            Ok(args) => args,
            Err(response) => return response,
        };
        match self
            .manager
            .report_guard(sid, agent, &args.command, &args.reason)
            .await
        {
            Ok(()) => Response::ok_empty(),
            Err(e) => session_err(&e),
        }
    }

    async fn op_send(self: &Arc<Self>, sid: &str, agent: &str, args: Value) -> Response {
        let args: SendArgs = match parse(args) {
            Ok(args) => args,
            Err(response) => return response,
        };
        if let Err(e) = self.manager.check_send(sid, &args.agent, &args.text).await {
            return session_err(&e);
        }
        if let Some(response) = self
            .gate_op(
                sid,
                agent,
                "send",
                json!({"agent": args.agent, "text": args.text}),
                {
                    let manager = Arc::clone(&self.manager);
                    let sid = sid.to_owned();
                    let target = args.agent.clone();
                    let text = args.text.clone();
                    Box::new(move || {
                        Box::pin(async move {
                            match manager
                                .send(&sid, Some(&target), &text, None, None, None, false, false)
                                .await
                            {
                                Ok(_) => format!("message sent to agent {target}"),
                                Err(e) => format!("send failed: {e}"),
                            }
                        })
                    })
                },
            )
            .await
        {
            return response;
        }
        // Reopening a finished session is wire-caller recovery; an agent's
        // own send must not resurrect its session.
        match self
            .manager
            .send(
                sid,
                Some(&args.agent),
                &args.text,
                None,
                None,
                None,
                false,
                false,
            )
            .await
        {
            Ok(_) => Response::ok_empty(),
            Err(e) => session_err(&e),
        }
    }

    async fn op_agents(&self, sid: &str) -> Response {
        match self.manager.list_agents(sid).await {
            Ok(agents) => {
                let rows: Vec<Value> = agents
                    .into_iter()
                    .map(|a| {
                        json!({
                            "id": a.id,
                            "engine": a.engine,
                            "model": a.model,
                            "state": a.state,
                            "parent": a.parent,
                        })
                    })
                    .collect();
                Response::ok(json!({ "agents": rows }))
            }
            Err(e) => session_err(&e),
        }
    }

    /// Reads one page of the caller's own log, an ancestor's, or the
    /// fork-prefix snapshot. The session task decides the scope; the
    /// scan runs on a blocking thread, one per session at a time. No
    /// helper-op tool events: the engine's own shell call records the
    /// command and its page.
    async fn op_history(&self, sid: &str, agent: &str, args: Value) -> Response {
        let args: HistoryArgs = match parse(args) {
            Ok(args) => args,
            Err(response) => return response,
        };
        let query = match validate_history(&args) {
            Ok(query) => query,
            Err(message) => return Response::err(ErrorCode::Invalid, message),
        };
        let scope = match self
            .manager
            .history_scope(sid, agent, args.agent.as_deref(), args.prefix)
            .await
        {
            Ok(scope) => scope,
            Err(e) => return session_err(&e),
        };
        let gate = Arc::clone(self.history_reads().entry(sid.to_owned()).or_default());
        let _turn = gate.lock().await;
        let store = Arc::clone(&self.store);
        let sid = sid.to_owned();
        let read = tokio::task::spawn_blocking(move || match scope {
            HistoryScope::Agent(agent) => history::read_log(store.as_ref(), &sid, &agent, &query)
                .map_err(|_| "event log unreadable"),
            HistoryScope::Prefix(path) => {
                history::read_prefix(&path, &query).map_err(|_| "fork prefix unreadable")
            }
        })
        .await;
        let page = match read {
            Ok(Ok(page)) => page,
            Ok(Err(message)) => return Response::err(ErrorCode::Internal, message),
            Err(_) => return Response::err(ErrorCode::Internal, "history read failed"),
        };
        let mut data = json!({ "lines": page.lines });
        if let Some(next) = page.next {
            data["next"] = json!({ "after": next.after, "through": next.through });
        }
        Response::ok(data)
    }

    async fn op_stop(self: &Arc<Self>, sid: &str, agent: &str, args: Value) -> Response {
        let args: StopArgs = match parse(args) {
            Ok(args) => args,
            Err(response) => return response,
        };
        if let Some(response) = self
            .gate_op(sid, agent, "stop", json!({"agent": args.agent}), {
                let manager = Arc::clone(&self.manager);
                let sid = sid.to_owned();
                let caller = agent.to_owned();
                let target = args.agent.clone();
                Box::new(move || {
                    Box::pin(async move {
                        match manager.stop_agent(&sid, &caller, &target).await {
                            Ok(()) => format!("stopped agent {target}"),
                            Err(e) => format!("stop failed: {e}"),
                        }
                    })
                })
            })
            .await
        {
            return response;
        }
        match self.manager.stop_agent(sid, agent, &args.agent).await {
            Ok(()) => Response::ok_empty(),
            Err(e) => session_err(&e),
        }
    }

    async fn op_spawn(self: &Arc<Self>, sid: &str, agent: &str, args: Value) -> Response {
        let args: SpawnArgs = match parse(args) {
            Ok(args) => args,
            Err(response) => return response,
        };
        // An empty prompt is refused before the approval gate records
        // anything.
        if args.prompt.is_empty() {
            return session_err(&SessionError::EmptyPrompt);
        }
        let spec = SpawnSpec {
            engine: args.engine,
            model: args.model,
            effort: args.effort,
            prompt: args.prompt,
            agent: args.agent,
        };
        if let Err(e) = self.manager.check_spawn(sid, &spec).await {
            return session_err(&e);
        }
        let approval_args = json!({
            "engine": spec.engine,
            "model": spec.model,
            "effort": spec.effort,
            "prompt": spec.prompt,
            "agent": spec.agent,
        });
        if let Some(response) = self
            .gate_op(sid, agent, "spawn", approval_args, {
                let manager = Arc::clone(&self.manager);
                let sid = sid.to_owned();
                let parent = agent.to_owned();
                let spec = spec.clone();
                Box::new(move || {
                    Box::pin(async move {
                        match manager.spawn_agent(&sid, &parent, spec).await {
                            Ok(id) => format!("spawned agent {id}"),
                            Err(e) => format!("spawn failed: {e}"),
                        }
                    })
                })
            })
            .await
        {
            return response;
        }
        match self.manager.spawn_agent(sid, agent, spec).await {
            Ok(id) => Response::ok(json!({ "agent": id })),
            Err(e) => session_err(&e),
        }
    }

    /// Applies the per-operation approval policy: `Some` is the response
    /// to return (a denial, a detach notice, or a failure), `None` means
    /// the operation may proceed on this connection.
    async fn gate_op(
        self: &Arc<Self>,
        sid: &str,
        agent: &str,
        op: &str,
        args: Value,
        action: ApprovalAction,
    ) -> Option<Response> {
        let policies = match self.manager.session_policies(sid).await {
            Ok(policies) => policies,
            Err(e) => return Some(session_err(&e)),
        };
        if op_mode(&policies, op) == ApprovalMode::Auto {
            return None;
        }
        match self
            .request_approval(sid, agent, op, args, &policies, action)
            .await
        {
            Gate::Allowed => None,
            Gate::Denied { message } => Some(Response::err(ErrorCode::Denied, message)),
            Gate::Detached { id } => Some(Response::detached(id)),
            Gate::Failed(response) => Some(response),
        }
    }

    /// Waits on one or more ids sharing one id space - detached questions,
    /// detached tool calls, and child agents; the host resolves each id's
    /// kind, eagerly and in array order, before anything blocks. The call
    /// then races the ids under one window: `any` delivers the first
    /// completed id's result, `all` (the default) delivers every id's
    /// result once the last completes, and a lapsed window reports the
    /// still-pending ids as the detach array instead. Detached approvals
    /// are not pollable; their outcome is always injected.
    async fn op_wait(&self, sid: &str, agent: &str, args: Value) -> Response {
        let args: WaitArgs = match parse(args) {
            Ok(args) => args,
            Err(response) => return response,
        };
        let (ids, mode) = match validate_wait(&args) {
            Ok(validated) => validated,
            Err(message) => return Response::err(ErrorCode::Invalid, message),
        };
        // The question policy window caps how long one wait may hold the
        // connection; an agent that wants longer polls again.
        let ceiling = match self.manager.question_block_s(sid).await {
            Ok(ceiling) => ceiling,
            Err(e) => return session_err(&e),
        };
        let window = self.window(args.timeout_s.map_or(ceiling, |t| t.min(ceiling)));
        // Joins register non-consuming: a queued terminal notice is
        // consumed only when this wait delivers the child's payload, so a
        // lapse leaves every notice in place for the turn boundary.
        let mut targets = Vec::with_capacity(ids.len());
        for id in &ids {
            let question = {
                let questions = self.questions();
                questions
                    .get(id)
                    .filter(|q| q.sid == sid)
                    .map(|q| q.tx.subscribe())
            };
            if let Some(rx) = question {
                targets.push(WaitTarget::Question(rx));
                continue;
            }
            let callback = {
                let callbacks = self.callbacks();
                callbacks
                    .get(id)
                    .filter(|c| c.sid == sid)
                    .map(|c| c.result.subscribe())
            };
            if let Some(rx) = callback {
                targets.push(WaitTarget::Callback(rx));
                continue;
            }
            match self.manager.join_agent(sid, agent, id).await {
                Ok(AgentJoin::Ready(notice)) => targets.push(WaitTarget::AgentReady(notice)),
                Ok(AgentJoin::Pending(rx)) => targets.push(WaitTarget::AgentPending(rx)),
                Err(SessionError::AgentNotFound { .. }) => {
                    return Response::err(ErrorCode::NotFound, format!("no pending wait {id}"));
                }
                Err(e) => return session_err(&e),
            }
        }
        // The whole call rides one helper-op tool bracket; the started
        // args echo the request, `mode` present iff the caller sent it.
        let call_id = format!("c{}", self.next_call.fetch_add(1, Ordering::Relaxed));
        let mut started = json!({ "ids": ids });
        if let Some(mode) = mode {
            started["mode"] = json!(mode.as_str());
        }
        if let Err(e) = self
            .manager
            .helper_tool_started(sid, agent, &call_id, "wait", started)
            .await
        {
            return session_err(&e);
        }
        let response = self
            .run_wait(
                sid,
                agent,
                &ids,
                mode.unwrap_or(WaitMode::All),
                targets,
                window,
            )
            .await;
        let (ok, result, error) = if let Some(error) = &response.error {
            (false, None, Some(error.message.clone()))
        } else if let Some(detached) = &response.detached {
            (true, Some(json!({ "detached": detached })), None)
        } else {
            (true, response.data.clone(), None)
        };
        let _ = self
            .manager
            .helper_tool_finished(sid, &call_id, ok, result, error)
            .await;
        response
    }

    /// Races the resolved wait targets under one deadline and assembles
    /// the response: the first completed result under `any`, every result
    /// under `all`, or the still-pending ids as the detach array on
    /// lapse. Ids already complete at call time win ties in array order.
    async fn run_wait(
        &self,
        sid: &str,
        caller: &str,
        ids: &[String],
        mode: WaitMode,
        mut targets: Vec<WaitTarget>,
        window: Duration,
    ) -> Response {
        let deadline = Instant::now() + window;
        let mut results: Vec<Option<Value>> =
            targets.iter_mut().map(WaitTarget::poll_now).collect();
        loop {
            if let Some(response) = self
                .settle_wait(sid, caller, ids, mode, &targets, &results)
                .await
            {
                return response;
            }
            // Both modes leave at least one target pending here, so the
            // race is never empty.
            let pending: Vec<_> = targets
                .iter_mut()
                .enumerate()
                .filter(|(i, _)| results[*i].is_none())
                .map(|(i, target)| Box::pin(async move { (i, target.resolved().await) }))
                .collect();
            let race = futures_util::future::select_all(pending);
            match tokio::time::timeout_at(deadline, race).await {
                Ok(((i, Ok(result)), _, _)) => results[i] = Some(result),
                Ok(((_, Err(response)), _, _)) => return response,
                Err(_elapsed) => break,
            }
        }
        // The window lapsed; completions that raced its end are delivered
        // rather than dropped.
        for (i, target) in targets.iter_mut().enumerate() {
            if results[i].is_none() {
                results[i] = target.poll_now();
            }
        }
        if let Some(response) = self
            .settle_wait(sid, caller, ids, mode, &targets, &results)
            .await
        {
            return response;
        }
        // A lapse consumes nothing: results that did land return on a
        // later wait or inject at the turn boundary.
        let stragglers: Vec<String> = ids
            .iter()
            .zip(&results)
            .filter(|(_, result)| result.is_none())
            .map(|(id, _)| id.clone())
            .collect();
        Response::detached_ids(&stragglers)
    }

    /// Assembles the wait response once its mode is satisfied - the first
    /// completed id for `any`, all of them for `all` - consuming each
    /// delivered agent id's queued terminal notice under the direct-parent
    /// rule. `None` while the mode still wants more completions.
    async fn settle_wait(
        &self,
        sid: &str,
        caller: &str,
        ids: &[String],
        mode: WaitMode,
        targets: &[WaitTarget],
        results: &[Option<Value>],
    ) -> Option<Response> {
        match mode {
            WaitMode::Any => {
                let (i, result) = results
                    .iter()
                    .enumerate()
                    .find_map(|(i, result)| result.as_ref().map(|r| (i, r)))?;
                if targets[i].is_agent() {
                    let _ = self.manager.consume_notice(sid, caller, &ids[i]).await;
                }
                let mut data = serde_json::Map::new();
                data.insert("id".to_owned(), json!(ids[i]));
                if let Value::Object(fields) = result {
                    data.extend(fields.clone());
                }
                Some(Response::ok(Value::Object(data)))
            }
            WaitMode::All => {
                if results.iter().any(Option::is_none) {
                    return None;
                }
                let mut entries = serde_json::Map::new();
                for (i, id) in ids.iter().enumerate() {
                    if targets[i].is_agent() {
                        let _ = self.manager.consume_notice(sid, caller, id).await;
                    }
                    let result = results[i].clone().expect("every result is complete");
                    entries.insert(id.clone(), result);
                }
                Some(Response::ok(json!({ "results": entries })))
            }
        }
    }

    /// Invokes a registered callback tool: an ask-first tool goes through
    /// the approval gate, then `tool.callback` is emitted and the
    /// connection blocks for the result up to the question window; a
    /// lapsed window detaches and reports the call id instead.
    async fn op_tool(self: &Arc<Self>, sid: &str, agent: &str, args: Value) -> Response {
        let args: ToolCallArgs = match parse(args) {
            Ok(args) => args,
            Err(response) => return response,
        };
        let policies = match self.manager.session_policies(sid).await {
            Ok(policies) => policies,
            Err(e) => return session_err(&e),
        };
        let ask_first = {
            let tools = self.tools();
            match tools.get(&(sid.to_owned(), args.name.clone())) {
                Some(entry) => entry.spec.ask_first.unwrap_or(false),
                None => {
                    return Response::err(ErrorCode::NotFound, format!("no tool {}", args.name));
                }
            }
        };
        if ask_first {
            let action: ApprovalAction = {
                let server = Arc::clone(self);
                let sid = sid.to_owned();
                let agent = agent.to_owned();
                let name = args.name.clone();
                let call_args = args.args.clone();
                let policies = policies.clone();
                Box::new(move || {
                    Box::pin(async move {
                        match server
                            .start_callback(&sid, &agent, &name, call_args, &policies, true)
                            .await
                        {
                            Ok((call_id, _)) => {
                                format!("allowed; tool {name} invoked as call {call_id}")
                            }
                            Err(_) => format!("allowed, but tool {name} could not be invoked"),
                        }
                    })
                })
            };
            let approval_args = json!({"name": args.name, "args": args.args});
            match self
                .request_approval(sid, agent, "tool", approval_args, &policies, action)
                .await
            {
                Gate::Allowed => {}
                Gate::Denied { message } => return Response::err(ErrorCode::Denied, message),
                Gate::Detached { id } => return Response::detached(id),
                Gate::Failed(response) => return response,
            }
        }
        let (call_id, mut rx) = match self
            .start_callback(sid, agent, &args.name, args.args, &policies, false)
            .await
        {
            Ok(started) => started,
            Err(response) => return response,
        };
        let window = self.window(policies.question.clone().unwrap_or_default().block_s);
        let outcome = match tokio::time::timeout(window, rx.wait_for(Option::is_some)).await {
            Ok(Ok(outcome)) => Some(outcome.clone().expect("waited for a result")),
            Ok(Err(_)) => {
                return Response::err(ErrorCode::Internal, "callback state dropped");
            }
            Err(_elapsed) => None,
        };
        if let Some(outcome) = outcome {
            return deliver(outcome);
        }
        match self.manager.detach_pending(sid, &call_id).await {
            Ok(()) => Response::detached(call_id),
            // The pending is already gone: a result raced the window's
            // end (deliver it), or the agent was finished.
            Err(_) => match rx.borrow().clone() {
                Some(outcome) => deliver(outcome),
                None => Response::detached(call_id),
            },
        }
    }

    /// Submits the root agent's typed result. The session validates,
    /// counts retries, and arms completion; denials and validation errors
    /// come back as error lines the submitting agent reads.
    async fn op_result(&self, sid: &str, agent: &str, args: Value) -> Response {
        let args: ResultArgs = match parse(args) {
            Ok(args) => args,
            Err(response) => return response,
        };
        match self.manager.submit_result(sid, agent, args.payload).await {
            Ok(()) => Response::ok_empty(),
            Err(e) => session_err(&e),
        }
    }

    /// Fetches a URL host-side. Plain fetches pass the session's egress
    /// policy exactly as the proxy applies it - https targets under the
    /// tunnel rules (per-entry CONNECT ports included), everything else
    /// under the forward rules; `proxy` skips the policy but always asks
    /// for approval, and a `fetch: ask` policy gates every fetch.
    async fn op_fetch(self: &Arc<Self>, sid: &str, agent: &str, args: Value) -> Response {
        let args: FetchArgs = match parse(args) {
            Ok(args) => args,
            Err(response) => return response,
        };
        let url = match reqwest::Url::parse(&args.url) {
            Ok(url) => url,
            Err(e) => return Response::err(ErrorCode::Invalid, format!("invalid url: {e}")),
        };
        let policies = match self.manager.session_policies(sid).await {
            Ok(policies) => policies,
            Err(e) => return session_err(&e),
        };
        if args.proxy.is_none() {
            let policy = match self.manager.egress_policy(sid).await {
                Ok(policy) => policy,
                Err(e) => return session_err(&e),
            };
            let Some(host) = url.host_str() else {
                return Response::err(ErrorCode::Invalid, "url has no host");
            };
            let https = url.scheme() == "https";
            let port = url.port().unwrap_or(if https { 443 } else { 80 });
            let checked = if https {
                policy.check_connect(host, port)
            } else {
                policy.check_forward(host, port)
            };
            if let Err(refusal) = checked {
                return Response::err(ErrorCode::Denied, refusal.to_string());
            }
        }
        if args.proxy.is_some() || op_mode(&policies, "fetch") == ApprovalMode::Ask {
            let approval_args = json!({
                "url": args.url,
                "method": args.method,
                "proxy": args.proxy,
            });
            let action: ApprovalAction = {
                let server = Arc::clone(self);
                let sid = sid.to_owned();
                let agent = agent.to_owned();
                let args = args.clone();
                Box::new(move || {
                    Box::pin(async move {
                        match server.fetch_with_events(&sid, &agent, &args).await {
                            // A detached outcome lands in the agent's next
                            // turn as a message; the injection cap keeps a
                            // large body from blowing the model context.
                            Ok(data) => format!("fetch completed: {}", inject_view(data)),
                            Err(e) => format!("fetch failed: {e}"),
                        }
                    })
                })
            };
            match self
                .request_approval(sid, agent, "fetch", approval_args, &policies, action)
                .await
            {
                Gate::Allowed => {}
                Gate::Denied { message } => return Response::err(ErrorCode::Denied, message),
                Gate::Detached { id } => return Response::detached(id),
                Gate::Failed(response) => return response,
            }
        }
        match self.fetch_with_events(sid, agent, &args).await {
            Ok(data) => Response::ok(data),
            Err(e) => Response::err(ErrorCode::Internal, e),
        }
    }

    /// Runs one fetch between its `tool.started` and `tool.finished`
    /// events; the finished event carries a body-free summary, the caller
    /// gets the full response.
    async fn fetch_with_events(
        self: &Arc<Self>,
        sid: &str,
        agent: &str,
        args: &FetchArgs,
    ) -> Result<Value, String> {
        let call_id = format!("c{}", self.next_call.fetch_add(1, Ordering::Relaxed));
        self.manager
            .helper_tool_started(
                sid,
                agent,
                &call_id,
                "fetch",
                json!({
                    "url": args.url,
                    "method": args.method,
                    "proxy": args.proxy,
                }),
            )
            .await
            .map_err(|e| e.to_string())?;
        let outcome = do_fetch(args, &self.config).await;
        let (ok, result, error) = match &outcome {
            Ok(data) => (
                true,
                Some(json!({
                    "status": data["status"],
                    "bytes": data["body"].as_str().map_or(0, str::len),
                    "truncated": data["truncated"],
                })),
                None,
            ),
            Err(e) => (false, None, Some(e.clone())),
        };
        let _ = self
            .manager
            .helper_tool_finished(sid, &call_id, ok, result, error)
            .await;
        outcome
    }

    /// Starts one callback invocation: registers its pending wait, emits
    /// `tool.callback`, and arms the failure clocks. With `detached`, no
    /// helper is blocked and the eventual outcome is injected.
    async fn start_callback(
        self: &Arc<Self>,
        sid: &str,
        agent: &str,
        tool: &str,
        args: Value,
        policies: &Policies,
        detached: bool,
    ) -> Result<(String, watch::Receiver<Option<CallbackOutcome>>), Response> {
        let call_id = format!("c{}", self.next_call.fetch_add(1, Ordering::Relaxed));
        let grace_window = self.window(policies.callback_grace_s);
        let (result_tx, result_rx) = watch::channel(None);
        let (grace_tx, grace_rx) = watch::channel(None);
        {
            // One critical section for the owner-gone decision and the
            // insert, so a concurrent owner-state flip either sees this
            // callback in its scan or is seen by this check.
            let tools = self.tools();
            let gone = self.gone_owners();
            let owner_gone = tools
                .get(&(sid.to_owned(), tool.to_owned()))
                .is_some_and(|entry| gone.contains(&entry.owner));
            if owner_gone {
                grace_tx.send_replace(Some(Instant::now() + grace_window));
            }
            self.callbacks().insert(
                call_id.clone(),
                Callback {
                    sid: sid.to_owned(),
                    agent: agent.to_owned(),
                    tool: tool.to_owned(),
                    args: args.clone(),
                    result: result_tx,
                    grace: grace_tx,
                    grace_window,
                },
            );
        }
        if let Err(e) = self
            .manager
            .emit_tool_callback(sid, agent, &call_id, tool, args, true)
            .await
        {
            self.callbacks().remove(&call_id);
            return Err(session_err(&e));
        }
        if detached {
            let _ = self.manager.detach_pending(sid, &call_id).await;
        }
        let deadline = Instant::now() + self.window(policies.tool_timeout_s);
        self.spawn_callback_monitor(&call_id, deadline, result_rx.clone(), grace_rx);
        Ok((call_id, result_rx))
    }

    /// Runs a callback's failure clocks: the invocation deadline always,
    /// and the grace deadline while one is armed. The call fails at the
    /// earlier of the two; a result ends the watch.
    fn spawn_callback_monitor(
        self: &Arc<Self>,
        call_id: &str,
        deadline: Instant,
        mut result_rx: watch::Receiver<Option<CallbackOutcome>>,
        mut grace_rx: watch::Receiver<Option<Instant>>,
    ) {
        let server = Arc::clone(self);
        let call_id = call_id.to_owned();
        self.tasks.spawn(async move {
            loop {
                let effective = grace_rx
                    .borrow()
                    .map_or(deadline, |grace| grace.min(deadline));
                tokio::select! {
                    biased;
                    () = server.cancel.cancelled() => return,
                    resolved = async {
                        result_rx.wait_for(Option::is_some).await.map(|_| ())
                    } => {
                        let _ = resolved;
                        return;
                    }
                    changed = grace_rx.changed() => {
                        if changed.is_err() {
                            return;
                        }
                    }
                    () = tokio::time::sleep_until(effective) => {
                        server.fail_callback(&call_id, "tool call timed out").await;
                        return;
                    }
                }
            }
        });
    }

    /// The real duration of a blocking window given in policy seconds.
    fn window(&self, block_s: u64) -> Duration {
        self.config
            .block_unit
            .saturating_mul(u32::try_from(block_s).unwrap_or(u32::MAX))
    }

    fn questions(&self) -> MutexGuard<'_, HashMap<String, Question>> {
        self.waits.questions()
    }

    fn approvals(&self) -> MutexGuard<'_, HashMap<String, Approval>> {
        self.waits.approvals()
    }

    fn tools(&self) -> MutexGuard<'_, HashMap<(String, String), ToolEntry>> {
        self.tools.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn callbacks(&self) -> MutexGuard<'_, HashMap<String, Callback>> {
        self.callbacks
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn gone_owners(&self) -> MutexGuard<'_, HashSet<String>> {
        self.gone_owners
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn listeners(&self) -> MutexGuard<'_, HashMap<String, Listener>> {
        self.listeners
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn history_reads(&self) -> MutexGuard<'_, HashMap<String, Arc<tokio::sync::Mutex<()>>>> {
        self.history_reads
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }
}

/// The approval mode configured for one operation; absent means auto.
fn op_mode(policies: &Policies, op: &str) -> ApprovalMode {
    policies
        .approval
        .as_ref()
        .and_then(|approval| approval.ops.get(op).copied())
        .unwrap_or(ApprovalMode::Auto)
}

/// Performs one HTTP request and shapes the response for the helper:
/// status, headers, and the body capped at [`FETCH_BODY_CAP`].
async fn do_fetch(args: &FetchArgs, config: &HarnessConfig) -> Result<Value, String> {
    ctx_image::cache::ensure_tls_provider();
    let method = args.method.as_deref().unwrap_or("GET").to_uppercase();
    let method = reqwest::Method::from_bytes(method.as_bytes())
        .map_err(|_| format!("invalid method {method}"))?;
    // Redirects are never followed: a 3xx goes back to the agent, whose
    // follow-up fetch of the new location gets its own allowlist check.
    let mut builder = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(config.fetch_timeout)
        .connect_timeout(config.fetch_connect_timeout);
    if let Some(proxy) = &args.proxy {
        builder =
            builder.proxy(reqwest::Proxy::all(proxy).map_err(|e| format!("invalid proxy: {e}"))?);
    }
    let client = builder
        .build()
        .map_err(|e| format!("fetch client failed: {e}"))?;
    let mut request = client.request(method, args.url.clone());
    for header in &args.headers {
        let Some((name, value)) = header.split_once(':') else {
            return Err(format!("invalid header {header}; expected name:value"));
        };
        request = request.header(name.trim(), value.trim());
    }
    if let Some(data) = &args.data {
        request = request.body(data.clone());
    }
    let mut response = request
        .send()
        .await
        .map_err(|e| format!("fetch failed: {e}"))?;
    let status = response.status().as_u16();
    let headers: serde_json::Map<String, Value> = response
        .headers()
        .iter()
        .map(|(name, value)| {
            (
                name.to_string(),
                Value::String(String::from_utf8_lossy(value.as_bytes()).into_owned()),
            )
        })
        .collect();
    let mut body: Vec<u8> = Vec::new();
    let mut truncated = false;
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|e| format!("fetch body failed: {e}"))?
    {
        if body.len() + chunk.len() > FETCH_BODY_CAP {
            body.extend_from_slice(&chunk[..FETCH_BODY_CAP - body.len()]);
            truncated = true;
            break;
        }
        body.extend_from_slice(&chunk);
    }
    Ok(json!({
        "status": status,
        "headers": headers,
        "body": String::from_utf8_lossy(&body),
        "truncated": truncated,
    }))
}

/// Shapes a fetch response for injection: the body is capped at
/// [`FETCH_INJECT_CAP`] and a note carries the status and full byte
/// count. The direct in-window path returns the full response instead.
fn inject_view(mut data: Value) -> Value {
    let Some(body) = data["body"].as_str() else {
        return data;
    };
    let bytes = body.len();
    if bytes <= FETCH_INJECT_CAP {
        return data;
    }
    let mut end = FETCH_INJECT_CAP;
    while !body.is_char_boundary(end) {
        end -= 1;
    }
    let capped = body[..end].to_owned();
    let note = format!(
        "body truncated for injection: status {}, showing {end} of {bytes} bytes",
        data["status"]
    );
    data["body"] = Value::String(capped);
    data["note"] = Value::String(note);
    data
}

/// Maps a question outcome onto the helper's response line: an answer
/// delivers the stamped answers object and exits zero, an expiry renders
/// the nonzero notice.
fn render_question_outcome(id: &str, outcome: QuestionOutcome) -> Response {
    match outcome {
        QuestionOutcome::Answer(answers) => Response::ok(json!({ "answers": answers })),
        QuestionOutcome::Expired => Response::expired(id),
    }
}

/// Renders a delivered answers object as text: a single freeform
/// question's answer prints its `text` raw, a single option question's
/// lone selection (no `other`, no `notes`) prints the label raw, and
/// everything else prints the object as compact JSON. The stamped
/// `source` never affects case selection.
fn render_answers(questions: &[QuestionSpec], answers: &Value) -> String {
    if let [question] = questions
        && let Some(answer) = answers.get(&question.id)
    {
        if question.options.is_none()
            && let Some(text) = answer.get("text").and_then(Value::as_str)
        {
            return text.to_owned();
        }
        if question.options.is_some()
            && answer.get("other").is_none()
            && answer.get("notes").is_none()
            && let Some(selected) = answer.get("selected").and_then(Value::as_array)
            && let [label] = selected.as_slice()
            && let Some(label) = label.as_str()
        {
            return label.to_owned();
        }
    }
    answers.to_string()
}

/// Validates an ask's raw `questions` value (with the `ttl_s` bound
/// checked in order between the array checks and the per-question walk)
/// into the typed form the event carries and answers validate against.
/// The walk names the failing index and field; typed deserialization
/// would fail wholesale with serde's message instead.
fn validate_questions(
    raw: Option<&Value>,
    ttl_s: Option<u64>,
) -> Result<Vec<QuestionSpec>, String> {
    let Some(raw) = raw else {
        return Err("invalid questions: missing".to_owned());
    };
    let Some(items) = raw.as_array() else {
        return Err("invalid questions: must be an array".to_owned());
    };
    if items.is_empty() {
        return Err("invalid questions: must not be empty".to_owned());
    }
    if ttl_s == Some(0) {
        return Err("invalid ttl_s: must be positive".to_owned());
    }
    let mut questions: Vec<QuestionSpec> = Vec::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
        let id = match item.get("id") {
            Some(Value::String(id)) if !id.is_empty() => id.clone(),
            _ => {
                return Err(format!(
                    "invalid questions[{i}].id: must be a nonempty string"
                ));
            }
        };
        if questions.iter().any(|q| q.id == id) {
            return Err(format!("invalid questions[{i}].id: duplicate \"{id}\""));
        }
        let prompt = match item.get("prompt") {
            Some(Value::String(prompt)) => prompt.clone(),
            _ => return Err(format!("invalid questions[{i}].prompt: must be a string")),
        };
        let freeform = question_flag(item, i, "freeform")?;
        let multi = question_flag(item, i, "multi")?;
        let allow_other = question_flag(item, i, "allow_other")?;
        let notes = question_flag(item, i, "notes")?;
        // Only `freeform: true` counts; `false` is as good as absent.
        if item.get("options").is_some() == (freeform == Some(true)) {
            return Err(format!(
                "invalid questions[{i}]: exactly one of options or freeform"
            ));
        }
        let options = match item.get("options") {
            Some(value) => Some(validate_options(value, i)?),
            None => None,
        };
        if options.is_none() {
            for (field, value) in [
                ("multi", multi),
                ("allow_other", allow_other),
                ("notes", notes),
            ] {
                if value.is_some() {
                    return Err(format!("invalid questions[{i}].{field}: requires options"));
                }
            }
        }
        questions.push(QuestionSpec {
            id,
            prompt,
            options,
            freeform,
            multi,
            allow_other,
            notes,
        });
    }
    Ok(questions)
}

/// Reads one of a question's optional boolean switches.
fn question_flag(item: &Value, i: usize, field: &str) -> Result<Option<bool>, String> {
    match item.get(field) {
        None => Ok(None),
        Some(Value::Bool(flag)) => Ok(Some(*flag)),
        Some(_) => Err(format!("invalid questions[{i}].{field}: must be a boolean")),
    }
}

/// Validates one question's `options` array.
fn validate_options(value: &Value, i: usize) -> Result<Vec<QuestionOption>, String> {
    let Some(items) = value.as_array() else {
        return Err(format!("invalid questions[{i}].options: must be an array"));
    };
    if items.is_empty() {
        return Err(format!("invalid questions[{i}].options: must not be empty"));
    }
    let mut options: Vec<QuestionOption> = Vec::with_capacity(items.len());
    for (j, item) in items.iter().enumerate() {
        let label = match item.get("label") {
            Some(Value::String(label)) if !label.is_empty() => label.clone(),
            _ => {
                return Err(format!(
                    "invalid questions[{i}].options[{j}].label: must be a nonempty string"
                ));
            }
        };
        if options.iter().any(|o| o.label == label) {
            return Err(format!(
                "invalid questions[{i}].options[{j}].label: duplicate \"{label}\""
            ));
        }
        let detail = match item.get("detail") {
            None => None,
            Some(Value::String(detail)) => Some(detail.clone()),
            Some(_) => {
                return Err(format!(
                    "invalid questions[{i}].options[{j}].detail: must be a string"
                ));
            }
        };
        options.push(QuestionOption { label, detail });
    }
    Ok(options)
}

/// Validates an answers value against the form: applies the bare-string
/// single-freeform shorthand, checks every answered question in form
/// order, and returns the delivered object with `"source": "operator"`
/// stamped on each answer. Partial answers are legal; an empty object is
/// not.
fn validate_answers(questions: &[QuestionSpec], answers: &Value) -> Result<Value, String> {
    let shorthand;
    let object = match answers {
        Value::Object(object) => object,
        Value::String(text) => {
            if !matches!(questions, [question] if question.options.is_none()) {
                return Err("invalid answers: form is not a single freeform question".to_owned());
            }
            shorthand =
                serde_json::Map::from_iter([(questions[0].id.clone(), json!({ "text": text }))]);
            &shorthand
        }
        _ => return Err("invalid answers: must be an object or string".to_owned()),
    };
    if object.is_empty() {
        return Err("invalid answers: must answer at least one question".to_owned());
    }
    for key in object.keys() {
        if !questions.iter().any(|q| q.id == *key) {
            return Err(format!("invalid answers.{key}: unknown question"));
        }
    }
    let mut delivered = serde_json::Map::new();
    for question in questions {
        if let Some(answer) = object.get(&question.id) {
            delivered.insert(question.id.clone(), validate_answer(question, answer)?);
        }
    }
    Ok(Value::Object(delivered))
}

/// Validates one question's answer object and returns its delivered,
/// source-stamped form; fields outside the answer vocabulary are dropped.
fn validate_answer(question: &QuestionSpec, answer: &Value) -> Result<Value, String> {
    let id = &question.id;
    let Some(fields) = answer.as_object() else {
        return Err(format!("invalid answers.{id}: must be an object"));
    };
    if fields.contains_key("source") {
        return Err(format!("invalid answers.{id}.source: host-stamped"));
    }
    let mut delivered = serde_json::Map::new();
    let Some(options) = &question.options else {
        let Some(text) = fields.get("text").and_then(Value::as_str) else {
            return Err(format!("invalid answers.{id}.text: must be a string"));
        };
        for field in ["selected", "other", "notes"] {
            if fields.contains_key(field) {
                return Err(format!("invalid answers.{id}.{field}: not enabled"));
            }
        }
        delivered.insert("text".to_owned(), json!(text));
        delivered.insert("source".to_owned(), json!("operator"));
        return Ok(Value::Object(delivered));
    };
    if fields.contains_key("text") {
        return Err(format!("invalid answers.{id}.text: not enabled"));
    }
    if let Some(selected) = fields.get("selected") {
        let labels: Vec<&str> = selected
            .as_array()
            .map(|entries| entries.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        if selected
            .as_array()
            .is_none_or(|entries| entries.len() != labels.len())
        {
            return Err(format!(
                "invalid answers.{id}.selected: must be an array of strings"
            ));
        }
        if labels.is_empty() {
            return Err(format!("invalid answers.{id}.selected: must not be empty"));
        }
        for (index, label) in labels.iter().enumerate() {
            if labels[..index].contains(label) {
                return Err(format!(
                    "invalid answers.{id}.selected: duplicate \"{label}\""
                ));
            }
        }
        for label in &labels {
            if !options.iter().any(|o| o.label == *label) {
                return Err(format!(
                    "invalid answers.{id}.selected: no option \"{label}\""
                ));
            }
        }
        if labels.len() > 1 && question.multi != Some(true) {
            return Err(format!(
                "invalid answers.{id}.selected: multiple selections need multi"
            ));
        }
        delivered.insert("selected".to_owned(), json!(labels));
    }
    if let Some(other) = fields.get("other") {
        let Some(other) = other.as_str() else {
            return Err(format!("invalid answers.{id}.other: must be a string"));
        };
        if question.allow_other != Some(true) {
            return Err(format!("invalid answers.{id}.other: not enabled"));
        }
        delivered.insert("other".to_owned(), json!(other));
    }
    if let Some(notes) = fields.get("notes") {
        let Some(notes) = notes.as_str() else {
            return Err(format!("invalid answers.{id}.notes: must be a string"));
        };
        if question.notes != Some(true) {
            return Err(format!("invalid answers.{id}.notes: not enabled"));
        }
        delivered.insert("notes".to_owned(), json!(notes));
    }
    if !delivered.contains_key("selected") && !delivered.contains_key("other") {
        return Err(format!("invalid answers.{id}: needs selected or other"));
    }
    delivered.insert("source".to_owned(), json!("operator"));
    Ok(Value::Object(delivered))
}

/// Maps a callback outcome onto the helper's response line.
fn deliver(outcome: CallbackOutcome) -> Response {
    match outcome {
        Ok(value) => Response::ok(json!({ "result": value })),
        Err(message) => Response::err(ErrorCode::Internal, message),
    }
}

/// A wait's per-call mode: deliver the first completed id, or every id.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WaitMode {
    Any,
    All,
}

impl WaitMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Any => "any",
            Self::All => "all",
        }
    }
}

/// Validates a wait's raw `ids` and `mode` values in order: ids an array
/// of strings, nonempty, duplicate-free; mode `any` or `all` when
/// present.
fn validate_wait(args: &WaitArgs) -> Result<(Vec<String>, Option<WaitMode>), String> {
    let Some(raw) = &args.ids else {
        return Err("invalid ids: missing".to_owned());
    };
    let Some(items) = raw.as_array() else {
        return Err("invalid ids: must be an array of strings".to_owned());
    };
    let mut ids: Vec<String> = Vec::with_capacity(items.len());
    for item in items {
        let Some(id) = item.as_str() else {
            return Err("invalid ids: must be an array of strings".to_owned());
        };
        ids.push(id.to_owned());
    }
    if ids.is_empty() {
        return Err("invalid ids: must not be empty".to_owned());
    }
    for (index, id) in ids.iter().enumerate() {
        if ids[..index].contains(id) {
            return Err(format!("invalid ids: duplicate \"{id}\""));
        }
    }
    let mode = match &args.mode {
        None => None,
        Some(Value::String(mode)) => match mode.as_str() {
            "any" => Some(WaitMode::Any),
            "all" => Some(WaitMode::All),
            other => return Err(format!("invalid mode: \"{other}\"")),
        },
        Some(_) => return Err("invalid mode: must be a string".to_owned()),
    };
    Ok((ids, mode))
}

/// One wait id's resolved subscription: the watch or join the wait races,
/// carrying enough to shape the id's result object.
enum WaitTarget {
    Question(watch::Receiver<Option<QuestionOutcome>>),
    Callback(watch::Receiver<Option<CallbackOutcome>>),
    /// The child was already terminal at resolution; the payload is its
    /// stored terminal notice.
    AgentReady(String),
    AgentPending(oneshot::Receiver<String>),
}

impl WaitTarget {
    /// Whether the id names a child agent, and so carries the
    /// terminal-notice consumption semantics.
    fn is_agent(&self) -> bool {
        matches!(self, Self::AgentReady(_) | Self::AgentPending(_))
    }

    /// The id's result object when it is already complete, without
    /// blocking.
    fn poll_now(&mut self) -> Option<Value> {
        match self {
            Self::Question(rx) => rx.borrow().clone().map(question_result),
            Self::Callback(rx) => rx.borrow().clone().map(callback_result),
            Self::AgentReady(notice) => Some(json!({ "notice": notice })),
            Self::AgentPending(rx) => rx.try_recv().ok().map(|notice| json!({ "notice": notice })),
        }
    }

    /// Blocks until the id completes and returns its result object; a
    /// dropped channel fails the whole wait.
    async fn resolved(&mut self) -> Result<Value, Response> {
        match self {
            Self::Question(rx) => match rx.wait_for(Option::is_some).await {
                Ok(outcome) => Ok(question_result(
                    outcome.clone().expect("waited for an outcome"),
                )),
                Err(_) => Err(Response::err(ErrorCode::Internal, "question state dropped")),
            },
            Self::Callback(rx) => match rx.wait_for(Option::is_some).await {
                Ok(outcome) => Ok(callback_result(
                    outcome.clone().expect("waited for a result"),
                )),
                Err(_) => Err(Response::err(ErrorCode::Internal, "callback state dropped")),
            },
            Self::AgentReady(notice) => Ok(json!({ "notice": notice })),
            Self::AgentPending(rx) => match rx.await {
                Ok(notice) => Ok(json!({ "notice": notice })),
                Err(_) => Err(Response::err(ErrorCode::Internal, "agent join dropped")),
            },
        }
    }
}

/// A question outcome as a wait result object.
fn question_result(outcome: QuestionOutcome) -> Value {
    match outcome {
        QuestionOutcome::Answer(answers) => json!({ "answers": answers }),
        QuestionOutcome::Expired => json!({ "expired": true }),
    }
}

/// A callback outcome as a wait result object; a failure is data, not an
/// error response.
fn callback_result(outcome: CallbackOutcome) -> Value {
    match outcome {
        Ok(value) => json!({ "result": value }),
        Err(message) => json!({ "error": message }),
    }
}

/// One helper request line.
#[derive(Debug, Deserialize)]
struct HelperRequest {
    op: String,
    #[serde(default)]
    token: String,
    #[serde(default)]
    args: Value,
}

/// One helper response line.
#[derive(Debug, Serialize)]
struct Response {
    ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    data: Option<Value>,
    /// The detach notice: a string for every op but `wait`, whose detach
    /// is always an array of still-pending ids.
    #[serde(skip_serializing_if = "Option::is_none")]
    detached: Option<Box<Value>>,
    /// The id of a question whose `ttl_s` lapsed; the helper renders the
    /// expiry notice and exits nonzero.
    #[serde(skip_serializing_if = "Option::is_none")]
    expired: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<Box<WireError>>,
}

impl Response {
    fn ok(data: Value) -> Self {
        Self {
            ok: true,
            data: Some(data),
            detached: None,
            expired: None,
            error: None,
        }
    }

    fn ok_empty() -> Self {
        Self {
            ok: true,
            data: None,
            detached: None,
            expired: None,
            error: None,
        }
    }

    /// The detach notice: the blocking window lapsed and the id can be
    /// polled with `wait`.
    fn detached(id: String) -> Self {
        Self {
            ok: true,
            data: None,
            detached: Some(Box::new(Value::String(id))),
            expired: None,
            error: None,
        }
    }

    /// The `wait` op's detach notice: the window lapsed with these ids
    /// still pending.
    fn detached_ids(ids: &[String]) -> Self {
        Self {
            ok: true,
            data: None,
            detached: Some(Box::new(json!(ids))),
            expired: None,
            error: None,
        }
    }

    /// The expiry notice: the question's `ttl_s` lapsed unanswered, so the
    /// helper exits nonzero and no answer is coming.
    fn expired(id: impl Into<String>) -> Self {
        Self {
            ok: false,
            data: None,
            detached: None,
            expired: Some(id.into()),
            error: None,
        }
    }

    fn err(code: ErrorCode, message: impl Into<String>) -> Self {
        Self {
            ok: false,
            data: None,
            detached: None,
            expired: None,
            error: Some(Box::new(WireError {
                code,
                message: message.into(),
                reason: None,
            })),
        }
    }
}

/// Decodes an op's args, answering unparseable ones with `invalid`.
fn parse<T: DeserializeOwned>(args: Value) -> Result<T, Response> {
    serde_json::from_value(args).map_err(|e| Response::err(ErrorCode::Invalid, e.to_string()))
}

/// Maps a manager failure onto the closed error-code set; the message
/// carries the readable reason the calling agent sees.
fn session_err(e: &SessionError) -> Response {
    Response::err(e.wire_code(), e.to_string())
}

#[derive(Debug, Deserialize)]
struct AskArgs {
    /// The question array, kept raw so validation can name the failing
    /// index and field.
    #[serde(default)]
    questions: Option<Value>,
    /// Overrides the session's question blocking window, as `ctx ask
    /// --block` does.
    #[serde(default)]
    block_s: Option<u64>,
    /// Tightens the session's question `ttl_s`; the effective ttl is the
    /// smaller of the two present values.
    #[serde(default)]
    ttl_s: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct NotifyArgs {
    #[serde(default = "default_level")]
    level: String,
    message: String,
    /// Agent-chosen correlation id, carried onto the event verbatim.
    #[serde(default)]
    id: Option<String>,
}

fn default_level() -> String {
    "info".to_owned()
}

#[derive(Debug, Deserialize)]
struct NativeToolArgs {
    tool: String,
    command: String,
    cwd: String,
    #[serde(default)]
    description: Option<String>,
}

#[derive(Debug, Deserialize)]
struct GuardArgs {
    command: String,
    reason: String,
}

#[derive(Debug, Deserialize)]
struct SendArgs {
    agent: String,
    text: String,
}

#[derive(Debug, Deserialize)]
struct StopArgs {
    agent: String,
}

#[derive(Debug, Deserialize)]
struct SpawnArgs {
    #[serde(default)]
    engine: Option<String>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    effort: Option<String>,
    prompt: String,
    /// The session agent definition applied as the spawn's defaults.
    #[serde(default)]
    agent: Option<String>,
}

#[derive(Debug, Deserialize)]
struct WaitArgs {
    /// The id array, kept raw so validation can name the failing rule.
    #[serde(default)]
    ids: Option<Value>,
    /// `any` or `all`, kept raw for the same reason; absent means `all`.
    #[serde(default)]
    mode: Option<Value>,
    #[serde(default)]
    timeout_s: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct HistoryArgs {
    #[serde(default)]
    agent: Option<String>,
    #[serde(default)]
    after: Option<u64>,
    #[serde(default)]
    through: Option<u64>,
    #[serde(default)]
    tail: bool,
    #[serde(default)]
    kinds: Option<Vec<String>>,
    #[serde(default)]
    limit: Option<u64>,
    #[serde(default)]
    max_bytes: Option<u64>,
    #[serde(default)]
    prefix: bool,
}

/// Checks a history read's args in order, answering the first failure;
/// scope is the session task's to decide.
fn validate_history(args: &HistoryArgs) -> Result<PageQuery, String> {
    if args.prefix && args.agent.is_some() {
        return Err("invalid agent: not allowed with prefix".to_owned());
    }
    let mut query = PageQuery::default();
    if let Some(kinds) = &args.kinds {
        if kinds.is_empty() {
            return Err("invalid kinds: must not be empty".to_owned());
        }
        for (i, kind) in kinds.iter().enumerate() {
            if !history::readable_kind(kind) {
                return Err(format!("invalid kinds[{i}]: \"{kind}\" is not readable"));
            }
            if kinds[..i].contains(kind) {
                return Err(format!("invalid kinds[{i}]: duplicate \"{kind}\""));
            }
        }
        query.kinds.clone_from(kinds);
    }
    if let Some(limit) = args.limit {
        query.limit = usize::try_from(limit)
            .ok()
            .filter(|limit| (1..=history::MAX_LIMIT).contains(limit))
            .ok_or_else(|| {
                format!(
                    "invalid limit: must be between 1 and {}",
                    history::MAX_LIMIT
                )
            })?;
    }
    if let Some(max_bytes) = args.max_bytes {
        query.max_bytes = usize::try_from(max_bytes)
            .ok()
            .filter(|bytes| (history::MIN_MAX_BYTES..=history::MAX_MAX_BYTES).contains(bytes))
            .ok_or_else(|| {
                format!(
                    "invalid max_bytes: must be between {} and {}",
                    history::MIN_MAX_BYTES,
                    history::MAX_MAX_BYTES
                )
            })?;
    }
    if let (Some(after), Some(through)) = (args.after, args.through)
        && through < after
    {
        return Err("invalid through: must not be below after".to_owned());
    }
    query.after = args.after.unwrap_or(0);
    query.through = args.through;
    query.tail = args.tail;
    Ok(query)
}

#[derive(Debug, Deserialize)]
struct ToolCallArgs {
    name: String,
    #[serde(default)]
    args: Value,
}

#[derive(Debug, Deserialize)]
struct ResultArgs {
    /// The submitted result: a JSON value, or its raw text.
    payload: Value,
}

#[derive(Debug, Clone, Deserialize)]
struct FetchArgs {
    url: String,
    #[serde(default)]
    method: Option<String>,
    /// `name: value` lines, as `ctx fetch --header` passes them.
    #[serde(default)]
    headers: Vec<String>,
    #[serde(default)]
    data: Option<String>,
    #[serde(default)]
    proxy: Option<String>,
}
