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
//!   answer will arrive later and can be polled with the `wait` op
//! - `{"ok": false, "error": {"code": "...", "message": "..."}}`
//!
//! The shapes are internal to ctx and versionless; unknown fields are
//! ignored on both sides.

use std::collections::HashMap;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;

use crate::session::{AskSpec, PendingResolution, SessionError, SessionManager, SpawnSpec};
use crate::store::{Store, StoreError};
use crate::wire::{ErrorCode, WireError};

/// The socket file name inside a session's run directory.
const SOCKET_NAME: &str = "harness.sock";

/// Harness tuning.
#[derive(Debug, Clone)]
pub struct HarnessConfig {
    /// The real duration of one policy second in blocking windows. Tests
    /// shrink it so windows lapse without real waits.
    pub block_unit: Duration,
}

impl Default for HarnessConfig {
    fn default() -> Self {
        Self {
            block_unit: Duration::from_secs(1),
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

/// Why an answer could not be applied to a question.
#[derive(Debug, thiserror::Error)]
pub enum AnswerError {
    /// The question was already answered; nothing was mutated.
    #[error("question {id} already answered")]
    Stale { id: String },
    #[error("no question {id}")]
    NotFound { id: String },
    #[error("session failed the answer")]
    Session(#[source] SessionError),
}

/// One question the harness has open: where it lives and the channel its
/// answer is delivered through. The watch holds `None` until answered;
/// blocking helpers and `wait` pollers subscribe to it.
#[derive(Debug)]
struct Question {
    sid: String,
    tx: watch::Sender<Option<String>>,
}

/// Serves helper operations for every session, one unix listener per
/// session socket over one shared question registry and answer path.
pub struct HarnessServer {
    manager: Arc<SessionManager>,
    store: Arc<dyn Store>,
    config: HarnessConfig,
    questions: Mutex<HashMap<String, Question>>,
    /// One live listener per session: its cancel handle and socket path.
    listeners: Mutex<HashMap<String, Listener>>,
    next_question: AtomicU64,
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
            manager,
            store,
            config,
            questions: Mutex::new(HashMap::new()),
            listeners: Mutex::new(HashMap::new()),
            next_question: AtomicU64::new(1),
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
    /// and purges its question entries. Idempotent; a session with no
    /// listener still has its questions purged.
    pub async fn stop_session(&self, sid: &str) {
        let listener = self.listeners().remove(sid);
        if let Some(listener) = listener {
            listener.cancel.cancel();
            let _ = tokio::fs::remove_file(&listener.socket).await;
        }
        self.questions().retain(|_, q| q.sid != sid);
    }

    /// Routes an answer into a question's pending state. Inside the
    /// blocking window the waiting helper connection is unblocked with the
    /// answer; after a detach the answer is injected as a message for the
    /// asking agent's next turn.
    ///
    /// # Errors
    ///
    /// Returns [`AnswerError::Stale`] for an already answered question,
    /// [`AnswerError::NotFound`] for an unknown one, and the session error
    /// when the session refuses the resolution.
    pub async fn answer_question(
        &self,
        id: &str,
        answer: &str,
    ) -> Result<PendingResolution, AnswerError> {
        // Claim first, resolve second: setting the watch under the lock
        // makes exactly one answer win, and it makes the claim visible
        // before the manager consumes the pending - so a helper whose
        // window lapses concurrently always finds the answer on its
        // post-detach recheck instead of losing it.
        let sid = {
            let questions = self.questions();
            let Some(question) = questions.get(id) else {
                return Err(AnswerError::NotFound { id: id.to_owned() });
            };
            if question.tx.borrow().is_some() {
                return Err(AnswerError::Stale { id: id.to_owned() });
            }
            question.tx.send_replace(Some(answer.to_owned()));
            question.sid.clone()
        };
        // The manager's pending state decides blocking vs injected and
        // performs the injection itself; the watch only delivers the
        // answer text to whoever is blocked on this connection or polling.
        self.manager
            .resolve_pending(&sid, id, answer)
            .await
            .map_err(AnswerError::Session)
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
    /// answered, then the connection closes. Anything sent after the first
    /// line is ignored.
    async fn handle_connection(&self, stream: UnixStream, sid: &str) {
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
        let response = self.handle_line(sid, &line).await;
        let Ok(mut out) = serde_json::to_vec(&response) else {
            return;
        };
        out.push(b'\n');
        let _ = writer.write_all(&out).await;
        let _ = writer.shutdown().await;
    }

    async fn handle_line(&self, sid: &str, line: &str) -> Response {
        let Ok(request) = serde_json::from_str::<HelperRequest>(line) else {
            return Response::err(ErrorCode::Invalid, "unparseable request");
        };
        // Attribution: the token names the agent, and it must belong to
        // the session whose socket the call arrived on.
        let agent = match self.manager.resolve_agent_token(&request.token) {
            Some((token_sid, agent)) if token_sid == sid => agent,
            _ => return Response::err(ErrorCode::Denied, "unknown agent token"),
        };
        match request.op.as_str() {
            "ask" => self.op_ask(sid, &agent, request.args).await,
            "notify" => self.op_notify(sid, &agent, request.args).await,
            "send" => self.op_send(sid, request.args).await,
            "agents" => self.op_agents(sid).await,
            "stop" => self.op_stop(sid, &agent, request.args).await,
            "spawn" => self.op_spawn(sid, &agent, request.args).await,
            "wait" => self.op_wait(sid, request.args).await,
            "result" | "tool" | "fetch" => {
                Response::err(ErrorCode::Unsupported, "not yet available")
            }
            other => Response::err(ErrorCode::Unsupported, format!("unknown op {other}")),
        }
    }

    /// Asks the caller's question and blocks the connection for the
    /// answer, up to the question blocking window; a lapsed window detaches
    /// the wait and reports the question id instead.
    async fn op_ask(&self, sid: &str, agent: &str, args: Value) -> Response {
        let args: AskArgs = match parse(args) {
            Ok(args) => args,
            Err(response) => return response,
        };
        let id = format!("q{}", self.next_question.fetch_add(1, Ordering::Relaxed));
        let (tx, mut rx) = watch::channel(None);
        self.questions().insert(
            id.clone(),
            Question {
                sid: sid.to_owned(),
                tx,
            },
        );
        let spec = AskSpec {
            prompt: args.prompt,
            options: args.options,
            multi: args.multi,
            allow_other: args.allow_other,
        };
        let policy_block = match self.manager.ask_question(sid, agent, &id, spec).await {
            Ok(policy_block) => policy_block,
            Err(e) => {
                self.questions().remove(&id);
                return session_err(&e);
            }
        };
        // The policy window is a ceiling: a request may shorten it, never
        // extend it.
        let window = self.window(args.block_s.map_or(policy_block, |b| b.min(policy_block)));
        let answered = match tokio::time::timeout(window, rx.wait_for(Option::is_some)).await {
            Ok(Ok(answer)) => Some(answer.as_deref().unwrap_or_default().to_owned()),
            Ok(Err(_)) => return Response::err(ErrorCode::Internal, "question state dropped"),
            Err(_elapsed) => None,
        };
        if let Some(answer) = answered {
            return Response::answer(&answer);
        }
        match self.manager.detach_pending(sid, &id).await {
            Ok(()) => Response::detached(id),
            // The pending is already gone: an answer raced the window's
            // end (deliver it), or the agent was finished (detach notice;
            // nothing will arrive, and the turn is over anyway).
            Err(_) => match rx.borrow().clone() {
                Some(answer) => Response::answer(&answer),
                None => Response::detached(id),
            },
        }
    }

    async fn op_notify(&self, sid: &str, agent: &str, args: Value) -> Response {
        let args: NotifyArgs = match parse(args) {
            Ok(args) => args,
            Err(response) => return response,
        };
        match self
            .manager
            .notify(sid, agent, &args.level, &args.message)
            .await
        {
            Ok(()) => Response::ok_empty(),
            Err(e) => session_err(&e),
        }
    }

    async fn op_send(&self, sid: &str, args: Value) -> Response {
        let args: SendArgs = match parse(args) {
            Ok(args) => args,
            Err(response) => return response,
        };
        // Reopening a finished session is wire-caller recovery; an agent's
        // own send must not resurrect its session.
        match self
            .manager
            .send(sid, Some(&args.agent), &args.text, false)
            .await
        {
            Ok(()) => Response::ok_empty(),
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

    async fn op_stop(&self, sid: &str, agent: &str, args: Value) -> Response {
        let args: StopArgs = match parse(args) {
            Ok(args) => args,
            Err(response) => return response,
        };
        match self.manager.stop_agent(sid, agent, &args.agent).await {
            Ok(()) => Response::ok_empty(),
            Err(e) => session_err(&e),
        }
    }

    async fn op_spawn(&self, sid: &str, agent: &str, args: Value) -> Response {
        let args: SpawnArgs = match parse(args) {
            Ok(args) => args,
            Err(response) => return response,
        };
        let spec = SpawnSpec {
            engine: args.engine,
            model: args.model,
            effort: args.effort,
            prompt: args.prompt,
        };
        match self.manager.spawn_agent(sid, agent, spec).await {
            Ok(id) => Response::ok(json!({ "agent": id })),
            Err(e) => session_err(&e),
        }
    }

    /// Polls a detached question: the answer when it is (or becomes)
    /// resolved within the timeout, the detach notice again otherwise.
    async fn op_wait(&self, sid: &str, args: Value) -> Response {
        let args: WaitArgs = match parse(args) {
            Ok(args) => args,
            Err(response) => return response,
        };
        let Some(mut rx) = ({
            let questions = self.questions();
            questions
                .get(&args.id)
                .filter(|q| q.sid == sid)
                .map(|q| q.tx.subscribe())
        }) else {
            return Response::err(ErrorCode::NotFound, format!("no question {}", args.id));
        };
        // The question policy window caps how long one wait may hold the
        // connection; an agent that wants longer polls again.
        let ceiling = match self.manager.question_block_s(sid).await {
            Ok(ceiling) => ceiling,
            Err(e) => return session_err(&e),
        };
        let window = self.window(args.timeout_s.map_or(ceiling, |t| t.min(ceiling)));
        match tokio::time::timeout(window, rx.wait_for(Option::is_some)).await {
            Ok(Ok(answer)) => Response::answer(answer.as_deref().unwrap_or_default()),
            Ok(Err(_)) => Response::err(ErrorCode::Internal, "question state dropped"),
            Err(_elapsed) => Response::detached(args.id),
        }
    }

    /// The real duration of a blocking window given in policy seconds.
    fn window(&self, block_s: u64) -> Duration {
        self.config
            .block_unit
            .saturating_mul(u32::try_from(block_s).unwrap_or(u32::MAX))
    }

    fn questions(&self) -> MutexGuard<'_, HashMap<String, Question>> {
        self.questions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn listeners(&self) -> MutexGuard<'_, HashMap<String, Listener>> {
        self.listeners
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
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
    #[serde(skip_serializing_if = "Option::is_none")]
    detached: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<WireError>,
}

impl Response {
    fn ok(data: Value) -> Self {
        Self {
            ok: true,
            data: Some(data),
            detached: None,
            error: None,
        }
    }

    fn ok_empty() -> Self {
        Self {
            ok: true,
            data: None,
            detached: None,
            error: None,
        }
    }

    fn answer(answer: &str) -> Self {
        Self::ok(json!({ "answer": answer }))
    }

    /// The detach notice: the blocking window lapsed and the id can be
    /// polled with `wait`.
    fn detached(id: String) -> Self {
        Self {
            ok: true,
            data: None,
            detached: Some(id),
            error: None,
        }
    }

    fn err(code: ErrorCode, message: impl Into<String>) -> Self {
        Self {
            ok: false,
            data: None,
            detached: None,
            error: Some(WireError {
                code,
                message: message.into(),
            }),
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
    let code = match e {
        SessionError::NotFound { .. }
        | SessionError::AgentNotFound { .. }
        | SessionError::PendingNotFound { .. }
        | SessionError::UnknownEngine { .. } => ErrorCode::NotFound,
        SessionError::NoProfile { .. }
        | SessionError::NoModel { .. }
        | SessionError::DepthExceeded { .. }
        | SessionError::LiveAgentsExceeded { .. }
        | SessionError::TotalSpawnsExceeded { .. }
        | SessionError::NotDescendant { .. } => ErrorCode::Denied,
        SessionError::Killed { .. }
        | SessionError::Finished { .. }
        | SessionError::AgentFinished { .. }
        | SessionError::PendingExists { .. } => ErrorCode::Conflict,
        SessionError::Store(_) | SessionError::Internal { .. } => ErrorCode::Internal,
    };
    Response::err(code, e.to_string())
}

#[derive(Debug, Deserialize)]
struct AskArgs {
    prompt: String,
    #[serde(default)]
    options: Option<Vec<String>>,
    #[serde(default)]
    multi: Option<bool>,
    #[serde(default)]
    allow_other: bool,
    /// Overrides the session's question blocking window, as `ctx ask
    /// --block` does.
    #[serde(default)]
    block_s: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct NotifyArgs {
    #[serde(default = "default_level")]
    level: String,
    message: String,
}

fn default_level() -> String {
    "info".to_owned()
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
    engine: String,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    effort: Option<String>,
    prompt: String,
}

#[derive(Debug, Deserialize)]
struct WaitArgs {
    id: String,
    #[serde(default)]
    timeout_s: Option<u64>,
}
