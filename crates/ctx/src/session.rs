//! The session manager: sessions, their agent trees, turn execution, the
//! session state machine, injection queues, pending waits, and caps.
//!
//! Each session runs as one task owning all of that session's mutable
//! state; manager methods message it and await a reply. Turns execute as
//! processes through the [`ProcessRunner`] seam, and every event the
//! manager produces is appended to the store before it is published to the
//! hub.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use serde_json::Value;
use tokio::sync::{mpsc, oneshot};
use tokio_util::task::TaskTracker;

use crate::engine::Engine;
use crate::server::EventHub;
use crate::store::{SessionMeta, Store, StoreError};
use crate::wire::{SessionCreate, SessionState};

mod runner;
mod task;

pub use runner::{LocalProcessRunner, ProcessError, ProcessRunner, RunningProcess};

use task::{Cmd, SessionSeed};

/// A session-manager failure. Spawn-cap violations are distinct variants
/// so callers relay them precisely.
#[derive(Debug, thiserror::Error)]
pub enum SessionError {
    #[error("session {sid} not found")]
    NotFound { sid: String },
    #[error("session {sid} is killed")]
    Killed { sid: String },
    #[error("no engine {engine}")]
    UnknownEngine { engine: String },
    #[error("no profile mounted for engine {engine}")]
    NoProfile { engine: String },
    #[error("no model for engine {engine}")]
    NoModel { engine: String },
    #[error("agent {agent} not found")]
    AgentNotFound { agent: String },
    #[error("agent {agent} is finished")]
    AgentFinished { agent: String },
    #[error("spawn would exceed max depth {max}")]
    DepthExceeded { max: u32 },
    #[error("spawn would exceed max live agents {max}")]
    LiveAgentsExceeded { max: u32 },
    #[error("spawn would exceed max total spawns {max}")]
    TotalSpawnsExceeded { max: u32 },
    #[error("no pending wait {id}")]
    PendingNotFound { id: String },
    #[error("pending wait {id} already exists")]
    PendingExists { id: String },
    #[error("store failed")]
    Store(#[from] StoreError),
    #[error("session task failed: {detail}")]
    Internal { detail: String },
}

/// Manager-level tuning; per-session behavior comes from each session's
/// caps and policies.
#[derive(Debug, Clone)]
pub struct ManagerConfig {
    /// How long a turn may go without producing output before it is
    /// treated as stalled.
    pub stall_timeout: Duration,
    /// Fallback model per engine when a create or spawn names none.
    pub default_models: HashMap<String, String>,
}

impl Default for ManagerConfig {
    fn default() -> Self {
        Self {
            stall_timeout: Duration::from_secs(300),
            default_models: HashMap::new(),
        }
    }
}

/// What one spawned agent starts from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpawnSpec {
    pub engine: String,
    pub model: Option<String>,
    pub effort: Option<String>,
    pub prompt: String,
}

/// The kinds of wait an agent can have outstanding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PendingKind {
    Question,
    Approval,
    Callback,
}

/// How a pending wait was resolved relative to its blocking window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PendingResolution {
    /// Resolved inside the blocking window; the waiting helper delivers
    /// the answer itself.
    Blocking,
    /// Resolved after detaching; the answer was injected as a message for
    /// the agent's next turn.
    Injected,
}

/// Owns every live session: creates them, routes work to their tasks, and
/// exposes the seams the harness, results, and wire layers drive.
pub struct SessionManager {
    store: Arc<dyn Store>,
    hub: Arc<EventHub>,
    runner: Arc<dyn ProcessRunner>,
    config: ManagerConfig,
    engines: Mutex<HashMap<String, Arc<dyn Engine>>>,
    sessions: Mutex<HashMap<String, mpsc::Sender<Cmd>>>,
    tasks: TaskTracker,
    next_sid: AtomicU64,
}

impl SessionManager {
    /// Builds a manager over a store, a hub, and a process runner.
    pub fn new(
        store: Arc<dyn Store>,
        hub: Arc<EventHub>,
        runner: Arc<dyn ProcessRunner>,
        config: ManagerConfig,
    ) -> Self {
        Self {
            store,
            hub,
            runner,
            config,
            engines: Mutex::new(HashMap::new()),
            sessions: Mutex::new(HashMap::new()),
            tasks: TaskTracker::new(),
            next_sid: AtomicU64::new(1),
        }
    }

    /// Registers an engine adapter under its id.
    pub fn register_engine(&self, engine: Arc<dyn Engine>) {
        let id = engine.id().as_str().to_owned();
        self.engines_lock().insert(id, engine);
    }

    /// Creates a session, starts its root agent, and returns the session
    /// id. Events stream through the hub as the root turn runs.
    ///
    /// # Errors
    ///
    /// Returns an error when the engine is unknown, no profile or model is
    /// named for it, or the store rejects the session.
    pub async fn create_session(&self, spec: SessionCreate) -> Result<String, SessionError> {
        let engine = self.resolve_engine(&spec.engine, &spec)?;
        let model = self.resolve_model(&spec.engine, spec.model.as_deref())?;
        let sid = loop {
            let n = self.next_sid.fetch_add(1, Ordering::Relaxed);
            let sid = format!("s{n}");
            let meta = SessionMeta {
                config: spec.clone(),
                state: SessionState::Created,
                agents: std::collections::BTreeMap::new(),
            };
            let store = Arc::clone(&self.store);
            let candidate = sid.clone();
            match run_store(move || store.create_session(&candidate, &meta)).await {
                Ok(()) => break sid,
                Err(SessionError::Store(StoreError::Exists { .. })) => {}
                Err(e) => return Err(e),
            }
        };
        let (tx, rx) = mpsc::channel(64);
        let seed = SessionSeed {
            sid: sid.clone(),
            config: spec,
            engine,
            model,
            store: Arc::clone(&self.store),
            hub: Arc::clone(&self.hub),
            runner: Arc::clone(&self.runner),
            manager: self.config.clone(),
            commands: rx,
        };
        self.sessions_lock().insert(sid.clone(), tx);
        self.tasks.spawn(task::run(seed));
        Ok(sid)
    }

    /// Queues a user message for an agent (the root agent by default),
    /// delivered at the agent's next turn boundary. Reopens a completed or
    /// failed session.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing session or agent, a finished
    /// non-root agent, or a killed session.
    pub async fn send(
        &self,
        sid: &str,
        agent: Option<&str>,
        text: &str,
    ) -> Result<(), SessionError> {
        self.command(sid, |reply| Cmd::Send {
            agent: agent.map(str::to_owned),
            text: text.to_owned(),
            reply,
        })
        .await
    }

    /// Spawns an agent as a child of `parent` and returns the new agent
    /// id. Caps are checked here; the first turn starts immediately.
    ///
    /// # Errors
    ///
    /// Returns a distinct error per violated spawn cap, and errors for a
    /// missing or finished parent, an unknown engine, or a missing
    /// profile or model.
    pub async fn spawn_agent(
        &self,
        sid: &str,
        parent: &str,
        spec: SpawnSpec,
    ) -> Result<String, SessionError> {
        let engine = {
            let engines = self.engines_lock();
            engines.get(&spec.engine).cloned()
        };
        let model = match &spec.model {
            Some(model) => Some(model.clone()),
            None => self.config.default_models.get(&spec.engine).cloned(),
        };
        self.command(sid, |reply| Cmd::Spawn {
            parent: parent.to_owned(),
            spec,
            engine,
            model,
            reply,
        })
        .await
    }

    /// Kills a session: running turn processes are terminated, live agents
    /// finish as killed, and the session enters its terminal state.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing session.
    pub async fn kill(&self, sid: &str) -> Result<(), SessionError> {
        self.command(sid, |reply| Cmd::Kill { reply }).await
    }

    /// Arms completion: the session completes when the root turn ends,
    /// terminating any live descendants. The typed-results layer calls
    /// this after validating a submitted result.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing or killed session.
    pub async fn arm_completion(
        &self,
        sid: &str,
        structured: Option<Value>,
    ) -> Result<(), SessionError> {
        self.command(sid, |reply| Cmd::Arm { structured, reply })
            .await
    }

    /// Registers an outstanding question, approval, or callback for an
    /// agent, inside its blocking window. The session shows
    /// `waiting_input` while any registered wait remains in its window.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing session or agent or a duplicate id.
    pub async fn register_pending(
        &self,
        sid: &str,
        agent: &str,
        kind: PendingKind,
        id: &str,
    ) -> Result<(), SessionError> {
        self.command(sid, |reply| Cmd::RegisterPending {
            agent: agent.to_owned(),
            kind,
            id: id.to_owned(),
            reply,
        })
        .await
    }

    /// Marks a pending wait's blocking window as lapsed: the helper
    /// detached, and the eventual answer will be injected as a message.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing session or pending id.
    pub async fn detach_pending(&self, sid: &str, id: &str) -> Result<(), SessionError> {
        self.command(sid, |reply| Cmd::DetachPending {
            id: id.to_owned(),
            reply,
        })
        .await
    }

    /// Resolves a pending wait. Inside the blocking window the caller
    /// delivers the answer to the waiting helper itself; after a detach
    /// the answer is injected as a message for the agent's next turn.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing session or pending id.
    pub async fn resolve_pending(
        &self,
        sid: &str,
        id: &str,
        answer: &str,
    ) -> Result<PendingResolution, SessionError> {
        self.command(sid, |reply| Cmd::ResolvePending {
            id: id.to_owned(),
            answer: answer.to_owned(),
            reply,
        })
        .await
    }

    fn resolve_engine(
        &self,
        engine: &str,
        spec: &SessionCreate,
    ) -> Result<Arc<dyn Engine>, SessionError> {
        let resolved = self.engines_lock().get(engine).cloned().ok_or_else(|| {
            SessionError::UnknownEngine {
                engine: engine.to_owned(),
            }
        })?;
        if !spec.profiles.contains_key(engine) {
            return Err(SessionError::NoProfile {
                engine: engine.to_owned(),
            });
        }
        Ok(resolved)
    }

    fn resolve_model(&self, engine: &str, model: Option<&str>) -> Result<String, SessionError> {
        model
            .map(str::to_owned)
            .or_else(|| self.config.default_models.get(engine).cloned())
            .ok_or_else(|| SessionError::NoModel {
                engine: engine.to_owned(),
            })
    }

    async fn command<T>(
        &self,
        sid: &str,
        make: impl FnOnce(oneshot::Sender<Result<T, SessionError>>) -> Cmd,
    ) -> Result<T, SessionError> {
        let tx = self
            .sessions_lock()
            .get(sid)
            .cloned()
            .ok_or_else(|| SessionError::NotFound {
                sid: sid.to_owned(),
            })?;
        let (reply, rx) = oneshot::channel();
        tx.send(make(reply))
            .await
            .map_err(|_| SessionError::Internal {
                detail: "session task is gone".to_owned(),
            })?;
        rx.await.map_err(|_| SessionError::Internal {
            detail: "session task dropped the reply".to_owned(),
        })?
    }

    fn engines_lock(&self) -> MutexGuard<'_, HashMap<String, Arc<dyn Engine>>> {
        self.engines.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn sessions_lock(&self) -> MutexGuard<'_, HashMap<String, mpsc::Sender<Cmd>>> {
        self.sessions.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Runs a blocking store operation off the runtime.
async fn run_store<T, F>(op: F) -> Result<T, SessionError>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, StoreError> + Send + 'static,
{
    match tokio::task::spawn_blocking(op).await {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(e)) => Err(SessionError::Store(e)),
        Err(_) => Err(SessionError::Internal {
            detail: "store task failed".to_owned(),
        }),
    }
}
