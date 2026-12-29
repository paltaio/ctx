//! The session manager: sessions, their agent trees, turn execution, the
//! session state machine, injection queues, pending waits, and caps.
//!
//! Each session runs as one task owning all of that session's mutable
//! state; manager methods message it and await a reply. Turns execute as
//! processes through the [`ProcessRunner`] seam, and every event the
//! manager produces is appended to the store before it is published to the
//! hub.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::future::Future;
use std::io;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::time::Duration;

use serde_json::Value;
use tokio::sync::{mpsc, oneshot, watch};
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;

use crate::bridge::BridgeClients;
use crate::fork::{self, FORK_PREFIX_FILE};
use crate::history::HistoryScope;
use crate::hub::EventHub;
use crate::kits::{self, KitError, ResolvedKit};
use crate::profiles::ShadowMap;
use crate::remote;
use crate::store::{
    AgentMeta, Binding, ChildNotice, EventDetails, ForkAnchor, NativeMeta, PendingTransition,
    QueuedInput, SESSIONS_DIR, SessionMeta, Store, StoreError, StoredNotice, UsageBaseline,
    WORKSPACE_DIR,
};
use ctx_engine::{
    CORE_RESERVED_ENV_KEYS, Engine, ForkPrefix, SteerClass, outdated_pin, reserved_env_union,
};
use ctx_image::cache::FetchError;
use ctx_sandbox::{SandboxError, SandboxRegistry};
use ctx_wire::carry::CarryOutput;
use ctx_wire::egress::{EgressMode, EgressPolicy};
use ctx_wire::waits::Waits;
use ctx_wire::wire::{
    AgentDefinition, AgentFinished, AgentInput, AgentSource, AgentStarted, AgentStatus,
    ApprovalTimeout, ContextBudgetPolicy, Delivery, ErrorCode, Event, EventFrame, ForkInitiator,
    ForkMechanism, ForkWorkspace, KitSurface, Lineage, Log, Policies, QuestionSpec, SessionCreate,
    SessionForked, SessionKit, SessionLineage, SessionState, SessionStateChange, SessionSteerOk,
    SteerCapability, StopCause, ToolSpec, error_chain,
};

#[cfg(test)]
mod claim_tests;
mod input;
mod locks;
mod prologue;
mod reaper;
mod runner;
mod task;
mod transcript;

pub use reaper::{IdleReaper, ReaperConfig};
pub use runner::{
    LocalProcessRunner, OutputLine, ProcessError, ProcessRunner, RunningProcess,
    SandboxProcessRunner, SessionSandboxRunner,
};

use task::{Cmd, EgressInputs, SessionSeed, Start};

/// A session-manager failure. Spawn-cap violations are distinct variants
/// so callers relay them precisely.
#[derive(Debug, thiserror::Error)]
pub enum SessionError {
    #[error("session {sid} not found")]
    NotFound { sid: String },
    #[error("session {sid} is killed")]
    Killed { sid: String },
    #[error("session {sid} is still being created")]
    Creating { sid: String },
    #[error("the caller of session {sid} left before it started")]
    Abandoned { sid: String },
    #[error("the key that owns session {sid} is revoked; fork the session to continue")]
    OwnerRevoked { sid: String },
    #[error("root agent {agent} is finished; a wire session.send reopens the session")]
    RootFinished { agent: String },
    #[error("no engine {engine}")]
    UnknownEngine { engine: String },
    #[error("no kit {name}")]
    KitNotFound { name: String },
    #[error("invalid kit {name}")]
    InvalidKit {
        name: String,
        #[source]
        source: KitError,
    },
    #[error("no profile mounted for engine {engine}")]
    NoProfile { engine: String },
    #[error("session does not use engine {engine}")]
    EngineNotInSession { engine: String },
    #[error("no model for engine {engine}")]
    NoModel { engine: String },
    #[error("invalid engine rebind: {detail}")]
    RebindInvalid { detail: String },
    #[error("invalid prompt: empty")]
    EmptyPrompt,
    #[error("invalid text: it has {size} {unit}; engine {engine} takes at most {limit} here")]
    InputTooLarge {
        engine: String,
        size: u64,
        limit: u64,
        unit: &'static str,
    },
    #[error("invalid agent definition: {detail}")]
    ExtraTooLarge { detail: String },
    #[error("agent {agent} not found")]
    AgentNotFound { agent: String },
    #[error("no agent definition {name}")]
    UnknownDefinition { name: String },
    #[error("spawn names no engine")]
    EngineUnnamed,
    #[error("definition tools cannot be honored: {detail}")]
    ToolsUnsupported { detail: String },
    #[error("invalid agents: {detail}")]
    InvalidAgents { detail: String },
    #[error("agent {agent} is finished")]
    AgentFinished { agent: String },
    #[error("agent {agent} is not a descendant of the caller")]
    NotDescendant { agent: String },
    #[error("agent {agent} is an observe-only native node")]
    ObserveOnly { agent: String },
    #[error("no agent {agent}")]
    UnknownAgent { agent: String },
    #[error("agent {agent} is not you or one of your ancestors")]
    NotAncestor { agent: String },
    #[error("no fork prefix in this session")]
    NoForkPrefix,
    #[error("agent {agent} cannot take a steer: {detail}")]
    NotSteerable { agent: String, detail: String },
    #[error("engine {engine} has no steer path for agent {agent}")]
    SteerUnsupported { engine: String, agent: String },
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
    #[error("invalid policy: {detail}")]
    InvalidPolicy { detail: String },
    #[error("invalid result_schema: {detail}")]
    InvalidSchema { detail: String },
    #[error("invalid {field}: {detail}")]
    InvalidEgress { field: &'static str, detail: String },
    #[error("invalid workspace: {detail}")]
    InvalidWorkspace { detail: String },
    #[error("invalid tools[{index}].name: \"{name}\" is a reserved harness tool name")]
    ReservedToolName { index: usize, name: String },
    #[error("invalid env: {key} is reserved")]
    ReservedEnvKey { key: String },
    #[error("root agent only")]
    RootOnly,
    #[error("agent {agent} does not run under the command guard")]
    NotGuarded { agent: String },
    #[error("agent {agent} does not route native command asks to approvals")]
    NotAsking { agent: String },
    #[error("agent {agent} has no running turn")]
    NoRunningTurn { agent: String },
    #[error("already submitted")]
    ResultSubmitted,
    #[error("result rejected: {detail}")]
    ResultInvalid { detail: String },
    #[error("session {sid} is not orphaned")]
    NotOrphaned { sid: String },
    #[error("session {sid} is not finished")]
    NotFinished { sid: String },
    #[error(
        "session {sid} uses {engine} {version}; this ctx supports {min} and later; \
         fork the session to continue"
    )]
    EngineOutdated {
        sid: String,
        engine: String,
        version: String,
        min: &'static str,
    },
    #[error("engine binary fetch failed")]
    BinaryFetch(#[source] FetchError),
    #[error("store failed")]
    Store(#[from] StoreError),
    #[error("sandbox operation failed")]
    Sandbox(#[from] SandboxError),
    #[error("session task failed: {detail}")]
    Internal { detail: String },
}

impl SessionError {
    /// The wire error code this failure maps onto; the message carries
    /// the readable reason.
    pub fn wire_code(&self) -> ErrorCode {
        match self {
            Self::NotFound { .. }
            | Self::AgentNotFound { .. }
            | Self::UnknownAgent { .. }
            | Self::NoForkPrefix
            | Self::UnknownDefinition { .. }
            | Self::PendingNotFound { .. }
            | Self::UnknownEngine { .. }
            | Self::KitNotFound { .. }
            | Self::Store(StoreError::NotFound { .. }) => ErrorCode::NotFound,
            Self::NoProfile { .. }
            | Self::NoModel { .. }
            | Self::DepthExceeded { .. }
            | Self::LiveAgentsExceeded { .. }
            | Self::TotalSpawnsExceeded { .. }
            | Self::NotDescendant { .. }
            | Self::NotAncestor { .. }
            | Self::RootOnly
            | Self::NotGuarded { .. }
            | Self::NotAsking { .. }
            | Self::NoRunningTurn { .. } => ErrorCode::Denied,
            Self::Killed { .. }
            | Self::Creating { .. }
            | Self::Abandoned { .. }
            | Self::OwnerRevoked { .. }
            | Self::RootFinished { .. }
            | Self::AgentFinished { .. }
            | Self::NotOrphaned { .. }
            | Self::NotFinished { .. }
            | Self::PendingExists { .. } => ErrorCode::Conflict,
            Self::Sandbox(_) => ErrorCode::Sandbox,
            Self::InvalidPolicy { .. }
            | Self::InvalidSchema { .. }
            | Self::InvalidEgress { .. }
            | Self::InvalidWorkspace { .. }
            | Self::ReservedToolName { .. }
            | Self::ReservedEnvKey { .. }
            | Self::InvalidAgents { .. }
            | Self::EngineUnnamed
            | Self::RebindInvalid { .. }
            | Self::EmptyPrompt
            | Self::InputTooLarge { .. }
            | Self::ExtraTooLarge { .. }
            | Self::ObserveOnly { .. }
            | Self::NotSteerable { .. }
            | Self::ToolsUnsupported { .. }
            | Self::ResultInvalid { .. }
            | Self::EngineNotInSession { .. }
            | Self::InvalidKit { .. }
            | Self::Store(StoreError::InvalidName { .. }) => ErrorCode::Invalid,
            Self::SteerUnsupported { .. } | Self::EngineOutdated { .. } => ErrorCode::Unsupported,
            Self::ResultSubmitted => ErrorCode::Stale,
            Self::BinaryFetch(e) => e.wire_code(),
            Self::Store(_) | Self::Internal { .. } => ErrorCode::Internal,
        }
    }
}

/// Refuses a session that profiles an engine whose stored pin the adapter
/// no longer supports, whether or not an agent ever ran on it.
fn check_pins(
    sid: &str,
    meta: &SessionMeta,
    engines: &HashMap<String, Arc<dyn Engine>>,
) -> Result<(), SessionError> {
    for name in meta.config.profiles.keys() {
        if let Some(engine) = engines.get(name)
            && let Some((version, min)) = outdated_pin(engine.as_ref(), &meta.pins)
        {
            return Err(SessionError::EngineOutdated {
                sid: sid.to_owned(),
                engine: name.clone(),
                version: version.to_owned(),
                min,
            });
        }
    }
    Ok(())
}

/// Refuses a session whose owner's key is revoked. The revocation killed
/// every session of the key that could still run, so this holds for one
/// whose kill failed and for a request that was let in before it.
fn check_owner(sid: &str, meta: &SessionMeta, config: &ManagerConfig) -> Result<(), SessionError> {
    if config.revoked_owner(meta.owner.as_deref()).is_some() {
        return Err(SessionError::OwnerRevoked {
            sid: sid.to_owned(),
        });
    }
    Ok(())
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
    /// The real duration of one policy second in rate-limit and capacity
    /// waits. Tests shrink it so waits elapse without real delays.
    pub rate_limit_unit: Duration,
    /// How long a turn may keep running after the context-budget
    /// backstop hands its interrupt to the engine's control channel.
    /// The engine-level interrupt is cooperative; when the grace lapses
    /// the turn process is cancelled outright, so a refused or ignored
    /// interrupt can never leave the turn burning.
    pub interrupt_grace: Duration,
    /// The daemon-wide default egress mode; a session's explicit
    /// `egress.mode` wins, and absent everywhere means allowlist.
    pub egress_mode: Option<EgressMode>,
    /// Allow entries added to every session's egress policy, alongside
    /// the engines' provider domains and each session's own entries.
    pub egress_extra: Vec<String>,
    /// Deny entries applied to every session, unioned with each
    /// session's own `deny` list.
    pub egress_deny: Vec<String>,
    /// The resolved engine-binary pin per engine. Each new session
    /// records, for every engine its profiles name, the pin current
    /// here; recreation mounts the recorded version, never this map.
    pub pins: BTreeMap<String, String>,
    /// Whether the daemon mounts a helpers directory at `/ctx/bin` in
    /// every session sandbox; turn prologues say so when it does.
    pub helpers_mounted: bool,
    /// The daemon state directory, where engine credential profiles
    /// live; the switch carry resolves the target engine's profile
    /// against it for the usable-window query.
    pub state_dir: PathBuf,
    /// The engines running under the experimental command guard
    /// (`dangerous_commands = "guard"`): their turn execs get the guard
    /// directory first on `PATH` and `CTX_GUARD=1`, and only their
    /// agents may report a guard refusal.
    pub guarded_engines: BTreeSet<String>,
    /// The engines running under the ask mode (`dangerous_commands =
    /// "ask"`). An agent on one of them holds the mode from its settings
    /// authoring on: its execs let the engine's command asks reach the
    /// permission hook, and only it may raise a `native_tool` approval.
    pub ask_engines: BTreeSet<String>,
    /// The API keys that own sessions. A session of a revoked one starts
    /// no turn.
    pub keys: Option<Arc<remote::Registry>>,
}

impl ManagerConfig {
    /// The owner, when its key is revoked.
    fn revoked_owner<'a>(&self, owner: Option<&'a str>) -> Option<&'a str> {
        owner.filter(|id| {
            self.keys
                .as_ref()
                .is_some_and(|keys| keys.holds_revoked(id))
        })
    }
}

impl Default for ManagerConfig {
    fn default() -> Self {
        Self {
            stall_timeout: Duration::from_mins(5),
            default_models: HashMap::new(),
            rate_limit_unit: Duration::from_secs(1),
            interrupt_grace: Duration::from_secs(10),
            egress_mode: None,
            egress_extra: Vec::new(),
            egress_deny: Vec::new(),
            pins: ctx_image::cache::resolved_pins(&BTreeMap::new()),
            helpers_mounted: false,
            state_dir: PathBuf::new(),
            guarded_engines: BTreeSet::new(),
            ask_engines: BTreeSet::new(),
            keys: None,
        }
    }
}

/// Makes an engine binary available in the host cache before a session
/// that pins it starts: the create-time seam behind the blocking fetch.
/// Called with the session, engine, and pinned version; fetch progress
/// belongs on the session's event stream.
pub type BinaryEnsurer = Box<
    dyn Fn(&str, &str, &str) -> Pin<Box<dyn Future<Output = Result<(), SessionError>> + Send>>
        + Send
        + Sync,
>;

/// Refreshes a session's live egress enforcement after its policy
/// inputs change: called with the session id by the session task when a
/// profile switch applies. The installed hook must not call back into
/// the session synchronously; it re-reads the composed policy on its
/// own task and swaps it into the serving proxy.
pub type EgressRefresher = Box<dyn Fn(&str) + Send + Sync>;

/// What one spawned agent starts from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpawnSpec {
    /// The child's engine; required only when no named definition
    /// supplies one.
    pub engine: Option<String>,
    pub model: Option<String>,
    pub effort: Option<String>,
    pub prompt: String,
    /// The session agent definition applied as the spawn's defaults.
    pub agent: Option<String>,
}

/// A spawn with its agent definition applied: inline fields have
/// overridden the definition's field-by-field, and the fields only a
/// definition carries ride along for the new agent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ResolvedSpawn {
    pub(crate) engine: String,
    pub(crate) model: Option<String>,
    pub(crate) effort: Option<String>,
    pub(crate) prompt: String,
    /// The applied definition's name, carried on `agent.started` and
    /// the meta agent table.
    pub(crate) definition: Option<String>,
    pub(crate) tools: Option<Vec<String>>,
    pub(crate) max_turns: Option<u32>,
    pub(crate) system_prompt_extra: Option<String>,
}

/// What a fork is provisioned from, after resolution and validation:
/// the parent's meta snapshot and full event log, the resolved
/// conversation boundary, and the fork's effective binding.
pub struct ForkSeed {
    /// The parent session's id.
    pub parent: String,
    /// The parent's meta snapshot, the source of everything the fork
    /// inherits verbatim.
    pub parent_meta: SessionMeta,
    /// The parent's full event log, the render-prefix snapshot's input.
    pub parent_frames: Vec<EventFrame>,
    /// The resolved conversation-boundary anchor in the parent's log,
    /// the native extension included when the boundary carries one.
    pub anchor: ForkAnchor,
    /// The fork request's `seq`, when one was given.
    pub requested_seq: Option<u64>,
    /// The engine the fork starts on.
    pub engine: String,
    /// The model the fork starts on.
    pub model: String,
    /// The fork root's engine-opaque reasoning effort.
    pub effort: Option<String>,
    /// The path the fork takes, decided at fork time.
    pub mechanism: ForkMechanism,
    /// How the fork's workspace starts: fresh or a copy of the parent's.
    pub workspace: ForkWorkspace,
    /// The fork's full profile map: the parent's entries with the
    /// request's merged over.
    pub profiles: BTreeMap<String, String>,
    /// The id of the API key taking the fork, recorded as the fork's
    /// owner; absent for host-authority forks.
    pub owner: Option<String>,
}

/// The files of a fork, prepared store-side off the runtime: its
/// render-prefix snapshot, the workspace clone on `copy`, and - on the
/// native mechanism - the verified transcript prefix planted through the
/// adapter. This can take long, so nothing holds the session meanwhile, and
/// nothing goes to its log or meta. Everything it writes lands under the
/// fork's session directory, so a failure is cleaned by removing that
/// directory.
struct ForkStaging {
    state_dir: PathBuf,
    sid: String,
    meta: SessionMeta,
    adapter: Arc<dyn Engine>,
    parent: String,
    parent_is_fork: bool,
    parent_workspace: PathBuf,
    parent_frames: Vec<EventFrame>,
    anchor: ForkAnchor,
    requested_seq: Option<u64>,
    effort: Option<String>,
    mechanism: ForkMechanism,
    workspace: ForkWorkspace,
}

/// A fork whose files are there and which its log and meta do not show yet.
struct StagedFork {
    staging: ForkStaging,
    /// The planted native id.
    native: Option<String>,
    degradations: Vec<String>,
}

/// A stored fork: its opening events, its meta projection, and the
/// mechanism it took.
type StoredFork = (Vec<EventFrame>, SessionMeta, ForkMechanism);

impl StagedFork {
    /// Writes the fork's opening events, then its meta projection with the
    /// first anchor at the `session.lineage` seq. Only for the holder of the
    /// session's claim.
    fn store(self, store: &dyn Store) -> Result<StoredFork, StoreError> {
        let mut staging = self.staging;
        let (frames, anchor) = staging.append_opening(store, &self.degradations, self.native)?;
        staging.meta.state = SessionState::WaitingInput;
        staging.meta.applied_seq = frames.last().map_or(0, |frame| frame.seq);
        let row = fork_root(anchor, staging.effort);
        let agents = &mut staging.meta.agents;
        agents.insert(task::ROOT_AGENT.to_owned(), row);
        store.write_meta(&staging.sid, &staging.meta)?;
        Ok((frames, staging.meta, staging.mechanism))
    }
}

impl ForkStaging {
    fn run(mut self, store: &dyn Store) -> Result<StagedFork, StoreError> {
        let mut degradations = self.stage_files()?;
        let native = self.stage_native(store, &mut degradations)?;
        Ok(StagedFork {
            staging: self,
            native,
            degradations,
        })
    }

    /// Stages the native truncate-copy: reads exactly the anchored byte
    /// count from the parent's transcript, verifies the anchored digest
    /// over it, and plants the prefix into the fork's engine-state dir
    /// through the adapter, returning the native id the fork resumes.
    /// Any failure to produce the verified prefix on the parent's side
    /// downgrades the mechanism to carry with a degradation message and
    /// never fails the fork; a failure planting the fork's own side
    /// errors.
    fn stage_native(
        &mut self,
        store: &dyn Store,
        degradations: &mut Vec<String>,
    ) -> Result<Option<String>, StoreError> {
        if self.mechanism != ForkMechanism::Native {
            return Ok(None);
        }
        let engine = self.meta.config.engine.clone();
        let prefix = match self.native_prefix(store, &engine) {
            Ok(prefix) => prefix,
            Err(divergence) => {
                degradations.push(format!(
                    "{divergence}; the fork falls back to the carry replay"
                ));
                self.mechanism = ForkMechanism::Carry;
                return Ok(None);
            }
        };
        let dst = store.engine_state_dir(&self.sid, &engine)?;
        let planted = self
            .adapter
            .plant_fork(&prefix, &dst)
            .map_err(|e| StoreError::Io {
                path: dst.join(&prefix.path),
                source: io::Error::other(e),
            })?;
        Ok(Some(planted))
    }

    /// The verified transcript prefix behind the resolved boundary's
    /// native extension, read from the parent's engine-state dir; `Err`
    /// carries the divergence message the fork's opening warn names.
    fn native_prefix(&self, store: &dyn Store, engine: &str) -> Result<ForkPrefix, String> {
        let (Some(native_id), Some(rel), Some(bytes), Some(sha256)) = (
            self.anchor.native_session.as_ref(),
            self.anchor.path.as_ref(),
            self.anchor.bytes,
            self.anchor.sha256.as_ref(),
        ) else {
            return Err("the boundary anchor's native extension is incomplete".to_owned());
        };
        let state_dir = store
            .engine_state_dir(&self.parent, engine)
            .map_err(|e| format!("the parent's engine state is unreachable: {e}"))?;
        let data = fork::verified_prefix(&state_dir, rel, bytes, sha256)
            .map_err(|divergence| format!("native transcript {} {divergence}", rel.display()))?;
        Ok(ForkPrefix {
            native_id: native_id.clone(),
            path: rel.clone(),
            bytes: data,
        })
    }

    /// Appends the fork's opening event sequence - with one warn-level
    /// `log` event per staging degradation, so the caller and every
    /// later attach see a parent-side loss - and returns the frames
    /// with the `session.lineage` seq, where the fork's first anchor is
    /// planted.
    fn append_opening(
        &self,
        store: &dyn Store,
        degradations: &[String],
        native: Option<String>,
    ) -> Result<(Vec<EventFrame>, ForkAnchor), StoreError> {
        let sid = &self.sid;
        let engine = &self.meta.config.engine;
        let model = self.meta.config.model.clone().unwrap_or_default();
        let mut frames = Vec::new();
        frames.push(store.append_event(
            sid,
            &Event::SessionState(SessionStateChange {
                state: SessionState::Created,
                stop_cause: None,
                reason: Some("session forked".to_owned()),
            }),
        )?);
        let lineage_frame = store.append_event(
            sid,
            &Event::SessionLineage(SessionLineage {
                parent: self.parent.clone(),
                seq: self.anchor.seq,
                requested_seq: self.requested_seq,
                initiator: ForkInitiator::Operator,
                mechanism: self.mechanism,
                engine: engine.clone(),
                model: model.clone(),
            }),
        )?;
        let anchor = self.opening_anchor(lineage_frame.seq, native);
        frames.push(lineage_frame);
        if let Some(kit) = &self.meta.kit {
            frames.push(store.append_event(
                sid,
                &Event::SessionKit(SessionKit {
                    name: kit.name.clone(),
                    kit: KitSurface::from(kit),
                }),
            )?);
        }
        for message in degradations {
            frames.push(store.append_event(
                sid,
                &Event::Log(Log {
                    level: "warn".to_owned(),
                    message: message.clone(),
                }),
            )?);
        }
        frames.push(store.append_record(
            sid,
            &Event::AgentStarted(AgentStarted {
                agent_id: task::ROOT_AGENT.to_owned(),
                parent_id: None,
                engine: engine.clone(),
                source: AgentSource::Ctx,
                model: Some(model),
                effort: self.effort.clone(),
                name: None,
                depth: 0,
                definition: None,
                phase_index: None,
                phase_title: None,
            }),
            EventDetails {
                fork_anchor: Some(anchor.clone()),
                ..EventDetails::default()
            },
        )?);
        frames.push(store.append_event(
            sid,
            &Event::SessionState(SessionStateChange {
                state: SessionState::WaitingInput,
                stop_cause: None,
                reason: Some("fork awaits its first message".to_owned()),
            }),
        )?);
        Ok((frames, anchor))
    }

    fn opening_anchor(&self, seq: u64, native_session: Option<String>) -> ForkAnchor {
        let mut anchor = ForkAnchor {
            seq,
            engine: self.meta.config.engine.clone(),
            model: self.meta.config.model.clone().unwrap_or_default(),
            native_session,
            path: None,
            bytes: None,
            sha256: None,
            usage_baseline: None,
        };
        if anchor.native_session.is_some() {
            anchor.path.clone_from(&self.anchor.path);
            anchor.bytes = self.anchor.bytes;
            anchor.sha256.clone_from(&self.anchor.sha256);
            anchor
                .usage_baseline
                .clone_from(&self.anchor.usage_baseline);
        }
        anchor
    }

    /// Writes the render-prefix snapshot and, on `copy`, clones the
    /// parent's workspace, returning one message per parent-side
    /// degradation for the opening event sequence.
    fn stage_files(&self) -> Result<Vec<String>, StoreError> {
        let io_err = |path: &Path, source: io::Error| StoreError::Io {
            path: path.to_owned(),
            source,
        };
        let session_dir = self.state_dir.join(SESSIONS_DIR).join(&self.sid);
        let parent_snapshot = self.parent_is_fork.then(|| {
            self.state_dir
                .join(SESSIONS_DIR)
                .join(&self.parent)
                .join(FORK_PREFIX_FILE)
        });
        let snapshot = session_dir.join(FORK_PREFIX_FILE);
        let mut degradations = Vec::new();
        if fork::write_prefix_snapshot(
            parent_snapshot.as_deref(),
            &self.parent_frames,
            self.anchor.seq,
            &snapshot,
        )
        .map_err(|e| io_err(&snapshot, e))?
        {
            degradations.push(
                "parent fork-prefix snapshot unreadable; the inherited history is truncated \
                 to the fork's own slice"
                    .to_owned(),
            );
        }
        if self.workspace == ForkWorkspace::Copy {
            let dst = session_dir.join(WORKSPACE_DIR);
            if fork::clone_workspace(&self.parent_workspace, &dst).map_err(|e| io_err(&dst, e))? {
                degradations.push(
                    "parent workspace unreadable; the workspace copy degraded to fresh".to_owned(),
                );
            }
        }
        Ok(degradations)
    }
}

// The planted transcript includes the inherited history and its usage totals.
fn fork_root(anchor: ForkAnchor, effort: Option<String>) -> AgentMeta {
    let mut row = AgentMeta {
        engine: anchor.engine.clone(),
        model: anchor.model.clone(),
        effort,
        ..AgentMeta::default()
    };
    if let Some(session) = &anchor.native_session {
        row.engine_sessions
            .insert(anchor.engine.clone(), session.clone());
        row.engine_marks.insert(anchor.engine.clone(), anchor.seq);
        if let Some(totals) = &anchor.usage_baseline {
            row.usage_baselines.insert(
                anchor.engine.clone(),
                UsageBaseline {
                    session: session.clone(),
                    totals: totals.clone(),
                },
            );
        }
    }
    row.anchors.push(anchor);
    row
}

pub use ctx_engine::AGENT_TOKEN_ENV;

/// What one ask asks, minus its id and asker: the validated form.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AskSpec {
    pub questions: Vec<QuestionSpec>,
}

/// One agent's row in an agents listing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentInfo {
    pub id: String,
    pub engine: String,
    pub model: String,
    /// `running` or `idle` while live, the finished status otherwise.
    pub state: String,
    pub parent: Option<String>,
}

/// Opaque per-agent tokens: minted when an agent starts, carried in the
/// agent's exec env as [`AGENT_TOKEN_ENV`], and resolved by the harness to
/// attribute helper calls.
#[derive(Debug, Default)]
pub(crate) struct AgentTokens {
    map: Mutex<HashMap<String, (String, String)>>,
}

impl AgentTokens {
    /// Mints and registers a fresh token for one agent.
    pub(crate) fn mint(&self, sid: &str, agent: &str) -> String {
        use std::fmt::Write as _;

        let mut bytes = [0u8; 16];
        getrandom::fill(&mut bytes).expect("the OS randomness source should be available");
        let mut token = String::with_capacity(32);
        for b in bytes {
            let _ = write!(token, "{b:02x}");
        }
        self.lock()
            .insert(token.clone(), (sid.to_owned(), agent.to_owned()));
        token
    }

    fn resolve(&self, token: &str) -> Option<(String, String)> {
        self.lock().get(token).cloned()
    }

    /// Drops an agent's token, so it no longer authenticates.
    pub(crate) fn remove(&self, sid: &str, agent: &str) {
        self.lock()
            .retain(|_, owner| !(owner.0 == sid && owner.1 == agent));
    }

    fn find(&self, sid: &str, agent: &str) -> Option<String> {
        self.lock()
            .iter()
            .find(|(_, owner)| owner.0 == sid && owner.1 == agent)
            .map(|(token, _)| token.clone())
    }

    fn lock(&self) -> MutexGuard<'_, HashMap<String, (String, String)>> {
        self.map.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The kinds of wait an agent can have outstanding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PendingKind {
    Question,
    Approval,
    Callback,
}

/// How an agent join starts against the target's current state.
#[derive(Debug)]
pub enum AgentJoin {
    /// The child is already terminal; the payload is its stored terminal
    /// notice.
    Ready(String),
    /// The child is live; the receiver resolves with the terminal notice
    /// when the child reaches a terminal state.
    Pending(oneshot::Receiver<String>),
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

/// The reason on the killed transition of a kill that names none.
pub const KILLED_BY_CALLER: &str = "killed by caller";

/// What holds a session in the manager. A session that is only stored has
/// no slot.
enum Slot {
    /// The session's task, which answers its commands.
    Task(mpsc::Sender<Cmd>),
    /// A create or a fork has stored the session and not started its task.
    /// It drops the counterpart when it is over, however it ends.
    Creating(Weak<()>),
    /// A [`SessionClaim`]. The channel closes when the claim ends.
    Claimed(watch::Receiver<()>),
}

impl Slot {
    /// Whether what holds the session still exists. A task can end by
    /// itself, and a create can be dropped, without clearing the slot.
    fn holds(&self) -> bool {
        match self {
            Self::Task(task) => !task.is_closed(),
            Self::Creating(creating) => creating.strong_count() > 0,
            Self::Claimed(_) => true,
        }
    }
}

type Slots = Mutex<HashMap<String, Slot>>;

/// The task that runs the session, if one does.
fn task_of<'a>(slots: &'a HashMap<String, Slot>, sid: &str) -> Option<&'a mpsc::Sender<Cmd>> {
    match slots.get(sid) {
        Some(slot @ Slot::Task(task)) if slot.holds() => Some(task),
        _ => None,
    }
}

fn lock_slots(slots: &Slots) -> MutexGuard<'_, HashMap<String, Slot>> {
    slots.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The sole hold on a session that no task runs. Whoever reads such a
/// session's stored state to act on it holds the claim from the read to the
/// end of the act: an adoption and a create up to the insertion of the
/// task, a kill up to its stored `killed`, a deletion up to the removal of
/// the directory. Every other operation on the session waits for the claim
/// to end and then acts on what it left.
pub struct SessionClaim {
    slots: Arc<Slots>,
    sid: String,
    /// What the session was taken from, a create or fork under way or a
    /// task. It gets the session back when the claim ends without having
    /// ended that.
    from: Option<Slot>,
    /// The other end of the slot's channel. It closes as the claim drops,
    /// which wakes whoever waits for that.
    held: watch::Sender<()>,
}

impl SessionClaim {
    /// Hands the session to a task. The claim ends in the same step.
    fn start(self, task: mpsc::Sender<Cmd>) {
        self.release(Some(Slot::Task(task)));
    }

    /// Puts `next` where this claim is. A slot that holds anything else,
    /// a later claim included, stays as it is.
    fn release(&self, next: Option<Slot>) {
        let mut slots = lock_slots(&self.slots);
        let Some(Slot::Claimed(held)) = slots.get(&self.sid) else {
            return;
        };
        if !held.same_channel(&self.held.subscribe()) {
            return;
        }
        match next {
            Some(next) => slots.insert(self.sid.clone(), next),
            None => slots.remove(&self.sid),
        };
    }

    /// Whether a create or a fork has the session under way.
    fn creating(&self) -> bool {
        matches!(self.from, Some(Slot::Creating(_)))
    }

    /// Ends the claim, and with it what the session was taken from.
    fn end(mut self) {
        self.from = None;
    }
}

impl Drop for SessionClaim {
    fn drop(&mut self) {
        let from = self.from.take();
        self.release(from);
    }
}

/// Owns every live session: creates them, routes work to their tasks, and
/// exposes the seams the harness, results, and wire layers drive.
pub struct SessionManager {
    store: Arc<dyn Store>,
    hub: Arc<EventHub>,
    runner: Arc<dyn ProcessRunner>,
    config: ManagerConfig,
    engines: Mutex<HashMap<String, Arc<dyn Engine>>>,
    sessions: Arc<Slots>,
    tokens: Arc<AgentTokens>,
    /// The question and approval watches, shared with the harness: its
    /// clocks and the session tasks' engine switches claim outcomes on
    /// the same state.
    waits: Arc<Waits>,
    tasks: TaskTracker,
    next_sid: AtomicU64,
    binaries: Mutex<Option<BinaryEnsurer>>,
    /// Shared with every session task, so a hook installed after tasks
    /// exist still reaches them.
    egress_refresh: Arc<Mutex<Option<EgressRefresher>>>,
    /// The attached bridge-capable client connections per session: the
    /// wire layer records attaches and detaches, and each session task
    /// reads the current target when it authors a prologue.
    bridge: Arc<BridgeClients>,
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
            sessions: Arc::new(Mutex::new(HashMap::new())),
            tokens: Arc::new(AgentTokens::default()),
            waits: Arc::new(Waits::default()),
            tasks: TaskTracker::new(),
            next_sid: AtomicU64::new(1),
            binaries: Mutex::new(None),
            egress_refresh: Arc::new(Mutex::new(None)),
            bridge: Arc::new(BridgeClients::default()),
        }
    }

    /// The per-session record of attached bridge-capable clients. The
    /// wire layer records attaches and detaches here; bridge calls
    /// route to [`BridgeClients::target`].
    pub fn bridge_clients(&self) -> Arc<BridgeClients> {
        Arc::clone(&self.bridge)
    }

    /// Registers an engine adapter under its id.
    pub fn register_engine(&self, engine: Arc<dyn Engine>) {
        let id = engine.id().as_str().to_owned();
        self.engines_lock().insert(id, engine);
    }

    /// The registered engine adapter with this id.
    pub fn engine(&self, engine: &str) -> Option<Arc<dyn Engine>> {
        self.engines_lock().get(engine).cloned()
    }

    /// The registered engine ids.
    pub fn registered_engines(&self) -> BTreeSet<String> {
        self.engines_lock().keys().cloned().collect()
    }

    /// The shadow entries each named engine's adapter declares; an
    /// unregistered engine is left out.
    pub fn shadow_entries<'a>(&self, engines: impl IntoIterator<Item = &'a String>) -> ShadowMap {
        let adapters = self.engines_lock();
        engines
            .into_iter()
            .filter_map(|name| Some((name.clone(), adapters.get(name)?.shadow_entries())))
            .collect()
    }

    /// The steer capability block for a session able to run the given
    /// engines: one entry per registered engine, mapped from its
    /// adapter's advertisement.
    pub fn steer_capabilities<'a>(
        &self,
        engines: impl IntoIterator<Item = &'a String>,
    ) -> BTreeMap<String, SteerCapability> {
        let adapters = self.engines_lock();
        engines
            .into_iter()
            .filter_map(|name| {
                adapters.get(name).map(|adapter| {
                    let advert = adapter.steer_advert();
                    let capability = SteerCapability {
                        main: advert.main.map(steer_delivery),
                        native: advert.native.map(steer_delivery),
                    };
                    (name.clone(), capability)
                })
            })
            .collect()
    }

    /// Installs the ensurer session creation blocks on for each pinned
    /// engine binary; without one, creation records pins but fetches
    /// nothing.
    pub fn set_binary_ensurer(&self, ensurer: BinaryEnsurer) {
        *self.binaries.lock().unwrap_or_else(PoisonError::into_inner) = Some(ensurer);
    }

    /// Installs the hook that carries a recomputed egress policy into
    /// live enforcement when a session's admissions change; without one
    /// the change still reaches every policy read through
    /// [`SessionManager::egress_policy`].
    pub fn set_egress_refresher(&self, refresher: EgressRefresher) {
        *self
            .egress_refresh
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(refresher);
    }

    /// Creates a session, starts its root agent, and returns the session
    /// id. Events stream through the hub as the root turn runs.
    ///
    /// # Errors
    ///
    /// Returns an error for an empty prompt or one above the engine's
    /// input cap, a definition whose `system_prompt_extra` leaves too
    /// little of its engine's cap, when the engine is unknown, no profile
    /// or model is named for it, or the store rejects the session.
    pub async fn create_session(&self, spec: SessionCreate) -> Result<String, SessionError> {
        self.create_session_owned(spec, None).await
    }

    /// Creates a session recording the given API-key id as its owner in
    /// the meta projection; `None` is a host-authority create with no
    /// owner. Ownership is immutable for the session's life.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`SessionManager::create_session`], and
    /// [`SessionError::Killed`] when a kill, a deletion, or the revocation
    /// of the owner's key ended the session before its task started.
    pub async fn create_session_owned(
        &self,
        spec: SessionCreate,
        owner: Option<String>,
    ) -> Result<String, SessionError> {
        self.create_session_until(spec, owner, &CancellationToken::new())
            .await
    }

    /// Creates a session as [`SessionManager::create_session_owned`] does,
    /// for a caller that can leave: once `left` is cancelled the download
    /// of the engines' binaries stops and the session is recorded as
    /// failed. From the end of the download on the session starts. Run this
    /// to its end: dropped on the way it leaves a session that is stored
    /// and never starts.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`SessionManager::create_session_owned`],
    /// and [`SessionError::Abandoned`] for a caller that left.
    pub async fn create_session_until(
        &self,
        mut spec: SessionCreate,
        owner: Option<String>,
        left: &CancellationToken,
    ) -> Result<String, SessionError> {
        if spec.prompt.is_empty() {
            return Err(SessionError::EmptyPrompt);
        }
        validate_policies(&spec)?;
        spec.effort = task::stated_effort(spec.effort);
        // The resolved output policy is stored with the session: a stored
        // config without one reads as `none`.
        spec.policies
            .get_or_insert_with(Policies::default)
            .carry_output
            .get_or_insert(CarryOutput::FailedTail);
        self.validate_agents(&spec)?;
        // A schema that cannot compile would reject every submit with an
        // error the agent cannot fix; refuse it while the caller can.
        if let Some(schema) = &spec.result_schema
            && let Err(e) = jsonschema::draft202012::new(schema)
        {
            return Err(SessionError::InvalidSchema {
                detail: e.to_string(),
            });
        }
        validate_egress(&spec)?;
        self.validate_env(&spec)?;
        if let Some(workspace) = &spec.workspace {
            check_workspace(workspace).await?;
        }
        let kit = self.resolve_kit(spec.kit.as_deref()).await?;
        let engine = self.resolve_engine(&spec.engine, &spec)?;
        let model = self.resolve_model(&spec.engine, spec.model.as_deref())?;
        input::check_text(engine.as_ref(), None, &spec.prompt)?;
        let engine_name = spec.engine.clone();
        // The pin per profiled engine, resolved once here: every sandbox
        // the session ever creates mounts these versions.
        let pins: BTreeMap<String, String> = spec
            .profiles
            .keys()
            .filter_map(|engine| {
                self.config
                    .pins
                    .get(engine)
                    .map(|version| (engine.clone(), version.clone()))
            })
            .collect();
        let (sid, _creating) = self
            .mint_session(&SessionMeta {
                config: spec.clone(),
                state: SessionState::Created,
                applied_seq: 0,
                stop_cause: None,
                agents: BTreeMap::new(),
                pins: pins.clone(),
                kit: kit.clone(),
                owner: owner.clone(),
                lineage: None,
                ending: None,
            })
            .await?;
        // The pinned binaries must be in the host cache before the root
        // turn can provision a sandbox; creation blocks on the fetch,
        // with progress on the session's stream.
        let ensured = tokio::select! {
            biased;
            () = left.cancelled() => Err(SessionError::Abandoned { sid: sid.clone() }),
            ensured = self.ensure_binaries(&sid, &pins) => ensured,
        };
        let claim = self.finish_creation(&sid, owner.as_deref()).await?;
        if let Err(e) = ensured {
            self.fail_created(claim, &spec, &pins, kit, owner, &e).await;
            return Err(e);
        }
        let profile_engines = self.profile_engines(spec.profiles.keys());
        let (tx, rx) = mpsc::channel(64);
        let seed = SessionSeed {
            sid: sid.clone(),
            start: Start::Fresh {
                config: spec,
                engine,
                model,
                pins,
                kit,
                owner,
            },
            profile_engines,
            store: Arc::clone(&self.store),
            hub: Arc::clone(&self.hub),
            runner: Arc::clone(&self.runner),
            manager: self.config.clone(),
            tokens: Arc::clone(&self.tokens),
            waits: Arc::clone(&self.waits),
            egress_refresh: Arc::clone(&self.egress_refresh),
            bridge: Arc::clone(&self.bridge),
            commands: rx,
        };
        claim.start(tx);
        self.tasks.spawn(task::run(seed));
        tracing::info!(sid, engine = engine_name, "session task started");
        Ok(sid)
    }

    /// Provisions a fork: a new session inheriting the parent's meta
    /// snapshot verbatim, its opening events on a fresh log, its first
    /// fork anchor at the `session.lineage` seq, its render-prefix
    /// snapshot, its workspace per the requested mode, and - on the
    /// native mechanism - the verified transcript prefix planted into
    /// its engine-state dir - then spawns its task resting at
    /// `waiting_input` with no sandbox. The parent's log records one
    /// `session.forked` event, appended store-side so it lands against
    /// idle, suspended, live mid-turn, orphaned, and finished parents
    /// alike without touching the parent's task or sandbox. Cap and
    /// budget counters start fresh. Returns the fork's sid with the
    /// mechanism it actually took: a native fork whose anchored prefix
    /// cannot be verified degrades to carry during staging. A parent with
    /// an outdated engine is carried whatever the seed says, onto the
    /// version pinned here now. Run this to its end: dropped on the way it
    /// leaves a session that is stored and never starts.
    ///
    /// # Errors
    ///
    /// Returns an error when the effective engine is not registered or
    /// host-side staging fails; a staging failure removes the fork's
    /// directory, leaving no partial session behind. Returns
    /// [`SessionError::Killed`] when a kill, a deletion, or the revocation
    /// of the owner's key ended the fork before its task started.
    pub async fn fork_session(
        &self,
        seed: ForkSeed,
    ) -> Result<(String, ForkMechanism), SessionError> {
        let ForkSeed {
            parent,
            parent_meta,
            parent_frames,
            anchor,
            requested_seq,
            engine,
            model,
            effort,
            mut mechanism,
            workspace,
            profiles,
            owner,
        } = seed;
        let effort = task::stated_effort(effort);
        let boundary = anchor.seq;
        let adapter = self
            .engine(&engine)
            .ok_or_else(|| SessionError::UnknownEngine {
                engine: engine.clone(),
            })?;
        let mut config = parent_meta.config.clone();
        config.engine.clone_from(&engine);
        config.model = Some(model.clone());
        config.effort.clone_from(&effort);
        config.profiles = profiles;
        // The fork always owns its workspace directory; a parent's
        // external workspace is cloned, never mounted.
        config.workspace = None;
        // The parent's pins carry over, except that a profiled engine with
        // no pin or an unsupported one pins the version current here, as a
        // create would.
        let mut pins = parent_meta.pins.clone();
        for name in config.profiles.keys() {
            let outdated = self
                .engine(name)
                .is_some_and(|engine| outdated_pin(engine.as_ref(), &pins).is_some());
            if (outdated || !pins.contains_key(name))
                && let Some(version) = self.config.pins.get(name)
            {
                pins.insert(name.clone(), version.clone());
                // The new version may not read what the old one wrote. An
                // engine the parent never profiled wrote nothing.
                if outdated && parent_meta.config.profiles.contains_key(name) {
                    mechanism = ForkMechanism::Carry;
                }
            }
        }
        let meta = SessionMeta {
            config,
            state: SessionState::Created,
            applied_seq: 0,
            stop_cause: None,
            agents: BTreeMap::new(),
            pins,
            kit: parent_meta.kit.clone(),
            owner: owner.clone(),
            lineage: Some(Lineage {
                parent: parent.clone(),
                seq: boundary,
                initiator: ForkInitiator::Operator,
            }),
            ending: None,
        };
        let (sid, _creating) = self.mint_session(&meta).await?;
        let staged = {
            let store = Arc::clone(&self.store);
            let state_dir = self.config.state_dir.clone();
            let parent_workspace = parent_meta.config.workspace.clone().map_or_else(
                || {
                    state_dir
                        .join(SESSIONS_DIR)
                        .join(&parent)
                        .join(WORKSPACE_DIR)
                },
                PathBuf::from,
            );
            let staging = ForkStaging {
                state_dir,
                sid: sid.clone(),
                meta,
                adapter: Arc::clone(&adapter),
                parent: parent.clone(),
                parent_is_fork: parent_meta.lineage.is_some(),
                parent_workspace,
                parent_frames,
                anchor,
                requested_seq,
                effort,
                mechanism,
                workspace,
            };
            run_store(move || staging.run(store.as_ref())).await
        };
        let (claim, (frames, meta, mechanism)) =
            self.commit_fork(&sid, owner.as_deref(), staged).await?;
        for frame in &frames {
            self.hub.publish(frame);
        }
        self.spawn_fork_task(claim, meta, adapter);
        self.record_forked(&parent, &sid, boundary).await;
        tracing::info!(sid, parent, ?mechanism, "session forked");
        Ok((sid, mechanism))
    }

    /// Stores a staged fork, log and meta, unless something ended it first,
    /// and returns the claim to start its task under. One claim covers all
    /// of that, so nothing of the fork lands behind the end of a kill. A
    /// staging or a write that failed removes the fork under it.
    async fn commit_fork(
        &self,
        sid: &str,
        owner: Option<&str>,
        staged: Result<StagedFork, SessionError>,
    ) -> Result<(SessionClaim, StoredFork), SessionError> {
        let claim = match self.finish_creation(sid, owner).await {
            Ok(claim) => claim,
            Err(e) => {
                self.sweep_deleted_fork(sid).await;
                return Err(e);
            }
        };
        let store = Arc::clone(&self.store);
        run_store(move || {
            let store = store.as_ref();
            let stored = staged.and_then(|staged| Ok(staged.store(store)?));
            Ok(match stored {
                Ok(stored) => Ok((claim, stored)),
                Err(e) => {
                    remove_fork(store, &claim.sid);
                    claim.end();
                    Err(e)
                }
            })
        })
        .await?
    }

    /// Spawns a staged fork's session task from its projected meta, the
    /// idle-reap recreation shape: the task rests at `waiting_input`
    /// and its sandbox is created lazily at its first turn.
    fn spawn_fork_task(&self, claim: SessionClaim, meta: SessionMeta, adapter: Arc<dyn Engine>) {
        let profile_engines = self.profile_engines(meta.config.profiles.keys());
        let engines = HashMap::from([(meta.config.engine.clone(), adapter)]);
        let (tx, rx) = mpsc::channel(64);
        let task_seed = SessionSeed {
            sid: claim.sid.clone(),
            start: Start::Adopt {
                meta,
                engines,
                raw_turns: 0,
                profiles: BTreeMap::new(),
            },
            profile_engines,
            store: Arc::clone(&self.store),
            hub: Arc::clone(&self.hub),
            runner: Arc::clone(&self.runner),
            manager: self.config.clone(),
            tokens: Arc::clone(&self.tokens),
            waits: Arc::clone(&self.waits),
            egress_refresh: Arc::clone(&self.egress_refresh),
            bridge: Arc::clone(&self.bridge),
            commands: rx,
        };
        claim.start(tx);
        self.tasks.spawn(task::run(task_seed));
    }

    /// Appends the parent's `session.forked` record. Informational and
    /// best-effort: it drives no state transition, and a fully
    /// provisioned fork is not failed over it.
    async fn record_forked(&self, parent: &str, sid: &str, boundary: u64) {
        let forked = Event::SessionForked(SessionForked {
            session: sid.to_owned(),
            seq: boundary,
            initiator: ForkInitiator::Operator,
        });
        let appended = {
            let store = Arc::clone(&self.store);
            let parent = parent.to_owned();
            run_store(move || store.append_event(&parent, &forked)).await
        };
        match appended {
            Ok(frame) => self.hub.publish(&frame),
            Err(e) => {
                tracing::warn!(sid, parent, error = %e, "session.forked not recorded on the parent");
            }
        }
    }

    /// Mints the next free session id and materializes its directory
    /// layout with the given meta, retrying past ids the store already
    /// holds. The session is under creation from before it can be listed
    /// until the caller drops the returned handle.
    async fn mint_session(&self, meta: &SessionMeta) -> Result<(String, Arc<()>), SessionError> {
        let creating = Arc::new(());
        let config = &meta.config;
        let shadow = self.shadow_entries(config.profiles.keys().chain([&config.engine]));
        loop {
            let n = self.next_sid.fetch_add(1, Ordering::Relaxed);
            let sid = format!("s{n}");
            let store = Arc::clone(&self.store);
            let candidate = sid.clone();
            let meta = meta.clone();
            let shadow = shadow.clone();
            let slots = Arc::clone(&self.sessions);
            let slot = Slot::Creating(Arc::downgrade(&creating));
            let minted = run_store(move || {
                let taken = || StoreError::Exists {
                    sid: candidate.clone(),
                };
                // A stored session's requests must not find it under
                // creation, so its id is passed over before the slot is
                // taken.
                if store.read_meta(&candidate).is_ok() {
                    return Err(taken());
                }
                {
                    let mut slots = lock_slots(&slots);
                    if slots.contains_key(&candidate) {
                        return Err(taken());
                    }
                    slots.insert(candidate.clone(), slot);
                }
                store
                    .create_session(&candidate, &meta, &shadow)
                    .inspect_err(|_| {
                        lock_slots(&slots).remove(&candidate);
                    })
            });
            match minted.await {
                Ok(()) => break Ok((sid, creating)),
                Err(SessionError::Store(StoreError::Exists { .. })) => {}
                Err(e) => break Err(e),
            }
        }
    }

    /// The claim under which a create or a fork starts its task, unless
    /// something ended the session first. A session whose owner's key was
    /// revoked is killed here: it can have been stored after the revocation
    /// listed the key's sessions.
    async fn finish_creation(
        &self,
        sid: &str,
        owner: Option<&str>,
    ) -> Result<SessionClaim, SessionError> {
        let killed = || SessionError::Killed {
            sid: sid.to_owned(),
        };
        // A kill and a deletion leave the session without a creation.
        let claim = self.claim(sid).await.filter(SessionClaim::creating);
        let claim = claim.ok_or_else(killed)?;
        if let Some(key) = self.config.revoked_owner(owner) {
            self.kill_claimed(claim, &remote::revocation_reason(key))
                .await?;
            return Err(killed());
        }
        Ok(claim)
    }

    /// Takes a session that no task runs, once no other claim holds it;
    /// `None` when a task runs it. A session under creation is taken too.
    async fn claim(&self, sid: &str) -> Option<SessionClaim> {
        self.unclaimed(sid, |slots| match task_of(slots, sid) {
            Some(_) => None,
            None => Some(self.take(slots, sid)),
        })
        .await
    }

    /// Puts a new claim into the session's slot. Only for a slot that
    /// [`Self::unclaimed`] found to be free of one.
    fn take(&self, slots: &mut HashMap<String, Slot>, sid: &str) -> SessionClaim {
        let (held, ended) = watch::channel(());
        let from = slots.insert(sid.to_owned(), Slot::Claimed(ended));
        SessionClaim {
            slots: Arc::clone(&self.sessions),
            sid: sid.to_owned(),
            from: from.filter(Slot::holds),
            held,
        }
    }

    /// Runs `look` on the slots once no claim holds the session.
    async fn unclaimed<T>(
        &self,
        sid: &str,
        look: impl FnOnce(&mut HashMap<String, Slot>) -> T,
    ) -> T {
        loop {
            let mut ended = {
                let mut slots = self.sessions_lock();
                match slots.get(sid) {
                    Some(Slot::Claimed(ended)) => ended.clone(),
                    _ => return look(&mut slots),
                }
            };
            // The claim sends nothing: this returns as it drops.
            let _ = ended.changed().await;
        }
    }

    /// Stores the end of a session no task runs. Returns whether this call
    /// killed it, as opposed to finding it killed.
    async fn kill_claimed(&self, claim: SessionClaim, reason: &str) -> Result<bool, SessionError> {
        let store = Arc::clone(&self.store);
        let hub = Arc::clone(&self.hub);
        let reason = reason.to_owned();
        // The claim goes along, so it outlives a caller that stops waiting.
        run_store(move || {
            let (killed, _) = store_kill(store.as_ref(), &hub, &claim.sid, &reason)?;
            claim.end();
            Ok(killed)
        })
        .await
    }

    /// Removes what the staging of a fork wrote after the fork was deleted.
    /// One that is still stored stays.
    async fn sweep_deleted_fork(&self, sid: &str) {
        let store = Arc::clone(&self.store);
        let owned = sid.to_owned();
        let dir = self.config.state_dir.join(SESSIONS_DIR).join(sid);
        let swept = run_store(move || {
            if store.read_meta(&owned).is_err() && dir.is_dir() {
                remove_fork(store.as_ref(), &owned);
            }
            Ok(())
        });
        if let Err(e) = swept.await {
            tracing::warn!(sid, error = %e, "deleted fork not swept");
        }
    }

    /// Resolves the named kit's manifest for a create; `None` when the
    /// spec names none. An unknown kit fails `not_found`; a manifest
    /// that cannot be parsed or validated fails the create.
    async fn resolve_kit(&self, name: Option<&str>) -> Result<Option<ResolvedKit>, SessionError> {
        let Some(name) = name else {
            return Ok(None);
        };
        let state_dir = self.config.state_dir.clone();
        let owned = name.to_owned();
        let registered = self.registered_engines();
        let resolved =
            tokio::task::spawn_blocking(move || kits::resolve(&state_dir, &owned, &registered))
                .await
                .map_err(|_| SessionError::Internal {
                    detail: "kit resolution task failed".to_owned(),
                })?;
        match resolved {
            Ok(kit) => Ok(Some(kit)),
            Err(KitError::NotFound { name }) => Err(SessionError::KitNotFound { name }),
            Err(e) => Err(SessionError::InvalidKit {
                name: name.to_owned(),
                source: e,
            }),
        }
    }

    /// Blocks until every pinned binary is in the host cache, through
    /// the installed ensurer; a no-op without one.
    async fn ensure_binaries(
        &self,
        sid: &str,
        pins: &BTreeMap<String, String>,
    ) -> Result<(), SessionError> {
        for (engine, version) in pins {
            let ensure = {
                let binaries = self.binaries.lock().unwrap_or_else(PoisonError::into_inner);
                binaries.as_ref().map(|e| e(sid, engine, version))
            };
            if let Some(ensure) = ensure {
                ensure.await?;
            }
        }
        Ok(())
    }

    /// Fails a just-created, task-less session whose engine binaries
    /// could not be fetched, so the stored record reflects the failed
    /// create; a later `session.send` reopens and retries it.
    async fn fail_created(
        &self,
        claim: SessionClaim,
        spec: &SessionCreate,
        pins: &BTreeMap<String, String>,
        kit: Option<ResolvedKit>,
        owner: Option<String>,
        error: &SessionError,
    ) {
        let event = Event::SessionState(SessionStateChange {
            state: SessionState::Failed,
            stop_cause: Some(StopCause::Error),
            reason: Some(error_chain(error)),
        });
        let mut meta = SessionMeta {
            config: spec.clone(),
            state: SessionState::Failed,
            applied_seq: 0,
            stop_cause: Some(StopCause::Error),
            agents: BTreeMap::new(),
            pins: pins.clone(),
            kit,
            owner,
            lineage: None,
            ending: None,
        };
        let store = Arc::clone(&self.store);
        let sid = claim.sid.clone();
        let recorded = run_store(move || {
            let recorded = store.append_event(&claim.sid, &event).and_then(|frame| {
                meta.applied_seq = frame.seq;
                store.write_meta(&claim.sid, &meta)?;
                Ok(frame)
            });
            claim.end();
            recorded
        })
        .await;
        match recorded {
            Ok(frame) => self.hub.publish(&frame),
            Err(e) => tracing::warn!(sid, error = %e, "failed create could not be recorded"),
        }
    }

    /// Picks a stored session back up after the process that ran it is
    /// gone: rebuilds its task from `meta.json`, so sends and resumes
    /// work again. Idempotent for sessions that already have a live task.
    /// A pending retry the meta records is restored unarmed; see
    /// [`Self::arm_retries`]. Returns whether this call created the task.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing or killed session, one
    /// [`Self::check_supported`] refuses, or when an engine its agent
    /// table names is not registered.
    pub async fn adopt_session(&self, sid: &str) -> Result<bool, SessionError> {
        self.check_supported(sid).await?;
        self.spawn_adopted(sid).await
    }

    /// Adopts a stored session as [`Self::adopt_session`] does, one with
    /// an outdated engine too. The task of such a session refuses every
    /// request that could start a turn.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing or killed session, or when an
    /// engine its agent table names is not registered.
    pub async fn adopt_unchecked(&self, sid: &str) -> Result<bool, SessionError> {
        self.spawn_adopted(sid).await
    }

    /// Refuses a stored session that can never run again: one of its
    /// profiled engines is pinned below the adapter's
    /// [`Engine::min_version`], or has a minimum and no pin, or the key
    /// that owns it is revoked.
    ///
    /// # Errors
    ///
    /// Returns [`SessionError::EngineOutdated`] or
    /// [`SessionError::OwnerRevoked`] for such a session, and an error for
    /// a missing one.
    pub async fn check_supported(&self, sid: &str) -> Result<(), SessionError> {
        let store = Arc::clone(&self.store);
        let owned = sid.to_owned();
        let meta = run_store(move || store.read_meta(&owned)).await?;
        check_pins(
            sid,
            &meta,
            &self.profile_engines(meta.config.profiles.keys()),
        )?;
        check_owner(sid, &meta, &self.config)
    }

    /// Arms the retries an adoption restored from `meta.json`: each fires
    /// at its recorded due time, at once when that has passed. Adoption
    /// leaves them unarmed so no retry turn starts before the session's
    /// harness and egress-proxy sockets are bound; call this after
    /// binding them. Retries already armed are left alone.
    ///
    /// # Errors
    ///
    /// Returns an error for a session without a live task, or one
    /// [`Self::check_supported`] refuses.
    pub async fn arm_retries(&self, sid: &str) -> Result<(), SessionError> {
        self.command(sid, |reply| Cmd::ArmRetries { reply }).await
    }

    /// Rebuilds a stored session's task from `meta.json` and starts it,
    /// returning whether this call did. The claim covers the read and the
    /// start: of two concurrent adopts the second one finds the first one's
    /// task and gets `Ok(false)`, and a kill lands before the read or on
    /// the task.
    async fn spawn_adopted(&self, sid: &str) -> Result<bool, SessionError> {
        let Some(claim) = self.claim(sid).await else {
            return Ok(false);
        };
        if claim.creating() {
            return Err(SessionError::Creating {
                sid: sid.to_owned(),
            });
        }
        let (claim, meta, _) = self.reconcile_claimed(claim, false).await?;
        if meta.state == SessionState::Killed {
            return Err(SessionError::Killed {
                sid: sid.to_owned(),
            });
        }
        let store = Arc::clone(&self.store);
        let owned = sid.to_owned();
        let (meta, raw_turns, profiles) = run_store(move || {
            let mut meta = meta;
            let raw_turns = store.raw_turn_count(&owned)?;
            let read = || restore_logged_state(store.as_ref(), &owned);
            let history = match read() {
                Err(StoreError::Io { .. }) => read()?,
                other => other?,
            };
            for (id, notice) in history.notices {
                if let Some(row) = meta.agents.get_mut(&id)
                    && row.status.is_some()
                    && row.native.is_none()
                    && row.notice.is_none()
                {
                    row.notice = Some(StoredNotice::Delivered(notice));
                }
            }
            Ok((meta, raw_turns, history.profiles))
        })
        .await?;
        let engines = {
            let registered = self.engines_lock();
            let mut engines = HashMap::new();
            for agent in meta.agents.values() {
                let Some(engine) = registered.get(&agent.engine) else {
                    return Err(SessionError::UnknownEngine {
                        engine: agent.engine.clone(),
                    });
                };
                engines.insert(agent.engine.clone(), Arc::clone(engine));
            }
            engines
        };
        let profile_engines = self.profile_engines(meta.config.profiles.keys());
        let (tx, rx) = mpsc::channel(64);
        let seed = SessionSeed {
            sid: sid.to_owned(),
            start: Start::Adopt {
                meta,
                engines,
                raw_turns,
                profiles,
            },
            profile_engines,
            store: Arc::clone(&self.store),
            hub: Arc::clone(&self.hub),
            runner: Arc::clone(&self.runner),
            manager: self.config.clone(),
            tokens: Arc::clone(&self.tokens),
            waits: Arc::clone(&self.waits),
            egress_refresh: Arc::clone(&self.egress_refresh),
            bridge: Arc::clone(&self.bridge),
            commands: rx,
        };
        claim.start(tx);
        self.tasks.spawn(task::run(seed));
        tracing::info!(sid, "session adopted");
        Ok(true)
    }

    /// Whether a stored session is a task-less orphan awaiting adoption:
    /// no live task owns it and its stored state is `orphaned`. The
    /// orphan-TTL backstop reaps such a session once its window lapses.
    ///
    /// # Errors
    ///
    /// Returns an error when the store cannot be read.
    pub async fn is_orphaned(&self, sid: &str) -> Result<bool, SessionError> {
        Ok(self.resting_state(sid).await? == Some(SessionState::Orphaned))
    }

    /// Whether the session is killed, as the task that runs it says, or as
    /// stored when none does.
    async fn is_killed(&self, sid: &str) -> bool {
        let state = match self.session_state(sid).await {
            Ok(state) => Some(state),
            Err(_) => self.resting_state(sid).await.ok().flatten(),
        };
        state == Some(SessionState::Killed)
    }

    /// The stored state of a session that no task runs, `None` when one
    /// does.
    async fn resting_state(&self, sid: &str) -> Result<Option<SessionState>, SessionError> {
        if self
            .unclaimed(sid, |slots| task_of(slots, sid).is_some())
            .await
        {
            return Ok(None);
        }
        let store = Arc::clone(&self.store);
        let owned = sid.to_owned();
        let meta = run_store(move || store.read_meta(&owned)).await?;
        Ok(Some(meta.state))
    }

    /// The orphan-TTL backstop's claim-and-kill: stores the orphan's end as
    /// `session.kill` does, unless a task runs it. Returns whether it
    /// killed the orphan.
    ///
    /// Adoption and this kill resolve to a single winner. When an
    /// embedder's adopt lands first its task owns the session, so this call
    /// stands down: an embedder whose adopt returned ok never has its
    /// session killed here. When this call wins the claim, a later adopt
    /// reads the killed meta and fails as killed. The container teardown is
    /// the caller's, mirroring how `session.kill` pairs the manager kill
    /// with teardown.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing session or a store that cannot
    /// record the end.
    pub async fn reap_orphan(&self, sid: &str, reason: &str) -> Result<bool, SessionError> {
        match self.claim(sid).await {
            Some(claim) => self.kill_claimed(claim, reason).await,
            None => Ok(false),
        }
    }

    async fn reconcile_claimed(
        &self,
        claim: SessionClaim,
        survivor: bool,
    ) -> Result<(SessionClaim, SessionMeta, bool), SessionError> {
        let store = Arc::clone(&self.store);
        let hub = Arc::clone(&self.hub);
        // The claim must outlive the writes even if the caller stops waiting.
        run_store(move || {
            let mut initial = None;
            let meta = retry_store_io(|| {
                let meta = store.read_checkpoint(&claim.sid)?;
                initial.get_or_insert(meta.state);
                reconcile_lifecycle(store.as_ref(), &hub, &claim.sid, meta, survivor)
            })?;
            let orphaned = survivor
                && meta.state == SessionState::Orphaned
                && initial != Some(SessionState::Orphaned);
            Ok((claim, meta, orphaned))
        })
        .await
    }

    /// Reconciles this deployment's `ctx.session`-labeled containers
    /// (the registry's discovery is scoped by the `ctx.state_dir` label)
    /// against the store: a stored session that was live when its daemon
    /// died is marked `orphaned` (emitting `session.state`), and every
    /// match is bound in the registry for quiesce, resume, and reaping.
    /// Nothing is destroyed. Returns the sids marked orphaned by this
    /// pass.
    ///
    /// # Errors
    ///
    /// Returns an error when the driver or store cannot list sessions.
    pub async fn reconcile_orphans(
        &self,
        registry: &SandboxRegistry,
    ) -> Result<Vec<String>, SessionError> {
        let mut orphaned = Vec::new();
        let store = Arc::clone(&self.store);
        let mut sessions = run_store(move || {
            let listing = store.list_sessions()?;
            let mut sessions = listing
                .sessions
                .into_iter()
                .map(|(sid, _)| sid)
                .collect::<BTreeSet<_>>();
            for (sid, error) in listing.errors {
                tracing::warn!(sid, %error, "cannot read session metadata");
                if !matches!(error, StoreError::NotFound { .. }) {
                    sessions.insert(sid);
                }
            }
            Ok(sessions)
        })
        .await?;
        let mut discovered = BTreeMap::new();
        for info in registry.discover().await? {
            if let Some(sid) = info.session {
                if !sessions.contains(&sid) {
                    let store = Arc::clone(&self.store);
                    let id = sid.clone();
                    if matches!(
                        run_store(move || store.read_meta(&id)).await,
                        Err(SessionError::Store(StoreError::NotFound { .. }))
                    ) {
                        continue;
                    }
                    sessions.insert(sid.clone());
                }
                discovered.insert(sid, info.id);
            }
        }
        for sid in sessions {
            let Some(claim) = self.claim(&sid).await else {
                continue;
            };
            if claim.creating() {
                continue;
            }
            let survivor = discovered.get(&sid);
            if let Some(sandbox) = survivor {
                registry.bind(&sid, sandbox.clone());
            }
            match self.reconcile_claimed(claim, survivor.is_some()).await {
                Ok((_, _, true)) => orphaned.push(sid),
                Ok((_, _, false)) => {}
                Err(SessionError::Store(error)) if !error.is_io() => {
                    tracing::warn!(sid, %error, "cannot recover session");
                }
                Err(e) => return Err(e),
            }
        }
        Ok(orphaned)
    }

    /// Resumes an orphaned session with a message: quiesces its container
    /// (leftover engine processes get SIGTERM, then SIGKILL), adopts the
    /// stored session, and queues the text for the root agent, whose next
    /// turn resumes the stored engine session.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing session, one
    /// [`Self::check_supported`] refuses, a session that is not orphaned,
    /// a failed quiesce, or a send the session refuses.
    pub async fn resume_orphaned(
        &self,
        registry: &SandboxRegistry,
        sid: &str,
        text: &str,
    ) -> Result<(), SessionError> {
        self.check_supported(sid).await?;
        let store = Arc::clone(&self.store);
        let meta = {
            let sid = sid.to_owned();
            run_store(move || store.read_meta(&sid)).await?
        };
        if meta.state != SessionState::Orphaned {
            return Err(SessionError::NotOrphaned {
                sid: sid.to_owned(),
            });
        }
        registry.quiesce(sid).await?;
        self.adopt_session(sid).await?;
        self.arm_retries(sid).await?;
        self.send(sid, None, text, None, None, None, false, false)
            .await
            .map(|_| ())
    }

    /// Ends a session's task, and leaves the session as it is stored. The
    /// task answers what it was already asked and stops its turns. Until it
    /// is gone the session is claimed: nothing picks it up or ends it while
    /// the task can still write to it.
    pub async fn forget_session(&self, sid: &str) {
        let claim = self.unclaimed(sid, |slots| self.take(slots, sid)).await;
        if let Some(Slot::Task(task)) = &claim.from {
            if task.send(Cmd::Forget).await.is_ok() {
                task.closed().await;
            }
            claim.end();
        }
        self.bridge.forget(sid);
    }

    /// Whether the session has a live task in this manager.
    pub fn has_session(&self, sid: &str) -> bool {
        task_of(&self.sessions_lock(), sid).is_some()
    }

    /// Takes a finished session for its deletion, from its task, which then
    /// ends for good, or from the store. The task checks and closes in one
    /// step, and the claim is taken before it is asked, so that nothing
    /// finds the session without either. One that is not finished goes on.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing session or one that is not finished.
    pub async fn claim_finished(&self, sid: &str) -> Result<SessionClaim, SessionError> {
        let mut claim = self.unclaimed(sid, |slots| self.take(slots, sid)).await;
        if let Some(Slot::Task(task)) = &claim.from {
            let closed = ask(task, |reply| Cmd::Close { reply }).await;
            closed.unwrap_or_else(|| Err(task_gone()))?;
            claim.from = None;
        } else {
            let store = Arc::clone(&self.store);
            let owned = sid.to_owned();
            let meta = run_store(move || store.read_meta(&owned)).await?;
            if !matches!(
                meta.state,
                SessionState::Completed | SessionState::Failed | SessionState::Killed
            ) {
                return Err(SessionError::NotFinished {
                    sid: sid.to_owned(),
                });
            }
        }
        self.bridge.forget(sid);
        Ok(claim)
    }

    /// Whether the session's sandbox is idle: no turn executes and no
    /// pending wait is inside its blocking window. The idle reaper
    /// destroys sandboxes that stay idle past their window.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing session.
    pub async fn session_idle(&self, sid: &str) -> Result<bool, SessionError> {
        self.command(sid, |reply| Cmd::Idle { reply }).await
    }

    /// The session's current state as its live task sees it, ahead of the
    /// meta projection: the task updates its state before it publishes
    /// the transition event.
    ///
    /// # Errors
    ///
    /// Returns an error for a session without a live task.
    pub async fn session_state(&self, sid: &str) -> Result<SessionState, SessionError> {
        self.command(sid, |reply| Cmd::State { reply }).await
    }

    /// The reason the session's log broke, or `None` while it is healthy:
    /// once the event log can make nothing further durable, the task holds
    /// the `session.broken` reason so an attach can re-deliver it.
    ///
    /// # Errors
    ///
    /// Returns an error for a session without a live task.
    pub async fn session_broken(&self, sid: &str) -> Result<Option<String>, SessionError> {
        self.command(sid, |reply| Cmd::Broken { reply }).await
    }

    /// Queues a user message for an agent (the root agent by default),
    /// delivered at the agent's next turn boundary; an empty `text`
    /// queues none. A send to a completed or failed child revives it:
    /// the message becomes the input of a resume turn on its stored
    /// engine session. Any of `model`, `effort`, `engine` binds the
    /// queued message to one binding, resolved against the agent's tail
    /// binding - the last bound entry in its queue, else its own - and
    /// applied when the turn draining the message starts: the send's
    /// model and effort, each defaulting to the tail's; with an `engine`
    /// other than the tail's, the send's model, else the agent's current
    /// model when it names the engine the agent runs now, else the
    /// engine's default, and the send's effort when given, as the switch
    /// resets effort otherwise. A change of the model resets it too, and a
    /// blank effort stands for the engine's default. With `reopen`, a send
    /// to the root agent reopens a completed or failed session; reopening
    /// belongs to wire callers, so harness sends pass false and are refused
    /// on a finished root agent. With `restart`, once the message is queued
    /// the agent's running turn or pending retry is interrupted as by
    /// [`Self::interrupt`] naming it, and the queue drains once the turn
    /// settles; the message keeps its place behind anything already
    /// queued. Returns whether the send issued the cancel to a running
    /// turn whose cancel was not already requested, or cancelled a
    /// pending retry; always false without `restart`.
    /// How the turn settled is on the log: a `turn.interrupted`, or the
    /// turn's normal end when its end report was already in flight, so
    /// a turn that completed by itself stays completed.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing session or agent, a killed or
    /// cap-exceeded agent, a killed session, a finished root agent
    /// without `reopen`, a text above the input limit of the engine it is
    /// bound to, or an engine rebind whose target is not registered, has
    /// no profile named at creation, resolves no model, or has too little
    /// of its input cap left by the agent's `system_prompt_extra`.
    #[expect(
        clippy::too_many_arguments,
        reason = "the parameters mirror the wire request's fields"
    )]
    pub async fn send(
        &self,
        sid: &str,
        agent: Option<&str>,
        text: &str,
        model: Option<&str>,
        effort: Option<&str>,
        engine: Option<&str>,
        reopen: bool,
        restart: bool,
    ) -> Result<bool, SessionError> {
        tracing::debug!(
            sid,
            ?agent,
            ?model,
            ?effort,
            ?engine,
            reopen,
            restart,
            "user message queued"
        );
        self.command(sid, |reply| Cmd::Send {
            agent: agent.map(str::to_owned),
            texts: vec![text.to_owned()],
            model: model.map(str::to_owned),
            effort: effort.map(str::to_owned),
            engine: engine.map(str::to_owned),
            reopen,
            restart,
            reply,
        })
        .await
    }

    /// Queues a batch of user messages for an agent (the root agent by
    /// default), one queue entry per message, empty messages skipped;
    /// they batch into one turn at the agent's next turn boundary,
    /// immediately when it is idle. An empty batch runs input already
    /// queued and is a no-op when there is none; carrying a binding, it
    /// queues a binding entry that applies when it reaches a drain, at
    /// once on an agent with nothing to run. Binding, revival, `reopen`,
    /// and `restart` semantics match [`Self::send`]; an empty batch with
    /// `restart` interrupts and then drains whatever is queued. The
    /// return value reads as on [`Self::send`].
    ///
    /// # Errors
    ///
    /// Returns an error for a missing session or agent, a killed or
    /// cap-exceeded agent, a killed session, a finished root agent
    /// without `reopen`, or a batch with a text [`Self::send`] refuses.
    #[expect(
        clippy::too_many_arguments,
        reason = "the parameters mirror the wire request's fields"
    )]
    pub async fn run(
        &self,
        sid: &str,
        agent: Option<&str>,
        messages: Vec<String>,
        model: Option<&str>,
        effort: Option<&str>,
        engine: Option<&str>,
        reopen: bool,
        restart: bool,
    ) -> Result<bool, SessionError> {
        tracing::debug!(
            sid,
            ?agent,
            count = messages.len(),
            ?model,
            ?effort,
            ?engine,
            reopen,
            restart,
            "user batch queued"
        );
        self.command(sid, |reply| Cmd::Send {
            agent: agent.map(str::to_owned),
            texts: messages,
            model: model.map(str::to_owned),
            effort: effort.map(str::to_owned),
            engine: engine.map(str::to_owned),
            reopen,
            restart,
            reply,
        })
        .await
    }

    /// Delivers text into an agent (the root agent by default),
    /// best-effort, and returns the delivery class achieved: `injected`
    /// into a running turn the target's engine can steer mid-flight,
    /// else `queued` on the target's ordinary send queue for its next
    /// turn boundary. Steer carries none of send's riders: no rebinds,
    /// no reopen, no revival. With `restart`, a steer queued on an agent
    /// with a running turn or a pending retry interrupts it as
    /// [`Self::send`] does, and the answer's `interrupted` reads as the
    /// return value of [`Self::send`]; it is `None` without `restart`.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing or killed session, an empty text,
    /// one above the target's input limit, an unknown agent, a finished
    /// target, a native target whose engine advertises no native steer
    /// path, or a native target with no in-flight turn.
    pub async fn steer(
        &self,
        sid: &str,
        agent: Option<&str>,
        text: &str,
        restart: bool,
    ) -> Result<SessionSteerOk, SessionError> {
        tracing::debug!(sid, ?agent, restart, "steer requested");
        let (answer, receipt) = self
            .command(sid, |reply| Cmd::Steer {
                agent: agent.map(str::to_owned),
                text: text.to_owned(),
                restart,
                reply,
            })
            .await?;
        // The session task must keep draining turn reports while the write waits.
        if let Some(receipt) = receipt {
            receipt.await.map_err(|_| SessionError::NotSteerable {
                agent: agent.unwrap_or(task::ROOT_AGENT).to_owned(),
                detail: "the native turn did not take the steer".to_owned(),
            })??;
        }
        Ok(answer)
    }

    /// Switches the credential profile an engine of the session runs
    /// under. The change is validated and recorded now and applied at
    /// the next turn boundary: an idle session recreates its sandbox at
    /// once, a running one after its turns finish. While the old sandbox
    /// cannot be removed the switch is tried again and no turn starts. The
    /// engine session, transcript, and per-agent counters carry over.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing or killed session or an engine the
    /// session does not use.
    pub async fn set_profile(
        &self,
        sid: &str,
        engine: &str,
        profile: &str,
    ) -> Result<(), SessionError> {
        tracing::info!(sid, engine, profile, "profile switch requested");
        self.command(sid, |reply| Cmd::SetProfile {
            engine: engine.to_owned(),
            profile: profile.to_owned(),
            reply,
        })
        .await
    }

    /// Spawns an agent as a child of `parent` and returns the new agent
    /// id. A named agent definition is applied as the spawn's defaults
    /// first; caps are checked in the session task, and the first turn
    /// starts immediately.
    ///
    /// # Errors
    ///
    /// Returns a distinct error per violated spawn cap, and errors for an
    /// empty prompt or one above the child's input limit, a missing or
    /// finished parent, an unknown engine or definition, a spawn naming
    /// no engine, a definition `tools` list the effective engine cannot
    /// honor, or a missing profile or model.
    pub async fn spawn_agent(
        &self,
        sid: &str,
        parent: &str,
        spec: SpawnSpec,
    ) -> Result<String, SessionError> {
        if spec.prompt.is_empty() {
            return Err(SessionError::EmptyPrompt);
        }
        let spec = self.resolve_spawn(sid, spec).await?;
        self.check_spawn_size(&spec)?;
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

    /// Refuses a send whose text is above the target's input limit, ahead
    /// of an approval that would record it. Anything else wrong with the
    /// send is left to [`Self::send`].
    ///
    /// # Errors
    ///
    /// Returns an error for such a text or a missing session.
    pub async fn check_send(&self, sid: &str, agent: &str, text: &str) -> Result<(), SessionError> {
        self.command(sid, |reply| Cmd::CheckSend {
            agent: agent.to_owned(),
            text: text.to_owned(),
            reply,
        })
        .await
    }

    /// Refuses a spawn whose prompt or definition is too large, ahead of
    /// an approval that would record it. Anything else wrong with the
    /// spawn is left to [`Self::spawn_agent`].
    ///
    /// # Errors
    ///
    /// Returns an error for a prompt above the child's input limit, or a
    /// definition that leaves too little of it.
    pub async fn check_spawn(&self, sid: &str, spec: &SpawnSpec) -> Result<(), SessionError> {
        match self.resolve_spawn(sid, spec.clone()).await {
            Ok(spec) => self.check_spawn_size(&spec),
            Err(_) => Ok(()),
        }
    }

    fn check_spawn_size(&self, spec: &ResolvedSpawn) -> Result<(), SessionError> {
        let Some(engine) = self.engine(&spec.engine) else {
            return Ok(());
        };
        let extra = spec.system_prompt_extra.as_deref();
        input::check_extra(engine.as_ref(), extra)
            .map_err(|detail| SessionError::ExtraTooLarge { detail })?;
        input::check_text(engine.as_ref(), extra, &spec.prompt)
    }

    /// Applies the spawn's named agent definition, when one is given:
    /// inline fields override the definition's field-by-field, and a
    /// tools-bearing spawn is checked against the effective engine's
    /// restriction surface before anything executes.
    async fn resolve_spawn(
        &self,
        sid: &str,
        spec: SpawnSpec,
    ) -> Result<ResolvedSpawn, SessionError> {
        let definition = match spec.agent {
            Some(name) => {
                let looked_up = {
                    let name = name.clone();
                    self.command(sid, |reply| Cmd::Definition { name, reply })
                        .await?
                };
                Some((name, looked_up))
            }
            None => None,
        };
        let (name, def) = match definition {
            Some((name, def)) => (Some(name), def),
            None => (None, AgentDefinition::default()),
        };
        let engine = spec
            .engine
            .or(def.engine)
            .ok_or(SessionError::EngineUnnamed)?;
        let resolved = ResolvedSpawn {
            model: spec.model.or(def.model),
            effort: task::stated_effort(spec.effort.or(def.effort)),
            prompt: spec.prompt,
            definition: name,
            tools: def.tools,
            max_turns: def.max_turns,
            system_prompt_extra: def.system_prompt_extra,
            engine,
        };
        if let Some(tools) = &resolved.tools {
            let adapter = self.engine(&resolved.engine);
            if let Err(detail) = validate_tools(&resolved.engine, adapter.as_deref(), tools) {
                return Err(SessionError::ToolsUnsupported { detail });
            }
        }
        Ok(resolved)
    }

    /// Rejects session env naming a reserved key, and a base-URL key
    /// whose value can derive no egress admission. Session env survives
    /// engine switches, so both checks run against every registered
    /// engine, not just the create's engine.
    fn validate_env(&self, spec: &SessionCreate) -> Result<(), SessionError> {
        if spec.env.is_empty() {
            return Ok(());
        }
        let engines = self.engines_lock();
        let mut reserved: BTreeSet<String> = CORE_RESERVED_ENV_KEYS
            .iter()
            .map(|k| (*k).to_owned())
            .collect();
        reserved.extend(
            engines
                .values()
                .flat_map(|engine| reserved_env_union(engine.as_ref())),
        );
        for key in spec.env.keys() {
            if reserved.contains(key) {
                return Err(SessionError::ReservedEnvKey { key: key.clone() });
            }
        }
        for engine in engines.values() {
            for key in engine.base_url_keys() {
                if let Some(value) = spec.env.get(*key)
                    && let Err(detail) = ctx_wire::egress::admission_from_url(value)
                {
                    return Err(SessionError::InvalidEgress {
                        field: "env",
                        detail: format!("{key}: {detail}"),
                    });
                }
            }
        }
        Ok(())
    }

    /// Rejects an invalid `agents` map while the caller can still fix
    /// it. A definition may name an engine with no profile mounted -
    /// profiles are a spawn-time check - but a `tools` list validates
    /// here, against the pinned engine's restriction surface.
    fn validate_agents(&self, spec: &SessionCreate) -> Result<(), SessionError> {
        let Some(agents) = &spec.agents else {
            return Ok(());
        };
        let invalid = |detail: String| Err(SessionError::InvalidAgents { detail });
        for (name, def) in agents {
            if !valid_definition_name(name) {
                return invalid(format!("name {name:?} must match [a-z0-9_-]{{1,64}}"));
            }
            if def.max_turns == Some(0) {
                return invalid(format!("{name}.max_turns must be positive"));
            }
            if let Some(engine) = def.engine.as_deref().and_then(|name| self.engine(name))
                && let Err(detail) =
                    input::check_extra(engine.as_ref(), def.system_prompt_extra.as_deref())
            {
                return invalid(format!("{name}.{detail}"));
            }
            if let Some(tools) = &def.tools {
                let Some(engine) = &def.engine else {
                    return invalid(format!("{name}.tools requires engine"));
                };
                let adapter = self.engine(engine);
                if let Err(detail) = validate_tools(engine, adapter.as_deref(), tools) {
                    return invalid(format!("{name}.tools: {detail}"));
                }
            }
        }
        Ok(())
    }

    /// Interrupts running turns without ending the session: a named
    /// agent's running turn, or every agent's running turn when none is
    /// named. The session, its sandbox, and each agent's conversation
    /// stay intact, so the next message resumes where the turn stopped.
    /// A target with no running turn is a no-op.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing or killed session, or a named agent
    /// the session does not have.
    pub async fn interrupt(&self, sid: &str, agent: Option<&str>) -> Result<(), SessionError> {
        tracing::info!(sid, ?agent, "turn interrupt requested");
        self.command(sid, |reply| Cmd::Interrupt {
            agent: agent.map(str::to_owned),
            reply,
        })
        .await
    }

    /// Kills a session: running turn processes are terminated, live agents
    /// finish as killed, and the session enters its terminal state. One
    /// that no task runs is ended in the store, whatever engine it is on
    /// and also while a create or a fork has it under way. A killed session
    /// stays as it is.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing session, or a stored one whose end
    /// cannot be recorded.
    pub async fn kill(&self, sid: &str) -> Result<(), SessionError> {
        self.kill_with_reason(sid, KILLED_BY_CALLER).await
    }

    /// Kills a session as [`SessionManager::kill`] does, recording the
    /// given reason on the killed transition.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`SessionManager::kill`].
    pub async fn kill_with_reason(&self, sid: &str, reason: &str) -> Result<(), SessionError> {
        loop {
            if let Some(claim) = self.claim(sid).await {
                if self.kill_claimed(claim, reason).await? {
                    break;
                }
                return Ok(());
            }
            let killed = self.command(sid, |reply| Cmd::Kill {
                reason: reason.to_owned(),
                reply,
            });
            match killed.await {
                // The task went away between the two.
                Err(SessionError::NotFound { .. }) => {}
                killed => {
                    killed?;
                    break;
                }
            }
        }
        tracing::info!(sid, reason, "session killed");
        Ok(())
    }

    /// Submits the root agent's typed result. With a session result
    /// schema, the payload is validated against it: a valid submit arms
    /// completion, an invalid one counts a retry and errors with the
    /// validation detail, and exhausted retries fail the session. Without
    /// a schema, the payload arms completion as the result text.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing or killed session, a non-root
    /// caller, a duplicate submit, or a payload the schema rejects.
    pub async fn submit_result(
        &self,
        sid: &str,
        agent: &str,
        payload: Value,
    ) -> Result<(), SessionError> {
        self.command(sid, |reply| Cmd::SubmitResult {
            agent: agent.to_owned(),
            payload,
            reply,
        })
        .await
    }

    /// The session's egress policy. Providers are the domains of the
    /// profiled engines and the root engine, an unregistered one adding
    /// nothing. The mode is the session's explicit choice, the daemon
    /// default, or allowlist; allow unions the daemon `extra_allow`, the
    /// legacy `egress_extra`, the kit's per-server egress entries, and
    /// the session's `egress.allow`, extended by the session's base-URL
    /// env admissions; deny unions the daemon and session lists.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing session.
    pub async fn egress_policy(&self, sid: &str) -> Result<EgressPolicy, SessionError> {
        let EgressInputs {
            engines,
            egress,
            extra,
            admissions,
        } = self.command(sid, |reply| Cmd::EgressSpec { reply }).await?;
        let providers = self
            .profile_engines(engines.iter())
            .into_values()
            .flat_map(|engine| engine.provider_domains());
        let egress = egress.unwrap_or_default();
        let mode = egress.mode.or(self.config.egress_mode).unwrap_or_default();
        let mut allow = self.config.egress_extra.clone();
        allow.extend(extra);
        allow.extend(egress.allow);
        let mut deny = self.config.egress_deny.clone();
        deny.extend(egress.deny);
        // Entries were validated at create and Ctx build; a failure here
        // means one slipped past validation.
        let mut policy =
            EgressPolicy::compose(providers, mode, &allow, &deny).map_err(|detail| {
                SessionError::Internal {
                    detail: format!("egress policy composition failed: {detail}"),
                }
            })?;
        policy.admit_env(&admissions);
        Ok(policy)
    }

    /// Emits `tool.started` for a helper operation attributed to an agent.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing session or agent or a finished
    /// agent.
    pub async fn helper_tool_started(
        &self,
        sid: &str,
        agent: &str,
        call_id: &str,
        tool: &str,
        args: Value,
    ) -> Result<(), SessionError> {
        self.command(sid, |reply| Cmd::HelperToolStarted {
            agent: agent.to_owned(),
            id: call_id.to_owned(),
            tool: tool.to_owned(),
            args,
            reply,
        })
        .await
    }

    /// Emits `tool.finished` for a helper operation.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing or killed session.
    pub async fn helper_tool_finished(
        &self,
        sid: &str,
        call_id: &str,
        ok: bool,
        result: Option<Value>,
        error: Option<String>,
    ) -> Result<(), SessionError> {
        self.command(sid, |reply| Cmd::HelperToolFinished {
            id: call_id.to_owned(),
            ok,
            result,
            error,
            reply,
        })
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

    /// Registers a question for an agent and emits `question.asked`, both
    /// in one step so the event and the pending wait can never diverge.
    /// Returns the session's question blocking window in policy seconds and
    /// its `ttl_s` wall-clock bound, if one is set.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing session or agent, a finished agent,
    /// or a duplicate question id.
    pub async fn ask_question(
        &self,
        sid: &str,
        agent: &str,
        id: &str,
        spec: AskSpec,
    ) -> Result<(u64, Option<u64>), SessionError> {
        self.command(sid, |reply| Cmd::Ask {
            agent: agent.to_owned(),
            id: id.to_owned(),
            spec,
            reply,
        })
        .await
    }

    /// Expires an outstanding question whose `ttl_s` lapsed: claims and
    /// removes the pending, emits `question.expired`, and injects the
    /// expiry notice when the wait had already detached. A blocking pending
    /// gets no injection; its helper receives the expiry directly.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing session or a pending already gone.
    pub async fn expire_question(
        &self,
        sid: &str,
        id: &str,
    ) -> Result<PendingResolution, SessionError> {
        self.command(sid, |reply| Cmd::ExpireQuestion {
            id: id.to_owned(),
            reply,
        })
        .await
    }

    /// The session's question blocking window, in policy seconds.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing session.
    pub async fn question_block_s(&self, sid: &str) -> Result<u64, SessionError> {
        self.command(sid, |reply| Cmd::QuestionBlock { reply })
            .await
    }

    /// The session's policies, with defaults filled in.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing session.
    pub async fn session_policies(&self, sid: &str) -> Result<Policies, SessionError> {
        self.command(sid, |reply| Cmd::Policies { reply }).await
    }

    /// Registers an approval's pending wait and emits `approval.requested`,
    /// both in one step so the event and the wait can never diverge.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing session or agent, a finished agent,
    /// or a duplicate approval id.
    pub async fn request_approval(
        &self,
        sid: &str,
        agent: &str,
        id: &str,
        op: &str,
        args: Value,
    ) -> Result<(), SessionError> {
        self.command(sid, |reply| Cmd::RequestApproval {
            agent: agent.to_owned(),
            id: id.to_owned(),
            op: op.to_owned(),
            args,
            reply,
        })
        .await
    }

    /// Registers a `native_tool` approval's pending wait and emits
    /// `approval.requested` in one step, for an engine permission hook
    /// asking on behalf of the agent's running turn. While the agent
    /// holds one, its stall timer is suspended. Returns the session's
    /// approval window in policy seconds.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing session or agent, a finished agent,
    /// an agent that does not hold the ask mode or runs no turn, or a
    /// duplicate approval id.
    pub async fn request_native_approval(
        &self,
        sid: &str,
        agent: &str,
        id: &str,
        args: Value,
    ) -> Result<u64, SessionError> {
        self.command(sid, |reply| Cmd::RequestNativeApproval {
            agent: agent.to_owned(),
            id: id.to_owned(),
            args,
            reply,
        })
        .await
    }

    /// Emits `tool.callback` for a callback invocation. With `register`,
    /// the callback's pending wait is registered in the same step; without
    /// it, an existing pending callback is re-announced, as re-registration
    /// does for a new owner.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing session, a missing or finished agent
    /// or duplicate id when registering, or a missing pending id when
    /// re-announcing.
    pub async fn emit_tool_callback(
        &self,
        sid: &str,
        agent: &str,
        call_id: &str,
        tool: &str,
        args: Value,
        register: bool,
    ) -> Result<(), SessionError> {
        self.command(sid, |reply| Cmd::ToolCallback {
            agent: agent.to_owned(),
            id: call_id.to_owned(),
            tool: tool.to_owned(),
            args,
            register,
            reply,
        })
        .await
    }

    /// Emits a `notify` event attributed to an agent.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing session or agent or a finished
    /// agent.
    pub async fn notify(
        &self,
        sid: &str,
        agent: &str,
        level: &str,
        message: &str,
        id: Option<&str>,
    ) -> Result<(), SessionError> {
        self.command(sid, |reply| Cmd::Notify {
            agent: agent.to_owned(),
            level: level.to_owned(),
            message: message.to_owned(),
            id: id.map(str::to_owned),
            reply,
        })
        .await
    }

    /// Records a command-guard refusal inside one of the agent's shell
    /// calls as `tool.denied` of kind `guard`.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing session or agent, a finished
    /// agent, and an agent whose engine does not run under the guard.
    pub async fn report_guard(
        &self,
        sid: &str,
        agent: &str,
        command: &str,
        reason: &str,
    ) -> Result<(), SessionError> {
        self.command(sid, |reply| Cmd::GuardRefused {
            agent: agent.to_owned(),
            command: command.to_owned(),
            reason: reason.to_owned(),
            reply,
        })
        .await
    }

    /// Lists the session's agents, in spawn order.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing session.
    pub async fn list_agents(&self, sid: &str) -> Result<Vec<AgentInfo>, SessionError> {
        self.command(sid, |reply| Cmd::ListAgents { reply }).await
    }

    /// Decides what a history read by `caller` covers: the fork-prefix
    /// snapshot under `prefix`, else the log of `agent` - the caller
    /// itself when absent, otherwise one of its ancestors. Native nodes
    /// are never readable.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing session or agent, an agent that is
    /// neither the caller nor an ancestor of it, and `prefix` in a
    /// session that is not a fork.
    pub async fn history_scope(
        &self,
        sid: &str,
        caller: &str,
        agent: Option<&str>,
        prefix: bool,
    ) -> Result<HistoryScope, SessionError> {
        self.command(sid, |reply| Cmd::HistoryScope {
            caller: caller.to_owned(),
            agent: agent.map(str::to_owned),
            prefix,
            reply,
        })
        .await
    }

    /// Stops one of the caller's descendant agents: its running turn is
    /// terminated and it finishes as killed.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing session or target, a target that is
    /// not a descendant of the caller, or an already finished target.
    pub async fn stop_agent(
        &self,
        sid: &str,
        caller: &str,
        target: &str,
    ) -> Result<(), SessionError> {
        self.command(sid, |reply| Cmd::Stop {
            caller: caller.to_owned(),
            target: target.to_owned(),
            reply,
        })
        .await
    }

    /// Joins one of the caller's descendant agents, as `ctx wait` on an
    /// agent id. An already-terminal child answers immediately with its
    /// stored terminal notice, never reviving, and a live child hands
    /// back a receiver its terminal notice resolves. A join never
    /// consumes the queued notice copy; consumption happens through
    /// [`SessionManager::consume_notice`] at payload delivery. A join is
    /// not a pending wait: it registers nothing and never rests the
    /// session at waiting-input.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing session or target, a killed
    /// session, or a target that is not a descendant of the caller.
    pub async fn join_agent(
        &self,
        sid: &str,
        caller: &str,
        target: &str,
    ) -> Result<AgentJoin, SessionError> {
        self.command(sid, |reply| Cmd::Join {
            caller: caller.to_owned(),
            target: target.to_owned(),
            reply,
        })
        .await
    }

    /// Consumes the target agent's queued terminal notice from the
    /// caller's injection queue, under the direct-parent rule; a
    /// non-parent caller, a live target, or an already drained queue is
    /// a no-op. A wait invokes this when it delivers the target's
    /// payload, so the notice lands exactly once.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing session.
    pub async fn consume_notice(
        &self,
        sid: &str,
        caller: &str,
        target: &str,
    ) -> Result<(), SessionError> {
        self.command(sid, |reply| Cmd::ConsumeNotice {
            caller: caller.to_owned(),
            target: target.to_owned(),
            reply,
        })
        .await
    }

    /// Records the session's registered callback tools, upserted by
    /// name, so turn prologues list them.
    ///
    /// # Errors
    ///
    /// Returns an error for a missing session.
    pub async fn register_session_tools(
        &self,
        sid: &str,
        specs: Vec<ToolSpec>,
    ) -> Result<(), SessionError> {
        self.command(sid, |reply| Cmd::SetTools { specs, reply })
            .await
    }

    /// The shared question and approval watches the harness blocks
    /// helpers on.
    pub fn waits(&self) -> Arc<Waits> {
        Arc::clone(&self.waits)
    }

    /// Resolves an agent token to its session and agent ids.
    pub fn resolve_agent_token(&self, token: &str) -> Option<(String, String)> {
        self.tokens.resolve(token)
    }

    /// The token carried in an agent's exec env, once the agent exists.
    pub fn agent_token(&self, sid: &str, agent: &str) -> Option<String> {
        self.tokens.find(sid, agent)
    }

    /// The registered adapter for each named engine; unregistered names
    /// are skipped.
    fn profile_engines<'a>(
        &self,
        names: impl Iterator<Item = &'a String>,
    ) -> HashMap<String, Arc<dyn Engine>> {
        let engines = self.engines_lock();
        names
            .filter_map(|name| {
                engines
                    .get(name)
                    .map(|engine| (name.clone(), Arc::clone(engine)))
            })
            .collect()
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
        let absent = || SessionError::NotFound {
            sid: sid.to_owned(),
        };
        let task = self
            .unclaimed(sid, |slots| task_of(slots, sid).cloned())
            .await
            .ok_or_else(absent)?;
        if let Some(answer) = ask(&task, make).await {
            return answer;
        }
        // The task ended with the command in its queue. A deletion that
        // closed it still holds the session.
        self.unclaimed(sid, |slots| task_of(slots, sid).is_some())
            .await
            .then(task_gone)
            .map_or_else(|| Err(absent()), Err)
    }

    fn engines_lock(&self) -> MutexGuard<'_, HashMap<String, Arc<dyn Engine>>> {
        self.engines.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn sessions_lock(&self) -> MutexGuard<'_, HashMap<String, Slot>> {
        lock_slots(&self.sessions)
    }
}

/// Removes a fork that could not be provisioned, so no partial session
/// remains; best-effort, that failure stays the reported error.
fn remove_fork(store: &dyn Store, sid: &str) {
    if let Err(e) = store.delete_session(sid) {
        tracing::warn!(sid, error = %e, "failed fork staging not removed");
    }
}

/// Puts one command to a session's task; `None` when the task ends without
/// an answer.
async fn ask<T>(
    task: &mpsc::Sender<Cmd>,
    make: impl FnOnce(oneshot::Sender<Result<T, SessionError>>) -> Cmd,
) -> Option<Result<T, SessionError>> {
    let (reply, answer) = oneshot::channel();
    task.send(make(reply)).await.ok()?;
    answer.await.ok()
}

fn task_gone() -> SessionError {
    SessionError::Internal {
        detail: "session task is gone".to_owned(),
    }
}

fn context_handoff(id: &str, triggered: bool, config: &SessionCreate) -> bool {
    triggered && (id != task::ROOT_AGENT || config.result_schema.is_none())
}

fn finish_cause(status: AgentStatus, handoff: bool) -> StopCause {
    match status {
        AgentStatus::Completed if handoff => StopCause::ContextHandoff,
        AgentStatus::Completed => StopCause::Completed,
        AgentStatus::Failed => StopCause::Error,
        AgentStatus::Killed => StopCause::Interrupted,
        AgentStatus::CapExceeded => StopCause::CapExceeded,
        AgentStatus::Orphaned => StopCause::Orphaned,
    }
}

fn state_cause(state: SessionState, root: Option<StopCause>) -> Option<StopCause> {
    match state {
        SessionState::Completed => Some(root.unwrap_or(StopCause::Completed)),
        SessionState::Failed => Some(root.unwrap_or(StopCause::Error)),
        SessionState::Killed => Some(StopCause::Interrupted),
        SessionState::Orphaned => Some(StopCause::Orphaned),
        SessionState::Created
        | SessionState::Running
        | SessionState::WaitingInput
        | SessionState::Suspended => None,
    }
}

#[derive(Default)]
struct LoggedState {
    profiles: BTreeMap<String, String>,
    notices: HashMap<String, String>,
}

fn restore_logged_state(store: &dyn Store, sid: &str) -> Result<LoggedState, StoreError> {
    let mut history = LoggedState::default();
    store.scan_records(sid, None, &mut |frame, details| {
        if frame.r#type == "agent.finished"
            && let Some(id) = frame.data.get("agent_id").and_then(Value::as_str)
        {
            if let Some(notice) = details.child_notice {
                history.notices.insert(id.to_owned(), notice.text);
            } else {
                history.notices.remove(id);
            }
        }
        if frame.r#type == "session.profile"
            && let Ok(Event::SessionProfile(switch)) = Event::decode(&frame.r#type, &frame.data)
        {
            history.profiles.insert(switch.engine, switch.profile);
        }
        true
    })?;
    Ok(history)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RootReplay {
    Active,
    Reopened,
    Established,
    Finished,
    Result,
}

struct LifecycleReplay {
    root: RootReplay,
    openings: BTreeMap<String, Option<String>>,
}

impl LifecycleReplay {
    fn new(meta: &SessionMeta) -> Self {
        Self {
            root: Self::root_state(meta),
            openings: BTreeMap::new(),
        }
    }

    fn root_state(meta: &SessionMeta) -> RootReplay {
        match meta.agents.get(task::ROOT_AGENT) {
            Some(row)
                if row.status.is_some()
                    && row.stop_cause.is_some()
                    && row.pending != PendingTransition::AwaitingResult =>
            {
                RootReplay::Established
            }
            _ => RootReplay::Active,
        }
    }

    fn outcome(&self, meta: &SessionMeta) -> Option<(SessionState, Option<StopCause>)> {
        let root = meta.agents.get(task::ROOT_AGENT)?;
        if meta.state == SessionState::Running
            && root.live()
            && root.pending == PendingTransition::Interrupted
            && !meta.agents.values().any(AgentMeta::active)
        {
            return Some((SessionState::WaitingInput, None));
        }
        match self.root {
            RootReplay::Active => return None,
            RootReplay::Reopened => return Some((SessionState::Running, None)),
            RootReplay::Established
                if !matches!(
                    meta.state,
                    SessionState::Running | SessionState::WaitingInput | SessionState::Suspended
                ) =>
            {
                return None;
            }
            RootReplay::Established | RootReplay::Result | RootReplay::Finished => {}
        }
        let status = root.status?;
        if meta.state == SessionState::Killed
            || ((self.root == RootReplay::Established || status == AgentStatus::Completed)
                && meta.agents.values().any(AgentMeta::active))
        {
            return None;
        }
        let state = match status {
            AgentStatus::Completed if root.pending != PendingTransition::AwaitingResult => {
                SessionState::Completed
            }
            AgentStatus::Failed | AgentStatus::CapExceeded => SessionState::Failed,
            _ => return None,
        };
        Some((state, root.stop_cause))
    }

    fn result_finish(
        &self,
        meta: &SessionMeta,
        sid: &str,
    ) -> Result<Option<AgentFinished>, StoreError> {
        if self.root != RootReplay::Result {
            return Ok(None);
        }
        let invalid = || StoreError::Corrupt {
            path: PathBuf::from(sid).join("events.jsonl"),
            detail: "result without a settled tree".to_owned(),
        };
        let root = meta.agents.get(task::ROOT_AGENT).ok_or_else(invalid)?;
        if meta
            .agents
            .iter()
            .any(|(id, row)| id != task::ROOT_AGENT && row.live())
        {
            return Err(invalid());
        }
        if root.status.is_some() {
            return Ok(None);
        }
        let handoff = context_handoff(task::ROOT_AGENT, root.handoff_triggered, &meta.config);
        Ok(Some(AgentFinished {
            agent_id: task::ROOT_AGENT.to_owned(),
            status: AgentStatus::Completed,
            stop_cause: Some(finish_cause(AgentStatus::Completed, handoff)),
            message: None,
        }))
    }

    fn replay_retry(row: &mut AgentMeta, switched: bool, model: &str) {
        let Some(retry) = row.retry.as_mut() else {
            return;
        };
        let overload = retry.kind == "overload";
        let escaped = switched || (overload && model != row.model);
        if !escaped {
            return;
        }
        let waited = if overload {
            &mut row.overload_waited_s
        } else {
            &mut row.rate_waited_s
        };
        *waited = waited.saturating_sub(retry.charged_s);
        if row
            .queue
            .iter()
            .take(retry.undelivered)
            .any(QueuedInput::is_work)
        {
            row.retry = None;
        } else {
            retry.due_ms = 0;
            retry.charged_s = 0;
            if retry.kind == "failover" {
                "rate_limit".clone_into(&mut retry.kind);
            }
        }
    }

    fn apply(&mut self, meta: &mut SessionMeta, event: Event, details: EventDetails) {
        match event {
            Event::AgentStarted(start) => self.start(meta, start, details),
            Event::AgentCarry(carry) => {
                if let Some(row) = meta.agents.get_mut(&carry.agent_id) {
                    if let Some(session) = details.engine_session {
                        row.engine_sessions.insert(carry.engine.clone(), session);
                    }
                    if let Some(through) = carry.through {
                        let mark = row.engine_marks.entry(carry.engine).or_default();
                        *mark = (*mark).max(through);
                    }
                }
            }
            Event::AgentEngine(change) => {
                if let Some(row) = meta.agents.get_mut(&change.agent_id) {
                    let switched = change.engine != row.engine;
                    Self::replay_retry(row, switched, &change.model);
                    if switched && !row.engine_sessions.contains_key(&row.engine) {
                        row.engine_marks.entry(row.engine.clone()).or_insert(0);
                    }
                    row.engine = change.engine;
                    row.model = change.model;
                    row.effort = change.effort;
                }
            }
            Event::AgentModel(change) => {
                if let Some(row) = meta.agents.get_mut(&change.agent_id) {
                    Self::replay_retry(row, false, &change.model);
                    row.model = change.model;
                    row.effort = change.effort;
                }
            }
            Event::Usage(usage) => {
                if let Some(row) = meta.agents.get_mut(&usage.agent_id) {
                    row.spent_usd += usage.cost_usd.unwrap_or_default();
                    if let Some((engine, baseline)) = details.usage_baseline {
                        row.engine_sessions
                            .insert(engine.clone(), baseline.session.clone());
                        row.usage_baselines.insert(engine, baseline);
                    }
                }
            }
            Event::SessionResult(_) => {
                self.root = RootReplay::Result;
                if let Some(row) = meta.agents.get_mut(task::ROOT_AGENT) {
                    if let Some(triggered) = details.handoff_triggered {
                        row.handoff_triggered = triggered;
                    }
                    row.pending = PendingTransition::None;
                }
            }
            Event::AgentFinished(end) => self.finish(meta, &end, details.child_notice),
            Event::AgentInput(input) => self.input(meta, input),
            Event::SessionState(change) => {
                if let Some(id) = details.revived
                    && let Some(row) = meta.agents.get_mut(&id)
                {
                    reopen(row);
                }
                self.root = Self::root_state(meta);
                meta.state = change.state;
                let root = meta
                    .agents
                    .get(task::ROOT_AGENT)
                    .and_then(|row| row.stop_cause);
                meta.stop_cause = change
                    .stop_cause
                    .or_else(|| state_cause(change.state, root));
            }
            Event::TurnStarted(start) => {
                self.openings.remove(&start.agent_id);
                if start.agent_id == task::ROOT_AGENT {
                    self.root = RootReplay::Active;
                }
                if let Some(row) = meta.agents.get_mut(&start.agent_id) {
                    reopen(row);
                    if start.nudge {
                        row.retry = None;
                        row.turns_used = row.turns_used.saturating_add(1);
                    }
                    row.pending = PendingTransition::None;
                }
            }
            Event::TurnInterrupted(end) => {
                if let Some(row) = meta.agents.get_mut(&end.agent_id).filter(|row| row.live()) {
                    if let Some(refund) = details.cancelled_retry {
                        row.cancel_retry(refund);
                    }
                    row.pending = PendingTransition::Interrupted;
                }
            }
            _ => {}
        }
    }

    fn start(&mut self, meta: &mut SessionMeta, start: AgentStarted, details: EventDetails) {
        if start.agent_id == task::ROOT_AGENT
            && let Some(anchor) = details.fork_anchor
        {
            meta.agents
                .insert(start.agent_id, fork_root(anchor, start.effort));
            return;
        }
        if start.source == AgentSource::Ctx {
            if start.parent_id.is_some() {
                self.openings
                    .insert(start.agent_id.clone(), details.opening_input);
            } else if start.agent_id == task::ROOT_AGENT
                && meta.lineage.is_none()
                && !meta.config.prompt.is_empty()
                && meta.agents.get(task::ROOT_AGENT).is_none_or(|row| {
                    row.queue.is_empty() && row.turns_used == 0 && row.input_turn.is_none()
                })
            {
                self.openings
                    .insert(start.agent_id.clone(), Some(meta.config.prompt.clone()));
            }
        }
        let def = start
            .definition
            .as_ref()
            .and_then(|name| meta.config.agents.as_ref()?.get(name));
        meta.agents
            .entry(start.agent_id)
            .or_insert_with(|| AgentMeta {
                parent_id: start.parent_id,
                engine: start.engine,
                model: start.model.unwrap_or_default(),
                effort: start.effort,
                definition: start.definition,
                tools: def.and_then(|d| d.tools.clone()),
                max_turns: def.and_then(|d| d.max_turns),
                system_prompt_extra: def.and_then(|d| d.system_prompt_extra.clone()),
                depth: start.depth,
                native: (start.source == AgentSource::Native).then_some(NativeMeta {
                    name: start.name,
                    phase_index: start.phase_index,
                    phase_title: start.phase_title,
                }),
                ..AgentMeta::default()
            });
    }

    fn input(&mut self, meta: &mut SessionMeta, input: AgentInput) {
        if input.injected {
            return;
        }
        self.openings.remove(&input.agent_id);
        if let Some(text) = input.text.strip_prefix(task::HARNESS_PREFIX)
            && let Some(notice) = meta
                .agents
                .values_mut()
                .filter(|row| row.parent_id.as_ref() == Some(&input.agent_id))
                .filter_map(|row| row.notice.as_mut())
                .find(|notice| matches!(notice, StoredNotice::Pending(payload) if payload == text))
        {
            notice.delivered();
        }
        let Some(row) = meta
            .agents
            .get_mut(&input.agent_id)
            .filter(|row| accepts_notice(row))
        else {
            return;
        };
        if row
            .queue
            .iter()
            .any(|entry| entry.seq == Some(meta.applied_seq))
        {
            return;
        }
        if matches!(meta.state, SessionState::Failed | SessionState::Completed) {
            self.root = RootReplay::Reopened;
        }
        reopen(row);
        let binding = input
            .engine
            .zip(input.model)
            .map(|(engine, model)| Binding {
                engine,
                model,
                effort: input.effort,
            });
        row.queue.push(QueuedInput {
            text: input.text,
            seq: Some(meta.applied_seq),
            binding,
            ..QueuedInput::default()
        });
    }

    fn finish(&mut self, meta: &mut SessionMeta, end: &AgentFinished, notice: Option<ChildNotice>) {
        self.openings.remove(&end.agent_id);
        let Some(row) = meta.agents.get_mut(&end.agent_id) else {
            return;
        };
        apply_finish(row, end, &meta.config);
        if end.agent_id == task::ROOT_AGENT {
            if self.root != RootReplay::Result {
                if end.status == AgentStatus::Completed {
                    row.pending = PendingTransition::AwaitingResult;
                }
                self.root = RootReplay::Finished;
            }
        } else if let Some(notice) = notice {
            row.notice = Some(if notice.notify_parent && row.native.is_none() {
                StoredNotice::Pending(notice.text)
            } else {
                StoredNotice::Delivered(notice.text)
            });
        }
    }
}

fn apply_finish(row: &mut AgentMeta, end: &AgentFinished, config: &SessionCreate) {
    row.status = Some(end.status);
    row.pending = PendingTransition::None;
    row.handoff_triggered |= end.stop_cause == Some(StopCause::ContextHandoff);
    row.stop_cause = Some(end.stop_cause.unwrap_or_else(|| {
        finish_cause(
            end.status,
            context_handoff(&end.agent_id, row.handoff_triggered, config),
        )
    }));
    row.retry = None;
    if !matches!(end.status, AgentStatus::Completed | AgentStatus::Failed) {
        row.queue.clear();
        row.held = 0;
    }
}

fn reopen(row: &mut AgentMeta) {
    if matches!(
        row.status,
        Some(AgentStatus::Completed | AgentStatus::Failed)
    ) {
        if row.status == Some(AgentStatus::Failed) {
            for entry in row.queue.iter_mut().filter(|entry| entry.rest) {
                entry.binding = None;
                entry.rest = false;
            }
        }
        row.status = None;
        row.pending = PendingTransition::None;
        row.notice = None;
        row.stop_cause = None;
        row.handoff_triggered = false;
    }
}

fn accepts_notice(row: &AgentMeta) -> bool {
    row.native.is_none()
        && matches!(
            row.status,
            None | Some(AgentStatus::Completed | AgentStatus::Failed)
        )
}

fn replay_lifecycle(
    store: &dyn Store,
    sid: &str,
    meta: &mut SessionMeta,
) -> Result<LifecycleReplay, StoreError> {
    let previous = meta.applied_seq;
    let mut replay = LifecycleReplay::new(meta);
    let mut error = None;
    store.scan_records(sid, Some(previous), &mut |frame, details| {
        meta.applied_seq = frame.seq;
        if matches!(
            frame.r#type.as_str(),
            "agent.started"
                | "agent.carry"
                | "agent.finished"
                | "agent.input"
                | "agent.model"
                | "agent.engine"
                | "turn.interrupted"
                | "session.result"
                | "usage"
                | "session.state"
                | "turn.started"
        ) {
            let Ok(event) = Event::decode(&frame.r#type, &frame.data) else {
                error = Some(StoreError::Corrupt {
                    path: PathBuf::from(sid).join("events.jsonl"),
                    detail: format!("invalid {} at sequence {}", frame.r#type, frame.seq),
                });
                return false;
            };
            replay.apply(meta, event, details);
        }
        true
    })?;
    if let Some(error) = error {
        return Err(error);
    }
    Ok(replay)
}

fn recover_event(
    store: &dyn Store,
    hub: &EventHub,
    sid: &str,
    meta: &mut SessionMeta,
    replay: &mut LifecycleReplay,
    event: Event,
) -> Result<(), StoreError> {
    let frame = store.append_recovered(sid, &event)?;
    meta.applied_seq = frame.seq;
    replay.apply(meta, event, EventDetails::default());
    hub.publish(&frame);
    Ok(())
}

fn repair_inputs(
    store: &dyn Store,
    hub: &EventHub,
    sid: &str,
    meta: &mut SessionMeta,
    replay: &mut LifecycleReplay,
) -> Result<(), StoreError> {
    let mut inputs = Vec::new();
    for (id, text) in &replay.openings {
        if let Some(text) = text {
            inputs.push(AgentInput {
                agent_id: id.clone(),
                text: text.clone(),
                ..AgentInput::default()
            });
        }
    }
    let mut discarded = Vec::new();
    for (id, row) in &meta.agents {
        let Some(StoredNotice::Pending(text)) = &row.notice else {
            continue;
        };
        let Some(parent) = row.parent_id.as_ref().filter(|parent| {
            meta.state != SessionState::Killed
                && row.native.is_none()
                && meta.agents.get(*parent).is_some_and(accepts_notice)
        }) else {
            discarded.push(id.clone());
            continue;
        };
        let mut message = task::HARNESS_PREFIX.to_owned();
        message.push_str(text);
        inputs.push(AgentInput {
            agent_id: parent.clone(),
            text: message,
            ..AgentInput::default()
        });
    }
    for id in discarded {
        if let Some(notice) = meta.agents.get_mut(&id).and_then(|row| row.notice.as_mut()) {
            notice.delivered();
        }
    }
    for input in inputs {
        if meta.state != SessionState::Killed
            && meta.agents.get(&input.agent_id).is_some_and(accepts_notice)
        {
            recover_event(store, hub, sid, meta, replay, Event::AgentInput(input))?;
        }
    }
    Ok(())
}

fn retry_store_io<T>(mut op: impl FnMut() -> Result<T, StoreError>) -> Result<T, StoreError> {
    match op() {
        Err(error) if error.is_io() => op(),
        result => result,
    }
}

fn reconcile_lifecycle(
    store: &dyn Store,
    hub: &EventHub,
    sid: &str,
    mut meta: SessionMeta,
    survivor: bool,
) -> Result<SessionMeta, StoreError> {
    let previous = meta.applied_seq;
    if meta.ending.is_some() {
        return Ok(meta);
    }
    if meta.state == SessionState::Killed {
        let cause = meta.stop_cause;
        replay_lifecycle(store, sid, &mut meta)?;
        meta.state = SessionState::Killed;
        meta.stop_cause = cause.or(Some(StopCause::Interrupted));
        if meta.applied_seq != previous {
            store.write_meta(sid, &meta)?;
        }
        return Ok(meta);
    }
    let pending = meta
        .agents
        .values()
        .any(|row| matches!(row.notice, Some(StoredNotice::Pending(_))));
    let mut replay = replay_lifecycle(store, sid, &mut meta)?;
    repair_inputs(store, hub, sid, &mut meta, &mut replay)?;
    if let Some(finish) = replay.result_finish(&meta, sid)? {
        recover_event(
            store,
            hub,
            sid,
            &mut meta,
            &mut replay,
            Event::AgentFinished(finish),
        )?;
    }
    let outcome = replay.outcome(&meta);
    if let Some((state, stop_cause)) = outcome {
        recover_event(
            store,
            hub,
            sid,
            &mut meta,
            &mut replay,
            Event::SessionState(SessionStateChange {
                state,
                stop_cause,
                reason: Some("recovered the recorded outcome".to_owned()),
            }),
        )?;
    }
    // A lost append reply leaves the transition in the suffix. Replay it
    // under the same claim before deciding whether to append again.
    if survivor
        && !matches!(meta.state, SessionState::Suspended | SessionState::Orphaned)
        && !meta.is_over()
    {
        recover_event(
            store,
            hub,
            sid,
            &mut meta,
            &mut replay,
            Event::SessionState(SessionStateChange {
                state: SessionState::Orphaned,
                stop_cause: Some(StopCause::Orphaned),
                reason: Some("daemon restarted while the sandbox lived".to_owned()),
            }),
        )?;
    }
    if meta.applied_seq != previous || pending {
        store.write_meta(sid, &meta)?;
    }
    Ok(meta)
}

/// Ends a stored session without a task, as its task would: every live
/// agent finishes as killed and loses its queue and retry, open native
/// nodes close orphaned, and the state goes to `killed`. The rows of an
/// engine without an adapter are ended like any other. Returns whether this
/// call started the kill and the resulting projection. An interrupted kill
/// keeps its original reason.
///
/// The meta comes first: a session whose log says `killed` never runs
/// again. Until the log says it too, the meta holds
/// [`SessionMeta::ending`]. A log that takes no event does not fail the
/// kill.
fn store_kill(
    store: &dyn Store,
    hub: &EventHub,
    sid: &str,
    reason: &str,
) -> Result<(bool, SessionMeta), StoreError> {
    // A damaged log can prevent checkpoint initialization. The metadata
    // alone still suffices to store the kill.
    let mut meta = match retry_store_io(|| store.read_checkpoint(sid)) {
        Err(error) if !error.is_io() => store.read_meta(sid)?,
        result => result?,
    };
    if meta.ending.is_none() && meta.state != SessionState::Killed {
        let mut projected = meta.clone();
        let projection = replay_lifecycle(store, sid, &mut projected).and_then(|mut replay| {
            if let Some(finish) = replay.result_finish(&projected, sid)? {
                replay.finish(&mut projected, &finish, None);
            }
            Ok(projected)
        });
        match projection {
            Ok(projected) => meta = projected,
            Err(error) => tracing::warn!(sid, %error, "cannot replay session before kill"),
        }
    }
    let runs = meta.state != SessionState::Killed;
    if runs {
        meta.ending = Some(reason.to_owned());
    }
    let Some(reason) = meta.ending.clone() else {
        return Ok((false, meta));
    };
    let mut dropped = BTreeMap::new();
    kill_live_rows(&mut meta, &mut dropped);
    store.write_meta(sid, &meta)?;
    let logged = log_kill(store, hub, sid, &mut meta, &mut dropped, &reason).and_then(|()| {
        meta.ending = None;
        store.write_meta(sid, &meta)
    });
    if let Err(e) = logged {
        tracing::warn!(sid, error = %e, "the kill is not on the session's log yet");
    }
    Ok((runs, meta))
}

fn kill_live_rows(meta: &mut SessionMeta, dropped: &mut BTreeMap<String, usize>) {
    for (id, agent) in &mut meta.agents {
        agent.retry = None;
        if let Some(notice) = &mut agent.notice {
            notice.delivered();
        }
        if let Some(status) = agent.status {
            agent.stop_cause.get_or_insert_with(|| {
                finish_cause(
                    status,
                    context_handoff(id, agent.handoff_triggered, &meta.config),
                )
            });
            continue;
        }
        let status = if agent.native.is_some() {
            AgentStatus::Orphaned
        } else {
            AgentStatus::Killed
        };
        agent.status = Some(status);
        agent.pending = PendingTransition::None;
        agent.stop_cause = Some(finish_cause(status, false));
        agent.held = 0;
        let queue = std::mem::take(&mut agent.queue);
        let inputs = queue.iter().filter(|entry| entry.is_work()).count();
        dropped.insert(id.clone(), inputs);
    }
    meta.state = SessionState::Killed;
    meta.stop_cause = Some(StopCause::Interrupted);
}

#[derive(Default)]
struct KillHistory {
    finished: HashMap<String, AgentFinished>,
    killed: bool,
    result_needs_finish: bool,
    result_cause: Option<StopCause>,
}

impl KillHistory {
    fn record(&mut self, event: &Event, details: &EventDetails) {
        let reopened = match event {
            Event::TurnStarted(start) => Some(&start.agent_id),
            Event::AgentInput(input) if !input.injected => Some(&input.agent_id),
            Event::SessionState(change) => {
                self.killed = change.state == SessionState::Killed;
                details.revived.as_ref()
            }
            Event::SessionResult(_) => {
                self.result_cause = details.result_cause;
                self.result_needs_finish = !self.finished.contains_key(task::ROOT_AGENT);
                None
            }
            Event::AgentFinished(end) => {
                if end.agent_id == task::ROOT_AGENT {
                    self.result_needs_finish = false;
                }
                self.finished.insert(end.agent_id.clone(), end.clone());
                None
            }
            _ => None,
        };
        if let Some(id) = reopened {
            self.finished.remove(id);
            if id == task::ROOT_AGENT {
                self.result_needs_finish = false;
            }
        }
    }
}

/// Appends to the log what it lacks of a killed session's end: each agent
/// that ended with it, with the queued inputs `dropped` for it, then the
/// state.
fn log_kill(
    store: &dyn Store,
    hub: &EventHub,
    sid: &str,
    meta: &mut SessionMeta,
    dropped: &mut BTreeMap<String, usize>,
    reason: &str,
) -> Result<(), StoreError> {
    let mut history = KillHistory::default();
    let mut replay = LifecycleReplay::new(meta);
    let previous = meta.applied_seq;
    let mut last = 0;
    store.scan_records(sid, None, &mut |frame, details| {
        last = frame.seq;
        if (last > previous
            || matches!(
                &*frame.r#type,
                "agent.finished"
                    | "session.state"
                    | "turn.started"
                    | "agent.input"
                    | "session.result"
            ))
            && let Ok(event) = Event::decode(&frame.r#type, &frame.data)
        {
            history.record(&event, &details);
            if last > previous {
                meta.applied_seq = last;
                replay.apply(meta, event, details);
            }
        }
        true
    })?;
    if last < previous {
        return Err(StoreError::Corrupt {
            path: PathBuf::from(sid).join("events.jsonl"),
            detail: format!("log ends at {last} before sequence {previous}"),
        });
    }
    let KillHistory {
        finished,
        killed,
        result_needs_finish,
        result_cause,
    } = history;
    for (id, end) in &finished {
        if let Some(row) = meta.agents.get_mut(id) {
            apply_finish(row, end, &meta.config);
        }
    }
    meta.applied_seq = last;
    kill_live_rows(meta, dropped);
    if result_needs_finish && let Some(root) = meta.agents.get_mut(task::ROOT_AGENT) {
        let handoff = context_handoff(task::ROOT_AGENT, root.handoff_triggered, &meta.config);
        root.status = Some(AgentStatus::Completed);
        root.stop_cause =
            Some(result_cause.unwrap_or_else(|| finish_cause(AgentStatus::Completed, handoff)));
        root.pending = PendingTransition::None;
        // A retry after the finish append sees no outstanding result.
        store.write_meta(sid, meta)?;
    }
    let mut events = Vec::new();
    for (id, agent) in &meta.agents {
        let Some(status) = agent.status else {
            continue;
        };
        let result = id == task::ROOT_AGENT && result_needs_finish;
        if !result && !matches!(status, AgentStatus::Killed | AgentStatus::Orphaned) {
            continue;
        }
        if !finished.contains_key(id) {
            events.push(Event::AgentFinished(AgentFinished {
                agent_id: id.clone(),
                status,
                stop_cause: agent.stop_cause,
                message: (status == AgentStatus::Killed).then(|| "session killed".to_owned()),
            }));
        }
        if let Some(inputs) = dropped.get(id).filter(|inputs| **inputs > 0) {
            events.push(Event::Log(Log {
                level: "info".to_owned(),
                message: format!("agent {id} is terminal; {inputs} queued input(s) discarded"),
            }));
        }
    }
    if !killed {
        events.push(Event::SessionState(SessionStateChange {
            state: SessionState::Killed,
            stop_cause: meta.stop_cause,
            reason: Some(reason.to_owned()),
        }));
    }
    for event in &events {
        let frame = store.append_event(sid, event)?;
        meta.applied_seq = frame.seq;
        hub.publish(&frame);
    }
    Ok(())
}

/// The wire delivery class an engine-layer steer class maps onto.
fn steer_delivery(class: SteerClass) -> Delivery {
    match class {
        SteerClass::Injected => Delivery::Injected,
        SteerClass::Queued => Delivery::Queued,
        SteerClass::Relayed => Delivery::Relayed,
    }
}

/// Whether a definition name matches `[a-z0-9_-]{1,64}`.
fn valid_definition_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
}

/// Checks a definition `tools` list against an engine's restriction
/// surface: the engine must have one, and every entry must be on its
/// standard allowlist and off its containment list.
fn validate_tools(
    engine: &str,
    adapter: Option<&dyn Engine>,
    tools: &[String],
) -> Result<(), String> {
    let Some(surface) = adapter.and_then(Engine::tool_surface) else {
        return Err(format!("engine {engine} has no tool-restriction mechanism"));
    };
    if tools.is_empty() {
        return Err("the list must not be empty".to_owned());
    }
    for tool in tools {
        if surface.containment.contains(&tool.as_str()) {
            return Err(format!("{tool} is a containment entry and never grantable"));
        }
        if !surface.standard.contains(&tool.as_str()) {
            return Err(format!(
                "{tool} is outside the {engine} standard tool surface"
            ));
        }
    }
    Ok(())
}

/// Rejects malformed egress entries while the caller can still fix them,
/// naming the offending field: the legacy `egress_extra` and the policy's
/// `allow` take the allow grammar, `deny` the deny grammar.
fn validate_egress(spec: &SessionCreate) -> Result<(), SessionError> {
    let invalid = |field, detail| SessionError::InvalidEgress { field, detail };
    for entry in spec.egress_extra.iter().flatten() {
        ctx_wire::egress::validate_allow_entry(entry).map_err(|e| invalid("egress_extra", e))?;
    }
    if let Some(egress) = &spec.egress {
        for entry in &egress.allow {
            ctx_wire::egress::validate_allow_entry(entry)
                .map_err(|e| invalid("egress.allow", e))?;
        }
        for entry in &egress.deny {
            ctx_wire::egress::validate_deny_entry(entry).map_err(|e| invalid("egress.deny", e))?;
        }
    }
    Ok(())
}

/// Rejects an external workspace that is not there. It is mounted, never
/// created: a bad path would otherwise surface as a Docker mount failure on
/// the first turn.
async fn check_workspace(workspace: &str) -> Result<(), SessionError> {
    if !Path::new(workspace).is_absolute() {
        return Err(SessionError::InvalidWorkspace {
            detail: format!("{workspace} is not an absolute path"),
        });
    }
    let checked = workspace.to_owned();
    let is_dir = tokio::task::spawn_blocking(move || Path::new(&checked).is_dir())
        .await
        .map_err(|_| SessionError::Internal {
            detail: "workspace check task failed".to_owned(),
        })?;
    if !is_dir {
        return Err(SessionError::InvalidWorkspace {
            detail: format!("{workspace} is not an existing directory"),
        });
    }
    Ok(())
}

/// Rejects invalid session policies while the caller can still fix them.
fn validate_policies(spec: &SessionCreate) -> Result<(), SessionError> {
    let Some(policies) = &spec.policies else {
        return Ok(());
    };
    // The gateable operation set is closed; everything else runs at a
    // fixed mode, so naming it in the map is a caller error.
    if let Some(approval) = &policies.approval {
        for op in approval.ops.keys() {
            if !matches!(op.as_str(), "spawn" | "send" | "stop" | "notify" | "fetch") {
                return Err(SessionError::InvalidPolicy {
                    detail: format!("operation {op} cannot be approval-gated"),
                });
            }
        }
        if approval.deny_after_s == Some(0) {
            return Err(SessionError::InvalidPolicy {
                detail: "approval deny_after_s must be positive".to_owned(),
            });
        }
        if approval.deny_after_s.is_some() && approval.on_timeout == ApprovalTimeout::Deny {
            return Err(SessionError::InvalidPolicy {
                detail: "approval deny_after_s requires on_timeout: wait".to_owned(),
            });
        }
    }
    if let Some(question) = &policies.question
        && question.ttl_s == Some(0)
    {
        return Err(SessionError::InvalidPolicy {
            detail: "question ttl_s must be positive".to_owned(),
        });
    }
    if let Some(bridge) = &policies.bridge
        && bridge.block_s == 0
    {
        return Err(SessionError::InvalidPolicy {
            detail: "bridge block_s must be positive".to_owned(),
        });
    }
    if let Some(ContextBudgetPolicy::On(budget)) = &policies.context_budget
        && let Err(detail) = budget.validate()
    {
        return Err(SessionError::InvalidPolicy { detail });
    }
    // NaN fails both comparisons, so it is rejected here too.
    if !(policies.carry_budget > 0.0 && policies.carry_budget < 1.0) {
        return Err(SessionError::InvalidPolicy {
            detail: format!(
                "carry_budget must be in (0, 1), got {}",
                policies.carry_budget
            ),
        });
    }
    // 31 days covers the longest reset cycle a limit can report.
    if !(1..=2_678_400).contains(&policies.rate_limit_wait_max_s) {
        return Err(SessionError::InvalidPolicy {
            detail: format!(
                "rate_limit_wait_max_s must be in [1, 2678400], got {}",
                policies.rate_limit_wait_max_s
            ),
        });
    }
    Ok(())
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
