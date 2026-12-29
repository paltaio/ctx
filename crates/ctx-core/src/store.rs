//! The session store: directory layout, the `meta.json` projection, and the
//! append-only event log that backfill and post-mortem read from.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::{FileExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use serde::{Deserialize, Serialize};

use crate::kits::ResolvedKit;
use crate::profiles::ShadowMap;
use ctx_engine::{ShadowKind, StopCause, TurnUsage};
use ctx_sandbox::grant_to_sandbox_user;
use ctx_wire::wire::{AgentStatus, Event, EventFrame, Lineage, SessionCreate, SessionState};

const META_FILE: &str = "meta.json";
const META_TMP: &str = "meta.json.tmp";
const EVENTS_FILE: &str = "events.jsonl";
const RAW_DIR: &str = "raw";

pub(crate) use ctx_sandbox::{ENGINE_DIR, RUN_DIR, SESSIONS_DIR, WORKSPACE_DIR, valid_name};

/// A store-level failure, carrying the path it happened at.
#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    #[error("session {sid} not found")]
    NotFound { sid: String },
    #[error("session {sid} already exists")]
    Exists { sid: String },
    #[error("invalid name {name:?}")]
    InvalidName { name: String },
    #[error("io error at {}", path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("invalid json in {}", path.display())]
    Json {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("corrupt record in {}: {detail}", path.display())]
    Corrupt { path: PathBuf, detail: String },
}

impl StoreError {
    pub(crate) fn is_io(&self) -> bool {
        match self {
            Self::Io { .. } => true,
            Self::Json { source, .. } => source.is_io(),
            _ => false,
        }
    }
}

fn io_err(path: &Path, source: io::Error) -> StoreError {
    StoreError::Io {
        path: path.to_owned(),
        source,
    }
}

fn json_err(path: &Path, source: serde_json::Error) -> StoreError {
    StoreError::Json {
        path: path.to_owned(),
        source,
    }
}

/// The `meta.json` projection: the `session.create` snapshot, the current
/// state, and the agent table. Updated on state transitions; the event log,
/// not this file, is the source of truth.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionMeta {
    pub config: SessionCreate,
    pub state: SessionState,
    /// The last event sequence reflected in this projection.
    #[serde(default)]
    pub applied_seq: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_cause: Option<StopCause>,
    #[serde(default)]
    pub agents: BTreeMap<String, AgentMeta>,
    /// The engine-binary version pinned per engine, resolved once at
    /// session creation and mounted by every sandbox the session
    /// creates.
    #[serde(default)]
    pub pins: BTreeMap<String, String>,
    /// The kit resolved at session creation: its manifest snapshot,
    /// which the session reads for its whole life.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kit: Option<ResolvedKit>,
    /// The id of the API key whose connection created the session;
    /// absent for host-authority creates. Immutable for the session's
    /// life, and the input for per-key session visibility.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner: Option<String>,
    /// The session's ancestry, present exactly for forks and immutable
    /// for the session's life: the parent sid, the resolved boundary
    /// seq in the parent's log, and who took the fork. Exposed on
    /// `session.attach` ok data and `session.list` rows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lineage: Option<Lineage>,
    /// The reason of a kill that is not whole yet, written with the state
    /// `killed` and dropped once the log holds the kill. A start that finds
    /// one finishes that kill.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ending: Option<String>,
}

impl SessionMeta {
    /// Whether nothing of the session runs or goes on by itself any more. A
    /// killed one is over. A completed one is unless a live agent has work
    /// outstanding; one that only waits for a message does not count. A
    /// root that failed leaves its children as they are. An interrupted
    /// child with no outstanding work is idle.
    /// A failed session whose root has not finished is one whose log broke,
    /// which stopped every turn. When the log broke after the root had
    /// finished, the row looks like that of a root that failed, so a live
    /// child keeps the session from being over until a kill.
    pub fn is_over(&self) -> bool {
        let mut agents = self.agents.values();
        match self.state {
            SessionState::Killed => true,
            SessionState::Completed => !agents.any(AgentMeta::outstanding),
            SessionState::Failed => {
                let root = |agent: &AgentMeta| agent.parent_id.is_none() && agent.live();
                self.agents.values().any(root) || !agents.any(AgentMeta::active)
            }
            _ => false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StoredNotice {
    Pending(String),
    Delivered(String),
}

impl StoredNotice {
    pub(crate) fn text(&self) -> &str {
        match self {
            Self::Pending(text) | Self::Delivered(text) => text,
        }
    }

    pub(crate) fn delivered(&mut self) {
        if let Self::Pending(text) = self {
            *self = Self::Delivered(std::mem::take(text));
        }
    }
}

/// Work left between two lifecycle events.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PendingTransition {
    #[default]
    None,
    Interrupted,
    AwaitingResult,
}

impl Serialize for PendingTransition {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(None)?;
        match self {
            Self::None => {}
            Self::Interrupted => map.serialize_entry("interrupted", &true)?,
            Self::AwaitingResult => map.serialize_entry("awaiting_result", &true)?,
        }
        map.end()
    }
}

/// One agent's row in the meta projection, keyed by agent id.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "AgentMetaCompat")]
pub struct AgentMeta {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_id: Option<String>,
    pub engine: String,
    pub model: String,
    /// The agent's engine-opaque reasoning effort, bound at creation
    /// and rebindable by sends exactly as the model is; restored on
    /// adoption so it survives a daemon restart.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
    /// The agent definition applied at spawn, with its resolved fields
    /// below; restored on adoption so later execs re-arm the tools,
    /// turn-cap seed, and per-agent prologue extra.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub definition: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_turns: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt_extra: Option<String>,
    pub depth: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<AgentStatus>,
    #[serde(default)]
    pub handoff_triggered: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_cause: Option<StopCause>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        rename = "notice_state"
    )]
    pub notice: Option<StoredNotice>,
    #[serde(flatten)]
    pub pending: PendingTransition,
    /// Engine-native session ids keyed by engine id: each engine the
    /// agent has run on keeps a resumable session.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub engine_sessions: BTreeMap<String, String>,
    /// The event-log seq through which each engine's native session
    /// holds this agent's history - a delivered carry's range end or a
    /// crediting turn end, whichever is later - keyed by engine id; a
    /// switch carry bridges the events past the target engine's mark.
    /// Restored on adoption so a switch-back after a daemon restart
    /// still bridges correctly.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub engine_marks: BTreeMap<String, u64>,
    /// Engine invocations used, counted against `max_turns_per_agent`;
    /// restored on adoption so the cap survives a daemon restart.
    #[serde(default)]
    pub turns_used: u32,
    /// Cost accumulated across turns, counted against `max_budget_usd`;
    /// restored on adoption so the cap survives a daemon restart.
    #[serde(default)]
    pub spent_usd: f64,
    /// The native-node descriptor, present exactly on observe-only rows
    /// whose `agent.started` carried source `native`. A row still open
    /// here at adoption closes `orphaned`: its engine process died with
    /// the previous daemon.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native: Option<NativeMeta>,
    /// Conversation-boundary fork anchors, appended per settled root
    /// turn and kept for the session's life; restored on adoption so
    /// forks resolve boundaries across daemon restarts. Only the root
    /// agent's row carries any.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub anchors: Vec<ForkAnchor>,
    /// The engine-reported session totals at the agent's last settled
    /// turn, keyed by engine id like `engine_sessions`. Engine-opaque:
    /// stored as the adapter returned it and handed back on the next
    /// turn of the same engine session. Restored on adoption.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub usage_baselines: BTreeMap<String, UsageBaseline>,
    /// Accepted input not yet drained into a turn, in accept order. A
    /// completed or failed agent keeps it for its next life; restored on
    /// adoption so it survives a daemon restart. A row stored with a
    /// `pending_rebind`, the single rebind slot older metas carry, reads
    /// it as a binding entry at the tail; it is never written.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub queue: Vec<QueuedInput>,
    /// The agent's scheduled retry, present while one is pending. It
    /// survives a daemon restart: the next start adopts the session and
    /// re-arms it at its due time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry: Option<RetryMeta>,
    /// Seconds charged against the session's `rate_limit_wait_max_s`
    /// since the agent's last completed turn; restored on adoption.
    #[serde(default, skip_serializing_if = "is_default")]
    pub rate_waited_s: u64,
    /// Rate-limit waits with no usable reset since the agent's last
    /// completed turn, each one step of the backoff schedule; restored
    /// on adoption.
    #[serde(default, skip_serializing_if = "is_default")]
    pub rate_backoff: u32,
    /// Seconds charged to capacity waits since the agent's last
    /// completed turn; restored on adoption.
    #[serde(default, skip_serializing_if = "is_default")]
    pub overload_waited_s: u64,
    /// Capacity waits scheduled since the agent's last completed turn,
    /// each one step of the capacity backoff; restored on adoption.
    #[serde(default, skip_serializing_if = "is_default")]
    pub overload_backoff: u32,
    /// The agent's last turn that carried input, written with the queue it
    /// drained and dropped when that input goes back to the queue. An
    /// agent stored without one is only nudged after a restart, until its
    /// next input.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_turn: Option<InputTurnMeta>,
    /// How many entries at the head of `queue` an interrupted wait left
    /// there: they start no turn of their own.
    #[serde(default, skip_serializing_if = "is_default")]
    pub held: usize,
    /// The seqs of the root's `usage` events past its newest anchor whose
    /// turns never reached the engine or were cut without an anchor, each
    /// stored ahead of its event. A fork does not take one for a
    /// conversation boundary.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unanchored: Vec<u64>,
}

impl AgentMeta {
    /// Whether the agent is one the daemon runs turns for, and unfinished.
    pub(crate) fn live(&self) -> bool {
        self.status.is_none() && self.native.is_none()
    }

    pub(crate) fn cancel_retry(&mut self, refund: CancelledRetry) {
        self.retry = None;
        self.turns_used = refund.turns_used;
        self.rate_waited_s = refund.rate_waited_s;
        self.rate_backoff = refund.rate_backoff;
        self.overload_waited_s = refund.overload_waited_s;
        self.overload_backoff = refund.overload_backoff;
        self.held = refund.held;
        self.input_turn = refund.input_turn;
        if let Some(queue) = refund.queue {
            self.queue = queue;
        }
        for entry in self.queue.iter_mut().filter(|entry| entry.rest) {
            entry.binding = None;
            entry.rest = false;
        }
    }

    pub(crate) fn active(&self) -> bool {
        self.live() && (self.pending != PendingTransition::Interrupted || self.outstanding())
    }

    /// Whether the agent is live and has a retry pending or input queued
    /// that starts a turn.
    fn outstanding(&self) -> bool {
        let mut queued = self.queue.iter().skip(self.held);
        self.live() && (self.retry.is_some() || queued.any(QueuedInput::is_work))
    }
}

/// Which turn last carried an agent's input. That input goes out again,
/// read back from the rows the turn listed, when a later nudge turn does
/// not reach the engine: before any turn has completed, in any case; from
/// then on, only when the engine's conversation is gone.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputTurnMeta {
    /// The seq of its `turn.started`.
    pub seq: u64,
    /// The seqs it listed without sending their text: terminal notices a
    /// join had delivered. Their rows still hold the text.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub joined: Vec<u64>,
    /// Whether a turn has completed since.
    #[serde(default, skip_serializing_if = "is_default")]
    pub completed: bool,
}

/// A pending retry as the agent row records it. The nudge its turn
/// resumes with follows from `kind`; a kind this build does not know is
/// dropped at adoption.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetryMeta {
    /// What the retry waits out: `rate_limit` for a rate-limit wait,
    /// `overload` for a capacity wait, `failover` for a switch to the
    /// fallback profile once the session's other turns have ended.
    pub kind: String,
    /// When the retry fires, as wall-clock unix milliseconds. For
    /// `failover`, when the wait began.
    pub due_ms: i64,
    /// The seconds the wait charged to its kind's counter,
    /// `rate_waited_s` or `overload_waited_s`, refunded when an
    /// interrupt cancels it.
    pub charged_s: u64,
    /// How many entries at the head of the agent's `queue` never reached
    /// the engine. The retry sends as many of them as fit one input in
    /// place of the nudge, and the rest follows as queued input. Zero, also
    /// when absent, is a nudge.
    #[serde(default, skip_serializing_if = "is_default")]
    pub undelivered: usize,
    /// The nudge the retry repeats, because it never reached the engine:
    /// `continuation`, `handoff`, or `result` for the demand of a result.
    /// Absent, or not known to this build, is the nudge of `kind`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nudge: Option<String>,
}

fn is_default<T: Default + PartialEq>(value: &T) -> bool {
    *value == T::default()
}

/// The payload of a repeat wait and whether the parent needs a queued copy.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChildNotice {
    pub text: String,
    pub notify_parent: bool,
}

/// Wait accounting and held input after cancelling a pending retry.
#[derive(Debug, Serialize, Deserialize)]
pub struct CancelledRetry {
    pub turns_used: u32,
    pub rate_waited_s: u64,
    pub rate_backoff: u32,
    pub overload_waited_s: u64,
    pub overload_backoff: u32,
    pub held: usize,
    /// The queue after returning undelivered input, if its checkpoint failed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub queue: Option<Vec<QueuedInput>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_turn: Option<InputTurnMeta>,
}

/// Recovery data stored beside the public frame.
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct EventDetails {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result_cause: Option<StopCause>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub handoff_triggered: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cancelled_retry: Option<CancelledRetry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub child_notice: Option<ChildNotice>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opening_input: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage_baseline: Option<(String, UsageBaseline)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revived: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fork_anchor: Option<ForkAnchor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_session: Option<String>,
}

#[derive(Serialize, Deserialize)]
struct StoredEvent {
    #[serde(flatten)]
    frame: EventFrame,
    #[serde(flatten)]
    details: EventDetails,
}

impl StoredEvent {
    fn read(line: &[u8], path: &Path) -> Result<Self, StoreError> {
        let mut record: Self = serde_json::from_slice(line).map_err(|e| json_err(path, e))?;
        // Older finish records kept the notice inside the payload.
        if record.frame.r#type == "agent.finished"
            && let Some(data) = record.frame.data.as_object_mut()
            && let Some(notice) = data.remove("child_notice")
            && record.details.child_notice.is_none()
        {
            record.details.child_notice =
                Some(serde_json::from_value(notice).map_err(|e| json_err(path, e))?);
        }
        Ok(record)
    }
}

/// One queue entry. Its text is verbatim, any `[ctx] ` harness prefix
/// included, and the entry is queued input exactly when the text is
/// non-empty. Two entries carry no input: a binding entry, empty text
/// with a `binding`, queued by a request that carried a binding and no
/// text; and a join tombstone, empty text with a `seq`, left where a
/// join consumed a queued terminal notice.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueuedInput {
    pub text: String,
    /// The event-log seq of the entry's `agent.input` row; absent on
    /// binding entries and on entries from metas written without seqs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seq: Option<u64>,
    /// The binding the entry's turn runs on, resolved at accept, or that of
    /// the batch under `rest`; absent means the entry runs on whatever
    /// binding its batch runs on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub binding: Option<Binding>,
    /// Whether the entry is left over from a split batch, one that did not
    /// fit one input whole. It holds the binding the batch ran on, however
    /// it was accepted. An operator who interrupts the agent, or moves it
    /// off an engine that failed it, takes such entries along as if the
    /// batch had stayed whole.
    #[serde(default, skip_serializing_if = "is_default")]
    pub rest: bool,
}

impl QueuedInput {
    /// Whether the entry is queued input, as opposed to a binding entry
    /// or a join tombstone.
    pub fn is_work(&self) -> bool {
        !self.text.is_empty()
    }
}

/// An engine's reported session totals, bound to the engine-native
/// session id they were reported for.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UsageBaseline {
    /// The engine-native session id.
    pub session: String,
    pub totals: TurnUsage,
}

/// One conversation boundary of the session's main conversation: a
/// settled root-agent turn, stamped as the settle's last act so a fork
/// can resolve to it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ForkAnchor {
    /// The last event-log seq the log held at the settle, at or past
    /// the turn's `usage` events.
    pub seq: u64,
    /// The engine that ran the turn.
    pub engine: String,
    /// The model that ran the turn.
    pub model: String,
    /// The engine-native session id current at the settle. Present,
    /// with the rest of the native extension, only when the turn
    /// settled clean and the adapter resolved a native transcript.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_session: Option<String>,
    /// The native transcript's path relative to the session's
    /// engine-state dir, opaque to everything but the adapter that
    /// resolved it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<PathBuf>,
    /// The transcript's byte length at the settle.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes: Option<u64>,
    /// The SHA-256 hex digest of exactly those bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// The engine-reported session totals as of `native_session` at the
    /// settle, carried with the native extension so a native fork
    /// starts from the totals its planted prefix already holds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage_baseline: Option<TurnUsage>,
}

/// What an observe-only native node carries beyond an ordinary agent
/// row; the row's `engine` and `model` name the engine whose stream
/// reported it and the model it reported, empty when none was.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeMeta {
    /// The engine's label for the node.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// The workflow phase the node runs, where the engine attributes
    /// phases.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase_index: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase_title: Option<String>,
}

/// An engine, model, and effort an agent's turn runs on.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Binding {
    pub engine: String,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
}

/// The readable shapes of an agent row's engine sessions: the map, or
/// the scalar metas held before sessions were kept per engine.
#[derive(Deserialize)]
#[serde(untagged)]
enum EngineSessionsCompat {
    Map(BTreeMap<String, String>),
    Scalar(Option<String>),
}

impl Default for EngineSessionsCompat {
    fn default() -> Self {
        Self::Map(BTreeMap::new())
    }
}

/// The stored shape of one agent row. A meta written before sessions were
/// kept per engine holds a scalar `engine_session`; it keys under the
/// agent's engine.
#[derive(Deserialize)]
struct AgentMetaCompat {
    #[serde(default)]
    parent_id: Option<String>,
    engine: String,
    model: String,
    #[serde(default)]
    effort: Option<String>,
    #[serde(default)]
    definition: Option<String>,
    #[serde(default)]
    tools: Option<Vec<String>>,
    #[serde(default)]
    max_turns: Option<u32>,
    #[serde(default)]
    system_prompt_extra: Option<String>,
    depth: u32,
    #[serde(default)]
    status: Option<AgentStatus>,
    #[serde(default)]
    handoff_triggered: bool,
    #[serde(default)]
    stop_cause: Option<StopCause>,
    #[serde(default)]
    notice_state: Option<StoredNotice>,
    #[serde(default)]
    notice: Option<String>,
    #[serde(default)]
    pending_notice_delivery: Option<bool>,
    #[serde(default)]
    awaiting_result: bool,
    #[serde(default)]
    interrupted: bool,
    #[serde(default, alias = "engine_session")]
    engine_sessions: EngineSessionsCompat,
    #[serde(default)]
    engine_marks: BTreeMap<String, u64>,
    #[serde(default)]
    pending_rebind: Option<Binding>,
    #[serde(default)]
    turns_used: u32,
    #[serde(default)]
    spent_usd: f64,
    #[serde(default)]
    native: Option<NativeMeta>,
    #[serde(default)]
    anchors: Vec<ForkAnchor>,
    #[serde(default)]
    usage_baselines: BTreeMap<String, UsageBaseline>,
    #[serde(default)]
    queue: Vec<QueuedInput>,
    #[serde(default)]
    retry: Option<RetryMeta>,
    #[serde(default)]
    rate_waited_s: u64,
    #[serde(default)]
    rate_backoff: u32,
    #[serde(default)]
    overload_waited_s: u64,
    #[serde(default)]
    overload_backoff: u32,
    #[serde(default)]
    input_turn: Option<InputTurnMeta>,
    #[serde(default)]
    held: usize,
    #[serde(default)]
    unanchored: Vec<u64>,
}

impl TryFrom<AgentMetaCompat> for AgentMeta {
    type Error = &'static str;

    fn try_from(raw: AgentMetaCompat) -> Result<Self, Self::Error> {
        let notice = match (
            raw.notice_state,
            raw.notice,
            raw.pending_notice_delivery.unwrap_or_default(),
        ) {
            (None, Some(text), true) => Some(StoredNotice::Pending(text)),
            (None, Some(text), false) => Some(StoredNotice::Delivered(text)),
            (state, None, false) => state,
            _ => return Err("invalid notice state"),
        };
        let engine_sessions = match raw.engine_sessions {
            EngineSessionsCompat::Map(map) => map,
            EngineSessionsCompat::Scalar(Some(id)) => BTreeMap::from([(raw.engine.clone(), id)]),
            EngineSessionsCompat::Scalar(None) => BTreeMap::new(),
        };
        let mut queue = raw.queue;
        if let Some(binding) = raw.pending_rebind {
            queue.push(QueuedInput {
                binding: Some(binding),
                ..QueuedInput::default()
            });
        }
        let pending = match raw.status {
            None if raw.interrupted && raw.native.is_none() => PendingTransition::Interrupted,
            Some(AgentStatus::Completed)
                if raw.awaiting_result && raw.parent_id.is_none() && raw.native.is_none() =>
            {
                PendingTransition::AwaitingResult
            }
            _ => PendingTransition::None,
        };
        Ok(Self {
            parent_id: raw.parent_id,
            engine: raw.engine,
            model: raw.model,
            effort: raw.effort,
            definition: raw.definition,
            tools: raw.tools,
            max_turns: raw.max_turns,
            system_prompt_extra: raw.system_prompt_extra,
            depth: raw.depth,
            status: raw.status,
            handoff_triggered: raw.handoff_triggered,
            stop_cause: raw.stop_cause,
            notice,
            pending,
            engine_sessions,
            engine_marks: raw.engine_marks,
            turns_used: raw.turns_used,
            spent_usd: raw.spent_usd,
            native: raw.native,
            anchors: raw.anchors,
            usage_baselines: raw.usage_baselines,
            queue,
            retry: raw.retry,
            rate_waited_s: raw.rate_waited_s,
            rate_backoff: raw.rate_backoff,
            overload_waited_s: raw.overload_waited_s,
            overload_backoff: raw.overload_backoff,
            input_turn: raw.input_turn,
            held: raw.held,
            unanchored: raw.unanchored,
        })
    }
}

/// The result of enumerating the store: readable sessions, plus entries
/// that could not be read as sessions.
#[derive(Debug, Default)]
pub struct SessionListing {
    /// Sessions with readable meta, ordered by id.
    pub sessions: Vec<(String, SessionMeta)>,
    /// Entries under `sessions/` that are not readable sessions.
    pub errors: Vec<(String, StoreError)>,
}

/// A verbatim engine-stream log for one turn under `raw/`.
pub struct RawTurn {
    path: PathBuf,
    out: Box<dyn Write + Send>,
}

impl std::fmt::Debug for RawTurn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RawTurn")
            .field("path", &self.path)
            .finish_non_exhaustive()
    }
}

impl RawTurn {
    /// A log written to `out`; errors name `path`.
    pub fn new(path: PathBuf, out: impl Write + Send + 'static) -> Self {
        Self {
            path,
            out: Box::new(out),
        }
    }

    /// Appends one verbatim line.
    ///
    /// # Errors
    ///
    /// Returns an error if the write fails.
    pub fn append_line(&mut self, line: &str) -> Result<(), StoreError> {
        let mut buf = Vec::with_capacity(line.len() + 1);
        buf.extend_from_slice(line.as_bytes());
        buf.push(b'\n');
        self.out.write_all(&buf).map_err(|e| io_err(&self.path, e))
    }
}

/// Fronts the filesystem store so an alternative backend can exist later.
/// Not public API in v1.
pub trait Store: Send + Sync {
    /// Materializes a new session's directory layout and writes its meta.
    /// Each entry `shadow` holds for one of the session's engines gets its
    /// target in that engine's state dir.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::Exists`] when the session already exists.
    fn create_session(
        &self,
        sid: &str,
        meta: &SessionMeta,
        shadow: &ShadowMap,
    ) -> Result<(), StoreError>;

    /// Reads a session's meta projection.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::NotFound`] when the session does not exist.
    fn read_meta(&self, sid: &str) -> Result<SessionMeta, StoreError>;

    /// Establishes a replay boundary while the caller owns the session.
    fn read_checkpoint(&self, sid: &str) -> Result<SessionMeta, StoreError> {
        self.read_meta(sid)
    }

    /// Rewrites a session's meta projection atomically: a crash never
    /// leaves a torn `meta.json`.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::NotFound`] when the session does not exist.
    fn write_meta(&self, sid: &str, meta: &SessionMeta) -> Result<(), StoreError>;

    /// Appends one event to the session log, allocating the next seq
    /// (gapless, starting at 1). The line is on disk when this returns, so
    /// the caller may then emit the event live.
    ///
    /// # Errors
    ///
    /// Returns an error if the append did not reach the file; the event
    /// must not be emitted.
    fn append_event(&self, sid: &str, event: &Event) -> Result<EventFrame, StoreError> {
        self.append_record(sid, event, EventDetails::default())
    }

    /// Stores the optional child notice in the same record as the finish.
    fn append_with_notice(
        &self,
        sid: &str,
        event: &Event,
        notice: Option<&ChildNotice>,
    ) -> Result<EventFrame, StoreError> {
        self.append_record(
            sid,
            event,
            EventDetails {
                child_notice: notice.cloned(),
                ..EventDetails::default()
            },
        )
    }

    /// Appends a frame with its private recovery data.
    fn append_record(
        &self,
        sid: &str,
        event: &Event,
        details: EventDetails,
    ) -> Result<EventFrame, StoreError>;

    /// Reads persisted events with `seq > after_seq`, in order.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::NotFound`] when the session does not exist,
    /// or [`StoreError::Corrupt`] when the log is damaged before its final
    /// record.
    fn events_after(&self, sid: &str, after_seq: u64) -> Result<Vec<EventFrame>, StoreError>;

    /// Streams persisted frames in log order, up to the log's length when
    /// called. The log lock is held only to read that length; appends
    /// proceed during the scan. `visit` returns false to stop.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::NotFound`] when the session does not exist,
    /// or an error when a line cannot be read or parsed.
    fn scan_events(
        &self,
        sid: &str,
        visit: &mut dyn FnMut(EventFrame) -> bool,
    ) -> Result<(), StoreError> {
        self.scan_records(sid, None, &mut |frame, _| visit(frame))
    }

    /// Streams validated history or the suffix after a stored sequence.
    fn scan_records(
        &self,
        sid: &str,
        after: Option<u64>,
        visit: &mut dyn FnMut(EventFrame, EventDetails) -> bool,
    ) -> Result<(), StoreError>;

    /// Streams the unapplied suffix while the caller owns the session.
    fn scan_unapplied(
        &self,
        sid: &str,
        after: u64,
        visit: &mut dyn FnMut(EventFrame) -> bool,
    ) -> Result<(), StoreError> {
        self.scan_records(sid, Some(after), &mut |frame, _| visit(frame))
    }

    /// Appends a recovery event after the caller has checked the log tail.
    fn append_recovered(&self, sid: &str, event: &Event) -> Result<EventFrame, StoreError> {
        self.append_event(sid, event)
    }

    /// Reports the seq of the last persisted event, or 0 for an empty log.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::NotFound`] when the session does not exist.
    fn last_seq(&self, sid: &str) -> Result<u64, StoreError>;

    /// Enumerates sessions; unreadable entries are reported in the listing
    /// instead of failing it.
    ///
    /// # Errors
    ///
    /// Returns an error only when the store root itself is unreadable.
    fn list_sessions(&self) -> Result<SessionListing, StoreError>;

    /// Removes a session's directory tree.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::NotFound`] when the session does not exist.
    fn delete_session(&self, sid: &str) -> Result<(), StoreError>;

    /// Opens the raw log for one turn, creating it if needed.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::NotFound`] when the session does not exist.
    fn create_raw_turn(&self, sid: &str, turn: &str) -> Result<RawTurn, StoreError>;

    /// Counts the session's raw turn logs, so a session picked up from
    /// the store continues turn numbering instead of appending into a
    /// previous run's files.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::NotFound`] when the session does not exist.
    fn raw_turn_count(&self, sid: &str) -> Result<u32, StoreError>;

    /// The session's runtime directory, where its sockets live; recreated
    /// (mode 0700) when missing.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::NotFound`] when the session does not exist.
    fn run_dir(&self, sid: &str) -> Result<PathBuf, StoreError>;

    /// The session's engine-state directory for one engine - the target
    /// of the engine's shadow-home symlinks, where its session-owned
    /// files are authored; recreated when missing.
    ///
    /// # Errors
    ///
    /// Returns [`StoreError::NotFound`] when the session does not exist
    /// and [`StoreError::InvalidName`] for an unsafe engine name.
    fn engine_state_dir(&self, sid: &str, engine: &str) -> Result<PathBuf, StoreError>;
}

/// The filesystem store under a state directory.
#[derive(Debug)]
pub struct FsStore {
    sessions_dir: PathBuf,
    logs: Mutex<HashMap<String, Arc<Mutex<Option<EventLog>>>>>,
}

impl FsStore {
    /// Opens a store rooted at the given state directory, creating its
    /// `sessions/` root if needed.
    ///
    /// # Errors
    ///
    /// Returns an error if the root cannot be created.
    pub fn open(state_dir: impl AsRef<Path>) -> Result<Self, StoreError> {
        let sessions_dir = state_dir.as_ref().join(SESSIONS_DIR);
        fs::create_dir_all(&sessions_dir).map_err(|e| io_err(&sessions_dir, e))?;
        Ok(Self {
            sessions_dir,
            logs: Mutex::new(HashMap::new()),
        })
    }

    fn session_dir(&self, sid: &str) -> Result<PathBuf, StoreError> {
        check_name(sid)?;
        Ok(self.sessions_dir.join(sid))
    }

    fn existing_session_dir(&self, sid: &str) -> Result<PathBuf, StoreError> {
        let dir = self.session_dir(sid)?;
        if dir.is_dir() {
            Ok(dir)
        } else {
            Err(StoreError::NotFound {
                sid: sid.to_owned(),
            })
        }
    }

    // Keep the global lock only while looking up or dropping the slot.
    // A read of an archived session leaves no cached file or lock behind.
    fn access_log<T>(
        &self,
        sid: &str,
        access: impl FnOnce(&mut Option<EventLog>, &Path) -> Result<T, StoreError>,
    ) -> Result<T, StoreError> {
        let dir = self.existing_session_dir(sid)?;
        let slot = {
            let mut logs = self.logs.lock().unwrap_or_else(PoisonError::into_inner);
            Arc::clone(logs.entry(sid.to_owned()).or_default())
        };
        let mut log = slot.lock().unwrap_or_else(PoisonError::into_inner);
        let result = access(&mut log, &dir);
        if log.is_none() {
            let mut logs = self.logs.lock().unwrap_or_else(PoisonError::into_inner);
            if Arc::strong_count(&slot) == 2 && logs.get(sid).is_some_and(|s| Arc::ptr_eq(s, &slot))
            {
                logs.remove(sid);
            }
        }
        result
    }

    fn inspect_log(&self, sid: &str) -> Result<(PathBuf, File, LogTail), StoreError> {
        self.access_log(sid, |slot, dir| {
            let path = dir.join(EVENTS_FILE);
            let mut file = File::open(&path).map_err(|e| io_err(&path, e))?;
            let tail = if let Some(log) = slot
                && log.tail.len == file.metadata().map_err(|e| io_err(&path, e))?.len()
            {
                log.tail
            } else {
                let tail = scan(&mut file, &path, sid)?;
                file.rewind().map_err(|e| io_err(&path, e))?;
                tail
            };
            Ok((path, file, tail))
        })
    }

    fn with_log<T>(
        &self,
        sid: &str,
        recovery: bool,
        f: impl FnOnce(&mut EventLog, &Path) -> Result<T, StoreError>,
    ) -> Result<T, StoreError> {
        self.access_log(sid, |slot, dir| {
            let log = match slot {
                Some(log) => log,
                None if recovery => return f(&mut EventLog::open(dir, sid, true)?, dir),
                None => slot.insert(EventLog::open(dir, sid, false)?),
            };
            let result = f(log, dir);
            if result.is_err() {
                *slot = None;
            }
            result
        })
    }

    fn log_snapshot(
        &self,
        sid: &str,
        after: u64,
    ) -> Result<Option<(PathBuf, File, LogTail)>, StoreError> {
        self.access_log(sid, |_, dir| {
            let path = dir.join(EVENTS_FILE);
            let file = match File::open(&path) {
                Ok(file) => file,
                Err(e) if e.kind() == io::ErrorKind::NotFound => {
                    if after == 0 {
                        return Ok(None);
                    }
                    return Err(StoreError::Corrupt {
                        path,
                        detail: format!("missing log at sequence {after}"),
                    });
                }
                Err(e) => return Err(io_err(&path, e)),
            };
            let tail = log_tail(&file, &path, sid)?;
            Ok(Some((path, file, tail)))
        })
    }

    fn load_meta(&self, sid: &str) -> Result<(SessionMeta, PathBuf, Vec<u8>), StoreError> {
        let dir = self.existing_session_dir(sid)?;
        let path = dir.join(META_FILE);
        let data = fs::read(&path).map_err(|e| {
            if e.kind() == io::ErrorKind::NotFound {
                StoreError::NotFound {
                    sid: sid.to_owned(),
                }
            } else {
                io_err(&path, e)
            }
        })?;
        let meta = serde_json::from_slice(&data).map_err(|e| json_err(&path, e))?;
        Ok((meta, path, data))
    }

    fn scan_suffix(
        &self,
        sid: &str,
        after: u64,
        visit: &mut dyn FnMut(EventFrame, EventDetails) -> bool,
    ) -> Result<(), StoreError> {
        let Some((path, mut file, tail)) = self.log_snapshot(sid, after)? else {
            return Ok(());
        };
        if tail.seq < after {
            return Err(StoreError::Corrupt {
                path,
                detail: format!("log ends at {} before sequence {after}", tail.seq),
            });
        }
        if tail.seq == after {
            return Ok(());
        }
        let start = if after == 0 {
            0
        } else {
            suffix_start(&file, &path, tail.len, tail.seq - after + 1)?
        };
        file.seek(SeekFrom::Start(start))
            .map_err(|e| io_err(&path, e))?;
        let mut expected = after.saturating_sub(1);
        for line in BufReader::new(file.take(tail.len - start)).split(b'\n') {
            let line = line.map_err(|e| io_err(&path, e))?;
            let StoredEvent { frame, details } = StoredEvent::read(&line, &path)?;
            expected += 1;
            if frame.sid != sid || frame.seq != expected {
                return Err(StoreError::Corrupt {
                    path,
                    detail: format!("expected {sid} sequence {expected}"),
                });
            }
            if expected > after && !visit(frame, details) {
                break;
            }
        }
        Ok(())
    }

    fn append(
        &self,
        sid: &str,
        event: &Event,
        details: EventDetails,
        recovery: bool,
    ) -> Result<EventFrame, StoreError> {
        self.with_log(sid, recovery, |log, dir| {
            let path = dir.join(EVENTS_FILE);
            let frame =
                EventFrame::new(sid, log.tail.seq + 1, event).map_err(|e| json_err(&path, e))?;
            let record = StoredEvent { frame, details };
            let mut line = serde_json::to_vec(&record).map_err(|e| json_err(&path, e))?;
            line.push(b'\n');
            log.file.write_all(&line).map_err(|e| io_err(&path, e))?;
            // sync_data persists the line's bytes and the size change needed
            // to read them back, so once this returns the record survives a
            // crash and the event may be emitted live.
            log.file.sync_data().map_err(|e| io_err(&path, e))?;
            log.tail.seq = record.frame.seq;
            log.tail.len += line.len() as u64;
            log.tail.size = log.tail.len;
            Ok(record.frame)
        })
    }
}

impl Store for FsStore {
    fn create_session(
        &self,
        sid: &str,
        meta: &SessionMeta,
        shadow: &ShadowMap,
    ) -> Result<(), StoreError> {
        let dir = self.session_dir(sid)?;
        let mut engines: BTreeSet<&str> = meta.config.profiles.keys().map(String::as_str).collect();
        engines.insert(&meta.config.engine);
        for engine in &engines {
            check_name(engine)?;
        }
        match fs::create_dir(&dir) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                return Err(StoreError::Exists {
                    sid: sid.to_owned(),
                });
            }
            Err(e) => return Err(io_err(&dir, e)),
        }
        for sub in [RAW_DIR, ENGINE_DIR] {
            let path = dir.join(sub);
            fs::create_dir(&path).map_err(|e| io_err(&path, e))?;
        }
        ensure_run_dir(&dir.join(RUN_DIR))?;
        // An external workspace path mounts in place of the session-owned
        // directory, so the latter exists only when nothing overrides it.
        if meta.config.workspace.is_none() {
            let path = dir.join(WORKSPACE_DIR);
            fs::create_dir(&path).map_err(|e| io_err(&path, e))?;
            grant_to_sandbox_user(&path);
        }
        for engine in &engines {
            let path = dir.join(ENGINE_DIR).join(engine);
            fs::create_dir(&path).map_err(|e| io_err(&path, e))?;
            grant_to_sandbox_user(&path);
            // The profile's shadow symlinks target these paths from inside
            // the container; a directory symlink cannot be mkdir'd through
            // while its target is missing, and a file target is touched so
            // an engine opening it through its symlink finds a real file.
            // The engine sees real entries here from its first turn.
            for entry in shadow.get(*engine).copied().unwrap_or_default() {
                let name = Path::new(entry.name);
                if entry.kind == ShadowKind::Dir {
                    create_granted(&path, name)?;
                } else {
                    if let Some(parent) = name.parent() {
                        create_granted(&path, parent)?;
                    }
                    let target = path.join(name);
                    File::create(&target).map_err(|e| io_err(&target, e))?;
                    grant_to_sandbox_user(&target);
                }
            }
        }
        let events = dir.join(EVENTS_FILE);
        File::create(&events).map_err(|e| io_err(&events, e))?;
        write_meta_at(&dir, meta)
    }

    fn read_meta(&self, sid: &str) -> Result<SessionMeta, StoreError> {
        self.load_meta(sid).map(|(meta, _, _)| meta)
    }

    fn read_checkpoint(&self, sid: &str) -> Result<SessionMeta, StoreError> {
        #[derive(Deserialize)]
        struct Watermark {
            applied_seq: Option<u64>,
        }
        let (mut meta, path, data) = self.load_meta(sid)?;
        // A snapshot written before watermarks covers the existing history.
        // Record that boundary before the first new event can be appended.
        if meta.applied_seq == 0
            && serde_json::from_slice::<Watermark>(&data)
                .map_err(|e| json_err(&path, e))?
                .applied_seq
                .is_none()
        {
            if let Some((_, _, tail)) = self.log_snapshot(sid, 0)? {
                meta.applied_seq = tail.seq;
            }
            self.write_meta(sid, &meta)?;
        }
        Ok(meta)
    }

    fn write_meta(&self, sid: &str, meta: &SessionMeta) -> Result<(), StoreError> {
        let dir = self.existing_session_dir(sid)?;
        write_meta_at(&dir, meta)
    }

    fn append_record(
        &self,
        sid: &str,
        event: &Event,
        details: EventDetails,
    ) -> Result<EventFrame, StoreError> {
        self.append(sid, event, details, false)
    }

    fn append_recovered(&self, sid: &str, event: &Event) -> Result<EventFrame, StoreError> {
        self.append(sid, event, EventDetails::default(), true)
    }

    fn events_after(&self, sid: &str, after_seq: u64) -> Result<Vec<EventFrame>, StoreError> {
        let mut events = Vec::new();
        self.scan_events(sid, &mut |frame| {
            if frame.seq > after_seq {
                events.push(frame);
            }
            true
        })?;
        Ok(events)
    }

    fn scan_records(
        &self,
        sid: &str,
        after: Option<u64>,
        visit: &mut dyn FnMut(EventFrame, EventDetails) -> bool,
    ) -> Result<(), StoreError> {
        if let Some(after) = after {
            return self.scan_suffix(sid, after, visit);
        }
        let (path, file, tail) = self.inspect_log(sid)?;
        for line in BufReader::new(file.take(tail.len)).split(b'\n') {
            let line = line.map_err(|e| io_err(&path, e))?;
            if line.is_empty() {
                continue;
            }
            let StoredEvent { frame, details } = StoredEvent::read(&line, &path)?;
            if !visit(frame, details) {
                break;
            }
        }
        Ok(())
    }

    fn last_seq(&self, sid: &str) -> Result<u64, StoreError> {
        self.inspect_log(sid).map(|(_, _, tail)| tail.seq)
    }

    fn list_sessions(&self) -> Result<SessionListing, StoreError> {
        let mut listing = SessionListing::default();
        let entries =
            fs::read_dir(&self.sessions_dir).map_err(|e| io_err(&self.sessions_dir, e))?;
        for entry in entries {
            let entry = entry.map_err(|e| io_err(&self.sessions_dir, e))?;
            let name = entry.file_name().to_string_lossy().into_owned();
            let path = entry.path();
            if !path.is_dir() {
                listing.errors.push((
                    name,
                    StoreError::Corrupt {
                        path,
                        detail: "not a session directory".to_owned(),
                    },
                ));
                continue;
            }
            let meta_path = path.join(META_FILE);
            let meta = fs::read(&meta_path)
                .map_err(|e| io_err(&meta_path, e))
                .and_then(|data| {
                    serde_json::from_slice(&data).map_err(|e| json_err(&meta_path, e))
                });
            match meta {
                Ok(meta) => listing.sessions.push((name, meta)),
                Err(e) => listing.errors.push((name, e)),
            }
        }
        listing.sessions.sort_by(|a, b| a.0.cmp(&b.0));
        listing.errors.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(listing)
    }

    fn delete_session(&self, sid: &str) -> Result<(), StoreError> {
        let dir = self.session_dir(sid)?;
        self.logs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(sid);
        match fs::remove_dir_all(&dir) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Err(StoreError::NotFound {
                sid: sid.to_owned(),
            }),
            Err(e) => Err(io_err(&dir, e)),
        }
    }

    fn create_raw_turn(&self, sid: &str, turn: &str) -> Result<RawTurn, StoreError> {
        check_name(turn)?;
        let path = self.existing_session_dir(sid)?.join(RAW_DIR).join(turn);
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|e| io_err(&path, e))?;
        Ok(RawTurn::new(path, file))
    }

    fn raw_turn_count(&self, sid: &str) -> Result<u32, StoreError> {
        let dir = self.existing_session_dir(sid)?.join(RAW_DIR);
        let entries = fs::read_dir(&dir).map_err(|e| io_err(&dir, e))?;
        let mut count = 0u32;
        for entry in entries {
            entry.map_err(|e| io_err(&dir, e))?;
            count = count.saturating_add(1);
        }
        Ok(count)
    }

    fn run_dir(&self, sid: &str) -> Result<PathBuf, StoreError> {
        let dir = self.existing_session_dir(sid)?.join(RUN_DIR);
        ensure_run_dir(&dir)?;
        Ok(dir)
    }

    fn engine_state_dir(&self, sid: &str, engine: &str) -> Result<PathBuf, StoreError> {
        check_name(engine)?;
        let dir = self
            .existing_session_dir(sid)?
            .join(ENGINE_DIR)
            .join(engine);
        fs::create_dir_all(&dir).map_err(|e| io_err(&dir, e))?;
        grant_to_sandbox_user(&dir);
        Ok(dir)
    }
}

/// Creates each missing component of `relative` under `root`, handing
/// every directory it creates to the sandbox user so the engine can
/// write into any level of a nested shadow target.
fn create_granted(root: &Path, relative: &Path) -> Result<(), StoreError> {
    let mut dir = root.to_owned();
    for component in relative.components() {
        dir.push(component);
        match fs::create_dir(&dir) {
            Ok(()) => grant_to_sandbox_user(&dir),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(io_err(&dir, e)),
        }
    }
    Ok(())
}

/// Creates the runtime directory if missing, clamps it to 0700, and
/// hands it to the sandbox user. The sockets inside are bound
/// world-connectable, so the directory is their only host-side
/// confinement - and the sandbox's non-root processes must be able to
/// traverse it even when the daemon runs as another uid.
fn ensure_run_dir(dir: &Path) -> Result<(), StoreError> {
    match fs::create_dir(dir) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
        Err(e) => return Err(io_err(dir, e)),
    }
    fs::set_permissions(dir, fs::Permissions::from_mode(0o700)).map_err(|e| io_err(dir, e))?;
    grant_to_sandbox_user(dir);
    Ok(())
}

fn check_name(name: &str) -> Result<(), StoreError> {
    if !valid_name(name) {
        return Err(StoreError::InvalidName {
            name: name.to_owned(),
        });
    }
    Ok(())
}

fn write_meta_at(dir: &Path, meta: &SessionMeta) -> Result<(), StoreError> {
    let path = dir.join(META_FILE);
    let tmp = dir.join(META_TMP);
    let mut data = serde_json::to_vec_pretty(meta).map_err(|e| json_err(&path, e))?;
    data.push(b'\n');
    let mut file = File::create(&tmp).map_err(|e| io_err(&tmp, e))?;
    file.write_all(&data).map_err(|e| io_err(&tmp, e))?;
    // Synced before the rename so the rename can never publish a partial
    // file under the meta name.
    file.sync_data().map_err(|e| io_err(&tmp, e))?;
    drop(file);
    fs::rename(&tmp, &path).map_err(|e| io_err(&path, e))
}

/// An append handle and the last synced log position.
#[derive(Debug)]
struct EventLog {
    file: File,
    tail: LogTail,
}

impl EventLog {
    /// Opens (creating if absent) and recovers a session's log: a torn
    /// final record is physically truncated, and seq resumes from the last
    /// complete one.
    fn open(dir: &Path, sid: &str, recovery: bool) -> Result<Self, StoreError> {
        let path = dir.join(EVENTS_FILE);
        let mut file = OpenOptions::new()
            .create(true)
            .read(true)
            .append(true)
            .open(&path)
            .map_err(|e| io_err(&path, e))?;
        let mut tail = if recovery {
            log_tail(&file, &path, sid)?
        } else {
            scan(&mut file, &path, sid)?
        };
        if tail.len < tail.size {
            file.set_len(tail.len).map_err(|e| io_err(&path, e))?;
            file.sync_data().map_err(|e| io_err(&path, e))?;
            tail.size = tail.len;
        }
        Ok(Self { file, tail })
    }
}

/// Walks the log and returns the byte length of its valid prefix and the
/// seq of its last valid record. Only the final record can have been torn
/// by a crashed append, so only it may be dropped - whether it lost its
/// newline or is a newline-terminated fragment that no longer parses. Any
/// earlier damage, a parseable record with the wrong sid, or a seq gap is
/// corruption and errors.
fn scan(file: &mut File, path: &Path, sid: &str) -> Result<LogTail, StoreError> {
    let mut data = Vec::new();
    file.read_to_end(&mut data).map_err(|e| io_err(path, e))?;
    let mut offset = 0usize;
    let mut line_no = 0usize;
    let mut last_seq = 0u64;
    while offset < data.len() {
        line_no += 1;
        let rest = &data[offset..];
        let Some(nl) = rest.iter().position(|&b| b == b'\n') else {
            break;
        };
        let end = offset + nl + 1;
        let frame: EventFrame = match serde_json::from_slice(&rest[..nl]) {
            Ok(frame) => frame,
            Err(_) if end == data.len() => break,
            Err(e) => {
                return Err(StoreError::Corrupt {
                    path: path.to_owned(),
                    detail: format!("line {line_no}: {e}"),
                });
            }
        };
        if frame.sid != sid {
            return Err(StoreError::Corrupt {
                path: path.to_owned(),
                detail: format!("line {line_no}: sid {:?} in session {sid}", frame.sid),
            });
        }
        if frame.seq != last_seq + 1 {
            return Err(StoreError::Corrupt {
                path: path.to_owned(),
                detail: format!("line {line_no}: seq {} after seq {last_seq}", frame.seq),
            });
        }
        last_seq = frame.seq;
        offset = end;
    }
    Ok(LogTail {
        len: offset as u64,
        seq: last_seq,
        size: data.len() as u64,
    })
}

#[derive(Debug, Clone, Copy)]
struct LogTail {
    size: u64,
    len: u64,
    seq: u64,
}

// Count line endings backwards, then decode the suffix in append order.
// The newline at end - 1 belongs to the last line itself.
fn suffix_start(file: &File, path: &Path, end: u64, mut lines: u64) -> Result<u64, StoreError> {
    let mut block = [0; 8192];
    let mut cursor = end.saturating_sub(1);
    while cursor > 0 {
        let offset = cursor.saturating_sub(block.len() as u64);
        let bytes = &mut block[..usize::try_from(cursor - offset).expect("one block")];
        file.read_exact_at(bytes, offset)
            .map_err(|e| io_err(path, e))?;
        for (index, byte) in bytes.iter().enumerate().rev() {
            if *byte == b'\n' {
                lines -= 1;
                if lines == 0 {
                    return Ok(offset + index as u64 + 1);
                }
            }
        }
        cursor = offset;
    }
    if lines > 1 {
        return Err(StoreError::Corrupt {
            path: path.to_owned(),
            detail: "missing log records".into(),
        });
    }
    Ok(0)
}

fn log_tail(file: &File, path: &Path, sid: &str) -> Result<LogTail, StoreError> {
    #[derive(Deserialize)]
    struct Header {
        sid: String,
        seq: u64,
        #[serde(rename = "type")]
        _kind: serde::de::IgnoredAny,
        #[serde(rename = "v")]
        _version: u32,
    }
    let size = file.metadata().map_err(|e| io_err(path, e))?.len();
    let mut len = size;
    while len > 0 {
        let start = suffix_start(file, path, len, 1)?;
        let mut last = [0];
        file.read_exact_at(&mut last, len - 1)
            .map_err(|e| io_err(path, e))?;
        if last == [b'\n'] && len - start > 1 {
            let mut reader = file;
            reader
                .seek(SeekFrom::Start(start))
                .map_err(|e| io_err(path, e))?;
            let line = BufReader::new(reader.take(len - start));
            match serde_json::from_reader::<_, Header>(line) {
                Ok(header) if header.sid == sid && header.seq > 0 && header.seq < u64::MAX => {
                    // A repeated sequence can hide newer records even when the
                    // final number equals the checkpoint. Count boundaries
                    // without decoding the applied prefix.
                    let mut reader = file;
                    reader.rewind().map_err(|e| io_err(path, e))?;
                    let mut rows = BufReader::new(reader.take(len));
                    let mut count = 0;
                    while rows.skip_until(b'\n').map_err(|e| io_err(path, e))? != 0 {
                        count += 1;
                    }
                    if count != header.seq {
                        return Err(StoreError::Corrupt {
                            path: path.to_owned(),
                            detail: format!("sequence {} at record {count}", header.seq),
                        });
                    }
                    return Ok(LogTail {
                        size,
                        len,
                        seq: header.seq,
                    });
                }
                Ok(_) => {
                    return Err(StoreError::Corrupt {
                        path: path.to_owned(),
                        detail: "invalid final session or sequence".into(),
                    });
                }
                Err(e) if len != size || e.is_io() => return Err(json_err(path, e)),
                Err(_) => {}
            }
        }
        len = start;
    }
    Ok(LogTail {
        size,
        len: 0,
        seq: 0,
    })
}
