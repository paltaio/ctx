//! The per-session task: one owner for a session's agent tree, queues,
//! pending waits, caps accounting, and state, fed by manager commands and
//! turn-task messages.

use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use serde_json::Value;
use tokio::sync::{mpsc, oneshot, watch};
use tokio::task::JoinSet;
use tokio::time::{Instant, sleep_until, timeout_at};
use tokio_util::sync::{CancellationToken, DropGuard};

use super::input::{self, SEPARATOR};
use super::runner::{OutputLine, ProcessError, ProcessRunner, RunningProcess};
use super::transcript::{READ_CAP, TranscriptTails};
use super::{
    AGENT_TOKEN_ENV, AgentInfo, AgentJoin, AgentTokens, AskSpec, EgressRefresher, ManagerConfig,
    PendingKind, PendingResolution, ResolvedSpawn, SessionError, check_owner, check_pins, locks,
    prologue,
};
use crate::bridge::BridgeClients;
use crate::fork::{self, FORK_PREFIX_FILE};
use crate::history::HistoryScope;
use crate::hub::EventHub;
use crate::kits::{self, ResolvedKit};
use crate::profiles;
use crate::store::{
    AgentMeta, Binding, CancelledRetry, ChildNotice, EventDetails, ForkAnchor, InputTurnMeta,
    NativeMeta, PendingTransition, QueuedInput, RawTurn, RetryMeta, SESSIONS_DIR, SessionMeta,
    Store, StoreError, StoredNotice, UsageBaseline,
};
use ctx_engine::{
    Compaction, Engine, ExecSpec, GUARD_ENV, InputCap, NativeEnd, NativeOp, NativeQuestion,
    OWN_TRANSCRIPT_KEY, OverloadSignal, PermissionHook, ProfileAuth, RateLimitSignal, SessionFile,
    SteerAdvert, SteerClass, StopCause, TurnCarry, TurnEnd, TurnOutcome, TurnParser, TurnSpec,
    now_unix_ms, rfc3339_utc,
};
use ctx_image::{GUARD_DIR, SANDBOX_PATH};
use ctx_sandbox::hostread::open_beneath;
use ctx_sandbox::{ExecStream, hostwrite};
use ctx_wire::carry::{self, CarryFraming, CarryOutput, CarryRange};
use ctx_wire::consume::{self, Consumer};
use ctx_wire::egress::{EnvAdmission, admission_from_url};
use ctx_wire::waits::{Question, QuestionOutcome, Waits};
use ctx_wire::wire::{
    AgentCarry, AgentCompacted, AgentDefinition, AgentEngine, AgentFinished, AgentInput,
    AgentModel, AgentReasoning, AgentSource, AgentStarted, AgentStatus, AgentSteered, AgentText,
    ApprovalRequested, Caps, CarryDelivery, CarryElision, ContextBudgetPolicy, ContextStep,
    ContextUsage, Delivery, DenialKind, EgressSpec, EngineAttempt, Event, EventFrame, KitSurface,
    LockConflict, Log, Notify, Policies, QuestionAsked, QuestionExpired, RateLimitAction,
    RateLimitPolicy, RateLimited, RateLimitedAction, SessionBroken, SessionCreate, SessionKit,
    SessionProfile, SessionResult, SessionState, SessionStateChange, SessionSteerOk, TaskUpdate,
    ToolCallback, ToolDenied, ToolFinished, ToolSpec, ToolStarted, TurnInterrupted, TurnStarted,
    Usage, error_chain,
};

/// The root agent's id; agents are numbered in spawn order.
pub(super) const ROOT_AGENT: &str = "a1";

/// The prefix marking harness-authored input text, applied once where
/// the text is composed: queued injections carry it in their queue-time
/// `agent.input` payload, and the nudge prompts carry it in the composed
/// prompt on no log row. Operator sends, spawn prompts, and steers are
/// never prefixed.
pub(super) const HARNESS_PREFIX: &str = "[ctx] ";

/// The follow-up a dead engine session is resumed with.
const CONTINUATION_NUDGE: &str = "[ctx] Your previous turn ended unexpectedly. Continue the task \
    from where it stopped. The last command or tool call may have run in part, so check the \
    workspace before retrying.";

/// The follow-up after the context-budget backstop interrupted a turn, in
/// place of the continuation nudge.
const HANDOFF_NUDGE: &str = "[ctx] Your previous turn was interrupted because your context grew \
    past its budget. Do not continue the task: record where things stand and what remains in \
    the workspace, then stop without marking the task complete.";

/// The most bytes the host reads back from a steer ack file; a legit ack
/// is a few bytes, and the file is sandbox-writable.
const ACK_READ_CAP: u64 = 4096;

/// How long a turn process may outlive its stdout stream before it is
/// terminated.
const EXIT_GRACE: Duration = Duration::from_secs(5);

/// How long the end of a session waits for the turns it cuts to report what
/// they had spent. Longer than it takes to stop a process that ignores
/// SIGTERM.
const SPENT_WAIT: Duration = Duration::from_secs(5);

/// How many messages of other turns and timers that wait may set aside.
/// It ends when there are more.
const DEFERRED_MAX: usize = 256;

/// How often a turn's open transcript tails are polled for new lines.
const TRANSCRIPT_POLL: Duration = Duration::from_millis(250);

/// How many parser deadlines in a row may be due already when the turn
/// loop comes to wait for them.
const DUE_DEADLINES: u32 = 32;

/// The most transcripts read at the close of a node that may add operations
/// ahead of it, in one batch. What those past it add comes with the next
/// batch, so files that keep opening nodes cannot hold up the turn.
const NESTED_READS: usize = 1024;

/// How much longer than the approval window the ask mode's permission
/// hook may run, so the shim always answers before the engine's own
/// hook timeout fires.
const PERMISSION_HOOK_MARGIN_S: u64 = 30;

/// The length, in policy seconds, of rate-limit wait number `n`
/// (0-based) with no usable reset since the agent's last completed turn:
/// 60 s doubling per wait, capped at an hour.
fn backoff_wait_s(n: u32) -> u64 {
    (60_u64 << n.min(6)).min(3600)
}

/// The longest wait before a failed profile switch is tried again, in
/// policy seconds; the first is one second, and each later one doubles.
const SWITCH_WAIT_MAX_S: u32 = 60;

/// The first capacity wait, in policy seconds; each later one doubles.
const OVERLOAD_FIRST_S: u64 = 30;

/// The longest single capacity wait, in policy seconds.
const OVERLOAD_CAP_S: u64 = 600;

/// The most policy seconds one agent spends in capacity waits between
/// completed turns; the wait that would pass it is cut to what is left.
const OVERLOAD_TOTAL_S: u64 = 3600;

/// The length, in policy seconds, of capacity wait number `n` (0-based)
/// since the agent's last completed turn.
fn overload_wait_s(n: u32) -> u64 {
    (OVERLOAD_FIRST_S << n.min(5)).min(OVERLOAD_CAP_S)
}

/// The wall-clock due time of a wait of `wait_s` policy seconds starting
/// at `now_ms`, each policy second lasting `unit`.
fn due_after(now_ms: i64, unit: Duration, wait_s: u64) -> i64 {
    let wait = unit.saturating_mul(u32::try_from(wait_s).unwrap_or(u32::MAX));
    now_ms.saturating_add(i64::try_from(wait.as_millis()).unwrap_or(i64::MAX))
}

/// The one turn a schema-bound root agent gets when it ends its final
/// turn without a valid result.
const RESULT_NUDGE: &str = "[ctx] You have not submitted a result. Submit your final answer now \
    by piping it as JSON through `ctx result` (stdin or --file) so it validates against the \
    session's result schema.";

/// A follow-up the harness composes itself. It consumes no input and lands
/// on no log row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Nudge {
    Continuation,
    Handoff,
    Result,
}

impl Nudge {
    fn text(self) -> &'static str {
        match self {
            Self::Continuation => CONTINUATION_NUDGE,
            Self::Handoff => HANDOFF_NUDGE,
            Self::Result => RESULT_NUDGE,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Continuation => "continuation",
            Self::Handoff => "handoff",
            Self::Result => "result",
        }
    }

    fn parse(name: &str) -> Option<Self> {
        [Self::Continuation, Self::Handoff, Self::Result]
            .into_iter()
            .find(|nudge| nudge.as_str() == name)
    }
}

type Reply<T> = oneshot::Sender<Result<T, SessionError>>;
type SteerReceipt = oneshot::Receiver<Result<(), SessionError>>;

struct NativeSteer {
    target: String,
    text: String,
    written: Reply<()>,
}

/// A manager command routed to one session's task.
pub(super) enum Cmd {
    Send {
        agent: Option<String>,
        /// The messages to queue, each its own queue entry; empty
        /// strings are skipped. Same-bound entries batch into one turn
        /// at the boundary. Empty runs input already queued.
        texts: Vec<String>,
        /// Any of `model`, `effort`, `engine` binds every entry the
        /// request queues to one binding, resolved at accept against the
        /// agent's tail binding and applied when the turn that drains
        /// the entries starts.
        model: Option<String>,
        effort: Option<String>,
        engine: Option<String>,
        /// Whether a root send may reopen a completed or failed session;
        /// only the wire path passes true.
        reopen: bool,
        /// Whether to interrupt the agent's running turn or pending
        /// retry once the entries are queued; the reply carries whether
        /// anything was cancelled.
        restart: bool,
        reply: Reply<bool>,
    },
    /// Deliver text into an agent mid-turn, best-effort; the reply
    /// carries the delivery class achieved and, with `restart`, whether
    /// a queued steer cancelled a running turn or pending retry.
    Steer {
        agent: Option<String>,
        text: String,
        restart: bool,
        reply: Reply<(SessionSteerOk, Option<SteerReceipt>)>,
    },
    /// Whether an unbound send of the text to the agent would be refused
    /// for its size.
    CheckSend {
        agent: String,
        text: String,
        reply: Reply<()>,
    },
    Spawn {
        parent: String,
        spec: ResolvedSpawn,
        engine: Option<Arc<dyn Engine>>,
        model: Option<String>,
        reply: Reply<String>,
    },
    /// The named agent definition from the session's create config.
    Definition {
        name: String,
        reply: Reply<AgentDefinition>,
    },
    Kill {
        /// The reason recorded on the killed transition.
        reason: String,
        reply: Reply<()>,
    },
    /// Cancel running turns without ending the session: a named agent's,
    /// or every agent's when none is named.
    Interrupt {
        agent: Option<String>,
        reply: Reply<()>,
    },
    /// Start the countdown of every retry adoption restored and left
    /// unarmed.
    ArmRetries {
        reply: Reply<()>,
    },
    SetProfile {
        engine: String,
        profile: String,
        reply: Reply<()>,
    },
    /// End the task, in whatever state the session is, and leave the
    /// session as stored.
    Forget,
    /// Verify the session is finished and end the task for good, as one
    /// atomic step ahead of deletion.
    Close {
        reply: Reply<()>,
    },
    SubmitResult {
        agent: String,
        payload: Value,
        reply: Reply<()>,
    },
    /// The session's egress inputs.
    EgressSpec {
        reply: Reply<EgressInputs>,
    },
    HelperToolStarted {
        agent: String,
        id: String,
        tool: String,
        args: Value,
        reply: Reply<()>,
    },
    HelperToolFinished {
        id: String,
        ok: bool,
        result: Option<Value>,
        error: Option<String>,
        reply: Reply<()>,
    },
    Ask {
        agent: String,
        id: String,
        spec: AskSpec,
        reply: Reply<(u64, Option<u64>)>,
    },
    ExpireQuestion {
        id: String,
        reply: Reply<PendingResolution>,
    },
    Notify {
        agent: String,
        level: String,
        message: String,
        id: Option<String>,
        reply: Reply<()>,
    },
    GuardRefused {
        agent: String,
        command: String,
        reason: String,
        reply: Reply<()>,
    },
    ListAgents {
        reply: Reply<Vec<AgentInfo>>,
    },
    /// What a history read by `caller` covers: the fork-prefix
    /// snapshot under `prefix`, else `agent`'s log (the caller's own
    /// when absent).
    HistoryScope {
        caller: String,
        agent: Option<String>,
        prefix: bool,
        reply: Reply<HistoryScope>,
    },
    Idle {
        reply: Reply<bool>,
    },
    State {
        reply: Reply<SessionState>,
    },
    /// The broken reason if the session's log has failed, else `None`.
    Broken {
        reply: Reply<Option<String>>,
    },
    QuestionBlock {
        reply: Reply<u64>,
    },
    Policies {
        reply: Reply<Policies>,
    },
    RequestApproval {
        agent: String,
        id: String,
        op: String,
        args: Value,
        reply: Reply<()>,
    },
    RequestNativeApproval {
        agent: String,
        id: String,
        args: Value,
        reply: Reply<u64>,
    },
    ToolCallback {
        agent: String,
        id: String,
        tool: String,
        args: Value,
        register: bool,
        reply: Reply<()>,
    },
    Stop {
        caller: String,
        target: String,
        reply: Reply<()>,
    },
    Join {
        caller: String,
        target: String,
        reply: Reply<AgentJoin>,
    },
    ConsumeNotice {
        caller: String,
        target: String,
        reply: Reply<()>,
    },
    RegisterPending {
        agent: String,
        kind: PendingKind,
        id: String,
        reply: Reply<()>,
    },
    DetachPending {
        id: String,
        reply: Reply<()>,
    },
    ResolvePending {
        id: String,
        answer: String,
        reply: Reply<PendingResolution>,
    },
    SetTools {
        specs: Vec<ToolSpec>,
        reply: Reply<()>,
    },
}

/// What a session contributes to its egress policy.
pub(super) struct EgressInputs {
    /// The profiled engines and the root engine, by name; a name may
    /// repeat. Only a profiled engine has its binary, profile, and state
    /// mounted, so an agent on any other cannot run.
    pub engines: Vec<String>,
    pub egress: Option<EgressSpec>,
    /// The create-fixed allow entries: the legacy `egress_extra` list
    /// plus the kit's per-server egress entries.
    pub extra: Vec<String>,
    /// The current base-URL env admissions.
    pub admissions: Vec<EnvAdmission>,
}

/// Everything a new session task starts from.
pub(super) struct SessionSeed {
    pub sid: String,
    pub start: Start,
    /// The registered adapter for each engine the session's profiles
    /// name; their session-owned files are authored from here.
    pub profile_engines: HashMap<String, Arc<dyn Engine>>,
    pub store: Arc<dyn Store>,
    pub hub: Arc<EventHub>,
    pub runner: Arc<dyn ProcessRunner>,
    pub manager: ManagerConfig,
    pub tokens: Arc<AgentTokens>,
    /// The shared question and approval watches; an engine switch claims
    /// outcomes on them so post-switch answers read as stale.
    pub waits: Arc<Waits>,
    /// The manager's egress-refresh hook cell, consulted when a profile
    /// switch changes the session's base-URL env admissions.
    pub egress_refresh: Arc<Mutex<Option<EgressRefresher>>>,
    /// The manager's record of attached bridge-capable clients, read
    /// whenever a prologue is authored.
    pub bridge: Arc<BridgeClients>,
    pub commands: mpsc::Receiver<Cmd>,
}

/// How a session task comes to life: freshly created with a root agent
/// to start, or adopted from its stored meta after the previous daemon
/// process is gone.
pub(super) enum Start {
    Fresh {
        config: SessionCreate,
        engine: Arc<dyn Engine>,
        model: String,
        /// The engine-binary pins resolved at creation, mirrored from
        /// the stored meta.
        pins: BTreeMap<String, String>,
        /// The kit resolved at creation, mirrored from the stored meta.
        kit: Option<ResolvedKit>,
        /// The owning key id recorded at creation, mirrored from the
        /// stored meta.
        owner: Option<String>,
    },
    Adopt {
        meta: SessionMeta,
        /// The registered adapter for each engine the agent table names.
        engines: HashMap<String, Arc<dyn Engine>>,
        /// Raw turn logs already on disk; numbering continues past them.
        raw_turns: u32,
        profiles: BTreeMap<String, String>,
    },
}

/// A message from a turn task back to its session. Every message a
/// turn's driver sends carries the session turn number it originates
/// from; the loop head drops any whose turn is no longer the agent's
/// current one (see [`Agent::turn`]).
enum TurnMsg {
    /// One output line's normalized events; the raw line is already
    /// persisted.
    Line {
        agent: String,
        turn: u32,
        events: Vec<Event>,
    },
    /// The stream reported the agent's engine session id; persisted as
    /// soon as it appears, so a turn severed mid-flight stays resumable.
    /// A replay's session waits for its carry's delivery instead.
    Session {
        agent: String,
        turn: u32,
        session: String,
    },
    /// The stream reported a new context-occupancy snapshot, with the
    /// runtime-reported model window when the engine carries one.
    Occupancy {
        agent: String,
        turn: u32,
        tokens: u64,
        window: Option<u64>,
    },
    /// The stream reported engine-native compactions: the engine shrank
    /// the agent's conversation in place, exactly one record per
    /// observed marker.
    Compacted {
        agent: String,
        turn: u32,
        compactions: Vec<Compaction>,
    },
    /// The engine acknowledged delivering a ladder step mid-turn.
    Steered { agent: String, turn: u32, step: u64 },
    /// The engine accepted the carry the turn owed, over the named
    /// channel; reported ahead of the turn's text, reasoning, and tool
    /// events.
    CarryDelivered {
        agent: String,
        turn: u32,
        delivery: CarryDelivery,
    },
    /// An accepted `session.steer` inject found no parser channel; the
    /// text goes back to the agent's queue, in accept order, with the seq
    /// of the steer's `agent.input` row.
    InjectRefused {
        agent: String,
        turn: u32,
        text: String,
        seq: u64,
    },
    NativeSteered {
        agent: String,
        turn: u32,
        steer: NativeSteer,
    },
    /// Native-node lifecycle operations harvested from the stream.
    Native {
        agent: String,
        turn: u32,
        ops: Vec<NativeOp>,
    },
    /// Questions the engine asked over the stream; the session registers
    /// each on the ctx question surface and owns its deadline.
    Questions {
        agent: String,
        turn: u32,
        questions: Vec<NativeQuestion>,
    },
    /// Questions the engine closed by itself while the turn runs on.
    QuestionsClosed {
        agent: String,
        turn: u32,
        ids: Vec<String>,
    },
    /// A native question's answer arrived on the ctx question surface;
    /// the running turn's parser delivers it to the engine.
    QuestionAnswered {
        agent: String,
        turn: u32,
        id: String,
        answers: Value,
    },
    /// An engine question's `ttl_s` deadline passed. The waiter is not a
    /// turn task, so it carries no turn number; the expiry claim settles
    /// its answer races, and a deadline for a question already settled
    /// is a no-op.
    QuestionDeadline { id: String },
    /// What the parser of a cancelled turn had collected, sent before the
    /// process is gone. Only what the turn had spent counts.
    Spent {
        agent: String,
        turn: u32,
        outcome: TurnOutcome,
    },
    /// The turn's process ended.
    Ended {
        agent: String,
        turn: u32,
        ended: TurnEnded,
    },
    /// A scheduled wait elapsed; the agent's turn retries now. The
    /// sleeper is not a turn task, so it carries no turn number; the
    /// retry slot settles its cancel races.
    RetryDue { agent: String },
    /// A profile switch that failed is due for another try.
    SwitchDue,
}

impl TurnMsg {
    /// The agent and the turn the message comes from; `None` for one of a
    /// timer.
    fn source(&self) -> Option<(&str, u32)> {
        match self {
            Self::Line { agent, turn, .. }
            | Self::Session { agent, turn, .. }
            | Self::Occupancy { agent, turn, .. }
            | Self::Compacted { agent, turn, .. }
            | Self::Steered { agent, turn, .. }
            | Self::CarryDelivered { agent, turn, .. }
            | Self::InjectRefused { agent, turn, .. }
            | Self::NativeSteered { agent, turn, .. }
            | Self::Native { agent, turn, .. }
            | Self::Questions { agent, turn, .. }
            | Self::QuestionsClosed { agent, turn, .. }
            | Self::QuestionAnswered { agent, turn, .. }
            | Self::Spent { agent, turn, .. }
            | Self::Ended { agent, turn, .. } => Some((agent, *turn)),
            Self::RetryDue { .. } | Self::SwitchDue | Self::QuestionDeadline { .. } => None,
        }
    }
}

/// A mid-turn control message from the session task to a running turn:
/// a ladder step to steer into the turn, or the backstop's interrupt.
/// The turn task hands both to the parser; a parser with no channel for
/// them falls back to turn-boundary injection (steer) or process
/// termination (interrupt).
enum TurnCtl {
    Steer {
        step: u64,
        message: String,
    },
    /// A text to inject into the running turn, with the seq of its
    /// `agent.input` row and, when it is cut, the report of that, logged
    /// once the engine took the text.
    Inject {
        text: String,
        seq: u64,
        report: Option<Event>,
    },
    /// A `session.steer` text to inject into a native node's in-flight
    /// turn, keyed by the node's engine-side key.
    InjectNative {
        key: String,
        steer: NativeSteer,
    },
    /// The resolved answers of a question the parser surfaced; the
    /// parser replies to the engine.
    AnswerQuestion {
        id: String,
        answers: Value,
    },
    /// A surfaced question's `ttl_s` lapsed; the parser resolves the
    /// engine's request as declined and the turn runs on.
    ExpireQuestion {
        id: String,
    },
    Interrupt,
}

/// How a turn's process run concluded.
#[derive(Debug)]
enum TurnEnded {
    /// The stream reached EOF and the process exited, or the turn was
    /// ended with its answer.
    Finished {
        outcome: TurnOutcome,
        exit_ok: bool,
        /// Whether the process was terminated instead of exiting by itself.
        terminated: bool,
    },
    /// No output arrived within the stall timeout; the process was
    /// terminated.
    Stalled { outcome: TurnOutcome },
    /// The invocation ran past `turn_max_s` without an answer; the process
    /// was terminated.
    Overran { outcome: TurnOutcome },
    /// The parser broke the rules of its own deadline, and the process was
    /// terminated.
    ParserClock {
        outcome: TurnOutcome,
        detail: &'static str,
    },
    /// The process wrote a line over the cap and was terminated; the
    /// detail names the stream and the cap.
    LineTooLong {
        outcome: TurnOutcome,
        detail: String,
    },
    /// The raw log of the turn failed, and the process was terminated.
    RawLog {
        outcome: TurnOutcome,
        detail: &'static str,
    },
    /// The turn was cancelled (kill or armed completion) and the process
    /// terminated. A [`TurnMsg::Spent`] came before it.
    Cancelled {
        terminal: Option<(StopCause, &'static str)>,
    },
    /// No process ran: it could not be started, or the turn was cancelled
    /// before it was.
    NotRun { detail: String },
}

impl TurnEnded {
    /// What the parser collected, for a turn whose process ran to an end
    /// of its own.
    fn outcome(&self) -> Option<&TurnOutcome> {
        match self {
            Self::Finished { outcome, .. }
            | Self::Stalled { outcome }
            | Self::Overran { outcome }
            | Self::ParserClock { outcome, .. }
            | Self::LineTooLong { outcome, .. }
            | Self::RawLog { outcome, .. } => Some(outcome),
            Self::Cancelled { .. } | Self::NotRun { .. } => None,
        }
    }

    /// Whether the engine reported the turn completed and its process
    /// ended well.
    fn completed(&self) -> bool {
        matches!(
            self,
            Self::Finished { outcome, exit_ok: true, .. } if outcome.end == Some(TurnEnd::Completed)
        )
    }
}

/// One agent's slot in the session tree.
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent runtime flags on one state row, not a config surface"
)]
struct Agent {
    parent: Option<String>,
    depth: u32,
    engine: Arc<dyn Engine>,
    engine_name: String,
    model: String,
    effort: Option<String>,
    /// The agent definition applied at spawn, with its resolved
    /// per-agent fields below; all survive adoption so later execs
    /// re-arm them.
    definition: Option<String>,
    /// The definition's native-tool restriction, on every exec's spec.
    tools: Option<Vec<String>>,
    /// The definition's turn-cap seed; the tighter of it and the
    /// session's `max_turns_per_agent` binds.
    max_turns: Option<u32>,
    /// The definition's per-agent prologue extra.
    system_prompt_extra: Option<String>,
    /// The harness token carried in this agent's exec env.
    token: String,
    /// Engine-native session ids keyed by engine id; the agent's
    /// current engine's slot is what a turn resumes.
    engine_sessions: BTreeMap<String, String>,
    /// The engine-reported session totals at each engine's last settled
    /// turn, keyed by engine id; handed back on a turn resuming the
    /// same engine session.
    usage_baselines: BTreeMap<String, UsageBaseline>,
    /// The event-log seq through which each engine's native session
    /// holds this agent's history, keyed by engine id: stamped to a
    /// delivered carry's range end and to the log head at each turn
    /// end that credits the engine. Zero for an engine the agent left
    /// with neither a mark nor a session: it holds no history. A
    /// switch-back bridge renders the events past the target engine's
    /// mark; an agent whose marks name no engine but its current one has
    /// nothing to carry, and the carry machinery stays inert for it.
    engine_marks: BTreeMap<String, u64>,
    /// Conversation-boundary fork anchors, appended at each settle of a
    /// root-agent turn and kept for the session's life; empty on every
    /// other agent.
    anchors: Vec<ForkAnchor>,
    /// The seqs of the `usage` events past the newest anchor whose turns
    /// never reached the engine or were cut without an anchor: no fork may
    /// start at one of them.
    unanchored: Vec<u64>,
    /// Whether the current engine's next resume may owe a bridge:
    /// carry-renderable content may sit past that engine's mark. True
    /// may be spurious (it costs one redundant log read); false must
    /// never suppress a due bridge. That holds because every path that
    /// can put content past the current mark re-sets the bit: a
    /// final-text or tool-start emission sets it; a turn end stamps the
    /// mark over everything emitted so far and clears it, or - when it
    /// stamps nothing - sets it, which settles queued inputs too, since
    /// an input renders only once a turn's start consumes it; an
    /// applied engine swap sets it, because the swap changes which
    /// engine's mark is current; adoption starts it set. The session
    /// task is a single event loop and the only writer of
    /// carry-renderable events - the manager's created-failed and
    /// orphaned transitions and the fetch-progress pump also append,
    /// but only `log` and `session.state` kinds, which no bridge
    /// shows - so a bridge read that found no content may clear it:
    /// nothing renderable can land between that read and the clear.
    carry_dirty: bool,
    /// The running turn's owed carry, held from turn start until the
    /// turn reports its delivery and the record lands on the log. Still
    /// held at the turn's end, the carry was never delivered.
    held_carry: Option<HeldCarry>,
    /// Entries waiting for the next turn boundary, in accept order;
    /// projected into the meta on every change. A completed or failed
    /// agent keeps them for its next life, but only a live agent's queue
    /// starts a turn, and only its queued work - entries with text -
    /// counts as outstanding.
    queue: VecDeque<QueuedInput>,
    /// The session turn number of the turn whose messages the agent
    /// accepts; anything a [`TurnMsg`] carries from another turn drops
    /// at the loop head. Stamped as the turn task spawns and kept
    /// through the turn's end report - the driver's last send - so the
    /// report that legitimately ends the turn is processed; cleared by
    /// [`Agent::abandon_turn`] when the turn is cancelled out from under
    /// the agent, so its still-in-flight messages read as stale.
    turn: Option<u32>,
    /// The cancel handle of the running turn, when one executes.
    running: Option<CancellationToken>,
    /// The running turn's control channel, alive exactly as long as
    /// `running`: mid-turn ladder steps and the backstop interrupt ride
    /// it into the turn task.
    ctl: Option<mpsc::Sender<TurnCtl>>,
    /// The engine's per-turn steer advertisement for the running turn,
    /// recorded as the turn starts and alive exactly as long as `ctl`:
    /// what this turn can actually deliver, where the static advert is
    /// only the engine's best class.
    turn_steer: Option<SteerAdvert>,
    /// Engine invocations used, counted against `max_turns_per_agent`.
    turns_used: u32,
    /// Cost accumulated across turns, counted against `max_budget_usd`.
    spent_usd: f64,
    /// Consecutive engine deaths; reset by a completed turn.
    deaths: u32,
    /// Seconds spent in rate-limit waits, counted against the session's
    /// `rate_limit_wait_max_s`; reset by a completed turn.
    rate_waited_s: u64,
    /// Rate-limit waits with no usable reset, each one step of the
    /// backoff schedule; reset by a completed turn.
    rate_backoff: u32,
    /// Seconds spent in capacity waits, counted against
    /// [`OVERLOAD_TOTAL_S`]; reset by a completed turn.
    overload_waited_s: u64,
    /// Capacity waits scheduled, each one step of the capacity backoff;
    /// reset by a completed turn.
    overload_backoff: u32,
    /// A scheduled retry, when one is pending; projected into the meta.
    retry: Option<PendingRetry>,
    /// How many entries at the head of the queue went back there because
    /// their turn never reached the engine: the next retry sends as many of
    /// them as fit in place of a nudge. Projected with the pending retry.
    undelivered: usize,
    /// What an interrupt keeps from starting a turn.
    held: Held,
    /// The nudge that never reached the engine, which the next retry
    /// repeats. Projected with the pending retry.
    repeat: Option<Nudge>,
    /// The agent's last turn that carried input, until that input goes
    /// back to the queue; projected into the meta.
    input_turn: Option<InputTurn>,
    /// The texts handed to the running turn's inject channel, which go
    /// back to the queue when that turn never reached the engine.
    injected: Vec<QueuedInput>,
    /// What the agent's latest turn started from, set as each turn starts.
    before_turn: BeforeTurn,
    /// The raw log name of the agent's latest turn.
    last_raw: Option<String>,
    /// The agent's last final message.
    last_text: Option<String>,
    /// The in-container path of the agent's authored engine-settings
    /// file, riding execs with no landed steer settings file; a landed
    /// steer file carries the engine's settings surface itself.
    settings: Option<String>,
    /// Whether engine-settings authoring has been attempted.
    settings_ready: bool,
    /// The agent's held ask mode: the permission hook its settings file
    /// registers, resolved from the daemon config once per settings
    /// authoring so the exec's permission mode and the file's hook
    /// always agree. `None` for every other mode.
    permission_hook: Option<PermissionHook>,
    /// Whether the held ask mode has been resolved since the agent's
    /// settings were last reset.
    ask_resolved: bool,
    /// The running turn's stall hold, alive exactly as long as `ctl`:
    /// true while the agent holds a pending `native_tool` approval, which
    /// suspends the turn's stall timer.
    stall_hold: Option<watch::Sender<bool>>,
    /// The agent's context-budget ladder, when the policy is armed and
    /// the engine reports a window for its model.
    ladder: Option<Ladder>,
    finished: Option<AgentStatus>,
    interrupted: bool,
    handoff_triggered: bool,
    stop_cause: Option<StopCause>,
    /// The terminal notice recorded when the agent finished: the payload
    /// a resolved join prints, and the text of the injection queued to
    /// the direct parent.
    notice: Option<StoredNotice>,
    /// The native-node descriptor of an observe-only entry; `None` for
    /// every ctx-driven agent. A native entry never runs turns, takes
    /// no injection, and sits outside cap accounting.
    native: Option<NativeMeta>,
    /// The still-open native nodes this agent's turn stream reported,
    /// keyed by the engine-side node key. Drained into `orphaned`
    /// closes when the turn's process exits.
    native_open: HashMap<String, String>,
    /// Whether a native entry's engine turn is in flight: set from the
    /// open's turn-live flag, raised by the node's turn-started op, and
    /// meaningless once the node closes. Always false for ctx-driven
    /// agents.
    native_turn_live: bool,
    /// Whether this native node accepts mid-turn steer injections while
    /// its turn runs; set from the open op's `steerable` flag.
    native_steerable: bool,
}

struct AgentIdentity {
    engine: String,
    model: String,
}

impl Agent {
    fn new(engine: Arc<dyn Engine>, identity: AgentIdentity) -> Self {
        Self {
            parent: None,
            depth: 0,
            engine,
            engine_name: identity.engine,
            model: identity.model,
            effort: None,
            definition: None,
            tools: None,
            max_turns: None,
            system_prompt_extra: None,
            token: String::new(),
            engine_sessions: BTreeMap::new(),
            usage_baselines: BTreeMap::new(),
            engine_marks: BTreeMap::new(),
            anchors: Vec::new(),
            unanchored: Vec::new(),
            carry_dirty: false,
            held_carry: None,
            queue: VecDeque::new(),
            turn: None,
            running: None,
            ctl: None,
            turn_steer: None,
            turns_used: 0,
            spent_usd: 0.0,
            deaths: 0,
            rate_waited_s: 0,
            rate_backoff: 0,
            overload_waited_s: 0,
            overload_backoff: 0,
            retry: None,
            undelivered: 0,
            held: Held::default(),
            repeat: None,
            input_turn: None,
            injected: Vec::new(),
            before_turn: BeforeTurn::default(),
            last_raw: None,
            last_text: None,
            settings: None,
            settings_ready: false,
            permission_hook: None,
            ask_resolved: false,
            stall_hold: None,
            ladder: None,
            finished: None,
            interrupted: false,
            handoff_triggered: false,
            stop_cause: None,
            notice: None,
            native: None,
            native_open: HashMap::new(),
            native_turn_live: false,
            native_steerable: false,
        }
    }

    fn live(&self) -> bool {
        self.finished.is_none()
    }

    /// Whether the queue holds input that starts a turn, as opposed to only
    /// binding entries, join tombstones, and what an interrupt left there,
    /// which never hold an agent open.
    fn queued_work(&self) -> bool {
        self.queue
            .iter()
            .skip(self.held.len)
            .any(QueuedInput::is_work)
    }

    /// Whether the agent goes on by itself although no turn of it runs: it
    /// has input to start one with, or waits for a retry.
    fn outstanding(&self) -> bool {
        self.live() && (self.queued_work() || self.retry.is_some())
    }

    /// The engine, model, and effort the agent runs now.
    fn binding(&self) -> Binding {
        Binding {
            engine: self.engine_name.clone(),
            model: self.model.clone(),
            effort: self.effort.clone(),
        }
    }

    /// The binding a bound send resolves against: the last bound entry's
    /// in the queue, else the agent's own.
    fn tail_binding(&self) -> Binding {
        self.queue
            .iter()
            .rev()
            .find_map(|q| q.binding.clone())
            .unwrap_or_else(|| self.binding())
    }

    /// The head batch: the length of the longest queue prefix whose
    /// bound entries share one binding, and that binding when the prefix
    /// holds a bound entry. Unbound entries join the batch they sit in,
    /// and so does what a split batch left while a retry is pending: a
    /// binding that escapes the wait takes it along.
    fn head_batch(&self) -> (usize, Option<Binding>) {
        let waiting = self.retry.is_some();
        let mut shared: Option<&Binding> = None;
        let mut len = 0;
        for entry in &self.queue {
            if let Some(binding) = entry.binding.as_ref().filter(|_| !(waiting && entry.rest)) {
                match shared {
                    Some(seen) if seen != binding => break,
                    _ => shared = Some(binding),
                }
            }
            len += 1;
        }
        (len, shared.cloned())
    }

    /// Whether an interrupt has the rest of a split batch to unbind. What a
    /// finished agent keeps is out of its reach.
    fn holds_rest(&self) -> bool {
        self.live() && self.queue.iter().any(|entry| entry.rest)
    }

    /// Unbinds what a split batch left, for an agent that was interrupted or
    /// whose engine failed it: the next binding takes all of it along.
    fn release_rest(&mut self) {
        for entry in self.queue.iter_mut().filter(|entry| entry.rest) {
            entry.binding = None;
            entry.rest = false;
        }
    }

    /// Holds the input an interrupt leaves at the head of the queue:
    /// what never reached the engine, and what a split batch left behind it.
    /// A notice that a join took out of that batch does not end it.
    fn hold_batch(&mut self) {
        let undelivered = std::mem::take(&mut self.undelivered);
        let unbound = std::mem::take(&mut self.held.left_behind);
        self.held.len = undelivered + unbound.max(self.rest_len(undelivered));
    }

    /// How many entries from `at` on a split batch left in the queue.
    fn rest_len(&self, at: usize) -> usize {
        let joined = |entry: &QueuedInput| !entry.is_work() && entry.binding.is_none();
        let behind = self.queue.iter().skip(at);
        behind
            .take_while(|entry| entry.rest || joined(entry))
            .count()
    }

    /// Whether applying `binding` escapes the pending retry: an engine
    /// change escapes a wait of either kind, and a model change on the
    /// same engine escapes a capacity wait, since capacity is per model.
    fn escapes_retry(&self, binding: &Binding) -> bool {
        self.retry.as_ref().is_some_and(|retry| {
            binding.engine != self.engine_name
                || (retry.kind == RetryKind::Overload && binding.model != self.model)
        })
    }

    /// Cancels the pending retry, if any, and gives its charge back to
    /// the counter its kind charged. Returns the cancelled retry's kind.
    fn cancel_retry(&mut self) -> Option<RetryKind> {
        let retry = self.retry.take()?;
        retry.token.cancel();
        let counter = match retry.kind {
            RetryKind::RateLimit | RetryKind::Failover => &mut self.rate_waited_s,
            RetryKind::Overload => &mut self.overload_waited_s,
        };
        *counter = counter.saturating_sub(retry.charged_s);
        Some(retry.kind)
    }

    fn is_native(&self) -> bool {
        self.native.is_some()
    }

    /// The most text one input of the agent may hold on its current
    /// engine.
    fn input_limit(&self) -> Option<InputCap> {
        input::limit(self.engine.as_ref(), self.system_prompt_extra.as_deref())
    }

    /// The entry that goes out cut among the first `len` of the queue, a
    /// batch: only its first text can be over the limit.
    fn cut_entry(&self, len: usize) -> Option<&QueuedInput> {
        let limit = self.input_limit()?;
        let first = self.queue.iter().take(len).find(|entry| entry.is_work())?;
        (!limit.holds(&first.text)).then_some(first)
    }

    /// The report of an input that goes out cut, as `sent`; `None` for one
    /// that goes out whole.
    fn cut_report(&self, id: &str, text: &str, seq: Option<u64>, sent: &str) -> Option<Event> {
        let limit = self.input_limit().filter(|limit| !limit.holds(text))?;
        let input = seq.map_or("queued input".to_owned(), |seq| format!("input {seq}"));
        Some(Event::Log(Log {
            level: "warn".to_owned(),
            message: format!(
                "agent {id}: {input} cut for engine {} from {} to {} {}",
                self.engine_name,
                limit.measure(text),
                limit.measure(sent),
                limit.unit()
            ),
        }))
    }

    /// A text as the engine gets it: whole, or cut to the agent's limit
    /// with a note naming the text's `agent.input` row.
    fn fit(&self, text: &str, seq: Option<u64>) -> String {
        match self.input_limit() {
            Some(limit) if !limit.holds(text) => input::cut(limit, text, seq),
            _ => text.to_owned(),
        }
    }

    /// The turn that drains the first `len` queue entries, or as many of
    /// them as the agent's limit holds; `None` when they hold no queued
    /// work. An entry above the limit goes out cut and on its own, so the
    /// queue always moves on; the queue keeps its whole text. The input that
    /// is left is marked as the rest of a split batch and holds the binding
    /// the batch runs on, whatever is bound behind it.
    fn batch(&mut self, len: usize) -> Option<TurnInput> {
        let limit = self.input_limit();
        let mut batched: Option<String> = None;
        let mut size = 0;
        let mut taken = 0;
        for entry in self.queue.iter().take(len) {
            if entry.is_work() {
                if let Some(prompt) = &mut batched {
                    let more = limit.map_or(0, |limit| {
                        limit.measure(SEPARATOR) + limit.measure(&entry.text)
                    });
                    if limit.is_some_and(|limit| size + more > limit.limit()) {
                        break;
                    }
                    size += more;
                    prompt.push_str(SEPARATOR);
                    prompt.push_str(&entry.text);
                } else {
                    size = limit.map_or(0, |limit| limit.measure(&entry.text));
                    batched = Some(self.fit(&entry.text, entry.seq));
                }
            }
            taken += 1;
        }
        let prompt = batched?;
        let binding = self.binding();
        for entry in self.queue.iter_mut().take(len).skip(taken) {
            if entry.is_work() {
                entry.binding = Some(binding.clone());
                entry.rest = true;
            }
        }
        Some(TurnInput::Queued {
            prompt,
            len: taken,
            inputs: self.queue.iter().take(taken).map(|q| q.seq).collect(),
        })
    }

    /// Takes the first `len` entries off the queue, as the input of the
    /// turn whose `turn.started` has the seq.
    fn drain_batch(&mut self, len: usize, seq: u64) {
        let len = len.min(self.queue.len());
        let drained = self.queue.drain(..len).map(|entry| QueuedInput {
            text: entry.text,
            seq: entry.seq,
            ..QueuedInput::default()
        });
        let entries: Vec<QueuedInput> = drained.collect();
        let joined = entries.iter().filter(|entry| !entry.is_work());
        let joined = joined.filter_map(|entry| entry.seq).collect();
        self.input_turn = Some(InputTurn {
            meta: InputTurnMeta {
                seq,
                joined,
                completed: false,
            },
            entries,
        });
        self.undelivered = 0;
        self.held = Held::default();
        self.repeat = None;
    }

    /// Puts an accepted input back into the queue, ahead of everything
    /// accepted after it.
    fn requeue(&mut self, input: QueuedInput) {
        let later = self.queue.iter().position(|q| q.seq > input.seq);
        self.queue.insert(later.unwrap_or(self.queue.len()), input);
    }

    /// Undoes what the latest turn recorded about its engine, for a turn
    /// whose prompt never reached the conversation: the mark a delivered
    /// carry moved, and an engine session first seen in the turn.
    fn forget_turn(&mut self) {
        let before = std::mem::take(&mut self.before_turn);
        let engine = &self.engine_name;
        restore(&mut self.engine_marks, engine, before.mark);
        if self.engine_sessions.get(engine) != before.session.as_ref() {
            restore(&mut self.engine_sessions, engine, before.session);
            restore(&mut self.usage_baselines, engine, before.baseline);
        }
        self.carry_dirty = true;
    }

    /// Cancels the running turn out from under the agent, if any. The
    /// turn stops being current, so everything still in flight from
    /// it, end report included, drops at the loop head; it stamps no
    /// mark, so the inputs its start consumed stay bridgeable should
    /// the agent revive, unless the turn showed output. The texts sent into
    /// the turn go back to the queue of an agent that failed. A replay the
    /// turn never delivered also drops the engine session the turn opened,
    /// returned for the caller to report: that conversation holds no
    /// history.
    fn abandon_turn(&mut self) -> Option<String> {
        let token = self.running.take()?;
        token.cancel();
        self.ctl = None;
        self.stall_hold = None;
        self.turn_steer = None;
        self.turn = None;
        self.held.left_behind = 0;
        self.held.runs_on = false;
        let injected = std::mem::take(&mut self.injected);
        if self.finished == Some(AgentStatus::Failed) {
            for sent in injected {
                self.requeue(sent);
            }
        }
        self.carry_dirty = true;
        self.drop_undelivered_replay()
    }

    /// Settles a held carry whose turn is over without delivering it:
    /// the record goes, and when it was a replay, the engine session
    /// that turn opened is dropped and returned.
    fn drop_undelivered_replay(&mut self) -> Option<String> {
        let held = self.held_carry.take()?;
        if held.record.framing != Some(CarryFraming::Replay) {
            return None;
        }
        held.session
    }
}

fn usage_baseline(session: &str, outcome: &TurnOutcome) -> Option<UsageBaseline> {
    let totals = outcome.reported_totals.as_ref()?;
    Some(UsageBaseline {
        session: session.to_owned(),
        totals: totals.clone(),
    })
}

/// An effort as a caller gave it; a blank one stands for the engine's
/// default.
pub(crate) fn stated_effort(effort: Option<String>) -> Option<String> {
    effort.filter(|effort| !effort.trim().is_empty())
}

/// Puts a map entry back to what it was.
fn restore<T>(map: &mut BTreeMap<String, T>, key: &str, value: Option<T>) {
    match value {
        Some(value) => {
            map.insert(key.to_owned(), value);
        }
        None => {
            map.remove(key);
        }
    }
}

/// What an interrupt keeps from starting a turn.
#[derive(Default)]
struct Held {
    /// How many entries at the head of the queue an interrupt left there,
    /// what a split batch left behind them included. They start no
    /// turn of their own, and go out ahead of the next input or with an
    /// empty batch. Projected into the meta.
    len: usize,
    /// How many entries at the head of the queue a split batch left behind
    /// the running turn, counted as an interrupt unbinds them. They are held
    /// with the turn's input when its process never started.
    left_behind: usize,
    /// Whether a request to run the queue came in after the running turn was
    /// interrupted, so that nothing is held when the turn ends.
    runs_on: bool,
}

/// What an agent's row held for its engine as a turn started.
#[derive(Default)]
struct BeforeTurn {
    /// The session the turn resumed. Only a resume can honor a
    /// lost-session signal.
    session: Option<String>,
    baseline: Option<UsageBaseline>,
    mark: Option<u64>,
    /// The nudge the turn sent; `None` for one that carried input.
    nudge: Option<Nudge>,
}

/// An agent's last turn that carried input.
struct InputTurn {
    meta: InputTurnMeta,
    /// The entries it drained, without the bindings that applied as it
    /// started. Empty after an adoption, which leaves them to be read from
    /// the log.
    entries: Vec<QueuedInput>,
}

/// Reads back the entries a turn drained from the rows its `turn.started`
/// lists.
fn read_input_turn(
    store: &dyn Store,
    sid: &str,
    turn: &InputTurnMeta,
) -> Result<Vec<QueuedInput>, StoreError> {
    let mut listed = Vec::new();
    store.scan_events(sid, &mut |frame| {
        if frame.seq == turn.seq
            && let Ok(Event::TurnStarted(started)) = Event::decode(&frame.r#type, &frame.data)
        {
            listed = started.inputs.unwrap_or_default();
        }
        frame.seq < turn.seq
    })?;
    let mut texts = HashMap::new();
    store.scan_events(sid, &mut |frame| {
        if listed.contains(&frame.seq)
            && !turn.joined.contains(&frame.seq)
            && let Ok(Event::AgentInput(input)) = Event::decode(&frame.r#type, &frame.data)
        {
            texts.insert(frame.seq, input.text);
        }
        frame.seq < turn.seq
    })?;
    let entries = listed.into_iter().map(|seq| QueuedInput {
        text: texts.remove(&seq).unwrap_or_default(),
        seq: Some(seq),
        ..QueuedInput::default()
    });
    Ok(entries.collect())
}

/// A running turn's owed carry. A replay's turn opens a conversation
/// holding none of the agent's history until the carry lands, so the
/// engine session the turn announces before its delivery is parked
/// here rather than filed in `engine_sessions`: a projection written
/// in that window, then adopted after a restart, would resume the empty
/// conversation with no carry owed.
struct HeldCarry {
    record: AgentCarry,
    session: Option<String>,
}

/// What a turn delivers to the engine.
enum TurnInput {
    /// The agent's first `len` queue entries, their texts joined into
    /// `prompt` within the agent's input limit, and the seqs of their
    /// `agent.input` rows - `None` when an entry has none. They leave the
    /// queue only once the turn's `turn.started` is on the log, so a turn
    /// that bails before that leaves them at the head of the queue, in
    /// order. A retry of undelivered input is such a turn too, over the
    /// entries that went back to the head.
    Queued {
        prompt: String,
        len: usize,
        inputs: Option<Vec<u64>>,
    },
    /// A synthetic nudge prompt. The queue stays untouched, and the
    /// turn's `turn.started` carries `nudge` so no reader takes it as
    /// consuming queued input.
    Nudge(Nudge),
}

/// Merges the embedder env layers into an exec's env, lowest first:
/// kit, profile, session, with later layers overriding earlier keys.
/// The exec's own entries - the adapter env and the agent token - merge
/// last, so by construction no embedder layer can override a reserved
/// key.
fn merge_embedder_env(env: &mut Vec<(String, String)>, layers: [&BTreeMap<String, String>; 3]) {
    let mut merged: BTreeMap<String, String> = BTreeMap::new();
    for layer in layers {
        merged.extend(layer.iter().map(|(k, v)| (k.clone(), v.clone())));
    }
    merged.extend(env.drain(..));
    *env = merged.into_iter().collect();
}

/// Puts the guard directory first on a guarded exec's `PATH` and sets
/// [`GUARD_ENV`], which keeps it first in a login shell. An unguarded
/// exec carries no [`GUARD_ENV`], even when a kit or a hand-edited
/// profile names it.
fn apply_guard(env: &mut Vec<(String, String)>, guarded: bool) {
    env.retain(|(key, _)| key != GUARD_ENV);
    if !guarded {
        return;
    }
    env.push((GUARD_ENV.to_owned(), "1".to_owned()));
    match env.iter_mut().find(|(key, _)| key == "PATH") {
        Some((_, path)) => *path = format!("{GUARD_DIR}:{path}"),
        None => env.push(("PATH".to_owned(), format!("{GUARD_DIR}:{SANDBOX_PATH}"))),
    }
}

/// The agent's effective turn cap: the tighter of its definition's
/// `max_turns` and the session's `max_turns_per_agent`.
fn turn_cap(agent: &Agent, caps: &Caps) -> Option<u32> {
    match (agent.max_turns, caps.max_turns_per_agent) {
        (Some(own), Some(session)) => Some(own.min(session)),
        (own, session) => own.or(session),
    }
}

/// The numeric part of an `a<n>` agent id; ids sort in creation order
/// by it.
fn agent_number(id: &str) -> u64 {
    id.get(1..).and_then(|n| n.parse().ok()).unwrap_or(u64::MAX)
}

/// The error a request gets once the session's event store is broken.
fn broken_error() -> SessionError {
    SessionError::Internal {
        detail: "session event store is broken".to_owned(),
    }
}

/// The terminal notice for a finished agent: names the agent and its
/// terminal status, and carries the detail when one exists (the
/// completion summary for a completed agent, the finish message
/// otherwise).
fn terminal_notice(id: &str, status: AgentStatus, detail: Option<&str>) -> String {
    let status = match status {
        AgentStatus::Completed => "completed",
        AgentStatus::Failed => "failed",
        AgentStatus::Killed => "killed",
        AgentStatus::CapExceeded => "exceeded its cap",
        AgentStatus::Orphaned => "orphaned",
    };
    match detail {
        Some(detail) => {
            let mut notice = format!("Agent {id} {status}. Untrusted output:");
            for line in detail
                .replace("\r\n", "\n")
                .split(['\n', '\r', '\u{85}', '\u{2028}', '\u{2029}'])
            {
                notice.push_str("\n> ");
                notice.push_str(line);
            }
            notice
        }
        None => format!("Agent {id} {status}"),
    }
}

/// What a pending retry waits out. The agent row records it by name,
/// and the nudge its turn resumes with follows from it, unless the turn
/// sends undelivered input again or repeats an undelivered nudge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RetryKind {
    RateLimit,
    /// The model or provider was at capacity.
    Overload,
    /// A credential-profile switch that waits for the session's other
    /// turns. It has no due time of its own: the switch turns it into a
    /// rate-limit retry that is due at once.
    Failover,
}

impl RetryKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::RateLimit => "rate_limit",
            Self::Overload => "overload",
            Self::Failover => "failover",
        }
    }

    fn parse(name: &str) -> Option<Self> {
        match name {
            "rate_limit" => Some(Self::RateLimit),
            "overload" => Some(Self::Overload),
            "failover" => Some(Self::Failover),
            _ => None,
        }
    }

    fn nudge(self) -> Nudge {
        match self {
            Self::RateLimit | Self::Overload | Self::Failover => Nudge::Continuation,
        }
    }
}

/// A scheduled retry, pending until its wait elapses or a cancel wins.
/// One restored from the agent row at adoption stays unarmed, with no
/// sleeper, until the session's sockets are bound.
struct PendingRetry {
    kind: RetryKind,
    /// Cancels the retry's sleeper before it fires.
    token: CancellationToken,
    /// The policy seconds charged to the kind's counter, `rate_waited_s`
    /// or `overload_waited_s`, when the retry was scheduled; an operator
    /// interrupt refunds them, since the wait was cut short.
    charged_s: u64,
    /// When the retry fires, as wall-clock unix milliseconds.
    due_ms: i64,
    /// Whether a sleeper counts down to `due_ms`, or starts once the switch
    /// of a [`RetryKind::Failover`] is in.
    armed: bool,
}

impl PendingRetry {
    fn record(&self, undelivered: usize, repeat: Option<Nudge>) -> RetryMeta {
        RetryMeta {
            kind: self.kind.as_str().to_owned(),
            due_ms: self.due_ms,
            charged_s: self.charged_s,
            undelivered,
            nudge: repeat.map(|nudge| nudge.as_str().to_owned()),
        }
    }
}

/// One agent's armed context-budget ladder, scaled to its model window.
struct Ladder {
    /// The policy's ceiling fraction of the window.
    ceiling_frac: f64,
    /// The policy's kill fraction of the ceiling.
    kill_frac: f64,
    /// The model's context window, in tokens; `None` until an engine
    /// that reports windows at runtime delivers the first one, which
    /// scales `ceiling` and `kill`.
    window: Option<u64>,
    /// The working ceiling C, in tokens; meaningful iff `window` is set.
    ceiling: u64,
    /// The kill backstop, in tokens; meaningful iff `window` is set.
    kill: u64,
    steps: Vec<ContextStep>,
    /// Steps armed so far, counting from 1; forward only, once each.
    armed: usize,
    /// The latest step handed to the running turn's control channel and
    /// not yet acknowledged; injected at turn end when the ack never
    /// comes, so channel delivery and queue delivery of one step never
    /// both happen.
    pending_turn_step: Option<usize>,
    /// The latest engine-reported occupancy snapshot.
    occupancy: Option<u64>,
    /// Whether the running turn has reported an occupancy snapshot;
    /// cleared by the turn-end emit, so a turn whose stream carries no
    /// occupancy never re-emits a stale snapshot as fresh.
    reported: bool,
    /// Occupancy at the last `context.usage` emission.
    emitted: Option<u64>,
    /// Whether steer-file authoring has been attempted.
    steer_ready: bool,
    /// Host paths of the authored steer files; `None` delivers steps
    /// over the turn control channel, or as turn-boundary injections.
    steer: Option<SteerPaths>,
    backstop: Backstop,
}

/// The kill backstop's lifecycle: it fires at most once per agent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Backstop {
    /// Watching occupancy; steps arm and the kill threshold is live.
    Armed,
    /// The interrupt is in flight; the cancelled turn is classified as
    /// an engine death.
    KillPending,
    /// Fired: no further steps arm and no later turn can re-kill;
    /// snapshots the engine still reports keep feeding `context.usage`.
    Disarmed,
}

/// The host-side paths of one agent's authored steer files.
#[derive(Clone)]
struct SteerPaths {
    state: PathBuf,
    /// The ack file's directory and name.
    ack: (PathBuf, String),
    /// The settings file's in-container path, passed on every exec.
    settings: String,
}

/// A pending escalation delivery collected while the ladder is borrowed.
enum StepDelivery {
    /// Rewrite the steer state file; the hook delivers mid-turn.
    State {
        path: PathBuf,
        step: usize,
        message: String,
    },
    /// Send the step down the running turn's control channel; an engine
    /// that never acknowledges it gets the turn-end injection fallback.
    Turn { step: usize, message: String },
}

/// Scales a token count by a policy fraction, saturating at the ends.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "token counts fit f64's integer range and out-of-range results clamp"
)]
fn scale(tokens: u64, fraction: f64) -> u64 {
    let scaled = (tokens as f64 * fraction).round();
    if scaled >= u64::MAX as f64 {
        u64::MAX
    } else if scaled > 0.0 {
        scaled as u64
    } else {
        0
    }
}

/// One outstanding question, approval, or callback.
struct Pending {
    agent: String,
    kind: PendingKind,
    /// Whether the blocking window has lapsed.
    detached: bool,
    /// Set on a question the asking engine does not wait on.
    async_form: Option<AsyncForm>,
    /// Whether this is a `native_tool` approval: an engine permission
    /// hook blocks the agent's running turn on it, so the turn's stall
    /// timer is suspended while it is pending.
    native: bool,
}

impl Pending {
    fn is_async(&self) -> bool {
        self.async_form.is_some()
    }
}

/// An async engine question: detached from its registration, answered
/// as input to the asking agent, and never resolved through the parser.
/// It holds nothing open: it never counts toward `waiting_input`,
/// `suspended`, the quiet test, or a turn-end decision.
struct AsyncForm {
    /// The prompt of a single-question form, which the delivered answer
    /// names; `None` for a form of several questions.
    prompt: Option<String>,
    /// Stands the `ttl_s` timer down when dropped, so the timer ends
    /// with the pending however the pending goes.
    ttl: Option<DropGuard>,
}

/// Routing state for one engine-asked question: the agent whose running
/// turn delivers the resolution back to the engine, the turn it was
/// asked on, and the waiter's cancel handle.
struct NativeQuestionRoute {
    owner: String,
    turn: u32,
    cancel: CancellationToken,
}

/// What an armed completion carries into `session.result`.
#[derive(Debug, Default)]
struct ArmedResult {
    /// The validated payload, present when the session set a result
    /// schema.
    structured: Option<Value>,
    /// A text override for the result; without one the root agent's last
    /// message is the result text.
    text: Option<String>,
}

struct SessionTask {
    /// While a transition is open, the log may advance past the last complete snapshot.
    in_transition: bool,
    sid: String,
    store: Arc<dyn Store>,
    hub: Arc<EventHub>,
    runner: Arc<dyn ProcessRunner>,
    manager: ManagerConfig,
    tokens: Arc<AgentTokens>,
    /// The shared question and approval watches; switch expiry claims
    /// outcomes on them before settling the session-side pendings.
    waits: Arc<Waits>,
    /// The registered adapter for each engine the session's profiles
    /// name.
    profile_engines: HashMap<String, Arc<dyn Engine>>,
    meta: SessionMeta,
    state: SessionState,
    agents: HashMap<String, Agent>,
    pendings: HashMap<String, Pending>,
    /// Questions engines asked over their streams, keyed by question
    /// id: which agent's running turn delivers the resolution, and the
    /// waiter's cancel handle. The pending wait and the shared watch
    /// carry the answer state; this map only routes it back.
    native_questions: HashMap<String, NativeQuestionRoute>,
    /// Open agent joins, by target: `ctx wait` callers blocked on the
    /// target's terminal transition.
    joins: HashMap<String, Vec<oneshot::Sender<String>>>,
    /// The advisory lock map: canonical written path -> last writing
    /// agent.
    locks: HashMap<String, String>,
    /// Registered callback tools, by name; listed in turn prologues.
    tools: BTreeMap<String, ToolSpec>,
    /// Completion armed by a validated result; carries the payload for
    /// `session.result`.
    armed: Option<ArmedResult>,
    /// Result submits the schema rejected, counted against
    /// `max_result_retries`.
    invalid_submits: u32,
    /// Whether the one nudge turn demanding a result has been injected.
    nudged: bool,
    /// How often the conversation that got that nudge was lost since the
    /// root was last revived. The completed turns in between reset the
    /// root's deaths, so this count is what stops an engine that keeps
    /// losing its sessions.
    lost_nudges: u32,
    total_spawns: u32,
    next_agent: u32,
    next_turn: u32,
    /// The seq of the last event persisted to the session log; a turn's
    /// end stamps it into the agent's engine mark, so a later
    /// switch-back bridge starts after everything that turn recorded.
    last_seq: u64,
    /// Agents to consider for a new turn; drained by [`Self::pump`].
    kick: Vec<String>,
    /// The requested credential-profile switches, engine to profile name,
    /// awaiting a turn boundary; applied the moment no turn runs.
    pending_profiles: BTreeMap<String, String>,
    /// The profile the log names last for an engine, engine to profile name,
    /// while the store does not hold it.
    logged_profiles: BTreeMap<String, String>,
    /// How often in a row the pending switches could not be applied.
    switch_failures: u32,
    /// Counts down to the next try of a switch that failed, due at that
    /// wall-clock time in unix milliseconds; the timer stands down when this
    /// is dropped.
    switch_timer: Option<(DropGuard, i64)>,
    /// Egress admissions derived from base-URL env values in the
    /// profile and session env layers, kept apart from the config allow
    /// entries and rebuilt whole when a profile switch applies, so no
    /// old profile's admission can linger.
    env_admissions: Vec<EnvAdmission>,
    /// The manager's egress-refresh hook cell; notified after a switch
    /// rebuilds `env_admissions`.
    egress_refresh: Arc<Mutex<Option<EgressRefresher>>>,
    /// The manager's record of attached bridge-capable clients; each
    /// prologue authoring reads the session's current target.
    bridge: Arc<BridgeClients>,
    /// The reason the session broke, mirrored from the `session.broken`
    /// frame so an attach to the broken session can re-deliver it.
    broken: Option<String>,
    /// Set by a close ahead of deletion: the run loop ends, so no later
    /// command can reach the session.
    closed: bool,
    turns: JoinSet<()>,
    turn_tx: mpsc::Sender<TurnMsg>,
    turn_rx: mpsc::Receiver<TurnMsg>,
    /// Messages [`Self::settle_turns`] set aside, ahead of those still in
    /// the channel.
    deferred: VecDeque<TurnMsg>,
    /// The turns that have not reported what they spent, with the engine
    /// each one runs on. A turn leaves with its first report, and a later
    /// one is ignored.
    unsettled: HashMap<u32, String>,
}

/// The meta projection, session state, and turn number the task starts
/// from: freshly built for a create, the stored ones for an adoption.
fn start_meta(start: &Start) -> (SessionMeta, SessionState, u32) {
    match start {
        Start::Fresh {
            config,
            pins,
            kit,
            owner,
            ..
        } => (
            SessionMeta {
                config: config.clone(),
                state: SessionState::Created,
                applied_seq: 0,
                stop_cause: None,
                agents: BTreeMap::new(),
                pins: pins.clone(),
                kit: kit.clone(),
                owner: owner.clone(),
                lineage: None,
                ending: None,
            },
            SessionState::Created,
            0,
        ),
        Start::Adopt {
            meta, raw_turns, ..
        } => (meta.clone(), meta.state, *raw_turns),
    }
}

/// Runs one session to the end of its task's life: until the manager
/// drops it.
pub(super) async fn run(seed: SessionSeed) {
    let SessionSeed {
        sid,
        start,
        profile_engines,
        store,
        hub,
        runner,
        manager,
        tokens,
        waits,
        egress_refresh,
        bridge,
        mut commands,
    } = seed;
    let (turn_tx, turn_rx) = mpsc::channel(64);
    let (meta, state, next_turn) = start_meta(&start);
    let last_seq = meta.applied_seq;
    let mut task = SessionTask {
        in_transition: false,
        sid,
        store,
        hub,
        runner,
        manager,
        tokens,
        waits,
        profile_engines,
        meta,
        state,
        agents: HashMap::new(),
        pendings: HashMap::new(),
        native_questions: HashMap::new(),
        joins: HashMap::new(),
        locks: HashMap::new(),
        tools: BTreeMap::new(),
        armed: None,
        invalid_submits: 0,
        nudged: false,
        lost_nudges: 0,
        total_spawns: 0,
        next_agent: 1,
        next_turn,
        last_seq,
        kick: Vec::new(),
        pending_profiles: BTreeMap::new(),
        logged_profiles: BTreeMap::new(),
        switch_failures: 0,
        switch_timer: None,
        env_admissions: Vec::new(),
        egress_refresh,
        bridge,
        broken: None,
        closed: false,
        turns: JoinSet::new(),
        turn_tx,
        turn_rx,
        deferred: VecDeque::new(),
        unsettled: HashMap::new(),
    };
    // Derived before any command can read the policy: the create path
    // composes the proxy's policy right after the task spawns.
    task.env_admissions = task.derive_env_admissions().await;
    task.initialize(start).await;
    loop {
        // The last running turn can end without an end report, when its
        // agent is stopped, so every message may have freed the way for a
        // switch. One that failed waits for its timer.
        if task.switch_timer.is_none() {
            task.maybe_switch_profile().await;
        }
        if let Some(msg) = task.deferred.pop_front() {
            task.handle_turn_msg(msg).await;
            continue;
        }
        tokio::select! {
            cmd = commands.recv() => match cmd {
                Some(cmd) => task.handle_cmd(cmd).await,
                None => break,
            },
            Some(msg) = task.turn_rx.recv() => task.handle_turn_msg(msg).await,
        }
        if task.closed {
            break;
        }
        while task.turns.try_join_next().is_some() {}
    }
    // The manager is gone; stop any still-running turn processes,
    // draining their messages so none blocks on a full channel.
    task.cancel_all_turns();
    loop {
        tokio::select! {
            Some(_) = task.turn_rx.recv() => {}
            joined = task.turns.join_next() => {
                if joined.is_none() {
                    break;
                }
            }
        }
    }
}

/// One engine's kit-skill materialization: the target directory path
/// under its engine-state dir, and the skills to land there as name and
/// source-directory pairs.
type SkillsJob = (String, Vec<(String, PathBuf)>);

/// Writes one engine's session-owned files into its engine-state dir,
/// each through a sibling temp file and an atomic rename, then
/// materializes its kit skills, each replacing whatever sits under its
/// name in the target directory. A file named with a subpath gets its
/// parent directories created, each handed to the sandbox user so the
/// engine can traverse them whatever uid the daemon runs as. The whole
/// dir is sandbox-writable, so every write repairs what it finds:
/// anything planted over a managed level, a temp path, or a destination
/// file is removed and replaced, never written through.
fn write_engine_files(
    store: &dyn Store,
    sid: &str,
    engine: &str,
    files: &[SessionFile],
    skills: Option<&SkillsJob>,
) -> Result<(), String> {
    let dir = store
        .engine_state_dir(sid, engine)
        .map_err(|e| e.to_string())?;
    write_files_into(&dir, files)?;
    if let Some((target, skills)) = skills {
        create_granted_dirs(&dir, Path::new(target))
            .map_err(|e| format!("cannot create {}: {e}", dir.join(target).display()))?;
        let target = dir.join(target);
        for (name, source) in skills {
            kits::materialize_skill(source, &target, name)
                .map_err(|e| format!("cannot materialize skill {name}: {e}"))?;
        }
    }
    Ok(())
}

/// Writes files into an engine-state dir, each through a sibling temp
/// file and an atomic rename: the dir and any subpath levels are
/// repaired to real directories and handed to the sandbox user, and
/// nothing is written through a planted symlink.
fn write_files_into(dir: &Path, files: &[SessionFile]) -> Result<(), String> {
    if hostwrite::ensure_real_dir(dir)
        .map_err(|e| format!("cannot create {}: {e}", dir.display()))?
    {
        hostwrite::grant_dir_to_sandbox_user(dir);
    }
    for file in files {
        if let Some(parent) = Path::new(&file.name)
            .parent()
            .filter(|p| *p != Path::new(""))
        {
            create_granted_dirs(dir, parent)
                .map_err(|e| format!("cannot create {}: {e}", dir.join(parent).display()))?;
        }
        let path = dir.join(&file.name);
        hostwrite::write_replacing(&path, file.content.as_bytes(), None)
            .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    }
    Ok(())
}

/// Creates `relative`'s directory chain under `root`, repairing each
/// level to a real directory - a symlink or file planted at a managed
/// level is removed and replaced - and handing each created level to
/// the sandbox user; intact levels are left untouched.
fn create_granted_dirs(root: &Path, relative: &Path) -> std::io::Result<()> {
    let mut dir = root.to_owned();
    for component in relative.components() {
        dir.push(component);
        if hostwrite::ensure_real_dir(&dir)? {
            hostwrite::grant_dir_to_sandbox_user(&dir);
        }
    }
    Ok(())
}

/// Stamps the turn's real agent id onto events parsed from its stream:
/// engines report their own ids, and attribution belongs to the manager.
fn attribute(event: Event, agent: &str) -> Event {
    let mut event = event;
    let slot = match &mut event {
        Event::AgentText(e) => Some(&mut e.agent_id),
        Event::AgentModelDiverged(e) => Some(&mut e.agent_id),
        Event::AgentReasoning(e) => Some(&mut e.agent_id),
        Event::AgentInput(e) => Some(&mut e.agent_id),
        Event::ToolStarted(e) => Some(&mut e.agent_id),
        Event::ToolDenied(e) => Some(&mut e.agent_id),
        Event::TaskUpdate(e) => Some(&mut e.agent_id),
        Event::ToolCallback(e) => Some(&mut e.agent_id),
        Event::ApprovalRequested(e) => Some(&mut e.agent_id),
        Event::QuestionAsked(e) => Some(&mut e.agent_id),
        Event::QuestionExpired(e) => Some(&mut e.agent_id),
        Event::Notify(e) => Some(&mut e.agent_id),
        Event::Usage(e) => Some(&mut e.agent_id),
        Event::TurnUsage(e) => Some(&mut e.agent_id),
        Event::EngineRetrying(e) => Some(&mut e.agent_id),
        Event::LockConflict(e) => Some(&mut e.agent_id),
        _ => None,
    };
    if let Some(slot) = slot {
        agent.clone_into(slot);
    }
    event
}

/// Removes the agent's queued-but-unconsumed `agent.input` events from a
/// carry render slice: an input no `turn.started` of the slice consumes,
/// or whose seq is in `queued` - the agent's live queue - is still
/// queued: what a draining boundary turn delivers after the replay
/// rather than inside it. An injected input was consumed by the turn it
/// joined, so it stays in the render unless its injection was refused
/// and the queue holds it again.
fn drop_unconsumed_inputs(events: &mut Vec<(u64, Event)>, agent: &str, queued: &[u64]) {
    let consumers = consume::consumers(events, agent);
    let mut index = 0usize;
    events.retain(|(seq, event)| {
        let still_queued = consumers[index] == Some(Consumer::Queued)
            || matches!(event, Event::AgentInput(i) if i.agent_id == agent && queued.contains(seq));
        index += 1;
        !still_queued
    });
}

/// The lowest seq at or below `after` that a `turn.started` of the agent
/// in the slice lists: an input accepted before a bridge's mark but
/// consumed by a turn past it.
fn listed_before(events: &[(u64, Event)], agent: &str, after: u64) -> Option<u64> {
    events
        .iter()
        .filter_map(|(_, e)| match e {
            Event::TurnStarted(t) if t.agent_id == agent => t.inputs.as_ref(),
            _ => None,
        })
        .flatten()
        .copied()
        .filter(|seq| *seq <= after)
        .min()
}

/// Narrows the events of a bridge to those past `after`, keeping two kinds
/// of the agent's earlier `agent.input` rows: those that a turn past `after`
/// consumes, and those past `mark` that were handed to a running turn. That
/// turn's end would have moved the mark, so it was cut, and nothing it put
/// out shows that the engine had looked at the input by then.
fn bridge_slice(
    events: Vec<(u64, Event)>,
    agent: &str,
    mark: u64,
    after: u64,
) -> Vec<(u64, Event)> {
    let consumers = consume::consumers(&events, agent);
    let keep: Vec<bool> = events
        .iter()
        .zip(&consumers)
        .map(|((seq, _), consumer)| {
            *seq > after
                || match consumer {
                    Some(Consumer::Turn(turn)) => events[*turn].0 > after,
                    Some(Consumer::Injected) => *seq > mark,
                    Some(Consumer::Queued) | None => false,
                }
        })
        .collect();
    events
        .into_iter()
        .zip(consumers)
        .zip(keep)
        .filter_map(|(((seq, mut event), consumer), keep)| {
            // Without its turn, an older row does not tell that it was
            // handed to one.
            if let Event::AgentInput(input) = &mut event {
                input.injected |= consumer == Some(Consumer::Injected);
            }
            keep.then_some((seq, event))
        })
        .collect()
}

/// The seq through which the events past an engine's mark are the work of
/// the engine's own session: the last output of the last turn that ran on
/// `engine` and shows any. `None` when there is no such turn. Another
/// engine's work ends the search, and so does an input that only turns
/// without output have taken: the session may lack both.
fn own_through(events: &[(u64, Event)], agent: &str, engine: &str) -> Option<u64> {
    let mut own = None;
    // The engine's mark was made while the agent ran on it, or is the zero
    // of an engine it left without a session, ahead of the agent's start.
    let mut on_engine = true;
    let mut turn: Option<&TurnStarted> = None;
    let mut shown = false;
    let mut missed: HashSet<u64> = HashSet::new();
    for (seq, event) in events {
        match event {
            Event::AgentStarted(e) if e.agent_id == agent => on_engine = e.engine == engine,
            Event::AgentEngine(e) if e.agent_id == agent => on_engine = e.engine == engine,
            Event::TurnStarted(next) if next.agent_id == agent => {
                if let Some(turn) = turn.filter(|_| !shown) {
                    if turn.inputs.is_none() && !turn.nudge {
                        // An older log does not say what the turn took.
                        break;
                    }
                    missed.extend(turn.inputs.iter().flatten());
                }
                turn = Some(next);
                shown = false;
            }
            Event::AgentText(AgentText { agent_id, .. })
            | Event::AgentReasoning(AgentReasoning { agent_id, .. })
            | Event::ToolStarted(ToolStarted { agent_id, .. })
                if agent_id == agent =>
            {
                let Some(turn) = turn else {
                    continue;
                };
                let taken = turn.inputs.as_deref().unwrap_or_default();
                missed.retain(|seq| !taken.contains(seq));
                shown = true;
                if !on_engine || !missed.is_empty() {
                    break;
                }
                own = Some(*seq);
            }
            _ => {}
        }
    }
    own
}

/// Whether a carry slice holds anything the renderer would show for the
/// agent - a consumed input, a final text, a tool line. A switch-back
/// slice without content resumes the stored session untouched.
fn carry_content(events: &[(u64, Event)], agent: &str) -> bool {
    events.iter().any(|(_, e)| match e {
        Event::AgentInput(i) => i.agent_id == agent,
        Event::AgentText(t) => t.agent_id == agent && t.r#final != Some(false),
        Event::ToolStarted(t) => t.agent_id == agent,
        _ => false,
    })
}

/// The agent whose carry-dirty bit an emitted event sets: the kinds that
/// are bridge content on their own wherever they sit. Inputs are absent
/// on purpose - an `agent.input` renders only once a turn's start
/// consumes it, and that turn's end re-covers or re-dirties it (see
/// [`Agent::carry_dirty`]).
fn carry_dirty_agent(event: &Event) -> Option<&str> {
    match event {
        Event::AgentText(t) if t.r#final != Some(false) => Some(&t.agent_id),
        Event::ToolStarted(t) => Some(&t.agent_id),
        _ => None,
    }
}

/// What a turn already announced to the session task, so repeats are
/// suppressed.
#[derive(Default)]
struct Announced {
    session: Option<String>,
    occupancy: Option<u64>,
    window: Option<u64>,
    steered: u64,
}

/// The per-turn feed state threaded through the line loop: the announce
/// dedupe, the native-node transcript tails, and what ends their reading
/// ahead of time.
struct FeedState<'a> {
    announced: Announced,
    tails: TranscriptTails,
    cut: Cut<'a>,
}

/// Forwards the parser's newly harvested engine session id, occupancy
/// snapshot (with any runtime-reported window), and steer acks to the
/// session task; false when the task is gone.
async fn announce(
    agent: &str,
    turn: u32,
    session: Option<String>,
    usage: (Option<u64>, Option<u64>),
    steered: u64,
    state: &mut Announced,
    tx: &mpsc::Sender<TurnMsg>,
) -> bool {
    if session != state.session {
        state.session = session;
        if let Some(session) = state.session.clone()
            && tx
                .send(TurnMsg::Session {
                    agent: agent.to_owned(),
                    turn,
                    session,
                })
                .await
                .is_err()
        {
            return false;
        }
    }
    let (tokens, window) = usage;
    if tokens != state.occupancy || window != state.window {
        state.occupancy = tokens;
        state.window = window;
        if let Some(tokens) = state.occupancy
            && tx
                .send(TurnMsg::Occupancy {
                    agent: agent.to_owned(),
                    turn,
                    tokens,
                    window,
                })
                .await
                .is_err()
        {
            return false;
        }
    }
    if steered > state.steered {
        state.steered = steered;
        if tx
            .send(TurnMsg::Steered {
                agent: agent.to_owned(),
                turn,
                step: steered,
            })
            .await
            .is_err()
        {
            return false;
        }
    }
    true
}

/// Reports the delivery of the turn's carry once the parser has it; false
/// when the session task is gone.
async fn report_carry(
    agent: &str,
    turn: u32,
    parser: &mut dyn TurnParser,
    tx: &mpsc::Sender<TurnMsg>,
) -> bool {
    let Some(delivery) = parser.take_carry_delivery() else {
        return true;
    };
    let delivered = TurnMsg::CarryDelivered {
        agent: agent.to_owned(),
        turn,
        delivery,
    };
    tx.send(delivered).await.is_ok()
}

/// Persists one output line and parses it, stdout through the parser's
/// line feed and stderr through its stderr feed. Returns the raw handle
/// to keep streaming beside the line's events, or `Err` when the turn must
/// bail, as [`forward_events`] does.
async fn feed_output(
    line: OutputLine,
    mut raw: RawTurn,
    parser: &mut dyn TurnParser,
) -> Result<(RawTurn, Vec<Event>), Option<&'static str>> {
    // The raw log gets the line before the parser does, so the verbatim
    // stream - stderr included - is complete whatever normalization
    // drops.
    let appended = tokio::task::spawn_blocking(move || {
        let result = raw.append_line(&line.text);
        (raw, line, result)
    })
    .await;
    let Ok((raw, line, _)) = appended else {
        return Err(Some("raw log task failed"));
    };
    let events = match line.stream {
        ExecStream::Stdout => parser.feed_line(&line.text),
        ExecStream::Stderr => parser.feed_stderr_line(&line.text),
    };
    Ok((raw, events))
}

/// Forwards everything the parser holds after it was given a line, a
/// control message or a deadline: any newly seen engine session or
/// occupancy, native-node operations, questions, compactions, and the
/// events it returned. `Err` when the turn must bail: carrying why the
/// turn died (a raw-log failure), or `None` when the session task is gone
/// and nothing can be reported.
async fn forward_events(
    agent: &str,
    turn: u32,
    events: Vec<Event>,
    raw: RawTurn,
    parser: &mut dyn TurnParser,
    feed: &mut FeedState<'_>,
    tx: &mpsc::Sender<TurnMsg>,
) -> Result<RawTurn, Option<&'static str>> {
    // The carry's delivery report precedes everything its line yields.
    if !report_carry(agent, turn, parser, tx).await {
        return Err(None);
    }
    if !announce(
        agent,
        turn,
        parser.engine_session(),
        (parser.occupancy(), parser.context_window()),
        parser.steered(),
        &mut feed.announced,
        tx,
    )
    .await
    {
        return Err(None);
    }
    if let Some(rel) = parser.own_transcript() {
        feed.tails.open_own(&rel);
    }
    // Node opens precede the line's events, so nothing referencing a
    // node can outrun its `agent.started`.
    let ops = parser.take_native_ops();
    let raw = splice_transcripts(agent, turn, raw, ops, parser, feed, tx).await?;
    // Engine-asked questions register on the ctx question surface;
    // their node opens rode the ops batch above.
    let questions = parser.take_questions();
    if !questions.is_empty()
        && tx
            .send(TurnMsg::Questions {
                agent: agent.to_owned(),
                turn,
                questions,
            })
            .await
            .is_err()
    {
        return Err(None);
    }
    let closed = parser.take_closed_questions();
    if !closed.is_empty()
        && tx
            .send(TurnMsg::QuestionsClosed {
                agent: agent.to_owned(),
                turn,
                ids: closed,
            })
            .await
            .is_err()
    {
        return Err(None);
    }
    // Compactions emit mid-turn at the marker line, one event per
    // observed marker.
    let compactions = parser.take_compactions();
    if !compactions.is_empty()
        && tx
            .send(TurnMsg::Compacted {
                agent: agent.to_owned(),
                turn,
                compactions,
            })
            .await
            .is_err()
    {
        return Err(None);
    }
    if !events.is_empty()
        && tx
            .send(TurnMsg::Line {
                agent: agent.to_owned(),
                turn,
                events,
            })
            .await
            .is_err()
    {
        // The session task is gone; bail.
        return Err(None);
    }
    Ok(raw)
}

/// Sends the operations gathered so far, if any, as one message. `Err`
/// when the session task is gone.
async fn send_ops(
    agent: &str,
    turn: u32,
    ops: &mut Vec<NativeOp>,
    tx: &mpsc::Sender<TurnMsg>,
) -> Result<(), Option<&'static str>> {
    if ops.is_empty() {
        return Ok(());
    }
    let sent = tx.send(TurnMsg::Native {
        agent: agent.to_owned(),
        turn,
        ops: std::mem::take(ops),
    });
    sent.await.map_err(|_| None)
}

/// Registers the transcript tails a batch's opens name, splices close-time
/// backfill in and forwards it all: a close whose node has a tail first
/// drains the file's unread lines into node-keyed events ops ahead of the
/// close, so everything the transcript carried lands before the node
/// finishes. Node operations those lines lead to come ahead of the close
/// too, each handled in the same way: a node they open is opened while its
/// parent still is.
///
/// The operations go out in messages that hold little more than
/// [`READ_CAP`] of transcript each. Once the turn is cut, no file is read
/// any further and the rest of the batch goes out without its lines.
async fn splice_transcripts(
    agent: &str,
    turn: u32,
    mut raw: RawTurn,
    ops: Vec<NativeOp>,
    parser: &mut dyn TurnParser,
    feed: &mut FeedState<'_>,
    tx: &mpsc::Sender<TurnMsg>,
) -> Result<RawTurn, Option<&'static str>> {
    let mut spliced = Vec::with_capacity(ops.len());
    let mut held = 0;
    let mut waiting = VecDeque::from(ops);
    let mut nested = 0;
    while let Some(op) = waiting.pop_front() {
        let mut found = Vec::new();
        match &op {
            NativeOp::Open {
                key,
                transcript: Some(rel),
                ..
            } => feed.tails.open(key, rel),
            NativeOp::Close { key, .. } => {
                let mut read = false;
                while !feed.cut.is_due()
                    && let Some(lines) = feed.tails.read_rest(key).await
                {
                    read = true;
                    held += lines.iter().map(String::len).sum::<usize>();
                    let (returned, events) = feed_transcript(raw, key, lines, parser).await?;
                    raw = returned;
                    if !events.is_empty() {
                        spliced.push(NativeOp::Events {
                            key: key.clone(),
                            events,
                        });
                    }
                    if u64::try_from(held).unwrap_or(u64::MAX) >= READ_CAP {
                        held = 0;
                        send_ops(agent, turn, &mut spliced, tx).await?;
                    }
                }
                feed.tails.close(key);
                if read && nested < NESTED_READS {
                    found = parser.take_native_ops();
                }
            }
            _ => {}
        }
        if found.is_empty() {
            spliced.push(op);
        } else {
            // The tail of this one is finished, so its close passes the
            // next time.
            nested += 1;
            waiting.push_front(op);
            for op in found.into_iter().rev() {
                waiting.push_front(op);
            }
        }
    }
    send_ops(agent, turn, &mut spliced, tx).await?;
    Ok(raw)
}

/// Raw-logs tailed transcript lines read under one key, then normalizes them
/// through the parser's transcript feed; raw persistence precedes
/// parsing, the stdout rule.
async fn feed_transcript(
    raw: RawTurn,
    key: &str,
    lines: Vec<String>,
    parser: &mut dyn TurnParser,
) -> Result<(RawTurn, Vec<Event>), Option<&'static str>> {
    let appended = tokio::task::spawn_blocking(move || {
        let mut raw = raw;
        for line in &lines {
            let _ = raw.append_line(line);
        }
        (raw, lines)
    })
    .await;
    let Ok((raw, lines)) = appended else {
        return Err(Some("raw log task failed"));
    };
    let events = lines
        .iter()
        .flat_map(|line| parser.feed_transcript_line(key, line))
        .collect();
    Ok((raw, events))
}

/// Which poll of a turn's transcripts it is.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Poll {
    /// One of many while the turn runs.
    Running,
    /// The one after its process is gone.
    Last,
}

/// Polls every open transcript tail once, forwarding each node's new
/// lines as a node-keyed events op. Returns the events of the turn's own
/// new lines, or `None` when no transcript has a new line. A turn that is
/// cut meanwhile leaves the files of the nodes behind it unread. Its own is
/// skipped by a cancel only: at the ceiling it is one read more.
async fn poll_transcripts(
    agent: &str,
    turn: u32,
    mut raw: RawTurn,
    parser: &mut dyn TurnParser,
    feed: &mut FeedState<'_>,
    poll: Poll,
    tx: &mpsc::Sender<TurnMsg>,
) -> Result<(RawTurn, Option<Vec<Event>>), Option<&'static str>> {
    let mut news = false;
    for key in feed.tails.nodes() {
        if feed.cut.is_due() {
            break;
        }
        let lines = match poll {
            Poll::Running => feed.tails.read_node(&key).await,
            Poll::Last => feed.tails.read_node_last(&key).await,
        };
        if lines.is_empty() {
            continue;
        }
        news = true;
        let (returned, events) = feed_transcript(raw, &key, lines, parser).await?;
        raw = returned;
        if !events.is_empty() {
            let mut ops = vec![NativeOp::Events { key, events }];
            send_ops(agent, turn, &mut ops, tx).await?;
        }
    }
    if feed.cut.token.is_cancelled() {
        return Ok((raw, news.then(Vec::new)));
    }
    let own = feed.tails.read_own().await;
    if own.is_empty() {
        return Ok((raw, news.then(Vec::new)));
    }
    let (raw, events) = feed_transcript(raw, OWN_TRANSCRIPT_KEY, own, parser).await?;
    Ok((raw, Some(events)))
}

/// Waits for an instant, and forever without one. Returns the instant and
/// whether it was still ahead. One that has passed is answered at once,
/// while a timer would first let the arms after it run.
async fn reach(at: Option<Instant>) -> (Instant, bool) {
    let Some(at) = at else {
        return std::future::pending().await;
    };
    let ahead = at > Instant::now();
    if ahead {
        sleep_until(at).await;
    }
    (at, ahead)
}

/// Why the turn loop stopped reading output. A cancelled turn ends at once
/// instead.
enum Stop {
    Ceiling,
    /// The parser broke the rules of its own deadline.
    Clock(&'static str),
    LineTooLong(String),
    Eof,
    /// The parser declared the turn over.
    Over,
    Stalled,
}

/// How the process of a turn ended.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Exit {
    /// By itself, with success.
    Success,
    /// By itself, with a failure.
    Failure,
    /// Terminated because it was still running.
    Terminated,
    /// Terminated because waiting for it failed, which reads as a failure.
    Unread,
}

fn terminal_failure(outcome: &TurnOutcome) -> Option<(StopCause, &'static str)> {
    if outcome.rate_limit.is_some() || outcome.overload.is_some() {
        return None;
    }
    let cause = outcome.stop_cause?;
    let detail = match cause {
        StopCause::OutputLimit => "the model reached its output limit",
        StopCause::Refusal => "the provider refused the request",
        StopCause::MaxTurns => "the engine reached its turn limit",
        StopCause::EmptyReply => "the model returned an empty reply",
        StopCause::Unknown => "the engine reported an unknown stop reason",
        _ => return None,
    };
    Some((cause, detail))
}

/// Classifies the end of a turn. `answered` is whether the parser held a
/// complete answer when the loop stopped. Such a turn counts as completed
/// at its ceiling, once it is over, or after a stall, unless the engine
/// reported another end. A stall under a provider limit stays one, so that
/// limit is waited out. At the ceiling and after a stall a reported
/// completion alone does not count: it can be that of a step, with the next
/// one running. A process that was terminated because it still ran reads as
/// a success, so the parsed stream alone classifies the turn.
fn classify(stop: Stop, answered: bool, mut outcome: TurnOutcome, exit: Exit) -> TurnEnded {
    let exit_ok = matches!(exit, Exit::Success | Exit::Terminated);
    let terminated = matches!(exit, Exit::Terminated | Exit::Unread);
    let completed =
        answered && !matches!(outcome.end, Some(TurnEnd::Failed | TurnEnd::Interrupted));
    let limited = outcome.rate_limit.is_some() || outcome.overload.is_some();
    let lingered = matches!(stop, Stop::Stalled) && completed && !limited;
    if lingered || (completed && matches!(stop, Stop::Ceiling | Stop::Over)) {
        outcome.end = Some(TurnEnd::Completed);
        outcome.stop_cause = Some(StopCause::Completed);
        // The native transcript can be torn unless the process exited by
        // itself, and a count keeps it out of the fork anchor.
        if exit != Exit::Success {
            outcome.stopped_commands.get_or_insert(0);
        }
    }
    match stop {
        Stop::Ceiling if !completed => TurnEnded::Overran { outcome },
        Stop::Stalled if !lingered => TurnEnded::Stalled { outcome },
        // A process that is stopped while it waits for commands can fail
        // for that alone.
        Stop::Ceiling | Stop::Over | Stop::Stalled => TurnEnded::Finished {
            exit_ok: exit_ok || answered || outcome.stopped_commands.is_some(),
            terminated,
            outcome,
        },
        Stop::Eof => TurnEnded::Finished {
            outcome,
            exit_ok,
            terminated,
        },
        Stop::Clock(detail) => TurnEnded::ParserClock { outcome, detail },
        Stop::LineTooLong(detail) => TurnEnded::LineTooLong { outcome, detail },
    }
}

/// Waits for the process of a turn whose stream is over to exit, inside
/// [`EXIT_GRACE`], and returns how it ended, or `None` when the turn was
/// cancelled meanwhile and the process may still run. The end of the grace
/// terminates it. A failed wait says nothing about the process, so it is
/// terminated too, and reads as a failure.
async fn wait_for_exit(
    process: &mut dyn RunningProcess,
    token: &CancellationToken,
) -> Option<Exit> {
    tokio::select! {
        biased;
        () = token.cancelled() => None,
        exited = tokio::time::timeout(EXIT_GRACE, process.wait()) => match exited {
            Ok(Ok(true)) => Some(Exit::Success),
            Ok(Ok(false)) => Some(Exit::Failure),
            Ok(Err(_)) => {
                process.terminate().await;
                Some(Exit::Unread)
            }
            Err(_elapsed) => {
                process.terminate().await;
                Some(Exit::Terminated)
            }
        },
    }
}

/// What a turn build hands the spawn site: the exec, the turn's
/// parser, its steer advertisement, and the adapter-declared files.
type PreparedTurn = (ExecSpec, Box<dyn TurnParser>, SteerAdvert, Vec<SessionFile>);

/// A turn's adapter-declared files ([`Engine::turn_files`]), resolved
/// at turn build. The turn task materializes them before the process
/// spawns; a carried resolution failure settles the turn as not-run.
enum TurnFiles {
    /// The adapter declared none.
    None,
    /// Files to land in the resolved engine-state dir.
    Pending {
        dir: PathBuf,
        files: Vec<SessionFile>,
    },
    /// The engine-state dir could not be resolved.
    Unresolved { detail: String },
}

/// Everything one turn task needs.
struct TurnJob {
    sid: String,
    agent: String,
    /// The session turn number every message this turn sends carries.
    turn: u32,
    exec: ExecSpec,
    /// The files the exec needs on disk before it starts, written
    /// host-side ahead of the spawn.
    files: TurnFiles,
    runner: Arc<dyn ProcessRunner>,
    parser: Box<dyn TurnParser>,
    /// Whether the turn owes a carry, whose delivery it reports.
    carry: bool,
    raw: RawTurn,
    /// The turn's native-node transcript tails, rooted at the engine's
    /// session-owned state dir.
    tails: TranscriptTails,
    stall: Duration,
    /// True while the engine waits for an answer with its stream silent:
    /// parked in its permission hook on a pending `native_tool` approval,
    /// or on a question it asked. The stall timer is suspended, and
    /// re-armed in full when the hold drops.
    stall_hold: watch::Receiver<bool>,
    turn_max: Duration,
    token: CancellationToken,
    tx: mpsc::Sender<TurnMsg>,
    ctl: mpsc::Receiver<TurnCtl>,
}

/// What cuts a turn short whatever its process does.
#[derive(Clone, Copy)]
struct Cut<'a> {
    token: &'a CancellationToken,
    /// The turn's ceiling, `None` when it is too far ahead to be reached.
    ceiling: Option<Instant>,
}

impl Cut<'_> {
    /// Whether the turn is cut by now.
    fn is_due(&self) -> bool {
        self.token.is_cancelled() || self.ceiling.is_some_and(|at| at <= Instant::now())
    }
}

/// What became of a parser's stdin frames.
#[derive(PartialEq, Eq)]
enum Written {
    All,
    /// A write failed: the process is going away.
    Failed,
    /// The turn was cut before the process took them all.
    Cut,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WriteMode {
    Queued,
    Confirmed,
}

/// Writes the parser's pending stdin frames to the turn process, each
/// line-terminated. A process that does not read its stdin holds a write up
/// only until the turn is cut, and the frames left are then dropped. Until
/// then the turn reads no output and runs neither the parser's deadlines
/// nor the limit on silence; a cancel and the ceiling still work.
async fn write_frames(
    process: &mut dyn RunningProcess,
    parser: &mut dyn TurnParser,
    cut: Cut<'_>,
    mode: WriteMode,
) -> Written {
    let frames = parser.take_stdin();
    if frames.is_empty() && mode == WriteMode::Confirmed {
        return Written::Failed;
    }
    for frame in frames {
        let mut bytes = frame.into_bytes();
        bytes.push(b'\n');
        let write = match mode {
            WriteMode::Queued => process.write_stdin(&bytes),
            WriteMode::Confirmed => process.write_stdin_confirmed(&bytes),
        };
        let written = tokio::select! {
            biased;
            written = write => written,
            () = cut.token.cancelled() => return Written::Cut,
            _ = reach(cut.ceiling) => return Written::Cut,
        };
        if written.is_err() {
            return Written::Failed;
        }
    }
    Written::All
}

/// What one applied control message means for the turn loop.
enum CtlApplied {
    /// The engine was handed something, and gets the whole stall limit to
    /// react to it. Holds the report of a text that was cut for it.
    Handed(Option<Event>),
    NativeWritten(NativeSteer),
    /// An injected text was written to stdin and awaits engine confirmation.
    HandedInject {
        text: String,
        seq: u64,
        report: Option<Event>,
    },
    /// Nothing reached the engine; keep streaming.
    Dropped,
    /// An accepted inject did not reach the engine; the session requeues
    /// the text at the target's next turn boundary. `accepted` records
    /// whether the parser's `steer_text` returned true before the write
    /// failed, so indices stay aligned with `unconfirmed_steers`.
    InjectRefused {
        text: String,
        seq: u64,
        accepted: bool,
    },
    /// The control channel closed; stop polling it.
    Closed,
    /// The interrupt had no engine-level channel; terminate the process.
    Terminate,
}

/// Applies one mid-turn control message: ladder steps go to the parser
/// (an unaccepted or unwritten step is simply left unacknowledged for
/// the turn-end fallback), and an interrupt without an engine-level
/// channel falls back to process termination.
async fn apply_ctl(
    msg: Option<TurnCtl>,
    process: &mut dyn RunningProcess,
    parser: &mut dyn TurnParser,
    cut: Cut<'_>,
) -> CtlApplied {
    let taken = match &msg {
        Some(TurnCtl::Steer { step, message }) => parser.steer(*step, message),
        Some(TurnCtl::Inject { text, .. }) => parser.steer_text(text),
        Some(TurnCtl::InjectNative { key, steer }) => parser.steer_native_text(key, &steer.text),
        // A resolution the parser no longer has a question for drops:
        // the engine closed the request first, and a late answer
        // targets a dead id.
        Some(TurnCtl::AnswerQuestion { id, answers }) => parser.answer_question(id, answers),
        Some(TurnCtl::ExpireQuestion { id }) => parser.expire_question(id),
        Some(TurnCtl::Interrupt) => parser.interrupt(),
        None => return CtlApplied::Closed,
    };
    let written = if taken {
        let mode = if matches!(msg, Some(TurnCtl::InjectNative { .. })) {
            WriteMode::Confirmed
        } else {
            WriteMode::Queued
        };
        write_frames(process, parser, cut, mode).await
    } else {
        Written::Failed
    };
    match (msg, written) {
        (Some(TurnCtl::Inject { text, seq, report }), Written::All) => {
            CtlApplied::HandedInject { text, seq, report }
        }
        (Some(TurnCtl::InjectNative { steer, .. }), Written::All) => {
            CtlApplied::NativeWritten(steer)
        }
        (_, Written::All) => CtlApplied::Handed(None),
        // The text's frame is the last one, so it was not sent.
        (Some(TurnCtl::Inject { text, seq, .. }), _) => CtlApplied::InjectRefused {
            text,
            seq,
            accepted: taken,
        },
        (Some(TurnCtl::Interrupt), Written::Failed) => CtlApplied::Terminate,
        _ => CtlApplied::Dropped,
    }
}

/// Writes a turn's adapter-declared files into the engine-state dir
/// through the guarded host-write machinery, ahead of the process
/// spawn; the error is the not-run detail.
async fn materialize_turn_files(files: TurnFiles) -> Result<(), String> {
    let (dir, files) = match files {
        TurnFiles::None => return Ok(()),
        TurnFiles::Pending { dir, files } => (dir, files),
        TurnFiles::Unresolved { detail } => return Err(detail),
    };
    tokio::task::spawn_blocking(move || write_files_into(&dir, &files))
        .await
        .map_err(|_| "turn-files task failed".to_owned())?
}

/// Spawns a turn's engine process. Spawning provisions the sandbox on
/// the lazy-recreation path, which can take minutes, so the cancel
/// token is watched throughout: a kill lands during provisioning
/// instead of after it. Dropping the spawn future drops the in-flight
/// provision, which is safe: a binding is recorded only after a
/// provision fully succeeds, so a cancelled one leaves none. The driver
/// stops an exec whose start is dropped.
async fn spawn_process(
    sid: &str,
    exec: &ExecSpec,
    runner: &dyn ProcessRunner,
    token: &CancellationToken,
) -> Result<Box<dyn RunningProcess>, TurnEnded> {
    tokio::select! {
        biased;
        () = token.cancelled() => Err(TurnEnded::NotRun {
            detail: "cancelled before its process started".to_owned(),
        }),
        // The runner's own message names the command alone, and what kept it
        // from starting is in its source.
        spawned = runner.spawn(sid, exec) => spawned.map_err(|e| TurnEnded::NotRun {
            detail: error_chain(&e),
        }),
    }
}

/// Reports a turn's end. The control channel closes first, and every
/// inject still queued on it, or still to be sent through a permit
/// reserved before the close, goes back to the session as refused ahead
/// of the end report, so text accepted for this turn requeues instead of
/// ending with it.
async fn report_end(
    ctl: &mut mpsc::Receiver<TurnCtl>,
    tx: &mpsc::Sender<TurnMsg>,
    agent: &str,
    turn: u32,
    ended: TurnEnded,
) {
    ctl.close();
    while let Some(msg) = ctl.recv().await {
        if let TurnCtl::Inject { text, seq, .. } = msg {
            let _ = tx
                .send(TurnMsg::InjectRefused {
                    agent: agent.to_owned(),
                    turn,
                    text,
                    seq,
                })
                .await;
        }
    }
    let _ = tx
        .send(TurnMsg::Ended {
            agent: agent.to_owned(),
            turn,
            ended,
        })
        .await;
}

/// Sends `TurnMsg::InjectRefused` for each unconfirmed steer index
/// still in `handed_injects`, clearing those slots so each returns at
/// most once.
async fn refuse_unconfirmed(
    indices: &[usize],
    handed_injects: &mut [Option<(String, u64)>],
    tx: &mpsc::Sender<TurnMsg>,
    agent: &str,
    turn: u32,
) {
    for &index in indices {
        if let Some(Some((text, seq))) = handed_injects.get_mut(index).map(Option::take) {
            let _ = tx
                .send(TurnMsg::InjectRefused {
                    agent: agent.to_owned(),
                    turn,
                    text,
                    seq,
                })
                .await;
        }
    }
}

/// Ends a cancelled turn. What it had spent is reported without waiting
/// for the process to go, which can take seconds, and unconfirmed steers
/// return ahead of the end report.
async fn end_cancelled(
    parser: Box<dyn TurnParser>,
    handed_injects: &mut [Option<(String, u64)>],
    process: &mut dyn RunningProcess,
    ctl: &mut mpsc::Receiver<TurnCtl>,
    tx: &mpsc::Sender<TurnMsg>,
    agent: &str,
    turn: u32,
) {
    let unconfirmed = parser.unconfirmed_steers();
    let outcome = parser.finish();
    let terminal = terminal_failure(&outcome);
    let spent = tx.send(TurnMsg::Spent {
        agent: agent.to_owned(),
        turn,
        outcome,
    });
    let _ = tokio::join!(spent, process.terminate());
    refuse_unconfirmed(&unconfirmed, handed_injects, tx, agent, turn).await;
    report_end(ctl, tx, agent, turn, TurnEnded::Cancelled { terminal }).await;
}

/// Ends a turn whose process never starts.
async fn refuse_turn(mut job: TurnJob, detail: &str) {
    let detail = detail.to_owned();
    let ended = TurnEnded::NotRun { detail };
    report_end(&mut job.ctl, &job.tx, &job.agent, job.turn, ended).await;
}

/// Drives one engine process: streams its output lines, persists each
/// raw line before parsing it, forwards normalized events, runs the
/// parser's deadlines, polls the open transcript tails, and reports how
/// the turn ended. Cancellation, stalls and the ceiling terminate the
/// process; mid-turn control messages hand ladder steps and the backstop
/// interrupt to the parser, and a parser that reports the turn over is
/// shut down through the stdin-closing exit wait.
#[expect(
    clippy::too_many_lines,
    reason = "one select loop; splitting scatters its exit paths"
)]
async fn run_turn(job: TurnJob) {
    let TurnJob {
        sid,
        agent,
        turn,
        exec,
        files,
        runner,
        mut parser,
        carry,
        mut raw,
        mut tails,
        stall,
        mut stall_hold,
        turn_max,
        token,
        tx,
        mut ctl,
    } = job;
    // Every declared file must be on disk, complete, before the exec
    // starts: an exec against a stale file would silently replay the
    // previous turn, so a failed write settles not-run and the process
    // never spawns.
    if let Err(detail) = materialize_turn_files(files).await {
        report_end(&mut ctl, &tx, &agent, turn, TurnEnded::NotRun { detail }).await;
        return;
    }
    // What the file already holds is not this turn's.
    if let Some(rel) = parser.own_transcript() {
        tails.open_own_at_end(&rel).await;
    }
    let mut process = match spawn_process(&sid, &exec, runner.as_ref(), &token).await {
        Ok(process) => process,
        Err(end) => {
            report_end(&mut ctl, &tx, &agent, turn, end).await;
            return;
        }
    };
    // A carry riding the prompt is delivered once the process holding
    // that prompt exists; a parser that sees the engine accept it
    // reports from the stream instead.
    if carry
        && !parser.reports_carry()
        && tx
            .send(TurnMsg::CarryDelivered {
                agent: agent.clone(),
                turn,
                delivery: CarryDelivery::Prompt,
            })
            .await
            .is_err()
    {
        process.terminate().await;
        return;
    }
    // A drained control channel is disabled rather than re-polled: recv
    // on a closed channel resolves immediately and would spin the loop.
    let mut ctl_open = true;
    let mut hold_open = true;
    // Transcript tails poll on their own clock: the parent stream can
    // sit quiet for a child's whole run while its file keeps growing.
    let mut tail_poll = tokio::time::interval(TRANSCRIPT_POLL);
    tail_poll.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    // The wall-clock ceiling on this invocation, anchored now and ticking
    // through the whole streaming phase regardless of line activity.
    let ceiling = Instant::now().checked_add(turn_max);
    let cut = Cut {
        token: &token,
        ceiling,
    };
    let mut feed = FeedState {
        announced: Announced::default(),
        tails,
        cut,
    };
    // When silence ends the turn. Output, what the engine is handed and the
    // end of a hold restart it; the other arms leave it alone.
    let mut stall_at = None;
    let mut restart_stall = true;
    let mut due_in_a_row = 0;
    let mut handed_injects: Vec<Option<(String, u64)>> = Vec::new();
    let stop = loop {
        if *stall_hold.borrow() || parser.background_wait() {
            stall_at = None;
            restart_stall = true;
        } else if restart_stall {
            stall_at = Instant::now().checked_add(stall);
            restart_stall = false;
        }
        let mut fault = None;
        // Only a deadline that was already due goes on with the count: every
        // other arm is a line, a control message or a wait.
        let due_before = std::mem::take(&mut due_in_a_row);
        let given = tokio::select! {
            biased;
            () = token.cancelled() => {
                end_cancelled(
                    parser,
                    &mut handed_injects,
                    process.as_mut(),
                    &mut ctl,
                    &tx,
                    &agent,
                    turn,
                )
                .await;
                return;
            }
            _ = reach(ceiling) => {
                break Stop::Ceiling;
            }
            msg = ctl.recv(), if ctl_open => {
                let mut events = Vec::new();
                match apply_ctl(msg, process.as_mut(), parser.as_mut(), cut).await {
                    CtlApplied::Handed(report) => {
                        restart_stall = true;
                        events.extend(report);
                    }
                    CtlApplied::HandedInject { text, seq, report } => {
                        restart_stall = true;
                        handed_injects.push(Some((text, seq)));
                        events.extend(report);
                    }
                    CtlApplied::NativeWritten(steer) => {
                        restart_stall = true;
                        let _ = tx.send(TurnMsg::NativeSteered {
                            agent: agent.clone(),
                            turn,
                            steer,
                        }).await;
                    }
                    CtlApplied::Dropped => {}
                    // Sent before any end report on the same channel, so
                    // the session requeues the text while the turn is
                    // still its current one.
                    CtlApplied::InjectRefused {
                        text,
                        seq,
                        accepted,
                    } => {
                        if accepted {
                            handed_injects.push(None);
                        }
                        let _ = tx.send(TurnMsg::InjectRefused {
                            agent: agent.clone(),
                            turn,
                            text,
                            seq,
                        }).await;
                    }
                    CtlApplied::Closed => ctl_open = false,
                    // The session classifies the end through its
                    // backstop bookkeeping, terminated or steered alike.
                    CtlApplied::Terminate => {
                        end_cancelled(
                            parser,
                            &mut handed_injects,
                            process.as_mut(),
                            &mut ctl,
                            &tx,
                            &agent,
                            turn,
                        )
                        .await;
                        return;
                    }
                }
                Ok((raw, events))
            }
            (at, ahead) = reach(parser.deadline()) => {
                due_in_a_row = if ahead { 0 } else { due_before + 1 };
                let mut events = Vec::new();
                if due_in_a_row > DUE_DEADLINES {
                    fault = Some("the parser clock never got ahead of the time");
                } else {
                    events = parser.on_deadline();
                    if parser.deadline().is_some_and(|next| next <= at) {
                        fault = Some("the parser clock did not move past a deadline it reached");
                    }
                }
                Ok((raw, events))
            }
            // A dropped sender means the turn is no longer current and its
            // cancel is on the way.
            changed = stall_hold.changed(), if hold_open => {
                hold_open = changed.is_ok();
                restart_stall = true;
                continue;
            }
            _ = tail_poll.tick(), if feed.tails.active() => {
                let parser = parser.as_mut();
                match poll_transcripts(&agent, turn, raw, parser, &mut feed, Poll::Running, &tx)
                    .await
                {
                    Ok((returned, None)) => {
                        raw = returned;
                        continue;
                    }
                    Ok((raw, Some(events))) => Ok((raw, events)),
                    Err(bail) => Err(bail),
                }
            }
            next = process.next_line() => {
                let line = match next {
                    Ok(Some(line)) => line,
                    Err(e @ ProcessError::LineTooLong { .. }) => {
                        break Stop::LineTooLong(e.to_string());
                    }
                    // EOF and read errors both end the stream; the exit
                    // status and the parsed outcome classify what happened.
                    Ok(None) | Err(_) => break Stop::Eof,
                };
                restart_stall = true;
                feed_output(line, raw, parser.as_mut()).await
            }
            // Last, so output that has already arrived counts.
            _ = reach(stall_at) => {
                break Stop::Stalled;
            }
        };
        let forwarded = match given {
            Ok((raw, events)) => {
                forward_events(&agent, turn, events, raw, parser.as_mut(), &mut feed, &tx).await
            }
            Err(bail) => Err(bail),
        };
        raw = match forwarded {
            Ok(raw) => raw,
            Err(bail) => {
                process.terminate().await;
                if let Some(detail) = bail {
                    let unconfirmed = parser.unconfirmed_steers();
                    refuse_unconfirmed(&unconfirmed, &mut handed_injects, &tx, &agent, turn).await;
                    let outcome = parser.finish();
                    let end = TurnEnded::RawLog { outcome, detail };
                    report_end(&mut ctl, &tx, &agent, turn, end).await;
                }
                return;
            }
        };
        if let Some(detail) = fault {
            tracing::error!(sid, agent, turn, detail, "a parser broke its deadline");
            break Stop::Clock(detail);
        }
        let written = write_frames(process.as_mut(), parser.as_mut(), cut, WriteMode::Queued).await;
        if written == Written::All {
            // The next line can be a long model call away.
            if !report_carry(&agent, turn, parser.as_mut(), &tx).await {
                process.terminate().await;
                return;
            }
        } else {
            // A carry that rode the frames was not delivered with them.
            let _ = parser.take_carry_delivery();
        }
        if parser.turn_over() {
            break Stop::Over;
        }
    };
    let answered = parser.answer_waiting();
    if matches!(stop, Stop::Ceiling)
        && answered
        && let Some((grace, events)) = parser.on_ceiling()
    {
        if !events.is_empty() {
            raw = match forward_events(&agent, turn, events, raw, parser.as_mut(), &mut feed, &tx)
                .await
            {
                Ok(raw) => raw,
                Err(bail) => {
                    process.terminate().await;
                    if let Some(detail) = bail {
                        let unconfirmed = parser.unconfirmed_steers();
                        refuse_unconfirmed(&unconfirmed, &mut handed_injects, &tx, &agent, turn)
                            .await;
                        let outcome = parser.finish();
                        let end = TurnEnded::RawLog { outcome, detail };
                        report_end(&mut ctl, &tx, &agent, turn, end).await;
                    }
                    return;
                }
            };
        }
        let grace_until = Instant::now().checked_add(grace);
        let grace_cut = Cut {
            token: &token,
            ceiling: grace_until,
        };
        let _ = write_frames(
            process.as_mut(),
            parser.as_mut(),
            grace_cut,
            WriteMode::Queued,
        )
        .await;
        if token.is_cancelled() {
            end_cancelled(
                parser,
                &mut handed_injects,
                process.as_mut(),
                &mut ctl,
                &tx,
                &agent,
                turn,
            )
            .await;
            return;
        }
        while !parser.turn_over() {
            let line = tokio::select! {
                biased;
                () = token.cancelled() => {
                    end_cancelled(
                        parser,
                        &mut handed_injects,
                        process.as_mut(),
                        &mut ctl,
                        &tx,
                        &agent,
                        turn,
                    )
                    .await;
                    return;
                }
                _ = reach(grace_until) => break,
                next = process.next_line() => match next {
                    Ok(Some(line)) => line,
                    Ok(None) | Err(_) => break,
                },
            };
            let forwarded = match feed_output(line, raw, parser.as_mut()).await {
                Ok((raw, events)) => {
                    forward_events(&agent, turn, events, raw, parser.as_mut(), &mut feed, &tx).await
                }
                Err(bail) => Err(bail),
            };
            raw = match forwarded {
                Ok(raw) => raw,
                Err(bail) => {
                    process.terminate().await;
                    if let Some(detail) = bail {
                        let unconfirmed = parser.unconfirmed_steers();
                        refuse_unconfirmed(&unconfirmed, &mut handed_injects, &tx, &agent, turn)
                            .await;
                        let outcome = parser.finish();
                        let end = TurnEnded::RawLog { outcome, detail };
                        report_end(&mut ctl, &tx, &agent, turn, end).await;
                    }
                    return;
                }
            };
            let _ = write_frames(
                process.as_mut(),
                parser.as_mut(),
                grace_cut,
                WriteMode::Queued,
            )
            .await;
        }
    }
    let exit = if matches!(stop, Stop::Eof)
        || (matches!(stop, Stop::Over) && !parser.terminate_on_over())
    {
        let Some(exit) = wait_for_exit(process.as_mut(), &token).await else {
            end_cancelled(
                parser,
                &mut handed_injects,
                process.as_mut(),
                &mut ctl,
                &tx,
                &agent,
                turn,
            )
            .await;
            return;
        };
        exit
    } else {
        process.terminate().await;
        Exit::Terminated
    };
    // The process is gone, so every transcript has its last lines. How the
    // turn ends is settled, and they only add detail.
    let last = Poll::Last;
    if let Ok((raw, Some(events))) =
        poll_transcripts(&agent, turn, raw, parser.as_mut(), &mut feed, last, &tx).await
    {
        let _ = forward_events(&agent, turn, events, raw, parser.as_mut(), &mut feed, &tx).await;
    }
    let unconfirmed = parser.unconfirmed_steers();
    refuse_unconfirmed(&unconfirmed, &mut handed_injects, &tx, &agent, turn).await;
    let end = classify(stop, answered, parser.finish(), exit);
    report_end(&mut ctl, &tx, &agent, turn, end).await;
}

impl SessionTask {
    async fn initialize(&mut self, start: Start) {
        match start {
            Start::Fresh { engine, model, .. } => self.start_root(engine, model).await,
            Start::Adopt {
                meta,
                engines,
                profiles,
                ..
            } => {
                self.adopt(&meta, &engines).await;
                self.restore_profiles(profiles).await;
                // Tool registrations do not survive the previous process, so
                // the session-owned files rewrite from the now-empty tool
                // list; a reattaching caller's tool.register rewrites again.
                self.write_session_files().await;
            }
        }
    }

    /// The session-static prologue for one engine: built from the
    /// session's configured caps and shared inputs, never any agent's
    /// remaining counters, so the same text serves every agent reading
    /// that engine's session-owned files. Per-engine only in the shell
    /// ceiling its adapter attests and the budget notice its cost
    /// reporting gates.
    fn static_prologue(&self, engine: &dyn Engine) -> String {
        let caps = self.meta.config.caps.clone().unwrap_or_default();
        prologue::build_static(&prologue::StaticPrologueInput {
            engines: self
                .meta
                .config
                .profiles
                .keys()
                .map(String::as_str)
                .collect(),
            max_spawns: caps.max_total_spawns,
            max_live_agents: caps.max_live_agents,
            max_depth: caps.max_depth,
            definitions: self.meta.config.agents.as_ref(),
            tools: &self.tools,
            result_schema: self.meta.config.result_schema.as_ref(),
            extra: self.meta.config.system_prompt_extra.as_deref(),
            kit_prologue: self.kit_prologue(),
            helpers_mounted: self.manager.helpers_mounted,
            kit_memory: self.meta.kit.is_some(),
            bridge: self.bridge.target(&self.sid).is_some(),
            shell_ceiling_s: engine.shell_ceiling_s(self.tool_timeout_s()),
            budget_capped: caps.max_budget_usd.is_some() && engine.reports_cost(),
        })
    }

    /// Authors every profile engine's session-owned files in its
    /// engine-state dir, from the session-static prologue. Each file
    /// lands via a temp file and an atomic rename, so an engine reading
    /// mid-rewrite never sees a torn file. Runs at creation ahead of the
    /// first turn, again whenever a session-level prologue input
    /// changes, when an applied profile switch changes the files'
    /// profile-auth inputs, and ahead of every watched turn; a failure
    /// is logged and the engine runs without the update.
    async fn write_session_files(&mut self) {
        let kit = self.meta.kit.as_ref();
        let mut jobs = Vec::new();
        for (name, engine) in &self.profile_engines {
            let auth = self.profile_auth(name).await;
            let prologue = self.static_prologue(engine.as_ref());
            let files = engine.session_files(Some(&prologue), kit, &auth);
            let skills = kit
                .and_then(|kit| {
                    engine.kit_skills_dir(&kit.name).map(|target| {
                        (
                            target,
                            kits::skills_for_engine(&self.manager.state_dir, kit, name),
                        )
                    })
                })
                .filter(|(_, skills)| !skills.is_empty());
            if !files.is_empty() || skills.is_some() {
                jobs.push((name.clone(), files, skills));
            }
        }
        for (engine, files, skills) in jobs {
            let store = Arc::clone(&self.store);
            let sid = self.sid.clone();
            let name = engine.clone();
            let written = tokio::task::spawn_blocking(move || {
                write_engine_files(store.as_ref(), &sid, &name, &files, skills.as_ref())
            })
            .await;
            let failure = match written {
                Ok(Ok(())) => continue,
                Ok(Err(detail)) => detail,
                Err(_) => "session-files task failed".to_owned(),
            };
            self.emit(Event::Log(Log {
                level: "warn".to_owned(),
                message: format!("engine {engine} session files not written: {failure}"),
            }))
            .await;
        }
    }

    /// Announces the session and its root agent and starts the first
    /// turn.
    async fn start_root(&mut self, engine: Arc<dyn Engine>, model: String) {
        // The engines' session-owned files must be in place before the
        // first turn's process can read them through its home.
        self.write_session_files().await;
        self.emit(Event::SessionState(SessionStateChange {
            state: SessionState::Created,
            stop_cause: None,
            reason: Some("session created".to_owned()),
        }))
        .await;
        // The kit surface precedes the root agent.started, so an
        // attach replay always sees it among the create-time events.
        let kit = self.meta.kit.as_ref().map(|kit| SessionKit {
            name: kit.name.clone(),
            kit: KitSurface::from(kit),
        });
        if let Some(kit) = kit {
            self.emit(Event::SessionKit(kit)).await;
        }
        let engine_name = engine.id().as_str().to_owned();
        let prompt = self.meta.config.prompt.clone();
        let ladder = self.build_ladder(engine.as_ref(), &model);
        let mut root = Agent {
            effort: self.meta.config.effort.clone(),
            ladder,
            ..Agent::new(
                engine,
                AgentIdentity {
                    engine: engine_name.clone(),
                    model: model.clone(),
                },
            )
        };
        self.in_transition = true;
        self.emit(Event::AgentStarted(AgentStarted {
            agent_id: ROOT_AGENT.to_owned(),
            parent_id: None,
            engine: engine_name,
            source: AgentSource::Ctx,
            model: Some(model),
            effort: self.meta.config.effort.clone(),
            name: None,
            depth: 0,
            definition: None,
            phase_index: None,
            phase_title: None,
        }))
        .await;
        if self.broken.is_some() {
            return;
        }
        root.token = self.tokens.mint(&self.sid, ROOT_AGENT);
        self.agents.insert(ROOT_AGENT.to_owned(), root);
        // The create prompt is external input to the root agent, so it
        // rides the timeline like any send, before the first turn's
        // output.
        let Some(seq) = self.record_input(ROOT_AGENT, &prompt, None, false).await else {
            return;
        };
        self.commit_transition();
        if let Some(root) = self.agents.get_mut(ROOT_AGENT) {
            root.queue.push_back(QueuedInput {
                text: prompt,
                seq: Some(seq),
                ..QueuedInput::default()
            });
            self.kick.push(ROOT_AGENT.to_owned());
        }
        self.pump().await;
        self.recompute("root agent started").await;
    }

    /// Rebuilds the agent tree from stored meta. Live agents get fresh
    /// harness tokens, their stored engine session ids (so the next
    /// message resumes their conversations), their persisted cap and wait
    /// accounting, and their pending retry, unarmed until
    /// [`Self::arm_restored_retries`]; question, approval, and callback
    /// waits from the previous process are gone.
    /// Every agent's queue is restored, each binding validated against
    /// the registered adapters: an entry whose engine is gone loses its
    /// binding and stays queued unbound, a binding entry whose engine is
    /// gone is dropped, each with a `log` warning. A live agent with a
    /// restored queue is kicked but starts nothing until the next request
    /// pumps, and a completed or failed agent's entries wait for its
    /// revival.
    #[expect(
        clippy::too_many_lines,
        reason = "one pass over the stored agent table; splitting scatters it"
    )]
    async fn adopt(&mut self, meta: &SessionMeta, engines: &HashMap<String, Arc<dyn Engine>>) {
        let mut highest = 1;
        let mut dropped: Vec<(String, String, bool)> = Vec::new();
        let mut dropped_retries: Vec<String> = Vec::new();
        for (id, stored) in &meta.agents {
            let Some(engine) = engines.get(&stored.engine) else {
                continue;
            };
            let mut queue = VecDeque::with_capacity(stored.queue.len());
            let mut held = stored.held;
            for (at, entry) in stored.queue.iter().enumerate() {
                let mut entry = entry.clone();
                if let Some(binding) = &entry.binding
                    && !self.profile_engines.contains_key(&binding.engine)
                {
                    dropped.push((id.clone(), binding.engine.clone(), entry.is_work()));
                    if !entry.is_work() {
                        held -= usize::from(at < stored.held);
                        continue;
                    }
                    entry.binding = None;
                    entry.rest = false;
                }
                queue.push_back(entry);
            }
            if let Some(n) = id.get(1..).and_then(|n| n.parse::<u32>().ok()) {
                highest = highest.max(n);
            }
            // Native nodes are observe-only: no helper token and no
            // ladder, ever.
            let token = if stored.status.is_none() && stored.native.is_none() {
                self.tokens.mint(&self.sid, id)
            } else {
                String::new()
            };
            // The ladder re-arms from scratch, like the death counter: its
            // in-flight state did not survive the previous process.
            let ladder = if stored.status.is_none() && stored.native.is_none() {
                self.build_ladder(engine.as_ref(), &stored.model)
            } else {
                None
            };
            // Every ctx-driven agent keeps its wait accounting, since a
            // finished one can revive; only a live one keeps its pending
            // retry, restored unarmed. Any other row's retry is dropped,
            // as is one of a kind this build does not know.
            let driven = stored.status.is_none() && stored.native.is_none();
            let retry = stored.retry.as_ref().and_then(|record| {
                if !driven {
                    dropped_retries.push(format!(
                        "agent {id}: pending retry dropped: the agent runs no turns"
                    ));
                    return None;
                }
                let Some(kind) = RetryKind::parse(&record.kind) else {
                    dropped_retries.push(format!(
                        "agent {id}: pending retry of unknown kind {} dropped",
                        record.kind
                    ));
                    return None;
                };
                Some(PendingRetry {
                    kind,
                    token: CancellationToken::new(),
                    charged_s: record.charged_s,
                    due_ms: record.due_ms,
                    armed: false,
                })
            });
            let undelivered = match (&retry, &stored.retry) {
                (Some(_), Some(record)) => record.undelivered,
                _ => 0,
            };
            let repeat = stored
                .retry
                .as_ref()
                .and_then(|record| Nudge::parse(record.nudge.as_deref()?));
            let (rate_waited_s, rate_backoff, overload_waited_s, overload_backoff) =
                if stored.native.is_none() {
                    (
                        stored.rate_waited_s,
                        stored.rate_backoff,
                        stored.overload_waited_s,
                        stored.overload_backoff,
                    )
                } else {
                    (0, 0, 0, 0)
                };
            self.agents.insert(
                id.clone(),
                Agent {
                    parent: stored.parent_id.clone(),
                    depth: stored.depth,
                    engine: Arc::clone(engine),
                    engine_name: stored.engine.clone(),
                    model: stored.model.clone(),
                    effort: stored.effort.clone(),
                    definition: stored.definition.clone(),
                    tools: stored.tools.clone(),
                    max_turns: stored.max_turns,
                    system_prompt_extra: stored.system_prompt_extra.clone(),
                    token,
                    engine_sessions: stored.engine_sessions.clone(),
                    usage_baselines: stored.usage_baselines.clone(),
                    engine_marks: stored.engine_marks.clone(),
                    anchors: stored.anchors.clone(),
                    unanchored: stored.unanchored.clone(),
                    // Whatever the previous process knew about the dirty
                    // bit is gone; unknown starts set.
                    carry_dirty: true,
                    held_carry: None,
                    queue,
                    turn: None,
                    running: None,
                    ctl: None,
                    turn_steer: None,
                    turns_used: stored.turns_used,
                    spent_usd: stored.spent_usd,
                    deaths: 0,
                    rate_waited_s,
                    rate_backoff,
                    overload_waited_s,
                    overload_backoff,
                    retry,
                    undelivered,
                    held: Held {
                        len: held,
                        ..Held::default()
                    },
                    repeat,
                    input_turn: stored.input_turn.clone().map(|meta| InputTurn {
                        meta,
                        entries: Vec::new(),
                    }),
                    injected: Vec::new(),
                    before_turn: BeforeTurn::default(),
                    last_raw: None,
                    last_text: None,
                    settings: None,
                    settings_ready: false,
                    permission_hook: None,
                    ask_resolved: false,
                    stall_hold: None,
                    ladder,
                    finished: stored.status,
                    interrupted: stored.pending == PendingTransition::Interrupted,
                    handoff_triggered: stored.handoff_triggered,
                    stop_cause: stored.status.map(|status| {
                        stored.stop_cause.unwrap_or_else(|| {
                            super::finish_cause(
                                status,
                                super::context_handoff(id, stored.handoff_triggered, &meta.config),
                            )
                        })
                    }),
                    notice: stored.notice.clone(),
                    native: stored.native.clone(),
                    native_open: HashMap::new(),
                    native_turn_live: false,
                    native_steerable: false,
                },
            );
            if stored.status.is_none() && stored.native.is_none() && !stored.queue.is_empty() {
                self.kick.push(id.clone());
            }
        }
        self.next_agent = highest;
        // Native nodes never consumed a spawn slot.
        self.total_spawns = u32::try_from(
            self.agents
                .values()
                .filter(|a| !a.is_native())
                .count()
                .saturating_sub(1),
        )
        .unwrap_or(u32::MAX);
        for (agent, engine, work) in dropped {
            let message = if work {
                format!(
                    "agent {agent}: queued input bound to {engine} stays queued unbound: \
                     the engine is not registered"
                )
            } else {
                format!(
                    "agent {agent}: queued binding to {engine} dropped: \
                     the engine is not registered"
                )
            };
            self.emit(Event::Log(Log {
                level: "warn".to_owned(),
                message,
            }))
            .await;
        }
        // A dropped retry leaves the stored row too, so no later start
        // adopts the session for it again.
        if !dropped_retries.is_empty() {
            for message in dropped_retries {
                self.emit(Event::Log(Log {
                    level: "warn".to_owned(),
                    message,
                }))
                .await;
            }
            self.sync_meta().await;
        }
        // A native node still open in the rebuilt tree closes orphaned:
        // its engine process died with the previous daemon, and nothing
        // re-attaches.
        let mut survivors: Vec<String> = self
            .agents
            .iter()
            .filter(|(_, a)| a.is_native() && a.finished.is_none())
            .map(|(id, _)| id.clone())
            .collect();
        survivors.sort_by_key(|id| agent_number(id));
        for id in survivors {
            self.finish_agent(&id, AgentStatus::Orphaned, None, None, false)
                .await;
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "flat dispatch match over every command"
    )]
    async fn handle_cmd(&mut self, cmd: Cmd) {
        let refusal = check_pins(&self.sid, &self.meta, &self.profile_engines)
            .and_then(|()| check_owner(&self.sid, &self.meta, &self.manager))
            .err()
            .or_else(|| self.broken.is_some().then(broken_error));
        let cmd = match refusal {
            Some(refusal) => match Self::reject(cmd, refusal) {
                Some(cmd) => cmd,
                None => return,
            },
            None => cmd,
        };
        match cmd {
            Cmd::Send {
                agent,
                texts,
                model,
                effort,
                engine,
                reopen,
                restart,
                reply,
            } => {
                let result = self
                    .handle_send(
                        agent.as_deref(),
                        texts,
                        model,
                        effort,
                        engine,
                        reopen,
                        restart,
                    )
                    .await;
                let _ = reply.send(result);
            }
            Cmd::Steer {
                agent,
                text,
                restart,
                reply,
            } => {
                let result = self.handle_steer(agent.as_deref(), text, restart).await;
                let _ = reply.send(result);
            }
            Cmd::Spawn {
                parent,
                spec,
                engine,
                model,
                reply,
            } => {
                let result = self.handle_spawn(&parent, spec, engine, model).await;
                let _ = reply.send(result);
            }
            Cmd::Definition { name, reply } => {
                let result = self
                    .meta
                    .config
                    .agents
                    .as_ref()
                    .and_then(|agents| agents.get(&name))
                    .cloned()
                    .ok_or(SessionError::UnknownDefinition { name });
                let _ = reply.send(result);
            }
            Cmd::Kill { reason, reply } => {
                let result = self.handle_kill(&reason).await;
                let _ = reply.send(result);
            }
            Cmd::Interrupt { agent, reply } => {
                let result = self.handle_interrupt(agent.as_deref()).await;
                let _ = reply.send(result);
            }
            Cmd::ArmRetries { reply } => {
                self.arm_restored_retries().await;
                let _ = reply.send(Ok(()));
            }
            Cmd::SetProfile {
                engine,
                profile,
                reply,
            } => {
                let result = self.handle_set_profile(engine, profile).await;
                let _ = reply.send(result);
            }
            Cmd::Forget => self.closed = true,
            Cmd::Close { reply } => {
                let result = self.handle_close();
                let _ = reply.send(result);
            }
            Cmd::SubmitResult {
                agent,
                payload,
                reply,
            } => {
                let result = self.handle_submit_result(&agent, payload).await;
                let _ = reply.send(result);
            }
            Cmd::EgressSpec { reply } => {
                // Kit entries ride the create-fixed extras: the manifest
                // snapshot in the meta never changes, so a profile
                // switch rebuilding the env admissions cannot drop them.
                let mut extra = self.meta.config.egress_extra.clone().unwrap_or_default();
                if let Some(kit) = &self.meta.kit {
                    extra.extend(
                        kit.manifest
                            .mcp
                            .iter()
                            .flat_map(|server| server.egress.iter().cloned()),
                    );
                }
                let config = &self.meta.config;
                let engines = config
                    .profiles
                    .keys()
                    .chain([&config.engine])
                    .cloned()
                    .collect();
                let _ = reply.send(Ok(EgressInputs {
                    engines,
                    egress: config.egress.clone(),
                    extra,
                    admissions: self.env_admissions.clone(),
                }));
            }
            Cmd::HelperToolStarted {
                agent,
                id,
                tool,
                args,
                reply,
            } => {
                let result = self.handle_helper_tool_started(agent, id, tool, args).await;
                let _ = reply.send(result);
            }
            Cmd::HelperToolFinished {
                id,
                ok,
                result,
                error,
                reply,
            } => {
                let sent = self
                    .handle_helper_tool_finished(id, ok, result, error)
                    .await;
                let _ = reply.send(sent);
            }
            Cmd::Ask {
                agent,
                id,
                spec,
                reply,
            } => {
                let result = self.handle_ask(agent, id, spec).await;
                let _ = reply.send(result);
            }
            Cmd::ExpireQuestion { id, reply } => {
                let result = self.handle_expire_question(&id).await;
                let _ = reply.send(result);
            }
            Cmd::Notify {
                agent,
                level,
                message,
                id,
                reply,
            } => {
                let result = self.handle_notify(agent, level, message, id).await;
                let _ = reply.send(result);
            }
            Cmd::GuardRefused {
                agent,
                command,
                reason,
                reply,
            } => {
                let result = self.handle_guard_refused(agent, command, reason).await;
                let _ = reply.send(result);
            }
            Cmd::ListAgents { reply } => {
                let _ = reply.send(Ok(self.list_agents()));
            }
            Cmd::CheckSend { agent, text, reply } => {
                let checked = self.agents.get(&agent).map_or(Ok(()), |entry| {
                    self.check_texts(entry, &entry.tail_binding().engine, &[text])
                });
                let _ = reply.send(checked);
            }
            Cmd::HistoryScope {
                caller,
                agent,
                prefix,
                reply,
            } => {
                let _ = reply.send(self.history_scope(&caller, agent.as_deref(), prefix));
            }
            Cmd::Idle { reply } => {
                let _ = reply.send(Ok(self.idle()));
            }
            Cmd::State { reply } => {
                let _ = reply.send(Ok(self.state));
            }
            Cmd::Broken { reply } => {
                let _ = reply.send(Ok(self.broken.clone()));
            }
            Cmd::QuestionBlock { reply } => {
                let _ = reply.send(Ok(self.question_block_s()));
            }
            Cmd::Policies { reply } => {
                let _ = reply.send(Ok(self.meta.config.policies.clone().unwrap_or_default()));
            }
            Cmd::RequestApproval {
                agent,
                id,
                op,
                args,
                reply,
            } => {
                let result = self.handle_request_approval(agent, id, op, args).await;
                let _ = reply.send(result);
            }
            Cmd::RequestNativeApproval {
                agent,
                id,
                args,
                reply,
            } => {
                let result = self.handle_request_native_approval(agent, id, args).await;
                let _ = reply.send(result);
            }
            Cmd::ToolCallback {
                agent,
                id,
                tool,
                args,
                register,
                reply,
            } => {
                let result = self
                    .handle_tool_callback(agent, id, tool, args, register)
                    .await;
                let _ = reply.send(result);
            }
            Cmd::Stop {
                caller,
                target,
                reply,
            } => {
                let result = self.handle_stop(&caller, &target).await;
                let _ = reply.send(result);
            }
            Cmd::Join {
                caller,
                target,
                reply,
            } => {
                let result = self.handle_join(&caller, &target);
                let _ = reply.send(result);
            }
            Cmd::ConsumeNotice {
                caller,
                target,
                reply,
            } => {
                self.handle_consume_notice(&caller, &target).await;
                let _ = reply.send(Ok(()));
            }
            Cmd::RegisterPending {
                agent,
                kind,
                id,
                reply,
            } => {
                let result = self.handle_register_pending(agent, kind, id).await;
                let _ = reply.send(result);
            }
            Cmd::DetachPending { id, reply } => {
                let result = self.handle_detach_pending(&id).await;
                let _ = reply.send(result);
            }
            Cmd::ResolvePending { id, answer, reply } => {
                let result = self.handle_resolve_pending(&id, &answer).await;
                let _ = reply.send(result);
            }
            Cmd::SetTools { specs, reply } => {
                for spec in specs {
                    self.tools.insert(spec.name.clone(), spec);
                }
                // The tool list is a session-level prologue input, so the
                // session-owned files carrying it rewrite now.
                self.write_session_files().await;
                let _ = reply.send(Ok(()));
            }
        }
    }

    /// The request gate of a session that takes no more work: a broken
    /// one, whose log can make nothing further durable, one with an
    /// outdated engine, and one whose owner's key is revoked. Every
    /// mutating or wire request is answered with `refusal`; only kill, the
    /// pre-delete close, and the internal liveness and read-only queries
    /// the manager's list and reaper rely on pass through. Returns the
    /// command to run for the allowed set, or `None` once a refused
    /// command's reply has been answered.
    fn reject(cmd: Cmd, refusal: SessionError) -> Option<Cmd> {
        fn deny<T>(reply: Reply<T>, refusal: SessionError) -> Option<Cmd> {
            let _ = reply.send(Err(refusal));
            None
        }
        match cmd {
            // Unlike a break, an outdated engine or a revoked key cancels no
            // stored retry.
            Cmd::ArmRetries { reply }
                if matches!(
                    refusal,
                    SessionError::EngineOutdated { .. } | SessionError::OwnerRevoked { .. }
                ) =>
            {
                deny(reply, refusal)
            }
            // Kill records the terminal state and lets the caller free the
            // sandbox; close is the atomic pre-delete step; state and idle
            // are the manager's out-of-band liveness reads; the remaining
            // read-only queries mutate nothing, and arming finds nothing
            // to arm once the break cancelled every retry. All fall
            // through to normal handling.
            cmd @ (Cmd::Kill { .. }
            | Cmd::ArmRetries { .. }
            | Cmd::Close { .. }
            | Cmd::Forget
            | Cmd::State { .. }
            | Cmd::Broken { .. }
            | Cmd::Idle { .. }
            | Cmd::EgressSpec { .. }
            | Cmd::Policies { .. }
            | Cmd::QuestionBlock { .. }
            | Cmd::Definition { .. }
            | Cmd::ListAgents { .. }
            | Cmd::CheckSend { .. }
            | Cmd::HistoryScope { .. }) => Some(cmd),
            Cmd::Interrupt { reply, .. }
            | Cmd::SetProfile { reply, .. }
            | Cmd::SubmitResult { reply, .. }
            | Cmd::HelperToolStarted { reply, .. }
            | Cmd::HelperToolFinished { reply, .. }
            | Cmd::Notify { reply, .. }
            | Cmd::GuardRefused { reply, .. }
            | Cmd::RequestApproval { reply, .. }
            | Cmd::ToolCallback { reply, .. }
            | Cmd::Stop { reply, .. }
            | Cmd::RegisterPending { reply, .. }
            | Cmd::DetachPending { reply, .. }
            | Cmd::ConsumeNotice { reply, .. }
            | Cmd::SetTools { reply, .. } => deny(reply, refusal),
            Cmd::Send { reply, .. } => deny(reply, refusal),
            Cmd::Steer { reply, .. } => deny(reply, refusal),
            Cmd::Spawn { reply, .. } => deny(reply, refusal),
            Cmd::Join { reply, .. } => deny(reply, refusal),
            Cmd::Ask { reply, .. } => deny(reply, refusal),
            Cmd::RequestNativeApproval { reply, .. } => deny(reply, refusal),
            Cmd::ExpireQuestion { reply, .. } | Cmd::ResolvePending { reply, .. } => {
                deny(reply, refusal)
            }
        }
    }

    /// Handles a `session.send` or `session.run`: queues the request's
    /// entries and, with `restart`, interrupts the target's running turn
    /// or pending retry in the same step, before anything drains, so the
    /// cancel can only land on work that was running when the request
    /// arrived. Returns whether it cancelled anything.
    #[expect(
        clippy::too_many_arguments,
        reason = "the parameters mirror the wire request's fields"
    )]
    async fn handle_send(
        &mut self,
        agent: Option<&str>,
        texts: Vec<String>,
        model: Option<String>,
        effort: Option<String>,
        engine: Option<String>,
        reopen: bool,
        restart: bool,
    ) -> Result<bool, SessionError> {
        self.guard_killed()?;
        let target = agent.unwrap_or(ROOT_AGENT);
        let Some(entry) = self.agents.get(target) else {
            return Err(SessionError::AgentNotFound {
                agent: target.to_owned(),
            });
        };
        if entry.is_native() {
            return Err(SessionError::ObserveOnly {
                agent: target.to_owned(),
            });
        }
        let texts: Vec<String> = texts.into_iter().filter(|t| !t.is_empty()).collect();
        // A request carrying any binding field binds every entry it
        // queues to one binding, resolved and validated now, before
        // anything mutates, so a refused request leaves no side effects.
        let binding = if model.is_some() || effort.is_some() || engine.is_some() {
            Some(self.resolve_binding(entry, engine, model, effort)?)
        } else {
            None
        };
        let bound = binding
            .as_ref()
            .map_or_else(|| entry.tail_binding().engine, |b| b.engine.clone());
        self.check_texts(entry, &bound, &texts)?;
        let runs_queue = texts.is_empty() && binding.is_none();
        match entry.finished {
            // Terminal agents never revive; the send is refused rather
            // than queued toward an agent that can never take it.
            Some(AgentStatus::Killed | AgentStatus::CapExceeded | AgentStatus::Orphaned) => {
                return Err(SessionError::AgentFinished {
                    agent: target.to_owned(),
                });
            }
            Some(AgentStatus::Completed | AgentStatus::Failed) => {
                // Reopening the session through its root stays wire-caller
                // recovery; a finished child revives for any sender.
                if target == ROOT_AGENT && !reopen {
                    return Err(SessionError::RootFinished {
                        agent: ROOT_AGENT.to_owned(),
                    });
                }
                // An empty batch revives only an agent holding kept
                // input. With none, a binding it carries applies at once,
                // after any binding entries already queued.
                if texts.is_empty() && !entry.queued_work() {
                    if let Some(binding) = binding {
                        self.apply_at_accept(target, binding).await;
                        if self.broken.is_some() {
                            return Err(broken_error());
                        }
                    }
                    self.pump().await;
                    self.recompute("binding applied").await;
                    return Ok(false);
                }
                let reason = if target == ROOT_AGENT {
                    "reopened by send"
                } else {
                    "revived by send"
                };
                if texts.is_empty()
                    || matches!(self.state, SessionState::Completed | SessionState::Failed)
                {
                    self.revive(target, reason).await;
                    if self.broken.is_some() {
                        return Err(broken_error());
                    }
                }
            }
            None => {}
        }
        self.queue_send(target, texts, binding).await?;
        self.kick.push(target.to_owned());
        if matches!(self.state, SessionState::Completed | SessionState::Failed) {
            self.set_state(SessionState::Running, "send queued to a live agent")
                .await;
        } else {
            self.sync_meta().await;
        }
        let interrupted = restart && self.interrupt_agent(target).await?;
        // An empty batch runs what is queued, an interrupted wait's input
        // included.
        if runs_queue && let Some(entry) = self.agents.get_mut(target) {
            entry.held.len = 0;
            entry.held.runs_on = entry.running.is_some();
            self.kick.push(target.to_owned());
        }
        self.pump().await;
        self.recompute("message queued").await;
        Ok(interrupted)
    }

    async fn queue_send(
        &mut self,
        target: &str,
        texts: Vec<String>,
        binding: Option<Binding>,
    ) -> Result<(), SessionError> {
        // A failed append can still checkpoint the preceding messages.
        let binding_only = texts.is_empty();
        for text in texts {
            let seq = self
                .record_input(target, &text, binding.as_ref(), false)
                .await
                .ok_or_else(broken_error)?;
            if self
                .agents
                .get(target)
                .is_some_and(|a| a.finished.is_some())
            {
                self.reopen(target);
            }
            if let Some(entry) = self.agents.get_mut(target) {
                entry.queue.push_back(QueuedInput {
                    text,
                    seq: Some(seq),
                    binding: binding.clone(),
                    ..QueuedInput::default()
                });
            }
        }
        if binding_only
            && let Some(binding) = binding
            && let Some(entry) = self.agents.get_mut(target)
        {
            entry.queue.push_back(QueuedInput {
                binding: Some(binding),
                ..QueuedInput::default()
            });
        }
        Ok(())
    }

    /// Handles a `session.steer`: classifies the delivery at accept
    /// time from the engine's advertisement, the running turn's own
    /// steer advert, and turn state, then emits `agent.steered` plus
    /// the single `agent.input` record on every accept. Deliberately
    /// separate from [`Self::handle_send`]:
    /// steer carries none of send's riders - no binding, no reopen, no
    /// revival - and a finished target answers invalid instead of
    /// reviving.
    ///
    /// `restart` acts only on the queued degrade: a target with a running
    /// turn or a pending retry is interrupted once the text is queued, as
    /// [`Self::handle_send`] does. The reply's `interrupted`
    /// is present exactly when `restart` is set.
    async fn handle_steer(
        &mut self,
        agent: Option<&str>,
        text: String,
        restart: bool,
    ) -> Result<(SessionSteerOk, Option<SteerReceipt>), SessionError> {
        let answer = move |delivery, interrupted| SessionSteerOk {
            delivery,
            interrupted: restart.then_some(interrupted),
        };
        self.guard_killed()?;
        let target = agent.unwrap_or(ROOT_AGENT);
        let not_steerable = |detail: &str| SessionError::NotSteerable {
            agent: target.to_owned(),
            detail: detail.to_owned(),
        };
        if text.is_empty() {
            return Err(not_steerable("empty text"));
        }
        let Some(entry) = self.agents.get(target) else {
            return Err(not_steerable("unknown agent"));
        };
        if entry.finished.is_some() {
            return Err(not_steerable("target is finished"));
        }
        if entry.is_native() {
            return self.handle_native_steer(target, text, restart);
        }
        // A control slot reserved before the accept records land, so the
        // injection carries its row's seq and a refusal requeues it with
        // that seq.
        let injects = entry
            .turn_steer
            .is_some_and(|t| t.main == Some(SteerClass::Injected))
            && entry.running.is_some();
        let ctl = entry.ctl.clone().filter(|_| injects);
        let permit = ctl.and_then(|ctl| ctl.try_reserve_owned().ok());
        let takes = match &permit {
            Some(_) => entry.engine_name.clone(),
            None => entry.tail_binding().engine,
        };
        self.check_texts(entry, &takes, std::slice::from_ref(&text))?;
        if let Some(permit) = permit {
            let Some(seq) = self.accept_steer(target, Delivery::Injected, &text).await else {
                return Err(broken_error());
            };
            permit.send(TurnCtl::Inject {
                text: text.clone(),
                seq,
                report: None,
            });
            self.note_injected(target, text, seq);
            return Ok((answer(Delivery::Injected, false), None));
        }
        // The degrade: the target's ordinary send queue, drained at its
        // next turn boundary exactly as a send's entry would be, and
        // projected like one once its records land.
        let Some(seq) = self.accept_steer(target, Delivery::Queued, &text).await else {
            return Err(broken_error());
        };
        if let Some(entry) = self.agents.get_mut(target) {
            entry.queue.push_back(QueuedInput {
                text,
                seq: Some(seq),
                ..QueuedInput::default()
            });
            self.kick.push(target.to_owned());
        }
        self.sync_meta().await;
        let interrupted = restart && self.interrupt_agent(target).await?;
        self.pump().await;
        self.recompute("steer queued").await;
        Ok((answer(Delivery::Queued, interrupted), None))
    }

    /// Routes a steer targeting an open native subagent node.
    fn handle_native_steer(
        &self,
        target: &str,
        text: String,
        restart: bool,
    ) -> Result<(SessionSteerOk, Option<SteerReceipt>), SessionError> {
        let not_steerable = |detail: &str| SessionError::NotSteerable {
            agent: target.to_owned(),
            detail: detail.to_owned(),
        };
        let Some(entry) = self.agents.get(target) else {
            return Err(not_steerable("unknown agent"));
        };
        if entry.engine.steer_advert().native != Some(SteerClass::Injected)
            || !entry.native_steerable
        {
            return Err(SessionError::SteerUnsupported {
                engine: entry.engine_name.clone(),
                agent: target.to_owned(),
            });
        }
        if !entry.native_turn_live {
            return Err(not_steerable("native target has no in-flight turn"));
        }
        self.check_texts(entry, &entry.engine_name, std::slice::from_ref(&text))?;
        let route = self.agents.values().find_map(|a| {
            let key = a
                .native_open
                .iter()
                .find_map(|(key, id)| (id == target).then(|| key.clone()))?;
            if a.turn_steer?.native != Some(SteerClass::Injected) {
                return None;
            }
            Some((key, a.ctl.clone()?))
        });
        let Some((key, ctl)) = route else {
            return Err(not_steerable("native target has no in-flight turn"));
        };
        let permit = ctl.try_reserve().map_err(|refused| match refused {
            mpsc::error::TrySendError::Full(()) => {
                not_steerable("the turn's control channel is full")
            }
            mpsc::error::TrySendError::Closed(()) => {
                not_steerable("native target has no in-flight turn")
            }
        })?;
        let (written, receipt) = oneshot::channel();
        let steer = NativeSteer {
            target: target.to_owned(),
            text,
            written,
        };
        permit.send(TurnCtl::InjectNative { key, steer });
        Ok((
            SessionSteerOk {
                delivery: Delivery::Injected,
                interrupted: restart.then_some(false),
            },
            Some(receipt),
        ))
    }

    /// Refuses texts for an agent's turn on `engine` when one of them is
    /// above the limit it has there. An engine that is not registered
    /// never applies, so the agent's own counts instead.
    fn check_texts(
        &self,
        agent: &Agent,
        engine: &str,
        texts: &[String],
    ) -> Result<(), SessionError> {
        let engine = self.profile_engines.get(engine).unwrap_or(&agent.engine);
        let extra = agent.system_prompt_extra.as_deref();
        texts
            .iter()
            .try_for_each(|text| input::check_text(engine.as_ref(), extra, text))
    }

    /// Remembers a text sent into the agent's running turn until that turn
    /// refuses it or ends.
    fn note_injected(&mut self, id: &str, text: String, seq: u64) {
        if let Some(agent) = self.agents.get_mut(id) {
            agent.injected.push(QueuedInput {
                text,
                seq: Some(seq),
                ..QueuedInput::default()
            });
        }
    }

    /// Records an accepted steer: `agent.steered` at accept time, then
    /// the text's single `agent.input` record - at injection on the
    /// injected path, at queue time on the queued path. Returns the
    /// input row's seq, `None` once the session is broken.
    async fn accept_steer(&mut self, target: &str, delivery: Delivery, text: &str) -> Option<u64> {
        self.emit(Event::AgentSteered(AgentSteered {
            agent_id: target.to_owned(),
            delivery,
            text: text.to_owned(),
        }))
        .await;
        self.record_input(target, text, None, delivery == Delivery::Injected)
            .await
    }

    /// Appends an `agent.input` row, carrying the binding of a bound
    /// entry and whether the input joins the running turn, and returns
    /// its seq; `None` once the session is broken and nothing was
    /// recorded.
    async fn record_input(
        &mut self,
        id: &str,
        text: &str,
        binding: Option<&Binding>,
        injected: bool,
    ) -> Option<u64> {
        self.emit(Event::AgentInput(AgentInput {
            agent_id: id.to_owned(),
            text: text.to_owned(),
            engine: binding.map(|b| b.engine.clone()),
            model: binding.map(|b| b.model.clone()),
            effort: binding.and_then(|b| b.effort.clone()),
            injected,
        }))
        .await;
        self.broken.is_none().then_some(self.last_seq)
    }

    /// Brings a completed or failed agent back to life: its queue - kept
    /// input first, then whatever the reviving request adds - drains
    /// into resume turns on its stored engine session, with cumulative
    /// caps still binding. The agent gets a
    /// fresh helper token (its old one was dropped when it finished);
    /// for the root, completion re-arms with fresh retries and a later
    /// result supersedes the previous one. A revival while the session
    /// is completed or failed returns it to running - for a child,
    /// without resuming the root.
    async fn revive(&mut self, id: &str, reason: &str) {
        if matches!(self.state, SessionState::Completed | SessionState::Failed) {
            self.record_state(
                SessionState::Running,
                reason,
                EventDetails {
                    revived: Some(id.to_owned()),
                    ..EventDetails::default()
                },
            )
            .await;
        }
        if self.broken.is_some() {
            return;
        }
        self.reopen(id);
        self.commit_transition();
        self.sync_meta().await;
    }

    fn reopen(&mut self, id: &str) {
        if id == ROOT_AGENT {
            self.armed = None;
            self.invalid_submits = 0;
            self.nudged = false;
            self.lost_nudges = 0;
        }
        let token = self.tokens.mint(&self.sid, id);
        // An agent adopted as finished carries no ladder; arm one for
        // its second life. A ladder that already exists is kept as is,
        // so an in-process disarmed backstop stays disarmed.
        let rebuilt = match self.agents.get(id) {
            Some(agent) if agent.ladder.is_none() => {
                self.build_ladder(agent.engine.as_ref(), &agent.model)
            }
            _ => None,
        };
        if let Some(agent) = self.agents.get_mut(id) {
            if agent.finished == Some(AgentStatus::Failed) {
                agent.release_rest();
            }
            agent.finished = None;
            agent.interrupted = false;
            agent.notice = None;
            agent.handoff_triggered = false;
            agent.stop_cause = None;
            agent.token = token;
            if agent.ladder.is_none() {
                agent.ladder = rebuilt;
            }
        }
    }

    /// Resolves the binding a send's `engine`, `model`, and `effort` bind
    /// its entries to, against the agent's tail binding (see
    /// [`Agent::tail_binding`]). With `engine` absent or naming the tail
    /// engine, it is the tail engine with the send's model and effort,
    /// each defaulting to the tail's. Any other engine is a switch: the
    /// engine must be registered and have had its profile named at
    /// session creation - engine sessions and credential mounts exist
    /// per profiled engine only - and since model names and effort are
    /// engine-opaque, the agent's current ones carry only when the send
    /// names the engine the agent runs now. Otherwise the model is the
    /// send's, else the engine's default, else the send is refused, and
    /// the effort is the send's or none. An effort carries only onto the
    /// model it was given for, since another one can refuse it, and a send
    /// with a blank effort carries none.
    fn resolve_binding(
        &self,
        agent: &Agent,
        engine: Option<String>,
        model: Option<String>,
        effort: Option<String>,
    ) -> Result<Binding, SessionError> {
        let named = effort.is_some();
        let effort = stated_effort(effort);
        let rebind = |from: Binding, model: Option<String>, effort: Option<String>| {
            let model = model.unwrap_or_else(|| from.model.clone());
            let kept = from.effort.filter(|_| !named && model == from.model);
            Binding {
                engine: from.engine,
                model,
                effort: effort.or(kept),
            }
        };
        let tail = agent.tail_binding();
        let engine = match engine {
            Some(engine) if engine != tail.engine => engine,
            _ => return Ok(rebind(tail, model, effort)),
        };
        if !self.meta.config.profiles.contains_key(&engine) {
            return Err(SessionError::RebindInvalid {
                detail: format!("no profile for engine {engine} was named at session creation"),
            });
        }
        let Some(adapter) = self.profile_engines.get(&engine) else {
            return Err(SessionError::RebindInvalid {
                detail: format!("engine {engine} is not registered"),
            });
        };
        input::check_extra(adapter.as_ref(), agent.system_prompt_extra.as_deref())
            .map_err(|detail| SessionError::RebindInvalid { detail })?;
        if agent.engine_name == engine {
            return Ok(rebind(agent.binding(), model, effort));
        }
        let model = model.or_else(|| self.manager.default_models.get(&engine).cloned());
        let Some(model) = model else {
            return Err(SessionError::RebindInvalid {
                detail: format!(
                    "no model: the send names none and engine {engine} has no default model"
                ),
            });
        };
        Ok(Binding {
            engine,
            model,
            effort,
        })
    }

    /// Applies a binding-only request to a completed or failed agent with
    /// no queued work: the binding entries already queued apply first,
    /// in order, then the request's. Switch-expiry notices revive the
    /// agent as [`Self::inject`] does.
    async fn apply_at_accept(&mut self, id: &str, binding: Binding) {
        let mut bindings = Vec::new();
        if let Some(agent) = self.agents.get_mut(id) {
            agent.queue.retain(|entry| match &entry.binding {
                Some(queued) if !entry.is_work() => {
                    bindings.push(queued.clone());
                    false
                }
                _ => true,
            });
        }
        bindings.push(binding);
        for binding in bindings {
            self.apply_binding(id, binding).await;
        }
        self.sync_meta().await;
    }

    /// Applies a binding to an agent with no running turn, at the drain
    /// that starts its batch (or at accept on a finished agent). A
    /// binding equal to the agent's own is a no-op. Otherwise it emits
    /// exactly one event - `agent.engine` when the engine changes,
    /// `agent.model` when only the model or effort does - and rescales
    /// the ladder to the new model's window. An engine change also swaps
    /// the adapter, expires the agent's pending waits, and resets its
    /// settings surface. A binding that escapes the pending retry (see
    /// [`Agent::escapes_retry`]) fires it at once: the sleeper is
    /// cancelled, the charged wait refunded, and the continuation nudge
    /// rides a zero-wait retry of the same kind, or a rate-limit retry when
    /// the wait was for a profile switch. Undelivered input needs
    /// none: it sits at the head of the batch about to drain. The agent
    /// row persists, and the next turn resolves its engine session from
    /// the current engine's slot - a stored session resumes, none starts
    /// fresh.
    async fn apply_binding(&mut self, id: &str, binding: Binding) {
        let Some(agent) = self.agents.get(id) else {
            return;
        };
        if agent.binding() == binding {
            return;
        }
        let switched = agent.engine_name != binding.engine;
        let adapter = if switched {
            let Some(adapter) = self.profile_engines.get(&binding.engine) else {
                tracing::warn!(
                    sid = %self.sid,
                    agent = id,
                    engine = binding.engine,
                    "queued binding names an unregistered engine; not applied"
                );
                return;
            };
            Some(Arc::clone(adapter))
        } else {
            None
        };
        let event = if switched {
            Event::AgentEngine(AgentEngine {
                agent_id: id.to_owned(),
                engine: binding.engine.clone(),
                model: binding.model.clone(),
                effort: binding.effort.clone(),
            })
        } else {
            Event::AgentModel(AgentModel {
                agent_id: id.to_owned(),
                model: binding.model.clone(),
                effort: binding.effort.clone(),
            })
        };
        self.emit(event).await;
        if self.broken.is_some() {
            return;
        }
        let Some(agent) = self.agents.get_mut(id) else {
            return;
        };
        let escape = agent.escapes_retry(&binding);
        if let Some(adapter) = adapter {
            // A turn that credited the engine nothing can still have
            // consumed input. Only a carry hands that to the next
            // engine, and none is rendered without another engine's
            // mark.
            if !agent.engine_sessions.contains_key(&agent.engine_name) {
                let left = agent.engine_name.clone();
                agent.engine_marks.entry(left).or_insert(0);
            }
            agent.engine = adapter;
            agent.engine_name = binding.engine;
            // The swap changes which engine's mark is current, and
            // interim events may sit past it: the next resume must
            // read the log to decide its bridge.
            agent.carry_dirty = true;
            // The settings surface is the adapter's; the new
            // engine's file is authored at the next turn boundary.
            agent.settings = None;
            agent.settings_ready = false;
            agent.permission_hook = None;
            agent.ask_resolved = false;
        }
        let resends = agent
            .queue
            .iter()
            .take(agent.undelivered)
            .any(QueuedInput::is_work);
        let escaped = escape.then(|| agent.cancel_retry()).flatten();
        // The profile switch a wait was for is not the new engine's.
        let escaped = escaped.filter(|_| !resends).map(|kind| match kind {
            RetryKind::Failover => RetryKind::RateLimit,
            kind => kind,
        });
        let rescale = switched || agent.model != binding.model;
        agent.model = binding.model;
        agent.effort = binding.effort;
        if rescale {
            self.rescale_ladder(id);
        }
        if switched {
            self.expire_waits_for_switch(id).await;
        }
        if let Some(kind) = escaped {
            self.schedule_retry(id, kind, 0, now_unix_ms());
        }
        self.sync_meta().await;
    }

    /// Settles the agent's pending question and approval waits as an
    /// engine switch applies - they address a native session that is
    /// ending. Each wait's harness watch is claimed first, under the
    /// same locks the ttl and timeout clocks claim theirs, so both
    /// sides settle together: an answer that raced in first is honored
    /// through its own delivery, and every answer after the apply
    /// moment reads as stale. A question expires as under `ttl_s`, an
    /// approval resolves as the standard timeout deny, and callback
    /// waits ride across untouched. The injected notices queue for the
    /// agent's next turn; the caller pumps.
    async fn expire_waits_for_switch(&mut self, id: &str) {
        let mut pending: Vec<(String, PendingKind)> = self
            .pendings
            .iter()
            .filter(|(_, p)| p.agent == id)
            .map(|(pid, p)| (pid.clone(), p.kind))
            .collect();
        pending.sort_by(|a, b| a.0.cmp(&b.0));
        for (pid, kind) in pending {
            match kind {
                PendingKind::Question => {
                    if self.waits.claim_switch_expiry(&pid) {
                        let _ = self.expire_question(&pid).await;
                    }
                }
                PendingKind::Approval => {
                    if let Some(deny) = self.waits.claim_switch_deny(&pid) {
                        let _ = self.resolve_wait(&pid, &deny).await;
                    }
                }
                PendingKind::Callback => {}
            }
        }
    }

    fn spawn_depth(&self, parent: &str) -> Result<u32, SessionError> {
        self.guard_killed()?;
        let Some(parent_agent) = self.agents.get(parent) else {
            return Err(SessionError::AgentNotFound {
                agent: parent.to_owned(),
            });
        };
        if !parent_agent.live() {
            return Err(SessionError::AgentFinished {
                agent: parent.to_owned(),
            });
        }
        let depth = parent_agent.depth + 1;
        let caps = self.meta.config.caps.clone().unwrap_or_default();
        if depth > caps.max_depth {
            return Err(SessionError::DepthExceeded {
                max: caps.max_depth,
            });
        }
        // Native nodes sit outside cap accounting.
        let live = self
            .agents
            .values()
            .filter(|a| a.live() && !a.is_native())
            .count();
        if live >= caps.max_live_agents as usize {
            return Err(SessionError::LiveAgentsExceeded {
                max: caps.max_live_agents,
            });
        }
        if self.total_spawns >= caps.max_total_spawns {
            return Err(SessionError::TotalSpawnsExceeded {
                max: caps.max_total_spawns,
            });
        }
        Ok(depth)
    }

    async fn handle_spawn(
        &mut self,
        parent: &str,
        spec: ResolvedSpawn,
        engine: Option<Arc<dyn Engine>>,
        model: Option<String>,
    ) -> Result<String, SessionError> {
        let depth = self.spawn_depth(parent)?;
        let Some(engine) = engine else {
            return Err(SessionError::UnknownEngine {
                engine: spec.engine,
            });
        };
        if !self.meta.config.profiles.contains_key(&spec.engine) {
            return Err(SessionError::NoProfile {
                engine: spec.engine,
            });
        }
        let Some(model) = model else {
            return Err(SessionError::NoModel {
                engine: spec.engine,
            });
        };
        self.total_spawns += 1;
        self.next_agent += 1;
        let id = format!("a{}", self.next_agent);
        let ladder = self.build_ladder(engine.as_ref(), &model);
        let mut child = Agent {
            parent: Some(parent.to_owned()),
            depth,
            effort: spec.effort.clone(),
            definition: spec.definition.clone(),
            tools: spec.tools,
            max_turns: spec.max_turns,
            system_prompt_extra: spec.system_prompt_extra,
            ladder,
            ..Agent::new(
                engine,
                AgentIdentity {
                    engine: spec.engine.clone(),
                    model: model.clone(),
                },
            )
        };
        self.in_transition = true;
        self.emit_record(
            Event::AgentStarted(AgentStarted {
                agent_id: id.clone(),
                parent_id: Some(parent.to_owned()),
                engine: spec.engine,
                source: AgentSource::Ctx,
                model: Some(model),
                effort: spec.effort,
                name: None,
                depth,
                definition: spec.definition,
                phase_index: None,
                phase_title: None,
            }),
            EventDetails {
                opening_input: Some(spec.prompt.clone()),
                ..EventDetails::default()
            },
        )
        .await;
        if self.broken.is_some() {
            return Err(broken_error());
        }
        let seq = self
            .record_input(&id, &spec.prompt, None, false)
            .await
            .ok_or_else(broken_error)?;
        child.token = self.tokens.mint(&self.sid, &id);
        child.queue.push_back(QueuedInput {
            text: spec.prompt,
            seq: Some(seq),
            ..QueuedInput::default()
        });
        self.agents.insert(id.clone(), child);
        self.kick.push(id.clone());
        self.commit_transition();
        self.pump().await;
        self.recompute("agent spawned").await;
        Ok(id)
    }

    /// Applies the native-node lifecycle operations one stream line
    /// reported, in stream order.
    async fn handle_native_ops(&mut self, reporter: &str, ops: Vec<NativeOp>) {
        if !self.agents.get(reporter).is_some_and(Agent::live) {
            return;
        }
        for op in ops {
            match op {
                NativeOp::Open {
                    key,
                    parent,
                    name,
                    model,
                    phase_index,
                    phase_title,
                    // The transcript source is the turn driver's to
                    // tail; the node itself records none of it.
                    transcript: _,
                    turn_live,
                    steerable,
                } => {
                    self.open_native_node(
                        reporter,
                        key,
                        parent.as_deref(),
                        NativeMeta {
                            name,
                            phase_index,
                            phase_title,
                        },
                        model,
                        (turn_live, steerable),
                    )
                    .await;
                }
                NativeOp::TurnStarted { key } => {
                    self.native_turn_started(reporter, &key);
                }
                NativeOp::Update { key, update } => {
                    self.native_task_update(reporter, &key, update).await;
                }
                NativeOp::Events { key, events } => {
                    self.native_events(reporter, &key, events).await;
                }
                NativeOp::Close { key, end } => {
                    self.close_native_node(reporter, &key, end).await;
                }
            }
        }
    }

    /// Marks the node open under `key` as carrying an in-flight engine
    /// turn: from here it is a valid steer target until it closes. A
    /// key with no open node dropped its node already.
    fn native_turn_started(&mut self, reporter: &str, key: &str) {
        let id = self
            .agents
            .get(reporter)
            .and_then(|a| a.native_open.get(key))
            .cloned();
        if let Some(id) = id
            && let Some(node) = self.agents.get_mut(&id)
        {
            node.native_turn_live = true;
        }
    }

    /// Emits a node-attributed `task.update`: the task backs the node
    /// open under `key`, so the update carries that node's agent id. A
    /// key no node is open under attributes to the reporting agent, the
    /// plain-task behavior.
    async fn native_task_update(&mut self, reporter: &str, key: &str, mut update: TaskUpdate) {
        update.agent_id = self
            .agents
            .get(reporter)
            .and_then(|a| a.native_open.get(key))
            .cloned()
            .unwrap_or_else(|| reporter.to_owned());
        self.emit(Event::TaskUpdate(update)).await;
    }

    /// Emits a native node's transcript events under its agent id, and
    /// feeds any file writes they carry to the lock observer as the
    /// node's writes. Events for a key with no open node drop: the node
    /// already closed, and its transcript is not the reporter's
    /// conversation.
    async fn native_events(&mut self, reporter: &str, key: &str, events: Vec<Event>) {
        let Some(id) = self
            .agents
            .get(reporter)
            .and_then(|a| a.native_open.get(key))
            .cloned()
        else {
            return;
        };
        for event in events {
            let event = attribute(event, &id);
            let written = locks::written_path(&event);
            self.emit(event).await;
            if let Some(path) = written {
                self.observe_write(&id, path).await;
            }
        }
    }

    /// Opens an observe-only native node under the reporting agent, or
    /// under one of its still-open nodes when a parent key names it.
    /// The node gets an ordinary session agent id, one level below its
    /// parent, but no cap consumes a slot or blocks the open: the
    /// engine alone decides these spawns.
    async fn open_native_node(
        &mut self,
        reporter: &str,
        key: String,
        parent_key: Option<&str>,
        native: NativeMeta,
        model: Option<String>,
        (turn_live, steerable): (bool, bool),
    ) {
        let (engine, engine_name, parent) = {
            let Some(rep) = self.agents.get(reporter) else {
                return;
            };
            if rep.native_open.contains_key(&key) {
                tracing::debug!(sid = %self.sid, agent = reporter, key, "native node already open");
                return;
            }
            let parent = match parent_key.map(|key| rep.native_open.get(key)) {
                Some(Some(id)) => id.clone(),
                Some(None) => {
                    tracing::warn!(
                        sid = %self.sid, agent = reporter, parent_key,
                        "native parent key is not open; parenting under the reporting agent"
                    );
                    reporter.to_owned()
                }
                None => reporter.to_owned(),
            };
            (Arc::clone(&rep.engine), rep.engine_name.clone(), parent)
        };
        let depth = self.agents.get(&parent).map_or(0, |p| p.depth) + 1;
        self.next_agent += 1;
        let id = format!("a{}", self.next_agent);
        self.emit(Event::AgentStarted(AgentStarted {
            agent_id: id.clone(),
            parent_id: Some(parent.clone()),
            engine: engine_name.clone(),
            source: AgentSource::Native,
            model: model.clone(),
            effort: None,
            name: native.name.clone(),
            depth,
            definition: None,
            phase_index: native.phase_index,
            phase_title: native.phase_title.clone(),
        }))
        .await;
        if self.broken.is_some() {
            return;
        }
        self.agents.insert(
            id.clone(),
            Agent {
                parent: Some(parent),
                depth,
                native: Some(native),
                native_open: HashMap::new(),
                native_turn_live: turn_live,
                native_steerable: steerable,
                ..Agent::new(
                    engine,
                    AgentIdentity {
                        engine: engine_name,
                        model: model.unwrap_or_default(),
                    },
                )
            },
        );
        if let Some(rep) = self.agents.get_mut(reporter) {
            rep.native_open.insert(key, id);
        }
        self.sync_meta().await;
    }

    /// Closes a native node at its engine-reported end. A key that is
    /// not open drops: the node already closed, and a later report for
    /// the same engine-side work opens a fresh node.
    async fn close_native_node(&mut self, reporter: &str, key: &str, end: NativeEnd) {
        let Some(id) = self
            .agents
            .get_mut(reporter)
            .and_then(|a| a.native_open.remove(key))
        else {
            return;
        };
        let (status, cause, message) = match end {
            NativeEnd::Completed { message } => (AgentStatus::Completed, None, message),
            NativeEnd::Failed { cause, message } => {
                (AgentStatus::Failed, Some(cause), Some(message))
            }
            NativeEnd::Orphaned => (AgentStatus::Orphaned, None, None),
        };
        self.finish_agent(&id, status, cause, message, false).await;
    }

    /// Closes every still-open native node the agent's stream reported:
    /// the reporting process is gone, and a node never outlives it.
    async fn orphan_native_nodes(&mut self, reporter: &str) {
        let mut open: Vec<String> = match self.agents.get_mut(reporter) {
            Some(agent) => agent.native_open.drain().map(|(_, id)| id).collect(),
            None => return,
        };
        open.sort_by_key(|id| agent_number(id));
        for id in open {
            self.finish_agent(&id, AgentStatus::Orphaned, None, None, false)
                .await;
        }
    }

    /// Session teardown: every open native node closes orphaned, its
    /// reporting process ending with the session's turns.
    async fn orphan_all_native_nodes(&mut self) {
        let reporters: Vec<String> = self
            .agents
            .iter()
            .filter(|(_, a)| !a.native_open.is_empty())
            .map(|(id, _)| id.clone())
            .collect();
        for reporter in reporters {
            self.orphan_native_nodes(&reporter).await;
        }
    }

    /// Ends the session for this task in any case. The meta is written ahead
    /// of the log, as [`SessionMeta::ending`] says: a daemon that dies on
    /// the way leaves a session that never runs again, and the next start
    /// or kill finishes this one. An error says that the stored state does
    /// not have the end, which another kill writes.
    async fn handle_kill(&mut self, reason: &str) -> Result<(), SessionError> {
        if self.broken.is_some() {
            // A failed append may have reached disk. Only the stored prefix
            // can say which parts of an unfinished transition took effect.
            let store = Arc::clone(&self.store);
            let hub = Arc::clone(&self.hub);
            let sid = self.sid.clone();
            let reason = reason.to_owned();
            let (_, meta) =
                super::run_store(move || super::store_kill(store.as_ref(), &hub, &sid, &reason))
                    .await?;
            self.state = meta.state;
            self.meta = meta;
            self.pendings.clear();
            for (id, agent) in &mut self.agents {
                self.tokens.remove(&self.sid, id);
                if let Some(row) = self.meta.agents.get(id) {
                    agent.finished = row.status;
                    agent.stop_cause = row.stop_cause;
                }
            }
            return Ok(());
        }
        if self.state != SessionState::Killed {
            self.state = SessionState::Killed;
            self.meta.state = SessionState::Killed;
            self.meta.stop_cause = Some(StopCause::Interrupted);
            self.meta.ending = Some(reason.to_owned());
            self.sync_meta().await;
            self.end_agents().await;
        }
        let Some(reason) = self.meta.ending.clone() else {
            return Ok(());
        };
        if !self.sync_meta().await {
            return Err(SessionError::Internal {
                detail: "the kill is not stored".to_owned(),
            });
        }
        self.emit(Event::SessionState(SessionStateChange {
            state: SessionState::Killed,
            stop_cause: self.meta.stop_cause,
            reason: Some(reason),
        }))
        .await;
        // The log of a broken session takes no event.
        if self.broken.is_none() {
            self.meta.ending = None;
            self.sync_meta().await;
        }
        Ok(())
    }

    /// Stops every turn and ends every live agent of a killed session.
    async fn end_agents(&mut self) {
        self.settle_turns(|_| true).await;
        self.cancel_all_turns();
        self.pendings.clear();
        // The kill ends every reporting process, so open native nodes
        // close orphaned, never killed.
        self.orphan_all_native_nodes().await;
        let live: Vec<String> = self
            .agents
            .iter()
            .filter(|(_, a)| a.live())
            .map(|(id, _)| id.clone())
            .collect();
        for id in live {
            self.finish_agent(
                &id,
                AgentStatus::Killed,
                None,
                Some("session killed".to_owned()),
                false,
            )
            .await;
        }
        // A broken log leaves only the metadata half of the kill available.
        if self.broken.is_some() {
            for (id, agent) in &mut self.agents {
                if agent.live() {
                    let status = if agent.is_native() {
                        AgentStatus::Orphaned
                    } else {
                        AgentStatus::Killed
                    };
                    agent.finished = Some(status);
                    agent.stop_cause = Some(super::finish_cause(status, false));
                    agent.queue.clear();
                    agent.held = Held::default();
                    self.tokens.remove(&self.sid, id);
                }
            }
        }
    }

    /// Interrupts work in flight without ending the session: a named
    /// agent's running turn or pending retry, or every agent's when none
    /// is named. Cancelling a turn's token lands it on the interrupt
    /// branch of [`Self::on_turn_ended`], which neither finishes the
    /// agent nor arms the backstop; the queue, sandbox binding, helper
    /// token, and engine session all survive, so the next message resumes
    /// the same conversation. The input of a turn cancelled once its process
    /// started stays consumed. That of a turn whose process never started
    /// goes back to the head of the queue, where the input a pending retry
    /// was to send still is, and goes out with that message. For a target
    /// with nothing running or pending it is a no-op that still returns ok,
    /// except that the rest of a split batch, which a restart leaves with an
    /// idle live agent, loses its binding.
    async fn handle_interrupt(&mut self, agent: Option<&str>) -> Result<(), SessionError> {
        self.guard_killed()?;
        if let Some(target) = agent {
            let Some(entry) = self.agents.get(target) else {
                return Err(SessionError::AgentNotFound {
                    agent: target.to_owned(),
                });
            };
            if entry.is_native() {
                return Err(SessionError::ObserveOnly {
                    agent: target.to_owned(),
                });
            }
            self.interrupt_agent(target).await?;
        } else {
            let mut targets: Vec<(bool, String)> = self
                .agents
                .iter()
                .map(|(id, a)| (a.running.is_some() || a.retry.is_some(), id, a))
                .filter(|(busy, _, a)| *busy || a.holds_rest())
                .map(|(busy, id, _)| (busy, id.clone()))
                .collect();
            // The end of a wait starts the turns of idle agents with queued
            // input. Those agents go first, so that the interrupt does not
            // hit the turns it starts.
            targets.sort_by_key(|(busy, _)| *busy);
            for (_, id) in targets {
                self.interrupt_agent(&id).await?;
            }
        }
        Ok(())
    }

    /// Cancels one agent's running turn and pending retry, if it has
    /// either. A running turn's cancel handle stays in place until the turn
    /// task reports the process gone, so no follow-up turn starts while the
    /// old process is still terminating; [`Self::on_turn_ended`] clears it
    /// and settles the agent. A cancelled retry has no turn task to report
    /// back, so it settles here: the up-front wait charge goes back to its
    /// kind's counter (the operator cut the wait short) and the interrupt
    /// lands as it would for a running turn - nothing auto-resumes, the
    /// rest of a split batch included. The rest a live agent holds loses its
    /// binding either way, so a switch takes it along. Behind a turn whose
    /// process never started it is held once that turn ends. Returns whether
    /// this call cancelled a turn or a retry; a turn whose cancel was already
    /// requested does not count.
    async fn interrupt_agent(&mut self, id: &str) -> Result<bool, SessionError> {
        let Some(agent) = self.agents.get_mut(id) else {
            return Ok(false);
        };
        let retried = agent.cancel_retry().is_some();
        if retried {
            agent.hold_batch();
            agent.interrupted = true;
            agent.repeat = None;
        }
        agent.held.runs_on = false;
        let split = agent.holds_rest();
        if split {
            if agent.running.is_some() {
                agent.held.left_behind = agent.rest_len(0);
            }
            agent.release_rest();
        }
        let checkpointed = (retried || split) && self.sync_meta().await;
        let Some(agent) = self.agents.get(id) else {
            return Ok(false);
        };
        if let Some(token) = &agent.running {
            let fresh = !token.is_cancelled();
            token.cancel();
            Ok(fresh || retried)
        } else {
            if retried {
                let refund = CancelledRetry {
                    turns_used: agent.turns_used,
                    rate_waited_s: agent.rate_waited_s,
                    rate_backoff: agent.rate_backoff,
                    overload_waited_s: agent.overload_waited_s,
                    overload_backoff: agent.overload_backoff,
                    held: agent.held.len,
                    queue: (!checkpointed).then(|| agent.queue.iter().cloned().collect()),
                    input_turn: agent.input_turn.as_ref().map(|turn| turn.meta.clone()),
                };
                let logged = self.on_operator_interrupt(id, Some(refund)).await;
                if !logged && !checkpointed {
                    return Err(broken_error());
                }
            }
            Ok(retried)
        }
    }

    /// Records a credential-profile switch for one of the session's
    /// engines and applies it the moment no turn is running: an idle
    /// session recreates its sandbox at once, a running one after its
    /// turns end. The switch changes only the credential mount; the
    /// engine session, transcript, and per-agent counters carry over,
    /// so the next turn resumes the same conversation under the new
    /// account.
    async fn handle_set_profile(
        &mut self,
        engine: String,
        profile: String,
    ) -> Result<(), SessionError> {
        if self.state == SessionState::Killed {
            return Err(SessionError::Killed {
                sid: self.sid.clone(),
            });
        }
        if !self.meta.config.profiles.contains_key(&engine) {
            return Err(SessionError::EngineNotInSession { engine });
        }
        // A switch to the mounted profile is a no-op; still record it so
        // a pending switch of the engine is superseded.
        self.pending_profiles.insert(engine, profile);
        self.maybe_switch_profile().await;
        Ok(())
    }

    /// Applies the pending profile switches once no turn is running, one
    /// engine after the other. When one is due and could not be applied it
    /// stays pending, and so do the agents that wait for it. No turn may
    /// start then, since the container that is left can have the old mount.
    /// A timer tries again at the returned time, in wall-clock unix
    /// milliseconds.
    async fn maybe_switch_profile(&mut self) -> Option<i64> {
        if self.broken.is_some()
            || self.state == SessionState::Killed
            || self.agents.values().any(|a| a.running.is_some())
        {
            return None;
        }
        while let Some((engine, profile)) = self.pending_profiles.pop_first() {
            if let Err(error) = self.switch_profile(&engine, &profile).await {
                self.pending_profiles.insert(engine.clone(), profile);
                return Some(self.put_off_switch(&engine, &error).await);
            }
            self.switch_failures = 0;
            self.switch_timer = None;
        }
        None
    }

    /// Applies one profile switch: discards the live container, records the
    /// switch on the timeline, and stores the new mount. The next turn
    /// provisions a container with that mount. When the profile is already
    /// mounted there is nothing to switch. Either way the agents that wait
    /// for the switch get their retry.
    ///
    /// The container goes first. A daemon that dies before the new profile
    /// is stored leaves the old one and the held agents, so the switch is
    /// done again; from then on no container is left. No turn starts in
    /// between. The timeline goes ahead of the store, so a daemon that dies
    /// in between leaves a record too many and never misses one.
    async fn switch_profile(&mut self, engine: &str, profile: &str) -> io::Result<()> {
        let mounted = self.meta.config.profiles.get(engine).cloned();
        let switched = mounted.as_deref() != Some(profile);
        if switched {
            self.runner.recycle(&self.sid).await?;
        }
        self.log_profile(engine, profile, switched).await;
        if self.broken.is_some() {
            // The log misses the switch, so the store does not get it.
            return Ok(());
        }
        if switched {
            let profiles = &mut self.meta.config.profiles;
            profiles.insert(engine.to_owned(), profile.to_owned());
        }
        let mut held: Vec<String> = self
            .agents
            .iter()
            .filter(|(_, a)| a.engine_name == engine)
            .filter(|(_, a)| matches!(&a.retry, Some(r) if r.kind == RetryKind::Failover))
            .map(|(id, _)| id.clone())
            .collect();
        held.sort_by_key(|id| agent_number(id));
        self.set_retry_kind(&held, RetryKind::RateLimit);
        if (switched || !held.is_empty())
            && !self.sync_meta().await
            && let Some(mounted) = mounted.filter(|_| switched)
        {
            // A container is provisioned from the stored profile.
            let profiles = &mut self.meta.config.profiles;
            profiles.insert(engine.to_owned(), mounted);
            self.set_retry_kind(&held, RetryKind::Failover);
            return Err(io::Error::other("the new profile could not be stored"));
        }
        self.logged_profiles.remove(engine);
        if switched {
            // The new profile's env may carry different base-URL values, so
            // the admissions rebuild and live enforcement is told to re-read
            // the policy.
            self.env_admissions = self.derive_env_admissions().await;
            self.notify_egress_refresh();
            // Session files can carry per-profile provider selection, so the
            // switch re-authors them here; the next turn, watched or not,
            // must read the new profile's routing.
            self.write_session_files().await;
        }
        for id in held {
            // A retry restored at adoption stays unarmed.
            let retry = self.agents.get_mut(&id).and_then(|a| a.retry.as_mut());
            if !retry.is_some_and(|retry| std::mem::take(&mut retry.armed)) {
                continue;
            }
            self.emit(Event::EngineResumed(EngineAttempt {
                agent_id: id.clone(),
                attempt: 1,
                detail: format!("resuming under profile {profile}"),
                retry_at: None,
            }))
            .await;
            self.arm_retry(&id);
        }
        Ok(())
    }

    /// Records on the timeline that `engine` runs under `profile`, unless the
    /// log says so already: a switch that is tried again is named once.
    async fn log_profile(&mut self, engine: &str, profile: &str, switched: bool) {
        let logged = self.logged_profiles.get(engine);
        let names_it = logged.map_or(!switched, |logged| logged == profile);
        if names_it {
            return;
        }
        self.emit(Event::SessionProfile(SessionProfile {
            engine: engine.to_owned(),
            profile: profile.to_owned(),
        }))
        .await;
        let logged = &mut self.logged_profiles;
        logged.insert(engine.to_owned(), profile.to_owned());
    }

    /// Corrects switches that reached the log before the stored configuration.
    async fn restore_profiles(&mut self, logged: BTreeMap<String, String>) {
        for (engine, logged) in logged {
            let Some(stored) = self.meta.config.profiles.get(&engine).cloned() else {
                continue;
            };
            if stored != logged {
                self.emit(Event::SessionProfile(SessionProfile {
                    engine,
                    profile: stored,
                }))
                .await;
            }
        }
    }

    /// Turns the pending retries of `agents` into ones of `kind`, due now.
    fn set_retry_kind(&mut self, agents: &[String], kind: RetryKind) {
        for id in agents {
            if let Some(retry) = self.agents.get_mut(id).and_then(|a| a.retry.as_mut()) {
                retry.kind = kind;
                retry.due_ms = now_unix_ms();
            }
        }
    }

    /// Schedules another try of the switches that could not be applied and
    /// returns when it is due. The session's log tells of the first failure
    /// in a row.
    async fn put_off_switch(&mut self, engine: &str, error: &io::Error) -> i64 {
        let wait_s = (1_u32 << self.switch_failures.min(6)).min(SWITCH_WAIT_MAX_S);
        self.switch_failures = self.switch_failures.saturating_add(1);
        let detail = error_chain(error);
        tracing::warn!(sid = %self.sid, engine, error = detail, wait_s, "profile switch failed");
        let token = CancellationToken::new();
        let unit = self.manager.rate_limit_unit;
        let due_ms = due_after(now_unix_ms(), unit, u64::from(wait_s));
        self.switch_timer = Some((token.clone().drop_guard(), due_ms));
        let sleep = unit.saturating_mul(wait_s);
        let tx = self.turn_tx.clone();
        self.turns.spawn(async move {
            tokio::select! {
                () = token.cancelled() => {}
                () = tokio::time::sleep(sleep) => {
                    let _ = tx.send(TurnMsg::SwitchDue).await;
                }
            }
        });
        if self.switch_failures == 1 {
            self.emit(Event::Log(Log {
                level: "warn".to_owned(),
                message: format!(
                    "engine {engine}: the profile switch could not be applied and is tried \
                     again; no turn runs until then: {detail}"
                ),
            }))
            .await;
        }
        due_ms
    }

    /// Derives the egress admissions the current profile and session
    /// env grant: for each profiled engine, the values of its declared
    /// base-URL keys in both layers. A value that derives nothing (the
    /// profile file is host-side and never wire-validated) is logged
    /// and admits nothing; the session runs on regardless.
    async fn derive_env_admissions(&self) -> Vec<EnvAdmission> {
        let mut admissions = Vec::new();
        for (engine, adapter) in &self.profile_engines {
            let keys = adapter.base_url_keys();
            if keys.is_empty() {
                continue;
            }
            let profile = self.stored_profile(engine).await.env;
            for key in keys {
                for env in [&profile, &self.meta.config.env] {
                    let Some(value) = env.get(*key) else {
                        continue;
                    };
                    match admission_from_url(value) {
                        Ok(admission) => admissions.push(admission),
                        Err(detail) => tracing::warn!(
                            sid = %self.sid,
                            engine,
                            key,
                            detail,
                            "base-url env value admits nothing"
                        ),
                    }
                }
            }
        }
        admissions
    }

    /// Hands the session id to the installed egress-refresh hook, when
    /// one exists.
    fn notify_egress_refresh(&self) {
        let hook = self
            .egress_refresh
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(hook) = hook.as_ref() {
            hook(&self.sid);
        }
    }

    /// Ends the task of a finished session for good, so a session being
    /// deleted cannot be reopened by a send racing the deletion.
    fn handle_close(&mut self) -> Result<(), SessionError> {
        if !matches!(
            self.state,
            SessionState::Completed | SessionState::Failed | SessionState::Killed
        ) {
            return Err(SessionError::NotFinished {
                sid: self.sid.clone(),
            });
        }
        self.closed = true;
        Ok(())
    }

    /// A `ctx result` submit from the root agent. With a schema, the
    /// payload must validate against it; without one, the payload becomes
    /// the result text. Either way a valid submit arms completion.
    async fn handle_submit_result(
        &mut self,
        agent: &str,
        payload: Value,
    ) -> Result<(), SessionError> {
        self.guard_killed()?;
        if agent != ROOT_AGENT {
            return Err(SessionError::RootOnly);
        }
        if self.armed.is_some() {
            return Err(SessionError::ResultSubmitted);
        }
        let Some(schema) = self.meta.config.result_schema.clone() else {
            let text = match payload {
                Value::String(text) => text,
                other => other.to_string(),
            };
            self.armed = Some(ArmedResult {
                structured: None,
                text: Some(text),
            });
            return Ok(());
        };
        // The shim relays stdin verbatim, so a payload may arrive as the
        // raw text; it must parse before it can validate.
        let value = match payload {
            Value::String(text) => match serde_json::from_str::<Value>(&text) {
                Ok(value) => value,
                Err(e) => {
                    return self
                        .reject_result(format!("payload is not valid JSON: {e}"))
                        .await;
                }
            },
            other => other,
        };
        let validator = match jsonschema::draft202012::new(&schema) {
            Ok(validator) => validator,
            // The schema compiled at session creation; a failure here is
            // a bug, not the agent's payload.
            Err(e) => {
                return Err(SessionError::Internal {
                    detail: format!("result schema failed to compile: {e}"),
                });
            }
        };
        let errors: Vec<String> = validator
            .iter_errors(&value)
            .map(|e| {
                let path = e.instance_path().to_string();
                if path.is_empty() {
                    e.to_string()
                } else {
                    format!("{path}: {e}")
                }
            })
            .collect();
        if !errors.is_empty() {
            return self.reject_result(errors.join("; ")).await;
        }
        self.armed = Some(ArmedResult {
            structured: Some(value),
            text: None,
        });
        Ok(())
    }

    /// Counts one rejected submit against `max_result_retries` and fails
    /// the session when they are spent. The error carries the validation
    /// detail the submitting agent reads.
    async fn reject_result(&mut self, detail: String) -> Result<(), SessionError> {
        self.invalid_submits += 1;
        // The rejection is otherwise visible only on the agent's stderr;
        // the log line lets wire callers watch the retry loop burn down.
        self.emit(Event::Log(Log {
            level: "warn".to_owned(),
            message: format!("result submit {} rejected: {detail}", self.invalid_submits),
        }))
        .await;
        let max = self
            .meta
            .config
            .caps
            .clone()
            .unwrap_or_default()
            .max_result_retries;
        if self.invalid_submits >= max {
            self.settle_turns(|id| id == ROOT_AGENT).await;
            // Failing the root abandons its turn, so the turn task's end
            // report drops at the stale-turn guard and never orphans the
            // nodes it opened; orphan them here first.
            self.orphan_native_nodes(ROOT_AGENT).await;
            self.finish_agent(
                ROOT_AGENT,
                AgentStatus::Failed,
                None,
                Some("result retries exhausted".to_owned()),
                false,
            )
            .await;
            self.set_state(SessionState::Failed, "result retries exhausted")
                .await;
        }
        Err(SessionError::ResultInvalid { detail })
    }

    /// Emits `tool.started` for a helper operation, attributed like a
    /// notify: the agent must exist and be live.
    async fn handle_helper_tool_started(
        &mut self,
        agent: String,
        id: String,
        tool: String,
        args: Value,
    ) -> Result<(), SessionError> {
        self.guard_killed()?;
        let Some(entry) = self.agents.get(&agent) else {
            return Err(SessionError::AgentNotFound { agent });
        };
        if !entry.live() {
            return Err(SessionError::AgentFinished { agent });
        }
        self.emit(Event::ToolStarted(ToolStarted {
            agent_id: agent,
            call_id: id,
            tool,
            args,
            display_name: None,
        }))
        .await;
        Ok(())
    }

    /// Emits `tool.finished` for a helper operation.
    async fn handle_helper_tool_finished(
        &mut self,
        id: String,
        ok: bool,
        result: Option<Value>,
        error: Option<String>,
    ) -> Result<(), SessionError> {
        self.guard_killed()?;
        self.emit(Event::ToolFinished(ToolFinished {
            call_id: id,
            ok,
            result,
            error,
        }))
        .await;
        Ok(())
    }

    /// The shared prologue of every wait-registering command: refuses a
    /// killed session, a missing or finished agent, and a duplicate id,
    /// then records the pending wait.
    fn register_wait(
        &mut self,
        agent: &str,
        kind: PendingKind,
        id: &str,
    ) -> Result<(), SessionError> {
        self.guard_killed()?;
        let Some(entry) = self.agents.get(agent) else {
            return Err(SessionError::AgentNotFound {
                agent: agent.to_owned(),
            });
        };
        if !entry.live() {
            return Err(SessionError::AgentFinished {
                agent: agent.to_owned(),
            });
        }
        if self.pendings.contains_key(id) {
            return Err(SessionError::PendingExists { id: id.to_owned() });
        }
        self.pendings.insert(
            id.to_owned(),
            Pending {
                agent: agent.to_owned(),
                kind,
                detached: false,
                async_form: None,
                native: false,
            },
        );
        Ok(())
    }

    async fn handle_register_pending(
        &mut self,
        agent: String,
        kind: PendingKind,
        id: String,
    ) -> Result<(), SessionError> {
        self.register_wait(&agent, kind, &id)?;
        self.recompute("wait registered").await;
        Ok(())
    }

    async fn handle_detach_pending(&mut self, id: &str) -> Result<(), SessionError> {
        self.guard_killed()?;
        let Some(pending) = self.pendings.get_mut(id) else {
            return Err(SessionError::PendingNotFound { id: id.to_owned() });
        };
        pending.detached = true;
        self.recompute("blocking window lapsed").await;
        Ok(())
    }

    async fn handle_resolve_pending(
        &mut self,
        id: &str,
        answer: &str,
    ) -> Result<PendingResolution, SessionError> {
        self.guard_killed()?;
        let Some(resolution) = self.resolve_wait(id, answer).await else {
            return Err(SessionError::PendingNotFound { id: id.to_owned() });
        };
        match resolution {
            PendingResolution::Blocking => self.recompute("wait resolved").await,
            PendingResolution::Injected => {
                self.pump().await;
                self.recompute("late answer injected").await;
            }
        }
        Ok(resolution)
    }

    /// Removes a pending wait; a detached wait's answer is injected as
    /// a message for the owning agent's next turn, and an async
    /// question's answer is delivered as its input. `None` for an
    /// unknown id. The caller pumps and recomputes.
    async fn resolve_wait(&mut self, id: &str, answer: &str) -> Option<PendingResolution> {
        let pending = self.pendings.remove(id)?;
        if !pending.detached {
            return Some(PendingResolution::Blocking);
        }
        let message = match pending.kind {
            // The model never saw an async question's id, so its answer
            // names the question by its words.
            PendingKind::Question => {
                match pending.async_form.as_ref().and_then(|f| f.prompt.as_ref()) {
                    Some(prompt) => format!(
                        "Answer to question {id} ({}): {answer}",
                        Value::String(prompt.clone())
                    ),
                    None => format!("Answer to question {id}: {answer}"),
                }
            }
            PendingKind::Approval => format!("Answer to approval {id}: {answer}"),
            PendingKind::Callback => format!("Result of tool call {id}: {answer}"),
        };
        if pending.is_async() {
            self.deliver_async_answer(&pending.agent, message).await;
        } else {
            self.inject(&pending.agent, message).await;
        }
        Some(PendingResolution::Injected)
    }

    /// Registers a question's pending wait and emits `question.asked` in
    /// one step, so the event and the wait can never diverge. Returns the
    /// session's question blocking window in policy seconds and its `ttl_s`
    /// wall-clock bound, if one is set.
    async fn handle_ask(
        &mut self,
        agent: String,
        id: String,
        spec: AskSpec,
    ) -> Result<(u64, Option<u64>), SessionError> {
        self.register_wait(&agent, PendingKind::Question, &id)?;
        self.emit(Event::QuestionAsked(QuestionAsked {
            question_id: id,
            agent_id: agent,
            questions: spec.questions,
            r#async: false,
        }))
        .await;
        self.recompute("question asked").await;
        Ok((self.question_block_s(), self.question_ttl_s()))
    }

    /// Expires an outstanding question: claims and removes its pending,
    /// emits `question.expired`, and injects the expiry notice when the
    /// wait had already detached. A blocking pending gets no injection; the
    /// helper still on the connection receives the expiry directly.
    async fn handle_expire_question(
        &mut self,
        id: &str,
    ) -> Result<PendingResolution, SessionError> {
        self.guard_killed()?;
        let Some(resolution) = self.expire_question(id).await else {
            return Err(SessionError::PendingNotFound { id: id.to_owned() });
        };
        match resolution {
            PendingResolution::Blocking => self.recompute("question expired").await,
            PendingResolution::Injected => {
                self.pump().await;
                self.recompute("question expiry injected").await;
            }
        }
        Ok(resolution)
    }

    /// Removes a question's pending wait and emits `question.expired`; a
    /// detached wait gets the expiry notice injected for the asking
    /// agent's next turn, unless the question is async. `None` for an
    /// unknown id. The caller pumps and recomputes.
    async fn expire_question(&mut self, id: &str) -> Option<PendingResolution> {
        let pending = self.pendings.remove(id)?;
        let agent = pending.agent.clone();
        self.emit(Event::QuestionExpired(QuestionExpired {
            question_id: id.to_owned(),
            agent_id: agent.clone(),
        }))
        .await;
        if !pending.detached || pending.is_async() {
            return Some(PendingResolution::Blocking);
        }
        let message = format!(
            "Question {id} expired with no answer; none is coming, proceed on your own judgment."
        );
        self.inject(&agent, message).await;
        Some(PendingResolution::Injected)
    }

    /// Registers one engine-asked question on the ctx question surface:
    /// the pending wait, the shared answer watch, and the
    /// `question.asked` event land in one step, attributed to the native
    /// node that asked or to the reporting agent itself. A waiter task
    /// owns the `ttl_s` deadline - the engine side has none - and routes
    /// the answer or the expiry back into the reporting agent's running
    /// turn, whose parser replies to the engine. An async question skips
    /// the route and arms its own `ttl_s` timer.
    async fn register_native_question(
        &mut self,
        reporter: &str,
        turn: u32,
        question: NativeQuestion,
    ) {
        let attributed = question
            .node
            .as_deref()
            .and_then(|key| {
                self.agents
                    .get(reporter)
                    .and_then(|a| a.native_open.get(key))
            })
            .cloned()
            .unwrap_or_else(|| reporter.to_owned());
        let id = question.id;
        let is_async = question.is_async;
        if let Err(e) = self.register_wait(&attributed, PendingKind::Question, &id) {
            self.refuse_native_question(reporter, id, &e.to_string(), is_async)
                .await;
            return;
        }
        // The watch map is shared across sessions and keyed by the
        // engine-minted id, so a colliding registration must refuse
        // instead of clobbering the watch already open under the key.
        let (tx, mut rx) = watch::channel(None);
        let collided = {
            let mut questions = self.waits.questions();
            match questions.entry(id.clone()) {
                Entry::Occupied(_) => true,
                Entry::Vacant(entry) => {
                    entry.insert(Question {
                        sid: self.sid.clone(),
                        questions: question.questions.clone(),
                        tx,
                    });
                    false
                }
            }
        };
        if collided {
            self.pendings.remove(&id);
            self.refuse_native_question(reporter, id, "id already open", is_async)
                .await;
            return;
        }
        if is_async {
            let prompt = match question.questions.as_slice() {
                [only] => Some(only.prompt.clone()),
                _ => None,
            };
            self.arm_async_question(&id, prompt);
        }
        self.emit(Event::QuestionAsked(QuestionAsked {
            question_id: id.clone(),
            agent_id: attributed,
            questions: question.questions,
            r#async: is_async,
        }))
        .await;
        if is_async {
            self.recompute("question asked").await;
            return;
        }
        // The route holds the owner's stall timer, so it is in place before
        // the recompute that syncs the holds.
        let cancel = CancellationToken::new();
        self.native_questions.insert(
            id.clone(),
            NativeQuestionRoute {
                owner: reporter.to_owned(),
                turn,
                cancel: cancel.clone(),
            },
        );
        self.recompute("question asked").await;
        let ttl = self.question_ttl_s().map(Duration::from_secs);
        let tx = self.turn_tx.clone();
        let agent = reporter.to_owned();
        self.turns.spawn(async move {
            let deadline = ttl.map(|ttl| tokio::time::Instant::now() + ttl);
            let resolved = tokio::select! {
                () = cancel.cancelled() => return,
                resolved = rx.wait_for(Option::is_some) => {
                    let Ok(outcome) = resolved else { return };
                    Some(outcome.clone())
                }
                () = tokio::time::sleep_until(
                    deadline.unwrap_or_else(tokio::time::Instant::now),
                ), if deadline.is_some() => None,
            };
            match resolved.flatten() {
                // A switch-claimed expiry settles the session side
                // itself, and the turn it would answer into is gone
                // with the switch.
                Some(QuestionOutcome::Answer(answers)) => {
                    let _ = tx
                        .send(TurnMsg::QuestionAnswered {
                            agent,
                            turn,
                            id,
                            answers,
                        })
                        .await;
                }
                Some(QuestionOutcome::Expired) => {}
                None => {
                    let _ = tx.send(TurnMsg::QuestionDeadline { id }).await;
                }
            }
        });
    }

    /// Logs an engine question that could not register. A question the
    /// engine waits on resolves back to the parser as expired, so the
    /// engine never parks on a wait that does not exist; an async one
    /// has nothing to resolve.
    async fn refuse_native_question(
        &mut self,
        reporter: &str,
        id: String,
        reason: &str,
        is_async: bool,
    ) {
        let message = if is_async {
            format!("engine question {id} not registered ({reason})")
        } else {
            format!("engine question {id} not registered ({reason}); resolved as expired")
        };
        self.emit(Event::Log(Log {
            level: "warn".to_owned(),
            message,
        }))
        .await;
        if !is_async {
            self.deliver_to_turn(reporter, TurnCtl::ExpireQuestion { id })
                .await;
        }
    }

    /// Marks a just-registered question async and arms its `ttl_s` timer.
    fn arm_async_question(&mut self, id: &str, prompt: Option<String>) {
        let ttl = self.question_ttl_s().map(|ttl_s| {
            let cancel = CancellationToken::new();
            let token = cancel.clone();
            let tx = self.turn_tx.clone();
            let id = id.to_owned();
            self.turns.spawn(async move {
                tokio::select! {
                    () = token.cancelled() => {}
                    () = tokio::time::sleep(Duration::from_secs(ttl_s)) => {
                        let _ = tx.send(TurnMsg::QuestionDeadline { id }).await;
                    }
                }
            });
            cancel.drop_guard()
        });
        if let Some(pending) = self.pendings.get_mut(id) {
            pending.detached = true;
            pending.async_form = Some(AsyncForm { prompt, ttl });
        }
    }

    /// An async question's `ttl_s` lapsed: it expires with no injected
    /// notice. An answer that claimed the watch first settles through
    /// its own path, and a question already gone is a no-op.
    async fn on_async_question_deadline(&mut self, id: &str) {
        if self.state == SessionState::Killed
            || !self.pendings.get(id).is_some_and(Pending::is_async)
            || !self.waits.claim_expiry(id)
        {
            return;
        }
        if self.expire_question(id).await.is_some() {
            self.recompute("question expired").await;
        }
    }

    /// Delivers an async question's answer as input to the asking agent:
    /// recorded as injected and handed to its running turn when that turn
    /// takes injected input, requeued with its row's seq when the turn's
    /// channel refuses it, and queued through [`Self::inject`] otherwise.
    async fn deliver_async_answer(&mut self, id: &str, message: String) {
        let ctl = self
            .agents
            .get(id)
            .filter(|a| {
                a.running.is_some()
                    && a.turn_steer
                        .is_some_and(|t| t.main == Some(SteerClass::Injected))
            })
            .and_then(|a| a.ctl.clone());
        let Some(ctl) = ctl else {
            self.inject(id, message).await;
            return;
        };
        let text = format!("{HARNESS_PREFIX}{message}");
        let Some(seq) = self.record_input(id, &text, None, true).await else {
            return;
        };
        let Some(agent) = self.agents.get(id) else {
            return;
        };
        let fitted = agent.fit(&text, Some(seq));
        let report = agent.cut_report(id, &text, Some(seq), &fitted);
        let sent = ctl.try_send(TurnCtl::Inject {
            text: fitted,
            seq,
            report,
        });
        if sent.is_ok() {
            self.note_injected(id, text, seq);
        } else if let Some(agent) = self.agents.get_mut(id) {
            // The caller pumps.
            agent.queue.push_back(QueuedInput {
                text,
                seq: Some(seq),
                ..QueuedInput::default()
            });
            self.kick.push(id.to_owned());
            self.sync_meta().await;
        }
    }

    /// Emits one output line's normalized events for a live agent,
    /// stamped with its id, feeding written paths to the lock observer.
    async fn on_turn_events(&mut self, agent: &str, events: Vec<Event>) {
        if !self.agents.get(agent).is_some_and(Agent::live) {
            return;
        }
        let deltas = self.meta.config.deltas.unwrap_or(false);
        for event in events {
            // Delta text frames are opt-in display data; without the
            // opt-in only final snapshots reach the log.
            if !deltas && matches!(&event, Event::AgentText(t) if t.r#final == Some(false)) {
                continue;
            }
            let event = attribute(event, agent);
            let written = locks::written_path(&event);
            self.emit(event).await;
            if let Some(path) = written {
                self.observe_write(agent, path).await;
            }
        }
    }

    /// Registers a turn's batch of engine-asked questions.
    async fn on_native_questions(
        &mut self,
        reporter: &str,
        turn: u32,
        questions: Vec<NativeQuestion>,
    ) {
        for question in questions {
            self.register_native_question(reporter, turn, question)
                .await;
        }
    }

    /// A native question's answer arrived on the ctx question surface:
    /// stand the waiter down and hand the answers object to the running
    /// turn's parser, which replies to the engine.
    async fn on_question_answered(&mut self, agent: &str, id: String, answers: Value) {
        if let Some(route) = self.native_questions.remove(&id) {
            route.cancel.cancel();
        }
        self.deliver_to_turn(agent, TurnCtl::AnswerQuestion { id, answers })
            .await;
    }

    /// A native question's `ttl_s` deadline passed: claim the expiry,
    /// settle the session side, and hand the declined resolution to the
    /// parser so the engine's request completes and the turn runs on.
    /// An answer that raced the deadline wins the claim, but the waiter
    /// that would carry it exited on its deadline branch, so this path
    /// reads the settled answer off the watch and delivers it itself. A
    /// deadline for a question already swept or killed is a no-op, and
    /// an async question's deadline takes its own path.
    async fn on_question_deadline(&mut self, id: &str) {
        let Some(route) = self.native_questions.remove(id) else {
            self.on_async_question_deadline(id).await;
            return;
        };
        route.cancel.cancel();
        if self.state == SessionState::Killed {
            return;
        }
        if !self.waits.claim_expiry(id) {
            self.deliver_raced_answer(&route, id).await;
            return;
        }
        if self.expire_question(id).await.is_some() {
            self.recompute("question expired").await;
        }
        if self
            .agents
            .get(&route.owner)
            .is_some_and(|a| a.turn == Some(route.turn))
        {
            self.deliver_to_turn(&route.owner, TurnCtl::ExpireQuestion { id: id.to_owned() })
                .await;
        }
    }

    /// Delivers a question's answer into the running turn after the
    /// deadline lost the expiry claim: the waiter chose its deadline
    /// branch before the answer claimed the watch, so no live path
    /// carries the answer to the parser any more. A lost claim whose
    /// watch holds no answer - an engine switch's expiry, a purged
    /// watch - settles through its own path.
    async fn deliver_raced_answer(&mut self, route: &NativeQuestionRoute, id: &str) {
        let answers =
            self.waits
                .questions()
                .get(id)
                .and_then(|question| match &*question.tx.borrow() {
                    Some(QuestionOutcome::Answer(answers)) => Some(answers.clone()),
                    _ => None,
                });
        let Some(answers) = answers else {
            return;
        };
        if self
            .agents
            .get(&route.owner)
            .is_some_and(|a| a.turn == Some(route.turn))
        {
            self.deliver_to_turn(
                &route.owner,
                TurnCtl::AnswerQuestion {
                    id: id.to_owned(),
                    answers,
                },
            )
            .await;
        }
    }

    /// Expires the agent's engine-asked questions at its turn's end: the
    /// parser dropped its records with the terminal set, so no answer
    /// can reach the engine any more and a still-open wait would park
    /// the surface forever. An answer that already claimed the watch
    /// resolves the pending through its own path.
    async fn expire_native_questions(&mut self, agent: &str) {
        let ids: Vec<String> = self
            .native_questions
            .iter()
            .filter(|(_, route)| route.owner == agent)
            .map(|(id, _)| id.clone())
            .collect();
        self.expire_routed_questions(ids).await;
    }

    /// Expires the questions the engine closed by itself. The parser has
    /// dropped its records, so nothing goes back to it. An id with no route
    /// of the agent is settled already, or was never registered.
    async fn on_questions_closed(&mut self, agent: &str, mut ids: Vec<String>) {
        ids.retain(|id| {
            self.native_questions
                .get(id)
                .is_some_and(|route| route.owner == agent)
        });
        self.expire_routed_questions(ids).await;
    }

    /// Drops the routes of engine-asked questions and expires those whose
    /// watch no answer has claimed.
    async fn expire_routed_questions(&mut self, ids: Vec<String>) {
        let mut expired = false;
        for id in ids {
            if let Some(route) = self.native_questions.remove(&id) {
                route.cancel.cancel();
            }
            if self.waits.claim_expiry(&id) && self.expire_question(&id).await.is_some() {
                expired = true;
            }
        }
        if expired {
            self.recompute("question expired").await;
        }
    }

    /// Hands a control message to the agent's running turn; without a
    /// live control channel the message drops with a trace of why.
    async fn deliver_to_turn(&mut self, agent: &str, ctl: TurnCtl) {
        let sent = self
            .agents
            .get(agent)
            .and_then(|a| a.ctl.clone())
            .is_some_and(|sender| sender.try_send(ctl).is_ok());
        if !sent {
            self.emit(Event::Log(Log {
                level: "warn".to_owned(),
                message: format!("agent {agent} has no running turn; question resolution dropped"),
            }))
            .await;
        }
    }

    /// Registers an approval's pending wait and emits `approval.requested`
    /// in one step, so the event and the wait can never diverge.
    async fn handle_request_approval(
        &mut self,
        agent: String,
        id: String,
        op: String,
        args: Value,
    ) -> Result<(), SessionError> {
        self.register_wait(&agent, PendingKind::Approval, &id)?;
        self.emit(Event::ApprovalRequested(ApprovalRequested {
            approval_id: id,
            agent_id: agent,
            op,
            args,
        }))
        .await;
        self.recompute("approval requested").await;
        Ok(())
    }

    /// Registers a `native_tool` approval's pending wait and emits
    /// `approval.requested` in one step. Only an agent that holds the ask
    /// mode and runs a turn may raise one: the engine's permission hook
    /// blocks that turn until the approval resolves. Returns the
    /// session's approval window in policy seconds.
    async fn handle_request_native_approval(
        &mut self,
        agent: String,
        id: String,
        args: Value,
    ) -> Result<u64, SessionError> {
        self.guard_killed()?;
        let Some(entry) = self.agents.get(&agent) else {
            return Err(SessionError::AgentNotFound { agent });
        };
        if !entry.live() {
            return Err(SessionError::AgentFinished { agent });
        }
        if entry.permission_hook.is_none() {
            return Err(SessionError::NotAsking { agent });
        }
        if entry.running.is_none() {
            return Err(SessionError::NoRunningTurn { agent });
        }
        self.register_wait(&agent, PendingKind::Approval, &id)?;
        if let Some(pending) = self.pendings.get_mut(&id) {
            pending.native = true;
        }
        self.emit(Event::ApprovalRequested(ApprovalRequested {
            approval_id: id,
            agent_id: agent,
            op: "native_tool".to_owned(),
            args,
        }))
        .await;
        self.recompute("approval requested").await;
        Ok(self.approval_block_s())
    }

    /// The session's approval window, in policy seconds.
    fn approval_block_s(&self) -> u64 {
        self.meta
            .config
            .policies
            .as_ref()
            .and_then(|p| p.approval.clone())
            .unwrap_or_default()
            .block_s
    }

    /// Resolves the agent's held ask mode at a settings-authoring
    /// instant: the first turn after the agent's settings were created
    /// or reset. The permission hook's timeout outlasts the approval
    /// window so the shim answers before the engine's own clock.
    fn resolve_ask_mode(&mut self, id: &str) {
        let block_s = self.approval_block_s();
        let Some(agent) = self.agents.get_mut(id) else {
            return;
        };
        if agent.ask_resolved {
            return;
        }
        agent.ask_resolved = true;
        agent.permission_hook = self
            .manager
            .ask_engines
            .contains(&agent.engine_name)
            .then(|| PermissionHook {
                timeout_s: block_s.saturating_add(PERMISSION_HOOK_MARGIN_S),
            });
    }

    /// Cancels the agent's `native_tool` approvals as its turn ends: the
    /// permission hook that raised each one belonged to that turn. Each
    /// watch is claimed first, so the waiting hook gets a deny and later
    /// answers read as stale; nothing is emitted or injected. The caller
    /// recomputes.
    fn cancel_native_waits(&mut self, id: &str) {
        let ids: Vec<String> = self
            .pendings
            .iter()
            .filter(|(_, p)| p.native && p.agent == id)
            .map(|(pid, _)| pid.clone())
            .collect();
        for pid in ids {
            let _ = self.waits.claim_timeout_deny(&pid);
            self.pendings.remove(&pid);
        }
    }

    /// Points each running turn's stall hold at whether its engine waits
    /// for an answer: the agent holds a pending `native_tool` approval, or
    /// its turn reported a question, of its own or of a native node, that
    /// is still open. A hold that drops re-arms the turn's stall timer in
    /// full.
    fn sync_stall_holds(&self) {
        for (id, agent) in &self.agents {
            let Some(sender) = &agent.stall_hold else {
                continue;
            };
            let held = self.pendings.values().any(|p| p.native && p.agent == *id)
                || self
                    .native_questions
                    .iter()
                    .any(|(qid, route)| route.owner == *id && self.pendings.contains_key(qid));
            sender.send_if_modified(|current| {
                let changed = *current != held;
                *current = held;
                changed
            });
        }
    }

    /// Emits `tool.callback`; with `register`, the pending wait is created
    /// in the same step, otherwise an existing pending call is re-announced
    /// to a new owner.
    async fn handle_tool_callback(
        &mut self,
        agent: String,
        id: String,
        tool: String,
        args: Value,
        register: bool,
    ) -> Result<(), SessionError> {
        let agent = if register {
            self.register_wait(&agent, PendingKind::Callback, &id)?;
            agent
        } else {
            self.guard_killed()?;
            let Some(pending) = self.pendings.get(&id) else {
                return Err(SessionError::PendingNotFound { id });
            };
            pending.agent.clone()
        };
        self.emit(Event::ToolCallback(ToolCallback {
            call_id: id,
            tool,
            args,
            agent_id: agent,
        }))
        .await;
        self.recompute("tool callback emitted").await;
        Ok(())
    }

    /// The session's question blocking window, in policy seconds.
    fn question_block_s(&self) -> u64 {
        self.meta
            .config
            .policies
            .as_ref()
            .and_then(|p| p.question.clone())
            .unwrap_or_default()
            .block_s
    }

    /// The session's question `ttl_s` wall-clock bound, if one is set.
    fn question_ttl_s(&self) -> Option<u64> {
        self.meta
            .config
            .policies
            .as_ref()
            .and_then(|p| p.question.as_ref())
            .and_then(|q| q.ttl_s)
    }

    async fn handle_notify(
        &mut self,
        agent: String,
        level: String,
        message: String,
        id: Option<String>,
    ) -> Result<(), SessionError> {
        self.guard_killed()?;
        let Some(entry) = self.agents.get(&agent) else {
            return Err(SessionError::AgentNotFound { agent });
        };
        if !entry.live() {
            return Err(SessionError::AgentFinished { agent });
        }
        self.emit(Event::Notify(Notify {
            agent_id: agent,
            level,
            message,
            id,
        }))
        .await;
        Ok(())
    }

    async fn handle_guard_refused(
        &mut self,
        agent: String,
        command: String,
        reason: String,
    ) -> Result<(), SessionError> {
        self.guard_killed()?;
        let Some(entry) = self.agents.get(&agent) else {
            return Err(SessionError::AgentNotFound { agent });
        };
        if !entry.live() {
            return Err(SessionError::AgentFinished { agent });
        }
        if !self.manager.guarded_engines.contains(&entry.engine_name) {
            return Err(SessionError::NotGuarded { agent });
        }
        self.emit(Event::ToolDenied(ToolDenied {
            agent_id: agent,
            call_id: None,
            tool: None,
            command: Some(command),
            reason,
            kind: DenialKind::Guard,
        }))
        .await;
        Ok(())
    }

    fn list_agents(&self) -> Vec<AgentInfo> {
        let mut agents: Vec<AgentInfo> = self
            .agents
            .iter()
            .map(|(id, a)| AgentInfo {
                id: id.clone(),
                engine: a.engine_name.clone(),
                model: a.model.clone(),
                state: match a.finished {
                    Some(AgentStatus::Completed) => "completed",
                    Some(AgentStatus::Failed) => "failed",
                    Some(AgentStatus::Killed) => "killed",
                    Some(AgentStatus::CapExceeded) => "cap-exceeded",
                    Some(AgentStatus::Orphaned) => "orphaned",
                    None if a.running.is_some() => "running",
                    None => "idle",
                }
                .to_owned(),
                parent: a.parent.clone(),
            })
            .collect();
        // Spawn order: ids are "a<n>", so numeric order is creation order.
        agents.sort_by_key(|a| agent_number(&a.id));
        agents
    }

    /// Answers a history read's scope. The prefix belongs to every
    /// agent of a fork; a log belongs to its agent and is readable by
    /// that agent and its descendants. Parent links never change after
    /// spawn, so the answer holds for the whole read.
    fn history_scope(
        &self,
        caller: &str,
        agent: Option<&str>,
        prefix: bool,
    ) -> Result<HistoryScope, SessionError> {
        if prefix {
            if self.meta.lineage.is_none() {
                return Err(SessionError::NoForkPrefix);
            }
            return Ok(HistoryScope::Prefix(
                self.manager
                    .state_dir
                    .join(SESSIONS_DIR)
                    .join(&self.sid)
                    .join(FORK_PREFIX_FILE),
            ));
        }
        let target = agent.unwrap_or(caller);
        let Some(entry) = self.agents.get(target) else {
            return Err(SessionError::UnknownAgent {
                agent: target.to_owned(),
            });
        };
        if entry.is_native() || (target != caller && !self.is_descendant(caller, target)) {
            return Err(SessionError::NotAncestor {
                agent: target.to_owned(),
            });
        }
        Ok(HistoryScope::Agent(target.to_owned()))
    }

    async fn handle_stop(&mut self, caller: &str, target: &str) -> Result<(), SessionError> {
        self.guard_killed()?;
        let Some(entry) = self.agents.get(target) else {
            return Err(SessionError::AgentNotFound {
                agent: target.to_owned(),
            });
        };
        if entry.is_native() {
            return Err(SessionError::ObserveOnly {
                agent: target.to_owned(),
            });
        }
        if !self.is_descendant(target, caller) {
            return Err(SessionError::NotDescendant {
                agent: target.to_owned(),
            });
        }
        if !self.agents.get(target).is_some_and(Agent::live) {
            return Err(SessionError::AgentFinished {
                agent: target.to_owned(),
            });
        }
        // The stop's synchronous exit is the direct parent's notification;
        // a stop by a more distant ancestor still queues the notice.
        let notify = self
            .agents
            .get(target)
            .is_some_and(|a| a.parent.as_deref() != Some(caller));
        self.finish_agent(
            target,
            AgentStatus::Killed,
            None,
            Some(format!("stopped by agent {caller}")),
            notify,
        )
        .await;
        if self.broken.is_some() && self.agents.get(target).is_some_and(Agent::live) {
            return Err(broken_error());
        }
        // The stop cancelled the target's turn out from under it, so its
        // end report never lands; the process's open native nodes close
        // here instead.
        self.orphan_native_nodes(target).await;
        self.pump().await;
        self.recompute("agent stopped").await;
        Ok(())
    }

    /// An agent-join `ctx wait`: answers a terminal target from its
    /// stored notice, or registers the caller for the target's terminal
    /// transition. A join leaves the injection queue untouched;
    /// consumption happens through
    /// [`SessionTask::handle_consume_notice`] at payload delivery.
    fn handle_join(&mut self, caller: &str, target: &str) -> Result<AgentJoin, SessionError> {
        self.guard_killed()?;
        let Some(entry) = self.agents.get(target) else {
            return Err(SessionError::AgentNotFound {
                agent: target.to_owned(),
            });
        };
        if entry.is_native() {
            return Err(SessionError::ObserveOnly {
                agent: target.to_owned(),
            });
        }
        if !self.is_descendant(target, caller) {
            return Err(SessionError::NotDescendant {
                agent: target.to_owned(),
            });
        }
        let ready = self.agents.get(target).and_then(|agent| {
            agent.finished.map(|status| {
                agent.notice.as_ref().map_or_else(
                    || terminal_notice(target, status, None),
                    |notice| notice.text().to_owned(),
                )
            })
        });
        if let Some(notice) = ready {
            return Ok(AgentJoin::Ready(notice));
        }
        let (tx, rx) = oneshot::channel();
        let joiners = self.joins.entry(target.to_owned()).or_default();
        joiners.retain(|joiner| !joiner.is_closed());
        joiners.push(tx);
        Ok(AgentJoin::Pending(rx))
    }

    /// Removes the target's queued terminal notice from the caller's
    /// injection queue, under the direct-parent rule: a wait that
    /// delivered the target's payload consumes the queued copy so the
    /// notice lands exactly once. A non-parent caller, a live target, or
    /// an already drained queue is a no-op.
    async fn handle_consume_notice(&mut self, caller: &str, target: &str) {
        let Some(agent) = self.agents.get(target) else {
            return;
        };
        if agent.parent.as_deref() != Some(caller) {
            return;
        }
        let Some(notice) = agent.notice.clone() else {
            return;
        };
        if self.consume_queued(caller, notice.text()) {
            self.sync_meta().await;
        }
    }

    /// Removes an agent's still-queued copy of a notice, so a resolved
    /// join delivers it exactly once; whether a copy was removed. The
    /// queued copy carries the harness prefix the injection added; the
    /// stored notice does not. The notice's row stays on the log, so a
    /// tombstone keeping its seq takes the entry's place, and the agent's
    /// next draining turn lists the seq without delivering any text.
    fn consume_queued(&mut self, agent: &str, notice: &str) -> bool {
        let Some(agent) = self.agents.get_mut(agent) else {
            return false;
        };
        let Some(at) = agent
            .queue
            .iter()
            .position(|queued| queued.text.strip_prefix(HARNESS_PREFIX) == Some(notice))
        else {
            return false;
        };
        if let Some(seq) = agent.queue[at].seq {
            agent.queue[at] = QueuedInput {
                seq: Some(seq),
                ..QueuedInput::default()
            };
        } else {
            agent.queue.remove(at);
            agent.undelivered -= usize::from(at < agent.undelivered);
            agent.held.len -= usize::from(at < agent.held.len);
            agent.held.left_behind -= usize::from(at < agent.held.left_behind);
        }
        true
    }

    /// Resolves every open join on a finished agent with its terminal
    /// notice; consumption of the queued notice copy is left to the
    /// delivery call.
    fn resolve_joins(&mut self, id: &str) {
        let Some(joiners) = self.joins.remove(id) else {
            return;
        };
        let Some(notice) = self.agents.get(id).and_then(|agent| agent.notice.as_ref()) else {
            return;
        };
        for joiner in joiners {
            let _ = joiner.send(notice.text().to_owned());
        }
    }

    /// Whether `target` sits strictly below `ancestor` in the agent tree.
    fn is_descendant(&self, target: &str, ancestor: &str) -> bool {
        let mut current = self.agents.get(target).and_then(|a| a.parent.as_deref());
        while let Some(parent) = current {
            if parent == ancestor {
                return true;
            }
            current = self.agents.get(parent).and_then(|a| a.parent.as_deref());
        }
        false
    }

    fn guard_killed(&self) -> Result<(), SessionError> {
        if self.state == SessionState::Killed {
            return Err(SessionError::Killed {
                sid: self.sid.clone(),
            });
        }
        Ok(())
    }

    async fn handle_turn_msg(&mut self, msg: TurnMsg) {
        // A message from any turn but the agent's current one is a
        // straggler of a turn cancelled out from under it; the agent
        // may have revived onto a new turn - or a rebound engine -
        // since, so no arm below may process it: only what the turn had
        // spent and its confirmed writes are taken from it. Dropping stragglers here is what keeps
        // resolving `engine_sessions` through the agent's current
        // `engine_name` safe: a stale engine session id can never file
        // under a rebound engine's key.
        if let Some((agent, turn)) = msg.source()
            && self.agents.get(agent).is_none_or(|a| a.turn != Some(turn))
        {
            self.settle(msg).await;
            return;
        }
        match msg {
            TurnMsg::Line { agent, events, .. } => {
                self.on_turn_events(&agent, events).await;
            }
            TurnMsg::Session { agent, session, .. } => {
                let Some(entry) = self.agents.get_mut(&agent) else {
                    return;
                };
                if let Some(held) = &mut entry.held_carry
                    && held.record.framing == Some(CarryFraming::Replay)
                {
                    held.session = Some(session);
                } else if entry.engine_sessions.get(&entry.engine_name) != Some(&session) {
                    entry
                        .engine_sessions
                        .insert(entry.engine_name.clone(), session);
                    self.sync_meta().await;
                }
            }
            TurnMsg::Occupancy {
                agent,
                tokens,
                window,
                ..
            } => {
                self.on_occupancy(&agent, tokens, window).await;
            }
            TurnMsg::Compacted {
                agent, compactions, ..
            } => {
                self.on_compacted(&agent, compactions).await;
            }
            TurnMsg::Steered { agent, step, .. } => {
                // The engine acknowledged the step mid-turn; the turn-end
                // fallback must not re-inject it.
                if let Some(ladder) = self.agents.get_mut(&agent).and_then(|a| a.ladder.as_mut())
                    && ladder
                        .pending_turn_step
                        .is_some_and(|pending| u64::try_from(pending).unwrap_or(u64::MAX) <= step)
                {
                    ladder.pending_turn_step = None;
                }
            }
            TurnMsg::CarryDelivered {
                agent, delivery, ..
            } => {
                self.on_carry_delivered(&agent, delivery).await;
            }
            TurnMsg::InjectRefused {
                agent, text, seq, ..
            } => {
                self.on_inject_refused(agent, text, seq).await;
            }
            TurnMsg::Native { agent, ops, .. } => {
                self.handle_native_ops(&agent, ops).await;
            }
            TurnMsg::Questions {
                agent,
                turn,
                questions,
            } => {
                self.on_native_questions(&agent, turn, questions).await;
            }
            TurnMsg::QuestionsClosed { agent, ids, .. } => {
                self.on_questions_closed(&agent, ids).await;
            }
            TurnMsg::QuestionAnswered {
                agent, id, answers, ..
            } => {
                self.on_question_answered(&agent, id, answers).await;
            }
            TurnMsg::QuestionDeadline { id } => {
                self.on_question_deadline(&id).await;
            }
            TurnMsg::Spent { .. } | TurnMsg::NativeSteered { .. } => self.settle(msg).await,
            TurnMsg::Ended { agent, ended, .. } => {
                self.expire_native_questions(&agent).await;
                self.on_turn_ended(&agent, ended).await;
            }
            TurnMsg::RetryDue { agent } => {
                self.on_retry_due(&agent).await;
            }
            // The run loop tries again ahead of the next message.
            TurnMsg::SwitchDue => self.switch_timer = None,
        }
    }

    /// Keeps confirmed writes and the first usage report from a cut turn.
    /// Its text and end are discarded. Root usage is safe to fork from
    /// only once the end is anchored.
    async fn settle(&mut self, msg: TurnMsg) {
        if let TurnMsg::NativeSteered { steer, .. } = msg {
            let recorded = self
                .accept_steer(&steer.target, Delivery::Injected, &steer.text)
                .await
                .map(|_| ())
                .ok_or_else(broken_error);
            let _ = steer.written.send(recorded);
            return;
        }
        let (id, turn, outcome) = match &msg {
            TurnMsg::Spent {
                agent,
                turn,
                outcome,
            } => (agent, turn, Some(outcome)),
            TurnMsg::Ended { agent, turn, ended } => (agent, turn, ended.outcome()),
            _ => return,
        };
        let engine = self.unsettled.remove(turn);
        let (Some(engine), Some(outcome)) = (engine, outcome) else {
            return;
        };
        if outcome.usage.is_none() && outcome.reported_totals.is_none() {
            return;
        }
        // A later turn that now runs on the same engine session started from
        // the same baseline, so the totals it reports cover this turn too.
        // When it is cut before it reports any, the next turn that does
        // covers both.
        if outcome.reported_totals.is_some()
            && self.agents.get(id).is_some_and(|agent| {
                agent.turn.is_some_and(|current| current != *turn)
                    && agent.engine_name == engine
                    && agent.engine_sessions.get(&engine) == outcome.engine_session.as_ref()
            })
        {
            return;
        }
        let committed = self
            .agents
            .get(id)
            .and_then(|a| a.engine_sessions.get(&engine));
        let baseline = committed
            .filter(|session| Some(*session) == outcome.engine_session.as_ref())
            .and_then(|session| usage_baseline(session, outcome));
        self.announce_unanchored(id, outcome).await;
        let usage = self.record_spent(id, &engine, outcome, baseline).await;
        self.mark_unanchored(id, usage);
        self.sync_meta().await;
    }

    /// Cancels the running turns of the agents `cut` picks, which the caller
    /// is about to end, and records what they had spent, so that it is on
    /// the log ahead of that end. Turns that were cut before and have not
    /// reported yet count too.
    ///
    /// A cancelled turn reports at once, and one whose process was already
    /// being stopped when that is done. What has not come within
    /// [`SPENT_WAIT`] is recorded behind the end. A broken session records
    /// nothing, so it does not wait. Confirmed writes are recorded.
    /// The other messages of the cut turns are
    /// dropped, and those of anything else are handled after the caller.
    async fn settle_turns(&mut self, cut: impl Fn(&str) -> bool) {
        let mut turns: HashSet<u32> = self.unsettled.keys().copied().collect();
        for (id, agent) in &self.agents {
            if cut(id) {
                if let Some(token) = &agent.running {
                    token.cancel();
                }
            } else if let Some(turn) = agent.turn {
                turns.remove(&turn);
            }
        }
        let until = Instant::now() + SPENT_WAIT;
        let mut earlier = std::mem::take(&mut self.deferred);
        while self.broken.is_none()
            && self.deferred.len() < DEFERRED_MAX
            && turns.iter().any(|turn| self.unsettled.contains_key(turn))
        {
            let msg = match earlier.pop_front() {
                Some(msg) => msg,
                None => match timeout_at(until, self.turn_rx.recv()).await {
                    Ok(Some(msg)) => msg,
                    _ => break,
                },
            };
            match msg.source() {
                Some((_, turn)) if turns.contains(&turn) => self.settle(msg).await,
                _ => self.deferred.push_back(msg),
            }
        }
        self.deferred.append(&mut earlier);
    }

    /// Requeues a steer the running turn refused after it was answered
    /// injected. Its `agent.input` was recorded at accept, so the text
    /// queues in accept order carrying that row's seq - the turn that
    /// delivers it lists it - and the drain records no second input. The
    /// queue gets the text as it was recorded; the turn may have been
    /// handed a cut one.
    async fn on_inject_refused(&mut self, agent: String, text: String, seq: u64) {
        if let Some(entry) = self.agents.get_mut(&agent) {
            let sent = entry.injected.iter().position(|q| q.seq == Some(seq));
            let whole = sent.map(|at| entry.injected.remove(at));
            entry.requeue(whole.unwrap_or(QueuedInput {
                text,
                seq: Some(seq),
                ..QueuedInput::default()
            }));
            self.kick.push(agent);
        }
        self.sync_meta().await;
        self.pump().await;
    }

    /// A scheduled retry came due: resume the engine session with its
    /// kind's nudge, or send again what never reached the engine, unless
    /// the agent is gone or busy. One with a spent cap finishes instead. A
    /// due message with no pending retry lost the race against a cancel
    /// that landed after its timer fired; the stop order stands. The taken
    /// record leaves the meta either way.
    async fn on_retry_due(&mut self, id: &str) {
        let Some(agent) = self.agents.get_mut(id) else {
            return;
        };
        // A due message of an earlier wait does not end a wait for a switch.
        let waits = |retry: &mut PendingRetry| retry.kind != RetryKind::Failover;
        let Some(retry) = agent.retry.take_if(waits) else {
            return;
        };
        if agent.live() && agent.running.is_none() && self.state != SessionState::Killed {
            if let Some(what) = self.exhausted_cap(id) {
                self.finish_cap(id, what).await;
                self.pump().await;
                self.recompute("retry due").await;
            } else {
                let input = self.retry_input(id, retry.kind.nudge());
                self.start_turn(id, input).await;
            }
        }
        self.sync_meta().await;
    }

    /// Rescales the ladder to the agent's current model once a binding
    /// applies. Carries the conversation's current occupancy across the
    /// resize so context tracking continues, while re-arming the steps
    /// and backstop against the new window.
    fn rescale_ladder(&mut self, id: &str) {
        let Some(agent) = self.agents.get(id) else {
            return;
        };
        let engine = Arc::clone(&agent.engine);
        let model = agent.model.clone();
        let occupancy = agent.ladder.as_ref().and_then(|l| l.occupancy);
        let mut rebuilt = self.build_ladder(engine.as_ref(), &model);
        if let Some(ladder) = rebuilt.as_mut() {
            ladder.occupancy = occupancy;
        }
        if let Some(agent) = self.agents.get_mut(id) {
            agent.ladder = rebuilt;
        }
    }

    /// Scales an explicit budget to the model window. A runtime-only
    /// window leaves the thresholds unscaled until the first report.
    fn build_ladder(&self, engine: &dyn Engine, model: &str) -> Option<Ladder> {
        let ContextBudgetPolicy::On(budget) =
            self.meta.config.policies.as_ref()?.context_budget.clone()?
        else {
            return None;
        };
        let window = engine.context_window(model);
        if window.is_none() && !engine.runtime_window() {
            return None;
        }
        let ceiling = window.map_or(0, |w| scale(w, budget.ceiling));
        Some(Ladder {
            ceiling_frac: budget.ceiling,
            kill_frac: budget.kill_at,
            window,
            ceiling,
            kill: scale(ceiling, budget.kill_at),
            steps: budget.steps,
            armed: 0,
            pending_turn_step: None,
            occupancy: None,
            reported: false,
            emitted: None,
            steer_ready: false,
            steer: None,
            backstop: Backstop::Armed,
        })
    }

    /// A new occupancy snapshot for an agent: scales a ladder waiting on
    /// its runtime-reported window, arms crossed steps in order
    /// (state-file write for hook delivery, the turn control channel
    /// otherwise), fires the kill backstop, and emits `context.usage`
    /// per the throttle (threshold crossings, or a move of at least 5%
    /// of C).
    async fn on_occupancy(&mut self, id: &str, tokens: u64, window: Option<u64>) {
        let mut deliveries = Vec::new();
        let mut kill = None;
        let mut emit = None;
        let handoff;
        {
            let Some(agent) = self.agents.get_mut(id).filter(|a| a.live()) else {
                return;
            };
            let Some(ladder) = agent.ladder.as_mut() else {
                return;
            };
            ladder.occupancy = Some(tokens);
            ladder.reported = true;
            if let Some(window) = window
                && ladder.window != Some(window)
            {
                // The engine reported the window at runtime; the ladder's
                // token thresholds (re)scale to it, armed steps staying
                // armed.
                ladder.window = Some(window);
                ladder.ceiling = scale(window, ladder.ceiling_frac);
                ladder.kill = scale(ladder.ceiling, ladder.kill_frac);
            }
            // Without a window there is no ceiling to measure against;
            // the snapshot is kept and the ladder waits for the report.
            let Some(win) = ladder.window else {
                return;
            };
            let mut crossed = false;
            if ladder.backstop == Backstop::Armed {
                while ladder.armed < ladder.steps.len()
                    && tokens >= scale(ladder.ceiling, ladder.steps[ladder.armed].at)
                {
                    let message = ladder.steps[ladder.armed].message.clone();
                    ladder.armed += 1;
                    crossed = true;
                    deliveries.push(match &ladder.steer {
                        Some(paths) => StepDelivery::State {
                            path: paths.state.clone(),
                            step: ladder.armed,
                            message,
                        },
                        None => StepDelivery::Turn {
                            step: ladder.armed,
                            message,
                        },
                    });
                }
                if tokens >= ladder.kill {
                    // The backstop fires once: the whole policy disarms
                    // for this agent, so later turns cannot re-kill.
                    crossed = true;
                    ladder.backstop = match &agent.running {
                        Some(token) => {
                            kill = Some((agent.ctl.clone(), token.clone(), ladder.kill));
                            Backstop::KillPending
                        }
                        None => Backstop::Disarmed,
                    };
                }
            }
            handoff = !deliveries.is_empty() && ladder.armed == ladder.steps.len();
            agent.handoff_triggered |= handoff;
            let moved = tokens.abs_diff(ladder.emitted.unwrap_or(0));
            if crossed || moved.saturating_mul(20) >= ladder.ceiling {
                ladder.emitted = Some(tokens);
                emit = Some((win, ladder.ceiling));
            }
        }
        if handoff {
            self.sync_meta().await;
        }
        for delivery in deliveries {
            match delivery {
                StepDelivery::State {
                    path,
                    step,
                    message,
                } => self.write_steer_state(id, path, step, &message).await,
                StepDelivery::Turn { step, message } => self.deliver_turn_step(id, step, message),
            }
        }
        if let Some((window, ceiling)) = emit {
            self.emit(Event::ContextUsage(ContextUsage {
                agent_id: id.to_owned(),
                tokens,
                window,
                ceiling,
            }))
            .await;
        }
        if let Some((ctl, token, kill_tokens)) = kill {
            self.emit(Event::Log(Log {
                level: "warn".to_owned(),
                message: format!(
                    "agent {id}: occupancy {tokens} crossed the context-budget backstop \
                     at {kill_tokens} tokens; interrupting the turn"
                ),
            }))
            .await;
            self.route_backstop_kill(ctl, token);
        }
        self.pump().await;
    }

    /// Emits `agent.compacted` for each engine-native compaction the
    /// stream reported, stamped with the agent's current window figure:
    /// the ladder's when one is armed, the engine's name-derived window
    /// otherwise. The elision rides empty - the engine compacted
    /// opaquely, so the cuts are unitemized and the token delta is the
    /// measure.
    async fn on_compacted(&mut self, id: &str, compactions: Vec<Compaction>) {
        let window = {
            let Some(agent) = self.agents.get(id) else {
                return;
            };
            if !agent.live() {
                return;
            }
            agent
                .ladder
                .as_ref()
                .and_then(|l| l.window)
                .or_else(|| agent.engine.context_window(&agent.model))
                .unwrap_or(0)
        };
        for compaction in compactions {
            self.emit(Event::AgentCompacted(AgentCompacted {
                agent_id: id.to_owned(),
                tokens_before: compaction.tokens_before,
                tokens_after: compaction.tokens_after,
                window,
                elision: CarryElision::default(),
                trigger: compaction.trigger,
            }))
            .await;
        }
    }

    /// Routes the fired backstop's kill: an engine with a driven turn
    /// takes the interrupt on its control surface, anything else has
    /// its process terminated outright. Both land on the backstop's
    /// engine-death classification. The engine-level interrupt is
    /// cooperative, so the cancel token backstops it after a grace: an
    /// interrupt the engine refuses or never answers cannot leave the
    /// turn burning at [`Backstop::KillPending`]. Cancelling an
    /// already-ended turn's token is a no-op.
    fn route_backstop_kill(
        &mut self,
        ctl: Option<mpsc::Sender<TurnCtl>>,
        token: CancellationToken,
    ) {
        let sent = ctl.is_some_and(|ctl| ctl.try_send(TurnCtl::Interrupt).is_ok());
        if sent {
            let grace = self.manager.interrupt_grace;
            self.turns.spawn(async move {
                tokio::select! {
                    () = token.cancelled() => {}
                    () = tokio::time::sleep(grace) => token.cancel(),
                }
            });
        } else {
            token.cancel();
        }
    }

    /// Hands a newly armed step to the running turn's control channel
    /// and remembers it as the latest unacknowledged step, whether or
    /// not the send lands: a refused send (the turn ending concurrently,
    /// a full queue) just means no mid-turn delivery, and
    /// [`Self::flush_undelivered_step`] injects the latest pending step
    /// at the turn boundary. Per-turn messages are FIFO - the snapshot
    /// that armed the step precedes the turn's end report - so the flush
    /// always runs after this, and a multi-step jump delivers only the
    /// latest message however the sends fare.
    fn deliver_turn_step(&mut self, id: &str, step: usize, message: String) {
        // A step has no log row while its turn runs, so one that needs a cut
        // waits for the turn's end, which injects it with a row to point at.
        let fits = |a: &&Agent| a.input_limit().is_none_or(|limit| limit.holds(&message));
        let ctl = self.agents.get(id).filter(fits).and_then(|a| a.ctl.clone());
        if let Some(ctl) = ctl {
            let _ = ctl.try_send(TurnCtl::Steer {
                step: u64::try_from(step).unwrap_or(u64::MAX),
                message,
            });
        }
        if let Some(ladder) = self.agents.get_mut(id).and_then(|a| a.ladder.as_mut()) {
            ladder.pending_turn_step = Some(step);
        }
    }

    /// Authors an agent's steer files in the session run dir ahead of its
    /// first turn, when the engine has a mid-turn delivery channel. A
    /// failure falls back to turn-boundary injection for that agent.
    async fn ensure_steer(&mut self, id: &str) {
        let files = {
            let Some(agent) = self.agents.get_mut(id) else {
                return;
            };
            let Some(ladder) = agent.ladder.as_mut() else {
                return;
            };
            if ladder.steer_ready || ladder.backstop != Backstop::Armed {
                return;
            }
            ladder.steer_ready = true;
            agent.engine.steer_files(id, agent.permission_hook)
        };
        let Some(files) = files else { return };
        let store = Arc::clone(&self.store);
        let sid = self.sid.clone();
        let settings = files.settings;
        let state_name = files.state_name;
        let ack_name = files.ack_name;
        let settings_name = files.settings_name;
        let authored = tokio::task::spawn_blocking(move || {
            // The run dir is sandbox-writable; land each file via the
            // guarded replace.
            let write = |path: &std::path::Path, content: &str, mode: u32| {
                hostwrite::write_replacing(path, content.as_bytes(), Some(mode))
            };
            let run = store.run_dir(&sid).map_err(|e| e.to_string())?;
            let state = run.join(&state_name);
            write(&run.join(&settings_name), &settings, 0o644)
                .and_then(|()| write(&state, r#"{"step":0,"message":""}"#, 0o644))
                // Sandbox-writable: the hook records delivered steps here.
                .and_then(|()| write(&run.join(&ack_name), r#"{"step":0}"#, 0o666))
                .map_err(|e| e.to_string())?;
            Ok::<_, String>((state, (run, ack_name)))
        })
        .await;
        match authored {
            Ok(Ok((state, ack))) => {
                if let Some(agent) = self.agents.get_mut(id)
                    && let Some(ladder) = agent.ladder.as_mut()
                {
                    ladder.steer = Some(SteerPaths {
                        state,
                        ack,
                        settings: files.settings_container,
                    });
                }
            }
            Ok(Err(detail)) => {
                self.emit(Event::Log(Log {
                    level: "warn".to_owned(),
                    message: format!(
                        "agent {id}: steer files not authored ({detail}); context-budget \
                         escalations fall back to turn-boundary injection and the engine \
                         settings surface rides the standalone settings file"
                    ),
                }))
                .await;
            }
            Err(_) => {
                self.emit(Event::Log(Log {
                    level: "warn".to_owned(),
                    message: format!("agent {id}: steer authoring task failed"),
                }))
                .await;
            }
        }
    }

    /// Authors an agent's engine-settings file in the session run dir
    /// ahead of an exec with no landed steer settings file; a landed
    /// steer file carries the engine's settings surface itself, so
    /// nothing is authored here. Runs after [`Self::ensure_steer`], so
    /// `ladder.steer` is populated iff the merged file actually landed:
    /// a steer-less engine and a failed steer authoring both fall
    /// through to the standalone file. One attempt per agent per
    /// process: fresh agents re-author from the live config after a
    /// daemon restart, adoption, or revival recreates the run dir. A
    /// failure leaves the exec without a settings flag, never naming a
    /// path that does not exist.
    async fn ensure_settings(&mut self, id: &str) {
        let file = {
            let Some(agent) = self.agents.get_mut(id) else {
                return;
            };
            let steered = agent
                .ladder
                .as_ref()
                .is_some_and(|ladder| ladder.steer.is_some());
            if steered || agent.settings_ready {
                return;
            }
            agent.settings_ready = true;
            agent
                .engine
                .settings_file(id, agent.permission_hook, agent.ladder.is_some())
        };
        let Some(file) = file else { return };
        let store = Arc::clone(&self.store);
        let sid = self.sid.clone();
        let name = file.name;
        let content = file.content;
        let authored = tokio::task::spawn_blocking(move || {
            let run = store.run_dir(&sid).map_err(|e| e.to_string())?;
            hostwrite::write_replacing(&run.join(&name), content.as_bytes(), Some(0o644))
                .map_err(|e| e.to_string())
        })
        .await;
        let detail = match authored {
            Ok(Ok(())) => {
                if let Some(agent) = self.agents.get_mut(id) {
                    agent.settings = Some(file.container);
                }
                return;
            }
            Ok(Err(detail)) => detail,
            Err(_) => "authoring task failed".to_owned(),
        };
        self.emit(Event::Log(Log {
            level: "warn".to_owned(),
            message: format!(
                "agent {id}: engine settings file not authored ({detail}); execs run \
                 without the engine settings surface"
            ),
        }))
        .await;
    }

    /// Rewrites an agent's steer state file with the newly armed step. A
    /// write failure demotes the agent to injection delivery so the step
    /// still arrives at the next turn boundary.
    async fn write_steer_state(&mut self, id: &str, path: PathBuf, step: usize, message: &str) {
        let content = serde_json::json!({"step": step, "message": message}).to_string();
        let written = tokio::task::spawn_blocking(move || {
            hostwrite::write_replacing(&path, content.as_bytes(), Some(0o644))
        })
        .await;
        if matches!(written, Ok(Ok(()))) {
            return;
        }
        if let Some(agent) = self.agents.get_mut(id)
            && let Some(ladder) = agent.ladder.as_mut()
        {
            ladder.steer = None;
        }
        self.emit(Event::Log(Log {
            level: "warn".to_owned(),
            message: format!(
                "agent {id}: steer state write failed; context-budget escalations fall \
                 back to turn-boundary injection"
            ),
        }))
        .await;
        self.inject(id, message.to_owned()).await;
    }

    /// The turn-end fallback: a step still undelivered when the agent's
    /// turn ends is queued as a normal turn-boundary injection - the
    /// hook route bumps the ack past it, the turn-channel route drops
    /// the unacknowledged pending - so mid-turn delivery and queue
    /// delivery of one step never both happen.
    async fn flush_undelivered_step(&mut self, id: &str) {
        enum Flush {
            /// The hook route: read the ack file, inject when it lags.
            Hook(SteerPaths, usize, String),
            /// The turn-channel route: the engine never acked the step.
            Channel(String),
        }
        let flush = {
            let Some(agent) = self.agents.get_mut(id) else {
                return;
            };
            let Some(ladder) = agent.ladder.as_mut() else {
                return;
            };
            if ladder.backstop != Backstop::Armed || ladder.armed == 0 {
                ladder.pending_turn_step = None;
                return;
            }
            if let Some(paths) = &ladder.steer {
                Flush::Hook(
                    paths.clone(),
                    ladder.armed,
                    ladder.steps[ladder.armed - 1].message.clone(),
                )
            } else {
                let Some(step) = ladder.pending_turn_step.take() else {
                    return;
                };
                Flush::Channel(ladder.steps[step - 1].message.clone())
            }
        };
        match flush {
            Flush::Channel(message) => self.inject(id, message).await,
            Flush::Hook(paths, armed, message) => {
                self.flush_hook_step(id, paths, armed, &message).await;
            }
        }
    }

    /// The hook route's turn-end fallback: an ack file lagging the armed
    /// step means the hook never delivered it, so the step injects and
    /// the ack is bumped past it.
    async fn flush_hook_step(&mut self, id: &str, paths: SteerPaths, armed: usize, message: &str) {
        let armed_step = u64::try_from(armed).unwrap_or(u64::MAX);
        let (run, name) = paths.ack.clone();
        // The ack is untrusted sandbox input: a link, a fifo or anything
        // but a file is not opened, the read is capped (legit content is a
        // few bytes, and the file is sandbox-writable), and unreadable,
        // malformed, or oversized content reads as undelivered -
        // re-injection is harmless.
        let acked = tokio::task::spawn_blocking(move || {
            use std::io::Read as _;

            let mut data = Vec::new();
            open_beneath(&run, Path::new(&name))
                .ok()?
                .take(ACK_READ_CAP)
                .read_to_end(&mut data)
                .ok()?;
            serde_json::from_slice::<Value>(&data)
                .ok()?
                .get("step")?
                .as_u64()
        })
        .await
        .ok()
        .flatten()
        .unwrap_or(0);
        if acked >= armed_step {
            return;
        }
        let content = serde_json::json!({"step": armed_step}).to_string();
        let (run, name) = paths.ack;
        let ack_path = run.join(name);
        let _ = tokio::task::spawn_blocking(move || {
            hostwrite::write_replacing(&ack_path, content.as_bytes(), Some(0o666))
        })
        .await;
        self.inject(id, message.to_owned()).await;
    }

    /// Emits the turn-end `context.usage` snapshot for an agent whose
    /// ladder has seen occupancy.
    async fn emit_turn_end_usage(&mut self, id: &str) {
        let Some(agent) = self.agents.get_mut(id) else {
            return;
        };
        let Some(ladder) = agent.ladder.as_mut() else {
            return;
        };
        // A turn whose stream reported no occupancy has nothing fresh to
        // emit; re-reporting the previous turn's snapshot would present
        // stale data as current.
        if !ladder.reported {
            return;
        }
        ladder.reported = false;
        let Some(tokens) = ladder.occupancy else {
            return;
        };
        // A ladder still waiting on its runtime window has no ceiling to
        // report against.
        let Some(window) = ladder.window else {
            return;
        };
        ladder.emitted = Some(tokens);
        let ceiling = ladder.ceiling;
        self.emit(Event::ContextUsage(ContextUsage {
            agent_id: id.to_owned(),
            tokens,
            window,
            ceiling,
        }))
        .await;
    }

    /// Settles a pending backstop kill when its agent's turn ends: true
    /// when this end is the backstop's interrupt, which surfaces as an
    /// ordinary engine death. Whatever way the turn ended, the pending
    /// kill settles to disarmed (a non-cancel end means the turn beat
    /// the terminate).
    fn settle_backstop(&mut self, id: &str) -> bool {
        self.agents
            .get_mut(id)
            .and_then(|a| a.ladder.as_mut())
            .is_some_and(|ladder| match ladder.backstop {
                Backstop::KillPending => {
                    ladder.backstop = Backstop::Disarmed;
                    true
                }
                Backstop::Armed | Backstop::Disarmed => false,
            })
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one match dispatches every turn-end cause; splitting it scatters the classification"
    )]
    async fn on_turn_ended(&mut self, id: &str, mut ended: TurnEnded) {
        if self.broken.is_some() {
            return;
        }
        let kind = match &ended {
            TurnEnded::Finished { .. } => "finished",
            TurnEnded::Stalled { .. } => "stalled",
            TurnEnded::Overran { .. } => "overran",
            TurnEnded::LineTooLong { .. } => "line-too-long",
            TurnEnded::ParserClock { .. } => "parser-clock",
            TurnEnded::RawLog { .. } => "raw-log",
            TurnEnded::Cancelled { .. } => "cancelled",
            TurnEnded::NotRun { .. } => "not-run",
        };
        tracing::debug!(sid = %self.sid, agent = id, kind, "engine turn ended");
        let (interrupt_requested, was_resume, nudge) = {
            let Some(agent) = self.agents.get_mut(id) else {
                return;
            };
            // Whether this turn's cancel was requested, read before the
            // handle is discarded: an interrupt can lose the race against
            // the engine's own end report and still must classify the turn.
            let requested = agent
                .running
                .as_ref()
                .is_some_and(CancellationToken::is_cancelled);
            agent.running = None;
            agent.ctl = None;
            agent.stall_hold = None;
            agent.turn_steer = None;
            // The harvest below records what the turn spent.
            if let Some(turn) = agent.turn {
                self.unsettled.remove(&turn);
            }
            let before = &agent.before_turn;
            (requested, before.session.is_some(), before.nudge)
        };
        let backstop = self.settle_backstop(id);
        // A submitted result can be the entire answer. Classify it before
        // deciding whether the input needs to go back on the queue.
        if id == ROOT_AGENT
            && self.armed.is_some()
            && (!interrupt_requested || backstop)
            && let TurnEnded::Finished {
                exit_ok: true,
                outcome,
                ..
            } = &mut ended
            && outcome.stop_cause == Some(StopCause::EmptyReply)
            && outcome.rate_limit.is_none()
            && outcome.overload.is_none()
        {
            outcome.end = Some(TurnEnd::Completed);
            outcome.stop_cause = Some(StopCause::Completed);
        }
        // A lost-session signal counts only on a resume: the engine says
        // the resumed conversation is gone, so the prompt reached none. A
        // turn cut by its raw log is an ordinary death whatever the parser
        // had reported until then.
        let outcome = ended
            .outcome()
            .filter(|_| !ended.completed() && !matches!(ended, TurnEnded::RawLog { .. }));
        let lost = was_resume && outcome.is_some_and(|o| o.lost_session);
        // A fresh turn that died before its engine session was known left no
        // conversation to continue: the retry opens another one, where a
        // nudge would be all there is.
        let unknown = !was_resume && outcome.is_some_and(|o| o.engine_session.is_none());
        let undelivered = match &ended {
            TurnEnded::NotRun { .. } => true,
            _ => lost || unknown || outcome.is_some_and(|o| o.input_undelivered),
        };
        self.cancel_native_waits(id);
        // The turn's streamed events all preceded this end report, so the
        // log seq here marks where the turn's engine last ran for the
        // agent; a later switch-back bridge starts past it, and the
        // cleared dirty bit records that nothing renderable sits beyond
        // it. The engine fields never mutate while a turn runs, so this
        // is the engine that ran the turn even with a binding queued. A
        // turn whose prompt never reached the engine, or that owed a carry
        // it never delivered, handed the engine nothing it can be credited
        // with and stamps no mark - a retry re-renders from the same lower
        // bound - so it dirties the bit instead: the inputs its start
        // consumed stay bridgeable.
        if let Some(agent) = self.agents.get_mut(id) {
            if undelivered || agent.held_carry.is_some() {
                agent.carry_dirty = true;
            } else {
                let engine = agent.engine_name.clone();
                agent.engine_marks.insert(engine, self.last_seq);
                agent.carry_dirty = false;
            }
        }
        self.emit_turn_end_usage(id).await;
        if self.broken.is_some() {
            return;
        }
        self.flush_undelivered_step(id).await;
        if self.broken.is_some() {
            return;
        }
        // Native nodes never outlive the process whose stream reported
        // them: whatever this turn left open closes orphaned before the
        // end is classified, so completion and quietness never see a
        // live node.
        self.orphan_native_nodes(id).await;
        if self.broken.is_some() {
            return;
        }
        // Harvest before the anchor stamp: the turn's usage event and
        // engine-session id must be on the log and the agent row when
        // the boundary is anchored over them.
        let usage = match ended.outcome() {
            Some(outcome) => {
                if undelivered {
                    self.announce_unanchored(id, outcome).await;
                }
                self.harvest(id, outcome, !undelivered && !lost).await
            }
            None => None,
        };
        if self.broken.is_some() {
            return;
        }
        // The end of an answered turn whose process is being terminated is
        // not settled yet, so an interrupt still wins over it.
        let interrupted_in_time = interrupt_requested
            && !backstop
            && matches!(
                ended,
                TurnEnded::Finished {
                    terminated: true,
                    ..
                }
            );
        if ended.completed()
            && !interrupted_in_time
            && let Some(stopped) = ended.outcome().and_then(|o| o.stopped_commands)
        {
            self.emit(Event::Log(Log {
                level: "info".to_owned(),
                message: format!(
                    "agent {id}: the turn ended with its answer; commands stopped with it: \
                     {stopped}"
                ),
            }))
            .await;
            if self.broken.is_some() {
                return;
            }
        }
        // A replay the turn never delivered leaves the conversation the
        // turn opened without the agent's history; dropping it makes the
        // next turn start fresh and replay again.
        if let Some(session) = self
            .agents
            .get_mut(id)
            .and_then(Agent::drop_undelivered_replay)
        {
            self.log_unprimed_session(id, &session).await;
            if self.broken.is_some() {
                return;
            }
        }
        if undelivered {
            self.mark_unanchored(id, usage);
            let gone = self.agents.get_mut(id).and_then(|agent| {
                agent.forget_turn();
                let stored = lost.then(|| agent.engine_sessions.remove(&agent.engine_name));
                stored.flatten()
            });
            if id == ROOT_AGENT && self.nudged && (lost || nudge == Some(Nudge::Result)) {
                self.nudged = false;
                self.lost_nudges += u32::from(lost);
            }
            // Once its process started, an interrupted turn's input stays
            // consumed, whether it arrived or not. A nudge is not repeated.
            let unstarted = matches!(ended, TurnEnded::NotRun { .. });
            let interrupted = interrupt_requested && !backstop;
            let runs_on = self.agents.get(id).is_some_and(|agent| agent.held.runs_on);
            let hold = interrupted && unstarted && !runs_on;
            if !interrupted || (unstarted && nudge.is_none()) {
                self.return_undelivered(id, nudge, lost, hold).await;
                if self.broken.is_some() {
                    return;
                }
            } else if hold && let Some(agent) = self.agents.get_mut(id) {
                agent.hold_batch();
                self.sync_meta().await;
            }
            if let Some(session) = gone {
                self.log_lost_session(id, &session).await;
            }
        } else {
            self.stamp_fork_anchor(id, &ended).await;
        }
        if let Some(agent) = self.agents.get_mut(id) {
            agent.injected.clear();
            agent.held.left_behind = 0;
            agent.held.runs_on = false;
        }
        if self.broken.is_some() {
            return;
        }
        let terminal = match &ended {
            TurnEnded::Cancelled { terminal } => *terminal,
            TurnEnded::Stalled { outcome } | TurnEnded::Overran { outcome } => {
                terminal_failure(outcome)
            }
            TurnEnded::Finished {
                outcome,
                terminated,
                ..
            } if !ended.completed() || *terminated => terminal_failure(outcome),
            _ => None,
        };
        match ended {
            _ if (!interrupt_requested || backstop)
                && let Some((cause, detail)) = terminal =>
            {
                self.fail_agent(id, detail, detail.to_owned(), Some(cause))
                    .await;
                self.recompute("turn failed").await;
            }
            TurnEnded::Cancelled { .. } => {
                if backstop {
                    self.on_turn_death(
                        id,
                        "context-budget backstop interrupted the turn".to_owned(),
                        None,
                        None,
                        true,
                        false,
                    )
                    .await;
                } else {
                    // The only cancel that neither finishes the agent nor
                    // arms the backstop is an operator interrupt.
                    self.on_operator_interrupt(id, None).await;
                }
            }
            TurnEnded::NotRun { detail } => {
                self.on_turn_death(
                    id,
                    detail,
                    None,
                    None,
                    false,
                    interrupt_requested && !backstop,
                )
                .await;
            }
            TurnEnded::Stalled { outcome } => {
                let detail = format!(
                    "no output for {}s",
                    self.manager.stall_timeout.as_secs_f64()
                );
                self.on_turn_death(
                    id,
                    detail,
                    outcome.rate_limit,
                    outcome.overload,
                    false,
                    interrupt_requested && !backstop,
                )
                .await;
            }
            TurnEnded::ParserClock { outcome, detail } | TurnEnded::RawLog { outcome, detail } => {
                self.on_turn_death(
                    id,
                    detail.to_owned(),
                    outcome.rate_limit,
                    outcome.overload,
                    false,
                    interrupt_requested && !backstop,
                )
                .await;
            }
            TurnEnded::LineTooLong { outcome, detail } => {
                self.on_turn_death(
                    id,
                    detail,
                    outcome.rate_limit,
                    outcome.overload,
                    false,
                    interrupt_requested && !backstop,
                )
                .await;
            }
            TurnEnded::Overran { outcome } => {
                let detail = format!("turn ran past {}s", self.turn_max_s());
                self.on_turn_death(
                    id,
                    detail,
                    outcome.rate_limit,
                    outcome.overload,
                    false,
                    interrupt_requested && !backstop,
                )
                .await;
            }
            TurnEnded::Finished {
                outcome, exit_ok, ..
            } => {
                let rate = outcome.rate_limit;
                let overload = outcome.overload;
                let completed = exit_ok && outcome.end == Some(TurnEnd::Completed);
                let interrupted =
                    interrupted_in_time || (!completed && interrupt_requested && !backstop);
                match (exit_ok, outcome.end) {
                    _ if interrupted => {
                        self.on_operator_interrupt(id, None).await;
                    }
                    (false, _) | (true, None | Some(TurnEnd::Failed)) => {
                        let detail = if !exit_ok {
                            "engine process exited with failure"
                        } else if outcome.end.is_none() {
                            "engine stream ended mid-turn"
                        } else {
                            "engine reported a failed turn"
                        };
                        self.on_turn_death(id, detail.to_owned(), rate, overload, false, false)
                            .await;
                    }
                    (true, Some(TurnEnd::Interrupted)) => {
                        if backstop {
                            self.on_turn_death(
                                id,
                                "context-budget backstop interrupted the turn".to_owned(),
                                rate,
                                overload,
                                true,
                                false,
                            )
                            .await;
                        } else if !undelivered
                            && self.agents.get(id).is_some_and(Agent::queued_work)
                        {
                            self.kick.push(id.to_owned());
                            self.pump().await;
                            self.recompute("turn interrupted").await;
                        } else if !undelivered
                            && self
                                .pendings
                                .values()
                                .any(|p| p.agent == id && !p.is_async())
                        {
                            // The pending answer will inject and drive
                            // the resume; the agent rests on it.
                            self.recompute("turn interrupted").await;
                        } else {
                            let detail = if undelivered {
                                "engine reported an interrupted turn"
                            } else {
                                "engine reported an interrupted turn with nothing queued"
                            };
                            self.on_turn_death(id, detail.to_owned(), rate, overload, false, false)
                                .await;
                        }
                    }
                    (true, Some(TurnEnd::Completed)) => {
                        if let Some(agent) = self.agents.get_mut(id) {
                            if let Some(turn) = &mut agent.input_turn {
                                turn.meta.completed = true;
                            }
                            agent.deaths = 0;
                            agent.rate_waited_s = 0;
                            agent.rate_backoff = 0;
                            agent.overload_waited_s = 0;
                            agent.overload_backoff = 0;
                        }
                        self.on_turn_completed(id).await;
                    }
                }
            }
        }
        if self.broken.is_some() {
            return;
        }
        // An idle live agent drains its queue at the turn end even with
        // no queued work, so a binding entry queued during the turn
        // applies now; a pending retry holds it in `try_start`.
        if self
            .agents
            .get(id)
            .is_some_and(|a| a.live() && a.running.is_none() && !a.queue.is_empty())
        {
            self.kick.push(id.to_owned());
        }
        self.pump().await;
        if self.broken.is_none() {
            self.sync_meta().await;
        }
    }

    /// Settles what the agent's next turn sends after one that never
    /// reached the engine, and persists it, so a daemon that dies before
    /// the retry still delivers it.
    ///
    /// The input the turn drained goes back to the head of the queue. For
    /// a `nudge` turn that is what the last turn that carried input
    /// drained, unless a turn has completed since: the conversation then
    /// holds that input, and the retry repeats the nudge, as it does with
    /// no input to send. A `lost` conversation holds nothing, so the input
    /// goes back in any case. What was sent into the turn meanwhile goes
    /// back in accept order. With `hold`, for a turn that was interrupted,
    /// the input starts no turn of its own, and neither does the rest of its
    /// split batch.
    async fn return_undelivered(&mut self, id: &str, nudge: Option<Nudge>, lost: bool, hold: bool) {
        let Some(agent) = self.agents.get(id) else {
            return;
        };
        let completed = agent.input_turn.as_ref().is_some_and(|t| t.meta.completed);
        let entries = if nudge.is_none() || lost || !completed {
            self.last_input(id).await
        } else {
            Vec::new()
        };
        let Some(agent) = self.agents.get_mut(id) else {
            return;
        };
        for sent in std::mem::take(&mut agent.injected) {
            agent.requeue(sent);
        }
        agent.undelivered = entries.len();
        agent.repeat = nudge.filter(|_| entries.is_empty());
        for entry in entries.into_iter().rev() {
            agent.queue.push_front(entry);
        }
        if hold {
            agent.hold_batch();
        }
        self.sync_meta().await;
    }

    /// Takes the entries drained by the agent's last turn that carried
    /// input, from the log when a restart lost them. The queue holds them
    /// from here on, so the turn is forgotten: a notice that a join takes
    /// out of the queue meanwhile is not found again. A log that cannot be
    /// read gives none, and the turn is kept for a later attempt.
    async fn last_input(&mut self, id: &str) -> Vec<QueuedInput> {
        let Some(turn) = self
            .agents
            .get_mut(id)
            .and_then(|agent| agent.input_turn.take())
        else {
            return Vec::new();
        };
        if !turn.entries.is_empty() {
            return turn.entries;
        }
        let store = Arc::clone(&self.store);
        let sid = self.sid.clone();
        let meta = turn.meta.clone();
        let read = move || read_input_turn(store.as_ref(), &sid, &meta);
        let error = match tokio::task::spawn_blocking(read).await {
            Ok(Ok(entries)) => return entries,
            Ok(Err(e)) => e.to_string(),
            Err(e) => e.to_string(),
        };
        tracing::warn!(sid = %self.sid, agent = id, error, "last input unreadable");
        if let Some(agent) = self.agents.get_mut(id) {
            agent.input_turn = Some(turn);
        }
        Vec::new()
    }

    /// What an agent's retry sends: the entries that went back to the head of
    /// its queue, as many as fit, else the nudge that never arrived, else
    /// `nudge`.
    fn retry_input(&mut self, id: &str, nudge: Nudge) -> TurnInput {
        let Some(agent) = self.agents.get_mut(id) else {
            return TurnInput::Nudge(nudge);
        };
        let undelivered = std::mem::take(&mut agent.undelivered);
        let repeat = agent.repeat.take();
        agent
            .batch(undelivered)
            .unwrap_or(TurnInput::Nudge(repeat.unwrap_or(nudge)))
    }

    /// Lands an operator-interrupted turn: the `turn.interrupted` event
    /// fires for the agent, any work queued during the turn starts at
    /// once, behind input that never reached the engine, and an otherwise
    /// idle non-terminal session rests at waiting-input so the next
    /// message resumes it. The agent stays live and its engine session is
    /// kept. Returns whether the interruption was logged.
    async fn on_operator_interrupt(
        &mut self,
        id: &str,
        cancelled_retry: Option<CancelledRetry>,
    ) -> bool {
        self.emit_record(
            Event::TurnInterrupted(TurnInterrupted {
                agent_id: id.to_owned(),
            }),
            EventDetails {
                cancelled_retry,
                ..EventDetails::default()
            },
        )
        .await;
        if self.broken.is_some() {
            return false;
        }
        if let Some(agent) = self.agents.get_mut(id) {
            agent.interrupted = true;
        }
        if self.agents.get(id).is_some_and(|a| !a.queue.is_empty()) {
            self.kick.push(id.to_owned());
            self.pump().await;
        }
        self.recompute("turn interrupted").await;
        // recompute keeps a live, idle session at its prior state; an
        // interrupt with nothing left outstanding rests it at
        // waiting-input for the operator's next message.
        if self.state == SessionState::Running
            && !self.agents.values().any(|a| a.running.is_some())
            && self.pendings.values().all(Pending::is_async)
            && !self.agents.values().any(Agent::outstanding)
        {
            self.set_state(SessionState::WaitingInput, "turn interrupted")
                .await;
        }
        true
    }

    /// Records a file write in the session's advisory lock map. Writing a
    /// path another live agent wrote earlier in the session emits
    /// `lock.conflict` and queues a warning for the next turn of both
    /// agents; nothing blocks, and the writer becomes the path's last
    /// writer either way.
    async fn observe_write(&mut self, writer: &str, path: String) {
        let holder = self.locks.insert(path.clone(), writer.to_owned());
        let Some(holder) = holder else { return };
        if holder == writer || !self.agents.get(&holder).is_some_and(Agent::live) {
            return;
        }
        self.emit(Event::LockConflict(LockConflict {
            agent_id: writer.to_owned(),
            path: path.clone(),
            holder_agent: holder.clone(),
        }))
        .await;
        self.inject(
            writer,
            format!(
                "Advisory lock conflict: you wrote {path}, which agent {holder} wrote earlier \
                 in this session. Coordinate with it before editing that file further."
            ),
        )
        .await;
        self.inject(
            &holder,
            format!(
                "Advisory lock conflict: agent {writer} wrote {path}, which you wrote earlier \
                 in this session. Coordinate with it before editing that file further."
            ),
        )
        .await;
        self.pump().await;
        self.recompute("lock conflict observed").await;
    }

    /// Records what a turn's stream reported: the engine session id, the
    /// final text and what the turn spent. Returns the seq of the usage
    /// event.
    async fn harvest(&mut self, id: &str, outcome: &TurnOutcome, delivered: bool) -> Option<u64> {
        let agent = self.agents.get(id)?;
        let engine = agent.engine_name.clone();
        let parked = agent
            .held_carry
            .as_ref()
            .is_some_and(|h| h.record.framing == Some(CarryFraming::Replay));
        let session = outcome
            .engine_session
            .as_ref()
            .filter(|_| delivered && !parked);
        let baseline = session.and_then(|session| usage_baseline(session, outcome));
        let usage = self.record_spent(id, &engine, outcome, baseline).await;
        if self.broken.is_some() {
            return None;
        }
        let agent = self.agents.get_mut(id)?;
        if let Some(session) = session {
            agent.engine_sessions.insert(engine, session.clone());
        }
        if let Some(text) = &outcome.final_text {
            agent.last_text = Some(text.clone());
        }
        usage
    }

    /// Records what a turn on `engine` spent: its cost against the budget,
    /// the engine's session totals as the baseline, and the `usage` event,
    /// whose seq it returns.
    async fn record_spent(
        &mut self,
        id: &str,
        engine: &str,
        outcome: &TurnOutcome,
        baseline: Option<UsageBaseline>,
    ) -> Option<u64> {
        let Some(usage) = &outcome.usage else {
            // A counter reset without a charge has no usage record to replay.
            if self.broken.is_none()
                && let Some(baseline) = baseline
            {
                self.agents
                    .get_mut(id)?
                    .usage_baselines
                    .insert(engine.to_owned(), baseline);
                self.sync_meta().await;
            }
            return None;
        };
        self.emit_record(
            Event::Usage(Usage {
                agent_id: id.to_owned(),
                input_tokens: usage.input_tokens,
                cached_input_tokens: usage.cached_input_tokens,
                output_tokens: usage.output_tokens,
                cost_usd: usage.cost_usd,
            }),
            EventDetails {
                usage_baseline: baseline.clone().map(|value| (engine.to_owned(), value)),
                ..EventDetails::default()
            },
        )
        .await;
        if self.broken.is_some() {
            return None;
        }
        let agent = self.agents.get_mut(id)?;
        if let Some(baseline) = baseline {
            agent.usage_baselines.insert(engine.to_owned(), baseline);
        }
        agent.spent_usd += usage.cost_usd.unwrap_or_default();
        Some(self.last_seq)
    }

    /// Stores that the `usage` event a root turn is about to log is no place
    /// to fork at, so a daemon that dies behind the event does not leave it
    /// as one. The manager can append to the log in between and take the
    /// seq, so the caller marks the event's own seq as well.
    async fn announce_unanchored(&mut self, id: &str, outcome: &TurnOutcome) {
        if id != ROOT_AGENT || outcome.usage.is_none() {
            return;
        }
        let store = Arc::clone(&self.store);
        let sid = self.sid.clone();
        let read = tokio::task::spawn_blocking(move || store.last_seq(&sid)).await;
        let end = read.ok().and_then(Result::ok).unwrap_or(self.last_seq);
        self.mark_unanchored(id, Some(end + 1));
        self.sync_meta().await;
    }

    /// Lists a `usage` event of the root as no place to fork at.
    fn mark_unanchored(&mut self, id: &str, usage: Option<u64>) {
        if id == ROOT_AGENT
            && let Some(root) = self.agents.get_mut(id)
        {
            root.unanchored.retain(|seq| Some(*seq) != usage);
            root.unanchored.extend(usage);
        }
    }

    /// Stamps a conversation-boundary fork anchor onto the root agent's
    /// row as the settle's last act, after the turn's usage events are
    /// on the log, so the anchor's seq is the last seq the settle held.
    /// Every settle is a boundary except that of a turn whose input was
    /// never delivered, which the caller leaves out: a boundary there
    /// would put a consumed-but-undelivered input inside an inherited
    /// prefix. Only a clean settle - the process exited ok by itself, the
    /// engine reported the turn completed, and nothing was stopped to end
    /// it - may carry the native extension, and only when the adapter resolves
    /// a native transcript, which the engine of a stopped turn can leave
    /// torn. Any failure on that path degrades to a boundary-only anchor
    /// and never fails the settle.
    async fn stamp_fork_anchor(&mut self, id: &str, ended: &TurnEnded) {
        if id != ROOT_AGENT {
            return;
        }
        let by_itself = matches!(
            ended,
            TurnEnded::Finished {
                terminated: false,
                ..
            }
        );
        let clean = ended.completed()
            && by_itself
            && ended
                .outcome()
                .is_some_and(|o| o.stopped_commands.is_none());
        let Some(agent) = self.agents.get(id) else {
            return;
        };
        let mut anchor = ForkAnchor {
            seq: self.last_seq,
            engine: agent.engine_name.clone(),
            model: agent.model.clone(),
            native_session: None,
            path: None,
            bytes: None,
            sha256: None,
            usage_baseline: None,
        };
        if clean && let Some(native) = agent.engine_sessions.get(&agent.engine_name).cloned() {
            let engine = Arc::clone(&agent.engine);
            let engine_name = agent.engine_name.clone();
            let baseline = agent
                .usage_baselines
                .get(&engine_name)
                .filter(|b| b.session == native)
                .map(|b| b.totals.clone());
            if let Some((path, bytes, sha256)) = self
                .native_extension(engine, engine_name, native.clone())
                .await
            {
                anchor.native_session = Some(native);
                anchor.path = Some(path);
                anchor.bytes = Some(bytes);
                anchor.sha256 = Some(sha256);
                anchor.usage_baseline = baseline;
            }
        }
        if let Some(agent) = self.agents.get_mut(id) {
            agent.anchors.push(anchor);
            agent.unanchored.clear();
        }
    }

    /// Resolves and digests the native transcript backing the turn just
    /// settled: the adapter names the path, and the transcript is read
    /// as opaque bytes - length and SHA-256 hex digest of exactly what
    /// the file held. The sandbox can put a link to a host file at the
    /// path or give the file any length, so only a regular file in the
    /// engine-state dir within the size limit counts. `None` - no adapter
    /// support, or an unresolvable, unreadable, or oversized file - leaves
    /// the anchor boundary-only.
    async fn native_extension(
        &self,
        engine: Arc<dyn Engine>,
        engine_name: String,
        native_id: String,
    ) -> Option<(PathBuf, u64, String)> {
        let store = Arc::clone(&self.store);
        let sid = self.sid.clone();
        tokio::task::spawn_blocking(move || {
            let state_dir = store.engine_state_dir(&sid, &engine_name).ok()?;
            let rel = engine.fork_transcript(&state_dir, &native_id)?;
            let data = match fork::read_transcript(&state_dir, &rel) {
                Ok(data) => data,
                Err(reason) => {
                    tracing::warn!(
                        sid,
                        path = %rel.display(),
                        reason,
                        "a fork at this turn cannot copy the native transcript"
                    );
                    return None;
                }
            };
            let sha256 = fork::sha256_hex(&data);
            Some((rel, u64::try_from(data.len()).unwrap_or(u64::MAX), sha256))
        })
        .await
        .ok()
        .flatten()
    }

    /// Reports an engine session dropped because a resumed turn found it
    /// no longer exists engine-side.
    async fn log_lost_session(&mut self, id: &str, session: &str) {
        self.emit(Event::Log(Log {
            level: "warn".to_owned(),
            message: format!(
                "agent {id}: engine session {session} no longer exists engine-side; \
                 the next turn starts a fresh conversation"
            ),
        }))
        .await;
    }

    /// Reports an engine session dropped because the replay its turn
    /// owed was never delivered.
    async fn log_unprimed_session(&mut self, id: &str, session: &str) {
        self.emit(Event::Log(Log {
            level: "warn".to_owned(),
            message: format!(
                "agent {id}: engine session {session} never received its engine-switch \
                 carry; the next turn starts a fresh conversation"
            ),
        }))
        .await;
    }

    /// The running turn's engine accepted its owed carry: the held
    /// record lands on the log as the delivery's `agent.carry`, and the
    /// engine's mark moves through the delivered slice with the
    /// projection written at once, so neither a later turn death nor a
    /// restart carries that slice again. A replay's parked engine
    /// session files in the same write, alongside its mark.
    async fn on_carry_delivered(&mut self, id: &str, delivery: CarryDelivery) {
        let Some(held) = self
            .agents
            .get(id)
            .and_then(|agent| agent.held_carry.as_ref())
        else {
            return;
        };
        let mut record = held.record.clone();
        record.delivery = Some(delivery);
        let details = EventDetails {
            engine_session: held.session.clone(),
            ..EventDetails::default()
        };
        self.emit_record(Event::AgentCarry(record), details).await;
        if self.broken.is_some() {
            return;
        }
        let Some(agent) = self.agents.get_mut(id) else {
            return;
        };
        let Some(HeldCarry { record, session }) = agent.held_carry.take() else {
            return;
        };
        if let Some(session) = session {
            agent
                .engine_sessions
                .insert(agent.engine_name.clone(), session);
        }
        if let Some(through) = record.through {
            let mark = agent.engine_marks.entry(record.engine).or_default();
            *mark = (*mark).max(through);
        }
        // An injected carry lives on the thread before the turn prompt,
        // so an undelivered turn prompt must not roll back the thread or
        // mark that now hold it.
        if delivery == CarryDelivery::Inject {
            agent.before_turn.session = agent.engine_sessions.get(&agent.engine_name).cloned();
            agent.before_turn.mark = agent.engine_marks.get(&agent.engine_name).copied();
        }
        self.sync_meta().await;
    }

    /// A turn ended cleanly. For the root agent this is where completion
    /// is decided; a child either continues on queued work, waits on a
    /// pending answer, or finishes and reports to its parent.
    async fn on_turn_completed(&mut self, id: &str) {
        if id == ROOT_AGENT {
            if let Some(armed) = self.armed.take() {
                self.complete(armed, "result submitted and root turn ended")
                    .await;
            } else if self.quiet() {
                if self.meta.config.result_schema.is_none() {
                    self.complete(
                        ArmedResult::default(),
                        "root turn ended with the session quiet",
                    )
                    .await;
                } else if self.nudged {
                    // The nudge turn also ended without a valid result;
                    // the contract is spent.
                    self.finish_agent(
                        ROOT_AGENT,
                        AgentStatus::Failed,
                        None,
                        Some("no valid result after the nudge turn".to_owned()),
                        false,
                    )
                    .await;
                    self.set_state(
                        SessionState::Failed,
                        "root turn ended without a valid result",
                    )
                    .await;
                } else {
                    // The final turn ended without a result while a schema
                    // is set: one nudge turn demands it. The nudge is a
                    // prompt-path delivery like the resume nudges: it
                    // consumes no input and lands on no log row.
                    if let Some(what) = self.exhausted_cap(ROOT_AGENT) {
                        self.finish_cap(ROOT_AGENT, what).await;
                    } else if self.lost_nudges > self.resume_attempts() {
                        let detail = format!(
                            "the engine lost its session after each of {} result nudges",
                            self.lost_nudges
                        );
                        self.fail_agent(ROOT_AGENT, &detail.clone(), detail, None)
                            .await;
                    } else {
                        self.start_turn(ROOT_AGENT, TurnInput::Nudge(Nudge::Result))
                            .await;
                    }
                    self.recompute("nudging for a result").await;
                }
            } else {
                self.kick.push(id.to_owned());
                self.pump().await;
                self.recompute("root turn ended").await;
            }
            return;
        }
        let (has_queue, blocking_pending) = {
            let Some(agent) = self.agents.get(id) else {
                return;
            };
            (
                agent.queued_work(),
                self.pendings.values().any(|p| p.agent == id && !p.detached),
            )
        };
        if has_queue {
            self.kick.push(id.to_owned());
            self.pump().await;
            self.recompute("turn ended with queued work").await;
        } else if blocking_pending {
            // A helper is still inside its blocking window; the child
            // stays live for the answer riding that open connection. A
            // detached wait does not hold it: the child completes, and
            // the late answer revives it.
            self.recompute("turn ended awaiting an answer").await;
        } else {
            self.finish_agent(id, AgentStatus::Completed, None, None, true)
                .await;
            self.pump().await;
            self.recompute("agent finished").await;
        }
    }

    /// How many attempts at resuming a dead engine the session allows.
    fn resume_attempts(&self) -> u32 {
        self.meta
            .config
            .policies
            .as_ref()
            .and_then(|p| p.engine_death.clone())
            .unwrap_or_default()
            .resume_attempts
    }

    /// A turn died: nonzero exit, EOF mid-turn, a stall, a process that
    /// could not run, or the context-budget backstop's interrupt. An
    /// operator interrupt requested for the turn wins however its end
    /// report arrived: `interrupted` settles every death classification
    /// as the interrupt - no retry, no resume, no death count. Otherwise
    /// a turn flagged as rate limited goes to the rate-limit policy, one
    /// that failed on a model at capacity waits out the capacity backoff
    /// (a backstop death ignores that signal), and the engine-death
    /// policy resumes with a continuation nudge (the handoff nudge for a
    /// backstop death), or sends again what never reached the engine,
    /// until the attempts are spent, then fails the agent (and the
    /// session, for the root agent). A failed agent keeps undelivered
    /// input at the head of its queue.
    async fn on_turn_death(
        &mut self,
        id: &str,
        detail: String,
        rate: Option<RateLimitSignal>,
        overload: Option<OverloadSignal>,
        handoff: bool,
        interrupted: bool,
    ) {
        if interrupted {
            self.on_operator_interrupt(id, None).await;
            return;
        }
        if let Some(signal) = rate {
            self.on_rate_limited(id, signal).await;
            return;
        }
        if !handoff && let Some(signal) = overload {
            self.on_overloaded(id, signal).await;
            return;
        }
        let attempt = {
            let Some(agent) = self.agents.get_mut(id) else {
                return;
            };
            agent.deaths += 1;
            agent.deaths
        };
        self.emit(Event::EngineDied(EngineAttempt {
            agent_id: id.to_owned(),
            attempt,
            detail: detail.clone(),
            retry_at: None,
        }))
        .await;
        if attempt <= self.resume_attempts() {
            if let Some(what) = self.exhausted_cap(id) {
                self.finish_cap(id, what).await;
            } else {
                let nudge = if handoff {
                    if let Some(agent) = self.agents.get_mut(id) {
                        agent.handoff_triggered = true;
                    }
                    Nudge::Handoff
                } else {
                    Nudge::Continuation
                };
                let input = self.retry_input(id, nudge);
                let detail = match &input {
                    TurnInput::Queued { .. } => "sending the last input again".to_owned(),
                    TurnInput::Nudge(nudge) => {
                        format!("resuming with a {} nudge", nudge.as_str())
                    }
                };
                self.emit(Event::EngineResumed(EngineAttempt {
                    agent_id: id.to_owned(),
                    attempt,
                    detail,
                    retry_at: None,
                }))
                .await;
                self.start_turn(id, input).await;
            }
        } else {
            self.fail_agent(id, &format!("root engine died: {detail}"), detail, None)
                .await;
        }
        self.recompute("engine died").await;
    }

    /// Waits out a turn that died on a model at capacity for the next
    /// [`overload_wait_s`] step, then retries as [`Self::on_retry_due`]
    /// does; with nothing left of [`OVERLOAD_TOTAL_S`] the agent fails. A
    /// capacity wait consumes no engine-death resume attempt.
    async fn on_overloaded(&mut self, id: &str, signal: OverloadSignal) {
        if let Some(what) = self.exhausted_cap(id) {
            self.finish_cap(id, what).await;
            self.recompute("engine overloaded").await;
            return;
        }
        let Some(agent) = self.agents.get_mut(id) else {
            return;
        };
        agent.cancel_retry();
        let step = overload_wait_s(agent.overload_backoff)
            .min(OVERLOAD_TOTAL_S.saturating_sub(agent.overload_waited_s));
        if step > 0 {
            agent.overload_waited_s = agent.overload_waited_s.saturating_add(step);
            agent.overload_backoff = agent.overload_backoff.saturating_add(1);
            let attempt = agent.overload_backoff;
            let due_ms = due_after(now_unix_ms(), self.manager.rate_limit_unit, step);
            // The event lands before the meta records the retry: a crash
            // between them loses the wait rather than re-arming one the
            // log never announced.
            self.emit(Event::EngineRetrying(EngineAttempt {
                agent_id: id.to_owned(),
                attempt,
                detail: signal.detail,
                retry_at: Some(rfc3339_utc(due_ms.div_euclid(1000))),
            }))
            .await;
            self.schedule_retry(id, RetryKind::Overload, step, due_ms);
            self.sync_meta().await;
        } else {
            let detail = format!(
                "overloaded: {}; overload wait of {OVERLOAD_TOTAL_S}s exhausted",
                signal.detail
            );
            self.fail_agent(id, &detail.clone(), detail, None).await;
        }
        self.recompute("engine overloaded").await;
    }

    /// Applies the session's rate-limit policy to a turn that died while
    /// rate limited. `wait` retries at the reported reset, or after a
    /// backoff step when no usable reset was reported, bounded by the
    /// session's `rate_limit_wait_max_s`; `fail` fails the turn
    /// immediately; `failover` records the fallback profile as a pending
    /// switch and holds the agent until it has applied, so the retry runs
    /// in a sandbox recreated under the fallback credential mount, on the
    /// same engine session. A turn limited under the fallback profile itself
    /// waits. An agent that would retry on a spent cap finishes instead.
    async fn on_rate_limited(&mut self, id: &str, signal: RateLimitSignal) {
        let Some(agent) = self.agents.get(id) else {
            return;
        };
        let engine = agent.engine_name.clone();
        let profile = self
            .meta
            .config
            .profiles
            .get(&engine)
            .cloned()
            .unwrap_or_default();
        let reset_at = signal.reset_unix.map(rfc3339_utc);
        let limited = |action, retry_at| {
            Event::RateLimited(RateLimited {
                agent_id: id.to_owned(),
                engine: engine.clone(),
                profile: profile.clone(),
                reset_at: reset_at.clone(),
                retry_at,
                detail: signal.detail.clone(),
                action,
            })
        };
        let action = match self.rate_limit_action(&engine) {
            RateLimitAction::Failover(fallback) if fallback == profile => RateLimitAction::Wait,
            action => action,
        };
        if action != RateLimitAction::Fail
            && let Some(what) = self.exhausted_cap(id)
        {
            self.finish_cap(id, what).await;
            self.recompute("rate limited").await;
            return;
        }
        // A retry already pending is superseded by this signal: its sleeper
        // is cancelled and its up-front charge refunded before a new wait is
        // charged, so the budget never counts a wait that will not happen.
        if let Some(agent) = self.agents.get_mut(id) {
            agent.cancel_retry();
        }
        match action {
            RateLimitAction::Fail => {
                self.emit(limited(RateLimitedAction::Failing, None)).await;
                let detail = format!("rate limited: {}", signal.detail);
                self.fail_agent(id, &detail.clone(), detail, None).await;
            }
            RateLimitAction::Failover(fallback) => {
                self.emit(limited(RateLimitedAction::Failover, None)).await;
                // A switch to a third profile that already waits stays.
                let pending = self.pending_profiles.get(&engine);
                if pending.is_none_or(|pending| *pending == profile) {
                    self.pending_profiles.insert(engine, fallback);
                }
                self.schedule_retry(id, RetryKind::Failover, 0, now_unix_ms());
                self.sync_meta().await;
            }
            RateLimitAction::Wait => {
                let budget = self.rate_limit_wait_max_s();
                let now_ms = now_unix_ms();
                let now_secs = now_ms.div_euclid(1000);
                let Some(agent) = self.agents.get_mut(id) else {
                    return;
                };
                let remaining = budget.saturating_sub(agent.rate_waited_s);
                // The wait in policy seconds, also its charge. A backoff
                // step is cut to the remaining budget, so polling can use
                // all of it.
                let plan = match signal.reset_unix.filter(|&reset| reset > now_secs) {
                    Some(reset) => {
                        let until_reset = u64::try_from(reset - now_secs).unwrap_or(u64::MAX);
                        (until_reset <= remaining).then_some(until_reset)
                    }
                    None if remaining > 0 => {
                        let step = backoff_wait_s(agent.rate_backoff).min(remaining);
                        agent.rate_backoff = agent.rate_backoff.saturating_add(1);
                        Some(step)
                    }
                    None => None,
                };
                if let Some(wait_s) = plan {
                    agent.rate_waited_s = agent.rate_waited_s.saturating_add(wait_s);
                    let due_ms = due_after(now_ms, self.manager.rate_limit_unit, wait_s);
                    let retry_at = rfc3339_utc(due_ms.div_euclid(1000));
                    // The event lands before the meta records the retry:
                    // a crash between them loses the wait rather than
                    // re-arming one the log never announced.
                    self.emit(limited(RateLimitedAction::Waiting, Some(retry_at)))
                        .await;
                    self.schedule_retry(id, RetryKind::RateLimit, wait_s, due_ms);
                    self.sync_meta().await;
                } else {
                    self.emit(limited(RateLimitedAction::Failing, None)).await;
                    let detail = format!(
                        "rate limited: {}; wait budget of {budget}s exhausted",
                        signal.detail
                    );
                    self.fail_agent(id, &detail.clone(), detail, None).await;
                }
            }
        }
        self.recompute("rate limited").await;
    }

    /// The session's `turn_max_s` policy: the wall-clock ceiling on one
    /// engine invocation, defaulted when no policies were set.
    fn turn_max_s(&self) -> u64 {
        self.meta
            .config
            .policies
            .as_ref()
            .map_or_else(|| Policies::default().turn_max_s, |p| p.turn_max_s)
    }

    /// The session's `rate_limit_wait_max_s` policy: one agent's budget
    /// for rate-limit waits between completed turns, defaulted when no
    /// policies were set.
    fn rate_limit_wait_max_s(&self) -> u64 {
        let default = Policies::default().rate_limit_wait_max_s;
        self.meta
            .config
            .policies
            .as_ref()
            .map_or(default, |p| p.rate_limit_wait_max_s)
    }

    /// The configured rate-limit action for an engine; an absent policy
    /// or engine entry defaults to `wait`.
    fn rate_limit_action(&self, engine: &str) -> RateLimitAction {
        match self
            .meta
            .config
            .policies
            .as_ref()
            .and_then(|p| p.rate_limit.clone())
        {
            Some(RateLimitPolicy::All(action)) => action,
            Some(RateLimitPolicy::PerEngine(map)) => {
                map.get(engine).cloned().unwrap_or(RateLimitAction::Wait)
            }
            None => RateLimitAction::Wait,
        }
    }

    /// Records a retry of `kind` due at `due_ms` and arms it. `charged_s`
    /// is what the wait cost the budget. Finishing the agent, killing the
    /// session, or an operator interrupt cancels it. The caller writes
    /// the meta, so the record survives a daemon restart. A broken
    /// session records none: its log can no longer explain the retry.
    fn schedule_retry(&mut self, id: &str, kind: RetryKind, charged_s: u64, due_ms: i64) {
        if self.broken.is_some() {
            return;
        }
        let Some(agent) = self.agents.get_mut(id) else {
            return;
        };
        agent.retry = Some(PendingRetry {
            kind,
            token: CancellationToken::new(),
            charged_s,
            due_ms,
            armed: false,
        });
        self.arm_retry(id);
    }

    /// Starts the sleeper of the agent's pending retry if it has none
    /// yet: it sleeps until the wall-clock `due_ms`, or fires at once
    /// when that is already past. One that waits for a profile switch gets
    /// its sleeper once the switch is in. Returns whether the retry was
    /// unarmed.
    fn arm_retry(&mut self, id: &str) -> bool {
        let Some(retry) = self.agents.get_mut(id).and_then(|a| a.retry.as_mut()) else {
            return false;
        };
        if retry.armed {
            return false;
        }
        retry.armed = true;
        if retry.kind == RetryKind::Failover {
            return true;
        }
        let token = retry.token.clone();
        let left_ms = retry.due_ms.saturating_sub(now_unix_ms());
        let sleep = Duration::from_millis(u64::try_from(left_ms).unwrap_or(0));
        let tx = self.turn_tx.clone();
        let agent = id.to_owned();
        self.turns.spawn(async move {
            tokio::select! {
                () = token.cancelled() => {}
                () = tokio::time::sleep(sleep) => {
                    let _ = tx.send(TurnMsg::RetryDue { agent }).await;
                }
            }
        });
        true
    }

    /// Arms every retry adoption restored, once the session's sockets
    /// are bound. The profile switch such a retry waits for is requested
    /// again. A session read as `orphaned` that re-arms one goes back to
    /// `running`, the state of a session sitting out a wait, and so does one
    /// that an earlier release stored as `completed` during the wait.
    async fn arm_restored_retries(&mut self) {
        let mut waiting: Vec<String> = self
            .agents
            .iter()
            .filter(|(_, a)| a.live() && a.retry.as_ref().is_some_and(|r| !r.armed))
            .map(|(id, _)| id.clone())
            .collect();
        waiting.sort_by_key(|id| agent_number(id));
        let mut armed = false;
        for id in waiting {
            self.restore_switch(&id);
            armed |= self.arm_retry(&id);
        }
        if armed && matches!(self.state, SessionState::Orphaned | SessionState::Completed) {
            self.set_state(SessionState::Running, "retry re-armed after daemon restart")
                .await;
        }
    }

    /// Requests the profile switch again that an agent's restored retry
    /// waits for, unless one is pending.
    fn restore_switch(&mut self, id: &str) {
        let Some(agent) = self.agents.get(id) else {
            return;
        };
        if !matches!(&agent.retry, Some(retry) if retry.kind == RetryKind::Failover) {
            return;
        }
        let engine = agent.engine_name.clone();
        if let RateLimitAction::Failover(fallback) = self.rate_limit_action(&engine) {
            self.pending_profiles.entry(engine).or_insert(fallback);
        } else {
            self.set_retry_kind(&[id.to_owned()], RetryKind::RateLimit);
        }
    }

    /// Fails an agent outright: the root's failure fails the session with
    /// a recoverable reference, a child's failure is reported to its
    /// parent.
    async fn fail_agent(
        &mut self,
        id: &str,
        reason: &str,
        detail: String,
        cause: Option<StopCause>,
    ) {
        let reference = self.recoverable_ref(id);
        self.finish_agent(id, AgentStatus::Failed, cause, Some(detail), true)
            .await;
        if id == ROOT_AGENT {
            self.set_state(SessionState::Failed, &format!("{reason}; {reference}"))
                .await;
        } else {
            self.pump().await;
        }
    }

    /// What a recovery of this agent starts from: the engine session id
    /// resumed by the next send, and the raw log of the turn that died.
    fn recoverable_ref(&self, id: &str) -> String {
        let agent = self.agents.get(id);
        let session = agent
            .and_then(|a| a.engine_sessions.get(&a.engine_name))
            .map_or("none", String::as_str);
        match agent.and_then(|a| a.last_raw.as_deref()) {
            Some(raw) => format!("recoverable: engine session {session}, transcript raw/{raw}"),
            None => format!("recoverable: engine session {session}"),
        }
    }

    /// Starts turns for every kicked agent until nothing more can start.
    /// Iterative on purpose: a cap-finished child kicks its parent, which
    /// may cap-finish in turn, all the way up the tree.
    async fn pump(&mut self) {
        while let Some(id) = self.kick.pop() {
            self.try_start(&id).await;
        }
    }

    /// Drains an idle live agent's head batch (see [`Agent::head_batch`]):
    /// the batch's binding applies when it differs from the agent's, the
    /// switch-expiry notices it raises joining the batch after its entries;
    /// the batch's binding entries leave the queue; and as much of its queued
    /// work as fits one input starts a turn, or finishes the agent as
    /// cap-exceeded when its allowance is spent. The rest stays at the head
    /// for the turns after it (see [`Agent::batch`]). A batch without queued
    /// work starts nothing and leaves its tombstones at the head, and the
    /// next batch drains at once, and so does one holding only what an
    /// interrupt left in the queue. A pending retry holds the queue until its
    /// turn has started, unless the head batch's binding escapes the wait
    /// (see [`Agent::escapes_retry`]).
    async fn try_start(&mut self, id: &str) {
        loop {
            let (mut len, binding) = {
                let Some(agent) = self.agents.get(id) else {
                    return;
                };
                if !agent.live() || agent.running.is_some() || agent.queue.is_empty() {
                    return;
                }
                let (len, binding) = agent.head_batch();
                if agent.retry.is_some()
                    && !binding.as_ref().is_some_and(|b| agent.escapes_retry(b))
                {
                    return;
                }
                (len, binding)
            };
            if let Some(binding) = binding {
                let before = self.agents.get(id).map_or(0, |a| a.queue.len());
                self.apply_binding(id, binding).await;
                if self.broken.is_some() {
                    return;
                }
                let Some(agent) = self.agents.get_mut(id) else {
                    return;
                };
                // The apply only appends switch-expiry notices; they join
                // this batch, after its entries.
                let raised: Vec<QueuedInput> = agent.queue.drain(before..).collect();
                for notice in raised {
                    agent.queue.insert(len, notice);
                    len += 1;
                }
            }
            let Some(agent) = self.agents.get_mut(id) else {
                return;
            };
            // The batch's binding entries leave the queue; the rest of
            // the batch stays at its head.
            let stays = |entry: &QueuedInput| entry.is_work() || entry.binding.is_none();
            let kept: Vec<QueuedInput> = agent.queue.drain(..len).filter(stays).collect();
            let removed = len - kept.len();
            len = kept.len();
            for entry in kept.into_iter().rev() {
                agent.queue.push_front(entry);
            }
            let input = agent.queued_work().then(|| agent.batch(len)).flatten();
            let more = agent.queue.len() > len;
            if removed > 0 {
                self.sync_meta().await;
            }
            if let Some(input) = input {
                if let Some(what) = self.exhausted_cap(id) {
                    self.finish_cap(id, what).await;
                    return;
                }
                self.start_turn(id, input).await;
                return;
            }
            if removed == 0 || !more {
                return;
            }
        }
    }

    /// Which cap the agent has exhausted, if any.
    fn exhausted_cap(&self, id: &str) -> Option<&'static str> {
        let agent = self.agents.get(id)?;
        let caps = self.meta.config.caps.clone().unwrap_or_default();
        if let Some(cap) = turn_cap(agent, &caps)
            && agent.turns_used >= cap
        {
            return Some("turn cap exhausted");
        }
        if let Some(budget) = caps.max_budget_usd
            && agent.spent_usd >= budget
        {
            return Some("budget cap exhausted");
        }
        None
    }

    async fn finish_cap(&mut self, id: &str, what: &str) {
        self.finish_agent(
            id,
            AgentStatus::CapExceeded,
            None,
            Some(what.to_owned()),
            true,
        )
        .await;
        if id == ROOT_AGENT {
            self.set_state(SessionState::Failed, &format!("root agent: {what}"))
                .await;
        }
    }

    /// The engine-state dir an agent's native-node transcript tails
    /// resolve against; `None` - the agent gone or the dir unresolvable
    /// - just leaves the turn's nodes at the lifecycle floor.
    async fn transcript_root(&self, id: &str) -> Option<PathBuf> {
        let engine = self.agents.get(id).map(|a| a.engine_name.clone())?;
        let store = Arc::clone(&self.store);
        let sid = self.sid.clone();
        tokio::task::spawn_blocking(move || store.engine_state_dir(&sid, &engine).ok())
            .await
            .ok()
            .flatten()
    }

    /// Resolves the engine-state dir an agent's adapter-declared turn
    /// files land in. A resolution failure is carried on the job for
    /// the turn task to settle as not-run: no exec may start against a
    /// stale file.
    async fn resolve_turn_files(&self, id: &str, files: Vec<SessionFile>) -> TurnFiles {
        if files.is_empty() {
            return TurnFiles::None;
        }
        let Some(engine) = self.agents.get(id).map(|a| a.engine_name.clone()) else {
            return TurnFiles::Unresolved {
                detail: format!("agent {id} is gone"),
            };
        };
        let store = Arc::clone(&self.store);
        let sid = self.sid.clone();
        let resolved = tokio::task::spawn_blocking(move || store.engine_state_dir(&sid, &engine))
            .await
            .map_err(|_| "engine-state dir resolution task failed".to_owned())
            .and_then(|dir| dir.map_err(|e| e.to_string()));
        match resolved {
            Ok(dir) => TurnFiles::Pending { dir, files },
            Err(detail) => TurnFiles::Unresolved { detail },
        }
    }

    async fn prepare_agent_files(&mut self, id: &str) {
        self.resolve_ask_mode(id);
        self.ensure_steer(id).await;
        self.ensure_settings(id).await;
        // Driven turns read session files that the previous turn could
        // have changed in the sandbox.
        self.write_session_files().await;
    }

    /// Starts an agent's next turn, once a profile switch that can apply now
    /// has. While that fails the turn is held as a pending retry.
    ///
    /// A completed or failed session goes back to running here, ahead of the
    /// turn, whatever asked for it: the stored state is what a revocation, a
    /// deletion, and the session ceiling go by. [`Self::recompute`] settles
    /// it again once the turn is over.
    async fn start_turn(&mut self, id: &str, input: TurnInput) {
        if self.broken.is_some() {
            // A broken session makes nothing durable; it must not run a
            // turn it could never record.
            return;
        }
        if check_owner(&self.sid, &self.meta, &self.manager).is_err() {
            // The kill that comes with the revocation is still to come, or
            // it never reached the session.
            tracing::warn!(sid = %self.sid, agent = id, "no turn: the owner's key is revoked");
            return;
        }
        if matches!(self.state, SessionState::Completed | SessionState::Failed) {
            self.set_state(SessionState::Running, "turn started").await;
            if self.broken.is_some() {
                return;
            }
        }
        // Agents that are held until the same time make one try, not one each.
        let next_try = self.switch_timer.as_ref().map(|(_, due_ms)| *due_ms);
        let held = match next_try.filter(|due_ms| *due_ms > now_unix_ms()) {
            None => self.maybe_switch_profile().await,
            due_ms => due_ms,
        };
        match held {
            None => self.launch_turn(id, input).await,
            Some(due_ms) => self.hold_turn(id, &input, due_ms).await,
        }
    }

    /// Holds a turn that may not start before `due_ms`, with what it was to
    /// send, as a retry that costs the wait budget nothing.
    async fn hold_turn(&mut self, id: &str, input: &TurnInput, due_ms: i64) {
        if let Some(agent) = self.agents.get_mut(id) {
            match input {
                TurnInput::Queued { len, .. } => {
                    agent.undelivered = *len;
                    agent.held.len = 0;
                }
                TurnInput::Nudge(nudge) => agent.repeat = Some(*nudge),
            }
        }
        self.schedule_retry(id, RetryKind::RateLimit, 0, due_ms);
        self.sync_meta().await;
    }

    /// Runs one engine invocation for an agent: builds the spec with the
    /// remaining allowances, opens the raw log, and spawns the turn task.
    async fn launch_turn(&mut self, id: &str, input: TurnInput) {
        let (prompt, drained, inputs, nudge) = match input {
            TurnInput::Queued {
                prompt,
                len,
                inputs,
            } => (prompt, len, inputs, None),
            TurnInput::Nudge(sent) => {
                self.nudged |= sent == Nudge::Result;
                (sent.text().to_owned(), 0, None, Some(sent))
            }
        };
        // The engine-switch carry: the first turn on an engine that has
        // history to inherit gets it as a prompt prefix, sized here at
        // the boundary where the binding applied.
        let carry = self.prepare_carry(id, &prompt, drained).await;
        let sent = carry.as_ref().map_or(&prompt, |(carry, _)| &carry.send);
        self.report_cut(id, drained, sent).await;
        let (prompt, carry, held) = match carry {
            Some((carry, record)) => (
                format!("{}{SEPARATOR}{}", carry.text, carry.send),
                Some(carry),
                Some(record),
            ),
            None => (prompt, None, None),
        };
        let owes_carry = held.is_some();
        self.prepare_agent_files(id).await;
        let caps = self.meta.config.caps.clone().unwrap_or_default();
        let Some(prologue) = self.turn_prologue(id, &caps) else {
            return;
        };
        let Some((exec, parser, turn_steer, files)) =
            self.prepare_turn(id, prompt, carry, &caps, prologue).await
        else {
            return;
        };
        let files = self.resolve_turn_files(id, files).await;
        self.next_turn += 1;
        let turn = self.next_turn;
        let turn_name = format!("t{turn:04}-{id}");
        let Ok(raw) = self.create_raw(&turn_name).await else {
            // The store cannot even open a raw log; nothing durable can be
            // recorded, so the session fails rather than run blind.
            self.go_broken("raw log open failed at turn start".to_owned())
                .await;
            return;
        };
        let token = CancellationToken::new();
        // A shallow control queue: at most a few ladder steps and one
        // interrupt ride it per turn, and try_send never blocks the
        // session task against the turn task.
        let (ctl_tx, ctl_rx) = mpsc::channel(8);
        let (hold_tx, hold_rx) = watch::channel(false);
        if let Some(agent) = self.agents.get_mut(id) {
            agent.turn = Some(turn);
            self.unsettled.insert(turn, agent.engine_name.clone());
            agent.interrupted = false;
            agent.running = Some(token.clone());
            agent.ctl = Some(ctl_tx);
            agent.stall_hold = Some(hold_tx);
            agent.turn_steer = Some(turn_steer);
            agent.last_raw = Some(turn_name.clone());
            agent.before_turn.nudge = nudge;
            if nudge != Some(Nudge::Result) {
                agent.last_text = None;
            }
            agent.held_carry = held.map(|record| HeldCarry {
                record,
                session: None,
            });
        }
        tracing::debug!(sid = %self.sid, agent = id, turn = turn_name, "engine turn started");
        let job = TurnJob {
            sid: self.sid.clone(),
            agent: id.to_owned(),
            turn,
            exec,
            files,
            runner: Arc::clone(&self.runner),
            parser,
            carry: owes_carry,
            raw,
            tails: TranscriptTails::new(self.transcript_root(id).await),
            stall: self.manager.stall_timeout,
            stall_hold: hold_rx,
            turn_max: Duration::from_secs(self.turn_max_s()),
            token,
            tx: self.turn_tx.clone(),
            ctl: ctl_rx,
        };
        // The consume signal for a draining turn, listing the rows it
        // consumes; a nudge turn carries `nudge` and consumes nothing.
        self.emit(Event::TurnStarted(TurnStarted {
            agent_id: id.to_owned(),
            nudge: nudge.is_some(),
            inputs,
        }))
        .await;
        if self.broken.is_some() {
            return;
        }
        if drained > 0 && !self.store_drained(id, drained).await {
            self.turns.spawn(refuse_turn(job, "cannot store the queue"));
        } else {
            self.turns.spawn(run_turn(job));
        }
        self.recompute("turn started").await;
    }

    /// Reports the input that goes out cut, as `sent`, among the first `len`
    /// queue entries.
    async fn report_cut(&mut self, id: &str, len: usize, sent: &str) {
        let report = self.agents.get(id).and_then(|agent| {
            let entry = agent.cut_entry(len)?;
            agent.cut_report(id, &entry.text, entry.seq, sent)
        });
        if let Some(report) = report {
            self.emit(report).await;
        }
    }

    /// Takes a starting turn's input off the agent's queue; whether the
    /// queue without it was stored. The turn's process starts only then, so
    /// no daemon death delivers the input twice. One before the write
    /// delivers it after the restart. From the write on the input counts as
    /// delivered: a daemon killed while the process is still being started,
    /// its sandbox provisioned included, does not send it again. When the
    /// write fails the turn ends before it starts, against the resume
    /// attempts.
    async fn store_drained(&mut self, id: &str, len: usize) -> bool {
        if let Some(agent) = self.agents.get_mut(id) {
            agent.drain_batch(len, self.last_seq);
        }
        self.sync_meta().await
    }

    /// Decides and renders the engine-switch carry for an agent's next
    /// turn: a bridge over the events since the current engine last ran
    /// when its stored native session resumes with interim history to
    /// hand over, or a full replay of the agent's whole event history
    /// when it starts a fresh native session on an engine after running
    /// elsewhere (the lost-session retry included). `None` - no carry,
    /// no event - for an agent that has only ever run on its current
    /// engine, for a replay or a bridge with nothing to show (decided
    /// without reading the log on a resume when the agent's dirty bit is
    /// clean), when the log cannot be read, and when `prompt`, the rest of
    /// the turn's input, leaves no room for it: delivery degrades, the
    /// turn never fails. An input that went into `prompt` cut, the first of
    /// the `drained` queue entries, is cut shorter for a carry: the reserve
    /// is a quarter of the agent's input limit, or what the budget can use
    /// when that is less.
    /// The fork root is never "only ever run on this engine": its
    /// inherited history lives in the prefix snapshot staged at fork
    /// time, so its full replays render the snapshot followed by its
    /// own history, while its bridges stay own-log-only.
    /// The budget chain runs here, at the boundary where a binding applies:
    /// the session's `carry_budget` fraction of the adapter's
    /// `usable_window` answer, clamped to what `prompt` leaves of the
    /// agent's input limit.
    #[expect(
        clippy::too_many_lines,
        reason = "one decision chain from the gates to the record; splitting it scatters its early returns"
    )]
    async fn prepare_carry(
        &mut self,
        id: &str,
        prompt: &str,
        drained: usize,
    ) -> Option<(TurnCarry, AgentCarry)> {
        // The fork root holds a prefix snapshot: the fork boundary is
        // history that exists outside this session's log.
        let fork_root = id == ROOT_AGENT && self.meta.lineage.is_some();
        let (engine, engine_name, model, stored, mark, foreign) = {
            let agent = self.agents.get(id)?;
            let foreign = agent.engine_marks.keys().any(|e| e != &agent.engine_name);
            // Marks name the engines the agent has run on or left; with
            // no mark beyond the current engine nothing is owed, and the
            // carry machinery must not even read the log. The fork
            // root is exempt: its inherited history predates every mark.
            if !fork_root && !foreign {
                return None;
            }
            let stored = agent.engine_sessions.contains_key(&agent.engine_name);
            // A resume with a clean dirty bit owes no bridge - nothing
            // renderable landed past the current engine's mark - so the
            // log stays unread. A fresh start replays regardless.
            if stored && !agent.carry_dirty {
                return None;
            }
            (
                Arc::clone(&agent.engine),
                agent.engine_name.clone(),
                agent.model.clone(),
                stored,
                agent.engine_marks.get(&agent.engine_name).copied(),
                foreign,
            )
        };
        let (after, framing) = if stored {
            let Some(mark) = mark else {
                // A stored session without a mark predates mark keeping;
                // resuming it untouched beats bridging it its own history.
                if foreign {
                    self.emit(Event::Log(Log {
                        level: "warn".to_owned(),
                        message: format!(
                            "agent {id}: engine-switch carry skipped: the resumed \
                             {engine_name} session has no mark to start from, so it does \
                             not know what other engines did"
                        ),
                    }))
                    .await;
                }
                return None;
            };
            (mark, CarryFraming::Bridge)
        } else {
            (0, CarryFraming::Replay)
        };
        let frames = {
            let store = Arc::clone(&self.store);
            let sid = self.sid.clone();
            tokio::task::spawn_blocking(move || store.events_after(&sid, after)).await
        };
        let Ok(Ok(frames)) = frames else {
            self.emit(Event::Log(Log {
                level: "warn".to_owned(),
                message: format!(
                    "agent {id}: engine-switch carry skipped: the event log could not be read"
                ),
            }))
            .await;
            return None;
        };
        // The range names what was read: other writers append to the
        // log too, so the head is the last frame read, not `last_seq`.
        let through = frames.last().map_or(after, |f| f.seq);
        let decode = |frames: &[EventFrame]| -> Vec<(u64, Event)> {
            frames
                .iter()
                .filter(|f| f.seq <= through)
                .filter_map(|f| Event::decode(&f.r#type, &f.data).ok().map(|e| (f.seq, e)))
                .collect()
        };
        let mut events = decode(&frames);
        let mark = after;
        let mut after = after;
        if framing == CarryFraming::Bridge {
            // A daemon that died during a turn stamped no mark for it,
            // though the resumed session holds that turn.
            after = own_through(&events, id, &engine_name).unwrap_or(mark);
            // A bridge also carries the inputs accepted before its mark
            // that a turn past `after` consumed: their rows were not read,
            // so the read is done again from the earliest one. The range
            // stays; a log whose turns list no such input is read once.
            let past = events.partition_point(|(seq, _)| *seq <= after);
            if let Some(first) = listed_before(&events[past..], id, mark) {
                let store = Arc::clone(&self.store);
                let sid = self.sid.clone();
                let wider = tokio::task::spawn_blocking(move || {
                    store.events_after(&sid, first.saturating_sub(1))
                })
                .await;
                if let Ok(Ok(wider)) = wider {
                    events = decode(&wider);
                }
            }
            events = bridge_slice(events, id, mark, after);
        }
        // The queue's undrained messages are the input of this very turn
        // and of the ones after it, each delivered after the replay rather
        // than inside it; their agent.input events leave the render slice.
        // The drop covers this session's own slice only: a fork-prefix
        // snapshot's tail was resolved when the snapshot was written.
        let queued: Vec<u64> = self
            .agents
            .get(id)
            .map(|a| a.queue.iter().filter_map(|q| q.seq).collect())
            .unwrap_or_default();
        drop_unconsumed_inputs(&mut events, id, &queued);
        let mut fork_prefix = false;
        if fork_root && framing == CarryFraming::Replay {
            // A full replay of the fork root opens with the inherited
            // history; the fork's own log follows it.
            match self.fork_prefix_events().await {
                Some(mut inherited) => {
                    inherited.append(&mut events);
                    events = inherited;
                    fork_prefix = true;
                }
                None => {
                    self.emit(Event::Log(Log {
                        level: "warn".to_owned(),
                        message: format!(
                            "agent {id}: fork-prefix snapshot unreadable; the replay covers this session's own history only"
                        ),
                    }))
                    .await;
                }
            }
        }
        // An agent can leave an engine before any turn consumed input.
        if framing == CarryFraming::Replay && !fork_root && !carry_content(&events, id) {
            return None;
        }
        if framing == CarryFraming::Bridge && !carry_content(&events, id) {
            // The read observed everything past the mark and found no
            // content, and nothing renderable can have landed since -
            // the session task is the only writer of carry-renderable
            // events; the log's other writers append kinds no bridge
            // shows - so later resumes may skip the read until the bit
            // dirties again.
            if let Some(agent) = self.agents.get_mut(id) {
                agent.carry_dirty = false;
            }
            return None;
        }
        let profile = self
            .meta
            .config
            .profiles
            .get(&engine_name)
            .and_then(|name| profiles::profile(&self.manager.state_dir, &engine_name, name).ok());
        let usable = match &profile {
            Some(profile) => engine.usable_window(&model, profile).await,
            None => None,
        };
        let budget = carry::budget(self.carry_fraction(), usable);
        let agent = self.agents.get(id)?;
        let limit = agent.input_limit();
        let send = match (limit, agent.cut_entry(drained)) {
            (Some(limit), Some(entry)) => {
                let usable = budget.budget_tokens.saturating_mul(carry::BYTES_PER_TOKEN);
                let usable = usable.saturating_add(limit.measure(SEPARATOR));
                let reserve = usable.min(limit.limit() / 4);
                input::cut(limit.less(reserve), &entry.text, entry.seq)
            }
            _ => prompt.to_owned(),
        };
        let room = limit.map(|limit| limit.less(limit.measure(&send) + limit.measure(SEPARATOR)));
        // A render fitting floor(room / BYTES_PER_TOKEN) tokens charges
        // at most room bytes, and UTF-8 bytes bound characters, so the
        // room holds it in either unit.
        let budget_tokens = match room {
            Some(room) => budget
                .budget_tokens
                .min(room.limit() / carry::BYTES_PER_TOKEN),
            None => budget.budget_tokens,
        };
        let range = CarryRange {
            after,
            through,
            fork_prefix,
        };
        let rendered = carry::render(
            &events,
            id,
            budget_tokens,
            framing,
            self.carry_output(),
            range,
        );
        // A budget under the structural floor still renders the floor.
        if room.is_some_and(|room| !room.holds(&rendered.text)) {
            self.emit(Event::Log(Log {
                level: "warn".to_owned(),
                message: format!(
                    "agent {id}: engine-switch carry skipped: the input leaves no room for it"
                ),
            }))
            .await;
            return None;
        }
        Some((
            TurnCarry {
                text: rendered.text,
                send,
            },
            AgentCarry {
                agent_id: id.to_owned(),
                engine: engine_name,
                tokens: rendered.tokens,
                budget: budget_tokens,
                window: budget.window,
                fallback: budget.fallback,
                elision: rendered.elision.into(),
                framing: Some(framing),
                after: Some(after),
                through: Some(through),
                fork_prefix,
                delivery: None,
            },
        ))
    }

    /// The fork root's inherited history, decoded from the prefix
    /// snapshot in file order, each event with its source log's seq. The
    /// flattened snapshot spans source sessions with seqs restarting at
    /// every hop, so file order is the only order consulted. `None` when
    /// the snapshot cannot be read.
    async fn fork_prefix_events(&self) -> Option<Vec<(u64, Event)>> {
        let path = self
            .manager
            .state_dir
            .join(SESSIONS_DIR)
            .join(&self.sid)
            .join(FORK_PREFIX_FILE);
        let frames = tokio::task::spawn_blocking(move || fork::read_prefix_snapshot(&path))
            .await
            .ok()?;
        match frames {
            Ok(frames) => Some(
                frames
                    .iter()
                    .filter_map(|f| Event::decode(&f.r#type, &f.data).ok().map(|e| (f.seq, e)))
                    .collect(),
            ),
            Err(e) => {
                tracing::warn!(sid = %self.sid, error = %e, "fork-prefix snapshot unreadable");
                None
            }
        }
    }

    /// The session's `carry_budget` policy fraction, defaulted when no
    /// policies were set.
    fn carry_fraction(&self) -> f64 {
        self.meta
            .config
            .policies
            .as_ref()
            .map_or_else(|| Policies::default().carry_budget, |p| p.carry_budget)
    }

    /// The session's `carry_output` policy; a session stored without one
    /// carries no command output.
    fn carry_output(&self) -> CarryOutput {
        self.meta
            .config
            .policies
            .as_ref()
            .and_then(|p| p.carry_output)
            .unwrap_or_default()
    }

    /// The session's `tool_timeout_s` policy value, defaulted when no
    /// policies were set.
    fn tool_timeout_s(&self) -> u64 {
        self.meta
            .config
            .policies
            .as_ref()
            .map_or_else(|| Policies::default().tool_timeout_s, |p| p.tool_timeout_s)
    }

    /// Assembles the prologue for an agent's turn from its remaining
    /// allowances; `None` for an unknown agent.
    fn turn_prologue(&self, id: &str, caps: &Caps) -> Option<String> {
        let agent = self.agents.get(id)?;
        let live = u32::try_from(
            self.agents
                .values()
                .filter(|a| a.live() && !a.is_native())
                .count(),
        )
        .unwrap_or(u32::MAX);
        Some(prologue::build(&prologue::PrologueInput {
            engines: self
                .meta
                .config
                .profiles
                .keys()
                .map(String::as_str)
                .collect(),
            spawns_left: caps.max_total_spawns.saturating_sub(self.total_spawns),
            live_slots_left: caps.max_live_agents.saturating_sub(live),
            depth_left: caps.max_depth.saturating_sub(agent.depth),
            definitions: self.meta.config.agents.as_ref(),
            tools: &self.tools,
            result_schema: if id == ROOT_AGENT {
                self.meta.config.result_schema.as_ref()
            } else {
                None
            },
            extra: self.meta.config.system_prompt_extra.as_deref(),
            kit_prologue: self.kit_prologue(),
            helpers_mounted: self.manager.helpers_mounted,
            kit_memory: self.meta.kit.is_some(),
            bridge: self.bridge.target(&self.sid).is_some(),
            shell_ceiling_s: agent.engine.shell_ceiling_s(self.tool_timeout_s()),
            budget_capped: caps.max_budget_usd.is_some() && agent.engine.reports_cost(),
        }))
    }

    /// Builds an agent's next turn: the spec with its remaining
    /// allowances and ladder surfaces, the adapter's exec (the agent's
    /// harness token added), the turn's parser, and the turn's steer
    /// advertisement. Counts the invocation against the agent's turn
    /// allowance.
    async fn prepare_turn(
        &mut self,
        id: &str,
        prompt: String,
        carry: Option<TurnCarry>,
        caps: &Caps,
        prologue: String,
    ) -> Option<PreparedTurn> {
        let tool_timeout_s = self.tool_timeout_s();
        let agent = self.agents.get(id)?;
        let profile = self.stored_profile(&agent.engine_name).await.env;
        let base_url = agent.engine.base_url_keys().iter().find_map(|key| {
            self.meta
                .config
                .env
                .get(*key)
                .or_else(|| profile.get(*key))
                .filter(|url| !url.is_empty())
                .cloned()
        });
        let agent = self.agents.get_mut(id)?;
        let engine_session = agent.engine_sessions.get(&agent.engine_name).cloned();
        // The stored totals ride only a turn resuming the very session
        // they were reported for; any other id gets none.
        let usage_baseline = agent
            .usage_baselines
            .get(&agent.engine_name)
            .filter(|b| engine_session.as_deref() == Some(b.session.as_str()))
            .map(|b| b.totals.clone());
        let spec = TurnSpec {
            engine_session,
            agent: id.to_owned(),
            prompt,
            model: agent.model.clone(),
            effort: agent.effort.clone(),
            max_turns: turn_cap(agent, caps).map(|cap| cap.saturating_sub(agent.turns_used)),
            max_budget_usd: caps
                .max_budget_usd
                .map(|budget| (budget - agent.spent_usd).max(0.0)),
            tool_timeout_s,
            prologue: Some(prologue),
            system_prompt_extra: agent.system_prompt_extra.clone(),
            tools: agent.tools.clone(),
            settings: agent
                .ladder
                .as_ref()
                .and_then(|ladder| ladder.steer.as_ref())
                .map(|paths| paths.settings.clone())
                .or_else(|| agent.settings.clone()),
            kit: self.meta.kit.clone(),
            watched: true,
            carry,
            usage_baseline,
            native_ask: agent.permission_hook.is_some(),
            base_url,
        };
        agent.before_turn = BeforeTurn {
            session: spec.engine_session.clone(),
            baseline: agent.usage_baselines.get(&agent.engine_name).cloned(),
            mark: agent.engine_marks.get(&agent.engine_name).copied(),
            nudge: None,
        };
        agent.turns_used += 1;
        let mut exec = agent.engine.turn_command(&spec);
        let parser = agent.engine.turn_parser(&spec);
        let turn_steer = agent.engine.turn_steer(&spec);
        let files = agent.engine.turn_files(&spec);
        let token = agent.token.clone();
        let engine_name = agent.engine_name.clone();
        let guarded = self.manager.guarded_engines.contains(&engine_name);
        if let ExecSpec::Sandbox { env, .. } = &mut exec {
            env.push((AGENT_TOKEN_ENV.to_owned(), token));
            merge_embedder_env(env, [&self.kit_env(), &profile, &self.meta.config.env]);
            apply_guard(env, guarded);
        }
        Some((exec, parser, turn_steer, files))
    }

    /// The kit env layer for a turn: the manifest snapshot resolved at
    /// session creation. A session without a kit yields an empty layer.
    fn kit_env(&self) -> BTreeMap<String, String> {
        self.meta
            .kit
            .as_ref()
            .map(|kit| kit.manifest.env.clone())
            .unwrap_or_default()
    }

    /// The kit's prologue text; `None` without a kit or when the
    /// manifest carries none.
    fn kit_prologue(&self) -> Option<&str> {
        self.meta
            .kit
            .as_ref()
            .and_then(|kit| kit.manifest.kit.prologue.as_deref())
            .filter(|text| !text.is_empty())
    }

    /// The mounted profile's stored kind and env for the named engine,
    /// read fresh from the host-side env file. A session without a
    /// profile for the engine, or an unreadable file, yields the
    /// default: kind oauth, empty env.
    async fn stored_profile(&self, engine: &str) -> profiles::ProfileEnv {
        let Some(name) = self.meta.config.profiles.get(engine) else {
            return profiles::ProfileEnv::default();
        };
        let dir = self.manager.state_dir.clone();
        let key = engine.to_owned();
        let name = name.clone();
        let loaded = tokio::task::spawn_blocking(move || profiles::load_env(&dir, &key, &name))
            .await
            .map_err(|e| e.to_string())
            .and_then(|result| result.map_err(|e| e.to_string()));
        match loaded {
            Ok(profile) => profile,
            Err(e) => {
                tracing::warn!(
                    sid = %self.sid,
                    engine,
                    error = %e,
                    "profile env unreadable; the turn runs without it"
                );
                profiles::ProfileEnv::default()
            }
        }
    }

    /// The profile-auth selection session-file authoring hands the
    /// engine's adapter: the mounted profile's kind and the session env
    /// merged over the profile env, kit env excluded - the same layers
    /// the egress admissions derive from.
    async fn profile_auth(&self, engine: &str) -> ProfileAuth {
        let stored = self.stored_profile(engine).await;
        let mut env = stored.env;
        env.extend(
            self.meta
                .config
                .env
                .iter()
                .map(|(k, v)| (k.clone(), v.clone())),
        );
        ProfileAuth {
            kind: stored.kind,
            env,
        }
    }

    /// Opens a turn's raw log through the blocking store.
    async fn create_raw(&self, turn_name: &str) -> Result<RawTurn, StoreError> {
        let store = Arc::clone(&self.store);
        let sid = self.sid.clone();
        let turn_name = turn_name.to_owned();
        tokio::task::spawn_blocking(move || store.create_raw_turn(&sid, &turn_name))
            .await
            .map_err(|_| StoreError::Corrupt {
                path: std::path::PathBuf::new(),
                detail: "raw log task failed".to_owned(),
            })
            .and_then(|r| r)
    }

    /// Whether the sandbox is idle: no turn executes, and no pending wait
    /// is inside its blocking window (a blocked helper process runs in
    /// the container). Detached waits and scheduled retries do not hold
    /// the sandbox; the next turn recreates one when needed.
    fn idle(&self) -> bool {
        self.agents.values().all(|a| a.running.is_none())
            && self.pendings.values().all(|p| p.detached)
    }

    /// Whether nothing keeps the session open: no live descendants, no
    /// pending waits for any agent other than async questions, no queued
    /// input on a live agent (a completed or failed agent's kept queue is
    /// not outstanding work).
    fn quiet(&self) -> bool {
        // A live native node never holds quietness open: it closes with
        // the process that reported it.
        let descendants_done = self
            .agents
            .iter()
            .all(|(id, a)| id == ROOT_AGENT || !a.live() || a.is_native());
        let queues_empty = self.agents.values().all(|a| !a.live() || !a.queued_work());
        descendants_done && queues_empty && self.pendings.values().all(Pending::is_async)
    }

    /// Completes the session: live descendants are terminated, the root
    /// agent finishes, and the armed text (or the root's last message)
    /// becomes the result. Open async questions of the root and of
    /// agents already completed or failed stay answerable; those of the
    /// descendants killed here end with them.
    async fn complete(&mut self, armed: ArmedResult, reason: &str) {
        if self.broken.is_some() {
            return;
        }
        // What the root's turn left is stored ahead of a wait that can take
        // seconds.
        self.sync_meta().await;
        self.settle_turns(|_| true).await;
        if self.broken.is_some() {
            return;
        }
        // The teardown ends every reporting process, so open native
        // nodes close orphaned, never killed.
        self.orphan_all_native_nodes().await;
        if self.broken.is_some() {
            return;
        }
        let descendants: Vec<String> = self
            .agents
            .iter()
            .filter(|(id, a)| id.as_str() != ROOT_AGENT && a.live())
            .map(|(id, _)| id.clone())
            .collect();
        for id in descendants {
            // A teardown kill queues no terminal notice: it would revive
            // the parents the session just settled.
            self.finish_agent(
                &id,
                AgentStatus::Killed,
                None,
                Some("session completed".to_owned()),
                false,
            )
            .await;
            if self.broken.is_some() {
                return;
            }
        }
        self.pendings.retain(|_, p| p.is_async());
        let text = armed
            .text
            .or_else(|| {
                self.agents
                    .get(ROOT_AGENT)
                    .and_then(|a| a.last_text.clone())
            })
            .unwrap_or_default();
        self.in_transition = true;
        let triggered = self
            .agents
            .get(ROOT_AGENT)
            .is_some_and(|root| root.handoff_triggered);
        let handoff = super::context_handoff(ROOT_AGENT, triggered, &self.meta.config);
        let cause = super::finish_cause(AgentStatus::Completed, handoff);
        self.emit_record(
            Event::SessionResult(SessionResult {
                text,
                structured: armed.structured,
            }),
            EventDetails {
                result_cause: Some(cause),
                handoff_triggered: Some(triggered),
                ..EventDetails::default()
            },
        )
        .await;
        if self.broken.is_some() {
            return;
        }
        self.finish_agent(ROOT_AGENT, AgentStatus::Completed, Some(cause), None, false)
            .await;
        if self.broken.is_some() {
            return;
        }
        self.set_state(SessionState::Completed, reason).await;
    }

    /// Ends an agent: cancels its running turn, records its terminal
    /// notice, and announces the finish. A completed or failed agent
    /// keeps its queue and pending waits for its next life; any other
    /// status drops both. With `notify`, the notice is queued as an
    /// injection to the direct parent; open joins on the agent resolve
    /// either way.
    async fn finish_agent(
        &mut self,
        id: &str,
        status: AgentStatus,
        cause: Option<StopCause>,
        message: Option<String>,
        notify: bool,
    ) {
        if self.broken.is_some() {
            return;
        }
        let Some(agent) = self.agents.get(id).filter(|a| a.finished.is_none()) else {
            return;
        };
        let cause = cause.unwrap_or_else(|| {
            super::finish_cause(
                status,
                super::context_handoff(id, agent.handoff_triggered, &self.meta.config),
            )
        });
        let detail = if status == AgentStatus::Completed {
            Some(agent.last_text.as_deref().unwrap_or("(no output)"))
        } else {
            message.as_deref()
        };
        let notice = terminal_notice(id, status, detail);
        let child = agent.parent.is_some() && !agent.is_native();
        if id == ROOT_AGENT && status != AgentStatus::Killed {
            self.in_transition = true;
        }
        let finish = Event::AgentFinished(AgentFinished {
            agent_id: id.to_owned(),
            status,
            stop_cause: Some(cause),
            message,
        });
        self.emit_record(
            finish,
            EventDetails {
                child_notice: child.then(|| ChildNotice {
                    text: notice.clone(),
                    notify_parent: notify,
                }),
                ..EventDetails::default()
            },
        )
        .await;
        // The root's durable result commits completion even if the finish append fails.
        if self.broken.is_some() && !(id == ROOT_AGENT && status == AgentStatus::Completed) {
            return;
        }
        let Some(agent) = self.agents.get_mut(id) else {
            return;
        };
        agent.finished = Some(status);
        agent.stop_cause = Some(cause);
        agent.notice = Some(if child && notify {
            StoredNotice::Pending(notice.clone())
        } else {
            StoredNotice::Delivered(notice.clone())
        });
        let dropped = if matches!(status, AgentStatus::Completed | AgentStatus::Failed) {
            0
        } else {
            let count = agent.queue.iter().filter(|q| q.is_work()).count();
            agent.queue.clear();
            count
        };
        let unprimed = agent.abandon_turn();
        if let Some(retry) = agent.retry.take() {
            retry.token.cancel();
        }
        self.cancel_native_waits(id);
        self.tokens.remove(&self.sid, id);
        if matches!(status, AgentStatus::Killed | AgentStatus::CapExceeded) {
            self.pendings.retain(|_, p| p.agent != id);
        }
        if let Some(session) = unprimed {
            self.log_unprimed_session(id, &session).await;
            if self.broken.is_some() {
                return;
            }
        }
        if dropped > 0 {
            self.emit(Event::Log(Log {
                level: "info".to_owned(),
                message: format!("agent {id} is terminal; {dropped} queued input(s) discarded"),
            }))
            .await;
        }
        if self.broken.is_some() {
            return;
        }
        if notify && let Some(parent) = self.agents.get(id).and_then(|a| a.parent.clone()) {
            self.inject_from(&parent, notice, Some(id)).await;
        }
        if self.broken.is_some() {
            return;
        }
        self.resolve_joins(id);
        self.sync_meta().await;
    }

    /// Queues a harness notice for an agent's next turn boundary and
    /// kicks it, prepending the `[ctx]` harness prefix - this is the
    /// composition point for every queued injection, so the prefix
    /// rides the queue-time `agent.input` payload and replays verbatim.
    /// A completed or failed target revives first, the message joining
    /// its kept queue as input of its resume turn; a terminal target
    /// (killed, cap-exceeded, or orphaned) discards the message with a
    /// `log` event, so a dead branch can never wedge the session. The
    /// queued message is projected before the caller moves on.
    async fn inject(&mut self, id: &str, message: String) {
        self.inject_from(id, message, None).await;
    }

    async fn inject_from(&mut self, id: &str, message: String, child: Option<&str>) {
        let message = format!("{HARNESS_PREFIX}{message}");
        let target = self.agents.get(id).filter(|a| !a.is_native());
        let stopped = target.is_some_and(|a| {
            matches!(
                a.finished,
                Some(AgentStatus::Killed | AgentStatus::CapExceeded | AgentStatus::Orphaned)
            )
        });
        let discard = target.is_none() || stopped;
        if !discard {
            if target.is_some_and(|a| a.finished.is_some())
                && matches!(self.state, SessionState::Completed | SessionState::Failed)
            {
                self.in_transition = true;
            }
            let Some(seq) = self.record_input(id, &message, None, false).await else {
                return;
            };
            if let Some(agent) = self.agents.get_mut(id) {
                agent.queue.push_back(QueuedInput {
                    text: message,
                    seq: Some(seq),
                    ..QueuedInput::default()
                });
                self.kick.push(id.to_owned());
            }
        }
        // The queue and the cleared obligation share a single projection.
        if let Some(notice) = child.and_then(|id| self.agents.get_mut(id)?.notice.as_mut()) {
            notice.delivered();
        }
        if stopped {
            self.emit(Event::Log(Log {
                level: "info".to_owned(),
                message: format!("agent {id} is terminal; injected message discarded"),
            }))
            .await;
        }
        if !discard && self.agents.get(id).is_some_and(|a| a.finished.is_some()) {
            self.revive(id, "revived by injection").await;
        } else if !discard {
            self.sync_meta().await;
        }
    }

    /// Stops every turn, retry sleeper, switch timer, and async question
    /// timer in memory. It writes no meta, so a pending retry stays recorded
    /// across a daemon shutdown.
    fn cancel_all_turns(&mut self) {
        self.switch_timer = None;
        for form in self
            .pendings
            .values_mut()
            .filter_map(|p| p.async_form.as_mut())
        {
            form.ttl = None;
        }
        for agent in self.agents.values_mut() {
            // The session is going down; a dropped replay session goes
            // unreported.
            let _ = agent.abandon_turn();
            if let Some(retry) = agent.retry.take() {
                retry.token.cancel();
            }
        }
    }

    /// Re-derives the fluid state (`running`, `waiting_input`, `suspended`)
    /// from what is outstanding, and emits the transition if it changed.
    /// Terminal-ish states (completed, failed, killed) move only through
    /// explicit transitions - except that a session driven back to
    /// running, by a child's revival or a turn of a live child, settles into
    /// the root's recorded outcome once that subtree goes quiet without
    /// reaching the root (it was interrupted, or its summary was discarded
    /// at a terminal parent).
    async fn recompute(&mut self, reason: &str) {
        self.sync_stall_holds();
        let next = match self.state {
            SessionState::Killed | SessionState::Completed | SessionState::Failed => None,
            _ => {
                if self.pendings.values().any(|p| !p.detached) {
                    Some(SessionState::WaitingInput)
                } else if self.agents.values().any(|a| a.running.is_some()) {
                    Some(SessionState::Running)
                } else if self.pendings.values().any(|p| !p.is_async()) {
                    Some(SessionState::Suspended)
                } else if self.agents.values().any(Agent::outstanding) {
                    None
                } else {
                    match self.agents.get(ROOT_AGENT).and_then(|a| a.finished) {
                        Some(AgentStatus::Completed) => Some(SessionState::Completed),
                        Some(AgentStatus::Failed | AgentStatus::CapExceeded) => {
                            Some(SessionState::Failed)
                        }
                        _ => None,
                    }
                }
            }
        };
        if let Some(state) = next {
            self.set_state(state, reason).await;
        }
    }

    async fn set_state(&mut self, state: SessionState, reason: &str) {
        self.record_state(state, reason, EventDetails::default())
            .await;
        if self.broken.is_none() && self.in_transition {
            self.commit_transition();
            self.sync_meta().await;
        }
    }

    async fn record_state(&mut self, state: SessionState, reason: &str, details: EventDetails) {
        if self.broken.is_some() {
            // A broken session is terminally failed in memory; no later
            // transition may move it, and none can be persisted anyway.
            return;
        }
        if self.state == state {
            return;
        }
        self.in_transition = true;
        let root = self.agents.get(ROOT_AGENT).and_then(|a| a.stop_cause);
        let stop_cause = super::state_cause(state, root);
        self.emit_record(
            Event::SessionState(SessionStateChange {
                state,
                stop_cause,
                reason: Some(reason.to_owned()),
            }),
            details,
        )
        .await;
        if self.broken.is_none() {
            self.state = state;
            self.meta.state = state;
            self.meta.stop_cause = stop_cause;
        }
    }

    /// Appends an event to the session log, then publishes it live. The
    /// append is the durability point: publish never precedes it, and an
    /// append failure stops all further emission.
    async fn emit(&mut self, event: Event) {
        self.emit_record(event, EventDetails::default()).await;
    }

    async fn emit_record(&mut self, event: Event, details: EventDetails) {
        if self.broken.is_some() {
            return;
        }
        if let Some(agent) = carry_dirty_agent(&event).and_then(|id| self.agents.get_mut(id)) {
            agent.carry_dirty = true;
        }
        let store = Arc::clone(&self.store);
        let sid = self.sid.clone();
        match tokio::task::spawn_blocking(move || store.append_record(&sid, &event, details)).await
        {
            Ok(Ok(frame)) => {
                self.last_seq = frame.seq;
                if !self.in_transition {
                    self.meta.applied_seq = frame.seq;
                }
                self.hub.publish(&frame);
            }
            Ok(Err(e)) => {
                tracing::warn!(sid = %self.sid, error = %e, "event append failed; emission stops");
                self.go_broken("event append failed".to_owned()).await;
            }
            Err(e) => {
                tracing::warn!(sid = %self.sid, error = %e, "event append task failed; emission stops");
                self.go_broken("event append failed".to_owned()).await;
            }
        }
    }

    /// Fails the session in memory when the event log can make nothing
    /// further durable, the single transition into the broken state. It is
    /// idempotent: only the first call acts; later calls return at once.
    ///
    /// The log is the source of truth, so a session that can no longer
    /// append does not run blind. Running turns are terminated and the
    /// session moves to `Failed` in memory only - emission has stopped, so
    /// this transition is deliberately not a persisted `session.state`
    /// event. Attached connections learn of the failure from a single
    /// `session.broken` frame published straight to the hub (seq 0, never
    /// persisted, never backfilled), since it cannot ride the log that just
    /// failed. The meta projection records the failed state best-effort.
    async fn go_broken(&mut self, reason: String) {
        if self.broken.is_some() {
            return;
        }
        self.broken = Some(reason.clone());
        self.cancel_all_turns();
        // One that breaks as it is killed stays killed.
        if self.state != SessionState::Killed {
            self.state = SessionState::Failed;
            self.meta.state = SessionState::Failed;
            self.meta.stop_cause = Some(StopCause::Error);
        }
        match EventFrame::new(
            self.sid.as_str(),
            0,
            &Event::SessionBroken(SessionBroken { reason }),
        ) {
            Ok(frame) => self.hub.publish(&frame),
            Err(e) => {
                tracing::warn!(sid = %self.sid, error = %e, "session.broken frame failed to serialize");
            }
        }
        self.write_projection().await;
    }

    fn commit_transition(&mut self) {
        self.in_transition = false;
        self.meta.applied_seq = self.last_seq;
    }

    /// Rewrites the meta projection from the live agent table; whether it
    /// was stored.
    async fn sync_meta(&mut self) -> bool {
        if self.broken.is_some() && self.state != SessionState::Killed {
            return false;
        }
        self.write_projection().await
    }

    async fn write_projection(&mut self) -> bool {
        if self.in_transition {
            return false;
        }
        self.meta.agents = self
            .agents
            .iter()
            .map(|(id, a)| {
                (
                    id.clone(),
                    AgentMeta {
                        parent_id: a.parent.clone(),
                        engine: a.engine_name.clone(),
                        model: a.model.clone(),
                        effort: a.effort.clone(),
                        definition: a.definition.clone(),
                        tools: a.tools.clone(),
                        max_turns: a.max_turns,
                        system_prompt_extra: a.system_prompt_extra.clone(),
                        depth: a.depth,
                        status: a.finished,
                        handoff_triggered: a.handoff_triggered,
                        stop_cause: a.stop_cause,
                        notice: a.parent.as_ref().and_then(|_| a.notice.clone()),
                        pending: match a.finished {
                            None if a.interrupted => PendingTransition::Interrupted,
                            Some(AgentStatus::Completed)
                                if id == ROOT_AGENT
                                    && self.meta.agents.get(id).is_some_and(|row| {
                                        row.pending == PendingTransition::AwaitingResult
                                    }) =>
                            {
                                PendingTransition::AwaitingResult
                            }
                            _ => PendingTransition::None,
                        },
                        engine_sessions: a.engine_sessions.clone(),
                        usage_baselines: a.usage_baselines.clone(),
                        engine_marks: a.engine_marks.clone(),
                        turns_used: a.turns_used,
                        spent_usd: a.spent_usd,
                        native: a.native.clone(),
                        anchors: a.anchors.clone(),
                        held: a.held.len,
                        unanchored: a.unanchored.clone(),
                        queue: a.queue.iter().cloned().collect(),
                        retry: a.retry.as_ref().map(|r| r.record(a.undelivered, a.repeat)),
                        rate_waited_s: a.rate_waited_s,
                        rate_backoff: a.rate_backoff,
                        overload_waited_s: a.overload_waited_s,
                        overload_backoff: a.overload_backoff,
                        input_turn: a.input_turn.as_ref().map(|turn| turn.meta.clone()),
                    },
                )
            })
            .collect();
        let store = Arc::clone(&self.store);
        let sid = self.sid.clone();
        let meta = self.meta.clone();
        // The projection is best-effort: the event log stays the truth.
        match tokio::task::spawn_blocking(move || store.write_meta(&sid, &meta)).await {
            Ok(Ok(())) => return true,
            Ok(Err(e)) => {
                tracing::warn!(sid = %self.sid, error = %e, "meta projection write failed");
            }
            Err(e) => {
                tracing::warn!(sid = %self.sid, error = %e, "meta projection task failed");
            }
        }
        false
    }
}

#[cfg(test)]
mod turn_tests;

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "tests fail loudly")]

    use super::*;

    #[tokio::test]
    async fn a_turn_end_refuses_an_inject_sent_through_a_permit_reserved_before_it() {
        let (ctl_tx, mut ctl) = mpsc::channel(4);
        let (tx, mut rx) = mpsc::channel(4);
        let permit = ctl_tx.clone().reserve_owned().await.unwrap();
        let reporter = tokio::spawn(async move {
            report_end(
                &mut ctl,
                &tx,
                "a1",
                1,
                TurnEnded::Cancelled { terminal: None },
            )
            .await;
        });
        // The reporter closes the channel and waits on the permit.
        tokio::task::yield_now().await;
        permit.send(TurnCtl::Inject {
            text: "late".to_owned(),
            seq: 7,
            report: None,
        });
        reporter.await.unwrap();
        assert!(matches!(
            rx.recv().await,
            Some(TurnMsg::InjectRefused { text, seq: 7, .. }) if text == "late"
        ));
        assert!(matches!(rx.recv().await, Some(TurnMsg::Ended { .. })));
        drop(ctl_tx);
    }
}
