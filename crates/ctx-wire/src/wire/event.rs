//! Typed event payloads.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::KitSurface;
use crate::carry::CarryFraming;

wire_enum! {
    /// Every event the protocol defines, keyed by its wire type.
    Event {
        "session.state" => SessionState(SessionStateChange),
        "session.profile" => SessionProfile(SessionProfile),
        "session.kit" => SessionKit(SessionKit),
        "session.lineage" => SessionLineage(SessionLineage),
        "session.forked" => SessionForked(SessionForked),
        "agent.started" => AgentStarted(AgentStarted),
        "agent.input" => AgentInput(AgentInput),
        "agent.steered" => AgentSteered(AgentSteered),
        "agent.model" => AgentModel(AgentModel),
        "agent.engine" => AgentEngine(AgentEngine),
        "agent.model_diverged" => AgentModelDiverged(AgentModelDiverged),
        "turn.started" => TurnStarted(TurnStarted),
        "agent.carry" => AgentCarry(AgentCarry),
        "agent.compacted" => AgentCompacted(AgentCompacted),
        "turn.interrupted" => TurnInterrupted(TurnInterrupted),
        "agent.text" => AgentText(AgentText),
        "agent.reasoning" => AgentReasoning(AgentReasoning),
        "tool.started" => ToolStarted(ToolStarted),
        "tool.output" => ToolOutput(ToolOutput),
        "tool.finished" => ToolFinished(ToolFinished),
        "tool.denied" => ToolDenied(ToolDenied),
        "task.update" => TaskUpdate(TaskUpdate),
        "tool.callback" => ToolCallback(ToolCallback),
        "approval.requested" => ApprovalRequested(ApprovalRequested),
        "question.asked" => QuestionAsked(QuestionAsked),
        "question.expired" => QuestionExpired(QuestionExpired),
        "notify" => Notify(Notify),
        "login.prompt" => LoginPrompt(LoginPrompt),
        "login.done" => LoginDone(LoginDone),
        "bridge.request" => BridgeRequest(BridgeRequest),
        "bridge.data" => BridgeChunk(BridgeChunk),
        "bridge.cancel" => BridgeCancel(BridgeCancel),
        "agent.finished" => AgentFinished(AgentFinished),
        "session.result" => SessionResult(SessionResult),
        "usage" => Usage(Usage),
        "turn.usage" => TurnUsage(TurnUsage),
        "context.usage" => ContextUsage(ContextUsage),
        "rate.limited" => RateLimited(RateLimited),
        "engine.retrying" => EngineRetrying(EngineAttempt),
        "engine.died" => EngineDied(EngineAttempt),
        "engine.resumed" => EngineResumed(EngineAttempt),
        "lock.conflict" => LockConflict(LockConflict),
        "session.broken" => SessionBroken(SessionBroken),
        "log" => Log(Log),
    }
}

/// Why a turn or conversation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopCause {
    Completed,
    ContextHandoff,
    OutputLimit,
    EmptyReply,
    Refusal,
    MaxTurns,
    CapExceeded,
    Orphaned,
    Interrupted,
    Error,
    Unknown,
}

/// A session state transition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionStateChange {
    pub state: SessionState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_cause: Option<StopCause>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// The session switched an engine's credential profile; the next turn
/// of that engine runs under it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionProfile {
    pub engine: String,
    pub profile: String,
}

/// The kit the session was created with, rendered from the manifest
/// snapshot resolved at `session.create`. Emitted once, among the
/// create-time events before the root `agent.started`, and only for
/// sessions that name a kit.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionKit {
    pub name: String,
    /// The redacted capability surface, the same shape `kit.list` rows
    /// carry.
    pub kit: KitSurface,
}

/// A fork's ancestry record, persisted in the fork's own log among the
/// create-time events before the root `agent.started`. Immutable for
/// the session's life; the fork's authoritative lineage.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionLineage {
    /// The parent session's id.
    pub parent: String,
    /// The resolved conversation-boundary seq in the parent's log.
    pub seq: u64,
    /// The fork request's `seq`, present only when one was given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requested_seq: Option<u64>,
    pub initiator: ForkInitiator,
    /// The path this fork took, decided at fork time.
    pub mechanism: ForkMechanism,
    /// The engine the fork starts on.
    pub engine: String,
    /// The model the fork starts on.
    pub model: String,
}

/// A fork was taken from this session, appended to the parent's log at
/// fork time. Informational: it drives no state transition, and it may
/// dangle after the fork is deleted - the fork's [`SessionLineage`] is
/// the authoritative ancestry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionForked {
    /// The fork's session id.
    pub session: String,
    /// The resolved conversation-boundary seq in this session's log -
    /// the fork point, not this event's own seq.
    pub seq: u64,
    pub initiator: ForkInitiator,
}

/// Who took a fork.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ForkInitiator {
    /// Every wire fork; embedders act for operators.
    Operator,
}

/// Which path a fork took.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ForkMechanism {
    /// A truncate-copy of the parent's native conversation; the fork's
    /// first turn resumes it.
    Native,
    /// A carry-rendered replay delivered to a fresh native session on
    /// the fork's first turn.
    Carry,
}

/// The session lifecycle states.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionState {
    Created,
    Running,
    WaitingInput,
    Suspended,
    Orphaned,
    Completed,
    Failed,
    Killed,
}

/// An agent came to life; the root agent has no parent.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentStarted {
    pub agent_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_id: Option<String>,
    pub engine: String,
    #[serde(default)]
    pub source: AgentSource,
    /// Always present under source `ctx`; present under `native` only
    /// when the engine reports one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// The engine-opaque effort the agent was created with - ctx's own
    /// binding, never engine confirmation. Present under source `ctx`
    /// when one was pinned; absent means the engine default. Never
    /// present under source `native`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
    /// The engine's label for a native node.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub depth: u32,
    /// The agent definition applied by the spawn, absent otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub definition: Option<String>,
    /// The workflow phase this child runs, absent otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase_index: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase_title: Option<String>,
}

/// Who brought an agent into being.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentSource {
    /// The root and every ctx-driven spawned agent.
    #[default]
    Ctx,
    /// An engine-decided observe-only node.
    Native,
}

/// External input accepted into an agent's turn queue: the session's
/// create prompt, an operator or agent `send`, or a child's spawn
/// prompt. The input counterpart to [`AgentText`]; synthetic engine
/// nudges are not reported. A send carrying a binding records on its row
/// the engine, model, and effort its input runs on, resolved at accept;
/// all three are absent on unbound input.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentInput {
    pub agent_id: String,
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
    /// Handed to the agent's running turn when recorded; a later
    /// `turn.started` that lists the row supersedes it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub injected: bool,
}

/// How a `session.steer` delivered its text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Delivery {
    /// Joined the target's current turn.
    Injected,
    /// Accepted into the target's send queue; runs at its next turn
    /// boundary with none of send's riders.
    Queued,
    /// Handed to the target's parent as an instruction to forward;
    /// arrival at the target is not guaranteed.
    Relayed,
}

/// A `session.steer` was accepted, classified at accept time. The text
/// that then starts or joins a turn records as [`AgentInput`] exactly
/// as any other input, once; this event is not a second input record,
/// and replayers reconstruct conversations from [`AgentInput`] alone.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentSteered {
    pub agent_id: String,
    pub delivery: Delivery,
    pub text: String,
}

/// An agent's model, its effort, or both changed: a queued binding on the
/// same engine applied at the drain that starts its batch, before that
/// turn's [`AgentCarry`] and [`TurnStarted`]. The payload is the agent's
/// resulting (model, effort) binding, so an effort-only change carries
/// the unchanged model. One per change, never alongside [`AgentEngine`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentModel {
    pub agent_id: String,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
}

/// An agent's engine changed: a queued binding naming another engine
/// applied at the drain that starts its batch, before that turn's
/// [`AgentCarry`] and [`TurnStarted`]. It carries the binding the agent
/// now runs: the engine, the model resolved for it, and the effort (the
/// send's own, as the switch resets the engine-opaque effort otherwise).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentEngine {
    pub agent_id: String,
    pub engine: String,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
}

/// The provider served a model other than the one this turn requested:
/// a transparent, turn-scoped re-serve the engine announces on its own
/// stream, not a rebind. Emitted mid-turn on the turn's first record
/// naming a served model that differs from the requested one, once per
/// turn, re-emitted on every later turn that stays diverged, never
/// when they match.
/// `requested` and `served` are the engine's own resolved stream ids,
/// never the ctx exec pin. Observational and ctx-agent-only: it never
/// touches [`AgentModel`], queued bindings, or engine marks, and a
/// native node, having no requested pin, never emits it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentModelDiverged {
    pub agent_id: String,
    pub requested: String,
    pub served: String,
}

/// An agent's turn began: queued input drained into one prompt and the
/// engine invocation is underway. The consume counterpart to
/// [`AgentInput`]: a draining turn lists the seqs of the inputs it
/// consumes, and a turn carrying neither `inputs` nor `nudge` consumes
/// every earlier unconsumed input of its agent (see
/// [`crate::consume`]).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnStarted {
    pub agent_id: String,
    /// A synthetic nudge turn (an engine-death or rate-limit resume, or
    /// the result demand): it drains nothing and consumes no input.
    /// Omitted on draining turns.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub nudge: bool,
    /// The seqs of the `agent.input` rows a draining turn consumes, in
    /// queue order. A retry of input that never reached the engine lists
    /// the seqs of the turn that first drained it again, also when nudge
    /// turns, which list none, ran in between. Omitted on nudge turns and
    /// on a drained batch holding an entry queued before entries recorded
    /// their row's seq.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inputs: Option<Vec<u64>>,
}

/// An engine-switch carry was delivered to an agent's engine: exactly
/// one per delivered carry, emitted at delivery - after the carrying
/// turn's [`TurnStarted`] and before any text, reasoning, or tool event
/// of that turn - never throttled, and fired even when the elision is
/// empty. A turn that never delivers its carry emits none, except that a
/// carry in the prompt counts as delivered once the process started: when
/// that prompt turns out not to have reached the engine, the retry
/// delivers the slice again with a record of its own. A switch-back that
/// resumes the stored session untouched carries nothing. The carry text
/// itself is never recorded; re-rendering the recorded slice under these
/// figures reconstructs it. An event without `delivery` predates the
/// range and channel fields: it was delivered in the prompt and emitted
/// before its turn's [`TurnStarted`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentCarry {
    pub agent_id: String,
    /// The engine the carry was delivered to.
    pub engine: String,
    /// The rendered replay's token charge.
    pub tokens: u64,
    /// The token budget the render fit, after any input-channel clamp.
    pub budget: u64,
    /// The usable-window figure the budget keyed off, in tokens.
    pub window: u64,
    /// The window is the assumed 128,000-token fallback, not an adapter
    /// report.
    pub fallback: bool,
    /// What the render elided; empty when everything fit.
    pub elision: CarryElision,
    /// Whether the carry opened a fresh native conversation (`replay`)
    /// or resumed the agent's stored one (`bridge`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub framing: Option<CarryFraming>,
    /// The exclusive lower bound of the rendered session log slice: 0
    /// for a replay; for a bridge, the seq through which the engine's
    /// session holds the history.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after: Option<u64>,
    /// The inclusive upper bound of the slice: the seq of the last log
    /// frame the render read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub through: Option<u64>,
    /// The replay opened with the fork root's inherited prefix
    /// snapshot, which spans other sessions' seqs and sits outside the
    /// range.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub fork_prefix: bool,
    /// The channel that delivered the carry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delivery: Option<CarryDelivery>,
}

/// How a carry reached its engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CarryDelivery {
    /// As the prefix of the turn's prompt.
    Prompt,
    /// As a conversation item injected ahead of the turn, the prompt
    /// holding the send text alone.
    Inject,
}

/// The elision accounting of one delivered carry: what each
/// degradation tier cut.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CarryElision {
    /// Command output tails dropped oldest-first, ahead of every other
    /// tier.
    #[serde(default)]
    pub output_tails_dropped: u64,
    /// Bytes of those tails as rendered, each tail's marker line
    /// included.
    #[serde(default)]
    pub output_tail_bytes: u64,
    /// Messages over the per-message cap in the delivered render.
    #[serde(default)]
    pub messages_trimmed: u64,
    /// Bytes cut from those messages.
    #[serde(default)]
    pub trimmed_bytes: u64,
    /// Tool lines dropped from turns older than the recent tail.
    #[serde(default)]
    pub old_tool_lines_dropped: u64,
    /// Bytes of those tool lines.
    #[serde(default)]
    pub old_tool_line_bytes: u64,
    /// Turns older than the tail that lost assistant text when
    /// collapsed to their input lines.
    #[serde(default)]
    pub turns_collapsed: u64,
    /// Bytes of the assistant text those turns lost.
    #[serde(default)]
    pub collapsed_bytes: u64,
    /// Collapsed input lines dropped oldest-first past the tiers.
    #[serde(default)]
    pub inputs_dropped: u64,
    /// Bytes of those input lines.
    #[serde(default)]
    pub input_bytes: u64,
    /// Tail tool lines dropped oldest-first past the tiers.
    #[serde(default)]
    pub tail_tool_lines_dropped: u64,
    /// Bytes of those tool lines.
    #[serde(default)]
    pub tail_tool_line_bytes: u64,
    /// Times the per-message cap halved in the terminal tier.
    #[serde(default)]
    pub cap_halvings: u32,
    /// The budget sat beneath the structural floor; the floor was
    /// delivered anyway.
    #[serde(default)]
    pub floor_overrun: bool,
}

/// An agent's engine conversation was compacted in place, observed or
/// performed: the conversation shrank from `tokens_before` to
/// `tokens_after`. The compaction twin of [`AgentCarry`]: exactly one
/// per compaction, never throttled.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentCompacted {
    pub agent_id: String,
    /// Conversation tokens before the compaction.
    pub tokens_before: u64,
    /// Conversation tokens after the compaction.
    pub tokens_after: u64,
    /// The agent's current window figure, in tokens, stamped by the
    /// session core at emission.
    pub window: u64,
    /// What the compaction elided, itemized when the producer rendered
    /// the cuts. Empty means unitemized, never no-cut: the token delta
    /// is the measure of what went.
    pub elision: CarryElision,
    /// The producer-reported cause when one exists, an engine-opaque
    /// string.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trigger: Option<String>,
}

/// An operator interrupt cancelled an agent's running turn; the agent
/// goes idle with the session, sandbox, and conversation intact, so the
/// next message resumes the same conversation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnInterrupted {
    pub agent_id: String,
}

/// Assistant output text; delta frames are opt-in at session creation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentText {
    pub agent_id: String,
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub r#final: Option<bool>,
}

/// A reasoning summary from the engine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentReasoning {
    pub agent_id: String,
    pub summary: String,
}

/// A native or helper tool call began. `display_name` is a human-readable
/// label for `tool`, set when the engine reports one; `tool` stays the
/// name to match on.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolStarted {
    pub agent_id: String,
    pub call_id: String,
    pub tool: String,
    pub args: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_name: Option<String>,
}

/// Streaming tool output, where available.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolOutput {
    pub call_id: String,
    pub chunk: String,
}

/// A tool call ended.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolFinished {
    pub call_id: String,
    pub ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// A tool call or a shell command was refused. `tool.denied` has no
/// ordering guarantee against the denied call's [`ToolStarted`] or
/// [`ToolFinished`], and for a call attributed to a native node either
/// of those may never arrive. `call_id` and `tool` are set for every
/// kind but `guard`, and `command` is set when the refused call is a
/// shell call. `reason` is human-readable and unstable: callers branch
/// on `kind`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolDenied {
    pub agent_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command: Option<String>,
    pub reason: String,
    pub kind: DenialKind,
}

/// What refused a call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DenialKind {
    /// The engine's configured permission mode or rule.
    Rule,
    /// The engine's own safety check.
    Safety,
    /// A ctx approval resolved as a deny: an operator deny, a lapsed
    /// window, or an unreachable harness.
    Approval,
    /// The ctx command guard refused a command inside a shell call; the
    /// call itself is not named.
    Guard,
}

/// A lifecycle report on engine-managed background work. Phases are
/// observational and best-effort, with no pairing, ordering, or
/// terminality guarantee: a finished may never arrive, and a terminal
/// status may ride an updated. `call_id` links to the spawning
/// [`ToolStarted`]; `status` is an engine-reported string.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskUpdate {
    pub agent_id: String,
    pub task_id: String,
    pub phase: TaskPhase,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<TaskUsage>,
}

/// Where a task's lifecycle stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskPhase {
    Started,
    Updated,
    Finished,
}

/// Engine-reported resource totals for one task.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskUsage {
    pub tokens: u64,
    pub tool_uses: u64,
    pub duration_ms: u64,
}

/// A registered callback tool was invoked; the caller must reply with a
/// `tool.result` request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCallback {
    pub call_id: String,
    pub tool: String,
    pub args: Value,
    pub agent_id: String,
}

/// An ask-first operation awaits an `approval.answer`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ApprovalRequested {
    pub approval_id: String,
    pub agent_id: String,
    pub op: String,
    pub args: Value,
}

/// An agent asked the user a form of one or more questions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuestionAsked {
    pub question_id: String,
    pub agent_id: String,
    /// The validated question array from the ask.
    pub questions: Vec<QuestionSpec>,
    /// The asking agent keeps working while the question is open, and
    /// the question holds neither the agent nor the session; absent on
    /// every other question.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub r#async: bool,
}

/// One question of a form: option questions carry `options` (with the
/// `multi`, `allow_other`, and `notes` switches), freeform questions
/// carry `freeform: true`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuestionSpec {
    /// The question's id, unique within the form; answers key on it.
    pub id: String,
    pub prompt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub options: Option<Vec<QuestionOption>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub freeform: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multi: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allow_other: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<bool>,
}

/// One selectable option of an option question.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuestionOption {
    /// The option's label, unique within the question; selections carry
    /// it verbatim.
    pub label: String,
    /// Plain explanatory text; renderers decide presentation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// A question's `ttl_s` lapsed unanswered; a later `question.answer`
/// returns `stale`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuestionExpired {
    pub question_id: String,
    pub agent_id: String,
}

/// A notification from an agent.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Notify {
    pub agent_id: String,
    pub level: String,
    pub message: String,
    /// Agent-chosen correlation id, carried through verbatim; renderers
    /// may coalesce successive notifies sharing one `(agent_id, id)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
}

/// A login flow needs something relayed to a human.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoginPrompt {
    pub login_id: String,
    pub engine: String,
    pub profile: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_code: Option<String>,
    pub instructions: String,
}

/// A login flow ended.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoginDone {
    pub login_id: String,
    pub ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// A bridge call asks the target client to run one operation. Rides the
/// envelope with `sid` = the bridge call id and per-call `seq` from 1,
/// delivered only to the target connection, never persisted.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BridgeRequest {
    /// The session the call originates from.
    pub session: String,
    pub agent_id: String,
    pub op: BridgeOp,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exec: Option<BridgeExec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub read: Option<BridgeRead>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub write: Option<BridgeWrite>,
}

/// The closed bridge operation set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BridgeOp {
    Exec,
    Read,
    Write,
}

/// An exec call's argv, run directly on the client with no shell.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BridgeExec {
    pub argv: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    /// The call's effective blocking window, in seconds.
    pub timeout_s: u64,
}

/// A read call's client-side file path.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BridgeRead {
    pub path: String,
}

/// A write call's client-side file path; the payload follows as
/// `bridge.data` events once the client allows.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BridgeWrite {
    pub path: String,
}

/// One payload chunk of a write call, server to client: base64, capped
/// at 256 KiB decoded.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BridgeChunk {
    pub data: String,
    pub eof: bool,
}

/// Tells the client to abandon the call and kill anything it started,
/// best-effort.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BridgeCancel {}

/// An agent's conversation ended.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentFinished {
    pub agent_id: String,
    pub status: AgentStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_cause: Option<StopCause>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

/// How an agent's conversation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AgentStatus {
    Completed,
    Failed,
    Killed,
    CapExceeded,
    Orphaned,
}

/// The root agent's final answer; `structured` is present when the session
/// set a result schema.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionResult {
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structured: Option<Value>,
}

/// Engine-reported usage for one turn; cost only where the engine reports it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Usage {
    pub agent_id: String,
    pub input_tokens: u64,
    /// The part of `input_tokens` served from a provider cache; `None`
    /// when the engine does not report it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_input_tokens: Option<u64>,
    pub output_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_usd: Option<f64>,
}

/// The turn's input-side token count, captured the instant the model
/// begins responding. A realtime readout for a live "input tokens"
/// figure, distinct from the end-of-turn [`Usage`] total: it carries the
/// summed input side (prompt plus cache read and creation) known at turn
/// start, and the output tokens produced so far (near zero at that point).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnUsage {
    pub agent_id: String,
    pub input_tokens: u64,
    pub output_tokens: u64,
}

/// A live context-occupancy snapshot for one agent, throttled by the
/// `context_budget` policy: emitted at turn end, at threshold crossings,
/// and mid-turn when occupancy moved at least 5% of the ceiling since the
/// last emission.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextUsage {
    pub agent_id: String,
    /// Tokens occupied in the model's context window, a snapshot of the
    /// whole conversation.
    pub tokens: u64,
    /// The agent's model context window, in tokens.
    pub window: u64,
    /// The agent's working ceiling, in tokens.
    pub ceiling: u64,
}

/// An engine+profile hit a rate limit.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RateLimited {
    /// The agent whose turn hit the limit.
    #[serde(default)]
    pub agent_id: String,
    pub engine: String,
    pub profile: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reset_at: Option<String>,
    /// When the scheduled retry fires, as RFC 3339 UTC; present exactly
    /// when `action` is `waiting`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry_at: Option<String>,
    /// The engine's own description of the limit.
    #[serde(default)]
    pub detail: String,
    pub action: RateLimitedAction,
}

/// What the rate-limit policy is doing about it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RateLimitedAction {
    Waiting,
    Failover,
    Failing,
}

/// One step of an engine crash/resume cycle; shared by the
/// `engine.retrying`, `engine.died`, and `engine.resumed` events.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineAttempt {
    pub agent_id: String,
    pub attempt: u32,
    pub detail: String,
    /// When ctx's scheduled retry fires, as RFC 3339 UTC. Set only on the
    /// `engine.retrying` of a capacity wait; an engine's own retry never
    /// carries it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry_at: Option<String>,
}

/// Two live agents wrote the same workspace path.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LockConflict {
    pub agent_id: String,
    pub path: String,
    pub holder_agent: String,
}

/// The event store failed; the session can make nothing further durable.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionBroken {
    pub reason: String,
}

/// A diagnostic line.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Log {
    pub level: String,
    pub message: String,
}
