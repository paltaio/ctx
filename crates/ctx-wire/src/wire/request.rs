//! Typed request payloads, session caps, and session policies.

use std::collections::BTreeMap;
use std::fmt;

use serde::de::{self, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;

use crate::carry::CarryOutput;
use crate::egress::EgressMode;
use crate::profiles::{AccountOwner, ProfileKind};

wire_enum! {
    /// Every request the protocol defines, keyed by its wire type.
    Request {
        "hello" => Hello(Hello),
        "session.create" => SessionCreate(Box<SessionCreate>),
        "session.fork" => SessionFork(SessionFork),
        "session.send" => SessionSend(SessionSend),
        "session.steer" => SessionSteer(SessionSteer),
        "session.run" => SessionRun(SessionRun),
        "session.interrupt" => SessionInterrupt(SessionInterrupt),
        "session.attach" => SessionAttach(SessionAttach),
        "session.detach" => SessionDetach(SessionDetach),
        "session.list" => SessionList(SessionList),
        "session.set_profile" => SessionSetProfile(SessionSetProfile),
        "session.kill" => SessionKill(SessionKill),
        "session.delete" => SessionDelete(SessionDelete),
        "question.answer" => QuestionAnswer(QuestionAnswer),
        "approval.answer" => ApprovalAnswer(ApprovalAnswer),
        "bridge.answer" => BridgeAnswer(BridgeAnswer),
        "bridge.data" => BridgeData(BridgeData),
        "bridge.result" => BridgeResult(BridgeResult),
        "login.input" => LoginInput(LoginInput),
        "login.cancel" => LoginCancel(LoginCancel),
        "tool.register" => ToolRegister(ToolRegister),
        "tool.result" => ToolResult(ToolResult),
        "engine.login" => EngineLogin(EngineLogin),
        "engine.logout" => EngineLogout(EngineLogout),
        "engine.status" => EngineStatus(EngineStatus),
        "engine.models" => EngineModels(EngineModels),
        "engine.usage" => EngineUsage(EngineUsage),
        "engine.health" => EngineHealth(EngineHealth),
        "profile.create" => ProfileCreate(ProfileCreate),
        "profile.set_env" => ProfileSetEnv(ProfileSetEnv),
        "profile.env" => ProfileEnv(ProfileEnv),
        "profile.list" => ProfileList(ProfileList),
        "profile.delete" => ProfileDelete(ProfileDelete),
        "kit.list" => KitList(KitList),
        "fs.list" => FsList(FsList),
        "fs.read" => FsRead(FsRead),
        "account.list" => AccountList(AccountList),
        "account.assign" => AccountAssign(AccountAssign),
        "account.login" => AccountLogin(AccountLogin),
        "key.create" => KeyCreate(KeyCreate),
        "key.list" => KeyList(KeyList),
        "key.revoke" => KeyRevoke(KeyRevoke),
        "image.build" => ImageBuild(ImageBuild),
        "image.fetch" => ImageFetch(ImageFetch),
        "image.status" => ImageStatus(ImageStatus),
        "shutdown" => Shutdown(Shutdown),
    }
}

/// Protocol negotiation; must be the first request on a connection.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Hello {
    pub proto: Vec<u32>,
    /// The API key token authenticating the connection. Required on the
    /// WS transport; on the unix-socket and stdio transports an absent
    /// key means host authority.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
    /// Capability strings advertised for the connection's life; unknown
    /// entries are ignored. `bridge` is the only defined capability.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub caps: Vec<String>,
}

/// Creates a sandboxed session and starts its root agent.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SessionCreate {
    pub engine: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// The root agent's engine-opaque reasoning effort; a `session.send`
    /// binds it as it binds the model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
    pub prompt: String,
    /// Profile name per engine the session may spawn onto.
    pub profiles: BTreeMap<String, String>,
    /// Per-run env for the session's engine turns. Keys reserved by any
    /// registered engine are refused at create; values persist in the
    /// session meta and never appear on a response.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub env: BTreeMap<String, String>,
    /// The kit the session uses; its manifest is resolved at create,
    /// an unknown name failing `not_found`, and the resolved snapshot
    /// rides the session meta.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kit: Option<String>,
    /// Host directory mounted at `/workspace` in place of the
    /// session-owned workspace. Must be an absolute path to an existing
    /// directory; it is never created.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workspace: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub caps: Option<Caps>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policies: Option<Policies>,
    /// Named agent definitions `ctx spawn --agent <name>` applies as
    /// spawn defaults, scoped to this session.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agents: Option<BTreeMap<String, AgentDefinition>>,
    /// Opt in to streaming text delta frames.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deltas: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result_schema: Option<Value>,
    /// Legacy allow entries, merged into the egress policy's allow list.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub egress_extra: Option<Vec<String>>,
    /// The session's egress policy; absent fields fall to the daemon
    /// `[egress]` defaults, and absent everywhere means allowlist mode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub egress: Option<EgressSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt_extra: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<Value>,
}

/// One named agent definition: the spawn defaults `ctx spawn --agent
/// <name>` applies. Inline spawn flags override field-by-field; fields
/// absent from both fall to engine defaults exactly as an undecorated
/// spawn's do.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentDefinition {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
    /// Seeds the spawned agent's turn cap; the tighter of it and the
    /// session's `max_turns_per_agent` binds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_turns: Option<u32>,
    /// Per-agent prologue text, appended after the session's own;
    /// delivery is engine-specific.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt_extra: Option<String>,
    /// Restricts the agent's native tools, named in the pinned engine's
    /// own vocabulary; requires `engine`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<String>>,
}

/// A session's egress policy on `session.create`. `mode` overrides the
/// daemon default; `allow` and `deny` union with the daemon `[egress]`
/// lists (and `allow` with the legacy `egress_extra` field).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EgressSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<EgressMode>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allow: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub deny: Vec<String>,
}

/// Creates a new session that continues from a conversation boundary of
/// an existing one. The parent is never interrupted or mutated; the
/// fork starts resting, its first turn driven by the first send.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionFork {
    /// The parent session.
    pub session: String,
    /// The fork point in the parent's log; the fork resolves to the
    /// nearest conversation boundary at or before it. Absent means the
    /// newest boundary at fork time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seq: Option<u64>,
    pub workspace: ForkWorkspace,
    /// Overrides the engine the fork starts on; absent inherits the
    /// resolved boundary's binding.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
    /// Overrides the model the fork starts on; absent inherits the
    /// resolved boundary's binding.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// The fork root's engine-opaque reasoning effort; absent means the
    /// engine default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
    /// Profile entries merged over the parent's profile map.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub profiles: BTreeMap<String, String>,
}

/// What a fork's workspace starts as.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ForkWorkspace {
    /// A new empty session-owned directory, plus whatever the inherited
    /// kit snapshot materializes.
    Fresh,
    /// A recursive clone of the parent's workspace as it exists at fork
    /// time.
    Copy,
}

/// Queues a user turn; the root agent unless `agent` names another. An
/// empty `text` queues no input: the request is an empty
/// [`SessionRun`] batch. Any of `model`, `effort`, `engine` binds the
/// queued input to one binding, resolved at accept against the tail
/// binding - the last bound entry in the agent's queue, else the agent's
/// current binding - and applied when the turn that drains the input
/// starts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionSend {
    pub session: String,
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent: Option<String>,
    /// The model the queued input runs on. Omitting it keeps the tail
    /// binding's model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// The engine-opaque reasoning effort the queued input runs on.
    /// Omitting it keeps the tail binding's effort, except with a change
    /// of the engine or the model, which resets it. A blank one resets it
    /// to the engine's default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
    /// The engine the queued input runs on, with the send's model, the
    /// agent's current model when it names the engine the agent runs
    /// now, else the engine's default. Naming the tail binding's engine
    /// is not a switch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
    /// After queueing, interrupt the agent's running turn or pending
    /// retry as `session.interrupt` would, so the queue drains once the
    /// interrupted turn settles. The reply then carries
    /// [`SessionSendOk`](super::SessionSendOk).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub restart: bool,
}

/// Delivers text into an agent mid-turn, best-effort; the root agent
/// unless `agent` names another. The response's `delivery` reports the
/// class achieved. Steer carries none of send's binding riders: no
/// model, effort, or engine fields.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionSteer {
    pub session: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent: Option<String>,
    pub text: String,
    /// When the steer is queued on an agent with a running turn or a
    /// pending retry, interrupt it as `session.interrupt` would. No
    /// effect on an injected steer or an idle agent.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub restart: bool,
}

/// Queues a batch of user turns for one agent, one queue entry per
/// message (empty messages skipped), and starts a turn on the queued
/// input when the agent is idle; an empty batch runs input already
/// queued, what an interrupted retry left there included. The binding
/// fields bind every entry the request queues, as on [`SessionSend`]; an
/// empty batch carrying one queues a binding entry, applied when it
/// reaches a drain. It starts no turn for input an interrupt left queued,
/// but can run other queued input: what a finished agent kept, or the
/// input of a wait the binding escapes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionRun {
    pub session: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent: Option<String>,
    pub messages: Vec<String>,
    /// The model the queued input runs on. Omitting it keeps the tail
    /// binding's model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// The engine-opaque reasoning effort the queued input runs on.
    /// Omitting it keeps the tail binding's effort, except with a change
    /// of the engine or the model, which resets it. A blank one resets it
    /// to the engine's default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
    /// The engine the queued input runs on, resolved as on
    /// [`SessionSend`]; one binding per accepted request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
    /// As on [`SessionSend`].
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub restart: bool,
}

/// Cancels a running turn while keeping the session, sandbox, and
/// conversation alive: a named agent's turn, or every agent's running
/// turn when `agent` is omitted. A target with no running turn is a
/// no-op.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionInterrupt {
    pub session: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent: Option<String>,
}

/// Replays persisted events with `seq > after_seq`, then streams live.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionAttach {
    pub session: String,
    pub after_seq: u64,
}

/// Stops streaming this session's events to the requesting connection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionDetach {
    pub session: String,
}

/// Lists sessions with state, including recoverable orphans.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionList {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filter: Option<Value>,
}

/// Switches the credential profile one of the session's engines runs
/// under; the change takes effect at the next turn boundary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionSetProfile {
    pub session: String,
    pub engine: String,
    pub profile: String,
}

/// Destroys the sandbox and marks the session killed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionKill {
    pub session: String,
}

/// Removes a finished session from the store.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionDelete {
    pub session: String,
}

/// Resolves an outstanding question form. `answers` is an object keyed
/// by question id, or a bare string when the form is a single freeform
/// question.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuestionAnswer {
    pub question_id: String,
    pub answers: Value,
}

/// Resolves an outstanding approval.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApprovalAnswer {
    pub approval_id: String,
    pub allow: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// The most decoded bytes one `bridge.data` chunk may carry, in either
/// direction.
pub const BRIDGE_CHUNK_MAX: usize = 262_144;

/// The client's policy verdict on a bridge call it was asked to serve.
/// Accepted only from the call's target connection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BridgeAnswer {
    /// The bridge call id the verdict answers.
    pub bridge: String,
    pub allow: bool,
    /// The client's reason for a denial.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// One output chunk of a bridge call, client to server: `stdout` or
/// `stderr` for exec, `data` for read. Base64, capped at
/// [`BRIDGE_CHUNK_MAX`] decoded bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BridgeData {
    pub bridge: String,
    pub stream: String,
    pub data: String,
    #[serde(default)]
    pub eof: bool,
}

/// Settles a bridge call: `exit` for exec, neither field for a clean
/// read or write, `error` for a client-side failure.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BridgeResult {
    pub bridge: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Feeds a code or token into a running login flow.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoginInput {
    pub login_id: String,
    pub value: String,
}

/// Cancels a running login flow; it tears down its sandbox and ends.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoginCancel {
    pub login_id: String,
}

/// Registers callback tools served by the requesting connection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolRegister {
    pub session: String,
    pub tools: Vec<ToolSpec>,
}

/// One callback tool registration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub json_schema: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ask_first: Option<bool>,
}

/// The harness core vocabulary: tool names callback registration rejects.
pub const RESERVED_TOOL_NAMES: [&str; 13] = [
    "ask_user",
    "notify",
    "spawn_agent",
    "send_agent",
    "list_agents",
    "stop_agent",
    "wait",
    "fetch",
    "set_result",
    "bash",
    "read",
    "write",
    "edit",
];

/// Answers a `tool.callback` event, matched by `call_id`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolResult {
    pub call_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Starts a login flow for an engine profile.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineLogin {
    pub engine: String,
    pub profile: String,
    pub method: String,
}

/// Discards a profile's credentials.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineLogout {
    pub engine: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
}

/// Reports a profile's authentication state without spending tokens.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineStatus {
    pub engine: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
}

/// Lists the models the engine's provider offers the profile's account.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineModels {
    pub engine: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
}

/// Reports an engine profile's usage.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineUsage {
    pub engine: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
}

/// Checks an engine end to end.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineHealth {
    pub engine: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
}

/// Creates an empty credential profile.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProfileCreate {
    pub engine: String,
    pub name: String,
    /// How the profile authenticates; absent means `oauth`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<ProfileKind>,
}

/// Replaces a profile's env map in full. Write-only: no response ever
/// echoes the values.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProfileSetEnv {
    pub engine: String,
    pub name: String,
    pub env: BTreeMap<String, String>,
}

/// Reports a profile's env key names, never values.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProfileEnv {
    pub engine: String,
    pub name: String,
}

/// Lists credential profiles, optionally for one engine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProfileList {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
}

/// Deletes one credential profile.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProfileDelete {
    pub engine: String,
    pub name: String,
}

/// Lists the kits under the state directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KitList {}

/// Lists one directory level of a session's workspace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FsList {
    pub session: String,
    /// Workspace-relative directory; absent means the workspace root.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
}

/// Reads one window of a workspace file's bytes; a download is repeated
/// windows until `eof`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FsRead {
    pub session: String,
    /// Workspace-relative file path.
    pub path: String,
    /// Byte offset the window starts at; absent means the start.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offset: Option<u64>,
    /// Window length in bytes, pre-encoding; absent means 262144, and
    /// values above 1048576 are clamped to it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub len: Option<u64>,
}

/// Lists accounts and profile bindings visible to the caller.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AccountList {}

/// Binds an account as a profile's account for one engine, last write
/// wins; a null or absent `account` clears the binding.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AccountAssign {
    pub profile: String,
    pub engine: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub account: Option<String>,
}

/// Starts a login flow that lands an account: in the caller's own
/// profile under the `accounts` scope, or under `owner` with `admin`
/// scope or host authority.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AccountLogin {
    pub engine: String,
    pub method: String,
    /// An existing account of the target owner to re-login; absent, a
    /// name is minted and returned.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub account: Option<String>,
    /// Who holds the landed account: `"pool"` (the default) or
    /// `{"profile": "<name>"}`. Admin-or-host-only; a scoped key's
    /// account always lands in its own profile.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner: Option<AccountOwner>,
}

/// Mints a scoped API key. The response carries the token once; no
/// later operation ever echoes it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyCreate {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub scopes: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
}

/// Lists key registry rows, revoked ones included.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyList {}

/// Revokes a key by id. Revoking an already-revoked key is an ok no-op.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyRevoke {
    pub key: String,
}

/// Builds or refreshes the environment image.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageBuild {}

/// Fetches engine binaries into the host cache: every configured engine
/// at its resolved pin by default, one engine (optionally at an explicit
/// version) when named. `version` requires `engine`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageFetch {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
}

/// Reports the environment image and the engine-binary cache.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageStatus {}

/// Gracefully stops the daemon.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Shutdown {}

/// Session resource caps, set at creation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Caps {
    #[serde(default = "default_max_depth")]
    pub max_depth: u32,
    #[serde(default = "default_max_live_agents")]
    pub max_live_agents: u32,
    #[serde(default = "default_max_total_spawns")]
    pub max_total_spawns: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_turns_per_agent: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_budget_usd: Option<f64>,
    #[serde(default = "default_max_result_retries")]
    pub max_result_retries: u32,
}

impl Default for Caps {
    fn default() -> Self {
        Self {
            max_depth: default_max_depth(),
            max_live_agents: default_max_live_agents(),
            max_total_spawns: default_max_total_spawns(),
            max_turns_per_agent: None,
            max_budget_usd: None,
            max_result_retries: default_max_result_retries(),
        }
    }
}

fn default_max_depth() -> u32 {
    3
}

fn default_max_live_agents() -> u32 {
    5
}

fn default_max_total_spawns() -> u32 {
    20
}

fn default_max_result_retries() -> u32 {
    3
}

/// Session policies, set at creation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Policies {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub question: Option<QuestionPolicy>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approval: Option<ApprovalPolicy>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rate_limit: Option<RateLimitPolicy>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_death: Option<EngineDeathPolicy>,
    /// Omit or set to `"off"` to disable the context budget. An empty
    /// object enables the default ceiling and escalation steps.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_budget: Option<ContextBudgetPolicy>,
    /// The fraction of the target model's usable window an engine-switch
    /// replay may consume.
    #[serde(default = "default_carry_budget")]
    pub carry_budget: f64,
    /// The command output an engine-switch carry includes. A create
    /// without it resolves `failed-tail` and stores that; a session stored
    /// without it carries none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub carry_output: Option<CarryOutput>,
    /// The wall-clock ceiling on one engine invocation, in seconds. A turn
    /// running past it is cut: with its answer complete it counts as
    /// completed, otherwise it goes through engine-death handling.
    #[serde(default = "default_turn_max_s")]
    pub turn_max_s: u64,
    /// The most seconds one agent may spend in rate-limit waits under the
    /// `wait` action between completed turns; once a wait no longer fits,
    /// the agent fails.
    #[serde(default = "default_rate_limit_wait_max_s")]
    pub rate_limit_wait_max_s: u64,
    /// How long a callback tool call may run before it fails, counted from
    /// invocation.
    #[serde(default = "default_tool_timeout_s")]
    pub tool_timeout_s: u64,
    /// The cap on a pending callback's remaining wait while its owning
    /// connection is gone.
    #[serde(default = "default_callback_grace_s")]
    pub callback_grace_s: u64,
    /// How long a client-bridge call may block its helper; absent means
    /// the default window.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bridge: Option<BridgePolicy>,
}

impl Default for Policies {
    fn default() -> Self {
        Self {
            question: None,
            approval: None,
            rate_limit: None,
            engine_death: None,
            context_budget: None,
            carry_budget: default_carry_budget(),
            carry_output: None,
            turn_max_s: default_turn_max_s(),
            rate_limit_wait_max_s: default_rate_limit_wait_max_s(),
            tool_timeout_s: default_tool_timeout_s(),
            callback_grace_s: default_callback_grace_s(),
            bridge: None,
        }
    }
}

/// The ceiling on one bridge call's blocking window, in seconds; the
/// helper's `--timeout` may shorten it, never exceed it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BridgePolicy {
    #[serde(default = "default_bridge_block_s")]
    pub block_s: u64,
}

impl Default for BridgePolicy {
    fn default() -> Self {
        Self {
            block_s: default_bridge_block_s(),
        }
    }
}

fn default_bridge_block_s() -> u64 {
    600
}

fn default_carry_budget() -> f64 {
    0.25
}

fn default_turn_max_s() -> u64 {
    3600
}

fn default_rate_limit_wait_max_s() -> u64 {
    691_200
}

fn default_tool_timeout_s() -> u64 {
    120
}

fn default_callback_grace_s() -> u64 {
    60
}

/// How long a question blocks its helper before detaching, and an
/// optional wall-clock bound on the whole wait.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuestionPolicy {
    #[serde(default = "default_block_s")]
    pub block_s: u64,
    /// A wall-clock ceiling on the whole wait, counted from the ask,
    /// spanning the blocking window and the detached wait alike. Absent,
    /// the question waits forever; expiry resolves it unanswered.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttl_s: Option<u64>,
}

impl Default for QuestionPolicy {
    fn default() -> Self {
        Self {
            block_s: default_block_s(),
            ttl_s: None,
        }
    }
}

/// How long an approval blocks, what happens when the window lapses, and
/// which helper operations require one.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApprovalPolicy {
    #[serde(default = "default_block_s")]
    pub block_s: u64,
    #[serde(default = "default_approval_timeout")]
    pub on_timeout: ApprovalTimeout,
    /// A wall-clock ceiling on the whole wait, counted from the request,
    /// valid only under `on_timeout: wait`. Absent, `wait` holds the
    /// request open with no further clock; when it lapses the approval
    /// resolves as the standard timeout deny.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deny_after_s: Option<u64>,
    /// Per-operation approval mode; an operation absent from the map is
    /// auto.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub ops: BTreeMap<String, ApprovalMode>,
}

impl Default for ApprovalPolicy {
    fn default() -> Self {
        Self {
            block_s: default_block_s(),
            on_timeout: default_approval_timeout(),
            deny_after_s: None,
            ops: BTreeMap::new(),
        }
    }
}

fn default_block_s() -> u64 {
    120
}

fn default_approval_timeout() -> ApprovalTimeout {
    ApprovalTimeout::Deny
}

/// Disposition of an approval whose blocking window lapsed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ApprovalTimeout {
    Deny,
    Wait,
}

/// Whether a helper operation runs unattended or asks first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ApprovalMode {
    Auto,
    Ask,
}

/// Reaction to a rate limit: one action for all engines, or one per engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RateLimitPolicy {
    All(RateLimitAction),
    PerEngine(BTreeMap<String, RateLimitAction>),
}

impl Serialize for RateLimitPolicy {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::All(action) => action.serialize(serializer),
            Self::PerEngine(map) => map.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for RateLimitPolicy {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct PolicyVisitor;

        impl<'de> Visitor<'de> for PolicyVisitor {
            type Value = RateLimitPolicy;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a rate-limit action string or a map of engine to action")
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                parse_action(v).map(RateLimitPolicy::All)
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut actions = BTreeMap::new();
                while let Some((engine, action)) = map.next_entry::<String, RateLimitAction>()? {
                    actions.insert(engine, action);
                }
                Ok(RateLimitPolicy::PerEngine(actions))
            }
        }

        deserializer.deserialize_any(PolicyVisitor)
    }
}

/// One rate-limit reaction; `Failover` names a profile of the limited engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RateLimitAction {
    Wait,
    Failover(String),
    Fail,
}

impl Serialize for RateLimitAction {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Wait => serializer.serialize_str("wait"),
            Self::Fail => serializer.serialize_str("fail"),
            Self::Failover(profile) => serializer.collect_str(&format_args!("failover:{profile}")),
        }
    }
}

impl<'de> Deserialize<'de> for RateLimitAction {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ActionVisitor;

        impl Visitor<'_> for ActionVisitor {
            type Value = RateLimitAction;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("\"wait\", \"fail\", or \"failover:<profile>\"")
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                parse_action(v)
            }
        }

        deserializer.deserialize_str(ActionVisitor)
    }
}

fn parse_action<E: de::Error>(s: &str) -> Result<RateLimitAction, E> {
    match s {
        "wait" => Ok(RateLimitAction::Wait),
        "fail" => Ok(RateLimitAction::Fail),
        _ => match s.strip_prefix("failover:") {
            Some(profile) if !profile.is_empty() => {
                Ok(RateLimitAction::Failover(profile.to_owned()))
            }
            _ => Err(E::invalid_value(
                de::Unexpected::Str(s),
                &"\"wait\", \"fail\", or \"failover:<profile>\"",
            )),
        },
    }
}

/// The `context_budget` policy: a working ceiling and escalation ladder
/// per agent, or the string `"off"` to disable it.
#[derive(Debug, Clone, PartialEq)]
pub enum ContextBudgetPolicy {
    Off,
    On(ContextBudget),
}

impl Serialize for ContextBudgetPolicy {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Off => serializer.serialize_str("off"),
            Self::On(budget) => budget.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for ContextBudgetPolicy {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct PolicyVisitor;

        impl<'de> Visitor<'de> for PolicyVisitor {
            type Value = ContextBudgetPolicy;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("\"off\" or a {ceiling, steps, kill_at} map")
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                if v == "off" {
                    Ok(ContextBudgetPolicy::Off)
                } else {
                    Err(E::invalid_value(
                        de::Unexpected::Str(v),
                        &"\"off\" or a {ceiling, steps, kill_at} map",
                    ))
                }
            }

            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
                ContextBudget::deserialize(de::value::MapAccessDeserializer::new(map))
                    .map(ContextBudgetPolicy::On)
            }
        }

        deserializer.deserialize_any(PolicyVisitor)
    }
}

/// A working ceiling and escalation ladder. `ceiling` is a fraction of
/// the agent's model context window, giving that agent's ceiling C; step
/// `at` fractions and `kill_at` are fractions of C.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContextBudget {
    #[serde(default = "default_ceiling")]
    pub ceiling: f64,
    #[serde(default = "default_steps")]
    pub steps: Vec<ContextStep>,
    #[serde(default = "default_kill_at")]
    pub kill_at: f64,
}

impl Default for ContextBudget {
    fn default() -> Self {
        Self {
            ceiling: default_ceiling(),
            steps: default_steps(),
            kill_at: default_kill_at(),
        }
    }
}

impl ContextBudget {
    /// Checks the shape rules: `0 < ceiling <= 1`, steps strictly
    /// increasing, every `at` in `(0, kill_at)`, `kill_at > 0`.
    ///
    /// # Errors
    ///
    /// Returns the violation as a readable message.
    pub fn validate(&self) -> Result<(), String> {
        if !(self.ceiling > 0.0 && self.ceiling <= 1.0) {
            return Err(format!(
                "context_budget ceiling must be in (0, 1], got {}",
                self.ceiling
            ));
        }
        // NaN fails every comparison, so it needs its own rejection.
        if self.kill_at.is_nan() || self.kill_at <= 0.0 {
            return Err(format!(
                "context_budget kill_at must be positive, got {}",
                self.kill_at
            ));
        }
        let mut previous = 0.0;
        for step in &self.steps {
            if step.at.is_nan() || step.at <= previous {
                return Err(format!(
                    "context_budget steps must be strictly increasing and positive, got {} after {previous}",
                    step.at
                ));
            }
            if step.at >= self.kill_at {
                return Err(format!(
                    "context_budget step at {} must be below kill_at {}",
                    step.at, self.kill_at
                ));
            }
            previous = step.at;
        }
        Ok(())
    }
}

/// One escalation step: its message is injected into the agent once when
/// occupancy crosses `at`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContextStep {
    pub at: f64,
    pub message: String,
}

fn default_ceiling() -> f64 {
    0.5
}

fn default_kill_at() -> f64 {
    1.02
}

fn default_steps() -> Vec<ContextStep> {
    vec![
        ContextStep {
            at: 0.85,
            message: "Start wrapping up: no new subtasks; bring current work to a stopping \
                      point you can record."
                .to_owned(),
        },
        ContextStep {
            at: 0.925,
            message: "Finish only the current step, then record where things stand and what \
                      remains in the workspace."
                .to_owned(),
        },
        ContextStep {
            at: 0.975,
            message: "Stop now: record state and remaining work in the workspace, and do not \
                      mark the task complete."
                .to_owned(),
        },
    ]
}

/// How many automatic resume attempts a dead engine process gets.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineDeathPolicy {
    #[serde(default = "default_resume_attempts")]
    pub resume_attempts: u32,
}

impl Default for EngineDeathPolicy {
    fn default() -> Self {
        Self {
            resume_attempts: default_resume_attempts(),
        }
    }
}

fn default_resume_attempts() -> u32 {
    2
}
