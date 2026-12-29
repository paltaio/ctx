//! The engine seam: the trait an agent CLI is driven through, and the
//! types one turn is described and normalized with.
//!
//! Adapters translate between an engine's native CLI and the normalized
//! event vocabulary; the session manager owns processes, retries,
//! approvals, caps, and locks.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::future::Future;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::pin::{Pin, pin};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio::time::{Instant, timeout};
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;

use ctx_image::cache::BinaryCache;
use ctx_sandbox::proxy::EgressProxy;
use ctx_sandbox::{
    BindMount, ExecChunk, MountMode, Purpose, SandboxDriver, SandboxError, SandboxId, SandboxSpec,
    grant_to_sandbox_user, remove_disposable,
};
use ctx_wire::egress::EgressPolicy;
use ctx_wire::kits::ResolvedKit;
use ctx_wire::profiles::ProfileKind;
use ctx_wire::wire::{CarryDelivery, Event, Log, QuestionSpec, TaskUpdate, error_chain};

pub use ctx_sandbox::{ExecSpec, Sandbox};
pub use ctx_wire::wire::StopCause;

/// The engine ids ctx ships adapters for. Kit manifests validate their
/// skill `engines` lists against the union of this set and the
/// deployment's registered engines: the union admits embedder-registered
/// custom engines, and including the shipped set keeps a kit naming
/// every shipped engine valid under a deployment that registers fewer.
pub const KNOWN_ENGINE_IDS: &[&str] =
    &["claude", "codex", "opencode", "grok", "antigravity", "fake"];

/// Names one engine adapter.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct EngineId(String);

impl EngineId {
    /// Wraps an engine name.
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// The engine name as a string.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for EngineId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// A failure in an engine management operation.
#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error("engine does not support {op}")]
    Unsupported { op: String },
    #[error("engine operation failed: {message}")]
    Failed { message: String },
}

/// One agent CLI behind the normalized session API.
#[async_trait]
pub trait Engine: Send + Sync {
    /// The engine this adapter drives.
    fn id(&self) -> EngineId;

    /// The oldest engine version the adapter runs, as dot-separated
    /// numbers. A session pinned to an older one can still be read,
    /// forked, killed, and deleted, but starts no turn. `None`, the
    /// default, runs every version.
    fn min_version(&self) -> Option<&'static str> {
        None
    }

    /// The best steer delivery class the adapter can achieve per target
    /// kind, not a per-call guarantee. The default advertises neither
    /// kind: steers of the engine's ctx-driven agents degrade to the
    /// send queue, and steers of its native nodes are unsupported.
    fn steer_advert(&self) -> SteerAdvert {
        SteerAdvert::default()
    }

    /// The steer delivery classes reachable on one specific turn,
    /// recorded as the turn starts and consulted for every mid-turn
    /// steer of it. Engines whose steer channel exists only on some
    /// turns override this so steers of the others degrade honestly;
    /// the default is the static advertisement.
    fn turn_steer(&self, t: &TurnSpec) -> SteerAdvert {
        let _ = t;
        self.steer_advert()
    }

    /// The provider endpoints this engine's CLI must reach. A session's
    /// egress policy admits those of every engine the session can run.
    fn provider_domains(&self) -> Vec<String>;

    /// Builds the exec for one turn: a fresh conversation when the spec
    /// carries no engine session, a resume of that session when it does.
    fn turn_command(&self, t: &TurnSpec) -> ExecSpec;

    /// The files this turn's exec needs on disk before it starts, named
    /// relative to the session's engine-state dir, content included.
    /// Consulted for every turn built through [`Engine::turn_command`]:
    /// the session manager materializes each file host-side before the
    /// process spawns, and a failed write fails the turn without
    /// spawning it. The default declares none, for engines whose execs
    /// read nothing per turn.
    fn turn_files(&self, t: &TurnSpec) -> Vec<SessionFile> {
        let _ = t;
        Vec::new()
    }

    /// A fresh parser for one turn's output stream.
    fn parser(&self) -> Box<dyn TurnParser>;

    /// A fresh parser for one turn, built with the turn's spec. Engines
    /// override this to bind per-turn state the spec carries to the
    /// parser, such as a driven control surface's protocol state or the
    /// usage baseline a cumulative report is diffed against; the default
    /// is the plain stream parser.
    fn turn_parser(&self, t: &TurnSpec) -> Box<dyn TurnParser> {
        let _ = t;
        self.parser()
    }

    /// The model's context window in tokens, when the engine derives it
    /// statically from the model name. `None` means no window is known
    /// up front; unless the engine reports one at runtime
    /// ([`Engine::runtime_window`]), no context-budget ladder arms for
    /// the agent.
    fn context_window(&self, model: &str) -> Option<u64> {
        let _ = model;
        None
    }

    /// Whether the engine reports the model context window on the turn
    /// stream at runtime ([`TurnParser::context_window`]) instead of
    /// deriving it from the model name. For such an engine the
    /// context-budget ladder arms unscaled and scales its thresholds on
    /// the stream's first report.
    fn runtime_window(&self) -> bool {
        false
    }

    /// The usable input window for `model` in tokens: the input budget
    /// the engine actually exposes at runtime, not the nominal window,
    /// consulted to size an engine-switch replay before the first
    /// post-switch turn. Best-effort: `None` means the window is
    /// unknowable right now, and discovery never fails the caller. The
    /// default returns [`Engine::context_window`], for engines whose
    /// nominal window is the usable one.
    async fn usable_window(&self, model: &str, p: &Profile) -> Option<u64> {
        let _ = p;
        self.context_window(model)
    }

    /// The engine's cap on the text of a single input, when its CLI
    /// rejects or cuts a larger one regardless of token counts. The
    /// session manager refuses or cuts text above it and sizes a carry
    /// under it; `None` means no per-input cap.
    fn input_cap(&self) -> Option<InputCap> {
        None
    }

    /// Whether the prompt of a turn that starts a fresh conversation
    /// opens with the definition's
    /// [`system_prompt_extra`](TurnSpec::system_prompt_extra) and a blank
    /// line. The session manager then keeps that much of
    /// [`Engine::input_cap`] free in every input of the agent.
    fn extra_in_prompt(&self) -> bool {
        false
    }

    /// The per-call shell ceiling, in seconds, the adapter attests it
    /// aligns for a session whose policy sets `tool_timeout_s`: the
    /// prologue renders the numeric per-call timeout from this report
    /// alone. An adapter attests `tool_timeout_s` only where its knob
    /// is verified to bind per exec at the pinned CLI, the engine's
    /// observed native ceiling where no working knob exists, and `None`
    /// when it can attest neither; the prologue then states that no
    /// kill timer is imposed and the session's turn time limit is the
    /// only bound.
    fn shell_ceiling_s(&self, tool_timeout_s: u64) -> Option<u64> {
        let _ = tool_timeout_s;
        None
    }

    /// Whether the engine reports per-turn cost
    /// ([`TurnUsage::cost_usd`]). `max_budget_usd` meters reported cost
    /// only, so the cap binds agents of declaring engines alone, and
    /// the prologue's budget notice renders only for them; the default
    /// declares no cost reporting.
    fn reports_cost(&self) -> bool {
        false
    }

    /// Whether the experimental command guard is verified on this
    /// engine: its shell tool, as the engine spawns it, resolves `rm`
    /// through the exec `PATH` to the guard. `dangerous_commands =
    /// "guard"` is accepted only for a declaring engine.
    fn guard_verified(&self) -> bool {
        false
    }

    /// Whether the ask mode is verified on this engine: under
    /// [`TurnSpec::native_ask`] the engine's own shell-command asks reach
    /// the [`PermissionHook`] its settings file registers, and the hook's
    /// answer decides the call. `dangerous_commands = "ask"` is accepted
    /// only for a declaring engine.
    fn ask_verified(&self) -> bool {
        false
    }

    /// The env keys the adapter's own env construction sets on every
    /// exec, unioned with [`CORE_RESERVED_ENV_KEYS`] into the engine's
    /// contribution to the reserved set ([`reserved_env_union`]).
    fn reserved_env_keys(&self) -> Vec<String>;

    /// The env keys that can carry the engine's auth on an env-kind
    /// profile, in declaration order; any one present non-empty
    /// authenticates the profile. Empty for an engine without env
    /// auth.
    fn required_auth_keys(&self) -> &'static [&'static str] {
        &[]
    }

    /// The env keys naming the engine's provider base URL, whose
    /// values admit their host into the session's egress allow set.
    fn base_url_keys(&self) -> &'static [&'static str] {
        &[]
    }

    /// The profile kinds the engine's auth supports; `profile.create`
    /// validates the requested or defaulted kind against this
    /// declaration and refuses the rest as invalid. The default admits
    /// both kinds.
    fn supported_profile_kinds(&self) -> &'static [ProfileKind] {
        &[ProfileKind::Oauth, ProfileKind::Env]
    }

    /// The per-agent files a context-budget ladder needs in the session
    /// run dir, for engines steered mid-turn through them. `None` means
    /// the engine has no mid-turn channel and escalation messages queue
    /// as turn-boundary injections. A `hook` is the agent's held ask
    /// mode, which the settings file must register beside the ladder's
    /// own hook.
    fn steer_files(&self, agent: &str, hook: Option<PermissionHook>) -> Option<SteerFiles> {
        let _ = (agent, hook);
        None
    }

    /// The agent's engine-settings file, carrying the adapter's
    /// engine-native settings surface alone. It covers execs with no
    /// landed steer settings file: when [`Engine::steer_files`] yields
    /// files and they land, that file must carry the settings surface
    /// itself (the adapter's merge responsibility), so at most one
    /// settings file exists per agent. A `hook` is the agent's held ask
    /// mode, which the file registers beside the surface. `None` for an
    /// engine or deployment whose surface is empty and that holds no
    /// hook, whose execs then carry no settings flag.
    fn settings_file(&self, agent: &str, hook: Option<PermissionHook>) -> Option<SettingsFile> {
        let _ = (agent, hook);
        None
    }

    /// The engine's per-invocation tool-restriction surface: the
    /// standard allowlist a definition `tools` list narrows within, and
    /// the containment entries that are never grantable. `None` for an
    /// engine with no restriction mechanism; a definition `tools` list
    /// never reaches such an adapter, its spawn failing first.
    fn tool_surface(&self) -> Option<ToolSurface> {
        None
    }

    /// The entries of the engine's home that are session state. The
    /// profile, which is that home, holds a symlink for each, and every
    /// new session's engine-state dir holds the target. Whatever the
    /// engine writes elsewhere in its home stays in the profile, shared
    /// by every session on it. The default declares none.
    fn shadow_entries(&self) -> &'static [ShadowEntry] {
        &[]
    }

    /// The session-owned files an engine reads from its home, authored
    /// into the session's engine-state dir before the engine's first
    /// turn; the profile's shadow-home symlinks surface them under the
    /// engine's home inside the sandbox. A session's kit rides in so
    /// the adapter can fold the kit's servers into its native config,
    /// and the profile-auth selection so an engine whose auth or
    /// endpoint routing lives in config can author it. Empty for an
    /// engine that carries everything on the turn exec.
    fn session_files(
        &self,
        prologue: Option<&str>,
        kit: Option<&ResolvedKit>,
        auth: &ProfileAuth,
    ) -> Vec<SessionFile> {
        let _ = (prologue, kit, auth);
        Vec::new()
    }

    /// The directory under the engine-state dir where the named kit's
    /// skill directories materialize, beside whatever the engine keeps
    /// there itself; `None` for an engine without a native skills
    /// surface.
    fn kit_skills_dir(&self, kit_name: &str) -> Option<String> {
        let _ = kit_name;
        None
    }

    /// Resolves, at turn settle, the native transcript currently
    /// backing `native_id`, as a path relative to `state_dir` (the
    /// session's engine-state dir). The caller treats the path as an
    /// opaque value; only the adapter knows the engine's file naming.
    /// `None` means no native fork support.
    fn fork_transcript(&self, state_dir: &Path, native_id: &str) -> Option<PathBuf> {
        let _ = (state_dir, native_id);
        None
    }

    /// Plants a verified transcript prefix into a fork's engine-state
    /// dir; returns the native id the fork resumes (the preserved id,
    /// or a remapped one where the engine demands it).
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::Unsupported`] for an engine without
    /// native fork support, and an error when the prefix cannot be
    /// planted.
    fn plant_fork(&self, prefix: &ForkPrefix, dst_state_dir: &Path) -> Result<String, EngineError> {
        let _ = (prefix, dst_state_dir);
        Err(unsupported("fork planting"))
    }

    /// Starts a login flow for a profile.
    ///
    /// This call only validates and prepares; the returned flow's task
    /// runs the interaction, and the caller spawns it. The task emits
    /// prompts through `l.events`, reads pasted values from `l.input`,
    /// and must react to `l.cancel` by tearing down whatever it holds
    /// (sandboxes included) and returning promptly.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::Unsupported`] when the engine or method
    /// has no login flow, and an error when the flow cannot start.
    async fn login(&self, l: LoginCtx<'_>) -> Result<LoginFlow, EngineError>;

    /// Reports a profile's authentication state without spending tokens.
    ///
    /// # Errors
    ///
    /// Returns an error when the profile cannot be inspected.
    async fn auth_status(&self, p: &Profile) -> Result<AuthStatus, EngineError>;

    /// Reads the profile's account identity from credential artifacts
    /// already in the profile dir. Best-effort and read-only: absent or
    /// unreadable artifacts yield an empty [`AccountInfo`], and no login
    /// or auth path depends on it.
    async fn account(&self, p: &Profile) -> AccountInfo;

    /// Lists the models the engine's provider offers the profile's
    /// account.
    ///
    /// # Errors
    ///
    /// Returns an error when the engine cannot be queried.
    async fn models(&self, p: &Profile) -> Result<Vec<ModelInfo>, EngineError>;

    /// Lists the models an env-kind profile can use. `env` is the
    /// profile's env map, which holds its auth key. The default has no
    /// such listing.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::Unsupported`] when the engine lists models
    /// for a login only, and an error when it cannot be queried.
    async fn env_models(
        &self,
        p: &Profile,
        env: &BTreeMap<String, String>,
    ) -> Result<Vec<ModelInfo>, EngineError> {
        let _ = (p, env);
        Err(unsupported("model listing on an env profile"))
    }

    /// Reports a profile's account usage.
    ///
    /// # Errors
    ///
    /// Returns an error when the engine cannot be queried.
    async fn usage(&self, p: &Profile) -> Result<UsageInfo, EngineError>;

    /// Removes a profile's credential artifacts, leaving the rest of
    /// the profile intact. Idempotent: a profile with no credentials,
    /// or no directory at all, is an ok no-op. Removal is local only;
    /// the provider token is not revoked.
    ///
    /// # Errors
    ///
    /// Returns an error when a credential artifact cannot be removed.
    async fn logout(&self, p: &Profile) -> Result<(), EngineError>;

    /// Checks the engine end to end against a sandbox.
    ///
    /// # Errors
    ///
    /// Returns an error when the check itself cannot run; a completed
    /// check that found problems reports them in the [`HealthReport`].
    async fn health(&self, s: &dyn Sandbox) -> Result<HealthReport, EngineError>;
}

/// The engine's pin and the adapter's [`Engine::min_version`], when that
/// pin is not supported. A missing pin reads as `unknown`, which no minimum
/// supports.
pub fn outdated_pin<'a>(
    engine: &dyn Engine,
    pins: &'a BTreeMap<String, String>,
) -> Option<(&'a str, &'static str)> {
    let min = engine.min_version()?;
    let version = pins
        .get(engine.id().as_str())
        .map_or("unknown", String::as_str);
    (!supports_version(min, version)).then_some((version, min))
}

/// Whether `version` is `min` or later, both read as dot-separated
/// numbers; a part one of them lacks counts as zero. A version with any
/// other part, such as `2.0.0-rc1`, is not supported.
fn supports_version(min: &str, version: &str) -> bool {
    let (min, version) = (version_numbers(min), version_numbers(version));
    min.is_some() && version >= min
}

fn version_numbers(version: &str) -> Option<Vec<u64>> {
    let number = |part: &str| {
        // `parse` takes a leading `+`.
        let digits = part.bytes().all(|b| b.is_ascii_digit());
        digits.then(|| part.parse().ok()).flatten()
    };
    let mut numbers = version
        .split('.')
        .map(number)
        .collect::<Option<Vec<u64>>>()?;
    while numbers.last() == Some(&0) {
        numbers.pop();
    }
    Some(numbers)
}

/// One engine's steer advertisement: the best delivery class the
/// adapter can achieve per target kind. `None` means the adapter has
/// no steer channel for that kind.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SteerAdvert {
    /// The engine's ctx-driven agents.
    pub main: Option<SteerClass>,
    /// The engine's native nodes.
    pub native: Option<SteerClass>,
}

/// The most text an engine takes in one input, in the unit its CLI counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputCap {
    /// Unicode scalar values.
    Chars(u64),
    /// Bytes of UTF-8.
    Bytes(u64),
}

impl InputCap {
    /// The figure of the cap.
    pub fn limit(self) -> u64 {
        match self {
            Self::Chars(limit) | Self::Bytes(limit) => limit,
        }
    }

    /// The name of the unit, in the plural.
    pub fn unit(self) -> &'static str {
        match self {
            Self::Chars(_) => "characters",
            Self::Bytes(_) => "bytes",
        }
    }

    /// The size of a text in the cap's unit.
    pub fn measure(self, text: &str) -> u64 {
        let size = match self {
            Self::Chars(_) => text.chars().count(),
            Self::Bytes(_) => text.len(),
        };
        u64::try_from(size).unwrap_or(u64::MAX)
    }

    /// Whether a text is within the cap.
    pub fn holds(self, text: &str) -> bool {
        self.measure(text) <= self.limit()
    }

    /// The cap that is left once `used` units of it are taken.
    #[must_use]
    pub fn less(self, used: u64) -> Self {
        match self {
            Self::Chars(limit) => Self::Chars(limit.saturating_sub(used)),
            Self::Bytes(limit) => Self::Bytes(limit.saturating_sub(used)),
        }
    }

    /// The longest start of a text the cap holds, whole characters only.
    pub fn head(self, text: &str) -> &str {
        let limit = usize::try_from(self.limit()).unwrap_or(usize::MAX);
        let end = match self {
            Self::Chars(_) => text.char_indices().nth(limit).map(|(at, _)| at),
            Self::Bytes(_) => Some(text.floor_char_boundary(limit)),
        };
        &text[..end.unwrap_or(text.len())]
    }
}

/// A steer delivery class, in engine-layer vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SteerClass {
    /// The text joins the target's current turn.
    Injected,
    /// The text runs at the target's next turn boundary.
    Queued,
    /// The text is handed to the target's parent to forward.
    Relayed,
}

/// What one turn needs from an adapter.
#[derive(Debug, Clone, PartialEq)]
pub struct TurnSpec {
    /// The engine-native session to resume; a first turn has none.
    pub engine_session: Option<String>,
    /// The session agent id (`a<n>`) the turn runs for, set at turn
    /// build; adapters with per-agent turn files derive their names
    /// from it.
    pub agent: String,
    /// The prompt or follow-up going in: on a turn owing a carry, the
    /// session-composed carry text, the batch separator, and the send
    /// text.
    pub prompt: String,
    pub model: String,
    /// The engine's reasoning-effort knob, where it has one.
    pub effort: Option<String>,
    /// The agent's remaining turn allowance, when capped.
    pub max_turns: Option<u32>,
    /// The agent's remaining budget allowance in USD, when capped.
    pub max_budget_usd: Option<f64>,
    /// The session's uniform per-call ceiling in seconds; adapters with
    /// a shell-timeout knob export it into the exec env.
    pub tool_timeout_s: u64,
    /// The harness prologue, appended to the engine's system-prompt
    /// surface.
    pub prologue: Option<String>,
    /// The agent's per-definition prologue extra, delivered after the
    /// prologue on the adapter's own surface: claude appends it to the
    /// system-prompt block on every exec, codex prepends it to the
    /// prompt of any turn that starts a fresh thread.
    pub system_prompt_extra: Option<String>,
    /// The agent definition's native-tool restriction, in the engine's
    /// own vocabulary; only set for engines with a tool-restriction
    /// mechanism ([`Engine::tool_surface`]).
    pub tools: Option<Vec<String>>,
    /// The in-container path of the agent's per-agent settings file:
    /// the merged steer-and-surface file while a ladder's steer file
    /// landed, the standalone engine-settings file otherwise, and
    /// `None` when neither is authored.
    pub settings: Option<String>,
    /// The session's kit snapshot, for engines whose kit surface rides
    /// the turn exec instead of authored config alone; `None` for a
    /// kit-less session.
    pub kit: Option<ResolvedKit>,
    /// Whether a context-budget ladder watches this turn. Engines with a
    /// driven control surface run watched turns under it, so escalation
    /// steps and the kill backstop reach the turn mid-flight.
    pub watched: bool,
    /// The engine-switch carry this turn owes, already composed into
    /// `prompt`; `None` when it owes none. A parser that reports the
    /// carry's delivery itself ([`TurnParser::reports_carry`]) reads it;
    /// an engine whose carry delivery is locked to one prompt channel
    /// branches on its presence.
    pub carry: Option<TurnCarry>,
    /// The engine-reported session-cumulative totals at the end of the
    /// previous settled turn of `engine_session`, as the adapter
    /// returned them in [`TurnOutcome::reported_totals`]. `None` on a
    /// fresh conversation, for engines that report per-turn usage, and
    /// when no baseline is stored for this exact session id.
    pub usage_baseline: Option<TurnUsage>,
    /// Whether the agent holds the ask mode (`dangerous_commands =
    /// "ask"`): the exec lets the engine's own command asks reach the
    /// [`PermissionHook`] in the agent's settings file instead of
    /// denying them.
    pub native_ask: bool,
    /// The provider base URL the profile or session env sets under one of
    /// [`Engine::base_url_keys`], for an engine that takes it from its
    /// config and not from the env. The key reaches the exec env in any
    /// case.
    pub base_url: Option<String>,
}

/// The permission hook an agent's settings file registers under
/// `dangerous_commands = "ask"`: the engine's shell-command asks run
/// `ctx-shim permission`, which raises a `native_tool` approval and
/// prints the answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PermissionHook {
    /// The hook's timeout in seconds, longer than the approval window so
    /// the shim always answers before the engine gives up on it.
    pub timeout_s: u64,
}

/// The two halves of a carrying turn's prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnCarry {
    /// The rendered carry, markers and preamble included; the prompt's
    /// prefix.
    pub text: String,
    /// The send text alone; the prompt's suffix after the separator.
    pub send: String,
}

/// A verified native-transcript prefix, staged for
/// [`Engine::plant_fork`]: the exact bytes a fork's conversation
/// continues from, with the identifiers the engine needs to lay them
/// out in its own file naming.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForkPrefix {
    /// The engine-native id of the conversation the prefix belongs to.
    pub native_id: String,
    /// The transcript's path relative to the engine-state dir it was
    /// read from, as [`Engine::fork_transcript`] resolved it.
    pub path: PathBuf,
    /// The verified prefix bytes.
    pub bytes: Vec<u8>,
}

/// The per-agent context-steering files an engine is driven through,
/// named relative to the session run dir (mounted at `/ctx/sock`). ctx
/// authors them before the agent's first turn: the settings file
/// registers the engine's delivery hook (0644), the state file carries
/// the pending escalation as host-written `{"step", "message"}` JSON
/// (0644), and the ack file records the delivered step, pre-created as
/// `{"step": 0}` and sandbox-writable (0666).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SteerFiles {
    pub settings_name: String,
    /// The settings content: the delivery hook, merged with the
    /// engine's settings surface and the agent's permission hook when
    /// the adapter carries them.
    pub settings: String,
    pub state_name: String,
    pub ack_name: String,
    /// The settings file's in-container path, passed on every exec via
    /// [`TurnSpec::settings`].
    pub settings_container: String,
}

/// A per-agent engine-settings file, named relative to the session run
/// dir (mounted at `/ctx/sock`): host-authored at mode 0644 before the
/// agent's next exec, read-only from inside.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SettingsFile {
    pub name: String,
    pub content: String,
    /// The file's in-container path, passed on every exec via
    /// [`TurnSpec::settings`].
    pub container: String,
}

/// An engine's per-invocation tool-restriction surface, ctx's own
/// constants rather than a live query, so pin bumps cannot invalidate
/// stored sessions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ToolSurface {
    /// The standard allowlist an undecorated exec grants; a definition
    /// `tools` list narrows within it.
    pub standard: &'static [&'static str],
    /// The containment disallow entries, always applied and never
    /// grantable.
    pub containment: &'static [&'static str],
}

/// Whether a shadow entry is a directory or a file under the engine home.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShadowKind {
    Dir,
    File,
}

/// One engine-home entry redirected into session-owned state. `name`
/// is a path relative to the engine home, nesting allowed; a nested
/// entry's intermediate parents materialize as real directories in the
/// profile, never symlinks, since a parent can hold profile-owned
/// credential files beside symlinked children.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShadowEntry {
    pub name: &'static str,
    pub kind: ShadowKind,
}

impl ShadowEntry {
    /// A directory entry.
    pub const fn dir(name: &'static str) -> Self {
        Self {
            name,
            kind: ShadowKind::Dir,
        }
    }

    /// A file entry.
    pub const fn file(name: &'static str) -> Self {
        Self {
            name,
            kind: ShadowKind::File,
        }
    }
}

/// One session-owned file an engine reads from its home, named
/// relative to the session's engine-state dir.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionFile {
    pub name: String,
    pub content: String,
}

/// A session's auth-relevant profile selection for one engine: the
/// mounted profile's kind and the session env merged over the profile
/// env, kit env excluded - the same layers that admit base-URL hosts
/// into the session's egress surface. Adapters resolve endpoint and
/// key-name selection against their own declared keys; auth key values
/// never enter authored files.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProfileAuth {
    pub kind: ProfileKind,
    pub env: BTreeMap<String, String>,
}

/// An observe-only native-node lifecycle operation harvested from a
/// turn's engine stream: an engine-decided spawn joining the session's
/// agent tree, or its engine-reported end. Nodes are keyed by the
/// engine's own identifier for them, scoped to the turn that reports
/// them; the session layer maps each key to an ordinary session agent
/// id, and closes every key still open when the turn's process exits.
#[derive(Debug, Clone, PartialEq)]
pub enum NativeOp {
    /// A native node opened under the reporting agent.
    Open {
        key: String,
        /// The engine-side key of the parent node; absent parents the
        /// node under the reporting agent itself.
        parent: Option<String>,
        /// The engine's label for the node.
        name: Option<String>,
        /// The node's model, when the engine reports one.
        model: Option<String>,
        /// The workflow phase the node runs, where the engine
        /// attributes phases.
        phase_index: Option<u32>,
        phase_title: Option<String>,
        /// Where the node's live transcript can be tailed: a path
        /// relative to the session's engine-state dir. `None` for a
        /// node with no per-node transcript source, which stays at the
        /// lifecycle floor.
        transcript: Option<String>,
        /// Whether the node has an in-flight engine turn at open:
        /// false for a spawn announcement ahead of the node's first
        /// turn, true for a node first seen by its running turn.
        turn_live: bool,
        /// Whether the node accepts mid-turn steer injections while its
        /// turn runs. False when the engine refuses direct input for
        /// this node even though other native nodes on the engine can
        /// be steered.
        steerable: bool,
    },
    /// The node open under `key` began an engine turn; it carries an
    /// in-flight turn from here until it closes.
    TurnStarted { key: String },
    /// A `task.update` for the engine-side task backing a node: the
    /// session layer stamps the node's agent id and emits it, so task
    /// progress attributes to the node instead of the reporting agent.
    /// A key no node is open under falls back to the reporting agent,
    /// the plain-task attribution.
    Update {
        key: String,
        /// The update payload; `agent_id` is left empty for the session
        /// layer to stamp.
        update: TaskUpdate,
    },
    /// Events attributed by the session layer to the node open under
    /// `key`; dropped when no node is open under it. Built by the turn
    /// driver as it feeds tailed lines through
    /// [`TurnParser::feed_transcript_line`], and by a parser for a
    /// record its own stream tags with the node's spawning call.
    Events { key: String, events: Vec<Event> },
    /// A native node reached an engine-reported end.
    Close { key: String, end: NativeEnd },
}

/// How a native node ended, as classified from the engine stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NativeEnd {
    Completed { message: Option<String> },
    Failed { message: String },
    Orphaned,
}

/// One question form an engine asked over its own stream. The session
/// layer registers the form on the ctx question surface, emits
/// `question.asked`, and owns the `ttl_s` deadline. Unless the question
/// is async, the engine parks its turn until the question resolves: the
/// resolution comes back through [`TurnParser::answer_question`] or
/// [`TurnParser::expire_question`], and the parser replies to the
/// engine on its own channel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeQuestion {
    /// The parser-minted form id the resolution routes back through.
    /// Derived from engine-minted identifiers, it is unique within the
    /// turn's engine stream only; the session layer refuses a
    /// registration whose id is already open on the question surface.
    pub id: String,
    /// The engine-side key of the native node that asked; absent, the
    /// question attributes to the reporting agent itself.
    pub node: Option<String>,
    /// The validated form the `question.asked` event carries and
    /// answers validate against.
    pub questions: Vec<QuestionSpec>,
    /// The engine does not wait on the question: the parser keeps no
    /// record of it, the session never resolves it through the parser,
    /// and its answer reaches the asking agent as input.
    pub is_async: bool,
}

/// An engine-native compaction observed on an agent's stream: the
/// engine shrank its conversation in place and reported the token
/// pair. The session layer stamps the agent's window and emits the
/// `agent.compacted` event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Compaction {
    /// Conversation tokens before the compaction.
    pub tokens_before: u64,
    /// Conversation tokens after the compaction.
    pub tokens_after: u64,
    /// The engine-reported cause, when the marker carries one.
    pub trigger: Option<String>,
}

/// The key [`TurnParser::feed_transcript_line`] gets for a line of the
/// turn's own transcript. No native node's transcript is read under it.
pub const OWN_TRANSCRIPT_KEY: &str = "@turn";

/// A stateful normalizer for one turn's engine output stream.
///
/// The caller reads the engine process's stdout and stderr line by line,
/// writes each line verbatim to the session's raw turn log, and feeds the
/// same line here - stdout through [`TurnParser::feed_line`], stderr
/// through [`TurnParser::feed_stderr_line`]. Raw persistence is the
/// caller's job: the parser only normalizes, so the raw log stays
/// complete even where normalization drops or rewrites content.
///
/// Two rules bind every implementation:
///
/// - Unknown event types and subtypes degrade to [`Event::Log`] events
///   instead of failing the turn: engine CLIs ship new stream shapes
///   faster than adapters learn them.
/// - Every native line must reach the raw log verbatim. Because the
///   caller persists each line before feeding it, implementations are
///   free to consume the line destructively.
pub trait TurnParser: Send {
    /// Consumes one stdout line and returns the normalized events it
    /// yields, possibly none.
    fn feed_line(&mut self, line: &str) -> Vec<Event>;

    /// Consumes one stderr line and returns the normalized events it
    /// yields. The default consumes nothing, for engines whose stderr
    /// carries no signal.
    fn feed_stderr_line(&mut self, line: &str) -> Vec<Event> {
        let _ = line;
        Vec::new()
    }

    /// The engine-native session id as harvested so far. Callers persist
    /// it as soon as it appears, so a turn severed mid-flight stays
    /// resumable.
    fn engine_session(&self) -> Option<String>;

    /// The engine-reported context occupancy in tokens, as last seen: a
    /// snapshot of the whole conversation, latest wins, never a running
    /// sum. `None` until the stream reports one.
    fn occupancy(&self) -> Option<u64> {
        None
    }

    /// The engine-reported model context window in tokens, as last seen
    /// on the stream. `None` until the stream reports one, or for
    /// engines whose windows derive statically from the model name.
    fn context_window(&self) -> Option<u64> {
        None
    }

    /// Queues a context-budget escalation for delivery into the running
    /// turn, numbered by ladder step. `false` when the parser has no
    /// mid-turn channel, or none yet; the step then falls back to a
    /// turn-boundary injection.
    fn steer(&mut self, step: u64, message: &str) -> bool {
        let _ = (step, message);
        false
    }

    /// The highest ladder step the engine acknowledged delivering
    /// mid-turn. A step handed to [`TurnParser::steer`] but never
    /// acknowledged re-delivers as a turn-boundary injection.
    fn steered(&self) -> u64 {
        0
    }

    /// Queues text for injection into the running turn. `false` when
    /// the parser has no mid-turn channel; the caller then queues the
    /// text at the agent's next turn boundary instead.
    fn steer_text(&mut self, text: &str) -> bool {
        let _ = text;
        false
    }

    /// Zero-based indices, in call order, of accepted
    /// [`TurnParser::steer_text`] calls that the engine never confirmed
    /// delivering before the turn ended. The caller requeues those
    /// texts ahead of reporting the turn's end so a steer racing turn
    /// end or a crash before consumption is not lost.
    fn unconfirmed_steers(&self) -> Vec<usize> {
        Vec::new()
    }

    /// Queues text for injection into the in-flight turn of the native
    /// node open under `key`. `false` when the parser has no channel
    /// to the node.
    fn steer_native_text(&mut self, key: &str, text: &str) -> bool {
        let _ = (key, text);
        false
    }

    /// Queues an engine-level interrupt of the running turn. `false`
    /// when the parser has no channel for it; the caller then terminates
    /// the turn process instead.
    fn interrupt(&mut self) -> bool {
        false
    }

    /// Native-node lifecycle operations harvested from the stream and
    /// not yet taken; drained after every fed line, and for a transcript
    /// after all the lines of one read. A node's close has the rest of its
    /// transcript read, and what that adds here is applied ahead of the
    /// close. Empty for engines whose multi-agent surface is off or absent.
    fn take_native_ops(&mut self) -> Vec<NativeOp> {
        Vec::new()
    }

    /// Engine-native compactions observed on the stream and not yet
    /// taken; drained after every fed line, exactly one record per
    /// observed marker. Empty for engines that report none.
    fn take_compactions(&mut self) -> Vec<Compaction> {
        Vec::new()
    }

    /// Questions the engine asked over its stream and not yet taken;
    /// drained after every fed line. Empty for engines whose question
    /// surface is off or self-answered.
    fn take_questions(&mut self) -> Vec<NativeQuestion> {
        Vec::new()
    }

    /// Ids of questions surfaced through [`TurnParser::take_questions`]
    /// that the engine closed by itself and that were not yet taken;
    /// drained beside them. No answer can reach the engine any more, so
    /// the caller expires each one.
    fn take_closed_questions(&mut self) -> Vec<String> {
        Vec::new()
    }

    /// Delivers the answers object that resolved a question surfaced
    /// through [`TurnParser::take_questions`], keyed by the form's
    /// question ids; the parser replies to the engine on its own
    /// channel. `false` when no question with the id is outstanding -
    /// the engine closed the request first, and the late answer drops.
    fn answer_question(&mut self, id: &str, answers: &Value) -> bool {
        let _ = (id, answers);
        false
    }

    /// Expires a question surfaced through
    /// [`TurnParser::take_questions`]: its `ttl_s` lapsed with no
    /// answer, and the parser resolves the engine's request as
    /// declined so the turn runs on. `false` when no question with the
    /// id is outstanding.
    fn expire_question(&mut self, id: &str) -> bool {
        let _ = id;
        false
    }

    /// Consumes one line of a native node's transcript source, keyed by
    /// the node's engine-side key, and returns the normalized events it
    /// yields. The caller persists each line to the raw log before
    /// feeding it, as with [`TurnParser::feed_line`]. A line outside
    /// the expected shape must degrade quietly - typed events stop, the
    /// node stays at its lifecycle floor - and never fail the turn. The
    /// default consumes nothing, for engines with no per-node
    /// transcript sources.
    ///
    /// Under [`OWN_TRANSCRIPT_KEY`] the line comes from
    /// [`TurnParser::own_transcript`].
    ///
    /// The sandbox can write every transcript. A line may add detail and
    /// nodes, end a wait and move a deadline, so it can change when the turn
    /// ends. It must never decide how the turn ends, its usage or its cost.
    fn feed_transcript_line(&mut self, key: &str, line: &str) -> Vec<Event> {
        let _ = (key, line);
        Vec::new()
    }

    /// The engine's own transcript of the running turn: a path relative to
    /// the session's engine-state dir. Its lines reach
    /// [`TurnParser::feed_transcript_line`] under [`OWN_TRANSCRIPT_KEY`].
    ///
    /// A path returned before the first line is read from where the file
    /// ended when the process started, and a later one from the start of
    /// the file, so a resumed turn names its path at once. Another file
    /// under the path, or one now shorter than what was read, is read from
    /// its start, so lines can repeat, those of earlier turns included. A
    /// file rewritten in place to at least that length goes unnoticed and is
    /// read on from the old position. Any line can therefore be a fragment,
    /// as can the first after an earlier process left one torn.
    ///
    /// The file is polled, so a deadline can fire up to 250 ms after a line
    /// that would have moved it was written. It is read a last time, up to
    /// about 1 MiB, once the process of a turn that was not cancelled is
    /// gone, and so are those of the nodes still open. Those lines still add
    /// detail but no longer change when or how the turn ends.
    fn own_transcript(&self) -> Option<String> {
        None
    }

    /// When the parser wants [`TurnParser::on_deadline`] called, if at all.
    /// Read again after everything the parser is given. A deadline does not
    /// suspend the caller's limit on silence.
    fn deadline(&self) -> Option<Instant> {
        None
    }

    /// Handles everything due once [`TurnParser::deadline`] is reached and
    /// returns the events that yields. It must clear the deadline or move
    /// it later. A deadline that is already due fires at once, at most 32
    /// times in a row; a parser that breaks either rule ends its turn as an
    /// engine death. Frames queued here do not restart the limit on silence.
    fn on_deadline(&mut self) -> Vec<Event> {
        Vec::new()
    }

    /// True while the engine is silent because it waits for work in the
    /// background. The caller then suspends its limit on silence, and
    /// restarts it in full once this turns false. The limit on the whole
    /// turn keeps running.
    fn background_wait(&self) -> bool {
        false
    }

    /// True while the engine holds the turn open although its answer is
    /// complete, no model call or tool of the root agent is known to run,
    /// and at most background work is left. That includes a final answer
    /// with nothing left running. A turn that reaches its time limit, goes
    /// silent past the limit on silence with no provider limit reported, or
    /// is declared over then counts as completed, with what
    /// [`TurnParser::finish`] returns, so the final text is filled before
    /// this turns true. False once the engine reported that the turn failed
    /// or was interrupted; such an end stands. Also false while an accepted
    /// steer is being answered in-turn; unconfirmed steers still pending at
    /// turn end requeue through [`TurnParser::unconfirmed_steers`].
    fn answer_waiting(&self) -> bool {
        false
    }

    /// Called when the turn reaches its wall-clock ceiling while
    /// [`TurnParser::answer_waiting`] is true. Returning
    /// `Some((grace, events))` forwards `events` immediately, writes any
    /// frames queued via [`TurnParser::take_stdin`], and reads output lines
    /// for at most `grace` (stopping early on EOF,
    /// [`TurnParser::turn_over`], cancellation, or a stream/raw-log fault)
    /// so final usage can be collected before the process is terminated.
    /// The default returns `None` and terminates at once.
    fn on_ceiling(&mut self) -> Option<(Duration, Vec<Event>)> {
        None
    }

    /// Frames the engine process must receive on stdin, each written
    /// with a trailing newline; drained after every fed line, control
    /// message and deadline. Empty for engines whose turns take no
    /// mid-turn input.
    ///
    /// A frame can be lost without notice, when the process ends or the turn
    /// is cut before it is read. Only a reply of the engine proves that it
    /// arrived.
    fn take_stdin(&mut self) -> Vec<String> {
        Vec::new()
    }

    /// True once the stream carried the turn's terminal signal but the
    /// engine process will not end the stream on its own; the caller
    /// then shuts the process down, closing its stdin first.
    fn turn_over(&self) -> bool {
        false
    }

    /// True when [`TurnParser::turn_over`] means the process will not exit
    /// on stdin EOF and the caller must terminate it immediately instead of
    /// waiting out the exit grace period with stdout unread.
    fn terminate_on_over(&self) -> bool {
        false
    }

    /// Whether this parser reports the delivery of the turn's carry
    /// ([`TurnSpec::carry`]) itself. When false, the caller records
    /// prompt delivery as soon as the engine process has spawned.
    fn reports_carry(&self) -> bool {
        false
    }

    /// The channel that delivered the turn's carry, once the engine has
    /// it; polled after every fed line and after every write of
    /// [`TurnParser::take_stdin`] frames, and reported once. A parser may
    /// count a prompt as delivered when its frame is taken: a report that
    /// comes with frames that could not be written does not count. A turn
    /// whose parser never reports delivered no carry.
    fn take_carry_delivery(&mut self) -> Option<CarryDelivery> {
        None
    }

    /// Ends the turn and returns the collected metadata, with the usage
    /// reported so far, also before the engine's terminal signal. Called at
    /// the end of the stream, once [`TurnParser::turn_over`] declares the
    /// turn over, and also when the caller cuts the turn: at its time limit,
    /// after a stall, on a fault of the parser's deadline, a line over the
    /// cap or a failed raw log, and on a cancel. Of a cancelled turn only the
    /// usage counts, and the reported totals together with the engine session
    /// they belong to: totals without a session are not kept, and the next
    /// turn would count them again.
    fn finish(self: Box<Self>) -> TurnOutcome;
}

/// The metadata a parser collects across one turn.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TurnOutcome {
    /// The engine-native session id harvested from the stream.
    pub engine_session: Option<String>,
    /// Engine-reported usage for the turn.
    pub usage: Option<TurnUsage>,
    /// The assistant's final message text.
    pub final_text: Option<String>,
    /// How the engine classified the turn's end; `None` when the stream
    /// ended without one, which callers treat as engine death. `Completed`
    /// is provisional while the stream runs: engines report it for a step
    /// or a round and then go on, so a turn cut at its time limit completes
    /// by [`TurnParser::answer_waiting`] alone.
    pub end: Option<TurnEnd>,
    /// The reason for the turn's end, when known.
    pub stop_cause: Option<StopCause>,
    /// A rate-limit signal seen during the turn. When the turn then fails
    /// or dies, the session applies its rate-limit policy instead of the
    /// engine-death policy.
    pub rate_limit: Option<RateLimitSignal>,
    /// The model or provider was at capacity when the turn failed. The
    /// session then waits out the capacity backoff and resumes instead of
    /// applying the engine-death policy. Set only when the overload is
    /// the turn's terminal failure, and never together with
    /// `rate_limit`; a completed turn ignores it.
    pub overload: Option<OverloadSignal>,
    /// A failed turn whose engine error names a lost conversation: the
    /// resumed engine session no longer exists engine-side. The session
    /// layer clears the stored id, retries on a fresh conversation, and
    /// logs the discontinuity. On a resumed turn it implies
    /// `input_undelivered`.
    pub lost_session: bool,
    /// The turn's prompt never reached the engine's conversation. When the
    /// turn dies, the session layer sends the same input again instead of a
    /// nudge and forgets an engine session first seen in the turn. Set only
    /// when that is certain: input that did arrive would be delivered twice.
    /// A completed or cancelled turn ignores it. The session layer treats a
    /// fresh turn that dies without an `engine_session` the same way: no
    /// conversation is known that a nudge could continue.
    pub input_undelivered: bool,
    /// The engine-reported session-cumulative totals at turn end, for
    /// engines whose report is cumulative across invocations of one
    /// engine session; `usage` stays the per-turn figure. `None` when
    /// the stream carried no settlement.
    pub reported_totals: Option<TurnUsage>,
    /// How many commands still ran when the turn ended with its answer, and
    /// so are stopped with it; `None` when nothing was stopped. A turn the
    /// parser declares over with a count here ignores the exit status of the
    /// process. Any count, 0 included, marks the turn as cut short, and the
    /// session then does not anchor a fork to the native transcript.
    pub stopped_commands: Option<u32>,
}

/// An adapter-detected rate limit on the turn's engine and profile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RateLimitSignal {
    /// The reset instant as unix seconds, when the engine reported one.
    pub reset_unix: Option<i64>,
    /// The engine's own description of the limit.
    pub detail: String,
}

/// An adapter-detected capacity failure: the turn's model or provider
/// was overloaded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverloadSignal {
    /// The engine's own description of the failure.
    pub detail: String,
}

/// Engine-reported token usage for one turn; cost only where the engine
/// reports it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TurnUsage {
    pub input_tokens: u64,
    /// The part of `input_tokens` served from a provider cache; `None`
    /// when the engine does not report it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_input_tokens: Option<u64>,
    pub output_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_usd: Option<f64>,
}

/// How a turn ended, as classified from the engine stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnEnd {
    Completed,
    Failed,
    Interrupted,
}

/// A named credential set for one engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Profile {
    pub name: String,
    /// The directory holding the engine's credential artifacts.
    pub dir: PathBuf,
}

/// What a login flow starts from and talks through.
#[derive(Debug)]
pub struct LoginCtx<'a> {
    pub profile: &'a Profile,
    pub method: &'a str,
    /// Cancelled when the caller abandons the flow; the flow must then
    /// tear down and return promptly.
    pub cancel: CancellationToken,
    /// Where the flow's prompts go, relayed as `login.prompt` events.
    pub events: LoginSink,
    /// Where the caller's `login.input` values arrive.
    pub input: LoginInputs,
}

/// A started login flow.
pub struct LoginFlow {
    /// The interaction itself. The caller spawns it; its resolution
    /// becomes the `login.done` event - `Ok(detail)` for a successful
    /// login, `Err` for a failed one.
    pub task: Pin<Box<dyn Future<Output = Result<Option<String>, EngineError>> + Send>>,
}

/// The core wiring a login flow's disposable sandbox is built from.
#[derive(Clone)]
pub struct LoginEnv {
    pub driver: Arc<dyn SandboxDriver>,
    /// The sandbox image tag.
    pub image: String,
    /// The host engine-binary cache.
    pub binaries: Arc<BinaryCache>,
    /// The pinned engine version.
    pub version: String,
    /// The egress proxy the flow's auth-domain listener binds through.
    pub proxy: Arc<EgressProxy>,
    /// The state directory per-flow run dirs are created under.
    pub state_dir: PathBuf,
    /// The owning deployment's state-dir digest, stamped on the flow's
    /// disposable sandbox as the `ctx.state_dir` label.
    pub state_dir_digest: String,
    /// Ends every command in a disposable sandbox once cancelled.
    pub cancel: CancellationToken,
    /// The tasks that have to finish before the process exits: the removal
    /// of a sandbox, and work that outlasts its caller.
    pub tasks: TaskTracker,
}

impl fmt::Debug for LoginEnv {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoginEnv")
            .field("image", &self.image)
            .field("version", &self.version)
            .finish_non_exhaustive()
    }
}

/// Where the run dir of a disposable sandbox mounts: the proxy socket's
/// in-container home.
const LOGIN_SOCK_MOUNT: &str = "/ctx/sock";

/// A disposable sandbox for one engine command outside any session, beside
/// the wiring in [`LoginEnv`].
#[derive(Debug)]
pub struct Scaffold<'a> {
    pub engine: &'a str,
    pub purpose: Purpose,
    pub profile_mount: &'a str,
    pub profile_dir: &'a Path,
    pub binary_dir: &'a Path,
    /// The hosts the sandbox may reach.
    pub domains: &'a [&'a str],
    /// Scratch state for an engine that needs the targets of its profile's
    /// shadow symlinks. Without it the symlinks dangle.
    pub state: Option<ScratchState>,
    /// The most time between the start and the command's result. Up to 5 s
    /// for the command to stop and 15 s for the removal of the sandbox come
    /// on top.
    pub limit: Option<Duration>,
}

impl Scaffold<'_> {
    /// The sandbox without the scratch state.
    fn sandbox(&self, env: &LoginEnv, flow: &str, run_dir: &Path) -> SandboxSpec {
        let mut spec = SandboxSpec::new(&env.image, flow, self.purpose.as_str());
        spec.state_dir_digest.clone_from(&env.state_dir_digest);
        spec.memory_mib = 512;
        spec.extra_labels
            .push((self.purpose.label(), self.engine.to_owned()));
        spec.mounts = vec![
            BindMount {
                host: self.profile_dir.to_owned(),
                container: self.profile_mount.to_owned(),
                mode: MountMode::ReadWrite,
            },
            BindMount {
                host: self.binary_dir.to_owned(),
                container: format!("/ctx/engine-bin/{}", self.engine),
                mode: MountMode::ReadOnly,
            },
            BindMount {
                host: run_dir.to_owned(),
                container: LOGIN_SOCK_MOUNT.to_owned(),
                mode: MountMode::ReadWrite,
            },
        ];
        spec
    }
}

/// How long a command may take to stop its process once its time is up.
const STOP_WAIT: Duration = Duration::from_secs(5);

/// The same at shutdown, which waits two seconds for everything. The removal
/// of the sandbox ends a process that is left.
const SHUTDOWN_STOP_WAIT: Duration = Duration::from_millis(500);

/// The engine state of a disposable sandbox, removed with it.
#[derive(Debug, Clone)]
pub struct ScratchState {
    pub shadow: &'static [ShadowEntry],
    pub files: Vec<SessionFile>,
}

impl ScratchState {
    /// Creates every shadow target under `root` and writes the files.
    fn create(&self, root: &Path) -> std::io::Result<()> {
        create_granted(root, Path::new(""))?;
        let empty = self.shadow.iter().filter(|e| e.kind == ShadowKind::File);
        for entry in self.shadow.iter().filter(|e| e.kind == ShadowKind::Dir) {
            create_granted(root, Path::new(entry.name))?;
        }
        for (name, content) in empty
            .map(|entry| (entry.name, ""))
            .chain(self.files.iter().map(|f| (f.name.as_str(), &*f.content)))
        {
            let name = Path::new(name);
            create_granted(root, name.parent().unwrap_or(Path::new("")))?;
            let path = root.join(name);
            std::fs::write(&path, content)?;
            grant_to_sandbox_user(&path);
        }
        Ok(())
    }
}

/// Creates `root` and each missing directory of `relative` under it, for
/// the sandbox user.
fn create_granted(root: &Path, relative: &Path) -> std::io::Result<()> {
    let mut dir = root.to_owned();
    for level in std::iter::once(None).chain(relative.components().map(Some)) {
        dir.extend(level);
        match std::fs::create_dir(&dir) {
            Ok(()) => grant_to_sandbox_user(&dir),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Runs one login flow in a [`run_scaffold`] sandbox without scratch state
/// or a time limit.
pub async fn run_login_scaffold(
    env: &LoginEnv,
    engine: &str,
    profile_mount: &str,
    auth_domains: &[&str],
    binary_dir: &Path,
    profile_dir: &Path,
    login_exec: impl AsyncFnOnce(&SandboxId) -> Result<Option<String>, EngineError>,
) -> Result<Option<String>, EngineError> {
    let scaffold = Scaffold {
        engine,
        purpose: Purpose::Login,
        profile_mount,
        profile_dir,
        binary_dir,
        domains: auth_domains,
        state: None,
        limit: None,
    };
    run_scaffold(env, &scaffold, async |id, stop| {
        let login = stop.run_until_cancelled(login_exec(id)).await;
        login.unwrap_or_else(|| Err(shutting_down()))
    })
    .await
}

fn shutting_down() -> EngineError {
    failed("ctx is shutting down")
}

/// Runs one engine command end to end: an egress listener scoped to the
/// domains, a disposable sandbox with the profile and pinned binary
/// mounted, the command itself, and unconditional teardown of all three on
/// every path - including the time limit, a cancelled [`LoginEnv::cancel`]
/// and a caller that drops this future mid-flight. A sandbox still being
/// created at that point is removed once it exists, by a task in
/// [`LoginEnv::tasks`]. One that cannot be removed is logged and keeps its
/// run directory.
///
/// The token the command gets is cancelled when the limit has passed or ctx
/// shuts down. The command then has a moment to stop its process, so that a
/// sandbox that cannot be removed does not keep it running.
///
/// # Errors
///
/// Returns the command's own error, and one for a sandbox that cannot be
/// built, a limit that has passed or a cancelled environment.
pub async fn run_scaffold<T>(
    env: &LoginEnv,
    scaffold: &Scaffold<'_>,
    command: impl AsyncFnOnce(&SandboxId, &CancellationToken) -> Result<T, EngineError>,
) -> Result<T, EngineError> {
    // Dropped after the guard, whose teardown is tracked by then, so a
    // shutdown never finds the tracker empty in between.
    let _running = env.tasks.token();
    let Scaffold {
        engine, purpose, ..
    } = *scaffold;
    let flow = format!("{}-{}", purpose.as_str(), uuid_v4());
    let run_dir = env.state_dir.join(purpose.as_str()).join(&flow);
    tokio::fs::create_dir_all(&run_dir)
        .await
        .map_err(|e| failed(format!("cannot create {}: {e}", run_dir.display())))?;
    let mut guard = FlowCleanup {
        driver: Arc::clone(&env.driver),
        proxy: Arc::clone(&env.proxy),
        tasks: env.tasks.clone(),
        flow: flow.clone(),
        purpose,
        run_dir: run_dir.clone(),
        writing: None,
        sandbox: Provisioned::Nothing,
        done: false,
    };
    // The production socket scheme: a world-connectable proxy socket
    // confined by a run dir the sandbox user owns, so the in-sandbox
    // net bridge can traverse it whatever uid the daemon runs as.
    let _ = tokio::fs::set_permissions(&run_dir, std::fs::Permissions::from_mode(0o700)).await;
    let owned = run_dir.clone();
    let _ = tokio::task::spawn_blocking(move || grant_to_sandbox_user(&owned)).await;
    let stop = env.cancel.child_token();
    let provision = {
        let guard = &mut guard;
        async move {
            let policy = EgressPolicy::new(scaffold.domains.iter().map(|d| (*d).to_owned()));
            env.proxy
                .serve_session(&flow, &run_dir, policy)
                .await
                .map_err(|e| failed(error_chain(&e)))?;
            let mut spec = scaffold.sandbox(env, &flow, &run_dir);
            if let Some(state) = scaffold.state.clone() {
                let host = run_dir.join("engine");
                let root = host.clone();
                // A blocking task cannot be cut short, so the guard has to
                // know of it.
                let create = tokio::task::spawn_blocking(move || state.create(&root));
                let created = guard.writing.insert(create).await;
                guard.writing = None;
                created
                    .unwrap_or_else(|_| Err(std::io::Error::other("the task failed")))
                    .map_err(|e| failed(format!("cannot create {}: {e}", host.display())))?;
                spec.mounts.push(BindMount {
                    host,
                    container: format!("/ctx/engine/{engine}"),
                    mode: MountMode::ReadWrite,
                });
            }
            // In its own task: a creation cut short can still leave a
            // container, whose id only the driver's answer has.
            let driver = Arc::clone(&env.driver);
            let creating = tokio::spawn(async move { driver.create(&spec).await });
            guard.sandbox = Provisioned::Creating(creating);
            guard.sandbox.created().await
        }
    };
    let result = 'run: {
        let mut work = pin!(async {
            let provisioned = stop.run_until_cancelled(provision).await;
            let id = provisioned.unwrap_or_else(|| Err(shutting_down()))?;
            command(&id, &stop).await
        });
        let limited = async {
            match scaffold.limit {
                Some(limit) => timeout(limit, work.as_mut()).await.map_err(|_| limit),
                None => Ok(work.as_mut().await),
            }
        };
        let (cause, wait) = match env.cancel.run_until_cancelled(limited).await {
            // A command that stops at once is done before the shutdown shows.
            Some(Ok(Err(_))) if stop.is_cancelled() => break 'run Err(shutting_down()),
            Some(Ok(result)) => break 'run result,
            Some(Err(limit)) => {
                let cause = failed(format!(
                    "{engine} did not answer within {:.0}s",
                    limit.as_secs_f64().ceil()
                ));
                (cause, STOP_WAIT)
            }
            None => (shutting_down(), SHUTDOWN_STOP_WAIT),
        };
        stop.cancel();
        // An answer that arrives before the command has stopped counts.
        match timeout(wait, work).await {
            Ok(Ok(answer)) => Ok(answer),
            _ => Err(cause),
        }
    };
    guard.settle().await;
    result
}

/// How far the container of a disposable sandbox has got.
enum Provisioned {
    Nothing,
    /// The driver has not answered yet.
    Creating(JoinHandle<Result<SandboxId, SandboxError>>),
    Created(SandboxId),
}

impl Provisioned {
    /// Waits for a creation that is under way. Dropped before that has
    /// answered, it leaves the creation in place.
    async fn created(&mut self) -> Result<SandboxId, EngineError> {
        let answer = match self {
            Self::Nothing => return Err(failed("no sandbox was requested")),
            Self::Creating(creating) => creating.await,
            Self::Created(id) => return Ok(id.clone()),
        };
        *self = Self::Nothing;
        let id = answer
            .map_err(|_| failed("the sandbox creation task panicked"))?
            .map_err(|e| failed(error_chain(&e)))?;
        *self = Self::Created(id.clone());
        Ok(id)
    }
}

/// The host footprint of a disposable sandbox. A task of its own tears it
/// down exactly once: [`FlowCleanup::settle`] starts it and waits, and a
/// future dropped mid-flight (an aborted driver task) starts it in `Drop`.
struct FlowCleanup {
    driver: Arc<dyn SandboxDriver>,
    proxy: Arc<EgressProxy>,
    tasks: TaskTracker,
    flow: String,
    purpose: Purpose,
    run_dir: PathBuf,
    /// The task that writes the scratch state into the run dir.
    writing: Option<JoinHandle<std::io::Result<()>>>,
    sandbox: Provisioned,
    done: bool,
}

impl FlowCleanup {
    /// Tears the flow down and waits for it, so the flow's result is only
    /// returned once its footprint is gone or its removal has failed. The
    /// one exception is a sandbox still being created: how long that takes
    /// is up to the driver, and the caller has its answer by then.
    async fn settle(mut self) {
        let late = matches!(self.sandbox, Provisioned::Creating(_));
        if let Some(teardown) = self.tear_down()
            && !late
        {
            let _ = teardown.await;
        }
    }

    /// Starts the teardown: the egress listener stops, the sandbox is
    /// destroyed, and the run dir goes last. A container that starts
    /// without the source of a mount gets a new one, owned by root. The run
    /// dir of a sandbox that cannot be removed stays with it.
    fn tear_down(&mut self) -> Option<JoinHandle<()>> {
        self.done = true;
        let driver = Arc::clone(&self.driver);
        let proxy = Arc::clone(&self.proxy);
        let flow = std::mem::take(&mut self.flow);
        let purpose = self.purpose;
        let run_dir = std::mem::take(&mut self.run_dir);
        let writing = self.writing.take();
        let mut sandbox = std::mem::replace(&mut self.sandbox, Provisioned::Nothing);
        // Outside a runtime the process is exiting, and the container
        // stays discoverable by its labels.
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            let _ = std::fs::remove_dir_all(run_dir);
            return None;
        };
        let teardown = async move {
            proxy.stop_session(&flow).await;
            let removed = match sandbox.created().await {
                Ok(id) => remove_disposable(&*driver, &id, purpose).await,
                Err(_) => true,
            };
            if let Some(writing) = writing {
                let _ = writing.await;
            }
            if removed {
                let _ = tokio::fs::remove_dir_all(run_dir).await;
            }
        };
        Some(self.tasks.spawn_on(teardown, &runtime))
    }
}

impl Drop for FlowCleanup {
    fn drop(&mut self) {
        if !self.done {
            self.tear_down();
        }
    }
}

/// How a login process ended.
#[derive(Debug)]
pub struct LoginIoOutcome {
    /// The exit code; `None` when the flow was cancelled mid-run.
    pub exit: Option<i64>,
    /// The last output line worth reporting: non-empty and free of
    /// every submitted value.
    pub last_line: Option<String>,
}

/// One step of a login interaction loop, decided by whichever side
/// speaks first.
pub enum IoStep {
    Cancelled,
    Input(Option<String>),
    Chunk(Option<ExecChunk>),
}

/// Bounds engine silence during a login flow, but only while the flow is
/// not waiting for operator input: a process that produces no output and
/// does not exit within this window is killed and the io loop ends, the
/// caller judging the outcome (claude settles ok when a submitted code
/// has landed a fresh credential artifact; codex fails). Waiting on the
/// human (a relayed prompt with no value pasted back yet) stays
/// unbounded; cancellation remains the caller's out.
pub const LOGIN_SILENCE_TIMEOUT: Duration = Duration::from_mins(2);

/// A resettable [`LOGIN_SILENCE_TIMEOUT`] deadline for login io loops.
/// The loop selects on [`expired`](Self::expired) guarded by its own
/// engine-owes-output condition and calls [`reset`](Self::reset) on
/// every received chunk and every value written to the process; the
/// absolute instant makes the recreated select future resume the same
/// wait.
pub struct SilenceDeadline(tokio::time::Instant);

impl SilenceDeadline {
    /// Starts the window.
    pub fn start() -> Self {
        Self(tokio::time::Instant::now() + LOGIN_SILENCE_TIMEOUT)
    }

    /// Restarts the window; the engine just spoke or was spoken to.
    pub fn reset(&mut self) {
        self.0 = tokio::time::Instant::now() + LOGIN_SILENCE_TIMEOUT;
    }

    /// Resolves when the window lapses.
    pub async fn expired(&self) {
        tokio::time::sleep_until(self.0).await;
    }
}

/// How long a login process may keep running after a fresh credential
/// artifact appears before it is killed and the flow settles ok. An
/// engine may linger past the approval on post-auth work, so the
/// artifact appearing, not the exit, is the flow's verdict.
pub const LOGIN_EXIT_GRACE: Duration = Duration::from_secs(20);

/// How often a login io loop checks for a fresh credential artifact
/// while one appearing would settle the flow.
pub const LOGIN_CREDENTIAL_POLL: Duration = Duration::from_millis(500);

/// Whether an output line echoes a submitted login value. The value is
/// normalized for the comparison: a line counts as echoing it when it
/// contains any nonempty trimmed line of the value, so a secret pasted
/// with surrounding whitespace or embedded newlines still matches the
/// line that echoes it back.
pub fn line_echoes_value(line: &str, value: &str) -> bool {
    value
        .lines()
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .any(|part| line.contains(part))
}

/// What one login prompt relays to a human; the caller wraps it in the
/// wire `login.prompt` envelope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoginPromptDetail {
    pub url: Option<String>,
    pub user_code: Option<String>,
    pub instructions: String,
}

/// The sending side of a login flow's prompt stream.
#[derive(Debug, Clone)]
pub struct LoginSink {
    tx: mpsc::Sender<LoginPromptDetail>,
}

impl LoginSink {
    /// Wraps the sending half of a prompt channel.
    pub fn new(tx: mpsc::Sender<LoginPromptDetail>) -> Self {
        Self { tx }
    }

    /// Emits one prompt; a prompt whose caller is gone is dropped.
    pub async fn prompt(&self, prompt: LoginPromptDetail) {
        let _ = self.tx.send(prompt).await;
    }
}

/// The receiving side of the caller's `login.input` values.
#[derive(Debug)]
pub struct LoginInputs {
    rx: mpsc::Receiver<String>,
}

impl LoginInputs {
    /// Wraps the receiving half of an input channel.
    pub fn new(rx: mpsc::Receiver<String>) -> Self {
        Self { rx }
    }

    /// The next pasted value, or `None` once the caller is gone.
    pub async fn recv(&mut self) -> Option<String> {
        self.rx.recv().await
    }
}

/// A profile's authentication state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuthStatus {
    Authenticated,
    Unauthenticated,
    Expired,
}

/// A profile's account identity, as [`Engine::account`] reads it from
/// the credential artifacts. An absent field means unknown; timestamps
/// are RFC 3339.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AccountInfo {
    /// The account email, when the artifacts name one.
    pub email: Option<String>,
    /// The provider's plan name, as the artifacts spell it.
    pub plan: Option<String>,
    /// The paid-through instant: it advances on each renewal and
    /// freezes into the end date after a cancellation, and the
    /// artifacts cannot distinguish the two.
    pub paid_until: Option<String>,
    /// When the subscription started.
    pub subscribed_since: Option<String>,
}

/// A non-empty artifact value; empty strings mean unknown, like absent
/// fields.
pub fn nonempty(value: Option<String>) -> Option<String> {
    value.filter(|v| !v.is_empty())
}

/// One model an engine offers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    pub id: String,
    /// The provider's human-readable name, when it reports one.
    pub display_name: Option<String>,
}

/// Engine-reported account usage for a profile.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct UsageInfo {
    /// The engine's usage report, unnormalized.
    pub detail: Value,
    /// When the report was fetched from the provider, unix milliseconds.
    pub fetched_at: i64,
}

/// The result of an end-to-end engine health check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HealthReport {
    pub ok: bool,
    pub detail: Option<String>,
}

/// Where the shim's net bridge proxies egress inside the sandbox.
const PROXY_URL: &str = "http://127.0.0.1:18080";

/// The proxy env triple routing an exec's egress through the shim's net
/// bridge, loopback exempt.
pub fn proxy_env() -> [(String, String); 3] {
    [
        ("HTTP_PROXY", PROXY_URL),
        ("HTTPS_PROXY", PROXY_URL),
        ("NO_PROXY", "127.0.0.1,localhost"),
    ]
    .map(|(k, v)| (k.to_owned(), v.to_owned()))
}

/// The environment variable carrying an agent's harness token into its
/// engine execs.
pub const AGENT_TOKEN_ENV: &str = "CTX_AGENT";

/// The environment variable that is `1` in an exec under the command
/// guard; the image's login shells read it to keep the guard directory
/// first on `PATH`.
pub const GUARD_ENV: &str = "CTX_GUARD";

/// The env keys the core itself owns: the proxy triple ([`proxy_env`])
/// and the agent token, set on every exec, and [`GUARD_ENV`], set on a
/// guarded one. Session and profile env maps may not name them, nor each
/// adapter's declared keys; a kit's value is overridden or dropped.
pub const CORE_RESERVED_ENV_KEYS: &[&str] = &[
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    AGENT_TOKEN_ENV,
    GUARD_ENV,
];

/// One engine's contribution to the reserved env-key set: the union of
/// the adapter's declared keys ([`Engine::reserved_env_keys`]) and
/// [`CORE_RESERVED_ENV_KEYS`]. Write-time validation checks profile
/// env against its own engine's union, and session env against the
/// union across all registered engines, since session env survives
/// engine switches.
pub fn reserved_env_union(engine: &dyn Engine) -> BTreeSet<String> {
    let mut keys: BTreeSet<String> = engine.reserved_env_keys().into_iter().collect();
    keys.extend(CORE_RESERVED_ENV_KEYS.iter().map(|k| (*k).to_owned()));
    keys
}

/// The [`EngineError::Unsupported`] for the named management operation.
pub fn unsupported(op: &str) -> EngineError {
    EngineError::Unsupported { op: op.to_owned() }
}

/// The [`EngineError::Failed`] with the given message.
pub fn failed(message: impl Into<String>) -> EngineError {
    EngineError::Failed {
        message: message.into(),
    }
}

/// Reads a credential file and parses only the shape `T`; `Ok(None)`
/// means the file does not exist. Token values never leave the file,
/// and the parse error is not propagated because serde messages can
/// quote file content.
pub async fn read_credentials_json<T: DeserializeOwned>(
    path: &Path,
) -> Result<Option<T>, EngineError> {
    let bytes = match tokio::fs::read(path).await {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(_) => {
            return Err(EngineError::Failed {
                message: format!("cannot read {}", path.display()),
            });
        }
    };
    match serde_json::from_slice(&bytes) {
        Ok(parsed) => Ok(Some(parsed)),
        Err(_) => Err(EngineError::Failed {
            message: format!("{} is not valid json", path.display()),
        }),
    }
}

/// The message a usage failure is remembered by. The usage path only
/// produces [`EngineError::Failed`], whose message rebuilds the error
/// verbatim through [`failed`]; any other variant is remembered by its
/// display text and comes back wrapped as `Failed`.
pub fn error_message(e: &EngineError) -> String {
    match e {
        EngineError::Failed { message } => message.clone(),
        other @ EngineError::Unsupported { .. } => other.to_string(),
    }
}

/// The credential file's mtime, `None` when the file or its metadata is
/// unreadable.
pub async fn credentials_mtime(path: &Path) -> Option<std::time::SystemTime> {
    tokio::fs::metadata(path)
        .await
        .ok()
        .and_then(|m| m.modified().ok())
}

/// Whether the credential artifact is fresh against a pre-exec mtime
/// snapshot (`None` = absent): present where it was absent, or present
/// with a changed mtime. An absent or unreadable artifact is never
/// fresh, and an overwrite that leaves the mtime equal counts as
/// unchanged.
pub async fn credentials_fresh(path: &Path, snapshot: Option<std::time::SystemTime>) -> bool {
    let current = credentials_mtime(path).await;
    current.is_some() && current != snapshot
}

/// Removes a credential file; a file already absent is a success, so
/// logout stays idempotent.
pub async fn remove_credentials_file(path: &Path) -> Result<(), EngineError> {
    match tokio::fs::remove_file(path).await {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(failed(format!("cannot remove {}: {e}", path.display()))),
    }
}

/// The status of an OAuth credential from its expiry and refresh token.
/// A lapsed token is still usable when a refresh token is present: the
/// engine renews it in place on next use. Only a lapsed token with no
/// refresh token needs a fresh login.
pub fn oauth_status(lapsed: bool, refresh_token: Option<&str>) -> AuthStatus {
    let has_refresh = refresh_token.is_some_and(|t| !t.is_empty());
    match (lapsed, has_refresh) {
        (true, false) => AuthStatus::Expired,
        _ => AuthStatus::Authenticated,
    }
}

/// What a [`degraded`] line has in front of it.
pub const UNRECOGNIZED_OUTPUT: &str = "unrecognized engine output: ";

/// The [`Event::Log`] an unrecognized engine output line degrades to,
/// per the [`TurnParser`] degradation rule.
pub fn degraded(line: &str) -> Event {
    Event::Log(Log {
        level: "warn".to_owned(),
        message: format!("{UNRECOGNIZED_OUTPUT}{line}"),
    })
}

/// Mints a random version-4 UUID.
#[doc(hidden)]
pub fn uuid_v4() -> String {
    use std::fmt::Write as _;

    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes).expect("the OS randomness source should be available");
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    let mut hex = String::with_capacity(32);
    for b in bytes {
        let _ = write!(hex, "{b:02x}");
    }
    format!(
        "{}-{}-{}-{}-{}",
        &hex[0..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..32]
    )
}

/// The current unix time in milliseconds, the [`UsageInfo::fetched_at`]
/// shape.
pub fn now_unix_ms() -> i64 {
    let since_epoch = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    i64::try_from(since_epoch.as_millis()).unwrap_or(i64::MAX)
}

/// Formats a unix timestamp as an RFC 3339 UTC instant, the shape the
/// `rate.limited` event's `reset_at` field carries.
pub fn rfc3339_utc(secs: i64) -> String {
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

/// Days since 1970-01-01 to a proleptic Gregorian date (Howard Hinnant's
/// `civil_from_days`).
fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + i64::from(month <= 2), month, day)
}

#[cfg(test)]
mod tests {
    use super::{InputCap, line_echoes_value, supports_version};

    #[test]
    fn versions_compare_as_dot_separated_numbers() {
        for (min, version) in [
            ("1.9.9", "1.9.9"),
            ("1.9.9", "1.10.0"),
            ("1.9.9", "2"),
            ("1.9", "1.9.0"),
            ("1.9.0", "1.9"),
            ("1.9", "1.9.0.1"),
            ("1.9.9", "01.09.009"),
            ("0", "0.0"),
        ] {
            assert!(supports_version(min, version), "{version} from {min}");
        }
        for (min, version) in [
            ("1.10.0", "1.9.9"),
            ("1.9.1", "1.9"),
            ("2", "1.99.99"),
            ("1.9.0.1", "1.9"),
        ] {
            assert!(!supports_version(min, version), "{version} from {min}");
        }
    }

    #[test]
    fn a_version_that_does_not_parse_is_unsupported() {
        for version in [
            "",
            ".",
            "2.",
            ".2",
            "2..0",
            "2.0.0-rc1",
            "v2.0.0",
            "+2.0.0",
            "-2",
            " 2.0.0",
            "2,0",
            "unknown",
            "\u{0662}.0",
            "99999999999999999999.0",
        ] {
            assert!(!supports_version("0", version), "{version:?}");
            assert!(!supports_version(version, "9.9.9"), "from {version:?}");
        }
    }

    #[test]
    fn an_input_cap_counts_and_cuts_in_its_own_unit() {
        let text = "a\u{e9}\u{1f600}z";
        for (limit, chars, bytes) in [
            (0, "", ""),
            (1, "a", "a"),
            (2, "a\u{e9}", "a"),
            (3, "a\u{e9}\u{1f600}", "a\u{e9}"),
            (6, text, "a\u{e9}"),
            (7, text, "a\u{e9}\u{1f600}"),
            (u64::MAX, text, text),
        ] {
            assert_eq!(InputCap::Chars(limit).head(text), chars, "{limit}");
            assert_eq!(InputCap::Bytes(limit).head(text), bytes, "{limit}");
        }
        assert_eq!(InputCap::Chars(0).measure(text), 4);
        assert_eq!(InputCap::Bytes(0).measure(text), 8);
        assert!(InputCap::Chars(4).holds(text) && !InputCap::Chars(3).holds(text));
        assert!(InputCap::Bytes(8).holds(text) && !InputCap::Bytes(7).holds(text));
        assert_eq!(InputCap::Bytes(8).less(9), InputCap::Bytes(0));
    }

    #[test]
    fn line_echoes_value_normalizes_the_submitted_value() {
        assert!(line_echoes_value("sk-key", "sk-key"));
        assert!(line_echoes_value("sk-key", "  sk-key \n"));
        assert!(line_echoes_value("prefix sk-key suffix", "sk-key"));
        assert!(line_echoes_value(
            "part-two echoed",
            "part-one\n part-two \n"
        ));
        assert!(!line_echoes_value("Invalid API key", "sk-key"));
        assert!(!line_echoes_value("anything", "  \n\t\n"));
    }
}
