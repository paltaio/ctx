//! The claude engine adapter: builds `claude -p` turn execs and
//! normalizes the CLI's stream-json output.
//!
//! Turns run headless with the tool allowlist and `--permission-mode
//! dontAsk`, so native tools execute without prompts; the engine's own
//! subagent and workflow tools stay on and allowlisted, while
//! `AskUserQuestion` and `ExitPlanMode` are disallowed so questions go
//! through the harness helpers. Under `dangerous_commands = "ask"` the
//! mode is `default` instead, and the engine's `Bash` asks reach a
//! `PermissionRequest` hook that turns each into a ctx approval. The
//! prompt rides on stdin. Each exec loads at most one `--settings` file,
//! the per-agent settings file: the `[engines.claude.settings]` surface
//! ([`ClaudeSettings`]), the context ladder's steer hook, and the ask
//! mode's permission hook ride it as disjoint tenants, since the flag is
//! last-wins whole-file replacement and never composes.
//!
//! First turns mint a fresh session id and pass it as `--session-id`, so
//! the engine session is known from the exec's argv before the stream
//! confirms it; the parser re-harvests the id from every streamed message
//! that carries one, which is the authoritative source.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

use ctx_engine::{
    AccountInfo, AuthStatus, Compaction, Engine, EngineError, EngineId, ExecSpec, ForkPrefix,
    HealthReport, IoStep, LOGIN_CREDENTIAL_POLL, LOGIN_EXIT_GRACE, LOGIN_SILENCE_TIMEOUT, LoginCtx,
    LoginEnv, LoginFlow, LoginInputs, LoginIoOutcome, LoginPromptDetail, LoginSink, ModelInfo,
    NativeEnd, NativeOp, OverloadSignal, PermissionHook, Profile, ProfileAuth, RateLimitSignal,
    Sandbox, SessionFile, SettingsFile, ShadowEntry, SilenceDeadline, SteerAdvert, SteerClass,
    SteerFiles, StopCause, ToolSurface, TurnEnd, TurnOutcome, TurnParser, TurnSpec, TurnUsage,
    UNRECOGNIZED_OUTPUT, UsageInfo, credentials_fresh, credentials_mtime, degraded, error_message,
    failed, line_echoes_value, nonempty, now_unix_ms, oauth_status, proxy_env,
    read_credentials_json, remove_credentials_file, rfc3339_utc, run_login_scaffold, unsupported,
    uuid_v4,
};
use ctx_image::cache::CLAUDE_PIN;
use ctx_image::config::EngineSettingsConfig;
use ctx_sandbox::{ExecHandle, SandboxError, SandboxId};
use ctx_wire::kits::{McpServer, McpTransport, ResolvedKit};
use ctx_wire::wire::{
    AgentInput, AgentModelDiverged, AgentReasoning, AgentText, DenialKind, EngineAttempt, Event,
    Log, TaskPhase, TaskUpdate, TaskUsage, ToolDenied, ToolFinished, ToolStarted, error_chain,
};

use crate::codex_text;
use crate::helpers::{Reply, clear_stop, is_bare_tool_name, set_stop, turn_usage};

pub const ENGINE_ID: &str = "claude";

/// The claude CLI's fixed path inside the sandbox: the pinned version's
/// cache directory mounts read-only at `/ctx/engine-bin/claude`.
const BIN: &str = "/ctx/engine-bin/claude/claude";

/// Everything claude writes under `CLAUDE_CONFIG_DIR` besides the
/// profile-owned credential artifacts (`.credentials.json`,
/// `.claude.json`, `backups/`). Shadowing `rm-guard` also keeps the CLI
/// from installing its own `rm` wrapper ahead of ctx's guard on `PATH`.
const SHADOW: &[ShadowEntry] = &[
    ShadowEntry::dir("projects"),
    ShadowEntry::dir("sessions"),
    ShadowEntry::dir("session-env"),
    ShadowEntry::dir("shell-snapshots"),
    ShadowEntry::dir("statsig"),
    ShadowEntry::dir("telemetry"),
    ShadowEntry::dir("logs"),
    ShadowEntry::dir("file-history"),
    ShadowEntry::dir("debug"),
    ShadowEntry::dir("plans"),
    ShadowEntry::dir("plugins"),
    ShadowEntry::dir("rm-guard"),
    ShadowEntry::file("history.jsonl"),
    ShadowEntry::file(".last-cleanup"),
];

/// Containment tools removed from the model's context outright, on
/// every exec.
const DISALLOWED_TOOLS: [&str; 2] = ["AskUserQuestion", "ExitPlanMode"];

/// The shipped default `permissions.deny` list: the CLI's own
/// harness-shaped surfaces, which compete with the ctx harness or
/// depend on a persistent or connected engine process the per-turn
/// exec model never provides. A configured `deny` replaces it
/// wholesale.
const DEFAULT_DENY: [&str; 13] = [
    "EnterPlanMode",
    "ExitPlanMode",
    "AskUserQuestion",
    "SendMessage",
    "ListAgents",
    "PushNotification",
    "RemoteTrigger",
    "ReportFindings",
    "ScheduleWakeup",
    "CronCreate",
    "CronDelete",
    "CronList",
    "Monitor",
];

/// Authored `autoCompactWindow` setting: keeps the CLI from auto-compacting
/// 1M-window models near 400K before the context ladder fires. The CLI
/// clamps the value to the served model's window, and profile env
/// `CLAUDE_CODE_AUTO_COMPACT_WINDOW` overrides it.
const AUTO_COMPACT_WINDOW: u64 = 1_000_000;

/// The built-in `outputStyle` names at the pinned CLI, matched
/// case-sensitively. The CLI takes an unknown name without error and
/// runs on the default prompt, so config load refuses it instead.
const OUTPUT_STYLES: [&str; 4] = ["Concise", "Explanatory", "Learning", "Proactive"];

/// The standard allowlist: native tools granted permission to run
/// without prompts. A definition `tools` list narrows within it.
/// `Task` and `Agent` name the same subagent tool; both ride the list
/// so a pin bump flipping the registered name cannot drop the grant,
/// and a definition must omit both for the surface to go away.
const ALLOWED_TOOLS: [&str; 12] = [
    "Bash",
    "Read",
    "Write",
    "Edit",
    "Glob",
    "Grep",
    "WebSearch",
    "WebFetch",
    "TodoWrite",
    "Task",
    "Agent",
    "Workflow",
];

/// The CLI's shell-timeout env knobs, set per exec from the turn's
/// `tool_timeout_s` and declared reserved.
const BASH_TIMEOUT_ENV_KEYS: [&str; 2] = ["BASH_DEFAULT_TIMEOUT_MS", "BASH_MAX_TIMEOUT_MS"];

/// Where the session's claude engine-state dir mounts in the sandbox:
/// the in-container home of the files [`ClaudeEngine::session_files`]
/// authors, referenced from the turn argv.
const ENGINE_STATE_MOUNT: &str = "/ctx/engine/claude";

/// The kit MCP config file authored into the engine-state dir and
/// passed via `--mcp-config`.
const MCP_CONFIG_FILE: &str = "mcp.json";

/// The engine-state subdirectory kit plugins are authored under; keeping
/// it distinct from the shadowed `plugins/` directory prevents a kit
/// plugin from colliding with CLI plugin store entries.
const PLUGINS_DIR: &str = "kit-plugins";

/// The shim binary baked into the sandbox image; the steer hook command
/// executes it directly.
const SHIM_BIN: &str = "/usr/local/bin/ctx-shim";

/// Where the session run dir mounts in the sandbox: the steer files'
/// in-container home.
const SOCK_MOUNT: &str = "/ctx/sock";

/// The credential artifact a login writes into the profile.
const CREDENTIALS_FILE: &str = ".credentials.json";

/// The CLI's config file in the profile; a login records the account
/// identity in it.
const CONFIG_FILE: &str = ".claude.json";

/// The hosts a login flow's OAuth exchange may reach: the disposable
/// login sandbox's whole egress allowlist.
const AUTH_DOMAINS: [&str; 5] = [
    "claude.com",
    "platform.claude.com",
    "claude.ai",
    "console.anthropic.com",
    "api.anthropic.com",
];

/// The output line carrying a login URL, printed on startup and again
/// after each rejected code, so every occurrence re-prompts the
/// operator. The link either follows on the same line or lands on the
/// next non-empty line.
const URL_MARKER: &str = "If the browser didn't open, visit:";

/// What the operator is told alongside each login URL.
const LOGIN_INSTRUCTIONS: &str = "Open the link, authorize, then paste the code below.";

/// The provider's OAuth usage endpoint: the quota source behind the
/// CLI's own `/usage` screen. Undocumented; community-mapped and may
/// change without notice, so callers get the payload unnormalized.
const USAGE_URL: &str = "https://api.anthropic.com/api/oauth/usage";

/// The beta header the OAuth endpoints require.
const OAUTH_BETA: &str = "oauth-2025-04-20";

/// The provider's model catalog endpoint, scoped by the OAuth token to
/// the models the account can serve.
const MODELS_URL: &str = "https://api.anthropic.com/v1/models";

/// The API version header the models endpoint requires.
const API_VERSION: &str = "2023-06-01";

/// The most model pages one listing follows before giving up; a cursor
/// that never exhausts is a provider bug, not a reason to loop.
const MODELS_MAX_PAGES: usize = 16;

/// The usage endpoint buckets requests by `User-Agent`: a `claude-code/*`
/// agent gets the CLI's generous limit, anything else an aggressively
/// rate-limited bucket that returns persistent 429s. The version is read
/// from a turn's init line ([`ClaudeEngine::cli_version`]); this bootstrap
/// value stands in only until the first turn reports the real one.
const FALLBACK_CLI_VERSION: &str = "2.1.358";

/// Connect and total bounds on a usage request.
const USAGE_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const USAGE_TIMEOUT: Duration = Duration::from_secs(30);

/// How long a fetched usage report is served from cache before a profile
/// is refetched. A failed fetch is remembered for the same span: within
/// it the profile is not re-fetched, and callers get the last good
/// reading when one exists or the remembered error otherwise. The
/// background poller refreshes each logged-in profile once per window,
/// spreading the requests across it; `usage` reads serve the cached
/// value within it.
pub const USAGE_WINDOW: Duration = Duration::from_mins(5);

/// Least gap between two outbound usage requests. All callers pass
/// through one gate, so concurrent reads and the poller fetch one at a
/// time, spaced, instead of hitting the rate-limited endpoint at once.
const USAGE_MIN_SPACING: Duration = Duration::from_millis(750);

/// The sidechain transcript root under the session's engine-state dir:
/// the engine's `projects/<cwd-slug>` for the fixed `/workspace` cwd,
/// reached host-side through the profile's shadow-home symlinks.
const TRANSCRIPT_ROOT: &str = "projects/-workspace";

/// The main-conversation transcript path for a native session id,
/// relative to the engine-state dir.
fn transcript_rel(native_id: &str) -> PathBuf {
    Path::new(TRANSCRIPT_ROOT).join(format!("{native_id}.jsonl"))
}

/// The context window for `[1m]` model names and the default window for
/// current aliases, 5.x models, and unrecognized model ids.
const WINDOW_1M: u64 = 1_000_000;

/// The context window for `claude-haiku-4-5` and its dated ids.
const WINDOW_200K: u64 = 200_000;

/// The context window when neither the map, a name rule, nor a
/// configured default names one.
const WINDOW_DEFAULT: u64 = WINDOW_1M;

/// Whether a model id names the 200K haiku 4.5 family.
fn is_200k_model(model: &str) -> bool {
    model == "claude-haiku-4-5" || model.starts_with("claude-haiku-4-5-")
}

/// The engine-native settings surface from `[engines.claude.settings]`:
/// a `permissions.deny` list of bare tool names, the engine disable
/// switches, and an output style, rendered into the per-agent settings
/// file every turn exec loads via `--settings`. A bare-name deny entry
/// removes its tool from the model's context and beats the
/// `--allowedTools` grant, the same removal semantics as the
/// `--disallowedTools` argv beside it.
#[derive(Debug, Clone, PartialEq, Eq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "the closed switch table: independent config keys, not a state machine"
)]
pub struct ClaudeSettings {
    deny: Vec<String>,
    disable_bundled_skills: bool,
    disable_workflows: bool,
    disable_remote_control: bool,
    disable_claude_ai_connectors: bool,
    disable_artifact: bool,
    output_style: Option<String>,
}

impl Default for ClaudeSettings {
    /// The shipped surface: the default deny list and remote control
    /// blocked, every other switch off.
    fn default() -> Self {
        Self {
            deny: DEFAULT_DENY.map(str::to_owned).to_vec(),
            disable_bundled_skills: false,
            disable_workflows: false,
            disable_remote_control: true,
            disable_claude_ai_connectors: false,
            disable_artifact: false,
            output_style: None,
        }
    }
}

impl ClaudeSettings {
    /// Validates and builds the surface from `[engines.claude.settings]`.
    /// Deny entries must be bare tool names (`[A-Za-z][A-Za-z0-9_]*`):
    /// a scoped rule like `Bash(rm *)` leaves the tool in context with
    /// an unverified invocation-time denial shape, and a
    /// standard-allowlist tool is not this knob's job to remove -
    /// per-agent narrowing is a definition `tools` list. Duplicates
    /// collapse; unknown names stay legal, since the deny surface is
    /// pin-fluid and legitimate entries name tools outside the
    /// documented surface. A configured `deny` replaces the shipped
    /// default wholesale; an empty list means no deny entries.
    /// `output_style` must name one of [`OUTPUT_STYLES`]. A key another
    /// engine's surface owns is refused naming this engine.
    ///
    /// # Errors
    ///
    /// Returns the rejected entry's failure, for the caller to fail
    /// config load with.
    pub fn from_config(config: &EngineSettingsConfig) -> Result<Self, String> {
        const SETTINGS_KEYS: [&str; 7] = [
            "deny",
            "disable_bundled_skills",
            "disable_workflows",
            "disable_remote_control",
            "disable_claude_ai_connectors",
            "disable_artifact",
            "output_style",
        ];
        for key in config.set_keys() {
            if !SETTINGS_KEYS.contains(&key) {
                return Err(format!(
                    "[engines.claude.settings] key {key:?} is not a claude settings key"
                ));
            }
        }
        if let Some(style) = &config.output_style
            && !OUTPUT_STYLES.contains(&style.as_str())
        {
            return Err(format!(
                "[engines.claude.settings] output_style {style:?} is not one of \
                 Concise, Explanatory, Learning, Proactive"
            ));
        }
        let deny = match &config.deny {
            None => DEFAULT_DENY.map(str::to_owned).to_vec(),
            Some(entries) => {
                let mut deny: Vec<String> = Vec::new();
                for entry in entries {
                    if !is_bare_tool_name(entry) {
                        return Err(format!(
                            "[engines.claude.settings] deny entry {entry:?} is not a bare \
                             tool name"
                        ));
                    }
                    if ALLOWED_TOOLS.contains(&entry.as_str()) {
                        return Err(format!(
                            "[engines.claude.settings] deny entry {entry:?} names a \
                             standard-allowlist tool; narrow per agent with a definition \
                             tools list instead"
                        ));
                    }
                    if !deny.iter().any(|kept| kept == entry) {
                        deny.push(entry.clone());
                    }
                }
                deny
            }
        };
        Ok(Self {
            deny,
            disable_bundled_skills: config.disable_bundled_skills,
            disable_workflows: config.disable_workflows,
            disable_remote_control: config.disable_remote_control.unwrap_or(true),
            disable_claude_ai_connectors: config.disable_claude_ai_connectors,
            disable_artifact: config.disable_artifact,
            output_style: config.output_style.clone(),
        })
    }

    /// The deny list as rendered, for assertions.
    pub fn deny(&self) -> &[String] {
        &self.deny
    }

    fn tenants(&self, budget_armed: bool) -> Map<String, Value> {
        let mut tenants = Map::new();
        if budget_armed {
            tenants.insert("autoCompactWindow".to_owned(), json!(AUTO_COMPACT_WINDOW));
        }
        if !self.deny.is_empty() {
            tenants.insert("permissions".to_owned(), json!({ "deny": self.deny }));
        }
        for (key, on) in [
            ("disableBundledSkills", self.disable_bundled_skills),
            ("disableWorkflows", self.disable_workflows),
            ("disableRemoteControl", self.disable_remote_control),
            (
                "disableClaudeAiConnectors",
                self.disable_claude_ai_connectors,
            ),
            ("disableArtifact", self.disable_artifact),
        ] {
            if on {
                tenants.insert(key.to_owned(), Value::Bool(true));
            }
        }
        if let Some(style) = &self.output_style {
            tenants.insert("outputStyle".to_owned(), Value::String(style.clone()));
        }
        tenants
    }
}

/// The ask mode's `hooks.PermissionRequest` entry: every `Bash` ask
/// runs `ctx-shim permission`, which raises a `native_tool` approval
/// and prints the answer as the hook's decision. Other tools have no
/// matching hook, so their asks are denied at once.
fn permission_hook(hook: PermissionHook) -> Value {
    json!([{
        "matcher": "Bash",
        "hooks": [{
            "type": "command",
            "command": format!("{SHIM_BIN} permission"),
            "timeout": hook.timeout_s,
        }],
    }])
}

/// The per-agent settings file's name in the session run dir; one file
/// per agent whatever mix of tenants it carries.
fn settings_name(agent: &str) -> String {
    format!("settings-{agent}.json")
}

/// The claude engine adapter.
#[derive(Debug, Clone, Default)]
pub struct ClaudeEngine {
    /// Model string to context window in tokens, matched exactly; the
    /// `[1m]` rule covers unmatched names.
    windows: BTreeMap<String, u64>,
    /// Window for models the map and the `[1m]` rule both miss; absent,
    /// [`WINDOW_DEFAULT`] stands.
    default_window: Option<u64>,
    /// The engine-native settings surface rendered into every agent's
    /// settings file; the shipped default unless config replaces it.
    settings: ClaudeSettings,
    /// The wiring login flows run against; without it login is
    /// unsupported.
    login: Option<LoginEnv>,
    /// Overrides [`USAGE_URL`]; tests point it at a local origin.
    usage_url: Option<String>,
    /// Overrides [`MODELS_URL`]; tests point it at a local origin.
    models_url: Option<String>,
    /// Overrides [`USAGE_WINDOW`]; tests shrink it.
    usage_window: Option<Duration>,
    /// Serializes and caches usage requests across all clones so the
    /// endpoint is never hit concurrently or faster than it allows.
    usage_gate: Arc<UsageGate>,
    /// The claude CLI version last reported on a turn's init line, shared
    /// across clones. Drives the usage `User-Agent`; `None` until the
    /// first turn, when [`FALLBACK_CLI_VERSION`] stands in.
    cli_version: Arc<std::sync::Mutex<Option<String>>>,
}

/// The shared throttle behind [`ClaudeEngine::usage`]: one request at a
/// time, spaced by [`USAGE_MIN_SPACING`], with a per-profile cache read
/// back within [`USAGE_WINDOW`]. Failed fetches are cached for the same
/// window, so a profile that cannot be read is not hammered. The mutex
/// is `tokio`'s because the guarded section awaits the network call -
/// that is what serializes callers.
#[derive(Debug, Default)]
struct UsageGate {
    inner: tokio::sync::Mutex<GateState>,
}

#[derive(Debug, Default)]
struct GateState {
    /// Last good report per profile key, with the instant it was fetched.
    cache: std::collections::HashMap<String, (std::time::Instant, UsageInfo)>,
    /// Last failed fetch per profile key. Cleared by the next successful
    /// fetch.
    errors: std::collections::HashMap<String, UsageFailure>,
    /// When the last outbound request started, for spacing.
    last_call: Option<std::time::Instant>,
}

/// One remembered usage-fetch failure.
#[derive(Debug)]
struct UsageFailure {
    /// When the fetch failed.
    at: std::time::Instant,
    /// The credentials file's mtime when the fetch failed, `None` when
    /// it was unreadable. A logged-in turn or a fresh login rewrites the
    /// file, and the changed mtime expires the entry early: renewed
    /// credentials deserve a fresh attempt.
    credentials_mtime: Option<std::time::SystemTime>,
    /// The failure message the error is rebuilt from.
    message: String,
}

impl ClaudeEngine {
    /// Builds the claude adapter.
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds the adapter with a model-to-window map from
    /// `[engines.claude].windows`.
    pub fn with_windows(windows: BTreeMap<String, u64>) -> Self {
        Self {
            windows,
            ..Self::default()
        }
    }

    /// Sets the window for models the map and the `[1m]` rule both miss,
    /// from `[engines.claude].default_window`.
    #[must_use]
    pub fn with_default_window(mut self, window: u64) -> Self {
        self.default_window = Some(window);
        self
    }

    /// Sets the engine-native settings surface from
    /// `[engines.claude.settings]`.
    #[must_use]
    pub fn with_settings(mut self, settings: ClaudeSettings) -> Self {
        self.settings = settings;
        self
    }

    /// Arms login flows with the core wiring they run against.
    #[must_use]
    pub fn with_login(mut self, env: LoginEnv) -> Self {
        self.login = Some(env);
        self
    }

    /// Points usage requests at `url` instead of the provider endpoint.
    #[doc(hidden)]
    #[must_use]
    pub fn with_usage_url(mut self, url: String) -> Self {
        self.usage_url = Some(url);
        self
    }

    /// Points model listings at `url` instead of the provider endpoint.
    #[doc(hidden)]
    #[must_use]
    pub fn with_models_url(mut self, url: String) -> Self {
        self.models_url = Some(url);
        self
    }

    /// Shrinks the usage cache window from [`USAGE_WINDOW`].
    #[doc(hidden)]
    #[must_use]
    pub fn with_usage_window(mut self, window: Duration) -> Self {
        self.usage_window = Some(window);
        self
    }

    /// How long both good readings and failures are served from cache.
    fn cache_window(&self) -> Duration {
        self.usage_window.unwrap_or(USAGE_WINDOW)
    }

    /// The remembered failure for `key`, when its last fetch failed
    /// within the cache window and the profile's credentials are
    /// unchanged since. Credentials whose mtime moved (or appeared, or
    /// vanished) expire the entry so the next read fetches fresh.
    async fn cached_error(
        &self,
        state: &GateState,
        key: &str,
        credentials: &Path,
    ) -> Option<String> {
        let failure = state.errors.get(key)?;
        if failure.at.elapsed() >= self.cache_window() {
            return None;
        }
        if credentials_mtime(credentials).await != failure.credentials_mtime {
            return None;
        }
        Some(failure.message.clone())
    }

    /// Refreshes one profile's usage regardless of how fresh its cached
    /// reading is, storing the result on success and leaving the cached
    /// value in place on error. A fetch that failed within the cache
    /// window is not retried: the remembered error comes back without a
    /// request. The background poller drives this; a rate-limited
    /// profile therefore keeps its last good reading.
    #[doc(hidden)]
    pub async fn refresh_usage(&self, p: &Profile) -> Result<(), EngineError> {
        let key = p.dir.to_string_lossy().into_owned();
        let credentials = p.dir.join(CREDENTIALS_FILE);
        let mut state = self.usage_gate.inner.lock().await;
        if let Some(message) = self.cached_error(&state, &key, &credentials).await {
            return Err(failed(message));
        }
        self.spaced_fetch(&mut state, &key, &credentials)
            .await
            .map(|_| ())
    }

    /// Applies the min-spacing, fetches, and stores the outcome either
    /// way: a good reading replaces the profile's cached report and
    /// clears its remembered failure, a failed fetch is remembered so
    /// the profile is not retried within the window. The gate lock is
    /// held (passed as `state`) so callers serialize.
    async fn spaced_fetch(
        &self,
        state: &mut GateState,
        key: &str,
        credentials: &Path,
    ) -> Result<UsageInfo, EngineError> {
        if let Some(last) = state.last_call
            && let Some(wait) = USAGE_MIN_SPACING.checked_sub(last.elapsed())
        {
            tokio::time::sleep(wait).await;
        }
        state.last_call = Some(std::time::Instant::now());
        match self.fetch_usage(credentials).await {
            Ok(info) => {
                state.errors.remove(key);
                state
                    .cache
                    .insert(key.to_owned(), (std::time::Instant::now(), info.clone()));
                Ok(info)
            }
            Err(e) => {
                let failure = UsageFailure {
                    at: std::time::Instant::now(),
                    credentials_mtime: credentials_mtime(credentials).await,
                    message: error_message(&e),
                };
                state.errors.insert(key.to_owned(), failure);
                Err(e)
            }
        }
    }

    /// One usage request against the provider, uncached and ungated: the
    /// gate in [`usage`](Engine::usage) owns caching and serialization.
    async fn fetch_usage(&self, credentials: &Path) -> Result<UsageInfo, EngineError> {
        let token = read_access_token(credentials).await?;
        ctx_image::cache::ensure_tls_provider();
        let client = reqwest::Client::builder()
            .connect_timeout(USAGE_CONNECT_TIMEOUT)
            .timeout(USAGE_TIMEOUT)
            .build()
            .map_err(|e| failed(format!("http client failed: {e}")))?;
        let url = self.usage_url.as_deref().unwrap_or(USAGE_URL);
        let version = self
            .cli_version
            .lock()
            .ok()
            .and_then(|v| v.clone())
            .unwrap_or_else(|| FALLBACK_CLI_VERSION.to_owned());
        let response = client
            .get(url)
            .bearer_auth(token)
            .header("anthropic-beta", OAUTH_BETA)
            .header(
                reqwest::header::USER_AGENT,
                format!("claude-code/{version}"),
            )
            .send()
            .await
            .map_err(|e| failed(format!("usage request failed: {e}")))?;
        let status = response.status();
        if status == reqwest::StatusCode::UNAUTHORIZED || status == reqwest::StatusCode::FORBIDDEN {
            return Err(failed(format!(
                "usage request refused ({status}); the access token is stale - run a turn or log in again"
            )));
        }
        if !status.is_success() {
            return Err(failed(format!("usage request answered {status}")));
        }
        let body = response
            .bytes()
            .await
            .map_err(|e| failed(format!("usage response failed: {e}")))?;
        let detail: Value =
            serde_json::from_slice(&body).map_err(|_| failed("usage response is not json"))?;
        Ok(UsageInfo {
            detail,
            fetched_at: now_unix_ms(),
        })
    }

    /// Lists the account's models from the provider, following the
    /// endpoint's cursor pagination until `has_more` clears. Uncached:
    /// callers fetch on demand.
    async fn fetch_models(&self, credentials: &Path) -> Result<Vec<ModelInfo>, EngineError> {
        let token = read_access_token(credentials).await?;
        ctx_image::cache::ensure_tls_provider();
        let client = reqwest::Client::builder()
            .connect_timeout(USAGE_CONNECT_TIMEOUT)
            .timeout(USAGE_TIMEOUT)
            .build()
            .map_err(|e| failed(format!("http client failed: {e}")))?;
        let url = self.models_url.as_deref().unwrap_or(MODELS_URL);
        let mut models = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let mut after_id: Option<String> = None;
        for page_index in 1..=MODELS_MAX_PAGES {
            // The cursor is a provider-issued model id, URL-safe as is.
            let page_url = match &after_id {
                Some(cursor) => format!("{url}?after_id={cursor}"),
                None => url.to_owned(),
            };
            let response = client
                .get(page_url)
                .bearer_auth(&token)
                .header("anthropic-beta", OAUTH_BETA)
                .header("anthropic-version", API_VERSION)
                .send()
                .await
                .map_err(|e| failed(format!("models request failed: {e}")))?;
            let status = response.status();
            if status == reqwest::StatusCode::UNAUTHORIZED
                || status == reqwest::StatusCode::FORBIDDEN
            {
                return Err(failed(format!(
                    "models request refused ({status}); the access token is stale - run a turn or log in again"
                )));
            }
            if !status.is_success() {
                return Err(failed(format!("models request answered {status}")));
            }
            let body = response
                .bytes()
                .await
                .map_err(|e| failed(format!("models response failed: {e}")))?;
            let page: ModelsPage = serde_json::from_slice(&body)
                .map_err(|_| failed("models response is not the expected json"))?;
            // Pages are deduplicated by id, so a provider that repeats
            // entries across pages cannot repeat them in the catalog.
            for entry in page.data {
                if seen.insert(entry.id.clone()) {
                    models.push(ModelInfo {
                        id: entry.id,
                        display_name: entry.display_name,
                    });
                }
            }
            // A page that reports more but names no fresh cursor cannot
            // be followed; return what arrived.
            match page.last_id.filter(|_| page.has_more) {
                Some(cursor) if after_id.as_deref() != Some(cursor.as_str()) => {
                    if page_index == MODELS_MAX_PAGES {
                        tracing::warn!(
                            pages = MODELS_MAX_PAGES,
                            "model listing hit the page cap with more reported; the catalog is truncated"
                        );
                        break;
                    }
                    after_id = Some(cursor);
                }
                _ => break,
            }
        }
        Ok(models)
    }
}

/// The turn's `--allowedTools` and `--disallowedTools` values.
///
/// `--allowedTools` grants permission without narrowing the tool
/// surface, while `--disallowedTools` entries are removed from
/// context outright. A definition `tools` list therefore narrows
/// through removal: it becomes the allowlist, every standard
/// allowlist tool outside it moves onto the disallow argv, and
/// the containment entries stay appended - the restriction can
/// only narrow this surface, never widen it.
fn tool_lists(t: &TurnSpec) -> (String, String) {
    let (mut allowed, disallowed) = match &t.tools {
        Some(tools) => {
            let mut disallowed: Vec<&str> = DISALLOWED_TOOLS.to_vec();
            disallowed.extend(
                ALLOWED_TOOLS
                    .iter()
                    .filter(|tool| !tools.iter().any(|kept| kept == *tool)),
            );
            (tools.join(","), disallowed.join(","))
        }
        None => (ALLOWED_TOOLS.join(","), DISALLOWED_TOOLS.join(",")),
    };
    // Under dontAsk an MCP tool call is denied unless allowlisted;
    // one per-server `mcp__<name>` entry admits every tool the
    // server exposes. The entries ride beside the standard surface
    // and are orthogonal to a definition `tools` list, which
    // narrows the native tools only.
    for server in t.kit.iter().flat_map(|kit| &kit.manifest.mcp) {
        if !allowed.is_empty() {
            allowed.push(',');
        }
        let _ = write!(allowed, "mcp__{}", server.name);
    }
    (allowed, disallowed)
}

#[async_trait]
impl Engine for ClaudeEngine {
    fn id(&self) -> EngineId {
        EngineId::new(ENGINE_ID)
    }

    /// The built-in pin itself: the argv, the authored settings, and the
    /// shadow entries fit that version and no older one.
    fn min_version(&self) -> Option<&'static str> {
        Some(CLAUDE_PIN)
    }

    fn steer_advert(&self) -> SteerAdvert {
        // One process per turn: a steered text joins the send queue and
        // runs as the next turn's stdin prompt. No channel addresses a
        // native child, so native targets have no steer path.
        SteerAdvert {
            main: Some(SteerClass::Queued),
            native: None,
        }
    }

    fn provider_domains(&self) -> Vec<String> {
        [
            "api.anthropic.com",
            "claude.ai",
            "platform.claude.com",
            "downloads.claude.ai",
        ]
        .map(str::to_owned)
        .to_vec()
    }

    fn turn_command(&self, t: &TurnSpec) -> ExecSpec {
        let mut argv: Vec<String> = [
            BIN,
            "-p",
            "--output-format",
            "stream-json",
            "--verbose",
            "--include-partial-messages",
        ]
        .map(str::to_owned)
        .to_vec();
        // A stored id that is not a UUID cannot be resumed; the turn
        // starts a fresh engine session and the parser harvests its id.
        if let Some(session) = t.engine_session.as_deref().filter(|s| is_uuid(s)) {
            argv.push("--resume".to_owned());
            argv.push(session.to_owned());
        } else {
            argv.push("--session-id".to_owned());
            argv.push(uuid_v4());
        }
        let (allowed, disallowed) = tool_lists(t);
        argv.extend(
            [
                "--disallowedTools",
                &disallowed,
                "--allowedTools",
                &allowed,
                "--permission-mode",
                if t.native_ask { "default" } else { "dontAsk" },
                "--setting-sources",
                "",
                // Hidden flag setting the API `thinking.display` request
                // parameter; left unset, the API omits thinking text on
                // models whose default is `omitted` (Opus 4.7+), and the
                // empty blocks would feed `agent.reasoning` nothing.
                "--thinking-display",
                "summarized",
                // Rebuild the system prompt and tool definitions on every
                // request; the CLI otherwise replays the first request's
                // copy on resume, and the per-exec prologue and shell
                // timeout would stop reaching the model.
                "--system-prompt-snapshot",
                "off",
                // Permit resuming an engine session under another account
                // or API key after a failover or profile switch.
                "--allow-account-switch",
                "--model",
                &t.model,
            ]
            .map(str::to_owned),
        );
        // Kit servers ride the authored MCP config, an explicit flag
        // source that `--setting-sources ""` leaves live; the strict
        // flag keeps settings- and workspace-sourced servers inert as
        // defense in depth. Kit skills ride the authored plugin, whose
        // skills surface as `<kit>:<skill>` through the native `Skill`
        // tool with no allowlist entry.
        if let Some(kit) = &t.kit {
            if !kit.manifest.mcp.is_empty() {
                argv.push("--mcp-config".to_owned());
                argv.push(format!("{ENGINE_STATE_MOUNT}/{MCP_CONFIG_FILE}"));
                argv.push("--strict-mcp-config".to_owned());
            }
            if kit.manifest.skills.iter().any(|s| s.for_engine("claude")) {
                argv.push("--plugin-dir".to_owned());
                argv.push(format!("{ENGINE_STATE_MOUNT}/{PLUGINS_DIR}/{}", kit.name));
            }
        }
        if let Some(effort) = &t.effort {
            argv.push("--effort".to_owned());
            argv.push(effort.clone());
        }
        // The definition's per-agent extra appends after the session's
        // own, which the prologue already carries.
        let append = match (&t.prologue, &t.system_prompt_extra) {
            (Some(prologue), Some(extra)) => Some(format!("{prologue}\n\n{extra}")),
            (Some(prologue), None) => Some(prologue.clone()),
            (None, Some(extra)) => Some(extra.clone()),
            (None, None) => None,
        };
        if let Some(append) = append {
            argv.push("--append-system-prompt".to_owned());
            argv.push(append);
        }
        // The one exception to `--setting-sources ""`: the host-authored
        // merged per-agent settings file, carrying the settings surface,
        // the ladder's delivery hook, and the ask mode's permission hook
        // as disjoint tenants.
        if let Some(settings) = &t.settings {
            argv.push("--settings".to_owned());
            argv.push(settings.clone());
        }
        if let Some(max_turns) = t.max_turns {
            argv.push("--max-turns".to_owned());
            argv.push(max_turns.to_string());
        }
        if let Some(budget) = t.max_budget_usd {
            argv.push("--max-budget-usd".to_owned());
            argv.push(budget.to_string());
        }
        let mut env = claude_env();
        // Both variables at the same value make a hard per-call ceiling:
        // the default binds calls without a model-supplied timeout, and
        // the max clamps the rest.
        let timeout_ms = t.tool_timeout_s.saturating_mul(1000).to_string();
        for key in BASH_TIMEOUT_ENV_KEYS {
            env.push((key.to_owned(), timeout_ms.clone()));
        }
        ExecSpec::Sandbox {
            argv,
            env,
            cwd: Some("/workspace".to_owned()),
            stdin: Some(t.prompt.clone()),
            interactive: false,
            tty: false,
        }
    }

    fn parser(&self) -> Box<dyn TurnParser> {
        Box::new(ClaudeParser {
            version_sink: Some(Arc::clone(&self.cli_version)),
            ..ClaudeParser::default()
        })
    }

    fn turn_parser(&self, t: &TurnSpec) -> Box<dyn TurnParser> {
        Box::new(ClaudeParser {
            version_sink: Some(Arc::clone(&self.cli_version)),
            usage_baseline: t.usage_baseline.clone(),
            note_missing_baseline: t.usage_baseline.is_none()
                && t.engine_session.as_deref().is_some_and(is_uuid),
            ..ClaudeParser::default()
        })
    }

    fn tool_surface(&self) -> Option<ToolSurface> {
        Some(ToolSurface {
            standard: &ALLOWED_TOOLS,
            containment: &DISALLOWED_TOOLS,
        })
    }

    fn context_window(&self, model: &str) -> Option<u64> {
        if let Some(window) = self.windows.get(model) {
            return Some(*window);
        }
        if model.ends_with("[1m]") {
            return Some(WINDOW_1M);
        }
        if is_200k_model(model) {
            return Some(WINDOW_200K);
        }
        Some(self.default_window.unwrap_or(WINDOW_DEFAULT))
    }

    fn runtime_window(&self) -> bool {
        // Every turn-end `result` carries the served model's real window
        // as `modelUsage.<served>.contextWindow`; the ladder rescales to
        // it, correcting both a provider-forced model swap and the plain
        // name-derived under-window for a model the `windows` map misses.
        true
    }

    fn steer_files(&self, agent: &str, hook: Option<PermissionHook>) -> Option<SteerFiles> {
        // Per-agent names, greppable in the run dir: the settings file
        // registers a PostToolUse hook whose command carries the agent's
        // state and ack container paths in argv, so the shim needs no
        // environment and no agent-matching logic. The `--settings`
        // flag is last-wins whole-file replacement, so the hook and the
        // settings surface compose here into the one JSON object each
        // exec loads: the surface owns `permissions`, the switch keys,
        // and `outputStyle`, the ladder owns `hooks.PostToolUse`, the ask
        // mode owns `hooks.PermissionRequest`, and no key is shared.
        let settings_name = settings_name(agent);
        let state_name = format!("ladder-{agent}.state.json");
        let ack_name = format!("ladder-{agent}.ack.json");
        let command = format!("{SHIM_BIN} hook {SOCK_MOUNT}/{state_name} {SOCK_MOUNT}/{ack_name}");
        let mut hooks = Map::new();
        hooks.insert(
            "PostToolUse".to_owned(),
            json!([{
                "matcher": "*",
                "hooks": [{"type": "command", "command": command}],
            }]),
        );
        if let Some(hook) = hook {
            hooks.insert("PermissionRequest".to_owned(), permission_hook(hook));
        }
        let mut merged = self.settings.tenants(true);
        merged.insert("hooks".to_owned(), Value::Object(hooks));
        Some(SteerFiles {
            settings_container: format!("{SOCK_MOUNT}/{settings_name}"),
            settings_name,
            settings: Value::Object(merged).to_string(),
            state_name,
            ack_name,
        })
    }

    fn settings_file(
        &self,
        agent: &str,
        hook: Option<PermissionHook>,
        budget_armed: bool,
    ) -> Option<SettingsFile> {
        let mut tenants = self.settings.tenants(budget_armed);
        if let Some(hook) = hook {
            tenants.insert(
                "hooks".to_owned(),
                json!({ "PermissionRequest": permission_hook(hook) }),
            );
        }
        if tenants.is_empty() {
            return None;
        }
        let name = settings_name(agent);
        Some(SettingsFile {
            container: format!("{SOCK_MOUNT}/{name}"),
            content: Value::Object(tenants).to_string(),
            name,
        })
    }

    fn shadow_entries(&self) -> &'static [ShadowEntry] {
        SHADOW
    }

    fn session_files(
        &self,
        _prologue: Option<&str>,
        kit: Option<&ResolvedKit>,
        _auth: &ProfileAuth,
    ) -> Vec<SessionFile> {
        // The prologue rides `--append-system-prompt` and env auth needs
        // no authored config (the CLI honors the auth env vars
        // directly), so only a kit puts files here. Content is built
        // from the kit manifest alone: no profile or session env value
        // can reach an authored file.
        let Some(kit) = kit else {
            return Vec::new();
        };
        let mut files = Vec::new();
        if !kit.manifest.mcp.is_empty() {
            files.push(SessionFile {
                name: MCP_CONFIG_FILE.to_owned(),
                content: mcp_config_json(&kit.manifest.mcp),
            });
        }
        if kit.manifest.skills.iter().any(|s| s.for_engine("claude")) {
            files.push(SessionFile {
                name: format!("{PLUGINS_DIR}/{}/.claude-plugin/plugin.json", kit.name),
                content: format!("{}\n", json!({"name": kit.name})),
            });
        }
        files
    }

    fn kit_skills_dir(&self, kit_name: &str) -> Option<String> {
        Some(format!("{PLUGINS_DIR}/{kit_name}/skills"))
    }

    fn fork_transcript(&self, state_dir: &Path, native_id: &str) -> Option<PathBuf> {
        crate::plant::regular_file(state_dir, transcript_rel(native_id))
    }

    /// Plants the main-conversation transcript alone, under the
    /// preserved id and filename; resume never reads the sidechain
    /// subagent transcripts, so they are not copied.
    fn plant_fork(&self, prefix: &ForkPrefix, dst_state_dir: &Path) -> Result<String, EngineError> {
        crate::plant::plant_prefix(prefix, dst_state_dir)
    }

    fn guard_verified(&self) -> bool {
        true
    }

    fn ask_verified(&self) -> bool {
        true
    }

    fn reserved_env_keys(&self) -> Vec<String> {
        let mut keys: Vec<String> = claude_env().into_iter().map(|(key, _)| key).collect();
        keys.extend(BASH_TIMEOUT_ENV_KEYS.map(str::to_owned));
        keys
    }

    fn shell_ceiling_s(&self, tool_timeout_s: u64) -> Option<u64> {
        Some(tool_timeout_s)
    }

    fn reports_cost(&self) -> bool {
        // Every turn-end `result` carries `total_cost_usd`.
        true
    }

    fn required_auth_keys(&self) -> &'static [&'static str] {
        &[
            "ANTHROPIC_API_KEY",
            "CLAUDE_CODE_OAUTH_TOKEN",
            "ANTHROPIC_AUTH_TOKEN",
        ]
    }

    fn base_url_keys(&self) -> &'static [&'static str] {
        &["ANTHROPIC_BASE_URL"]
    }

    async fn login(&self, l: LoginCtx<'_>) -> Result<LoginFlow, EngineError> {
        if l.method != "oauth" {
            return Err(unsupported(&format!("login method {}", l.method)));
        }
        let Some(env) = self.login.clone() else {
            return Err(unsupported("login"));
        };
        // The sandbox mounts the pinned binary's cache directory, so a
        // missing version is fetched here; a failed fetch fails the
        // login request.
        let binary_dir = env
            .binaries
            .ensure("claude", &env.version, |line| {
                tracing::debug!(line, "login binary fetch");
            })
            .await
            .map_err(|e| EngineError::Failed {
                message: error_chain(&e),
            })?;
        let profile_dir = l.profile.dir.clone();
        let events = l.events;
        let mut input = l.input;
        let cancel = l.cancel;
        Ok(LoginFlow {
            task: Box::pin(async move {
                run_login_flow(
                    &env,
                    &binary_dir,
                    &profile_dir,
                    &events,
                    &mut input,
                    &cancel,
                )
                .await
            }),
        })
    }

    async fn auth_status(&self, p: &Profile) -> Result<AuthStatus, EngineError> {
        let path = p.dir.join(CREDENTIALS_FILE);
        let Some(creds) = read_credentials_json::<CredentialsFile>(&path).await? else {
            return Ok(AuthStatus::Unauthenticated);
        };
        let Some(oauth) = creds.claude_ai_oauth else {
            return Ok(AuthStatus::Unauthenticated);
        };
        let lapsed = matches!(oauth.expires_at, Some(expires_at) if expires_at <= now_unix_ms());
        Ok(oauth_status(lapsed, oauth.refresh_token.as_deref()))
    }

    async fn account(&self, p: &Profile) -> AccountInfo {
        let account = match read_credentials_json::<ConfigFile>(&p.dir.join(CONFIG_FILE)).await {
            Ok(Some(config)) => config.oauth_account,
            _ => None,
        };
        let (email, subscribed_since) = match account {
            Some(account) => (
                nonempty(account.email_address),
                nonempty(account.subscription_created_at),
            ),
            None => (None, None),
        };
        let oauth =
            match read_credentials_json::<CredentialsFile>(&p.dir.join(CREDENTIALS_FILE)).await {
                Ok(Some(creds)) => creds.claude_ai_oauth,
                _ => None,
            };
        let plan = oauth.and_then(|oauth| {
            nonempty(oauth.subscription_type).or_else(|| nonempty(oauth.rate_limit_tier))
        });
        // The provider exposes billing dates only to browser sessions,
        // so `paid_until` stays unknown.
        AccountInfo {
            email,
            plan,
            paid_until: None,
            subscribed_since,
        }
    }

    async fn models(&self, p: &Profile) -> Result<Vec<ModelInfo>, EngineError> {
        self.fetch_models(&p.dir.join(CREDENTIALS_FILE)).await
    }

    async fn usage(&self, p: &Profile) -> Result<UsageInfo, EngineError> {
        let key = p.dir.to_string_lossy().into_owned();
        let credentials = p.dir.join(CREDENTIALS_FILE);
        // Holding the gate across the fetch is deliberate: callers queue
        // here instead of hitting the endpoint together.
        let mut state = self.usage_gate.inner.lock().await;
        if let Some((at, info)) = state.cache.get(&key)
            && at.elapsed() < self.cache_window()
        {
            return Ok(info.clone());
        }
        // A failure within the window is also served from cache: the
        // last good reading when one exists, the remembered error
        // otherwise. Either way no new request goes out.
        if let Some(message) = self.cached_error(&state, &key, &credentials).await {
            return match state.cache.get(&key) {
                Some((_, info)) => Ok(info.clone()),
                None => Err(failed(message)),
            };
        }
        match self.spaced_fetch(&mut state, &key, &credentials).await {
            Ok(info) => Ok(info),
            // A rate-limited or stale refetch still serves the last good
            // reading; the error surfaces only when nothing was cached.
            Err(e) => match state.cache.get(&key) {
                Some((_, info)) => Ok(info.clone()),
                None => Err(e),
            },
        }
    }

    async fn logout(&self, p: &Profile) -> Result<(), EngineError> {
        remove_credentials_file(&p.dir.join(CREDENTIALS_FILE)).await?;
        // The gate's cached reading and remembered failure came from the
        // removed credentials; drop them so a later usage read fetches
        // fresh instead of reporting a logged-out profile's quota.
        let key = p.dir.to_string_lossy().into_owned();
        let mut state = self.usage_gate.inner.lock().await;
        state.cache.remove(&key);
        state.errors.remove(&key);
        Ok(())
    }

    async fn health(&self, _s: &dyn Sandbox) -> Result<HealthReport, EngineError> {
        Err(unsupported("health"))
    }
}

/// Reads the profile's OAuth access token. The value goes only into the
/// Authorization header of a provider request; it is never logged.
async fn read_access_token(path: &Path) -> Result<String, EngineError> {
    let creds = read_credentials_json::<CredentialsToken>(path)
        .await?
        .ok_or_else(|| {
            failed(format!(
                "no credentials at {}; log the profile in first",
                path.display()
            ))
        })?;
    creds
        .claude_ai_oauth
        .and_then(|oauth| oauth.access_token)
        .filter(|token| !token.is_empty())
        .ok_or_else(|| {
            failed(format!(
                "{} carries no access token; log the profile in first",
                path.display()
            ))
        })
}

/// The env every claude exec gets: the profile as home, the loopback
/// proxy bridge, the CLI's disable switches, the subagent depth pin,
/// `CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS=0` so background subagents and
/// workflows are not dropped 10 minutes after the last turn, and
/// `CLAUDE_CODE_RESTORE_CONFIG_FROM_BACKUP=1` so a torn `.claude.json`
/// recovers from backup instead of failing every turn on that profile.
/// `CLAUDE_CODE_MAX_SUBAGENT_SPAWN_DEPTH=1` keeps native subagents one
/// level under the turn's agent (a subagent cannot spawn its own).
/// `CLAUDE_CODE_DISABLE_SUBSTITUTION_RM_PROMPT=1` lets a recursive `rm`
/// on command-substitution output run: the CLI would otherwise ask for
/// approval, which `dontAsk` turns into a denial.
fn claude_env() -> Vec<(String, String)> {
    let mut env = vec![(
        "CLAUDE_CONFIG_DIR".to_owned(),
        "/ctx/profile/claude".to_owned(),
    )];
    env.extend(proxy_env());
    env.extend(
        [
            ("DISABLE_AUTOUPDATER", "1"),
            ("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1"),
            ("CLAUDE_CODE_MAX_SUBAGENT_SPAWN_DEPTH", "1"),
            ("CLAUDE_CODE_DISABLE_SUBSTITUTION_RM_PROMPT", "1"),
            ("CLAUDE_CODE_DISABLE_FEEDBACK_SURVEY", "1"),
            ("CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS", "0"),
            ("CLAUDE_CODE_RESTORE_CONFIG_FROM_BACKUP", "1"),
        ]
        .map(|(k, v)| (k.to_owned(), v.to_owned())),
    );
    env
}

/// The authored MCP config: the CLI's `mcpServers` JSON vocabulary, one
/// entry per kit server - the stdio shape (`command`/`args`/`env`) or
/// the http shape (`type: "http"`/`url`/`headers`), empty maps and args
/// omitted. All values are kit-manifest literals.
fn mcp_config_json(servers: &[McpServer]) -> String {
    let mut entries = Map::new();
    for server in servers {
        let mut entry = Map::new();
        match server.transport {
            McpTransport::Stdio => {
                entry.insert(
                    "command".to_owned(),
                    json!(server.command.as_deref().unwrap_or_default()),
                );
                if !server.args.is_empty() {
                    entry.insert("args".to_owned(), json!(server.args));
                }
                if !server.env.is_empty() {
                    entry.insert("env".to_owned(), json!(server.env));
                }
            }
            McpTransport::Http => {
                entry.insert("type".to_owned(), json!("http"));
                entry.insert(
                    "url".to_owned(),
                    json!(server.url.as_deref().unwrap_or_default()),
                );
                if !server.headers.is_empty() {
                    entry.insert("headers".to_owned(), json!(server.headers));
                }
            }
        }
        entries.insert(server.name.clone(), Value::Object(entry));
    }
    format!("{}\n", json!({ "mcpServers": entries }))
}

/// Runs one login flow end to end on the shared scaffold: the
/// disposable sandbox is scoped to the Anthropic auth domains and runs
/// the interactive `claude auth login`.
#[doc(hidden)]
pub async fn run_login_flow(
    env: &LoginEnv,
    binary_dir: &Path,
    profile_dir: &Path,
    events: &LoginSink,
    input: &mut LoginInputs,
    cancel: &CancellationToken,
) -> Result<Option<String>, EngineError> {
    run_login_scaffold(
        env,
        "claude",
        "/ctx/profile/claude",
        &AUTH_DOMAINS,
        binary_dir,
        profile_dir,
        async |id| login_exec(env, id, profile_dir, events, input, cancel).await,
    )
    .await
}

/// Runs the interactive login process and judges its end against a
/// snapshot of the credential artifact taken before the exec starts: a
/// fresh artifact - one that appeared or was rewritten since the
/// snapshot - after a submitted code is success on every path,
/// regardless of how the process exits. Without one, an exit is judged
/// by its code (0 with the artifact present succeeds, anything else
/// fails with the last code-free output line as detail). A process that
/// lingers past [`LOGIN_EXIT_GRACE`] after a fresh artifact appears is
/// killed and the flow succeeds on the artifact. A process silent past
/// [`LOGIN_SILENCE_TIMEOUT`] while output is owed is killed; that too
/// settles as success on a fresh artifact after a submitted code, and
/// fails the flow otherwise.
async fn login_exec(
    env: &LoginEnv,
    id: &SandboxId,
    profile_dir: &Path,
    events: &LoginSink,
    input: &mut LoginInputs,
    cancel: &CancellationToken,
) -> Result<Option<String>, EngineError> {
    let credentials = profile_dir.join(CREDENTIALS_FILE);
    let snapshot = credentials_mtime(&credentials).await;
    let spec = ExecSpec::Sandbox {
        argv: [BIN, "auth", "login"].map(str::to_owned).to_vec(),
        env: claude_env(),
        cwd: None,
        stdin: None,
        interactive: true,
        tty: false,
    };
    let mut handle = env
        .driver
        .exec(id, &spec)
        .await
        .map_err(|e| failed(error_chain(&e)))?;
    let (outcome, code_submitted) = match drive_login_io(
        handle.as_mut(),
        &credentials,
        snapshot,
        events,
        input,
        cancel,
    )
    .await
    .map_err(|e| failed(error_chain(&e)))?
    {
        LoginIoEnd::Process {
            outcome,
            code_submitted,
        } => (outcome, code_submitted),
        LoginIoEnd::CredentialsSettled => {
            handle.kill().await;
            return Ok(None);
        }
        LoginIoEnd::SilenceTimeout { code_submitted } => {
            handle.kill().await;
            if code_submitted && credentials_fresh(&credentials, snapshot).await {
                return Ok(None);
            }
            return Err(failed(format!(
                "claude login stalled: no engine output for {}s; the process was killed",
                LOGIN_SILENCE_TIMEOUT.as_secs()
            )));
        }
    };
    let Some(code) = outcome.exit else {
        handle.kill().await;
        return Err(failed("login cancelled"));
    };
    if code_submitted && credentials_fresh(&credentials, snapshot).await {
        return Ok(None);
    }
    let authenticated = tokio::fs::try_exists(&credentials).await.unwrap_or(false);
    if code == 0 && authenticated {
        return Ok(None);
    }
    let mut message = format!("claude login failed (exit {code})");
    if let Some(line) = outcome.last_line {
        let _ = write!(message, ": {}", scrub_claude_text(&line));
    }
    Err(failed(message))
}

/// How the login io loop ended: the process spoke for itself, the exit
/// grace lapsed after a fresh credential artifact, or the silence
/// deadline fired while the engine owed output. The unsettled ends
/// carry whether a code was submitted; the caller pairs that with
/// artifact freshness to judge them.
#[derive(Debug)]
enum LoginIoEnd {
    Process {
        outcome: LoginIoOutcome,
        code_submitted: bool,
    },
    CredentialsSettled,
    SilenceTimeout {
        code_submitted: bool,
    },
}

/// Extracts a login URL from one trimmed output line, supporting both
/// the same-line layout (`<marker> https://...`) and the next-line layout
/// (`<marker>` followed by a non-empty `https://...` line).
fn extract_login_url(line: &str, awaiting_url: &mut bool) -> Option<String> {
    if *awaiting_url && !line.is_empty() {
        *awaiting_url = false;
        if line.starts_with("https://") {
            return Some(line.to_owned());
        }
    }
    if let Some(rest) = line
        .find(URL_MARKER)
        .map(|at| line[at + URL_MARKER.len()..].trim())
    {
        if rest.is_empty() {
            *awaiting_url = true;
        } else {
            return Some(rest.to_owned());
        }
    }
    None
}

/// Records `line` as the latest code-free output line when non-empty.
fn record_login_line(line: &str, submitted: &[String], last_line: &mut Option<String>) {
    if !line.is_empty() && !submitted.iter().any(|code| line_echoes_value(line, code)) {
        *last_line = Some(line.to_owned());
    }
}

/// Drives the login byte streams: scrapes each URL marker line into an
/// operator prompt, writes each pasted value to the process, and ends
/// at process EOF, cancellation, the exit grace, or the silence
/// deadline. Pasted values never appear in the reported line. The
/// silence deadline arms whenever the engine owes output - before the
/// first prompt and after each pasted value - and every received chunk
/// resets it; a prompt waiting for its code disarms it. Once a code has
/// been submitted the loop also polls for a fresh credential artifact
/// at `credentials` - one created or rewritten since `snapshot` - on an
/// interval whose ticks survive lost select races, so continuous output
/// cannot starve the check. A fresh artifact arms a [`LOGIN_EXIT_GRACE`]
/// window, and a process still running when that lapses ends the loop
/// as [`LoginIoEnd::CredentialsSettled`].
async fn drive_login_io(
    handle: &mut dyn ExecHandle,
    credentials: &Path,
    snapshot: Option<std::time::SystemTime>,
    events: &LoginSink,
    input: &mut LoginInputs,
    cancel: &CancellationToken,
) -> Result<LoginIoEnd, SandboxError> {
    let mut buf: Vec<u8> = Vec::new();
    let mut last_line = None;
    let mut submitted: Vec<String> = Vec::new();
    let mut awaiting = false;
    let mut awaiting_url = false;
    let mut grace: Option<tokio::time::Instant> = None;
    let mut poll = tokio::time::interval(LOGIN_CREDENTIAL_POLL);
    poll.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let mut deadline = SilenceDeadline::start();
    loop {
        let step = tokio::select! {
            () = cancel.cancelled() => IoStep::Cancelled,
            value = input.recv(), if awaiting => IoStep::Input(value),
            chunk = handle.next_chunk() => IoStep::Chunk(chunk?),
            _ = poll.tick(),
                if !awaiting && !submitted.is_empty() && grace.is_none() =>
            {
                if credentials_fresh(credentials, snapshot).await {
                    grace = Some(tokio::time::Instant::now() + LOGIN_EXIT_GRACE);
                }
                continue;
            }
            () = tokio::time::sleep_until(grace.unwrap_or_else(tokio::time::Instant::now)),
                if grace.is_some() =>
            {
                return Ok(LoginIoEnd::CredentialsSettled);
            }
            () = deadline.expired(), if !awaiting => {
                return Ok(LoginIoEnd::SilenceTimeout {
                    code_submitted: !submitted.is_empty(),
                });
            }
        };
        match step {
            // A closed input feed means the caller is gone; that is a
            // cancellation in all but name.
            IoStep::Cancelled | IoStep::Input(None) => {
                return Ok(LoginIoEnd::Process {
                    outcome: LoginIoOutcome {
                        exit: None,
                        last_line,
                    },
                    code_submitted: !submitted.is_empty(),
                });
            }
            IoStep::Input(Some(code)) => {
                handle.write_stdin(format!("{code}\n").as_bytes()).await?;
                submitted.push(code);
                awaiting = false;
                deadline.reset();
            }
            IoStep::Chunk(None) => {
                if !buf.is_empty() {
                    let trailing = String::from_utf8_lossy(&buf);
                    record_login_line(trailing.trim(), &submitted, &mut last_line);
                }
                let exit = handle.wait().await?;
                return Ok(LoginIoEnd::Process {
                    outcome: LoginIoOutcome {
                        exit: Some(exit),
                        last_line,
                    },
                    code_submitted: !submitted.is_empty(),
                });
            }
            IoStep::Chunk(Some(chunk)) => {
                deadline.reset();
                buf.extend_from_slice(&chunk.bytes);
                while let Some(pos) = buf.iter().position(|b| *b == b'\n') {
                    let line: Vec<u8> = buf.drain(..=pos).collect();
                    let line = String::from_utf8_lossy(&line);
                    let line = line.trim();
                    if let Some(url) = extract_login_url(line, &mut awaiting_url) {
                        events
                            .prompt(LoginPromptDetail {
                                url: Some(url),
                                user_code: None,
                                instructions: LOGIN_INSTRUCTIONS.to_owned(),
                            })
                            .await;
                        awaiting = true;
                    }
                    record_login_line(line, &submitted, &mut last_line);
                }
            }
        }
    }
}

/// One page of the models endpoint, reduced to the fields the listing
/// walks; the payload carries much more per model.
#[derive(Deserialize)]
struct ModelsPage {
    data: Vec<ModelEntry>,
    #[serde(default)]
    has_more: bool,
    #[serde(default)]
    last_id: Option<String>,
}

#[derive(Deserialize)]
struct ModelEntry {
    id: String,
    #[serde(default)]
    display_name: Option<String>,
}

/// The access token of `.credentials.json`, and nothing else.
#[derive(Deserialize)]
struct CredentialsToken {
    #[serde(rename = "claudeAiOauth")]
    claude_ai_oauth: Option<OauthToken>,
}

#[derive(Deserialize)]
struct OauthToken {
    #[serde(rename = "accessToken")]
    access_token: Option<String>,
}

/// The account identity of `.claude.json`, and nothing else.
#[derive(Deserialize)]
struct ConfigFile {
    #[serde(rename = "oauthAccount")]
    oauth_account: Option<OauthAccount>,
}

#[derive(Deserialize)]
struct OauthAccount {
    #[serde(rename = "emailAddress")]
    email_address: Option<String>,
    /// When the subscription started, RFC 3339.
    #[serde(rename = "subscriptionCreatedAt")]
    subscription_created_at: Option<String>,
}

/// The expiry and plan fields of `.credentials.json`, and nothing else.
#[derive(Deserialize)]
struct CredentialsFile {
    #[serde(rename = "claudeAiOauth")]
    claude_ai_oauth: Option<OauthExpiry>,
}

#[derive(Deserialize)]
struct OauthExpiry {
    /// Expiry as unix milliseconds.
    #[serde(rename = "expiresAt")]
    expires_at: Option<i64>,
    /// Present when the access token can be renewed in place; its value is
    /// never read, only tested for presence.
    #[serde(rename = "refreshToken")]
    refresh_token: Option<String>,
    /// The plan name (`max`, `pro`, ...).
    #[serde(rename = "subscriptionType")]
    subscription_type: Option<String>,
    /// The plan's rate-limit tier, the plan fallback.
    #[serde(rename = "rateLimitTier")]
    rate_limit_tier: Option<String>,
}

/// How long a turn waits after a completed answer when only shell commands
/// the model started with `run_in_background: true` remain open.
const MODEL_BG_SHELL_WAIT: Duration = Duration::from_secs(5);

/// How long a turn waits after a completed answer when remaining shell
/// commands include any engine-moved or unknown-origin task.
const MOVED_BG_SHELL_WAIT: Duration = Duration::from_mins(10);

/// Maximum characters kept in a scrubbed error text.
const ERROR_TEXT_MAX: usize = 500;

/// Placeholder `codex_text::shown` returns for a body carrying no error message.
const UNREADABLE_BODY: &str = "the provider's answer holds no error message";

/// Parser deadline kind while waiting post-`result` on `local_bash` tasks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BgWaitKind {
    /// Only `Bash` calls started with `run_in_background: true` remain (5 s).
    ModelBackground,
    /// At least one engine-moved or unknown-origin `local_bash` task remains (600 s).
    EngineMoved,
}

/// Active post-`result` deadline waiting on live `local_bash` tasks.
#[derive(Debug, Clone, Copy)]
struct BgDeadline {
    at: Instant,
    kind: BgWaitKind,
}

/// Cause of the turn's most recent `system/api_retry` event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PendingRetry {
    RateLimited,
    Overloaded,
}

/// The claude stream-json normalizer; one per turn.
///
/// Text deltas are emitted as non-final [`Event::AgentText`] frames as
/// they stream. Each assistant snapshot then emits one final frame per
/// text block carrying the block's complete text: the snapshot is the
/// truth, so the final frame backfills anything the delta stream dropped,
/// and callers that skip delta frames still see every message whole.
/// Thinking content surfaces once per block as [`Event::AgentReasoning`]
/// from the snapshot.
#[derive(Debug, Default)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent per-turn stream flags, not a state machine"
)]
pub struct ClaudeParser {
    outcome: TurnOutcome,
    reply: Reply,
    /// Tool calls already announced: tool use id to normalized tool name.
    tools_started: HashMap<String, String>,
    /// The `command` input of every `Bash` call seen this turn, keyed by
    /// tool use id, for the denial record that may name the call later.
    shell_commands: HashMap<String, String>,
    /// Display names harvested from tagged child `tool_use_meta` entries on
    /// the parent stream, keyed by `tool_use` id, for sidechain `ToolStarted`
    /// events.
    child_tool_names: HashMap<String, String>,
    /// Tool use ids of `Bash` calls started with `input.run_in_background == true`.
    bg_bash_calls: HashSet<String>,
    /// Background task ids known to belong to a model-backgrounded `Bash` call.
    model_bg_tasks: HashSet<String>,
    /// Currently live background tasks: task id to `task_type`.
    live_tasks: HashMap<String, String>,
    /// Root tool calls opened by `assistant` frames and not yet closed by a
    /// matching `user` `tool_result`.
    open_root_tools: HashSet<String>,
    /// True after a non-synthetic root `assistant` frame emitted text with no
    /// `tool_use` blocks, until a wake or new-activity frame starts a new step.
    root_answered: bool,
    /// True after a completed `result` until a wake frame starts a new round.
    post_result: bool,
    /// Parser deadline armed when only `local_bash` tasks remain after an answer.
    bg_deadline: Option<BgDeadline>,
    /// True once `on_deadline` declared the turn over.
    turn_over: bool,
    /// The spawning call of every task backing a still-open native node:
    /// tool use id to task id, the node's key.
    task_calls: HashMap<String, String>,
    /// The latest whole-conversation occupancy snapshot, from each
    /// assistant snapshot's `message.usage`.
    occupancy: Option<u64>,
    /// Whether the turn's realtime `turn.usage` readout has been emitted;
    /// it fires once, at the first `message_start` that carries usage.
    turn_usage_emitted: bool,
    /// The model this turn requested, from `system/init.model` and the
    /// leading `fallback` block's `from`; the divergence compare's left
    /// side.
    requested_model: Option<String>,
    /// The model actually serving the turn, from each assistant
    /// `message.model` and the `fallback` block's `to`; latest wins.
    served_model: Option<String>,
    /// Whether this turn's `agent.model_diverged` has fired; it fires
    /// once, on the first assistant event whose served id differs from
    /// the requested one.
    diverged_emitted: bool,
    /// The served model's context window harvested from the turn-end
    /// `result`'s `modelUsage.<served>.contextWindow`; surfaced through
    /// [`TurnParser::context_window`] once the result is parsed.
    runtime_window: Option<u64>,
    /// Where a parsed `claude_code_version` is published so the usage
    /// `User-Agent` can track the running CLI; `None` for parsers built
    /// directly in tests.
    version_sink: Option<Arc<std::sync::Mutex<Option<String>>>>,
    /// Compactions observed on the stream and not yet taken, one per
    /// `compact_boundary` marker.
    compactions: Vec<Compaction>,
    /// The tasks backing native nodes this turn, keyed by task id.
    native_tasks: HashMap<String, NativeTask>,
    /// Native-node lifecycle ops harvested and not yet taken.
    native_ops: Vec<NativeOp>,
    /// Per-node sidechain transcript state, keyed by the node key.
    sidechains: HashMap<String, SidechainState>,
    /// The engine session's reported totals at its previous settled
    /// turn; used as a fallback when a `result` lacks
    /// `model_usage_since_last_result`.
    usage_baseline: Option<TurnUsage>,
    /// Per-turn usage accumulated across `result.model_usage_since_last_result`
    /// entries in this process.
    delta_usage: Option<TurnUsage>,
    /// Tokens streamed per message id, the root's and its subagents'; the
    /// turn's usage when it ends without a `result`.
    streamed: HashMap<String, StreamedTokens>,
    /// The root message the latest `message_start` opened; a
    /// `message_delta` names none.
    current_message: Option<String>,
    /// Set on a resumed turn with no stored baseline, until the first
    /// `result` logs that its report is taken whole.
    note_missing_baseline: bool,
    /// Whether a `system/init` line arrived this turn; a resume of a
    /// missing conversation fails before the CLI emits one.
    saw_init: bool,
    /// Whether an authoritative `rate_limit_event` with `status: "rejected"`
    /// arrived this turn.
    rejected_rate_limit: bool,
    /// Cause of the turn's most recent `system/api_retry` when it retried a
    /// rate limit or an overloaded API; a failed `result` without a status
    /// reads it.
    pending_retry: Option<PendingRetry>,
    /// Whether a turn-failure log event has already been emitted for the
    /// current round, preventing duplicate logs across synthetic assistant
    /// and `result` frames.
    error_logged: bool,
}

/// The token counts of one streamed message. A message restates them as
/// it grows, so each keeps its highest value.
#[derive(Debug, Default)]
struct StreamedTokens {
    input: u64,
    cache_creation: u64,
    cache_read: u64,
    output: u64,
}

impl StreamedTokens {
    fn raise(&mut self, usage: &Value) {
        let count = |field: &str| usage.get(field).and_then(Value::as_u64).unwrap_or(0);
        self.input = self.input.max(count("input_tokens"));
        self.cache_creation = self
            .cache_creation
            .max(count("cache_creation_input_tokens"));
        self.cache_read = self.cache_read.max(count("cache_read_input_tokens"));
        self.output = self.output.max(count("output_tokens"));
    }
}

/// What kind of native node a task backs.
#[derive(Debug)]
enum NativeTask {
    /// A plain subagent; its node is keyed by the task id.
    Agent { killed: bool },
    /// A workflow run: its children are keyed by engine agent id,
    /// tracked from first appearance in a `workflow_progress` snapshot
    /// to close (`true` once closed). The run id, harvested from the
    /// launch `tool_result`, roots the children's transcript paths.
    Workflow {
        run_id: Option<String>,
        children: HashMap<String, bool>,
    },
}

/// One native node's sidechain feed state.
#[derive(Debug, Default)]
struct SidechainState {
    /// Format drift killed the feed: the node stays at its lifecycle
    /// floor and later lines yield nothing.
    dead: bool,
    /// Tool calls already announced from this transcript: id to
    /// normalized tool name.
    tools_started: HashMap<String, String>,
}

impl TurnParser for ClaudeParser {
    fn feed_line(&mut self, line: &str) -> Vec<Event> {
        let Ok(Value::Object(record)) = serde_json::from_str::<Value>(line) else {
            return fit_claude_events(vec![degraded(line)]);
        };
        // A running tool's elapsed-time heartbeat. It can carry the tool's
        // own id as `parent_tool_use_id`, so it is matched before the
        // background-task tag below; the raw log keeps it.
        if record.get("type").and_then(Value::as_str) == Some("tool_progress") {
            return Vec::new();
        }
        // A `parent_tool_use_id` tag marks a background task's interior
        // traffic streaming inline in the parent's stdout. It is not the
        // parent's conversation, so it feeds neither the text events nor
        // the occupancy gauge.
        if let Some(tag) = record.get("parent_tool_use_id").filter(|id| !id.is_null()) {
            return fit_claude_events(self.on_tagged(&record, tag.as_str(), line));
        }
        self.harvest_session(&record);
        let events = match record.get("type").and_then(Value::as_str) {
            Some("system") => self.on_system(&record, line),
            Some("stream_event") => self.on_stream_event(&record, line),
            Some("assistant") => self.on_assistant(&record),
            Some("user") => {
                // The post-compaction synthetic summary is engine-internal
                // prompt framing, not a logical input: nothing typed rides
                // it, and the raw log keeps it verbatim.
                if record.get("isSynthetic").and_then(Value::as_bool) == Some(true) {
                    return Vec::new();
                }
                self.harvest_workflow_run(&record);
                self.harvest_background_bash_result(&record);
                self.close_root_tools(&record);
                let events = on_user(&record, &self.tools_started);
                if !events.is_empty() {
                    self.on_wake_frame();
                }
                events
            }
            Some("result") => self.on_result(&record),
            Some("rate_limit_event") => self.on_rate_limit(&record),
            _ => vec![degraded(line)],
        };
        self.reply.observe(&events);
        fit_claude_events(events)
    }

    fn feed_transcript_line(&mut self, key: &str, line: &str) -> Vec<Event> {
        let state = self.sidechains.entry(key.to_owned()).or_default();
        if state.dead {
            return Vec::new();
        }
        let Ok(Value::Object(record)) = serde_json::from_str::<Value>(line) else {
            // Format drift: the feed dies quietly and the node stands
            // on its lifecycle floor.
            state.dead = true;
            return Vec::new();
        };
        let events = match record.get("type").and_then(Value::as_str) {
            Some("assistant") => {
                if is_synthetic_api_error(&record) {
                    let text = assistant_text(&record);
                    let trimmed = text.trim();
                    if trimmed.is_empty() {
                        Vec::new()
                    } else {
                        vec![Event::Log(Log {
                            level: "error".to_owned(),
                            message: format!("claude subagent error: {trimmed}"),
                        })]
                    }
                } else if is_synthetic_assistant(&record) {
                    Vec::new()
                } else {
                    let Some(content) = record
                        .get("message")
                        .and_then(|m| m.get("content"))
                        .and_then(Value::as_array)
                    else {
                        return Vec::new();
                    };
                    let mut display_names = tool_display_names(&record);
                    for block in content {
                        if block.get("type").and_then(Value::as_str) == Some("tool_use")
                            && let Some(id) = block.get("id").and_then(Value::as_str)
                            && !display_names.contains_key(id)
                            && let Some(label) = self.child_tool_names.get(id)
                        {
                            display_names.insert(id, label.as_str());
                        }
                    }
                    assistant_events(content, &display_names, &mut state.tools_started)
                }
            }
            Some("user") => sidechain_user_events(&record, &state.tools_started),
            // Attachment lines are raw-log-only, and any other line
            // shape puts nothing typed on the stream.
            _ => Vec::new(),
        };
        fit_claude_events(events)
    }

    fn engine_session(&self) -> Option<String> {
        self.outcome.engine_session.clone()
    }

    fn occupancy(&self) -> Option<u64> {
        self.occupancy
    }

    fn context_window(&self) -> Option<u64> {
        self.runtime_window
    }

    fn deadline(&self) -> Option<Instant> {
        self.bg_deadline.map(|deadline| deadline.at)
    }

    fn on_deadline(&mut self) -> Vec<Event> {
        if self.bg_deadline.take().is_none() {
            return Vec::new();
        }
        self.turn_over = true;
        self.outcome.stopped_commands = Some(self.live_shell_count());
        Vec::new()
    }

    fn background_wait(&self) -> bool {
        self.waiting_on_bg()
    }

    fn answer_waiting(&self) -> bool {
        (self.post_result && self.outcome.end == Some(TurnEnd::Completed)) || self.waiting_on_bg()
    }

    fn turn_over(&self) -> bool {
        self.turn_over
    }

    fn terminate_on_over(&self) -> bool {
        self.turn_over
    }

    fn take_native_ops(&mut self) -> Vec<NativeOp> {
        std::mem::take(&mut self.native_ops)
            .into_iter()
            .map(fit_claude_op)
            .collect()
    }

    fn take_compactions(&mut self) -> Vec<Compaction> {
        std::mem::take(&mut self.compactions)
    }

    fn finish(mut self: Box<Self>) -> TurnOutcome {
        if self.answer_waiting() && self.outcome.stopped_commands.is_none() {
            let shells = self.live_shell_count();
            if shells > 0 {
                self.outcome.stopped_commands = Some(shells);
            }
        }
        // Killed or crashed before `system/init`, so the prompt is in no
        // conversation.
        if !self.saw_init && self.outcome.end != Some(TurnEnd::Completed) {
            self.outcome.input_undelivered = true;
        }
        if self.outcome.usage.is_none() {
            self.outcome.usage = self.streamed_usage();
        }
        fit_claude_outcome(self.outcome)
    }
}

impl ClaudeParser {
    /// Records the token counts a streamed `message` object carries.
    fn note_message_usage(&mut self, message: Option<&Value>) {
        if let Some(message) = message
            && let Some(id) = message.get("id").and_then(Value::as_str)
            && let Some(usage) = message.get("usage")
        {
            self.streamed.entry(id.to_owned()).or_default().raise(usage);
        }
    }

    /// The turn's usage as its messages streamed it; `None` when none
    /// carried a count. The stream names no cost.
    fn streamed_usage(&self) -> Option<TurnUsage> {
        if self.streamed.is_empty() {
            return None;
        }
        let sum = |field: fn(&StreamedTokens) -> u64| self.streamed.values().map(field).sum();
        Some(TurnUsage {
            input_tokens: sum(|t| t.input + t.cache_creation + t.cache_read),
            cached_input_tokens: Some(sum(|t| t.cache_read)),
            output_tokens: sum(|t| t.output),
            cost_usd: None,
        })
    }

    /// True while any non-shell background task (such as `local_agent` or
    /// `local_workflow`) is live.
    fn has_live_non_shell_task(&self) -> bool {
        self.live_tasks
            .values()
            .any(|kind| kind.as_str() != "local_bash")
    }

    /// True while background tasks are live and the root has produced a
    /// complete answer, either via a completed `result` (shell waits) or via
    /// a root text reply with no open root tool calls while a non-shell task
    /// is live (subagent and workflow waits, where claude withholds `result`
    /// until background work ends).
    fn waiting_on_bg(&self) -> bool {
        !self.live_tasks.is_empty()
            && ((self.post_result && self.outcome.end == Some(TurnEnd::Completed))
                || (self.root_answered
                    && self.open_root_tools.is_empty()
                    && self.has_live_non_shell_task()
                    && !matches!(
                        self.outcome.end,
                        Some(TurnEnd::Failed | TurnEnd::Interrupted)
                    )))
    }

    /// Removes tool ids closed by `tool_result` blocks in a root `user` frame.
    fn close_root_tools(&mut self, record: &Map<String, Value>) {
        let Some(content) = record
            .get("message")
            .and_then(|m| m.get("content"))
            .and_then(Value::as_array)
        else {
            return;
        };
        for block in content {
            if block.get("type").and_then(Value::as_str) == Some("tool_result")
                && let Some(id) = block.get("tool_use_id").and_then(Value::as_str)
            {
                self.open_root_tools.remove(id);
            }
        }
    }

    /// Count of currently live `local_bash` background tasks.
    fn live_shell_count(&self) -> u32 {
        let shells = self
            .live_tasks
            .values()
            .filter(|kind| kind.as_str() == "local_bash")
            .count();
        u32::try_from(shells).unwrap_or(u32::MAX)
    }

    /// Clears answer-wait state when a wake turn or new model/tool activity
    /// begins. Still-live background tasks stay tracked for the next answer.
    fn on_wake_frame(&mut self) {
        if self.post_result || self.root_answered {
            self.post_result = false;
            self.root_answered = false;
            self.bg_deadline = None;
            self.turn_over = false;
            clear_stop(&mut self.outcome);
            self.outcome.stopped_commands = None;
        }
    }

    /// Recomputes the background-shell deadline from `live_tasks`.
    /// Only arms after a completed `result` when all live tasks are
    /// `local_bash`: 5 s if all were started with `Bash`
    /// `run_in_background: true`, else 600 s. Downgrading from an existing
    /// deadline clamps to it so the wait never exceeds 600 s from the last
    /// answer.
    fn sync_bg_wait(&mut self) {
        if !self.post_result
            || self.outcome.end != Some(TurnEnd::Completed)
            || self.live_tasks.is_empty()
            || self.has_live_non_shell_task()
        {
            self.bg_deadline = None;
            return;
        }
        let kind = if self
            .live_tasks
            .keys()
            .all(|id| self.model_bg_tasks.contains(id))
        {
            BgWaitKind::ModelBackground
        } else {
            BgWaitKind::EngineMoved
        };
        if self
            .bg_deadline
            .is_some_and(|deadline| deadline.kind == kind)
        {
            return;
        }
        let wait = match kind {
            BgWaitKind::ModelBackground => MODEL_BG_SHELL_WAIT,
            BgWaitKind::EngineMoved => MOVED_BG_SHELL_WAIT,
        };
        let candidate = Instant::now() + wait;
        let at = match self.bg_deadline {
            Some(existing) if kind == BgWaitKind::ModelBackground => existing.at.min(candidate),
            _ => candidate,
        };
        self.bg_deadline = Some(BgDeadline { at, kind });
    }

    /// Clears transient retry-derived rate-limit and overload signals once
    /// real model progress arrives, preserving an authoritative rejected
    /// `rate_limit_event`.
    fn clear_pending_retry_signals(&mut self) {
        self.pending_retry = None;
        self.outcome.overload = None;
        if !self.rejected_rate_limit {
            self.outcome.rate_limit = None;
        }
    }

    /// Links `tool_use_result.backgroundTaskId` back to a model-backgrounded
    /// `Bash` call when its `tool_result` block names one.
    fn harvest_background_bash_result(&mut self, record: &Map<String, Value>) {
        let Some(task_id) = record
            .get("tool_use_result")
            .and_then(|res| res.get("backgroundTaskId"))
            .and_then(Value::as_str)
        else {
            return;
        };
        let from_model_bg = record
            .get("message")
            .and_then(|m| m.get("content"))
            .and_then(Value::as_array)
            .is_some_and(|blocks| {
                blocks.iter().any(|block| {
                    block.get("type").and_then(Value::as_str) == Some("tool_result")
                        && block
                            .get("tool_use_id")
                            .and_then(Value::as_str)
                            .is_some_and(|id| self.bg_bash_calls.contains(id))
                })
            });
        if from_model_bg {
            self.model_bg_tasks.insert(task_id.to_owned());
        }
    }

    /// Records a workflow launch's run id from the user line carrying
    /// its `tool_result`: the structured `tool_use_result` names the
    /// workflow task and the `wf_<run>` directory its children's
    /// sidechain transcripts nest under.
    fn harvest_workflow_run(&mut self, record: &Map<String, Value>) {
        let Some(result) = record.get("tool_use_result").and_then(Value::as_object) else {
            return;
        };
        let task = result.get("taskId").and_then(Value::as_str);
        let run = result.get("runId").and_then(Value::as_str);
        if let (Some(task), Some(run)) = (task, run)
            && let Some(NativeTask::Workflow { run_id, .. }) = self.native_tasks.get_mut(task)
        {
            *run_id = Some(run.to_owned());
        }
    }

    /// Records the message's session id when it carries a valid one;
    /// every streamed message restates it, and the stream is the
    /// authoritative source.
    fn harvest_session(&mut self, record: &Map<String, Value>) {
        if let Some(session) = record.get("session_id").and_then(Value::as_str)
            && is_uuid(session)
        {
            self.outcome.engine_session = Some(session.to_owned());
        }
    }

    fn on_init(&mut self, record: &Map<String, Value>) -> Vec<Event> {
        self.on_wake_frame();
        self.saw_init = true;
        self.error_logged = false;
        let model = record.get("model").and_then(Value::as_str).unwrap_or("?");
        // `init.model` is the requested id, not the serving one:
        // it does not flip on a provider swap, so it anchors the
        // divergence compare's requested side.
        if model != "?" {
            self.requested_model = Some(model.to_owned());
        }
        let version = record
            .get("claude_code_version")
            .and_then(Value::as_str)
            .unwrap_or("?");
        if version != "?"
            && let Some(sink) = &self.version_sink
            && let Ok(mut slot) = sink.lock()
        {
            *slot = Some(version.to_owned());
        }
        let session = self.outcome.engine_session.as_deref().unwrap_or("?");
        let mut events = vec![Event::Log(Log {
            level: "info".to_owned(),
            message: format!("claude init: model {model}, version {version}, session {session}"),
        })];
        // A plugin that fails to load is demoted and the turn runs
        // without it; kit skills ride a ctx-authored plugin, so the
        // symptom would otherwise be silently absent skills.
        if let Some(errors) = record.get("plugin_errors").and_then(Value::as_array) {
            for entry in errors {
                let plugin = entry.get("plugin").and_then(Value::as_str).unwrap_or("?");
                let message = entry.get("message").and_then(Value::as_str).unwrap_or("?");
                let mut text = format!("claude plugin {plugin} failed to load: {message}");
                if let Some(path) = entry.get("path").and_then(Value::as_str) {
                    let _ = write!(text, " ({path})");
                }
                events.push(Event::Log(Log {
                    level: "warn".to_owned(),
                    message: text,
                }));
            }
        }
        // An `--mcp-config` entry that fails validation is skipped and
        // the turn runs without that server; kits author those entries,
        // so the symptom would otherwise be a silently missing tool set.
        if let Some(errors) = record.get("mcp_server_errors").and_then(Value::as_array) {
            for entry in errors {
                let name = entry.get("name").and_then(Value::as_str).unwrap_or("?");
                let message = entry.get("message").and_then(Value::as_str).unwrap_or("?");
                events.push(Event::Log(Log {
                    level: "warn".to_owned(),
                    message: format!("claude mcp server {name} skipped: {message}"),
                }));
            }
        }
        events
    }

    fn on_api_retry(&mut self, record: &Map<String, Value>) -> Vec<Event> {
        let attempt = record
            .get("attempt")
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .unwrap_or(1);
        let error_status = record.get("error_status").and_then(Value::as_u64);
        let error = record
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("api retry")
            .to_owned();
        let retry = match error_status {
            Some(429) => Some(PendingRetry::RateLimited),
            Some(529) => Some(PendingRetry::Overloaded),
            None if is_rate_limit_text(&error) => Some(PendingRetry::RateLimited),
            None if is_overload_text(&error) => Some(PendingRetry::Overloaded),
            Some(_) | None => None,
        };
        self.pending_retry = retry;
        match retry {
            Some(PendingRetry::RateLimited) => {
                self.outcome.overload = None;
                if !self.rejected_rate_limit {
                    self.outcome.rate_limit = Some(RateLimitSignal {
                        reset_unix: self.outcome.rate_limit.as_ref().and_then(|s| s.reset_unix),
                        detail: error.clone(),
                    });
                }
            }
            Some(PendingRetry::Overloaded) => {
                if !self.rejected_rate_limit {
                    self.outcome.rate_limit = None;
                    self.outcome.overload = Some(OverloadSignal {
                        detail: error.clone(),
                    });
                }
            }
            None => {
                self.outcome.overload = None;
                if !self.rejected_rate_limit {
                    self.outcome.rate_limit = None;
                }
            }
        }
        let mut detail = scrub_claude_text(&error);
        if let Some(delay) = record.get("retry_delay_ms").and_then(Value::as_u64) {
            let _ = write!(detail, " (retrying in {delay} ms)");
        }
        vec![Event::EngineRetrying(EngineAttempt {
            agent_id: String::new(),
            attempt,
            detail,
            retry_at: None,
        })]
    }

    fn on_system(&mut self, record: &Map<String, Value>, line: &str) -> Vec<Event> {
        match record.get("subtype").and_then(Value::as_str) {
            Some("init") => self.on_init(record),
            Some("api_retry") => self.on_api_retry(record),
            Some("permission_denied") => match self.denial_event(record) {
                Some(denied) => {
                    if let Some(key) = record
                        .get("agent_id")
                        .and_then(Value::as_str)
                        .filter(|id| self.has_open_native_node(id))
                    {
                        self.native_ops.push(NativeOp::Events {
                            key: key.to_owned(),
                            events: vec![denied],
                        });
                        Vec::new()
                    } else {
                        vec![denied]
                    }
                }
                None => vec![degraded(line)],
            },
            Some("status") => {
                if record
                    .get("status")
                    .and_then(Value::as_str)
                    .is_some_and(|status| !status.is_empty())
                {
                    self.on_wake_frame();
                }
                Vec::new()
            }
            Some("background_tasks_changed") => {
                self.on_background_tasks_changed(record);
                Vec::new()
            }
            // Request-cycle and thinking-budget telemetry and model fallback
            // notices; the raw log keeps the payloads. `model_refusal_fallback`
            // and `model_refusal_no_fallback` join them so claude-shaped
            // refusal metadata never leaks onto an engine-agnostic core.
            // Any served model swap surfaces as `agent.model_diverged`
            // from the assistant stream.
            Some(
                "thinking_tokens"
                | "model_fallback"
                | "model_refusal_fallback"
                | "model_refusal_no_fallback",
            ) => Vec::new(),
            Some("informational") => {
                if record.get("level").and_then(Value::as_str) == Some("warning") {
                    let message = record
                        .get("content")
                        .and_then(Value::as_str)
                        .filter(|text| !text.is_empty())
                        .unwrap_or("claude informational warning")
                        .to_owned();
                    vec![Event::Log(Log {
                        level: "warn".to_owned(),
                        message,
                    })]
                } else {
                    Vec::new()
                }
            }
            // The engine compacted its conversation in place; the marker
            // can precede `system/init` (a manual `/compact` runs before
            // init is emitted, the turn ending `num_turns: 0` with an
            // empty result). Only the token pair and trigger map; the
            // raw log keeps the full marker, and a marker missing either
            // token field yields no record and degrades instead.
            Some("compact_boundary") => {
                let metadata = record.get("compact_metadata").and_then(Value::as_object);
                let before = metadata
                    .and_then(|m| m.get("pre_tokens"))
                    .and_then(Value::as_u64);
                let after = metadata
                    .and_then(|m| m.get("post_tokens"))
                    .and_then(Value::as_u64);
                let (Some(tokens_before), Some(tokens_after)) = (before, after) else {
                    return vec![degraded(line)];
                };
                let trigger = metadata
                    .and_then(|m| m.get("trigger"))
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                self.compactions.push(Compaction {
                    tokens_before,
                    tokens_after,
                    trigger,
                });
                Vec::new()
            }
            Some("task_started") => self.on_task_started(record, line),
            Some("task_updated") => self.on_task_updated(record, line),
            Some("task_notification") => self.on_task_notification(record, line),
            Some("task_progress") => self.on_task_progress(record),
            _ => vec![degraded(line)],
        }
    }

    /// The `tool.denied` a `system/permission_denied` record maps to;
    /// `None` when the record names no call or carries no reason text.
    fn denial_event(&self, record: &Map<String, Value>) -> Option<Event> {
        let field = |name: &str| {
            record
                .get(name)
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
        };
        let call_id = field("tool_use_id")?;
        let reason = field("decision_reason").or_else(|| field("message"))?;
        // The hooks ctx authors deny a call only on a ctx approval, so a
        // hook denial is an approval resolved as a deny.
        let kind = match field("decision_reason_type") {
            Some("safetyCheck") => DenialKind::Safety,
            Some("hook") => DenialKind::Approval,
            _ => DenialKind::Rule,
        };
        Some(Event::ToolDenied(ToolDenied {
            agent_id: String::new(),
            call_id: Some(call_id.to_owned()),
            tool: field("tool_name").map(normalize_tool),
            command: self.shell_commands.get(call_id).cloned(),
            reason: reason.to_owned(),
            kind,
        }))
    }

    /// Whether `key` names an open native subagent or workflow child node.
    fn has_open_native_node(&self, key: &str) -> bool {
        self.native_tasks.contains_key(key)
            || self.native_tasks.values().any(|task| {
                matches!(
                    task,
                    NativeTask::Workflow { children, .. }
                        if children.get(key) == Some(&false)
                )
            })
    }

    /// A line tagged with `parent_tool_use_id` puts nothing typed on the
    /// carrying stream, except a denial record: its `tool.denied` goes
    /// through the ops channel to the native node named by `agent_id` or
    /// whose spawning call the tag names, or to the carrying agent when no
    /// open node owns it. A tagged assistant line's `Bash` commands and
    /// `tool_use_meta` display names are kept for child denials and
    /// sidechain tool starts.
    fn on_tagged(
        &mut self,
        record: &Map<String, Value>,
        tag: Option<&str>,
        line: &str,
    ) -> Vec<Event> {
        match record.get("type").and_then(Value::as_str) {
            Some("assistant") => {
                if is_synthetic_api_error(record) {
                    let text = assistant_text(record);
                    let trimmed = text.trim();
                    if trimmed.is_empty() {
                        return Vec::new();
                    }
                    let event = Event::Log(Log {
                        level: "error".to_owned(),
                        message: format!("claude subagent error: {trimmed}"),
                    });
                    if let Some(key) = tag.and_then(|tag| self.task_calls.get(tag)) {
                        self.native_ops.push(NativeOp::Events {
                            key: key.clone(),
                            events: vec![event],
                        });
                        return Vec::new();
                    }
                    return vec![event];
                }
                if let Some(content) = record
                    .get("message")
                    .and_then(|m| m.get("content"))
                    .and_then(Value::as_array)
                {
                    keep_shell_commands(content, &mut self.shell_commands, &mut self.bg_bash_calls);
                }
                for (id, name) in tool_display_names(record) {
                    self.child_tool_names.insert(id.to_owned(), name.to_owned());
                }
                self.note_message_usage(record.get("message"));
            }
            Some("system")
                if record.get("subtype").and_then(Value::as_str) == Some("permission_denied") =>
            {
                if let Some(denied) = self.denial_event(record) {
                    let target = record
                        .get("agent_id")
                        .and_then(Value::as_str)
                        .filter(|id| self.has_open_native_node(id))
                        .or_else(|| {
                            tag.and_then(|tag| self.task_calls.get(tag))
                                .map(String::as_str)
                        });
                    if let Some(key) = target {
                        self.native_ops.push(NativeOp::Events {
                            key: key.to_owned(),
                            events: vec![denied],
                        });
                        return Vec::new();
                    }
                    return vec![denied];
                }
            }
            _ => {}
        }
        vec![degraded(line)]
    }

    fn on_background_tasks_changed(&mut self, record: &Map<String, Value>) {
        let Some(tasks) = record.get("tasks").and_then(Value::as_array) else {
            return;
        };
        let mut live = HashMap::with_capacity(tasks.len());
        for entry in tasks {
            let Some(task_id) = entry.get("task_id").and_then(Value::as_str) else {
                continue;
            };
            let task_type = entry
                .get("task_type")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            live.insert(task_id.to_owned(), task_type);
        }
        self.live_tasks = live;
        self.model_bg_tasks
            .retain(|id| self.live_tasks.contains_key(id));
        self.sync_bg_wait();
    }

    fn on_assistant(&mut self, record: &Map<String, Value>) -> Vec<Event> {
        if is_synthetic_api_error(record) {
            return self.on_synthetic_assistant(record);
        }
        if is_synthetic_assistant(record) {
            return Vec::new();
        }
        let message = record.get("message");
        self.on_wake_frame();
        self.clear_pending_retry_signals();
        self.note_message_usage(message);
        // Every assistant snapshot's message.usage carries the three
        // input-side counters; their sum is the conversation's occupancy,
        // a whole-conversation snapshot where the latest wins.
        if let Some(usage) = message
            .and_then(|m| m.get("usage"))
            .and_then(Value::as_object)
        {
            let tokens = [
                "input_tokens",
                "cache_creation_input_tokens",
                "cache_read_input_tokens",
            ]
            .iter()
            .map(|field| usage.get(*field).and_then(Value::as_u64).unwrap_or(0))
            .sum();
            self.occupancy = Some(tokens);
        }
        // The serving model rides every assistant snapshot's message.model.
        if let Some(model) = message.and_then(|m| m.get("model")).and_then(Value::as_str) {
            self.served_model = Some(model.to_owned());
        }
        let content = message
            .and_then(|m| m.get("content"))
            .and_then(Value::as_array);
        // The leading `fallback` block restates both ids directly; it is
        // the earliest and most explicit signal, so it seeds the requested
        // side when init.model was missing and confirms the served side.
        if let Some(content) = content {
            for block in content {
                if block.get("type").and_then(Value::as_str) != Some("fallback") {
                    continue;
                }
                if let Some(from) = block
                    .get("from")
                    .and_then(|f| f.get("model"))
                    .and_then(Value::as_str)
                {
                    self.requested_model.get_or_insert_with(|| from.to_owned());
                }
                if let Some(to) = block
                    .get("to")
                    .and_then(|t| t.get("model"))
                    .and_then(Value::as_str)
                {
                    self.served_model = Some(to.to_owned());
                }
            }
        }
        let mut events = self.divergence_event();
        if let Some(content) = content {
            keep_shell_commands(content, &mut self.shell_commands, &mut self.bg_bash_calls);
            let mut has_tool_use = false;
            for block in content {
                if block.get("type").and_then(Value::as_str) == Some("tool_use") {
                    has_tool_use = true;
                    if let Some(id) = block.get("id").and_then(Value::as_str) {
                        self.open_root_tools.insert(id.to_owned());
                    }
                }
            }
            let normalized = assistant_events(
                content,
                &tool_display_names(record),
                &mut self.tools_started,
            );
            let mut has_text = false;
            for event in &normalized {
                if let Event::AgentText(text) = event {
                    self.outcome.final_text = Some(text.text.clone());
                    has_text |= !text.text.trim().is_empty();
                }
            }
            if has_text && !has_tool_use {
                self.root_answered = true;
                self.sync_bg_wait();
            }
            events.extend(normalized);
        }
        events
    }

    /// Handles a `<synthetic>` / `is_api_error_message` assistant frame:
    /// captures rate-limit or overload metadata and emits a single scrubbed
    /// error log instead of treating provider errors as model text.
    fn on_synthetic_assistant(&mut self, record: &Map<String, Value>) -> Vec<Event> {
        self.root_answered = false;
        let raw_text = assistant_text(record);
        let status = record.get("api_error_status").and_then(Value::as_u64);
        let error_type = record.get("api_error_type").and_then(Value::as_str);
        let error_kind = record.get("error").and_then(Value::as_str);
        let api_error = record.get("api_error").and_then(Value::as_str);
        let trimmed = raw_text.trim();
        if status == Some(529)
            || error_type == Some("overloaded_error")
            || error_kind == Some("overloaded")
            || api_error == Some("overloaded")
        {
            self.pending_retry = Some(PendingRetry::Overloaded);
            self.rejected_rate_limit = false;
            self.outcome.rate_limit = None;
            self.outcome.overload = Some(OverloadSignal {
                detail: if trimmed.is_empty() {
                    "overloaded".to_owned()
                } else {
                    trimmed.to_owned()
                },
            });
        } else if status == Some(429)
            || error_type == Some("rate_limit_error")
            || error_kind == Some("rate_limit")
            || matches!(api_error, Some("rate_limit" | "usage_limit_reached"))
        {
            self.pending_retry = Some(PendingRetry::RateLimited);
            self.outcome.overload = None;
            if !self.rejected_rate_limit {
                self.outcome.rate_limit = Some(RateLimitSignal {
                    reset_unix: self.outcome.rate_limit.as_ref().and_then(|s| s.reset_unix),
                    detail: if trimmed.is_empty() {
                        "rate_limit".to_owned()
                    } else {
                        trimmed.to_owned()
                    },
                });
            }
        } else if status.is_some()
            || error_type.is_some()
            || error_kind.is_some()
            || record.get("api_error").is_some_and(|v| !v.is_null())
        {
            self.clear_pending_retry_signals();
        }
        if !trimmed.is_empty() && !self.error_logged {
            self.error_logged = true;
            return vec![Event::Log(Log {
                level: "error".to_owned(),
                message: format!("claude turn failed: {trimmed}"),
            })];
        }
        Vec::new()
    }

    /// Emits `agent.model_diverged` once per turn, on the first assistant
    /// event whose served id differs from the requested one; never when
    /// they match, and never twice. Both ids are the stream's own
    /// resolved ids, so a ctx alias never enters the compare.
    fn divergence_event(&mut self) -> Vec<Event> {
        if self.diverged_emitted {
            return Vec::new();
        }
        let (Some(requested), Some(served)) = (
            self.requested_model.as_deref(),
            self.served_model.as_deref(),
        ) else {
            return Vec::new();
        };
        if requested == served {
            return Vec::new();
        }
        let (requested, served) = (requested.to_owned(), served.to_owned());
        self.diverged_emitted = true;
        vec![Event::AgentModelDiverged(AgentModelDiverged {
            agent_id: String::new(),
            requested,
            served,
        })]
    }

    fn on_result(&mut self, record: &Map<String, Value>) -> Vec<Event> {
        let cause = classify_result(record, std::mem::take(&mut self.reply));
        if cause == StopCause::Completed
            && let Some(text) = record.get("result").and_then(Value::as_str)
        {
            self.outcome.final_text = Some(text.to_owned());
        }
        let mut events = Vec::new();
        if let Some(delta) = result_usage_delta(record) {
            match &mut self.delta_usage {
                Some(acc) => {
                    acc.input_tokens = acc.input_tokens.saturating_add(delta.input_tokens);
                    acc.output_tokens = acc.output_tokens.saturating_add(delta.output_tokens);
                    if let Some(cached) = delta.cached_input_tokens {
                        *acc.cached_input_tokens.get_or_insert(0) += cached;
                    }
                    if let Some(cost) = delta.cost_usd {
                        *acc.cost_usd.get_or_insert(0.0) += cost;
                    }
                }
                None => {
                    self.delta_usage = Some(delta);
                }
            }
            self.outcome.usage = self.delta_usage.clone();
            self.outcome.reported_totals = None;
        } else if self.delta_usage.is_none() {
            let reported = result_usage(record);
            self.outcome.usage = reported
                .clone()
                .map(|reported| turn_usage(reported, self.usage_baseline.as_ref()));
            if reported.is_some() && self.note_missing_baseline {
                self.note_missing_baseline = false;
                let session = self.outcome.engine_session.as_deref().unwrap_or("?");
                events.push(Event::Log(Log {
                    level: "warn".to_owned(),
                    message: format!(
                        "claude engine session {session} has no stored usage baseline; \
                         the reported session totals are taken as this turn's usage"
                    ),
                }));
            }
            self.outcome.reported_totals = reported;
        }
        events.extend(self.harvest_runtime_window(record));
        self.open_root_tools.clear();
        set_stop(&mut self.outcome, cause);
        if cause == StopCause::Completed {
            self.clear_pending_retry_signals();
            self.post_result = true;
            self.sync_bg_wait();
        } else {
            self.post_result = false;
            self.root_answered = false;
            self.bg_deadline = None;
            let err_text = result_error_text(record);
            if cause != StopCause::Error {
                self.rejected_rate_limit = false;
                self.clear_pending_retry_signals();
            } else if is_overloaded_result(
                record,
                self.pending_retry == Some(PendingRetry::Overloaded),
            ) {
                let detail = err_text.clone().unwrap_or_else(|| "overloaded".to_owned());
                self.rejected_rate_limit = false;
                self.outcome.rate_limit = None;
                self.outcome.overload = Some(OverloadSignal { detail });
            } else if is_rate_limit_result(
                record,
                self.pending_retry == Some(PendingRetry::RateLimited),
            ) {
                self.outcome.overload = None;
                if !self.rejected_rate_limit {
                    let detail = err_text.clone().unwrap_or_else(|| "rate_limit".to_owned());
                    self.outcome.rate_limit = Some(RateLimitSignal {
                        reset_unix: self.outcome.rate_limit.as_ref().and_then(|s| s.reset_unix),
                        detail,
                    });
                }
            } else {
                self.outcome.overload = None;
                if !self.rejected_rate_limit {
                    self.outcome.rate_limit = None;
                }
            }
            if !self.error_logged
                && let Some(detail) = err_text
            {
                self.error_logged = true;
                events.push(Event::Log(Log {
                    level: "error".to_owned(),
                    message: format!("claude turn failed: {detail}"),
                }));
            }
            if cause == StopCause::Error && !self.saw_init && is_lost_session(record) {
                self.outcome.lost_session = true;
            }
        }
        events
    }

    /// Harvests the served model's real context window from the turn-end
    /// `result`: `modelUsage.<served>.contextWindow`, keyed by the model
    /// the assistant stream reported serving, never the sole `modelUsage`
    /// key - a turn may bill more than one model. The value surfaces
    /// through [`TurnParser::context_window`] and rescales the ladder. A
    /// served id present in `modelUsage` without a window, or absent from
    /// it, leaves the name-derived window and logs the gap.
    fn harvest_runtime_window(&mut self, record: &Map<String, Value>) -> Vec<Event> {
        let Some(served) = self.served_model.clone() else {
            return Vec::new();
        };
        let Some(per_model) = record.get("modelUsage").and_then(Value::as_object) else {
            return Vec::new();
        };
        match per_model
            .get(&served)
            .and_then(|usage| usage.get("contextWindow"))
            .and_then(Value::as_u64)
        {
            Some(window) => {
                self.runtime_window = Some(window);
                Vec::new()
            }
            None => vec![Event::Log(Log {
                level: "info".to_owned(),
                message: format!(
                    "claude result: served model {served} has no contextWindow in modelUsage; \
                     keeping the name-derived window"
                ),
            })],
        }
    }
}

impl ClaudeParser {
    fn on_stream_event(&mut self, record: &Map<String, Value>, line: &str) -> Vec<Event> {
        let Some(event) = record.get("event").and_then(Value::as_object) else {
            return vec![degraded(line)];
        };
        match event.get("type").and_then(Value::as_str) {
            Some("content_block_delta") => {
                self.on_wake_frame();
                self.clear_pending_retry_signals();
                on_delta(event, line)
            }
            Some("message_start") => {
                self.on_wake_frame();
                if event
                    .get("message")
                    .and_then(|m| m.get("model"))
                    .and_then(Value::as_str)
                    != Some("<synthetic>")
                {
                    self.clear_pending_retry_signals();
                }
                let message = event.get("message");
                self.current_message = message
                    .and_then(|m| m.get("id"))
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                self.note_message_usage(message);
                self.on_message_start(event)
            }
            Some("content_block_start") => {
                self.on_wake_frame();
                Vec::new()
            }
            Some("message_delta") => {
                let stop_reason = event
                    .get("delta")
                    .and_then(|d| d.get("stop_reason"))
                    .and_then(Value::as_str);
                if stop_reason != Some("end_turn") {
                    self.on_wake_frame();
                }
                if let (Some(id), Some(usage)) = (&self.current_message, event.get("usage")) {
                    self.streamed.entry(id.clone()).or_default().raise(usage);
                }
                Vec::new()
            }
            // Block close, message close, and keepalive pings carry no new
            // turn activity and preserve a pre-result wait answer.
            Some("content_block_stop" | "message_stop" | "ping") => Vec::new(),
            _ => vec![degraded(line)],
        }
    }

    /// The first `message_start` of the turn carries the input-side token
    /// count the instant generation begins. It is emitted once as a
    /// realtime `turn.usage` readout, summing the three input-side counters
    /// like the occupancy snapshot; a `message_start` without a usage
    /// object yields nothing and leaves the readout unarmed for a later one.
    fn on_message_start(&mut self, event: &Map<String, Value>) -> Vec<Event> {
        if self.turn_usage_emitted {
            return Vec::new();
        }
        let Some(usage) = event
            .get("message")
            .and_then(|m| m.get("usage"))
            .and_then(Value::as_object)
        else {
            return Vec::new();
        };
        let input_tokens = [
            "input_tokens",
            "cache_creation_input_tokens",
            "cache_read_input_tokens",
        ]
        .iter()
        .map(|field| usage.get(*field).and_then(Value::as_u64).unwrap_or(0))
        .sum();
        let output_tokens = usage
            .get("output_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        self.turn_usage_emitted = true;
        vec![Event::TurnUsage(ctx_wire::wire::TurnUsage {
            agent_id: String::new(),
            input_tokens,
            output_tokens,
        })]
    }
}

fn on_delta(event: &Map<String, Value>, line: &str) -> Vec<Event> {
    let Some(delta) = event.get("delta").and_then(Value::as_object) else {
        return vec![degraded(line)];
    };
    match delta.get("type").and_then(Value::as_str) {
        Some("text_delta") => {
            let text = delta.get("text").and_then(Value::as_str).unwrap_or("");
            if text.is_empty() {
                return Vec::new();
            }
            vec![Event::AgentText(AgentText {
                agent_id: String::new(),
                text: text.to_owned(),
                r#final: Some(false),
            })]
        }
        // Thinking surfaces from the snapshot; tool inputs arrive
        // complete in the snapshot; signatures carry no content.
        Some("thinking_delta" | "input_json_delta" | "signature_delta") => Vec::new(),
        _ => vec![degraded(line)],
    }
}

fn on_user(record: &Map<String, Value>, tools: &HashMap<String, String>) -> Vec<Event> {
    let Some(content) = record
        .get("message")
        .and_then(|m| m.get("content"))
        .and_then(Value::as_array)
    else {
        return Vec::new();
    };
    content
        .iter()
        .filter_map(|block| tool_result_event(block, tools))
        .collect()
}

/// The `tool.finished` a `tool_result` block closes its pair with; `None`
/// for any other block. A successful `bash` call's result keeps the
/// block's `content` and adds its text as `output`; `tools` maps the
/// announced call ids to their normalized tool names.
fn tool_result_event(block: &Value, tools: &HashMap<String, String>) -> Option<Event> {
    if block.get("type").and_then(Value::as_str) != Some("tool_result") {
        return None;
    }
    let call_id = block.get("tool_use_id").and_then(Value::as_str)?;
    let is_error = block
        .get("is_error")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let payload = block.get("content").cloned();
    let (result, error) = if is_error {
        (None, Some(flatten_text(payload.as_ref())))
    } else if tools.get(call_id).is_some_and(|tool| tool == "bash")
        && let Some(content) = payload
    {
        let output = flatten_text(Some(&content));
        (Some(json!({"content": content, "output": output})), None)
    } else {
        (payload, None)
    };
    Some(Event::ToolFinished(ToolFinished {
        call_id: call_id.to_owned(),
        ok: !is_error,
        result,
        error,
    }))
}

/// The frame's `tool_use_meta` display names keyed by `tool_use` block
/// id. The stream sets it on assistant frames calling MCP tools; a
/// malformed array or entry, or an empty name, contributes nothing.
fn tool_display_names(record: &Map<String, Value>) -> HashMap<&str, &str> {
    record
        .get("tool_use_meta")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|entry| {
            let id = entry.get("id")?.as_str()?;
            let name = entry.get("display_name")?.as_str()?;
            (!name.is_empty()).then_some((id, name))
        })
        .collect()
}

fn keep_shell_commands(
    content: &[Value],
    commands: &mut HashMap<String, String>,
    bg_bash_calls: &mut HashSet<String>,
) {
    for block in content {
        if block.get("type").and_then(Value::as_str) == Some("tool_use")
            && block.get("name").and_then(Value::as_str) == Some("Bash")
            && let Some(id) = block.get("id").and_then(Value::as_str)
        {
            if let Some(command) = block
                .get("input")
                .and_then(|input| input.get("command"))
                .and_then(Value::as_str)
            {
                commands.insert(id.to_owned(), command.to_owned());
            }
            if block
                .get("input")
                .and_then(|input| input.get("run_in_background"))
                .and_then(Value::as_bool)
                == Some(true)
            {
                bg_bash_calls.insert(id.to_owned());
            }
        }
    }
}

/// Normalizes one assistant message's content blocks: whole-text
/// snapshots, thinking blocks, and first-seen tool starts, deduplicated
/// against `tools_started`.
fn assistant_events(
    content: &[Value],
    display_names: &HashMap<&str, &str>,
    tools_started: &mut HashMap<String, String>,
) -> Vec<Event> {
    let mut events = Vec::new();
    for block in content {
        match block.get("type").and_then(Value::as_str) {
            Some("text") => {
                let text = block.get("text").and_then(Value::as_str).unwrap_or("");
                if text.is_empty() {
                    continue;
                }
                events.push(Event::AgentText(AgentText {
                    agent_id: String::new(),
                    text: text.to_owned(),
                    r#final: Some(true),
                }));
            }
            Some("thinking") => {
                let summary = block.get("thinking").and_then(Value::as_str).unwrap_or("");
                if !summary.is_empty() {
                    events.push(Event::AgentReasoning(AgentReasoning {
                        agent_id: String::new(),
                        summary: summary.to_owned(),
                    }));
                }
            }
            Some("tool_use") => {
                let Some(id) = block.get("id").and_then(Value::as_str) else {
                    continue;
                };
                if tools_started.contains_key(id) {
                    continue;
                }
                let tool = normalize_tool(block.get("name").and_then(Value::as_str).unwrap_or(""));
                tools_started.insert(id.to_owned(), tool.clone());
                events.push(Event::ToolStarted(ToolStarted {
                    agent_id: String::new(),
                    call_id: id.to_owned(),
                    tool,
                    args: block.get("input").cloned().unwrap_or(Value::Null),
                    display_name: display_names.get(id).copied().map(str::to_owned),
                }));
            }
            _ => {}
        }
    }
    events
}

/// A sidechain user line's events under the locked mapping: text - the
/// message body or its text blocks - is the node's `agent.input` (the
/// first is the node's prompt), and `tool_result` blocks close their
/// `tool.*` pairs exactly as the parent stream's do.
fn sidechain_user_events(
    record: &Map<String, Value>,
    tools: &HashMap<String, String>,
) -> Vec<Event> {
    // A compacted sidechain's transcript-twin summary is engine-internal
    // prompt framing, not a logical input: nothing typed rides it, and
    // the raw log keeps it verbatim.
    if record.get("isCompactSummary").and_then(Value::as_bool) == Some(true) {
        return Vec::new();
    }
    let content = record.get("message").and_then(|m| m.get("content"));
    match content {
        Some(Value::String(text)) if !text.is_empty() => {
            vec![Event::AgentInput(AgentInput {
                agent_id: String::new(),
                text: text.clone(),
                ..AgentInput::default()
            })]
        }
        Some(Value::Array(blocks)) => {
            let mut events = Vec::new();
            let text: String = blocks
                .iter()
                .filter(|b| b.get("type").and_then(Value::as_str) == Some("text"))
                .filter_map(|b| b.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("\n");
            if !text.is_empty() {
                events.push(Event::AgentInput(AgentInput {
                    agent_id: String::new(),
                    text,
                    ..AgentInput::default()
                }));
            }
            events.extend(
                blocks
                    .iter()
                    .filter_map(|block| tool_result_event(block, tools)),
            );
            events
        }
        _ => Vec::new(),
    }
}

/// The `task.update` payload one background-task lifecycle line
/// carries, `agent_id` left empty for the caller to attribute. Fields
/// beyond the mapped set stay in the raw log only; a line without a
/// task id yields `None`. `status` reads the top-level field or
/// `patch.status`, whichever the line carries, and passes through
/// unmapped.
fn task_payload(record: &Map<String, Value>, phase: TaskPhase) -> Option<TaskUpdate> {
    let task_id = record.get("task_id").and_then(Value::as_str)?;
    let field = |name: &str| record.get(name).and_then(Value::as_str).map(str::to_owned);
    let status = field("status").or_else(|| {
        record
            .get("patch")
            .and_then(|p| p.get("status"))
            .and_then(Value::as_str)
            .map(str::to_owned)
    });
    let usage = record.get("usage").and_then(Value::as_object).map(|usage| {
        let count = |name: &str| usage.get(name).and_then(Value::as_u64).unwrap_or(0);
        TaskUsage {
            tokens: count("total_tokens"),
            tool_uses: count("tool_uses"),
            duration_ms: count("duration_ms"),
        }
    });
    Some(TaskUpdate {
        agent_id: String::new(),
        task_id: task_id.to_owned(),
        phase,
        call_id: field("tool_use_id"),
        status,
        description: field("description"),
        summary: field("summary"),
        usage,
    })
}

impl ClaudeParser {
    /// Maps a `task_started` line, opening the native node the task
    /// backs when its `task_type` names one: `local_agent` opens a
    /// subagent node named by the task description, `local_workflow` a
    /// workflow-run node named by the engine-reported workflow name.
    /// Any other task type backs no node, and its `task.update` stays
    /// plain task traffic on the carrying agent's stream. A task
    /// backing a node routes its update through the ops channel so it
    /// attributes to the node.
    fn on_task_started(&mut self, record: &Map<String, Value>, line: &str) -> Vec<Event> {
        let Some(update) = task_payload(record, TaskPhase::Started) else {
            return vec![degraded(line)];
        };
        let task_type = record.get("task_type").and_then(Value::as_str);
        if record.get("is_backgrounded").and_then(Value::as_bool) != Some(false) {
            self.live_tasks
                .insert(update.task_id.clone(), task_type.unwrap_or("").to_owned());
            if update
                .call_id
                .as_deref()
                .is_some_and(|id| self.bg_bash_calls.contains(id))
            {
                self.model_bg_tasks.insert(update.task_id.clone());
            }
            self.sync_bg_wait();
        }
        let (name, transcript) = match task_type {
            Some("local_agent") => {
                self.native_tasks
                    .insert(update.task_id.clone(), NativeTask::Agent { killed: false });
                // The subagent's sidechain file is keyed by the task id
                // under the parent engine session.
                let transcript = self.outcome.engine_session.as_deref().map(|session| {
                    format!(
                        "{TRANSCRIPT_ROOT}/{session}/subagents/agent-{}.jsonl",
                        update.task_id
                    )
                });
                (update.description.clone(), transcript)
            }
            Some("local_workflow") => {
                self.native_tasks.insert(
                    update.task_id.clone(),
                    NativeTask::Workflow {
                        run_id: None,
                        children: HashMap::new(),
                    },
                );
                // The run node has no per-node transcript file; its
                // children do.
                let name = record
                    .get("workflow_name")
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                (name, None)
            }
            _ => return vec![Event::TaskUpdate(update)],
        };
        if let Some(call) = &update.call_id {
            self.task_calls.insert(call.clone(), update.task_id.clone());
        }
        self.native_ops.push(NativeOp::Open {
            key: update.task_id.clone(),
            parent: None,
            name,
            model: None,
            phase_index: None,
            phase_title: None,
            transcript,
            // Task starts announce the node; the stream carries no
            // engine turn for it, so it never reads as steerable.
            turn_live: false,
            steerable: false,
        });
        self.native_ops.push(NativeOp::Update {
            key: update.task_id.clone(),
            update,
        });
        Vec::new()
    }

    /// Maps a `task_updated` line; a task backing a native node routes
    /// its update through the ops channel.
    fn on_task_updated(&mut self, record: &Map<String, Value>, line: &str) -> Vec<Event> {
        let Some(update) = task_payload(record, TaskPhase::Updated) else {
            return vec![degraded(line)];
        };
        if matches!(
            update.status.as_deref(),
            Some("completed" | "failed" | "stopped" | "killed" | "cancelled" | "canceled")
        ) {
            self.live_tasks.remove(&update.task_id);
            self.model_bg_tasks.remove(&update.task_id);
            self.sync_bg_wait();
        }
        if let Some(task) = self.native_tasks.get_mut(&update.task_id) {
            if let NativeTask::Agent { killed } = task {
                *killed |= matches!(
                    update.status.as_deref(),
                    Some("killed" | "cancelled" | "canceled")
                );
            }
            self.native_ops.push(NativeOp::Update {
                key: update.task_id.clone(),
                update,
            });
            return Vec::new();
        }
        vec![Event::TaskUpdate(update)]
    }

    /// Maps a `task_notification` line, closing the node the task backs
    /// when one exists: status `completed` closes it completed with the
    /// summary as the finished message, any other status closes it
    /// failed with `"<status>: <summary>"` when the summary is
    /// non-empty and `"<status>"` otherwise, `"unknown"` standing in
    /// for an absent status. The summary rides both the notification's
    /// `task.update` and the finished message.
    fn on_task_notification(&mut self, record: &Map<String, Value>, line: &str) -> Vec<Event> {
        let Some(update) = task_payload(record, TaskPhase::Finished) else {
            return vec![degraded(line)];
        };
        self.live_tasks.remove(&update.task_id);
        self.model_bg_tasks.remove(&update.task_id);
        self.sync_bg_wait();
        let Some(task) = self.native_tasks.remove(&update.task_id) else {
            return vec![Event::TaskUpdate(update)];
        };
        let key = update.task_id.clone();
        self.task_calls.retain(|_, task| *task != key);
        let end = match update.status.as_deref() {
            Some("completed") => NativeEnd::Completed {
                message: update.summary.clone(),
            },
            status => {
                let status = status.unwrap_or("unknown");
                let message = match update.summary.as_deref() {
                    Some(summary) if !summary.is_empty() => format!("{status}: {summary}"),
                    _ => status.to_owned(),
                };
                NativeEnd::Failed {
                    message,
                    cause: if matches!(status, "killed" | "cancelled" | "canceled")
                        || (status == "stopped"
                            && matches!(task, NativeTask::Agent { killed: true }))
                    {
                        StopCause::Interrupted
                    } else {
                        StopCause::Error
                    },
                }
            }
        };
        self.native_ops.push(NativeOp::Update {
            key: key.clone(),
            update,
        });
        self.native_ops.push(NativeOp::Close { key, end });
        Vec::new()
    }

    /// Consumes a `task_progress` snapshot, the live per-agent workflow
    /// observability channel: each `workflow_agent` entry opens a child
    /// node under the run on first appearance, its evolving state,
    /// previews, and usage ride node-attributed updates carrying the
    /// run's task id and phase `updated`, and an entry whose state
    /// reaches `done` closes its child completed with the result
    /// preview as the message. Nothing typed rides the carrying agent's
    /// stream, and a snapshot for a task backing no run is bookkeeping
    /// only.
    fn on_task_progress(&mut self, record: &Map<String, Value>) -> Vec<Event> {
        let run = record.get("task_id").and_then(Value::as_str);
        let progress = record.get("workflow_progress").and_then(Value::as_array);
        let (Some(run), Some(progress)) = (run, progress) else {
            return Vec::new();
        };
        let session = self.outcome.engine_session.clone();
        let Some(NativeTask::Workflow { run_id, children }) = self.native_tasks.get_mut(run) else {
            return Vec::new();
        };
        let mut ops = Vec::new();
        for entry in progress {
            if entry.get("type").and_then(Value::as_str) != Some("workflow_agent") {
                continue;
            }
            let Some(agent) = entry.get("agentId").and_then(Value::as_str) else {
                continue;
            };
            if children.get(agent).copied().unwrap_or(false) {
                continue;
            }
            let text = |name: &str| entry.get(name).and_then(Value::as_str).map(str::to_owned);
            if !children.contains_key(agent) {
                children.insert(agent.to_owned(), false);
                // The child's sidechain file nests under the run dir,
                // named by its engine agent id; a child observed before
                // the run id is known opens without a transcript and
                // stays at the lifecycle floor.
                let transcript = match (run_id.as_deref(), session.as_deref()) {
                    (Some(run_dir), Some(session)) => Some(format!(
                        "{TRANSCRIPT_ROOT}/{session}/subagents/workflows/{run_dir}/agent-{agent}.jsonl"
                    )),
                    _ => None,
                };
                ops.push(NativeOp::Open {
                    key: agent.to_owned(),
                    parent: Some(run.to_owned()),
                    name: text("label"),
                    model: text("model"),
                    phase_index: entry
                        .get("phaseIndex")
                        .and_then(Value::as_u64)
                        .and_then(|v| u32::try_from(v).ok()),
                    phase_title: text("phaseTitle"),
                    transcript,
                    // Progress entries announce the node; the stream
                    // carries no engine turn for it, so it never reads
                    // as steerable.
                    turn_live: false,
                    steerable: false,
                });
            }
            let count = |name: &str| entry.get(name).and_then(Value::as_u64);
            let usage = match (count("tokens"), count("toolCalls"), count("durationMs")) {
                (None, None, None) => None,
                (tokens, tool_calls, duration_ms) => Some(TaskUsage {
                    tokens: tokens.unwrap_or(0),
                    tool_uses: tool_calls.unwrap_or(0),
                    duration_ms: duration_ms.unwrap_or(0),
                }),
            };
            let update = TaskUpdate {
                agent_id: String::new(),
                task_id: run.to_owned(),
                phase: TaskPhase::Updated,
                call_id: None,
                status: text("state"),
                description: text("promptPreview"),
                summary: text("resultPreview"),
                usage,
            };
            let done = update.status.as_deref() == Some("done");
            let message = update.summary.clone();
            ops.push(NativeOp::Update {
                key: agent.to_owned(),
                update,
            });
            if done {
                children.insert(agent.to_owned(), true);
                ops.push(NativeOp::Close {
                    key: agent.to_owned(),
                    end: NativeEnd::Completed { message },
                });
            }
        }
        self.native_ops.extend(ops);
        Vec::new()
    }
}

impl ClaudeParser {
    /// A `rejected` `rate_limit_event` is the authoritative rate-limit
    /// signal: it flags the turn for the rate-limit policy and carries the
    /// reset instant when the stream reports one. `allowed` and
    /// `allowed_warning` are silent; any other or missing status logs a
    /// warning without flagging the turn.
    fn on_rate_limit(&mut self, record: &Map<String, Value>) -> Vec<Event> {
        let Some(info) = record.get("rate_limit_info").and_then(Value::as_object) else {
            return Vec::new();
        };
        let status = info.get("status").and_then(Value::as_str);
        if matches!(status, Some("allowed" | "allowed_warning")) {
            return Vec::new();
        }
        let kind = info
            .get("rateLimitType")
            .and_then(Value::as_str)
            .unwrap_or("unknown");
        let reset_unix = info.get("resetsAt").and_then(Value::as_i64);
        let mut message = match status {
            Some(status) => format!("claude rate limit {status} ({kind})"),
            None => format!("claude rate limit status missing ({kind})"),
        };
        if let Some(reset) = reset_unix.map(rfc3339_utc) {
            let _ = write!(message, ", resets at {reset}");
        }
        if status == Some("rejected") {
            self.rejected_rate_limit = true;
            self.outcome.overload = None;
            self.outcome.rate_limit = Some(RateLimitSignal {
                reset_unix,
                detail: message.clone(),
            });
        }
        vec![Event::Log(Log {
            level: "warn".to_owned(),
            message,
        })]
    }
}

/// Whether an api error text describes a rate limit.
fn is_rate_limit_text(error: &str) -> bool {
    let error = error.to_lowercase();
    error.contains("rate limit")
        || error.contains("rate_limit")
        || error.contains("429")
        || error.contains("usage limit")
}

/// Whether an api error text describes a provider capacity overload.
fn is_overload_text(error: &str) -> bool {
    let error = error.to_lowercase();
    error.contains("overloaded") || error.contains("529")
}

fn classify_result(record: &Map<String, Value>, mut reply: Reply) -> StopCause {
    let subtype = record.get("subtype").and_then(Value::as_str);
    let terminal = record.get("terminal_reason").and_then(Value::as_str);
    let is_error = record.get("is_error").and_then(Value::as_bool);
    let stop = record.get("stop_reason").filter(|value| !value.is_null());
    match stop.and_then(Value::as_str) {
        Some("refusal") => return StopCause::Refusal,
        Some("max_tokens") => return StopCause::OutputLimit,
        _ if subtype == Some("error_max_turns") || terminal == Some("max_turns") => {
            return StopCause::MaxTurns;
        }
        Some("end_turn" | "tool_use" | "stop_sequence") => {}
        None if stop.is_none() => {}
        _ => return StopCause::Unknown,
    }
    if subtype == Some("success") && is_error != Some(true) {
        if record
            .get("num_turns")
            .and_then(Value::as_u64)
            .is_some_and(|n| n > 0)
            && record.get("local_command").is_none_or(Value::is_null)
        {
            if let Some(text) = record.get("result").and_then(Value::as_str) {
                reply.text(text);
            }
            return reply.cause();
        }
        return StopCause::Completed;
    }
    if terminal == Some("api_error") {
        return StopCause::Error;
    }
    let mut errors = String::new();
    if let Some(list) = record.get("errors").and_then(Value::as_array) {
        for entry in list {
            if let Some(text) = entry.as_str() {
                errors.push_str(text);
                errors.push(' ');
            }
        }
    }
    if let Some(text) = record.get("result").and_then(Value::as_str) {
        errors.push_str(text);
    }
    let errors = errors.to_lowercase();
    if errors.contains("interrupt") || errors.contains("cancel") {
        return StopCause::Interrupted;
    }
    if subtype == Some("error_during_execution")
        && is_error == Some(false)
        && errors.contains("aborted")
    {
        return StopCause::Interrupted;
    }
    StopCause::Error
}

/// The error text carried by a failed `result` line, from `result` or the
/// first non-empty entry in `errors[]`.
fn result_error_text(record: &Map<String, Value>) -> Option<String> {
    if let Some(text) = record
        .get("result")
        .and_then(Value::as_str)
        .filter(|text| !text.trim().is_empty())
    {
        return Some(text.to_owned());
    }
    record
        .get("errors")
        .and_then(Value::as_array)
        .and_then(|errors| {
            errors
                .iter()
                .filter_map(Value::as_str)
                .find(|text| !text.trim().is_empty())
        })
        .map(str::to_owned)
}

/// Whether a `result` line ends the turn on a rate limit: status 429,
/// `api_error_type` `rate_limit_error`, `api_error` `rate_limit` or
/// `usage_limit_reached`, or an `api_error` without status, `api_error`,
/// or `api_error_type` after a rate-limit `api_retry`.
fn is_rate_limit_result(record: &Map<String, Value>, retry_rate_limited: bool) -> bool {
    if record.get("is_error").and_then(Value::as_bool) != Some(true) {
        return false;
    }
    if record.get("api_error_type").and_then(Value::as_str) == Some("rate_limit_error")
        || matches!(
            record.get("api_error").and_then(Value::as_str),
            Some("rate_limit" | "usage_limit_reached")
        )
    {
        return true;
    }
    match record.get("api_error_status").and_then(Value::as_u64) {
        Some(status) => status == 429,
        None => {
            record.get("terminal_reason").and_then(Value::as_str) == Some("api_error")
                && record.get("api_error").is_none_or(Value::is_null)
                && record.get("api_error_type").is_none_or(Value::is_null)
                && retry_rate_limited
        }
    }
}

/// Concatenates the text blocks of an assistant message record.
fn assistant_text(record: &Map<String, Value>) -> String {
    record
        .get("message")
        .and_then(|m| m.get("content"))
        .and_then(Value::as_array)
        .map(|blocks| {
            blocks
                .iter()
                .filter(|b| b.get("type").and_then(Value::as_str) == Some("text"))
                .filter_map(|b| b.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default()
}

/// Whether an assistant record carries the `<synthetic>` model id.
fn is_synthetic_assistant(record: &Map<String, Value>) -> bool {
    record
        .get("message")
        .and_then(|m| m.get("model"))
        .and_then(Value::as_str)
        == Some("<synthetic>")
}

/// Whether an assistant record is a synthetic API error frame on either the
/// parent stream (`is_api_error_message`) or a sidechain transcript
/// (`isApiErrorMessage`).
fn is_synthetic_api_error(record: &Map<String, Value>) -> bool {
    if record.get("is_api_error_message").and_then(Value::as_bool) == Some(true)
        || record.get("isApiErrorMessage").and_then(Value::as_bool) == Some(true)
    {
        return true;
    }
    if !is_synthetic_assistant(record) {
        return false;
    }
    record.get("error").is_some()
        || record.get("api_error_status").is_some()
        || record.get("api_error_type").is_some()
        || assistant_text(record)
            .trim_start()
            .starts_with("API Error:")
}

/// Whether a `result` line ends the turn on an overloaded API once the
/// CLI's own retries ran out: status 529, `api_error_type`
/// `overloaded_error`, `api_error` `overloaded`, or an `api_error` without
/// status, `api_error`, or `api_error_type` after an overload `api_retry`.
fn is_overloaded_result(record: &Map<String, Value>, retry_overloaded: bool) -> bool {
    if record.get("is_error").and_then(Value::as_bool) != Some(true) {
        return false;
    }
    if record.get("api_error_type").and_then(Value::as_str) == Some("overloaded_error")
        || record.get("api_error").and_then(Value::as_str) == Some("overloaded")
    {
        return true;
    }
    match record.get("api_error_status").and_then(Value::as_u64) {
        Some(status) => status == 529,
        None => {
            record.get("terminal_reason").and_then(Value::as_str) == Some("api_error")
                && record.get("api_error").is_none_or(Value::is_null)
                && record.get("api_error_type").is_none_or(Value::is_null)
                && retry_overloaded
        }
    }
}

/// The `errors[]` prefix of a `--resume` whose conversation the CLI
/// cannot find.
const LOST_SESSION_PREFIX: &str = "No conversation found with session ID: ";

/// Whether a `result` line is the failed resume of a missing
/// conversation: an `error_during_execution` error that ran no turns
/// and names the session. The caller also requires that no
/// `system/init` preceded it.
fn is_lost_session(record: &Map<String, Value>) -> bool {
    record.get("subtype").and_then(Value::as_str) == Some("error_during_execution")
        && record.get("is_error").and_then(Value::as_bool) == Some(true)
        && record.get("num_turns").and_then(Value::as_u64) == Some(0)
        && record
            .get("errors")
            .and_then(Value::as_array)
            .is_some_and(|errors| {
                errors
                    .iter()
                    .filter_map(Value::as_str)
                    .any(|error| error.starts_with(LOST_SESSION_PREFIX))
            })
}

/// Splits claude's `API Error: <3-digit> <body...>` or
/// `API Error: Request rejected (<3-digit>) ...` forms into the engine
/// prefix up through the status and the trailing provider body.
fn split_claude_api_error(raw: &str) -> Option<(&str, &str)> {
    const MARKER: &str = "API Error: ";
    const REJECTED: &str = "Request rejected (";
    let at = raw.find(MARKER)?;
    let body_start = at + MARKER.len();
    let after = &raw[body_start..];
    if let Some(rest) = after.strip_prefix(REJECTED) {
        let bytes = rest.as_bytes();
        if bytes.len() >= 4
            && matches!(bytes[0], b'3'..=b'5')
            && bytes[1].is_ascii_digit()
            && bytes[2].is_ascii_digit()
            && bytes[3] == b')'
        {
            let prefix_end = body_start + REJECTED.len() + 4;
            let tail = raw[prefix_end..]
                .trim_start_matches(|c: char| c.is_whitespace() || "\u{00b7}:-".contains(c));
            return Some((&raw[..prefix_end], tail));
        }
    }
    let bytes = after.as_bytes();
    if bytes.len() >= 3
        && matches!(bytes[0], b'3'..=b'5')
        && bytes[1].is_ascii_digit()
        && bytes[2].is_ascii_digit()
        && bytes
            .get(3)
            .is_none_or(|b| b.is_ascii_whitespace() || matches!(b, b':' | b'-'))
    {
        let prefix_end = body_start + 3;
        let tail = raw[prefix_end..].trim_start_matches(|c: char| c.is_whitespace() || c == ':');
        return Some((&raw[..prefix_end], tail));
    }
    None
}

fn truncate_error(mut text: String) -> String {
    if let Some((end, _)) = text.char_indices().nth(ERROR_TEXT_MAX) {
        text.truncate(end);
        text.push_str("...");
    }
    text
}

/// Strips provider response bodies and masks credentials in a claude
/// error or diagnostic string.
fn scrub_claude_text(raw: &str) -> String {
    if let Some((prefix, rest)) = split_claude_api_error(raw) {
        let prefix = codex_text::shown(prefix);
        let trimmed = rest.trim();
        if trimmed.starts_with('{') || trimmed.starts_with('[') {
            let sentence = codex_text::shown(trimmed);
            if sentence != UNREADABLE_BODY && !sentence.is_empty() {
                return truncate_error(format!("{prefix}: {sentence}"));
            }
        }
        return truncate_error(prefix);
    }
    codex_text::error_text(raw)
}

fn fit_claude_event(mut event: Event) -> Event {
    match &mut event {
        Event::Log(log) => {
            log.message = match log.message.strip_prefix(UNRECOGNIZED_OUTPUT) {
                Some(line) => format!(
                    "{UNRECOGNIZED_OUTPUT}{}",
                    codex_text::fit_json_line(line, scrub_claude_text)
                ),
                None => scrub_claude_text(&log.message),
            };
        }
        Event::ToolDenied(denied) => {
            denied.reason = scrub_claude_text(&denied.reason);
        }
        Event::TaskUpdate(update)
            if update.phase == TaskPhase::Finished
                && update.status.as_deref() != Some("completed") =>
        {
            update.summary = update.summary.as_deref().map(scrub_claude_text);
        }
        _ => {}
    }
    event
}

fn fit_claude_events(events: Vec<Event>) -> Vec<Event> {
    events.into_iter().map(fit_claude_event).collect()
}

fn fit_claude_outcome(mut outcome: TurnOutcome) -> TurnOutcome {
    if let Some(limit) = &mut outcome.rate_limit {
        limit.detail = scrub_claude_text(&limit.detail);
    }
    if let Some(overload) = &mut outcome.overload {
        overload.detail = scrub_claude_text(&overload.detail);
    }
    outcome
}

fn fit_claude_op(mut op: NativeOp) -> NativeOp {
    match &mut op {
        NativeOp::Close {
            end: NativeEnd::Failed { message, .. },
            ..
        } => *message = scrub_claude_text(message),
        NativeOp::Update { update, .. }
            if update.phase == TaskPhase::Finished
                && update.status.as_deref() != Some("completed") =>
        {
            update.summary = update.summary.as_deref().map(scrub_claude_text);
        }
        NativeOp::Events { events, .. } => *events = fit_claude_events(std::mem::take(events)),
        _ => {}
    }
    op
}

/// Sums tokens and per-model cost across a `modelUsage`-shaped object.
fn sum_model_usage(per_model: &Map<String, Value>) -> (u64, Option<u64>, u64, Option<f64>) {
    let mut input = 0;
    let mut cached = None;
    let mut output = 0;
    let mut cost = None;
    for usage in per_model.values() {
        let count = |name: &str| usage.get(name).and_then(Value::as_u64).unwrap_or(0);
        input += count("inputTokens")
            + count("cacheReadInputTokens")
            + count("cacheCreationInputTokens");
        if let Some(read) = usage.get("cacheReadInputTokens").and_then(Value::as_u64) {
            *cached.get_or_insert(0) += read;
        }
        output += count("outputTokens");
        if let Some(entry_cost) = usage.get("costUSD").and_then(Value::as_f64) {
            *cost.get_or_insert(0.0) += entry_cost;
        }
    }
    (input, cached, output, cost)
}

/// The engine session's reported totals from the `result` line: tokens
/// summed across the `modelUsage` entries, cost from `total_cost_usd`.
/// `modelUsage` is cumulative across a stream's init/result pairs, and
/// both are cumulative across every invocation of the engine session,
/// a planted fork starting from its parent's totals; the result-level
/// `usage` object is per-pair and never a turn-total source. The input
/// side sums the prompt with cache reads and creation, the occupancy
/// convention; its cached part is the reads alone.
fn result_usage(record: &Map<String, Value>) -> Option<TurnUsage> {
    let cost_usd = record.get("total_cost_usd").and_then(Value::as_f64);
    let tokens = record
        .get("modelUsage")
        .and_then(Value::as_object)
        .map(sum_model_usage);
    match (tokens, cost_usd) {
        (Some((input_tokens, cached_input_tokens, output_tokens, _)), cost_usd) => {
            Some(TurnUsage {
                input_tokens,
                cached_input_tokens,
                output_tokens,
                cost_usd,
            })
        }
        (None, Some(cost)) => Some(TurnUsage {
            input_tokens: 0,
            cached_input_tokens: None,
            output_tokens: 0,
            cost_usd: Some(cost),
        }),
        (None, None) => None,
    }
}

/// One result's per-result token and cost delta from
/// `model_usage_since_last_result`, when that field is present as an
/// object. An empty object yields zero tokens, and zero cost when the
/// result carries `total_cost_usd`.
fn result_usage_delta(record: &Map<String, Value>) -> Option<TurnUsage> {
    let per_model = record
        .get("model_usage_since_last_result")
        .and_then(Value::as_object)?;
    let (input_tokens, cached_input_tokens, output_tokens, mut cost_usd) =
        sum_model_usage(per_model);
    if per_model.is_empty()
        && record
            .get("total_cost_usd")
            .and_then(Value::as_f64)
            .is_some()
    {
        cost_usd = Some(0.0);
    }
    Some(TurnUsage {
        input_tokens,
        cached_input_tokens,
        output_tokens,
        cost_usd,
    })
}

/// A tool result's text, for error reporting: strings pass through,
/// content arrays concatenate their text blocks, anything else
/// serializes.
fn flatten_text(payload: Option<&Value>) -> String {
    match payload {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(blocks)) => blocks
            .iter()
            .filter_map(|b| b.get("text").and_then(Value::as_str))
            .collect(),
        Some(other) => other.to_string(),
        None => String::new(),
    }
}

/// Maps claude's native tool names onto the normalized vocabulary;
/// unknown names lowercase.
fn normalize_tool(name: &str) -> String {
    match name {
        "Bash" => "bash".to_owned(),
        "Read" => "read".to_owned(),
        "Write" => "write".to_owned(),
        "Edit" => "edit".to_owned(),
        "Glob" => "glob".to_owned(),
        "Grep" => "grep".to_owned(),
        "WebFetch" => "web_fetch".to_owned(),
        "WebSearch" => "web_search".to_owned(),
        "TodoWrite" => "todo_write".to_owned(),
        other => other.to_lowercase(),
    }
}

/// Whether a string has the 8-4-4-4-12 hex UUID shape.
pub fn is_uuid(s: &str) -> bool {
    let bytes = s.as_bytes();
    bytes.len() == 36
        && bytes.iter().enumerate().all(|(i, b)| match i {
            8 | 13 | 18 | 23 => *b == b'-',
            _ => b.is_ascii_hexdigit(),
        })
}

#[cfg(test)]
mod tests {
    use std::assert_matches;
    use std::collections::VecDeque;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;
    use crate::login_rig::{OneExecDriver, ScriptedLoginExec, login_channels, test_login_env};

    #[test]
    fn fallback_cli_version_matches_the_claude_pin() {
        assert_eq!(FALLBACK_CLI_VERSION, CLAUDE_PIN);
    }

    #[test]
    fn init_line_publishes_the_cli_version() {
        let engine = ClaudeEngine::default();
        let mut parser = engine.parser();
        parser.feed_line(
            r#"{"type":"system","subtype":"init","model":"haiku","claude_code_version":"9.9.9"}"#,
        );
        let seen = engine.cli_version.lock().expect("version lock").clone();
        assert_eq!(seen.as_deref(), Some("9.9.9"));
    }

    const TOOL_PROGRESS: &str = r#"{"type":"tool_progress","tool_use_id":"toolu_01BU6g8iW8iShRcSN9ZgHDQd-heartbeat-0","tool_name":"Bash","parent_tool_use_id":"toolu_01BU6g8iW8iShRcSN9ZgHDQd","elapsed_time_seconds":30,"heartbeat":true,"session_id":"a9ec905f-e716-402d-b852-c4a24621b9fe","uuid":"<redacted>"}"#;

    #[test]
    fn tool_progress_heartbeats_yield_nothing() {
        let mut parser = ClaudeEngine::default().parser();
        assert!(parser.feed_line(TOOL_PROGRESS).is_empty());
        let untagged = r#"{"type":"tool_progress","tool_use_id":"toolu_01-heartbeat-1","tool_name":"Bash","parent_tool_use_id":null,"elapsed_time_seconds":60,"heartbeat":true}"#;
        assert!(parser.feed_line(untagged).is_empty());
        let bare = r#"{"type":"tool_progress","tool_use_id":"toolu_01-heartbeat-2","tool_name":"Bash","elapsed_time_seconds":90}"#;
        assert!(parser.feed_line(bare).is_empty());
    }

    #[test]
    fn parent_tagged_lines_around_a_heartbeat_still_degrade() {
        let mut parser = ClaudeEngine::default().parser();
        let assistant = r#"{"type":"assistant","parent_tool_use_id":"toolu_task","message":{"role":"assistant","content":[{"type":"text","text":"interior"}]}}"#;
        let user = r#"{"type":"user","parent_tool_use_id":"toolu_task","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_inner","content":"ok"}]}}"#;
        let is_degraded = |events: &[Event], line: &str| {
            matches!(events, [Event::Log(log)]
                if log.level == "warn" && log.message == format!("unrecognized engine output: {line}"))
        };
        assert!(is_degraded(&parser.feed_line(assistant), assistant));
        assert!(parser.feed_line(TOOL_PROGRESS).is_empty());
        assert!(is_degraded(&parser.feed_line(user), user));
    }

    #[test]
    fn an_init_line_without_a_version_leaves_the_cell_unset() {
        let engine = ClaudeEngine::default();
        let mut parser = engine.parser();
        parser.feed_line(r#"{"type":"system","subtype":"init","model":"haiku"}"#);
        assert!(engine.cli_version.lock().expect("version lock").is_none());
    }

    #[test]
    fn init_plugin_errors_surface_as_warn_logs() {
        let engine = ClaudeEngine::default();
        let mut parser = engine.parser();
        let events = parser.feed_line(
            r#"{"type":"system","subtype":"init","model":"haiku","plugin_errors":[{"plugin":"tools","type":"dependency","message":"unsatisfied dependency version"},{"plugin":"other","type":"load","message":"bad manifest"}]}"#,
        );
        let warnings: Vec<_> = events
            .iter()
            .filter_map(|event| match event {
                Event::Log(log) if log.level == "warn" => Some(log.message.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(
            warnings,
            [
                "claude plugin tools failed to load: unsatisfied dependency version",
                "claude plugin other failed to load: bad manifest",
            ]
        );
    }

    #[test]
    fn a_plugin_error_path_rides_its_warn_log() {
        let engine = ClaudeEngine::default();
        let mut parser = engine.parser();
        let events = parser.feed_line(
            r#"{"type":"system","subtype":"init","model":"haiku","plugin_errors":[{"plugin":"tools","type":"manifest","message":"invalid plugin manifest","path":"/ctx/engine/claude/kit-plugins/tools/.claude-plugin/plugin.json"}]}"#,
        );
        let warnings: Vec<_> = events
            .iter()
            .filter_map(|event| match event {
                Event::Log(log) if log.level == "warn" => Some(log.message.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(
            warnings,
            [
                "claude plugin tools failed to load: invalid plugin manifest \
                 (/ctx/engine/claude/kit-plugins/tools/.claude-plugin/plugin.json)"
            ]
        );
    }

    #[test]
    fn init_mcp_server_errors_surface_as_warn_logs() {
        let engine = ClaudeEngine::default();
        let mut parser = engine.parser();
        let events = parser.feed_line(
            r#"{"type":"system","subtype":"init","model":"haiku","mcp_server_errors":[{"name":"kit-tools","type":"stdio","message":"command not found"},{"name":"remote","type":"http","message":"invalid url"}]}"#,
        );
        let warnings: Vec<_> = events
            .iter()
            .filter_map(|event| match event {
                Event::Log(log) if log.level == "warn" => Some(log.message.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(
            warnings,
            [
                "claude mcp server kit-tools skipped: command not found",
                "claude mcp server remote skipped: invalid url",
            ]
        );
    }

    #[test]
    fn an_init_line_without_plugin_errors_warns_nothing() {
        let engine = ClaudeEngine::default();
        let mut parser = engine.parser();
        let events = parser.feed_line(r#"{"type":"system","subtype":"init","model":"haiku"}"#);
        assert!(
            events
                .iter()
                .all(|event| !matches!(event, Event::Log(log) if log.level == "warn"))
        );
    }

    const TEST_URL_LINE: &str = "If the browser didn't open, visit: https://claude.com/oauth/1\n";

    async fn assert_login_link_prompt(
        mut chunks: Vec<(Duration, &'static str)>,
        expected_url: &str,
    ) {
        // Keep the script alive past the prompt so the operator submits
        // the code before the process exits.
        chunks.push((Duration::from_secs(1), "Login successful\n"));
        let mut handle = ScriptedLoginExec {
            chunks: VecDeque::from(chunks),
            eof_after_script: true,
            exit_code: 0,
            killed: Arc::new(AtomicBool::new(false)),
            due: None,
        };
        let mut ch = login_channels();
        let flow = drive_login_io(
            &mut handle,
            Path::new("/nonexistent"),
            None,
            &ch.sink,
            &mut ch.inputs,
            &ch.cancel,
        );
        let feeder = async {
            let prompt = tokio::time::timeout(Duration::from_secs(5), ch.prompts.recv())
                .await
                .expect("prompt in time")
                .expect("a prompt");
            assert_eq!(prompt.url.as_deref(), Some(expected_url));
            ch.input_tx
                .send("pasted-code".to_owned())
                .await
                .expect("code sent");
        };
        let (end, ()) = tokio::join!(flow, feeder);
        assert_matches!(
            end.expect("clean io"),
            LoginIoEnd::Process {
                outcome: LoginIoOutcome { exit: Some(0), .. },
                code_submitted: true,
            }
        );
        assert!(
            ch.prompts.try_recv().is_err(),
            "exactly one prompt per login link"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn claude_login_link_both_layouts() {
        const SAME_LINE: &str = "Opening browser to sign in...\n\
            If the browser didn't open, visit: https://claude.com/oauth/same-line\n\
            Paste code here if prompted > ";
        const NEXT_LINE: &str = "Opening browser to sign in...\n\
            If the browser didn't open, visit:\n\
            https://claude.ai/oauth/authorize?z-next-line\n\
            Paste code here if prompted > ";
        const NEXT_LINE_BLANK: &str = "If the browser didn't open, visit:   \r\n\
            \r\n\
            https://claude.ai/oauth/authorize?z-after-blank\r\n";

        let byte_by_byte = |text: &'static str| -> Vec<(Duration, &'static str)> {
            (0..text.len())
                .map(|i| (Duration::ZERO, &text[i..=i]))
                .collect()
        };

        // Both layouts fed one byte at a time.
        assert_login_link_prompt(
            byte_by_byte(SAME_LINE),
            "https://claude.com/oauth/same-line",
        )
        .await;
        assert_login_link_prompt(
            byte_by_byte(NEXT_LINE),
            "https://claude.ai/oauth/authorize?z-next-line",
        )
        .await;
        assert_login_link_prompt(
            byte_by_byte(NEXT_LINE_BLANK),
            "https://claude.ai/oauth/authorize?z-after-blank",
        )
        .await;

        // Split directly before and directly after the newline between marker and URL.
        let nl = NEXT_LINE.find(":\n").expect("marker newline") + 1;
        assert_login_link_prompt(
            vec![
                (Duration::ZERO, &NEXT_LINE[..nl]),
                (Duration::ZERO, &NEXT_LINE[nl..]),
            ],
            "https://claude.ai/oauth/authorize?z-next-line",
        )
        .await;
        assert_login_link_prompt(
            vec![
                (Duration::ZERO, &NEXT_LINE[..=nl]),
                (Duration::ZERO, &NEXT_LINE[nl + 1..]),
            ],
            "https://claude.ai/oauth/authorize?z-next-line",
        )
        .await;

        // A rejected code with the new failure prefix surfaces in the detail.
        let killed = Arc::new(AtomicBool::new(false));
        let handle = ScriptedLoginExec {
            chunks: VecDeque::from([
                (Duration::ZERO, NEXT_LINE),
                (
                    Duration::from_secs(1),
                    "Couldn't log in: proxy refused the connection\n",
                ),
            ]),
            eof_after_script: true,
            exit_code: 1,
            killed: Arc::clone(&killed),
            due: None,
        };
        let env = test_login_env(Arc::new(OneExecDriver {
            handle: std::sync::Mutex::new(Some(Box::new(handle))),
        }));
        let profile = tempfile::tempdir().expect("a profile dir");
        let mut ch = login_channels();
        let sandbox = SandboxId::new("sb1");
        let flow = login_exec(
            &env,
            &sandbox,
            profile.path(),
            &ch.sink,
            &mut ch.inputs,
            &ch.cancel,
        );
        let feeder = async {
            let prompt = ch.prompts.recv().await.expect("a prompt");
            assert_eq!(
                prompt.url.as_deref(),
                Some("https://claude.ai/oauth/authorize?z-next-line")
            );
            ch.input_tx
                .send("rejected-code".to_owned())
                .await
                .expect("code sent");
        };
        let (result, ()) = tokio::join!(flow, feeder);
        let message = error_message(&result.expect_err("the rejected login should fail"));
        assert!(
            message.contains("Couldn't log in: proxy refused the connection"),
            "{message}"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_stalled_login_exchange_times_out_and_kills_the_process() {
        let killed = Arc::new(AtomicBool::new(false));
        let handle = ScriptedLoginExec {
            chunks: VecDeque::from([(Duration::ZERO, TEST_URL_LINE)]),
            eof_after_script: false,
            exit_code: 0,
            killed: Arc::clone(&killed),
            due: None,
        };
        let env = test_login_env(Arc::new(OneExecDriver {
            handle: std::sync::Mutex::new(Some(Box::new(handle))),
        }));
        let mut ch = login_channels();
        let sandbox = SandboxId::new("sb1");
        let started = tokio::time::Instant::now();

        let flow = login_exec(
            &env,
            &sandbox,
            Path::new("/nonexistent"),
            &ch.sink,
            &mut ch.inputs,
            &ch.cancel,
        );
        let feeder = async {
            let prompt = ch.prompts.recv().await.expect("a prompt");
            assert_eq!(prompt.url.as_deref(), Some("https://claude.com/oauth/1"));
            ch.input_tx
                .send("the-code".to_owned())
                .await
                .expect("the code should send");
        };
        let (result, ()) = tokio::join!(flow, feeder);

        let message = error_message(&result.expect_err("the stalled exchange should fail"));
        assert!(message.contains("120s"), "{message}");
        assert!(message.contains("killed"), "{message}");
        assert!(!message.contains("cancelled"), "{message}");
        assert!(killed.load(Ordering::SeqCst), "the process was not killed");
        assert!(started.elapsed() >= LOGIN_SILENCE_TIMEOUT);
    }

    #[tokio::test(start_paused = true)]
    async fn credentials_settle_a_lingering_login_after_the_exit_grace() {
        let killed = Arc::new(AtomicBool::new(false));
        let handle = ScriptedLoginExec {
            chunks: VecDeque::from([(Duration::ZERO, TEST_URL_LINE)]),
            eof_after_script: false,
            exit_code: 0,
            killed: Arc::clone(&killed),
            due: None,
        };
        let env = test_login_env(Arc::new(OneExecDriver {
            handle: std::sync::Mutex::new(Some(Box::new(handle))),
        }));
        let profile = tempfile::tempdir().expect("a profile dir");
        let mut ch = login_channels();
        let sandbox = SandboxId::new("sb1");
        let started = tokio::time::Instant::now();

        let flow = login_exec(
            &env,
            &sandbox,
            profile.path(),
            &ch.sink,
            &mut ch.inputs,
            &ch.cancel,
        );
        let feeder = async {
            let prompt = ch.prompts.recv().await.expect("a prompt");
            assert!(prompt.url.is_some());
            ch.input_tx
                .send("the-code".to_owned())
                .await
                .expect("the code should send");
            tokio::fs::write(profile.path().join(CREDENTIALS_FILE), "{}")
                .await
                .expect("the credentials should write");
        };
        let (result, ()) = tokio::join!(flow, feeder);

        assert!(result.expect("the settled login should succeed").is_none());
        assert!(killed.load(Ordering::SeqCst), "the process was not killed");
        assert!(started.elapsed() >= LOGIN_EXIT_GRACE);
        assert!(started.elapsed() < LOGIN_SILENCE_TIMEOUT);
    }

    #[tokio::test(start_paused = true)]
    async fn a_stale_artifact_never_settles_a_silent_relogin() {
        let killed = Arc::new(AtomicBool::new(false));
        let handle = ScriptedLoginExec {
            chunks: VecDeque::from([(Duration::ZERO, TEST_URL_LINE)]),
            eof_after_script: false,
            exit_code: 0,
            killed: Arc::clone(&killed),
            due: None,
        };
        let env = test_login_env(Arc::new(OneExecDriver {
            handle: std::sync::Mutex::new(Some(Box::new(handle))),
        }));
        let profile = tempfile::tempdir().expect("a profile dir");
        tokio::fs::write(profile.path().join(CREDENTIALS_FILE), "{}")
            .await
            .expect("the stale credentials should write");
        let mut ch = login_channels();
        let sandbox = SandboxId::new("sb1");
        let started = tokio::time::Instant::now();

        let flow = login_exec(
            &env,
            &sandbox,
            profile.path(),
            &ch.sink,
            &mut ch.inputs,
            &ch.cancel,
        );
        let feeder = async {
            let prompt = ch.prompts.recv().await.expect("a prompt");
            assert!(prompt.url.is_some());
            ch.input_tx
                .send("the-code".to_owned())
                .await
                .expect("the code should send");
        };
        let (result, ()) = tokio::join!(flow, feeder);

        let message = error_message(&result.expect_err("the stale re-login should fail"));
        assert!(message.contains("stalled"), "{message}");
        assert!(killed.load(Ordering::SeqCst), "the process was not killed");
        assert!(started.elapsed() >= LOGIN_SILENCE_TIMEOUT);
    }

    #[tokio::test(start_paused = true)]
    async fn a_silent_login_with_no_code_fails_despite_credentials() {
        let killed = Arc::new(AtomicBool::new(false));
        let handle = ScriptedLoginExec {
            chunks: VecDeque::from([(Duration::ZERO, "warming up\n")]),
            eof_after_script: false,
            exit_code: 0,
            killed: Arc::clone(&killed),
            due: None,
        };
        let env = test_login_env(Arc::new(OneExecDriver {
            handle: std::sync::Mutex::new(Some(Box::new(handle))),
        }));
        let profile = tempfile::tempdir().expect("a profile dir");
        tokio::fs::write(profile.path().join(CREDENTIALS_FILE), "{}")
            .await
            .expect("the credentials should write");
        let mut ch = login_channels();
        let sandbox = SandboxId::new("sb1");

        let result = login_exec(
            &env,
            &sandbox,
            profile.path(),
            &ch.sink,
            &mut ch.inputs,
            &ch.cancel,
        )
        .await;

        let message = error_message(&result.expect_err("the codeless silence should fail"));
        assert!(message.contains("stalled"), "{message}");
        assert!(killed.load(Ordering::SeqCst), "the process was not killed");
    }

    #[tokio::test(start_paused = true)]
    async fn a_fresh_artifact_without_a_code_never_arms_the_settle() {
        let profile = tempfile::tempdir().expect("a profile dir");
        tokio::fs::write(profile.path().join(CREDENTIALS_FILE), "{}")
            .await
            .expect("the credentials should write");
        let mut handle = ScriptedLoginExec {
            chunks: VecDeque::from([(Duration::ZERO, "warming up\n")]),
            eof_after_script: false,
            exit_code: 0,
            killed: Arc::new(AtomicBool::new(false)),
            due: None,
        };
        let mut ch = login_channels();

        // The artifact is fresh against the absent snapshot, but no code
        // was ever submitted, so the loop must run into the silence
        // deadline instead of settling.
        let end = drive_login_io(
            &mut handle,
            &profile.path().join(CREDENTIALS_FILE),
            None,
            &ch.sink,
            &mut ch.inputs,
            &ch.cancel,
        )
        .await
        .expect("the io loop should end cleanly");

        assert!(matches!(
            end,
            LoginIoEnd::SilenceTimeout {
                code_submitted: false
            }
        ));
    }

    #[tokio::test(start_paused = true)]
    async fn a_fresh_artifact_wins_over_a_nonzero_exit() {
        let killed = Arc::new(AtomicBool::new(false));
        let handle = ScriptedLoginExec {
            chunks: VecDeque::from([
                (Duration::ZERO, TEST_URL_LINE),
                (Duration::from_secs(5), "post-auth setup failed\n"),
            ]),
            eof_after_script: true,
            exit_code: 1,
            killed: Arc::clone(&killed),
            due: None,
        };
        let env = test_login_env(Arc::new(OneExecDriver {
            handle: std::sync::Mutex::new(Some(Box::new(handle))),
        }));
        let profile = tempfile::tempdir().expect("a profile dir");
        let mut ch = login_channels();
        let sandbox = SandboxId::new("sb1");

        let flow = login_exec(
            &env,
            &sandbox,
            profile.path(),
            &ch.sink,
            &mut ch.inputs,
            &ch.cancel,
        );
        let feeder = async {
            let prompt = ch.prompts.recv().await.expect("a prompt");
            assert!(prompt.url.is_some());
            tokio::fs::write(profile.path().join(CREDENTIALS_FILE), "{}")
                .await
                .expect("the credentials should write");
            ch.input_tx
                .send("the-code".to_owned())
                .await
                .expect("the code should send");
        };
        let (result, ()) = tokio::join!(flow, feeder);

        assert!(
            result
                .expect("the credentialed exit should succeed")
                .is_none()
        );
        assert!(!killed.load(Ordering::SeqCst), "the process was killed");
    }

    #[tokio::test(start_paused = true)]
    async fn a_rejected_code_exit_fails_with_its_detail() {
        let killed = Arc::new(AtomicBool::new(false));
        let handle = ScriptedLoginExec {
            chunks: VecDeque::from([
                (Duration::ZERO, TEST_URL_LINE),
                (Duration::from_secs(1), "Invalid code\n"),
            ]),
            eof_after_script: true,
            exit_code: 1,
            killed: Arc::clone(&killed),
            due: None,
        };
        let env = test_login_env(Arc::new(OneExecDriver {
            handle: std::sync::Mutex::new(Some(Box::new(handle))),
        }));
        let profile = tempfile::tempdir().expect("a profile dir");
        let mut ch = login_channels();
        let sandbox = SandboxId::new("sb1");

        let flow = login_exec(
            &env,
            &sandbox,
            profile.path(),
            &ch.sink,
            &mut ch.inputs,
            &ch.cancel,
        );
        let feeder = async {
            let prompt = ch.prompts.recv().await.expect("a prompt");
            assert!(prompt.url.is_some());
            ch.input_tx
                .send("the-code".to_owned())
                .await
                .expect("the code should send");
        };
        let (result, ()) = tokio::join!(flow, feeder);

        let message = error_message(&result.expect_err("the rejected code should fail"));
        assert!(message.contains("exit 1"), "{message}");
        assert!(message.contains("Invalid code"), "{message}");
        assert!(!killed.load(Ordering::SeqCst), "the process was killed");
    }

    #[tokio::test(start_paused = true)]
    async fn an_exit_zero_with_preexisting_credentials_succeeds() {
        let killed = Arc::new(AtomicBool::new(false));
        let handle = ScriptedLoginExec {
            chunks: VecDeque::from([(Duration::ZERO, "Already logged in\n")]),
            eof_after_script: true,
            exit_code: 0,
            killed: Arc::clone(&killed),
            due: None,
        };
        let env = test_login_env(Arc::new(OneExecDriver {
            handle: std::sync::Mutex::new(Some(Box::new(handle))),
        }));
        let profile = tempfile::tempdir().expect("a profile dir");
        tokio::fs::write(profile.path().join(CREDENTIALS_FILE), "{}")
            .await
            .expect("the credentials should write");
        let mut ch = login_channels();
        let sandbox = SandboxId::new("sb1");

        let result = login_exec(
            &env,
            &sandbox,
            profile.path(),
            &ch.sink,
            &mut ch.inputs,
            &ch.cancel,
        )
        .await;

        assert!(result.expect("the logged-in exit should succeed").is_none());
        assert!(!killed.load(Ordering::SeqCst), "the process was killed");
    }

    #[tokio::test(start_paused = true)]
    async fn steady_output_cannot_starve_the_settle() {
        let killed = Arc::new(AtomicBool::new(false));
        let mut chunks = VecDeque::from([(Duration::ZERO, TEST_URL_LINE)]);
        chunks.extend(std::iter::repeat_n(
            (Duration::from_millis(200), "still setting up\n"),
            300,
        ));
        let handle = ScriptedLoginExec {
            chunks,
            eof_after_script: false,
            exit_code: 0,
            killed: Arc::clone(&killed),
            due: None,
        };
        let env = test_login_env(Arc::new(OneExecDriver {
            handle: std::sync::Mutex::new(Some(Box::new(handle))),
        }));
        let profile = tempfile::tempdir().expect("a profile dir");
        let mut ch = login_channels();
        let sandbox = SandboxId::new("sb1");
        let started = tokio::time::Instant::now();

        let flow = login_exec(
            &env,
            &sandbox,
            profile.path(),
            &ch.sink,
            &mut ch.inputs,
            &ch.cancel,
        );
        let feeder = async {
            let prompt = ch.prompts.recv().await.expect("a prompt");
            assert!(prompt.url.is_some());
            ch.input_tx
                .send("the-code".to_owned())
                .await
                .expect("the code should send");
            tokio::fs::write(profile.path().join(CREDENTIALS_FILE), "{}")
                .await
                .expect("the credentials should write");
        };
        let (result, ()) = tokio::join!(flow, feeder);

        assert!(result.expect("the settled login should succeed").is_none());
        assert!(killed.load(Ordering::SeqCst), "the process was not killed");
        assert!(started.elapsed() >= LOGIN_EXIT_GRACE);
        assert!(started.elapsed() <= LOGIN_EXIT_GRACE + Duration::from_secs(5));
    }

    #[tokio::test(start_paused = true)]
    async fn an_exit_zero_within_the_grace_succeeds_without_a_kill() {
        let killed = Arc::new(AtomicBool::new(false));
        let handle = ScriptedLoginExec {
            chunks: VecDeque::from([
                (Duration::ZERO, TEST_URL_LINE),
                (Duration::from_secs(5), "Login successful\n"),
            ]),
            eof_after_script: true,
            exit_code: 0,
            killed: Arc::clone(&killed),
            due: None,
        };
        let env = test_login_env(Arc::new(OneExecDriver {
            handle: std::sync::Mutex::new(Some(Box::new(handle))),
        }));
        let profile = tempfile::tempdir().expect("a profile dir");
        let mut ch = login_channels();
        let sandbox = SandboxId::new("sb1");

        let flow = login_exec(
            &env,
            &sandbox,
            profile.path(),
            &ch.sink,
            &mut ch.inputs,
            &ch.cancel,
        );
        let feeder = async {
            let prompt = ch.prompts.recv().await.expect("a prompt");
            assert!(prompt.url.is_some());
            tokio::fs::write(profile.path().join(CREDENTIALS_FILE), "{}")
                .await
                .expect("the credentials should write");
            ch.input_tx
                .send("the-code".to_owned())
                .await
                .expect("the code should send");
        };
        let (result, ()) = tokio::join!(flow, feeder);

        assert!(result.expect("the exited login should succeed").is_none());
        assert!(!killed.load(Ordering::SeqCst), "the process was killed");
    }

    #[tokio::test(start_paused = true)]
    async fn steady_chunks_within_the_window_reset_the_silence_deadline() {
        let mut handle = ScriptedLoginExec {
            chunks: VecDeque::from([
                (Duration::ZERO, "warming up\n"),
                (Duration::from_secs(100), "still going\n"),
                (Duration::from_secs(100), "nearly there\n"),
                (Duration::from_secs(100), "one more\n"),
            ]),
            eof_after_script: true,
            exit_code: 0,
            killed: Arc::new(AtomicBool::new(false)),
            due: None,
        };
        let mut ch = login_channels();

        let end = drive_login_io(
            &mut handle,
            Path::new("/nonexistent"),
            None,
            &ch.sink,
            &mut ch.inputs,
            &ch.cancel,
        )
        .await
        .expect("the io loop should end cleanly");

        assert!(matches!(
            end,
            LoginIoEnd::Process {
                outcome: LoginIoOutcome { exit: Some(0), .. },
                ..
            }
        ));
    }

    #[tokio::test(start_paused = true)]
    async fn awaiting_a_pasted_code_is_never_bounded() {
        let mut handle = ScriptedLoginExec {
            chunks: VecDeque::from([(Duration::ZERO, TEST_URL_LINE)]),
            eof_after_script: false,
            exit_code: 0,
            killed: Arc::new(AtomicBool::new(false)),
            due: None,
        };
        let mut ch = login_channels();

        let flow = drive_login_io(
            &mut handle,
            Path::new("/nonexistent"),
            None,
            &ch.sink,
            &mut ch.inputs,
            &ch.cancel,
        );
        tokio::pin!(flow);
        let early = tokio::select! {
            end = flow.as_mut() => Some(end),
            () = tokio::time::sleep(LOGIN_SILENCE_TIMEOUT * 10) => None,
        };
        assert!(early.is_none(), "the flow ended while awaiting the code");
        assert!(ch.prompts.recv().await.is_some(), "no prompt was relayed");

        ch.cancel.cancel();
        let end = flow.await.expect("the io loop should end cleanly");
        assert!(matches!(
            end,
            LoginIoEnd::Process {
                outcome: LoginIoOutcome { exit: None, .. },
                ..
            }
        ));
    }

    #[test]
    fn fork_transcript_resolves_the_project_path_only_when_the_file_exists() {
        let engine = ClaudeEngine::default();
        let dir = tempfile::tempdir().expect("tempdir");
        let id = "11111111-2222-3333-4444-555555555555";
        assert_eq!(engine.fork_transcript(dir.path(), id), None);

        let rel = PathBuf::from(format!("{TRANSCRIPT_ROOT}/{id}.jsonl"));
        std::fs::create_dir_all(dir.path().join(TRANSCRIPT_ROOT)).expect("transcript root");
        std::fs::write(dir.path().join(&rel), b"{}\n").expect("transcript");
        assert_eq!(engine.fork_transcript(dir.path(), id), Some(rel));
    }

    #[test]
    fn a_link_at_the_transcript_path_is_no_fork_transcript() {
        let engine = ClaudeEngine::default();
        let outside = tempfile::tempdir().expect("tempdir");
        let id = "11111111-2222-3333-4444-555555555555";
        let name = format!("{id}.jsonl");
        std::fs::write(outside.path().join(&name), b"{}\n").expect("host file");

        // The file itself, and the directory it is in.
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join(TRANSCRIPT_ROOT);
        std::fs::create_dir_all(&root).expect("transcript root");
        std::os::unix::fs::symlink(outside.path().join(&name), root.join(&name)).expect("link");
        assert_eq!(engine.fork_transcript(dir.path(), id), None);
        std::fs::remove_dir_all(&root).expect("clear the root");
        std::os::unix::fs::symlink(outside.path(), &root).expect("link");
        assert_eq!(engine.fork_transcript(dir.path(), id), None);
    }

    #[test]
    fn plant_fork_lands_the_prefix_at_the_same_relative_path_preserving_the_id() {
        let engine = ClaudeEngine::default();
        let dir = tempfile::tempdir().expect("tempdir");
        let id = "11111111-2222-3333-4444-555555555555";
        let prefix = ForkPrefix {
            native_id: id.to_owned(),
            path: transcript_rel(id),
            bytes: b"{\"type\":\"user\"}\n".to_vec(),
        };
        let planted = engine.plant_fork(&prefix, dir.path()).expect("plant");
        assert_eq!(planted, id);
        let path = dir.path().join(&prefix.path);
        assert_eq!(std::fs::read(&path).expect("planted file"), prefix.bytes);
        assert_eq!(
            engine.fork_transcript(dir.path(), id),
            Some(prefix.path.clone()),
            "the planted transcript resolves under the destination dir"
        );
        let stray: Vec<_> = std::fs::read_dir(path.parent().expect("parent"))
            .expect("read dir")
            .map(|e| e.expect("entry").file_name())
            .collect();
        assert_eq!(
            stray.len(),
            1,
            "no temp file survives the rename: {stray:?}"
        );
    }
}
