//! The opencode engine adapter: builds `opencode run` turn execs, the
//! inline `OPENCODE_CONFIG_CONTENT` config, the embedded turn plugin,
//! and the session-owned prologue file its `instructions` key names.
//!
//! Turns run headless with `--standalone --format json --auto`; the ctx
//! sandbox is the containment. The prompt rides on stdin, written and
//! then closed (the CLI reads non-TTY stdin to EOF before anything else,
//! so an open pipe gates the run indefinitely) and never argv, whose
//! per-string kernel cap and quote-wrapping corrupt large prompts.
//! Model strings pass through as `provider/model` slugs, with an
//! optional effort appended as `<model>#<effort>`; an unknown effort
//! fails the turn. `--thinking` rides every exec unless the settings
//! surface turns it off: it gates the emission of `reasoning` parts
//! only and never reaches the provider, so reasoning tokens are billed
//! either way. Resumed `run` turns look up the stored session id first
//! through `opencode --standalone api session.get` inside a single
//! `sh -c` exec so a missing session is reported distinctly before
//! `exec opencode run ...` runs. Auth is env-kind only:
//! `OPENROUTER_API_KEY` on the exec env alone authenticates, and no
//! credential artifact ever exists in the profile.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use async_trait::async_trait;
use serde_json::{Map, Value, json};

use ctx_engine::{
    AccountInfo, AuthStatus, Engine, EngineError, EngineId, ExecSpec, HealthReport, LoginCtx,
    LoginFlow, ModelInfo, OverloadSignal, Profile, ProfileAuth, RateLimitSignal, Sandbox,
    SessionFile, ShadowEntry, TurnEnd, TurnOutcome, TurnParser, TurnSpec, TurnUsage,
    UNRECOGNIZED_OUTPUT, UsageInfo, degraded, proxy_env, unsupported,
};
use ctx_image::cache::OPENCODE_PIN;
use ctx_image::config::EngineSettingsConfig;
use ctx_wire::kits::ResolvedKit;
use ctx_wire::profiles::ProfileKind;
use ctx_wire::wire::{AgentReasoning, AgentText, Event, Log, ToolFinished, ToolStarted};

use crate::codex_text;
use crate::helpers::{now_unix_secs, strip_ansi};

pub const ENGINE_ID: &str = "opencode";

/// The keys of the `[engines.opencode.settings]` surface.
const SETTINGS_KEYS: [&str; 12] = [
    "deny",
    "disable_bundled_skills",
    "disable_workflows",
    "compaction_auto",
    "compaction_preserve_recent_tokens",
    "compaction_reserved",
    "subagent_depth",
    "tool_output_max_lines",
    "tool_output_max_bytes",
    "shell",
    "snapshot",
    "thinking",
];

/// Tools always denied on every opencode drive; ACP shares this list
/// and `run` adds `question`.
const ALWAYS_DENIED: [&str; 7] = [
    "execute",
    "websearch",
    "automation*",
    "opencode*",
    "generate*",
    "classify",
    "machine*",
];

/// Timeout cap (ms) applied by the turn plugin to `background: true`
/// shell calls on `opencode run`.
const RUN_BACKGROUND_TIMEOUT_MS: u64 = 600_000;

/// The embedded turn plugin's `package.json`, materialized into the
/// session's engine-state dir.
const PLUGIN_PACKAGE_JSON: &str = include_str!("opencode_plugin/package.json");

/// The embedded turn plugin's `index.js`, materialized into the
/// session's engine-state dir.
const PLUGIN_INDEX_JS: &str = include_str!("opencode_plugin/index.js");

/// Relative paths of the turn plugin files under the session's
/// engine-state dir.
const PLUGIN_PACKAGE_FILE: &str = "ctx-turn/package.json";
const PLUGIN_INDEX_FILE: &str = "ctx-turn/index.js";

/// In-container directory where the turn plugin materializes.
const PLUGIN_CONTAINER_DIR: &str = "/ctx/engine/opencode/ctx-turn";

/// Stderr marker emitted by the resume lookup wrapper only when
/// `api session.get` reports `SessionNotFoundError`.
const LOST_SESSION_MARKER: &str = "CTX_OPENCODE_SESSION_NOT_FOUND";

/// Stderr marker emitted by the resume lookup wrapper when
/// `api session.get` fails for any reason other than
/// `SessionNotFoundError`.
const LOOKUP_FAILED_MARKER: &str = "CTX_OPENCODE_LOOKUP_FAILED";

/// Positional-argument `sh -c` wrapper for resumed `run` turns:
/// `$1` is the opencode binary, `$2` is the session id, and `$3..` are
/// the `run` arguments. The lookup reads stdin from `/dev/null` and
/// captures its output so stdout stays pure JSON and stdin reaches
/// `exec "$bin" "$@"` untouched.
const RESUME_LOOKUP_SCRIPT: &str = "\
bin=$1; sid=$2; shift 2; \
out=$(\"$bin\" --standalone api session.get --param \"sessionID=$sid\" </dev/null 2>&1); \
rc=$?; \
if [ \"$rc\" -ne 0 ]; then \
  case \"$out\" in \
    *'\"_tag\":\"SessionNotFoundError\"'*|*'\"_tag\": \"SessionNotFoundError\"'*) \
      printf '%s\\n' 'CTX_OPENCODE_SESSION_NOT_FOUND' >&2; \
      exit 66 ;; \
  esac; \
  printf '%s\\n' 'CTX_OPENCODE_LOOKUP_FAILED' >&2; \
  if [ -n \"$out\" ]; then printf '%s\\n' \"$out\" >&2; fi; \
  exit \"$rc\"; \
fi; \
exec \"$bin\" \"$@\"";

/// Prefix used on warn logs for foreign-session stdout records.
const FOREIGN_SESSION_PREFIX: &str = "foreign-session engine output: ";

/// The engine-native settings surface from
/// `[engines.opencode.settings]`: operator-set opencode config keys,
/// rendered into the inline `OPENCODE_CONFIG_CONTENT` JSON beside the
/// adapter's own keys. `deny`, `disable_workflows` (opencode's `task`
/// tool), and `disable_bundled_skills` (its `skill` tool) merge into
/// the `tools` map of `{"<name>": false}` entries alongside the
/// always-denied tool list; `compaction_*` and `tool_output_*` render
/// as the `compaction` and `tool_output` objects, each carrying only
/// the set fields, and `subagent_depth` renders under
/// `experimental.subagent_depth`. `thinking` is the one argv key: it
/// decides whether the exec carries `--thinking`, on unless set
/// `false`, and never enters the config.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OpencodeSettings {
    deny: Vec<String>,
    disable_bundled_skills: bool,
    disable_workflows: bool,
    compaction_auto: Option<bool>,
    compaction_preserve_recent_tokens: Option<u64>,
    compaction_reserved: Option<u64>,
    subagent_depth: Option<u64>,
    tool_output_max_lines: Option<u64>,
    tool_output_max_bytes: Option<u64>,
    shell: Option<String>,
    snapshot: Option<bool>,
    thinking: Option<bool>,
}

impl OpencodeSettings {
    /// Validates and builds the surface from
    /// `[engines.opencode.settings]`. A key another engine's surface
    /// owns is refused naming this engine. Deny entries must be bare
    /// tool names (`[A-Za-z][A-Za-z0-9_]*`), duplicates collapsing:
    /// the engine wildcard-matches `tools` keys (`"*"` strips every
    /// tool), so a wildcard entry is refused rather than passed
    /// through. The `tool_output_*` values must be greater than zero
    /// and `shell` must be non-empty; a well-formed `shell` value
    /// naming a nonexistent path stays unvalidatable, the engine
    /// accepting it and falling back to bash.
    ///
    /// # Errors
    ///
    /// Returns the rejected key's failure, for the caller to fail
    /// config load with.
    pub fn from_config(config: &EngineSettingsConfig) -> Result<Self, String> {
        for key in config.set_keys() {
            if !SETTINGS_KEYS.contains(&key) {
                return Err(format!(
                    "[engines.opencode.settings] key {key:?} is not an opencode settings key"
                ));
            }
        }
        let mut deny: Vec<String> = Vec::new();
        for entry in config.deny.as_deref().unwrap_or_default() {
            if entry.contains('*') {
                return Err(format!(
                    "[engines.opencode.settings] deny entry {entry:?} is a wildcard; \
                     deny takes bare tool names only"
                ));
            }
            if !is_bare_tool_name(entry) {
                return Err(format!(
                    "[engines.opencode.settings] deny entry {entry:?} is not a bare \
                     tool name"
                ));
            }
            if !deny.iter().any(|kept| kept == entry) {
                deny.push(entry.clone());
            }
        }
        for (key, value) in [
            ("tool_output_max_lines", config.tool_output_max_lines),
            ("tool_output_max_bytes", config.tool_output_max_bytes),
        ] {
            if value == Some(0) {
                return Err(format!(
                    "[engines.opencode.settings] {key} must be greater than zero"
                ));
            }
        }
        if config.shell.as_deref() == Some("") {
            return Err("[engines.opencode.settings] shell must be a non-empty string".to_owned());
        }
        Ok(Self {
            deny,
            disable_bundled_skills: config.disable_bundled_skills,
            disable_workflows: config.disable_workflows,
            compaction_auto: config.compaction_auto,
            compaction_preserve_recent_tokens: config.compaction_preserve_recent_tokens,
            compaction_reserved: config.compaction_reserved,
            subagent_depth: config.subagent_depth,
            tool_output_max_lines: config.tool_output_max_lines,
            tool_output_max_bytes: config.tool_output_max_bytes,
            shell: config.shell.clone(),
            snapshot: config.snapshot,
            thinking: config.thinking,
        })
    }

    /// Whether the exec carries `--thinking`: on unless the surface
    /// sets `thinking = false`.
    fn thinking(&self) -> bool {
        self.thinking != Some(false)
    }

    /// Builds the `tools` deny map shared by `run` (with `question`
    /// denied) and ACP (with `question` allowed). No key re-enables a
    /// denied tool.
    fn render_tools(&self, deny_question: bool) -> Map<String, Value> {
        let mut tools = Map::new();
        for name in ALWAYS_DENIED {
            tools.insert(name.to_owned(), Value::Bool(false));
        }
        if deny_question {
            tools.insert("question".to_owned(), Value::Bool(false));
        }
        for name in &self.deny {
            tools.insert(name.clone(), Value::Bool(false));
        }
        if self.disable_workflows {
            tools.insert("task".to_owned(), Value::Bool(false));
        }
        if self.disable_bundled_skills {
            tools.insert("skill".to_owned(), Value::Bool(false));
        }
        tools
    }

    /// Folds the surface into the inline config: the merged `tools`
    /// map, the `compaction`, `experimental`, and `tool_output`
    /// objects carrying only their set fields, and the scalar keys.
    /// `permission` is never rendered.
    fn render(&self, config: &mut Value, deny_question: bool) {
        config["tools"] = Value::Object(self.render_tools(deny_question));
        let compaction: Map<String, Value> = [
            ("auto", self.compaction_auto.map(Value::from)),
            (
                "preserve_recent_tokens",
                self.compaction_preserve_recent_tokens.map(Value::from),
            ),
            ("reserved", self.compaction_reserved.map(Value::from)),
        ]
        .into_iter()
        .filter_map(|(key, value)| value.map(|v| (key.to_owned(), v)))
        .collect();
        if !compaction.is_empty() {
            config["compaction"] = Value::Object(compaction);
        }
        if let Some(depth) = self.subagent_depth {
            config["experimental"] = json!({ "subagent_depth": depth });
        }
        let tool_output: Map<String, Value> = [
            ("max_lines", self.tool_output_max_lines),
            ("max_bytes", self.tool_output_max_bytes),
        ]
        .into_iter()
        .filter_map(|(key, value)| value.map(|v| (key.to_owned(), Value::from(v))))
        .collect();
        if !tool_output.is_empty() {
            config["tool_output"] = Value::Object(tool_output);
        }
        if let Some(shell) = &self.shell {
            config["shell"] = json!(shell);
        }
        if let Some(snapshot) = self.snapshot {
            config["snapshot"] = json!(snapshot);
        }
    }
}

/// Whether a deny entry is a bare tool name: `[A-Za-z][A-Za-z0-9_]*`.
fn is_bare_tool_name(entry: &str) -> bool {
    let mut chars = entry.chars();
    chars
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic())
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// The opencode CLI's fixed path inside the sandbox: the pinned
/// version's cache directory mounts read-only at
/// `/ctx/engine-bin/opencode`.
const BIN: &str = "/ctx/engine-bin/opencode/opencode";

/// The profile mount, opencode's `HOME`: the one lever that relocates
/// all four of its roots (config, data, state, cache).
const PROFILE_HOME: &str = "/ctx/profile/opencode";

/// Everything opencode writes under its `HOME` besides the
/// profile-owned artifacts (`auth.json`, `mcp-auth.json`, the
/// `.config/opencode` tree, `.cache/opencode`), which live beside the
/// symlinked entries, so `.local/share/opencode` is a real directory.
///
/// Every directory target must exist before the engine runs: opencode
/// crashes at startup on a dangling directory symlink (a non-recursive
/// mkdir dying EEXIST). The sqlite `-wal`/`-shm` sidecars need no
/// entries: sqlite resolves the main db symlink and creates its
/// journals next to the resolved file.
const SHADOW: &[ShadowEntry] = &[
    ShadowEntry::dir(".local/share/opencode/log"),
    ShadowEntry::dir(".local/share/opencode/repos"),
    ShadowEntry::dir(".local/share/opencode/storage"),
    ShadowEntry::dir(".local/share/opencode/snapshot"),
    ShadowEntry::dir(".local/share/opencode/worktree"),
    ShadowEntry::dir(".local/share/opencode/plans"),
    ShadowEntry::dir(".local/share/opencode/tool-output"),
    ShadowEntry::dir(".local/share/opencode/shell"),
    ShadowEntry::dir(".local/share/opencode/blobs"),
    ShadowEntry::dir(".local/share/opencode/artifacts"),
    ShadowEntry::dir(".local/share/opencode/scratch"),
    ShadowEntry::dir(".local/share/opencode/files"),
    ShadowEntry::dir(".local/state/opencode"),
    ShadowEntry::file(".local/share/opencode/opencode.db"),
];

/// The ctx-authored prologue file, named relative to the session's
/// engine-state dir.
const PROLOGUE_FILE: &str = "prologue.md";

/// The prologue file's in-container path, the value the inline
/// config's `instructions` key carries: the session engine-state dir
/// mounts at `/ctx/engine/opencode`.
const PROLOGUE_CONTAINER: &str = "/ctx/engine/opencode/prologue.md";

/// The pinned env every turn exec carries beside `HOME` and the inline
/// config: the model-catalog fetch, share, autoupdate, the workspace
/// `CLAUDE.md` fallback, and the default plugins all off, and a dumb
/// terminal.
const PINNED_ENV: [(&str, &str); 6] = [
    ("OPENCODE_DISABLE_MODELS_FETCH", "1"),
    ("OPENCODE_DISABLE_SHARE", "1"),
    ("OPENCODE_DISABLE_AUTOUPDATE", "1"),
    ("OPENCODE_DISABLE_CLAUDE_CODE", "1"),
    ("OPENCODE_DISABLE_DEFAULT_PLUGINS", "1"),
    ("TERM", "dumb"),
];

/// Reserved beyond the keys the exec env itself sets: each XDG var
/// independently relocates one opencode root out of the profile, and
/// the `OPENCODE_*` levers reroute config, auth, passwords, flags,
/// models, home, the sqlite store, or permissions out from under the
/// session. `OPENROUTER_API_KEY` stays unreserved as the auth surface
/// env-kind profiles set.
const RESERVED_ENV_EXTRA: [&str; 16] = [
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_STATE_HOME",
    "XDG_CACHE_HOME",
    "OPENCODE_AUTH_CONTENT",
    "OPENCODE_CONFIG",
    "OPENCODE_CONFIG_DIR",
    "OPENCODE_DB",
    "OPENCODE_PERMISSION",
    "OPENCODE_PASSWORD",
    "OPENCODE_SERVER_PASSWORD",
    "OPENCODE_FLAGS",
    "OPENCODE_MODELS_URL",
    "OPENCODE_MODELS_PATH",
    "OPENCODE_CLI_CONFIG_CONTENT",
    "OPENCODE_TEST_HOME",
];

/// The opencode engine adapter.
#[derive(Debug, Clone, Default)]
pub struct OpencodeEngine {
    /// Model string to context window in tokens, matched exactly, from
    /// `[engines.opencode].windows`. No model-name rule exists: names
    /// the map misses fall to `default_window`, then to no window.
    windows: BTreeMap<String, u64>,
    /// Window for models the map misses, from
    /// `[engines.opencode].default_window`.
    default_window: Option<u64>,
    /// The engine-native settings surface rendered into every exec's
    /// inline config; empty unless config sets it.
    settings: OpencodeSettings,
}

impl OpencodeEngine {
    /// Builds the opencode adapter.
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds the adapter with a model-to-window map from
    /// `[engines.opencode].windows`.
    pub fn with_windows(windows: BTreeMap<String, u64>) -> Self {
        Self {
            windows,
            ..Self::default()
        }
    }

    /// Sets the window for models the map misses, from
    /// `[engines.opencode].default_window`.
    #[must_use]
    pub fn with_default_window(mut self, window: u64) -> Self {
        self.default_window = Some(window);
        self
    }

    /// Sets the engine-native settings surface from
    /// `[engines.opencode.settings]`.
    #[must_use]
    pub fn with_settings(mut self, settings: OpencodeSettings) -> Self {
        self.settings = settings;
        self
    }
}

#[async_trait]
impl Engine for OpencodeEngine {
    fn id(&self) -> EngineId {
        EngineId::new(ENGINE_ID)
    }

    fn min_version(&self) -> Option<&'static str> {
        Some(OPENCODE_PIN)
    }

    fn provider_domains(&self) -> Vec<String> {
        vec!["openrouter.ai".to_owned()]
    }

    fn turn_command(&self, t: &TurnSpec) -> ExecSpec {
        let model_arg = match &t.effort {
            Some(effort) => format!("{}#{effort}", t.model),
            None => t.model.clone(),
        };
        let mut run_args: Vec<String> = ["run", "--standalone", "--format", "json", "--auto", "-m"]
            .map(str::to_owned)
            .to_vec();
        run_args.push(model_arg);
        if self.settings.thinking() {
            run_args.push("--thinking".to_owned());
        }
        let argv = if let Some(session) = &t.engine_session {
            run_args.push("--session".to_owned());
            run_args.push(session.clone());
            let mut wrapped = vec![
                "sh".to_owned(),
                "-c".to_owned(),
                RESUME_LOOKUP_SCRIPT.to_owned(),
                "_".to_owned(),
                BIN.to_owned(),
                session.clone(),
            ];
            wrapped.extend(run_args);
            wrapped
        } else {
            let mut argv = vec![BIN.to_owned()];
            argv.extend(run_args);
            argv
        };
        ExecSpec::Sandbox {
            argv,
            env: opencode_env(
                &t.model,
                t.prologue.is_some(),
                &self.settings,
                true,
                &run_plugin_options(),
            ),
            cwd: Some("/workspace".to_owned()),
            stdin: Some(effective_prompt(t)),
            interactive: false,
            tty: false,
        }
    }

    fn parser(&self) -> Box<dyn TurnParser> {
        Box::new(OpencodeParser::default())
    }

    fn shadow_entries(&self) -> &'static [ShadowEntry] {
        SHADOW
    }

    fn session_files(
        &self,
        prologue: Option<&str>,
        _kit: Option<&ResolvedKit>,
        _auth: &ProfileAuth,
    ) -> Vec<SessionFile> {
        let mut files = vec![
            SessionFile {
                name: PLUGIN_PACKAGE_FILE.to_owned(),
                content: PLUGIN_PACKAGE_JSON.to_owned(),
            },
            SessionFile {
                name: PLUGIN_INDEX_FILE.to_owned(),
                content: PLUGIN_INDEX_JS.to_owned(),
            },
        ];
        if let Some(prologue) = prologue {
            files.push(SessionFile {
                name: PROLOGUE_FILE.to_owned(),
                content: prologue.to_owned(),
            });
        }
        files
    }

    fn context_window(&self, model: &str) -> Option<u64> {
        // The `run` stream never reports a window, so config is the only
        // source: the model's nominal context window per slug. None
        // arms no ladder and `context.usage` stays absent.
        self.windows.get(model).copied().or(self.default_window)
    }

    fn extra_in_prompt(&self) -> bool {
        true
    }

    fn reports_cost(&self) -> bool {
        // Every `step_finish` carries a `cost` the usage fold sums into
        // `cost_usd`.
        true
    }

    fn guard_verified(&self) -> bool {
        true
    }

    fn reserved_env_keys(&self) -> Vec<String> {
        // The model, prologue, settings, and plugin arguments shape only
        // values; the key set is fixed.
        opencode_env("", false, &self.settings, true, &run_plugin_options())
            .into_iter()
            .map(|(key, _)| key)
            .chain(RESERVED_ENV_EXTRA.map(str::to_owned))
            .collect()
    }

    fn required_auth_keys(&self) -> &'static [&'static str] {
        &["OPENROUTER_API_KEY"]
    }

    fn supported_profile_kinds(&self) -> &'static [ProfileKind] {
        &[ProfileKind::Env]
    }

    /// Env-kind profiles have no login flow, and interactive
    /// `auth.json` flows are not offered.
    async fn login(&self, _l: LoginCtx<'_>) -> Result<LoginFlow, EngineError> {
        Err(unsupported("login"))
    }

    /// The profile directory holds no credential artifacts on any
    /// opencode path; env-kind profiles answer from their env map
    /// before this inspection is consulted.
    async fn auth_status(&self, _p: &Profile) -> Result<AuthStatus, EngineError> {
        Ok(AuthStatus::Unauthenticated)
    }

    async fn account(&self, _p: &Profile) -> AccountInfo {
        AccountInfo::default()
    }

    async fn models(&self, _p: &Profile) -> Result<Vec<ModelInfo>, EngineError> {
        Err(unsupported("models"))
    }

    async fn usage(&self, _p: &Profile) -> Result<UsageInfo, EngineError> {
        Err(unsupported("usage"))
    }

    /// There is never a credential artifact to remove, so logout is
    /// the idempotent no-op the trait contract names.
    async fn logout(&self, _p: &Profile) -> Result<(), EngineError> {
        Ok(())
    }

    async fn health(&self, _s: &dyn Sandbox) -> Result<HealthReport, EngineError> {
        Err(unsupported("health"))
    }
}

/// Plugin options passed on `opencode run`: hold disabled, background
/// shell timeout clamped to 600 s.
fn run_plugin_options() -> Value {
    json!({
        "hold": false,
        "backgroundTimeoutMs": RUN_BACKGROUND_TIMEOUT_MS,
    })
}

/// The env every opencode exec gets: the profile as `HOME`, the inline
/// config, the pinned disable set, and the loopback proxy bridge.
fn opencode_env(
    model: &str,
    prologue: bool,
    settings: &OpencodeSettings,
    deny_question: bool,
    plugin_options: &Value,
) -> Vec<(String, String)> {
    let mut env = vec![
        ("HOME".to_owned(), PROFILE_HOME.to_owned()),
        (
            "OPENCODE_CONFIG_CONTENT".to_owned(),
            config_content(model, prologue, settings, deny_question, plugin_options),
        ),
    ];
    env.extend(PINNED_ENV.map(|(k, v)| (k.to_owned(), v.to_owned())));
    env.extend(proxy_env());
    env
}

/// The inline config `OPENCODE_CONFIG_CONTENT` carries: share and
/// autoupdate pinned off, `small_model` pinned to the turn's model,
/// `plugins` pointing at the embedded turn plugin, `instructions`
/// naming the prologue file when the session authored one, and the
/// `[engines.opencode.settings]` surface's keys (plus the always-denied
/// tools).
fn config_content(
    model: &str,
    prologue: bool,
    settings: &OpencodeSettings,
    deny_question: bool,
    plugin_options: &Value,
) -> String {
    let mut config = json!({
        "share": "disabled",
        "autoupdate": false,
        "small_model": model,
        "plugins": [
            {
                "package": PLUGIN_CONTAINER_DIR,
                "options": plugin_options,
            }
        ],
    });
    if prologue {
        config["instructions"] = json!([PROLOGUE_CONTAINER]);
    }
    settings.render(&mut config, deny_question);
    config.to_string()
}

/// The turn's prompt as opencode receives it. A definition's
/// `system_prompt_extra` has no per-agent surface here (the shared
/// prologue file cannot carry per-agent text), so it is prepended to
/// the prompt of any turn that starts a fresh session: the agent's
/// first turn, and the first turn of a fresh-session fallback, where
/// the fresh session discards the history that carried it.
fn effective_prompt(t: &TurnSpec) -> String {
    match (&t.system_prompt_extra, &t.engine_session) {
        (Some(extra), None) => format!("{extra}\n\n{}", t.prompt),
        _ => t.prompt.clone(),
    }
}

/// A rate-limit or overload signal recorded from a `retry` record,
/// applied only if the turn stalls or dies without a later progress
/// record or terminal error.
#[derive(Debug)]
enum PendingRetry {
    RateLimit(RateLimitSignal),
    Overload(OverloadSignal),
}

/// Stderr marker emitted by the resume lookup wrapper before `opencode run`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LookupMarker {
    NotFound,
    Failed,
}

/// Turn-stream lifecycle phase and bound session ID.
#[derive(Debug, Default)]
enum StreamPhase {
    /// No owned stdout record has arrived yet; no session ID is bound.
    #[default]
    PreSession,
    /// Owned stdout has bound a session ID and the stream is active or
    /// ended outside background wait.
    Active { session: String },
    /// Owned stdout has bound a session ID and a final `step_finish`
    /// (`reason == "stop"`) put the turn in background wait.
    WaitingBackground { session: String },
}

impl StreamPhase {
    fn session(&self) -> Option<&str> {
        match self {
            Self::PreSession => None,
            Self::Active { session } | Self::WaitingBackground { session } => Some(session),
        }
    }

    fn into_session(self) -> Option<String> {
        match self {
            Self::PreSession => None,
            Self::Active { session } | Self::WaitingBackground { session } => Some(session),
        }
    }

    fn is_waiting_bg(&self) -> bool {
        matches!(self, Self::WaitingBackground { .. })
    }

    fn set_active(&mut self) {
        if let Self::WaitingBackground { session } = self {
            *self = Self::Active {
                session: std::mem::take(session),
            };
        }
    }

    fn set_waiting_bg(&mut self) {
        if let Self::Active { session } = self {
            *self = Self::WaitingBackground {
                session: std::mem::take(session),
            };
        }
    }
}

/// The `opencode run --standalone --format json` stream normalizer;
/// one per turn.
///
/// Record shapes on the stream are `{type, timestamp, sessionID, part}`
/// (`step_start`, `text`, `reasoning`, `tool_use`, `step_finish`),
/// `{type: "retry", timestamp, sessionID, attempt, nextRetryAt, error}`,
/// `{type: "background_wait", timestamp, sessionID, jobs}`, and
/// `{type: "error", timestamp, sessionID, error}`. A pre-session
/// `error` may carry an empty `sessionID`, which fails the turn with
/// `input_undelivered` set and binds no session id. Events bearing a
/// different `sessionID` are foreign and degrade to a scrubbed warning.
/// `text` and `reasoning` parts arrive whole; `tool_use` parts arrive
/// once after completion and synthesize `tool.started` and
/// `tool.finished`. Usage sums element-wise over every owned
/// `step_finish` (reasoning folds into `output_tokens`); occupancy
/// reads `tokens.total` (or the token sum when `total` is absent) on
/// non-error `step_finish` records.
/// `background_wait()` is true from a final `step_finish` (`reason ==
/// "stop"`) until the next record starting a step or tool. A resumed
/// turn's lookup wrapper emits a dedicated stderr marker only on
/// `SessionNotFoundError`, which sets `lost_session` and
/// `input_undelivered` when no owned stdout arrived; any other lookup
/// failure marks `input_undelivered` without `lost_session`.
#[derive(Debug, Default)]
pub struct OpencodeParser {
    outcome: TurnOutcome,
    usage: UsageSum,
    /// The occupancy snapshot `settle` harvests.
    occupancy: Option<u64>,
    /// Turn-stream lifecycle phase and bound session ID.
    phase: StreamPhase,
    /// Pending rate-limit or overload signal from the latest `retry`,
    /// cleared on progress and applied in `finish` only if the turn
    /// ends without a terminal classification.
    pending_retry: Option<PendingRetry>,
    /// Marker emitted by the resume lookup wrapper on stderr, if any.
    lookup_marker: Option<LookupMarker>,
    /// Tracks multiline provider bodies across stderr lines.
    stderr_lines: codex_text::Lines,
}

/// Element-wise sums over the turn's owned `step_finish` events, the
/// only carriers of `tokens` and `cost`. Per-step values are
/// per-request billing facts: a cache read is charged per request, so
/// `cache_read` is never deduplicated, and nothing is take-last; it
/// stays `None` until a step reports one.
/// `reasoning` counts the tokens the stream reports outside `output`;
/// the wire fold adds the two.
#[derive(Debug, Default)]
struct UsageSum {
    input: u64,
    output: u64,
    reasoning: u64,
    cache_read: Option<u64>,
    cache_write: u64,
    cost: f64,
}

impl TurnParser for OpencodeParser {
    fn feed_line(&mut self, line: &str) -> Vec<Event> {
        let Ok(Value::Object(record)) = serde_json::from_str::<Value>(line) else {
            return vec![fit_opencode_event(degraded(line))];
        };
        let record_type = record.get("type").and_then(Value::as_str);
        let session = record
            .get("sessionID")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty());

        if record_type == Some("error") && session.is_none() {
            return self.fail(record.get("error"));
        }

        let Some(session) = session else {
            return vec![fit_opencode_event(degraded(line))];
        };
        if let Some(owned) = self.phase.session() {
            if owned != session {
                return vec![fit_opencode_event(Event::Log(Log {
                    level: "warn".to_owned(),
                    message: format!("{FOREIGN_SESSION_PREFIX}{line}"),
                }))];
            }
        } else {
            self.phase = StreamPhase::Active {
                session: session.to_owned(),
            };
        }

        let part = record.get("part").and_then(Value::as_object);
        match record_type {
            Some("step_start") => {
                self.on_progress();
                Vec::new()
            }
            Some("text") => {
                self.on_progress();
                let text = part
                    .and_then(|p| p.get("text"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if text.is_empty() {
                    return Vec::new();
                }
                self.outcome.final_text = Some(text.to_owned());
                vec![Event::AgentText(AgentText {
                    agent_id: String::new(),
                    text: text.to_owned(),
                    r#final: Some(true),
                })]
            }
            Some("reasoning") => {
                self.on_progress();
                let summary = part
                    .and_then(|p| p.get("text"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if summary.is_empty() {
                    return Vec::new();
                }
                vec![Event::AgentReasoning(AgentReasoning {
                    agent_id: String::new(),
                    summary: summary.to_owned(),
                })]
            }
            Some("tool_use") => {
                self.on_progress();
                match part.and_then(tool_pair) {
                    Some(events) => events,
                    None => vec![fit_opencode_event(degraded(line))],
                }
            }
            Some("step_finish") => {
                self.on_step_finish(part);
                Vec::new()
            }
            Some("retry") => self.on_retry(&record),
            Some("background_wait") => on_background_wait(&record),
            Some("error") => self.fail(record.get("error")),
            _ => {
                // Unknown owned shapes degrade, and as the last owned
                // event still classify truncation under the total rule.
                self.outcome.end = None;
                self.phase.set_active();
                vec![fit_opencode_event(degraded(line))]
            }
        }
    }

    fn feed_stderr_line(&mut self, line: &str) -> Vec<Event> {
        let stripped = strip_ansi(line);
        let line = stripped.trim();
        if line.is_empty() {
            return Vec::new();
        }
        if line == LOST_SESSION_MARKER {
            self.lookup_marker = Some(LookupMarker::NotFound);
            return vec![Event::Log(Log {
                level: "warn".to_owned(),
                message: "opencode stderr: session not found".to_owned(),
            })];
        }
        if line == LOOKUP_FAILED_MARKER {
            if self.lookup_marker != Some(LookupMarker::NotFound) {
                self.lookup_marker = Some(LookupMarker::Failed);
            }
            return vec![Event::Log(Log {
                level: "warn".to_owned(),
                message: "opencode stderr: session lookup failed".to_owned(),
            })];
        }
        let Some(shown) = self.stderr_lines.show(line) else {
            return Vec::new();
        };
        let scrubbed = scrub_opencode_text(&shown);
        if scrubbed.is_empty() {
            return Vec::new();
        }
        vec![Event::Log(Log {
            level: "warn".to_owned(),
            message: format!("opencode stderr: {scrubbed}"),
        })]
    }

    fn engine_session(&self) -> Option<String> {
        self.phase.session().map(str::to_owned)
    }

    fn occupancy(&self) -> Option<u64> {
        self.occupancy
    }

    fn background_wait(&self) -> bool {
        self.phase.is_waiting_bg()
    }

    fn answer_waiting(&self) -> bool {
        self.phase.is_waiting_bg()
            && self.outcome.end == Some(TurnEnd::Completed)
            && self.outcome.final_text.is_some()
    }

    fn finish(mut self: Box<Self>) -> TurnOutcome {
        if self.outcome.end.is_none()
            && let Some(pending) = self.pending_retry.take()
        {
            match pending {
                PendingRetry::RateLimit(signal) => {
                    self.outcome.overload = None;
                    self.outcome.rate_limit = Some(signal);
                }
                PendingRetry::Overload(signal) => {
                    self.outcome.rate_limit = None;
                    self.outcome.overload = Some(signal);
                }
            }
        }
        // Only the lookup wrapper's markers arriving before any owned
        // stdout classify a missing session or pre-exec lookup failure.
        if let Some(session) = self.phase.into_session() {
            self.outcome.engine_session = Some(session);
        } else {
            match self.lookup_marker {
                Some(LookupMarker::NotFound) => {
                    self.outcome.lost_session = true;
                    self.outcome.input_undelivered = true;
                }
                Some(LookupMarker::Failed) => {
                    self.outcome.input_undelivered = true;
                }
                None => {}
            }
        }
        fit_opencode_outcome(self.outcome)
    }
}

impl OpencodeParser {
    /// Marks forward progress within a turn: clears any prior terminal
    /// completion, leaves background wait, and drops pending retry signals.
    fn on_progress(&mut self) {
        self.outcome.end = None;
        self.phase.set_active();
        self.pending_retry = None;
    }

    /// Processes a `step_finish` part. Late `reason == "error"` steps
    /// following a final `stop` still fold into cumulative usage without
    /// overwriting occupancy or disturbing the completed state.
    fn on_step_finish(&mut self, part: Option<&Map<String, Value>>) {
        let reason = part.and_then(|p| p.get("reason")).and_then(Value::as_str);
        let is_error = reason == Some("error");
        self.settle(part, !is_error);
        if !is_error {
            self.pending_retry = None;
            self.outcome.end = Some(TurnEnd::Completed);
            if reason == Some("stop") {
                self.phase.set_waiting_bg();
            } else {
                self.phase.set_active();
            }
        }
    }

    /// Folds one `step_finish` into the turn's usage sums and restates
    /// the outcome's wire fold: the cache fields count input-side,
    /// `output` and `reasoning` are output-side, and the summed `cost`
    /// rides through. When `record_occupancy` is true (non-error
    /// steps), occupancy reads `tokens.total` when present and falls
    /// back to the step's token sum when `tokens` is an object without
    /// `total`.
    fn settle(&mut self, part: Option<&Map<String, Value>>, record_occupancy: bool) {
        let tokens = part.and_then(|p| p.get("tokens"));
        let count = |value: Option<&Value>| value.and_then(Value::as_u64).unwrap_or(0);
        let cache = tokens.and_then(|t| t.get("cache"));
        let step_input = count(tokens.and_then(|t| t.get("input")));
        let step_output = count(tokens.and_then(|t| t.get("output")));
        let step_reasoning = count(tokens.and_then(|t| t.get("reasoning")));
        let step_cache_read = cache.and_then(|c| c.get("read")).and_then(Value::as_u64);
        let step_cache_write = count(cache.and_then(|c| c.get("write")));

        if record_occupancy && let Some(tokens_obj) = tokens.and_then(Value::as_object) {
            let total = tokens_obj
                .get("total")
                .and_then(Value::as_u64)
                .unwrap_or_else(|| {
                    step_input
                        .saturating_add(step_output)
                        .saturating_add(step_reasoning)
                        .saturating_add(step_cache_read.unwrap_or(0))
                        .saturating_add(step_cache_write)
                });
            self.occupancy = Some(total);
        }

        self.usage.input += step_input;
        self.usage.output += step_output;
        self.usage.reasoning += step_reasoning;
        if let Some(read) = step_cache_read {
            *self.usage.cache_read.get_or_insert(0) += read;
        }
        self.usage.cache_write += step_cache_write;
        self.usage.cost += part
            .and_then(|p| p.get("cost"))
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        self.outcome.usage = Some(TurnUsage {
            input_tokens: self.usage.input
                + self.usage.cache_read.unwrap_or(0)
                + self.usage.cache_write,
            cached_input_tokens: self.usage.cache_read,
            output_tokens: self.usage.output + self.usage.reasoning,
            cost_usd: Some(self.usage.cost),
        });
    }

    /// Logs a `retry` record at level `warn` with its type, attempt,
    /// and next retry time (never a response body) and records a
    /// pending rate-limit or overload signal for the stall/death path.
    fn on_retry(&mut self, record: &Map<String, Value>) -> Vec<Event> {
        let error = record.get("error");
        let parsed = parse_v2_error(error);
        let mut message = format!("opencode retry: {}", parsed.err_type);
        let mut detail = Vec::new();
        if let Some(attempt) = record.get("attempt").and_then(Value::as_u64) {
            detail.push(format!("attempt {attempt}"));
        }
        if let Some(next_retry_at) = record.get("nextRetryAt").and_then(Value::as_i64) {
            detail.push(format!("next {next_retry_at}"));
        }
        if let Some(status) = parsed.status {
            detail.push(format!("status {status}"));
        }
        if !detail.is_empty() {
            let _ = write!(message, " ({})", detail.join(", "));
        }
        self.pending_retry = parsed.classify_retry(&message);
        vec![Event::Log(Log {
            level: "warn".to_owned(),
            message,
        })]
    }

    /// Ends the turn failed on an engine-reported `error` event and
    /// logs its type, scrubbed message, and status. `response.body`
    /// never enters the typed event. `provider.rate-limit` or status
    /// 429 sets `rate_limit` (with a reset instant when `retryAfterMs`
    /// is present); status 503/529 or capacity wording sets `overload`.
    fn fail(&mut self, error: Option<&Value>) -> Vec<Event> {
        self.pending_retry = None;
        self.outcome.end = Some(TurnEnd::Failed);
        match self.phase {
            StreamPhase::PreSession => {
                self.outcome.input_undelivered = true;
            }
            StreamPhase::Active { .. } | StreamPhase::WaitingBackground { .. } => {
                self.phase.set_active();
            }
        }
        let parsed = parse_v2_error(error);
        let mut message = format!("opencode turn failed: {}", parsed.err_type);
        if let Some(text) = &parsed.scrubbed_message {
            let _ = write!(message, ": {text}");
        }
        if let Some(status) = parsed.status {
            let _ = write!(message, " (status {status})");
        }
        match parsed.classify_retry(&message) {
            Some(PendingRetry::RateLimit(signal)) => {
                self.outcome.overload = None;
                self.outcome.rate_limit = Some(signal);
            }
            Some(PendingRetry::Overload(signal)) => {
                self.outcome.rate_limit = None;
                self.outcome.overload = Some(signal);
            }
            None => {
                self.outcome.rate_limit = None;
                self.outcome.overload = None;
            }
        }
        vec![Event::Log(Log {
            level: "error".to_owned(),
            message,
        })]
    }
}

/// Structured fields harvested from an opencode `error` or `retry.error`
/// object; `response` and `response.body` are never read.
struct ParsedError {
    err_type: String,
    raw_message: String,
    scrubbed_message: Option<String>,
    status: Option<u64>,
    retry_after_ms: Option<u64>,
}

impl ParsedError {
    fn classify_retry(&self, detail: &str) -> Option<PendingRetry> {
        if self.err_type == "provider.rate-limit" || self.status == Some(429) {
            let reset_unix = self.retry_after_ms.map(|ms| {
                let secs = i64::try_from(ms.div_ceil(1000)).unwrap_or(i64::MAX);
                now_unix_secs().saturating_add(secs)
            });
            return Some(PendingRetry::RateLimit(RateLimitSignal {
                reset_unix,
                detail: detail.to_owned(),
            }));
        }
        if matches!(self.status, Some(503 | 529))
            || (self.status.is_none() && is_capacity_text(&self.raw_message))
        {
            return Some(PendingRetry::Overload(OverloadSignal {
                detail: detail.to_owned(),
            }));
        }
        None
    }
}

fn parse_v2_error(error: Option<&Value>) -> ParsedError {
    let err_type = error
        .and_then(|e| e.get("type"))
        .and_then(Value::as_str)
        .filter(|t| !t.is_empty())
        .map_or_else(|| "unknown".to_owned(), scrub_opencode_text);
    let raw_message = error
        .and_then(|e| e.get("message"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    let scrubbed_message = (!raw_message.is_empty())
        .then(|| scrub_opencode_text(&raw_message))
        .filter(|s| !s.is_empty());
    let status = error.and_then(|e| e.get("status")).and_then(Value::as_u64);
    let retry_after_ms = error
        .and_then(|e| e.get("retryAfterMs"))
        .and_then(Value::as_u64);
    ParsedError {
        err_type,
        raw_message,
        scrubbed_message,
        status,
        retry_after_ms,
    }
}

/// Logs a `background_wait` record without changing turn completion or
/// `background_wait()` state.
fn on_background_wait(record: &Map<String, Value>) -> Vec<Event> {
    let jobs = record.get("jobs").and_then(Value::as_array);
    let count = jobs.map_or(0, Vec::len);
    let noun = if count == 1 { "job" } else { "jobs" };
    let message = format!("opencode waiting on background work ({count} {noun})");
    vec![Event::Log(Log {
        level: "info".to_owned(),
        message,
    })]
}

/// Strips provider response bodies and masks credentials in an opencode
/// diagnostic or error string.
fn scrub_opencode_text(raw: &str) -> String {
    codex_text::error_text(raw)
}

fn fit_opencode_event(mut event: Event) -> Event {
    if let Event::Log(log) = &mut event {
        if let Some(line) = log.message.strip_prefix(UNRECOGNIZED_OUTPUT) {
            log.message = format!(
                "{UNRECOGNIZED_OUTPUT}{}",
                codex_text::fit_json_line(line, scrub_opencode_text)
            );
        } else if let Some(line) = log.message.strip_prefix(FOREIGN_SESSION_PREFIX) {
            log.message = format!(
                "{FOREIGN_SESSION_PREFIX}{}",
                codex_text::fit_json_line(line, scrub_opencode_text)
            );
        }
    }
    event
}

fn fit_opencode_outcome(mut outcome: TurnOutcome) -> TurnOutcome {
    if let Some(limit) = &mut outcome.rate_limit {
        limit.detail = scrub_opencode_text(&limit.detail);
    }
    if let Some(overload) = &mut outcome.overload {
        overload.detail = scrub_opencode_text(&overload.detail);
    }
    outcome
}

/// Whether a provider error message names a provider at capacity.
/// Retryable network and timeout failures share the error's shape and
/// match none of the wordings.
fn is_capacity_text(message: &str) -> bool {
    let message = message.to_lowercase();
    message.contains("currently at capacity")
        || message.contains("temporarily at capacity")
        || message
            .split(|c: char| !c.is_alphanumeric())
            .any(|word| word == "overloaded")
}

/// The `tool.started`/`tool.finished` pair one `tool_use` part yields.
/// The part is emitted once, after the tool already finished, so both
/// events synthesize from the single line. `None` for a part outside
/// the expected shape.
fn tool_pair(part: &Map<String, Value>) -> Option<Vec<Event>> {
    let call_id = part
        .get("callID")
        .or_else(|| part.get("id"))
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())?;
    let tool = normalize_tool(part.get("tool").and_then(Value::as_str)?);
    let state = part.get("state").and_then(Value::as_object)?;
    let finished = match state.get("status").and_then(Value::as_str) {
        Some("completed") => {
            let metadata = state.get("metadata").cloned().unwrap_or(Value::Null);
            let mut result = json!({
                "output": state.get("output").cloned().unwrap_or(Value::Null),
            });
            // A `shell` (`bash`) call reports its exit status at
            // `metadata.metadata.exit` (or `metadata.exit`).
            let mut ok = true;
            if tool == "bash"
                && let Some(exit) = shell_exit(&metadata)
            {
                ok = exit.as_i64() == Some(0);
                result["exit_code"] = exit.clone();
            }
            result["metadata"] = metadata;
            ToolFinished {
                call_id: call_id.to_owned(),
                ok,
                result: Some(result),
                error: None,
            }
        }
        Some("error") => ToolFinished {
            call_id: call_id.to_owned(),
            ok: false,
            result: state
                .get("metadata")
                .map(|metadata| json!({"metadata": metadata})),
            error: Some(
                state
                    .get("error")
                    .and_then(Value::as_str)
                    .unwrap_or("tool call failed")
                    .to_owned(),
            ),
        },
        _ => return None,
    };
    Some(vec![
        Event::ToolStarted(ToolStarted {
            agent_id: String::new(),
            call_id: call_id.to_owned(),
            tool: tool.clone(),
            args: tool_args(&tool, state),
            display_name: None,
        }),
        Event::ToolFinished(finished),
    ])
}

/// Reads a shell call's integer exit status from `metadata.metadata.exit`
/// with fallback to `metadata.exit`.
fn shell_exit(metadata: &Value) -> Option<&Value> {
    metadata
        .get("metadata")
        .and_then(|inner| inner.get("exit"))
        .or_else(|| metadata.get("exit"))
        .filter(|exit| exit.is_i64())
}

/// The started event's args: the call's own `state.input`, with `path`
/// (or `filePath`) of `read`, `write`, and `edit` renamed to the
/// normalized `file_path` the lock observer reads.
fn tool_args(tool: &str, state: &Map<String, Value>) -> Value {
    let mut args = state.get("input").cloned().unwrap_or(Value::Null);
    if matches!(tool, "read" | "write" | "edit")
        && let Some(object) = args.as_object_mut()
        && let Some(path) = object.remove("path").or_else(|| object.remove("filePath"))
    {
        object.insert("file_path".to_owned(), path);
    }
    args
}

/// Maps opencode's tool names onto the normalized vocabulary; unknown
/// names pass through lowercased.
fn normalize_tool(name: &str) -> String {
    match name {
        "shell" => "bash".to_owned(),
        "subagent" => "task".to_owned(),
        "webfetch" => "web_fetch".to_owned(),
        "todowrite" => "todo_write".to_owned(),
        other => other.to_lowercase(),
    }
}
