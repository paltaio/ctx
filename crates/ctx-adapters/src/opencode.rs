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

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::time::Duration;

use async_trait::async_trait;
use serde_json::{Map, Value, json};
use tokio::time::Instant;

use ctx_engine::{
    AccountInfo, AuthStatus, Compaction, Engine, EngineError, EngineId, ExecSpec, HealthReport,
    LoginCtx, LoginFlow, ModelInfo, NativeEnd, NativeOp, NativeQuestion, OverloadSignal, Profile,
    ProfileAuth, RateLimitSignal, Sandbox, SessionFile, ShadowEntry, SteerAdvert, SteerClass,
    StopCause, TurnEnd, TurnOutcome, TurnParser, TurnSpec, TurnUsage, UNRECOGNIZED_OUTPUT,
    UsageInfo, degraded, proxy_env, unsupported,
};
use ctx_image::cache::OPENCODE_PIN;
use ctx_image::config::EngineSettingsConfig;
use ctx_wire::kits::ResolvedKit;
use ctx_wire::profiles::ProfileKind;
use ctx_wire::wire::{
    AgentReasoning, AgentText, CarryDelivery, Event, Log, QuestionOption, QuestionSpec,
    ToolFinished, ToolStarted,
};

use crate::acp::{self, CommandEnd, DeltaRuns, Inbound, ToolUpdate};
use crate::codex_text;
use crate::helpers::{
    PromptCarry, Reply, clear_stop, frame, is_bare_tool_name, model_stop, now_unix_secs, set_stop,
    strip_ansi,
};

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

/// Grace (ms) the turn plugin waits on `opencode acp` for a shell the
/// model started with `background: true`.
const ACP_BACKGROUND_GRACE_MS: u64 = 5_000;

/// Grace (ms) the turn plugin waits on `opencode acp` for a shell the
/// engine moved to the background at its timeout.
const ACP_SHELL_GRACE_MS: u64 = 600_000;

/// Maximum prompt size (4 MiB) sent over `opencode acp`; larger prompts
/// demote to `opencode run`.
const ACP_PROMPT_MAX_BYTES: usize = 4 * 1024 * 1024;

/// How long `opencode acp` waits after session configuration for the
/// turn plugin's `ctx-turn-hold` command marker.
const ACP_MARKER_WAIT: Duration = Duration::from_secs(5);

/// Delay between `_session/steering` busy probes during settle.
const ACP_BUSY_PROBE_INTERVAL: Duration = Duration::from_millis(100);

/// Maximum wall time for one busy-probe wait during settle.
const ACP_BUSY_PROBE_BUDGET: Duration = Duration::from_secs(10);

/// Shortest wait for the settle hold query, when less than this is left
/// of [`ACP_BUSY_PROBE_BUDGET`].
const ACP_HOLD_QUERY_MIN_WAIT: Duration = Duration::from_secs(2);

/// Maximum number of `_session/steering` busy probes per busy wait.
const ACP_MAX_BUSY_PROBES: u16 = 100;

/// Maximum number of empty flush prompts per settle.
const ACP_MAX_SETTLE_FLUSHES: u8 = 5;

/// Grace window after writing `session/cancel` on interrupt or ceiling.
const ACP_CANCEL_GRACE: Duration = Duration::from_secs(2);

/// Maximum time `background_wait()` stays held for a root shell moved
/// to the background: `shellGraceMs` plus 30 s from the last root frame.
const ACP_SHELL_HOLD_MAX: Duration = Duration::from_secs(ACP_SHELL_GRACE_MS / 1000 + 30);

/// Deterministic client JSON-RPC request ids for the `opencode acp`
/// handshake and main prompt; dynamic requests (steers, probes, queries,
/// flush prompts) allocate monotonically from `ACP_DYNAMIC_ID_BASE`.
const ACP_INIT_ID: u64 = 1;
const ACP_SESSION_ID: u64 = 2;
const ACP_MODEL_ID: u64 = 3;
const ACP_EFFORT_ID: u64 = 4;
const ACP_PRE_HOLD_ID: u64 = 5;
const ACP_PROMPT_ID: u64 = 6;
const ACP_DYNAMIC_ID_BASE: u64 = 100;

/// The value of the `effort` option that leaves the effort to the model.
const ACP_DEFAULT_EFFORT: &str = "default";

/// Plugin command name proving the embedded turn plugin loaded and
/// serving as the read-only hold query.
const PLUGIN_HOLD_COMMAND: &str = "ctx-turn-hold";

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

/// The opencode CLI's fixed path inside the sandbox: the pinned
/// version's cache directory mounts read-only at
/// `/ctx/engine-bin/opencode`.
const BIN: &str = "/ctx/engine-bin/opencode/opencode";

/// The profile mount, opencode's `HOME`: the one lever that relocates
/// all four of its roots (config, data, state, cache).
const PROFILE_HOME: &str = "/ctx/profile/opencode";

/// Everything opencode writes under its `HOME` besides the
/// profile-owned artifacts (`auth.json`, `mcp-auth.json`, the
/// `.config/opencode` tree, `.cache/opencode`, and Bun's compile cache
/// under `.bun/install/cache`), which live beside the symlinked entries,
/// so `.local/share/opencode` is a real directory.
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
/// session. `OPENROUTER_API_KEY` and `OPENROUTER_BASE_URL` stay unreserved
/// as the auth surface env-kind profiles set.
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

    fn steer_advert(&self) -> SteerAdvert {
        SteerAdvert {
            main: Some(SteerClass::Injected),
            native: None,
        }
    }

    fn turn_steer(&self, t: &TurnSpec) -> SteerAdvert {
        if use_acp(t) {
            self.steer_advert()
        } else {
            SteerAdvert::default()
        }
    }

    fn provider_domains(&self) -> Vec<String> {
        vec!["openrouter.ai".to_owned()]
    }

    fn turn_command(&self, t: &TurnSpec) -> ExecSpec {
        if use_acp(t) {
            return ExecSpec::Sandbox {
                argv: vec![BIN.to_owned(), "acp".to_owned()],
                env: opencode_env(config_content(
                    t,
                    &self.settings,
                    false,
                    &acp_plugin_options(),
                )),
                cwd: Some("/workspace".to_owned()),
                stdin: Some(format!("{}\n", acp_initialize_frame())),
                interactive: true,
                tty: false,
            };
        }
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
            env: opencode_env(config_content(
                t,
                &self.settings,
                true,
                &run_plugin_options(),
            )),
            cwd: Some("/workspace".to_owned()),
            stdin: Some(effective_prompt(t)),
            interactive: false,
            tty: false,
        }
    }

    fn parser(&self) -> Box<dyn TurnParser> {
        Box::new(OpencodeParser::default())
    }

    fn turn_parser(&self, t: &TurnSpec) -> Box<dyn TurnParser> {
        if use_acp(t) {
            return Box::new(OpencodeAcpParser::new(t));
        }
        Box::new(OpencodeParser::new(t))
    }

    fn runtime_window(&self) -> bool {
        true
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
        // The key set is the same for every config.
        opencode_env(String::new())
            .into_iter()
            .map(|(key, _)| key)
            .chain(RESERVED_ENV_EXTRA.map(str::to_owned))
            .collect()
    }

    fn required_auth_keys(&self) -> &'static [&'static str] {
        &["OPENROUTER_API_KEY"]
    }

    fn base_url_keys(&self) -> &'static [&'static str] {
        &["OPENROUTER_BASE_URL"]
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

/// Plugin options passed on `opencode acp`: hold enabled with 5 s grace
/// for `background: true` shells and 600 s grace for moved shells.
fn acp_plugin_options() -> Value {
    json!({
        "backgroundGraceMs": ACP_BACKGROUND_GRACE_MS,
        "shellGraceMs": ACP_SHELL_GRACE_MS,
    })
}

/// The one predicate deciding whether a turn runs `opencode acp` or
/// demotes to `opencode run`, shared by argv, config, parser, and steer
/// advertisement. A watched turn runs ACP unless the trimmed prompt
/// starts with `/` (which ACP interprets as a slash command) or the
/// composed prompt exceeds 4 MiB.
fn use_acp(t: &TurnSpec) -> bool {
    if !t.watched {
        return false;
    }
    if t.prompt.trim_start().starts_with('/') {
        return false;
    }
    let composed = effective_prompt(t);
    !composed.trim_start().starts_with('/') && composed.len() <= ACP_PROMPT_MAX_BYTES
}

/// Whether the options in a `session/set_config_option` answer hold an
/// effort other than the model's default. A model without efforts has no
/// such option.
fn holds_effort(record: &Map<String, Value>) -> bool {
    let options = record.get("result").and_then(|r| r.get("configOptions"));
    let mut options = options.and_then(Value::as_array).into_iter().flatten();
    options
        .find(|option| option["id"] == "effort")
        .and_then(|option| option["currentValue"].as_str())
        .is_some_and(|value| value != ACP_DEFAULT_EFFORT)
}

/// The initial `initialize` JSON-RPC frame written on `opencode acp`
/// stdin at spawn.
fn acp_initialize_frame() -> String {
    frame(
        Some(ACP_INIT_ID),
        "initialize",
        Some(json!({
            "protocolVersion": 1,
            "clientInfo": {"name": "ctx", "version": "1"},
            "clientCapabilities": {
                "elicitation": {"form": {}},
                "session": {"compaction": {}},
                "_meta": {"opencode/child-session-updates": true},
            },
        })),
    )
}

/// The env every opencode exec gets: the profile as `HOME`, the inline
/// config, the pinned disable set, and the loopback proxy bridge.
fn opencode_env(config: String) -> Vec<(String, String)> {
    let mut env = vec![
        ("HOME".to_owned(), PROFILE_HOME.to_owned()),
        ("OPENCODE_CONFIG_CONTENT".to_owned(), config),
    ];
    env.extend(PINNED_ENV.map(|(k, v)| (k.to_owned(), v.to_owned())));
    env.extend(proxy_env());
    env
}

/// The inline config `OPENCODE_CONFIG_CONTENT` carries: share and
/// autoupdate pinned off, `small_model` pinned to the turn's model,
/// `plugins` pointing at the embedded turn plugin, `instructions`
/// naming the prologue file when the session authored one, the provider's
/// base URL when the turn has one, since the CLI does not read
/// `OPENROUTER_BASE_URL`, and the `[engines.opencode.settings]` surface's
/// keys (plus the always-denied tools).
fn config_content(
    t: &TurnSpec,
    settings: &OpencodeSettings,
    deny_question: bool,
    plugin_options: &Value,
) -> String {
    let mut config = json!({
        "share": "disabled",
        "autoupdate": false,
        "small_model": t.model,
        "plugins": [
            {
                "package": PLUGIN_CONTAINER_DIR,
                "options": plugin_options,
            }
        ],
    });
    if t.prologue.is_some() {
        config["instructions"] = json!([PROLOGUE_CONTAINER]);
    }
    if let Some(url) = &t.base_url {
        // The CLI expands `{env:NAME}` and `{file:path}` in this text before
        // it parses the JSON, so a raw brace could add config keys.
        let url = url.replace('{', "%7B").replace('}', "%7D");
        config["provider"] = json!({"openrouter": {"options": {"baseURL": url}}});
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

/// A retry signal retained until progress or a more specific failure.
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
    reply: Reply,
    usage: UsageSum,
    /// Stored session-cumulative cost prior to this `run` turn, so
    /// `reported_totals` carries the updated running total for any
    /// later ACP turn on the same engine session.
    baseline_cost: Option<f64>,
    /// The occupancy snapshot `settle` harvests.
    occupancy: Option<u64>,
    /// Turn-stream lifecycle phase and bound session ID.
    phase: StreamPhase,
    /// Pending rate-limit or overload signal from the latest `retry`,
    /// cleared on progress and applied on truncation or a failed step.
    pending_retry: Option<PendingRetry>,
    /// Marker emitted by the resume lookup wrapper on stderr, if any.
    lookup_marker: Option<LookupMarker>,
    /// Tracks multiline provider bodies across stderr lines.
    stderr_lines: codex_text::Lines,
    /// Shell jobs in the latest `background_wait` record and the record's
    /// timestamp, until the model goes on. The record can be printed ahead
    /// of the answer it follows, so only the timestamps give the order.
    waiting_shells: Option<(usize, Option<u64>)>,
    /// The carry of a resumed turn. The lookup ahead of `run` can still
    /// refuse, so only a record of `run` itself shows that the prompt
    /// arrived.
    carry: PromptCarry,
}

impl OpencodeParser {
    /// Builds the `run` stream parser of one turn, with the stored running
    /// cost total of the engine session it resumes, if any.
    pub fn new(t: &TurnSpec) -> Self {
        // Nothing comes ahead of a fresh `run`, which gets its prompt as it
        // starts.
        let carry = match t.engine_session {
            Some(_) => PromptCarry::of(t),
            None => PromptCarry::None,
        };
        Self {
            baseline_cost: t.usage_baseline.as_ref().and_then(|u| u.cost_usd),
            carry,
            ..Self::default()
        }
    }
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
                self.on_progress(&record);
                Vec::new()
            }
            Some("text") => {
                self.on_progress(&record);
                let text = part
                    .and_then(|p| p.get("text"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if text.is_empty() {
                    return Vec::new();
                }
                self.reply.text(text);
                self.outcome.final_text = Some(text.to_owned());
                vec![Event::AgentText(AgentText {
                    agent_id: String::new(),
                    text: text.to_owned(),
                    r#final: Some(true),
                })]
            }
            Some("reasoning") => {
                self.on_progress(&record);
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
                self.on_progress(&record);
                match part.and_then(tool_pair) {
                    Some(events) => {
                        self.reply.tool();
                        events
                    }
                    None => vec![fit_opencode_event(degraded(line))],
                }
            }
            Some("step_finish") => {
                self.on_step_finish(part);
                Vec::new()
            }
            Some("retry") => self.on_retry(&record),
            Some("background_wait") => {
                self.waiting_shells = Some((shell_jobs(&record), timestamp(&record)));
                on_background_wait(&record)
            }
            Some("error") => self.fail(record.get("error")),
            _ => {
                // Unknown owned shapes degrade, and as the last owned
                // event still classify truncation under the total rule.
                clear_stop(&mut self.outcome);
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
            if self.lookup_marker.is_none() {
                self.lookup_marker = Some(LookupMarker::NotFound);
            }
            return vec![Event::Log(Log {
                level: "warn".to_owned(),
                message: "opencode stderr: session not found".to_owned(),
            })];
        }
        if line == LOOKUP_FAILED_MARKER {
            if self.lookup_marker.is_none() {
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

    fn reports_carry(&self) -> bool {
        self.carry.reports()
    }

    fn take_carry_delivery(&mut self) -> Option<CarryDelivery> {
        self.phase.session()?;
        self.carry.deliver()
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
        if (self.outcome.end.is_none()
            || (self.outcome.end == Some(TurnEnd::Failed)
                && self.outcome.stop_cause == Some(StopCause::Error)))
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
        if self.background_wait()
            && let Some((shells @ 1.., _)) = self.waiting_shells
        {
            self.outcome.stopped_commands = Some(u32::try_from(shells).unwrap_or(u32::MAX));
        }
        // Only the lookup wrapper's markers arriving before any owned
        // stdout classify a missing session or pre-exec lookup failure.
        if let Some(session) = self.phase.into_session() {
            self.outcome.engine_session = Some(session);
            if let Some(cost) = self.outcome.usage.as_ref().and_then(|u| u.cost_usd) {
                self.outcome.reported_totals = Some(TurnUsage {
                    input_tokens: 0,
                    cached_input_tokens: None,
                    output_tokens: 0,
                    cost_usd: Some(self.baseline_cost.unwrap_or(0.0) + cost),
                });
            }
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
    /// The waiting shells are dropped by a record newer than theirs, or by
    /// any record after a final stop when either timestamp is missing.
    fn on_progress(&mut self, record: &Map<String, Value>) {
        let waited_at = self.waiting_shells.and_then(|(_, at)| at);
        let moved_on = match (waited_at, timestamp(record)) {
            (Some(waited_at), Some(at)) => at > waited_at,
            _ => self.phase.is_waiting_bg(),
        };
        if moved_on {
            self.waiting_shells = None;
        }
        clear_stop(&mut self.outcome);
        self.phase.set_active();
        self.pending_retry = None;
    }

    /// Late error steps contribute usage but leave the terminal result intact.
    fn on_step_finish(&mut self, part: Option<&Map<String, Value>>) {
        let reason = part.and_then(|p| p.get("reason")).and_then(Value::as_str);
        let is_error = reason == Some("error");
        self.settle(part, !is_error);
        if is_error && self.outcome.end.is_some() {
            return;
        }
        if !is_error {
            self.pending_retry = None;
        }
        self.phase.set_active();
        let cause = match reason {
            Some("tool-calls") => {
                clear_stop(&mut self.outcome);
                return;
            }
            Some("stop") => self.reply.cause(),
            Some("length") => StopCause::OutputLimit,
            Some("error") => StopCause::Error,
            Some("cancelled") => StopCause::Interrupted,
            _ => StopCause::Unknown,
        };
        if cause == StopCause::Completed {
            self.phase.set_waiting_bg();
        }
        set_stop(&mut self.outcome, cause);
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
        clear_stop(&mut self.outcome);
        self.phase.set_active();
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
        set_stop(&mut self.outcome, StopCause::Error);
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

/// When the engine made a `run` record, in milliseconds.
fn timestamp(record: &Map<String, Value>) -> Option<u64> {
    record.get("timestamp").and_then(Value::as_u64)
}

/// How many shell commands a `background_wait` record lists.
fn shell_jobs(record: &Map<String, Value>) -> usize {
    record
        .get("jobs")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|job| job.get("kind").and_then(Value::as_str) == Some("shell"))
        .count()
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
        Some("error") => {
            let error = state
                .get("error")
                .and_then(Value::as_str)
                .map(scrub_opencode_text)
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "tool call failed".to_owned());
            ToolFinished {
                call_id: call_id.to_owned(),
                ok: false,
                result: state
                    .get("metadata")
                    .map(|metadata| json!({"metadata": metadata})),
                error: Some(error),
            }
        }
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

/// Delivery state of one accepted `steer_text` call on `opencode acp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InjectState {
    /// Sent on stdin; awaiting `_session/steering` response.
    InFlight,
    /// Accepted by opencode into its persistent inbox; never requeued.
    Injected,
    /// Refused (`promptRequired` or RPC error); requeued via `unconfirmed_steers`.
    Rejected,
}

#[derive(Debug)]
struct PendingInject {
    index: usize,
    id: u64,
    state: InjectState,
}

#[derive(Debug)]
struct PendingLadder {
    id: u64,
    step: u64,
}

/// An open tool call remembered between `tool_call` (which carries
/// `name`) and subsequent `tool_call_update` frames (which omit `name`).
#[derive(Debug)]
struct PendingTool {
    tool: String,
    started: bool,
}

/// Per-child stream state kept while a child session is active.
#[derive(Debug, Default)]
struct ChildState {
    runs: DeltaRuns,
    current_message_id: Option<String>,
    final_text: Option<String>,
    open_tools: BTreeMap<String, PendingTool>,
}

/// One selectable option parsed from an `elicitation/create` property.
#[derive(Debug)]
struct ElicitationOption {
    const_val: String,
    label: String,
}

/// One question entry parsed from an `elicitation/create` form schema.
#[derive(Debug)]
struct ElicitationEntry {
    key: String,
    has_custom: bool,
    options: Vec<ElicitationOption>,
    multi: bool,
}

/// One outstanding `elicitation/create` form request awaiting an answer
/// or expiry.
#[derive(Debug)]
struct OutstandingElicitation {
    request_id: Value,
    form_id: String,
    entries: Vec<ElicitationEntry>,
}

/// Parsed response from the plugin's `/ctx-turn-hold` query command.
#[derive(Debug)]
struct HoldQuery {
    queued: u64,
    owed: u64,
    dropped: u64,
    dead: Option<String>,
}

/// What settle does once all in-flight `_session/steering` requests
/// resolve (or the settle budget expires).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AfterSteerDrain {
    /// Query `/ctx-turn-hold` for queued wakes or dropped shells.
    QueryHold,
    /// Mark the turn settled while the engine still runs a wake.
    CompleteBusy,
    /// Mark the turn settled without further settle requests.
    Complete,
}

/// Bounded settle step executed after a successful `session/prompt`
/// response.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SettleStep {
    /// Waiting for in-flight `_session/steering` responses before
    /// querying `/ctx-turn-hold` or completing settle.
    DrainingSteers {
        budget_deadline: Instant,
        after: AfterSteerDrain,
    },
    /// `_session/steering` busy probe in flight.
    Probing {
        probe_id: u64,
        probes_sent: u16,
        budget_deadline: Instant,
    },
    /// Busy probe reported `-32602` (running); waiting 100 ms before
    /// the next probe.
    ProbeWait {
        probes_sent: u16,
        next_at: Instant,
        budget_deadline: Instant,
    },
    /// `/ctx-turn-hold` query in flight.
    Querying {
        query_id: u64,
        budget_deadline: Instant,
    },
    /// Empty flush prompt (`prompt: []`) delivering queued input.
    Flushing { prompt_id: u64 },
}

/// Delivery progress of the main `session/prompt` request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PromptDelivery {
    NotQueued,
    Queued,
    Drained,
}

/// Whether an accepted steer is still waiting for the model to reply.
#[derive(Debug, Clone, PartialEq, Eq)]
enum SteerReply {
    Clear,
    /// `accepted_message_id` is the root message the engine had begun when
    /// it accepted the steer; more of that message does not answer it.
    Unanswered {
        accepted_message_id: Option<String>,
    },
}

/// Explicit lifecycle phase of one `opencode acp` turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AcpPhase {
    /// Awaiting `initialize` response.
    Init,
    /// Awaiting `session/new` or `session/resume` response.
    Session,
    /// Awaiting `session/set_config_option` (`model`) response.
    ConfiguringModel,
    /// Awaiting `session/set_config_option` (`effort`) response.
    ConfiguringEffort,
    /// Awaiting `available_commands_update` listing `ctx-turn-hold`.
    WaitingMarker { deadline: Instant },
    /// Awaiting pre-prompt `/ctx-turn-hold` check before prompting.
    PrePromptCheck,
    /// Main `session/prompt` in flight.
    Prompting { prompt_id: u64 },
    /// Turn ceiling fired while `answer_waiting()` was true; waiting up
    /// to 2 s after `session/cancel` for usage while keeping Completed.
    CeilingCancelling { prompt_id: u64 },
    /// Operator interrupt sent `session/cancel`; waiting up to 2 s.
    Cancelling { prompt_id: u64, deadline: Instant },
    /// Bounded settle loop after a successful prompt response.
    Settling { flushes_done: u8, step: SettleStep },
    /// Terminal state (`turn_over() == true`).
    Over,
}

/// Token totals accumulated across the main prompt and any settle flush
/// prompts in one `opencode acp` turn.
#[derive(Debug, Default)]
struct AcpUsageAcc {
    input: u64,
    cached: Option<u64>,
    output: u64,
}

/// The `opencode acp` drive parser for one watched turn.
///
/// The exec writes `initialize` on stdin; this parser drives
/// `session/new` or `session/resume`, sets `model` and `effort`, waits
/// up to 5 s for `available_commands_update` containing
/// `ctx-turn-hold`, runs a pre-prompt `/ctx-turn-hold` check for a dead
/// plugin event stream, and then writes `session/prompt` and opens the
/// steer gate. After the prompt answers, it closes the steer gate and
/// runs a bounded settle loop (busy probe every 100 ms up to 10 s / 100
/// probes, `/ctx-turn-hold` query, up to 5 empty flush prompts) before
/// declaring the turn over so the caller closes stdin.
#[derive(Debug)]
pub struct OpencodeAcpParser {
    outcome: TurnOutcome,
    reply: Reply,
    prompt: String,
    model: String,
    effort: Option<String>,
    resume_session: Option<String>,
    baseline_cost: Option<f64>,
    phase: AcpPhase,
    prompt_delivery: PromptDelivery,
    carry: PromptCarry,
    next_id: u64,
    plugin_marker_seen: bool,
    pending_stdin: Vec<String>,
    runs: DeltaRuns,
    current_message_id: Option<String>,
    /// The last root message that sent text or reasoning. Unlike
    /// `current_message_id`, it outlives a flush.
    last_message_id: Option<String>,
    open_root_tools: BTreeMap<String, PendingTool>,
    last_root_frame_is_text: bool,
    root_shell_hold_until: Option<Instant>,
    /// Root shell commands the engine moved to the background. Their ends
    /// are not on the stream, so it counts those that ended as well.
    moved_shells: u32,
    dropped_shells: u32,
    live_children: BTreeSet<String>,
    opened_children: BTreeSet<String>,
    child_states: BTreeMap<String, ChildState>,
    occupancy: Option<u64>,
    context_window: Option<u64>,
    latest_running_cost: Option<f64>,
    usage_acc: Option<AcpUsageAcc>,
    compacting_before: Option<u64>,
    compactions: Vec<Compaction>,
    pending_retry: Option<PendingRetry>,
    gate_open: bool,
    steer_reply: SteerReply,
    inject_calls: usize,
    pending_injects: Vec<PendingInject>,
    pending_ladders: Vec<PendingLadder>,
    steered: u64,
    pending_questions: Vec<NativeQuestion>,
    /// Ids of surfaced questions the engine closed by itself, not yet
    /// taken.
    closed_questions: Vec<String>,
    elicitations: Vec<OutstandingElicitation>,
    elicitation_seq: u64,
    native_ops: Vec<NativeOp>,
    stderr_lines: codex_text::Lines,
}

impl OpencodeAcpParser {
    /// Builds the ACP drive parser for one watched turn.
    pub fn new(t: &TurnSpec) -> Self {
        Self {
            outcome: TurnOutcome::default(),
            reply: Reply::Empty,
            prompt: effective_prompt(t),
            model: t.model.clone(),
            effort: t.effort.clone(),
            resume_session: t.engine_session.clone(),
            baseline_cost: t.usage_baseline.as_ref().and_then(|u| u.cost_usd),
            phase: AcpPhase::Init,
            prompt_delivery: PromptDelivery::NotQueued,
            carry: PromptCarry::of(t),
            next_id: ACP_DYNAMIC_ID_BASE,
            plugin_marker_seen: false,
            pending_stdin: Vec::new(),
            runs: DeltaRuns::default(),
            current_message_id: None,
            last_message_id: None,
            open_root_tools: BTreeMap::new(),
            last_root_frame_is_text: false,
            root_shell_hold_until: None,
            moved_shells: 0,
            dropped_shells: 0,
            live_children: BTreeSet::new(),
            opened_children: BTreeSet::new(),
            child_states: BTreeMap::new(),
            occupancy: None,
            context_window: None,
            latest_running_cost: None,
            usage_acc: None,
            compacting_before: None,
            compactions: Vec::new(),
            pending_retry: None,
            gate_open: false,
            steer_reply: SteerReply::Clear,
            inject_calls: 0,
            pending_injects: Vec::new(),
            pending_ladders: Vec::new(),
            steered: 0,
            pending_questions: Vec::new(),
            closed_questions: Vec::new(),
            elicitations: Vec::new(),
            elicitation_seq: 0,
            native_ops: Vec::new(),
            stderr_lines: codex_text::Lines::default(),
        }
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        id
    }

    fn is_over(&self) -> bool {
        self.phase == AcpPhase::Over
    }

    fn flush_root(&mut self) -> Vec<Event> {
        self.current_message_id = None;
        self.runs.flush(&mut self.outcome.final_text)
    }

    fn refresh_shell_hold(&mut self) {
        if self.root_shell_hold_until.is_some() {
            self.root_shell_hold_until = Some(Instant::now() + ACP_SHELL_HOLD_MAX);
        }
    }

    fn fail_undelivered(&mut self, message: &str) -> Vec<Event> {
        self.outcome.input_undelivered = true;
        self.fail_over(&scrub_opencode_text(message))
    }

    fn fail_over(&mut self, scrubbed_message: &str) -> Vec<Event> {
        self.phase = AcpPhase::Over;
        self.gate_open = false;
        self.root_shell_hold_until = None;
        self.elicitations.clear();
        self.pending_retry = None;
        set_stop(&mut self.outcome, StopCause::Error);
        vec![Event::Log(Log {
            level: "error".to_owned(),
            message: format!("opencode turn failed: {scrubbed_message}"),
        })]
    }

    /// Checks the reply after all wakes and returns any buffered text.
    fn settle_completed(&mut self) -> Vec<Event> {
        self.phase = AcpPhase::Over;
        self.gate_open = false;
        self.root_shell_hold_until = None;
        self.elicitations.clear();
        self.pending_retry = None;
        let cause = self.reply.cause();
        if cause == StopCause::Completed && self.dropped_shells > 0 {
            self.outcome.stopped_commands = Some(self.dropped_shells);
        }
        set_stop(&mut self.outcome, cause);
        self.flush_root()
    }

    /// Ends the turn as completed while a wake still runs. A message the
    /// wake has only begun does not replace the answer the turn has.
    fn settle_completed_busy(&mut self) -> Vec<Event> {
        if self.outcome.final_text.is_some() {
            self.runs = DeltaRuns::default();
        }
        self.settle_completed()
    }

    fn after_configured(&mut self) {
        if self.plugin_marker_seen {
            self.start_pre_prompt_check();
        } else {
            self.phase = AcpPhase::WaitingMarker {
                deadline: Instant::now() + ACP_MARKER_WAIT,
            };
        }
    }

    fn start_pre_prompt_check(&mut self) {
        let Some(session) = self.outcome.engine_session.clone() else {
            return;
        };
        self.pending_stdin
            .push(hold_query_frame(ACP_PRE_HOLD_ID, &session));
        self.phase = AcpPhase::PrePromptCheck;
    }

    fn start_main_prompt(&mut self) {
        let Some(session) = self.outcome.engine_session.clone() else {
            return;
        };
        self.pending_stdin.push(frame(
            Some(ACP_PROMPT_ID),
            "session/prompt",
            Some(json!({
                "sessionId": session,
                "prompt": [{"type": "text", "text": self.prompt}],
            })),
        ));
        self.prompt_delivery = PromptDelivery::Queued;
        self.gate_open = true;
        self.phase = AcpPhase::Prompting {
            prompt_id: ACP_PROMPT_ID,
        };
    }

    fn has_in_flight_steers(&self) -> bool {
        self.pending_injects
            .iter()
            .any(|p| p.state == InjectState::InFlight)
    }

    fn send_hold_query_or_complete(
        &mut self,
        flushes_done: u8,
        budget_deadline: Instant,
    ) -> Vec<Event> {
        let Some(session) = self.outcome.engine_session.clone() else {
            return self.settle_completed();
        };
        let query_id = self.alloc_id();
        self.pending_stdin
            .push(hold_query_frame(query_id, &session));
        self.phase = AcpPhase::Settling {
            flushes_done,
            step: SettleStep::Querying {
                query_id,
                budget_deadline: budget_deadline.max(Instant::now() + ACP_HOLD_QUERY_MIN_WAIT),
            },
        };
        Vec::new()
    }

    fn after_steer_drain(
        &mut self,
        flushes_done: u8,
        budget_deadline: Instant,
        after: AfterSteerDrain,
    ) -> Vec<Event> {
        match after {
            AfterSteerDrain::QueryHold => {
                self.send_hold_query_or_complete(flushes_done, budget_deadline)
            }
            AfterSteerDrain::CompleteBusy => self.settle_completed_busy(),
            AfterSteerDrain::Complete => self.settle_completed(),
        }
    }

    fn finish_or_drain_steers(
        &mut self,
        flushes_done: u8,
        budget_deadline: Instant,
        after: AfterSteerDrain,
    ) -> Vec<Event> {
        if self.has_in_flight_steers() && Instant::now() < budget_deadline {
            self.phase = AcpPhase::Settling {
                flushes_done,
                step: SettleStep::DrainingSteers {
                    budget_deadline,
                    after,
                },
            };
            return Vec::new();
        }
        self.after_steer_drain(flushes_done, budget_deadline, after)
    }

    fn start_busy_probe(&mut self, flushes_done: u8) -> Vec<Event> {
        let budget_deadline = Instant::now() + ACP_BUSY_PROBE_BUDGET;
        if flushes_done >= ACP_MAX_SETTLE_FLUSHES {
            return self.finish_or_drain_steers(
                flushes_done,
                budget_deadline,
                AfterSteerDrain::Complete,
            );
        }
        let Some(session) = self.outcome.engine_session.clone() else {
            return self.settle_completed();
        };
        let probe_id = self.alloc_id();
        self.pending_stdin
            .push(busy_probe_frame(probe_id, &session));
        self.phase = AcpPhase::Settling {
            flushes_done,
            step: SettleStep::Probing {
                probe_id,
                probes_sent: 1,
                budget_deadline,
            },
        };
        Vec::new()
    }

    fn fold_prompt_usage(&mut self, result: Option<&Value>) {
        let usage = result
            .and_then(|r| r.get("usage"))
            .and_then(Value::as_object);
        if let Some(usage) = usage {
            let count = |key: &str| usage.get(key).and_then(Value::as_u64).unwrap_or(0);
            let cached_read = usage.get("cachedReadTokens").and_then(Value::as_u64);
            let cached_write = count("cachedWriteTokens");
            let acc = self.usage_acc.get_or_insert_with(AcpUsageAcc::default);
            acc.input = acc
                .input
                .saturating_add(count("inputTokens"))
                .saturating_add(cached_read.unwrap_or(0))
                .saturating_add(cached_write);
            if let Some(read) = cached_read {
                let cached = acc.cached.get_or_insert(0);
                *cached = cached.saturating_add(read);
            }
            acc.output = acc
                .output
                .saturating_add(count("outputTokens"))
                .saturating_add(count("thoughtTokens"));
        }
        if self.usage_acc.is_some() || self.latest_running_cost.is_some() {
            let cost_usd = self
                .latest_running_cost
                .map(|total| (total - self.baseline_cost.unwrap_or(0.0)).max(0.0));
            let (input_tokens, cached_input_tokens, output_tokens) = match &self.usage_acc {
                Some(acc) => (acc.input, acc.cached, acc.output),
                None => (0, None, 0),
            };
            self.outcome.usage = Some(TurnUsage {
                input_tokens,
                cached_input_tokens,
                output_tokens,
                cost_usd,
            });
            if let Some(total) = self.latest_running_cost {
                self.outcome.reported_totals = Some(TurnUsage {
                    input_tokens: 0,
                    cached_input_tokens: None,
                    output_tokens: 0,
                    cost_usd: Some(total),
                });
            }
        }
    }

    fn read_line(&mut self, line: &str) -> Vec<Event> {
        let Ok(Value::Object(record)) = serde_json::from_str::<Value>(line) else {
            return vec![degraded(line)];
        };
        if self.is_over() {
            return Vec::new();
        }
        match acp::inbound(&record) {
            Some(Inbound::Request { id, method, params }) => {
                self.on_request(id, method, params, line)
            }
            Some(Inbound::Notification { method, params }) => {
                self.on_notification(method, params, line)
            }
            Some(Inbound::Response { id }) => self.on_response(id, &record, line),
            None => vec![degraded(line)],
        }
    }

    fn on_request(
        &mut self,
        id: &Value,
        method: &str,
        params: Option<&Map<String, Value>>,
        line: &str,
    ) -> Vec<Event> {
        if matches!(self.phase, AcpPhase::CeilingCancelling { .. }) {
            return Vec::new();
        }
        match method {
            "session/request_permission" => {
                let answer =
                    acp::select_permission(id, params, "allow_once").unwrap_or_else(|| {
                        acp::reply(
                            id,
                            json!({"outcome": {"outcome": "selected", "optionId": "once"}}),
                        )
                    });
                self.pending_stdin.push(answer);
                Vec::new()
            }
            "elicitation/create" => self.on_elicitation(id, params, line),
            _ => vec![degraded(line)],
        }
    }

    fn on_elicitation(
        &mut self,
        id: &Value,
        params: Option<&Map<String, Value>>,
        line: &str,
    ) -> Vec<Event> {
        let Some(params) = params else {
            return vec![degraded(line)];
        };
        let Some(props) = params
            .get("requestedSchema")
            .and_then(|s| s.get("properties"))
            .and_then(Value::as_object)
        else {
            return vec![degraded(line)];
        };
        let (specs, entries) = parse_elicitation_properties(props);
        if specs.is_empty() {
            // Accept empty form rather than declining, which would cancel the turn.
            self.pending_stdin
                .push(acp::reply(id, json!({"action": "accept", "content": {}})));
            return Vec::new();
        }
        self.elicitation_seq += 1;
        let tool_call_id = params
            .get("toolCallId")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("elicitation");
        let form_id = format!("{tool_call_id}.{}", self.elicitation_seq);
        let node = params
            .get("sessionId")
            .and_then(Value::as_str)
            .filter(|sid| {
                self.outcome
                    .engine_session
                    .as_deref()
                    .is_some_and(|own| own != *sid)
            })
            .map(str::to_owned);
        self.pending_questions.push(NativeQuestion {
            id: form_id.clone(),
            node,
            questions: specs,
            is_async: false,
        });
        self.elicitations.push(OutstandingElicitation {
            request_id: id.clone(),
            form_id,
            entries,
        });
        Vec::new()
    }

    fn on_notification(
        &mut self,
        method: &str,
        params: Option<&Map<String, Value>>,
        line: &str,
    ) -> Vec<Event> {
        match method {
            "session/update" => self.on_session_update(params, line),
            "opencode/session/child_update" => self.on_child_update(params, line),
            "$/cancel_request" => {
                if let Some(req_id) = params.and_then(|p| p.get("requestId")) {
                    let closed = self
                        .elicitations
                        .extract_if(.., |e| &e.request_id == req_id);
                    self.closed_questions.extend(closed.map(|e| e.form_id));
                }
                Vec::new()
            }
            _ => vec![degraded(line)],
        }
    }

    fn on_session_update(&mut self, params: Option<&Map<String, Value>>, line: &str) -> Vec<Event> {
        let Some(params) = params else {
            return vec![degraded(line)];
        };
        if let Some(sid) = params
            .get("sessionId")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            && let Some(own) = self.outcome.engine_session.as_deref()
            && sid != own
        {
            return vec![Event::Log(Log {
                level: "warn".to_owned(),
                message: format!("{FOREIGN_SESSION_PREFIX}{line}"),
            })];
        }
        let Some(update) = params.get("update").and_then(Value::as_object) else {
            return vec![degraded(line)];
        };
        if matches!(self.phase, AcpPhase::CeilingCancelling { .. }) {
            if update.get("sessionUpdate").and_then(Value::as_str) == Some("usage_update") {
                self.on_usage_update(update);
            }
            return Vec::new();
        }
        let kind = update.get("sessionUpdate").and_then(Value::as_str);
        // A resume can replay earlier messages before the prompt goes out.
        if self.prompt_delivery == PromptDelivery::NotQueued
            && matches!(
                kind,
                Some(
                    "agent_message_chunk"
                        | "agent_thought_chunk"
                        | "tool_call"
                        | "tool_call_update"
                )
            )
        {
            return Vec::new();
        }
        match kind {
            Some("available_commands_update") => {
                if commands_contain_marker(update) {
                    self.plugin_marker_seen = true;
                    if matches!(self.phase, AcpPhase::WaitingMarker { .. }) {
                        self.start_pre_prompt_check();
                    }
                }
                Vec::new()
            }
            Some(
                "config_option_update"
                | "current_mode_update"
                | "plan"
                | "compaction_summary_chunk"
                | "user_message_chunk",
            ) => Vec::new(),
            Some("agent_message_chunk") => self.on_root_text_chunk(update, line),
            Some("agent_thought_chunk") => {
                let Some(text) = acp::chunk_text(update) else {
                    return vec![degraded(line)];
                };
                self.pending_retry = None;
                self.refresh_shell_hold();
                self.last_root_frame_is_text = false;
                self.current_message_id = None;
                if let Some(msg_id) = root_message_id(update) {
                    self.last_message_id = Some(msg_id.to_owned());
                }
                self.runs.push_thought(text, &mut self.outcome.final_text)
            }
            Some("tool_call") => {
                self.pending_retry = None;
                self.refresh_shell_hold();
                self.last_root_frame_is_text = false;
                let mut events = self.flush_root();
                events.extend(handle_tool_call(&mut self.open_root_tools, update, line));
                if !self.open_root_tools.is_empty() {
                    self.reply.tool();
                }
                events
            }
            Some("tool_call_update") => self.on_root_tool_call_update(update, line),
            Some("usage_update") => {
                self.on_usage_update(update);
                Vec::new()
            }
            Some("session_info_update") => self.on_session_info_update(update),
            Some("compaction_update") => self.on_compaction_update(update),
            _ => {
                let mut events = self.flush_root();
                events.push(degraded(line));
                events
            }
        }
    }

    fn on_root_text_chunk(&mut self, update: &Map<String, Value>, line: &str) -> Vec<Event> {
        let Some(text) = acp::chunk_text(update) else {
            return vec![degraded(line)];
        };
        self.pending_retry = None;
        self.refresh_shell_hold();
        self.reply.text(text);
        let message_id = root_message_id(update);
        let begun_before_steer = matches!(
            &self.steer_reply,
            SteerReply::Unanswered { accepted_message_id: Some(accepted) }
                if message_id == Some(accepted.as_str())
        );
        if !text.trim().is_empty() {
            self.last_root_frame_is_text = true;
            if !begun_before_steer {
                self.steer_reply = SteerReply::Clear;
            }
        }
        let mut events = Vec::new();
        if let Some(msg_id) = message_id
            && self.current_message_id.as_deref() != Some(msg_id)
        {
            events.extend(self.flush_root());
            self.current_message_id = Some(msg_id.to_owned());
            self.last_message_id = Some(msg_id.to_owned());
        }
        events.extend(self.runs.push_text(text));
        events
    }

    fn on_root_tool_call_update(&mut self, update: &Map<String, Value>, line: &str) -> Vec<Event> {
        self.pending_retry = None;
        self.refresh_shell_hold();
        self.last_root_frame_is_text = false;
        let mut events = self.flush_root();
        let (tool_events, shell_bg) =
            handle_tool_call_update(&mut self.open_root_tools, update, line);
        if shell_bg
            && matches!(
                self.phase,
                AcpPhase::Prompting { .. }
                    | AcpPhase::Settling {
                        step: SettleStep::Flushing { .. },
                        ..
                    }
            )
        {
            self.root_shell_hold_until = Some(Instant::now() + ACP_SHELL_HOLD_MAX);
            self.moved_shells = self.moved_shells.saturating_add(1);
        }
        events.extend(tool_events);
        events
    }

    fn on_usage_update(&mut self, update: &Map<String, Value>) {
        if let Some(used) = update.get("used").and_then(Value::as_u64) {
            self.occupancy = Some(used);
        }
        if let Some(size) = update.get("size").and_then(Value::as_u64)
            && size > 0
        {
            self.context_window = Some(size);
        }
        if let Some(amount) = update
            .get("cost")
            .and_then(|c| c.get("amount"))
            .and_then(Value::as_f64)
        {
            self.latest_running_cost = Some(amount);
        }
    }

    fn on_session_info_update(&mut self, update: &Map<String, Value>) -> Vec<Event> {
        let Some(meta) = update.get("_meta").and_then(Value::as_object) else {
            return Vec::new();
        };
        let Some(retry) = meta.get("opencode/retry") else {
            return Vec::new();
        };
        if retry.is_null() {
            return Vec::new();
        }
        // A root model call is running, so the text before it is no answer.
        self.last_root_frame_is_text = false;
        let Some(retry_obj) = retry.as_object() else {
            return Vec::new();
        };
        let parsed = parse_v2_error(retry_obj.get("error"));
        let mut message = format!("opencode retry: {}", parsed.err_type);
        let mut detail = Vec::new();
        if let Some(attempt) = retry_obj.get("attempt").and_then(Value::as_u64) {
            detail.push(format!("attempt {attempt}"));
        }
        if let Some(next_at) = retry_obj.get("nextRetryAt") {
            if let Some(s) = next_at.as_str() {
                detail.push(format!("next {}", scrub_opencode_text(s)));
            } else if let Some(n) = next_at.as_i64() {
                detail.push(format!("next {n}"));
            }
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

    fn on_compaction_update(&mut self, update: &Map<String, Value>) -> Vec<Event> {
        match update.get("status").and_then(Value::as_str) {
            Some("in_progress") => {
                self.compacting_before = self.occupancy;
                Vec::new()
            }
            Some("completed") => {
                let tokens_before = self.compacting_before.take().unwrap_or(0);
                let tokens_after = self.occupancy.unwrap_or(0);
                self.compactions.push(Compaction {
                    tokens_before,
                    tokens_after,
                    trigger: None,
                });
                Vec::new()
            }
            Some(status @ ("failed" | "cancelled")) => {
                self.compacting_before = None;
                let detail = update
                    .get("error")
                    .and_then(Value::as_str)
                    .map(scrub_opencode_text)
                    .filter(|s| !s.is_empty());
                let message = match detail {
                    Some(text) => format!("opencode compaction {status}: {text}"),
                    None => format!("opencode compaction {status}"),
                };
                vec![Event::Log(Log {
                    level: "warn".to_owned(),
                    message,
                })]
            }
            _ => Vec::new(),
        }
    }

    fn on_child_update(&mut self, params: Option<&Map<String, Value>>, line: &str) -> Vec<Event> {
        let Some(params) = params else {
            return vec![degraded(line)];
        };
        if let Some(root) = params
            .get("rootSessionId")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            && let Some(own) = self.outcome.engine_session.as_deref()
            && root != own
        {
            return vec![Event::Log(Log {
                level: "warn".to_owned(),
                message: format!("{FOREIGN_SESSION_PREFIX}{line}"),
            })];
        }
        let Some(child_id) = params
            .get("childSessionId")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        else {
            return vec![degraded(line)];
        };
        let parent = params
            .get("parentSessionId")
            .and_then(Value::as_str)
            .filter(|p| !p.is_empty() && self.outcome.engine_session.as_deref() != Some(*p))
            .map(str::to_owned);
        let name = params
            .get("title")
            .and_then(Value::as_str)
            .filter(|t| !t.is_empty())
            .map(str::to_owned);
        match params.get("type").and_then(Value::as_str) {
            Some("status") => self.on_child_status(child_id, parent, name, params, line),
            Some("update") => self.on_child_stream_update(child_id, parent, name, params, line),
            _ => vec![degraded(line)],
        }
    }

    fn on_child_status(
        &mut self,
        child_id: &str,
        parent: Option<String>,
        name: Option<String>,
        params: &Map<String, Value>,
        line: &str,
    ) -> Vec<Event> {
        match params.get("status").and_then(Value::as_str) {
            Some("created") => {
                self.live_children.insert(child_id.to_owned());
                if self.opened_children.insert(child_id.to_owned()) {
                    self.native_ops.push(NativeOp::Open {
                        key: child_id.to_owned(),
                        parent,
                        name,
                        model: None,
                        phase_index: None,
                        phase_title: None,
                        transcript: None,
                        turn_live: false,
                        steerable: false,
                    });
                }
                Vec::new()
            }
            Some("running") => {
                self.live_children.insert(child_id.to_owned());
                if self.opened_children.insert(child_id.to_owned()) {
                    self.native_ops.push(NativeOp::Open {
                        key: child_id.to_owned(),
                        parent,
                        name,
                        model: None,
                        phase_index: None,
                        phase_title: None,
                        transcript: None,
                        turn_live: true,
                        steerable: false,
                    });
                } else {
                    self.native_ops.push(NativeOp::TurnStarted {
                        key: child_id.to_owned(),
                    });
                }
                Vec::new()
            }
            Some("completed") => {
                self.live_children.remove(child_id);
                let final_text = self.flush_and_remove_child(child_id);
                self.native_ops.push(NativeOp::Close {
                    key: child_id.to_owned(),
                    end: NativeEnd::Completed {
                        message: final_text,
                    },
                });
                Vec::new()
            }
            Some("failed") => {
                self.live_children.remove(child_id);
                let _ = self.flush_and_remove_child(child_id);
                let parsed = parse_v2_error(params.get("error"));
                let mut message = parsed.err_type;
                if let Some(text) = parsed.scrubbed_message {
                    let _ = write!(message, ": {text}");
                }
                if let Some(status) = parsed.status {
                    let _ = write!(message, " (status {status})");
                }
                self.native_ops.push(NativeOp::Close {
                    key: child_id.to_owned(),
                    end: NativeEnd::Failed {
                        message,
                        cause: StopCause::Error,
                    },
                });
                Vec::new()
            }
            Some("interrupted") => {
                self.live_children.remove(child_id);
                let _ = self.flush_and_remove_child(child_id);
                self.native_ops.push(NativeOp::Close {
                    key: child_id.to_owned(),
                    end: NativeEnd::Failed {
                        cause: StopCause::Interrupted,
                        message: "interrupted".to_owned(),
                    },
                });
                Vec::new()
            }
            _ => vec![degraded(line)],
        }
    }

    fn on_child_stream_update(
        &mut self,
        child_id: &str,
        parent: Option<String>,
        name: Option<String>,
        params: &Map<String, Value>,
        line: &str,
    ) -> Vec<Event> {
        if self.opened_children.insert(child_id.to_owned()) {
            self.live_children.insert(child_id.to_owned());
            self.native_ops.push(NativeOp::Open {
                key: child_id.to_owned(),
                parent,
                name,
                model: None,
                phase_index: None,
                phase_title: None,
                transcript: None,
                turn_live: true,
                steerable: false,
            });
        }
        let Some(update) = params.get("update").and_then(Value::as_object) else {
            return vec![degraded(line)];
        };
        let state = self.child_states.entry(child_id.to_owned()).or_default();
        let events = match update.get("sessionUpdate").and_then(Value::as_str) {
            Some("agent_message_chunk") => {
                if let Some(text) = acp::chunk_text(update) {
                    let mut ev = Vec::new();
                    if let Some(msg_id) = update
                        .get("messageId")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        && state.current_message_id.as_deref() != Some(msg_id)
                    {
                        ev.extend(state.runs.flush(&mut state.final_text));
                        state.current_message_id = Some(msg_id.to_owned());
                    }
                    ev.extend(state.runs.push_text(text));
                    ev
                } else {
                    Vec::new()
                }
            }
            Some("agent_thought_chunk") => {
                state.current_message_id = None;
                acp::chunk_text(update).map_or_else(Vec::new, |text| {
                    state.runs.push_thought(text, &mut state.final_text)
                })
            }
            Some("tool_call") => {
                state.current_message_id = None;
                let mut ev = state.runs.flush(&mut state.final_text);
                ev.extend(handle_tool_call(&mut state.open_tools, update, line));
                ev
            }
            Some("tool_call_update") => {
                state.current_message_id = None;
                let mut ev = state.runs.flush(&mut state.final_text);
                let (tool_ev, _) = handle_tool_call_update(&mut state.open_tools, update, line);
                ev.extend(tool_ev);
                ev
            }
            _ => Vec::new(),
        };
        if !events.is_empty() {
            let fitted = events.into_iter().map(fit_opencode_event).collect();
            self.native_ops.push(NativeOp::Events {
                key: child_id.to_owned(),
                events: fitted,
            });
        }
        Vec::new()
    }

    fn flush_and_remove_child(&mut self, child_id: &str) -> Option<String> {
        let mut state = self.child_states.remove(child_id)?;
        let events = state.runs.flush(&mut state.final_text);
        if !events.is_empty() {
            let fitted = events.into_iter().map(fit_opencode_event).collect();
            self.native_ops.push(NativeOp::Events {
                key: child_id.to_owned(),
                events: fitted,
            });
        }
        state.final_text
    }

    fn on_response(&mut self, id: u64, record: &Map<String, Value>, line: &str) -> Vec<Event> {
        if let Some(events) = self.on_steer_response(id, record) {
            return events;
        }
        match self.phase {
            AcpPhase::Init if id == ACP_INIT_ID => self.on_init_response(record),
            AcpPhase::Session if id == ACP_SESSION_ID => self.on_session_response(record),
            AcpPhase::ConfiguringModel if id == ACP_MODEL_ID => self.on_model_response(record),
            AcpPhase::ConfiguringEffort if id == ACP_EFFORT_ID => self.on_effort_response(record),
            AcpPhase::PrePromptCheck if id == ACP_PRE_HOLD_ID => self.on_pre_hold_response(record),
            AcpPhase::Prompting { prompt_id } if id == prompt_id => {
                self.on_prompt_response(record, 0)
            }
            AcpPhase::CeilingCancelling { prompt_id } | AcpPhase::Cancelling { prompt_id, .. }
                if id == prompt_id =>
            {
                if record.get("error").is_none() {
                    let result = record.get("result");
                    if let Some(reason) = result
                        .and_then(|r| r.get("stopReason"))
                        .and_then(Value::as_str)
                        && !matches!(reason, "cancelled" | "end_turn")
                    {
                        return self.on_prompt_response(record, 0);
                    }
                    self.fold_prompt_usage(result);
                }
                if matches!(self.phase, AcpPhase::CeilingCancelling { .. }) {
                    return self.settle_completed();
                }
                let events = self.flush_root();
                set_stop(&mut self.outcome, StopCause::Interrupted);
                self.phase = AcpPhase::Over;
                events
            }
            AcpPhase::CeilingCancelling { .. } | AcpPhase::Cancelling { .. } => Vec::new(),
            AcpPhase::Settling {
                flushes_done,
                step:
                    SettleStep::Probing {
                        probe_id,
                        probes_sent,
                        budget_deadline,
                    },
            } if id == probe_id => {
                self.on_busy_probe_response(record, flushes_done, probes_sent, budget_deadline)
            }
            AcpPhase::Settling {
                flushes_done,
                step: SettleStep::Querying { query_id, .. },
            } if id == query_id => self.on_settle_query_response(record, flushes_done),
            AcpPhase::Settling {
                flushes_done,
                step: SettleStep::Flushing { prompt_id },
            } if id == prompt_id => self.on_prompt_response(record, flushes_done),
            _ => vec![degraded(line)],
        }
    }

    /// Settles the steer or ladder notice that `id` answers; `None` when it
    /// answers neither.
    fn on_steer_response(&mut self, id: u64, record: &Map<String, Value>) -> Option<Vec<Event>> {
        if let Some(inject) = self.pending_injects.iter_mut().find(|p| p.id == id) {
            let outcome = record
                .get("result")
                .and_then(|r| r.get("outcome"))
                .and_then(Value::as_str);
            inject.state = if record.get("error").is_none() && outcome == Some("injected") {
                self.steer_reply = SteerReply::Unanswered {
                    accepted_message_id: self.last_message_id.clone(),
                };
                self.last_root_frame_is_text = false;
                InjectState::Injected
            } else {
                InjectState::Rejected
            };
            if !self.has_in_flight_steers()
                && let AcpPhase::Settling {
                    flushes_done,
                    step:
                        SettleStep::DrainingSteers {
                            budget_deadline,
                            after,
                        },
                } = self.phase
            {
                return Some(self.after_steer_drain(flushes_done, budget_deadline, after));
            }
            return Some(Vec::new());
        }
        if let Some(pos) = self.pending_ladders.iter().position(|p| p.id == id) {
            let ladder = self.pending_ladders.remove(pos);
            let outcome = record
                .get("result")
                .and_then(|r| r.get("outcome"))
                .and_then(Value::as_str);
            if record.get("error").is_none() && outcome == Some("injected") {
                self.steered = self.steered.max(ladder.step);
            }
            return Some(Vec::new());
        }
        None
    }

    fn on_init_response(&mut self, record: &Map<String, Value>) -> Vec<Event> {
        if let Some(error) = record.get("error") {
            let parsed = parse_acp_rpc_error(error);
            return self.fail_undelivered(&format!("initialize failed: {}", parsed.summary));
        }
        let req = match &self.resume_session {
            Some(sid) => frame(
                Some(ACP_SESSION_ID),
                "session/resume",
                Some(json!({
                    "sessionId": sid,
                    "cwd": "/workspace",
                    "mcpServers": [],
                })),
            ),
            None => frame(
                Some(ACP_SESSION_ID),
                "session/new",
                Some(json!({
                    "cwd": "/workspace",
                    "mcpServers": [],
                })),
            ),
        };
        self.pending_stdin.push(req);
        self.phase = AcpPhase::Session;
        Vec::new()
    }

    fn on_session_response(&mut self, record: &Map<String, Value>) -> Vec<Event> {
        if let Some(error) = record.get("error") {
            let parsed = parse_acp_rpc_error(error);
            if self.resume_session.is_some()
                && parsed.code == Some(-32602)
                && is_acp_lost_session(&parsed.raw_message)
            {
                self.outcome.lost_session = true;
            }
            let op = if self.resume_session.is_some() {
                "session/resume"
            } else {
                "session/new"
            };
            return self.fail_undelivered(&format!("{op} failed: {}", parsed.summary));
        }
        let returned = record
            .get("result")
            .and_then(|r| r.get("sessionId"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let Some(sid) = returned.or_else(|| self.resume_session.clone()) else {
            return self.fail_undelivered("session/new response carried no session id");
        };
        self.outcome.engine_session = Some(sid.clone());
        self.pending_stdin.push(frame(
            Some(ACP_MODEL_ID),
            "session/set_config_option",
            Some(json!({
                "sessionId": sid,
                "configId": "model",
                "value": self.model,
            })),
        ));
        self.phase = AcpPhase::ConfiguringModel;
        Vec::new()
    }

    fn on_model_response(&mut self, record: &Map<String, Value>) -> Vec<Event> {
        if let Some(error) = record.get("error") {
            let parsed = parse_acp_rpc_error(error);
            return self.fail_undelivered(&format!(
                "session/set_config_option(model) failed: {}",
                parsed.summary
            ));
        }
        // A session keeps the effort of its last turn.
        let stale = holds_effort(record).then(|| ACP_DEFAULT_EFFORT.to_owned());
        if let Some(effort) = self.effort.clone().or(stale)
            && let Some(sid) = self.outcome.engine_session.clone()
        {
            self.pending_stdin.push(frame(
                Some(ACP_EFFORT_ID),
                "session/set_config_option",
                Some(json!({
                    "sessionId": sid,
                    "configId": "effort",
                    "value": effort,
                })),
            ));
            self.phase = AcpPhase::ConfiguringEffort;
            return Vec::new();
        }
        self.after_configured();
        Vec::new()
    }

    fn on_effort_response(&mut self, record: &Map<String, Value>) -> Vec<Event> {
        if let Some(error) = record.get("error") {
            let parsed = parse_acp_rpc_error(error);
            return self.fail_undelivered(&format!(
                "session/set_config_option(effort) failed: {}",
                parsed.summary
            ));
        }
        self.after_configured();
        Vec::new()
    }

    fn on_pre_hold_response(&mut self, record: &Map<String, Value>) -> Vec<Event> {
        let Some(query) = record.get("error").and_then(parse_hold_query) else {
            return self.fail_undelivered(
                "opencode turn plugin ctx-turn-hold did not answer the pre-prompt check",
            );
        };
        if let Some(dead) = query.dead {
            return self.fail_undelivered(&format!(
                "opencode turn plugin ctx-turn-hold event stream dead before prompt: {dead}"
            ));
        }
        self.start_main_prompt();
        Vec::new()
    }

    fn on_prompt_response(&mut self, record: &Map<String, Value>, flushes_done: u8) -> Vec<Event> {
        self.gate_open = false;
        self.elicitations.clear();
        self.root_shell_hold_until = None;
        let mut events = self.flush_root();
        if let Some(error) = record.get("error") {
            let parsed = parse_acp_rpc_error(error);
            match parsed.classify() {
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
            events.extend(self.fail_over(&parsed.summary));
            return events;
        }
        let result = record.get("result");
        self.fold_prompt_usage(result);
        let stop_reason = result
            .and_then(|r| r.get("stopReason"))
            .and_then(Value::as_str);
        let cause = model_stop(stop_reason);
        if cause != StopCause::Completed {
            self.pending_retry = None;
            set_stop(&mut self.outcome, cause);
            self.phase = AcpPhase::Over;
            return events;
        }
        if flushes_done > 0 {
            self.steer_reply = SteerReply::Clear;
        }
        events.extend(self.start_busy_probe(flushes_done));
        events
    }

    fn on_busy_probe_response(
        &mut self,
        record: &Map<String, Value>,
        flushes_done: u8,
        probes_sent: u16,
        budget_deadline: Instant,
    ) -> Vec<Event> {
        if let Some(error) = record.get("error") {
            let code = error.get("code").and_then(Value::as_i64);
            let now = Instant::now();
            let busy = code == Some(-32602);
            if busy && probes_sent < ACP_MAX_BUSY_PROBES && now < budget_deadline {
                let next_at = (now + ACP_BUSY_PROBE_INTERVAL).min(budget_deadline);
                self.phase = AcpPhase::Settling {
                    flushes_done,
                    step: SettleStep::ProbeWait {
                        probes_sent,
                        next_at,
                        budget_deadline,
                    },
                };
                return Vec::new();
            }
            let after = if busy {
                AfterSteerDrain::CompleteBusy
            } else {
                AfterSteerDrain::Complete
            };
            return self.finish_or_drain_steers(flushes_done, budget_deadline, after);
        }
        let outcome = record
            .get("result")
            .and_then(|r| r.get("outcome"))
            .and_then(Value::as_str);
        let after = if outcome == Some("promptRequired") {
            AfterSteerDrain::QueryHold
        } else {
            AfterSteerDrain::Complete
        };
        self.finish_or_drain_steers(flushes_done, budget_deadline, after)
    }

    fn on_settle_query_response(
        &mut self,
        record: &Map<String, Value>,
        flushes_done: u8,
    ) -> Vec<Event> {
        let Some(query) = record.get("error").and_then(parse_hold_query) else {
            return self.settle_completed();
        };
        let dropped = u32::try_from(query.dropped).unwrap_or(u32::MAX);
        self.dropped_shells = self.dropped_shells.max(dropped);
        if let Some(dead) = query.dead
            && query.owed > 0
        {
            let mut events = self.settle_completed();
            events.push(Event::Log(Log {
                level: "error".to_owned(),
                message: format!(
                    "opencode turn plugin event stream dead at settle ({}); {} background result lost",
                    scrub_opencode_text(&dead),
                    query.owed
                ),
            }));
            return events;
        }
        if query.queued > 0
            && flushes_done < ACP_MAX_SETTLE_FLUSHES
            && let Some(session) = self.outcome.engine_session.clone()
        {
            let prompt_id = self.alloc_id();
            self.pending_stdin.push(frame(
                Some(prompt_id),
                "session/prompt",
                Some(json!({
                    "sessionId": session,
                    "prompt": [],
                })),
            ));
            self.phase = AcpPhase::Settling {
                flushes_done: flushes_done + 1,
                step: SettleStep::Flushing { prompt_id },
            };
            return Vec::new();
        }
        self.settle_completed()
    }
}

impl TurnParser for OpencodeAcpParser {
    fn feed_line(&mut self, line: &str) -> Vec<Event> {
        self.read_line(line)
            .into_iter()
            .map(fit_opencode_event)
            .collect()
    }

    fn feed_stderr_line(&mut self, line: &str) -> Vec<Event> {
        let stripped = strip_ansi(line);
        let line = stripped.trim();
        if line.is_empty() {
            return Vec::new();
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
        self.outcome.engine_session.clone()
    }

    fn occupancy(&self) -> Option<u64> {
        self.occupancy
    }

    fn context_window(&self) -> Option<u64> {
        self.context_window
    }

    fn steer(&mut self, step: u64, message: &str) -> bool {
        if !self.gate_open || self.is_over() {
            return false;
        }
        let Some(session) = self.outcome.engine_session.clone() else {
            return false;
        };
        let id = self.alloc_id();
        self.pending_ladders.push(PendingLadder { id, step });
        self.pending_stdin.push(frame(
            Some(id),
            "_session/steering",
            Some(json!({
                "sessionId": session,
                "prompt": [{"type": "text", "text": message}],
            })),
        ));
        true
    }

    fn steered(&self) -> u64 {
        self.steered
    }

    fn steer_text(&mut self, text: &str) -> bool {
        if !self.gate_open || self.is_over() {
            return false;
        }
        let Some(session) = self.outcome.engine_session.clone() else {
            return false;
        };
        let id = self.alloc_id();
        let index = self.inject_calls;
        self.inject_calls += 1;
        self.pending_injects.push(PendingInject {
            index,
            id,
            state: InjectState::InFlight,
        });
        self.pending_stdin.push(frame(
            Some(id),
            "_session/steering",
            Some(json!({
                "sessionId": session,
                "prompt": [{"type": "text", "text": text}],
            })),
        ));
        true
    }

    fn unconfirmed_steers(&self) -> Vec<usize> {
        self.pending_injects
            .iter()
            .filter(|p| p.state != InjectState::Injected)
            .map(|p| p.index)
            .collect()
    }

    fn interrupt(&mut self) -> bool {
        if self.is_over() {
            return false;
        }
        self.gate_open = false;
        self.elicitations.clear();
        self.root_shell_hold_until = None;
        match self.phase {
            AcpPhase::Init
            | AcpPhase::Session
            | AcpPhase::ConfiguringModel
            | AcpPhase::ConfiguringEffort
            | AcpPhase::WaitingMarker { .. }
            | AcpPhase::PrePromptCheck => {
                set_stop(&mut self.outcome, StopCause::Interrupted);
                self.phase = AcpPhase::Over;
                true
            }
            AcpPhase::Prompting { prompt_id }
            | AcpPhase::Settling {
                step: SettleStep::Flushing { prompt_id },
                ..
            } => {
                if let Some(session) = &self.outcome.engine_session {
                    self.pending_stdin.push(acp::cancel(session));
                    self.phase = AcpPhase::Cancelling {
                        prompt_id,
                        deadline: Instant::now() + ACP_CANCEL_GRACE,
                    };
                } else {
                    set_stop(&mut self.outcome, StopCause::Interrupted);
                    self.phase = AcpPhase::Over;
                }
                true
            }
            AcpPhase::Settling { .. } => {
                if let Some(session) = &self.outcome.engine_session {
                    self.pending_stdin.push(acp::cancel(session));
                }
                set_stop(&mut self.outcome, StopCause::Interrupted);
                self.phase = AcpPhase::Over;
                true
            }
            AcpPhase::Cancelling { .. } | AcpPhase::CeilingCancelling { .. } | AcpPhase::Over => {
                true
            }
        }
    }

    fn take_native_ops(&mut self) -> Vec<NativeOp> {
        std::mem::take(&mut self.native_ops)
    }

    fn take_compactions(&mut self) -> Vec<Compaction> {
        std::mem::take(&mut self.compactions)
    }

    fn take_questions(&mut self) -> Vec<NativeQuestion> {
        std::mem::take(&mut self.pending_questions)
    }

    fn take_closed_questions(&mut self) -> Vec<String> {
        std::mem::take(&mut self.closed_questions)
    }

    fn answer_question(&mut self, id: &str, answers: &Value) -> bool {
        let Some(pos) = self.elicitations.iter().position(|e| e.form_id == id) else {
            return false;
        };
        let req = self.elicitations.remove(pos);
        let mut content = Map::new();
        for entry in &req.entries {
            if !populate_elicitation_answer(&mut content, entry, answers.get(&entry.key)) {
                insert_elicitation_note(&mut content, entry, "No answer was provided.");
            }
        }
        self.pending_stdin.push(acp::reply(
            &req.request_id,
            json!({"action": "accept", "content": content}),
        ));
        true
    }

    fn expire_question(&mut self, id: &str) -> bool {
        let Some(pos) = self.elicitations.iter().position(|e| e.form_id == id) else {
            return false;
        };
        let req = self.elicitations.remove(pos);
        let mut content = Map::new();
        for entry in &req.entries {
            insert_elicitation_note(
                &mut content,
                entry,
                "No answer came before the question expired.",
            );
        }
        self.pending_stdin.push(acp::reply(
            &req.request_id,
            json!({"action": "accept", "content": content}),
        ));
        true
    }

    fn deadline(&self) -> Option<Instant> {
        match self.phase {
            AcpPhase::WaitingMarker { deadline } | AcpPhase::Cancelling { deadline, .. } => {
                Some(deadline)
            }
            AcpPhase::Settling {
                step: SettleStep::ProbeWait { next_at, .. },
                ..
            } => Some(next_at),
            AcpPhase::Settling {
                step:
                    SettleStep::Probing {
                        budget_deadline, ..
                    }
                    | SettleStep::DrainingSteers {
                        budget_deadline, ..
                    }
                    | SettleStep::Querying {
                        budget_deadline, ..
                    },
                ..
            } => Some(budget_deadline),
            AcpPhase::Prompting { .. }
            | AcpPhase::Settling {
                step: SettleStep::Flushing { .. },
                ..
            } => self.root_shell_hold_until,
            AcpPhase::Init
            | AcpPhase::Session
            | AcpPhase::ConfiguringModel
            | AcpPhase::ConfiguringEffort
            | AcpPhase::PrePromptCheck
            | AcpPhase::CeilingCancelling { .. }
            | AcpPhase::Over => None,
        }
    }

    fn on_deadline(&mut self) -> Vec<Event> {
        match self.phase {
            AcpPhase::WaitingMarker { .. } => self.fail_undelivered(
                "opencode turn plugin marker ctx-turn-hold did not arrive within 5s",
            ),
            AcpPhase::Cancelling { .. } => {
                let events = self.flush_root();
                set_stop(&mut self.outcome, StopCause::Interrupted);
                self.phase = AcpPhase::Over;
                events
            }
            AcpPhase::Settling {
                flushes_done,
                step:
                    SettleStep::DrainingSteers {
                        budget_deadline,
                        after,
                    },
            } => self.after_steer_drain(flushes_done, budget_deadline, after),
            AcpPhase::Settling {
                flushes_done,
                step:
                    SettleStep::ProbeWait {
                        probes_sent,
                        budget_deadline,
                        ..
                    },
            } => {
                if probes_sent >= ACP_MAX_BUSY_PROBES || Instant::now() >= budget_deadline {
                    return self.finish_or_drain_steers(
                        flushes_done,
                        budget_deadline,
                        AfterSteerDrain::CompleteBusy,
                    );
                }
                let Some(session) = self.outcome.engine_session.clone() else {
                    return self.settle_completed();
                };
                let probe_id = self.alloc_id();
                self.pending_stdin
                    .push(busy_probe_frame(probe_id, &session));
                self.phase = AcpPhase::Settling {
                    flushes_done,
                    step: SettleStep::Probing {
                        probe_id,
                        probes_sent: probes_sent + 1,
                        budget_deadline,
                    },
                };
                Vec::new()
            }
            AcpPhase::Settling {
                step: SettleStep::Probing { .. },
                ..
            } => self.settle_completed_busy(),
            AcpPhase::Settling {
                step: SettleStep::Querying { .. },
                ..
            } => {
                let mut events = self.settle_completed();
                events.push(Event::Log(Log {
                    level: "warn".to_owned(),
                    message: format!(
                        "opencode turn plugin {PLUGIN_HOLD_COMMAND} did not answer the hold query; queued background results may be missing"
                    ),
                }));
                events
            }
            AcpPhase::Prompting { .. }
            | AcpPhase::Settling {
                step: SettleStep::Flushing { .. },
                ..
            } => {
                self.root_shell_hold_until = None;
                Vec::new()
            }
            _ => Vec::new(),
        }
    }

    fn background_wait(&self) -> bool {
        matches!(
            self.phase,
            AcpPhase::Prompting { .. }
                | AcpPhase::Settling {
                    step: SettleStep::Flushing { .. },
                    ..
                }
        ) && (!self.live_children.is_empty() || self.root_shell_hold_until.is_some())
    }

    fn answer_waiting(&self) -> bool {
        if self.reply != Reply::Text
            || self.steer_reply != SteerReply::Clear
            || self.has_in_flight_steers()
        {
            return false;
        }
        match self.phase {
            AcpPhase::Prompting { .. }
            | AcpPhase::Settling {
                step: SettleStep::Flushing { .. },
                ..
            } => {
                self.background_wait()
                    && self.last_root_frame_is_text
                    && self.open_root_tools.is_empty()
                    && (self.outcome.final_text.is_some() || self.runs.has_text())
            }
            AcpPhase::Settling {
                step:
                    SettleStep::Probing { .. }
                    | SettleStep::ProbeWait { .. }
                    | SettleStep::Querying { .. },
                ..
            } => self.outcome.final_text.is_some(),
            AcpPhase::Init
            | AcpPhase::Session
            | AcpPhase::ConfiguringModel
            | AcpPhase::ConfiguringEffort
            | AcpPhase::WaitingMarker { .. }
            | AcpPhase::PrePromptCheck
            | AcpPhase::CeilingCancelling { .. }
            | AcpPhase::Cancelling { .. }
            | AcpPhase::Settling {
                step: SettleStep::DrainingSteers { .. },
                ..
            }
            | AcpPhase::Over => false,
        }
    }

    fn on_ceiling(&mut self) -> Option<(Duration, Vec<Event>)> {
        if !self.answer_waiting() {
            return None;
        }
        // The ceiling skips the query that names the dropped commands.
        if self.root_shell_hold_until.is_some() && self.outcome.stopped_commands.is_none() {
            self.outcome.stopped_commands = Some(self.moved_shells.max(1));
        }
        let prompt_id = match self.phase {
            AcpPhase::Prompting { prompt_id }
            | AcpPhase::Settling {
                step: SettleStep::Flushing { prompt_id },
                ..
            } => prompt_id,
            // The prompt has answered, so nothing is left to cancel.
            AcpPhase::Settling { .. } => {
                return Some((Duration::ZERO, self.settle_completed()));
            }
            _ => return None,
        };
        self.gate_open = false;
        self.elicitations.clear();
        self.root_shell_hold_until = None;
        let events = self
            .flush_root()
            .into_iter()
            .map(fit_opencode_event)
            .collect();
        if let Some(session) = &self.outcome.engine_session {
            self.pending_stdin.push(acp::cancel(session));
        }
        self.phase = AcpPhase::CeilingCancelling { prompt_id };
        Some((ACP_CANCEL_GRACE, events))
    }

    fn take_stdin(&mut self) -> Vec<String> {
        if self.prompt_delivery == PromptDelivery::Queued {
            self.prompt_delivery = PromptDelivery::Drained;
        }
        std::mem::take(&mut self.pending_stdin)
    }

    fn reports_carry(&self) -> bool {
        self.carry.reports()
    }

    fn take_carry_delivery(&mut self) -> Option<CarryDelivery> {
        if self.prompt_delivery != PromptDelivery::Drained {
            return None;
        }
        self.carry.deliver()
    }

    fn turn_over(&self) -> bool {
        self.is_over()
    }

    fn finish(mut self: Box<Self>) -> TurnOutcome {
        if self.prompt_delivery != PromptDelivery::Drained
            && self.outcome.end != Some(TurnEnd::Completed)
        {
            self.outcome.input_undelivered = true;
        }
        if matches!(self.phase, AcpPhase::CeilingCancelling { .. })
            || self.answer_waiting()
            || self.outcome.end == Some(TurnEnd::Completed)
        {
            let _ = self.runs.flush(&mut self.outcome.final_text);
        }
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
        fit_opencode_outcome(self.outcome)
    }
}

/// Maps one delivered ctx answer object (`{"text", "source"}` or
/// `{"selected", "other", "source"}`) into an opencode `elicitation/create`
/// reply content map. Returns `true` when at least one field was written.
fn populate_elicitation_answer(
    content: &mut Map<String, Value>,
    entry: &ElicitationEntry,
    answer: Option<&Value>,
) -> bool {
    let Some(obj) = answer.and_then(Value::as_object) else {
        return false;
    };
    if let Some(text) = obj.get("text").and_then(Value::as_str) {
        if text.is_empty() {
            return false;
        }
        if entry.options.is_empty() {
            let value = if entry.multi {
                Value::Array(vec![Value::String(text.to_owned())])
            } else {
                Value::String(text.to_owned())
            };
            content.insert(entry.key.clone(), value);
        } else if let Some(opt) = entry
            .options
            .iter()
            .find(|o| o.const_val == text || o.label == text)
        {
            let value = if entry.multi {
                Value::Array(vec![Value::String(opt.const_val.clone())])
            } else {
                Value::String(opt.const_val.clone())
            };
            content.insert(entry.key.clone(), value);
        } else if entry.has_custom {
            content.insert(
                format!("{}_custom", entry.key),
                Value::String(text.to_owned()),
            );
        } else {
            content.insert(entry.key.clone(), Value::String(text.to_owned()));
        }
        return true;
    }

    let mut picked = Vec::new();
    let mut custom = Vec::new();
    if let Some(selected) = obj.get("selected").and_then(Value::as_array) {
        for item in selected {
            let Some(label) = item.as_str() else {
                continue;
            };
            if let Some(opt) = entry
                .options
                .iter()
                .find(|o| o.const_val == label || o.label == label)
            {
                picked.push(Value::String(opt.const_val.clone()));
            } else if entry.has_custom {
                custom.push(label.to_owned());
            } else {
                picked.push(Value::String(label.to_owned()));
            }
        }
    }
    if let Some(other) = obj
        .get("other")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        if entry.has_custom {
            custom.push(other.to_owned());
        } else {
            picked.push(Value::String(other.to_owned()));
        }
    }

    let mut wrote = false;
    if !picked.is_empty() {
        if entry.multi {
            content.insert(entry.key.clone(), Value::Array(picked));
            wrote = true;
        } else if let Some(first) = picked.into_iter().next() {
            content.insert(entry.key.clone(), first);
            wrote = true;
        }
    }
    if !custom.is_empty() {
        content.insert(
            format!("{}_custom", entry.key),
            Value::String(custom.join(", ")),
        );
        wrote = true;
    }
    wrote
}

/// Writes a fallback no-answer note into the schema field that accepts
/// freeform text for `entry` so opencode accepts the reply and continues.
fn insert_elicitation_note(content: &mut Map<String, Value>, entry: &ElicitationEntry, note: &str) {
    if entry.has_custom {
        content.insert(
            format!("{}_custom", entry.key),
            Value::String(note.to_owned()),
        );
    } else if entry.options.is_empty() {
        let value = if entry.multi {
            Value::Array(vec![Value::String(note.to_owned())])
        } else {
            Value::String(note.to_owned())
        };
        content.insert(entry.key.clone(), value);
    }
}

/// Parses sequential `q0`, `q1`, ... properties from an
/// `elicitation/create` form schema into ctx question specs and reply
/// metadata.
fn parse_elicitation_properties(
    props: &Map<String, Value>,
) -> (Vec<QuestionSpec>, Vec<ElicitationEntry>) {
    let mut specs = Vec::new();
    let mut entries = Vec::new();
    let mut index = 0usize;
    while let Some(prop) = props.get(&format!("q{index}")).and_then(Value::as_object) {
        let key = format!("q{index}");
        let has_custom = props.contains_key(&format!("{key}_custom"));
        let prompt = prop
            .get("description")
            .or_else(|| prop.get("title"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or(&key)
            .to_owned();
        let multi = prop.get("type").and_then(Value::as_str) == Some("array");
        let raw_choices = prop
            .get("oneOf")
            .or_else(|| prop.get("anyOf"))
            .or_else(|| prop.get("items").and_then(|i| i.get("oneOf")))
            .or_else(|| prop.get("items").and_then(|i| i.get("anyOf")))
            .and_then(Value::as_array);
        let mut q_options = Vec::new();
        let mut e_options = Vec::new();
        for choice in raw_choices.into_iter().flatten() {
            let Some(const_val) = choice
                .get("const")
                .or_else(|| choice.get("title"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            let label = choice
                .get("title")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or(const_val);
            let detail = choice
                .get("description")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            q_options.push(QuestionOption {
                label: label.to_owned(),
                detail,
            });
            e_options.push(ElicitationOption {
                const_val: const_val.to_owned(),
                label: label.to_owned(),
            });
        }
        let spec = if q_options.is_empty() {
            QuestionSpec {
                id: key.clone(),
                prompt,
                options: None,
                freeform: Some(true),
                multi: multi.then_some(true),
                allow_other: None,
                notes: None,
            }
        } else {
            QuestionSpec {
                id: key.clone(),
                prompt,
                options: Some(q_options),
                freeform: None,
                multi: multi.then_some(true),
                allow_other: has_custom.then_some(true),
                notes: None,
            }
        };
        specs.push(spec);
        entries.push(ElicitationEntry {
            key,
            has_custom,
            options: e_options,
            multi,
        });
        index += 1;
    }
    (specs, entries)
}

/// Builds the `_session/steering` busy-probe frame (an empty image
/// prompt that returns `promptRequired` when idle and `-32602` when
/// running without queuing anything).
fn busy_probe_frame(id: u64, session: &str) -> String {
    frame(
        Some(id),
        "_session/steering",
        Some(json!({
            "sessionId": session,
            "prompt": [{"type": "image", "mimeType": "image/png", "data": ""}],
        })),
    )
}

/// Builds the `/ctx-turn-hold` read-only query prompt frame.
fn hold_query_frame(id: u64, session: &str) -> String {
    frame(
        Some(id),
        "session/prompt",
        Some(json!({
            "sessionId": session,
            "prompt": [{"type": "text", "text": format!("/{PLUGIN_HOLD_COMMAND}")}],
        })),
    )
}

/// The id of the message a root chunk belongs to. Reasoning chunks carry it
/// with a `:reasoning:<n>` suffix.
fn root_message_id(update: &Map<String, Value>) -> Option<&str> {
    let id = update.get("messageId").and_then(Value::as_str)?;
    let id = id
        .split_once(":reasoning:")
        .map_or(id, |(message, _)| message);
    (!id.is_empty()).then_some(id)
}

/// Whether an `available_commands_update` lists `ctx-turn-hold`.
fn commands_contain_marker(update: &Map<String, Value>) -> bool {
    update
        .get("availableCommands")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .any(|cmd| cmd.get("name").and_then(Value::as_str) == Some(PLUGIN_HOLD_COMMAND))
}

/// Parses the JSON status object out of a `/ctx-turn-hold` RPC error.
fn parse_hold_query(error: &Value) -> Option<HoldQuery> {
    let message = error.get("message").and_then(Value::as_str)?;
    let trimmed = message
        .strip_prefix("Internal error:")
        .map_or(message, str::trim);
    let start = trimmed.find('{')?;
    let value: Value = serde_json::from_str(&trimmed[start..]).ok()?;
    let obj = value.as_object()?;
    Some(HoldQuery {
        queued: obj.get("queued")?.as_u64()?,
        owed: obj.get("owed")?.as_u64()?,
        dropped: obj.get("dropped").and_then(Value::as_u64).unwrap_or(0),
        dead: obj
            .get("dead")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned),
    })
}

/// Whether a `-32602` `session/resume` error message reports a missing
/// session. A session that belongs to another cwd still exists.
fn is_acp_lost_session(message: &str) -> bool {
    let lower = message.to_lowercase();
    lower.contains("session not found")
}

/// Scrubbed fields extracted from an ACP JSON-RPC error object; response
/// bodies are never read.
struct ParsedRpcError {
    code: Option<i64>,
    raw_message: String,
    error_name: Option<String>,
    status: Option<u64>,
    retry_after_ms: Option<u64>,
    summary: String,
}

impl ParsedRpcError {
    fn classify(&self) -> Option<PendingRetry> {
        if self.error_name.as_deref() == Some("provider.rate-limit") || self.status == Some(429) {
            let reset_unix = self.retry_after_ms.map(|ms| {
                let secs = i64::try_from(ms.div_ceil(1000)).unwrap_or(i64::MAX);
                now_unix_secs().saturating_add(secs)
            });
            return Some(PendingRetry::RateLimit(RateLimitSignal {
                reset_unix,
                detail: self.summary.clone(),
            }));
        }
        if matches!(self.status, Some(503 | 529))
            || (self.status.is_none() && is_capacity_text(&self.raw_message))
        {
            return Some(PendingRetry::Overload(OverloadSignal {
                detail: self.summary.clone(),
            }));
        }
        None
    }
}

fn parse_acp_rpc_error(error: &Value) -> ParsedRpcError {
    let code = error.get("code").and_then(Value::as_i64);
    let raw_message = error
        .get("message")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    let data = error.get("data");
    let error_name = data
        .and_then(|d| d.get("errorName"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(scrub_opencode_text);
    let status = data.and_then(|d| d.get("status")).and_then(Value::as_u64);
    let retry_after_ms = data
        .and_then(|d| d.get("retryAfterMs"))
        .and_then(Value::as_u64);
    let scrubbed_msg = scrub_opencode_text(&raw_message);
    let mut summary = match (&error_name, scrubbed_msg.is_empty()) {
        (Some(name), false) => format!("{name}: {scrubbed_msg}"),
        (Some(name), true) => name.clone(),
        (None, false) => scrubbed_msg,
        (None, true) => "unnamed engine error".to_owned(),
    };
    if let Some(status) = status {
        let _ = write!(summary, " (status {status})");
    }
    ParsedRpcError {
        code,
        raw_message,
        error_name,
        status,
        retry_after_ms,
        summary,
    }
}

/// Normalizes an ACP `tool_call` or `tool_call_update` input payload for
/// `ToolStarted`, mapping `path` / `filePath` (or `locations[0].path`)
/// onto `file_path` for file tools so the lock observer sees every path.
fn acp_tool_args(tool: &str, update: &Map<String, Value>) -> Value {
    let mut args = update.get("rawInput").cloned().unwrap_or(Value::Null);
    if matches!(tool, "read" | "write" | "edit") {
        let loc_path = update
            .get("locations")
            .and_then(Value::as_array)
            .and_then(|locs| locs.first())
            .and_then(|loc| loc.get("path"))
            .and_then(Value::as_str)
            .filter(|p| !p.is_empty())
            .map(str::to_owned);
        if !args.is_object() {
            args = Value::Object(Map::new());
        }
        if let Some(obj) = args.as_object_mut() {
            if let Some(path) = obj.remove("path").or_else(|| obj.remove("filePath")) {
                obj.insert("file_path".to_owned(), path);
            } else if !obj.contains_key("file_path")
                && let Some(path) = loc_path
            {
                obj.insert("file_path".to_owned(), Value::String(path));
            }
        }
    }
    args
}

/// Records an ACP `tool_call`, deferring `ToolStarted` while `status` is
/// `pending` so the first `in_progress` update can supply `rawInput`.
fn handle_tool_call(
    open_tools: &mut BTreeMap<String, PendingTool>,
    update: &Map<String, Value>,
    line: &str,
) -> Vec<Event> {
    let Some(call_id) = update
        .get("toolCallId")
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())
    else {
        return vec![degraded(line)];
    };
    let Some(raw_name) = update
        .get("name")
        .and_then(Value::as_str)
        .filter(|n| !n.is_empty())
    else {
        return vec![degraded(line)];
    };
    let tool = normalize_tool(raw_name);
    let pending = update.get("status").and_then(Value::as_str) == Some("pending");
    open_tools.insert(
        call_id.to_owned(),
        PendingTool {
            tool: tool.clone(),
            started: !pending,
        },
    );
    if pending {
        return Vec::new();
    }
    vec![Event::ToolStarted(ToolStarted {
        agent_id: String::new(),
        call_id: call_id.to_owned(),
        args: acp_tool_args(&tool, update),
        tool,
        display_name: None,
    })]
}

/// Processes an ACP `tool_call_update`: emits deferred `ToolStarted` on
/// first `in_progress`, closes the pair on `completed`/`failed`, and
/// reports whether a `shell` call completed with `status: "running"`.
fn handle_tool_call_update(
    open_tools: &mut BTreeMap<String, PendingTool>,
    update: &Map<String, Value>,
    line: &str,
) -> (Vec<Event>, bool) {
    let Some(call_id) = update
        .get("toolCallId")
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())
    else {
        return (vec![degraded(line)], false);
    };
    let status = update.get("status").and_then(Value::as_str);
    match status {
        Some("in_progress") => {
            if let Some(pending) = open_tools.get_mut(call_id)
                && !pending.started
            {
                pending.started = true;
                let tool = pending.tool.clone();
                let args = acp_tool_args(&tool, update);
                return (
                    vec![Event::ToolStarted(ToolStarted {
                        agent_id: String::new(),
                        call_id: call_id.to_owned(),
                        tool,
                        args,
                        display_name: None,
                    })],
                    false,
                );
            }
            (Vec::new(), false)
        }
        Some("completed" | "failed") => {
            let mut events = Vec::new();
            let pending = open_tools.remove(call_id);
            let tool = pending
                .as_ref()
                .map(|p| p.tool.clone())
                .or_else(|| {
                    update
                        .get("name")
                        .or_else(|| update.get("title"))
                        .and_then(Value::as_str)
                        .map(normalize_tool)
                })
                .unwrap_or_default();
            if let Some(p) = pending
                && !p.started
            {
                let args = acp_tool_args(&tool, update);
                events.push(Event::ToolStarted(ToolStarted {
                    agent_id: String::new(),
                    call_id: call_id.to_owned(),
                    tool: tool.clone(),
                    args,
                    display_name: None,
                }));
            }
            let shell_bg = tool == "bash"
                && status == Some("completed")
                && update
                    .get("rawOutput")
                    .and_then(|o| o.get("metadata"))
                    .and_then(|m| m.get("status"))
                    .and_then(Value::as_str)
                    == Some("running");
            match acp::tool_update(update, |raw_output| {
                (tool == "bash").then(|| CommandEnd {
                    exit_code: raw_output
                        .get("metadata")
                        .and_then(shell_exit)
                        .and_then(Value::as_i64),
                })
            }) {
                ToolUpdate::Finished(mut event) => {
                    scrub_tool_failure_error(event.as_mut(), update);
                    events.push(*event);
                }
                ToolUpdate::Silent => {}
                ToolUpdate::Outside => events.push(degraded(line)),
            }
            (events, shell_bg)
        }
        None => (Vec::new(), false),
        Some(_) => (vec![degraded(line)], false),
    }
}

/// Replaces generic ACP tool failure strings with `rawOutput.error`
/// when present and scrubs every non-ok tool error string.
fn scrub_tool_failure_error(event: &mut Event, update: &Map<String, Value>) {
    let Event::ToolFinished(finished) = event else {
        return;
    };
    if finished.ok {
        return;
    }
    let raw_err = if finished.error.as_deref() == Some("tool call failed") {
        update
            .get("rawOutput")
            .and_then(|o| o.get("error"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    } else {
        None
    };
    if let Some(err) = raw_err.or_else(|| finished.error.take()) {
        let scrubbed = scrub_opencode_text(&err);
        finished.error = Some(if scrubbed.is_empty() {
            "tool call failed".to_owned()
        } else {
            scrubbed
        });
    }
}
