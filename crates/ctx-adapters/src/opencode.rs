//! The opencode engine adapter: builds `opencode run` turn execs, the
//! inline `OPENCODE_CONFIG_CONTENT` config, and the session-owned
//! prologue file its `instructions` key names.
//!
//! Turns run headless with `--auto`; the ctx sandbox is the
//! containment. The prompt rides on stdin, written and then closed -
//! the CLI reads non-TTY stdin to EOF before anything else, so an open
//! pipe gates the run indefinitely - and never argv, whose per-string
//! kernel cap and quote-wrapping corrupt large prompts. A resume
//! appends `--session`; model strings pass through verbatim as
//! `provider/model` slugs and effort maps to `--variant`, whose legal
//! ids are per-model in the binary's compiled catalog - an unknown id
//! is dropped by the engine without a warning and the turn runs as if
//! the flag were absent. `--thinking` rides every exec unless the
//! settings surface turns it off: it gates the emission of `reasoning`
//! parts only and never reaches the provider, so reasoning tokens are
//! billed either way. Auth is env-kind only: `OPENROUTER_API_KEY` on
//! the exec env alone authenticates, and no credential artifact ever
//! exists in the profile.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use async_trait::async_trait;
use serde_json::{Map, Value, json};

use ctx_engine::{
    AccountInfo, AuthStatus, Engine, EngineError, EngineId, ExecSpec, HealthReport, LoginCtx,
    LoginFlow, ModelInfo, OverloadSignal, Profile, ProfileAuth, RateLimitSignal, Sandbox,
    SessionFile, ShadowEntry, TurnEnd, TurnOutcome, TurnParser, TurnSpec, TurnUsage, UsageInfo,
    degraded, proxy_env, unsupported,
};
use ctx_image::config::EngineSettingsConfig;
use ctx_wire::kits::ResolvedKit;
use ctx_wire::profiles::ProfileKind;
use ctx_wire::wire::{AgentReasoning, AgentText, Event, Log, ToolFinished, ToolStarted};

use crate::helpers::strip_ansi;

pub const ENGINE_ID: &str = "opencode";

/// The keys of the `[engines.opencode.settings]` surface.
const SETTINGS_KEYS: [&str; 14] = [
    "deny",
    "disable_bundled_skills",
    "disable_workflows",
    "compaction_auto",
    "compaction_prune",
    "compaction_tail_turns",
    "compaction_preserve_recent_tokens",
    "compaction_reserved",
    "subagent_depth",
    "tool_output_max_lines",
    "tool_output_max_bytes",
    "shell",
    "snapshot",
    "thinking",
];

/// The engine-native settings surface from
/// `[engines.opencode.settings]`: operator-set opencode config keys,
/// rendered into the inline `OPENCODE_CONFIG_CONTENT` JSON beside the
/// adapter's own keys. `deny`, `disable_workflows` (opencode's `task`
/// tool), and `disable_bundled_skills` (its `skill` tool) merge into
/// one `tools` map of `{"<name>": false}` entries; the `compaction_*`
/// and `tool_output_*` keys render as the `compaction` and
/// `tool_output` objects, each carrying only the set fields - the
/// engine ignores unknown keys at every level, so the flat typed keys
/// are the only typo guard. Absent keys
/// leave the inline config unchanged; no default deny list ships.
/// `thinking` is the one argv key: it decides whether the exec carries
/// `--thinking`, on unless set `false`, and never enters the config.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OpencodeSettings {
    deny: Vec<String>,
    disable_bundled_skills: bool,
    disable_workflows: bool,
    compaction_auto: Option<bool>,
    compaction_prune: Option<bool>,
    compaction_tail_turns: Option<u64>,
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
    /// through. The `tool_output_*` values must be greater than zero -
    /// the engine rejects `0` at run time, so config load fails
    /// instead - and `shell` must be non-empty; a well-formed `shell`
    /// value naming a nonexistent path stays unvalidatable, the engine
    /// accepting it and silently falling back to bash.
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
            compaction_prune: config.compaction_prune,
            compaction_tail_turns: config.compaction_tail_turns,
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

    /// Folds the surface into the inline config: the merged `tools`
    /// map (deny entries plus the two switches' tool names, duplicate
    /// names collapsing), the `compaction` and `tool_output` objects
    /// carrying only their set fields, and the scalar keys. An empty
    /// surface adds nothing.
    fn render(&self, config: &mut Value) {
        let mut tools = Map::new();
        for name in &self.deny {
            tools.insert(name.clone(), Value::Bool(false));
        }
        if self.disable_workflows {
            tools.insert("task".to_owned(), Value::Bool(false));
        }
        if self.disable_bundled_skills {
            tools.insert("skill".to_owned(), Value::Bool(false));
        }
        if !tools.is_empty() {
            config["tools"] = Value::Object(tools);
        }
        let compaction: Map<String, Value> = [
            ("auto", self.compaction_auto.map(Value::from)),
            ("prune", self.compaction_prune.map(Value::from)),
            ("tail_turns", self.compaction_tail_turns.map(Value::from)),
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
            config["subagent_depth"] = json!(depth);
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
/// the `OPENCODE_*` levers reroute config, auth, the sqlite store, or
/// permissions out from under the session. `OPENROUTER_API_KEY` stays
/// unreserved - it is the auth surface env-kind profiles exist to set.
const RESERVED_ENV_EXTRA: [&str; 9] = [
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_STATE_HOME",
    "XDG_CACHE_HOME",
    "OPENCODE_AUTH_CONTENT",
    "OPENCODE_CONFIG",
    "OPENCODE_CONFIG_DIR",
    "OPENCODE_DB",
    "OPENCODE_PERMISSION",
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

    fn provider_domains(&self) -> Vec<String> {
        vec!["openrouter.ai".to_owned()]
    }

    fn turn_command(&self, t: &TurnSpec) -> ExecSpec {
        let mut argv = vec![BIN.to_owned()];
        argv.extend(["run", "--format", "json", "--auto", "-m"].map(str::to_owned));
        argv.push(t.model.clone());
        if self.settings.thinking() {
            argv.push("--thinking".to_owned());
        }
        if let Some(effort) = &t.effort {
            argv.push("--variant".to_owned());
            argv.push(effort.clone());
        }
        if let Some(session) = &t.engine_session {
            argv.push("--session".to_owned());
            argv.push(session.clone());
        }
        ExecSpec::Sandbox {
            argv,
            env: opencode_env(&t.model, t.prologue.is_some(), &self.settings),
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
        // No kit surface at the pin, and env auth needs no authored
        // config: the prologue file is the whole set.
        prologue
            .map(|prologue| SessionFile {
                name: PROLOGUE_FILE.to_owned(),
                content: prologue.to_owned(),
            })
            .into_iter()
            .collect()
    }

    fn context_window(&self, model: &str) -> Option<u64> {
        // The stream never reports a window, so config is the only
        // source: the model's nominal context window per slug. None
        // arms no ladder and `context.usage` stays absent - a window
        // is never guessed.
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
        // The model, prologue, and settings arguments shape only
        // values; the key set is fixed.
        opencode_env("", false, &self.settings)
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

    /// Env-kind profiles have no login flow, and the interactive
    /// `auth.json` flows are not offered at the pin.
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

/// The env every opencode exec gets: the profile as `HOME`, the inline
/// config, the pinned disable set, and the loopback proxy bridge.
fn opencode_env(model: &str, prologue: bool, settings: &OpencodeSettings) -> Vec<(String, String)> {
    let mut env = vec![
        ("HOME".to_owned(), PROFILE_HOME.to_owned()),
        (
            "OPENCODE_CONFIG_CONTENT".to_owned(),
            config_content(model, prologue, settings),
        ),
    ];
    env.extend(PINNED_ENV.map(|(k, v)| (k.to_owned(), v.to_owned())));
    env.extend(proxy_env());
    env
}

/// The inline config `OPENCODE_CONFIG_CONTENT` carries, which also
/// suppresses the CLI's config bootstrap write: share and autoupdate
/// pinned off, `small_model` pinned to the turn's model - unpinned,
/// the hidden per-session title-generation request rides a model ctx
/// never chose - `instructions` naming the prologue file when the
/// session authored one, and the `[engines.opencode.settings]`
/// surface's keys.
fn config_content(model: &str, prologue: bool, settings: &OpencodeSettings) -> String {
    let mut config = json!({
        "share": "disabled",
        "autoupdate": false,
        "small_model": model,
    });
    if prologue {
        config["instructions"] = json!([PROLOGUE_CONTAINER]);
    }
    settings.render(&mut config);
    config.to_string()
}

/// The turn's prompt as opencode receives it. A definition's
/// `system_prompt_extra` has no per-agent surface here - the shared
/// prologue file cannot carry per-agent text - so it is prepended to
/// the prompt of any turn that starts a fresh session: the agent's
/// first turn, and the first turn of a fresh-session fallback, where
/// the fresh session discards the history that carried it.
fn effective_prompt(t: &TurnSpec) -> String {
    match (&t.system_prompt_extra, &t.engine_session) {
        (Some(extra), None) => format!("{extra}\n\n{}", t.prompt),
        _ => t.prompt.clone(),
    }
}

/// The `opencode run --format json` stream normalizer; one per turn.
///
/// Two envelope shapes exist and no others: `{type, timestamp,
/// sessionID, part}` and `{type: "error", timestamp, sessionID, error}`.
/// Every event of both shapes carries `sessionID`, so the first event
/// harvests the engine session id whatever the outcome; an event
/// bearing a different id is foreign - excluded from classification
/// and usage settlement, degraded to a log event, never a turn
/// failure. `text` parts arrive whole (no delta stream) and surface as
/// final `agent.text`; `reasoning` parts arrive whole the same way,
/// one `agent.reasoning` per part; `tool_use` parts are emitted once,
/// after the tool already finished, so `tool.started` and
/// `tool.finished` synthesize from the single line. Usage is the
/// element-wise sum over every owned `step_finish`, the summed
/// `reasoning` folding into `output_tokens` beside the summed `output`
/// (reasoning tokens bill at the output rate and are counted outside
/// `output` on the stream); occupancy is the latest owned
/// `step_finish`'s `tokens.total`, a whole-conversation snapshot the
/// standing latest-wins contract takes as-is. The last owned event
/// classifies the turn: a `step_finish` is an engine-decided clean
/// stop whatever its `reason` - the permission stall included, its
/// denial already on the wire as the tool's error - a final `error`
/// is a failure, and anything else leaves the end unclassified for
/// the interrupt and engine-death machinery. An `APIError` with
/// `statusCode` 429 also flags the rate-limit signal, reset instant
/// absent - the typed event carries none - and one at capacity flags
/// the overload signal. A resume against an id the engine store lacks
/// fails pre-network with zero stdout and one stderr line, `Error:
/// Session not found` once ANSI-stripped; the lost-session flag lands
/// only when that line arrives on a stream with no owned stdout
/// events.
#[derive(Debug, Default)]
pub struct OpencodeParser {
    outcome: TurnOutcome,
    usage: UsageSum,
    /// The occupancy snapshot `settle` harvests.
    occupancy: Option<u64>,
    /// Whether stderr carried the failed-resume not-found line;
    /// `finish` folds it into `lost_session` only when no owned
    /// stdout event ever arrived.
    not_found_stderr: bool,
}

/// The failed-resume stderr line, ANSI-stripped: an unknown
/// `--session` id exits 1 with this as the whole of both streams.
const LOST_SESSION_STDERR: &str = "Error: Session not found";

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
            return vec![degraded(line)];
        };
        // Both envelope shapes carry a sessionID; a line without one is
        // outside the stream's vocabulary.
        let Some(session) = record
            .get("sessionID")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
        else {
            return vec![degraded(line)];
        };
        if let Some(owned) = self.outcome.engine_session.as_deref() {
            if owned != session {
                return vec![Event::Log(Log {
                    level: "warn".to_owned(),
                    message: format!("foreign-session engine output: {line}"),
                })];
            }
        } else {
            self.outcome.engine_session = Some(session.to_owned());
        }
        let part = record.get("part").and_then(Value::as_object);
        match record.get("type").and_then(Value::as_str) {
            Some("step_start") => {
                self.outcome.end = None;
                Vec::new()
            }
            Some("text") => {
                self.outcome.end = None;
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
                self.outcome.end = None;
                let summary = part
                    .and_then(|p| p.get("text"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if summary.is_empty() {
                    return Vec::new();
                }
                // `metadata.openrouter.reasoning_details` repeats the
                // text in provider shape; the raw log keeps it.
                vec![Event::AgentReasoning(AgentReasoning {
                    agent_id: String::new(),
                    summary: summary.to_owned(),
                })]
            }
            Some("tool_use") => {
                self.outcome.end = None;
                match part.and_then(tool_pair) {
                    Some(events) => events,
                    None => vec![degraded(line)],
                }
            }
            Some("step_finish") => {
                self.settle(part);
                self.outcome.end = Some(TurnEnd::Completed);
                Vec::new()
            }
            Some("error") => self.fail(record.get("error")),
            _ => {
                // Unknown owned shapes degrade, and as the last owned
                // event still classify truncation under the total rule.
                self.outcome.end = None;
                vec![degraded(line)]
            }
        }
    }

    fn feed_stderr_line(&mut self, line: &str) -> Vec<Event> {
        // stderr is empty on every clean run at the pin; what arrives
        // is ANSI-stripped (the permission auto-reject warning is
        // colored despite TERM=dumb) and surfaces whole - the
        // known-benign suppression list is empty.
        let stripped = strip_ansi(line);
        let line = stripped.trim();
        if line.is_empty() {
            return Vec::new();
        }
        if line == LOST_SESSION_STDERR {
            self.not_found_stderr = true;
        }
        vec![Event::Log(Log {
            level: "warn".to_owned(),
            message: format!("opencode stderr: {line}"),
        })]
    }

    fn engine_session(&self) -> Option<String> {
        self.outcome.engine_session.clone()
    }

    fn occupancy(&self) -> Option<u64> {
        self.occupancy
    }

    fn finish(self: Box<Self>) -> TurnOutcome {
        let mut outcome = self.outcome;
        // A failed resume writes the not-found line and nothing to
        // stdout; the same text on a stream that produced owned
        // events never counts.
        outcome.lost_session = self.not_found_stderr && outcome.engine_session.is_none();
        outcome
    }
}

impl OpencodeParser {
    /// Folds one `step_finish` into the turn's usage sums and restates
    /// the outcome's wire fold: the cache fields count input-side,
    /// `output` and `reasoning` are output-side, and the summed `cost`
    /// rides through - the engine's own arithmetic already prices
    /// reasoning at the output rate.
    fn settle(&mut self, part: Option<&Map<String, Value>>) {
        let tokens = part.and_then(|p| p.get("tokens"));
        let count = |value: Option<&Value>| value.and_then(Value::as_u64).unwrap_or(0);
        let cache = tokens.and_then(|t| t.get("cache"));
        // `tokens.total` is the whole conversation, not this step, so
        // it feeds occupancy (latest wins) and is never summed; a
        // finish without it leaves the last snapshot standing.
        if let Some(total) = tokens.and_then(|t| t.get("total")).and_then(Value::as_u64) {
            self.occupancy = Some(total);
        }
        self.usage.input += count(tokens.and_then(|t| t.get("input")));
        self.usage.output += count(tokens.and_then(|t| t.get("output")));
        self.usage.reasoning += count(tokens.and_then(|t| t.get("reasoning")));
        if let Some(read) = cache.and_then(|c| c.get("read")).and_then(Value::as_u64) {
            *self.usage.cache_read.get_or_insert(0) += read;
        }
        self.usage.cache_write += count(cache.and_then(|c| c.get("write")));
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

    /// Ends the turn failed on an engine-reported `error` event and
    /// logs its name, message, and machine-readable fields. The
    /// provider-verbatim `responseHeaders`/`responseBody` blobs never
    /// reach the typed event; the raw log keeps the line. An
    /// `APIError` with `statusCode` 429 also flags the turn for the
    /// rate-limit policy - status 429 alone, never 5xx or
    /// `isRetryable` - with no reset instant, the event carrying
    /// none. An `APIError` with `statusCode` 529, or a retryable one
    /// with no status whose message names a provider at capacity,
    /// flags the turn for the capacity backoff instead.
    fn fail(&mut self, error: Option<&Value>) -> Vec<Event> {
        self.outcome.end = Some(TurnEnd::Failed);
        let name = error
            .and_then(|e| e.get("name"))
            .and_then(Value::as_str)
            .unwrap_or("UnknownError");
        let field = |key: &str| error.and_then(|e| e.get("data")).and_then(|d| d.get(key));
        let mut message = format!("opencode turn failed: {name}");
        if let Some(text) = field("message")
            .and_then(Value::as_str)
            .filter(|t| !t.is_empty())
        {
            let _ = write!(message, ": {text}");
        }
        let status = field("statusCode").and_then(Value::as_u64);
        let retryable = field("isRetryable").and_then(Value::as_bool);
        let mut detail = Vec::new();
        if let Some(reference) = field("ref").and_then(Value::as_str) {
            detail.push(format!("ref {reference}"));
        }
        if let Some(status) = status {
            detail.push(format!("status {status}"));
        }
        if let Some(retryable) = retryable {
            detail.push(format!("retryable {retryable}"));
        }
        if !detail.is_empty() {
            let _ = write!(message, " ({})", detail.join(", "));
        }
        if name == "APIError" {
            let text = field("message").and_then(Value::as_str).unwrap_or("");
            if status == Some(429) {
                self.outcome.overload = None;
                self.outcome.rate_limit = Some(RateLimitSignal {
                    reset_unix: None,
                    detail: message.clone(),
                });
            } else if status == Some(529)
                || (status.is_none() && retryable == Some(true) && is_capacity_text(text))
            {
                self.outcome.rate_limit = None;
                self.outcome.overload = Some(OverloadSignal {
                    detail: message.clone(),
                });
            }
        }
        vec![Event::Log(Log {
            level: "error".to_owned(),
            message,
        })]
    }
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
/// The part is emitted once, after the tool already finished - no
/// started or running state ever appears on the stream - so both
/// events synthesize from the single line. `None` for a part outside
/// the probed shape.
fn tool_pair(part: &Map<String, Value>) -> Option<Vec<Event>> {
    let call_id = part
        .get("callID")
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
            // A `bash` call reports its exit status as `metadata.exit`.
            let mut ok = true;
            if tool == "bash"
                && let Some(exit) = metadata.get("exit").filter(|exit| exit.is_i64())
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
        // A failed `task` keeps `state.metadata`, the child's
        // `sessionId` included; a rejected call has none.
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

/// The started event's args: the call's own `state.input` - the field
/// set the tool was called with, and the one that survives a rejected
/// call - with the `filePath` of a `write` or `edit` renamed to the
/// normalized `file_path` the lock observer reads.
fn tool_args(tool: &str, state: &Map<String, Value>) -> Value {
    let mut args = state.get("input").cloned().unwrap_or(Value::Null);
    if (tool == "write" || tool == "edit")
        && let Some(object) = args.as_object_mut()
        && let Some(path) = object.remove("filePath")
    {
        object.insert("file_path".to_owned(), path);
    }
    args
}

/// Maps opencode's tool names onto the normalized vocabulary; names
/// arrive lowercase already, and unknown ones pass through lowercased.
fn normalize_tool(name: &str) -> String {
    match name {
        "webfetch" => "web_fetch".to_owned(),
        "todowrite" => "todo_write".to_owned(),
        other => other.to_lowercase(),
    }
}
