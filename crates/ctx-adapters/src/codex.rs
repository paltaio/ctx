//! The codex engine adapter: builds `codex exec` turn execs, the
//! `codex app-server` drive for watched turns, and the session-owned
//! files codex reads from `CODEX_HOME`.
//!
//! Turns run headless with `--dangerously-bypass-approvals-and-sandbox`;
//! the ctx sandbox is the containment. The prompt rides on stdin behind
//! the trailing `-` argument, never argv. First turns pass `--cd
//! /workspace`; a resume must not (`codex exec resume` rejects the
//! flag) and runs in the recorded session's cwd. Exec turns run without
//! subagents, and a thread that ran one never gets them back. The
//! harness prologue has no exec flag: it rides the session-owned
//! `CODEX_HOME/AGENTS.md`, which codex merges as global instructions
//! ahead of any workspace `AGENTS.md`. The turn caps in [`TurnSpec`]
//! have no `codex exec` surface and stay off the argv.
//!
//! A turn a context-budget ladder watches runs `codex app-server`
//! instead: newline-delimited JSON-RPC 2.0 over stdio, spawned per turn
//! and shut down by ctx at turn end, so the runtime-reported model
//! window feeds the gauge, ladder steps steer into the running turn,
//! and the kill backstop interrupts it (see [`CodexAppServerParser`]).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::ops::RangeInclusive;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio_util::sync::CancellationToken;

use ctx_engine::{
    AccountInfo, AuthStatus, Compaction, Engine, EngineError, EngineId, ExecSpec, ForkPrefix,
    HealthReport, InputCap, IoStep, LOGIN_SILENCE_TIMEOUT, LoginCtx, LoginEnv, LoginFlow,
    LoginInputs, LoginIoOutcome, LoginPromptDetail, LoginSink, ModelInfo, NativeEnd, NativeOp,
    NativeQuestion, OverloadSignal, Profile, ProfileAuth, RateLimitSignal, Sandbox, SessionFile,
    ShadowEntry, SilenceDeadline, SteerAdvert, SteerClass, StopCause, TurnCarry, TurnEnd,
    TurnOutcome, TurnParser, TurnSpec, TurnUsage, UsageInfo, credentials_mtime, degraded,
    error_message, line_echoes_value, now_unix_ms, oauth_status, proxy_env, read_credentials_json,
    remove_credentials_file, rfc3339_utc, run_login_scaffold, unsupported, uuid_v4,
};
use ctx_image::cache::CODEX_PIN;
use ctx_image::config::EngineSettingsConfig;
use ctx_sandbox::{ExecHandle, SandboxError, SandboxId, hostwrite};
use ctx_wire::kits::{McpServer, McpTransport, ResolvedKit};
use ctx_wire::profiles::ProfileKind;
use ctx_wire::wire::{
    AgentModelDiverged, AgentReasoning, AgentText, CarryDelivery, Event, Log, QuestionOption,
    QuestionSpec, TaskPhase, TaskUpdate, TaskUsage, ToolFinished, ToolOutput, ToolStarted,
    error_chain,
};

use crate::codex_text::{Lines, error_text, fit_events, fit_op, fit_outcome, shown, split_prefix};
use crate::helpers::{
    days_from_civil, drain_lines, frame, now_unix_secs, set_stop, strip_ansi, turn_usage,
    verification_url,
};

pub const ENGINE_ID: &str = "codex";

/// The [`EngineError::Failed`] of this adapter, in place of the shared
/// one: a message can hold a text of the engine.
fn failed(message: impl Into<String>) -> EngineError {
    ctx_engine::failed(error_text(&message.into()))
}

/// The codex CLI's fixed path inside the sandbox: the pinned version's
/// cache directory mounts read-only at `/ctx/engine-bin/codex`.
const BIN: &str = "/ctx/engine-bin/codex/codex";

/// Everything codex writes under `CODEX_HOME` besides the profile-owned
/// credential artifacts (`auth.json`, `models_cache.json`,
/// `installation_id`).
///
/// The sqlite `-wal`/`-shm` sidecars need no entries: sqlite resolves
/// the main db symlink and creates its journals next to the resolved
/// file, so shadowing the main db is sufficient. The sqlite basenames
/// carry a schema-version suffix tied to the pinned codex; a codex
/// version bump must re-verify these names.
const SHADOW: &[ShadowEntry] = &[
    ShadowEntry::dir("sessions"),
    ShadowEntry::dir("shell_snapshots"),
    ShadowEntry::dir("skills"),
    ShadowEntry::dir("log"),
    ShadowEntry::dir("tmp"),
    ShadowEntry::file("config.toml"),
    ShadowEntry::file("AGENTS.md"),
    ShadowEntry::file("state_5.sqlite"),
    ShadowEntry::file("goals_1.sqlite"),
    ShadowEntry::file("logs_2.sqlite"),
    ShadowEntry::file("memories_1.sqlite"),
    ShadowEntry::file("queue_1.sqlite"),
    ShadowEntry::file("thread_history_1.sqlite"),
    ShadowEntry::file("turn_metadata_1.sqlite"),
    ShadowEntry::dir("thread-writer-locks"),
];

/// The `web_search` mode the authored `config.toml` carries when
/// `[engines.codex.settings]` sets none.
const WEB_SEARCH_DEFAULT: &str = "cached";

/// The modes codex's `web_search` key accepts.
const WEB_SEARCH_MODES: [&str; 4] = ["disabled", "cached", "indexed", "live"];

/// The `model_reasoning_summary` mode the authored `config.toml`
/// carries when `[engines.codex.settings]` sets none. Under codex's
/// own default reasoning summaries come back empty, so the stream
/// feeds no `agent.reasoning`.
const REASONING_SUMMARY_DEFAULT: &str = "detailed";

/// The modes codex's `model_reasoning_summary` key accepts.
const REASONING_SUMMARY_MODES: [&str; 4] = ["auto", "concise", "detailed", "none"];

/// The keys of the `[engines.codex.settings]` surface.
const SETTINGS_KEYS: [&str; 8] = [
    "web_search",
    "model_reasoning_summary",
    "update_plan_enabled",
    "background_terminal_max_timeout",
    "agents_enabled",
    "default_subagent_model",
    "default_subagent_reasoning_effort",
    "max_concurrent_threads_per_session",
];

/// The engine-native settings surface from `[engines.codex.settings]`:
/// operator-set codex config keys, rendered into the session-owned
/// `config.toml` beside the adapter's own lines. `web_search` and
/// `model_reasoning_summary` replace the adapter's default mode lines;
/// `update_plan_enabled` renders as `[tools] update_plan.enabled`;
/// `background_terminal_max_timeout` is
/// codex's top-level key of the same name, in milliseconds; the four
/// `agents` knobs render into one `[agents]` table, and `codex exec`
/// turns run without subagents whatever it says. Absent keys leave the
/// authored file unchanged.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CodexSettings {
    web_search: Option<String>,
    model_reasoning_summary: Option<String>,
    update_plan_enabled: Option<bool>,
    background_terminal_max_timeout: Option<u64>,
    agents_enabled: Option<bool>,
    default_subagent_model: Option<String>,
    default_subagent_reasoning_effort: Option<String>,
    max_concurrent_threads_per_session: Option<u64>,
}

impl CodexSettings {
    /// Validates and builds the surface from `[engines.codex.settings]`.
    /// A key another engine's surface owns is refused naming this
    /// engine; `web_search` and `model_reasoning_summary` must each
    /// name one of codex's modes; the subagent model and
    /// reasoning-effort strings must be non-empty (the engine accepts
    /// arbitrary effort strings, so no value list applies).
    ///
    /// # Errors
    ///
    /// Returns the rejected key's failure, for the caller to fail
    /// config load with.
    pub fn from_config(config: &EngineSettingsConfig) -> Result<Self, String> {
        for key in config.set_keys() {
            if !SETTINGS_KEYS.contains(&key) {
                return Err(format!(
                    "[engines.codex.settings] key {key:?} is not a codex settings key"
                ));
            }
        }
        if let Some(mode) = &config.web_search
            && !WEB_SEARCH_MODES.contains(&mode.as_str())
        {
            return Err(format!(
                "[engines.codex.settings] web_search {mode:?} is not one of \
                 disabled, cached, indexed, live"
            ));
        }
        if let Some(mode) = &config.model_reasoning_summary
            && !REASONING_SUMMARY_MODES.contains(&mode.as_str())
        {
            return Err(format!(
                "[engines.codex.settings] model_reasoning_summary {mode:?} is not one of \
                 auto, concise, detailed, none"
            ));
        }
        for (key, value) in [
            ("default_subagent_model", &config.default_subagent_model),
            (
                "default_subagent_reasoning_effort",
                &config.default_subagent_reasoning_effort,
            ),
        ] {
            if value.as_deref() == Some("") {
                return Err(format!(
                    "[engines.codex.settings] {key} must be a non-empty string"
                ));
            }
        }
        Ok(Self {
            web_search: config.web_search.clone(),
            model_reasoning_summary: config.model_reasoning_summary.clone(),
            update_plan_enabled: config.update_plan_enabled,
            background_terminal_max_timeout: config.background_terminal_max_timeout,
            agents_enabled: config.agents_enabled,
            default_subagent_model: config.default_subagent_model.clone(),
            default_subagent_reasoning_effort: config.default_subagent_reasoning_effort.clone(),
            max_concurrent_threads_per_session: config.max_concurrent_threads_per_session,
        })
    }

    /// Appends the surface's `[agents]` and `[tools]` tables; a table
    /// none of whose keys are set is not written.
    fn write_tables(&self, out: &mut String) {
        if self.agents_enabled.is_some()
            || self.default_subagent_model.is_some()
            || self.default_subagent_reasoning_effort.is_some()
            || self.max_concurrent_threads_per_session.is_some()
        {
            out.push_str("\n[agents]\n");
            if let Some(on) = self.agents_enabled {
                let _ = writeln!(out, "enabled = {on}");
            }
            if let Some(model) = &self.default_subagent_model {
                let _ = writeln!(out, "default_subagent_model = {}", toml_string(model));
            }
            if let Some(effort) = &self.default_subagent_reasoning_effort {
                let _ = writeln!(
                    out,
                    "default_subagent_reasoning_effort = {}",
                    toml_string(effort)
                );
            }
            if let Some(cap) = self.max_concurrent_threads_per_session {
                let _ = writeln!(out, "max_concurrent_threads_per_session = {cap}");
            }
        }
        if let Some(on) = self.update_plan_enabled {
            out.push_str("\n[tools]\n");
            let _ = writeln!(out, "update_plan = {{ enabled = {on} }}");
        }
    }
}

/// The provider endpoint an env-kind profile without a base-URL key
/// routes to.
const DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";

/// The credential artifact a login writes into the profile.
const AUTH_FILE: &str = "auth.json";

/// The model-catalog cache the app-server's `model/list` fetch writes
/// beside `auth.json`; the profile's copy is a real file, never a
/// shadow-home symlink, so it is host-readable at the profile path.
const MODELS_CACHE_FILE: &str = "models_cache.json";

/// The hosts a login flow's device or key exchange may reach: the
/// disposable login sandbox's whole egress allowlist.
const AUTH_DOMAINS: [&str; 3] = ["auth.openai.com", "api.openai.com", "chatgpt.com"];

/// The `[features]` table of the authored `config.toml`: what codex has on
/// by default and a turn runs without.
///
/// - `unbounded_connection_retries` never ends a turn behind an
///   unreachable endpoint or a refused proxy.
/// - `instant_interrupt` drops the answer in progress, whose text is
///   already on the stream, when a steer arrives.
/// - `goals` keeps `codex exec` running past the turn's end.
/// - `omit_skill_descriptions` lists kit skills by name alone.
/// - `plugins` contacts github.com, api.github.com, and chatgpt.com at
///   every start and writes `.tmp` into the profile.
const FEATURES: &str = "
[features]
unbounded_connection_retries = false
instant_interrupt = false
goals = false
omit_skill_descriptions = false
plugins = false
";

/// What the operator is told alongside the device-auth URL and code.
const DEVICE_INSTRUCTIONS: &str =
    "Open the link, enter the code, and approve the login in the browser.";

/// What the operator is told on an API-key login.
const API_KEY_INSTRUCTIONS: &str = "Paste the API key below.";

/// Total bound on one app-server query, spawn to response.
const QUERY_TIMEOUT: Duration = Duration::from_secs(30);

/// The grace an answered app-server gets to exit on stdin EOF before
/// the kill.
const QUERY_EXIT_GRACE: Duration = Duration::from_secs(2);

/// How long a fetched rate-limit reading is served from cache before a
/// profile's next read spawns a fresh query. A failed query is
/// remembered for the same span: within it the profile is not
/// re-spawned, and callers get the last good reading when one exists or
/// the remembered error otherwise. The window is short because the
/// reading moves with every turn and the query spends no model tokens -
/// what it bounds is the app-server spawn behind each read.
const USAGE_WINDOW: Duration = Duration::from_mins(1);

/// Host env overrides that could reroute an app-server query's auth
/// away from the seeded credential copy; stripped from the spawn so
/// the disposable home's `auth.json` is the only credential source.
const QUERY_ENV_STRIP: [&str; 3] = ["OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL"];

/// The most model pages one listing follows before giving up; a cursor
/// that never exhausts is an engine bug, not a reason to loop.
const MODELS_MAX_PAGES: usize = 16;

/// Codex rejects a single input over this many characters, regardless
/// of its token count.
const INPUT_CAP: InputCap = InputCap::Chars(1_048_576);

/// The rollout root under the session's engine-state dir: codex's
/// `sessions/` date tree, one JSONL rollout per thread.
const ROLLOUT_ROOT: &str = "sessions";

/// How many directory levels the rollout scan descends below the root:
/// rollouts sit at `YYYY/MM/DD/`, and nothing codex writes nests deeper.
const ROLLOUT_TREE_DEPTH: usize = 3;

/// The rollout filename tail naming a thread. The full name is
/// `rollout-<timestamp>-<thread-id>.jsonl`, and the timestamp is the
/// thread's creation time - not derivable from the id, which is why
/// resolution scans for this tail instead of composing a path.
fn rollout_suffix(native_id: &str) -> String {
    format!("-{native_id}.jsonl")
}

/// Collects every rollout under `dir` whose filename names the thread,
/// as paths relative to the engine-state dir, descending at most
/// `depth` directory levels. Unreadable directories contribute nothing.
fn collect_rollouts(dir: &Path, rel: &Path, suffix: &str, depth: usize, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        if kind.is_dir() {
            if depth > 0 {
                collect_rollouts(&entry.path(), &rel.join(name), suffix, depth - 1, out);
            }
        } else if kind.is_file() && name.starts_with("rollout-") && name.ends_with(suffix) {
            out.push(rel.join(name));
        }
    }
}

/// The codex engine adapter.
#[derive(Debug, Clone, Default)]
pub struct CodexEngine {
    /// The engine-native settings surface rendered into every session's
    /// `config.toml`; empty unless config sets it.
    settings: CodexSettings,
    /// The wiring login flows run against, and where app-server queries
    /// resolve the pinned binary; without it both are unsupported.
    login: Option<LoginEnv>,
    /// Overrides the pinned binary usage and model queries spawn; tests
    /// point it at a scripted stand-in.
    app_server_bin: Option<PathBuf>,
    /// Overrides [`USAGE_WINDOW`]; tests shrink it.
    usage_window: Option<Duration>,
    /// Serializes and caches usage queries across all clones so
    /// callers cannot race into parallel spawns; only a cancelled
    /// caller's detached query may briefly overlap the next one.
    usage_gate: Arc<UsageGate>,
}

/// The shared throttle behind [`CodexEngine::usage`]: callers
/// serialize on the gate, with a per-profile cache read back within
/// [`USAGE_WINDOW`]. Failed queries are cached for the same window, so
/// a profile that cannot be read is not re-spawned on every call. The
/// mutex is `tokio`'s because the guarded section awaits the
/// query - that is what serializes callers. A caller cancelled
/// mid-query drops the guard while its query finishes detached (see
/// [`app_server_query`]), so that query may briefly overlap the next
/// caller's spawn.
#[derive(Debug, Default)]
struct UsageGate {
    inner: tokio::sync::Mutex<GateState>,
}

#[derive(Debug, Default)]
struct GateState {
    /// Last good reading per profile key.
    cache: HashMap<String, CachedUsage>,
    /// Last failed query per profile key. Cleared by the next
    /// successful query.
    errors: HashMap<String, UsageFailure>,
}

/// One cached usage reading.
#[derive(Debug)]
struct CachedUsage {
    /// When the reading was fetched.
    at: Instant,
    /// The credential artifact's mtime once the query settled (its
    /// token-refresh copy-back included), `None` when it was
    /// unreadable. A login or logout moves the mtime and expires the
    /// entry: another account's quota must not serve from cache.
    credentials_mtime: Option<SystemTime>,
    info: UsageInfo,
}

/// One remembered usage-query failure.
#[derive(Debug)]
struct UsageFailure {
    /// When the query failed.
    at: Instant,
    /// The credential artifact's mtime when the query failed, `None`
    /// when it was unreadable. A fresh login rewrites the file, and the
    /// changed mtime expires the entry early: renewed credentials
    /// deserve a fresh attempt.
    credentials_mtime: Option<SystemTime>,
    /// The failure message the error is rebuilt from.
    message: String,
}

impl CodexEngine {
    /// Builds the codex adapter.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the engine-native settings surface from
    /// `[engines.codex.settings]`.
    #[must_use]
    pub fn with_settings(mut self, settings: CodexSettings) -> Self {
        self.settings = settings;
        self
    }

    /// Arms login flows with the core wiring they run against.
    #[must_use]
    pub fn with_login(mut self, env: LoginEnv) -> Self {
        self.login = Some(env);
        self
    }

    /// Points app-server queries at `bin` instead of the pinned binary.
    #[doc(hidden)]
    #[must_use]
    pub fn with_app_server_binary(mut self, bin: PathBuf) -> Self {
        self.app_server_bin = Some(bin);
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

    /// The binary an app-server query for `op` spawns: the test
    /// override when set, otherwise the pinned binary's host-cache
    /// path, fetched into the cache when missing; unsupported without
    /// the core wiring that names the pin.
    async fn query_binary(&self, op: &str) -> Result<PathBuf, EngineError> {
        if let Some(bin) = &self.app_server_bin {
            return Ok(bin.clone());
        }
        let Some(env) = &self.login else {
            return Err(unsupported(op));
        };
        env.binaries
            .ensure("codex", &env.version, |line| {
                tracing::debug!(line, "query binary fetch");
            })
            .await
            .map_err(|e| failed(error_chain(&e)))?;
        Ok(env.binaries.binary_path("codex", &env.version))
    }
}

#[async_trait]
impl Engine for CodexEngine {
    fn id(&self) -> EngineId {
        EngineId::new(ENGINE_ID)
    }

    /// The built-in pin itself: the argv, the authored config, and the
    /// shadow entries fit that version and no older one.
    fn min_version(&self) -> Option<&'static str> {
        Some(CODEX_PIN)
    }

    fn steer_advert(&self) -> SteerAdvert {
        // Both target kinds ride `turn/steer` on the app-server drive:
        // the watched thread for the main agent, the child's own thread
        // for a native node with an in-flight turn.
        SteerAdvert {
            main: Some(SteerClass::Injected),
            native: Some(SteerClass::Injected),
        }
    }

    fn turn_steer(&self, t: &TurnSpec) -> SteerAdvert {
        // `turn/steer` exists only on the app-server drive; an
        // unwatched `exec` turn has no mid-turn channel, so its steers
        // degrade to the queue.
        if t.watched {
            self.steer_advert()
        } else {
            SteerAdvert::default()
        }
    }

    fn provider_domains(&self) -> Vec<String> {
        ["api.openai.com", "chatgpt.com", "auth.openai.com"]
            .map(str::to_owned)
            .to_vec()
    }

    fn turn_command(&self, t: &TurnSpec) -> ExecSpec {
        if t.watched {
            return app_server_command(t);
        }
        let mut argv = vec![BIN.to_owned(), "exec".to_owned()];
        match t.engine_session.as_deref() {
            // `exec resume` rejects `--cd`; the resumed session's
            // recorded cwd applies instead.
            Some(session) => {
                argv.push("resume".to_owned());
                argv.push(session.to_owned());
                argv.extend(["--json", "--skip-git-repo-check"].map(str::to_owned));
            }
            None => {
                argv.extend(
                    ["--json", "--skip-git-repo-check", "--cd", "/workspace"].map(str::to_owned),
                );
            }
        }
        argv.push("--dangerously-bypass-approvals-and-sandbox".to_owned());
        argv.push("--model".to_owned());
        argv.push(t.model.clone());
        // Codex knows none|minimal|low|medium|high|xhigh|max|ultra|
        // persistent and passes any other name through as a custom effort.
        if let Some(effort) = &t.effort {
            argv.extend(["--effort".to_owned(), effort.clone()]);
        }
        // `codex exec` exits with the model's answer and drops the results
        // of subagents that still run, so it gets no agent tools. The
        // thread keeps that choice on every later turn, on either drive.
        // `exec resume` rejects the flag but takes the config key.
        if t.engine_session.is_some() {
            argv.extend(["-c", "agents.enabled=false"].map(str::to_owned));
        } else {
            argv.push("--no-subagents".to_owned());
        }
        // The trailing `-` takes the prompt from stdin.
        argv.push("-".to_owned());
        ExecSpec::Sandbox {
            argv,
            env: codex_env(),
            cwd: Some("/workspace".to_owned()),
            stdin: Some(effective_prompt(t)),
            interactive: false,
            tty: false,
        }
    }

    fn parser(&self) -> Box<dyn TurnParser> {
        Box::new(CodexParser::default())
    }

    fn turn_parser(&self, t: &TurnSpec) -> Box<dyn TurnParser> {
        if t.watched {
            Box::new(CodexAppServerParser::new(t))
        } else {
            Box::new(CodexParser::new(t))
        }
    }

    fn runtime_window(&self) -> bool {
        true
    }

    /// Codex caps live usable input below the advertised window; the
    /// figure lives in the profile's models cache, refreshed through one
    /// `model/list` query when the cache is missing or lacks the model.
    /// Never fatal: any failure leaves the window unknown.
    async fn usable_window(&self, model: &str, p: &Profile) -> Option<u64> {
        if let Ok(bytes) = tokio::fs::read(p.dir.join(MODELS_CACHE_FILE)).await
            && let Some(usable) = cache_usable_window(&bytes, model)
        {
            return Some(usable);
        }
        let bin = self.query_binary("usable_window").await.ok()?;
        let bytes = refresh_models_cache(&bin, &p.dir).await.ok()?;
        cache_usable_window(&bytes, model)
    }

    fn input_cap(&self) -> Option<InputCap> {
        Some(INPUT_CAP)
    }

    fn extra_in_prompt(&self) -> bool {
        true
    }

    fn shadow_entries(&self) -> &'static [ShadowEntry] {
        SHADOW
    }

    fn session_files(
        &self,
        prologue: Option<&str>,
        kit: Option<&ResolvedKit>,
        auth: &ProfileAuth,
    ) -> Vec<SessionFile> {
        let provider = (auth.kind == ProfileKind::Env)
            .then(|| provider_entry(self.required_auth_keys(), self.base_url_keys(), &auth.env));
        let mut files = vec![SessionFile {
            name: "config.toml".to_owned(),
            content: config_toml(&self.settings, kit, provider.as_ref()),
        }];
        if let Some(prologue) = prologue {
            files.push(SessionFile {
                name: "AGENTS.md".to_owned(),
                content: prologue.to_owned(),
            });
        }
        files
    }

    fn kit_skills_dir(&self, _kit_name: &str) -> Option<String> {
        Some("skills".to_owned())
    }

    /// Resolution scans the date tree for the thread's filename tail.
    /// When several rollouts name the same thread the greatest relative
    /// path wins - the zero-padded date components and the timestamp
    /// prefix make lexicographic order chronological, so the pick is
    /// the newest rollout, deterministically.
    fn fork_transcript(&self, state_dir: &Path, native_id: &str) -> Option<PathBuf> {
        let suffix = rollout_suffix(native_id);
        let mut matches = Vec::new();
        collect_rollouts(
            &state_dir.join(ROLLOUT_ROOT),
            Path::new(ROLLOUT_ROOT),
            &suffix,
            ROLLOUT_TREE_DEPTH,
            &mut matches,
        );
        matches.into_iter().max()
    }

    /// Plants the rollout alone, at its preserved date-tree path and
    /// filename: codex resumes a thread from the filesystem, so the
    /// fork's empty sqlite state needs no rows.
    fn plant_fork(&self, prefix: &ForkPrefix, dst_state_dir: &Path) -> Result<String, EngineError> {
        crate::plant::plant_prefix(prefix, dst_state_dir)
    }

    fn guard_verified(&self) -> bool {
        true
    }

    fn reserved_env_keys(&self) -> Vec<String> {
        codex_env().into_iter().map(|(key, _)| key).collect()
    }

    // Declaration order is contract: env-kind auth names the first key
    // present non-empty in its provider entry.
    fn required_auth_keys(&self) -> &'static [&'static str] {
        &["OPENAI_API_KEY", "CODEX_API_KEY"]
    }

    fn base_url_keys(&self) -> &'static [&'static str] {
        &["OPENAI_BASE_URL"]
    }

    async fn login(&self, l: LoginCtx<'_>) -> Result<LoginFlow, EngineError> {
        let method = match l.method {
            "device-auth" => LoginMethod::DeviceAuth,
            "api-key" => LoginMethod::ApiKey,
            other => return Err(unsupported(&format!("login method {other}"))),
        };
        let Some(env) = self.login.clone() else {
            return Err(unsupported("login"));
        };
        // The sandbox mounts the pinned binary's cache directory, so a
        // missing version is fetched here; a failed fetch fails the
        // login request.
        let binary_dir = env
            .binaries
            .ensure("codex", &env.version, |line| {
                tracing::debug!(line, "login binary fetch");
            })
            .await
            .map_err(|e| failed(error_chain(&e)))?;
        let profile_dir = l.profile.dir.clone();
        let events = l.events;
        let mut input = l.input;
        let cancel = l.cancel;
        Ok(LoginFlow {
            task: Box::pin(async move {
                run_login_flow(
                    &env,
                    method,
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
        let path = p.dir.join(AUTH_FILE);
        let Some(auth) = read_credentials_json::<AuthFile>(&path).await? else {
            return Ok(AuthStatus::Unauthenticated);
        };
        // An API key does not expire; it authenticates even when stale
        // ChatGPT tokens sit alongside it.
        if auth
            .openai_api_key
            .as_deref()
            .is_some_and(|k| !k.is_empty())
        {
            return Ok(AuthStatus::Authenticated);
        }
        let Some(tokens) = auth.tokens else {
            return Ok(AuthStatus::Unauthenticated);
        };
        let lapsed = tokens
            .id_token
            .as_deref()
            .and_then(jwt_expiry_secs)
            .is_some_and(|exp| exp <= now_unix_secs());
        Ok(oauth_status(lapsed, tokens.refresh_token.as_deref()))
    }

    async fn account(&self, p: &Profile) -> AccountInfo {
        let Ok(Some(auth)) = read_credentials_json::<AuthFile>(&p.dir.join(AUTH_FILE)).await else {
            return AccountInfo::default();
        };
        auth.tokens
            .and_then(|tokens| tokens.id_token)
            .as_deref()
            .map(jwt_account)
            .unwrap_or_default()
    }

    async fn models(&self, p: &Profile) -> Result<Vec<ModelInfo>, EngineError> {
        let bin = self.query_binary("models").await?;
        fetch_models(&bin, &p.dir).await
    }

    async fn usage(&self, p: &Profile) -> Result<UsageInfo, EngineError> {
        let key = p.dir.to_string_lossy().into_owned();
        let auth_path = p.dir.join(AUTH_FILE);
        // Holding the gate across the query is deliberate: concurrent
        // callers queue here instead of spawning app-servers in
        // parallel, and the winner's reading serves the rest.
        let mut state = self.usage_gate.inner.lock().await;
        let mtime = credentials_mtime(&auth_path).await;
        if let Some(cached) = state.cache.get(&key)
            && cached.credentials_mtime == mtime
            && cached.at.elapsed() < self.cache_window()
        {
            return Ok(cached.info.clone());
        }
        // A failure within the window is also served from cache: the
        // last good reading when one exists, the remembered error
        // otherwise. Either way nothing spawns.
        if let Some(failure) = state.errors.get(&key)
            && failure.credentials_mtime == mtime
            && failure.at.elapsed() < self.cache_window()
        {
            return match state.cache.get(&key) {
                Some(cached) if cached.credentials_mtime == mtime => Ok(cached.info.clone()),
                _ => Err(failed(failure.message.clone())),
            };
        }
        let result = match self.query_binary("usage").await {
            Ok(bin) => app_server_query(
                &bin,
                &p.dir,
                "account/rateLimits/read",
                json!({"excludeResetCreditDetails": true}),
            )
            .await
            .map(without_account_fields),
            // Missing wiring is config absence, not a query outcome; it
            // is never memoized and keeps its variant on every call.
            Err(e @ EngineError::Unsupported { .. }) => return Err(e),
            Err(e) => Err(e),
        };
        match result {
            Ok(detail) => {
                state.errors.remove(&key);
                let info = UsageInfo {
                    detail,
                    fetched_at: now_unix_ms(),
                };
                // The mtime is read after the query, so a token refresh
                // the query copied back does not expire its own reading.
                let entry = CachedUsage {
                    at: Instant::now(),
                    credentials_mtime: credentials_mtime(&auth_path).await,
                    info: info.clone(),
                };
                state.cache.insert(key, entry);
                Ok(info)
            }
            Err(e) => {
                let failure = UsageFailure {
                    at: Instant::now(),
                    credentials_mtime: credentials_mtime(&auth_path).await,
                    message: error_message(&e),
                };
                state.errors.insert(key.clone(), failure);
                // A failed re-read still serves the last good reading;
                // the error surfaces only when nothing was cached.
                match state.cache.get(&key) {
                    Some(cached) if cached.credentials_mtime == mtime => Ok(cached.info.clone()),
                    _ => Err(e),
                }
            }
        }
    }

    async fn logout(&self, p: &Profile) -> Result<(), EngineError> {
        remove_credentials_file(&p.dir.join(AUTH_FILE)).await?;
        // The gate's cached reading and remembered failure came from
        // the removed credentials; drop them so a later usage read
        // queries fresh instead of reporting a logged-out profile's
        // quota.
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

/// A rate-limit reading with the backend's account id and upsell
/// banner removed; neither reaches the usage surface.
fn without_account_fields(mut detail: Value) -> Value {
    if let Some(fields) = detail.as_object_mut() {
        fields.remove("accountId");
        fields.remove("rateLimitUpsell");
    }
    detail
}

/// The env every codex exec gets: the profile as home, the loopback
/// proxy bridge, and UTC as the local zone, the one [`retry_reset`]
/// reads the usage-limit copy's reset time in.
fn codex_env() -> Vec<(String, String)> {
    let mut env = vec![("CODEX_HOME".to_owned(), "/ctx/profile/codex".to_owned())];
    env.extend(proxy_env());
    env.push(("TZ".to_owned(), "UTC".to_owned()));
    env
}

/// The routing an env-kind profile's authored provider table carries.
/// Codex's built-in provider neither attaches env auth nor honors a
/// base-URL env var, so env auth only works through a provider entry;
/// `env_key` indirection keeps the key's value out of the config.
struct ProviderEntry {
    env_key: String,
    base_url: String,
}

/// Resolves an env-kind profile's provider routing: `env_key` names
/// the first declared auth key present non-empty in the merged env -
/// the presence test env-kind auth status uses - falling back to the
/// first declared key, so a keyless profile fails codex's pre-flight
/// missing-variable check with no network traffic; `base_url` is the
/// merged env's base-URL value verbatim, never path-normalized, else
/// the default endpoint.
fn provider_entry(
    auth_keys: &[&str],
    base_url_keys: &[&str],
    env: &BTreeMap<String, String>,
) -> ProviderEntry {
    let env_key = auth_keys
        .iter()
        .find(|key| env.get(**key).is_some_and(|value| !value.is_empty()))
        .or_else(|| auth_keys.first())
        .copied()
        .unwrap_or_default()
        .to_owned();
    let base_url = base_url_keys
        .iter()
        .find_map(|key| env.get(*key).filter(|value| !value.is_empty()))
        .cloned()
        .unwrap_or_else(|| DEFAULT_BASE_URL.to_owned());
    ProviderEntry { env_key, base_url }
}

/// The authored `config.toml`: the `web_search` and
/// `model_reasoning_summary` modes (the settings surface's, else the
/// adapter defaults), the login-shell switch, any settings-set
/// top-level keys, the provider selection and its
/// `[model_providers.ctx]` table for an env-kind profile, the
/// `[features]` table, the settings surface's `[agents]` and `[tools]`
/// tables, then one `mcp_servers` table per kit MCP server in
/// manifest order - the stdio shape (`command`/`args`/`env`) or the
/// streamable-http shape (`url`/`http_headers`), matching codex's
/// `McpServerTransportConfig` vocabulary.
fn config_toml(
    settings: &CodexSettings,
    kit: Option<&ResolvedKit>,
    provider: Option<&ProviderEntry>,
) -> String {
    let mut out = String::new();
    // Top-level keys must precede any table.
    let _ = writeln!(
        out,
        "web_search = {}",
        toml_string(settings.web_search.as_deref().unwrap_or(WEB_SEARCH_DEFAULT))
    );
    let _ = writeln!(
        out,
        "model_reasoning_summary = {}",
        toml_string(
            settings
                .model_reasoning_summary
                .as_deref()
                .unwrap_or(REASONING_SUMMARY_DEFAULT)
        )
    );
    // A login shell reads /etc/profile, which sets `PATH` anew.
    out.push_str("allow_login_shell = false\n");
    if let Some(ms) = settings.background_terminal_max_timeout {
        let _ = writeln!(out, "background_terminal_max_timeout = {ms}");
    }
    if let Some(provider) = provider {
        out.push_str("model_provider = \"ctx\"\n");
        out.push_str("\n[model_providers.ctx]\nname = \"ctx\"\n");
        let _ = writeln!(out, "base_url = {}", toml_string(&provider.base_url));
        let _ = writeln!(out, "env_key = {}", toml_string(&provider.env_key));
        out.push_str("wire_api = \"responses\"\n");
    }
    out.push_str(FEATURES);
    settings.write_tables(&mut out);
    let Some(kit) = kit else {
        return out;
    };
    for server in &kit.manifest.mcp {
        write_mcp_server(&mut out, server);
    }
    out
}

/// Appends one server's `[mcp_servers.<name>]` table, with its `env` or
/// `http_headers` map as a subtable when non-empty.
fn write_mcp_server(out: &mut String, server: &McpServer) {
    let key = toml_key(&server.name);
    let _ = writeln!(out, "\n[mcp_servers.{key}]");
    match server.transport {
        McpTransport::Stdio => {
            let command = server.command.as_deref().unwrap_or_default();
            let _ = writeln!(out, "command = {}", toml_string(command));
            if !server.args.is_empty() {
                let args: Vec<String> = server.args.iter().map(|a| toml_string(a)).collect();
                let _ = writeln!(out, "args = [{}]", args.join(", "));
            }
            write_toml_map(out, &format!("mcp_servers.{key}.env"), &server.env);
        }
        McpTransport::Http => {
            let url = server.url.as_deref().unwrap_or_default();
            let _ = writeln!(out, "url = {}", toml_string(url));
            write_toml_map(
                out,
                &format!("mcp_servers.{key}.http_headers"),
                &server.headers,
            );
        }
    }
}

/// Appends `[<table>]` with one key per map entry; nothing for an empty
/// map.
fn write_toml_map(out: &mut String, table: &str, map: &BTreeMap<String, String>) {
    if map.is_empty() {
        return;
    }
    let _ = writeln!(out, "\n[{table}]");
    for (name, value) in map {
        let _ = writeln!(out, "{} = {}", toml_key(name), toml_string(value));
    }
}

/// A map or table key: bare when TOML allows it, quoted otherwise.
fn toml_key(name: &str) -> String {
    let bare = !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
    if bare {
        name.to_owned()
    } else {
        toml_string(name)
    }
}

/// A TOML basic string literal, escaped per the TOML spec.
fn toml_string(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for c in value.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{8}' => out.push_str("\\b"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\u{c}' => out.push_str("\\f"),
            '\r' => out.push_str("\\r"),
            c if (c as u32) < 0x20 || c == '\u{7f}' => {
                let _ = write!(out, "\\u{:04X}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// The JSON-RPC id of the `initialize` request.
const INIT_ID: u64 = 1;

/// The JSON-RPC id of the `thread/start` or `thread/resume` request.
const THREAD_REQ_ID: u64 = 2;

/// The JSON-RPC id of the `turn/start` request.
const TURN_REQ_ID: u64 = 3;

/// The JSON-RPC id of the `thread/inject_items` request delivering an
/// engine-switch carry.
const CARRY_INJECT_ID: u64 = 4;

/// The JSON-RPC id of the `turn/interrupt` request.
const INTERRUPT_REQ_ID: u64 = 9;

/// The JSON-RPC id of the single request an app-server query writes;
/// each query rides its own app-server process, so the id space is
/// fresh.
const QUERY_REQ_ID: u64 = 2;

/// `turn/steer` requests carry `STEER_ID_BASE + step`, so an ack maps
/// back to the ladder step it delivered.
const STEER_ID_BASE: u64 = 100;

/// `turn/steer` and idle `turn/start` requests injecting `session.steer`
/// text carry `INJECT_ID_BASE + n`. Their delivery is confirmed only
/// when codex emits the matching `userMessage` item.
const INJECT_ID_BASE: u64 = 1_000_000;

/// Empty-input `turn/start` requests waking an idle parent to receive
/// finished subagent results carry `NUDGE_ID_BASE + n`.
const NUDGE_ID_BASE: u64 = 2_000_000;

/// The turn's prompt as codex receives it. A definition's
/// `system_prompt_extra` has no per-agent system-prompt surface on
/// codex - the shared `AGENTS.md` cannot carry per-agent text - so it
/// is prepended to the prompt of any turn that starts a fresh thread:
/// the agent's first turn, and the first turn of a lost-thread fresh
/// resume, where the fresh thread discards the history that carried it.
fn effective_prompt(t: &TurnSpec) -> String {
    match fresh_thread_extra(t) {
        Some(extra) => format!("{extra}\n\n{}", t.prompt),
        None => t.prompt.clone(),
    }
}

/// The definition's `system_prompt_extra` when the turn starts a fresh
/// thread, where the prompt opens with it.
fn fresh_thread_extra(t: &TurnSpec) -> Option<&str> {
    match (&t.system_prompt_extra, &t.engine_session) {
        (Some(extra), None) => Some(extra),
        _ => None,
    }
}

/// The `thread/inject_items` items delivering a carry: one `user`
/// message whose single `input_text` part is the carry text.
fn carry_items(text: &str) -> Value {
    json!([{
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": text}],
    }])
}

/// Checks inject items against the one shape a carry may take, naming
/// the first failed check: exactly one `user` `message` item holding
/// exactly one `input_text` part whose text is non-empty, equal to the
/// carry, and within `cap`. codex acknowledges items it then
/// drops, so nothing else is ever sent.
fn check_carry_items(items: &Value, carry: &str, cap: InputCap) -> Result<(), &'static str> {
    let [item] = items.as_array().map(Vec::as_slice).unwrap_or_default() else {
        return Err("not exactly one item");
    };
    if item.get("type").and_then(Value::as_str) != Some("message") {
        return Err("the item is not a message");
    }
    if item.get("role").and_then(Value::as_str) != Some("user") {
        return Err("the item role is not user");
    }
    let [part] = item
        .get("content")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default()
    else {
        return Err("not exactly one content part");
    };
    if part.get("type").and_then(Value::as_str) != Some("input_text") {
        return Err("the content part is not input_text");
    }
    let text = part.get("text").and_then(Value::as_str).unwrap_or_default();
    if text.is_empty() {
        return Err("the text is empty");
    }
    if text != carry {
        return Err("the text differs from the carry");
    }
    if !cap.holds(text) {
        return Err("the text exceeds the input cap");
    }
    Ok(())
}

/// The watched-turn exec: `codex app-server` on stdio, the handshake and
/// thread request pipelined on stdin, stdin held open for the drive.
/// The server never exits on its own; the turn task shuts it down by
/// closing stdin once the parser reports the turn over.
fn app_server_command(t: &TurnSpec) -> ExecSpec {
    let handshake = frame(
        Some(INIT_ID),
        "initialize",
        Some(json!({"clientInfo": {"name": "ctx", "version": env!("CARGO_PKG_VERSION")}})),
    );
    let initialized = frame(None, "initialized", None);
    // Headless: approvals never surface and codex's own sandbox layer
    // stays off - the ctx sandbox is the containment, exactly as on the
    // exec path's bypass flag.
    let thread = match t.engine_session.as_deref() {
        Some(session) => {
            let mut params = json!({
                "threadId": session,
                "approvalPolicy": "never",
                "sandbox": "danger-full-access",
                "excludeTurns": true,
            });
            // The thread keeps the effort of its last turn, and `turn/start`
            // cannot clear it. Naming the model resets it to the default.
            if t.effort.is_none() {
                params["model"] = json!(t.model);
            }
            frame(Some(THREAD_REQ_ID), "thread/resume", Some(params))
        }
        None => frame(
            Some(THREAD_REQ_ID),
            "thread/start",
            Some(json!({
                "cwd": "/workspace",
                "model": t.model,
                "approvalPolicy": "never",
                "sandbox": "danger-full-access",
            })),
        ),
    };
    ExecSpec::Sandbox {
        argv: vec![BIN.to_owned(), "app-server".to_owned()],
        env: codex_env(),
        cwd: Some("/workspace".to_owned()),
        stdin: Some(format!("{handshake}\n{initialized}\n{thread}\n")),
        interactive: true,
        tty: false,
    }
}

/// One request against `codex app-server`, spawned host-side: the
/// handshake and the `method` request are pipelined on stdin, the
/// matching response's result is the answer, passed through
/// unnormalized. The server never exits on its own; closing stdin shuts
/// it down, and the kill is the backstop for one that ignores the EOF.
///
/// The profile cannot serve as `CODEX_HOME` here: its shadow-home
/// symlinks resolve only inside a sandbox, and app-server refuses a
/// home whose state files dangle. The query runs in a disposable home
/// seeded with the profile's credential artifact, and a token refresh
/// performed there is copied back into the profile. No error on this
/// path ever quotes credential file contents.
async fn app_server_query(
    bin: &Path,
    profile_dir: &Path,
    method: &'static str,
    params: Value,
) -> Result<Value, EngineError> {
    let auth_path = profile_dir.join(AUTH_FILE);
    let seeded = seed_credentials(&auth_path).await?;
    // The query body runs in its own task: a caller's future dropped
    // mid-query must not skip the reap, the token-refresh copy-back, or
    // the home removal, so cancellation merely stops waiting for it.
    tokio::spawn(run_app_server_query(
        bin.to_owned(),
        auth_path,
        seeded,
        method,
        params,
    ))
    .await
    .map_err(|_| failed("app-server query task panicked"))?
}

/// The profile's credential artifact, read to seed a disposable home.
async fn seed_credentials(auth_path: &Path) -> Result<Vec<u8>, EngineError> {
    match tokio::fs::read(auth_path).await {
        Ok(bytes) => Ok(bytes),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Err(failed(format!(
            "no credentials at {}; log the profile in first",
            auth_path.display()
        ))),
        Err(_) => Err(failed(format!("cannot read {}", auth_path.display()))),
    }
}

/// The query body behind [`app_server_query`]: disposable home, spawn,
/// drive, reap, copy-back, removal.
async fn run_app_server_query(
    bin: PathBuf,
    auth_path: PathBuf,
    seeded: Vec<u8>,
    method: &'static str,
    params: Value,
) -> Result<Value, EngineError> {
    let home = QueryHome::create(&seeded).await?;
    let result = spawn_and_drive(&bin, home.dir(), method, params).await;
    copy_back_artifact(&home.dir().join(AUTH_FILE), &auth_path, Some(&seeded)).await;
    home.remove().await;
    result
}

/// Refreshes the profile's models cache through one `model/list` query
/// in a disposable home; the fetch writes the cache there, and its
/// bytes are the answer. The home's cache copies back into the profile
/// like a token refresh. The `model/list` response itself carries no
/// window fields.
async fn refresh_models_cache(bin: &Path, profile_dir: &Path) -> Result<Vec<u8>, EngineError> {
    let auth_path = profile_dir.join(AUTH_FILE);
    let seeded = seed_credentials(&auth_path).await?;
    let cache_path = profile_dir.join(MODELS_CACHE_FILE);
    let cache_seed = tokio::fs::read(&cache_path).await.ok();
    // Its own task for the same reason as `app_server_query`'s body.
    tokio::spawn(run_models_cache_refresh(
        bin.to_owned(),
        auth_path,
        seeded,
        cache_path,
        cache_seed,
    ))
    .await
    .map_err(|_| failed("app-server query task panicked"))?
}

/// The refresh body behind [`refresh_models_cache`].
async fn run_models_cache_refresh(
    bin: PathBuf,
    auth_path: PathBuf,
    seeded: Vec<u8>,
    cache_path: PathBuf,
    cache_seed: Option<Vec<u8>>,
) -> Result<Vec<u8>, EngineError> {
    let home = QueryHome::create(&seeded).await?;
    let result = spawn_and_drive(&bin, home.dir(), "model/list", json!({})).await;
    copy_back_artifact(&home.dir().join(AUTH_FILE), &auth_path, Some(&seeded)).await;
    let home_cache = home.dir().join(MODELS_CACHE_FILE);
    copy_back_artifact(&home_cache, &cache_path, cache_seed.as_deref()).await;
    let cache = tokio::fs::read(&home_cache).await;
    home.remove().await;
    result?;
    cache.map_err(|_| failed("model/list left no models cache"))
}

/// One app-server process in `home`, driven through a single `method`
/// request under the query bound and reaped.
async fn spawn_and_drive(
    bin: &Path,
    home: &Path,
    method: &'static str,
    params: Value,
) -> Result<Value, EngineError> {
    let mut command = tokio::process::Command::new(bin);
    for var in QUERY_ENV_STRIP {
        command.env_remove(var);
    }
    let mut child = command
        .arg("app-server")
        .env("CODEX_HOME", home)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| failed(format!("cannot spawn codex app-server: {e}")))?;
    // A timed-out drive drops its stdin handle; the EOF still reaches
    // the server, so the reap below stays short on every path.
    let result =
        match tokio::time::timeout(QUERY_TIMEOUT, drive_query(&mut child, method, params)).await {
            Ok(result) => result,
            Err(_) => Err(failed(format!("{method} query timed out"))),
        };
    if tokio::time::timeout(QUERY_EXIT_GRACE, child.wait())
        .await
        .is_err()
    {
        let _ = child.start_kill();
        let _ = child.wait().await;
    }
    result
}

/// The usable input window for `model` from a models-cache payload:
/// floor(`context_window` x `effective_context_window_percent` / 100)
/// of the entry whose `slug` is the model. `max_context_window`
/// diverges from the live input budget and is never read. `None` when
/// the payload or the model's entry does not carry the figure.
fn cache_usable_window(bytes: &[u8], model: &str) -> Option<u64> {
    let cache: Value = serde_json::from_slice(bytes).ok()?;
    let entry = cache
        .get("models")?
        .as_array()?
        .iter()
        .find(|entry| entry.get("slug").and_then(Value::as_str) == Some(model))?;
    let window = entry.get("context_window").and_then(Value::as_u64)?;
    let percent = entry
        .get("effective_context_window_percent")
        .and_then(Value::as_f64)?;
    scale_window(window, percent)
}

/// floor(`window` x `percent` / 100), refusing figures that do not
/// describe a window.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "token counts fit f64's integer range and out-of-range results are refused"
)]
fn scale_window(window: u64, percent: f64) -> Option<u64> {
    let scaled = (window as f64 * percent / 100.0).floor();
    if !scaled.is_finite() || scaled <= 0.0 || scaled >= u64::MAX as f64 {
        return None;
    }
    Some(scaled as u64)
}

/// The disposable `CODEX_HOME` one app-server query runs in: an
/// owner-only temp directory holding a mode-0600 copy of the profile's
/// credential artifact. The graceful path removes it through
/// [`QueryHome::remove`]; a future dropped mid-flight is caught by
/// `Drop`.
struct QueryHome {
    dir: PathBuf,
    removed: bool,
}

impl QueryHome {
    async fn create(auth: &[u8]) -> Result<Self, EngineError> {
        let dir = std::env::temp_dir().join(format!("ctx-query-{}", uuid_v4()));
        tokio::fs::create_dir_all(&dir)
            .await
            .map_err(|e| failed(format!("cannot create {}: {e}", dir.display())))?;
        // The guard exists before the credential copy, so every failure
        // below still removes the directory.
        let home = Self {
            dir,
            removed: false,
        };
        tokio::fs::set_permissions(&home.dir, std::fs::Permissions::from_mode(0o700))
            .await
            .map_err(|_| failed(format!("cannot restrict {}", home.dir.display())))?;
        let path = home.dir.join(AUTH_FILE);
        tokio::fs::write(&path, auth)
            .await
            .map_err(|_| failed(format!("cannot write {}", path.display())))?;
        tokio::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))
            .await
            .map_err(|_| failed(format!("cannot restrict {}", path.display())))?;
        Ok(home)
    }

    fn dir(&self) -> &Path {
        &self.dir
    }

    async fn remove(mut self) {
        self.removed = true;
        let _ = tokio::fs::remove_dir_all(&self.dir).await;
    }
}

impl Drop for QueryHome {
    fn drop(&mut self) {
        // Synchronous so it survives task abort; the dir holds only the
        // credential copy and whatever state the server minted.
        if !self.removed {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }
}

/// Preserves an artifact a query rewrote in its disposable home: when
/// the home's copy differs from the seed and the profile still holds
/// the seeded bytes (`None` seed: no file at all), the refreshed
/// artifact replaces it, written adjacent with mode 0600 and renamed
/// into place. A profile rewritten meanwhile (a turn's own refresh)
/// wins and the copy is discarded, as is a copy that is not intact
/// JSON - a server killed mid-write must never publish a truncated
/// file. The contents are never retained, logged, or quoted.
async fn copy_back_artifact(refreshed: &Path, profile_file: &Path, seeded: Option<&[u8]>) {
    let Ok(bytes) = tokio::fs::read(refreshed).await else {
        return;
    };
    if seeded == Some(bytes.as_slice())
        || serde_json::from_slice::<serde::de::IgnoredAny>(&bytes).is_err()
    {
        return;
    }
    let unchanged = match (tokio::fs::read(profile_file).await, seeded) {
        (Ok(current), Some(seed)) => current == seed,
        (Err(e), None) => e.kind() == std::io::ErrorKind::NotFound,
        _ => false,
    };
    if !unchanged {
        return;
    }
    // The profile dir is sandbox-writable; the guarded replace stages
    // exclusively, never writes through a planted entry, and hands the
    // artifact to the sandbox user - whose non-root engine must be able
    // to read what it lands as - through the open fd.
    let staged = {
        let dest = profile_file.to_owned();
        tokio::task::spawn_blocking(move || {
            hostwrite::write_replacing_granted(&dest, &bytes, Some(0o600))
        })
        .await
        .unwrap_or_else(|_| Err(std::io::Error::other("staging task failed")))
    };
    if let Err(e) = staged {
        tracing::warn!(
            profile = %profile_file.display(),
            error = %e,
            "an app-server query's refreshed artifact could not be preserved"
        );
    }
}

/// Drives one query on a spawned app-server: writes the handshake and
/// the `method` frame, scans stdout for the matching response, and
/// returns its result payload. Returning drops the stdin handle, which
/// is the server's shutdown signal.
async fn drive_query(
    child: &mut tokio::process::Child,
    method: &'static str,
    params: Value,
) -> Result<Value, EngineError> {
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| failed("codex app-server stdin unavailable"))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| failed("codex app-server stdout unavailable"))?;
    let frames = format!(
        "{}\n{}\n{}\n",
        frame(
            Some(INIT_ID),
            "initialize",
            Some(json!({"clientInfo": {"name": "ctx", "version": env!("CARGO_PKG_VERSION")}})),
        ),
        frame(None, "initialized", None),
        frame(Some(QUERY_REQ_ID), method, Some(params)),
    );
    // A server that exits without reading stdin breaks the pipe before
    // the write lands; the stdout scan below still classifies that end
    // accurately, so only other write errors are fatal here.
    if let Err(e) = stdin.write_all(frames.as_bytes()).await
        && e.kind() != std::io::ErrorKind::BrokenPipe
    {
        return Err(failed(format!("codex app-server stdin failed: {e}")));
    }
    let mut lines = BufReader::new(stdout).lines();
    while let Some(line) = lines
        .next_line()
        .await
        .map_err(|e| failed(format!("codex app-server read failed: {e}")))?
    {
        let Ok(Value::Object(record)) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        // Notifications and server-initiated requests carry a method;
        // only ctx's own responses matter here.
        if record.contains_key("method") {
            continue;
        }
        let error = record.get("error");
        let message = error
            .and_then(|e| e.get("message"))
            .and_then(Value::as_str)
            .unwrap_or("unnamed error");
        match record.get("id").and_then(Value::as_u64) {
            Some(INIT_ID) if error.is_some() => {
                let message = shown(message);
                return Err(failed(format!(
                    "codex app-server initialize failed: {message}"
                )));
            }
            Some(QUERY_REQ_ID) => {
                if error.is_some() {
                    let message = shown(message);
                    return Err(failed(format!("{method} failed: {message}")));
                }
                return record
                    .get("result")
                    .cloned()
                    .ok_or_else(|| failed(format!("{method} response carried no result")));
            }
            _ => {}
        }
    }
    Err(failed(format!(
        "codex app-server ended before answering {method}"
    )))
}

/// Lists the account's models over `model/list`, following the
/// endpoint's cursor pagination until `nextCursor` clears. Each page is
/// one app-server query. The default listing already excludes hidden
/// entries; ones that arrive anyway are dropped. Uncached: callers
/// fetch on demand.
async fn fetch_models(bin: &Path, profile_dir: &Path) -> Result<Vec<ModelInfo>, EngineError> {
    let mut models = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut cursor: Option<String> = None;
    for page_index in 1..=MODELS_MAX_PAGES {
        let mut params = Map::new();
        if let Some(cursor) = &cursor {
            params.insert("cursor".to_owned(), json!(cursor));
        }
        let result =
            app_server_query(bin, profile_dir, "model/list", Value::Object(params)).await?;
        let page: ModelsPage = serde_json::from_value(result)
            .map_err(|_| failed("model/list response is not the expected json"))?;
        // Pages are deduplicated by id, so a server that repeats entries
        // across pages cannot repeat them in the catalog.
        for entry in page.data {
            if !entry.hidden && seen.insert(entry.id.clone()) {
                models.push(ModelInfo {
                    id: entry.id,
                    display_name: entry.display_name,
                });
            }
        }
        // A repeated cursor cannot be followed; return what arrived.
        match page.next_cursor {
            Some(next) if cursor.as_deref() != Some(next.as_str()) => {
                if page_index == MODELS_MAX_PAGES {
                    tracing::warn!(
                        pages = MODELS_MAX_PAGES,
                        "model listing hit the page cap with more reported; the catalog is truncated"
                    );
                    break;
                }
                cursor = Some(next);
            }
            _ => break,
        }
    }
    Ok(models)
}

/// One page of the `model/list` result, reduced to the fields the
/// listing walks; the payload carries much more per model.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ModelsPage {
    data: Vec<ModelEntry>,
    #[serde(default)]
    next_cursor: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ModelEntry {
    id: String,
    #[serde(default)]
    display_name: Option<String>,
    #[serde(default)]
    hidden: bool,
}

/// Which codex login command a flow runs.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoginMethod {
    /// `codex login --device-auth`: the CLI prints a verification URL
    /// and one-time code, then polls until the browser approval.
    DeviceAuth,
    /// `codex login --with-api-key`: the key is fed over stdin.
    ApiKey,
}

/// Runs one login flow end to end on the shared scaffold: the
/// disposable sandbox is scoped to the OpenAI auth domains and runs the
/// chosen `codex login` variant.
#[doc(hidden)]
pub async fn run_login_flow(
    env: &LoginEnv,
    method: LoginMethod,
    binary_dir: &Path,
    profile_dir: &Path,
    events: &LoginSink,
    input: &mut LoginInputs,
    cancel: &CancellationToken,
) -> Result<Option<String>, EngineError> {
    run_login_scaffold(
        env,
        "codex",
        "/ctx/profile/codex",
        &AUTH_DOMAINS,
        binary_dir,
        profile_dir,
        async |id| login_exec(env, id, method, profile_dir, events, input, cancel).await,
    )
    .await
}

/// Runs the login process and judges its end: exit 0 with the
/// credential file present is success, anything else fails with the
/// last key-free output line as detail. An API-key process silent past
/// [`LOGIN_SILENCE_TIMEOUT`] after the key is written is killed and the
/// flow fails naming the timeout; device-auth carries no ctx-side bound
/// because its CLI self-terminates when the device code expires.
async fn login_exec(
    env: &LoginEnv,
    id: &SandboxId,
    method: LoginMethod,
    profile_dir: &Path,
    events: &LoginSink,
    input: &mut LoginInputs,
    cancel: &CancellationToken,
) -> Result<Option<String>, EngineError> {
    // Device-auth is one-way: nothing is ever typed back, so its stdin
    // stays closed. Only the API-key exec keeps stdin open for the key.
    let (flag, interactive) = match method {
        LoginMethod::DeviceAuth => ("--device-auth", false),
        LoginMethod::ApiKey => ("--with-api-key", true),
    };
    let spec = ExecSpec::Sandbox {
        argv: [BIN, "login", flag].map(str::to_owned).to_vec(),
        env: codex_env(),
        cwd: None,
        stdin: None,
        interactive,
        tty: false,
    };
    let mut handle = env
        .driver
        .exec(id, &spec)
        .await
        .map_err(|e| failed(error_chain(&e)))?;
    let outcome = match method {
        LoginMethod::DeviceAuth => drive_device_auth(handle.as_mut(), events, cancel)
            .await
            .map_err(|e| failed(error_chain(&e)))?,
        LoginMethod::ApiKey => match drive_api_key(handle.as_mut(), events, input, cancel)
            .await
            .map_err(|e| failed(error_chain(&e)))?
        {
            ApiKeyIoEnd::Process(outcome) => outcome,
            ApiKeyIoEnd::SilenceTimeout => {
                handle.kill().await;
                return Err(failed(format!(
                    "codex login stalled: no engine output for {}s; the process was killed",
                    LOGIN_SILENCE_TIMEOUT.as_secs()
                )));
            }
        },
    };
    let Some(code) = outcome.exit else {
        handle.kill().await;
        return Err(failed("login cancelled"));
    };
    let authenticated = tokio::fs::try_exists(profile_dir.join(AUTH_FILE))
        .await
        .unwrap_or(false);
    if code == 0 && authenticated {
        return Ok(None);
    }
    let mut message = format!("codex login failed (exit {code})");
    if let Some(line) = outcome.last_line {
        let _ = write!(message, ": {line}");
    }
    Err(failed(message))
}

/// Drives the device-auth output stream: harvests the verification URL
/// and one-time code from the ANSI-colored banner, emits one prompt
/// once both are known, and waits for process EOF - the CLI polls
/// silently until the browser approval, and nothing is typed back. That
/// poll is legitimately silent for as long as the device code lives, so
/// this loop carries no silence deadline; the CLI self-terminates when
/// the code expires.
async fn drive_device_auth(
    handle: &mut dyn ExecHandle,
    events: &LoginSink,
    cancel: &CancellationToken,
) -> Result<LoginIoOutcome, SandboxError> {
    let mut buf: Vec<u8> = Vec::new();
    let mut lines = Lines::default();
    let mut last_line = None;
    let mut url: Option<String> = None;
    let mut user_code: Option<String> = None;
    let mut prompted = false;
    loop {
        let chunk = tokio::select! {
            () = cancel.cancelled() => {
                return Ok(LoginIoOutcome {
                    exit: None,
                    last_line,
                });
            }
            chunk = handle.next_chunk() => chunk?,
        };
        let Some(chunk) = chunk else {
            let exit = handle.wait().await?;
            return Ok(LoginIoOutcome {
                exit: Some(exit),
                last_line,
            });
        };
        buf.extend_from_slice(&chunk.bytes);
        for line in drain_lines(&mut buf) {
            if url.is_none() {
                url = verification_url(&line);
            }
            if user_code.is_none() {
                user_code = device_code(&line);
            }
            if !prompted && let (Some(url), Some(code)) = (url.as_deref(), user_code.as_deref()) {
                events
                    .prompt(LoginPromptDetail {
                        url: Some(url.to_owned()),
                        user_code: Some(code.to_owned()),
                        instructions: DEVICE_INSTRUCTIONS.to_owned(),
                    })
                    .await;
                prompted = true;
            }
            if !line.is_empty() {
                last_line = lines.show(&line).or(last_line);
            }
        }
    }
}

/// How the API-key io loop ended: the process spoke for itself, or the
/// silence deadline fired after the submitted key.
enum ApiKeyIoEnd {
    Process(LoginIoOutcome),
    SilenceTimeout,
}

/// Drives the API-key login: prompts for the key, writes the one pasted
/// value to the process's stdin, closes it, and waits for process EOF.
/// The CLI reads its input to the end, so it does nothing with the key
/// while stdin is open. The key never appears in the reported line. The
/// silence deadline arms once the key is written - until then the flow
/// waits on the human, unbounded - and every received chunk resets it.
async fn drive_api_key(
    handle: &mut dyn ExecHandle,
    events: &LoginSink,
    input: &mut LoginInputs,
    cancel: &CancellationToken,
) -> Result<ApiKeyIoEnd, SandboxError> {
    events
        .prompt(LoginPromptDetail {
            url: None,
            user_code: None,
            instructions: API_KEY_INSTRUCTIONS.to_owned(),
        })
        .await;
    let mut buf: Vec<u8> = Vec::new();
    let mut lines = Lines::default();
    let mut last_line = None;
    let mut submitted: Option<String> = None;
    let mut deadline = SilenceDeadline::start();
    loop {
        let step = tokio::select! {
            () = cancel.cancelled() => IoStep::Cancelled,
            value = input.recv(), if submitted.is_none() => IoStep::Input(value),
            chunk = handle.next_chunk() => IoStep::Chunk(chunk?),
            () = deadline.expired(), if submitted.is_some() => {
                return Ok(ApiKeyIoEnd::SilenceTimeout);
            }
        };
        match step {
            // A closed input feed means the caller is gone; that is a
            // cancellation in all but name.
            IoStep::Cancelled | IoStep::Input(None) => {
                return Ok(ApiKeyIoEnd::Process(LoginIoOutcome {
                    exit: None,
                    last_line,
                }));
            }
            IoStep::Input(Some(key)) => {
                handle.write_stdin(format!("{key}\n").as_bytes()).await?;
                handle.close_stdin()?;
                submitted = Some(key);
                deadline.reset();
            }
            IoStep::Chunk(None) => {
                let exit = handle.wait().await?;
                return Ok(ApiKeyIoEnd::Process(LoginIoOutcome {
                    exit: Some(exit),
                    last_line,
                }));
            }
            IoStep::Chunk(Some(chunk)) => {
                deadline.reset();
                buf.extend_from_slice(&chunk.bytes);
                for line in drain_lines(&mut buf) {
                    if !line.is_empty()
                        && submitted
                            .as_deref()
                            .is_none_or(|key| !line_echoes_value(&line, key))
                    {
                        last_line = lines.show(&line).or(last_line);
                    }
                }
            }
        }
    }
}

/// The one-time code on one banner line: the first `XXXX-XXXXX` token.
fn device_code(line: &str) -> Option<String> {
    line.split_whitespace()
        .map(|token| token.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '-'))
        .find(|token| is_device_code(token))
        .map(str::to_owned)
}

/// Whether a token has the `XXXX-XXXXX` device-code shape: uppercase
/// alphanumerics around one dash.
fn is_device_code(token: &str) -> bool {
    let bytes = token.as_bytes();
    bytes.len() == 10
        && bytes.iter().enumerate().all(|(i, b)| match i {
            4 => *b == b'-',
            _ => b.is_ascii_uppercase() || b.is_ascii_digit(),
        })
}

/// The credential fields of `auth.json`, and nothing else.
#[derive(Deserialize)]
struct AuthFile {
    /// Present for API-key auth; its value is never read beyond an
    /// emptiness test.
    #[serde(rename = "OPENAI_API_KEY")]
    openai_api_key: Option<String>,
    /// Present for `ChatGPT` auth.
    tokens: Option<AuthTokens>,
}

#[derive(Deserialize)]
struct AuthTokens {
    /// A JWT; only its `exp` claim is decoded, without verification.
    id_token: Option<String>,
    /// Present when the tokens can be renewed in place; its value is
    /// never read, only tested for presence.
    refresh_token: Option<String>,
}

/// The `exp` claim of a JWT payload, as unix seconds. The signature is
/// not verified: the claim is an expiry signal for status reporting,
/// not an authentication decision.
fn jwt_expiry_secs(token: &str) -> Option<i64> {
    jwt_claims(token)?.get("exp")?.as_i64()
}

/// The claim object carrying the account's `ChatGPT` plan and
/// subscription instants, keyed by the provider's namespaced name.
const CHATGPT_AUTH_CLAIM: &str = "https://api.openai.com/auth";

/// The identity claims of a JWT payload: `email` at the root, plan and
/// subscription instants under the [`CHATGPT_AUTH_CLAIM`] object.
/// Display-only, decoded without verification like the expiry. Only
/// these fields leave here; the token and the rest of the payload are
/// dropped, never logged.
fn jwt_account(token: &str) -> AccountInfo {
    let Some(claims) = jwt_claims(token) else {
        return AccountInfo::default();
    };
    let auth = claims.get(CHATGPT_AUTH_CLAIM);
    let field = |object: Option<&Value>, key: &str| {
        object?
            .get(key)?
            .as_str()
            .filter(|value| !value.is_empty())
            .map(str::to_owned)
    };
    AccountInfo {
        email: field(Some(&claims), "email"),
        plan: field(auth, "chatgpt_plan_type"),
        paid_until: field(auth, "chatgpt_subscription_active_until"),
        subscribed_since: field(auth, "chatgpt_subscription_active_start"),
    }
}

/// The decoded claims of a JWT payload; `None` on any malformed segment.
fn jwt_claims(token: &str) -> Option<Value> {
    let payload = token.split('.').nth(1)?;
    let bytes = base64url_decode(payload)?;
    serde_json::from_slice(&bytes).ok()
}

/// Decodes base64url, the JWT segment encoding; padding is tolerated.
fn base64url_decode(s: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let mut buf: u32 = 0;
    let mut bits = 0u32;
    for c in s.bytes() {
        let value = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'-' => 62,
            b'_' => 63,
            b'=' => continue,
            _ => return None,
        };
        buf = (buf << 6) | u32::from(value);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            let [byte, ..] = ((buf >> bits) & 0xff).to_le_bytes();
            out.push(byte);
        }
    }
    Some(out)
}

/// The codex `--json` stream normalizer; one per turn.
///
/// Items arrive as `item.started`/`item.completed` envelopes, with
/// `item.updated` tolerated as a started refresh. Agent messages and
/// reasoning surface once, from the completed item; command executions,
/// file changes, web searches, MCP and agent calls map onto normalized
/// tool events, a completed item backfilling the started event when the
/// stream never announced one. `turn.completed` ends the turn and
/// reports the totals of the whole thread, from which the turn's usage
/// is taken; `turn.failed` and top-level `error` events end it failed.
/// Codex reports an interrupt by silently truncating the stream, so
/// once `turn.started` has been seen, a stream that ends without a
/// terminal event classifies interrupted rather than engine death. An
/// engine-reported model reroute surfaces once per turn as
/// `agent.model_diverged`.
#[derive(Debug, Default)]
pub struct CodexParser {
    outcome: TurnOutcome,
    /// Whether stderr named a thread that does not exist.
    missing_stderr: bool,
    stderr: Lines,
    /// Tool calls already announced, by call id.
    tools_started: Vec<String>,
    /// Shell commands started without a matching completion yet.
    open_commands: HashSet<String>,
    /// Whether the engine stream confirmed the initial prompt reached a
    /// turn (`turn.started` on exec, `turn/start` reply on app-server).
    prompt_delivery: PromptDelivery,
    /// The last fatal error message logged, so a `turn.failed` restating
    /// the top-level `error` does not log twice.
    fatal_logged: Option<String>,
    /// Whether this turn's `agent.model_diverged` has fired; it fires
    /// once, on the turn's first engine-reported reroute.
    diverged_emitted: bool,
    /// The latest async-delivery message that did not map to a
    /// question, the turn's final text when no other message completes.
    async_text: Option<String>,
    /// Async questions mapped from the stream and not yet taken.
    questions: Vec<NativeQuestion>,
    /// The thread's totals when its last turn that reported any ended.
    usage_baseline: Option<TurnUsage>,
    /// Whether the turn resumes a thread with no stored totals and has
    /// not logged that yet.
    note_missing_baseline: bool,
    /// The limit that codex waits out before it repeats a request, with its
    /// text. It counts only for a turn that ends during that wait.
    waiting: Option<(Limit, String)>,
    /// A fixed clock in unix seconds for reading a usage-limit reset;
    /// `None` reads the wall clock.
    now: Option<i64>,
}

/// Whether the initial prompt reached the engine's conversation.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum PromptDelivery {
    #[default]
    Pending,
    Accepted,
}

/// What a provider failure asks the session to wait for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Limit {
    Rate,
    Capacity,
}

/// Which item envelope a line carried; `item.updated` reads as a
/// started refresh.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ItemPhase {
    Started,
    Completed,
}

impl TurnParser for CodexParser {
    fn feed_line(&mut self, line: &str) -> Vec<Event> {
        fit_events(self.read_line(line))
    }

    fn feed_stderr_line(&mut self, line: &str) -> Vec<Event> {
        // The lost-thread failure of a `codex exec resume` rides stderr,
        // not the JSON stream: `Error: thread/resume: thread/resume
        // failed: no rollout found for thread id <id> (code -32600)`,
        // then exit 1 with no terminal stdout event.
        let line = strip_ansi(line);
        self.missing_stderr |= is_lost_session(&line);
        let event = self.stderr.show(&line).as_deref().and_then(stderr_event);
        fit_events(event.into_iter().collect())
    }

    fn engine_session(&self) -> Option<String> {
        self.outcome.engine_session.clone()
    }

    fn take_questions(&mut self) -> Vec<NativeQuestion> {
        std::mem::take(&mut self.questions)
    }

    fn finish(self: Box<Self>) -> TurnOutcome {
        self.into_outcome(false)
    }
}

fn terminal_cause(status: Option<&str>) -> StopCause {
    match status {
        Some("completed") => StopCause::Completed,
        Some("interrupted") => StopCause::Interrupted,
        Some("failed") => StopCause::Error,
        _ => StopCause::Unknown,
    }
}

impl CodexParser {
    fn read_line(&mut self, line: &str) -> Vec<Event> {
        let Ok(Value::Object(record)) = serde_json::from_str::<Value>(line) else {
            return vec![degraded(line)];
        };
        match record.get("type").and_then(Value::as_str) {
            Some("thread.started") => {
                // The thread id is the engine session; a resume re-emits
                // the same id, so every occurrence is harvested.
                if let Some(id) = record
                    .get("thread_id")
                    .and_then(Value::as_str)
                    .filter(|id| !id.is_empty())
                {
                    self.outcome.engine_session = Some(id.to_owned());
                }
                Vec::new()
            }
            Some("turn.started") => {
                self.prompt_delivery = PromptDelivery::Accepted;
                if self.outcome.end.is_none() {
                    set_stop(&mut self.outcome, StopCause::Interrupted);
                }
                Vec::new()
            }
            Some("turn.completed") => {
                self.prompt_delivery = PromptDelivery::Accepted;
                let cause = record.get("status").map_or(StopCause::Completed, |status| {
                    terminal_cause(status.as_str())
                });
                self.settle(cause);
                let usage = record.get("usage").and_then(Value::as_object);
                usage.map_or_else(Vec::new, |usage| {
                    self.on_thread_totals(token_usage(
                        usage,
                        ["input_tokens", "cached_input_tokens", "output_tokens"],
                    ))
                })
            }
            Some("turn.interrupted") => {
                self.prompt_delivery = PromptDelivery::Accepted;
                self.settle(StopCause::Interrupted);
                Vec::new()
            }
            Some("turn.failed") => {
                self.prompt_delivery = PromptDelivery::Accepted;
                let message = record
                    .get("error")
                    .and_then(|e| e.get("message"))
                    .and_then(Value::as_str);
                self.fail(message, None)
            }
            Some("error") => {
                let message = record.get("message").and_then(Value::as_str);
                match message.and_then(retry_report) {
                    Some((report, cause)) => self.on_retry(report, cause, None),
                    None => self.fail(message, None),
                }
            }
            Some("item.started" | "item.updated") => {
                self.prompt_delivery = PromptDelivery::Accepted;
                match record.get("item").and_then(Value::as_object) {
                    Some(item) => self.on_item(item, line, ItemPhase::Started),
                    None => vec![degraded(line)],
                }
            }
            Some("item.completed") => {
                self.prompt_delivery = PromptDelivery::Accepted;
                match record.get("item").and_then(Value::as_object) {
                    Some(item) => self.on_item(item, line, ItemPhase::Completed),
                    None => vec![degraded(line)],
                }
            }
            _ => vec![degraded(line)],
        }
    }

    fn new(t: &TurnSpec) -> Self {
        Self {
            usage_baseline: t.usage_baseline.clone(),
            note_missing_baseline: t.engine_session.is_some() && t.usage_baseline.is_none(),
            ..Self::default()
        }
    }

    /// Takes the thread's totals so far. They include every earlier turn,
    /// so the turn spent what they exceed the baseline by. A resumed
    /// thread without a baseline is logged: its last turn ended before it
    /// reported any totals, and its cost counts here.
    fn on_thread_totals(&mut self, totals: TurnUsage) -> Vec<Event> {
        if totals.input_tokens == 0 && totals.output_tokens == 0 {
            self.on_counters_reset();
            return Vec::new();
        }
        self.outcome.usage = Some(turn_usage(totals.clone(), self.usage_baseline.as_ref()));
        self.outcome.reported_totals = Some(totals);
        if !std::mem::take(&mut self.note_missing_baseline) {
            return Vec::new();
        }
        let thread = self.outcome.engine_session.as_deref().unwrap_or("?");
        vec![Event::Log(Log {
            level: "warn".to_owned(),
            message: format!(
                "codex thread {thread} has no stored usage baseline; the reported thread \
                 totals are taken as this turn's usage"
            ),
        })]
    }

    /// Codex set the thread's counters to 0, which it does when a request
    /// does not fit the context window. That request ends the turn, whose
    /// usage stays what was reported before; the next turn counts from 0. A
    /// usage report after this in the same turn would replace that usage,
    /// not add to it.
    fn on_counters_reset(&mut self) {
        let zero = TurnUsage {
            input_tokens: 0,
            cached_input_tokens: Some(0),
            output_tokens: 0,
            cost_usd: None,
        };
        self.usage_baseline = Some(zero.clone());
        self.note_missing_baseline = false;
        self.outcome.reported_totals = Some(zero);
    }

    /// Flags the turn for the rate-limit policy, keeping the reset an
    /// earlier signal carried, else taking the one `detail` states.
    fn flag_rate_limit(&mut self, detail: String) {
        let now = self.now.unwrap_or_else(now_unix_secs);
        let reset_unix = self
            .outcome
            .rate_limit
            .as_ref()
            .and_then(|s| s.reset_unix)
            .or_else(|| retry_reset(&detail, now));
        self.outcome.overload = None;
        self.outcome.rate_limit = Some(RateLimitSignal { reset_unix, detail });
    }

    /// Flags the turn for the capacity backoff. The overload is the
    /// turn's terminal failure, so it clears a rate-limit flag set
    /// earlier in the turn.
    fn flag_overload(&mut self, detail: String) {
        self.outcome.rate_limit = None;
        self.outcome.overload = Some(OverloadSignal { detail });
    }

    fn flag(&mut self, limit: Limit, detail: String) {
        match limit {
            Limit::Rate => self.flag_rate_limit(detail),
            Limit::Capacity => self.flag_overload(detail),
        }
    }

    /// Codex reported how the turn ended, so no wait of its own counts.
    fn settle(&mut self, cause: StopCause) {
        self.waiting = None;
        if cause != StopCause::Error {
            self.outcome.rate_limit = None;
            self.outcome.overload = None;
        }
        set_stop(&mut self.outcome, cause);
    }

    /// Codex repeats a request that failed for `cause`, after a wait it
    /// does not state and that can outlast the stall timeout. Each report
    /// replaces the one before it.
    fn on_retry(&mut self, report: &str, cause: &str, info: Option<&Value>) -> Vec<Event> {
        let text = error_text(cause);
        let message = format!("codex: {report} ({text})");
        self.waiting = limit_in(info, cause).map(|limit| (limit, text));
        vec![Event::Log(Log {
            level: "warn".to_owned(),
            message,
        })]
    }

    fn into_outcome(mut self, answered: bool) -> TurnOutcome {
        if let Some((limit, detail)) = self.waiting.take() {
            self.flag(limit, detail);
        }
        let mut outcome = self.outcome;
        // Codex also logs a thread as not found when it stops and can no
        // longer record it. A thread the stream opened was there to resume.
        outcome.lost_session |= self.missing_stderr && outcome.engine_session.is_none();
        if self.prompt_delivery == PromptDelivery::Pending
            && outcome.end != Some(TurnEnd::Completed)
        {
            outcome.input_undelivered = true;
        }
        if (outcome.end == Some(TurnEnd::Completed) || answered) && !self.open_commands.is_empty() {
            outcome.stopped_commands = u32::try_from(self.open_commands.len()).ok();
        }
        if outcome.final_text.is_none() {
            outcome.final_text = self.async_text;
        }
        fit_outcome(outcome)
    }

    /// Ends the turn failed on an engine-reported error.
    fn fail(&mut self, message: Option<&str>, info: Option<&Value>) -> Vec<Event> {
        self.settle(StopCause::Error);
        self.on_failure(message, info)
    }

    /// Reads an error that codex does not retry: logs the decoded message
    /// once across the reports of one failure, and flags one that names a
    /// reached limit or a provider at capacity. `info` is its typed
    /// `codexErrorInfo`, which stands in for a missing message.
    fn on_failure(&mut self, message: Option<&str>, info: Option<&Value>) -> Vec<Event> {
        self.waiting = None;
        let Some(raw) = message.or_else(|| info.and_then(Value::as_str)) else {
            return Vec::new();
        };
        // An exec turn that fails reports no usage, so its text is the only
        // sign of the reset. A compaction at the provider that does not fit
        // has a prefix in front of the text and resets nothing.
        if raw.starts_with(CONTEXT_WINDOW_FULL) {
            self.on_counters_reset();
        }
        let message = error_text(raw);
        if self
            .outcome
            .stop_cause
            .is_none_or(|cause| cause == StopCause::Error)
            && let Some(limit) = limit_in(info, raw)
        {
            self.flag(limit, message.clone());
        }
        if self.fatal_logged.as_deref() == Some(message.as_str()) {
            return Vec::new();
        }
        let event = Event::Log(Log {
            level: "error".to_owned(),
            message: format!("codex turn failed: {message}"),
        });
        self.fatal_logged = Some(message);
        vec![event]
    }

    fn on_item(&mut self, item: &Map<String, Value>, line: &str, phase: ItemPhase) -> Vec<Event> {
        let id = item.get("id").and_then(Value::as_str).unwrap_or("");
        let kind = item.get("type").and_then(Value::as_str);
        // Anything new from the model means that its request went through. A
        // call that ran before the wait can end during it.
        if !matches!(
            kind,
            None | Some("error" | "sub_agent_activity" | "hook_prompt" | "function_call_output")
        ) && !self.tools_started.iter().any(|seen| seen == id)
        {
            self.waiting = None;
        }
        match kind {
            Some("agent_message") => {
                if phase == ItemPhase::Started {
                    return Vec::new();
                }
                self.on_agent_message(item, id)
            }
            Some("reasoning") => {
                if phase == ItemPhase::Started {
                    return Vec::new();
                }
                let summary = item
                    .get("text")
                    .or_else(|| item.get("summary"))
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
            Some("command_execution") => self.on_command_execution(item, id, phase),
            Some("file_change") => self.on_file_change(item, id, phase),
            Some("web_search") => {
                let query = item.get("query").cloned().unwrap_or(Value::Null);
                let action = item.get("action").cloned().unwrap_or(Value::Null);
                let mut events =
                    self.start_tool(id, "web_search", json!({"query": query, "action": action}));
                if phase == ItemPhase::Completed && !id.is_empty() {
                    let mut result = json!({"query": query, "action": action});
                    if let Some(results) = item.get("results").filter(|r| !r.is_null()) {
                        result["results"] = results.clone();
                    }
                    events.push(Event::ToolFinished(ToolFinished {
                        call_id: id.to_owned(),
                        ok: true,
                        result: Some(result),
                        error: None,
                    }));
                }
                events
            }
            // The model viewing an image from the workspace.
            Some("image_view") => {
                let path = item.get("path").cloned().unwrap_or(Value::Null);
                let mut events = self.start_tool(id, "image_view", json!({"path": path}));
                if phase == ItemPhase::Completed && !id.is_empty() {
                    events.push(Event::ToolFinished(ToolFinished {
                        call_id: id.to_owned(),
                        ok: true,
                        result: Some(json!({"path": path})),
                        error: None,
                    }));
                }
                events
            }
            Some("mcp_tool_call") => self.on_mcp_item(item, id, phase),
            Some("collab_tool_call") => self.on_collab_item(item, id, phase),
            Some("tool_call") => self.on_tool_call(item, id, phase),
            Some("error") => {
                if phase == ItemPhase::Started {
                    return Vec::new();
                }
                self.on_error_item(item)
            }
            // These carry nothing to show: the kind of an agent event with
            // no agent named, a prompt a hook added, the output of a call
            // that has an item of its own, and the model's plan.
            Some("sub_agent_activity" | "hook_prompt" | "function_call_output" | "todo_list") => {
                Vec::new()
            }
            _ => vec![degraded(line)],
        }
    }

    /// Tracks open shell commands and emits normalized `bash` tool events.
    fn on_command_execution(
        &mut self,
        item: &Map<String, Value>,
        id: &str,
        phase: ItemPhase,
    ) -> Vec<Event> {
        if !id.is_empty() {
            match phase {
                ItemPhase::Started => {
                    self.open_commands.insert(id.to_owned());
                }
                ItemPhase::Completed => {
                    self.open_commands.remove(id);
                }
            }
        }
        let mut events = self.start_tool(
            id,
            "bash",
            json!({"command": item.get("command").cloned().unwrap_or(Value::Null)}),
        );
        if phase == ItemPhase::Completed && !id.is_empty() {
            events.push(command_finished(item, id));
        }
        events
    }

    /// A completed agent message. An app-server message with async
    /// delivery is posted to the user while the turn runs on: one
    /// carrying a valid question form is the question alone, and any
    /// other stands as the answer only when the turn posts nothing else.
    /// The exec stream does not mark async delivery.
    fn on_agent_message(&mut self, item: &Map<String, Value>, id: &str) -> Vec<Event> {
        let interim = item.get("delivery").and_then(Value::as_str) == Some("async");
        let mut events = Vec::new();
        if interim {
            match async_question(id, item.get("questions")) {
                Ok(Some(question)) => {
                    self.questions.push(question);
                    return events;
                }
                Ok(None) => {}
                Err(detail) => events.push(Event::Log(Log {
                    level: "warn".to_owned(),
                    message: format!("codex async question {id} not mapped: {detail}"),
                })),
            }
        }
        let text = item.get("text").and_then(Value::as_str).unwrap_or("");
        if text.is_empty() {
            return events;
        }
        if interim {
            self.async_text = Some(text.to_owned());
        } else {
            self.outcome.final_text = Some(text.to_owned());
        }
        events.push(Event::AgentText(AgentText {
            agent_id: String::new(),
            text: text.to_owned(),
            r#final: Some(!interim),
        }));
        events
    }

    /// A non-fatal engine complaint riding the item stream; the fatal
    /// form is the top-level `error` event. A reroute complaint names
    /// the requested and serving models and maps to the typed
    /// divergence event instead of a log, keeping its reason off the
    /// wire.
    fn on_error_item(&mut self, item: &Map<String, Value>) -> Vec<Event> {
        let message = item.get("message").and_then(Value::as_str).unwrap_or("");
        if message.is_empty() {
            return Vec::new();
        }
        if let Some((from, to)) = parse_reroute(message) {
            return self.on_reroute(from, to);
        }
        vec![Event::Log(Log {
            level: "warn".to_owned(),
            message: format!("codex: {message}"),
        })]
    }

    /// One edit event per changed path, in the claude edit shape
    /// (`file_path` in args), so the lock observer sees every write.
    fn on_file_change(
        &mut self,
        item: &Map<String, Value>,
        id: &str,
        phase: ItemPhase,
    ) -> Vec<Event> {
        // The base id keys every call id: an id-less item cannot mint
        // matchable ones, `:idx` variants included, so it emits nothing.
        if id.is_empty() {
            return Vec::new();
        }
        let changes = item.get("changes").and_then(Value::as_array);
        let status = item.get("status").and_then(Value::as_str);
        let mut events = Vec::new();
        for (idx, change) in changes.into_iter().flatten().enumerate() {
            let call_id = if idx == 0 {
                id.to_owned()
            } else {
                format!("{id}:{idx}")
            };
            let path = change.get("path").cloned().unwrap_or(Value::Null);
            let kind = change.get("kind").cloned().unwrap_or(Value::Null);
            events.extend(self.start_tool(
                &call_id,
                "edit",
                json!({"file_path": path, "kind": kind}),
            ));
            if phase == ItemPhase::Completed {
                events.push(Event::ToolFinished(ToolFinished {
                    call_id,
                    ok: status != Some("failed"),
                    result: Some(json!({
                        "file_path": path,
                        "kind": kind,
                        "status": status,
                    })),
                    error: None,
                }));
            }
        }
        events
    }

    /// A kit MCP server's tool call, named `mcp__<server>__<tool>` in
    /// lowercase. A failed call's `error` is often null with the
    /// complaint in the result's text content, which then stands as the
    /// error; a failure with no text anywhere keeps its result payload.
    fn on_mcp_item(&mut self, item: &Map<String, Value>, id: &str, phase: ItemPhase) -> Vec<Event> {
        let server = item.get("server").and_then(Value::as_str).unwrap_or("");
        let tool = item.get("tool").and_then(Value::as_str).unwrap_or("");
        let args = item.get("arguments").cloned().unwrap_or(Value::Null);
        let name = format!("mcp__{server}__{tool}").to_lowercase();
        let mut events = self.start_tool(id, &name, args);
        if phase == ItemPhase::Started || id.is_empty() {
            return events;
        }
        let mut result = item.get("result").filter(|r| !r.is_null()).cloned();
        // The exec stream spells this one key of the result its own way.
        if let Some(Value::Object(fields)) = &mut result
            && let Some(structured) = fields.remove("structured_content")
        {
            fields.insert("structuredContent".to_owned(), structured);
        }
        let finished = if item.get("status").and_then(Value::as_str) == Some("completed") {
            ToolFinished {
                call_id: id.to_owned(),
                ok: true,
                result,
                error: None,
            }
        } else {
            let error = item
                .get("error")
                .and_then(|e| e.get("message"))
                .and_then(Value::as_str)
                .map(error_text)
                .or_else(|| {
                    let text: Vec<&str> = result
                        .as_ref()
                        .and_then(|r| r.get("content"))
                        .and_then(Value::as_array)?
                        .iter()
                        .filter_map(|block| block.get("text").and_then(Value::as_str))
                        .collect();
                    (!text.is_empty()).then(|| text.join("\n"))
                });
            ToolFinished {
                call_id: id.to_owned(),
                ok: false,
                result: result.filter(|_| error.is_none()),
                error,
            }
        };
        events.push(Event::ToolFinished(finished));
        events
    }

    /// A call of an agent tool, such as `spawn_agent` or `wait`.
    fn on_collab_item(
        &mut self,
        item: &Map<String, Value>,
        id: &str,
        phase: ItemPhase,
    ) -> Vec<Event> {
        let field = |key| item.get(key).cloned().unwrap_or(Value::Null);
        let tool = item.get("tool").and_then(Value::as_str).unwrap_or("collab");
        let mut events = self.start_tool(
            id,
            &collab_tool(tool),
            json!({"tool": tool, "prompt": field("prompt"), "model": field("model")}),
        );
        if phase == ItemPhase::Completed && !id.is_empty() {
            events.push(Event::ToolFinished(ToolFinished {
                call_id: id.to_owned(),
                ok: item.get("status").and_then(Value::as_str) != Some("failed"),
                result: Some(json!({
                    "receiver_thread_ids": field("receiver_thread_ids"),
                    "agents_states": field("agents_states"),
                })),
                error: None,
            }));
        }
        events
    }

    /// A call of a tool that has no item type of its own. The item holds
    /// the tool's name alone: whether the call failed is not in the
    /// stream, so it always ends ok. `exec` is code mode, whose commands,
    /// edits, and MCP calls have items of their own.
    fn on_tool_call(
        &mut self,
        item: &Map<String, Value>,
        id: &str,
        phase: ItemPhase,
    ) -> Vec<Event> {
        let tool = item.get("tool").and_then(Value::as_str).unwrap_or("tool");
        if tool == "exec" {
            return Vec::new();
        }
        let mut events = self.start_tool(id, tool, json!({}));
        if phase == ItemPhase::Completed && !id.is_empty() {
            events.push(Event::ToolFinished(ToolFinished {
                call_id: id.to_owned(),
                ok: true,
                result: None,
                error: None,
            }));
        }
        events
    }

    /// Announces one tool call, once: a repeat of an already-started call
    /// id yields nothing, and a completed item whose start the stream
    /// never carried is backfilled here.
    fn start_tool(&mut self, call_id: &str, tool: &str, args: Value) -> Vec<Event> {
        if call_id.is_empty() || self.tools_started.iter().any(|seen| seen == call_id) {
            return Vec::new();
        }
        self.tools_started.push(call_id.to_owned());
        vec![Event::ToolStarted(ToolStarted {
            agent_id: String::new(),
            call_id: call_id.to_owned(),
            tool: tool.to_owned(),
            args,
            display_name: None,
        })]
    }

    /// Emits `agent.model_diverged` for an engine-reported reroute:
    /// once per turn, only when the served id differs from the
    /// requested one, both ids the reroute record's own. The reroute
    /// reason never reaches the wire; the raw log keeps the record.
    fn on_reroute(&mut self, requested: &str, served: &str) -> Vec<Event> {
        if self.diverged_emitted || requested == served {
            return Vec::new();
        }
        self.diverged_emitted = true;
        vec![Event::AgentModelDiverged(AgentModelDiverged {
            agent_id: String::new(),
            requested: requested.to_owned(),
            served: served.to_owned(),
        })]
    }
}

/// The `tool.finished` closing a completed `command_execution` item: ok
/// on exit 0, the result carrying `exit_code` and `aggregated_output`,
/// with the output repeated as `output` when it is a string.
fn command_finished(item: &Map<String, Value>, id: &str) -> Event {
    let output = item
        .get("aggregated_output")
        .cloned()
        .unwrap_or(Value::Null);
    let mut result = json!({
        "exit_code": item.get("exit_code").cloned().unwrap_or(Value::Null),
    });
    if output.is_string() {
        result["output"] = output.clone();
    }
    result["aggregated_output"] = output;
    Event::ToolFinished(ToolFinished {
        call_id: id.to_owned(),
        ok: item.get("exit_code").and_then(Value::as_i64) == Some(0),
        result: Some(result),
        error: None,
    })
}

/// The token counts of a usage report, read under the keys of its input,
/// cached input, and output figures.
fn token_usage(report: &Map<String, Value>, [input, cached, output]: [&str; 3]) -> TurnUsage {
    let count = |key| report.get(key).and_then(Value::as_u64);
    TurnUsage {
        input_tokens: count(input).unwrap_or(0),
        cached_input_tokens: count(cached),
        output_tokens: count(output).unwrap_or(0),
        cost_usd: None,
    }
}

/// The `(requested, served)` pair of an exec-stream reroute complaint:
/// an `error` item whose message reads
/// `model rerouted: <from> -> <to> (<reason>)`, the parenthesized
/// reason required. `None` for any other message.
fn parse_reroute(message: &str) -> Option<(&str, &str)> {
    let rest = message.strip_prefix("model rerouted: ")?;
    let (from, tail) = rest.split_once(" -> ")?;
    let (to, reason) = tail.split_once(" (")?;
    if !reason.ends_with(')') || from.is_empty() || to.is_empty() {
        return None;
    }
    Some((from, to))
}

/// The `codex app-server` drive for one watched turn: a stateful
/// JSON-RPC client and stream normalizer in one, since steering needs
/// the thread and turn ids only the stream carries.
///
/// The exec pipelines `initialize`, `initialized`, and the thread
/// request on stdin; this parser answers the thread response with
/// `turn/start`, preceded on a turn owing an engine-switch carry by
/// `thread/inject_items` delivering it, maps the notification stream
/// onto the same normalized events the exec path yields (items
/// translate to the exec shapes and ride the shared mapper), feeds
/// occupancy and the runtime model window from
/// `thread/tokenUsage/updated`, and delivers ladder steps as
/// `turn/steer` and the backstop as `turn/interrupt`. The watched
/// thread's `turn/completed` is the terminal signal; the server never
/// exits on its own, so the parser then reports the turn over and the
/// caller closes stdin.
///
/// Frames carrying a `params.threadId` other than the watched thread's
/// belong to a collaboration child: a spawned child emits no
/// `thread/started`, its id first appearing in the parent's
/// `collabAgentToolCall` item, and its whole per-thread stream is
/// distinguished only by that top-level id. Child threads surface as
/// observe-only native nodes at the lifecycle floor ([`NativeOp`]);
/// nothing of theirs touches the watched turn's text, usage gauge,
/// steer target, or terminal signal.
pub struct CodexAppServerParser {
    /// The shared exec-path normalizer: item mapping, stderr
    /// classification, and the turn outcome live here.
    exec: CodexParser,
    prompt: String,
    model: String,
    effort: Option<String>,
    /// The active turn id, from the `turn/start` response.
    turn: Option<String>,
    /// Frames awaiting a stdin write, drained via `take_stdin`.
    pending_stdin: Vec<String>,
    occupancy: Option<u64>,
    window: Option<u64>,
    /// The occupancy when the running compaction began.
    compacting: Option<u64>,
    /// Compactions observed on the stream and not yet taken.
    compactions: Vec<Compaction>,
    steered: u64,
    /// `session.steer` injections written so far; numbers their
    /// request ids above [`INJECT_ID_BASE`].
    injects: u64,
    /// Empty-input `turn/start` nudges written so far; numbers their
    /// request ids above [`NUDGE_ID_BASE`].
    nudges: u64,
    /// Lifecycle of the parent thread inside this ctx turn.
    state: DriveState,
    /// Finished children whose results the parent may not have seen yet.
    unseen_children: UnseenChildren,
    /// True once `interrupt` was called on this turn.
    interrupted: bool,
    /// The text sent in the initial `turn/start`, skipped once when
    /// codex echoes it as a `userMessage` item.
    pending_prompt_echo: Option<String>,
    /// `userMessage` item ids already processed, so `item/started` and
    /// `item/completed` for the same item do not confirm twice.
    seen_user_messages: HashSet<String>,
    /// Ladder steers written to stdin and awaiting their `userMessage`.
    pending_ladder_steers: Vec<PendingLadderSteer>,
    /// Accepted `steer_text` calls in call order, numbering each for
    /// [`TurnParser::unconfirmed_steers`].
    inject_calls: usize,
    /// `steer_text` injections written to stdin and awaiting their
    /// `userMessage`.
    pending_injects: Vec<PendingInject>,
    /// Collaboration child threads observed this turn, keyed by thread
    /// id.
    children: HashMap<String, ChildThread>,
    /// Multi-agent v2 child metadata `(name, model)` observed from
    /// `subAgentActivity` frames, keyed by child thread id.
    v2_children: HashMap<String, (Option<String>, Option<String>)>,
    /// Native-node lifecycle ops harvested and not yet taken.
    native_ops: Vec<NativeOp>,
    /// Whether the turn owes a carry.
    reports_carry: bool,
    /// The owed carry, going in as one `thread/inject_items` item after
    /// the thread response, ahead of a `turn/start` holding the send
    /// alone, which therefore never carries a definition's
    /// `system_prompt_extra`. `None` when the turn owes none, and on a
    /// fresh thread whose definition sets the extra: there the carry
    /// rides the prompt, so the extra stays ahead of it and is never
    /// dropped.
    inject: Option<CarryInject>,
    /// An owed carry riding the `turn/start` prompt awaits the engine's
    /// acceptance of the turn input: the `turn/start` acknowledgment or
    /// the watched thread's `turn/started`, whichever lands first.
    carry_pending: bool,
    /// The accepted carry's delivery, until taken.
    carry_delivery: Option<CarryDelivery>,
}

/// An engine-switch carry going in through `thread/inject_items`.
#[derive(Debug)]
enum CarryInject {
    /// Owed, awaiting the thread response.
    Owed(TurnCarry),
    /// Sent on `thread`; `send` opens the turn once codex acknowledges
    /// the inject.
    InFlight { thread: String, send: String },
}

/// Lifecycle state of the app-server parent thread inside one ctx turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DriveState {
    /// A parent turn is starting or running.
    Active,
    /// The parent's latest turn completed while live children remain.
    Idle,
    /// The ctx turn is over and stdin should close.
    Over,
}

/// Finished children whose results the parent may not have seen yet.
#[derive(Debug, Default)]
struct UnseenChildren {
    v1: bool,
    v2: bool,
}

impl UnseenChildren {
    fn any(&self) -> bool {
        self.v1 || self.v2
    }

    fn clear(&mut self) {
        self.v1 = false;
        self.v2 = false;
    }
}

/// One ladder steer written to stdin and awaiting its `userMessage`.
#[derive(Debug)]
struct PendingLadderSteer {
    id: u64,
    step: u64,
    text: String,
    via_turn_start: bool,
}

/// One `steer_text` injection written to stdin and awaiting its `userMessage`.
#[derive(Debug)]
struct PendingInject {
    index: usize,
    id: u64,
    text: String,
    via_turn_start: bool,
    rejected: bool,
}

/// One observed collaboration child thread.
#[derive(Debug, Default)]
struct ChildThread {
    /// The node closed; later frames for the thread are bookkeeping,
    /// except a fresh `turn/started`, which resets the entry.
    closed: bool,
    /// Multi-agent v2 child opened from `subAgentActivity`; direct
    /// app-server steering is unsupported.
    v2: bool,
    /// The child's latest completed agent message, carried on its close.
    final_text: Option<String>,
    /// The child's in-flight turn id: set by its `turn/started`
    /// (`params.turn.id`), cleared by the matching `turn/completed`.
    turn: Option<String>,
}

impl CodexAppServerParser {
    /// The drive for one watched turn.
    pub fn new(t: &TurnSpec) -> Self {
        let inject = t
            .carry
            .clone()
            .filter(|_| fresh_thread_extra(t).is_none())
            .map(CarryInject::Owed);
        Self {
            exec: CodexParser::new(t),
            prompt: effective_prompt(t),
            model: t.model.clone(),
            effort: t.effort.clone(),
            turn: None,
            pending_stdin: Vec::new(),
            occupancy: None,
            window: None,
            compacting: None,
            compactions: Vec::new(),
            steered: 0,
            injects: 0,
            nudges: 0,
            state: DriveState::Active,
            unseen_children: UnseenChildren::default(),
            interrupted: false,
            pending_prompt_echo: None,
            seen_user_messages: HashSet::new(),
            pending_ladder_steers: Vec::new(),
            inject_calls: 0,
            pending_injects: Vec::new(),
            children: HashMap::new(),
            v2_children: HashMap::new(),
            native_ops: Vec::new(),
            reports_carry: t.carry.is_some(),
            carry_pending: t.carry.is_some() && inject.is_none(),
            inject,
            carry_delivery: None,
        }
    }

    /// Writes one `turn/start` request on `thread` with the given `input`.
    fn send_turn_start(&mut self, id: u64, thread: &str, input: Value) {
        let mut params = Map::new();
        params.insert("threadId".to_owned(), json!(thread));
        params.insert("input".to_owned(), input);
        params.insert("model".to_owned(), json!(self.model));
        if let Some(effort) = &self.effort {
            params.insert("effort".to_owned(), json!(effort));
        }
        self.pending_stdin
            .push(frame(Some(id), "turn/start", Some(Value::Object(params))));
    }

    /// Writes the initial `turn/start` request on `thread`; its input is
    /// `send` when the carry went in by inject, the prompt otherwise.
    fn start_turn(&mut self, thread: &str, send: Option<&str>) {
        let text = send.unwrap_or(&self.prompt).to_owned();
        self.pending_prompt_echo = Some(text.clone());
        self.send_turn_start(TURN_REQ_ID, thread, json!([{"type": "text", "text": text}]));
    }

    /// Wakes the idle parent with an empty-input `turn/start` so queued
    /// child results reach the model inside the same ctx turn.
    fn start_nudge(&mut self) {
        let Some(thread) = self.exec.outcome.engine_session.clone() else {
            return;
        };
        self.nudges += 1;
        self.state = DriveState::Active;
        self.turn = None;
        self.send_turn_start(NUDGE_ID_BASE + self.nudges, &thread, json!([]));
    }

    fn has_live_children(&self) -> bool {
        self.children.values().any(|child| !child.closed)
    }

    /// Applies the turn-end rule while the parent is idle: keep stdin
    /// open for live children, promote any rejected `turn/steer` while
    /// children are live, wake with an empty `turn/start` if a finished
    /// child's result may be unseen, otherwise end the turn.
    fn settle_if_idle(&mut self) {
        if self.state != DriveState::Idle {
            return;
        }
        if self.interrupted {
            self.state = DriveState::Over;
            self.exec.settle(StopCause::Interrupted);
            return;
        }
        if self.has_live_children() {
            if let Some(pos) = self
                .pending_injects
                .iter()
                .position(|s| s.rejected && !s.via_turn_start)
                && let Some(thread) = self.exec.outcome.engine_session.clone()
            {
                self.injects += 1;
                let new_id = INJECT_ID_BASE + self.injects;
                let inject = &mut self.pending_injects[pos];
                inject.id = new_id;
                inject.via_turn_start = true;
                inject.rejected = false;
                let text = inject.text.clone();
                self.state = DriveState::Active;
                self.turn = None;
                self.send_turn_start(new_id, &thread, json!([{"type": "text", "text": text}]));
            }
            return;
        }
        if self.unseen_children.any() {
            self.unseen_children.clear();
            self.start_nudge();
            return;
        }
        self.state = DriveState::Over;
        self.exec.settle(StopCause::Completed);
    }

    /// Takes the inject in flight, leaving any other state untouched, so
    /// a duplicate or early inject response is a no-op.
    fn take_inflight(&mut self) -> Option<(String, String)> {
        match self
            .inject
            .take_if(|inject| matches!(inject, CarryInject::InFlight { .. }))
        {
            Some(CarryInject::InFlight { thread, send }) => Some((thread, send)),
            _ => None,
        }
    }

    /// The carry falls back to the prompt: `turn/start` carries the
    /// composed prompt, byte-identical to a turn that never injects, and
    /// one warning says why.
    fn carry_fallback(&mut self, thread: &str, reason: &str) -> Vec<Event> {
        self.carry_pending = true;
        self.start_turn(thread, None);
        vec![Event::Log(Log {
            level: "warn".to_owned(),
            message: format!("{reason}; the carry goes in the prompt"),
        })]
    }

    /// The engine accepted the turn input: the initial prompt reached the
    /// thread, and an owed carry riding that input is delivered.
    fn input_accepted(&mut self) {
        self.exec.prompt_delivery = PromptDelivery::Accepted;
        if std::mem::take(&mut self.carry_pending) {
            self.carry_delivery = Some(CarryDelivery::Prompt);
        }
    }

    /// Ends the turn failed and over: the server stays up after an
    /// error, so the caller must still shut it down.
    fn fatal(&mut self, message: Option<&str>, info: Option<&Value>) -> Vec<Event> {
        self.state = DriveState::Over;
        self.exec.fail(message, info)
    }

    /// Handles a JSON-RPC error response for request `id`.
    fn on_response_error(&mut self, id: u64, error: &Value) -> Vec<Event> {
        let message = error.get("message").and_then(Value::as_str);
        match id {
            // A nudge turn/start failure ends the turn failed.
            id if id >= NUDGE_ID_BASE => self.fatal(message, None),
            // A rejected inject stays in `pending_injects` so it
            // requeues at turn end; if the parent is idle waiting on
            // children after a turn/steer race, `settle_if_idle`
            // promotes it to `turn/start`.
            id if id >= INJECT_ID_BASE => {
                if let Some(pos) = self.pending_injects.iter().position(|s| s.id == id) {
                    if self.pending_injects[pos].via_turn_start {
                        return self.fatal(message, None);
                    }
                    self.pending_injects[pos].rejected = true;
                    self.settle_if_idle();
                }
                Vec::new()
            }
            // A failed steer leaves the step unacknowledged; the
            // turn-end fallback injects it. If it started an idle turn
            // that codex refused, return to idle and re-check settle.
            id if id > STEER_ID_BASE => {
                if let Some(pos) = self.pending_ladder_steers.iter().position(|s| s.id == id) {
                    let removed = self.pending_ladder_steers.remove(pos);
                    if removed.via_turn_start && self.state == DriveState::Active {
                        self.state = DriveState::Idle;
                        self.settle_if_idle();
                    }
                }
                Vec::new()
            }
            // The engine refused the backstop's interrupt (a stale
            // turn id, say), but the decision stands: the turn
            // reports interrupted and over, so the caller shuts the
            // server down instead of letting the turn burn on.
            INTERRUPT_REQ_ID => {
                self.state = DriveState::Over;
                self.exec.settle(StopCause::Interrupted);
                vec![Event::Log(Log {
                    level: "warn".to_owned(),
                    message: format!(
                        "codex turn/interrupt failed: {}; ending the turn",
                        error_text(message.unwrap_or_default())
                    ),
                })]
            }
            // Every inject error is the same `-32600`, so none can
            // be told apart: the carry falls back to the prompt.
            CARRY_INJECT_ID => {
                let Some((thread, _)) = self.take_inflight() else {
                    return Vec::new();
                };
                self.carry_fallback(
                    &thread,
                    &format!(
                        "codex thread/inject_items failed: {}",
                        error_text(message.unwrap_or_default())
                    ),
                )
            }
            // Handshake, thread, and turn/start failures end the turn.
            // Only the answer to the resume can say that the thread is
            // gone.
            _ => {
                self.exec.outcome.lost_session |=
                    id == THREAD_REQ_ID && message.is_some_and(is_lost_session);
                self.fatal(message, None)
            }
        }
    }

    /// One JSON-RPC response, matched to the request ctx wrote by its
    /// deterministic id.
    fn on_response(&mut self, id: u64, record: &Map<String, Value>, line: &str) -> Vec<Event> {
        if let Some(error) = record.get("error") {
            return self.on_response_error(id, error);
        }
        let result = record.get("result");
        let turn_id = result
            .and_then(|r| r.get("turn"))
            .and_then(|t| t.get("id"))
            .and_then(Value::as_str);
        match id {
            INIT_ID | INTERRUPT_REQ_ID => Vec::new(),
            THREAD_REQ_ID => {
                let Some(thread) = result
                    .and_then(|r| r.get("thread"))
                    .and_then(|t| t.get("id"))
                    .and_then(Value::as_str)
                    .filter(|t| !t.is_empty())
                else {
                    return self.fatal(Some("thread response carried no id"), None);
                };
                self.exec.outcome.engine_session = Some(thread.to_owned());
                let Some(CarryInject::Owed(carry)) = self.inject.take() else {
                    self.start_turn(thread, None);
                    return Vec::new();
                };
                let items = carry_items(&carry.text);
                if let Err(check) = check_carry_items(&items, &carry.text, INPUT_CAP) {
                    return self
                        .carry_fallback(thread, &format!("carry inject check failed: {check}"));
                }
                self.pending_stdin.push(frame(
                    Some(CARRY_INJECT_ID),
                    "thread/inject_items",
                    Some(json!({"threadId": thread, "items": items})),
                ));
                self.inject = Some(CarryInject::InFlight {
                    thread: thread.to_owned(),
                    send: carry.send,
                });
                Vec::new()
            }
            // The inject's acknowledgment delivers the carry; the turn
            // input is the send alone.
            CARRY_INJECT_ID => {
                if let Some((thread, send)) = self.take_inflight() {
                    self.carry_delivery = Some(CarryDelivery::Inject);
                    self.start_turn(&thread, Some(&send));
                }
                Vec::new()
            }
            TURN_REQ_ID => {
                self.input_accepted();
                self.state = DriveState::Active;
                if let Some(turn) = turn_id {
                    self.turn = Some(turn.to_owned());
                }
                Vec::new()
            }
            id if id >= NUDGE_ID_BASE => {
                self.state = DriveState::Active;
                if let Some(turn) = turn_id {
                    self.turn = Some(turn.to_owned());
                }
                Vec::new()
            }
            // Delivery of a steer is confirmed only by its `userMessage`
            // item; an idle-steer `turn/start` reply still names the new
            // turn id.
            id if id > STEER_ID_BASE => {
                if let Some(turn) = turn_id {
                    self.state = DriveState::Active;
                    self.turn = Some(turn.to_owned());
                }
                Vec::new()
            }
            _ => vec![degraded(line)],
        }
    }

    /// One server notification. Frames attributed to a child thread
    /// route to the child mapping; everything else is the watched
    /// thread's own stream.
    fn on_notification(
        &mut self,
        method: &str,
        params: Option<&Map<String, Value>>,
        line: &str,
    ) -> Vec<Event> {
        if let Some(child) = self.child_thread(params) {
            return self.on_child_notification(&child, method, params);
        }
        match method {
            "thread/started" => {
                // The thread response already names the watched thread;
                // a later thread/started must not rebind it.
                if self.exec.outcome.engine_session.is_none()
                    && let Some(id) = params
                        .and_then(|p| p.get("thread"))
                        .and_then(|t| t.get("id"))
                        .and_then(Value::as_str)
                        .filter(|id| !id.is_empty())
                {
                    self.exec.outcome.engine_session = Some(id.to_owned());
                }
                Vec::new()
            }
            "turn/started" => {
                self.input_accepted();
                self.state = DriveState::Active;
                if let Some(turn) = params
                    .and_then(|p| p.get("turn"))
                    .and_then(|t| t.get("id"))
                    .and_then(Value::as_str)
                {
                    self.turn = Some(turn.to_owned());
                }
                Vec::new()
            }
            "item/started" | "item/updated" => self.on_app_item(params, line, ItemPhase::Started),
            "item/completed" => self.on_app_item(params, line, ItemPhase::Completed),
            "item/agentMessage/delta" => {
                let delta = params
                    .and_then(|p| p.get("delta"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if delta.is_empty() {
                    return Vec::new();
                }
                // Best-effort display data; the completed item's full
                // snapshot is the truth.
                vec![Event::AgentText(AgentText {
                    agent_id: String::new(),
                    text: delta.to_owned(),
                    r#final: Some(false),
                })]
            }
            "thread/tokenUsage/updated" => self.on_token_usage(params),
            // The engine's reroute report: the serving model differed
            // from the requested one. The typed event carries the
            // record's own id pair; the reason stays raw-log-only.
            "model/rerouted" => {
                let from = params
                    .and_then(|p| p.get("fromModel"))
                    .and_then(Value::as_str)
                    .filter(|model| !model.is_empty());
                let to = params
                    .and_then(|p| p.get("toModel"))
                    .and_then(Value::as_str)
                    .filter(|model| !model.is_empty());
                let (Some(from), Some(to)) = (from, to) else {
                    return vec![degraded(line)];
                };
                self.exec.on_reroute(from, to)
            }
            "turn/completed" => self.on_turn_completed(params),
            "turn/failed" => {
                self.fail_error(params.and_then(|p| p.get("error")), None, StopCause::Error)
            }
            "error" => self.on_error_report(params, line),
            "account/rateLimits/updated" => self.on_rate_limits(params),
            "configWarning" => warning_log(params, "summary", line),
            "warning" => warning_log(params, "message", line),
            "item/commandExecution/outputDelta" => self.on_output_delta(params),
            // Known chatter carrying nothing the session needs. The
            // reasoning-summary deltas stream text the completed item
            // repeats whole.
            "thread/status/changed"
            | "thread/goal/updated"
            | "thread/goal/cleared"
            | "mcpServer/startupStatus/updated"
            | "remoteControl/status/changed"
            | "account/updated"
            | "turn/diff/updated"
            | "turn/plan/updated"
            | "item/reasoning/summaryPartAdded"
            | "item/reasoning/summaryTextDelta" => Vec::new(),
            _ => vec![degraded(line)],
        }
    }

    /// A running command's output chunk, streamed before the item
    /// completes (an interrupted command never does). A chunk for a call
    /// the stream has not started yet is dropped, so `tool.output` never
    /// precedes its `tool.started`.
    fn on_output_delta(&self, params: Option<&Map<String, Value>>) -> Vec<Event> {
        let field = |key| {
            params
                .and_then(|p| p.get(key))
                .and_then(Value::as_str)
                .unwrap_or("")
        };
        let (call_id, chunk) = (field("itemId"), field("delta"));
        if call_id.is_empty()
            || chunk.is_empty()
            || !self.exec.tools_started.iter().any(|seen| seen == call_id)
        {
            return Vec::new();
        }
        vec![Event::ToolOutput(ToolOutput {
            call_id: call_id.to_owned(),
            chunk: chunk.to_owned(),
        })]
    }

    /// A usage report, sent after every request. `last` is that request,
    /// whose tokens are the conversation's context, and `total` adds up
    /// every request of the thread. A resume repeats the report of the
    /// thread's last turn under that turn's id: it sets the gauge, and the
    /// running turn spent none of it. `modelContextWindow` is the runtime
    /// window.
    fn on_token_usage(&mut self, params: Option<&Map<String, Value>>) -> Vec<Event> {
        let Some(usage) = params
            .and_then(|p| p.get("tokenUsage"))
            .and_then(Value::as_object)
        else {
            return Vec::new();
        };
        if let Some(window) = usage.get("modelContextWindow").and_then(Value::as_u64) {
            self.window = Some(window);
        }
        if let Some(tokens) = usage
            .get("last")
            .and_then(|last| last.get("totalTokens"))
            .and_then(Value::as_u64)
        {
            self.occupancy = Some(tokens);
        }
        let turn = params.and_then(|p| p.get("turnId")).and_then(Value::as_str);
        let total = usage.get("total").and_then(Value::as_object);
        match total {
            Some(total) if turn.is_some() && turn == self.turn.as_deref() => {
                self.exec.waiting = None;
                self.exec.on_thread_totals(token_usage(
                    total,
                    ["inputTokens", "cachedInputTokens", "outputTokens"],
                ))
            }
            _ => Vec::new(),
        }
    }

    /// The terminal signal for one parent turn: failed and interrupted
    /// end the ctx turn at once; completed enters the turn-end rule so
    /// live children keep stdin open and unseen child results trigger a
    /// nudge turn.
    fn on_turn_completed(&mut self, params: Option<&Map<String, Value>>) -> Vec<Event> {
        let turn = params.and_then(|p| p.get("turn"));
        let status = turn
            .and_then(|t| t.get("status"))
            .and_then(Value::as_str)
            .unwrap_or("");
        self.turn = None;
        match terminal_cause(Some(status)) {
            StopCause::Completed => {
                self.exec.waiting = None;
                self.state = DriveState::Idle;
                self.unseen_children.v1 = false;
                self.settle_if_idle();
                Vec::new()
            }
            StopCause::Interrupted => {
                self.state = DriveState::Over;
                self.exec.settle(StopCause::Interrupted);
                Vec::new()
            }
            cause => self.fail_error(
                turn.and_then(|t| t.get("error")),
                Some(&format!("turn ended with status {status:?}")),
                cause,
            ),
        }
    }

    /// A failed request: codex repeats it when `willRetry`, and else ends
    /// the turn with a `turn/completed` that repeats the error.
    fn on_error_report(&mut self, params: Option<&Map<String, Value>>, line: &str) -> Vec<Event> {
        let error = params.and_then(|p| p.get("error"));
        let text = |key| error.and_then(|e| e.get(key)).and_then(Value::as_str);
        let info = error.and_then(|e| e.get("codexErrorInfo"));
        let message = text("message").or_else(|| info.and_then(Value::as_str));
        let Some(message) = message else {
            return vec![degraded(line)];
        };
        if params
            .and_then(|p| p.get("willRetry"))
            .and_then(Value::as_bool)
            != Some(true)
        {
            return self.exec.on_failure(Some(message), info);
        }
        match text("additionalDetails") {
            Some(cause) => self.exec.on_retry(message, cause, info),
            None => self.exec.on_retry("Reconnecting", message, info),
        }
    }

    /// Ends the turn failed on the engine's error object.
    fn fail_error(
        &mut self,
        error: Option<&Value>,
        fallback: Option<&str>,
        cause: StopCause,
    ) -> Vec<Event> {
        let message = error
            .and_then(|e| e.get("message"))
            .and_then(Value::as_str)
            .or(fallback);
        self.state = DriveState::Over;
        self.exec.settle(cause);
        self.exec
            .on_failure(message, error.and_then(|e| e.get("codexErrorInfo")))
    }

    /// A rolling rate-limit snapshot: a routine usage update carries
    /// nothing the turn needs, but one reporting a reached limit is the
    /// authoritative rate-limit signal - it flags the turn for the
    /// rate-limit policy and logs the limit. Its reset wins over one read
    /// from an error's copy; a snapshot without a reset keeps that one.
    fn on_rate_limits(&mut self, params: Option<&Map<String, Value>>) -> Vec<Event> {
        let Some(mut signal) = params
            .and_then(|p| p.get("rateLimits"))
            .and_then(Value::as_object)
            .and_then(rate_limit_signal)
        else {
            return Vec::new();
        };
        let message = signal.detail.clone();
        if signal.reset_unix.is_none() {
            signal.reset_unix = self
                .exec
                .outcome
                .rate_limit
                .as_ref()
                .and_then(|s| s.reset_unix);
        }
        self.exec.outcome.rate_limit = Some(signal);
        vec![Event::Log(Log {
            level: "warn".to_owned(),
            message,
        })]
    }

    /// One item notification, translated to the exec stream's shape and
    /// run through the shared mapper so both paths normalize alike.
    fn on_app_item(
        &mut self,
        params: Option<&Map<String, Value>>,
        line: &str,
        phase: ItemPhase,
    ) -> Vec<Event> {
        let Some(item) = params
            .and_then(|p| p.get("item"))
            .and_then(Value::as_object)
        else {
            return vec![degraded(line)];
        };
        let kind = item.get("type").and_then(Value::as_str);
        match kind {
            Some("userMessage") => {
                self.on_user_message(item);
                return Vec::new();
            }
            // A pause the model asked for carries no new information.
            Some("sleep") => return Vec::new(),
            Some("contextCompaction") => return self.on_compaction(line, phase),
            Some("subAgentActivity") => {
                self.on_sub_agent_activity(item);
                return Vec::new();
            }
            Some("collabAgentToolCall") => self.track_children(item),
            _ => {}
        }
        // A synchronous parent tool completing on the active turn lets the
        // next model request carry queued child results. Yielded shell
        // commands and late completions from earlier turns do not re-sample
        // the model, so they keep unseen child results intact.
        if phase == ItemPhase::Completed
            && self.state == DriveState::Active
            && params
                .and_then(|p| p.get("turnId"))
                .and_then(Value::as_str)
                .is_some_and(|id| self.turn.as_deref() == Some(id))
            && matches!(
                kind,
                Some(
                    "fileChange"
                        | "webSearch"
                        | "imageView"
                        | "mcpToolCall"
                        | "collabAgentToolCall"
                )
            )
        {
            self.unseen_children.clear();
        }
        match exec_shaped_item(item) {
            Some(mapped) => self.exec.on_item(&mapped, line, phase),
            None => vec![degraded(line)],
        }
    }

    /// Confirms steer delivery when codex echoes the steer text as a
    /// parent `userMessage` item.
    fn on_user_message(&mut self, item: &Map<String, Value>) {
        let Some(text) = user_message_text(item) else {
            return;
        };
        if let Some(id) = item
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
            && !self.seen_user_messages.insert(id.to_owned())
        {
            return;
        }
        if self.pending_prompt_echo.as_deref() == Some(text.as_str()) {
            self.pending_prompt_echo = None;
            return;
        }
        if let Some(pos) = self.pending_injects.iter().position(|s| s.text == text) {
            self.pending_injects.remove(pos);
            return;
        }
        if let Some(pos) = self
            .pending_ladder_steers
            .iter()
            .position(|s| s.text == text)
        {
            let steer = self.pending_ladder_steers.remove(pos);
            self.steered = self.steered.max(steer.step);
        }
    }

    /// Tracks multi-agent v2 child identity and metadata from
    /// `subAgentActivity`, opening on `started` and closing any open child
    /// on `completed` or `interrupted`.
    fn on_sub_agent_activity(&mut self, item: &Map<String, Value>) {
        let Some(thread) = item
            .get("agentThreadId")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
        else {
            return;
        };
        let name = item
            .get("agentPath")
            .and_then(Value::as_str)
            .and_then(agent_path_name);
        let model = item
            .get("model")
            .and_then(Value::as_str)
            .filter(|m| !m.is_empty())
            .map(str::to_owned);
        let meta = self.v2_children.entry(thread.to_owned()).or_default();
        if let Some(name) = name {
            meta.0 = Some(name);
        }
        if let Some(model) = model {
            meta.1 = Some(model);
        }
        let (known_name, known_model) = (meta.0.clone(), meta.1.clone());
        let kind = item.get("kind").and_then(Value::as_str).unwrap_or("");
        match kind {
            "started" => {
                if let Some(child) = self.children.get_mut(thread) {
                    child.v2 = true;
                    return;
                }
                let call_id = item
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|id| !id.is_empty());
                self.open_child(
                    thread,
                    call_id,
                    known_name.as_deref(),
                    None,
                    known_model.as_deref(),
                    Some("started"),
                    false,
                    true,
                );
            }
            "interacted" => {
                if let Some(child) = self.children.get_mut(thread) {
                    child.v2 = true;
                }
            }
            "completed" | "interrupted" => {
                let mut open_message = None;
                let mut was_open = false;
                if let Some(child) = self.children.get_mut(thread) {
                    child.v2 = true;
                    if !child.closed {
                        was_open = true;
                        open_message = child.final_text.take();
                    }
                }
                if was_open {
                    let end = if kind == "completed" {
                        NativeEnd::Completed {
                            message: open_message.clone(),
                        }
                    } else {
                        NativeEnd::Failed {
                            cause: StopCause::Interrupted,
                            message: kind.to_owned(),
                        }
                    };
                    self.finish_child(thread, kind, open_message, end);
                }
            }
            _ => {}
        }
    }

    /// The thread a frame belongs to, when it is not the watched one.
    /// Frames without a top-level `threadId` (the drive's own responses,
    /// and pre-attribution notification shapes) read as the watched
    /// thread's, as does everything before the thread response names it.
    fn child_thread(&self, params: Option<&Map<String, Value>>) -> Option<String> {
        let thread = params
            .and_then(|p| p.get("threadId"))
            .and_then(Value::as_str)?;
        let main = self.exec.outcome.engine_session.as_deref()?;
        (thread != main).then(|| thread.to_owned())
    }

    /// One notification on a child thread. The child is observe-only at
    /// the lifecycle floor: its spend and terminal state ride native
    /// ops, its conversation stays off the watched turn's typed stream,
    /// and anything unrecognized is bookkeeping the raw log already
    /// holds.
    fn on_child_notification(
        &mut self,
        thread: &str,
        method: &str,
        params: Option<&Map<String, Value>>,
    ) -> Vec<Event> {
        match method {
            // A spawned child emits no thread/started; its turn/started
            // arriving cold covers an announcement item the stream never
            // carried. On a closed entry it is a send_input re-drive:
            // the entry resets and a fresh node opens, so the old node
            // is never reattached. No spawn prompt exists for the
            // re-driven turn; the fresh node opens bare.
            "turn/started" => {
                let was_v2 = self.children.get(thread).is_some_and(|c| c.v2)
                    || self.v2_children.contains_key(thread);
                if self.children.get(thread).is_some_and(|c| c.closed) {
                    self.children.remove(thread);
                }
                if self.children.contains_key(thread) {
                    // The announced child's first turn began: its node,
                    // opened idle at the announcement, goes live.
                    self.native_ops.push(NativeOp::TurnStarted {
                        key: thread.to_owned(),
                    });
                } else {
                    let (name, model) = self.v2_children.get(thread).cloned().unwrap_or_default();
                    self.open_child(
                        thread,
                        None,
                        name.as_deref(),
                        None,
                        model.as_deref(),
                        None,
                        true,
                        was_v2,
                    );
                }
                if let Some(child) = self.children.get_mut(thread) {
                    child.turn = params
                        .and_then(|p| p.get("turn"))
                        .and_then(|t| t.get("id"))
                        .and_then(Value::as_str)
                        .map(str::to_owned);
                }
            }
            "item/completed" => {
                let text = params
                    .and_then(|p| p.get("item"))
                    .and_then(Value::as_object)
                    .filter(|item| item.get("type").and_then(Value::as_str) == Some("agentMessage"))
                    .and_then(|item| item.get("text"))
                    .and_then(Value::as_str)
                    .filter(|text| !text.is_empty());
                if let Some(text) = text
                    && let Some(child) = self.children.get_mut(thread)
                    && !child.closed
                {
                    child.final_text = Some(text.to_owned());
                    let mut update = child_update(thread, TaskPhase::Updated);
                    update.summary = Some(text.to_owned());
                    self.native_ops.push(NativeOp::Update {
                        key: thread.to_owned(),
                        update,
                    });
                }
            }
            "thread/tokenUsage/updated" => {
                let total = params
                    .and_then(|p| p.get("tokenUsage"))
                    .and_then(|u| u.get("total"))
                    .and_then(|t| t.get("totalTokens"))
                    .and_then(Value::as_u64);
                if let Some(tokens) = total
                    && self.children.get(thread).is_some_and(|c| !c.closed)
                {
                    let mut update = child_update(thread, TaskPhase::Updated);
                    update.usage = Some(TaskUsage {
                        tokens,
                        tool_uses: 0,
                        duration_ms: 0,
                    });
                    self.native_ops.push(NativeOp::Update {
                        key: thread.to_owned(),
                        update,
                    });
                }
            }
            "turn/completed" => self.on_child_turn_completed(thread, params),
            "turn/failed" if self.children.get(thread).is_some_and(|c| !c.closed) => {
                let detail = params
                    .and_then(|p| p.get("error"))
                    .and_then(|e| e.get("message"))
                    .and_then(Value::as_str)
                    .map(error_text);
                let message = match &detail {
                    Some(detail) => format!("failed: {detail}"),
                    None => "failed".to_owned(),
                };
                self.finish_child(
                    thread,
                    "failed",
                    detail,
                    NativeEnd::Failed {
                        message,
                        cause: StopCause::Error,
                    },
                );
            }
            _ => {}
        }
        Vec::new()
    }

    /// A child thread's terminal signal: `completed` closes its node
    /// completed carrying the child's final message; any other status
    /// closes it failed with the engine's status string.
    fn on_child_turn_completed(&mut self, thread: &str, params: Option<&Map<String, Value>>) {
        let turn = params.and_then(|p| p.get("turn"));
        let turn_id = turn.and_then(|t| t.get("id")).and_then(Value::as_str);
        if let Some(child) = self.children.get_mut(thread)
            && turn_id.is_some()
            && child.turn.as_deref() == turn_id
        {
            child.turn = None;
        }
        if self.children.get(thread).is_none_or(|c| c.closed) {
            return;
        }
        let message = self
            .children
            .get_mut(thread)
            .and_then(|c| c.final_text.take());
        let status = turn
            .and_then(|t| t.get("status"))
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_owned();
        let end = if status == "completed" {
            NativeEnd::Completed {
                message: message.clone(),
            }
        } else {
            let detail = turn
                .and_then(|t| t.get("error"))
                .and_then(|e| e.get("message"))
                .and_then(Value::as_str)
                .map(error_text);
            NativeEnd::Failed {
                cause: terminal_cause(Some(&status)),
                message: match detail {
                    Some(detail) => format!("{status}: {detail}"),
                    None => status.clone(),
                },
            }
        };
        self.finish_child(thread, &status, message, end);
    }

    /// Closes a child on its own turn end, records that its result may
    /// need delivery to the parent, and advances an idle parent.
    fn finish_child(
        &mut self,
        thread: &str,
        status: &str,
        summary: Option<String>,
        end: NativeEnd,
    ) {
        let is_v2 = self.children.get(thread).is_some_and(|c| c.v2);
        self.push_child_close(thread, status, summary, end);
        if is_v2 {
            self.unseen_children.v2 = true;
        } else {
            self.unseen_children.v1 = true;
        }
        self.settle_if_idle();
    }

    /// A compaction of the conversation. Codex reports the size of the new
    /// context before the item completes; without a figure on each side
    /// there is nothing to report.
    fn on_compaction(&mut self, line: &str, phase: ItemPhase) -> Vec<Event> {
        if phase == ItemPhase::Started {
            self.compacting = self.occupancy;
            return Vec::new();
        }
        let (Some(tokens_before), Some(tokens_after)) = (self.compacting.take(), self.occupancy)
        else {
            return vec![degraded(line)];
        };
        self.compactions.push(Compaction {
            tokens_before,
            tokens_after,
            trigger: None,
        });
        Vec::new()
    }

    /// The children named by a `collabAgentToolCall` on the watched
    /// thread (`spawnAgent`, `wait`, and peers). Its
    /// `receiverThreadIds`/`agentsStates` payload is the authoritative
    /// child announcement - the child thread id first appears here.
    fn track_children(&mut self, item: &Map<String, Value>) {
        let tool = item.get("tool").and_then(Value::as_str);
        let call_id = item
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty());
        let prompt = item.get("prompt").and_then(Value::as_str);
        let model = item.get("model").and_then(Value::as_str);
        let states = item.get("agentsStates").and_then(Value::as_object);
        let receivers: Vec<&str> = item
            .get("receiverThreadIds")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        let mut opened: Vec<&str> = Vec::new();
        for thread in &receivers {
            if !self.children.contains_key(*thread) {
                let initial = states
                    .and_then(|s| s.get(*thread))
                    .and_then(|entry| entry.get("status"))
                    .and_then(Value::as_str);
                let name = prompt.and_then(child_name);
                self.open_child(
                    thread,
                    call_id,
                    name.as_deref(),
                    prompt,
                    model,
                    initial,
                    false,
                    false,
                );
                opened.push(thread);
            }
        }
        // States echoed for children: a terminal state closes a node whose
        // own turn end was missed or happened in an earlier turn, and any
        // non-terminal state on an already-tracked child rides a status
        // update. A sendInput item is exempt: it completes before the
        // re-driven turn starts, so its echo is the child's pre-send
        // snapshot, never a receipt, and must not close a running node.
        if let Some(states) = states
            && tool != Some("sendInput")
        {
            let mut closed_any = false;
            for (thread, entry) in states {
                if self.children.get(thread).is_none_or(|c| c.closed) {
                    continue;
                }
                let reported = entry.get("status").and_then(Value::as_str).unwrap_or("");
                let message = entry
                    .get("message")
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                if is_terminal_child_status(reported) {
                    if reported == "completed" {
                        let message = message.or_else(|| {
                            self.children
                                .get_mut(thread)
                                .and_then(|c| c.final_text.take())
                        });
                        self.push_child_close(
                            thread,
                            reported,
                            message.clone(),
                            NativeEnd::Completed { message },
                        );
                    } else {
                        let detail = message.as_deref().map(error_text).filter(|d| !d.is_empty());
                        let end_message = match &detail {
                            Some(detail) => format!("{reported}: {detail}"),
                            None => reported.to_owned(),
                        };
                        self.push_child_close(
                            thread,
                            reported,
                            detail,
                            NativeEnd::Failed {
                                cause: if reported == "interrupted" {
                                    StopCause::Interrupted
                                } else {
                                    StopCause::Error
                                },
                                message: end_message,
                            },
                        );
                    }
                    closed_any = true;
                } else if !opened.contains(&thread.as_str()) && !reported.is_empty() {
                    let mut update = child_update(thread, TaskPhase::Updated);
                    update.status = Some(reported.to_owned());
                    self.native_ops.push(NativeOp::Update {
                        key: thread.clone(),
                        update,
                    });
                }
            }
            if closed_any {
                self.settle_if_idle();
            }
        }
    }

    /// Tracks a child thread on first sighting, opening its native node
    /// under the reporting agent; a thread already tracked is a no-op.
    /// The announcing collab item carries the spawn prompt, model, and
    /// initial state, and announces ahead of the child's first turn
    /// (`turn_live` false); a child first seen by its own `turn/started`
    /// opens bare and live. `transcript` stays `None` - no per-child
    /// transcript source exists, so the node stands on the lifecycle
    /// floor.
    #[expect(
        clippy::too_many_arguments,
        reason = "v1 collab items and v2 subAgentActivity carry distinct optional metadata"
    )]
    fn open_child(
        &mut self,
        thread: &str,
        call_id: Option<&str>,
        name: Option<&str>,
        description: Option<&str>,
        model: Option<&str>,
        status: Option<&str>,
        turn_live: bool,
        v2: bool,
    ) {
        if self.children.contains_key(thread) {
            return;
        }
        self.children.insert(
            thread.to_owned(),
            ChildThread {
                v2,
                ..ChildThread::default()
            },
        );
        self.native_ops.push(NativeOp::Open {
            key: thread.to_owned(),
            parent: None,
            name: name.filter(|n| !n.is_empty()).map(str::to_owned),
            model: model.filter(|m| !m.is_empty()).map(str::to_owned),
            phase_index: None,
            phase_title: None,
            transcript: None,
            turn_live,
            steerable: !v2,
        });
        let mut update = child_update(thread, TaskPhase::Started);
        update.call_id = call_id.map(str::to_owned);
        update.status = status.map(str::to_owned);
        update.description = description.map(str::to_owned);
        self.native_ops.push(NativeOp::Update {
            key: thread.to_owned(),
            update,
        });
    }

    /// The named child thread's in-flight turn id: set by its
    /// `turn/started`, cleared by the matching `turn/completed`. A
    /// `turn/steer` at the child requires it as `expectedTurnId`.
    pub fn child_turn(&self, thread: &str) -> Option<&str> {
        self.children.get(thread).and_then(|c| c.turn.as_deref())
    }

    /// Queues one `turn/steer` frame carrying the text as plain input.
    fn push_steer(&mut self, id: u64, thread: &str, turn: &str, text: &str) {
        self.pending_stdin.push(frame(
            Some(id),
            "turn/steer",
            Some(json!({
                "threadId": thread,
                "expectedTurnId": turn,
                "input": [{"type": "text", "text": text}],
            })),
        ));
    }

    /// Marks a child closed and pushes its finished update and close.
    fn push_child_close(
        &mut self,
        thread: &str,
        status: &str,
        summary: Option<String>,
        end: NativeEnd,
    ) {
        if let Some(child) = self.children.get_mut(thread) {
            child.closed = true;
            child.turn = None;
        }
        let mut update = child_update(thread, TaskPhase::Finished);
        update.status = Some(status.to_owned());
        update.summary = summary;
        self.native_ops.push(NativeOp::Update {
            key: thread.to_owned(),
            update,
        });
        self.native_ops.push(NativeOp::Close {
            key: thread.to_owned(),
            end,
        });
    }
}

/// Whether a `collabAgentToolCall` `agentsStates` status is terminal.
fn is_terminal_child_status(status: &str) -> bool {
    matches!(
        status,
        "completed" | "errored" | "failed" | "shutdown" | "interrupted" | "notFound"
    )
}

/// A node-attributed task update for a child thread; the session layer
/// stamps the node's agent id.
fn child_update(thread: &str, phase: TaskPhase) -> TaskUpdate {
    TaskUpdate {
        agent_id: String::new(),
        task_id: thread.to_owned(),
        phase,
        call_id: None,
        status: None,
        description: None,
        summary: None,
        usage: None,
    }
}

/// A node label from the spawn prompt: its first non-empty line, capped
/// at 80 characters. Codex reports no nickname for a spawned child, so
/// the prompt is the only human-readable descriptor the stream carries.
fn child_name(prompt: &str) -> Option<String> {
    let line = prompt.lines().find(|line| !line.trim().is_empty())?.trim();
    Some(line.chars().take(80).collect())
}

/// The last non-empty segment of a v2 child's `agentPath` (for example
/// `"/root/kid"` -> `"kid"`).
fn agent_path_name(path: &str) -> Option<String> {
    path.rsplit('/')
        .find(|part| !part.is_empty())
        .map(str::to_owned)
}

/// Joins the text parts of a `userMessage` item's `content` array.
fn user_message_text(item: &Map<String, Value>) -> Option<String> {
    let parts = item.get("content")?.as_array()?;
    let mut text = String::new();
    for part in parts {
        if part.get("type").and_then(Value::as_str) == Some("text")
            && let Some(chunk) = part.get("text").and_then(Value::as_str)
        {
            text.push_str(chunk);
        }
    }
    (!text.is_empty()).then_some(text)
}

/// The normalized tool name for a collaboration operation: the item's
/// `tool` field in snake case, the model-facing tools' spelling.
/// App-server spells it in camel case (`spawnAgent`).
fn collab_tool(tool: &str) -> String {
    let mut out = String::with_capacity(tool.len() + 2);
    for c in tool.chars() {
        if c.is_ascii_uppercase() {
            out.push('_');
            out.push(c.to_ascii_lowercase());
        } else {
            out.push(c);
        }
    }
    out
}

impl CodexAppServerParser {
    fn read_line(&mut self, line: &str) -> Vec<Event> {
        let Ok(Value::Object(record)) = serde_json::from_str::<Value>(line) else {
            return vec![degraded(line)];
        };
        if let Some(method) = record.get("method").and_then(Value::as_str) {
            // A server-initiated request (approvals) cannot arrive under
            // approvalPolicy "never"; one that does degrades visibly and
            // the stall timer ends the turn.
            if record.contains_key("id") {
                return vec![degraded(line)];
            }
            let method = method.to_owned();
            let params = record.get("params").and_then(Value::as_object).cloned();
            return self.on_notification(&method, params.as_ref(), line);
        }
        if let Some(id) = record.get("id").and_then(Value::as_u64) {
            return self.on_response(id, &record, line);
        }
        vec![degraded(line)]
    }
}

impl TurnParser for CodexAppServerParser {
    fn feed_line(&mut self, line: &str) -> Vec<Event> {
        fit_events(self.read_line(line))
    }

    fn feed_stderr_line(&mut self, line: &str) -> Vec<Event> {
        self.exec.feed_stderr_line(line)
    }

    fn engine_session(&self) -> Option<String> {
        self.exec.outcome.engine_session.clone()
    }

    fn occupancy(&self) -> Option<u64> {
        self.occupancy
    }

    fn context_window(&self) -> Option<u64> {
        self.window
    }

    fn steer(&mut self, step: u64, message: &str) -> bool {
        if self.state == DriveState::Over {
            return false;
        }
        let Some(thread) = self.exec.outcome.engine_session.clone() else {
            return false;
        };
        let id = STEER_ID_BASE + step;
        let via_turn_start = self.state == DriveState::Idle;
        if via_turn_start {
            self.state = DriveState::Active;
            self.turn = None;
            self.send_turn_start(id, &thread, json!([{"type": "text", "text": message}]));
        } else {
            let Some(turn) = self.turn.clone() else {
                return false;
            };
            self.push_steer(id, &thread, &turn, message);
        }
        self.pending_ladder_steers.push(PendingLadderSteer {
            id,
            step,
            text: message.to_owned(),
            via_turn_start,
        });
        true
    }

    fn steered(&self) -> u64 {
        self.steered
    }

    fn steer_text(&mut self, text: &str) -> bool {
        if self.state == DriveState::Over {
            return false;
        }
        let Some(thread) = self.exec.outcome.engine_session.clone() else {
            return false;
        };
        if self.state == DriveState::Idle {
            self.injects += 1;
            let id = INJECT_ID_BASE + self.injects;
            let index = self.inject_calls;
            self.inject_calls += 1;
            self.state = DriveState::Active;
            self.turn = None;
            self.send_turn_start(id, &thread, json!([{"type": "text", "text": text}]));
            self.pending_injects.push(PendingInject {
                index,
                id,
                text: text.to_owned(),
                via_turn_start: true,
                rejected: false,
            });
            return true;
        }
        let Some(turn) = self.turn.clone() else {
            return false;
        };
        self.injects += 1;
        let id = INJECT_ID_BASE + self.injects;
        let index = self.inject_calls;
        self.inject_calls += 1;
        self.push_steer(id, &thread, &turn, text);
        self.pending_injects.push(PendingInject {
            index,
            id,
            text: text.to_owned(),
            via_turn_start: false,
            rejected: false,
        });
        true
    }

    fn unconfirmed_steers(&self) -> Vec<usize> {
        self.pending_injects.iter().map(|s| s.index).collect()
    }

    fn steer_native_text(&mut self, key: &str, text: &str) -> bool {
        if self.state == DriveState::Over {
            return false;
        }
        // The engine rejects turn/steer at a v2 child and at any child
        // with no in-flight turn, so both refuse here without writing a
        // frame.
        let Some(child) = self.children.get(key) else {
            return false;
        };
        if child.closed || child.v2 {
            return false;
        }
        let Some(turn) = child.turn.clone() else {
            return false;
        };
        self.injects += 1;
        self.push_steer(INJECT_ID_BASE + self.injects, key, &turn, text);
        true
    }

    fn interrupt(&mut self) -> bool {
        if self.state == DriveState::Over {
            return false;
        }
        if self.state == DriveState::Idle {
            self.interrupted = true;
            self.state = DriveState::Over;
            self.exec.settle(StopCause::Interrupted);
            return true;
        }
        let (Some(thread), Some(turn)) = (self.exec.outcome.engine_session.clone(), &self.turn)
        else {
            return false;
        };
        self.interrupted = true;
        self.pending_stdin.push(frame(
            Some(INTERRUPT_REQ_ID),
            "turn/interrupt",
            Some(json!({"threadId": thread, "turnId": turn})),
        ));
        true
    }

    fn background_wait(&self) -> bool {
        self.state == DriveState::Idle && self.has_live_children()
    }

    fn answer_waiting(&self) -> bool {
        !matches!(
            self.exec.outcome.end,
            Some(TurnEnd::Failed | TurnEnd::Interrupted)
        ) && (self.state == DriveState::Idle
            || (self.state == DriveState::Over
                && self.exec.outcome.end == Some(TurnEnd::Completed)))
    }

    fn take_native_ops(&mut self) -> Vec<NativeOp> {
        let ops = std::mem::take(&mut self.native_ops);
        ops.into_iter().map(fit_op).collect()
    }

    fn take_questions(&mut self) -> Vec<NativeQuestion> {
        self.exec.take_questions()
    }

    fn take_compactions(&mut self) -> Vec<Compaction> {
        std::mem::take(&mut self.compactions)
    }

    fn take_stdin(&mut self) -> Vec<String> {
        std::mem::take(&mut self.pending_stdin)
    }

    fn turn_over(&self) -> bool {
        self.state == DriveState::Over
    }

    fn reports_carry(&self) -> bool {
        self.reports_carry
    }

    fn take_carry_delivery(&mut self) -> Option<CarryDelivery> {
        self.carry_delivery.take()
    }

    fn finish(self: Box<Self>) -> TurnOutcome {
        let answered = self.answer_waiting();
        self.exec.into_outcome(answered)
    }
}

/// Translates an app-server item to the exec stream's shape -
/// `snake_case` type and field names over identical payloads - so the
/// shared mapper covers both. `None` means the item type is unknown and
/// the caller degrades the line.
fn exec_shaped_item(item: &Map<String, Value>) -> Option<Map<String, Value>> {
    let mapped_type = match item.get("type").and_then(Value::as_str)? {
        "agentMessage" => "agent_message",
        "reasoning" => "reasoning",
        "commandExecution" => "command_execution",
        "fileChange" => "file_change",
        "webSearch" => "web_search",
        "imageView" => "image_view",
        "mcpToolCall" => "mcp_tool_call",
        "collabAgentToolCall" => "collab_tool_call",
        "error" => "error",
        _ => return None,
    };
    let mut out = Map::new();
    out.insert("type".to_owned(), json!(mapped_type));
    for (from, to) in [
        ("id", "id"),
        ("text", "text"),
        ("delivery", "delivery"),
        ("questions", "questions"),
        ("command", "command"),
        ("aggregatedOutput", "aggregated_output"),
        ("exitCode", "exit_code"),
        ("changes", "changes"),
        ("status", "status"),
        ("query", "query"),
        ("action", "action"),
        ("results", "results"),
        ("path", "path"),
        ("message", "message"),
        ("server", "server"),
        ("tool", "tool"),
        ("arguments", "arguments"),
        ("result", "result"),
        ("error", "error"),
        ("prompt", "prompt"),
        ("model", "model"),
        ("receiverThreadIds", "receiver_thread_ids"),
        ("agentsStates", "agents_states"),
    ] {
        if let Some(value) = item.get(from) {
            out.insert(to.to_owned(), value.clone());
        }
    }
    // App-server reasoning carries summary fragments where the exec
    // stream carries one text field.
    if mapped_type == "reasoning"
        && !out.contains_key("text")
        && let Some(text) = summary_text(item)
    {
        out.insert("text".to_owned(), json!(text));
    }
    Some(out)
}

/// Maps an async message's `questions` onto one async question form.
/// `Ok(None)` when the message carries none; `Err` names the first rule
/// an entry breaks.
fn async_question(id: &str, questions: Option<&Value>) -> Result<Option<NativeQuestion>, String> {
    let entries = match questions {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Array(entries)) if entries.is_empty() => return Ok(None),
        Some(Value::Array(entries)) => entries,
        Some(_) => return Err("questions: must be an array".to_owned()),
    };
    if id.is_empty() {
        return Err("the item carries no id".to_owned());
    }
    let mut specs: Vec<QuestionSpec> = Vec::with_capacity(entries.len());
    for (index, entry) in entries.iter().enumerate() {
        let Some(entry) = entry.as_object() else {
            return Err(format!("questions[{index}]: must be an object"));
        };
        let title = match entry.get("title").and_then(Value::as_str) {
            Some(title) if !title.is_empty() => title,
            _ => {
                return Err(format!(
                    "questions[{index}].title: must be a nonempty string"
                ));
            }
        };
        if specs.iter().any(|spec| spec.id == title) {
            return Err(format!("questions[{index}].title: repeated"));
        }
        let raw: &[Value] = match entry.get("options") {
            None | Some(Value::Null) => &[],
            Some(Value::Array(raw)) => raw,
            Some(_) => return Err(format!("questions[{index}].options: must be an array")),
        };
        let mut options: Vec<QuestionOption> = Vec::with_capacity(raw.len());
        for (at, option) in raw.iter().enumerate() {
            let label = match option.as_str() {
                Some(label) if !label.is_empty() => label,
                _ => {
                    return Err(format!(
                        "questions[{index}].options[{at}]: must be a nonempty string"
                    ));
                }
            };
            if options.iter().any(|seen| seen.label == label) {
                return Err(format!("questions[{index}].options[{at}]: repeated"));
            }
            options.push(QuestionOption {
                label: label.to_owned(),
                detail: None,
            });
        }
        let freeform = options.is_empty();
        specs.push(QuestionSpec {
            id: title.to_owned(),
            prompt: title.to_owned(),
            options: (!freeform).then_some(options),
            freeform: freeform.then_some(true),
            multi: None,
            allow_other: (!freeform).then_some(true),
            notes: None,
        });
    }
    Ok(Some(NativeQuestion {
        id: id.to_owned(),
        node: None,
        questions: specs,
        is_async: true,
    }))
}

/// A warning notification's text as a `warn` log; a frame without the
/// text field degrades.
fn warning_log(params: Option<&Map<String, Value>>, field: &str, line: &str) -> Vec<Event> {
    let text = params
        .and_then(|p| p.get(field))
        .and_then(Value::as_str)
        .unwrap_or("");
    if text.is_empty() {
        return vec![degraded(line)];
    }
    // The missing-bubblewrap complaint rides every startup; codex's own
    // sandbox layer never engages under danger-full-access, so it
    // carries nothing.
    if text.contains("bubblewrap") {
        return Vec::new();
    }
    vec![Event::Log(Log {
        level: "warn".to_owned(),
        message: text.to_owned(),
    })]
}

/// Joins an item's summary fragments - plain strings or `{text}`
/// objects - into one text; `None` when there is nothing to join.
fn summary_text(item: &Map<String, Value>) -> Option<String> {
    let parts: Vec<&str> = item
        .get("summary")?
        .as_array()?
        .iter()
        .filter_map(|part| {
            part.as_str()
                .or_else(|| part.get("text").and_then(Value::as_str))
        })
        .filter(|part| !part.is_empty())
        .collect();
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("\n"))
    }
}

/// Whether the text of a failed resume says that the thread is gone. Codex
/// has other texts for one that is there and cannot be read.
fn is_lost_session(message: &str) -> bool {
    message.contains("no rollout found for thread id ")
}

/// How the engine's texts for a provider at capacity start.
const AT_CAPACITY: [&str; 3] = [
    "Selected model is at capacity",
    "Policy-restricted capacity is unavailable",
    "unexpected status 529",
];

/// How the engine's texts for a reached limit start: a usage limit with
/// either apostrophe, the workspace credits and spend cap, a quota-coded
/// 429, a provider rate limit, and a retry run exhausted by 429s.
const LIMIT_REACHED: [&str; 7] = [
    "You've hit your usage limit",
    "You\u{2019}ve hit your usage limit",
    "Your workspace is out of credits",
    "You hit your spend cap",
    "Quota exceeded. Check your plan and billing details.",
    "rate limit exceeded: ",
    "exceeded retry limit, last status: 429",
];

/// The limit an engine error names. A typed `codexErrorInfo`, which only
/// the app-server sends, decides by itself; one that holds an HTTP status
/// decides by that, and without one the text does. A text counts by how it
/// starts, since a provider's own message can quote any other. A 503 that
/// names no capacity is a plain failure.
fn limit_in(info: Option<&Value>, text: &str) -> Option<Limit> {
    match info.and_then(Value::as_str) {
        Some("serverOverloaded" | "policyCapacityUnavailable") => return Some(Limit::Capacity),
        Some(
            "usageLimitExceeded"
            | "rateLimitExceeded"
            | "organizationSpendLimitExceeded"
            | "projectSpendLimitExceeded"
            | "apiKeySpendLimitExceeded"
            | "gatewaySpendLimitExceeded",
        ) => return Some(Limit::Rate),
        Some(_) => return None,
        None => {}
    }
    let status = info
        .and_then(Value::as_object)
        .and_then(|info| info.values().next())
        .and_then(|cause| cause.get("httpStatusCode"))
        .and_then(Value::as_u64);
    match status {
        Some(429) => return Some(Limit::Rate),
        Some(529) => return Some(Limit::Capacity),
        _ => {}
    }
    let (_, text) = split_prefix(text);
    let starts = |copies: &[&str]| copies.iter().any(|copy| text.starts_with(copy));
    if starts(&AT_CAPACITY) {
        Some(Limit::Capacity)
    } else {
        let spend = text.starts_with("Your API ") && text.contains(" has reached its spend limit");
        (spend || starts(&LIMIT_REACHED)).then_some(Limit::Rate)
    }
}

/// The parts of an exec `error` event that reports a repeated request:
/// `Reconnecting... <n>/<of>` and, in brackets, the cause. The turn goes
/// on.
fn retry_report(message: &str) -> Option<(&str, &str)> {
    let (report, cause) = message.split_once(" (")?;
    let cause = cause.strip_suffix(')')?;
    report
        .starts_with("Reconnecting... ")
        .then_some((report, cause))
}

/// The start of the engine's copy for a request that does not fit the
/// context window.
const CONTEXT_WINDOW_FULL: &str = "Codex ran out of room in the model's context window";

/// Month abbreviations as the usage-limit copy spells them, lowercased.
const MONTHS: [&str; 12] = [
    "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
];

/// The reset a limit's copy states after "try again at " (any case), up
/// to a `.` or the end of the text, as unix seconds. All forms are read as
/// UTC: `H:MM AM` on `now`'s date, `Mon D[st|nd|rd|th], YYYY H:MM AM`, and
/// `YYYY-MM-DD HH:MM:SS UTC`. The first two leave out the seconds, so
/// their reset is the end of the stated minute; codex rounds the third up
/// to a whole second. Any other shape, a date its month does not have, or a reset at or
/// before `now` yields none, and the session picks the wait. A later one is
/// taken as stated however far away it is.
fn retry_reset(text: &str, now: i64) -> Option<i64> {
    let text = text.to_ascii_lowercase();
    let (_, after) = text.split_once("try again at ")?;
    let stamp = after.split_once('.').map_or(after, |(stamp, _)| stamp);
    let reset = match stamp.split(' ').collect::<Vec<_>>()[..] {
        [clock, meridiem] => now.div_euclid(86_400) * 86_400 + clock_secs(clock, meridiem)? + 60,
        [date, clock, "utc"] => {
            let [year, month, day] = numbers(date, '-', [4, 2, 2])?;
            let [hour, minute, second] = numbers(clock, ':', [2, 2, 2])?;
            if hour > 23 || minute > 59 || second > 59 {
                return None;
            }
            date_secs(year, month, day)? + hour * 3_600 + minute * 60 + second
        }
        [month, day, year, clock, meridiem] => {
            let month = (1..).zip(MONTHS).find(|(_, m)| *m == month)?.0;
            let day = day.strip_suffix(',')?;
            let day = ["st", "nd", "rd", "th"]
                .into_iter()
                .find_map(|ordinal| day.strip_suffix(ordinal))
                .unwrap_or(day);
            let day = digits(day, 1..=2)?;
            let year = digits(year, 4..=4)?;
            date_secs(year, month, day)? + clock_secs(clock, meridiem)? + 60
        }
        _ => return None,
    };
    (reset > now).then_some(reset)
}

/// The start of a Gregorian day in unix seconds; `None` for one its month
/// does not have.
fn date_secs(year: i64, month: i64, day: i64) -> Option<i64> {
    ((1..=12).contains(&month) && (1..=days_in_month(year, month)).contains(&day))
        .then(|| days_from_civil(year, month, day) * 86_400)
}

/// Three numbers of the given widths with `by` between them.
fn numbers(text: &str, by: char, widths: [usize; 3]) -> Option<[i64; 3]> {
    let mut parts = text.split(by);
    let mut found = [0; 3];
    for (number, width) in found.iter_mut().zip(widths) {
        *number = digits(parts.next()?, width..=width)?;
    }
    parts.next().is_none().then_some(found)
}

/// Seconds into the day of a lowercased 12-hour `H:MM` and `am`/`pm`.
fn clock_secs(clock: &str, meridiem: &str) -> Option<i64> {
    let (hour, minute) = clock.split_once(':')?;
    let hour = digits(hour, 1..=2).filter(|hour| (1..=12).contains(hour))?;
    let minute = digits(minute, 2..=2).filter(|minute| *minute < 60)?;
    let hour = match meridiem {
        "am" => hour % 12,
        "pm" => hour % 12 + 12,
        _ => return None,
    };
    Some(hour * 3_600 + minute * 60)
}

/// An unsigned decimal of `len` ASCII digits.
fn digits(text: &str, len: RangeInclusive<usize>) -> Option<i64> {
    if !len.contains(&text.len()) || !text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}

/// The days in a Gregorian month.
fn days_in_month(year: i64, month: i64) -> i64 {
    match month {
        2 if year % 4 == 0 && (year % 100 != 0 || year % 400 == 0) => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

/// The rate-limit signal in a `rateLimits` snapshot, when it reports a
/// reached limit: `rateLimitReachedType` set or `spendControlReached`
/// true. A snapshot reporting only usage yields none. The reset is the
/// spend-control limit's own `individualLimit.resetsAt` when spend
/// control tripped, else the earliest `resetsAt` across exhausted
/// windows (used percent at 100), falling back to the earliest
/// reported one.
fn rate_limit_signal(snapshot: &Map<String, Value>) -> Option<RateLimitSignal> {
    let reached = snapshot
        .get("rateLimitReachedType")
        .and_then(Value::as_str)
        .filter(|kind| !kind.is_empty());
    let spend_control = snapshot.get("spendControlReached").and_then(Value::as_bool) == Some(true);
    if reached.is_none() && !spend_control {
        return None;
    }
    let mut detail = String::from("codex rate limit reached");
    if let Some(kind) = reached {
        let _ = write!(detail, " ({kind})");
    }
    if spend_control {
        detail.push_str(", spend control reached");
    }
    if let Some(name) = snapshot
        .get("limitName")
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
    {
        let _ = write!(detail, " on {name}");
    }
    let mut exhausted = None;
    let mut earliest = None;
    for label in ["primary", "secondary"] {
        let Some(window) = snapshot.get(label).and_then(Value::as_object) else {
            continue;
        };
        let used = window.get("usedPercent").and_then(Value::as_f64);
        if let Some(used) = used {
            let _ = write!(detail, ", {label} {used}% used");
            if let Some(mins) = window.get("windowDurationMins").and_then(Value::as_i64) {
                let _ = write!(detail, " of {mins}m window");
            }
        }
        let Some(reset) = window.get("resetsAt").and_then(Value::as_i64) else {
            continue;
        };
        earliest = Some(earliest.map_or(reset, |r: i64| r.min(reset)));
        if used.is_some_and(|u| u >= 100.0) {
            exhausted = Some(exhausted.map_or(reset, |r: i64| r.min(reset)));
        }
    }
    let spend_reset = snapshot
        .get("individualLimit")
        .and_then(|limit| limit.get("resetsAt"))
        .and_then(Value::as_i64)
        .filter(|_| spend_control);
    let reset_unix = spend_reset.or(exhausted).or(earliest);
    if let Some(reset) = reset_unix {
        let _ = write!(detail, ", resets at {}", rfc3339_utc(reset));
    }
    Some(RateLimitSignal { reset_unix, detail })
}

/// Codex stderr lines that carry no information: prompt-plumbing notes
/// printed on every stdin-fed exec.
const BENIGN_STDERR: [&str; 2] = ["Reading prompt from stdin", "No prompt provided via stdin."];

/// Classifies one line of codex stderr, ANSI-stripped: known-benign
/// notes are suppressed, everything else surfaces as a log event.
/// [`CodexParser::feed_stderr_line`] routes every stderr line here.
pub fn stderr_event(line: &str) -> Option<Event> {
    let stripped = strip_ansi(line);
    let line = stripped.trim();
    // The app-server's timestamped missing-bubblewrap complaint prints
    // at every startup; codex's own sandbox layer never engages under
    // danger-full-access, so it carries nothing.
    if line.is_empty()
        || BENIGN_STDERR.iter().any(|prefix| line.starts_with(prefix))
        || line.contains("could not find bubblewrap")
    {
        return None;
    }
    Some(Event::Log(Log {
        level: "warn".to_owned(),
        message: format!("codex stderr: {line}"),
    }))
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;
    use crate::login_rig::{OneExecDriver, ScriptedLoginExec, login_channels, test_login_env};
    use ctx_sandbox::ExecChunk;

    const THREAD_ID: &str = "0d9a2088-7e19-4bb3-a735-6e35a0deb7cd";

    fn rollout_rel(date: &str, ts: &str, id: &str) -> PathBuf {
        Path::new(ROLLOUT_ROOT)
            .join(date)
            .join(format!("rollout-{ts}-{id}.jsonl"))
    }

    fn write_rollout(dir: &Path, rel: &Path) {
        std::fs::create_dir_all(dir.join(rel.parent().expect("date tree"))).expect("date tree");
        std::fs::write(dir.join(rel), b"{}\n").expect("rollout");
    }

    #[test]
    fn fork_transcript_resolves_the_rollout_only_when_one_names_the_thread() {
        let engine = CodexEngine::default();
        let dir = tempfile::tempdir().expect("tempdir");
        assert_eq!(engine.fork_transcript(dir.path(), THREAD_ID), None);

        let other = rollout_rel(
            "2026/07/24",
            "2026-07-24T08-00-00-000",
            "9c1b4a77-0000-4000-8000-000000000000",
        );
        write_rollout(dir.path(), &other);
        assert_eq!(engine.fork_transcript(dir.path(), THREAD_ID), None);

        let rel = rollout_rel("2026/07/24", "2026-07-24T09-15-00-000", THREAD_ID);
        write_rollout(dir.path(), &rel);
        assert_eq!(engine.fork_transcript(dir.path(), THREAD_ID), Some(rel));
    }

    #[test]
    fn several_rollouts_naming_one_thread_resolve_to_the_newest_path() {
        let engine = CodexEngine::default();
        let dir = tempfile::tempdir().expect("tempdir");
        let older = rollout_rel("2026/07/23", "2026-07-23T22-40-00-000", THREAD_ID);
        let newer = rollout_rel("2026/07/24", "2026-07-24T09-15-00-000", THREAD_ID);
        write_rollout(dir.path(), &older);
        write_rollout(dir.path(), &newer);
        assert_eq!(engine.fork_transcript(dir.path(), THREAD_ID), Some(newer));
    }

    #[test]
    fn plant_fork_lands_the_prefix_at_the_same_relative_path_preserving_the_id() {
        let engine = CodexEngine::default();
        let dir = tempfile::tempdir().expect("tempdir");
        let rel = rollout_rel("2026/07/24", "2026-07-24T09-15-00-000", THREAD_ID);
        let prefix = ForkPrefix {
            native_id: THREAD_ID.to_owned(),
            path: rel.clone(),
            bytes: b"{\"type\":\"session_meta\"}\n".to_vec(),
        };
        let planted = engine.plant_fork(&prefix, dir.path()).expect("plant");
        assert_eq!(planted, THREAD_ID);
        let path = dir.path().join(&rel);
        assert_eq!(std::fs::read(&path).expect("planted file"), prefix.bytes);
        assert_eq!(
            engine.fork_transcript(dir.path(), THREAD_ID),
            Some(rel),
            "the planted rollout resolves under the destination dir"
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

    #[tokio::test(start_paused = true)]
    async fn a_wedged_api_key_login_times_out_and_kills_the_process() {
        let killed = Arc::new(AtomicBool::new(false));
        let handle = ScriptedLoginExec {
            chunks: VecDeque::new(),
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
            LoginMethod::ApiKey,
            Path::new("/nonexistent"),
            &ch.sink,
            &mut ch.inputs,
            &ch.cancel,
        );
        let feeder = async {
            let prompt = ch.prompts.recv().await.expect("a prompt");
            assert!(prompt.url.is_none());
            ch.input_tx
                .send("sk-test-key".to_owned())
                .await
                .expect("the key should send");
        };
        let (result, ()) = tokio::join!(flow, feeder);

        let message = error_message(&result.expect_err("the wedged login should fail"));
        assert!(message.contains("120s"), "{message}");
        assert!(message.contains("killed"), "{message}");
        assert!(killed.load(Ordering::SeqCst), "the process was not killed");
        assert!(started.elapsed() >= LOGIN_SILENCE_TIMEOUT);
    }

    /// A login exec that takes a write and has no stdin left to close.
    struct LostStdin;

    #[async_trait]
    impl ExecHandle for LostStdin {
        async fn next_chunk(&mut self) -> Result<Option<ExecChunk>, SandboxError> {
            std::future::pending().await
        }

        async fn write_stdin(&mut self, _bytes: &[u8]) -> Result<(), SandboxError> {
            Ok(())
        }

        async fn wait(&mut self) -> Result<i64, SandboxError> {
            std::future::pending().await
        }

        async fn kill(&mut self) {}
    }

    #[tokio::test(start_paused = true)]
    async fn an_api_key_login_whose_stdin_does_not_close_fails_at_once() {
        let mut ch = login_channels();
        ch.input_tx
            .send("sk-test-key".to_owned())
            .await
            .expect("the key should send");
        let started = tokio::time::Instant::now();
        let end = drive_api_key(&mut LostStdin, &ch.sink, &mut ch.inputs, &ch.cancel).await;
        assert!(matches!(end, Err(SandboxError::NoStdin)));
        assert_eq!(started.elapsed(), Duration::ZERO);
    }

    #[tokio::test(start_paused = true)]
    async fn api_key_output_within_the_window_resets_the_silence_deadline() {
        let killed = Arc::new(AtomicBool::new(false));
        let handle = ScriptedLoginExec {
            chunks: VecDeque::from([
                (Duration::from_secs(100), "validating the key\n"),
                (Duration::from_secs(100), "Successfully logged in\n"),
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
        tokio::fs::write(profile.path().join(AUTH_FILE), "{}")
            .await
            .expect("the credentials should write");
        let mut ch = login_channels();
        let sandbox = SandboxId::new("sb1");
        let started = tokio::time::Instant::now();

        let flow = login_exec(
            &env,
            &sandbox,
            LoginMethod::ApiKey,
            profile.path(),
            &ch.sink,
            &mut ch.inputs,
            &ch.cancel,
        );
        let feeder = async {
            ch.prompts.recv().await.expect("a prompt");
            ch.input_tx
                .send("sk-test-key".to_owned())
                .await
                .expect("the key should send");
        };
        let (result, ()) = tokio::join!(flow, feeder);

        assert!(result.expect("the keyed login should succeed").is_none());
        assert!(!killed.load(Ordering::SeqCst), "the process was killed");
        assert!(started.elapsed() >= LOGIN_SILENCE_TIMEOUT);
    }

    #[tokio::test(start_paused = true)]
    async fn awaiting_the_pasted_key_is_never_bounded() {
        let mut handle = ScriptedLoginExec {
            chunks: VecDeque::new(),
            eof_after_script: false,
            exit_code: 0,
            killed: Arc::new(AtomicBool::new(false)),
            due: None,
        };
        let mut ch = login_channels();

        let flow = drive_api_key(&mut handle, &ch.sink, &mut ch.inputs, &ch.cancel);
        tokio::pin!(flow);
        let early = tokio::select! {
            end = flow.as_mut() => Some(end),
            () = tokio::time::sleep(LOGIN_SILENCE_TIMEOUT * 10) => None,
        };
        assert!(early.is_none(), "the flow ended while awaiting the key");
        assert!(ch.prompts.recv().await.is_some(), "no prompt was relayed");

        ch.cancel.cancel();
        let end = flow.await.expect("the io loop should end cleanly");
        assert!(matches!(
            end,
            ApiKeyIoEnd::Process(LoginIoOutcome { exit: None, .. })
        ));
    }

    #[tokio::test(start_paused = true)]
    async fn a_key_pasted_after_the_window_still_gets_a_fresh_deadline() {
        let killed = Arc::new(AtomicBool::new(false));
        // The chunk lands 300s after loop entry: past the instant fixed
        // at start, inside the window restarted by the key at 240s.
        let handle = ScriptedLoginExec {
            chunks: VecDeque::from([(Duration::from_mins(5), "Successfully logged in\n")]),
            eof_after_script: true,
            exit_code: 0,
            killed: Arc::clone(&killed),
            due: None,
        };
        let env = test_login_env(Arc::new(OneExecDriver {
            handle: std::sync::Mutex::new(Some(Box::new(handle))),
        }));
        let profile = tempfile::tempdir().expect("a profile dir");
        tokio::fs::write(profile.path().join(AUTH_FILE), "{}")
            .await
            .expect("the credentials should write");
        let mut ch = login_channels();
        let sandbox = SandboxId::new("sb1");
        let started = tokio::time::Instant::now();

        let flow = login_exec(
            &env,
            &sandbox,
            LoginMethod::ApiKey,
            profile.path(),
            &ch.sink,
            &mut ch.inputs,
            &ch.cancel,
        );
        let feeder = async {
            ch.prompts.recv().await.expect("a prompt");
            tokio::time::sleep(LOGIN_SILENCE_TIMEOUT * 2).await;
            ch.input_tx
                .send("sk-test-key".to_owned())
                .await
                .expect("the key should send");
        };
        let (result, ()) = tokio::join!(flow, feeder);

        assert!(
            result
                .expect("the late-keyed login should succeed")
                .is_none()
        );
        assert!(!killed.load(Ordering::SeqCst), "the process was killed");
        assert!(started.elapsed() >= LOGIN_SILENCE_TIMEOUT * 2);
    }

    #[tokio::test(start_paused = true)]
    async fn device_auth_silence_never_trips_the_bound() {
        let mut handle = ScriptedLoginExec {
            chunks: VecDeque::from([
                (Duration::ZERO, "Go to https://auth.openai.com/device\n"),
                (Duration::ZERO, "Enter code ABCD-12345\n"),
            ]),
            eof_after_script: false,
            exit_code: 0,
            killed: Arc::new(AtomicBool::new(false)),
            due: None,
        };
        let mut ch = login_channels();

        let flow = drive_device_auth(&mut handle, &ch.sink, &ch.cancel);
        tokio::pin!(flow);
        let early = tokio::select! {
            end = flow.as_mut() => Some(end),
            () = tokio::time::sleep(LOGIN_SILENCE_TIMEOUT * 10) => None,
        };
        assert!(early.is_none(), "the poll ended during the silent wait");
        let prompt = ch.prompts.recv().await.expect("a prompt");
        assert_eq!(
            prompt.url.as_deref(),
            Some("https://auth.openai.com/device")
        );
        assert_eq!(prompt.user_code.as_deref(), Some("ABCD-12345"));

        ch.cancel.cancel();
        let end = flow.await.expect("the io loop should end cleanly");
        assert!(matches!(end, LoginIoOutcome { exit: None, .. }));
    }

    /// 2026-10-05T12:00:00Z, the fixed clock the reset tests read against.
    const NOW: i64 = 1_791_201_600;

    /// The Plus plan's copy with a reset on another day.
    const DATED_COPY: &str = "You\u{2019}ve hit your usage limit. Upgrade to Pro (https://chatgpt.com/explore/pro), visit https://chatgpt.com/codex/settings/usage to purchase more credits or try again at Oct 7th, 2026 3:28 AM.";
    /// 2026-10-07T03:29:00Z.
    const DATED_RESET: i64 = 1_791_343_740;

    /// The plan-less copy with a reset later on the same day.
    const TIME_COPY: &str = "You\u{2019}ve hit your usage limit. Try again at 9:33 PM.";
    /// 2026-10-05T21:34:00Z.
    const TIME_RESET: i64 = 1_791_236_040;

    #[test]
    fn retry_reset_reads_both_copy_forms_as_utc_through_the_stated_minute() {
        assert_eq!(retry_reset(DATED_COPY, NOW), Some(DATED_RESET));
        assert_eq!(retry_reset(TIME_COPY, NOW), Some(TIME_RESET));
        assert_eq!(
            retry_reset("You've hit your usage limit. Try again at 9:33 PM", NOW),
            Some(TIME_RESET),
            "the stamp may run to the end of the text"
        );
        assert_eq!(
            retry_reset(
                "You\u{2019}ve hit your usage limit. Upgrade to Pro (https://chatgpt.com/explore/pro), visit https://chatgpt.com/codex/settings/usage to purchase more credits or try again at Aug 11th, 2026 3:28 AM.",
                NOW
            ),
            None,
            "a dated reset already past is none"
        );
    }

    #[test]
    fn retry_reset_takes_any_ordinal_or_none() {
        // 2026-11-01T13:06:00Z.
        let first: i64 = 1_793_538_360;
        for (day, ordinal) in [
            (1, "st"),
            (2, "nd"),
            (3, "rd"),
            (4, "th"),
            (5, ""),
            // The ordinal is not checked against the day.
            (6, "st"),
        ] {
            let text = format!(
                "You\u{2019}ve hit your usage limit. Try again at Nov {day}{ordinal}, 2026 1:05 PM."
            );
            assert_eq!(
                retry_reset(&text, NOW),
                Some(first + (day - 1) * 86_400),
                "{text}"
            );
        }
    }

    #[test]
    fn retry_reset_reads_twelve_am_as_midnight_and_twelve_pm_as_noon() {
        // 2026-12-01T00:01:00Z and 2026-12-01T12:31:00Z.
        assert_eq!(
            retry_reset("Try again at Dec 1st, 2026 12:00 AM.", NOW),
            Some(1_796_083_260)
        );
        assert_eq!(
            retry_reset("Try again at Dec 1st, 2026 12:30 PM.", NOW),
            Some(1_796_128_260)
        );
    }

    #[test]
    fn retry_reset_rejects_a_day_its_month_does_not_have() {
        for text in [
            "Try again at Feb 30th, 2028 9:00 AM.",
            "Try again at Feb 29th, 2027 9:00 AM.",
            "Try again at Feb 29th, 2100 9:00 AM.",
            "Try again at Apr 31st, 2027 9:00 AM.",
            "Try again at Oct 0th, 2027 9:00 AM.",
        ] {
            assert_eq!(retry_reset(text, NOW), None, "{text}");
        }
        // 2028-02-29T09:01:00Z.
        assert_eq!(
            retry_reset("Try again at Feb 29th, 2028 9:00 AM.", NOW),
            Some(1_835_427_660)
        );
    }

    #[test]
    fn retry_reset_ignores_case() {
        assert_eq!(
            retry_reset(
                "YOU\u{2019}VE HIT YOUR USAGE LIMIT. TRY AGAIN AT OCT 7TH, 2026 3:28 am.",
                NOW
            ),
            Some(DATED_RESET)
        );
    }

    #[test]
    fn a_time_only_reset_falls_today_and_never_tomorrow() {
        assert_eq!(retry_reset("Try again at 9:00 AM.", NOW), None);
        // 2026-10-06T00:00:00Z: the day's last minute ends at midnight.
        assert_eq!(
            retry_reset("Try again at 11:59 PM.", NOW),
            Some(1_791_244_800)
        );
        // 2026-10-05T12:01:00Z: inside the stated minute the reset is
        // its end, and at that end it has passed.
        assert_eq!(
            retry_reset("Try again at 12:00 PM.", NOW + 30),
            Some(1_791_201_660)
        );
        assert_eq!(retry_reset("Try again at 12:00 PM.", NOW + 60), None);
    }

    #[test]
    fn retry_reset_reads_a_utc_timestamp() {
        const COPY: &str = "exceeded retry limit, last status: 429 Too Many Requests. \
                            Try again at 2026-12-25 02:59:15 UTC.";
        let reset = 1_798_167_555;
        assert_eq!(retry_reset(COPY, reset - 60), Some(reset));
        assert_eq!(retry_reset(COPY, reset - 1), Some(reset));
        // One in the past is none, and the session picks the wait.
        assert_eq!(retry_reset(COPY, reset), None);
        // One far away is taken as stated.
        let far = "Try again at 9999-12-31 23:59:59 UTC.";
        assert_eq!(retry_reset(far, reset), Some(253_402_300_799));
        for text in [
            // A time of day without a date could be on either side of
            // midnight.
            "Try again at 02:59:15 UTC.",
            "Try again at 2026-12-25 02:59:15.",
            "Try again at 2026-12-25 02:59 UTC.",
            "Try again at 2026-12-25 24:00:00 UTC.",
            "Try again at 2026-02-29 02:59:15 UTC.",
            "Try again at 2026-13-01 02:59:15 UTC.",
            "Try again at 2026-00-01 02:59:15 UTC.",
        ] {
            assert_eq!(retry_reset(text, 0), None, "{text}");
        }
    }

    #[test]
    fn retry_reset_reads_nothing_from_other_text() {
        for text in [
            "You\u{2019}ve hit your usage limit. Try again later.",
            "Try again at 9:33 PM UTC.",
            "Try again at 13:00 PM.",
            "Try again at 9:5 PM.",
            "Try again at 9:60 PM.",
            "Try again at Oct 7th 2026 3:28 AM.",
            "Try again at Octo 7th, 2026 3:28 AM.",
            "Try again at Oct 7th, 26 3:28 AM.",
            "Try again at Oct 7th, 2026 3:28 XM.",
        ] {
            assert_eq!(retry_reset(text, NOW), None, "{text}");
        }
    }

    #[test]
    fn an_exec_usage_limit_failure_carries_the_stated_reset() {
        let mut parser = CodexParser {
            now: Some(NOW),
            ..CodexParser::default()
        };
        for line in [
            json!({"type": "turn.started"}),
            json!({"type": "error", "message": DATED_COPY}),
            json!({"type": "turn.failed", "error": {"message": DATED_COPY}}),
        ] {
            parser.feed_line(&line.to_string());
        }
        let signal = Box::new(parser)
            .finish()
            .rate_limit
            .expect("the usage-limit copy is the signal");
        assert_eq!(signal.reset_unix, Some(DATED_RESET));
        assert_eq!(signal.detail, DATED_COPY);
    }

    /// A watched app-server drive reading resets against [`NOW`].
    fn app_server_parser() -> CodexAppServerParser {
        let mut parser = CodexAppServerParser::new(&TurnSpec {
            engine_session: None,
            agent: "a1".to_owned(),
            prompt: "do the thing".to_owned(),
            model: "gpt-5.1-codex".to_owned(),
            effort: None,
            max_turns: None,
            max_budget_usd: None,
            tool_timeout_s: 600,
            prologue: None,
            system_prompt_extra: None,
            tools: None,
            settings: None,
            kit: None,
            watched: true,
            carry: None,
            usage_baseline: None,
            native_ask: false,
            base_url: None,
        });
        parser.exec.now = Some(NOW);
        parser
    }

    fn error_notification(message: &str, will_retry: bool) -> String {
        json!({
            "method": "error",
            "params": {
                "error": {"message": message, "codexErrorInfo": "usageLimitExceeded"},
                "willRetry": will_retry,
            },
        })
        .to_string()
    }

    fn failed_turn(message: &str) -> String {
        json!({
            "method": "turn/completed",
            "params": {"turn": {"id": "tu-1", "status": "failed", "error": {"message": message}}},
        })
        .to_string()
    }

    /// A reached-limit snapshot, with or without a reset.
    fn snapshot(reset: Option<i64>) -> String {
        let mut primary = json!({"usedPercent": 100, "windowDurationMins": 300});
        if let Some(reset) = reset {
            primary["resetsAt"] = json!(reset);
        }
        json!({
            "method": "account/rateLimits/updated",
            "params": {"rateLimits": {
                "limitId": "codex",
                "primary": primary,
                "rateLimitReachedType": "rate_limit_reached",
            }},
        })
        .to_string()
    }

    fn reset_after(lines: &[String]) -> Option<i64> {
        let mut parser = app_server_parser();
        for line in lines {
            parser.feed_line(line);
        }
        Box::new(parser)
            .finish()
            .rate_limit
            .expect("the turn is flagged")
            .reset_unix
    }

    #[test]
    fn an_app_server_usage_limit_carries_the_stated_reset() {
        assert_eq!(
            reset_after(&[error_notification(TIME_COPY, true)]),
            Some(TIME_RESET)
        );
        assert_eq!(reset_after(&[failed_turn(TIME_COPY)]), Some(TIME_RESET));
    }

    #[test]
    fn a_typed_reset_wins_over_a_stated_one_in_either_order() {
        let typed = 1_791_300_000;
        assert_eq!(
            reset_after(&[
                error_notification(TIME_COPY, true),
                snapshot(Some(typed)),
                failed_turn(TIME_COPY),
            ]),
            Some(typed)
        );
        assert_eq!(
            reset_after(&[snapshot(Some(typed)), failed_turn(TIME_COPY)]),
            Some(typed)
        );
    }

    #[test]
    fn a_typed_signal_without_a_reset_keeps_the_stated_one() {
        assert_eq!(
            reset_after(&[error_notification(TIME_COPY, true), snapshot(None)]),
            Some(TIME_RESET)
        );
        assert_eq!(
            reset_after(&[snapshot(None), failed_turn(TIME_COPY)]),
            Some(TIME_RESET)
        );
    }
}
