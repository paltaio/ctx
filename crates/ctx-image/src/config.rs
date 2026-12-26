//! Configuration: the structs a `Ctx` is built from, and the
//! TOML file the binary reads into the same shape.

use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use ctx_wire::egress::EgressMode;
use ctx_wire::wire::{Caps, Policies};

/// A failure to read or parse a config file.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("cannot read {}", path.display())]
    Read {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("invalid config in {}", path.display())]
    Parse {
        path: PathBuf,
        #[source]
        source: Box<toml::de::Error>,
    },
}

/// Everything a `Ctx` is assembled from. The binary reads the
/// same shape from TOML (`--config`, default `<state>/config.toml`).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    /// The state directory sessions, profiles, and the image context live
    /// under. Must be set; the binary fills in `~/.local/state/ctx` when
    /// neither flag nor file names one.
    pub state_dir: PathBuf,
    /// `ctx serve` daemon behavior at start.
    pub daemon: DaemonConfig,
    /// Sandbox container settings.
    pub sandbox: SandboxConfig,
    /// Per-engine settings, keyed by engine id.
    pub engines: BTreeMap<String, EngineConfig>,
    /// Session defaults, overridable per create.
    pub defaults: SessionDefaults,
    /// Egress settings.
    pub egress: EgressConfig,
    /// Remote-access settings.
    pub remote: RemoteConfig,
    /// `ctx loop` defaults.
    pub r#loop: LoopConfig,
}

impl Config {
    /// Reads a config file. A file that does not exist yields the
    /// defaults; a leading `~` in `state_dir` or `sandbox.helpers_dir`
    /// is expanded against `HOME`.
    ///
    /// # Errors
    ///
    /// Returns an error when the file exists but cannot be read or parsed.
    pub fn load(path: &Path) -> Result<Self, ConfigError> {
        let text = match std::fs::read_to_string(path) {
            Ok(text) => text,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => {
                return Err(ConfigError::Read {
                    path: path.to_owned(),
                    source: e,
                });
            }
        };
        let mut config: Self = toml::from_str(&text).map_err(|e| ConfigError::Parse {
            path: path.to_owned(),
            source: Box::new(e),
        })?;
        config.state_dir = expand_home(config.state_dir);
        config.sandbox.helpers_dir = config.sandbox.helpers_dir.map(expand_home);
        Ok(config)
    }
}

/// `ctx serve` behavior at daemon start (`[daemon]`).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DaemonConfig {
    /// Adopt every orphan at daemon start, the config twin of the
    /// `--reattach-all` flag; either one turning it on adopts.
    pub reattach_all: bool,
    /// Kill an orphan still unadopted this many seconds after a
    /// reconciliation pass observes it, as `session.kill` would. Absent,
    /// orphans are never destroyed.
    pub orphan_ttl_s: Option<u64>,
}

/// Sandbox container settings (`[sandbox]`).
#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SandboxConfig {
    /// The Docker endpoint; empty means `DOCKER_HOST` or the local
    /// rootless socket.
    pub docker_host: String,
    /// The image session containers run.
    pub image: String,
    /// Container memory limit in MiB.
    pub memory_mb: u32,
    /// Container pid limit.
    pub pids: u32,
    /// Host directory of embedder CLI helpers, bind-mounted read-only at
    /// `/ctx/bin` in every session sandbox. Must be an absolute path to
    /// an existing directory, checked at sandbox creation; read from the
    /// live config there, never recorded in session meta. The directory
    /// and its entries need world read and execute bits: rootless UID
    /// remapping presents host-owned files as root-owned to the sandbox
    /// user.
    pub helpers_dir: Option<PathBuf>,
}

impl Default for SandboxConfig {
    fn default() -> Self {
        Self {
            docker_host: String::new(),
            image: crate::DEFAULT_TAG.to_owned(),
            memory_mb: 2048,
            pids: 512,
            helpers_dir: None,
        }
    }
}

/// One engine's settings (`[engines.<id>]`).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EngineConfig {
    /// The model used when a create or spawn names none.
    pub default_model: Option<String>,
    /// The engine binary version, overriding the built-in pin. Resolved
    /// once at session creation and recorded in the session's meta.
    pub version: Option<String>,
    /// Model string to context-window size in tokens, matched exactly;
    /// consumed by any engine whose adapter takes a configured window.
    /// Unmatched names fall to the engine's own model-name rule when
    /// one exists, then to `default_window`.
    pub windows: BTreeMap<String, u64>,
    /// Context window in tokens for models the `windows` map and any
    /// engine model-name rule both miss; ignored by engines that
    /// report their window at runtime.
    pub default_window: Option<u64>,
    /// What ctx does with a shell command the engine flags as
    /// dangerous.
    pub dangerous_commands: DangerousCommands,
    /// Engine-native settings, validated and rendered by the engine's
    /// adapter into the native settings its execs load.
    pub settings: EngineSettingsConfig,
}

/// The `dangerous_commands` modes. A mode the engine does not support
/// fails `CtxBuilder::build`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DangerousCommands {
    /// The exec is unchanged: the engine denies what its own policy
    /// denies, and each denial it reports surfaces as `tool.denied`.
    #[default]
    Engine,
    /// The engine's dangerous-command asks become ctx approvals.
    Ask,
    /// An experimental ctx-side guard refuses dangerous `rm`
    /// invocations.
    Guard,
}

impl DangerousCommands {
    /// The config value naming this mode.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Engine => "engine",
            Self::Ask => "ask",
            Self::Guard => "guard",
        }
    }
}

/// An engine's native-settings surface (`[engines.<id>.settings]`).
/// The key table is closed: an unknown key fails config load. The
/// table is shared across engines; each adapter consumes its own keys
/// and refuses the rest, so a key set under the wrong engine also
/// fails config load.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "the closed switch table: independent config keys, not a state machine"
)]
pub struct EngineSettingsConfig {
    /// Bare tool names denied engine-side, removing each named tool
    /// from the model's context. Replaces the adapter's shipped default
    /// list wholesale; an empty list means no deny entries, and an
    /// absent key means the shipped default.
    pub deny: Option<Vec<String>>,
    /// Drops the engine's bundled skills and their slash commands.
    pub disable_bundled_skills: bool,
    /// Removes the engine's native workflow surface.
    pub disable_workflows: bool,
    /// Blocks the engine's remote-control transport. An absent key
    /// keeps the adapter's shipped default; `false` leaves the
    /// transport on.
    pub disable_remote_control: Option<bool>,
    /// Keeps the engine from auto-connecting provider-cloud MCP
    /// connectors.
    pub disable_claude_ai_connectors: bool,
    /// Disables the engine's artifact-publishing tool.
    pub disable_artifact: bool,
    /// The claude `outputStyle`, one of the built-in style names at the
    /// pinned CLI: `Concise`, `Explanatory`, `Learning`, or `Proactive`,
    /// case-sensitive.
    pub output_style: Option<String>,
    /// The codex `web_search` mode, replacing the adapter's `cached`
    /// default: `disabled`, `cached`, `indexed`, or `live`.
    pub web_search: Option<String>,
    /// The codex `model_reasoning_summary` mode, replacing the
    /// adapter's `detailed` default: `auto`, `concise`, `detailed`, or
    /// `none`.
    pub model_reasoning_summary: Option<String>,
    /// The codex `tools.update_plan.enabled` switch.
    pub update_plan_enabled: Option<bool>,
    /// The codex top-level `background_terminal_max_timeout`, in
    /// milliseconds.
    pub background_terminal_max_timeout: Option<u64>,
    /// The codex `agents.enabled` switch.
    pub agents_enabled: Option<bool>,
    /// The codex `agents.default_subagent_model`.
    pub default_subagent_model: Option<String>,
    /// The codex `agents.default_subagent_reasoning_effort`.
    pub default_subagent_reasoning_effort: Option<String>,
    /// The codex `agents.max_concurrent_threads_per_session`.
    pub max_concurrent_threads_per_session: Option<u64>,
    /// The opencode `compaction.auto` switch.
    pub compaction_auto: Option<bool>,
    /// The opencode `compaction.prune` switch.
    pub compaction_prune: Option<bool>,
    /// The opencode `compaction.tail_turns` count.
    pub compaction_tail_turns: Option<u64>,
    /// The opencode `compaction.preserve_recent_tokens` count.
    pub compaction_preserve_recent_tokens: Option<u64>,
    /// The opencode `compaction.reserved` token count.
    pub compaction_reserved: Option<u64>,
    /// The opencode `subagent_depth` nesting cap; `0` is legal.
    pub subagent_depth: Option<u64>,
    /// The opencode `tool_output.max_lines` truncation threshold;
    /// must be greater than zero.
    pub tool_output_max_lines: Option<u64>,
    /// The opencode `tool_output.max_bytes` truncation threshold;
    /// must be greater than zero.
    pub tool_output_max_bytes: Option<u64>,
    /// The opencode `shell` the bash tool runs under: an absolute
    /// path or a name on `PATH`, as a non-empty string. The engine
    /// accepts a nonexistent path and silently falls back to bash.
    pub shell: Option<String>,
    /// The opencode `snapshot` switch; `false` skips the data-root
    /// snapshot repository.
    pub snapshot: Option<bool>,
    /// The opencode `--thinking` exec flag, on by default: `false`
    /// omits it, and the engine then prints no reasoning parts.
    pub thinking: Option<bool>,
}

impl EngineSettingsConfig {
    /// The names of the keys the table sets: the optional keys present
    /// and the switches turned on. Adapters refuse the ones outside
    /// their own surface. The exhaustive destructure makes a field
    /// added to the table a compile error here until it is listed.
    pub fn set_keys(&self) -> Vec<&'static str> {
        let Self {
            deny,
            disable_bundled_skills,
            disable_workflows,
            disable_remote_control,
            disable_claude_ai_connectors,
            disable_artifact,
            output_style,
            web_search,
            model_reasoning_summary,
            update_plan_enabled,
            background_terminal_max_timeout,
            agents_enabled,
            default_subagent_model,
            default_subagent_reasoning_effort,
            max_concurrent_threads_per_session,
            compaction_auto,
            compaction_prune,
            compaction_tail_turns,
            compaction_preserve_recent_tokens,
            compaction_reserved,
            subagent_depth,
            tool_output_max_lines,
            tool_output_max_bytes,
            shell,
            snapshot,
            thinking,
        } = self;
        [
            ("deny", deny.is_some()),
            ("disable_bundled_skills", *disable_bundled_skills),
            ("disable_workflows", *disable_workflows),
            ("disable_remote_control", disable_remote_control.is_some()),
            (
                "disable_claude_ai_connectors",
                *disable_claude_ai_connectors,
            ),
            ("disable_artifact", *disable_artifact),
            ("output_style", output_style.is_some()),
            ("web_search", web_search.is_some()),
            ("model_reasoning_summary", model_reasoning_summary.is_some()),
            ("update_plan_enabled", update_plan_enabled.is_some()),
            (
                "background_terminal_max_timeout",
                background_terminal_max_timeout.is_some(),
            ),
            ("agents_enabled", agents_enabled.is_some()),
            ("default_subagent_model", default_subagent_model.is_some()),
            (
                "default_subagent_reasoning_effort",
                default_subagent_reasoning_effort.is_some(),
            ),
            (
                "max_concurrent_threads_per_session",
                max_concurrent_threads_per_session.is_some(),
            ),
            ("compaction_auto", compaction_auto.is_some()),
            ("compaction_prune", compaction_prune.is_some()),
            ("compaction_tail_turns", compaction_tail_turns.is_some()),
            (
                "compaction_preserve_recent_tokens",
                compaction_preserve_recent_tokens.is_some(),
            ),
            ("compaction_reserved", compaction_reserved.is_some()),
            ("subagent_depth", subagent_depth.is_some()),
            ("tool_output_max_lines", tool_output_max_lines.is_some()),
            ("tool_output_max_bytes", tool_output_max_bytes.is_some()),
            ("shell", shell.is_some()),
            ("snapshot", snapshot.is_some()),
            ("thinking", thinking.is_some()),
        ]
        .into_iter()
        .filter_map(|(key, set)| set.then_some(key))
        .collect()
    }
}

/// Session defaults (`[defaults]`), applied when a
/// `SessionSpec` leaves caps or policies unset. The
/// cap and policy fields sit flat in the table, as in
/// `max_depth = 3` and `question = { block_s = 120 }`. Unknown keys in
/// `[defaults]` are ignored: the flattened fields preclude
/// `deny_unknown_fields`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct SessionDefaults {
    /// Default session caps.
    #[serde(flatten)]
    pub caps: Caps,
    /// Default session policies.
    #[serde(flatten)]
    pub policies: Policies,
}

/// Egress settings (`[egress]`).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EgressConfig {
    /// The daemon-wide default egress mode; a session's explicit
    /// `egress.mode` overrides it, and absent everywhere means
    /// `allowlist`.
    pub mode: Option<EgressMode>,
    /// Allow entries added to every session's egress policy, alongside
    /// the engines' provider domains and each session's own entries.
    pub extra_allow: Vec<String>,
    /// Deny entries applied to every session; a session's own `deny`
    /// unions with these and cannot relax them.
    pub deny: Vec<String>,
}

/// Remote-access settings (`[remote]`).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RemoteConfig {
    /// The WS listener's bind address as `ip:port`; a bare IP takes port
    /// 7433. Absent (and no `--ws` flag), no listener starts. The `--ws`
    /// flag overrides this value.
    pub ws_bind: Option<String>,
    /// Permits a non-loopback `ws_bind`; without it a non-loopback bind
    /// refuses to start. The `--ws-external` flag is its twin: either
    /// turning it on permits.
    pub ws_external: bool,
    /// Take each WS connection's client address from the last
    /// `X-Forwarded-For` hop instead of the TCP peer, for the
    /// auth-failure throttle behind a TLS-terminating proxy.
    pub trust_forwarded: bool,
    /// The daemon-wide ceiling on sessions that are not over, counted
    /// across every owner and transport. A failed session with an agent
    /// that can still run counts. A `session.create` at the ceiling
    /// fails `denied` with error reason `at_capacity`. Absent, the
    /// ceiling is unbounded.
    pub max_sessions: Option<u32>,
}

/// `ctx loop` defaults (`[loop]`), mirroring the loop flags; a flag
/// overrides its config twin.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LoopConfig {
    /// The ledger file, relative to the workspace root.
    pub ledger: Option<String>,
    /// A file replacing the built-in orchestration prompt wholesale.
    pub prompt_file: Option<PathBuf>,
    /// The engine every loop agent runs on.
    pub engine: Option<String>,
    /// The model workers and reviewers are spawned on.
    pub worker_model: Option<String>,
    /// The root orchestrator's model.
    pub orchestrator_model: Option<String>,
    /// The credential profile the loop's sessions use.
    pub profile: Option<String>,
    /// An optional target; the loop stops once the orchestrator reports
    /// it reached.
    pub until: Option<String>,
    /// The most iterations the loop runs; absent means unbounded.
    pub max_iterations: Option<u64>,
    /// The cumulative spend cap across iterations.
    pub max_budget_usd: Option<f64>,
    /// Bounds the synchronous wait on a pending operator question,
    /// counted from the ask; absent means the wait never times out.
    pub question_max_s: Option<u64>,
    /// Per-iteration session overrides of `[defaults]`.
    pub session: LoopSessionConfig,
}

/// Per-iteration session overrides (`[loop.session]`): each set field
/// replaces its `[defaults]` counterpart in the loop's sessions.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LoopSessionConfig {
    pub max_depth: Option<u32>,
    pub max_live_agents: Option<u32>,
    pub max_total_spawns: Option<u32>,
    pub max_turns_per_agent: Option<u32>,
    pub max_budget_usd: Option<f64>,
    pub max_result_retries: Option<u32>,
    pub question: Option<ctx_wire::wire::QuestionPolicy>,
    pub approval: Option<ctx_wire::wire::ApprovalPolicy>,
    pub rate_limit: Option<ctx_wire::wire::RateLimitPolicy>,
    pub engine_death: Option<ctx_wire::wire::EngineDeathPolicy>,
    pub context_budget: Option<ctx_wire::wire::ContextBudgetPolicy>,
    pub carry_budget: Option<f64>,
    pub turn_max_s: Option<u64>,
    pub rate_limit_wait_max_s: Option<u64>,
    pub tool_timeout_s: Option<u64>,
    pub callback_grace_s: Option<u64>,
}

/// Expands a leading `~` component against `HOME`; paths without one (or
/// with `HOME` unset) pass through unchanged.
fn expand_home(path: PathBuf) -> PathBuf {
    let Ok(rest) = path.strip_prefix("~") else {
        return path;
    };
    match std::env::var_os("HOME") {
        Some(home) => PathBuf::from(home).join(rest),
        None => path,
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests unwrap on failure")]
mod tests {
    use super::*;
    use ctx_wire::wire::{ContextBudget, ContextBudgetPolicy, RateLimitAction, RateLimitPolicy};

    #[test]
    fn the_full_config_shape_parses() {
        let config: Config = toml::from_str(
            r#"
            state_dir = "/var/lib/ctx"

            [sandbox]
            docker_host = ""
            image = "ctx-sandbox:latest"
            memory_mb = 4096
            pids = 256
            helpers_dir = "/opt/ctx-helpers"

            [engines.claude]
            default_model = "opus"
            version = "2.1.201"
            windows = { "claude-opus-4-6" = 300000 }
            default_window = 180000
            [engines.codex]
            default_model = "gpt-5.5"

            [defaults]
            max_depth = 2
            max_live_agents = 5
            max_total_spawns = 20
            max_budget_usd = 1.5
            question = { block_s = 60 }
            rate_limit = "wait"
            context_budget = { ceiling = 0.4 }
            carry_budget = 0.2
            carry_output = "all-tail"
            rate_limit_wait_max_s = 86400

            [egress]
            extra_allow = ["example.com"]
            "#,
        )
        .unwrap();
        assert_eq!(config.state_dir, PathBuf::from("/var/lib/ctx"));
        assert_eq!(config.sandbox.memory_mb, 4096);
        assert_eq!(config.sandbox.pids, 256);
        assert_eq!(
            config.sandbox.helpers_dir,
            Some(PathBuf::from("/opt/ctx-helpers"))
        );
        assert_eq!(
            config.engines["claude"].default_model.as_deref(),
            Some("opus")
        );
        assert_eq!(config.engines["claude"].version.as_deref(), Some("2.1.201"));
        assert_eq!(config.engines["claude"].windows["claude-opus-4-6"], 300_000);
        assert_eq!(config.engines["claude"].default_window, Some(180_000));
        assert_eq!(config.engines["codex"].version, None);
        assert!(config.engines["codex"].windows.is_empty());
        assert_eq!(config.engines["codex"].default_window, None);
        assert_eq!(config.defaults.caps.max_depth, 2);
        assert_eq!(config.defaults.caps.max_budget_usd, Some(1.5));
        assert_eq!(
            config.defaults.policies.question.as_ref().unwrap().block_s,
            60
        );
        assert_eq!(
            config.defaults.policies.rate_limit,
            Some(RateLimitPolicy::All(RateLimitAction::Wait))
        );
        assert_eq!(
            config.defaults.policies.context_budget,
            Some(ContextBudgetPolicy::On(ContextBudget {
                ceiling: 0.4,
                ..ContextBudget::default()
            })),
            "a partial map keeps the defaults for unset fields"
        );
        assert!((config.defaults.policies.carry_budget - 0.2).abs() < 1e-9);
        assert_eq!(config.defaults.policies.rate_limit_wait_max_s, 86_400);
        assert_eq!(
            config.defaults.policies.carry_output,
            Some(ctx_wire::carry::CarryOutput::AllTail)
        );
        assert_eq!(config.egress.extra_allow, vec!["example.com".to_owned()]);

        let off: Config = toml::from_str("[defaults]\ncontext_budget = \"off\"").unwrap();
        assert_eq!(
            off.defaults.policies.context_budget,
            Some(ContextBudgetPolicy::Off)
        );
    }

    #[test]
    fn the_engine_settings_table_parses() {
        let config: Config = toml::from_str(
            r#"
            [engines.claude.settings]
            deny = ["NotebookEdit", "SendMessage", "DesignSync"]
            disable_workflows = true
            "#,
        )
        .unwrap();
        let settings = &config.engines["claude"].settings;
        assert_eq!(
            settings.deny.as_deref(),
            Some(
                ["NotebookEdit", "SendMessage", "DesignSync"]
                    .map(str::to_owned)
                    .as_slice()
            )
        );
        assert!(settings.disable_workflows);
        assert!(!settings.disable_bundled_skills);
        assert_eq!(settings.disable_remote_control, None);
        assert!(!settings.disable_claude_ai_connectors);
        assert!(!settings.disable_artifact);
        assert_eq!(settings.output_style, None);

        let style: Config =
            toml::from_str("[engines.claude.settings]\noutput_style = \"Concise\"").unwrap();
        let style = &style.engines["claude"].settings;
        assert_eq!(style.output_style.as_deref(), Some("Concise"));
        assert_eq!(style.set_keys(), ["output_style"]);

        // An absent remote-control key leaves the adapter default; an
        // explicit `false` is kept and counts as set.
        let off: Config =
            toml::from_str("[engines.claude.settings]\ndisable_remote_control = false").unwrap();
        let off = &off.engines["claude"].settings;
        assert_eq!(off.disable_remote_control, Some(false));
        assert_eq!(off.set_keys(), ["disable_remote_control"]);

        // An absent deny key is distinct from an empty list: the former
        // keeps the adapter's shipped default, the latter means none.
        let empty: Config = toml::from_str("[engines.claude.settings]\ndeny = []").unwrap();
        assert_eq!(
            empty.engines["claude"].settings.deny.as_deref(),
            Some(&[][..])
        );
        let absent: Config = toml::from_str("[engines.claude]\n").unwrap();
        assert_eq!(absent.engines["claude"].settings.deny, None);
    }

    #[test]
    fn the_codex_engine_settings_keys_parse() {
        let config: Config = toml::from_str(
            r#"
            [engines.codex.settings]
            web_search = "live"
            model_reasoning_summary = "none"
            update_plan_enabled = false
            background_terminal_max_timeout = 60000
            agents_enabled = false
            default_subagent_model = "gpt-5.6-luna"
            default_subagent_reasoning_effort = "low"
            max_concurrent_threads_per_session = 4
            "#,
        )
        .unwrap();
        let settings = &config.engines["codex"].settings;
        assert_eq!(settings.web_search.as_deref(), Some("live"));
        assert_eq!(settings.model_reasoning_summary.as_deref(), Some("none"));
        assert_eq!(settings.update_plan_enabled, Some(false));
        assert_eq!(settings.background_terminal_max_timeout, Some(60_000));
        assert_eq!(settings.agents_enabled, Some(false));
        assert_eq!(
            settings.default_subagent_model.as_deref(),
            Some("gpt-5.6-luna")
        );
        assert_eq!(
            settings.default_subagent_reasoning_effort.as_deref(),
            Some("low")
        );
        assert_eq!(settings.max_concurrent_threads_per_session, Some(4));
        assert_eq!(
            settings.set_keys(),
            [
                "web_search",
                "model_reasoning_summary",
                "update_plan_enabled",
                "background_terminal_max_timeout",
                "agents_enabled",
                "default_subagent_model",
                "default_subagent_reasoning_effort",
                "max_concurrent_threads_per_session",
            ]
        );
        assert_eq!(EngineSettingsConfig::default().set_keys(), [] as [&str; 0]);
    }

    #[test]
    fn the_opencode_engine_settings_keys_parse() {
        let config: Config = toml::from_str(
            r#"
            [engines.opencode.settings]
            compaction_auto = false
            compaction_prune = true
            compaction_tail_turns = 3
            compaction_preserve_recent_tokens = 1000
            compaction_reserved = 2000
            subagent_depth = 0
            tool_output_max_lines = 200
            tool_output_max_bytes = 65536
            shell = "/bin/dash"
            snapshot = false
            thinking = false
            "#,
        )
        .unwrap();
        let settings = &config.engines["opencode"].settings;
        assert_eq!(settings.compaction_auto, Some(false));
        assert_eq!(settings.compaction_prune, Some(true));
        assert_eq!(settings.compaction_tail_turns, Some(3));
        assert_eq!(settings.compaction_preserve_recent_tokens, Some(1000));
        assert_eq!(settings.compaction_reserved, Some(2000));
        assert_eq!(settings.subagent_depth, Some(0));
        assert_eq!(settings.tool_output_max_lines, Some(200));
        assert_eq!(settings.tool_output_max_bytes, Some(65_536));
        assert_eq!(settings.shell.as_deref(), Some("/bin/dash"));
        assert_eq!(settings.snapshot, Some(false));
        assert_eq!(settings.thinking, Some(false));
        assert_eq!(
            settings.set_keys(),
            [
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
            ]
        );
    }

    #[test]
    fn the_dangerous_commands_key_takes_three_values_outside_settings() {
        let absent: Config = toml::from_str("[engines.claude]\n").unwrap();
        assert_eq!(
            absent.engines["claude"].dangerous_commands,
            DangerousCommands::Engine
        );
        for mode in [
            DangerousCommands::Engine,
            DangerousCommands::Ask,
            DangerousCommands::Guard,
        ] {
            let text = format!("[engines.codex]\ndangerous_commands = {:?}", mode.as_str());
            let config: Config = toml::from_str(&text).unwrap();
            assert_eq!(config.engines["codex"].dangerous_commands, mode);
        }
        for text in [
            "[engines.claude]\ndangerous_commands = \"off\"",
            "[engines.claude.settings]\ndangerous_commands = \"engine\"",
        ] {
            assert!(toml::from_str::<Config>(text).is_err(), "accepted {text:?}");
        }
    }

    #[test]
    fn an_unknown_engine_settings_key_fails_config_load() {
        for text in [
            "[engines.claude.settings]\ndisable_worklfows = true",
            "[engines.claude.settings]\ndisableWorkflows = true",
            "[engines.claude.settings]\nallow = [\"Bash\"]",
        ] {
            assert!(toml::from_str::<Config>(text).is_err(), "accepted {text:?}");
        }
    }

    #[test]
    fn the_loop_tables_parse() {
        let config: Config = toml::from_str(
            r#"
            [loop]
            orchestrator_model = "fable"
            worker_model = "opus"
            ledger = "TASKS.md"
            max_iterations = 12
            max_budget_usd = 3.5
            question_max_s = 900
            [loop.session]
            max_turns_per_agent = 80
            question = { block_s = 60 }
            rate_limit_wait_max_s = 86400
            "#,
        )
        .unwrap();
        let lp = &config.r#loop;
        assert_eq!(lp.orchestrator_model.as_deref(), Some("fable"));
        assert_eq!(lp.worker_model.as_deref(), Some("opus"));
        assert_eq!(lp.ledger.as_deref(), Some("TASKS.md"));
        assert_eq!(lp.max_iterations, Some(12));
        assert_eq!(lp.max_budget_usd, Some(3.5));
        assert_eq!(lp.question_max_s, Some(900));
        assert_eq!(lp.session.max_turns_per_agent, Some(80));
        assert_eq!(lp.session.question.as_ref().unwrap().block_s, 60);
        assert_eq!(lp.session.rate_limit_wait_max_s, Some(86_400));
        assert_eq!(lp.session.max_depth, None);

        // Absent: the wait never times out.
        assert_eq!(
            toml::from_str::<Config>("[loop]\n")
                .unwrap()
                .r#loop
                .question_max_s,
            None
        );

        assert!(toml::from_str::<Config>("[loop]\nworker_mdoel = \"opus\"").is_err());
    }

    #[test]
    fn the_daemon_table_parses() {
        let config: Config = toml::from_str(
            "
            [daemon]
            reattach_all = true
            orphan_ttl_s = 86400
            ",
        )
        .unwrap();
        assert!(config.daemon.reattach_all);
        assert_eq!(config.daemon.orphan_ttl_s, Some(86_400));

        // Absent: no wholesale adopt, orphans never destroyed.
        let bare: Config = toml::from_str("").unwrap();
        assert!(!bare.daemon.reattach_all);
        assert_eq!(bare.daemon.orphan_ttl_s, None);

        // Unknown keys under [daemon] are rejected.
        assert!(toml::from_str::<Config>("[daemon]\norphan_ttl = 10").is_err());
        assert!(toml::from_str::<Config>("[daemon]\nreattach_al = true").is_err());
    }

    #[test]
    fn the_remote_table_parses() {
        let config: Config = toml::from_str(
            "
            [remote]
            ws_bind = \"127.0.0.1:7433\"
            ws_external = true
            trust_forwarded = true
            ",
        )
        .unwrap();
        assert_eq!(config.remote.ws_bind.as_deref(), Some("127.0.0.1:7433"));
        assert!(config.remote.ws_external);
        assert!(config.remote.trust_forwarded);

        // Absent: no listener, loopback only, TCP peer addressing.
        let bare: Config = toml::from_str("").unwrap();
        assert_eq!(bare.remote.ws_bind, None);
        assert!(!bare.remote.ws_external);
        assert!(!bare.remote.trust_forwarded);

        // Unknown keys under [remote] are rejected.
        assert!(toml::from_str::<Config>("[remote]\nws_bnd = \"x\"").is_err());
    }

    #[test]
    fn the_remote_max_sessions_key_parses() {
        let config: Config = toml::from_str("[remote]\nmax_sessions = 200").unwrap();
        assert_eq!(config.remote.max_sessions, Some(200));

        // Absent: the ceiling is unbounded.
        let bare: Config = toml::from_str("").unwrap();
        assert_eq!(bare.remote.max_sessions, None);
    }

    #[test]
    fn an_empty_config_is_all_defaults() {
        let config: Config = toml::from_str("").unwrap();
        assert!(config.state_dir.as_os_str().is_empty());
        assert_eq!(config.sandbox.image, crate::DEFAULT_TAG);
        assert_eq!(config.sandbox.memory_mb, 2048);
        assert_eq!(config.sandbox.helpers_dir, None);
        assert_eq!(config.defaults.caps.max_depth, 3);
        assert_eq!(config.defaults.policies.tool_timeout_s, 120);
        assert_eq!(config.defaults.policies.rate_limit_wait_max_s, 691_200);
        assert!((config.defaults.policies.carry_budget - 0.25).abs() < 1e-9);
        assert_eq!(
            config.defaults.policies.carry_output, None,
            "session.create resolves the default"
        );
        assert!(config.engines.is_empty());
        assert!(config.egress.extra_allow.is_empty());
    }

    #[test]
    fn an_unknown_key_is_an_error() {
        for text in [
            "state_dri = \"/var/lib/ctx\"",
            "[sandbox]\nimge = \"x\"",
            "[engines.claude]\ndefault_mdoel = \"opus\"",
            "[egress]\nextra_alow = []",
        ] {
            assert!(toml::from_str::<Config>(text).is_err(), "accepted {text:?}");
        }
    }

    #[test]
    fn a_leading_tilde_in_helpers_dir_expands_against_home() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(&path, "[sandbox]\nhelpers_dir = \"~/helpers\"").unwrap();
        let config = Config::load(&path).unwrap();
        let home = PathBuf::from(std::env::var_os("HOME").unwrap());
        assert_eq!(config.sandbox.helpers_dir, Some(home.join("helpers")));
    }

    #[test]
    fn a_missing_file_loads_as_defaults() {
        let dir = tempfile::tempdir().unwrap();
        let config = Config::load(&dir.path().join("config.toml")).unwrap();
        assert!(config.state_dir.as_os_str().is_empty());
    }
}
