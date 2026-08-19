//! The grok engine adapter: builds grok turn execs, the per-turn
//! prompt file behind `--prompt-file`, the `--rules` prologue, and the
//! session-owned `config.toml`.
//!
//! Turns run headless with `--always-approve`; the ctx sandbox is the
//! containment. The prompt rides a ctx-written per-agent file in the
//! session's engine state, declared through `turn_files` and named
//! container-absolute on the argv - never argv or stdin, whose kernel
//! cap and whitespace trimming corrupt large prompts - and `--verbatim`
//! keeps it inline and unwrapped at every size. A fresh session runs
//! under `-s` with a ctx-minted v4 UUID the engine honors pre-network;
//! a resume replaces it with `-r`. Model and effort pass through
//! verbatim; effort is engine-validated per model, so an unknown value
//! fails the exec as an ordinary failed turn. The prologue rides
//! `--rules` on every exec that has one, and a definition's
//! `system_prompt_extra` appends after it inside the same value. Auth
//! is a profile `auth.json` or the `XAI_API_KEY` env var on the exec
//! env alone.

use async_trait::async_trait;

use ctx_engine::{
    AccountInfo, AuthStatus, Engine, EngineError, EngineId, ExecSpec, HealthReport, LoginCtx,
    LoginFlow, ModelInfo, Profile, ProfileAuth, Sandbox, SessionFile, TurnOutcome, TurnParser,
    TurnSpec, UsageInfo, degraded, proxy_env, unsupported, uuid_v4,
};
use ctx_wire::kits::ResolvedKit;
use ctx_wire::wire::Event;

pub const ENGINE_ID: &str = "grok";

/// The grok CLI's fixed path inside the sandbox: the pinned version's
/// cache directory mounts read-only at `/ctx/engine-bin/grok`.
const BIN: &str = "/ctx/engine-bin/grok/grok";

/// The profile mount, grok's home: `GROK_HOME` makes the mount itself
/// the home with no `.grok` level, and `HOME` at the same path keeps
/// the compat reads inside the profile.
const PROFILE_HOME: &str = "/ctx/profile/grok";

/// The session engine-state dir's in-container mount, where the
/// per-turn prompt file lands.
const ENGINE_STATE_MOUNT: &str = "/ctx/engine/grok";

/// The pinned env every turn exec carries beside the home pair: the
/// native subagent and workflow tools removed from the tool schema,
/// feedback and telemetry off, and a dumb terminal.
const PINNED_ENV: [(&str, &str); 6] = [
    ("GROK_SUBAGENTS", "0"),
    ("GROK_WORKFLOWS", "0"),
    ("GROK_FEEDBACK_ENABLED", "0"),
    ("GROK_TELEMETRY_ENABLED", "0"),
    ("GROK_TELEMETRY_TRACE_UPLOAD", "0"),
    ("TERM", "dumb"),
];

/// Reserved beyond the keys the exec env itself sets: the auth and
/// config overlays, the engine's own sandbox, the base-URL redirects
/// outside the declared seam, the title-refresh and exit-timeout
/// levers, the log-file redirect, and `RUST_LOG`, whose debug output
/// breaks the empty-stderr contract. `XAI_API_KEY` stays unreserved -
/// it is the auth surface env-kind profiles exist to set.
const RESERVED_ENV_EXTRA: [&str; 13] = [
    "GROK_AUTH",
    "GROK_AUTH_PATH",
    "GROK_AUTH_EARLY_INVALIDATION_SECS",
    "GROK_CONFIG",
    "GROK_CONFIG_PATH",
    "GROK_SANDBOX",
    "GROK_CLI_CHAT_PROXY_BASE_URL",
    "GROK_MODELS_BASE_URL",
    "GROK_MODELS_LIST_URL",
    "GROK_TITLE_REFRESH",
    "GROK_LOG_FILE",
    "GROK_EXIT_TIMEOUT_SECS",
    "RUST_LOG",
];

/// The session-owned `config.toml`: autoupdate and the startup
/// catalog prefetch off, and the `.claude/` and `.cursor/` workspace
/// compat trees off - the engine's only off switches; `CLAUDE.md`,
/// `AGENTS.md`, and `.grok/rules/` stay user surfaces read by design.
/// Grok appends one `[marketplace]` table at bootstrap and otherwise
/// preserves the file verbatim, so re-authoring is idempotent.
const CONFIG_TOML: &str = "\
[cli]
auto_update = false

[features]
remote_fetch = false

[compat.claude]
rules = false
hooks = false
skills = false
agents = false
mcps = false
sessions = false

[compat.cursor]
rules = false
skills = false
mcps = false
";

/// The context window of every catalog model, in tokens. Model strings
/// are engine-validated against the embedded catalog - a bad `-m`
/// fails the exec before any turn - so any model that runs a turn is a
/// catalog model at the catalog window.
const CONTEXT_WINDOW: u64 = 500_000;

/// The grok engine adapter.
#[derive(Debug, Clone, Default)]
pub struct GrokEngine;

impl GrokEngine {
    /// Builds the grok adapter.
    pub fn new() -> Self {
        Self
    }
}

#[async_trait]
impl Engine for GrokEngine {
    fn id(&self) -> EngineId {
        EngineId::new(ENGINE_ID)
    }

    fn provider_domains(&self) -> Vec<String> {
        // The union over both credential kinds: oauth dials
        // cli-chat-proxy.grok.com and auth.x.ai, env-kind dials
        // api.x.ai, and the mere presence of XAI_API_KEY triggers one
        // speculative api.x.ai dial at startup.
        ["cli-chat-proxy.grok.com", "api.x.ai", "auth.x.ai"]
            .map(str::to_owned)
            .to_vec()
    }

    fn turn_command(&self, t: &TurnSpec) -> ExecSpec {
        let mut argv = vec![BIN.to_owned(), "--prompt-file".to_owned()];
        argv.push(format!("{ENGINE_STATE_MOUNT}/{}", prompt_file_name(t)));
        argv.extend(
            [
                "--output-format",
                "streaming-json",
                "--always-approve",
                "--verbatim",
                "--disable-web-search",
                "--cwd",
                "/workspace",
                "-m",
            ]
            .map(str::to_owned),
        );
        argv.push(t.model.clone());
        if let Some(effort) = &t.effort {
            argv.push("--effort".to_owned());
            argv.push(effort.clone());
        }
        if let Some(rules) = rules_value(t) {
            argv.push("--rules".to_owned());
            argv.push(rules);
        }
        if let Some(session) = &t.engine_session {
            argv.push("-r".to_owned());
            argv.push(session.clone());
        } else {
            argv.push("-s".to_owned());
            argv.push(uuid_v4());
        }
        if let Some(max_turns) = t.max_turns {
            argv.push("--max-turns".to_owned());
            argv.push(max_turns.to_string());
        }
        ExecSpec::Sandbox {
            argv,
            env: grok_env(),
            cwd: Some("/workspace".to_owned()),
            stdin: None,
            interactive: false,
            tty: false,
        }
    }

    /// The per-turn prompt file: the turn's prompt bytes verbatim, in
    /// the per-agent name the exec argv also derives from the spec.
    /// `system_prompt_extra` never enters it; it rides `--rules`.
    fn turn_files(&self, t: &TurnSpec) -> Vec<SessionFile> {
        vec![SessionFile {
            name: prompt_file_name(t),
            content: t.prompt.clone(),
        }]
    }

    fn parser(&self) -> Box<dyn TurnParser> {
        Box::new(GrokParser)
    }

    fn session_files(
        &self,
        _prologue: Option<&str>,
        _kit: Option<&ResolvedKit>,
        _auth: &ProfileAuth,
    ) -> Vec<SessionFile> {
        // The prologue rides `--rules` and both profile kinds carry the
        // same config: grok's auth is a credential file or an env var,
        // never config content. No kit surface exists.
        vec![SessionFile {
            name: "config.toml".to_owned(),
            content: CONFIG_TOML.to_owned(),
        }]
    }

    fn context_window(&self, _model: &str) -> Option<u64> {
        Some(CONTEXT_WINDOW)
    }

    fn reports_cost(&self) -> bool {
        // Every `end` carries `total_cost_usd`, on both credential
        // kinds.
        true
    }

    fn reserved_env_keys(&self) -> Vec<String> {
        grok_env()
            .into_iter()
            .map(|(key, _)| key)
            .chain(RESERVED_ENV_EXTRA.map(str::to_owned))
            .collect()
    }

    fn required_auth_keys(&self) -> &'static [&'static str] {
        &["XAI_API_KEY"]
    }

    fn base_url_keys(&self) -> &'static [&'static str] {
        &["GROK_XAI_API_BASE_URL"]
    }

    async fn login(&self, _l: LoginCtx<'_>) -> Result<LoginFlow, EngineError> {
        Err(unsupported("login"))
    }

    async fn auth_status(&self, _p: &Profile) -> Result<AuthStatus, EngineError> {
        Err(unsupported("auth status"))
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

    async fn logout(&self, _p: &Profile) -> Result<(), EngineError> {
        Err(unsupported("logout"))
    }

    async fn health(&self, _s: &dyn Sandbox) -> Result<HealthReport, EngineError> {
        Err(unsupported("health"))
    }
}

/// The turn's prompt file, named per agent: a session's agents share
/// one engine-state dir and same-engine turns run concurrently, so a
/// shared name would let one agent's turn build overwrite another's
/// prompt between its write and its spawn.
fn prompt_file_name(t: &TurnSpec) -> String {
    format!("prompt-{}.txt", t.agent)
}

/// The `--rules` value: the definition's per-agent extra appends after
/// the session's own prologue, which the flag already carries.
fn rules_value(t: &TurnSpec) -> Option<String> {
    match (&t.prologue, &t.system_prompt_extra) {
        (Some(prologue), Some(extra)) => Some(format!("{prologue}\n\n{extra}")),
        (Some(prologue), None) => Some(prologue.clone()),
        (None, Some(extra)) => Some(extra.clone()),
        (None, None) => None,
    }
}

/// The env every grok exec gets: the profile as home twice over
/// (`GROK_HOME` makes the mount the home, `HOME` keeps the compat
/// reads beside it), the pinned disable set, and the loopback proxy
/// bridge. The engine's HTTP stack reads the lowercase proxy pair -
/// `https_proxy` alone routes it, `HTTP_PROXY` alone moves nothing -
/// so the `HTTPS_PROXY`/`NO_PROXY` pair is duplicated lowercase at
/// the same values.
fn grok_env() -> Vec<(String, String)> {
    let mut env = vec![
        ("HOME".to_owned(), PROFILE_HOME.to_owned()),
        ("GROK_HOME".to_owned(), PROFILE_HOME.to_owned()),
    ];
    env.extend(PINNED_ENV.map(|(k, v)| (k.to_owned(), v.to_owned())));
    env.extend(proxy_env());
    let lowercase: Vec<(String, String)> = env
        .iter()
        .filter(|(key, _)| key == "HTTPS_PROXY" || key == "NO_PROXY")
        .map(|(key, value)| (key.to_lowercase(), value.clone()))
        .collect();
    env.extend(lowercase);
    env
}

/// An inert stream normalizer: every line degrades to a log event, no
/// metadata is harvested, and the turn ends unclassified.
#[derive(Debug, Default)]
pub struct GrokParser;

impl TurnParser for GrokParser {
    fn feed_line(&mut self, line: &str) -> Vec<Event> {
        vec![degraded(line)]
    }

    fn engine_session(&self) -> Option<String> {
        None
    }

    fn finish(self: Box<Self>) -> TurnOutcome {
        TurnOutcome::default()
    }
}
