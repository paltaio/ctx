//! The antigravity engine adapter: the CLI's home layout, its exec env,
//! the session-owned `settings.json`, and the consumer login on disk.
//!
//! The engine keeps everything under `$HOME/.gemini`, so `HOME` is the
//! profile mount. Auth is the login file there or `GEMINI_API_KEY` on
//! the exec env alone; the key counts only while `settings.json` names
//! the `gemini` model provider, so that file differs per profile kind.
//!
//! A turn is one `antigravity acp` process, watched or not, fresh or
//! resumed. The prologue rides the protocol; the CLI cuts its instruction
//! files at a size of its own, so ctx writes none.
//!
//! The stored token is for the CLI alone. A login, a model listing and a
//! usage report each run it in a disposable sandbox, and the status of a
//! login is read from the token file.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use ctx_engine::{
    AccountInfo, AuthStatus, Engine, EngineError, EngineId, ExecSpec, HealthReport, InputCap,
    LoginCtx, LoginEnv, LoginFlow, ModelInfo, Profile, ProfileAuth, Sandbox, SessionFile,
    ShadowEntry, SteerAdvert, SteerClass, TurnParser, TurnSpec, UsageInfo, failed, nonempty,
    oauth_status, proxy_env, read_credentials_json, unsupported,
};
use ctx_image::cache::ANTIGRAVITY_PIN;
use ctx_image::config::EngineSettingsConfig;
use ctx_wire::kits::{McpServer, McpTransport, ResolvedKit};
use ctx_wire::profiles::ProfileKind;
use ctx_wire::wire::error_chain;

use crate::helpers::{is_bare_tool_name, now_unix_secs, rfc3339_secs};

use query::{Answer, Command, Queries, Query};

#[doc(hidden)]
pub use login::run_login_flow;
pub use turn::AntigravityAcpParser;

mod login;
mod query;
mod subagents;
mod turn;

pub const ENGINE_ID: &str = "antigravity";

/// The antigravity CLI's fixed path inside the sandbox: the pinned
/// version's cache directory mounts read-only at
/// `/ctx/engine-bin/antigravity`.
const BIN: &str = "/ctx/engine-bin/antigravity/antigravity";

/// The variable an env profile's key is in.
const AUTH_KEY: &str = "GEMINI_API_KEY";

/// The hosts the CLI needs: an API key dials generativelanguage, a
/// consumer login the other three. The telemetry and update hosts stay
/// closed, and so do aicode, a second source of the CLI's settings, and the
/// host of the account's picture: without them it falls back or goes on.
const PROVIDER_DOMAINS: [&str; 4] = [
    "generativelanguage.googleapis.com",
    "oauth2.googleapis.com",
    "daily-cloudcode-pa.googleapis.com",
    "www.googleapis.com",
];

/// The profile mount, the CLI's `HOME`.
const PROFILE_HOME: &str = "/ctx/profile/antigravity";

/// Everything the CLI writes under its home besides the profile-owned
/// files: the login files, `installation_id`, `jetski_state.pbtxt` and
/// `cli.log` in `.gemini/antigravity-cli`, and `config.json` and
/// `.migrated` in `.gemini/config`. The CLI replaces
/// `jetski_state.pbtxt` and `config.json` by rename, which would turn a
/// symlink back into a file.
///
/// `conversation_summaries.db` is an sqlite file; sqlite creates its `-wal` and
/// `-shm` files beside the resolved file.
const SHADOW: &[ShadowEntry] = &[
    ShadowEntry::dir(".gemini/antigravity-cli/conversations"),
    ShadowEntry::dir(".gemini/antigravity-cli/brain"),
    ShadowEntry::dir(".gemini/antigravity-cli/implicit"),
    ShadowEntry::dir(".gemini/antigravity-cli/annotations"),
    ShadowEntry::dir(".gemini/antigravity-cli/presence"),
    ShadowEntry::dir(".gemini/antigravity-cli/media_cas"),
    ShadowEntry::dir(".gemini/antigravity-cli/cache"),
    ShadowEntry::dir(".gemini/antigravity-cli/log"),
    ShadowEntry::dir(".gemini/antigravity-cli/crashes"),
    ShadowEntry::dir(".gemini/antigravity-cli/mcp"),
    ShadowEntry::dir(".gemini/antigravity-cli/builtin"),
    ShadowEntry::dir(".gemini/antigravity-cli/bin"),
    ShadowEntry::dir(".gemini/config/agents"),
    ShadowEntry::dir(SKILLS_DIR),
    ShadowEntry::dir(".gemini/config/plugins"),
    ShadowEntry::dir(".gemini/config/projects"),
    ShadowEntry::file(".gemini/antigravity-cli/conversation_summaries.db"),
    ShadowEntry::file(SETTINGS_FILE),
    ShadowEntry::file(".gemini/config/AGENTS.md"),
    ShadowEntry::file(HOOKS_FILE),
    ShadowEntry::file(MCP_CONFIG_FILE),
];

/// The CLI's settings, written by ctx per session.
const SETTINGS_FILE: &str = ".gemini/antigravity-cli/settings.json";

/// The CLI's hooks, written by ctx per session.
const HOOKS_FILE: &str = ".gemini/config/hooks.json";

/// The CLI's MCP servers, written by ctx for a session with a kit.
const MCP_CONFIG_FILE: &str = ".gemini/config/mcp_config.json";

/// Where the CLI looks for skills: the `SKILL.md` of each directory in it.
const SKILLS_DIR: &str = ".gemini/config/skills";

/// The tools every session is denied. Both start turns of their own that
/// outlive the one that asked for them.
const ALWAYS_DENIED: [&str; 2] = ["schedule", "swarm"];

/// What the hook prints for a denied tool. It needs `sh` alone, and the
/// CLI lets a call through when its hook fails.
const DENY_COMMAND: &str =
    r#"printf '%s' '{"decision":"deny","reason":"This tool is turned off in this session."}'"#;

/// The credential file a consumer login leaves in the profile. The CLI
/// keeps it when the provider refuses the login, so its presence does
/// not prove that the login still works.
const TOKEN_FILE: &str = ".gemini/antigravity-cli/antigravity-oauth-token";

/// The credential files of the CLI's other login route, removed with
/// [`TOKEN_FILE`] on logout.
const UNIFIED_TOKEN_FILES: [&str; 2] = [
    ".gemini/antigravity-cli/antigravity-oauth-token-unified",
    ".gemini/antigravity-cli/antigravity-oauth-token-unified-session",
];

/// The pinned env every exec carries beside `HOME` and the proxy
/// variables: self-update off, the CLI's own retries capped so a
/// provider limit surfaces within seconds, and a dumb terminal.
const PINNED_ENV: [(&str, &str); 3] = [
    ("AGY_CLI_DISABLE_AUTO_UPDATE", "true"),
    ("AGY_CLI_MODEL_API_MAX_RETRIES", "2"),
    ("TERM", "dumb"),
];

/// Reserved beyond the keys the exec env sets: the compaction threshold
/// and the two switches that select another login route.
/// `GEMINI_API_KEY` and `GOOGLE_GEMINI_BASE_URL` stay unreserved: they
/// are what env-kind profiles exist to set.
const RESERVED_ENV_EXTRA: [&str; 3] = [
    "AGY_CLI_AUTO_COMPACT_OVERRIDE",
    "AGY_ADC_AUTH",
    "AGY_UNIFIED_LOGIN",
];

/// The most prompt text one input takes, in bytes. The CLI cuts a user
/// message at 192,000 bytes without an error; the difference is left
/// for the tags it wraps the text in and the characters that keep a slash
/// from running as a command.
const INPUT_CAP: InputCap = InputCap::Bytes(188_000);

/// The keys of the `[engines.antigravity.settings]` surface.
const SETTINGS_KEYS: [&str; 1] = ["deny"];

/// The validated `[engines.antigravity.settings]` surface.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AntigravitySettings {
    deny: Vec<String>,
}

impl AntigravitySettings {
    /// Validates and builds the surface from
    /// `[engines.antigravity.settings]`. A key another engine's surface
    /// owns is refused naming this engine. Deny entries must be bare
    /// tool names (`[A-Za-z][A-Za-z0-9_]*`) or name an MCP tool as
    /// `mcp__<server>__<tool>`, where both parts can also have `-` and `.`;
    /// duplicates collapse.
    ///
    /// # Errors
    ///
    /// Returns the rejected key's failure, for the caller to fail
    /// config load with.
    pub fn from_config(config: &EngineSettingsConfig) -> Result<Self, String> {
        for key in config.set_keys() {
            if !SETTINGS_KEYS.contains(&key) {
                return Err(format!(
                    "[engines.antigravity.settings] key {key:?} is not an antigravity \
                     settings key"
                ));
            }
        }
        let mut deny: Vec<String> = Vec::new();
        for entry in config.deny.as_deref().unwrap_or_default() {
            let mcp = entry.starts_with(MCP_PREFIX);
            if mcp && mcp_tools(entry).is_empty() {
                return Err(format!(
                    "[engines.antigravity.settings] deny entry {entry:?} is not an MCP tool \
                     name: mcp__<server>__<tool>"
                ));
            }
            if !mcp && !is_bare_tool_name(entry) {
                return Err(format!(
                    "[engines.antigravity.settings] deny entry {entry:?} is not a bare \
                     tool name"
                ));
            }
            if !deny.contains(entry) {
                deny.push(entry.clone());
            }
        }
        Ok(Self { deny })
    }

    /// The tool names the deployment denies.
    pub fn deny(&self) -> &[String] {
        &self.deny
    }

    /// The session-owned `hooks.json`: hooks that deny tools by name, those
    /// of subagents included. The model still sees them, and a hook is no
    /// security boundary, since the CLI ignores one that fails.
    ///
    /// The CLI runs MCP tools through one tool of its own, `call_mcp_tool`,
    /// and gives a hook the server and the tool as arguments. A tool that is
    /// set to load eagerly has a name of its own.
    fn hooks_json(&self) -> String {
        let (mcp, bare): (Vec<&str>, Vec<&str>) = self
            .deny
            .iter()
            .map(String::as_str)
            .partition(|name| name.starts_with(MCP_PREFIX));
        let mcp: Vec<(&str, &str)> = mcp.into_iter().flat_map(mcp_tools).collect();
        let eager = mcp
            .iter()
            .map(|(server, tool)| format!("mcp_{server}_{tool}").replace('.', r"\."));
        let names: Vec<String> = ALWAYS_DENIED
            .into_iter()
            .chain(bare)
            .map(str::to_owned)
            .chain(eager)
            .collect();
        let hook = |matcher: &str, command: &str| {
            json!({
                "matcher": format!("^({matcher})$"),
                "hooks": [{"type": "command", "command": command, "timeout": 10}],
            })
        };
        let mut rules = vec![hook(&names.join("|"), DENY_COMMAND)];
        if !mcp.is_empty() {
            rules.push(hook("call_mcp_tool", &deny_mcp_command(&mcp)));
        }
        let hooks = json!({"ctx": {"PreToolUse": rules}});
        format!("{hooks}\n")
    }
}

/// What a denied MCP tool's name starts with.
const MCP_PREFIX: &str = "mcp__";

/// Every server and tool that `mcp__<server>__<tool>` can stand for: both
/// parts can have underscores. Empty for a name with any other character
/// than letters, digits, `_`, `-` and `.`. The parts go into a pattern and
/// into a quoted string of a shell command, and of these only the dot
/// means something there.
fn mcp_tools(name: &str) -> Vec<(&str, &str)> {
    let Some(rest) = name.strip_prefix(MCP_PREFIX) else {
        return Vec::new();
    };
    let plain = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.');
    if !rest.chars().all(plain) {
        return Vec::new();
    }
    (1..rest.len())
        .filter_map(|at| Some((&rest[..at], rest[at..].strip_prefix("__")?)))
        .filter(|(_, tool)| !tool.is_empty())
        .collect()
}

/// The hook command for `call_mcp_tool`. The CLI gives it the call as one
/// line of JSON with sorted keys. The command reads it in the shell itself
/// and prints an empty answer for any other tool.
fn deny_mcp_command(tools: &[(&str, &str)]) -> String {
    let patterns: Vec<String> = tools
        .iter()
        .map(|(server, tool)| format!(r#"*'"ServerName":"{server}"'*'"ToolName":"{tool}"'*"#))
        .collect();
    let patterns = patterns.join("|");
    format!("IFS= read -r call; case $call in {patterns}) {DENY_COMMAND};; *) printf '{{}}';; esac")
}

/// The antigravity engine adapter.
#[derive(Debug, Clone, Default)]
pub struct AntigravityEngine {
    settings: AntigravitySettings,
    /// The wiring login flows, model listings and usage reports run
    /// against; without it they are unsupported.
    login: Option<LoginEnv>,
    /// Shared by all clones, so they run one command at a time per
    /// profile.
    queries: Arc<Queries>,
}

impl AntigravityEngine {
    /// Builds the antigravity adapter.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the engine-native settings surface.
    #[must_use]
    pub fn with_settings(mut self, settings: AntigravitySettings) -> Self {
        self.settings = settings;
        self
    }

    /// Arms login flows with the core wiring they run against.
    #[must_use]
    pub fn with_login(mut self, env: LoginEnv) -> Self {
        self.login = Some(env);
        self
    }

    /// The engine-native settings surface.
    pub fn settings(&self) -> &AntigravitySettings {
        &self.settings
    }

    /// What the CLI prints for one command on a login profile.
    async fn ask(&self, command: Command, p: &Profile) -> Result<Answer, EngineError> {
        let query = Query {
            env: self.login_env(command)?,
            command,
            profile_dir: p.dir.clone(),
            api_key: None,
        };
        query.check_profile().await?;
        self.queries.read(query).await
    }

    fn login_env(&self, command: Command) -> Result<LoginEnv, EngineError> {
        self.login.clone().ok_or_else(|| {
            unsupported(match command {
                Command::Models => "models",
                Command::Usage => "usage",
            })
        })
    }
}

#[async_trait]
impl Engine for AntigravityEngine {
    fn id(&self) -> EngineId {
        EngineId::new(ENGINE_ID)
    }

    /// The built-in pin itself, the only version that can be fetched.
    fn min_version(&self) -> Option<&'static str> {
        Some(ANTIGRAVITY_PIN)
    }

    /// The CLI takes text for the running turn. It has no channel to a
    /// subagent.
    fn steer_advert(&self) -> SteerAdvert {
        SteerAdvert {
            main: Some(SteerClass::Injected),
            native: None,
        }
    }

    fn provider_domains(&self) -> Vec<String> {
        PROVIDER_DOMAINS.map(str::to_owned).to_vec()
    }

    fn turn_command(&self, _t: &TurnSpec) -> ExecSpec {
        ExecSpec::Sandbox {
            // The log goes to stderr: only there does the CLI say when a
            // spent quota resets.
            argv: [
                BIN,
                "acp",
                "--dangerously-skip-permissions",
                "--disable-telemetry",
                "--log-file",
                "/dev/stderr",
            ]
            .map(str::to_owned)
            .to_vec(),
            env: antigravity_env(),
            cwd: Some("/workspace".to_owned()),
            stdin: Some(format!("{}\n", turn::initialize_frame())),
            interactive: true,
            tty: false,
        }
    }

    fn parser(&self) -> Box<dyn TurnParser> {
        Box::new(AntigravityAcpParser::default())
    }

    fn turn_parser(&self, t: &TurnSpec) -> Box<dyn TurnParser> {
        Box::new(AntigravityAcpParser::new(t))
    }

    /// The stream names the window after each model call.
    fn runtime_window(&self) -> bool {
        true
    }

    fn input_cap(&self) -> Option<InputCap> {
        Some(INPUT_CAP)
    }

    fn guard_verified(&self) -> bool {
        true
    }

    fn reserved_env_keys(&self) -> Vec<String> {
        antigravity_env()
            .into_iter()
            .map(|(key, _)| key)
            .chain(RESERVED_ENV_EXTRA.map(str::to_owned))
            .collect()
    }

    fn required_auth_keys(&self) -> &'static [&'static str] {
        &[AUTH_KEY]
    }

    fn base_url_keys(&self) -> &'static [&'static str] {
        &["GOOGLE_GEMINI_BASE_URL"]
    }

    fn shadow_entries(&self) -> &'static [ShadowEntry] {
        SHADOW
    }

    fn session_files(
        &self,
        _prologue: Option<&str>,
        kit: Option<&ResolvedKit>,
        auth: &ProfileAuth,
    ) -> Vec<SessionFile> {
        let mut files = vec![
            settings_file(auth.kind),
            SessionFile {
                name: HOOKS_FILE.to_owned(),
                content: self.settings.hooks_json(),
            },
        ];
        if let Some(kit) = kit.filter(|kit| !kit.manifest.mcp.is_empty()) {
            files.push(SessionFile {
                name: MCP_CONFIG_FILE.to_owned(),
                content: mcp_config_json(&kit.manifest.mcp),
            });
        }
        files
    }

    fn kit_skills_dir(&self, _kit_name: &str) -> Option<String> {
        Some(SKILLS_DIR.to_owned())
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
            .ensure(ENGINE_ID, &env.version, |line| {
                tracing::debug!(line, "login binary fetch");
            })
            .await
            .map_err(|e| failed(error_chain(&e)))?;
        let profile_dir = l.profile.dir.clone();
        let (events, mut input, cancel) = (l.events, l.input, l.cancel);
        let queries = Arc::clone(&self.queries);
        Ok(LoginFlow {
            task: Box::pin(async move {
                run_login_flow(
                    &env,
                    &binary_dir,
                    &profile_dir,
                    &events,
                    &mut input,
                    &cancel,
                    || queries.accept_login(&profile_dir),
                )
                .await
            }),
        })
    }

    /// Reads the credential file. The CLI's own status command spends the
    /// refresh token without saving the new one, so it is never run.
    async fn auth_status(&self, p: &Profile) -> Result<AuthStatus, EngineError> {
        login_status(&p.dir).await
    }

    async fn account(&self, p: &Profile) -> AccountInfo {
        // The email is the whole identity: the file names no plan.
        AccountInfo {
            email: read_login(&p.dir)
                .await
                .ok()
                .flatten()
                .and_then(|login| nonempty(login.id_token_email)),
            ..AccountInfo::default()
        }
    }

    async fn models(&self, p: &Profile) -> Result<Vec<ModelInfo>, EngineError> {
        query::models(&self.ask(Command::Models, p).await?)
    }

    /// The CLI lists the models of a key from a catalog of its own, once
    /// the key is set.
    async fn env_models(
        &self,
        p: &Profile,
        env: &BTreeMap<String, String>,
    ) -> Result<Vec<ModelInfo>, EngineError> {
        let command = Command::Models;
        let login_env = self.login_env(command)?;
        let Some(key) = nonempty(env.get(AUTH_KEY).cloned()) else {
            return Err(failed(format!("the profile sets no {AUTH_KEY}")));
        };
        let query = Query {
            env: login_env,
            command,
            profile_dir: p.dir.clone(),
            api_key: Some(key),
        };
        query::models(&self.queries.read(query).await?)
    }

    async fn usage(&self, p: &Profile) -> Result<UsageInfo, EngineError> {
        query::usage(&self.ask(Command::Usage, p).await?)
    }

    async fn logout(&self, p: &Profile) -> Result<(), EngineError> {
        let Some(env) = &self.login else {
            return self.queries.log_out(&p.dir).await;
        };
        let (queries, dir) = (Arc::clone(&self.queries), p.dir.clone());
        // In its own task: a command that still runs can save the token
        // again, also after the caller has gone away.
        let logout = env.tasks.spawn(async move { queries.log_out(&dir).await });
        logout
            .await
            .map_err(|_| failed("the antigravity logout task panicked"))?
    }

    async fn health(&self, _s: &dyn Sandbox) -> Result<HealthReport, EngineError> {
        Err(unsupported("health"))
    }
}

/// The env every exec gets: the profile as home, the pinned switches,
/// and the loopback proxy bridge.
fn antigravity_env() -> Vec<(String, String)> {
    let mut env = vec![("HOME".to_owned(), PROFILE_HOME.to_owned())];
    env.extend(PINNED_ENV.map(|(k, v)| (k.to_owned(), v.to_owned())));
    env.extend(proxy_env());
    env
}

/// The CLI's `settings.json`: no shared background server, no feedback
/// survey, and no paid credits once a plan's quota runs out.
/// Under an env profile the model provider is `gemini`, without which
/// the CLI ignores `GEMINI_API_KEY`; with it and no key the CLI refuses
/// to start, so an oauth profile leaves it out.
fn settings_file(kind: ProfileKind) -> SessionFile {
    let mut settings = json!({
        "sharedServer": "off",
        "showFeedbackSurvey": false,
        "useG1Credits": false,
    });
    if kind == ProfileKind::Env {
        settings["modelProvider"] = json!("gemini");
    }
    SessionFile {
        name: SETTINGS_FILE.to_owned(),
        content: format!("{settings}\n"),
    }
}

/// The CLI's `mcp_config.json`: one entry per kit server, with the values of
/// the kit as they are. The CLI expands no variables in them.
fn mcp_config_json(servers: &[McpServer]) -> String {
    let entry = |server: &McpServer| match server.transport {
        McpTransport::Stdio => {
            json!({"command": server.command, "args": server.args, "env": server.env})
        }
        McpTransport::Http => json!({"serverUrl": server.url, "headers": server.headers}),
    };
    let entries = servers.iter().map(|one| (one.name.clone(), entry(one)));
    let entries: Map<String, Value> = entries.collect();
    format!("{}\n", json!({"mcpServers": entries}))
}

/// The fields read from [`TOKEN_FILE`].
#[derive(Deserialize)]
struct Login {
    #[serde(default)]
    token: Option<Grant>,
    /// The account email.
    #[serde(default)]
    id_token_email: Option<String>,
}

/// The token values are only tested for presence.
#[derive(Deserialize)]
struct Grant {
    #[serde(default)]
    access_token: Option<String>,
    /// Present when the CLI can renew the access token in place.
    #[serde(default)]
    refresh_token: Option<String>,
    /// The access token's expiry, an RFC 3339 UTC instant.
    #[serde(default)]
    expiry: Option<String>,
}

async fn read_login(profile_dir: &Path) -> Result<Option<Login>, EngineError> {
    read_credentials_json(&profile_dir.join(TOKEN_FILE)).await
}

/// What the token file says about the login. The provider can have revoked
/// it since.
async fn login_status(profile_dir: &Path) -> Result<AuthStatus, EngineError> {
    let Some(token) = read_login(profile_dir).await?.and_then(|login| login.token) else {
        return Ok(AuthStatus::Unauthenticated);
    };
    let refresh = nonempty(token.refresh_token);
    if refresh.is_none() && nonempty(token.access_token).is_none() {
        return Ok(AuthStatus::Unauthenticated);
    }
    let lapsed = token
        .expiry
        .as_deref()
        .and_then(rfc3339_secs)
        .is_some_and(|expiry| expiry <= now_unix_secs());
    Ok(oauth_status(lapsed, refresh.as_deref()))
}

/// Removes the token files of both login routes. Blocking.
fn remove_login(profile_dir: &Path) -> Result<(), EngineError> {
    for file in [TOKEN_FILE].into_iter().chain(UNIFIED_TOKEN_FILES) {
        let path = profile_dir.join(file);
        match std::fs::remove_file(&path) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                return Err(failed(format!("cannot remove {}: {e}", path.display())));
            }
            _ => {}
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The CLI cuts a message at 192,000 bytes and wraps it in 413 bytes
    /// of its own.
    #[test]
    fn the_input_cap_leaves_room_for_the_wrapper_and_every_escape() {
        let text = "/goal ".repeat(40_000);
        let text = INPUT_CAP.head(&text);
        let sent = turn::escape_slash_text(text);
        assert_eq!(sent.len(), 188_000 + turn::ESCAPES_MAX * 3);
        assert!(sent.len() + 413 <= 192_000, "{}", sent.len());
    }
}
