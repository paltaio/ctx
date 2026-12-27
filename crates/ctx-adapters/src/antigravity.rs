//! The antigravity engine adapter: the CLI's home layout, its exec env,
//! the session-owned `settings.json`, and the consumer login on disk.
//!
//! The engine keeps everything under `$HOME/.gemini`, so `HOME` is the
//! profile mount. Auth is the login file there or `GEMINI_API_KEY` on
//! the exec env alone; the key counts only while `settings.json` names
//! the `gemini` model provider, so that file differs per profile kind.
//!
//! A turn opens `antigravity acp` and stops after the protocol
//! handshake: it fails before its prompt is written, and says so in a
//! `log` event.

use std::path::Path;

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Value, json};

use ctx_engine::{
    AccountInfo, AuthStatus, Engine, EngineError, EngineId, ExecSpec, HealthReport, InputCap,
    LoginCtx, LoginEnv, LoginFlow, ModelInfo, Profile, ProfileAuth, Sandbox, SessionFile,
    ShadowEntry, TurnEnd, TurnOutcome, TurnParser, TurnSpec, UsageInfo, degraded, nonempty,
    oauth_status, proxy_env, read_credentials_json, remove_credentials_file, unsupported,
};
use ctx_image::cache::ANTIGRAVITY_PIN;
use ctx_image::config::EngineSettingsConfig;
use ctx_wire::kits::ResolvedKit;
use ctx_wire::profiles::ProfileKind;
use ctx_wire::wire::{Event, Log};

use crate::acp::{self, Inbound};
use crate::helpers::{frame, is_bare_tool_name, now_unix_secs, rfc3339_secs};

pub const ENGINE_ID: &str = "antigravity";

/// The antigravity CLI's fixed path inside the sandbox: the pinned
/// version's cache directory mounts read-only at
/// `/ctx/engine-bin/antigravity`.
const BIN: &str = "/ctx/engine-bin/antigravity/antigravity";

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
    ShadowEntry::dir(".gemini/config/skills"),
    ShadowEntry::dir(".gemini/config/plugins"),
    ShadowEntry::dir(".gemini/config/projects"),
    ShadowEntry::file(".gemini/antigravity-cli/conversation_summaries.db"),
    ShadowEntry::file(SETTINGS_FILE),
    ShadowEntry::file(".gemini/config/AGENTS.md"),
    ShadowEntry::file(".gemini/config/hooks.json"),
    ShadowEntry::file(".gemini/config/mcp_config.json"),
];

/// The CLI's settings, written by ctx per session.
const SETTINGS_FILE: &str = ".gemini/antigravity-cli/settings.json";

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
/// for the tags it wraps the text in and the characters that keep a
/// leading `/` from running as a command.
const INPUT_CAP: InputCap = InputCap::Bytes(188_000);

/// The id of the `initialize` request.
const INIT_ID: u64 = 1;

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
    /// tool names (`[A-Za-z][A-Za-z0-9_]*`), duplicates collapsing.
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
            if !is_bare_tool_name(entry) {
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
}

/// The antigravity engine adapter.
#[derive(Debug, Clone, Default)]
pub struct AntigravityEngine {
    settings: AntigravitySettings,
    /// The wiring login flows run against; without it login is
    /// unsupported.
    login: Option<LoginEnv>,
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

    fn provider_domains(&self) -> Vec<String> {
        // The union over both credential kinds: an API key dials
        // generativelanguage, a consumer login the other three. The
        // telemetry and update hosts stay closed.
        [
            "generativelanguage.googleapis.com",
            "oauth2.googleapis.com",
            "daily-cloudcode-pa.googleapis.com",
            "www.googleapis.com",
        ]
        .map(str::to_owned)
        .to_vec()
    }

    fn turn_command(&self, _t: &TurnSpec) -> ExecSpec {
        let init = frame(
            Some(INIT_ID),
            "initialize",
            Some(json!({"protocolVersion": 1, "clientCapabilities": {}})),
        );
        ExecSpec::Sandbox {
            argv: [
                BIN,
                "acp",
                "--dangerously-skip-permissions",
                "--disable-telemetry",
            ]
            .map(str::to_owned)
            .to_vec(),
            env: antigravity_env(),
            cwd: Some("/workspace".to_owned()),
            stdin: Some(format!("{init}\n")),
            interactive: true,
            tty: false,
        }
    }

    fn parser(&self) -> Box<dyn TurnParser> {
        Box::new(AntigravityAcpParser::default())
    }

    fn input_cap(&self) -> Option<InputCap> {
        Some(INPUT_CAP)
    }

    fn reserved_env_keys(&self) -> Vec<String> {
        antigravity_env()
            .into_iter()
            .map(|(key, _)| key)
            .chain(RESERVED_ENV_EXTRA.map(str::to_owned))
            .collect()
    }

    fn required_auth_keys(&self) -> &'static [&'static str] {
        &["GEMINI_API_KEY"]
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
        _kit: Option<&ResolvedKit>,
        auth: &ProfileAuth,
    ) -> Vec<SessionFile> {
        vec![SessionFile {
            name: SETTINGS_FILE.to_owned(),
            content: settings_json(auth.kind),
        }]
    }

    async fn login(&self, l: LoginCtx<'_>) -> Result<LoginFlow, EngineError> {
        if l.method != "oauth" {
            return Err(unsupported(&format!("login method {}", l.method)));
        }
        Err(match &self.login {
            Some(env) => unsupported(&format!("login on version {}", env.version)),
            None => unsupported("login"),
        })
    }

    /// Reads the credential file. The CLI's own status command spends the
    /// refresh token without saving the new one, so it is never run.
    async fn auth_status(&self, p: &Profile) -> Result<AuthStatus, EngineError> {
        let Some(token) = read_login(&p.dir).await?.and_then(|login| login.token) else {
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

    async fn models(&self, _p: &Profile) -> Result<Vec<ModelInfo>, EngineError> {
        Err(unsupported("models"))
    }

    async fn usage(&self, _p: &Profile) -> Result<UsageInfo, EngineError> {
        Err(unsupported("usage"))
    }

    async fn logout(&self, p: &Profile) -> Result<(), EngineError> {
        remove_credentials_file(&p.dir.join(TOKEN_FILE)).await?;
        for file in UNIFIED_TOKEN_FILES {
            remove_credentials_file(&p.dir.join(file)).await?;
        }
        Ok(())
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

/// The session-owned `settings.json`: no shared background server, no
/// feedback survey, and no paid credits once a plan's quota runs out.
/// Under an env profile the model provider is `gemini`, without which
/// the CLI ignores `GEMINI_API_KEY`; with it and no key the CLI refuses
/// to start, so an oauth profile leaves it out.
fn settings_json(kind: ProfileKind) -> String {
    let mut settings = json!({
        "sharedServer": "off",
        "showFeedbackSurvey": false,
        "useG1Credits": false,
    });
    if kind == ProfileKind::Env {
        settings["modelProvider"] = json!("gemini");
    }
    format!("{settings}\n")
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

/// The parser of one `antigravity acp` turn. It declares the turn over
/// once the CLI answers the handshake, before any prompt is written, so
/// the turn ends as failed with its input undelivered.
#[derive(Debug, Default)]
pub struct AntigravityAcpParser {
    over: bool,
}

impl TurnParser for AntigravityAcpParser {
    fn feed_line(&mut self, line: &str) -> Vec<Event> {
        let line = line.trim();
        if line.is_empty() || self.over {
            return Vec::new();
        }
        let record = serde_json::from_str::<Value>(line).ok();
        match record
            .as_ref()
            .and_then(Value::as_object)
            .and_then(acp::inbound)
        {
            Some(Inbound::Response { id: INIT_ID }) => {
                self.over = true;
                vec![Event::Log(Log {
                    level: "error".to_owned(),
                    message: "antigravity turns are not supported: the prompt was not sent"
                        .to_owned(),
                })]
            }
            _ => vec![degraded(line)],
        }
    }

    fn engine_session(&self) -> Option<String> {
        None
    }

    fn turn_over(&self) -> bool {
        self.over
    }

    fn finish(self: Box<Self>) -> TurnOutcome {
        TurnOutcome {
            end: Some(TurnEnd::Failed),
            input_undelivered: true,
            ..TurnOutcome::default()
        }
    }
}
