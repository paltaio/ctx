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
//! `provider/model` slugs and effort maps to `--variant`. Auth is
//! env-kind only: `OPENROUTER_API_KEY` on the exec env alone
//! authenticates, and no credential artifact ever exists in the
//! profile.

use async_trait::async_trait;
use serde_json::json;

use ctx_engine::{
    AccountInfo, AuthStatus, Engine, EngineError, EngineId, ExecSpec, HealthReport, LoginCtx,
    LoginFlow, ModelInfo, Profile, ProfileAuth, Sandbox, SessionFile, TurnOutcome, TurnParser,
    TurnSpec, UsageInfo, proxy_env, unsupported,
};
use ctx_wire::kits::ResolvedKit;
use ctx_wire::profiles::ProfileKind;
use ctx_wire::wire::Event;

pub const ENGINE_ID: &str = "opencode";

/// The opencode CLI's fixed path inside the sandbox: the pinned
/// version's cache directory mounts read-only at
/// `/ctx/engine-bin/opencode`.
const BIN: &str = "/ctx/engine-bin/opencode/opencode";

/// The profile mount, opencode's `HOME`: the one lever that relocates
/// all four of its roots (config, data, state, cache).
const PROFILE_HOME: &str = "/ctx/profile/opencode";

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
#[derive(Debug, Clone, Copy, Default)]
pub struct OpencodeEngine;

impl OpencodeEngine {
    /// Builds the opencode adapter.
    pub fn new() -> Self {
        Self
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
            env: opencode_env(&t.model, t.prologue.is_some()),
            cwd: Some("/workspace".to_owned()),
            stdin: Some(effective_prompt(t)),
            interactive: false,
            tty: false,
        }
    }

    fn parser(&self) -> Box<dyn TurnParser> {
        Box::new(OpencodeParser)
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

    fn reserved_env_keys(&self) -> Vec<String> {
        // The model and prologue arguments shape only values; the key
        // set is fixed.
        opencode_env("", false)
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
fn opencode_env(model: &str, prologue: bool) -> Vec<(String, String)> {
    let mut env = vec![
        ("HOME".to_owned(), PROFILE_HOME.to_owned()),
        (
            "OPENCODE_CONFIG_CONTENT".to_owned(),
            config_content(model, prologue),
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
/// never chose - and `instructions` naming the prologue file when the
/// session authored one.
fn config_content(model: &str, prologue: bool) -> String {
    let mut config = json!({
        "share": "disabled",
        "autoupdate": false,
        "small_model": model,
    });
    if prologue {
        config["instructions"] = json!([PROLOGUE_CONTAINER]);
    }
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

/// A placeholder for the `run --format json` stream normalizer; the
/// real parser lands with the stream-mapping task. Inert by
/// construction - it consumes nothing, harvests no session id, and
/// finishes with no turn end - and unreachable, the engine staying
/// unregistered until the real parser exists.
#[derive(Debug, Default)]
pub struct OpencodeParser;

impl TurnParser for OpencodeParser {
    fn feed_line(&mut self, _line: &str) -> Vec<Event> {
        Vec::new()
    }

    fn engine_session(&self) -> Option<String> {
        None
    }

    fn finish(self: Box<Self>) -> TurnOutcome {
        TurnOutcome::default()
    }
}
