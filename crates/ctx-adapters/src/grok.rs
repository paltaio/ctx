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

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;
use std::time::SystemTime;

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio_util::sync::CancellationToken;

use ctx_engine::{
    AccountInfo, AuthStatus, Engine, EngineError, EngineId, ExecSpec, HealthReport,
    LOGIN_CREDENTIAL_POLL, LOGIN_EXIT_GRACE, LOGIN_SILENCE_TIMEOUT, LoginCtx, LoginEnv, LoginFlow,
    LoginIoOutcome, LoginPromptDetail, LoginSink, ModelInfo, Profile, ProfileAuth, Sandbox,
    SessionFile, SilenceDeadline, TurnEnd, TurnOutcome, TurnParser, TurnSpec, TurnUsage, UsageInfo,
    credentials_fresh, credentials_mtime, degraded, failed, nonempty, oauth_status, proxy_env,
    read_credentials_json, remove_credentials_file, run_login_scaffold, unsupported, uuid_v4,
};
use ctx_sandbox::{ExecHandle, SandboxError, SandboxId};
use ctx_wire::kits::ResolvedKit;
use ctx_wire::wire::{
    AgentReasoning, AgentText, Event, Log, ToolFinished, ToolStarted, error_chain,
};

use crate::codex::{drain_lines, now_unix_secs, strip_ansi, verification_url};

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

/// The credential artifact a login writes into the profile.
const AUTH_FILE: &str = "auth.json";

/// The advisory lock the engine leaves beside the credential file;
/// logout removes it with the credentials.
const AUTH_LOCK_FILE: &str = "auth.json.lock";

/// The one host a login flow's device exchange dials: the disposable
/// login sandbox's whole egress allowlist. The verification URL is on
/// `accounts.x.ai`, opened by the human's browser, never by the CLI.
const AUTH_DOMAINS: [&str; 1] = ["auth.x.ai"];

/// The issuer prefix of the credential file's scope key
/// (`https://auth.x.ai::<client-id>`); the client id is opaque.
const SCOPE_ISSUER_PREFIX: &str = "https://auth.x.ai";

/// What the operator is told alongside the device-auth URL and code.
const DEVICE_INSTRUCTIONS: &str = "Open the link and confirm the code in the browser.";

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
/// The `[marketplace]` key is delivery machinery, not a setting: the
/// bootstrap rewrites any config that does not parse it as `true` by
/// temp-file rename, which would replace the delivery symlink, so
/// authoring it makes the bootstrap a no-op.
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

[marketplace]
default_skills_installs_purged = true
";

/// The context window of every catalog model, in tokens. Model strings
/// are engine-validated against the embedded catalog - a bad `-m`
/// fails the exec before any turn - so any model that runs a turn is a
/// catalog model at the catalog window.
const CONTEXT_WINDOW: u64 = 500_000;

/// The grok engine adapter.
#[derive(Debug, Clone, Default)]
pub struct GrokEngine {
    /// The wiring login flows run against; without it login is
    /// unsupported.
    login: Option<LoginEnv>,
}

impl GrokEngine {
    /// Builds the grok adapter.
    pub fn new() -> Self {
        Self::default()
    }

    /// Arms login flows with the core wiring they run against.
    #[must_use]
    pub fn with_login(mut self, env: LoginEnv) -> Self {
        self.login = Some(env);
        self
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
        Box::new(GrokParser::default())
    }

    fn turn_parser(&self, t: &TurnSpec) -> Box<dyn TurnParser> {
        // A resume knows its engine session from the spec, so the
        // parser starts with the id `end.sessionId` is cross-checked
        // against; a fresh turn's minted `-s` id reaches the parser
        // only through that `end` line.
        Box::new(GrokParser::new(t.engine_session.clone()))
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

    async fn login(&self, l: LoginCtx<'_>) -> Result<LoginFlow, EngineError> {
        if l.method != "device-auth" {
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
            .ensure("grok", &env.version, |line| {
                tracing::debug!(line, "login binary fetch");
            })
            .await
            .map_err(|e| failed(error_chain(&e)))?;
        let profile_dir = l.profile.dir.clone();
        let events = l.events;
        let cancel = l.cancel;
        // Nothing is ever typed back into a device-auth flow; the
        // caller's input feed is dropped unread.
        Ok(LoginFlow {
            task: Box::pin(async move {
                run_login_flow(&env, &binary_dir, &profile_dir, &events, &cancel).await
            }),
        })
    }

    async fn auth_status(&self, p: &Profile) -> Result<AuthStatus, EngineError> {
        let path = p.dir.join(AUTH_FILE);
        let Some(scopes) = read_credentials_json::<BTreeMap<String, ScopeEntry>>(&path).await?
        else {
            return Ok(AuthStatus::Unauthenticated);
        };
        let Some(entry) = scope_entry(scopes) else {
            return Ok(AuthStatus::Unauthenticated);
        };
        let lapsed = entry
            .expires_at
            .as_deref()
            .and_then(rfc3339_secs)
            .is_some_and(|exp| exp <= now_unix_secs());
        Ok(oauth_status(lapsed, entry.refresh_token.as_deref()))
    }

    async fn account(&self, p: &Profile) -> AccountInfo {
        let Ok(Some(scopes)) =
            read_credentials_json::<BTreeMap<String, ScopeEntry>>(&p.dir.join(AUTH_FILE)).await
        else {
            return AccountInfo::default();
        };
        // The email is the whole identity: `user_id` and `team_id` have
        // no `AccountInfo` field, and the file's `create_time` is the
        // current access token's issue instant, moved by every refresh,
        // never a login or subscription timestamp.
        AccountInfo {
            email: scope_entry(scopes).and_then(|entry| nonempty(entry.email)),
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
        remove_credentials_file(&p.dir.join(AUTH_FILE)).await?;
        remove_credentials_file(&p.dir.join(AUTH_LOCK_FILE)).await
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
    extend_lowercase_proxy(&mut env);
    env
}

/// The env a login exec gets: the home pair keeping the flow's writes
/// inside the profile mount, a dumb terminal, and the proxy bridge.
/// The turn env's pinned disable set stays off: it shapes the tool
/// schema and telemetry of a turn, and the login sandbox's allowlist
/// admits nothing beyond the auth host anyway.
fn grok_login_env() -> Vec<(String, String)> {
    let mut env = vec![
        ("HOME".to_owned(), PROFILE_HOME.to_owned()),
        ("GROK_HOME".to_owned(), PROFILE_HOME.to_owned()),
        ("TERM".to_owned(), "dumb".to_owned()),
    ];
    env.extend(proxy_env());
    extend_lowercase_proxy(&mut env);
    env
}

/// Duplicates the `HTTPS_PROXY`/`NO_PROXY` pair lowercase at the same
/// values; the engine's HTTP stack reads only the lowercase names.
fn extend_lowercase_proxy(env: &mut Vec<(String, String)>) {
    let lowercase: Vec<(String, String)> = env
        .iter()
        .filter(|(key, _)| key == "HTTPS_PROXY" || key == "NO_PROXY")
        .map(|(key, value)| (key.to_lowercase(), value.clone()))
        .collect();
    env.extend(lowercase);
}

/// Runs one login flow end to end on the shared scaffold: the
/// disposable sandbox is scoped to the xAI auth host and runs
/// `grok login --device-auth`.
#[doc(hidden)]
pub async fn run_login_flow(
    env: &LoginEnv,
    binary_dir: &Path,
    profile_dir: &Path,
    events: &LoginSink,
    cancel: &CancellationToken,
) -> Result<Option<String>, EngineError> {
    run_login_scaffold(
        env,
        "grok",
        PROFILE_HOME,
        &AUTH_DOMAINS,
        binary_dir,
        profile_dir,
        async |id| login_exec(env, id, profile_dir, events, cancel).await,
    )
    .await
}

/// Runs the login process and judges its end against a snapshot of the
/// credential artifact taken before the exec starts: a fresh artifact -
/// one that appeared or was rewritten since the snapshot - is success
/// on every path, regardless of how the process exits. Whether the CLI
/// self-terminates when the device code expires is unknown, so an exit
/// without a fresh artifact is judged by its code (0 with the artifact
/// present succeeds, anything else fails with the last output line as
/// detail). A process that lingers past [`LOGIN_EXIT_GRACE`] after the
/// artifact appears is killed and the flow succeeds on it. A process
/// silent past [`LOGIN_SILENCE_TIMEOUT`] before the prompt is out is
/// killed and the flow fails naming the timeout; once the prompt is
/// relayed the CLI polls silently while the flow waits on the human,
/// unbounded.
async fn login_exec(
    env: &LoginEnv,
    id: &SandboxId,
    profile_dir: &Path,
    events: &LoginSink,
    cancel: &CancellationToken,
) -> Result<Option<String>, EngineError> {
    let credentials = profile_dir.join(AUTH_FILE);
    let snapshot = credentials_mtime(&credentials).await;
    let spec = ExecSpec::Sandbox {
        argv: [BIN, "login", "--device-auth"].map(str::to_owned).to_vec(),
        env: grok_login_env(),
        cwd: None,
        stdin: None,
        interactive: false,
        tty: false,
    };
    let mut handle = env
        .driver
        .exec(id, &spec)
        .await
        .map_err(|e| failed(error_chain(&e)))?;
    let outcome = match drive_device_auth(handle.as_mut(), &credentials, snapshot, events, cancel)
        .await
        .map_err(|e| failed(error_chain(&e)))?
    {
        LoginIoEnd::Process(outcome) => outcome,
        LoginIoEnd::CredentialsSettled => {
            handle.kill().await;
            return Ok(None);
        }
        LoginIoEnd::SilenceTimeout => {
            handle.kill().await;
            if credentials_fresh(&credentials, snapshot).await {
                return Ok(None);
            }
            return Err(failed(format!(
                "grok login stalled: no engine output for {}s; the process was killed",
                LOGIN_SILENCE_TIMEOUT.as_secs()
            )));
        }
    };
    let Some(code) = outcome.exit else {
        handle.kill().await;
        return Err(failed("login cancelled"));
    };
    if credentials_fresh(&credentials, snapshot).await {
        return Ok(None);
    }
    let authenticated = tokio::fs::try_exists(&credentials).await.unwrap_or(false);
    if code == 0 && authenticated {
        return Ok(None);
    }
    let mut message = format!("grok login failed (exit {code})");
    if let Some(line) = outcome.last_line {
        let _ = write!(message, ": {line}");
    }
    Err(failed(message))
}

/// How the device-auth io loop ended: the process spoke for itself, the
/// exit grace lapsed after a fresh credential artifact, or the silence
/// deadline fired before the prompt was out.
enum LoginIoEnd {
    Process(LoginIoOutcome),
    CredentialsSettled,
    SilenceTimeout,
}

/// Drives the device-auth output stream: harvests the verification URL
/// and one-time code from the startup burst (ANSI-stripped - one dim
/// caution line arrives despite `TERM=dumb`), emits one prompt once
/// both are known, and ends at process EOF, cancellation, the exit
/// grace, or the silence deadline. Nothing is ever typed back. The
/// silence deadline covers only the run-up to the prompt: once the URL
/// and code are relayed the CLI polls silently for as long as the human
/// takes, so the wait is unbounded. From the prompt on, the loop polls
/// for a fresh credential artifact at `credentials` - one created or
/// rewritten since `snapshot` - on an interval whose ticks survive lost
/// select races. A fresh artifact arms a [`LOGIN_EXIT_GRACE`] window,
/// and a process still running when that lapses ends the loop as
/// [`LoginIoEnd::CredentialsSettled`].
async fn drive_device_auth(
    handle: &mut dyn ExecHandle,
    credentials: &Path,
    snapshot: Option<SystemTime>,
    events: &LoginSink,
    cancel: &CancellationToken,
) -> Result<LoginIoEnd, SandboxError> {
    let mut buf: Vec<u8> = Vec::new();
    let mut last_line = None;
    let mut url: Option<String> = None;
    let mut user_code: Option<String> = None;
    let mut prompted = false;
    let mut grace: Option<tokio::time::Instant> = None;
    let mut poll = tokio::time::interval(LOGIN_CREDENTIAL_POLL);
    poll.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let mut deadline = SilenceDeadline::start();
    loop {
        let chunk = tokio::select! {
            () = cancel.cancelled() => {
                return Ok(LoginIoEnd::Process(LoginIoOutcome {
                    exit: None,
                    last_line,
                }));
            }
            chunk = handle.next_chunk() => chunk?,
            _ = poll.tick(), if prompted && grace.is_none() => {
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
            () = deadline.expired(), if !prompted => {
                return Ok(LoginIoEnd::SilenceTimeout);
            }
        };
        let Some(chunk) = chunk else {
            let exit = handle.wait().await?;
            return Ok(LoginIoEnd::Process(LoginIoOutcome {
                exit: Some(exit),
                last_line,
            }));
        };
        deadline.reset();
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
                last_line = Some(line);
            }
        }
    }
}

/// The one-time code on one burst line: the first `XXXX-XXXX` token.
/// The verification URL carries the code only inside its query string,
/// which stays one long token, so only the code's own line matches.
fn device_code(line: &str) -> Option<String> {
    line.split_whitespace()
        .map(|token| token.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '-'))
        .find(|token| is_device_code(token))
        .map(str::to_owned)
}

/// Whether a token has the `XXXX-XXXX` device-code shape: uppercase
/// alphanumerics around one dash.
fn is_device_code(token: &str) -> bool {
    let bytes = token.as_bytes();
    bytes.len() == 9
        && bytes.iter().enumerate().all(|(i, b)| match i {
            4 => *b == b'-',
            _ => b.is_ascii_uppercase() || b.is_ascii_digit(),
        })
}

/// The credential fields of one `auth.json` scope entry, and nothing
/// else; the token values themselves are never deserialized beyond the
/// refresh token's presence test.
#[derive(Deserialize)]
struct ScopeEntry {
    /// The current access token's expiry, an RFC 3339 UTC instant.
    #[serde(default)]
    expires_at: Option<String>,
    /// Present when the token can be renewed in place; its value is
    /// never read, only tested for presence.
    #[serde(default)]
    refresh_token: Option<String>,
    /// The account email.
    #[serde(default)]
    email: Option<String>,
}

/// The file's single scope entry: the one whose key names the auth
/// issuer, falling back to the first entry when every key is opaque.
fn scope_entry(scopes: BTreeMap<String, ScopeEntry>) -> Option<ScopeEntry> {
    let mut fallback = None;
    for (key, entry) in scopes {
        if key.starts_with(SCOPE_ISSUER_PREFIX) {
            return Some(entry);
        }
        fallback.get_or_insert(entry);
    }
    fallback
}

/// Parses an RFC 3339 UTC `Z` instant with an optional fractional
/// part (`2027-01-02T03:04:05.123456789Z`) to unix seconds. The value
/// is engine-written, so the parse checks field ranges but trusts the
/// rest: the fraction is dropped unexamined and a calendar-impossible
/// day still converts. An unreadable expiry reads as not lapsed, like
/// an undecodable JWT claim in the codex file.
fn rfc3339_secs(value: &str) -> Option<i64> {
    let value = value.strip_suffix('Z')?;
    let (date, time) = value.split_once('T')?;
    let time = time.split_once('.').map_or(time, |(whole, _)| whole);
    let mut date_parts = date.split('-');
    let year: i64 = date_parts.next()?.parse().ok()?;
    let month: i64 = date_parts.next()?.parse().ok()?;
    let day: i64 = date_parts.next()?.parse().ok()?;
    let mut time_parts = time.split(':');
    let hour: i64 = time_parts.next()?.parse().ok()?;
    let minute: i64 = time_parts.next()?.parse().ok()?;
    let second: i64 = time_parts.next()?.parse().ok()?;
    if date_parts.next().is_some()
        || time_parts.next().is_some()
        || !(1..=12).contains(&month)
        || !(1..=31).contains(&day)
        || !(0..24).contains(&hour)
        || !(0..60).contains(&minute)
        || !(0..=60).contains(&second)
    {
        return None;
    }
    Some(days_from_civil(year, month, day) * 86_400 + hour * 3_600 + minute * 60 + second)
}

/// A proleptic Gregorian date to days since 1970-01-01 (Howard
/// Hinnant's `days_from_civil`).
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = year.div_euclid(400);
    let yoe = year - era * 400;
    let mp = if month > 2 { month - 3 } else { month + 9 };
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// The grok streaming-json normalizer; one per turn.
///
/// `text` and `thought` arrive as per-token chunks with no aggregate
/// line anywhere in the format, so the concatenated `data` is the
/// authoritative content: chunks stream as non-final `agent.text`
/// frames, and the line ending a run flushes the whole concatenation -
/// one final `agent.text`, one `agent.reasoning` per run. `thought` is
/// a summary channel; token counts never derive from it. Tool events
/// pair by `toolCallId`: `tool_call` (always `pending`) opens the pair
/// and the terminal `tool_call_update` (`completed`/`failed`) closes
/// it; the intermediate updates put nothing typed on the stream.
/// `available_commands` is a constant inventory and drops to a log
/// event; documented-but-uncaptured types degrade like any unknown
/// line. Usage settles from `end.usage` alone - cache buckets count
/// input-side, `reasoning_tokens` is a subset of `output_tokens` and
/// never an addend, `cost_usd` is `total_cost_usd` - while occupancy
/// is `input_tokens + cache_read_input_tokens` of the latest `usage`
/// line, a whole-conversation snapshot, latest wins. An `end` settles
/// the turn completed whatever its `stopReason`: `cancelled` is the
/// turn-allowance stop behind a bare `max_turns_reached` line or the
/// permission denial behind a terminal `failed` update carrying the
/// cancellation text, and any other value - or a `cancelled` with
/// neither discriminator preceding it - degrades to a log event. A
/// sole `error` event fails the turn; the `Not signed in.` wording is
/// a rejected credential, the shape a real 401 takes. A network fault
/// emits no error line at all, and a stream ending with neither `end`
/// nor `error` stays unclassified for the interrupt and engine-death
/// machinery. `sessionId` rides only `end` and is a consistency
/// cross-check against the id ctx minted: a mismatched `end` is
/// foreign - excluded from classification and settlement, degraded to
/// a log event, never adopted. A resume of an id the engine store
/// lacks fails stderr-only - empty stdout, exit 1, then the
/// remote-restore failure line - and the lost-session flag lands only
/// when that stripped line arrives on a stream with no owned stdout
/// events.
#[derive(Debug, Default)]
pub struct GrokParser {
    outcome: TurnOutcome,
    /// The current `thought` run's concatenated chunks.
    thought: String,
    /// The current `text` run's concatenated chunks.
    text: String,
    /// The latest `usage` line's occupancy snapshot.
    occupancy: Option<u64>,
    /// What the previous stdout line was, discriminating a following
    /// `cancelled` end.
    preceding: Preceding,
    /// Whether any stdout line arrived; a failed resume writes none.
    saw_stdout: bool,
    /// stderr carried the failed remote-restore line; `finish` folds
    /// it into `lost_session` only when stdout stayed empty.
    restore_failed_stderr: bool,
}

/// The stdout line classes that discriminate a `cancelled` end, read
/// from the immediately preceding line.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum Preceding {
    #[default]
    Other,
    /// A bare `max_turns_reached` line: the turn-allowance stop.
    MaxTurns,
    /// A terminal `failed` update carrying the cancellation text: the
    /// permission denial, visible as the tool's failed event.
    Denial,
}

/// The failed-resume stderr line's stable prefix: `-r` of an id the
/// engine store lacks exits 1 with empty stdout and this line after
/// two noise lines.
const RESTORE_FAILED_STDERR: &str = "Error: Failed to restore session from remote:";

/// The error-line prefix of a rejected credential; the engine maps a
/// 401 onto this wording, so it never means an unconfigured profile.
const NOT_SIGNED_IN: &str = "Not signed in.";

/// The terminal-update text of a permission denial.
const USER_CANCELLED: &str = "User cancelled the execution";

impl GrokParser {
    /// Builds the parser for one turn: a resume carries the engine
    /// session ctx stored, a fresh turn none.
    pub fn new(engine_session: Option<String>) -> Self {
        Self {
            outcome: TurnOutcome {
                engine_session,
                ..TurnOutcome::default()
            },
            ..Self::default()
        }
    }
}

impl TurnParser for GrokParser {
    fn feed_line(&mut self, line: &str) -> Vec<Event> {
        self.saw_stdout = true;
        let preceding = std::mem::take(&mut self.preceding);
        let Ok(Value::Object(record)) = serde_json::from_str::<Value>(line) else {
            let mut events = self.flush();
            events.push(degraded(line));
            return events;
        };
        match record.get("type").and_then(Value::as_str) {
            Some(kind @ ("thought" | "text")) => {
                let Some(data) = record.get("data").and_then(Value::as_str) else {
                    return vec![degraded(line)];
                };
                if kind == "thought" {
                    // A text run before this chunk belongs to the
                    // previous response; flush it whole.
                    let events = self.flush_text();
                    self.thought.push_str(data);
                    return events;
                }
                let mut events = self.flush_thought();
                self.text.push_str(data);
                if !data.is_empty() {
                    events.push(Event::AgentText(AgentText {
                        agent_id: String::new(),
                        text: data.to_owned(),
                        r#final: Some(false),
                    }));
                }
                events
            }
            Some("available_commands") => {
                let mut events = self.flush();
                let count = |key: &str| {
                    record
                        .get(key)
                        .and_then(Value::as_array)
                        .map_or(0, Vec::len)
                };
                events.push(Event::Log(Log {
                    level: "info".to_owned(),
                    message: format!(
                        "grok available_commands: {} tools, {} commands",
                        count("tools"),
                        count("commands")
                    ),
                }));
                events
            }
            Some("usage") => {
                let mut events = self.flush();
                match record.get("usage").and_then(Value::as_object) {
                    Some(usage) => {
                        let count = |key: &str| usage.get(key).and_then(Value::as_u64).unwrap_or(0);
                        // Caching moves tokens between the two
                        // counters, so their sum is the conversation
                        // snapshot; the `signature` sibling stays
                        // raw-log-only.
                        self.occupancy =
                            Some(count("input_tokens") + count("cache_read_input_tokens"));
                    }
                    None => events.push(degraded(line)),
                }
                events
            }
            Some("tool_call") => {
                let mut events = self.flush();
                match tool_call_event(&record) {
                    Some(event) => events.push(event),
                    None => events.push(degraded(line)),
                }
                events
            }
            Some("tool_call_update") => {
                let mut events = self.flush();
                events.extend(self.on_tool_update(&record, line));
                events
            }
            Some("max_turns_reached") => {
                let events = self.flush();
                self.preceding = Preceding::MaxTurns;
                events
            }
            Some("end") => {
                let mut events = self.flush();
                events.extend(self.on_end(&record, line, preceding));
                events
            }
            Some("error") => {
                let mut events = self.flush();
                events.extend(self.on_error(&record));
                events
            }
            _ => {
                let mut events = self.flush();
                events.push(degraded(line));
                events
            }
        }
    }

    fn feed_stderr_line(&mut self, line: &str) -> Vec<Event> {
        // stderr is empty on every clean run; what arrives is
        // ANSI-stripped (possible despite TERM=dumb) and surfaces
        // whole - failures carry an `Error: ` mirror of the stdout
        // error, and no known-benign suppression list exists.
        let stripped = strip_ansi(line);
        let line = stripped.trim();
        if line.is_empty() {
            return Vec::new();
        }
        if line.starts_with(RESTORE_FAILED_STDERR) {
            self.restore_failed_stderr = true;
        }
        vec![Event::Log(Log {
            level: "warn".to_owned(),
            message: format!("grok stderr: {line}"),
        })]
    }

    fn engine_session(&self) -> Option<String> {
        self.outcome.engine_session.clone()
    }

    fn occupancy(&self) -> Option<u64> {
        self.occupancy
    }

    fn finish(self: Box<Self>) -> TurnOutcome {
        // A run truncated mid-chunk leaves its buffers unflushed; the
        // turn is interrupted and the raw log keeps the partial data.
        let mut outcome = self.outcome;
        outcome.lost_session = self.restore_failed_stderr && !self.saw_stdout;
        outcome
    }
}

impl GrokParser {
    /// Flushes a finished `thought` run as one whole reasoning summary.
    fn flush_thought(&mut self) -> Vec<Event> {
        if self.thought.is_empty() {
            return Vec::new();
        }
        let summary = std::mem::take(&mut self.thought);
        vec![Event::AgentReasoning(AgentReasoning {
            agent_id: String::new(),
            summary,
        })]
    }

    /// Flushes a finished `text` run as one final frame carrying the
    /// whole concatenation, the run's authoritative text.
    fn flush_text(&mut self) -> Vec<Event> {
        if self.text.is_empty() {
            return Vec::new();
        }
        let text = std::mem::take(&mut self.text);
        self.outcome.final_text = Some(text.clone());
        vec![Event::AgentText(AgentText {
            agent_id: String::new(),
            text,
            r#final: Some(true),
        })]
    }

    /// Flushes both delta runs; any non-delta line ends them.
    fn flush(&mut self) -> Vec<Event> {
        let mut events = self.flush_thought();
        events.extend(self.flush_text());
        events
    }

    /// Closes a tool pair on the terminal update; the `status: null`
    /// description line and `in_progress` partial output put nothing
    /// typed on the stream.
    fn on_tool_update(&mut self, record: &Map<String, Value>, line: &str) -> Vec<Event> {
        let Some(call_id) = record
            .get("toolCallId")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
        else {
            return vec![degraded(line)];
        };
        match record.get("status").and_then(Value::as_str) {
            Some("completed") => vec![Event::ToolFinished(ToolFinished {
                call_id: call_id.to_owned(),
                ok: true,
                result: Some(json!({
                    "content": record.get("content").cloned().unwrap_or(Value::Null),
                    "raw_output": record.get("rawOutput").cloned().unwrap_or(Value::Null),
                })),
                error: None,
            })],
            Some("failed") => {
                let text = content_text(record.get("content"));
                if text.contains(USER_CANCELLED) {
                    self.preceding = Preceding::Denial;
                }
                vec![Event::ToolFinished(ToolFinished {
                    call_id: call_id.to_owned(),
                    ok: false,
                    result: None,
                    error: Some(if text.is_empty() {
                        "tool call failed".to_owned()
                    } else {
                        text
                    }),
                })]
            }
            None | Some("in_progress") => Vec::new(),
            Some(_) => vec![degraded(line)],
        }
    }

    /// Settles the turn from an `end` line: the session cross-check,
    /// the usage fold, and the completed classification with its
    /// unmatched-`stopReason` degradation.
    fn on_end(
        &mut self,
        record: &Map<String, Value>,
        line: &str,
        preceding: Preceding,
    ) -> Vec<Event> {
        let session = record
            .get("sessionId")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty());
        match (self.outcome.engine_session.as_deref(), session) {
            (Some(known), Some(id)) if known != id => {
                // A mismatched id would settle a foreign conversation;
                // the line is excluded and the known id stands.
                return vec![Event::Log(Log {
                    level: "warn".to_owned(),
                    message: format!("foreign-session engine output: {line}"),
                })];
            }
            (None, Some(id)) => self.outcome.engine_session = Some(id.to_owned()),
            _ => {}
        }
        let usage = record.get("usage").and_then(Value::as_object);
        let cost_usd = record.get("total_cost_usd").and_then(Value::as_f64);
        let mut events = Vec::new();
        if usage.is_none() && cost_usd.is_none() {
            // Neither field carries a settlement; the line degrades
            // instead of folding a fabricated zero usage.
            events.push(degraded(line));
        } else {
            let count = |key: &str| {
                usage
                    .and_then(|u| u.get(key))
                    .and_then(Value::as_u64)
                    .unwrap_or(0)
            };
            self.outcome.usage = Some(TurnUsage {
                input_tokens: count("input_tokens")
                    + count("cache_read_input_tokens")
                    + count("cache_creation_input_tokens"),
                output_tokens: count("output_tokens"),
                cost_usd,
            });
        }
        // Every arm classifies completed - the engine settled the turn
        // with a full `end` and its usage. `end_turn` and a
        // discriminated `cancelled` match; anything else surfaces its
        // value as a log event.
        self.outcome.end = Some(TurnEnd::Completed);
        let reason = record
            .get("stopReason")
            .and_then(Value::as_str)
            .unwrap_or("");
        if reason == "end_turn" || (reason == "cancelled" && preceding != Preceding::Other) {
            return events;
        }
        events.push(Event::Log(Log {
            level: "warn".to_owned(),
            message: format!("grok end: unmatched stopReason {reason:?} classified completed"),
        }));
        events
    }

    /// Fails the turn on an engine-reported `error` line; the
    /// `Not signed in.` wording names the rejected credential.
    fn on_error(&mut self, record: &Map<String, Value>) -> Vec<Event> {
        self.outcome.end = Some(TurnEnd::Failed);
        let message = record.get("message").and_then(Value::as_str).unwrap_or("");
        let label = if message.starts_with(NOT_SIGNED_IN) {
            "grok turn failed (credential rejected)"
        } else {
            "grok turn failed"
        };
        vec![Event::Log(Log {
            level: "error".to_owned(),
            message: format!("{label}: {message}"),
        })]
    }
}

/// The `tool.started` a `tool_call` line opens its pair with; `None`
/// for a line outside the captured shape. `rawInput` rides as the args
/// verbatim - its `file_path` is absolute on `write` and
/// `search_replace`, the lock-observer field; `locations[]` is empty
/// on this line and never read.
fn tool_call_event(record: &Map<String, Value>) -> Option<Event> {
    let call_id = record
        .get("toolCallId")
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())?;
    let name = record.get("toolName").and_then(Value::as_str)?;
    Some(Event::ToolStarted(ToolStarted {
        agent_id: String::new(),
        call_id: call_id.to_owned(),
        tool: normalize_tool(name),
        args: record.get("rawInput").cloned().unwrap_or(Value::Null),
    }))
}

/// The human-readable text of an update's `content` items: the
/// `content`-typed entries' inner text, concatenated. Diff items carry
/// paths and text pairs, not message text.
fn content_text(content: Option<&Value>) -> String {
    let mut out = String::new();
    for item in content.and_then(Value::as_array).into_iter().flatten() {
        if let Some(text) = item
            .get("content")
            .and_then(|c| c.get("text"))
            .and_then(Value::as_str)
        {
            out.push_str(text);
        }
    }
    out
}

/// Maps grok's tool names onto the normalized vocabulary; other names
/// pass through verbatim, `write` included.
fn normalize_tool(name: &str) -> String {
    match name {
        "run_terminal_command" => "bash".to_owned(),
        "search_replace" => "edit".to_owned(),
        other => other.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use ctx_engine::error_message;

    use super::*;
    use crate::login_rig::{OneExecDriver, ScriptedLoginExec, login_channels, test_login_env};

    /// The captured startup burst: the indented verification URL, the
    /// confirm line with the code indented on its own line, and the
    /// dim caution line that arrives despite `TERM=dumb`.
    const TEST_BURST: &str = "Sign in to Grok\n\
        \x20 https://accounts.x.ai/oauth2/device?user_code=ABCD-1234\n\
        Confirm this code in your browser:\n\
        \x20 ABCD-1234\n\
        \u{1b}[2mThis code expires shortly.\u{1b}[0m\n";

    #[tokio::test(start_paused = true)]
    async fn the_prompted_wait_outlives_the_silence_timeout_and_settles() {
        let killed = Arc::new(AtomicBool::new(false));
        let handle = ScriptedLoginExec {
            chunks: VecDeque::from([(Duration::ZERO, TEST_BURST)]),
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

        let flow = login_exec(&env, &sandbox, profile.path(), &ch.sink, &ch.cancel);
        let feeder = async {
            let prompt = ch.prompts.recv().await.expect("a prompt");
            assert_eq!(
                prompt.url.as_deref(),
                Some("https://accounts.x.ai/oauth2/device?user_code=ABCD-1234")
            );
            assert_eq!(prompt.user_code.as_deref(), Some("ABCD-1234"));
            // The human takes far longer than the silence window; the
            // prompted wait must survive it untouched.
            tokio::time::sleep(5 * LOGIN_SILENCE_TIMEOUT).await;
            tokio::fs::write(profile.path().join(AUTH_FILE), "{}")
                .await
                .expect("the credentials should write");
        };
        let (result, ()) = tokio::join!(flow, feeder);

        assert!(result.expect("the settled login should succeed").is_none());
        assert!(killed.load(Ordering::SeqCst), "the process was not killed");
        assert!(started.elapsed() >= 5 * LOGIN_SILENCE_TIMEOUT + LOGIN_EXIT_GRACE);
    }

    #[tokio::test(start_paused = true)]
    async fn a_burst_without_anchors_times_out_and_kills_the_process() {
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
        let ch = login_channels();
        let sandbox = SandboxId::new("sb1");
        let started = tokio::time::Instant::now();

        let result = login_exec(&env, &sandbox, profile.path(), &ch.sink, &ch.cancel).await;

        let message = error_message(&result.expect_err("the promptless silence should fail"));
        assert!(message.contains("120s"), "{message}");
        assert!(message.contains("killed"), "{message}");
        assert!(killed.load(Ordering::SeqCst), "the process was not killed");
        assert!(started.elapsed() >= LOGIN_SILENCE_TIMEOUT);
    }

    #[tokio::test(start_paused = true)]
    async fn an_exit_without_the_artifact_fails_even_at_exit_zero() {
        let killed = Arc::new(AtomicBool::new(false));
        let handle = ScriptedLoginExec {
            chunks: VecDeque::from([(Duration::ZERO, TEST_BURST)]),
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

        let flow = login_exec(&env, &sandbox, profile.path(), &ch.sink, &ch.cancel);
        let feeder = async {
            let prompt = ch.prompts.recv().await.expect("a prompt");
            assert!(prompt.url.is_some());
        };
        let (result, ()) = tokio::join!(flow, feeder);

        let message = error_message(&result.expect_err("the artifact-less exit should fail"));
        assert!(message.contains("exit 0"), "{message}");
        assert!(
            message.contains("This code expires shortly."),
            "the detail should carry the last stripped line: {message}"
        );
        assert!(!message.contains('\u{1b}'), "ANSI leaked: {message}");
        assert!(!killed.load(Ordering::SeqCst), "the process was killed");
    }

    #[test]
    fn device_codes_match_the_four_four_shape() {
        assert!(is_device_code("ABCD-1234"));
        assert!(is_device_code("A1B2-C3D4"));
        assert!(!is_device_code("abcd-1234"));
        assert!(!is_device_code("ABCD-12345"));
        assert!(!is_device_code("ABCD1234"));
        assert!(!is_device_code("ABC-D1234"));
        assert_eq!(device_code("  ABCD-1234"), Some("ABCD-1234".to_owned()));
        assert_eq!(
            device_code("  https://accounts.x.ai/oauth2/device?user_code=ABCD-1234"),
            None,
            "the URL's query token must not stand in for the code line"
        );
    }

    #[test]
    fn rfc3339_secs_reads_z_instants_and_rejects_the_rest() {
        assert_eq!(rfc3339_secs("1970-01-01T00:00:00Z"), Some(0));
        assert_eq!(rfc3339_secs("1970-01-01T00:00:00.999999999Z"), Some(0));
        assert_eq!(rfc3339_secs("2026-08-19T00:00:01Z"), Some(1_787_097_601));
        for wrong in [
            "2026-08-19T00:00:01",
            "2026-08-19 00:00:01Z",
            "2026-08-19T00:00:01+00:00",
            "not a date",
            "",
        ] {
            assert_eq!(rfc3339_secs(wrong), None, "{wrong:?} should not parse");
        }
        // Round trip against the standing formatter.
        let now = now_unix_secs();
        assert_eq!(rfc3339_secs(&ctx_engine::rfc3339_utc(now)), Some(now));
    }
}
