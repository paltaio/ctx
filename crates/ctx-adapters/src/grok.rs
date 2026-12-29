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
//!
//! Watched turns run the ACP drive instead: `grok agent stdio`,
//! spawned per turn and driven inside the parser (see
//! [`GrokAcpParser`]), with the native subagent tool left enabled. The
//! agent subcommand rejects `--rules` and `--disable-web-search`, so a
//! watched turn's rules value rides `session/new._meta.rules` and
//! `config.toml` disables `web_search`. A watched turn whose composed prompt
//! exceeds the inline boundary, whose prompt carries an engine-switch
//! carry replay, or that resumes a stored session, demotes to the exec
//! path ([`effective_watched`], the one predicate every watched seam
//! branches on).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;
use std::path::Path;
use std::time::{Duration, SystemTime};

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

use ctx_engine::{
    AccountInfo, AuthStatus, Compaction, Engine, EngineError, EngineId, ExecSpec, HealthReport,
    LOGIN_CREDENTIAL_POLL, LOGIN_EXIT_GRACE, LOGIN_SILENCE_TIMEOUT, LoginCtx, LoginEnv, LoginFlow,
    LoginIoOutcome, LoginPromptDetail, LoginSink, ModelInfo, NativeEnd, NativeOp, NativeQuestion,
    OverloadSignal, Profile, ProfileAuth, RateLimitSignal, Sandbox, SessionFile, ShadowEntry,
    SilenceDeadline, SteerAdvert, SteerClass, StopCause, TurnEnd, TurnOutcome, TurnParser,
    TurnSpec, TurnUsage, UNRECOGNIZED_OUTPUT, UsageInfo, credentials_fresh, credentials_mtime,
    degraded, failed, nonempty, oauth_status, proxy_env, read_credentials_json,
    remove_credentials_file, run_login_scaffold, unsupported, uuid_v4,
};
use ctx_image::cache::GROK_PIN;
use ctx_sandbox::{ExecHandle, SandboxError, SandboxId};
use ctx_wire::kits::ResolvedKit;
use ctx_wire::wire::{
    AgentText, Event, Log, QuestionOption, QuestionSpec, TaskPhase, TaskUpdate, TaskUsage,
    error_chain,
};

use crate::acp::{self, CommandEnd, DeltaRuns, Inbound, ToolUpdate};
use crate::codex_text;
use crate::helpers::{
    Reply, drain_lines, frame, model_stop, now_unix_secs, rfc3339_secs, set_stop, strip_ansi,
    verification_url,
};

pub const ENGINE_ID: &str = "grok";

/// The grok CLI's fixed path inside the sandbox: the pinned version's
/// cache directory mounts read-only at `/ctx/engine-bin/grok`.
const BIN: &str = "/ctx/engine-bin/grok/grok";

/// The profile mount, grok's home: `GROK_HOME` makes the mount itself
/// the home with no `.grok` level, and `HOME` at the same path keeps
/// the compat reads inside the profile.
const PROFILE_HOME: &str = "/ctx/profile/grok";

/// Everything grok writes under its home besides the profile-owned
/// artifacts (`agent_id`, `auth.json` and its `.lock`,
/// `.metadata_version`, `.config-init.lock`, `managed_config.lock`,
/// `installed-plugins/registry.lock`, `README.md`, `docs/`,
/// `models_cache.json`, `version.json`, `bundled/`).
///
/// The session search index (`sessions/session_search.sqlite`) rides
/// the `sessions` dir symlink; sqlite creates its `-wal`/`-shm`
/// sidecars next to the resolved file. The two `grove` dirs hold
/// `pin_gc_orphans.json`, rewritten on every new session by temp-file
/// rename, which would replace a file symlink with a real file, so
/// the dirs carry the entries. Every target must exist before the
/// engine runs: grok follows a dangling symlink into nothing silently,
/// losing state with no error.
const SHADOW: &[ShadowEntry] = &[
    ShadowEntry::dir("sessions"),
    ShadowEntry::dir("logs"),
    ShadowEntry::dir("memtrace"),
    ShadowEntry::dir("worktrees"),
    ShadowEntry::dir("memory"),
    ShadowEntry::dir("trace-exports"),
    ShadowEntry::dir("crash"),
    ShadowEntry::dir("debug"),
    ShadowEntry::dir("grove"),
    ShadowEntry::dir(".local/share/grove"),
    ShadowEntry::file("config.toml"),
    ShadowEntry::file("worktrees.db"),
];

/// The session engine-state dir's in-container mount, where the
/// per-turn prompt file lands.
const ENGINE_STATE_MOUNT: &str = "/ctx/engine/grok";

/// The credential artifact a login writes into the profile.
const AUTH_FILE: &str = "auth.json";

/// The advisory lock the engine leaves beside the credential file;
/// logout removes it with the credentials.
const AUTH_LOCK_FILE: &str = "auth.json.lock";

/// The commit lock the engine leaves beside the credential file during
/// token refresh; logout removes it with the credentials.
const AUTH_COMMIT_LOCK_FILE: &str = "auth.json.commit.lock";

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
/// native subagent, workflow, and goal features disabled, feedback and
/// telemetry off, the post-turn summary request off, retries capped so
/// overload backoff hands back quickly, and a dumb terminal.
const PINNED_ENV: [(&str, &str); 9] = [
    ("GROK_SUBAGENTS", "0"),
    ("GROK_WORKFLOWS", "0"),
    ("GROK_GOAL", "0"),
    ("GROK_FEEDBACK_ENABLED", "0"),
    ("GROK_TELEMETRY_ENABLED", "0"),
    ("GROK_TELEMETRY_TRACE_UPLOAD", "0"),
    ("GROK_TURN_SUMMARY", "0"),
    ("GROK_MAX_RETRIES", "4"),
    ("TERM", "dumb"),
];

/// Reserved beyond the keys the exec env itself sets: the auth and
/// config overlays, the engine's own sandbox and its mode, the
/// base-URL redirects outside the declared seam, the title-refresh,
/// exit-timeout, retry-deadline, prompt-ack-timeout, and host-backend
/// levers, the prompt-intake blackhole, the log-file redirect, and
/// `RUST_LOG`, whose debug output breaks the empty-stderr contract.
/// `XAI_API_KEY` stays unreserved - it is the auth surface env-kind
/// profiles exist to set.
const RESERVED_ENV_EXTRA: [&str; 19] = [
    "GROK_AUTH",
    "GROK_AUTH_PATH",
    "GROK_AUTH_EARLY_INVALIDATION_SECS",
    "GROK_CONFIG",
    "GROK_CONFIG_PATH",
    "GROK_SANDBOX",
    "GROK_SANDBOX_MODE",
    "GROK_CLI_CHAT_PROXY_BASE_URL",
    "GROK_MODELS_BASE_URL",
    "GROK_MODELS_LIST_URL",
    "GROK_TITLE_REFRESH",
    "GROK_LOG_FILE",
    "GROK_EXIT_TIMEOUT_SECS",
    "GROK_HEADLESS_RETRY_DEADLINE_SECS",
    "GROK_PROMPT_ACK_TIMEOUT_SECS",
    "GROK_AGENT_HOST_BACKEND",
    "GROK_SHARED_DAEMON",
    "GROK_TEST_PROMPT_BLACKHOLE",
    "RUST_LOG",
];

/// The session-owned `config.toml`: web search off, autoupdate and the
/// startup catalog prefetch off, the session summary pinned to
/// `grok-4.5`, and the `.claude/` and `.cursor/` workspace compat
/// trees off - the engine's only off switches; `CLAUDE.md`,
/// `AGENTS.md`, and `.grok/rules/` stay user surfaces read by design.
/// The `[marketplace]` key is delivery machinery, not a setting: the
/// bootstrap rewrites any config that does not parse it as `true` by
/// temp-file rename, which would replace the delivery symlink, so
/// authoring it makes the bootstrap a no-op.
const CONFIG_TOML: &str = "\
disable_web_search = true

[cli]
auto_update = false

[models]
session_summary = \"grok-4.5\"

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

/// Runs inside the sandbox on a resumed exec turn with `--rules`:
/// validates the stored `system_prompt.txt` (regular file, not a
/// symlink, at most 1 MiB, contains `<human_rules>`), extracts the
/// prefix before `<human_rules>` into a freshly created non-symlink
/// per-agent file under `/tmp`, and `exec`s grok with
/// `--system-prompt-file` so current `--rules` re-bind. On any check
/// failure, emits a single marker line on stderr and `exec`s grok with
/// `--rules` alone. Dynamic paths and arguments travel exclusively
/// through positional parameters `$1`, `$2`, `$3`, and `"$@"`.
const RESUME_PROLOGUE_SCRIPT: &str = "\
src=$1
tmp=$2
bin=$3
shift 3
reason=
if [ -L \"$src\" ]; then
  reason='system_prompt.txt is a symlink'
elif [ ! -f \"$src\" ]; then
  reason='system_prompt.txt is missing or not a regular file'
else
  size=$(stat -c %s -- \"$src\" 2>/dev/null) || size=
  case \"$size\" in
    ''|*[!0-9]*) reason='system_prompt.txt size could not be read' ;;
    *)
      if [ \"$size\" -gt 1048576 ]; then
        reason='system_prompt.txt exceeds 1048576 bytes'
      fi
      ;;
  esac
fi
if [ -z \"$reason\" ]; then
  rm -f -- \"$tmp\"
  if ( set -C; awk 'BEGIN{f=0}{i=index($0,\"<human_rules>\");if(i>0){if(i>1)printf \"%s\",substr($0,1,i-1);f=1;exit 0}print}END{if(!f)exit 1}' < \"$src\" > \"$tmp\" ) 2>/dev/null; then
    exec \"$bin\" --system-prompt-file \"$tmp\" \"$@\"
  fi
  rm -f -- \"$tmp\"
  reason='system_prompt.txt lacks <human_rules>'
fi
printf 'ctx:grok-base-prompt: %s\\n' \"$reason\" >&2
exec \"$bin\" \"$@\"
";

/// Goes ahead of [`RESUME_PROLOGUE_SCRIPT`] on a resume without an effort.
/// A session keeps the effort of its last turn in the `summary.json` beside
/// `system_prompt.txt`, and no flag value stands for the model's default. A
/// quote inside a JSON string is escaped, so only the key itself matches.
const CLEAR_EFFORT_SCRIPT: &str = "\
sed -i 's/\"reasoning_effort\": *\"[^\"]*\"/\"reasoning_effort\": null/' \"${1%/*}/summary.json\" 2>/dev/null
";

/// Stderr marker emitted by [`RESUME_PROLOGUE_SCRIPT`] when falling
/// back to `--rules` alone.
const BASE_PROMPT_STDERR_PREFIX: &str = "ctx:grok-base-prompt: ";

/// The largest composed `session/prompt` text block a watched turn
/// carries inline, in UTF-8 bytes. Above it grok spills the prompt to
/// a session-dir file and hands the model a truncated pointer message
/// instead, so bigger turns demote to the exec path; a block of
/// exactly this size stays watched.
const ACP_PROMPT_MAX_BYTES: usize = 96 * 1024;

/// Grace window for a promised wake turn or acknowledged idle steer
/// that never starts before settling.
const WAKE_GRACE: Duration = Duration::from_secs(1);

/// Wait window after an answer when only model-backgrounded commands
/// (`background_reason == "requested"`) remain running.
const BG_REQUESTED_WAIT: Duration = Duration::from_secs(5);

/// Wait window after an answer when engine-backgrounded or unknown
/// commands remain running.
const BG_TIMEOUT_WAIT: Duration = Duration::from_mins(10);

/// Maximum wait for `turn_completed` (`cancelled`) after `session/cancel`
/// interrupts an active wake or interject-fallback turn.
const CANCEL_WAIT: Duration = Duration::from_secs(2);

/// The ACP drive's own request ids. Incoming frames classify by
/// direction, never id - the engine's request counter starts at 0 and
/// collides with client-chosen ids - so these only need to be distinct
/// from each other.
const INIT_ID: u64 = 1;
const SESSION_REQ_ID: u64 = 2;
const PROMPT_REQ_ID: u64 = 4;

/// `_x.ai/interject` requests carrying a ladder step ride
/// `STEER_ID_BASE + step`, so an ack maps back to the step it queued.
const STEER_ID_BASE: u64 = 100;

/// `_x.ai/interject` requests carrying injected text ride
/// `INJECT_ID_BASE + n`; their acks carry no bookkeeping.
const INJECT_ID_BASE: u64 = 1_000_000;

/// Drive notification methods that carry engine-side status only:
/// session setup phases, the session list, MCP startup, the client
/// settings push, and the announcement feed.
const CHATTER_METHODS: [&str; 6] = [
    "_x.ai/session/setup",
    "_x.ai/sessions/changed",
    "_x.ai/mcp_initialized",
    "_x.ai/mcp/servers_updated",
    "_x.ai/settings/update",
    "_x.ai/announcements/update",
];

/// Session update kinds that carry engine-side status only: the config
/// option menu, and the session title and summary lines.
const CHATTER_UPDATES: [&str; 4] = [
    "config_option_update",
    "session_info_update",
    "session_summary_generated",
    "last_turn_summary",
];

/// The client-facing toolset of a fresh `grok agent stdio` session
/// under the drive's env and `config.toml`, which leaves
/// `GROK_SUBAGENTS` unset and disables `send_feedback` and
/// `web_search`. The drive checks
/// `available_commands_update._meta.tools` against it, log-only.
const WATCHED_TOOLSET: [&str; 24] = [
    "run_terminal_command",
    "read_file",
    "search_replace",
    "list_dir",
    "grep",
    "kill_command_or_subagent",
    "todo_write",
    "get_command_or_subagent_output",
    "spawn_subagent",
    "scheduler_create",
    "scheduler_delete",
    "scheduler_list",
    "monitor",
    "search_tool",
    "use_tool",
    "update_goal",
    "enter_plan_mode",
    "exit_plan_mode",
    "ask_user_question",
    "image_gen",
    "image_edit",
    "image_to_video",
    "reference_to_video",
    "write",
];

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

    /// The built-in pin itself: the argv, the authored config, and the
    /// stream contract fit that version and no older one.
    fn min_version(&self) -> Option<&'static str> {
        Some(GROK_PIN)
    }

    fn steer_advert(&self) -> SteerAdvert {
        // Steers of the main agent ride `_x.ai/interject` on the ACP
        // drive and join the running turn at its next model call. A
        // child-session interject is unprobed, so native steer stays
        // off and native text is handed to the parent to relay.
        SteerAdvert {
            main: Some(SteerClass::Injected),
            native: None,
        }
    }

    fn turn_steer(&self, t: &TurnSpec) -> SteerAdvert {
        // The interject channel exists only on the ACP drive; a
        // demoted or exec turn has no mid-turn channel, so its steers
        // degrade to the send queue.
        if effective_watched(t) {
            self.steer_advert()
        } else {
            SteerAdvert::default()
        }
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
        if effective_watched(t) {
            return agent_command(t);
        }
        let mut argv = vec![BIN.to_owned(), "--prompt-file".to_owned()];
        argv.push(format!("{ENGINE_STATE_MOUNT}/{}", prompt_file_name(t)));
        argv.extend(
            [
                "--output-format",
                "streaming-json",
                "--always-approve",
                "--verbatim",
                "--disable-web-search",
                "--no-wait-for-background",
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
        let rules = rules_value(t);
        if let Some(rules) = &rules {
            argv.push("--rules".to_owned());
            argv.push(rules.clone());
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
        let argv = if let (Some(session), Some(_)) = (&t.engine_session, &rules) {
            let src =
                format!("{ENGINE_STATE_MOUNT}/sessions/%2Fworkspace/{session}/system_prompt.txt");
            let tmp = format!("/tmp/ctx-grok-base-{}.txt", t.agent);
            let clear = if t.effort.is_none() {
                CLEAR_EFFORT_SCRIPT
            } else {
                ""
            };
            let mut wrapped = vec![
                "sh".to_owned(),
                "-c".to_owned(),
                format!("{clear}{RESUME_PROLOGUE_SCRIPT}"),
                "_".to_owned(),
                src,
                tmp,
            ];
            wrapped.extend(argv);
            wrapped
        } else {
            argv
        };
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
    /// `system_prompt_extra` never enters it; it rides `--rules`. A
    /// watched turn's prompt rides `session/prompt` and needs no file.
    fn turn_files(&self, t: &TurnSpec) -> Vec<SessionFile> {
        if effective_watched(t) {
            return Vec::new();
        }
        vec![SessionFile {
            name: prompt_file_name(t),
            content: composed_prompt(t).to_owned(),
        }]
    }

    fn parser(&self) -> Box<dyn TurnParser> {
        Box::new(GrokParser::default())
    }

    fn turn_parser(&self, t: &TurnSpec) -> Box<dyn TurnParser> {
        if effective_watched(t) {
            return Box::new(GrokAcpParser::new(t));
        }
        // A resume knows its engine session from the spec, so the
        // parser starts with the id `end.sessionId` is cross-checked
        // against; a fresh turn's minted `-s` id reaches the parser
        // only through that `end` line.
        Box::new(GrokParser::new(t.engine_session.clone()))
    }

    fn shadow_entries(&self) -> &'static [ShadowEntry] {
        SHADOW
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

    fn guard_verified(&self) -> bool {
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
        remove_credentials_file(&p.dir.join(AUTH_LOCK_FILE)).await?;
        remove_credentials_file(&p.dir.join(AUTH_COMMIT_LOCK_FILE)).await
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

/// The turn's composed prompt text block: the bytes the exec path
/// writes to the prompt file and the drive sends in `session/prompt`.
/// Every prompt-side composition lands here alone, so the demotion
/// predicate measures exactly what the wire carries.
fn composed_prompt(t: &TurnSpec) -> &str {
    &t.prompt
}

/// The one predicate every watched seam branches on: a turn runs the
/// ACP drive only when it is watched, carries no engine-switch carry
/// replay (the carry contract binds to the byte-exact exec channel),
/// its composed text block fits the inline boundary, and it starts a
/// fresh engine session. Every session turn composes the harness
/// prologue, and rules bind at `session/new` alone - `session/load`
/// accepts a `_meta.rules` value and silently ignores it - so every
/// resume runs the exec path, where `--rules` re-delivers
/// the current value on every exec. A demoted turn is an ordinary exec
/// turn, prompt file, exec env, and exec parser included.
fn effective_watched(t: &TurnSpec) -> bool {
    t.watched
        && t.carry.is_none()
        && composed_prompt(t).len() <= ACP_PROMPT_MAX_BYTES
        && t.engine_session.is_none()
}

/// The watched-turn exec: `grok agent stdio` with the pins on the
/// agent flags, the `initialize` request on stdin, and stdin held open
/// for the drive, which sends the session request once the
/// `initialize` response lands ([`session_request`]). The model and
/// effort ride the argv as the one authoritative channel;
/// `session/new._meta` never carries them. The process does not exit
/// at turn end on its own; the turn task shuts it down by closing
/// stdin once the parser reports the turn over.
fn agent_command(t: &TurnSpec) -> ExecSpec {
    let init = frame(
        Some(INIT_ID),
        "initialize",
        Some(json!({"protocolVersion": 1, "clientCapabilities": {}})),
    );
    let mut argv = vec![
        BIN.to_owned(),
        "--deny".to_owned(),
        "scheduler_create".to_owned(),
        "--deny".to_owned(),
        "update_goal".to_owned(),
        "agent".to_owned(),
        "--always-approve".to_owned(),
        "-m".to_owned(),
        t.model.clone(),
    ];
    if let Some(effort) = &t.effort {
        argv.push("--effort".to_owned());
        argv.push(effort.clone());
    }
    argv.push("stdio".to_owned());
    ExecSpec::Sandbox {
        argv,
        env: grok_agent_env(),
        cwd: Some("/workspace".to_owned()),
        stdin: Some(format!("{init}\n")),
        interactive: true,
        tty: false,
    }
}

/// The turn's session request: `session/new` whose `_meta` carries
/// exactly the keys the engine binds - `yoloMode`, and `rules` with the
/// same composed value the exec path passes to `--rules`, omitted when
/// there is none. The drive writes it only after the `initialize`
/// response: under the API-key kind the engine binds its auth method
/// while answering `initialize`, and a session request it reads before
/// that response is refused as unauthenticated.
fn session_request(t: &TurnSpec) -> String {
    let mut meta = Map::new();
    meta.insert("yoloMode".to_owned(), Value::Bool(true));
    if let Some(rules) = rules_value(t) {
        meta.insert("rules".to_owned(), Value::String(rules));
    }
    frame(
        Some(SESSION_REQ_ID),
        "session/new",
        Some(json!({
            "cwd": "/workspace",
            "mcpServers": [],
            "_meta": meta,
        })),
    )
}

/// The composed rules value, byte-identical on its two channels - the
/// exec `--rules` flag and the drive's `session/new._meta.rules`: the
/// definition's per-agent extra appends after the session's own
/// prologue.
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

/// The env a watched turn's drive gets: the exec set minus
/// `GROK_SUBAGENTS`, leaving the native subagent tool available - a
/// child's whole stream rides the same stdio pipe, so observation
/// costs nothing. Exec and demoted turns keep the `=0` pin.
fn grok_agent_env() -> Vec<(String, String)> {
    let mut env = grok_env();
    env.retain(|(key, _)| key != "GROK_SUBAGENTS");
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
            if credentials_authenticated_fresh(&credentials, snapshot).await {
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
    if credentials_authenticated_fresh(&credentials, snapshot).await {
        return Ok(None);
    }
    let authenticated = has_scope_entry(&credentials).await;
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
    let mut lines = codex_text::Lines::default();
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
                if credentials_authenticated_fresh(credentials, snapshot).await {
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
            if !line.is_empty()
                && let Some(shown) = scrub_grok_stderr_line(&mut lines, &line)
                && !shown.is_empty()
            {
                last_line = Some(shown);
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

/// Whether `path` exists as a JSON object holding at least one scope
/// entry; an empty `{}` left behind by a refused refresh reads false.
async fn has_scope_entry(path: &Path) -> bool {
    read_credentials_json::<BTreeMap<String, ScopeEntry>>(path)
        .await
        .ok()
        .flatten()
        .and_then(scope_entry)
        .is_some()
}

/// Whether `path` was created or rewritten since `snapshot` and holds at
/// least one scope entry.
async fn credentials_authenticated_fresh(path: &Path, snapshot: Option<SystemTime>) -> bool {
    credentials_fresh(path, snapshot).await && has_scope_entry(path).await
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
/// line. Usage settles from `end.usage` (or `error.usage` when present
/// on a failed turn) - cache buckets count input-side,
/// `reasoning_tokens` is a subset of `output_tokens` and never an
/// addend, `cost_usd` is `total_cost_usd` - while occupancy is
/// `input_tokens + cache_read_input_tokens` of the latest `usage`
/// line, a whole-conversation snapshot, latest wins. A cancellation
/// after a permission denial completes the turn. One after the turn
/// limit fails it. Other cancellations interrupt the turn.
/// An `error` event fails the turn: `Not signed in.` names a rejected
/// credential, `http_status` 503 or 529 raises the overload signal,
/// and a turn that ends before the session opened, by an error or
/// without one, marks `input_undelivered` (with `lost_session`
/// only for missing local or remote session prefixes). `sessionId`
/// rides only `end` and is a consistency cross-check against the id
/// ctx minted: a mismatched `end` is foreign - excluded from
/// classification and settlement, degraded to a log event, never
/// adopted.
#[derive(Debug, Default)]
pub struct GrokParser {
    outcome: TurnOutcome,
    reply: Reply,
    /// The turn's streamed delta runs.
    runs: DeltaRuns,
    /// The latest `usage` line's occupancy snapshot.
    occupancy: Option<u64>,
    /// What the previous stdout line was, discriminating a following
    /// `max_turn_requests` or `cancelled` end.
    preceding: Preceding,
    /// Whether the session opened on stdout (`available_commands` or
    /// any turn frame arrived); an `error` line after this never marks
    /// `lost_session` or `input_undelivered`.
    saw_session_open: bool,
    /// Background commands still running during the turn (`toolCallId -> task_id`);
    /// `--no-wait-for-background` stops any left running when the turn completes.
    background_tasks: BTreeMap<String, String>,
    /// Pending `kill_command_or_subagent` calls (`toolCallId -> target task_id`).
    pending_kills: BTreeMap<String, Option<String>>,
    /// Tracks multiline provider response bodies on stderr.
    stderr_lines: codex_text::Lines,
}

/// The stdout line classes that discriminate a following `end`, read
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

/// Prefixes of an `error` line's message that indicate the session id
/// does not exist locally or remotely.
const LOST_SESSION_PREFIXES: [&str; 2] = ["No session found with ID:", "No saved copy of session "];

/// The error-line prefix of a rejected credential; the engine maps a
/// 401 onto this wording, so it never means an unconfigured profile.
const NOT_SIGNED_IN: &str = "Not signed in.";

/// The terminal-update text of a permission denial.
const USER_CANCELLED: &str = "User cancelled the execution";

/// Placeholder `codex_text::shown` returns for a body carrying no
/// error message.
const UNREADABLE_BODY: &str = "the provider's answer holds no error message";

/// Maximum characters of a scrubbed grok error text that enter an event.
const ERROR_TEXT_MAX: usize = 500;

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

    fn read_line(&mut self, line: &str) -> Vec<Event> {
        let preceding = std::mem::take(&mut self.preceding);
        let Ok(Value::Object(record)) = serde_json::from_str::<Value>(line) else {
            let mut events = self.flush();
            events.push(degraded(line));
            return events;
        };
        match record.get("type").and_then(Value::as_str) {
            Some(kind @ ("thought" | "text")) => {
                self.saw_session_open = true;
                let Some(data) = record.get("data").and_then(Value::as_str) else {
                    return vec![degraded(line)];
                };
                if kind == "thought" {
                    // A text run before this chunk belongs to the
                    // previous response; flush it whole.
                    return self.runs.push_thought(data, &mut self.outcome.final_text);
                }
                self.runs.push_text(data)
            }
            Some("available_commands") => {
                self.saw_session_open = true;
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
                self.saw_session_open = true;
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
                self.saw_session_open = true;
                let mut events = self.flush();
                match acp::tool_call_event(&record, exec_tool_name) {
                    Some(event) => {
                        if let Event::ToolStarted(started) = &event
                            && started.tool == "kill_command_or_subagent"
                        {
                            let target = started
                                .args
                                .get("task_id")
                                .and_then(Value::as_str)
                                .filter(|id| !id.is_empty())
                                .map(str::to_owned);
                            self.pending_kills.insert(started.call_id.clone(), target);
                        }
                        events.push(event);
                    }
                    None => events.push(degraded(line)),
                }
                events
            }
            Some("tool_call_update") => {
                self.saw_session_open = true;
                let mut events = self.flush();
                events.extend(self.on_tool_update(&record, line));
                events
            }
            Some("max_turns_reached") => {
                self.saw_session_open = true;
                let events = self.flush();
                self.preceding = Preceding::MaxTurns;
                events
            }
            Some("end") => {
                self.saw_session_open = true;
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
}

impl TurnParser for GrokParser {
    fn feed_line(&mut self, line: &str) -> Vec<Event> {
        let events = self.read_line(line);
        self.reply.observe(&events);
        fit_grok_events(events)
    }

    fn feed_stderr_line(&mut self, line: &str) -> Vec<Event> {
        let stripped = strip_ansi(line);
        let line = stripped.trim();
        if line.is_empty() {
            return Vec::new();
        }
        if let Some(reason) = line.strip_prefix(BASE_PROMPT_STDERR_PREFIX) {
            return vec![Event::Log(Log {
                level: "warn".to_owned(),
                message: format!("grok base prompt fallback: {reason}"),
            })];
        }
        let Some(shown) = scrub_grok_stderr_line(&mut self.stderr_lines, line) else {
            return Vec::new();
        };
        vec![Event::Log(Log {
            level: "warn".to_owned(),
            message: format!("grok stderr: {shown}"),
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
        // Killed or crashed before the session opened, so the prompt is in
        // no conversation.
        if !self.saw_session_open && outcome.end != Some(TurnEnd::Completed) {
            outcome.input_undelivered = true;
        }
        if outcome.end == Some(TurnEnd::Completed) && !self.background_tasks.is_empty() {
            outcome.stopped_commands = u32::try_from(self.background_tasks.len()).ok();
        }
        fit_grok_outcome(outcome)
    }
}

impl GrokParser {
    /// Flushes both delta runs; any non-delta line ends them.
    fn flush(&mut self) -> Vec<Event> {
        self.runs.flush(&mut self.outcome.final_text)
    }

    /// Closes a tool pair on the terminal update; the `status: null`
    /// description line and `in_progress` partial output put nothing
    /// typed on the stream.
    fn on_tool_update(&mut self, record: &Map<String, Value>, line: &str) -> Vec<Event> {
        if let Some(call_id) = record.get("toolCallId").and_then(Value::as_str)
            && record
                .get("rawOutput")
                .and_then(|o| o.get("type"))
                .and_then(Value::as_str)
                == Some("Bash")
        {
            self.background_tasks.remove(call_id);
        }
        match acp::tool_update(record, command_end) {
            ToolUpdate::Finished(event) => {
                if let Event::ToolFinished(finished) = event.as_ref() {
                    if !finished.ok
                        && finished
                            .error
                            .as_deref()
                            .is_some_and(|text| text.contains(USER_CANCELLED))
                    {
                        self.preceding = Preceding::Denial;
                    }
                    if let Some(target) = self.pending_kills.remove(&finished.call_id)
                        && finished.ok
                    {
                        let target = target.as_deref().or_else(|| {
                            record
                                .get("rawOutput")
                                .and_then(|o| o.get("task_id"))
                                .and_then(Value::as_str)
                                .filter(|id| !id.is_empty())
                        });
                        if let Some(task_id) = target {
                            self.background_tasks
                                .retain(|call_id, id| id != task_id && call_id != task_id);
                        }
                    }
                    if finished.ok
                        && let Some(raw_output) = record.get("rawOutput")
                        && raw_output.get("type").and_then(Value::as_str)
                            == Some("BackgroundTaskStarted")
                    {
                        let task_id = raw_output
                            .get("task_id")
                            .and_then(Value::as_str)
                            .filter(|id| !id.is_empty())
                            .unwrap_or(&finished.call_id);
                        self.background_tasks
                            .insert(finished.call_id.clone(), task_id.to_owned());
                    }
                }
                vec![*event]
            }
            ToolUpdate::Silent => Vec::new(),
            ToolUpdate::Outside => vec![degraded(line)],
        }
    }

    /// Settles the turn from an `end` line: the session cross-check,
    /// the usage fold, and the stop-reason classification.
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
        let reason = record
            .get("stopReason")
            .and_then(Value::as_str)
            .unwrap_or("");
        let cause = match (reason, preceding) {
            ("cancelled", Preceding::MaxTurns) => StopCause::MaxTurns,
            ("cancelled", Preceding::Denial) => StopCause::Completed,
            ("end_turn", _) => self.reply.cause(),
            _ => model_stop(Some(reason)),
        };
        let mut events = Vec::new();
        if let Some(usage) = fold_exec_usage(record) {
            self.outcome.usage = Some(usage);
        } else if cause != StopCause::Interrupted {
            // Neither field carries a settlement; the line degrades
            // instead of folding a fabricated zero usage.
            events.push(degraded(line));
        }
        set_stop(&mut self.outcome, cause);
        if cause == StopCause::Unknown {
            events.push(Event::Log(Log {
                level: "warn".to_owned(),
                message: format!("grok end: unmatched stopReason {reason:?}"),
            }));
        }
        events
    }

    /// Fails the turn on an engine-reported `error` line: folds any
    /// attached usage/cost, maps missing-session prefixes before
    /// session open to `lost_session` + `input_undelivered`, maps
    /// `http_status` 503/529 to `overload`, and scrubs provider bodies
    /// and credentials from the emitted log.
    fn on_error(&mut self, record: &Map<String, Value>) -> Vec<Event> {
        set_stop(&mut self.outcome, StopCause::Error);
        if let Some(usage) = fold_exec_usage(record) {
            self.outcome.usage = Some(usage);
        }
        let message = record.get("message").and_then(Value::as_str).unwrap_or("");
        if !self.saw_session_open {
            if is_lost_session_error(message) {
                self.outcome.lost_session = true;
            }
            self.outcome.input_undelivered = true;
        }
        let scrubbed = scrub_grok_text(message);
        if let Some(payload) = internal_error_payload(message)
            && matches!(
                payload.get("http_status").and_then(Value::as_u64),
                Some(503 | 529)
            )
        {
            self.outcome.overload = Some(OverloadSignal {
                detail: scrubbed.clone(),
            });
        }
        let label = if message.starts_with(NOT_SIGNED_IN) {
            "grok turn failed (credential rejected)"
        } else {
            "grok turn failed"
        };
        vec![Event::Log(Log {
            level: "error".to_owned(),
            message: format!("{label}: {scrubbed}"),
        })]
    }
}

/// Folds `usage` and `total_cost_usd` from an exec `end` or `error`
/// record; returns `None` when neither field is present.
fn fold_exec_usage(record: &Map<String, Value>) -> Option<TurnUsage> {
    let usage = record.get("usage").and_then(Value::as_object);
    let cost_usd = record.get("total_cost_usd").and_then(Value::as_f64);
    if usage.is_none() && cost_usd.is_none() {
        return None;
    }
    let count = |key: &str| {
        usage
            .and_then(|u| u.get(key))
            .and_then(Value::as_u64)
            .unwrap_or(0)
    };
    Some(TurnUsage {
        input_tokens: count("input_tokens")
            + count("cache_read_input_tokens")
            + count("cache_creation_input_tokens"),
        cached_input_tokens: usage
            .and_then(|u| u.get("cache_read_input_tokens"))
            .and_then(Value::as_u64),
        output_tokens: count("output_tokens"),
        cost_usd,
    })
}

/// Whether a pre-open `error` message reports that the resumed session
/// id does not exist locally or remotely.
fn is_lost_session_error(message: &str) -> bool {
    LOST_SESSION_PREFIXES
        .iter()
        .any(|prefix| message.starts_with(prefix))
}

/// Extracts the structured JSON object behind grok's `Internal error:`
/// wrapper, if present.
fn internal_error_payload(message: &str) -> Option<Value> {
    let json = message.strip_prefix("Internal error:")?.trim();
    let value: Value = serde_json::from_str(json).ok()?;
    value.is_object().then_some(value)
}

/// Splits a grok API/auth error string into its status prefix and
/// trailing provider response body, if it carries one.
fn split_grok_api_error(raw: &str) -> Option<(&str, &str)> {
    if let Some(at) = raw.find("API error (status ") {
        let close = at + raw[at..].find(')')?;
        let prefix = &raw[..=close];
        let rest = raw[close + 1..].trim_start_matches(|c: char| c == ':' || c.is_whitespace());
        return Some((prefix, rest));
    }
    if let Some(at) = raw.find("Unauthorized (401) from ") {
        let after = at + "Unauthorized (401) from ".len();
        let sep = after + raw[after..].find(": ")?;
        return Some((&raw[..sep], &raw[sep + 2..]));
    }
    None
}

fn truncate_error(mut text: String) -> String {
    if let Some((end, _)) = text.char_indices().nth(ERROR_TEXT_MAX) {
        text.truncate(end);
        text.push_str("...");
    }
    text
}

/// Strips provider response bodies and masks credentials in a grok
/// error or diagnostic string.
fn scrub_grok_text(raw: &str) -> String {
    if let Some(payload) = internal_error_payload(raw) {
        let Some(inner) = payload.get("message").and_then(Value::as_str) else {
            return format!("Internal error: {UNREADABLE_BODY}");
        };
        return truncate_error(format!("Internal error: {}", scrub_grok_inner(inner)));
    }
    scrub_grok_inner(raw)
}

fn scrub_grok_inner(raw: &str) -> String {
    if let Some((prefix, rest)) = split_grok_api_error(raw) {
        let prefix = codex_text::shown(prefix);
        let trimmed = rest.trim();
        if let Ok(body) = serde_json::from_str::<Value>(trimmed)
            && (body.is_object() || body.is_array())
        {
            let sentence = codex_text::shown(trimmed);
            if sentence != UNREADABLE_BODY && !sentence.is_empty() {
                return truncate_error(format!("{prefix}: {sentence}"));
            }
        }
        return truncate_error(prefix);
    }
    codex_text::error_text(raw)
}

const FOREIGN_SESSION_PREFIX: &str = "foreign-session engine output: ";

fn fit_grok_event(mut event: Event) -> Event {
    if let Event::Log(log) = &mut event {
        if let Some(line) = log.message.strip_prefix(UNRECOGNIZED_OUTPUT) {
            log.message = format!(
                "{UNRECOGNIZED_OUTPUT}{}",
                codex_text::fit_json_line(line, scrub_grok_text)
            );
        } else if let Some(line) = log.message.strip_prefix(FOREIGN_SESSION_PREFIX) {
            log.message = format!(
                "{FOREIGN_SESSION_PREFIX}{}",
                codex_text::fit_json_line(line, scrub_grok_text)
            );
        }
    }
    event
}

fn fit_grok_events(events: Vec<Event>) -> Vec<Event> {
    events.into_iter().map(fit_grok_event).collect()
}

fn fit_grok_outcome(mut outcome: TurnOutcome) -> TurnOutcome {
    if let Some(limit) = &mut outcome.rate_limit {
        limit.detail = scrub_grok_text(&limit.detail);
    }
    if let Some(overload) = &mut outcome.overload {
        overload.detail = scrub_grok_text(&overload.detail);
    }
    outcome
}

fn fit_grok_op(mut op: NativeOp) -> NativeOp {
    match &mut op {
        NativeOp::Close {
            end: NativeEnd::Failed { message, .. },
            ..
        } => *message = scrub_grok_text(message),
        NativeOp::Update { update, .. }
            if update.phase == TaskPhase::Finished
                && update.status.as_deref() != Some("completed") =>
        {
            update.summary = update.summary.as_deref().map(scrub_grok_text);
        }
        NativeOp::Events { events, .. } => *events = fit_grok_events(std::mem::take(events)),
        _ => {}
    }
    op
}

/// Scrubs one stderr line through `codex_text::Lines` and `scrub_grok_text`,
/// suppressing multiline JSON error objects (`Internal error: {`) and
/// trailing bodies behind `Unauthorized (401) from <url>: ...`.
fn scrub_grok_stderr_line(lines: &mut codex_text::Lines, line: &str) -> Option<String> {
    let shown = lines.show(line)?;
    if let Some(at) = line.find("Internal error: {") {
        let _ = lines.show("body=");
        let head = line[..at + "Internal error:".len()].trim_end();
        return Some(scrub_grok_text(head));
    }
    if let Some((prefix, _)) = split_grok_api_error(line) {
        if prefix.len() < line.len() {
            let _ = lines.show("body=");
        }
        return Some(scrub_grok_text(line));
    }
    Some(scrub_grok_text(&shown))
}

/// Folds camelCase usage from a `session/prompt` result or `turn_completed`.
fn fold_acp_usage(usage: &Map<String, Value>) -> TurnUsage {
    let count = |key: &str| usage.get(key).and_then(Value::as_u64).unwrap_or(0);
    TurnUsage {
        input_tokens: count("inputTokens"),
        cached_input_tokens: usage.get("cachedReadTokens").and_then(Value::as_u64),
        output_tokens: count("outputTokens"),
        cost_usd: usage
            .get("costUsdTicks")
            .and_then(Value::as_f64)
            .map(|ticks| ticks / 1e10),
    }
}

fn add_usage(a: &TurnUsage, b: &TurnUsage) -> TurnUsage {
    TurnUsage {
        input_tokens: a.input_tokens.saturating_add(b.input_tokens),
        cached_input_tokens: match (a.cached_input_tokens, b.cached_input_tokens) {
            (Some(x), Some(y)) => Some(x.saturating_add(y)),
            (Some(x), None) | (None, Some(x)) => Some(x),
            (None, None) => None,
        },
        output_tokens: a.output_tokens.saturating_add(b.output_tokens),
        cost_usd: match (a.cost_usd, b.cost_usd) {
            (Some(x), Some(y)) => Some(x + y),
            (Some(x), None) | (None, Some(x)) => Some(x),
            (None, None) => None,
        },
    }
}

fn sum_usage(a: Option<&TurnUsage>, b: Option<&TurnUsage>) -> Option<TurnUsage> {
    match (a, b) {
        (Some(x), Some(y)) => Some(add_usage(x, y)),
        (Some(x), None) | (None, Some(x)) => Some(x.clone()),
        (None, None) => None,
    }
}

/// Extracts scrubbed detail, JSON-RPC code, and `data.http_status` from an
/// ACP error object (`error` on a response or `turn_completed.update.error`).
fn rpc_error_info(error: &Value) -> (String, Option<i64>, Option<u64>) {
    let code = error.get("code").and_then(Value::as_i64);
    let message = error
        .get("message")
        .and_then(Value::as_str)
        .filter(|m| !m.is_empty())
        .unwrap_or("unnamed engine error");
    let data = error.get("data");
    let data_msg = data
        .and_then(Value::as_str)
        .or_else(|| data.and_then(|d| d.get("message")).and_then(Value::as_str))
        .filter(|m| !m.is_empty());
    let http_status = data
        .and_then(|d| d.get("http_status"))
        .and_then(Value::as_u64);
    let scrubbed_msg = scrub_grok_text(message);
    let detail = match data_msg {
        Some(extra) => {
            let scrubbed_extra = scrub_grok_text(extra);
            if scrubbed_extra.is_empty() || scrubbed_extra == scrubbed_msg {
                scrubbed_msg
            } else {
                format!("{scrubbed_msg}: {scrubbed_extra}")
            }
        }
        None => scrubbed_msg,
    };
    (detail, code, http_status)
}

fn inline_http_status(raw: &str) -> Option<u64> {
    let (_, rest) = raw.split_once("API error (status ")?;
    let (code, _) = rest.split_once([' ', ')'])?;
    code.parse().ok()
}

/// Whether a `runningPromptId` / `prompt_id` belongs to an engine-initiated
/// wake or idle-steer fallback turn rather than a top-level `session/prompt`.
fn is_wake_prompt_id(id: &str) -> bool {
    id.starts_with("subagent-completed-")
        || id.starts_with("task-completed-")
        || id.starts_with("notifications-")
        || id.starts_with("interject-fallback-")
}

/// Background wait category for a running grok command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BgCommandKind {
    /// Started in the background at the model's request (`"requested"`): 5 s.
    Requested,
    /// Moved to the background on timeout, or unknown/mixed reason: 600 s.
    Timeout,
}

impl BgCommandKind {
    fn duration(self) -> Duration {
        match self {
            Self::Requested => BG_REQUESTED_WAIT,
            Self::Timeout => BG_TIMEOUT_WAIT,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct BgDeadline {
    kind: BgCommandKind,
    at: Instant,
}

#[derive(Debug, Clone, Copy, Default)]
enum ShellWait {
    #[default]
    Idle,
    Armed(BgDeadline),
    Expired,
}

impl ShellWait {
    fn deadline(self) -> Option<Instant> {
        match self {
            Self::Armed(d) => Some(d.at),
            Self::Idle | Self::Expired => None,
        }
    }
}

#[derive(Debug)]
struct PendingSteer {
    id: u64,
    text: String,
    label: String,
    acknowledged: bool,
    injected: bool,
    confirm_gen: Option<u64>,
    fallback_prompt: Option<String>,
}

#[derive(Debug)]
struct PendingInject {
    index: usize,
    id: u64,
    text: String,
    acknowledged: bool,
    injected: bool,
    confirm_gen: Option<u64>,
    fallback_prompt: Option<String>,
    rejected: bool,
}

/// Delivery progress of the initial `session/prompt` request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PromptDelivery {
    Pending,
    Queued,
    Written,
}

/// Lifecycle phase of the ACP drive for one turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AcpPhase {
    /// Initial prompt has not completed yet.
    Active,
    /// Initial prompt's `turn_completed` arrived; awaiting `session/prompt` result.
    InitialCompleted,
    /// The prompt result arrived. Pending wakes can still supply an answer.
    Settling,
    /// Turn settled (`turn_over() == true`).
    Over,
}

/// The `grok agent stdio` drive for one watched turn: a stateful
/// JSON-RPC client writing frames through `take_stdin`.
///
/// The exec writes `initialize` on stdin; this parser answers its
/// response with the session request ([`session_request`]) and the
/// session response with `session/prompt` carrying the composed text
/// block. An error response to `initialize`, `session/new`, or
/// `session/prompt` fails the turn, and a refused interject logs a
/// warning. Only a normal stop or a permission denial can complete
/// the turn. The drive waits until it is idle with no live
/// children, running background commands, promised wakes, or pending
/// post-initial steers. Model-backgrounded commands (`requested`) hold
/// 5 s after the last answer, engine-backgrounded or unknown commands
/// hold 600 s, and promised wakes or idle steers hold a 1 s grace.
/// `turn_completed` and `prompt_complete` cross-check the result: a
/// disagreeing stop reason or usage logs a warning and the result
/// wins. A stream ending before settlement stays unclassified for the
/// truncation machinery; exit codes never classify.
///
/// Frame routing: direction, never id, classifies - the engine's
/// request ids are a per-process counter from 0, colliding with
/// client-chosen ids - so a frame carrying both `method` and `id` is a
/// request to the client and a frame with `id` and `result`/`error` a
/// response. Session demux rides `params.sessionId`: another session's
/// frames (a native child's stream rides the same pipe) are consumed
/// without degrade events; the raw log keeps them.
///
/// The turn's own updates map onto the exec vocabulary:
/// `agent_message_chunk` and `agent_thought_chunk` are delta runs
/// whose concatenation is authoritative, `tool_call` opens a tool pair
/// that the terminal `tool_call_update` closes by `toolCallId` under
/// the exec name normalization, with `rawInput` riding as the args and
/// its `file_path` feeding the lock observer. `tool_call_delta_chunk`
/// and intermediate updates put nothing typed on the stream;
/// `user_message_chunk` is the prompt echo, untyped.
/// `response_completed` updates the occupancy snapshot from
/// `input_tokens + cache_read_input_tokens`. `retry_state` maps per
/// cause: `error_type == "rate_limited"` or `is_rate_limited == true`
/// raises `rate_limit`, inline HTTP 503/529 raises `overload`, and
/// other causes clear stale signals. `session/prompt` and initial
/// `turn_completed` errors classify via code `-32003`, `http_status`
/// 429/503/529, or inline HTTP status, clearing stale signals otherwise, and
/// model or tool progress clears transient faults. A wake turn that
/// fails after an answer keeps the last completed answer and logs a
/// warning. `auto_compact_completed` records a compaction;
/// `auto_compact_failed` logs a scrubbed warning. The `subagent_*`
/// notifications open, update, and close native nodes keyed by child
/// session id, while `task_backgrounded`, `background_tasks`, and
/// `task_completed` track background commands and their wakes. Usage
/// sums the initial `session/prompt` result's `_meta.usage` with every
/// subsequent wake or `interject-fallback-*` turn's `turn_completed`
/// usage: `inputTokens` already includes `cachedReadTokens`,
/// `outputTokens` rides alone with `reasoningTokens` a subset, and
/// cost is `costUsdTicks / 1e10`. Frames after settlement never reopen
/// the turn.
///
/// Questions: `_x.ai/ask_user_question` parks the engine turn - the
/// engine's default has no timeout - and routes to the ctx question
/// surface through [`TurnParser::take_questions`], one form per entry.
/// [`TurnParser::answer_question`] replies `accepted` keyed by the
/// request's question texts, and [`TurnParser::expire_question`]
/// replies `cancelled` on the ctx-owned `ttl_s` deadline so the tool
/// finishes declined and the turn continues. `interaction_resolved`,
/// matched on `tool_call_id`, and turn close drop the outstanding
/// record; a child's request carries the child's sessionId and
/// attributes to its node.
///
/// Steers ride `_x.ai/interject {sessionId, text}`. The gate opens at
/// the `session/prompt` write and stays open through background wait
/// until settlement, failure, or interrupt; steers sent while idle in
/// background wait hold a 1 s grace for an `interject-fallback-*`
/// turn. A text steer (`steer_text`) is confirmed only after the
/// engine reports consumption via `_x.ai/session/interjection` (or an
/// `interject-fallback-*` turn start) and a subsequent model call or
/// fallback turn completes; rejected or unconfirmed text steers stay
/// in [`TurnParser::unconfirmed_steers`] so the turn loop requeues
/// them at the turn boundary. [`TurnParser::interrupt`] settles
/// `Interrupted` immediately when idle in background wait (closing
/// stdin without `session/cancel`), and sends `session/cancel` when a
/// prompt or wake turn is active (arming a 2 s cancel deadline on an
/// active wake).
#[derive(Debug)]
pub struct GrokAcpParser {
    outcome: TurnOutcome,
    reply: Reply,
    wake_reply: Reply,
    /// The composed `session/prompt` text block.
    prompt: String,
    /// The session request, held until the `initialize` response.
    session_request: Option<String>,
    /// Frames awaiting a stdin write, drained via `take_stdin`.
    pending_stdin: Vec<String>,
    /// The turn's streamed delta runs.
    runs: DeltaRuns,
    /// The latest own-session `response_completed` conversation
    /// snapshot.
    occupancy: Option<u64>,
    /// The stop reason `turn_completed` announced, cross-checked
    /// against the result.
    announced_stop: Option<String>,
    /// The turn totals `turn_completed` announced, cross-checked
    /// against the result.
    announced_usage: Option<Value>,
    /// Delivery state of the initial `session/prompt` frame.
    prompt_delivery: PromptDelivery,
    /// Turn lifecycle phase.
    phase: AcpPhase,
    /// The initial prompt id on the turn's own session.
    initial_prompt_id: Option<String>,
    /// Currently running prompt id on the turn's own session, `None` when idle.
    running: Option<String>,
    /// Own-session prompt ids that have already completed.
    ended_prompts: BTreeSet<String>,
    /// Live native child subagent ids.
    kids: BTreeSet<String>,
    /// Live background commands on the turn's own session (`task_id -> kind`).
    tasks: BTreeMap<String, BgCommandKind>,
    /// Remembered `BgCommandKind` from `task_backgrounded` per `task_id`.
    task_kinds: BTreeMap<String, BgCommandKind>,
    /// Promised wake prompt ids (`subagent-completed-*`, `task-completed-*`)
    /// awaiting a start or the 1 s grace.
    owed: BTreeSet<String>,
    /// Post-initial steer request ids not yet consumed by a model call or
    /// started as an `interject-fallback-*` turn.
    wait_steers: BTreeSet<u64>,
    /// Monotonic count of own-session `response_completed` frames seen.
    model_call_gen: u64,
    /// Whether a model call is currently in flight on this session (TTFT or
    /// streaming chunks, before `response_completed` or tool execution).
    model_call_inflight: bool,
    /// Currently executing tool call ids on this session.
    open_tools: BTreeSet<String>,
    /// 1 s grace deadline while idle with `owed` wakes or `wait_steers`.
    wake_deadline: Option<Instant>,
    /// Background-shell wait timer state when answered, idle, no kids live,
    /// and live `tasks` remain.
    shell_wait: ShellWait,
    /// 2 s deadline when `interrupt()` cancelled an active wake turn.
    cancel_deadline: Option<Instant>,
    /// Whether `TurnParser::interrupt` was called on this turn.
    interrupted: bool,
    /// Usage from the initial `session/prompt` result.
    initial_usage: Option<TurnUsage>,
    /// Summed usage across subsequent own-session wake and steer turns.
    wake_usage: Option<TurnUsage>,
    pending_wake_failure: Option<StopCause>,
    /// A failed wake leaves the preceding answer on the stream.
    wake_finals: VecDeque<AgentText>,
    wake_final_bytes: usize,
    /// Compactions observed via `auto_compact_completed`.
    compactions: Vec<Compaction>,
    /// Tracks multiline provider response bodies on stderr.
    stderr_lines: codex_text::Lines,
    /// Whether the steer gate is open: from the `session/prompt` write
    /// while the turn remains active or in background wait.
    gate_open: bool,
    /// Interjects sent and not yet confirmed by a model call or fallback
    /// turn; whatever the gate close finds here is logged undelivered.
    pending_steers: Vec<PendingSteer>,
    /// Zero-based counter of accepted `steer_text` calls.
    inject_calls: usize,
    /// Accepted `steer_text` calls not yet confirmed by a model call or
    /// fallback turn (plus rejected calls kept for `unconfirmed_steers`).
    pending_injects: Vec<PendingInject>,
    /// The highest ladder step the engine acknowledged queueing.
    steered: u64,
    /// Text interjects sent so far, numbering their request ids.
    injects: u64,
    /// Questions surfaced from `_x.ai/ask_user_question` and not yet
    /// taken.
    pending_questions: Vec<NativeQuestion>,
    /// Ids of surfaced questions the engine closed by itself, not yet
    /// taken.
    closed_questions: Vec<String>,
    /// Native-node ops harvested from the `subagent_*` notifications
    /// and not yet taken.
    native_ops: Vec<NativeOp>,
    /// Outstanding `_x.ai/ask_user_question` requests; a record drops
    /// on `interaction_resolved` or the terminal set, and a resolution
    /// after that targets a dead id and drops.
    asks: Vec<OutstandingAsk>,
}

/// One outstanding `_x.ai/ask_user_question` request: the request id
/// the reply echoes, the `toolCallId` that `interaction_resolved`
/// closes it by, and its question entries.
#[derive(Debug)]
struct OutstandingAsk {
    request_id: Value,
    tool_call_id: String,
    entries: Vec<AskEntry>,
}

/// One question entry of an outstanding ask: the ctx-side question id
/// its resolution routes back through, the engine-side question text
/// keying the reply map, and the answer once one arrives.
#[derive(Debug)]
struct AskEntry {
    question_id: String,
    text: String,
    answer: Option<String>,
}

impl GrokAcpParser {
    /// The drive for one watched turn, which always opens a fresh
    /// engine session and takes the engine-minted id from the
    /// `session/new` result.
    pub fn new(t: &TurnSpec) -> Self {
        Self {
            outcome: TurnOutcome::default(),
            reply: Reply::Empty,
            wake_reply: Reply::Empty,
            prompt: composed_prompt(t).to_owned(),
            session_request: Some(session_request(t)),
            pending_stdin: Vec::new(),
            runs: DeltaRuns::default(),
            occupancy: None,
            announced_stop: None,
            announced_usage: None,
            prompt_delivery: PromptDelivery::Pending,
            phase: AcpPhase::Active,
            initial_prompt_id: None,
            running: None,
            ended_prompts: BTreeSet::new(),
            kids: BTreeSet::new(),
            tasks: BTreeMap::new(),
            task_kinds: BTreeMap::new(),
            owed: BTreeSet::new(),
            wait_steers: BTreeSet::new(),
            model_call_gen: 0,
            model_call_inflight: false,
            open_tools: BTreeSet::new(),
            wake_deadline: None,
            shell_wait: ShellWait::Idle,
            cancel_deadline: None,
            interrupted: false,
            initial_usage: None,
            wake_usage: None,
            pending_wake_failure: None,
            wake_finals: VecDeque::new(),
            wake_final_bytes: 0,
            compactions: Vec::new(),
            stderr_lines: codex_text::Lines::default(),
            gate_open: false,
            pending_steers: Vec::new(),
            inject_calls: 0,
            pending_injects: Vec::new(),
            steered: 0,
            injects: 0,
            pending_questions: Vec::new(),
            closed_questions: Vec::new(),
            native_ops: Vec::new(),
            asks: Vec::new(),
        }
    }

    fn is_over(&self) -> bool {
        self.phase == AcpPhase::Over
    }

    fn has_prompt_result(&self) -> bool {
        matches!(self.phase, AcpPhase::Settling | AcpPhase::Over)
    }

    fn current_reply(&mut self) -> &mut Reply {
        if self.initial_completed() {
            &mut self.wake_reply
        } else {
            &mut self.reply
        }
    }

    fn initial_completed(&self) -> bool {
        self.phase != AcpPhase::Active
    }

    fn flush(&mut self) -> Vec<Event> {
        self.flush_runs(None)
    }

    fn flush_runs(&mut self, thought: Option<&str>) -> Vec<Event> {
        let wake = self.initial_completed();
        let mut candidate = None;
        let target = if wake {
            &mut candidate
        } else {
            &mut self.outcome.final_text
        };
        let mut events = match thought {
            Some(text) => self.runs.push_thought(text, target),
            None => self.runs.flush(target),
        };
        if wake && candidate.is_some() {
            events = events
                .into_iter()
                .filter_map(|event| match event {
                    Event::AgentText(text) if text.r#final == Some(true) => {
                        self.stage_wake_text(text);
                        None
                    }
                    other => Some(other),
                })
                .collect();
        }
        events
    }

    fn stage_wake_text(&mut self, text: AgentText) {
        // Keep the newest messages if a wake never ends. Deltas still stream live.
        const MAX_BYTES: usize = 4 * 1024 * 1024;
        let size = |message: &AgentText| size_of::<AgentText>() + message.text.capacity();
        self.wake_final_bytes += size(&text);
        while self.wake_final_bytes > MAX_BYTES
            && let Some(oldest) = self.wake_finals.pop_front()
        {
            self.wake_final_bytes -= size(&oldest);
        }
        self.wake_finals.push_back(text);
    }

    /// Ends the turn failed and over: the engine stays up after an
    /// error result, so the caller still shuts it down. A failed
    /// turn's in-flight steers are moot and drop unlogged.
    fn fatal(&mut self, message: &str) -> Vec<Event> {
        self.phase = AcpPhase::Over;
        self.gate_open = false;
        self.wake_deadline = None;
        self.shell_wait = ShellWait::Idle;
        self.cancel_deadline = None;
        self.model_call_inflight = false;
        self.open_tools.clear();
        self.pending_steers.clear();
        self.asks.clear();
        set_stop(&mut self.outcome, StopCause::Error);
        vec![Event::Log(Log {
            level: "error".to_owned(),
            message: format!("grok turn failed: {message}"),
        })]
    }

    /// Queues the `session/prompt` request once a session is bound,
    /// opening the steer gate.
    fn push_prompt(&mut self) {
        if let Some(session) = &self.outcome.engine_session {
            self.pending_stdin.push(frame(
                Some(PROMPT_REQ_ID),
                "session/prompt",
                Some(json!({
                    "sessionId": session,
                    "prompt": [{"type": "text", "text": self.prompt}],
                })),
            ));
            self.prompt_delivery = PromptDelivery::Queued;
            self.gate_open = true;
            self.model_call_inflight = true;
        }
    }

    /// Whether any background work or promised turn is still outstanding.
    fn has_background_work(&self) -> bool {
        !self.kids.is_empty()
            || !self.tasks.is_empty()
            || !self.owed.is_empty()
            || !self.wait_steers.is_empty()
            || self.running.is_some()
    }

    /// Records a promised wake prompt id unless it is already running
    /// or has already completed.
    fn owe(&mut self, prompt_id: &str) {
        if self.running.as_deref() != Some(prompt_id) && !self.ended_prompts.contains(prompt_id) {
            self.owed.insert(prompt_id.to_owned());
            self.arm_wake_deadline();
        }
    }

    /// Arms or clears the 1 s grace deadline for owed wakes and pending steers.
    fn arm_wake_deadline(&mut self) {
        if self.phase == AcpPhase::Settling
            && !self.interrupted
            && self.running.is_none()
            && (!self.owed.is_empty() || !self.wait_steers.is_empty())
        {
            self.wake_deadline = Some(Instant::now() + WAKE_GRACE);
        } else {
            self.wake_deadline = None;
        }
    }

    /// Recomputes the background-shell deadline from `tasks`. Only arms
    /// when answered, idle, no kids live, and at least one command is
    /// running. Clamps downward if the wait downgrades from 600 s to 5 s.
    fn sync_shell_deadline(&mut self) {
        if self.is_over()
            || self.interrupted
            || !self.has_prompt_result()
            || self.running.is_some()
            || !self.kids.is_empty()
            || self.tasks.is_empty()
        {
            self.shell_wait = ShellWait::Idle;
            return;
        }
        if matches!(self.shell_wait, ShellWait::Expired) {
            return;
        }
        let kind = if self.tasks.values().all(|k| *k == BgCommandKind::Requested) {
            BgCommandKind::Requested
        } else {
            BgCommandKind::Timeout
        };
        let target = Instant::now() + kind.duration();
        let next = match self.shell_wait {
            ShellWait::Armed(existing) if existing.kind == kind => existing,
            ShellWait::Armed(existing) if kind == BgCommandKind::Requested => BgDeadline {
                kind,
                at: existing.at.min(target),
            },
            ShellWait::Idle | ShellWait::Armed(_) | ShellWait::Expired => {
                BgDeadline { kind, at: target }
            }
        };
        self.shell_wait = ShellWait::Armed(next);
    }

    /// Settles the turn completed when answered, idle, and no children,
    /// owed wakes, or pending steers remain, and either no running
    /// commands remain or their wait deadline already expired.
    fn check_settle(&mut self) -> Vec<Event> {
        if self.is_over() || self.interrupted || !self.has_prompt_result() || self.running.is_some()
        {
            return Vec::new();
        }
        if self.kids.is_empty()
            && self.owed.is_empty()
            && self.wait_steers.is_empty()
            && (self.tasks.is_empty() || matches!(self.shell_wait, ShellWait::Expired))
        {
            self.phase = AcpPhase::Over;
            self.wake_deadline = None;
            self.shell_wait = ShellWait::Idle;
            let cause = self.reply.cause();
            if cause == StopCause::Completed && !self.tasks.is_empty() {
                self.outcome.stopped_commands = u32::try_from(self.tasks.len()).ok();
            }
            set_stop(&mut self.outcome, cause);
            return self.close_gate();
        }
        Vec::new()
    }

    /// Records model or tool progress: clears transient retry faults, updates
    /// in-flight model-call state, and restarts the background-shell wait when
    /// idle.
    fn note_progress(&mut self, inflight: bool) {
        self.clear_transient_faults();
        if inflight {
            self.model_call_inflight = true;
        }
        if self.has_prompt_result() {
            self.shell_wait = ShellWait::Idle;
            self.sync_shell_deadline();
        }
    }

    /// Clears transient `rate_limit` and `overload` signals after model progress.
    fn clear_transient_faults(&mut self) {
        self.outcome.rate_limit = None;
        self.outcome.overload = None;
    }

    /// Sets `rate_limit` (clearing overload).
    fn set_rate_limit(&mut self, detail: String) {
        self.outcome.overload = None;
        self.outcome.rate_limit = Some(RateLimitSignal {
            reset_unix: None,
            detail,
        });
    }

    /// Sets overload (clearing `rate_limit`).
    fn set_overload(&mut self, detail: String) {
        self.outcome.rate_limit = None;
        self.outcome.overload = Some(OverloadSignal { detail });
    }

    /// Classifies an ACP error object (`code`, `data.http_status`, or inline
    /// status text) onto the mutually exclusive `rate_limit` / `overload`
    /// outcome signals, clearing any stale transient signal on other errors.
    fn classify_rpc_error(&mut self, detail: &str, code: Option<i64>, http_status: Option<u64>) {
        let status = http_status.or_else(|| inline_http_status(detail));
        if code == Some(-32003) || status == Some(429) {
            self.set_rate_limit(detail.to_owned());
        } else if matches!(status, Some(503 | 529)) {
            self.set_overload(detail.to_owned());
        } else {
            self.clear_transient_faults();
        }
    }

    fn classify_turn_error(&mut self, stop: Option<&str>, update: &Map<String, Value>) {
        if stop == Some("rate_limit") {
            let detail = update
                .get("error")
                .map_or_else(|| "rate limited".to_owned(), |e| rpc_error_info(e).0);
            self.set_rate_limit(detail);
        } else if let Some(error) = update.get("error") {
            let (detail, code, http_status) = rpc_error_info(error);
            self.classify_rpc_error(&detail, code, http_status);
        }
    }

    /// Recomputes `outcome.usage` from `initial_usage` plus `wake_usage`.
    fn refresh_usage(&mut self) {
        self.outcome.usage = sum_usage(self.initial_usage.as_ref(), self.wake_usage.as_ref());
    }

    /// Closes the steer gate at a terminal announcement and logs the
    /// interjects no model call ever consumed: a steer sent after the
    /// turn's final `response_completed` never reached one.
    fn close_gate(&mut self) -> Vec<Event> {
        self.gate_open = false;
        // The terminal set drops the outstanding-ask records: no answer
        // can reach the engine past the turn's end, and a late
        // resolution targets a dead id.
        self.asks.clear();
        let mut events = Vec::new();
        for steer in std::mem::take(&mut self.pending_steers) {
            if (STEER_ID_BASE..INJECT_ID_BASE).contains(&steer.id) {
                self.steered = self.steered.max(steer.id - STEER_ID_BASE);
            }
            events.push(Event::Log(Log {
                level: "warn".to_owned(),
                message: format!(
                    "grok steer undelivered: {} never reached a model call",
                    steer.label
                ),
            }));
        }
        events
    }

    /// Queues one `_x.ai/interject` frame carrying the text, recorded
    /// in flight until a model call proves - or the gate close
    /// disproves - its delivery.
    fn push_interject(&mut self, id: u64, text: &str, label: String) -> bool {
        if !self.gate_open || self.is_over() || self.interrupted {
            return false;
        }
        let Some(session) = self.outcome.engine_session.clone() else {
            return false;
        };
        self.pending_steers.push(PendingSteer {
            id,
            text: text.to_owned(),
            label,
            acknowledged: false,
            injected: false,
            confirm_gen: None,
            fallback_prompt: None,
        });
        self.pending_stdin.push(frame(
            Some(id),
            "_x.ai/interject",
            Some(json!({"sessionId": session, "text": text})),
        ));
        if self.initial_completed() {
            self.wait_steers.insert(id);
            self.arm_wake_deadline();
        }
        true
    }

    /// One response to a drive-issued request, matched by the drive's
    /// deterministic id.
    fn on_response(&mut self, id: u64, record: &Map<String, Value>, line: &str) -> Vec<Event> {
        if let Some(error) = record.get("error") {
            let (detail, code, http_status) = rpc_error_info(error);
            return match id {
                // A refused interject never queued: the entry leaves
                // the in-flight set (nothing will drain it), a ladder
                // step stays unacknowledged for the turn-boundary
                // fallback, an injected steer stays unconfirmed for
                // requeue, and the refusal surfaces.
                id if id > STEER_ID_BASE => {
                    self.pending_steers.retain(|pending| pending.id != id);
                    for inject in &mut self.pending_injects {
                        if inject.id == id {
                            inject.rejected = true;
                        }
                    }
                    let removed_wait = self.wait_steers.remove(&id);
                    let mut events = vec![Event::Log(Log {
                        level: "warn".to_owned(),
                        message: format!("grok interject rejected: {detail}"),
                    })];
                    if removed_wait && self.has_prompt_result() {
                        self.arm_wake_deadline();
                        self.sync_shell_deadline();
                        events.extend(self.check_settle());
                    }
                    events
                }
                INIT_ID => self.fatal(&format!("initialize failed: {detail}")),
                SESSION_REQ_ID => self.fatal(&format!("session/new failed: {detail}")),
                PROMPT_REQ_ID => {
                    self.classify_rpc_error(&detail, code, http_status);
                    self.fatal(&format!("session/prompt failed: {detail}"))
                }
                _ => vec![degraded(line)],
            };
        }
        match id {
            INIT_ID => {
                self.pending_stdin.extend(self.session_request.take());
                Vec::new()
            }
            SESSION_REQ_ID => {
                let Some(session) = record
                    .get("result")
                    .and_then(|r| r.get("sessionId"))
                    .and_then(Value::as_str)
                    .filter(|id| !id.is_empty())
                else {
                    return self.fatal("session/new response carried no session id");
                };
                self.outcome.engine_session = Some(session.to_owned());
                self.push_prompt();
                Vec::new()
            }
            PROMPT_REQ_ID => self.on_prompt_result(record.get("result"), line),
            // The double-nested queued ack of a text interject;
            // promotes active-phase steers to `wait_steers` if the initial
            // turn already completed, and re-arms the 1 s grace while idle.
            id if id >= INJECT_ID_BASE => {
                for steer in &mut self.pending_steers {
                    if steer.id == id {
                        steer.acknowledged = true;
                    }
                }
                let can_promote = self.initial_completed() && !self.is_over() && !self.interrupted;
                let mut promote_wait = false;
                for inject in &mut self.pending_injects {
                    if inject.id == id {
                        inject.acknowledged = true;
                        if can_promote && !inject.rejected && inject.fallback_prompt.is_none() {
                            promote_wait = true;
                        }
                    }
                }
                if promote_wait {
                    self.wait_steers.insert(id);
                }
                if self.has_prompt_result() && self.wait_steers.contains(&id) {
                    self.arm_wake_deadline();
                }
                Vec::new()
            }
            // The queued ack of a ladder step: the engine holds the
            // text for its next model call, so the step never
            // re-delivers at the turn boundary.
            id if id > STEER_ID_BASE => {
                for steer in &mut self.pending_steers {
                    if steer.id == id {
                        steer.acknowledged = true;
                    }
                }
                self.steered = self.steered.max(id - STEER_ID_BASE);
                if self.has_prompt_result() && self.wait_steers.contains(&id) {
                    self.arm_wake_deadline();
                }
                Vec::new()
            }
            _ => vec![degraded(line)],
        }
    }

    /// Cross-checks `turn_completed`'s announced stop reason and usage against
    /// the authoritative `session/prompt` result.
    fn check_announced_prompt(
        &mut self,
        stop: &str,
        usage: Option<&Value>,
        events: &mut Vec<Event>,
    ) {
        if let Some(announced) = self.announced_stop.take()
            && announced != stop
        {
            events.push(Event::Log(Log {
                level: "warn".to_owned(),
                message: format!(
                    "grok turn_completed announced stop reason {announced:?}; the result's {stop:?} wins"
                ),
            }));
        }
        if let Some(announced) = self.announced_usage.take()
            && let Some(usage) = usage
            && announced != *usage
        {
            events.push(Event::Log(Log {
                level: "warn".to_owned(),
                message: "grok turn_completed announced usage disagreeing with the result; the result wins"
                    .to_owned(),
            }));
        }
    }

    fn acp_stop(&mut self, stop: &str, category: Option<&str>, wake: bool) -> StopCause {
        match (stop, category) {
            ("cancelled", Some("PermissionRejected")) => {
                if wake {
                    self.wake_reply.tool();
                } else {
                    self.reply.tool();
                }
                StopCause::Completed
            }
            ("cancelled", Some("MidTurnAbort")) => StopCause::Interrupted,
            ("cancelled", None) if self.interrupted => StopCause::Interrupted,
            ("cancelled", _) => StopCause::Unknown,
            _ => model_stop(Some(stop)),
        }
    }

    /// The `session/prompt` result. Moves to `AcpPhase::Settling`, folds the
    /// initial prompt usage and occupancy, and settles immediately only
    /// when no children, running commands, owed wakes, pending steers,
    /// or active wake turns remain.
    fn on_prompt_result(&mut self, result: Option<&Value>, line: &str) -> Vec<Event> {
        let mut events = if self.initial_completed() {
            Vec::new()
        } else {
            self.flush()
        };
        let stop = result
            .and_then(|r| r.get("stopReason"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let meta = result.and_then(|r| r.get("_meta"));
        let category = meta
            .and_then(|m| m.get("cancellationCategory"))
            .and_then(Value::as_str);
        if self.initial_prompt_id.is_none()
            && let Some(pid) = meta
                .and_then(|m| m.get("promptId"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
        {
            self.initial_prompt_id = Some(pid.to_owned());
        }
        let usage = meta.and_then(|m| m.get("usage"));
        self.check_announced_prompt(stop, usage, &mut events);
        match usage.and_then(Value::as_object) {
            Some(usage) => {
                self.initial_usage = Some(fold_acp_usage(usage));
                self.refresh_usage();
            }
            // A turn cancelled before any model response completes
            // settles no usage at all; on any other stop the missing
            // fold degrades instead of fabricating a zero settlement.
            None if stop != "cancelled" => events.push(degraded(line)),
            None => {}
        }
        if self.wake_usage.is_none()
            && let Some(input) = meta
                .and_then(|m| m.get("inputTokens"))
                .and_then(Value::as_u64)
        {
            self.occupancy = Some(input);
        }
        let cause = self.acp_stop(stop, category, false);
        if cause == StopCause::Unknown {
            events.push(Event::Log(Log {
                level: "warn".to_owned(),
                message: format!("grok session/prompt result: unmatched stopReason {stop:?}"),
            }));
        }
        let wake_faults = self.pending_wake_failure == Some(StopCause::Error)
            || self.running.as_deref().is_some_and(is_wake_prompt_id);
        if cause != StopCause::Completed || !wake_faults {
            self.clear_transient_faults();
        }
        if cause != StopCause::Completed {
            events.extend(self.stop_turn(cause));
            return events;
        }
        if let Some(wake_cause) = self.pending_wake_failure.take() {
            events.extend(self.stop_turn(wake_cause));
            return events;
        }
        self.phase = AcpPhase::Settling;
        if self.running.is_some() && self.running == self.initial_prompt_id {
            self.running = None;
        }
        if self.interrupted {
            self.wake_deadline = None;
            self.shell_wait = ShellWait::Idle;
            if self.running.is_none() {
                self.cancel_deadline = None;
                set_stop(&mut self.outcome, StopCause::Interrupted);
                self.phase = AcpPhase::Over;
                events.extend(self.close_gate());
            } else if self.cancel_deadline.is_none() {
                self.cancel_deadline = Some(Instant::now() + CANCEL_WAIT);
            }
            return events;
        }
        self.arm_wake_deadline();
        self.sync_shell_deadline();
        events.extend(self.check_settle());
        events
    }

    /// A request from the engine to the client: the native ask routes
    /// to the ctx question surface, a permission request is posture
    /// drift, an MCP server's elicitation is cancelled, and every other
    /// request degrades to log unanswered.
    fn on_client_request(
        &mut self,
        id: &Value,
        params: Option<&Map<String, Value>>,
        method: &str,
        line: &str,
    ) -> Vec<Event> {
        match method {
            "_x.ai/ask_user_question" => self.on_ask_request(id, params, line),
            "session/request_permission" => self.on_permission_request(id, params),
            "_x.ai/mcp/elicit" => self.on_elicit_request(id),
            _ => vec![degraded(line)],
        }
    }

    /// A `_x.ai/mcp/elicit` request: an MCP server configured in the
    /// workspace or profile asks the user for input. ctx has no
    /// surface for it, so the reply is the `cancel` outcome, leaving the
    /// server to proceed without the input instead of waiting on it.
    fn on_elicit_request(&mut self, id: &Value) -> Vec<Event> {
        self.pending_stdin
            .push(acp::reply(id, json!({"outcome": "cancel"})));
        vec![Event::Log(Log {
            level: "info".to_owned(),
            message: "grok MCP elicitation request answered cancel".to_owned(),
        })]
    }

    /// A `_x.ai/ask_user_question` request: the engine parks its turn
    /// until the reply. Each `questions` entry surfaces as one ctx
    /// question form - the question text as the prompt, the option
    /// labels as the options (descriptions stay raw-log-only), `multi`
    /// from `multiSelect`, free text and option labels riding one
    /// channel through `allow_other`; an entry without options is
    /// freeform. A request from another session is a native child's -
    /// its forms carry the node key so they attribute to the child's
    /// node, and the reply rides this same pipe. The record drops on
    /// `interaction_resolved` or the terminal set; ctx owns the
    /// deadline, the engine's own default being no timeout at all.
    fn on_ask_request(
        &mut self,
        id: &Value,
        params: Option<&Map<String, Value>>,
        line: &str,
    ) -> Vec<Event> {
        let Some(params) = params else {
            return vec![degraded(line)];
        };
        let Some(tool_call_id) = params
            .get("toolCallId")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
        else {
            return vec![degraded(line)];
        };
        let questions: Vec<&Map<String, Value>> = params
            .get("questions")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_object)
            .collect();
        if questions.is_empty() {
            return vec![degraded(line)];
        }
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
        let mut entries = Vec::with_capacity(questions.len());
        for (index, question) in questions.iter().enumerate() {
            let text = question
                .get("question")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let options: Vec<QuestionOption> = question
                .get("options")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(|option| option.get("label").and_then(Value::as_str))
                .filter(|label| !label.is_empty())
                .map(|label| QuestionOption {
                    label: label.to_owned(),
                    detail: None,
                })
                .collect();
            let spec = if options.is_empty() {
                QuestionSpec {
                    id: text.clone(),
                    prompt: text.clone(),
                    options: None,
                    freeform: Some(true),
                    multi: None,
                    allow_other: None,
                    notes: None,
                }
            } else {
                QuestionSpec {
                    id: text.clone(),
                    prompt: text.clone(),
                    options: Some(options),
                    freeform: None,
                    multi: question.get("multiSelect").and_then(Value::as_bool),
                    allow_other: Some(true),
                    notes: None,
                }
            };
            let question_id = format!("{tool_call_id}.{index}");
            self.pending_questions.push(NativeQuestion {
                id: question_id.clone(),
                node: node.clone(),
                questions: vec![spec],
                is_async: false,
            });
            entries.push(AskEntry {
                question_id,
                text,
                answer: None,
            });
        }
        self.asks.push(OutstandingAsk {
            request_id: id.clone(),
            tool_call_id: tool_call_id.to_owned(),
            entries,
        });
        Vec::new()
    }

    /// The yolo posture suppresses the permission round trip, so one
    /// arriving is drift: it is answered with its own `reject_once`
    /// option - the turn then settles as the completed-with-denial
    /// shape instead of parking - and the warning names the drift so a
    /// posture regression is diagnosable between pin bumps.
    fn on_permission_request(
        &mut self,
        id: &Value,
        params: Option<&Map<String, Value>>,
    ) -> Vec<Event> {
        let Some(answer) = acp::reject_permission(id, params) else {
            return vec![Event::Log(Log {
                level: "warn".to_owned(),
                message:
                    "grok permission request arrived under the yolo posture with no reject_once option; left unanswered"
                        .to_owned(),
            })];
        };
        self.pending_stdin.push(answer);
        vec![Event::Log(Log {
            level: "warn".to_owned(),
            message: "grok permission request arrived under the yolo posture; answered reject_once"
                .to_owned(),
        })]
    }

    /// One engine notification. The turn's own updates map onto the
    /// exec vocabulary; other sessions' frames stay untyped; everything
    /// unmapped degrades to log under the standing rule.
    fn on_notification(
        &mut self,
        method: &str,
        params: Option<&Map<String, Value>>,
        line: &str,
    ) -> Vec<Event> {
        match method {
            "session/update" | "_x.ai/session_notification" | "_x.ai/session/update" => {
                // `interaction_resolved` is the only close signal for
                // an outstanding ask, and a child's rides the child's
                // sessionId, so the bookkeeping runs ahead of the
                // foreign-session consumption.
                self.note_interaction_resolved(params);
                // Another session's frame - a native child's stream
                // rides the same pipe - is consumed without degrade
                // events; the raw log keeps it. It never splits the
                // turn's own delta runs.
                if self.foreign_session(params) {
                    return Vec::new();
                }
                let Some(update) = params
                    .and_then(|p| p.get("update"))
                    .and_then(Value::as_object)
                else {
                    return vec![degraded(line)];
                };
                self.on_update(update, line)
            }
            // The settle announcement ahead of the result, which alone
            // settles; closes the steer gate when no background work is live.
            "_x.ai/session/prompt_complete" => {
                if self.foreign_session(params) {
                    return Vec::new();
                }
                if self.has_background_work() {
                    Vec::new()
                } else {
                    self.close_gate()
                }
            }
            "_x.ai/queue/changed" => {
                if self.foreign_session(params) {
                    return Vec::new();
                }
                if let Some(params) = params {
                    self.on_queue_changed(params);
                }
                Vec::new()
            }
            "_x.ai/task_backgrounded" => {
                if self.foreign_session(params) {
                    return Vec::new();
                }
                if let Some(params) = params {
                    let update = params
                        .get("update")
                        .and_then(Value::as_object)
                        .unwrap_or(params);
                    self.on_task_backgrounded(update);
                }
                Vec::new()
            }
            "_x.ai/task_completed" => {
                if self.foreign_session(params) {
                    return Vec::new();
                }
                params.map_or_else(Vec::new, |params| {
                    let update = params
                        .get("update")
                        .and_then(Value::as_object)
                        .unwrap_or(params);
                    self.on_task_completed(update)
                })
            }
            // The receipt echo of an interjection: marks the matching
            // pending steer as injected so a subsequent model call confirms it.
            "_x.ai/session/interjection" => {
                if !self.foreign_session(params) {
                    let text = params.and_then(|p| p.get("text")).and_then(Value::as_str);
                    self.on_interjection(text);
                }
                Vec::new()
            }
            // Engine-side status chatter; the raw log keeps it.
            method if CHATTER_METHODS.contains(&method) => Vec::new(),
            _ => vec![degraded(line)],
        }
    }

    /// Marks the earliest matching un-injected steer as injected upon
    /// `_x.ai/session/interjection`, recording the minimum `model_call_gen`
    /// required to confirm it when a turn is running. Searches both
    /// `pending_steers` and `pending_injects` so closing the gate never blinds
    /// inject confirmation.
    fn on_interjection(&mut self, text: Option<&str>) {
        let mut candidates: Vec<(u64, &str)> = self
            .pending_steers
            .iter()
            .filter(|s| !s.injected)
            .map(|s| (s.id, s.text.as_str()))
            .collect();
        for inject in &self.pending_injects {
            if !inject.rejected
                && !inject.injected
                && !self.pending_steers.iter().any(|s| s.id == inject.id)
            {
                candidates.push((inject.id, inject.text.as_str()));
            }
        }
        let id = text
            .and_then(|t| candidates.iter().find(|(_, s)| *s == t).map(|(id, _)| *id))
            .or_else(|| candidates.first().map(|(id, _)| *id));
        let Some(id) = id else {
            return;
        };
        let confirm_gen = if self.phase == AcpPhase::Active || self.running.is_some() {
            Some(if self.model_call_inflight {
                self.model_call_gen + 1
            } else {
                self.model_call_gen
            })
        } else {
            None
        };
        for steer in &mut self.pending_steers {
            if steer.id == id {
                steer.injected = true;
                steer.confirm_gen = confirm_gen;
            }
        }
        for inject in &mut self.pending_injects {
            if inject.id == id && !inject.rejected {
                inject.injected = true;
                inject.confirm_gen = confirm_gen;
            }
        }
    }

    /// Handles `_x.ai/queue/changed` on the turn's own session: records a
    /// newly running prompt id belonging to this turn (the initial prompt
    /// before it completes, or a wake/interject-fallback turn after), clears
    /// it from `owed`, cancels wake and shell deadlines while running, binds
    /// the matching steer when an `interject-fallback-*` turn starts, and
    /// marks the turn's initial model call in flight.
    fn on_queue_changed(&mut self, params: &Map<String, Value>) {
        let Some(r) = params
            .get("runningPromptId")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        else {
            return;
        };
        if self.running.as_deref() == Some(r)
            || self.ended_prompts.contains(r)
            || self.pending_wake_failure.is_some()
        {
            return;
        }
        let is_wake = is_wake_prompt_id(r);
        if self.initial_completed() {
            if !is_wake {
                // Ignore a separate queued `session/prompt` id.
                return;
            }
        } else if is_wake {
            // A stray pre-prompt fallback turn does not belong to our prompt.
            return;
        } else if self.initial_prompt_id.is_none() {
            self.initial_prompt_id = Some(r.to_owned());
        }
        self.running = Some(r.to_owned());
        self.open_tools.clear();
        self.owed.remove(r);
        self.wake_deadline = None;
        self.shell_wait = ShellWait::Idle;
        if r.starts_with("interject-fallback-") {
            let running_text = params.get("runningText").and_then(Value::as_str);
            self.bind_fallback_steers(r, running_text);
        }
        self.model_call_inflight = true;
    }

    /// Binds at most one unbound steer to a starting `interject-fallback-*`
    /// turn: matches `running_text` first (preferring `injected`, then
    /// `acknowledged`, then earliest), falling back to the single earliest
    /// unbound entry only when `running_text` is absent or unmatched.
    fn bind_fallback_steers(&mut self, prompt_id: &str, running_text: Option<&str>) {
        let mut candidates: Vec<(u64, &str, bool, bool)> = self
            .pending_steers
            .iter()
            .filter(|s| s.fallback_prompt.is_none())
            .map(|s| (s.id, s.text.as_str(), s.injected, s.acknowledged))
            .collect();
        for inject in &self.pending_injects {
            if !inject.rejected
                && inject.fallback_prompt.is_none()
                && !self.pending_steers.iter().any(|s| s.id == inject.id)
            {
                candidates.push((
                    inject.id,
                    inject.text.as_str(),
                    inject.injected,
                    inject.acknowledged,
                ));
            }
        }
        let pick = |iter: &[&(u64, &str, bool, bool)]| -> Option<u64> {
            iter.iter()
                .find(|(_, _, injected, _)| *injected)
                .or_else(|| iter.iter().find(|(_, _, _, acked)| *acked))
                .or_else(|| iter.first())
                .map(|(id, _, _, _)| *id)
        };
        let bound_id = running_text
            .and_then(|rt| {
                let matched: Vec<_> = candidates.iter().filter(|(_, t, _, _)| *t == rt).collect();
                pick(&matched)
            })
            .or_else(|| {
                let all: Vec<_> = candidates.iter().collect();
                pick(&all)
            });
        let Some(id) = bound_id else {
            return;
        };
        self.wait_steers.remove(&id);
        for steer in &mut self.pending_steers {
            if steer.id == id {
                steer.injected = true;
                steer.confirm_gen = None;
                steer.fallback_prompt = Some(prompt_id.to_owned());
            }
        }
        for inject in &mut self.pending_injects {
            if inject.id == id && !inject.rejected {
                inject.injected = true;
                inject.confirm_gen = None;
                inject.fallback_prompt = Some(prompt_id.to_owned());
            }
        }
    }

    fn confirm_fallback(&mut self, prompt_id: Option<&str>) {
        let Some(id) = prompt_id.or(self.running.as_deref()) else {
            return;
        };
        self.pending_steers
            .retain(|s| s.fallback_prompt.as_deref() != Some(id));
        self.pending_injects
            .retain(|p| p.rejected || p.fallback_prompt.as_deref() != Some(id));
    }

    /// Records a background command's wait class from `task_backgrounded`.
    fn on_task_backgrounded(&mut self, update: &Map<String, Value>) {
        let Some(task_id) = update
            .get("task_id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        else {
            return;
        };
        let kind = match update.get("background_reason").and_then(Value::as_str) {
            Some("requested") => BgCommandKind::Requested,
            _ => BgCommandKind::Timeout,
        };
        if !self.tasks.contains_key(task_id) && matches!(self.shell_wait, ShellWait::Expired) {
            self.shell_wait = ShellWait::Idle;
        }
        self.task_kinds.insert(task_id.to_owned(), kind);
        self.tasks.insert(task_id.to_owned(), kind);
        self.sync_shell_deadline();
    }

    /// Updates `tasks` authoritatively from a `background_tasks` snapshot.
    /// If a previously-tracked task appears as `"completed"` or `"failed"`
    /// before its `task_completed` notification arrives, owes its wake under
    /// the 1 s grace so a pending wake is never cut off.
    fn on_background_tasks(&mut self, update: &Map<String, Value>) -> Vec<Event> {
        let mut running_tasks = BTreeMap::new();
        let mut completed_ids = Vec::new();
        if let Some(list) = update.get("tasks").and_then(Value::as_array) {
            for item in list {
                let Some(id) = item
                    .get("task_id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                else {
                    continue;
                };
                match item.get("status").and_then(Value::as_str) {
                    Some("running") => {
                        let kind = self
                            .task_kinds
                            .get(id)
                            .copied()
                            .unwrap_or(BgCommandKind::Timeout);
                        running_tasks.insert(id.to_owned(), kind);
                    }
                    Some("completed" | "failed") if self.tasks.contains_key(id) => {
                        completed_ids.push(id.to_owned());
                    }
                    _ => {}
                }
            }
        }
        self.tasks = running_tasks;
        for id in completed_ids {
            self.owe(&format!("task-completed-{id}"));
        }
        self.sync_shell_deadline();
        self.check_settle()
    }

    /// Removes a completed background command and records its promised wake.
    fn on_task_completed(&mut self, update: &Map<String, Value>) -> Vec<Event> {
        let task_id = update
            .get("task_snapshot")
            .and_then(|s| s.get("task_id"))
            .and_then(Value::as_str)
            .or_else(|| update.get("task_id").and_then(Value::as_str))
            .filter(|s| !s.is_empty());
        if let Some(id) = task_id {
            self.tasks.remove(id);
            match update.get("will_wake").and_then(Value::as_bool) {
                Some(true) => self.owe(&format!("task-completed-{id}")),
                Some(false) => {
                    self.owed.remove(&format!("task-completed-{id}"));
                    self.arm_wake_deadline();
                }
                None => {}
            }
            self.sync_shell_deadline();
            return self.check_settle();
        }
        Vec::new()
    }

    fn on_auto_compact_completed(&mut self, update: &Map<String, Value>, line: &str) -> Vec<Event> {
        let before = update.get("tokens_before").and_then(Value::as_u64);
        let after = update.get("tokens_after").and_then(Value::as_u64);
        let (Some(tokens_before), Some(tokens_after)) = (before, after) else {
            return vec![degraded(line)];
        };
        self.compactions.push(Compaction {
            tokens_before,
            tokens_after,
            trigger: None,
        });
        Vec::new()
    }

    fn on_response_completed(&mut self, update: &Map<String, Value>, line: &str) -> Vec<Event> {
        let mut events = self.flush();
        self.confirm_fallback(None);
        self.clear_transient_faults();
        self.model_call_gen += 1;
        self.model_call_inflight = false;
        let new_gen = self.model_call_gen;
        let confirmed: BTreeSet<u64> = self
            .pending_steers
            .iter()
            .filter(|s| s.injected && s.confirm_gen.is_some_and(|g| new_gen > g))
            .map(|s| s.id)
            .chain(
                self.pending_injects
                    .iter()
                    .filter(|p| {
                        !p.rejected && p.injected && p.confirm_gen.is_some_and(|g| new_gen > g)
                    })
                    .map(|p| p.id),
            )
            .collect();
        if !confirmed.is_empty() {
            self.pending_steers.retain(|s| !confirmed.contains(&s.id));
            self.pending_injects
                .retain(|p| p.rejected || !confirmed.contains(&p.id));
            for id in &confirmed {
                self.wait_steers.remove(id);
            }
        }
        match update.get("usage").and_then(Value::as_object) {
            Some(usage) => {
                let count = |key: &str| usage.get(key).and_then(Value::as_u64).unwrap_or(0);
                self.occupancy = Some(count("input_tokens") + count("cache_read_input_tokens"));
            }
            None => events.push(degraded(line)),
        }
        events
    }

    /// Handles a `tool_call` update: opens the tool pair, records its id in
    /// `open_tools`, and ends the in-flight model call window while the tool
    /// runs.
    fn on_tool_call(&mut self, update: &Map<String, Value>, line: &str) -> Vec<Event> {
        let mut events = self.flush();
        match acp::tool_call_event(update, tool_name) {
            Some(event) => {
                self.confirm_fallback(None);
                self.current_reply().tool();
                if let Some(call_id) = update
                    .get("toolCallId")
                    .and_then(Value::as_str)
                    .filter(|id| !id.is_empty())
                {
                    self.open_tools.insert(call_id.to_owned());
                }
                self.model_call_inflight = false;
                self.note_progress(false);
                events.push(event);
            }
            None => events.push(degraded(line)),
        }
        events
    }

    /// Handles a `tool_call_update`: closes terminal tools in `open_tools` and
    /// marks the next model call in flight when the last open tool completes
    /// during a running turn.
    fn on_tool_call_update(&mut self, update: &Map<String, Value>, line: &str) -> Vec<Event> {
        let mut events = self.flush();
        if matches!(
            update.get("status").and_then(Value::as_str),
            Some("completed" | "failed" | "cancelled")
        ) && let Some(call_id) = update
            .get("toolCallId")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
        {
            let was_non_empty = !self.open_tools.is_empty();
            self.open_tools.remove(call_id);
            if was_non_empty
                && self.open_tools.is_empty()
                && !self.interrupted
                && (self.phase == AcpPhase::Active || self.running.is_some())
            {
                self.model_call_inflight = true;
            }
        }
        match acp::tool_update(update, command_end) {
            ToolUpdate::Finished(event) => events.push(*event),
            ToolUpdate::Silent => {}
            ToolUpdate::Outside => events.push(degraded(line)),
        }
        events
    }

    /// One of the turn's own session updates.
    fn on_update(&mut self, update: &Map<String, Value>, line: &str) -> Vec<Event> {
        if self.pending_wake_failure.is_some() {
            return Vec::new();
        }
        match update.get("sessionUpdate").and_then(Value::as_str) {
            Some("agent_message_chunk") => {
                let Some(text) = acp::chunk_text(update) else {
                    return vec![degraded(line)];
                };
                self.note_progress(true);
                self.current_reply().text(text);
                self.runs.push_text(text)
            }
            Some("agent_thought_chunk") => {
                let Some(text) = acp::chunk_text(update) else {
                    return vec![degraded(line)];
                };
                self.note_progress(true);
                self.flush_runs(Some(text))
            }
            Some("tool_call_delta_chunk") => {
                self.note_progress(true);
                Vec::new()
            }
            Some(
                "user_message_chunk"
                | "pending_interaction"
                | "interaction_resolved"
                | "auto_compact_started",
            ) => Vec::new(),
            Some("auto_compact_completed") => self.on_auto_compact_completed(update, line),
            Some("auto_compact_failed") => {
                let raw = update
                    .get("reason")
                    .or_else(|| update.get("message"))
                    .or_else(|| update.get("error"))
                    .and_then(Value::as_str)
                    .unwrap_or("compaction failed");
                vec![Event::Log(Log {
                    level: "warn".to_owned(),
                    message: format!("grok auto_compact_failed: {}", scrub_grok_text(raw)),
                })]
            }
            Some("background_tasks") => self.on_background_tasks(update),
            Some("task_backgrounded") => {
                self.on_task_backgrounded(update);
                Vec::new()
            }
            Some("task_completed") => self.on_task_completed(update),
            Some(kind) if CHATTER_UPDATES.contains(&kind) => Vec::new(),
            Some("subagent_spawned") => self.on_subagent_spawned(update, line),
            Some("subagent_progress") => self.on_subagent_progress(update, line),
            Some("subagent_finished") => self.on_subagent_finished(update, line),
            Some("tool_call") => self.on_tool_call(update, line),
            Some("tool_call_update") => self.on_tool_call_update(update, line),
            Some("response_completed") => self.on_response_completed(update, line),
            Some("turn_completed") => self.on_turn_completed(update),
            Some("retry_state") => self.on_retry_state(update),
            Some("available_commands_update") => {
                let mut events = self.flush();
                events.extend(toolset_check(update));
                let count = update
                    .get("availableCommands")
                    .and_then(Value::as_array)
                    .map_or(0, Vec::len);
                events.push(Event::Log(Log {
                    level: "info".to_owned(),
                    message: format!("grok available_commands_update: {count} commands"),
                }));
                events
            }
            _ => {
                let mut events = self.flush();
                events.push(degraded(line));
                events
            }
        }
    }

    /// Handles `turn_completed` on the turn's own session: initial prompt
    /// cross-check, wake/steer usage accumulation, wake-error survival
    /// after an answer, active-wake cancellation, and settle checks.
    fn on_turn_completed(&mut self, update: &Map<String, Value>) -> Vec<Event> {
        let prompt_id = update
            .get("prompt_id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty());
        let stop_reason = update.get("stop_reason").and_then(Value::as_str);
        let mut events = Vec::new();
        let completed_id = prompt_id
            .map(str::to_owned)
            .or_else(|| self.running.clone());
        if let Some(pid) = completed_id.as_deref() {
            if !self.ended_prompts.insert(pid.to_owned()) {
                if self.running.as_deref() == Some(pid) {
                    self.running = None;
                }
                return events;
            }
            self.owed.remove(pid);
        } else if self.initial_completed() {
            return events;
        }
        let is_wake = prompt_id.is_some_and(is_wake_prompt_id);
        let is_initial = if self.initial_completed() {
            false
        } else if is_wake {
            if self.running.as_deref() == prompt_id {
                self.running = None;
            }
            return events;
        } else {
            if self.initial_prompt_id.is_none() {
                self.initial_prompt_id = prompt_id.map(str::to_owned);
            }
            prompt_id.is_none() || self.initial_prompt_id.as_deref() == prompt_id
        };
        if !is_initial && !is_wake && prompt_id.is_some() {
            return events;
        }
        events.extend(self.flush());
        if self.running.is_none() || prompt_id.is_none() || self.running.as_deref() == prompt_id {
            self.running = None;
        }
        self.model_call_inflight = false;
        self.open_tools.clear();
        for steer in &mut self.pending_steers {
            steer.confirm_gen = None;
        }
        for inject in &mut self.pending_injects {
            inject.confirm_gen = None;
        }

        if is_initial {
            self.phase = AcpPhase::InitialCompleted;
            self.announced_stop = stop_reason.map(str::to_owned);
            self.announced_usage = update.get("usage").cloned();
            if !matches!(stop_reason, Some("error" | "rate_limit")) && update.get("error").is_none()
            {
                self.clear_transient_faults();
            } else {
                self.classify_turn_error(stop_reason, update);
            }
            for steer in &self.pending_steers {
                if steer.acknowledged {
                    self.wait_steers.insert(steer.id);
                }
            }
            for inject in &self.pending_injects {
                if !inject.rejected && inject.acknowledged {
                    self.wait_steers.insert(inject.id);
                }
            }
            if !self.has_background_work() {
                events.extend(self.close_gate());
            }
            return events;
        }

        events.extend(self.on_wake_completed(completed_id.as_deref(), stop_reason, update));
        events
    }

    /// Handles completion of a wake or `interject-fallback-*` turn.
    fn on_wake_completed(
        &mut self,
        prompt_id: Option<&str>,
        stop_reason: Option<&str>,
        update: &Map<String, Value>,
    ) -> Vec<Event> {
        let mut events = Vec::new();
        if let Some(usage) = update.get("usage").and_then(Value::as_object) {
            let folded = fold_acp_usage(usage);
            self.wake_usage = Some(match &self.wake_usage {
                Some(prev) => add_usage(prev, &folded),
                None => folded,
            });
            self.refresh_usage();
        }
        self.wake_final_bytes = 0;
        let category = update
            .get("cancellationCategory")
            .or_else(|| update.get("_meta")?.get("cancellationCategory"))
            .and_then(Value::as_str);
        let cause = match stop_reason {
            Some("cancelled") => self.acp_stop("cancelled", category, true),
            Some("end_turn") | None if self.interrupted => StopCause::Interrupted,
            Some("end_turn") => self.wake_reply.cause(),
            Some("error" | "rate_limit") => StopCause::Error,
            other => model_stop(other),
        };
        let reply = std::mem::take(&mut self.wake_reply);
        let fallback = prompt_id.is_some_and(|id| id.starts_with("interject-fallback-"));
        let terminal = self.interrupted || self.reply == Reply::Empty || fallback;
        if cause == StopCause::Error && terminal {
            self.classify_turn_error(stop_reason, update);
        } else {
            self.clear_transient_faults();
        }
        if cause == StopCause::Completed {
            self.confirm_fallback(prompt_id);
            self.reply = reply;
            if let Some(last) = self.wake_finals.back() {
                self.outcome.final_text = Some(last.text.clone());
            }
            events.extend(self.wake_finals.drain(..).map(Event::AgentText));
        } else {
            self.wake_finals.clear();
            let scrubbed = update
                .get("error")
                .map(|e| rpc_error_info(e).0)
                .or_else(|| {
                    update
                        .get("agent_result")
                        .and_then(Value::as_str)
                        .map(scrub_grok_text)
                })
                .unwrap_or_else(|| format!("{cause:?}"));
            events.push(Event::Log(Log {
                level: "warn".to_owned(),
                message: format!("grok wake turn failed: {scrubbed}"),
            }));
            if terminal {
                if self.has_prompt_result() {
                    events.extend(self.stop_turn(cause));
                } else {
                    self.pending_wake_failure = Some(cause);
                    events.extend(self.close_gate());
                }
                return events;
            }
        }
        self.arm_wake_deadline();
        self.sync_shell_deadline();
        events.extend(self.check_settle());
        events
    }

    fn stop_turn(&mut self, cause: StopCause) -> Vec<Event> {
        set_stop(&mut self.outcome, cause);
        self.phase = AcpPhase::Over;
        self.wake_deadline = None;
        self.shell_wait = ShellWait::Idle;
        self.cancel_deadline = None;
        self.close_gate()
    }

    /// Maps `retry_state` updates per cause: only `error_type == "rate_limited"`
    /// or `is_rate_limited == true` raises `rate_limit`; inline 503/529 raises
    /// `overload`; any other cause clears earlier transient signals. All detail
    /// text is scrubbed before logging or storing.
    fn on_retry_state(&mut self, update: &Map<String, Value>) -> Vec<Event> {
        let kind = update.get("type").and_then(Value::as_str).unwrap_or("");
        let error_type = update.get("error_type").and_then(Value::as_str);
        let is_rate_limited = update
            .get("is_rate_limited")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let raw_detail = if kind == "failed" {
            update
                .get("message")
                .or_else(|| update.get("reason"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("engine retry failed")
        } else {
            update
                .get("reason")
                .or_else(|| update.get("message"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("engine retrying")
        };
        let detail = scrub_grok_text(raw_detail);
        let rate_limited = error_type == Some("rate_limited") || is_rate_limited;
        if rate_limited {
            self.set_rate_limit(detail.clone());
        } else if matches!(inline_http_status(raw_detail), Some(503 | 529)) {
            self.set_overload(detail.clone());
        } else {
            self.outcome.rate_limit = None;
            self.outcome.overload = None;
        }
        let mut message = if rate_limited {
            format!("grok rate limited: {detail}")
        } else if kind == "failed" {
            format!("grok retry failed: {detail}")
        } else {
            format!("grok retrying: {detail}")
        };
        if let (Some(attempt), Some(max_retries)) = (
            update.get("attempt").and_then(Value::as_u64),
            update.get("max_retries").and_then(Value::as_u64),
        ) {
            let _ = write!(message, " (attempt {attempt} of {max_retries})");
        }
        vec![Event::Log(Log {
            level: "warn".to_owned(),
            message,
        })]
    }

    /// Drops the outstanding-ask record an `interaction_resolved`
    /// update closes, matched on `tool_call_id`. The engine's own ask
    /// timeout sends no cancellation for the outstanding request, so
    /// this is the only close signal short of the terminal set; a
    /// resolution arriving later targets a dead id and drops. The ids of
    /// its unanswered entries go to the caller, which expires them.
    fn note_interaction_resolved(&mut self, params: Option<&Map<String, Value>>) {
        let resolved = params
            .and_then(|p| p.get("update"))
            .filter(|u| {
                u.get("sessionUpdate").and_then(Value::as_str) == Some("interaction_resolved")
            })
            .and_then(|u| u.get("tool_call_id"))
            .and_then(Value::as_str);
        if let Some(tool_call_id) = resolved {
            for ask in self
                .asks
                .extract_if(.., |ask| ask.tool_call_id == tool_call_id)
            {
                let open = ask.entries.into_iter().filter(|e| e.answer.is_none());
                self.closed_questions.extend(open.map(|e| e.question_id));
            }
        }
    }

    /// A `subagent_spawned` notification: opens the native node keyed
    /// by the child session id, named from `description`, with the
    /// frame's `model`, and starts its task record with the
    /// `subagent_type`. The child runs from the spawn, so the node
    /// opens live.
    fn on_subagent_spawned(&mut self, update: &Map<String, Value>, line: &str) -> Vec<Event> {
        let Some(key) = subagent_key(update) else {
            return vec![degraded(line)];
        };
        self.kids.insert(key.clone());
        self.sync_shell_deadline();
        let text = |field: &str| {
            update
                .get(field)
                .and_then(Value::as_str)
                .filter(|value| !value.is_empty())
                .map(str::to_owned)
        };
        let description = text("description");
        self.native_ops.push(NativeOp::Open {
            key: key.clone(),
            parent: None,
            name: description.clone(),
            model: text("model"),
            phase_index: None,
            phase_title: None,
            transcript: None,
            turn_live: true,
            steerable: false,
        });
        self.native_ops.push(NativeOp::Update {
            key: key.clone(),
            update: TaskUpdate {
                agent_id: String::new(),
                task_id: key,
                phase: TaskPhase::Started,
                call_id: None,
                status: text("subagent_type"),
                description,
                summary: None,
                usage: None,
            },
        });
        Vec::new()
    }

    /// A `subagent_progress` notification: the child's token, tool,
    /// and duration figures ride a node-attributed task update.
    fn on_subagent_progress(&mut self, update: &Map<String, Value>, line: &str) -> Vec<Event> {
        let Some(key) = subagent_key(update) else {
            return vec![degraded(line)];
        };
        self.native_ops.push(NativeOp::Update {
            key: key.clone(),
            update: TaskUpdate {
                agent_id: String::new(),
                task_id: key,
                phase: TaskPhase::Updated,
                call_id: None,
                status: None,
                description: None,
                summary: None,
                usage: Some(subagent_usage(update, "tool_call_count")),
            },
        });
        Vec::new()
    }

    /// A `subagent_finished` notification closes the node: `completed`
    /// maps through carrying `output`, and any other status closes it
    /// failed with the engine's status string.
    fn on_subagent_finished(&mut self, update: &Map<String, Value>, line: &str) -> Vec<Event> {
        let (Some(key), Some(status)) = (
            subagent_key(update),
            update
                .get("status")
                .and_then(Value::as_str)
                .filter(|status| !status.is_empty()),
        ) else {
            return vec![degraded(line)];
        };
        let output = update
            .get("output")
            .and_then(Value::as_str)
            .filter(|output| !output.is_empty())
            .map(str::to_owned);
        self.native_ops.push(NativeOp::Update {
            key: key.clone(),
            update: TaskUpdate {
                agent_id: String::new(),
                task_id: key.clone(),
                phase: TaskPhase::Finished,
                call_id: None,
                status: Some(status.to_owned()),
                description: None,
                summary: output.clone(),
                usage: Some(subagent_usage(update, "tool_calls")),
            },
        });
        let end = if status == "completed" {
            NativeEnd::Completed { message: output }
        } else {
            NativeEnd::Failed {
                cause: StopCause::Error,
                message: status.to_owned(),
            }
        };
        self.kids.remove(&key);
        if update
            .get("will_wake")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            self.owe(&format!("subagent-completed-{key}"));
        }
        self.sync_shell_deadline();
        let events = self.check_settle();
        self.native_ops.push(NativeOp::Close { key, end });
        events
    }

    /// A frame after the settled turn: teardown-window stragglers and
    /// anything a late steer fabricates never reopen it. Other
    /// sessions' frames and status chatter stay untyped; everything
    /// else degrades to log and settles nothing.
    fn post_settle(&self, record: &Map<String, Value>, line: &str) -> Vec<Event> {
        let params = record.get("params").and_then(Value::as_object);
        if self.foreign_session(params) || is_chatter(record) || answers_engine_request(record) {
            return Vec::new();
        }
        vec![degraded(line)]
    }

    /// Whether a frame belongs to a session other than the turn's own.
    /// Frames arriving before a session is bound read as the turn's.
    fn foreign_session(&self, params: Option<&Map<String, Value>>) -> bool {
        let (Some(own), Some(session)) = (
            self.outcome.engine_session.as_deref(),
            params
                .and_then(|p| p.get("sessionId"))
                .and_then(Value::as_str),
        ) else {
            return false;
        };
        session != own
    }
}

impl TurnParser for GrokAcpParser {
    fn feed_line(&mut self, line: &str) -> Vec<Event> {
        let events = match serde_json::from_str::<Value>(line) {
            Ok(Value::Object(record)) => {
                if self.is_over() {
                    self.post_settle(&record, line)
                } else {
                    match acp::inbound(&record) {
                        Some(Inbound::Request { id, method, params }) => {
                            self.on_client_request(id, params, method, line)
                        }
                        Some(Inbound::Notification { method, params }) => {
                            self.on_notification(method, params, line)
                        }
                        Some(Inbound::Response { id }) => self.on_response(id, &record, line),
                        None if answers_engine_request(&record) => Vec::new(),
                        None => vec![degraded(line)],
                    }
                }
            }
            _ => vec![degraded(line)],
        };
        fit_grok_events(events)
    }

    fn feed_stderr_line(&mut self, line: &str) -> Vec<Event> {
        // The drive's stderr is a tracing channel: lines scrub bodies
        // and credentials, surface as warn logs, and never classify.
        let stripped = strip_ansi(line);
        let line = stripped.trim();
        if line.is_empty() {
            return Vec::new();
        }
        let Some(shown) = scrub_grok_stderr_line(&mut self.stderr_lines, line) else {
            return Vec::new();
        };
        vec![Event::Log(Log {
            level: "warn".to_owned(),
            message: format!("grok stderr: {shown}"),
        })]
    }

    fn engine_session(&self) -> Option<String> {
        self.outcome.engine_session.clone()
    }

    fn occupancy(&self) -> Option<u64> {
        self.occupancy
    }

    fn steer(&mut self, step: u64, message: &str) -> bool {
        self.push_interject(STEER_ID_BASE + step, message, format!("ladder step {step}"))
    }

    fn steered(&self) -> u64 {
        self.steered
    }

    fn steer_text(&mut self, text: &str) -> bool {
        if !self.gate_open
            || self.is_over()
            || self.interrupted
            || self.outcome.engine_session.is_none()
        {
            return false;
        }
        self.injects += 1;
        let id = INJECT_ID_BASE + self.injects;
        let index = self.inject_calls;
        self.inject_calls += 1;
        self.pending_injects.push(PendingInject {
            index,
            id,
            text: text.to_owned(),
            acknowledged: false,
            injected: false,
            confirm_gen: None,
            fallback_prompt: None,
            rejected: false,
        });
        self.push_interject(id, text, "injected text".to_owned())
    }

    fn unconfirmed_steers(&self) -> Vec<usize> {
        self.pending_injects.iter().map(|p| p.index).collect()
    }

    fn interrupt(&mut self) -> bool {
        if self.is_over() {
            return false;
        }
        let Some(session) = self.outcome.engine_session.clone() else {
            return false;
        };
        self.interrupted = true;
        // Idle in background wait: close stdin immediately instead of
        // sending `session/cancel` (which leaves background commands running).
        if self.has_prompt_result() && self.running.is_none() {
            self.clear_transient_faults();
            self.phase = AcpPhase::Over;
            self.wake_deadline = None;
            self.shell_wait = ShellWait::Idle;
            self.cancel_deadline = None;
            self.gate_open = false;
            self.asks.clear();
            set_stop(&mut self.outcome, StopCause::Interrupted);
            return true;
        }
        self.pending_stdin.push(acp::cancel(&session));
        if self.has_prompt_result() && self.cancel_deadline.is_none() {
            self.cancel_deadline = Some(Instant::now() + CANCEL_WAIT);
        }
        true
    }

    fn deadline(&self) -> Option<Instant> {
        if self.is_over() {
            return None;
        }
        [
            self.cancel_deadline,
            self.wake_deadline,
            self.shell_wait.deadline(),
        ]
        .into_iter()
        .flatten()
        .min()
    }

    fn on_deadline(&mut self) -> Vec<Event> {
        if self.is_over() {
            self.cancel_deadline = None;
            self.wake_deadline = None;
            self.shell_wait = ShellWait::Idle;
            return Vec::new();
        }
        let now = Instant::now();
        let mut events = Vec::new();
        if self.cancel_deadline.is_some_and(|at| at <= now) {
            self.clear_transient_faults();
            events.extend(self.stop_turn(StopCause::Interrupted));
            return fit_grok_events(events);
        }
        if self.wake_deadline.is_some_and(|at| at <= now) {
            self.wake_deadline = None;
            self.owed.clear();
            self.wait_steers.clear();
        }
        if self.shell_wait.deadline().is_some_and(|at| at <= now) {
            self.shell_wait =
                if self.has_prompt_result() && self.running.is_none() && self.kids.is_empty() {
                    ShellWait::Expired
                } else {
                    ShellWait::Idle
                };
        }
        events.extend(self.check_settle());
        fit_grok_events(events)
    }

    fn background_wait(&self) -> bool {
        self.phase == AcpPhase::Settling
            && self.running.is_none()
            && !self.interrupted
            && (!self.kids.is_empty()
                || !self.tasks.is_empty()
                || !self.owed.is_empty()
                || !self.wait_steers.is_empty())
    }

    fn answer_waiting(&self) -> bool {
        self.reply != Reply::Empty
            && self.has_prompt_result()
            && self.running.is_none()
            && !self.interrupted
            && !matches!(
                self.outcome.end,
                Some(TurnEnd::Failed | TurnEnd::Interrupted)
            )
            && self.wait_steers.is_empty()
    }

    fn take_stdin(&mut self) -> Vec<String> {
        if self.prompt_delivery == PromptDelivery::Queued {
            self.prompt_delivery = PromptDelivery::Written;
        }
        std::mem::take(&mut self.pending_stdin)
    }

    fn take_native_ops(&mut self) -> Vec<NativeOp> {
        std::mem::take(&mut self.native_ops)
            .into_iter()
            .map(fit_grok_op)
            .collect()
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
        let Some(index) = self
            .asks
            .iter()
            .position(|ask| ask.entries.iter().any(|entry| entry.question_id == id))
        else {
            return false;
        };
        let ask = &mut self.asks[index];
        for entry in &mut ask.entries {
            if entry.question_id == id {
                entry.answer = Some(answer_channel(answers.get(&entry.text)));
            }
        }
        // The reply goes once every entry has resolved: one accepted
        // frame, its map keyed by the request's own question texts -
        // the engine validates neither keys nor values.
        if ask.entries.iter().all(|entry| entry.answer.is_some()) {
            let ask = self.asks.swap_remove(index);
            let mut answers = Map::new();
            for entry in ask.entries {
                answers.insert(entry.text, Value::String(entry.answer.unwrap_or_default()));
            }
            self.pending_stdin.push(acp::reply(
                &ask.request_id,
                json!({"outcome": "accepted", "answers": answers}),
            ));
        }
        true
    }

    fn expire_question(&mut self, id: &str) -> bool {
        let Some(index) = self
            .asks
            .iter()
            .position(|ask| ask.entries.iter().any(|entry| entry.question_id == id))
        else {
            return false;
        };
        // One entry's expiry cancels the whole request: the reply
        // completes the tool with a declined message and the turn runs
        // on to `end_turn`.
        let ask = self.asks.swap_remove(index);
        self.pending_stdin
            .push(acp::reply(&ask.request_id, json!({"outcome": "cancelled"})));
        true
    }

    fn turn_over(&self) -> bool {
        self.is_over()
    }

    fn finish(mut self: Box<Self>) -> TurnOutcome {
        if self.outcome.end.is_none()
            && let Some(cause) = self.pending_wake_failure
        {
            if let Some(usage) = self.announced_usage.as_ref().and_then(Value::as_object) {
                self.initial_usage = Some(fold_acp_usage(usage));
                self.refresh_usage();
            }
            set_stop(&mut self.outcome, cause);
        }
        if self.prompt_delivery != PromptDelivery::Written
            && self.outcome.end != Some(TurnEnd::Completed)
        {
            self.outcome.input_undelivered = true;
        }
        if self.answer_waiting()
            && self.outcome.stopped_commands.is_none()
            && !self.tasks.is_empty()
        {
            self.outcome.stopped_commands = u32::try_from(self.tasks.len()).ok();
        }
        fit_grok_outcome(self.outcome)
    }
}

/// The node key of a `subagent_*` notification: `subagent_id`, which
/// equals the child session id.
fn subagent_key(update: &Map<String, Value>) -> Option<String> {
    update
        .get("subagent_id")
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())
        .map(str::to_owned)
}

/// The task-usage figures of a `subagent_*` notification; the tool
/// counter's field name differs between progress and finish.
fn subagent_usage(update: &Map<String, Value>, tools_field: &str) -> TaskUsage {
    let count = |field: &str| update.get(field).and_then(Value::as_u64).unwrap_or(0);
    TaskUsage {
        tokens: count("tokens_used"),
        tool_uses: count(tools_field),
        duration_ms: count("duration_ms"),
    }
}

/// The one channel an answer rides back to the engine: a freeform
/// answer is its text, an option answer its selected labels - a
/// multi-select still one string - with an `other` entry joining them.
fn answer_channel(answer: Option<&Value>) -> String {
    let Some(answer) = answer else {
        return String::new();
    };
    if let Some(text) = answer.get("text").and_then(Value::as_str) {
        return text.to_owned();
    }
    let mut parts: Vec<&str> = answer
        .get("selected")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    if let Some(other) = answer.get("other").and_then(Value::as_str) {
        parts.push(other);
    }
    parts.join(", ")
}

/// Checks an `available_commands_update`'s `_meta.tools` inventory
/// against [`WATCHED_TOOLSET`]: a divergence surfaces as one `log`
/// warning naming the delta, and never classifies, fails, or delays a
/// turn. An update without the inventory checks nothing.
fn toolset_check(update: &Map<String, Value>) -> Option<Event> {
    let tools: Vec<&str> = update
        .get("_meta")
        .and_then(|m| m.get("tools"))
        .and_then(Value::as_array)?
        .iter()
        .filter_map(Value::as_str)
        .collect();
    let missing: Vec<&str> = WATCHED_TOOLSET
        .iter()
        .copied()
        .filter(|name| !tools.contains(name))
        .collect();
    let unexpected: Vec<&str> = tools
        .iter()
        .copied()
        .filter(|name| !WATCHED_TOOLSET.contains(name))
        .collect();
    if missing.is_empty() && unexpected.is_empty() {
        return None;
    }
    let mut delta = Vec::new();
    if !missing.is_empty() {
        delta.push(format!("missing {missing:?}"));
    }
    if !unexpected.is_empty() {
        delta.push(format!("unexpected {unexpected:?}"));
    }
    Some(Event::Log(Log {
        level: "warn".to_owned(),
        message: format!(
            "grok watched toolset diverges from the baseline: {}",
            delta.join("; ")
        ),
    }))
}

/// Whether a drive frame is post-settle status chatter or drive bookkeeping.
fn is_chatter(record: &Map<String, Value>) -> bool {
    match record.get("method").and_then(Value::as_str) {
        Some("session/update" | "_x.ai/session_notification" | "_x.ai/session/update") => record
            .get("params")
            .and_then(|p| p.get("update"))
            .and_then(|u| u.get("sessionUpdate"))
            .and_then(Value::as_str)
            .is_some_and(|kind| {
                CHATTER_UPDATES.contains(&kind)
                    || matches!(
                        kind,
                        "background_tasks" | "task_backgrounded" | "task_completed"
                    )
            }),
        Some(method) => {
            CHATTER_METHODS.contains(&method)
                || matches!(
                    method,
                    "_x.ai/queue/changed" | "_x.ai/task_backgrounded" | "_x.ai/task_completed"
                )
        }
        None => false,
    }
}

/// Whether a frame is a response to a request the drive never issued.
/// Drive requests carry integer ids, so a string id belongs to the
/// engine's own internal traffic, such as `skills-reload`; the raw log
/// keeps it.
fn answers_engine_request(record: &Map<String, Value>) -> bool {
    !record.contains_key("method") && record.get("id").is_some_and(Value::is_string)
}

/// The normalized tool name of a drive `tool_call` update. The stable
/// name rides `_meta["x.ai/tool"].name` - `title` starts as the raw
/// name and mutates to a display string on later updates.
fn tool_name(update: &Map<String, Value>) -> Option<String> {
    update
        .get("_meta")
        .and_then(|m| m.get("x.ai/tool"))
        .and_then(|t| t.get("name"))
        .and_then(Value::as_str)
        .or_else(|| update.get("title").and_then(Value::as_str))
        .filter(|name| !name.is_empty())
        .map(normalize_tool)
}

/// The command end in a completed tool's `rawOutput`: a terminal
/// command's is typed `Bash` and carries its exit code. The field names
/// are identical on the exec line and the drive update.
fn command_end(raw_output: &Value) -> Option<CommandEnd> {
    (raw_output.get("type").and_then(Value::as_str) == Some("Bash")).then(|| CommandEnd {
        exit_code: raw_output.get("exit_code").and_then(Value::as_i64),
    })
}

/// The normalized tool name of an exec `tool_call` record.
fn exec_tool_name(record: &Map<String, Value>) -> Option<String> {
    record
        .get("toolName")
        .and_then(Value::as_str)
        .map(normalize_tool)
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
            tokio::fs::write(
                profile.path().join(AUTH_FILE),
                r#"{"https://auth.x.ai::client":{"expires_at":"2099-01-01T00:00:00Z","refresh_token":"tok"}}"#,
            )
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

    #[tokio::test(start_paused = true)]
    async fn an_empty_auth_file_fails_a_clean_login_exit() {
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
        // Leftover `{}` written by a refused refresh before login runs.
        tokio::fs::write(profile.path().join(AUTH_FILE), "{}")
            .await
            .expect("leftover empty auth file");
        let mut ch = login_channels();
        let sandbox = SandboxId::new("sb1");

        let flow = login_exec(&env, &sandbox, profile.path(), &ch.sink, &ch.cancel);
        let feeder = async {
            let prompt = ch.prompts.recv().await.expect("a prompt");
            assert!(prompt.url.is_some());
        };
        let (result, ()) = tokio::join!(flow, feeder);
        assert!(
            result.is_err(),
            "empty auth.json without a scope entry must not pass login"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn freshly_written_empty_auth_file_fails_login_on_both_exit_codes() {
        for exit_code in [0, 1] {
            let killed = Arc::new(AtomicBool::new(false));
            let handle = ScriptedLoginExec {
                chunks: VecDeque::from([
                    (Duration::ZERO, TEST_BURST),
                    (Duration::from_secs(2), "auth refused\n"),
                ]),
                eof_after_script: true,
                exit_code,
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
                tokio::fs::write(profile.path().join(AUTH_FILE), "{}")
                    .await
                    .expect("empty auth file write");
            };
            let (result, ()) = tokio::join!(flow, feeder);
            assert!(
                result.is_err(),
                "freshly written {{}} must fail login on exit {exit_code}"
            );
            assert!(
                !killed.load(Ordering::SeqCst),
                "empty auth.json must not arm CredentialsSettled grace on exit {exit_code}"
            );
        }
    }

    #[tokio::test(start_paused = true)]
    async fn freshly_written_empty_auth_file_does_not_settle_polling_wait() {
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

        let flow = login_exec(&env, &sandbox, profile.path(), &ch.sink, &ch.cancel);
        let feeder = async {
            let prompt = ch.prompts.recv().await.expect("a prompt");
            assert!(prompt.url.is_some());
            tokio::fs::write(profile.path().join(AUTH_FILE), "{}")
                .await
                .expect("empty auth file write");
            // Wait well past credential poll + exit grace: must not settle.
            tokio::time::sleep(LOGIN_CREDENTIAL_POLL * 4 + LOGIN_EXIT_GRACE * 2).await;
            ch.cancel.cancel();
        };
        let (result, ()) = tokio::join!(flow, feeder);
        let msg = error_message(&result.expect_err("cancelled after empty auth write"));
        assert!(msg.contains("cancelled"), "{msg}");
    }

    #[tokio::test(start_paused = true)]
    async fn login_failure_scrubs_http_bodies_and_credentials_from_last_line() {
        let secret = "xai-top-secret-token-99999";
        let raw_burst = format!(
            "{TEST_BURST}Unauthorized (401) from https://auth.x.ai/oauth2/device: {{\"error\":\"denied\",\"token\":\"{secret}\"}}\n"
        );
        let leaked: &'static str = Box::leak(raw_burst.into_boxed_str());
        let killed = Arc::new(AtomicBool::new(false));
        let handle = ScriptedLoginExec {
            chunks: VecDeque::from([(Duration::ZERO, leaked)]),
            eof_after_script: true,
            exit_code: 1,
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
        let msg = error_message(&result.expect_err("login should fail"));
        assert!(msg.contains("exit 1"), "{msg}");
        assert!(
            !msg.contains(secret),
            "credential leaked into login error: {msg}"
        );
        assert!(
            !msg.contains("{\"error\""),
            "raw HTTP body leaked into login error: {msg}"
        );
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
