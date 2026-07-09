//! The claude engine adapter: builds `claude -p` turn execs and
//! normalizes the CLI's stream-json output.
//!
//! Turns run headless with the tool allowlist and `--permission-mode
//! dontAsk`, so native tools execute without prompts; `Task`,
//! `AskUserQuestion`, and `ExitPlanMode` are disallowed so subagents and
//! questions go through the harness helpers. The prompt rides on stdin.
//!
//! First turns mint a fresh session id and pass it as `--session-id`, so
//! the engine session is known from the exec's argv before the stream
//! confirms it; the parser re-harvests the id from every streamed message
//! that carries one, which is the authoritative source.

use std::collections::BTreeMap;
use std::fmt;
use std::fmt::Write as _;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio_util::sync::CancellationToken;

use super::{
    AuthStatus, Engine, EngineError, EngineId, ExecSpec, HealthReport, LoginCtx, LoginFlow,
    LoginInputs, LoginPromptDetail, LoginSink, ModelInfo, Profile, RateLimitSignal, Sandbox,
    SteerFiles, TurnEnd, TurnOutcome, TurnParser, TurnSpec, TurnUsage, UsageInfo, degraded,
    rfc3339_utc,
};
use crate::egress::EgressPolicy;
use crate::egress::proxy::EgressProxy;
use crate::image::cache::BinaryCache;
use crate::sandbox::{
    BindMount, ExecChunk, ExecHandle, MountMode, SandboxDriver, SandboxError, SandboxId,
    SandboxSpec,
};
use crate::wire::{
    AgentReasoning, AgentText, EngineAttempt, Event, Log, ToolFinished, ToolStarted, error_chain,
};

/// The claude CLI's fixed path inside the sandbox: the pinned version's
/// cache directory mounts read-only at `/ctx/engine-bin/claude`.
const BIN: &str = "/ctx/engine-bin/claude/claude";

/// Where the shim's net bridge proxies egress inside the sandbox.
const PROXY_URL: &str = "http://127.0.0.1:18080";

/// Tools removed from the model's context outright.
const DISALLOWED_TOOLS: &str = "Task,AskUserQuestion,ExitPlanMode";

/// Native tools granted permission to run without prompts.
const ALLOWED_TOOLS: &str = "Bash,Read,Write,Edit,Glob,Grep,WebSearch,WebFetch,TodoWrite";

/// The shim binary baked into the sandbox image; the steer hook command
/// executes it directly.
const SHIM_BIN: &str = "/usr/local/bin/ctx-shim";

/// Where the session run dir mounts in the sandbox: the steer files'
/// in-container home.
const SOCK_MOUNT: &str = "/ctx/sock";

/// The credential artifact a login writes into the profile.
const CREDENTIALS_FILE: &str = ".credentials.json";

/// The hosts a login flow's OAuth exchange may reach: the disposable
/// login sandbox's whole egress allowlist.
const AUTH_DOMAINS: [&str; 5] = [
    "claude.com",
    "platform.claude.com",
    "claude.ai",
    "console.anthropic.com",
    "api.anthropic.com",
];

/// The output line carrying a login URL, printed on startup and again
/// after each rejected code, so every occurrence re-prompts the
/// operator.
const URL_MARKER: &str = "If the browser didn't open, visit: ";

/// What the operator is told alongside each login URL.
const LOGIN_INSTRUCTIONS: &str = "Open the link, authorize, then paste the code below.";

/// The provider's OAuth usage endpoint: the quota source behind the
/// CLI's own `/usage` screen. Undocumented; community-mapped and may
/// change without notice, so callers get the payload unnormalized.
const USAGE_URL: &str = "https://api.anthropic.com/api/oauth/usage";

/// The beta header the OAuth endpoints require.
const OAUTH_BETA: &str = "oauth-2025-04-20";

/// The usage endpoint buckets requests by `User-Agent`: a `claude-code/*`
/// agent gets the CLI's generous limit, anything else an aggressively
/// rate-limited bucket that returns persistent 429s. The version is read
/// from a turn's init line ([`ClaudeEngine::cli_version`]); this bootstrap
/// value stands in only until the first turn reports the real one.
const FALLBACK_CLI_VERSION: &str = "2.1.205";

/// Connect and total bounds on a usage request.
const USAGE_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const USAGE_TIMEOUT: Duration = Duration::from_secs(30);

/// How long a fetched usage report is served from cache before a profile
/// is refetched. The background poller refreshes each logged-in profile
/// once per window, spreading the requests across it; `usage` reads serve
/// the cached value within it. Also the console's refresh cadence.
pub(crate) const USAGE_WINDOW: Duration = Duration::from_mins(5);

/// Least gap between two outbound usage requests. All callers pass
/// through one gate, so concurrent reads and the poller fetch one at a
/// time, spaced, instead of hitting the rate-limited endpoint at once.
const USAGE_MIN_SPACING: Duration = Duration::from_millis(750);

/// The context window for `[1m]` model names.
const WINDOW_1M: u64 = 1_000_000;

/// The context window for every other model name.
const WINDOW_DEFAULT: u64 = 200_000;

/// The claude engine adapter.
#[derive(Debug, Clone, Default)]
pub struct ClaudeEngine {
    /// Model string to context window in tokens, matched exactly; the
    /// `[1m]` rule covers unmatched names.
    windows: BTreeMap<String, u64>,
    /// The wiring login flows run against; without it login is
    /// unsupported.
    login: Option<LoginEnv>,
    /// Overrides [`USAGE_URL`]; tests point it at a local origin.
    usage_url: Option<String>,
    /// Serializes and caches usage requests across all clones so the
    /// endpoint is never hit concurrently or faster than it allows.
    usage_gate: Arc<UsageGate>,
    /// The claude CLI version last reported on a turn's init line, shared
    /// across clones. Drives the usage `User-Agent`; `None` until the
    /// first turn, when [`FALLBACK_CLI_VERSION`] stands in.
    cli_version: Arc<std::sync::Mutex<Option<String>>>,
}

/// The shared throttle behind [`ClaudeEngine::usage`]: one request at a
/// time, spaced by [`USAGE_MIN_SPACING`], with a per-profile cache read
/// back within [`USAGE_WINDOW`]. The mutex is `tokio`'s because the
/// guarded section awaits the network call - that is what serializes
/// callers.
#[derive(Debug, Default)]
struct UsageGate {
    inner: tokio::sync::Mutex<GateState>,
}

#[derive(Debug, Default)]
struct GateState {
    /// Last good report per profile key, with the instant it was fetched.
    cache: std::collections::HashMap<String, (std::time::Instant, UsageInfo)>,
    /// When the last outbound request started, for spacing.
    last_call: Option<std::time::Instant>,
}

impl ClaudeEngine {
    /// Builds the claude adapter.
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds the adapter with a model-to-window map from
    /// `[engines.claude].windows`.
    pub fn with_windows(windows: BTreeMap<String, u64>) -> Self {
        Self {
            windows,
            ..Self::default()
        }
    }

    /// Arms login flows with the core wiring they run against.
    #[must_use]
    pub fn with_login(mut self, env: LoginEnv) -> Self {
        self.login = Some(env);
        self
    }

    /// Points usage requests at `url` instead of the provider endpoint.
    #[doc(hidden)]
    #[must_use]
    pub fn with_usage_url(mut self, url: String) -> Self {
        self.usage_url = Some(url);
        self
    }

    /// Refreshes one profile's usage regardless of cache freshness,
    /// storing the result on success and leaving the cached value in
    /// place on error. The background poller drives this; a rate-limited
    /// profile therefore keeps its last good reading.
    #[doc(hidden)]
    pub async fn refresh_usage(&self, p: &Profile) -> Result<(), EngineError> {
        let key = p.dir.to_string_lossy().into_owned();
        let credentials = p.dir.join(CREDENTIALS_FILE);
        let mut state = self.usage_gate.inner.lock().await;
        self.spaced_fetch(&mut state, &key, &credentials)
            .await
            .map(|_| ())
    }

    /// Applies the min-spacing, fetches, and stores on success. The gate
    /// lock is held (passed as `state`) so callers serialize; only a
    /// success touches the cache.
    async fn spaced_fetch(
        &self,
        state: &mut GateState,
        key: &str,
        credentials: &Path,
    ) -> Result<UsageInfo, EngineError> {
        if let Some(last) = state.last_call
            && let Some(wait) = USAGE_MIN_SPACING.checked_sub(last.elapsed())
        {
            tokio::time::sleep(wait).await;
        }
        state.last_call = Some(std::time::Instant::now());
        let info = self.fetch_usage(credentials).await?;
        state
            .cache
            .insert(key.to_owned(), (std::time::Instant::now(), info.clone()));
        Ok(info)
    }

    /// One usage request against the provider, uncached and ungated: the
    /// gate in [`usage`](Engine::usage) owns caching and serialization.
    async fn fetch_usage(&self, credentials: &Path) -> Result<UsageInfo, EngineError> {
        let token = read_access_token(credentials).await?;
        crate::harness::ensure_tls_provider();
        let client = reqwest::Client::builder()
            .connect_timeout(USAGE_CONNECT_TIMEOUT)
            .timeout(USAGE_TIMEOUT)
            .build()
            .map_err(|e| failed(format!("http client failed: {e}")))?;
        let url = self.usage_url.as_deref().unwrap_or(USAGE_URL);
        let version = self
            .cli_version
            .lock()
            .ok()
            .and_then(|v| v.clone())
            .unwrap_or_else(|| FALLBACK_CLI_VERSION.to_owned());
        let response = client
            .get(url)
            .bearer_auth(token)
            .header("anthropic-beta", OAUTH_BETA)
            .header(reqwest::header::USER_AGENT, format!("claude-code/{version}"))
            .send()
            .await
            .map_err(|e| failed(format!("usage request failed: {e}")))?;
        let status = response.status();
        if status == reqwest::StatusCode::UNAUTHORIZED || status == reqwest::StatusCode::FORBIDDEN {
            return Err(failed(format!(
                "usage request refused ({status}); the access token is stale - run a turn or log in again"
            )));
        }
        if !status.is_success() {
            return Err(failed(format!("usage request answered {status}")));
        }
        let body = response
            .bytes()
            .await
            .map_err(|e| failed(format!("usage response failed: {e}")))?;
        let detail: Value = serde_json::from_slice(&body)
            .map_err(|_| failed("usage response is not json".to_owned()))?;
        Ok(UsageInfo {
            detail,
            fetched_at: now_unix_ms(),
        })
    }
}

/// The core wiring a login flow's disposable sandbox is built from.
#[derive(Clone)]
pub struct LoginEnv {
    pub driver: Arc<dyn SandboxDriver>,
    /// The sandbox image tag.
    pub image: String,
    /// The host engine-binary cache.
    pub binaries: Arc<BinaryCache>,
    /// The pinned claude version.
    pub version: String,
    /// The egress proxy the flow's auth-domain listener binds through.
    pub proxy: Arc<EgressProxy>,
    /// The state directory per-flow run dirs are created under.
    pub state_dir: PathBuf,
}

impl fmt::Debug for LoginEnv {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoginEnv")
            .field("image", &self.image)
            .field("version", &self.version)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl Engine for ClaudeEngine {
    fn id(&self) -> EngineId {
        EngineId::new("claude")
    }

    fn provider_domains(&self) -> Vec<String> {
        [
            "api.anthropic.com",
            "claude.ai",
            "platform.claude.com",
            "downloads.claude.ai",
        ]
        .map(str::to_owned)
        .to_vec()
    }

    fn turn_command(&self, t: &TurnSpec) -> ExecSpec {
        let mut argv: Vec<String> = [
            BIN,
            "-p",
            "--output-format",
            "stream-json",
            "--verbose",
            "--include-partial-messages",
        ]
        .map(str::to_owned)
        .to_vec();
        // A stored id that is not a UUID cannot be resumed; the turn
        // starts a fresh engine session and the parser harvests its id.
        if let Some(session) = t.engine_session.as_deref().filter(|s| is_uuid(s)) {
            argv.push("--resume".to_owned());
            argv.push(session.to_owned());
        } else {
            argv.push("--session-id".to_owned());
            argv.push(uuid_v4());
        }
        argv.extend(
            [
                "--disallowedTools",
                DISALLOWED_TOOLS,
                "--allowedTools",
                ALLOWED_TOOLS,
                "--permission-mode",
                "dontAsk",
                "--setting-sources",
                "",
                "--model",
                &t.model,
            ]
            .map(str::to_owned),
        );
        if let Some(effort) = &t.effort {
            argv.push("--effort".to_owned());
            argv.push(effort.clone());
        }
        if let Some(prologue) = &t.prologue {
            argv.push("--append-system-prompt".to_owned());
            argv.push(prologue.clone());
        }
        // The one exception to `--setting-sources ""`: the host-authored
        // steer settings file registering the ladder's delivery hook.
        if let Some(settings) = &t.steer_settings {
            argv.push("--settings".to_owned());
            argv.push(settings.clone());
        }
        if let Some(max_turns) = t.max_turns {
            argv.push("--max-turns".to_owned());
            argv.push(max_turns.to_string());
        }
        if let Some(budget) = t.max_budget_usd {
            argv.push("--max-budget-usd".to_owned());
            argv.push(budget.to_string());
        }
        ExecSpec::Sandbox {
            argv,
            env: claude_env(),
            cwd: Some("/workspace".to_owned()),
            stdin: Some(t.prompt.clone()),
            interactive: false,
            tty: false,
        }
    }

    fn parser(&self) -> Box<dyn TurnParser> {
        Box::new(ClaudeParser {
            version_sink: Some(Arc::clone(&self.cli_version)),
            ..ClaudeParser::default()
        })
    }

    fn context_window(&self, model: &str) -> Option<u64> {
        if let Some(window) = self.windows.get(model) {
            return Some(*window);
        }
        Some(if model.ends_with("[1m]") {
            WINDOW_1M
        } else {
            WINDOW_DEFAULT
        })
    }

    fn steer_files(&self, agent: &str) -> Option<SteerFiles> {
        // Per-agent names, greppable in the run dir: the settings file
        // registers a PostToolUse hook whose command carries the agent's
        // state and ack container paths in argv, so the shim needs no
        // environment and no agent-matching logic.
        let settings_name = format!("ladder-{agent}.settings.json");
        let state_name = format!("ladder-{agent}.state.json");
        let ack_name = format!("ladder-{agent}.ack.json");
        let command = format!("{SHIM_BIN} hook {SOCK_MOUNT}/{state_name} {SOCK_MOUNT}/{ack_name}");
        let settings = json!({
            "hooks": {
                "PostToolUse": [{
                    "matcher": "*",
                    "hooks": [{"type": "command", "command": command}],
                }],
            },
        })
        .to_string();
        Some(SteerFiles {
            settings_container: format!("{SOCK_MOUNT}/{settings_name}"),
            settings_name,
            settings,
            state_name,
            ack_name,
        })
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
            .ensure("claude", &env.version, |line| {
                tracing::debug!(line, "login binary fetch");
            })
            .await
            .map_err(|e| EngineError::Failed {
                message: error_chain(&e),
            })?;
        let profile_dir = l.profile.dir.clone();
        let events = l.events;
        let mut input = l.input;
        let cancel = l.cancel;
        Ok(LoginFlow {
            task: Box::pin(async move {
                run_login_flow(
                    &env,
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
        let path = p.dir.join(CREDENTIALS_FILE);
        let bytes = match tokio::fs::read(&path).await {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(AuthStatus::Unauthenticated);
            }
            Err(_) => {
                return Err(EngineError::Failed {
                    message: format!("cannot read {}", path.display()),
                });
            }
        };
        // Only the expiry is parsed; token values never leave the file,
        // and the parse error is not propagated because serde messages
        // can quote file content.
        let Ok(creds) = serde_json::from_slice::<CredentialsFile>(&bytes) else {
            return Err(EngineError::Failed {
                message: format!("{} is not valid json", path.display()),
            });
        };
        let Some(oauth) = creds.claude_ai_oauth else {
            return Ok(AuthStatus::Unauthenticated);
        };
        let lapsed = matches!(oauth.expires_at, Some(expires_at) if expires_at <= now_unix_ms());
        // A lapsed access token is still usable when a refresh token is
        // present: claude renews it in place on next use. Only a lapsed
        // token with no refresh token needs a fresh login.
        let has_refresh = oauth.refresh_token.is_some_and(|t| !t.is_empty());
        Ok(match (lapsed, has_refresh) {
            (true, false) => AuthStatus::Expired,
            _ => AuthStatus::Authenticated,
        })
    }

    async fn models(&self) -> Result<Vec<ModelInfo>, EngineError> {
        Err(unsupported("models"))
    }

    async fn usage(&self, p: &Profile) -> Result<UsageInfo, EngineError> {
        let key = p.dir.to_string_lossy().into_owned();
        let credentials = p.dir.join(CREDENTIALS_FILE);
        // Holding the gate across the fetch is deliberate: callers queue
        // here instead of hitting the endpoint together.
        let mut state = self.usage_gate.inner.lock().await;
        if let Some((at, info)) = state.cache.get(&key)
            && at.elapsed() < USAGE_WINDOW
        {
            return Ok(info.clone());
        }
        match self.spaced_fetch(&mut state, &key, &credentials).await {
            Ok(info) => Ok(info),
            // A rate-limited or stale refetch still serves the last good
            // reading; the error surfaces only when nothing was cached.
            Err(e) => match state.cache.get(&key) {
                Some((_, info)) => Ok(info.clone()),
                None => Err(e),
            },
        }
    }

    async fn health(&self, _s: &dyn Sandbox) -> Result<HealthReport, EngineError> {
        Err(unsupported("health"))
    }
}

fn unsupported(op: &str) -> EngineError {
    EngineError::Unsupported { op: op.to_owned() }
}

fn failed(message: String) -> EngineError {
    EngineError::Failed { message }
}

/// Reads the profile's OAuth access token. The value goes only into the
/// Authorization header of a provider request; it is never logged, and
/// parse errors are reported without serde detail because those messages
/// can quote file content.
async fn read_access_token(path: &Path) -> Result<String, EngineError> {
    let bytes = match tokio::fs::read(path).await {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(failed(format!(
                "no credentials at {}; log the profile in first",
                path.display()
            )));
        }
        Err(_) => return Err(failed(format!("cannot read {}", path.display()))),
    };
    let Ok(creds) = serde_json::from_slice::<CredentialsToken>(&bytes) else {
        return Err(failed(format!("{} is not valid json", path.display())));
    };
    creds
        .claude_ai_oauth
        .and_then(|oauth| oauth.access_token)
        .filter(|token| !token.is_empty())
        .ok_or_else(|| {
            failed(format!(
                "{} carries no access token; log the profile in first",
                path.display()
            ))
        })
}

fn login_failed(message: impl Into<String>) -> EngineError {
    EngineError::Failed {
        message: message.into(),
    }
}

/// The env every claude exec gets: the profile as home, the loopback
/// proxy bridge, and the disabled autoupdater.
fn claude_env() -> Vec<(String, String)> {
    [
        ("CLAUDE_CONFIG_DIR", "/ctx/profile/claude"),
        ("HTTP_PROXY", PROXY_URL),
        ("HTTPS_PROXY", PROXY_URL),
        ("NO_PROXY", "127.0.0.1,localhost"),
        ("DISABLE_AUTOUPDATER", "1"),
        ("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1"),
    ]
    .map(|(k, v)| (k.to_owned(), v.to_owned()))
    .to_vec()
}

/// Runs one login flow end to end: an egress listener scoped to the
/// auth domains, a disposable sandbox with the profile and pinned
/// binary mounted, the interactive `claude auth login` exec, and
/// unconditional teardown of all three on every path - including a
/// caller that drops this future mid-flight.
#[doc(hidden)]
pub async fn run_login_flow(
    env: &LoginEnv,
    binary_dir: &Path,
    profile_dir: &Path,
    events: &LoginSink,
    input: &mut LoginInputs,
    cancel: &CancellationToken,
) -> Result<Option<String>, EngineError> {
    let flow = format!("login-{}", uuid_v4());
    let run_dir = env.state_dir.join("login").join(&flow);
    tokio::fs::create_dir_all(&run_dir)
        .await
        .map_err(|e| login_failed(format!("cannot create {}: {e}", run_dir.display())))?;
    // The production socket scheme: a world-connectable proxy socket
    // confined by an owner-only run dir.
    let _ = tokio::fs::set_permissions(&run_dir, std::fs::Permissions::from_mode(0o700)).await;
    let mut guard = FlowCleanup {
        driver: Arc::clone(&env.driver),
        proxy: Arc::clone(&env.proxy),
        flow: flow.clone(),
        run_dir: run_dir.clone(),
        sandbox: None,
        done: false,
    };
    let result = {
        let guard = &mut guard;
        async move {
            let policy = EgressPolicy::new(AUTH_DOMAINS.map(str::to_owned));
            env.proxy
                .serve_session(&flow, &run_dir, policy)
                .await
                .map_err(|e| login_failed(error_chain(&e)))?;
            let mut spec = SandboxSpec::new(&env.image, &flow, "login");
            spec.memory_mib = 512;
            spec.extra_labels
                .push(("ctx.login".to_owned(), "claude".to_owned()));
            spec.mounts = vec![
                BindMount {
                    host: profile_dir.to_owned(),
                    container: "/ctx/profile/claude".to_owned(),
                    mode: MountMode::ReadWrite,
                },
                BindMount {
                    host: binary_dir.to_owned(),
                    container: "/ctx/engine-bin/claude".to_owned(),
                    mode: MountMode::ReadOnly,
                },
                BindMount {
                    host: run_dir.clone(),
                    container: SOCK_MOUNT.to_owned(),
                    mode: MountMode::ReadWrite,
                },
            ];
            let id = env
                .driver
                .create(&spec)
                .await
                .map_err(|e| login_failed(error_chain(&e)))?;
            guard.sandbox = Some(id.clone());
            login_exec(env, &id, profile_dir, events, input, cancel).await
        }
    }
    .await;
    guard.settle().await;
    result
}

/// A login flow's host footprint, torn down exactly once: the graceful
/// path awaits [`FlowCleanup::settle`], and a future dropped mid-flight
/// (an aborted driver task) is caught by `Drop`.
struct FlowCleanup {
    driver: Arc<dyn SandboxDriver>,
    proxy: Arc<EgressProxy>,
    flow: String,
    run_dir: PathBuf,
    sandbox: Option<SandboxId>,
    done: bool,
}

impl FlowCleanup {
    /// The inline teardown: destroys the sandbox, stops the egress
    /// listener, and removes the run dir, so the flow's result is only
    /// returned once its footprint is gone. Every step is idempotent,
    /// so a settle cut off mid-way is finished by `Drop`.
    async fn settle(mut self) {
        if let Some(id) = self.sandbox.clone() {
            let _ = self.driver.destroy(&id).await;
            self.sandbox = None;
        }
        self.proxy.stop_session(&self.flow).await;
        let _ = tokio::fs::remove_dir_all(&self.run_dir).await;
        self.done = true;
    }
}

impl Drop for FlowCleanup {
    fn drop(&mut self) {
        if self.done {
            return;
        }
        // Synchronous so it survives task abort; the dir holds only the
        // proxy socket.
        let _ = std::fs::remove_dir_all(&self.run_dir);
        let driver = Arc::clone(&self.driver);
        let proxy = Arc::clone(&self.proxy);
        let flow = std::mem::take(&mut self.flow);
        let sandbox = self.sandbox.take();
        // Detached by necessity: Drop cannot await. Outside a runtime
        // the process is exiting, and login containers stay discoverable
        // by their labels.
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                if let Some(id) = sandbox {
                    let _ = driver.destroy(&id).await;
                }
                proxy.stop_session(&flow).await;
            });
        }
    }
}

/// Runs the interactive login process and judges its end: exit 0 with
/// the credential file present is success, anything else fails with
/// the last code-free output line as detail.
async fn login_exec(
    env: &LoginEnv,
    id: &SandboxId,
    profile_dir: &Path,
    events: &LoginSink,
    input: &mut LoginInputs,
    cancel: &CancellationToken,
) -> Result<Option<String>, EngineError> {
    let spec = ExecSpec::Sandbox {
        argv: [BIN, "auth", "login"].map(str::to_owned).to_vec(),
        env: claude_env(),
        cwd: None,
        stdin: None,
        interactive: true,
        tty: false,
    };
    let mut handle = env
        .driver
        .exec(id, &spec)
        .await
        .map_err(|e| login_failed(error_chain(&e)))?;
    let outcome = drive_login_io(handle.as_mut(), events, input, cancel)
        .await
        .map_err(|e| login_failed(error_chain(&e)))?;
    let Some(code) = outcome.exit else {
        handle.kill().await;
        return Err(login_failed("login cancelled"));
    };
    let authenticated = tokio::fs::try_exists(profile_dir.join(CREDENTIALS_FILE))
        .await
        .unwrap_or(false);
    if code == 0 && authenticated {
        return Ok(None);
    }
    let mut message = format!("claude login failed (exit {code})");
    if let Some(line) = outcome.last_line {
        let _ = write!(message, ": {line}");
    }
    Err(login_failed(message))
}

/// How the interactive login process ended.
struct LoginIoOutcome {
    /// The exit code; `None` when the flow was cancelled mid-run.
    exit: Option<i64>,
    /// The last output line worth reporting: non-empty and free of
    /// every pasted code.
    last_line: Option<String>,
}

/// One step of the interaction loop, decided by whichever side speaks
/// first.
enum IoStep {
    Cancelled,
    Input(Option<String>),
    Chunk(Option<ExecChunk>),
}

/// Drives the login byte streams: scrapes each URL marker line into an
/// operator prompt, writes each pasted value to the process, and ends
/// at process EOF or cancellation. Pasted values never appear in the
/// reported line.
async fn drive_login_io(
    handle: &mut dyn ExecHandle,
    events: &LoginSink,
    input: &mut LoginInputs,
    cancel: &CancellationToken,
) -> Result<LoginIoOutcome, SandboxError> {
    let mut buf: Vec<u8> = Vec::new();
    let mut last_line = None;
    let mut submitted: Vec<String> = Vec::new();
    let mut awaiting = false;
    loop {
        let step = tokio::select! {
            () = cancel.cancelled() => IoStep::Cancelled,
            value = input.recv(), if awaiting => IoStep::Input(value),
            chunk = handle.next_chunk() => IoStep::Chunk(chunk?),
        };
        match step {
            // A closed input feed means the caller is gone; that is a
            // cancellation in all but name.
            IoStep::Cancelled | IoStep::Input(None) => {
                return Ok(LoginIoOutcome {
                    exit: None,
                    last_line,
                });
            }
            IoStep::Input(Some(code)) => {
                handle.write_stdin(format!("{code}\n").as_bytes()).await?;
                submitted.push(code);
                awaiting = false;
            }
            IoStep::Chunk(None) => {
                let exit = handle.wait().await?;
                return Ok(LoginIoOutcome {
                    exit: Some(exit),
                    last_line,
                });
            }
            IoStep::Chunk(Some(chunk)) => {
                buf.extend_from_slice(&chunk.bytes);
                while let Some(pos) = buf.iter().position(|b| *b == b'\n') {
                    let line: Vec<u8> = buf.drain(..=pos).collect();
                    let line = String::from_utf8_lossy(&line);
                    let line = line.trim();
                    if let Some(url) = line
                        .find(URL_MARKER)
                        .map(|at| &line[at + URL_MARKER.len()..])
                    {
                        events
                            .prompt(LoginPromptDetail {
                                url: Some(url.trim().to_owned()),
                                user_code: None,
                                instructions: LOGIN_INSTRUCTIONS.to_owned(),
                            })
                            .await;
                        awaiting = true;
                    }
                    if !line.is_empty() && !submitted.iter().any(|code| line.contains(code)) {
                        last_line = Some(line.to_owned());
                    }
                }
            }
        }
    }
}

/// The access token of `.credentials.json`, and nothing else.
#[derive(Deserialize)]
struct CredentialsToken {
    #[serde(rename = "claudeAiOauth")]
    claude_ai_oauth: Option<OauthToken>,
}

#[derive(Deserialize)]
struct OauthToken {
    #[serde(rename = "accessToken")]
    access_token: Option<String>,
}

/// The expiry field of `.credentials.json`, and nothing else.
#[derive(Deserialize)]
struct CredentialsFile {
    #[serde(rename = "claudeAiOauth")]
    claude_ai_oauth: Option<OauthExpiry>,
}

#[derive(Deserialize)]
struct OauthExpiry {
    /// Expiry as unix milliseconds.
    #[serde(rename = "expiresAt")]
    expires_at: Option<i64>,
    /// Present when the access token can be renewed in place; its value is
    /// never read, only tested for presence.
    #[serde(rename = "refreshToken")]
    refresh_token: Option<String>,
}

fn now_unix_ms() -> i64 {
    let since_epoch = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    i64::try_from(since_epoch.as_millis()).unwrap_or(i64::MAX)
}

/// The claude stream-json normalizer; one per turn.
///
/// Text deltas are emitted as non-final [`Event::AgentText`] frames as
/// they stream. Each assistant snapshot then emits one final frame per
/// text block carrying the block's complete text: the snapshot is the
/// truth, so the final frame backfills anything the delta stream dropped,
/// and callers that skip delta frames still see every message whole.
/// Thinking content surfaces once per block as [`Event::AgentReasoning`]
/// from the snapshot.
#[derive(Debug, Default)]
pub struct ClaudeParser {
    outcome: TurnOutcome,
    /// Tool calls already announced, by tool use id.
    tools_started: Vec<String>,
    /// The latest whole-conversation occupancy snapshot, from each
    /// assistant snapshot's `message.usage`.
    occupancy: Option<u64>,
    /// Whether the turn's realtime `turn.usage` readout has been emitted;
    /// it fires once, at the first `message_start` that carries usage.
    turn_usage_emitted: bool,
    /// Where a parsed `claude_code_version` is published so the usage
    /// `User-Agent` can track the running CLI; `None` for parsers built
    /// directly in tests.
    version_sink: Option<Arc<std::sync::Mutex<Option<String>>>>,
}

impl TurnParser for ClaudeParser {
    fn feed_line(&mut self, line: &str) -> Vec<Event> {
        let Ok(Value::Object(record)) = serde_json::from_str::<Value>(line) else {
            return vec![degraded(line)];
        };
        self.harvest_session(&record);
        match record.get("type").and_then(Value::as_str) {
            Some("system") => self.on_system(&record, line),
            Some("stream_event") => self.on_stream_event(&record, line),
            Some("assistant") => self.on_assistant(&record),
            Some("user") => on_user(&record),
            Some("result") => self.on_result(&record),
            Some("rate_limit_event") => self.on_rate_limit(&record),
            _ => vec![degraded(line)],
        }
    }

    fn engine_session(&self) -> Option<String> {
        self.outcome.engine_session.clone()
    }

    fn occupancy(&self) -> Option<u64> {
        self.occupancy
    }

    fn finish(self: Box<Self>) -> TurnOutcome {
        self.outcome
    }
}

impl ClaudeParser {
    /// Records the message's session id when it carries a valid one;
    /// every streamed message restates it, and the stream is the
    /// authoritative source.
    fn harvest_session(&mut self, record: &Map<String, Value>) {
        if let Some(session) = record.get("session_id").and_then(Value::as_str)
            && is_uuid(session)
        {
            self.outcome.engine_session = Some(session.to_owned());
        }
    }

    fn on_system(&mut self, record: &Map<String, Value>, line: &str) -> Vec<Event> {
        match record.get("subtype").and_then(Value::as_str) {
            Some("init") => {
                let model = record.get("model").and_then(Value::as_str).unwrap_or("?");
                let version = record
                    .get("claude_code_version")
                    .and_then(Value::as_str)
                    .unwrap_or("?");
                if version != "?"
                    && let Some(sink) = &self.version_sink
                    && let Ok(mut slot) = sink.lock()
                {
                    *slot = Some(version.to_owned());
                }
                let session = self.outcome.engine_session.as_deref().unwrap_or("?");
                vec![Event::Log(Log {
                    level: "info".to_owned(),
                    message: format!(
                        "claude init: model {model}, version {version}, session {session}"
                    ),
                })]
            }
            Some("api_retry") => {
                let attempt = record
                    .get("attempt")
                    .and_then(Value::as_u64)
                    .and_then(|n| u32::try_from(n).ok())
                    .unwrap_or(1);
                let error = record
                    .get("error")
                    .and_then(Value::as_str)
                    .unwrap_or("api retry")
                    .to_owned();
                // A retry driven by a rate limit flags the turn, so a turn
                // that then fails goes to the rate-limit policy; retries
                // for other transient errors stay engine-death material.
                if is_rate_limit_text(&error) {
                    self.outcome.rate_limit = Some(RateLimitSignal {
                        reset_unix: self.outcome.rate_limit.as_ref().and_then(|s| s.reset_unix),
                        detail: error.clone(),
                    });
                }
                let mut detail = error;
                if let Some(delay) = record.get("delay_ms").and_then(Value::as_u64) {
                    let _ = write!(detail, " (retrying in {delay} ms)");
                }
                vec![Event::EngineRetrying(EngineAttempt {
                    agent_id: String::new(),
                    attempt,
                    detail,
                })]
            }
            // Request-cycle and thinking-budget telemetry; the raw log
            // keeps the payloads.
            Some("status" | "thinking_tokens") => Vec::new(),
            // Background-task lifecycle for the engine's own tool runs
            // (task_started, task_updated, task_notification, and future
            // family members); the raw log keeps the payloads.
            Some(subtype) if subtype.starts_with("task_") => Vec::new(),
            _ => vec![degraded(line)],
        }
    }

    fn on_assistant(&mut self, record: &Map<String, Value>) -> Vec<Event> {
        // Every assistant snapshot's message.usage carries the three
        // input-side counters; their sum is the conversation's occupancy,
        // a whole-conversation snapshot where the latest wins.
        if let Some(usage) = record
            .get("message")
            .and_then(|m| m.get("usage"))
            .and_then(Value::as_object)
        {
            let tokens = [
                "input_tokens",
                "cache_creation_input_tokens",
                "cache_read_input_tokens",
            ]
            .iter()
            .map(|field| usage.get(*field).and_then(Value::as_u64).unwrap_or(0))
            .sum();
            self.occupancy = Some(tokens);
        }
        let Some(content) = record
            .get("message")
            .and_then(|m| m.get("content"))
            .and_then(Value::as_array)
        else {
            return Vec::new();
        };
        let mut events = Vec::new();
        for block in content {
            match block.get("type").and_then(Value::as_str) {
                Some("text") => {
                    let text = block.get("text").and_then(Value::as_str).unwrap_or("");
                    if text.is_empty() {
                        continue;
                    }
                    self.outcome.final_text = Some(text.to_owned());
                    events.push(Event::AgentText(AgentText {
                        agent_id: String::new(),
                        text: text.to_owned(),
                        r#final: Some(true),
                    }));
                }
                Some("thinking") => {
                    let summary = block.get("thinking").and_then(Value::as_str).unwrap_or("");
                    if !summary.is_empty() {
                        events.push(Event::AgentReasoning(AgentReasoning {
                            agent_id: String::new(),
                            summary: summary.to_owned(),
                        }));
                    }
                }
                Some("tool_use") => {
                    let Some(id) = block.get("id").and_then(Value::as_str) else {
                        continue;
                    };
                    if self.tools_started.iter().any(|seen| seen == id) {
                        continue;
                    }
                    self.tools_started.push(id.to_owned());
                    let name = block.get("name").and_then(Value::as_str).unwrap_or("");
                    events.push(Event::ToolStarted(ToolStarted {
                        agent_id: String::new(),
                        call_id: id.to_owned(),
                        tool: normalize_tool(name),
                        args: block.get("input").cloned().unwrap_or(Value::Null),
                    }));
                }
                _ => {}
            }
        }
        events
    }

    fn on_result(&mut self, record: &Map<String, Value>) -> Vec<Event> {
        if let Some(text) = record.get("result").and_then(Value::as_str) {
            self.outcome.final_text = Some(text.to_owned());
        }
        self.outcome.usage = result_usage(record);
        self.outcome.end = Some(classify_result(record));
        Vec::new()
    }
}

impl ClaudeParser {
    fn on_stream_event(&mut self, record: &Map<String, Value>, line: &str) -> Vec<Event> {
        let Some(event) = record.get("event").and_then(Value::as_object) else {
            return vec![degraded(line)];
        };
        match event.get("type").and_then(Value::as_str) {
            Some("content_block_delta") => on_delta(event, line),
            Some("message_start") => self.on_message_start(event),
            // Block framing and message close carry no content of their own
            // (the assistant snapshots that follow are the truth), and ping
            // is the streaming API's empty keepalive.
            Some(
                "content_block_start"
                | "content_block_stop"
                | "message_delta"
                | "message_stop"
                | "ping",
            ) => Vec::new(),
            _ => vec![degraded(line)],
        }
    }

    /// The first `message_start` of the turn carries the input-side token
    /// count the instant generation begins. It is emitted once as a
    /// realtime `turn.usage` readout, summing the three input-side counters
    /// like the occupancy snapshot; a `message_start` without a usage
    /// object yields nothing and leaves the readout unarmed for a later one.
    fn on_message_start(&mut self, event: &Map<String, Value>) -> Vec<Event> {
        if self.turn_usage_emitted {
            return Vec::new();
        }
        let Some(usage) = event
            .get("message")
            .and_then(|m| m.get("usage"))
            .and_then(Value::as_object)
        else {
            return Vec::new();
        };
        let input_tokens = [
            "input_tokens",
            "cache_creation_input_tokens",
            "cache_read_input_tokens",
        ]
        .iter()
        .map(|field| usage.get(*field).and_then(Value::as_u64).unwrap_or(0))
        .sum();
        let output_tokens = usage
            .get("output_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        self.turn_usage_emitted = true;
        vec![Event::TurnUsage(crate::wire::TurnUsage {
            agent_id: String::new(),
            input_tokens,
            output_tokens,
        })]
    }
}

fn on_delta(event: &Map<String, Value>, line: &str) -> Vec<Event> {
    let Some(delta) = event.get("delta").and_then(Value::as_object) else {
        return vec![degraded(line)];
    };
    match delta.get("type").and_then(Value::as_str) {
        Some("text_delta") => {
            let text = delta.get("text").and_then(Value::as_str).unwrap_or("");
            if text.is_empty() {
                return Vec::new();
            }
            vec![Event::AgentText(AgentText {
                agent_id: String::new(),
                text: text.to_owned(),
                r#final: Some(false),
            })]
        }
        // Thinking surfaces from the snapshot; tool inputs arrive
        // complete in the snapshot; signatures carry no content.
        Some("thinking_delta" | "input_json_delta" | "signature_delta") => Vec::new(),
        _ => vec![degraded(line)],
    }
}

fn on_user(record: &Map<String, Value>) -> Vec<Event> {
    let Some(content) = record
        .get("message")
        .and_then(|m| m.get("content"))
        .and_then(Value::as_array)
    else {
        return Vec::new();
    };
    let mut events = Vec::new();
    for block in content {
        if block.get("type").and_then(Value::as_str) != Some("tool_result") {
            continue;
        }
        let Some(call_id) = block.get("tool_use_id").and_then(Value::as_str) else {
            continue;
        };
        let is_error = block
            .get("is_error")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let payload = block.get("content").cloned();
        let (result, error) = if is_error {
            (None, Some(flatten_text(payload.as_ref())))
        } else {
            (payload, None)
        };
        events.push(Event::ToolFinished(ToolFinished {
            call_id: call_id.to_owned(),
            ok: !is_error,
            result,
            error,
        }));
    }
    events
}

impl ClaudeParser {
    /// A non-allowed `rate_limit_event` is the authoritative rate-limit
    /// signal: it flags the turn for the rate-limit policy and carries the
    /// reset instant when the stream reports one.
    fn on_rate_limit(&mut self, record: &Map<String, Value>) -> Vec<Event> {
        let Some(info) = record.get("rate_limit_info").and_then(Value::as_object) else {
            return Vec::new();
        };
        let status = info.get("status").and_then(Value::as_str).unwrap_or("");
        if status == "allowed" {
            return Vec::new();
        }
        let kind = info
            .get("rateLimitType")
            .and_then(Value::as_str)
            .unwrap_or("unknown");
        let reset_unix = info.get("resetsAt").and_then(Value::as_i64);
        let mut message = format!("claude rate limit {status} ({kind})");
        if let Some(reset) = reset_unix.map(rfc3339_utc) {
            let _ = write!(message, ", resets at {reset}");
        }
        self.outcome.rate_limit = Some(RateLimitSignal {
            reset_unix,
            detail: message.clone(),
        });
        vec![Event::Log(Log {
            level: "warn".to_owned(),
            message,
        })]
    }
}

/// Whether an api error text describes a rate limit.
fn is_rate_limit_text(error: &str) -> bool {
    let error = error.to_lowercase();
    error.contains("rate limit")
        || error.contains("rate_limit")
        || error.contains("429")
        || error.contains("usage limit")
}

/// How the `result` line ends the turn. Success is its own subtype; the
/// rest is classified by curated error-text patterns, since the stream
/// reports interruptions and cancellations through the same error
/// subtypes as real failures.
fn classify_result(record: &Map<String, Value>) -> TurnEnd {
    let subtype = record.get("subtype").and_then(Value::as_str).unwrap_or("");
    if subtype == "success" {
        return TurnEnd::Completed;
    }
    let mut errors = String::new();
    if let Some(list) = record.get("errors").and_then(Value::as_array) {
        for entry in list {
            if let Some(text) = entry.as_str() {
                errors.push_str(text);
                errors.push(' ');
            }
        }
    }
    if let Some(text) = record.get("result").and_then(Value::as_str) {
        errors.push_str(text);
    }
    let errors = errors.to_lowercase();
    if errors.contains("interrupt") || errors.contains("cancel") {
        return TurnEnd::Interrupted;
    }
    if subtype == "error_during_execution"
        && record.get("is_error").and_then(Value::as_bool) == Some(false)
        && errors.contains("aborted")
    {
        return TurnEnd::Interrupted;
    }
    TurnEnd::Failed
}

/// The turn's usage from the `result` line: tokens from `usage` (or
/// summed from `modelUsage` when absent), cost from `total_cost_usd`.
fn result_usage(record: &Map<String, Value>) -> Option<TurnUsage> {
    let cost_usd = record.get("total_cost_usd").and_then(Value::as_f64);
    let tokens = record
        .get("usage")
        .and_then(Value::as_object)
        .map(|usage| {
            (
                usage
                    .get("input_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(0),
                usage
                    .get("output_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(0),
            )
        })
        .or_else(|| {
            let per_model = record.get("modelUsage")?.as_object()?;
            let mut input = 0;
            let mut output = 0;
            for usage in per_model.values() {
                input += usage
                    .get("inputTokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                output += usage
                    .get("outputTokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
            }
            Some((input, output))
        });
    match (tokens, cost_usd) {
        (Some((input_tokens, output_tokens)), cost_usd) => Some(TurnUsage {
            input_tokens,
            output_tokens,
            cost_usd,
        }),
        (None, Some(cost)) => Some(TurnUsage {
            input_tokens: 0,
            output_tokens: 0,
            cost_usd: Some(cost),
        }),
        (None, None) => None,
    }
}

/// A tool result's text, for error reporting: strings pass through,
/// content arrays concatenate their text blocks, anything else
/// serializes.
fn flatten_text(payload: Option<&Value>) -> String {
    match payload {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(blocks)) => blocks
            .iter()
            .filter_map(|b| b.get("text").and_then(Value::as_str))
            .collect(),
        Some(other) => other.to_string(),
        None => String::new(),
    }
}

/// Maps claude's native tool names onto the normalized vocabulary;
/// unknown names lowercase.
fn normalize_tool(name: &str) -> String {
    match name {
        "Bash" => "bash".to_owned(),
        "Read" => "read".to_owned(),
        "Write" => "write".to_owned(),
        "Edit" => "edit".to_owned(),
        "Glob" => "glob".to_owned(),
        "Grep" => "grep".to_owned(),
        "WebFetch" => "web_fetch".to_owned(),
        "WebSearch" => "web_search".to_owned(),
        "TodoWrite" => "todo_write".to_owned(),
        other => other.to_lowercase(),
    }
}

/// Whether a string has the 8-4-4-4-12 hex UUID shape.
pub fn is_uuid(s: &str) -> bool {
    let bytes = s.as_bytes();
    bytes.len() == 36
        && bytes.iter().enumerate().all(|(i, b)| match i {
            8 | 13 | 18 | 23 => *b == b'-',
            _ => b.is_ascii_hexdigit(),
        })
}

/// Mints a random version-4 UUID.
#[doc(hidden)]
pub fn uuid_v4() -> String {
    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes).expect("the OS randomness source should be available");
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    let mut hex = String::with_capacity(32);
    for b in bytes {
        let _ = write!(hex, "{b:02x}");
    }
    format!(
        "{}-{}-{}-{}-{}",
        &hex[0..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..32]
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn init_line_publishes_the_cli_version() {
        let engine = ClaudeEngine::default();
        let mut parser = engine.parser();
        parser.feed_line(
            r#"{"type":"system","subtype":"init","model":"haiku","claude_code_version":"9.9.9"}"#,
        );
        let seen = engine.cli_version.lock().expect("version lock").clone();
        assert_eq!(seen.as_deref(), Some("9.9.9"));
    }

    #[test]
    fn an_init_line_without_a_version_leaves_the_cell_unset() {
        let engine = ClaudeEngine::default();
        let mut parser = engine.parser();
        parser.feed_line(r#"{"type":"system","subtype":"init","model":"haiku"}"#);
        assert!(engine.cli_version.lock().expect("version lock").is_none());
    }
}
