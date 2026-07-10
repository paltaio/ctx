//! The codex engine adapter: builds `codex exec` turn execs and the
//! session-owned files codex reads from `CODEX_HOME`.
//!
//! Turns run headless with `--dangerously-bypass-approvals-and-sandbox`;
//! the ctx sandbox is the containment. The prompt rides on stdin behind
//! the trailing `-` argument, never argv. First turns pass `--cd
//! /workspace`; a resume must not (`codex exec resume` rejects the
//! flag) and runs in the recorded session's cwd. The harness prologue
//! has no exec flag: it rides the session-owned `CODEX_HOME/AGENTS.md`,
//! which codex merges as global instructions ahead of any workspace
//! `AGENTS.md`. The turn caps in [`TurnSpec`] have no `codex exec`
//! surface and stay off the argv.

use std::fmt::Write as _;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio_util::sync::CancellationToken;

use super::{
    AuthStatus, Engine, EngineError, EngineId, ExecSpec, HealthReport, IoStep, LoginCtx, LoginEnv,
    LoginFlow, LoginInputs, LoginIoOutcome, LoginPromptDetail, LoginSink, ModelInfo, Profile,
    Sandbox, SessionFile, TurnEnd, TurnOutcome, TurnParser, TurnSpec, TurnUsage, UsageInfo,
    degraded, failed, line_echoes_value, oauth_status, proxy_env, read_credentials_json,
    run_login_scaffold, unsupported,
};
use crate::sandbox::{ExecHandle, SandboxError, SandboxId};
use crate::wire::{AgentReasoning, AgentText, Event, Log, ToolFinished, ToolStarted, error_chain};

/// The codex CLI's fixed path inside the sandbox: the pinned version's
/// cache directory mounts read-only at `/ctx/engine-bin/codex`.
const BIN: &str = "/ctx/engine-bin/codex/codex";

/// The pinned settings every turn reads from `CODEX_HOME/config.toml`.
const CONFIG_TOML: &str = "web_search = \"cached\"\n";

/// The credential artifact a login writes into the profile.
const AUTH_FILE: &str = "auth.json";

/// The hosts a login flow's device or key exchange may reach: the
/// disposable login sandbox's whole egress allowlist.
const AUTH_DOMAINS: [&str; 3] = ["auth.openai.com", "api.openai.com", "chatgpt.com"];

/// What the operator is told alongside the device-auth URL and code.
const DEVICE_INSTRUCTIONS: &str =
    "Open the link, enter the code, and approve the login in the browser.";

/// What the operator is told on an API-key login.
const API_KEY_INSTRUCTIONS: &str = "Paste the API key below.";

/// The codex engine adapter.
#[derive(Debug, Clone, Default)]
pub struct CodexEngine {
    /// The wiring login flows run against; without it login is
    /// unsupported.
    login: Option<LoginEnv>,
}

impl CodexEngine {
    /// Builds the codex adapter.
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
impl Engine for CodexEngine {
    fn id(&self) -> EngineId {
        EngineId::new("codex")
    }

    fn provider_domains(&self) -> Vec<String> {
        ["api.openai.com", "chatgpt.com", "auth.openai.com"]
            .map(str::to_owned)
            .to_vec()
    }

    fn turn_command(&self, t: &TurnSpec) -> ExecSpec {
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
        // `-c` values parse as TOML; the quotes pin a string value.
        // Codex accepts minimal|low|medium|high|xhigh.
        if let Some(effort) = &t.effort {
            argv.push("-c".to_owned());
            argv.push(format!("model_reasoning_effort=\"{effort}\""));
        }
        // The trailing `-` takes the prompt from stdin.
        argv.push("-".to_owned());
        ExecSpec::Sandbox {
            argv,
            env: codex_env(),
            cwd: Some("/workspace".to_owned()),
            stdin: Some(t.prompt.clone()),
            interactive: false,
            tty: false,
        }
    }

    fn parser(&self) -> Box<dyn TurnParser> {
        Box::new(CodexParser::default())
    }

    fn session_files(&self, prologue: Option<&str>) -> Vec<SessionFile> {
        let mut files = vec![SessionFile {
            name: "config.toml".to_owned(),
            content: CONFIG_TOML.to_owned(),
        }];
        if let Some(prologue) = prologue {
            files.push(SessionFile {
                name: "AGENTS.md".to_owned(),
                content: prologue.to_owned(),
            });
        }
        files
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

    async fn models(&self) -> Result<Vec<ModelInfo>, EngineError> {
        Err(unsupported("models"))
    }

    async fn usage(&self, _p: &Profile) -> Result<UsageInfo, EngineError> {
        Err(unsupported("usage"))
    }

    async fn health(&self, _s: &dyn Sandbox) -> Result<HealthReport, EngineError> {
        Err(unsupported("health"))
    }
}

/// The env every codex exec gets: the profile as home and the loopback
/// proxy bridge.
fn codex_env() -> Vec<(String, String)> {
    let mut env = vec![("CODEX_HOME".to_owned(), "/ctx/profile/codex".to_owned())];
    env.extend(proxy_env());
    env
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
/// last key-free output line as detail.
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
        LoginMethod::DeviceAuth => drive_device_auth(handle.as_mut(), events, cancel).await,
        LoginMethod::ApiKey => drive_api_key(handle.as_mut(), events, input, cancel).await,
    }
    .map_err(|e| failed(error_chain(&e)))?;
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
/// silently until the browser approval, and nothing is typed back.
async fn drive_device_auth(
    handle: &mut dyn ExecHandle,
    events: &LoginSink,
    cancel: &CancellationToken,
) -> Result<LoginIoOutcome, SandboxError> {
    let mut buf: Vec<u8> = Vec::new();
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
                last_line = Some(line);
            }
        }
    }
}

/// Drives the API-key login: prompts for the key, writes the one pasted
/// value to the process's stdin, and waits for process EOF. The key
/// never appears in the reported line.
async fn drive_api_key(
    handle: &mut dyn ExecHandle,
    events: &LoginSink,
    input: &mut LoginInputs,
    cancel: &CancellationToken,
) -> Result<LoginIoOutcome, SandboxError> {
    events
        .prompt(LoginPromptDetail {
            url: None,
            user_code: None,
            instructions: API_KEY_INSTRUCTIONS.to_owned(),
        })
        .await;
    let mut buf: Vec<u8> = Vec::new();
    let mut last_line = None;
    let mut submitted: Option<String> = None;
    loop {
        let step = tokio::select! {
            () = cancel.cancelled() => IoStep::Cancelled,
            value = input.recv(), if submitted.is_none() => IoStep::Input(value),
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
            IoStep::Input(Some(key)) => {
                handle.write_stdin(format!("{key}\n").as_bytes()).await?;
                submitted = Some(key);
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
                for line in drain_lines(&mut buf) {
                    if !line.is_empty()
                        && submitted
                            .as_deref()
                            .is_none_or(|key| !line_echoes_value(&line, key))
                    {
                        last_line = Some(line);
                    }
                }
            }
        }
    }
}

/// Splits complete lines off an exec output buffer, ANSI-stripped and
/// trimmed.
fn drain_lines(buf: &mut Vec<u8>) -> Vec<String> {
    let mut lines = Vec::new();
    while let Some(pos) = buf.iter().position(|b| *b == b'\n') {
        let line: Vec<u8> = buf.drain(..=pos).collect();
        let line = String::from_utf8_lossy(&line);
        let line = strip_ansi(line.trim());
        lines.push(line.trim().to_owned());
    }
    lines
}

/// The verification URL on one banner line: the first `https://` token.
fn verification_url(line: &str) -> Option<String> {
    let at = line.find("https://")?;
    let url = line[at..].split_whitespace().next()?;
    Some(url.trim_end_matches(['.', ',', ')']).to_owned())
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
    let payload = token.split('.').nth(1)?;
    let bytes = base64url_decode(payload)?;
    let claims: Value = serde_json::from_slice(&bytes).ok()?;
    claims.get("exp")?.as_i64()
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

fn now_unix_secs() -> i64 {
    let since_epoch = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    i64::try_from(since_epoch.as_secs()).unwrap_or(i64::MAX)
}

/// The codex `--json` stream normalizer; one per turn.
///
/// Items arrive as `item.started`/`item.completed` envelopes, with
/// `item.updated` tolerated as a started refresh. Agent messages and
/// reasoning surface once, from the completed item; command executions,
/// file changes, and web searches map onto normalized tool events, a
/// completed item backfilling the started event when the stream never
/// announced one. `turn.completed` ends the turn with its usage;
/// `turn.failed` and top-level `error` events end it failed. Codex
/// reports an interrupt by silently truncating the stream, so once
/// `turn.started` has been seen, a stream that ends without a terminal
/// event classifies interrupted rather than engine death.
#[derive(Debug, Default)]
pub struct CodexParser {
    outcome: TurnOutcome,
    /// Tool calls already announced, by call id.
    tools_started: Vec<String>,
    /// The last fatal error message logged, so a `turn.failed` restating
    /// the top-level `error` does not log twice.
    fatal_logged: Option<String>,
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
                if self.outcome.end.is_none() {
                    self.outcome.end = Some(TurnEnd::Interrupted);
                }
                Vec::new()
            }
            Some("turn.completed") => {
                self.outcome.usage =
                    record
                        .get("usage")
                        .and_then(Value::as_object)
                        .map(|usage| TurnUsage {
                            input_tokens: usage
                                .get("input_tokens")
                                .and_then(Value::as_u64)
                                .unwrap_or(0),
                            output_tokens: usage
                                .get("output_tokens")
                                .and_then(Value::as_u64)
                                .unwrap_or(0),
                            cost_usd: None,
                        });
                self.outcome.end = Some(TurnEnd::Completed);
                Vec::new()
            }
            Some("turn.failed") => {
                let message = record
                    .get("error")
                    .and_then(|e| e.get("message"))
                    .and_then(Value::as_str)
                    .map(decode_error_message);
                self.fail(message)
            }
            Some("error") => {
                let message = record
                    .get("message")
                    .and_then(Value::as_str)
                    .map(decode_error_message);
                self.fail(message)
            }
            Some("item.started" | "item.updated") => {
                self.on_item(&record, line, ItemPhase::Started)
            }
            Some("item.completed") => self.on_item(&record, line, ItemPhase::Completed),
            _ => vec![degraded(line)],
        }
    }

    fn feed_stderr_line(&mut self, line: &str) -> Vec<Event> {
        // The lost-thread failure of a `codex exec resume` rides stderr,
        // not the JSON stream: `Error: thread/resume: thread/resume
        // failed: no rollout found for thread id <id> (code -32600)`,
        // then exit 1 with no terminal stdout event.
        if is_lost_session(&strip_ansi(line)) {
            self.outcome.lost_session = true;
        }
        stderr_event(line).into_iter().collect()
    }

    fn engine_session(&self) -> Option<String> {
        self.outcome.engine_session.clone()
    }

    fn finish(self: Box<Self>) -> TurnOutcome {
        self.outcome
    }
}

impl CodexParser {
    /// Ends the turn failed on an engine-reported error: logs the decoded
    /// message once across the `error`/`turn.failed` pair, and flags a
    /// failure whose text names a lost engine session.
    fn fail(&mut self, message: Option<String>) -> Vec<Event> {
        self.outcome.end = Some(TurnEnd::Failed);
        let Some(message) = message else {
            return Vec::new();
        };
        if is_lost_session(&message) {
            self.outcome.lost_session = true;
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

    fn on_item(&mut self, record: &Map<String, Value>, line: &str, phase: ItemPhase) -> Vec<Event> {
        let Some(item) = record.get("item").and_then(Value::as_object) else {
            return vec![degraded(line)];
        };
        let id = item.get("id").and_then(Value::as_str).unwrap_or("");
        match item.get("type").and_then(Value::as_str) {
            Some("agent_message") => {
                if phase == ItemPhase::Started {
                    return Vec::new();
                }
                let text = item.get("text").and_then(Value::as_str).unwrap_or("");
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
            Some("command_execution") => {
                let mut events = self.start_tool(
                    id,
                    "bash",
                    json!({"command": item.get("command").cloned().unwrap_or(Value::Null)}),
                );
                if phase == ItemPhase::Completed && !id.is_empty() {
                    events.push(Event::ToolFinished(ToolFinished {
                        call_id: id.to_owned(),
                        ok: item.get("exit_code").and_then(Value::as_i64) == Some(0),
                        result: Some(json!({
                            "aggregated_output":
                                item.get("aggregated_output").cloned().unwrap_or(Value::Null),
                            "exit_code": item.get("exit_code").cloned().unwrap_or(Value::Null),
                        })),
                        error: None,
                    }));
                }
                events
            }
            Some("file_change") => self.on_file_change(item, id, phase),
            Some("web_search") => {
                let query = item.get("query").cloned().unwrap_or(Value::Null);
                let action = item.get("action").cloned().unwrap_or(Value::Null);
                let mut events =
                    self.start_tool(id, "web_search", json!({"query": query, "action": action}));
                if phase == ItemPhase::Completed && !id.is_empty() {
                    events.push(Event::ToolFinished(ToolFinished {
                        call_id: id.to_owned(),
                        ok: true,
                        result: Some(json!({"query": query, "action": action})),
                        error: None,
                    }));
                }
                events
            }
            // A non-fatal engine complaint riding the item stream; the
            // fatal form is the top-level `error` event.
            Some("error") => {
                if phase == ItemPhase::Started {
                    return Vec::new();
                }
                let message = item.get("message").and_then(Value::as_str).unwrap_or("");
                if message.is_empty() {
                    return Vec::new();
                }
                vec![Event::Log(Log {
                    level: "warn".to_owned(),
                    message: format!("codex: {message}"),
                })]
            }
            _ => vec![degraded(line)],
        }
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
        })]
    }
}

/// The human-readable text of a codex error payload. Top-level error
/// messages arrive as JSON-encoded strings carrying the provider error
/// (`{"error":{"message":...}}` serialized whole into the field); the
/// inner text is used when it decodes, and the raw string stands when it
/// does not.
fn decode_error_message(raw: &str) -> String {
    let Ok(decoded) = serde_json::from_str::<Value>(raw) else {
        return raw.to_owned();
    };
    decoded
        .get("error")
        .and_then(|e| e.get("message"))
        .or_else(|| decoded.get("message"))
        .and_then(Value::as_str)
        .map_or_else(|| raw.to_owned(), str::to_owned)
}

/// Whether a failed turn's error text names a lost engine session, the
/// signal for the resume fallback onto a fresh conversation. Codex
/// reports one as `no rollout found for thread id ...`; the generic
/// `not found`/`does not exist` wordings count only when the message
/// also names a thread, so provider errors such as an unknown model do
/// not trip the fallback.
fn is_lost_session(message: &str) -> bool {
    let message = message.to_lowercase();
    if [
        "no rollout found",
        "missing thread",
        "no such thread",
        "unknown thread",
    ]
    .iter()
    .any(|needle| message.contains(needle))
    {
        return true;
    }
    message.contains("thread")
        && ["not found", "does not exist"]
            .iter()
            .any(|needle| message.contains(needle))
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
    if line.is_empty() || BENIGN_STDERR.iter().any(|prefix| line.starts_with(prefix)) {
        return None;
    }
    Some(Event::Log(Log {
        level: "warn".to_owned(),
        message: format!("codex stderr: {line}"),
    }))
}

/// Drops ANSI escape sequences: CSI runs through their final byte, OSC
/// runs through BEL or ST, and lone two-byte escapes.
fn strip_ansi(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut chars = line.chars();
    while let Some(c) = chars.next() {
        if c != '\u{1b}' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('[') => {
                for c in chars.by_ref() {
                    if ('\u{40}'..='\u{7e}').contains(&c) {
                        break;
                    }
                }
            }
            Some(']') => {
                let mut last = '\0';
                for c in chars.by_ref() {
                    if c == '\u{7}' || (last == '\u{1b}' && c == '\\') {
                        break;
                    }
                    last = c;
                }
            }
            _ => {}
        }
    }
    out
}
