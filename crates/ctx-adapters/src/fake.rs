//! A scripted engine: a script fully determines the streamed events and
//! turn metadata, so the layers above the adapter seam run against real
//! turns without a real engine CLI.
//!
//! The stream protocol is one JSON object per line:
//!
//! - `{"emit": {"type": "<event type>", "data": {...}}}` yields that wire
//!   event.
//! - `{"session": "<id>"}` records the engine session id.
//! - `{"usage": {"input_tokens": .., "cached_input_tokens": ..,
//!   "output_tokens": .., "cost_usd": ..}}` records the turn's usage;
//!   `cached_input_tokens` and `cost_usd` are optional.
//! - `{"occupancy": <tokens>}` sets the engine-reported context
//!   occupancy snapshot, latest wins.
//! - `{"final": "<text>"}` records the final assistant text.
//! - `{"exit": "completed" | "failed" | "interrupted"}` records the turn
//!   end classification. An optional `stop_cause` (for example,
//!   `"output_limit"`) can appear on the same line or on its own.
//! - `{"rate_limit": {"reset_unix": <secs>?, "detail": "<text>"}}` flags
//!   the turn as rate limited.
//! - `{"overload": {"detail": "<text>"}}` flags the turn as failed on a
//!   model at capacity.
//! - `{"lost_session": true}` flags the resumed engine session as gone
//!   engine-side.
//! - `{"native_open": {"key": "<k>", "parent": "<k>"?, "name": "<text>"?,
//!   "model": "<id>"?, "phase_index": <n>?, "phase_title": "<text>"?,
//!   "transcript": "<relpath>"?, "turn_live": <bool>?}}`
//!   opens a native node under the turn's agent (or under the node
//!   keyed `parent`); `turn_live` marks the node as opening with an
//!   in-flight turn (default false, the announcement shape), and
//!   `transcript` names the node's tailable transcript
//!   file relative to the session's engine-state dir. Transcript lines
//!   normalize as `{"input": "<text>"}` -> `agent.input` and
//!   `{"text": "<text>"}` -> final `agent.text`; anything else yields
//!   nothing.
//! - `{"native_update": {"key": "<k>", "update": {task.update fields}}}`
//!   emits a `task.update` attributed to the node keyed `<k>`; the
//!   update's `agent_id` is stamped by the session layer.
//! - `{"native_close": {"key": "<k>", "status": "completed" | "failed" |
//!   "orphaned", "message": "<text>"?}}` closes a native node; `failed`
//!   requires a message.
//! - `{"ask": {"id": "<id>", "prompt": "<text>", "options":
//!   ["<label>", ...]?, "node": "<k>"?, "async": true?}}` surfaces one
//!   engine-asked question form - freeform without options - attributed
//!   to the node keyed `<k>` when named; the resolution comes back
//!   through the parser's question seams, except for an async question,
//!   which the parser keeps no record of.
//! - `{"deadline": {"ms": <n>, "then": [<record>, ...]}}` sets the
//!   parser's deadline that far ahead, in place of any earlier one. It is
//!   cleared when it is reached, and the records are then read as lines.
//!   `{"deadline": null}` clears it.
//! - `{"background_wait": <bool>}` and `{"answer_waiting": <bool>}` set
//!   what the parser reports under those names.
//! - `{"stopped_commands": <n>}` records how many commands end with the
//!   turn.
//! - `{"input_undelivered": <bool>}` records whether the turn's prompt
//!   failed to reach the conversation.
//! - `{"turn_over": true}` declares the turn over with the stream open.
//! - `{"own_transcript": "<relpath>"}` names the turn's own transcript. Its
//!   lines normalize as those of a node do, and the native-node, `ask` and
//!   `background_wait` records work in it too.
//!
//! Anything else - unknown event types, unknown records, unparseable
//! lines - degrades to a `log` event and never fails the turn.
//!
//! [`FakeEngine::turn_command`] invokes the `ctx-fake-engine` binary,
//! which plays such a script to stdout: the script rides inline in the
//! [`SCRIPT_ENV`] environment variable, `#sleep <ms>` lines pause
//! playback, and a `#exit <code>` line sets the process exit code.
//!
//! The login flow is scripted too, armed by
//! [`FakeEngine::with_login_code`]: it emits one prompt (url
//! [`LOGIN_URL`], user code [`LOGIN_USER_CODE`]), awaits one input, and
//! succeeds only on the armed code, writing [`CREDENTIALS_FILE`] into
//! the profile; a cancelled flow writes [`CANCELLED_FILE`] instead.
//! Without an armed code, login is unsupported. `auth_status` reports
//! the profile authenticated iff [`CREDENTIALS_FILE`] exists, and
//! `logout` removes that file. `account` reports the identity armed by
//! [`FakeEngine::with_account`], empty by default. Env-kind auth rides
//! the declared [`API_KEY_ENV`] key.

use std::path::{Path, PathBuf};
use std::time::Duration;

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Map, Value};
use tokio::time::Instant;

use ctx_engine::{
    AccountInfo, AuthStatus, Engine, EngineError, EngineId, ExecSpec, ForkPrefix, HealthReport,
    LoginCtx, LoginFlow, LoginPromptDetail, ModelInfo, NativeEnd, NativeOp, NativeQuestion,
    OWN_TRANSCRIPT_KEY, Profile, Sandbox, TurnOutcome, TurnParser, TurnSpec, UsageInfo, degraded,
    remove_credentials_file,
};
use ctx_wire::wire::{Event, QuestionOption, QuestionSpec};

pub const ENGINE_ID: &str = "fake";

/// The environment variable the fake engine CLI reads its inline script
/// from.
pub const SCRIPT_ENV: &str = "CTX_FAKE_SCRIPT";

/// The url the fake login prompt carries.
pub const LOGIN_URL: &str = "https://fake.test/device";

/// The user code the fake login prompt carries.
pub const LOGIN_USER_CODE: &str = "FAKE-1234";

/// The file a successful fake login writes into the profile.
pub const CREDENTIALS_FILE: &str = "credentials";

/// The file a cancelled fake login writes into the profile.
pub const CANCELLED_FILE: &str = "cancelled";

/// The env key that carries the fake engine's auth on an env-kind
/// profile.
pub const API_KEY_ENV: &str = "FAKE_API_KEY";

/// The fake engine CLI's binary name.
const BIN: &str = "ctx-fake-engine";

/// The directory fake transcripts live in under the engine-state dir.
pub const TRANSCRIPTS_DIR: &str = "transcripts";

/// The fake transcript path for a native session id, relative to the
/// engine-state dir.
pub fn transcript_rel(native_id: &str) -> PathBuf {
    Path::new(TRANSCRIPTS_DIR).join(format!("{native_id}.jsonl"))
}

/// The fake fork-transcript resolution: the fake engine has a native
/// transcript exactly when the file is present, so a test arms native
/// forking by writing it.
pub fn resolve_fork_transcript(state_dir: &Path, native_id: &str) -> Option<PathBuf> {
    crate::plant::regular_file(state_dir, transcript_rel(native_id))
}

/// The fake fork planting: writes the prefix at its anchored relative
/// path under the destination engine-state dir and preserves the
/// native id.
pub fn plant_fork_prefix(prefix: &ForkPrefix, dst_state_dir: &Path) -> Result<String, EngineError> {
    crate::plant::plant_prefix(prefix, dst_state_dir)
}

/// A scripted engine adapter; every turn plays the same script.
#[derive(Debug, Clone)]
pub struct FakeEngine {
    script: String,
    /// The value the login flow accepts; `None` leaves login
    /// unsupported.
    login_code: Option<String>,
    /// What the account identity read reports; empty by default.
    account: AccountInfo,
    /// Whether the engine declares the command guard verified.
    guard_verified: bool,
    /// Whether the engine declares the ask mode verified.
    ask_verified: bool,
}

impl FakeEngine {
    /// Builds a fake engine whose turns play the given script.
    pub fn new(script: impl Into<String>) -> Self {
        Self {
            script: script.into(),
            login_code: None,
            account: AccountInfo::default(),
            guard_verified: false,
            ask_verified: false,
        }
    }

    /// Declares the command guard verified, so `dangerous_commands =
    /// "guard"` is accepted for the engine.
    #[must_use]
    pub fn with_guard_verified(mut self) -> Self {
        self.guard_verified = true;
        self
    }

    /// Declares the ask mode verified, so `dangerous_commands = "ask"`
    /// is accepted for the engine.
    #[must_use]
    pub fn with_ask_verified(mut self) -> Self {
        self.ask_verified = true;
        self
    }

    /// Arms the scripted login flow: it succeeds only on this exact
    /// input.
    #[must_use]
    pub fn with_login_code(mut self, code: impl Into<String>) -> Self {
        self.login_code = Some(code.into());
        self
    }

    /// Arms the account identity read.
    #[must_use]
    pub fn with_account(mut self, account: AccountInfo) -> Self {
        self.account = account;
        self
    }
}

#[async_trait]
impl Engine for FakeEngine {
    fn id(&self) -> EngineId {
        EngineId::new(ENGINE_ID)
    }

    fn provider_domains(&self) -> Vec<String> {
        vec!["fake.test".to_owned()]
    }

    fn turn_command(&self, t: &TurnSpec) -> ExecSpec {
        let mut argv = vec![BIN.to_owned()];
        if let Some(session) = &t.engine_session {
            argv.push("--resume".to_owned());
            argv.push(session.clone());
        }
        ExecSpec::Sandbox {
            argv,
            env: vec![(SCRIPT_ENV.to_owned(), self.script.clone())],
            cwd: None,
            stdin: None,
            interactive: false,
            tty: false,
        }
    }

    fn parser(&self) -> Box<dyn TurnParser> {
        Box::new(FakeParser::default())
    }

    fn reserved_env_keys(&self) -> Vec<String> {
        vec![SCRIPT_ENV.to_owned()]
    }

    fn guard_verified(&self) -> bool {
        self.guard_verified
    }

    fn ask_verified(&self) -> bool {
        self.ask_verified
    }

    fn reports_cost(&self) -> bool {
        // Scripted `usage` records may carry `cost_usd`.
        true
    }

    fn required_auth_keys(&self) -> &'static [&'static str] {
        &[API_KEY_ENV]
    }

    fn fork_transcript(&self, state_dir: &Path, native_id: &str) -> Option<PathBuf> {
        resolve_fork_transcript(state_dir, native_id)
    }

    fn plant_fork(&self, prefix: &ForkPrefix, dst_state_dir: &Path) -> Result<String, EngineError> {
        plant_fork_prefix(prefix, dst_state_dir)
    }

    async fn login(&self, l: LoginCtx<'_>) -> Result<LoginFlow, EngineError> {
        let Some(expected) = self.login_code.clone() else {
            return Err(EngineError::Unsupported {
                op: "login".to_owned(),
            });
        };
        let dir = l.profile.dir.clone();
        let events = l.events;
        let mut input = l.input;
        let cancel = l.cancel;
        Ok(LoginFlow {
            task: Box::pin(async move {
                events
                    .prompt(LoginPromptDetail {
                        url: Some(LOGIN_URL.to_owned()),
                        user_code: Some(LOGIN_USER_CODE.to_owned()),
                        instructions: "enter the code".to_owned(),
                    })
                    .await;
                let value = tokio::select! {
                    () = cancel.cancelled() => None,
                    value = input.recv() => value,
                };
                let Some(value) = value else {
                    let _ = tokio::fs::write(dir.join(CANCELLED_FILE), b"cancelled").await;
                    return Err(EngineError::Failed {
                        message: "login cancelled".to_owned(),
                    });
                };
                if value != expected {
                    return Err(EngineError::Failed {
                        message: "code rejected".to_owned(),
                    });
                }
                tokio::fs::write(dir.join(CREDENTIALS_FILE), b"ok")
                    .await
                    .map_err(|e| EngineError::Failed {
                        message: format!("cannot write credentials: {e}"),
                    })?;
                Ok(Some("logged in".to_owned()))
            }),
        })
    }

    async fn auth_status(&self, p: &Profile) -> Result<AuthStatus, EngineError> {
        let present = tokio::fs::try_exists(p.dir.join(CREDENTIALS_FILE))
            .await
            .unwrap_or(false);
        Ok(if present {
            AuthStatus::Authenticated
        } else {
            AuthStatus::Unauthenticated
        })
    }

    async fn account(&self, _p: &Profile) -> AccountInfo {
        self.account.clone()
    }

    async fn models(&self, _p: &Profile) -> Result<Vec<ModelInfo>, EngineError> {
        Ok(vec![ModelInfo {
            id: "fake-1".to_owned(),
            display_name: Some("Fake 1".to_owned()),
        }])
    }

    async fn usage(&self, _p: &Profile) -> Result<UsageInfo, EngineError> {
        Ok(UsageInfo::default())
    }

    async fn logout(&self, p: &Profile) -> Result<(), EngineError> {
        remove_credentials_file(&p.dir.join(CREDENTIALS_FILE)).await
    }

    async fn health(&self, _s: &dyn Sandbox) -> Result<HealthReport, EngineError> {
        Ok(HealthReport {
            ok: true,
            detail: None,
        })
    }
}

/// The open op a `native_open` record carries; `None` when the record
/// is malformed.
fn native_open(open: &Value) -> Option<NativeOp> {
    let key = open.get("key").and_then(Value::as_str)?;
    let text = |field: &str| open.get(field).and_then(Value::as_str).map(str::to_owned);
    Some(NativeOp::Open {
        key: key.to_owned(),
        parent: text("parent"),
        name: text("name"),
        model: text("model"),
        phase_index: open
            .get("phase_index")
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok()),
        phase_title: text("phase_title"),
        transcript: text("transcript"),
        turn_live: open
            .get("turn_live")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        steerable: open
            .get("steerable")
            .and_then(Value::as_bool)
            .unwrap_or(true),
    })
}

/// The update op a `native_update` record carries; `None` when the
/// record is malformed. The update's `agent_id` is stamped by the
/// session layer, so the script may omit it.
fn native_update(update: &Value) -> Option<NativeOp> {
    let key = update.get("key").and_then(Value::as_str)?;
    let mut fields = update.get("update")?.clone();
    fields
        .as_object_mut()?
        .entry("agent_id")
        .or_insert(Value::String(String::new()));
    Some(NativeOp::Update {
        key: key.to_owned(),
        update: serde_json::from_value(fields).ok()?,
    })
}

/// The close op a `native_close` record carries; `None` when the record
/// is malformed, `failed` without a message included.
fn native_close(close: &Value) -> Option<NativeOp> {
    let key = close.get("key").and_then(Value::as_str)?;
    let message = close
        .get("message")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let end = match close.get("status").and_then(Value::as_str) {
        Some("completed") => NativeEnd::Completed { message },
        Some("failed") => NativeEnd::Failed {
            message: message?,
            cause: ctx_engine::StopCause::Error,
        },
        Some("orphaned") => NativeEnd::Orphaned,
        _ => return None,
    };
    Some(NativeOp::Close {
        key: key.to_owned(),
        end,
    })
}

/// Builds an `ask` line's surfaced question: one form of one question,
/// freeform without options, option labels with `allow_other` on.
fn native_question(ask: &Value) -> Option<NativeQuestion> {
    let id = ask.get("id").and_then(Value::as_str)?;
    let prompt = ask.get("prompt").and_then(Value::as_str)?;
    let options: Vec<QuestionOption> = ask
        .get("options")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(|label| QuestionOption {
            label: label.to_owned(),
            detail: None,
        })
        .collect();
    let spec = if options.is_empty() {
        QuestionSpec {
            id: prompt.to_owned(),
            prompt: prompt.to_owned(),
            options: None,
            freeform: Some(true),
            multi: None,
            allow_other: None,
            notes: None,
        }
    } else {
        QuestionSpec {
            id: prompt.to_owned(),
            prompt: prompt.to_owned(),
            options: Some(options),
            freeform: None,
            multi: None,
            allow_other: Some(true),
            notes: None,
        }
    };
    Some(NativeQuestion {
        id: id.to_owned(),
        node: ask.get("node").and_then(Value::as_str).map(str::to_owned),
        questions: vec![spec],
        is_async: ask.get("async").and_then(Value::as_bool) == Some(true),
    })
}

/// The fake stream normalizer; one per turn.
#[derive(Debug, Default)]
pub struct FakeParser {
    outcome: TurnOutcome,
    occupancy: Option<u64>,
    native_ops: Vec<NativeOp>,
    /// Questions surfaced by `ask` lines and not yet taken.
    questions: Vec<NativeQuestion>,
    /// Surfaced question ids still awaiting a resolution.
    asked: Vec<String>,
    /// The deadline and the records it plays.
    deadline: Option<(Instant, Vec<Value>)>,
    background_wait: bool,
    answer_waiting: bool,
    turn_over: bool,
    own_transcript: Option<String>,
}

impl FakeParser {
    /// Handles the records about when and how the turn ends; false for any
    /// other record.
    fn turn_line(&mut self, record: &Map<String, Value>) -> bool {
        let flag = |name: &str| record.get(name).and_then(Value::as_bool);
        if let Some(waits) = flag("background_wait") {
            self.background_wait = waits;
        } else if let Some(waits) = flag("answer_waiting") {
            self.answer_waiting = waits;
        } else if let Some(over) = flag("turn_over") {
            self.turn_over = over;
        } else if let Some(undelivered) = flag("input_undelivered") {
            self.outcome.input_undelivered = undelivered;
        } else if let Some(deadline) = record.get("deadline") {
            self.deadline = deadline.get("ms").and_then(Value::as_u64).map(|ms| {
                let then = deadline.get("then").and_then(Value::as_array);
                let at = Instant::now() + Duration::from_millis(ms);
                (at, then.cloned().unwrap_or_default())
            });
        } else if let Some(count) = record.get("stopped_commands").and_then(Value::as_u64) {
            self.outcome.stopped_commands = u32::try_from(count).ok();
        } else if let Some(path) = record.get("own_transcript").and_then(Value::as_str) {
            self.own_transcript = Some(path.to_owned());
        } else {
            return false;
        }
        true
    }

    /// Handles the native-op and question records; `None` for any
    /// other record.
    fn native_line(&mut self, record: &Map<String, Value>, line: &str) -> Option<Vec<Event>> {
        let op = if let Some(open) = record.get("native_open") {
            native_open(open)
        } else if let Some(update) = record.get("native_update") {
            native_update(update)
        } else if let Some(close) = record.get("native_close") {
            native_close(close)
        } else if let Some(ask) = record.get("ask") {
            return Some(match native_question(ask) {
                Some(question) => {
                    if !question.is_async {
                        self.asked.push(question.id.clone());
                    }
                    self.questions.push(question);
                    Vec::new()
                }
                None => vec![degraded(line)],
            });
        } else {
            return None;
        };
        Some(match op {
            Some(op) => {
                self.native_ops.push(op);
                Vec::new()
            }
            None => vec![degraded(line)],
        })
    }
}

impl TurnParser for FakeParser {
    fn feed_line(&mut self, line: &str) -> Vec<Event> {
        let Ok(Value::Object(record)) = serde_json::from_str::<Value>(line) else {
            return vec![degraded(line)];
        };
        if let Some(emit) = record.get("emit") {
            let event = emit
                .get("type")
                .and_then(Value::as_str)
                .and_then(|t| Event::decode(t, emit.get("data").unwrap_or(&Value::Null)).ok());
            return vec![event.unwrap_or_else(|| degraded(line))];
        }
        if let Some(session) = record.get("session").and_then(Value::as_str) {
            self.outcome.engine_session = Some(session.to_owned());
            return Vec::new();
        }
        if let Some(usage) = record.get("usage") {
            return match serde_json::from_value(usage.clone()) {
                Ok(usage) => {
                    self.outcome.usage = Some(usage);
                    Vec::new()
                }
                Err(_) => vec![degraded(line)],
            };
        }
        if let Some(tokens) = record.get("occupancy") {
            return match tokens.as_u64() {
                Some(tokens) => {
                    self.occupancy = Some(tokens);
                    Vec::new()
                }
                None => vec![degraded(line)],
            };
        }
        if let Some(text) = record.get("final").and_then(Value::as_str) {
            self.outcome.final_text = Some(text.to_owned());
            return Vec::new();
        }
        if record.contains_key("exit") || record.contains_key("stop_cause") {
            let end = record.get("exit").map(Deserialize::deserialize);
            let cause = record.get("stop_cause").map(Deserialize::deserialize);
            let (Ok(end), Ok(cause)) = (end.transpose(), cause.transpose()) else {
                return vec![degraded(line)];
            };
            if let Some(end) = end {
                self.outcome.end = Some(end);
            }
            if let Some(cause) = cause {
                self.outcome.stop_cause = cause;
            }
            return Vec::new();
        }
        if let Some(lost) = record.get("lost_session") {
            return match lost.as_bool() {
                Some(lost) => {
                    self.outcome.lost_session = lost;
                    Vec::new()
                }
                None => vec![degraded(line)],
            };
        }
        if let Some(events) = self.native_line(&record, line) {
            return events;
        }
        if self.turn_line(&record) {
            return Vec::new();
        }
        if let Some(signal) = record.get("rate_limit") {
            self.outcome.rate_limit = Some(ctx_engine::RateLimitSignal {
                reset_unix: signal.get("reset_unix").and_then(Value::as_i64),
                detail: signal
                    .get("detail")
                    .and_then(Value::as_str)
                    .unwrap_or("rate limited")
                    .to_owned(),
            });
            return Vec::new();
        }
        if let Some(signal) = record.get("overload") {
            self.outcome.overload = Some(ctx_engine::OverloadSignal {
                detail: signal
                    .get("detail")
                    .and_then(Value::as_str)
                    .unwrap_or("overloaded")
                    .to_owned(),
            });
            return Vec::new();
        }
        vec![degraded(line)]
    }

    fn engine_session(&self) -> Option<String> {
        self.outcome.engine_session.clone()
    }

    fn occupancy(&self) -> Option<u64> {
        self.occupancy
    }

    fn take_native_ops(&mut self) -> Vec<NativeOp> {
        std::mem::take(&mut self.native_ops)
    }

    fn take_questions(&mut self) -> Vec<NativeQuestion> {
        std::mem::take(&mut self.questions)
    }

    fn answer_question(&mut self, id: &str, _answers: &Value) -> bool {
        let known = self.asked.iter().any(|asked| asked == id);
        self.asked.retain(|asked| asked != id);
        known
    }

    fn expire_question(&mut self, id: &str) -> bool {
        let known = self.asked.iter().any(|asked| asked == id);
        self.asked.retain(|asked| asked != id);
        known
    }

    fn own_transcript(&self) -> Option<String> {
        self.own_transcript.clone()
    }

    fn deadline(&self) -> Option<Instant> {
        self.deadline.as_ref().map(|(at, _)| *at)
    }

    fn on_deadline(&mut self) -> Vec<Event> {
        let Some((_, records)) = self.deadline.take() else {
            return Vec::new();
        };
        let lines = records.iter().map(Value::to_string);
        lines.flat_map(|line| self.feed_line(&line)).collect()
    }

    fn background_wait(&self) -> bool {
        self.background_wait
    }

    fn answer_waiting(&self) -> bool {
        self.answer_waiting
    }

    fn turn_over(&self) -> bool {
        self.turn_over
    }

    fn feed_transcript_line(&mut self, key: &str, line: &str) -> Vec<Event> {
        let Ok(Value::Object(record)) = serde_json::from_str::<Value>(line) else {
            return Vec::new();
        };
        if key == OWN_TRANSCRIPT_KEY {
            if let Some(waits) = record.get("background_wait").and_then(Value::as_bool) {
                self.background_wait = waits;
                return Vec::new();
            }
            if let Some(events) = self.native_line(&record, line) {
                return events;
            }
        }
        if let Some(text) = record.get("input").and_then(Value::as_str) {
            return vec![Event::AgentInput(ctx_wire::wire::AgentInput {
                agent_id: String::new(),
                text: text.to_owned(),
                ..ctx_wire::wire::AgentInput::default()
            })];
        }
        if let Some(text) = record.get("text").and_then(Value::as_str) {
            return vec![Event::AgentText(ctx_wire::wire::AgentText {
                agent_id: String::new(),
                text: text.to_owned(),
                r#final: Some(true),
            })];
        }
        Vec::new()
    }

    fn finish(self: Box<Self>) -> TurnOutcome {
        self.outcome
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::*;
    use ctx_engine::{StopCause, TurnEnd};

    #[test]
    fn scripted_exit_and_stop_cause() {
        let mut parser = Box::<FakeParser>::default();
        assert!(parser.feed_line(r#"{"exit":"completed"}"#).is_empty());
        let legacy = parser.finish();
        assert_eq!(legacy.end, Some(TurnEnd::Completed));
        assert_eq!(legacy.stop_cause, None);

        let failed = r#"{"exit":"failed","stop_cause":"output_limit"}"#;
        for invalid in [
            r#"{"exit":"completed","stop_cause":"typo"}"#,
            r#"{"exit":"typo","stop_cause":"refusal"}"#,
        ] {
            let mut parser = Box::<FakeParser>::default();
            assert!(parser.feed_line(failed).is_empty());
            assert_matches!(parser.feed_line(invalid).as_slice(), [Event::Log(_)]);
            let outcome = parser.finish();
            assert_eq!(outcome.end, Some(TurnEnd::Failed));
            assert_eq!(outcome.stop_cause, Some(StopCause::OutputLimit));
        }

        let mut parser = Box::<FakeParser>::default();
        assert!(parser.feed_line(failed).is_empty());
        let cleared = r#"{"exit":"completed","stop_cause":null}"#;
        assert!(parser.feed_line(cleared).is_empty());
        let outcome = parser.finish();
        assert_eq!(outcome.end, Some(TurnEnd::Completed));
        assert_eq!(outcome.stop_cause, None);

        let mut parser = Box::<FakeParser>::default();
        assert!(parser.feed_line(r#"{"stop_cause":"refusal"}"#).is_empty());
        assert!(parser.feed_line(r#"{"exit":"failed"}"#).is_empty());
        assert_eq!(parser.finish().stop_cause, Some(StopCause::Refusal));
    }
}
