//! One `antigravity acp` turn: the handshake, the prompt, and the end.
//!
//! The CLI answers a prompt with `end_turn` whether the turn worked or
//! not, and it keeps a prompt open while background work can still wake
//! the model. So the parser decides both from the stream: an answer is a
//! text with the token count of its model call beside it, and a failure
//! is a text in the shape the CLI gives its own errors.

use std::collections::BTreeMap;
use std::time::Duration;

use serde_json::{Map, Value, json};
use tokio::time::Instant;

use ctx_engine::{
    OWN_TRANSCRIPT_KEY, OverloadSignal, RateLimitSignal, TurnEnd, TurnOutcome, TurnParser,
    TurnSpec, TurnUsage, UNRECOGNIZED_OUTPUT,
};
use ctx_wire::wire::{Event, Log};

use crate::acp::{self, CommandEnd, DeltaRuns, Inbound, ToolUpdate};
use crate::claude::is_uuid;
use crate::codex_text;
use crate::helpers::{frame, now_unix_secs, rfc3339_secs};

/// Request ids, one per step of the handshake.
const INIT_ID: u64 = 1;
const NEW_ID: u64 = 2;
const RESUME_ID: u64 = 3;
const LOAD_ID: u64 = 4;
const MODEL_ID: u64 = 5;
const EFFORT_ID: u64 = 6;
const PROMPT_ID: u64 = 7;

/// The JSON-RPC code `session/load` answers for a conversation that does
/// not exist.
const SESSION_NOT_FOUND: i64 = -32002;

/// How `session/load` ends its error for a conversation whose first write
/// failed, as on a full disk. The file is there but holds no conversation,
/// so no later attempt can open it.
const NEVER_SAVED: &str = ": trajectory db is not initialized";

/// The JSON-RPC code of any other failure inside the CLI.
const INTERNAL_ERROR: i64 = -32603;

/// The JSON-RPC code of a request without a usable login.
const AUTH_REQUIRED: i64 = -32000;

/// How a text the CLI writes about its own failure starts. It ends with a
/// newline and comes in one piece.
const ERROR_START: &str = "\n\u{26a0} ";

/// What the CLI puts in front of the cause of a failed model call, in the
/// error text and in its log.
const ERROR_LAYERS: [&str; 2] = ["agent executor error: ", "generating and executing: "];

/// How long a prompt may stay open after an error text. Where the CLI
/// answers it at all, it does so within milliseconds.
const ERROR_GRACE: Duration = Duration::from_secs(2);

/// How long the CLI gets to answer a `session/cancel`.
const CANCEL_GRACE: Duration = Duration::from_secs(5);

/// How long a quota failure waits for the log line that holds its reset
/// time. The line is written before the error text but on stderr, which
/// can arrive later.
const REPORT_GRACE: Duration = Duration::from_millis(500);

/// How long an answered turn waits for commands the model itself put in
/// the background.
const REQUESTED_GRACE: Duration = Duration::from_secs(5);

/// How long it waits for commands the CLI moved there, and for anything
/// it cannot name.
const MOVED_GRACE: Duration = Duration::from_mins(10);

/// A command with a longer foreground wait was meant to finish there.
const REQUESTED_WAIT_MS: u64 = 1000;

/// The most of a log line that is kept.
const REPORT_MAX_BYTES: usize = 64 * 1024;

/// The most subagents followed by id. Those past it count as running.
const CHILDREN_MAX: usize = 1024;

/// The most slashes escaped in one input. The input cap leaves room for
/// this many characters.
pub(super) const ESCAPES_MAX: usize = 600;

/// The zero-width space. The CLI removes it from a message.
const ESCAPE: char = '\u{200b}';

/// The word that starts the CLI's goal mode anywhere in a message.
const GOAL: &str = "/goal";

/// The `initialize` frame the exec carries on stdin.
pub(super) fn initialize_frame() -> String {
    frame(
        Some(INIT_ID),
        "initialize",
        Some(json!({
            "protocolVersion": 1,
            "clientInfo": {"name": "ctx", "version": "1"},
            "clientCapabilities": {},
        })),
    )
}

/// Keeps the CLI from running a message as one of its slash commands. It
/// runs one that opens the message, and `/goal` anywhere in it.
pub(super) fn escape_slash_text(text: &str) -> String {
    let start = text.len() - text.trim_start().len();
    let runs = |at: usize| {
        at == start
            || text[at..]
                .strip_prefix(GOAL)
                .is_some_and(|rest| !rest.starts_with(|c: char| c.is_alphanumeric() || c == '_'))
    };
    let mut escaped = String::with_capacity(text.len());
    let mut copied = 0;
    for (at, _) in text
        .match_indices('/')
        .filter(|(at, _)| runs(*at))
        .take(ESCAPES_MAX)
    {
        escaped.push_str(&text[copied..at]);
        escaped.push(ESCAPE);
        copied = at;
    }
    escaped.push_str(&text[copied..]);
    escaped
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum Phase {
    /// `initialize` is not answered yet.
    #[default]
    Init,
    /// `session/new` is not.
    New,
    /// `session/resume` is not.
    Resume,
    /// `session/load` is not: it tells whether a conversation that could
    /// not be resumed exists.
    Load,
    /// The `model` option is not.
    Model,
    /// The `thought_level` option is not.
    Effort,
    /// A prompt is open.
    Prompting,
    /// The turn failed on a quota, and the log line with its reset time
    /// has not arrived.
    Reporting { deadline: Instant },
    /// An interrupt sent `session/cancel`.
    Cancelling { deadline: Instant },
    /// Nothing on the stream counts any more.
    Over,
}

/// How far the prompt got on its way to the CLI.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum Delivery {
    #[default]
    NotQueued,
    Queued,
    Drained,
}

/// Whether the last thing the root did was to answer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum Answer {
    #[default]
    None,
    /// A text without the token count of its model call.
    Unmetered,
    /// A text whose count came right behind it, or right before it, in
    /// which case the message can still go on.
    Metered { ahead: bool },
}

/// What the root sent since its last tool call moved.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum Since {
    #[default]
    Nothing,
    /// A token count with no text for it.
    Count,
    Text,
}

/// A `session/prompt` request without a result.
#[derive(Debug)]
struct OpenPrompt {
    id: u64,
    /// The running total the CLI reported for this request.
    seen: Option<Tokens>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Tokens {
    input: u64,
    cached: u64,
    output: u64,
}

impl Tokens {
    /// Reads a usage object. Its input leaves out what a cache served or
    /// took, and its output has the reasoning in it.
    fn read(usage: &Value) -> Option<Self> {
        let usage = usage.as_object()?;
        let count = |key: &str| usage.get(key).and_then(Value::as_u64).unwrap_or(0);
        let cached = count("cachedReadTokens");
        Some(Self {
            input: count("inputTokens")
                .saturating_add(cached)
                .saturating_add(count("cachedWriteTokens")),
            cached,
            output: count("outputTokens"),
        })
    }

    fn plus(self, other: Self) -> Self {
        Self {
            input: self.input.saturating_add(other.input),
            cached: self.cached.saturating_add(other.cached),
            output: self.output.saturating_add(other.output),
        }
    }
}

/// What an open tool call is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Work {
    /// A command the model asked to run in the background.
    Requested,
    /// Any other command.
    Command,
    Subagent,
    Workflow,
    Other,
}

/// A text in the shape of an error, held back until the next frame shows
/// what it is.
#[derive(Debug)]
struct ErrorText {
    raw: String,
    message: Option<String>,
    deadline: Instant,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Cause {
    Quota,
    Overload,
    Login,
    Other,
}

/// A failure as it may be shown, without the provider's answer.
#[derive(Debug)]
struct Failure {
    cause: Cause,
    shown: String,
}

impl Failure {
    /// Reads an error the CLI wrote: `Error <code>, Message: <sentence>,
    /// Status: <name>, Details: [...]`, or a sentence of its own. The
    /// provider's sentence can quote another code, so the first one counts.
    fn read(raw: &str) -> Self {
        let mut text = raw.strip_prefix(ERROR_START).unwrap_or(raw).trim();
        for layer in ERROR_LAYERS {
            text = text.strip_prefix(layer).unwrap_or(text);
        }
        let Some((code, answer)) = coded(text) else {
            let cause = if text.contains("exhausted your quota") {
                Cause::Quota
            } else if text.starts_with("Authentication expired")
                || text.starts_with("Authentication required")
            {
                Cause::Login
            } else {
                Cause::Other
            };
            return Self {
                cause,
                shown: codex_text::error_text(text),
            };
        };
        let answer = answer
            .rfind(", Details: ")
            .map_or(answer, |end| &answer[..end]);
        let (sentence, status) = answer.rsplit_once(", Status: ").unwrap_or((answer, ""));
        let status = Some(status)
            .filter(|name| !name.is_empty())
            .filter(|name| name.bytes().all(|b| b.is_ascii_uppercase() || b == b'_'))
            .map(|name| format!(" {name}"))
            .unwrap_or_default();
        Self {
            cause: match code {
                "429" => Cause::Quota,
                "503" | "529" => Cause::Overload,
                "401" => Cause::Login,
                _ => Cause::Other,
            },
            shown: format!("Error {code}{status}: {}", codex_text::error_text(sentence)),
        }
    }
}

/// The first status code in an error, and what follows its `Message: `.
fn coded(text: &str) -> Option<(&str, &str)> {
    text.match_indices("Error ").find_map(|(at, start)| {
        let (code, answer) = text[at + start.len()..].split_once(", Message: ")?;
        (code.len() == 3 && code.bytes().all(|b| b.is_ascii_digit())).then_some((code, answer))
    })
}

/// When the quota in a log line resets, in unix seconds.
fn reset_time(line: &str) -> Option<i64> {
    let field = |name: &str| {
        let (_, value) = line.split_once(name)?;
        value.split([' ', ']']).next()
    };
    let now = now_unix_secs();
    field("quotaResetTimeStamp:")
        .and_then(rfc3339_secs)
        .filter(|at| *at > now)
        .or_else(|| {
            let wait = field("quotaResetDelay:").or_else(|| field("retryDelay:"))?;
            now.checked_add(duration_secs(wait)?)
        })
}

/// Whether a log line is about a failed model call of a turn. The CLI also
/// reports other failures there, such as that of the call which titles the
/// conversation; it uses another model with a quota of its own.
fn is_model_error(line: &str) -> bool {
    line.split_once("errorreport.go:")
        .and_then(|(_, rest)| rest.split_once("] "))
        .is_some_and(|(_, report)| ERROR_LAYERS.iter().any(|start| report.starts_with(start)))
}

/// Reads a duration such as `2h10m5s`, `7.5s` or `500ms`, rounded up to
/// whole seconds.
fn duration_secs(text: &str) -> Option<i64> {
    let mut rest = text;
    let mut millis: u64 = 0;
    while !rest.is_empty() {
        let unit = rest.find(|c: char| !(c.is_ascii_digit() || c == '.'))?;
        let (number, tail) = rest.split_at(unit);
        let end = tail
            .find(|c: char| c.is_ascii_digit())
            .unwrap_or(tail.len());
        let (unit, tail) = tail.split_at(end);
        let scale: u64 = match unit {
            "ms" => 1,
            "s" => 1000,
            "m" => 60_000,
            "h" => 3_600_000,
            _ => return None,
        };
        let (whole, fraction) = number.split_once('.').unwrap_or((number, ""));
        let mut value = whole.parse::<u64>().ok()?.checked_mul(scale)?;
        let mut place = scale;
        for digit in fraction.bytes() {
            place /= 10;
            value = value.checked_add(u64::from(digit.checked_sub(b'0')?) * place)?;
        }
        millis = millis.checked_add(value)?;
        rest = tail;
    }
    (!text.is_empty())
        .then(|| i64::try_from(millis.div_ceil(1000)).ok())
        .flatten()
}

/// The parser of one `antigravity acp` turn.
///
/// The exec writes `initialize`. The parser then opens the conversation,
/// sets the model, and writes the prompt. A new conversation is opened
/// without the prologue and then resumed with it: the CLI stores the text
/// `session/new` is given for good and puts that of a later resume behind
/// it, so a prologue that changes would leave the old one in place.
#[derive(Debug, Default)]
pub struct AntigravityAcpParser {
    prompt: String,
    model: String,
    effort: Option<String>,
    /// The text appended to the CLI's system prompt.
    append: Option<String>,
    /// The conversation the turn resumes.
    stored: Option<String>,
    phase: Phase,
    delivery: Delivery,
    open_prompts: Vec<OpenPrompt>,
    /// The usage of the prompts that have a result.
    spent: Option<Tokens>,
    stdin: Vec<String>,
    outcome: TurnOutcome,
    runs: DeltaRuns,
    /// The message the last text chunk belongs to.
    message: Option<String>,
    answer: Answer,
    since_tool: Since,
    /// Since when an answered turn waits.
    waiting_since: Option<Instant>,
    error: Option<ErrorText>,
    open_tools: BTreeMap<String, Work>,
    /// The subagents the stream saw start. It never says that one ended.
    launched: usize,
    /// The subagents named in the turn's transcript, and whether each runs.
    children: BTreeMap<String, bool>,
    /// The subagents that count as running only for a message the model just
    /// sent them, and whether each was known before it.
    messaged: BTreeMap<String, bool>,
    /// Whether the transcript ends with a message that wakes the model, or
    /// with a failed model call that the CLI tries again.
    waking: bool,
    occupancy: Option<u64>,
    window: Option<u64>,
    /// The last line of the CLI's error log about a failed model call.
    report: String,
    disk_full: bool,
}

impl AntigravityAcpParser {
    /// Builds the parser of one turn.
    pub fn new(t: &TurnSpec) -> Self {
        let append: Vec<&str> = [&t.prologue, &t.system_prompt_extra]
            .into_iter()
            .flatten()
            .map(String::as_str)
            .filter(|text| !text.is_empty())
            .collect();
        Self {
            prompt: escape_slash_text(&t.prompt),
            model: t.model.clone(),
            effort: t.effort.clone(),
            append: (!append.is_empty()).then(|| append.join("\n\n")),
            stored: t.engine_session.clone(),
            ..Self::default()
        }
    }

    /// Whether the root's last act is an answer with its token count. The
    /// turn's completion, its waits and its deadlines all rest on this.
    fn answered(&self) -> bool {
        matches!(self.answer, Answer::Metered { .. }) && self.error.is_none()
    }

    fn session(&self) -> &str {
        self.outcome.engine_session.as_deref().unwrap_or_default()
    }

    fn request(&mut self, id: u64, method: &str, params: Value) {
        self.stdin.push(frame(Some(id), method, Some(params)));
    }

    /// Asks for the conversation, with the prologue for this process.
    fn reopen(&mut self, id: u64, method: &str) {
        let mut params = json!({
            "sessionId": self.session(),
            "cwd": "/workspace",
            "mcpServers": [],
        });
        if let Some(append) = &self.append {
            params["_meta"] = json!({"antigravity": {"systemPrompt": {"append": append}}});
        }
        self.request(id, method, params);
    }

    fn set_option(&mut self, id: u64, option: &str, value: &str) {
        let params = json!({
            "sessionId": self.session(),
            "configId": option,
            "value": value,
        });
        self.request(id, "session/set_config_option", params);
    }

    fn set_model(&mut self) {
        let model = std::mem::take(&mut self.model);
        self.set_option(MODEL_ID, "model", &model);
        self.phase = Phase::Model;
    }

    fn send_prompt(&mut self) {
        let prompt = std::mem::take(&mut self.prompt);
        let params = json!({
            "sessionId": self.session(),
            "prompt": [{"type": "text", "text": prompt}],
        });
        self.request(PROMPT_ID, "session/prompt", params);
        self.open_prompts.push(OpenPrompt {
            id: PROMPT_ID,
            seen: None,
        });
        self.delivery = Delivery::Queued;
        self.phase = Phase::Prompting;
    }

    fn read_line(&mut self, line: &str) -> Vec<Event> {
        let Ok(Value::Object(record)) = serde_json::from_str::<Value>(line) else {
            return vec![outside(line)];
        };
        if matches!(self.phase, Phase::Over | Phase::Reporting { .. }) {
            return Vec::new();
        }
        match acp::inbound(&record) {
            Some(Inbound::Request { id, method, params }) => {
                self.on_request(id, method, params, line)
            }
            Some(Inbound::Notification {
                method: "session/update",
                params: Some(params),
            }) => self.on_update(params, line),
            Some(Inbound::Response { id }) => self.on_response(id, &record, line),
            _ => vec![outside(line)],
        }
    }

    /// Answers a request of the CLI, which waits for it. None is expected:
    /// permissions are skipped and no question form is advertised.
    fn on_request(
        &mut self,
        id: &Value,
        method: &str,
        params: Option<&Map<String, Value>>,
        line: &str,
    ) -> Vec<Event> {
        let allowed = (method == "session/request_permission")
            .then(|| acp::select_permission(id, params, "allow_once"))
            .flatten();
        if let Some(reply) = allowed {
            self.stdin.push(reply);
            return Vec::new();
        }
        self.stdin.push(
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": {"code": -32601, "message": "method not found"},
            })
            .to_string(),
        );
        vec![outside(line)]
    }

    fn on_response(&mut self, id: u64, record: &Map<String, Value>, line: &str) -> Vec<Event> {
        let error = record.get("error");
        let result = record.get("result");
        if let Some(at) = self.open_prompts.iter().position(|open| open.id == id) {
            let prompt = self.open_prompts.remove(at);
            return self.on_prompt_end(&prompt, error, result);
        }
        let step = match (self.phase, id) {
            (Phase::Init, INIT_ID) => "initialize",
            (Phase::New, NEW_ID) => "session/new",
            (Phase::Resume, RESUME_ID) => "session/resume",
            (Phase::Load, LOAD_ID) => "session/load",
            (Phase::Model, MODEL_ID) => "the model",
            (Phase::Effort, EFFORT_ID) => "the effort",
            _ => return vec![outside(line)],
        };
        if let Some(error) = error {
            return self.on_refusal(step, error);
        }
        match self.phase {
            Phase::Init => self.open_conversation(),
            Phase::New => return self.on_new(result),
            Phase::Resume | Phase::Load => self.set_model(),
            Phase::Model => match self.effort.take() {
                Some(effort) => {
                    self.set_option(EFFORT_ID, "thought_level", &effort);
                    self.phase = Phase::Effort;
                }
                None => self.send_prompt(),
            },
            _ => self.send_prompt(),
        }
        Vec::new()
    }

    /// Handles an error during the handshake. The one `session/resume`
    /// gives stands for a missing conversation and for one that cannot be
    /// read; loading it tells them apart. One that was never saved counts as
    /// missing.
    fn on_refusal(&mut self, step: &str, error: &Value) -> Vec<Event> {
        if self.phase == Phase::Resume && self.stored.is_some() {
            self.reopen(LOAD_ID, "session/load");
            self.phase = Phase::Load;
            return Vec::new();
        }
        let message = error.get("message").and_then(Value::as_str);
        let gone = match error.get("code").and_then(Value::as_i64) {
            Some(SESSION_NOT_FOUND) => true,
            Some(INTERNAL_ERROR) => message.is_some_and(|text| text.ends_with(NEVER_SAVED)),
            _ => false,
        };
        self.outcome.lost_session = self.phase == Phase::Load && gone;
        let mut failure = rpc_failure(error);
        failure.shown = format!("{step} was refused: {}", failure.shown);
        self.fail(&failure)
    }

    fn open_conversation(&mut self) {
        if let Some(stored) = &self.stored {
            self.outcome.engine_session = Some(stored.clone());
            self.reopen(RESUME_ID, "session/resume");
            self.phase = Phase::Resume;
        } else {
            let params = json!({"cwd": "/workspace", "mcpServers": []});
            self.request(NEW_ID, "session/new", params);
            self.phase = Phase::New;
        }
    }

    fn on_new(&mut self, result: Option<&Value>) -> Vec<Event> {
        let session = result
            .and_then(|result| result.get("sessionId"))
            .and_then(Value::as_str)
            .filter(|id| is_uuid(id));
        let Some(session) = session else {
            return self.fail(&Failure {
                cause: Cause::Other,
                shown: "session/new gave no usable session id".to_owned(),
            });
        };
        self.outcome.engine_session = Some(session.to_owned());
        if self.append.is_some() {
            self.reopen(RESUME_ID, "session/resume");
            self.phase = Phase::Resume;
        } else {
            self.set_model();
        }
        Vec::new()
    }

    fn on_prompt_end(
        &mut self,
        prompt: &OpenPrompt,
        error: Option<&Value>,
        result: Option<&Value>,
    ) -> Vec<Event> {
        let reported = result
            .and_then(|result| result.get("usage"))
            .and_then(Tokens::read);
        if let Some(tokens) = reported.or(prompt.seen) {
            self.spent = Some(self.spent.unwrap_or_default().plus(tokens));
        }
        if !self.open_prompts.is_empty() {
            return Vec::new();
        }
        let stop = result
            .and_then(|result| result.get("stopReason"))
            .and_then(Value::as_str);
        if matches!(self.phase, Phase::Cancelling { .. }) || stop == Some("cancelled") {
            return self.interrupted();
        }
        if let Some(text) = self.error.take() {
            return self.fail(&Failure::read(&text.raw));
        }
        if let Some(error) = error {
            return self.fail(&rpc_failure(error));
        }
        match stop {
            // A daemon command can still run here. It ends with the process.
            Some("end_turn") if self.answered() => {
                let commands = self.open_commands();
                self.complete((commands > 0).then_some(commands))
            }
            Some("end_turn") => self.fail(&Failure {
                cause: Cause::Other,
                shown: "ended without a metered answer".to_owned(),
            }),
            other => self.fail(&Failure {
                cause: Cause::Other,
                shown: format!(
                    "stopped with {}",
                    codex_text::error_text(other.unwrap_or("no reason"))
                ),
            }),
        }
    }

    /// Ends the turn as failed, at once or when the reset time of its quota
    /// has arrived. The error log is read only here: a failed subagent
    /// writes the same lines while the turn goes on.
    fn fail(&mut self, failure: &Failure) -> Vec<Event> {
        let mut events = self.flush();
        self.classify(failure);
        events.push(log(
            "error",
            format!("antigravity turn failed: {}", failure.shown),
        ));
        if failure.cause == Cause::Login {
            events.push(log(
                "error",
                "antigravity login expired or was refused: log in again, or replace the API key"
                    .to_owned(),
            ));
        }
        self.end(TurnEnd::Failed);
        if failure.cause == Cause::Quota && !self.limit_reported() {
            self.phase = Phase::Reporting {
                deadline: Instant::now() + REPORT_GRACE,
            };
        }
        events
    }

    /// Whether the last failed model call in the error log hit a limit.
    fn limit_reported(&self) -> bool {
        self.report.contains("Error 429")
    }

    fn end_reporting(&mut self) {
        if let Some(limit) = &mut self.outcome.rate_limit {
            limit.reset_unix = reset_time(&self.report);
        }
        self.phase = Phase::Over;
    }

    fn classify(&mut self, failure: &Failure) {
        let detail = failure.shown.clone();
        match failure.cause {
            Cause::Quota => {
                self.outcome.rate_limit = Some(RateLimitSignal {
                    reset_unix: reset_time(&self.report),
                    detail,
                });
            }
            Cause::Overload => self.outcome.overload = Some(OverloadSignal { detail }),
            Cause::Login | Cause::Other => {}
        }
    }

    fn interrupted(&mut self) -> Vec<Event> {
        let events = self.flush();
        self.end(TurnEnd::Interrupted);
        events
    }

    /// Ends the turn as completed. `stopped` is how many commands are cut
    /// with it; `None` when it ends by itself and leaves none open.
    fn complete(&mut self, stopped: Option<u32>) -> Vec<Event> {
        let events = self.flush();
        self.outcome.stopped_commands = stopped;
        self.end(TurnEnd::Completed);
        events
    }

    /// Completes a turn whose engine still waits for background work.
    fn cut(&mut self) -> Vec<Event> {
        self.complete(Some(self.open_commands()))
    }

    fn open_commands(&self) -> u32 {
        let commands = self
            .open_tools
            .values()
            .filter(|work| matches!(work, Work::Requested | Work::Command))
            .count();
        u32::try_from(commands).unwrap_or(u32::MAX)
    }

    fn end(&mut self, end: TurnEnd) {
        self.outcome.end = Some(end);
        self.phase = Phase::Over;
    }

    fn flush(&mut self) -> Vec<Event> {
        self.runs.flush(&mut self.outcome.final_text)
    }

    fn on_update(&mut self, params: &Map<String, Value>, line: &str) -> Vec<Event> {
        let own = params.get("sessionId").and_then(Value::as_str) == Some(self.session());
        let update = params.get("update").and_then(Value::as_object);
        let Some(update) = update.filter(|_| own) else {
            return vec![outside(line)];
        };
        let kind = update.get("sessionUpdate").and_then(Value::as_str);
        if kind == Some("usage_update") {
            return self.on_usage(update);
        }
        // Loading a conversation replays it, and a cancelled one only winds
        // down.
        if self.phase != Phase::Prompting {
            return Vec::new();
        }
        match kind {
            Some("agent_message_chunk") => match acp::chunk_text(update) {
                Some(text) => self.on_text(update, text),
                None => vec![outside(line)],
            },
            Some("agent_thought_chunk") => match acp::chunk_text(update) {
                Some(text) => {
                    let mut events = self.release_error();
                    self.answer = Answer::None;
                    self.drop_count();
                    events.extend(self.runs.push_thought(text, &mut self.outcome.final_text));
                    events
                }
                None => vec![outside(line)],
            },
            Some("tool_call") => self.on_tool_call(update, line),
            Some("tool_call_update") => self.on_tool_update(update, line),
            Some(
                "available_commands_update"
                | "config_option_update"
                | "current_mode_update"
                | "plan"
                | "session_info_update"
                | "user_message_chunk",
            ) => Vec::new(),
            _ => vec![outside(line)],
        }
    }

    /// Gives a held-back text to the stream after all: more of the turn
    /// followed, so the model wrote it.
    fn release_error(&mut self) -> Vec<Event> {
        let Some(text) = self.error.take() else {
            return Vec::new();
        };
        self.message = text.message;
        self.answer = Answer::Unmetered;
        self.since_tool = Since::Text;
        self.runs.push_text(&text.raw)
    }

    fn on_text(&mut self, update: &Map<String, Value>, text: &str) -> Vec<Event> {
        let mut events = self.release_error();
        let message = update.get("messageId").and_then(Value::as_str);
        let goes_on = message.is_some()
            && self.message.as_deref() == message
            && matches!(
                self.answer,
                Answer::Unmetered | Answer::Metered { ahead: true }
            );
        if goes_on {
            self.waiting_since = Some(Instant::now());
            events.extend(self.runs.push_text(text));
            return events;
        }
        events.extend(self.flush());
        if text.starts_with(ERROR_START) && text.ends_with('\n') {
            self.answer = Answer::None;
            self.drop_count();
            self.error = Some(ErrorText {
                raw: text.to_owned(),
                message: message.map(str::to_owned),
                deadline: Instant::now() + ERROR_GRACE,
            });
            return events;
        }
        // The CLI sets a message off from the one before it.
        let follows = self.message.is_some();
        let text = text
            .strip_prefix("\n\n")
            .filter(|_| follows)
            .unwrap_or(text);
        self.message = message.map(str::to_owned);
        if std::mem::replace(&mut self.since_tool, Since::Text) == Since::Count {
            self.meter(true);
        } else {
            self.answer = Answer::Unmetered;
        }
        events.extend(self.runs.push_text(text));
        events
    }

    /// Forgets a token count that something other than a text followed.
    fn drop_count(&mut self) {
        if self.since_tool == Since::Count {
            self.since_tool = Since::Nothing;
        }
    }

    fn meter(&mut self, ahead: bool) {
        self.answer = Answer::Metered { ahead };
        self.waiting_since = Some(Instant::now());
    }

    fn on_usage(&mut self, update: &Map<String, Value>) -> Vec<Event> {
        let count = |key: &str| {
            let value = update.get(key).and_then(Value::as_u64);
            value.filter(|value| *value > 0)
        };
        self.occupancy = count("used").or(self.occupancy);
        self.window = count("size").or(self.window);
        let tokens = update
            .get("_meta")
            .and_then(|meta| meta.get("antigravity"))
            .and_then(|meta| meta.get("turnUsage"))
            .and_then(Tokens::read);
        let (Some(tokens), Some(prompt)) = (tokens, self.open_prompts.last_mut()) else {
            return Vec::new();
        };
        let another = prompt.seen.replace(tokens) != Some(tokens);
        if self.phase != Phase::Prompting {
            return Vec::new();
        }
        let mut events = self.release_error();
        match self.answer {
            Answer::Unmetered => {
                self.meter(false);
                events.extend(self.flush());
            }
            Answer::None if self.since_tool == Since::Nothing => self.since_tool = Since::Count,
            // The answer has its count, so another one is that of a later
            // model call, whose text is still to come.
            Answer::Metered { .. } if another => self.since_tool = Since::Count,
            Answer::Metered { .. } | Answer::None => {}
        }
        events
    }

    /// Notes that a tool call moved, after which a text is no answer.
    fn on_tool(&mut self) {
        self.answer = Answer::None;
        self.since_tool = Since::Nothing;
    }

    fn on_tool_call(&mut self, update: &Map<String, Value>, line: &str) -> Vec<Event> {
        let mut events = self.release_error();
        events.extend(self.flush());
        self.on_tool();
        let Some(Event::ToolStarted(mut started)) = acp::tool_call_event(update, tool_name) else {
            events.push(outside(line));
            return events;
        };
        rename_args(&mut started.args);
        self.open_tools
            .insert(started.call_id.clone(), work(update));
        events.push(Event::ToolStarted(started));
        // A call that ends at once comes in one frame.
        let ended = update.get("status").and_then(Value::as_str);
        if matches!(ended, Some("completed" | "failed")) {
            events.extend(self.finish_tool(update, line));
        }
        events
    }

    fn on_tool_update(&mut self, update: &Map<String, Value>, line: &str) -> Vec<Event> {
        // The model is not woken for a command that a signal ended, so the
        // answer before it stands, and one still being written goes on.
        let id = update.get("toolCallId").and_then(Value::as_str);
        let running = id.and_then(|id| self.open_tools.get(id));
        let killed = matches!(running, Some(Work::Requested | Work::Command))
            && update.get("status").and_then(Value::as_str) == Some("failed")
            && update.get("rawOutput").and_then(exit_code) == Some(-1);
        let mut events = Vec::new();
        if killed {
            self.waiting_since = Some(Instant::now());
        } else {
            events.extend(self.flush());
            self.on_tool();
        }
        events.extend(self.finish_tool(update, line));
        events
    }

    /// Closes an open call when the update ends it. One that is not open
    /// has ended before.
    fn finish_tool(&mut self, update: &Map<String, Value>, line: &str) -> Vec<Event> {
        let Some(id) = update.get("toolCallId").and_then(Value::as_str) else {
            return vec![outside(line)];
        };
        let Some(work) = self.open_tools.get(id).copied() else {
            return Vec::new();
        };
        if update.get("status").and_then(Value::as_str) == Some("pending") {
            return Vec::new();
        }
        let ended = acp::tool_update(update, |output| {
            matches!(work, Work::Requested | Work::Command).then(|| CommandEnd {
                exit_code: exit_code(output),
            })
        });
        match ended {
            ToolUpdate::Finished(event) => {
                self.open_tools.remove(id);
                let completed = update.get("status").and_then(Value::as_str) == Some("completed");
                if work == Work::Subagent && completed {
                    self.launched += 1;
                }
                vec![*event]
            }
            ToolUpdate::Silent => Vec::new(),
            ToolUpdate::Outside => vec![outside(line)],
        }
    }

    /// Whether a subagent may still wake the model. One the transcript does
    /// not name counts as running.
    fn subagent_running(&self) -> bool {
        self.launched > self.children.len() || self.children.values().any(|running| *running)
    }

    /// When an answered turn stops waiting; `None` while something that
    /// has no limit of its own can still wake the model.
    fn wait_deadline(&self) -> Option<Instant> {
        let workflow = self.open_tools.values().any(|work| *work == Work::Workflow);
        if !self.answered() || self.waking || workflow || self.subagent_running() {
            return None;
        }
        let requested = !self.open_tools.is_empty()
            && self
                .open_tools
                .values()
                .all(|work| *work == Work::Requested);
        let grace = if requested {
            REQUESTED_GRACE
        } else {
            MOVED_GRACE
        };
        self.waiting_since.map(|since| since + grace)
    }

    /// Follows the subagents and the model's calls through the transcript.
    fn on_step(&mut self, step: &Value) {
        let content = step.get("content").and_then(Value::as_str);
        let content = content.unwrap_or_default();
        match step.get("type").and_then(Value::as_str) {
            Some("GENERIC") => {
                if let Some((_, created)) = content.split_once("Created the following subagent:")
                    && let Some(id) = quoted_after(created, "\"conversationId\":")
                {
                    self.set_child(id, true);
                }
                if step.get("status").and_then(Value::as_str) == Some("ERROR") {
                    self.on_refused_message(content);
                }
            }
            Some("SYSTEM_MESSAGE") => {
                let Some((head, message)) = content.split_once(" content=") else {
                    return;
                };
                self.waking |= head.contains("priority=MESSAGE_PRIORITY_HIGH");
                let ended = message
                    .strip_prefix("Subagent ")
                    .and_then(|rest| rest.split_once(" has gone idle"))
                    .map(|(id, _)| id)
                    .or_else(|| {
                        let (named, _) = message.split_once(" encountered an error")?;
                        quoted_after(named, " with id ")
                    });
                if let Some(id) = ended {
                    self.set_child(id, false);
                }
            }
            Some("ERROR_MESSAGE") => self.waking = true,
            Some("PLANNER_RESPONSE") => {
                match step.get("status").and_then(Value::as_str) {
                    Some("ERROR") => self.waking = true,
                    Some("DONE") => {
                        // This line can be read before the answer it tells
                        // of, so the wait starts anew.
                        if self.waking {
                            self.waiting_since = Some(Instant::now());
                        }
                        self.waking = false;
                    }
                    _ => {}
                }
                // The results of the calls before this answer are all in.
                self.messaged.clear();
                let calls = step.get("tool_calls").and_then(Value::as_array);
                for call in calls.into_iter().flatten() {
                    self.on_child_call(call);
                }
            }
            _ => {}
        }
    }

    /// A message starts an idle subagent again, and a kill ends one.
    fn on_child_call(&mut self, call: &Value) {
        let args = call.get("args");
        let arg = |key: &str| args.and_then(|args| args.get(key));
        match call.get("name").and_then(Value::as_str) {
            Some("send_message") => {
                if let Some(id) = arg("Recipient").and_then(Value::as_str) {
                    let before = self.children.get(id).copied();
                    self.set_child(id, true);
                    if before != Some(true) && self.children.contains_key(id) {
                        self.messaged.insert(id.to_owned(), before.is_some());
                    }
                }
            }
            Some("manage_subagents") => match arg("Action").and_then(Value::as_str) {
                Some("kill_all") => self.children.values_mut().for_each(|run| *run = false),
                Some("kill") => {
                    let ids = arg("ConversationIds").and_then(Value::as_array);
                    for id in ids.into_iter().flatten().filter_map(Value::as_str) {
                        self.set_child(id, false);
                    }
                }
                _ => {}
            },
            _ => {}
        }
    }

    /// Undoes what a message to a subagent changed when the CLI refused to
    /// send it: the subagent was killed, or there is none with that id.
    fn on_refused_message(&mut self, error: &str) {
        let named = |id: &str| error.contains(&format!("\"{id}\""));
        let children = &mut self.children;
        self.messaged.retain(|id, known| {
            if !named(id) {
                return true;
            }
            if *known {
                children.insert(id.clone(), false);
            } else {
                children.remove(id);
            }
            false
        });
    }

    fn set_child(&mut self, id: &str, running: bool) {
        if let Some(child) = self.children.get_mut(id) {
            *child = running;
        } else if is_uuid(id) && self.children.len() < CHILDREN_MAX {
            self.children.insert(id.to_owned(), running);
        }
    }
}

impl TurnParser for AntigravityAcpParser {
    fn feed_line(&mut self, line: &str) -> Vec<Event> {
        let line = line.trim();
        if line.is_empty() {
            return Vec::new();
        }
        self.read_line(line)
    }

    /// Reads the CLI's log. It stays in the raw log, but for a full disk:
    /// the CLI goes on without saving the conversation.
    fn feed_stderr_line(&mut self, line: &str) -> Vec<Event> {
        if is_model_error(line) {
            self.report.clear();
            self.report
                .push_str(&line[..line.floor_char_boundary(REPORT_MAX_BYTES)]);
        }
        if matches!(self.phase, Phase::Reporting { .. }) && self.limit_reported() {
            self.end_reporting();
        }
        let full = [
            "no space left on device",
            "disk is full",
            "No space left on device",
        ]
        .iter()
        .any(|cause| line.contains(cause));
        if !full || std::mem::replace(&mut self.disk_full, true) {
            return Vec::new();
        }
        vec![log(
            "error",
            "antigravity could not save its state: no space left on device".to_owned(),
        )]
    }

    fn engine_session(&self) -> Option<String> {
        self.outcome.engine_session.clone()
    }

    fn occupancy(&self) -> Option<u64> {
        self.occupancy
    }

    fn context_window(&self) -> Option<u64> {
        self.window
    }

    fn interrupt(&mut self) -> bool {
        match self.phase {
            Phase::Prompting => {
                self.stdin.push(acp::cancel(self.session()));
                self.phase = Phase::Cancelling {
                    deadline: Instant::now() + CANCEL_GRACE,
                };
            }
            Phase::Cancelling { .. } => {}
            Phase::Over => return false,
            _ => self.end(TurnEnd::Interrupted),
        }
        true
    }

    fn feed_transcript_line(&mut self, key: &str, line: &str) -> Vec<Event> {
        if key == OWN_TRANSCRIPT_KEY
            && let Ok(step) = serde_json::from_str(line)
        {
            self.on_step(&step);
        }
        Vec::new()
    }

    fn own_transcript(&self) -> Option<String> {
        let session = self
            .outcome
            .engine_session
            .as_ref()
            .or(self.stored.as_ref());
        session.filter(|id| is_uuid(id)).map(|id| {
            format!(
                ".gemini/antigravity-cli/brain/{id}/.system_generated/logs/transcript_full.jsonl"
            )
        })
    }

    fn deadline(&self) -> Option<Instant> {
        match self.phase {
            Phase::Prompting => match &self.error {
                Some(text) => Some(text.deadline),
                None => self.wait_deadline(),
            },
            Phase::Reporting { deadline } | Phase::Cancelling { deadline } => Some(deadline),
            _ => None,
        }
    }

    fn on_deadline(&mut self) -> Vec<Event> {
        match self.phase {
            Phase::Prompting => match self.error.take() {
                // The CLI drops the answer to an input that arrived while
                // the failing call ran.
                Some(text) => {
                    self.stdin.push(acp::cancel(self.session()));
                    self.fail(&Failure::read(&text.raw))
                }
                None => self.cut(),
            },
            Phase::Reporting { .. } => {
                self.end_reporting();
                Vec::new()
            }
            Phase::Cancelling { .. } => self.interrupted(),
            _ => Vec::new(),
        }
    }

    fn background_wait(&self) -> bool {
        self.phase == Phase::Prompting && (!self.open_tools.is_empty() || self.answered())
    }

    fn answer_waiting(&self) -> bool {
        self.phase == Phase::Prompting && !self.open_prompts.is_empty() && self.answered()
    }

    fn on_ceiling(&mut self) -> Option<(Duration, Vec<Event>)> {
        self.answer_waiting().then(|| (Duration::ZERO, self.cut()))
    }

    fn take_stdin(&mut self) -> Vec<String> {
        if self.delivery == Delivery::Queued {
            self.delivery = Delivery::Drained;
        }
        std::mem::take(&mut self.stdin)
    }

    fn turn_over(&self) -> bool {
        self.phase == Phase::Over
    }

    fn finish(mut self: Box<Self>) -> TurnOutcome {
        // The stream can end between an error and the answer to its prompt.
        if self.outcome.end.is_none()
            && let Some(text) = self.error.take()
        {
            self.classify(&Failure::read(&text.raw));
            self.outcome.end = Some(TurnEnd::Failed);
        }
        if self.answer_waiting() {
            let _ = self.flush();
        }
        if self.delivery != Delivery::Drained {
            self.outcome.input_undelivered = true;
        }
        // A prompt without a result spent what was last reported for it.
        let spent = self
            .open_prompts
            .iter()
            .filter_map(|prompt| prompt.seen)
            .chain(self.spent)
            .reduce(Tokens::plus);
        self.outcome.usage = spent.map(|tokens| TurnUsage {
            input_tokens: tokens.input,
            cached_input_tokens: Some(tokens.cached),
            output_tokens: tokens.output,
            cost_usd: None,
        });
        self.outcome
    }
}

fn log(level: &str, message: String) -> Event {
    Event::Log(Log {
        level: level.to_owned(),
        message,
    })
}

/// The event of a line the parser has no reading for, without what it may
/// quote from a provider.
fn outside(line: &str) -> Event {
    log(
        "warn",
        format!(
            "{UNRECOGNIZED_OUTPUT}{}",
            codex_text::fit_json_line(line, codex_text::error_text)
        ),
    )
}

/// The failure a JSON-RPC error stands for.
fn rpc_failure(error: &Value) -> Failure {
    let message = error.get("message").and_then(Value::as_str);
    let mut failure = Failure::read(message.unwrap_or("no error message"));
    if error.get("code").and_then(Value::as_i64) == Some(AUTH_REQUIRED) {
        failure.cause = Cause::Login;
    }
    failure
}

/// The first quoted string behind `mark`.
fn quoted_after<'a>(text: &'a str, mark: &str) -> Option<&'a str> {
    let (_, rest) = text.split_once(mark)?;
    rest.split('"').nth(1)
}

fn exit_code(output: &Value) -> Option<i64> {
    output.get("exit_code").and_then(Value::as_i64)
}

/// The tool of a call in the names every engine shares. A call of a kit's
/// server is named after the server and its tool.
fn tool_name(update: &Map<String, Value>) -> Option<String> {
    let name = update.get("name").and_then(Value::as_str)?;
    let input = |key: &str| update.get("rawInput")?.get(key)?.as_str();
    Some(match name {
        "" => return None,
        "run_command" => "bash".to_owned(),
        "read_file" => "read".to_owned(),
        "write_file" => "write".to_owned(),
        "edit_file" => "edit".to_owned(),
        "search_web" => "web_search".to_owned(),
        "invoke_subagent" => "task".to_owned(),
        "call_mcp_tool" => match (input("ServerName"), input("ToolName")) {
            (Some(server), Some(tool)) => format!("mcp__{server}__{tool}"),
            _ => name.to_owned(),
        },
        _ => name.to_owned(),
    })
}

/// Gives the file and the command of a call the names the other engines
/// use; written files are found by them.
fn rename_args(args: &mut Value) {
    let Some(args) = args.as_object_mut() else {
        return;
    };
    for (from, to) in [("Path", "file_path"), ("CommandLine", "command")] {
        if let Some(value) = args.remove(from) {
            args.insert(to.to_owned(), value);
        }
    }
}

fn work(update: &Map<String, Value>) -> Work {
    match update.get("name").and_then(Value::as_str) {
        Some("run_command") => {
            let input = |key: &str| update.get("rawInput").and_then(|input| input.get(key));
            let wait = input("WaitMsBeforeAsync").and_then(Value::as_u64);
            let asked = wait.is_some_and(|wait| wait <= REQUESTED_WAIT_MS)
                && input("NotificationTimeoutSeconds").is_none();
            if asked {
                Work::Requested
            } else {
                Work::Command
            }
        }
        Some("invoke_subagent") => Work::Subagent,
        Some("run_workflow") => Work::Workflow,
        _ => Work::Other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_what_the_cli_would_run_is_escaped() {
        for (text, sent) in [
            ("plain /usage", "plain /usage"),
            ("/usage", "\u{200b}/usage"),
            (" \n/compact now", " \n\u{200b}/compact now"),
            ("\u{a0}/usage", "\u{a0}\u{200b}/usage"),
            ("/goal", "\u{200b}/goal"),
            ("read the /goal docs", "read the \u{200b}/goal docs"),
            ("a\n/goal b `/goal`", "a\n\u{200b}/goal b `\u{200b}/goal`"),
            ("/goals and /goal_x", "\u{200b}/goals and /goal_x"),
            ("see /goals", "see /goals"),
            ("", ""),
            ("\u{e9}/goal \u{e9}", "\u{e9}\u{200b}/goal \u{e9}"),
        ] {
            assert_eq!(escape_slash_text(text), sent, "{text:?}");
            assert_eq!(escape_slash_text(text).replace(ESCAPE, ""), text);
        }
        let many = "/goal ".repeat(ESCAPES_MAX + 5);
        assert_eq!(
            escape_slash_text(&many).matches(ESCAPE).count(),
            ESCAPES_MAX
        );
    }

    #[test]
    fn durations_are_read_as_whole_seconds() {
        for (text, secs) in [
            ("7s", Some(7)),
            ("7.5s", Some(8)),
            ("2h10m5s", Some(7805)),
            ("500ms", Some(1)),
            ("1m0.25s", Some(61)),
            ("", None),
            ("soon", None),
            ("5", None),
            ("5d", None),
            ("1..5s", None),
            ("99999999999999999999s", None),
        ] {
            assert_eq!(duration_secs(text), secs, "{text:?}");
        }
    }

    #[test]
    fn a_reset_in_the_past_falls_back_to_the_delay() {
        let line = "metadata:map[quotaResetDelay:2h10m5s \
                    quotaResetTimeStamp:2020-01-01T00:00:00Z] reason:QUOTA_EXHAUSTED]]";
        let reset = reset_time(line).expect("the line names a delay");
        assert!((reset - now_unix_secs() - 7805).abs() <= 2, "{reset}");
        let line = line.replace("2020", "2099");
        assert_eq!(reset_time(&line), rfc3339_secs("2099-01-01T00:00:00Z"));
        assert_eq!(reset_time("nothing here"), None);
    }

    #[test]
    fn a_failure_is_named_by_its_first_code() {
        for (raw, cause, shown) in [
            (
                "\n\u{26a0} agent executor error: generating and executing: Error 503, Message: \
                 upstream said Error 429, Message: slow, Status: BUSY, Status: UNAVAILABLE, \
                 Details: [map[a:b]]\n",
                Cause::Overload,
                "Error 503 UNAVAILABLE: upstream said Error 429, Message: slow, Status: BUSY",
            ),
            (
                "\n\u{26a0} You have exhausted your quota on this model.\n",
                Cause::Quota,
                "You have exhausted your quota on this model.",
            ),
            (
                "\n\u{26a0} Authentication expired. Please log back in.\n",
                Cause::Login,
                "Authentication expired. Please log back in.",
            ),
            (
                "\n\u{26a0} There was a network issue connecting to the server, please try \
                 again.\n",
                Cause::Other,
                "There was a network issue connecting to the server, please try again.",
            ),
        ] {
            let failure = Failure::read(raw);
            assert_eq!((failure.cause, failure.shown.as_str()), (cause, shown));
        }
    }
}
