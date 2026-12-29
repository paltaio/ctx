//! One `antigravity acp` turn: the handshake, the prompt, and the end.
//!
//! The CLI answers a prompt with `end_turn` whether the turn worked or
//! not, and it keeps a prompt open while background work can still wake
//! the model. So the parser decides both from the stream: an answer is a
//! text with the token count of its model call beside it, and a failure
//! is a text in the shape the CLI gives its own errors.
//!
//! Text for the running turn is another prompt on the same conversation.
//! The CLI answers the older prompt at once and goes on under the newer
//! one, so the turn ends when every prompt has its answer.

use std::collections::BTreeMap;
use std::time::Duration;

use serde_json::{Map, Value, json};
use tokio::time::Instant;

use ctx_engine::{
    NativeOp, NativeQuestion, OWN_TRANSCRIPT_KEY, OverloadSignal, RateLimitSignal, StopCause,
    TurnOutcome, TurnParser, TurnSpec, TurnUsage, UNRECOGNIZED_OUTPUT,
};
use ctx_wire::wire::{CarryDelivery, Event, Log, QuestionOption, QuestionSpec};

use super::subagents::{Subagents, transcript_path};
use crate::acp::{self, CommandEnd, DeltaRuns, Inbound, ToolUpdate};
use crate::claude::is_uuid;
use crate::codex_text;
use crate::helpers::{
    PromptCarry, Reply, frame, model_stop, now_unix_secs, rfc3339_secs, set_stop,
};

/// Request ids, one per step of the handshake. Prompts for the running
/// turn count on from the last.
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

/// The longest the CLI waits for a command or a workflow in the foreground,
/// whatever the model asks for.
const FOREGROUND_MAX_MS: u64 = 10_000;

/// The most of a log line that is kept.
const REPORT_MAX_BYTES: usize = 64 * 1024;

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
            "clientCapabilities": {"elicitation": {"form": {}}},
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

#[derive(Debug)]
enum PriorEnd {
    Completed,
    Interrupted,
    Failure(Failure),
    Stop(StopCause, String),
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

/// A text written into the running turn.
#[derive(Debug)]
struct Steer {
    /// The id of its prompt.
    id: u64,
    /// The step of a context-budget notice; `None` for any other text.
    step: Option<u64>,
    fate: Fate,
    owed: Owed,
}

/// What is known of a steer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Fate {
    Sent,
    /// It is part of the conversation.
    Taken,
    Refused,
}

/// Whether the model still owes an answer to a steer. The one that was
/// already being written is no answer to it, and the stream does not say
/// which model call reads it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum Owed {
    #[default]
    Nothing,
    /// The steer came while a model call ran, or could have run.
    AfterThisCall,
    /// The next answer is for it.
    Next,
    /// An answer came since, of a call that may have begun before.
    Perhaps,
}

/// A question form the CLI waits for.
#[derive(Debug)]
struct Form {
    /// The id of its request.
    request: Value,
    /// The tool call that asked, which also names the form.
    call: String,
    fields: Vec<Field>,
}

/// One question of a form: its key, and the key of the text field beside
/// its choices.
#[derive(Debug)]
struct Field {
    key: String,
    other: Option<String>,
    /// Each choice as its label and the value that stands for it.
    choices: Vec<(String, String)>,
    many: bool,
}

/// A tool call without an end.
#[derive(Debug, Clone, Copy)]
struct OpenTool {
    work: Work,
    /// When the model goes on without it; `None` while it waits for the end.
    left_at: Option<Instant>,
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
pub(super) struct Failure {
    cause: Cause,
    pub(super) shown: String,
}

impl Failure {
    /// Reads an error the CLI wrote: `Error <code>, Message: <sentence>,
    /// Status: <name>, Details: [...]`, or a sentence of its own. The
    /// provider's sentence can quote another code, so the first one counts.
    pub(super) fn read(raw: &str) -> Self {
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
    carry: PromptCarry,
    open_prompts: Vec<OpenPrompt>,
    /// The usage of the prompts that have a result.
    spent: Option<Tokens>,
    steers: Vec<Steer>,
    forms: Vec<Form>,
    /// Forms not yet given to the caller.
    asked: Vec<NativeQuestion>,
    /// The ids of forms the CLI gave up on, not yet given to the caller.
    closed: Vec<String>,
    stdin: Vec<String>,
    outcome: TurnOutcome,
    runs: DeltaRuns,
    /// The message the last text chunk belongs to.
    message: Option<String>,
    answer: Answer,
    answer_has_text: bool,
    reply: Reply,
    since_tool: Since,
    /// Since when an answered turn waits.
    waiting_since: Option<Instant>,
    error: Option<ErrorText>,
    /// A later prompt can still be refused after the earlier result arrives.
    prior_end: Option<PriorEnd>,
    open_tools: BTreeMap<String, OpenTool>,
    /// The subagents the stream saw start. It never says that one ended.
    launched: usize,
    subagents: Subagents,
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
            carry: PromptCarry::of(t),
            subagents: Subagents::new(kit_servers(t)),
            ..Self::default()
        }
    }

    /// Only a metered text can start a wait while the prompt is open.
    fn answered(&self) -> bool {
        matches!(self.answer, Answer::Metered { .. })
            && self.answer_has_text
            && self.reply == Reply::Text
            && self.error.is_none()
            && matches!(self.owed(), Owed::Nothing | Owed::Perhaps)
    }

    /// What the model owes to the steers. The last one that was not refused
    /// tells: an answer to it comes no sooner than one to those before it.
    fn owed(&self) -> Owed {
        self.owed_through(u64::MAX)
    }

    fn owed_through(&self, id: u64) -> Owed {
        self.steers
            .iter()
            .rev()
            .find(|steer| steer.id <= id && steer.fate != Fate::Refused)
            .map_or(Owed::Nothing, |steer| steer.owed)
    }

    /// Whether an answered turn waits for something that can still wake the
    /// model. When the answer may not be the one to the steer and no work is
    /// left, a model call runs instead, and its silence is a stall.
    fn parked(&self) -> bool {
        self.answered()
            && (self.owed() == Owed::Nothing
                || !self.open_tools.is_empty()
                || self.subagent_running())
    }

    fn session(&self) -> &str {
        self.outcome.engine_session.as_deref().unwrap_or_default()
    }

    /// The conversation of the turn, which a resumed one knows before the
    /// CLI does.
    fn conversation(&self) -> &str {
        let session = self.outcome.engine_session.as_ref();
        session.or(self.stored.as_ref()).map_or("", String::as_str)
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
        self.write_prompt(PROMPT_ID, &prompt);
        self.delivery = Delivery::Queued;
        self.phase = Phase::Prompting;
    }

    fn write_prompt(&mut self, id: u64, text: &str) {
        let params = json!({
            "sessionId": self.session(),
            "prompt": [{"type": "text", "text": text}],
        });
        self.request(id, "session/prompt", params);
        self.open_prompts.push(OpenPrompt { id, seen: None });
    }

    /// Writes a text into the running turn. `false` when the turn is ending
    /// or has failed, and while the CLI waits for an answer to a question: it
    /// refuses a prompt then.
    fn write_steer(&mut self, step: Option<u64>, text: &str) -> bool {
        if self.phase != Phase::Prompting
            || self.open_prompts.is_empty()
            || self.error.is_some()
            || !self.forms.is_empty()
        {
            return false;
        }
        let idle = matches!(self.answer, Answer::Metered { .. })
            && self.since_tool != Since::Count
            && !self.waking;
        let owed = if idle && self.owed() == Owed::Nothing {
            Owed::Next
        } else {
            Owed::AfterThisCall
        };
        let id = self.steers.last().map_or(PROMPT_ID, |steer| steer.id) + 1;
        self.write_prompt(id, &escape_slash_text(text));
        self.steers.push(Steer {
            id,
            step,
            fate: Fate::Sent,
            owed,
        });
        true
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
            Some(Inbound::Notification {
                method: "$/cancel_request",
                params: Some(params),
            }) => {
                let request = params.get("requestId");
                self.close_forms(|form| Some(&form.request) == request);
                Vec::new()
            }
            Some(Inbound::Response { id }) => self.on_response(id, &record, line),
            _ => vec![outside(line)],
        }
    }

    /// Answers a request of the CLI, which waits for it. A question form is
    /// answered later; permissions are skipped, so no other is expected.
    fn on_request(
        &mut self,
        id: &Value,
        method: &str,
        params: Option<&Map<String, Value>>,
        line: &str,
    ) -> Vec<Event> {
        if method == "elicitation/create" {
            return self.on_form(id, params, line);
        }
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

    /// Hands a question form to the caller. One that cannot be shown, such as
    /// that of a kit's server, is declined, and so is one of a turn that is
    /// ending. The CLI then tells the model that the user skipped it.
    fn on_form(
        &mut self,
        id: &Value,
        params: Option<&Map<String, Value>>,
        line: &str,
    ) -> Vec<Event> {
        let call = params
            .and_then(|params| params.get("toolCallId"))
            .and_then(Value::as_str);
        let properties = params
            .and_then(|params| params.get("requestedSchema"))
            .and_then(|schema| schema.get("properties"))
            .and_then(Value::as_object);
        let (fields, questions): (Vec<Field>, Vec<QuestionSpec>) = properties
            .map(|properties| (1..).map_while(|n| question(properties, n)).unzip())
            .unwrap_or_default();
        let prompting = self.phase == Phase::Prompting;
        let Some(call) = call.filter(|_| prompting && !questions.is_empty()) else {
            self.stdin
                .push(acp::reply(id, json!({"action": "decline"})));
            return if prompting {
                vec![outside(line)]
            } else {
                Vec::new()
            };
        };
        self.forms.push(Form {
            request: id.clone(),
            call: call.to_owned(),
            fields,
        });
        self.asked.push(NativeQuestion {
            id: call.to_owned(),
            node: None,
            questions,
            is_async: false,
        });
        Vec::new()
    }

    /// Takes the open form with this id.
    fn take_form(&mut self, id: &str) -> Option<Form> {
        let at = self.forms.iter().position(|form| form.call == id)?;
        Some(self.forms.remove(at))
    }

    /// Drops the forms the CLI no longer waits for.
    fn close_forms(&mut self, over: impl Fn(&Form) -> bool) {
        let closed = self.forms.extract_if(.., |form| over(form));
        self.closed.extend(closed.map(|form| form.call));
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
        let stop = result
            .and_then(|result| result.get("stopReason"))
            .and_then(Value::as_str);
        self.mark_steers(prompt.id, error.is_some(), stop);
        if !self.open_prompts.is_empty() {
            return self.on_older_end(prompt, error, stop);
        }
        let cancelling = matches!(self.phase, Phase::Cancelling { .. });
        if cancelling && stop.is_some_and(|reason| !matches!(reason, "cancelled" | "end_turn")) {
            let events = self.flush();
            self.end(model_stop(stop));
            return events;
        }
        if cancelling || stop == Some("cancelled") {
            return self.interrupted();
        }
        if let Some(text) = self.error.take() {
            return self.fail(&Failure::read(&text.raw));
        }
        let failure = if let Some(error) = error {
            if prompt.id == PROMPT_ID {
                return self.fail(&rpc_failure(error));
            }
            match self.prior_end.take() {
                Some(PriorEnd::Failure(failure)) => return self.fail(&failure),
                Some(PriorEnd::Interrupted) => return self.interrupted(),
                Some(PriorEnd::Stop(cause, shown)) => Some((cause, shown)),
                Some(PriorEnd::Completed) => None,
                None => return self.fail(&rpc_failure(error)),
            }
        } else {
            self.prompt_failure(stop, self.owed())
        };
        if let Some((cause, shown)) = failure {
            let mut events = self.flush();
            events.push(log("error", format!("antigravity turn failed: {shown}")));
            self.end(cause);
            return events;
        }
        let commands = self.open_commands();
        self.complete((commands > 0).then_some(commands))
    }

    fn prompt_failure(&self, stop: Option<&str>, owed: Owed) -> Option<(StopCause, String)> {
        if stop == Some("end_turn") {
            let counted =
                matches!(self.answer, Answer::Metered { .. }) || self.since_tool == Since::Count;
            let cause = if counted && matches!(owed, Owed::Nothing | Owed::Perhaps) {
                self.reply.cause()
            } else {
                StopCause::Error
            };
            let message = match cause {
                StopCause::Completed => return None,
                StopCause::EmptyReply => "ended without a reply",
                _ => "ended without a metered answer",
            };
            return Some((cause, message.to_owned()));
        }
        let reason = codex_text::error_text(stop.unwrap_or("no reason"));
        Some((model_stop(stop), format!("stopped with {reason}")))
    }

    /// Notes what the end of a prompt says about the steers. A result means
    /// that the CLI has the text. It gives an older prompt its result as it
    /// takes the next steer, so that one counts as taken too, and those behind
    /// it do not. The result of a cancel says nothing of the next steer, which
    /// the CLI can still refuse.
    ///
    /// A prompt that ends by itself while a steer is on its way looks the
    /// same. That steer is lost if the process dies before it reads it.
    fn mark_steers(&mut self, id: u64, failed: bool, stop: Option<&str>) {
        if let Some(steer) = self.steers.iter_mut().find(|steer| steer.id == id) {
            steer.fate = if failed { Fate::Refused } else { Fate::Taken };
        }
        if stop == Some("end_turn") {
            let mut later = self.steers.iter_mut().filter(|steer| steer.id > id);
            if let Some(next) = later.find(|steer| steer.fate != Fate::Refused) {
                next.fate = Fate::Taken;
            }
        }
    }

    /// Handles the end of a prompt while a later one is open.
    fn on_older_end(
        &mut self,
        prompt: &OpenPrompt,
        error: Option<&Value>,
        stop: Option<&str>,
    ) -> Vec<Event> {
        if let Some(error) = error {
            if prompt.id == PROMPT_ID && self.phase == Phase::Prompting {
                self.stdin.push(acp::cancel(self.session()));
                return self.fail(&rpc_failure(error));
            }
            return Vec::new();
        }
        let mut events = Vec::new();
        if matches!(self.phase, Phase::Cancelling { .. }) {
            if stop.is_some_and(|reason| !matches!(reason, "cancelled" | "end_turn")) {
                self.error = None;
            } else if matches!(self.prior_end, Some(PriorEnd::Stop(..))) {
                return events;
            }
        }
        self.prior_end = Some(if let Some(text) = self.error.take() {
            let failure = Failure::read(&text.raw);
            if self.phase == Phase::Prompting {
                events.push(log(
                    "warn",
                    format!(
                        "an antigravity model call failed, and the turn goes on with the next \
                         input: {}",
                        failure.shown
                    ),
                ));
            }
            PriorEnd::Failure(failure)
        } else if stop == Some("cancelled") {
            PriorEnd::Interrupted
        } else if let Some((cause, shown)) = self.prompt_failure(stop, self.owed_through(prompt.id))
        {
            PriorEnd::Stop(cause, shown)
        } else {
            PriorEnd::Completed
        });
        self.reply = Reply::Empty;
        if self.since_tool == Since::Text {
            self.since_tool = Since::Nothing;
        }
        events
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
        self.end(StopCause::Error);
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
        let cause = match self.prior_end {
            Some(PriorEnd::Stop(cause, _)) if matches!(self.phase, Phase::Cancelling { .. }) => {
                cause
            }
            _ => StopCause::Interrupted,
        };
        self.end(cause);
        events
    }

    /// Ends the turn as completed. `stopped` is how many commands are cut
    /// with it; `None` when it ends by itself and leaves none open.
    fn complete(&mut self, stopped: Option<u32>) -> Vec<Event> {
        let events = self.flush();
        self.outcome.stopped_commands = stopped;
        self.end(StopCause::Completed);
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
            .filter(|tool| matches!(tool.work, Work::Requested | Work::Command))
            .count();
        u32::try_from(commands).unwrap_or(u32::MAX)
    }

    fn end(&mut self, cause: StopCause) {
        self.forms.clear();
        set_stop(&mut self.outcome, cause);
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
                    self.prior_end = None;
                    let mut events = self.release_error();
                    self.leave_tools();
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

    /// Notes that the model did something, so the turn goes on. It wrote a
    /// text that is held back, which the stream gets after all.
    fn release_error(&mut self) -> Vec<Event> {
        let Some(text) = self.error.take() else {
            return Vec::new();
        };
        self.message = text.message;
        self.answer_has_text = true;
        self.answer = Answer::Unmetered;
        self.since_tool = Since::Text;
        self.reply.text(&text.raw);
        self.runs.push_text(&text.raw)
    }

    fn on_text(&mut self, update: &Map<String, Value>, text: &str) -> Vec<Event> {
        self.prior_end = None;
        let mut events = self.release_error();
        self.leave_tools();
        let message = update.get("messageId").and_then(Value::as_str);
        let goes_on = message.is_some()
            && self.message.as_deref() == message
            && matches!(
                self.answer,
                Answer::Unmetered | Answer::Metered { ahead: true }
            );
        if goes_on {
            self.reply.text(text);
            self.answer_has_text |= !text.trim().is_empty();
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
        self.reply.text(text);
        self.answer_has_text = !text.trim().is_empty();
        if std::mem::replace(&mut self.since_tool, Since::Text) == Since::Count {
            // The count already advanced any steers written before it.
            for steer in &mut self.steers {
                if steer.owed == Owed::AfterThisCall {
                    steer.owed = Owed::Perhaps;
                }
            }
            self.answer = Answer::Metered { ahead: true };
            self.waiting_since = Some(Instant::now());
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

    fn advance_steers(&mut self) {
        for steer in &mut self.steers {
            steer.owed = match steer.owed {
                Owed::AfterThisCall => Owed::Perhaps,
                _ => Owed::Nothing,
            };
        }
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
        // The count of a call that ran when a steer was written belongs to
        // the older prompt until that has its result.
        let (Some(tokens), Some(prompt)) = (tokens, self.open_prompts.first_mut()) else {
            return Vec::new();
        };
        let another = prompt.seen.replace(tokens) != Some(tokens);
        if self.phase != Phase::Prompting {
            return Vec::new();
        }
        let mut events = self.release_error();
        if another {
            self.leave_tools();
        }
        match self.answer {
            Answer::Unmetered => {
                self.advance_steers();
                self.answer = Answer::Metered { ahead: false };
                self.waiting_since = Some(Instant::now());
                events.extend(self.flush());
            }
            Answer::None if self.since_tool == Since::Nothing => {
                self.since_tool = Since::Count;
                if another {
                    self.advance_steers();
                }
            }
            Answer::Metered { .. } if another => {
                self.advance_steers();
                self.answer = Answer::None;
                self.since_tool = Since::Count;
            }
            Answer::Metered { .. } | Answer::None => {}
        }
        events
    }

    /// Notes that a model call sent something. It began without the end of
    /// the tools that are still open.
    fn leave_tools(&mut self) {
        let now = Instant::now();
        for tool in self.open_tools.values_mut() {
            tool.left_at = Some(now);
        }
    }

    /// Notes that a tool call moved, after which a text is no answer.
    /// `between_calls` tells that no model call from before runs any more, so
    /// the next one reads every steer.
    fn on_tool(&mut self, between_calls: bool) {
        for steer in &mut self.steers {
            steer.owed = match steer.owed {
                Owed::Nothing => Owed::Nothing,
                Owed::AfterThisCall if !between_calls => Owed::AfterThisCall,
                _ => Owed::Next,
            };
        }
        self.answer = Answer::None;
        self.since_tool = Since::Nothing;
    }

    fn on_tool_call(&mut self, update: &Map<String, Value>, line: &str) -> Vec<Event> {
        self.prior_end = None;
        let mut events = self.release_error();
        events.extend(self.flush());
        self.on_tool(true);
        let Some(Event::ToolStarted(mut started)) =
            acp::tool_call_event(update, |update| tool_name(update, self.subagents.servers()))
        else {
            events.push(outside(line));
            return events;
        };
        self.reply.tool();
        rename_args(&mut started.args);
        self.open_tools
            .insert(started.call_id.clone(), open_tool(update));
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
        let waited_for =
            running.is_some_and(|tool| tool.left_at.is_none_or(|left_at| Instant::now() < left_at));
        let killed = running
            .is_some_and(|tool| matches!(tool.work, Work::Requested | Work::Command))
            && update.get("status").and_then(Value::as_str) == Some("failed")
            && update.get("rawOutput").and_then(exit_code) == Some(-1);
        let mut events = Vec::new();
        if killed {
            self.waiting_since = Some(Instant::now());
        } else {
            events.extend(self.flush());
            self.on_tool(waited_for);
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
        let Some(OpenTool { work, .. }) = self.open_tools.get(id).copied() else {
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
                self.close_forms(|form| form.call == id);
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

    /// Whether a subagent may still wake the model.
    fn subagent_running(&self) -> bool {
        self.subagents.running(self.launched)
    }

    /// When an answered turn stops waiting; `None` while something that
    /// has no limit of its own can still wake the model.
    fn wait_deadline(&self) -> Option<Instant> {
        let mut open = self.open_tools.values().map(|tool| tool.work);
        let workflow = open.any(|work| work == Work::Workflow);
        if !self.parked() || self.waking || workflow || self.subagent_running() {
            return None;
        }
        let requested = !self.open_tools.is_empty()
            && self
                .open_tools
                .values()
                .all(|tool| tool.work == Work::Requested);
        let grace = if requested && self.owed() == Owed::Nothing {
            REQUESTED_GRACE
        } else {
            MOVED_GRACE
        };
        self.waiting_since.map(|since| since + grace)
    }

    /// Follows the model's calls and the subagents through the transcript.
    fn on_step(&mut self, step: &Value) {
        match step.get("type").and_then(Value::as_str) {
            Some("SYSTEM_MESSAGE") => {
                let content = step.get("content").and_then(Value::as_str);
                let head = content.and_then(|text| text.split_once(" content="));
                self.waking |=
                    head.is_some_and(|(head, _)| head.contains("priority=MESSAGE_PRIORITY_HIGH"));
            }
            Some("ERROR_MESSAGE") => self.waking = true,
            Some("PLANNER_RESPONSE") => match step.get("status").and_then(Value::as_str) {
                Some("ERROR") => self.waking = true,
                Some("DONE") => {
                    // This line can be read before the answer it tells of,
                    // so the wait starts anew.
                    if self.waking {
                        self.waiting_since = Some(Instant::now());
                    }
                    self.waking = false;
                }
                _ => {}
            },
            _ => {}
        }
        let session = self.conversation().to_owned();
        self.subagents.read_own(&session, step);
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

    fn steer(&mut self, step: u64, message: &str) -> bool {
        self.write_steer(Some(step), message)
    }

    fn steered(&self) -> u64 {
        let taken = self.steers.iter().filter(|s| s.fate == Fate::Taken);
        taken.filter_map(|steer| steer.step).max().unwrap_or(0)
    }

    fn steer_text(&mut self, text: &str) -> bool {
        self.write_steer(None, text)
    }

    fn unconfirmed_steers(&self) -> Vec<usize> {
        let texts = self.steers.iter().filter(|steer| steer.step.is_none());
        texts
            .enumerate()
            .filter(|(_, steer)| steer.fate != Fate::Taken)
            .map(|(index, _)| index)
            .collect()
    }

    fn take_questions(&mut self) -> Vec<NativeQuestion> {
        std::mem::take(&mut self.asked)
    }

    fn take_closed_questions(&mut self) -> Vec<String> {
        std::mem::take(&mut self.closed)
    }

    fn answer_question(&mut self, id: &str, answers: &Value) -> bool {
        let Some(form) = self.take_form(id) else {
            return false;
        };
        let content = form_content(&form.fields, answers);
        let reply = json!({"action": "accept", "content": content});
        self.stdin.push(acp::reply(&form.request, reply));
        true
    }

    fn expire_question(&mut self, id: &str) -> bool {
        let Some(form) = self.take_form(id) else {
            return false;
        };
        let reply = json!({"action": "decline"});
        self.stdin.push(acp::reply(&form.request, reply));
        true
    }

    fn interrupt(&mut self) -> bool {
        match self.phase {
            Phase::Prompting => {
                self.forms.clear();
                self.stdin.push(acp::cancel(self.session()));
                self.phase = Phase::Cancelling {
                    deadline: Instant::now() + CANCEL_GRACE,
                };
            }
            Phase::Cancelling { .. } => {}
            Phase::Over => return false,
            _ => self.end(StopCause::Interrupted),
        }
        true
    }

    fn feed_transcript_line(&mut self, key: &str, line: &str) -> Vec<Event> {
        if key != OWN_TRANSCRIPT_KEY {
            let session = self.conversation().to_owned();
            return self.subagents.read_child(&session, key, line);
        }
        if let Ok(step) = serde_json::from_str(line) {
            self.on_step(&step);
        }
        Vec::new()
    }

    fn take_native_ops(&mut self) -> Vec<NativeOp> {
        self.subagents.take_ops()
    }

    fn own_transcript(&self) -> Option<String> {
        let session = self.conversation();
        is_uuid(session).then(|| transcript_path(session))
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
                None if self.wait_deadline().is_some() => self.cut(),
                None => Vec::new(),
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
        self.phase == Phase::Prompting
            && !matches!(self.prior_end, Some(PriorEnd::Failure(_)))
            && (!self.open_tools.is_empty() || self.parked())
    }

    fn answer_waiting(&self) -> bool {
        self.phase == Phase::Prompting
            && !self.open_prompts.is_empty()
            && self.answered()
            && self.owed() == Owed::Nothing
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

    fn reports_carry(&self) -> bool {
        self.carry.reports()
    }

    fn take_carry_delivery(&mut self) -> Option<CarryDelivery> {
        if self.delivery != Delivery::Drained {
            return None;
        }
        self.carry.deliver()
    }

    fn turn_over(&self) -> bool {
        self.phase == Phase::Over
    }

    fn finish(mut self: Box<Self>) -> TurnOutcome {
        // The stream can end between an error and the answer to its prompt, or
        // go silent behind both.
        if self.outcome.end.is_none() {
            if let Some(text) = self.error.take() {
                self.classify(&Failure::read(&text.raw));
                set_stop(&mut self.outcome, StopCause::Error);
            } else {
                match self.prior_end.take() {
                    Some(PriorEnd::Failure(failure)) => self.classify(&failure),
                    Some(PriorEnd::Stop(cause, _)) => set_stop(&mut self.outcome, cause),
                    _ => {}
                }
            }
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

/// Question `n` of a form, with what its answer is written back by. The
/// choices are numbered, with a text field of their own beside them.
fn question(properties: &Map<String, Value>, n: u32) -> Option<(Field, QuestionSpec)> {
    let key = format!("q{n}");
    let property = properties.get(&key)?;
    let named = |value: &Value, name: &str| {
        let text = value.get(name).and_then(Value::as_str);
        text.filter(|text| !text.is_empty()).map(str::to_owned)
    };
    let listed = property
        .get("oneOf")
        .or_else(|| property.get("items")?.get("anyOf"))
        .and_then(Value::as_array);
    let mut choices: Vec<(String, String)> = Vec::new();
    for choice in listed.into_iter().flatten() {
        if let (Some(label), Some(value)) = (named(choice, "title"), named(choice, "const"))
            && !choices.iter().any(|(known, _)| *known == label)
        {
            choices.push((label, value));
        }
    }
    let other = Some(format!("{key}_other")).filter(|other| properties.contains_key(other));
    let many = property.get("type").and_then(Value::as_str) == Some("array");
    let options: Vec<QuestionOption> = choices
        .iter()
        .map(|(label, _)| QuestionOption {
            label: label.clone(),
            detail: None,
        })
        .collect();
    let choose = !options.is_empty();
    let spec = QuestionSpec {
        id: key.clone(),
        prompt: named(property, "title").unwrap_or_else(|| key.clone()),
        options: choose.then_some(options),
        freeform: (!choose).then_some(true),
        multi: (choose && many).then_some(true),
        allow_other: (choose && other.is_some()).then_some(true),
        notes: None,
    };
    let field = Field {
        key,
        other,
        choices,
        many,
    };
    Some((field, spec))
}

/// The answers in the form's own keys. A question without one is left out,
/// which the CLI reads as skipped.
fn form_content(fields: &[Field], answers: &Value) -> Map<String, Value> {
    let mut content = Map::new();
    for field in fields {
        let Some(answer) = answers.get(&field.key) else {
            continue;
        };
        let selected = answer.get("selected").and_then(Value::as_array);
        let mut picked: Vec<Value> = selected
            .into_iter()
            .flatten()
            .filter_map(|label| field.choices.iter().find(|(known, _)| label == known))
            .map(|(_, value)| json!(value))
            .collect();
        if field.many && !picked.is_empty() {
            content.insert(field.key.clone(), Value::Array(picked));
        } else if let Some(value) = picked.pop() {
            content.insert(field.key.clone(), value);
        }
        let text = answer.get("other").or_else(|| answer.get("text"));
        if let Some(text) = text.filter(|text| **text != "") {
            let key = field.other.as_ref().unwrap_or(&field.key);
            content.insert(key.clone(), text.clone());
        }
    }
    content
}

fn exit_code(output: &Value) -> Option<i64> {
    output.get("exit_code").and_then(Value::as_i64)
}

/// The names of the kit's MCP servers.
fn kit_servers(t: &TurnSpec) -> Vec<String> {
    let servers = t.kit.iter().flat_map(|kit| &kit.manifest.mcp);
    servers.map(|server| server.name.clone()).collect()
}

/// The tool of a call in the names every engine shares. A call of a kit's
/// server is named after the server and its tool.
pub(super) fn tool_name(update: &Map<String, Value>, servers: &[String]) -> Option<String> {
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
        _ => eager_tool(name, servers).unwrap_or_else(|| name.to_owned()),
    })
}

/// The shared name of an MCP tool that the CLI offers by itself, as
/// `mcp_<server>_<tool>`. Both parts can have underscores, so the longest
/// server name that fits is taken.
fn eager_tool(name: &str, servers: &[String]) -> Option<String> {
    let rest = name.strip_prefix("mcp_")?;
    let fits = servers.iter().filter_map(|server| {
        let tool = rest.strip_prefix(server.as_str())?.strip_prefix('_')?;
        (!tool.is_empty()).then_some((server, tool))
    });
    let (server, tool) = fits.max_by_key(|(server, _)| server.len())?;
    Some(format!("mcp__{server}__{tool}"))
}

/// Gives the file and the command of a call the names the other engines
/// use; written files are found by them.
pub(super) fn rename_args(args: &mut Value) {
    let Some(args) = args.as_object_mut() else {
        return;
    };
    for (from, to) in [("Path", "file_path"), ("CommandLine", "command")] {
        if let Some(value) = args.remove(from) {
            args.insert(to.to_owned(), value);
        }
    }
}

fn open_tool(update: &Map<String, Value>) -> OpenTool {
    let input = |key: &str| update.get("rawInput").and_then(|input| input.get(key));
    let wait = input("WaitMsBeforeAsync").and_then(Value::as_u64);
    let work = match update.get("name").and_then(Value::as_str) {
        Some("run_command") => {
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
    };
    let can_move = matches!(work, Work::Requested | Work::Command | Work::Workflow);
    let left_at = can_move.then(|| {
        let wait = wait.unwrap_or(0).min(FOREGROUND_MAX_MS);
        Instant::now() + Duration::from_millis(wait)
    });
    OpenTool { work, left_at }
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
