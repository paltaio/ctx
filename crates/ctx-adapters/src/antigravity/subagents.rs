//! The subagents of a turn, followed through the transcripts of the CLI.
//!
//! The stream shows the call that starts a subagent and nothing after it.
//! The transcript of the conversation that started it has its id and mostly
//! its end, and the subagent writes a transcript of its own. That one tells of
//! the subagents it starts itself in the same way, and of its own end when it
//! reported to its starter before.
//!
//! The sandbox can write these files, so an id has to be a UUID before it
//! becomes part of a path, and everything kept from a line has a limit.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use serde_json::{Map, Value, json};

use ctx_engine::{NativeEnd, NativeOp};
use ctx_wire::wire::{AgentReasoning, AgentText, Event};

use super::turn::{Failure, rename_args, tool_name};
use crate::acp::{self, CommandEnd, ToolUpdate};
use crate::claude::is_uuid;
use crate::helpers::rfc3339_secs;

/// The most subagents followed in a turn, and the most nodes opened for
/// them: one that is started again gets another. Those past it count as
/// running.
const FOLLOWED_MAX: usize = 1024;

/// The most nodes open at a time. Each one is a file to poll, and one poll
/// reads up to 1 MiB of it.
const OPEN_MAX: usize = 64;

/// The most tool calls read from one answer.
const CALLS_MAX: usize = 256;

/// The most background tasks remembered of one subagent. Past it, one that
/// has ended is not told from one that still waits for a task.
const TASKS_MAX: usize = 1024;

/// The most of a subagent's role that names its node, in bytes.
const NAME_MAX_BYTES: usize = 200;

/// The most of one text that is passed on, the limit of a streamed one.
const TEXT_MAX_BYTES: usize = 1024 * 1024;

/// The transcript of a conversation, relative to the engine-state dir.
pub(super) fn transcript_path(id: &str) -> String {
    format!(".gemini/antigravity-cli/brain/{id}/.system_generated/logs/transcript_full.jsonl")
}

/// What a tool call does to subagents.
#[derive(Debug)]
enum Call {
    Start {
        role: Option<String>,
    },
    Message {
        to: String,
    },
    Kill {
        ids: Vec<String>,
    },
    KillAll,
    Command {
        /// The CLI does not wait for a daemon, and one that never ends would
        /// hold the node of its subagent open. So a subagent ends at its
        /// answer while its daemon runs. If the daemon exits after that and
        /// wakes the subagent, what it does then is not followed.
        daemon: bool,
    },
    Other,
    /// Its result was read, or it has no name.
    Settled,
}

impl Call {
    fn read(call: &Value) -> Self {
        let arg = |key: &str| call.get("args").and_then(|args| args.get(key));
        let text = |key: &str| arg(key).and_then(Value::as_str);
        match call.get("name").and_then(Value::as_str) {
            None | Some("") => Self::Settled,
            Some("run_command") => Self::Command {
                daemon: arg("IsDaemon").and_then(Value::as_bool) == Some(true),
            },
            Some("invoke_subagent") => Self::Start {
                role: text("Role")
                    .filter(|role| !role.is_empty())
                    .map(|role| head(role, NAME_MAX_BYTES)),
            },
            Some("send_message") => text("Recipient")
                .filter(|to| is_uuid(to))
                .map_or(Self::Other, |to| Self::Message { to: to.to_owned() }),
            Some("manage_subagents") => match text("Action") {
                Some("kill_all") => Self::KillAll,
                Some("kill") => {
                    let ids = arg("ConversationIds").and_then(Value::as_array);
                    let ids = ids.into_iter().flatten().filter_map(Value::as_str);
                    let mut seen = HashSet::new();
                    let ids = ids.filter(|id| is_uuid(id) && seen.insert(*id));
                    let ids = ids.take(FOLLOWED_MAX);
                    Self::Kill {
                        ids: ids.map(str::to_owned).collect(),
                    }
                }
                _ => Self::Other,
            },
            Some(_) => Self::Other,
        }
    }
}

/// The tool calls of the last answer in a transcript. Call `n` of step `i`
/// has its result in step `i + 1 + n`, and the next answer comes only when
/// every result is in.
#[derive(Debug, Default)]
struct Calls {
    /// The step of the first result.
    first: u64,
    calls: Vec<Call>,
}

impl Calls {
    /// Takes the calls of an answer. One that broke off ran none of them.
    fn answer(&mut self, index: u64, step: &Value) {
        self.first = index.saturating_add(1);
        self.calls = tool_calls(step).map(Call::read).collect();
    }

    /// The call whose result this step is, once.
    fn settle(&mut self, index: u64) -> Option<Call> {
        let at = usize::try_from(index.checked_sub(self.first)?).ok()?;
        let call = std::mem::replace(self.calls.get_mut(at)?, Call::Settled);
        (!matches!(call, Call::Settled)).then_some(call)
    }
}

fn tool_calls(step: &Value) -> impl Iterator<Item = &Value> {
    let done = status(step) == "DONE";
    let calls = step.get("tool_calls").and_then(Value::as_array);
    let calls = calls.filter(|_| done).into_iter().flatten();
    calls.take(CALLS_MAX)
}

/// What a subagent did since it last wrote to its starter.
#[derive(Debug, Default)]
enum Report {
    /// It has not written, or went on to other work.
    #[default]
    None,
    /// The last answer that called tools wrote to the starter.
    Sent,
    /// The answer in words that came right behind that one.
    Answered(String),
}

#[derive(Debug)]
struct Subagent {
    /// The subagent that started it; `None` for one of the root.
    parent: Option<String>,
    /// Those it started, until it is taken down.
    children: BTreeSet<String>,
    role: Option<String>,
    running: bool,
    /// Set when it was killed or failed, and then on all those below it: the
    /// end of one that its transcript names only later.
    gone: Option<NativeEnd>,
    /// Whether the root's transcript told of it, which then tells its end.
    direct: bool,
    /// Whether its node is open.
    shown: bool,
    calls: Calls,
    /// See [`Subagents::end_idle`].
    report: Report,
    /// Its commands, workflows and other calls that run in the background, by
    /// the step of their result. Daemons are left out.
    tasks: BTreeSet<u64>,
    /// How many messages were sent to it, and how many its transcript has.
    sent: usize,
    received: usize,
    /// The step its transcript goes on with. A subagent that is started
    /// again has its transcript read from the beginning.
    next: u64,
}

/// The subagents the transcripts of a turn tell of.
#[derive(Debug, Default)]
pub(super) struct Subagents {
    /// The names of the kit's MCP servers.
    servers: Vec<String>,
    /// The calls in the root's own transcript.
    calls: Calls,
    followed: BTreeMap<String, Subagent>,
    /// How many of them the root started in this turn.
    started: usize,
    /// How many nodes are open, and how many were in this turn.
    open: usize,
    opened: usize,
    /// When the turn began by the clock of the transcripts, in unix seconds.
    /// The transcript of a subagent from an earlier turn holds that turn too.
    began: Option<i64>,
    /// Those that a subagent which is gone turned out to have started.
    late: Vec<String>,
    /// Those that answered behind a report and have not ended.
    idle: BTreeSet<String>,
    ops: Vec<NativeOp>,
}

impl Subagents {
    pub(super) fn new(servers: Vec<String>) -> Self {
        Self {
            servers,
            ..Self::default()
        }
    }

    pub(super) fn servers(&self) -> &[String] {
        &self.servers
    }

    /// The operations since the last call. The caller has passed on all it
    /// read of a transcript by then, so a late subagent whose end was not
    /// among that has ended with the one above it.
    pub(super) fn take_ops(&mut self) -> Vec<NativeOp> {
        for id in std::mem::take(&mut self.late) {
            let parent = self.followed.get(&id).and_then(|one| one.parent.as_ref());
            let parent = parent.and_then(|parent| self.followed.get(parent));
            if let Some(end) = parent.and_then(|parent| parent.gone.clone()) {
                self.take_down(&id, end.clone(), &end);
            }
        }
        for id in self.idle.clone() {
            self.end_idle(id);
        }
        std::mem::take(&mut self.ops)
    }

    /// Ends a subagent whose last answer came behind a report, and then the
    /// one above it that waited for this. The CLI tells a starter that its
    /// subagent went idle, but not when the subagent has just written to it.
    /// One that still has a background task, a subagent or a message to read
    /// goes on.
    fn end_idle(&mut self, id: String) {
        let mut next = Some(id);
        while let Some(id) = next.take() {
            let Some(one) = self.followed.get(&id) else {
                return;
            };
            let busy = |id: &String| self.followed.get(id).is_some_and(|one| one.running);
            let Report::Answered(answer) = &one.report else {
                return;
            };
            if !one.running
                || !one.tasks.is_empty()
                || one.received < one.sent
                || one.children.iter().any(busy)
            {
                return;
            }
            let message = (!answer.is_empty()).then(|| answer.clone());
            next.clone_from(&one.parent);
            self.end(&id, NativeEnd::Completed { message });
        }
    }

    /// Whether a subagent of the root may still wake it, when the stream saw
    /// it start `launched`. One the transcript does not name counts as
    /// running.
    pub(super) fn running(&self, launched: usize) -> bool {
        launched > self.started || self.followed.values().any(|one| one.direct && one.running)
    }

    /// Reads a step of the root's transcript.
    pub(super) fn read_own(&mut self, session: &str, step: &Value) {
        self.began = self.began.or_else(|| created_at(step));
        let Some(index) = step_index(step) else {
            return;
        };
        match kind(step) {
            "PLANNER_RESPONSE" => self.calls.answer(index, step),
            "GENERIC" => {
                if let Some(call) = self.calls.settle(index) {
                    self.follow(session, None, &call, step);
                }
            }
            "SYSTEM_MESSAGE" => self.on_notice(step),
            _ => {}
        }
    }

    /// Reads a line of a subagent's transcript and returns what it did. A
    /// line that is broken, was read before or is from an earlier turn
    /// yields nothing.
    pub(super) fn read_child(&mut self, session: &str, key: &str, line: &str) -> Vec<Event> {
        let Some(one) = self.followed.get_mut(key) else {
            return Vec::new();
        };
        let Ok(step) = serde_json::from_str::<Value>(line) else {
            return Vec::new();
        };
        let Some(index) = step_index(&step).filter(|index| *index >= one.next) else {
            return Vec::new();
        };
        one.next = index.saturating_add(1);
        if self
            .began
            .is_some_and(|began| created_at(&step).is_some_and(|at| at < began))
        {
            return Vec::new();
        }
        // Whatever it does after an answer, that was not its last.
        if self.idle.remove(key) {
            one.report = Report::None;
        }
        match kind(&step) {
            "PLANNER_RESPONSE" => {
                one.calls.answer(index, &step);
                if status(&step) == "DONE"
                    && matches!(std::mem::take(&mut one.report), Report::Sent)
                    && one.calls.calls.is_empty()
                {
                    let answer = step.get("content").and_then(Value::as_str);
                    let answer = answer.unwrap_or_default().trim();
                    one.report = Report::Answered(head_of_text(answer));
                    self.idle.insert(key.to_owned());
                }
                answer_events(key, index, &step, &self.servers)
            }
            "GENERIC" => {
                let Some(call) = one.calls.settle(index) else {
                    return Vec::new();
                };
                match (&call, status(&step)) {
                    (Call::Message { to }, "DONE")
                        if to.as_str() == one.parent.as_deref().unwrap_or(session) =>
                    {
                        one.report = Report::Sent;
                    }
                    (Call::Command { daemon: true }, "RUNNING") => {}
                    (_, "RUNNING") if one.tasks.len() < TASKS_MAX => {
                        one.tasks.insert(index);
                    }
                    _ => {}
                }
                self.follow(session, Some(key), &call, &step);
                result_event(key, index, &call, &step).into_iter().collect()
            }
            "SYSTEM_MESSAGE" => {
                if let Some((sender, message)) = notice(&step) {
                    if is_uuid(sender) {
                        one.received += 1;
                    } else if let Some(task) = ended_task(key, message) {
                        one.tasks.remove(&task);
                    }
                }
                self.on_notice(&step);
                Vec::new()
            }
            _ => Vec::new(),
        }
    }

    /// Applies the result of a call in the transcript of `by`, or of the
    /// root without one. A call that failed changed nothing.
    fn follow(&mut self, session: &str, by: Option<&str>, call: &Call, step: &Value) {
        if status(step) != "DONE" {
            return;
        }
        // What one that is gone did, it did before that.
        let by_gone = by.is_some_and(|by| self.is_gone(by));
        match call {
            Call::Start { role } => {
                let created = body(step).strip_prefix("Created the following subagent:");
                let id = created.and_then(|text| quoted_after(text, "\"conversationId\":"));
                if let Some(id) = id.filter(|id| !self.followed.contains_key(*id))
                    && self.add(session, id, by, role.clone())
                {
                    if by.is_none() {
                        self.started += 1;
                    }
                    if by_gone {
                        self.late.push(id.to_owned());
                    }
                }
            }
            Call::Message { to } => {
                if !self.followed.contains_key(to) {
                    // One the root knows from an earlier turn. A subagent
                    // also writes to the conversation that started it.
                    if by.is_none() {
                        self.add(session, to, None, None);
                    }
                    return;
                }
                if by_gone && self.is_gone(to) {
                    return;
                }
                if let Some(one) = self.followed.get_mut(to) {
                    one.direct |= by.is_none();
                    one.sent += 1;
                    if !std::mem::replace(&mut one.running, true) {
                        one.gone = None;
                        let parent = one.parent.clone();
                        self.attach(parent.as_deref(), to);
                        self.show(to);
                    }
                }
            }
            Call::Kill { ids } => {
                for id in ids {
                    self.kill(id);
                }
            }
            Call::KillAll => {
                let killed = if let Some(by) = by {
                    let by = self.followed.get_mut(by);
                    by.map(|by| std::mem::take(&mut by.children))
                        .unwrap_or_default()
                } else {
                    let left = |one: &Subagent| one.gone.is_none() || !one.children.is_empty();
                    let killed = self.followed.iter();
                    let killed = killed.filter(|(_, one)| one.direct && left(one));
                    killed.map(|(id, _)| id.clone()).collect()
                };
                for id in &killed {
                    self.kill(id);
                }
            }
            Call::Command { .. } | Call::Other | Call::Settled => {}
        }
    }

    fn add(&mut self, session: &str, id: &str, by: Option<&str>, role: Option<String>) -> bool {
        if !is_uuid(id) || id == session || self.followed.len() >= FOLLOWED_MAX {
            return false;
        }
        let one = Subagent {
            parent: by.map(str::to_owned),
            children: BTreeSet::new(),
            role,
            running: true,
            gone: None,
            direct: by.is_none(),
            shown: false,
            calls: Calls::default(),
            report: Report::None,
            tasks: BTreeSet::new(),
            // The prompt it starts with, or the message that named it.
            sent: 1,
            received: 0,
            next: 0,
        };
        self.followed.insert(id.to_owned(), one);
        self.attach(by, id);
        self.show(id);
        true
    }

    /// Has the end of `parent` reach a subagent that runs.
    fn attach(&mut self, parent: Option<&str>, id: &str) {
        if let Some(parent) = parent.and_then(|parent| self.followed.get_mut(parent)) {
            parent.children.insert(id.to_owned());
        }
    }

    fn is_gone(&self, id: &str) -> bool {
        self.followed.get(id).is_some_and(|one| one.gone.is_some())
    }

    /// Opens the node of a subagent that runs.
    fn show(&mut self, id: &str) {
        let Some(one) = self.followed.get_mut(id) else {
            return;
        };
        if one.shown || self.open >= OPEN_MAX || self.opened >= FOLLOWED_MAX {
            return;
        }
        one.shown = true;
        self.open += 1;
        self.opened += 1;
        self.ops.push(NativeOp::Open {
            key: id.to_owned(),
            parent: one.parent.clone(),
            name: one.role.clone(),
            model: None,
            phase_index: None,
            phase_title: None,
            transcript: Some(transcript_path(id)),
            turn_live: false,
            steerable: false,
        });
    }

    /// Reads the end of a subagent from a message of the CLI itself. The
    /// text of an agent can have the same words.
    fn on_notice(&mut self, step: &Value) {
        let Some(("system", message)) = notice(step) else {
            return;
        };
        if let Some((id, rest)) = message
            .strip_prefix("Subagent ")
            .and_then(|rest| rest.split_once(" has gone idle"))
        {
            let answer = rest.split_once("most recent response: ");
            let answer = answer.map(|(_, answer)| answer.trim());
            let message = answer.filter(|answer| !answer.is_empty()).map(head_of_text);
            self.end(id, NativeEnd::Completed { message });
        } else if let Some((named, rest)) = message.split_once(" encountered an error")
            && let Some(id) = quoted_after(named, " with id ")
        {
            let cause = rest.split_once(": ").map_or(rest, |(_, cause)| cause);
            let message = Failure::read(cause).shown;
            // Its transcript is not read any more, so the ends of those it
            // started are not seen.
            self.take_down(
                id,
                NativeEnd::Failed {
                    message,
                    cause: ctx_engine::StopCause::Error,
                },
                &NativeEnd::Orphaned,
            );
        }
    }

    /// Ends a killed subagent and all those below it.
    fn kill(&mut self, id: &str) {
        let message = "killed".to_owned();
        let end = NativeEnd::Failed {
            message,
            cause: ctx_engine::StopCause::Interrupted,
        };
        self.take_down(id, end.clone(), &end);
    }

    /// Ends a subagent for good, and before it those it started and those
    /// they started, the lowest first. One that ended by itself can still
    /// have some that run.
    ///
    /// Each one reached is detached from its parent until it starts again,
    /// so repeats do not go through the same ones.
    fn take_down(&mut self, id: &str, end: NativeEnd, below: &NativeEnd) {
        let mut found = vec![id.to_owned()];
        let mut at = 0;
        while let Some(one) = found.get(at).and_then(|id| self.followed.get_mut(id)) {
            one.gone = Some(below.clone());
            found.extend(std::mem::take(&mut one.children));
            at += 1;
        }
        for id in found.iter().skip(1).rev() {
            self.end(id, below.clone());
        }
        self.end(id, end);
    }

    /// Ends a subagent, unless it has ended.
    fn end(&mut self, id: &str, end: NativeEnd) {
        let Some(one) = self.followed.get_mut(id) else {
            return;
        };
        one.running = false;
        one.report = Report::None;
        self.idle.remove(id);
        if std::mem::replace(&mut one.shown, false) {
            self.open -= 1;
            self.ops.push(NativeOp::Close {
                key: id.to_owned(),
                end,
            });
        }
    }
}

/// The id of a call in the transcript of a subagent, which gives it none: the
/// step of its result, the way the CLI numbers its background tasks.
fn call_id(key: &str, step: u64) -> String {
    format!("{key}/{step}")
}

/// The events of one model answer.
fn answer_events(key: &str, index: u64, step: &Value, servers: &[String]) -> Vec<Event> {
    let text = |field: &str| {
        let text = step.get(field).and_then(Value::as_str);
        text.filter(|text| !text.is_empty()).map(head_of_text)
    };
    let thought = text("thinking").map(|summary| {
        Event::AgentReasoning(AgentReasoning {
            agent_id: String::new(),
            summary,
        })
    });
    let said = text("content").map(|text| {
        Event::AgentText(AgentText {
            agent_id: String::new(),
            text,
            r#final: Some(true),
        })
    });
    let started = tool_calls(step).zip(1..).filter_map(|(call, n)| {
        let id = call_id(key, index.saturating_add(n));
        let update = Map::from_iter([
            ("toolCallId".to_owned(), json!(id)),
            ("name".to_owned(), call.get("name")?.clone()),
            (
                "rawInput".to_owned(),
                call.get("args").cloned().unwrap_or_default(),
            ),
        ]);
        let mut event = acp::tool_call_event(&update, |update| tool_name(update, servers))?;
        if let Event::ToolStarted(started) = &mut event {
            rename_args(&mut started.args);
        }
        Some(event)
    });
    thought.into_iter().chain(said).chain(started).collect()
}

/// The event of a tool's result, in the shape of one on the stream. A
/// command that moved to the background ends here: its transcript has no
/// further result for it.
fn result_event(key: &str, index: u64, call: &Call, step: &Value) -> Option<Event> {
    let ok = matches!(status(step), "DONE" | "RUNNING");
    let error = step.get("error").and_then(Value::as_str);
    let text = error.filter(|_| !ok).unwrap_or_else(|| body(step));
    let update = Map::from_iter([
        ("toolCallId".to_owned(), json!(call_id(key, index))),
        (
            "status".to_owned(),
            json!(if ok { "completed" } else { "failed" }),
        ),
        (
            "content".to_owned(),
            json!([{"type": "content", "content": {"type": "text", "text": text}}]),
        ),
    ]);
    let ended = acp::tool_update(&update, |_| {
        matches!(call, Call::Command { .. }).then(|| CommandEnd {
            exit_code: step.get("exit_code").and_then(Value::as_i64),
        })
    });
    match ended {
        ToolUpdate::Finished(event) => Some(*event),
        ToolUpdate::Silent | ToolUpdate::Outside => None,
    }
}

/// The sender and the text of a message that wakes the model.
fn notice(step: &Value) -> Option<(&str, &str)> {
    let content = step.get("content").and_then(Value::as_str)?;
    let (head, message) = content.split_once(" content=")?;
    let (_, sender) = head.split_once(" sender=")?;
    let sender = sender.split(' ').next().unwrap_or(sender);
    let end = "\n</SYSTEM_MESSAGE>";
    Some((sender, message.strip_suffix(end).unwrap_or(message)))
}

/// The step of a background task that the CLI says has ended.
fn ended_task(key: &str, message: &str) -> Option<u64> {
    let (id, rest) = message.strip_prefix("Task id \"")?.split_once('"')?;
    let over = rest.starts_with(" finished") || rest.starts_with(" was canceled");
    let task = id.strip_prefix(key)?.strip_prefix("/task-")?;
    task.parse().ok().filter(|_| over)
}

/// The text of a tool result, without the times in front of it.
fn body(step: &Value) -> &str {
    let mut text = step.get("content").and_then(Value::as_str).unwrap_or("");
    for time in ["Created At: ", "Completed At: "] {
        if text.starts_with(time) {
            text = text.split_once('\n').map_or("", |(_, rest)| rest);
        }
    }
    text
}

fn kind(step: &Value) -> &str {
    step.get("type").and_then(Value::as_str).unwrap_or_default()
}

fn status(step: &Value) -> &str {
    let status = step.get("status").and_then(Value::as_str);
    status.unwrap_or_default()
}

fn step_index(step: &Value) -> Option<u64> {
    step.get("step_index").and_then(Value::as_u64)
}

fn created_at(step: &Value) -> Option<i64> {
    let at = step.get("created_at").and_then(Value::as_str);
    at.and_then(rfc3339_secs)
}

fn head(text: &str, max: usize) -> String {
    text[..text.floor_char_boundary(max)].to_owned()
}

fn head_of_text(text: &str) -> String {
    head(text, TEXT_MAX_BYTES)
}

/// The first quoted string behind `mark`.
fn quoted_after<'a>(text: &'a str, mark: &str) -> Option<&'a str> {
    let (_, rest) = text.split_once(mark)?;
    rest.split('"').nth(1)
}
