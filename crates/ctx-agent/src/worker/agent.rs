//! Subagents from the parent's side. An `agent_*` call sends one request
//! to the supervisor and stays the step's running call until the answer
//! arrives; the main loop serves its queue meanwhile. A child's finished
//! turn reaches the parent as `internal.wake`, recorded as input.

use std::path::{Path, PathBuf};

use serde::Serialize;
use serde_json::{Value, json};

use super::callback::cut_text;
use super::calls::PendingCall;
use super::step::Resolved;
use super::{Direct, Flow, Worker};
use crate::internal::{ChildCreated, SlotCause, Wake, not_a_subagent};
use crate::log;
use crate::protocol::{
    CallbackTool, Effort, ErrorCode, ErrorReason, Frame, Origin, PROTO_VERSION, ProviderSpec,
    ReqFrame, ResFrame, SystemMode, SystemPrompt, WireError,
};
use crate::store::{InputPart, QueuedInput, StoreError, read_last_text};
use crate::tools::{AgentCall, Outcome, SpawnArgs};

/// The last assistant text `agent_status` returns keeps this many bytes,
/// then [`STATUS_CUT`].
const STATUS_TEXT_BYTES: usize = 32 << 10;
const STATUS_CUT: &str = "[... truncated to 32 KiB by ctx-agent]";

/// What an agent call waits for.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Pending {
    Spawn,
    /// `agent_status`, for one child or all of them.
    Status(Option<String>),
    Send(String),
    Cancel(String),
}

/// An agent call whose request is out, waiting for the answer.
#[derive(Debug)]
pub(super) struct AgentWait {
    pub(super) call: PendingCall,
    /// The id of the request.
    request: String,
    pending: Pending,
}

/// What a child takes from its parent.
struct Parent<'a> {
    sid: &'a str,
    cwd: &'a Path,
    compaction: bool,
    subagents: bool,
    /// The binding of the turn that runs the call.
    binding: &'a Resolved,
}

/// The `session.create` an `agent_spawn` sends.
#[derive(Debug, PartialEq, Serialize)]
struct ChildCreate {
    parent: String,
    input: String,
    provider: ProviderSpec,
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    effort: Option<Effort>,
    cwd: PathBuf,
    #[serde(skip_serializing_if = "Option::is_none")]
    system: Option<SystemPrompt>,
    compaction: bool,
    subagents: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    title: Option<String>,
    tools: Vec<CallbackTool>,
}

/// The child an `agent_spawn` creates. Without a provider of its own it
/// inherits the turn's binding and model: a profile by name, an inline
/// binding as the provider object. A relative `cwd` resolves against the
/// parent's.
fn child_create(args: SpawnArgs, parent: &Parent<'_>) -> ChildCreate {
    let binding = parent.binding;
    let model = match (&args.provider, args.model) {
        (_, Some(model)) => Some(model),
        (Some(_), None) => None,
        (None, None) => Some(binding.model.clone()),
    };
    let provider = match args.provider {
        Some(name) => ProviderSpec::Profile(name),
        None if binding.cred.is_some() => ProviderSpec::Inline(Box::new(binding.provider.clone())),
        None => ProviderSpec::Profile(binding.name.clone()),
    };
    let cwd = args
        .cwd
        .map_or_else(|| parent.cwd.to_owned(), |cwd| parent.cwd.join(cwd));
    ChildCreate {
        parent: parent.sid.to_owned(),
        input: args.prompt,
        provider,
        model,
        effort: args.effort,
        cwd,
        system: args.system_append.map(|text| SystemPrompt {
            mode: SystemMode::Append,
            text,
        }),
        compaction: parent.compaction,
        subagents: parent.subagents,
        title: args.title,
        tools: Vec::new(),
    }
}

fn spawned(created: &ChildCreated) -> String {
    format!(
        "Started subagent {} ({} / {}). Its result will arrive as a message when it finishes.",
        created.session, created.provider, created.model
    )
}

fn sent(id: &str) -> String {
    format!("Sent to {id}; its reply will arrive as a message when it finishes.")
}

fn cancelled(id: &str, skipped: &[String]) -> String {
    let mut text = format!("Cancelled {id} and its subagents.");
    if !skipped.is_empty() {
        text.push_str("\nNot ended, held by another process: ");
        text.push_str(&skipped.join(", "));
    }
    text
}

/// The result of a call the turn's end left without its answer.
fn not_finished(tool: &str) -> String {
    format!(
        "[not finished: the turn ended before {tool} was answered; it may have taken effect. \
         Call agent_status to check.]"
    )
}

/// A `session.list` row as `agent_status` lists it, with `queued` for one
/// child.
fn row_line(row: &Value, queued: bool) -> String {
    let text = |name: &str| row[name].as_str();
    let field = |name: &str| text(name).unwrap_or_default().to_owned();
    let mut state = field("state");
    if let Some(reason) = text("reason") {
        state = format!("{state} ({reason})");
    }
    let mut fields = vec![field("session"), state, format!("turns={}", row["turns"])];
    if queued {
        fields.push(format!("queued={}", row["queued"]));
    }
    fields.push(format!("{}/{}", field("provider"), field("model")));
    fields.extend(text("title").or(text("preview")).map(str::to_owned));
    fields.join("  ")
}

fn status_list(rows: &[Value]) -> String {
    if rows.is_empty() {
        return "No subagents.".to_owned();
    }
    let lines: Vec<String> = rows.iter().map(|row| row_line(row, false)).collect();
    lines.join("\n")
}

/// One child's row, a blank line and its last assistant text as `read`
/// found it.
fn status_one(row: &Value, read: Result<Option<&str>, &StoreError>) -> String {
    let text = match read {
        Ok(Some(text)) => cut_text(text.to_owned(), STATUS_TEXT_BYTES, STATUS_CUT),
        Ok(None) => "[no assistant text yet]".to_owned(),
        Err(e) => format!("[cannot read the subagent's transcript: {e}]"),
    };
    format!("{}\n\n{text}", row_line(row, true))
}

/// The error result of an error answer: its message, except that an
/// ended child refuses a send with a text of its own.
fn error_text(pending: &Pending, error: &WireError) -> String {
    match pending {
        Pending::Send(id)
            if error.code == ErrorCode::Conflict && error.reason == Some(ErrorReason::Ended) =>
        {
            format!("{id} has ended")
        }
        _ => error.message.clone(),
    }
}

impl Worker {
    /// Sends the request of agent call `call` to the supervisor and leaves
    /// the call running until the answer.
    pub(super) fn start_agent(
        &mut self,
        call: PendingCall,
        agent: AgentCall,
    ) -> Result<(), StoreError> {
        let (wire_type, data, pending) = match agent {
            AgentCall::Spawn(args) => {
                let Some(binding) = self.binding() else {
                    let outcome = Outcome::error("the turn has no provider binding");
                    return self.finish_agent(&call, outcome);
                };
                let summary = self.session.summary();
                let header = summary.header();
                let parent = Parent {
                    sid: &self.sid,
                    cwd: &header.cwd,
                    compaction: summary.compaction(),
                    subagents: header.subagents,
                    binding,
                };
                let create = child_create(args, &parent);
                (
                    "session.create",
                    serde_json::to_value(create),
                    Pending::Spawn,
                )
            }
            AgentCall::Status { id } => (
                "session.list",
                Ok(json!({ "parent": self.sid })),
                Pending::Status(id),
            ),
            AgentCall::Send { id, message } => (
                "session.send",
                Ok(json!({ "session": id, "text": message })),
                Pending::Send(id),
            ),
            AgentCall::Cancel { id } => (
                "session.end",
                Ok(json!({ "session": id })),
                Pending::Cancel(id),
            ),
        };
        let data = match data {
            Ok(data) => data,
            Err(e) => {
                let outcome = Outcome::error(format!("cannot encode {wire_type}: {e}"));
                return self.finish_agent(&call, outcome);
            }
        };
        self.requests += 1;
        let request = format!("k{}", self.requests);
        self.out.send(&Frame::Req(ReqFrame {
            v: PROTO_VERSION,
            id: request.clone(),
            r#type: wire_type.to_owned(),
            data,
        }));
        if let Some(calls) = self.calls_mut() {
            calls.agent = Some(Box::new(AgentWait {
                call,
                request,
                pending,
            }));
        }
        Ok(())
    }

    /// Whether `id` names the request of the running agent call.
    pub(super) fn awaits_agent(&self, id: &str) -> bool {
        self.calls()
            .and_then(|calls| calls.agent.as_deref())
            .is_some_and(|wait| wait.request == id)
    }

    /// The supervisor's answer to the running agent call becomes its
    /// result.
    pub(super) fn on_agent_answer(&mut self, res: &ResFrame) -> Flow {
        let Some(wait) = self.calls_mut().and_then(|calls| calls.agent.take()) else {
            return Flow::Continue;
        };
        let outcome = match (&res.error, res.ok) {
            (_, true) => self.answered(&wait.pending, res.data.clone()),
            (Some(error), false) => Outcome::error(error_text(&wait.pending, error)),
            (None, false) => Outcome::error("the supervisor refused the request"),
        };
        match self.finish_agent(&wait.call, outcome) {
            Ok(()) => Flow::Continue,
            Err(e) => self.store_failed(&e, None),
        }
    }

    /// The result of an ok answer with `data`.
    fn answered(&self, pending: &Pending, data: Option<Value>) -> Outcome {
        let data = data.unwrap_or(Value::Null);
        match pending {
            Pending::Spawn => match serde_json::from_value::<ChildCreated>(data) {
                Ok(created) => Outcome::ok(spawned(&created)),
                Err(e) => Outcome::error(format!("cannot read the new subagent: {e}")),
            },
            Pending::Send(id) => Outcome::ok(sent(id)),
            Pending::Cancel(id) => {
                let skipped: Vec<String> = data
                    .get("skipped")
                    .and_then(|s| serde_json::from_value(s.clone()).ok())
                    .unwrap_or_default();
                Outcome::ok(cancelled(id, &skipped))
            }
            Pending::Status(id) => {
                let Some(rows) = data["sessions"].as_array() else {
                    return Outcome::error("cannot read the subagents");
                };
                let Some(id) = id else {
                    return Outcome::ok(status_list(rows));
                };
                let Some(row) = rows.iter().find(|row| row["session"] == **id) else {
                    return Outcome::error(not_a_subagent(id));
                };
                let read = read_last_text(&self.state, id);
                for line in read.iter().flat_map(|(_, skipped)| skipped) {
                    log::warn(line);
                }
                let text = read.as_ref().map(|(text, _)| text.as_deref());
                Outcome::ok(status_one(row, text))
            }
        }
    }

    /// Records an agent call's result; loop detection counts it.
    fn finish_agent(&mut self, call: &PendingCall, outcome: Outcome) -> Result<(), StoreError> {
        self.finish_call(call, outcome, None, true)
    }

    /// The turn is ending while an agent call waits: it gets a result
    /// saying it may have taken effect. A later answer is dropped.
    pub(super) fn close_agent(&mut self) -> Result<(), StoreError> {
        let Some(wait) = self.calls_mut().and_then(|calls| calls.agent.take()) else {
            return Ok(());
        };
        let outcome = Outcome::error(not_finished(&wait.call.name));
        self.finish_call(&wait.call, outcome, None, false)
    }

    /// `internal.wake`: a child's turn ended. With a grant and no turn, the
    /// wake-up starts a turn as its input; otherwise it waits as `queued`
    /// and the worker asks for a slot. A wake-up the transcript already
    /// records is answered without a write. The answer follows the record.
    pub(super) fn on_wake(&mut self, id: String, data: Value) -> Result<Flow, StoreError> {
        let grant = self.take_grant(&data);
        let Some(wake) = self.decode::<Wake>(&id, data) else {
            return Ok(self.lapsed(grant));
        };
        if self
            .session
            .summary()
            .is_delivered(&wake.child, wake.child_turn)
        {
            self.reply(ResFrame::ok(id, None));
            return Ok(self.lapsed(grant));
        }
        let parts = vec![InputPart::Text(wake.text)];
        let pair = Some((wake.child, wake.child_turn));
        if grant && self.turn.is_none() {
            self.start_turn(Some(Direct {
                origin: Origin::Wake,
                wake: pair,
                parts,
                provider: None,
                model: None,
                effort: None,
            }))?;
            self.reply(ResFrame::ok(id, None));
        } else {
            self.session.queue_input(QueuedInput {
                origin: Origin::Wake,
                parts,
                provider: None,
                model: None,
                effort: None,
                wake: pair,
            })?;
            self.reply(ResFrame::ok(id, None));
            self.settle();
            self.send_state();
            if self.turn.is_none() {
                self.request_slot(SlotCause::Input);
            }
        }
        Ok(Flow::Continue)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::protocol::{Dialect, InlineProvider, Reason, SessionRow, SessionState};
    use crate::store::{CredId, StoreErrorKind};

    fn resolved(cred: Option<CredId>) -> Resolved {
        Resolved {
            name: if cred.is_some() { "inline" } else { "fast" }.into(),
            cred,
            provider: InlineProvider {
                dialect: Dialect::Chat,
                base_url: "https://api.example.com/v1".into(),
                allow_http: false,
                api_key: None,
                auth: None,
                headers: BTreeMap::new(),
                default_model: Some("m-default".into()),
                capabilities: None,
                models: BTreeMap::new(),
            },
            model: "m-parent".into(),
            effort: Some(Effort::High),
        }
    }

    fn args(prompt: &str) -> SpawnArgs {
        SpawnArgs {
            prompt: prompt.into(),
            provider: None,
            model: None,
            effort: None,
            cwd: None,
            title: None,
            system_append: None,
        }
    }

    fn parent(binding: &Resolved) -> Parent<'_> {
        Parent {
            sid: "s0192f3a1b2c3d4e5f6a7",
            cwd: Path::new("/work/app"),
            compaction: false,
            subagents: true,
            binding,
        }
    }

    #[test]
    fn a_spawn_without_a_provider_inherits_the_profile_and_model() {
        let binding = resolved(None);
        let create = child_create(args("run the tests"), &parent(&binding));
        assert_eq!(
            serde_json::to_value(&create).expect("encodes"),
            json!({"parent": "s0192f3a1b2c3d4e5f6a7", "input": "run the tests",
                   "provider": "fast", "model": "m-parent", "cwd": "/work/app",
                   "compaction": false, "subagents": true, "tools": []})
        );
    }

    #[test]
    fn a_spawn_inherits_an_inline_binding_as_the_provider_object() {
        let binding = resolved(Some(CredId::new(2)));
        let create = child_create(args("p"), &parent(&binding));
        assert_eq!(
            create.provider,
            ProviderSpec::Inline(Box::new(binding.provider.clone()))
        );
        assert_eq!(create.model.as_deref(), Some("m-parent"));
    }

    #[test]
    fn a_spawn_with_a_provider_leaves_the_model_to_the_profile() {
        let binding = resolved(None);
        let spawn = SpawnArgs {
            provider: Some("other".into()),
            effort: Some(Effort::Low),
            cwd: Some("sub/dir".into()),
            title: Some("tests".into()),
            system_append: Some("Be brief.".into()),
            ..args("p")
        };
        let create = child_create(spawn, &parent(&binding));
        let wire = serde_json::to_value(&create).expect("encodes");
        assert_eq!(wire["provider"], "other");
        assert!(wire.get("model").is_none());
        assert_eq!(wire["effort"], "low");
        assert_eq!(wire["cwd"], "/work/app/sub/dir");
        assert_eq!(wire["title"], "tests");
        assert_eq!(
            wire["system"],
            json!({"mode": "append", "text": "Be brief."})
        );
        let both = SpawnArgs {
            provider: Some("other".into()),
            model: Some("m-own".into()),
            cwd: Some("/abs".into()),
            ..args("p")
        };
        let create = child_create(both, &parent(&binding));
        assert_eq!(create.model.as_deref(), Some("m-own"));
        assert_eq!(create.cwd, PathBuf::from("/abs"));
    }

    fn wire(row: &SessionRow) -> Value {
        serde_json::to_value(row).expect("encodes")
    }

    fn row(session: &str) -> SessionRow {
        SessionRow {
            session: session.into(),
            parent: Some("s0".into()),
            root: "s0".into(),
            depth: 1,
            state: SessionState::Completed,
            reason: None,
            scheduled: false,
            title: None,
            preview: None,
            provider: "fast".into(),
            model: "m1".into(),
            cwd: "/work".into(),
            created: "2026-10-21T10:00:00.000Z".into(),
            updated: "2026-10-21T10:00:00.000Z".into(),
            last_item: 4,
            turns: 2,
            queued: 1,
            pending_callbacks: 0,
            children: 0,
            owned_elsewhere: false,
        }
    }

    #[test]
    fn status_lists_one_line_per_child_with_its_label() {
        assert_eq!(status_list(&[]), "No subagents.");
        let titled = SessionRow {
            title: Some("tests".into()),
            preview: Some("run the tests".into()),
            ..row("s1")
        };
        let failed = SessionRow {
            state: SessionState::Failed,
            reason: Some(Reason::TurnTimeout),
            preview: Some("look around".into()),
            ..row("s2")
        };
        let waiting = SessionRow {
            state: SessionState::WaitingInput,
            ..row("s3")
        };
        assert_eq!(
            status_list(&[wire(&titled), wire(&failed), wire(&waiting)]),
            "s1  completed  turns=2  fast/m1  tests\n\
             s2  failed (turn_timeout)  turns=2  fast/m1  look around\n\
             s3  waiting_input  turns=2  fast/m1"
        );
    }

    #[test]
    fn status_of_one_child_adds_queued_and_its_last_text() {
        let child = wire(&row("s1"));
        assert_eq!(
            status_one(&child, Ok(Some("All tests pass."))),
            "s1  completed  turns=2  queued=1  fast/m1\n\nAll tests pass."
        );
        assert_eq!(
            status_one(&child, Ok(None)),
            "s1  completed  turns=2  queued=1  fast/m1\n\n[no assistant text yet]"
        );
        let gone = StoreError::from(StoreErrorKind::NotFound {
            session: "s1".into(),
        });
        let text = status_one(&child, Err(&gone));
        assert!(
            text.ends_with(&format!(
                "\n\n[cannot read the subagent's transcript: {gone}]"
            )),
            "{text}"
        );
    }

    #[test]
    fn the_last_text_of_one_child_is_cut_at_32_kib_on_a_character_boundary() {
        let child = wire(&row("s1"));
        let head = "s1  completed  turns=2  queued=1  fast/m1\n\n";
        let fits = "a".repeat(STATUS_TEXT_BYTES);
        assert_eq!(status_one(&child, Ok(Some(&fits))), format!("{head}{fits}"));
        let long = format!("{}\u{e9}tail", "a".repeat(STATUS_TEXT_BYTES - 1));
        assert_eq!(
            status_one(&child, Ok(Some(&long))),
            format!(
                "{head}{}\n[... truncated to 32 KiB by ctx-agent]",
                "a".repeat(STATUS_TEXT_BYTES - 1)
            )
        );
    }

    #[test]
    fn results_and_errors_of_agent_calls() {
        let created = ChildCreated {
            session: "s1".into(),
            state: SessionState::Created,
            provider: "inline".into(),
            model: "m1".into(),
        };
        assert_eq!(
            spawned(&created),
            "Started subagent s1 (inline / m1). Its result will arrive as a message when it \
             finishes."
        );
        assert_eq!(
            sent("s1"),
            "Sent to s1; its reply will arrive as a message when it finishes."
        );
        assert_eq!(cancelled("s1", &[]), "Cancelled s1 and its subagents.");
        assert_eq!(
            cancelled("s1", &["s2".into(), "s3".into()]),
            "Cancelled s1 and its subagents.\nNot ended, held by another process: s2, s3"
        );
        assert_eq!(
            not_finished("agent_cancel"),
            "[not finished: the turn ended before agent_cancel was answered; it may have taken \
             effect. Call agent_status to check.]"
        );
        let ended = WireError {
            code: ErrorCode::Conflict,
            message: "session s1 has ended".into(),
            reason: Some(ErrorReason::Ended),
        };
        assert_eq!(
            error_text(&Pending::Send("s1".into()), &ended),
            "s1 has ended"
        );
        assert_eq!(
            error_text(&Pending::Cancel("s1".into()), &ended),
            "session s1 has ended"
        );
        let denied = WireError {
            code: ErrorCode::Denied,
            message: not_a_subagent("s9"),
            reason: None,
        };
        assert_eq!(
            error_text(&Pending::Send("s9".into()), &denied),
            "s9 is not a subagent of this session"
        );
    }
}
