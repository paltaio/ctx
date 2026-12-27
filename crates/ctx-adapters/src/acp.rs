//! The parts of the Agent Client Protocol (ACP) that do not depend on
//! the engine speaking it: the direction of an incoming frame, replies,
//! `session/cancel`, streamed delta runs, and tool pairs. Turn state,
//! settling, usage, steering, and questions belong to each adapter.

use serde_json::{Map, Value, json};

use ctx_wire::wire::{AgentReasoning, AgentText, Event, ToolFinished, ToolStarted};

use crate::helpers::frame;

/// One incoming JSON-RPC frame, classified by direction and never by
/// id: an agent numbers its own requests, and those ids can equal the
/// ones the client chose.
pub(crate) enum Inbound<'a> {
    /// `method` and `id`: a request to the client.
    Request {
        id: &'a Value,
        method: &'a str,
        params: Option<&'a Map<String, Value>>,
    },
    /// `method` without `id`.
    Notification {
        method: &'a str,
        params: Option<&'a Map<String, Value>>,
    },
    /// An unsigned integer `id` without `method`: the response to a
    /// client request, whose ids are all of that type.
    Response { id: u64 },
}

/// Classifies one incoming frame; `None` for a frame that is none
/// of the three. A `method` that is not a string counts as absent.
/// Beside a `method`, an `id` of any type counts as present, null
/// included.
pub(crate) fn inbound(record: &Map<String, Value>) -> Option<Inbound<'_>> {
    let params = record.get("params").and_then(Value::as_object);
    if let Some(method) = record.get("method").and_then(Value::as_str) {
        return Some(match record.get("id") {
            Some(id) => Inbound::Request { id, method, params },
            None => Inbound::Notification { method, params },
        });
    }
    let id = record.get("id").and_then(Value::as_u64)?;
    Some(Inbound::Response { id })
}

/// One JSON-RPC result frame answering an engine request, echoing its
/// id verbatim.
pub(crate) fn reply(id: &Value, result: Value) -> String {
    let mut frame = Map::new();
    frame.insert("jsonrpc".to_owned(), json!("2.0"));
    frame.insert("id".to_owned(), id.clone());
    frame.insert("result".to_owned(), result);
    Value::Object(frame).to_string()
}

/// The `session/cancel` notification, which stops the session's running
/// prompt.
pub(crate) fn cancel(session: &str) -> String {
    frame(None, "session/cancel", Some(json!({"sessionId": session})))
}

/// The reply answering a `session/request_permission` with the first
/// option matching `kind`; `None` when the request offers no such
/// option or the first one carries no `optionId`.
pub(crate) fn select_permission(
    id: &Value,
    params: Option<&Map<String, Value>>,
    kind: &str,
) -> Option<String> {
    let option_id = params
        .and_then(|p| p.get("options"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .find(|option| option.get("kind").and_then(Value::as_str) == Some(kind))
        .and_then(|option| option.get("optionId"))
        .cloned()?;
    Some(reply(
        id,
        json!({"outcome": {"outcome": "selected", "optionId": option_id}}),
    ))
}

/// The reply answering a `session/request_permission` with its own
/// `reject_once` option; `None` when the request offers no such option
/// or the first one carries no `optionId`.
pub(crate) fn reject_permission(id: &Value, params: Option<&Map<String, Value>>) -> Option<String> {
    select_permission(id, params, "reject_once")
}

/// Per-run cap (1 MiB) on buffered delta text and reasoning chunks so a
/// multi-million-line flood keeps parser memory bounded while still
/// streaming every non-final text delta.
const DELTA_RUN_MAX_BYTES: usize = 1024 * 1024;

/// Appends `data` to `buf` up to [`DELTA_RUN_MAX_BYTES`] on a UTF-8
/// character boundary.
fn push_capped(buf: &mut String, data: &str) {
    let remaining = DELTA_RUN_MAX_BYTES.saturating_sub(buf.len());
    if remaining == 0 {
        return;
    }
    if data.len() <= remaining {
        buf.push_str(data);
    } else {
        buf.push_str(&data[..data.floor_char_boundary(remaining)]);
    }
}

/// The streamed delta runs of one turn: text chunks and thought
/// chunks. No aggregate follows the chunks, so their concatenation is
/// the authoritative content: text chunks stream as non-final
/// `agent.text` frames and the frame ending a run flushes the whole
/// concatenation - one final `agent.text`, one `agent.reasoning` per
/// run - with the last flushed text run standing as the turn's final
/// text.
#[derive(Debug, Default)]
pub(crate) struct DeltaRuns {
    /// The current thought run's concatenated chunks.
    thought: String,
    /// The current text run's concatenated chunks.
    text: String,
}

impl DeltaRuns {
    /// Buffers one thought chunk, flushing the text run it ends.
    pub(crate) fn push_thought(
        &mut self,
        data: &str,
        final_text: &mut Option<String>,
    ) -> Vec<Event> {
        let events = self.flush_text(final_text);
        push_capped(&mut self.thought, data);
        events
    }

    /// Buffers one text chunk as a non-final delta, flushing the
    /// thought run it ends.
    pub(crate) fn push_text(&mut self, data: &str) -> Vec<Event> {
        let mut events = self.flush_thought();
        push_capped(&mut self.text, data);
        if !data.is_empty() {
            events.push(Event::AgentText(AgentText {
                agent_id: String::new(),
                text: data.to_owned(),
                r#final: Some(false),
            }));
        }
        events
    }

    /// Flushes a finished thought run as one whole reasoning summary.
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

    /// Flushes a finished text run as one final frame carrying the
    /// whole concatenation, the run's authoritative text.
    fn flush_text(&mut self, final_text: &mut Option<String>) -> Vec<Event> {
        if self.text.is_empty() {
            return Vec::new();
        }
        let text = std::mem::take(&mut self.text);
        *final_text = Some(text.clone());
        vec![Event::AgentText(AgentText {
            agent_id: String::new(),
            text,
            r#final: Some(true),
        })]
    }

    /// Whether an unflushed text run is buffered.
    pub(crate) fn has_text(&self) -> bool {
        !self.text.is_empty()
    }

    /// Flushes both delta runs.
    pub(crate) fn flush(&mut self, final_text: &mut Option<String>) -> Vec<Event> {
        let mut events = self.flush_thought();
        events.extend(self.flush_text(final_text));
        events
    }
}

/// The text of one streamed chunk update (`content.text`).
pub(crate) fn chunk_text(update: &Map<String, Value>) -> Option<&str> {
    update
        .get("content")
        .and_then(|c| c.get("text"))
        .and_then(Value::as_str)
}

/// The `tool.started` a `tool_call` update opens its pair with; `None`
/// for an update without a call id or one `tool_name` reads no name
/// from. `rawInput` rides as the args verbatim.
pub(crate) fn tool_call_event(
    update: &Map<String, Value>,
    tool_name: impl FnOnce(&Map<String, Value>) -> Option<String>,
) -> Option<Event> {
    let call_id = update
        .get("toolCallId")
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())?;
    let tool = tool_name(update)?;
    Some(Event::ToolStarted(ToolStarted {
        agent_id: String::new(),
        call_id: call_id.to_owned(),
        tool,
        args: update.get("rawInput").cloned().unwrap_or(Value::Null),
        display_name: None,
    }))
}

/// How one `tool_call_update` resolves.
pub(crate) enum ToolUpdate {
    /// The terminal update closing the pair.
    Finished(Box<Event>),
    /// An intermediate update, with no status or `in_progress`: it puts
    /// nothing typed on the stream.
    Silent,
    /// An update without a call id or with any other status.
    Outside,
}

/// What a completed tool's `rawOutput` says about the command it ran.
pub(crate) struct CommandEnd {
    /// The command's exit code, where the output carries one.
    pub(crate) exit_code: Option<i64>,
}

/// Resolves one `tool_call_update` into its pair-closing event, a
/// consumed intermediate, or an out-of-shape update. `command_end`
/// reads a completed tool's `rawOutput`, answering `None` for a tool
/// that ran no command.
pub(crate) fn tool_update(
    record: &Map<String, Value>,
    command_end: impl FnOnce(&Value) -> Option<CommandEnd>,
) -> ToolUpdate {
    let Some(call_id) = record
        .get("toolCallId")
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())
    else {
        return ToolUpdate::Outside;
    };
    match record.get("status").and_then(Value::as_str) {
        Some("completed") => {
            let raw_output = record.get("rawOutput").cloned().unwrap_or(Value::Null);
            let mut result = json!({
                "content": record.get("content").cloned().unwrap_or(Value::Null),
            });
            // A command's output is the update's content text.
            let mut ok = true;
            if let Some(end) = command_end(&raw_output) {
                result["output"] = Value::String(content_text(record.get("content")));
                if let Some(exit_code) = end.exit_code {
                    ok = exit_code == 0;
                    result["exit_code"] = json!(exit_code);
                }
            }
            result["raw_output"] = raw_output;
            ToolUpdate::Finished(Box::new(Event::ToolFinished(ToolFinished {
                call_id: call_id.to_owned(),
                ok,
                result: Some(result),
                error: None,
            })))
        }
        Some("failed") => {
            let text = content_text(record.get("content"));
            ToolUpdate::Finished(Box::new(Event::ToolFinished(ToolFinished {
                call_id: call_id.to_owned(),
                ok: false,
                result: None,
                error: Some(if text.is_empty() {
                    "tool call failed".to_owned()
                } else {
                    text
                }),
            })))
        }
        None | Some("in_progress") => ToolUpdate::Silent,
        Some(_) => ToolUpdate::Outside,
    }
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
