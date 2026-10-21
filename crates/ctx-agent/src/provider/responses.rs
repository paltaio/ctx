//! The Responses dialect: the request a step sends and the decoder of its
//! event stream.

use std::path::Path;

use serde_json::{Value, json};

use super::attachment::{self, PDF};
use super::capability::CapabilitySet;
use super::codec::{bearer_request, content_filter_stop, refusal_stop};
use super::http::HttpRequest;
use super::message::{
    Emit, Endpoint, Message, Replay, RequestInput, StepOutput, StepStop, ToolResultMessage,
    parse_arguments,
};
use super::response::Outcome;
use super::retry::Failure;
use super::tokens::normalize_usage;
use crate::base64;
use crate::protocol::{CacheMode, Dialect};
use crate::store::{Native, NeutralPart, StoredPart};

/// Reasoning items come back with their encrypted content only when the
/// request asks for it, and a request that stores nothing on the server
/// has to send that content back.
const INCLUDE: &str = "reasoning.encrypted_content";
/// Joins the entries of a reasoning item's summary or text.
const ENTRY_SEPARATOR: &str = "\n\n";

/// The `POST /responses` request of a step. Body keys go out in a fixed
/// order.
pub fn request(input: &RequestInput<'_>) -> HttpRequest {
    let provider = input.provider;
    let endpoint = Endpoint {
        dialect: Dialect::Responses,
        base_url: provider.base_url.clone(),
        model: input.model.to_owned(),
    };
    let mut body = vec![("model", Value::from(input.model))];
    if !input.system.is_empty() {
        body.push(("instructions", input.system.into()));
    }
    let items = render(input.messages, &endpoint, input.dir, input.caps);
    body.push(("input", Value::Array(items)));
    if !input.tools.is_empty() {
        let tools = input
            .tools
            .iter()
            .map(|tool| {
                json!({
                    "type": "function",
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.schema,
                    "strict": false,
                })
            })
            .collect();
        body.push(("tools", Value::Array(tools)));
        body.push(("tool_choice", "auto".into()));
    }
    body.push(("store", false.into()));
    body.push(("stream", true.into()));
    // A model that takes no effort has no reasoning and refuses `include`.
    if !input.caps.efforts.is_empty() {
        body.push(("include", json!([INCLUDE])));
    }
    for name in ["reasoning", "max_output_tokens"] {
        if let Some(value) = input.fields.get(name) {
            body.push((name, value.clone()));
        }
    }
    if input.caps.cache == CacheMode::OpenaiKey {
        body.push(("prompt_cache_key", input.session.into()));
    }
    bearer_request(provider, "/responses", &body)
}

/// The conversation as input items. An assistant message from the same
/// endpoint sends its stored output items back; a reasoning item without
/// encrypted content is left out, since a server that stores nothing
/// cannot use it.
fn render(messages: &[Message], to: &Endpoint, dir: &Path, caps: &CapabilitySet) -> Vec<Value> {
    let mut items = Vec::new();
    for message in messages {
        match message {
            Message::User(parts) => items.push(json!({
                "type": "message",
                "role": "user",
                "content": user_content(parts, dir, caps),
            })),
            Message::Assistant(assistant) => match assistant.replay(to) {
                Replay::Native(native) => items.extend(
                    native
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter(|item| replayable(item))
                        .cloned(),
                ),
                Replay::Neutral(parts) => items.extend(parts.into_iter().filter_map(neutral)),
            },
            Message::ToolResult(result) => items.push(tool_output(result, dir, caps)),
        }
    }
    items
}

fn replayable(item: &Value) -> bool {
    item.get("type").and_then(Value::as_str) != Some("reasoning")
        || item
            .get("encrypted_content")
            .and_then(Value::as_str)
            .is_some_and(|content| !content.is_empty())
}

/// A neutral part as an input item; reasoning and empty text send
/// nothing.
fn neutral(part: &NeutralPart) -> Option<Value> {
    match part {
        NeutralPart::Text { text } if !text.is_empty() => {
            Some(json!({"role": "assistant", "content": text}))
        }
        NeutralPart::ToolCall {
            call_id,
            name,
            args,
            ..
        } => Some(json!({
            "type": "function_call",
            "call_id": call_id,
            "name": name,
            "arguments": args,
        })),
        NeutralPart::Text { .. } | NeutralPart::Reasoning { .. } => None,
    }
}

/// A tool result: its text joined with newlines when it is all text,
/// else its parts as a user item renders them.
fn tool_output(result: &ToolResultMessage, dir: &Path, caps: &CapabilitySet) -> Value {
    let content = result.flagless_content();
    let texts: Option<Vec<&str>> = content
        .iter()
        .map(|part| match part {
            StoredPart::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    let output: Value = match texts {
        Some(texts) => texts.join("\n").into(),
        None => content
            .iter()
            .map(|part| content_part(part, dir, caps))
            .collect(),
    };
    json!({"type": "function_call_output", "call_id": result.call_id, "output": output})
}

/// A user item's content: a string for a single text part, else a part
/// array.
fn user_content(parts: &[StoredPart], dir: &Path, caps: &CapabilitySet) -> Value {
    if let [StoredPart::Text { text }] = parts {
        return text.as_str().into();
    }
    parts
        .iter()
        .map(|part| content_part(part, dir, caps))
        .collect()
}

fn input_text(text: &str) -> Value {
    json!({"type": "input_text", "text": text})
}

fn content_part(part: &StoredPart, dir: &Path, caps: &CapabilitySet) -> Value {
    match part {
        StoredPart::Text { text } => input_text(text),
        StoredPart::Image { media_type, file } => {
            let path = dir.join(file);
            match attachment::read(&path) {
                Some(bytes) if caps.image_input => json!({
                    "type": "input_image",
                    "image_url": format!("data:{media_type};base64,{}", base64::encode(&bytes)),
                }),
                bytes => input_text(&attachment::image_note(
                    media_type,
                    &path,
                    bytes.map_or(0, |b| b.len()),
                )),
            }
        }
        StoredPart::File {
            name,
            media_type,
            file,
        } => {
            let path = dir.join(file);
            let bytes = attachment::read(&path);
            if let Some(bytes) = &bytes
                && media_type == PDF
                && caps.pdf_input
            {
                return json!({
                    "type": "input_file",
                    "filename": name,
                    "file_data": format!("data:{PDF};base64,{}", base64::encode(bytes)),
                });
            }
            input_text(&attachment::file_text(
                name,
                media_type,
                &path,
                bytes.as_deref(),
            ))
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Message,
    Reasoning,
    Call,
    /// An item type the decoder does not read; stored as received.
    Other,
}

impl Kind {
    fn of(item: &Value) -> Self {
        match item.get("type").and_then(Value::as_str) {
            Some("message") => Self::Message,
            Some("reasoning") => Self::Reasoning,
            Some("function_call") => Self::Call,
            _ => Self::Other,
        }
    }
}

/// The part of a reasoning item clients are shown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Source {
    Summary,
    Text,
}

impl Source {
    fn field(self) -> &'static str {
        match self {
            Self::Summary => "summary",
            Self::Text => "content",
        }
    }
}

/// One output item as its events built it.
#[derive(Debug, Clone)]
struct Item {
    index: u64,
    kind: Kind,
    refusal: String,
    arguments: String,
    /// The first of summary and reasoning text to bring a delta.
    source: Option<Source>,
    /// The entry of the source whose text was shown last.
    entry: Option<u64>,
    /// The item as `response.output_item.done` carried it.
    done: Option<Value>,
}

impl Item {
    fn new(index: u64, kind: Kind) -> Self {
        Self {
            index,
            kind,
            refusal: String::new(),
            arguments: String::new(),
            source: None,
            entry: None,
            done: None,
        }
    }
}

/// The event that completed the output.
#[derive(Debug, Clone)]
struct End {
    incomplete: bool,
    response: Value,
}

/// The decoder of one step's event stream. The output is complete at
/// `response.completed` or `response.incomplete`.
#[derive(Debug, Clone, Default)]
pub struct Stream {
    /// In the order they were opened.
    items: Vec<Item>,
    text: String,
    reasoning: String,
    end: Option<End>,
}

impl Stream {
    /// Reads one event's data; what it shows clients goes to `out`.
    pub fn event(&mut self, data: &str, out: &mut Vec<Emit>) -> Result<(), Failure> {
        if data.trim() == "[DONE]" {
            return Ok(());
        }
        let event: Value = serde_json::from_str(data)
            .map_err(|_| Failure::network("the stream sent an event that is not JSON"))?;
        let index = event.get("output_index").and_then(Value::as_u64);
        let delta = event
            .get("delta")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let at = |name: &str| event.get(name).and_then(Value::as_u64).unwrap_or(0);
        match event
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default()
        {
            "response.output_item.added" => {
                if let (Some(index), Some(item)) = (index, object_item(&event)) {
                    self.added(index, item, out);
                }
            }
            "response.output_text.delta" => {
                if let Some(index) = index {
                    self.open(index, Kind::Message);
                    self.show_text(delta, out);
                }
            }
            "response.refusal.delta" => {
                if let Some(index) = index {
                    self.open(index, Kind::Message).refusal.push_str(delta);
                }
            }
            "response.reasoning_summary_text.delta" => {
                if let Some(index) = index {
                    let entry = at("summary_index");
                    self.show_reasoning(index, Source::Summary, entry, delta, out);
                }
            }
            "response.reasoning_text.delta" => {
                if let Some(index) = index {
                    let entry = at("content_index");
                    self.show_reasoning(index, Source::Text, entry, delta, out);
                }
            }
            "response.function_call_arguments.delta" => {
                if let Some(index) = index {
                    self.open(index, Kind::Call).arguments.push_str(delta);
                }
            }
            "response.output_item.done" => {
                if let (Some(index), Some(item)) = (index, object_item(&event)) {
                    self.done(index, item, out);
                }
            }
            kind @ ("response.completed" | "response.incomplete") => {
                self.end = Some(End {
                    incomplete: kind == "response.incomplete",
                    response: event.get("response").cloned().unwrap_or_default(),
                });
            }
            "response.failed" => {
                let response = event.get("response").cloned().unwrap_or_default();
                return Err(Failure::from_error_body(&response));
            }
            "response.error" => return Err(Failure::from_error_body(&event)),
            "error" => return Err(Failure::from_error_body(&error_event(&event))),
            _ => {}
        }
        Ok(())
    }

    pub fn is_done(&self) -> bool {
        self.end.is_some()
    }

    /// The text deltas shown so far.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// The reasoning deltas shown so far.
    pub fn reasoning(&self) -> &str {
        &self.reasoning
    }

    /// The item at `index`, opened as `kind` when no event opened it yet.
    fn open(&mut self, index: u64, kind: Kind) -> &mut Item {
        let at = self
            .items
            .iter()
            .position(|item| item.index == index)
            .unwrap_or_else(|| {
                self.items.push(Item::new(index, kind));
                self.items.len() - 1
            });
        &mut self.items[at]
    }

    /// An item's opening event: text it already carries is shown as
    /// deltas.
    fn added(&mut self, index: u64, item: &Value, out: &mut Vec<Emit>) {
        if self.items.iter().any(|open| open.index == index) {
            return;
        }
        let kind = Kind::of(item);
        self.open(index, kind);
        match kind {
            Kind::Message => {
                for part in entries(item, "content") {
                    if part.get("type").and_then(Value::as_str) == Some("output_text") {
                        self.show_text(text_of(part), out);
                    }
                }
            }
            Kind::Reasoning => {
                for source in [Source::Summary, Source::Text] {
                    for (entry, part) in (0u64..).zip(entries(item, source.field())) {
                        self.show_reasoning(index, source, entry, text_of(part), out);
                    }
                }
            }
            Kind::Call | Kind::Other => {}
        }
    }

    fn show_text(&mut self, text: &str, out: &mut Vec<Emit>) {
        if !text.is_empty() {
            self.text.push_str(text);
            out.push(Emit::Text(text.to_owned()));
        }
    }

    /// Shows a reasoning delta of entry `entry` when `source` is the
    /// item's display source; the first text of a later entry is preceded
    /// by the separator, so the deltas add up to the display text.
    fn show_reasoning(
        &mut self,
        index: u64,
        source: Source,
        entry: u64,
        text: &str,
        out: &mut Vec<Emit>,
    ) {
        if text.is_empty() {
            return;
        }
        let item = self.open(index, Kind::Reasoning);
        if *item.source.get_or_insert(source) != source {
            return;
        }
        let new_entry = item.entry.is_some_and(|shown| shown != entry);
        item.entry = Some(entry);
        if new_entry {
            self.reasoning.push_str(ENTRY_SEPARATOR);
            out.push(Emit::Reasoning(ENTRY_SEPARATOR.to_owned()));
        }
        self.reasoning.push_str(text);
        out.push(Emit::Reasoning(text.to_owned()));
    }

    /// An item is final: it is kept as received and emits its final
    /// frame.
    fn done(&mut self, index: u64, item: &Value, out: &mut Vec<Emit>) {
        let kind = Kind::of(item);
        let open = self.open(index, kind);
        open.kind = kind;
        open.done = Some(item.clone());
        match kind {
            Kind::Message => {
                let text = message_text(item);
                if !text.is_empty() {
                    out.push(Emit::TextFinal(text));
                }
            }
            Kind::Reasoning => {
                let display = display_text(item, open.source);
                if !display.is_empty() {
                    out.push(Emit::ReasoningFinal(display));
                }
            }
            Kind::Call | Kind::Other => {}
        }
    }

    /// A stream whose body ended before the output was complete.
    pub fn end_of_body(&self) -> Outcome {
        Err(Failure::network(
            "the stream ended before the response was complete",
        ))
    }

    /// The step's output once the stream is complete: the items that
    /// were done, in output order. At a Length stop a cut call is left
    /// out, with the reasoning item right before it.
    pub fn finish(&self) -> Outcome {
        let Some(end) = &self.end else {
            return self.end_of_body();
        };
        let mut order: Vec<&Item> = self.items.iter().collect();
        order.sort_by_key(|item| item.index);
        let mut calls = 0;
        let output: Vec<(&Item, Option<Value>)> = order
            .iter()
            .map(|item| {
                let value = item.done.clone().map(|mut value| {
                    if item.kind == Kind::Call {
                        calls += 1;
                        if text_of_field(&value, "call_id").is_empty() {
                            value["call_id"] = format!("call_{calls}").into();
                        }
                        if !value.get("arguments").is_some_and(Value::is_string) {
                            value["arguments"] = item.arguments.clone().into();
                        }
                    }
                    value
                });
                (*item, value)
            })
            .collect();

        let refusal: String = order
            .iter()
            .filter(|item| item.kind == Kind::Message)
            .map(|item| {
                let stored = item.done.as_ref().map(refusal_text).unwrap_or_default();
                if stored.is_empty() {
                    item.refusal.clone()
                } else {
                    stored
                }
            })
            .collect();
        let mut stop = if refusal.is_empty() {
            stop(end)
        } else {
            refusal_stop(&refusal)
        };
        let mut removed = vec![false; output.len()];
        if let StepStop::Length { cut_call } = &mut stop {
            removed = cut_at_length(&output);
            *cut_call = removed.contains(&true);
        }
        let done: Vec<(&Item, Value)> = output
            .into_iter()
            .zip(removed)
            .filter_map(|((item, value), removed)| Some((item, value.filter(|_| !removed)?)))
            .collect();

        let mut parts = Vec::new();
        for (item, value) in &done {
            match item.kind {
                Kind::Reasoning => parts.push(NeutralPart::Reasoning {
                    dialect: Dialect::Responses,
                    summary: Some(display_text(value, item.source)),
                    data: value.clone(),
                }),
                Kind::Message => {
                    let text = message_text(value);
                    if !text.is_empty() {
                        parts.push(NeutralPart::Text { text });
                    }
                }
                Kind::Call => parts.push(NeutralPart::ToolCall {
                    call_id: text_of_field(value, "call_id").to_owned(),
                    name: text_of_field(value, "name").to_owned(),
                    args: text_of_field(value, "arguments").to_owned(),
                    extras: None,
                }),
                Kind::Other => {}
            }
        }
        if stop == StepStop::End
            && parts
                .iter()
                .any(|part| matches!(part, NeutralPart::ToolCall { .. }))
        {
            stop = StepStop::ToolUse;
        }
        Ok(StepOutput {
            parts,
            native: Native {
                dialect: Dialect::Responses,
                json: Value::Array(done.into_iter().map(|(_, value)| value).collect()),
            },
            stop,
            usage: end
                .response
                .get("usage")
                .filter(|usage| usage.is_object())
                .map(|usage| normalize_usage(Dialect::Responses, usage)),
        })
    }
}

/// The stop of a complete output without a refusal. A completed output
/// ends here; its tool calls turn that into a tool use once they are
/// known.
fn stop(end: &End) -> StepStop {
    if !end.incomplete {
        return StepStop::End;
    }
    match end
        .response
        .pointer("/incomplete_details/reason")
        .and_then(Value::as_str)
    {
        Some("max_output_tokens") => StepStop::Length { cut_call: false },
        Some("content_filter") => content_filter_stop(),
        Some(reason) => StepStop::Error {
            message: format!("the response ended incomplete: {reason}"),
        },
        None => StepStop::Error {
            message: "the response ended incomplete".to_owned(),
        },
    }
}

/// Which items of `output`, in output order, a Length stop removes: every
/// cut call, including one opened without its done item, and a reasoning
/// item whose next item is a cut call, since a reasoning item is sent back
/// only with the item that followed it.
fn cut_at_length(output: &[(&Item, Option<Value>)]) -> Vec<bool> {
    let last_call = output.iter().rposition(|(item, _)| item.kind == Kind::Call);
    let cut: Vec<bool> = output
        .iter()
        .enumerate()
        .map(|(at, (item, value))| {
            item.kind == Kind::Call
                && value
                    .as_ref()
                    .is_none_or(|value| is_cut(value, Some(at) == last_call))
        })
        .collect();
    let next_cut = cut.iter().skip(1).chain([&false]);
    output
        .iter()
        .zip(&cut)
        .zip(next_cut)
        .map(|(((item, _), &cut), &next_cut)| cut || (item.kind == Kind::Reasoning && next_cut))
        .collect()
}

/// A done call the output limit cut: one that did not complete, or the
/// last call when its arguments do not parse.
fn is_cut(call: &Value, last: bool) -> bool {
    let unfinished = call
        .get("status")
        .and_then(Value::as_str)
        .is_some_and(|status| status != "completed");
    unfinished || (last && parse_arguments(text_of_field(call, "arguments")).is_err())
}

/// The `item` of an event, when it is an object.
fn object_item(event: &Value) -> Option<&Value> {
    event.get("item").filter(|item| item.is_object())
}

/// An `error` event as an error object: its top-level `code` and
/// `message` stand for the error's when it carries no error object.
fn error_event(event: &Value) -> Value {
    let mut event = event.clone();
    if event.get("error").is_some_and(Value::is_object) {
        return event;
    }
    let mut error = serde_json::Map::new();
    for name in ["code", "message"] {
        if let Some(value) = event.get(name).filter(|value| !value.is_null()) {
            error.insert(name.to_owned(), value.clone());
        }
    }
    if !error.is_empty() {
        event["error"] = Value::Object(error);
    }
    event
}

fn entries<'a>(item: &'a Value, field: &str) -> impl Iterator<Item = &'a Value> {
    item.get(field)
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
}

fn text_of(entry: &Value) -> &str {
    text_of_field(entry, "text")
}

fn text_of_field<'a>(value: &'a Value, field: &str) -> &'a str {
    value.get(field).and_then(Value::as_str).unwrap_or_default()
}

/// A message's text: its `output_text` parts in order.
fn message_text(item: &Value) -> String {
    entries(item, "content")
        .filter(|part| part.get("type").and_then(Value::as_str) == Some("output_text"))
        .map(text_of)
        .collect()
}

/// A message's refusal parts in order.
fn refusal_text(item: &Value) -> String {
    entries(item, "content")
        .filter(|part| part.get("type").and_then(Value::as_str) == Some("refusal"))
        .map(|part| text_of_field(part, "refusal"))
        .collect()
}

/// A reasoning item's display text: the non-empty entries of the source
/// that streamed, else of its summary when that holds text, else of its
/// reasoning text, joined with the separator.
fn display_text(item: &Value, streamed: Option<Source>) -> String {
    let source = streamed.unwrap_or_else(|| {
        if entries(item, Source::Summary.field()).any(|entry| !text_of(entry).is_empty()) {
            Source::Summary
        } else {
            Source::Text
        }
    });
    entries(item, source.field())
        .map(text_of)
        .filter(|text| !text.is_empty())
        .collect::<Vec<_>>()
        .join(ENTRY_SEPARATOR)
}

#[cfg(test)]
mod tests;
