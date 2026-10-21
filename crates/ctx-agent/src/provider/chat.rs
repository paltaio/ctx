//! The Chat Completions dialect: the request a step sends and the
//! decoder of its chunk stream.

use std::path::Path;

use serde_json::{Map, Value, json};

use super::attachment::{self, PDF};
use super::capability::CapabilitySet;
use super::http::HttpRequest;
use super::message::{
    AssistantMessage, Emit, Endpoint, Message, Replay, RequestInput, StepOutput, StepStop,
    ToolResultMessage, parse_arguments,
};
use super::response::Outcome;
use super::retry::{Failure, FailureKind, cut};
use super::tokens::normalize_usage;
use crate::base64;
use crate::protocol::{CacheMode, Dialect, ReasoningEcho, RetryReason, SystemRole};
use crate::store::{Native, NeutralPart, StoredPart};

/// The reasoning fields a Chat message may carry.
const REASONING_FIELDS: [&str; 3] = ["reasoning_content", "reasoning", "reasoning_details"];
/// Keys of a tool call fragment that are read; every other key is kept
/// with the call.
const CALL_KEYS: [&str; 4] = ["index", "id", "type", "function"];
/// Refusal messages are kept up to this many bytes.
const REFUSAL_BYTES: usize = 2048;

/// The `POST /chat/completions` request of a step. Body keys go out in a
/// fixed order.
pub fn request(input: &RequestInput<'_>) -> HttpRequest {
    let provider = input.provider;
    let caps = input.caps;
    let endpoint = Endpoint {
        dialect: Dialect::Chat,
        base_url: provider.base_url.clone(),
        model: input.model.to_owned(),
    };
    let cache_control = caps.cache == CacheMode::ChatCacheControl;
    let mut messages = Vec::new();
    if !input.system.is_empty() {
        let role = match caps.system_role {
            SystemRole::System => "system",
            SystemRole::Developer => "developer",
        };
        let content = if cache_control {
            json!([{"type": "text", "text": input.system, "cache_control": ephemeral()}])
        } else {
            input.system.into()
        };
        messages.push(json!({"role": role, "content": content}));
    }
    render(input.messages, &endpoint, input.dir, caps, &mut messages);
    if cache_control && let Some(last) = messages.last_mut() {
        mark_last_part(last);
    }

    let mut body = vec![
        ("model", Value::from(input.model)),
        ("messages", Value::Array(messages)),
    ];
    if !input.tools.is_empty() {
        let tools = input
            .tools
            .iter()
            .map(|tool| {
                json!({"type": "function", "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.schema,
                }})
            })
            .collect();
        body.push(("tools", Value::Array(tools)));
        body.push(("tool_choice", "auto".into()));
    }
    body.push(("stream", true.into()));
    if caps.stream_usage {
        body.push(("stream_options", json!({"include_usage": true})));
    }
    for name in ["max_tokens", "max_completion_tokens", "reasoning_effort"] {
        if let Some(value) = input.fields.get(name) {
            body.push((name, value.clone()));
        }
    }
    if caps.cache == CacheMode::OpenaiKey {
        body.push(("prompt_cache_key", input.session.into()));
    }

    let mut headers = vec![("content-type".to_owned(), "application/json".to_owned())];
    if let Some(key) = &provider.api_key {
        headers.push((
            "authorization".to_owned(),
            format!("Bearer {}", key.expose()),
        ));
    }
    for (name, value) in &provider.headers {
        headers.retain(|(set, _)| !set.eq_ignore_ascii_case(name));
        headers.push((name.clone(), value.clone()));
    }
    HttpRequest {
        url: format!(
            "{}/chat/completions",
            provider.base_url.trim_end_matches('/')
        ),
        headers,
        body: object(&body).into_bytes(),
    }
}

/// A JSON object with its keys in the given order.
fn object(fields: &[(&str, Value)]) -> String {
    let fields: Vec<String> = fields
        .iter()
        .map(|(name, value)| format!("{}:{value}", Value::from(*name)))
        .collect();
    format!("{{{}}}", fields.join(","))
}

fn ephemeral() -> Value {
    json!({"type": "ephemeral"})
}

/// Puts a cache breakpoint on the last content part of `message`, its
/// string content made a part array first.
fn mark_last_part(message: &mut Value) {
    if let Some(text) = message.get("content").and_then(Value::as_str) {
        message["content"] = json!([text_part(text)]);
    }
    if let Some(last) = message
        .get_mut("content")
        .and_then(Value::as_array_mut)
        .and_then(|parts| parts.last_mut())
    {
        last["cache_control"] = ephemeral();
    }
}

/// The conversation as Chat messages. Tool results follow their assistant
/// message as `tool` messages; the parts of a run of results that a
/// `tool` message cannot carry go into one user message after the run.
fn render(
    messages: &[Message],
    to: &Endpoint,
    dir: &Path,
    caps: &CapabilitySet,
    out: &mut Vec<Value>,
) {
    let mut moved = Vec::new();
    for message in messages {
        if !matches!(message, Message::ToolResult(_)) && !moved.is_empty() {
            out.push(json!({"role": "user", "content": std::mem::take(&mut moved)}));
        }
        match message {
            Message::ToolResult(result) => out.push(tool_message(result, dir, caps, &mut moved)),
            Message::User(parts) => {
                out.push(json!({"role": "user", "content": user_content(parts, dir, caps)}));
            }
            Message::Assistant(assistant) => out.push(assistant_message(assistant, to, caps)),
        }
    }
    if !moved.is_empty() {
        out.push(json!({"role": "user", "content": moved}));
    }
}

fn tool_message(
    result: &ToolResultMessage,
    dir: &Path,
    caps: &CapabilitySet,
    moved: &mut Vec<Value>,
) -> Value {
    let content = result.flagless_content();
    let mut texts = Vec::new();
    for part in content.iter() {
        match part {
            StoredPart::Text { text } => texts.push(text.as_str()),
            other => moved.push(content_part(other, dir, caps)),
        }
    }
    json!({"role": "tool", "tool_call_id": result.call_id, "content": texts.join("\n")})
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

fn text_part(text: &str) -> Value {
    json!({"type": "text", "text": text})
}

fn content_part(part: &StoredPart, dir: &Path, caps: &CapabilitySet) -> Value {
    match part {
        StoredPart::Text { text } => text_part(text),
        StoredPart::Image { media_type, file } => {
            let path = dir.join(file);
            match attachment::read(&path) {
                Some(bytes) if caps.image_input => json!({"type": "image_url", "image_url": {
                    "url": format!("data:{media_type};base64,{}", base64::encode(&bytes))
                }}),
                bytes => text_part(&attachment::image_note(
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
            let text = if media_type == PDF && caps.pdf_input {
                attachment::file_note(media_type, &path, bytes.map_or(0, |b| b.len()))
            } else {
                attachment::file_text(name, media_type, &path, bytes.as_deref())
            };
            text_part(&text)
        }
    }
}

/// The reasoning field written back on replayed assistant messages.
fn echo_field(echo: ReasoningEcho) -> Option<&'static str> {
    match echo {
        ReasoningEcho::None => None,
        ReasoningEcho::ReasoningContent => Some("reasoning_content"),
        ReasoningEcho::Reasoning => Some("reasoning"),
        ReasoningEcho::ReasoningDetails => Some("reasoning_details"),
    }
}

/// An assistant message: its native message with only the echoed
/// reasoning field kept, or its text and tool calls. A model that
/// requires the echoed field gets it empty when the message has none.
fn assistant_message(message: &AssistantMessage, to: &Endpoint, caps: &CapabilitySet) -> Value {
    let echo = echo_field(caps.reasoning_echo);
    let mut rendered = match message.replay(to) {
        Replay::Native(native) => {
            let mut native = native.into_owned();
            if let Some(fields) = native.as_object_mut() {
                for name in REASONING_FIELDS {
                    if echo != Some(name) {
                        fields.remove(name);
                    }
                }
            }
            native
        }
        Replay::Neutral(parts) => neutral(&parts),
    };
    if caps.reasoning_required
        && let Some(name) = echo
        && let Some(fields) = rendered.as_object_mut()
        && !fields.contains_key(name)
    {
        let empty = if name == "reasoning_details" {
            json!([])
        } else {
            json!("")
        };
        fields.insert(name.to_owned(), empty);
    }
    rendered
}

fn neutral(parts: &[&NeutralPart]) -> Value {
    let mut text = String::new();
    let mut calls = Vec::new();
    for part in parts {
        match part {
            NeutralPart::Text { text: part } => text.push_str(part),
            NeutralPart::ToolCall {
                call_id,
                name,
                args,
                ..
            } => calls.push(json!({
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": args},
            })),
            NeutralPart::Reasoning { .. } => {}
        }
    }
    let mut message = json!({"role": "assistant", "content": text_or_null(text)});
    if !calls.is_empty() {
        message["tool_calls"] = Value::Array(calls);
    }
    message
}

fn text_or_null(text: String) -> Value {
    if text.is_empty() {
        Value::Null
    } else {
        text.into()
    }
}

/// One tool call as its fragments built it.
#[derive(Debug, Clone, Default)]
struct Call {
    index: Option<u64>,
    id: String,
    name: String,
    arguments: String,
    /// Top-level keys of its fragments other than the ones read.
    extras: Map<String, Value>,
}

/// The decoder of one step's chunk stream. The output is complete at
/// `[DONE]` or at the end of the body, once a finish reason came.
#[derive(Debug, Clone, Default)]
pub struct Stream {
    text: String,
    refusal: String,
    /// Each reasoning field seen: strings concatenated, the arrays of
    /// `reasoning_details` joined in arrival order.
    reasoning: Map<String, Value>,
    /// The reasoning field clients see: the first to carry readable text.
    display: Option<&'static str>,
    display_text: String,
    calls: Vec<Call>,
    finish_reason: Option<String>,
    usage: Option<Value>,
    done: bool,
}

impl Stream {
    /// Reads one event's data; what it shows clients goes to `out`.
    pub fn event(&mut self, data: &str, out: &mut Vec<Emit>) -> Result<(), Failure> {
        if data.trim() == "[DONE]" {
            if self.finish_reason.is_none() {
                return Err(no_finish_reason());
            }
            self.done = true;
            return Ok(());
        }
        let chunk: Value = serde_json::from_str(data)
            .map_err(|_| Failure::network("the stream sent an event that is not JSON"))?;
        if chunk.get("error").is_some_and(|e| !e.is_null()) {
            return Err(Failure::from_error_body(&chunk));
        }
        if let Some(usage) = chunk.get("usage").filter(|u| u.is_object()) {
            self.usage = Some(usage.clone());
        }
        let Some(choice) = chunk
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|choices| {
                choices
                    .iter()
                    .find(|c| c.get("index").and_then(Value::as_u64).unwrap_or(0) == 0)
            })
        else {
            return Ok(());
        };
        if let Some(delta) = choice.get("delta") {
            self.delta(delta, out);
        }
        if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
            self.finish_reason = Some(reason.to_owned());
        }
        Ok(())
    }

    pub fn is_done(&self) -> bool {
        self.done
    }

    /// The step's streamed text so far.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// The readable text of the reasoning field clients see.
    pub fn reasoning(&self) -> &str {
        &self.display_text
    }

    /// Reads one delta. A reasoning field counts as seen only once it
    /// carries a non-empty value of its type.
    fn delta(&mut self, delta: &Value, out: &mut Vec<Emit>) {
        for name in REASONING_FIELDS {
            match delta.get(name) {
                Some(Value::Array(details))
                    if name == "reasoning_details" && !details.is_empty() =>
                {
                    match self.reasoning.get_mut(name) {
                        Some(Value::Array(seen)) => seen.extend(details.iter().cloned()),
                        _ => {
                            self.reasoning
                                .insert(name.to_owned(), details.clone().into());
                        }
                    }
                    let readable: String = details.iter().filter_map(readable).collect();
                    self.show(name, &readable, out);
                }
                Some(Value::String(text)) if name != "reasoning_details" && !text.is_empty() => {
                    match self.reasoning.get_mut(name) {
                        Some(Value::String(seen)) => seen.push_str(text),
                        _ => {
                            self.reasoning.insert(name.to_owned(), text.as_str().into());
                        }
                    }
                    self.show(name, text, out);
                }
                _ => {}
            }
        }
        if let Some(text) = delta.get("content").and_then(Value::as_str)
            && !text.is_empty()
        {
            self.text.push_str(text);
            out.push(Emit::Text(text.to_owned()));
        }
        if let Some(refusal) = delta.get("refusal").and_then(Value::as_str) {
            self.refusal.push_str(refusal);
        }
        if let Some(fragments) = delta.get("tool_calls").and_then(Value::as_array) {
            for fragment in fragments {
                self.fragment(fragment);
            }
        }
    }

    /// Readable reasoning text from `field`, shown when `field` is the
    /// display source.
    fn show(&mut self, field: &'static str, text: &str, out: &mut Vec<Emit>) {
        if text.is_empty() {
            return;
        }
        let display = *self.display.get_or_insert(field);
        if display == field {
            self.display_text.push_str(text);
            out.push(Emit::Reasoning(text.to_owned()));
        }
    }

    /// Adds a tool call fragment to the call it belongs to: the call of
    /// its `index`, else of its `id`; a fragment with neither opens a call
    /// when it names a function and otherwise continues the last call.
    fn fragment(&mut self, fragment: &Value) {
        let index = fragment.get("index").and_then(Value::as_u64);
        let id = non_empty(fragment.get("id"));
        let name = non_empty(fragment.pointer("/function/name"));
        let found = match (index, id) {
            (Some(index), _) => self.calls.iter().position(|c| c.index == Some(index)),
            (None, Some(id)) => self.calls.iter().position(|c| c.id == id),
            (None, None) if name.is_some() => None,
            (None, None) => self.calls.len().checked_sub(1),
        };
        let at = found.unwrap_or_else(|| {
            self.calls.push(Call {
                index,
                ..Call::default()
            });
            self.calls.len() - 1
        });
        let call = &mut self.calls[at];
        if call.id.is_empty()
            && let Some(id) = id
        {
            id.clone_into(&mut call.id);
        }
        if call.name.is_empty()
            && let Some(name) = name
        {
            name.clone_into(&mut call.name);
        }
        match fragment.pointer("/function/arguments") {
            None | Some(Value::Null) => {}
            Some(Value::String(arguments)) => call.arguments.push_str(arguments),
            Some(other) => call.arguments.push_str(&other.to_string()),
        }
        if let Some(fields) = fragment.as_object() {
            for (key, value) in fields {
                if !CALL_KEYS.contains(&key.as_str()) {
                    call.extras.insert(key.clone(), value.clone());
                }
            }
        }
    }

    /// The outcome of a body that ended: the output when a finish reason
    /// came, else a broken stream.
    pub fn end_of_body(&self, out: &mut Vec<Emit>) -> Outcome {
        if self.finish_reason.is_none() {
            return Err(no_finish_reason());
        }
        self.finish(out)
    }

    /// The step's output once the stream is complete. The finals of the
    /// reasoning and the text go to `out`. At a Length stop, the last call
    /// is left out when its arguments are not a JSON object.
    pub fn finish(&self, out: &mut Vec<Emit>) -> Outcome {
        let reason = self.finish_reason.as_deref().unwrap_or_default();
        if self.refusal.is_empty() && reason == "insufficient_system_resource" {
            return Err(Failure {
                kind: FailureKind::Retryable(RetryReason::Server),
                message: "the provider ran out of resources (insufficient_system_resource)"
                    .to_owned(),
                status: None,
                retry_after: None,
            });
        }
        if !self.display_text.is_empty() {
            out.push(Emit::ReasoningFinal(self.display_text.clone()));
        }
        if !self.text.is_empty() {
            out.push(Emit::TextFinal(self.text.clone()));
        }
        let mut calls = self.calls.clone();
        for (k, call) in calls.iter_mut().enumerate() {
            if call.id.is_empty() {
                call.id = format!("call_{}", k + 1);
            }
        }
        let stop = if self.refusal.is_empty() {
            match reason {
                "stop" | "tool_calls" | "function_call" if calls.is_empty() => StepStop::End,
                "stop" | "tool_calls" | "function_call" => StepStop::ToolUse,
                "length" => {
                    let cut_call = calls
                        .last()
                        .is_some_and(|call| parse_arguments(&call.arguments).is_err());
                    if cut_call {
                        calls.pop();
                    }
                    StepStop::Length { cut_call }
                }
                "content_filter" => StepStop::Refusal {
                    message: "the provider's content filter stopped the output".to_owned(),
                },
                "error" => StepStop::Error {
                    message: "the provider ended the output with an error".to_owned(),
                },
                other => StepStop::Error {
                    message: format!("the provider ended the output with finish_reason {other}"),
                },
            }
        } else {
            let message = format!("the model refused the request: {}", self.refusal);
            StepStop::Refusal {
                message: cut(&message, REFUSAL_BYTES).to_owned(),
            }
        };
        Ok(self.output(&calls, stop))
    }

    fn output(&self, calls: &[Call], stop: StepStop) -> StepOutput {
        let mut parts = Vec::new();
        let mut native = json!({"role": "assistant", "content": text_or_null(self.text.clone())});
        if !self.reasoning.is_empty() {
            parts.push(NeutralPart::Reasoning {
                dialect: Dialect::Chat,
                summary: Some(self.display_text.clone()),
                data: Value::Object(self.reasoning.clone()),
            });
            if let Some(fields) = native.as_object_mut() {
                fields.extend(self.reasoning.clone());
            }
        }
        if !self.text.is_empty() {
            parts.push(NeutralPart::Text {
                text: self.text.clone(),
            });
        }
        let mut tool_calls = Vec::new();
        for call in calls {
            let mut value = json!({
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments},
            });
            if let Some(fields) = value.as_object_mut() {
                fields.extend(call.extras.clone());
            }
            tool_calls.push(value);
            parts.push(NeutralPart::ToolCall {
                call_id: call.id.clone(),
                name: call.name.clone(),
                args: call.arguments.clone(),
                extras: (!call.extras.is_empty()).then(|| Value::Object(call.extras.clone())),
            });
        }
        if !tool_calls.is_empty() {
            native["tool_calls"] = Value::Array(tool_calls);
        }
        StepOutput {
            parts,
            native: Native {
                dialect: Dialect::Chat,
                json: native,
            },
            stop,
            usage: self
                .usage
                .as_ref()
                .map(|usage| normalize_usage(Dialect::Chat, usage)),
        }
    }
}

fn no_finish_reason() -> Failure {
    Failure::network("the stream ended before a finish reason")
}

fn non_empty(value: Option<&Value>) -> Option<&str> {
    value.and_then(Value::as_str).filter(|s| !s.is_empty())
}

/// The readable text of a `reasoning_details` entry.
fn readable(entry: &Value) -> Option<&str> {
    let field = match entry.get("type").and_then(Value::as_str)? {
        "reasoning.text" => "text",
        "reasoning.summary" => "summary",
        _ => return None,
    };
    entry.get(field).and_then(Value::as_str)
}

#[cfg(test)]
mod tests;
