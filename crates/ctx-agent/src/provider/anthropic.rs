//! The Anthropic Messages dialect: the request a step sends and the
//! decoder of its event stream.

use std::fs;
use std::path::Path;

use serde_json::{Map, Value, json};

use super::capability::CapabilitySet;
use super::http::HttpRequest;
use super::message::{
    Endpoint, Message, Replay, StepOutput, StepStop, ToolDef, ToolResultMessage, anthropic_tool_id,
    parse_arguments,
};
use super::retry::Failure;
use super::tokens::normalize_usage;
use crate::base64;
use crate::config::CacheTtl;
use crate::log;
use crate::protocol::{Auth, CacheMode, Dialect, InlineProvider};
use crate::store::{Native, NeutralPart, StoredPart};

const VERSION: &str = "2023-06-01";
/// Sent on every request to a model whose thinking blocks are bound to
/// the unchanged prefix.
const BINDING_BETA: &str = "thinking-binding-controls-2026-08-01";
/// Text files up to this size are sent inline.
const INLINE_FILE_BYTES: usize = 256 << 10;

/// Everything a request is built from.
#[derive(Debug, Clone, Copy)]
pub struct RequestInput<'a> {
    pub provider: &'a InlineProvider,
    pub model: &'a str,
    /// Empty sends no system prompt.
    pub system: &'a str,
    pub messages: &'a [Message],
    /// The tools the model may call, in the order they are sent.
    pub tools: &'a [ToolDef],
    pub caps: &'a CapabilitySet,
    /// The effort and output cap fields of [`super::request_fields`].
    pub fields: &'a Map<String, Value>,
    pub cache_ttl: CacheTtl,
    /// The session directory attachment paths are relative to.
    pub dir: &'a Path,
}

/// The `POST /v1/messages` request of a step.
pub fn request(input: &RequestInput<'_>) -> HttpRequest {
    let provider = input.provider;
    let endpoint = Endpoint {
        dialect: Dialect::Anthropic,
        base_url: provider.base_url.clone(),
        model: input.model.to_owned(),
    };
    let mut body = input.fields.clone();
    body.insert("model".into(), input.model.into());
    body.insert("stream".into(), true.into());
    let cache = input.caps.cache == CacheMode::Anthropic;
    let prefix_breakpoint = match input.cache_ttl {
        CacheTtl::OneHour => json!({"type": "ephemeral", "ttl": "1h"}),
        CacheTtl::FiveMinutes => json!({"type": "ephemeral"}),
    };
    let mut tools: Vec<Value> = input
        .tools
        .iter()
        .map(|tool| {
            json!({
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.schema,
            })
        })
        .collect();
    if input.system.is_empty() {
        if cache && let Some(last) = tools.last_mut() {
            last["cache_control"] = prefix_breakpoint;
        }
    } else {
        let mut block = json!({"type": "text", "text": input.system});
        if cache {
            block["cache_control"] = prefix_breakpoint;
        }
        body.insert("system".into(), json!([block]));
    }
    if !tools.is_empty() {
        body.insert("tools".into(), tools.into());
    }
    if cache {
        body.insert("cache_control".into(), json!({"type": "ephemeral"}));
    }
    let messages = messages(input.messages, &endpoint, input.dir, input.caps);
    body.insert("messages".into(), messages.into());

    let mut headers = vec![
        ("content-type".to_owned(), "application/json".to_owned()),
        ("anthropic-version".to_owned(), VERSION.to_owned()),
    ];
    if let Some(key) = &provider.api_key {
        let key = key.expose();
        let auth = provider.auth.unwrap_or(Auth::XApiKey);
        if matches!(auth, Auth::XApiKey | Auth::Both) {
            headers.push(("x-api-key".to_owned(), key.to_owned()));
        }
        if matches!(auth, Auth::Bearer | Auth::Both) {
            headers.push(("authorization".to_owned(), format!("Bearer {key}")));
        }
    }
    if input.caps.binding {
        headers.push(("anthropic-beta".to_owned(), BINDING_BETA.to_owned()));
    }
    for (name, value) in &provider.headers {
        headers.retain(|(set, _)| !set.eq_ignore_ascii_case(name));
        headers.push((name.clone(), value.clone()));
    }
    HttpRequest {
        url: format!("{}/v1/messages", provider.base_url.trim_end_matches('/')),
        headers,
        body: Value::Object(body).to_string().into_bytes(),
    }
}

fn messages(messages: &[Message], to: &Endpoint, dir: &Path, caps: &CapabilitySet) -> Vec<Value> {
    let mut out = Vec::new();
    let mut results = Vec::new();
    for message in messages {
        if let Message::ToolResult(result) = message {
            results.push(tool_result(result, dir, caps));
            continue;
        }
        if !results.is_empty() {
            out.push(json!({"role": "user", "content": std::mem::take(&mut results)}));
        }
        match message {
            Message::User(parts) => {
                out.push(json!({"role": "user", "content": user_content(parts, dir, caps)}));
            }
            Message::Assistant(assistant) => {
                let content = match assistant.replay(to) {
                    Replay::Native(native) => native.into_owned(),
                    Replay::Neutral(parts) => Value::Array(neutral(&parts)),
                };
                if content.as_array().is_some_and(|blocks| !blocks.is_empty()) {
                    out.push(json!({"role": "assistant", "content": content}));
                }
            }
            Message::ToolResult(_) => {}
        }
    }
    if !results.is_empty() {
        out.push(json!({"role": "user", "content": results}));
    }
    out
}

fn neutral(parts: &[&NeutralPart]) -> Vec<Value> {
    parts
        .iter()
        .filter_map(|part| match part {
            NeutralPart::Text { text } if !text.is_empty() => Some(text_block(text)),
            NeutralPart::ToolCall {
                call_id,
                name,
                args,
                ..
            } => Some(json!({
                "type": "tool_use",
                "id": anthropic_tool_id(call_id),
                "name": name,
                "input": tool_input(args),
            })),
            NeutralPart::Text { .. } | NeutralPart::Reasoning { .. } => None,
        })
        .collect()
}

/// A call's `input`: its arguments as an object, or the `INVALID_JSON`
/// object for arguments that are not one.
fn tool_input(args: &str) -> Value {
    match parse_arguments(args) {
        Ok(map) => Value::Object(map),
        Err(invalid) => invalid,
    }
}

fn tool_result(result: &ToolResultMessage, dir: &Path, caps: &CapabilitySet) -> Value {
    let mut block = json!({
        "type": "tool_result",
        "tool_use_id": anthropic_tool_id(&result.call_id),
        "content": user_content(&result.content, dir, caps),
    });
    if !result.ok {
        block["is_error"] = true.into();
    }
    block
}

fn user_content(parts: &[StoredPart], dir: &Path, caps: &CapabilitySet) -> Vec<Value> {
    parts
        .iter()
        .map(|part| match part {
            StoredPart::Text { text } => text_block(text),
            StoredPart::Image { media_type, file } => image(media_type, &dir.join(file), caps),
            StoredPart::File {
                name,
                media_type,
                file,
            } => attached_file(name, media_type, &dir.join(file), caps),
        })
        .collect()
}

fn text_block(text: &str) -> Value {
    json!({"type": "text", "text": text})
}

/// An attachment's bytes; a file that cannot be read counts as empty and
/// is logged.
fn read(path: &Path) -> Option<Vec<u8>> {
    match fs::read(path) {
        Ok(bytes) => Some(bytes),
        Err(e) => {
            log::warn(format_args!("cannot read {}: {e}", path.display()));
            None
        }
    }
}

fn image(media_type: &str, path: &Path, caps: &CapabilitySet) -> Value {
    let bytes = read(path);
    if caps.image_input
        && let Some(bytes) = &bytes
    {
        return json!({"type": "image", "source": {
            "type": "base64", "media_type": media_type, "data": base64::encode(bytes)
        }});
    }
    let size = bytes.map_or(0, |b| b.len());
    text_block(&format!(
        "[image attached: {} ({media_type}, {size} bytes); the current model cannot view images]",
        path.display()
    ))
}

fn attached_file(name: &str, media_type: &str, path: &Path, caps: &CapabilitySet) -> Value {
    let bytes = read(path);
    let size = bytes.as_ref().map_or(0, Vec::len);
    if let Some(bytes) = &bytes {
        if media_type == "application/pdf" && caps.pdf_input {
            return json!({"type": "document", "source": {
                "type": "base64", "media_type": media_type, "data": base64::encode(bytes)
            }});
        }
        if size <= INLINE_FILE_BYTES
            && let Ok(text) = std::str::from_utf8(bytes)
        {
            return text_block(&format!(
                "<file name=\"{name}\" path=\"{}\">\n{text}\n</file>",
                path.display()
            ));
        }
    }
    text_block(&format!(
        "[file attached: {} ({media_type}, {size} bytes)]",
        path.display()
    ))
}

/// What a stream event adds to the clients' view of the step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Emit {
    Text(String),
    Reasoning(String),
    /// A text block's full text.
    TextFinal(String),
    /// A thinking block's full text.
    ReasoningFinal(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Text,
    Thinking,
    Redacted,
    ToolUse,
    /// A block type this build does not read; stored as it started.
    Other,
}

#[derive(Debug, Clone)]
struct Block {
    index: u64,
    /// The `content_block` of `content_block_start`.
    start: Value,
    kind: Kind,
    text: String,
    signature: String,
    /// `partial_json` fragments of a `tool_use` block.
    json: String,
    stopped: bool,
}

/// The decoder of one step's stream. It is complete at `message_stop`.
#[derive(Debug, Clone, Default)]
pub struct Stream {
    blocks: Vec<Block>,
    /// Each field as the last `message_start` or `message_delta` carrying
    /// it set it.
    usage: Map<String, Value>,
    stop_reason: Option<String>,
    stop_details: Option<Value>,
    done: bool,
}

impl Stream {
    /// Reads one event's data; what it shows clients goes to `out`.
    pub fn event(&mut self, data: &str, out: &mut Vec<Emit>) -> Result<(), Failure> {
        let event: Value = serde_json::from_str(data)
            .map_err(|_| Failure::network("the stream sent an event that is not JSON"))?;
        match event
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default()
        {
            "message_start" => {
                if let Some(usage) = event.pointer("/message/usage") {
                    self.add_usage(usage);
                }
            }
            "content_block_start" => self.start_block(&event, out),
            "content_block_delta" => self.delta(&event, out),
            "content_block_stop" => {
                if let Some(block) = self.block(&event) {
                    block.stopped = true;
                    if !block.text.is_empty() {
                        match block.kind {
                            Kind::Text => out.push(Emit::TextFinal(block.text.clone())),
                            Kind::Thinking => out.push(Emit::ReasoningFinal(block.text.clone())),
                            _ => {}
                        }
                    }
                }
            }
            "message_delta" => {
                if let Some(reason) = event.pointer("/delta/stop_reason").and_then(Value::as_str) {
                    self.stop_reason = Some(reason.to_owned());
                }
                if let Some(details) = event
                    .pointer("/delta/stop_details")
                    .filter(|d| !d.is_null())
                {
                    self.stop_details = Some(details.clone());
                }
                if let Some(usage) = event.get("usage") {
                    self.add_usage(usage);
                }
            }
            "message_stop" => self.done = true,
            "error" => return Err(Failure::from_error_body(&event)),
            _ => {}
        }
        Ok(())
    }

    pub fn is_done(&self) -> bool {
        self.done
    }

    /// The text of the step's text blocks so far, in order.
    pub fn text(&self) -> String {
        self.joined(Kind::Text)
    }

    /// The text of the step's thinking blocks so far, in order.
    pub fn reasoning(&self) -> String {
        self.joined(Kind::Thinking)
    }

    fn joined(&self, kind: Kind) -> String {
        self.blocks
            .iter()
            .filter(|b| b.kind == kind)
            .map(|b| b.text.as_str())
            .collect()
    }

    fn add_usage(&mut self, usage: &Value) {
        if let Some(fields) = usage.as_object() {
            for (name, value) in fields.iter().filter(|(_, v)| !v.is_null()) {
                self.usage.insert(name.clone(), value.clone());
            }
        }
    }

    fn block(&mut self, event: &Value) -> Option<&mut Block> {
        let index = event.get("index").and_then(Value::as_u64)?;
        self.blocks.iter_mut().find(|b| b.index == index)
    }

    fn start_block(&mut self, event: &Value, out: &mut Vec<Emit>) {
        let (Some(index), Some(start)) = (
            event.get("index").and_then(Value::as_u64),
            event.get("content_block").filter(|b| b.is_object()),
        ) else {
            return;
        };
        let field = |name: &str| {
            start
                .get(name)
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned()
        };
        let (kind, text) = match start.get("type").and_then(Value::as_str) {
            Some("text") => (Kind::Text, field("text")),
            Some("thinking") => (Kind::Thinking, field("thinking")),
            Some("redacted_thinking") => (Kind::Redacted, String::new()),
            Some("tool_use") => (Kind::ToolUse, String::new()),
            _ => (Kind::Other, String::new()),
        };
        if !text.is_empty() {
            match kind {
                Kind::Text => out.push(Emit::Text(text.clone())),
                Kind::Thinking => out.push(Emit::Reasoning(text.clone())),
                _ => {}
            }
        }
        self.blocks.retain(|b| b.index != index);
        self.blocks.push(Block {
            index,
            signature: field("signature"),
            start: start.clone(),
            kind,
            text,
            json: String::new(),
            stopped: false,
        });
    }

    fn delta(&mut self, event: &Value, out: &mut Vec<Emit>) {
        let Some(delta) = event.get("delta") else {
            return;
        };
        let Some(block) = self.block(event) else {
            return;
        };
        let field = |name: &str| delta.get(name).and_then(Value::as_str).unwrap_or_default();
        match delta.get("type").and_then(Value::as_str) {
            Some("text_delta") => {
                let text = field("text");
                block.text.push_str(text);
                if !text.is_empty() {
                    out.push(Emit::Text(text.to_owned()));
                }
            }
            Some("thinking_delta") => {
                let text = field("thinking");
                block.text.push_str(text);
                if !text.is_empty() {
                    out.push(Emit::Reasoning(text.to_owned()));
                }
            }
            Some("signature_delta") => block.signature.push_str(field("signature")),
            Some("input_json_delta") => block.json.push_str(field("partial_json")),
            _ => {}
        }
    }

    /// The step's output once the stream is complete. At a Length stop, a
    /// tool call that did not finish, or whose arguments are not a JSON
    /// object, is left out.
    pub fn finish(&self) -> StepOutput {
        let mut stop = self.stop();
        let mut parts = Vec::new();
        let mut native = Vec::new();
        for block in &self.blocks {
            let mut value = block.start.clone();
            match block.kind {
                Kind::Text => {
                    value["text"] = block.text.clone().into();
                    parts.push(NeutralPart::Text {
                        text: block.text.clone(),
                    });
                }
                Kind::Thinking => {
                    if !block.text.is_empty() || value.get("thinking").is_some() {
                        value["thinking"] = block.text.clone().into();
                    }
                    if !block.signature.is_empty() || value.get("signature").is_some() {
                        value["signature"] = block.signature.clone().into();
                    }
                    parts.push(NeutralPart::Reasoning {
                        dialect: Dialect::Anthropic,
                        summary: Some(block.text.clone()),
                        data: value.clone(),
                    });
                }
                Kind::Redacted => parts.push(NeutralPart::Reasoning {
                    dialect: Dialect::Anthropic,
                    summary: None,
                    data: value.clone(),
                }),
                Kind::ToolUse => {
                    let parsed = parse_arguments(&block.json);
                    if let StepStop::Length { cut_call } = &mut stop
                        && (!block.stopped || parsed.is_err())
                    {
                        *cut_call = true;
                        continue;
                    }
                    value["input"] = match parsed {
                        Ok(map) => Value::Object(map),
                        Err(invalid) => invalid,
                    };
                    let id =
                        |name: &str| value.get(name).and_then(Value::as_str).unwrap_or_default();
                    parts.push(NeutralPart::ToolCall {
                        call_id: id("id").to_owned(),
                        name: id("name").to_owned(),
                        args: block.json.clone(),
                        extras: None,
                    });
                }
                Kind::Other => {}
            }
            native.push(value);
        }
        StepOutput {
            parts,
            native: Native {
                dialect: Dialect::Anthropic,
                json: Value::Array(native),
            },
            stop,
            usage: (!self.usage.is_empty())
                .then(|| normalize_usage(Dialect::Anthropic, &Value::Object(self.usage.clone()))),
        }
    }

    fn stop(&self) -> StepStop {
        match self.stop_reason.as_deref() {
            Some("tool_use") => StepStop::ToolUse,
            Some("max_tokens" | "model_context_window_exceeded") => {
                StepStop::Length { cut_call: false }
            }
            Some("refusal") => StepStop::Refusal {
                message: refusal(self.stop_details.as_ref()),
            },
            _ => StepStop::End,
        }
    }
}

fn refusal(details: Option<&Value>) -> String {
    let field = |name: &str| {
        details
            .and_then(|d| d.get(name))
            .and_then(Value::as_str)
            .filter(|v| !v.is_empty())
    };
    let mut message = match field("category") {
        Some(category) => format!("the model refused the request (category {category})"),
        None => "the model refused the request".to_owned(),
    };
    if let Some(explanation) = field("explanation") {
        message.push_str(": ");
        message.push_str(explanation);
    }
    message
}

#[cfg(test)]
mod tests;
