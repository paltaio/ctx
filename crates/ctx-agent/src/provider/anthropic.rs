//! The Anthropic Messages dialect: the request a step sends and the
//! decoder of its event stream.

use std::borrow::Cow;

use serde::Serialize;
use serde::ser::{SerializeSeq, Serializer};
use serde_json::{Map, Value, json};

use super::attachment::Attachments;
use super::body::{self, Array, Attachment, Prefixed, With};
use super::http::HttpRequest;
use super::message::{
    Emit, Endpoint, Messages, Part, Replay, RequestInput, ResultIds, Sent, StepOutput, StepStop,
    ToolChoice, ToolDef, is_thinking, parse_arguments, wire_tool_id,
};
use super::retry::Failure;
use super::tokens::normalize_usage;
use crate::config::CacheTtl;
use crate::protocol::{Auth, CacheMode, Dialect};
use crate::store::{Native, NeutralPart, StoredPart};

const VERSION: &str = "2023-06-01";
/// Sent on every request to a model whose thinking blocks are bound to
/// the unchanged prefix.
const BINDING_BETA: &str = "thinking-binding-controls-2026-08-01";

/// The `POST /v1/messages` request of a step.
pub fn request(input: &RequestInput<'_>) -> HttpRequest {
    let provider = input.provider;
    let endpoint = input.endpoint();
    let mut fields = input.fields.clone();
    fields.insert("model".into(), input.model.into());
    fields.insert("stream".into(), true.into());
    let cache = input.caps.cache == CacheMode::Anthropic;
    let prefix_breakpoint = match input.cache_ttl {
        CacheTtl::OneHour => json!({"type": "ephemeral", "ttl": "1h"}),
        CacheTtl::FiveMinutes => json!({"type": "ephemeral"}),
    };
    let mut tools = tools(input.tools);
    if input.system.is_empty() {
        if cache && let Some(last) = tools.last_mut() {
            last["cache_control"] = prefix_breakpoint;
        }
    } else {
        let mut block = json!({"type": "text", "text": input.system});
        if cache {
            block["cache_control"] = prefix_breakpoint;
        }
        fields.insert("system".into(), json!([block]));
    }
    if !tools.is_empty() {
        fields.insert("tools".into(), tools.into());
        if input.tool_choice == ToolChoice::None {
            fields.insert("tool_choice".into(), json!({"type": "none"}));
        }
    }
    if cache {
        fields.insert("cache_control".into(), json!({"type": "ephemeral"}));
    }
    let attachments = Attachments::new(input.messages, input.dir, input.caps, Dialect::Anthropic);
    let conversation = Conversation {
        messages: input.messages,
        to: &endpoint,
        binding: input.caps.binding,
        ids: ResultIds::new(input.messages, &endpoint),
        attachments: &attachments,
    };
    let body = body::to_vec(&With {
        map: &fields,
        key: "messages",
        value: conversation,
    });
    #[cfg(test)]
    super::oracle::check(input, &body);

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
        body,
    }
}

/// The `tools` array of a request offering `tools`.
pub(super) fn tools(tools: &[ToolDef]) -> Vec<Value> {
    tools
        .iter()
        .map(|tool| {
            json!({
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.schema,
            })
        })
        .collect()
}

/// The `messages` array: a run of tool results goes out as one user
/// message, and an assistant message with no block is left out.
struct Conversation<'a> {
    messages: Messages<'a>,
    to: &'a Endpoint,
    binding: bool,
    ids: ResultIds<'a>,
    attachments: &'a Attachments<'a>,
}

/// A message of the `messages` array.
#[derive(Serialize)]
struct Entry<C> {
    content: C,
    role: &'static str,
}

impl Serialize for Conversation<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut out = serializer.serialize_seq(None)?;
        let mut rest = self.messages.iter();
        let mut results = None;
        loop {
            let at = rest.clone();
            let Some(message) = rest.next() else {
                break;
            };
            if let Sent::ToolResult(..) = message {
                results.get_or_insert((at, 0)).1 += 1;
                continue;
            }
            if let Some((from, count)) = results.take() {
                out.serialize_element(&self.results(from, count))?;
            }
            match message {
                Sent::User(parts) => out.serialize_element(&Entry {
                    content: self.content(parts),
                    role: "user",
                })?,
                Sent::Assistant(assistant) => {
                    if let Some(content) =
                        assistant_content(assistant.replay(self.to, self.binding))
                    {
                        out.serialize_element(&Entry {
                            content,
                            role: "assistant",
                        })?;
                    }
                }
                Sent::ToolResult(..) => {}
            }
        }
        if let Some((from, count)) = results {
            out.serialize_element(&self.results(from, count))?;
        }
        out.end()
    }
}

impl<'a> Conversation<'a> {
    /// The user message of the `count` tool results that `from` yields
    /// first.
    fn results(
        &self,
        from: impl Iterator<Item = Sent<'a>> + Clone,
        count: usize,
    ) -> Entry<impl Serialize> {
        let blocks = Array(move || {
            from.clone()
                .take(count)
                .filter_map(|message| match message {
                    Sent::ToolResult(result, content) => Some(ToolResult {
                        content: self.content(content),
                        is_error: (!result.ok).then_some(true),
                        tool_use_id: self.ids.of(&result.call_id),
                        r#type: "tool_result",
                    }),
                    Sent::User(_) | Sent::Assistant(_) => None,
                })
        });
        Entry {
            content: blocks,
            role: "user",
        }
    }

    /// A user message's or tool result's content blocks.
    fn content(&self, parts: &'a [StoredPart]) -> impl Serialize {
        let attachments = self.attachments;
        Array(move || {
            parts.iter().map(move |part| ContentBlock {
                part: Part::of(part),
                attachments,
            })
        })
    }
}

#[derive(Serialize)]
struct ToolResult<'a, C> {
    content: C,
    #[serde(skip_serializing_if = "Option::is_none")]
    is_error: Option<bool>,
    tool_use_id: Cow<'a, str>,
    r#type: &'static str,
}

/// An assistant message's content: `None` when it has no block.
fn assistant_content(replay: Replay<'_>) -> Option<AssistantContent<'_>> {
    match replay {
        Replay::Native { json, thinking } => {
            let blocks = json.as_array()?;
            blocks
                .iter()
                .any(|block| thinking || !is_thinking(block))
                .then_some(AssistantContent::Native { blocks, thinking })
        }
        Replay::Neutral(parts) => parts
            .iter()
            .any(|part| neutral_block(part).is_some())
            .then_some(AssistantContent::Neutral(parts)),
    }
}

enum AssistantContent<'a> {
    Native { blocks: &'a [Value], thinking: bool },
    Neutral(&'a [NeutralPart]),
}

impl Serialize for AssistantContent<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match *self {
            Self::Native {
                blocks,
                thinking: true,
            } => blocks.serialize(serializer),
            Self::Native {
                blocks,
                thinking: false,
            } => serializer.collect_seq(blocks.iter().filter(|block| !is_thinking(block))),
            Self::Neutral(parts) => serializer.collect_seq(parts.iter().filter_map(neutral_block)),
        }
    }
}

/// A neutral part's block: text that is not empty, or a tool call.
fn neutral_block(part: &NeutralPart) -> Option<NeutralBlock<'_>> {
    match part {
        NeutralPart::Text { text } if !text.is_empty() => Some(NeutralBlock::Text(text)),
        NeutralPart::ToolCall {
            call_id,
            name,
            args,
            ..
        } => Some(NeutralBlock::ToolUse {
            call_id,
            name,
            args,
        }),
        NeutralPart::Text { .. } | NeutralPart::Reasoning { .. } => None,
    }
}

enum NeutralBlock<'a> {
    Text(&'a str),
    ToolUse {
        call_id: &'a str,
        name: &'a str,
        args: &'a str,
    },
}

impl Serialize for NeutralBlock<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match *self {
            Self::Text(text) => TextBlock::new("", text).serialize(serializer),
            Self::ToolUse {
                call_id,
                name,
                args,
            } => ToolUse {
                id: wire_tool_id(call_id),
                input: ToolInput(args),
                name,
                r#type: "tool_use",
            }
            .serialize(serializer),
        }
    }
}

#[derive(Serialize)]
struct ToolUse<'a> {
    id: Cow<'a, str>,
    input: ToolInput<'a>,
    name: &'a str,
    r#type: &'static str,
}

/// A call's `input`: its arguments as an object, or the `INVALID_JSON`
/// object for arguments that are not one.
struct ToolInput<'a>(&'a str);

impl Serialize for ToolInput<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match parse_arguments(self.0) {
            Ok(map) => map.serialize(serializer),
            Err(invalid) => invalid.serialize(serializer),
        }
    }
}

#[derive(Serialize)]
struct TextBlock<'a> {
    text: Prefixed<'a>,
    r#type: &'static str,
}

impl<'a> TextBlock<'a> {
    fn new(prefix: &'static str, text: &'a str) -> Self {
        Self {
            text: Prefixed { prefix, text },
            r#type: "text",
        }
    }
}

/// A content block of a user message or tool result; an attachment is
/// read when the block is written.
struct ContentBlock<'a> {
    part: Part<'a>,
    attachments: &'a Attachments<'a>,
}

impl Serialize for ContentBlock<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let part = match self.part {
            Part::Text { prefix, text } => {
                return TextBlock::new(prefix, text).serialize(serializer);
            }
            Part::Attachment(part) => part,
        };
        match Attachment::of(part, self.attachments) {
            Attachment::Image { media_type, data } => {
                Base64Block::new("image", media_type, &data).serialize(serializer)
            }
            Attachment::File {
                media_type, data, ..
            } => Base64Block::new("document", media_type, &data).serialize(serializer),
            Attachment::Text(text) => TextBlock::new("", &text).serialize(serializer),
        }
    }
}

/// An image or document block with its bytes inline.
#[derive(Serialize)]
struct Base64Block<'a> {
    source: Source<'a>,
    r#type: &'a str,
}

#[derive(Serialize)]
struct Source<'a> {
    data: &'a str,
    media_type: &'a str,
    r#type: &'static str,
}

impl<'a> Base64Block<'a> {
    fn new(kind: &'a str, media_type: &'a str, data: &'a str) -> Self {
        Self {
            source: Source {
                data,
                media_type,
                r#type: "base64",
            },
            r#type: kind,
        }
    }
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
