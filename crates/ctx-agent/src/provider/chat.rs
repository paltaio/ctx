//! The Chat Completions dialect: the request a step sends and the
//! decoder of its chunk stream.

use std::borrow::Cow;
use std::fmt;

use serde::Serialize;
use serde::ser::{SerializeMap, SerializeSeq, Serializer};
use serde_json::{Map, Value, json};

use super::attachment::{Attachments, Rendered};
use super::body::{self, Array, DataUrl, EPHEMERAL, Ephemeral, Pieces, Prefixed, With};
use super::codec::{bearer_request, content_filter_stop, refusal_stop, tool_choice};
use super::http::HttpRequest;
use super::message::{
    AssistantMessage, Emit, Endpoint, Part, Replay, RequestInput, ResultIds, Sent, StepId,
    StepOutput, StepStop, ToolDef, flagless, parse_arguments, wire_tool_id,
};
use super::response::Outcome;
use super::retry::{Failure, FailureKind};
use super::tokens::normalize_usage;
use crate::base64;
use crate::protocol::{CacheMode, Dialect, ReasoningEcho, RetryReason, SystemRole};
use crate::store::{Native, NeutralPart, StoredPart};

/// The reasoning fields a Chat message may carry.
const REASONING_FIELDS: [&str; 3] = ["reasoning_content", "reasoning", "reasoning_details"];
/// Keys of a tool call fragment that are read; every other key is kept
/// with the call.
const CALL_KEYS: [&str; 4] = ["index", "id", "type", "function"];

/// The `POST /chat/completions` request of a step. Body keys go out in a
/// fixed order.
pub fn request(input: &RequestInput<'_>) -> HttpRequest {
    let endpoint = input.endpoint();
    let attachments = Attachments::new(input.messages, input.dir, input.caps, Dialect::Chat);
    let body = body::to_vec(&Body {
        input,
        conversation: Conversation {
            input,
            to: &endpoint,
            ids: ResultIds::new(input.messages, &endpoint),
            attachments: &attachments,
        },
        tools: (!input.tools.is_empty()).then(|| tools(input.tools)),
    });
    #[cfg(test)]
    super::oracle::check(input, &body);
    bearer_request(input.provider, "/chat/completions", body)
}

struct Body<'a> {
    input: &'a RequestInput<'a>,
    conversation: Conversation<'a>,
    tools: Option<Vec<Value>>,
}

impl Serialize for Body<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let input = self.input;
        let mut body = serializer.serialize_map(None)?;
        body.serialize_entry("model", input.model)?;
        body.serialize_entry("messages", &self.conversation)?;
        if let Some(tools) = &self.tools {
            body.serialize_entry("tools", tools)?;
            body.serialize_entry("tool_choice", tool_choice(input.tool_choice))?;
        }
        body.serialize_entry("stream", &true)?;
        if input.caps.stream_usage {
            body.serialize_entry("stream_options", &json!({"include_usage": true}))?;
        }
        for name in ["max_tokens", "max_completion_tokens", "reasoning_effort"] {
            if let Some(value) = input.fields.get(name) {
                body.serialize_entry(name, value)?;
            }
        }
        if input.caps.cache == CacheMode::OpenaiKey {
            body.serialize_entry("prompt_cache_key", input.session)?;
        }
        body.end()
    }
}

/// The `tools` array of a request offering `tools`.
pub(super) fn tools(tools: &[ToolDef]) -> Vec<Value> {
    tools
        .iter()
        .map(|tool| {
            json!({"type": "function", "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.schema,
            }})
        })
        .collect()
}

/// The system message, then the conversation as Chat messages. Tool
/// results follow their assistant message as `tool` messages; the parts of
/// a run of results that a `tool` message cannot carry go into one user
/// message after the run. With cache control, the last content part of
/// the last message carries a cache breakpoint, its string content made a
/// part array first.
struct Conversation<'a> {
    input: &'a RequestInput<'a>,
    to: &'a Endpoint,
    ids: ResultIds<'a>,
    attachments: &'a Attachments<'a>,
}

/// A message of the `messages` array.
#[derive(Serialize)]
struct Entry<C> {
    content: C,
    role: &'static str,
}

#[derive(Serialize)]
struct ToolMessage<'a, C> {
    content: C,
    role: &'static str,
    tool_call_id: Cow<'a, str>,
}

impl Serialize for Conversation<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let input = self.input;
        let caps = input.caps;
        let cache_control = caps.cache == CacheMode::ChatCacheControl;
        let mut out = serializer.serialize_seq(None)?;
        if !input.system.is_empty() {
            let role = match caps.system_role {
                SystemRole::System => "system",
                SystemRole::Developer => "developer",
            };
            if cache_control {
                let part = TextPart::new(true, "", input.system);
                out.serialize_element(&Entry {
                    content: [part],
                    role,
                })?;
            } else {
                out.serialize_element(&Entry {
                    content: input.system,
                    role,
                })?;
            }
        }
        let attachments = self.attachments;
        let mut moved: Vec<&StoredPart> = Vec::new();
        let mut rest = input.messages.iter().peekable();
        while let Some(message) = rest.next() {
            if !matches!(message, Sent::ToolResult(..)) && !moved.is_empty() {
                out.serialize_element(&Moved {
                    parts: &moved,
                    mark: false,
                    attachments,
                })?;
                moved.clear();
            }
            let last = cache_control && rest.peek().is_none();
            match message {
                Sent::ToolResult(result, content) => {
                    let parts = flagless(result.ok, content);
                    moved.extend(parts.clone().filter_map(|part| match part {
                        Part::Attachment(part) => Some(part),
                        Part::Text { .. } => None,
                    }));
                    let texts = Texts(parts);
                    let tool_call_id = self.ids.of(&result.call_id);
                    if last && moved.is_empty() {
                        out.serialize_element(&ToolMessage {
                            content: [TextPart::joined(true, texts)],
                            role: "tool",
                            tool_call_id,
                        })?;
                    } else {
                        out.serialize_element(&ToolMessage {
                            content: texts,
                            role: "tool",
                            tool_call_id,
                        })?;
                    }
                }
                Sent::User(parts) => out.serialize_element(&Entry {
                    content: UserContent {
                        parts,
                        mark: last,
                        attachments,
                    },
                    role: "user",
                })?,
                Sent::Assistant(assistant) => {
                    out.serialize_element(&self.assistant(assistant, last))?;
                }
            }
        }
        if !moved.is_empty() {
            out.serialize_element(&Moved {
                parts: &moved,
                mark: cache_control,
                attachments,
            })?;
        }
        out.end()
    }
}

/// The text parts of a tool result joined with newlines, as one string.
struct Texts<I>(I);

impl<'a, I: Iterator<Item = Part<'a>> + Clone> Serialize for Texts<I> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        Pieces(|f: &mut fmt::Formatter<'_>| {
            let mut texts = self.0.clone().filter_map(|part| match part {
                Part::Text { prefix, text } => Some((prefix, text)),
                Part::Attachment(_) => None,
            });
            if let Some((prefix, text)) = texts.next() {
                f.write_str(prefix)?;
                f.write_str(text)?;
            }
            for (prefix, text) in texts {
                f.write_str("\n")?;
                f.write_str(prefix)?;
                f.write_str(text)?;
            }
            Ok(())
        })
        .serialize(serializer)
    }
}

/// The user message of the parts a run of tool results moved out.
struct Moved<'a> {
    parts: &'a [&'a StoredPart],
    /// The last part carries a cache breakpoint.
    mark: bool,
    attachments: &'a Attachments<'a>,
}

impl Serialize for Moved<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let count = self.parts.len();
        let content = Array(|| {
            self.parts
                .iter()
                .enumerate()
                .map(move |(at, part)| ContentPart {
                    part: Part::of(part),
                    mark: self.mark && at + 1 == count,
                    attachments: self.attachments,
                })
        });
        Entry {
            content,
            role: "user",
        }
        .serialize(serializer)
    }
}

/// A user message's content: a string for a single text part, else a part
/// array.
struct UserContent<'a> {
    parts: &'a [StoredPart],
    /// The last part carries a cache breakpoint.
    mark: bool,
    attachments: &'a Attachments<'a>,
}

impl Serialize for UserContent<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if let ([StoredPart::Text { text }], false) = (self.parts, self.mark) {
            return serializer.serialize_str(text);
        }
        let count = self.parts.len();
        Array(|| {
            self.parts
                .iter()
                .enumerate()
                .map(move |(at, part)| ContentPart {
                    part: Part::of(part),
                    mark: self.mark && at + 1 == count,
                    attachments: self.attachments,
                })
        })
        .serialize(serializer)
    }
}

#[derive(Serialize)]
struct TextPart<T> {
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_control: Option<Ephemeral>,
    text: T,
    r#type: &'static str,
}

impl<'a> TextPart<Prefixed<'a>> {
    fn new(mark: bool, prefix: &'static str, text: &'a str) -> Self {
        TextPart::joined(mark, Prefixed { prefix, text })
    }
}

impl<T> TextPart<T> {
    fn joined(mark: bool, text: T) -> Self {
        Self {
            cache_control: mark.then_some(EPHEMERAL),
            text,
            r#type: "text",
        }
    }
}

#[derive(Serialize)]
struct ImagePart<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_control: Option<Ephemeral>,
    image_url: ImageUrl<'a>,
    r#type: &'static str,
}

#[derive(Serialize)]
struct ImageUrl<'a> {
    url: DataUrl<'a>,
}

/// A content part; an attachment is read when the part is written. Chat
/// has no PDF block: a file is always text.
struct ContentPart<'a> {
    part: Part<'a>,
    /// The part carries a cache breakpoint.
    mark: bool,
    attachments: &'a Attachments<'a>,
}

impl Serialize for ContentPart<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let cache_control = self.mark.then_some(EPHEMERAL);
        match self.part {
            Part::Text { prefix, text } => {
                TextPart::new(self.mark, prefix, text).serialize(serializer)
            }
            Part::Attachment(StoredPart::Image { media_type, file }) => {
                match self.attachments.image(media_type, file) {
                    Rendered::Native(bytes) => {
                        let data = base64::encode(&bytes);
                        drop(bytes);
                        ImagePart {
                            cache_control,
                            image_url: ImageUrl {
                                url: DataUrl {
                                    media_type,
                                    base64: &data,
                                },
                            },
                            r#type: "image_url",
                        }
                        .serialize(serializer)
                    }
                    Rendered::Text(text) => {
                        TextPart::new(self.mark, "", &text).serialize(serializer)
                    }
                }
            }
            Part::Attachment(StoredPart::File {
                name,
                media_type,
                file,
            }) => {
                let text = self.attachments.file_text(name, media_type, file);
                TextPart::new(self.mark, "", &text).serialize(serializer)
            }
            Part::Attachment(StoredPart::Text { text }) => {
                TextPart::new(self.mark, "", text).serialize(serializer)
            }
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

impl<'a> Conversation<'a> {
    /// An assistant message: its native message with only the echoed
    /// reasoning field kept, or its text and tool calls. A model that
    /// requires the echoed field gets it empty when the message has none.
    /// `mark`: its content carries a cache breakpoint.
    fn assistant(&self, message: &'a AssistantMessage, mark: bool) -> AssistantView<'a> {
        let caps = self.input.caps;
        let echo = echo_field(caps.reasoning_echo);
        let required = echo.filter(|_| caps.reasoning_required);
        match message.replay(self.to, false) {
            Replay::Native { json, .. } => match json.as_object() {
                Some(fields) => AssistantView::Native {
                    fields,
                    echo,
                    empty: required.filter(|name| !fields.contains_key(*name)),
                    mark,
                },
                None => AssistantView::Other(json),
            },
            Replay::Neutral(parts) => AssistantView::Neutral {
                parts,
                empty: required,
                mark,
            },
        }
    }
}

/// An assistant message as it is written.
enum AssistantView<'a> {
    /// A native message: its fields without the reasoning fields other
    /// than `echo`, with `empty` added as an empty field.
    Native {
        fields: &'a Map<String, Value>,
        echo: Option<&'static str>,
        empty: Option<&'static str>,
        mark: bool,
    },
    /// A native message that is not an object, as stored.
    Other(&'a Value),
    Neutral {
        parts: &'a [NeutralPart],
        empty: Option<&'static str>,
        mark: bool,
    },
}

impl Serialize for AssistantView<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match *self {
            Self::Native {
                fields,
                echo,
                empty,
                mark,
            } => {
                let mut message = serializer.serialize_map(None)?;
                let mut empty = empty;
                for (name, value) in fields {
                    if REASONING_FIELDS.contains(&name.as_str()) && echo != Some(name.as_str()) {
                        continue;
                    }
                    if let Some(field) = empty.filter(|field| *field < name.as_str()) {
                        message.serialize_entry(field, &EmptyEcho(field))?;
                        empty = None;
                    }
                    if mark && name == "content" {
                        message.serialize_entry(name, &MarkedContent(value))?;
                    } else {
                        message.serialize_entry(name, value)?;
                    }
                }
                if let Some(field) = empty {
                    message.serialize_entry(field, &EmptyEcho(field))?;
                }
                message.end()
            }
            Self::Other(value) => value.serialize(serializer),
            Self::Neutral { parts, empty, mark } => {
                let has_text = parts
                    .iter()
                    .any(|part| matches!(part, NeutralPart::Text { text } if !text.is_empty()));
                let text = Pieces(|f: &mut fmt::Formatter<'_>| {
                    for part in parts {
                        if let NeutralPart::Text { text } = part {
                            f.write_str(text)?;
                        }
                    }
                    Ok(())
                });
                let mut message = serializer.serialize_map(None)?;
                match (has_text, mark) {
                    (false, _) => message.serialize_entry("content", &())?,
                    (true, false) => message.serialize_entry("content", &text)?,
                    (true, true) => {
                        message.serialize_entry("content", &[TextPart::joined(true, text)])?;
                    }
                }
                if let Some(field) = empty {
                    message.serialize_entry(field, &EmptyEcho(field))?;
                }
                message.serialize_entry("role", "assistant")?;
                let calls = parts.iter().filter_map(|part| match part {
                    NeutralPart::ToolCall {
                        call_id,
                        name,
                        args,
                        ..
                    } => Some(ToolCall {
                        function: Function {
                            arguments: args,
                            name,
                        },
                        id: wire_tool_id(call_id),
                        r#type: "function",
                    }),
                    NeutralPart::Text { .. } | NeutralPart::Reasoning { .. } => None,
                });
                if calls.clone().next().is_some() {
                    message.serialize_entry("tool_calls", &Array(|| calls.clone()))?;
                }
                message.end()
            }
        }
    }
}

#[derive(Serialize)]
struct ToolCall<'a> {
    function: Function<'a>,
    id: Cow<'a, str>,
    r#type: &'static str,
}

#[derive(Serialize)]
struct Function<'a> {
    arguments: &'a str,
    name: &'a str,
}

/// An object of a cache breakpoint alone.
#[derive(Serialize)]
struct Breakpoint {
    cache_control: Ephemeral,
}

/// The empty value of a required reasoning field.
struct EmptyEcho(&'static str);

impl Serialize for EmptyEcho {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if self.0 == "reasoning_details" {
            serializer.collect_seq(std::iter::empty::<()>())
        } else {
            serializer.serialize_str("")
        }
    }
}

/// A native message's content with a cache breakpoint on its last part:
/// string content becomes one text part, and the last part of an array
/// gets the breakpoint.
struct MarkedContent<'a>(&'a Value);

impl Serialize for MarkedContent<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self.0 {
            Value::String(text) => [TextPart::new(true, "", text)].serialize(serializer),
            Value::Array(parts) => {
                let Some((last, before)) = parts.split_last() else {
                    return self.0.serialize(serializer);
                };
                let mut out = serializer.serialize_seq(None)?;
                for part in before {
                    out.serialize_element(part)?;
                }
                match last {
                    Value::Object(map) => out.serialize_element(&With {
                        map,
                        key: "cache_control",
                        value: EPHEMERAL,
                    })?,
                    Value::Null => out.serialize_element(&Breakpoint {
                        cache_control: EPHEMERAL,
                    })?,
                    other => out.serialize_element(other)?,
                }
                out.end()
            }
            other => other.serialize(serializer),
        }
    }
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
    /// Names the calls the server sent without an id.
    step: StepId,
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
    /// The decoder of an attempt of step `step`.
    pub fn new(step: StepId) -> Self {
        Self {
            step,
            ..Self::default()
        }
    }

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
                call.id = self.step.call_id(k + 1);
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
                "content_filter" => content_filter_stop(),
                "error" => StepStop::Error {
                    message: "the provider ended the output with an error".to_owned(),
                },
                other => StepStop::Error {
                    message: format!("the provider ended the output with finish_reason {other}"),
                },
            }
        } else {
            refusal_stop(&self.refusal)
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
