//! The reference request bodies, each built as a tree of
//! `serde_json::Value`s from owned messages. Tests check the codecs'
//! bodies against them byte for byte.

use std::borrow::Cow;

use serde_json::Value;

use super::message::{AssistantMessage, Endpoint, Message, ToolResultMessage};
use super::{RequestInput, Sent};
use crate::protocol::Dialect;
use crate::store::StoredPart;

/// Asserts that `body` is the body the reference encoder builds for
/// `input`.
pub(crate) fn check(input: &RequestInput<'_>, body: &[u8]) {
    let expected = self::body(input, &owned(input));
    assert_eq!(
        String::from_utf8_lossy(body),
        String::from_utf8_lossy(&expected),
        "the body differs from the reference encoder's"
    );
}

/// The body the reference encoder builds for `input` sending `messages`.
pub(crate) fn body(input: &RequestInput<'_>, messages: &[Message]) -> Vec<u8> {
    match input.provider.dialect {
        Dialect::Anthropic => anthropic::body(input, messages),
        Dialect::Responses => responses::body(input, messages),
        Dialect::Chat => chat::body(input, messages),
    }
}

/// The messages `input` sends, as owned messages.
fn owned(input: &RequestInput<'_>) -> Vec<Message> {
    input
        .messages
        .iter()
        .map(|message| match message {
            Sent::User(parts) => Message::User(parts.to_vec()),
            Sent::Assistant(assistant) => Message::Assistant(assistant.clone()),
            Sent::ToolResult(result, content) => Message::ToolResult(ToolResultMessage {
                content: content.to_vec(),
                ..result.clone()
            }),
        })
        .collect()
}

/// How an assistant message is sent back to a provider.
#[derive(Debug, Clone, PartialEq)]
enum Replay<'a> {
    Native(Cow<'a, Value>),
    Neutral(Vec<&'a crate::store::NeutralPart>),
}

fn replay<'a>(message: &'a AssistantMessage, to: &Endpoint, binding: bool) -> Replay<'a> {
    use crate::store::NeutralPart;
    if !message.replays_native(to) {
        let parts = message
            .parts
            .iter()
            .filter(|part| !matches!(part, NeutralPart::Reasoning { .. }))
            .collect();
        return Replay::Neutral(parts);
    }
    let native = &message.native.json;
    if message.drop_thinking
        && binding
        && to.dialect == Dialect::Anthropic
        && let Some(blocks) = native.as_array()
    {
        let kept = blocks
            .iter()
            .filter(|block| {
                !matches!(
                    block.get("type").and_then(Value::as_str),
                    Some("thinking" | "redacted_thinking")
                )
            })
            .cloned()
            .collect();
        return Replay::Native(Cow::Owned(Value::Array(kept)));
    }
    Replay::Native(Cow::Borrowed(native))
}

fn flagless_content(result: &ToolResultMessage) -> Cow<'_, [StoredPart]> {
    if result.ok {
        return Cow::Borrowed(&result.content);
    }
    let mut content = result.content.clone();
    match content.iter_mut().find_map(|part| match part {
        StoredPart::Text { text } => Some(text),
        _ => None,
    }) {
        Some(text) => text.insert_str(0, "Error: "),
        None => content.insert(
            0,
            StoredPart::Text {
                text: "Error: ".to_owned(),
            },
        ),
    }
    Cow::Owned(content)
}

/// A JSON object with its keys in the given order.
fn object(fields: &[(&str, Value)]) -> String {
    let fields: Vec<String> = fields
        .iter()
        .map(|(name, value)| format!("{}:{value}", Value::from(*name)))
        .collect();
    format!("{{{}}}", fields.join(","))
}

mod anthropic {
    use serde_json::{Value, json};

    use super::super::attachment::{Attachments, Rendered};
    use super::super::message::{
        Endpoint, Message, Messages, RequestInput, ResultIds, ToolChoice, ToolResultMessage,
        parse_arguments, wire_tool_id,
    };
    use super::super::{self as codec};
    use super::{Replay, replay};
    use crate::base64;
    use crate::config::CacheTtl;
    use crate::protocol::{CacheMode, Dialect};
    use crate::store::{NeutralPart, StoredPart};

    pub(super) fn body(input: &RequestInput<'_>, messages: &[Message]) -> Vec<u8> {
        let endpoint = input.endpoint();
        let mut body = input.fields.clone();
        body.insert("model".into(), input.model.into());
        body.insert("stream".into(), true.into());
        let cache = input.caps.cache == CacheMode::Anthropic;
        let prefix_breakpoint = match input.cache_ttl {
            CacheTtl::OneHour => json!({"type": "ephemeral", "ttl": "1h"}),
            CacheTtl::FiveMinutes => json!({"type": "ephemeral"}),
        };
        let mut tools = codec::anthropic::tools(input.tools);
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
            if input.tool_choice == ToolChoice::None {
                body.insert("tool_choice".into(), json!({"type": "none"}));
            }
        }
        if cache {
            body.insert("cache_control".into(), json!({"type": "ephemeral"}));
        }
        let attachments = Attachments::new(
            Messages::new(messages),
            input.dir,
            input.caps,
            Dialect::Anthropic,
        );
        let messages = render(messages, &endpoint, input.caps.binding, &attachments);
        body.insert("messages".into(), messages.into());
        Value::Object(body).to_string().into_bytes()
    }

    fn render(
        messages: &[Message],
        to: &Endpoint,
        binding: bool,
        attachments: &Attachments<'_>,
    ) -> Vec<Value> {
        let ids = ResultIds::new(Messages::new(messages), to);
        let mut out = Vec::new();
        let mut results = Vec::new();
        for message in messages {
            if let Message::ToolResult(result) = message {
                results.push(tool_result(result, &ids, attachments));
                continue;
            }
            if !results.is_empty() {
                out.push(json!({"role": "user", "content": std::mem::take(&mut results)}));
            }
            match message {
                Message::User(parts) => {
                    out.push(json!({"role": "user", "content": user_content(parts, attachments)}));
                }
                Message::Assistant(assistant) => {
                    let content = match replay(assistant, to, binding) {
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
                    "id": wire_tool_id(call_id),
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

    fn tool_result(
        result: &ToolResultMessage,
        ids: &ResultIds<'_>,
        attachments: &Attachments<'_>,
    ) -> Value {
        let mut block = json!({
            "type": "tool_result",
            "tool_use_id": ids.of(&result.call_id),
            "content": user_content(&result.content, attachments),
        });
        if !result.ok {
            block["is_error"] = true.into();
        }
        block
    }

    fn user_content(parts: &[StoredPart], attachments: &Attachments<'_>) -> Vec<Value> {
        parts
            .iter()
            .map(|part| match part {
                StoredPart::Text { text } => text_block(text),
                StoredPart::Image { media_type, file } => match attachments.image(media_type, file)
                {
                    Rendered::Native(bytes) => base64_block("image", media_type, &bytes),
                    Rendered::Text(text) => text_block(&text),
                },
                StoredPart::File {
                    name,
                    media_type,
                    file,
                } => match attachments.file(name, media_type, file) {
                    Rendered::Native(bytes) => base64_block("document", media_type, &bytes),
                    Rendered::Text(text) => text_block(&text),
                },
            })
            .collect()
    }

    fn text_block(text: &str) -> Value {
        json!({"type": "text", "text": text})
    }

    /// An image or document block with its bytes inline.
    fn base64_block(kind: &str, media_type: &str, bytes: &[u8]) -> Value {
        json!({"type": kind, "source": {
            "type": "base64", "media_type": media_type, "data": base64::encode(bytes)
        }})
    }
}

mod responses {
    use serde_json::{Value, json};

    use super::super::attachment::{Attachments, Rendered};
    use super::super::codec::tool_choice;
    use super::super::message::{
        Endpoint, Message, Messages, RequestInput, ResultIds, ToolResultMessage, wire_tool_id,
    };
    use super::super::{self as codec};
    use super::{Replay, flagless_content, object, replay};
    use crate::base64;
    use crate::protocol::{CacheMode, Dialect};
    use crate::store::{NeutralPart, StoredPart};

    const INCLUDE: &str = "reasoning.encrypted_content";

    pub(super) fn body(input: &RequestInput<'_>, messages: &[Message]) -> Vec<u8> {
        let endpoint = input.endpoint();
        let mut body = vec![("model", Value::from(input.model))];
        if !input.system.is_empty() {
            body.push(("instructions", input.system.into()));
        }
        let attachments = Attachments::new(
            Messages::new(messages),
            input.dir,
            input.caps,
            Dialect::Responses,
        );
        let items = render(messages, &endpoint, &attachments);
        body.push(("input", Value::Array(items)));
        if !input.tools.is_empty() {
            body.push(("tools", Value::Array(codec::responses::tools(input.tools))));
            body.push(("tool_choice", tool_choice(input.tool_choice).into()));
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
        object(&body).into_bytes()
    }

    /// The conversation as input items. An assistant message from the same
    /// endpoint sends its stored output items back; a reasoning item without
    /// encrypted content is left out, since a server that stores nothing
    /// cannot use it.
    fn render(messages: &[Message], to: &Endpoint, attachments: &Attachments<'_>) -> Vec<Value> {
        let ids = ResultIds::new(Messages::new(messages), to);
        let mut items = Vec::new();
        for message in messages {
            match message {
                Message::User(parts) => items.push(json!({
                    "type": "message",
                    "role": "user",
                    "content": user_content(parts, attachments),
                })),
                Message::Assistant(assistant) => match replay(assistant, to, false) {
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
                Message::ToolResult(result) => items.push(tool_output(result, &ids, attachments)),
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
                "call_id": wire_tool_id(call_id),
                "name": name,
                "arguments": args,
            })),
            NeutralPart::Text { .. } | NeutralPart::Reasoning { .. } => None,
        }
    }

    /// A tool result: its text joined with newlines when it is all text,
    /// else its parts as a user item renders them.
    fn tool_output(
        result: &ToolResultMessage,
        ids: &ResultIds<'_>,
        attachments: &Attachments<'_>,
    ) -> Value {
        let content = flagless_content(result);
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
                .map(|part| content_part(part, attachments))
                .collect(),
        };
        json!({"type": "function_call_output", "call_id": ids.of(&result.call_id), "output": output})
    }

    /// A user item's content: a string for a single text part, else a part
    /// array.
    fn user_content(parts: &[StoredPart], attachments: &Attachments<'_>) -> Value {
        if let [StoredPart::Text { text }] = parts {
            return text.as_str().into();
        }
        parts
            .iter()
            .map(|part| content_part(part, attachments))
            .collect()
    }

    fn input_text(text: &str) -> Value {
        json!({"type": "input_text", "text": text})
    }

    fn content_part(part: &StoredPart, attachments: &Attachments<'_>) -> Value {
        match part {
            StoredPart::Text { text } => input_text(text),
            StoredPart::Image { media_type, file } => match attachments.image(media_type, file) {
                Rendered::Native(bytes) => json!({
                    "type": "input_image",
                    "image_url": format!("data:{media_type};base64,{}", base64::encode(&bytes)),
                }),
                Rendered::Text(text) => input_text(&text),
            },
            StoredPart::File {
                name,
                media_type,
                file,
            } => match attachments.file(name, media_type, file) {
                Rendered::Native(bytes) => json!({
                    "type": "input_file",
                    "filename": name,
                    "file_data": format!("data:{media_type};base64,{}", base64::encode(&bytes)),
                }),
                Rendered::Text(text) => input_text(&text),
            },
        }
    }
}

mod chat {
    use serde_json::{Value, json};

    use super::super::attachment::{Attachments, Rendered};
    use super::super::capability::CapabilitySet;
    use super::super::codec::tool_choice;
    use super::super::message::{
        AssistantMessage, Endpoint, Message, Messages, RequestInput, ResultIds, ToolResultMessage,
        wire_tool_id,
    };
    use super::super::{self as codec};
    use super::{Replay, flagless_content, object, replay};
    use crate::base64;
    use crate::protocol::{CacheMode, Dialect, ReasoningEcho, SystemRole};
    use crate::store::{NeutralPart, StoredPart};

    /// The reasoning fields a Chat message may carry.
    const REASONING_FIELDS: [&str; 3] = ["reasoning_content", "reasoning", "reasoning_details"];

    pub(super) fn body(input: &RequestInput<'_>, conversation: &[Message]) -> Vec<u8> {
        let caps = input.caps;
        let endpoint = input.endpoint();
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
        let attachments =
            Attachments::new(Messages::new(conversation), input.dir, caps, Dialect::Chat);
        render(conversation, &endpoint, &attachments, caps, &mut messages);
        if cache_control && let Some(last) = messages.last_mut() {
            mark_last_part(last);
        }

        let mut body = vec![
            ("model", Value::from(input.model)),
            ("messages", Value::Array(messages)),
        ];
        if !input.tools.is_empty() {
            body.push(("tools", Value::Array(codec::chat::tools(input.tools))));
            body.push(("tool_choice", tool_choice(input.tool_choice).into()));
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

        object(&body).into_bytes()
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
        attachments: &Attachments<'_>,
        caps: &CapabilitySet,
        out: &mut Vec<Value>,
    ) {
        let ids = ResultIds::new(Messages::new(messages), to);
        let mut moved = Vec::new();
        for message in messages {
            if !matches!(message, Message::ToolResult(_)) && !moved.is_empty() {
                out.push(json!({"role": "user", "content": std::mem::take(&mut moved)}));
            }
            match message {
                Message::ToolResult(result) => {
                    out.push(tool_message(result, &ids, attachments, &mut moved));
                }
                Message::User(parts) => {
                    out.push(json!({"role": "user", "content": user_content(parts, attachments)}));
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
        ids: &ResultIds<'_>,
        attachments: &Attachments<'_>,
        moved: &mut Vec<Value>,
    ) -> Value {
        let content = flagless_content(result);
        let mut texts = Vec::new();
        for part in content.iter() {
            match part {
                StoredPart::Text { text } => texts.push(text.as_str()),
                other => moved.push(content_part(other, attachments)),
            }
        }
        json!({"role": "tool", "tool_call_id": ids.of(&result.call_id), "content": texts.join("\n")})
    }

    /// A user item's content: a string for a single text part, else a part
    /// array.
    fn user_content(parts: &[StoredPart], attachments: &Attachments<'_>) -> Value {
        if let [StoredPart::Text { text }] = parts {
            return text.as_str().into();
        }
        parts
            .iter()
            .map(|part| content_part(part, attachments))
            .collect()
    }

    fn text_part(text: &str) -> Value {
        json!({"type": "text", "text": text})
    }

    /// A content part. Chat has no PDF block: a file is always text.
    fn content_part(part: &StoredPart, attachments: &Attachments<'_>) -> Value {
        match part {
            StoredPart::Text { text } => text_part(text),
            StoredPart::Image { media_type, file } => match attachments.image(media_type, file) {
                Rendered::Native(bytes) => json!({"type": "image_url", "image_url": {
                    "url": format!("data:{media_type};base64,{}", base64::encode(&bytes))
                }}),
                Rendered::Text(text) => text_part(&text),
            },
            StoredPart::File {
                name,
                media_type,
                file,
            } => text_part(&attachments.file_text(name, media_type, file)),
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
        let mut rendered = match replay(message, to, false) {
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
                    "id": wire_tool_id(call_id),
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
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::Path;

    use serde_json::{Value, json};

    use super::check;
    use crate::config::CacheTtl;
    use crate::protocol::{
        CacheMode, Capabilities, Dialect, Effort, InlineProvider, ReasoningEcho, SystemRole,
    };
    use crate::provider::test_support::{
        LONG_ID, NAME, assistant, call_part, caps, provider, result, text, tools, user,
    };
    use crate::provider::{
        Message, Messages, RequestInput, ToolChoice, anthropic, chat, request_fields, responses,
    };
    use crate::store::{NeutralPart, StoredPart};

    const BASE: &str = "https://example.com/v1";

    fn model(dialect: Dialect) -> &'static str {
        match dialect {
            Dialect::Anthropic => "claude-sonnet-5-5",
            Dialect::Responses | Dialect::Chat => "gpt-6-luna",
        }
    }

    fn image() -> StoredPart {
        StoredPart::Image {
            media_type: "image/png".into(),
            file: "files/1-1-a.png".into(),
        }
    }

    fn file(name: &str, media_type: &str) -> StoredPart {
        StoredPart::File {
            name: name.into(),
            media_type: media_type.into(),
            file: format!("files/1-2-{name}"),
        }
    }

    /// An assistant message from the request's own endpoint on `dialect`.
    fn native(dialect: Dialect, json: Value, drop_thinking: bool) -> Message {
        let mut message = assistant(
            dialect,
            BASE,
            model(dialect),
            json,
            vec![
                NeutralPart::Text { text: "t".into() },
                call_part("n1", "read", "{}"),
            ],
        );
        if let Message::Assistant(assistant) = &mut message {
            assistant.drop_thinking = drop_thinking;
        }
        message
    }

    /// An assistant message from another endpoint, sent from its parts.
    fn foreign(parts: Vec<NeutralPart>) -> Message {
        assistant(
            Dialect::Anthropic,
            "https://api.anthropic.com",
            "claude-opus-5-5",
            json!([]),
            parts,
        )
    }

    /// Native outputs of `dialect` in the shapes a replay meets.
    fn natives(dialect: Dialect) -> Vec<Value> {
        match dialect {
            Dialect::Anthropic => vec![
                json!([{"type": "thinking", "thinking": "p", "signature": "s"},
                       {"type": "redacted_thinking", "data": "x"},
                       {"type": "text", "text": "ok \"q\""},
                       {"type": "tool_use", "id": "n1", "name": "read", "input": {"b": 1, "a": [2]}}]),
                json!([{"type": "thinking", "thinking": "only", "signature": "s"}]),
                json!([]),
                json!({"not": "an array"}),
            ],
            Dialect::Responses => vec![
                json!([{"type": "reasoning", "summary": [], "encrypted_content": "enc"},
                       {"type": "reasoning", "summary": [{"type": "summary_text", "text": "s"}]},
                       {"type": "reasoning", "encrypted_content": ""},
                       {"type": "message", "role": "assistant",
                        "content": [{"type": "output_text", "text": "t"}]},
                       {"type": "function_call", "call_id": "n1", "name": "read", "arguments": "{}"}]),
                json!({"not": "an array"}),
            ],
            Dialect::Chat => vec![
                json!({"role": "assistant", "content": "plain", "reasoning": "r",
                       "reasoning_content": "rc", "reasoning_details": [{"text": "d"}],
                       "tool_calls": [{"id": "n1", "type": "function",
                                       "function": {"name": "read", "arguments": "{}"}}]}),
                json!({"role": "assistant", "content": [{"type": "text", "text": "a"},
                                                        {"z": 1, "a": 2}]}),
                json!({"role": "assistant", "content": [{"type": "text", "text": "a"}, null]}),
                json!({"role": "assistant", "content": null, "zeta": true}),
                json!({"role": "assistant", "content": []}),
                json!(["not", "an", "object"]),
            ],
        }
    }

    /// Conversations ending in every kind of message, with attachments,
    /// failed results and parts that need escaping.
    fn conversations(dialect: Dialect) -> Vec<Vec<Message>> {
        let start = || {
            vec![
                user("context \"quoted\"\n\u{1}"),
                Message::User(vec![
                    text("look"),
                    image(),
                    file("doc.pdf", "application/pdf"),
                    file("notes.txt", "text/plain"),
                    file("blob.bin", "application/octet-stream"),
                    StoredPart::Image {
                        media_type: "image/png".into(),
                        file: "files/missing.png".into(),
                    },
                ]),
                foreign(vec![
                    NeutralPart::Reasoning {
                        dialect: Dialect::Anthropic,
                        summary: Some("r".into()),
                        data: json!({}),
                    },
                    NeutralPart::Text {
                        text: String::new(),
                    },
                    NeutralPart::Text { text: "a".into() },
                    NeutralPart::Text { text: "b".into() },
                    call_part(LONG_ID, "read", r#"{"z": 1, "a": "x"}"#),
                    call_part("a.b", "shell", "not json"),
                    call_part("c3", "read", r#""{\"p\": 1}""#),
                    call_part("c4", "read", ""),
                ]),
                result(LONG_ID, true, vec![text("one"), text("two")]),
                result("a.b", false, vec![image(), text("failed"), text("again")]),
                result("c3", false, vec![image()]),
                result("c4", true, Vec::new()),
                foreign(vec![NeutralPart::Text {
                    text: String::new(),
                }]),
                foreign(vec![call_part("c5", "read", "{}")]),
                result("c5", false, Vec::new()),
            ]
        };
        let mut all = vec![Vec::new(), vec![user("only")], start()];
        let mut ending = |last: Vec<Message>| {
            let mut messages = start();
            messages.extend(last);
            all.push(messages);
        };
        ending(vec![user("more")]);
        ending(vec![Message::User(vec![text("a"), image()])]);
        ending(vec![Message::User(Vec::new())]);
        ending(vec![
            foreign(vec![call_part("c6", "read", "{}")]),
            result("c6", true, vec![text("x"), image()]),
        ]);
        ending(vec![
            foreign(vec![call_part("c6", "read", "{}")]),
            result("c6", true, vec![image()]),
            result("c7", false, vec![text("y")]),
        ]);
        ending(vec![foreign(vec![NeutralPart::Text {
            text: "end".into(),
        }])]);
        ending(vec![foreign(vec![call_part("c8", "read", "{}")])]);
        ending(vec![foreign(Vec::new())]);
        for json in natives(dialect) {
            for drop_thinking in [false, true] {
                ending(vec![native(dialect, json.clone(), drop_thinking)]);
                ending(vec![
                    native(dialect, json.clone(), drop_thinking),
                    result("n1", true, vec![text("native")]),
                ]);
            }
        }
        all
    }

    /// Capability overrides that change how each dialect renders.
    fn variants(dialect: Dialect) -> Vec<Capabilities> {
        let viewing = Capabilities {
            image_input: Some(true),
            pdf_input: Some(true),
            ..Capabilities::default()
        };
        match dialect {
            Dialect::Anthropic => vec![
                Capabilities {
                    cache: Some(CacheMode::Anthropic),
                    binding: Some(true),
                    ..viewing.clone()
                },
                Capabilities {
                    cache: Some(CacheMode::None),
                    binding: Some(false),
                    image_input: Some(false),
                    ..Capabilities::default()
                },
            ],
            Dialect::Responses => vec![
                Capabilities {
                    cache: Some(CacheMode::OpenaiKey),
                    efforts: Some(vec![Effort::Low, Effort::High]),
                    ..viewing.clone()
                },
                Capabilities {
                    efforts: Some(Vec::new()),
                    ..Capabilities::default()
                },
            ],
            Dialect::Chat => vec![
                Capabilities {
                    cache: Some(CacheMode::ChatCacheControl),
                    reasoning_echo: Some(ReasoningEcho::ReasoningContent),
                    reasoning_required: Some(true),
                    system_role: Some(SystemRole::Developer),
                    stream_usage: Some(true),
                    ..viewing.clone()
                },
                Capabilities {
                    cache: Some(CacheMode::ChatCacheControl),
                    reasoning_echo: Some(ReasoningEcho::ReasoningDetails),
                    reasoning_required: Some(true),
                    ..viewing
                },
                Capabilities {
                    cache: Some(CacheMode::OpenaiKey),
                    reasoning_echo: Some(ReasoningEcho::None),
                    ..Capabilities::default()
                },
                Capabilities {
                    reasoning_echo: Some(ReasoningEcho::Reasoning),
                    reasoning_required: Some(true),
                    ..Capabilities::default()
                },
            ],
        }
    }

    fn write_files(dir: &Path) {
        fs::create_dir(dir.join("files")).expect("files");
        let mut png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 13];
        png.extend(b"IHDR");
        png.extend(16u32.to_be_bytes());
        png.extend(16u32.to_be_bytes());
        png.resize(300, 7);
        fs::write(dir.join("files/1-1-a.png"), png).expect("image");
        fs::write(dir.join("files/1-2-doc.pdf"), b"%PDF-1.7 \xff").expect("pdf");
        fs::write(dir.join("files/1-2-notes.txt"), "line \"one\"\n").expect("text");
        fs::write(dir.join("files/1-2-blob.bin"), b"\xff\xfe").expect("blob");
    }

    #[test]
    fn bodies_written_from_borrowed_messages_equal_the_reference_bodies() {
        let dir = tempfile::tempdir().expect("temp dir");
        write_files(dir.path());
        let no_tools = [];
        let all_tools = tools();
        let mut checked = 0;
        for dialect in [Dialect::Anthropic, Dialect::Responses, Dialect::Chat] {
            let request = match dialect {
                Dialect::Anthropic => anthropic::request,
                Dialect::Responses => responses::request,
                Dialect::Chat => chat::request,
            };
            let model = model(dialect);
            for (variant, capabilities) in variants(dialect).into_iter().enumerate() {
                let provider = InlineProvider {
                    capabilities: Some(capabilities),
                    ..provider(dialect, BASE)
                };
                let caps = caps(&provider, model);
                let fields = request_fields(dialect, model, &caps, Some(Effort::High), true)
                    .or_else(|_| request_fields(dialect, model, &caps, None, true))
                    .expect("the binding runs");
                for (at, messages) in conversations(dialect).iter().enumerate() {
                    let odd = (at + variant) % 2 == 1;
                    let input = RequestInput {
                        provider: &provider,
                        name: NAME,
                        cred: None,
                        model,
                        session: "s1",
                        system: if odd { "" } else { "be \"brief\"" },
                        messages: Messages::new(messages),
                        tools: if at % 3 == 2 { &no_tools } else { &all_tools },
                        tool_choice: if odd {
                            ToolChoice::None
                        } else {
                            ToolChoice::Auto
                        },
                        caps: &caps,
                        fields: &fields.fields,
                        cache_ttl: if odd {
                            CacheTtl::OneHour
                        } else {
                            CacheTtl::FiveMinutes
                        },
                        dir: dir.path(),
                    };
                    check(&input, &request(&input).body);
                    checked += 1;
                }
            }
        }
        assert!(checked > 100, "{checked} requests");
    }
}
