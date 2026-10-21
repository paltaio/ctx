//! The provider-neutral conversation a request is rendered from, and what
//! one step of a provider stream produces.
//!
//! An assistant message keeps both its neutral parts and the provider's
//! output verbatim. It is replayed verbatim to the dialect, base URL and
//! model that produced it, and from its text and tool calls everywhere
//! else, so reasoning never crosses a model or provider switch.

use std::borrow::Cow;
use std::path::Path;

use serde_json::{Map, Value, json};

use super::capability::CapabilitySet;
use crate::config::CacheTtl;
use crate::protocol::{Dialect, InlineProvider, Stop, Usage};
use crate::store::{
    AssistantRecord, Native, NeutralPart, StoredPart, ToolResultRecord, UserRecord,
};

/// Where a request goes, or where an assistant message came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Endpoint {
    pub dialect: Dialect,
    pub base_url: String,
    pub model: String,
}

/// One message of a request, in order. Tool results are user-side.
#[derive(Debug, Clone, PartialEq)]
pub enum Message {
    User(Vec<StoredPart>),
    Assistant(AssistantMessage),
    ToolResult(ToolResultMessage),
}

#[derive(Debug, Clone, PartialEq)]
pub struct AssistantMessage {
    pub from: Endpoint,
    pub parts: Vec<NeutralPart>,
    pub native: Native,
    /// Leave Anthropic thinking blocks out of a verbatim replay.
    pub drop_thinking: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ToolResultMessage {
    pub call_id: String,
    pub name: String,
    pub ok: bool,
    pub content: Vec<StoredPart>,
}

impl ToolResultMessage {
    /// The content as a dialect without an error flag sends it: a failed
    /// result starts with `Error: `.
    pub fn flagless_content(&self) -> Cow<'_, [StoredPart]> {
        if self.ok {
            return Cow::Borrowed(&self.content);
        }
        let mut content = self.content.clone();
        match content.iter_mut().find_map(|part| match part {
            StoredPart::Text { text } => Some(text),
            _ => None,
        }) {
            Some(text) => text.insert_str(0, ERROR_PREFIX),
            None => content.insert(
                0,
                StoredPart::Text {
                    text: ERROR_PREFIX.to_owned(),
                },
            ),
        }
        Cow::Owned(content)
    }
}

/// Starts a failed tool result on dialects without an error flag.
const ERROR_PREFIX: &str = "Error: ";

/// A tool a request offers the model: its name, description and JSON
/// schema of its arguments.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolDef {
    pub name: String,
    pub description: String,
    pub schema: Value,
}

/// Everything a step's request is built from.
#[derive(Debug, Clone, Copy)]
pub struct RequestInput<'a> {
    pub provider: &'a InlineProvider,
    pub model: &'a str,
    /// The session id, sent as the prompt cache key where the provider
    /// takes one.
    pub session: &'a str,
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

/// How an assistant message is sent back to a provider.
#[derive(Debug, Clone, PartialEq)]
pub enum Replay<'a> {
    /// The native output as received.
    Native(Cow<'a, Value>),
    /// The text and tool call parts, in order. Codecs render a call from
    /// its id, name and arguments and ignore its `extras`.
    Neutral(Vec<&'a NeutralPart>),
}

impl AssistantMessage {
    pub fn replay(&self, to: &Endpoint) -> Replay<'_> {
        if self.from != *to || self.native.dialect != to.dialect {
            let parts = self
                .parts
                .iter()
                .filter(|part| !matches!(part, NeutralPart::Reasoning { .. }))
                .collect();
            return Replay::Neutral(parts);
        }
        let native = &self.native.json;
        if self.drop_thinking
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
}

impl From<UserRecord> for Message {
    fn from(record: UserRecord) -> Self {
        Self::User(record.content)
    }
}

impl From<AssistantRecord> for Message {
    fn from(record: AssistantRecord) -> Self {
        Self::Assistant(AssistantMessage {
            from: Endpoint {
                dialect: record.dialect,
                base_url: record.base_url,
                model: record.model,
            },
            parts: record.parts,
            native: record.native,
            drop_thinking: false,
        })
    }
}

impl From<ToolResultRecord> for Message {
    fn from(record: ToolResultRecord) -> Self {
        Self::ToolResult(ToolResultMessage {
            call_id: record.call_id,
            name: record.name,
            ok: record.ok,
            content: record.content,
        })
    }
}

/// What one step's stream produced.
#[derive(Debug, Clone, PartialEq)]
pub struct StepOutput {
    pub parts: Vec<NeutralPart>,
    pub native: Native,
    pub stop: StepStop,
    /// `None` when the stream carried no usage.
    pub usage: Option<Usage>,
}

impl StepOutput {
    /// No text and no tool call: nothing to store.
    pub fn is_empty(&self) -> bool {
        !self.parts.iter().any(|part| match part {
            NeutralPart::Text { text } => !text.is_empty(),
            NeutralPart::ToolCall { .. } => true,
            NeutralPart::Reasoning { .. } => false,
        })
    }
}

/// What a stream event adds to the clients' view of the step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Emit {
    Text(String),
    Reasoning(String),
    /// A text block's full text.
    TextFinal(String),
    /// A reasoning block's full text.
    ReasoningFinal(String),
}

/// How a step's stream ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StepStop {
    End,
    ToolUse,
    /// The output limit was reached. `cut_call`: it cut a tool call,
    /// which the output's parts leave out.
    Length {
        cut_call: bool,
    },
    /// The provider refused; `message` names the category.
    Refusal {
        message: String,
    },
    /// The provider ended the output with an error reason.
    Error {
        message: String,
    },
}

impl StepStop {
    /// The stop an assistant item records; refusals and errors store
    /// nothing.
    pub fn stored(&self) -> Option<Stop> {
        match self {
            Self::End => Some(Stop::End),
            Self::ToolUse => Some(Stop::ToolUse),
            Self::Length { .. } => Some(Stop::Length),
            Self::Refusal { .. } | Self::Error { .. } => None,
        }
    }
}

/// A tool call id as Anthropic accepts it: every character outside
/// `[A-Za-z0-9_-]` becomes `_`.
pub fn anthropic_tool_id(id: &str) -> Cow<'_, str> {
    let allowed = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '-';
    if id.chars().all(allowed) {
        Cow::Borrowed(id)
    } else {
        Cow::Owned(
            id.chars()
                .map(|c| if allowed(c) { c } else { '_' })
                .collect(),
        )
    }
}

/// A tool call's arguments as a JSON object; empty or blank text is the
/// empty object, and a JSON string holding an object is that object.
/// Other text that is not a JSON object yields `{"INVALID_JSON": "<text>"}`
/// as the error: the content of the call's error result, and the call's
/// input when it is rendered to Anthropic.
pub fn parse_arguments(args: &str) -> Result<Map<String, Value>, Value> {
    if args.trim().is_empty() {
        return Ok(Map::new());
    }
    match serde_json::from_str::<Value>(args) {
        Ok(Value::Object(map)) => Ok(map),
        Ok(Value::String(inner)) => match serde_json::from_str::<Value>(&inner) {
            Ok(Value::Object(map)) => Ok(map),
            _ => Err(json!({ "INVALID_JSON": args })),
        },
        _ => Err(json!({ "INVALID_JSON": args })),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn endpoint(dialect: Dialect, model: &str) -> Endpoint {
        Endpoint {
            dialect,
            base_url: "https://api.anthropic.com".into(),
            model: model.into(),
        }
    }

    fn assistant() -> AssistantRecord {
        AssistantRecord {
            at: String::new(),
            id: 3,
            turn: 1,
            step: 1,
            provider: "anthropic".into(),
            dialect: Dialect::Anthropic,
            base_url: "https://api.anthropic.com".into(),
            model: "claude-opus-5-5".into(),
            parts: vec![
                NeutralPart::Reasoning {
                    dialect: Dialect::Anthropic,
                    summary: Some("plan".into()),
                    data: json!({"type": "thinking", "thinking": "plan", "signature": "s"}),
                },
                NeutralPart::Text { text: "ok".into() },
                NeutralPart::ToolCall {
                    call_id: "toolu_1".into(),
                    name: "read".into(),
                    args: r#"{"path": "a"}"#.into(),
                    extras: None,
                },
            ],
            native: Native {
                dialect: Dialect::Anthropic,
                json: json!([
                    {"type": "thinking", "thinking": "plan", "signature": "s"},
                    {"type": "redacted_thinking", "data": "x"},
                    {"type": "text", "text": "ok"},
                    {"type": "tool_use", "id": "toolu_1", "name": "read", "input": {"path": "a"}}
                ]),
            },
            stop: Stop::ToolUse,
            usage: Usage::default(),
        }
    }

    fn message(record: AssistantRecord) -> AssistantMessage {
        match Message::from(record) {
            Message::Assistant(message) => message,
            other => {
                unreachable!("an assistant record converts to an assistant message: {other:?}")
            }
        }
    }

    #[test]
    fn the_same_endpoint_replays_the_native_output() {
        let message = message(assistant());
        let same = endpoint(Dialect::Anthropic, "claude-opus-5-5");
        assert_eq!(
            message.replay(&same),
            Replay::Native(Cow::Borrowed(&message.native.json))
        );
    }

    #[test]
    fn another_endpoint_replays_text_and_tool_calls() {
        let message = message(assistant());
        for to in [
            endpoint(Dialect::Anthropic, "claude-sonnet-5-5"),
            endpoint(Dialect::Chat, "claude-opus-5-5"),
            Endpoint {
                base_url: "https://openrouter.ai/api".into(),
                ..endpoint(Dialect::Anthropic, "claude-opus-5-5")
            },
        ] {
            let Replay::Neutral(parts) = message.replay(&to) else {
                unreachable!("{to:?} replays neutral parts");
            };
            assert_eq!(parts, [&message.parts[1], &message.parts[2]], "{to:?}");
        }
    }

    #[test]
    fn dropped_thinking_leaves_the_other_native_blocks() {
        let mut message = message(assistant());
        message.drop_thinking = true;
        let Replay::Native(native) =
            message.replay(&endpoint(Dialect::Anthropic, "claude-opus-5-5"))
        else {
            unreachable!("the same endpoint replays native output");
        };
        assert_eq!(
            native.into_owned(),
            json!([
                {"type": "text", "text": "ok"},
                {"type": "tool_use", "id": "toolu_1", "name": "read", "input": {"path": "a"}}
            ])
        );
    }

    #[test]
    fn a_tool_result_record_keeps_its_call_and_outcome() {
        let result = ToolResultRecord {
            at: String::new(),
            id: 4,
            turn: 1,
            call_id: "toolu_1".into(),
            name: "read".into(),
            ok: false,
            content: vec![StoredPart::Text {
                text: "Error: missing".into(),
            }],
            spill: None,
        };
        let Message::ToolResult(result) = Message::from(result) else {
            unreachable!("a tool result record converts to a tool result");
        };
        assert_eq!(
            (result.call_id.as_str(), result.name.as_str(), result.ok),
            ("toolu_1", "read", false)
        );
    }

    #[test]
    fn outputs_without_text_or_tool_calls_are_empty() {
        let output = |parts| StepOutput {
            parts,
            native: Native {
                dialect: Dialect::Chat,
                json: json!({}),
            },
            stop: StepStop::End,
            usage: None,
        };
        assert!(output(Vec::new()).is_empty());
        assert!(
            output(vec![NeutralPart::Text {
                text: String::new()
            }])
            .is_empty()
        );
        let reasoning = NeutralPart::Reasoning {
            dialect: Dialect::Chat,
            summary: None,
            data: json!({}),
        };
        assert!(output(vec![reasoning]).is_empty());
        assert!(!output(vec![NeutralPart::Text { text: "a".into() }]).is_empty());
        let call = NeutralPart::ToolCall {
            call_id: "c".into(),
            name: "shell".into(),
            args: "{}".into(),
            extras: None,
        };
        assert!(!output(vec![call]).is_empty());
    }

    #[test]
    fn anthropic_tool_ids_keep_only_safe_characters() {
        assert_eq!(
            anthropic_tool_id("toolu_01-AB"),
            Cow::Borrowed("toolu_01-AB")
        );
        assert_eq!(anthropic_tool_id("call:1/x.y"), "call_1_x_y");
        assert_eq!(anthropic_tool_id("fc_\u{e9}"), "fc__");
    }

    #[test]
    fn blank_arguments_are_an_empty_object() {
        assert_eq!(parse_arguments(""), Ok(Map::new()));
        assert_eq!(parse_arguments(" \n\t"), Ok(Map::new()));
    }

    #[test]
    fn a_json_string_holding_an_object_is_that_object() {
        let map = parse_arguments(r#""{\"path\": \"a\"}""#).expect("the inner object");
        assert_eq!(map["path"], "a");
        assert_eq!(
            parse_arguments(r#""[1]""#),
            Err(json!({ "INVALID_JSON": r#""[1]""# }))
        );
    }

    #[test]
    fn failed_results_start_with_error_where_no_flag_carries_it() {
        let result = |ok, content| ToolResultMessage {
            call_id: "c".into(),
            name: "read".into(),
            ok,
            content,
        };
        let text = |t: &str| StoredPart::Text { text: t.into() };
        let image = StoredPart::Image {
            media_type: "image/png".into(),
            file: "files/1-1-a.png".into(),
        };
        let ok = result(true, vec![text("fine")]);
        assert_eq!(ok.flagless_content().as_ref(), [text("fine")]);
        let failed = result(false, vec![image.clone(), text("file not found: a")]);
        assert_eq!(
            failed.flagless_content().as_ref(),
            [image.clone(), text("Error: file not found: a")]
        );
        let no_text = result(false, vec![image.clone()]);
        assert_eq!(
            no_text.flagless_content().as_ref(),
            [text("Error: "), image]
        );
    }

    #[test]
    fn arguments_that_are_not_an_object_are_invalid() {
        let ok = parse_arguments(r#"{"path": "/etc/hosts", "limit": 2}"#).expect("an object");
        assert_eq!(ok["limit"], 2);
        for raw in [r#"{"path": "/etc"#, "[1, 2]", "\"text\"", "null"] {
            assert_eq!(
                parse_arguments(raw),
                Err(json!({ "INVALID_JSON": raw })),
                "{raw}"
            );
        }
    }
}
