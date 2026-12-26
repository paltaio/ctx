use std::fmt;
use std::path::PathBuf;

use serde::de::{self, Deserializer, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::field;
use super::history::{HistoryItem, Origin};
use super::provider::ProviderSpec;
use super::session::{SessionRow, SessionState};

wire_enum! {
    /// Every request a client may send, keyed by its wire type.
    Request {
        "hello" => Hello(Hello),
        "session.create" => SessionCreate(Box<SessionCreate>),
        "session.list" => SessionList(SessionList),
        "session.attach" => SessionAttach(SessionTarget),
        "session.detach" => SessionDetach(SessionTarget),
        "session.history" => SessionHistory(SessionHistory),
        "session.send" => SessionSend(SessionSend),
        "session.interrupt" => SessionInterrupt(SessionTarget),
        "session.compact" => SessionCompact(SessionCompact),
        "session.update" => SessionUpdate(SessionUpdate),
        "tool.result" => ToolResult(ToolResult),
        "session.end" => SessionEnd(SessionTarget),
        "session.delete" => SessionDelete(SessionTarget),
    }
}

/// The first request on every connection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Hello {
    /// Protocol versions the client speaks; must include 1.
    pub proto: Vec<u32>,
    /// Required on the listen transport, ignored elsewhere.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client: Option<ClientInfo>,
    /// Whether the connection receives `agent.text` and
    /// `agent.reasoning` deltas.
    #[serde(default = "crate::protocol::yes", deserialize_with = "field::or_true")]
    pub deltas: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClientInfo {
    pub name: String,
    pub version: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HelloOk {
    pub proto: u32,
    pub build: String,
    pub mode: Mode,
    pub limits: Limits,
}

/// The transport the connection arrived on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    Listen,
    Connect,
    Stdio,
    /// A mode this build does not know; never sent.
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Limits {
    pub max_frame_bytes: u64,
    pub max_outstanding_requests: u32,
    pub max_queued_inputs: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Effort {
    None,
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
    Max,
    /// An effort this build does not know. Request fields reject it.
    #[serde(other)]
    Unknown,
}

impl Effort {
    /// Every effort a request may name, from least to most.
    pub const ALL: &'static [Effort] = &[
        Self::None,
        Self::Minimal,
        Self::Low,
        Self::Medium,
        Self::High,
        Self::Xhigh,
        Self::Max,
    ];

    /// The wire name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Xhigh => "xhigh",
            Self::Max => "max",
            Self::Unknown => "unknown",
        }
    }
}

/// Fields left absent take the configured or built-in default when the
/// session is created.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionCreate {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<ProviderSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(
        default,
        deserialize_with = "field::known_effort",
        skip_serializing_if = "Option::is_none"
    )]
    pub effort: Option<Effort>,
    /// Absent means the built-in prompt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system: Option<SystemPrompt>,
    /// Absolute path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<PathBuf>,
    #[serde(default = "crate::protocol::yes", deserialize_with = "field::or_true")]
    pub compaction: bool,
    /// Whether the agent gets the `agent_*` tools; absent uses the config default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subagents: Option<bool>,
    #[serde(default, deserialize_with = "callback_tools")]
    pub tools: Vec<CallbackTool>,
    /// Creates a child of this session.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// First user message; when present the first turn starts at once.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input: Option<Content>,
    /// Attach the creating connection to the new session.
    #[serde(default = "crate::protocol::yes", deserialize_with = "field::or_true")]
    pub attach: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SystemPrompt {
    pub mode: SystemMode,
    pub text: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SystemMode {
    /// The client's text alone.
    Replace,
    /// The built-in prompt, a blank line, then the client's text.
    Append,
}

/// A tool the client implements, answered with `tool.result`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CallbackTool {
    pub name: String,
    pub description: String,
    pub input_schema: Map<String, Value>,
    #[serde(
        default = "default_callback_timeout",
        deserialize_with = "callback_timeout"
    )]
    pub timeout_s: u32,
}

fn default_callback_timeout() -> u32 {
    300
}

/// Any integer is read, so a value out of range fails the range check that
/// names the field; 0 stands for a negative one.
fn callback_timeout<'de, D: Deserializer<'de>>(deserializer: D) -> Result<u32, D::Error> {
    match Option::<Value>::deserialize(deserializer)? {
        None => Ok(default_callback_timeout()),
        Some(Value::Number(n)) if n.is_u64() || n.is_i64() => Ok(n
            .as_u64()
            .map_or(0, |n| u32::try_from(n).unwrap_or(u32::MAX))),
        Some(_) => Err(de::Error::custom("timeout_s must be an integer")),
    }
}

/// Callback tools, each error naming the tool's place in the list.
fn callback_tools<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<CallbackTool>, D::Error> {
    Option::<Vec<Value>>::deserialize(deserializer)?
        .unwrap_or_default()
        .into_iter()
        .enumerate()
        .map(|(i, tool)| {
            CallbackTool::deserialize(tool)
                .map_err(|e| de::Error::custom(format_args!("tools[{i}]: {e}")))
        })
        .collect()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionCreateOk {
    pub session: String,
    pub state: SessionState,
}

/// Which sessions `session.list` returns. On the wire: no filter,
/// `roots_only: true`, or `parent`; both together are rejected.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "SessionListWire", into = "SessionListWire")]
pub enum SessionList {
    All,
    /// Sessions without a parent.
    Roots,
    /// Direct children of this session.
    Children(String),
}

#[derive(Serialize, Deserialize)]
struct SessionListWire {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    parent: Option<String>,
    #[serde(
        default,
        deserialize_with = "field::or_default",
        skip_serializing_if = "std::ops::Not::not"
    )]
    roots_only: bool,
}

impl TryFrom<SessionListWire> for SessionList {
    type Error = &'static str;

    fn try_from(wire: SessionListWire) -> Result<Self, Self::Error> {
        match (wire.parent, wire.roots_only) {
            (None, false) => Ok(Self::All),
            (None, true) => Ok(Self::Roots),
            (Some(parent), false) => Ok(Self::Children(parent)),
            (Some(_), true) => Err("parent and roots_only cannot be combined"),
        }
    }
}

impl From<SessionList> for SessionListWire {
    fn from(list: SessionList) -> Self {
        match list {
            SessionList::All => Self {
                parent: None,
                roots_only: false,
            },
            SessionList::Roots => Self {
                parent: None,
                roots_only: true,
            },
            SessionList::Children(parent) => Self {
                parent: Some(parent),
                roots_only: false,
            },
        }
    }
}

/// Rows ordered newest `updated` first.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionListOk {
    pub sessions: Vec<SessionRow>,
}

/// The payload of every request that names only a session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionTarget {
    pub session: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionHistory {
    pub session: String,
    /// Items with an id above this one are returned.
    #[serde(default, deserialize_with = "field::safe_u64_or_zero")]
    pub after: u64,
    #[serde(default = "default_limit_bytes", deserialize_with = "limit_bytes")]
    pub limit_bytes: u32,
}

fn default_limit_bytes() -> u32 {
    262_144
}

fn limit_bytes<'de, D: Deserializer<'de>>(deserializer: D) -> Result<u32, D::Error> {
    Option::deserialize(deserializer).map(|v| v.unwrap_or_else(default_limit_bytes))
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionHistoryOk {
    pub items: Vec<HistoryItem>,
    pub more: bool,
    /// The oldest item id still on disk.
    pub first_item: u64,
    pub last_item: u64,
}

/// A user message. On the wire the input is either `content` (parts) or
/// `text`, exactly one of them; an event takes `text`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "SessionSendWire", into = "SessionSendWire")]
pub struct SessionSend {
    pub session: String,
    pub input: Content,
    /// `client` when the request leaves it out, or `event`.
    pub origin: Origin,
    pub provider: Option<ProviderSpec>,
    pub model: Option<String>,
    pub effort: Option<Effort>,
}

impl SessionSend {
    /// The send sets the provider, the model or the effort.
    pub fn changes_binding(&self) -> bool {
        self.provider.is_some() || self.model.is_some() || self.effort.is_some()
    }
}

#[derive(Serialize, Deserialize)]
struct SessionSendWire {
    session: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    content: Option<Vec<Part>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    origin: Option<Origin>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    provider: Option<ProviderSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    model: Option<String>,
    #[serde(
        default,
        deserialize_with = "field::known_effort",
        skip_serializing_if = "Option::is_none"
    )]
    effort: Option<Effort>,
}

impl TryFrom<SessionSendWire> for SessionSend {
    type Error = &'static str;

    fn try_from(wire: SessionSendWire) -> Result<Self, Self::Error> {
        let input = match (wire.content, wire.text) {
            (Some(parts), None) => Content::Parts(parts),
            (None, Some(text)) => Content::Text(text),
            _ => return Err("exactly one of content and text is required"),
        };
        let origin = wire.origin.unwrap_or(Origin::Client);
        match (origin, &input) {
            (Origin::Client, _) | (Origin::Event, Content::Text(_)) => {}
            (Origin::Event, Content::Parts(_)) => return Err("an event takes text, not content"),
            _ => return Err("unknown origin; expected client or event"),
        }
        Ok(Self {
            session: wire.session,
            input,
            origin,
            provider: wire.provider,
            model: wire.model,
            effort: wire.effort,
        })
    }
}

impl From<SessionSend> for SessionSendWire {
    fn from(send: SessionSend) -> Self {
        let (content, text) = match send.input {
            Content::Parts(parts) => (Some(parts), None),
            Content::Text(text) => (None, Some(text)),
        };
        Self {
            session: send.session,
            content,
            text,
            origin: (send.origin != Origin::Client).then_some(send.origin),
            provider: send.provider,
            model: send.model,
            effort: send.effort,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionSendOk {
    /// False when a turn starts now.
    pub queued: bool,
    /// 1-based place among the session's pending inputs; absent when
    /// `queued` is false.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub position: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionCompact {
    pub session: String,
    /// Appended to the summary prompt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionUpdate {
    pub session: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compaction: Option<bool>,
}

/// The answer to a callback tool call. On the wire the outcome is either
/// `result` or `error`, exactly one of them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "ToolResultWire", into = "ToolResultWire")]
pub struct ToolResult {
    pub session: String,
    pub call_id: String,
    pub outcome: ToolOutcome,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolOutcome {
    Result(Content),
    Error(String),
}

#[derive(Serialize, Deserialize)]
struct ToolResultWire {
    session: String,
    call_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    result: Option<Content>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

impl TryFrom<ToolResultWire> for ToolResult {
    type Error = &'static str;

    fn try_from(wire: ToolResultWire) -> Result<Self, Self::Error> {
        let outcome = match (wire.result, wire.error) {
            (Some(result), None) => ToolOutcome::Result(result),
            (None, Some(error)) => ToolOutcome::Error(error),
            _ => return Err("exactly one of result and error is required"),
        };
        Ok(Self {
            session: wire.session,
            call_id: wire.call_id,
            outcome,
        })
    }
}

impl From<ToolResult> for ToolResultWire {
    fn from(result: ToolResult) -> Self {
        let (result_field, error) = match result.outcome {
            ToolOutcome::Result(content) => (Some(content), None),
            ToolOutcome::Error(error) => (None, Some(error)),
        };
        Self {
            session: result.session,
            call_id: result.call_id,
            result: result_field,
            error,
        }
    }
}

/// Message content: a plain string or a list of parts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(untagged)]
pub enum Content {
    Text(String),
    Parts(Vec<Part>),
}

impl<'de> Deserialize<'de> for Content {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ContentVisitor;

        impl<'de> Visitor<'de> for ContentVisitor {
            type Value = Content;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a string or an array of content parts")
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Content, E> {
                Ok(Content::Text(v.to_owned()))
            }

            fn visit_string<E: de::Error>(self, v: String) -> Result<Content, E> {
                Ok(Content::Text(v))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Content, A::Error> {
                Vec::deserialize(de::value::SeqAccessDeserializer::new(seq)).map(Content::Parts)
            }
        }

        deserializer.deserialize_any(ContentVisitor)
    }
}

/// A content part sent by a client. `data` is base64.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Part {
    Text {
        text: String,
    },
    Image {
        media_type: String,
        data: String,
    },
    File {
        name: String,
        media_type: String,
        data: String,
    },
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use serde_json::json;

    use super::*;
    use crate::protocol::DecodeError;
    use crate::protocol::tests::{request_round_trip, value_round_trip};

    #[test]
    fn every_request_round_trips() {
        for text in [
            r#"{"v":1,"kind":"req","id":"h","type":"hello","data":{"proto":[1],"token":"cta_00ff","client":{"name":"keel","version":"0.3.0"},"deltas":false}}"#,
            r#"{"v":1,"kind":"req","id":"c","type":"session.create","data":{"provider":"anthropic","model":"claude-sonnet-5-5","effort":"medium","system":{"mode":"append","text":"Answer in Spanish."},"cwd":"/root/src/app","compaction":false,"subagents":false,"tools":[{"name":"pick_file","description":"Ask the user to pick a file.","input_schema":{"type":"object","properties":{"glob":{"type":"string"}}},"timeout_s":600}],"parent":"s0192f3a1b2c3d4e5f6a7","title":"Fix the build","input":"Fix the failing build","attach":false}}"#,
            r#"{"v":1,"kind":"req","id":"c","type":"session.create","data":{"provider":{"dialect":"chat","base_url":"https://api.deepseek.com","api_key":"sk-test"},"system":{"mode":"replace","text":"Be terse."},"compaction":true,"subagents":true,"tools":[],"input":[{"type":"text","text":"Look at this"},{"type":"image","media_type":"image/png","data":"iVBORw0KGgo="},{"type":"file","name":"notes.txt","media_type":"text/plain","data":"aGk="}],"attach":true}}"#,
            r#"{"v":1,"kind":"req","id":"l","type":"session.list","data":{}}"#,
            r#"{"v":1,"kind":"req","id":"l","type":"session.list","data":{"roots_only":true}}"#,
            r#"{"v":1,"kind":"req","id":"l","type":"session.list","data":{"parent":"s0192f3a1b2c3d4e5f6a7"}}"#,
            r#"{"v":1,"kind":"req","id":"a","type":"session.attach","data":{"session":"s0192f3a1b2c3d4e5f6a7"}}"#,
            r#"{"v":1,"kind":"req","id":"d","type":"session.detach","data":{"session":"s0192f3a1b2c3d4e5f6a7"}}"#,
            r#"{"v":1,"kind":"req","id":"y","type":"session.history","data":{"session":"s0192f3a1b2c3d4e5f6a7","after":200,"limit_bytes":65536}}"#,
            r#"{"v":1,"kind":"req","id":"s","type":"session.send","data":{"session":"s0192f3a1b2c3d4e5f6a7","text":"Now run the tests","provider":"openai","model":"gpt-6-luna","effort":"low"}}"#,
            r#"{"v":1,"kind":"req","id":"s","type":"session.send","data":{"session":"s0192f3a1b2c3d4e5f6a7","content":[{"type":"text","text":"And this"}]}}"#,
            r#"{"v":1,"kind":"req","id":"i","type":"session.interrupt","data":{"session":"s0192f3a1b2c3d4e5f6a7"}}"#,
            r#"{"v":1,"kind":"req","id":"k","type":"session.compact","data":{"session":"s0192f3a1b2c3d4e5f6a7","instructions":"Keep the error messages."}}"#,
            r#"{"v":1,"kind":"req","id":"u","type":"session.update","data":{"session":"s0192f3a1b2c3d4e5f6a7","title":"Build fix","compaction":false}}"#,
            r#"{"v":1,"kind":"req","id":"t","type":"tool.result","data":{"session":"s0192f3a1b2c3d4e5f6a7","call_id":"toolu_01A","result":"README.md"}}"#,
            r#"{"v":1,"kind":"req","id":"t","type":"tool.result","data":{"session":"s0192f3a1b2c3d4e5f6a7","call_id":"toolu_01A","result":[{"type":"text","text":"picked"},{"type":"image","media_type":"image/jpeg","data":"/9j/"}]}}"#,
            r#"{"v":1,"kind":"req","id":"t","type":"tool.result","data":{"session":"s0192f3a1b2c3d4e5f6a7","call_id":"toolu_01A","error":"user closed the dialog"}}"#,
            r#"{"v":1,"kind":"req","id":"e","type":"session.end","data":{"session":"s0192f3a1b2c3d4e5f6a7"}}"#,
            r#"{"v":1,"kind":"req","id":"x","type":"session.delete","data":{"session":"s0192f3a1b2c3d4e5f6a7"}}"#,
        ] {
            request_round_trip(text);
        }
    }

    #[test]
    fn omitted_fields_take_their_defaults() {
        let Request::Hello(hello) =
            Request::decode("hello", json!({"proto": [1]})).expect("minimal hello")
        else {
            unreachable!("decoded as hello");
        };
        assert_eq!(
            hello,
            Hello {
                proto: vec![1],
                token: None,
                client: None,
                deltas: true
            }
        );

        let Request::SessionCreate(create) =
            Request::decode("session.create", json!({})).expect("empty create")
        else {
            unreachable!("decoded as session.create");
        };
        assert!(create.compaction && create.attach);
        assert_eq!(create.subagents, None);
        assert!(create.tools.is_empty());
        assert_eq!(create.provider, None);
        assert_eq!(create.input, None);

        assert_eq!(
            Request::decode("session.history", json!({"session": "s1"})).expect("history"),
            Request::SessionHistory(SessionHistory {
                session: "s1".into(),
                after: 0,
                limit_bytes: 262_144
            })
        );

        let tool: CallbackTool = serde_json::from_value(json!({
            "name": "pick_file", "description": "d", "input_schema": {"type": "object"}
        }))
        .expect("tool without timeout");
        assert_eq!(tool.timeout_s, 300);
    }

    #[test]
    fn null_fields_read_as_absent() {
        let decode = |wire_type, data| Request::decode(wire_type, data).expect("null is absent");
        assert_eq!(
            decode(
                "hello",
                json!({"proto": [1], "token": null, "client": null, "deltas": null})
            ),
            decode("hello", json!({"proto": [1]}))
        );
        assert_eq!(
            decode(
                "session.create",
                json!({"provider": null, "compaction": null, "subagents": null, "tools": null,
                       "input": null, "attach": null})
            ),
            decode("session.create", json!({}))
        );
        assert_eq!(
            decode(
                "session.history",
                json!({"session": "s1", "after": null, "limit_bytes": null})
            ),
            decode("session.history", json!({"session": "s1"}))
        );
        assert_eq!(
            decode("session.list", json!({"parent": null, "roots_only": null})),
            Request::SessionList(SessionList::All)
        );
        let tool: CallbackTool = serde_json::from_value(json!({
            "name": "t", "description": "d", "input_schema": {"type": "object"}, "timeout_s": null
        }))
        .expect("null timeout");
        assert_eq!(tool.timeout_s, 300);
    }

    #[test]
    fn callback_tool_errors_name_the_tool_and_the_field() {
        let timeout = |value: Value| {
            serde_json::from_value::<CallbackTool>(json!({
                "name": "t", "description": "d", "input_schema": {"type": "object"},
                "timeout_s": value
            }))
            .map(|tool| tool.timeout_s)
        };
        for bad in [json!(1.5), json!("300")] {
            let error = timeout(bad).expect_err("not an integer").to_string();
            assert!(error.contains("timeout_s must be an integer"), "{error}");
        }
        let error = Request::decode(
            "session.create",
            json!({"tools": [
                {"name": "a", "description": "d", "input_schema": {"type": "object"}},
                {"name": "b", "input_schema": {"type": "object"}}
            ]}),
        )
        .expect_err("a tool without a description")
        .to_string();
        assert!(
            error.contains("tools[1]: missing field `description`"),
            "{error}"
        );
    }

    #[test]
    fn list_filters_cannot_be_combined() {
        assert_matches!(
            Request::decode("session.list", json!({"parent": "s1", "roots_only": true})),
            Err(DecodeError::Payload(_))
        );
        assert_eq!(
            Request::decode("session.list", json!({"parent": "s1", "roots_only": false}))
                .expect("roots_only false with parent"),
            Request::SessionList(SessionList::Children("s1".into()))
        );
    }

    #[test]
    fn integers_must_be_exact_non_negative_json_integers() {
        let history = |after: Value| {
            Request::decode("session.history", json!({"session": "s1", "after": after}))
        };
        assert!(history(json!((1_u64 << 53) - 1)).is_ok());
        for bad in [json!(1_u64 << 53), json!(-1), json!(1.5)] {
            assert_matches!(history(bad), Err(DecodeError::Payload(_)));
        }
        assert_matches!(
            Request::decode(
                "session.history",
                json!({"session": "s1", "limit_bytes": 1_u64 << 32})
            ),
            Err(DecodeError::Payload(_))
        );
    }

    #[test]
    fn unknown_values_in_request_data_are_rejected() {
        for data in [
            json!({"session": "s1", "text": "a", "effort": "turbo"}),
            json!({"session": "s1", "text": "a", "provider": {"dialect": "gemini", "base_url": "https://x"}}),
        ] {
            assert_matches!(
                Request::decode("session.send", data),
                Err(DecodeError::Payload(_))
            );
        }
        for data in [
            json!({"system": {"mode": "prepend", "text": "t"}}),
            json!({"effort": "turbo"}),
            json!({"provider": {"dialect": "chat", "base_url": "https://x",
                                "capabilities": {"efforts": ["low", "turbo"]}}}),
        ] {
            assert_matches!(
                Request::decode("session.create", data),
                Err(DecodeError::Payload(_))
            );
        }
    }

    #[test]
    fn send_and_tool_result_need_exactly_one_input() {
        for (wire_type, data) in [
            ("session.send", json!({"session": "s1"})),
            (
                "session.send",
                json!({"session": "s1", "text": "a", "content": [{"type": "text", "text": "b"}]}),
            ),
            ("tool.result", json!({"session": "s1", "call_id": "c"})),
            (
                "tool.result",
                json!({"session": "s1", "call_id": "c", "result": "a", "error": "b"}),
            ),
        ] {
            assert_matches!(
                Request::decode(wire_type, data),
                Err(DecodeError::Payload(_))
            );
        }
    }

    #[test]
    fn a_send_is_a_client_message_unless_it_says_event() {
        let origin = |data| serde_json::from_value::<SessionSend>(data).map(|send| send.origin);
        let plain = json!({"session": "s1", "text": "a"});
        assert_eq!(origin(plain).expect("decodes"), Origin::Client);
        let event = json!({"session": "s1", "text": "a", "origin": "event"});
        let send: SessionSend = serde_json::from_value(event.clone()).expect("decodes");
        assert_eq!(send.origin, Origin::Event);
        assert_eq!(serde_json::to_value(send).expect("encodes"), event);
        for data in [
            json!({"session": "s1", "text": "a", "origin": "wake"}),
            json!({"session": "s1", "text": "a", "origin": "operator"}),
            json!({"session": "s1", "content": [{"type": "text", "text": "a"}], "origin": "event"}),
        ] {
            assert!(origin(data).is_err());
        }
    }

    #[test]
    fn content_rejects_unknown_parts_and_other_types() {
        for value in [
            json!([{"type": "omitted", "bytes": 3}]),
            json!([{"type": "audio", "data": ""}]),
            json!(42),
            json!({"type": "text", "text": "a"}),
        ] {
            assert!(
                serde_json::from_value::<Content>(value.clone()).is_err(),
                "{value}"
            );
        }
    }

    #[test]
    fn results_round_trip() {
        value_round_trip::<HelloOk>(
            r#"{"proto":1,"build":"ctx-agent 0.1.0 (x86_64-unknown-linux-musl)","mode":"listen","limits":{"max_frame_bytes":8388608,"max_outstanding_requests":32,"max_queued_inputs":16}}"#,
        );
        for mode in ["connect", "stdio"] {
            value_round_trip::<Mode>(&format!(r#""{mode}""#));
        }
        value_round_trip::<SessionCreateOk>(
            r#"{"session":"s0192f3a1b2c3d4e5f6a7","state":"created"}"#,
        );
        value_round_trip::<SessionSendOk>(r#"{"queued":false}"#);
        value_round_trip::<SessionSendOk>(r#"{"queued":true,"position":2}"#);
        value_round_trip::<SessionListOk>(r#"{"sessions":[]}"#);
        value_round_trip::<SessionHistoryOk>(
            r#"{"items":[],"more":false,"first_item":1,"last_item":214}"#,
        );
    }
}
