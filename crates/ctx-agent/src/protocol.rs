//! The client protocol: one JSON object per frame, discriminated by `kind`.
//!
//! Frames parse in two steps. The envelope parses first, keeping `type`
//! and `data` raw, so a request with an unknown type can still be answered
//! under its id; [`Request::decode`] and [`Event::decode`] then read the
//! typed payload.
//!
//! Closed value sets that only the server sends have an `Unknown` variant
//! that reads any value this build does not know, so a newer server does
//! not break an older reader. Value sets in request data have none: an
//! unknown value there fails the request `invalid`.

use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::Value;

macro_rules! wire_enum {
    (
        $(#[$meta:meta])*
        $name:ident {
            $($wire:literal => $variant:ident($payload:ty),)+
        }
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone, PartialEq)]
        pub enum $name {
            $($variant($payload),)+
        }

        impl $name {
            /// The dotted name carried in the envelope's `type` field.
            pub fn wire_type(&self) -> &'static str {
                match self {
                    $(Self::$variant(_) => $wire,)+
                }
            }

            /// Decodes a typed payload from the envelope's `type` and
            /// `data` fields. Absent or `null` data reads as an empty
            /// object; any other non-object data is a payload error.
            pub fn decode(
                wire_type: &str,
                data: serde_json::Value,
            ) -> Result<Self, crate::protocol::DecodeError> {
                let data = crate::protocol::object_data(data)?;
                match wire_type {
                    $($wire => serde::Deserialize::deserialize(data)
                        .map(Self::$variant)
                        .map_err(crate::protocol::DecodeError::Payload),)+
                    other => Err(crate::protocol::DecodeError::UnknownType(other.to_owned())),
                }
            }

            /// Serializes the payload into the envelope's `data` field.
            pub fn to_data(&self) -> Result<serde_json::Value, serde_json::Error> {
                match self {
                    $(Self::$variant(payload) => serde_json::to_value(payload),)+
                }
            }
        }
    };
}

mod error;
mod event;
mod field;
mod history;
mod provider;
mod request;
mod session;

pub use error::{ErrorCode, ErrorReason, WireError};
pub use event::{
    AgentCompacted, AgentHello, AgentModel, AgentReasoning, AgentText, ChildFinished, ChildStarted,
    ContextUsageReport, Elision, EngineRestart, Event, ItemAdded, Log, LogLevel, ProviderRetrying,
    RateLimitAction, RateLimited, RetryReason, SessionDeleted, SessionStateChanged, ToolCallback,
    ToolFinished, ToolOutput, ToolStarted, TurnCause, TurnError, TurnFinished, TurnInterrupted,
    TurnStarted, TurnStatus, UsageReport,
};
pub(crate) use field::MAX_SAFE_INTEGER;
pub use history::{
    AssistantItem, AssistantPart, CompactionItem, CompactionTrigger, HistoryItem, ItemPart,
    ItemRange, Origin, RetainedClientMessage, Stop, ToolResultItem, UserItem,
};
pub(crate) use provider::header_names;
pub use provider::{
    Auth, CacheMode, Capabilities, ChatTools, Dialect, InlineProvider, MaxTokensField,
    ProviderSpec, ReasoningEcho, Secret, SystemRole, Thinking, ThinkingOff,
};
pub use request::{
    CallbackTool, ClientInfo, Content, Effort, Hello, HelloOk, Limits, Mode, Part, Request,
    SessionCompact, SessionCreate, SessionCreateOk, SessionHistory, SessionHistoryOk, SessionList,
    SessionListOk, SessionSend, SessionSendOk, SessionTarget, SessionUpdate, SystemMode,
    SystemPrompt, ToolOutcome, ToolResult,
};
pub use session::{
    ContextUsage, Inflight, InflightTool, PendingCallback, Reason, SessionRow, SessionState,
    Snapshot, Usage,
};

/// The value of every frame's `v` field.
pub const PROTO_VERSION: u32 = 1;

/// One frame, discriminated by its `kind` field.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Frame {
    Req(ReqFrame),
    Res(ResFrame),
    Event(EventFrame),
}

/// A request, answered by a [`ResFrame`] with the same `id`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReqFrame {
    pub v: u32,
    /// Client-chosen, 1 to 64 bytes.
    pub id: String,
    pub r#type: String,
    #[serde(default)]
    pub data: Value,
}

impl ReqFrame {
    pub fn new(id: impl Into<String>, request: &Request) -> Result<Self, serde_json::Error> {
        Ok(Self {
            v: PROTO_VERSION,
            id: id.into(),
            r#type: request.wire_type().to_owned(),
            data: request.to_data()?,
        })
    }
}

/// A response. `error` is present exactly when `ok` is false; a
/// successful response may omit `data`. `id` is `""` for errors with no
/// addressable request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResFrame {
    pub v: u32,
    pub id: String,
    pub ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<WireError>,
}

impl ResFrame {
    /// A successful response; `None` omits `data`.
    pub fn ok(id: impl Into<String>, data: Option<Value>) -> Self {
        Self {
            v: PROTO_VERSION,
            id: id.into(),
            ok: true,
            data,
            error: None,
        }
    }

    pub fn err(id: impl Into<String>, error: WireError) -> Self {
        Self {
            v: PROTO_VERSION,
            id: id.into(),
            ok: false,
            data: None,
            error: Some(error),
        }
    }
}

/// A successful response serialized straight from its typed result: the
/// same JSON as a [`Frame::Res`] whose `data` holds that result.
#[derive(Debug, Serialize)]
pub struct OkFrame<'a, T> {
    kind: &'static str,
    v: u32,
    id: &'a str,
    ok: bool,
    data: &'a T,
}

impl<'a, T: Serialize> OkFrame<'a, T> {
    pub fn new(id: &'a str, data: &'a T) -> Self {
        Self {
            kind: "res",
            v: PROTO_VERSION,
            id,
            ok: true,
            data,
        }
    }
}

/// An event. `sid` is `""` for events not tied to a session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EventFrame {
    pub v: u32,
    pub sid: String,
    pub seq: u64,
    pub r#type: String,
    #[serde(default)]
    pub data: Value,
}

impl EventFrame {
    pub fn new(sid: impl Into<String>, seq: u64, event: &Event) -> Result<Self, serde_json::Error> {
        Ok(Self {
            v: PROTO_VERSION,
            sid: sid.into(),
            seq,
            r#type: event.wire_type().to_owned(),
            data: event.to_data()?,
        })
    }
}

/// Failure to read a typed payload out of an envelope.
///
/// An unknown request type is answered `unsupported`; an unknown event
/// type is skipped. A payload that does not match its type is `invalid`,
/// and its message already carries the serde error, so it has no source.
#[derive(Debug)]
pub enum DecodeError {
    UnknownType(String),
    Payload(serde_json::Error),
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownType(t) => write!(f, "unknown type {t:?}"),
            Self::Payload(e) => write!(f, "invalid data: {e}"),
        }
    }
}

impl std::error::Error for DecodeError {}

/// Reads absent or `null` data as an empty object; any other non-object
/// data is a payload error.
fn object_data(data: Value) -> Result<Value, DecodeError> {
    match data {
        Value::Null => Ok(Value::Object(serde_json::Map::new())),
        Value::Object(_) => Ok(data),
        _ => Err(DecodeError::Payload(serde::de::Error::custom(
            "data must be an object",
        ))),
    }
}

/// Decodes the `data` of a frame whose type the caller already knows, by
/// the rules of [`Request::decode`].
pub(crate) fn decode_data<T: serde::de::DeserializeOwned>(data: Value) -> Result<T, DecodeError> {
    T::deserialize(object_data(data)?).map_err(DecodeError::Payload)
}

/// The default of a boolean field that is written only when false.
pub(crate) fn yes() -> bool {
    true
}

/// Whether a boolean field written only when false is left out.
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde passes skipped fields by reference"
)]
pub(crate) fn is_yes(value: &bool) -> bool {
    *value
}

/// A count as the `u32` the wire carries.
pub(crate) fn count(n: usize) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}

/// The wire name of a unit enum value, such as a state or a reason.
pub(crate) fn wire_name(value: &impl Serialize) -> String {
    match serde_json::to_value(value) {
        Ok(Value::String(name)) => name,
        _ => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use serde_json::json;

    use super::*;

    fn parse(text: &str) -> Value {
        serde_json::from_str(text).expect("test JSON should parse")
    }

    #[test]
    fn an_ok_frame_is_a_response_frame() {
        let data = SessionCreateOk {
            session: "s0192f3a1b2c3d4e5f6a7".into(),
            state: SessionState::Created,
        };
        let typed = serde_json::to_string(&OkFrame::new("c1", &data)).expect("encodes");
        let value = serde_json::to_value(&data).expect("encodes");
        let framed =
            serde_json::to_string(&Frame::Res(ResFrame::ok("c1", Some(value)))).expect("encodes");
        assert_eq!(typed, framed);
    }

    /// Parses a request frame, decodes and re-encodes its payload, checks
    /// the JSON came back unchanged and returns the typed request.
    pub(super) fn request_round_trip(text: &str) -> Request {
        let value = parse(text);
        let Frame::Req(frame) = serde_json::from_value(value.clone()).expect("frame should parse")
        else {
            unreachable!("test input is a request frame");
        };
        let request = Request::decode(&frame.r#type, frame.data).expect("request should decode");
        let encoded = ReqFrame::new(frame.id, &request).expect("request should encode");
        let out = serde_json::to_value(Frame::Req(encoded)).expect("frame should serialize");
        assert_eq!(out, value, "request {text}");
        request
    }

    pub(super) fn event_round_trip(text: &str) -> Event {
        let value = parse(text);
        let Frame::Event(frame) =
            serde_json::from_value(value.clone()).expect("frame should parse")
        else {
            unreachable!("test input is an event frame");
        };
        let event = Event::decode(&frame.r#type, frame.data).expect("event should decode");
        let encoded = EventFrame::new(frame.sid, frame.seq, &event).expect("event should encode");
        let out = serde_json::to_value(Frame::Event(encoded)).expect("frame should serialize");
        assert_eq!(out, value, "event {text}");
        event
    }

    /// Deserializes `T` from JSON text and checks it serializes back to
    /// the same JSON value.
    pub(super) fn value_round_trip<T>(text: &str) -> T
    where
        T: Serialize + for<'de> Deserialize<'de>,
    {
        let value = parse(text);
        let typed: T = serde_json::from_value(value.clone()).expect("value should deserialize");
        let out = serde_json::to_value(&typed).expect("value should serialize");
        assert_eq!(out, value, "value {text}");
        typed
    }

    #[test]
    fn envelope_examples_round_trip() {
        for text in [
            r#"{"v":1,"kind":"req","id":"c1","type":"session.create","data":{}}"#,
            r#"{"v":1,"kind":"event","sid":"s0192f3a1b2c3d4e5f6a7","seq":42,"type":"tool.started","data":{}}"#,
        ] {
            value_round_trip::<Frame>(text);
        }
        for (text, frame) in [
            (
                r#"{"v":1,"kind":"res","id":"c1","ok":true,"data":{"session":"s0192f3a1b2c3d4e5f6a7"}}"#,
                ResFrame::ok("c1", Some(json!({"session": "s0192f3a1b2c3d4e5f6a7"}))),
            ),
            (
                r#"{"v":1,"kind":"res","id":"c2","ok":false,"error":{"code":"not_found","message":"no such session"}}"#,
                ResFrame::err(
                    "c2",
                    WireError {
                        code: ErrorCode::NotFound,
                        message: "no such session".into(),
                        reason: None,
                    },
                ),
            ),
            (
                r#"{"v":1,"kind":"res","id":"c3","ok":true}"#,
                ResFrame::ok("c3", None),
            ),
            (
                r#"{"v":1,"kind":"res","id":"","ok":false,"error":{"code":"denied","message":"at capacity","reason":"at_capacity"}}"#,
                ResFrame::err(
                    "",
                    WireError {
                        code: ErrorCode::Denied,
                        message: "at capacity".into(),
                        reason: Some(ErrorReason::AtCapacity),
                    },
                ),
            ),
        ] {
            assert_eq!(value_round_trip::<Frame>(text), Frame::Res(frame), "{text}");
        }
    }

    #[test]
    fn data_must_be_an_object_or_absent() {
        for data in [json!([{"session": "s1"}]), json!("s1"), json!(1)] {
            assert_matches!(
                Request::decode("session.attach", data),
                Err(DecodeError::Payload(_))
            );
        }
    }

    #[test]
    fn payload_errors_carry_the_serde_message() {
        let err = Request::decode("session.attach", json!({})).expect_err("session is required");
        assert_eq!(err.to_string(), "invalid data: missing field `session`");
    }

    #[test]
    fn unknown_request_type_is_distinct_from_bad_data() {
        assert_matches!(
            Request::decode("session.fork", json!({})),
            Err(DecodeError::UnknownType(t)) if t == "session.fork"
        );
        assert_matches!(
            Request::decode("session.attach", json!({"session": 7})),
            Err(DecodeError::Payload(_))
        );
        assert_matches!(
            Event::decode("agent.dance", json!({})),
            Err(DecodeError::UnknownType(_))
        );
    }

    #[test]
    fn unknown_fields_are_ignored() {
        let frame: Frame = serde_json::from_value(json!({
            "v": 1, "kind": "req", "id": "c1", "type": "session.attach",
            "data": {"session": "s1", "since": 4}, "trace": "x"
        }))
        .expect("frame with extra fields should parse");
        let Frame::Req(frame) = frame else {
            unreachable!("input is a request frame");
        };
        assert_eq!(
            Request::decode(&frame.r#type, frame.data).expect("extra data fields are ignored"),
            Request::SessionAttach(SessionTarget {
                session: "s1".into()
            })
        );
    }

    #[test]
    fn absent_data_reads_as_an_empty_object() {
        let Frame::Req(frame) =
            serde_json::from_str(r#"{"v":1,"kind":"req","id":"c1","type":"session.list"}"#)
                .expect("frame without data should parse")
        else {
            unreachable!("input is a request frame");
        };
        assert_eq!(
            Request::decode(&frame.r#type, frame.data).expect("absent data should decode"),
            Request::SessionList(SessionList::All)
        );
        assert_eq!(
            Event::decode("session.deleted", Value::Null).expect("session.deleted has no data"),
            Event::SessionDeleted(SessionDeleted {})
        );
    }
}
