//! The JSONL wire protocol: frame envelope, typed request and event
//! payloads, and the line-delimited framing codec.

use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Defines a typed payload enum keyed by wire type string, with decode from
/// and encode to the untyped `(type, data)` envelope fields.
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
            /// The dotted wire name for this payload's type field.
            pub fn wire_type(&self) -> &'static str {
                match self {
                    $(Self::$variant(_) => $wire,)+
                }
            }

            /// Decodes a typed payload from the envelope's type and data
            /// fields. A `null` data field is treated as an empty object so
            /// payloads with no fields need no data on the wire.
            pub fn decode(
                wire_type: &str,
                data: &serde_json::Value,
            ) -> Result<Self, crate::wire::DecodeError> {
                let empty;
                let data = if data.is_null() {
                    empty = serde_json::Value::Object(serde_json::Map::new());
                    &empty
                } else {
                    data
                };
                match wire_type {
                    $($wire => serde::Deserialize::deserialize(data)
                        .map(Self::$variant)
                        .map_err(crate::wire::DecodeError::Payload),)+
                    other => Err(crate::wire::DecodeError::UnknownType(other.to_owned())),
                }
            }

            /// Serializes the payload into the envelope's data field.
            ///
            /// # Errors
            ///
            /// Returns an error if the payload fails to serialize.
            pub fn to_data(&self) -> Result<serde_json::Value, serde_json::Error> {
                match self {
                    $(Self::$variant(p) => serde_json::to_value(p),)+
                }
            }
        }
    };
}

mod event;
mod framing;
mod request;
mod response;

pub use event::{
    AgentCarry, AgentCompacted, AgentEngine, AgentFinished, AgentInput, AgentModel,
    AgentModelDiverged, AgentReasoning, AgentSource, AgentStarted, AgentStatus, AgentSteered,
    AgentText, ApprovalRequested, BridgeCancel, BridgeChunk, BridgeExec, BridgeOp, BridgeRead,
    BridgeRequest, BridgeWrite, CarryDelivery, CarryElision, ContextUsage, Delivery, DenialKind,
    EngineAttempt, Event, ForkInitiator, ForkMechanism, LockConflict, Log, LoginDone, LoginPrompt,
    Notify, QuestionAsked, QuestionExpired, QuestionOption, QuestionSpec, RateLimited,
    RateLimitedAction, SessionBroken, SessionForked, SessionKit, SessionLineage, SessionProfile,
    SessionResult, SessionState, SessionStateChange, StopCause, TaskPhase, TaskUpdate, TaskUsage,
    ToolCallback, ToolDenied, ToolFinished, ToolOutput, ToolStarted, TurnInterrupted, TurnStarted,
    TurnUsage, Usage,
};
pub use framing::{FrameCodec, FrameReader, FrameWriter, FramingError};
pub use request::{
    AccountAssign, AccountList, AccountLogin, AgentDefinition, ApprovalAnswer, ApprovalMode,
    ApprovalPolicy, ApprovalTimeout, BRIDGE_CHUNK_MAX, BridgeAnswer, BridgeData, BridgePolicy,
    BridgeResult, Caps, ContextBudget, ContextBudgetPolicy, ContextStep, EgressSpec,
    EngineDeathPolicy, EngineHealth, EngineLogin, EngineLogout, EngineModels, EngineStatus,
    EngineUsage, ForkWorkspace, FsList, FsRead, Hello, ImageBuild, ImageFetch, ImageStatus,
    KeyCreate, KeyList, KeyRevoke, KitList, LoginCancel, LoginInput, Policies, ProfileCreate,
    ProfileDelete, ProfileEnv, ProfileList, ProfileSetEnv, QuestionAnswer, QuestionPolicy,
    RESERVED_TOOL_NAMES, RateLimitAction, RateLimitPolicy, Request, SessionAttach, SessionCreate,
    SessionDelete, SessionDetach, SessionFork, SessionInterrupt, SessionKill, SessionList,
    SessionRun, SessionSend, SessionSetProfile, SessionSteer, Shutdown, ToolRegister, ToolResult,
    ToolSpec,
};
pub use response::{
    AccountEntry, AccountIdentity, AccountListOk, AccountLoginOk, EngineBinaryStatus,
    EngineLoginOk, EngineModelsOk, EngineStatusOk, EngineUsageOk, FetchedBinary, FsEntry,
    FsEntryKind, FsListOk, FsReadOk, HelloOk, ImageFetchOk, ImageReport, ImageStatusOk,
    KeyCreateOk, KeyInfo, KeyListOk, KeyRevokeOk, KeySummary, KitListOk, KitRow, KitSurface,
    Lineage, McpSurface, ModelSummary, ProfileAuth, ProfileAuthState, ProfileEnvOk, ProfileListOk,
    ProfileSummary, SessionAttachOk, SessionCreateOk, SessionForkOk, SessionListOk, SessionSendOk,
    SessionSteerOk, SessionSummary, SkillSurface, SteerCapability,
};

/// The protocol version carried in every frame's `v` field.
pub const PROTO_VERSION: u32 = 3;

/// One wire frame, discriminated by its `kind` field.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Frame {
    Req(ReqFrame),
    Res(ResFrame),
    Event(EventFrame),
}

/// A request frame: caller to ctx, answered by a [`ResFrame`] with the
/// same `id`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReqFrame {
    pub v: u32,
    pub id: String,
    pub r#type: String,
    #[serde(default)]
    pub data: Value,
}

impl ReqFrame {
    /// Builds a request frame around a typed request payload.
    ///
    /// # Errors
    ///
    /// Returns an error if the payload fails to serialize.
    pub fn new(id: impl Into<String>, request: &Request) -> Result<Self, serde_json::Error> {
        Ok(Self {
            v: PROTO_VERSION,
            id: id.into(),
            r#type: request.wire_type().to_owned(),
            data: request.to_data()?,
        })
    }
}

/// A response frame, matched to its request by `id`. `error` is present
/// exactly when `ok` is false; a successful response may omit `data`.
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
    /// Builds a successful response.
    pub fn ok(id: impl Into<String>, data: Value) -> Self {
        Self {
            v: PROTO_VERSION,
            id: id.into(),
            ok: true,
            data: Some(data),
            error: None,
        }
    }

    /// Builds a successful response with no data.
    pub fn ok_empty(id: impl Into<String>) -> Self {
        Self {
            v: PROTO_VERSION,
            id: id.into(),
            ok: true,
            data: None,
            error: None,
        }
    }

    /// Builds a failed response.
    pub fn error(id: impl Into<String>, code: ErrorCode, message: impl Into<String>) -> Self {
        Self {
            v: PROTO_VERSION,
            id: id.into(),
            ok: false,
            data: None,
            error: Some(WireError {
                code,
                message: message.into(),
                reason: None,
            }),
        }
    }

    /// Builds a failed response whose error carries a machine-readable
    /// `reason` beside the code.
    pub fn error_with_reason(
        id: impl Into<String>,
        code: ErrorCode,
        message: impl Into<String>,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            v: PROTO_VERSION,
            id: id.into(),
            ok: false,
            data: None,
            error: Some(WireError {
                code,
                message: message.into(),
                reason: Some(reason.into()),
            }),
        }
    }
}

/// An event frame: ctx to caller, ordered per session by `seq`.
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
    /// Builds an event frame around a typed event payload.
    ///
    /// # Errors
    ///
    /// Returns an error if the payload fails to serialize.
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

/// The error carried by a failed response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireError {
    pub code: ErrorCode,
    pub message: String,
    /// A machine-readable marker beside the code; `at_capacity` is its
    /// only defined value. Callers branch on `code` plus `reason`,
    /// never on the message.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// The failure and its source chain as one readable line.
pub fn error_chain(e: &dyn std::error::Error) -> String {
    use std::fmt::Write as _;

    let mut message = e.to_string();
    let mut source = e.source();
    while let Some(cause) = source {
        let _ = write!(message, ": {cause}");
        source = cause.source();
    }
    message
}

/// The closed set of error codes. Messages are unstable; callers branch on
/// codes only.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorCode {
    Stale,
    Unsupported,
    NotFound,
    Invalid,
    Denied,
    Conflict,
    Engine,
    Sandbox,
    Internal,
}

impl ErrorCode {
    /// The wire spelling of the code.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stale => "stale",
            Self::Unsupported => "unsupported",
            Self::NotFound => "not_found",
            Self::Invalid => "invalid",
            Self::Denied => "denied",
            Self::Conflict => "conflict",
            Self::Engine => "engine",
            Self::Sandbox => "sandbox",
            Self::Internal => "internal",
        }
    }
}

impl fmt::Display for ErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Failure to decode a typed payload from an envelope.
///
/// `UnknownType` is not fatal: servers answer such requests with an
/// [`ErrorCode::Unsupported`] error and clients skip such events.
#[derive(Debug)]
pub enum DecodeError {
    UnknownType(String),
    Payload(serde_json::Error),
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownType(t) => write!(f, "unknown wire type {t:?}"),
            Self::Payload(_) => f.write_str("invalid payload"),
        }
    }
}

impl std::error::Error for DecodeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::UnknownType(_) => None,
            Self::Payload(e) => Some(e),
        }
    }
}
