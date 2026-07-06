//! Typed response payloads for the requests that answer with data.

use serde::{Deserialize, Serialize};

use super::SessionState;

/// Successful `hello`: the selected protocol version and the server build.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HelloOk {
    pub proto: u32,
    pub build: String,
}

/// Successful `session.create`: the new session's id. The session's
/// event stream follows from seq 0, as after an attach.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionCreateOk {
    pub session: String,
}

/// Successful `session.list`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionListOk {
    pub sessions: Vec<SessionSummary>,
}

/// One session row in a `session.list` response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionSummary {
    pub session: String,
    pub state: SessionState,
    pub engine: String,
}

/// Successful `session.attach`: the last persisted seq at attach time.
/// The replayed and live event stream follows this response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionAttachOk {
    pub last_seq: u64,
}

/// Successful `profile.list`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProfileListOk {
    pub profiles: Vec<ProfileSummary>,
}

/// One profile row in a `profile.list` response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProfileSummary {
    pub engine: String,
    pub name: String,
}

/// Successful `image.status`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageStatusOk {
    pub tag: String,
    pub present: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub claude_version: Option<String>,
}
