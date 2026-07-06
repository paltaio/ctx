//! Typed response payloads for the requests that answer with data.

use std::collections::BTreeMap;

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
    /// The engine-binary version the session pins, per engine: the
    /// operator's check before deleting a cached version.
    #[serde(default)]
    pub pins: BTreeMap<String, String>,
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

/// Successful `image.status`: the environment image's presence and build
/// label, plus one entry per configured engine at its resolved pin.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageStatusOk {
    pub image: ImageReport,
    pub engines: Vec<EngineBinaryStatus>,
}

/// The environment image's local state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageReport {
    pub present: bool,
    /// The image's `ctx.image.version` label value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

/// One engine binary's cache state at its resolved pin.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineBinaryStatus {
    pub engine: String,
    pub version: String,
    /// Whether the cache holds this version.
    pub present: bool,
}

/// Successful `image.fetch`: the full resolved set, already-cached
/// versions included.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageFetchOk {
    pub fetched: Vec<FetchedBinary>,
}

/// One engine binary the fetch resolved and ensured.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FetchedBinary {
    pub engine: String,
    pub version: String,
}
