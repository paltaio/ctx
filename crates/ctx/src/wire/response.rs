//! Typed response payloads for the requests that answer with data.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::SessionState;
use crate::profiles::ProfileKind;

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
    /// The profile each engine runs under, from the session config.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub profiles: BTreeMap<String, String>,
}

/// Successful `session.attach`: the last persisted seq at attach time.
/// The replayed and live event stream follows this response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionAttachOk {
    pub last_seq: u64,
}

/// Successful `engine.login`: the flow id the `login.prompt` and
/// `login.done` events carry as their `sid`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineLoginOk {
    pub login_id: String,
}

/// Successful `engine.status`: one row per inspected profile - the
/// named one, or every materialized profile of the engine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineStatusOk {
    pub engine: String,
    pub profiles: Vec<ProfileAuth>,
}

/// One profile's authentication state, plus the account identity from
/// the adapter's read - each identity field present when the credential
/// artifacts name it, timestamps RFC 3339.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProfileAuth {
    pub name: String,
    pub status: ProfileAuthState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub email: Option<String>,
    /// The provider's plan name, as the artifacts spell it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan: Option<String>,
    /// The paid-through instant: it advances on each renewal and
    /// freezes into the end date after a cancellation, and the
    /// artifacts cannot distinguish the two.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paid_until: Option<String>,
    /// When the subscription started.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subscribed_since: Option<String>,
}

/// Successful `engine.models`: the models the engine's provider offers
/// the inspected profile.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineModelsOk {
    pub engine: String,
    pub profile: String,
    pub models: Vec<ModelSummary>,
}

/// One model row in an `engine.models` response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelSummary {
    pub id: String,
    /// The provider's human-readable name, when it reports one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_name: Option<String>,
}

/// Successful `engine.usage`: the engine's account usage report for the
/// inspected profile, passed through unnormalized.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EngineUsageOk {
    pub engine: String,
    pub profile: String,
    pub usage: serde_json::Value,
    /// When the report was fetched from the provider, unix milliseconds.
    pub fetched_at: i64,
}

/// The authentication states `engine.status` reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProfileAuthState {
    Authenticated,
    Unauthenticated,
    Expired,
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
    /// How the profile authenticates its engine; a profile without an
    /// env file reads `oauth`.
    #[serde(default)]
    pub kind: ProfileKind,
}

/// Successful `profile.env`: the env map's key names, sorted. The
/// values never appear on the wire.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProfileEnvOk {
    pub keys: Vec<String>,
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
    /// Present but labeled something other than the version this binary
    /// expects; a rebuild is due.
    pub stale: bool,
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
