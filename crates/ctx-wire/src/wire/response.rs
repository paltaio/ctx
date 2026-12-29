//! Typed response payloads for the requests that answer with data.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use url::Url;

use super::{Delivery, ForkInitiator, ForkMechanism, SessionState, StopCause};
use crate::kits::{McpTransport, ResolvedKit};
use crate::profiles::{AccountOwner, ProfileKind};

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
    /// The steer capability per engine the session can run, verified
    /// against the session's pins. Absent on frames from servers built
    /// before the field existed.
    #[serde(default)]
    pub steer: BTreeMap<String, SteerCapability>,
}

/// One engine's steer capability: the best delivery class the adapter
/// can achieve per target class, not a per-call guarantee - per-call
/// truth is the steer response's `delivery`. Null means `session.steer`
/// answers `unsupported` for that target class. Both keys always ride
/// the wire.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SteerCapability {
    /// The engine's main agent: `injected` or `queued`.
    #[serde(default)]
    pub main: Option<Delivery>,
    /// The engine's native nodes: `injected` or `relayed`.
    #[serde(default)]
    pub native: Option<Delivery>,
}

/// Successful `session.fork`: the new session's id, the boundary the
/// fork resolved to, and the binding it starts under.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionForkOk {
    /// The fork's session id.
    pub session: String,
    /// The resolved conversation-boundary seq in the parent's log.
    pub seq: u64,
    /// The path this fork took, decided at fork time.
    pub mechanism: ForkMechanism,
    /// The engine the fork starts on.
    pub engine: String,
    /// The model the fork starts on.
    pub model: String,
}

/// A fork's ancestry: its parent, the boundary it continued from, and
/// who took the fork.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Lineage {
    /// The parent session's id.
    pub parent: String,
    /// The resolved conversation-boundary seq in the parent's log.
    pub seq: u64,
    pub initiator: ForkInitiator,
}

/// Successful `session.send` or `session.run` carrying `restart`. A
/// request without `restart` answers with no data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionSendOk {
    /// Whether the request issued the cancel to a running turn whose
    /// cancel was not already requested, or cancelled a pending retry.
    /// How the turn settled is on the log: a `turn.interrupted`, or the
    /// turn's normal end when its end report was already in flight, so a
    /// turn that completed by itself stays completed.
    pub interrupted: bool,
}

/// Successful `session.steer`: the delivery class achieved.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionSteerOk {
    pub delivery: Delivery,
    /// Present when the steer carried `restart`, read as
    /// [`SessionSendOk::interrupted`] reads.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interrupted: Option<bool>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_cause: Option<StopCause>,
    pub engine: String,
    /// The engine-binary version the session pins, per engine: the
    /// operator's check before deleting a cached version.
    #[serde(default)]
    pub pins: BTreeMap<String, String>,
    /// The profile each engine runs under, from the session config.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub profiles: BTreeMap<String, String>,
    /// The kit named at create, from the session config; absent for
    /// kit-less sessions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kit: Option<String>,
    /// The session's ancestry; present exactly for forks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lineage: Option<Lineage>,
}

/// Successful `session.attach`: the last persisted seq at attach time.
/// The replayed and live event stream follows this response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionAttachOk {
    pub last_seq: u64,
    /// The session's ancestry; present exactly for forks, from meta, so
    /// it is available even when `after_seq` skips the backfilled
    /// `session.lineage` event.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lineage: Option<Lineage>,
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

/// Successful `account.list`: the accounts visible to the caller,
/// ordered by engine then name, plus the visible profile bindings
/// (profile name to its engine -> account map).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AccountListOk {
    pub accounts: Vec<AccountEntry>,
    pub profiles: BTreeMap<String, BTreeMap<String, String>>,
}

/// One account row in an `account.list` response. A private account
/// outside the caller's reach lists existence only: engine, name,
/// owner, and created, with `kind` and `account` withheld.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AccountEntry {
    pub engine: String,
    pub name: String,
    pub owner: AccountOwner,
    /// RFC 3339 creation instant of the credential directory.
    pub created: String,
    /// How the account authenticates its engine.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<ProfileKind>,
    /// The account identity from the adapter's artifact read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub account: Option<AccountIdentity>,
}

/// An account's identity as the adapter reads it from the credential
/// artifacts - each field present when the artifacts name it,
/// timestamps RFC 3339.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AccountIdentity {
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

/// Successful `fs.list`: one directory level, ordered by name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FsListOk {
    pub entries: Vec<FsEntry>,
}

/// One entry in an `fs.list` response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FsEntry {
    pub name: String,
    pub kind: FsEntryKind,
    /// Byte length for files; 0 for anything else.
    pub size: u64,
    /// RFC 3339 modification instant.
    pub mtime: String,
}

/// What a workspace directory entry is, without following symlinks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FsEntryKind {
    File,
    Dir,
    Symlink,
    Other,
}

/// Successful `fs.read`: one window of the file's bytes, base64. An
/// `offset` at or past the end of the file reads empty with `eof` true.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FsReadOk {
    pub data: String,
    /// Whether the window reached the end of the file.
    pub eof: bool,
    /// The file's byte length at read time.
    pub size: u64,
}

/// Successful `account.login`: the flow id the `login.*` events carry
/// as their `sid`, and the account the flow lands - the minted name
/// when the request named none.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AccountLoginOk {
    pub login: String,
    pub engine: String,
    pub account: String,
}

/// Successful `key.create`: the minted key's public row plus the
/// token, which appears in this response and never again.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyCreateOk {
    pub key: KeyInfo,
    pub token: String,
}

/// A minted key's public fields.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyInfo {
    /// The stable public identifier every management operation uses.
    pub id: String,
    #[serde(default)]
    pub name: Option<String>,
    /// The token's leading characters, useless as secret material.
    pub hint: String,
    pub scopes: Vec<String>,
    #[serde(default)]
    pub profile: Option<String>,
    /// RFC 3339 mint instant.
    pub created: String,
}

/// Successful `key.list`, rows ordered by created then id.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyListOk {
    pub keys: Vec<KeySummary>,
}

/// Successful `key.revoke` that could not end every session of the key.
/// One that ended them all answers with no data.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyRevokeOk {
    /// The sessions that were not killed, or whose sandbox is still there.
    /// They start no turn; revoking the key again tries them again.
    pub failed_sessions: Vec<String>,
}

/// One key row in a `key.list` response: the registry row without its
/// hash. Neither the token nor its hash ever rides the wire.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeySummary {
    pub id: String,
    #[serde(default)]
    pub name: Option<String>,
    pub hint: String,
    pub scopes: Vec<String>,
    #[serde(default)]
    pub profile: Option<String>,
    /// RFC 3339 mint instant.
    pub created: String,
    /// RFC 3339 revocation instant once revoked, else null; revoked
    /// rows stay listed as history.
    #[serde(default)]
    pub revoked: Option<String>,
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

/// Successful `kit.list`, rows ordered by name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KitListOk {
    pub kits: Vec<KitRow>,
}

/// One kit directory. Exactly one of `kit` and `error` is present:
/// broken kits are listed with their failure, not omitted.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KitRow {
    pub name: String,
    /// The resolved, redacted surface; absent when the kit does not
    /// resolve.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kit: Option<KitSurface>,
    /// Why the kit did not resolve; human-readable and unstable, like
    /// every wire error message.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// A kit's capability surface with every literal value redacted to key
/// names: what the kit provides, never what it carries.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KitSurface {
    pub skills: Vec<SkillSurface>,
    pub mcp: Vec<McpSurface>,
    /// Key names of the manifest `[env]` map; the values never ride
    /// the wire.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub env_keys: Vec<String>,
}

/// One skill the kit ships.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillSurface {
    pub name: String,
    /// The engines the skill materializes for; absent means every
    /// engine that supports skills.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engines: Option<Vec<String>>,
}

/// One MCP server the kit declares, redacted to its capability shape.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpSurface {
    pub name: String,
    pub transport: McpTransport,
    /// The endpoint stripped to scheme, host, port, and path; http
    /// only. Userinfo, query, and fragment are removed, since any of
    /// them can carry a credential; a url that fails to parse is
    /// absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// The server program; stdio only. `args` never rides the wire: an
    /// arg vector can embed literal tokens and cannot be redacted by
    /// key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub egress: Vec<String>,
    /// Header names only; http only.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub header_keys: Vec<String>,
    /// Env key names only; stdio only.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub env_keys: Vec<String>,
}

/// The one redaction path from a resolved kit to its wire surface,
/// shared by `kit.list` rows and the `session.kit` event.
impl From<&ResolvedKit> for KitSurface {
    fn from(kit: &ResolvedKit) -> Self {
        Self {
            skills: kit
                .manifest
                .skills
                .iter()
                .map(|skill| SkillSurface {
                    name: skill.name.clone(),
                    engines: skill.engines.clone(),
                })
                .collect(),
            mcp: kit
                .manifest
                .mcp
                .iter()
                .map(|server| McpSurface {
                    name: server.name.clone(),
                    transport: server.transport,
                    url: server.url.as_deref().and_then(stripped_url),
                    command: server.command.clone(),
                    egress: server.egress.clone(),
                    header_keys: server.headers.keys().cloned().collect(),
                    env_keys: server.env.keys().cloned().collect(),
                })
                .collect(),
            env_keys: kit.manifest.env.keys().cloned().collect(),
        }
    }
}

/// Strips a url to scheme, host, port, and path. `None` when it does
/// not parse or cannot shed its credential-capable parts.
fn stripped_url(raw: &str) -> Option<String> {
    let mut url = Url::parse(raw).ok()?;
    url.set_fragment(None);
    url.set_query(None);
    url.set_password(None).ok()?;
    url.set_username("").ok()?;
    Some(url.to_string())
}
