//! Transcript records: one JSON object per line, discriminated by `k`.
//!
//! A line is read in two steps: a probe reads `k`, `at` and `id`, then the
//! record type for that kind reads the line. Items are read in full only
//! where their content is needed; the index scan reads the light forms in
//! [`ScanLine`].

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::credentials::CredId;
use crate::protocol::{
    CallbackTool, CompactionTrigger, Dialect, Effort, ItemRange, Origin, Reason, SessionState,
    Stop, TurnStatus, Usage,
};

/// One transcript line.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "k", rename_all = "snake_case")]
pub enum Record {
    Header(Header),
    Config(ConfigRecord),
    Meta(Meta),
    State(StateRecord),
    Queued(Queued),
    User(UserRecord),
    Assistant(AssistantRecord),
    ToolResult(ToolResultRecord),
    Clear(Clear),
    Compaction(CompactionRecord),
}

/// The records that carry an item id.
#[derive(Debug, Clone, PartialEq)]
pub enum Item {
    User(UserRecord),
    Assistant(AssistantRecord),
    ToolResult(ToolResultRecord),
    Compaction(CompactionRecord),
}

impl Item {
    pub fn id(&self) -> u64 {
        match self {
            Self::User(r) => r.id,
            Self::Assistant(r) => r.id,
            Self::ToolResult(r) => r.id,
            Self::Compaction(r) => r.id,
        }
    }

    /// Sets the id and the time of an item about to be appended.
    pub(super) fn stamped(mut self, id: u64, at: String) -> Self {
        let (slot, time) = match &mut self {
            Self::User(r) => (&mut r.id, &mut r.at),
            Self::Assistant(r) => (&mut r.id, &mut r.at),
            Self::ToolResult(r) => (&mut r.id, &mut r.at),
            Self::Compaction(r) => (&mut r.id, &mut r.at),
        };
        *slot = id;
        *time = at;
        self
    }
}

impl From<Item> for Record {
    fn from(item: Item) -> Self {
        match item {
            Item::User(r) => Self::User(r),
            Item::Assistant(r) => Self::Assistant(r),
            Item::ToolResult(r) => Self::ToolResult(r),
            Item::Compaction(r) => Self::Compaction(r),
        }
    }
}

/// The first line of every segment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Header {
    pub at: String,
    pub v: u32,
    pub session: String,
    #[serde(default)]
    pub parent: Option<String>,
    pub root: String,
    pub depth: u32,
    pub created: String,
    pub cwd: PathBuf,
    pub provider: ProviderRef,
    pub model: String,
    #[serde(default)]
    pub effort: Option<Effort>,
    pub system: StoredSystem,
    pub compaction: bool,
    pub subagents: bool,
    pub tools: Vec<CallbackTool>,
    #[serde(default)]
    pub title: Option<String>,
    /// 1 in the segment `session.create` writes, one more per rotation.
    pub segment: u64,
    #[serde(default)]
    pub preview: Option<String>,
    /// The highest `q` assigned in the session when the segment was
    /// written.
    #[serde(default)]
    pub q: u64,
    /// Per child session, the highest `child_turn` recorded as delivered
    /// when the segment was written.
    #[serde(default)]
    pub delivered: BTreeMap<String, u64>,
}

/// A provider binding as transcripts store it: never a key.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderRef {
    Profile(String),
    Inline(InlineRef),
}

impl ProviderRef {
    /// The profile name, or `inline`.
    pub fn name(&self) -> &str {
        match self {
            Self::Profile(name) => name,
            Self::Inline(_) => "inline",
        }
    }

    pub fn cred(&self) -> Option<CredId> {
        match self {
            Self::Profile(_) => None,
            Self::Inline(inline) => Some(inline.cred),
        }
    }
}

/// An inline provider; `cred` names its entry in `credentials.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InlineRef {
    pub dialect: Dialect,
    pub base_url: String,
    pub cred: CredId,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredSystem {
    pub mode: StoredSystemMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StoredSystemMode {
    /// The built-in prompt.
    Default,
    Replace,
    Append,
}

/// A binding switch, written at the start of the turn that applies it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfigRecord {
    pub at: String,
    pub provider: ProviderRef,
    pub model: String,
    #[serde(default)]
    pub effort: Option<Effort>,
}

/// A `session.update`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Meta {
    pub at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compaction: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateRecord {
    pub at: String,
    pub state: SessionState,
    pub turn: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<Reason>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<TurnStatus>,
    /// The turn's totals, on a turn end.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    pub totals: Totals,
    /// On the first `running` record of a turn: the turn compacts the
    /// session.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub compact: bool,
    /// False on the `killed` record that ends a turn the parent's
    /// `agent_cancel` ended: that turn end wakes nobody. Written only when
    /// false.
    #[serde(
        default = "crate::protocol::yes",
        skip_serializing_if = "crate::protocol::is_yes"
    )]
    pub wake: bool,
}

/// The session's cumulative turn count and usage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Totals {
    pub turns: u32,
    pub usage: Usage,
}

/// An accepted input not yet consumed by a turn.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Queued {
    pub at: String,
    pub q: u64,
    pub origin: Origin,
    pub content: Vec<StoredPart>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<ProviderRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<Effort>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub child: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub child_turn: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UserRecord {
    pub at: String,
    pub id: u64,
    pub turn: u64,
    pub origin: Origin,
    pub content: Vec<StoredPart>,
    /// The `queued` records this item consumed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub q: Vec<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub child: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub child_turn: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AssistantRecord {
    pub at: String,
    pub id: u64,
    pub turn: u64,
    pub step: u64,
    /// The profile name, or `inline`.
    pub provider: String,
    pub dialect: Dialect,
    pub base_url: String,
    pub model: String,
    pub parts: Vec<NeutralPart>,
    pub native: Native,
    pub stop: Stop,
    pub usage: Usage,
    /// The credentials entry of the inline binding the step ran with;
    /// absent for a profile binding.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cred: Option<CredId>,
}

/// The provider's assistant output, verbatim.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Native {
    pub dialect: Dialect,
    pub json: Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum NeutralPart {
    Text {
        text: String,
    },
    Reasoning {
        dialect: Dialect,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        summary: Option<String>,
        data: Value,
    },
    ToolCall {
        call_id: String,
        name: String,
        /// The arguments exactly as received.
        args: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        extras: Option<Value>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolResultRecord {
    pub at: String,
    pub id: u64,
    pub turn: u64,
    pub call_id: String,
    pub name: String,
    pub ok: bool,
    pub content: Vec<StoredPart>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spill: Option<String>,
}

/// Tool results whose content requests replace with a placeholder.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Clear {
    pub at: String,
    pub rewrite: u64,
    pub first: u64,
    pub items: Vec<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactionRecord {
    pub at: String,
    /// Also the compaction's rewrite id.
    pub id: u64,
    pub turn: u64,
    pub replaces: ItemRange,
    pub summary: String,
    pub trigger: CompactionTrigger,
    pub tokens_before: u64,
    pub tokens_after: u64,
    pub provider: String,
    pub model: String,
    /// The number of the last step its turn started before the rewrite; 0
    /// when none.
    #[serde(default)]
    pub turn_step: u64,
    /// The turn's usage when the rewrite was written.
    #[serde(default)]
    pub turn_usage: Usage,
}

/// A content part as transcripts store it: images and files are named by
/// their path relative to the session directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum StoredPart {
    Text {
        text: String,
    },
    Image {
        media_type: String,
        file: String,
    },
    File {
        name: String,
        media_type: String,
        file: String,
    },
}

/// The first text of a content list.
pub(super) fn first_text(content: &[StoredPart]) -> Option<&str> {
    content.iter().find_map(|part| match part {
        StoredPart::Text { text } => Some(text.as_str()),
        _ => None,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Kind {
    Header,
    Config,
    Meta,
    State,
    Queued,
    User,
    Assistant,
    ToolResult,
    Clear,
    Compaction,
}

impl Kind {
    pub(super) fn is_item(self) -> bool {
        matches!(
            self,
            Self::User | Self::Assistant | Self::ToolResult | Self::Compaction
        )
    }
}

#[derive(Deserialize)]
struct ProbeWire<'a> {
    k: Kind,
    #[serde(borrow)]
    at: Cow<'a, str>,
    #[serde(default)]
    id: Option<u64>,
}

/// What every reader needs from a line before reading its record.
pub(super) struct Probe<'a> {
    pub(super) kind: Kind,
    pub(super) at: Cow<'a, str>,
    /// Present on every item.
    pub(super) id: Option<u64>,
}

impl<'a> Probe<'a> {
    /// `None` for a line that is not JSON, lacks `k` or `at`, has a `k`
    /// this build does not read, or is an item without an id.
    pub(super) fn read(line: &'a [u8]) -> Option<Self> {
        let wire: ProbeWire<'a> = serde_json::from_slice(line).ok()?;
        if wire.k.is_item() && wire.id.is_none() {
            return None;
        }
        Some(Self {
            kind: wire.k,
            at: wire.at,
            id: wire.id,
        })
    }
}

/// The id of an item line whose probe reads, whether or not the rest of
/// the line does.
pub(super) fn item_id(line: &[u8]) -> Option<u64> {
    Probe::read(line)
        .filter(|probe| probe.kind.is_item())
        .and_then(|probe| probe.id)
}

/// What the first bytes of a line say about it, read without parsing the
/// line. Records serialize `k`, then `at`, then `id`, so the lines this
/// build writes read as [`Prefix::Item`] or [`Prefix::Other`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Prefix {
    /// `{"k":"<item kind>","at":"<text>","id":<digits>` then `,` or `}`.
    Item(Kind, u64),
    /// `{"k":"<kind>"` for a kind this build reads that is not an item.
    Other,
    /// Anything else: only the probe can tell.
    Unknown,
}

impl Prefix {
    pub(super) fn read(head: &[u8]) -> Self {
        Self::item(head).unwrap_or(Self::Unknown)
    }

    fn item(head: &[u8]) -> Option<Self> {
        let rest = head.strip_prefix(b"{\"k\":\"")?;
        let end = rest.iter().position(|&b| b == b'"' || b == b'\\')?;
        let (name, rest) = rest.split_at(end);
        let kind = match name {
            b"user" => Kind::User,
            b"assistant" => Kind::Assistant,
            b"tool_result" => Kind::ToolResult,
            b"compaction" => Kind::Compaction,
            b"header" | b"config" | b"meta" | b"state" | b"queued" | b"clear" => {
                return (rest.first() == Some(&b'"')).then_some(Self::Other);
            }
            _ => return None,
        };
        let rest = rest.strip_prefix(b"\",\"at\":\"")?;
        let end = rest.iter().position(|&b| b == b'"' || b == b'\\')?;
        let rest = rest[end..].strip_prefix(b"\",\"id\":")?;
        let digits = rest.iter().take_while(|b| b.is_ascii_digit()).count();
        let text = rest.get(..digits).filter(|d| !d.is_empty())?;
        if text.len() > 1 && text[0] == b'0' {
            return None;
        }
        if !matches!(rest.get(digits), Some(b',' | b'}')) {
            return None;
        }
        let id = text.iter().try_fold(0u64, |id, &b| {
            id.checked_mul(10)?.checked_add(u64::from(b - b'0'))
        })?;
        Some(Self::Item(kind, id))
    }
}

impl Record {
    /// Reads one line; `None` when it is not a record this build reads.
    pub(super) fn parse(line: &[u8]) -> Option<Self> {
        let probe = Probe::read(line)?;
        Self::parse_kind(probe.kind, line)
    }

    pub(super) fn parse_kind(kind: Kind, line: &[u8]) -> Option<Self> {
        let record = match kind {
            Kind::Header => Self::Header(serde_json::from_slice(line).ok()?),
            Kind::Config => Self::Config(serde_json::from_slice(line).ok()?),
            Kind::Meta => Self::Meta(serde_json::from_slice(line).ok()?),
            Kind::State => Self::State(serde_json::from_slice(line).ok()?),
            Kind::Queued => Self::Queued(serde_json::from_slice(line).ok()?),
            Kind::User => Self::User(serde_json::from_slice(line).ok()?),
            Kind::Assistant => Self::Assistant(serde_json::from_slice(line).ok()?),
            Kind::ToolResult => Self::ToolResult(serde_json::from_slice(line).ok()?),
            Kind::Clear => Self::Clear(serde_json::from_slice(line).ok()?),
            Kind::Compaction => Self::Compaction(serde_json::from_slice(line).ok()?),
        };
        Some(record)
    }

    pub(super) fn into_item(self) -> Option<Item> {
        match self {
            Self::User(r) => Some(Item::User(r)),
            Self::Assistant(r) => Some(Item::Assistant(r)),
            Self::ToolResult(r) => Some(Item::ToolResult(r)),
            Self::Compaction(r) => Some(Item::Compaction(r)),
            _ => None,
        }
    }
}

/// A content part as the index scan reads it: only text matters there.
#[derive(Deserialize)]
pub(super) struct ScanPart {
    #[serde(default)]
    text: Option<String>,
}

fn scan_text(content: &[ScanPart]) -> Option<&str> {
    content.iter().find_map(|part| part.text.as_deref())
}

#[derive(Deserialize)]
pub(super) struct ScanQueued {
    pub(super) q: u64,
    pub(super) origin: Origin,
    content: Vec<ScanPart>,
    #[serde(default)]
    pub(super) provider: Option<ProviderRef>,
    #[serde(default)]
    pub(super) model: Option<String>,
    #[serde(default)]
    pub(super) effort: Option<Effort>,
    #[serde(default)]
    pub(super) child: Option<String>,
    #[serde(default)]
    pub(super) child_turn: Option<u64>,
}

impl ScanQueued {
    pub(super) fn text(&self) -> Option<&str> {
        scan_text(&self.content)
    }
}

#[derive(Deserialize)]
pub(super) struct ScanUser {
    pub(super) id: u64,
    pub(super) origin: Origin,
    content: Vec<ScanPart>,
    #[serde(default)]
    pub(super) q: Vec<u64>,
    #[serde(default)]
    pub(super) child: Option<String>,
    #[serde(default)]
    pub(super) child_turn: Option<u64>,
}

impl ScanUser {
    pub(super) fn text(&self) -> Option<&str> {
        scan_text(&self.content)
    }
}

#[derive(Deserialize)]
pub(super) struct ScanAssistant {
    pub(super) id: u64,
    #[serde(default)]
    pub(super) cred: Option<CredId>,
}

/// A line as the index scan reads it. User items keep what the index lists,
/// assistant items their id and `cred`, other items only their id; the
/// records the index folds are read in full.
pub(super) enum ScanLine {
    Header(Box<Header>),
    Config(ConfigRecord),
    Meta(Meta),
    State(StateRecord),
    Queued(ScanQueued),
    User(ScanUser),
    Assistant(ScanAssistant),
    Item(u64),
    Clear,
}

impl ScanLine {
    /// The line and its `at`; `None` when it is not a record this build
    /// reads.
    pub(super) fn parse(line: &[u8]) -> Option<(Self, String)> {
        let probe = Probe::read(line)?;
        let scanned = match probe.kind {
            Kind::Header => Self::Header(serde_json::from_slice(line).ok()?),
            Kind::Config => Self::Config(serde_json::from_slice(line).ok()?),
            Kind::Meta => Self::Meta(serde_json::from_slice(line).ok()?),
            Kind::State => Self::State(serde_json::from_slice(line).ok()?),
            Kind::Queued => Self::Queued(serde_json::from_slice(line).ok()?),
            Kind::User => Self::User(serde_json::from_slice(line).ok()?),
            Kind::Assistant => Self::Assistant(serde_json::from_slice(line).ok()?),
            Kind::ToolResult | Kind::Compaction => Self::Item(probe.id?),
            Kind::Clear => Self::Clear,
        };
        Some((scanned, probe.at.into_owned()))
    }
}
