//! Transcript records: one JSON object per line, discriminated by `k`.
//!
//! A line is read in two steps: a probe reads `k`, `at` and `id`, then the
//! record type for that kind reads the line. Items are read in full only
//! where their content is needed; the index scan reads the light forms in
//! [`ScanLine`].

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::credentials::CredId;
use super::summary::Summary;
use crate::protocol::{
    CallbackTool, CompactionTrigger, Dialect, Effort, ItemRange, Origin, Reason,
    RetainedClientMessage, SessionState, Stop, TurnStatus, Usage,
};

/// One transcript line.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
    Stripped {
        at: String,
        stripped_through: u64,
    },
    StepOutcome {
        at: String,
        turn: u64,
        step: u64,
        usage: Usage,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        stop: Option<Stop>,
        pending: PendingStepNote,
    },
    TailRepaired {
        at: String,
        discarded_bytes: u64,
    },
    Recovery {
        at: String,
        turn: u64,
        kind: RecoveryKind,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PendingStepNote {
    CutCall,
    OutputLimit,
    EmptyReply,
}

impl PendingStepNote {
    pub(crate) fn for_length(stop: Stop, cut_call: bool, has_calls: bool) -> Option<Self> {
        match stop {
            Stop::Length if cut_call => Some(Self::CutCall),
            Stop::Length if !has_calls => Some(Self::OutputLimit),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecoveryKind {
    GracefulStop,
    GracefulResume,
    Attempt,
}

/// Recovery markers folded into a rotated segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Recovery {
    pub turn: u64,
    pub attempts: u32,
    pub latest: RecoveryKind,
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

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ListenerState {
    #[default]
    Disabled,
    Active(std::net::SocketAddr),
}

impl From<Option<std::net::SocketAddr>> for ListenerState {
    fn from(addr: Option<std::net::SocketAddr>) -> Self {
        addr.map_or(Self::Disabled, Self::Active)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Fingerprint {
    pub(crate) sha256: String,
    pub(crate) file_len: u64,
}

/// Workspace depth and the item id of the last complete skill read set
/// eviction order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Source {
    Skill(u64),
    Workspace(usize),
    Global,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Visibility {
    Rotated,
    Removed,
    #[serde(untagged)]
    Present(Fingerprint),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Instruction {
    pub(crate) source: Source,
    #[serde(rename = "fingerprint", deserialize_with = "read_visibility")]
    pub(crate) state: Visibility,
    /// The last complete read when a discovered instruction also names a skill.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) skill_read: Option<u64>,
    /// Result ids whose combined windows supplied this version.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) windows: Vec<u64>,
}

// Older notes and compactions both used null. A compaction never
// contains a removal, so replay can distinguish the two.
fn read_visibility<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Visibility, D::Error> {
    Ok(Option::<Visibility>::deserialize(d)?.unwrap_or(Visibility::Removed))
}

impl Instruction {
    pub(crate) fn new(source: Source, state: Visibility) -> Self {
        Self {
            source,
            state,
            skill_read: None,
            windows: Vec::new(),
        }
    }

    pub(crate) fn last_read(&self) -> Option<u64> {
        match self.source {
            Source::Skill(id) => Some(id),
            _ => self.skill_read,
        }
    }

    pub(crate) fn with_read(mut self, read: Option<u64>) -> Self {
        if !matches!(self.source, Source::Skill(_)) {
            self.skill_read = read;
        }
        self
    }
}

const MAX_TRACKED_BYTES: usize = 16 << 10;
pub(crate) const MAX_SKILLS: usize = 32;

#[derive(Debug, Default, Clone, PartialEq, Eq, Deserialize)]
#[serde(try_from = "BTreeMap<PathBuf, Instruction>")]
pub struct Told(pub(crate) BTreeMap<PathBuf, Instruction>);

impl TryFrom<BTreeMap<PathBuf, Instruction>> for Told {
    type Error = &'static str;
    fn try_from(entries: BTreeMap<PathBuf, Instruction>) -> Result<Self, Self::Error> {
        let told = Self(entries);
        if told.fits() {
            Ok(told)
        } else {
            Err("instruction metadata exceeds the limit")
        }
    }
}

impl Serialize for Told {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if !self.fits() {
            return Err(serde::ser::Error::custom(
                "instruction metadata exceeds the limit",
            ));
        }
        self.0.serialize(serializer)
    }
}

impl Told {
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(crate) fn fits(&self) -> bool {
        self.0.values().filter(|v| v.last_read().is_some()).count() <= MAX_SKILLS
            && serde_json::to_vec(&self.0).is_ok_and(|bytes| bytes.len() <= MAX_TRACKED_BYTES)
    }

    pub(crate) fn admit(&mut self, path: &Path, file: Instruction) -> bool {
        self.admit_unpinned(path, file, &Self::default())
    }

    fn admit_unpinned(&mut self, path: &Path, file: Instruction, pinned: &Self) -> bool {
        let mut next = self.clone();
        next.0.insert(path.to_owned(), file);
        let mut evicted = Vec::new();
        while !next.fits() {
            let Some((victim, _)) = next
                .0
                .iter()
                .filter(|(key, _)| !pinned.0.contains_key(*key))
                .min_by_key(|(_, v)| v.source)
            else {
                next.0.remove(path);
                break;
            };
            let victim = victim.clone();
            next.0.remove(&victim);
            if victim == path {
                break;
            }
            evicted.push(victim);
        }
        if !next.0.contains_key(path) {
            crate::log::warn(format_args!(
                "instruction tracking limit reached, skipping {}",
                path.display()
            ));
            return false;
        }
        *self = next;
        for victim in evicted {
            crate::log::warn(format_args!(
                "instruction tracking limit reached, dropping {}",
                victim.display()
            ));
        }
        true
    }

    pub(crate) fn apply(&mut self, changes: &Self) {
        for (path, file) in &changes.0 {
            if file.state == Visibility::Removed {
                self.0.remove(path);
            }
        }
        for (path, file) in &changes.0 {
            if file.state != Visibility::Removed {
                self.admit(path, file.clone());
            }
        }
    }

    pub(super) fn apply_read(&mut self, result: &ToolResultRecord) {
        if !result.ok {
            return;
        }
        for (path, file) in &result.told.0 {
            let mut read = file.clone();
            if let Some(old) = self.0.get(path)
                && !matches!(old.source, Source::Skill(_))
            {
                read.source = old.source;
                read.skill_read = Some(result.id);
            }
            if read.windows.is_empty() {
                read.windows.push(result.id);
            }
            self.admit(path, read);
        }
    }

    // A copied tail supplies versions for the identities selected at rotation.
    // Reapplying its historical admissions could evict a surviving skill.
    pub(super) fn restore(&mut self, versions: &Self, read: Option<u64>) {
        for (path, version) in &versions.0 {
            let Some(file) = self.0.get_mut(path) else {
                continue;
            };
            if let Some(id) = read {
                if file.last_read() != Some(id) {
                    continue;
                }
                file.windows.clone_from(&version.windows);
                if file.windows.is_empty() {
                    file.windows.push(id);
                }
            } else {
                let read = file.last_read();
                match (version.source, read) {
                    (Source::Skill(_), Some(id)) => file.source = Source::Skill(id),
                    (Source::Skill(_), None) => {}
                    (source, _) => file.source = source,
                }
                file.skill_read = read.filter(|_| !matches!(file.source, Source::Skill(_)));
                file.windows.clear();
            }
            file.state.clone_from(&version.state);
        }
    }

    pub(super) fn finish_tail(&mut self, initial: &Self) {
        self.0.retain(|_, file| file.state != Visibility::Removed);
        if !self.fits() {
            let mut candidates = std::mem::take(&mut self.0);
            for path in initial.0.keys() {
                if let Some(file) = candidates.remove(path) {
                    self.admit(path, file);
                }
            }
            for (path, file) in candidates {
                self.admit_unpinned(&path, file, initial);
            }
        }
    }

    pub(super) fn check_windows(&mut self, visible: impl Fn(u64) -> bool) {
        for file in self.0.values_mut() {
            if file.windows.iter().any(|&id| !visible(id)) {
                file.state = Visibility::Rotated;
                file.windows.clear();
            }
        }
    }

    // Both inputs are bounded. Apply the limits to their union only once
    // surviving removals and reads have established the visible versions.
    pub(super) fn rotation_candidates(&self, initial: &Self) -> Self {
        let mut base = initial.clone();
        for (path, file) in &self.0 {
            if let Some(original) = initial.0.get(path) {
                if let Some(id) = file.last_read() {
                    base.0
                        .insert(path.clone(), original.clone().with_read(Some(id)));
                }
            } else {
                base.0.insert(
                    path.clone(),
                    Instruction::new(file.source, Visibility::Rotated).with_read(file.last_read()),
                );
            }
        }
        base
    }
}

/// The first line of every segment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Header {
    pub at: String,
    #[serde(default)]
    pub initial_told: Told,
    #[serde(default)]
    pub initial_listener: ListenerState,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_client_id: Option<u64>,
    /// The highest `q` assigned in the session when the segment was
    /// written.
    #[serde(default)]
    pub q: u64,
    /// Per child session, the highest `child_turn` recorded as delivered
    /// when the segment was written.
    #[serde(default)]
    pub delivered: BTreeMap<String, u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recovery: Option<Recovery>,
    #[serde(default)]
    pub stripped_through: u64,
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

impl StateRecord {
    /// A record of `state` with the turn and totals of the last one.
    pub fn next(summary: &Summary, state: SessionState) -> Self {
        Self {
            at: String::new(),
            state,
            turn: summary.turn(),
            reason: None,
            status: None,
            usage: None,
            totals: summary.totals(),
            compact: false,
            wake: true,
        }
    }

    /// The first record of the next turn.
    pub fn turn_start(summary: &Summary, compact: bool) -> Self {
        let mut record = Self::next(summary, SessionState::Running);
        record.turn += 1;
        record.totals.turns = record.totals.turns.saturating_add(1);
        record.compact = compact;
        record
    }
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
    #[serde(default, skip_serializing_if = "Told::is_empty")]
    pub told: Told,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub listener: Option<ListenerState>,
    pub turn: u64,
    pub origin: Origin,
    pub content: Vec<StoredPart>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub for_step: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub continuation: Option<u32>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boot_id: Option<String>,
    /// The profile name, or `inline`.
    pub provider: String,
    pub dialect: Dialect,
    pub base_url: String,
    pub model: String,
    pub parts: Vec<NeutralPart>,
    pub native: Native,
    pub stop: Stop,
    #[serde(default)]
    pub cut_call: bool,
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
        #[serde(default, skip_serializing_if = "Option::is_none")]
        summary: Option<String>,
    },
    ToolCall {
        call_id: String,
        name: String,
        /// The arguments exactly as received.
        args: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolResultRecord {
    pub at: String,
    pub id: u64,
    #[serde(default, skip_serializing_if = "Told::is_empty")]
    pub told: Told,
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
    #[serde(default, skip_serializing_if = "Told::is_empty")]
    pub represented: Told,
    pub turn: u64,
    pub replaces: ItemRange,
    pub summary: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub retained_client_messages: Vec<RetainedClientMessage>,
    pub trigger: CompactionTrigger,
    pub tokens_before: u64,
    pub tokens_after: u64,
    pub provider: String,
    pub model: String,
    /// The number of the last step its turn started before the rewrite; 0
    /// when none.
    #[serde(default)]
    pub turn_step: u64,
    /// Stop of the last completed step, which may precede an overflow resend.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_stop: Option<Stop>,
    #[serde(default)]
    pub turn_continuations: u32,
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
    Stripped,
    StepOutcome,
    TailRepaired,
    Recovery,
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
            b"header" | b"config" | b"meta" | b"state" | b"queued" | b"clear" | b"stripped"
            | b"tail_repaired" | b"recovery" | b"step_outcome" => {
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
            Kind::Stripped | Kind::TailRepaired | Kind::Recovery | Kind::StepOutcome => {
                serde_json::from_slice(line).ok()?
            }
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

    pub(crate) fn into_item(self) -> Option<Item> {
        match self {
            Self::User(r) => Some(Item::User(r)),
            Self::Assistant(r) => Some(Item::Assistant(r)),
            Self::ToolResult(r) => Some(Item::ToolResult(r)),
            Self::Compaction(r) => Some(Item::Compaction(r)),
            _ => None,
        }
    }
}

#[derive(Deserialize)]
struct ScanPart {
    #[serde(rename = "type")]
    kind: String,
}

#[derive(Deserialize)]
pub(super) struct ScanAssistant {
    #[serde(default)]
    parts: Vec<ScanPart>,
    pub(super) turn: u64,
    pub(super) id: u64,
    #[serde(default)]
    pub(super) cred: Option<CredId>,
}

impl ScanAssistant {
    pub(super) fn has_calls(&self) -> bool {
        self.parts.iter().any(|part| part.kind == "tool_call")
    }
}

#[derive(Deserialize)]
pub(super) struct ScanCompaction {
    pub(super) id: u64,
    #[serde(default)]
    pub(super) turn_continuations: u32,
}

/// A line as the index scan reads it, without assistant text or tool output.
pub(super) enum ScanLine {
    Record(Box<Record>),
    Assistant(ScanAssistant),
    Compaction(ScanCompaction),
    Item(u64),
    Clear,
}

impl ScanLine {
    /// The line and its `at`; `None` when it is not a record this build
    /// reads.
    pub(super) fn parse(line: &[u8]) -> Option<(Self, String)> {
        let probe = Probe::read(line)?;
        let scanned = match probe.kind {
            Kind::Assistant => Self::Assistant(serde_json::from_slice(line).ok()?),
            Kind::Compaction => Self::Compaction(serde_json::from_slice(line).ok()?),
            Kind::ToolResult => Self::Item(probe.id?),
            Kind::Clear => Self::Clear,
            kind => Self::Record(Box::new(Record::parse_kind(kind, line)?)),
        };
        Some((scanned, probe.at.into_owned()))
    }
}
