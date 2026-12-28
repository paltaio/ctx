//! What a session's active segment says about it, folded record by record:
//! binding, state, item and `q` counters, preview, delivered wake-ups and
//! pending inputs. The index rows, the writers and the compaction rewrite
//! all read it.

use std::collections::BTreeMap;

use super::credentials::CredId;
use super::record::{
    Header, NeutralPart, ProviderRef, Record, Recovery, RecoveryKind, ScanLine, StateRecord,
    StoredPart, Totals, UserRecord, first_text,
};
use crate::protocol::{
    AgentModel, Effort, Origin, ProviderSpec, Reason, SessionSend, SessionState, Snapshot, count,
};

/// Scalar values of the first client text kept as a session's preview.
const PREVIEW_CHARS: usize = 120;

/// A `queued` record that no later `user` item consumed and no later
/// `killed` state record cancelled.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingInput {
    pub q: u64,
    pub origin: Origin,
    pub child: Option<String>,
    pub child_turn: Option<u64>,
    /// The binding the input switches to, per field.
    pub provider: Option<ProviderRef>,
    pub model: Option<String>,
    pub effort: Option<Effort>,
    pub(super) cred: Option<CredId>,
}

/// A session binding by reference: provider, model and effort.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BindingRef<'a> {
    pub provider: &'a ProviderRef,
    pub model: &'a str,
    pub effort: Option<Effort>,
}

/// How far a fold of the active segment has read: the header `segment` of
/// the file, the end of the last complete line there that is JSON, and
/// that line's 1-based number. Lines before it never change while the
/// segment is active: writers only append, crash repair cuts only after
/// the last complete JSON line, and a rotation changes the `segment`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct FoldAt {
    pub(super) segment: u64,
    pub(super) offset: u64,
    pub(super) line: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Summary {
    header: Header,
    fold: FoldAt,
    provider: ProviderRef,
    model: String,
    effort: Option<Effort>,
    title: Option<String>,
    compaction: bool,
    last_state: Option<StateRecord>,
    recovery: Option<Recovery>,
    stripped_through: u64,
    turn_continuations: u32,
    pending_outcome: Option<Box<Record>>,
    last_item: u64,
    updated: String,
    preview: Option<String>,
    first_client_id: Option<u64>,
    max_q: u64,
    max_cred: u64,
    delivered: BTreeMap<String, u64>,
    pending: Vec<PendingInput>,
}

impl Summary {
    /// A summary of the header alone, before its line is folded.
    pub(super) fn new(header: Header) -> Self {
        Self {
            fold: FoldAt {
                segment: header.segment,
                offset: 0,
                line: 0,
            },
            provider: header.provider.clone(),
            model: header.model.clone(),
            effort: header.effort,
            title: header.title.clone(),
            compaction: header.compaction,
            last_state: None,
            recovery: header.recovery,
            stripped_through: 0,
            turn_continuations: 0,
            pending_outcome: None,
            last_item: 0,
            updated: header.at.clone(),
            preview: header.preview.clone(),
            first_client_id: header.first_client_id,
            max_q: header.q,
            max_cred: header.provider.cred().map_or(0, CredId::get),
            delivered: header.delivered.clone(),
            pending: Vec::new(),
            header,
        }
    }

    /// The rotation assigns the compaction id after all copied tail items.
    pub(super) fn apply_header_watermark(&mut self, rotation: Option<u64>) -> bool {
        let through = self.header.stripped_through;
        if through == 0 {
            return true;
        }
        if self.header.segment > 1 && rotation.is_some_and(|id| through < id) {
            self.stripped_through = self.stripped_through.max(through);
            return true;
        }
        self.header.stripped_through = 0;
        false
    }

    pub(super) fn accepts(&self, record: &Record) -> bool {
        !matches!(record, Record::Stripped { stripped_through, .. } if *stripped_through > self.last_item)
    }

    pub(super) fn apply(&mut self, record: &Record) {
        match record {
            Record::Header(r) => self.at(&r.at),
            Record::Config(r) => {
                self.at(&r.at);
                self.provider = r.provider.clone();
                self.model.clone_from(&r.model);
                self.effort = r.effort;
                self.note_cred(r.provider.cred());
            }
            Record::Meta(r) => {
                self.at(&r.at);
                if let Some(title) = &r.title {
                    self.title = Some(title.clone());
                }
                if let Some(compaction) = r.compaction {
                    self.compaction = compaction;
                }
            }
            Record::State(r) => {
                self.at(&r.at);
                if r.state == SessionState::Killed {
                    self.pending.clear();
                }
                if !r.state.in_turn() || self.recovery.is_some_and(|rec| rec.turn != r.turn) {
                    self.recovery = None;
                }
                if !r.state.in_turn() || self.last_state.as_ref().is_some_and(|s| s.turn != r.turn)
                {
                    self.turn_continuations = 0;
                    self.pending_outcome = None;
                }
                self.last_state = Some(r.clone());
            }
            Record::Queued(r) => {
                self.at(&r.at);
                self.max_q = self.max_q.max(r.q);
                let cred = r.provider.as_ref().and_then(ProviderRef::cred);
                self.note_cred(cred);
                self.input(r.origin, r.child.as_deref().zip(r.child_turn), &r.content);
                // A fold resumed from its fold position can apply a `queued` record twice.
                if !self.is_pending(r.q) {
                    self.pending.push(PendingInput {
                        q: r.q,
                        origin: r.origin,
                        child: r.child.clone(),
                        child_turn: r.child_turn,
                        provider: r.provider.clone(),
                        model: r.model.clone(),
                        effort: r.effort,
                        cred,
                    });
                }
            }
            Record::User(r) => self.user(r),
            Record::Assistant(r) => {
                let has_calls = r
                    .parts
                    .iter()
                    .any(|p| matches!(p, NeutralPart::ToolCall { .. }));
                self.assistant(r.id, &r.at, r.turn, r.cred, has_calls);
            }
            Record::ToolResult(r) => self.item(r.id, &r.at),
            Record::Compaction(r) => self.compacted(r.id, &r.at, r.turn_continuations),
            Record::StepOutcome { at, turn, .. } => {
                self.at(at);
                if self.state().in_turn() && self.turn() == *turn {
                    self.pending_outcome = Some(Box::new(record.clone()));
                }
            }
            Record::Clear(r) => self.at(&r.at),
            Record::Stripped {
                at,
                stripped_through,
            } => {
                self.at(at);
                self.stripped_through = self.stripped_through.max(*stripped_through);
            }
            Record::TailRepaired { at, .. } => self.at(at),
            Record::Recovery { at, turn, kind } => {
                self.at(at);
                if self.state().in_turn() && self.turn() == *turn {
                    self.recovery = Some(self.next_recovery(*kind));
                }
            }
        }
    }

    pub(super) fn apply_scan(&mut self, line: &ScanLine, at: &str) -> bool {
        match line {
            ScanLine::Record(record) => {
                if !self.accepts(record) {
                    return false;
                }
                self.apply(record);
            }
            ScanLine::Assistant(r) => {
                self.assistant(r.id, at, r.turn, r.cred, r.has_calls());
            }
            ScanLine::Compaction(r) => self.compacted(r.id, at, r.turn_continuations),
            ScanLine::Item(id) => self.item(*id, at),
            ScanLine::Clear => self.at(at),
        }
        true
    }

    fn user(&mut self, r: &UserRecord) {
        if r.origin == Origin::Client {
            self.first_client_id.get_or_insert(r.id);
        }
        // Tail items copied after a compaction predate its counters.
        if r.id > self.last_item && r.turn == self.turn() {
            if let Some(count) = r.continuation {
                self.turn_continuations = count;
            }
            if matches!(self.pending_outcome.as_deref(), Some(Record::StepOutcome { step, .. }) if r.for_step == Some(*step))
            {
                self.pending_outcome = None;
            }
        }
        self.item(r.id, &r.at);
        if let Some(&max) = r.q.iter().max() {
            self.max_q = self.max_q.max(max);
            self.pending.retain(|p| !r.q.contains(&p.q));
        }
        self.input(r.origin, r.child.as_deref().zip(r.child_turn), &r.content);
    }

    fn assistant(&mut self, id: u64, at: &str, turn: u64, cred: Option<CredId>, has_calls: bool) {
        if id > self.last_item && turn == self.turn() {
            self.pending_outcome = None;
            if has_calls {
                self.turn_continuations = 0;
            }
        }
        self.item(id, at);
        self.note_cred(cred);
    }

    fn compacted(&mut self, id: u64, at: &str, count: u32) {
        self.item(id, at);
        self.turn_continuations = count;
    }

    pub(crate) fn turn_continuations(&self) -> u32 {
        self.turn_continuations
    }

    pub(super) fn restore_continuations(&mut self, minimum: u32) {
        self.turn_continuations = self.turn_continuations.max(minimum);
    }

    pub(super) fn pending_outcome(&self) -> Option<&Record> {
        self.pending_outcome.as_deref()
    }

    fn at(&mut self, at: &str) {
        if at > self.updated.as_str() {
            at.clone_into(&mut self.updated);
        }
    }

    /// The wake-up and the preview an input's record carries.
    fn input(&mut self, origin: Origin, wake: Option<(&str, u64)>, content: &[StoredPart]) {
        if let Some((child, turn)) = wake {
            let delivered = self.delivered.entry(child.to_owned()).or_default();
            *delivered = (*delivered).max(turn);
        }
        if self.preview.is_none() && origin == Origin::Client {
            self.preview = first_text(content).map(preview);
        }
    }

    fn item(&mut self, id: u64, at: &str) {
        self.at(at);
        self.last_item = self.last_item.max(id);
    }

    /// Counts the id of an item line that was skipped, so the id is not
    /// assigned again.
    pub(super) fn note_item(&mut self, id: Option<u64>) {
        if let Some(id) = id {
            self.last_item = self.last_item.max(id);
        }
    }

    fn note_cred(&mut self, cred: Option<CredId>) {
        if let Some(cred) = cred {
            self.max_cred = self.max_cred.max(cred.get());
        }
    }

    /// Where the fold of the active segment stopped.
    pub(super) fn fold_at(&self) -> FoldAt {
        self.fold
    }

    /// Records that the fold read the JSON line `line`, which ends at byte
    /// `end`.
    pub(super) fn folded(&mut self, end: u64, line: u64) {
        self.fold.offset = end;
        self.fold.line = line;
    }

    /// Sets `updated` to the current time.
    pub fn touch(&mut self) {
        self.updated = super::now();
    }

    /// The active segment's header.
    pub fn header(&self) -> &Header {
        &self.header
    }

    pub fn session(&self) -> &str {
        &self.header.session
    }

    /// The current binding: the header's, or the latest `config` record's.
    pub fn provider(&self) -> &ProviderRef {
        &self.provider
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    pub fn effort(&self) -> Option<Effort> {
        self.effort
    }

    pub fn title(&self) -> Option<&str> {
        self.title.as_deref()
    }

    pub fn compaction(&self) -> bool {
        self.compaction
    }

    /// `created` until the first `state` record.
    pub fn state(&self) -> SessionState {
        self.last_state
            .as_ref()
            .map_or(SessionState::Created, |s| s.state)
    }

    pub fn reason(&self) -> Option<Reason> {
        self.last_state.as_ref().and_then(|s| s.reason)
    }

    /// The turn of the last `state` record; 0 before the first turn.
    pub fn turn(&self) -> u64 {
        self.last_state.as_ref().map_or(0, |s| s.turn)
    }

    pub fn stripped_through(&self) -> u64 {
        self.stripped_through
    }

    pub fn recovery(&self) -> Option<Recovery> {
        self.recovery
            .filter(|r| self.state().in_turn() && self.turn() == r.turn)
    }

    pub(super) fn next_recovery(&self, kind: RecoveryKind) -> Recovery {
        let attempts = self.recovery().map_or(0, |r| r.attempts);
        Recovery {
            turn: self.turn(),
            attempts: attempts.saturating_add(u32::from(kind == RecoveryKind::Attempt)),
            latest: kind,
        }
    }

    pub fn totals(&self) -> Totals {
        self.last_state
            .as_ref()
            .map_or_else(Totals::default, |s| s.totals)
    }

    pub fn last_state(&self) -> Option<&StateRecord> {
        self.last_state.as_ref()
    }

    /// The highest item id in the active segment.
    pub fn last_item(&self) -> u64 {
        self.last_item
    }

    pub fn next_item_id(&self) -> u64 {
        self.last_item + 1
    }

    /// The greatest `at` of any record, or the time set by
    /// [`Self::touch`].
    pub fn updated(&self) -> &str {
        &self.updated
    }

    pub fn preview(&self) -> Option<&str> {
        self.preview.as_deref()
    }

    pub(crate) fn first_client_id(&self) -> Option<u64> {
        self.first_client_id
    }

    /// The highest `q` assigned in the session.
    pub fn max_q(&self) -> u64 {
        self.max_q
    }

    /// The highest `child_turn` recorded as delivered, per child.
    pub fn delivered(&self) -> &BTreeMap<String, u64> {
        &self.delivered
    }

    /// The attach snapshot as the transcript shows the session.
    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            session: self.session().to_owned(),
            seq: 0,
            state: self.state(),
            turn: self.turn(),
            parent: self.header.parent.clone(),
            provider: self.provider.name().to_owned(),
            model: self.model.clone(),
            effort: self.effort,
            compaction: self.compaction,
            last_item: self.last_item,
            queued: count(self.pending.len()),
            usage: self.totals().usage,
            context: None,
            pending: Vec::new(),
            inflight: None,
        }
    }

    /// Whether the transcript already records the wake-up of `child` for
    /// `child_turn`.
    pub fn is_delivered(&self, child: &str, child_turn: u64) -> bool {
        self.delivered.get(child).is_some_and(|&t| child_turn <= t)
    }

    pub fn pending(&self) -> &[PendingInput] {
        &self.pending
    }

    /// The number of pending inputs from `origin`.
    pub fn pending_from(&self, origin: Origin) -> usize {
        self.pending.iter().filter(|p| p.origin == origin).count()
    }

    /// The binding a send switches the session to; `None` when the send
    /// names no part of one.
    pub fn switch(&self, send: &SessionSend) -> Option<AgentModel> {
        let next = self.next_binding();
        send.changes_binding().then(|| AgentModel {
            agent_id: self.session().to_owned(),
            model: send.model.as_deref().unwrap_or(next.model).to_owned(),
            effort: send.effort.or(next.effort),
            provider: match &send.provider {
                Some(ProviderSpec::Profile(name)) => name.clone(),
                Some(ProviderSpec::Inline(_)) => "inline".to_owned(),
                None => next.provider.name().to_owned(),
            },
        })
    }

    /// The current binding.
    pub fn binding(&self) -> BindingRef<'_> {
        BindingRef {
            provider: &self.provider,
            model: &self.model,
            effort: self.effort,
        }
    }

    /// The binding the next turn starts with: the current one with the
    /// switches of the pending inputs applied in `q` order, the last one
    /// winning per field.
    pub fn next_binding(&self) -> BindingRef<'_> {
        let mut pending: Vec<&PendingInput> = self.pending.iter().collect();
        pending.sort_by_key(|p| p.q);
        let mut binding = self.binding();
        for input in pending {
            if let Some(provider) = &input.provider {
                binding.provider = provider;
            }
            if let Some(model) = &input.model {
                binding.model = model;
            }
            if input.effort.is_some() {
                binding.effort = input.effort;
            }
        }
        binding
    }

    pub(super) fn is_pending(&self, q: u64) -> bool {
        self.pending.iter().any(|p| p.q == q)
    }

    /// The highest `cred` the active segment references.
    pub(super) fn max_cred(&self) -> u64 {
        self.max_cred
    }

    /// Entries a credentials write keeps: the current binding's and the
    /// pending inputs'.
    pub(super) fn referenced_creds(&self) -> impl Iterator<Item = CredId> + '_ {
        self.provider
            .cred()
            .into_iter()
            .chain(self.pending.iter().filter_map(|p| p.cred))
    }
}

pub(super) fn preview(text: &str) -> String {
    text.chars().take(PREVIEW_CHARS).collect()
}
