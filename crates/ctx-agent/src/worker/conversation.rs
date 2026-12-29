//! The session's items as the next request renders them, kept in memory
//! for the worker's life: one message per item, with the `clear` records
//! that apply to them, and per item a fixed-size entry that says where its
//! line is and what it costs. Prior compactions index client text by id.

use std::collections::{BTreeMap, HashSet};
use std::ops::Range;
use std::path::{Path, PathBuf};

use crate::protocol::{Dialect, Origin, RetainedClientMessage};
use crate::provider::{CLEARED_RESULT, Estimate, Message, compaction_text, event_text};
use crate::store::{Clear, Item, Line, Loaded, NeutralPart, Record, Rewritten, StoredPart};

/// The kind of an item.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    User {
        client: bool,
        /// A result moved ahead of this input. Compaction keeps both together.
        crossed: bool,
    },
    Assistant,
    ToolResult,
    Compaction,
}

/// An item of the active segment without its content.
#[derive(Debug, PartialEq)]
pub(super) struct Entry {
    pub(super) id: u64,
    pub(super) kind: Kind,
    pub(super) turn: u64,
    /// Where the item's line is in the active segment.
    pub(super) line: Line,
    /// The record before the binding determines attachment costs.
    record: Estimate,
    /// The item's estimate as requests render it.
    estimate: Estimate,
    /// The cost of a tool result with its content cleared.
    cleared: Estimate,
    retained: Box<[RetainedRange]>,
}

#[derive(Debug)]
pub(super) struct Conversation {
    /// The session directory attachment paths are relative to.
    dir: PathBuf,
    /// The items of the active segment in request order.
    entries: Vec<Entry>,
    /// Each item as requests render it.
    messages: Vec<Message>,
    stripped_through: u64,
    /// The dialect for PDF input, or None for the inline text fallback.
    pdf: Option<Dialect>,
    /// The tool results a `clear` record lists.
    cleared: HashSet<u64>,
    clears: Vec<Clear>,
    /// The first changed item and the rewrite id of every clear and
    /// compaction in the active segment.
    rewrites: Vec<(u64, u64)>,
}

/// The cleared placeholder content.
fn placeholder() -> Vec<StoredPart> {
    vec![StoredPart::Text {
        text: CLEARED_RESULT.to_owned(),
    }]
}

#[derive(Debug, PartialEq)]
struct RetainedRange {
    id: u64,
    /// The client text within the rendered compaction message.
    bytes: Range<usize>,
}

enum ClientText<'a> {
    Retained(&'a str),
    Parts(&'a [StoredPart]),
}

impl<'a> ClientText<'a> {
    fn chunks(self) -> impl Iterator<Item = &'a str> + Clone {
        let (prior, parts) = match self {
            Self::Retained(text) => (Some(text), &[][..]),
            Self::Parts(parts) => (None, parts),
        };
        prior.into_iter().chain(parts.iter().flat_map(|part| {
            let label = match part {
                StoredPart::Text { text } => return [text.as_str(), "", ""],
                StoredPart::File { name, .. } if !name.is_empty() => name,
                StoredPart::Image { media_type, .. } | StoredPart::File { media_type, .. } => {
                    media_type
                }
            };
            [
                "[attachment: ",
                &label[..label.floor_char_boundary(128)],
                "]",
            ]
        }))
    }

    fn fit(self, id: u64, remaining: &mut usize, truncate: bool) -> Option<RetainedClientMessage> {
        let heading = RetainedClientMessage::heading_len(id);
        if *remaining <= heading {
            return None;
        }
        let room = *remaining - heading;
        let chunks = self.chunks();
        let len = chunks.clone().map(str::len).sum::<usize>();
        if len > room && !truncate {
            return None;
        }
        let mut text = String::with_capacity(len.min(room));
        for chunk in chunks {
            let left = room - text.len();
            if chunk.len() > left {
                text.push_str(&chunk[..chunk.floor_char_boundary(left)]);
                break;
            }
            text.push_str(chunk);
        }
        if len > 0 && text.is_empty() {
            return None;
        }
        *remaining -= heading + text.len();
        Some(RetainedClientMessage { id, text })
    }
}

impl Conversation {
    /// Only the replaced prefix contributes optional client messages.
    pub(super) fn retain_clients(
        &self,
        tail: usize,
        tokens: u64,
        first_client_id: Option<u64>,
    ) -> Vec<RetainedClientMessage> {
        if tokens == 0 {
            return Vec::new();
        }
        let mut candidates = BTreeMap::new();
        for (entry, message) in self.entries[1..tail].iter().zip(&self.messages[1..tail]) {
            let Message::User(parts) = message else {
                continue;
            };
            match entry.kind {
                Kind::User { client: true, .. } => {
                    candidates.insert(entry.id, ClientText::Parts(parts));
                }
                Kind::Compaction => {
                    let [StoredPart::Text { text }] = parts.as_slice() else {
                        continue;
                    };
                    for prior in &entry.retained {
                        if let Some(value) = text.get(prior.bytes.clone()) {
                            candidates.insert(prior.id, ClientText::Retained(value));
                        }
                    }
                }
                _ => {}
            }
        }

        let mut remaining = Estimate::byte_budget(tokens);
        let first =
            first_client_id.and_then(|id| candidates.remove(&id)?.fit(id, &mut remaining, true));
        let mut selected = Vec::new();
        for (id, text) in candidates.into_iter().rev() {
            if remaining <= RetainedClientMessage::heading_len(0) {
                break;
            }
            if let Some(message) = text.fit(id, &mut remaining, false) {
                selected.push(message);
            }
        }
        selected.extend(first);
        selected.reverse();
        selected
    }

    /// The items of a session as its worker loaded them, each record moved
    /// into its message. The tool results `loaded.cleared` lists render as
    /// the placeholder.
    pub(super) fn from_loaded(dir: &Path, loaded: Loaded) -> Self {
        let Loaded {
            records,
            lines,
            cleared,
            ..
        } = loaded;
        let mut conversation = Self {
            dir: dir.to_owned(),
            entries: Vec::new(),
            messages: Vec::new(),
            stripped_through: loaded.stripped_through,
            pdf: None,
            cleared,
            clears: Vec::new(),
            rewrites: Vec::new(),
        };
        for (record, line) in records.into_iter().zip(lines) {
            if let Record::Clear(clear) = record {
                conversation.note_clear(clear);
                continue;
            }
            let Some(item) = record.into_item() else {
                continue;
            };
            if let Item::Compaction(r) = &item {
                conversation.rewrites.push((r.replaces.from, r.id));
            }
            conversation.add(item, line);
        }
        conversation.mark_rewritten();
        conversation
    }

    pub(super) fn stripped(&self, reduced: bool) -> Vec<bool> {
        if !reduced && self.stripped_through == 0 {
            return Vec::new();
        }
        self.entries
            .iter()
            .map(|entry| reduced || entry.id <= self.stripped_through)
            .collect()
    }

    pub(super) fn set_pdf_input(&mut self, pdf: Option<Dialect>) -> bool {
        if self.pdf == pdf {
            return false;
        }
        self.pdf = pdf;
        for (entry, message) in self.entries.iter_mut().zip(&self.messages) {
            if matches!(entry.kind, Kind::User { .. } | Kind::ToolResult) {
                entry.estimate = message.estimate(
                    &self.dir,
                    entry.record,
                    pdf,
                    entry.id <= self.stripped_through,
                );
            }
        }
        true
    }

    pub(super) fn strip_through(&mut self, id: u64) {
        if id <= self.stripped_through {
            return;
        }
        for (entry, message) in self.entries.iter_mut().zip(&self.messages) {
            if entry.id > self.stripped_through && entry.id <= id {
                entry.estimate = message.estimate(&self.dir, entry.record, self.pdf, true);
            }
        }
        self.stripped_through = id;
    }

    pub(super) fn messages(&self) -> &[Message] {
        &self.messages
    }

    pub(super) fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// Whether an assistant item came from the provider at `base_url`.
    pub(super) fn answered_by(&self, base_url: &str) -> bool {
        self.messages
            .iter()
            .any(|message| matches!(message, Message::Assistant(a) if a.from.base_url == base_url))
    }

    /// Whether a tool result for call `call_id` is among the items.
    pub(super) fn has_result(&self, call_id: &str) -> bool {
        self.messages
            .iter()
            .any(|message| matches!(message, Message::ToolResult(r) if r.call_id == call_id))
    }

    /// The `clear` records of the active segment that list an item from
    /// index `start` on, each keeping only those items.
    pub(super) fn clears_from(&self, start: usize) -> Vec<Clear> {
        let kept: HashSet<u64> = self.entries.iter().skip(start).map(|e| e.id).collect();
        self.clears
            .iter()
            .filter_map(|clear| {
                let items: Vec<u64> = clear
                    .items
                    .iter()
                    .copied()
                    .filter(|id| kept.contains(id))
                    .collect();
                (!items.is_empty()).then(|| Clear {
                    items,
                    ..clear.clone()
                })
            })
            .collect()
    }

    /// The estimate of item `index` as requests render it.
    pub(super) fn estimate(&self, index: usize) -> Estimate {
        self.entries
            .get(index)
            .map(|e| e.estimate)
            .unwrap_or_default()
    }

    /// The estimate of every item.
    pub(super) fn total(&self, reduced: bool) -> Estimate {
        self.group_estimate(0..self.entries.len(), &HashSet::new(), reduced)
    }

    /// Estimate the selected items without changing the live watermark.
    pub(super) fn group_estimate(
        &self,
        indices: Range<usize>,
        cleared: &HashSet<usize>,
        reduced: bool,
    ) -> Estimate {
        let mut total = Estimate::default();
        for index in indices {
            let entry = &self.entries[index];
            total.add(if cleared.contains(&index) {
                entry.cleared
            } else if !reduced || entry.id <= self.stripped_through {
                entry.estimate
            } else {
                self.messages[index].estimate(&self.dir, entry.record, self.pdf, true)
            });
        }
        total
    }

    /// The estimate of item `index` with its content replaced by the clear
    /// placeholder.
    pub(super) fn cleared_estimate(&self, index: usize) -> Estimate {
        self.entries
            .get(index)
            .map(|e| {
                if e.kind == Kind::ToolResult {
                    e.cleared
                } else {
                    e.estimate
                }
            })
            .unwrap_or_default()
    }

    /// Adds an item appended to the transcript at `line` and returns its
    /// estimate.
    pub(super) fn add(&mut self, mut item: Item, line: Line) -> Estimate {
        if let Item::User(r) = &mut item
            && r.origin == Origin::Event
        {
            for part in &mut r.content {
                if let StoredPart::Text { text } = part {
                    *text = event_text(text);
                }
            }
        }
        let id = item.id();
        let cleared = self.cleared.contains(&id);
        let record = Estimate::record(&item, cleared);
        let (kind, turn, cleared_estimate) = match &item {
            Item::User(r) => (
                Kind::User {
                    client: r.origin == Origin::Client,
                    crossed: false,
                },
                r.turn,
                record,
            ),
            Item::Assistant(r) => (Kind::Assistant, r.turn, record),
            Item::ToolResult(r) if cleared => (Kind::ToolResult, r.turn, record),
            Item::ToolResult(r) => (Kind::ToolResult, r.turn, Estimate::record(&item, true)),
            Item::Compaction(r) => (Kind::Compaction, r.turn, record),
        };
        let mut retained = Box::default();
        let mut message = match item {
            Item::User(r) => Message::from(r),
            Item::Assistant(r) => Message::from(r),
            Item::ToolResult(r) => Message::from(r),
            Item::Compaction(r) => {
                let mut text = compaction_text(r.replaces, &r.summary, &[]);
                retained = r
                    .retained_client_messages
                    .iter()
                    .map(|prior| RetainedRange {
                        id: prior.id,
                        bytes: prior.append_to(&mut text),
                    })
                    .collect();
                Message::User(vec![StoredPart::Text { text }])
            }
        };
        if cleared && let Message::ToolResult(result) = &mut message {
            result.content = placeholder();
        }
        let index = match &message {
            Message::ToolResult(r) => self.result_position(turn, &r.call_id, &r.name),
            _ => self.entries.len(),
        };
        let estimate = message.estimate(&self.dir, record, self.pdf, id <= self.stripped_through);
        let entry = Entry {
            id,
            record,
            kind,
            turn,
            line,
            estimate,
            cleared: cleared_estimate,
            retained,
        };
        self.entries.insert(index, entry);
        self.messages.insert(index, message);
        estimate
    }

    /// A repair can be appended after the next step's input. Keep it with
    /// the other results from the same assistant in the request.
    fn result_position(&mut self, turn: u64, id: &str, name: &str) -> usize {
        let end = self.entries.len();
        if !matches!(self.entries.last().map(|e| e.kind), Some(Kind::User { .. })) {
            return end;
        }
        let Some(call) = self.last_assistant() else {
            return end;
        };
        let Message::Assistant(assistant) = &self.messages[call] else {
            return end;
        };
        if self.entries[call].turn != turn
            || !assistant.parts.iter().any(|part| {
                matches!(part, NeutralPart::ToolCall { call_id, name: tool, .. }
                    if call_id == id && tool == name)
            })
        {
            return end;
        }
        let mut index = end;
        while index > call + 1
            && let Kind::User { crossed, .. } = &mut self.entries[index - 1].kind
        {
            index -= 1;
            *crossed = true;
        }
        index
    }

    /// Applies a `clear` record: its results render as the placeholder,
    /// and assistant items produced before it and after its first result
    /// lose bound thinking.
    pub(super) fn clear(&mut self, clear: Clear) {
        let ids: HashSet<u64> = clear.items.iter().copied().collect();
        for (entry, message) in self.entries.iter_mut().zip(&mut self.messages) {
            if entry.kind == Kind::ToolResult
                && ids.contains(&entry.id)
                && !self.cleared.contains(&entry.id)
            {
                entry.record = entry.cleared;
                entry.estimate = entry.cleared;
                if let Message::ToolResult(result) = message {
                    result.content = placeholder();
                }
            }
        }
        self.note_clear(clear);
        self.mark_rewritten();
    }

    /// Records a `clear` record's results as cleared and the rewrite it
    /// makes.
    fn note_clear(&mut self, clear: Clear) {
        self.cleared.extend(clear.items.iter().copied());
        self.rewrites.push((clear.first, clear.rewrite));
        self.clears.push(clear);
    }

    /// The conversation after a rewrite: the context item, the compaction
    /// item, then the items from index `tail` on, at the lines `rewritten`
    /// gives in the new segment, with `clears`, the clear records the
    /// rewrite carried.
    pub(super) fn rewritten(&mut self, tail: usize, rewritten: Rewritten, clears: Vec<Clear>) {
        let Rewritten {
            item: compaction,
            context: context_line,
            compaction: compaction_line,
            tail: lines,
        } = rewritten;
        let entries = self.entries.split_off(tail);
        let messages = self.messages.split_off(tail);
        self.entries.truncate(1);
        self.messages.truncate(1);
        if let Some(context) = self.entries.first_mut() {
            context.line = context_line;
        }
        self.cleared.clear();
        self.rewrites = vec![(compaction.replaces.from, compaction.id)];
        self.clears.clear();
        for clear in clears {
            self.note_clear(clear);
        }
        self.add(Item::Compaction(compaction), compaction_line);
        for ((mut entry, message), line) in entries.into_iter().zip(messages).zip(lines) {
            entry.line = line;
            self.entries.push(entry);
            self.messages.push(message);
        }
        self.mark_rewritten();
    }

    fn mark_rewritten(&mut self) {
        // A copied tail can already be in request order. The ids still
        // show which inputs were written before the repair.
        let mut last_result = 0;
        for (entry, message) in self.entries.iter_mut().zip(&mut self.messages) {
            match &mut entry.kind {
                Kind::Assistant | Kind::Compaction => last_result = 0,
                Kind::ToolResult => last_result = entry.id,
                Kind::User { crossed, .. } => *crossed |= entry.id < last_result,
            }
            if let Message::Assistant(assistant) = message {
                assistant.drop_thinking = self
                    .rewrites
                    .iter()
                    .any(|&(a, r)| a <= entry.id && entry.id < r);
            }
        }
    }

    /// Compaction keeps each assistant with its results and any inputs
    /// written between them. A cut must also be a boundary on disk.
    pub(super) fn groups(&self) -> Vec<Range<usize>> {
        let mut groups: Vec<Range<usize>> = Vec::new();
        for (index, entry) in self.entries.iter().enumerate().skip(1) {
            if matches!(
                entry.kind,
                Kind::ToolResult | Kind::User { crossed: true, .. }
            ) && let Some(group) = groups.last_mut()
                && self.entries[group.start].kind == Kind::Assistant
            {
                group.end = index + 1;
            } else {
                groups.push(index..index + 1);
            }
        }
        groups
    }

    /// The index of the last assistant item.
    fn last_assistant(&self) -> Option<usize> {
        self.entries.iter().rposition(|e| e.kind == Kind::Assistant)
    }

    /// Whether the last assistant item belongs to turn `turn` and has a
    /// tool call: a tool round of that turn is open.
    pub(super) fn open_exchange(&self, turn: u64) -> bool {
        self.last_assistant().is_some_and(|index| {
            self.entries[index].turn == turn
                && match &self.messages[index] {
                    Message::Assistant(a) => a
                        .parts
                        .iter()
                        .any(|p| matches!(p, NeutralPart::ToolCall { .. })),
                    _ => false,
                }
        })
    }

    /// The indices within `within` of the tool results no `clear` record
    /// lists that come before the last assistant item, oldest first.
    /// Results after it have not been sent to the model yet.
    pub(super) fn clear_candidates(&self, within: Range<usize>) -> Vec<usize> {
        let before = self.last_assistant().unwrap_or(0);
        within
            .filter(|&index| index < before)
            .filter(|&index| {
                let entry = &self.entries[index];
                entry.kind == Kind::ToolResult && !self.cleared.contains(&entry.id)
            })
            .collect()
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::protocol::{CompactionTrigger, Dialect, ItemRange, Origin, Stop, Usage};
    use crate::store::{AssistantRecord, CompactionRecord, Native, ToolResultRecord, UserRecord};

    fn user(id: u64, text: &str) -> Record {
        Record::User(UserRecord {
            told: crate::store::Told::default(),
            listener: None,
            for_step: None,
            continuation: None,
            at: String::new(),
            id,
            turn: 1,
            origin: Origin::Client,
            content: vec![StoredPart::Text { text: text.into() }],
            q: Vec::new(),
            child: None,
            child_turn: None,
        })
    }

    pub(in crate::worker) fn result(id: u64, bytes: usize) -> Record {
        Record::ToolResult(ToolResultRecord {
            told: crate::store::Told::default(),
            at: String::new(),
            id,
            turn: 1,
            call_id: format!("c{id}"),
            name: "shell".into(),
            ok: true,
            content: vec![StoredPart::Text {
                text: "x".repeat(bytes),
            }],
            spill: None,
        })
    }

    pub(in crate::worker) fn assistant(id: u64, calls: &[u64]) -> Record {
        Record::Assistant(AssistantRecord {
            cut_call: false,
            boot_id: None,
            at: String::new(),
            id,
            turn: 1,
            step: 1,
            provider: "p".into(),
            dialect: Dialect::Anthropic,
            base_url: "http://127.0.0.1:9".into(),
            model: "m".into(),
            parts: calls
                .iter()
                .map(|c| NeutralPart::ToolCall {
                    call_id: format!("c{c}"),
                    name: "shell".into(),
                    args: "{}".into(),
                })
                .collect(),
            native: Native {
                dialect: Dialect::Anthropic,
                json: serde_json::json!([]),
            },
            stop: Stop::ToolUse,
            usage: Usage::default(),
            cred: None,
        })
    }

    fn text(message: &Message) -> &str {
        let content = match message {
            Message::User(content) => content,
            Message::ToolResult(result) => &result.content,
            Message::Assistant(_) => unreachable!("no assistant message here"),
        };
        match content.as_slice() {
            [StoredPart::Text { text }] => text,
            other => unreachable!("one text part: {other:?}"),
        }
    }

    fn compaction(id: u64) -> Record {
        Record::Compaction(CompactionRecord {
            represented: crate::store::Told::default(),
            at: String::new(),
            id,
            turn: 1,
            replaces: ItemRange { from: 2, to: 4 },
            summary: "did things".into(),
            retained_client_messages: Vec::new(),
            trigger: CompactionTrigger::Auto,
            tokens_before: 10,
            tokens_after: 2,
            provider: "p".into(),
            model: "m".into(),
            turn_continuations: 0,
            turn_stop: None,
            turn_step: 0,
            turn_usage: Usage::default(),
        })
    }

    /// The conversation of `records` as a worker loads them: the `clear`
    /// records read first.
    pub(in crate::worker) fn conversation(records: &[Record]) -> Conversation {
        let cleared = records
            .iter()
            .filter_map(|r| match r {
                Record::Clear(clear) => Some(clear.items.iter().copied()),
                _ => None,
            })
            .flatten()
            .collect();
        let loaded = Loaded {
            records: records.to_vec(),
            lines: vec![Line::default(); records.len()],
            stripped_through: 0,
            cleared,
            skipped: Vec::new(),
        };
        Conversation::from_loaded(Path::new("/nonexistent"), loaded)
    }

    #[test]
    fn duplicate_compaction_ids_keep_distinct_client_ranges() {
        let prior = |id, text: &str| {
            let Record::Compaction(mut item) = compaction(7) else {
                unreachable!()
            };
            item.retained_client_messages.push(RetainedClientMessage {
                id,
                text: text.into(),
            });
            Record::Compaction(item)
        };
        let history = conversation(&[
            user(1, "context"),
            prior(2, "a"),
            prior(3, "a longer message"),
        ]);
        let kept = history.retain_clients(3, 100, Some(2));
        assert_eq!(kept.len(), 2);
        assert_eq!(kept[0].text, "a");
        assert_eq!(kept[1].text, "a longer message");
    }

    #[test]
    fn client_retention_reserves_the_first_id_then_fills_from_the_end() {
        let Record::Compaction(mut prior) = compaction(7) else {
            unreachable!()
        };
        let first = RetainedClientMessage {
            id: 2,
            text: "first".into(),
        };
        prior.retained_client_messages = vec![first.clone(), first.clone()];
        let Record::User(mut event) = user(8, "external") else {
            unreachable!()
        };
        event.origin = Origin::Event;
        let records = [
            user(1, "context"),
            Record::Compaction(prior),
            Record::User(event),
            user(9, "older"),
            user(10, "newer"),
            user(11, "tail"),
        ];
        let history = conversation(&records);
        assert!(history.retain_clients(5, 0, Some(2)).is_empty());
        let newest = RetainedClientMessage {
            id: 10,
            text: "newer".into(),
        };
        assert_eq!(
            history.retain_clients(5, 14, Some(2)),
            [first.clone(), newest.clone()]
        );
        let narrow = conversation(&[
            user(1, "context"),
            user(2, "first"),
            user(9, "x"),
            user(10, "y"),
        ]);
        assert_eq!(
            narrow.retain_clients(4, 12, Some(2)),
            [
                first.clone(),
                RetainedClientMessage {
                    id: 9,
                    text: "x".into()
                }
            ]
        );
        assert_eq!(
            history.retain_clients(5, 500, Some(2)),
            [
                first,
                RetainedClientMessage {
                    id: 9,
                    text: "older".into()
                },
                newest,
            ]
        );
    }

    #[test]
    fn a_first_character_that_does_not_fit_leaves_later_clients_whole() {
        let history = conversation(&[user(1, "context"), user(2, "\u{10000}"), user(3, "stop")]);
        assert_eq!(history.retain_clients(3, 6, Some(2)), []);
    }

    #[test]
    fn without_the_first_client_only_whole_messages_return_in_order() {
        let history = conversation(&[
            user(1, "context"),
            compaction(5),
            user(6, "earlier"),
            user(7, "stop"),
        ]);
        assert_eq!(history.retain_clients(4, 6, Some(2)), []);
        let kept = history.retain_clients(4, 14, Some(2));
        assert_eq!(kept.iter().map(|m| m.id).collect::<Vec<_>>(), [6, 7]);
    }

    #[test]
    fn multipart_retention_truncates_only_the_first_client_at_a_character_boundary() {
        let mut history = conversation(&[user(1, "context")]);
        for id in 2..10 {
            let Record::User(mut input) = user(id, "ab") else {
                unreachable!()
            };
            input.content.push(StoredPart::Image {
                media_type: "image/png".into(),
                file: "image.png".into(),
            });
            input.content.push(StoredPart::Text {
                text: format!("x\u{754c}{}", "y".repeat(2 << 20)),
            });
            history.add(Item::User(input), Line::default());
        }
        assert_eq!(
            history.retain_clients(history.entries().len(), 12, Some(2)),
            [RetainedClientMessage {
                id: 2,
                text: "ab[attachment: image/png]x".into()
            }]
        );
    }

    #[test]
    fn clears_and_compactions_render_as_requests_send_them() {
        let records = [
            user(1, "context"),
            compaction(5),
            result(6, 10),
            result(7, 10),
            Record::Clear(Clear {
                at: String::new(),
                rewrite: 8,
                first: 6,
                items: vec![6],
            }),
            user(8, "next"),
        ];
        let conversation = conversation(&records);
        let messages = conversation.messages();
        assert_eq!(messages.len(), 5);
        assert_eq!(
            text(&messages[1]),
            "[Summary of earlier work in this session; items 2-4 were compacted.]\n\ndid things"
        );
        assert_eq!(text(&messages[2]), CLEARED_RESULT);
        assert_eq!(text(&messages[3]), "x".repeat(10));
        assert_eq!(text(&messages[4]), "next");
        assert_eq!(conversation.estimate(2), conversation.cleared_estimate(2));
        assert_ne!(conversation.estimate(3), conversation.cleared_estimate(3));
    }

    #[test]
    fn a_live_reduction_counts_only_the_older_image_as_text() {
        let image = |id| {
            let Record::User(mut record) = user(id, "") else {
                unreachable!()
            };
            record.content = vec![StoredPart::Image {
                media_type: "image/png".into(),
                file: format!("{id}.png"),
            }];
            Record::User(record)
        };
        let mut history = conversation(&[user(1, "context"), compaction(7), image(5), image(6)]);
        let before = history.total(false).tokens();
        history.strip_through(5);
        assert!(history.total(false).tokens() < before);
        assert!(history.estimate(2).tokens() < history.estimate(3).tokens());
        assert_eq!(history.stripped(false), [true, false, true, false]);
    }

    #[test]
    fn switching_pdf_input_recounts_inline_text_even_after_stripping() {
        let dir = tempfile::tempdir().expect("session");
        let mut bytes = b"%PDF-".to_vec();
        bytes.resize(200 << 10, b'x');
        std::fs::write(dir.path().join("doc"), bytes).expect("file");
        let Record::User(mut input) = user(2, "inspect") else {
            unreachable!()
        };
        input.content.push(StoredPart::File {
            file: "doc".into(),
            media_type: "application/pdf".into(),
            name: "doc.pdf".into(),
        });
        let mut history = conversation(&[user(1, "context")]);
        history.dir = dir.path().to_owned();
        history.add(Item::User(input), Line::default());
        let inline = history.total(false).tokens();
        assert!(inline >= 51_200);
        history.set_pdf_input(Some(Dialect::Anthropic));
        let native = history.total(false).tokens();
        assert!(native < inline);
        history.strip_through(2);
        assert!(history.total(false).tokens() < native);
        history.set_pdf_input(None);
        assert_eq!(history.total(false).tokens(), inline);
    }

    #[test]
    fn groups_keep_each_result_with_its_call() {
        let records = [
            user(1, "context"),
            user(2, "go"),
            assistant(3, &[4, 5]),
            result(4, 10),
            user(6, "note"),
            result(5, 10),
            assistant(7, &[]),
            user(8, "more"),
        ];
        let conversation = conversation(&records);
        assert_eq!(conversation.groups(), [1..2, 2..6, 6..7, 7..8]);
        assert_eq!(conversation.clear_candidates(1..8), [3, 4]);
        assert_eq!(text(&conversation.messages()[5]), "note");
    }

    #[test]
    fn late_results_keep_their_estimates_and_compaction_boundaries() {
        let mut records = [
            user(1, "context"),
            assistant(2, &[3, 6]),
            result(3, 10),
            user(4, "first"),
            user(5, "second"),
            result(6, 500),
            user(7, "later"),
            assistant(8, &[]),
        ];
        let mut loaded = conversation(&records);
        records[3..6].rotate_right(1);
        let ordered = conversation(&records);
        assert_eq!(loaded.entries(), ordered.entries());
        assert_eq!(loaded.messages(), ordered.messages());
        assert_eq!(loaded.total(false), ordered.total(false));
        assert_eq!(loaded.groups(), [1..6, 6..7, 7..8]);
        assert_eq!(loaded.groups(), ordered.groups());
        assert_eq!(loaded.entries()[3].id, 6);
        assert_eq!(loaded.estimate(3), ordered.estimate(3));
        loaded.clear(Clear {
            at: String::new(),
            rewrite: 9,
            first: 6,
            items: vec![6],
        });
        assert_eq!(text(&loaded.messages()[3]), CLEARED_RESULT);
        assert_eq!(loaded.estimate(3), ordered.cleared_estimate(3));
        assert_eq!(text(&loaded.messages()[4]), "first");
        assert_eq!(text(&loaded.messages()[5]), "second");
    }

    #[test]
    fn results_after_the_last_assistant_item_are_never_clear_candidates() {
        let records = [
            user(1, "context"),
            assistant(2, &[3]),
            result(3, 10),
            assistant(4, &[5]),
            result(5, 10),
        ];
        let conversation = conversation(&records);
        assert_eq!(conversation.clear_candidates(1..5), [2]);
        assert!(conversation.open_exchange(1));
        assert!(!conversation.open_exchange(2));
    }

    #[test]
    fn a_clear_carried_into_a_rewrite_keeps_only_its_tail_ids() {
        let records = [
            user(1, "context"),
            assistant(2, &[3]),
            result(3, 10),
            assistant(4, &[5]),
            result(5, 10),
            Record::Clear(Clear {
                at: "2026-10-21T10:00:00.000Z".into(),
                rewrite: 6,
                first: 3,
                items: vec![3, 5],
            }),
            assistant(6, &[]),
        ];
        let conversation = conversation(&records);
        assert_eq!(
            conversation.clears_from(3),
            [Clear {
                at: "2026-10-21T10:00:00.000Z".into(),
                rewrite: 6,
                first: 3,
                items: vec![5],
            }]
        );
        assert!(conversation.clears_from(5).is_empty());
    }

    #[test]
    fn a_clear_drops_bound_thinking_from_the_items_it_changed() {
        let records = [
            user(1, "context"),
            assistant(2, &[3]),
            result(3, 10),
            assistant(4, &[5]),
            result(5, 10),
            Record::Clear(Clear {
                at: String::new(),
                rewrite: 6,
                first: 3,
                items: vec![3],
            }),
            assistant(6, &[]),
        ];
        let conversation = conversation(&records);
        let dropped: Vec<bool> = conversation
            .messages()
            .iter()
            .filter_map(|m| match m {
                Message::Assistant(a) => Some(a.drop_thinking),
                _ => None,
            })
            .collect();
        assert_eq!(dropped, [false, true, false]);
    }

    fn item(record: Record) -> Item {
        record.into_item().expect("an item record")
    }

    /// A new session with no input.
    fn session(sup: &crate::store::SupervisorLock) -> String {
        use crate::store::{NewProvider, NewSession, StoredSystem, StoredSystemMode};

        sup.create_session(NewSession {
            initial_told: crate::store::Told::default(),
            initial_listener: crate::store::ListenerState::default(),
            parent: None,
            root: None,
            depth: 0,
            cwd: "/root/src/app".into(),
            provider: NewProvider::Profile("anthropic".into()),
            model: "claude-sonnet-5-5".into(),
            effort: None,
            system: StoredSystem {
                mode: StoredSystemMode::Default,
                text: None,
            },
            compaction: true,
            subagents: false,
            tools: Vec::new(),
            title: None,
            context: "<environment>\n</environment>".into(),
            input: None,
        })
        .expect("session is created")
        .summary
        .session()
        .to_owned()
    }

    #[test]
    fn a_rewritten_conversation_equals_the_one_loaded_from_the_new_segment() {
        use crate::store::{
            NewCompaction, StateDir, SupervisorLock, SupervisorMode, TailRecord, WorkerSession,
        };

        let _forks = crate::FORKS
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tmp = tempfile::tempdir().expect("temp dir");
        let sup = SupervisorLock::acquire(
            StateDir::new(tmp.path().join("state")),
            SupervisorMode::Serve,
        )
        .expect("state directory locks");
        let sid = session(&sup);
        let (mut session, loaded) = WorkerSession::open(sup.state(), &sid).expect("worker");
        let mut conversation = Conversation::from_loaded(session.dir(), loaded);
        let append = |session: &mut WorkerSession, conversation: &mut Conversation, r: Record| {
            let item = session.append_item(item(r)).expect("item");
            conversation.add(item, session.last_line());
        };
        let mut event = user(8, "note");
        if let Record::User(r) = &mut event {
            r.origin = Origin::Event;
        }
        for record in [
            user(2, "go"),
            assistant(3, &[4, 5]),
            result(4, 300),
            result(5, 30),
            assistant(6, &[7]),
            result(7, 500),
            event,
        ] {
            append(&mut session, &mut conversation, record);
        }
        let clear = session.append_clear(4, vec![4, 7]).expect("clear");
        conversation.clear(clear);
        append(&mut session, &mut conversation, assistant(9, &[]));

        let tail = 5;
        let clears = conversation.clears_from(tail);
        let records = conversation.entries()[tail..]
            .iter()
            .map(|entry| TailRecord::Item {
                id: entry.id,
                line: entry.line,
            })
            .chain(clears.iter().cloned().map(TailRecord::Clear))
            .collect();
        let rewritten = session
            .rewrite(
                NewCompaction {
                    turn: 1,
                    replaces: ItemRange { from: 2, to: 5 },
                    summary: "did things".into(),
                    retained_client_messages: Vec::new(),
                    trigger: CompactionTrigger::Auto,
                    tokens_before: 10,
                    tokens_after: 2,
                    provider: "p".into(),
                    model: "m".into(),
                    turn_continuations: 0,
                    turn_stop: None,
                    turn_step: 0,
                    turn_usage: Usage::default(),
                },
                records,
            )
            .expect("rewrite");
        conversation.rewritten(tail, rewritten, clears);
        append(&mut session, &mut conversation, user(11, "after"));
        drop(session);

        let (session, loaded) = WorkerSession::open(sup.state(), &sid).expect("worker reopens");
        let reloaded = Conversation::from_loaded(session.dir(), loaded);
        assert_eq!(
            conversation
                .entries()
                .iter()
                .map(|e| e.id)
                .collect::<Vec<_>>(),
            [1, 10, 6, 7, 8, 9, 11]
        );
        assert_eq!(conversation.entries(), reloaded.entries());
        assert_eq!(conversation.messages(), reloaded.messages());
        assert_eq!(conversation.clears_from(0), reloaded.clears_from(0));
        assert_eq!(text(&conversation.messages()[3]), CLEARED_RESULT);
        assert_eq!(text(&conversation.messages()[4]), event_text("note"));
    }
}
