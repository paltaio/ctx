//! The session's items as the next request renders them, kept in memory
//! for the worker's life, with the token estimate of each and the `clear`
//! records that apply to them.

use std::collections::HashSet;
use std::ops::Range;
use std::path::{Path, PathBuf};

use crate::provider::{CLEARED_RESULT, Estimate, Message, compaction_text, item_estimate};
use crate::store::{Clear, Item, NeutralPart, Record, StoredPart};

#[derive(Debug)]
pub(super) struct Conversation {
    /// The session directory attachment paths are relative to.
    dir: PathBuf,
    /// The items of the active segment in file order.
    items: Vec<Item>,
    /// Each item as requests render it.
    messages: Vec<Message>,
    /// Each item's estimate as requests render it.
    estimates: Vec<Estimate>,
    /// The tool results a `clear` record lists.
    cleared: HashSet<u64>,
    clears: Vec<Clear>,
    /// The first changed item and the rewrite id of every clear and
    /// compaction in the active segment.
    rewrites: Vec<(u64, u64)>,
}

impl Conversation {
    /// The items of the active segment, `clear` records applied.
    pub(super) fn from_records(dir: &Path, records: &[Record]) -> Self {
        let mut conversation = Self {
            dir: dir.to_owned(),
            items: Vec::new(),
            messages: Vec::new(),
            estimates: Vec::new(),
            cleared: HashSet::new(),
            clears: Vec::new(),
            rewrites: Vec::new(),
        };
        for record in records {
            match record {
                Record::User(r) => conversation.push(Item::User(r.clone())),
                Record::Assistant(r) => conversation.push(Item::Assistant(r.clone())),
                Record::ToolResult(r) => conversation.push(Item::ToolResult(r.clone())),
                Record::Compaction(r) => {
                    conversation.rewrites.push((r.replaces.from, r.id));
                    conversation.push(Item::Compaction(r.clone()));
                }
                Record::Clear(clear) => conversation.clear(clear.clone()),
                _ => {}
            }
        }
        conversation.mark_rewritten();
        conversation
    }

    pub(super) fn messages(&self) -> &[Message] {
        &self.messages
    }

    pub(super) fn items(&self) -> &[Item] {
        &self.items
    }

    /// Whether a tool result for call `call_id` is among the items.
    pub(super) fn has_result(&self, call_id: &str) -> bool {
        self.items
            .iter()
            .any(|item| matches!(item, Item::ToolResult(r) if r.call_id == call_id))
    }

    /// The `clear` records of the active segment that list an item from
    /// index `start` on, each keeping only those items.
    pub(super) fn clears_from(&self, start: usize) -> Vec<Clear> {
        let kept: HashSet<u64> = self.items.iter().skip(start).map(Item::id).collect();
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
        self.estimates.get(index).copied().unwrap_or_default()
    }

    /// The estimate of every item.
    pub(super) fn total(&self) -> Estimate {
        let mut total = Estimate::default();
        for estimate in &self.estimates {
            total.add(*estimate);
        }
        total
    }

    /// The estimate of item `index` with its content replaced by the clear
    /// placeholder.
    pub(super) fn cleared_estimate(&self, index: usize) -> Estimate {
        self.items
            .get(index)
            .map(|item| item_estimate(&self.dir, item, true))
            .unwrap_or_default()
    }

    /// Adds an item appended to the transcript and returns its estimate.
    pub(super) fn add(&mut self, item: Item) -> Estimate {
        self.push(item);
        self.estimate(self.items.len() - 1)
    }

    fn push(&mut self, item: Item) {
        let cleared = self.cleared.contains(&item.id());
        let estimate = item_estimate(&self.dir, &item, cleared);
        let mut message = match item.clone() {
            Item::User(r) => Message::from(r),
            Item::Assistant(r) => Message::from(r),
            Item::ToolResult(r) => Message::from(r),
            Item::Compaction(r) => Message::User(vec![StoredPart::Text {
                text: compaction_text(r.replaces, &r.summary),
            }]),
        };
        if cleared && let Message::ToolResult(result) = &mut message {
            result.content = vec![StoredPart::Text {
                text: CLEARED_RESULT.to_owned(),
            }];
        }
        self.items.push(item);
        self.messages.push(message);
        self.estimates.push(estimate);
    }

    /// Applies a `clear` record: its results render as the placeholder,
    /// and assistant items produced before it and after its first result
    /// lose bound thinking.
    pub(super) fn clear(&mut self, clear: Clear) {
        let ids: HashSet<u64> = clear.items.iter().copied().collect();
        for index in 0..self.items.len() {
            let Item::ToolResult(result) = &self.items[index] else {
                continue;
            };
            if ids.contains(&result.id) && !self.cleared.contains(&result.id) {
                let estimate = self.cleared_estimate(index);
                self.estimates[index] = estimate;
                if let Message::ToolResult(message) = &mut self.messages[index] {
                    message.content = vec![StoredPart::Text {
                        text: CLEARED_RESULT.to_owned(),
                    }];
                }
            }
        }
        self.cleared.extend(ids);
        self.rewrites.push((clear.first, clear.rewrite));
        self.clears.push(clear);
        self.mark_rewritten();
    }

    fn mark_rewritten(&mut self) {
        for (item, message) in self.items.iter().zip(&mut self.messages) {
            if let Message::Assistant(assistant) = message {
                let id = item.id();
                assistant.drop_thinking = self.rewrites.iter().any(|&(a, r)| a <= id && id < r);
            }
        }
    }

    /// The item ranges compaction cuts between, in file order after the
    /// context item: an assistant item with the tool results of its calls,
    /// a single user item, or a compaction item. A tool result joins the
    /// group of the latest assistant item before it, with every item
    /// between them. Every result is written before the next assistant
    /// item, so that group holds its call and a cut never separates them.
    pub(super) fn groups(&self) -> Vec<Range<usize>> {
        let mut groups: Vec<Range<usize>> = Vec::new();
        for (index, item) in self.items.iter().enumerate().skip(1) {
            let joins = match item {
                Item::ToolResult(_) => groups
                    .iter()
                    .rposition(|g| matches!(self.items[g.start], Item::Assistant(_))),
                Item::User(_) | Item::Assistant(_) | Item::Compaction(_) => None,
            };
            match joins {
                Some(at) => {
                    groups.truncate(at + 1);
                    groups[at].end = index + 1;
                }
                None => groups.push(index..index + 1),
            }
        }
        groups
    }

    /// The index of the last assistant item.
    fn last_assistant(&self) -> Option<usize> {
        self.items
            .iter()
            .rposition(|item| matches!(item, Item::Assistant(_)))
    }

    /// Whether the last assistant item belongs to turn `turn` and has a
    /// tool call: a tool round of that turn is open.
    pub(super) fn open_exchange(&self, turn: u64) -> bool {
        self.last_assistant()
            .is_some_and(|index| match &self.items[index] {
                Item::Assistant(r) => {
                    r.turn == turn
                        && r.parts
                            .iter()
                            .any(|p| matches!(p, NeutralPart::ToolCall { .. }))
                }
                _ => false,
            })
    }

    /// The indices within `within` of the tool results no `clear` record
    /// lists that come before the last assistant item, oldest first.
    /// Results after it have not been sent to the model yet.
    pub(super) fn clear_candidates(&self, within: Range<usize>) -> Vec<usize> {
        let before = self.last_assistant().unwrap_or(0);
        within
            .filter(|&index| index < before)
            .filter(|&index| match &self.items[index] {
                Item::ToolResult(r) => !self.cleared.contains(&r.id),
                _ => false,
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
                    extras: None,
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
            at: String::new(),
            id,
            turn: 1,
            replaces: ItemRange { from: 2, to: 4 },
            summary: "did things".into(),
            trigger: CompactionTrigger::Auto,
            tokens_before: 10,
            tokens_after: 2,
            provider: "p".into(),
            model: "m".into(),
            turn_step: 0,
            turn_usage: Usage::default(),
        })
    }

    pub(in crate::worker) fn conversation(records: &[Record]) -> Conversation {
        Conversation::from_records(Path::new("/nonexistent"), records)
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
}
