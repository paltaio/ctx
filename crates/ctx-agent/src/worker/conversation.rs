//! The session's items as the next request renders them, kept in memory
//! for the worker's life: one message per item, with the `clear` records
//! that apply to them, and per item a fixed-size entry that says where its
//! line is and what it costs. Content lives only in the messages.

use std::collections::HashSet;
use std::ops::Range;
use std::path::{Path, PathBuf};

use crate::protocol::Origin;
use crate::provider::{
    CLEARED_RESULT, Estimate, Message, compaction_text, event_text, item_estimate,
};
use crate::store::{Clear, Item, Line, Loaded, NeutralPart, Record, Rewritten, StoredPart};

/// The kind of an item.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    User,
    Assistant,
    ToolResult,
    Compaction,
}

/// An item of the active segment without its content.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Entry {
    pub(super) id: u64,
    pub(super) kind: Kind,
    pub(super) turn: u64,
    /// Where the item's line is in the active segment.
    pub(super) line: Line,
    /// The item's estimate as requests render it.
    estimate: Estimate,
    /// Its estimate with its content replaced by the clear placeholder; the
    /// same as `estimate` for an item that is not a tool result.
    cleared: Estimate,
}

#[derive(Debug)]
pub(super) struct Conversation {
    /// The session directory attachment paths are relative to.
    dir: PathBuf,
    /// The items of the active segment in file order.
    entries: Vec<Entry>,
    /// Each item as requests render it.
    messages: Vec<Message>,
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

impl Conversation {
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
            conversation.push(item, line);
        }
        conversation.mark_rewritten();
        conversation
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
    pub(super) fn total(&self) -> Estimate {
        let mut total = Estimate::default();
        for entry in &self.entries {
            total.add(entry.estimate);
        }
        total
    }

    /// The estimate of item `index` with its content replaced by the clear
    /// placeholder.
    pub(super) fn cleared_estimate(&self, index: usize) -> Estimate {
        self.entries
            .get(index)
            .map(|e| e.cleared)
            .unwrap_or_default()
    }

    /// Adds an item appended to the transcript at `line` and returns its
    /// estimate.
    pub(super) fn add(&mut self, item: Item, line: Line) -> Estimate {
        self.push(item, line);
        self.estimate(self.entries.len() - 1)
    }

    fn push(&mut self, mut item: Item, line: Line) {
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
        let estimate = item_estimate(&self.dir, &item, cleared);
        let (kind, turn, cleared_estimate) = match &item {
            Item::User(r) => (Kind::User, r.turn, estimate),
            Item::Assistant(r) => (Kind::Assistant, r.turn, estimate),
            Item::ToolResult(r) if cleared => (Kind::ToolResult, r.turn, estimate),
            Item::ToolResult(r) => (
                Kind::ToolResult,
                r.turn,
                item_estimate(&self.dir, &item, true),
            ),
            Item::Compaction(r) => (Kind::Compaction, r.turn, estimate),
        };
        let mut message = match item {
            Item::User(r) => Message::from(r),
            Item::Assistant(r) => Message::from(r),
            Item::ToolResult(r) => Message::from(r),
            Item::Compaction(r) => Message::User(vec![StoredPart::Text {
                text: compaction_text(r.replaces, &r.summary),
            }]),
        };
        if cleared && let Message::ToolResult(result) = &mut message {
            result.content = placeholder();
        }
        self.entries.push(Entry {
            id,
            kind,
            turn,
            line,
            estimate,
            cleared: cleared_estimate,
        });
        self.messages.push(message);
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
        self.push(Item::Compaction(compaction), compaction_line);
        for ((mut entry, message), line) in entries.into_iter().zip(messages).zip(lines) {
            entry.line = line;
            self.entries.push(entry);
            self.messages.push(message);
        }
        self.mark_rewritten();
    }

    fn mark_rewritten(&mut self) {
        for (entry, message) in self.entries.iter().zip(&mut self.messages) {
            if let Message::Assistant(assistant) = message {
                assistant.drop_thinking = self
                    .rewrites
                    .iter()
                    .any(|&(a, r)| a <= entry.id && entry.id < r);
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
        for (index, entry) in self.entries.iter().enumerate().skip(1) {
            let joins = match entry.kind {
                Kind::ToolResult => groups
                    .iter()
                    .rposition(|g| self.entries[g.start].kind == Kind::Assistant),
                Kind::User | Kind::Assistant | Kind::Compaction => None,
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
            cleared,
            skipped: Vec::new(),
        };
        Conversation::from_loaded(Path::new("/nonexistent"), loaded)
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

    fn item(record: Record) -> Item {
        record.into_item().expect("an item record")
    }

    /// A new session with no input.
    fn session(sup: &crate::store::SupervisorLock) -> String {
        use crate::store::{NewProvider, NewSession, StoredSystem, StoredSystemMode};

        sup.create_session(NewSession {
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
                    trigger: CompactionTrigger::Auto,
                    tokens_before: 10,
                    tokens_after: 2,
                    provider: "p".into(),
                    model: "m".into(),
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
