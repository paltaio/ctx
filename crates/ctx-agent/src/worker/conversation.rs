//! The session's items as the next request renders them, kept in memory
//! for the worker's life.

use crate::provider::Message;
use crate::store::{Item, Record, StoredPart};

/// Replaces the content of a tool result a `clear` record lists.
const CLEARED: &str =
    "[output cleared by ctx-agent to save context; run the tool again if you need it]";

#[derive(Debug, Default)]
pub(super) struct Conversation {
    messages: Vec<Message>,
    /// The item id of each message.
    ids: Vec<u64>,
}

impl Conversation {
    /// The items of the active segment, `clear` records applied.
    pub(super) fn from_records(records: &[Record]) -> Self {
        let mut conversation = Self::default();
        for record in records {
            match record {
                Record::User(r) => conversation.add(Item::User(r.clone())),
                Record::Assistant(r) => conversation.add(Item::Assistant(r.clone())),
                Record::ToolResult(r) => conversation.add(Item::ToolResult(r.clone())),
                Record::Compaction(r) => conversation.add(Item::Compaction(r.clone())),
                Record::Clear(clear) => conversation.clear(&clear.items),
                _ => {}
            }
        }
        conversation
    }

    pub(super) fn messages(&self) -> &[Message] {
        &self.messages
    }

    /// Adds an item appended to the transcript.
    pub(super) fn add(&mut self, item: Item) {
        let (id, message) = match item {
            Item::User(r) => (r.id, Message::from(r)),
            Item::Assistant(r) => (r.id, Message::from(r)),
            Item::ToolResult(r) => (r.id, Message::from(r)),
            Item::Compaction(r) => (
                r.id,
                Message::User(vec![StoredPart::Text {
                    text: format!(
                        "[Summary of earlier work in this session; items {}-{} were compacted.]\n\n{}",
                        r.replaces.from, r.replaces.to, r.summary
                    ),
                }]),
            ),
        };
        self.ids.push(id);
        self.messages.push(message);
    }

    fn clear(&mut self, items: &[u64]) {
        for (id, message) in self.ids.iter().zip(&mut self.messages) {
            if let Message::ToolResult(result) = message
                && items.contains(id)
            {
                result.content = vec![StoredPart::Text {
                    text: CLEARED.to_owned(),
                }];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{CompactionTrigger, ItemRange, Origin};
    use crate::store::{Clear, CompactionRecord, ToolResultRecord, UserRecord};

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

    fn result(id: u64) -> Record {
        Record::ToolResult(ToolResultRecord {
            at: String::new(),
            id,
            turn: 1,
            call_id: format!("c{id}"),
            name: "shell".into(),
            ok: true,
            content: vec![StoredPart::Text {
                text: "long output".into(),
            }],
            spill: None,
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

    #[test]
    fn clears_and_compactions_render_as_requests_send_them() {
        let records = [
            Record::Compaction(CompactionRecord {
                at: String::new(),
                id: 5,
                turn: 1,
                replaces: ItemRange { from: 2, to: 4 },
                summary: "did things".into(),
                trigger: CompactionTrigger::Auto,
                tokens_before: 10,
                tokens_after: 2,
                provider: "p".into(),
                model: "m".into(),
            }),
            result(6),
            result(7),
            Record::Clear(Clear {
                at: String::new(),
                rewrite: 8,
                first: 6,
                items: vec![6],
            }),
            user(8, "next"),
        ];
        let conversation = Conversation::from_records(&records);
        let messages = conversation.messages();
        assert_eq!(messages.len(), 4);
        assert_eq!(
            text(&messages[0]),
            "[Summary of earlier work in this session; items 2-4 were compacted.]\n\ndid things"
        );
        assert_eq!(text(&messages[1]), CLEARED);
        assert_eq!(text(&messages[2]), "long output");
        assert_eq!(text(&messages[3]), "next");
    }
}
