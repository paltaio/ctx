use serde::{Deserialize, Serialize};
use serde_json::Value;

/// A completed transcript item as clients see it, from `session.history`
/// or inside `item.added`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum HistoryItem {
    User(UserItem),
    Assistant(AssistantItem),
    ToolResult(ToolResultItem),
    Compaction(CompactionItem),
    /// An item kind this build does not know; never sent.
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UserItem {
    pub id: u64,
    pub turn: u64,
    /// RFC 3339 UTC.
    pub at: String,
    pub origin: Origin,
    pub content: Vec<ItemPart>,
    /// With origin `wake`: the child whose turn ended.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub child: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub child_turn: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Origin {
    Client,
    /// A child session's turn ended.
    Wake,
    /// The session context item.
    Context,
    /// A note from the harness to the model.
    Note,
    /// Sent by a program on the device, not by a person.
    Event,
    /// An origin this build does not know; never sent.
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AssistantItem {
    pub id: u64,
    pub turn: u64,
    pub at: String,
    pub provider: String,
    pub model: String,
    pub parts: Vec<AssistantPart>,
    pub stop: Stop,
}

/// Why the model stopped producing the step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stop {
    End,
    ToolUse,
    /// The output limit was reached.
    Length,
    /// A stop this build does not know; never sent.
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolResultItem {
    pub id: u64,
    pub turn: u64,
    pub at: String,
    pub call_id: String,
    pub name: String,
    pub ok: bool,
    pub content: Vec<ItemPart>,
    /// Path of the file holding the full output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spill: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetainedClientMessage {
    pub id: u64,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactionItem {
    pub id: u64,
    pub turn: u64,
    pub at: String,
    /// The item ids the summary replaces.
    pub replaces: ItemRange,
    pub summary: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub retained_client_messages: Vec<RetainedClientMessage>,
    pub trigger: CompactionTrigger,
    pub tokens_before: u64,
    pub tokens_after: u64,
}

/// An inclusive range of item ids.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ItemRange {
    pub from: u64,
    pub to: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompactionTrigger {
    Auto,
    Manual,
    Overflow,
    /// A trigger this build does not know; never sent.
    #[serde(other)]
    Unknown,
}

/// A part of a user item or tool result. Image and file parts carry their
/// decoded size in `bytes`, and base64 `data` only in `session.history`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ItemPart {
    Text {
        text: String,
    },
    Image {
        media_type: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        data: Option<String>,
        bytes: u64,
    },
    File {
        name: String,
        media_type: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        data: Option<String>,
        bytes: u64,
    },
    /// A part left out so the item fits in a frame; `bytes` is the length
    /// of the part's JSON serialization.
    Omitted {
        bytes: u64,
    },
    /// A part type this build does not know; never sent.
    #[serde(other)]
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AssistantPart {
    Text {
        text: String,
    },
    Reasoning {
        summary: String,
    },
    ToolCall {
        call_id: String,
        name: String,
        /// The parsed arguments, or the raw text as a string when it is
        /// not valid JSON.
        args: Value,
    },
    /// A part left out so the item fits in a frame; `bytes` is the length
    /// of the part's JSON serialization.
    Omitted {
        bytes: u64,
    },
    /// A part type this build does not know; never sent.
    #[serde(other)]
    Unknown,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::tests::value_round_trip;

    #[test]
    fn every_item_kind_round_trips() {
        for text in [
            r#"{"kind":"user","id":1,"turn":0,"at":"2026-10-20T13:59:02.118Z","origin":"context","content":[{"type":"text","text":"<environment>\n</environment>"}]}"#,
            r#"{"kind":"user","id":2,"turn":1,"at":"2026-10-20T13:59:02.120Z","origin":"client","content":[{"type":"text","text":"Look"},{"type":"image","media_type":"image/png","data":"iVBORw0KGgo=","bytes":8},{"type":"file","name":"notes.txt","media_type":"text/plain","data":"aGk=","bytes":2}]}"#,
            r#"{"kind":"user","id":2,"turn":1,"at":"2026-10-20T13:59:02.120Z","origin":"client","content":[{"type":"image","media_type":"image/png","bytes":4096},{"type":"file","name":"notes.txt","media_type":"text/plain","bytes":2}]}"#,
            r#"{"kind":"user","id":40,"turn":5,"at":"2026-10-20T14:05:00.000Z","origin":"wake","content":[{"type":"text","text":"[subagent s0192f3a1b2c3d4e5f6b0 finished: completed]\nDone."}],"child":"s0192f3a1b2c3d4e5f6b0","child_turn":1}"#,
            r#"{"kind":"user","id":41,"turn":5,"at":"2026-10-20T14:05:01.000Z","origin":"note","content":[{"type":"omitted","bytes":9000000}]}"#,
            r#"{"kind":"assistant","id":3,"turn":1,"at":"2026-10-20T13:59:05.000Z","provider":"anthropic","model":"claude-sonnet-5-5","parts":[{"type":"reasoning","summary":"Check the Makefile."},{"type":"text","text":"Running make."},{"type":"tool_call","call_id":"toolu_01B","name":"shell","args":{"command":"make"}},{"type":"tool_call","call_id":"toolu_01C","name":"shell","args":"{\"command\": mak"},{"type":"omitted","bytes":8000000}],"stop":"tool_use"}"#,
            r#"{"kind":"tool_result","id":4,"turn":1,"at":"2026-10-20T13:59:09.000Z","call_id":"toolu_01B","name":"shell","ok":false,"content":[{"type":"text","text":"make: *** No rule to make target"}],"spill":"spill/toolu_01B.txt"}"#,
            r#"{"kind":"tool_result","id":5,"turn":1,"at":"2026-10-20T13:59:10.000Z","call_id":"toolu_01C","name":"read","ok":true,"content":[{"type":"text","text":"1\tall:"},{"type":"omitted","bytes":70000}]}"#,
            r#"{"kind":"assistant","id":6,"turn":1,"at":"2026-10-20T13:59:12.000Z","provider":"anthropic","model":"claude-sonnet-5-5","parts":[{"type":"text","text":"Done."}],"stop":"end"}"#,
            r#"{"kind":"assistant","id":7,"turn":2,"at":"2026-10-20T13:59:20.000Z","provider":"anthropic","model":"claude-sonnet-5-5","parts":[{"type":"text","text":"The output"}],"stop":"length"}"#,
            r#"{"kind":"compaction","id":90,"turn":8,"at":"2026-10-20T14:09:00.000Z","replaces":{"from":2,"to":80},"summary":"1. Task: fix the build.","trigger":"auto","tokens_before":851000,"tokens_after":41000}"#,
            r#"{"kind":"compaction","id":91,"turn":9,"at":"2026-10-20T14:09:30.000Z","replaces":{"from":90,"to":90},"summary":"s","trigger":"manual","tokens_before":2,"tokens_after":1}"#,
            r#"{"kind":"compaction","id":92,"turn":9,"at":"2026-10-20T14:09:40.000Z","replaces":{"from":91,"to":91},"summary":"s","trigger":"overflow","tokens_before":2,"tokens_after":1}"#,
        ] {
            value_round_trip::<HistoryItem>(text);
        }
    }

    #[test]
    fn unknown_values_read_as_unknown() {
        let item: HistoryItem = serde_json::from_str(
            r#"{"kind":"assistant","id":3,"turn":1,"at":"t","provider":"p","model":"m","parts":[],"stop":"pause"}"#,
        )
        .expect("unknown stop");
        let HistoryItem::Assistant(item) = item else {
            unreachable!("input is an assistant item");
        };
        assert_eq!(item.stop, Stop::Unknown);
        let note: HistoryItem = serde_json::from_str(r#"{"kind":"note","id":9,"text":"x"}"#)
            .expect("unknown item kind");
        assert_eq!(note, HistoryItem::Unknown);
        let user: HistoryItem = serde_json::from_str(
            r#"{"kind":"user","id":2,"turn":1,"at":"t","origin":"client","content":[{"type":"audio","media_type":"audio/ogg","bytes":9}]}"#,
        )
        .expect("unknown user part");
        let HistoryItem::User(user) = user else {
            unreachable!("input is a user item");
        };
        assert_eq!(user.content, [ItemPart::Unknown]);
        let assistant: HistoryItem = serde_json::from_str(
            r#"{"kind":"assistant","id":3,"turn":1,"at":"t","provider":"p","model":"m","parts":[{"type":"audio","transcript":"hi"}],"stop":"end"}"#,
        )
        .expect("unknown assistant part");
        let HistoryItem::Assistant(assistant) = assistant else {
            unreachable!("input is an assistant item");
        };
        assert_eq!(assistant.parts, [AssistantPart::Unknown]);
        let origin: Origin = serde_json::from_str(r#""tool""#).expect("unknown origin");
        assert_eq!(origin, Origin::Unknown);
        let trigger: CompactionTrigger =
            serde_json::from_str(r#""idle""#).expect("unknown trigger");
        assert_eq!(trigger, CompactionTrigger::Unknown);
    }
}
