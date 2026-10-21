//! What a worker started to resume finds open in its transcript.

use std::collections::BTreeSet;

use crate::protocol::{SessionState, Usage};
use crate::store::Record;

/// A turn the transcript shows in progress that a resume continues.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct OpenTurn {
    pub(super) turn: u64,
    /// Its last state record is `waiting_input`.
    pub(super) waiting: bool,
    /// The ids of its user items on disk.
    pub(super) inputs: Vec<u64>,
    /// The `q` of each pending input queued before its turn-start record,
    /// in queue order: inputs its start took whose user items are not on
    /// disk.
    pub(super) taken: Vec<u64>,
    /// The sum of its assistant items' usage.
    pub(super) usage: Usage,
    /// The highest `step` of its assistant items, 0 when it has none.
    pub(super) last_step: u64,
}

/// The turn in progress at the end of `records`, when a resume continues
/// it. `pending` holds the `q` of every pending input. The turn-start
/// record is the turn's first `running` record. A compact turn is never
/// continued; any other turn is when it has an item on disk or inputs to
/// take back. A turn whose only input was the request that carried its
/// grant has nothing on disk to run, and is closed instead.
pub(super) fn open_turn(records: &[Record], pending: &BTreeSet<u64>) -> Option<OpenTurn> {
    let last = records.iter().rev().find_map(|r| match r {
        Record::State(state) => Some(state),
        _ => None,
    })?;
    if !last.state.in_turn() {
        return None;
    }
    let turn = last.turn;
    let (start, compact) = records.iter().enumerate().find_map(|(i, r)| match r {
        Record::State(s) if s.state == SessionState::Running && s.turn == turn => {
            Some((i, s.compact))
        }
        _ => None,
    })?;
    let taken: Vec<u64> = records[..start]
        .iter()
        .filter_map(|r| match r {
            Record::Queued(q) if pending.contains(&q.q) => Some(q.q),
            _ => None,
        })
        .collect();
    let mut has_item = false;
    let mut inputs = Vec::new();
    let mut usage = Usage::default();
    let mut last_step = 0;
    for record in records {
        match record {
            Record::User(r) if r.turn == turn => {
                has_item = true;
                inputs.push(r.id);
            }
            Record::Assistant(r) if r.turn == turn => {
                has_item = true;
                usage.add(&r.usage);
                last_step = last_step.max(r.step);
            }
            Record::ToolResult(r) if r.turn == turn => has_item = true,
            Record::Compaction(r) if r.turn == turn => has_item = true,
            _ => {}
        }
    }
    (!compact && (has_item || !taken.is_empty())).then(|| OpenTurn {
        turn,
        waiting: last.state == SessionState::WaitingInput,
        inputs,
        taken,
        usage,
        last_step,
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::protocol::{CompactionTrigger, Dialect, ItemRange, Origin, Stop};
    use crate::store::{
        AssistantRecord, CompactionRecord, Native, Queued, StateRecord, StoredPart, Totals,
        UserRecord,
    };

    fn state(state: SessionState, turn: u64, compact: bool) -> Record {
        Record::State(StateRecord {
            at: String::new(),
            state,
            turn,
            reason: None,
            status: None,
            usage: None,
            totals: Totals {
                turns: u32::try_from(turn).expect("turn range"),
                usage: Usage::default(),
            },
            compact,
        })
    }

    fn running(turn: u64) -> Record {
        state(SessionState::Running, turn, false)
    }

    fn queued(q: u64) -> Record {
        Record::Queued(Queued {
            at: String::new(),
            q,
            origin: Origin::Client,
            content: vec![StoredPart::Text { text: "x".into() }],
            provider: None,
            model: None,
            effort: None,
            child: None,
            child_turn: None,
        })
    }

    fn user(id: u64, turn: u64, q: Vec<u64>) -> Record {
        Record::User(UserRecord {
            at: String::new(),
            id,
            turn,
            origin: if id == 1 {
                Origin::Context
            } else {
                Origin::Client
            },
            content: vec![StoredPart::Text { text: "x".into() }],
            q,
            child: None,
            child_turn: None,
        })
    }

    fn assistant(id: u64, turn: u64, step: u64, output_tokens: u64) -> Record {
        Record::Assistant(AssistantRecord {
            at: String::new(),
            id,
            turn,
            step,
            provider: "fake".into(),
            dialect: Dialect::Chat,
            base_url: "http://127.0.0.1:9/v1".into(),
            model: "m".into(),
            parts: Vec::new(),
            native: Native {
                dialect: Dialect::Chat,
                json: json!({}),
            },
            stop: Stop::ToolUse,
            usage: Usage {
                input_tokens: 10,
                output_tokens,
                cache_read_tokens: 0,
                cache_write_tokens: 0,
                reasoning_tokens: None,
            },
        })
    }

    fn compaction(id: u64, turn: u64) -> Record {
        Record::Compaction(CompactionRecord {
            at: String::new(),
            id,
            turn,
            replaces: ItemRange { from: 2, to: 3 },
            summary: "s".into(),
            trigger: CompactionTrigger::Manual,
            tokens_before: 10,
            tokens_after: 5,
            provider: "fake".into(),
            model: "m".into(),
        })
    }

    fn pending(qs: &[u64]) -> BTreeSet<u64> {
        qs.iter().copied().collect()
    }

    #[test]
    fn a_turn_with_its_user_items_continues_and_leaves_later_inputs() {
        let records = [
            user(1, 0, vec![]),
            queued(1),
            running(1),
            user(2, 1, vec![1]),
            queued(2),
        ];
        let open = open_turn(&records, &pending(&[2])).expect("continues");
        assert_eq!(open.turn, 1);
        assert!(!open.waiting);
        assert_eq!(open.inputs, [2]);
        assert!(open.taken.is_empty());
    }

    #[test]
    fn a_start_cut_off_before_its_user_items_takes_back_the_inputs_before_it() {
        let records = [
            user(1, 0, vec![]),
            queued(1),
            queued(2),
            running(1),
            queued(3),
        ];
        let open = open_turn(&records, &pending(&[1, 2, 3])).expect("continues");
        assert!(open.inputs.is_empty());
        assert_eq!(open.taken, [1, 2]);
    }

    #[test]
    fn a_start_cut_off_between_two_user_items_takes_back_the_rest() {
        let records = [
            user(1, 0, vec![]),
            queued(1),
            queued(2),
            running(1),
            user(3, 1, vec![1]),
        ];
        let open = open_turn(&records, &pending(&[2])).expect("continues");
        assert_eq!(open.inputs, [3]);
        assert_eq!(open.taken, [2]);
    }

    #[test]
    fn a_turn_with_no_item_and_no_input_is_not_continued() {
        let records = [user(1, 0, vec![]), running(1), queued(1)];
        assert_eq!(open_turn(&records, &pending(&[1])), None);
    }

    #[test]
    fn a_compact_turn_is_never_continued() {
        let records = [
            user(1, 0, vec![]),
            queued(1),
            state(SessionState::Running, 1, true),
            compaction(2, 1),
        ];
        assert_eq!(open_turn(&records, &pending(&[1])), None);
    }

    #[test]
    fn steps_and_usage_before_the_crash_count() {
        let records = [
            user(1, 0, vec![]),
            assistant(2, 0, 4, 99),
            running(1),
            user(3, 1, vec![]),
            assistant(4, 1, 1, 5),
            assistant(5, 1, 2, 7),
            state(SessionState::WaitingInput, 1, false),
        ];
        let open = open_turn(&records, &pending(&[])).expect("continues");
        assert!(open.waiting);
        assert_eq!(open.last_step, 2);
        assert_eq!(open.usage.input_tokens, 20);
        assert_eq!(open.usage.output_tokens, 12);
        assert_eq!(open.usage.reasoning_tokens, None);
    }
}
