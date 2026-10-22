//! What a worker started to resume finds open in its transcript.

use std::collections::BTreeSet;

use crate::protocol::{SessionState, Stop, Usage};
use crate::store::{NeutralPart, Record};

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
    /// Its usage before the crash: the sum of its assistant items' usage,
    /// or, when a compaction of the turn rewrote the segment, the turn's
    /// usage the compaction item recorded plus the usage of its assistant
    /// items after it.
    pub(super) usage: Usage,
    /// The number of its last step: the highest `step` of its assistant
    /// items and the step a compaction of the turn recorded, 0 when it has
    /// neither.
    pub(super) last_step: u64,
    /// The stop of its last assistant item.
    pub(super) stop: Option<Stop>,
    /// The last item of the active segment is its assistant item with no
    /// tool call: the turn has its final answer and needs no other step.
    pub(super) answered: bool,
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
    let rewrite = records.iter().rev().find_map(|r| match r {
        Record::Compaction(c) if c.turn == turn => Some(c),
        _ => None,
    });
    let mut has_item = false;
    let mut inputs = Vec::new();
    let mut usage = rewrite.map_or_else(Usage::default, |c| c.turn_usage);
    let mut last_step = rewrite.map_or(0, |c| c.turn_step);
    let mut stop = None;
    let mut answered = false;
    for record in records {
        match record {
            Record::User(r) => {
                if r.turn == turn {
                    has_item = true;
                    inputs.push(r.id);
                }
                answered = false;
            }
            Record::Assistant(r) => {
                answered = false;
                if r.turn == turn {
                    has_item = true;
                    answered = !r
                        .parts
                        .iter()
                        .any(|p| matches!(p, NeutralPart::ToolCall { .. }));
                    if rewrite.is_none_or(|c| r.id > c.id) {
                        usage.add(&r.usage);
                    }
                    last_step = last_step.max(r.step);
                    stop = Some(r.stop);
                }
            }
            Record::ToolResult(r) => {
                has_item |= r.turn == turn;
                answered = false;
            }
            Record::Compaction(r) => {
                has_item |= r.turn == turn;
                answered = false;
            }
            _ => {}
        }
    }
    let answered = answered && taken.is_empty();
    (!compact && (has_item || !taken.is_empty())).then(|| OpenTurn {
        turn,
        waiting: last.state == SessionState::WaitingInput,
        inputs,
        taken,
        usage,
        last_step,
        stop,
        answered,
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
            wake: true,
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
            cred: None,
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
            turn_step: 0,
            turn_usage: Usage::default(),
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

    fn with_parts(record: Record, parts: Vec<NeutralPart>, stop: Stop) -> Record {
        match record {
            Record::Assistant(mut a) => {
                a.parts = parts;
                a.stop = stop;
                Record::Assistant(a)
            }
            other => other,
        }
    }

    #[test]
    fn a_final_answer_as_the_last_item_needs_no_other_step() {
        let answer = with_parts(
            assistant(3, 1, 1, 4),
            vec![NeutralPart::Text {
                text: "done".into(),
            }],
            Stop::End,
        );
        let records = [
            user(1, 0, vec![]),
            queued(1),
            running(1),
            user(2, 1, vec![1]),
            answer.clone(),
        ];
        let open = open_turn(&records, &pending(&[])).expect("continues");
        assert!(open.answered);
        assert_eq!(open.stop, Some(Stop::End));

        let call = NeutralPart::ToolCall {
            call_id: "c1".into(),
            name: "shell".into(),
            args: "{}".into(),
            extras: None,
        };
        let calling = with_parts(assistant(3, 1, 1, 4), vec![call], Stop::ToolUse);
        let records = [user(1, 0, vec![]), running(1), user(2, 1, vec![]), calling];
        let open = open_turn(&records, &pending(&[])).expect("continues");
        assert!(!open.answered);
        assert_eq!(open.stop, Some(Stop::ToolUse));

        let earlier_turn = [user(1, 0, vec![]), answer, running(2), user(4, 2, vec![])];
        let open = open_turn(&earlier_turn, &pending(&[])).expect("continues");
        assert!(!open.answered);
        assert_eq!(open.stop, None);
    }

    #[test]
    fn inputs_still_to_take_mean_another_step() {
        let answer = with_parts(
            assistant(2, 1, 1, 4),
            vec![NeutralPart::Text {
                text: "done".into(),
            }],
            Stop::End,
        );
        let records = [user(1, 0, vec![]), queued(1), running(1), answer];
        let open = open_turn(&records, &pending(&[1])).expect("continues");
        assert_eq!(open.taken, [1]);
        assert!(!open.answered);
    }

    #[test]
    fn a_compaction_of_the_turn_seeds_the_step_and_the_usage() {
        let Record::Compaction(mut rewrite) = compaction(6, 1) else {
            unreachable!("a compaction record");
        };
        rewrite.turn_step = 3;
        rewrite.turn_usage = Usage {
            input_tokens: 100,
            output_tokens: 50,
            ..Usage::default()
        };
        let records = [
            user(1, 0, vec![]),
            running(1),
            Record::Compaction(rewrite),
            assistant(5, 1, 3, 7),
            assistant(7, 1, 4, 9),
        ];
        let open = open_turn(&records, &pending(&[])).expect("continues");
        assert_eq!(open.last_step, 4);
        assert_eq!(open.usage.input_tokens, 110);
        assert_eq!(open.usage.output_tokens, 59);

        let Record::Compaction(mut tail_only) = compaction(6, 1) else {
            unreachable!("a compaction record");
        };
        tail_only.turn_step = 3;
        let records = [
            user(1, 0, vec![]),
            Record::Compaction(tail_only),
            running(1),
        ];
        let open = open_turn(&records, &pending(&[])).expect("continues");
        assert_eq!(open.last_step, 3);
        assert_eq!(open.usage, Usage::default());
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
