//! What a worker started to resume finds open in its transcript.

use std::collections::HashSet;

use crate::protocol::{CompactionTrigger, Origin, SessionState, Stop, Usage};
use crate::store::{CompactionRecord, NeutralPart, PendingStepNote, Record};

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
    /// Includes steps with no visible output.
    pub(super) usage: Usage,
    /// Highest step started, including a request being resent after overflow.
    pub(super) step_cap: u64,
    /// Minimum number of continuations consumed, even if a note was unreadable.
    pub(super) continuations: u32,
    pub(super) stop: Option<Stop>,
    pub(super) pending_note: Option<MissingNote>,
    pub(super) answered: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct MissingNote {
    pub(super) step: u64,
    pub(super) kind: PendingStepNote,
    /// A copied note already charged to the compacted turn.
    pub(super) counted: Option<u32>,
}

struct CompletedStep {
    number: u64,
    usage: Usage,
    stop: Option<Stop>,
    note: Option<PendingStepNote>,
    calls: bool,
    after_snapshot: bool,
}

impl CompletedStep {
    fn missing_note(&self, continuations: u32) -> Option<MissingNote> {
        let kind = self.note?;
        let counted = !self.after_snapshot && kind != PendingStepNote::CutCall && continuations > 0;
        Some(MissingNote {
            step: self.number,
            kind,
            counted: counted.then_some(continuations),
        })
    }
}

fn completed_step(
    record: &Record,
    turn: u64,
    rewrite: Option<&CompactionRecord>,
) -> Option<CompletedStep> {
    match record {
        Record::Assistant(r) if r.turn == turn => {
            let calls = r
                .parts
                .iter()
                .any(|p| matches!(p, NeutralPart::ToolCall { .. }));
            Some(CompletedStep {
                number: r.step,
                usage: r.usage,
                stop: Some(r.stop),
                note: PendingStepNote::for_length(r.stop, r.cut_call, calls),
                calls,
                after_snapshot: rewrite.is_none_or(|c| r.id > c.id),
            })
        }
        Record::StepOutcome {
            turn: t,
            step,
            usage,
            stop,
            pending,
            ..
        } if *t == turn => Some(CompletedStep {
            number: *step,
            usage: *usage,
            stop: *stop,
            note: Some(*pending),
            calls: false,
            // Overflow resends the in-flight step with the same number.
            after_snapshot: rewrite.is_none_or(|c| {
                *step > c.turn_step
                    || (*step == c.turn_step && c.trigger == CompactionTrigger::Overflow)
            }),
        }),
        _ => None,
    }
}

/// The turn in progress at the end of `records`, when a resume continues
/// it. `pending` holds the `q` of every pending input. The turn-start
/// record is the turn's first `running` record. A compact turn is never
/// continued; any other turn is when it has an item on disk or inputs to
/// take back. A turn whose only input was the request that carried its
/// grant has nothing on disk to run, and is closed instead.
pub(super) fn open_turn(records: &[Record], pending: &HashSet<u64>) -> Option<OpenTurn> {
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
    let mut step_cap = rewrite.map_or(0, |c| c.turn_step);
    let mut continuations = rewrite.map_or(0, |c| c.turn_continuations);
    let mut stop = rewrite.and_then(|c| c.turn_stop);
    let mut latest_completed_step = None;
    let mut continuation_due = false;
    let mut answered = false;
    let mut pending_note = None;
    for record in records {
        match record {
            Record::User(r) if r.turn == turn => {
                has_item = true;
                inputs.push(r.id);
                if r.origin == Origin::Note
                    && let Some(step) = r.for_step
                {
                    step_cap = step_cap.max(step);
                    if Some(step) == latest_completed_step {
                        if continuation_due {
                            continuations = continuations.saturating_add(1);
                            continuation_due = false;
                        }
                        pending_note = None;
                    }
                }
                answered = false;
            }
            Record::ToolResult(r) => has_item |= r.turn == turn,
            Record::Compaction(r) => has_item |= r.turn == turn,
            _ => {}
        }
        let Some(completed) = completed_step(record, turn, rewrite) else {
            continue;
        };
        has_item = true;
        step_cap = step_cap.max(completed.number);
        if completed.after_snapshot {
            usage.add(&completed.usage);
        }
        if latest_completed_step.is_some_and(|last| completed.number <= last) {
            continue;
        }
        latest_completed_step = Some(completed.number);
        if completed.after_snapshot {
            if completed.calls {
                continuations = 0;
            } else if continuation_due {
                // The next step proves consumption when the note was unreadable.
                continuations = continuations.saturating_add(1);
            }
            continuation_due = matches!(
                completed.note,
                Some(PendingStepNote::EmptyReply | PendingStepNote::OutputLimit)
            );
        }
        // A copied tail can predate a resolved outcome absent from the tail.
        if completed.after_snapshot || rewrite.is_none_or(|c| c.turn_stop.is_none()) {
            stop = completed.stop;
        }
        pending_note = completed.missing_note(continuations);
        answered = !completed.calls && pending_note.is_none();
    }
    let answered = answered && taken.is_empty();
    (!compact && (has_item || !taken.is_empty())).then(|| OpenTurn {
        turn,
        waiting: last.state == SessionState::WaitingInput,
        inputs,
        taken,
        usage,
        step_cap,
        continuations,
        stop,
        pending_note,
        answered,
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::protocol::{Dialect, ItemRange, Origin, Stop};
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
            told: crate::store::Told::default(),
            listener: None,
            for_step: None,
            continuation: None,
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
            cut_call: false,
            boot_id: None,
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
            represented: crate::store::Told::default(),
            at: String::new(),
            id,
            turn,
            replaces: ItemRange { from: 2, to: 3 },
            summary: "s".into(),
            retained_client_messages: Vec::new(),
            trigger: CompactionTrigger::Manual,
            tokens_before: 10,
            tokens_after: 5,
            provider: "fake".into(),
            model: "m".into(),
            turn_continuations: 0,
            turn_step: 0,
            turn_stop: None,
            turn_usage: Usage::default(),
        })
    }

    fn pending(qs: &[u64]) -> HashSet<u64> {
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
        assert_eq!(open.step_cap, 4);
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
        assert_eq!(open.step_cap, 3);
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
        assert_eq!(open.step_cap, 2);
        assert_eq!(open.usage.input_tokens, 20);
        assert_eq!(open.usage.output_tokens, 12);
        assert_eq!(open.usage.reasoning_tokens, None);
    }

    #[test]
    fn only_a_note_for_the_latest_step_resolves_it() {
        let Record::User(mut note) = user(5, 1, vec![]) else {
            unreachable!("user record");
        };
        note.origin = Origin::Note;
        note.for_step = Some(1);
        let mut records = vec![
            running(1),
            with_parts(assistant(2, 1, 1, 3), vec![], Stop::End),
            with_parts(
                assistant(3, 1, 2, 5),
                vec![NeutralPart::Text {
                    text: "partial".into(),
                }],
                Stop::Length,
            ),
            Record::Recovery {
                at: String::new(),
                turn: 1,
                kind: crate::store::RecoveryKind::GracefulResume,
            },
            Record::TailRepaired {
                at: String::new(),
                discarded_bytes: 9,
            },
            Record::User(note.clone()),
        ];
        let open = open_turn(&records, &pending(&[])).expect("continues");
        assert!(!open.answered);
        assert_eq!(
            open.pending_note,
            Some(MissingNote {
                step: 2,
                kind: PendingStepNote::OutputLimit,
                counted: None
            })
        );
        assert_eq!(open.continuations, 0);
        note.for_step = Some(2);
        records.push(Record::User(note.clone()));
        let open = open_turn(&records, &pending(&[])).expect("continues");
        assert!(!open.answered);
        assert_eq!(open.pending_note, None);
        assert_eq!(open.continuations, 1);
        records.push(Record::User(note));
        records.push(Record::StepOutcome {
            at: String::new(),
            turn: 1,
            step: 3,
            usage: Usage {
                output_tokens: 7,
                ..Usage::default()
            },
            stop: Some(Stop::End),
            pending: PendingStepNote::EmptyReply,
        });
        let open = open_turn(&records, &pending(&[])).expect("continues");
        assert!(!open.answered);
        assert_eq!(
            open.pending_note,
            Some(MissingNote {
                step: 3,
                kind: PendingStepNote::EmptyReply,
                counted: None
            })
        );
        assert_eq!(open.continuations, 1);
        assert_eq!(open.stop, Some(Stop::End));
        assert_eq!(open.step_cap, 3);
        assert_eq!(open.usage.output_tokens, 15);
    }

    #[test]
    fn an_overflow_resend_keeps_the_note_on_the_completed_step() {
        let Record::Compaction(mut rewrite) = compaction(6, 1) else {
            unreachable!("compaction");
        };
        rewrite.trigger = CompactionTrigger::Overflow;
        rewrite.turn_step = 3;
        let mut records = vec![
            Record::Compaction(rewrite),
            with_parts(assistant(4, 1, 2, 5), vec![], Stop::Length),
            running(1),
        ];
        let open = open_turn(&records, &pending(&[])).expect("continues");
        assert_eq!(open.step_cap, 3);
        assert_eq!(open.stop, Some(Stop::Length));
        assert_eq!(
            open.pending_note,
            Some(MissingNote {
                step: 2,
                kind: PendingStepNote::OutputLimit,
                counted: None
            })
        );
        let Record::User(mut note) = user(7, 1, vec![]) else {
            unreachable!("user record");
        };
        note.origin = Origin::Note;
        note.for_step = Some(2);
        records.push(Record::User(note));
        let open = open_turn(&records, &pending(&[])).expect("continues");
        assert_eq!(open.pending_note, None);
        assert!(!open.answered);
    }

    #[test]
    fn continuation_count_starts_at_the_snapshot_and_resets_on_a_tool_call() {
        let Record::Compaction(mut rewrite) = compaction(6, 1) else {
            unreachable!("compaction");
        };
        rewrite.trigger = CompactionTrigger::Auto;
        rewrite.turn_step = 2;
        rewrite.turn_continuations = 2;
        rewrite.turn_stop = Some(Stop::End);
        let Record::User(mut copied) = user(5, 1, vec![]) else {
            unreachable!("user record");
        };
        copied.origin = Origin::Note;
        copied.for_step = Some(1);
        copied.continuation = Some(1);
        let mut records = vec![
            Record::Compaction(rewrite),
            with_parts(assistant(4, 1, 1, 5), vec![], Stop::Length),
            Record::User(copied),
            running(1),
        ];
        let open = open_turn(&records, &pending(&[])).expect("continues");
        assert_eq!(open.stop, Some(Stop::End));
        assert_eq!(open.continuations, 2);
        records.push(with_parts(assistant(7, 1, 3, 5), vec![], Stop::Length));
        records.push(Record::StepOutcome {
            at: String::new(),
            turn: 1,
            step: 4,
            usage: Usage::default(),
            stop: Some(Stop::Length),
            pending: PendingStepNote::OutputLimit,
        });
        let open = open_turn(&records, &pending(&[])).expect("continues");
        assert_eq!(open.continuations, 3);
        assert_eq!(open.stop, Some(Stop::Length));
        let call = NeutralPart::ToolCall {
            call_id: "c1".into(),
            name: "shell".into(),
            args: "{}".into(),
        };
        records.push(with_parts(assistant(8, 1, 5, 5), vec![call], Stop::Length));
        records.push(with_parts(assistant(9, 1, 6, 5), vec![], Stop::Length));
        let open = open_turn(&records, &pending(&[])).expect("continues");
        assert_eq!(open.continuations, 0);
        assert_eq!(
            open.pending_note,
            Some(MissingNote {
                step: 6,
                kind: PendingStepNote::OutputLimit,
                counted: None
            })
        );
    }

    #[test]
    fn an_outcome_copied_across_compaction_counts_once() {
        let Record::Compaction(mut rewrite) = compaction(6, 1) else {
            unreachable!("compaction");
        };
        rewrite.turn_step = 2;
        rewrite.turn_usage.output_tokens = 13;
        let records = [
            Record::Compaction(rewrite),
            assistant(4, 1, 1, 6),
            running(1),
            Record::StepOutcome {
                at: String::new(),
                turn: 1,
                step: 2,
                usage: Usage {
                    output_tokens: 7,
                    ..Usage::default()
                },
                stop: Some(Stop::Length),
                pending: PendingStepNote::CutCall,
            },
        ];
        let open = open_turn(&records, &pending(&[])).expect("continues");
        assert!(!open.answered);
        assert_eq!(open.step_cap, 2);
        assert_eq!(open.usage.output_tokens, 13);
        assert_eq!(open.stop, Some(Stop::Length));
        assert_eq!(
            open.pending_note,
            Some(MissingNote {
                step: 2,
                kind: PendingStepNote::CutCall,
                counted: None
            })
        );
    }
}
