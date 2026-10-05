//! Which `turn.started` consumes each `agent.input` of an agent, read off
//! a slice of the session log.
//!
//! An input is consumed by the first later `turn.started` of its agent
//! whose `inputs` lists the input's seq; failing that, by the first later
//! `turn.started` of its agent with neither `inputs` nor `nudge`, which is
//! how older logs mark a consuming turn. An input
//! injected into a running turn - flagged `injected`, or, in older logs,
//! its steer accept record, the closest preceding `agent.steered` of the
//! agent with no other input of the agent between, carries the injected
//! delivery - is consumed by that running turn unless a later turn lists
//! it, which means the injection was refused and the listing turn
//! delivered it.
//!
//! Seqs match only within a run of strictly ascending seqs. A fork-prefix
//! snapshot concatenates segments of several logs whose seqs restart, and
//! a listed seq names an input of its own segment, so a match never
//! crosses a point where the seq fails to ascend.

use std::collections::HashMap;

use crate::wire::{Delivery, Event};

/// What consumed one `agent.input`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Consumer {
    /// The `turn.started` at this index of the slice.
    Turn(usize),
    /// The turn running when the input was injected into it, which no
    /// later turn of the slice lists.
    Injected,
    /// Nothing in the slice: the input is still queued.
    Queued,
}

/// The consumer of every `agent.input` of `agent` in `events`, a slice of
/// `(seq, event)` pairs in log order; `None` at every other index.
pub fn consumers(events: &[(u64, Event)], agent: &str) -> Vec<Option<Consumer>> {
    let mut runs = Vec::with_capacity(events.len());
    let mut run = 0usize;
    let mut previous: Option<u64> = None;
    for (seq, _) in events {
        if previous.is_some_and(|p| *seq <= p) {
            run += 1;
        }
        previous = Some(*seq);
        runs.push(run);
    }
    // Every listing of a seq, by run, in log order.
    let mut listings: HashMap<(usize, u64), Vec<usize>> = HashMap::new();
    for (index, (_, event)) in events.iter().enumerate() {
        if let Event::TurnStarted(turn) = event
            && turn.agent_id == agent
            && let Some(inputs) = &turn.inputs
        {
            for listed in inputs {
                listings
                    .entry((runs[index], *listed))
                    .or_default()
                    .push(index);
            }
        }
    }
    // The next turn carrying neither `inputs` nor `nudge` after each
    // index, within its run.
    let mut legacy: Vec<Option<usize>> = vec![None; events.len()];
    let mut next: Option<usize> = None;
    for index in (0..events.len()).rev() {
        if index + 1 < events.len() && runs[index + 1] != runs[index] {
            next = None;
        }
        legacy[index] = next;
        if let Event::TurnStarted(turn) = &events[index].1
            && turn.agent_id == agent
            && turn.inputs.is_none()
            && !turn.nudge
        {
            next = Some(index);
        }
    }
    let mut out = vec![None; events.len()];
    let mut steer: Option<(&str, Delivery)> = None;
    for (index, (seq, event)) in events.iter().enumerate() {
        match event {
            Event::AgentSteered(s) if s.agent_id == agent => {
                steer = Some((s.text.as_str(), s.delivery));
            }
            Event::AgentInput(input) if input.agent_id == agent => {
                let paired = steer.take().is_some_and(|(text, delivery)| {
                    delivery == Delivery::Injected && text == input.text
                });
                let injected = input.injected || paired;
                let listed = listings
                    .get(&(runs[index], *seq))
                    .and_then(|at| at.iter().copied().find(|turn| *turn > index));
                out[index] = Some(match (listed, injected) {
                    (Some(turn), _) => Consumer::Turn(turn),
                    (None, true) => Consumer::Injected,
                    (None, false) => legacy[index].map_or(Consumer::Queued, Consumer::Turn),
                });
            }
            _ => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::{AgentInput, AgentSteered, TurnStarted};

    const AGENT: &str = "a1";

    fn input(text: &str) -> Event {
        Event::AgentInput(AgentInput {
            agent_id: AGENT.to_owned(),
            text: text.to_owned(),
            ..AgentInput::default()
        })
    }

    fn listing(inputs: &[u64]) -> Event {
        Event::TurnStarted(TurnStarted {
            agent_id: AGENT.to_owned(),
            nudge: false,
            inputs: Some(inputs.to_vec()),
        })
    }

    fn legacy() -> Event {
        Event::TurnStarted(TurnStarted {
            agent_id: AGENT.to_owned(),
            ..TurnStarted::default()
        })
    }

    fn nudge() -> Event {
        Event::TurnStarted(TurnStarted {
            agent_id: AGENT.to_owned(),
            nudge: true,
            inputs: None,
        })
    }

    fn numbered(events: Vec<Event>) -> Vec<(u64, Event)> {
        (1..).zip(events).collect()
    }

    #[test]
    fn a_listing_turn_consumes_only_the_seqs_it_lists() {
        // input(1) input(2) turn[1](3) turn[2](4)
        let events = numbered(vec![input("a"), input("b"), listing(&[1]), listing(&[2])]);
        let found = consumers(&events, AGENT);
        assert_eq!(found[0], Some(Consumer::Turn(2)));
        assert_eq!(found[1], Some(Consumer::Turn(3)));
        assert_eq!(found[2], None);
    }

    #[test]
    fn an_unlisted_input_stays_queued_past_listing_and_nudge_turns() {
        let events = numbered(vec![input("a"), input("b"), listing(&[1]), nudge()]);
        let found = consumers(&events, AGENT);
        assert_eq!(found[1], Some(Consumer::Queued));
    }

    #[test]
    fn a_legacy_turn_consumes_positionally_unless_a_later_turn_lists_the_input() {
        // input(1) input(2) legacy(3) turn[2](4): the listing wins for 2.
        let events = numbered(vec![input("a"), input("b"), legacy(), listing(&[2])]);
        let found = consumers(&events, AGENT);
        assert_eq!(found[0], Some(Consumer::Turn(2)));
        assert_eq!(found[1], Some(Consumer::Turn(3)));
    }

    #[test]
    fn a_nudge_turn_never_consumes() {
        let events = numbered(vec![input("a"), nudge(), legacy()]);
        assert_eq!(consumers(&events, AGENT)[0], Some(Consumer::Turn(2)));
    }

    #[test]
    fn an_injected_steer_is_consumed_by_its_running_turn_unless_listed_later() {
        let steered = |text: &str| {
            Event::AgentSteered(AgentSteered {
                agent_id: AGENT.to_owned(),
                delivery: Delivery::Injected,
                text: text.to_owned(),
            })
        };
        // turn(1) steered(2) input(3) steered(4) input(5) turn[5](6)
        let events = numbered(vec![
            listing(&[]),
            steered("kept"),
            input("kept"),
            steered("refused"),
            input("refused"),
            listing(&[5]),
        ]);
        let found = consumers(&events, AGENT);
        assert_eq!(found[2], Some(Consumer::Injected));
        assert_eq!(found[4], Some(Consumer::Turn(5)));
    }

    #[test]
    fn a_flagged_input_is_consumed_by_its_running_turn_without_a_steer_record() {
        // turn(1) input!(2) input!(3) turn[3](4)
        let flagged = |text: &str| {
            Event::AgentInput(AgentInput {
                agent_id: AGENT.to_owned(),
                text: text.to_owned(),
                injected: true,
                ..AgentInput::default()
            })
        };
        let events = numbered(vec![
            listing(&[]),
            flagged("kept"),
            flagged("refused"),
            listing(&[3]),
        ]);
        let found = consumers(&events, AGENT);
        assert_eq!(found[1], Some(Consumer::Injected));
        assert_eq!(found[2], Some(Consumer::Turn(3)));
    }

    #[test]
    fn a_listed_seq_never_matches_across_a_seq_reset() {
        // Segment one: input(5) legacy(6). Segment two restarts at 1:
        // input(1) ... turn[5](5) names segment two's own seq 5.
        let events = vec![
            (5, input("old")),
            (6, legacy()),
            (1, input("x")),
            (5, input("new")),
            (7, listing(&[5])),
        ];
        let found = consumers(&events, AGENT);
        assert_eq!(found[0], Some(Consumer::Turn(1)));
        assert_eq!(found[2], Some(Consumer::Queued));
        assert_eq!(found[3], Some(Consumer::Turn(4)));
    }
}
