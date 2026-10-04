//! Shared event-log inspection helpers usable by fake and live tests
//! alike.

use ctx::wire::{Event, SessionState};

/// The number of `session.state` completions in the log, one per
/// completed turn cycle.
pub(crate) fn completions(events: &[Event]) -> usize {
    events
        .iter()
        .filter(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Completed))
        .count()
}

/// The log index of the agent's `n`th `turn.started`, counting from 0.
pub(crate) fn nth_turn_start(events: &[Event], agent: &str, n: usize) -> Option<usize> {
    events
        .iter()
        .enumerate()
        .filter(|(_, e)| matches!(e, Event::TurnStarted(t) if t.agent_id == agent))
        .nth(n)
        .map(|(i, _)| i)
}

/// Every `agent.carry` lands after its turn's `turn.started` and before
/// that turn's content: the agent's last turn or content event before
/// the record is the turn start.
pub(crate) fn assert_carry_follows_turn_started(events: &[Event]) {
    for (i, event) in events.iter().enumerate() {
        let Event::AgentCarry(carry) = event else {
            continue;
        };
        let previous = events[..i].iter().rev().find(|e| match e {
            Event::TurnStarted(t) => t.agent_id == carry.agent_id,
            Event::AgentText(t) => t.agent_id == carry.agent_id,
            Event::AgentReasoning(r) => r.agent_id == carry.agent_id,
            Event::ToolStarted(t) => t.agent_id == carry.agent_id,
            _ => false,
        });
        assert!(
            matches!(previous, Some(Event::TurnStarted(_))),
            "agent.carry must follow its turn.started ahead of any content, got {previous:?}"
        );
    }
}
