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
