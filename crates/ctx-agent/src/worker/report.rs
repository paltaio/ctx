//! What a worker tells its supervisor and clients about the session: the
//! `internal.state` report and the attach snapshot.

use crate::internal::State;
use crate::protocol::{ContextUsage, Inflight, PendingCallback, Snapshot};
use crate::store::Summary;

fn count(n: usize) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}

/// The full report of the session as its transcript stands, with the
/// context usage after the last step and the number of callback calls
/// awaiting a result.
pub(super) fn state(
    summary: &Summary,
    grants: u64,
    context: Option<ContextUsage>,
    pending: usize,
) -> State {
    State {
        state: summary.state(),
        reason: summary.reason(),
        turn: summary.turn(),
        queued: count(summary.pending().len()),
        pending_callbacks: count(pending),
        title: summary.title().map(str::to_owned),
        preview: summary.preview().map(str::to_owned),
        model: summary.model().to_owned(),
        provider: summary.provider().name().to_owned(),
        totals: summary.totals(),
        last_item: summary.last_item(),
        context,
        grants,
    }
}

/// The attach snapshot with the step in progress and the callback calls
/// awaiting a result; the supervisor sets `seq` and `context` when it
/// subscribes the connection.
pub(super) fn snapshot(
    summary: &Summary,
    inflight: Option<Inflight>,
    pending: Vec<PendingCallback>,
) -> Snapshot {
    Snapshot {
        session: summary.session().to_owned(),
        seq: 0,
        state: summary.state(),
        turn: summary.turn(),
        parent: summary.header().parent.clone(),
        provider: summary.provider().name().to_owned(),
        model: summary.model().to_owned(),
        effort: summary.effort(),
        compaction: summary.compaction(),
        last_item: summary.last_item(),
        queued: count(summary.pending().len()),
        usage: summary.totals().usage,
        context: None,
        pending,
        inflight,
    }
}
