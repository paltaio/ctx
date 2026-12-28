//! Wake-ups: a child's turn end becomes input for its parent.
//!
//! Each wake-up is built once from the turn-end record on the child's disk
//! and announced with `child.finished` on the parent. A parent with a live
//! worker gets it as `internal.wake`; for a parent without one, the
//! supervisor appends it to the parent's transcript as a `queued` record
//! and queues the parent, so the worker's first grant runs it. A wake-up
//! whose append fails is held here and tried again at the next delivery to
//! that parent and before every worker start for it. Per child, wake-ups
//! go out in ascending turn order.

use super::WorkerId;
use super::hub::Hub;
use super::workers::{ForwardKind, Worker};
use crate::internal::{Forwarded, Payload, ShutdownReason, Wake};
use crate::log;
use crate::protocol::{self, ChildFinished, Event, Reason, SessionState, TurnFinished, TurnStatus};
use crate::store::{StoreErrorKind, TurnEnd, read_turn_body, read_turn_ends};

/// The child's answer in a wake-up keeps this many characters.
const BODY_CHARS: usize = 8000;
/// The error message on a wake-up's first line keeps this many characters.
const MESSAGE_CHARS: usize = 500;
const BODY_CUT: &str = "[truncated; call agent_status with this id for the full result]";

/// The first line of the wake-up for turn end `end` of `child`. A failed
/// or timed out turn names its error kind and, when known, the first
/// [`MESSAGE_CHARS`] characters of its message.
fn first_line(child: &str, end: &TurnEnd, message: Option<&str>) -> String {
    let status = protocol::wire_name(&end.status);
    match end.status {
        TurnStatus::Interrupted if end.state == SessionState::Killed => format!(
            "[subagent {child} finished: interrupted; it was ended and accepts no more messages]"
        ),
        TurnStatus::Failed | TurnStatus::Timeout => {
            let kind = protocol::wire_name(&end.reason.unwrap_or(Reason::Unknown));
            match message {
                Some(message) => {
                    let message: String = message.chars().take(MESSAGE_CHARS).collect();
                    format!("[subagent {child} finished: {status}: {kind}: {message}]")
                }
                None => format!("[subagent {child} finished: {status}: {kind}]"),
            }
        }
        _ => format!("[subagent {child} finished: {status}]"),
    }
}

/// The wake-up text: the first line, then the child's answer cut to
/// [`BODY_CHARS`] characters, with [`BODY_CUT`] on a line after it when it
/// was cut.
fn wake_text(first: String, body: Option<&str>) -> String {
    let Some(body) = body else {
        return first;
    };
    let kept: String = body.chars().take(BODY_CHARS).collect();
    let cut = kept.len() < body.len();
    let mut text = format!("{first}\n{kept}");
    if cut {
        text.push('\n');
        text.push_str(BODY_CUT);
    }
    text
}

fn build_wake(child: &str, end: &TurnEnd, message: Option<&str>, body: Option<&str>) -> Wake {
    Wake {
        child: child.to_owned(),
        child_turn: end.turn,
        status: end.status,
        text: wake_text(first_line(child, end, message), body),
    }
}

impl Hub {
    /// The parent `parent` takes wake-ups: it is indexed, not killed and
    /// not being ended, as a member of an end's set or after its worker's
    /// exit.
    fn takes_wakes(&self, parent: &str) -> bool {
        self.sessions.rows.get(parent).is_some_and(|row| {
            row.state() != SessionState::Killed
                && row.summary().state() != SessionState::Killed
                && row.ending.is_none()
                && !row.end_on_exit
        }) && !self.being_ended(parent)
    }

    /// A worker's `turn.finished` for `sid`. A turn that failed for storage
    /// left no record and wakes nobody; the supervisor's own record for it
    /// does, with this message.
    pub(super) fn turn_finished(&mut self, sid: &str, finished: &TurnFinished) {
        let message = finished.error.as_ref().map(|e| e.message.clone());
        let Some(row) = self.sessions.rows.get_mut(sid) else {
            return;
        };
        row.finished = Some((finished.turn, message.clone()));
        if finished
            .error
            .as_ref()
            .is_some_and(|e| e.kind == Reason::Storage)
        {
            return;
        }
        let reported = TurnEnd {
            turn: finished.turn,
            state: SessionState::Completed,
            status: finished.status,
            reason: match finished.status {
                TurnStatus::Interrupted => Some(Reason::Interrupted),
                _ => finished.error.as_ref().map(|e| e.kind),
            },
            compact: false,
            wake: true,
        };
        self.child_turn_ended(sid, finished.turn, message.as_deref(), Some(reported));
    }

    /// After the exit of `sid`'s worker and the reread: a turn end on disk
    /// newer than the last `turn.finished` seen or emitted for the session
    /// was never announced, so its wake-up is produced now, with no
    /// message.
    pub(super) fn unreported_turn_end(&mut self, sid: &str) {
        let Some(row) = self.sessions.rows.get(sid) else {
            return;
        };
        if row.parent().is_none() {
            return;
        }
        let Some(turn) = row
            .summary()
            .last_state()
            .filter(|state| state.status.is_some())
            .map(|state| state.turn)
        else {
            return;
        };
        if row.finished.as_ref().is_some_and(|(seen, _)| *seen >= turn) {
            return;
        }
        if let Some(row) = self.sessions.rows.get_mut(sid) {
            row.finished = Some((turn, None));
        }
        self.child_turn_ended(sid, turn, None, None);
    }

    /// The message of the last `turn.finished` seen or emitted for `sid`,
    /// when it was for turn `turn`.
    pub(super) fn finished_message(&self, sid: &str, turn: u64) -> Option<String> {
        self.sessions
            .rows
            .get(sid)
            .and_then(|row| row.finished.as_ref())
            .filter(|(t, _)| *t == turn)
            .and_then(|(_, message)| message.clone())
    }

    /// Turn `turn` of `child` ended and its record is on disk: the parent
    /// gets the wake-up, unless the turn compacted the child, was ended by
    /// the parent's `agent_cancel`, or the parent takes no wake-ups. The
    /// record and the answer are read backward from the end of the child's
    /// active segment. If the read fails or a rotation removed the record,
    /// `reported` supplies the outcome without a body.
    pub(super) fn child_turn_ended(
        &mut self,
        child: &str,
        turn: u64,
        message: Option<&str>,
        reported: Option<TurnEnd>,
    ) {
        let Some(parent) = self
            .sessions
            .rows
            .get(child)
            .and_then(|row| row.parent().map(str::to_owned))
        else {
            return;
        };
        if !self.takes_wakes(&parent)
            || self
                .sessions
                .rows
                .get(&parent)
                .is_some_and(|row| row.summary().is_delivered(child, turn))
        {
            return;
        }
        let read = match read_turn_body(self.lock.state(), child, turn) {
            Ok(read) => {
                for line in &read.skipped {
                    log::warn(line);
                }
                Some(read)
            }
            Err(e) => {
                log::warn(format_args!("session {child}: {e}"));
                None
            }
        };
        let found = read.as_ref().and_then(|r| r.end);
        let body = found.and(read.as_ref()).and_then(|r| r.body.as_deref());
        let Some(end) = found.or(reported) else {
            log::warn(format_args!(
                "session {child}: the end of turn {turn} is not on disk; its parent is not woken"
            ));
            return;
        };
        if end.compact || !end.wake {
            return;
        }
        let wake = build_wake(child, &end, message, body);
        self.announce_wake(&parent, &wake);
        if let Some(row) = self.sessions.rows.get_mut(&parent) {
            row.wakes.push(wake);
        }
        self.flush_wakes(&parent);
    }

    fn announce_wake(&mut self, parent: &str, wake: &Wake) {
        self.publish(
            parent,
            &Event::ChildFinished(ChildFinished {
                agent_id: parent.to_owned(),
                child: wake.child.clone(),
                child_turn: wake.child_turn,
                status: wake.status,
            }),
        );
    }

    /// Delivers the wake-ups held for `parent`: to its live worker, or onto
    /// its transcript when it has none, which queues it. A worker that was
    /// told to stop gets none; they take the append after its exit. An idle
    /// worker with no free slot is stopped first.
    pub(super) fn flush_wakes(&mut self, parent: &str) {
        let takes = self.takes_wakes(parent);
        let Some(row) = self.sessions.rows.get_mut(parent) else {
            return;
        };
        if row.wakes.is_empty() {
            return;
        }
        if !takes {
            row.wakes.clear();
            return;
        }
        match row.worker {
            Some(wid) => {
                let Some((stopping, idle)) =
                    self.workers.get(&wid).map(|w| (w.stopping, w.is_idle()))
                else {
                    return;
                };
                if stopping {
                    return;
                }
                if idle && self.free_slots() == 0 {
                    self.stop_worker(wid, ShutdownReason::Idle);
                    return;
                }
                let wakes = self
                    .sessions
                    .rows
                    .get_mut(parent)
                    .map(|row| std::mem::take(&mut row.wakes))
                    .unwrap_or_default();
                for wake in wakes {
                    self.forward_wake(wid, parent, wake);
                }
            }
            None => {
                if self.append_wakes(parent) {
                    self.schedule(parent);
                    self.pump();
                }
            }
        }
    }

    /// Sends a wake-up to `parent`'s worker, as a grant when the worker is
    /// idle and the supervisor is not stopping; it is kept until the
    /// worker answers.
    fn forward_wake(&mut self, wid: WorkerId, parent: &str, wake: Wake) {
        let grant = self.shutdown.is_none()
            && self.workers.get(&wid).is_some_and(Worker::is_idle)
            && self.free_slots() > 0;
        let forwarded = Forwarded {
            request: &wake,
            grant,
            resolved: None,
        };
        let sent = self.forward_id(
            wid,
            ForwardKind::Wake,
            None,
            Wake::TYPE,
            serde_json::to_value(&forwarded),
        );
        match (sent, self.workers.get_mut(&wid)) {
            (Some(id), Some(worker)) => {
                if grant {
                    worker.issued += 1;
                    worker.slot = true;
                    worker.idle_since = None;
                }
                worker.wakes.push((id, wake));
            }
            _ => {
                if let Some(row) = self.sessions.rows.get_mut(parent) {
                    row.wakes.push(wake);
                }
            }
        }
    }

    /// Appends the wake-ups held for `parent`, which has no worker, in
    /// order, under its lock, an owed record settled first. A pair the
    /// transcript already records is skipped. The first failure logs an
    /// error and keeps it and the rest held; a killed parent drops them.
    /// Returns whether a record was written.
    pub(super) fn append_wakes(&mut self, parent: &str) -> bool {
        let wakes = match self.sessions.rows.get_mut(parent) {
            Some(row) if !row.wakes.is_empty() => std::mem::take(&mut row.wakes),
            _ => return false,
        };
        let mut held = Vec::new();
        let mut wrote = false;
        let opened = self.settle_owed(parent).and_then(|()| {
            self.lock
                .open_session(parent, self.sessions.summary(parent))
        });
        let summary = match opened {
            Err(e) => {
                log::error(format_args!(
                    "session {parent}: cannot append wake-ups: {e}"
                ));
                held = wakes;
                None
            }
            Ok(mut session) => {
                let mut left = wakes.into_iter();
                while let Some(wake) = left.next() {
                    match session.queue_wake(&wake.child, wake.child_turn, wake.text.clone()) {
                        Ok(written) => wrote |= written,
                        Err(e) if matches!(*e, StoreErrorKind::Ended { .. }) => break,
                        Err(e) => {
                            log::error(format_args!(
                                "session {parent}: cannot append a wake-up: {e}"
                            ));
                            held.push(wake);
                            held.extend(left);
                            break;
                        }
                    }
                }
                Some(session.summary().clone())
            }
        };
        if let Some(row) = self.sessions.rows.get_mut(parent) {
            if wrote && let Some(summary) = summary {
                row.replace_summary(summary);
            }
            held.append(&mut row.wakes);
            row.wakes = held;
        }
        if wrote {
            self.measure(parent);
        }
        wrote
    }

    /// After `sid`'s worker exited: the wake-ups it had not answered, then
    /// those held, go onto its transcript, except the pairs the reread
    /// shows recorded. A session that is killed or being ended drops them.
    pub(super) fn wakes_after_exit(&mut self, sid: &str, unanswered: Vec<(String, Wake)>) {
        let takes = self.takes_wakes(sid);
        let Some(row) = self.sessions.rows.get_mut(sid) else {
            return;
        };
        let held = std::mem::take(&mut row.wakes);
        let mut wakes: Vec<Wake> = unanswered.into_iter().map(|(_, wake)| wake).collect();
        wakes.extend(held);
        if !takes {
            return;
        }
        let summary = row.summary();
        wakes.retain(|wake| !summary.is_delivered(&wake.child, wake.child_turn));
        row.wakes = wakes;
        self.append_wakes(sid);
    }

    /// Recovers the wake-ups of `parent`'s children from their transcripts
    /// and appends them with the ones already held. When every wake-up of
    /// a child it read is on the transcript, the child is marked with the
    /// last turn read, and later passes skip it until it has a newer turn.
    pub(super) fn reconcile_and_append(&mut self, parent: &str) {
        let read = self.reconcile_children(parent);
        self.append_wakes(parent);
        let Some(row) = self.sessions.rows.get(parent) else {
            return;
        };
        let done: Vec<(String, u64)> = read
            .into_iter()
            .filter(|(child, _)| !row.wakes.iter().any(|w| w.child == *child))
            .collect();
        for (child, turn) in done {
            if let Some(child) = self.sessions.rows.get_mut(&child) {
                child.reconciled = Some(turn);
            }
        }
    }

    /// Recovers the wake-ups of `parent`'s children from their transcripts,
    /// each read backward from the end of its active segment: every turn
    /// end above the last turn delivered or held for that child, in
    /// ascending turn order, joins the held wake-ups of `parent`. Turn ends
    /// only archived segments hold are not recovered. A child marked with a
    /// turn at least its last is skipped. Returns each child read with the
    /// last turn its read found.
    fn reconcile_children(&mut self, parent: &str) -> Vec<(String, u64)> {
        let mut read = Vec::new();
        let Some(row) = self.sessions.rows.get(parent) else {
            return read;
        };
        if row.summary().state() == SessionState::Killed {
            return read;
        }
        let behind: Vec<(String, u64)> = self
            .sessions
            .rows
            .iter()
            .filter(|(_, child)| child.parent() == Some(parent))
            .filter_map(|(sid, child)| {
                let held = row
                    .wakes
                    .iter()
                    .filter(|w| w.child == *sid)
                    .map(|w| w.child_turn);
                let delivered = row
                    .summary()
                    .delivered()
                    .get(sid)
                    .copied()
                    .into_iter()
                    .chain(held)
                    .max()
                    .unwrap_or(0);
                let last = child
                    .live
                    .as_ref()
                    .map_or(0, |live| live.turn)
                    .max(child.summary().turn());
                let marked = child.reconciled.is_some_and(|turn| last <= turn);
                (last > delivered && !marked).then(|| (sid.clone(), delivered))
            })
            .collect();
        for (child, delivered) in behind {
            let turns = match read_turn_ends(self.lock.state(), &child, delivered) {
                Ok(turns) => turns,
                Err(e) => {
                    log::warn(format_args!("session {child}: {e}"));
                    continue;
                }
            };
            for line in &turns.skipped {
                log::warn(line);
            }
            read.push((child.clone(), turns.last.unwrap_or(0)));
            if let Some(first) = turns.first
                && first > delivered + 1
            {
                log::warn(format_args!(
                    "session {child}: the ends of turns {} to {} are only in archived \
                     segments; they wake nobody",
                    delivered + 1,
                    first - 1
                ));
            }
            let owed = self.sessions.rows.get(&child).and_then(|row| row.owed);
            for (end, body) in &turns.ends {
                if end.compact || !end.wake || owed.is_some_and(|owed| owed.turn() == end.turn) {
                    continue;
                }
                let wake = build_wake(&child, end, None, body.as_deref());
                self.announce_wake(parent, &wake);
                if let Some(row) = self.sessions.rows.get_mut(parent) {
                    row.wakes.push(wake);
                }
            }
        }
        read
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn end(status: TurnStatus, state: SessionState, reason: Option<Reason>) -> TurnEnd {
        TurnEnd {
            turn: 3,
            state,
            status,
            reason,
            compact: false,
            wake: true,
        }
    }

    #[test]
    fn the_first_line_follows_the_turn_status() {
        let child = "s0192f3a1b2c3d4e5f6b0";
        let completed = end(TurnStatus::Completed, SessionState::Completed, None);
        assert_eq!(
            first_line(child, &completed, None),
            "[subagent s0192f3a1b2c3d4e5f6b0 finished: completed]"
        );
        let interrupted = end(
            TurnStatus::Interrupted,
            SessionState::Completed,
            Some(Reason::Interrupted),
        );
        assert_eq!(
            first_line(child, &interrupted, None),
            "[subagent s0192f3a1b2c3d4e5f6b0 finished: interrupted]"
        );
        let killed = end(TurnStatus::Interrupted, SessionState::Killed, None);
        assert_eq!(
            first_line(child, &killed, None),
            "[subagent s0192f3a1b2c3d4e5f6b0 finished: interrupted; it was ended and accepts \
             no more messages]"
        );
        let failed = end(
            TurnStatus::Failed,
            SessionState::Failed,
            Some(Reason::RateLimited),
        );
        assert_eq!(
            first_line(child, &failed, Some("slow down")),
            "[subagent s0192f3a1b2c3d4e5f6b0 finished: failed: rate_limited: slow down]"
        );
        assert_eq!(
            first_line(child, &failed, None),
            "[subagent s0192f3a1b2c3d4e5f6b0 finished: failed: rate_limited]"
        );
        let timeout = end(
            TurnStatus::Timeout,
            SessionState::Failed,
            Some(Reason::TurnTimeout),
        );
        let long = "\u{e9}".repeat(600);
        assert_eq!(
            first_line(child, &timeout, Some(&long)),
            format!(
                "[subagent s0192f3a1b2c3d4e5f6b0 finished: timeout: turn_timeout: {}]",
                "\u{e9}".repeat(500)
            )
        );
    }

    #[test]
    fn the_body_is_cut_at_8000_characters_with_a_line_saying_so() {
        assert_eq!(wake_text("[first]".into(), None), "[first]");
        assert_eq!(wake_text("[first]".into(), Some("Done.")), "[first]\nDone.");
        let exact = "\u{e9}".repeat(BODY_CHARS);
        assert_eq!(
            wake_text("[first]".into(), Some(&exact)),
            format!("[first]\n{exact}")
        );
        let over = format!("{exact}x");
        assert_eq!(
            wake_text("[first]".into(), Some(&over)),
            format!(
                "[first]\n{exact}\n[truncated; call agent_status with this id for the full \
                 result]"
            )
        );
    }
}
