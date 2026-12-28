//! `session.end` on a session and its descendants, and `session.delete`.

use std::collections::HashSet;

use serde_json::json;

use super::hub::{Hub, Waiting, announce_deleted};
use super::workers::{ForwardKind, KillRecord, Worker};
use super::{ConnId, conflict, ended, gone, not_found};
use crate::internal::{EndForward, ShutdownReason};
use crate::log;
use crate::protocol::{ErrorReason, Request, ResFrame, SessionTarget, WireError};
use crate::store::{StoreError, StoreErrorKind};

/// One `session.end` in progress.
#[derive(Debug)]
pub(super) struct EndOp {
    client: (ConnId, String),
    /// Members whose `killed` record is not written yet.
    waiting: HashSet<String>,
    /// Members whose lock another process holds.
    skipped: Vec<String>,
    error: Option<WireError>,
    /// The target, when the end is its parent's `agent_cancel`.
    cancelled: Option<String>,
    /// Every member of the set: the target and its descendants.
    members: HashSet<String>,
}

impl EndOp {
    /// Whether `sid` is a member of this end's set.
    pub(super) fn has(&self, sid: &str) -> bool {
        self.members.contains(sid)
    }

    /// Whether this end is the `agent_cancel` of `sid`'s parent.
    pub(super) fn cancels(&self, sid: &str) -> bool {
        self.cancelled.as_deref() == Some(sid)
    }
}

impl Hub {
    /// Ends a session and every session whose parent chain reaches it, all
    /// at once, and answers once each has its `killed` record. With
    /// `cancel`, the end is the parent's `agent_cancel`: the turn it ends
    /// in the target wakes nobody. When the target's `killed` record fails
    /// because another process holds its lock, no descendant is ended.
    pub(super) fn end(&mut self, conn: ConnId, id: String, target: SessionTarget, cancel: bool) {
        let sid = target.session;
        if !self.sessions.rows.contains_key(&sid) {
            self.fail(conn, id, not_found(&sid));
            return;
        }
        let descendants = match self.lock.descendants(&sid, &self.unreadable) {
            Ok(descendants) => descendants,
            Err(e) => {
                self.fail(conn, id, WireError::from(&e));
                return;
            }
        };
        self.next_end += 1;
        let op = self.next_end;
        self.ends.insert(
            op,
            EndOp {
                client: (conn, id),
                waiting: HashSet::new(),
                skipped: Vec::new(),
                error: None,
                cancelled: cancel.then(|| sid.clone()),
                members: std::iter::once(sid.clone())
                    .chain(descendants.iter().cloned())
                    .collect(),
            },
        );
        if self.end_member(op, &sid, true) {
            for member in descendants {
                self.end_member(op, &member, false);
            }
        }
        self.finish_end_if_done(op);
    }

    /// Ends one member of an end's set. Its held wake-ups are dropped; for
    /// a member without a worker, its run-queue entry and held compact go
    /// too, once its `killed` record is written, and a member whose record
    /// fails is left as it was. Returns false only when another process
    /// holds the lock of the target.
    fn end_member(&mut self, op: u64, sid: &str, target: bool) -> bool {
        let (owner, worker) = self
            .sessions
            .rows
            .get(sid)
            .map_or((None, None), |row| (row.ending, row.worker));
        if (owner.is_some() || worker.is_some())
            && let Some(row) = self.sessions.rows.get_mut(sid)
        {
            row.wakes.clear();
        }
        if owner.is_some() {
            self.wait_for(op, sid);
            return true;
        }
        let cancel = self.ends.get(&op).is_some_and(|end| end.cancels(sid));
        if let Some(wid) = worker {
            let stopping = self.workers.get(&wid).is_some_and(|w| w.stopping);
            if let Some(row) = self.sessions.rows.get_mut(sid) {
                row.ending = Some(op);
            }
            self.wait_for(op, sid);
            let target = EndForward {
                session: sid.to_owned(),
                wake: !cancel,
            };
            if !stopping && !self.forward(wid, ForwardKind::End, None, "session.end", &target) {
                self.member_error(sid, &gone());
                self.member_done(sid);
            }
            return true;
        }
        match self.end_without_worker(sid) {
            Ok(()) => {
                self.queue
                    .retain(|w| !matches!(w, Waiting::Run(s) if s == sid));
                let held = self.sessions.rows.get_mut(sid).and_then(|row| {
                    row.wakes.clear();
                    row.scheduled = false;
                    row.held_compact.take()
                });
                if let Some(held) = held {
                    self.fail(held.conn, held.id, ended(sid));
                }
                true
            }
            Err(e) if !target && matches!(*e, StoreErrorKind::OwnedElsewhere { .. }) => {
                log::warn(format_args!(
                    "session {sid}: not ended, its lock is held by another process"
                ));
                if let Some(end) = self.ends.get_mut(&op) {
                    end.skipped.push(sid.to_owned());
                }
                true
            }
            Err(e) => {
                let held_elsewhere = matches!(*e, StoreErrorKind::OwnedElsewhere { .. });
                if let Some(end) = self.ends.get_mut(&op) {
                    end.error.get_or_insert_with(|| WireError::from(&e));
                }
                !held_elsewhere
            }
        }
    }

    fn wait_for(&mut self, op: u64, sid: &str) {
        if let Some(end) = self.ends.get_mut(&op) {
            end.waiting.insert(sid.to_owned());
        }
    }

    /// Whether `sid` is being ended: a member of the set of a
    /// `session.end` not answered yet.
    pub(super) fn being_ended(&self, sid: &str) -> bool {
        self.ends.values().any(|end| end.has(sid))
    }

    /// Writes `killed` for a session without a worker, with the turn
    /// events of a turn it ends; nothing when it is killed already.
    pub(super) fn end_without_worker(&mut self, sid: &str) -> Result<(), StoreError> {
        self.settle_owed(sid)?;
        self.kill_records(sid, KillRecord::End).map(|_| ())
    }

    /// A member's end failed; the ends waiting for it answer `internal`.
    pub(super) fn member_failed(&mut self, sid: &str, e: &StoreError) {
        self.member_error(sid, &WireError::from(e));
    }

    /// A member's end failed with `error`; the ends waiting for it answer
    /// with the first such error.
    pub(super) fn member_error(&mut self, sid: &str, error: &WireError) {
        for end in self.ends.values_mut() {
            if end.waiting.contains(sid) {
                end.error.get_or_insert_with(|| error.clone());
            }
        }
    }

    /// A member has its `killed` record, or its end failed.
    pub(super) fn member_done(&mut self, sid: &str) {
        if let Some(row) = self.sessions.rows.get_mut(sid) {
            row.ending = None;
        }
        let ops: Vec<u64> = self
            .ends
            .iter_mut()
            .filter_map(|(&op, end)| end.waiting.remove(sid).then_some(op))
            .collect();
        for op in ops {
            self.finish_end_if_done(op);
        }
    }

    fn finish_end_if_done(&mut self, op: u64) {
        if self.ends.get(&op).is_none_or(|end| !end.waiting.is_empty()) {
            return;
        }
        let Some(end) = self.ends.remove(&op) else {
            return;
        };
        let (conn, id) = end.client;
        let res = match end.error {
            Some(error) => ResFrame::err(id, error),
            None => ResFrame::ok(id, Some(json!({ "skipped": end.skipped }))),
        };
        self.conns.respond(conn, res);
    }

    /// Removes a session and its descendants. Workers of the set that are
    /// not in a turn are stopped first and the request waits for them; one
    /// in a turn fails it `busy`.
    pub(super) fn delete(&mut self, conn: ConnId, id: String, target: SessionTarget) {
        let sid = target.session;
        if !self.sessions.rows.contains_key(&sid) {
            self.fail(conn, id, not_found(&sid));
            return;
        }
        let tree = self.sessions.tree(&sid);
        let workers: Vec<_> = tree
            .iter()
            .filter_map(|member| self.sessions.rows.get(member).and_then(|row| row.worker))
            .collect();
        if workers
            .iter()
            .any(|wid| self.workers.get(wid).is_some_and(Worker::busy))
        {
            let error = conflict(
                ErrorReason::Busy,
                format!("a session of {sid}'s tree has a turn in progress"),
            );
            self.fail(conn, id, error);
            return;
        }
        if let Some(&wid) = workers.first() {
            for &wid in &workers {
                self.stop_worker(wid, ShutdownReason::Idle);
            }
            let waits_on = self
                .workers
                .get(&wid)
                .map_or_else(|| sid.clone(), |w| w.sid.clone());
            self.park(
                &waits_on,
                conn,
                id,
                Request::SessionDelete(SessionTarget { session: sid }),
            );
            return;
        }
        let deleted = {
            let Self {
                lock,
                sessions,
                conns,
                unreadable,
                ..
            } = self;
            lock.delete_session(&sid, unreadable, |sids| {
                announce_deleted(sessions, conns, sids);
            })
        };
        match deleted {
            Ok(sids) => {
                self.forget_deleted(&sids);
                self.conns.respond(conn, ResFrame::ok(id, None));
            }
            Err(e) => self.fail(conn, id, WireError::from(&e)),
        }
    }

    pub(super) fn forget_deleted(&mut self, sids: &[String]) {
        for removed in sids {
            let Some(row) = self.sessions.rows.remove(removed) else {
                continue;
            };
            for parked in row.parked {
                self.fail(parked.conn, parked.id, not_found(removed));
            }
            if let Some(held) = row.held_compact {
                self.fail(held.conn, held.id, not_found(removed));
            }
        }
        self.queue
            .retain(|w| !matches!(w, Waiting::Run(s) if sids.contains(s)));
    }
}
