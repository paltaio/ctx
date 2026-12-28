//! Crash and restart recovery: restarts after a worker's crash, the
//! crash loop that stops them, and resumes of turns left open on disk.

use std::collections::HashSet;
use std::os::unix::process::ExitStatusExt;
use std::process::ExitStatus;
use std::time::{Duration, Instant};

use super::hub::{Hub, Timer, Waiting};
use super::rows::{Owed, PendingLaunch, Restart};
use super::workers::KillRecord;
use crate::log;
use crate::protocol::{
    EngineRestart, Event, Reason, SessionState, TurnError, TurnFinished, TurnStatus, Usage,
};
use crate::store::{RecoveryKind, StoreError, Summary, SupervisorSession, TurnEnd};

const MAX_ATTEMPTS: u32 = 5;
type EndWrite = Result<(Option<u64>, Summary), StoreError>;

fn write_end(mut session: SupervisorSession<'_>, owed: Owed) -> EndWrite {
    let summary = session.summary();
    if summary.turn() != owed.turn() {
        return Ok((None, summary.clone()));
    }
    if summary.state() == SessionState::Failed && summary.reason() == Some(owed.reason()) {
        // A failed rollback can leave the end visible before it is durable.
        session.sync_end()?;
    } else if summary.state().in_turn()
        || (matches!(owed, Owed::Storage(_)) && summary.state() != SessionState::Killed)
    {
        session.record_state(owed.state())?;
    } else {
        return Ok((None, summary.clone()));
    }
    Ok((Some(owed.turn()), session.summary().clone()))
}

/// The wait before the restart after a session's first, second and third
/// crash. The next crash within [`CRASH_WINDOW`] of the first fails the
/// session.
const BACKOFF: [Duration; 3] = [
    Duration::from_secs(1),
    Duration::from_secs(5),
    Duration::from_secs(30),
];
const CRASH_WINDOW: Duration = Duration::from_mins(10);
/// Test hook, read from the supervisor's environment: every restart
/// backoff is this many milliseconds.
const TEST_BACKOFF_VAR: &str = "CTX_AGENT_TEST_CRASH_BACKOFF_MS";

/// The restart backoffs, or the test hook's value for each when it is set
/// to a decimal number of milliseconds.
pub(super) fn restart_backoff() -> [Duration; 3] {
    crate::test_ms(TEST_BACKOFF_VAR).map_or(BACKOFF, |wait| [wait; 3])
}

/// How a crashed worker went away, as `engine.died` says it.
pub(super) fn crash_detail(status: ExitStatus, hung: bool) -> String {
    match (hung, status.code()) {
        (true, _) => "worker closed its output during a turn".to_owned(),
        (false, Some(code)) => format!("worker exited with code {code}"),
        (false, None) => format!(
            "worker killed by signal {}",
            status.signal().unwrap_or_default()
        ),
    }
}

pub(super) enum Recovery {
    Ready,
    Idle,
    Capped,
}

impl Hub {
    /// After a worker's crash: `engine.died`, then, while restarts last, a
    /// restart after its backoff when the session has an open turn or
    /// input to run. The restart resumes the open turn unless the crash
    /// left an interrupt unanswered. The crash after the last backoff
    /// stops restarts and fails an open turn for a crash loop.
    pub(super) fn crashed(&mut self, sid: &str, detail: String, interrupted: bool) {
        let Some(row) = self.sessions.rows.get_mut(sid) else {
            return;
        };
        let now = Instant::now();
        let attempt = row.crashes.note(now, CRASH_WINDOW);
        self.publish(
            sid,
            &Event::EngineDied(EngineRestart {
                agent_id: sid.to_owned(),
                attempt,
                detail,
            }),
        );
        if self.shutdown.is_some() {
            return;
        }
        let wait = usize::try_from(attempt.saturating_sub(1))
            .ok()
            .and_then(|i| self.backoff.get(i).copied());
        let Some(row) = self.sessions.rows.get_mut(sid) else {
            return;
        };
        let summary = row.summary();
        let open_turn = summary.state().in_turn();
        let runnable = !summary.pending().is_empty() && summary.state() != SessionState::Killed;
        let Some(wait) = wait else {
            row.resume = false;
            row.restart = None;
            if open_turn {
                let minutes = CRASH_WINDOW.as_secs() / 60;
                let message =
                    format!("the worker crashed {attempt} times within {minutes} minutes");
                let owed = Owed::CrashLoop(row.summary().turn());
                let written = self
                    .lock
                    .open_session(sid, self.sessions.summary(sid))
                    .and_then(|session| write_end(session, owed));
                self.crash_loop(sid, message, owed, written);
            }
            return;
        };
        if !open_turn && !runnable {
            return;
        }
        let due = now + wait;
        row.resume = !interrupted;
        row.restart = Some(Restart {
            attempt,
            backoff: true,
            due,
        });
        self.timers.add(
            due,
            Timer::Restart {
                session: sid.to_owned(),
                due,
            },
        );
    }

    /// The backoff ending at `due` is over: unless the restart it was set
    /// for is gone, the session waits for a run slot to restart.
    pub(super) fn restart_due(&mut self, sid: &str, due: Instant) {
        let Some(row) = self.sessions.rows.get_mut(sid) else {
            return;
        };
        let Some(restart) = &mut row.restart else {
            return;
        };
        if !restart.backoff || restart.due != due || self.shutdown.is_some() || row.worker.is_some()
        {
            return;
        }
        restart.backoff = false;
        self.schedule(sid);
        self.pump();
    }

    /// A worker answered `internal.init`. An ok answer clears the resume
    /// mark and, after a crash restart, `engine.resumed` says so; an error
    /// answer keeps the mark.
    pub(super) fn init_answered(&mut self, sid: &str, ok: bool) {
        let Some(row) = self.sessions.rows.get_mut(sid) else {
            return;
        };
        let restart = row.restart.take();
        if !ok {
            return;
        }
        row.resume = false;
        let Some(Restart { attempt, .. }) = restart else {
            return;
        };
        self.publish(
            sid,
            &Event::EngineResumed(EngineRestart {
                agent_id: sid.to_owned(),
                attempt,
                detail: "restarted the worker".to_owned(),
            }),
        );
    }

    /// Makes the owed turn end durable under the session lock and wakes
    /// the parent. A failure leaves the record owed.
    pub(super) fn record_end(&mut self, sid: &str, owed: Owed) -> Result<Option<u64>, StoreError> {
        let written = self
            .lock
            .open_session(sid, self.sessions.summary(sid))
            .and_then(|session| write_end(session, owed));
        self.apply_end(sid, owed, written)
    }

    fn apply_end(
        &mut self,
        sid: &str,
        owed: Owed,
        written: EndWrite,
    ) -> Result<Option<u64>, StoreError> {
        let Some(row) = self.sessions.rows.get_mut(sid) else {
            return written.map(|(turn, _)| turn);
        };
        match written {
            Ok((turn, summary)) => {
                row.replace_summary(summary);
                if let Some(turn) = turn {
                    let message = self.finished_message(sid, turn);
                    let end = TurnEnd {
                        turn,
                        state: SessionState::Failed,
                        status: TurnStatus::Failed,
                        reason: Some(owed.reason()),
                        compact: false,
                        wake: true,
                    };
                    self.child_turn_ended(sid, turn, message.as_deref(), Some(end));
                }
                if let Some(row) = self.sessions.rows.get_mut(sid) {
                    row.owed = None;
                }
                Ok(turn)
            }
            Err(e) => {
                row.owed = Some(owed);
                Err(e)
            }
        }
    }

    /// Check the cap before accepting input. Only a launch consumes a recovery.
    pub(super) fn prepare_recovery(
        &mut self,
        sid: &str,
        launch: bool,
    ) -> Result<Recovery, StoreError> {
        let Some(row) = self
            .sessions
            .rows
            .get_mut(sid)
            .filter(|row| row.resume || (launch && row.restart.is_some()))
        else {
            return Ok(Recovery::Ready);
        };
        let locked = self.lock.lock_session(sid)?;
        let summary = locked.read(Some(row.summary()))?;
        row.replace_summary(summary);
        let summary = row.summary();
        if !summary.state().in_turn() {
            if summary.state() == SessionState::Killed || summary.pending().is_empty() {
                drop(locked);
                self.cancel_recovery(sid);
                return Ok(Recovery::Idle);
            }
            row.resume = false;
            row.pending_launch = None;
            return Ok(Recovery::Ready);
        }
        if !row.resume {
            return Ok(Recovery::Ready);
        }
        let recovery = summary.recovery();
        let graceful = recovery.is_some_and(|r| r.latest == RecoveryKind::GracefulStop);
        if row.pending_launch.is_none()
            && !graceful
            && recovery.is_some_and(|r| r.attempts >= MAX_ATTEMPTS)
        {
            let owed = Owed::CrashLoop(summary.turn());
            let written = locked
                .open(Some(summary))
                .and_then(|session| write_end(session, owed));
            let message = format!("the turn reached its limit of {MAX_ATTEMPTS} crash recoveries");
            self.crash_loop(sid, message, owed, written);
            return Ok(Recovery::Capped);
        }
        if !launch {
            return Ok(Recovery::Ready);
        }
        let mut session = locked.open(Some(summary))?;
        match row.pending_launch {
            Some(PendingLaunch::Synced(_)) => {}
            Some(PendingLaunch::Unsynced(marker)) => session.sync_recovery(marker.latest)?,
            None => {
                let kind = if graceful {
                    RecoveryKind::GracefulResume
                } else {
                    RecoveryKind::Attempt
                };
                if let Err(error) = session.record_recovery(kind) {
                    row.pending_launch = session.unsynced_marker().map(PendingLaunch::Unsynced);
                    return Err(error);
                }
            }
        }
        row.replace_summary(session.summary().clone());
        row.pending_launch = row.summary().recovery().map(PendingLaunch::Synced);
        Ok(Recovery::Ready)
    }

    fn cancel_recovery(&mut self, sid: &str) {
        let Some(row) = self.sessions.rows.get_mut(sid) else {
            return;
        };
        row.resume = false;
        row.restart = None;
        row.pending_launch = None;
        if row.scheduled {
            row.scheduled = false;
            self.queue
                .retain(|w| !matches!(w, Waiting::Run(s) if s == sid));
        }
    }

    fn crash_loop(&mut self, sid: &str, message: String, owed: Owed, written: EndWrite) {
        let before = self.row_state(sid);
        self.cancel_recovery(sid);
        if let Some(row) = self.sessions.rows.get_mut(sid) {
            row.finished = Some((row.summary().turn(), Some(message.clone())));
        }
        let turn = match self.apply_end(sid, owed, written) {
            Ok(Some(turn)) => turn,
            Ok(None) => return,
            Err(e) => {
                log::error(format_args!("session {sid}: {e}"));
                let Some(row) = self.sessions.rows.get(sid) else {
                    return;
                };
                row.summary().turn()
            }
        };
        log::error(format_args!("session {sid}: {message}; no more restarts"));
        self.publish(
            sid,
            &Event::TurnFinished(TurnFinished {
                agent_id: sid.to_owned(),
                turn,
                status: TurnStatus::Failed,
                stop: None,
                error: Some(TurnError {
                    kind: Reason::CrashLoop,
                    message,
                    http_status: None,
                }),
                usage: Usage::default(),
            }),
        );
        self.announce_state(sid, before);
    }

    /// Settles a failed turn before another write or worker start.
    /// An error leaves the record owed.
    pub(super) fn settle_owed(&mut self, sid: &str) -> Result<(), StoreError> {
        let Some(owed) = self.sessions.rows.get(sid).and_then(|row| row.owed) else {
            return Ok(());
        };
        let before = self.row_state(sid);
        self.record_end(sid, owed)?;
        self.announce_state(sid, before);
        Ok(())
    }

    /// An interrupt for a session without a worker. A turn still open on
    /// disk ends `interrupted`, with its turn events; the resume mark and a
    /// pending restart go. With input to run the session waits in the run
    /// queue, and otherwise leaves it.
    pub(super) fn interrupt_without_worker(&mut self, sid: &str) -> Result<(), StoreError> {
        let open = self
            .sessions
            .rows
            .get(sid)
            .is_some_and(|row| row.owed.is_some() || row.summary().state().in_turn());
        if !open {
            return Ok(());
        }
        self.settle_owed(sid)?;
        let before = self.row_state(sid);
        let Some(summary) = self.kill_records(sid, KillRecord::Interrupt)? else {
            return Ok(());
        };
        let Some(row) = self.sessions.rows.get_mut(sid) else {
            return Ok(());
        };
        row.replace_summary(summary);
        row.resume = false;
        row.restart = None;
        if row.summary().pending().is_empty() {
            row.scheduled = false;
            self.queue
                .retain(|w| !matches!(w, Waiting::Run(s) if s == sid));
        } else {
            self.schedule(sid);
        }
        self.announce_state(sid, before);
        self.pump();
        Ok(())
    }

    /// At `serve` start: the wake-ups of every parent's children are
    /// recovered onto the parent's transcript; then, in session-id order,
    /// every session with a turn open on disk is queued with the resume
    /// mark when `resume` holds, and every session with pending input is
    /// queued for a run. An ended session is never run again.
    pub(super) fn resume_at_start(&mut self, resume: bool) {
        let parents: HashSet<String> = self
            .sessions
            .rows
            .values()
            .filter_map(|row| row.parent().map(str::to_owned))
            .collect();
        for parent in &parents {
            self.reconcile_and_append(parent);
        }
        let due: Vec<(String, bool)> = self
            .sessions
            .rows
            .iter()
            .filter_map(|(sid, row)| {
                let summary = row.summary();
                let open = resume && summary.state().in_turn();
                let pending = !summary.pending().is_empty();
                (summary.state() != SessionState::Killed && (open || pending))
                    .then(|| (sid.clone(), open))
            })
            .collect();
        for (sid, open) in due {
            if let Some(row) = self.sessions.rows.get_mut(&sid) {
                row.resume = open;
            }
            self.schedule(&sid);
        }
        self.pump();
    }

    /// An attach to a session without a worker whose turn is in progress
    /// queues a start; it resumes the turn when the session has the resume
    /// mark, and closes it otherwise.
    pub(super) fn start_on_attach(&mut self, sid: &str) {
        let Some(row) = self.sessions.rows.get(sid) else {
            return;
        };
        if row.worker.is_some() || row.scheduled || row.in_backoff() || !row.state().in_turn() {
            return;
        }
        self.schedule(sid);
        self.pump();
    }
}

#[cfg(test)]
mod tests {
    use super::super::rows::Crashes;
    use super::*;

    #[test]
    fn crash_details_name_the_signal_the_code_or_the_closed_output() {
        let killed = ExitStatus::from_raw(9);
        let exited = ExitStatus::from_raw(3 << 8);
        assert_eq!(crash_detail(killed, false), "worker killed by signal 9");
        assert_eq!(crash_detail(exited, false), "worker exited with code 3");
        assert_eq!(
            crash_detail(killed, true),
            "worker closed its output during a turn"
        );
    }

    #[test]
    fn crashes_count_within_the_window_of_the_first() {
        let start = Instant::now();
        let mut crashes = Crashes::default();
        let at = |secs| start + Duration::from_secs(secs);
        assert_eq!(crashes.note(at(0), CRASH_WINDOW), 1);
        assert_eq!(crashes.note(at(60), CRASH_WINDOW), 2);
        assert_eq!(crashes.note(at(300), CRASH_WINDOW), 3);
        assert_eq!(crashes.note(at(600), CRASH_WINDOW), 4);
        assert_eq!(crashes.note(at(601), CRASH_WINDOW), 1);
        assert_eq!(crashes.note(at(700), CRASH_WINDOW), 2);
    }
}
