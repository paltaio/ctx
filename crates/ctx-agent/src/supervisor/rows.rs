//! The session index: one row per session, read from the transcripts at
//! start and kept current by worker reports and the supervisor's own
//! writes.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::time::{Duration, Instant};

use super::conn::Conns;
use super::{ConnId, WorkerId};
use crate::internal::{State, Wake};
use crate::protocol::{
    ContextUsage, Reason, Request, SessionCompact, SessionRow, SessionState, Snapshot,
};
use crate::store::{IndexEntry, Recovery, Summary, SupervisorState};

/// A request that waits for the session's worker to exit.
#[derive(Debug)]
pub(super) struct Parked {
    pub(super) conn: ConnId,
    pub(super) id: String,
    pub(super) request: Request,
    /// For an attach: whether it subscribes the connection. A detach
    /// that arrives while it waits clears it.
    pub(super) subscribe: bool,
}

/// A `session.compact` for a session without a worker, waiting for the
/// worker it started to take its session.
#[derive(Debug)]
pub(super) struct HeldCompact {
    pub(super) conn: ConnId,
    pub(super) id: String,
    pub(super) compact: SessionCompact,
}

/// A restart after the worker's crash. `engine.resumed` follows once the
/// new worker took its session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Restart {
    pub(super) attempt: u32,
    /// The restart waits for its backoff to end.
    pub(super) backoff: bool,
    /// When the backoff ends.
    pub(super) due: Instant,
}

/// The crashes counted since the first one of the current window.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Crashes {
    first: Option<Instant>,
    count: u32,
}

impl Crashes {
    /// Counts a crash at `now` and returns its attempt number. A crash
    /// more than `window` after the first one starts a new count.
    pub(super) fn note(&mut self, now: Instant, window: Duration) -> u32 {
        match self.first {
            Some(first) if now.saturating_duration_since(first) <= window => {
                self.count = self.count.saturating_add(1);
            }
            _ => {
                self.first = Some(now);
                self.count = 1;
            }
        }
        self.count
    }
}

/// Adds an event at `now` to `events`, unless `limit` came in the hour
/// before it.
fn count_event(events: &mut VecDeque<Instant>, now: Instant, limit: usize) -> bool {
    let hour = Duration::from_hours(1);
    events.retain(|&at| now.saturating_duration_since(at) < hour);
    let admitted = events.len() < limit;
    if admitted {
        events.push_back(now);
    }
    admitted
}

/// The turn and reason of a failure the supervisor could not persist.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Owed {
    Storage(u64),
    CrashLoop(u64),
}

impl Owed {
    pub(super) fn turn(self) -> u64 {
        match self {
            Self::Storage(turn) | Self::CrashLoop(turn) => turn,
        }
    }

    pub(super) fn state(self) -> SupervisorState {
        match self {
            Self::Storage(_) => SupervisorState::Storage,
            Self::CrashLoop(_) => SupervisorState::CrashLoop,
        }
    }

    pub(super) fn reason(self) -> Reason {
        match self {
            Self::Storage(_) => Reason::Storage,
            Self::CrashLoop(_) => Reason::CrashLoop,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) enum PendingLaunch {
    Unsynced(Recovery),
    Synced(Recovery),
}

impl PendingLaunch {
    fn marker(self) -> Recovery {
        match self {
            Self::Unsynced(marker) | Self::Synced(marker) => marker,
        }
    }
}

#[derive(Debug)]
pub(super) struct Row {
    pub(super) entry: IndexEntry,
    /// The worker's latest report; `None` while no worker runs.
    pub(super) live: Option<State>,
    /// The latest context usage a worker reported since start.
    pub(super) context: Option<ContextUsage>,
    /// The last `seq` stamped on an event of the session.
    pub(super) seq: u64,
    pub(super) subscribers: HashSet<ConnId>,
    pub(super) worker: Option<WorkerId>,
    /// Waits in the run queue.
    pub(super) scheduled: bool,
    pub(super) parked: VecDeque<Parked>,
    pub(super) held_compact: Option<HeldCompact>,
    /// The `session.end` that is ending this session.
    pub(super) ending: Option<u64>,
    /// The worker refused an end: the supervisor records `killed` when it
    /// exits.
    pub(super) end_on_exit: bool,
    /// The resume mark: the next worker starts with `resume: true`.
    pub(super) resume: bool,
    /// A marker written for a start that has not spawned a process.
    pub(super) pending_launch: Option<PendingLaunch>,
    pub(super) restart: Option<Restart>,
    pub(super) crashes: Crashes,
    /// When each event that brought a turn about came, within the hour.
    pub(super) events: VecDeque<Instant>,
    /// The row shows it, and it is appended before any other write or
    /// worker start.
    pub(super) owed: Option<Owed>,
    /// Wake-ups for this session not yet with its worker or on its
    /// transcript, in delivery order.
    pub(super) wakes: Vec<Wake>,
    /// The turn and error message of the last `turn.finished` seen or
    /// emitted for the session.
    pub(super) finished: Option<(u64, Option<String>)>,
    /// The last turn a reconciliation of the parent read from this child
    /// with all its wake-ups on the parent's transcript.
    pub(super) reconciled: Option<u64>,
}

impl Row {
    pub(super) fn new(entry: IndexEntry) -> Self {
        Self {
            entry,
            live: None,
            context: None,
            seq: 0,
            subscribers: HashSet::new(),
            worker: None,
            scheduled: false,
            parked: VecDeque::new(),
            held_compact: None,
            ending: None,
            end_on_exit: false,
            resume: false,
            pending_launch: None,
            restart: None,
            crashes: Crashes::default(),
            events: VecDeque::new(),
            owed: None,
            wakes: Vec::new(),
            finished: None,
            reconciled: None,
        }
    }

    /// Subscribes the connection to the session's events, unless it is
    /// closed or stopped taking frames.
    pub(super) fn subscribe(&mut self, conns: &Conns, conn: ConnId) {
        if conns.is_live(conn) {
            self.subscribers.insert(conn);
        }
    }

    /// A restart after a crash waits for its backoff.
    pub(super) fn in_backoff(&self) -> bool {
        self.restart.is_some_and(|r| r.backoff)
    }

    pub(super) fn summary(&self) -> &Summary {
        &self.entry.summary
    }

    /// Takes a summary read or written under the session lock in place of
    /// the worker's last report.
    pub(super) fn replace_summary(&mut self, summary: Summary) {
        self.fold_under_report(summary);
        self.live = None;
        if self.summary().state() == SessionState::Killed {
            self.resume = false;
            self.restart = None;
        }
    }

    /// Whether `limit` turns an hour allow an event that comes at `now`. One
    /// that finds an input waiting joins that input's turn and is not
    /// counted.
    pub(super) fn admits_event(&mut self, now: Instant, limit: usize) -> bool {
        let waiting = match &self.live {
            Some(live) => live.queued > 0,
            None => !self.summary().pending().is_empty(),
        };
        limit > 0 && (waiting || count_event(&mut self.events, now, limit))
    }

    /// Takes a summary folded from the transcript while the worker lives,
    /// keeping the worker's last report as what clients see.
    pub(super) fn fold_under_report(&mut self, summary: Summary) {
        if self.pending_launch.map(PendingLaunch::marker) != summary.recovery() {
            self.pending_launch = None;
        }
        self.entry.summary = summary;
        self.entry.summary.touch();
    }

    pub(super) fn state(&self) -> SessionState {
        if self.owed.is_some() {
            return SessionState::Failed;
        }
        self.live
            .as_ref()
            .map_or_else(|| self.summary().state(), |live| live.state)
    }

    pub(super) fn reason(&self) -> Option<Reason> {
        if let Some(owed) = self.owed {
            return Some(owed.reason());
        }
        match &self.live {
            Some(live) => live.reason,
            None => self.summary().reason(),
        }
    }

    pub(super) fn parent(&self) -> Option<&str> {
        self.summary().header().parent.as_deref()
    }

    pub(super) fn root(&self) -> &str {
        &self.summary().header().root
    }

    pub(super) fn depth(&self) -> u32 {
        self.summary().header().depth
    }

    pub(super) fn list_row(&self, children: u32, owned_elsewhere: bool) -> SessionRow {
        let summary = self.summary();
        let header = summary.header();
        let live = self.live.clone().unwrap_or_else(|| State::of(summary));
        SessionRow {
            session: summary.session().to_owned(),
            parent: header.parent.clone(),
            root: header.root.clone(),
            depth: header.depth,
            state: self.state(),
            reason: self.reason(),
            scheduled: self.scheduled,
            title: live.title,
            preview: live.preview,
            provider: live.provider,
            model: live.model,
            cwd: header.cwd.display().to_string(),
            created: header.created.clone(),
            updated: summary.updated().to_owned(),
            last_item: live.last_item,
            turns: live.totals.turns,
            queued: live.queued,
            pending_callbacks: live.pending_callbacks,
            children,
            owned_elsewhere,
        }
    }

    /// The attach snapshot of a session without a worker.
    pub(super) fn snapshot(&self) -> Snapshot {
        Snapshot {
            seq: self.seq,
            state: self.state(),
            context: self.context,
            ..self.summary().snapshot()
        }
    }
}

#[derive(Debug, Default)]
pub(super) struct Sessions {
    pub(super) rows: BTreeMap<String, Row>,
}

impl Sessions {
    pub(super) fn new(entries: Vec<IndexEntry>) -> Self {
        Self {
            rows: entries
                .into_iter()
                .map(|entry| (entry.session().to_owned(), Row::new(entry)))
                .collect(),
        }
    }

    /// The row summary of session `sid`.
    pub(super) fn summary(&self, sid: &str) -> Option<&Summary> {
        self.rows.get(sid).map(Row::summary)
    }

    /// The number of sessions whose parent is each session.
    pub(super) fn children(&self) -> HashMap<&str, u32> {
        let mut counts = HashMap::new();
        for row in self.rows.values() {
            if let Some(parent) = row.parent() {
                *counts.entry(parent).or_insert(0) += 1;
            }
        }
        counts
    }

    /// `sid` and every indexed session whose parent chain reaches it.
    pub(super) fn tree(&self, sid: &str) -> Vec<String> {
        let mut found = vec![sid.to_owned()];
        let mut index = 0;
        while let Some(current) = found.get(index).cloned() {
            for (child, row) in &self.rows {
                if row.parent() == Some(current.as_str()) && !found.contains(child) {
                    found.push(child.clone());
                }
            }
            index += 1;
        }
        found
    }

    /// Children of `parent` whose state is not `completed`, `failed` or
    /// `killed`.
    pub(super) fn live_children(&self, parent: &str) -> usize {
        self.rows
            .values()
            .filter(|row| {
                row.parent() == Some(parent)
                    && !matches!(
                        row.state(),
                        SessionState::Completed | SessionState::Failed | SessionState::Killed
                    )
            })
            .count()
    }

    /// Sessions under `root`, the root left out.
    pub(super) fn tree_size(&self, root: &str) -> usize {
        self.rows
            .iter()
            .filter(|(sid, row)| row.root() == root && sid.as_str() != root)
            .count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn events_count_for_an_hour() {
        let start = Instant::now();
        let mut events = VecDeque::new();
        let mut at = |minute| count_event(&mut events, start + Duration::from_mins(minute), 2);
        assert!(at(0) && at(10));
        assert!(!at(59), "a refused event does not count");
        assert!(at(60));
        assert!(!at(69));
        assert!(at(70));
    }
}
