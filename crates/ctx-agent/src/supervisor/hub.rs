//! The hub: the supervisor's one thread of state, its loop, its timers,
//! and starting and stopping the whole supervisor.

use std::collections::{HashMap, VecDeque};
use std::io::{self, Write};
use std::net::SocketAddr;
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::{Duration, Instant};

use super::conn::{Conn, Conns, handler, publish_event};
use super::end::EndOp;
use super::readers::{self, Readers};
use super::recovery::restart_backoff;
use super::rows::{Parked, Sessions};
use super::workers::{KILL_AFTER, Worker};
use super::{
    ConnId, ConnIds, Mode, Msg, Options, STDIO_CONN, WorkerId, connect, internal_error, listen,
    signals,
};
use crate::config::{ConfigFile, Limits, Live, Start};
use crate::internal::ShutdownReason;
use crate::log::{self, Level};
use crate::protocol::{
    Event, Log, LogLevel, Reason, Request, SessionDeleted, SessionState, SessionStateChanged,
};
use crate::store::{
    Activity, IndexEntry, StateDir, StoreError, StoreErrorKind, SupervisorLock, SupervisorMode,
    Unreadable, store_cap,
};
use crate::transport::{Settings, serve_stdio};

/// How long a `stdio` supervisor gives its workers to finish once its
/// client is gone.
const STDIO_SHUTDOWN: Duration = Duration::from_secs(10);

/// Something waiting for a run slot.
#[derive(Debug)]
pub(super) enum Waiting {
    /// A worker's `internal.slot {cause: "input"}`.
    Slot(WorkerId),
    /// A session without a worker that has work.
    Run(String),
}

#[derive(Debug)]
pub(super) enum Timer {
    /// A forwarded interrupt, end or interrupting shutdown is due.
    Answer {
        worker: WorkerId,
        forward: String,
    },
    /// A worker told to stop is due to exit.
    StopKill {
        worker: WorkerId,
    },
    Idle {
        worker: WorkerId,
        since: Instant,
    },
    Reap {
        worker: WorkerId,
    },
    /// The shutdown deadline: every worker left is killed.
    Shutdown,
    /// History requests still unanswered this long into a shutdown are
    /// answered with an error.
    HistoryDeadline,
    /// A worker failed to start: the run queue is tried again.
    StartRetry,
    /// A crashed worker's backoff is over: its session is queued for the
    /// restart.
    Restart {
        session: String,
        due: Instant,
    },
}

/// The timers set, the next one due first, equal times in the order they
/// were set.
#[derive(Debug, Default)]
pub(super) struct Timers(Vec<(Instant, Timer)>);

impl Timers {
    pub(super) fn add(&mut self, at: Instant, timer: Timer) {
        let index = self.0.partition_point(|(set, _)| *set <= at);
        self.0.insert(index, (at, timer));
    }

    fn next(&self) -> Option<Instant> {
        self.0.first().map(|&(at, _)| at)
    }

    fn due(&mut self, now: Instant) -> Vec<Timer> {
        let due = self.0.partition_point(|(at, _)| *at <= now);
        self.0.drain(..due).map(|(_, timer)| timer).collect()
    }
}

#[derive(Debug)]
pub(super) struct Hub {
    pub(super) stdio: bool,
    pub(super) lock: SupervisorLock,
    file: ConfigFile,
    pub(super) listener: Option<SocketAddr>,
    pub(super) live: Live,
    /// The start limits, `max_store_bytes` set to the value in use.
    pub(super) limits: Limits,
    pub(super) level: Level,
    pub(super) stack: usize,
    pub(super) tx: Sender<Msg>,
    rx: Receiver<Msg>,
    pub(super) sessions: Sessions,
    /// The session directories the start scan left out of the index
    /// because their first lines cannot be read, with their bytes.
    pub(super) unreadable: HashMap<String, u64>,
    pub(super) conns: Conns,
    pub(super) readers: Readers,
    pub(super) workers: HashMap<WorkerId, Worker>,
    /// The number of the last worker started.
    pub(super) next_worker: u64,
    pub(super) next_forward: u64,
    pub(super) queue: VecDeque<Waiting>,
    pub(super) callbacks: VecDeque<WorkerId>,
    pub(super) timers: Timers,
    pub(super) ends: HashMap<u64, EndOp>,
    pub(super) next_end: u64,
    /// Set once the supervisor is stopping, with its exit code.
    pub(super) shutdown: Option<ExitCode>,
    /// When the workers left at shutdown are killed.
    shutdown_deadline: Option<Instant>,
    /// A [`Timer::StartRetry`] is set.
    pub(super) start_retry: bool,
    /// The restart backoffs after a first, second and third crash.
    pub(super) backoff: [Duration; 3],
    /// The stdio connection's input ended.
    stdin_closed: bool,
    /// Disconnects once the stdio writer is done with stdout.
    stdout_done: Option<Receiver<()>>,
    /// The listener admits connections while this holds.
    accepting: Arc<AtomicBool>,
}

impl Hub {
    /// Takes `supervisor.lock`, builds the index and starts the
    /// connections. A held lock is exit code 2, any other failure 1.
    pub(super) fn start(options: Options) -> Result<Self, ExitCode> {
        let Options {
            mode,
            config,
            start: boot,
            live,
            state_dir,
            log_level,
        } = options;
        let stack = usize::try_from(boot.limits.thread_stack_bytes).unwrap_or(usize::MAX);
        let (tx, rx) = mpsc::channel();
        if let Err(e) = signals::start(tx.clone(), stack) {
            log::error(format_args!("cannot watch for signals: {e}"));
            return Err(ExitCode::FAILURE);
        }
        let stdio = matches!(mode, Mode::Stdio);
        let lock_mode = if stdio {
            SupervisorMode::Stdio
        } else {
            SupervisorMode::Serve
        };
        let fatal = |e: StoreError| {
            log::error(&e);
            if matches!(*e, StoreErrorKind::StateDirLocked { .. }) {
                ExitCode::from(2)
            } else {
                ExitCode::FAILURE
            }
        };
        let lock = SupervisorLock::acquire(StateDir::new(state_dir), lock_mode).map_err(fatal)?;
        let scan = lock.scan().map_err(fatal)?;
        let cap = store_cap(lock.state(), boot.limits.max_store_bytes).map_err(fatal)?;
        if cap.tmpfs && !stdio {
            log::warn(format_args!(
                "{} is on tmpfs: sessions do not survive a reboot",
                lock.state().path().display()
            ));
        }
        for line in &scan.skipped {
            log::warn(line);
        }
        for sid in &scan.removed {
            log::info(format_args!(
                "removed the incomplete session directory {sid}"
            ));
        }
        warn_unreadable(&scan.unreadable, cap.max_store_bytes);
        let unreadable = scan.unreadable_sizes();
        let readers = reader_count(&boot.limits, stdio);
        let limits = Limits {
            max_store_bytes: Some(cap.max_store_bytes),
            history_readers: Some(readers),
            ..boot.limits.clone()
        };
        let readers =
            match Readers::start(readers, lock.state(), limits.max_frame_bytes, stack, &tx) {
                Ok(readers) => readers,
                Err(e) => {
                    log::error(format_args!("cannot start the history readers: {e}"));
                    return Err(ExitCode::FAILURE);
                }
            };
        let settings = Settings::new(&limits);
        let mut hub = Self {
            stdio,
            lock,
            file: config,
            listener: None,
            live,
            limits,
            level: log_level,
            stack,
            tx,
            rx,
            sessions: Sessions::new(scan.entries),
            unreadable,
            conns: Conns::default(),
            readers,
            workers: HashMap::new(),
            next_worker: 0,
            next_forward: 0,
            queue: VecDeque::new(),
            callbacks: VecDeque::new(),
            timers: Timers::default(),
            ends: HashMap::new(),
            next_end: 0,
            shutdown: None,
            shutdown_deadline: None,
            start_retry: false,
            backoff: restart_backoff(),
            stdin_closed: false,
            stdout_done: None,
            accepting: Arc::new(AtomicBool::new(true)),
        };
        hub.evict();
        hub.connect(mode, &boot, settings)?;
        Ok(hub)
    }

    /// Binds the listener before resuming workers and reports readiness
    /// after startup recovery.
    fn connect(&mut self, mode: Mode, boot: &Start, settings: Settings) -> Result<(), ExitCode> {
        match mode {
            Mode::Serve { token, connect } => {
                let ids = Arc::new(ConnIds::default());
                let mut bound = None;
                if let Some(token) = token {
                    let reserved = u32::from(connect.is_some());
                    let limit = self.limits.max_connections.saturating_sub(reserved);
                    let listener = listen::Listener {
                        addr: boot.listen.addr,
                        token,
                        settings,
                        limit,
                        max_outstanding: self.limits.max_outstanding_requests,
                        stack: self.stack,
                        accepting: Arc::clone(&self.accepting),
                        ids: Arc::clone(&ids),
                    };
                    let addr = listen::start(listener, self.tx.clone()).map_err(|e| {
                        log::error(format_args!("cannot listen on {}: {e}", boot.listen.addr));
                        ExitCode::FAILURE
                    })?;
                    bound = Some(addr);
                    self.listener = (limit > 0).then(|| crate::send::reachable(addr));
                }
                if let Some(identity) = connect {
                    let link = connect::Link {
                        settings,
                        max_outstanding: self.limits.max_outstanding_requests,
                        stack: self.stack,
                        ids,
                        accepting: Arc::clone(&self.accepting),
                    };
                    if let Err(e) = connect::start(&boot.connect, &identity, link, self.tx.clone())
                    {
                        log::error(format_args!("cannot start the connect-out link: {e}"));
                        return Err(ExitCode::FAILURE);
                    }
                }
                self.resume_at_start(boot.resume_on_start);
                if let Some(addr) = bound {
                    log::info(format_args!("listening on {addr}"));
                }
            }
            Mode::Stdio => {
                let tx = self.tx.clone();
                let max_outstanding = self.limits.max_outstanding_requests;
                let (done, stdout_done) = mpsc::channel();
                let output = StdioOutput {
                    out: io::stdout(),
                    _done: done,
                };
                let started = crate::spawn("stdio", self.stack, move || {
                    let handler = handler(STDIO_CONN, tx, max_outstanding, None);
                    if let Err(e) = serve_stdio(io::stdin(), output, &settings, handler) {
                        log::warn(format_args!("stdin: {e}"));
                    }
                });
                if let Err(e) = started {
                    log::error(format_args!("cannot start the stdio connection: {e}"));
                    return Err(ExitCode::FAILURE);
                }
                self.stdout_done = Some(stdout_done);
            }
        }
        Ok(())
    }

    /// Runs until the supervisor has stopped, every worker has exited and
    /// every history request is answered.
    pub(super) fn serve(mut self) -> ExitCode {
        loop {
            if let Some(code) = self.shutdown
                && self.workers.is_empty()
                && !self.readers.unanswered()
            {
                self.finish_stdout();
                return code;
            }
            let msg = match self.timers.next() {
                Some(at) => self
                    .rx
                    .recv_timeout(at.saturating_duration_since(Instant::now()))
                    .ok(),
                None => self.rx.recv().ok(),
            };
            if let Some(msg) = msg {
                self.handle(msg);
            }
            self.fire_timers();
            self.drop_slow();
        }
    }

    fn handle(&mut self, msg: Msg) {
        match msg {
            Msg::Ready {
                conn,
                deltas,
                outbound,
                outstanding,
            } => self
                .conns
                .add(conn, Conn::new(outbound, deltas, outstanding)),
            Msg::Request { conn, req } => self.route(conn, req),
            Msg::Closed { conn } => self.closed(conn),
            Msg::Worker { worker, frame } => self.worker_frame(worker, frame),
            Msg::WorkerEof { worker } => self.worker_eof(worker),
            Msg::Signal => self.begin_shutdown(ExitCode::SUCCESS),
            Msg::History { reader, seq, done } => self.history_done(reader, seq, done),
        }
    }

    fn fire_timers(&mut self) {
        for timer in self.timers.due(Instant::now()) {
            match timer {
                Timer::Answer { worker, forward } => self.answer_timeout(worker, &forward),
                Timer::StopKill { worker } => self.stop_timeout(worker),
                Timer::Idle { worker, since } => self.idle_timeout(worker, since),
                Timer::Reap { worker } => self.reap(worker),
                Timer::Shutdown => {
                    let ids: Vec<WorkerId> = self.workers.keys().copied().collect();
                    for wid in ids {
                        self.stop_timeout(wid);
                    }
                }
                Timer::StartRetry => {
                    self.start_retry = false;
                    self.pump();
                }
                Timer::Restart { session, due } => self.restart_due(&session, due),
                Timer::HistoryDeadline => self.stop_history(),
            }
        }
    }

    /// Sends an event of session `sid` to its subscribers.
    pub(super) fn publish(&mut self, sid: &str, event: &Event) {
        publish_event(&mut self.sessions, &mut self.conns, sid, event);
    }

    /// Sends `session.state` to the subscribers of session `sid`.
    pub(super) fn publish_state(&mut self, sid: &str, state: SessionState, reason: Option<Reason>) {
        self.publish(
            sid,
            &Event::SessionState(SessionStateChanged { state, reason }),
        );
    }

    fn unsubscribe_all(&mut self, conn: ConnId) {
        for row in self.sessions.rows.values_mut() {
            row.subscribers.remove(&conn);
        }
    }

    /// A connection's input ended. The stdio connection keeps its
    /// responses and events until the supervisor exits.
    fn closed(&mut self, conn: ConnId) {
        if self.stdio {
            self.stdin_closed = true;
            self.begin_shutdown(ExitCode::SUCCESS);
            return;
        }
        self.conns.remove(conn);
        self.readers.drop_conn(conn);
        self.unsubscribe_all(conn);
    }

    /// Closes the stdio connection after the frames queued on it and waits
    /// for its writer until the shutdown deadline. With neither a
    /// connection nor ended input, the writer may never finish: stdin is
    /// still open and no `hello` succeeded.
    fn finish_stdout(&mut self) {
        let Some(done) = self.stdout_done.take() else {
            return;
        };
        let conn = self.conns.remove(STDIO_CONN);
        if let Some(conn) = &conn {
            conn.close();
        }
        if conn.is_none() && !self.stdin_closed {
            return;
        }
        drop(conn);
        let left = self.shutdown_deadline.map_or(Duration::ZERO, |at| {
            at.saturating_duration_since(Instant::now())
        });
        let _ = done.recv_timeout(left);
    }

    /// Ends the subscriptions of connections that stopped taking frames.
    /// A `stdio` supervisor whose client is slow shuts down and exits 1.
    fn drop_slow(&mut self) {
        for conn in self.conns.take_slow() {
            log::warn(format_args!("connection {conn}: slow consumer"));
            self.unsubscribe_all(conn);
            self.readers.drop_conn(conn);
            if self.stdio {
                self.begin_shutdown(ExitCode::FAILURE);
            }
        }
    }

    /// Stops the supervisor. Workers in a turn are told to stop (`serve`,
    /// the turn resumes at the next start) or to interrupt it (`stdio`);
    /// the rest are told they are idle. Under `stdio`, a turn left open by
    /// a crashed worker and waiting for its resume ends interrupted too.
    /// Workers still running at the deadline are killed. History requests
    /// already received are still read until [`KILL_AFTER`] from now.
    pub(super) fn begin_shutdown(&mut self, code: ExitCode) {
        if let Some(current) = &mut self.shutdown {
            if code == ExitCode::FAILURE {
                *current = code;
            }
            return;
        }
        self.shutdown = Some(code);
        self.accepting.store(false, Ordering::SeqCst);
        if self.stdio {
            self.interrupt_resumes();
        }
        self.queue.clear();
        self.callbacks.clear();
        let mut held = Vec::new();
        for row in self.sessions.rows.values_mut() {
            row.scheduled = false;
            held.extend(row.held_compact.take());
        }
        for held in held {
            self.fail(
                held.conn,
                held.id,
                internal_error("the supervisor is stopping"),
            );
        }
        let ids: Vec<(WorkerId, bool)> = self
            .workers
            .iter()
            .map(|(&wid, worker)| (wid, worker.busy()))
            .collect();
        for (wid, busy) in ids {
            let reason = match (busy, self.stdio) {
                (true, true) => ShutdownReason::Interrupt,
                (true, false) => ShutdownReason::Stop,
                (false, _) => ShutdownReason::Idle,
            };
            self.stop_worker(wid, reason);
        }
        let deadline = if self.stdio {
            STDIO_SHUTDOWN
        } else {
            KILL_AFTER
        };
        let now = Instant::now();
        let at = now + deadline;
        self.shutdown_deadline = Some(at);
        self.timers.add(at, Timer::Shutdown);
        self.timers.add(now + KILL_AFTER, Timer::HistoryDeadline);
    }

    /// Answers every history request still waiting or being read with an
    /// error, and drops the replies readers hand in later.
    fn stop_history(&mut self) {
        for (conn, id) in self.readers.abandon() {
            self.fail(conn, id, internal_error("the supervisor is stopping"));
        }
    }

    /// Ends `interrupted` every turn open on disk whose session has no
    /// worker and waits to resume it, with the resume mark or a crash
    /// restart. A failed append is logged and leaves the turn open.
    fn interrupt_resumes(&mut self) {
        let due: Vec<String> = self
            .sessions
            .rows
            .iter()
            .filter(|(_, row)| {
                row.worker.is_none()
                    && row.summary().state().in_turn()
                    && (row.resume || row.restart.is_some())
            })
            .map(|(sid, _)| sid.clone())
            .collect();
        for sid in due {
            if let Err(e) = self.interrupt_without_worker(&sid) {
                log::error(format_args!("session {sid}: {e}"));
            }
        }
    }

    /// The directory of the config file, which holds the global
    /// instruction file.
    pub(super) fn config_dir(&self) -> &Path {
        self.file.dir()
    }

    pub(super) fn explicit_config(&self) -> Option<&Path> {
        self.file.explicit.then(|| self.file.path())
    }

    pub(super) fn config_path(&self) -> &Path {
        self.file.path()
    }

    /// Reads the config file again; a failure keeps the last good settings
    /// and is announced to every connection.
    pub(super) fn reload_config(&mut self) {
        if let Err(e) = self.file.reload(&mut self.live) {
            log::warn(format_args!("config reload: {e}"));
            self.conns.broadcast(&Event::Log(Log {
                level: LogLevel::Warn,
                message: format!("config reload failed, the last good settings stay: {e}"),
            }));
        }
    }

    pub(super) fn park(&mut self, sid: &str, conn: ConnId, id: String, request: Request) {
        self.park_request(
            sid,
            Parked {
                conn,
                id,
                request,
                subscribe: true,
            },
        );
    }

    pub(super) fn park_request(&mut self, sid: &str, parked: Parked) {
        match self.sessions.rows.get_mut(sid) {
            Some(row) => row.parked.push_back(parked),
            None => self.redispatch(parked),
        }
    }

    /// Measures a session's files again.
    pub(super) fn measure(&mut self, sid: &str) {
        match self.lock.state().session_size(sid) {
            Ok(size) => {
                if let Some(row) = self.sessions.rows.get_mut(sid) {
                    row.entry.size = size;
                }
            }
            Err(e) => log::debug(format_args!("session {sid}: {e}")),
        }
    }

    /// Brings the store under its cap; removed trees are announced with
    /// `session.deleted` first.
    pub(super) fn evict(&mut self) {
        let Some(cap) = self.limits.max_store_bytes else {
            return;
        };
        let entries: Vec<IndexEntry> = self
            .sessions
            .rows
            .values()
            .map(|row| row.entry.clone())
            .collect();
        let activity: HashMap<String, Activity> = self
            .sessions
            .rows
            .iter()
            .map(|(sid, row)| {
                (
                    sid.clone(),
                    Activity {
                        worker: row.worker.is_some(),
                        scheduled: row.scheduled || row.in_backoff(),
                    },
                )
            })
            .collect();
        let Self {
            lock,
            sessions,
            conns,
            unreadable,
            ..
        } = self;
        let evicted = lock.evict(
            &entries,
            unreadable,
            cap,
            |sid| activity.get(sid).copied().unwrap_or_default(),
            |sids| announce_deleted(sessions, conns, sids),
        );
        match evicted {
            Ok(eviction) => {
                for removed in &eviction.archives {
                    if let Some(row) = sessions.rows.get_mut(&removed.session) {
                        row.entry.size = row.entry.size.saturating_sub(removed.bytes);
                    }
                }
                for sid in eviction.trees.iter().flatten() {
                    sessions.rows.remove(sid);
                }
                if eviction.over_cap() {
                    log::warn(format_args!(
                        "the store holds {} bytes, over its cap of {} bytes, and nothing more \
                         can be evicted",
                        eviction.store_bytes, eviction.cap
                    ));
                }
            }
            Err(e) => log::warn(format_args!("eviction: {e}")),
        }
    }
}

/// Warns about each session directory the start scan left out as
/// unreadable, then about their total bytes, which count against the cap.
fn warn_unreadable(unreadable: &[Unreadable], cap: u64) {
    for dir in unreadable {
        log::warn(dir);
    }
    if !unreadable.is_empty() {
        let bytes: u64 = unreadable.iter().map(|dir| dir.size).sum();
        log::warn(format_args!(
            "{bytes} bytes of sessions this build cannot read count against max_store_bytes {cap}"
        ));
    }
}

/// `limits.history_readers`, or the default for the connections the mode
/// can have: one under `stdio`, `max_connections` under `serve`.
fn reader_count(limits: &Limits, stdio: bool) -> u32 {
    limits
        .history_readers
        .unwrap_or_else(|| readers::default_count(if stdio { 1 } else { limits.max_connections }))
}

/// The stdio connection's stdout. The hub cannot join the thread that
/// writes it, which may be blocked reading stdin; dropping this tells it
/// the writer is done.
#[derive(Debug)]
struct StdioOutput {
    out: io::Stdout,
    _done: Sender<()>,
}

impl Write for StdioOutput {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.out.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.out.flush()
    }
}

/// Sends `session.deleted` to the subscribers of each session about to be
/// removed and ends their subscriptions.
pub(super) fn announce_deleted(sessions: &mut Sessions, conns: &mut Conns, sids: &[String]) {
    for sid in sids {
        publish_event(
            sessions,
            conns,
            sid,
            &Event::SessionDeleted(SessionDeleted {}),
        );
        if let Some(row) = sessions.rows.get_mut(sid) {
            row.subscribers.clear();
        }
    }
}
