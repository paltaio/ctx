//! Worker processes: starting them, talking to them, run slots and the
//! run queue, and what follows a worker's exit.

use std::collections::{HashMap, HashSet};
use std::io::{self, Write};
use std::path::Path;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::{Duration, Instant};

use serde::Serialize;
use serde_json::Value;

use super::conn::publish;
use super::hub::{Hub, Timer, Waiting, announce_deleted};
use super::recovery::{Recovery, crash_detail};
use super::rows::{HeldCompact, Owed};
use super::{ConnId, Msg, WorkerId, cap, ended, gone, internal_error, worker_conn};
use crate::config::KeySource;
use crate::internal::{
    self, Forwarded, Init, InitConfig, Payload, ResolvedProvider, Shutdown, ShutdownReason, Slot,
    SlotCause, State, ToolPgid, Wake,
};
use crate::log::{self, Level};
use crate::protocol::{
    Event, Frame, PROTO_VERSION, Reason, ReqFrame, Request, ResFrame, SessionState, TurnFinished,
    TurnInterrupted, TurnStatus, Usage, WireError, decode_data, wire_name,
};
use crate::store::{Fold, ProviderRef, StoreError, StoreErrorKind, Summary, SupervisorState};
use crate::tools::group::kill_group;

/// Workers are started from this path, which the kernel resolves to the
/// supervisor's own executable even after it was replaced on disk.
const WORKER_EXE: &str = "/proc/self/exe";
/// How long a worker has to answer an interrupt or end, to exit after a
/// shutdown, or to exit after closing its stdout.
pub(super) const KILL_AFTER: Duration = Duration::from_secs(5);
/// How often an exiting worker is checked.
const REAP_POLL: Duration = Duration::from_millis(20);
/// How soon the run queue is tried again after a worker failed to start.
const START_RETRY: Duration = Duration::from_secs(1);
/// The record the supervisor writes after killing a worker, or for a
/// session without one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum KillRecord {
    /// The turn in progress ends `interrupted`.
    Interrupt,
    /// The session is `killed`.
    End,
}

/// What came of a worker start.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Start {
    Started,
    /// Recovery refused the launch and answered any waiting request.
    Rejected,
    /// Storage blocked recovery before the worker could start.
    Retry,
    /// The session's owed record could not be appended.
    Owed,
    /// The worker could not be spawned or given its `internal.init`.
    Failed,
}

/// Why the supervisor killed a worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum KillCause {
    /// An interrupt went unanswered: the turn is recorded interrupted.
    Interrupt,
    /// An end went unanswered: the session is recorded killed.
    End,
    /// A shutdown went unanswered: nothing is recorded.
    Stop,
    /// The worker closed its stdout during a turn and did not exit: a
    /// crash.
    Hung,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ForwardKind {
    Init,
    /// A client's attach; `subscribe` is cleared by a detach from the same
    /// connection that arrives before the worker answers.
    Attach {
        subscribe: bool,
    },
    Interrupt,
    End,
    /// `internal.shutdown {reason: "interrupt"}`.
    ShutdownInterrupt,
    Shutdown,
    /// `internal.wake`.
    Wake,
    Other,
}

/// A request sent to a worker and not answered yet.
#[derive(Debug)]
pub(super) struct Forward {
    pub(super) kind: ForwardKind,
    /// The client request it answers, with the client's id.
    pub(super) client: Option<(ConnId, String)>,
}

#[derive(Debug)]
pub(super) struct Worker {
    pub(super) sid: String,
    child: Child,
    input: Sender<String>,
    /// Run slot grants sent to the worker, `internal.init` included.
    pub(super) issued: u64,
    pub(super) report: Option<State>,
    /// The worker is counted as holding a run slot.
    pub(super) slot: bool,
    /// The id of its unanswered `internal.slot`.
    pub(super) slot_request: Option<String>,
    /// It was told to shut down.
    pub(super) stopping: bool,
    /// Tool process groups it reported running.
    pub(super) pgids: HashSet<u32>,
    pub(super) forwards: HashMap<String, Forward>,
    pub(super) idle_since: Option<Instant>,
    pub(super) kill: Option<KillCause>,
    pub(super) eof_at: Option<Instant>,
    /// The request that started the worker, answered with this data once
    /// `internal.init` succeeds, or with the init error.
    pub(super) init_reply: Option<(ConnId, String, Value)>,
    /// The answer to `internal.init` when the worker refused it: the
    /// worker never started, and the requests forwarded to it get this
    /// error.
    pub(super) init_error: Option<WireError>,
    /// Wake-ups sent and not answered yet, by request id, in send order.
    pub(super) wakes: Vec<(String, Wake)>,
}

impl Worker {
    fn send(&self, frame: &Frame) {
        match serde_json::to_string(frame) {
            Ok(line) => {
                let _ = self.input.send(line);
            }
            Err(e) => log::error(format_args!(
                "session {}: cannot encode a frame: {e}",
                self.sid
            )),
        }
    }

    pub(super) fn in_turn(&self) -> bool {
        self.report.as_ref().is_some_and(|r| r.state.in_turn())
    }

    /// In a turn, or holding a slot for one.
    pub(super) fn busy(&self) -> bool {
        self.slot || self.in_turn()
    }

    /// Reported no turn and no pending input, has used or let lapse every
    /// grant, waits for no slot and was not told to stop.
    pub(super) fn is_idle(&self) -> bool {
        !self.stopping
            && self.slot_request.is_none()
            && self.report.as_ref().is_some_and(|r| {
                matches!(
                    r.state,
                    SessionState::Created | SessionState::Completed | SessionState::Failed
                ) && r.queued == 0
                    && r.grants == self.issued
            })
    }

    /// SIGKILLs the worker and its running tool groups.
    pub(super) fn kill_now(&mut self, cause: KillCause) {
        if self.kill.is_none() {
            self.kill = Some(cause);
        }
        let _ = self.child.kill();
        for &pgid in &self.pgids {
            let _ = kill_group(pgid);
        }
        self.pgids.clear();
    }
}

/// Starts `ctx-agent worker` for `sid`, with the threads that carry its
/// stdin and stdout. `hide` names variables left out of its environment.
///
/// The worker inherits the supervisor's signal mask: SIGTERM and SIGINT
/// stay blocked in it, so the SIGTERM a service manager's stop sends to
/// every process does not end it, and the supervisor stops it with
/// `internal.shutdown`. Its tool groups start with both unblocked
/// (`ProcessGroup::spawn`).
fn spawn(
    id: WorkerId,
    sid: &str,
    state_dir: &Path,
    level: Level,
    hide: &[String],
    stack: usize,
    tx: &Sender<Msg>,
) -> io::Result<Worker> {
    let mut command = Command::new(WORKER_EXE);
    command
        .arg("worker")
        .arg("--state-dir")
        .arg(state_dir)
        .args(["--session", sid, "--log-level", level.as_str()])
        .env("CTX_AGENT_STATE_DIR", state_dir)
        .env("CTX_AGENT_SESSION", sid)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
    for var in hide {
        command.env_remove(var);
    }
    log::debug(format_args!("session {sid}: spawning worker {id}"));
    let mut child = command.spawn()?;
    let (Some(stdin), Some(stdout)) = (child.stdin.take(), child.stdout.take()) else {
        let _ = child.kill();
        let _ = child.wait();
        return Err(io::Error::other("the worker's pipes are missing"));
    };
    let (input, lines) = mpsc::channel();
    let frames = tx.clone();
    let read = move || {
        let open = internal::read_frames(stdout, &format_args!("worker {id}"), |frame| {
            frames.send(Msg::Worker { worker: id, frame }).is_ok()
        });
        if open {
            let _ = frames.send(Msg::WorkerEof { worker: id });
        }
    };
    let started = crate::spawn(&format!("worker-{id}-out"), stack, read).and_then(|_| {
        crate::spawn(&format!("worker-{id}-in"), stack, move || {
            write_lines(stdin, &lines);
        })
    });
    if let Err(e) = started {
        let _ = child.kill();
        let _ = child.wait();
        return Err(e);
    }
    Ok(Worker {
        sid: sid.to_owned(),
        child,
        input,
        issued: 0,
        report: None,
        slot: false,
        slot_request: None,
        stopping: false,
        pgids: HashSet::new(),
        forwards: HashMap::new(),
        idle_since: None,
        kill: None,
        eof_at: None,
        init_reply: None,
        init_error: None,
        wakes: Vec::new(),
    })
}

fn write_lines(mut stdin: impl Write, lines: &Receiver<String>) {
    for line in lines {
        let written = stdin
            .write_all(line.as_bytes())
            .and_then(|()| stdin.write_all(b"\n"))
            .and_then(|()| stdin.flush());
        if written.is_err() {
            return;
        }
    }
}

impl Hub {
    pub(super) fn free_slots(&self) -> usize {
        let used = self.workers.values().filter(|w| w.slot).count();
        cap(self.limits.max_workers).saturating_sub(used)
    }

    fn live_places(&self) -> bool {
        cap(self.limits.max_live_workers) > self.workers.len()
    }

    /// Whether a worker could start right now without passing anyone in
    /// the queue or stopping another worker.
    pub(super) fn can_start_now(&self) -> bool {
        self.shutdown.is_none()
            && self.callbacks.is_empty()
            && self.queue.is_empty()
            && self.free_slots() > 0
            && self.live_places()
    }

    /// Starts the session's worker with its first grant, `internal.init`.
    /// `reply` answers the request that started it once the worker took
    /// its session. The binding `internal.init` resolves is the one the
    /// next turn runs with: the session's, switched by its pending inputs
    /// in order.
    pub(super) fn start_worker(
        &mut self,
        sid: &str,
        reply: Option<(ConnId, String, Value)>,
    ) -> Start {
        if let Err(e) = self.settle_owed(sid) {
            log::error(format_args!("session {sid}: {e}"));
            return Start::Owed;
        }
        self.reconcile_and_append(sid);
        match self.prepare_recovery(sid, true) {
            Ok(Recovery::Ready) => self.spawn_worker(sid, reply),
            Ok(Recovery::Idle) => {
                self.reject_start(sid, ended(sid));
                Start::Rejected
            }
            Ok(Recovery::Capped) => {
                self.reject_start(
                    sid,
                    internal_error("the turn reached its crash recovery limit"),
                );
                Start::Rejected
            }
            Err(e) if matches!(*e, StoreErrorKind::NotFound { .. }) => {
                let removed = [sid.to_owned()];
                announce_deleted(&mut self.sessions, &mut self.conns, &removed);
                self.forget_deleted(&removed);
                Start::Rejected
            }
            Err(e) => {
                log::error(format_args!("session {sid}: cannot record recovery: {e}"));
                Start::Retry
            }
        }
    }

    fn spawn_worker(&mut self, sid: &str, reply: Option<(ConnId, String, Value)>) -> Start {
        self.reload_config();
        let Some((binding, resume, open)) = self.sessions.rows.get(sid).map(|row| {
            let summary = row.summary();
            let binding = summary.next_binding().provider.clone();
            let open =
                (row.resume && summary.state().in_turn()).then(|| summary.provider().clone());
            (binding, row.resume, open)
        }) else {
            return Start::Failed;
        };
        let (provider, provider_error) = self.resolve_binding(&binding);
        let (resume_provider, resume_provider_error) = match &open {
            Some(open) if *open != binding => self.resolve_binding(open),
            _ => (None, None),
        };
        let hide: Vec<String> = self
            .live
            .providers
            .values()
            .filter_map(|p| match &p.key {
                Some(KeySource::Env(var)) => Some(var.clone()),
                _ => None,
            })
            .collect();
        self.next_worker += 1;
        let wid = WorkerId(self.next_worker);
        let state_dir = self.lock.state().path().to_owned();
        let mut worker = match spawn(
            wid, sid, &state_dir, self.level, &hide, self.stack, &self.tx,
        ) {
            Ok(worker) => worker,
            Err(e) => {
                log::error(format_args!("session {sid}: cannot start a worker: {e}"));
                return Start::Failed;
            }
        };
        if let Some(row) = self.sessions.rows.get_mut(sid)
            && row.pending_launch.take().is_some()
        {
            crate::store::test_crash_after("recovery_spawn");
        }
        let init = Init {
            config_dir: self.config_dir().to_owned(),
            config_path: self.explicit_config().map(std::path::Path::to_owned),
            listener: self.listener,
            proto: PROTO_VERSION,
            session: sid.to_owned(),
            provider,
            provider_error,
            limits: self.limits.clone(),
            config: InitConfig {
                compaction: self.live.compaction.clone(),
                retry: self.live.retry.clone(),
                show_reasoning: self.live.show_reasoning,
                cache_ttl: self.live.cache_ttl,
            },
            resume,
            resume_provider,
            resume_provider_error,
        };
        worker.issued = 1;
        worker.slot = true;
        worker.init_reply = reply;
        self.conns
            .add_worker(worker_conn(wid), worker.input.clone());
        self.workers.insert(wid, worker);
        if !self.forward(wid, ForwardKind::Init, None, Init::TYPE, &init) {
            self.conns.remove_worker(worker_conn(wid));
            if let Some(mut worker) = self.workers.remove(&wid) {
                worker.kill_now(KillCause::Stop);
                let _ = worker.child.wait();
            }
            return Start::Failed;
        }
        if let Some(row) = self.sessions.rows.get_mut(sid) {
            row.worker = Some(wid);
            row.scheduled = false;
        }
        log::debug(format_args!("session {sid}: started worker {wid}"));
        Start::Started
    }

    fn reject_start(&mut self, sid: &str, error: WireError) {
        if let Some(held) = self
            .sessions
            .rows
            .get_mut(sid)
            .and_then(|r| r.held_compact.take())
        {
            self.fail(held.conn, held.id, error);
        }
    }

    /// A profile binding with its key resolved, or why it does not
    /// resolve; nothing for an inline binding, which the worker reads from
    /// the session's credentials.
    fn resolve_binding(&self, binding: &ProviderRef) -> (Option<ResolvedProvider>, Option<String>) {
        let ProviderRef::Profile(name) = binding else {
            return (None, None);
        };
        let Some(profile) = self.live.providers.get(name) else {
            return (
                None,
                Some(format!("profile {name}: not in the config file")),
            );
        };
        match profile.resolve(name) {
            Ok(provider) => (
                Some(ResolvedProvider {
                    name: name.clone(),
                    provider,
                }),
                None,
            ),
            Err(e) => (None, Some(e.to_string())),
        }
    }

    /// Sends a request to a worker and returns whether it went out. A
    /// request that does not encode, or whose worker is gone, is answered
    /// with the error and changes nothing. Interrupts, ends and
    /// interrupting shutdowns that go unanswered for [`KILL_AFTER`] kill
    /// the worker.
    pub(super) fn forward(
        &mut self,
        wid: WorkerId,
        kind: ForwardKind,
        client: Option<(ConnId, String)>,
        wire_type: &str,
        data: &impl Serialize,
    ) -> bool {
        self.forward_id(wid, kind, client, wire_type, serde_json::to_value(data))
            .is_some()
    }

    /// [`Hub::forward`] of encoded data, returning the id the request went out
    /// with.
    pub(super) fn forward_id(
        &mut self,
        wid: WorkerId,
        kind: ForwardKind,
        client: Option<(ConnId, String)>,
        wire_type: &str,
        data: serde_json::Result<Value>,
    ) -> Option<String> {
        let refused = match (self.workers.contains_key(&wid), data) {
            (true, Ok(data)) => Ok(data),
            (false, _) => Err(gone()),
            (true, Err(e)) => Err(internal_error(format!("cannot encode {wire_type}: {e}"))),
        };
        let data = match refused {
            Ok(data) => data,
            Err(error) => {
                match client {
                    Some((conn, id)) => self.fail(conn, id, error),
                    None => log::error(format_args!("worker {wid}: {}", error.message)),
                }
                return None;
            }
        };
        let worker = self.workers.get_mut(&wid)?;
        self.next_forward += 1;
        let id = format!("w{}", self.next_forward);
        worker.send(&Frame::Req(ReqFrame {
            v: PROTO_VERSION,
            id: id.clone(),
            r#type: wire_type.to_owned(),
            data,
        }));
        worker.forwards.insert(id.clone(), Forward { kind, client });
        if matches!(
            kind,
            ForwardKind::Interrupt | ForwardKind::End | ForwardKind::ShutdownInterrupt
        ) {
            self.timers.add(
                Instant::now() + KILL_AFTER,
                Timer::Answer {
                    worker: wid,
                    forward: id.clone(),
                },
            );
        }
        Some(id)
    }

    /// Forwards a send, compact or wake-up. An idle worker gets it as a
    /// grant when a slot is free; with no slot free it is stopped and the
    /// request, rebuilt with `into_request`, waits for its exit, to be
    /// handled as for a session without a worker.
    pub(super) fn forward_input<T: Serialize>(
        &mut self,
        (conn, id): (ConnId, String),
        wid: WorkerId,
        wire_type: &str,
        payload: T,
        resolved: Option<&ResolvedProvider>,
        into_request: fn(T) -> Request,
    ) {
        let Some((idle, sid)) = self.workers.get(&wid).map(|w| (w.is_idle(), w.sid.clone())) else {
            self.fail(conn, id, gone());
            return;
        };
        if idle && self.free_slots() == 0 {
            self.stop_worker(wid, ShutdownReason::Idle);
            self.park(&sid, conn, id, into_request(payload));
            return;
        }
        let forwarded = Forwarded {
            request: &payload,
            grant: idle,
            resolved,
        };
        let sent = self.forward(
            wid,
            ForwardKind::Other,
            Some((conn, id)),
            wire_type,
            &forwarded,
        );
        if sent
            && idle
            && let Some(worker) = self.workers.get_mut(&wid)
        {
            worker.issued += 1;
            worker.slot = true;
            worker.idle_since = None;
        }
    }

    /// Asks a worker to exit. `idle` and `stop` that go unanswered for
    /// [`KILL_AFTER`] kill it without a record; `interrupt` follows the
    /// interrupt kill path.
    pub(super) fn stop_worker(&mut self, wid: WorkerId, reason: ShutdownReason) {
        if self.workers.get(&wid).is_none_or(|w| w.stopping) {
            return;
        }
        let interrupt = reason == ShutdownReason::Interrupt;
        let kind = if interrupt {
            ForwardKind::ShutdownInterrupt
        } else {
            ForwardKind::Shutdown
        };
        if !self.forward(wid, kind, None, Shutdown::TYPE, &Shutdown { reason }) {
            return;
        }
        if let Some(worker) = self.workers.get_mut(&wid) {
            worker.stopping = true;
        }
        if !interrupt {
            self.timers
                .add(Instant::now() + KILL_AFTER, Timer::StopKill { worker: wid });
        }
    }

    pub(super) fn worker_frame(&mut self, wid: WorkerId, frame: Frame) {
        let Some(sid) = self.workers.get(&wid).map(|w| w.sid.clone()) else {
            return;
        };
        match frame {
            Frame::Res(res) => self.worker_response(wid, &sid, res),
            Frame::Req(req) => self.worker_request(wid, req),
            Frame::Event(event) if internal::is_internal(&event.r#type) => {
                self.worker_report(wid, &sid, &event.r#type, event.data);
            }
            Frame::Event(event) => {
                let child = self
                    .sessions
                    .rows
                    .get(&sid)
                    .is_some_and(|row| row.parent().is_some());
                let finished = if child && event.r#type == "turn.finished" {
                    decode_data::<TurnFinished>(event.data.clone()).ok()
                } else {
                    None
                };
                publish(&mut self.sessions, &mut self.conns, &sid, event);
                if let Some(finished) = finished {
                    self.turn_finished(&sid, &finished);
                }
            }
        }
    }

    fn worker_report(&mut self, wid: WorkerId, sid: &str, wire_type: &str, data: Value) {
        match wire_type {
            t if t == State::TYPE => match decode_data::<State>(data) {
                Ok(state) => self.worker_state(wid, sid, state),
                Err(e) => log::warn(format_args!("session {sid}: bad internal.state: {e}")),
            },
            t if t == ToolPgid::TYPE => match decode_data::<ToolPgid>(data) {
                Ok(group) => {
                    if let Some(worker) = self.workers.get_mut(&wid) {
                        if group.running {
                            worker.pgids.insert(group.pgid);
                        } else {
                            worker.pgids.remove(&group.pgid);
                        }
                    }
                }
                Err(e) => log::warn(format_args!("session {sid}: bad internal.tool_pgid: {e}")),
            },
            other => log::debug(format_args!("session {sid}: ignored {other}")),
        }
    }

    /// A worker's full report. It releases the worker's slot once it is not
    /// running and covers every grant sent to it, and starts the idle timer
    /// when it makes the worker idle. At a turn end the row is folded on to
    /// the end of the transcript, so the reread after the worker exits reads
    /// only what the worker wrote after its last turn end.
    fn worker_state(&mut self, wid: WorkerId, sid: &str, state: State) {
        let mut freed = false;
        let mut turn_ended = false;
        if let Some(worker) = self.workers.get_mut(&wid) {
            turn_ended = worker.in_turn() && !state.state.in_turn();
            if worker.slot && state.state != SessionState::Running && state.grants == worker.issued
            {
                worker.slot = false;
                freed = true;
            }
            worker.report = Some(state.clone());
        }
        let became_idle = self.note_idle(wid);
        if let Some(row) = self.sessions.rows.get_mut(sid) {
            row.context = state.context;
            row.live = Some(state);
            row.entry.summary.touch();
        }
        if turn_ended {
            self.fold_under_report(sid);
            self.measure(sid);
            self.evict();
        }
        if freed || became_idle {
            self.pump();
        }
    }

    /// Keeps a worker's idle mark in step with the idle predicate: the
    /// moment it becomes idle starts its `worker_idle_s` timer. Returns
    /// whether it just became idle.
    pub(super) fn note_idle(&mut self, wid: WorkerId) -> bool {
        let Some(worker) = self.workers.get_mut(&wid) else {
            return false;
        };
        if !worker.is_idle() {
            worker.idle_since = None;
            return false;
        }
        if worker.idle_since.is_some() {
            return false;
        }
        let now = Instant::now();
        worker.idle_since = Some(now);
        let wait = Duration::from_secs(u64::from(self.limits.worker_idle_s));
        self.timers.add(
            now + wait,
            Timer::Idle {
                worker: wid,
                since: now,
            },
        );
        true
    }

    /// The idle timer: a worker idle since `since` is stopped.
    pub(super) fn idle_timeout(&mut self, wid: WorkerId, since: Instant) {
        let idle = self
            .workers
            .get(&wid)
            .is_some_and(|w| w.idle_since == Some(since) && w.is_idle());
        if idle {
            self.stop_worker(wid, ShutdownReason::Idle);
        }
    }

    fn worker_response(&mut self, wid: WorkerId, sid: &str, mut res: ResFrame) {
        let Some(forward) = self
            .workers
            .get_mut(&wid)
            .and_then(|w| w.forwards.remove(&res.id))
        else {
            log::debug(format_args!(
                "session {sid}: ignored a response to {}",
                res.id
            ));
            return;
        };
        match forward.kind {
            ForwardKind::Init => {
                let refused = (!res.ok).then(|| {
                    let error = res
                        .error
                        .unwrap_or_else(|| internal_error("the worker refused its start"));
                    log::error(format_args!(
                        "session {sid}: the worker could not take its session: {}",
                        error.message
                    ));
                    error
                });
                let reply = self.workers.get_mut(&wid).and_then(|w| {
                    w.init_error.clone_from(&refused);
                    w.init_reply.take()
                });
                self.init_answered(sid, res.ok);
                if let Some((conn, id, data)) = reply {
                    let answer = match &refused {
                        None => ResFrame::ok(id, Some(data)),
                        Some(error) => ResFrame::err(id, error.clone()),
                    };
                    self.conns.respond(conn, answer);
                }
                if res.ok {
                    self.flush_wakes(sid);
                }
                let held = self
                    .sessions
                    .rows
                    .get_mut(sid)
                    .and_then(|row| row.held_compact.take());
                if let Some(HeldCompact { conn, id, compact }) = held {
                    match refused {
                        None => self.forward_input(
                            (conn, id),
                            wid,
                            "session.compact",
                            compact,
                            None,
                            Request::SessionCompact,
                        ),
                        Some(error) => self.fail(conn, id, error),
                    }
                }
            }
            ForwardKind::Shutdown | ForwardKind::ShutdownInterrupt => {}
            ForwardKind::Wake => self.wake_answered(wid, sid, &res),
            ForwardKind::End => {
                if !res.ok {
                    let error = res
                        .error
                        .unwrap_or_else(|| internal_error("the worker refused the end"));
                    self.member_error(sid, &error);
                    if let Some(row) = self.sessions.rows.get_mut(sid) {
                        row.end_on_exit = true;
                    }
                }
                self.member_done(sid);
            }
            ForwardKind::Attach { subscribe } => {
                if let Some((conn, id)) = forward.client {
                    if res.ok
                        && let Some(row) = self.sessions.rows.get_mut(sid)
                    {
                        if subscribe {
                            row.subscribe(&self.conns, conn);
                        }
                        if let Some(Value::Object(data)) = &mut res.data {
                            data.insert("seq".to_owned(), Value::from(row.seq));
                            let context = serde_json::to_value(row.context).unwrap_or(Value::Null);
                            data.insert("context".to_owned(), context);
                        }
                    }
                    res.id = id;
                    self.conns.respond(conn, res);
                }
            }
            ForwardKind::Interrupt | ForwardKind::Other => {
                if let Some((conn, id)) = forward.client {
                    res.id = id;
                    self.conns.respond(conn, res);
                }
            }
        }
    }

    /// A worker answered a wake-up. One it refused is held again, to be
    /// delivered with the next one or after its exit.
    fn wake_answered(&mut self, wid: WorkerId, sid: &str, res: &ResFrame) {
        let wake = self.workers.get_mut(&wid).and_then(|w| {
            let at = w.wakes.iter().position(|(id, _)| *id == res.id)?;
            Some(w.wakes.remove(at).1)
        });
        if !res.ok
            && let Some(wake) = wake
        {
            let reason = res.error.as_ref().map_or("", |e| e.message.as_str());
            log::warn(format_args!(
                "session {sid}: the worker refused a wake-up: {reason}"
            ));
            if let Some(row) = self.sessions.rows.get_mut(sid) {
                row.wakes.push(wake);
            }
        }
    }

    /// Requests from a worker: `internal.slot` here, every other one in
    /// [`Hub::agent_request`].
    fn worker_request(&mut self, wid: WorkerId, req: ReqFrame) {
        if req.r#type != Slot::TYPE {
            self.agent_request(wid, req);
            return;
        }
        let cause = decode_data::<Slot>(req.data).map_or_else(
            |e| {
                log::warn(format_args!("worker {wid}: bad internal.slot: {e}"));
                SlotCause::Input
            },
            |slot| slot.cause,
        );
        self.slot_requested(wid, req.id, cause);
    }

    /// `internal.slot`: answered at once for a worker already counted as
    /// holding a slot, else queued: callback requests ahead of everything,
    /// input requests by age with the run queue.
    fn slot_requested(&mut self, wid: WorkerId, id: String, cause: SlotCause) {
        let Some(worker) = self.workers.get_mut(&wid) else {
            return;
        };
        log::debug(format_args!(
            "session {}: worker {wid} asks for a run slot ({})",
            worker.sid,
            wire_name(&cause)
        ));
        if worker.slot {
            worker.issued += 1;
            worker.send(&Frame::Res(ResFrame::ok(id, None)));
            return;
        }
        worker.slot_request = Some(id);
        match cause {
            SlotCause::Callback => self.callbacks.push_back(wid),
            SlotCause::Input => self.queue.push_back(Waiting::Slot(wid)),
        }
        self.pump();
    }

    fn grant_slot(&mut self, wid: WorkerId) {
        let Some(worker) = self.workers.get_mut(&wid) else {
            return;
        };
        let Some(id) = worker.slot_request.take() else {
            return;
        };
        worker.issued += 1;
        worker.slot = true;
        worker.idle_since = None;
        worker.send(&Frame::Res(ResFrame::ok(id, None)));
    }

    /// Hands free slots out: `internal.slot {cause: "callback"}` first,
    /// then the oldest input request or run-queue entry that can start. A
    /// run-queue entry needs a live-worker place; when none can start for
    /// lack of one, the longest idle worker is stopped. An entry whose
    /// worker cannot be spawned keeps its place, and the queue waits for
    /// the next pump or [`START_RETRY`]; one whose owed record cannot be
    /// appended leaves the queue until the next request for it.
    pub(super) fn pump(&mut self) {
        if self.shutdown.is_some() {
            return;
        }
        // A blocked transcript must not keep other sessions from running.
        let mut remaining = self.queue.len();
        while self.free_slots() > 0 {
            if let Some(wid) = self.callbacks.pop_front() {
                self.grant_slot(wid);
                continue;
            }
            if remaining == 0 {
                return;
            }
            remaining -= 1;
            let room = self.live_places();
            let Some(index) = self
                .queue
                .iter()
                .position(|w| room || matches!(w, Waiting::Slot(_)))
            else {
                if self.queue.iter().any(|w| matches!(w, Waiting::Run(_))) {
                    self.stop_for_room();
                }
                return;
            };
            match self.queue.remove(index) {
                Some(Waiting::Slot(wid)) => self.grant_slot(wid),
                Some(Waiting::Run(sid)) => {
                    let runnable = self.sessions.rows.get_mut(&sid).is_some_and(|row| {
                        row.scheduled = false;
                        row.worker.is_none() && row.summary().state() != SessionState::Killed
                    });
                    if !runnable {
                        continue;
                    }
                    match self.start_worker(&sid, None) {
                        Start::Retry => {
                            self.schedule(&sid);
                            self.retry_start();
                        }
                        Start::Started | Start::Owed | Start::Rejected => {}
                        Start::Failed => {
                            if let Some(row) = self.sessions.rows.get_mut(&sid) {
                                row.scheduled = true;
                            }
                            self.queue.insert(index, Waiting::Run(sid));
                            self.retry_start();
                            return;
                        }
                    }
                }
                None => return,
            }
        }
    }

    /// Pumps the run queue again after [`START_RETRY`], unless a retry is
    /// already set.
    pub(super) fn retry_start(&mut self) {
        if !self.start_retry {
            self.start_retry = true;
            self.timers
                .add(Instant::now() + START_RETRY, Timer::StartRetry);
        }
    }

    /// Stops the idle worker that has been idle longest, unless a worker
    /// is already on its way out.
    fn stop_for_room(&mut self) {
        if self.workers.values().any(|w| w.stopping) {
            return;
        }
        let now = Instant::now();
        let longest = self
            .workers
            .iter()
            .filter(|(_, w)| w.is_idle())
            .min_by_key(|(_, w)| w.idle_since.unwrap_or(now))
            .map(|(&wid, _)| wid);
        if let Some(wid) = longest {
            self.stop_worker(wid, ShutdownReason::Idle);
        }
    }

    /// Puts a session without a worker in the run queue.
    pub(super) fn schedule(&mut self, sid: &str) {
        let Some(row) = self.sessions.rows.get_mut(sid) else {
            return;
        };
        if row.scheduled || row.worker.is_some() || row.in_backoff() {
            return;
        }
        row.scheduled = true;
        self.queue.push_back(Waiting::Run(sid.to_owned()));
    }

    pub(super) fn worker_eof(&mut self, wid: WorkerId) {
        if let Some(worker) = self.workers.get_mut(&wid) {
            worker.eof_at = Some(Instant::now());
        }
        self.reap(wid);
    }

    /// Collects an exited worker; one that closed its stdout and still runs
    /// after [`KILL_AFTER`] is killed.
    pub(super) fn reap(&mut self, wid: WorkerId) {
        let Some(worker) = self.workers.get_mut(&wid) else {
            return;
        };
        if let Ok(Some(status)) = worker.child.try_wait() {
            self.worker_exited(wid, status);
        } else {
            if worker.eof_at.is_some_and(|at| at.elapsed() >= KILL_AFTER) {
                let cause = if worker.in_turn() && !worker.stopping {
                    KillCause::Hung
                } else {
                    KillCause::Stop
                };
                worker.kill_now(cause);
            }
            self.timers
                .add(Instant::now() + REAP_POLL, Timer::Reap { worker: wid });
        }
    }

    /// A worker's answer timer ran out: the worker is killed, with the
    /// records the request calls for.
    pub(super) fn answer_timeout(&mut self, wid: WorkerId, forward: &str) {
        let Some(worker) = self.workers.get_mut(&wid) else {
            return;
        };
        let Some(kind) = worker.forwards.get(forward).map(|f| f.kind) else {
            return;
        };
        let cause = match kind {
            ForwardKind::End => KillCause::End,
            _ => KillCause::Interrupt,
        };
        log::warn(format_args!(
            "session {}: the worker did not answer within {} s; killing it",
            worker.sid,
            KILL_AFTER.as_secs()
        ));
        worker.kill_now(cause);
    }

    pub(super) fn stop_timeout(&mut self, wid: WorkerId) {
        if let Some(worker) = self.workers.get_mut(&wid) {
            worker.kill_now(KillCause::Stop);
        }
    }

    /// What follows every worker exit: tool groups of a crashed worker are
    /// killed, an interrupt or end the worker left unanswered is completed
    /// with the supervisor's records, the row is reread from the
    /// transcript, unanswered requests are answered, pending input goes
    /// back to the run queue, and waiting requests are handled again. A
    /// worker that refused `internal.init` never started: its exit only
    /// frees its place.
    fn worker_exited(&mut self, wid: WorkerId, status: ExitStatus) {
        let Some(mut worker) = self.workers.remove(&wid) else {
            return;
        };
        self.conns.remove_worker(worker_conn(wid));
        let sid = worker.sid.clone();
        self.queue
            .retain(|w| !matches!(w, Waiting::Slot(id) if *id == wid));
        self.callbacks.retain(|&id| id != wid);
        let pending = |kind| worker.forwards.values().any(|f| f.kind == kind);
        let end_pending = pending(ForwardKind::End);
        let interrupt_pending = pending(ForwardKind::Interrupt);
        let unrequested = matches!(worker.kill, None | Some(KillCause::Hung)) && !worker.stopping;
        let cause = match worker.kill {
            Some(KillCause::Interrupt) => Some(KillRecord::Interrupt),
            Some(KillCause::End) => Some(KillRecord::End),
            _ if unrequested && end_pending => Some(KillRecord::End),
            _ if unrequested && interrupt_pending => Some(KillRecord::Interrupt),
            _ => None,
        };
        let hung = worker.kill == Some(KillCause::Hung);
        let crash = (worker.init_error.is_none()
            && !end_pending
            && (hung || (!status.success() && worker.kill.is_none())))
        .then(|| crash_detail(status, hung));
        if crash.is_some() {
            log::error(format_args!(
                "session {sid}: worker {wid} exited with {status}"
            ));
            for &pgid in &worker.pgids {
                let _ = kill_group(pgid);
            }
        }
        if let Some(row) = self.sessions.rows.get_mut(&sid) {
            row.worker = None;
            row.pending_launch = None;
            if end_pending || interrupt_pending {
                row.resume = false;
            }
        }
        let record_error = cause.and_then(|cause| self.kill_records(&sid, cause).err());
        if let Some(e) = &record_error {
            log::error(format_args!("session {sid}: {e}"));
            if cause == Some(KillRecord::End) {
                self.member_failed(&sid, e);
            }
        }
        let unasked = status.success() && worker.kill.is_none() && !worker.stopping && !end_pending;
        let reported_storage_turn = worker.report.as_ref().and_then(|state| {
            (state.state == SessionState::Failed && state.reason == Some(Reason::Storage))
                .then_some(state.turn)
        });
        self.refresh_after_exit(&sid, unasked, reported_storage_turn);
        self.unreported_turn_end(&sid);
        self.wakes_after_exit(&sid, std::mem::take(&mut worker.wakes));
        self.answer_unanswered(&mut worker, record_error.as_ref());
        let (ending, retry) = self
            .sessions
            .rows
            .get_mut(&sid)
            .map_or((false, false), |row| {
                (row.ending.is_some(), std::mem::take(&mut row.end_on_exit))
            });
        if ending || retry {
            if cause != Some(KillRecord::End)
                && let Err(e) = self.end_without_worker(&sid)
            {
                log::error(format_args!("session {sid}: {e}"));
                self.member_failed(&sid, &e);
            }
            if ending {
                self.member_done(&sid);
            }
        }
        let requeue = crash.is_none()
            && worker.init_error.is_none()
            && self.shutdown.is_none()
            && self.sessions.rows.get(&sid).is_some_and(|row| {
                !row.summary().pending().is_empty() && row.summary().state() != SessionState::Killed
            });
        if let Some(detail) = crash {
            self.crashed(&sid, detail, interrupt_pending);
        } else if requeue {
            self.schedule(&sid);
        }
        let parked = self
            .sessions
            .rows
            .get_mut(&sid)
            .map(|row| std::mem::take(&mut row.parked))
            .unwrap_or_default();
        for parked in parked {
            self.redispatch(parked);
        }
        self.pump();
    }

    /// A failed sync and rollback can leave the worker's terminal record
    /// visible even though it reported a storage failure for that turn.
    fn refresh_after_exit(&mut self, sid: &str, unasked: bool, reported_storage_turn: Option<u64>) {
        let storage_failure = unasked || reported_storage_turn.is_some();
        if storage_failure {
            self.evict();
        }
        let before = self.row_state(sid);
        self.refresh(sid);
        if storage_failure
            && let Some(summary) = self.sessions.summary(sid)
            && (summary.state().in_turn()
                || (reported_storage_turn == Some(summary.turn())
                    && summary.state() != SessionState::Killed))
            && let Err(e) = self.record_end(sid, Owed::Storage(summary.turn()))
        {
            log::error(format_args!("session {sid}: {e}"));
        }
        self.announce_state(sid, before);
    }

    /// Answers the requests an exited worker left unanswered. An interrupt
    /// is done once the worker is gone, unless the record of the kill
    /// failed with `record_error`. The others get the worker's refusal of
    /// `internal.init` when it refused it.
    fn answer_unanswered(&mut self, worker: &mut Worker, record_error: Option<&StoreError>) {
        let exited = || {
            worker
                .init_error
                .clone()
                .unwrap_or_else(|| internal_error("the session's worker exited before answering"))
        };
        if let Some((conn, id, _)) = worker.init_reply.take() {
            self.fail(conn, id, exited());
        }
        let held = self
            .sessions
            .rows
            .get_mut(&worker.sid)
            .and_then(|row| row.held_compact.take());
        if let Some(held) = held {
            self.fail(held.conn, held.id, exited());
        }
        for forward in std::mem::take(&mut worker.forwards).into_values() {
            let Some((conn, id)) = forward.client else {
                continue;
            };
            match (forward.kind, record_error) {
                (ForwardKind::Interrupt, None) => self.conns.respond(conn, ResFrame::ok(id, None)),
                (ForwardKind::Interrupt, Some(e)) => self.fail(conn, id, WireError::from(e)),
                _ => self.fail(conn, id, exited()),
            }
        }
    }

    /// The records of a kill after an unanswered interrupt or end, or of an
    /// interrupt or end for a session without a worker, written under the
    /// session lock: an interrupt ends a turn in progress `interrupted`, an
    /// end records `killed`. Turn events are sent only for a turn these
    /// records ended. Returns the summary with the record, when one was
    /// written.
    pub(super) fn kill_records(
        &mut self,
        sid: &str,
        kill: KillRecord,
    ) -> Result<Option<Summary>, StoreError> {
        let wake = !self.ends.values().any(|end| end.cancels(sid));
        let written = self
            .lock
            .open_session(sid, self.sessions.summary(sid))
            .and_then(|mut session| {
                let in_turn = session.summary().state().in_turn();
                let turn = session.summary().turn();
                let state = match kill {
                    KillRecord::End => SupervisorState::Killed { wake },
                    KillRecord::Interrupt => SupervisorState::Interrupted,
                };
                let wrote = session.record_state(state)?;
                Ok((wrote, in_turn, turn, session.summary().clone()))
            });
        let (wrote, in_turn, turn, summary) = written?;
        if wrote && in_turn {
            let agent_id = sid.to_owned();
            self.publish(
                sid,
                &Event::TurnInterrupted(TurnInterrupted {
                    agent_id: agent_id.clone(),
                }),
            );
            self.publish(
                sid,
                &Event::TurnFinished(TurnFinished {
                    agent_id,
                    turn,
                    status: TurnStatus::Interrupted,
                    stop: None,
                    error: None,
                    usage: Usage::default(),
                }),
            );
        }
        if !wrote {
            return Ok(None);
        }
        if kill == KillRecord::End {
            self.killed(sid, summary.clone());
        }
        if in_turn {
            if let Some(row) = self.sessions.rows.get_mut(sid) {
                row.finished = Some((turn, None));
            }
            self.child_turn_ended(sid, turn, None, None);
        }
        Ok(Some(summary))
    }

    /// A `killed` record the supervisor wrote: the row takes the summary
    /// and subscribers get `session.state`.
    pub(super) fn killed(&mut self, sid: &str, summary: Summary) {
        if let Some(row) = self.sessions.rows.get_mut(sid) {
            row.replace_summary(summary);
        }
        self.publish_state(sid, SessionState::Killed, None);
    }

    pub(super) fn row_state(&self, sid: &str) -> Option<(SessionState, Option<Reason>)> {
        self.sessions
            .rows
            .get(sid)
            .map(|row| (row.state(), row.reason()))
    }

    /// Sends `session.state` when the row's state or reason is not
    /// `before`.
    pub(super) fn announce_state(
        &mut self,
        sid: &str,
        before: Option<(SessionState, Option<Reason>)>,
    ) {
        let Some(after) = self.row_state(sid) else {
            return;
        };
        if Some(after) != before {
            self.publish_state(sid, after.0, after.1);
        }
    }

    /// Reads a session's row from its transcript again.
    pub(super) fn refresh(&mut self, sid: &str) {
        let Some(fold) = self.read_row(sid) else {
            return;
        };
        if let Some(row) = self.sessions.rows.get_mut(sid) {
            row.replace_summary(fold.summary);
        }
        self.measure(sid);
    }

    /// Folds a session's row on to the end of its transcript while its
    /// worker lives.
    fn fold_under_report(&mut self, sid: &str) {
        let Some(fold) = self.read_row(sid) else {
            return;
        };
        if let Some(row) = self.sessions.rows.get_mut(sid) {
            row.fold_under_report(fold.summary);
        }
    }

    /// The session's row read from its transcript, on from the row's fold
    /// position while the active segment allows it. `None` when the row or
    /// the transcript cannot be read.
    fn read_row(&self, sid: &str) -> Option<Fold> {
        let row = self.sessions.rows.get(sid)?;
        match self.lock.read_summary(sid, Some(row.summary())) {
            Ok(Some(fold)) => {
                for line in &fold.skipped {
                    log::warn(line);
                }
                log::debug(format_args!(
                    "session {sid}: read bytes {} to {} of the transcript",
                    fold.from,
                    fold.end()
                ));
                Some(fold)
            }
            Ok(None) => None,
            Err(e) => {
                log::warn(format_args!("session {sid}: {e}"));
                None
            }
        }
    }
}
