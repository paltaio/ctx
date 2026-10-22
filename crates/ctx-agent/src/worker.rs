//! Worker mode: one process per session, started by a supervisor and
//! driven over stdin and stdout with the client envelope.
//!
//! The worker holds the session lock for its life and is the only writer
//! of the session's files while it runs. It starts a turn only on a run
//! slot grant (`internal.init`, a forwarded input marked `grant`, or the
//! answer to its `internal.slot`), counts every grant it receives and
//! reports the count in every `internal.state`.

mod agent;
mod callback;
mod calls;
mod compact;
mod conversation;
mod link;
mod report;
mod resume;
mod step;
mod turn;

use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::time::{Duration, Instant};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config::Limits;
use crate::input;
use crate::internal::{
    self, EndForward, Init, InitConfig, Payload, ResolvedProvider, Shutdown, ShutdownReason, Slot,
    SlotCause, ToolPgid, Wake,
};
use crate::log;
use crate::protocol::{
    self, AgentModel, ContextUsage, Effort, ErrorCode, ErrorReason, Event, EventFrame, Frame,
    Origin, ProviderSpec, Reason, ReqFrame, ResFrame, SessionCompact, SessionSend, SessionSendOk,
    SessionState, SessionStateChanged, SessionTarget, SessionUpdate, Stop, Thinking, TurnCause,
    TurnFinished, TurnInterrupted, TurnStarted, Usage, WireError,
};
use crate::provider::ToolDef;
use crate::provider::http::AttemptEvent;
use crate::provider::{Accounting, check_binding};
use crate::store::{
    ConfigRecord, InputPart, Item, Meta, NewProvider, ProviderRef, Queued, QueuedInput, SpillCaps,
    StateDir, StateRecord, StoreError, Totals, UserRecord, WorkerSession,
};
use crate::tools::group::Groups;
use crate::tools::{self, Backlog, Ledger, Spill, Window};
use compact::Summarize;
use conversation::Conversation;
use link::{Msg, Output};
use resume::OpenTurn;
use step::{BindingKey, Resolved, Step};
use turn::{Binding, End};

/// Stack size of the stdin thread, which starts before `internal.init`
/// says the configured size.
const STACK_BYTES: usize = 256 << 10;
/// Between SIGTERM and SIGKILL when a tool group is stopped.
const GROUP_GRACE: Duration = Duration::from_secs(2);
/// Test hook, read from the worker's environment: after the record that
/// ends a turn, the worker waits this many milliseconds before it
/// announces the end.
const TEST_TURN_END_PAUSE_VAR: &str = "CTX_AGENT_TEST_TURN_END_PAUSE_MS";

fn turn_end_pause() -> Duration {
    std::env::var(TEST_TURN_END_PAUSE_VAR)
        .ok()
        .and_then(|ms| ms.parse().ok())
        .map_or(Duration::ZERO, Duration::from_millis)
}

/// Serves session `sid` until the supervisor ends it or goes away.
pub fn run(state_dir: PathBuf, sid: String) -> ExitCode {
    let cancel = Arc::new(AtomicU32::new(0));
    let (tx, rx) = mpsc::channel();
    if let Err(e) = link::spawn(
        std::io::stdin(),
        tx.clone(),
        Arc::clone(&cancel),
        STACK_BYTES,
    ) {
        log::error(format_args!(
            "session {sid}: cannot start the stdin reader: {e}"
        ));
        return ExitCode::FAILURE;
    }
    let mut out = Output::new();
    let (id, mut init) = match wait_for_init(&rx) {
        Ok(Some(found)) => found,
        Ok(None) => return ExitCode::SUCCESS,
        Err(message) => {
            log::error(format_args!("session {sid}: {message}"));
            return ExitCode::FAILURE;
        }
    };
    if init.session != sid {
        let message = format!("this worker serves session {sid}");
        out.send(&Frame::Res(ResFrame::err(
            id,
            error(ErrorCode::Invalid, None, message),
        )));
        return ExitCode::FAILURE;
    }
    let state = StateDir::new(state_dir);
    let (session, loaded) = match WorkerSession::open(&state, &sid) {
        Ok(opened) => opened,
        Err(e) => {
            log::error(format_args!("session {sid}: cannot open the session: {e}"));
            out.send(&Frame::Res(ResFrame::err(id, store_error(&e))));
            return ExitCode::FAILURE;
        }
    };
    for skipped in &loaded.skipped {
        log::warn(skipped);
    }
    let open = if init.resume {
        let pending: BTreeSet<u64> = session.pending_inputs().map(|q| q.q).collect();
        resume::open_turn(&loaded.records, &pending)
    } else {
        None
    };
    let resume_error = init.resume_provider_error.take();
    let conversation = Conversation::from_records(session.dir(), &loaded.records);
    let mut worker = Worker::new(
        sid,
        session,
        Pipes {
            out,
            tx,
            rx,
            cancel,
        },
        init,
        conversation,
        state,
    );
    match worker.start(id, open, resume_error) {
        Flow::Exit(code) => code,
        Flow::Continue => worker.serve(),
    }
}

/// The id and data of the first frame, which must be `internal.init`;
/// `None` when stdin ends first.
fn wait_for_init(rx: &Receiver<Msg>) -> Result<Option<(String, Init)>, String> {
    match rx.recv() {
        Ok(Msg::Frame(Frame::Req(req))) if req.r#type == Init::TYPE => {
            protocol::decode_data::<Init>(req.data)
                .map(|init| Some((req.id, init)))
                .map_err(|e| format!("cannot read internal.init: {e}"))
        }
        Ok(Msg::Frame(_) | Msg::Provider { .. } | Msg::Tool { .. }) => {
            Err("the first frame is not internal.init".to_owned())
        }
        Ok(Msg::Eof) | Err(_) => Ok(None),
    }
}

fn error(code: ErrorCode, reason: Option<ErrorReason>, message: impl Into<String>) -> WireError {
    WireError {
        code,
        message: message.into(),
        reason,
    }
}

fn store_error(e: &StoreError) -> WireError {
    match e {
        StoreError::OwnedElsewhere { .. } => error(
            ErrorCode::Conflict,
            Some(ErrorReason::OwnedElsewhere),
            e.to_string(),
        ),
        StoreError::NotFound { .. } | StoreError::Incomplete { .. } => {
            error(ErrorCode::NotFound, None, e.to_string())
        }
        StoreError::Ended { .. } => {
            error(ErrorCode::Conflict, Some(ErrorReason::Ended), e.to_string())
        }
        _ => error(ErrorCode::Internal, None, e.to_string()),
    }
}

enum Flow {
    Continue,
    Exit(ExitCode),
}

#[derive(Debug)]
struct Turn {
    number: u64,
    /// The usage of the turn's steps.
    usage: Usage,
    /// The number of the turn's next step.
    next_step: u64,
    /// When the turn times out.
    deadline: Instant,
    /// The stop of the last assistant item the turn stored.
    stop: Option<Stop>,
    /// The provider the turn runs with, once resolved.
    binding: Option<Resolved>,
    step: Option<Step>,
    /// A summarize in progress; no step starts meanwhile.
    compaction: Option<Box<Summarize>>,
    /// The keys of the turn's last tool calls.
    loops: Window,
    /// A callback call has its result and the turn waits in
    /// `waiting_input` for the run slot it asked for.
    slot_wait: bool,
}

impl Turn {
    /// Turn `number`, whose clock runs `limit_s` seconds from now.
    fn new(number: u64, limit_s: u32) -> Self {
        Self {
            number,
            usage: Usage::default(),
            next_step: 1,
            deadline: Instant::now() + Duration::from_secs(limit_s.into()),
            stop: None,
            binding: None,
            step: None,
            compaction: None,
            loops: Window::default(),
            slot_wait: false,
        }
    }

    /// Shuts the running attempt of the step or the summary request down.
    fn abandon(&mut self) {
        if let Some(step) = &mut self.step {
            step.attempts.abandon();
        }
        if let Some(compaction) = &mut self.compaction {
            compaction.attempts.abandon();
        }
    }
}

/// A `session.compact` without a grant, waiting for the run slot it asked
/// for.
#[derive(Debug)]
struct HeldCompact {
    id: String,
    instructions: Option<String>,
}

/// The worker's queue and output.
struct Pipes {
    out: Output,
    tx: Sender<Msg>,
    rx: Receiver<Msg>,
    cancel: Arc<AtomicU32>,
}

/// How [`Worker::finish_turn`] records a turn's end.
enum EndRecord {
    /// A state record with the turn's usage.
    WithUsage,
    /// A state record without usage.
    WithoutUsage,
    /// No record: the writer has stopped.
    Skip,
}

/// An input that starts a turn directly instead of waiting as `queued`.
struct Direct {
    origin: Origin,
    /// The child and child turn of a wake-up.
    wake: Option<(String, u64)>,
    parts: Vec<InputPart>,
    provider: Option<NewProvider>,
    model: Option<String>,
    effort: Option<Effort>,
}

struct Worker {
    sid: String,
    session: WorkerSession,
    /// The state directory, where the children's transcripts are read.
    state: StateDir,
    out: Output,
    /// Handed to attempt threads, which feed the queue.
    tx: Sender<Msg>,
    rx: Receiver<Msg>,
    /// Interrupts, ends and shutdowns read from stdin and not yet taken
    /// off the queue, plus 1 once stdin ended.
    cancel: Arc<AtomicU32>,
    limits: Limits,
    config: InitConfig,
    conversation: Conversation,
    /// Attempts started; each attempt's events carry its number.
    attempts: u64,
    /// Provider events that arrived while a cancel waited in the queue.
    deferred: VecDeque<(u64, AttemptEvent)>,
    /// Thinking modes providers asked for, by model.
    thinking: BTreeMap<String, Thinking>,
    accounting: Accounting,
    /// The binding of the last step counted in `accounting`.
    counted: Option<BindingKey>,
    /// The context usage after the last step or compaction.
    context: Option<ContextUsage>,
    held_compact: Option<HeldCompact>,
    /// Models the session's effort was reported as having no effect on.
    effort_warned: BTreeSet<String>,
    /// Models the server was reported as dropping old messages silently
    /// for.
    truncation_warned: BTreeSet<String>,
    /// Why the profile binding of `internal.init` did not resolve.
    provider_error: Option<String>,
    /// Resolved profiles by name, from `internal.init` and forwarded sends.
    profiles: BTreeMap<String, ResolvedProvider>,
    /// Grants settled: used by a turn whose `running` record is written,
    /// or lapsed. Every report carries this count.
    grants: u64,
    /// A grant received and not settled yet. It settles before the next
    /// frame is taken off the queue.
    unsettled: bool,
    /// The id of the outstanding `internal.slot`.
    slot_request: Option<String>,
    requests: u64,
    turn: Option<Turn>,
    groups: Groups,
    /// The tools every request offers.
    tools: Vec<ToolDef>,
    /// Files read in this worker's life, for the read-before-edit check.
    ledger: Ledger,
    spill: Spill,
    /// Shell calls started; each call's output carries its number.
    shell_seq: u64,
    /// Shell output in the queue, shared with the readers.
    backlog: Backlog,
    /// Callback calls this worker gave a result.
    resolved: HashSet<String>,
}

impl Worker {
    fn new(
        sid: String,
        session: WorkerSession,
        pipes: Pipes,
        init: Init,
        conversation: Conversation,
        state: StateDir,
    ) -> Self {
        let profiles = init
            .provider
            .into_iter()
            .chain(init.resume_provider)
            .map(|resolved| (resolved.name.clone(), resolved))
            .collect();
        let caps = SpillCaps::new(init.limits.max_store_bytes.unwrap_or(u64::MAX));
        let spill = Spill::new(session.dir(), caps);
        let header = session.summary().header();
        let subagents = header.subagents && header.depth < init.limits.max_depth;
        let tools = tools::offered(subagents, &header.tools);
        Self {
            sid,
            session,
            state,
            out: pipes.out,
            tx: pipes.tx,
            rx: pipes.rx,
            cancel: pipes.cancel,
            limits: init.limits,
            config: init.config,
            conversation,
            attempts: 0,
            deferred: VecDeque::new(),
            thinking: BTreeMap::new(),
            accounting: Accounting::default(),
            counted: None,
            context: None,
            held_compact: None,
            effort_warned: BTreeSet::new(),
            truncation_warned: BTreeSet::new(),
            provider_error: init.provider_error,
            profiles,
            grants: 0,
            unsettled: true,
            slot_request: None,
            requests: 0,
            turn: None,
            groups: Groups::default(),
            tools,
            ledger: Ledger::default(),
            spill,
            shell_seq: 0,
            backlog: Backlog::default(),
            resolved: HashSet::new(),
        }
    }

    /// Answers `internal.init`. A turn the transcript left open is
    /// continued when `open` holds it, and closed otherwise; then the init
    /// grant starts a turn when inputs are pending, or lapses.
    /// `resume_error` says why the continued turn's binding did not
    /// resolve.
    fn start(&mut self, id: String, open: Option<OpenTurn>, resume_error: Option<String>) -> Flow {
        self.reply(ResFrame::ok(id, None));
        let begun = if let Some(open) = open {
            self.resume_turn(open, resume_error)
        } else {
            if !self.has_pending() {
                self.settle();
            }
            self.send_state();
            self.close_open_turn().and_then(|()| {
                if self.has_pending() {
                    self.start_turn(None)
                } else {
                    Ok(())
                }
            })
        };
        match begun {
            Ok(()) => Flow::Continue,
            Err(e) => self.store_failed(&e, None),
        }
    }

    /// The main loop: the only thread that runs the turn, writes the
    /// transcript and writes stdout. It waits on its queue no longer than
    /// the nearest deadline.
    fn serve(mut self) -> ExitCode {
        loop {
            if let Flow::Exit(code) = self.advance() {
                return code;
            }
            let msg = match self.next_deadline() {
                Some(at) => match self
                    .rx
                    .recv_timeout(at.saturating_duration_since(Instant::now()))
                {
                    Ok(msg) => Some(msg),
                    Err(RecvTimeoutError::Timeout) => None,
                    Err(RecvTimeoutError::Disconnected) => Some(Msg::Eof),
                },
                None => Some(self.rx.recv().unwrap_or(Msg::Eof)),
            };
            let flow = match msg {
                Some(Msg::Frame(frame)) => self.on_frame(frame),
                Some(Msg::Provider { attempt, event }) => self.on_provider(attempt, event),
                Some(Msg::Tool { call, data }) => self.on_tool(call, data),
                Some(Msg::Eof) => return self.supervisor_gone(),
                None => self.on_deadline(),
            };
            if let Flow::Exit(code) = flow {
                return code;
            }
            if self.out.is_broken() {
                return self.supervisor_gone();
            }
        }
    }

    /// stdin ended or stdout broke: the running tool groups are stopped and
    /// nothing is recorded, so the turn stays open for a later resume.
    fn supervisor_gone(&mut self) -> ExitCode {
        log::info(format_args!("session {}: the supervisor is gone", self.sid));
        self.stop_groups(false);
        ExitCode::SUCCESS
    }

    fn on_frame(&mut self, frame: Frame) -> Flow {
        match frame {
            Frame::Req(req) => {
                if link::CANCELS.contains(&req.r#type.as_str()) {
                    let _ = self
                        .cancel
                        .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1));
                }
                let id = req.id.clone();
                match self.request(req) {
                    Ok(flow) => flow,
                    Err(e) => self.store_failed(&e, Some(id)),
                }
            }
            Frame::Res(res) => self.on_response(&res),
            Frame::Event(_) => Flow::Continue,
        }
    }

    fn request(&mut self, req: ReqFrame) -> Result<Flow, StoreError> {
        let ReqFrame {
            id, r#type, data, ..
        } = req;
        match r#type.as_str() {
            "session.send" => self.on_send(id, data),
            "session.interrupt" => self.on_interrupt(id, data),
            "session.end" => self.on_end(id, data),
            "session.update" => self.on_update(id, data),
            "session.attach" => Ok(self.on_attach(id, data)),
            "session.compact" => self.on_compact(id, data),
            t if t == Wake::TYPE => self.on_wake(id, data),
            "tool.result" => self.on_tool_result(id, data),
            t if t == Shutdown::TYPE => self.on_shutdown(id, data),
            t if t == Init::TYPE => {
                self.reply_error(
                    &id,
                    ErrorCode::Invalid,
                    None,
                    "the worker is already started",
                );
                Ok(Flow::Continue)
            }
            other => {
                let message = format!("unknown request type {other:?}");
                self.reply_error(&id, ErrorCode::Unsupported, None, message);
                Ok(Flow::Continue)
            }
        }
    }

    /// The answer to the running agent call's request, or to
    /// `internal.slot`: an ok is a grant, used at once or lapsed.
    fn on_response(&mut self, res: &ResFrame) -> Flow {
        if self.awaits_agent(&res.id) {
            return self.on_agent_answer(res);
        }
        if self.slot_request.as_deref() != Some(res.id.as_str()) {
            log::debug(format_args!(
                "session {}: ignored a response to {}",
                self.sid, res.id
            ));
            return Flow::Continue;
        }
        self.slot_request = None;
        if !res.ok {
            log::warn(format_args!(
                "session {}: the supervisor refused a run slot: {:?}",
                self.sid, res.error
            ));
            return Flow::Continue;
        }
        self.unsettled = true;
        let waiting = self.turn.as_ref().is_some_and(|turn| turn.slot_wait);
        let used = if waiting {
            self.leave_waiting_input()
        } else if self.turn.is_none() && self.has_pending() {
            self.start_turn(None)
        } else if self.turn.is_none()
            && let Some(held) = self.held_compact.take()
        {
            self.start_compact(held.id, held.instructions)
        } else {
            self.lapse();
            Ok(())
        };
        match used {
            Ok(()) => Flow::Continue,
            Err(e) => self.store_failed(&e, None),
        }
    }

    /// Takes the grant a forwarded request carries, read on its own so a
    /// malformed request still settles it.
    fn take_grant(&mut self, data: &Value) -> bool {
        let grant = data.get("grant").and_then(Value::as_bool).unwrap_or(false);
        if grant {
            self.unsettled = true;
        }
        grant
    }

    /// Settles the grant in hand, if any: counts it in `grants`. Returns
    /// whether there was one.
    fn settle(&mut self) -> bool {
        let unsettled = std::mem::take(&mut self.unsettled);
        if unsettled {
            self.grants += 1;
        }
        unsettled
    }

    /// The grant in hand finds nothing to run: it settles and the new count
    /// is reported.
    fn lapse(&mut self) {
        if self.settle() {
            self.send_state();
        }
    }

    /// A slot granted to a turn waiting after a callback call: the turn
    /// goes on with a `running` record that keeps its turn and totals.
    fn leave_waiting_input(&mut self) -> Result<(), StoreError> {
        if let Some(turn) = &mut self.turn {
            turn.slot_wait = false;
        }
        let summary = self.session.summary();
        let record = StateRecord {
            at: String::new(),
            state: SessionState::Running,
            turn: summary.turn(),
            reason: None,
            status: None,
            usage: None,
            totals: summary.totals(),
            compact: false,
            wake: true,
        };
        self.session.append_state(record)?;
        self.settle();
        self.send_state();
        self.emit(&Event::SessionState(SessionStateChanged {
            state: SessionState::Running,
            reason: None,
        }));
        Ok(())
    }

    fn on_send(&mut self, id: String, data: Value) -> Result<Flow, StoreError> {
        let grant = self.take_grant(&data);
        match data.get("resolved").filter(|r| !r.is_null()) {
            None => {}
            Some(resolved) => match ResolvedProvider::deserialize(resolved) {
                Ok(resolved) => {
                    self.profiles.insert(resolved.name.clone(), resolved);
                }
                Err(e) => {
                    let message = format!("cannot read the resolved provider: {e}");
                    self.reply_error(&id, ErrorCode::Internal, None, message);
                    return Ok(self.lapsed(grant));
                }
            },
        }
        let Some(send) = self.decode::<SessionSend>(&id, data) else {
            return Ok(self.lapsed(grant));
        };
        if self.wrong_session(&id, &send.session) {
            return Ok(self.lapsed(grant));
        }
        let switches = send.changes_binding();
        let parts = match input::decode(send.input) {
            Ok(parts) => parts,
            Err(e) => {
                self.reply_error(&id, ErrorCode::Invalid, None, e.to_string());
                return Ok(self.lapsed(grant));
            }
        };
        let switch = switches.then(|| {
            let next = self.session.summary().next_binding();
            AgentModel {
                agent_id: self.sid.clone(),
                model: send.model.as_deref().unwrap_or(next.model).to_owned(),
                effort: send.effort.or(next.effort),
                provider: match &send.provider {
                    Some(ProviderSpec::Profile(name)) => name.clone(),
                    Some(ProviderSpec::Inline(_)) => "inline".to_owned(),
                    None => next.provider.name().to_owned(),
                },
            }
        });
        let provider = send.provider.map(|spec| match spec {
            ProviderSpec::Profile(name) => NewProvider::Profile(name),
            ProviderSpec::Inline(inline) => NewProvider::Inline(inline),
        });
        if grant && self.turn.is_none() {
            self.start_turn(Some(Direct {
                origin: Origin::Client,
                wake: None,
                parts,
                provider,
                model: send.model,
                effort: send.effort,
            }))?;
            self.reply_data(
                id,
                &SessionSendOk {
                    queued: false,
                    position: None,
                },
            );
        } else {
            let cap = usize::try_from(self.limits.max_queued_inputs).unwrap_or(usize::MAX);
            if self.client_inputs_pending() >= cap {
                let message = format!("{cap} client inputs are already queued");
                self.reply_error(
                    &id,
                    ErrorCode::Denied,
                    Some(ErrorReason::AtCapacity),
                    message,
                );
                return Ok(self.lapsed(grant));
            }
            let at = self.session.queue_input(QueuedInput {
                origin: Origin::Client,
                parts,
                provider,
                model: send.model,
                effort: send.effort,
                wake: None,
            })?;
            self.reply_data(
                id,
                &SessionSendOk {
                    queued: true,
                    position: Some(at.position),
                },
            );
            self.settle();
            self.send_state();
            if self.turn.is_none() {
                self.request_slot(SlotCause::Input);
            }
        }
        if let Some(switch) = switch {
            self.emit(&Event::AgentModel(switch));
        }
        Ok(Flow::Continue)
    }

    /// `session.compact`: with a grant, starts a compact turn; without one,
    /// holds the request and asks for a slot. `busy` while a turn is open,
    /// inputs wait, or a compact is held.
    fn on_compact(&mut self, id: String, data: Value) -> Result<Flow, StoreError> {
        let grant = self.take_grant(&data);
        let Some(compact) = self.decode::<SessionCompact>(&id, data) else {
            return Ok(self.lapsed(grant));
        };
        if self.wrong_session(&id, &compact.session) {
            return Ok(self.lapsed(grant));
        }
        if self.turn.is_some() || self.has_pending() || self.held_compact.is_some() {
            self.reply_busy(&id);
            return Ok(self.lapsed(grant));
        }
        if grant {
            self.start_compact(id, compact.instructions)?;
        } else {
            self.held_compact = Some(HeldCompact {
                id,
                instructions: compact.instructions,
            });
            self.request_slot(SlotCause::Input);
        }
        Ok(Flow::Continue)
    }

    fn reply_busy(&mut self, id: &str) {
        let message = format!("session {} has a turn open or inputs waiting", self.sid);
        self.reply_error(id, ErrorCode::Conflict, Some(ErrorReason::Busy), message);
    }

    fn on_interrupt(&mut self, id: String, data: Value) -> Result<Flow, StoreError> {
        let Some(target) = self.decode::<SessionTarget>(&id, data) else {
            return Ok(Flow::Continue);
        };
        if self.wrong_session(&id, &target.session) {
            return Ok(Flow::Continue);
        }
        if self.turn.is_some() {
            self.end_turn(&End::Interrupted)?;
            self.after_turn();
        }
        self.reply(ResFrame::ok(id, None));
        Ok(Flow::Continue)
    }

    /// Records `killed`, answers and exits. An end without `wake` comes
    /// from the parent's `agent_cancel`: the turn it ends wakes nobody.
    fn on_end(&mut self, id: String, data: Value) -> Result<Flow, StoreError> {
        let Some(target) = self.decode::<EndForward>(&id, data) else {
            return Ok(Flow::Continue);
        };
        if self.wrong_session(&id, &target.session) {
            return Ok(Flow::Continue);
        }
        if let Some(held) = self.held_compact.take() {
            let message = format!("session {} has ended", self.sid);
            self.reply_error(
                &held.id,
                ErrorCode::Conflict,
                Some(ErrorReason::Ended),
                message,
            );
        }
        if self.turn.is_some() {
            self.end_turn(&End::Killed { wake: target.wake })?;
        } else if self.session.summary().state() != SessionState::Killed {
            self.change_state(SessionState::Killed)?;
        }
        self.reply(ResFrame::ok(id, None));
        Ok(Flow::Exit(ExitCode::SUCCESS))
    }

    fn on_update(&mut self, id: String, data: Value) -> Result<Flow, StoreError> {
        let Some(update) = self.decode::<SessionUpdate>(&id, data) else {
            return Ok(Flow::Continue);
        };
        if self.wrong_session(&id, &update.session) {
            return Ok(Flow::Continue);
        }
        self.session.append_meta(Meta {
            at: String::new(),
            title: update.title,
            compaction: update.compaction,
        })?;
        self.send_state();
        self.reply(ResFrame::ok(id, None));
        Ok(Flow::Continue)
    }

    fn on_attach(&mut self, id: String, data: Value) -> Flow {
        let Some(target) = self.decode::<SessionTarget>(&id, data) else {
            return Flow::Continue;
        };
        if !self.wrong_session(&id, &target.session) {
            let snapshot = report::snapshot(
                self.session.summary(),
                self.inflight(),
                self.pending_callbacks(),
            );
            self.reply_data(id, &snapshot);
        }
        Flow::Continue
    }

    fn on_shutdown(&mut self, id: String, data: Value) -> Result<Flow, StoreError> {
        let Some(shutdown) = self.decode::<Shutdown>(&id, data) else {
            return Ok(Flow::Continue);
        };
        match shutdown.reason {
            ShutdownReason::Interrupt if self.turn.is_some() => self.end_turn(&End::Interrupted)?,
            ShutdownReason::Interrupt | ShutdownReason::Idle | ShutdownReason::Stop => {
                self.stop_groups(true);
            }
        }
        self.reply(ResFrame::ok(id, None));
        Ok(Flow::Exit(ExitCode::SUCCESS))
    }

    /// Records `state` with the turn and totals of the last state record,
    /// reports it and announces it.
    fn change_state(&mut self, state: SessionState) -> Result<(), StoreError> {
        let summary = self.session.summary();
        let record = StateRecord {
            at: String::new(),
            state,
            turn: summary.turn(),
            reason: None,
            status: None,
            usage: None,
            totals: summary.totals(),
            compact: false,
            wake: true,
        };
        self.session.append_state(record)?;
        self.send_state();
        self.emit(&Event::SessionState(SessionStateChanged {
            state,
            reason: None,
        }));
        Ok(())
    }

    /// Closes a turn the transcript shows in progress as interrupted.
    fn close_open_turn(&mut self) -> Result<(), StoreError> {
        let summary = self.session.summary();
        if !summary.state().in_turn() {
            return Ok(());
        }
        let turn = summary.turn();
        self.finish_turn(
            turn,
            Usage::default(),
            None,
            &End::Stale,
            &EndRecord::WithoutUsage,
        )
    }

    /// Announces the end of turn `turn`, whose steps used `usage` and whose
    /// last stored assistant item stopped with `stop`: `turn.interrupted`
    /// for an interrupt or an end, then `turn.finished` and
    /// `session.state`. Unless `record` says to skip it, the end is first
    /// written as a state record and reported; a record with usage adds it
    /// to the session's totals.
    fn finish_turn(
        &mut self,
        turn: u64,
        usage: Usage,
        stop: Option<Stop>,
        end: &End,
        record: &EndRecord,
    ) -> Result<(), StoreError> {
        let (state, reason, status) = end.record();
        if !matches!(record, EndRecord::Skip) {
            let mut totals = self.session.summary().totals();
            let with_usage = matches!(record, EndRecord::WithUsage);
            if with_usage {
                totals.usage.add(&usage);
            }
            let usage = with_usage.then_some(usage);
            self.session.append_state(StateRecord {
                at: String::new(),
                state,
                turn,
                reason,
                status: Some(status),
                usage,
                totals,
                compact: false,
                wake: !matches!(end, End::Killed { wake: false }),
            })?;
            self.send_state();
            std::thread::sleep(turn_end_pause());
        }
        if matches!(end, End::Interrupted | End::Killed { .. }) {
            self.emit(&Event::TurnInterrupted(TurnInterrupted {
                agent_id: self.sid.clone(),
            }));
        }
        self.emit(&Event::TurnFinished(TurnFinished {
            agent_id: self.sid.clone(),
            turn,
            status,
            stop,
            error: end.error(),
            usage,
        }));
        self.emit(&Event::SessionState(SessionStateChanged { state, reason }));
        Ok(())
    }

    /// Starts a turn on a grant: the binding switch, the `running` record,
    /// then one user item per pending input and one for `direct`.
    fn start_turn(&mut self, mut direct: Option<Direct>) -> Result<(), StoreError> {
        if let Some(held) = self.held_compact.take() {
            self.reply_busy(&held.id);
        }
        let summary = self.session.summary();
        let number = summary.turn() + 1;
        let current = Binding {
            provider: summary.provider().clone(),
            model: summary.model().to_owned(),
            effort: summary.effort(),
        };
        let mut binding = current.clone();
        for queued in self.session.pending_inputs() {
            binding.apply_queued(queued);
        }
        if let Some(direct) = &mut direct {
            let provider = direct
                .provider
                .take()
                .map(|provider| self.session.provider_ref(provider))
                .transpose()?
                .flatten();
            binding.apply(provider.as_ref(), direct.model.as_deref(), direct.effort);
        }
        if binding != current {
            self.session.append_config(ConfigRecord {
                at: String::new(),
                provider: binding.provider,
                model: binding.model,
                effort: binding.effort,
            })?;
            self.send_state();
        }
        let totals = self.session.summary().totals();
        self.session.append_state(StateRecord {
            at: String::new(),
            state: SessionState::Running,
            turn: number,
            reason: None,
            status: None,
            usage: None,
            totals: Totals {
                turns: totals.turns.saturating_add(1),
                usage: totals.usage,
            },
            compact: false,
            wake: true,
        })?;
        self.turn = Some(Turn::new(number, self.limits.turn_max_s));
        self.settle();
        self.send_state();
        self.emit(&Event::SessionState(SessionStateChanged {
            state: SessionState::Running,
            reason: None,
        }));
        let pending: Vec<Queued> = self.session.pending_inputs().cloned().collect();
        let users = self.append_inputs(number, pending, direct)?;
        let cause = if !users.is_empty() && users.iter().all(|u| u.origin == Origin::Wake) {
            TurnCause::Wake
        } else {
            TurnCause::Input
        };
        let inputs = users.iter().map(|u| u.id).collect();
        self.run_turn(number, cause, inputs, users, None)
    }

    /// Continues a turn the transcript shows in progress on the binding on
    /// disk: a turn waiting for callback results goes on with a `running`
    /// record, and the init grant is used. Inputs its start took whose
    /// user items are not on disk become its user items. Its usage goes
    /// on from the steps stored before. A turn whose last item is its final
    /// answer ends completed without another step. With `binding_error`,
    /// its binding did not resolve and it fails.
    fn resume_turn(
        &mut self,
        open: OpenTurn,
        binding_error: Option<String>,
    ) -> Result<(), StoreError> {
        self.turn = Some(Turn {
            usage: open.usage,
            next_step: open.last_step + 1,
            stop: open.stop,
            ..Turn::new(open.turn, self.limits.turn_max_s)
        });
        if open.waiting {
            self.send_state();
            self.leave_waiting_input()?;
        } else {
            self.settle();
            self.send_state();
        }
        let pending: Vec<Queued> = self
            .session
            .pending_inputs()
            .filter(|q| open.taken.contains(&q.q))
            .cloned()
            .collect();
        let users = self.append_inputs(open.turn, pending, None)?;
        let mut inputs = open.inputs;
        inputs.extend(users.iter().map(|u| u.id));
        if open.answered {
            self.emit(&Event::TurnStarted(TurnStarted {
                agent_id: self.sid.clone(),
                turn: open.turn,
                cause: TurnCause::Resume,
                inputs,
            }));
            self.end_turn(&End::Completed)?;
            self.after_turn();
            return Ok(());
        }
        self.run_turn(open.turn, TurnCause::Resume, inputs, users, binding_error)
    }

    /// Announces turn `number` with its new user items and resolves the
    /// provider its steps run with; the main loop starts the steps. With
    /// `binding_error`, or a binding that cannot run, the turn fails
    /// instead.
    fn run_turn(
        &mut self,
        number: u64,
        cause: TurnCause,
        inputs: Vec<u64>,
        users: Vec<UserRecord>,
        binding_error: Option<String>,
    ) -> Result<(), StoreError> {
        self.emit(&Event::TurnStarted(TurnStarted {
            agent_id: self.sid.clone(),
            turn: number,
            cause,
            inputs,
        }));
        for user in users {
            self.emit_item(Item::User(user));
        }
        let binding = match binding_error {
            Some(message) => Err(message),
            None => self.resolve_binding(),
        };
        match binding {
            Ok(binding) => {
                self.bind(binding);
                Ok(())
            }
            Err(message) => self.end_turn(&End::failed(Reason::ProviderUnavailable, message)),
        }
    }

    /// Gives the turn its binding. A binding other than that of the last
    /// counted step makes the next projection an estimate of the whole
    /// request.
    fn bind(&mut self, binding: Resolved) {
        if self
            .counted
            .as_ref()
            .is_some_and(|key| *key != binding.key())
        {
            self.accounting.reset();
        }
        if let Some(turn) = &mut self.turn {
            turn.binding = Some(binding);
        }
    }

    /// Appends `pending` in `q` order, then `direct` with its origin and
    /// wake-up pair, each as a user item of turn `number`.
    fn append_inputs(
        &mut self,
        number: u64,
        pending: Vec<Queued>,
        direct: Option<Direct>,
    ) -> Result<Vec<UserRecord>, StoreError> {
        let mut items = Vec::new();
        for queued in pending {
            items.push(self.append(Item::User(UserRecord {
                at: String::new(),
                id: 0,
                turn: number,
                origin: queued.origin,
                content: queued.content,
                q: vec![queued.q],
                child: queued.child,
                child_turn: queued.child_turn,
            }))?);
        }
        if let Some(direct) = direct {
            let item =
                self.session
                    .append_input(number, direct.origin, direct.parts, direct.wake)?;
            self.remember(item.clone());
            items.push(item);
            self.send_state();
        }
        Ok(items
            .into_iter()
            .filter_map(|item| match item {
                Item::User(user) => Some(user),
                _ => None,
            })
            .collect())
    }

    /// The provider the turn runs with, or why it cannot run: a profile
    /// that did not resolve, an inline binding whose credentials entry is
    /// gone, a model that fails the binding checks with the turn's effort,
    /// or a dialect this build has no codec for.
    fn resolve_binding(&self) -> Result<Resolved, String> {
        let summary = self.session.summary();
        let credentials;
        let provider = match summary.provider() {
            ProviderRef::Profile(name) => match self.profiles.get(name) {
                Some(resolved) => &resolved.provider,
                None => {
                    return Err(self
                        .provider_error
                        .clone()
                        .unwrap_or_else(|| format!("profile {name} did not resolve")));
                }
            },
            ProviderRef::Inline(inline) => {
                credentials = self.session.credentials();
                match credentials
                    .as_ref()
                    .ok()
                    .and_then(Option::as_ref)
                    .and_then(|entries| entries.get(&inline.cred))
                {
                    Some(provider) => provider,
                    None => {
                        return Err(format!(
                            "the session's credentials have no entry {}",
                            inline.cred
                        ));
                    }
                }
            }
        };
        check_binding(provider.into(), summary.model(), summary.effort())
            .map_err(|e| e.to_string())?;
        Ok(Resolved {
            name: summary.provider().name().to_owned(),
            cred: summary.provider().cred(),
            provider: provider.clone(),
            model: summary.model().to_owned(),
            effort: summary.effort(),
        })
    }

    /// Stops the turn's attempt, gives the step's remaining tool calls
    /// their results, stops the tool groups and records how the turn ended.
    fn end_turn(&mut self, end: &End) -> Result<(), StoreError> {
        let Some(turn) = &mut self.turn else {
            return Ok(());
        };
        turn.abandon();
        turn.compaction = None;
        self.close_calls(end)?;
        let Some(turn) = &mut self.turn else {
            return Ok(());
        };
        turn.step = None;
        let (number, usage, stop) = (turn.number, turn.usage, turn.stop);
        self.stop_groups(true);
        self.finish_turn(number, usage, stop, end, &EndRecord::WithUsage)?;
        self.turn = None;
        Ok(())
    }

    /// After a turn, pending inputs ask for a slot.
    fn after_turn(&mut self) {
        if self.has_pending() {
            self.request_slot(SlotCause::Input);
        }
    }

    /// A store operation failed. The request it served, if any, is answered
    /// with the error. When the session's writer has stopped, the worker
    /// writes nothing more: a turn whose `running` record is on disk is
    /// reported failed for storage, and the worker exits. Otherwise it goes
    /// on.
    fn store_failed(&mut self, err: &StoreError, request: Option<String>) -> Flow {
        if let Some(id) = request {
            self.reply(ResFrame::err(id, store_error(err)));
        }
        if !self.session.is_stopped() {
            log::warn(format_args!("session {}: {err}", self.sid));
            self.lapse();
            return Flow::Continue;
        }
        self.settle();
        log::error(format_args!("session {}: {err}", self.sid));
        self.stop_groups(true);
        let pending = self.pending_callbacks().len();
        let mut state = report::state(self.session.summary(), self.grants, self.context, pending);
        if let Some(mut turn) = self.turn.take() {
            turn.abandon();
            let end = End::failed(Reason::Storage, err.to_string());
            let _ = self.finish_turn(turn.number, turn.usage, turn.stop, &end, &EndRecord::Skip);
            state.state = SessionState::Failed;
            state.reason = Some(Reason::Storage);
        }
        self.emit_internal(&state);
        Flow::Exit(ExitCode::SUCCESS)
    }

    fn stop_groups(&mut self, report: bool) {
        for (id, status) in self.groups.terminate_all(GROUP_GRACE) {
            if let Err(e) = status {
                log::warn(format_args!("session {}: tool group {id}: {e}", self.sid));
            }
            if report {
                self.emit_internal(&ToolPgid {
                    pgid: id,
                    running: false,
                });
            }
        }
    }

    fn request_slot(&mut self, cause: SlotCause) {
        if self.slot_request.is_some() {
            return;
        }
        self.requests += 1;
        let id = format!("k{}", self.requests);
        match internal::request(id.clone(), &Slot { cause }) {
            Ok(frame) => {
                self.out.send(&Frame::Req(frame));
                self.slot_request = Some(id);
            }
            Err(e) => log::error(format_args!("session {}: {e}", self.sid)),
        }
    }

    /// A grant the request carried lapses: the new count is reported.
    fn lapsed(&mut self, grant: bool) -> Flow {
        if grant {
            self.lapse();
        }
        Flow::Continue
    }

    fn has_pending(&self) -> bool {
        self.session.pending_inputs().next().is_some()
    }

    fn client_inputs_pending(&self) -> usize {
        self.session
            .summary()
            .pending()
            .iter()
            .filter(|p| p.origin == Origin::Client)
            .count()
    }

    fn send_state(&mut self) {
        let pending = self.pending_callbacks().len();
        let state = report::state(self.session.summary(), self.grants, self.context, pending);
        self.emit_internal(&state);
    }

    fn emit(&mut self, event: &Event) {
        match EventFrame::new(self.sid.as_str(), 0, event) {
            Ok(frame) => self.out.send(&Frame::Event(frame)),
            Err(e) => log::error(format_args!("session {}: {e}", self.sid)),
        }
    }

    fn emit_internal<P: Payload>(&mut self, payload: &P) {
        match internal::event(self.sid.as_str(), payload) {
            Ok(frame) => self.out.send(&Frame::Event(frame)),
            Err(e) => log::error(format_args!("session {}: {e}", self.sid)),
        }
    }

    fn reply(&mut self, res: ResFrame) {
        self.out.send(&Frame::Res(res));
    }

    fn reply_data(&mut self, id: String, data: &impl Serialize) {
        let res = match serde_json::to_value(data) {
            Ok(data) => ResFrame::ok(id, Some(data)),
            Err(e) => ResFrame::err(id, error(ErrorCode::Internal, None, e.to_string())),
        };
        self.reply(res);
    }

    fn reply_error(
        &mut self,
        id: &str,
        code: ErrorCode,
        reason: Option<ErrorReason>,
        message: impl Into<String>,
    ) {
        self.reply(ResFrame::err(id, error(code, reason, message)));
    }

    fn decode<T: DeserializeOwned>(&mut self, id: &str, data: Value) -> Option<T> {
        match protocol::decode_data(data) {
            Ok(value) => Some(value),
            Err(e) => {
                self.reply_error(id, ErrorCode::Invalid, None, e.to_string());
                None
            }
        }
    }

    /// Answers `not_found` for a request about another session.
    fn wrong_session(&mut self, id: &str, session: &str) -> bool {
        if session == self.sid {
            return false;
        }
        let message = format!("no session {session} in this worker");
        self.reply_error(id, ErrorCode::NotFound, None, message);
        true
    }
}
