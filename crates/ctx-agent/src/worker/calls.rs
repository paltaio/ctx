//! The tool calls of a step, run in call order, one at a time, whatever an
//! earlier call returned. Read, write and edit run on the main thread, one
//! call per main-loop pass. A shell call runs in a process group of its
//! own while the main loop serves its queue; a thread reads its output
//! into that queue. A callback call stays running until a client answers
//! or its timeout passes, an agent call until the supervisor answers.

use std::collections::VecDeque;
use std::io;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use super::agent::AgentWait;
use super::callback::{Callback, INTERRUPTED};
use super::link::Msg;
use super::turn::End;
use super::{Flow, GROUP_GRACE, Worker};
use crate::history::call_args;
use crate::internal::ToolPgid;
use crate::log;
use crate::protocol::{Event, InflightTool, Reason, ToolFinished, ToolOutput, ToolStarted};
use crate::provider::cut;
use crate::store::{
    InputPart, Instruction, Item, Source, StoreError, StoredPart, Told, ToolResultRecord,
    Visibility,
};
use crate::tools::group::LeaderExit;
use crate::tools::{
    self, Call, Capture, Detection, LOOP_NOTE, LiveTail, Outcome, ShellArgs, Status, call_key,
    result_text, spawn_reader,
};

/// How often a running shell's leader is checked for its exit.
const LEADER_POLL: Duration = Duration::from_millis(20);
/// How long output is still read after the leader exited.
const DRAIN: Duration = Duration::from_secs(2);
/// `tool.finished` carries at most this much of the result.
const FINISHED_BYTES: usize = 64 << 10;

/// A tool call of the step's assistant item.
#[derive(Debug, Clone)]
pub(super) struct PendingCall {
    pub(super) call_id: String,
    pub(super) name: String,
    /// The argument text as received.
    pub(super) args: String,
}

/// The calls of a step whose assistant item is stored.
#[derive(Debug)]
pub(super) struct Calls {
    turn: u64,
    step: u64,
    /// The calls not started yet.
    list: VecDeque<PendingCall>,
    /// The calls started so far.
    started: usize,
    synced: bool,
    /// When the last of them started.
    began: Instant,
    /// Length cut a call: the note follows the last result.
    cut_call: bool,
    shell: Option<Box<Shell>>,
    pub(super) callback: Option<Box<Callback>>,
    pub(super) agent: Option<Box<AgentWait>>,
}

impl Calls {
    pub(super) fn new(turn: u64, step: u64, calls: Vec<PendingCall>, cut_call: bool) -> Self {
        Self {
            turn,
            step,
            list: calls.into(),
            started: 0,
            synced: false,
            began: Instant::now(),
            cut_call,
            shell: None,
            callback: None,
            agent: None,
        }
    }

    /// The next call can start: none runs.
    pub(super) fn ready(&self) -> bool {
        self.shell.is_none() && self.callback.is_none() && self.agent.is_none()
    }

    /// The nearest time the running call needs the main loop; an agent
    /// call needs it only when its answer arrives.
    pub(super) fn deadline(&self) -> Option<Instant> {
        self.shell
            .as_ref()
            .map(|shell| shell.deadline())
            .or_else(|| self.callback.as_ref().map(|callback| callback.timeout_at))
    }

    /// The running call, as the attach snapshot lists it.
    pub(super) fn inflight(&self) -> Vec<InflightTool> {
        let shell = self.shell.iter().map(|shell| InflightTool {
            call_id: shell.call.call_id.clone(),
            tool: shell.call.name.clone(),
            args: call_args(&shell.call.args),
            output_tail: shell.live.sent_tail().to_owned(),
        });
        let callback = self.callback.iter().map(|callback| InflightTool {
            call_id: callback.call.call_id.clone(),
            tool: callback.call.name.clone(),
            args: callback.args.clone(),
            output_tail: String::new(),
        });
        let agent = self.agent.iter().map(|wait| InflightTool {
            call_id: wait.call.call_id.clone(),
            tool: wait.call.name.clone(),
            args: call_args(&wait.call.args),
            output_tail: String::new(),
        });
        shell.chain(callback).chain(agent).collect()
    }
}

/// A running shell call.
#[derive(Debug)]
struct Shell {
    call: PendingCall,
    /// The tag of its output in the queue.
    seq: u64,
    pgid: u32,
    timeout_s: u32,
    stop: Arc<AtomicBool>,
    capture: Capture,
    live: LiveTail,
    leader: Leader,
    eof: bool,
}

/// Where a running shell's leader is.
#[derive(Debug, Clone, Copy)]
enum Leader {
    /// Checked for its exit at `next_poll`, killed at `timeout_at`.
    Running {
        timeout_at: Instant,
        next_poll: Instant,
    },
    /// Exited on its own; output is read until `drain_until`.
    Exited {
        exit: LeaderExit,
        drain_until: Instant,
    },
    /// Killed at the call's timeout; output is read until `drain_until`.
    TimedOut { drain_until: Instant },
}

impl Leader {
    /// When reading stops, once the leader is gone.
    fn drain_until(self) -> Option<Instant> {
        match self {
            Self::Running { .. } => None,
            Self::Exited { drain_until, .. } | Self::TimedOut { drain_until } => Some(drain_until),
        }
    }
}

impl Shell {
    fn deadline(&self) -> Instant {
        let at = match self.leader {
            Leader::Running {
                timeout_at,
                next_poll,
            } => timeout_at.min(next_poll),
            Leader::Exited { drain_until, .. } | Leader::TimedOut { drain_until } => drain_until,
        };
        self.live.due_at().map_or(at, |due| due.min(at))
    }
}

/// The result of a call that never started when the turn ended.
fn not_run(end: &End) -> &'static str {
    match end {
        End::Timeout { .. } => "[not run: the turn timed out]",
        End::Failed {
            kind: Reason::LoopDetected,
            ..
        } => "[not run: the turn ended after a repeated tool call]",
        _ => "[not run: the turn was interrupted]",
    }
}

/// `note` added to the last text part of `parts`, or as a text part of its
/// own when there is none.
fn add_note(parts: &mut Vec<InputPart>, note: &str) {
    let last = parts.iter_mut().rev().find_map(|part| match part {
        InputPart::Text(text) => Some(text),
        _ => None,
    });
    match last {
        Some(text) => text.push_str(note),
        None => parts.push(InputPart::Text(note.to_owned())),
    }
}

impl Worker {
    pub(super) fn calls(&self) -> Option<&Calls> {
        self.turn.as_ref()?.step.as_ref()?.calls.as_deref()
    }

    pub(super) fn calls_mut(&mut self) -> Option<&mut Calls> {
        self.turn.as_mut()?.step.as_mut()?.calls.as_deref_mut()
    }

    fn shell_mut(&mut self) -> Option<&mut Shell> {
        self.calls_mut()?.shell.as_deref_mut()
    }

    /// Starts the step's next call. A file call runs to its result in this
    /// pass; a shell call or a callback call is started and left running.
    pub(super) fn run_next_call(&mut self) -> Result<(), StoreError> {
        let Some(turn) = &mut self.turn else {
            return Ok(());
        };
        let Some(calls) = turn.step.as_mut().and_then(|step| step.calls.as_mut()) else {
            return Ok(());
        };
        let Some(call) = calls.list.front() else {
            return self.calls_done();
        };
        let callbacks = &self.session.summary().header().tools;
        let prepared = tools::prepare(&call.name, &call.args, &self.tools, callbacks);
        let effect = match &prepared {
            Err(_) | Ok(Call::File(tools::FileCall::Read(_))) => false,
            Ok(_) => true,
        };
        if effect && !calls.synced {
            self.session.sync_before_effect(&call.name)?;
            calls.synced = true;
        }
        // The stdin reader can receive a cancellation while sync blocks.
        if self.cancel.load(Ordering::SeqCst) > 0 || Instant::now() >= turn.deadline {
            return Ok(());
        }
        let call = calls
            .list
            .pop_front()
            .expect("the pending call is still at the front");
        calls.started += 1;
        calls.began = Instant::now();
        let (turn, step, number) = (calls.turn, calls.step, calls.started);
        self.emit(&Event::ToolStarted(ToolStarted {
            agent_id: self.sid.clone(),
            call_id: call.call_id.clone(),
            tool: call.name.clone(),
            args: call_args(&call.args),
        }));
        match prepared {
            Err(text) => self.finish_call(&call, Outcome::error(text), None, true),
            Ok(Call::File(file)) => {
                let cwd = self.session.summary().header().cwd.clone();
                let outcome = tools::run_file_call(
                    &file,
                    &cwd,
                    &mut self.ledger,
                    self.session.summary().next_item_id(),
                );
                self.finish_call(&call, outcome, None, true)
            }
            Ok(Call::Shell(args)) => {
                self.start_shell(call, &args, Capture::new(turn, step, number))
            }
            Ok(Call::Callback { args, timeout_s }) => self.start_callback(call, args, timeout_s),
            Ok(Call::Agent(agent)) => self.start_agent(call, agent),
        }
    }

    /// Starts shell call `call`, its output going to `capture`.
    fn start_shell(
        &mut self,
        call: PendingCall,
        args: &ShellArgs,
        capture: Capture,
    ) -> Result<(), StoreError> {
        let cannot = |e: io::Error| Outcome::error(format!("cannot run /bin/sh: {e}"));
        let (reader, writer) = match io::pipe() {
            Ok(pipe) => pipe,
            Err(e) => return self.finish_call(&call, cannot(e), None, true),
        };
        self.shell_seq += 1;
        let seq = self.shell_seq;
        let reader_stop = Arc::new(AtomicBool::new(false));
        let tx = self.tx.clone();
        let stack = usize::try_from(self.limits.thread_stack_bytes).unwrap_or(usize::MAX);
        let backlog = self.backlog.clone();
        if let Err(e) = spawn_reader(
            reader,
            Arc::clone(&reader_stop),
            backlog,
            stack,
            move |data| tx.send(Msg::Tool { call: seq, data }).is_ok(),
        ) {
            return self.finish_call(&call, cannot(e), None, true);
        }
        let cwd = self.session.summary().header().cwd.clone();
        let started = writer.try_clone().and_then(|stderr| {
            let mut command = Command::new("/bin/sh");
            command
                .arg("-c")
                .arg(&args.command)
                .current_dir(cwd)
                .stdin(Stdio::null())
                .stdout(writer)
                .stderr(stderr)
                .env("PAGER", "cat")
                .env("GIT_PAGER", "cat")
                .env("TERM", "dumb")
                .env("NO_COLOR", "1")
                .env("CTX_AGENT_SESSION", &self.sid)
                .env_remove("CTX_AGENT_LISTEN")
                .env_remove("CTX_AGENT_CONFIG");
            if let Some(addr) = self.listener {
                command.env("CTX_AGENT_LISTEN", addr.to_string());
                if let Some(config) = &self.config_path {
                    command.env("CTX_AGENT_CONFIG", config);
                }
            }
            for (var, value) in [("GIT_EDITOR", "true"), ("GIT_TERMINAL_PROMPT", "0")] {
                if std::env::var_os(var).is_none() {
                    command.env(var, value);
                }
            }
            self.groups.start(&mut command)
        });
        let pgid = match started {
            Ok(pgid) => pgid,
            Err(e) => {
                reader_stop.store(true, Ordering::SeqCst);
                return self.finish_call(&call, cannot(e), None, true);
            }
        };
        self.emit_internal(&ToolPgid {
            pgid,
            running: true,
        });
        let now = Instant::now();
        let shell = Shell {
            call,
            seq,
            pgid,
            timeout_s: args.timeout_s,
            stop: reader_stop,
            capture,
            live: LiveTail::default(),
            leader: Leader::Running {
                timeout_at: now + Duration::from_secs(args.timeout_s.into()),
                next_poll: now + LEADER_POLL,
            },
            eof: false,
        };
        if let Some(calls) = self.calls_mut() {
            calls.shell = Some(Box::new(shell));
        }
        Ok(())
    }

    /// Output of shell call `call`, or its end of file. Output of a call
    /// that has ended is dropped.
    pub(super) fn on_tool(&mut self, call: u64, data: Option<Vec<u8>>) -> Flow {
        if let Some(bytes) = &data {
            self.backlog.taken(bytes.len());
        }
        let spill = &mut self.spill;
        let Some(shell) = self
            .turn
            .as_mut()
            .and_then(|t| t.step.as_mut())
            .and_then(|s| s.calls.as_deref_mut())
            .and_then(|c| c.shell.as_deref_mut())
            .filter(|shell| shell.seq == call)
        else {
            return Flow::Continue;
        };
        match data {
            Some(bytes) => {
                shell.capture.add(&bytes, spill);
                shell.live.add(&bytes);
            }
            None => shell.eof = true,
        }
        match self.shell_progress() {
            Ok(()) => Flow::Continue,
            Err(e) => self.store_failed(&e, None),
        }
    }

    /// What the running shell needs now: the kill at its timeout, the
    /// check for its leader's exit, its end once the leader is gone and
    /// the output is drained, or a `tool.output` event.
    pub(super) fn shell_progress(&mut self) -> Result<(), StoreError> {
        let now = Instant::now();
        let Some(shell) = self.shell_mut() else {
            return Ok(());
        };
        let pgid = shell.pgid;
        if let Leader::Running {
            timeout_at,
            next_poll,
        } = shell.leader
        {
            if now >= timeout_at {
                if let Some(group) = self.groups.get_mut(pgid) {
                    group.kill(GROUP_GRACE);
                }
                if let Some(shell) = self.shell_mut() {
                    shell.leader = Leader::TimedOut {
                        drain_until: Instant::now() + DRAIN,
                    };
                }
            } else if now >= next_poll {
                let exit = match self.groups.get_mut(pgid).map(|g| g.leader_exit()) {
                    Some(Ok(exit)) => exit,
                    Some(Err(e)) => {
                        log::warn(format_args!("session {}: tool group {pgid}: {e}", self.sid));
                        None
                    }
                    None => None,
                };
                if let Some(shell) = self.shell_mut() {
                    shell.leader = match exit {
                        Some(exit) => Leader::Exited {
                            exit,
                            drain_until: now + DRAIN,
                        },
                        None => Leader::Running {
                            timeout_at,
                            next_poll: now + LEADER_POLL,
                        },
                    };
                }
            }
        }
        let Some(shell) = self.shell_mut() else {
            return Ok(());
        };
        if let Some(at) = shell.leader.drain_until()
            && (shell.eof || Instant::now() >= at)
        {
            return self.finish_shell(None);
        }
        if let Some(chunk) = shell.live.take(Instant::now(), false) {
            let call_id = shell.call.call_id.clone();
            self.emit(&Event::ToolOutput(ToolOutput { call_id, chunk }));
        }
        Ok(())
    }

    /// Ends the running shell call: stops its reader, releases its group
    /// and records its result. With `end`, the turn is ending: the group is
    /// killed first and its output is not drained.
    fn finish_shell(&mut self, end: Option<&End>) -> Result<(), StoreError> {
        let Some(mut shell) = self.calls_mut().and_then(|c| c.shell.take()) else {
            return Ok(());
        };
        let pgid = shell.pgid;
        if end.is_some()
            && let Some(group) = self.groups.get_mut(pgid)
        {
            group.kill(GROUP_GRACE);
        }
        shell.stop.store(true, Ordering::SeqCst);
        if let Some(Err(e)) = self.groups.release(pgid) {
            log::warn(format_args!("session {}: tool group {pgid}: {e}", self.sid));
        }
        self.emit_internal(&ToolPgid {
            pgid,
            running: false,
        });
        if let Some(chunk) = shell.live.take(Instant::now(), true) {
            let call_id = shell.call.call_id.clone();
            self.emit(&Event::ToolOutput(ToolOutput { call_id, chunk }));
        }
        let status = match (end, shell.leader) {
            (Some(End::Timeout { .. }), _) => Status::TurnTimedOut,
            (None, Leader::TimedOut { .. }) => Status::TimedOut(shell.timeout_s),
            (None, Leader::Exited { exit, .. }) => match exit {
                LeaderExit::Code(code) => Status::Exit(code),
                LeaderExit::Signal(signal) => Status::Signal(signal),
            },
            (Some(_), _) | (None, Leader::Running { .. }) => Status::Interrupted,
        };
        let (output, spill) = shell.capture.render(&self.spill);
        let held_open = end.is_none() && !shell.eof;
        let outcome = Outcome {
            skill: None,
            ok: status.ok(),
            text: result_text(output, held_open, status),
        };
        self.finish_call(&shell.call, outcome, spill, end.is_none())
    }

    /// Records a call's result: the `tool_result` append, `tool.finished`
    /// and `item.added`. `counted`: loop detection counts the call, and
    /// the step ends after its last call.
    pub(super) fn finish_call(
        &mut self,
        call: &PendingCall,
        outcome: Outcome,
        spill: Option<String>,
        counted: bool,
    ) -> Result<(), StoreError> {
        let parts = vec![InputPart::Text(outcome.text)];
        let mut told = Told::default();
        if let Some((path, fingerprint, windows)) = outcome.skill {
            told.admit(
                &path,
                Instruction {
                    skill_read: None,
                    source: Source::Skill(self.session.summary().next_item_id()),
                    state: Visibility::Present(fingerprint),
                    windows,
                },
            );
        }
        self.finish_parts(call, outcome.ok, parts, spill, counted, told)
    }

    /// [`Worker::finish_call`] for a result of any number of parts.
    /// `tool.finished` carries its text parts joined. A running callback
    /// call leaves `pending` when its result is appended.
    pub(super) fn finish_parts(
        &mut self,
        call: &PendingCall,
        ok: bool,
        mut parts: Vec<InputPart>,
        spill: Option<String>,
        counted: bool,
        told: Told,
    ) -> Result<(), StoreError> {
        let ran = self.calls().map_or(Duration::ZERO, |c| c.began.elapsed());
        let Some(turn) = self.turn.as_mut() else {
            return Ok(());
        };
        let detection = if counted {
            let key = call_key(&call.name, &call.args, &parts, spill.as_deref());
            turn.loops.push(key, ran)
        } else {
            Detection::None
        };
        let number = turn.number;
        if detection == Detection::First {
            add_note(&mut parts, LOOP_NOTE);
        }
        let text: String = parts
            .iter()
            .filter_map(|part| match part {
                InputPart::Text(text) => Some(text.as_str()),
                _ => None,
            })
            .collect();
        let shown = cut(&text, FINISHED_BYTES).to_owned();
        let (result, error) = if ok {
            (Some(shown), None)
        } else {
            (None, Some(shown))
        };
        let record = ToolResultRecord {
            told,
            at: String::new(),
            id: 0,
            turn: number,
            call_id: call.call_id.clone(),
            name: call.name.clone(),
            ok,
            content: Vec::new(),
            spill,
        };
        let item = self.session.append_tool_result(record, parts)?;
        if let Some(calls) = self.calls_mut() {
            calls.callback = None;
        }
        self.remember(item.clone());
        self.send_state();
        self.emit(&Event::ToolFinished(ToolFinished {
            call_id: call.call_id.clone(),
            ok,
            result,
            error,
        }));
        self.emit_item(item);
        if detection == Detection::Second {
            return self.end_with(&End::failed(
                Reason::LoopDetected,
                "the same tool calls repeated after a loop warning",
            ));
        }
        if counted
            && self
                .calls_mut()
                .is_some_and(|c| c.list.is_empty() && c.ready())
        {
            return self.calls_done();
        }
        Ok(())
    }

    /// Every call of the step has its result: the step ends, and the note
    /// for a call Length cut follows.
    fn calls_done(&mut self) -> Result<(), StoreError> {
        let Some(turn) = self.turn.as_mut() else {
            return Ok(());
        };
        let cut_call = turn
            .step
            .take()
            .and_then(|step| step.calls)
            .is_some_and(|calls| calls.cut_call);
        let number = turn.number;
        if cut_call {
            self.note_cut_call(number)?;
        }
        Ok(())
    }

    /// The turn is ending while calls of its step remain: the running
    /// shell is killed and gets its result, a running callback call gets
    /// one saying it was interrupted, a running agent call one saying it
    /// may have taken effect, and every call not started gets one saying
    /// it did not run.
    pub(super) fn close_calls(&mut self, end: &End) -> Result<(), StoreError> {
        self.finish_shell(Some(end))?;
        self.resolve_callback(false, vec![InputPart::Text(INTERRUPTED.to_owned())], false)?;
        self.close_agent()?;
        let Some(calls) = self.calls_mut() else {
            return Ok(());
        };
        let rest = std::mem::take(&mut calls.list);
        let text = not_run(end);
        let Some(number) = self.turn.as_ref().map(|t| t.number) else {
            return Ok(());
        };
        for call in rest {
            let item = self.append(Item::ToolResult(ToolResultRecord {
                told: Told::default(),
                at: String::new(),
                id: 0,
                turn: number,
                call_id: call.call_id,
                name: call.name,
                ok: false,
                content: vec![StoredPart::Text {
                    text: text.to_owned(),
                }],
                spill: None,
            }))?;
            self.emit_item(item);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calls_that_never_ran_say_why() {
        assert_eq!(
            not_run(&End::Interrupted),
            "[not run: the turn was interrupted]"
        );
        assert_eq!(
            not_run(&End::Killed { wake: false }),
            "[not run: the turn was interrupted]"
        );
        assert_eq!(
            not_run(&End::Timeout {
                limit_s: 1,
                cause: None
            }),
            "[not run: the turn timed out]"
        );
        assert_eq!(
            not_run(&End::failed(Reason::LoopDetected, "x")),
            "[not run: the turn ended after a repeated tool call]"
        );
    }
}
