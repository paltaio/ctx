//! A turn's steps. Each step sends the conversation to the provider on an
//! attempt thread, streams what arrives to clients, sends the step again
//! after a retryable failure, stores the output and runs its tool calls.
//!
//! Everything here runs on the worker's main thread, between frames taken
//! off its queue; nothing blocks on a provider socket.

use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use super::calls::{Calls, PendingCall};
use super::link::Msg;
use super::turn::End;
use super::{Flow, Worker};
use crate::history::{self, Attachments};
use crate::prompt;
use crate::protocol::{
    AgentReasoning, AgentText, ContextUsageReport, Dialect, Effort, Event, Inflight,
    InlineProvider, ItemAdded, Log, LogLevel, Origin, ProviderRetrying, RateLimitAction,
    RateLimited, Reason, RetryReason, Thinking, Usage, UsageReport,
};
use crate::provider::http::{self, Attempt, AttemptEvent};
use crate::provider::{
    CapabilitySet, Codec, Emit, Estimate, Failure, FailureKind, RequestInput, Response, StepOutput,
    StepStop, anthropic, chat, random_draw, request_fields, retry_delay,
};
use crate::store::{AssistantRecord, Item, NeutralPart, StoreError, StoredPart, UserRecord};

/// An attempt that receives nothing for this long fails.
const IDLE: Duration = Duration::from_mins(1);
/// `inflight.text` and `inflight.reasoning` keep this many bytes at most.
const INFLIGHT_BYTES: usize = 64 << 10;
/// Why a responses binding cannot run a turn in this build.
const NO_CODEC: &str = "the responses dialect is not available in this build";
/// Sent to the model after a Length stop cut one of its tool calls.
const CUT_CALL_NOTE: &str =
    "[your last tool call was cut off by the output limit; make smaller calls]";

/// The provider a turn runs with.
#[derive(Debug, Clone)]
pub(super) struct Resolved {
    /// The profile name, or `inline`.
    pub(super) name: String,
    pub(super) provider: InlineProvider,
    pub(super) model: String,
    pub(super) effort: Option<Effort>,
}

/// One assistant response of a turn and every attempt to get it.
#[derive(Debug)]
pub(super) struct Step {
    number: u64,
    /// When the first attempt started.
    started: Instant,
    /// The number of the last attempt sent.
    attempt: u32,
    /// Attempts sent that count toward `retry.max_attempts`.
    counted: u32,
    /// Retries made after retryable failures.
    retries: u32,
    /// Thinking modes the step was sent again with.
    thinking_tried: Vec<Thinking>,
    phase: Phase,
    /// The tool calls of the stored item, once it is stored.
    pub(super) calls: Option<Box<Calls>>,
}

#[derive(Debug)]
enum Phase {
    Live(Box<Live>),
    /// The next attempt goes out at `until`.
    Waiting {
        until: Instant,
    },
    /// Between an attempt's outcome and what follows it.
    Settling,
}

#[derive(Debug)]
struct Live {
    id: u64,
    attempt: Attempt,
    response: Response,
    last_byte: Instant,
    /// A text or reasoning frame went out for this attempt.
    emitted: bool,
    request_bytes: u64,
}

impl Step {
    fn new(number: u64) -> Self {
        Self {
            number,
            started: Instant::now(),
            attempt: 0,
            counted: 0,
            retries: 0,
            thinking_tried: Vec::new(),
            phase: Phase::Settling,
            calls: None,
        }
    }

    /// Shuts the running attempt's socket down.
    pub(super) fn abandon(&mut self) {
        if let Phase::Live(live) = std::mem::replace(&mut self.phase, Phase::Settling) {
            live.attempt.abandon();
        }
    }

    fn deadline(&self) -> Option<Instant> {
        match &self.phase {
            Phase::Live(live) => Some(live.last_byte + IDLE),
            Phase::Waiting { until } => Some(*until),
            Phase::Settling => None,
        }
    }
}

/// The last `INFLIGHT_BYTES` of `text`, cut forward to a character
/// boundary, and the number of bytes left out.
fn tail(text: String) -> (String, u64) {
    if text.len() <= INFLIGHT_BYTES {
        return (text, 0);
    }
    let mut start = text.len() - INFLIGHT_BYTES;
    while !text.is_char_boundary(start) {
        start += 1;
    }
    (text[start..].to_owned(), start as u64)
}

/// Usage estimated from the request and output sizes, for a stream that
/// reported none.
fn estimated_usage(request_bytes: u64, output: &StepOutput) -> Usage {
    let mut input = Estimate::default();
    input.bytes(request_bytes);
    let mut out = Estimate::default();
    out.json(&output.native.json);
    Usage {
        input_tokens: input.tokens(),
        output_tokens: out.tokens(),
        ..Usage::default()
    }
}

enum Due {
    Timeout,
    Idle { emitted: bool },
    Send,
}

impl Worker {
    /// Work the main loop does between frames: provider events held back
    /// while a cancel waited in the queue, then the next step of the turn
    /// or the next tool call of its step. Nothing moves while a cancel is
    /// on its way.
    pub(super) fn advance(&mut self) -> Flow {
        if self.cancel.load(Ordering::SeqCst) > 0 {
            return Flow::Continue;
        }
        while let Some((id, event)) = self.deferred.pop_front() {
            if let Err(e) = self.provider_event(id, event) {
                return self.store_failed(&e, None);
            }
        }
        let done = match self.turn.as_ref().map(|turn| turn.step.as_ref()) {
            Some(None) => self.start_step(),
            Some(Some(step)) if step.calls.as_ref().is_some_and(|c| c.ready()) => {
                self.run_next_call()
            }
            _ => Ok(()),
        };
        match done {
            Ok(()) => Flow::Continue,
            Err(e) => self.store_failed(&e, None),
        }
    }

    /// The nearest time something is due: the turn's end, the running
    /// attempt's idle limit, the next attempt, what a running shell call
    /// needs, or now when a step or a tool call can start.
    pub(super) fn next_deadline(&self) -> Option<Instant> {
        let turn = self.turn.as_ref()?;
        let Some(step) = turn.step.as_ref() else {
            return Some(self.now_unless_cancelled(turn.deadline));
        };
        if let Some(calls) = &step.calls {
            return Some(match calls.deadline() {
                Some(at) => at.min(turn.deadline),
                None => self.now_unless_cancelled(turn.deadline),
            });
        }
        let at = step.deadline();
        Some(at.map_or(turn.deadline, |at| at.min(turn.deadline)))
    }

    /// Now, for work that can start at once; while a cancel is on its way
    /// nothing starts, and `otherwise` is the deadline.
    fn now_unless_cancelled(&self, otherwise: Instant) -> Instant {
        if self.cancel.load(Ordering::SeqCst) > 0 {
            otherwise
        } else {
            Instant::now()
        }
    }

    /// Runs what [`Worker::next_deadline`] said is due.
    pub(super) fn on_deadline(&mut self) -> Flow {
        if self.cancel.load(Ordering::SeqCst) > 0 {
            return Flow::Continue;
        }
        let now = Instant::now();
        let Some(turn) = &self.turn else {
            return Flow::Continue;
        };
        let due = if now >= turn.deadline {
            Some(Due::Timeout)
        } else {
            match turn.step.as_ref().map(|step| &step.phase) {
                Some(Phase::Live(live)) if now >= live.last_byte + IDLE => Some(Due::Idle {
                    emitted: live.emitted,
                }),
                Some(Phase::Waiting { until }) if now >= *until => Some(Due::Send),
                _ => None,
            }
        };
        let done = match due {
            None => self.shell_progress(),
            Some(Due::Timeout) => {
                let limit_s = self.limits.turn_max_s;
                self.end_with(&End::Timeout { limit_s })
            }
            Some(Due::Idle { emitted }) => {
                self.take_live();
                self.step_failed(&Failure::idle(IDLE), emitted)
            }
            Some(Due::Send) => self.send_attempt(true),
        };
        match done {
            Ok(()) => Flow::Continue,
            Err(e) => self.store_failed(&e, None),
        }
    }

    /// An event of attempt `id`. While a cancel waits in the queue it is
    /// held back, so the cancel is served first.
    pub(super) fn on_provider(&mut self, id: u64, event: AttemptEvent) -> Flow {
        if self.cancel.load(Ordering::SeqCst) > 0 {
            self.deferred.push_back((id, event));
            return Flow::Continue;
        }
        match self.provider_event(id, event) {
            Ok(()) => Flow::Continue,
            Err(e) => self.store_failed(&e, None),
        }
    }

    /// The step in progress, as an attach snapshot shows it.
    pub(super) fn inflight(&self) -> Option<Inflight> {
        let step = self.turn.as_ref()?.step.as_ref()?;
        let (text, reasoning) = match &step.phase {
            Phase::Live(live) => (live.response.text(), live.response.reasoning()),
            Phase::Waiting { .. } | Phase::Settling => (String::new(), String::new()),
        };
        let (text, text_omitted) = tail(text);
        let (reasoning, reasoning_omitted) = tail(reasoning);
        Some(Inflight {
            step: step.number,
            text,
            reasoning,
            text_omitted,
            reasoning_omitted,
            tools: step
                .calls
                .as_ref()
                .map(|c| c.inflight())
                .unwrap_or_default(),
        })
    }

    fn live_mut(&mut self, id: u64) -> Option<&mut Live> {
        match &mut self.turn.as_mut()?.step.as_mut()?.phase {
            Phase::Live(live) if live.id == id => Some(live),
            _ => None,
        }
    }

    /// Takes the running attempt off the step and shuts its socket down.
    fn take_live(&mut self) -> Option<Box<Live>> {
        let step = self.turn.as_mut()?.step.as_mut()?;
        match std::mem::replace(&mut step.phase, Phase::Settling) {
            Phase::Live(live) => {
                live.attempt.abandon();
                Some(live)
            }
            other => {
                step.phase = other;
                None
            }
        }
    }

    fn step_mut(&mut self) -> Option<&mut Step> {
        self.turn.as_mut()?.step.as_mut()
    }

    fn binding(&self) -> Option<&Resolved> {
        self.turn.as_ref()?.binding.as_ref()
    }

    /// The capability set of the turn's model, with the thinking mode a
    /// provider asked for applied.
    fn caps(&self, binding: &Resolved) -> CapabilitySet {
        let mut caps = CapabilitySet::resolve((&binding.provider).into(), &binding.model);
        if let Some(mode) = self.thinking.get(&binding.model) {
            caps.thinking = *mode;
        }
        caps
    }

    /// Ends the turn and asks for a slot when inputs wait.
    pub(super) fn end_with(&mut self, end: &End) -> Result<(), StoreError> {
        self.end_turn(end)?;
        self.after_turn();
        Ok(())
    }

    /// Starts the turn's next step, unless its number is above the cap.
    fn start_step(&mut self) -> Result<(), StoreError> {
        let cap = self.limits.max_steps_per_turn;
        let Some(turn) = &mut self.turn else {
            return Ok(());
        };
        let number = turn.next_step;
        if number > u64::from(cap) {
            let message = format!("the turn reached max_steps_per_turn ({cap} steps)");
            return self.end_with(&End::failed(Reason::StepLimit, message));
        }
        turn.next_step += 1;
        turn.step = Some(Step::new(number));
        self.send_attempt(true)
    }

    /// Sends the step's request on a new attempt thread. `counted`: the
    /// attempt counts toward `retry.max_attempts`.
    fn send_attempt(&mut self, counted: bool) -> Result<(), StoreError> {
        let Some(binding) = self.binding().cloned() else {
            return Ok(());
        };
        let caps = self.caps(&binding);
        let fields = match request_fields(
            binding.provider.dialect,
            &binding.model,
            &caps,
            binding.effort,
            self.config.show_reasoning,
        ) {
            Ok(fields) => fields,
            Err(e) => {
                return self.end_with(&End::failed(Reason::ProviderUnavailable, e.to_string()));
            }
        };
        if fields.effort_ignored && !self.effort_warned.contains(&binding.model) {
            self.effort_warned.insert(binding.model.clone());
            let message = format!(
                "model {} has no effort control; the session's effort is not sent",
                binding.model
            );
            self.emit(&Event::Log(Log {
                level: LogLevel::Warn,
                message,
            }));
        }
        let system = prompt::system(&self.session.summary().header().system);
        let input = RequestInput {
            provider: &binding.provider,
            model: &binding.model,
            session: &self.sid,
            system: &system,
            messages: self.conversation.messages(),
            tools: &self.tools,
            caps: &caps,
            fields: &fields.fields,
            cache_ttl: self.config.cache_ttl,
            dir: self.session.dir(),
        };
        let Some(codec) = codec(binding.provider.dialect) else {
            return self.end_with(&End::failed(Reason::ProviderUnavailable, NO_CODEC));
        };
        let request = match codec {
            Codec::Anthropic => anthropic::request(&input),
            Codec::Chat => chat::request(&input),
        };
        let request_bytes = request.body.len() as u64;
        self.attempts += 1;
        let id = self.attempts;
        let tx = self.tx.clone();
        let stack = usize::try_from(self.limits.thread_stack_bytes).unwrap_or(usize::MAX);
        let attempt = match http::start(request, stack, move |event| {
            tx.send(Msg::Provider { attempt: id, event }).is_ok()
        }) {
            Ok(attempt) => attempt,
            Err(e) => {
                let message = format!("cannot start the provider request: {e}");
                return self.end_with(&End::failed(Reason::Internal, message));
            }
        };
        if let Some(step) = self.step_mut() {
            step.attempt += 1;
            if counted {
                step.counted += 1;
            }
            step.phase = Phase::Live(Box::new(Live {
                id,
                attempt,
                response: Response::new(codec),
                last_byte: Instant::now(),
                emitted: false,
                request_bytes,
            }));
        } else {
            attempt.abandon();
        }
        Ok(())
    }

    fn provider_event(&mut self, id: u64, event: AttemptEvent) -> Result<(), StoreError> {
        let Some(live) = self.live_mut(id) else {
            return Ok(());
        };
        if matches!(event, AttemptEvent::Head(_) | AttemptEvent::Chunk(_)) {
            live.last_byte = Instant::now();
        }
        let mut out = Vec::new();
        let outcome = live.response.on_event(event, &mut out);
        live.emitted |= !out.is_empty();
        let emitted = live.emitted;
        for emit in out {
            self.emit_stream(emit);
        }
        match outcome {
            None => Ok(()),
            Some(Ok(output)) => self.step_done(output),
            Some(Err(failure)) => {
                self.take_live();
                self.step_failed(&failure, emitted)
            }
        }
    }

    fn emit_stream(&mut self, emit: Emit) {
        let agent_id = self.sid.clone();
        let event = match emit {
            Emit::Text(text) => Event::AgentText(AgentText {
                agent_id,
                text,
                r#final: false,
            }),
            Emit::TextFinal(text) => Event::AgentText(AgentText {
                agent_id,
                text,
                r#final: true,
            }),
            Emit::Reasoning(summary) => Event::AgentReasoning(AgentReasoning {
                agent_id,
                summary,
                r#final: false,
            }),
            Emit::ReasoningFinal(summary) => Event::AgentReasoning(AgentReasoning {
                agent_id,
                summary,
                r#final: true,
            }),
        };
        self.emit(&event);
    }

    fn emit_retrying(&mut self, attempt: u32, delay: Duration, reason: RetryReason, discard: bool) {
        self.emit(&Event::ProviderRetrying(ProviderRetrying {
            agent_id: self.sid.clone(),
            attempt,
            delay_ms: u64::try_from(delay.as_millis()).unwrap_or(u64::MAX),
            reason,
            discard_partial: discard,
        }));
    }

    fn emit_rate_limited(&mut self, action: RateLimitAction, failure: &Failure) {
        let profile = self.binding().map(|b| b.name.clone()).unwrap_or_default();
        self.emit(&Event::RateLimited(RateLimited {
            agent_id: self.sid.clone(),
            engine: "ctx-agent".to_owned(),
            profile,
            reset_at: failure.retry_after.map(|r| crate::store::rfc3339(r.at)),
            action,
        }));
    }

    /// An attempt failed. `discard`: it had sent text or reasoning, which
    /// clients drop.
    fn step_failed(&mut self, failure: &Failure, discard: bool) -> Result<(), StoreError> {
        let failed = |kind| End::Failed {
            kind,
            message: failure.message.clone(),
            http_status: failure.status,
        };
        match failure.kind.clone() {
            FailureKind::Retryable(reason) => self.retry(failure, reason, discard),
            FailureKind::Thinking(mode) => {
                let Some(model) = self.binding().map(|b| b.model.clone()) else {
                    return Ok(());
                };
                let Some(step) = self.step_mut() else {
                    return Ok(());
                };
                if step.thinking_tried.contains(&mode) {
                    return self.end_with(&failed(Reason::Provider));
                }
                step.thinking_tried.push(mode);
                let attempt = step.attempt + 1;
                self.thinking.insert(model, mode);
                self.emit_retrying(attempt, Duration::ZERO, RetryReason::ThinkingMode, discard);
                self.send_attempt(false)
            }
            FailureKind::Overflow => self.end_with(&failed(Reason::ContextOverflow)),
            FailureKind::Billing => {
                self.emit_rate_limited(RateLimitAction::Failing, failure);
                self.end_with(&failed(Reason::RateLimited))
            }
            FailureKind::Auth => self.end_with(&failed(Reason::Auth)),
            FailureKind::Refusal => self.end_with(&failed(Reason::Refusal)),
            FailureKind::Other => self.end_with(&failed(Reason::Provider)),
        }
    }

    /// Waits and sends the step again, or ends the turn when the attempts,
    /// the time for the step or the provider's `retry-after` run out.
    fn retry(
        &mut self,
        failure: &Failure,
        reason: RetryReason,
        discard: bool,
    ) -> Result<(), StoreError> {
        let retry = self.config.retry.clone();
        let now = Instant::now();
        let Some(step) = self.step_mut() else {
            return Ok(());
        };
        let after = failure.retry_after.map(|r| r.delay);
        let delay = retry_delay(step.retries, after, random_draw);
        let too_long = after.is_some_and(|a| a > Duration::from_secs(retry.max_wait_s.into()));
        let past_total = now + delay > step.started + Duration::from_secs(retry.max_total_s.into());
        if step.counted >= retry.max_attempts || too_long || past_total {
            let attempts = step.attempt;
            return self.give_up(failure, attempts);
        }
        step.retries += 1;
        step.phase = Phase::Waiting { until: now + delay };
        let attempt = step.attempt + 1;
        self.emit_retrying(attempt, delay, reason, discard);
        if failure.is_rate_limit() {
            self.emit_rate_limited(RateLimitAction::Waiting, failure);
        }
        Ok(())
    }

    fn give_up(&mut self, failure: &Failure, attempts: u32) -> Result<(), StoreError> {
        let noun = if attempts == 1 { "attempt" } else { "attempts" };
        let message = format!("after {attempts} {noun}: {}", failure.message);
        let kind = if failure.is_rate_limit() {
            self.emit_rate_limited(RateLimitAction::Failing, failure);
            Reason::RateLimited
        } else {
            Reason::Provider
        };
        self.end_with(&End::Failed {
            kind,
            message,
            http_status: failure.status,
        })
    }

    /// The step's stream completed: its output is stored, and the turn ends
    /// or goes on to the next step.
    fn step_done(&mut self, output: StepOutput) -> Result<(), StoreError> {
        let Some(live) = self.take_live() else {
            return Ok(());
        };
        let (Some(binding), Some((turn_number, number))) = (
            self.binding().cloned(),
            self.turn
                .as_ref()
                .and_then(|t| t.step.as_ref().map(|s| (t.number, s.number))),
        ) else {
            return Ok(());
        };
        let (usage, estimated) = match output.usage {
            Some(usage) => (usage, false),
            None => (estimated_usage(live.request_bytes, &output), true),
        };
        let failed = match &output.stop {
            StepStop::Refusal { message } => Some((Reason::Refusal, message)),
            StepStop::Error { message } => Some((Reason::Provider, message)),
            StepStop::End | StepStop::ToolUse | StepStop::Length { .. } => None,
        };
        if let Some((reason, message)) = failed {
            let end = End::failed(reason, message.clone());
            self.step_usage(&binding, usage, estimated);
            return self.end_with(&end);
        }
        let cut_call = matches!(output.stop, StepStop::Length { cut_call: true });
        let calls: Vec<PendingCall> = output
            .parts
            .iter()
            .filter_map(|part| match part {
                NeutralPart::ToolCall {
                    call_id,
                    name,
                    args,
                    ..
                } => Some(PendingCall {
                    call_id: call_id.clone(),
                    name: name.clone(),
                    args: args.clone(),
                }),
                _ => None,
            })
            .collect();
        if let (false, Some(stop)) = (output.is_empty(), output.stop.stored()) {
            let item = self.append(Item::Assistant(AssistantRecord {
                at: String::new(),
                id: 0,
                turn: turn_number,
                step: number,
                provider: binding.name.clone(),
                dialect: binding.provider.dialect,
                base_url: binding.provider.base_url.clone(),
                model: binding.model.clone(),
                parts: output.parts,
                native: output.native,
                stop,
                usage,
            }))?;
            if let Some(turn) = &mut self.turn {
                turn.stop = Some(stop);
            }
            self.emit_item(item);
        }
        self.step_usage(&binding, usage, estimated);
        if !calls.is_empty() {
            if let Some(step) = self.step_mut() {
                step.calls = Some(Box::new(Calls::new(turn_number, number, calls, cut_call)));
            }
            return Ok(());
        }
        if let Some(turn) = &mut self.turn {
            turn.step = None;
        }
        if cut_call {
            return self.note_cut_call(turn_number);
        }
        self.end_with(&End::Completed)
    }

    /// Tells the model its last call was cut off; the next step follows.
    pub(super) fn note_cut_call(&mut self, turn: u64) -> Result<(), StoreError> {
        let item = self.append(Item::User(UserRecord {
            at: String::new(),
            id: 0,
            turn,
            origin: Origin::Note,
            content: vec![StoredPart::Text {
                text: CUT_CALL_NOTE.to_owned(),
            }],
            q: Vec::new(),
            child: None,
            child_turn: None,
        }))?;
        self.emit_item(item);
        Ok(())
    }

    /// Appends an item, adds it to the conversation and reports the new
    /// state.
    pub(super) fn append(&mut self, item: Item) -> Result<Item, StoreError> {
        let item = self.session.append_item(item)?;
        self.conversation.add(item.clone());
        self.send_state();
        Ok(item)
    }

    pub(super) fn emit_item(&mut self, item: Item) {
        let (item, _) = history::fit(
            self.session.dir(),
            item,
            Attachments::Sizes,
            self.limits.max_frame_bytes,
        )
        .load();
        self.emit(&Event::ItemAdded(ItemAdded { item }));
    }

    /// Reports a step's usage and the context size after it, and adds the
    /// usage to the turn's.
    fn step_usage(&mut self, binding: &Resolved, usage: Usage, estimated: bool) {
        if let Some(turn) = &mut self.turn {
            turn.usage.add(&usage);
        }
        self.emit(&Event::Usage(UsageReport {
            agent_id: self.sid.clone(),
            usage,
            provider: binding.name.clone(),
            model: binding.model.clone(),
            estimated,
        }));
        self.accounting.step(&usage, estimated);
        let caps = self.caps(binding);
        let percent = self
            .session
            .summary()
            .compaction()
            .then_some(self.config.compaction.percent);
        let context = self.accounting.projected(Estimate::default).context_usage(
            binding.provider.dialect,
            &caps,
            binding.effort,
            percent,
        );
        self.context = Some(context);
        self.emit(&Event::ContextUsage(ContextUsageReport {
            agent_id: self.sid.clone(),
            context,
        }));
    }
}

/// The codec that runs `dialect`, when this build has one.
fn codec(dialect: Dialect) -> Option<Codec> {
    match dialect {
        Dialect::Anthropic => Some(Codec::Anthropic),
        Dialect::Chat => Some(Codec::Chat),
        Dialect::Responses => None,
    }
}

/// Why `dialect` cannot run a turn in this build, when it cannot.
pub(super) fn unsupported(dialect: Dialect) -> Option<String> {
    codec(dialect).is_none().then(|| NO_CODEC.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inflight_text_keeps_the_last_64_kib_at_a_character_boundary() {
        assert_eq!(tail("short".into()), ("short".into(), 0));
        let text = format!("a{}z", "é".repeat(INFLIGHT_BYTES / 2));
        let (kept, omitted) = tail(text.clone());
        assert_eq!(omitted, 3);
        assert_eq!(kept.len(), INFLIGHT_BYTES - 1);
        assert_eq!(format!("{}{kept}", &text[..3]), text);
    }
}
