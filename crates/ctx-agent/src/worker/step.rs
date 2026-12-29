//! A turn's steps. Each step sends the conversation to the provider on an
//! attempt thread, streams what arrives to clients, sends the step again
//! after a retryable failure, stores the output and runs its tool calls.
//!
//! Everything here runs on the worker's main thread, between frames taken
//! off its queue; nothing blocks on a provider socket.

use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use super::calls::{Calls, PendingCall};
use super::compact::After;
use super::conversation::Conversation;
use super::link::Msg;
use super::turn::End;
use super::{Flow, Worker};
use crate::history::{self, Attachments};
use crate::prompt;
use crate::protocol::{
    AgentReasoning, AgentText, CompactionTrigger, ContextUsage, ContextUsageReport, Dialect,
    Effort, Event, Inflight, InlineProvider, ItemAdded, Log, LogLevel, Origin, ProviderRetrying,
    RateLimitAction, RateLimited, Reason, RetryReason, Thinking, Usage, UsageReport,
};
use crate::provider::http::{self, Attempt, AttemptEvent, HttpRequest};
use crate::provider::{
    CapabilitySet, Emit, Endpoint, Estimate, Failure, FailureKind, Messages, Projection, Reach,
    RequestFields, RequestInput, Response, Retries, StepId, StepOutput, StepStop, ThinkingFix,
    ToolChoice, anthropic, chat, random_draw, request_fields, request_overhead, responses,
};
use crate::store::{
    AssistantRecord, CredId, Item, ListenerState, NeutralPart, PendingStepNote, StoreError,
    StoredPart, Told, UserRecord,
};

/// An attempt that receives nothing for this long fails.
const IDLE: Duration = Duration::from_mins(3);
/// The wait for the first byte is a second longer for each of these in the
/// request body, which a slow uplink takes long to send.
const UPLOAD_BYTES_PER_S: usize = 32 << 10;
/// Test hooks, read from the worker's environment: the milliseconds that
/// stand for [`IDLE`], and for each second of a wait before a retry.
const TEST_IDLE_VAR: &str = "CTX_AGENT_TEST_IDLE_MS";
const TEST_RETRY_VAR: &str = "CTX_AGENT_TEST_RETRY_MS";
/// `inflight.text` and `inflight.reasoning` keep this many bytes at most.
const INFLIGHT_BYTES: usize = 64 << 10;
const MAX_CONTINUATIONS: u32 = 3;
/// Sent to the model after a Length stop cut one of its tool calls.
const CUT_CALL_NOTE: &str =
    "[your last tool call was cut off by the output limit; make smaller calls]";

/// The provider a turn runs with.
#[derive(Debug, Clone)]
pub(super) struct Resolved {
    /// The profile name, or `inline`.
    pub(super) name: String,
    /// The credentials entry of an inline binding.
    pub(super) cred: Option<CredId>,
    pub(super) provider: InlineProvider,
    pub(super) model: String,
    pub(super) effort: Option<Effort>,
}

/// What a binding's requests are rendered and counted for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct BindingKey {
    endpoint: Endpoint,
    effort: Option<Effort>,
}

impl Resolved {
    fn profile_name(&self) -> Option<&str> {
        self.cred.is_none().then_some(&self.name)
    }

    fn base_caps(&self) -> CapabilitySet {
        CapabilitySet::resolve((&self.provider).into(), &self.model)
    }

    fn endpoint(&self) -> Endpoint {
        Endpoint {
            provider: self.name.clone(),
            cred: self.cred,
            dialect: self.provider.dialect,
            base_url: self.provider.base_url.clone(),
            model: self.model.clone(),
        }
    }

    pub(super) fn key(&self) -> BindingKey {
        BindingKey {
            endpoint: self.endpoint(),
            effort: self.effort,
        }
    }
}

/// Inline credential IDs change on each switch. Only named profiles
/// contribute a name to the endpoint's identity here.
struct ThinkingCorrection {
    profile: Option<String>,
    dialect: Dialect,
    base_url: String,
    model: String,
    base: CapabilitySet,
    mode: Thinking,
    bound: bool,
}

impl ThinkingCorrection {
    fn matches(&self, profile: Option<&str>, provider: &InlineProvider, model: &str) -> bool {
        self.profile.as_deref() == profile
            && self.dialect == provider.dialect
            && self.base_url == provider.base_url
            && self.model == model
    }
}

/// The oldest correction can be learned again after eviction.
#[derive(Default)]
pub(super) struct ThinkingCache {
    entries: VecDeque<ThinkingCorrection>,
}

impl ThinkingCache {
    const LIMIT: usize = 64;

    fn caps(&self, binding: &Resolved) -> CapabilitySet {
        self.caps_for(binding.profile_name(), &binding.provider, &binding.model)
    }

    pub(super) fn caps_for(
        &self,
        profile: Option<&str>,
        provider: &InlineProvider,
        model: &str,
    ) -> CapabilitySet {
        let mut caps = CapabilitySet::resolve(provider.into(), model);
        if let Some(entry) = self
            .entries
            .iter()
            .find(|entry| entry.matches(profile, provider, model))
            && entry.base == caps
        {
            caps.thinking = entry.mode;
            caps.binding = entry.bound;
        }
        caps
    }

    fn learn(&mut self, binding: &Resolved, fix: ThinkingFix) {
        let base = binding.base_caps();
        let previous = self.entries.iter().position(|entry| {
            entry.matches(binding.profile_name(), &binding.provider, &binding.model)
        });
        let mut entry = previous
            .and_then(|i| self.entries.remove(i))
            .filter(|entry| entry.base == base)
            .unwrap_or_else(|| ThinkingCorrection {
                profile: binding.profile_name().map(str::to_owned),
                dialect: binding.provider.dialect,
                base_url: binding.provider.base_url.clone(),
                model: binding.model.clone(),
                mode: base.thinking,
                bound: base.binding,
                base,
            });
        match fix {
            ThinkingFix::Mode(mode) => entry.mode = mode,
            ThinkingFix::Bound => entry.bound = true,
        }
        if self.entries.len() == Self::LIMIT {
            self.entries.pop_front();
        }
        self.entries.push_back(entry);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum History {
    Plain,
    Strippable,
    Reduced,
}

pub(super) struct Encoded {
    request: HttpRequest,
    history: History,
}

pub(super) fn encode(
    input: &RequestInput<'_>,
    conversation: &Conversation,
    reduced: bool,
) -> Encoded {
    let stripped = conversation.stripped(reduced);
    let strippable = Cell::new(false);
    let input = RequestInput {
        messages: input.messages.project(&stripped, &strippable),
        ..*input
    };
    let request = match input.provider.dialect {
        Dialect::Anthropic => anthropic::request(&input),
        Dialect::Responses => responses::request(&input),
        Dialect::Chat => chat::request(&input),
    };
    let history = if reduced {
        History::Reduced
    } else if strippable.get() {
        History::Strippable
    } else {
        History::Plain
    };
    Encoded { request, history }
}

/// One assistant response of a turn and every attempt to get it.
#[derive(Debug)]
pub(super) struct Step {
    number: u64,
    pub(super) attempts: Attempts,
    /// An overflow of this step was answered with a summarize.
    overflowed: bool,
    /// The tool calls of the stored item, once it is stored.
    pub(super) calls: Option<Box<Calls>>,
}

/// The attempts of one request: a step's, or a summary request's.
#[derive(Debug)]
pub(super) struct Attempts {
    /// When the first attempt started, moved on by the time responses
    /// streamed: `retry.max_total_s` counts from here.
    started: Instant,
    /// The number of the last attempt sent.
    pub(super) attempt: u32,
    retries: Retries,
    /// The last attempt to end had received output.
    output: bool,
    /// Why the last attempt that is sent again failed.
    failure: Option<String>,
    /// The changes to its thinking the request was sent again with.
    thinking_tried: Vec<ThinkingFix>,
    history: History,
    phase: Phase,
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
    /// How long after `last_byte` the attempt fails.
    idle: Duration,
    /// When a 200 head arrived.
    streaming: Option<Instant>,
    /// Part of its body arrived.
    output: bool,
    /// A text or reasoning frame went out for this attempt.
    emitted: bool,
    /// The estimate of the request's input tokens.
    input_tokens: u64,
    stripped_through: Option<u64>,
}

impl Attempts {
    pub(super) fn new() -> Self {
        Self {
            started: Instant::now(),
            attempt: 0,
            retries: Retries::default(),
            output: false,
            failure: None,
            thinking_tried: Vec::new(),
            history: History::Plain,
            phase: Phase::Settling,
        }
    }

    pub(super) fn reduced(&self) -> bool {
        self.history == History::Reduced
    }

    /// Shuts the running attempt's socket down.
    pub(super) fn abandon(&mut self) {
        if let Phase::Live(live) = std::mem::replace(&mut self.phase, Phase::Settling) {
            live.attempt.abandon();
        }
    }

    fn deadline(&self) -> Option<Instant> {
        match &self.phase {
            Phase::Live(live) => Some(live.last_byte + live.idle),
            Phase::Waiting { until } => Some(*until),
            Phase::Settling => None,
        }
    }
}

impl Step {
    fn new(number: u64) -> Self {
        Self {
            number,
            attempts: Attempts::new(),
            overflowed: false,
            calls: None,
        }
    }
}

/// The last `INFLIGHT_BYTES` of `text`, cut forward to a character
/// boundary, and the number of bytes left out.
fn tail(text: String) -> (String, u64) {
    if text.len() <= INFLIGHT_BYTES {
        return (text, 0);
    }
    let start = text.ceil_char_boundary(text.len() - INFLIGHT_BYTES);
    (text[start..].to_owned(), start as u64)
}

fn idle() -> Duration {
    crate::test_ms(TEST_IDLE_VAR).unwrap_or(IDLE)
}

/// The usage of a response, estimated when its stream reported none: the
/// request's estimate as input, the output's native JSON as output.
/// Returns whether it was estimated.
pub(super) fn response_usage(input_tokens: u64, output: &StepOutput) -> (Usage, bool) {
    if let Some(usage) = output.usage {
        return (usage, false);
    }
    let mut out = Estimate::default();
    out.json(&output.native.json);
    let usage = Usage {
        input_tokens,
        output_tokens: out.tokens(),
        ..Usage::default()
    };
    (usage, true)
}

fn pending_calls(parts: &[NeutralPart]) -> Vec<PendingCall> {
    parts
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
        .collect()
}

enum Due {
    Timeout,
    Idle { idle: Duration, emitted: bool },
    Send,
}

impl Worker {
    /// Work the main loop does between frames: provider events held back
    /// while a cancel waited in the queue, then the next step of the turn
    /// or the next tool call of its step. Nothing moves while a cancel is
    /// on its way, or while the turn waits for a slot after a callback
    /// call.
    pub(super) fn advance(&mut self) -> Flow {
        if self.cancel.load(Ordering::SeqCst) > 0 {
            return Flow::Continue;
        }
        while let Some((id, event)) = self.deferred.pop_front() {
            if let Err(e) = self.provider_event(id, event) {
                return self.store_failed(&e, None);
            }
        }
        let done = match self.turn.as_ref() {
            Some(turn) if turn.compaction.is_some() || turn.slot_wait => Ok(()),
            Some(turn) => match &turn.step {
                None => self.start_step(),
                Some(step) if step.calls.as_ref().is_some_and(|c| c.ready()) => {
                    self.run_next_call()
                }
                Some(_) => Ok(()),
            },
            None => Ok(()),
        };
        match done {
            Ok(()) => Flow::Continue,
            Err(e) => self.store_failed(&e, None),
        }
    }

    /// The nearest time something is due: the turn's end, the running
    /// attempt's idle limit, the next attempt, what a running tool call
    /// needs, or now when a step or a tool call can start.
    pub(super) fn next_deadline(&self) -> Option<Instant> {
        let turn = self.turn.as_ref()?;
        if turn.slot_wait {
            return Some(turn.deadline);
        }
        if let Some(compaction) = &turn.compaction {
            let at = compaction.attempts.deadline();
            return Some(at.map_or(turn.deadline, |at| at.min(turn.deadline)));
        }
        let Some(step) = turn.step.as_ref() else {
            return Some(self.now_unless_cancelled(turn.deadline));
        };
        if let Some(calls) = &step.calls {
            return Some(match calls.deadline() {
                Some(at) => at.min(turn.deadline),
                None if calls.ready() => self.now_unless_cancelled(turn.deadline),
                None => turn.deadline,
            });
        }
        let at = step.attempts.deadline();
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
        let attempts = match &turn.compaction {
            Some(compaction) => Some(&compaction.attempts),
            None => turn.step.as_ref().map(|step| &step.attempts),
        };
        let due = if now >= turn.deadline {
            Some(Due::Timeout)
        } else {
            match attempts.map(|attempts| &attempts.phase) {
                Some(Phase::Live(live)) if now >= live.last_byte + live.idle => Some(Due::Idle {
                    idle: live.idle,
                    emitted: live.emitted,
                }),
                Some(Phase::Waiting { until }) if now >= *until => Some(Due::Send),
                _ => None,
            }
        };
        let done = match due {
            None => self.shell_progress().and_then(|()| self.callback_due()),
            Some(Due::Timeout) => {
                let cause = attempts.and_then(|attempts| match &attempts.phase {
                    Phase::Waiting { .. } => attempts.failure.clone(),
                    Phase::Live(live) if live.streaming.is_none() => attempts.failure.clone(),
                    _ => None,
                });
                let limit_s = self.limits.turn_max_s;
                self.end_with(&End::Timeout { limit_s, cause })
            }
            Some(Due::Idle { idle, emitted }) => {
                let failure = self
                    .take_live()
                    .and_then(|live| live.response.http_error())
                    .unwrap_or_else(|| Failure::idle(idle));
                self.step_failed(&failure, emitted)
            }
            Some(Due::Send) => self.send_attempt(),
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
        let (text, reasoning) = match &step.attempts.phase {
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
        match &mut self.attempts_mut()?.phase {
            Phase::Live(live) if live.id == id => Some(live),
            _ => None,
        }
    }

    /// Takes the running attempt off its request and shuts its socket
    /// down.
    fn take_live(&mut self) -> Option<Box<Live>> {
        let attempts = self.attempts_mut()?;
        match std::mem::replace(&mut attempts.phase, Phase::Settling) {
            Phase::Live(live) => {
                live.attempt.abandon();
                attempts.output = live.output;
                if let Some(since) = live.streaming {
                    attempts.started += since.elapsed();
                }
                Some(live)
            }
            other => {
                attempts.phase = other;
                None
            }
        }
    }

    fn step_mut(&mut self) -> Option<&mut Step> {
        self.turn.as_mut()?.step.as_mut()
    }

    /// The attempts of the request in progress: the summary request while
    /// the turn compacts, else the step's.
    fn attempts_mut(&mut self) -> Option<&mut Attempts> {
        let turn = self.turn.as_mut()?;
        match &mut turn.compaction {
            Some(compaction) => Some(&mut compaction.attempts),
            None => turn.step.as_mut().map(|step| &mut step.attempts),
        }
    }

    /// Whether the request in progress is a summary request.
    pub(super) fn compacting(&self) -> bool {
        self.turn.as_ref().is_some_and(|t| t.compaction.is_some())
    }

    pub(super) fn binding(&self) -> Option<&Resolved> {
        self.turn.as_ref()?.binding.as_ref()
    }

    /// The turn and step numbers of the step in progress.
    fn step_id(&self) -> Option<StepId> {
        let turn = self.turn.as_ref()?;
        Some(StepId {
            turn: turn.number,
            step: turn.step.as_ref()?.number,
        })
    }

    /// The turn's capabilities with any corrections from the provider.
    pub(super) fn caps(&self, binding: &Resolved) -> CapabilitySet {
        self.thinking.caps(binding)
    }

    /// Ends the turn and asks for a slot when inputs wait.
    pub(super) fn end_with(&mut self, end: &End) -> Result<(), StoreError> {
        self.end_turn(end)?;
        self.after_turn();
        Ok(())
    }

    /// Starts the turn's next step, unless its number is above the cap,
    /// after the compaction pass, which may summarize first.
    fn start_step(&mut self) -> Result<(), StoreError> {
        let cap = self.limits.max_steps_per_turn;
        let Some(turn) = &self.turn else {
            return Ok(());
        };
        if turn.next_step > u64::from(cap) {
            let message = format!("the turn reached max_steps_per_turn ({cap} steps)");
            return self.end_with(&End::failed(Reason::StepLimit, message));
        }
        if self.before_step()? {
            self.begin_step()?;
        }
        Ok(())
    }

    /// Starts the step numbered `next_step`.
    pub(super) fn begin_step(&mut self) -> Result<(), StoreError> {
        let Some(turn) = &mut self.turn else {
            return Ok(());
        };
        let number = turn.next_step;
        turn.next_step += 1;
        turn.step = Some(Step::new(number));
        self.send_attempt()
    }

    /// The fields the binding's requests carry; `None` after ending the turn
    /// when they cannot be built.
    pub(super) fn fields(
        &mut self,
        binding: &Resolved,
        caps: &CapabilitySet,
    ) -> Result<Option<RequestFields>, StoreError> {
        match request_fields(
            binding.provider.dialect,
            &binding.model,
            caps,
            binding.effort,
            self.config.show_reasoning,
        ) {
            Ok(fields) => Ok(Some(fields)),
            Err(e) => {
                self.end_with(&End::failed(Reason::ProviderUnavailable, e.to_string()))?;
                Ok(None)
            }
        }
    }

    /// Sends the request in progress on a new attempt thread: the summary
    /// request while the turn compacts, else the step's.
    pub(super) fn send_attempt(&mut self) -> Result<(), StoreError> {
        if self.compacting() {
            return self.send_summary();
        }
        let (Some(binding), Some(step_id)) = (self.binding().cloned(), self.step_id()) else {
            return Ok(());
        };
        let caps = self.caps(&binding);
        let Some(fields) = self.fields(&binding, &caps)? else {
            return Ok(());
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
        if caps.silent_truncation
            && caps.max_tokens.is_none()
            && !self.truncation_warned.contains(&binding.model)
        {
            self.truncation_warned.insert(binding.model.clone());
            let message = format!(
                "model {}: the server drops old messages without an error; set max_tokens and set \
                 window to the server context size",
                binding.model
            );
            self.emit(&Event::Log(Log {
                level: LogLevel::Warn,
                message,
            }));
        }
        let reduced = self.attempts_mut().is_some_and(|a| a.reduced());
        let system = self.system();
        let input = RequestInput {
            provider: &binding.provider,
            name: &binding.name,
            cred: binding.cred,
            model: &binding.model,
            session: &self.sid,
            system: &system,
            messages: Messages::new(self.conversation.messages()),
            tools: &self.tools,
            tool_choice: ToolChoice::Auto,
            caps: &caps,
            fields: &fields.fields,
            cache_ttl: self.config.cache_ttl,
            dir: self.session.dir(),
        };
        let request = encode(&input, &self.conversation, reduced);
        let input_tokens = self
            .request_estimate(binding.provider.dialect, reduced)
            .tokens();
        self.launch(request, binding.provider.dialect, step_id, input_tokens)
    }

    pub(super) fn system(&self) -> String {
        prompt::system(&self.session.summary().header().system, self.subagents)
    }

    /// The estimate of the next step's whole request on `dialect`.
    fn request_estimate(&self, dialect: Dialect, reduced: bool) -> Estimate {
        let mut estimate = request_overhead(dialect, &self.system(), &self.tools);
        estimate.add(self.conversation.total(reduced));
        estimate
    }

    /// Starts an attempt thread for `request` and makes it the running
    /// attempt of the request in progress. `input_tokens`: the request's
    /// estimate, the input of a response that reports no usage.
    pub(super) fn launch(
        &mut self,
        encoded: Encoded,
        dialect: Dialect,
        step_id: StepId,
        input_tokens: u64,
    ) -> Result<(), StoreError> {
        let Encoded { request, history } = encoded;
        let reduced = history == History::Reduced;
        self.attempts += 1;
        let id = self.attempts;
        let tx = self.tx.clone();
        let stack = usize::try_from(self.limits.thread_stack_bytes).unwrap_or(usize::MAX);
        let upload = Duration::from_secs((request.body.len() / UPLOAD_BYTES_PER_S) as u64);
        let attempt = match http::start(request, stack, move |event| {
            tx.send(Msg::Provider { attempt: id, event }).is_ok()
        }) {
            Ok(attempt) => attempt,
            Err(e) => {
                let message = format!("cannot start the provider request: {e}");
                return self.end_with(&End::failed(Reason::Internal, message));
            }
        };
        let stripped_through = if reduced && !self.compacting() {
            self.conversation
                .entries()
                .iter()
                .map(|entry| entry.id)
                .max()
        } else {
            None
        };
        if let Some(attempts) = self.attempts_mut() {
            attempts.history = history;
            attempts.attempt += 1;
            attempts.phase = Phase::Live(Box::new(Live {
                id,
                attempt,
                response: Response::new(dialect, step_id),
                last_byte: Instant::now(),
                idle: idle() + upload,
                streaming: None,
                output: false,
                emitted: false,
                input_tokens,
                stripped_through,
            }));
        } else {
            attempt.abandon();
        }
        Ok(())
    }

    /// An event of attempt `id`. A summary request's text and reasoning
    /// reach no client.
    fn provider_event(&mut self, id: u64, event: AttemptEvent) -> Result<(), StoreError> {
        let compacting = self.compacting();
        let Some(live) = self.live_mut(id) else {
            return Ok(());
        };
        if matches!(event, AttemptEvent::Head(_) | AttemptEvent::Chunk(_)) {
            live.last_byte = Instant::now();
            live.idle = idle();
        }
        match &event {
            AttemptEvent::Head(head) if head.status == 200 => {
                live.streaming = Some(live.last_byte);
            }
            AttemptEvent::Chunk(_) => live.output = live.streaming.is_some(),
            _ => {}
        }
        let mut out = Vec::new();
        let outcome = live.response.on_event(event, &mut out);
        if compacting {
            return match outcome {
                None => Ok(()),
                Some(Ok(output)) => {
                    let input_tokens = self.take_live().map_or(0, |live| live.input_tokens);
                    self.summary_done(output, input_tokens)
                }
                Some(Err(failure)) => {
                    self.take_live();
                    self.step_failed(&failure, false)
                }
            };
        }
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

    pub(super) fn emit_retrying(
        &mut self,
        attempt: u32,
        delay: Duration,
        reason: RetryReason,
        failure: &Failure,
        discard: bool,
    ) {
        self.emit(&Event::ProviderRetrying(ProviderRetrying {
            agent_id: self.sid.clone(),
            attempt,
            delay_ms: u64::try_from(delay.as_millis()).unwrap_or(u64::MAX),
            reason,
            discard_partial: discard,
            message: Some(failure.message.clone()),
        }));
    }

    pub(super) fn emit_rate_limited(&mut self, action: RateLimitAction, failure: &Failure) {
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
        if failure.status == Some(400)
            && failure.kind == FailureKind::Other
            && let Some(attempts) = self.attempts_mut()
            && attempts.history == History::Strippable
        {
            attempts.history = History::Reduced;
            let next = attempts.attempt + 1;
            if let Some(summary) = self.turn.as_mut().and_then(|t| t.compaction.as_mut()) {
                summary.reduce(&self.conversation);
            }
            self.emit_retrying(next, Duration::ZERO, RetryReason::Server, failure, discard);
            return self.send_attempt();
        }
        if !self.compacting()
            && failure.kind == FailureKind::Refusal
            && let Some(turn) = &mut self.turn
        {
            turn.stop = None;
        }
        if failure.status == Some(400) && self.attempts_mut().is_some_and(|a| a.reduced()) {
            return self.end_with(&failed(Reason::Provider));
        }
        if self.compacting() {
            return self.summary_failed(failure);
        }
        match failure.kind.clone() {
            FailureKind::Retryable(reason) => self.retry(failure, reason, discard),
            FailureKind::Unreached => self.retry(failure, RetryReason::Network, discard),
            FailureKind::Thinking(fix) => {
                if self.thinking_retry(fix, failure, discard)? {
                    Ok(())
                } else {
                    self.end_with(&failed(Reason::Provider))
                }
            }
            FailureKind::Overflow => self.step_overflow(failure, discard),
            FailureKind::Billing => {
                self.emit_rate_limited(RateLimitAction::Failing, failure);
                self.end_with(&failed(Reason::RateLimited))
            }
            FailureKind::Auth => self.end_with(&failed(Reason::Auth)),
            FailureKind::Refusal => self.end_with(&failed(Reason::Refusal)),
            FailureKind::Other => self.end_with(&failed(Reason::Provider)),
        }
    }

    /// Sends the request in progress again once with the change to its
    /// thinking a provider asked for. Returns false, sending nothing, when
    /// it was sent with that change already.
    pub(super) fn thinking_retry(
        &mut self,
        fix: ThinkingFix,
        failure: &Failure,
        discard: bool,
    ) -> Result<bool, StoreError> {
        let Some(attempts) = self.attempts_mut() else {
            return Ok(true);
        };
        if attempts.thinking_tried.contains(&fix) {
            return Ok(false);
        }
        attempts.thinking_tried.push(fix);
        let attempt = attempts.attempt + 1;
        let Some(binding) = self.turn.as_ref().and_then(|turn| turn.binding.as_ref()) else {
            return Ok(true);
        };
        self.thinking.learn(binding, fix);
        if let Err(message) = self.check_binding(binding) {
            self.end_with(&End::failed(Reason::ProviderUnavailable, message))?;
            return Ok(true);
        }
        self.emit_retrying(
            attempt,
            Duration::ZERO,
            RetryReason::ThinkingMode,
            failure,
            discard,
        );
        self.send_attempt()?;
        Ok(true)
    }

    /// The step's request does not fit the context. With compaction on, the
    /// first overflow of a step summarizes and sends the step again; with
    /// compaction off, or at the second, the turn ends.
    fn step_overflow(&mut self, failure: &Failure, discard: bool) -> Result<(), StoreError> {
        let compaction = self.session.summary().compaction();
        let Some(step) = self.step_mut() else {
            return Ok(());
        };
        if !compaction || step.overflowed {
            return self.end_with(&End::Failed {
                kind: Reason::ContextOverflow,
                message: failure.message.clone(),
                http_status: failure.status,
            });
        }
        step.overflowed = true;
        let reduced = step.attempts.reduced();
        let attempt = step.attempts.attempt + 1;
        self.emit_retrying(
            attempt,
            Duration::ZERO,
            RetryReason::ContextOverflow,
            failure,
            discard,
        );
        let Some(dialect) = self.binding().map(|b| b.provider.dialect) else {
            return Ok(());
        };
        let tokens_before = self.request_estimate(dialect, reduced).tokens();
        self.summarize(
            CompactionTrigger::Overflow,
            None,
            tokens_before,
            After::Resend { reduced },
        )
    }

    /// Whether the turn's endpoint has answered in this session. A turn that
    /// goes on after a restart takes it as so: after a reboot the network
    /// and the clock can come up later than the agent.
    fn endpoint_known(&self) -> bool {
        let Some(url) = self.binding().map(|b| &b.provider.base_url) else {
            return false;
        };
        self.turn.as_ref().is_some_and(|turn| turn.resumed)
            || self
                .counted
                .as_ref()
                .is_some_and(|k| k.endpoint.base_url == *url)
            || self.conversation.answered_by(url)
    }

    /// Waits and sends the request in progress again, or gives up when the
    /// attempts, the time for the request or the provider's `retry-after`
    /// run out.
    pub(super) fn retry(
        &mut self,
        failure: &Failure,
        reason: RetryReason,
        discard: bool,
    ) -> Result<(), StoreError> {
        let retry = self.config.retry.clone();
        let unreached = failure.kind == FailureKind::Unreached;
        let known = unreached && self.endpoint_known();
        let now = Instant::now();
        let Some(attempts) = self.attempts_mut() else {
            return Ok(());
        };
        let lost = matches!(reason, RetryReason::Network | RetryReason::IdleTimeout);
        let reach = if unreached {
            Reach::Nowhere { known }
        } else if discard || (lost && attempts.output) {
            Reach::Output
        } else {
            Reach::Provider
        };
        let after = failure.retry_after.map(|r| r.delay);
        let too_long = after.is_some_and(|a| a > Duration::from_secs(retry.max_wait_s.into()));
        let left = attempts.started + Duration::from_secs(retry.max_total_s.into());
        let delay = attempts
            .retries
            .next(reach, retry.max_attempts, after, random_draw)
            .map(|delay| match crate::test_ms(TEST_RETRY_VAR) {
                Some(second) => second * u32::try_from(delay.as_millis()).unwrap_or(0) / 1000,
                None => delay,
            })
            .filter(|delay| !too_long && now + *delay <= left);
        let Some(delay) = delay else {
            let sent = attempts.attempt;
            return self.give_up(failure, sent);
        };
        attempts.failure = Some(failure.message.clone());
        attempts.phase = Phase::Waiting { until: now + delay };
        let attempt = attempts.attempt + 1;
        self.emit_retrying(attempt, delay, reason, failure, discard);
        if failure.is_rate_limit() {
            self.emit_rate_limited(RateLimitAction::Waiting, failure);
        }
        Ok(())
    }

    /// No retry is made after `failure`, the last of `attempts`: the turn
    /// fails, `compaction_failed` for a summary request.
    fn give_up(&mut self, failure: &Failure, attempts: u32) -> Result<(), StoreError> {
        let noun = if attempts == 1 { "attempt" } else { "attempts" };
        let message = format!("after {attempts} {noun}: {}", failure.message);
        let rate_limited = failure.is_rate_limit();
        if rate_limited {
            self.emit_rate_limited(RateLimitAction::Failing, failure);
        }
        let kind = if self.compacting() {
            Reason::CompactionFailed
        } else if rate_limited {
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

    /// Stores the step and handles its stop before the next request.
    fn step_done(&mut self, output: StepOutput) -> Result<(), StoreError> {
        if output.is_length_overflow() {
            let discard = self.take_live().is_some_and(|live| live.emitted);
            return self.step_failed(&Failure::length_overflow(), discard);
        }
        let stored = output.stop.stored();
        if let Some(turn) = &mut self.turn {
            turn.stop = stored;
        }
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
        let (usage, estimated) = response_usage(live.input_tokens, &output);
        let failed = match &output.stop {
            StepStop::Refusal { message } => Some((Reason::Refusal, message)),
            StepStop::Error { message } => Some((Reason::Provider, message)),
            StepStop::End | StepStop::ToolUse | StepStop::Length { .. } => None,
        };
        if let Some((reason, message)) = failed {
            let end = End::failed(reason, message.clone());
            let retained = live.stripped_through.is_none().then_some(Usage {
                output_tokens: 0,
                ..usage
            });
            self.step_usage(&binding, usage, estimated, retained);
            return self.end_with(&end);
        }
        if let Some(id) = live.stripped_through {
            self.session.append_stripped(id)?;
            self.conversation.strip_through(id);
        }
        let cut_call = matches!(output.stop, StepStop::Length { cut_call: true });
        let calls = pending_calls(&output.parts);
        let stop = stored.expect("only refusals and errors have no stored stop");
        let length_note = PendingStepNote::for_length(stop, cut_call, !calls.is_empty());
        let empty = output.is_empty();
        let pending = length_note.or(empty.then_some(PendingStepNote::EmptyReply));
        if empty {
            self.session.append_step_outcome(
                turn_number,
                number,
                usage,
                stored,
                pending.expect("an empty step needs a note"),
            )?;
        } else {
            let item = self.append(Item::Assistant(AssistantRecord {
                cut_call,
                boot_id: None,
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
                cred: binding.cred,
            }))?;
            self.emit_item(item);
        }
        let mut retained = usage;
        if empty {
            retained.output_tokens = 0;
        }
        // Round the whole reduced history once, as on reopen.
        let retain = !estimated || live.stripped_through.is_none();
        self.step_usage(&binding, usage, estimated, retain.then_some(retained));
        if !calls.is_empty() {
            crate::store::test_crash_after("assistant_calls");
            if let Some(step) = self.step_mut() {
                step.calls = Some(Box::new(Calls::new(turn_number, number, calls, cut_call)));
            }
            return Ok(());
        }
        if let Some(turn) = &mut self.turn {
            turn.step = None;
        }
        if let Some(note) = pending {
            crate::store::test_crash_after(&format!("step_{number}"));
            return self.finish_step_note(turn_number, number, note, None);
        }
        self.end_with(&End::Completed)
    }

    pub(super) fn note_cut_call(&mut self, turn: u64) -> Result<(), StoreError> {
        let active = self.turn.as_ref().expect("calls belong to a turn");
        let step = active.next_step - 1;
        self.session.sync_before_effect("cut_call_note")?;
        crate::store::test_crash_after(&format!("step_{step}"));
        self.finish_step_note(turn, step, PendingStepNote::CutCall, None)
    }

    pub(super) fn finish_step_note(
        &mut self,
        turn: u64,
        step: u64,
        note: PendingStepNote,
        counted: Option<u32>,
    ) -> Result<(), StoreError> {
        let (text, failure) = match note {
            PendingStepNote::CutCall => (CUT_CALL_NOTE, None),
            PendingStepNote::OutputLimit => (
                "Your previous response hit the output token limit before finishing. Continue from where it stopped.",
                Some((
                    Reason::OutputLimit,
                    "the response hit the output limit after three continuations",
                )),
            ),
            PendingStepNote::EmptyReply => (
                "Your previous response was empty. Continue the task or provide your final answer.",
                Some((
                    Reason::EmptyReply,
                    "the provider returned an empty reply after three continuations",
                )),
            ),
        };
        let continuation = if let Some((reason, message)) = failure {
            let count = counted.unwrap_or_else(|| {
                self.session
                    .summary()
                    .turn_continuations()
                    .saturating_add(1)
            });
            if count > MAX_CONTINUATIONS {
                return self.end_with(&End::failed(reason, message));
            }
            Some(count)
        } else {
            None
        };
        let item = self.append(Item::User(UserRecord {
            told: crate::store::Told::default(),
            listener: None,
            at: String::new(),
            id: 0,
            turn,
            origin: Origin::Note,
            for_step: Some(step),
            continuation,
            content: vec![StoredPart::Text {
                text: text.to_owned(),
            }],
            q: Vec::new(),
            child: None,
            child_turn: None,
        }))?;
        self.emit_item(item);
        Ok(())
    }

    pub(super) fn refresh_context(&mut self, turn: u64) -> Result<(), StoreError> {
        let notes = self.context_delta(
            turn,
            &self.session.represented,
            self.session.listener,
            self.session.summary().next_item_id(),
        );
        self.append_context(notes)
    }

    pub(super) fn context_delta(
        &self,
        turn: u64,
        represented: &Told,
        listener: ListenerState,
        first_id: u64,
    ) -> Vec<Item> {
        let mut notes = Vec::new();
        let mut note = |text, told, listener| {
            notes.push(Item::User(UserRecord {
                at: crate::store::now(),
                id: first_id + notes.len() as u64,
                turn,
                origin: Origin::Note,
                for_step: None,
                continuation: None,
                told,
                listener,
                content: vec![StoredPart::Text { text }],
                q: Vec::new(),
                child: None,
                child_turn: None,
            }));
        };
        let state = self.listener.into();
        if state != listener {
            note(prompt::listener_hint(state), Told::default(), Some(state));
        }
        let (text, told) = prompt::instruction_delta(
            &self.session.summary().header().cwd,
            &self.config_dir,
            represented,
        );
        if !text.is_empty() {
            note(text, told, None);
        }
        notes
    }

    pub(super) fn append_context(&mut self, notes: Vec<Item>) -> Result<(), StoreError> {
        for note in notes {
            let item = self.append(note)?;
            self.emit_item(item);
        }
        Ok(())
    }

    /// Appends an item, adds it to the conversation and the projection,
    /// and reports the new state.
    pub(super) fn append(&mut self, item: Item) -> Result<Item, StoreError> {
        let item = self.session.append_item(item)?;
        self.remember(item.clone());
        self.send_state();
        Ok(item)
    }

    /// Adds the item appended last to the conversation and its estimate to
    /// the projection.
    pub(super) fn remember(&mut self, item: Item) {
        let estimate = self.conversation.add(item, self.session.last_line());
        self.accounting.append(estimate);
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

    /// A failed reduction leaves the full history in place. Its input count
    /// applies to this turn's usage alone.
    fn step_usage(
        &mut self,
        binding: &Resolved,
        usage: Usage,
        estimated: bool,
        retained: Option<Usage>,
    ) {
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
        if let Some(retained) = retained {
            let held = self.caps(binding).silent_truncation.then(|| {
                self.request_estimate(binding.provider.dialect, false)
                    .tokens()
            });
            self.accounting.step(&retained, estimated, held);
        } else {
            self.accounting.reset();
        }
        self.counted = Some(binding.key());
        let context = self.context_usage(binding, self.projected(binding));
        self.report_context(context);
    }

    /// The projected size of the next request on `binding`.
    pub(super) fn projected(&self, binding: &Resolved) -> Projection {
        self.accounting
            .projected(|| self.request_estimate(binding.provider.dialect, false))
    }

    /// The context usage of `projection` on `binding`.
    pub(super) fn context_usage(&self, binding: &Resolved, projection: Projection) -> ContextUsage {
        let caps = self.caps(binding);
        let percent = self
            .session
            .summary()
            .compaction()
            .then_some(self.config.compaction.percent);
        projection.context_usage(binding.provider.dialect, &caps, binding.effort, percent)
    }

    /// Keeps `context` for the reports and sends it to clients.
    pub(super) fn report_context(&mut self, context: ContextUsage) {
        self.context = Some(context);
        self.emit(&Event::ContextUsage(ContextUsageReport {
            agent_id: self.sid.clone(),
            context,
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::test_support;

    #[test]
    fn thinking_cache_reuses_inline_entries_and_evicts_the_oldest_correction() {
        let mut cache = ThinkingCache::default();
        let mut binding = Resolved {
            name: "inline".into(),
            cred: Some(CredId::new(1)),
            provider: test_support::provider(Dialect::Anthropic, "https://example.com"),
            model: "m".into(),
            effort: None,
        };
        for id in 1..=256 {
            binding.cred = Some(CredId::new(id));
            cache.learn(&binding, ThinkingFix::Mode(Thinking::Budget));
            cache.learn(&binding, ThinkingFix::Bound);
        }
        assert_eq!(cache.entries.len(), 1);
        let caps = cache.caps(&binding);
        assert_eq!(caps.thinking, Thinking::Budget);
        assert!(caps.binding);

        let mut other = binding.clone();
        for i in 0..ThinkingCache::LIMIT {
            other.model = format!("model-{i}");
            cache.learn(&other, ThinkingFix::Bound);
        }
        assert_eq!(cache.entries.len(), ThinkingCache::LIMIT);
        assert_eq!(cache.caps(&binding), binding.base_caps());
        assert!(cache.caps(&other).binding);
    }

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
