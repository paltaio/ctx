//! Compaction. Before every step, a session whose projected size is over
//! its ceiling first clears old tool output, and summarizes when clearing
//! is not enough. A step that overflows the provider's window summarizes
//! once and is sent again. A client's `session.compact` runs a summarize
//! as a turn of its own.
//!
//! A summarize asks the provider for a summary of the older items (the
//! span), then rotates the transcript to a segment that holds the summary
//! and the recent items (the tail). Every cut falls between groups, so a
//! tool result never loses its call.

use std::collections::HashSet;
use std::ops::Range;
use std::time::Duration;

use super::Worker;
use super::conversation::{Conversation, Kind};
use super::step::{Attempts, Resolved, encode, response_usage};
use super::turn::End;
use crate::prompt::{TOO_LARGE, summary_prompt};
use crate::protocol::{
    AgentCompacted, CompactionTrigger, Elision, Event, ItemRange, Log, LogLevel, RateLimitAction,
    Reason, ResFrame, RetainedClientMessage, RetryReason, SessionState, TurnCause, TurnStarted,
    UsageReport,
};
use crate::provider::{
    Estimate, Failure, FailureKind, Messages, Projection, RequestInput, StepId, StepOutput,
    StepStop, ToolChoice, ceiling, compaction_text, request_overhead,
};
use crate::store::{Item, NewCompaction, StoreError, StoredPart, TailRecord};

/// Tokens a summary request leaves free below the window.
const SUMMARY_RESERVE: u64 = 8192;
/// Resends of a summary request that overflowed, each with half of the
/// remaining span left out.
const MAX_HALVINGS: u32 = 3;
const NOTHING_TO_COMPACT: &str = "nothing to compact";

/// What follows a summarize.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum After {
    /// The step the pass ran before starts.
    Step,
    /// The step that overflowed is sent again.
    Resend { reduced: bool },
    /// The compact turn ends.
    EndTurn,
}

/// A summarize in progress.
#[derive(Debug)]
pub(super) struct Summarize {
    trigger: CompactionTrigger,
    /// From the client's `session.compact`.
    instructions: Option<String>,
    tokens_before: u64,
    /// The groups the summary replaces, oldest first, as item indices.
    span: Vec<Range<usize>>,
    /// The index of the first item kept after the summary.
    tail: usize,
    open_exchange: bool,
    /// Groups of `span` the request leaves out, oldest first.
    dropped: usize,
    /// What the request is planned from.
    cost: SpanCost,
    halvings: u32,
    shorter: bool,
    tool_choice: ToolChoice,
    pub(super) attempts: Attempts,
    after: After,
}

impl Summarize {
    /// The span groups the request carries.
    fn sent(&self) -> &[Range<usize>] {
        self.span.get(self.dropped..).unwrap_or_default()
    }

    fn clear_results(&mut self, conversation: &Conversation, keep: usize) -> bool {
        if !self.cost.cleared.is_empty() {
            return false;
        }
        let cleared = clearable(conversation, 1..self.tail, keep);
        if cleared.is_empty() {
            return false;
        }
        self.cost.cleared.extend(cleared);
        self.recount(conversation, self.attempts.reduced());
        true
    }

    fn prompt(&self, dropped: bool, has_tail: bool) -> String {
        summary_prompt(
            dropped,
            has_tail,
            self.shorter,
            self.instructions.as_deref(),
        )
    }

    /// Recount only the groups still in the summary request.
    pub(super) fn reduce(&mut self, conversation: &Conversation) {
        self.recount(conversation, true);
    }

    fn recount(&mut self, conversation: &Conversation, reduced: bool) {
        let costs = sums(self.sent(), |group| {
            conversation.group_estimate(group.clone(), &self.cost.cleared, reduced)
        });
        self.cost.from[self.dropped..].copy_from_slice(&costs);
    }
}

/// A summary span's cleared results and group estimates, oldest first,
/// made once per projection.
#[derive(Debug)]
struct SpanCost {
    /// The span's tool results the request clears.
    cleared: HashSet<usize>,
    /// Entry `d` sums the estimates of the groups from `d` on; the last
    /// entry is the empty sum.
    from: Vec<Estimate>,
}

/// The estimate of a summary request without its span groups.
#[derive(Clone, Copy)]
struct Rest {
    /// When the request leaves no group out.
    whole: Estimate,
    /// When it leaves some out.
    partial: Estimate,
}

impl SpanCost {
    fn new(
        conversation: &Conversation,
        span: &[Range<usize>],
        tail: usize,
        cleared: HashSet<usize>,
    ) -> Option<Self> {
        if Messages::summary_range(span)? != (1..tail)
            || tail > conversation.messages().len()
            || tail > conversation.entries().len()
        {
            return None;
        }
        let from = sums(span, |group| {
            conversation.group_estimate(group.clone(), &cleared, false)
        });
        Some(Self { cleared, from })
    }

    /// The fewest groups, at least `dropped`, the request leaves out, oldest
    /// first, for its estimate to be `limit` tokens or less, and that
    /// estimate. `None` when it fits only without any group.
    fn fit(&self, dropped: usize, limit: u64, rest: Rest) -> Option<(usize, u64)> {
        let groups = self.from.len().saturating_sub(1);
        (dropped..groups).find_map(|left_out| {
            let mut estimate = if left_out > 0 {
                rest.partial
            } else {
                rest.whole
            };
            estimate.add(self.from[left_out]);
            let tokens = estimate.tokens();
            (tokens <= limit).then_some((left_out, tokens))
        })
    }
}

/// Entry `d` sums the estimates of the groups of `span` from `d` on, the
/// last entry the empty sum. Calls `estimate` once per group.
fn sums(
    span: &[Range<usize>],
    mut estimate: impl FnMut(&Range<usize>) -> Estimate,
) -> Vec<Estimate> {
    let mut from = vec![Estimate::default(); span.len() + 1];
    for (at, group) in span.iter().enumerate().rev() {
        let mut sum = estimate(group);
        sum.add(from[at + 1]);
        from[at] = sum;
    }
    from
}

/// The tool results within `range` the model has read, all but the newest
/// `keep`, oldest first.
fn clearable(conversation: &Conversation, range: Range<usize>, keep: usize) -> Vec<usize> {
    let mut candidates = conversation.clear_candidates(range);
    candidates.truncate(candidates.len().saturating_sub(keep));
    candidates
}

/// The estimate of a summary request without its span groups: the
/// overhead, the context item and the summary prompt.
fn rest_estimate(
    conversation: &Conversation,
    overhead: Estimate,
    prompt: impl Fn(bool) -> String,
) -> Rest {
    let estimate = |dropped| {
        let mut estimate = overhead;
        estimate.add(conversation.estimate(0));
        estimate.bytes(prompt(dropped).len() as u64);
        estimate
    };
    Rest {
        whole: estimate(false),
        partial: estimate(true),
    }
}

/// The groups the summary replaces and where the tail starts; `None` when
/// the span is empty or holds compaction items only. `budget` caps the
/// tail's estimate beyond the groups it always keeps: every group after
/// the last assistant group, or that group when it is the newest.
/// `open_exchange`: the last assistant group goes into the span with every
/// group before it.
fn plan(
    conversation: &Conversation,
    budget: u64,
    open_exchange: bool,
    reduced: bool,
) -> Option<(Vec<Range<usize>>, usize)> {
    let entries = conversation.entries();
    let groups = conversation.groups();
    let starts_with = |g: &Range<usize>, assistant: bool| match entries[g.start].kind {
        Kind::Assistant => assistant,
        Kind::User { .. } => !assistant,
        Kind::ToolResult | Kind::Compaction => false,
    };
    let last_assistant = groups.iter().rposition(|g| starts_with(g, true));
    let kept = match last_assistant {
        Some(at) if open_exchange => at + 1,
        Some(at) if at + 1 < groups.len() => at + 1,
        Some(at) => at,
        None => groups
            .iter()
            .position(|g| starts_with(g, false))
            .unwrap_or(groups.len().saturating_sub(1)),
    };
    let none = HashSet::new();
    let tokens = |g: &Range<usize>| {
        conversation
            .group_estimate(g.clone(), &none, reduced)
            .tokens()
    };
    let mut start = kept;
    if !open_exchange {
        let mut used: u64 = groups[kept..].iter().map(tokens).sum();
        while start > 0 {
            let more = tokens(&groups[start - 1]);
            if used.saturating_add(more) > budget {
                break;
            }
            used += more;
            start -= 1;
        }
    }
    let span = groups[..start].to_vec();
    if span
        .iter()
        .all(|g| entries[g.start].kind == Kind::Compaction)
    {
        return None;
    }
    let tail = groups.get(start).map_or(entries.len(), |g| g.start);
    Some((span, tail))
}

impl Worker {
    fn configure_attachments(&mut self, binding: &Resolved) {
        let pdf = self
            .caps(binding)
            .pdf_input
            .then_some(binding.provider.dialect);
        if self.conversation.set_pdf_input(pdf) {
            self.accounting.reset();
        }
    }

    /// The compaction pass before a step. Returns whether the step starts
    /// now; otherwise a summarize runs first and starts it.
    pub(super) fn before_step(&mut self) -> Result<bool, StoreError> {
        let Some(binding) = self.binding().cloned() else {
            return Ok(true);
        };
        self.configure_attachments(&binding);
        if !self.session.summary().compaction() {
            return Ok(true);
        }
        let ceiling = self.ceiling(&binding);
        let projected = self.projected(&binding).tokens;
        if projected <= ceiling || self.clear_pass(&binding, projected, ceiling)? {
            return Ok(true);
        }
        self.summarize(CompactionTrigger::Auto, None, projected, After::Step)?;
        Ok(false)
    }

    fn keep_tool_results(&self) -> usize {
        usize::try_from(self.config.compaction.keep_tool_results).unwrap_or(usize::MAX)
    }

    fn ceiling(&self, binding: &Resolved) -> u64 {
        let caps = self.caps(binding);
        ceiling(
            binding.provider.dialect,
            &caps,
            binding.effort,
            self.config.compaction.percent,
        )
    }

    /// Clears the content of the tool results the model has read, all but
    /// the newest `keep_tool_results`, when that brings the projection to
    /// three quarters of `ceiling` or under. Returns whether it did.
    fn clear_pass(
        &mut self,
        binding: &Resolved,
        projected: u64,
        ceiling: u64,
    ) -> Result<bool, StoreError> {
        let keep = self.keep_tool_results();
        let all = self.conversation.entries().len();
        let windows: HashSet<_> = self
            .session
            .represented
            .0
            .values()
            .flat_map(|file| file.windows.iter().copied())
            .collect();
        let mut cleared = clearable(&self.conversation, 0..all, keep);
        cleared.retain(|&index| !windows.contains(&self.conversation.entries()[index].id));
        if cleared.is_empty() {
            return Ok(false);
        }
        let saved: u64 = cleared
            .iter()
            .map(|&index| {
                let whole = self.conversation.estimate(index).tokens();
                whole.saturating_sub(self.conversation.cleared_estimate(index).tokens())
            })
            .sum();
        let after = projected.saturating_sub(saved);
        if after.saturating_mul(4) > ceiling.saturating_mul(3) {
            return Ok(false);
        }
        let ids: Vec<u64> = cleared
            .iter()
            .map(|&index| self.conversation.entries()[index].id)
            .collect();
        let first = ids.iter().copied().min().unwrap_or_default();
        let count = u32::try_from(ids.len()).unwrap_or(u32::MAX);
        let clear = self.session.append_clear(first, ids)?;
        self.ledger.retain_windows(|id| !clear.items.contains(&id));
        self.conversation.clear(clear);
        self.accounting.set(after);
        self.send_state();
        let window = self.caps(binding).window;
        self.emit(&Event::AgentCompacted(AgentCompacted {
            agent_id: self.sid.clone(),
            tokens_before: projected,
            tokens_after: after,
            window,
            elision: Elision {
                cleared_tool_results: count,
                summarized: None,
            },
            trigger: CompactionTrigger::Auto,
        }));
        Ok(true)
    }

    /// Starts a summarize, whose request goes out at once. With nothing to
    /// summarize, logs it and goes on with `after`.
    pub(super) fn summarize(
        &mut self,
        trigger: CompactionTrigger,
        instructions: Option<String>,
        tokens_before: u64,
        after: After,
    ) -> Result<(), StoreError> {
        let Some(binding) = self.binding().cloned() else {
            return Ok(());
        };
        let Some(turn) = self.turn.as_ref().map(|t| t.number) else {
            return Ok(());
        };
        let budget = self
            .config
            .compaction
            .keep_recent_tokens
            .min(self.ceiling(&binding) / 4);
        let open = self.caps(&binding).binding && self.conversation.open_exchange(turn);
        let reduced = matches!(after, After::Resend { reduced: true });
        let Some((mut span, tail)) = plan(&self.conversation, budget, open, reduced) else {
            self.emit(&Event::Log(Log {
                level: LogLevel::Info,
                message: NOTHING_TO_COMPACT.to_owned(),
            }));
            return self.after_compaction(after);
        };
        if cfg!(debug_assertions)
            && std::env::var_os("CTX_AGENT_TEST_INVALID_SUMMARY_RANGE").is_some()
            && let Some(group) = span.last_mut()
        {
            group.end = self.conversation.messages().len() + 1;
        }
        let Some(cost) = SpanCost::new(&self.conversation, &span, tail, HashSet::new()) else {
            return self.invalid_summary();
        };
        if let Some(turn) = &mut self.turn {
            turn.compaction = Some(Box::new(Summarize {
                trigger,
                instructions,
                tokens_before,
                span,
                tail,
                open_exchange: open,
                dropped: 0,
                cost,
                halvings: 0,
                shorter: false,
                tool_choice: ToolChoice::Auto,
                attempts: Attempts::new(),
                after,
            }));
        }
        self.send_summary()
    }

    fn invalid_summary(&mut self) -> Result<(), StoreError> {
        self.end_with(&End::failed(
            Reason::CompactionFailed,
            "invalid summary range",
        ))
    }

    /// Sends the summary request, its oldest groups left out until it fits
    /// the window with room to answer. When none fits, the summary is a
    /// fixed text and no request is sent.
    pub(super) fn send_summary(&mut self) -> Result<(), StoreError> {
        let (Some(binding), Some(turn)) = (
            self.binding().cloned(),
            self.turn.as_ref().map(|t| t.number),
        ) else {
            return Ok(());
        };
        let caps = self.caps(&binding);
        let Some(fields) = self.fields(&binding, &caps)? else {
            return Ok(());
        };
        let limit = caps.window.saturating_sub(SUMMARY_RESERVE);
        let system = self.system();
        let overhead = request_overhead(binding.provider.dialect, &system, &self.tools);
        let keep = self.keep_tool_results();
        let Some(summarize) = self.turn.as_mut().and_then(|t| t.compaction.as_deref_mut()) else {
            return Ok(());
        };
        // Learning prefix binding can only extend the span. Keep all prior
        // drops, cleared results and retry counters.
        if caps.binding
            && !summarize.open_exchange
            && self.conversation.open_exchange(turn)
            && let Some((span, tail)) = plan(&self.conversation, 0, true, false)
        {
            summarize.open_exchange = true;
            summarize.tail = tail;
            summarize.span = span;
            let cleared = std::mem::take(&mut summarize.cost.cleared);
            let Some(cost) = SpanCost::new(&self.conversation, &summarize.span, tail, cleared)
            else {
                return self.invalid_summary();
            };
            summarize.cost = cost;
            if summarize.attempts.reduced() {
                summarize.reduce(&self.conversation);
            }
        }
        let has_tail = summarize.tail < self.conversation.entries().len();
        let rest = rest_estimate(&self.conversation, overhead, |dropped| {
            summarize.prompt(dropped, has_tail)
        });
        let mut whole = rest.whole;
        whole.add(summarize.cost.from[0]);
        if summarize.dropped == 0 && whole.tokens() > limit {
            summarize.clear_results(&self.conversation, keep);
        }
        let Some((dropped, tokens)) = summarize.cost.fit(summarize.dropped, limit, rest) else {
            return self.complete_summary(TOO_LARGE.to_owned());
        };
        summarize.dropped = dropped;
        let prompt = [StoredPart::Text {
            text: summarize.prompt(dropped > 0, has_tail),
        }];
        let Some(messages) = Messages::summary(
            self.conversation.messages(),
            summarize.sent(),
            &summarize.cost.cleared,
            &prompt,
        ) else {
            return self.invalid_summary();
        };
        let input = RequestInput {
            provider: &binding.provider,
            name: &binding.name,
            cred: binding.cred,
            model: &binding.model,
            session: &self.sid,
            system: &system,
            messages,
            tools: &self.tools,
            tool_choice: summarize.tool_choice,
            caps: &caps,
            fields: &fields.fields,
            cache_ttl: self.config.cache_ttl,
            dir: self.session.dir(),
        };
        let http = encode(&input, &self.conversation, summarize.attempts.reduced());
        let step = StepId { turn, step: 0 };
        self.launch(http, binding.provider.dialect, step, tokens)
    }

    /// A cut summary gets one shorter retry before the turn fails.
    pub(super) fn summary_done(
        &mut self,
        output: StepOutput,
        input_tokens: u64,
    ) -> Result<(), StoreError> {
        if output.is_length_overflow() {
            return self.summary_failed(&Failure::length_overflow());
        }
        let Some(binding) = self.binding().cloned() else {
            return Ok(());
        };
        let (usage, estimated) = response_usage(input_tokens, &output);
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
        let text = output.text();
        match output.stop {
            StepStop::Length { .. } => {
                let Some(summary) = self.turn.as_mut().and_then(|turn| turn.compaction.as_mut())
                else {
                    return Ok(());
                };
                if summary.shorter {
                    return self.end_with(&End::failed(
                        Reason::CompactionFailed,
                        "the summary reached the output limit twice".to_owned(),
                    ));
                }
                summary.shorter = true;
                self.send_summary()
            }
            StepStop::Refusal { message } | StepStop::Error { message } => {
                self.summary_refused(message, None)
            }
            _ if text.is_empty() => {
                self.summary_refused("the summary response has no text".to_owned(), None)
            }
            StepStop::End | StepStop::ToolUse => self.complete_summary(text),
        }
    }

    /// A summary request that got no summary is sent once more with tool
    /// calls turned off; after that the turn fails with `message`.
    fn summary_refused(&mut self, message: String, status: Option<u16>) -> Result<(), StoreError> {
        let Some(summarize) = self.turn.as_mut().and_then(|t| t.compaction.as_mut()) else {
            return Ok(());
        };
        if summarize.tool_choice == ToolChoice::None {
            return self.end_with(&End::Failed {
                kind: Reason::CompactionFailed,
                message,
                http_status: status,
            });
        }
        summarize.tool_choice = ToolChoice::None;
        self.send_summary()
    }

    /// A summary request attempt failed. Retryable failures are retried
    /// with the request's own budget. Overflow clears old results first,
    /// then halves the remaining span.
    pub(super) fn summary_failed(&mut self, failure: &Failure) -> Result<(), StoreError> {
        let failed = End::Failed {
            kind: Reason::CompactionFailed,
            message: failure.message.clone(),
            http_status: failure.status,
        };
        match failure.kind.clone() {
            FailureKind::Retryable(reason) => self.retry(failure, reason, false),
            FailureKind::Unreached => self.retry(failure, RetryReason::Network, false),
            FailureKind::Thinking(fix) => {
                if self.thinking_retry(fix, failure, false)? {
                    Ok(())
                } else {
                    self.end_with(&failed)
                }
            }
            FailureKind::Overflow => self.summary_overflow(failure, &failed),
            FailureKind::Refusal => self.summary_refused(failure.message.clone(), failure.status),
            FailureKind::Billing => {
                self.emit_rate_limited(RateLimitAction::Failing, failure);
                self.end_with(&failed)
            }
            FailureKind::Auth | FailureKind::Other => self.end_with(&failed),
        }
    }

    fn summary_overflow(&mut self, failure: &Failure, failed: &End) -> Result<(), StoreError> {
        let keep = self.keep_tool_results();
        let Some(summarize) = self.turn.as_mut().and_then(|t| t.compaction.as_mut()) else {
            return Ok(());
        };
        if !summarize.clear_results(&self.conversation, keep) {
            if summarize.halvings >= MAX_HALVINGS {
                return self.end_with(failed);
            }
            summarize.halvings += 1;
            summarize.dropped += summarize.sent().len().div_ceil(2);
            if summarize.sent().is_empty() {
                return self.complete_summary(TOO_LARGE.to_owned());
            }
        }
        let attempt = summarize.attempts.attempt + 1;
        self.emit_retrying(
            attempt,
            Duration::ZERO,
            RetryReason::ContextOverflow,
            failure,
            false,
        );
        self.send_summary()
    }

    fn retention(
        &self,
        binding: &Resolved,
        plan: &Summarize,
        replaces: ItemRange,
        summary: &str,
        notes: &[Item],
    ) -> (Vec<RetainedClientMessage>, u64) {
        let mut after = request_overhead(binding.provider.dialect, &self.system(), &self.tools);
        let tail = plan.tail;
        let reduced = matches!(plan.after, After::Resend { reduced: true });
        let none = HashSet::new();
        after.add(self.conversation.group_estimate(0..1, &none, reduced));
        after.add(self.conversation.group_estimate(
            tail..self.conversation.entries().len(),
            &none,
            reduced,
        ));
        for note in notes {
            after.add(Estimate::record(note, false));
        }
        let ceiling = self.ceiling(binding);
        let mut rendered = Estimate::default();
        rendered.bytes(compaction_text(replaces, summary, &[]).len() as u64);
        let remaining = ceiling.saturating_sub(after.tokens().saturating_add(rendered.tokens()));
        let budget = self
            .config
            .compaction
            .keep_user_tokens
            .min(ceiling / 4)
            .min(remaining);
        let retained_client_messages = self.conversation.retain_clients(
            tail,
            budget,
            self.session.summary().first_client_id(),
        );
        after.bytes(compaction_text(replaces, summary, &retained_client_messages).len() as u64);
        (retained_client_messages, after.tokens())
    }

    /// Rotates the transcript to a segment holding the summary and the
    /// tail, whose lines are copied from the active segment, reports the
    /// compaction and goes on.
    fn complete_summary(&mut self, summary: String) -> Result<(), StoreError> {
        let Some(binding) = self.binding().cloned() else {
            return Ok(());
        };
        let Some(turn) = self.turn.as_mut() else {
            return Ok(());
        };
        let Some(summarize) = turn.compaction.take() else {
            return Ok(());
        };
        let (number, turn_step, turn_usage) =
            (turn.number, turn.next_step.saturating_sub(1), turn.usage);
        let last_stop = turn.stop;
        let entries = self.conversation.entries();
        let ids = summarize
            .span
            .iter()
            .flat_map(Range::clone)
            .map(|index| entries[index].id);
        let replaces = ItemRange {
            from: ids.clone().min().unwrap_or_default(),
            to: ids.max().unwrap_or_default(),
        };
        let clears = self.conversation.clears_from(summarize.tail);
        let records: Vec<TailRecord> = entries[summarize.tail..]
            .iter()
            .map(|entry| TailRecord::Item {
                id: entry.id,
                line: entry.line,
            })
            .chain(clears.iter().cloned().map(TailRecord::Clear))
            .collect();
        let prepared = self.session.prepare_tail(records)?;
        let notes = self.context_delta(
            number,
            &prepared.represented,
            prepared.listener,
            self.session.summary().next_item_id() + 1,
        );
        let (retained_client_messages, tokens_after) =
            self.retention(&binding, &summarize, replaces, &summary, &notes);
        let rewritten = self.session.rewrite_prepared(
            NewCompaction {
                turn: number,
                replaces,
                summary,
                retained_client_messages,
                trigger: summarize.trigger,
                tokens_before: summarize.tokens_before,
                tokens_after,
                provider: binding.name.clone(),
                model: binding.model.clone(),
                turn_step,
                turn_stop: last_stop,
                turn_continuations: self.session.summary().turn_continuations(),
                turn_usage,
            },
            prepared,
        )?;
        let kept: HashSet<_> = entries[summarize.tail..]
            .iter()
            .map(|entry| entry.id)
            .collect();
        self.ledger.retain_windows(|id| kept.contains(&id));
        let item = rewritten.item.clone();
        self.conversation
            .rewritten(summarize.tail, rewritten, clears);
        self.accounting.reset();
        let context = self.context_usage(
            &binding,
            Projection {
                tokens: tokens_after,
                estimated: true,
            },
        );
        self.context = Some(context);
        self.send_state();
        self.emit(&Event::AgentCompacted(AgentCompacted {
            agent_id: self.sid.clone(),
            tokens_before: summarize.tokens_before,
            tokens_after,
            window: context.window,
            elision: Elision {
                cleared_tool_results: 0,
                summarized: Some(replaces),
            },
            trigger: summarize.trigger,
        }));
        self.emit_item(Item::Compaction(item));
        self.report_context(context);
        self.append_context(notes)?;
        self.after_compaction(summarize.after)
    }

    fn after_compaction(&mut self, after: After) -> Result<(), StoreError> {
        match after {
            After::Step => self.begin_step(),
            After::Resend { .. } => self.send_attempt(),
            After::EndTurn => self.end_with(&End::Completed),
        }
    }

    /// Starts a compact turn on a grant: its turn-start record, the answer
    /// to the request `id`, then a summarize whatever the projection.
    pub(super) fn start_compact(
        &mut self,
        id: String,
        instructions: Option<String>,
    ) -> Result<(), StoreError> {
        let number = self.open_turn(true)?;
        self.reply(ResFrame::ok(id, None));
        self.emit_state(SessionState::Running, None);
        self.emit(&Event::TurnStarted(TurnStarted {
            agent_id: self.sid.clone(),
            turn: number,
            cause: TurnCause::Compact,
            inputs: Vec::new(),
        }));
        let binding = match self.resolve_binding() {
            Ok(binding) => binding,
            Err(message) => {
                return self.end_with(&End::failed(Reason::ProviderUnavailable, message));
            }
        };
        self.bind(binding.clone());
        self.configure_attachments(&binding);
        let tokens_before = self.projected(&binding).tokens;
        self.summarize(
            CompactionTrigger::Manual,
            instructions,
            tokens_before,
            After::EndTurn,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{Dialect, Origin, Usage};
    use crate::provider::test_support;
    use crate::provider::{CLEARED_RESULT, Message};
    use crate::store::{Clear, CompactionRecord, Record, UserRecord};
    use crate::worker::conversation::tests::{assistant, conversation, result};

    fn user(id: u64, text: &str) -> Record {
        Record::User(UserRecord {
            told: crate::store::Told::default(),
            listener: None,
            for_step: None,
            continuation: None,
            at: String::new(),
            id,
            turn: 1,
            origin: Origin::Client,
            content: vec![StoredPart::Text { text: text.into() }],
            q: Vec::new(),
            child: None,
            child_turn: None,
        })
    }

    fn ids(conversation: &Conversation, span: &[Range<usize>]) -> Vec<u64> {
        span.iter()
            .flat_map(Range::clone)
            .map(|i| conversation.entries()[i].id)
            .collect()
    }

    #[test]
    fn the_tail_keeps_whole_groups_within_the_budget() {
        let records = [
            user(1, "context"),
            user(2, "go"),
            assistant(3, &[4, 5]),
            result(4, 4000),
            result(5, 4000),
            assistant(6, &[7]),
            result(7, 400),
            assistant(8, &[]),
        ];
        let conversation = conversation(&records);
        let (span, tail) = plan(&conversation, 600, false, false).expect("a span");
        assert_eq!(ids(&conversation, &span), [2, 3, 4, 5]);
        assert_eq!(conversation.entries()[tail].id, 6);
        let (span, tail) = plan(&conversation, 0, false, false).expect("a span");
        assert_eq!(ids(&conversation, &span), [2, 3, 4, 5, 6, 7]);
        assert_eq!(conversation.entries()[tail].id, 8);
    }

    #[test]
    fn inputs_after_the_last_assistant_item_stay_and_an_open_exchange_moves() {
        {
            let records = [
                user(1, "context"),
                user(2, "go"),
                assistant(3, &[4]),
                result(4, 10),
                user(5, "note"),
            ];
            let conversation = conversation(&records);
            let (span, tail) = plan(&conversation, 0, false, false).expect("a span");
            assert_eq!(ids(&conversation, &span), [2, 3, 4]);
            assert_eq!(conversation.entries()[tail].id, 5);
        }

        let records = [
            user(1, "context"),
            user(2, "go"),
            assistant(3, &[4]),
            result(4, 10),
        ];
        let conversation = conversation(&records);
        assert_eq!(plan(&conversation, 1_000_000, false, false), None);
        let (span, tail) = plan(&conversation, 0, false, false).expect("a span");
        assert_eq!(ids(&conversation, &span), [2]);
        assert_eq!(tail, 2);
        let (span, tail) = plan(&conversation, 1_000_000, true, false).expect("a span");
        assert_eq!(ids(&conversation, &span), [2, 3, 4]);
        assert_eq!(tail, 4);
    }

    /// The summary request found by rebuilding and re-estimating it after
    /// each dropped group.
    fn rebuilt(
        conversation: &Conversation,
        span: &[Range<usize>],
        mut dropped: usize,
        keep: usize,
        overhead: Estimate,
        instructions: Option<&str>,
        limit: u64,
    ) -> Option<(usize, Vec<Message>, u64)> {
        loop {
            let sent = span.get(dropped..).unwrap_or_default();
            let (Some(first), Some(last)) = (sent.first(), sent.last()) else {
                return None;
            };
            let candidates = conversation.clear_candidates(first.start..last.end);
            let cleared: HashSet<usize> = candidates[..candidates.len().saturating_sub(keep)]
                .iter()
                .copied()
                .collect();
            let mut estimate = overhead;
            estimate.add(conversation.estimate(0));
            let mut messages: Vec<Message> =
                conversation.messages().iter().take(1).cloned().collect();
            for index in sent.iter().flat_map(Range::clone) {
                let mut message = conversation.messages()[index].clone();
                if cleared.contains(&index) {
                    if let Message::ToolResult(result) = &mut message {
                        result.content = vec![StoredPart::Text {
                            text: CLEARED_RESULT.to_owned(),
                        }];
                    }
                    estimate.add(conversation.cleared_estimate(index));
                } else {
                    estimate.add(conversation.estimate(index));
                }
                messages.push(message);
            }
            let prompt = summary_prompt(dropped > 0, true, false, instructions);
            estimate.bytes(prompt.len() as u64);
            messages.push(Message::User(vec![StoredPart::Text { text: prompt }]));
            if estimate.tokens() <= limit {
                return Some((dropped, messages, estimate.tokens()));
            }
            dropped += 1;
        }
    }

    /// The context item, `groups` groups of user inputs and assistant items
    /// with one or two results of varied sizes, the first result cleared,
    /// then an assistant item.
    fn varied(groups: usize) -> Vec<Record> {
        let mut records = vec![user(1, "context")];
        let mut id = 2;
        for g in 0..groups {
            match g % 3 {
                0 => {
                    records.push(user(id, &"u".repeat(20 + g * 7 % 90)));
                    id += 1;
                }
                1 => {
                    records.push(assistant(id, &[id + 1, id + 2]));
                    records.push(result(id + 1, 50 + g * 37 % 400));
                    records.push(result(id + 2, 30 + g * 53 % 300));
                    id += 3;
                }
                _ => {
                    records.push(assistant(id, &[id + 1]));
                    records.push(result(id + 1, 100 + g * 61 % 500));
                    id += 2;
                }
            }
        }
        records.push(assistant(id, &[]));
        if groups > 1 {
            records.push(Record::Clear(Clear {
                at: String::new(),
                rewrite: 1,
                first: 4,
                items: vec![4],
            }));
        }
        records
    }

    #[test]
    fn planned_summary_requests_equal_the_ones_rebuilt_after_each_drop() {
        let mut overhead = Estimate::default();
        overhead.bytes(3_000);
        for groups in 1..=50 {
            let conversation = conversation(&varied(groups));
            let all = conversation.groups();
            assert_eq!(all.len(), groups + 1);
            let span = &all[..groups];
            let keep = groups % 3;
            let instructions = groups.is_multiple_of(2).then_some("Keep the file names.");
            let tail = span[groups - 1].end;
            let cleared = clearable(&conversation, 1..tail, keep);
            let cost = SpanCost::new(&conversation, span, tail, cleared.into_iter().collect())
                .expect("valid span");
            let rest = rest_estimate(&conversation, overhead, |dropped| {
                summary_prompt(dropped, true, false, instructions)
            });
            let from_scratch = |dropped, limit| {
                rebuilt(
                    &conversation,
                    span,
                    dropped,
                    keep,
                    overhead,
                    instructions,
                    limit,
                )
            };
            let limits = (0..groups)
                .filter_map(|dropped| from_scratch(dropped, u64::MAX))
                .map(|(_, _, tokens)| tokens)
                .chain([0]);
            for limit in limits {
                for start in [0, groups / 2, groups] {
                    let rebuilt = from_scratch(start, limit);
                    let planned = cost.fit(start, limit, rest);
                    let what = format!("{groups} groups from {start}, limit {limit}");
                    assert_eq!(
                        planned,
                        rebuilt
                            .as_ref()
                            .map(|&(dropped, _, tokens)| (dropped, tokens)),
                        "{what}"
                    );
                    let Some((dropped, expected, _)) = rebuilt else {
                        continue;
                    };
                    let prompt = [StoredPart::Text {
                        text: summary_prompt(dropped > 0, true, false, instructions),
                    }];
                    let messages = Messages::summary(
                        conversation.messages(),
                        &span[dropped..],
                        &cost.cleared,
                        &prompt,
                    )
                    .expect("valid groups");
                    for dialect in [Dialect::Anthropic, Dialect::Responses, Dialect::Chat] {
                        assert_eq!(
                            String::from_utf8(test_support::body(dialect, messages)),
                            String::from_utf8(test_support::body(
                                dialect,
                                Messages::new(&expected)
                            )),
                            "{what}, {dialect:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn planning_estimates_each_span_group_once() {
        let span: Vec<Range<usize>> = (1..=10_000).map(|i| i..i + 1).collect();
        let mut calls = 0;
        let from = sums(&span, |_| {
            calls += 1;
            let mut estimate = Estimate::default();
            estimate.bytes(400);
            estimate
        });
        assert_eq!(calls, 10_000);
        let cost = SpanCost {
            cleared: HashSet::new(),
            from,
        };
        let mut estimate = Estimate::default();
        estimate.bytes(4_000);
        let rest = Rest {
            whole: estimate,
            partial: estimate,
        };
        // The rest is 1,000 tokens and each group 100: 1,000 groups fit.
        assert_eq!(cost.fit(0, 101_000, rest), Some((9_000, 101_000)));
        assert_eq!(cost.fit(9_500, 101_000, rest), Some((9_500, 51_000)));
        assert_eq!(cost.fit(0, 999, rest), None);
    }

    #[test]
    fn a_span_of_compaction_items_alone_is_empty() {
        let compaction = Record::Compaction(CompactionRecord {
            represented: crate::store::Told::default(),
            at: String::new(),
            id: 9,
            turn: 1,
            replaces: ItemRange { from: 2, to: 8 },
            summary: "s".into(),
            retained_client_messages: Vec::new(),
            trigger: CompactionTrigger::Auto,
            tokens_before: 1,
            tokens_after: 1,
            provider: "p".into(),
            model: "m".into(),
            turn_continuations: 0,
            turn_stop: None,
            turn_step: 0,
            turn_usage: Usage::default(),
        });
        let records = [user(1, "context"), compaction, assistant(8, &[])];
        assert_eq!(plan(&conversation(&records), 0, false, false), None);
        let records = [user(1, "context"), user(2, "only input")];
        assert_eq!(plan(&conversation(&records), 0, false, false), None);
    }
}
