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

use super::conversation::Conversation;
use super::step::{Attempts, Resolved, encode, response_usage};
use super::turn::End;
use super::{Turn, Worker};
use crate::prompt::{TOO_LARGE, summary_prompt};
use crate::protocol::{
    AgentCompacted, CompactionTrigger, Elision, Event, ItemRange, Log, LogLevel, RateLimitAction,
    Reason, ResFrame, RetryReason, SessionState, SessionStateChanged, TurnCause, TurnStarted,
    UsageReport,
};
use crate::provider::{
    CLEARED_RESULT, Estimate, Failure, FailureKind, Message, Projection, RequestInput, StepId,
    StepOutput, StepStop, ToolChoice, ceiling, compaction_text, request_overhead,
};
use crate::store::{
    Item, NewCompaction, Record, StateRecord, StoreError, StoredPart, TailRecord, Totals,
};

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
    Resend,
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
    /// Groups of `span` the request leaves out, oldest first.
    dropped: usize,
    /// The estimates the request is planned from.
    cost: SpanCost,
    halvings: u32,
    tool_choice: ToolChoice,
    pub(super) attempts: Attempts,
    after: After,
}

impl Summarize {
    /// The span groups the request carries.
    fn sent(&self) -> &[Range<usize>] {
        self.span.get(self.dropped..).unwrap_or_default()
    }
}

/// The estimates of a summary span's groups, oldest first, made once per
/// summarize.
#[derive(Debug)]
struct SpanCost {
    /// Entry `d` sums the estimates of the groups from `d` on; the last
    /// entry is the empty sum.
    from: Vec<Estimate>,
}

impl SpanCost {
    /// Calls `estimate` once per group of `span`.
    fn new(span: &[Range<usize>], mut estimate: impl FnMut(&Range<usize>) -> Estimate) -> Self {
        let mut from = vec![Estimate::default(); span.len() + 1];
        for (at, group) in span.iter().enumerate().rev() {
            let mut sum = estimate(group);
            sum.add(from[at + 1]);
            from[at] = sum;
        }
        Self { from }
    }

    /// The fewest groups, at least `dropped`, the request leaves out, oldest
    /// first, for its estimate to be `limit` tokens or less, and that
    /// estimate. `rest` is the estimate of the rest of the request when it
    /// leaves no group out, then when it leaves some out. `None` when it
    /// fits only without any group.
    fn fit(&self, dropped: usize, limit: u64, rest: [Estimate; 2]) -> Option<(usize, u64)> {
        let groups = self.from.len().saturating_sub(1);
        (dropped..groups).find_map(|left_out| {
            let mut estimate = rest[usize::from(left_out > 0)];
            estimate.add(self.from[left_out]);
            let tokens = estimate.tokens();
            (tokens <= limit).then_some((left_out, tokens))
        })
    }
}

/// The span's tool results a summary request clears: every one the model
/// has read but the newest `keep`.
fn span_cleared(conversation: &Conversation, span: &[Range<usize>], keep: usize) -> HashSet<usize> {
    let range = span.first().map_or(0, |g| g.start)..span.last().map_or(0, |g| g.end);
    let candidates = conversation.clear_candidates(range);
    candidates[..candidates.len().saturating_sub(keep)]
        .iter()
        .copied()
        .collect()
}

/// A span group's estimate as a summary request renders it, with the
/// results in `cleared` cleared.
fn group_estimate(
    conversation: &Conversation,
    group: &Range<usize>,
    cleared: &HashSet<usize>,
) -> Estimate {
    let mut estimate = Estimate::default();
    for index in group.clone() {
        estimate.add(if cleared.contains(&index) {
            conversation.cleared_estimate(index)
        } else {
            conversation.estimate(index)
        });
    }
    estimate
}

/// The estimate of a summary request without its span groups: the
/// overhead, the context item and the summary prompt, for a request that
/// leaves no group out, then for one that leaves some out.
fn rest_estimates(
    conversation: &Conversation,
    overhead: Estimate,
    instructions: Option<&str>,
) -> [Estimate; 2] {
    [false, true].map(|dropped| {
        let mut estimate = overhead;
        estimate.add(conversation.estimate(0));
        estimate.bytes(summary_prompt(dropped, instructions).len() as u64);
        estimate
    })
}

/// The summary request's messages: the context item, the span groups from
/// `dropped` on with the results in `cleared` cleared, then the summary
/// prompt.
fn summary_messages(
    conversation: &Conversation,
    span: &[Range<usize>],
    dropped: usize,
    cleared: &HashSet<usize>,
    instructions: Option<&str>,
) -> Vec<Message> {
    let mut messages: Vec<Message> = conversation.messages().iter().take(1).cloned().collect();
    for index in span.iter().skip(dropped).flat_map(Range::clone) {
        let mut message = conversation.messages()[index].clone();
        if cleared.contains(&index)
            && let Message::ToolResult(result) = &mut message
        {
            result.content = vec![StoredPart::Text {
                text: CLEARED_RESULT.to_owned(),
            }];
        }
        messages.push(message);
    }
    let prompt = summary_prompt(dropped > 0, instructions);
    messages.push(Message::User(vec![StoredPart::Text { text: prompt }]));
    messages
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
) -> Option<(Vec<Range<usize>>, usize)> {
    let items = conversation.items();
    let groups = conversation.groups();
    let starts_with = |g: &Range<usize>, assistant: bool| match &items[g.start] {
        Item::Assistant(_) => assistant,
        Item::User(_) => !assistant,
        Item::ToolResult(_) | Item::Compaction(_) => false,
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
    let tokens = |g: &Range<usize>| {
        let mut estimate = Estimate::default();
        for index in g.clone() {
            estimate.add(conversation.estimate(index));
        }
        estimate.tokens()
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
        .all(|g| matches!(items[g.start], Item::Compaction(_)))
    {
        return None;
    }
    let tail = groups.get(start).map_or(items.len(), |g| g.start);
    Some((span, tail))
}

impl Worker {
    /// The compaction pass before a step. Returns whether the step starts
    /// now; otherwise a summarize runs first and starts it.
    pub(super) fn before_step(&mut self) -> Result<bool, StoreError> {
        let Some(binding) = self.binding().cloned() else {
            return Ok(true);
        };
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
        let all = self.conversation.items().len();
        let candidates = self.conversation.clear_candidates(0..all);
        let cleared = &candidates[..candidates.len().saturating_sub(keep)];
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
            .map(|&index| self.conversation.items()[index].id())
            .collect();
        let first = ids.iter().copied().min().unwrap_or_default();
        let count = u32::try_from(ids.len()).unwrap_or(u32::MAX);
        let clear = self.session.append_clear(first, ids)?;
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
        let Some((span, tail)) = plan(&self.conversation, budget, open) else {
            self.emit(&Event::Log(Log {
                level: LogLevel::Info,
                message: NOTHING_TO_COMPACT.to_owned(),
            }));
            return self.after_compaction(after);
        };
        let cleared = span_cleared(&self.conversation, &span, self.keep_tool_results());
        let cost = SpanCost::new(&span, |group| {
            group_estimate(&self.conversation, group, &cleared)
        });
        if let Some(turn) = &mut self.turn {
            turn.compaction = Some(Box::new(Summarize {
                trigger,
                instructions,
                tokens_before,
                span,
                tail,
                dropped: 0,
                cost,
                halvings: 0,
                tool_choice: ToolChoice::Auto,
                attempts: Attempts::new(),
                after,
            }));
        }
        self.send_summary(true)
    }

    /// Sends the summary request, its oldest groups left out until it fits
    /// the window with room to answer. When none fits, the summary is a
    /// fixed text and no request is sent.
    pub(super) fn send_summary(&mut self, counted: bool) -> Result<(), StoreError> {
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
        let Some(summarize) = self.turn.as_ref().and_then(|t| t.compaction.as_deref()) else {
            return Ok(());
        };
        let instructions = summarize.instructions.as_deref();
        let rest = rest_estimates(&self.conversation, overhead, instructions);
        let Some((dropped, tokens)) = summarize.cost.fit(summarize.dropped, limit, rest) else {
            return self.complete_summary(TOO_LARGE.to_owned());
        };
        let cleared = span_cleared(
            &self.conversation,
            &summarize.span,
            self.keep_tool_results(),
        );
        let messages = summary_messages(
            &self.conversation,
            &summarize.span,
            dropped,
            &cleared,
            instructions,
        );
        let tool_choice = summarize.tool_choice;
        if let Some(summarize) = self.turn.as_mut().and_then(|t| t.compaction.as_mut()) {
            summarize.dropped = dropped;
        }
        let input = RequestInput {
            provider: &binding.provider,
            name: &binding.name,
            cred: binding.cred,
            model: &binding.model,
            session: &self.sid,
            system: &system,
            messages: &messages,
            tools: &self.tools,
            tool_choice,
            caps: &caps,
            fields: &fields.fields,
            cache_ttl: self.config.cache_ttl,
            dir: self.session.dir(),
        };
        let http = encode(&input);
        let step = StepId { turn, step: 0 };
        self.launch(http, binding.provider.dialect, step, tokens, counted)
    }

    /// A summary response completed. Its text is the summary; with no text,
    /// or a refusal or error stop, it is asked for once more with tool
    /// calls turned off. Output that ends at the length limit with nothing
    /// in it is an overflow.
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
            StepStop::Refusal { message } | StepStop::Error { message } => {
                self.summary_refused(message, None)
            }
            _ if text.is_empty() => {
                self.summary_refused("the summary response has no text".to_owned(), None)
            }
            StepStop::End | StepStop::ToolUse | StepStop::Length { .. } => {
                self.complete_summary(text)
            }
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
        self.send_summary(false)
    }

    /// A summary request attempt failed. Retryable failures are retried
    /// with the request's own budget; an overflow sends it again with half
    /// of the remaining span left out.
    pub(super) fn summary_failed(&mut self, failure: &Failure) -> Result<(), StoreError> {
        let failed = End::Failed {
            kind: Reason::CompactionFailed,
            message: failure.message.clone(),
            http_status: failure.status,
        };
        match failure.kind.clone() {
            FailureKind::Retryable(reason) => self.retry(failure, reason, false),
            FailureKind::Thinking(mode) => {
                if self.thinking_retry(mode, false)? {
                    Ok(())
                } else {
                    self.end_with(&failed)
                }
            }
            FailureKind::Overflow => self.summary_overflow(&failed),
            FailureKind::Refusal => self.summary_refused(failure.message.clone(), failure.status),
            FailureKind::Billing => {
                self.emit_rate_limited(RateLimitAction::Failing, failure);
                self.end_with(&failed)
            }
            FailureKind::Auth | FailureKind::Other => self.end_with(&failed),
        }
    }

    fn summary_overflow(&mut self, failed: &End) -> Result<(), StoreError> {
        let Some(summarize) = self.turn.as_mut().and_then(|t| t.compaction.as_mut()) else {
            return Ok(());
        };
        if summarize.halvings >= MAX_HALVINGS {
            return self.end_with(failed);
        }
        summarize.halvings += 1;
        summarize.dropped += summarize.sent().len().div_ceil(2);
        if summarize.sent().is_empty() {
            return self.complete_summary(TOO_LARGE.to_owned());
        }
        let attempt = summarize.attempts.attempt + 1;
        self.emit_retrying(attempt, Duration::ZERO, RetryReason::ContextOverflow, false);
        self.send_summary(false)
    }

    /// Rotates the transcript to a segment holding the summary and the
    /// tail, reports the compaction and goes on.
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
        let items = self.conversation.items();
        let ids = summarize
            .span
            .iter()
            .flat_map(Range::clone)
            .map(|index| items[index].id());
        let replaces = ItemRange {
            from: ids.clone().min().unwrap_or_default(),
            to: ids.max().unwrap_or_default(),
        };
        let tail: Vec<Item> = items[summarize.tail..].to_vec();
        let clears = self.conversation.clears_from(summarize.tail);
        let mut after = request_overhead(binding.provider.dialect, &self.system(), &self.tools);
        after.add(self.conversation.estimate(0));
        for index in summarize.tail..items.len() {
            after.add(self.conversation.estimate(index));
        }
        after.bytes(compaction_text(replaces, &summary).len() as u64);
        let tokens_after = after.tokens();
        let records: Vec<TailRecord> = tail
            .iter()
            .cloned()
            .map(TailRecord::Item)
            .chain(clears.iter().cloned().map(TailRecord::Clear))
            .collect();
        let item = self.session.rewrite(
            NewCompaction {
                turn: number,
                replaces,
                summary,
                trigger: summarize.trigger,
                tokens_before: summarize.tokens_before,
                tokens_after,
                provider: binding.name.clone(),
                model: binding.model.clone(),
                turn_step,
                turn_usage,
            },
            records,
        )?;
        let mut segment = vec![
            Record::User(self.session.context_item().clone()),
            Record::Compaction(item.clone()),
        ];
        segment.extend(tail.into_iter().map(Record::from));
        segment.extend(clears.into_iter().map(Record::Clear));
        self.conversation = Conversation::from_records(self.session.dir(), &segment);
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
        self.after_compaction(summarize.after)
    }

    fn after_compaction(&mut self, after: After) -> Result<(), StoreError> {
        match after {
            After::Step => self.begin_step(),
            After::Resend => self.send_attempt(false),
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
        let summary = self.session.summary();
        let number = summary.turn() + 1;
        let totals = summary.totals();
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
            compact: true,
            wake: true,
        })?;
        self.turn = Some(Turn::new(number, self.limits.turn_max_s));
        self.settle();
        self.send_state();
        self.reply(ResFrame::ok(id, None));
        self.emit(&Event::SessionState(SessionStateChanged {
            state: SessionState::Running,
            reason: None,
        }));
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
    use crate::protocol::{Origin, Usage};
    use crate::store::{Clear, CompactionRecord, UserRecord};
    use crate::worker::conversation::tests::{assistant, conversation, result};

    fn user(id: u64, text: &str) -> Record {
        Record::User(UserRecord {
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
            .map(|i| conversation.items()[i].id())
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
        let (span, tail) = plan(&conversation, 600, false).expect("a span");
        assert_eq!(ids(&conversation, &span), [2, 3, 4, 5]);
        assert_eq!(conversation.items()[tail].id(), 6);
        let (span, tail) = plan(&conversation, 0, false).expect("a span");
        assert_eq!(ids(&conversation, &span), [2, 3, 4, 5, 6, 7]);
        assert_eq!(conversation.items()[tail].id(), 8);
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
            let (span, tail) = plan(&conversation, 0, false).expect("a span");
            assert_eq!(ids(&conversation, &span), [2, 3, 4]);
            assert_eq!(conversation.items()[tail].id(), 5);
        }

        let records = [
            user(1, "context"),
            user(2, "go"),
            assistant(3, &[4]),
            result(4, 10),
        ];
        let conversation = conversation(&records);
        assert_eq!(plan(&conversation, 1_000_000, false), None);
        let (span, tail) = plan(&conversation, 0, false).expect("a span");
        assert_eq!(ids(&conversation, &span), [2]);
        assert_eq!(tail, 2);
        let (span, tail) = plan(&conversation, 1_000_000, true).expect("a span");
        assert_eq!(ids(&conversation, &span), [2, 3, 4]);
        assert_eq!(tail, 4);
    }

    /// The summary request a loop builds that drops one group at a time
    /// and estimates and builds the whole request again after each drop:
    /// the groups left out, the messages and the estimate.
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
            let prompt = summary_prompt(dropped > 0, instructions);
            estimate.bytes(prompt.len() as u64);
            messages.push(Message::User(vec![StoredPart::Text { text: prompt }]));
            if estimate.tokens() <= limit {
                return Some((dropped, messages, estimate.tokens()));
            }
            dropped += 1;
        }
    }

    /// The summary request as `send_summary` plans and builds it.
    fn planned(
        conversation: &Conversation,
        span: &[Range<usize>],
        dropped: usize,
        keep: usize,
        overhead: Estimate,
        instructions: Option<&str>,
        limit: u64,
    ) -> Option<(usize, Vec<Message>, u64)> {
        let cleared = span_cleared(conversation, span, keep);
        let cost = SpanCost::new(span, |group| group_estimate(conversation, group, &cleared));
        let rest = rest_estimates(conversation, overhead, instructions);
        let (dropped, tokens) = cost.fit(dropped, limit, rest)?;
        let messages = summary_messages(conversation, span, dropped, &cleared, instructions);
        Some((dropped, messages, tokens))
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
            let instructions = (groups % 2 == 0).then_some("Keep the file names.");
            let request = |dropped, limit| {
                let rebuilt = rebuilt(
                    &conversation,
                    span,
                    dropped,
                    keep,
                    overhead,
                    instructions,
                    limit,
                );
                let planned = planned(
                    &conversation,
                    span,
                    dropped,
                    keep,
                    overhead,
                    instructions,
                    limit,
                );
                (rebuilt, planned)
            };
            let limits = (0..groups)
                .filter_map(|dropped| request(dropped, u64::MAX).0)
                .map(|(_, _, tokens)| tokens)
                .chain([0]);
            for limit in limits {
                for start in [0, groups / 2, groups] {
                    let (rebuilt, planned) = request(start, limit);
                    assert_eq!(
                        planned, rebuilt,
                        "{groups} groups from {start}, limit {limit}"
                    );
                }
            }
        }
    }

    #[test]
    fn planning_estimates_each_span_group_once() {
        let span: Vec<Range<usize>> = (1..=10_000).map(|i| i..i + 1).collect();
        let mut calls = 0;
        let cost = SpanCost::new(&span, |_| {
            calls += 1;
            let mut estimate = Estimate::default();
            estimate.bytes(400);
            estimate
        });
        assert_eq!(calls, 10_000);
        let mut rest = Estimate::default();
        rest.bytes(4_000);
        // The rest is 1,000 tokens and each group 100: 1,000 groups fit.
        assert_eq!(cost.fit(0, 101_000, [rest, rest]), Some((9_000, 101_000)));
        assert_eq!(
            cost.fit(9_500, 101_000, [rest, rest]),
            Some((9_500, 51_000))
        );
        assert_eq!(cost.fit(0, 999, [rest, rest]), None);
    }

    #[test]
    fn a_span_of_compaction_items_alone_is_empty() {
        let compaction = Record::Compaction(CompactionRecord {
            at: String::new(),
            id: 9,
            turn: 1,
            replaces: ItemRange { from: 2, to: 8 },
            summary: "s".into(),
            trigger: CompactionTrigger::Auto,
            tokens_before: 1,
            tokens_after: 1,
            provider: "p".into(),
            model: "m".into(),
            turn_step: 0,
            turn_usage: Usage::default(),
        });
        let records = [user(1, "context"), compaction, assistant(8, &[])];
        assert_eq!(plan(&conversation(&records), 0, false), None);
        let records = [user(1, "context"), user(2, "only input")];
        assert_eq!(plan(&conversation(&records), 0, false), None);
    }
}
