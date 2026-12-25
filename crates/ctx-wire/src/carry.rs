//! The carry builder: renders one agent's normalized event history into a
//! budgeted text replay so a different engine can pick the task up.
//!
//! The renderer is pure. It consumes already-loaded [`Event`]s plus a token
//! budget and returns the marker-wrapped replay together with an accounting
//! of everything elided. Turns are delimited by the agent's `turn.started`
//! events: each one opens the next turn for the agent's subsequent text and
//! tool events, and each queued `agent.input` belongs to the turn that
//! consumes it under the rule in [`crate::consume`]. Per turn it
//! renders the inputs (`agent.input`), the assistant's final text (final
//! `agent.text` snapshots), and one line per tool call. Under the session's
//! [`CarryOutput`] policy a `bash` line also carries the last lines of the
//! command's output; other tool output bodies and reasoning are never
//! rendered. Rendered text is charged one token per [`BYTES_PER_TOKEN`]
//! bytes of UTF-8 and degrades in ordered tiers until it fits: everything;
//! output tails dropped oldest-first; oversized messages trimmed to an
//! eighth of the budget around an elision marker; tool lines dropped from
//! all but the [`TAIL_TURNS`] most recent turns; older turns collapsed to
//! their input lines. Past the tiers, collapsed input lines drop
//! oldest-first, then the tail's tool lines oldest-first, and terminally
//! the per-message cap halves and re-applies until fit. The first input
//! and each tail turn's inputs and final text are never dropped, only
//! trimmed. Every tier past the first also renders a line pointing the
//! agent at the full record through `ctx history`. Budget arithmetic never
//! fails: under a pathological budget the structural floor (framing, the
//! history pointer, and each protected message's trimmed remnant) still
//! delivers, flagged as an overrun.

use std::collections::{HashMap, HashSet};
use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::consume::{self, Consumer};
use crate::wire::{Event, ToolFinished};

/// Once the degradation ladder reaches tool lines, they survive only in
/// this many most-recent turns; older turns then collapse around them.
pub const TAIL_TURNS: usize = 5;

/// The usable window assumed when the target adapter reports none:
/// conservative, below every supported engine's usable input budget, so
/// a blind carry cannot oversize the first post-switch turn.
pub const FALLBACK_WINDOW_TOKENS: u64 = 128_000;

/// A replay budget and the window figure it keyed off, so the caller
/// can log the assumption when the window was the fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CarryBudget {
    /// floor(fraction x window), in tokens.
    pub budget_tokens: u64,
    /// The usable-window figure the fraction applied to.
    pub window: u64,
    /// The window is the [`FALLBACK_WINDOW_TOKENS`] assumption, not an
    /// adapter report.
    pub fallback: bool,
}

/// Computes the replay budget from the session's `carry_budget`
/// fraction and the target adapter's usable-window answer; a `None`
/// answer falls back to [`FALLBACK_WINDOW_TOKENS`].
pub fn budget(fraction: f64, usable_window: Option<u64>) -> CarryBudget {
    let window = usable_window.unwrap_or(FALLBACK_WINDOW_TOKENS);
    CarryBudget {
        budget_tokens: scale(window, fraction),
        window,
        fallback: usable_window.is_none(),
    }
}

/// floor(`window` x `fraction`), saturating at the ends.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "token counts fit f64's integer range and out-of-range results clamp"
)]
fn scale(window: u64, fraction: f64) -> u64 {
    let scaled = (window as f64 * fraction).floor();
    if scaled >= u64::MAX as f64 {
        u64::MAX
    } else if scaled > 0.0 {
        scaled as u64
    } else {
        0
    }
}

/// Rendered UTF-8 bytes charged per token. Callers clamping to the room
/// left under an engine's input cap divide the room by this: a render
/// fitting floor(room / [`BYTES_PER_TOKEN`]) tokens charges at most room
/// bytes, and UTF-8 bytes bound characters.
pub const BYTES_PER_TOKEN: u64 = 3;

/// The per-message cap is the budget divided by this.
const CAP_DIVISOR: u64 = 8;

/// Bytes reserved inside a trimmed message for the elision marker.
const TRIM_RESERVE: usize = 48;

/// An output tail keeps at most this many of the output's last lines.
const OUTPUT_TAIL_LINES: usize = 10;

/// An output tail keeps at most this many bytes of those lines.
const OUTPUT_TAIL_BYTES: usize = 2048;

/// Opens an output tail under its tool line.
const OUTPUT_TAIL_MARKER: &str = "[output tail]";

const REPLAY_BEGIN: &str = "=== begin inherited context ===";
const REPLAY_END: &str = "=== end inherited context ===";
const REPLAY_LEAD: &str = "The transcript below is prior work on this task, \
    inherited from another agent. It is not your own memory.";

const BRIDGE_BEGIN: &str = "=== begin interim context ===";
const BRIDGE_END: &str = "=== end interim context ===";
const BRIDGE_LEAD: &str = "Since your last turn, the following happened: \
    another agent carried this task forward. The transcript below is that \
    agent's work, not your own memory.";

const PREAMBLE_CLOSE: &str =
    "the workspace already holds the resulting file state, so re-read whatever you need.";

/// Which command output a carry includes: the session's `carry_output`
/// policy.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CarryOutput {
    /// No command output.
    #[default]
    None,
    /// The last lines of each failed `bash` call.
    FailedTail,
    /// The last lines of every `bash` call with output.
    AllTail,
}

impl CarryOutput {
    fn omitted(self) -> &'static str {
        match self {
            Self::None => "Tool outputs are omitted",
            Self::FailedTail => "Tool outputs are omitted except the last lines of failed commands",
            Self::AllTail => "Tool outputs are omitted except the last lines of each command",
        }
    }
}

/// How the replay introduces itself to the receiving engine; recorded
/// on the delivery's `agent.carry` event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CarryFraming {
    /// A fresh native session receives the whole history as inherited
    /// prior work.
    Replay,
    /// A resumed native session receives only the events since it last
    /// ran; the caller slices the event log at that point.
    Bridge,
}

impl CarryFraming {
    fn begin(self) -> &'static str {
        match self {
            Self::Replay => REPLAY_BEGIN,
            Self::Bridge => BRIDGE_BEGIN,
        }
    }

    fn end(self) -> &'static str {
        match self {
            Self::Replay => REPLAY_END,
            Self::Bridge => BRIDGE_END,
        }
    }

    fn preamble(self, output: CarryOutput) -> String {
        let lead = match self {
            Self::Replay => REPLAY_LEAD,
            Self::Bridge => BRIDGE_LEAD,
        };
        format!("{lead} {}; {PREAMBLE_CLOSE}", output.omitted())
    }
}

/// What each degradation tier elided, for the delivery's `agent.carry`
/// event.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CarryElision {
    /// Command output tails dropped oldest-first, ahead of every other
    /// tier.
    pub output_tails_dropped: usize,
    /// Bytes of those tails as rendered, each tail's marker line
    /// included.
    pub output_tail_bytes: u64,
    /// Messages over the per-message cap in the delivered render.
    pub messages_trimmed: usize,
    /// Bytes cut from those messages.
    pub trimmed_bytes: u64,
    /// Tool lines dropped from turns older than the tail.
    pub old_tool_lines_dropped: usize,
    /// Bytes of those tool lines.
    pub old_tool_line_bytes: u64,
    /// Turns older than the tail that lost assistant text when
    /// collapsed to their input lines.
    pub turns_collapsed: usize,
    /// Bytes of the assistant text those turns lost.
    pub collapsed_bytes: u64,
    /// Collapsed input lines dropped oldest-first past the tiers.
    pub inputs_dropped: usize,
    /// Bytes of those input lines.
    pub input_bytes: u64,
    /// Tail tool lines dropped oldest-first past the tiers.
    pub tail_tool_lines_dropped: usize,
    /// Bytes of those tool lines.
    pub tail_tool_line_bytes: u64,
    /// Times the per-message cap halved in the terminal tier.
    pub cap_halvings: u32,
    /// The budget sat beneath the structural floor; the floor was
    /// delivered anyway.
    pub floor_overrun: bool,
}

impl From<CarryElision> for crate::wire::CarryElision {
    fn from(e: CarryElision) -> Self {
        Self {
            output_tails_dropped: count(e.output_tails_dropped),
            output_tail_bytes: e.output_tail_bytes,
            messages_trimmed: count(e.messages_trimmed),
            trimmed_bytes: e.trimmed_bytes,
            old_tool_lines_dropped: count(e.old_tool_lines_dropped),
            old_tool_line_bytes: e.old_tool_line_bytes,
            turns_collapsed: count(e.turns_collapsed),
            collapsed_bytes: e.collapsed_bytes,
            inputs_dropped: count(e.inputs_dropped),
            input_bytes: e.input_bytes,
            tail_tool_lines_dropped: count(e.tail_tool_lines_dropped),
            tail_tool_line_bytes: e.tail_tool_line_bytes,
            cap_halvings: e.cap_halvings,
            floor_overrun: e.floor_overrun,
        }
    }
}

/// A usize count as the wire carries it.
fn count(n: usize) -> u64 {
    u64::try_from(n).unwrap_or(u64::MAX)
}

/// The log range a carry renders, as its `agent.carry` event records
/// it; a carry that elides names it in its history pointer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CarryRange {
    /// The exclusive lower bound, a session log seq.
    pub after: u64,
    /// The inclusive upper bound, a session log seq.
    pub through: u64,
    /// The render opens with the fork-prefix snapshot.
    pub fork_prefix: bool,
}

impl CarryRange {
    /// The line telling the receiving agent where the full record of an
    /// elided carry is.
    fn pointer(self) -> String {
        let Self {
            after,
            through,
            fork_prefix,
        } = self;
        let command = if fork_prefix {
            format!(
                "ctx history --prefix for the inherited part, then ctx history --after {after} --through {through}"
            )
        } else {
            format!("ctx history --after {after} --through {through}")
        };
        format!(
            "Parts of this transcript were shortened to fit. Read the full record, tool results included, with: {command}"
        )
    }
}

/// A rendered replay and the accounting of what it elided.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Carry {
    /// The marker-wrapped replay; the caller appends the send's text.
    pub text: String,
    /// The rendered text's token charge.
    pub tokens: u64,
    pub elision: CarryElision,
}

/// Renders the given agent's history into a replay fitting the token
/// budget. `events` is the session log slice to render, each event with
/// its log seq - the whole log for a full replay, or only the events
/// since the target engine last ran for a bridge; events of other agents
/// and kinds the renderer does not consume are skipped. `output` selects
/// the command output tails the render carries. A render that does not fit whole opens, right
/// after its preamble, with a line pointing at `range` through `ctx
/// history`; the line belongs to the structural floor and counts
/// against the budget. Output is deterministic: identical events,
/// budget, policy, and range render byte-identical text.
pub fn render(
    events: &[(u64, Event)],
    agent_id: &str,
    budget: u64,
    framing: CarryFraming,
    output: CarryOutput,
    range: CarryRange,
) -> Carry {
    let msgs = collect(events, agent_id, output);
    let mut fitter = Fitter::new(msgs, budget, framing, output, range);
    let fit = fitter.tier_full()
        || fitter.drop_output_tails()
        || fitter.tier_trim()
        || fitter.tier_drop_old_tools()
        || fitter.tier_collapse()
        || fitter.drop_collapsed_inputs()
        || fitter.drop_tail_tools();
    if !fit {
        fitter.halve_caps();
    }
    fitter.finish()
}

/// One token per [`BYTES_PER_TOKEN`] rendered bytes, rounded up.
fn tokens(text: &str) -> u64 {
    byte_count(text.len()).div_ceil(BYTES_PER_TOKEN)
}

fn byte_count(bytes: usize) -> u64 {
    u64::try_from(bytes).unwrap_or(u64::MAX)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Input,
    Text,
    Tool,
}

/// One renderable message: an input, a final assistant text, or a tool
/// line, tagged with the turn it belongs to.
#[derive(Debug)]
struct Msg {
    turn: usize,
    kind: Kind,
    body: String,
    tool: Option<ToolLine>,
    /// The command output tail rendered under a tool line, marker line
    /// included.
    tail: Option<String>,
    alive: bool,
}

/// The pieces of a tool line, kept so a late `tool.finished` can
/// re-render it with its outcome.
#[derive(Debug)]
struct ToolLine {
    tool: String,
    salient: String,
}

impl ToolLine {
    fn render(&self, outcome: &Outcome) -> String {
        if self.salient.is_empty() {
            format!("[tool] {} -> {outcome}", self.tool)
        } else {
            format!("[tool] {}: {} -> {outcome}", self.tool, self.salient)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Outcome {
    Unknown,
    Ok,
    Failed,
    Exit(i64),
}

impl Outcome {
    /// A non-zero exit code, or with no exit code a false `ok`; an
    /// unfinished call has not failed.
    fn failed(self) -> bool {
        match self {
            Self::Exit(code) => code != 0,
            Self::Failed => true,
            Self::Ok | Self::Unknown => false,
        }
    }
}

impl fmt::Display for Outcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unknown => f.write_str("unknown"),
            Self::Ok => f.write_str("ok"),
            Self::Failed => f.write_str("failed"),
            Self::Exit(code) => write!(f, "exit {code}"),
        }
    }
}

fn outcome_of(finished: &ToolFinished) -> Outcome {
    let exit = finished
        .result
        .as_ref()
        .and_then(|r| r.get("exit_code"))
        .and_then(Value::as_i64);
    match exit {
        Some(code) => Outcome::Exit(code),
        None if finished.ok => Outcome::Ok,
        None => Outcome::Failed,
    }
}

/// The one argument a tool line shows, chosen by normalized tool name
/// with a generic fallback; newlines flatten so the line stays a line.
fn salient(tool: &str, args: &Value) -> String {
    const GENERIC: [&str; 8] = [
        "command",
        "file_path",
        "path",
        "pattern",
        "query",
        "url",
        "prompt",
        "description",
    ];
    let preferred: &[&str] = match tool {
        "bash" => &["command"],
        "edit" | "write" | "read" => &["file_path", "path"],
        "glob" | "grep" => &["pattern"],
        "web_search" => &["query"],
        "web_fetch" => &["url"],
        _ => &[],
    };
    for key in preferred.iter().copied().chain(GENERIC) {
        let Some(value) = args.get(key) else { continue };
        let text = match value {
            Value::Null => continue,
            Value::String(s) => s.clone(),
            other => other.to_string(),
        };
        return text.replace('\n', " ");
    }
    String::new()
}

/// Groups one agent's consumable events into turn-tagged messages. The
/// agent's `turn.started` events delimit turns: each opens the next turn
/// for the agent's subsequent text and tool events, and events before
/// the slice's first `turn.started` form the leading turn. `agent.input`
/// events are queued input: each belongs to the turn that consumes it
/// (see [`crate::consume`]) - so a mid-turn send tags forward past any
/// nudge turn and any turn that does not list it, an injected steer
/// stays with the turn it joined, and inputs no turn consumed form a
/// final turn of their own. Messages keep log order; only the turn tags
/// differ. `tool.output` and `tool.finished` pair by call id with the
/// most recent `tool.started` of that id, whichever agent made it, so a
/// later call reusing an id never rewrites an older line; an unpaired
/// start keeps its unknown outcome. Under an output policy other than
/// `none`, each `bash` line gets the tail its policy and output allow.
fn collect(events: &[(u64, Event)], agent_id: &str, output: CarryOutput) -> Vec<Msg> {
    let consumers = consume::consumers(events, agent_id);
    // The turn number each index sits in: the count of the agent's
    // `turn.started` events up to and including it.
    let mut turns_at = Vec::with_capacity(events.len());
    let mut started = 0;
    for (_, event) in events {
        if matches!(event, Event::TurnStarted(e) if e.agent_id == agent_id) {
            started += 1;
        }
        turns_at.push(started);
    }
    let mut msgs: Vec<Msg> = Vec::new();
    let mut calls: HashMap<String, usize> = HashMap::new();
    let mut outputs: HashMap<usize, CallOutput<'_>> = HashMap::new();
    let mut turn = 0;
    for (index, (_, event)) in events.iter().enumerate() {
        match event {
            Event::TurnStarted(e) if e.agent_id == agent_id => {
                turn += 1;
            }
            Event::AgentInput(e) if e.agent_id == agent_id => {
                let tagged = match consumers[index] {
                    Some(Consumer::Turn(at)) => turns_at[at],
                    Some(Consumer::Injected) => turn,
                    _ => started + 1,
                };
                msgs.push(Msg {
                    turn: tagged,
                    kind: Kind::Input,
                    body: format!("[input]\n{}", e.text),
                    tool: None,
                    tail: None,
                    alive: true,
                });
            }
            Event::AgentText(e) if e.agent_id == agent_id && e.r#final != Some(false) => {
                msgs.push(Msg {
                    turn,
                    kind: Kind::Text,
                    body: format!("[assistant]\n{}", e.text),
                    tool: None,
                    tail: None,
                    alive: true,
                });
            }
            Event::ToolStarted(e) if e.agent_id == agent_id => {
                let line = ToolLine {
                    tool: e.tool.clone(),
                    salient: salient(&e.tool, &e.args),
                };
                calls.insert(e.call_id.clone(), msgs.len());
                if output != CarryOutput::None && e.tool == "bash" {
                    outputs.insert(msgs.len(), CallOutput::default());
                }
                msgs.push(Msg {
                    turn,
                    kind: Kind::Tool,
                    body: line.render(&Outcome::Unknown),
                    tool: Some(line),
                    tail: None,
                    alive: true,
                });
            }
            Event::ToolStarted(e) => {
                calls.remove(&e.call_id);
            }
            Event::ToolOutput(e) => {
                if let Some(idx) = calls.get(&e.call_id)
                    && let Some(call) = outputs.get_mut(idx)
                {
                    call.chunks.push(&e.chunk);
                }
            }
            Event::ToolFinished(e) => {
                let Some(&idx) = calls.get(&e.call_id) else {
                    continue;
                };
                let outcome = outcome_of(e);
                if let Some(msg) = msgs.get_mut(idx)
                    && let Some(line) = &msg.tool
                {
                    msg.body = line.render(&outcome);
                }
                if let Some(call) = outputs.get_mut(&idx) {
                    call.failed = outcome.failed();
                    call.result = e
                        .result
                        .as_ref()
                        .and_then(|r| r.get("output"))
                        .and_then(Value::as_str);
                    call.error = e.error.as_deref();
                }
            }
            _ => {}
        }
    }
    for (idx, call) in outputs {
        if let Some(msg) = msgs.get_mut(idx) {
            msg.tail = call.tail(output);
        }
    }
    msgs
}

/// The output one `bash` call's events offer, borrowed from the log.
#[derive(Debug, Default)]
struct CallOutput<'a> {
    /// The call's `tool.finished` reported failure.
    failed: bool,
    /// The finished call's `result.output`, when a string.
    result: Option<&'a str>,
    /// The call's `tool.output` chunks in log order.
    chunks: Vec<&'a str>,
    /// The finished call's `error`.
    error: Option<&'a str>,
}

impl CallOutput<'_> {
    /// The tail block this call carries under the policy: the marker
    /// line, then the tail of the first output source present -
    /// `result.output`, the joined chunks, or for a failed call its
    /// error. `None` when the policy skips the call or the output is
    /// empty.
    fn tail(&self, policy: CarryOutput) -> Option<String> {
        let carried = match policy {
            CarryOutput::None => false,
            CarryOutput::FailedTail => self.failed,
            CarryOutput::AllTail => true,
        };
        if !carried {
            return None;
        }
        let joined;
        let text = if let Some(result) = self.result {
            result
        } else if !self.chunks.is_empty() {
            joined = self.chunks.concat();
            &joined
        } else if self.failed {
            self.error?
        } else {
            return None;
        };
        output_tail(text).map(|tail| format!("{OUTPUT_TAIL_MARKER}\n{tail}"))
    }
}

/// The last [`OUTPUT_TAIL_LINES`] lines of a command's output, then at
/// most the last [`OUTPUT_TAIL_BYTES`] bytes of those, cut forward to a
/// char boundary. One trailing newline is dropped first and each line
/// loses a trailing `\r`; empty output has no tail.
fn output_tail(text: &str) -> Option<String> {
    let text = text.strip_suffix('\n').unwrap_or(text);
    if text.is_empty() {
        return None;
    }
    let mut lines: Vec<&str> = text
        .rsplit('\n')
        .take(OUTPUT_TAIL_LINES)
        .map(|line| line.strip_suffix('\r').unwrap_or(line))
        .collect();
    lines.reverse();
    let tail = lines.join("\n");
    if tail.is_empty() {
        return None;
    }
    let start = ceil_boundary(&tail, tail.len().saturating_sub(OUTPUT_TAIL_BYTES));
    Some(tail[start..].to_owned())
}

/// Trim counts for one render pass.
#[derive(Debug, Clone, Copy, Default)]
struct TrimStats {
    messages: usize,
    bytes: u64,
}

/// Renders the alive messages, each tool line followed by its tail, under
/// an optional per-message token cap, wrapped in the framing markers and
/// preamble, with the history pointer, when given, as the first block
/// after the preamble.
fn render_text(
    msgs: &[Msg],
    cap_tokens: Option<u64>,
    framing: CarryFraming,
    preamble: &str,
    pointer: Option<&str>,
) -> (String, TrimStats) {
    let cap_bytes = cap_tokens
        .map(|t| usize::try_from(t.saturating_mul(BYTES_PER_TOKEN)).unwrap_or(usize::MAX));
    let mut trims = TrimStats::default();
    let mut blocks = vec![preamble.to_owned()];
    blocks.extend(pointer.map(str::to_owned));
    for msg in msgs.iter().filter(|m| m.alive) {
        let text = match &msg.tail {
            Some(tail) => format!("{}\n{tail}", msg.body),
            None => msg.body.clone(),
        };
        match cap_bytes {
            Some(cap) if text.len() > cap => {
                let (trimmed, cut) = trim_block(&text, cap);
                trims.messages += 1;
                trims.bytes += byte_count(cut);
                blocks.push(trimmed);
            }
            _ => blocks.push(text),
        }
    }
    let text = format!(
        "{}\n{}\n{}",
        framing.begin(),
        blocks.join("\n\n"),
        framing.end()
    );
    (text, trims)
}

/// Trims a message over the cap to head and tail around a marker stating
/// how many bytes were cut; under a cap too small for any content the
/// remnant is the marker alone.
fn trim_block(body: &str, cap_bytes: usize) -> (String, usize) {
    let keep = cap_bytes.saturating_sub(TRIM_RESERVE);
    let head_end = floor_boundary(body, keep / 2);
    let tail_target = body.len() - (keep - head_end).min(body.len());
    let tail_start = ceil_boundary(body, tail_target.max(head_end));
    let cut = tail_start - head_end;
    let trimmed = format!(
        "{}[... {cut} bytes trimmed ...]{}",
        &body[..head_end],
        &body[tail_start..]
    );
    (trimmed, cut)
}

fn floor_boundary(s: &str, mut i: usize) -> usize {
    if i >= s.len() {
        return s.len();
    }
    while !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

fn ceil_boundary(s: &str, mut i: usize) -> usize {
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i.min(s.len())
}

/// Walks the degradation ladder over one message list, re-rendering and
/// re-measuring after every step.
struct Fitter {
    msgs: Vec<Msg>,
    budget: u64,
    framing: CarryFraming,
    preamble: String,
    /// The history pointer line; it renders from the first tier past
    /// the full one, since every later tier elides something.
    pointer: String,
    show_pointer: bool,
    cap: Option<u64>,
    tail_start: usize,
    first_input: Option<usize>,
    text: String,
    trims: TrimStats,
    elision: CarryElision,
}

impl Fitter {
    fn new(
        msgs: Vec<Msg>,
        budget: u64,
        framing: CarryFraming,
        output: CarryOutput,
        range: CarryRange,
    ) -> Self {
        // Forward-tagged queued inputs make turn tags non-monotonic in
        // log order, so the turn count is the maximum tag, not the last.
        let turn_count = msgs.iter().map(|m| m.turn).max().map_or(0, |t| t + 1);
        let first_input = msgs.iter().position(|m| m.kind == Kind::Input);
        Self {
            msgs,
            budget,
            framing,
            preamble: framing.preamble(output),
            pointer: range.pointer(),
            show_pointer: false,
            cap: None,
            tail_start: turn_count.saturating_sub(TAIL_TURNS),
            first_input,
            text: String::new(),
            trims: TrimStats::default(),
            elision: CarryElision::default(),
        }
    }

    /// Re-renders under the current cap and reports whether it fits.
    fn refit(&mut self) -> bool {
        let pointer = self.show_pointer.then_some(self.pointer.as_str());
        let (text, trims) =
            render_text(&self.msgs, self.cap, self.framing, &self.preamble, pointer);
        self.text = text;
        self.trims = trims;
        tokens(&self.text) <= self.budget
    }

    /// Renders everything, measured without the pointer. When that does
    /// not fit, the pointer joins the render that every later tier
    /// measures.
    fn tier_full(&mut self) -> bool {
        if self.refit() {
            return true;
        }
        self.show_pointer = true;
        self.refit()
    }

    /// Drops output tails oldest-first until the render fits or none
    /// remain. Runs on the uncapped render, where each tail adds exactly
    /// its block plus the joining newline, so the tails to drop are the
    /// shortest oldest-first run whose bytes cover the render's excess
    /// over the budget.
    fn drop_output_tails(&mut self) -> bool {
        let budget_bytes = self.budget.saturating_mul(BYTES_PER_TOKEN);
        let mut excess = byte_count(self.text.len()).saturating_sub(budget_bytes);
        let mut dropped = false;
        for msg in &mut self.msgs {
            if excess == 0 {
                break;
            }
            let Some(tail) = msg.tail.take() else {
                continue;
            };
            let bytes = byte_count(tail.len());
            self.elision.output_tails_dropped += 1;
            self.elision.output_tail_bytes += bytes;
            excess = excess.saturating_sub(bytes.saturating_add(1));
            dropped = true;
        }
        dropped && self.refit()
    }

    fn tier_trim(&mut self) -> bool {
        self.cap = Some(self.budget / CAP_DIVISOR);
        self.refit()
    }

    fn tier_drop_old_tools(&mut self) -> bool {
        let tail_start = self.tail_start;
        for msg in &mut self.msgs {
            if msg.alive && msg.kind == Kind::Tool && msg.turn < tail_start {
                msg.alive = false;
                self.elision.old_tool_lines_dropped += 1;
                self.elision.old_tool_line_bytes += byte_count(msg.body.len());
            }
        }
        self.refit()
    }

    fn tier_collapse(&mut self) -> bool {
        let tail_start = self.tail_start;
        let mut collapsed: HashSet<usize> = HashSet::new();
        for msg in &mut self.msgs {
            if msg.alive && msg.kind == Kind::Text && msg.turn < tail_start {
                msg.alive = false;
                collapsed.insert(msg.turn);
                self.elision.collapsed_bytes += byte_count(msg.body.len());
            }
        }
        self.elision.turns_collapsed = collapsed.len();
        self.refit()
    }

    fn drop_collapsed_inputs(&mut self) -> bool {
        let candidates: Vec<usize> = self
            .msgs
            .iter()
            .enumerate()
            .filter(|&(i, m)| {
                m.alive
                    && m.kind == Kind::Input
                    && m.turn < self.tail_start
                    && Some(i) != self.first_input
            })
            .map(|(i, _)| i)
            .collect();
        for i in candidates {
            let Some(msg) = self.msgs.get_mut(i) else {
                continue;
            };
            msg.alive = false;
            self.elision.inputs_dropped += 1;
            self.elision.input_bytes += byte_count(msg.body.len());
            if self.refit() {
                return true;
            }
        }
        false
    }

    fn drop_tail_tools(&mut self) -> bool {
        let candidates: Vec<usize> = self
            .msgs
            .iter()
            .enumerate()
            .filter(|(_, m)| m.alive && m.kind == Kind::Tool)
            .map(|(i, _)| i)
            .collect();
        for i in candidates {
            let Some(msg) = self.msgs.get_mut(i) else {
                continue;
            };
            msg.alive = false;
            self.elision.tail_tool_lines_dropped += 1;
            self.elision.tail_tool_line_bytes += byte_count(msg.body.len());
            if self.refit() {
                return true;
            }
        }
        false
    }

    /// The terminal tier: halves the per-message cap until the render
    /// fits, or flags the structural-floor overrun and delivers anyway.
    fn halve_caps(&mut self) {
        loop {
            let cap = self.cap.unwrap_or(self.budget / CAP_DIVISOR);
            if cap == 0 {
                self.elision.floor_overrun = true;
                return;
            }
            self.cap = Some(cap / 2);
            self.elision.cap_halvings += 1;
            if self.refit() {
                return;
            }
        }
    }

    fn finish(mut self) -> Carry {
        self.elision.messages_trimmed = self.trims.messages;
        self.elision.trimmed_bytes = self.trims.bytes;
        let total = tokens(&self.text);
        Carry {
            text: self.text,
            tokens: total,
            elision: self.elision,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::{AgentInput, AgentSteered, Delivery, TurnStarted};

    fn input(text: &str) -> Event {
        Event::AgentInput(AgentInput {
            agent_id: "a1".to_owned(),
            text: text.to_owned(),
            ..AgentInput::default()
        })
    }

    fn listing(inputs: &[u64]) -> Event {
        Event::TurnStarted(TurnStarted {
            agent_id: "a1".to_owned(),
            nudge: false,
            inputs: Some(inputs.to_vec()),
        })
    }

    /// The turn tag of each input message, by text.
    fn input_turns(events: &[(u64, Event)]) -> Vec<(String, usize)> {
        collect(events, "a1", CarryOutput::None)
            .into_iter()
            .filter(|m| m.kind == Kind::Input)
            .map(|m| (m.body.trim_start_matches("[input]\n").to_owned(), m.turn))
            .collect()
    }

    #[test]
    fn an_injected_steer_is_tagged_with_the_turn_it_joined() {
        // A fork-prefix snapshot's shape: input(2) turn[2](3)
        // steered-injected(4) input(5) input(7) turn[7](8).
        let with_steer = vec![
            (2, input("one")),
            (3, listing(&[2])),
            (
                4,
                Event::AgentSteered(AgentSteered {
                    agent_id: "a1".to_owned(),
                    delivery: Delivery::Injected,
                    text: "join in".to_owned(),
                }),
            ),
            (5, input("join in")),
            (7, input("two")),
            (8, listing(&[7])),
        ];
        assert_eq!(
            input_turns(&with_steer),
            vec![
                ("one".to_owned(), 1),
                ("join in".to_owned(), 1),
                ("two".to_owned(), 2),
            ]
        );
        // Without its accept record the same input reads as never
        // consumed and forms a trailing turn of its own.
        let without: Vec<(u64, Event)> = with_steer
            .into_iter()
            .filter(|(_, e)| !matches!(e, Event::AgentSteered(_)))
            .collect();
        assert_eq!(input_turns(&without)[1], ("join in".to_owned(), 3));
    }
}
