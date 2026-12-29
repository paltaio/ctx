//! Helpers used by more than one adapter: JSON-RPC frames, terminal
//! output lines, per-turn usage, tool names, and dates.

use std::time::{SystemTime, UNIX_EPOCH};

use ctx_engine::{StopCause, TurnEnd, TurnOutcome, TurnSpec, TurnUsage};
use ctx_wire::wire::{CarryDelivery, Event};
use serde_json::{Map, Value, json};

pub(crate) fn set_stop(outcome: &mut TurnOutcome, cause: StopCause) {
    outcome.end = Some(match cause {
        StopCause::Completed => TurnEnd::Completed,
        StopCause::Interrupted => TurnEnd::Interrupted,
        _ => TurnEnd::Failed,
    });
    outcome.stop_cause = Some(cause);
}

pub(crate) fn clear_stop(outcome: &mut TurnOutcome) {
    outcome.end = None;
    outcome.stop_cause = None;
}

/// Output from the turn's own stream, retained across message and tool boundaries.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum Reply {
    #[default]
    Empty,
    ToolOnly,
    Text,
}

impl Reply {
    pub(crate) fn observe(&mut self, events: &[Event]) {
        for event in events {
            match event {
                Event::AgentText(text) => self.text(&text.text),
                Event::ToolStarted(_) => self.tool(),
                _ => {}
            }
        }
    }

    pub(crate) fn text(&mut self, text: &str) {
        if !text.trim().is_empty() {
            *self = Self::Text;
        }
    }

    pub(crate) fn tool(&mut self) {
        if *self == Self::Empty {
            *self = Self::ToolOnly;
        }
    }

    pub(crate) fn cause(self) -> StopCause {
        match self {
            Self::Empty => StopCause::EmptyReply,
            Self::ToolOnly | Self::Text => StopCause::Completed,
        }
    }
}

/// Shared stop reasons on ACP and Grok's exec stream. Each drive checks
/// for an empty reply once its pending work has settled.
pub(crate) fn model_stop(reason: Option<&str>) -> StopCause {
    match reason {
        Some("end_turn") => StopCause::Completed,
        Some("max_tokens") => StopCause::OutputLimit,
        Some("refusal") => StopCause::Refusal,
        Some("max_turn_requests") => StopCause::MaxTurns,
        Some("cancelled") => StopCause::Interrupted,
        _ => StopCause::Unknown,
    }
}

/// The engine-switch carry of a turn whose prompt goes out some time after
/// its process started, so the parser is the one to tell when.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum PromptCarry {
    #[default]
    None,
    /// It rides a prompt the engine does not have yet.
    Owed,
    Reported,
}

impl PromptCarry {
    pub(crate) fn of(t: &TurnSpec) -> Self {
        if t.carry.is_some() {
            Self::Owed
        } else {
            Self::None
        }
    }

    /// Whether the turn has a carry to report.
    pub(crate) fn reports(self) -> bool {
        self != Self::None
    }

    /// The report, once: called when the engine has the prompt.
    pub(crate) fn deliver(&mut self) -> Option<CarryDelivery> {
        (*self == Self::Owed).then(|| {
            *self = Self::Reported;
            CarryDelivery::Prompt
        })
    }
}

/// One JSON-RPC frame as a wire line.
pub(crate) fn frame(id: Option<u64>, method: &str, params: Option<Value>) -> String {
    let mut msg = Map::new();
    msg.insert("jsonrpc".to_owned(), json!("2.0"));
    if let Some(id) = id {
        msg.insert("id".to_owned(), json!(id));
    }
    msg.insert("method".to_owned(), json!(method));
    if let Some(params) = params {
        msg.insert("params".to_owned(), params);
    }
    Value::Object(msg).to_string()
}

/// Drops ANSI escape sequences: CSI runs through their final byte, OSC
/// runs through BEL or ST, and lone two-byte escapes.
pub(crate) fn strip_ansi(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut chars = line.chars();
    while let Some(c) = chars.next() {
        if c != '\u{1b}' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('[') => {
                for c in chars.by_ref() {
                    if ('\u{40}'..='\u{7e}').contains(&c) {
                        break;
                    }
                }
            }
            Some(']') => {
                let mut last = '\0';
                for c in chars.by_ref() {
                    if c == '\u{7}' || (last == '\u{1b}' && c == '\\') {
                        break;
                    }
                    last = c;
                }
            }
            _ => {}
        }
    }
    out
}

/// Splits complete lines off an exec output buffer, ANSI-stripped and
/// trimmed.
pub(crate) fn drain_lines(buf: &mut Vec<u8>) -> Vec<String> {
    let mut lines = Vec::new();
    while let Some(pos) = buf.iter().position(|b| *b == b'\n') {
        let line: Vec<u8> = buf.drain(..=pos).collect();
        let line = String::from_utf8_lossy(&line);
        let line = strip_ansi(line.trim());
        lines.push(line.trim().to_owned());
    }
    lines
}

/// The verification URL on one banner line: the first `https://` token.
pub(crate) fn verification_url(line: &str) -> Option<String> {
    let at = line.find("https://")?;
    let url = line[at..].split_whitespace().next()?;
    Some(url.trim_end_matches(['.', ',', ')']).to_owned())
}

pub(crate) fn now_unix_secs() -> i64 {
    let since_epoch = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    i64::try_from(since_epoch.as_secs()).unwrap_or(i64::MAX)
}

/// A proleptic Gregorian date to days since 1970-01-01 (Howard
/// Hinnant's `days_from_civil`).
pub(crate) fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = year.div_euclid(400);
    let yoe = year - era * 400;
    let mp = if month > 2 { month - 3 } else { month + 9 };
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Parses an RFC 3339 UTC `Z` instant with an optional fractional
/// part (`2027-01-02T03:04:05.123456789Z`) to unix seconds. The value
/// is engine-written, so the parse checks field ranges but trusts the
/// rest: the fraction is dropped unexamined and a calendar-impossible
/// day still converts. An unreadable expiry reads as not lapsed, like
/// an undecodable JWT claim in the codex file.
pub(crate) fn rfc3339_secs(value: &str) -> Option<i64> {
    let value = value.strip_suffix('Z')?;
    let (date, time) = value.split_once('T')?;
    let time = time.split_once('.').map_or(time, |(whole, _)| whole);
    let mut date_parts = date.split('-');
    let year: i64 = date_parts.next()?.parse().ok()?;
    let month: i64 = date_parts.next()?.parse().ok()?;
    let day: i64 = date_parts.next()?.parse().ok()?;
    let mut time_parts = time.split(':');
    let hour: i64 = time_parts.next()?.parse().ok()?;
    let minute: i64 = time_parts.next()?.parse().ok()?;
    let second: i64 = time_parts.next()?.parse().ok()?;
    if date_parts.next().is_some()
        || time_parts.next().is_some()
        || !(1..=12).contains(&month)
        || !(1..=31).contains(&day)
        || !(0..24).contains(&hour)
        || !(0..60).contains(&minute)
        || !(0..=60).contains(&second)
    {
        return None;
    }
    Some(days_from_civil(year, month, day) * 86_400 + hour * 3_600 + minute * 60 + second)
}

/// Whether a deny entry is a bare tool name: `[A-Za-z][A-Za-z0-9_]*`.
pub(crate) fn is_bare_tool_name(entry: &str) -> bool {
    let mut chars = entry.chars();
    chars
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic())
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// One turn's usage from the session's reported totals and the totals
/// at the previous settled turn: the field-wise difference. With no
/// baseline, or when any reported figure or the uncached part of the
/// input is lower than the baseline's (the engine restarted its count),
/// the report is taken whole. A cost on the report with none on the
/// baseline is taken whole too. A cached part missing on either side is
/// absent: the session's whole figure can exceed the turn's input.
pub(crate) fn turn_usage(reported: TurnUsage, baseline: Option<&TurnUsage>) -> TurnUsage {
    let Some(base) = baseline else {
        return reported;
    };
    let cached = reported.cached_input_tokens.zip(base.cached_input_tokens);
    let lower_cost = matches!(
        (reported.cost_usd, base.cost_usd),
        (Some(now), Some(before)) if now < before
    );
    if reported.input_tokens < base.input_tokens
        || cached.is_some_and(|(now, before)| {
            now < before
                || reported.input_tokens.saturating_sub(now)
                    < base.input_tokens.saturating_sub(before)
        })
        || reported.output_tokens < base.output_tokens
        || lower_cost
    {
        return reported;
    }
    TurnUsage {
        input_tokens: reported.input_tokens - base.input_tokens,
        cached_input_tokens: cached.map(|(now, before)| now - before),
        output_tokens: reported.output_tokens - base.output_tokens,
        cost_usd: reported
            .cost_usd
            .map(|now| now - base.cost_usd.unwrap_or(0.0)),
    }
}
