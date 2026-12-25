//! Keeping the text of one input within its engine's cap.

use std::fmt::Write as _;

use ctx_engine::{Engine, InputCap};

use super::SessionError;
use crate::history::MAX_MAX_BYTES;

/// The separator between the texts of one prompt: a definition's extra, a
/// carry, and each message of a batch.
pub(super) const SEPARATOR: &str = "\n\n";

/// The least room a definition's extra may leave for input.
const MIN_LIMIT: u64 = 1024;

/// The most text one input of an agent may hold, `extra` being its
/// definition's: the engine's cap, less the extra where the engine puts it
/// in the prompt. The room is kept in every turn, since a lost
/// conversation can make any of them start a fresh one.
pub(super) fn limit(engine: &dyn Engine, extra: Option<&str>) -> Option<InputCap> {
    let cap = engine.input_cap()?;
    Some(match extra {
        Some(extra) if engine.extra_in_prompt() => {
            cap.less(cap.measure(extra)).less(cap.measure(SEPARATOR))
        }
        _ => cap,
    })
}

/// Refuses a text above the agent's limit.
pub(super) fn check_text(
    engine: &dyn Engine,
    extra: Option<&str>,
    text: &str,
) -> Result<(), SessionError> {
    match limit(engine, extra) {
        Some(limit) if !limit.holds(text) => Err(SessionError::InputTooLarge {
            engine: engine.id().as_str().to_owned(),
            size: limit.measure(text),
            limit: limit.limit(),
            unit: limit.unit(),
        }),
        _ => Ok(()),
    }
}

/// Refuses a definition's extra that leaves too little room for input.
pub(super) fn check_extra(engine: &dyn Engine, extra: Option<&str>) -> Result<(), String> {
    match limit(engine, extra) {
        Some(limit) if extra.is_some() && engine.extra_in_prompt() && limit.limit() < MIN_LIMIT => {
            Err(format!(
                "system_prompt_extra leaves {} {} of an input to engine {}; at least {MIN_LIMIT} \
                 are needed",
                limit.limit(),
                limit.unit(),
                engine.id()
            ))
        }
        _ => Ok(()),
    }
}

/// Cuts a text to the limit, a note included that gives its size and, with
/// the seq of its `agent.input` row, the command that shows more of it. A
/// limit too small for the note leaves the start of the text alone.
pub(super) fn cut(limit: InputCap, text: &str, seq: Option<u64>) -> String {
    let mut note = format!(
        "\n[ctx] The text above was cut; it has {} {}.",
        limit.measure(text),
        limit.unit()
    );
    if let Some(seq) = seq {
        let _ = write!(
            note,
            " Show more of it with: ctx history --after {} --through {seq} --max-bytes {MAX_MAX_BYTES}",
            seq.saturating_sub(1)
        );
    }
    if !limit.holds(&note) {
        return limit.head(text).to_owned();
    }
    let head = limit.less(limit.measure(&note)).head(text);
    format!("{head}{note}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cut_text_never_exceeds_the_limit() {
        let text = "\u{e9}".repeat(400);
        for limit in 0..300 {
            for limit in [InputCap::Chars(limit), InputCap::Bytes(limit)] {
                let sent = cut(limit, &text, Some(7));
                assert!(limit.holds(&sent), "{limit:?}: {sent}");
                let noted = sent.ends_with(" --max-bytes 262144");
                assert!(noted || sent == limit.head(&text), "{limit:?}: {sent}");
            }
        }
        let sent = cut(InputCap::Chars(300), &text, Some(7));
        assert!(sent.ends_with("--after 6 --through 7 --max-bytes 262144"));
    }
}
