//! Helpers used by more than one adapter: JSON-RPC frames, terminal
//! output lines, and dates.

use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value, json};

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
