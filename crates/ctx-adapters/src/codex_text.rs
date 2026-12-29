//! What codex writes about a failure, made fit for an event, an error, or
//! the stored session.
//!
//! Codex puts the answer of a provider into its texts, in several forms:
//! `unexpected status <code>: <body>, url: ...`, `<method> <url> failed:
//! <code>; ...; body=<body>`, or the body alone. [`shown`] keeps the part
//! that codex wrote, up to the HTTP status, and of the answer behind it only
//! the sentence of an error object. What looks like a credential is masked
//! in all of it. The raw log of the turn has the originals.
//!
//! Every text of the engine leaves the adapter through this module: events,
//! outcomes, and native-node ends through the `fit_*` functions, which the
//! parsers call on all they return, stderr and login output through
//! [`Lines`], and errors through the adapter's own `failed`.

use ctx_engine::{NativeEnd, NativeOp, TurnOutcome, UNRECOGNIZED_OUTPUT};
use ctx_wire::wire::{Event, TaskPhase, ToolFinished};
use serde_json::Value;

/// What stands in for an answer without an error object.
const UNREADABLE: &str = "the provider's answer holds no error message";

const MASK: &str = "[redacted]";

/// The most characters of an error text that go into an event.
const ERROR_TEXT_MAX: usize = 500;

/// What codex puts in front of the text of an error that did not come from
/// a request of the turn itself: the compaction at the provider, and the
/// websocket it gives up.
const ERROR_PREFIXES: [&str; 2] = [
    "Error running remote compact task: ",
    "Falling back from WebSockets to HTTPS transport. ",
];

/// The one text in which codex goes on after a status by itself.
const RETRY_LIMIT: &str = "exceeded retry limit, last status: ";

/// What codex prints as the words of a status it has none for.
const UNKNOWN_STATUS: &str = " <unknown status code>";

/// Splits an engine text into its [`ERROR_PREFIXES`] entry, if it has one,
/// and the error.
pub(crate) fn split_prefix(text: &str) -> (&str, &str) {
    let prefix = ERROR_PREFIXES.iter().find(|p| text.starts_with(**p));
    text.split_at(prefix.map_or(0, |p| p.len()))
}

/// A text of the engine without the answer of a provider.
pub(crate) fn shown(raw: &str) -> String {
    show(raw).text
}

/// An error of the engine as it goes into an event: [`shown`], and cut to
/// [`ERROR_TEXT_MAX`] characters. A body of plain text cannot be told from
/// the sentence of a provider, and stays up to that length.
pub(crate) fn error_text(raw: &str) -> String {
    let mut text = shown(raw);
    if let Some((end, _)) = text.char_indices().nth(ERROR_TEXT_MAX) {
        text.truncate(end);
        text.push_str("...");
    }
    text
}

/// The lines of an output stream. An answer with newlines in it goes on in
/// lines of its own, which hold nothing of codex.
#[derive(Debug, Default)]
pub(crate) struct Lines {
    /// Whether the last line ended inside an answer or a credential.
    inside: bool,
}

impl Lines {
    /// The line as it may be shown; `None` for the rest of an answer.
    pub(crate) fn show(&mut self, line: &str) -> Option<String> {
        if self.inside && !starts_record(line) {
            return None;
        }
        let shown = show(line);
        self.inside = shown.open;
        Some(shown.text)
    }
}

/// Whether a line is one that codex starts: a log record with its
/// timestamp, or the failure of a resume.
fn starts_record(line: &str) -> bool {
    let mut stamp = line.bytes().take(11);
    let dated = b"dddd-dd-ddT".iter().all(|form| {
        stamp.next().is_some_and(|b| {
            if *form == b'd' {
                b.is_ascii_digit()
            } else {
                b == *form
            }
        })
    });
    dated || line.starts_with("Error: thread/")
}

pub(crate) fn fit_event(mut event: Event) -> Event {
    match &mut event {
        Event::Log(log) => {
            log.message = match log.message.strip_prefix(UNRECOGNIZED_OUTPUT) {
                Some(line) => format!("{UNRECOGNIZED_OUTPUT}{}", unrecognized(line)),
                None => shown(&log.message),
            };
        }
        // The state of a child that did not complete holds its error.
        Event::ToolFinished(ToolFinished {
            result: Some(result),
            ..
        }) => {
            let states = result.get_mut("agents_states");
            for state in states
                .and_then(Value::as_object_mut)
                .into_iter()
                .flat_map(|states| states.values_mut())
            {
                if state.get("status").and_then(Value::as_str) != Some("completed")
                    && let Some(Value::String(message)) = state.get_mut("message")
                {
                    *message = error_text(message);
                }
            }
        }
        _ => {}
    }
    event
}

pub(crate) fn fit_events(events: Vec<Event>) -> Vec<Event> {
    events.into_iter().map(fit_event).collect()
}

pub(crate) fn fit_outcome(mut outcome: TurnOutcome) -> TurnOutcome {
    if let Some(limit) = &mut outcome.rate_limit {
        limit.detail = shown(&limit.detail);
    }
    if let Some(overload) = &mut outcome.overload {
        overload.detail = shown(&overload.detail);
    }
    outcome
}

pub(crate) fn fit_op(mut op: NativeOp) -> NativeOp {
    match &mut op {
        NativeOp::Close {
            end: NativeEnd::Failed { message, .. },
            ..
        } => *message = shown(message),
        NativeOp::Update { update, .. }
            if update.phase == TaskPhase::Finished
                && update.status.as_deref() != Some("completed") =>
        {
            update.summary = update.summary.as_deref().map(shown);
        }
        NativeOp::Events { events, .. } => *events = fit_events(std::mem::take(events)),
        _ => {}
    }
    op
}

/// A line of output that the adapter does not know: as it came when no
/// string in it holds an answer or a credential.
fn unrecognized(line: &str) -> String {
    fit_json_line(line, shown)
}

/// Scrubs every string in a JSON line using `scrub` and redacts `body`,
/// `server_message`, and credential-named fields, returning the original
/// line unchanged when nothing was modified. Non-JSON lines pass directly
/// to `scrub`.
pub(crate) fn fit_json_line(line: &str, scrub: fn(&str) -> String) -> String {
    let Ok(mut frame) = serde_json::from_str::<Value>(line) else {
        return scrub(line);
    };
    if fit_strings_with(&mut frame, scrub) {
        frame.to_string()
    } else {
        line.to_owned()
    }
}

/// Makes every string below `value` fit using `scrub`, and returns whether
/// that changed any.
fn fit_strings_with(value: &mut Value, scrub: fn(&str) -> String) -> bool {
    match value {
        Value::String(text) => {
            let fit = scrub(text);
            let changed = fit != *text;
            *text = fit;
            changed
        }
        Value::Array(values) => values.iter_mut().fold(false, |changed, value| {
            fit_strings_with(value, scrub) | changed
        }),
        Value::Object(fields) => fields.iter_mut().fold(false, |changed, (name, value)| {
            let hidden = match secret_name(name) {
                Some(_) => MASK,
                None if matches!(name.as_str(), "body" | "server_message") => UNREADABLE,
                None => return fit_strings_with(value, scrub) | changed,
            };
            match value {
                Value::String(text) if text != hidden => {
                    hidden.clone_into(text);
                    true
                }
                Value::String(_) => changed,
                other => fit_strings_with(other, scrub) | changed,
            }
        }),
        _ => false,
    }
}

struct Shown {
    text: String,
    /// Whether an answer or a credential may go on in the next line.
    open: bool,
}

fn show(raw: &str) -> Shown {
    let (prefix, error) = split_prefix(raw);
    let Some(answer) = find_answer(error) else {
        let (text, open) = mask(raw);
        return Shown { text, open };
    };
    let own = error[..answer.start].trim_end_matches([' ', ':', ';', ',', '(', '{', '"', '\n']);
    let own = &raw[..prefix.len() + own.len()];
    let sentence = answer.sentence.as_deref().map(shown);
    let text = match sentence {
        Some(sentence) if own.is_empty() || own.ends_with(' ') => format!("{own}{sentence}"),
        Some(sentence) => format!("{own}: {sentence}"),
        None if own.len() == prefix.len() => format!("{prefix}{UNREADABLE}"),
        None => own.to_owned(),
    };
    Shown {
        text: mask(&text).0,
        open: true,
    }
}

/// Where the answer of a provider begins in a text.
struct Answer {
    start: usize,
    /// The sentence of its error object.
    sentence: Option<String>,
}

fn find_answer(text: &str) -> Option<Answer> {
    let bare = |start| Answer {
        start,
        sentence: None,
    };
    [
        status_end(text).map(bare),
        find_json(text),
        find_markup(text).map(bare),
        ["body=", "body: \"", "; body: "]
            .iter()
            .filter_map(|marker| text.find(marker))
            .min()
            .map(bare),
    ]
    .into_iter()
    .flatten()
    .min_by_key(|answer| answer.start)
}

/// The end of the first HTTP status with more behind it than closing
/// punctuation. The words of the status count as part of it.
fn status_end(text: &str) -> Option<usize> {
    let mut from = 0;
    while let Some(start) = text[from..].find(|c: char| c.is_ascii_digit()) {
        let start = from + start;
        let len = text[start..]
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(text.len() - start);
        from = start + len;
        let is_status = len == 3
            && matches!(text.as_bytes()[start], b'3'..=b'5')
            && introduces_status(&text[..start])
            && !text[..start].ends_with(RETRY_LIMIT);
        if !is_status {
            continue;
        }
        let words = from + common_len(&text[from..], UNKNOWN_STATUS);
        let end = text[words..]
            .find(|c: char| !(c.is_alphabetic() || " '-".contains(c)))
            .map_or(text.len(), |len| words + len);
        let behind = text[end..].trim_matches(|c: char| c.is_whitespace() || ")\"'.]}".contains(c));
        if !behind.is_empty() {
            return Some(end);
        }
    }
    None
}

/// The length of `start` when the text starts with it, else 0.
fn common_len(text: &str, start: &str) -> usize {
    if text.starts_with(start) {
        start.len()
    } else {
        0
    }
}

/// Whether the text in front of a number makes it an HTTP status.
fn introduces_status(before: &str) -> bool {
    let word = before.trim_end().trim_end_matches([':', '=']).trim_end();
    let ends = |end: &str| {
        word.len()
            .checked_sub(end.len())
            .and_then(|at| word.get(at..))
            .is_some_and(|tail| tail.eq_ignore_ascii_case(end))
    };
    ["status", "status code", "http", "http/1.1", "http/2"]
        .into_iter()
        .any(ends)
        || (ends("failed") && word.len() < before.trim_end().len())
}

/// A JSON object, or an array of them, or a text that is JSON as a whole.
fn find_json(text: &str) -> Option<Answer> {
    let sentence = |value: &Value| error_sentence(value).map(str::to_owned);
    let whole = serde_json::from_str::<Value>(text).ok();
    if let Some(value) = whole.filter(|value| value.is_object() || value.is_array()) {
        return Some(Answer {
            start: 0,
            sentence: sentence(&value),
        });
    }
    let opens_object = |text: &str| {
        text.strip_prefix('{')
            .map(|inner| inner.trim_start().trim_start_matches('\\'))
            .is_some_and(|inner| inner.starts_with('"'))
    };
    let (start, _) = text.match_indices(['{', '[']).find(|(at, _)| {
        let from = &text[*at..];
        opens_object(from.strip_prefix('[').map_or(from, str::trim_start))
    })?;
    let mut values = serde_json::Deserializer::from_str(&text[start..]).into_iter::<Value>();
    let value = values.next().and_then(Result::ok);
    Some(Answer {
        start,
        sentence: value.as_ref().and_then(sentence),
    })
}

/// The sentence of the error shapes that codex reads itself.
fn error_sentence(body: &Value) -> Option<&str> {
    let body = body
        .as_array()
        .map_or(Some(body), |bodies| bodies.first())?;
    let error = body.get("error");
    error
        .and_then(|error| error.get("message"))
        .or_else(|| body.get("message"))
        .and_then(Value::as_str)
        .filter(|sentence| !sentence.trim().is_empty())
}

/// The start of an HTML or XML document. Codex writes placeholders such as
/// `<LEVEL>` in its own texts.
fn find_markup(text: &str) -> Option<usize> {
    let tag = |at: usize| {
        text[at + 1..].starts_with(|c: char| c.is_ascii_alphabetic() || "!?/".contains(c))
    };
    let document = ["</", "<!", "<?"].iter().any(|mark| text.contains(mark));
    text.match_indices('<').map(|(at, _)| at).find(|&at| {
        let before = text[..at].trim_end();
        tag(at) && (document || before.is_empty() || before.ends_with(':'))
    })
}

/// How a key or an access token of a known provider starts, or a JSON web
/// token.
const KEY_STARTS: [&str; 12] = [
    "sk-",
    "sk_",
    "eyJ",
    "AIza",
    "ya29.",
    "xai-",
    "gsk_",
    "sess-",
    "ghp_",
    "gho_",
    "github_pat_",
    "AKIA",
];

/// What a word asks of the one behind it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Before {
    Nothing,
    /// The name of a credential. `sure` when its value is always one.
    Name {
        sure: bool,
    },
    /// `Bearer` or `Basic`.
    Scheme {
        sure: bool,
    },
    /// It was a credential itself. `sliced` when that can go on behind `/`
    /// and `=`, as Base64 does and the keys of [`KEY_STARTS`] do not.
    Hidden {
        sliced: bool,
    },
}

/// Masks what looks like a credential, and returns whether the text ends in
/// one.
fn mask(text: &str) -> (String, bool) {
    let text = without_userinfo(text);
    let in_word = |c: char| c.is_ascii_alphanumeric() || "-_.~+*".contains(c);
    let mut out = String::with_capacity(text.len());
    let mut before = Before::Nothing;
    let mut rest = text.as_str();
    loop {
        let (gap, tail) = rest.split_at(rest.find(in_word).unwrap_or(rest.len()));
        let end = tail.find(|c| !in_word(c)).unwrap_or(tail.len());
        let (word, next) = tail.split_at(end);
        if word.is_empty() {
            out.push_str(gap);
            return (
                out,
                matches!(before, Before::Hidden { .. }) && gap.is_empty(),
            );
        }
        rest = next;
        let core = word.trim_matches('*').trim_end_matches('.');
        if before == (Before::Hidden { sliced: true })
            && !gap.is_empty()
            && gap.chars().all(|c| "/=".contains(c))
        {
            continue;
        }
        out.push_str(gap);
        let joined = |by: &str| gap.chars().all(|c| c.is_whitespace() || by.contains(c));
        let opaque =
            core.len() >= 16 || (core.len() >= 6 && core.contains(|c: char| c.is_ascii_digit()));
        let is_scheme = ["bearer", "basic"]
            .iter()
            .any(|s| core.eq_ignore_ascii_case(s));
        let is_token = core.eq_ignore_ascii_case("token");
        let hidden = match before {
            Before::Name { sure } => {
                gap.contains([':', '=']) && joined(":=\"'\\") && !is_scheme && (sure || opaque)
            }
            Before::Scheme { sure } => joined(":=\"'\\") && !is_token && (sure || opaque),
            // The second half of a key that was split over two lines.
            Before::Hidden { .. } => gap.contains('\n') && joined("") && core.len() >= 4,
            Before::Nothing => false,
        } || is_key(core);
        if hidden {
            out.push_str(MASK);
            let behind = word.trim_start_matches('*').len() - core.len();
            out.push_str(word[word.len() - behind..].trim_matches('*'));
            before = Before::Hidden {
                sliced: !is_key(core),
            };
            continue;
        }
        out.push_str(word);
        before = match before {
            Before::Scheme { sure } if is_token => Before::Scheme { sure },
            _ if core.eq_ignore_ascii_case("bearer") => Before::Scheme { sure: true },
            Before::Name { sure } if is_scheme => Before::Scheme { sure },
            _ if is_scheme => Before::Scheme { sure: false },
            _ => secret_name(core).map_or(Before::Nothing, |sure| Before::Name { sure }),
        };
    }
}

fn is_key(word: &str) -> bool {
    word.len() > 11 && KEY_STARTS.iter().any(|start| word.starts_with(start))
}

/// Whether a word names a credential, and whether its value always is one.
fn secret_name(word: &str) -> Option<bool> {
    let word = word.to_ascii_lowercase().replace('-', "_");
    let ends = |names: &[&str]| names.iter().any(|name| word.ends_with(name));
    if ends(&[
        "api_key",
        "apikey",
        "secret_key",
        "access_token",
        "refresh_token",
        "id_token",
        "auth_token",
        "client_secret",
        "password",
        "passwd",
        "authorization",
    ]) {
        Some(true)
    } else {
        ends(&["token", "secret"]).then_some(false)
    }
}

/// Masks the user and password of every URL.
fn without_userinfo(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find("://") {
        let (scheme, tail) = rest.split_at(at + 3);
        out.push_str(scheme);
        let end = tail
            .find(|c: char| c.is_whitespace() || "/?#\"'<>".contains(c))
            .unwrap_or(tail.len());
        rest = match tail[..end].rfind('@') {
            Some(user) => {
                out.push_str(MASK);
                &tail[user..]
            }
            None => tail,
        };
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use ctx_engine::degraded;
    use ctx_wire::wire::Log;

    use super::*;

    const BODY: &str = "BODYMARKER";
    const TOKEN: &str = "MARKERTOKEN";
    const KEY: &str = "sk-proj-MARKERTOKEN0123456789abcdef";

    /// The forms codex gives the answer of a provider, and what is left.
    #[test]
    fn a_text_keeps_the_part_of_the_engine_and_the_sentence_of_the_error() {
        let object = format!(
            r#"{{"error":{{"message":"Bad field, see {KEY} now","param":"{BODY}"}},"detail":"{BODY}"}}"#
        );
        let html = format!("<html><body>{BODY} {KEY}</body></html>");
        let debugged = format!("{html:?}");
        let sentence = "Bad field, see [redacted] now";
        for (raw, kept) in [
            (object.clone(), sentence.to_owned()),
            (format!("[{object}]"), sentence.to_owned()),
            (format!("[ {{ \"detail\": \"{BODY}\" }} ]"), UNREADABLE.to_owned()),
            (format!("[\"{BODY}\"]"), UNREADABLE.to_owned()),
            (format!("{{\"error\":\"{BODY}\"}}"), UNREADABLE.to_owned()),
            (format!("{{\"error\":\"{BODY}"), UNREADABLE.to_owned()),
            (html.clone(), UNREADABLE.to_owned()),
            (format!("\n <Error><Code>{BODY}</Code></Error>"), UNREADABLE.to_owned()),
            (
                format!("Error running remote compact task: {object}"),
                format!("Error running remote compact task: {sentence}"),
            ),
            (
                format!("Error running remote compact task: {html}"),
                format!("Error running remote compact task: {UNREADABLE}"),
            ),
            (
                format!("Error running remote compact task: unexpected status 503 Service Unavailable: {html}, url: https://h/v1, request id: {BODY}"),
                "Error running remote compact task: unexpected status 503 Service Unavailable".to_owned(),
            ),
            (
                format!("Falling back from WebSockets to HTTPS transport. unexpected status 418 I'm a teapot: {BODY}, url: wss://h/v1"),
                "Falling back from WebSockets to HTTPS transport. unexpected status 418 I'm a teapot".to_owned(),
            ),
            (
                format!("Falling back from WebSockets to HTTPS transport. {object}"),
                format!("Falling back from WebSockets to HTTPS transport. {sentence}"),
            ),
            (
                format!("unexpected status 529 <unknown status code>: {BODY}"),
                "unexpected status 529 <unknown status code>".to_owned(),
            ),
            (
                format!("failed to fetch codex rate limits: GET https://h/usage failed: 401 Unauthorized; content-type=text/html; body={html}"),
                "failed to fetch codex rate limits: GET https://h/usage failed: 401 Unauthorized".to_owned(),
            ),
            (
                format!("Decode error for https://h/usage: eof; content-type=text/html; body={BODY}"),
                "Decode error for https://h/usage: eof; content-type=text/html".to_owned(),
            ),
            (
                format!("Transport channel closed, when Client(HttpStatus {{ status: 500, body: {debugged}, retryable: true }})"),
                "Transport channel closed, when Client(HttpStatus { status: 500".to_owned(),
            ),
            (
                format!("unexpected server response: HTTP 502: {BODY}"),
                "unexpected server response: HTTP 502".to_owned(),
            ),
            (
                format!("unexpected server response: HTTP 502 {html}"),
                "unexpected server response: HTTP 502".to_owned(),
            ),
            (
                format!("token endpoint returned status 400 Bad Request: {BODY}"),
                "token endpoint returned status 400 Bad Request".to_owned(),
            ),
            (
                format!("codex turn failed: the gateway said {object}"),
                format!("codex turn failed: the gateway said: {sentence}"),
            ),
        ] {
            let text = shown(&raw);
            assert_eq!(text, kept, "{raw}");
            assert_eq!(shown(&text), text, "a second time: {raw}");
        }
    }

    #[test]
    fn the_engines_own_texts_stay_as_they_are() {
        for text in [
            "exceeded retry limit, last status: 429 Too Many Requests. Try again at 2026-12-25 02:59:15 UTC.",
            "codex: Reconnecting... 1/5 (exceeded retry limit, last status: 429 Too Many Requests)",
            "codex: Reconnecting... 1/5 (unexpected status 401 Unauthorized)",
            "You\u{2019}ve hit your usage limit. Visit https://chatgpt.com/settings/usage to purchase more credits or try again at Dec 31st, 2026 5:39 AM.",
            "The model `x` does not exist",
            "stream disconnected before completion: URL error: Proxy connection failed: HTTP CONNECT failed with status 403",
            "MCP server unavailable server_name=\"codex_apps\" reason=\"HTTP 404 Not Found\"",
            "Warning: -c/--config for agents.enabled is deprecated. Use --effort <LEVEL>.",
            "Error loading config.toml: unknown key `web_serch` in [features], line 300",
            "command exited with exit status: 101, after 500 lines",
            "the basic model reads max_tokens: 4096 and a bearer",
            "failed 500 times",
        ] {
            assert_eq!(shown(text), text);
        }
    }

    #[test]
    fn credentials_are_masked_wherever_they_stand() {
        let hex = "0123456789abcdef0123456789abcdef";
        for (raw, kept) in [
            (format!("see {KEY}."), "see [redacted]."),
            (format!("key '{KEY}'"), "key '[redacted]'"),
            (format!("**{KEY}** is no key"), "[redacted] is no key"),
            ("sk-proj-****************abcd".to_owned(), "[redacted]"),
            (format!("api_key={KEY}"), "api_key=[redacted]"),
            (
                format!("https://h/v1?api_key={KEY}&x=1"),
                "https://h/v1?api_key=[redacted]&x=1",
            ),
            (format!("https://h/{KEY}/v1"), "https://h/[redacted]/v1"),
            (
                "token=eyJhbGciOiJIUzI1NiJ9.e30.x".to_owned(),
                "token=[redacted]",
            ),
            (
                "Authorization=Bearer abc.def, twice".to_owned(),
                "Authorization=Bearer [redacted], twice",
            ),
            (
                "Authorization: Bearer abc.def".to_owned(),
                "Authorization: Bearer [redacted]",
            ),
            ("Authorization: abc".to_owned(), "Authorization: [redacted]"),
            ("Bearer token abc".to_owned(), "Bearer token [redacted]"),
            (
                "Authorization: Basic dXNl/cjpw+YXNz== sent".to_owned(),
                "Authorization: Basic [redacted]== sent",
            ),
            (
                "https://user:pass@host/v1".to_owned(),
                "https://[redacted]@host/v1",
            ),
            (format!("x-api-key: {hex}"), "x-api-key: [redacted]"),
            (
                format!("{{'x-api-key': '{hex}'}}"),
                "{'x-api-key': '[redacted]'}",
            ),
            ("password: correcthorse".to_owned(), "password: [redacted]"),
            ("AIzaSyA0123456789abcdef".to_owned(), "[redacted]"),
            (
                "token ya29.a0Example_0123-456789 expired".to_owned(),
                "token [redacted] expired",
            ),
            ("xai-0123456789ab".to_owned(), "[redacted]"),
            ("gsk_0123456789ab".to_owned(), "[redacted]"),
            ("sess-0123456789ab".to_owned(), "[redacted]"),
            (
                "sk-proj-0123456789ab\ncdefghij is wrong".to_owned(),
                "[redacted]\n[redacted] is wrong",
            ),
        ] {
            let text = shown(&raw);
            assert_eq!(text, kept, "{raw}");
            assert_eq!(shown(&text), text, "a second time: {raw}");
        }
    }

    #[test]
    fn an_error_text_is_cut_on_a_character() {
        let long = "\u{e9}".repeat(ERROR_TEXT_MAX + 1);
        let text = error_text(&long);
        assert_eq!(text.chars().count(), ERROR_TEXT_MAX + 3);
        assert!(text.ends_with("\u{e9}..."));
        assert_eq!(error_text(&text), text);
        assert_eq!(error_text(&long[2..]), long[2..]);
    }

    #[test]
    fn the_lines_of_an_answer_are_left_out_until_the_next_record() {
        let mut lines = Lines::default();
        for (line, kept) in [
            (
                "Warning: a flag is deprecated",
                Some("Warning: a flag is deprecated"),
            ),
            ("Reading config", Some("Reading config")),
            (
                "2026-12-26T06:45:13.4Z ERROR refresh: unexpected status 503 Service Unavailable: <html>",
                Some(
                    "2026-12-26T06:45:13.4Z ERROR refresh: unexpected status 503 Service Unavailable",
                ),
            ),
            ("<body>", None),
            ("BODYMARKER", None),
            ("Error: BODYMARKER", None),
            ("</html>, url: https://h/v1", None),
            (
                "2026-12-26T06:45:14.0Z  WARN next",
                Some("2026-12-26T06:45:14.0Z  WARN next"),
            ),
            ("a plain line", Some("a plain line")),
            (
                "the key is sk-proj-0123456789ab",
                Some("the key is [redacted]"),
            ),
            ("cdefghij", None),
            (
                "Error: thread/resume: gone",
                Some("Error: thread/resume: gone"),
            ),
        ] {
            assert_eq!(lines.show(line).as_deref(), kept, "{line}");
        }
    }

    #[test]
    fn an_unrecognized_line_loses_the_answers_in_it_and_nothing_else() {
        let message = |line: &str| match fit_event(degraded(line)) {
            Event::Log(Log { message, .. }) => message,
            other => format!("not a log: {other:?}"),
        };
        for line in [
            r#"{ "type": "brand.new",  "data": 1, "name": "x" }"#,
            "not json at all",
        ] {
            assert_eq!(message(line), format!("{UNRECOGNIZED_OUTPUT}{line}"));
        }
        let line = format!(
            r#"{{"method":"new/failure","params":{{"text":"unexpected status 500: {BODY}","body":"{BODY}","server_message":"{BODY} plain","apiKey":"{TOKEN}","n":[{{"why":"{KEY}"}}]}}}}"#
        );
        let text = message(&line);
        assert!(!text.contains(BODY) && !text.contains(TOKEN), "{text}");
        for kept in [
            "new/failure",
            "unexpected status 500",
            "\"apiKey\"",
            "\"why\"",
        ] {
            assert!(text.contains(kept), "{text}");
        }
    }
}
