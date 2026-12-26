//! The edit tool: replaces text in a file. An exact match is tried first,
//! then three passes that forgive trailing whitespace, an indentation
//! offset and typographic look-alikes, line by line.

use std::fmt::Write as _;
use std::io;
use std::path::Path;

use super::args::EditArgs;
use super::file::{
    Ledger, MAX_FILE_BYTES, State, Target, dangling, lines, open_nonblocking, read_all, resolve,
    store,
};

/// At most this many line numbers are listed.
const LISTED_LINES: usize = 10;
/// The nearest-match hint is skipped for files with more lines.
const HINT_FILE_LINES: usize = 20_000;
/// The nearest-match hint is skipped when the line it looks for is longer.
const HINT_TARGET_CHARS: usize = 500;
/// The hint shows this many characters of the line it found.
const HINT_SHOWN_CHARS: usize = 200;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pass {
    Exact,
    TrailingWhitespace,
    IndentationOffset,
    UnicodeEquivalence,
}

impl Pass {
    fn name(self) -> Option<&'static str> {
        match self {
            Self::Exact => None,
            Self::TrailingWhitespace => Some("trailing whitespace"),
            Self::IndentationOffset => Some("indentation offset"),
            Self::UnicodeEquivalence => Some("Unicode equivalence"),
        }
    }
}

/// One place `old_string` matched: the bytes it covers, the line it starts
/// on and what replaces it.
#[derive(Debug)]
struct Match {
    start: usize,
    end: usize,
    line: usize,
    replacement: String,
}

pub(super) fn run(args: &EditArgs, cwd: &Path, ledger: &mut Ledger) -> Result<String, String> {
    let shown = args.path.as_str();
    let path = resolve(cwd, shown);
    let cannot = |e: io::Error| format!("cannot read {shown}: {e}");
    let mut file = open_nonblocking(&path).map_err(|e| match e.kind() {
        io::ErrorKind::NotFound if dangling(&path) => {
            format!("{shown} is a symlink to a missing file")
        }
        io::ErrorKind::NotFound => format!("file not found: {shown}"),
        _ => cannot(e),
    })?;
    let meta = file.metadata().map_err(cannot)?;
    if meta.is_dir() {
        return Err(format!("{shown} is a directory"));
    }
    if !meta.is_file() {
        return Err(format!("{shown} is not a regular file; use shell"));
    }
    let too_big = |n: u64| format!("{shown} is {n} bytes; edit supports files up to 4 MiB");
    if meta.len() > MAX_FILE_BYTES {
        return Err(too_big(meta.len()));
    }
    let bytes = read_all(&mut file, MAX_FILE_BYTES + 1).map_err(cannot)?;
    if bytes.len() as u64 > MAX_FILE_BYTES {
        return Err(too_big(bytes.len() as u64));
    }
    let text = String::from_utf8(bytes)
        .map_err(|_| format!("{shown} is not valid UTF-8; edit it with shell"))?;
    let state = ledger.state(&meta);
    if state == State::Stale || (state == State::Unread && args.replace_all) {
        ledger.check(shown, &meta)?;
    }
    if args.old_string == args.new_string {
        return Err("old_string and new_string are identical; nothing to change.".to_owned());
    }
    if args.old_string.is_empty() {
        return Err("old_string is empty; use write to create or replace a whole file.".to_owned());
    }
    let (bom, body) = match text.strip_prefix('\u{feff}') {
        Some(body) => ("\u{feff}", body),
        None => ("", text.as_str()),
    };
    let crlf = body.find('\n').is_some_and(|at| body[..at].ends_with('\r'));
    let (old, new) = if crlf {
        (to_crlf(&args.old_string), to_crlf(&args.new_string))
    } else {
        (args.old_string.clone(), args.new_string.clone())
    };
    let (pass, matches) = find(body, &old, &new, crlf);
    if matches.is_empty() {
        let mut message = format!(
            "old_string not found in {shown}. It must match the file exactly, including whitespace and indentation. Read the file again and copy the text."
        );
        if let Some((line, text)) = closest_line(body, &old) {
            let _ = write!(message, "\nClosest line ({line}): {text}");
        }
        return Err(message);
    }
    if state == State::Unread && pass != Pass::Exact {
        ledger.check(shown, &meta)?;
    }
    let after = pass
        .name()
        .map(|name| format!(" after {name} normalization"))
        .unwrap_or_default();
    if matches.len() > 1 && !args.replace_all {
        let starts: Vec<usize> = matches.iter().map(|m| m.line).collect();
        return Err(format!(
            "old_string matches {} times{after} (lines {}); add surrounding lines to make it unique or set replace_all.",
            matches.len(),
            line_list(&starts)
        ));
    }
    let chosen = if args.replace_all {
        &matches[..]
    } else {
        &matches[..1]
    };
    let (edited, starts) = apply(body, chosen);
    let content = format!("{bom}{edited}");
    let written = store(shown, &Target::Existing { path, meta }, content.as_bytes())?;
    if state == State::Current {
        ledger.record(&written);
    }
    let mut result = format!(
        "Edited {shown}: {} replacement(s) at line(s) {}",
        chosen.len(),
        line_list(&starts)
    );
    if let Some(name) = pass.name() {
        let _ = write!(
            result,
            "\nNote: old_string matched only after {name} normalization; check the result."
        );
    }
    Ok(result)
}

/// Every `\n` not already preceded by `\r` becomes `\r\n`.
fn to_crlf(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut previous = '\0';
    for c in text.chars() {
        if c == '\n' && previous != '\r' {
            out.push('\r');
        }
        out.push(c);
        previous = c;
    }
    out
}

/// Line numbers, at most [`LISTED_LINES`] of them, then `...` when there
/// are more.
fn line_list(lines: &[usize]) -> String {
    let mut shown: Vec<String> = lines
        .iter()
        .take(LISTED_LINES)
        .map(ToString::to_string)
        .collect();
    if lines.len() > LISTED_LINES {
        shown.push("...".to_owned());
    }
    shown.join(", ")
}

/// Replaces each match in order; returns the new text and the line of the
/// new text on which each replacement starts.
fn apply(body: &str, chosen: &[Match]) -> (String, Vec<usize>) {
    let mut out = String::with_capacity(body.len());
    let mut starts = Vec::with_capacity(chosen.len());
    let mut line = 1;
    let mut at = 0;
    for m in chosen {
        let kept = &body[at..m.start];
        line += kept.matches('\n').count();
        out.push_str(kept);
        starts.push(line);
        out.push_str(&m.replacement);
        line += m.replacement.matches('\n').count();
        at = m.end;
    }
    out.push_str(&body[at..]);
    (out, starts)
}

/// The first pass that finds `old` in `body`, and its matches.
fn find(body: &str, old: &str, new: &str, crlf: bool) -> (Pass, Vec<Match>) {
    let exact = exact(body, old, new);
    if !exact.is_empty() {
        return (Pass::Exact, exact);
    }
    let old_lines = OldLines::new(old, new, crlf);
    let spans = line_spans(body);
    for pass in [
        Pass::TrailingWhitespace,
        Pass::IndentationOffset,
        Pass::UnicodeEquivalence,
    ] {
        let found = old_lines.matches(body, &spans, pass);
        if !found.is_empty() {
            return (pass, found);
        }
    }
    (Pass::Exact, Vec::new())
}

/// Non-overlapping byte matches, scanned from the start.
fn exact(body: &str, old: &str, new: &str) -> Vec<Match> {
    let mut found = Vec::new();
    let mut from = 0;
    let mut line = 1;
    let mut counted = 0;
    while let Some(offset) = body[from..].find(old) {
        let start = from + offset;
        line += body[counted..start].matches('\n').count();
        counted = start;
        found.push(Match {
            start,
            end: start + old.len(),
            line,
            replacement: new.to_owned(),
        });
        from = start + old.len();
    }
    found
}

/// The start of each line of `text` and the end of its text, its line
/// ending excluded; split as [`lines`] splits.
fn line_spans(text: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut start = 0;
    while start < text.len() {
        let end = text[start..].find('\n').map_or(text.len(), |at| start + at);
        let text_end = if text[start..end].ends_with('\r') {
            end - 1
        } else {
            end
        };
        spans.push((start, text_end));
        start = end + 1;
    }
    spans
}

/// `old_string` as whole lines for the passes after the exact one.
struct OldLines<'a> {
    lines: Vec<&'a str>,
    /// What replaces a window: `new_string` without the final line ending
    /// when `old_string` had one.
    replacement: &'a str,
}

impl<'a> OldLines<'a> {
    /// A final `\n` starts no line, once: `a\n\n` is `a` and an empty line,
    /// `\n` is one empty line.
    fn new(old: &'a str, new: &'a str, crlf: bool) -> Self {
        let trimmed = old.strip_suffix('\n');
        let lines = trimmed
            .unwrap_or(old)
            .split('\n')
            .map(|line| line.strip_suffix('\r').unwrap_or(line))
            .collect();
        let ending = if crlf { "\r\n" } else { "\n" };
        let replacement = match trimmed {
            Some(_) => new.strip_suffix(ending).unwrap_or(new),
            None => new,
        };
        Self { lines, replacement }
    }

    fn matches(&self, body: &str, spans: &[(usize, usize)], pass: Pass) -> Vec<Match> {
        let n = self.lines.len();
        let mut found = Vec::new();
        let mut i = 0;
        while i + n <= spans.len() {
            let window: Vec<&str> = spans[i..i + n].iter().map(|&(s, e)| &body[s..e]).collect();
            let replacement = match pass {
                Pass::IndentationOffset => {
                    indentation(&window, &self.lines).map(|(f, o)| reindent(self.replacement, f, o))
                }
                Pass::UnicodeEquivalence => {
                    same(&window, &self.lines, |l| trailing(&unify(l)).to_owned())
                        .then(|| self.replacement.to_owned())
                }
                Pass::TrailingWhitespace | Pass::Exact => {
                    same(&window, &self.lines, |l| trailing(l).to_owned())
                        .then(|| self.replacement.to_owned())
                }
            };
            match replacement {
                Some(replacement) => {
                    found.push(Match {
                        start: spans[i].0,
                        end: spans[i + n - 1].1,
                        line: i + 1,
                        replacement,
                    });
                    i += n;
                }
                None => i += 1,
            }
        }
        found
    }
}

fn same(file: &[&str], old: &[&str], normal: impl Fn(&str) -> String) -> bool {
    file.iter().zip(old).all(|(f, o)| normal(f) == normal(o))
}

fn trailing(line: &str) -> &str {
    line.trim_end_matches([' ', '\t'])
}

fn leading(line: &str) -> &str {
    &line[..line.len() - line.trim_start().len()]
}

/// Lines equal once trimmed, every non-blank one indented by the file's
/// first indent `F` plus some `s` in the file and by `old_string`'s first
/// indent `O` plus the same `s` in `old_string`. Returns `(F, O)`.
fn indentation<'f, 'o>(file: &[&'f str], old: &[&'o str]) -> Option<(&'f str, &'o str)> {
    if !file.iter().zip(old).all(|(f, o)| f.trim() == o.trim()) {
        return None;
    }
    let first_f = file
        .iter()
        .find(|l| !l.trim().is_empty())
        .map_or("", |l| leading(l));
    let first_o = old
        .iter()
        .find(|l| !l.trim().is_empty())
        .map_or("", |l| leading(l));
    for (f, o) in file.iter().zip(old).filter(|(f, _)| !f.trim().is_empty()) {
        let (Some(sf), Some(so)) = (
            leading(f).strip_prefix(first_f),
            leading(o).strip_prefix(first_o),
        ) else {
            return None;
        };
        if sf != so {
            return None;
        }
    }
    Some((first_f, first_o))
}

/// Each line of `text` that starts with `old_indent` gets `file_indent`
/// in its place.
fn reindent(text: &str, file_indent: &str, old_indent: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for line in text.split_inclusive('\n') {
        match line.strip_prefix(old_indent) {
            Some(rest) => {
                out.push_str(file_indent);
                out.push_str(rest);
            }
            None => out.push_str(line),
        }
    }
    out
}

/// Typographic quotes, dashes and spaces mapped to their ASCII forms.
fn unify(line: &str) -> String {
    line.chars()
        .map(|c| match c {
            '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{201B}' => '\'',
            '\u{201C}'..='\u{201F}' => '"',
            '\u{2010}'..='\u{2015}' | '\u{2212}' => '-',
            '\u{00A0}' | '\u{2000}'..='\u{200A}' | '\u{202F}' | '\u{205F}' | '\u{3000}' => ' ',
            c => c,
        })
        .collect()
}

/// The file line nearest to the first non-blank line of `old`, by edit
/// distance, when it is within 30% of the longer of the two.
fn closest_line(body: &str, old: &str) -> Option<(usize, String)> {
    let target: Vec<char> = lines(old)
        .into_iter()
        .map(str::trim)
        .find(|l| !l.is_empty())?
        .chars()
        .collect();
    let file = lines(body);
    if target.len() > HINT_TARGET_CHARS || file.len() > HINT_FILE_LINES {
        return None;
    }
    let mut best: Option<(usize, usize)> = None;
    for (index, line) in file.iter().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let candidate: Vec<char> = trimmed.chars().collect();
        let longer = target.len().max(candidate.len());
        if 10 * target.len().abs_diff(candidate.len()) > 3 * longer {
            continue;
        }
        let mut bound = 3 * longer / 10;
        if let Some((_, d)) = best {
            match d.checked_sub(1) {
                Some(below) => bound = bound.min(below),
                None => break,
            }
        }
        if let Some(d) = distance(&target, &candidate, bound) {
            best = Some((index, d));
        }
    }
    best.map(|(index, _)| {
        let shown: String = file[index].chars().take(HINT_SHOWN_CHARS).collect();
        (index + 1, shown)
    })
}

/// The Levenshtein distance of `a` and `b`, or `None` once it is sure to
/// be above `bound`. Only cells within `bound` of the diagonal are
/// computed.
fn distance(a: &[char], b: &[char], bound: usize) -> Option<usize> {
    let (rows, cols) = (a.len(), b.len());
    if rows.abs_diff(cols) > bound {
        return None;
    }
    let over = bound + 1;
    let mut prev: Vec<usize> = (0..=cols)
        .map(|j| if j <= bound { j } else { over })
        .collect();
    let mut cur = vec![over; cols + 1];
    for i in 1..=rows {
        let lo = i.saturating_sub(bound).max(1);
        let hi = (i + bound).min(cols);
        cur[lo - 1] = if lo == 1 && i <= bound { i } else { over };
        let mut row_min = cur[lo - 1];
        for j in lo..=hi {
            let substitute = prev[j - 1] + usize::from(a[i - 1] != b[j - 1]);
            let delete = prev[j] + 1;
            let insert = cur[j - 1] + 1;
            cur[j] = substitute.min(delete).min(insert).min(over);
            row_min = row_min.min(cur[j]);
        }
        if hi < cols {
            cur[hi + 1] = over;
        }
        if row_min > bound {
            return None;
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    let found = prev[cols];
    (found <= bound).then_some(found)
}

#[cfg(test)]
mod tests;
