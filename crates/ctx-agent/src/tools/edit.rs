//! The edit tool: replaces text in a file. An exact match is tried first,
//! then three passes that forgive trailing whitespace, an indentation
//! offset and typographic look-alikes, line by line.

use std::borrow::Cow;
use std::fmt::Write as _;
use std::io;
use std::path::Path;

use super::args::EditArgs;
use super::file::{
    Ledger, MAX_FILE_BYTES, State, Target, dangling, lines, open_nonblocking, read_all, resolve,
    store, store_stale,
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
struct Match<'a> {
    start: usize,
    end: usize,
    line: usize,
    replacement: &'a str,
    indent: Option<(&'a str, &'a str)>,
}

struct Matches<'a> {
    count: usize,
    kept: Vec<Match<'a>>,
    replace_all: bool,
}

impl<'a> Matches<'a> {
    fn push(&mut self, found: Match<'a>) {
        self.count += 1;
        // One extra line tells line_list when to append "...".
        if self.replace_all || self.count <= LISTED_LINES + 1 {
            self.kept.push(found);
        }
    }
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
    if args.replace_all {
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
    let old = line_endings(&args.old_string, crlf);
    let new = line_endings(&args.new_string, crlf);
    let (pass, matches) = find(body, &old, &new, crlf, args.replace_all, state);
    if pass != Pass::Exact || (state == State::Stale && matches.count != 1) {
        ledger.check(shown, &meta)?;
    }
    if matches.count == 0 {
        return Err(no_match(shown, body, &old));
    }
    if matches.count > 1 && !args.replace_all {
        let after = pass
            .name()
            .map(|name| format!(" after {name} normalization"))
            .unwrap_or_default();
        let starts: Vec<usize> = matches.kept.iter().map(|m| m.line).collect();
        return Err(format!(
            "old_string matches {} times{after} (lines {}); add surrounding lines to make it unique or set replace_all.",
            matches.count,
            line_list(&starts)
        ));
    }
    let (edited, starts) = apply(body, &matches.kept);
    let content = format!("{bom}{edited}");
    if state == State::Current {
        let full = ledger.full(&meta);
        let written = store(shown, &Target::Existing { path, meta }, content.as_bytes())?;
        ledger.record(&written, full);
    } else {
        store_stale(shown, &path, file, &meta, content.as_bytes(), ledger)?;
    }
    let mut result = format!(
        "Edited {shown}: {} replacement(s) at line(s) {}",
        matches.count,
        line_list(&starts)
    );
    if state == State::Stale {
        let _ = write!(
            result,
            "\nNote: {shown} changed on disk since your last read; exact match applied."
        );
    } else if let Some(name) = pass.name() {
        let _ = write!(
            result,
            "\nNote: old_string matched only after {name} normalization; check the result."
        );
    }
    Ok(result)
}

fn no_match(shown: &str, body: &str, old: &str) -> String {
    let mut message = format!(
        "old_string not found in {shown}. It must match the file exactly, including whitespace and indentation. Read the file again and copy the text."
    );
    if let Some((line, text)) = closest_line(body, old) {
        let _ = write!(message, "\nClosest line ({line}): {text}");
    }
    message
}

fn line_endings(text: &str, crlf: bool) -> Cow<'_, str> {
    if !crlf {
        return Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len());
    let mut previous = '\0';
    for c in text.chars() {
        if c == '\n' && previous != '\r' {
            out.push('\r');
        }
        out.push(c);
        previous = c;
    }
    Cow::Owned(out)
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
fn apply(body: &str, chosen: &[Match<'_>]) -> (String, Vec<usize>) {
    let mut out = String::with_capacity(body.len());
    let mut starts = Vec::with_capacity(chosen.len());
    let mut line = 1;
    let mut at = 0;
    for m in chosen {
        let kept = &body[at..m.start];
        line += kept.matches('\n').count();
        out.push_str(kept);
        starts.push(line);
        if let Some((file_indent, old_indent)) = m.indent {
            reindent(&mut out, m.replacement, file_indent, old_indent);
        } else {
            out.push_str(m.replacement);
        }
        line += m.replacement.matches('\n').count();
        at = m.end;
    }
    out.push_str(&body[at..]);
    (out, starts)
}

/// The first pass that finds `old` in `body`, and its matches.
fn find<'a>(
    body: &'a str,
    old: &'a str,
    new: &'a str,
    crlf: bool,
    replace_all: bool,
    state: State,
) -> (Pass, Matches<'a>) {
    let mut found = Matches {
        count: 0,
        kept: Vec::new(),
        replace_all,
    };
    exact(body, old, new, state, &mut found);
    if found.count > 0 || state == State::Stale {
        return (Pass::Exact, found);
    }
    let old_lines = OldLines::new(old, new, crlf);
    let spans = line_spans(body);
    for pass in [
        Pass::TrailingWhitespace,
        Pass::IndentationOffset,
        Pass::UnicodeEquivalence,
    ] {
        old_lines.matches(body, &spans, pass, &mut found);
        if found.count > 0 {
            return (pass, found);
        }
    }
    (Pass::Exact, found)
}

fn exact<'a>(body: &str, old: &str, new: &'a str, state: State, found: &mut Matches<'a>) {
    let mut line = 1;
    let mut counted = 0;
    for (start, _) in body.match_indices(old) {
        line += body[counted..start].matches('\n').count();
        counted = start;
        found.push(Match {
            start,
            end: start + old.len(),
            line,
            replacement: new,
            indent: None,
        });
    }
    // Without a current read, even an overlapping second match is ambiguous.
    if state != State::Current
        && !found.replace_all
        && found.count == 1
        && let Some(start) = body.rfind(old)
        && start != counted
    {
        found.push(Match {
            start,
            end: start + old.len(),
            line: line + body[counted..start].matches('\n').count(),
            replacement: new,
            indent: None,
        });
    }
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

    fn matches(
        &self,
        body: &'a str,
        spans: &[(usize, usize)],
        pass: Pass,
        found: &mut Matches<'a>,
    ) {
        let n = self.lines.len();
        let mut i = 0;
        while i + n <= spans.len() {
            let window: Vec<&str> = spans[i..i + n].iter().map(|&(s, e)| &body[s..e]).collect();
            let mut indent = None;
            let matched = match pass {
                Pass::IndentationOffset => {
                    indent = indentation(&window, &self.lines);
                    indent.is_some()
                }
                Pass::UnicodeEquivalence => {
                    same(&window, &self.lines, |l| trailing(&unify(l)).to_owned())
                }
                Pass::TrailingWhitespace | Pass::Exact => {
                    same(&window, &self.lines, |l| trailing(l).to_owned())
                }
            };
            if matched {
                found.push(Match {
                    start: spans[i].0,
                    end: spans[i + n - 1].1,
                    line: i + 1,
                    replacement: self.replacement,
                    indent,
                });
                i += n;
            } else {
                i += 1;
            }
        }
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
fn reindent(out: &mut String, text: &str, file_indent: &str, old_indent: &str) {
    for line in text.split_inclusive('\n') {
        match line.strip_prefix(old_indent) {
            Some(rest) => {
                out.push_str(file_indent);
                out.push_str(rest);
            }
            None => out.push_str(line),
        }
    }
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
