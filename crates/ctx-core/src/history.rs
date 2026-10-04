//! Pages of a session's event log read back into the sandbox by `ctx
//! history`: the readable kinds, the attribution of frames to agents,
//! and the size bounds of one page.
//!
//! A page line is one compact JSON object, `{"seq", "type", "data"}`:
//! the stored frame without `v` and `sid`. A line read from the
//! fork-prefix snapshot carries `pos`, its 1-based line in the
//! snapshot, in place of `seq`.

use std::collections::{HashMap, VecDeque};
use std::io;
use std::path::{Path, PathBuf};

use serde::Serialize;
use serde_json::{Map, Value};

use crate::fork;
use crate::store::{Store, StoreError};
use ctx_wire::wire::EventFrame;

/// The kinds a page returns when the caller names none.
pub const DEFAULT_KINDS: [&str; 10] = [
    "agent.started",
    "agent.engine",
    "agent.model",
    "agent.input",
    "turn.started",
    "turn.interrupted",
    "agent.text",
    "tool.started",
    "tool.finished",
    "agent.finished",
];

/// Streamed command output, readable only when named.
pub const OUTPUT_KIND: &str = "tool.output";

/// The bytes a page holds when the caller sets no bound.
pub const DEFAULT_MAX_BYTES: usize = 8192;
/// The smallest byte bound a caller may set.
pub const MIN_MAX_BYTES: usize = 1024;
/// The largest byte bound a caller may set.
pub const MAX_MAX_BYTES: usize = 262_144;
/// The most lines one page holds, and the default.
pub const MAX_LIMIT: usize = 1000;

/// The smallest string length a trim keeps head and tail of; below it
/// an oversized frame's `data` is dropped whole.
const MIN_TRIM: usize = 64;

/// Whether `ctx history` can ever return frames of this kind.
pub fn readable_kind(kind: &str) -> bool {
    kind == OUTPUT_KIND || DEFAULT_KINDS.contains(&kind)
}

/// What one history read covers, decided by the session task.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HistoryScope {
    /// The log of this agent: the caller itself or one of its
    /// ancestors.
    Agent(String),
    /// The session's fork-prefix snapshot at this path.
    Prefix(PathBuf),
}

/// One page request, already validated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageQuery {
    /// The exclusive lower bound: a log seq, or a snapshot position.
    pub after: u64,
    /// The inclusive upper bound; `None` reads to the head, and a value
    /// past the head reads to the head.
    pub through: Option<u64>,
    /// Take the newest matching frames instead of the oldest.
    pub tail: bool,
    /// The kinds the page returns.
    pub kinds: Vec<String>,
    /// The most lines on the page.
    pub limit: usize,
    /// The most bytes on the page, each line counted with its newline.
    pub max_bytes: usize,
}

impl Default for PageQuery {
    fn default() -> Self {
        Self {
            after: 0,
            through: None,
            tail: false,
            kinds: DEFAULT_KINDS.iter().map(|k| (*k).to_owned()).collect(),
            limit: MAX_LIMIT,
            max_bytes: DEFAULT_MAX_BYTES,
        }
    }
}

/// The range of the page after this one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageRange {
    pub after: u64,
    pub through: u64,
}

/// One page: its lines in log order, and the next page's range when a
/// matching frame in range was not returned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Page {
    pub lines: Vec<String>,
    pub next: Option<PageRange>,
}

/// Attributes log frames to agents. Fed every frame in log order from
/// seq 1, it answers for each frame the agent it belongs to.
#[derive(Debug, Default)]
pub struct Attribution {
    /// The agent of the most recent `tool.started` per call id.
    calls: HashMap<String, String>,
}

impl Attribution {
    /// The agent `frame` belongs to: its `agent_id`, or for
    /// `tool.output` and `tool.finished` the agent of the most recent
    /// `tool.started` with the same `call_id` fed before it. `None` when
    /// the frame names no agent or pairs with no start. Every
    /// `tool.started` replaces any earlier pairing of its call id, so
    /// call ids reused across agents or daemon restarts pair with their
    /// latest start.
    pub fn owner<'a>(&'a mut self, frame: &'a EventFrame) -> Option<&'a str> {
        let field = |name: &str| frame.data.get(name).and_then(Value::as_str);
        match frame.r#type.as_str() {
            "tool.started" => {
                let agent = field("agent_id");
                if let Some(call) = field("call_id") {
                    match agent {
                        Some(agent) => {
                            self.calls.insert(call.to_owned(), agent.to_owned());
                        }
                        None => {
                            self.calls.remove(call);
                        }
                    }
                }
                agent
            }
            "tool.output" | "tool.finished" => field("call_id")
                .and_then(|call| self.calls.get(call))
                .map(String::as_str),
            _ => field("agent_id"),
        }
    }
}

/// Whether the query asks for this frame's kind. Non-final
/// `agent.text` frames are never returned.
fn wanted(frame: &EventFrame, kinds: &[String]) -> bool {
    kinds.contains(&frame.r#type)
        && !(frame.r#type == "agent.text" && frame.data.get("final") == Some(&Value::Bool(false)))
}

/// Reads one page of `agent`'s log: every wanted frame attributed to it
/// in the query's range. The scan starts at seq 1 whatever the range,
/// since a frame in range may pair with a start below it. The head is
/// read once up front; frames appended later fall past the page's
/// range.
///
/// # Errors
///
/// Returns the store's error when the log cannot be read.
pub fn read_log(
    store: &dyn Store,
    sid: &str,
    agent: &str,
    query: &PageQuery,
) -> Result<Page, StoreError> {
    let head = store.last_seq(sid)?;
    let through = query.through.map_or(head, |through| through.min(head));
    let mut pager = Pager::new(query, Key::Seq);
    if query.after < through {
        let mut owners = Attribution::default();
        store.scan_events(sid, &mut |frame| {
            if frame.seq > through {
                return false;
            }
            let mine = owners.owner(&frame) == Some(agent);
            if frame.seq <= query.after || !mine || !wanted(&frame, &query.kinds) {
                return true;
            }
            pager.offer(frame.seq, frame)
        })?;
    }
    Ok(pager.finish(query.after, through))
}

/// Reads one page of the fork-prefix snapshot at `path`, addressed by
/// 1-based line position. Every frame of a wanted kind is returned; the
/// snapshot holds only the parent roots' history.
///
/// # Errors
///
/// Returns an error when the snapshot cannot be read or parsed.
pub fn read_prefix(path: &Path, query: &PageQuery) -> io::Result<Page> {
    let frames = fork::read_prefix_snapshot(path)?;
    let head = u64::try_from(frames.len()).unwrap_or(u64::MAX);
    let through = query.through.map_or(head, |through| through.min(head));
    let mut pager = Pager::new(query, Key::Pos);
    for (pos, frame) in (1..=through).zip(frames) {
        if pos > query.after && wanted(&frame, &query.kinds) && !pager.offer(pos, frame) {
            break;
        }
    }
    Ok(pager.finish(query.after, through))
}

/// Which field addresses a page line.
#[derive(Debug, Clone, Copy)]
enum Key {
    Seq,
    Pos,
}

/// One page line as printed.
#[derive(Serialize)]
struct Line<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    seq: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pos: Option<u64>,
    r#type: &'a str,
    data: &'a Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    trimmed: Option<u64>,
}

fn render_line(key: Key, at: u64, kind: &str, data: &Value, trimmed: Option<u64>) -> String {
    let (seq, pos) = match key {
        Key::Seq => (Some(at), None),
        Key::Pos => (None, Some(at)),
    };
    let line = Line {
        seq,
        pos,
        r#type: kind,
        data,
        trimmed,
    };
    serde_json::to_string(&line).expect("a page line serializes: its keys are strings")
}

/// The line for a frame that alone exceeds `max_bytes`: every string in
/// its `data`, at any depth, longer than L bytes keeps its first and
/// last L/2 bytes around a marker, for the largest L in `max_bytes`,
/// `max_bytes`/2, ... down to [`MIN_TRIM`] under which the line fits;
/// when none fits, `data` becomes `{}`. The line states the bytes cut.
fn trimmed_line(key: Key, at: u64, frame: &EventFrame, max_bytes: usize) -> String {
    let mut limit = max_bytes;
    while limit >= MIN_TRIM {
        let mut data = frame.data.clone();
        let cut = trim_strings(&mut data, limit);
        let line = render_line(key, at, &frame.r#type, &data, Some(cut));
        if line.len() < max_bytes {
            return line;
        }
        limit /= 2;
    }
    let whole = serde_json::to_string(&frame.data).map_or(0, |data| data.len());
    let cut = u64::try_from(whole.saturating_sub(2)).unwrap_or(u64::MAX);
    render_line(
        key,
        at,
        &frame.r#type,
        &Value::Object(Map::new()),
        Some(cut),
    )
}

/// Trims every string value longer than `limit` bytes to its head and
/// tail around a marker, cut on char boundaries; returns the bytes cut.
fn trim_strings(value: &mut Value, limit: usize) -> u64 {
    match value {
        Value::String(text) if text.len() > limit => {
            let head_end = floor_boundary(text, limit / 2);
            let tail_start = ceil_boundary(text, text.len() - limit / 2);
            let cut = tail_start - head_end;
            *text = format!(
                "{}[... {cut} bytes trimmed ...]{}",
                &text[..head_end],
                &text[tail_start..]
            );
            u64::try_from(cut).unwrap_or(u64::MAX)
        }
        Value::Array(items) => items.iter_mut().map(|item| trim_strings(item, limit)).sum(),
        Value::Object(fields) => fields
            .values_mut()
            .map(|field| trim_strings(field, limit))
            .sum(),
        _ => 0,
    }
}

fn floor_boundary(s: &str, mut i: usize) -> usize {
    while !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

fn ceil_boundary(s: &str, mut i: usize) -> usize {
    while !s.is_char_boundary(i) {
        i += 1;
    }
    i
}

/// Fills one page from matching frames offered in log order. A forward
/// page takes frames while each fits both bounds and stops at the first
/// that does not. A tail page keeps the newest run of frames that fits.
/// A frame that alone exceeds the byte bound opens its page trimmed;
/// anywhere else it ends the page.
struct Pager<'q> {
    query: &'q PageQuery,
    key: Key,
    lines: VecDeque<(u64, String)>,
    bytes: usize,
    /// Matching frames offered, returned or not.
    matched: usize,
    /// A forward page ended with a matching frame left over.
    more: bool,
    /// Under `tail`, the newest frame when it alone exceeds the bound;
    /// it opens the page trimmed, ahead of the older lines kept.
    oversized: Option<(u64, EventFrame)>,
}

impl<'q> Pager<'q> {
    fn new(query: &'q PageQuery, key: Key) -> Self {
        Self {
            query,
            key,
            lines: VecDeque::new(),
            bytes: 0,
            matched: 0,
            more: false,
            oversized: None,
        }
    }

    /// Offers the next matching frame; false once a forward page is
    /// full.
    fn offer(&mut self, at: u64, frame: EventFrame) -> bool {
        self.matched += 1;
        let line = render_line(self.key, at, &frame.r#type, &frame.data, None);
        let size = line.len() + 1;
        let max_bytes = self.query.max_bytes;
        if self.query.tail {
            if size > max_bytes {
                // A newer oversized frame leaves the one held ending the
                // page, and everything older out of reach.
                if self.oversized.replace((at, frame)).is_some() {
                    self.lines.clear();
                    self.bytes = 0;
                }
                return true;
            }
            // A newer frame that fits leaves the oversized one ending the
            // page, and everything older out of reach.
            if self.oversized.take().is_some() {
                self.lines.clear();
                self.bytes = 0;
            }
            self.lines.push_back((at, line));
            self.bytes += size;
            while self.lines.len() > self.query.limit || self.bytes > max_bytes {
                if let Some((_, dropped)) = self.lines.pop_front() {
                    self.bytes -= dropped.len() + 1;
                }
            }
            return true;
        }
        if self.lines.is_empty() && size > max_bytes {
            let line = trimmed_line(self.key, at, &frame, max_bytes);
            self.bytes += line.len() + 1;
            self.lines.push_back((at, line));
            return true;
        }
        if self.lines.len() >= self.query.limit || self.bytes + size > max_bytes {
            self.more = true;
            return false;
        }
        self.bytes += size;
        self.lines.push_back((at, line));
        true
    }

    fn finish(mut self, after: u64, through: u64) -> Page {
        if let Some((at, frame)) = self.oversized.take() {
            // The trimmed opener first, then the newest older lines that
            // still fit beside it.
            let opener = trimmed_line(self.key, at, &frame, self.query.max_bytes);
            let mut room = self.query.max_bytes.saturating_sub(opener.len() + 1);
            let mut kept = 0;
            for (_, line) in self.lines.iter().rev() {
                if kept + 1 >= self.query.limit || line.len() + 1 > room {
                    break;
                }
                room -= line.len() + 1;
                kept += 1;
            }
            let unreachable = self.lines.len() - kept;
            self.lines.drain(..unreachable);
            self.lines.push_back((at, opener));
        }
        let next = if self.query.tail {
            match self.lines.front() {
                Some(&(first, _)) if self.matched > self.lines.len() => Some(PageRange {
                    after,
                    through: first - 1,
                }),
                _ => None,
            }
        } else {
            match self.lines.back() {
                Some(&(last, _)) if self.more => Some(PageRange {
                    after: last,
                    through,
                }),
                _ => None,
            }
        };
        Page {
            lines: self.lines.into_iter().map(|(_, line)| line).collect(),
            next,
        }
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests unwrap on failure")]
mod tests {
    use super::*;

    use serde_json::json;

    fn frame(seq: u64, kind: &str, data: Value) -> EventFrame {
        EventFrame {
            v: 1,
            sid: "s".to_owned(),
            seq,
            r#type: kind.to_owned(),
            data,
        }
    }

    fn started(seq: u64, agent: &str, call: &str) -> EventFrame {
        frame(
            seq,
            "tool.started",
            json!({"agent_id": agent, "call_id": call, "tool": "bash", "args": {}}),
        )
    }

    fn finished(seq: u64, call: &str, result: &str) -> EventFrame {
        frame(
            seq,
            "tool.finished",
            json!({"call_id": call, "ok": true, "result": result}),
        )
    }

    fn output(seq: u64, call: &str, chunk: &str) -> EventFrame {
        frame(seq, "tool.output", json!({"call_id": call, "chunk": chunk}))
    }

    /// The seqs of `frames` attributed to `agent`.
    fn owned_by(frames: &[EventFrame], agent: &str) -> Vec<u64> {
        let mut owners = Attribution::default();
        frames
            .iter()
            .filter(|f| owners.owner(f) == Some(agent))
            .map(|f| f.seq)
            .collect()
    }

    #[test]
    fn a_siblings_frames_on_a_shared_call_id_stay_with_the_sibling() {
        let frames = [
            started(1, "a2", "k1"),
            finished(2, "k1", "mine"),
            started(3, "a3", "k1"),
            output(4, "k1", "theirs"),
            finished(5, "k1", "theirs"),
        ];
        assert_eq!(owned_by(&frames, "a2"), [1, 2]);
        assert_eq!(owned_by(&frames, "a3"), [3, 4, 5]);
    }

    #[test]
    fn a_call_id_reused_after_a_restart_pairs_with_its_latest_start() {
        // Helper call ids restart at c1 with every daemon.
        let frames = [
            started(1, "a1", "c1"),
            finished(2, "c1", "first life"),
            started(3, "a2", "c1"),
            finished(4, "c1", "second life"),
            started(5, "a1", "c1"),
            finished(6, "c1", "third life"),
        ];
        assert_eq!(owned_by(&frames, "a1"), [1, 2, 5, 6]);
        assert_eq!(owned_by(&frames, "a2"), [3, 4]);
    }

    #[test]
    fn output_and_finishes_without_a_start_belong_to_nobody() {
        let frames = [
            output(1, "k9", "orphan"),
            finished(2, "k9", "orphan"),
            frame(3, "agent.input", json!({"agent_id": "a1", "text": "hi"})),
            frame(4, "log", json!({"level": "warn", "message": "x"})),
        ];
        let mut owners = Attribution::default();
        let found: Vec<Option<String>> = frames
            .iter()
            .map(|f| owners.owner(f).map(str::to_owned))
            .collect();
        assert_eq!(found, [None, None, Some("a1".to_owned()), None]);
    }

    fn query(max_bytes: usize) -> PageQuery {
        PageQuery {
            max_bytes,
            ..PageQuery::default()
        }
    }

    fn text(seq: u64, body: &str) -> EventFrame {
        frame(
            seq,
            "agent.text",
            json!({"agent_id": "a1", "text": body, "final": true}),
        )
    }

    /// Offers every frame to a fresh pager, as a scan would.
    fn page(query: &PageQuery, frames: Vec<EventFrame>, through: u64) -> Page {
        let mut pager = Pager::new(query, Key::Seq);
        for frame in frames {
            if !pager.offer(frame.seq, frame) {
                break;
            }
        }
        pager.finish(query.after, through)
    }

    #[test]
    fn an_oversized_first_frame_opens_its_page_trimmed_head_and_tail() {
        let body = format!("HEAD{}TAIL", "é".repeat(2000));
        let page = page(&query(1024), vec![text(7, &body), text(8, "next")], 8);
        let line: Value = serde_json::from_str(&page.lines[0]).unwrap();
        assert!(page.lines[0].len() < 1024);
        let kept = line["data"]["text"].as_str().unwrap();
        assert!(kept.starts_with("HEAD") && kept.ends_with("TAIL"), "{kept}");
        assert!(kept.contains(" bytes trimmed ...]"));
        assert!(line["trimmed"].as_u64().unwrap() > 0);
        assert_eq!(line["seq"], 7);
        // The page goes on past the trimmed opener.
        assert_eq!(page.lines.len(), 2);
        assert_eq!(page.next, None);
    }

    #[test]
    fn an_oversized_frame_past_the_first_ends_the_page() {
        let big = "x".repeat(4000);
        let page = page(&query(1024), vec![text(1, "small"), text(2, &big)], 2);
        assert_eq!(page.lines.len(), 1);
        assert_eq!(
            page.next,
            Some(PageRange {
                after: 1,
                through: 2
            })
        );
    }

    #[test]
    fn a_frame_too_wide_to_trim_keeps_an_empty_data_object() {
        // Thousands of short strings: no string is long enough to trim.
        let data: Vec<String> = (0..2000).map(|i| format!("s{i}")).collect();
        let wide = frame(3, "agent.input", json!({"agent_id": "a1", "parts": data}));
        let page = page(&query(1024), vec![wide], 3);
        let line: Value = serde_json::from_str(&page.lines[0]).unwrap();
        assert_eq!(line["data"], json!({}));
        assert!(line["trimmed"].as_u64().unwrap() > 0);
    }

    #[test]
    fn a_tail_page_keeps_the_newest_run_that_fits_in_log_order() {
        let mut q = query(1024);
        q.tail = true;
        q.limit = 2;
        let frames = (1..=5).map(|seq| text(seq, "x")).collect();
        let page = page(&q, frames, 5);
        assert_eq!(page_seqs(&page), [4, 5]);
        assert_eq!(
            page.next,
            Some(PageRange {
                after: 0,
                through: 3
            })
        );
    }

    fn page_seqs(page: &Page) -> Vec<u64> {
        page.lines
            .iter()
            .map(|l| {
                serde_json::from_str::<Value>(l).unwrap()["seq"]
                    .as_u64()
                    .unwrap()
            })
            .collect()
    }

    #[test]
    fn a_tail_page_opens_with_its_oversized_newest_frame_trimmed() {
        let mut q = query(1024);
        q.tail = true;
        let big = "y".repeat(5000);

        // Older lines that still fit beside the trimmed opener stay.
        let fits = page(&q, vec![text(1, "old"), text(2, &big)], 2);
        assert_eq!(page_seqs(&fits), [1, 2]);
        let line: Value = serde_json::from_str(&fits.lines[1]).unwrap();
        assert!(line["trimmed"].as_u64().unwrap() > 0);
        assert!(fits.lines.iter().map(|l| l.len() + 1).sum::<usize>() <= 1024);
        assert_eq!(fits.next, None);

        // One that does not fit beside it ends the page.
        let wide = "a".repeat(600);
        let ends = page(&q, vec![text(1, &wide), text(2, &big)], 2);
        assert_eq!(page_seqs(&ends), [2]);
        assert_eq!(
            ends.next,
            Some(PageRange {
                after: 0,
                through: 1
            })
        );
    }

    #[test]
    fn under_tail_an_oversized_frame_below_the_newest_ends_the_page() {
        let mut q = query(1024);
        q.tail = true;
        let big = "y".repeat(5000);
        let frames = vec![text(1, "old"), text(2, &big), text(3, "new")];
        let page = page(&q, frames, 3);
        assert_eq!(page_seqs(&page), [3]);
        assert_eq!(
            page.next,
            Some(PageRange {
                after: 0,
                through: 2
            })
        );
    }

    #[test]
    fn under_tail_an_older_oversized_frame_is_never_skipped() {
        let mut q = query(1024);
        q.tail = true;
        let big = "y".repeat(5000);
        let frames = vec![text(1, "small"), text(2, &big), text(3, &big)];
        let newest = page(&q, frames.clone(), 3);
        assert_eq!(page_seqs(&newest), [3]);
        let line: Value = serde_json::from_str(&newest.lines[0]).unwrap();
        assert!(line["trimmed"].as_u64().unwrap() > 0);
        let next = newest.next.unwrap();
        assert_eq!(
            next,
            PageRange {
                after: 0,
                through: 2
            }
        );

        let q = PageQuery {
            through: Some(next.through),
            ..q
        };
        let below: Vec<EventFrame> = frames
            .into_iter()
            .filter(|f| f.seq <= next.through)
            .collect();
        let older = page(&q, below, next.through);
        assert_eq!(page_seqs(&older), [1, 2]);
        assert_eq!(older.next, None);
    }

    #[test]
    fn non_final_text_is_never_wanted() {
        let kinds = PageQuery::default().kinds;
        let delta = frame(
            1,
            "agent.text",
            json!({"agent_id": "a1", "text": "par", "final": false}),
        );
        assert!(!wanted(&delta, &kinds));
        assert!(wanted(&text(2, "done"), &kinds));
    }
}
