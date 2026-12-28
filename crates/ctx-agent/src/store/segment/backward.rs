//! Reads of a session's last turns, backward from the readable end of its
//! active segment, one block at a time: the last answer, the answer a
//! wake-up carries and the turn ends a reconciliation recovers. Each read
//! parses every complete line it passes and stops at the first line before
//! which nothing can change its answer.
//!
//! The reads rely on the order writers keep: a turn's records come after
//! every record of the turns before it, so the first item or `state`
//! record of an earlier turn ends what a read needs.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io;
use std::path::Path;

use serde::Deserialize;

use super::super::record::{Kind, Probe, StateRecord};
use super::super::{LineAt, SkippedLine, StateDir, StoreError, io_error};
use super::pages::Readable;
use super::{AssistantText, TurnEnd, read_stable, turn_end};

/// The complete lines of a segment, last first.
pub(super) struct Backward {
    src: Readable,
    /// The `\n` that ends the next line back; `None` once the first line
    /// was returned.
    newline: Option<u64>,
}

impl Backward {
    pub(super) fn new(mut src: Readable) -> io::Result<Self> {
        let newline = src.rfind(0, u64::MAX)?;
        Ok(Self { src, newline })
    }

    /// The line before the one returned last: its offset and its bytes
    /// without the `\n`. Its start is searched for backward a block at a
    /// time, then the line is read whole.
    pub(super) fn prev(&mut self) -> io::Result<Option<(u64, Vec<u8>)>> {
        let Some(newline) = self.newline else {
            return Ok(None);
        };
        let start = self.src.rfind(0, newline)?.map_or(0, |n| n + 1);
        let line = self
            .src
            .line(start)?
            .ok_or_else(|| io::Error::from(io::ErrorKind::UnexpectedEof))?;
        self.newline = start.checked_sub(1);
        Ok(Some((start, line)))
    }
}

/// A non-assistant item as these reads see it: its turn.
#[derive(Deserialize)]
struct TurnOf {
    turn: u64,
}

/// A record as these reads see it.
enum Seen {
    State(StateRecord),
    Assistant(AssistantText),
    /// Any other item, by its turn.
    Item(u64),
    /// A record without a turn.
    Other,
}

impl Seen {
    /// `None` for a line that is not a record this build reads.
    fn read(line: &[u8]) -> Option<Self> {
        Some(match Probe::read(line)?.kind {
            Kind::State => Self::State(serde_json::from_slice(line).ok()?),
            Kind::Assistant => Self::Assistant(serde_json::from_slice(line).ok()?),
            Kind::User | Kind::ToolResult | Kind::Compaction => {
                Self::Item(serde_json::from_slice::<TurnOf>(line).ok()?.turn)
            }
            Kind::Header
            | Kind::Config
            | Kind::Meta
            | Kind::Queued
            | Kind::Clear
            | Kind::Stripped
            | Kind::StepOutcome
            | Kind::Recovery
            | Kind::TailRepaired => Self::Other,
        })
    }
}

/// What a backward read keeps of the records it passes.
trait Collect {
    /// Takes the next record back; false ends the read.
    fn see(&mut self, seen: Seen) -> bool;
}

/// Feeds the records of the session's active segment after its header,
/// last first, to a collector from `make` until it has what it needs.
/// When a rotation replaced the active segment during the read, the read
/// runs once more with a fresh collector.
fn read_back<C: Collect>(
    state: &StateDir,
    sid: &str,
    make: impl Fn() -> C,
) -> Result<(C, Vec<SkippedLine>), StoreError> {
    let dir = state.session(sid)?;
    read_stable(&dir, sid, |path, file| {
        let mut collect = make();
        let skipped = read_once(sid, path, file, &mut collect).map_err(io_error(path))?;
        Ok((collect, skipped))
    })
}

/// One backward read of the open segment `file`; returns the lines it
/// skipped.
fn read_once(
    sid: &str,
    path: &Path,
    file: File,
    collect: &mut impl Collect,
) -> io::Result<Vec<SkippedLine>> {
    let mut lines = Backward::new(Readable::open(file)?)?;
    let mut skipped = Vec::new();
    while let Some((at, line)) = lines.prev()? {
        if at == 0 {
            break;
        }
        match Seen::read(&line) {
            Some(seen) => {
                if !collect.see(seen) {
                    break;
                }
            }
            None => skipped.push(SkippedLine {
                session: sid.to_owned(),
                file: path.to_owned(),
                at: LineAt::Offset(at),
            }),
        }
    }
    Ok(skipped)
}

/// The end of a child's turn and the answer its wake-up carries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnBody {
    /// The turn's last turn-end record; `None` when the active segment no
    /// longer holds it.
    pub end: Option<TurnEnd>,
    /// The text parts, joined, of the turn's last assistant item with
    /// non-empty text.
    pub body: Option<String>,
    pub skipped: Vec<SkippedLine>,
}

struct LastText(Option<String>);

impl Collect for LastText {
    fn see(&mut self, seen: Seen) -> bool {
        if let Seen::Assistant(item) = seen {
            self.0 = item.text();
        }
        self.0.is_none()
    }
}

/// Reads session `sid` backward from the end of its active segment,
/// complete lines only, up to its last assistant item with non-empty
/// text. Returns that text and the lines skipped on the way.
pub fn read_last_text(
    state: &StateDir,
    sid: &str,
) -> Result<(Option<String>, Vec<SkippedLine>), StoreError> {
    let (last, skipped) = read_back(state, sid, || LastText(None))?;
    Ok((last.0, skipped))
}

struct BodyRead {
    turn: u64,
    end: Option<TurnEnd>,
    compact: bool,
    body: Option<String>,
}

impl Collect for BodyRead {
    fn see(&mut self, seen: Seen) -> bool {
        match seen {
            Seen::State(record) if record.turn == self.turn => {
                self.compact |= record.compact;
                if self.end.is_none() {
                    self.end = turn_end(&record);
                }
                true
            }
            Seen::Assistant(item) if item.turn == self.turn => {
                self.body = item.text();
                self.body.is_none()
            }
            Seen::State(StateRecord { turn, .. })
            | Seen::Assistant(AssistantText { turn, .. })
            | Seen::Item(turn) => turn >= self.turn,
            Seen::Other => true,
        }
    }
}

/// Reads turn `turn` of session `sid` backward from the end of its active
/// segment, complete lines only, up to the turn's last assistant item with
/// non-empty text, the first item or `state` record of an earlier turn, or
/// the header.
pub fn read_turn_body(state: &StateDir, sid: &str, turn: u64) -> Result<TurnBody, StoreError> {
    let (read, skipped) = read_back(state, sid, || BodyRead {
        turn,
        end: None,
        compact: false,
        body: None,
    })?;
    let compact = read.compact;
    Ok(TurnBody {
        end: read.end.map(|end| TurnEnd { compact, ..end }),
        body: read.body,
        skipped,
    })
}

/// The turn ends of a child above the last turn its parent recorded as
/// delivered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnEnds {
    /// Per turn, ascending: its last turn-end record and the text of its
    /// last assistant item with some.
    pub ends: Vec<(TurnEnd, Option<String>)>,
    /// The lowest `turn` of the `state` records the read passed.
    pub first: Option<u64>,
    /// The highest `turn` of the `state` records the read passed.
    pub last: Option<u64>,
    pub skipped: Vec<SkippedLine>,
}

struct EndsRead {
    after: u64,
    ends: BTreeMap<u64, TurnEnd>,
    texts: HashMap<u64, String>,
    compact: HashSet<u64>,
    first: Option<u64>,
    last: Option<u64>,
}

impl Collect for EndsRead {
    fn see(&mut self, seen: Seen) -> bool {
        match seen {
            Seen::State(record) => {
                self.first = Some(self.first.map_or(record.turn, |t| t.min(record.turn)));
                self.last = Some(self.last.map_or(record.turn, |t| t.max(record.turn)));
                if record.turn <= self.after {
                    return false;
                }
                if record.compact {
                    self.compact.insert(record.turn);
                }
                if let Some(end) = turn_end(&record) {
                    self.ends.entry(end.turn).or_insert(end);
                }
                true
            }
            Seen::Assistant(item) => {
                if item.turn <= self.after {
                    return false;
                }
                let turn = item.turn;
                if !self.texts.contains_key(&turn)
                    && let Some(text) = item.text()
                {
                    self.texts.insert(turn, text);
                }
                true
            }
            Seen::Item(turn) => turn > self.after,
            Seen::Other => true,
        }
    }
}

/// Reads session `sid` backward from the end of its active segment,
/// complete lines only, collecting every turn end above turn `after`, up
/// to the first item or `state` record of turn `after` or an earlier one,
/// or the header.
pub fn read_turn_ends(state: &StateDir, sid: &str, after: u64) -> Result<TurnEnds, StoreError> {
    let (mut read, skipped) = read_back(state, sid, || EndsRead {
        after,
        ends: BTreeMap::new(),
        texts: HashMap::new(),
        compact: HashSet::new(),
        first: None,
        last: None,
    })?;
    let ends = std::mem::take(&mut read.ends)
        .into_values()
        .map(|end| {
            let compact = read.compact.contains(&end.turn);
            (TurnEnd { compact, ..end }, read.texts.remove(&end.turn))
        })
        .collect();
    Ok(TurnEnds {
        ends,
        first: read.first,
        last: read.last,
        skipped,
    })
}
