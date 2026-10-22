//! Reads of a session's last turns, backward from the readable end of its
//! active segment, one block at a time: the answer a wake-up carries and
//! the turn ends a reconciliation recovers. Each read parses every
//! complete line it passes and stops at the first line before which
//! nothing can change its answer.
//!
//! Both reads rely on the order writers keep: a turn's records come after
//! every record of the turns before it, so the first item or `state`
//! record of an earlier turn ends what a read needs.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io;
use std::path::Path;

use serde::Deserialize;

use super::super::record::{Kind, Probe, StateRecord};
use super::super::{LineAt, SkippedLine, StateDir, StoreError};
use super::pages::{BLOCK, Readable};
use super::{AssistantText, TurnEnd, active_header, open_active, read_header};

/// The complete lines of a segment, last first.
struct Backward {
    src: Readable,
    /// The bytes read from `base` on, up to the end of the line returned
    /// last, then that line.
    held: Vec<u8>,
    base: u64,
    /// Where the line returned last starts in `held`.
    returned: usize,
}

impl Backward {
    fn new(src: Readable) -> Self {
        let base = src.end();
        Self {
            src,
            held: Vec::new(),
            base,
            returned: 0,
        }
    }

    /// The line before the one returned last: its offset and its bytes
    /// without the `\n`. Reads one block at a time until it holds the `\n`
    /// that ends the line before it, or the file's first byte.
    fn prev(&mut self) -> io::Result<Option<(u64, &[u8])>> {
        self.held.truncate(self.returned);
        if self.held.is_empty() {
            if self.base == 0 {
                return Ok(None);
            }
            self.extend()?;
        }
        // The line ends with the last byte held; the bytes before it not
        // searched yet are the first `unsearched`.
        let mut unsearched = self.held.len() - 1;
        let start = loop {
            if let Some(i) = self.held[..unsearched].iter().rposition(|&b| b == b'\n') {
                break i + 1;
            }
            if self.base == 0 {
                break 0;
            }
            unsearched = self.extend()?;
        };
        self.returned = start;
        let end = self.held.len() - 1;
        Ok(Some((self.base + start as u64, &self.held[start..end])))
    }

    /// Puts the block before `base` in front of the bytes held and returns
    /// its length.
    fn extend(&mut self) -> io::Result<usize> {
        let index = (self.base - 1) / BLOCK;
        let start = index * BLOCK;
        let want = usize::try_from(self.base - start).map_err(io::Error::other)?;
        let block = self.src.block(index)?;
        let Some(bytes) = block.get(..want) else {
            return Err(io::ErrorKind::UnexpectedEof.into());
        };
        self.held.splice(0..0, bytes.iter().copied());
        self.returned += want;
        self.base = start;
        Ok(want)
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
            Kind::Header | Kind::Config | Kind::Meta | Kind::Queued | Kind::Clear => Self::Other,
        })
    }
}

fn turn_end(record: &StateRecord) -> Option<TurnEnd> {
    record.status.map(|status| TurnEnd {
        turn: record.turn,
        state: record.state,
        status,
        reason: record.reason,
        compact: false,
        wake: record.wake,
    })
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
    let mut collect = make();
    let (segment, skipped) = read_once(&dir, sid, &mut collect)?;
    if segment == active_header(&dir)?.map(|h| h.segment) {
        return Ok((collect, skipped));
    }
    let mut collect = make();
    let (_, skipped) = read_once(&dir, sid, &mut collect)?;
    Ok((collect, skipped))
}

/// One backward read; returns the header `segment` of the file it read and
/// the lines it skipped.
fn read_once(
    dir: &Path,
    sid: &str,
    collect: &mut impl Collect,
) -> Result<(Option<u64>, Vec<SkippedLine>), StoreError> {
    let Some((path, file)) = open_active(dir)? else {
        return Err(StoreError::NotFound {
            session: sid.to_owned(),
        });
    };
    let io = |source| StoreError::io(&path, source);
    let segment = read_header(&file).map_err(io)?.map(|h| h.segment);
    let mut lines = Backward::new(Readable::open(file).map_err(io)?);
    let mut skipped = Vec::new();
    while let Some((at, line)) = lines.prev().map_err(io)? {
        if at == 0 {
            break;
        }
        match Seen::read(line) {
            Some(seen) => {
                if !collect.see(seen) {
                    break;
                }
            }
            None => skipped.push(SkippedLine {
                session: sid.to_owned(),
                file: path.clone(),
                at: LineAt::Offset(at),
            }),
        }
    }
    Ok((segment, skipped))
}

/// The end of a child's turn and the answer its wake-up carries.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TurnBody {
    /// The turn's last turn-end record; `None` when the active segment no
    /// longer holds it.
    pub end: Option<TurnEnd>,
    /// The text parts, joined, of the turn's last assistant item with
    /// non-empty text.
    pub body: Option<String>,
    pub skipped: Vec<SkippedLine>,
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
#[derive(Debug, Clone, Default, PartialEq, Eq)]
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
