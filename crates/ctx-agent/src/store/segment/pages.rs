//! The page read of `session.history`. Every segment is opened before any
//! item is read, and read only up to its readable end, the end of its last
//! complete line when it was opened. The first item of a page is searched
//! for on byte offsets in the first segment that holds an id above
//! `after`; the read then goes forward through that segment and the later
//! ones.
//!
//! Every read starts on a block boundary and ends on one or at the readable
//! end. A search for a `\n` reads one block at a time, and a line read
//! whole reads no block past the one that holds its `\n`. Each probe is
//! interpolated from the ids at the interval's bounds, and the search falls
//! back to bisection once a probe fails to halve it.
//!
//! The search relies on the order writers keep in a segment: line 2 is
//! item 1; in a segment numbered above 1, line 3 is the rewrite's
//! compaction item; the item lines after those ascend by id. The read
//! checks that order on every line it sees and ends with
//! [`Paged::Unordered`] when it breaks, so the caller can scan instead.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use super::super::record::{Item, Kind, Prefix, Probe, Record, item_id};
use super::super::{LineAt, SkippedLine, StoreError};
use super::{HistoryInfo, Unordered, active_header, archives, open_active, open_existing};

/// The unit of every read.
const BLOCK: u64 = 4 << 10;
/// The blocks a segment keeps from its latest reads.
const KEPT: usize = 4;
/// The bytes read at a line start to place the line when its prefix does
/// not tell sooner.
const HEAD: usize = 4 << 10;
/// Bounds this close end the search; the read goes forward from there.
const NARROW: u64 = 16 << 10;
/// The largest read of the forward read.
const FORWARD: u64 = 16 << 10;

/// The outcome of a page read.
pub(super) enum Paged<S> {
    Read(S, HistoryInfo),
    /// A segment's first lines are not the ones writers put there, or two
    /// item lines the read saw do not ascend with their offsets.
    Unordered(Unordered),
}

/// Why the read stopped early.
enum Halt {
    Store(StoreError),
    Unordered { file: PathBuf, at: u64 },
}

impl From<StoreError> for Halt {
    fn from(e: StoreError) -> Self {
        Self::Store(e)
    }
}

fn io_error(path: &Path) -> impl FnOnce(io::Error) -> Halt + '_ {
    move |source| Halt::Store(StoreError::io(path, source))
}

fn unordered(path: &Path) -> impl Fn(u64) -> Halt + Copy + '_ {
    move |at| Halt::Unordered {
        file: path.to_owned(),
        at,
    }
}

/// A line of a segment's first lines: item 1 or the compaction item.
#[derive(Debug, Clone, Copy)]
struct Placed {
    at: u64,
    kind: Kind,
    id: u64,
}

/// A segment file up to its readable end, read in blocks.
pub(super) struct Readable {
    file: File,
    /// The readable end, or the file's size while that is searched for.
    end: u64,
    /// The latest blocks read, the most recent last: index and bytes.
    kept: Vec<(u64, Vec<u8>)>,
}

impl Readable {
    /// A segment up to the end of its last complete line, which is searched
    /// for backward from the file's size.
    pub(super) fn open(file: File) -> io::Result<Self> {
        let size = file.metadata()?.len();
        let mut src = Self {
            file,
            end: size,
            kept: Vec::new(),
        };
        let end = src.rfind(0, size)?.map_or(0, |newline| newline + 1);
        src.end = end;
        for (index, bytes) in &mut src.kept {
            let left = end.saturating_sub(index.saturating_mul(BLOCK)).min(BLOCK);
            bytes.truncate(usize::try_from(left).map_err(io::Error::other)?);
        }
        Ok(src)
    }

    /// Reads at `at` until `buf` is full or the file ends; returns the
    /// bytes read. Every read of the file goes through here.
    fn fill(&self, buf: &mut [u8], at: u64) -> io::Result<usize> {
        let mut done = 0;
        while done < buf.len() {
            match self.file.read_at(&mut buf[done..], at + done as u64) {
                Ok(0) => break,
                Ok(n) => done += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        #[cfg(test)]
        reads::note(at, done);
        Ok(done)
    }

    /// Block `index` up to the readable end, read unless it is among the
    /// blocks kept.
    fn block(&mut self, index: u64) -> io::Result<&[u8]> {
        let at = if let Some(at) = self.kept.iter().position(|&(kept, _)| kept == index) {
            at
        } else {
            let start = index.saturating_mul(BLOCK);
            let want = self.end.saturating_sub(start).min(BLOCK);
            let mut bytes = vec![0; usize::try_from(want).map_err(io::Error::other)?];
            let n = self.fill(&mut bytes, start)?;
            bytes.truncate(n);
            if self.kept.len() == KEPT {
                self.kept.remove(0);
            }
            self.kept.push((index, bytes));
            self.kept.len() - 1
        };
        Ok(&self.kept[at].1)
    }

    /// The readable bytes of the block that holds `pos`, from `pos` on;
    /// empty at the readable end.
    fn rest(&mut self, pos: u64) -> io::Result<&[u8]> {
        if pos >= self.end {
            return Ok(&[]);
        }
        let skip = usize::try_from(pos % BLOCK).map_err(io::Error::other)?;
        let block = self.block(pos / BLOCK)?;
        Ok(block.get(skip..).unwrap_or_default())
    }

    /// The offset of the last `\n` at or after `floor`, before `before` and
    /// the readable end.
    pub(super) fn rfind(&mut self, floor: u64, before: u64) -> io::Result<Option<u64>> {
        let mut end = before.min(self.end);
        while end > floor {
            let start = (end - 1) / BLOCK * BLOCK;
            let from = usize::try_from(floor.saturating_sub(start)).map_err(io::Error::other)?;
            let to = usize::try_from(end - start).map_err(io::Error::other)?;
            let block = self.block(start / BLOCK)?;
            let to = to.min(block.len());
            let found = block
                .get(from..to)
                .and_then(|bytes| bytes.iter().rposition(|&b| b == b'\n'));
            if let Some(i) = found {
                return Ok(Some(start + (from + i) as u64));
            }
            end = start;
        }
        Ok(None)
    }

    /// The offset of the first `\n` at or after `from` in the blocks that
    /// start before `limit`; no block from `limit` on is read.
    fn find(&mut self, from: u64, limit: u64) -> io::Result<Option<u64>> {
        let mut at = from;
        while at < limit {
            let rest = self.rest(at)?;
            if rest.is_empty() {
                return Ok(None);
            }
            if let Some(i) = rest.iter().position(|&b| b == b'\n') {
                return Ok(Some(at + i as u64));
            }
            at += rest.len() as u64;
        }
        Ok(None)
    }

    /// Appends the bytes that follow `line` in the line at `at`, a block at
    /// a time, until `enough(line)`, the line's `\n`, or the readable end.
    /// Returns the offset of the `\n` when reached; `line` never holds it.
    fn extend_line(
        &mut self,
        at: u64,
        line: &mut Vec<u8>,
        enough: impl Fn(&[u8]) -> bool,
    ) -> io::Result<Option<u64>> {
        while !enough(line.as_slice()) {
            let pos = at + line.len() as u64;
            let rest = self.rest(pos)?;
            if rest.is_empty() {
                break;
            }
            if let Some(i) = rest.iter().position(|&b| b == b'\n') {
                line.extend_from_slice(&rest[..i]);
                return Ok(Some(pos + i as u64));
            }
            line.extend_from_slice(rest);
        }
        Ok(None)
    }

    /// The first bytes of the line at `at`, enough for its prefix to tell
    /// or [`HEAD`] bytes, and the offset of its `\n` when they reach it.
    fn head(&mut self, at: u64) -> io::Result<(Vec<u8>, Option<u64>)> {
        let mut head = Vec::new();
        let newline = self.extend_line(at, &mut head, |head| {
            head.len() >= HEAD || Prefix::read(head) != Prefix::Unknown
        })?;
        Ok((head, newline))
    }

    /// The complete line at `at`, without its `\n`.
    pub(super) fn line(&mut self, at: u64) -> io::Result<Option<Vec<u8>>> {
        let mut line = Vec::new();
        Ok(self.extend_line(at, &mut line, |_| false)?.map(|_| line))
    }
}

/// The complete lines of a segment from an offset on.
struct Lines {
    /// The bytes read from `base` on.
    buf: Vec<u8>,
    base: u64,
    /// The bytes of `buf` before the next line.
    used: usize,
    /// `buf[used..scanned]` holds no `\n`.
    scanned: usize,
}

impl Lines {
    fn new(from: u64) -> io::Result<Self> {
        let base = from - from % BLOCK;
        Ok(Self {
            buf: Vec::new(),
            base,
            used: usize::try_from(from - base).map_err(io::Error::other)?,
            scanned: 0,
        })
    }

    /// The next complete line of `src`: its offset and its bytes without
    /// the `\n`. Reads only when the bytes read hold no further `\n`, and
    /// searches each byte for it once.
    fn next(&mut self, src: &Readable) -> io::Result<Option<(u64, &[u8])>> {
        loop {
            let start = self.scanned.max(self.used);
            let rest = self.buf.get(start..).unwrap_or_default();
            if let Some(i) = rest.iter().position(|&b| b == b'\n') {
                let from = self.used;
                let end = start + i;
                self.used = end + 1;
                self.scanned = self.used;
                return Ok(Some((self.base + from as u64, &self.buf[from..end])));
            }
            self.scanned = self.buf.len();
            let next = self.base + self.buf.len() as u64;
            if next >= src.end {
                return Ok(None);
            }
            let done = self.used.min(self.buf.len());
            self.buf.drain(..done);
            self.base += done as u64;
            self.used -= done;
            self.scanned -= done;
            let want = usize::try_from((src.end - next).min(FORWARD)).map_err(io::Error::other)?;
            let old = self.buf.len();
            self.buf.resize(old + want, 0);
            let n = src.fill(&mut self.buf[old..], next)?;
            self.buf.truncate(old + n);
            if n == 0 {
                return Ok(None);
            }
        }
    }
}

/// The reads page reads make on this thread while armed: offset and
/// length of each.
#[cfg(test)]
pub(in crate::store) mod reads {
    use std::cell::RefCell;

    thread_local! {
        static READS: RefCell<Option<Vec<(u64, usize)>>> = const { RefCell::new(None) };
    }

    pub(super) fn note(at: u64, len: usize) {
        if len > 0 {
            READS.with_borrow_mut(|reads| {
                if let Some(reads) = reads {
                    reads.push((at, len));
                }
            });
        }
    }

    /// Arms the record with no reads in it.
    pub(in crate::store) fn start() {
        READS.set(Some(Vec::new()));
    }

    /// The reads made since [`start`], and disarms the record.
    pub(in crate::store) fn take() -> Vec<(u64, usize)> {
        READS.take().unwrap_or_default()
    }
}

/// What the read learned about a segment's lines after its first lines.
#[derive(Default)]
struct Checks {
    /// Item lines seen: offset to id.
    seen: BTreeMap<u64, u64>,
    /// Lines parsed and skipped, by offset.
    skips: BTreeSet<u64>,
}

impl Checks {
    /// Records the item line at `at`; `Err` with `at` when it breaks the
    /// order of the lines seen around it.
    fn observe(&mut self, at: u64, id: u64) -> Result<(), u64> {
        if let Some(&known) = self.seen.get(&at) {
            return if known == id { Ok(()) } else { Err(at) };
        }
        let before = self.seen.range(..at).next_back().map(|(_, &id)| id);
        let after = self.seen.range(at..).next().map(|(_, &id)| id);
        if before.is_some_and(|b| b >= id) || after.is_some_and(|a| a <= id) {
            return Err(at);
        }
        self.seen.insert(at, id);
        Ok(())
    }

    /// The kind and id a line in memory is placed by. A line whose prefix
    /// does not tell goes through the probe, and is skipped when the probe
    /// cannot read it.
    fn place(&mut self, at: u64, line: &[u8]) -> Result<Option<(Kind, u64)>, u64> {
        let placed = match Prefix::read(line) {
            Prefix::Item(kind, id) => Some((kind, id)),
            Prefix::Other => None,
            Prefix::Unknown => self.probed(at, line),
        };
        if let Some((_, id)) = placed {
            self.observe(at, id)?;
        }
        Ok(placed)
    }

    /// The id the probe reads on an item line, the line skipped when it
    /// does not parse.
    fn probe(&mut self, at: u64, line: &[u8]) -> Result<Option<u64>, u64> {
        let id = self.probed(at, line).map(|(_, id)| id);
        if let Some(id) = id {
            self.observe(at, id)?;
        }
        Ok(id)
    }

    /// The kind and id the probe reads on an item line, the line skipped
    /// when it does not parse.
    fn probed(&mut self, at: u64, line: &[u8]) -> Option<(Kind, u64)> {
        match Probe::read(line) {
            Some(probe) if probe.kind.is_item() => probe.id.map(|id| (probe.kind, id)),
            Some(_) => None,
            None => {
                self.skips.insert(at);
                None
            }
        }
    }
}

/// Where a line ends, as far as its head tells.
#[derive(Debug, Clone, Copy)]
enum LineEnd {
    /// Its `\n` is at this offset.
    At(u64),
    /// Its `\n` is at or after this offset.
    After(u64),
    /// It has no `\n` before the readable end.
    Past,
}

struct Segment {
    path: PathBuf,
    src: Readable,
    /// The archive's number, or the active segment's header `segment`.
    number: u64,
    /// Line 2.
    first: Placed,
    /// Line 3 of a segment numbered above 1.
    compaction: Option<Placed>,
    /// The offset after the first lines.
    body: u64,
    /// The highest id the probe reads in the segment.
    highest: u64,
    /// The start and id of the last item line the probe reads.
    last: Option<(u64, u64)>,
    checks: Checks,
}

impl Segment {
    /// Opens a segment and reads its first lines and its highest id.
    /// `number` is `None` for the active segment, which its header numbers.
    fn open(path: PathBuf, file: File, number: Option<u64>) -> Result<Self, Halt> {
        let mut src = Readable::open(file).map_err(io_error(&path))?;
        let unordered = unordered(&path);
        let mut line = |at| src.line(at).map_err(io_error(&path));
        let header = line(0)?.ok_or_else(|| unordered(0))?;
        let number = match number {
            Some(number) => number,
            None => match Record::parse(&header) {
                Some(Record::Header(header)) => header.segment,
                _ => return Err(unordered(0)),
            },
        };
        let at = header.len() as u64 + 1;
        let second = line(at)?.ok_or_else(|| unordered(at))?;
        let first = match Probe::read(&second) {
            Some(Probe {
                kind, id: Some(1), ..
            }) if kind.is_item() => Placed { at, kind, id: 1 },
            _ => return Err(unordered(at)),
        };
        let mut body = at + second.len() as u64 + 1;
        let compaction = if number > 1 {
            let at = body;
            let third = line(at)?.ok_or_else(|| unordered(at))?;
            let Some(Probe {
                kind: Kind::Compaction,
                id: Some(id),
                ..
            }) = Probe::read(&third)
            else {
                return Err(unordered(at));
            };
            body += third.len() as u64 + 1;
            Some(Placed {
                at,
                kind: Kind::Compaction,
                id,
            })
        } else {
            None
        };
        let mut segment = Self {
            path,
            src,
            number,
            first,
            compaction,
            body,
            highest: 0,
            last: None,
            checks: Checks::default(),
        };
        segment.last = segment.last_item()?;
        segment.highest = segment
            .last
            .map_or(0, |(_, id)| id)
            .max(compaction.map_or(1, |c| c.id));
        Ok(segment)
    }

    fn unordered(&self, at: u64) -> Halt {
        unordered(&self.path)(at)
    }

    fn io(&self) -> impl FnOnce(io::Error) -> Halt + '_ {
        io_error(&self.path)
    }

    /// The start and id of the last item line the probe reads, reading
    /// back from the readable end. A line whose prefix names a kind that is
    /// not an item is stepped over unread.
    fn last_item(&mut self) -> Result<Option<(u64, u64)>, Halt> {
        let mut end = self.src.end;
        while end > self.body {
            let at = self
                .src
                .rfind(self.body, end - 1)
                .map_err(self.io())?
                .map_or(self.body, |newline| newline + 1);
            if let Some(id) = self.probe_at(at)? {
                return Ok(Some((at, id)));
            }
            end = at;
        }
        Ok(None)
    }

    /// The id of the first item line after the first lines the probe
    /// reads.
    fn first_body_id(&mut self) -> Result<Option<u64>, Halt> {
        let mut at = self.body;
        while at < self.src.end {
            if let Some(id) = self.probe_at(at)? {
                return Ok(Some(id));
            }
            match self.src.find(at, self.src.end).map_err(self.io())? {
                Some(newline) => at = newline + 1,
                None => break,
            }
        }
        Ok(None)
    }

    /// The probe's id for the item line at `at`; a line whose prefix names
    /// a kind that is not an item is not read past its head.
    fn probe_at(&mut self, at: u64) -> Result<Option<u64>, Halt> {
        let (mut line, newline) = self.src.head(at).map_err(self.io())?;
        if Prefix::read(&line) == Prefix::Other {
            return Ok(None);
        }
        if newline.is_none() && self.whole(at, &mut line)?.is_none() {
            return Ok(None);
        }
        self.checks
            .probe(at, &line)
            .map_err(|at| self.unordered(at))
    }

    /// Reads the rest of the line at `at` whose first bytes `line` holds;
    /// the offset of its `\n`, `None` when it has none.
    fn whole(&mut self, at: u64, line: &mut Vec<u8>) -> Result<Option<u64>, Halt> {
        self.src.extend_line(at, line, |_| false).map_err(self.io())
    }

    /// The id the line at `at` is placed by, and where its `\n` is or is
    /// to be looked for.
    fn place_at(&mut self, at: u64) -> Result<(Option<u64>, LineEnd), Halt> {
        let (mut head, newline) = self.src.head(at).map_err(self.io())?;
        let id = match Prefix::read(&head) {
            Prefix::Item(_, id) => {
                self.checks
                    .observe(at, id)
                    .map_err(|at| self.unordered(at))?;
                Some(id)
            }
            Prefix::Other => None,
            Prefix::Unknown => {
                let newline = match newline {
                    Some(newline) => newline,
                    None => match self.whole(at, &mut head)? {
                        Some(newline) => newline,
                        None => return Ok((None, LineEnd::Past)),
                    },
                };
                return Ok((self.place_line(at, &head)?, LineEnd::At(newline)));
            }
        };
        let scanned = at + head.len() as u64;
        Ok((id, newline.map_or(LineEnd::After(scanned), LineEnd::At)))
    }

    /// The start of the line after the one ending at `end`, when it starts
    /// before `below`.
    fn next_line(&mut self, end: LineEnd, below: u64) -> Result<Option<u64>, Halt> {
        let newline = match end {
            LineEnd::At(newline) => Some(newline),
            LineEnd::After(from) => self.src.find(from, below).map_err(self.io())?,
            LineEnd::Past => None,
        };
        Ok(newline.map(|n| n + 1).filter(|&next| next < below))
    }

    fn place_line(&mut self, at: u64, line: &[u8]) -> Result<Option<u64>, Halt> {
        let placed = self
            .checks
            .place(at, line)
            .map_err(|at| self.unordered(at))?;
        Ok(placed.map(|(_, id)| id))
    }

    /// The start of the first line in the body at or after `pos` and
    /// before `below`; no block from `below` on is read.
    fn next_start(&mut self, pos: u64, below: u64) -> Result<Option<u64>, Halt> {
        if pos <= self.body {
            return Ok((self.body < below).then_some(self.body));
        }
        let newline = self.src.find(pos - 1, below).map_err(self.io())?;
        Ok(newline.map(|n| n + 1).filter(|&next| next < below))
    }

    /// The first item line starting in `from..below`.
    fn item_from(&mut self, from: u64, below: u64) -> Result<Option<(u64, u64)>, Halt> {
        let below = below.min(self.src.end);
        let mut at = self.next_start(from, below)?;
        while let Some(start) = at {
            let (id, end) = self.place_at(start)?;
            if let Some(id) = id {
                return Ok(Some((start, id)));
            }
            at = self.next_line(end, below)?;
        }
        Ok(None)
    }

    /// The line start in the body that the forward read for ids above
    /// `after` starts from. No item line before it has an id above `after`;
    /// the first one that does starts within [`NARROW`] bytes of it, or is
    /// the first item line after that point. The search ends at the first
    /// item line it places with id `after + 1`, and returns the start of the
    /// last item line at once when that line's id is at most `after + 1`.
    ///
    /// A probe reads no block from `hi` on, and then either moves `lo` to
    /// the line it found or moves `hi` to where it began, so each byte
    /// before `hi` is read forward by one probe at most, except a line whose
    /// prefix does not tell, which is read whole. The last item line, which
    /// the open found, is `hi` from the start, so no probe reads it.
    fn search(&mut self, after: u64) -> Result<u64, Halt> {
        // Every item line that starts before `lo`, and the one at `lo`, has
        // an id at or below `after`; `id_lo` is the id of the one at `lo`,
        // or of the body's first item line while `lo` is the body's start.
        // The first id above `after` starts before `hi`, or is the first
        // item line at or after `hi`, whose id is `id_hi`.
        let (mut lo, mut hi) = (self.body, self.src.end);
        let Some((_, mut id_lo)) = self.item_from(lo, hi)? else {
            return Ok(lo);
        };
        if id_lo > after {
            return Ok(lo);
        }
        let wanted = after.saturating_add(1);
        let mut id_hi = self.highest.saturating_add(1);
        if let Some((last, id)) = self.last {
            if id <= wanted {
                return Ok(last);
            }
            (hi, id_hi) = (last, id);
        }
        let mut interpolate = true;
        while hi - lo > NARROW {
            let width = hi - lo;
            let at = if interpolate {
                interpolated(lo, hi, id_lo, id_hi, after)
            } else {
                lo + width / 2
            };
            let at = at.max(lo + BLOCK).min(hi - BLOCK);
            match self.item_from(at, hi)? {
                Some((start, id)) if id <= after => (lo, id_lo) = (start, id),
                Some((start, id)) if id == wanted => return Ok(start),
                Some((_, id)) => (hi, id_hi) = (at, id),
                None => hi = at,
            }
            interpolate &= (hi - lo).saturating_mul(2) <= width;
        }
        Ok(lo)
    }
}

/// The offset between `lo` and `hi` that id `after + 1` would start at if
/// ids grew evenly from `id_lo` at `lo` to `id_hi` at `hi`.
fn interpolated(lo: u64, hi: u64, id_lo: u64, id_hi: u64, after: u64) -> u64 {
    let ids = u128::from(id_hi.saturating_sub(id_lo)).max(1);
    let ahead = u128::from(after.saturating_add(1).saturating_sub(id_lo));
    let step = u128::from(hi.saturating_sub(lo)) * ahead / ids;
    lo.saturating_add(u64::try_from(step).unwrap_or(u64::MAX))
}

/// What taking one line did.
#[derive(Debug, Clone, Copy)]
enum Took {
    /// Its item joined the page.
    Taken(u64),
    /// Its record did not parse, and the probe read its id: that id is
    /// spent.
    Spent(u64),
    /// Nothing to take.
    Passed,
    /// The page refused its item.
    Refused,
}

/// Parses the line at `at` and offers its item to `take` when its id is
/// above `taken`.
fn take_line<S>(
    checks: &mut Checks,
    at: u64,
    kind: Kind,
    line: &[u8],
    taken: u64,
    state: &mut S,
    take: &mut impl FnMut(&mut S, Item) -> bool,
) -> Took {
    let Some(item) = Record::parse_kind(kind, line).and_then(Record::into_item) else {
        checks.skips.insert(at);
        return match item_id(line) {
            Some(id) if id > taken => Took::Spent(id),
            _ => Took::Passed,
        };
    };
    let id = item.id();
    if id <= taken {
        Took::Passed
    } else if take(state, item) {
        Took::Taken(id)
    } else {
        Took::Refused
    }
}

/// Takes one of a segment's first lines.
fn take_placed<S>(
    segment: &mut Segment,
    placed: Placed,
    taken: &mut u64,
    state: &mut S,
    take: &mut impl FnMut(&mut S, Item) -> bool,
) -> Result<bool, Halt> {
    let Some(line) = segment.src.line(placed.at).map_err(segment.io())? else {
        return Ok(true);
    };
    let took = take_line(
        &mut segment.checks,
        placed.at,
        placed.kind,
        &line,
        *taken,
        state,
        take,
    );
    Ok(settle(took, taken))
}

/// Raises `taken` past a spent id; false when the page is full.
fn settle(took: Took, taken: &mut u64) -> bool {
    match took {
        Took::Taken(id) | Took::Spent(id) => {
            *taken = id;
            true
        }
        Took::Passed => true,
        Took::Refused => false,
    }
}

/// Reads forward from `start`, taking each id above `taken` and the
/// pending compaction item before the first id above its own. False when
/// the page is full.
fn forward<S>(
    segment: &mut Segment,
    start: u64,
    taken: &mut u64,
    pending: &mut Option<Placed>,
    state: &mut S,
    take: &mut impl FnMut(&mut S, Item) -> bool,
) -> Result<bool, Halt> {
    let Segment {
        path, src, checks, ..
    } = segment;
    let path = path.as_path();
    let unordered = unordered(path);
    if start >= src.end {
        return Ok(true);
    }
    let mut lines = Lines::new(start).map_err(io_error(path))?;
    while let Some((here, bytes)) = lines.next(src).map_err(io_error(path))? {
        let Some((kind, id)) = checks.place(here, bytes).map_err(unordered)? else {
            continue;
        };
        if id <= *taken {
            continue;
        }
        if let Some(compaction) = pending.take_if(|c| c.id < id)
            && let Some(text) = src.line(compaction.at).map_err(io_error(path))?
        {
            let took = take_line(
                checks,
                compaction.at,
                compaction.kind,
                &text,
                *taken,
                state,
                take,
            );
            if !settle(took, taken) {
                return Ok(false);
            }
        }
        let took = take_line(checks, here, kind, bytes, *taken, state, take);
        if !settle(took, taken) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Opens the active segment, then every archive, and opens them all once
/// more when a rotation replaced the active segment meanwhile. A session
/// removed after its files were opened is read from those files.
fn open_all(dir: &Path, sid: &str) -> Result<Vec<Segment>, Halt> {
    let segments = open_once(dir, sid)?;
    let active = segments.last().map(|s| s.number);
    match active_header(dir)?.map(|h| h.segment) {
        Some(number) if Some(number) != active => open_once(dir, sid),
        _ => Ok(segments),
    }
}

fn open_once(dir: &Path, sid: &str) -> Result<Vec<Segment>, Halt> {
    let Some((path, file)) = open_active(dir)? else {
        return Err(StoreError::NotFound {
            session: sid.to_owned(),
        }
        .into());
    };
    let active = Segment::open(path, file, None)?;
    let listed = match archives(dir) {
        Ok(listed) => listed,
        Err(e) if e.kind() == io::ErrorKind::NotFound => Vec::new(),
        Err(e) => return Err(io_error(dir)(e)),
    };
    let mut segments = Vec::new();
    for (number, path) in listed {
        if let Some(file) = open_existing(&path)? {
            segments.push(Segment::open(path, file, Some(number))?);
        }
    }
    segments.push(active);
    Ok(segments)
}

/// Reads one page into `state`; true when `take` refused an item.
fn page<S>(
    segments: &mut [Segment],
    after: u64,
    state: &mut S,
    take: &mut impl FnMut(&mut S, Item) -> bool,
) -> Result<bool, Halt> {
    let Some(first) = segments.iter().position(|s| s.highest > after) else {
        return Ok(false);
    };
    let mut taken = after;
    for (k, segment) in segments.iter_mut().enumerate().skip(first) {
        if segment.highest <= taken {
            continue;
        }
        let first_line = segment.first;
        if taken == 0 && !take_placed(segment, first_line, &mut taken, state, take)? {
            return Ok(true);
        }
        let mut pending = segment.compaction.filter(|c| c.id > taken);
        let start = if k == first {
            segment.search(taken)?
        } else {
            segment.body
        };
        if !forward(segment, start, &mut taken, &mut pending, state, take)? {
            return Ok(true);
        }
        if let Some(compaction) = pending.filter(|c| c.id > taken)
            && !take_placed(segment, compaction, &mut taken, state, take)?
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// `first_item` and `last_item` from the segments opened.
fn bounds(segments: &mut [Segment]) -> Result<(u64, u64), Halt> {
    let last = segments.last().map_or(0, |s| s.highest);
    let Some(oldest) = segments.first_mut() else {
        return Ok((0, last));
    };
    if oldest.number == 1 {
        return Ok((1, last));
    }
    let compaction = oldest.compaction.map_or(u64::MAX, |c| c.id);
    let first = oldest
        .first_body_id()?
        .map_or(compaction, |id| id.min(compaction));
    Ok((first, last))
}

/// Reads the items with an id above `after` as [`super::read_history`]
/// does, from the page's first item on.
pub(super) fn read<S>(
    dir: &Path,
    sid: &str,
    after: u64,
    mut state: S,
    take: &mut impl FnMut(&mut S, Item) -> bool,
) -> Result<Paged<S>, StoreError> {
    let read = open_all(dir, sid).and_then(|mut segments| {
        let more = page(&mut segments, after, &mut state, take)?;
        let (first_item, last_item) = bounds(&mut segments)?;
        Ok((segments, more, first_item, last_item))
    });
    let (segments, more, first_item, last_item) = match read {
        Ok(read) => read,
        Err(Halt::Store(e)) => return Err(e),
        Err(Halt::Unordered { file, at }) => {
            return Ok(Paged::Unordered(Unordered {
                session: sid.to_owned(),
                file,
                at,
            }));
        }
    };
    let skipped = segments
        .iter()
        .flat_map(|segment| {
            segment.checks.skips.iter().map(|&at| SkippedLine {
                session: sid.to_owned(),
                file: segment.path.clone(),
                at: LineAt::Offset(at),
            })
        })
        .collect();
    Ok(Paged::Read(
        state,
        HistoryInfo {
            first_item,
            last_item,
            more,
            skipped,
            unordered: None,
        },
    ))
}
