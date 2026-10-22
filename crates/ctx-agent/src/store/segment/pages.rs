//! The page read of `session.history`. Every segment is opened before any
//! item is read, and read only up to its readable end, the end of its last
//! complete line when it was opened. The first item of a page is found by
//! bisection on byte offsets in the first segment that holds an id above
//! `after`; the read then goes forward through that segment and the later
//! ones.
//!
//! The bisection relies on the order writers keep in a segment: line 2 is
//! item 1; in a segment numbered above 1, line 3 is the rewrite's
//! compaction item; the item lines after those ascend by id. The read
//! checks that order on every line it sees and ends with
//! [`Paged::Unordered`] when it breaks, so the caller can scan instead.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use super::super::record::{Item, Kind, Prefix, Probe, Record, item_id};
use super::super::{LineAt, SkippedLine, StoreError};
use super::{HistoryInfo, Unordered, active_header, archives, open_active, open_existing};

/// The bytes read at a line start to place the line.
const HEAD: usize = 4 << 10;
/// The chunk read while looking for the end of a line past its head.
const CHUNK: usize = 64 << 10;
/// Bounds this close end the bisection; the read goes forward from there.
const NARROW: u64 = 16 << 10;
/// The read-ahead of the forward read.
const READ_AHEAD: usize = 64 << 10;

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

/// A segment file up to its readable end.
struct Readable {
    file: File,
    end: u64,
}

impl Readable {
    /// Reads at `at` until `buf` is full or the readable end; returns the
    /// bytes read.
    fn read_into(&self, buf: &mut [u8], at: u64) -> io::Result<usize> {
        let left = usize::try_from(self.end.saturating_sub(at)).unwrap_or(usize::MAX);
        let want = left.min(buf.len());
        let mut done = 0;
        while done < want {
            match self.file.read_at(&mut buf[done..want], at + done as u64) {
                Ok(0) => break,
                Ok(n) => done += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(done)
    }

    /// The first bytes of the line at `at`, cut at its `\n`, and the offset
    /// of that `\n` when it is among them.
    fn head(&self, at: u64) -> io::Result<(Vec<u8>, Option<u64>)> {
        let mut head = vec![0; HEAD];
        let n = self.read_into(&mut head, at)?;
        head.truncate(n);
        match head.iter().position(|&b| b == b'\n') {
            Some(i) => {
                head.truncate(i);
                Ok((head, Some(at + i as u64)))
            }
            None => Ok((head, None)),
        }
    }

    /// The offset of the first `\n` at or after `from`.
    fn newline(&self, from: u64) -> io::Result<Option<u64>> {
        let mut buf = vec![0; HEAD];
        let mut at = from;
        while at < self.end {
            let n = self.read_into(&mut buf, at)?;
            if n == 0 {
                break;
            }
            if let Some(i) = buf[..n].iter().position(|&b| b == b'\n') {
                return Ok(Some(at + i as u64));
            }
            at += n as u64;
            buf.resize(CHUNK, 0);
        }
        Ok(None)
    }

    /// The complete line at `at`, without its `\n`.
    fn line(&self, at: u64) -> io::Result<Option<Vec<u8>>> {
        let mut line = Vec::new();
        let mut chunk = HEAD;
        let mut pos = at;
        while pos < self.end {
            let old = line.len();
            line.resize(old + chunk, 0);
            let n = self.read_into(&mut line[old..], pos)?;
            line.truncate(old + n);
            if n == 0 {
                break;
            }
            if let Some(i) = line[old..].iter().position(|&b| b == b'\n') {
                line.truncate(old + i);
                return Ok(Some(line));
            }
            pos += n as u64;
            chunk = CHUNK;
        }
        Ok(None)
    }

    /// The start of the line whose `\n` is at `newline`, at or after
    /// `floor`, which follows a `\n`.
    fn start_of(&self, newline: u64, floor: u64) -> io::Result<u64> {
        Ok(super::rfind_newline(&self.file, floor, newline)?.map_or(floor, |p| p + 1))
    }
}

/// Reads a segment from an offset to its readable end.
struct Cursor<'a> {
    src: &'a Readable,
    pos: u64,
}

impl Read for Cursor<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.src.read_into(buf, self.pos)?;
        self.pos += n as u64;
        Ok(n)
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
    checks: Checks,
}

impl Segment {
    /// Opens a segment and reads its first lines and its highest id.
    /// `number` is `None` for the active segment, which its header numbers.
    fn open(path: PathBuf, file: File, number: Option<u64>) -> Result<Self, Halt> {
        let len = file.metadata().map_err(io_error(&path))?.len();
        let end = super::rfind_newline(&file, 0, len)
            .map_err(io_error(&path))?
            .map_or(0, |newline| newline + 1);
        let src = Readable { file, end };
        let unordered = unordered(&path);
        let line = |at| src.line(at).map_err(io_error(&path));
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
            checks: Checks::default(),
        };
        segment.highest = segment
            .last_id()?
            .unwrap_or(0)
            .max(compaction.map_or(1, |c| c.id));
        Ok(segment)
    }

    fn unordered(&self, at: u64) -> Halt {
        unordered(&self.path)(at)
    }

    fn io(&self) -> impl FnOnce(io::Error) -> Halt + '_ {
        io_error(&self.path)
    }

    /// The id of the last item line the probe reads, reading back from the
    /// readable end.
    fn last_id(&mut self) -> Result<Option<u64>, Halt> {
        let mut end = self.src.end;
        while end > self.body {
            let at = self.src.start_of(end - 1, self.body).map_err(self.io())?;
            if let Some(id) = self.probe_at(at)? {
                return Ok(Some(id));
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
            match self.src.newline(at).map_err(self.io())? {
                Some(newline) => at = newline + 1,
                None => break,
            }
        }
        Ok(None)
    }

    /// The probe's id for the item line at `at`; a line whose prefix names
    /// a kind that is not an item is not read past its head.
    fn probe_at(&mut self, at: u64) -> Result<Option<u64>, Halt> {
        let (head, _) = self.src.head(at).map_err(self.io())?;
        if Prefix::read(&head) == Prefix::Other {
            return Ok(None);
        }
        let Some(line) = self.src.line(at).map_err(self.io())? else {
            return Ok(None);
        };
        self.checks
            .probe(at, &line)
            .map_err(|at| self.unordered(at))
    }

    /// The id the line at `at` is placed by, and where its `\n` is or is
    /// to be looked for.
    fn place_at(&mut self, at: u64) -> Result<(Option<u64>, LineEnd), Halt> {
        let (head, newline) = self.src.head(at).map_err(self.io())?;
        let scanned = at + head.len() as u64;
        let (id, newline) = match (Prefix::read(&head), newline) {
            (Prefix::Item(_, id), _) => {
                self.checks
                    .observe(at, id)
                    .map_err(|at| self.unordered(at))?;
                (Some(id), newline)
            }
            (Prefix::Other, _) => (None, newline),
            (Prefix::Unknown, Some(newline)) => (self.place_line(at, &head)?, Some(newline)),
            (Prefix::Unknown, None) => {
                let Some(line) = self.src.line(at).map_err(self.io())? else {
                    return Ok((None, LineEnd::Past));
                };
                let newline = at + line.len() as u64;
                (self.place_line(at, &line)?, Some(newline))
            }
        };
        let end = newline.map_or(LineEnd::After(scanned), LineEnd::At);
        Ok((id, end))
    }

    /// The start of the line after the one ending at `end`.
    fn next_line(&self, end: LineEnd) -> Result<Option<u64>, Halt> {
        let newline = match end {
            LineEnd::At(newline) => Some(newline),
            LineEnd::After(from) => self.src.newline(from).map_err(self.io())?,
            LineEnd::Past => None,
        };
        Ok(newline.map(|n| n + 1).filter(|&next| next < self.src.end))
    }

    fn place_line(&mut self, at: u64, line: &[u8]) -> Result<Option<u64>, Halt> {
        let placed = self
            .checks
            .place(at, line)
            .map_err(|at| self.unordered(at))?;
        Ok(placed.map(|(_, id)| id))
    }

    /// The start of the first line at or after `pos` in the body.
    fn next_start(&self, pos: u64) -> Result<Option<u64>, Halt> {
        if pos <= self.body {
            return Ok((self.body < self.src.end).then_some(self.body));
        }
        let newline = self.src.newline(pos - 1).map_err(self.io())?;
        Ok(newline.map(|n| n + 1).filter(|&next| next < self.src.end))
    }

    /// The first item line starting in `from..below`.
    fn item_from(&mut self, from: u64, below: u64) -> Result<Option<(u64, u64)>, Halt> {
        let mut at = self.next_start(from)?;
        while let Some(start) = at.filter(|&start| start < below) {
            let (id, end) = self.place_at(start)?;
            if let Some(id) = id {
                return Ok(Some((start, id)));
            }
            at = self.next_line(end)?;
        }
        Ok(None)
    }

    /// The start of the first item line of the body with an id above
    /// `after`.
    fn bisect(&mut self, after: u64) -> Result<Option<u64>, Halt> {
        // Every item line that starts before `lo` has an id at or below
        // `after`; the first one above it starts before `hi`, or is the
        // first item line at or after `hi`.
        let (mut lo, mut hi) = (self.body, self.src.end);
        while hi - lo > NARROW {
            let mid = lo + (hi - lo) / 2;
            match self.item_from(mid, hi)? {
                Some((start, id)) if id <= after => lo = start + 1,
                _ => hi = mid,
            }
        }
        let mut at = self.next_start(lo)?;
        while let Some(start) = at {
            let (id, end) = self.place_at(start)?;
            if id.is_some_and(|id| id > after) {
                return Ok(Some(start));
            }
            at = self.next_line(end)?;
        }
        Ok(None)
    }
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
    let path: &Path = &segment.path;
    let src = &segment.src;
    let checks = &mut segment.checks;
    let unordered = unordered(path);
    let mut reader = BufReader::with_capacity(READ_AHEAD, Cursor { src, pos: start });
    let mut line = Vec::new();
    let mut at = start;
    loop {
        line.clear();
        let read = reader
            .read_until(b'\n', &mut line)
            .map_err(io_error(path))?;
        let Some((b'\n', bytes)) = line.split_last() else {
            return Ok(true);
        };
        let here = at;
        at += read as u64;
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
}

/// Opens the active segment, then every archive, and opens them all once
/// more when a rotation replaced the active segment meanwhile. A session
/// removed after its files were opened is read from those files.
fn open_all(dir: &Path, sid: &str) -> Result<Vec<Segment>, Halt> {
    let segments = open_once(dir, sid)?;
    let active = segments.last().map(|s| s.number);
    match active_header(dir)? {
        Some(header) if Some(header.segment) != active => open_once(dir, sid),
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
            segment.bisect(taken)?
        } else {
            segment.next_start(segment.body)?
        };
        if let Some(start) = start
            && !forward(segment, start, &mut taken, &mut pending, state, take)?
        {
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
/// does, by bisection.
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
