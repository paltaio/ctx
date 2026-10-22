//! Segment files: reading complete lines, crash repair of the active
//! segment, archive listing and history across segments.

mod pages;

#[cfg(test)]
pub(super) use pages::reads;

use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Seek, SeekFrom};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde::de::IgnoredAny;

use super::record::{
    Header, Item, Kind, Probe, Record, ScanLine, StateRecord, StoredPart, item_id,
};
use super::summary::Summary;
use super::{
    CREDENTIALS_TMP, LineAt, SkippedLine, StateDir, StoreError, TRANSCRIPT, TRANSCRIPT_TMP,
    remove_if_present, sync_dir,
};
use crate::protocol::{Reason, SessionState, TurnStatus};

/// Calls `visit` with the 1-based number, byte offset and bytes (without
/// the `\n`) of every complete line. An unterminated last line is not
/// visited.
fn for_each_line(mut file: &File, mut visit: impl FnMut(u64, u64, &[u8])) -> io::Result<()> {
    file.seek(SeekFrom::Start(0))?;
    let mut reader = BufReader::new(file);
    let mut line = Vec::new();
    let (mut number, mut offset) = (0u64, 0u64);
    loop {
        line.clear();
        let read = reader.read_until(b'\n', &mut line)?;
        let Some((b'\n', bytes)) = line.split_last() else {
            return Ok(());
        };
        number += 1;
        visit(number, offset, bytes);
        offset += read as u64;
    }
}

pub(super) fn exists(path: &Path) -> Result<bool, StoreError> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(StoreError::io(path, e)),
    }
}

/// Finishes or drops an interrupted rotation, deletes a leftover
/// `credentials.json.tmp`, then cuts a torn last line: an unterminated one,
/// or a complete one that is not JSON.
pub(super) fn repair(dir: &Path) -> Result<(), StoreError> {
    let active = dir.join(TRANSCRIPT);
    let tmp = dir.join(TRANSCRIPT_TMP);
    if exists(&tmp)? {
        if exists(&active)? {
            remove_if_present(&tmp)?;
        } else {
            fs::rename(&tmp, &active).map_err(|source| StoreError::io(&active, source))?;
            sync_dir(dir)?;
        }
    }
    remove_if_present(&dir.join(CREDENTIALS_TMP))?;
    truncate_tail(&active).map_err(|source| StoreError::io(&active, source))
}

fn truncate_tail(path: &Path) -> io::Result<()> {
    let file = match OpenOptions::new().read(true).write(true).open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    let len = file.metadata()?.len();
    let end = match rfind_newline(&file, 0, len)? {
        None => 0,
        Some(newline) => {
            let start = rfind_newline(&file, 0, newline)?.map_or(0, |p| p + 1);
            let mut line = vec![0; usize::try_from(newline - start).map_err(io::Error::other)?];
            file.read_exact_at(&mut line, start)?;
            if serde_json::from_slice::<IgnoredAny>(&line).is_ok() {
                newline + 1
            } else {
                start
            }
        }
    };
    if end < len {
        file.set_len(end)?;
        file.sync_data()?;
    }
    Ok(())
}

/// The offset of the last `\n` at or after `floor` and before `before`.
fn rfind_newline(file: &File, floor: u64, before: u64) -> io::Result<Option<u64>> {
    const CHUNK: usize = 64 << 10;
    let mut buf = vec![0; CHUNK];
    let mut end = before;
    while end > floor {
        let start = end.saturating_sub(CHUNK as u64).max(floor);
        let chunk = &mut buf[..usize::try_from(end - start).map_err(io::Error::other)?];
        file.read_exact_at(chunk, start)?;
        if let Some(i) = chunk.iter().rposition(|&b| b == b'\n') {
            return Ok(Some(start + i as u64));
        }
        end = start;
    }
    Ok(None)
}

fn open_existing(path: &Path) -> Result<Option<File>, StoreError> {
    match File::open(path) {
        Ok(file) => Ok(Some(file)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(StoreError::io(path, e)),
    }
}

fn skipped(sid: &str, file: &Path, line: u64) -> SkippedLine {
    SkippedLine {
        session: sid.to_owned(),
        file: file.to_owned(),
        at: LineAt::Number(line),
    }
}

/// The active segment, or the rewrite's temp file when a rotation left
/// only that, read with the light scan. `None` when neither file exists,
/// or the file has no complete header line or no context item.
pub(super) fn scan_active(
    dir: &Path,
    sid: &str,
) -> Result<Option<(Summary, Vec<SkippedLine>)>, StoreError> {
    let Some((path, file)) = open_active(dir)? else {
        return Ok(None);
    };
    let mut summary: Option<Summary> = None;
    let mut bad_header = false;
    let mut skips = Vec::new();
    for_each_line(&file, |number, _, line| {
        match (&mut summary, ScanLine::parse(line)) {
            (None, Some((ScanLine::Header(header), _))) if !bad_header => {
                summary = Some(Summary::new(*header));
            }
            (None, _) => bad_header = true,
            (Some(summary), Some((scanned, at))) => summary.apply_scan(&scanned, &at),
            (Some(summary), None) => {
                summary.note_item(item_id(line));
                skips.push(skipped(sid, &path, number));
            }
        }
    })
    .map_err(|source| StoreError::io(&path, source))?;
    Ok(summary
        .filter(Summary::has_context_item)
        .map(|summary| (summary, skips)))
}

/// The active segment read in full, for a worker. `None` as for
/// [`scan_active`].
pub(super) fn load_active(dir: &Path, sid: &str) -> Result<Option<LoadedSegment>, StoreError> {
    let path = dir.join(TRANSCRIPT);
    let Some(file) = open_existing(&path)? else {
        return Ok(None);
    };
    let mut summary: Option<Summary> = None;
    let mut bad_header = false;
    let mut records = Vec::new();
    let mut skips = Vec::new();
    for_each_line(&file, |number, _, line| {
        match (&mut summary, Record::parse(line)) {
            (None, Some(Record::Header(header))) if !bad_header => {
                summary = Some(Summary::new(header));
            }
            (None, _) => bad_header = true,
            (Some(summary), Some(record)) => {
                summary.apply(&record);
                records.push(record);
            }
            (Some(summary), None) => {
                summary.note_item(item_id(line));
                skips.push(skipped(sid, &path, number));
            }
        }
    })
    .map_err(|source| StoreError::io(&path, source))?;
    Ok(summary
        .filter(Summary::has_context_item)
        .map(|summary| LoadedSegment {
            summary,
            records,
            skipped: skips,
        }))
}

pub(super) struct LoadedSegment {
    pub(super) summary: Summary,
    /// Every record after the header.
    pub(super) records: Vec<Record>,
    pub(super) skipped: Vec<SkippedLine>,
}

pub(super) fn archive_name(segment: u64) -> String {
    format!("transcript.{segment}.jsonl")
}

/// Archived segments, by ascending number.
pub(super) fn archives(dir: &Path) -> io::Result<Vec<(u64, PathBuf)>> {
    let mut found = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let number = name
            .to_str()
            .and_then(|n| n.strip_prefix("transcript."))
            .and_then(|n| n.strip_suffix(".jsonl"))
            .filter(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
            .and_then(|n| n.parse().ok());
        if let Some(number) = number {
            found.push((number, entry.path()));
        }
    }
    found.sort_unstable_by_key(|&(number, _)| number);
    Ok(found)
}

/// The paths, relative to the session directory, of every attachment and
/// spill file a record of a segment on disk references: archives, the
/// active segment and a rewrite's temp file.
pub(super) fn referenced_files(dir: &Path) -> Result<HashSet<String>, StoreError> {
    let mut paths: Vec<PathBuf> = archives(dir)
        .map_err(|source| StoreError::io(dir, source))?
        .into_iter()
        .map(|(_, path)| path)
        .collect();
    paths.extend([dir.join(TRANSCRIPT), dir.join(TRANSCRIPT_TMP)]);
    let mut found = HashSet::new();
    for path in paths {
        let Some(file) = open_existing(&path)? else {
            continue;
        };
        for_each_line(&file, |_, _, line| match Record::parse(line) {
            Some(Record::User(r)) => found.extend(part_files(&r.content)),
            Some(Record::Queued(r)) => found.extend(part_files(&r.content)),
            Some(Record::ToolResult(r)) => {
                found.extend(part_files(&r.content));
                found.extend(r.spill);
            }
            _ => {}
        })
        .map_err(|source| StoreError::io(&path, source))?;
    }
    Ok(found)
}

fn part_files(content: &[StoredPart]) -> impl Iterator<Item = String> + '_ {
    content.iter().filter_map(|part| match part {
        StoredPart::Image { file, .. } | StoredPart::File { file, .. } => Some(file.clone()),
        StoredPart::Text { .. } => None,
    })
}

/// The header of an open segment file.
fn read_header(mut file: &File) -> io::Result<Option<Header>> {
    file.seek(SeekFrom::Start(0))?;
    let mut line = Vec::new();
    BufReader::new(file).read_until(b'\n', &mut line)?;
    Ok(
        match Record::parse(line.strip_suffix(b"\n").unwrap_or(&[])) {
            Some(Record::Header(header)) => Some(header),
            _ => None,
        },
    )
}

/// The active segment, or the rewrite's temp file while a rotation has
/// renamed the active segment away. A temp file gone by the time it is
/// opened means the rotation finished, so the active segment is tried
/// once more.
fn open_active(dir: &Path) -> Result<Option<(PathBuf, File)>, StoreError> {
    for name in [TRANSCRIPT, TRANSCRIPT_TMP, TRANSCRIPT] {
        let path = dir.join(name);
        if let Some(file) = open_existing(&path)? {
            return Ok(Some((path, file)));
        }
    }
    Ok(None)
}

/// The header of the session's active segment.
pub(super) fn active_header(dir: &Path) -> Result<Option<Header>, StoreError> {
    match open_active(dir)? {
        Some((path, file)) => read_header(&file).map_err(|source| StoreError::io(&path, source)),
        None => Ok(None),
    }
}

/// A turn end, as its `state` record holds it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TurnEnd {
    pub turn: u64,
    pub state: SessionState,
    pub status: TurnStatus,
    pub reason: Option<Reason>,
    /// The turn's start record carries `compact: true`.
    pub compact: bool,
    /// The turn end wakes the session's parent.
    pub wake: bool,
}

/// What a session's active segment says about its turns and answers.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Turns {
    /// Turn ends in file order, which is ascending turn order.
    pub ends: Vec<TurnEnd>,
    /// The lowest `turn` of any `state` record; earlier turns are only in
    /// archived segments.
    pub first: Option<u64>,
    /// The highest `turn` of any `state` record.
    pub last: Option<u64>,
    /// Per turn, the text of its last assistant item that has some.
    texts: BTreeMap<u64, String>,
    /// The text of the last assistant item that has some, any turn.
    last_text: Option<String>,
    pub skipped: Vec<SkippedLine>,
}

impl Turns {
    /// The end of turn `turn`: its last turn-end record.
    pub fn end(&self, turn: u64) -> Option<TurnEnd> {
        self.ends.iter().rev().find(|end| end.turn == turn).copied()
    }

    /// The text of turn `turn`'s last assistant item with non-empty text.
    pub fn text(&self, turn: u64) -> Option<&str> {
        self.texts.get(&turn).map(String::as_str)
    }

    /// The text of the last assistant item with non-empty text.
    pub fn last_text(&self) -> Option<&str> {
        self.last_text.as_deref()
    }
}

/// An assistant item as the turn scan reads it: its turn and the text of
/// its parts.
#[derive(Deserialize)]
struct AssistantText {
    turn: u64,
    parts: Vec<PartText>,
}

#[derive(Deserialize)]
struct PartText {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    text: Option<String>,
}

impl AssistantText {
    /// Its text parts joined; `None` when that is empty.
    fn text(self) -> Option<String> {
        let text: String = self
            .parts
            .into_iter()
            .filter(|part| part.kind == "text")
            .filter_map(|part| part.text)
            .collect();
        (!text.is_empty()).then_some(text)
    }
}

/// Reads the turn ends and assistant texts of a session's active segment,
/// complete lines only. When a rotation replaced the active segment
/// during the read, it is read once more.
pub fn read_turns(state: &StateDir, sid: &str) -> Result<Turns, StoreError> {
    let dir = state.session(sid)?;
    let (segment, turns) = scan_turns(&dir, sid)?;
    if segment == active_header(&dir)?.map(|h| h.segment) {
        return Ok(turns);
    }
    scan_turns(&dir, sid).map(|(_, turns)| turns)
}

fn scan_turns(dir: &Path, sid: &str) -> Result<(Option<u64>, Turns), StoreError> {
    let Some((path, file)) = open_active(dir)? else {
        return Err(StoreError::NotFound {
            session: sid.to_owned(),
        });
    };
    let segment = read_header(&file)
        .map_err(|source| StoreError::io(&path, source))?
        .map(|h| h.segment);
    let mut turns = Turns::default();
    let mut compact = HashSet::new();
    for_each_line(&file, |number, _, line| {
        let read = Probe::read(line).and_then(|probe| match probe.kind {
            Kind::State => {
                let record: StateRecord = serde_json::from_slice(line).ok()?;
                turns.first = Some(turns.first.map_or(record.turn, |t| t.min(record.turn)));
                turns.last = Some(turns.last.map_or(record.turn, |t| t.max(record.turn)));
                if record.compact {
                    compact.insert(record.turn);
                }
                if let Some(status) = record.status {
                    turns.ends.push(TurnEnd {
                        turn: record.turn,
                        state: record.state,
                        status,
                        reason: record.reason,
                        compact: compact.contains(&record.turn),
                        wake: record.wake,
                    });
                }
                Some(())
            }
            Kind::Assistant => {
                let item: AssistantText = serde_json::from_slice(line).ok()?;
                let turn = item.turn;
                if let Some(text) = item.text() {
                    turns.texts.insert(turn, text.clone());
                    turns.last_text = Some(text);
                }
                Some(())
            }
            _ => Some(()),
        });
        if read.is_none() {
            turns.skipped.push(skipped(sid, &path, number));
        }
    })
    .map_err(|source| StoreError::io(&path, source))?;
    Ok((segment, turns))
}

/// What `session.history` reads besides the items.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct HistoryInfo {
    /// 1 while segment 1 is on disk; once it is gone, the lowest item id
    /// above 1 still on disk. 0 when there is none.
    pub first_item: u64,
    /// The highest item id on disk; 0 when there is none.
    pub last_item: u64,
    /// `take` refused an item.
    pub more: bool,
    pub skipped: Vec<SkippedLine>,
    /// Set when the page read found item lines out of order and every
    /// segment was read in full instead.
    pub unordered: Option<Unordered>,
}

/// Where a page read found a segment's item lines out of the order writers
/// keep.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unordered {
    pub session: String,
    pub file: PathBuf,
    /// The byte offset of the line that broke the order.
    pub at: u64,
}

impl fmt::Display for Unordered {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "session {}: the item lines of {} are out of order at byte {}; reading every \
             segment in full",
            self.session,
            self.file.display(),
            self.at
        )
    }
}

struct Entry {
    id: u64,
    kind: Kind,
    segment: usize,
    line: u64,
    offset: u64,
    len: usize,
}

/// Every item of every segment that is still on disk, by ascending id,
/// each id once. The files stay open, so an archive evicted after the
/// listing is still read.
struct SegmentIndex {
    files: Vec<(PathBuf, File)>,
    entries: Vec<Entry>,
    active: Option<u64>,
    /// Segment 1 is among `files`.
    from_first: bool,
    skipped: Vec<SkippedLine>,
}

impl SegmentIndex {
    fn build(dir: &Path, sid: &str) -> Result<Self, StoreError> {
        let Some(active) = open_active(dir)? else {
            return Err(StoreError::NotFound {
                session: sid.to_owned(),
            });
        };
        let active_number = read_header(&active.1)
            .map_err(|source| StoreError::io(&active.0, source))?
            .map(|h| h.segment);
        let mut from_first = active_number == Some(1);
        let mut files = Vec::new();
        for (number, path) in archives(dir).map_err(|source| StoreError::io(dir, source))? {
            if let Some(file) = open_existing(&path)? {
                from_first |= number == 1;
                files.push((path, file));
            }
        }
        files.push(active);
        let mut entries = Vec::new();
        let mut skips = Vec::new();
        for (segment, (path, file)) in files.iter().enumerate() {
            for_each_line(file, |line, offset, bytes| match Probe::read(bytes) {
                Some(Probe {
                    kind, id: Some(id), ..
                }) if kind.is_item() => entries.push(Entry {
                    id,
                    kind,
                    segment,
                    line,
                    offset,
                    len: bytes.len(),
                }),
                Some(_) => {}
                None => skips.push(skipped(sid, path, line)),
            })
            .map_err(|source| StoreError::io(path, source))?;
        }
        entries.sort_by_key(|e| e.id);
        entries.dedup_by_key(|e| e.id);
        Ok(Self {
            files,
            entries,
            active: active_number,
            from_first,
            skipped: skips,
        })
    }

    fn read<S>(
        self,
        sid: &str,
        after: u64,
        mut state: S,
        mut take: impl FnMut(&mut S, Item) -> bool,
    ) -> Result<(S, HistoryInfo), StoreError> {
        let ids = || self.entries.iter().map(|e| e.id);
        let mut info = HistoryInfo {
            first_item: ids()
                .find(|&id| self.from_first || id > 1)
                .or_else(|| ids().next())
                .unwrap_or(0),
            last_item: self.entries.last().map_or(0, |e| e.id),
            more: false,
            skipped: self.skipped,
            unordered: None,
        };
        for entry in self.entries.iter().filter(|e| e.id > after) {
            let (path, file) = &self.files[entry.segment];
            let mut line = vec![0; entry.len];
            file.read_exact_at(&mut line, entry.offset)
                .map_err(|source| StoreError::io(path, source))?;
            let Some(item) = Record::parse_kind(entry.kind, &line).and_then(Record::into_item)
            else {
                info.skipped.push(skipped(sid, path, entry.line));
                continue;
            };
            if !take(&mut state, item) {
                info.more = true;
                break;
            }
        }
        Ok((state, info))
    }
}

/// Reads a session's items with an id above `after`, from every segment
/// still on disk, by ascending id, each id once, complete lines only.
/// `take` folds each item in turn into a state from `init` and returns
/// false to refuse it, which ends the read with `more` set.
///
/// The page's first item is searched for on byte offsets. When that read
/// finds item lines out of order, the page is read again, into a
/// fresh state, by a full scan of every line of every segment, and
/// [`HistoryInfo::unordered`] says where.
pub fn read_history<S>(
    state: &StateDir,
    sid: &str,
    after: u64,
    init: impl Fn() -> S,
    mut take: impl FnMut(&mut S, Item) -> bool,
) -> Result<(S, HistoryInfo), StoreError> {
    let dir = state.session(sid)?;
    match pages::read(&dir, sid, after, init(), &mut take)? {
        pages::Paged::Read(state, info) => Ok((state, info)),
        pages::Paged::Unordered(unordered) => {
            let (state, mut info) = scan(&dir, sid, after, init(), take)?;
            info.unordered = Some(unordered);
            Ok((state, info))
        }
    }
}

/// [`read_history`] by a full scan.
#[cfg(test)]
pub(super) fn scan_history<S>(
    state: &StateDir,
    sid: &str,
    after: u64,
    init: S,
    take: impl FnMut(&mut S, Item) -> bool,
) -> Result<(S, HistoryInfo), StoreError> {
    scan(&state.session(sid)?, sid, after, init, take)
}

/// [`read_history`] by a full scan: every line of every segment still on
/// disk is read, and the items are placed by id whatever their order in
/// the files. When a rotation ran during the listing, the listing is
/// rebuilt once; a session removed after the listing is read from the
/// files it opened.
fn scan<S>(
    dir: &Path,
    sid: &str,
    after: u64,
    init: S,
    take: impl FnMut(&mut S, Item) -> bool,
) -> Result<(S, HistoryInfo), StoreError> {
    let mut index = SegmentIndex::build(dir, sid)?;
    if let Some(header) = active_header(dir)?
        && index.active != Some(header.segment)
    {
        index = SegmentIndex::build(dir, sid)?;
    }
    index.read(sid, after, init, take)
}
