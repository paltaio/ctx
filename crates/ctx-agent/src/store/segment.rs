//! Segment files: reading complete lines, crash repair of the active
//! segment, archive listing, history across segments and the last turns
//! of a session.

mod backward;
mod pages;

use backward::Backward;
pub use backward::{TurnBody, TurnEnds, read_last_text, read_turn_body, read_turn_ends};
use pages::Readable;

#[cfg(test)]
pub(super) use pages::reads;

use std::collections::HashSet;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde::de::IgnoredAny;

use super::record::{
    Header, Item, Kind, Prefix, Probe, Record, ScanLine, StateRecord, StoredPart, item_id,
};
use super::summary::Summary;
use super::{
    CREDENTIALS_TMP, Line, LineAt, SkippedLine, StateDir, StoreError, TRANSCRIPT, TRANSCRIPT_TMP,
    io_error, not_found, remove_if_present, sync_dir,
};
use crate::protocol::{Origin, Reason, SessionState, TurnStatus};

/// Calls `visit` with the 1-based number, byte offset and bytes (without
/// the `\n`) of every complete line. An unterminated last line is not
/// visited.
fn for_each_line(file: &File, visit: &mut dyn FnMut(u64, u64, &[u8])) -> io::Result<()> {
    for_each_line_from(file, 0, 0, visit)
}

/// [`for_each_line`] from byte `from` on, which starts a line, numbering
/// that line `number + 1`.
fn for_each_line_from(
    mut file: &File,
    from: u64,
    number: u64,
    visit: &mut dyn FnMut(u64, u64, &[u8]),
) -> io::Result<()> {
    file.seek(SeekFrom::Start(from))?;
    each_line(BufReader::new(file), from, number, visit)
}

/// The complete lines of `reader`, whose first byte is at offset `from`
/// and starts line `number + 1`.
fn each_line(
    mut reader: impl BufRead,
    from: u64,
    mut number: u64,
    visit: &mut dyn FnMut(u64, u64, &[u8]),
) -> io::Result<()> {
    let mut line = Vec::new();
    let mut offset = from;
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
        Err(e) => Err(io_error(path)(e)),
    }
}

pub(super) const REPAIR_TMP: &str = "transcript.jsonl.repair.tmp";

/// Finishes or drops an interrupted rotation, deletes a leftover
/// `credentials.json.tmp` and replaces a torn tail with a repair record.
pub(super) fn repair(dir: &Path) -> Result<(), StoreError> {
    if let Some((path, file)) = open_active(dir)?
        && read_start(&mut BufReader::new(file))
            .map_err(io_error(&path))?
            .is_none()
    {
        return Ok(());
    }
    let active = dir.join(TRANSCRIPT);
    let tmp = dir.join(TRANSCRIPT_TMP);
    if exists(&tmp)? {
        if exists(&active)? {
            remove_if_present(&tmp)?;
        } else {
            fs::rename(&tmp, &active).map_err(io_error(&active))?;
            sync_dir(dir)?;
        }
    }
    remove_if_present(&dir.join(CREDENTIALS_TMP))?;
    let repair = dir.join(REPAIR_TMP);
    remove_if_present(&repair)?;
    let replaced = replace_tail(&active, &repair).map_err(io_error(&active))?;
    if replaced {
        super::test_crash_after("repair_rename");
    }
    // A previous writer may have died after rename and before syncing the directory.
    super::session::check_sync("directory").map_err(io_error(dir))?;
    sync_dir(dir)?;
    if replaced {
        super::test_crash_after("repair");
    }
    Ok(())
}

fn replace_tail(path: &Path, tmp: &Path) -> io::Result<bool> {
    let file = match OpenOptions::new().read(true).write(true).open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e),
    };
    let mut lines = Backward::new(Readable::open(file.try_clone()?)?)?;
    let end = loop {
        match lines.prev()? {
            Some((start, line)) if is_json(&line) => break line_end(start, &line),
            Some(_) => {}
            None => break 0,
        }
    };
    let discarded_bytes = file.metadata()?.len() - end;
    if discarded_bytes == 0 {
        return Ok(false);
    }
    replace_segment(path, tmp, |replacement| {
        let mut prefix = BufReader::new(file.take(end));
        let mut header = Vec::new();
        prefix.read_until(b'\n', &mut header)?;
        replacement.write_all(&header)?;
        super::test_crash_after("repair_copy");
        io::copy(&mut prefix, replacement)?;
        if prefix.get_ref().limit() != 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        let record = Record::TailRepaired {
            at: super::now(),
            discarded_bytes,
        };
        serde_json::to_writer(&mut *replacement, &record)?;
        replacement.write_all(b"\n")?;
        super::session::check_sync("repair")?;
        replacement.sync_all()
    })?;
    Ok(true)
}

fn replace_segment(
    path: &Path,
    tmp: &Path,
    write_and_sync: impl FnOnce(&mut File) -> io::Result<()>,
) -> io::Result<File> {
    let mut replacement = OpenOptions::new()
        .append(true)
        .create_new(true)
        .mode(0o600)
        .open(tmp)?;
    if let Err(e) = write_and_sync(&mut replacement).and_then(|()| fs::rename(tmp, path)) {
        let _ = fs::remove_file(tmp);
        return Err(e);
    }
    Ok(replacement)
}

/// Discard an unsynced suffix when the active file cannot be truncated.
pub(super) fn replace_prefix(dir: &Path, len: u64) -> io::Result<()> {
    let path = dir.join(TRANSCRIPT);
    replace_segment(&path, &dir.join(REPAIR_TMP), |replacement| {
        let mut source = File::open(&path)?.take(len);
        if io::copy(&mut source, replacement)? != len {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        replacement.sync_all()
    })?;
    File::open(dir)?.sync_all()
}

/// A failed writeback can leave clean pages in cache. Force new writes
/// for the whole segment, including any records appended since the error.
pub(super) fn rewrite_synced(dir: &Path, boundary: &str) -> Result<File, StoreError> {
    let path = dir.join(TRANSCRIPT);
    let tmp = dir.join(REPAIR_TMP);
    let replacement = replace_segment(&path, &tmp, |replacement| {
        let mut source = BufReader::new(File::open(&path)?);
        let len = source.get_ref().metadata()?.len();
        let mut copied = 0;
        loop {
            let bytes = source.fill_buf()?;
            if bytes.is_empty() {
                break;
            }
            replacement.write_all(bytes)?;
            let n = bytes.len();
            copied += n as u64;
            source.consume(n);
        }
        if copied != len {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        super::session::sync_transcript(replacement, boundary)
    })
    .map_err(io_error(&path))?;
    sync_dir(dir)?;
    Ok(replacement)
}

fn open_existing(path: &Path) -> Result<Option<File>, StoreError> {
    match File::open(path) {
        Ok(file) => Ok(Some(file)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(io_error(path)(e)),
    }
}

fn skipped(sid: &str, file: &Path, line: u64) -> SkippedLine {
    SkippedLine {
        session: sid.to_owned(),
        file: file.to_owned(),
        at: LineAt::Number(line),
    }
}

/// The start of every `clear` record line this build writes.
const CLEAR_PREFIX: &[u8] = b"{\"k\":\"clear\"";

/// Whether `line` is a `clear` record line: told by its prefix when the
/// prefix tells, by the probe otherwise.
fn is_clear(line: &[u8]) -> bool {
    match Prefix::read(line) {
        Prefix::Item(..) => false,
        Prefix::Other => line.starts_with(CLEAR_PREFIX),
        Prefix::Unknown => Probe::read(line).is_some_and(|probe| probe.kind == Kind::Clear),
    }
}

fn is_json(line: &[u8]) -> bool {
    serde_json::from_slice::<IgnoredAny>(line).is_ok()
}

/// The offset right after line `line`, which starts at `offset`, and its
/// `\n`.
fn line_end(offset: u64, line: &[u8]) -> u64 {
    offset + line.len() as u64 + 1
}

/// The first two complete lines determine whether a segment is readable.
fn read_start(reader: &mut impl BufRead) -> io::Result<Option<(Header, Record, Line)>> {
    let mut bytes = Vec::new();
    let offset = reader.read_until(b'\n', &mut bytes)? as u64;
    let Some(Record::Header(header)) = bytes.strip_suffix(b"\n").and_then(Record::parse) else {
        return Ok(None);
    };
    bytes.clear();
    let len = reader.read_until(b'\n', &mut bytes)?;
    let Some(Record::User(user)) = bytes.strip_suffix(b"\n").and_then(Record::parse) else {
        return Ok(None);
    };
    if user.id != 1 || user.origin != Origin::Context {
        return Ok(None);
    }
    Ok(Some((
        header,
        Record::User(user),
        Line::new(offset, len - 1),
    )))
}

fn start_summary(header: Header, context: &Record, line: Line) -> Summary {
    let mut summary = Summary::new(header);
    summary.apply(context);
    summary.folded(line.at + line.len as u64 + 1, 2);
    summary
}

/// Folds line `number`, which ends at `end` and is not a record this build
/// reads: an item id the probe reads stays used, and a JSON line moves the
/// fold position past it.
fn fold_unread(summary: &mut Summary, number: u64, end: u64, line: &[u8]) {
    let id = item_id(line);
    summary.note_item(id);
    if id.is_some() || is_json(line) {
        summary.folded(end, number);
    }
}

/// Folds line `number`, at byte `offset`, into `summary` the way the index
/// scan reads it; a JSON line moves the fold position past it. Returns
/// false for a line that is not a record this build reads.
fn fold_line(summary: &mut Summary, number: u64, offset: u64, line: &[u8]) -> bool {
    let end = line_end(offset, line);
    if let Some((scanned, at)) = ScanLine::parse(line) {
        let accepted = summary.apply_scan(&scanned, &at);
        summary.folded(end, number);
        return accepted;
    }
    fold_unread(summary, number, end, line);
    false
}

/// The third line of a rotated segment holds the compaction, before
/// copied tail items and any later appends.
fn rotation_id(line: &[u8]) -> Option<u64> {
    Probe::read(line)
        .filter(|probe| probe.kind == Kind::Compaction)
        .and_then(|probe| probe.id)
}

/// Folds a segment starting with a header and context item.
fn fold_segment(
    mut reader: impl BufRead,
    sid: &str,
    path: &Path,
) -> io::Result<(Option<Summary>, Vec<SkippedLine>)> {
    let Some((header, context, line)) = read_start(&mut reader)? else {
        return Ok((None, Vec::new()));
    };
    let mut summary = start_summary(header, &context, line);
    let mut skips = Vec::new();
    let from = summary.fold_at().offset;
    let mut rotation = None;
    each_line(reader, from, 2, &mut |number, offset, line| {
        if number == 3 && summary.header().stripped_through != 0 {
            rotation = rotation_id(line);
        }
        if !fold_line(&mut summary, number, offset, line) {
            skips.push(skipped(sid, path, number));
        }
    })?;
    if !summary.apply_header_watermark(rotation) {
        skips.insert(0, skipped(sid, path, 1));
    }
    Ok((Some(summary), skips))
}

/// The row folded on from its fold position, when the open file is still
/// the segment the row last read: the same header `segment`, at least the
/// position's bytes, and a `\n` right before the position.
fn fold_on(file: &File, sid: &str, path: &Path, row: &Summary) -> io::Result<Option<Fold>> {
    let at = row.fold_at();
    let Some(before) = at.offset.checked_sub(1) else {
        return Ok(None);
    };
    if read_start(&mut BufReader::new(file))?.is_none_or(|(header, _, _)| {
        header.segment != at.segment || header.stripped_through != row.header().stripped_through
    }) {
        return Ok(None);
    }
    let mut byte = [0];
    match file.read_exact_at(&mut byte, before) {
        Ok(()) if byte == *b"\n" => {}
        Ok(()) => return Ok(None),
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let mut summary = row.clone();
    let mut skips = Vec::new();
    for_each_line_from(file, at.offset, at.line, &mut |number, offset, line| {
        if !fold_line(&mut summary, number, offset, line) {
            skips.push(skipped(sid, path, number));
        }
    })?;
    Ok(Some(Fold {
        summary,
        skipped: skips,
        from: at.offset,
    }))
}

/// The whole segment in `file` folded into a row built from its header.
fn fold_whole(mut file: &File, sid: &str, path: &Path) -> io::Result<Option<Fold>> {
    file.seek(SeekFrom::Start(0))?;
    let (summary, skipped) = fold_segment(BufReader::new(file), sid, path)?;
    Ok(summary.map(|summary| Fold {
        summary,
        skipped,
        from: 0,
    }))
}

/// A row read from a session's active segment.
#[derive(Debug, Clone, PartialEq)]
pub struct Fold {
    pub summary: Summary,
    /// Lines to log as warnings.
    pub skipped: Vec<SkippedLine>,
    /// The byte the read started at: the earlier row's fold position when
    /// it read on from there, 0 when it read the whole segment.
    pub from: u64,
}

impl Fold {
    /// The end of the last line the row reflects.
    pub fn end(&self) -> u64 {
        self.summary.fold_at().offset
    }
}

/// What a read of a session's active segment found.
#[derive(Debug)]
pub(super) enum Active {
    Folded(Box<Fold>),
    /// No active segment, or fewer than two complete lines at its start:
    /// what a create cut short leaves.
    Incomplete,
    /// Two or more complete lines at the start of the file that fold into
    /// no row.
    Unreadable(PathBuf),
}

impl Active {
    pub(super) fn folded(self) -> Option<Fold> {
        match self {
            Self::Folded(fold) => Some(*fold),
            Self::Incomplete | Self::Unreadable(_) => None,
        }
    }
}

/// The active segment, or the rewrite's temp file when a rotation left
/// only that, read with the light scan. With `row`, a summary an earlier
/// scan of the session returned, the read goes on from the row's fold
/// position when the file allows it, and reads the whole file otherwise.
/// A file with no complete header line or no context item folds into no
/// row; its complete lines at the start tell an incomplete one from one
/// that cannot be read.
pub(super) fn scan_active(
    dir: &Path,
    sid: &str,
    row: Option<&Summary>,
) -> Result<Active, StoreError> {
    let Some((path, file)) = open_active(dir)? else {
        return Ok(Active::Incomplete);
    };
    let io = io_error(&path);
    let mut folded = match row {
        Some(row) => fold_on(&file, sid, &path, row).map_err(io)?,
        None => None,
    };
    if folded.is_none() {
        folded = fold_whole(&file, sid, &path).map_err(io)?;
    }
    if let Some(fold) = folded {
        return Ok(Active::Folded(Box::new(fold)));
    }
    let mut lines = 0;
    for_each_line(&file, &mut |_, _, _| lines += 1).map_err(io)?;
    Ok(if lines < 2 {
        Active::Incomplete
    } else {
        Active::Unreadable(path)
    })
}

/// The summary of a segment written whole in `text`, as the index scan
/// would fold it.
pub(super) fn fold_text(text: &[u8], sid: &str, path: &Path) -> Option<Summary> {
    // A read from memory cannot fail, and a text just written with its
    // header always folds into a summary.
    fold_segment(text, sid, path)
        .ok()
        .and_then(|(summary, _)| summary)
}

/// The active segment read in full, for a worker. The `clear` records are
/// read first, and every tool result one of them lists is loaded without
/// its content. `None` when the file is missing or has no complete header
/// line or no context item.
pub(super) fn load_active(dir: &Path, sid: &str) -> Result<Option<LoadedSegment>, StoreError> {
    let path = dir.join(TRANSCRIPT);
    let Some(file) = open_existing(&path)? else {
        return Ok(None);
    };
    let io = io_error(&path);
    let mut reader = BufReader::new(&file);
    let Some((header, context, line)) = read_start(&mut reader).map_err(io)? else {
        return Ok(None);
    };
    let mut summary = start_summary(header, &context, line);
    let from = summary.fold_at().offset;
    let mut cleared = HashSet::new();
    let mut rotation = None;
    each_line(reader, from, 2, &mut |number, _, line| {
        if number == 3 && summary.header().stripped_through != 0 {
            rotation = rotation_id(line);
        }
        if is_clear(line)
            && let Some(Record::Clear(clear)) = Record::parse(line)
        {
            cleared.extend(clear.items);
        }
    })
    .map_err(io)?;
    let mut records = vec![context];
    let mut lines = vec![line];
    let mut skips = Vec::new();
    if !summary.apply_header_watermark(rotation) {
        skips.push(skipped(sid, &path, 1));
    }
    for_each_line_from(&file, from, 2, &mut |number, offset, line| {
        let end = line_end(offset, line);
        if let Some(mut record) = Record::parse(line)
            && summary.accepts(&record)
        {
            summary.apply(&record);
            summary.folded(end, number);
            if let Record::ToolResult(result) = &mut record
                && cleared.contains(&result.id)
            {
                result.content = Vec::new();
            }
            records.push(record);
            lines.push(Line::new(offset, line.len()));
        } else {
            fold_unread(&mut summary, number, end, line);
            skips.push(skipped(sid, &path, number));
        }
    })
    .map_err(io)?;
    Ok(Some(LoadedSegment {
        summary,
        records,
        lines,
        cleared,
        skipped: skips,
    }))
}

pub(super) struct LoadedSegment {
    pub(super) summary: Summary,
    /// Every record after the header, each cleared tool result without its
    /// content.
    pub(super) records: Vec<Record>,
    /// Where each record's line is.
    pub(super) lines: Vec<Line>,
    /// The tool results the `clear` records list.
    pub(super) cleared: HashSet<u64>,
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
        .map_err(io_error(dir))?
        .into_iter()
        .map(|(_, path)| path)
        .collect();
    paths.extend([dir.join(TRANSCRIPT), dir.join(TRANSCRIPT_TMP)]);
    let mut found = HashSet::new();
    for path in paths {
        let Some(file) = open_existing(&path)? else {
            continue;
        };
        for_each_line(&file, &mut |_, _, line| match Record::parse(line) {
            Some(Record::User(r)) => found.extend(part_files(&r.content)),
            Some(Record::Queued(r)) => found.extend(part_files(&r.content)),
            Some(Record::ToolResult(r)) => {
                found.extend(part_files(&r.content));
                found.extend(r.spill);
            }
            _ => {}
        })
        .map_err(io_error(&path))?;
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
        Some((path, file)) => read_header(&file).map_err(io_error(&path)),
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

/// The turn end a `state` record holds, `compact` unset; `None` for a
/// record without a status.
pub(super) fn turn_end(record: &StateRecord) -> Option<TurnEnd> {
    record.status.map(|status| TurnEnd {
        turn: record.turn,
        state: record.state,
        status,
        reason: record.reason,
        compact: false,
        wake: record.wake,
    })
}

/// An assistant item as the turn reads read it: its turn and the text of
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

/// Runs `read` on the session's active segment. When a rotation replaced
/// the active segment during the read, `read` runs once more on the new
/// one.
fn read_stable<T>(
    dir: &Path,
    sid: &str,
    read: impl Fn(&Path, File) -> Result<T, StoreError>,
) -> Result<T, StoreError> {
    let once = || {
        let Some((path, file)) = open_active(dir)? else {
            return Err(not_found(sid).into());
        };
        let segment = read_header(&file)
            .map_err(io_error(&path))?
            .map(|h| h.segment);
        Ok((segment, read(&path, file)?))
    };
    let (segment, read) = once()?;
    if segment == active_header(dir)?.map(|h| h.segment) {
        return Ok(read);
    }
    once().map(|(_, read)| read)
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
            return Err(not_found(sid).into());
        };
        let active_number = read_header(&active.1)
            .map_err(io_error(&active.0))?
            .map(|h| h.segment);
        let mut from_first = active_number == Some(1);
        let mut files = Vec::new();
        for (number, path) in archives(dir).map_err(io_error(dir))? {
            if let Some(file) = open_existing(&path)? {
                from_first |= number == 1;
                files.push((path, file));
            }
        }
        files.push(active);
        let mut entries = Vec::new();
        let mut skips = Vec::new();
        for (segment, (path, file)) in files.iter().enumerate() {
            for_each_line(file, &mut |line, offset, bytes| match Probe::read(bytes) {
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
            .map_err(io_error(path))?;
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
                .map_err(io_error(path))?;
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
/// The page's first item is found by interpolation search over byte
/// offsets. When that read finds item lines out of order, the page is read
/// again, into a fresh state, by a full scan of every line of every
/// segment, and [`HistoryInfo::unordered`] says where.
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
