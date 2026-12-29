//! The two writers of a session's files. [`WorkerSession`] belongs to the
//! worker and writes everything a turn produces; [`SupervisorSession`]
//! exists only under a held [`SupervisorLock`] and offers only the
//! supervisor's writes. Both hold the session lock, repair the active
//! segment before their first write, write each record with one `write(2)`
//! on an `O_APPEND` descriptor, and refuse every write after one failed.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{self, Seek, Write};
use std::os::unix::fs::{DirBuilderExt, FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

use super::credentials::{self, CredId, Credentials};
use super::lock::{SessionLock, SupervisorLock};
use super::record::{
    Clear, CompactionRecord, ConfigRecord, Header, InlineRef, Item, Kind, ListenerState, Meta,
    NeutralPart, PendingStepNote, Prefix, ProviderRef, Queued, Record, Recovery, RecoveryKind,
    StateRecord, StoredPart, StoredSystem, Told, ToolResultRecord, UserRecord, item_id,
};
use super::segment::{self, archive_name};
use super::summary::{self, Summary};
use super::{
    FILES, INTERRUPTED_CALL, Line, SkippedLine, StateDir, StoreError, StoreErrorKind, TRANSCRIPT,
    TRANSCRIPT_TMP, incomplete, io_error, new_session_id, now, sync_dir,
};
use crate::protocol::{
    CallbackTool, CompactionTrigger, Effort, InlineProvider, ItemRange, Origin, Reason,
    RetainedClientMessage, SessionState, Stop, TurnStatus, Usage,
};

/// A binding as a request gives it.
#[derive(Debug, Clone, PartialEq)]
pub enum NewProvider {
    Profile(String),
    Inline(Box<InlineProvider>),
}

/// An image or file part's bytes and the `<n>` and `<name>` of its path,
/// `files/<item>-<n>-<name>` or `files/q<q>-<n>-<name>`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Attachment {
    pub n: u32,
    pub name: String,
    pub data: Vec<u8>,
}

/// A content part of an accepted input, attachments decoded.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum InputPart {
    Text(String),
    Image {
        media_type: String,
        file: Attachment,
    },
    File {
        name: String,
        media_type: String,
        file: Attachment,
    },
}

/// An input to record as `queued`.
#[derive(Debug, Clone, PartialEq)]
pub struct QueuedInput {
    pub origin: Origin,
    pub parts: Vec<InputPart>,
    pub provider: Option<NewProvider>,
    pub model: Option<String>,
    pub effort: Option<Effort>,
    /// The child session and child turn a wake-up reports.
    pub wake: Option<(String, u64)>,
}

/// A `session.send` for a session without a worker.
#[derive(Debug, Clone, PartialEq)]
pub struct ClientInput {
    pub origin: Origin,
    pub parts: Vec<InputPart>,
    pub provider: Option<NewProvider>,
    pub model: Option<String>,
    pub effort: Option<Effort>,
}

/// Where a `queued` record landed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QueuedAt {
    pub q: u64,
    /// 1-based place among the session's pending inputs.
    pub position: u32,
}

/// The shared write path of both handles.
#[derive(Debug)]
struct Writer {
    sid: String,
    dir: PathBuf,
    _lock: SessionLock,
    file: File,
    summary: Summary,
    stopped: bool,
    unsynced: Option<Recovery>,
    /// The line of the record written last.
    last: Line,
}

fn append_fd(path: &Path) -> Result<File, StoreError> {
    OpenOptions::new()
        .append(true)
        .open(path)
        .map_err(io_error(path))
}

/// Writes the whole buffer with one `write(2)`; a short write is a failure.
fn write_once(file: &mut File, buf: &[u8]) -> io::Result<()> {
    loop {
        match file.write(buf) {
            Ok(n) if n == buf.len() => return Ok(()),
            Ok(n) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    format!("short write: {n} of {} bytes", buf.len()),
                ));
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
}

fn boot_id() -> Option<String> {
    let id = if cfg!(debug_assertions)
        && let Ok(id) = std::env::var("CTX_AGENT_TEST_BOOT_ID")
    {
        id
    } else {
        fs::read_to_string("/proc/sys/kernel/random/boot_id").ok()?
    };
    let id = id.trim();
    (!id.is_empty()).then(|| id.to_owned())
}

pub(super) fn sync_transcript(file: &File, boundary: &str) -> io::Result<()> {
    if cfg!(debug_assertions)
        && let Some(path) = std::env::var_os("CTX_AGENT_TEST_SYNC_PAUSE")
    {
        let path = Path::new(&path);
        let start = std::time::Instant::now();
        crate::log::debug(format_args!("waiting at {boundary} sync"));
        while path.try_exists()? {
            if start.elapsed() >= std::time::Duration::from_secs(10) {
                return Err(io::ErrorKind::TimedOut.into());
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }
    check_sync(boundary)?;
    file.sync_all()
}

pub(super) fn check_sync(boundary: &str) -> io::Result<()> {
    if cfg!(debug_assertions)
        && std::env::var("CTX_AGENT_TEST_SYNC_EIO").as_deref() == Ok(boundary)
        && std::env::var_os("CTX_AGENT_TEST_SYNC_EIO_GATE")
            .is_none_or(|path| Path::new(&path).exists())
    {
        crate::log::debug(format_args!(
            "injecting transcript sync EIO before {boundary}"
        ));
        return Err(io::Error::from_raw_os_error(nix::libc::EIO));
    }
    Ok(())
}

fn marker_boundary(kind: RecoveryKind) -> &'static str {
    match kind {
        RecoveryKind::Attempt => "attempt",
        RecoveryKind::GracefulResume => "graceful_resume",
        RecoveryKind::GracefulStop => "graceful_stop",
    }
}

fn needs_sync(record: &Record) -> bool {
    match record {
        Record::Queued(_) | Record::StepOutcome { .. } => true,
        Record::Assistant(a) => a.stop == Stop::Length,
        Record::User(u) => u.for_step.is_some() || (u.origin == Origin::Event && u.q.is_empty()),
        _ => false,
    }
}

fn attachment(part: &InputPart) -> Option<&Attachment> {
    match part {
        InputPart::Text(_) => None,
        InputPart::Image { file, .. } | InputPart::File { file, .. } => Some(file),
    }
}

/// The longest file name a directory entry takes.
const MAX_FILE_NAME_BYTES: usize = 255;

/// `<prefix>-<n>-<name>`, with the name cut at a character boundary so the
/// whole file name is at most 255 bytes.
fn file_name(prefix: &str, attachment: &Attachment) -> String {
    let head = format!("{prefix}-{}-", attachment.n);
    let room = MAX_FILE_NAME_BYTES.saturating_sub(head.len());
    let end = attachment.name.floor_char_boundary(room);
    format!("{head}{}", &attachment.name[..end])
}

/// The name stays inside `files/` and keeps at least one byte after the
/// cut of [`file_name`].
fn file_name_ok(prefix: &str, attachment: &Attachment) -> bool {
    let name = attachment.name.as_str();
    !name.is_empty()
        && !name.contains(['/', '\0'])
        && format!("{prefix}-{}-", attachment.n).len() < MAX_FILE_NAME_BYTES
}

/// Writes one attachment under `files/` and syncs it. The first call
/// creates `files/` when absent and records in `created` whether it did.
fn write_attachment(
    files: &Path,
    created: &mut Option<bool>,
    prefix: &str,
    attachment: &Attachment,
) -> Result<String, StoreError> {
    if created.is_none() {
        *created = Some(match DirBuilder::new().mode(0o700).create(files) {
            Ok(()) => true,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => false,
            Err(e) => return Err(io_error(files)(e)),
        });
    }
    let name = file_name(prefix, attachment);
    let path = files.join(&name);
    OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(&path)
        .and_then(|mut file| {
            file.write_all(&attachment.data)?;
            file.sync_data()
        })
        .map_err(io_error(&path))?;
    Ok(format!("{FILES}/{name}"))
}

impl Writer {
    fn new(sid: &str, dir: PathBuf, lock: SessionLock, file: File, summary: Summary) -> Self {
        Self {
            sid: sid.to_owned(),
            dir,
            _lock: lock,
            file,
            summary,
            stopped: false,
            unsynced: None,
            last: Line::default(),
        }
    }

    /// Runs `op` unless the handle has stopped, and stops it when `op`
    /// fails.
    fn guarded<T>(
        &mut self,
        op: impl FnOnce(&mut Self) -> Result<T, StoreError>,
    ) -> Result<T, StoreError> {
        if self.stopped {
            return Err(StoreErrorKind::Stopped.into());
        }
        let result = op(self);
        if result.is_err() {
            self.stopped = true;
        }
        result
    }

    /// Appends `record` and folds it into the summary. The fold position
    /// moves past the line only when the summary had read every line
    /// before it.
    fn write(&mut self, record: &Record) -> Result<(), StoreError> {
        if !self.summary.accepts(record) {
            return Err(io_error(&self.dir.join(TRANSCRIPT))(io::Error::new(
                io::ErrorKind::InvalidInput,
                "stripped_through exceeds the last assigned item id",
            )));
        }
        self.guarded(|w| {
            let mut line = serde_json::to_vec(record).map_err(StoreErrorKind::Encode)?;
            line.push(b'\n');
            let end = w
                .append_record(record, &line)
                .map_err(io_error(&w.dir.join(TRANSCRIPT)))?;
            let at = end - line.len() as u64;
            w.summary.apply(record);
            let fold = w.summary.fold_at();
            if fold.offset == at {
                w.summary.folded(end, fold.line + 1);
            }
            w.last = Line::new(at, line.len() - 1);
            Ok(())
        })
    }

    fn append_record(&mut self, record: &Record, line: &[u8]) -> io::Result<u64> {
        let (marker, boundary) = match record {
            Record::Recovery { kind, .. } => (Some(*kind), marker_boundary(*kind)),
            Record::State(s) if !s.state.in_turn() => (None, "state"),
            Record::Stripped { .. } => (None, "stripped"),
            _ => {
                write_once(&mut self.file, line)?;
                if needs_sync(record) {
                    self.file.sync_data()?;
                }
                return self.file.stream_position();
            }
        };
        // An append descriptor can start at offset zero on reopen.
        let before = self.file.metadata()?.len();
        write_once(&mut self.file, line)?;
        let synced = match marker {
            Some(_) => sync_transcript(&self.file, boundary),
            None => check_sync(boundary).and_then(|()| self.file.sync_data()),
        };
        if let Err(error) = synced {
            self.rollback(before, record)?;
            return Err(error);
        }
        Ok(before + line.len() as u64)
    }

    fn rollback(&mut self, before: u64, record: &Record) -> io::Result<()> {
        let truncated = if cfg!(debug_assertions)
            && std::env::var_os("CTX_AGENT_TEST_TRUNCATE_READ_ONLY").is_some()
        {
            File::open(self.dir.join(TRANSCRIPT)).and_then(|file| file.set_len(before))
        } else {
            self.file.set_len(before)
        };
        if let Err(e) = truncated {
            if matches!(record, Record::Stripped { .. }) {
                return segment::replace_prefix(&self.dir, before);
            }
            if let Record::Recovery { kind, .. } = record {
                self.unsynced = Some(self.summary.next_recovery(*kind));
            }
            crate::log::error(format_args!(
                "session {}: cannot roll back transcript append: {e}",
                self.sid
            ));
            return Ok(());
        }
        self.file.seek(io::SeekFrom::Start(before))?;
        self.file.sync_all()
    }

    fn recovery(&mut self, kind: RecoveryKind) -> Result<(), StoreError> {
        self.write(&Record::Recovery {
            at: now(),
            turn: self.summary.turn(),
            kind,
        })
    }

    fn append_item(&mut self, mut item: Item) -> Result<Item, StoreError> {
        if let Item::Assistant(assistant) = &mut item
            && assistant
                .parts
                .iter()
                .any(|p| matches!(p, NeutralPart::ToolCall { .. }))
        {
            assistant.boot_id = boot_id();
        }
        let id = self.summary.next_item_id();
        let record = Record::from(item.stamped(id, now()));
        self.write(&record)?;
        Ok(record
            .into_item()
            .expect("a record built from an item is an item"))
    }

    fn refuse_ended(&self) -> Result<(), StoreError> {
        if self.summary.state() == SessionState::Killed {
            let session = self.sid.clone();
            return Err(StoreErrorKind::Ended { session }.into());
        }
        Ok(())
    }

    /// The credentials entry an inline binding switch references. An
    /// inline provider that equals the entry of the binding the next turn
    /// starts with is that binding: nothing is written and `None` says the
    /// provider does not change. Otherwise `credentials.json` is written
    /// with a new entry, keeping only the entries the current binding and
    /// the pending inputs reference.
    fn credential_for(&mut self, provider: &InlineProvider) -> Result<Option<CredId>, StoreError> {
        self.guarded(|w| {
            let mut entries = credentials::read(&w.dir)?.unwrap_or_default();
            if let ProviderRef::Inline(next) = w.summary.next_binding().provider
                && entries.get(&next.cred) == Some(provider)
            {
                return Ok(None);
            }
            let highest = entries.keys().next_back().map_or(0, |id| id.get());
            let id = CredId::new(highest.max(w.summary.max_cred()) + 1);
            let keep: HashSet<CredId> = w.summary.referenced_creds().collect();
            entries.retain(|cred, _| keep.contains(cred));
            entries.insert(id, provider.clone());
            credentials::write(&w.dir, &entries)?;
            Ok(Some(id))
        })
    }

    /// The reference a binding switch records; `None` for an inline
    /// provider that leaves the binding as it is.
    fn provider_ref(&mut self, provider: NewProvider) -> Result<Option<ProviderRef>, StoreError> {
        Ok(match provider {
            NewProvider::Profile(name) => Some(ProviderRef::Profile(name)),
            NewProvider::Inline(inline) => self.credential_for(&inline)?.map(|cred| {
                ProviderRef::Inline(InlineRef {
                    dialect: inline.dialect,
                    base_url: inline.base_url,
                    cred,
                })
            }),
        })
    }

    /// Writes the attachments of `parts` under `files/<prefix>-<n>-<name>`,
    /// then syncs `files/`, and the session directory when `files/` was
    /// created here. A bad name refuses the input before any write.
    fn store_parts(
        &mut self,
        prefix: &str,
        parts: Vec<InputPart>,
    ) -> Result<Vec<StoredPart>, StoreError> {
        if let Some(bad) = parts
            .iter()
            .filter_map(attachment)
            .find(|a| !file_name_ok(prefix, a))
        {
            let name = bad.name.clone();
            return Err(StoreErrorKind::BadFileName { name }.into());
        }
        self.guarded(|w| {
            let files = w.dir.join(FILES);
            let mut created = None;
            let stored = parts
                .into_iter()
                .map(|part| {
                    Ok(match part {
                        InputPart::Text(text) => StoredPart::Text { text },
                        InputPart::Image { media_type, file } => StoredPart::Image {
                            media_type,
                            file: write_attachment(&files, &mut created, prefix, &file)?,
                        },
                        InputPart::File {
                            name,
                            media_type,
                            file,
                        } => StoredPart::File {
                            name,
                            media_type,
                            file: write_attachment(&files, &mut created, prefix, &file)?,
                        },
                    })
                })
                .collect::<Result<Vec<_>, StoreError>>()?;
            if let Some(created) = created {
                sync_dir(&files)?;
                if created {
                    sync_dir(&w.dir)?;
                }
            }
            Ok(stored)
        })
    }

    fn queue(&mut self, input: QueuedInput) -> Result<(QueuedAt, Queued), StoreError> {
        let q = self.summary.max_q() + 1;
        let provider = input
            .provider
            .map(|p| self.provider_ref(p))
            .transpose()?
            .flatten();
        let content = self.store_parts(&format!("q{q}"), input.parts)?;
        let (child, child_turn) = input.wake.unzip();
        let record = Record::Queued(Queued {
            at: now(),
            q,
            origin: input.origin,
            content,
            provider,
            model: input.model,
            effort: input.effort,
            child,
            child_turn,
        });
        self.write(&record)?;
        let Record::Queued(queued) = record else {
            unreachable!("the record was built as queued");
        };
        let position = u32::try_from(self.summary.pending().len()).unwrap_or(u32::MAX);
        Ok((QueuedAt { q, position }, queued))
    }
}

/// What a worker reads when it opens its session.
#[derive(Debug, Clone, PartialEq)]
pub struct Loaded {
    /// The active segment after the header, the results recorded for
    /// interrupted tool calls included. A tool result a `clear` record
    /// lists has no content.
    pub records: Vec<Record>,
    /// Where each record's line is in the active segment.
    pub lines: Vec<Line>,
    /// The tool results the `clear` records list.
    pub cleared: HashSet<u64>,
    pub stripped_through: u64,
    pub skipped: Vec<SkippedLine>,
}

/// A worker's handle on its session, held for the worker's life.
#[derive(Debug)]
pub struct WorkerSession {
    w: Writer,
    context: UserRecord,
    pub(crate) represented: Told,
    pub(crate) listener: ListenerState,
    /// Pending inputs, by ascending `q`.
    queued: Vec<Queued>,
}

/// Records copied after the compaction item by a rewrite.
#[derive(Debug, Clone, PartialEq)]
pub enum TailRecord {
    /// Item `id`, copied byte for byte from its line in the active
    /// segment.
    Item {
        id: u64,
        line: Line,
    },
    Clear(Clear),
}

/// The exact lines to keep and the prompt they leave after rotation.
pub(crate) struct PreparedTail {
    bytes: Vec<u8>,
    lines: Vec<Line>,
    pub(crate) represented: Told,
    pub(crate) listener: ListenerState,
}

struct Replay<'a> {
    initial: &'a Told,
    represented: Told,
    listener: ListenerState,
    results: HashSet<u64>,
    rewrite: u64,
}

impl<'a> Replay<'a> {
    fn new(header: &'a Header, snapshot: Option<(&Told, u64)>) -> Self {
        let initial = &header.initial_told;
        let (represented, rewrite) = match snapshot {
            Some((selected, id)) => (selected.rotation_candidates(initial), id),
            None => (initial.clone(), 0),
        };
        Self {
            initial,
            represented,
            rewrite,
            listener: header.initial_listener,
            results: HashSet::new(),
        }
    }

    fn in_tail(&mut self, id: u64) -> bool {
        if id < self.rewrite {
            return true;
        }
        if self.rewrite != 0 {
            self.represented.finish_tail(self.initial);
            self.rewrite = 0;
        }
        false
    }

    fn record(&mut self, record: &Record) {
        match record {
            Record::User(note) if note.origin == Origin::Note => {
                if self.in_tail(note.id) {
                    self.represented.restore(&note.told, None);
                } else {
                    self.represented.apply(&note.told);
                }
                if let Some(state) = note.listener {
                    self.listener = state;
                }
            }
            Record::ToolResult(result) if result.ok => {
                self.results.insert(result.id);
                if self.in_tail(result.id) {
                    self.represented.restore(&result.told, Some(result.id));
                } else {
                    self.represented.apply_read(result);
                }
            }
            _ => {}
        }
    }

    fn finish(mut self, cleared: &HashSet<u64>) -> (Told, ListenerState) {
        if self.rewrite != 0 {
            self.represented.finish_tail(self.initial);
        }
        self.represented
            .check_windows(|id| self.results.contains(&id) && !cleared.contains(&id));
        (self.represented, self.listener)
    }
}

/// A rewrite's compaction item, and where the new segment holds its items.
#[derive(Debug, Clone, PartialEq)]
pub struct Rewritten {
    pub item: CompactionRecord,
    /// The context item's line.
    pub context: Line,
    /// The compaction item's line.
    pub compaction: Line,
    /// The lines of the tail items, in the order the rewrite was given them.
    pub tail: Vec<Line>,
}

/// The compaction item of a rewrite; the store assigns its id.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewCompaction {
    pub turn: u64,
    pub replaces: ItemRange,
    pub summary: String,
    pub retained_client_messages: Vec<RetainedClientMessage>,
    pub trigger: CompactionTrigger,
    pub tokens_before: u64,
    pub tokens_after: u64,
    pub provider: String,
    pub model: String,
    pub turn_step: u64,
    pub turn_stop: Option<Stop>,
    pub turn_continuations: u32,
    pub turn_usage: Usage,
}

impl WorkerSession {
    /// Takes the session lock, retrying a held one briefly, repairs and
    /// reads the active segment, and records failed results for interrupted tool calls: each
    /// tool call of the last assistant item without a result gets one
    /// saying the call was interrupted.
    pub fn open(state: &StateDir, sid: &str) -> Result<(Self, Loaded), StoreError> {
        let lock = SessionLock::acquire(state, sid)?;
        let dir = state.session(sid)?;
        segment::repair(&dir)?;
        let loaded = segment::load_active(&dir, sid)?.ok_or_else(|| incomplete(sid))?;
        let Some(Record::User(context)) = loaded.records.first() else {
            return Err(incomplete(sid).into());
        };
        let queued = loaded
            .records
            .iter()
            .filter_map(|r| match r {
                Record::Queued(q) if loaded.summary.is_pending(q.q) => Some(q.clone()),
                _ => None,
            })
            .collect();
        let file = append_fd(&dir.join(TRANSCRIPT))?;
        let header = loaded.summary.header();
        let snapshot = match loaded.records.get(1) {
            Some(Record::Compaction(c)) => Some((&c.represented, c.id)),
            _ => None,
        };
        let mut replay = Replay::new(header, snapshot);
        for record in &loaded.records {
            replay.record(record);
        }
        let (represented, listener) = replay.finish(&loaded.cleared);
        let mut session = Self {
            represented,
            listener,
            w: Writer::new(sid, dir, lock, file, loaded.summary),
            context: context.clone(),
            queued,
        };
        let (mut records, mut lines) = (loaded.records, loaded.lines);
        let interrupted = interrupted_calls(&records, loaded.skipped.is_empty());
        let repaired = !interrupted.is_empty();
        for result in interrupted {
            let item = session.append_item(Item::ToolResult(result))?;
            records.push(item.into());
            lines.push(session.last_line());
        }
        if repaired {
            session.sync_before_effect("interrupted_calls")?;
        }
        let stripped_through = session.summary().stripped_through();
        Ok((
            session,
            Loaded {
                stripped_through,
                records,
                lines,
                cleared: loaded.cleared,
                skipped: loaded.skipped,
            },
        ))
    }

    pub(crate) fn sync_before_effect(&mut self, tool: &str) -> Result<(), StoreError> {
        self.w
            .guarded(|w| sync_transcript(&w.file, tool).map_err(io_error(&w.dir.join(TRANSCRIPT))))
    }

    pub(crate) fn graceful_stop(&mut self) -> Result<(), StoreError> {
        if self.summary().state().in_turn() {
            self.w.recovery(RecoveryKind::GracefulStop)?;
        }
        Ok(())
    }

    /// The line of the record appended last.
    pub fn last_line(&self) -> Line {
        self.w.last
    }

    pub fn summary(&self) -> &Summary {
        &self.w.summary
    }

    pub(crate) fn restore_continuations(&mut self, minimum: u32) {
        self.w.summary.restore_continuations(minimum);
    }

    /// An earlier write failed; the handle writes nothing more.
    pub fn is_stopped(&self) -> bool {
        self.w.stopped
    }

    pub fn dir(&self) -> &Path {
        &self.w.dir
    }

    /// The context item, item 1.
    pub fn context_item(&self) -> &UserRecord {
        &self.context
    }

    /// Pending inputs in queue order.
    pub fn pending_inputs(&self) -> impl Iterator<Item = &Queued> {
        self.queued.iter()
    }

    pub fn credentials(&self) -> Result<Option<Credentials>, StoreError> {
        credentials::read(&self.w.dir)
    }

    /// Drops the pending inputs the summary no longer lists.
    fn prune_queued(&mut self) {
        let summary = &self.w.summary;
        self.queued.retain(|queued| summary.is_pending(queued.q));
    }

    fn append(&mut self, record: &Record) -> Result<(), StoreError> {
        self.w.write(record)?;
        self.prune_queued();
        Ok(())
    }

    pub(crate) fn append_step_outcome(
        &mut self,
        turn: u64,
        number: u64,
        usage: Usage,
        stop: Option<Stop>,
        pending: PendingStepNote,
    ) -> Result<(), StoreError> {
        self.append(&Record::StepOutcome {
            at: now(),
            turn,
            step: number,
            usage,
            stop,
            pending,
        })
    }

    /// Appends an item with the next id and the current time, and returns
    /// it as written.
    pub fn append_item(&mut self, item: Item) -> Result<Item, StoreError> {
        let item = self.w.append_item(item)?;
        match &item {
            Item::User(note) if note.origin == Origin::Note => {
                self.represented.apply(&note.told);
                if let Some(state) = note.listener {
                    self.listener = state;
                }
            }
            Item::ToolResult(result) => self.represented.apply_read(result),
            _ => {}
        }
        if let Item::User(user) = &item
            && !user.q.is_empty()
        {
            self.prune_queued();
        }
        Ok(item)
    }

    /// Appends a user item for an input taken directly, its attachments
    /// written first under `files/<item>-<n>-<name>`.
    pub fn append_input(
        &mut self,
        turn: u64,
        origin: Origin,
        parts: Vec<InputPart>,
        wake: Option<(String, u64)>,
    ) -> Result<Item, StoreError> {
        let id = self.w.summary.next_item_id();
        let content = self.w.store_parts(&id.to_string(), parts)?;
        let (child, child_turn) = wake.unzip();
        self.append_item(Item::User(UserRecord {
            told: Told::default(),
            listener: None,
            for_step: None,
            continuation: None,
            at: String::new(),
            id,
            turn,
            origin,
            content,
            q: Vec::new(),
            child,
            child_turn,
        }))
    }

    /// Appends the result of a tool call whose content is `parts`, its
    /// attachments written first under `files/<item>-<n>-<name>`.
    pub fn append_tool_result(
        &mut self,
        result: ToolResultRecord,
        parts: Vec<InputPart>,
    ) -> Result<Item, StoreError> {
        let id = self.w.summary.next_item_id();
        let content = self.w.store_parts(&id.to_string(), parts)?;
        let item = self.append_item(Item::ToolResult(ToolResultRecord {
            id,
            content,
            ..result
        }))?;
        super::test_crash_after("tool_result");
        Ok(item)
    }

    /// Records an input as `queued`: credentials and attachments first.
    pub fn queue_input(&mut self, input: QueuedInput) -> Result<QueuedAt, StoreError> {
        let (at, queued) = self.w.queue(input)?;
        self.queued.push(queued);
        Ok(at)
    }

    /// The provider reference a binding switch taken directly into a turn
    /// records. An inline provider first gets a new `credentials.json`
    /// entry; it is `None` when it equals the entry of the binding the next
    /// turn starts with.
    pub fn provider_ref(
        &mut self,
        provider: NewProvider,
    ) -> Result<Option<ProviderRef>, StoreError> {
        self.w.provider_ref(provider)
    }

    /// Appends a `state` record; `at` is set to the current time.
    pub fn append_state(&mut self, mut state: StateRecord) -> Result<(), StoreError> {
        state.at = now();
        self.append(&Record::State(state))
    }

    /// Appends a `config` record; `at` is set to the current time.
    pub fn append_config(&mut self, mut config: ConfigRecord) -> Result<(), StoreError> {
        config.at = now();
        self.append(&Record::Config(config))
    }

    /// Appends a `meta` record; `at` is set to the current time.
    pub fn append_meta(&mut self, mut meta: Meta) -> Result<(), StoreError> {
        meta.at = now();
        self.append(&Record::Meta(meta))
    }

    /// Appends a `clear` record whose rewrite id is the next item id not
    /// yet assigned, and returns it as written.
    pub fn append_clear(&mut self, first: u64, items: Vec<u64>) -> Result<Clear, StoreError> {
        let clear = Clear {
            at: now(),
            rewrite: self.w.summary.next_item_id(),
            first,
            items,
        };
        self.append(&Record::Clear(clear.clone()))?;
        let cleared: HashSet<_> = clear.items.iter().copied().collect();
        self.represented.check_windows(|id| !cleared.contains(&id));
        Ok(clear)
    }

    pub(crate) fn append_stripped(&mut self, stripped_through: u64) -> Result<(), StoreError> {
        self.append(&Record::Stripped {
            at: now(),
            stripped_through,
        })
    }

    /// Rotates the active segment. The header carries the current binding,
    /// title, compaction flag, preview, highest `q` and delivered wake-ups.
    /// The context and compaction items precede the copied `tail` lines,
    /// the latest state, any unresolved step outcome and pending inputs.
    /// The new segment is written and synced as
    /// `transcript.jsonl.tmp`, the active segment is renamed to
    /// `transcript.<s>.jsonl` (its header `segment`), and the temp file
    /// becomes the active segment. A tail line that does not hold its item
    /// fails the rewrite before any rename.
    pub fn rewrite(
        &mut self,
        compaction: NewCompaction,
        tail: Vec<TailRecord>,
    ) -> Result<Rewritten, StoreError> {
        let prepared = self.prepare_tail(tail)?;
        self.rewrite_prepared(compaction, prepared)
    }

    pub(crate) fn prepare_tail(
        &mut self,
        tail: Vec<TailRecord>,
    ) -> Result<PreparedTail, StoreError> {
        self.w.refuse_ended()?;
        self.w.guarded(|w| {
            let mut replay = Replay::new(
                w.summary.header(),
                Some((&self.represented, w.summary.next_item_id())),
            );
            let active = w.dir.join(TRANSCRIPT);
            let source = File::open(&active).map_err(io_error(&active))?;
            let mut bytes = Vec::new();
            // History pages use item order. Return offsets in request order
            // even when a repaired result precedes an earlier note there.
            let mut ordered: Vec<_> = tail.into_iter().enumerate().collect();
            ordered.sort_by_key(|(_, record)| match record {
                TailRecord::Item { id, .. } => *id,
                TailRecord::Clear(_) => u64::MAX,
            });
            let mut lines = Vec::new();
            let mut cleared = HashSet::new();
            for (position, record) in ordered {
                match record {
                    TailRecord::Item { id, line } => {
                        let start = bytes.len();
                        lines.push((position, copy_line(&mut bytes, &source, &active, id, line)?));
                        let raw = &bytes[start..];
                        if matches!(
                            Prefix::read(raw),
                            Prefix::Item(Kind::User | Kind::ToolResult, _) | Prefix::Unknown
                        ) && let Some(record) = Record::parse(raw)
                        {
                            replay.record(&record);
                        }
                    }
                    TailRecord::Clear(clear) => {
                        cleared.extend(clear.items.iter().copied());
                        push_line(&mut bytes, &Record::Clear(clear))?;
                    }
                }
            }
            let (represented, listener) = replay.finish(&cleared);
            lines.sort_unstable_by_key(|(position, _)| *position);
            Ok(PreparedTail {
                bytes,
                lines: lines.into_iter().map(|(_, line)| line).collect(),
                represented,
                listener,
            })
        })
    }

    pub(crate) fn rewrite_prepared(
        &mut self,
        compaction: NewCompaction,
        prepared: PreparedTail,
    ) -> Result<Rewritten, StoreError> {
        let PreparedTail {
            bytes,
            mut lines,
            represented,
            listener,
        } = prepared;
        let summary = &self.w.summary;
        let id = summary.next_item_id();
        let at = now();
        let item = CompactionRecord {
            represented: represented.clone(),
            at: at.clone(),
            id,
            turn: compaction.turn,
            replaces: compaction.replaces,
            summary: compaction.summary,
            retained_client_messages: compaction.retained_client_messages,
            trigger: compaction.trigger,
            tokens_before: compaction.tokens_before,
            tokens_after: compaction.tokens_after,
            provider: compaction.provider,
            model: compaction.model,
            turn_step: compaction.turn_step,
            turn_stop: compaction.turn_stop,
            turn_continuations: compaction.turn_continuations,
            turn_usage: compaction.turn_usage,
        };
        let old = summary.header();
        let header = Header {
            at: at.clone(),
            provider: summary.provider().clone(),
            model: summary.model().to_owned(),
            effort: summary.effort(),
            title: summary.title().map(str::to_owned),
            compaction: summary.compaction(),
            segment: old.segment + 1,
            preview: summary.preview().map(str::to_owned),
            first_client_id: summary.first_client_id(),
            q: summary.max_q(),
            delivered: summary.delivered().clone(),
            recovery: summary.recovery(),
            stripped_through: summary.stripped_through(),
            ..old.clone()
        };
        let last_state = summary.last_state().cloned().map(Record::State);
        let archive = archive_name(old.segment);
        let (context_item, queued) = (&self.context, &self.queued);
        let (context, compaction, tail) = self.w.guarded(|w| {
            let active = w.dir.join(TRANSCRIPT);
            let mut text = Vec::new();
            push_line(&mut text, &Record::Header(header))?;
            let context = push_line(&mut text, &Record::User(context_item.clone()))?;
            let compaction = push_line(&mut text, &Record::Compaction(item.clone()))?;
            for line in &mut lines {
                line.at += text.len() as u64;
            }
            text.extend_from_slice(&bytes);
            drop(bytes);
            if let Some(state) = &last_state {
                push_line(&mut text, state)?;
            }
            if let Some(outcome) = w.summary.pending_outcome() {
                push_line(&mut text, outcome)?;
            }
            for input in queued {
                push_line(&mut text, &Record::Queued(input.clone()))?;
            }
            rotate(w, &text, &archive)?;
            w.summary =
                segment::fold_text(&text, &w.sid, &active).ok_or_else(|| incomplete(&w.sid))?;
            Ok((context, compaction, lines))
        })?;
        self.represented = represented;
        self.listener = listener;
        Ok(Rewritten {
            item,
            context,
            compaction,
            tail,
        })
    }

    /// Points appends at another file, so a test can make them fail.
    #[cfg(test)]
    pub(super) fn redirect_appends(&mut self, path: &Path) {
        self.w.file = append_fd(path).expect("test append target opens");
    }
}

/// Test hook, read from the worker's environment: a rotation waits this
/// many milliseconds before each of its two renames.
const TEST_ROTATE_PAUSE_VAR: &str = "CTX_AGENT_TEST_ROTATE_PAUSE_MS";

/// Appends `record` as a line to `text` and returns where the line is.
fn push_line(text: &mut Vec<u8>, record: &Record) -> Result<Line, StoreError> {
    let at = text.len();
    serde_json::to_writer(&mut *text, record).map_err(StoreErrorKind::Encode)?;
    let line = Line::new(at as u64, text.len() - at);
    text.push(b'\n');
    Ok(line)
}

/// Appends to `text` the line of item `id` in `source` at `line`, with its
/// `\n`, and returns where it is in `text`.
fn copy_line(
    text: &mut Vec<u8>,
    source: &File,
    path: &Path,
    id: u64,
    line: Line,
) -> Result<Line, StoreError> {
    let start = text.len();
    text.resize(start + line.len + 1, 0);
    source
        .read_exact_at(&mut text[start..], line.at)
        .map_err(io_error(path))?;
    let bytes = &text[start..start + line.len];
    let found = match Prefix::read(bytes) {
        Prefix::Item(_, found) => Some(found),
        _ => item_id(bytes),
    };
    if text.last() != Some(&b'\n') || found != Some(id) {
        return Err(io_error(path)(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("the line at byte {} is not item {id}", line.at),
        )));
    }
    Ok(Line::new(start as u64, line.len))
}

fn rotate(w: &mut Writer, text: &[u8], archive: &str) -> Result<(), StoreError> {
    let active = w.dir.join(TRANSCRIPT);
    let tmp = w.dir.join(TRANSCRIPT_TMP);
    let archive = w.dir.join(archive);
    w.file.sync_data().map_err(io_error(&active))?;
    OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(&tmp)
        .and_then(|mut file| {
            file.write_all(text)?;
            file.sync_all()
        })
        .map_err(io_error(&tmp))?;
    if segment::exists(&archive)? {
        return Err(io_error(&archive)(io::ErrorKind::AlreadyExists.into()));
    }
    let pause = crate::test_ms(TEST_ROTATE_PAUSE_VAR).unwrap_or_default();
    std::thread::sleep(pause);
    fs::rename(&active, &archive).map_err(io_error(&archive))?;
    std::thread::sleep(pause);
    fs::rename(&tmp, &active).map_err(io_error(&active))?;
    sync_dir(&w.dir)?;
    w.file = append_fd(&active)?;
    Ok(())
}

/// Failed results for the tool calls of the last assistant item that no
/// later tool result answers.
fn interrupted_calls(records: &[Record], clean: bool) -> Vec<ToolResultRecord> {
    let Some((at, assistant)) = records.iter().enumerate().rev().find_map(|(i, r)| match r {
        Record::Assistant(a) => Some((i, a)),
        _ => None,
    }) else {
        return Vec::new();
    };
    let calls: Vec<_> = assistant
        .parts
        .iter()
        .filter_map(|part| match part {
            NeutralPart::ToolCall { call_id, name, .. } => Some((call_id, name)),
            _ => None,
        })
        .collect();
    if calls.is_empty() {
        return Vec::new();
    }
    let mut ids = HashSet::new();
    let mut intact = clean
        && assistant.boot_id.is_some()
        && assistant.boot_id == boot_id()
        && calls
            .iter()
            .all(|(id, _)| !id.is_empty() && ids.insert(*id));
    let mut answered = HashMap::new();
    for record in &records[at + 1..] {
        match record {
            Record::TailRepaired { .. } => intact = false,
            Record::ToolResult(result) => {
                intact &= result.turn == assistant.turn
                    && calls.get(answered.len()) == Some(&(&result.call_id, &result.name));
                if result.turn == assistant.turn {
                    *answered
                        .entry((&result.call_id, &result.name))
                        .or_insert(0usize) += 1;
                }
            }
            _ => {}
        }
    }
    calls
        .into_iter()
        .filter(|call| {
            let Some(count) = answered.get_mut(call).filter(|count| **count > 0) else {
                return true;
            };
            *count -= 1;
            false
        })
        .enumerate()
        .map(|(index, (call_id, name))| {
            let text = if intact && index > 0 {
                super::NOT_STARTED_CALL
            } else {
                INTERRUPTED_CALL
            };
            ToolResultRecord {
                told: Told::default(),
                at: String::new(),
                id: 0,
                turn: assistant.turn,
                call_id: call_id.clone(),
                name: name.clone(),
                ok: false,
                content: vec![StoredPart::Text {
                    text: text.to_owned(),
                }],
                spill: None,
            }
        })
        .collect()
}

impl UserRecord {
    fn context(text: String) -> Self {
        Self {
            told: Told::default(),
            listener: None,
            for_step: None,
            continuation: None,
            at: String::new(),
            id: 1,
            turn: 0,
            origin: Origin::Context,
            content: vec![StoredPart::Text { text }],
            q: Vec::new(),
            child: None,
            child_turn: None,
        }
    }
}

/// A new session: everything its header holds, the context item's text
/// and the first input.
#[derive(Debug, Clone, PartialEq)]
pub struct NewSession {
    pub parent: Option<String>,
    /// The parent's root; `None` for a root session.
    pub root: Option<String>,
    pub depth: u32,
    pub cwd: PathBuf,
    pub provider: NewProvider,
    pub model: String,
    pub effort: Option<Effort>,
    pub system: StoredSystem,
    pub compaction: bool,
    pub subagents: bool,
    pub tools: Vec<CallbackTool>,
    pub title: Option<String>,
    pub context: String,
    pub initial_told: Told,
    pub initial_listener: ListenerState,
    pub input: Option<Vec<InputPart>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Created {
    pub summary: Summary,
    /// The input's `queued` record.
    pub queued: Option<QueuedAt>,
}

/// A state record the supervisor writes for a session without a worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SupervisorState {
    /// `killed`: `session.end`, an ended ancestor, or the kill after an
    /// end request went unanswered. Without `wake`, a turn it ends wakes
    /// nobody.
    Killed { wake: bool },
    /// `completed` with reason `interrupted`: the kill after an interrupt
    /// went unanswered.
    Interrupted,
    /// `failed` with reason `crash_loop`.
    CrashLoop,
    /// `failed` with reason `storage`, after the worker's append failed.
    Storage,
}

/// The supervisor's handle on a session without a worker, for one write.
/// It holds the session lock until dropped.
#[derive(Debug)]
pub struct SupervisorSession<'a> {
    w: Writer,
    _supervisor: &'a SupervisorLock,
}

pub(crate) struct LockedSession<'a> {
    supervisor: &'a SupervisorLock,
    lock: SessionLock,
    dir: PathBuf,
    sid: String,
}

impl<'a> LockedSession<'a> {
    pub(crate) fn read(&self, row: Option<&Summary>) -> Result<Summary, StoreError> {
        Ok(segment::scan_active(&self.dir, &self.sid, row)?
            .folded()
            .ok_or_else(|| incomplete(&self.sid))?
            .summary)
    }

    pub(crate) fn open(self, row: Option<&Summary>) -> Result<SupervisorSession<'a>, StoreError> {
        segment::repair(&self.dir)?;
        let summary = self.read(row)?;
        let file = append_fd(&self.dir.join(TRANSCRIPT))?;
        Ok(SupervisorSession {
            w: Writer::new(&self.sid, self.dir, self.lock, file, summary),
            _supervisor: self.supervisor,
        })
    }
}

impl SupervisorLock {
    pub(crate) fn lock_session(&self, sid: &str) -> Result<LockedSession<'_>, StoreError> {
        Ok(LockedSession {
            supervisor: self,
            lock: SessionLock::acquire(self.state(), sid)?,
            dir: self.state().session(sid)?,
            sid: sid.to_owned(),
        })
    }

    /// Takes the session lock, retrying a held one briefly, and repairs
    /// the active segment. With `row`, the summary of an earlier read of
    /// the session, the segment is read on from where that read stopped
    /// while it is the same segment.
    pub fn open_session(
        &self,
        sid: &str,
        row: Option<&Summary>,
    ) -> Result<SupervisorSession<'_>, StoreError> {
        self.lock_session(sid)?.open(row)
    }

    /// Creates a session directory and writes, under its lock: the
    /// credentials entry of an inline provider as cred 1, the header, the
    /// context item, and the input as a `queued` record. Without an input
    /// the transcript is synced after the context item. When any write
    /// fails the directory is removed.
    pub fn create_session(&self, new: NewSession) -> Result<Created, StoreError> {
        let sid = new_session_id()?;
        let dir = self.state().session(&sid)?;
        DirBuilder::new()
            .mode(0o700)
            .create(&dir)
            .map_err(io_error(&dir))?;
        let created = self.write_new(&sid, &dir, new);
        if created.is_err() {
            let _ = fs::remove_dir_all(&dir);
        }
        created
    }

    fn write_new(&self, sid: &str, dir: &Path, new: NewSession) -> Result<Created, StoreError> {
        let lock = SessionLock::acquire(self.state(), sid)?;
        let provider = match new.provider {
            NewProvider::Profile(name) => ProviderRef::Profile(name),
            NewProvider::Inline(inline) => {
                let cred = CredId::new(1);
                let reference = ProviderRef::Inline(InlineRef {
                    dialect: inline.dialect,
                    base_url: inline.base_url.clone(),
                    cred,
                });
                credentials::write(dir, &BTreeMap::from([(cred, *inline)]))?;
                reference
            }
        };
        let preview = new
            .input
            .as_deref()
            .and_then(|parts| {
                parts.iter().find_map(|part| match part {
                    InputPart::Text(text) => Some(text.as_str()),
                    _ => None,
                })
            })
            .map(summary::preview);
        let at = now();
        let header = Header {
            initial_told: new.initial_told,
            initial_listener: new.initial_listener,
            at: at.clone(),
            v: 1,
            session: sid.to_owned(),
            parent: new.parent,
            root: new.root.unwrap_or_else(|| sid.to_owned()),
            depth: new.depth,
            created: at,
            cwd: new.cwd,
            provider,
            model: new.model,
            effort: new.effort,
            system: new.system,
            compaction: new.compaction,
            subagents: new.subagents,
            tools: new.tools,
            title: new.title,
            segment: 1,
            preview,
            first_client_id: None,
            q: 0,
            delivered: BTreeMap::new(),
            recovery: None,
            stripped_through: 0,
        };
        let path = dir.join(TRANSCRIPT);
        let file = OpenOptions::new()
            .append(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)
            .map_err(io_error(&path))?;
        let mut w = Writer::new(
            sid,
            dir.to_owned(),
            lock,
            file,
            Summary::new(header.clone()),
        );
        w.write(&Record::Header(header))?;
        w.append_item(Item::User(UserRecord::context(new.context)))?;
        let queued = new
            .input
            .map(|parts| {
                w.queue(QueuedInput {
                    origin: Origin::Client,
                    parts,
                    provider: None,
                    model: None,
                    effort: None,
                    wake: None,
                })
                .map(|(at, _)| at)
            })
            .transpose()?;
        if queued.is_none() {
            w.file.sync_data().map_err(io_error(&path))?;
        }
        sync_dir(dir)?;
        sync_dir(&self.state().sessions())?;
        Ok(Created {
            summary: w.summary,
            queued,
        })
    }
}

impl SupervisorSession<'_> {
    pub fn summary(&self) -> &Summary {
        &self.w.summary
    }

    pub(crate) fn record_recovery(&mut self, kind: RecoveryKind) -> Result<(), StoreError> {
        self.w.recovery(kind)
    }

    pub(crate) fn unsynced_marker(&self) -> Option<Recovery> {
        self.w.unsynced
    }

    pub(crate) fn sync_recovery(&mut self, kind: RecoveryKind) -> Result<(), StoreError> {
        self.rewrite_synced(marker_boundary(kind))
    }

    pub(crate) fn sync_end(&mut self) -> Result<(), StoreError> {
        self.rewrite_synced("state")
    }

    fn rewrite_synced(&mut self, boundary: &str) -> Result<(), StoreError> {
        self.w.guarded(|w| {
            w.file = segment::rewrite_synced(&w.dir, boundary)?;
            Ok(())
        })
    }

    /// Records a client input as `queued`: credentials and attachments
    /// first. Refused on a `killed` session.
    pub fn queue_input(&mut self, input: ClientInput) -> Result<QueuedAt, StoreError> {
        self.w.refuse_ended()?;
        let (at, _) = self.w.queue(QueuedInput {
            origin: input.origin,
            parts: input.parts,
            provider: input.provider,
            model: input.model,
            effort: input.effort,
            wake: None,
        })?;
        Ok(at)
    }

    /// Records the wake-up of `child` for `child_turn` as a `queued`
    /// record with origin `wake` and the one text part `text`, unless the
    /// transcript already records that pair. Returns whether it wrote one.
    /// Refused on a `killed` session.
    pub fn queue_wake(
        &mut self,
        child: &str,
        child_turn: u64,
        text: String,
    ) -> Result<bool, StoreError> {
        self.w.refuse_ended()?;
        if self.w.summary.is_delivered(child, child_turn) {
            return Ok(false);
        }
        self.w.queue(QueuedInput {
            origin: Origin::Wake,
            parts: vec![InputPart::Text(text)],
            provider: None,
            model: None,
            effort: None,
            wake: Some((child.to_owned(), child_turn)),
        })?;
        Ok(true)
    }

    /// Appends a `meta` record for `session.update`. Refused on a `killed`
    /// session.
    pub fn update(
        &mut self,
        title: Option<String>,
        compaction: Option<bool>,
    ) -> Result<(), StoreError> {
        self.w.refuse_ended()?;
        self.w.write(&Record::Meta(Meta {
            at: now(),
            title,
            compaction,
        }))
    }

    /// Appends a state record with the last record's turn and totals.
    /// `Killed` on a killed session and `Interrupted` on a session with no
    /// turn in progress write nothing and return false; the other states
    /// are refused on a killed session. A `killed` record that ends a turn
    /// in progress carries status `interrupted`.
    pub fn record_state(&mut self, state: SupervisorState) -> Result<bool, StoreError> {
        let summary = &self.w.summary;
        let nothing_to_end = match state {
            SupervisorState::Killed { .. } => summary.state() == SessionState::Killed,
            SupervisorState::Interrupted => !summary.state().in_turn(),
            SupervisorState::CrashLoop | SupervisorState::Storage => false,
        };
        if nothing_to_end {
            return Ok(false);
        }
        self.w.refuse_ended()?;
        let in_turn = summary.state().in_turn();
        let wake = !(in_turn && state == SupervisorState::Killed { wake: false });
        let (state, reason, status) = match state {
            SupervisorState::Killed { .. } => (
                SessionState::Killed,
                None,
                in_turn.then_some(TurnStatus::Interrupted),
            ),
            SupervisorState::Interrupted => (
                SessionState::Completed,
                Some(Reason::Interrupted),
                Some(TurnStatus::Interrupted),
            ),
            SupervisorState::CrashLoop => (
                SessionState::Failed,
                Some(Reason::CrashLoop),
                Some(TurnStatus::Failed),
            ),
            SupervisorState::Storage => (
                SessionState::Failed,
                Some(Reason::Storage),
                Some(TurnStatus::Failed),
            ),
        };
        let record = Record::State(StateRecord {
            at: now(),
            reason,
            status,
            wake,
            ..StateRecord::next(summary, state)
        });
        self.w.write(&record)?;
        Ok(true)
    }
}
