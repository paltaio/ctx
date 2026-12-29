//! Sessions on disk: transcripts, the session index, locks, crash repair,
//! credentials, attachments and the store size cap.
//!
//! Every session lives in `sessions/<sid>/` under the state directory. The
//! process holding a session's `lock` is the only writer of its files. A
//! worker writes through [`WorkerSession`] and holds the lock for its life;
//! the supervisor writes through [`SupervisorSession`], which only a held
//! [`SupervisorLock`] can open, for one write at a time and only the
//! records the supervisor owns. Readers ([`read_history`] and
//! [`SupervisorLock::scan`]) take no session lock and see complete lines
//! only.

mod credentials;
mod evict;
mod index;
mod lock;
mod record;
mod segment;
mod session;
mod summary;
#[cfg(test)]
mod tests;

use std::fmt;
use std::fs::{self, DirBuilder, File};
use std::io;
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::protocol::{ErrorCode, ErrorReason, WireError};

pub use crate::prompt::context_item;
pub use credentials::{CredId, Credentials};
pub(crate) use evict::available;
pub use evict::{Activity, Eviction, RemovedArchive, SpillCaps, StoreCap, store_cap};
pub use index::{IndexEntry, Scan, Unreadable};
pub use lock::{SupervisorLock, SupervisorMode};
pub use record::{
    AssistantRecord, Clear, CompactionRecord, ConfigRecord, Header, InlineRef, Item, ListenerState,
    Meta, Native, NeutralPart, PendingStepNote, ProviderRef, Queued, Record, Recovery,
    RecoveryKind, StateRecord, StoredPart, StoredSystem, StoredSystemMode, Told, ToolResultRecord,
    Totals, UserRecord,
};
pub(crate) use record::{Fingerprint, Instruction, MAX_SKILLS, Source, Visibility};
pub use segment::{
    Fold, HistoryInfo, TurnBody, TurnEnd, TurnEnds, Unordered, read_history, read_last_text,
    read_turn_body, read_turn_ends,
};
pub use session::{
    Attachment, ClientInput, Created, InputPart, Loaded, NewCompaction, NewProvider, NewSession,
    QueuedAt, QueuedInput, Rewritten, SupervisorSession, SupervisorState, TailRecord,
    WorkerSession,
};
pub use summary::{BindingRef, PendingInput, Summary};

/// Text of the result recorded for a tool call that had started when its
/// worker died.
pub const INTERRUPTED_CALL: &str = "[interrupted: the agent process restarted before this call \
                                    finished; it may have partly run. Check its effects before \
                                    retrying.]";

pub const NOT_STARTED_CALL: &str =
    "[not started: the agent process restarted before this call began.]";

pub(crate) fn test_crash_after(boundary: &str) {
    if cfg!(debug_assertions)
        && std::env::var("CTX_AGENT_TEST_CRASH_AFTER").as_deref() == Ok(boundary)
    {
        crate::log::debug(format_args!("test crash after {boundary}"));
        let _ = nix::sys::signal::raise(nix::sys::signal::Signal::SIGKILL);
    }
}

const SESSIONS: &str = "sessions";
const TRANSCRIPT: &str = "transcript.jsonl";
const TRANSCRIPT_TMP: &str = "transcript.jsonl.tmp";
const CREDENTIALS: &str = "credentials.json";
const CREDENTIALS_TMP: &str = "credentials.json.tmp";
const LOCK: &str = "lock";
const FILES: &str = "files";
const SPILL: &str = "spill";
/// Suffix of a session directory renamed for removal.
const DELETING: &str = ".del";

/// The state directory and the paths inside it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateDir {
    root: PathBuf,
}

impl StateDir {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn path(&self) -> &Path {
        &self.root
    }

    pub fn supervisor_lock(&self) -> PathBuf {
        self.root.join("supervisor.lock")
    }

    pub fn sessions(&self) -> PathBuf {
        self.root.join(SESSIONS)
    }

    /// The directory of a session. Ids that are not session ids name no
    /// directory.
    pub fn session(&self, sid: &str) -> Result<PathBuf, StoreError> {
        if is_session_id(sid) {
            Ok(self.sessions().join(sid))
        } else {
            Err(not_found(sid).into())
        }
    }

    /// The bytes of every regular file under the session's directory.
    pub fn session_size(&self, sid: &str) -> Result<u64, StoreError> {
        let dir = self.session(sid)?;
        evict::tree_size(&dir).map_err(io_error(&dir))
    }

    /// A session's inline providers; `None` when it has none.
    pub fn credentials(&self, sid: &str) -> Result<Option<Credentials>, StoreError> {
        credentials::read(&self.session(sid)?)
    }

    /// Whether another open file description holds the session's lock.
    pub fn is_locked(&self, sid: &str) -> Result<bool, StoreError> {
        match lock::SessionLock::try_acquire(self, sid) {
            Ok(_) => Ok(false),
            Err(e) if matches!(*e, StoreErrorKind::OwnedElsewhere { .. }) => Ok(true),
            Err(err) => Err(err),
        }
    }

    fn create_dirs(&self) -> Result<(), StoreError> {
        let sessions = self.sessions();
        DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&sessions)
            .map_err(io_error(&sessions))
    }
}

/// `s`, 12 lowercase hex digits of the Unix time in milliseconds, then 8
/// random lowercase hex digits.
pub fn is_session_id(s: &str) -> bool {
    s.len() == 21
        && s.starts_with('s')
        && s.bytes()
            .skip(1)
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn new_session_id() -> Result<String, StoreError> {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));
    let mut random = [0u8; 4];
    getrandom::fill(&mut random).map_err(StoreErrorKind::Random)?;
    Ok(format!(
        "s{:012x}{:08x}",
        millis & 0xffff_ffff_ffff,
        u32::from_be_bytes(random)
    ))
}

/// The current time as RFC 3339 UTC with milliseconds.
pub(crate) fn now() -> String {
    rfc3339(SystemTime::now())
}

/// `time` as RFC 3339 UTC with milliseconds.
pub(crate) fn rfc3339(time: SystemTime) -> String {
    let since = time.duration_since(UNIX_EPOCH).unwrap_or_default();
    let secs = since.as_secs();
    let (year, month, day) = civil_from_days(secs / 86_400);
    let of_day = secs % 86_400;
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{:03}Z",
        of_day / 3600,
        of_day % 3600 / 60,
        of_day % 60,
        since.subsec_millis()
    )
}

/// Year, month and day of a count of days since 1970-01-01, by Howard
/// Hinnant's `civil_from_days`.
fn civil_from_days(days: u64) -> (u64, u64, u64) {
    let z = days + 719_468;
    let era = z / 146_097;
    let doe = z % 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + u64::from(month <= 2);
    (year, month, day)
}

/// Syncs a directory so renames and new entries in it survive a power cut.
fn sync_dir(dir: &Path) -> Result<(), StoreError> {
    File::open(dir)
        .and_then(|d| d.sync_all())
        .map_err(io_error(dir))
}

/// Removes a file, treating an absent one as removed.
fn remove_if_present(path: &Path) -> Result<(), StoreError> {
    match fs::remove_file(path) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => Err(io_error(path)(e)),
        _ => Ok(()),
    }
}

/// Removes a directory tree, treating an absent one as removed.
fn remove_dir_if_present(path: &Path) -> Result<(), StoreError> {
    match fs::remove_dir_all(path) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => Err(io_error(path)(e)),
        _ => Ok(()),
    }
}

/// Where a record's line is in a segment: the offset of its first byte and
/// its length without the `\n`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Line {
    at: u64,
    len: usize,
}

impl Line {
    fn new(at: u64, len: usize) -> Self {
        Self { at, len }
    }
}

/// A complete transcript line that is not a record this build reads. It is
/// skipped; the caller logs it as a warning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkippedLine {
    pub session: String,
    pub file: PathBuf,
    pub at: LineAt,
}

/// Where a skipped line is in its file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LineAt {
    /// 1-based, from a read that numbers every line.
    Number(u64),
    /// The byte offset where the line starts, from a read that seeks.
    Offset(u64),
}

impl fmt::Display for SkippedLine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (session, file) = (&self.session, self.file.display());
        match self.at {
            LineAt::Number(n) => write!(
                f,
                "session {session}: skipped line {n} of {file}: not a transcript record"
            ),
            LineAt::Offset(at) => write!(
                f,
                "session {session}: skipped the line at byte {at} of {file}: not a transcript \
                 record"
            ),
        }
    }
}

/// Why a store operation failed, boxed so results stay small.
pub type StoreError = Box<StoreErrorKind>;

#[derive(Debug)]
pub enum StoreErrorKind {
    /// No session directory with that id, or the id is malformed.
    NotFound {
        session: String,
    },
    /// Another open file description holds the session lock.
    OwnedElsewhere {
        session: String,
    },
    /// The active segment has no complete header line or no context item,
    /// or the session directory was removed while its lock was awaited.
    Incomplete {
        session: String,
    },
    /// The session's last state is `killed`.
    Ended {
        session: String,
    },
    /// An earlier write on this handle failed; it writes nothing more.
    Stopped,
    /// `supervisor.lock` is held in a mode that excludes this one.
    StateDirLocked {
        path: PathBuf,
        wanted: SupervisorMode,
    },
    /// An attachment name that is empty or holds `/` or NUL. A long name is
    /// cut to fit.
    BadFileName {
        name: String,
    },
    Io {
        path: PathBuf,
        source: io::Error,
    },
    Encode(serde_json::Error),
    Random(getrandom::Error),
}

/// Makes the error of a failed operation on `path`.
fn io_error(path: &Path) -> impl Fn(io::Error) -> StoreError + Copy + '_ {
    move |source| {
        let path = path.to_owned();
        StoreErrorKind::Io { path, source }.into()
    }
}

fn not_found(sid: &str) -> StoreErrorKind {
    let session = sid.to_owned();
    StoreErrorKind::NotFound { session }
}

fn incomplete(sid: &str) -> StoreErrorKind {
    let session = sid.to_owned();
    StoreErrorKind::Incomplete { session }
}

impl fmt::Display for StoreErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound { session } => write!(f, "no session {session}"),
            Self::OwnedElsewhere { session } => {
                write!(f, "session {session} is locked by another process")
            }
            Self::Incomplete { session } => {
                write!(f, "session {session} has no header or no context item")
            }
            Self::Ended { session } => write!(f, "session {session} has ended"),
            Self::Stopped => f.write_str("an earlier write failed; this session writes no more"),
            Self::StateDirLocked {
                path,
                wanted: SupervisorMode::Serve,
            } => write!(
                f,
                "{} is locked: another ctx-agent process is using this state directory",
                path.display()
            ),
            Self::StateDirLocked {
                path,
                wanted: SupervisorMode::Stdio,
            } => write!(
                f,
                "{} is locked: a serve process owns this state directory",
                path.display()
            ),
            Self::BadFileName { name } => write!(f, "{name:?} is not a usable file name"),
            Self::Io { path, source } => write!(f, "{}: {source}", path.display()),
            Self::Encode(e) => write!(f, "cannot encode a transcript record: {e}"),
            Self::Random(e) => write!(f, "cannot generate a session id: {e}"),
        }
    }
}

impl std::error::Error for StoreErrorKind {}

impl From<&StoreError> for WireError {
    fn from(e: &StoreError) -> Self {
        let (code, reason) = match **e {
            StoreErrorKind::OwnedElsewhere { .. } => {
                (ErrorCode::Conflict, Some(ErrorReason::OwnedElsewhere))
            }
            StoreErrorKind::NotFound { .. } | StoreErrorKind::Incomplete { .. } => {
                (ErrorCode::NotFound, None)
            }
            StoreErrorKind::Ended { .. } => (ErrorCode::Conflict, Some(ErrorReason::Ended)),
            StoreErrorKind::BadFileName { .. } => (ErrorCode::Invalid, None),
            _ => (ErrorCode::Internal, None),
        };
        Self::new(code, reason, e.to_string())
    }
}
