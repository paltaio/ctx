//! The index scan at supervisor start: one entry per session, read from
//! its active segment, removal of directories a delete left behind, and,
//! under `serve`, removal of session directories a crashed create left
//! without a header or context item.

use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use super::evict::tree_size;
use super::lock::{SessionLock, SupervisorLock, SupervisorMode};
use super::segment::{self, Active, Fold};
use super::summary::Summary;
use super::{
    DELETING, SkippedLine, StoreError, StoreErrorKind, io_error, is_session_id,
    remove_dir_if_present,
};

/// A session as the index keeps it.
#[derive(Debug, Clone, PartialEq)]
pub struct IndexEntry {
    pub summary: Summary,
    /// Bytes of every regular file in the session directory.
    pub size: u64,
}

impl IndexEntry {
    pub fn session(&self) -> &str {
        self.summary.session()
    }
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Scan {
    pub entries: Vec<IndexEntry>,
    /// Lines to log as warnings.
    pub skipped: Vec<SkippedLine>,
    /// Incomplete session directories the scan removed; only under
    /// `serve`.
    pub removed: Vec<String>,
    /// Incomplete session directories whose lock another process holds;
    /// left out of the index. Only under `serve`.
    pub locked: Vec<String>,
    /// Session directories whose first lines cannot be read; left out of
    /// the index untouched.
    pub unreadable: Vec<Unreadable>,
}

impl Scan {
    /// The bytes of each session directory left out as unreadable.
    pub fn unreadable_sizes(&self) -> HashMap<String, u64> {
        self.unreadable
            .iter()
            .map(|u| (u.session.clone(), u.size))
            .collect()
    }
}

/// A session directory whose active segment starts with two or more
/// complete lines that fold into no row: a damaged file, or a header this
/// build cannot read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unreadable {
    pub session: String,
    pub file: PathBuf,
    /// Bytes of every regular file in the session directory.
    pub size: u64,
}

impl fmt::Display for Unreadable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "session {}: the first lines of {} cannot be read; the session is left out of the \
             index and its {} bytes stay on disk",
            self.session,
            self.file.display(),
            self.size
        )
    }
}

impl SupervisorLock {
    /// Reads every session's active segment and removes every
    /// `<session id>.del` directory without taking a lock. A directory
    /// whose active segment is missing or incomplete is left out of the
    /// index. Under `serve` it is also repaired under its lock when the
    /// lock is free, and removed when it is still incomplete; under
    /// `stdio` it is left untouched. A segment that starts with two or
    /// more complete lines and folds into no row is left out of the index
    /// untouched under both.
    pub fn scan(&self) -> Result<Scan, StoreError> {
        let sessions = self.state().sessions();
        let io = io_error(&sessions);
        let mut scan = Scan::default();
        for entry in fs::read_dir(&sessions).map_err(io)? {
            let entry = entry.map_err(io)?;
            let name = entry.file_name();
            let Some(name) = name.to_str() else {
                continue;
            };
            let deleting = name.strip_suffix(DELETING).is_some_and(is_session_id);
            if !(deleting || is_session_id(name)) || !entry.file_type().map_err(io)?.is_dir() {
                continue;
            }
            let dir = entry.path();
            if deleting {
                remove_dir_if_present(&dir)?;
                continue;
            }
            let sid = name;
            let summary = match segment::scan_active(&dir, sid, None)? {
                Active::Folded(fold) => {
                    scan.skipped.extend(fold.skipped);
                    fold.summary
                }
                Active::Unreadable(file) => {
                    leave_unreadable(&mut scan, sid, &dir, file)?;
                    continue;
                }
                Active::Incomplete if self.mode() == SupervisorMode::Serve => {
                    match self.complete_or_remove(sid, &dir, &mut scan)? {
                        Some(summary) => summary,
                        None => continue,
                    }
                }
                Active::Incomplete => continue,
            };
            let repair = dir.join(segment::REPAIR_TMP);
            if segment::exists(&repair)? {
                match SessionLock::try_acquire(self.state(), sid) {
                    Ok(_lock) => {
                        if segment::exists(&dir.join(super::TRANSCRIPT))? {
                            super::remove_if_present(&repair)?;
                        }
                    }
                    Err(e) if matches!(*e, StoreErrorKind::OwnedElsewhere { .. }) => {}
                    Err(e) if matches!(*e, StoreErrorKind::NotFound { .. }) => continue,
                    Err(e) => return Err(e),
                }
            }
            let size = tree_size(&dir).map_err(io_error(&dir))?;
            scan.entries.push(IndexEntry { summary, size });
        }
        Ok(scan)
    }

    /// Reads one session's active segment the way the scan does, without a
    /// lock. With `row`, the summary of an earlier read, the read goes on
    /// from where that one stopped while the segment is the same one, and
    /// the lines it skips are those after that point. `None` when the
    /// session has no complete header and context item.
    pub fn read_summary(
        &self,
        sid: &str,
        row: Option<&Summary>,
    ) -> Result<Option<Fold>, StoreError> {
        let dir = self.state().session(sid)?;
        segment::scan_active(&dir, sid, row).map(Active::folded)
    }

    fn complete_or_remove(
        &self,
        sid: &str,
        dir: &Path,
        scan: &mut Scan,
    ) -> Result<Option<Summary>, StoreError> {
        let _lock = match SessionLock::try_acquire(self.state(), sid) {
            Ok(lock) => lock,
            Err(e) => {
                match *e {
                    StoreErrorKind::OwnedElsewhere { session } => scan.locked.push(session),
                    StoreErrorKind::NotFound { .. } => {}
                    other => return Err(other.into()),
                }
                return Ok(None);
            }
        };
        segment::repair(dir)?;
        match segment::scan_active(dir, sid, None)? {
            Active::Folded(fold) => {
                scan.skipped.extend(fold.skipped);
                return Ok(Some(fold.summary));
            }
            Active::Unreadable(file) => leave_unreadable(scan, sid, dir, file)?,
            Active::Incomplete => {
                remove_dir_if_present(dir)?;
                scan.removed.push(sid.to_owned());
            }
        }
        Ok(None)
    }
}

fn leave_unreadable(
    scan: &mut Scan,
    sid: &str,
    dir: &Path,
    file: PathBuf,
) -> Result<(), StoreError> {
    let size = tree_size(dir).map_err(io_error(dir))?;
    scan.unreadable.push(Unreadable {
        session: sid.to_owned(),
        file,
        size,
    });
    Ok(())
}
