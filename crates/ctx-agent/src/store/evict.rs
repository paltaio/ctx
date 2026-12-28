//! Store size: the cap, measurement, eviction, deletes and spill caps.

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use nix::sys::statfs::{TMPFS_MAGIC, statfs};
use nix::sys::statvfs::{Statvfs, statvfs};

use super::index::IndexEntry;
use super::lock::{SessionLock, SupervisorLock};
use super::record::Header;
use super::segment::{self, archives};
use super::summary::Summary;
use super::{
    DELETING, FILES, SPILL, StateDir, StoreError, StoreErrorKind, io_error, is_session_id,
    not_found, remove_dir_if_present, remove_if_present,
};

const MIB: u64 = 1 << 20;

/// The bytes of every regular file under `dir`, recursively. Entries that
/// vanish during the walk count as empty.
pub(super) fn tree_size(dir: &Path) -> io::Result<u64> {
    let mut total = 0;
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(0),
        Err(e) => return Err(e),
    };
    for entry in entries {
        let entry = entry?;
        let meta = match entry.metadata() {
            Ok(meta) => meta,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e),
        };
        if meta.is_dir() {
            total += tree_size(&entry.path())?;
        } else if meta.is_file() {
            total += meta.len();
        }
    }
    Ok(total)
}

/// The store cap and the filesystem facts it came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StoreCap {
    pub max_store_bytes: u64,
    /// The state directory is on tmpfs: sessions do not survive a reboot.
    pub tmpfs: bool,
}

/// `configured`, else the lower of 32 MiB and half the bytes available to
/// unprivileged users on the state directory's filesystem, at most 8 MiB
/// on tmpfs.
pub fn store_cap(state: &StateDir, configured: Option<u64>) -> Result<StoreCap, StoreError> {
    let path = state.path();
    let errno = |e: nix::Error| io_error(path)(e.into());
    let tmpfs = statfs(path).map_err(errno)?.filesystem_type() == TMPFS_MAGIC;
    let max_store_bytes = if let Some(bytes) = configured {
        bytes
    } else {
        let vfs = statvfs(path).map_err(errno)?;
        super::test_crash_after("store_statvfs");
        let cap = (32 * MIB).min(available(&vfs) / 2);
        if tmpfs { cap.min(8 * MIB) } else { cap }
    };
    Ok(StoreCap {
        max_store_bytes,
        tmpfs,
    })
}

/// The bytes of a filesystem available to unprivileged users.
pub(crate) fn available(vfs: &Statvfs) -> u64 {
    // The field types differ by target.
    fn widen<T: TryInto<u64>>(value: T) -> u64 {
        value.try_into().unwrap_or(u64::MAX)
    }
    widen(vfs.blocks_available()).saturating_mul(widen(vfs.fragment_size()))
}

/// Shell output spill limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpillCaps {
    /// The lower of 16 MiB and a quarter of the store cap.
    pub per_session: u64,
    /// The lower of 8 MiB and the per-session cap.
    pub per_file: u64,
}

impl SpillCaps {
    pub fn new(max_store_bytes: u64) -> Self {
        let per_session = (16 * MIB).min(max_store_bytes / 4);
        Self {
            per_session,
            per_file: (8 * MIB).min(per_session),
        }
    }
}

/// What the supervisor knows about a session that its files do not say.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Activity {
    /// A worker process runs for it.
    pub worker: bool,
    /// It waits in the run queue.
    pub scheduled: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemovedArchive {
    pub session: String,
    pub segment: u64,
    /// The archive's bytes and those of the attachment and spill files
    /// removed with it.
    pub bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Eviction {
    pub archives: Vec<RemovedArchive>,
    /// Removed root trees, each listed descendants first.
    pub trees: Vec<Vec<String>>,
    /// The store size after eviction.
    pub store_bytes: u64,
    pub cap: u64,
}

impl Eviction {
    /// Nothing more qualified and the store is still over the cap.
    pub fn over_cap(&self) -> bool {
        self.store_bytes > self.cap
    }
}

struct Archive {
    segment: u64,
    path: PathBuf,
    mtime: SystemTime,
    bytes: u64,
}

struct ArchiveQueue<'a> {
    session: &'a str,
    archives: VecDeque<Archive>,
}

/// The header of every session directory whose active segment has one.
fn headers(state: &StateDir) -> Result<Vec<(String, Header)>, StoreError> {
    let sessions = state.sessions();
    let io = io_error(&sessions);
    let mut found = Vec::new();
    for entry in fs::read_dir(&sessions).map_err(io)? {
        let entry = entry.map_err(io)?;
        let Some(sid) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if is_session_id(&sid)
            && entry.file_type().map_err(io)?.is_dir()
            && let Some(header) = segment::active_header(&entry.path())?
        {
            found.push((sid, header));
        }
    }
    Ok(found)
}

/// Removes every file under `files/` and `spill/` of the session in `dir`
/// that no record of a segment still on disk references, and returns the
/// bytes freed.
fn remove_unreferenced(dir: &Path) -> Result<u64, StoreError> {
    let referenced = segment::referenced_files(dir)?;
    let mut freed = 0;
    for sub in [FILES, SPILL] {
        let path = dir.join(sub);
        let entries = match fs::read_dir(&path) {
            Ok(entries) => entries,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(io_error(&path)(e)),
        };
        for entry in entries {
            let entry = entry.map_err(io_error(&path))?;
            let Some(name) = entry.file_name().to_str().map(|n| format!("{sub}/{n}")) else {
                continue;
            };
            let file = entry.path();
            let meta = match fs::symlink_metadata(&file) {
                Ok(meta) => meta,
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                Err(e) => return Err(io_error(&file)(e)),
            };
            if meta.is_file() && !referenced.contains(&name) {
                remove_if_present(&file)?;
                freed += meta.len();
            }
        }
    }
    Ok(freed)
}

/// Session ids, the deepest first.
fn deepest_first<'a>(members: impl Iterator<Item = &'a (String, Header)>) -> Vec<String> {
    let mut members: Vec<_> = members.collect();
    members.sort_by_key(|(_, header)| Reverse(header.depth));
    members.into_iter().map(|(sid, _)| sid.clone()).collect()
}

/// Locks held on the sessions `sids` lists.
struct Locked {
    sids: Vec<String>,
    _locks: Vec<SessionLock>,
}

/// Every lock of `sids` taken without waiting, or the first session whose
/// lock is held. Sessions whose directory is gone are left out.
fn lock_all(state: &StateDir, sids: Vec<String>) -> Result<Result<Locked, String>, StoreError> {
    let mut held = Vec::with_capacity(sids.len());
    let mut locks = Vec::with_capacity(sids.len());
    for sid in sids {
        match SessionLock::try_acquire(state, &sid) {
            Ok(lock) => {
                held.push(sid);
                locks.push(lock);
            }
            Err(e) => match *e {
                StoreErrorKind::NotFound { .. } => {}
                StoreErrorKind::OwnedElsewhere { session } => return Ok(Err(session)),
                other => return Err(other.into()),
            },
        }
    }
    Ok(Ok(Locked {
        sids: held,
        _locks: locks,
    }))
}

/// Renames each session directory to `<sid>.del`, then removes it.
fn remove_dirs(state: &StateDir, sids: &[String]) -> Result<(), StoreError> {
    for sid in sids {
        let dir = state.session(sid)?;
        let doomed = state.sessions().join(format!("{sid}{DELETING}"));
        match fs::rename(&dir, &doomed) {
            Ok(()) => remove_dir_if_present(&doomed)?,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(io_error(&dir)(e)),
        }
    }
    Ok(())
}

/// Whether no session of `sids` has a pending input or a turn in
/// progress, as its active segment says now. A session `rows` holds is
/// read on from where its row's read stopped.
fn settled(
    state: &StateDir,
    sids: &[String],
    rows: &HashMap<&str, &Summary>,
) -> Result<bool, StoreError> {
    for sid in sids {
        let row = rows.get(sid.as_str()).copied();
        if let Some(fold) = segment::scan_active(&state.session(sid)?, sid, row)?.folded()
            && (!fold.summary.pending().is_empty() || fold.summary.state().in_turn())
        {
            return Ok(false);
        }
    }
    Ok(true)
}

impl SupervisorLock {
    /// Every session whose `parent` chain reaches `sid`, as the headers on
    /// disk say now, other than those in `unreadable`, the deepest first.
    pub fn descendants(
        &self,
        sid: &str,
        unreadable: &HashMap<String, u64>,
    ) -> Result<Vec<String>, StoreError> {
        let headers = headers(self.state())?;
        let parents: HashMap<&str, Option<&str>> = headers
            .iter()
            .map(|(s, h)| (s.as_str(), h.parent.as_deref()))
            .collect();
        let reaches = |member: &str| {
            let mut at = parents.get(member).copied().flatten();
            for _ in 0..parents.len() {
                match at {
                    Some(parent) if parent == sid => return true,
                    Some(parent) => at = parents.get(parent).copied().flatten(),
                    None => return false,
                }
            }
            false
        };
        Ok(deepest_first(headers.iter().filter(|(s, _)| {
            s != sid && !unreadable.contains_key(s) && reaches(s)
        })))
    }

    /// Removes a session and every session whose `parent` chain reaches
    /// it, as their headers on disk say, under every one of their locks
    /// taken without waiting. Sessions in `unreadable` are left untouched.
    /// `before_remove` runs once all locks are held. Returns the removed
    /// sessions, descendants first. A held lock fails with
    /// [`StoreErrorKind::OwnedElsewhere`] and removes nothing.
    pub fn delete_session(
        &self,
        sid: &str,
        unreadable: &HashMap<String, u64>,
        before_remove: impl FnOnce(&[String]),
    ) -> Result<Vec<String>, StoreError> {
        if !segment::exists(&self.state().session(sid)?)? {
            return Err(not_found(sid).into());
        }
        let mut sids = self.descendants(sid, unreadable)?;
        sids.push(sid.to_owned());
        let locked = lock_all(self.state(), sids)?
            .map_err(|session| StoreErrorKind::OwnedElsewhere { session })?;
        if locked.sids.last().is_none_or(|last| last != sid) {
            return Err(not_found(sid).into());
        }
        before_remove(&locked.sids);
        remove_dirs(self.state(), &locked.sids)?;
        Ok(locked.sids)
    }

    /// Brings the store to `cap` or under. First archived segments of
    /// sessions without a worker: per session the lowest number first,
    /// across sessions the oldest mtime first, each with the attachment and
    /// spill files no remaining segment references. Then whole root trees,
    /// the roots of `entries` whose latest `updated` is oldest first. A
    /// tree's members are the sessions whose header on disk names its root.
    /// A tree is skipped when a member is in `unreadable`, has a worker or
    /// waits in the run queue, when a member's lock is held, or when, under
    /// the locks, a member's active segment has a pending input or is
    /// `running` or `waiting_input`. A held session lock skips that
    /// session's archives. `before_remove` runs for each tree once its
    /// locks are held. `unreadable` holds the bytes of each session
    /// directory outside `entries` whose first lines cannot be read; they
    /// count in the store size.
    pub fn evict(
        &self,
        entries: &[IndexEntry],
        unreadable: &HashMap<String, u64>,
        cap: u64,
        activity: impl Fn(&str) -> Activity,
        mut before_remove: impl FnMut(&[String]),
    ) -> Result<Eviction, StoreError> {
        let mut sizes: HashMap<&str, u64> = entries.iter().map(|e| (e.session(), e.size)).collect();
        let mut eviction = Eviction {
            store_bytes: sizes.values().sum::<u64>() + unreadable.values().sum::<u64>(),
            cap,
            ..Eviction::default()
        };
        if !eviction.over_cap() {
            return Ok(eviction);
        }
        self.evict_archives(entries, &activity, &mut sizes, &mut eviction)?;
        if eviction.over_cap() {
            self.evict_trees(
                entries,
                unreadable,
                &activity,
                &mut sizes,
                &mut eviction,
                &mut before_remove,
            )?;
        }
        Ok(eviction)
    }

    fn evict_archives<'a>(
        &self,
        entries: &'a [IndexEntry],
        activity: &impl Fn(&str) -> Activity,
        sizes: &mut HashMap<&'a str, u64>,
        eviction: &mut Eviction,
    ) -> Result<(), StoreError> {
        let mut queues = Vec::new();
        for entry in entries.iter().filter(|e| !activity(e.session()).worker) {
            let dir = self.state().session(entry.session())?;
            let mut queue = VecDeque::new();
            for (segment, path) in archives(&dir).map_err(io_error(&dir))? {
                match fs::symlink_metadata(&path) {
                    Ok(meta) => {
                        let mtime = meta.modified().map_err(io_error(&path))?;
                        queue.push_back(Archive {
                            segment,
                            path,
                            mtime,
                            bytes: meta.len(),
                        });
                    }
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(e) => return Err(io_error(&path)(e)),
                }
            }
            if !queue.is_empty() {
                queues.push(ArchiveQueue {
                    session: entry.session(),
                    archives: queue,
                });
            }
        }
        while eviction.over_cap() {
            let Some(queue) = queues
                .iter_mut()
                .filter(|q| !q.archives.is_empty())
                .min_by_key(|q| q.archives.front().map(|a| a.mtime))
            else {
                break;
            };
            let _lock = match SessionLock::try_acquire(self.state(), queue.session) {
                Ok(lock) => lock,
                Err(e)
                    if matches!(
                        *e,
                        StoreErrorKind::OwnedElsewhere { .. } | StoreErrorKind::NotFound { .. }
                    ) =>
                {
                    queue.archives.clear();
                    continue;
                }
                Err(err) => return Err(err),
            };
            let Archive {
                segment,
                path,
                bytes,
                ..
            } = queue.archives.pop_front().expect("queue is non-empty");
            remove_if_present(&path)?;
            let dir = self.state().session(queue.session)?;
            let bytes = bytes.saturating_add(remove_unreferenced(&dir)?);
            eviction.store_bytes = eviction.store_bytes.saturating_sub(bytes);
            if let Some(size) = sizes.get_mut(queue.session) {
                *size = size.saturating_sub(bytes);
            }
            eviction.archives.push(RemovedArchive {
                session: queue.session.to_owned(),
                segment,
                bytes,
            });
        }
        Ok(())
    }

    fn evict_trees(
        &self,
        entries: &[IndexEntry],
        unreadable: &HashMap<String, u64>,
        activity: &impl Fn(&str) -> Activity,
        sizes: &mut HashMap<&str, u64>,
        eviction: &mut Eviction,
        before_remove: &mut impl FnMut(&[String]),
    ) -> Result<(), StoreError> {
        let mut newest: BTreeMap<&str, &str> = BTreeMap::new();
        for entry in entries {
            let updated = newest
                .entry(entry.summary.header().root.as_str())
                .or_default();
            *updated = (*updated).max(entry.summary.updated());
        }
        let rows: HashMap<&str, &Summary> = entries
            .iter()
            .map(|entry| (entry.session(), &entry.summary))
            .collect();
        let mut roots: Vec<(&str, &str)> = newest.into_iter().collect();
        roots.sort_by_key(|&(_, updated)| updated);
        for (root, _) in roots {
            if !eviction.over_cap() {
                break;
            }
            let headers = headers(self.state())?;
            let members = deepest_first(headers.iter().filter(|(_, h)| h.root == root));
            if members.iter().any(|sid| {
                let a = activity(sid);
                unreadable.contains_key(sid) || a.worker || a.scheduled
            }) {
                continue;
            }
            let Ok(locked) = lock_all(self.state(), members)? else {
                continue;
            };
            if !settled(self.state(), &locked.sids, &rows)? {
                continue;
            }
            before_remove(&locked.sids);
            remove_dirs(self.state(), &locked.sids)?;
            let freed: u64 = locked
                .sids
                .iter()
                .filter_map(|s| sizes.remove(s.as_str()))
                .sum();
            eviction.store_bytes = eviction.store_bytes.saturating_sub(freed);
            eviction.trees.push(locked.sids);
        }
        Ok(())
    }
}
