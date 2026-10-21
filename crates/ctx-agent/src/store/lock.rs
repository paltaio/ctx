//! `supervisor.lock` and the per-session `lock`: `flock` locks taken
//! without blocking, a session lock optionally retried a few times.

use std::fs::{File, OpenOptions, TryLockError};
use std::io;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::thread;
use std::time::Duration;

use super::{LOCK, StateDir, StoreError};

/// Opens a lock file, creating it with mode 0600 when absent.
fn open_lock(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .open(path)
}

/// How a supervisor holds `supervisor.lock`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SupervisorMode {
    /// Exclusive: no other supervisor shares the state directory.
    Serve,
    /// Shared with other `stdio` supervisors, never with `serve`.
    Stdio,
}

/// A held `supervisor.lock`. Only a holder opens sessions for the
/// supervisor's writes, scans the index, deletes and evicts.
#[derive(Debug)]
pub struct SupervisorLock {
    _file: File,
    mode: SupervisorMode,
    state: StateDir,
}

impl SupervisorLock {
    /// Creates the state directory and `sessions/` with mode 0700 when
    /// absent, then takes the lock without waiting.
    pub fn acquire(state: StateDir, mode: SupervisorMode) -> Result<Self, StoreError> {
        state.create_dirs()?;
        let path = state.supervisor_lock();
        let file = open_lock(&path).map_err(|source| StoreError::io(&path, source))?;
        let locked = match mode {
            SupervisorMode::Serve => file.try_lock(),
            SupervisorMode::Stdio => file.try_lock_shared(),
        };
        match locked {
            Ok(()) => Ok(Self {
                _file: file,
                mode,
                state,
            }),
            Err(TryLockError::WouldBlock) => Err(StoreError::StateDirLocked { path, wanted: mode }),
            Err(TryLockError::Error(source)) => Err(StoreError::io(&path, source)),
        }
    }

    pub fn mode(&self) -> SupervisorMode {
        self.mode
    }

    pub fn state(&self) -> &StateDir {
        &self.state
    }
}

/// A held session `lock`; dropping it releases the lock.
#[derive(Debug)]
pub(super) struct SessionLock {
    _file: File,
}

impl SessionLock {
    /// Takes the session's lock without waiting. A missing session
    /// directory is [`StoreError::NotFound`]; a held lock is
    /// [`StoreError::OwnedElsewhere`].
    pub(super) fn try_acquire(state: &StateDir, sid: &str) -> Result<Self, StoreError> {
        Self::take(state, sid, 0)
    }

    /// As [`Self::try_acquire`], retrying a held lock 5 times 10 ms apart
    /// on the same open file.
    pub(super) fn acquire(state: &StateDir, sid: &str) -> Result<Self, StoreError> {
        Self::take(state, sid, 5)
    }

    fn take(state: &StateDir, sid: &str, mut retries: u32) -> Result<Self, StoreError> {
        let path = state.session(sid)?.join(LOCK);
        let file = match open_lock(&path) {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                return Err(StoreError::NotFound {
                    session: sid.to_owned(),
                });
            }
            Err(e) => return Err(StoreError::io(&path, e)),
        };
        loop {
            match file.try_lock() {
                Ok(()) => return Ok(Self { _file: file }),
                Err(TryLockError::WouldBlock) if retries > 0 => {
                    retries -= 1;
                    thread::sleep(Duration::from_millis(10));
                }
                Err(TryLockError::WouldBlock) => {
                    return Err(StoreError::OwnedElsewhere {
                        session: sid.to_owned(),
                    });
                }
                Err(TryLockError::Error(source)) => return Err(StoreError::io(&path, source)),
            }
        }
    }
}
