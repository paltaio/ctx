//! Process checks through `/proc`: whether processes a test learned about
//! still run, on the host or in a container, and how many descriptors,
//! threads and tasks are open.

use std::fs;
use std::ops::Deref;
use std::path::Path;
use std::time::Duration;

use nix::sys::signal::{Signal, kill};
use nix::unistd::Pid;
use tokio::runtime::Handle;
use tokio::time::{Instant, sleep};

/// How long a check waits for the state it asserts.
const WAIT: Duration = Duration::from_secs(10);
/// Tokio ends an idle blocking thread only after ten seconds.
const BASELINE_WAIT: Duration = Duration::from_secs(30);
const POLL: Duration = Duration::from_millis(5);

/// One process, told apart by its start time from a later one under the
/// same pid.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Process {
    /// The pid on the host.
    pub(crate) pid: i32,
    pub(crate) start: u64,
}

impl Process {
    /// The process running under the pid. A zombie has ended, so it
    /// counts as gone.
    pub(crate) fn find(pid: i32) -> Option<Self> {
        let line = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
        // The command name before the last parenthesis can hold spaces.
        // The state is the first field after it, the start time the 20th.
        let (_, fields) = line.rsplit_once(')')?;
        let mut fields = fields.split_whitespace();
        if matches!(fields.next()?, "Z" | "X") {
            return None;
        }
        let start = fields.nth(18)?.parse().ok()?;
        Some(Self { pid, start })
    }

    /// The process that has the pid inside a container, given the host
    /// pid of the container's first process.
    pub(crate) fn find_in_container(init: i32, pid: i32) -> Option<Self> {
        // The namespace link of a container process is unreadable without
        // privileges when its group differs, so the cgroup, which Docker
        // creates per container, tells the containers apart.
        let cgroup = |pid: i32| fs::read_to_string(format!("/proc/{pid}/cgroup")).ok();
        let container = cgroup(init)?;
        let level = namespace_pids(init)?.len().checked_sub(1)?;
        fs::read_dir("/proc")
            .ok()?
            .filter_map(|entry| entry.ok()?.file_name().to_str()?.parse().ok())
            .find(|host: &i32| {
                namespace_pids(*host).is_some_and(|pids| pids.get(level) == Some(&pid))
                    && cgroup(*host).as_ref() == Some(&container)
            })
            .and_then(Self::find)
    }

    pub(crate) fn alive(&self) -> bool {
        Self::find(self.pid).as_ref() == Some(self)
    }
}

/// The pids a process has, from the host's namespace inwards.
fn namespace_pids(pid: i32) -> Option<Vec<i32>> {
    fs::read_to_string(format!("/proc/{pid}/status"))
        .ok()?
        .lines()
        .find_map(|line| line.strip_prefix("NSpid:"))?
        .split_whitespace()
        .map(|pid| pid.parse().ok())
        .collect()
}

/// Processes read from a pid file. Dropping it kills those still running,
/// so a failed test leaves none behind.
#[derive(Debug)]
pub(crate) struct Listed(Vec<Process>);

impl Deref for Listed {
    type Target = [Process];

    fn deref(&self) -> &[Process] {
        &self.0
    }
}

impl Drop for Listed {
    fn drop(&mut self) {
        for process in self.0.iter().filter(|process| process.alive()) {
            let _ = kill(Pid::from_raw(process.pid), Signal::SIGKILL);
        }
    }
}

/// Waits until the file lists `count` pids, one per line, and returns
/// their processes, which must be running.
pub(crate) async fn listed(file: &Path, count: usize) -> Listed {
    listed_by(file, count, Process::find).await
}

/// [`listed`] for a file written inside a container, given the host pid
/// of the container's first process.
pub(crate) async fn listed_in_container(init: i32, file: &Path, count: usize) -> Listed {
    listed_by(file, count, |pid| Process::find_in_container(init, pid)).await
}

async fn listed_by(file: &Path, count: usize, find: impl Fn(i32) -> Option<Process>) -> Listed {
    let deadline = Instant::now() + WAIT;
    loop {
        let text = fs::read_to_string(file).unwrap_or_default();
        // A line without its newline can hold part of a pid.
        let pids: Vec<i32> = text
            .split_inclusive('\n')
            .filter_map(|line| line.strip_suffix('\n'))
            .map(|pid| pid.parse().expect("the file should list pids"))
            .collect();
        if pids.len() >= count || Instant::now() >= deadline {
            let found = Listed(pids.iter().filter_map(|pid| find(*pid)).collect());
            assert!(
                pids.len() >= count && found.len() == pids.len(),
                "{} lists {text:?}, wanted {count} running, found {found:?}",
                file.display()
            );
            return found;
        }
        sleep(POLL).await;
    }
}

/// Waits until none of the processes runs.
pub(crate) async fn assert_gone(processes: &[Process]) {
    let deadline = Instant::now() + WAIT;
    while processes.iter().any(Process::alive) {
        assert!(
            Instant::now() < deadline,
            "still running out of {processes:?}: {:?}",
            processes.iter().filter(|p| p.alive()).collect::<Vec<_>>()
        );
        sleep(POLL).await;
    }
}

/// Asserts that every one of the processes runs right now.
pub(crate) fn assert_alive(processes: &[Process]) {
    let gone: Vec<_> = processes.iter().filter(|p| !p.alive()).collect();
    assert!(gone.is_empty(), "no longer running: {gone:?}");
}

/// What a process holds open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Counts {
    pub(crate) fds: usize,
    pub(crate) threads: usize,
    /// Unfinished tokio tasks, known only for the calling runtime.
    pub(crate) tasks: usize,
}

impl Counts {
    /// The counts of another process, without tasks.
    pub(crate) fn of(pid: i32) -> Self {
        let entries = |dir: &str| {
            fs::read_dir(format!("/proc/{pid}/{dir}"))
                .expect("the process should be running")
                .count()
        };
        Self {
            fds: entries("fd"),
            threads: entries("task"),
            tasks: 0,
        }
    }

    /// The counts of this process and the current runtime. Descriptors and
    /// threads include those of tests running beside the caller.
    pub(crate) fn here() -> Self {
        Self {
            tasks: Handle::current().metrics().num_alive_tasks(),
            ..Self::of(std::process::id().cast_signed())
        }
    }

    pub(crate) fn within(self, baseline: Self) -> bool {
        self.fds <= baseline.fds && self.threads <= baseline.threads && self.tasks <= baseline.tasks
    }
}

/// Waits until the counts are no higher than the baseline.
pub(crate) async fn assert_back_to(baseline: Counts, read: impl Fn() -> Counts) {
    let deadline = Instant::now() + BASELINE_WAIT;
    loop {
        let now = read();
        if now.within(baseline) {
            return;
        }
        assert!(Instant::now() < deadline, "{now:?} is above {baseline:?}");
        sleep(POLL).await;
    }
}
