//! A process and everything it started, found through the parent links in
//! `/proc` and signalled only while pid and start time still match.

use std::collections::{HashMap, HashSet};
use std::io::{Error, ErrorKind, Result};
use std::time::Duration;
use std::{fs, thread};

use nix::errno::Errno;
use nix::sys::signal::{Signal, kill};
use nix::unistd::Pid;
use tokio::task::spawn_blocking;
use tokio::time::{Instant, sleep};

/// The grace a process gets between SIGTERM and SIGKILL.
const TERM_GRACE: Duration = Duration::from_secs(2);

/// How long the processes may take to end by SIGKILL. Those that cannot
/// be killed are given up on after this.
const KILL_WAIT: Duration = Duration::from_secs(1);

/// How long the processes may take to stop before a SIGKILL is sent to
/// them regardless.
const STOP_WAIT: Duration = Duration::from_millis(500);

/// How often a signalled process is looked at while it ends.
const POLL: Duration = Duration::from_millis(50);

/// A pid with its start time, which tells the process apart from a later
/// one under the same pid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Process {
    pid: i32,
    start: u64,
}

/// What a `stat` file in `/proc` tells about a process or a thread.
struct Stat {
    stopped: bool,
    parent: i32,
    start: u64,
}

/// Reads a file of a process, or `None` when the process is gone. Any
/// other failure, like having no descriptor left, tells nothing about it.
fn read(path: &str) -> Result<Option<String>> {
    match fs::read(path) {
        Ok(bytes) => Ok(Some(String::from_utf8_lossy(&bytes).into_owned())),
        Err(e) if is_gone(&e) => Ok(None),
        Err(e) => Err(e),
    }
}

fn is_gone(error: &Error) -> bool {
    [Errno::ENOENT, Errno::ESRCH]
        .iter()
        .any(|gone| error.raw_os_error() == Some(*gone as i32))
}

/// Reads a `stat` file. A zombie has ended, so it counts as gone.
fn stat(path: &str) -> Result<Option<Stat>> {
    let Some(line) = read(path)? else {
        return Ok(None);
    };
    let parse = || {
        // The command name can hold spaces and parentheses too.
        let (_, fields) = line.rsplit_once(')')?;
        let mut fields = fields.split_whitespace();
        let state = fields.next()?;
        let stat = Stat {
            stopped: matches!(state, "T" | "t"),
            parent: fields.next()?.parse().ok()?,
            start: fields.nth(17)?.parse().ok()?,
        };
        Some((!matches!(state, "Z" | "X")).then_some(stat))
    };
    parse().ok_or_else(|| Error::new(ErrorKind::InvalidData, format!("cannot parse {path}")))
}

/// The process under a pid and its parent's pid.
fn process(pid: i32) -> Result<Option<(Process, i32)>> {
    let found = stat(&format!("/proc/{pid}/stat"))?;
    Ok(found.map(|Stat { parent, start, .. }| (Process { pid, start }, parent)))
}

/// One process and the descendants seen so far. A descendant stays in the
/// tree when its parent ends; one whose parent ended before it was seen
/// was never part of it. A session of its own changes neither.
#[derive(Debug, Clone)]
pub struct ProcessTree {
    /// The root, then the descendants, each after its parent.
    processes: Vec<Process>,
    /// What `/proc/<pid>/cgroup` has to read for a process to be
    /// signalled; `None` allows any.
    cgroup: Option<String>,
}

impl ProcessTree {
    /// A tree of the process that has the pid now, still without its
    /// descendants, or `None` when there is none or its
    /// `/proc/<pid>/cgroup` differs from `cgroup`.
    ///
    /// # Errors
    ///
    /// Returns an error when `/proc` does not tell.
    pub async fn find(pid: i32, cgroup: Option<String>) -> Result<Option<Self>> {
        spawn_blocking(move || {
            let Some((root, _)) = process(pid)? else {
                return Ok(None);
            };
            let tree = Self {
                processes: vec![root],
                cgroup,
            };
            Ok(tree.owns(root)?.then_some(tree))
        })
        .await?
    }

    /// Adds the descendants started since the last look.
    pub async fn refresh(&mut self) {
        self.blocking(Self::grow).await;
    }

    /// Ends the root by SIGTERM, or after a grace period by SIGKILL like
    /// the descendants.
    pub async fn stop(&mut self) {
        let deadline = Instant::now() + TERM_GRACE;
        let mut asked = false;
        loop {
            // Looks for new descendants every time: once the root has
            // ended, no parent link leads to them.
            let root = self
                .blocking(move |tree| {
                    tree.grow();
                    let root = tree.processes[0];
                    if asked {
                        tree.owns(root)
                    } else {
                        tree.signal(root, Signal::SIGTERM)
                    }
                })
                .await;
            asked |= root.is_ok();
            if !root.unwrap_or(true) || Instant::now() >= deadline {
                break;
            }
            sleep(POLL).await;
        }
        self.kill().await;
    }

    /// Ends what is left of the tree by SIGKILL.
    pub async fn kill(&mut self) {
        let mut deadline = None;
        loop {
            let left = self.blocking(Self::kill_once).await;
            if left == 0 {
                return;
            }
            if Instant::now() >= *deadline.get_or_insert_with(|| Instant::now() + KILL_WAIT) {
                let root = self.processes[0].pid;
                tracing::warn!(root, left, "processes outlived SIGKILL");
                return;
            }
            sleep(POLL).await;
        }
    }

    /// Runs a step off the async workers, since `/proc` holds every
    /// process of the machine. A caller that stops waiting keeps the
    /// tree as it was before the step.
    async fn blocking<T: Send + 'static>(
        &mut self,
        step: impl FnOnce(&mut Self) -> T + Send + 'static,
    ) -> T {
        let mut tree = self.clone();
        let stepped = spawn_blocking(move || {
            let result = step(&mut tree);
            (tree, result)
        })
        .await;
        match stepped.map_err(tokio::task::JoinError::try_into_panic) {
            Ok((tree, result)) => {
                *self = tree;
                result
            }
            Err(Ok(panic)) => std::panic::resume_unwind(panic),
            // The runtime is shutting down and drops the caller too.
            Err(Err(_)) => std::future::pending().await,
        }
    }

    /// Adds new descendants and returns whether every process could be
    /// looked at.
    fn grow(&mut self) -> bool {
        let Ok(entries) = fs::read_dir("/proc") else {
            return false;
        };
        let mut complete = true;
        let mut running = HashSet::new();
        let mut children: HashMap<i32, Vec<Process>> = HashMap::new();
        for entry in entries {
            let Ok(entry) = entry else {
                complete = false;
                continue;
            };
            let Some(pid) = entry
                .file_name()
                .to_str()
                .and_then(|name| name.parse().ok())
            else {
                continue;
            };
            match process(pid) {
                Ok(Some((process, parent))) => {
                    running.insert(process);
                    children.entry(parent).or_default().push(process);
                }
                Ok(None) => {}
                // `/proc` can hide the processes of other users, which
                // could not be signalled either.
                Err(e) if e.kind() == ErrorKind::PermissionDenied => {}
                Err(_) => complete = false,
            }
        }
        let mut known: HashSet<Process> = self.processes.iter().copied().collect();
        let mut next = 0;
        while let Some(parent) = self.processes.get(next) {
            next += 1;
            if running.contains(parent) {
                let found = children.remove(&parent.pid).unwrap_or_default();
                let new = found.into_iter().filter(|child| known.insert(*child));
                self.processes.extend(new);
            }
        }
        complete
    }

    /// Sends SIGKILL to every process and returns how many were still
    /// running, or may have been.
    fn kill_once(&mut self) -> usize {
        self.hold();
        // Children go first: when a parent ends, the kernel can wake its
        // stopped children by SIGHUP and SIGCONT, and they could start
        // more processes.
        let processes = self.processes.iter().rev();
        processes
            .filter(|process| self.signal(**process, Signal::SIGKILL).unwrap_or(true))
            .count()
    }

    /// Stops every process, so that none can start another one unseen. A
    /// fork that is under way when SIGSTOP arrives still completes, so the
    /// last look for new processes comes after all of them have stopped.
    fn hold(&mut self) {
        let deadline = std::time::Instant::now() + STOP_WAIT;
        let mut held = 0;
        loop {
            let complete = self.grow();
            let mut moving = self.processes[held..].to_vec();
            if complete && moving.is_empty() {
                return;
            }
            held = self.processes.len();
            loop {
                for process in &moving {
                    let _ = self.signal(*process, Signal::SIGSTOP);
                }
                thread::sleep(Duration::from_millis(1));
                moving.retain(|process| !self.is_still(*process).unwrap_or(false));
                if std::time::Instant::now() >= deadline {
                    self.grow();
                    return;
                }
                if moving.is_empty() {
                    break;
                }
            }
        }
    }

    /// Whether the process is gone or stopped with all of its threads.
    /// They stop one by one, and its own `stat` shows only the first.
    fn is_still(&self, process: Process) -> Result<bool> {
        if !self.owns(process)? {
            return Ok(true);
        }
        let threads = match fs::read_dir(format!("/proc/{}/task", process.pid)) {
            Err(e) if is_gone(&e) => return Ok(true),
            threads => threads?,
        };
        for thread in threads {
            let path = thread?.path().join("stat");
            if stat(&path.to_string_lossy())?.is_some_and(|thread| !thread.stopped) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Signals the process if it is still the one that was found, and
    /// returns whether it is. After an error nothing was sent.
    fn signal(&self, process: Process, signal: Signal) -> Result<bool> {
        let owned = self.owns(process)?;
        if owned {
            let _ = kill(Pid::from_raw(process.pid), signal);
        }
        Ok(owned)
    }

    fn owns(&self, expected: Process) -> Result<bool> {
        if let Some(cgroup) = &self.cgroup
            && read(&format!("/proc/{}/cgroup", expected.pid))?.as_ref() != Some(cgroup)
        {
            return Ok(false);
        }
        // The start time is read last: when it matches, the cgroup read
        // before it was this process's too.
        Ok(process(expected.pid)?.is_some_and(|(found, _)| found == expected))
    }
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::os::unix::process::CommandExt;
    use std::process::{Child, Command, Stdio};
    use std::sync::atomic::{AtomicU32, Ordering};

    use nix::unistd::getuid;
    use tokio::time::timeout;

    use super::*;

    /// Names the tree a process of a test belongs to. A process hands it
    /// down to all that it starts.
    const MARK: &str = "CTX_TEST_TREE";

    /// Set for a test that runs itself again in a process of its own.
    const AGAIN: &str = "CTX_TEST_AGAIN";

    /// A child of the test. Dropping it kills everything with its mark.
    struct Running {
        child: Child,
        mark: String,
    }

    impl Running {
        fn start(script: &str) -> Self {
            Self::start_with(script, None)
        }

        /// Runs the script with a command line of this binary as `"$0" "$@"`
        /// that repeats the test.
        fn start_with(script: &str, test: Option<&str>) -> Self {
            static NEXT: AtomicU32 = AtomicU32::new(0);
            let next = NEXT.fetch_add(1, Ordering::Relaxed);
            let mark = format!("{}-{next}", std::process::id());
            let mut command = Command::new("sh");
            command
                .args(["-c", script])
                .arg(std::env::current_exe().expect("the path should be known"))
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .env(MARK, &mark);
            if let Some(test) = test {
                command.env(AGAIN, "1").args([test, "--exact"]);
            }
            let child = command.spawn().expect("sh should start");
            Self { child, mark }
        }

        fn pid(&self) -> i32 {
            self.child.id().cast_signed()
        }

        /// The running processes that have the mark.
        fn marked(&self) -> Vec<i32> {
            let mark = format!("{MARK}={}\0", self.mark);
            fs::read_dir("/proc")
                .expect("/proc should list")
                .filter_map(|entry| entry.ok()?.file_name().to_str()?.parse().ok())
                .filter(|pid| {
                    let environ = fs::read(format!("/proc/{pid}/environ")).unwrap_or_default();
                    environ
                        .windows(mark.len())
                        .any(|part| part == mark.as_bytes())
                })
                .collect()
        }

        async fn grown_to(&self, count: usize) {
            let grown = async {
                while self.marked().len() < count {
                    sleep(Duration::from_millis(5)).await;
                }
            };
            timeout(Duration::from_secs(20), grown)
                .await
                .expect("the processes should start");
        }
    }

    impl Drop for Running {
        fn drop(&mut self) {
            for _ in 0..100 {
                let left = self.marked();
                if left.is_empty() {
                    break;
                }
                for pid in left {
                    let _ = kill(Pid::from_raw(pid), Signal::SIGKILL);
                }
            }
            let _ = self.child.wait();
        }
    }

    fn found(pid: i32) -> Option<Process> {
        let found = process(pid).expect("/proc should read");
        found.map(|(process, _)| process)
    }

    async fn tree(pid: i32, cgroup: Option<String>) -> Option<ProcessTree> {
        let tree = ProcessTree::find(pid, cgroup).await;
        tree.expect("/proc should read")
    }

    #[tokio::test]
    async fn a_pid_with_another_start_time_is_not_signalled() {
        let child = Running::start("exec sleep 600");
        let process = found(child.pid()).expect("the child should be running");
        let earlier = Process {
            start: process.start - 1,
            ..process
        };
        let mut tree = ProcessTree {
            processes: vec![earlier, earlier],
            cgroup: None,
        };
        tree.stop().await;
        assert_eq!(found(child.pid()), Some(process));

        tree.processes[1] = process;
        tree.kill().await;
        assert_eq!(found(child.pid()), None);
    }

    #[tokio::test]
    async fn a_process_in_another_cgroup_is_not_signalled() {
        let child = Running::start("exec sleep 600");
        let process = found(child.pid()).expect("the child should be running");
        let own = fs::read_to_string(format!("/proc/{}/cgroup", child.pid()))
            .expect("the cgroup should read");
        let other = Some(format!("{own}/other"));
        assert!(tree(child.pid(), other.clone()).await.is_none());
        let mut foreign = ProcessTree {
            processes: vec![process, process],
            cgroup: other,
        };
        foreign.stop().await;
        assert_eq!(found(child.pid()), Some(process));

        let mut tree = tree(child.pid(), Some(own))
            .await
            .expect("the child should be found");
        tree.stop().await;
        assert_eq!(found(child.pid()), None);
    }

    #[tokio::test]
    async fn processes_that_end_during_the_search_do_not_disturb_it() {
        let _churn: Vec<_> = (0..4)
            .map(|_| Running::start("while :; do sh -c :; done"))
            .collect();
        let parent = Running::start("sleep 600 & wait");
        parent.grown_to(2).await;
        let mut tree = tree(parent.pid(), None)
            .await
            .expect("the parent should be found");
        tree.refresh().await;
        let both = tree.processes.clone();
        assert_eq!(both.len(), 2);
        for _ in 0..200 {
            tree.refresh().await;
            assert_eq!(tree.processes, both);
        }
        tree.stop().await;
        assert_eq!(found(both[1].pid), None);
    }

    /// Each `timeout` has a process group of its own. The end of their
    /// parent, the subshell, orphans the groups, and the kernel then wakes
    /// the members that are stopped.
    #[tokio::test]
    async fn a_hangup_handler_does_not_run_during_the_kill() {
        for _ in 0..5 {
            let groups = Running::start(
                "(for _ in $(seq 30); do\n\
                 timeout 60 sh -c 'trap \"sleep 20 & sleep 20 &\" HUP; sleep 60 & wait; wait' &\n\
                 done; wait) & wait",
            );
            groups.grown_to(92).await;
            let mut tree = tree(groups.pid(), None)
                .await
                .expect("the parent should be found");
            tree.stop().await;
            let left = groups.marked();
            assert!(left.is_empty(), "still running: {left:?}");
        }
    }

    /// Starts processes from two threads, neither of them the first one. A
    /// fork has to copy the page tables of all the memory, so SIGSTOP
    /// often arrives during one, and takes effect only after it.
    fn fork_forever() {
        let memory = vec![1_u8; 300 << 20];
        thread::scope(|scope| {
            for _ in 0..2 {
                scope.spawn(|| {
                    loop {
                        let _ = Command::new("sleep")
                            .arg("5")
                            // Setting the user takes a fork instead of a
                            // spawn that shares the memory.
                            .uid(getuid().as_raw())
                            .spawn();
                        thread::sleep(Duration::from_millis(5));
                    }
                });
            }
        });
        drop(memory);
    }

    #[tokio::test]
    async fn a_large_process_that_keeps_forking_leaves_nothing() {
        if std::env::var_os(AGAIN).is_some() {
            return fork_forever();
        }
        let test = "proctree::tests::a_large_process_that_keeps_forking_leaves_nothing";
        let stops = [
            // The forking process is the root,
            "trap '' TERM; exec \"$0\" \"$@\"",
            // or the child of one that ends at SIGTERM.
            "(trap '' TERM; exec \"$0\" \"$@\") & wait",
        ]
        .into_iter()
        .cycle()
        .take(6)
        .map(|script| {
            tokio::spawn(async move {
                let forking = Running::start_with(script, Some(test));
                forking.grown_to(10).await;
                let mut tree = tree(forking.pid(), None)
                    .await
                    .expect("the process should be found");
                tree.stop().await;
                forking.marked()
            })
        });
        for stop in stops.collect::<Vec<_>>() {
            let left = stop.await.expect("the stop should end");
            assert!(left.is_empty(), "still running: {left:?}");
        }
    }

    #[tokio::test]
    async fn an_unreadable_process_counts_as_running_and_is_not_signalled() {
        if std::env::var_os(AGAIN).is_none() {
            let test =
                "proctree::tests::an_unreadable_process_counts_as_running_and_is_not_signalled";
            let output = Command::new("sh")
                .args(["-c", "ulimit -n 64; exec \"$0\" \"$@\""])
                .arg(std::env::current_exe().expect("the path should be known"))
                .args([test, "--exact", "--nocapture"])
                .env(AGAIN, "1")
                .output()
                .expect("sh should start");
            let printed = String::from_utf8_lossy(&output.stdout);
            assert!(output.status.success(), "{printed}");
            assert_eq!(printed.matches("outlived SIGKILL").count(), 1, "{printed}");
            return;
        }
        tracing_subscriber::fmt().init();
        let child = Running::start("exec sleep 600");
        let process = found(child.pid());
        let mut tree = tree(child.pid(), None)
            .await
            .expect("the child should be found");

        let mut files = Vec::new();
        while let Ok(file) = File::open("/dev/null") {
            files.push(file);
        }
        let started = Instant::now();
        tree.stop().await;
        let elapsed = started.elapsed();
        drop(files);
        assert!(elapsed >= TERM_GRACE + KILL_WAIT, "took {elapsed:?}");
        assert_eq!(found(child.pid()), process);

        tree.stop().await;
        assert_eq!(found(child.pid()), None);
    }
}
