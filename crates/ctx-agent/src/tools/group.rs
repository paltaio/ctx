//! Tool process groups. Every tool command leads a new process group, so
//! one signal reaches everything it started.
//!
//! A group this process started is signaled only while its leader is
//! unreaped: an exited leader stays a zombie until the group is released,
//! which keeps the group id from being reused. A released group is never
//! signaled again, so processes it left running keep running.

use std::io;
use std::os::unix::process::CommandExt;
use std::process::{Child, ChildStdout, Command, ExitStatus};
use std::thread;
use std::time::{Duration, Instant};

use nix::errno::Errno;
use nix::sys::signal::{Signal, killpg};
use nix::sys::wait::{Id, WaitPidFlag, WaitStatus, waitid};
use nix::unistd::Pid;

/// How often [`Groups::terminate_all`] checks whether the leaders exited.
const POLL: Duration = Duration::from_millis(20);

/// The process group id `id`. 0 and 1 are refused: signaling them would
/// reach this process's own group or every process.
fn group_pid(id: u32) -> io::Result<Pid> {
    match i32::try_from(id) {
        Ok(raw) if raw > 1 => Ok(Pid::from_raw(raw)),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{id} is not a usable process group id"),
        )),
    }
}

fn signal_group(pgid: Pid, signal: Signal) -> io::Result<()> {
    match killpg(pgid, signal) {
        Ok(()) | Err(Errno::ESRCH) => Ok(()),
        Err(e) => Err(e.into()),
    }
}

/// Sends SIGKILL to every process of group `id`, a group some other process
/// started. A group that no longer exists is not an error.
pub fn kill_group(id: u32) -> io::Result<()> {
    signal_group(group_pid(id)?, Signal::SIGKILL)
}

/// How a group's leader ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeaderExit {
    Code(i32),
    Signal(i32),
}

/// A command running as the leader of its own process group.
#[derive(Debug)]
pub struct ProcessGroup {
    child: Child,
    pgid: Pid,
}

impl ProcessGroup {
    /// Starts `command` as the leader of a new process group.
    pub fn spawn(command: &mut Command) -> io::Result<Self> {
        let child = command.process_group(0).spawn()?;
        let pgid = group_pid(child.id())?;
        Ok(Self { child, pgid })
    }

    /// The leader's stdout when it was piped; `None` after the first call.
    pub fn take_stdout(&mut self) -> Option<ChildStdout> {
        self.child.stdout.take()
    }

    /// The group id, which is the leader's process id.
    pub fn id(&self) -> u32 {
        self.child.id()
    }

    /// Whether the leader has exited. The leader is left unreaped.
    pub fn leader_exited(&self) -> io::Result<bool> {
        self.leader_exit().map(|exit| exit.is_some())
    }

    /// How the leader ended, once it has. The leader is left unreaped.
    pub fn leader_exit(&self) -> io::Result<Option<LeaderExit>> {
        let flags = WaitPidFlag::WEXITED | WaitPidFlag::WNOHANG | WaitPidFlag::WNOWAIT;
        loop {
            match waitid(Id::Pid(self.pgid), flags) {
                Ok(WaitStatus::Exited(_, code)) => return Ok(Some(LeaderExit::Code(code))),
                Ok(WaitStatus::Signaled(_, signal, _)) => {
                    return Ok(Some(LeaderExit::Signal(signal as i32)));
                }
                Ok(_) => return Ok(None),
                Err(Errno::EINTR) => {}
                Err(e) => return Err(e.into()),
            }
        }
    }

    /// Sends `signal` to every process of the group.
    pub fn signal(&self, signal: Signal) -> io::Result<()> {
        signal_group(self.pgid, signal)
    }

    /// SIGTERM to the group, then SIGKILL once the leader has exited or
    /// `grace` has passed. The leader is left unreaped.
    pub fn kill(&self, grace: Duration) {
        let _ = self.signal(Signal::SIGTERM);
        let deadline = Instant::now() + grace;
        while Instant::now() < deadline && !self.leader_exited().unwrap_or(true) {
            thread::sleep(POLL);
        }
        let _ = self.signal(Signal::SIGKILL);
    }

    /// Waits for the leader and reaps it. The group is not signaled again.
    pub fn release(mut self) -> io::Result<ExitStatus> {
        self.child.wait()
    }
}

/// The groups whose leaders have not been released, in start order.
#[derive(Debug, Default)]
pub struct Groups {
    running: Vec<ProcessGroup>,
}

impl Groups {
    /// Starts `command` in a new group and returns the group id.
    pub fn start(&mut self, command: &mut Command) -> io::Result<u32> {
        let group = ProcessGroup::spawn(command)?;
        let id = group.id();
        self.running.push(group);
        Ok(id)
    }

    pub fn get_mut(&mut self, id: u32) -> Option<&mut ProcessGroup> {
        self.running.iter_mut().find(|g| g.id() == id)
    }

    /// Reaps the leader of group `id` and forgets the group; `None` when no
    /// such group is running.
    pub fn release(&mut self, id: u32) -> Option<io::Result<ExitStatus>> {
        let index = self.running.iter().position(|g| g.id() == id)?;
        Some(self.running.remove(index).release())
    }

    /// Stops every group: SIGTERM to each, then SIGKILL to each once every
    /// leader has exited or `grace` has passed, then releases them all.
    /// Returns each released group id with its leader's exit status.
    pub fn terminate_all(&mut self, grace: Duration) -> Vec<(u32, io::Result<ExitStatus>)> {
        for group in &self.running {
            let _ = group.signal(Signal::SIGTERM);
        }
        let deadline = Instant::now() + grace;
        while Instant::now() < deadline
            && !self
                .running
                .iter()
                .all(|g| g.leader_exited().unwrap_or(true))
        {
            thread::sleep(POLL);
        }
        for group in &self.running {
            let _ = group.signal(Signal::SIGKILL);
        }
        self.running
            .drain(..)
            .map(|group| (group.id(), group.release()))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::os::unix::process::ExitStatusExt;
    use std::process::Stdio;
    use std::sync::PoisonError;

    use nix::sys::signal::kill;

    use super::*;

    const WAIT: Duration = Duration::from_secs(5);

    /// Starts `script` under `/bin/sh`, and returns the group id and the
    /// first line the script writes to the file named by `$OUT`.
    fn start(groups: &mut Groups, script: &str) -> (u32, String) {
        let dir = tempfile::tempdir().expect("temp dir");
        let out = dir.path().join("out");
        let forks = crate::FORKS.write().unwrap_or_else(PoisonError::into_inner);
        let id = groups
            .start(
                Command::new("/bin/sh")
                    .args(["-c", script])
                    .env("OUT", &out)
                    .stdin(Stdio::null()),
            )
            .expect("sh starts");
        drop(forks);
        let until = Instant::now() + WAIT;
        loop {
            if let Ok(text) = std::fs::read_to_string(&out)
                && text.ends_with('\n')
                && let Some(line) = text.lines().next()
            {
                return (id, line.to_owned());
            }
            assert!(Instant::now() < until, "the script wrote nothing");
            thread::sleep(POLL);
        }
    }

    /// The process is gone or a zombie.
    fn exited(pid: i32) -> bool {
        match kill(Pid::from_raw(pid), None) {
            Err(Errno::ESRCH) => true,
            _ => std::fs::read_to_string(format!("/proc/{pid}/stat"))
                .ok()
                .and_then(|stat| {
                    let (_, rest) = stat.rsplit_once(')')?;
                    rest.trim_start().chars().next()
                })
                .is_none_or(|state| state == 'Z'),
        }
    }

    fn wait_exited(pid: i32) {
        let until = Instant::now() + WAIT;
        while !exited(pid) {
            assert!(Instant::now() < until, "process {pid} is still running");
            thread::sleep(POLL);
        }
    }

    #[test]
    fn terminate_stops_the_whole_group() {
        let mut groups = Groups::default();
        let (id, line) = start(&mut groups, "sleep 30 & echo $! > \"$OUT\"; wait");
        let background: i32 = line.parse().expect("background pid");
        let stopped = groups.terminate_all(Duration::from_secs(2));
        assert_eq!(stopped.len(), 1);
        let (stopped_id, status) = &stopped[0];
        assert_eq!(*stopped_id, id);
        let status = status.as_ref().expect("leader reaped");
        assert_eq!(status.signal(), Some(Signal::SIGTERM as i32));
        assert!(groups.release(id).is_none());
        wait_exited(background);
    }

    #[test]
    fn a_group_that_ignores_sigterm_gets_sigkill_after_the_grace() {
        let mut groups = Groups::default();
        let (_, line) = start(&mut groups, "trap '' TERM; echo ready > \"$OUT\"; sleep 30");
        assert_eq!(line, "ready");
        let grace = Duration::from_millis(300);
        let started = Instant::now();
        let stopped = groups.terminate_all(grace);
        assert!(started.elapsed() >= grace);
        let status = stopped[0].1.as_ref().expect("leader reaped");
        assert_eq!(status.signal(), Some(Signal::SIGKILL as i32));
    }

    #[test]
    fn a_released_group_is_left_running() {
        let mut groups = Groups::default();
        let (id, line) = start(&mut groups, "sleep 30 & echo $! > \"$OUT\"");
        let background: i32 = line.parse().expect("background pid");
        let group = groups.get_mut(id).expect("group is running");
        let until = Instant::now() + WAIT;
        while !group.leader_exited().expect("waitid") {
            assert!(Instant::now() < until, "sh did not exit");
            thread::sleep(POLL);
        }
        let status = groups
            .release(id)
            .expect("group was running")
            .expect("leader reaped");
        assert_eq!(status.code(), Some(0));
        assert!(groups.release(id).is_none());
        assert!(groups.terminate_all(Duration::from_secs(2)).is_empty());
        assert!(!exited(background), "a released group was signaled");
        kill(Pid::from_raw(background), Signal::SIGKILL).expect("clean up");
        wait_exited(background);
    }

    fn wait_leader(group: &ProcessGroup) -> LeaderExit {
        let until = Instant::now() + WAIT;
        loop {
            if let Some(exit) = group.leader_exit().expect("waitid") {
                return exit;
            }
            assert!(Instant::now() < until, "the leader did not exit");
            thread::sleep(POLL);
        }
    }

    #[test]
    fn the_leader_exit_is_read_without_reaping() {
        let mut groups = Groups::default();
        let (id, _) = start(&mut groups, "echo ready > \"$OUT\"; exit 3");
        let group = groups.get_mut(id).expect("group is running");
        assert_eq!(wait_leader(group), LeaderExit::Code(3));
        assert_eq!(wait_leader(group), LeaderExit::Code(3));
        let status = groups.release(id).expect("running").expect("reaped");
        assert_eq!(status.code(), Some(3));
    }

    #[test]
    fn kill_leaves_the_killed_leader_unreaped() {
        let mut groups = Groups::default();
        let (id, _) = start(&mut groups, "trap '' TERM; echo ready > \"$OUT\"; sleep 30");
        let group = groups.get_mut(id).expect("group is running");
        let started = Instant::now();
        group.kill(Duration::from_millis(300));
        assert!(started.elapsed() >= Duration::from_millis(300));
        assert_eq!(
            wait_leader(group),
            LeaderExit::Signal(Signal::SIGKILL as i32)
        );
        assert!(groups.release(id).is_some());
    }

    #[test]
    fn ids_that_name_no_single_group_are_refused() {
        for id in [0, 1, u32::MAX] {
            assert_eq!(
                kill_group(id).expect_err("refused").kind(),
                io::ErrorKind::InvalidInput,
                "{id}"
            );
        }
    }
}
