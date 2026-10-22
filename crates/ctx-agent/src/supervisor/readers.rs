//! History readers: the threads that read `session.history` pages off the
//! hub's loop, and the queue of history requests the hub keeps for them.
//!
//! Each connection has a queue of its history requests and at most one
//! read in progress, so its replies go out in the order of its requests.
//! A free reader takes the oldest request of the next connection, in
//! round-robin order, among the connections with a request waiting and no
//! read in progress. Readers hold no lock and write no file.

use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::io;
use std::ops::Bound;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::Duration;

use super::{ConnId, Msg};
use crate::history::{self, PageError, PageRequest};
use crate::log;
use crate::protocol::WireError;
use crate::store::StateDir;
use crate::transport::Encoded;

/// Test hook, read from the supervisor's environment: a reader waits this
/// many milliseconds before it opens the session's files.
const TEST_PAUSE_VAR: &str = "CTX_AGENT_TEST_HISTORY_PAUSE_MS";

/// `MemTotal` KiB per reader in the default count.
const MEMORY_PER_READER_KIB: u64 = 512 << 10;

/// A `session.history` request the hub has checked.
#[derive(Debug)]
pub(super) struct Job {
    pub(super) conn: ConnId,
    pub(super) id: String,
    pub(super) sid: String,
    pub(super) after: u64,
    pub(super) limit_bytes: u32,
}

/// A job as a reader gets it.
struct Task {
    seq: u64,
    job: Job,
}

/// What a read answers.
#[derive(Debug)]
pub(super) enum Reply {
    /// The encoded page, or its encode error.
    Frame(Result<Encoded, serde_json::Error>),
    Failed(WireError),
}

/// A reply a reader handed in, for the hub to queue.
#[derive(Debug)]
pub(super) struct Done {
    pub(super) conn: ConnId,
    pub(super) id: String,
    pub(super) reply: Reply,
}

#[derive(Debug)]
pub(super) struct Readers {
    /// One per reader.
    tasks: Vec<Sender<Task>>,
    /// Readers waiting for a task.
    free: Vec<usize>,
    waiting: BTreeMap<ConnId, VecDeque<Job>>,
    /// Per connection, the read in progress: its sequence number and
    /// request id.
    reading: BTreeMap<ConnId, (u64, String)>,
    /// The connection whose request a reader took last.
    last: Option<ConnId>,
    next_seq: u64,
}

impl Readers {
    /// Starts `count` readers, each on a thread with a `stack`-byte stack.
    pub(super) fn start(
        count: u32,
        state: &StateDir,
        max_frame_bytes: u64,
        stack: usize,
        tx: &Sender<Msg>,
    ) -> io::Result<Self> {
        let pause = std::env::var(TEST_PAUSE_VAR)
            .ok()
            .and_then(|ms| ms.parse().ok())
            .map_or(Duration::ZERO, Duration::from_millis);
        let mut tasks = Vec::new();
        for reader in 0..usize::try_from(count).unwrap_or(usize::MAX) {
            let (task_tx, task_rx) = mpsc::channel();
            let reading = Reader {
                index: reader,
                state: state.clone(),
                max_frame_bytes,
                pause,
                tx: tx.clone(),
            };
            thread::Builder::new()
                .name("history".to_owned())
                .stack_size(stack)
                .spawn(move || reading.run(&task_rx))?;
            tasks.push(task_tx);
        }
        Ok(Self::new(tasks))
    }

    /// A queue with every reader of `tasks` free.
    fn new(tasks: Vec<Sender<Task>>) -> Self {
        Self {
            free: (0..tasks.len()).rev().collect(),
            tasks,
            waiting: BTreeMap::new(),
            reading: BTreeMap::new(),
            last: None,
            next_seq: 0,
        }
    }

    /// Queues a request behind the connection's earlier ones.
    pub(super) fn push(&mut self, job: Job) {
        self.waiting.entry(job.conn).or_default().push_back(job);
    }

    /// Hands waiting requests to free readers. Returns the requests whose
    /// reader is gone, to be answered with an error.
    pub(super) fn dispatch(&mut self) -> Vec<(ConnId, String)> {
        let mut lost = Vec::new();
        while let Some(&reader) = self.free.last() {
            let Some(conn) = self.next_conn() else {
                break;
            };
            let Some(job) = self.pop(conn) else {
                break;
            };
            self.free.pop();
            self.last = Some(conn);
            self.next_seq += 1;
            let seq = self.next_seq;
            let id = job.id.clone();
            if self.tasks[reader].send(Task { seq, job }).is_ok() {
                self.reading.insert(conn, (seq, id));
            } else {
                lost.push((conn, id));
            }
        }
        lost
    }

    /// The next connection after the last one served, wrapping around,
    /// with a request waiting and no read in progress.
    fn next_conn(&self) -> Option<ConnId> {
        let ready = |(conn, queue): &(&ConnId, &VecDeque<Job>)| {
            !queue.is_empty() && !self.reading.contains_key(*conn)
        };
        let later = self.last.map_or(Bound::Unbounded, Bound::Excluded);
        self.waiting
            .range((later, Bound::Unbounded))
            .find(ready)
            .or_else(|| self.waiting.iter().find(ready))
            .map(|(&conn, _)| conn)
    }

    fn pop(&mut self, conn: ConnId) -> Option<Job> {
        let queue = self.waiting.get_mut(&conn)?;
        let job = queue.pop_front();
        if queue.is_empty() {
            self.waiting.remove(&conn);
        }
        job
    }

    /// A reader finished task `seq`. Returns whether its reply still
    /// answers a request: not when the connection closed or the request
    /// was answered meanwhile.
    pub(super) fn finished(&mut self, reader: usize, seq: u64, conn: ConnId) -> bool {
        self.free.push(reader);
        match self.reading.get(&conn) {
            Some(&(current, _)) if current == seq => {
                self.reading.remove(&conn);
                true
            }
            _ => false,
        }
    }

    /// Drops a connection's waiting requests; the reply of its read in
    /// progress will be dropped too.
    pub(super) fn drop_conn(&mut self, conn: ConnId) {
        self.waiting.remove(&conn);
        self.reading.remove(&conn);
    }

    /// Whether a request is waiting or being read.
    pub(super) fn unanswered(&self) -> bool {
        !self.waiting.is_empty() || !self.reading.is_empty()
    }

    /// Forgets every request waiting or being read, and returns them to be
    /// answered with an error. Replies handed in later are dropped.
    pub(super) fn abandon(&mut self) -> Vec<(ConnId, String)> {
        let mut left: Vec<(ConnId, String)> = std::mem::take(&mut self.reading)
            .into_iter()
            .map(|(conn, (_, id))| (conn, id))
            .collect();
        for (conn, queue) in std::mem::take(&mut self.waiting) {
            left.extend(queue.into_iter().map(|job| (conn, job.id)));
        }
        left
    }
}

/// One reader thread.
struct Reader {
    index: usize,
    state: StateDir,
    max_frame_bytes: u64,
    pause: Duration,
    tx: Sender<Msg>,
}

impl Reader {
    /// Reads each task's page until the hub is gone.
    fn run(self, tasks: &Receiver<Task>) {
        for Task { seq, job } in tasks {
            if !self.pause.is_zero() {
                thread::sleep(self.pause);
            }
            let reply = self.read(&job);
            let done = Done {
                conn: job.conn,
                id: job.id,
                reply,
            };
            let msg = Msg::History {
                reader: self.index,
                seq,
                done,
            };
            if self.tx.send(msg).is_err() {
                return;
            }
        }
    }

    fn read(&self, job: &Job) -> Reply {
        let request = PageRequest {
            sid: &job.sid,
            request_id: &job.id,
            after: job.after,
            limit_bytes: job.limit_bytes,
        };
        let read = history::page(&self.state, &request, self.max_frame_bytes);
        match read {
            Ok((frame, info)) => {
                if let Some(unordered) = &info.unordered {
                    log::warn(unordered);
                }
                for line in &info.skipped {
                    log::warn(line);
                }
                Reply::Frame(Ok(frame))
            }
            Err(PageError::Store(e)) => Reply::Failed(WireError::from(&e)),
            Err(PageError::Encode(e)) => Reply::Frame(Err(e)),
        }
    }
}

/// The readers to start when `limits.history_readers` is absent: the
/// lowest of the CPUs available to the process, the connections the mode
/// can have, and one per 512 MiB of `MemTotal`; at least 1.
pub(super) fn default_count(connections: u32) -> u32 {
    let cpus =
        thread::available_parallelism().map_or(1, |n| u32::try_from(n.get()).unwrap_or(u32::MAX));
    let mem_total = fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|text| mem_total_kib(&text));
    count_for(cpus, connections, mem_total)
}

fn count_for(cpus: u32, connections: u32, mem_total_kib: Option<u64>) -> u32 {
    let memory = mem_total_kib.map_or(0, |kib| kib / MEMORY_PER_READER_KIB);
    let memory = u32::try_from(memory).unwrap_or(u32::MAX);
    cpus.min(connections).min(memory).max(1)
}

/// `MemTotal` of `/proc/meminfo`, in KiB.
fn mem_total_kib(meminfo: &str) -> Option<u64> {
    meminfo
        .lines()
        .find_map(|line| line.strip_prefix("MemTotal:"))?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mem_total_is_read_in_kib() {
        let meminfo = "MemTotal:         118524 kB\nMemFree:           9876 kB\n";
        assert_eq!(mem_total_kib(meminfo), Some(118_524));
        assert_eq!(mem_total_kib("MemFree: 1 kB\n"), None);
        assert_eq!(mem_total_kib("MemTotal: lots\n"), None);
    }

    #[test]
    fn the_default_count_is_the_lowest_bound_and_at_least_one() {
        let gib = 1 << 20;
        assert_eq!(count_for(4, 4, Some(118_524)), 1);
        assert_eq!(count_for(4, 4, Some(gib)), 2);
        assert_eq!(count_for(8, 4, Some(16 * gib)), 4);
        assert_eq!(count_for(2, 4, Some(16 * gib)), 2);
        assert_eq!(count_for(8, 1, Some(16 * gib)), 1);
        assert_eq!(count_for(8, 4, None), 1);
    }

    fn job(conn: u64, id: &str) -> Job {
        Job {
            conn: ConnId(conn),
            id: id.to_owned(),
            sid: "s0192f3a1b2c3d4e5f6a7".to_owned(),
            after: 0,
            limit_bytes: 1,
        }
    }

    /// A queue for `count` readers whose tasks go nowhere, and the
    /// receivers that keep their channels open.
    fn readers(count: usize) -> (Readers, Vec<Receiver<Task>>) {
        let (tasks, receivers) = (0..count).map(|_| mpsc::channel()).unzip();
        (Readers::new(tasks), receivers)
    }

    fn taken(receiver: &Receiver<Task>) -> Vec<(u64, String)> {
        receiver
            .try_iter()
            .map(|task| (task.seq, task.job.id))
            .collect()
    }

    #[test]
    fn one_read_per_connection_and_round_robin_between_them() {
        let (mut readers, receivers) = readers(1);
        for (conn, id) in [(1, "a1"), (1, "a2"), (2, "b1"), (3, "c1")] {
            readers.push(job(conn, id));
        }
        assert!(readers.dispatch().is_empty());
        assert_eq!(taken(&receivers[0]), [(1, "a1".to_owned())]);
        assert!(readers.finished(0, 1, ConnId(1)));
        readers.dispatch();
        assert_eq!(taken(&receivers[0]), [(2, "b1".to_owned())]);
        assert!(readers.finished(0, 2, ConnId(2)));
        readers.dispatch();
        assert_eq!(taken(&receivers[0]), [(3, "c1".to_owned())]);
        assert!(readers.finished(0, 3, ConnId(3)));
        readers.dispatch();
        assert_eq!(taken(&receivers[0]), [(4, "a2".to_owned())]);
        assert!(readers.finished(0, 4, ConnId(1)));
        assert!(!readers.unanswered());
    }

    #[test]
    fn a_second_reader_never_takes_a_connection_already_being_read() {
        let (mut readers, receivers) = readers(2);
        readers.push(job(1, "a1"));
        readers.push(job(1, "a2"));
        readers.dispatch();
        let first: Vec<_> = receivers.iter().map(taken).collect();
        assert_eq!(first.concat(), [(1, "a1".to_owned())]);
        readers.push(job(2, "b1"));
        readers.dispatch();
        let second: Vec<_> = receivers.iter().map(taken).collect();
        assert_eq!(second.concat(), [(2, "b1".to_owned())]);
    }

    #[test]
    fn a_closed_connection_drops_its_requests_and_its_reply() {
        let (mut readers, receivers) = readers(1);
        readers.push(job(1, "a1"));
        readers.push(job(1, "a2"));
        readers.dispatch();
        readers.drop_conn(ConnId(1));
        assert!(!readers.unanswered());
        assert!(!readers.finished(0, 1, ConnId(1)));
        readers.dispatch();
        assert_eq!(taken(&receivers[0]), [(1, "a1".to_owned())]);
    }

    #[test]
    fn abandoned_requests_are_returned_and_their_replies_dropped() {
        let (mut readers, _receivers) = readers(1);
        readers.push(job(1, "a1"));
        readers.push(job(1, "a2"));
        readers.push(job(2, "b1"));
        readers.dispatch();
        let mut left = readers.abandon();
        left.sort();
        assert_eq!(
            left,
            [
                (ConnId(1), "a1".to_owned()),
                (ConnId(1), "a2".to_owned()),
                (ConnId(2), "b1".to_owned()),
            ]
        );
        assert!(!readers.unanswered());
        assert!(!readers.finished(0, 1, ConnId(1)));
    }

    #[test]
    fn a_request_for_a_reader_that_is_gone_is_returned() {
        let (mut readers, receivers) = readers(1);
        drop(receivers);
        readers.push(job(1, "a1"));
        assert_eq!(readers.dispatch(), [(ConnId(1), "a1".to_owned())]);
    }
}
