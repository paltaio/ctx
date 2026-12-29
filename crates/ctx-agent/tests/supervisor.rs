//! `ctx-agent stdio` and `ctx-agent serve` driven end to end by a client
//! over stdio or WebSocket, with real worker processes.

use std::assert_matches;
use std::collections::BTreeSet;
use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use ctx_agent::protocol::{CompactionTrigger, ItemRange, Usage};
use ctx_agent::store::{NewCompaction, Record, StateDir, TailRecord, WorkerSession};
use ctx_agent::transport::upgrade;
use ctx_agent::transport::ws::{self, CloseFrame, Endpoint, FrameReader, Message, Opcode};
use nix::errno::Errno;
use nix::sys::signal::{Signal, kill};
use nix::unistd::Pid;
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use rustls::{ServerConfig, ServerConnection, StreamOwned};
use serde_json::{Value, json};
use tempfile::TempDir;

#[path = "../src/provider/fake.rs"]
#[expect(dead_code, reason = "these tests use part of the fake provider")]
mod fake;

#[path = "supervisor/send.rs"]
mod send;
#[path = "supervisor/subagents.rs"]
mod subagents;

use fake::{Block, FakeProvider, Frame, Reply, Tokens, anthropic_stream};

const WAIT: Duration = Duration::from_secs(20);
/// How long the supervisor waits for a worker to answer an interrupt or
/// an end before it kills the worker.
const KILL_AFTER: Duration = Duration::from_secs(5);
const BACKOFF_VAR: &str = "CTX_AGENT_TEST_CRASH_BACKOFF_MS";
const REDIAL_VAR: &str = "CTX_AGENT_TEST_REDIAL_MS";
const HISTORY_PAUSE_VAR: &str = "CTX_AGENT_TEST_HISTORY_PAUSE_MS";

/// How long the steps of the turns a supervisor runs stay quiet mid-stream.
#[derive(Debug, Clone, Copy)]
enum Hold {
    /// Steps answer at once.
    None,
    /// Long enough to kill a worker during the step, short enough for its
    /// resumed run to finish.
    Crash,
    /// Longer than any test.
    Long,
}

impl Hold {
    /// The reply a step gets: `"working"`, the hold, then `" done"`.
    fn reply(self) -> Reply {
        let tokens = Tokens {
            input: 10,
            output: 4,
            ..Tokens::default()
        };
        let mut frames =
            anthropic_stream(&[Block::text(&["working", " done"])], "end_turn", tokens);
        let pause = match self {
            Self::None => return Reply::sse(frames),
            Self::Crash => Duration::from_secs(3),
            Self::Long => Duration::from_mins(1),
        };
        frames.insert(4, Frame::pause(pause));
        Reply::sse(frames)
    }
}
/// The largest `limit_bytes` the default `max_frame_bytes` allows.
const MOST_LIMIT_BYTES: u32 = (8 << 20) - (64 << 10);

/// A config directory, a state directory, a working directory and the
/// fake provider the config's profiles reach.
struct Env {
    tmp: TempDir,
    fake: FakeProvider,
    /// The restart backoff, in milliseconds, of the supervisors it starts.
    backoff_ms: &'static str,
}

impl Env {
    /// `limits` holds lines for the `[limits]` table.
    fn new(limits: &str) -> Self {
        Self::with_config("", limits)
    }

    /// `top` holds top-level config lines, `limits` lines for the
    /// `[limits]` table.
    fn with_config(top: &str, limits: &str) -> Self {
        Self::with_tables(top, limits, "")
    }

    /// Like [`Env::with_config`], with `tables` written after the
    /// `[limits]` table.
    fn with_tables(top: &str, limits: &str, tables: &str) -> Self {
        let tmp = tempfile::tempdir().expect("temp dir");
        fs::create_dir(tmp.path().join("etc")).expect("etc");
        fs::create_dir(tmp.path().join("work")).expect("work");
        let fake = FakeProvider::start([]);
        let url = fake.base_url();
        let config = tmp.path().join("etc/config.toml");
        fs::write(
            &config,
            format!(
                "{top}\ndefault_provider = \"fake\"\n\n[providers.fake]\ndialect = \"anthropic\"\n\
                 base_url = \"{url}\"\ndefault_model = \"fake-model\"\n\n\
                 [providers.keyed]\ndialect = \"anthropic\"\nbase_url = \"{url}\"\n\
                 default_model = \"keyed-model\"\napi_key = \"sk-test\"\n\n\
                 [limits]\n{limits}\n\n{tables}\n"
            ),
        )
        .expect("config");
        fs::set_permissions(&config, fs::Permissions::from_mode(0o600)).expect("chmod");
        Self {
            tmp,
            fake,
            backoff_ms: "50",
        }
    }

    fn work(&self) -> String {
        self.tmp.path().join("work").display().to_string()
    }

    fn state(&self) -> PathBuf {
        self.tmp.path().join("state")
    }

    /// A `ctx-agent` command on this environment; the steps of its turns
    /// hold for `hold`.
    fn command(&self, subcommand: &str, hold: Hold) -> Command {
        self.fake.set_default(Some(hold.reply()));
        let mut command = Command::new(env!("CARGO_BIN_EXE_ctx-agent"));
        command
            .arg(subcommand)
            .arg("--config")
            .arg(self.tmp.path().join("etc/config.toml"))
            .arg("--state-dir")
            .arg(self.state())
            .args(["--log-level", "debug"])
            .env(BACKOFF_VAR, self.backoff_ms)
            .env(REDIAL_VAR, "50")
            .env("HOME", self.work());
        command
    }

    fn transcript(&self, sid: &str) -> PathBuf {
        self.state()
            .join("sessions")
            .join(sid)
            .join("transcript.jsonl")
    }

    fn records(&self, sid: &str) -> Vec<Value> {
        fs::read_to_string(self.transcript(sid))
            .expect("transcript reads")
            .lines()
            .map(|line| serde_json::from_str(line).expect("JSON line"))
            .collect()
    }

    fn last_state_or_none(&self, sid: &str) -> Option<Value> {
        self.records(sid)
            .into_iter()
            .rev()
            .find(|r| r["k"] == "state")
    }

    fn last_state(&self, sid: &str) -> Value {
        self.last_state_or_none(sid).expect("a state record")
    }

    /// Takes the session's lock as another process would; dropping the
    /// result releases it.
    fn hold_lock(&self, sid: &str) -> HeldLock {
        let lock = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(self.state().join("sessions").join(sid).join("lock"))
            .expect("lock file");
        lock.try_lock().expect("the test takes the session lock");
        HeldLock(lock)
    }
}

/// A session lock taken by [`Env::hold_lock`].
struct HeldLock(fs::File);

impl Drop for HeldLock {
    /// Unlocks before the file closes. A child forked by another test
    /// shares the open file until it execs, and closing alone leaves the
    /// lock held until that child closes its copy too.
    fn drop(&mut self) {
        self.0.unlock().expect("the test releases the session lock");
    }
}

enum Link {
    Stdio(Option<ChildStdin>),
    Ws(TcpStream),
}

/// A protocol client and the frames it receives.
struct Client {
    link: Link,
    frames: Receiver<Value>,
    next: u32,
    /// Every frame read so far, in order.
    seen: Vec<Value>,
    /// While set, a WebSocket client reads nothing more off its socket
    /// after the message it is reading.
    held: Arc<AtomicBool>,
    /// The id of a response after which a WebSocket client sets `held`
    /// itself, before handing the response on.
    hold_after: Arc<Mutex<Option<String>>>,
}

fn is_res(id: &str) -> impl Fn(&Value) -> bool + '_ {
    move |f| f["kind"] == "res" && f["id"] == id
}

fn is_event<'a>(sid: &'a str, wire_type: &'a str) -> impl Fn(&Value) -> bool + 'a {
    move |f| f["kind"] == "event" && f["sid"] == sid && f["type"] == wire_type
}

impl Client {
    fn stdio(child: &mut Child) -> Self {
        let stdout = child.stdout.take().expect("stdout is piped");
        let (tx, frames) = mpsc::channel();
        thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else {
                    return;
                };
                let frame: Value = serde_json::from_str(&line).expect("JSON frames");
                if tx.send(frame).is_err() {
                    return;
                }
            }
        });
        Self {
            link: Link::Stdio(child.stdin.take()),
            frames,
            next: 0,
            seen: Vec::new(),
            held: Arc::default(),
            hold_after: Arc::default(),
        }
    }

    fn ws(addr: &str) -> Self {
        let (stream, input, upgraded) = ws_upgrade(addr);
        upgraded.expect("101");
        let (tx, frames) = mpsc::channel();
        let held = Arc::new(AtomicBool::new(false));
        let reading = Arc::clone(&held);
        let hold_after: Arc<Mutex<Option<String>>> = Arc::default();
        let hold_id = Arc::clone(&hold_after);
        thread::spawn(move || {
            let mut reader = FrameReader::new(input, Endpoint::Client, 64 << 20);
            loop {
                while reading.load(Ordering::SeqCst) {
                    thread::sleep(Duration::from_millis(10));
                }
                let Ok(message) = reader.read_message() else {
                    return;
                };
                match message {
                    Message::Text(text) => {
                        let frame: Value = serde_json::from_str(&text).expect("JSON frames");
                        let mut pending = hold_id.lock().expect("hold id");
                        if frame["kind"] == "res" && pending.as_deref() == frame["id"].as_str() {
                            reading.store(true, Ordering::SeqCst);
                            *pending = None;
                        }
                        drop(pending);
                        if tx.send(frame).is_err() {
                            return;
                        }
                    }
                    Message::Close(_) => return,
                    _ => {}
                }
            }
        });
        Self {
            link: Link::Ws(stream),
            frames,
            next: 0,
            seen: Vec::new(),
            held,
            hold_after,
        }
    }

    fn send_text(&mut self, text: &str) {
        match &mut self.link {
            Link::Stdio(stdin) => {
                let stdin = stdin.as_mut().expect("stdin is open");
                writeln!(stdin, "{text}").expect("write");
            }
            Link::Ws(stream) => {
                ws::write_frame(stream, Endpoint::Client, Opcode::Text, text.as_bytes())
                    .expect("write");
            }
        }
    }

    fn close_stdin(&mut self) {
        if let Link::Stdio(stdin) = &mut self.link {
            drop(stdin.take());
        }
    }

    fn request(&mut self, wire_type: &str, data: &Value) -> String {
        self.next += 1;
        let id = format!("c{}", self.next);
        let frame = json!({"v": 1, "kind": "req", "id": id, "type": wire_type, "data": data});
        self.send_text(&frame.to_string());
        id
    }

    fn until(&mut self, what: &str, matches: impl Fn(&Value) -> bool) -> (Value, Vec<Value>) {
        let deadline = Instant::now() + WAIT;
        let mut before = Vec::new();
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            let frame = self
                .frames
                .recv_timeout(left)
                .unwrap_or_else(|_| unreachable!("no {what} within {WAIT:?}; read {before:#?}"));
            self.seen.push(frame.clone());
            if matches(&frame) {
                return (frame, before);
            }
            before.push(frame);
        }
    }

    /// The first frame matching `matches` from the `from`th frame read on,
    /// reading more until one arrives.
    fn since(&mut self, from: usize, what: &str, matches: impl Fn(&Value) -> bool) -> Value {
        if let Some(frame) = self.seen[from..].iter().find(|f| matches(f)) {
            return frame.clone();
        }
        self.until(what, matches).0
    }

    /// Every frame left until the connection ends.
    fn drain(&mut self) -> Vec<Value> {
        let deadline = Instant::now() + WAIT;
        let mut frames = Vec::new();
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            match self.frames.recv_timeout(left) {
                Ok(frame) => frames.push(frame),
                Err(RecvTimeoutError::Disconnected) => return frames,
                Err(RecvTimeoutError::Timeout) => {
                    unreachable!("the connection did not end within {WAIT:?}")
                }
            }
        }
    }

    /// Sends a request and returns its response and the frames before it.
    fn call(&mut self, wire_type: &str, data: &Value) -> (Value, Vec<Value>) {
        let id = self.request(wire_type, data);
        self.until(wire_type, is_res(&id))
    }

    /// The data of a successful response.
    fn ok(&mut self, wire_type: &str, data: &Value) -> Value {
        let (res, _) = self.call(wire_type, data);
        assert_eq!(res["ok"], true, "{wire_type}: {res}");
        res.get("data").cloned().unwrap_or(Value::Null)
    }

    /// The error of a failed response.
    fn error(&mut self, wire_type: &str, data: &Value) -> Value {
        let (res, _) = self.call(wire_type, data);
        assert_eq!(res["ok"], false, "{wire_type}: {res}");
        res["error"].clone()
    }

    fn hello(&mut self, token: Option<&str>) {
        let mut data = hello_data();
        if let Some(token) = token {
            data["token"] = json!(token);
        }
        self.ok("hello", &data);
    }

    fn create(&mut self, env: &Env, input: Option<&str>) -> String {
        let mut data = json!({"cwd": env.work()});
        if let Some(input) = input {
            data["input"] = json!(input);
        }
        let created = self.ok("session.create", &data);
        created["session"].as_str().expect("session id").to_owned()
    }

    /// Reads frames until every session of `sids` started a turn, in any
    /// order, counting turn starts read already; each session's first turn
    /// is the one awaited.
    fn all_started(&mut self, sids: &[&str]) {
        let mut left = sids.to_vec();
        left.retain(|sid| !self.seen.iter().any(is_event(sid, "turn.started")));
        while !left.is_empty() {
            let (frame, _) = self.until("turns to start", |f| {
                f["kind"] == "event"
                    && f["type"] == "turn.started"
                    && left.iter().any(|sid| f["sid"] == *sid)
            });
            left.retain(|sid| frame["sid"] != *sid);
        }
    }

    /// Lists the sessions; a WebSocket client then reads nothing more off
    /// its socket until `held` is cleared.
    fn list_then_hold(&mut self) {
        *self.hold_after.lock().expect("hold id") = Some(format!("c{}", self.next + 1));
        self.list();
    }

    fn list(&mut self) -> Vec<Value> {
        self.ok("session.list", &json!({}))["sessions"]
            .as_array()
            .expect("rows")
            .clone()
    }

    fn row(&mut self, sid: &str) -> Value {
        self.list()
            .into_iter()
            .find(|row| row["session"] == sid)
            .expect("the session is listed")
    }
}

fn hello_data() -> Value {
    json!({"proto": [1], "client": {"name": "test", "version": "1"}})
}

/// A `stdio` process and its client, before `hello`; its stderr, its
/// workers' included, goes to `stderr`.
fn stdio_unready(env: &Env, hold: Hold, stderr: Stdio) -> (Child, Client) {
    let mut command = env.command("stdio", hold);
    command.stderr(stderr);
    stdio_from(command)
}

/// A `stdio` process and its client, before `hello`, from a `stdio`
/// command built by [`Env::command`].
fn stdio_from(mut command: Command) -> (Child, Client) {
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("stdio starts");
    let client = Client::stdio(&mut child);
    (child, client)
}

fn stdio(env: &Env, hold: Hold) -> (Child, Client) {
    let (child, mut client) = stdio_unready(env, hold, Stdio::inherit());
    client.hello(None);
    (child, client)
}

/// A `serve` process listening on a free port, its address and its token.
fn serve(env: &Env, hold: Hold) -> (Child, String, String) {
    serve_from(env, env.command("serve", hold))
}

/// Like [`serve`], from a `serve` command built by [`Env::command`].
fn serve_from(env: &Env, command: Command) -> (Child, String, String) {
    let (child, lines) = logged_serve(command);
    let line = log_line(&lines, " listening on ");
    let (_, addr) = line
        .split_once(" listening on ")
        .expect("the listen address");
    let addr = addr.trim().to_owned();
    let token = fs::read_to_string(env.tmp.path().join("etc/token")).expect("token");
    (child, addr, token.trim().to_owned())
}

/// The lines a child writes to its piped stderr, also copied to the test's
/// stderr.
fn log_lines(child: &mut Child) -> Receiver<String> {
    let stderr = child.stderr.take().expect("stderr is piped");
    let (tx, lines) = mpsc::channel();
    thread::spawn(move || {
        for line in BufReader::new(stderr).lines() {
            let Ok(line) = line else {
                return;
            };
            let _ = writeln!(std::io::stderr(), "{line}");
            let _ = tx.send(line);
        }
    });
    lines
}

/// The first line from `lines` that contains `needle`.
fn log_line(lines: &Receiver<String>, needle: &str) -> String {
    let deadline = Instant::now() + WAIT;
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        let line = lines
            .recv_timeout(left)
            .unwrap_or_else(|_| unreachable!("no log line with {needle:?} within {WAIT:?}"));
        if line.contains(needle) {
            return line;
        }
    }
}

/// Sends a WebSocket upgrade request and reads the server's answer.
fn ws_upgrade(
    addr: &str,
) -> (
    TcpStream,
    BufReader<TcpStream>,
    Result<(), upgrade::ResponseError>,
) {
    let mut stream = TcpStream::connect(addr).expect("connect");
    let key = upgrade::new_key().expect("key");
    stream
        .write_all(upgrade::client_request(addr, "/ws", &key, []).as_bytes())
        .expect("upgrade request");
    let mut input = BufReader::new(stream.try_clone().expect("clone"));
    let head = upgrade::read_head(&mut input).expect("response head");
    let upgraded = upgrade::parse_response(&head, &key);
    (stream, input, upgraded)
}

/// Calls `check` every 20 ms until it returns a value; fails after
/// [`WAIT`].
fn poll<T>(what: &str, mut check: impl FnMut() -> Option<T>) -> T {
    let deadline = Instant::now() + WAIT;
    loop {
        if let Some(found) = check() {
            return found;
        }
        assert!(Instant::now() < deadline, "{what}: not within {WAIT:?}");
        thread::sleep(Duration::from_millis(20));
    }
}

fn signal(pid: u32, signal: Signal) {
    let raw = i32::try_from(pid).expect("pid range");
    kill(Pid::from_raw(raw), signal).expect("signal");
}

fn wait_exit(child: &mut Child) -> ExitStatus {
    poll("the process exit", || child.try_wait().expect("try_wait"))
}

/// The process is gone or a zombie.
fn exited(pid: u32) -> bool {
    let raw = i32::try_from(pid).expect("pid range");
    if kill(Pid::from_raw(raw), None) == Err(Errno::ESRCH) {
        return true;
    }
    fs::read_to_string(format!("/proc/{pid}/stat"))
        .ok()
        .and_then(|stat| {
            let (_, rest) = stat.rsplit_once(')')?;
            rest.trim_start().chars().next()
        })
        .is_none_or(|state| state == 'Z')
}

fn wait_gone(pid: u32) {
    poll(&format!("the exit of {pid}"), || exited(pid).then_some(()));
}

/// The child processes of `parent`, with their arguments.
fn children(parent: u32) -> Vec<(u32, Vec<String>)> {
    let mut found = Vec::new();
    for entry in fs::read_dir("/proc").expect("/proc").flatten() {
        let Some(pid) = entry
            .file_name()
            .to_str()
            .and_then(|n| n.parse::<u32>().ok())
        else {
            continue;
        };
        let Ok(stat) = fs::read_to_string(format!("/proc/{pid}/stat")) else {
            continue;
        };
        let owner = stat
            .rsplit_once(')')
            .and_then(|(_, rest)| rest.split_whitespace().nth(1))
            .and_then(|p| p.parse::<u32>().ok());
        if owner != Some(parent) {
            continue;
        }
        let mut cmdline = Vec::new();
        if fs::File::open(format!("/proc/{pid}/cmdline"))
            .and_then(|mut f| f.read_to_end(&mut cmdline))
            .is_err()
        {
            continue;
        }
        let args = cmdline
            .split(|&b| b == 0)
            .filter(|a| !a.is_empty())
            .map(|a| String::from_utf8_lossy(a).into_owned())
            .collect();
        found.push((pid, args));
    }
    found
}

/// `sid` has a worker under `supervisor`.
fn has_worker(supervisor: u32, sid: &str) -> bool {
    children(supervisor)
        .iter()
        .any(|(_, args)| args.iter().any(|a| a == sid))
}

/// Sets the soft limit on the processes of `pid`'s user that `pid` may
/// start, and returns the soft limit it had.
fn set_nproc(pid: u32, soft: &str) -> String {
    let pid = pid.to_string();
    let read = Command::new("prlimit")
        .args(["--pid", &pid, "--nproc", "--output", "SOFT", "--noheadings"])
        .output()
        .expect("prlimit runs");
    assert!(read.status.success(), "prlimit: {}", read.status);
    let before = String::from_utf8(read.stdout)
        .expect("UTF-8")
        .trim()
        .to_owned();
    let set = Command::new("prlimit")
        .args(["--pid", &pid, &format!("--nproc={soft}:")])
        .status()
        .expect("prlimit runs");
    assert!(set.success(), "prlimit: {set}");
    before
}

/// Whether `frames` hold the end of a turn of `sid` with `status`.
fn finished_with(frames: &[Value], sid: &str, status: &str) -> bool {
    let finished = is_event(sid, "turn.finished");
    frames
        .iter()
        .any(|f| finished(f) && f["data"]["status"] == status)
}

/// The pid of the worker of `sid` under `supervisor`, other than `old`.
fn worker_pid(supervisor: u32, sid: &str, old: Option<u32>) -> u32 {
    poll(&format!("a worker of {sid}"), || {
        children(supervisor)
            .into_iter()
            .find(|(pid, args)| Some(*pid) != old && !exited(*pid) && is_worker_of(args, sid))
            .map(|(pid, _)| pid)
    })
}

/// The arguments are those of a worker of `sid`.
fn is_worker_of(args: &[String], sid: &str) -> bool {
    args.get(1).is_some_and(|a| a == "worker") && args.iter().any(|a| a == sid)
}

/// Kills the worker of `sid` mid-turn three times, checking each restart,
/// and returns the pid of the fourth worker.
fn crash_three_times(client: &mut Client, supervisor: u32, sid: &str) -> u32 {
    let mut worker = worker_pid(supervisor, sid, None);
    for attempt in 1..=3 {
        stepping(worker);
        signal(worker, Signal::SIGKILL);
        let (died, _) = client.until("engine.died", is_event(sid, "engine.died"));
        assert_eq!(died["data"]["attempt"], attempt);
        let (resumed, _) = client.until("engine.resumed", is_event(sid, "engine.resumed"));
        assert_eq!(resumed["data"]["attempt"], attempt);
        client.until("the resumed turn", is_event(sid, "turn.started"));
        worker = worker_pid(supervisor, sid, Some(worker));
    }
    stepping(worker);
    worker
}

/// Waits until `worker` runs a provider attempt: its turn is in a step.
fn stepping(worker: u32) {
    poll(&format!("a provider attempt in {worker}"), || {
        let tasks = fs::read_dir(format!("/proc/{worker}/task")).ok()?;
        tasks
            .filter_map(Result::ok)
            .any(|task| {
                fs::read_to_string(task.path().join("comm"))
                    .is_ok_and(|comm| comm.trim() == "provider")
            })
            .then_some(())
    });
}

#[test]
fn stdio_create_list_send_end_delete() {
    let env = Env::new("");
    let (mut child, mut client) = stdio(&env, Hold::None);
    let created = client.ok(
        "session.create",
        &json!({"cwd": env.work(), "title": "first"}),
    );
    assert_eq!(created["state"], "created");
    let sid = created["session"].as_str().expect("id").to_owned();
    let row = client.row(&sid);
    assert_eq!(row["state"], "created");
    assert_eq!(row["title"], "first");
    assert_eq!(row["scheduled"], false);
    assert_eq!(row["owned_elsewhere"], false);
    assert_eq!(row["provider"], "fake");
    assert_eq!(row["model"], "fake-model");

    let sent = client.ok("session.send", &json!({"session": sid, "text": "hi"}));
    assert_eq!(sent, json!({"queued": false}));
    let (finished, _) = client.until("turn 1 end", is_event(&sid, "turn.finished"));
    assert_eq!(finished["data"]["turn"], 1);
    assert_eq!(finished["data"]["status"], "completed");

    client.ok("session.send", &json!({"session": sid, "text": "again"}));
    let (finished, _) = client.until("turn 2 end", is_event(&sid, "turn.finished"));
    assert_eq!(finished["data"]["turn"], 2);
    assert!(finished["seq"].as_u64().is_some_and(|seq| seq > 1));

    let (res, before) = client.call("session.end", &json!({"session": sid}));
    assert_eq!(res["data"], json!({"skipped": []}), "{res}");
    assert!(
        before
            .iter()
            .any(|f| f["type"] == "session.state" && f["data"]["state"] == "killed")
    );
    let error = client.error("session.send", &json!({"session": sid, "text": "late"}));
    assert_eq!(error["code"], "conflict");
    assert_eq!(error["reason"], "ended");
    assert_eq!(env.last_state(&sid)["state"], "killed");

    let (res, before) = client.call("session.delete", &json!({"session": sid}));
    assert_eq!(res["ok"], true, "{res}");
    assert!(before.iter().any(|f| f["type"] == "session.deleted"));
    assert!(client.list().is_empty());
    assert!(!env.state().join("sessions").join(&sid).exists());

    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

#[test]
fn stdio_interrupt_ends_the_turn() {
    let env = Env::new("");
    let (mut child, mut client) = stdio(&env, Hold::Long);
    let sid = client.create(&env, Some("go"));
    client.until("turn start", is_event(&sid, "turn.started"));
    let (res, before) = client.call("session.interrupt", &json!({"session": sid}));
    assert_eq!(res["ok"], true, "{res}");
    assert!(before.iter().any(|f| f["type"] == "turn.interrupted"));
    assert!(
        before
            .iter()
            .any(|f| f["type"] == "turn.finished" && f["data"]["status"] == "interrupted")
    );
    assert!(before.iter().any(|f| f["type"] == "session.state"
        && f["data"] == json!({"state": "completed", "reason": "interrupted"})));
    let last = env.last_state(&sid);
    assert_eq!(last["state"], "completed");
    assert_eq!(last["reason"], "interrupted");
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

#[test]
fn a_full_run_slot_queues_the_next_session_until_it_frees() {
    let env = Env::new("max_workers = 1");
    let (mut child, mut client) = stdio(&env, Hold::Long);
    let first = client.create(&env, Some("one"));
    client.until("first turn", is_event(&first, "turn.started"));
    let second = client.create(&env, Some("two"));
    let row = client.row(&second);
    assert_eq!(row["scheduled"], true);
    assert_eq!(row["state"], "created");
    assert_eq!(row["queued"], 1);

    let mark = client.seen.len();
    client.ok("session.interrupt", &json!({"session": first}));
    client.since(mark, "second turn", is_event(&second, "turn.started"));
    let row = client.row(&second);
    assert_eq!(row["scheduled"], false);
    assert_eq!(row["state"], "running");

    client.close_stdin();
    assert!(wait_exit(&mut child).success());
    assert_eq!(env.last_state(&second)["reason"], "interrupted");
}

#[test]
fn the_live_worker_cap_stops_an_idle_worker() {
    let env = Env::new("max_live_workers = 1\nworker_idle_s = 600");
    let (mut child, mut client) = stdio(&env, Hold::None);
    let first = client.create(&env, Some("one"));
    client.until("first turn end", is_event(&first, "turn.finished"));
    let first_worker = worker_pid(child.id(), &first, None);
    let second = client.create(&env, Some("two"));
    client.until("second turn end", is_event(&second, "turn.finished"));
    wait_gone(first_worker);
    assert!(children(child.id()).len() <= 1);
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

#[test]
fn an_unanswered_interrupt_kills_the_worker_and_records_the_turn() {
    let env = Env::new("");
    let (mut child, mut client) = stdio(&env, Hold::Long);
    let sid = client.create(&env, Some("go"));
    client.until("turn start", is_event(&sid, "turn.started"));
    let worker = worker_pid(child.id(), &sid, None);
    stepping(worker);
    client.ok("session.attach", &json!({"session": sid}));
    signal(worker, Signal::SIGSTOP);
    let started = Instant::now();
    let (res, before) = client.call("session.interrupt", &json!({"session": sid}));
    assert_eq!(res["ok"], true, "{res}");
    assert!(started.elapsed() >= KILL_AFTER);
    assert!(before.iter().any(|f| f["type"] == "turn.interrupted"));
    let finished = before
        .iter()
        .find(|f| f["type"] == "turn.finished")
        .expect("turn end");
    assert_eq!(finished["data"]["status"], "interrupted");
    assert_eq!(finished["data"]["turn"], 1);
    wait_gone(worker);
    let last = env.last_state(&sid);
    assert_eq!(last["state"], "completed");
    assert_eq!(last["reason"], "interrupted");
    assert_eq!(last["status"], "interrupted");
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

#[test]
fn workers_exit_when_their_supervisor_dies() {
    let env = Env::new("max_workers = 2");
    let (mut child, mut client) = stdio(&env, Hold::Long);
    let first = client.create(&env, Some("one"));
    let second = client.create(&env, Some("two"));
    client.all_started(&[&first, &second]);
    let workers = [
        worker_pid(child.id(), &first, None),
        worker_pid(child.id(), &second, None),
    ];
    for pid in workers {
        stepping(pid);
    }
    child.kill().expect("kill the supervisor");
    let _ = child.wait();
    for pid in workers {
        wait_gone(pid);
    }
    assert_eq!(env.last_state(&first)["state"], "running");
    assert_eq!(env.last_state(&second)["state"], "running");
}

#[test]
fn workers_and_their_tool_processes_run_at_oom_score_adj_1000() {
    let env = Env::new("");
    let tokens = Tokens {
        input: 10,
        output: 4,
        ..Tokens::default()
    };
    let shell =
        json!({"command": "cat /proc/self/oom_score_adj /proc/$PPID/oom_score_adj"}).to_string();
    let call = Block::call("s1", "shell", &[&shell]);
    env.fake
        .push(Reply::sse(anthropic_stream(&[call], "tool_use", tokens)));
    let (mut child, mut client) = stdio_unready(&env, Hold::None, Stdio::piped());
    let lines = log_lines(&mut child);
    client.hello(None);
    let sid = client.create(&env, Some("go"));
    let (result, _) = client.until("the shell result", is_event(&sid, "tool.finished"));
    assert_eq!(
        result["data"],
        json!({"call_id": "s1", "ok": true, "result": "1000\n1000\n[exit code: 0]"})
    );
    let (finished, _) = client.until("the turn end", is_event(&sid, "turn.finished"));
    assert_eq!(finished["data"]["status"], "completed");
    let own = fs::read_to_string("/proc/self/oom_score_adj").expect("the test's value");
    let supervisor = fs::read_to_string(format!("/proc/{}/oom_score_adj", child.id()))
        .expect("the supervisor's value");
    assert_eq!(supervisor, own);
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
    let refused: Vec<String> = lines
        .iter()
        .filter(|line| line.contains("cannot set oom_score_adj"))
        .collect();
    assert_eq!(refused, Vec::<String>::new());
}

#[test]
fn stdin_end_interrupts_running_turns_and_exits_0() {
    let env = Env::new("");
    let (mut child, mut client) = stdio(&env, Hold::Long);
    let sid = client.create(&env, Some("go"));
    client.until("turn start", is_event(&sid, "turn.started"));
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
    let last = env.last_state(&sid);
    assert_eq!(last["state"], "completed");
    assert_eq!(last["reason"], "interrupted");
}

#[test]
fn a_signal_to_stdio_interrupts_running_turns_and_exits_0() {
    let env = Env::new("");
    let (mut child, mut client) = stdio(&env, Hold::Long);
    let sid = client.create(&env, Some("go"));
    client.until("turn start", is_event(&sid, "turn.started"));
    signal(child.id(), Signal::SIGTERM);
    let frames = client.drain();
    assert!(wait_exit(&mut child).success());
    assert!(finished_with(&frames, &sid, "interrupted"), "{frames:#?}");
    assert_eq!(env.last_state(&sid)["reason"], "interrupted");
}

#[test]
fn a_stdio_client_that_stops_reading_makes_the_supervisor_exit_1() {
    let env = Env::new("outbound_queue_bytes = 1");
    let mut child = env
        .command("stdio", Hold::None)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("stdio starts");
    let _unread = child.stdout.take();
    let mut stdin = child.stdin.take().expect("stdin");
    let hello = json!({"v": 1, "kind": "req", "id": "h", "type": "hello", "data": {"proto": [1]}});
    let _ = writeln!(stdin, "{hello}");
    for i in 0..5000 {
        let list = json!({"v": 1, "kind": "req", "id": format!("l{i}"), "type": "session.list",
                          "data": {}});
        if writeln!(stdin, "{list}").is_err() {
            break;
        }
    }
    let status = wait_exit(&mut child);
    assert_eq!(status.code(), Some(1));
}

#[test]
fn ending_a_parent_ends_its_children() {
    let env = Env::new("max_workers = 2");
    let (mut child, mut client) = stdio(&env, Hold::Long);
    let parent = client.create(&env, Some("parent"));
    let created = client.ok(
        "session.create",
        &json!({"cwd": env.work(), "parent": parent, "input": "child"}),
    );
    let kid = created["session"].as_str().expect("id").to_owned();
    client.all_started(&[&parent, &kid]);
    let rows = client.ok("session.list", &json!({"parent": parent}))["sessions"].clone();
    assert_eq!(rows.as_array().map(Vec::len), Some(1));
    assert_eq!(client.row(&parent)["children"], 1);
    let ended = client.ok("session.end", &json!({"session": parent}));
    assert_eq!(ended, json!({"skipped": []}));
    assert_eq!(env.last_state(&parent)["state"], "killed");
    assert_eq!(env.last_state(&kid)["state"], "killed");
    let error = client.error(
        "session.create",
        &json!({"cwd": env.work(), "parent": parent}),
    );
    assert_eq!(error["reason"], "ended");
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

/// A root session with two children and an unrelated root session. The
/// second child's context item is then replaced by a line that is not
/// JSON and its lock file removed, so a start scan leaves it out of the
/// index. Returns the root, the readable child, the unreadable one and the
/// unrelated root.
fn tree_with_an_unreadable_child(env: &Env) -> [String; 4] {
    let (mut child, mut client) = stdio(env, Hold::None);
    let root = client.create(env, None);
    let [kid, unreadable] = [(); 2].map(|()| {
        let created = client.ok(
            "session.create",
            &json!({"cwd": env.work(), "parent": root}),
        );
        created["session"].as_str().expect("id").to_owned()
    });
    let other = client.create(env, None);
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
    let path = env.transcript(&unreadable);
    let text = fs::read_to_string(&path).expect("transcript");
    let header = text.lines().next().expect("header");
    fs::write(&path, format!("{header}\nnot json\n")).expect("transcript");
    fs::remove_file(env.state().join("sessions").join(&unreadable).join("lock"))
        .expect("lock file");
    [root, kid, unreadable, other]
}

/// The names and contents of the entries of a session directory, sorted;
/// a directory's contents are empty.
fn session_files(env: &Env, sid: &str) -> Vec<(String, Vec<u8>)> {
    let dir = env.state().join("sessions").join(sid);
    let mut files: Vec<_> = fs::read_dir(dir)
        .expect("session dir")
        .map(|entry| {
            let entry = entry.expect("entry");
            let name = entry.file_name().into_string().expect("utf-8");
            let is_file = entry.file_type().expect("file type").is_file();
            let bytes = if is_file {
                fs::read(entry.path()).expect("file")
            } else {
                Vec::new()
            };
            (name, bytes)
        })
        .collect();
    files.sort();
    files
}

fn listed(client: &mut Client) -> BTreeSet<String> {
    client
        .list()
        .iter()
        .map(|row| row["session"].as_str().expect("id").to_owned())
        .collect()
}

#[test]
fn eviction_skips_a_tree_with_an_unreadable_member() {
    let env = Env::new("max_store_bytes = 1");
    let [root, kid, unreadable, other] = tree_with_an_unreadable_child(&env);
    let before = session_files(&env, &unreadable);

    let (mut child, mut client) = stdio(&env, Hold::None);
    assert_eq!(listed(&mut client), BTreeSet::from([root, kid]));
    assert!(!env.state().join("sessions").join(&other).exists());
    assert_eq!(session_files(&env, &unreadable), before);
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

#[test]
fn delete_leaves_an_unreadable_member_untouched() {
    let env = Env::new("");
    let [root, kid, unreadable, other] = tree_with_an_unreadable_child(&env);
    let before = session_files(&env, &unreadable);

    let (mut child, mut client) = stdio(&env, Hold::None);
    for sid in [&root, &kid] {
        client.ok("session.attach", &json!({"session": sid}));
    }
    let (res, frames) = client.call("session.delete", &json!({"session": root}));
    assert_eq!(res["ok"], true, "{res}");
    let deleted: BTreeSet<&str> = frames
        .iter()
        .filter(|f| f["type"] == "session.deleted")
        .map(|f| f["sid"].as_str().expect("sid"))
        .collect();
    assert_eq!(deleted, BTreeSet::from([root.as_str(), kid.as_str()]));
    assert_eq!(listed(&mut client), BTreeSet::from([other]));
    for sid in [&root, &kid] {
        assert!(!env.state().join("sessions").join(sid).exists());
    }
    assert_eq!(session_files(&env, &unreadable), before);
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

#[test]
fn ending_a_root_leaves_an_unreadable_member_untouched() {
    let env = Env::new("");
    let [root, kid, unreadable, _] = tree_with_an_unreadable_child(&env);
    let before = session_files(&env, &unreadable);

    let (mut child, mut client) = stdio(&env, Hold::None);
    let ended = client.ok("session.end", &json!({"session": root}));
    assert_eq!(ended, json!({"skipped": []}));
    assert_eq!(env.last_state(&root)["state"], "killed");
    assert_eq!(env.last_state(&kid)["state"], "killed");
    assert_eq!(session_files(&env, &unreadable), before);
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

#[test]
fn serve_over_websocket_and_one_supervisor_per_state_directory() {
    let env = Env::new("");
    let (mut child, addr, token) = serve(&env, Hold::None);
    let mut client = Client::ws(&addr);
    client.hello(Some(&token));
    let sid = client.create(&env, Some("hi"));
    let (finished, _) = client.until("turn end", is_event(&sid, "turn.finished"));
    assert_eq!(finished["data"]["status"], "completed");
    assert_eq!(client.row(&sid)["state"], "completed");
    assert_eq!(
        client.ok("session.end", &json!({"session": sid})),
        json!({"skipped": []})
    );
    client.ok("session.delete", &json!({"session": sid}));
    assert!(client.list().is_empty());

    let second = env
        .command("serve", Hold::None)
        .args(["--listen", "127.0.0.1:0"])
        .stderr(Stdio::null())
        .status()
        .expect("second serve runs");
    assert_eq!(second.code(), Some(2));
    let stdio = env
        .command("stdio", Hold::None)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("stdio runs");
    assert_eq!(stdio.code(), Some(2));

    signal(child.id(), Signal::SIGTERM);
    assert!(wait_exit(&mut child).success());
}

#[test]
fn sigterm_stops_serve_and_leaves_running_turns_to_resume() {
    let env = Env::new("");
    let (mut child, addr, token) = serve(&env, Hold::Long);
    let mut client = Client::ws(&addr);
    client.hello(Some(&token));
    let sid = client.create(&env, Some("go"));
    client.until("turn start", is_event(&sid, "turn.started"));
    let worker = worker_pid(child.id(), &sid, None);
    signal(child.id(), Signal::SIGTERM);
    assert!(wait_exit(&mut child).success());
    wait_gone(worker);
    assert_eq!(env.last_state(&sid)["state"], "running");
}

#[test]
fn an_idle_worker_exits_after_worker_idle_s() {
    let env = Env::new("worker_idle_s = 1");
    let (mut child, mut client) = stdio(&env, Hold::None);
    let sid = client.create(&env, Some("hi"));
    client.until("turn end", is_event(&sid, "turn.finished"));
    poll("the idle worker's exit", || {
        (!has_worker(child.id(), &sid)).then_some(())
    });
    let sent = client.ok("session.send", &json!({"session": sid, "text": "again"}));
    assert_eq!(sent, json!({"queued": false}));
    let (finished, _) = client.until("turn 2 end", is_event(&sid, "turn.finished"));
    assert_eq!(finished["data"]["turn"], 2);
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

/// The key variable of the `unset` profile.
const KEY_VAR: &str = "CTX_AGENT_TEST_PROFILE_KEY";

/// A profile whose key comes from [`KEY_VAR`]. A turn bound to it under a
/// supervisor started without the variable fails `provider_unavailable`
/// before its first step.
fn unset_profile() -> String {
    format!(
        "[providers.unset]\ndialect = \"anthropic\"\nbase_url = \"http://127.0.0.1:9\"\n\
         default_model = \"unset-model\"\napi_key_env = \"{KEY_VAR}\"\n"
    )
}

/// A session bound to the `unset` profile, created under a `stdio` process
/// that has [`KEY_VAR`]; then a `stdio` process without it, whose log
/// lines the test reads, and its client, attached to the session.
fn stdio_unset(env: &Env) -> (Child, Client, Receiver<String>, String) {
    let mut command = env.command("stdio", Hold::None);
    command.env(KEY_VAR, "sk-test");
    let (mut child, mut client) = stdio_from(command);
    client.hello(None);
    let created = client.ok(
        "session.create",
        &json!({"cwd": env.work(), "provider": "unset"}),
    );
    let sid = created["session"].as_str().expect("session id").to_owned();
    client.close_stdin();
    assert!(wait_exit(&mut child).success());

    let mut command = env.command("stdio", Hold::None);
    command.stderr(Stdio::piped()).env_remove(KEY_VAR);
    let (mut child, mut client) = stdio_from(command);
    let lines = log_lines(&mut child);
    client.hello(None);
    client.ok("session.attach", &json!({"session": sid}));
    (child, client, lines, sid)
}

/// The bytes of the transcript of `sid` the supervisor's next row read
/// covers, from its log line.
fn row_read(lines: &Receiver<String>, sid: &str) -> (u64, u64) {
    let needle = format!("session {sid}: read bytes ");
    let line = log_line(lines, &needle);
    let (_, range) = line.split_once(&needle).expect("the read");
    let (from, rest) = range.split_once(" to ").expect("a range");
    let to = rest.split_whitespace().next().expect("an end");
    (
        from.parse().expect("an offset"),
        to.parse().expect("an offset"),
    )
}

fn transcript_len(env: &Env, sid: &str) -> u64 {
    fs::metadata(env.transcript(sid)).expect("transcript").len()
}

/// The `session.list` row of `sid` without `updated`, which differs between
/// a row read on from its fold position and the row of a start scan.
fn row_without_updated(client: &mut Client, sid: &str) -> Value {
    let mut row = client.row(sid);
    row.as_object_mut().expect("a row").remove("updated");
    row
}

/// The row a fresh `stdio` process builds for `sid` at its start scan,
/// without `updated`.
fn start_scan_row(env: &Env, sid: &str) -> Value {
    let (mut child, mut client) = stdio(env, Hold::None);
    let row = row_without_updated(&mut client, sid);
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
    row
}

#[test]
fn each_turn_end_folds_the_row_and_the_exit_reread_reads_only_what_follows() {
    let env = Env::with_tables("", "worker_idle_s = 2", &unset_profile());
    let (mut child, mut client, lines, sid) = stdio_unset(&env);
    let mut end = None;
    for (turn, size) in [(1u64, 100usize), (2, 50_000), (3, 300_000)] {
        let mark = client.seen.len();
        client.ok(
            "session.send",
            &json!({"session": sid, "text": "x".repeat(size)}),
        );
        let finished = client.since(mark, "the turn end", is_event(&sid, "turn.finished"));
        assert_eq!(finished["data"]["error"]["kind"], "provider_unavailable");
        let (from, to) = row_read(&lines, &sid);
        if let Some(end) = end {
            assert_eq!(from, end, "turn {turn} reads on from the last turn end");
        }
        assert_eq!(to, transcript_len(&env, &sid), "turn {turn}");
        end = Some(to);
        let last_item = env
            .records(&sid)
            .iter()
            .filter_map(|r| r["id"].as_u64())
            .max()
            .expect("an item");
        let row = client.row(&sid);
        assert_eq!(
            [
                &row["state"],
                &row["reason"],
                &row["turns"],
                &row["last_item"],
                &row["queued"]
            ],
            [
                &json!("failed"),
                &json!("provider_unavailable"),
                &json!(turn),
                &json!(last_item),
                &json!(0)
            ],
            "turn {turn}: {row}"
        );
    }
    poll("the idle worker's exit", || {
        (!has_worker(child.id(), &sid)).then_some(())
    });
    let (from, to) = row_read(&lines, &sid);
    assert_eq!(
        Some(from),
        end,
        "the exit reread reads on from the last turn end"
    );
    assert_eq!(to, transcript_len(&env, &sid));
    let after_exit = row_without_updated(&mut client, &sid);
    let states: Vec<&Value> = client
        .seen
        .iter()
        .filter(|f| is_event(&sid, "session.state")(f))
        .map(|f| &f["data"])
        .collect();
    assert!(
        states.windows(2).all(|pair| pair[0] != pair[1]),
        "one session.state per change: {states:?}"
    );
    assert_eq!(
        states.last(),
        Some(&&json!({"state": "failed", "reason": "provider_unavailable"}))
    );
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
    assert_eq!(start_scan_row(&env, &sid), after_exit);
}

#[test]
fn the_crash_reread_reads_on_from_the_last_turn_end() {
    let env = Env::with_tables("", "", &unset_profile());
    let (mut child, mut client, lines, sid) = stdio_unset(&env);
    let mark = client.seen.len();
    client.ok("session.send", &json!({"session": sid, "text": "go"}));
    client.since(mark, "the turn end", is_event(&sid, "turn.finished"));
    let (_, end) = row_read(&lines, &sid);
    assert_eq!(end, transcript_len(&env, &sid));
    let worker = worker_pid(child.id(), &sid, None);
    client.ok(
        "session.update",
        &json!({"session": sid, "title": "renamed"}),
    );
    signal(worker, Signal::SIGKILL);
    client.until("engine.died", is_event(&sid, "engine.died"));
    let (from, to) = row_read(&lines, &sid);
    assert_eq!(from, end);
    assert!(to > end, "the update's record follows the turn end");
    assert_eq!(to, transcript_len(&env, &sid));
    let after_crash = row_without_updated(&mut client, &sid);
    assert_eq!(after_crash["title"], "renamed");
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
    assert_eq!(start_scan_row(&env, &sid), after_crash);
}

/// Waits for a worker of `sid` under `supervisor` without pausing between
/// looks, and stops it with SIGSTOP as soon as it appears.
fn stop_new_worker(supervisor: u32, sid: &str) -> u32 {
    let deadline = Instant::now() + WAIT;
    loop {
        let found = children(supervisor)
            .into_iter()
            .find(|(_, args)| is_worker_of(args, sid));
        if let Some((pid, _)) = found {
            signal(pid, Signal::SIGSTOP);
            return pid;
        }
        assert!(
            Instant::now() < deadline,
            "no worker of {sid} within {WAIT:?}"
        );
    }
}

#[test]
fn an_end_waits_out_a_short_hold_on_its_target_lock() {
    let env = Env::new("");
    let (mut child, mut client) = stdio(&env, Hold::None);
    let sid = client.create(&env, None);
    let lock = env.hold_lock(&sid);
    let release = thread::spawn(move || {
        thread::sleep(Duration::from_millis(20));
        drop(lock);
    });
    let ended = client.ok("session.end", &json!({"session": sid}));
    release.join().expect("release");
    assert_eq!(ended, json!({"skipped": []}));
    assert_eq!(client.row(&sid)["state"], "killed");
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

#[test]
fn a_worker_that_cannot_take_its_session_never_started() {
    let env = Env::new("max_workers = 1");
    let (mut child, mut client) = stdio_unready(&env, Hold::Long, Stdio::piped());
    let logs = log_lines(&mut child);
    client.hello(None);
    let first = client.create(&env, Some("one"));
    client.until("first turn", is_event(&first, "turn.started"));
    let second = client.create(&env, Some("two"));
    let lock = env.hold_lock(&second);
    let mark = client.seen.len();
    let interrupt = client.request("session.interrupt", &json!({"session": first}));
    let worker = stop_new_worker(child.id(), &second);
    let forwarded_send =
        client.request("session.send", &json!({"session": second, "text": "more"}));
    let forwarded_update =
        client.request("session.update", &json!({"session": second, "title": "t"}));
    let row = client.row(&second);
    assert_eq!(row["owned_elsewhere"], false, "{row}");
    assert!(
        !logs
            .try_iter()
            .any(|line| line.contains("cannot open the session")),
        "the worker answered its start before it was stopped"
    );
    signal(worker, Signal::SIGCONT);
    let res = client.since(mark, "the interrupt answer", is_res(&interrupt));
    assert_eq!(res["ok"], true, "{res}");
    for id in [&forwarded_send, &forwarded_update] {
        let res = client.since(mark, "the answer of a forwarded request", is_res(id));
        assert_eq!(res["error"]["code"], "conflict", "{res}");
        assert_eq!(res["error"]["reason"], "owned_elsewhere", "{res}");
    }
    let row = poll("the failed start", || {
        let row = client.row(&second);
        (row["scheduled"] == false && row["owned_elsewhere"] == true).then_some(row)
    });
    assert_eq!(row["state"], "created");
    let error = client.error("session.send", &json!({"session": second, "text": "again"}));
    assert_eq!(error["reason"], "owned_elsewhere");
    drop(lock);
    let sent = client.ok("session.send", &json!({"session": second, "text": "again"}));
    assert_eq!(sent, json!({"queued": false}));
    client.until("second turn", is_event(&second, "turn.started"));
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

#[test]
fn an_interrupt_left_unanswered_by_a_dead_worker_is_recorded() {
    let env = Env::new("");
    let (mut child, mut client) = stdio(&env, Hold::Long);
    let sid = client.create(&env, Some("go"));
    client.until("turn start", is_event(&sid, "turn.started"));
    let worker = worker_pid(child.id(), &sid, None);
    stepping(worker);
    client.ok("session.attach", &json!({"session": sid}));
    signal(worker, Signal::SIGSTOP);
    let started = Instant::now();
    let id = client.request("session.interrupt", &json!({"session": sid}));
    client.list();
    signal(worker, Signal::SIGKILL);
    let (res, before) = client.until("the interrupt answer", is_res(&id));
    assert_eq!(res["ok"], true, "{res}");
    assert!(started.elapsed() < KILL_AFTER);
    assert!(
        before
            .iter()
            .any(|f| f["type"] == "turn.finished" && f["data"]["status"] == "interrupted")
    );
    assert_eq!(env.last_state(&sid)["reason"], "interrupted");
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

#[test]
fn a_queued_provider_switch_is_the_binding_the_worker_starts_with() {
    let env = Env::new("max_workers = 1");
    let (mut child, mut client) = stdio(&env, Hold::Long);
    let first = client.create(&env, Some("one"));
    client.until("first turn", is_event(&first, "turn.started"));
    let second = client.create(&env, None);
    let sent = client.ok(
        "session.send",
        &json!({"session": second, "text": "switch", "provider": "keyed"}),
    );
    assert_eq!(sent, json!({"queued": true, "position": 1}));
    let mark = client.seen.len();
    client.ok("session.interrupt", &json!({"session": first}));
    client.since(mark, "second turn", is_event(&second, "turn.started"));
    let row = client.row(&second);
    assert_eq!(row["state"], "running");
    assert_eq!(row["provider"], "keyed");
    assert_eq!(row["model"], "keyed-model");
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

#[test]
fn a_send_is_checked_against_the_queued_switches_before_it() {
    let env = Env::with_tables(
        "",
        "max_workers = 1",
        "[providers.fake.models.\"narrow-*\"]\nefforts = [\"low\"]\n",
    );
    let (mut child, mut client) = stdio(&env, Hold::Long);
    let first = client.create(&env, Some("one"));
    client.until("first turn", is_event(&first, "turn.started"));
    let high = |sid: &str| json!({"session": sid, "text": "high", "effort": "high"});

    let wide = client.create(&env, None);
    client.ok(
        "session.send",
        &json!({"session": wide, "text": "switch", "model": "narrow-model"}),
    );
    let error = client.error("session.send", &high(&wide));
    assert_eq!(error["code"], "invalid");
    assert!(
        error["message"]
            .as_str()
            .is_some_and(|m| m.contains("narrow-model does not accept effort high")),
        "{error}"
    );

    let created = client.ok(
        "session.create",
        &json!({"cwd": env.work(), "model": "narrow-model"}),
    );
    let narrow = created["session"].as_str().expect("session id").to_owned();
    client.ok(
        "session.send",
        &json!({"session": narrow, "text": "switch", "model": "fake-model"}),
    );
    let sent = client.ok("session.send", &high(&narrow));
    assert_eq!(sent, json!({"queued": true, "position": 2}));
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

#[test]
fn child_sessions_are_capped() {
    let env = Env::new("max_depth = 1\nmax_live_children = 1");
    let (mut child, mut client) = stdio(&env, Hold::None);
    let parent = client.create(&env, None);
    let created = client.ok(
        "session.create",
        &json!({"cwd": env.work(), "parent": parent}),
    );
    let kid = created["session"].as_str().expect("id").to_owned();
    let error = client.error(
        "session.create",
        &json!({"cwd": env.work(), "parent": parent}),
    );
    assert_eq!(error["code"], "denied");
    assert_eq!(error["reason"], "at_capacity");
    assert!(
        error["message"]
            .as_str()
            .is_some_and(|m| m.contains("max_live_children"))
    );
    let error = client.error("session.create", &json!({"cwd": env.work(), "parent": kid}));
    assert!(
        error["message"]
            .as_str()
            .is_some_and(|m| m.contains("max_depth"))
    );
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

#[test]
fn the_listener_refuses_upgrades_over_max_connections() {
    let env = Env::new("max_connections = 1");
    let (mut child, addr, token) = serve(&env, Hold::None);
    let mut first = Client::ws(&addr);
    first.hello(Some(&token));
    let (_, _, upgraded) = ws_upgrade(&addr);
    assert_eq!(upgraded, Err(upgrade::ResponseError::Status(503)));
    first.list();
    signal(child.id(), Signal::SIGTERM);
    assert!(wait_exit(&mut child).success());
}

#[test]
fn an_interrupt_whose_kill_record_fails_is_answered_with_the_error() {
    if nix::unistd::geteuid().is_root() {
        return;
    }
    let env = Env::new("");
    let (mut child, mut client) = stdio(&env, Hold::Long);
    let sid = client.create(&env, Some("go"));
    client.until("turn start", is_event(&sid, "turn.started"));
    let worker = worker_pid(child.id(), &sid, None);
    stepping(worker);
    client.ok("session.attach", &json!({"session": sid}));
    signal(worker, Signal::SIGSTOP);
    let transcript = env.transcript(&sid);
    fs::set_permissions(&transcript, fs::Permissions::from_mode(0o400)).expect("chmod");
    let error = client.error("session.interrupt", &json!({"session": sid}));
    assert_eq!(error["code"], "internal", "{error}");
    wait_gone(worker);
    fs::set_permissions(&transcript, fs::Permissions::from_mode(0o600)).expect("chmod");
    assert_eq!(env.last_state(&sid)["state"], "running");
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

#[test]
fn an_end_whose_kill_record_fails_is_answered_with_the_error() {
    if nix::unistd::geteuid().is_root() {
        return;
    }
    let env = Env::new("");
    let (mut child, mut client) = stdio(&env, Hold::Long);
    let sid = client.create(&env, Some("go"));
    client.until("turn start", is_event(&sid, "turn.started"));
    let worker = worker_pid(child.id(), &sid, None);
    stepping(worker);
    client.ok("session.attach", &json!({"session": sid}));
    signal(worker, Signal::SIGSTOP);
    let transcript = env.transcript(&sid);
    fs::set_permissions(&transcript, fs::Permissions::from_mode(0o400)).expect("chmod");
    let error = client.error("session.end", &json!({"session": sid}));
    assert_eq!(error["code"], "internal", "{error}");
    wait_gone(worker);
    fs::set_permissions(&transcript, fs::Permissions::from_mode(0o600)).expect("chmod");
    assert_eq!(env.last_state(&sid)["state"], "running");
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

#[test]
fn an_end_whose_target_record_fails_leaves_the_target_waiting_to_run() {
    if nix::unistd::geteuid().is_root() {
        return;
    }
    let env = Env::new("max_workers = 1");
    let (mut child, mut client) = stdio(&env, Hold::Long);
    let first = client.create(&env, Some("one"));
    client.until("first turn", is_event(&first, "turn.started"));
    let second = client.create(&env, Some("two"));
    assert_eq!(client.row(&second)["scheduled"], true);
    let transcript = env.transcript(&second);
    fs::set_permissions(&transcript, fs::Permissions::from_mode(0o400)).expect("chmod");
    let error = client.error("session.end", &json!({"session": second}));
    assert_eq!(error["code"], "internal", "{error}");
    fs::set_permissions(&transcript, fs::Permissions::from_mode(0o600)).expect("chmod");
    let row = client.row(&second);
    assert_eq!(row["state"], "created");
    assert_eq!(row["scheduled"], true);
    let mark = client.seen.len();
    client.ok("session.interrupt", &json!({"session": first}));
    client.since(mark, "second turn", is_event(&second, "turn.started"));
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

#[test]
fn stdin_end_still_delivers_what_is_queued_before_exit() {
    let env = Env::new("");
    let (mut child, mut client) = stdio_unready(&env, Hold::Long, Stdio::inherit());
    client.request("hello", &hello_data());
    let create = client.request("session.create", &json!({"cwd": env.work(), "input": "go"}));
    client.close_stdin();
    let frames = client.drain();
    assert!(wait_exit(&mut child).success());
    let created = frames
        .iter()
        .find(|f| is_res(&create)(f))
        .expect("the create response");
    assert_eq!(created["ok"], true, "{created}");
    let sid = created["data"]["session"].as_str().expect("session id");
    assert!(finished_with(&frames, sid, "interrupted"), "{frames:#?}");
}

#[test]
fn stdin_end_with_a_stopped_worker_records_the_interrupt_and_exits_0() {
    let env = Env::new("");
    let (mut child, mut client) = stdio(&env, Hold::Long);
    let sid = client.create(&env, Some("go"));
    client.until("turn start", is_event(&sid, "turn.started"));
    let worker = worker_pid(child.id(), &sid, None);
    stepping(worker);
    client.ok("session.attach", &json!({"session": sid}));
    signal(worker, Signal::SIGSTOP);
    let closed = Instant::now();
    client.close_stdin();
    let frames = client.drain();
    assert!(wait_exit(&mut child).success());
    assert!(closed.elapsed() < Duration::from_secs(10));
    assert!(finished_with(&frames, &sid, "interrupted"), "{frames:#?}");
    let last = env.last_state(&sid);
    assert_eq!(last["state"], "completed");
    assert_eq!(last["reason"], "interrupted");
}

#[test]
fn a_worker_that_cannot_be_spawned_keeps_its_place_and_starts_later() {
    if nix::unistd::geteuid().is_root() {
        return;
    }
    let env = Env::new("");
    let (mut child, mut client) = stdio(&env, Hold::None);
    let sid = client.create(&env, None);
    let nproc = set_nproc(child.id(), "1");
    let sent = client.ok("session.send", &json!({"session": sid, "text": "hi"}));
    assert_eq!(sent, json!({"queued": true, "position": 1}));
    assert_eq!(client.row(&sid)["scheduled"], true);
    set_nproc(child.id(), &nproc);
    let (finished, _) = client.until("the turn end", is_event(&sid, "turn.finished"));
    assert_eq!(finished["data"]["status"], "completed");
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

#[test]
fn a_run_queue_entry_starts_ahead_of_input_queued_after_it() {
    let env = Env::new("max_workers = 1");
    let (mut child, mut client) = stdio(&env, Hold::Long);
    let first = client.create(&env, Some("one"));
    client.until("first turn", is_event(&first, "turn.started"));
    let second = client.create(&env, Some("two"));
    assert_eq!(client.row(&second)["scheduled"], true);
    let sent = client.ok("session.send", &json!({"session": first, "text": "again"}));
    assert_eq!(sent, json!({"queued": true, "position": 1}));
    let mark = client.seen.len();
    client.ok("session.interrupt", &json!({"session": first}));
    client.since(mark, "second turn", is_event(&second, "turn.started"));
    let frames = &client.seen[mark..];
    assert!(
        !frames.iter().any(is_event(&first, "turn.started")),
        "{frames:#?}"
    );
    let mark = client.seen.len();
    client.ok("session.interrupt", &json!({"session": second}));
    let started = client.since(mark, "first turn 2", is_event(&first, "turn.started"));
    assert_eq!(started["data"]["turn"], 2);
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

#[test]
fn input_for_an_idle_worker_without_a_free_slot_stops_it_and_queues() {
    let env = Env::new("max_workers = 1\nworker_idle_s = 600");
    let (mut child, mut client) = stdio(&env, Hold::Long);
    let first = client.create(&env, Some("one"));
    client.until("first turn", is_event(&first, "turn.started"));
    let first_worker = worker_pid(child.id(), &first, None);
    client.ok("session.interrupt", &json!({"session": first}));
    let mark = client.seen.len();
    let second = client.create(&env, Some("two"));
    client.since(mark, "second turn", is_event(&second, "turn.started"));
    let sent = client.ok("session.send", &json!({"session": first, "text": "again"}));
    assert_eq!(sent, json!({"queued": true, "position": 1}));
    wait_gone(first_worker);
    assert_eq!(client.row(&first)["scheduled"], true);
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

/// The events of `sid` among `frames`, in order.
fn session_events<'a>(frames: &'a [Value], sid: &str) -> Vec<&'a Value> {
    frames
        .iter()
        .filter(|f| f["kind"] == "event" && f["sid"] == sid)
        .collect()
}

fn seq_of(frame: &Value) -> u64 {
    frame["seq"].as_u64().expect("seq")
}

fn id_of(item: &Value) -> u64 {
    item["id"].as_u64().expect("item id")
}

/// The item ids of the session's active segment, in file order.
fn transcript_items(env: &Env, sid: &str) -> Vec<u64> {
    env.records(sid)
        .iter()
        .filter(|r| {
            matches!(
                r["k"].as_str(),
                Some("user" | "assistant" | "tool_result" | "compaction")
            )
        })
        .map(id_of)
        .collect()
}

/// Every history item from the start, read in pages of `limit_bytes`,
/// with the first page's response.
fn history_pages(client: &mut Client, sid: &str, limit_bytes: u32) -> (Vec<Value>, Value) {
    let request = |after: u64| json!({"session": sid, "after": after, "limit_bytes": limit_bytes});
    let first = client.ok("session.history", &request(0));
    let mut page = first.clone();
    let mut items: Vec<Value> = Vec::new();
    loop {
        let got = page["items"].as_array().expect("items").clone();
        assert!(!got.is_empty() || page["more"] == false, "{page}");
        items.extend(got);
        if page["more"] != true {
            return (items, first);
        }
        let after = items.last().map_or(0, id_of);
        page = client.ok("session.history", &request(after));
    }
}

fn ascending(ids: &[u64]) -> bool {
    ids.array_windows().all(|[a, b]| a < b)
}

/// What the events of `events` up to `seq` say the session is: its state,
/// its last turn and its last item.
fn state_at(events: &[&Value], seq: u64) -> (Value, u64, u64) {
    let mut state = json!("created");
    let (mut turn, mut last_item) = (0, 1);
    for event in events.iter().take_while(|f| seq_of(f) <= seq) {
        match event["type"].as_str() {
            Some("session.state") => state = event["data"]["state"].clone(),
            Some("turn.started") => turn = event["data"]["turn"].as_u64().expect("turn"),
            Some("item.added") => last_item = id_of(&event["data"]["item"]),
            _ => {}
        }
    }
    (state, turn, last_item)
}

/// The non-final `agent.text` deltas of `sid` in `frames`.
fn deltas<'a>(frames: &'a [Value], sid: &str) -> Vec<&'a Value> {
    let text = is_event(sid, "agent.text");
    frames
        .iter()
        .filter(|f| text(f) && f["data"].get("final").is_none())
        .collect()
}

#[test]
fn clients_attaching_mid_step_rebuild_its_text_and_deltas_off_gets_finals_only() {
    let env = Env::new("");
    let tokens = Tokens {
        input: 10,
        output: 4,
        ..Tokens::default()
    };
    let mut frames = anthropic_stream(
        &[Block::text(&["alpha ", "beta ", "gamma ", "delta"])],
        "end_turn",
        tokens,
    );
    for at in [6, 5, 4] {
        frames.insert(at, Frame::pause(Duration::from_millis(400)));
    }
    env.fake.push(Reply::sse(frames));
    let (mut child, addr, token) = serve(&env, Hold::None);
    let mut watcher = Client::ws(&addr);
    watcher.hello(Some(&token));
    let mut quiet = Client::ws(&addr);
    let mut data = hello_data();
    data["token"] = json!(token);
    data["deltas"] = json!(false);
    quiet.ok("hello", &data);
    let sid = watcher.create(&env, None);
    quiet.ok("session.attach", &json!({"session": sid}));
    watcher.ok("session.send", &json!({"session": sid, "text": "go"}));

    let delta_of = |text: &'static str| {
        let sid = sid.clone();
        move |f: &Value| is_event(&sid, "agent.text")(f) && f["data"]["text"] == text
    };
    watcher.until("the first delta", delta_of("alpha "));
    let mut first = Client::ws(&addr);
    first.hello(Some(&token));
    let one = first.ok("session.attach", &json!({"session": sid}));
    watcher.until("the second delta", delta_of("beta "));
    let mut second = Client::ws(&addr);
    second.hello(Some(&token));
    let two = second.ok("session.attach", &json!({"session": sid}));

    let whole = "alpha beta gamma delta";
    for (client, snapshot) in [(&mut first, one), (&mut second, two)] {
        let inflight = &snapshot["inflight"];
        assert_eq!(inflight["step"], 1, "{snapshot}");
        assert_eq!(inflight["text_omitted"], 0);
        let shown = inflight["text"].as_str().expect("text").to_owned();
        assert!(!shown.is_empty() && whole.starts_with(&shown), "{shown:?}");
        let (added, before) = client.until("the assistant item", |f| {
            is_event(&sid, "item.added")(f) && f["data"]["item"]["kind"] == "assistant"
        });
        let seq = snapshot["seq"].as_u64().expect("seq");
        let later = deltas(&before, &sid);
        assert!(later.iter().all(|f| seq_of(f) > seq));
        let rebuilt: String = std::iter::once(shown.as_str())
            .chain(later.iter().filter_map(|f| f["data"]["text"].as_str()))
            .collect();
        assert_eq!(rebuilt, whole);
        assert_eq!(
            added["data"]["item"]["parts"],
            json!([{"type": "text", "text": whole}])
        );
    }

    let (_, before) = quiet.until("the assistant item", |f| {
        is_event(&sid, "item.added")(f) && f["data"]["item"]["kind"] == "assistant"
    });
    assert!(deltas(&before, &sid).is_empty());
    let finals: Vec<&Value> = before
        .iter()
        .filter(|f| is_event(&sid, "agent.text")(f))
        .map(|f| &f["data"]["text"])
        .collect();
    assert_eq!(finals, [&json!(whole)]);
    signal(child.id(), Signal::SIGTERM);
    assert!(wait_exit(&mut child).success());
}

#[test]
fn clients_attaching_mid_turn_get_every_event_and_item_once() {
    const ROUNDS: u64 = 3;
    let env = Env::new("max_connections = 8");
    let (mut child, addr, token) = serve(&env, Hold::Long);
    let mut driver = Client::ws(&addr);
    driver.hello(Some(&token));
    let sid = driver.create(&env, Some("input 1"));
    driver.until("turn 1", is_event(&sid, "turn.started"));

    let mut watchers = Vec::new();
    for round in 1..=ROUNDS {
        let sent = driver.ok(
            "session.send",
            &json!({"session": sid, "text": format!("input {}", round + 1)}),
        );
        assert_eq!(sent, json!({"queued": true, "position": 1}));
        let mut pair: Vec<Client> = (0..2)
            .map(|_| {
                let mut watcher = Client::ws(&addr);
                watcher.hello(Some(&token));
                watcher
            })
            .collect();
        let interrupt = driver.request("session.interrupt", &json!({"session": sid}));
        let attaches: Vec<String> = pair
            .iter_mut()
            .map(|w| w.request("session.attach", &json!({"session": sid})))
            .collect();
        for (mut watcher, id) in pair.into_iter().zip(attaches) {
            let (res, before) = watcher.until("the attach answer", is_res(&id));
            assert_eq!(res["ok"], true, "{res}");
            assert!(!before.iter().any(|f| f["kind"] == "event"), "{before:#?}");
            let (history, _) = history_pages(&mut watcher, &sid, 1);
            watchers.push((watcher, res["data"].clone(), history));
        }
        driver.until("the interrupt answer", is_res(&interrupt));
        driver.until("the next turn", |f| {
            is_event(&sid, "turn.started")(f) && f["data"]["turn"] == round + 1
        });
    }
    driver.ok("session.interrupt", &json!({"session": sid}));

    let all = session_events(&driver.seen, &sid);
    let end = all.last().map_or(0, |f| seq_of(f));
    assert_eq!(
        all.iter().map(|f| seq_of(f)).collect::<Vec<_>>(),
        (1..=end).collect::<Vec<_>>()
    );
    let items = transcript_items(&env, &sid);
    assert_eq!(items, (1..=ROUNDS + 2).collect::<Vec<_>>());
    for (watcher, snapshot, history) in &mut watchers {
        let from = seq_of(snapshot);
        let (state, turn, last_item) = state_at(&all, from);
        assert_eq!(snapshot["state"], state, "{snapshot}");
        assert_eq!(snapshot["turn"], turn, "{snapshot}");
        assert_eq!(snapshot["last_item"], last_item, "{snapshot}");

        watcher.until("the last event", |f| {
            f["kind"] == "event" && f["sid"] == sid && f["seq"] == end
        });
        let live = session_events(&watcher.seen, &sid);
        assert_eq!(
            live.iter().map(|f| seq_of(f)).collect::<Vec<_>>(),
            (from + 1..=end).collect::<Vec<_>>()
        );
        for event in &live {
            let index = usize::try_from(seq_of(event) - 1).expect("index");
            assert_eq!(*event, all[index]);
        }

        let added: Vec<&Value> = live
            .iter()
            .filter(|f| f["type"] == "item.added")
            .map(|f| &f["data"]["item"])
            .collect();
        let added_ids: Vec<u64> = added.iter().map(|item| id_of(item)).collect();
        assert!(ascending(&added_ids), "{added_ids:?}");
        assert!(added_ids.iter().all(|&id| id > last_item), "{added_ids:?}");
        let history_ids: Vec<u64> = history.iter().map(id_of).collect();
        assert!(ascending(&history_ids), "{history_ids:?}");
        assert_eq!(history_ids.first(), Some(&1));
        assert!(history_ids.last().is_some_and(|&id| id >= last_item));
        let union: BTreeSet<u64> = history_ids.iter().chain(&added_ids).copied().collect();
        assert_eq!(union.into_iter().collect::<Vec<_>>(), items);
        for item in added {
            if let Some(read) = history.iter().find(|h| h["id"] == item["id"]) {
                assert_eq!(read, item);
            }
        }
    }
    signal(child.id(), Signal::SIGTERM);
    assert!(wait_exit(&mut child).success());
}

#[test]
fn a_large_attachment_reaches_watchers_without_its_data() {
    const BYTES: usize = (4 << 20) - 1;
    let env = Env::new("outbound_queue_bytes = 65536");
    let (mut child, addr, token) = serve(&env, Hold::None);
    let mut sender = Client::ws(&addr);
    sender.hello(Some(&token));
    let sid = sender.create(&env, None);
    let mut watcher = Client::ws(&addr);
    watcher.hello(Some(&token));
    watcher.ok("session.attach", &json!({"session": sid}));

    let encoded = "A".repeat(BYTES / 3 * 4);
    let part = json!({"type": "file", "name": "big.bin", "media_type": "application/octet-stream",
                      "data": encoded});
    for turn in 1..=2 {
        let sent = sender.ok("session.send", &json!({"session": sid, "content": [part]}));
        assert_eq!(sent, json!({"queued": false}));
        let (added, _) = watcher.until("item.added", is_event(&sid, "item.added"));
        assert_eq!(
            added["data"]["item"]["content"],
            json!([{"type": "file", "name": "big.bin", "media_type": "application/octet-stream",
                    "bytes": BYTES}])
        );
        let (finished, _) = watcher.until("turn end", is_event(&sid, "turn.finished"));
        assert_eq!(finished["data"]["turn"], turn);
    }

    for after in [1, 3] {
        let page = watcher.ok("session.history", &json!({"session": sid, "after": after}));
        assert_eq!(page["more"], true);
        let items = page["items"].as_array().expect("items");
        assert_eq!(items.len(), 1);
        let file = &items[0]["content"][0];
        assert_eq!(file["bytes"], BYTES);
        assert!(file["data"] == encoded.as_str());
    }
    let page = watcher.ok("session.history", &json!({"session": sid, "after": 4}));
    assert_eq!(page["more"], false);
    assert_eq!(page["items"][0]["kind"], "assistant");
    assert_eq!(watcher.row(&sid)["state"], "completed");
    signal(child.id(), Signal::SIGTERM);
    assert!(wait_exit(&mut child).success());
}

#[test]
fn history_pages_across_archived_segments_without_a_worker() {
    let env = Env::new("");
    let (mut child, mut client) = stdio(&env, Hold::None);
    let sid = client.create(&env, Some("one"));
    client.until("turn 1 end", is_event(&sid, "turn.finished"));
    for text in ["two", "three"] {
        client.ok("session.send", &json!({"session": sid, "text": text}));
        client.until("turn end", is_event(&sid, "turn.finished"));
    }
    let error = client.error(
        "session.history",
        &json!({"session": "s0000000000000000dead"}),
    );
    assert_eq!(error["code"], "not_found");
    let error = client.error(
        "session.history",
        &json!({"session": sid, "limit_bytes": MOST_LIMIT_BYTES + 1}),
    );
    assert_eq!(error["code"], "invalid");
    client.ok(
        "session.history",
        &json!({"session": sid, "limit_bytes": MOST_LIMIT_BYTES}),
    );
    let (items, page) = history_pages(&mut client, &sid, 262_144);
    assert_eq!(
        items.iter().map(id_of).collect::<Vec<_>>(),
        [1, 2, 3, 4, 5, 6, 7]
    );
    assert_eq!(page["more"], false);
    assert_eq!(page["first_item"], 1);
    assert_eq!(page["last_item"], 7);
    assert_eq!(items[0]["origin"], "context");
    assert_eq!(
        items[5]["content"],
        json!([{"type": "text", "text": "three"}])
    );
    assert_eq!(items[6]["kind"], "assistant");
    let (paged, page) = history_pages(&mut client, &sid, 1);
    assert_eq!(paged, items);
    assert_eq!(page["items"].as_array().map(Vec::len), Some(1));
    assert_eq!(page["more"], true);
    client.close_stdin();
    assert!(wait_exit(&mut child).success());

    let state = StateDir::new(env.state());
    let (mut session, loaded) =
        WorkerSession::open(&state, &sid).expect("the session lock is free");
    let (last, line) = loaded
        .records
        .iter()
        .zip(&loaded.lines)
        .rev()
        .find_map(|(r, &line)| match r {
            Record::User(user) => Some((user.id, line)),
            _ => None,
        })
        .expect("a user item");
    let compaction = session
        .rewrite(
            NewCompaction {
                turn: 3,
                replaces: ItemRange { from: 2, to: 3 },
                summary: "1. Task: count.".into(),
                retained_client_messages: Vec::new(),
                trigger: CompactionTrigger::Manual,
                tokens_before: 9,
                tokens_after: 1,
                provider: "fake".into(),
                model: "fake-model".into(),
                turn_continuations: 0,
                turn_stop: None,
                turn_step: 0,
                turn_usage: Usage::default(),
            },
            vec![TailRecord::Item { id: last, line }],
        )
        .expect("rotation")
        .item;
    assert_eq!(compaction.id, 8);
    drop(session);

    let (mut child, mut client) = stdio(&env, Hold::None);
    let (items, page) = history_pages(&mut client, &sid, 262_144);
    assert_eq!(
        items.iter().map(id_of).collect::<Vec<_>>(),
        [1, 2, 3, 4, 5, 6, 7, 8]
    );
    assert_eq!(items[7]["kind"], "compaction");
    assert_eq!(items[7]["replaces"], json!({"from": 2, "to": 3}));
    assert_eq!(page["first_item"], 1);
    assert_eq!(page["last_item"], 8);
    assert!(!has_worker(child.id(), &sid));

    let session_dir = env.state().join("sessions").join(&sid);
    fs::remove_file(session_dir.join("transcript.1.jsonl")).expect("archive 1");
    let (items, page) = history_pages(&mut client, &sid, 262_144);
    assert_eq!(items.iter().map(id_of).collect::<Vec<_>>(), [1, 6, 8]);
    assert_eq!(page["first_item"], 6);
    assert_eq!(page["last_item"], 8);
    assert!(!has_worker(child.id(), &sid));
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

#[test]
fn a_reply_over_the_cap_queued_behind_a_blocked_write_keeps_the_connection() {
    const FILES: usize = 6;
    const BYTES: usize = (4 << 20) - 1;
    let env = Env::new("max_frame_bytes = 67108864");
    let (mut child, addr, token) = serve(&env, Hold::None);
    let mut sender = Client::ws(&addr);
    sender.hello(Some(&token));
    let sid = sender.create(&env, None);
    let part = json!({"type": "file", "name": "big.bin", "media_type": "application/octet-stream",
                      "data": "A".repeat(BYTES / 3 * 4)});
    for turn in 1..=FILES {
        sender.ok("session.send", &json!({"session": sid, "content": [part]}));
        sender.until("the turn end", |f| {
            is_event(&sid, "turn.finished")(f) && f["data"]["turn"] == turn
        });
    }

    let mut reader = Client::ws(&addr);
    reader.hello(Some(&token));
    reader.ok("session.attach", &json!({"session": sid}));
    reader.list_then_hold();
    let page = json!({"session": sid, "after": 1, "limit_bytes": (64 << 20) - (64 << 10)});
    let pages = [
        reader.request("session.history", &page),
        reader.request("session.history", &page),
    ];
    thread::sleep(Duration::from_millis(500));
    sender.ok("session.send", &json!({"session": sid, "text": "after"}));
    let (finished, _) = sender.until("the last turn end", is_event(&sid, "turn.finished"));
    thread::sleep(Duration::from_millis(200));
    reader.held.store(false, Ordering::SeqCst);

    // A page read after the last turn's items were appended holds them too.
    let from = reader.seen.len();
    for id in pages {
        let res = reader.since(from, "a history page", is_res(&id));
        assert_eq!(res["ok"], true);
        let items = res["data"]["items"].as_array().map_or(0, Vec::len);
        assert!(
            items == 2 * FILES || items == 2 * FILES + 2,
            "{items} items"
        );
    }
    reader.since(from, "the last turn end", |f| *f == finished);
    reader.list();
    signal(child.id(), Signal::SIGTERM);
    assert!(wait_exit(&mut child).success());
}

/// Creates a session with `input` that no connection is attached to.
fn create_unattached(client: &mut Client, env: &Env, input: &str) -> String {
    let created = client.ok(
        "session.create",
        &json!({"cwd": env.work(), "input": input, "attach": false}),
    );
    created["session"].as_str().expect("session id").to_owned()
}

#[test]
fn a_detach_cancels_an_attach_the_worker_has_not_answered() {
    let env = Env::new("");
    let (mut child, mut client) = stdio(&env, Hold::Long);
    let sid = create_unattached(&mut client, &env, "go");
    let worker = worker_pid(child.id(), &sid, None);
    stepping(worker);
    signal(worker, Signal::SIGSTOP);
    let attach = client.request("session.attach", &json!({"session": sid}));
    client.ok("session.detach", &json!({"session": sid}));
    signal(worker, Signal::SIGCONT);
    let (res, _) = client.until("the attach answer", is_res(&attach));
    assert_eq!(res["ok"], true, "{res}");
    assert_eq!(res["data"]["state"], "running");

    client.ok("session.interrupt", &json!({"session": sid}));
    assert_eq!(env.last_state(&sid)["reason"], "interrupted");
    assert!(session_events(&client.seen, &sid).is_empty());

    client.ok("session.attach", &json!({"session": sid}));
    let (_, before) = client.call("session.send", &json!({"session": sid, "text": "again"}));
    assert!(
        before
            .iter()
            .any(|f| is_event(&sid, "turn.started")(f) && f["data"]["turn"] == 2),
        "{before:#?}"
    );
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

#[test]
fn a_detach_cancels_an_attach_parked_behind_a_stopping_worker() {
    let env = Env::new("worker_idle_s = 2");
    let (mut child, mut client) = stdio(&env, Hold::None);
    let sid = create_unattached(&mut client, &env, "go");
    let worker = worker_pid(child.id(), &sid, None);
    poll("the turn end", || {
        (client.row(&sid)["state"] == "completed").then_some(())
    });
    signal(worker, Signal::SIGSTOP);
    // The idle stop reaches a worker that cannot answer; it is killed
    // KILL_AFTER later.
    thread::sleep(Duration::from_secs(3));
    let attach = client.request("session.attach", &json!({"session": sid}));
    client.ok("session.detach", &json!({"session": sid}));
    let (res, _) = client.until("the attach answer", is_res(&attach));
    assert_eq!(res["ok"], true, "{res}");
    assert_eq!(res["data"]["state"], "completed");
    wait_gone(worker);

    client.ok("session.send", &json!({"session": sid, "text": "again"}));
    poll("turn 2", || {
        let last = env.last_state(&sid);
        (last["turn"] == 2 && last["state"] == "completed").then_some(())
    });
    client.list();
    assert!(session_events(&client.seen, &sid).is_empty());
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

#[test]
fn a_worker_killed_mid_turn_is_restarted_and_resumes_the_turn() {
    let env = Env::new("");
    let (mut child, mut client) = stdio(&env, Hold::Crash);
    let sid = client.create(&env, Some("go"));
    client.until("turn start", is_event(&sid, "turn.started"));
    let worker = worker_pid(child.id(), &sid, None);
    stepping(worker);
    signal(worker, Signal::SIGKILL);
    let (died, _) = client.until("engine.died", is_event(&sid, "engine.died"));
    assert_eq!(
        died["data"],
        json!({"agent_id": sid, "attempt": 1, "detail": "worker killed by signal 9"})
    );
    let (resumed, _) = client.until("engine.resumed", is_event(&sid, "engine.resumed"));
    assert_eq!(
        resumed["data"],
        json!({"agent_id": sid, "attempt": 1, "detail": "restarted the worker"})
    );
    let (started, _) = client.until("the resumed turn", is_event(&sid, "turn.started"));
    assert_eq!(started["data"]["cause"], "resume");
    assert_eq!(started["data"]["turn"], 1);
    assert_eq!(started["data"]["inputs"], json!([2]));
    let (finished, _) = client.until("turn end", is_event(&sid, "turn.finished"));
    assert_eq!(finished["data"]["turn"], 1);
    assert_eq!(finished["data"]["status"], "completed");
    let last = env.last_state(&sid);
    assert_eq!(last["state"], "completed");
    assert_eq!(last["totals"]["turns"], 1);
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

#[test]
fn a_fourth_crash_within_ten_minutes_fails_the_session() {
    let env = Env::new("");
    let (mut child, mut client) = stdio(&env, Hold::Long);
    let sid = client.create(&env, Some("go"));
    client.until("turn start", is_event(&sid, "turn.started"));
    let worker = crash_three_times(&mut client, child.id(), &sid);
    signal(worker, Signal::SIGKILL);
    let (died, _) = client.until("the fourth engine.died", is_event(&sid, "engine.died"));
    assert_eq!(died["data"]["attempt"], 4);
    assert_eq!(attempts(&env, &sid), 3);
    let (finished, _) = client.until("the failed turn", is_event(&sid, "turn.finished"));
    assert_eq!(finished["data"]["status"], "failed");
    assert_eq!(finished["data"]["turn"], 1);
    assert_eq!(finished["data"]["error"]["kind"], "crash_loop");
    let (state, before) = client.until("the failed state", is_event(&sid, "session.state"));
    assert_eq!(
        state["data"],
        json!({"state": "failed", "reason": "crash_loop"})
    );
    assert!(!before.iter().any(is_event(&sid, "engine.resumed")));
    let last = env.last_state(&sid);
    assert_eq!(last["state"], "failed");
    assert_eq!(last["reason"], "crash_loop");
    assert_eq!(last["status"], "failed");
    assert_eq!(last["turn"], 1);
    let row = client.row(&sid);
    assert_eq!(row["state"], "failed");
    assert!(!has_worker(child.id(), &sid));
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

#[test]
fn serve_resumes_running_turns_and_pending_input_after_a_kill() {
    let env = Env::new("max_workers = 1");
    let (mut first, addr, token) = serve(&env, Hold::Long);
    let mut client = Client::ws(&addr);
    client.hello(Some(&token));
    let running = client.create(&env, Some("one"));
    client.until("turn start", is_event(&running, "turn.started"));
    let worker = worker_pid(first.id(), &running, None);
    let waiting = client.create(&env, Some("two"));
    let ended = client.create(&env, Some("three"));
    assert_eq!(client.row(&waiting)["scheduled"], true);
    client.ok("session.end", &json!({"session": ended}));
    first.kill().expect("kill the supervisor");
    let _ = first.wait();
    wait_gone(worker);
    assert_eq!(env.last_state(&running)["state"], "running");
    let ended_records = env.records(&ended).len();

    let (mut second, _, _) = serve(&env, Hold::None);
    for sid in [&running, &waiting] {
        poll("the turn end", || {
            env.last_state_or_none(sid)
                .is_some_and(|s| s["state"] == "completed")
                .then_some(())
        });
    }
    let states: Vec<Value> = env
        .records(&running)
        .into_iter()
        .filter(|r| r["k"] == "state")
        .collect();
    assert_eq!(states.len(), 2, "{states:#?}");
    assert_eq!(states[1]["state"], "completed");
    assert_eq!(states[1]["totals"]["turns"], 1);
    assert_eq!(env.records(&ended).len(), ended_records);
    assert_eq!(env.last_state(&ended)["state"], "killed");
    assert!(!has_worker(second.id(), &ended));
    signal(second.id(), Signal::SIGTERM);
    assert!(wait_exit(&mut second).success());
}

/// Kills a `stdio` supervisor while a turn of a new session holds, and
/// returns the session, its turn left open on disk with no worker.
fn leave_open_turn(env: &Env) -> String {
    let next = env.fake.requests().len() + 1;
    let (mut first, mut client) = stdio(env, Hold::Long);
    let sid = client.create(env, Some("go"));
    client.until("turn start", is_event(&sid, "turn.started"));
    let worker = worker_pid(first.id(), &sid, None);
    assert_eq!(env.fake.wait_requests(next, WAIT).len(), next);
    first.kill().expect("kill the supervisor");
    let _ = first.wait();
    wait_gone(worker);
    sid
}

#[test]
fn an_attach_under_stdio_closes_a_turn_left_open() {
    let env = Env::new("");
    let sid = leave_open_turn(&env);
    let (mut child, mut client) = stdio(&env, Hold::None);
    assert_eq!(client.row(&sid)["state"], "running");
    assert!(!has_worker(child.id(), &sid));
    let snapshot = client.ok("session.attach", &json!({"session": sid}));
    assert_eq!(snapshot["state"], "running");
    let (finished, _) = client.until("the closed turn", is_event(&sid, "turn.finished"));
    assert_eq!(finished["data"]["turn"], 1);
    assert_eq!(finished["data"]["status"], "interrupted");
    let last = env.last_state(&sid);
    assert_eq!(last["state"], "completed");
    assert_eq!(last["reason"], "interrupted");
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

#[test]
fn an_attach_to_a_turn_left_open_under_a_held_lock_starts_no_worker() {
    let env = Env::new("");
    let sid = leave_open_turn(&env);
    let lock = env.hold_lock(&sid);
    let (mut child, mut client) = stdio(&env, Hold::None);
    let error = client.error("session.attach", &json!({"session": sid}));
    assert_eq!(error["code"], "conflict");
    assert_eq!(error["reason"], "owned_elsewhere");
    let row = client.row(&sid);
    assert_eq!(row["state"], "running");
    assert_eq!(row["scheduled"], false);
    assert_eq!(row["owned_elsewhere"], true);
    drop(lock);
    let mark = client.seen.len();
    let snapshot = client.ok("session.attach", &json!({"session": sid}));
    assert_eq!(snapshot["state"], "running");
    let finished = client.since(mark, "the closed turn", is_event(&sid, "turn.finished"));
    assert_eq!(finished["data"]["status"], "interrupted");
    assert_eq!(env.last_state(&sid)["reason"], "interrupted");
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

#[test]
fn interrupt_and_end_of_a_turn_left_open_end_it_with_turn_events() {
    let env = Env::new("max_workers = 1");
    let interrupted = leave_open_turn(&env);
    let ended = leave_open_turn(&env);
    let (mut child, mut client) = stdio(&env, Hold::Long);
    let busy = client.create(&env, Some("hold the slot"));
    client.until("the slot holder's turn", is_event(&busy, "turn.started"));
    client.ok("session.attach", &json!({"session": interrupted}));
    assert_eq!(client.row(&interrupted)["scheduled"], true);
    let (res, before) = client.call("session.interrupt", &json!({"session": interrupted}));
    assert_eq!(res["ok"], true, "{res}");
    let events: Vec<_> = session_events(&before, &interrupted)
        .into_iter()
        .map(|f| f["type"].as_str())
        .collect();
    assert_eq!(
        events,
        [
            Some("turn.interrupted"),
            Some("turn.finished"),
            Some("session.state")
        ]
    );
    assert!(finished_with(&before, &interrupted, "interrupted"));
    let last = env.last_state(&interrupted);
    assert_eq!(last["state"], "completed");
    assert_eq!(last["reason"], "interrupted");
    assert_eq!(last["status"], "interrupted");
    assert_eq!(client.row(&interrupted)["scheduled"], false);

    client.ok("session.attach", &json!({"session": ended}));
    assert_eq!(client.row(&ended)["scheduled"], true);
    let (res, before) = client.call("session.end", &json!({"session": ended}));
    assert_eq!(res["ok"], true, "{res}");
    let events: Vec<_> = session_events(&before, &ended)
        .into_iter()
        .map(|f| (f["type"].as_str(), f["data"]["state"].as_str()))
        .collect();
    assert_eq!(
        events,
        [
            (Some("turn.interrupted"), None),
            (Some("turn.finished"), None),
            (Some("session.state"), Some("killed"))
        ]
    );
    let last = env.last_state(&ended);
    assert_eq!(last["state"], "killed");
    assert_eq!(last["status"], "interrupted");
    assert!(!has_worker(child.id(), &interrupted));
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

#[test]
fn an_idle_worker_that_crashes_is_not_restarted() {
    let env = Env::new("worker_idle_s = 600");
    let (mut child, mut client) = stdio(&env, Hold::None);
    let sid = client.create(&env, Some("hi"));
    client.until("turn end", is_event(&sid, "turn.finished"));
    let worker = worker_pid(child.id(), &sid, None);
    signal(worker, Signal::SIGKILL);
    let (died, _) = client.until("engine.died", is_event(&sid, "engine.died"));
    assert_eq!(died["data"]["attempt"], 1);
    let row = client.row(&sid);
    assert_eq!(row["state"], "completed");
    assert_eq!(row["scheduled"], false);
    assert!(!has_worker(child.id(), &sid));
    assert!(!client.seen.iter().any(is_event(&sid, "engine.resumed")));
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

#[test]
fn without_resume_on_start_pending_input_still_runs_and_an_attach_closes_the_turn() {
    let env = Env::with_config("resume_on_start = false", "max_workers = 1");
    let (mut first, addr, token) = serve(&env, Hold::Long);
    let mut client = Client::ws(&addr);
    client.hello(Some(&token));
    let running = client.create(&env, Some("one"));
    client.until("turn start", is_event(&running, "turn.started"));
    let worker = worker_pid(first.id(), &running, None);
    let waiting = client.create(&env, Some("two"));
    first.kill().expect("kill the supervisor");
    let _ = first.wait();
    wait_gone(worker);

    let (mut second, addr, token) = serve(&env, Hold::None);
    let mut client = Client::ws(&addr);
    client.hello(Some(&token));
    poll("the queued input's run", || {
        (env.last_state_or_none(&waiting)
            .is_some_and(|s| s["state"] == "completed"))
        .then_some(())
    });
    assert_eq!(client.row(&running)["state"], "running");
    assert!(!has_worker(second.id(), &running));
    client.ok("session.attach", &json!({"session": running}));
    let (finished, _) = client.until("the closed turn", is_event(&running, "turn.finished"));
    assert_eq!(finished["data"]["status"], "interrupted");
    signal(second.id(), Signal::SIGTERM);
    assert!(wait_exit(&mut second).success());
}

#[test]
fn a_crash_loop_record_that_cannot_be_written_is_owed_until_the_next_write() {
    if nix::unistd::geteuid().is_root() {
        return;
    }
    let env = Env::new("");
    let (mut child, mut client) = stdio(&env, Hold::Long);
    let sid = client.create(&env, Some("go"));
    client.until("turn start", is_event(&sid, "turn.started"));
    let worker = crash_three_times(&mut client, child.id(), &sid);
    let transcript = env.transcript(&sid);
    fs::set_permissions(&transcript, fs::Permissions::from_mode(0o400)).expect("chmod");
    signal(worker, Signal::SIGKILL);
    let (finished, _) = client.until("the failed turn", is_event(&sid, "turn.finished"));
    assert_eq!(finished["data"]["error"]["kind"], "crash_loop");
    let (state, _) = client.until("the failed state", is_event(&sid, "session.state"));
    assert_eq!(
        state["data"],
        json!({"state": "failed", "reason": "crash_loop"})
    );
    fs::set_permissions(&transcript, fs::Permissions::from_mode(0o600)).expect("chmod");
    assert_eq!(env.last_state(&sid)["state"], "running");
    client.ok("session.attach", &json!({"session": sid}));
    assert_eq!(client.row(&sid)["state"], "failed");
    assert!(!has_worker(child.id(), &sid));

    client.ok("session.send", &json!({"session": sid, "text": "again"}));
    let (started, _) = client.until("turn 2", is_event(&sid, "turn.started"));
    assert_eq!(started["data"]["turn"], 2);
    let records = env.records(&sid);
    let owed = records
        .iter()
        .position(|r| r["k"] == "state" && r["reason"] == "crash_loop")
        .expect("the owed record");
    let queued = records
        .iter()
        .rposition(|r| r["k"] == "queued")
        .expect("the send");
    assert!(owed < queued);
    assert_eq!(records[owed]["turn"], 1);
    assert_eq!(records[owed]["status"], "failed");
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

fn shared_store_backoff(action: &str, expected: Option<&str>) {
    let mut env = Env::new("max_live_workers = 1");
    env.backoff_ms = "500";
    let (mut first, mut a) = stdio(&env, Hold::Long);
    let sid = a.create(&env, Some("go"));
    a.all_started(&[&sid]);
    let holder = a.create(&env, Some("hold"));
    let (mut second, mut b) = stdio(&env, Hold::Long);
    signal(worker_pid(first.id(), &sid, None), Signal::SIGKILL);
    a.until("crash", is_event(&sid, "engine.died"));
    b.ok(action, &json!({"session":sid}));
    a.all_started(&[&holder]);
    poll("restart queued behind the live worker", || {
        (a.row(&sid)["scheduled"] == true).then_some(())
    });
    a.ok("session.interrupt", &json!({"session":holder}));
    poll("restart processed", || {
        let rows = a.list();
        let row = rows.iter().find(|row| row["session"] == sid);
        match (row, expected) {
            (None, None) => Some(()),
            (Some(row), Some(state)) if row["state"] == state && row["scheduled"] == false => {
                Some(())
            }
            _ => None,
        }
    });
    assert!(!has_worker(first.id(), &sid));
    env.fake.set_default(Some(Hold::None.reply()));
    let other = a.create(&env, Some("next"));
    let finished = a.since(0, "unrelated turn", is_event(&other, "turn.finished"));
    assert_eq!(finished["data"]["status"], "completed");
    assert!(!a.seen.iter().any(is_event(&sid, "engine.resumed")));
    a.close_stdin();
    b.close_stdin();
    assert!(wait_exit(&mut first).success());
    assert!(wait_exit(&mut second).success());
}

#[test]
fn shared_store_backoff_skips_an_ended_session() {
    shared_store_backoff("session.end", Some("killed"));
}

#[test]
fn shared_store_backoff_drops_a_deleted_session() {
    shared_store_backoff("session.delete", None);
}

#[test]
fn shared_store_backoff_skips_an_interrupted_turn_without_input() {
    shared_store_backoff("session.interrupt", Some("completed"));
}

#[test]
fn an_interrupt_during_a_backoff_ends_the_turn_and_runs_the_input_behind_it() {
    let mut env = Env::new("");
    env.backoff_ms = "5000";
    let (mut child, mut client) = stdio(&env, Hold::Long);
    let sid = client.create(&env, Some("go"));
    client.until("turn start", is_event(&sid, "turn.started"));
    let sent = client.ok("session.send", &json!({"session": sid, "text": "next"}));
    assert_eq!(sent, json!({"queued": true, "position": 1}));
    let worker = worker_pid(child.id(), &sid, None);
    stepping(worker);
    signal(worker, Signal::SIGKILL);
    client.until("engine.died", is_event(&sid, "engine.died"));
    let interrupted = Instant::now();
    let (res, before) = client.call("session.interrupt", &json!({"session": sid}));
    assert_eq!(res["ok"], true, "{res}");
    assert!(finished_with(&before, &sid, "interrupted"), "{before:#?}");
    let (started, before) = client.until("the queued input's turn", is_event(&sid, "turn.started"));
    assert_eq!(started["data"]["turn"], 2);
    assert_eq!(started["data"]["cause"], "input");
    assert!(interrupted.elapsed() < Duration::from_secs(5));
    assert!(!before.iter().any(is_event(&sid, "engine.resumed")));
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

#[test]
fn the_timer_of_a_cancelled_backoff_does_not_end_a_later_one() {
    let mut env = Env::new("");
    env.backoff_ms = "3000";
    let (mut child, mut client) = stdio(&env, Hold::Long);
    let sid = client.create(&env, Some("go"));
    client.until("turn start", is_event(&sid, "turn.started"));
    let first = worker_pid(child.id(), &sid, None);
    stepping(first);
    signal(first, Signal::SIGKILL);
    client.until("engine.died", is_event(&sid, "engine.died"));
    client.ok("session.interrupt", &json!({"session": sid}));
    let sent = client.ok("session.send", &json!({"session": sid, "text": "again"}));
    assert_eq!(sent, json!({"queued": false}));
    client.until("turn 2", is_event(&sid, "turn.started"));
    let second = worker_pid(child.id(), &sid, Some(first));
    stepping(second);
    thread::sleep(Duration::from_secs(1));
    signal(second, Signal::SIGKILL);
    let (died, _) = client.until("the second engine.died", is_event(&sid, "engine.died"));
    assert_eq!(died["data"]["attempt"], 2);
    let died_at = Instant::now();
    let (resumed, _) = client.until("engine.resumed", is_event(&sid, "engine.resumed"));
    assert_eq!(resumed["data"]["attempt"], 2);
    assert!(died_at.elapsed() >= Duration::from_millis(2700));
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

#[test]
fn stdin_end_during_a_backoff_interrupts_the_turn_and_exits_0() {
    let mut env = Env::new("");
    env.backoff_ms = "5000";
    let (mut child, mut client) = stdio(&env, Hold::Long);
    let sid = client.create(&env, Some("go"));
    client.until("turn start", is_event(&sid, "turn.started"));
    let worker = worker_pid(child.id(), &sid, None);
    stepping(worker);
    signal(worker, Signal::SIGKILL);
    client.until("engine.died", is_event(&sid, "engine.died"));
    let closed = Instant::now();
    client.close_stdin();
    let frames = client.drain();
    assert!(wait_exit(&mut child).success());
    assert!(closed.elapsed() < Duration::from_secs(5));
    assert!(finished_with(&frames, &sid, "interrupted"), "{frames:#?}");
    assert!(!frames.iter().any(is_event(&sid, "engine.resumed")));
    let last = env.last_state(&sid);
    assert_eq!(last["state"], "completed");
    assert_eq!(last["reason"], "interrupted");
    assert_eq!(last["status"], "interrupted");
}

type TlsStream = StreamOwned<ServerConnection, TcpStream>;

trait Duplex: Read + Write + Send {
    fn tls(&mut self) -> Option<&mut TlsStream> {
        None
    }
}

impl Duplex for TcpStream {}

impl Duplex for TlsStream {
    fn tls(&mut self) -> Option<&mut TlsStream> {
        Some(self)
    }
}

/// What a connect-out link dials: a server that accepts the upgrade, then
/// plays the client.
struct Remote {
    listener: TcpListener,
    tls: Option<Arc<ServerConfig>>,
}

/// One accepted upgrade.
struct Dialed {
    /// The request line.
    start: String,
    /// The header fields in the order sent, names as sent.
    fields: Vec<(String, String)>,
    peer: Peer,
}

impl Dialed {
    /// The values of the fields named `name`, compared case-insensitively.
    fn field(&self, name: &str) -> Vec<&str> {
        self.fields
            .iter()
            .filter(|(n, _)| n.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
            .collect()
    }
}

/// The remote's end of an upgraded connection.
struct Peer {
    frames: FrameReader<BufReader<Box<dyn Duplex>>>,
    next: u32,
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn hostname() -> String {
    fs::read_to_string("/proc/sys/kernel/hostname")
        .expect("hostname")
        .trim_end()
        .to_owned()
}

impl Remote {
    fn plain() -> Self {
        Self::bind(None)
    }

    /// Serves TLS with the test server certificate, issued by the test CA
    /// for `localhost` and `127.0.0.1`.
    fn tls() -> Self {
        let certs = CertificateDer::pem_file_iter(fixture("test-server-cert.pem"))
            .expect("certificate file")
            .collect::<Result<Vec<_>, _>>()
            .expect("certificate");
        let key = PrivateKeyDer::from_pem_file(fixture("test-server-key.pem")).expect("key");
        let config =
            ServerConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider()))
                .with_safe_default_protocol_versions()
                .expect("versions")
                .with_no_client_auth()
                .with_single_cert(certs, key)
                .expect("server config");
        Self::bind(Some(Arc::new(config)))
    }

    fn bind(tls: Option<Arc<ServerConfig>>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        listener.set_nonblocking(true).expect("nonblocking");
        Self { listener, tls }
    }

    fn port(&self) -> u16 {
        self.listener.local_addr().expect("local addr").port()
    }

    fn accept(&self) -> Dialed {
        self.try_accept().expect("the upgrade request")
    }

    /// Waits for a dial, reads its upgrade request and answers 101.
    fn try_accept(&self) -> io::Result<Dialed> {
        let stream = poll("a dial", || match self.listener.accept() {
            Ok((stream, _)) => Some(stream),
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => None,
            Err(e) => unreachable!("accept: {e}"),
        });
        stream.set_nonblocking(false)?;
        stream.set_read_timeout(Some(WAIT))?;
        let stream: Box<dyn Duplex> = match &self.tls {
            Some(config) => {
                let conn = ServerConnection::new(Arc::clone(config)).map_err(io::Error::other)?;
                Box::new(StreamOwned::new(conn, stream))
            }
            None => Box::new(stream),
        };
        let mut input = BufReader::new(stream);
        let head = upgrade::read_head(&mut input).map_err(io::Error::other)?;
        let head = String::from_utf8(head).expect("ASCII head");
        let mut lines = head.split("\r\n").filter(|line| !line.is_empty());
        let start = lines.next().expect("request line").to_owned();
        let fields: Vec<(String, String)> = lines
            .map(|line| {
                let (name, value) = line.split_once(':').expect("a header field");
                (name.to_owned(), value.trim().to_owned())
            })
            .collect();
        let mut dialed = Dialed {
            start,
            fields,
            peer: Peer {
                frames: FrameReader::new(input, Endpoint::Server, 64 << 20),
                next: 0,
            },
        };
        let key = dialed.field("sec-websocket-key")[0].to_owned();
        let out = dialed.peer.frames.get_mut().get_mut();
        out.write_all(upgrade::switching_response(&key).as_bytes())?;
        out.flush()?;
        Ok(dialed)
    }
}

impl Peer {
    fn send_text(&mut self, text: &str) {
        let out = self.frames.get_mut().get_mut();
        ws::write_frame(out, Endpoint::Server, Opcode::Text, text.as_bytes()).expect("write");
        out.flush().expect("flush");
    }

    /// The next message other than a ping or a pong.
    fn message(&mut self) -> Message {
        loop {
            match self.frames.read_message().expect("a message") {
                Message::Ping(_) | Message::Pong(_) | Message::Fragment => {}
                message => return message,
            }
        }
    }

    fn json(&mut self) -> Value {
        match self.message() {
            Message::Text(text) => serde_json::from_str(&text).expect("JSON frames"),
            other => unreachable!("expected a text message, got {other:?}"),
        }
    }

    fn until(&mut self, matches: impl Fn(&Value) -> bool) -> Value {
        loop {
            let frame = self.json();
            if matches(&frame) {
                return frame;
            }
        }
    }

    fn request(&mut self, wire_type: &str, data: &Value) -> String {
        self.next += 1;
        let id = format!("r{}", self.next);
        let frame = json!({"v": 1, "kind": "req", "id": id, "type": wire_type, "data": data});
        self.send_text(&frame.to_string());
        id
    }

    fn ok(&mut self, wire_type: &str, data: &Value) -> Value {
        let id = self.request(wire_type, data);
        let res = self.until(is_res(&id));
        assert_eq!(res["ok"], true, "{wire_type}: {res}");
        res.get("data").cloned().unwrap_or(Value::Null)
    }

    /// Reads `agent.hello`, then sends `hello` without a token.
    fn open(&mut self, id: &str) {
        let first = self.json();
        assert_eq!(first["type"], "agent.hello", "{first}");
        assert_eq!(first["data"]["id"], id, "{first}");
        assert_eq!(self.ok("hello", &hello_data())["mode"], "connect");
    }
}

/// A `serve` process with only the connect-out link; `configure` adds to
/// its command.
fn serve_connected(env: &Env, configure: impl FnOnce(&mut Command)) -> Child {
    let mut command = env.command("serve", Hold::None);
    command
        .arg("--no-listen")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::inherit());
    configure(&mut command);
    command.spawn().expect("serve starts")
}

fn connect_table(url: &str, extra: &str) -> String {
    format!("[connect]\nurl = \"{url}\"\n{extra}\n")
}

#[test]
fn connect_out_presents_itself_and_serves_the_remote_as_a_client() {
    let remote = Remote::plain();
    let port = remote.port();
    let env = Env::with_tables(
        "",
        "",
        &connect_table(
            &format!("ws://127.0.0.1:{port}/agents/connect?site=7"),
            "id = \"kvm-test\"\n\
             headers = { \"user-agent\" = \"fleet-test/1\", Authorization = \"Bearer t0\" }",
        ),
    );
    let mut child = serve_connected(&env, |_| {});
    let mut dialed = remote.accept();
    assert_eq!(dialed.start, "GET /agents/connect?site=7 HTTP/1.1");
    assert_eq!(dialed.field("host"), [format!("127.0.0.1:{port}")]);
    assert_eq!(dialed.field("user-agent"), ["fleet-test/1"]);
    assert_eq!(dialed.field("x-ctx-agent-id"), ["kvm-test"]);
    assert_eq!(dialed.field("authorization"), ["Bearer t0"]);
    assert_eq!(dialed.field("sec-websocket-version"), ["13"]);
    assert!(!env.tmp.path().join("etc/token").exists());

    let peer = &mut dialed.peer;
    peer.open("kvm-test");
    let created = peer.ok("session.create", &json!({"cwd": env.work(), "input": "hi"}));
    let sid = created["session"].as_str().expect("session id").to_owned();
    let finished = peer.until(is_event(&sid, "turn.finished"));
    assert_eq!(finished["data"]["status"], "completed");
    signal(child.id(), Signal::SIGTERM);
    assert!(wait_exit(&mut child).success());
}

#[test]
fn connect_out_redials_after_a_bad_first_frame_and_after_a_drop() {
    let remote = Remote::plain();
    let env = Env::with_tables(
        "",
        "",
        &connect_table(&format!("ws://localhost:{}/", remote.port()), ""),
    );
    let mut child = serve_connected(&env, |_| {});

    let mut first = remote.accept();
    assert_eq!(first.start, "GET / HTTP/1.1");
    assert_eq!(first.field("x-ctx-agent-id"), [hostname()]);
    let hello = first.peer.json();
    assert_eq!(hello["type"], "agent.hello");
    let id = first.peer.request("session.list", &json!({}));
    let res = first.peer.json();
    assert_eq!(
        (&res["id"], &res["ok"]),
        (&json!(id), &json!(false)),
        "{res}"
    );
    assert_eq!(res["error"]["code"], "invalid");
    assert_matches!(
        first.peer.message(),
        Message::Close(Some(CloseFrame { code, .. })) if code.0 == 1008
    );
    drop(first);

    let mut second = remote.accept();
    second.peer.open(&hostname());
    let created = second
        .peer
        .ok("session.create", &json!({"cwd": env.work(), "input": "hi"}));
    let sid = created["session"].as_str().expect("session id").to_owned();
    second.peer.until(is_event(&sid, "turn.finished"));
    drop(second);

    let mut third = remote.accept();
    third.peer.open(&hostname());
    let listed = third.peer.ok("session.list", &json!({}));
    let rows = listed["sessions"].as_array().expect("rows");
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(
        (&rows[0]["session"], &rows[0]["state"]),
        (&json!(sid), &json!("completed"))
    );
    signal(child.id(), Signal::SIGTERM);
    assert!(wait_exit(&mut child).success());
}

#[test]
fn the_listener_leaves_a_slot_for_the_connect_out_link() {
    let remote = Remote::plain();
    let env = Env::with_tables(
        "",
        "max_connections = 1",
        &connect_table(&format!("ws://127.0.0.1:{}/", remote.port()), ""),
    );
    let (mut child, addr, _token) = serve(&env, Hold::None);
    let mut dialed = remote.accept();
    dialed.peer.open(&hostname());
    let (_, _, upgraded) = ws_upgrade(&addr);
    assert_eq!(upgraded, Err(upgrade::ResponseError::Status(503)));
    let created = dialed
        .peer
        .ok("session.create", &json!({"cwd": env.work()}));
    let records = env.records(created["session"].as_str().expect("session"));
    let context = records[1]["content"][0]["text"].as_str().expect("context");
    assert!(!context.contains("CTX_AGENT_LISTEN"));
    assert!(!context.contains(" send -- "));
    signal(child.id(), Signal::SIGTERM);
    assert!(wait_exit(&mut child).success());
}

#[test]
fn serve_refuses_plain_ws_to_a_host_that_is_not_loopback() {
    let refused = |env: &Env, connect: Option<&str>| {
        let mut command = env.command("serve", Hold::None);
        command.arg("--no-listen");
        if let Some(url) = connect {
            command.args(["--connect", url]);
        }
        let out = command.stdin(Stdio::null()).output().expect("serve runs");
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert_eq!(out.status.code(), Some(2), "{stderr}");
        assert!(stderr.contains("allow_http"), "{stderr}");
    };
    let remote = Remote::plain();
    let any = format!("ws://0.0.0.0:{}/agents", remote.port());
    refused(&Env::new(""), Some("ws://10.1.2.3:7000/agents"));
    refused(&Env::new(""), Some(&any));
    let in_file = Env::with_tables("", "", &connect_table("ws://10.1.2.3:7000/", ""));
    refused(&in_file, None);

    let allowed = Env::with_tables("", "", "[connect]\nallow_http = true\n");
    let mut child = serve_connected(&allowed, |c| {
        c.args(["--connect", &any]);
    });
    let mut dialed = remote.accept();
    assert_eq!(dialed.start, "GET /agents HTTP/1.1");
    dialed.peer.open(&hostname());
    signal(child.id(), Signal::SIGTERM);
    assert!(wait_exit(&mut child).success());
}

#[test]
fn connect_out_over_wss_checks_the_certificate_against_ssl_cert_file() {
    let remote = Remote::tls();
    let url = format!("wss://localhost:{}/agents", remote.port());
    let env = Env::with_tables("", "", &connect_table(&url, ""));
    let mut child = serve_connected(&env, |c| {
        c.env("SSL_CERT_FILE", fixture("test-ca.pem"))
            .stderr(Stdio::piped());
    });
    let lines = log_lines(&mut child);
    let mut dialed = remote.accept();
    let roots = log_line(&lines, "TLS roots: ");
    assert!(
        roots.ends_with(&format!(
            "TLS roots: {}, certificates: 1",
            fixture("test-ca.pem").display()
        )),
        "{roots}"
    );
    assert_eq!(
        dialed.field("host"),
        [format!("localhost:{}", remote.port())]
    );
    dialed.peer.open(&hostname());

    // A key update that asks for one back: the supervisor answers with its
    // next record, and both sides go on with new keys.
    let tls = dialed.peer.frames.get_mut().get_mut().tls().expect("TLS");
    tls.conn.refresh_traffic_keys().expect("TLS 1.3");
    tls.flush().expect("send the key update");
    dialed.peer.ok("session.list", &json!({}));
    signal(child.id(), Signal::SIGTERM);
    assert!(wait_exit(&mut child).success());

    // A bundle without usable certificates leaves the built-in roots, which
    // do not hold the test CA.
    let empty = env.tmp.path().join("empty.pem");
    fs::write(&empty, "").expect("empty bundle");
    let mut child = serve_connected(&env, |c| {
        c.env("SSL_CERT_FILE", &empty).stderr(Stdio::piped());
    });
    let lines = log_lines(&mut child);
    assert!(remote.try_accept().is_err());
    let warned = log_line(&lines, "SSL_CERT_FILE ");
    assert!(warned.contains("holds no certificate"), "{warned}");
    let line = log_line(&lines, "connect-out to ");
    assert!(line.contains("TLS handshake failed"), "{line}");
    signal(child.id(), Signal::SIGTERM);
    assert!(wait_exit(&mut child).success());
}

#[test]
fn a_compact_for_a_session_without_a_worker_starts_one_for_its_turn() {
    let env = Env::new("");
    let (mut child, mut client) = stdio(&env, Hold::None);
    let sid = client.create(&env, None);
    assert!(!has_worker(child.id(), &sid));
    client.ok("session.compact", &json!({"session": sid}));
    let (finished, frames) =
        client.until("the compact turn's end", is_event(&sid, "turn.finished"));
    assert_eq!(finished["data"]["status"], "completed");
    let started = frames
        .iter()
        .find(|f| f["type"] == "turn.started")
        .expect("turn.started");
    assert_eq!(started["data"]["cause"], "compact");
    assert!(frames.iter().any(|f| f["type"] == "log"
        && f["data"] == json!({"level": "info", "message": "nothing to compact"})));
    assert_eq!(env.last_state(&sid)["state"], "completed");
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

#[test]
fn a_compact_is_busy_during_a_turn_and_with_input_or_a_compact_waiting_for_a_slot() {
    let env = Env::new("max_workers = 1");
    let (mut child, mut client) = stdio(&env, Hold::Long);
    let first = client.create(&env, Some("one"));
    client.until("first turn", is_event(&first, "turn.started"));
    let second = client.create(&env, Some("two"));
    assert_eq!(client.row(&second)["scheduled"], true);
    let third = client.create(&env, None);
    let held = client.request("session.compact", &json!({"session": third}));
    assert_eq!(client.row(&third)["scheduled"], true);
    for (sid, busy) in [
        (&first, "is in a turn"),
        (&second, "has inputs waiting"),
        (&third, "has a compact waiting"),
    ] {
        let error = client.error("session.compact", &json!({"session": sid}));
        assert_eq!(error["code"], "conflict", "{sid}");
        assert_eq!(error["reason"], "busy", "{sid}");
        assert_eq!(error["message"], format!("session {sid} {busy}"));
    }
    client.close_stdin();
    let (res, _) = client.until("the held compact's answer", is_res(&held));
    assert_eq!(res["ok"], false, "{res}");
    assert_eq!(res["error"]["code"], "internal", "{res}");
    assert!(wait_exit(&mut child).success());
}

#[test]
fn a_compact_while_one_waits_for_its_worker_to_start_is_busy() {
    let env = Env::new("");
    let (mut child, mut client) = stdio(&env, Hold::None);
    let sid = client.create(&env, None);
    let first = client.request("session.compact", &json!({"session": sid}));
    let second = client.request("session.compact", &json!({"session": sid}));
    let (res, _) = client.until("the second compact's answer", is_res(&second));
    assert_eq!(res["ok"], false, "{res}");
    assert_eq!(res["error"]["reason"], "busy", "{res}");
    assert_eq!(
        res["error"]["message"],
        format!("session {sid} has a compact waiting")
    );
    let (res, _) = client.until("the first compact's answer", is_res(&first));
    assert_eq!(res["ok"], true, "{res}");
    client.until("the compact turn's end", is_event(&sid, "turn.finished"));
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

/// Creates a session with the callback tool `pick`, answered within
/// `timeout_s`; its first turn's first step calls `pick` as `call_id`.
fn create_with_callback(client: &mut Client, env: &Env, timeout_s: u32, call_id: &str) -> String {
    let tokens = Tokens {
        input: 10,
        output: 4,
        ..Tokens::default()
    };
    let call = Block::call(call_id, "pick", &[r#"{"glob": "*.md"}"#]);
    env.fake
        .push(Reply::sse(anthropic_stream(&[call], "tool_use", tokens)));
    let tool = json!({"name": "pick", "description": "Ask the user to pick a file.",
                      "input_schema": {"type": "object"}, "timeout_s": timeout_s});
    let created = client.ok(
        "session.create",
        &json!({"cwd": env.work(), "input": "go", "tools": [tool]}),
    );
    created["session"].as_str().expect("session id").to_owned()
}

fn is_state<'a>(sid: &'a str, state: &'a str) -> impl Fn(&Value) -> bool + 'a {
    move |f| is_event(sid, "session.state")(f) && f["data"]["state"] == state
}

#[test]
fn another_client_answers_a_callback_while_the_waiting_session_holds_no_slot() {
    let env = Env::new("max_workers = 1");
    let (mut child, addr, token) = serve(&env, Hold::None);
    let mut owner = Client::ws(&addr);
    owner.hello(Some(&token));
    let sid = create_with_callback(&mut owner, &env, 300, "c1");
    let (callback, _) = owner.until("the callback", is_event(&sid, "tool.callback"));
    assert_eq!(
        callback["data"],
        json!({"call_id": "c1", "tool": "pick", "args": {"glob": "*.md"},
               "agent_id": sid, "timeout_s": 300})
    );
    owner.until("waiting_input", is_state(&sid, "waiting_input"));
    let row = owner.row(&sid);
    assert_eq!(row["state"], "waiting_input");
    assert_eq!(row["pending_callbacks"], 1);

    let other = owner.create(&env, Some("hi"));
    let (finished, _) = owner.until("the other turn", is_event(&other, "turn.finished"));
    assert_eq!(finished["data"]["status"], "completed");
    assert_eq!(owner.row(&sid)["state"], "waiting_input");

    let mut helper = Client::ws(&addr);
    helper.hello(Some(&token));
    let snapshot = helper.ok("session.attach", &json!({"session": sid}));
    assert_eq!(snapshot["state"], "waiting_input");
    assert_eq!(snapshot["pending"][0]["call_id"], "c1");
    assert_eq!(snapshot["pending"][0]["args"], json!({"glob": "*.md"}));
    let answer = json!({"session": sid, "call_id": "c1", "result": "README.md"});
    assert_eq!(helper.ok("tool.result", &answer), Value::Null);
    assert_eq!(helper.error("tool.result", &answer)["code"], "stale");

    let (result, _) = owner.until("the result", is_event(&sid, "tool.finished"));
    assert_eq!(
        result["data"],
        json!({"call_id": "c1", "ok": true, "result": "README.md"})
    );
    owner.until("running again", is_state(&sid, "running"));
    let (finished, _) = owner.until("the turn end", is_event(&sid, "turn.finished"));
    assert_eq!(finished["data"]["status"], "completed");
    let row = owner.row(&sid);
    assert_eq!(row["state"], "completed");
    assert_eq!(row["pending_callbacks"], 0);
    let states: Vec<Value> = env
        .records(&sid)
        .into_iter()
        .filter(|r| r["k"] == "state")
        .map(|r| r["state"].clone())
        .collect();
    assert_eq!(
        states,
        [
            json!("running"),
            json!("waiting_input"),
            json!("running"),
            json!("completed")
        ]
    );

    signal(child.id(), Signal::SIGTERM);
    assert!(wait_exit(&mut child).success());
}

#[test]
fn a_callback_without_an_answer_times_out_and_the_turn_completes() {
    let env = Env::new("");
    let (mut child, mut client) = stdio(&env, Hold::None);
    let sid = create_with_callback(&mut client, &env, 1, "c1");
    client.until("waiting_input", is_state(&sid, "waiting_input"));
    let (result, _) = client.until("the timeout", is_event(&sid, "tool.finished"));
    assert_eq!(
        result["data"],
        json!({"call_id": "c1", "ok": false, "error": "callback tool pick got no result within 1 s"})
    );
    let (finished, _) = client.until("the turn end", is_event(&sid, "turn.finished"));
    assert_eq!(finished["data"]["status"], "completed");
    let late = json!({"session": sid, "call_id": "c1", "result": "late"});
    assert_eq!(client.error("tool.result", &late)["code"], "stale");
    let results: Vec<Value> = env
        .records(&sid)
        .into_iter()
        .filter(|r| r["k"] == "tool_result")
        .collect();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0]["ok"], false);
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

#[test]
fn an_interrupt_during_a_callback_wait_ends_the_call_and_the_turn() {
    let env = Env::new("");
    let (mut child, mut client) = stdio(&env, Hold::None);
    let sid = create_with_callback(&mut client, &env, 300, "c1");
    client.until("waiting_input", is_state(&sid, "waiting_input"));
    let (res, before) = client.call("session.interrupt", &json!({"session": sid}));
    assert_eq!(res["ok"], true, "{res}");
    let result = before
        .iter()
        .find(|f| f["type"] == "tool.finished")
        .expect("the call's result");
    assert_eq!(
        result["data"],
        json!({"call_id": "c1", "ok": false, "error": "[interrupted]"})
    );
    assert!(finished_with(&before, &sid, "interrupted"));
    let row = client.row(&sid);
    assert_eq!(row["state"], "completed");
    assert_eq!(row["reason"], "interrupted");
    assert_eq!(row["pending_callbacks"], 0);
    let late = json!({"session": sid, "call_id": "c1", "result": "late"});
    assert_eq!(client.error("tool.result", &late)["code"], "stale");
    let unknown = json!({"session": sid, "call_id": "c2", "result": "x"});
    assert_eq!(client.error("tool.result", &unknown)["code"], "not_found");
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

/// A `stdio` process after `hello` whose history readers wait `pause_ms`
/// before each read.
fn stdio_paused(env: &Env, pause_ms: u64) -> (Child, Client) {
    let mut command = env.command("stdio", Hold::None);
    command
        .env(HISTORY_PAUSE_VAR, pause_ms.to_string())
        .stderr(Stdio::inherit());
    let (child, mut client) = stdio_from(command);
    client.hello(None);
    (child, client)
}

fn history_request(sid: &str) -> Value {
    json!({"session": sid, "after": 0, "limit_bytes": 262_144})
}

#[test]
fn a_list_sent_after_a_history_request_is_answered_first() {
    let env = Env::new("");
    let (mut child, mut client) = stdio_paused(&env, 1500);
    let sid = client.create(&env, None);
    let history = client.request("session.history", &history_request(&sid));
    let list = client.request("session.list", &json!({}));
    let (page, before) = client.until("the history page", is_res(&history));
    assert_eq!(page["ok"], true, "{page}");
    assert_eq!(page["data"]["items"][0]["id"], 1);
    assert!(before.iter().any(is_res(&list)), "{before:#?}");
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

#[test]
fn history_replies_keep_request_order_per_connection_and_take_turns() {
    const PAUSE: Duration = Duration::from_millis(1500);
    let env = Env::new("history_readers = 1");
    let mut command = env.command("serve", Hold::None);
    command.env(HISTORY_PAUSE_VAR, PAUSE.as_millis().to_string());
    let (mut child, addr, token) = serve_from(&env, command);
    let mut a = Client::ws(&addr);
    a.hello(Some(&token));
    let mut b = Client::ws(&addr);
    b.hello(Some(&token));
    let sid = a.create(&env, None);
    let a1 = a.request("session.history", &history_request(&sid));
    let a2 = a.request("session.history", &history_request(&sid));
    thread::sleep(Duration::from_millis(300));
    let b1 = b.request("session.history", &history_request(&sid));

    let (first, _) = a.until("a's first page", is_res(&a1));
    assert_eq!(first["ok"], true, "{first}");
    let (page, _) = b.until("b's page", is_res(&b1));
    assert_eq!(page["ok"], true, "{page}");
    a.seen.extend(a.frames.try_iter());
    assert!(!a.seen.iter().any(is_res(&a2)), "{:#?}", a.seen);
    let (second, _) = a.until("a's second page", is_res(&a2));
    assert_eq!(second["ok"], true, "{second}");
    signal(child.id(), Signal::SIGTERM);
    assert!(wait_exit(&mut child).success());
}

#[test]
fn a_delete_during_a_history_read_is_announced_and_the_read_answers_not_found() {
    let env = Env::new("");
    let (mut child, mut client) = stdio_paused(&env, 1500);
    let sid = client.create(&env, None);
    let history = client.request("session.history", &history_request(&sid));
    let (deleted, before) = client.call("session.delete", &json!({"session": sid}));
    assert_eq!(deleted["ok"], true, "{deleted}");
    assert!(
        before.iter().any(is_event(&sid, "session.deleted")),
        "{before:#?}"
    );
    assert!(!before.iter().any(is_res(&history)), "{before:#?}");
    let (page, _) = client.until("the history answer", is_res(&history));
    assert_eq!(page["ok"], false, "{page}");
    assert_eq!(page["error"]["code"], "not_found", "{page}");
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

#[test]
fn stdin_end_still_answers_a_history_request_read_before_it() {
    let env = Env::new("");
    let (mut child, mut client) = stdio_paused(&env, 1000);
    let sid = client.create(&env, None);
    let history = client.request("session.history", &history_request(&sid));
    client.close_stdin();
    let frames = client.drain();
    assert!(wait_exit(&mut child).success());
    let page = frames
        .iter()
        .find(|f| is_res(&history)(f))
        .expect("the history page");
    assert_eq!(page["ok"], true, "{page}");
    assert_eq!(page["data"]["last_item"], 1, "{page}");
}

#[test]
fn a_history_read_left_five_seconds_into_a_shutdown_is_answered_internal() {
    let env = Env::new("");
    let (mut child, mut client) = stdio_paused(&env, 6000);
    let sid = client.create(&env, None);
    let history = client.request("session.history", &history_request(&sid));
    let stopping = Instant::now();
    client.close_stdin();
    let frames = client.drain();
    assert!(wait_exit(&mut child).success());
    assert!(stopping.elapsed() < Duration::from_secs(10));
    let answer = frames
        .iter()
        .find(|f| is_res(&history)(f))
        .expect("the history answer");
    assert_eq!(answer["ok"], false, "{answer}");
    assert_eq!(answer["error"]["code"], "internal", "{answer}");
    assert_eq!(answer["error"]["message"], "the supervisor is stopping");
    assert_eq!(frames.iter().filter(|f| is_res(&history)(f)).count(), 1);
}

const SYNC_EIO: &str = "CTX_AGENT_TEST_SYNC_EIO";
const BOOT_ID: &str = "CTX_AGENT_TEST_BOOT_ID";
const CRASH_AFTER: &str = "CTX_AGENT_TEST_CRASH_AFTER";

fn tool_reply(calls: &[(&str, &str, &str)]) -> Reply {
    let blocks: Vec<_> = calls
        .iter()
        .map(|(id, name, args)| Block::call(id, name, &[args]))
        .collect();
    Reply::sse(anthropic_stream(&blocks, "tool_use", Tokens::default()))
}

fn stop_serve(child: &mut Child) {
    signal(child.id(), Signal::SIGTERM);
    assert!(wait_exit(child).success());
}

fn logged_serve(mut command: Command) -> (Child, Receiver<String>) {
    let mut child = command
        .args(["--listen", "127.0.0.1:0"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("serve starts");
    let lines = log_lines(&mut child);
    (child, lines)
}

fn crash_at_start(env: &Env, boundary: &str) {
    use std::os::unix::process::ExitStatusExt;
    let mut command = env.command("serve", Hold::None);
    command.env(CRASH_AFTER, boundary);
    let requests = env.fake.requests().len();
    let (mut child, lines) = logged_serve(command);
    assert_eq!(wait_exit(&mut child).signal(), Some(9));
    let log: Vec<_> = lines.iter().collect();
    assert!(
        log.iter()
            .any(|l| l.contains(&format!("test crash after {boundary}")))
    );
    assert!(!log.iter().any(|l| l.contains("started worker")));
    assert_eq!(
        log.iter().any(|l| l.contains("spawning worker")),
        boundary == "recovery_spawn"
    );
    assert_eq!(env.fake.requests().len(), requests);
}

fn stopped_turn(env: &Env) -> String {
    let (mut child, addr, token) = serve(env, Hold::Long);
    let mut client = Client::ws(&addr);
    client.hello(Some(&token));
    let sid = client.create(env, Some("go"));
    client.all_started(&[&sid]);
    assert_eq!(env.fake.wait_requests(1, WAIT).len(), 1);
    stop_serve(&mut child);
    assert_eq!(
        env.records(&sid).last().expect("stop")["kind"],
        "graceful_stop"
    );
    sid
}

fn refused_start(env: &Env, sid: &str, command: Command) -> Vec<String> {
    let requests = env.fake.requests().len();
    let (mut child, lines) = logged_serve(command);
    let mut log = Vec::new();
    loop {
        let line = lines.recv_timeout(WAIT).expect("startup");
        if line.contains(" listening on ") {
            break;
        }
        log.push(line);
    }
    assert!(!has_worker(child.id(), sid));
    stop_serve(&mut child);
    log.extend(lines);
    assert!(!log.iter().any(|l| l.contains("spawning worker")));
    assert_eq!(env.fake.requests().len(), requests);
    log
}

fn blocked_recovery(env: &Env, sid: &str, boundary: &str) {
    let mut command = env.command("serve", Hold::Long);
    command.env(SYNC_EIO, boundary);
    let log = refused_start(env, sid, command);
    assert!(
        log.iter()
            .any(|l| l.contains(&format!("injecting transcript sync EIO before {boundary}")))
    );
    assert!(
        log.iter()
            .any(|l| l.contains("cannot record recovery") && l.contains("os error 5"))
    );
    assert!(!env.records(sid).iter().any(|r| r["kind"] == boundary));
    assert_eq!(env.last_state(sid)["state"], "running");
}

#[test]
fn pre_effect_sync_failure_blocks_effects_and_spawn() {
    for (name, args) in [
        ("shell", r#"{"command":"touch ran"}"#),
        ("write", r#"{"path":"ran","content":"new"}"#),
        (
            "edit",
            r#"{"path":"file","old_string":"old","new_string":"changed"}"#,
        ),
        ("pick", "{}"),
        ("agent_spawn", r#"{"prompt":"go"}"#),
    ] {
        let env = Env::with_config("subagents = true", "");
        let file = Path::new(&env.work()).join("file");
        fs::write(&file, "old").expect("file");
        if name == "edit" {
            env.fake
                .push(tool_reply(&[("read", "read", r#"{"path":"file"}"#)]));
        }
        env.fake.push(tool_reply(&[("effect", name, args)]));
        let mut command = env.command("stdio", Hold::None);
        command.env(SYNC_EIO, name).stderr(Stdio::piped());
        let (mut child, mut client) = stdio_from(command);
        let lines = log_lines(&mut child);
        client.hello(None);
        let created = client.ok("session.create", &json!({
            "cwd": env.work(), "input":"go", "tools": [{
                "name":"pick", "description":"Pick a file.", "input_schema":{"type":"object"}, "timeout_s":1
            }]
        }));
        let sid = created["session"].as_str().expect("session");
        let finished = client.since(0, "storage failure", is_event(sid, "turn.finished"));
        assert_eq!(finished["data"]["error"]["kind"], "storage", "{name}");
        assert!(
            finished["data"]["error"]["message"]
                .as_str()
                .is_some_and(|s| s.contains("os error 5"))
        );
        log_line(
            &lines,
            &format!("injecting transcript sync EIO before {name}"),
        );
        assert_eq!(client.list().len(), 1);
        client.close_stdin();
        assert!(wait_exit(&mut child).success());
        let rest = client.drain();
        assert!(!client.seen.iter().chain(&rest).any(|f| {
            f["type"] == "tool.callback"
                || f["type"] == "child.started"
                || (f["type"] == "tool.started" && f["data"]["call_id"] == "effect")
        }));
        assert!(!Path::new(&env.work()).join("ran").exists());
        assert_eq!(fs::read_to_string(file).expect("original"), "old");
        let records = env.records(sid);
        assert!(
            records
                .iter()
                .any(|r| r["k"] == "assistant" && r["parts"][0]["name"] == name)
        );
        assert!(
            !records
                .iter()
                .any(|r| r["k"] == "tool_result" && r["call_id"] == "effect")
        );
        assert_eq!(
            records
                .iter()
                .any(|r| r["k"] == "tool_result" && r["ok"] == true),
            name == "edit"
        );
    }
    let env = Env::new("");
    let sid = leave_open_turn(&env);
    for _ in 0..6 {
        blocked_recovery(&env, &sid, "attempt");
    }
    resume_once(&env, &sid, 1);
    let env = Env::new("");
    let sid = stopped_turn(&env);
    blocked_recovery(&env, &sid, "graceful_resume");
    resume_once(&env, &sid, 0);
}

fn kill_during_calls(env: &Env, finish_first: bool) -> String {
    let wait = r#"{"command":"touch running; exec sleep 60"}"#;
    let later = r#"{"command":"touch later"}"#;
    let (first, second) = if finish_first {
        (r#"{"command":"true"}"#, wait)
    } else {
        (wait, later)
    };
    env.fake.push(tool_reply(&[
        ("a", "shell", first),
        ("b", "shell", second),
        ("c", "shell", later),
    ]));
    let mut command = env.command("stdio", Hold::Long);
    command.env(BACKOFF_VAR, "60000");
    let (mut child, mut client) = stdio_from(command);
    client.hello(None);
    let sid = client.create(env, Some("go"));
    let started = client.since(0, "first shell", is_event(&sid, "tool.started"));
    assert_eq!(started["data"]["call_id"], "a");
    let running = Path::new(&env.work()).join("running");
    poll("shell effect", || running.exists().then_some(()));
    signal(worker_pid(child.id(), &sid, None), Signal::SIGKILL);
    client.until("worker exit", is_event(&sid, "engine.died"));
    child.kill().expect("kill before restart");
    wait_exit(&mut child);
    let records = env.records(&sid);
    let assistant = records
        .iter()
        .find(|r| r["k"] == "assistant")
        .expect("step");
    let last = records.last().expect("tail");
    if finish_first {
        assert_eq!(last["k"], "tool_result");
        assert_eq!(last["call_id"], "a");
        assert_eq!(last["ok"], true);
    } else {
        assert_eq!(last, assistant);
    }
    assert_eq!(assistant["parts"].as_array().map(Vec::len), Some(3));
    assert_eq!(
        assistant["boot_id"],
        fs::read_to_string("/proc/sys/kernel/random/boot_id")
            .expect("boot ID")
            .trim()
    );
    sid
}

fn damage_result(env: &Env, sid: &str, case: &str) -> Option<u64> {
    let path = env.transcript(sid);
    let text = fs::read_to_string(&path).expect("active transcript");
    let (prefix, last) = text.trim_end().rsplit_once('\n').expect("last line");
    let mut record: Value = serde_json::from_str(last).expect("last record");
    let mut file = fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .expect("active file");
    file.set_len(prefix.len() as u64 + 1)
        .expect("remove last line");
    match case {
        "malformed" | "missing" => {
            let field = if case == "missing" { "boot_id" } else { "ok" };
            assert!(
                record
                    .as_object_mut()
                    .expect("record")
                    .remove(field)
                    .is_some()
            );
            writeln!(file, "{record}").expect("incomplete record");
        }
        "middle" | "torn" | "second kill" => {
            let (torn, _) = last.split_once(",\"content\":").expect("result content");
            write!(file, "{torn}").expect("torn result");
            if case == "middle" {
                writeln!(file, "\n{{\"k\":\"meta\",\"at\":\"x\"}}").expect("later record");
                return None;
            }
            if case == "second kill" {
                crash_at_start(env, "repair");
                let records = env.records(sid);
                assert_eq!(records.last().expect("repair")["k"], "tail_repaired");
                assert!(
                    !records
                        .iter()
                        .any(|r| r["k"] == "recovery" || r["k"] == "tool_result")
                );
            }
            return Some(torn.len() as u64);
        }
        _ => unreachable!(),
    }
    None
}

fn recover_calls(case: &str) {
    use ctx_agent::store::{INTERRUPTED_CALL, NOT_STARTED_CALL};
    let env = Env::new("");
    let corrupt_result = matches!(case, "malformed" | "middle" | "torn" | "second kill");
    let sid = kill_during_calls(&env, corrupt_result);
    let path = env.transcript(&sid);
    let discarded = if corrupt_result || case == "missing" {
        damage_result(&env, &sid, case)
    } else {
        None
    };
    let mut command = env.command("serve", Hold::None);
    if case == "changed" {
        command.env(BOOT_ID, "another-boot");
    } else if case == "unreadable" {
        command.env(BOOT_ID, "");
    }
    let (mut child, addr, token) = serve_from(&env, command);
    let mut client = Client::ws(&addr);
    client.hello(Some(&token));
    poll("completed turn", || {
        (client.row(&sid)["state"] == "completed").then_some(())
    });
    stop_serve(&mut child);
    let state = StateDir::new(env.state());
    let before = fs::read(&path).expect("recovered transcript");
    let (_, loaded) = WorkerSession::open(&state, &sid).expect("read recovery");
    assert_eq!(before, fs::read(&path).expect("no repairs on reopen"));
    assert_eq!(
        loaded.skipped.len(),
        usize::from(matches!(case, "malformed" | "middle")),
        "{case}"
    );
    let repairs: Vec<_> = loaded
        .records
        .iter()
        .filter_map(|r| match r {
            Record::TailRepaired {
                discarded_bytes, ..
            } => Some(*discarded_bytes),
            _ => None,
        })
        .collect();
    assert_eq!(repairs, discarded.as_slice());
    let results: Vec<_> = loaded
        .records
        .iter()
        .filter_map(|r| match r {
            Record::ToolResult(result) => Some(result),
            _ => None,
        })
        .collect();
    assert_eq!(results.len(), 3);
    for (id, result) in ["a", "b", "c"].into_iter().zip(results) {
        assert_eq!(result.call_id, id);
        assert!(!result.ok);
        let expected = if case == "clean" && id != "a" {
            NOT_STARTED_CALL
        } else {
            INTERRUPTED_CALL
        };
        assert_eq!(
            result.content,
            [ctx_agent::store::StoredPart::Text {
                text: expected.into()
            }],
            "{case}: {id}"
        );
    }
    assert!(!Path::new(&env.work()).join("later").exists());
}

#[test]
fn boot_id_and_corrupt_prefix_recovery_classification() {
    for case in [
        "clean",
        "changed",
        "unreadable",
        "missing",
        "malformed",
        "torn",
        "second kill",
        "middle",
    ] {
        recover_calls(case);
    }
}

fn attempts(env: &Env, sid: &str) -> u64 {
    let records = env.records(sid);
    let folded = records[0]["recovery"]["attempts"].as_u64().unwrap_or(0);
    folded
        + records
            .iter()
            .filter(|r| r["k"] == "recovery" && r["kind"] == "attempt")
            .count() as u64
}

fn rewrite_open_turn(env: &Env, sid: &str) {
    let state = StateDir::new(env.state());
    let (mut session, loaded) = WorkerSession::open(&state, sid).expect("open turn");
    assert!(
        loaded
            .records
            .iter()
            .any(|r| matches!(r, Record::ToolResult(t) if t.call_id == "done" && t.ok))
    );
    assert!(loaded.records.iter().any(|r| matches!(r, Record::ToolResult(t) if t.call_id == "running"
        && t.content == [ctx_agent::store::StoredPart::Text { text: ctx_agent::store::INTERRUPTED_CALL.into() }])));
    session
        .rewrite(
            NewCompaction {
                turn: 1,
                replaces: ItemRange {
                    from: 2,
                    to: session.summary().last_item(),
                },
                summary: "A command finished and another was interrupted.".into(),
                retained_client_messages: Vec::new(),
                trigger: CompactionTrigger::Manual,
                tokens_before: 100,
                tokens_after: 10,
                provider: "fake".into(),
                model: "fake-model".into(),
                turn_continuations: 0,
                turn_stop: None,
                turn_step: 2,
                turn_usage: Usage::default(),
            },
            vec![],
        )
        .expect("rewrite");
    let header = &env.records(sid)[0];
    assert_eq!(header["segment"], 2);
    assert_eq!(
        header["recovery"],
        json!({"turn":1,"attempts":2,"latest":"attempt"})
    );
}

fn crash_across_rewrites(env: &Env, sid: &str) {
    env.fake
        .push(tool_reply(&[("done", "shell", r#"{"command":"true"}"#)]));
    env.fake.push(tool_reply(&[(
        "running",
        "shell",
        r#"{"command":"touch running; exec sleep 60"}"#,
    )]));
    for attempt in 1..=5 {
        let requests = env.fake.requests().len();
        let (mut child, _, _) = serve(env, Hold::Long);
        let worker = worker_pid(child.id(), sid, None);
        if attempt == 1 {
            let running = Path::new(&env.work()).join("running");
            poll("second shell", || running.exists().then_some(()));
        } else {
            assert_eq!(
                env.fake.wait_requests(requests + 1, WAIT).len(),
                requests + 1
            );
        }
        child.kill().expect("kill supervisor");
        wait_exit(&mut child);
        wait_gone(worker);
        assert_eq!(attempts(env, sid), attempt);
        assert_eq!(env.last_state(sid)["state"], "running");
        if attempt == 2 {
            rewrite_open_turn(env, sid);
        }
    }
    let log = refused_start(env, sid, env.command("serve", Hold::Long));
    assert!(
        log.iter()
            .any(|l| l.contains("limit of 5 crash recoveries"))
    );
    assert_eq!(attempts(env, sid), 5);
    let last = env.last_state(sid);
    assert_eq!(last["state"], "failed");
    assert_eq!(last["status"], "failed");
    assert_eq!(last["turn"], 1);
    assert_eq!(last["reason"], "crash_loop");
}

#[test]
fn durable_crash_resume_cap_and_graceful_stop() {
    let env = Env::new("");
    let sid = stopped_turn(&env);
    for n in 1..=6 {
        let (mut child, _, _) = serve(&env, Hold::Long);
        assert_eq!(env.fake.wait_requests(n + 1, WAIT).len(), n + 1);
        stop_serve(&mut child);
        let records = env.records(&sid);
        let markers: Vec<_> = records.iter().filter(|r| r["k"] == "recovery").collect();
        assert_eq!(markers.len(), 1 + 2 * n);
        assert_eq!(markers[2 * n - 1]["kind"], "graceful_resume");
        assert_eq!(markers[2 * n]["kind"], "graceful_stop");
        assert_eq!(attempts(&env, &sid), 0);
        assert_eq!(env.last_state(&sid)["turn"], 1);
    }
    crash_at_start(&env, "recovery_spawn");
    assert_eq!(
        env.records(&sid).last().expect("marker")["kind"],
        "graceful_resume"
    );
    assert_eq!(attempts(&env, &sid), 0);
    crash_across_rewrites(&env, &sid);
    a_fourth_crash_within_ten_minutes_fails_the_session();
}

#[test]
fn retrying_a_failed_spawn_charges_only_one_recovery() {
    if nix::unistd::geteuid().is_root() {
        return;
    }
    let env = Env::new("");
    let (mut child, mut client) = stdio_unready(&env, Hold::Long, Stdio::piped());
    let lines = log_lines(&mut child);
    client.hello(None);
    let sid = client.create(&env, Some("go"));
    client.all_started(&[&sid]);
    let worker = worker_pid(child.id(), &sid, None);
    stepping(worker);
    let limit = set_nproc(child.id(), "1");
    signal(worker, Signal::SIGKILL);
    log_line(&lines, "cannot start a worker");
    assert_eq!(attempts(&env, &sid), 1);
    set_nproc(child.id(), &limit);
    client.until("restart", is_event(&sid, "engine.resumed"));
    assert_eq!(attempts(&env, &sid), 1);
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

#[test]
fn only_the_first_effect_of_each_step_needs_a_sync() {
    let env = Env::new("");
    env.fake.push(tool_reply(&[
        ("one", "shell", r#"{"command":"true"}"#),
        ("two", "write", r#"{"path":"first","content":"ok"}"#),
    ]));
    env.fake.push(tool_reply(&[
        ("three", "read", r#"{"path":"first"}"#),
        ("four", "write", r#"{"path":"second","content":"blocked"}"#),
    ]));
    let mut command = env.command("stdio", Hold::None);
    command.env(SYNC_EIO, "write");
    let (mut child, mut client) = stdio_from(command);
    client.hello(None);
    let sid = client.create(&env, Some("go"));
    let finished = client.since(0, "storage failure", is_event(&sid, "turn.finished"));
    assert_eq!(finished["data"]["error"]["kind"], "storage");
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
    let records = env.records(&sid);
    let results: Vec<_> = records
        .iter()
        .filter(|r| r["k"] == "tool_result" && r["ok"] == true)
        .map(|r| r["call_id"].as_str().expect("id"))
        .collect();
    assert_eq!(results, ["one", "two", "three"]);
    assert_eq!(
        fs::read_to_string(Path::new(&env.work()).join("first")).expect("written"),
        "ok"
    );
    assert!(!Path::new(&env.work()).join("second").exists());
}

fn resume_once(env: &Env, sid: &str, expected: u64) {
    let count = env.fake.requests().len() + 1;
    let (mut child, _, _) = serve(env, Hold::Long);
    assert_eq!(env.fake.wait_requests(count, WAIT).len(), count);
    stop_serve(&mut child);
    assert_eq!(attempts(env, sid), expected);
    assert_eq!(env.last_state(sid)["turn"], 1);
}

#[test]
fn interrupt_during_sync_leaves_the_call_for_turn_close() {
    let env = Env::new("");
    let pause = env.tmp.path().join("pause");
    fs::write(&pause, "").expect("pause");
    env.fake.push(tool_reply(&[(
        "effect",
        "write",
        r#"{"path":"ran","content":"new"}"#,
    )]));
    let mut command = env.command("stdio", Hold::None);
    command
        .env("CTX_AGENT_TEST_SYNC_PAUSE", &pause)
        .stderr(Stdio::piped());
    let (mut child, mut client) = stdio_from(command);
    let lines = log_lines(&mut child);
    client.hello(None);
    let sid = client.create(&env, Some("go"));
    log_line(&lines, "waiting at write sync");
    let id = client.request("session.interrupt", &json!({"session":sid}));
    log_line(&lines, "worker received session.interrupt");
    fs::remove_file(pause).expect("release sync");
    let (response, _) = client.until("interrupt", is_res(&id));
    assert_eq!(response["ok"], true);
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
    let rest = client.drain();
    assert!(
        !client
            .seen
            .iter()
            .chain(&rest)
            .any(is_event(&sid, "tool.started"))
    );
    assert!(!Path::new(&env.work()).join("ran").exists());
    let records = env.records(&sid);
    let results: Vec<_> = records.iter().filter(|r| r["k"] == "tool_result").collect();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0]["call_id"], "effect");
    assert_eq!(
        results[0]["content"][0]["text"],
        "[not run: the turn was interrupted]"
    );
    assert_eq!(env.last_state(&sid)["reason"], "interrupted");
}

fn append_bytes(env: &Env, sid: &str, bytes: &[u8]) {
    let mut file = fs::OpenOptions::new()
        .append(true)
        .open(env.transcript(sid))
        .expect("open");
    file.write_all(bytes).expect("append");
    file.sync_all().expect("sync");
}

#[test]
fn a_renamed_repair_needs_directory_sync_on_reopen() {
    let env = Env::new("");
    let sid = leave_open_turn(&env);
    append_bytes(&env, &sid, b"{");
    let path = env.transcript(&sid);
    let original = fs::read(&path).expect("torn segment");
    let mut command = env.command("serve", Hold::None);
    command.env(SYNC_EIO, "repair");
    let log = refused_start(&env, &sid, command);
    assert!(log.iter().any(|l| l.contains("os error 5")));
    assert!(!path.with_file_name("transcript.jsonl.repair.tmp").exists());
    assert_eq!(fs::read(&path).expect("original segment"), original);
    crash_at_start(&env, "repair_rename");
    let repaired = env.records(&sid);
    assert_eq!(repaired.last().expect("repair")["k"], "tail_repaired");
    env.fake.push(tool_reply(&[(
        "effect",
        "write",
        r#"{"path":"ran","content":"yes"}"#,
    )]));
    let mut command = env.command("serve", Hold::None);
    command.env(SYNC_EIO, "directory");
    let log = refused_start(&env, &sid, command);
    assert!(log.iter().any(|l| l.contains("os error 5")));
    assert_eq!(env.records(&sid), repaired);
    let effect = Path::new(&env.work()).join("ran");
    assert!(!effect.exists());
    let (mut child, _, _) = serve(&env, Hold::None);
    poll("resumed effect", || effect.exists().then_some(()));
    stop_serve(&mut child);
    assert_eq!(fs::read_to_string(effect).expect("effect"), "yes");
    assert_eq!(attempts(&env, &sid), 1);
}

#[test]
fn default_store_cap_measures_free_space_after_repair_cleanup() {
    let env = Env::new("");
    let (mut child, mut client) = stdio(&env, Hold::None);
    let idle = client.create(&env, None);
    let other = client.create(&env, None);
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
    let active = env.transcript(&other);
    let copy = active.with_file_name("transcript.jsonl.repair.tmp");
    fs::copy(&active, &copy).expect("abandoned repair");
    crash_at_start(&env, "store_statvfs");
    assert!(!copy.exists());
    fs::copy(&active, &copy).expect("abandoned repair");
    let (mut child, addr, token) = serve(&env, Hold::None);
    let mut client = connected(&addr, &token);
    assert_eq!(client.row(&idle)["state"], "created");
    assert!(!copy.exists());
    stop_serve(&mut child);
}

#[test]
fn abandoned_repair_is_discarded_before_store_eviction() {
    let env = Env::new("");
    let (mut child, mut client) = stdio(&env, Hold::None);
    let idle = client.create(&env, None);
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
    let sid = leave_open_turn(&env);
    append_bytes(&env, &sid, b"{");
    let state = StateDir::new(env.state());
    let cap = state.session_size(&sid).expect("size") + state.session_size(&idle).expect("size");
    crash_at_start(&env, "repair_copy");
    let copy = env
        .transcript(&sid)
        .with_file_name("transcript.jsonl.repair.tmp");
    let copied = copy.metadata().expect("repair copy").len();
    assert!(copied > 0 && copied < env.transcript(&sid).metadata().expect("active").len());
    assert!(
        state.session_size(&sid).expect("size") + state.session_size(&idle).expect("size") > cap
    );
    let config = env.tmp.path().join("etc/config.toml");
    let mut file = fs::OpenOptions::new()
        .append(true)
        .open(config)
        .expect("config");
    writeln!(file, "max_store_bytes = {cap}").expect("cap");
    let mut command = env.command("serve", Hold::None);
    command.env(SYNC_EIO, "repair");
    let (mut child, addr, token) = serve_from(&env, command);
    let mut client = connected(&addr, &token);
    assert_eq!(client.row(&idle)["state"], "created");
    assert!(!copy.exists());
    assert!(env.transcript(&idle).exists());
    stop_serve(&mut child);
}

#[test]
fn graceful_stop_sync_error_ends_the_turn_across_restart() {
    let env = Env::new("");
    let mut command = env.command("serve", Hold::Long);
    command.env(SYNC_EIO, "graceful_stop");
    let (mut child, addr, token) = serve_from(&env, command);
    let mut client = Client::ws(&addr);
    client.hello(Some(&token));
    let sid = client.create(&env, Some("go"));
    client.all_started(&[&sid]);
    assert_eq!(env.fake.wait_requests(1, WAIT).len(), 1);
    stop_serve(&mut child);
    let frames = client.drain();
    let finished: Vec<_> = frames
        .iter()
        .filter(|f| is_event(&sid, "turn.finished")(f))
        .collect();
    assert_eq!(finished.len(), 1);
    assert_eq!(finished[0]["data"]["error"]["kind"], "storage");
    let failed: Vec<_> = frames
        .iter()
        .filter(|f| is_state(&sid, "failed")(f))
        .collect();
    assert_eq!(failed.len(), 1);
    assert_eq!(failed[0]["data"]["reason"], "storage");
    assert_eq!(env.last_state(&sid)["reason"], "storage");
    refused_start(&env, &sid, env.command("serve", Hold::None));
    assert!(!env.records(&sid).iter().any(|r| r["k"] == "recovery"));
    assert_eq!(env.fake.requests().len(), 1);
}

fn seed_attempts(env: &Env, sid: &str, count: u64) {
    let record =
        json!({"k":"recovery", "turn":1, "at":env.last_state(sid)["at"], "kind":"attempt"});
    append_bytes(
        env,
        sid,
        format!("{record}\n")
            .repeat(usize::try_from(count).expect("count"))
            .as_bytes(),
    );
    assert_eq!(attempts(env, sid), count);
}

fn connected(addr: &str, token: &str) -> Client {
    let mut client = Client::ws(addr);
    client.hello(Some(token));
    client
}

fn assert_turn_two(env: &Env, sid: &str, inputs: usize) {
    let records = env.records(sid);
    let end = records
        .iter()
        .position(|r| r["reason"] == "crash_loop")
        .expect("crash loop");
    let last_send = records
        .iter()
        .rposition(|r| r["k"] == "queued")
        .expect("queued");
    assert!(end < last_send);
    assert_eq!(records[end]["turn"], 1);
    assert_eq!(records[end]["status"], "failed");
    let users: Vec<_> = records
        .iter()
        .filter(|r| r["k"] == "user" && r["turn"] == 2)
        .collect();
    assert_eq!(users.len(), inputs + 1);
    assert!(users[..inputs].iter().all(|r| r["origin"] == "client"));
    assert_eq!(users[inputs]["origin"], "note");
    assert!(users[inputs]["listener"]["active"].is_string());
    assert_eq!(env.last_state(sid)["turn"], 2);
    assert_eq!(env.last_state(sid)["state"], "completed");
}

#[test]
fn send_settles_a_capped_resume_before_accepting_input() {
    let env = Env::new("");
    let sid = leave_open_turn(&env);
    seed_attempts(&env, &sid, 5);
    let lock = env.hold_lock(&sid);
    let (mut child, addr, token) = serve(&env, Hold::None);
    let mut client = connected(&addr, &token);
    assert_eq!(client.row(&sid)["state"], "running");
    drop(lock);
    client.ok("session.send", &json!({"session":sid,"text":"next"}));
    assert_eq!(env.fake.wait_requests(2, WAIT).len(), 2);
    poll("turn two", || {
        (client.row(&sid)["state"] == "completed").then_some(())
    });
    stop_serve(&mut child);
    assert_turn_two(&env, &sid, 1);
}

#[test]
fn startup_crash_loop_leaves_queued_input_for_the_next_send() {
    let env = Env::new("");
    let sid = leave_open_turn(&env);
    seed_attempts(&env, &sid, 5);
    let mut queued = env
        .records(&sid)
        .into_iter()
        .find(|r| r["k"] == "queued")
        .expect("input");
    queued["q"] = json!(2);
    append_bytes(&env, &sid, format!("{queued}\n").as_bytes());
    let (mut child, addr, token) = serve(&env, Hold::None);
    let mut client = connected(&addr, &token);
    let row = client.row(&sid);
    assert_eq!(row["state"], "failed");
    assert_eq!(row["scheduled"], false);
    assert_eq!(row["queued"], 1);
    assert!(!has_worker(child.id(), &sid));
    assert_eq!(env.fake.requests().len(), 1);
    client.ok("session.attach", &json!({"session":sid}));
    client.ok("session.send", &json!({"session":sid,"text":"next"}));
    client.since(0, "turn two", is_event(&sid, "turn.finished"));
    stop_serve(&mut child);
    assert_turn_two(&env, &sid, 2);
}

fn gated_sync(env: &Env, command: &mut Command, boundary: &str, rollback_fails: bool) -> PathBuf {
    let gate = env.tmp.path().join("eio");
    fs::write(&gate, "").expect("enable fault");
    command
        .env(SYNC_EIO, boundary)
        .env("CTX_AGENT_TEST_SYNC_EIO_GATE", &gate);
    if rollback_fails {
        command.env("CTX_AGENT_TEST_TRUNCATE_READ_ONLY", "1");
    }
    gate
}

#[test]
fn standalone_open_turn_retries_sync_without_client_input() {
    for rollback_fails in [false, true] {
        let env = Env::new("");
        let sid = leave_open_turn(&env);
        let row = start_scan_row(&env, &sid);
        assert_eq!(row["state"], "running");
        assert_eq!(row["queued"], 0);
        let mut command = env.command("serve", Hold::None);
        let gate = gated_sync(&env, &mut command, "attempt", rollback_fails);
        let (mut child, lines) = logged_serve(command);
        log_line(&lines, "cannot record recovery");
        log_line(&lines, " listening on ");
        log_line(&lines, "cannot record recovery");
        assert!(
            !env.transcript(&sid)
                .with_file_name("transcript.jsonl.repair.tmp")
                .exists()
        );
        assert!(!has_worker(child.id(), &sid));
        assert_eq!(env.fake.requests().len(), 1);
        assert_eq!(attempts(&env, &sid), u64::from(rollback_fails));
        fs::remove_file(gate).expect("restore sync");
        poll("resumed turn", || {
            (env.last_state(&sid)["state"] == "completed").then_some(())
        });
        stop_serve(&mut child);
        assert_eq!(env.fake.requests().len(), 2);
        assert_eq!(attempts(&env, &sid), 1);
        assert_eq!(env.last_state(&sid)["turn"], 1);
    }
}

fn retry_committed_send(boundary: &str, rollback_fails: bool) {
    let env = Env::new("");
    let sid = if boundary == "attempt" {
        leave_open_turn(&env)
    } else {
        stopped_turn(&env)
    };
    let counted = u64::from(boundary == "attempt");
    let mut command = env.command("serve", Hold::None);
    let gate = gated_sync(&env, &mut command, boundary, rollback_fails);
    let (mut child, addr, token) = serve_from(&env, command);
    let mut client = connected(&addr, &token);
    client.ok("session.attach", &json!({"session":sid}));
    let sent = client.ok(
        "session.send",
        &json!({"session":sid,"text":"next","model":"other"}),
    );
    assert_eq!(sent, json!({"queued":true,"position":1}));
    let switch = client.since(0, "model switch", is_event(&sid, "agent.model"));
    assert_eq!(switch["data"]["model"], "other");
    assert_eq!(client.row(&sid)["queued"], 1);
    assert_eq!(
        env.records(&sid)
            .iter()
            .filter(|r| r["kind"] == boundary)
            .count(),
        usize::from(rollback_fails)
    );
    assert!(!has_worker(child.id(), &sid));
    let path = env.transcript(&sid);
    let before = fs::read(&path).expect("queued input");
    let inode = path.metadata().expect("original").ino();
    fs::remove_file(gate).expect("restore sync");
    client.since(0, "second turn", |f| {
        is_event(&sid, "turn.finished")(f) && f["data"]["turn"] == 2
    });
    stop_serve(&mut child);
    assert_eq!(attempts(&env, &sid), counted);
    assert!(fs::read(&path).expect("resumed").starts_with(&before));
    if rollback_fails {
        assert_ne!(path.metadata().expect("replacement").ino(), inode);
    }
    let records = env.records(&sid);
    assert_eq!(records.iter().filter(|r| r["kind"] == boundary).count(), 1);
    assert_eq!(
        records
            .iter()
            .filter(|r| r["k"] == "queued" && r["model"] == "other")
            .count(),
        1
    );
    assert_eq!(
        records
            .iter()
            .filter(|r| r["k"] == "user" && r["turn"] == 2)
            .count(),
        1
    );
    assert_eq!(env.fake.requests().len(), 3);
}

#[test]
fn recovery_sync_failure_preserves_the_send_and_model_switch() {
    retry_committed_send("attempt", false);
    retry_committed_send("attempt", true);
    retry_committed_send("graceful_resume", true);
}

fn leave_child_one_attempt_from_cap(env: &Env) -> (String, String) {
    let (mut first, mut client) = stdio(env, Hold::Long);
    let parent = client.create(env, None);
    let created = client.ok(
        "session.create",
        &json!({"cwd":env.work(),"parent":parent,"input":"go"}),
    );
    let sid = created["session"].as_str().expect("child");
    client.all_started(&[sid]);
    let worker = worker_pid(first.id(), sid, None);
    assert_eq!(env.fake.wait_requests(1, WAIT).len(), 1);
    first.kill().expect("kill supervisor");
    wait_exit(&mut first);
    wait_gone(worker);
    seed_attempts(env, sid, 4);
    (parent, sid.to_owned())
}

#[derive(Clone, Copy)]
enum EndFault {
    None,
    ReadOnly,
    Sync { rollback_fails: bool },
}

fn capped_child(fault: EndFault) {
    let env = Env::new("");
    let (parent, child_id) = leave_child_one_attempt_from_cap(&env);
    let sid = child_id.as_str();
    let mut command = env.command("serve", Hold::Long);
    let gate = match fault {
        EndFault::Sync { rollback_fails } => {
            Some(gated_sync(&env, &mut command, "state", rollback_fails))
        }
        _ => None,
    };
    let (mut child, addr, token) = serve_from(&env, command);
    let mut client = connected(&addr, &token);
    client.ok("session.attach", &json!({"session":parent}));
    client.ok("session.attach", &json!({"session":sid}));
    assert_eq!(env.fake.wait_requests(2, WAIT).len(), 2);
    assert_eq!(attempts(&env, sid), 5);
    let path = env.transcript(sid);
    if matches!(fault, EndFault::ReadOnly) {
        fs::set_permissions(&path, fs::Permissions::from_mode(0o400)).expect("read only");
    }
    signal(worker_pid(child.id(), sid, None), Signal::SIGKILL);
    let (finished, _) = client.until("capped turn", is_event(sid, "turn.finished"));
    assert_eq!(finished["data"]["turn"], 1);
    assert_eq!(finished["data"]["error"]["kind"], "crash_loop");
    let (failed, _) = client.until("failed state", is_state(sid, "failed"));
    assert_eq!(failed["data"]["reason"], "crash_loop");
    assert_eq!(client.row(sid)["state"], "failed");
    assert!(!has_worker(child.id(), sid));
    if !matches!(fault, EndFault::None) {
        let retained = matches!(
            fault,
            EndFault::Sync {
                rollback_fails: true
            }
        );
        let inode = path.metadata().expect("original").ino();
        let before = fs::read(&path).expect("after failure");
        let update = json!({"session":sid,"title":"after"});
        if retained {
            client.ok("session.send", &json!({"session":parent,"text":"check"}));
            client.all_started(&[&parent]);
        }
        let error = client.error("session.update", &update);
        assert_eq!(error["code"], "internal");
        assert!(!client.seen.iter().any(is_event(&parent, "child.finished")));
        if let Some(gate) = gate {
            fs::remove_file(gate).expect("restore sync");
        } else {
            fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).expect("restore write");
        }
        assert_eq!(fs::read(&path).expect("still blocked"), before);
        assert_eq!(
            env.last_state(sid)["state"],
            if retained { "failed" } else { "running" }
        );
        client.ok("session.update", &update);
        if retained {
            assert_ne!(path.metadata().expect("replacement").ino(), inode);
            assert!(fs::read(&path).expect("settled").starts_with(&before));
        }
        let records = env.records(sid);
        assert_eq!(
            records
                .iter()
                .filter(|r| r["reason"] == "crash_loop")
                .count(),
            1
        );
        assert_eq!(records[records.len() - 2]["reason"], "crash_loop");
        assert_eq!(records.last().expect("update")["k"], "meta");
    }
    assert_child_failure(&env, &mut child, &mut client, &parent, sid, "crash_loop");
}

fn assert_child_failure(
    env: &Env,
    child: &mut Child,
    client: &mut Client,
    parent: &str,
    sid: &str,
    reason: &str,
) {
    let wake = client.since(0, "parent wake", is_event(parent, "child.finished"));
    assert_eq!(wake["data"]["child"], sid);
    assert_eq!(wake["data"]["child_turn"], 1);
    assert_eq!(wake["data"]["status"], "failed");
    assert_eq!(env.last_state(sid)["reason"], reason);
    stop_serve(child);
    let rest = client.drain();
    assert_eq!(
        client
            .seen
            .iter()
            .chain(&rest)
            .filter(|f| is_event(parent, "child.finished")(f))
            .count(),
        1
    );
    let records = env.records(parent);
    let mut queued = records
        .iter()
        .filter(|r| r["k"] == "queued" && r["child"] == sid);
    let wake = queued.next().expect("queued wake");
    assert_eq!(wake["child_turn"], 1);
    let text = wake["content"][0]["text"].as_str().expect("wake text");
    assert!(
        text.contains(&format!("finished: failed: {reason}")),
        "{text}"
    );
    assert!(queued.next().is_none());
}

#[test]
fn durable_crash_loop_wakes_the_parent() {
    capped_child(EndFault::None);
}

#[test]
fn durable_crash_loop_is_owed_on_a_read_only_transcript() {
    if !nix::unistd::geteuid().is_root() {
        capped_child(EndFault::ReadOnly);
    }
}

#[test]
fn durable_crash_loop_settles_after_state_sync_failure() {
    for rollback_fails in [false, true] {
        capped_child(EndFault::Sync { rollback_fails });
    }
}

#[test]
fn crash_loop_wakes_the_parent_when_the_settled_transcript_cannot_be_read() {
    if nix::unistd::geteuid().is_root() {
        return;
    }
    let env = Env::new("");
    let (parent, sid) = leave_child_one_attempt_from_cap(&env);
    let mut command = env.command("serve", Hold::Long);
    let gate = gated_sync(&env, &mut command, "state", true);
    let pause = env.tmp.path().join("pause");
    command.env("CTX_AGENT_TEST_SYNC_PAUSE", &pause);
    let (mut child, addr, token) = serve_from(&env, command);
    let mut client = connected(&addr, &token);
    client.ok("session.attach", &json!({"session":parent}));
    client.ok("session.attach", &json!({"session":sid}));
    assert_eq!(env.fake.wait_requests(2, WAIT).len(), 2);
    signal(worker_pid(child.id(), &sid, None), Signal::SIGKILL);
    client.since(0, "failed turn", is_state(&sid, "failed"));
    assert_eq!(env.last_state(&sid)["reason"], "crash_loop");
    assert!(!client.seen.iter().any(is_event(&parent, "child.finished")));

    fs::remove_file(gate).expect("restore sync");
    fs::write(&pause, "").expect("pause replacement");
    let update = json!({"session":sid,"title":"after"});
    let id = client.request("session.update", &update);
    let path = env.transcript(&sid);
    let tmp = path.with_file_name("transcript.jsonl.repair.tmp");
    poll("replacement opened for sync", || tmp.exists().then_some(()));
    fs::set_permissions(&tmp, fs::Permissions::from_mode(0o200)).expect("deny reads");
    fs::remove_file(pause).expect("allow sync and rename");
    let (reply, _) = client.until("update refused", is_res(&id));
    assert_eq!(reply["error"]["code"], "internal");
    let error = fs::File::open(&path).expect_err("write-only replacement");
    assert_eq!(error.kind(), io::ErrorKind::PermissionDenied);
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).expect("restore reads");
    assert!(client.seen.iter().any(is_event(&parent, "child.finished")));
    client.ok("session.update", &update);
    assert_child_failure(&env, &mut child, &mut client, &parent, &sid, "crash_loop");
}

#[test]
fn failed_completion_sync_and_rollback_keep_storage_failure_until_settlement() {
    let env = Env::new("");
    let mut command = env.command("serve", Hold::None);
    let gate = gated_sync(&env, &mut command, "state", true);
    let (mut child, addr, token) = serve_from(&env, command);
    let mut client = connected(&addr, &token);
    let parent = client.create(&env, None);
    let created = client.ok(
        "session.create",
        &json!({"cwd":env.work(),"parent":parent,"input":"go"}),
    );
    let sid = created["session"].as_str().expect("child");
    let finished = client.since(0, "storage failure", is_event(sid, "turn.finished"));
    assert_eq!(finished["data"]["error"]["kind"], "storage");
    client.since(0, "failed state", is_state(sid, "failed"));
    poll("worker exit", || {
        (!has_worker(child.id(), sid)).then_some(())
    });
    let row = client.row(sid);
    assert_eq!(row["state"], "failed");
    assert_eq!(row["reason"], "storage");
    let update = json!({"session":sid,"title":"after"});
    assert_eq!(client.error("session.update", &update)["code"], "internal");
    assert_eq!(client.row(sid)["reason"], "storage");
    assert!(!client.seen.iter().any(is_event(&parent, "child.finished")));
    let records = env.records(sid);
    assert!(records.iter().any(|r| r["state"] == "completed"));
    let path = env.transcript(sid);
    assert_eq!(env.last_state(sid)["reason"], "storage");
    let inode = path.metadata().expect("unsynced transcript").ino();
    fs::remove_file(gate).expect("restore sync");
    client.ok("session.update", &update);
    assert_ne!(path.metadata().expect("settled transcript").ino(), inode);
    assert_eq!(client.row(sid)["reason"], "storage");
    assert!(!client.seen.iter().any(is_state(sid, "completed")));
    assert_child_failure(&env, &mut child, &mut client, &parent, sid, "storage");
}

fn queue_restart_input(env: &Env, sid: &str) {
    use ctx_agent::store::{InputPart, QueuedInput};
    let (mut session, _) = WorkerSession::open(&StateDir::new(env.state()), sid).expect("session");
    session
        .queue_input(QueuedInput {
            origin: ctx_agent::protocol::Origin::Client,
            parts: vec![InputPart::Text("resume".into())],
            provider: None,
            model: None,
            effort: None,
            wake: None,
        })
        .expect("durable pending input");
}

fn wake_shell(env: &Env, hint: &str, id: &str) {
    let send = hint.replace("<text>", id);
    let command = format!(r#"{send} && printf '%s\n' "$CTX_AGENT_LISTEN" "$CTX_AGENT_CONFIG""#);
    let args = json!({"command":command}).to_string();
    env.fake.push(tool_reply(&[(id, "shell", &args)]));
}

fn wait_for_wake(env: &Env, sid: &str, id: &str, addr: &str, config: &Path) {
    poll("wake delivered", || {
        let records = env.records(sid);
        let event = records.iter().find(|r| {
            r["k"] == "user" && r["origin"] == "event" && r["content"][0]["text"] == id
        })?;
        let state = records.iter().rev().find(|r| r["k"] == "state")?;
        (state["state"] == "completed" && state["turn"] == event["turn"]).then_some(())
    });
    let result = env
        .records(sid)
        .into_iter()
        .find(|r| r["k"] == "tool_result" && r["call_id"] == id)
        .expect("shell result");
    assert_eq!(result["ok"], true);
    let output = result["content"][0]["text"].as_str().expect("output");
    assert!(output.contains(&format!("{addr}\n{}", config.display())));
}

#[test]
fn send_wake_hint_config_listen_restart_and_disabled() {
    let env = Env::with_tables("", "", "[listen]\nenabled = false");
    let config = env.tmp.path().join("etc/worker's settings.toml");
    fs::rename(env.tmp.path().join("etc/config.toml"), &config).expect("config");
    env.fake.set_default(Some(Hold::None.reply()));
    let command = || {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_ctx-agent"));
        cmd.args(["serve", "--config"])
            .arg(&config)
            .arg("--state-dir")
            .arg(env.state())
            .env("CTX_AGENT_LISTEN", "127.0.0.1:1")
            .env("CTX_AGENT_CONFIG", "missing.toml");
        cmd
    };
    let (mut first, addr, token) = serve_from(&env, command());
    assert!(!addr.ends_with(":0"));
    let mut client = Client::ws(&addr);
    client.hello(Some(&token));
    let sid = client.create(&env, None);
    let initial = env.records(&sid)[1].clone();
    let context = initial["content"][0]["text"].as_str().expect("environment");
    assert!(context.contains(&addr) && context.contains("CTX_AGENT_CONFIG"));
    let hint = context
        .lines()
        .find(|s| s.ends_with(r#" send -- "$CTX_AGENT_SESSION" '<text>'"#))
        .expect("wake command");
    assert!(hint.starts_with('\''));
    wake_shell(&env, hint, "first");
    let status = Command::new(env!("CARGO_BIN_EXE_ctx-agent"))
        .args(["send", "--config"])
        .arg(&config)
        .args(["--listen", &addr, "--", &sid, "start"])
        .env("CTX_AGENT_LISTEN", "127.0.0.1:1")
        .env("CTX_AGENT_CONFIG", "missing.toml")
        .status()
        .expect("send");
    assert!(status.success());
    wait_for_wake(&env, &sid, "first", &addr, &config);
    stop_serve(&mut first);
    let resumed = env.fake.requests().len();
    queue_restart_input(&env, &sid);
    wake_shell(&env, hint, "second");
    let reserved = TcpListener::bind(&addr).expect("reserve the previous port");
    let (mut second, new_addr, _) = serve_from(&env, command());
    drop(reserved);
    assert_ne!(new_addr, addr);
    assert!(!new_addr.ends_with(":0"));
    wait_for_wake(&env, &sid, "second", &new_addr, &config);
    stop_serve(&mut second);
    let records = env.records(&sid);
    let notes: Vec<_> = records.iter().filter(|r| r["origin"] == "note").collect();
    assert_eq!(notes.len(), 1);
    assert_eq!(notes[0]["listener"]["active"], new_addr);
    let update = notes[0]["content"][0]["text"]
        .as_str()
        .expect("updated command");
    assert!(update.contains(&new_addr) && update.contains(hint));
    assert_restart_notice(&env, resumed, update);
    assert_eq!(records[1], initial);
    let disabled_at = env.fake.requests().len();
    queue_restart_input(&env, &sid);
    let args = json!({"command":r#"test -z "${CTX_AGENT_LISTEN+x}" && echo disabled"#}).to_string();
    env.fake.push(tool_reply(&[("off", "shell", &args)]));
    let remote = Remote::plain();
    let mut disabled = command()
        .args(["--no-listen", "--connect"])
        .arg(format!("ws://127.0.0.1:{}/connect", remote.port()))
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .spawn()
        .expect("serve");
    let result = poll("disabled shell", || {
        env.records(&sid)
            .into_iter()
            .find(|r| r["k"] == "tool_result" && r["call_id"] == "off")
    });
    stop_serve(&mut disabled);
    assert_eq!(result["ok"], true);
    assert!(
        result["content"][0]["text"]
            .as_str()
            .expect("shell output")
            .contains("disabled")
    );
    let records = env.records(&sid);
    assert_eq!(records[1], initial);
    let notes: Vec<_> = records.iter().filter(|r| r["origin"] == "note").collect();
    assert_eq!(notes.len(), 2);
    assert_eq!(notes[1]["listener"], "disabled");
    let withdrawal = notes[1]["content"][0]["text"].as_str().expect("withdrawal");
    assert!(withdrawal.contains("unavailable"));
    assert_restart_notice(&env, disabled_at, withdrawal);
}

fn assert_restart_notice(env: &Env, first: usize, expected: &str) {
    let request = env.fake.requests()[first].json();
    let messages = request["messages"].as_array().expect("messages");
    let notice = messages.last().expect("first request after restart");
    assert_eq!(notice["role"], "user");
    assert_eq!(notice["content"][0]["text"], expected);
}

const BUDGET_MODEL: &str = "claude-sonnet-4-5";
const LIMITED_MODEL: &str = "[providers.fake.models.\"claude-sonnet-4-5\"]\nmax_output = 20000\n";

fn live_switch(from: &str, to: &str, valid: bool) {
    let env = Env::with_tables("", "", LIMITED_MODEL);
    let gate = env.tmp.path().join("release");
    let mut frames = anthropic_stream(&[Block::text(&["done"])], "end_turn", Tokens::default());
    frames.insert(0, Frame::gate(&gate));
    env.fake.push(Reply::sse(frames));
    let (mut child, mut client) = stdio(&env, Hold::None);
    let created = client.ok(
        "session.create",
        &json!({"cwd":env.work(),"model":from,"input":"start"}),
    );
    let sid = created["session"].as_str().expect("session");
    assert_eq!(env.fake.wait_requests(1, WAIT).len(), 1);
    let switch = client.ok(
        "session.send",
        &json!({"session":sid,"text":"switch","model":to}),
    );
    assert_eq!(switch["position"], 1);
    let high = json!({"session":sid,"text":"raise","effort":"high"});
    if valid {
        assert_eq!(client.ok("session.send", &high)["position"], 2);
    } else {
        let error = client.error("session.send", &high);
        assert_eq!(error["code"], "invalid");
        assert!(
            error["message"]
                .as_str()
                .expect("message")
                .contains("20480")
        );
        let low = client.ok(
            "session.send",
            &json!({"session":sid,"text":"lower","effort":"low"}),
        );
        assert_eq!(low["position"], 2);
    }
    fs::write(gate, "").expect("release");
    for turn in 1..=2 {
        let (end, _) = client.until("turn end", is_event(sid, "turn.finished"));
        assert_eq!(end["data"]["turn"], turn);
        assert_eq!(end["data"]["status"], "completed");
    }
    let requests = env.fake.requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[1].json()["model"], to);
    assert_eq!(
        requests[1].json()["messages"].to_string().contains("raise"),
        valid
    );
    client.close_stdin();
    assert!(wait_exit(&mut child).success());
}

#[test]
fn live_switch_rejects_effort_above_the_queued_models_cap() {
    live_switch("fake-model", BUDGET_MODEL, false);
}

#[test]
fn live_switch_accepts_effort_supported_by_the_queued_model() {
    live_switch(BUDGET_MODEL, "fake-model", true);
}

#[test]
fn surviving_note_reserves_the_step_of_a_corrupt_outcome() {
    let env = Env::new("max_steps_per_turn = 2");
    let empty = || Reply::sse(anthropic_stream(&[], "end_turn", Tokens::default()));
    env.fake.push(empty());
    let (mut child, mut client) = stdio(&env, Hold::Long);
    let sid = client.create(&env, Some("go"));
    assert_eq!(env.fake.wait_requests(2, WAIT).len(), 2);
    let pid = worker_pid(child.id(), &sid, None);
    child.kill().expect("stop");
    child.wait().expect("reap");
    wait_gone(pid);
    let path = env.transcript(&sid);
    let original = fs::read_to_string(&path).expect("transcript");
    let damaged = original.replacen(r#""k":"step_outcome""#, r#""k":"unreadable""#, 1);
    assert_ne!(original, damaged);
    fs::write(path, damaged).expect("damage outcome");
    env.fake.push(empty());
    let (mut child, _, _) = serve(&env, Hold::None);
    poll("resumed turn", || {
        (env.last_state(&sid)["state"] != "running").then_some(())
    });
    stop_serve(&mut child);
    let steps: Vec<_> = env
        .records(&sid)
        .iter()
        .filter_map(|r| r["for_step"].as_u64())
        .collect();
    assert_eq!(steps, [1, 2]);
    assert_eq!(env.last_state(&sid)["reason"], "step_limit");
    assert_eq!(env.fake.requests().len(), 3);
}

#[test]
fn failed_resume_runs_the_queued_model_switch() {
    let env = Env::new("");
    let (mut child, mut client) = stdio(&env, Hold::Long);
    let created = client.ok(
        "session.create",
        &json!({"cwd":env.work(),"input":"start","model":BUDGET_MODEL,"effort":"high"}),
    );
    let sid = created["session"].as_str().expect("session");
    assert_eq!(env.fake.wait_requests(1, WAIT).len(), 1);
    let queued = client.ok(
        "session.send",
        &json!({"session":sid,"model":"fake-model","text":"continue"}),
    );
    assert_eq!(queued["position"], 1);
    let pid = worker_pid(child.id(), sid, None);
    child.kill().expect("stop");
    child.wait().expect("reap");
    wait_gone(pid);
    let mut config = fs::OpenOptions::new()
        .append(true)
        .open(env.tmp.path().join("etc/config.toml"))
        .expect("config");
    writeln!(config, "{LIMITED_MODEL}").expect("lower cap");
    let (mut child, _, _) = serve(&env, Hold::None);
    let requests = env.fake.wait_requests(2, WAIT);
    assert_eq!(requests.len(), 2);
    poll("next turn", || {
        (env.last_state(sid)["state"] == "completed").then_some(())
    });
    stop_serve(&mut child);
    assert!(
        env.records(sid)
            .iter()
            .any(|r| r["turn"] == 1 && r["reason"] == "provider_unavailable")
    );
    assert_eq!(requests[1].json()["model"], "fake-model");
    assert_eq!(env.last_state(sid)["turn"], 2);
}
