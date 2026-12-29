//! The turn loop over an in-memory process and a scripted parser, under
//! paused time.

#![expect(clippy::unwrap_used, clippy::panic, reason = "tests fail loudly")]

use std::assert_matches;
use std::io::{self, Write as _};
use std::sync::atomic::{AtomicU32, Ordering};

use async_trait::async_trait;
use tokio::time::Instant;

use super::*;
use crate::store::FsStore;

const SEC: Duration = Duration::from_secs(1);

/// The stall limit of every turn here, unless a test sets its own.
const STALL: Duration = Duration::from_secs(10);

/// The ceiling of every turn here, unless a test sets its own.
const TURN_MAX: Duration = Duration::from_secs(100);

/// A process that writes the lines a test sends it and queues what it is
/// sent on stdin.
struct MemoryProcess {
    lines: mpsc::UnboundedReceiver<String>,
    stdin: mpsc::Sender<Vec<u8>>,
    /// How often its output was polled.
    polls: Arc<AtomicU32>,
    leaves: Leaves,
}

/// What a process does once its stream is over.
#[derive(Debug, Clone, Copy)]
enum Leaves {
    /// Exits with success.
    Exits,
    /// Its exit cannot be read.
    Unread,
    /// Stays until it is terminated.
    Stays,
}

#[async_trait]
impl RunningProcess for MemoryProcess {
    async fn next_line(&mut self) -> Result<Option<OutputLine>, ProcessError> {
        let line = std::future::poll_fn(|cx| {
            self.polls.fetch_add(1, Ordering::Relaxed);
            self.lines.poll_recv(cx)
        })
        .await;
        Ok(line.map(|text| OutputLine {
            stream: ExecStream::Stdout,
            text,
        }))
    }

    async fn write_stdin(&mut self, bytes: &[u8]) -> io::Result<()> {
        let sent = self.stdin.send(bytes.to_vec()).await;
        sent.map_err(io::Error::other)
    }

    async fn write_stdin_confirmed(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.write_stdin(bytes).await
    }

    async fn wait(&mut self) -> io::Result<bool> {
        match self.leaves {
            Leaves::Exits => Ok(true),
            Leaves::Unread => Err(io::Error::other("no exit")),
            Leaves::Stays => std::future::pending().await,
        }
    }

    async fn terminate(&mut self) {}
}

/// Hands out its process once.
struct MemoryRunner(Mutex<Option<MemoryProcess>>);

#[async_trait]
impl ProcessRunner for MemoryRunner {
    async fn spawn(
        &self,
        _sid: &str,
        _spec: &ExecSpec,
    ) -> Result<Box<dyn RunningProcess>, ProcessError> {
        let process = self.0.lock().unwrap().take();
        Ok(Box::new(process.unwrap()))
    }
}

/// One turn under test and the ends a test drives it by.
struct Turn {
    started: Instant,
    lines: mpsc::UnboundedSender<String>,
    polls: Arc<AtomicU32>,
    stdin: mpsc::Receiver<Vec<u8>>,
    ctl: mpsc::Sender<TurnCtl>,
    token: CancellationToken,
    messages: mpsc::Receiver<TurnMsg>,
    hold: watch::Sender<bool>,
    dir: tempfile::TempDir,
}

fn steer(text: &str) -> TurnCtl {
    TurnCtl::Inject {
        text: text.to_owned(),
        seq: 7,
        report: None,
    }
}

/// How a turn ended, how long it took, what its parser said, the steers it
/// sent back, the nodes it opened, what was read for them, and every
/// operation on a node in its order.
struct Ended {
    end: TurnEnded,
    after: Duration,
    said: Vec<String>,
    refused: Vec<String>,
    opened: Vec<String>,
    nodes: Vec<String>,
    ops: Vec<String>,
}

impl Turn {
    fn start(parser: Script) -> Self {
        Self::prepare(parser, |_| {})
    }

    fn start_with(parser: impl TurnParser + 'static, leaves: Leaves) -> Self {
        Self::prepare_with(parser, leaves, |_| {})
    }

    /// Starts a turn once its engine-state dir was filled.
    fn prepare(parser: Script, fill: impl FnOnce(&Path)) -> Self {
        let leaves = parser.leaves;
        Self::prepare_with(parser, leaves, fill)
    }

    fn prepare_with(
        parser: impl TurnParser + 'static,
        leaves: Leaves,
        fill: impl FnOnce(&Path),
    ) -> Self {
        let dir = tempfile::tempdir().unwrap();
        fill(dir.path());
        let store = FsStore::open(dir.path()).unwrap();
        let config =
            serde_json::json!({"engine": "e", "model": "m", "prompt": "p", "profiles": {}});
        let meta = SessionMeta {
            config: serde_json::from_value(config).unwrap(),
            state: SessionState::Running,
            applied_seq: 0,
            stop_cause: None,
            agents: BTreeMap::new(),
            pins: BTreeMap::new(),
            kit: None,
            owner: None,
            lineage: None,
            ending: None,
        };
        store.create_session("s", &meta, &BTreeMap::new()).unwrap();
        let polls = Arc::new(AtomicU32::new(0));
        let (lines, lines_rx) = mpsc::unbounded_channel();
        let (stdin_tx, stdin) = mpsc::channel(1);
        let process = MemoryProcess {
            lines: lines_rx,
            stdin: stdin_tx,
            polls: Arc::clone(&polls),
            leaves,
        };
        let (tx, messages) = mpsc::channel(64);
        let (ctl, ctl_rx) = mpsc::channel(8);
        let (hold, stall_hold) = watch::channel(false);
        let token = CancellationToken::new();
        tokio::spawn(run_turn(TurnJob {
            sid: "s".to_owned(),
            agent: "a1".to_owned(),
            turn: 1,
            exec: ExecSpec::HostTask,
            files: TurnFiles::None,
            runner: Arc::new(MemoryRunner(Mutex::new(Some(process)))),
            parser: Box::new(parser),
            carry: false,
            raw: store.create_raw_turn("s", "t").unwrap(),
            tails: TranscriptTails::new(Some(dir.path().to_owned())),
            stall: STALL,
            stall_hold,
            turn_max: TURN_MAX,
            token: token.clone(),
            tx,
            ctl: ctl_rx,
        }));
        Self {
            started: Instant::now(),
            lines,
            polls,
            stdin,
            ctl,
            token,
            messages,
            hold,
            dir,
        }
    }

    fn line(&self, text: &str) {
        self.lines.send(text.to_owned()).unwrap();
    }

    fn steer(&self, text: &str) {
        self.ctl.try_send(steer(text)).unwrap();
    }

    /// Waits for the end of the turn, for at most twice its ceiling.
    async fn ended(&mut self) -> Ended {
        let mut said = Vec::new();
        let mut refused = Vec::new();
        let mut opened = Vec::new();
        let mut nodes = Vec::new();
        let mut journal = Vec::new();
        let words = |event| match event {
            Event::Log(log) => log.message,
            event => panic!("{event:?}"),
        };
        let end = tokio::time::timeout(TURN_MAX * 2, async {
            loop {
                match self.messages.recv().await.unwrap() {
                    TurnMsg::Line { events, .. } => {
                        said.extend(events.into_iter().map(words));
                    }
                    TurnMsg::InjectRefused { text, .. } => refused.push(text),
                    TurnMsg::Native { ops, .. } => {
                        for op in ops {
                            match op {
                                NativeOp::Open { key, parent, .. } => {
                                    let parent = parent.as_deref().unwrap_or("root");
                                    journal.push(format!("open {key} under {parent}"));
                                    opened.push(key);
                                }
                                NativeOp::Events { key, events } => {
                                    journal.push(format!("read {key}"));
                                    nodes.extend(events.into_iter().map(words));
                                }
                                NativeOp::Close { key, .. } => {
                                    journal.push(format!("close {key}"));
                                }
                                _ => {}
                            }
                        }
                    }
                    TurnMsg::Ended { ended, .. } => break ended,
                    _ => {}
                }
            }
        });
        let end = end.await.expect("the turn should have ended");
        Ended {
            end,
            after: self.started.elapsed(),
            said,
            refused,
            opened,
            nodes,
            ops: journal,
        }
    }
}

/// What a [`Script`] does with a deadline it reached.
#[derive(Clone, Copy)]
enum Reached {
    /// Drops everything due and keeps the rest.
    Handles,
    /// Drops the first deadline only.
    HandlesOne,
    /// Leaves the deadline as it is.
    Stays,
    /// Moves it a millisecond back.
    GoesBack,
    /// Moves it a millisecond on, that many times, and then drops it.
    Creeps(u32),
}

/// A parser that obeys the words it is given in a line, a steer or a
/// transcript, and reports each one, and each deadline, with the second it
/// got it in.
struct Script {
    started: Instant,
    reached: Reached,
    deadlines: Vec<Instant>,
    /// What the next deadline has the parser obey.
    then: Option<String>,
    waits: bool,
    answered: bool,
    over: bool,
    end: Option<TurnEnd>,
    own: Option<String>,
    frames: Vec<String>,
    nodes: Vec<NativeOp>,
    /// What its process does at the end.
    leaves: Leaves,
    /// Reports that wait for a call that returns events.
    said: Vec<Event>,
}

impl Script {
    fn new(reached: Reached) -> Self {
        Self {
            started: Instant::now(),
            reached,
            deadlines: Vec::new(),
            then: None,
            waits: false,
            answered: false,
            over: false,
            end: Some(TurnEnd::Completed),
            own: None,
            frames: Vec::new(),
            nodes: Vec::new(),
            leaves: Leaves::Exits,
            said: Vec::new(),
        }
    }

    fn say(&mut self, what: &str) {
        self.said.push(Event::Log(Log {
            level: "info".to_owned(),
            message: format!("{what} at {}", self.started.elapsed().as_secs()),
        }));
    }

    fn obey(&mut self, words: &str) {
        self.say(words);
        let mut words = words.split(' ');
        match words.next().unwrap() {
            "due" => {
                let seconds = words.map(|word| word.parse().unwrap());
                self.deadlines = seconds.map(|s| self.started + SEC * s).collect();
            }
            "later" => {
                let second = words.next().unwrap().parse().unwrap();
                self.deadlines = vec![self.started + SEC * second];
                self.then = Some(words.collect::<Vec<_>>().join(" "));
            }
            "wait" => self.waits = true,
            "waited" => self.waits = false,
            "answered" => self.answered = true,
            "over" => self.over = true,
            "unfinished" => self.end = None,
            "own" => self.own = words.next().map(str::to_owned),
            // A node under the path of its transcript, and its parent.
            "node" => {
                let path = words.next().unwrap().to_owned();
                self.nodes.push(NativeOp::Open {
                    key: path.clone(),
                    parent: words.next().map(str::to_owned),
                    name: None,
                    model: None,
                    phase_index: None,
                    phase_title: None,
                    transcript: Some(path),
                    turn_live: true,
                    steerable: true,
                });
            }
            "close" => self.nodes.push(NativeOp::Close {
                key: words.next().unwrap().to_owned(),
                end: NativeEnd::Completed { message: None },
            }),
            "frame" => self.frames.push(words.next().unwrap().to_owned()),
            _ => {}
        }
    }
}

impl TurnParser for Script {
    fn feed_line(&mut self, line: &str) -> Vec<Event> {
        self.obey(line);
        std::mem::take(&mut self.said)
    }

    fn feed_transcript_line(&mut self, key: &str, line: &str) -> Vec<Event> {
        if key.starts_with(BIG) {
            // As text of the node, whole.
            return vec![Event::Log(Log {
                level: "info".to_owned(),
                message: line.to_owned(),
            })];
        }
        assert_matches!(key, OWN_TRANSCRIPT_KEY | "n.jsonl" | "m.jsonl" | "l.jsonl");
        self.feed_line(line)
    }

    fn take_native_ops(&mut self) -> Vec<NativeOp> {
        std::mem::take(&mut self.nodes)
    }

    fn engine_session(&self) -> Option<String> {
        None
    }

    fn steer(&mut self, _step: u64, message: &str) -> bool {
        self.steer_text(message)
    }

    fn steer_text(&mut self, text: &str) -> bool {
        let taken = text != "refused";
        if taken {
            self.obey(text);
        }
        taken
    }

    fn steer_native_text(&mut self, _key: &str, text: &str) -> bool {
        if text == "taken" {
            self.frames.push(text.to_owned());
        }
        self.steer_text(text)
    }

    fn answer_question(&mut self, id: &str, _answers: &Value) -> bool {
        self.steer_text(id)
    }

    fn expire_question(&mut self, id: &str) -> bool {
        self.steer_text(id)
    }

    fn interrupt(&mut self) -> bool {
        true
    }

    fn own_transcript(&self) -> Option<String> {
        self.own.clone()
    }

    fn deadline(&self) -> Option<Instant> {
        self.deadlines.iter().min().copied()
    }

    fn on_deadline(&mut self) -> Vec<Event> {
        self.say("deadline");
        self.deadlines.sort();
        let now = Instant::now();
        let milli = Duration::from_millis(1);
        match &mut self.reached {
            Reached::Handles => {
                self.deadlines.retain(|at| *at > now);
                // A wait ends with its deadline.
                self.waits = false;
            }
            Reached::HandlesOne | Reached::Creeps(0) => {
                self.deadlines.remove(0);
            }
            Reached::Stays => {}
            Reached::GoesBack => self.deadlines[0] -= milli,
            Reached::Creeps(left) => {
                *left -= 1;
                self.deadlines[0] += milli;
            }
        }
        if let Some(then) = self.then.take() {
            self.obey(&then);
        }
        std::mem::take(&mut self.said)
    }

    fn background_wait(&self) -> bool {
        self.waits
    }

    fn answer_waiting(&self) -> bool {
        self.answered
    }

    fn turn_over(&self) -> bool {
        self.over
    }

    fn take_stdin(&mut self) -> Vec<String> {
        std::mem::take(&mut self.frames)
    }

    fn finish(self: Box<Self>) -> TurnOutcome {
        TurnOutcome {
            end: self.end,
            ..TurnOutcome::default()
        }
    }
}

/// Runs a turn that gets each line at its second, and then ends by itself.
async fn play(reached: Reached, lines: &[(u32, &str)]) -> Ended {
    let mut turn = Turn::start(Script::new(reached));
    for (second, line) in lines {
        tokio::time::sleep_until(turn.started + SEC * *second).await;
        turn.line(line);
    }
    turn.ended().await
}

#[tokio::test(start_paused = true)]
async fn parser_deadline_contract() {
    use Reached::{Creeps, GoesBack, Handles, HandlesOne, Stays};

    // Reached as due, moved later, moved earlier, cleared.
    let ended = play(Handles, &[(0, "due 5")]).await;
    assert_eq!(ended.said, ["due 5 at 0", "deadline at 5"]);
    let ended = play(Handles, &[(0, "due 5"), (3, "due 9")]).await;
    assert_eq!(ended.said, ["due 5 at 0", "due 9 at 3", "deadline at 9"]);
    let ended = play(Handles, &[(0, "due 9"), (3, "due 4")]).await;
    assert_eq!(ended.said, ["due 9 at 0", "due 4 at 3", "deadline at 4"]);
    let ended = play(Handles, &[(0, "due 5"), (3, "due")]).await;
    assert_eq!(ended.said, ["due 5 at 0", "due at 3"]);

    // Two overdue at once, handled together or one after the other.
    let ended = play(Handles, &[(3, "due 1 2 7")]).await;
    assert_eq!(
        ended.said,
        ["due 1 2 7 at 3", "deadline at 3", "deadline at 7"]
    );
    let ended = play(HandlesOne, &[(3, "due 1 2")]).await;
    assert_eq!(
        ended.said,
        ["due 1 2 at 3", "deadline at 3", "deadline at 3"]
    );

    // One that does not move later ends the turn.
    for reached in [Stays, GoesBack] {
        let ended = play(reached, &[(0, "due 5")]).await;
        assert_eq!(ended.said, ["due 5 at 0", "deadline at 5"]);
        assert_eq!(ended.after, SEC * 5);
        assert_matches!(
            ended.end,
            TurnEnded::ParserClock { detail, .. } if detail.contains("parser clock"));
    }

    // 32 in a row may be overdue, and any number may be waited for.
    let ended = play(Creeps(31), &[(3, "due 1")]).await;
    assert_eq!(ended.said.len(), 1 + 32);
    assert_matches!(ended.end, TurnEnded::Stalled { .. });
    let ended = play(Creeps(32), &[(3, "due 1")]).await;
    assert_eq!(ended.said.len(), 1 + 32);
    assert_eq!(ended.after, SEC * 3);
    assert_matches!(
        ended.end,
        TurnEnded::ParserClock { detail, .. } if detail.contains("parser clock"));
    let ended = play(Creeps(500), &[(1, "due 1")]).await;
    assert_eq!(ended.said.len(), 1 + 501);
    assert_matches!(ended.end, TurnEnded::Stalled { .. });
}

#[tokio::test(start_paused = true)]
async fn a_transcript_line_ends_a_row_of_overdue_deadlines() {
    for (names, file) in [("own t.jsonl", "t.jsonl"), ("node n.jsonl", "n.jsonl")] {
        let mut turn = Turn::start(Script::new(Reached::Handles));
        turn.hold.send(true).unwrap();
        turn.line(names);
        let path = turn.dir.path().join(file);
        let mut file = std::fs::File::create(path).unwrap();
        let write = async {
            for _ in 0..40 {
                tokio::time::sleep(SEC).await;
                file.write_all(b"due 0\n").unwrap();
            }
        };
        let (ended, ()) = tokio::join!(turn.ended(), write);
        assert_matches!(ended.end, TurnEnded::Overran { .. }, "{names}");
        let reached = ended.said.iter().filter(|s| s.starts_with("deadline"));
        assert_eq!(reached.count(), 40, "{names}");
    }
}

/// Set in the process that runs a test alone.
const ALONE: &str = "CTX_TEST_ALONE";

/// Runs one of these tests in a process of its own and returns what it
/// printed, or `None` in that process. Whether anything listens to a log
/// line is cached for the whole process by the first thread to reach it, and
/// other tests reach theirs with no subscriber.
fn alone(test: &str) -> Option<String> {
    if std::env::var_os(ALONE).is_some() {
        return None;
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([&format!("session::task::turn_tests::{test}")])
        .args(["--exact", "--nocapture"])
        .env(ALONE, "1")
        .output()
        .unwrap();
    let printed = String::from_utf8_lossy(&output.stdout).into_owned();
    assert!(output.status.success(), "{printed}");
    Some(printed)
}

#[tokio::test(start_paused = true)]
async fn a_parser_clock_fault_is_logged() {
    if let Some(printed) = alone("a_parser_clock_fault_is_logged") {
        assert_eq!(printed.matches("ERROR").count(), 1, "{printed}");
        assert!(printed.contains("parser clock"), "{printed}");
        return;
    }
    tracing_subscriber::fmt().init();
    play(Reached::Stays, &[(0, "due 5")]).await;
}

#[tokio::test(start_paused = true)]
async fn a_parser_deadline_comes_after_control_messages_and_before_output() {
    let mut turn = Turn::start(Script::new(Reached::Handles));
    tokio::time::sleep(SEC * 3).await;
    turn.line("line");
    turn.steer("due 1");
    turn.steer("steer");
    let ended = turn.ended().await;
    assert_eq!(
        ended.said,
        ["due 1 at 3", "steer at 3", "deadline at 3", "line at 3"]
    );

    // A cancel and the ceiling come first.
    let mut turn = Turn::start(Script::new(Reached::Handles));
    tokio::time::sleep(SEC * 3).await;
    turn.steer("due 1");
    turn.token.cancel();
    let ended = turn.ended().await;
    assert_eq!(ended.said, [""; 0]);
    assert_matches!(ended.end, TurnEnded::Cancelled { .. });

    let mut turn = Turn::start(Script::new(Reached::Handles));
    turn.hold.send(true).unwrap();
    turn.line("due 100");
    let ended = turn.ended().await;
    assert_eq!(ended.said, ["due 100 at 0"]);
    assert_eq!(ended.after, TURN_MAX);
}

#[tokio::test(start_paused = true)]
async fn a_parser_without_a_deadline_adds_no_wakeup() {
    // A held turn that gets nothing wakes only at its ceiling.
    for (line, wakeups) in [("nothing", 0), ("due 50", 1)] {
        let mut turn = Turn::start(Script::new(Reached::Handles));
        turn.hold.send(true).unwrap();
        turn.line(line);
        tokio::time::sleep(SEC).await;
        let before = turn.polls.load(Ordering::Relaxed);
        let ended = turn.ended().await;
        assert_eq!(ended.after, TURN_MAX);
        assert_eq!(turn.polls.load(Ordering::Relaxed) - before, wakeups);
    }
}

#[tokio::test(start_paused = true)]
async fn deadlines_and_transcript_lines_leave_the_stall_limit() {
    let mut turn = Turn::start(Script::new(Reached::Handles));
    turn.line("own t.jsonl");
    turn.line("due 4 6 8");
    tokio::time::sleep(SEC * 2).await;
    std::fs::write(turn.dir.path().join("t.jsonl"), "one\n").unwrap();
    let ended = turn.ended().await;
    assert_matches!(ended.end, TurnEnded::Stalled { .. });
    assert_eq!(ended.after, STALL);
    assert_eq!(ended.said.len(), 6, "{:?}", ended.said);

    let mut turn = Turn::start(Script::new(Reached::Handles));
    turn.line("later 4 frame f");
    let ended = turn.ended().await;
    assert_eq!(turn.stdin.recv().await.unwrap(), b"f\n");
    assert_eq!(ended.after, STALL);
}

/// Every control message, with the text a parser takes or refuses.
fn controls(text: &str) -> Vec<TurnCtl> {
    let (id, key) = (text.to_owned(), "n".to_owned());
    vec![
        steer(text),
        TurnCtl::Steer {
            step: 1,
            message: id.clone(),
        },
        TurnCtl::InjectNative {
            key,
            steer: NativeSteer {
                target: "a2".to_owned(),
                text: id.clone(),
                written: oneshot::channel().0,
            },
        },
        TurnCtl::AnswerQuestion {
            id: id.clone(),
            answers: Value::Null,
        },
        TurnCtl::ExpireQuestion { id },
    ]
}

#[tokio::test(start_paused = true)]
async fn what_the_engine_is_handed_restarts_the_stall_limit() {
    let mut handed = controls("taken");
    handed.push(TurnCtl::Interrupt);
    for (number, ctl) in handed.into_iter().enumerate() {
        let mut turn = Turn::start(Script::new(Reached::Handles));
        tokio::time::sleep(SEC * 9).await;
        turn.ctl.try_send(ctl).unwrap();
        // Past the limit counted from the start.
        tokio::time::sleep(SEC * 9).await;
        // A turn that has ended takes no line.
        let _ = turn.lines.send("late".to_owned());
        let ended = turn.ended().await;
        assert_eq!(ended.after, SEC * 18 + STALL, "message {number}");
    }
    for (number, ctl) in controls("refused").into_iter().enumerate() {
        let mut turn = Turn::start(Script::new(Reached::Handles));
        tokio::time::sleep(SEC * 9).await;
        turn.ctl.try_send(ctl).unwrap();
        let ended = turn.ended().await;
        assert_eq!(ended.after, STALL, "message {number}");
    }
}

#[tokio::test(start_paused = true)]
async fn output_and_the_end_of_a_hold_restart_the_stall_limit() {
    let ended = play(Reached::Handles, &[(0, "one"), (7, "two")]).await;
    assert_eq!(ended.after, SEC * 7 + STALL);

    // A wait suspends it, and its end, here by a deadline, restarts it.
    let ended = play(Reached::Handles, &[(0, "due 40"), (3, "wait")]).await;
    assert_matches!(ended.end, TurnEnded::Stalled { .. });
    assert_eq!(ended.after, SEC * 40 + STALL);

    // So does an approval, and the turn stays held while either lasts.
    let mut turn = Turn::start(Script::new(Reached::Handles));
    turn.line("due 40");
    turn.line("wait");
    turn.hold.send(true).unwrap();
    tokio::time::sleep(SEC * 60).await;
    turn.hold.send(false).unwrap();
    let ended = turn.ended().await;
    assert_matches!(ended.end, TurnEnded::Stalled { .. });
    assert_eq!(ended.after, SEC * 60 + STALL);
}

#[tokio::test(start_paused = true)]
async fn a_wait_does_not_suspend_the_ceiling() {
    let ended = play(Reached::Handles, &[(0, "wait")]).await;
    assert_eq!(ended.after, TURN_MAX);
}

#[tokio::test(start_paused = true)]
async fn everything_a_parser_is_given_can_send_frames_and_end_the_turn() {
    for source in ["line", "steer", "t.jsonl", "n.jsonl", "deadline"] {
        let mut turn = Turn::start(Script::new(Reached::Handles));
        let (lines, file) = (turn.lines.clone(), turn.dir.path().join(source));
        let ctl = turn.ctl.clone();
        let give = |text: &str| match source {
            "line" => lines.send(text.to_owned()).unwrap(),
            "steer" => ctl.try_send(steer(text)).unwrap(),
            // One whole second ahead of the call.
            "deadline" if text == "over" => lines.send("later 3 over".to_owned()).unwrap(),
            "deadline" => lines.send(format!("later 2 {text}")).unwrap(),
            _ => std::fs::write(&file, format!("{text}\n")).unwrap(),
        };
        turn.line("own t.jsonl");
        turn.line("node n.jsonl");
        tokio::time::sleep(SEC).await;
        give("frame f");
        assert_eq!(turn.stdin.recv().await.unwrap(), b"f\n", "{source}");
        give("over");
        let ended = turn.ended().await;
        assert_matches!(ended.end, TurnEnded::Finished { .. }, "{source}");
        assert!(ended.after <= SEC * 3, "{source}");
    }
}

#[tokio::test(start_paused = true)]
async fn an_answered_turn_tells_whether_its_process_was_stopped() {
    for (leaves, stopped) in [
        (Leaves::Exits, false),
        (Leaves::Unread, true),
        (Leaves::Stays, true),
    ] {
        for over in [true, false] {
            let mut parser = Script::new(Reached::Handles);
            parser.leaves = leaves;
            let mut turn = Turn::start(parser);
            turn.line("answered");
            if over {
                turn.line("over");
            } else {
                turn.lines = mpsc::unbounded_channel().0;
            }
            let ended = turn.ended().await;
            assert_matches!(
                ended.end,
                TurnEnded::Finished { terminated, .. } if terminated == stopped,
                "{leaves:?}, over {over}");
        }
    }
}

#[tokio::test(start_paused = true)]
async fn a_line_of_a_node_can_open_another_node() {
    let mut turn = Turn::start(Script::new(Reached::Handles));
    turn.line("node n.jsonl");
    tokio::time::sleep(SEC).await;
    std::fs::write(turn.dir.path().join("n.jsonl"), "node m.jsonl\n").unwrap();
    assert_eq!(turn.ended().await.opened, ["n.jsonl", "m.jsonl"]);
}

/// The last lines of a node that closes can start and end others. Those are
/// applied while it is still open, and their own files are read too.
#[tokio::test(start_paused = true)]
async fn nodes_found_while_a_node_closes_come_ahead_of_its_close() {
    const FILES: [(&str, &str); 3] = [
        ("l.jsonl", "lowest\n"),
        ("m.jsonl", "node l.jsonl m.jsonl\nclose l.jsonl\n"),
        ("n.jsonl", "node m.jsonl n.jsonl\nclose m.jsonl\nlast\n"),
    ];
    let nested = [
        "open n.jsonl under root",
        "read n.jsonl",
        "open m.jsonl under n.jsonl",
        "read m.jsonl",
        "open l.jsonl under m.jsonl",
        "read l.jsonl",
        "close l.jsonl",
        "close m.jsonl",
        "close n.jsonl",
    ];
    for name in ["poll", "over", "eof"] {
        let mut turn = Turn::start(Script::new(Reached::Handles));
        turn.line("own t.jsonl");
        // Behind one poll and ahead of the next.
        tokio::time::sleep(Duration::from_millis(1100)).await;
        for (file, text) in FILES {
            std::fs::write(turn.dir.path().join(file), text).unwrap();
        }
        let own = "node n.jsonl\nclose n.jsonl\n";
        std::fs::write(turn.dir.path().join("t.jsonl"), own).unwrap();
        match name {
            "over" => turn.line("over"),
            "eof" => turn.lines = mpsc::unbounded_channel().0,
            _ => {}
        }
        let ended = turn.ended().await;
        assert_eq!(ended.ops, nested, "{name}");
        assert!(ended.nodes.contains(&"lowest at 1".to_owned()), "{name}");
    }
}

/// A file that has its own node opened and closed again cannot hold up the
/// turn.
#[tokio::test(start_paused = true)]
async fn a_node_that_opens_itself_again_does_not_hold_up_the_turn() {
    let again = "node l.jsonl\nclose l.jsonl\n";
    let mut turn = Turn::prepare(Script::new(Reached::Handles), |dir| {
        std::fs::write(dir.join("l.jsonl"), again).unwrap();
        std::fs::write(dir.join("t.jsonl"), again).unwrap();
    });
    turn.line("own t.jsonl");
    tokio::time::sleep(SEC).await;
    turn.line("over");
    let ended = turn.ended().await;
    assert_matches!(ended.end, TurnEnded::Finished { .. });
    assert!(ended.opened.len() <= 4 * 1024, "{}", ended.opened.len());
}

#[tokio::test(start_paused = true)]
async fn a_full_stdin_queue_holds_up_neither_a_cancel_nor_the_ceiling() {
    for cancel in [true, false] {
        for steer in [true, false] {
            let mut turn = Turn::start(Script::new(Reached::Handles));
            // The queue takes one frame, and nothing reads it.
            turn.line("frame one");
            tokio::time::sleep(SEC).await;
            if steer {
                turn.steer("frame two");
            } else {
                turn.line("frame two");
            }
            tokio::time::sleep(SEC).await;
            if cancel {
                turn.token.cancel();
            }
            let ended = turn.ended().await;
            if cancel {
                assert_matches!(ended.end, TurnEnded::Cancelled { .. });
                assert_eq!(ended.after, SEC * 2);
            } else {
                assert_matches!(ended.end, TurnEnded::Overran { .. });
                assert_eq!(ended.after, TURN_MAX);
            }
            // The steer was not delivered, so it goes back.
            assert_eq!(
                ended.refused,
                if steer { vec!["frame two"] } else { vec![] }
            );
            assert_eq!(turn.stdin.recv().await.unwrap(), b"one\n");
            assert_eq!(turn.stdin.recv().await, None);
        }
    }
}

#[tokio::test(start_paused = true)]
async fn a_steer_after_stdin_closed_goes_back() {
    let mut turn = Turn::start(Script::new(Reached::Handles));
    turn.stdin.close();
    turn.steer("frame lost");
    assert_eq!(turn.ended().await.refused, ["frame lost"]);
}

#[tokio::test(start_paused = true)]
async fn output_that_arrives_at_the_stall_limit_counts() {
    let mut turn = Turn::start(Script::new(Reached::Handles));
    turn.line("frame one");
    // The queue is full, so this holds the turn up until the test reads.
    turn.line("later 5 frame two");
    tokio::time::sleep_until(turn.started + STALL).await;
    turn.line("last");
    assert_eq!(turn.stdin.try_recv().unwrap(), b"one\n");
    let ended = turn.ended().await;
    assert_eq!(ended.after, STALL * 2, "{:?}", ended.said);
}

#[tokio::test(start_paused = true)]
async fn a_resumed_turn_reads_only_its_own_transcript_lines() {
    let mut parser = Script::new(Reached::Handles);
    parser.own = Some("t.jsonl".to_owned());
    let mut turn = Turn::prepare(parser, |dir| {
        std::fs::write(dir.join("t.jsonl"), "old\nolder\n").unwrap();
    });
    tokio::time::sleep(SEC).await;
    let own = turn.dir.path().join("t.jsonl");
    std::fs::write(own, "old\nolder\nnew\n").unwrap();
    assert_eq!(turn.ended().await.said, ["new at 1"]);
}

/// A node that is still open when its turn ends has its last lines too.
#[tokio::test(start_paused = true)]
async fn the_transcript_of_an_open_node_is_read_once_more_at_the_end() {
    for name in ["over", "eof", "cancel"] {
        let mut turn = Turn::start(Script::new(Reached::Handles));
        turn.line("node n.jsonl");
        // Behind one poll and ahead of the next.
        tokio::time::sleep(Duration::from_millis(1100)).await;
        std::fs::write(turn.dir.path().join("n.jsonl"), "last\n").unwrap();
        match name {
            "over" => turn.line("over"),
            "eof" => turn.lines = mpsc::unbounded_channel().0,
            _ => turn.token.cancel(),
        }
        let ended = turn.ended().await;
        assert!(ended.after < Duration::from_millis(1250), "{name}");
        let read: &[&str] = if name == "cancel" {
            &[]
        } else {
            &["last at 1"]
        };
        assert_eq!(ended.nodes, read, "{name}");
    }
}

/// What the last read finds is passed on, and changes nothing about an end
/// that has been decided.
#[tokio::test(start_paused = true)]
async fn the_own_transcript_is_read_once_more_at_the_end_of_a_turn() {
    const HINTS: &str = "answered\nwait\ndue 200\n";
    let milli = Duration::from_millis(1);
    for name in ["over", "eof", "clock", "cancel", "stall", "ceiling"] {
        let mut turn = Turn::start(Script::new(Reached::Stays));
        turn.line("unfinished");
        turn.hold.send(name == "ceiling").unwrap();
        // Polls come every 250 ms from here on. None comes between the
        // write and the end.
        let opened = match name {
            "ceiling" => milli * 99_760,
            _ => SEC,
        };
        tokio::time::sleep(opened).await;
        turn.line("own t.jsonl");
        tokio::time::sleep(milli * 200).await;
        if name == "stall" {
            turn.line("again");
            tokio::time::sleep(milli * 9_950).await;
        }
        let written = turn.started.elapsed();
        std::fs::write(turn.dir.path().join("t.jsonl"), HINTS).unwrap();
        match name {
            "over" => turn.line("over"),
            "eof" => turn.lines = mpsc::unbounded_channel().0,
            "clock" => turn.line("due 0"),
            "cancel" => turn.token.cancel(),
            _ => {}
        }
        let ended = turn.ended().await;
        let hints = ended.said.iter().any(|said| said.starts_with("wait"));
        assert_eq!(hints, name != "cancel", "{name}: {:?}", ended.said);
        assert!(
            ended.after <= written + milli * 50,
            "{name}: {:?}",
            ended.after
        );
        match name {
            "over" | "eof" => {
                assert_matches!(ended.end, TurnEnded::Finished { outcome, .. } if outcome.end.is_none());
            }
            "clock" => assert_matches!(ended.end, TurnEnded::ParserClock { .. }),
            "cancel" => assert_matches!(ended.end, TurnEnded::Cancelled { .. }),
            "stall" => assert_matches!(ended.end, TurnEnded::Stalled { .. }),
            _ => assert_matches!(ended.end, TurnEnded::Overran { .. }),
        }
    }
}

/// Runs a turn that reaches its ceiling with `answer_waiting()` true
/// and returns a grace window from `on_ceiling()`.
struct CeilingGraceParser {
    grace: Duration,
    sent_cancel: bool,
    over: bool,
    usage: Option<ctx_engine::TurnUsage>,
    frames: Vec<String>,
}

impl TurnParser for CeilingGraceParser {
    fn feed_line(&mut self, line: &str) -> Vec<Event> {
        if line == "usage" {
            self.usage = Some(ctx_engine::TurnUsage {
                input_tokens: 42,
                cached_input_tokens: Some(10),
                output_tokens: 7,
                cost_usd: Some(0.03),
            });
            self.over = true;
        }
        Vec::new()
    }

    fn engine_session(&self) -> Option<String> {
        Some("s1".to_owned())
    }

    fn background_wait(&self) -> bool {
        true
    }

    fn answer_waiting(&self) -> bool {
        true
    }

    fn on_ceiling(&mut self) -> Option<(Duration, Vec<Event>)> {
        self.sent_cancel = true;
        self.frames.push("cancel".to_owned());
        Some((
            self.grace,
            vec![Event::Log(Log {
                level: "info".to_owned(),
                message: "flushed".to_owned(),
            })],
        ))
    }

    fn take_stdin(&mut self) -> Vec<String> {
        std::mem::take(&mut self.frames)
    }

    fn turn_over(&self) -> bool {
        self.over
    }

    fn finish(self: Box<Self>) -> TurnOutcome {
        TurnOutcome {
            engine_session: Some("s1".to_owned()),
            usage: self.usage,
            final_text: Some("answer".to_owned()),
            end: self.over.then_some(TurnEnd::Completed),
            ..TurnOutcome::default()
        }
    }
}

#[tokio::test(start_paused = true)]
async fn ceiling_grace_writes_frames_and_collects_usage_or_completes_without_it() {
    // Result arrives within the 2 s grace window.
    let mut turn = Turn::start_with(
        CeilingGraceParser {
            grace: SEC * 2,
            sent_cancel: false,
            over: false,
            usage: None,
            frames: Vec::new(),
        },
        Leaves::Stays,
    );
    tokio::time::sleep(TURN_MAX + Duration::from_millis(200)).await;
    assert_eq!(turn.stdin.try_recv().unwrap(), b"cancel\n");
    turn.line("usage");
    let ended = turn.ended().await;
    assert!(ended.after < TURN_MAX + SEC);
    assert_eq!(ended.said, ["flushed"]);
    assert_matches!(
        ended.end,
        TurnEnded::Finished { ref outcome, .. }
            if outcome.end == Some(TurnEnd::Completed)
                && outcome.usage.as_ref().is_some_and(|u| u.input_tokens == 42)
    );

    // Grace expires without a result: still completes with flushed event, usage absent.
    let mut turn = Turn::start_with(
        CeilingGraceParser {
            grace: SEC * 2,
            sent_cancel: false,
            over: false,
            usage: None,
            frames: Vec::new(),
        },
        Leaves::Stays,
    );
    let ended = turn.ended().await;
    assert_eq!(turn.stdin.try_recv().unwrap(), b"cancel\n");
    assert_eq!(ended.after, TURN_MAX + SEC * 2);
    assert_eq!(ended.said, ["flushed"]);
    assert_matches!(
        ended.end,
        TurnEnded::Finished { ref outcome, .. }
            if outcome.end == Some(TurnEnd::Completed) && outcome.usage.is_none()
    );
}

/// How the names of the files of [`flood`] start.
const BIG: &str = "big";

const MIB: u64 = 1 << 20;

/// The transcript of a turn that opens and closes `nodes` nodes in one
/// batch, each with a name of its own for one file of 20 MiB.
fn flood(dir: &Path, nodes: usize) -> String {
    let line = "x".repeat((1 << 20) - 1) + "\n";
    std::fs::write(dir.join("big0"), line.repeat(20)).unwrap();
    let name = |n: usize| format!("{BIG}{n}");
    for n in 1..nodes {
        std::fs::hard_link(dir.join("big0"), dir.join(name(n))).unwrap();
    }
    let own: Vec<String> = (0..nodes)
        .map(|n| format!("node {0}\nclose {0}\n", name(n)))
        .collect();
    own.concat()
}

/// The bytes of the raw log of the turn.
fn raw_log(turn: &Turn) -> u64 {
    let raw = turn.dir.path().join("sessions/s/raw");
    let files = std::fs::read_dir(raw).unwrap();
    files
        .map(|file| file.unwrap().metadata().unwrap().len())
        .sum()
}

/// What a turn sent until its end: the end, the most bytes of transcript in
/// one message and in all, and the nodes it closed.
struct Flooded {
    end: TurnEnded,
    largest: u64,
    read: u64,
    closed: usize,
}

async fn drain(turn: &mut Turn) -> Flooded {
    let (mut largest, mut read, mut closed) = (0, 0, 0);
    loop {
        let ops = match turn.messages.recv().await.unwrap() {
            TurnMsg::Native { ops, .. } => ops,
            TurnMsg::Ended { ended: end, .. } => {
                return Flooded {
                    end,
                    largest,
                    read,
                    closed,
                };
            }
            _ => continue,
        };
        let mut size = 0;
        for op in ops {
            match op {
                NativeOp::Events { events, .. } => {
                    for event in events {
                        if let Event::Log(log) = event {
                            size += u64::try_from(log.message.len()).unwrap();
                        }
                    }
                }
                NativeOp::Close { .. } => closed += 1,
                _ => {}
            }
        }
        largest = largest.max(size);
        read += size;
    }
}

/// A sandbox can name many nodes in one write and link one big file under
/// all of them. Neither a cancel nor the ceiling waits for those reads,
/// whether they come while the turn runs or after its process is gone.
#[tokio::test(start_paused = true)]
async fn a_cut_turn_stops_reading_the_files_of_closing_nodes() {
    for gone in [false, true] {
        for cancel in [true, false] {
            let case = format!("process gone {gone}, cancel {cancel}");
            let mut own = String::new();
            let mut turn = Turn::prepare(Script::new(Reached::Handles), |dir| {
                own = flood(dir, 48);
            });
            turn.line("own t.jsonl");
            // Behind one poll and ahead of the next.
            tokio::time::sleep(Duration::from_millis(1100)).await;
            std::fs::write(turn.dir.path().join("t.jsonl"), &own).unwrap();
            if gone {
                turn.lines = mpsc::unbounded_channel().0;
            } else {
                tokio::time::advance(Duration::from_millis(200)).await;
            }
            // The transcript of the turn itself is far below this.
            while raw_log(&turn) < MIB {
                tokio::task::yield_now().await;
            }
            if cancel {
                turn.token.cancel();
            } else {
                tokio::time::advance(TURN_MAX).await;
            }
            let cut = std::time::Instant::now();
            let ended = drain(&mut turn).await;
            assert!(cut.elapsed() < SEC * 2, "{case}: {:?}", cut.elapsed());
            assert!(ended.largest <= 2 * MIB, "{case}: {}", ended.largest);
            let raw = raw_log(&turn);
            assert!(raw <= 16 * MIB, "{case}: {raw}");
            assert_eq!(ended.closed, 48, "{case}");
            match (gone, cancel) {
                (true, _) => assert_matches!(ended.end, TurnEnded::Finished { .. }, "{case}"),
                (_, true) => assert_matches!(ended.end, TurnEnded::Cancelled { .. }, "{case}"),
                _ => assert_matches!(ended.end, TurnEnded::Overran { .. }, "{case}"),
            }
        }
    }
}

/// Without a cut the nodes of a turn share one limit, and those behind it
/// close without their lines.
#[tokio::test(start_paused = true)]
async fn the_files_of_closing_nodes_share_one_limit_in_a_turn() {
    if let Some(printed) = alone("the_files_of_closing_nodes_share_one_limit_in_a_turn") {
        assert_eq!(printed.matches("WARN").count(), 1, "{printed}");
        assert!(printed.contains("the rest is skipped"), "{printed}");
        return;
    }
    tracing_subscriber::fmt().init();
    let mut own = String::new();
    let mut turn = Turn::prepare(Script::new(Reached::Handles), |dir| own = flood(dir, 48));
    turn.line("own t.jsonl");
    tokio::time::sleep(Duration::from_millis(1100)).await;
    std::fs::write(turn.dir.path().join("t.jsonl"), &own).unwrap();
    // A second batch gets no limit of its own.
    tokio::time::sleep(SEC).await;
    std::fs::write(turn.dir.path().join("t.jsonl"), own.repeat(2)).unwrap();
    let ended = drain(&mut turn).await;
    assert_matches!(ended.end, TurnEnded::Stalled { .. });
    assert_eq!(ended.closed, 96);
    assert!(ended.largest <= 2 * MIB, "{}", ended.largest);
    // Each line lacks its newline here.
    assert_eq!(ended.read, 128 * (MIB - 1));
    assert!(raw_log(&turn) <= 129 * MIB);
}

/// A carry the parser reports as it hands out the prompt goes to the session
/// once the prompt is written, ahead of any answer, and not at all when the
/// write fails.
#[tokio::test(start_paused = true)]
async fn a_carry_is_delivered_once_the_frame_that_holds_it_is_written() {
    for written in [true, false] {
        let parser = CarryParser::default();
        let mut turn = Turn::start_with(parser, Leaves::Exits);
        if !written {
            turn.stdin.close();
        }
        turn.line("ready");
        // Nothing follows on the stream but one line much later.
        tokio::time::sleep(SEC).await;
        let early = turn.messages.try_recv();
        if written {
            assert!(matches!(early, Ok(TurnMsg::CarryDelivered { .. })));
            assert_eq!(turn.stdin.try_recv().unwrap(), b"prompt\n");
        } else {
            assert!(early.is_err());
        }
        turn.line("answer");
        turn.lines = mpsc::unbounded_channel().0;
        loop {
            match turn.messages.recv().await.unwrap() {
                TurnMsg::CarryDelivered { .. } => panic!("delivered again, written {written}"),
                TurnMsg::Ended { .. } => break,
                _ => {}
            }
        }
    }
}

/// Sends its prompt at the first line, and counts the carry in it as
/// delivered when the frame is taken.
#[derive(Default)]
struct CarryParser {
    prompt: Option<String>,
    asked: bool,
    delivery: Option<CarryDelivery>,
}

impl TurnParser for CarryParser {
    fn feed_line(&mut self, _line: &str) -> Vec<Event> {
        if !std::mem::replace(&mut self.asked, true) {
            self.prompt = Some("prompt".to_owned());
        }
        Vec::new()
    }

    fn engine_session(&self) -> Option<String> {
        None
    }

    fn take_stdin(&mut self) -> Vec<String> {
        let frames: Vec<String> = self.prompt.take().into_iter().collect();
        if !frames.is_empty() {
            self.delivery = Some(CarryDelivery::Prompt);
        }
        frames
    }

    fn reports_carry(&self) -> bool {
        true
    }

    fn take_carry_delivery(&mut self) -> Option<CarryDelivery> {
        self.delivery.take()
    }

    fn finish(self: Box<Self>) -> TurnOutcome {
        TurnOutcome::default()
    }
}

#[tokio::test(start_paused = true)]
async fn answered_settlement_has_a_completion_cause() {
    for ending in ["wait", "over", "stall"] {
        let mut parser = Script::new(Reached::Handles);
        parser.end = None;
        let mut turn = Turn::start(parser);
        turn.line("answered");
        if ending != "stall" {
            turn.line(ending);
        }
        let ended = turn.ended().await;
        assert_matches!(ended.end, TurnEnded::Finished { outcome, .. }
            if (outcome.end, outcome.stop_cause) == (Some(TurnEnd::Completed), Some(StopCause::Completed)), "{ending}");
    }
}

#[tokio::test]
async fn closed_stdin_cannot_confirm_a_native_steer() {
    let spec = ExecSpec::Sandbox {
        argv: vec![
            "sh".into(),
            "-c".into(),
            "exec 0<&-; echo ready; exec sleep 30".into(),
        ],
        env: vec![],
        cwd: None,
        stdin: None,
        interactive: true,
        tty: false,
    };
    let mut process = crate::session::LocalProcessRunner::new()
        .spawn("s", &spec)
        .await
        .unwrap();
    assert_eq!(process.next_line().await.unwrap().unwrap().text, "ready");
    let ctl = TurnCtl::InjectNative {
        key: "n".into(),
        steer: NativeSteer {
            target: "a2".into(),
            text: "frame late".into(),
            written: oneshot::channel().0,
        },
    };
    let applied = apply_ctl(
        Some(ctl),
        process.as_mut(),
        &mut Script::new(Reached::Handles),
        Cut {
            token: &CancellationToken::new(),
            ceiling: Some(Instant::now() + STALL),
        },
    )
    .await;
    process.terminate().await;
    assert!(matches!(applied, CtlApplied::Dropped));
}
