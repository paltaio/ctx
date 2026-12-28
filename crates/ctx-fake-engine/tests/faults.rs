//! The faults a script can inject, checked from the side that reads the
//! pipes and signals the process, and the process checks tests use to
//! look for leftovers.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::fs;
use std::io::Write;
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use nix::sys::signal::{Signal, kill};
use nix::unistd::{Pid, getpgid, getsid};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};
use tokio::time::timeout;

#[path = "../../ctx/tests/common/process.rs"]
#[expect(dead_code, reason = "this binary starts no containers")]
mod common_process;

use common_process::{Counts, Process, assert_alive, assert_back_to, assert_gone, listed};

/// The bound on every wait for something that should happen.
const WAIT: Duration = Duration::from_secs(20);
/// How long a stream has to stay silent to count as silent. The scripts
/// behind it never write again, so a slow machine cannot fail the check.
const SILENCE: Duration = Duration::from_millis(100);
/// A pause no test outlasts.
const FOREVER: &str = "#sleep 600000\n";

fn play(script: &str) -> Child {
    Command::new(env!("CARGO_BIN_EXE_ctx-fake-engine"))
        .env("CTX_FAKE_SCRIPT", script)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .unwrap()
}

fn pid(child: &Child) -> i32 {
    child.id().unwrap().cast_signed()
}

fn send(pid: i32, signal: Signal) {
    kill(Pid::from_raw(pid), signal).unwrap();
}

/// What each read of the stream returns, up to its end.
async fn reads(mut stream: impl AsyncRead + Unpin) -> Vec<Vec<u8>> {
    let mut reads = Vec::new();
    loop {
        let mut buf = vec![0; 1 << 16];
        let n = timeout(WAIT, stream.read(&mut buf)).await.unwrap().unwrap();
        if n == 0 {
            return reads;
        }
        buf.truncate(n);
        reads.push(buf);
    }
}

async fn read_exact(stream: &mut (impl AsyncRead + Unpin), expected: &str) {
    let mut buf = vec![0; expected.len()];
    timeout(WAIT, stream.read_exact(&mut buf))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(String::from_utf8_lossy(&buf), expected);
}

async fn assert_silent(stream: &mut (impl AsyncRead + Unpin)) {
    let read = timeout(SILENCE, stream.read(&mut [0; 64])).await;
    assert!(read.is_err(), "the open stream should be silent: {read:?}");
}

async fn exit_signal(child: &mut Child) -> Option<i32> {
    timeout(WAIT, child.wait()).await.unwrap().unwrap().signal()
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../ctx/tests/fixtures")
        .join(name)
}

#[tokio::test]
async fn single_byte_chunks_arrive_one_per_read() {
    let mut child = play("#chunk 1\n{\"a\":\"\u{f1}\u{20ac}\"}\nnext\n");
    let reads = reads(child.stdout.take().unwrap()).await;
    assert!(reads.iter().all(|read| read.len() == 1), "{reads:?}");
    assert_eq!(
        reads.concat(),
        "{\"a\":\"\u{f1}\u{20ac}\"}\nnext\n".as_bytes()
    );
}

#[tokio::test]
async fn chunks_cross_character_and_line_boundaries() {
    let mut child = play("#chunk 4\nab\u{20ac}\ncd\n#chunk 0\nwhole\n");
    let reads = reads(child.stdout.take().unwrap()).await;
    let expected: [&[u8]; 4] = [b"ab\xe2\x82", b"\xac\ncd", b"\n", b"whole\n"];
    assert_eq!(reads, expected);
}

#[tokio::test]
async fn a_chunk_delay_paces_the_stream() {
    let start = Instant::now();
    let mut child = play("#chunk 1 50\nabc\n");
    let reads = reads(child.stdout.take().unwrap()).await;
    assert_eq!(reads.len(), 4);
    assert!(start.elapsed() >= Duration::from_millis(200));
}

#[tokio::test]
async fn a_written_file_replaces_the_one_before_whole() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("token");
    fs::write(&file, "an older and longer text\n").unwrap();
    let mut child = play(&format!(
        "#write {} {{\"a\": 1}}\nwritten\n",
        file.display()
    ));
    let reads = reads(child.stdout.take().unwrap()).await;
    assert_eq!(reads.concat(), b"written\n");
    assert_eq!(fs::read_to_string(&file).unwrap(), "{\"a\": 1}\n");
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
}

#[tokio::test]
async fn a_sleep_leaves_both_streams_open_and_silent() {
    let start = Instant::now();
    let mut child = play(&format!("#sleep 100\nup\n#stderr up\n{FOREVER}"));
    let mut stdout = child.stdout.take().unwrap();
    let mut stderr = child.stderr.take().unwrap();
    read_exact(&mut stdout, "up\n").await;
    assert!(start.elapsed() >= Duration::from_millis(100));
    read_exact(&mut stderr, "up\n").await;
    assert_silent(&mut stdout).await;
    assert_silent(&mut stderr).await;
}

#[tokio::test]
async fn a_closed_stream_ends_while_the_process_and_the_other_stream_live() {
    for (closed, after) in [("stdout", "#stderr on\n"), ("stderr", "on\n")] {
        let mut child = play(&format!("#close {closed}\n{after}{FOREVER}"));
        let process = Process::find(pid(&child)).unwrap();
        let mut stdout = child.stdout.take().unwrap();
        let mut stderr = child.stderr.take().unwrap();
        if closed == "stdout" {
            assert!(reads(stdout).await.is_empty());
            read_exact(&mut stderr, "on\n").await;
            assert_silent(&mut stderr).await;
        } else {
            assert!(reads(stderr).await.is_empty());
            read_exact(&mut stdout, "on\n").await;
            assert_silent(&mut stdout).await;
        }
        assert_alive(&[process]);
    }
}

#[tokio::test]
async fn an_ignored_sigterm_leaves_the_process_to_sigkill() {
    let mut child = play(&format!("#ignore-term\nup\n#stdin\n{FOREVER}"));
    let mut stdout = child.stdout.take().unwrap();
    read_exact(&mut stdout, "up\n").await;
    send(pid(&child), Signal::SIGTERM);
    // The signal is queued before the line is, so the echo proves the
    // process outlived it.
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(b"still here\n")
        .await
        .unwrap();
    read_exact(&mut stdout, "still here\n").await;
    send(pid(&child), Signal::SIGKILL);
    assert_eq!(exit_signal(&mut child).await, Some(9));

    let mut child = play(&format!("up\n{FOREVER}"));
    read_exact(child.stdout.as_mut().unwrap(), "up\n").await;
    send(pid(&child), Signal::SIGTERM);
    assert_eq!(exit_signal(&mut child).await, Some(15));
}

#[tokio::test]
async fn a_plain_child_outlives_the_engine_in_its_group_without_the_streams() {
    let dir = tempfile::tempdir().unwrap();
    let pids = dir.path().join("pids");
    let mut child = play(&format!("#child {}\n", pids.display()));
    let group = getpgid(Some(Pid::from_raw(pid(&child)))).unwrap();
    let left = listed(&pids, 1).await;

    assert!(reads(child.stdout.take().unwrap()).await.is_empty());
    assert!(reads(child.stderr.take().unwrap()).await.is_empty());
    assert_eq!(exit_signal(&mut child).await, None);

    assert_alive(&left);
    let left_pid = Pid::from_raw(left[0].pid);
    assert_eq!(getpgid(Some(left_pid)).unwrap(), group);
    assert_eq!(getsid(Some(left_pid)).unwrap(), getsid(None).unwrap());
    send(left[0].pid, Signal::SIGTERM);
    assert_gone(&left).await;
}

#[tokio::test]
async fn a_detached_child_holds_the_streams_until_sigkill() {
    let dir = tempfile::tempdir().unwrap();
    let pids = dir.path().join("pids");
    let mut child = play(&format!(
        "#pid {0}\n#child {0} setsid ignore-term hold\nup\n#stdin\n",
        pids.display()
    ));
    let mut stdout = child.stdout.take().unwrap();
    let mut stderr = child.stderr.take().unwrap();
    let both = listed(&pids, 2).await;
    read_exact(&mut stdout, "up\n").await;
    assert_eq!(both[0].pid, pid(&child));
    let left = &both[1..];

    // The end of stdin lets the engine finish its script.
    drop(child.stdin.take());
    assert_eq!(exit_signal(&mut child).await, None);
    assert_gone(&both[..1]).await;
    let left_pid = Pid::from_raw(left[0].pid);
    assert_eq!(getsid(Some(left_pid)).unwrap(), left_pid);
    assert_silent(&mut stdout).await;
    assert_silent(&mut stderr).await;

    send(left[0].pid, Signal::SIGTERM);
    let status = fs::read_to_string(format!("/proc/{left_pid}/status")).unwrap();
    let pending = status
        .lines()
        .find_map(|line| line.strip_prefix("ShdPnd:"))
        .unwrap();
    let pending = u64::from_str_radix(pending.trim(), 16).unwrap();
    assert_eq!(pending, 1 << 14, "SIGTERM should stay undelivered");
    assert_alive(left);

    send(left[0].pid, Signal::SIGKILL);
    assert_gone(left).await;
    assert!(reads(stdout).await.is_empty());
    assert!(reads(stderr).await.is_empty());
}

#[tokio::test]
async fn an_endless_line_streams_without_a_newline_or_a_copy_in_memory() {
    const BYTES: usize = 20 << 20;
    for stream in ["stdout", "stderr"] {
        let mut child = play(&format!("#endless {stream} {BYTES}\n{FOREVER}"));
        let mut line = vec![0; BYTES];
        let read = async {
            if stream == "stdout" {
                child.stdout.as_mut().unwrap().read_exact(&mut line).await
            } else {
                child.stderr.as_mut().unwrap().read_exact(&mut line).await
            }
        };
        timeout(WAIT, read).await.unwrap().unwrap();
        assert!(line.iter().all(|byte| *byte == b'x'), "{stream}");

        let status = fs::read_to_string(format!("/proc/{}/status", pid(&child))).unwrap();
        let peak: usize = status
            .lines()
            .find_map(|line| line.strip_prefix("VmHWM:"))
            .and_then(|rest| rest.trim().strip_suffix(" kB"))
            .unwrap()
            .parse()
            .unwrap();
        assert!(peak * 1024 < BYTES / 2, "the engine peaked at {peak} kB");
    }
}

#[tokio::test]
async fn a_flood_delivers_every_line() {
    const LINES: usize = 1_000_000;
    let mut child = play(&format!(
        "#flood stderr {LINES} some noise\n#flood stdout {LINES} {{\"n\": 1}}\n"
    ));
    let (stderr, stdout) = tokio::join!(
        reads(child.stderr.take().unwrap()),
        reads(child.stdout.take().unwrap())
    );
    assert!(stderr.concat() == "some noise\n".repeat(LINES).as_bytes());
    assert!(stdout.concat() == "{\"n\": 1}\n".repeat(LINES).as_bytes());
}

#[tokio::test]
async fn the_scripted_signal_ends_the_process() {
    for signal in [Signal::SIGKILL, Signal::SIGTERM, Signal::SIGSEGV] {
        let name = signal.as_str().strip_prefix("SIG").unwrap();
        let mut child = play(&format!("last words\n#signal {name}\nnever\n"));
        let read = reads(child.stdout.take().unwrap()).await;
        assert_eq!(read.concat(), b"last words\n");
        assert_eq!(exit_signal(&mut child).await, Some(signal as i32));
    }
}

#[tokio::test]
async fn a_capture_replays_byte_for_byte_in_any_chunks() {
    let capture = fixture("claude/tool-use.jsonl");
    let expected = fs::read(&capture).unwrap();
    for chunk in [0, 1, 1000] {
        let mut child = play(&format!("#chunk {chunk}\n#replay {}\n", capture.display()));
        let reads = reads(child.stdout.take().unwrap()).await;
        assert!(reads.concat() == expected, "in chunks of {chunk}");
        if chunk > 0 {
            assert!(reads.iter().all(|read| read.len() <= chunk));
        }
    }
}

#[tokio::test]
async fn a_replay_pauses_tears_and_closes_at_the_chosen_line() {
    let capture = fixture("codex/exec/chain-1.jsonl");
    let text = fs::read_to_string(&capture).unwrap();
    let lines: Vec<&str> = text.split_inclusive('\n').collect();
    let mut child = play(&format!(
        "#replay {0} 1-2\n#stdin\n#replay {0} 3-3\n#partial {{\"type\":\"tu\n\
         #close stdout\n#replay {0} 4-\n{FOREVER}",
        capture.display()
    ));
    let mut stdout = child.stdout.take().unwrap();
    read_exact(&mut stdout, &lines[..2].concat()).await;
    assert_silent(&mut stdout).await;
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(b"\n")
        .await
        .unwrap();
    let rest = reads(stdout).await.concat();
    assert_eq!(
        String::from_utf8(rest).unwrap(),
        format!("\n{}{{\"type\":\"tu", lines[2])
    );
    assert_alive(&[Process::find(pid(&child)).unwrap()]);
}

/// A JSON-RPC client on the engine's pipes.
struct Peer {
    child: Child,
    lines: tokio::io::Lines<BufReader<tokio::process::ChildStdout>>,
}

impl Peer {
    fn new(script: &str) -> Self {
        let mut child = play(script);
        let lines = BufReader::new(child.stdout.take().unwrap()).lines();
        Self { child, lines }
    }

    async fn send(&mut self, message: Value) {
        let stdin = self.child.stdin.as_mut().unwrap();
        let line = format!("{message}\n");
        stdin.write_all(line.as_bytes()).await.unwrap();
    }

    async fn next(&mut self) -> Option<Value> {
        let line = timeout(WAIT, self.lines.next_line()).await.unwrap();
        line.unwrap()
            .map(|line| serde_json::from_str(&line).unwrap())
    }

    async fn assert_waiting(&mut self) {
        let line = timeout(SILENCE, self.lines.next_line()).await;
        assert!(line.is_err(), "the engine should be waiting: {line:?}");
    }
}

#[tokio::test]
async fn a_transcript_waits_for_each_request_and_answers_the_id_it_came_with() {
    let dir = tempfile::tempdir().unwrap();
    let update = json!({"method": "session/update", "params": {"sessionId": "s-1"}});
    let ask = json!({"id": 1, "method": "session/request_permission", "params": {}});
    let entries = [
        json!({"t": 0.1, "d": ">", "m": {"id": 1, "method": "initialize"}}),
        json!({"t": 0.2, "d": "<", "m": {"id": 1, "result": {"protocolVersion": 1}}}),
        json!({"t": 0.3, "d": ">", "m": {"id": 2, "method": "session/prompt"}}),
        json!({"t": 0.4, "d": "<", "m": update}),
        json!({"t": 0.5, "d": "<", "m": ask}),
        json!({"t": 0.6, "d": ">", "m": {"id": 1, "result": {"outcome": "allow"}}}),
        json!({"t": 0.7, "d": "<", "m": {"id": 2, "result": {"stopReason": "end_turn"}}}),
    ];
    let transcript = dir.path().join("turn.jsonl");
    let mut file = fs::File::create(&transcript).unwrap();
    for entry in &entries {
        writeln!(file, "{entry}").unwrap();
    }
    let seen = dir.path().join("seen");
    let mut peer = Peer::new(&format!(
        "#record {}\n#chunk 3\n#transcript {}\n#drain\n",
        seen.display(),
        transcript.display()
    ));

    peer.assert_waiting().await;
    peer.send(json!({"id": "init", "method": "initialize"}))
        .await;
    let answer = json!({"id": "init", "result": {"protocolVersion": 1}});
    assert_eq!(peer.next().await, Some(answer));

    peer.send(json!({"method": "unrelated"})).await;
    peer.assert_waiting().await;
    peer.send(json!({"id": 40, "method": "session/prompt"}))
        .await;
    assert_eq!(peer.next().await, Some(update));
    assert_eq!(
        peer.next().await,
        Some(ask),
        "an engine request keeps its id"
    );
    peer.assert_waiting().await;
    peer.send(json!({"id": 1, "result": {"outcome": "deny"}}))
        .await;
    let answer = json!({"id": 40, "result": {"stopReason": "end_turn"}});
    assert_eq!(peer.next().await, Some(answer));

    drop(peer.child.stdin.take());
    assert_eq!(peer.next().await, None);
    let seen = fs::read_to_string(&seen).unwrap();
    assert_eq!(seen.lines().count(), 4, "{seen}");
}

#[tokio::test]
async fn an_awaited_request_readdresses_a_one_way_capture() {
    let capture = fixture("codex/native-child.jsonl");
    let captured: Vec<Value> = fs::read_to_string(&capture)
        .unwrap()
        .lines()
        .take(2)
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let mut peer = Peer::new(&format!(
        "#await thread/start 2\n#await initialize 1\n#replay {} 1-2\n",
        capture.display()
    ));
    peer.send(json!({"id": 7, "method": "initialize"})).await;
    peer.send(json!({"id": 8, "method": "thread/start"})).await;
    for (id, captured) in [7, 8].into_iter().zip(captured) {
        let answer = peer.next().await.unwrap();
        assert_eq!(answer["id"], id);
        assert_eq!(answer["result"], captured["result"]);
    }
}

#[tokio::test]
async fn an_unreaped_or_reused_pid_counts_as_gone() {
    let mut child = play("#stdin\n");
    let process = Process::find(pid(&child)).unwrap();
    assert_alive(std::slice::from_ref(&process));
    drop(child.stdin.take());
    assert_gone(std::slice::from_ref(&process)).await;
    kill(Pid::from_raw(process.pid), None).expect("the zombie should still hold its pid");
    child.wait().await.unwrap();

    let mut earlier = Process::find(std::process::id().cast_signed()).unwrap();
    earlier.start -= 1;
    assert!(!earlier.alive(), "another start time is another process");
}

#[tokio::test]
async fn counts_follow_the_descriptors_of_a_process() {
    let mut child = Command::new("sh")
        .args([
            "-c",
            "echo a; read x; exec 9</dev/null; echo b; read x; exec 9<&-; read x",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = child.stdout.take().unwrap();
    read_exact(&mut stdout, "a\n").await;
    let baseline = Counts::of(pid(&child));
    assert_eq!(baseline.threads, 1);

    stdin.write_all(b"\n").await.unwrap();
    read_exact(&mut stdout, "b\n").await;
    assert_eq!(Counts::of(pid(&child)).fds, baseline.fds + 1);

    stdin.write_all(b"\n").await.unwrap();
    assert_back_to(baseline, || Counts::of(pid(&child))).await;
    assert_eq!(Counts::of(pid(&child)).fds, baseline.fds);
}

#[tokio::test]
async fn a_leaked_task_stays_above_the_baseline_and_a_finished_one_does_not() {
    // Tests running beside this one open descriptors and threads.
    let baseline = Counts {
        fds: usize::MAX,
        threads: usize::MAX,
        ..Counts::here()
    };
    tokio::spawn(async {}).await.unwrap();
    assert_back_to(baseline, Counts::here).await;

    let leaked = tokio::spawn(std::future::pending::<()>());
    assert!(!Counts::here().within(baseline));
    let back = timeout(SILENCE, assert_back_to(baseline, Counts::here)).await;
    assert!(back.is_err(), "the leaked task should hold the check");
    leaked.abort();
    assert_back_to(baseline, Counts::here).await;
}

#[tokio::test]
async fn a_pid_counts_once_its_line_is_complete_and_dies_with_the_list() {
    let dir = tempfile::tempdir().unwrap();
    let pids = dir.path().join("pids");
    let mut child = play(FOREVER);
    fs::write(&pids, pid(&child).to_string()).unwrap();
    let early = timeout(SILENCE, listed(&pids, 1)).await;
    assert!(early.is_err(), "the line may still grow: {early:?}");

    fs::write(&pids, format!("{}\n", pid(&child))).unwrap();
    let list = listed(&pids, 1).await;
    assert_eq!(list[0].pid, pid(&child));
    assert_alive(&list);
    drop(list);
    assert_eq!(exit_signal(&mut child).await, Some(9));
}

#[tokio::test]
async fn a_mistyped_directive_fails_the_script() {
    for line in ["#colse stdout", "#close stdin"] {
        let mut child = play(&format!("# text\n{line}\nnever\n"));
        let stdout = reads(child.stdout.take().unwrap()).await.concat();
        assert_eq!(stdout, b"# text\n");
        let stderr = reads(child.stderr.take().unwrap()).await.concat();
        let stderr = String::from_utf8(stderr).unwrap();
        assert!(stderr.contains(line), "{stderr}");
        let status = timeout(WAIT, child.wait()).await.unwrap().unwrap();
        assert_eq!(status.code(), Some(2));
    }
}
