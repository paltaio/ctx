use std::io::Write as _;
use std::os::unix::fs::PermissionsExt;
use std::sync::mpsc;

use super::*;

const MIB: u64 = 1 << 20;

fn spill_in(dir: &Path, per_session: u64, per_file: u64) -> Spill {
    Spill::new(
        dir,
        SpillCaps {
            per_session,
            per_file,
        },
    )
}

fn captured(chunks: &[&[u8]], spill: &mut Spill) -> Capture {
    let mut capture = Capture::new(3, 2, 1);
    for chunk in chunks {
        capture.add(chunk, spill);
    }
    capture
}

#[test]
fn output_up_to_32_kib_is_returned_whole() {
    let dir = tempfile::tempdir().expect("temp dir");
    let mut spill = spill_in(dir.path(), 16 * MIB, 8 * MIB);
    let block = vec![b'a'; INLINE_BYTES];
    let capture = captured(&[&block[..10], &block[10..]], &mut spill);
    assert_eq!(capture.render(&spill), ("a".repeat(INLINE_BYTES), None));
    assert!(!dir.path().join("spill").exists());
}

#[test]
fn larger_output_keeps_head_and_tail_and_spills_the_whole() {
    let dir = tempfile::tempdir().expect("temp dir");
    let mut spill = spill_in(dir.path(), 16 * MIB, 8 * MIB);
    let mut whole = Vec::new();
    let mut capture = Capture::new(3, 2, 1);
    for i in 0..50_u32 {
        let chunk = format!("{i:04}{}\n", "x".repeat(995)).into_bytes();
        whole.extend_from_slice(&chunk);
        capture.add(&chunk, &mut spill);
    }
    let path = dir.path().join("spill/t3-s2-c1.txt");
    assert_eq!(fs::read(&path).expect("spill file"), whole);
    let (text, kept) = capture.render(&spill);
    assert_eq!(kept.as_deref(), Some("spill/t3-s2-c1.txt"));
    let omitted = whole.len() - 2 * PART_BYTES;
    let expected = format!(
        "{}\n[... {omitted} bytes omitted; full output ({} bytes) saved to {} ...]\n{}",
        String::from_utf8_lossy(&whole[..PART_BYTES]),
        whole.len(),
        path.display(),
        String::from_utf8_lossy(&whole[whole.len() - PART_BYTES..])
    );
    assert_eq!(text, expected);
    let mode = |p: &Path| fs::metadata(p).expect("stat").permissions().mode() & 0o777;
    assert_eq!(mode(&dir.path().join("spill")), 0o700);
    assert_eq!(mode(&path), 0o600);
}

#[test]
fn head_and_tail_are_cut_at_character_boundaries() {
    let dir = tempfile::tempdir().expect("temp dir");
    let mut spill = spill_in(dir.path(), 16 * MIB, 8 * MIB);
    let mut whole = b"a".to_vec();
    whole.extend("é".repeat(20_000).into_bytes());
    let capture = captured(&[&whole], &mut spill);
    let (text, _) = capture.render(&spill);
    let (head, rest) = text.split_once("\n[... ").expect("marker");
    assert_eq!(head, format!("a{}", "é".repeat((PART_BYTES - 2) / 2)));
    let (marker, tail) = rest.split_once(" ...]\n").expect("marker end");
    assert_eq!(tail, "é".repeat(PART_BYTES / 2));
    let omitted = whole.len() - head.len() - tail.len();
    assert!(
        marker.starts_with(&format!("{omitted} bytes omitted;")),
        "{marker}"
    );
}

#[test]
fn the_per_file_cap_stops_the_spill_and_the_marker_says_so() {
    let dir = tempfile::tempdir().expect("temp dir");
    let mut spill = spill_in(dir.path(), 100_000, 40_000);
    let data = vec![b'z'; 50_000];
    let capture = captured(&[&data], &mut spill);
    let path = dir.path().join("spill/t3-s2-c1.txt");
    assert_eq!(fs::metadata(&path).expect("stat").len(), 40_000);
    let (text, kept) = capture.render(&spill);
    assert_eq!(kept.as_deref(), Some("spill/t3-s2-c1.txt"));
    assert!(text.contains(&format!(
        "\n[... {} bytes omitted; the first 40000 of 50000 bytes saved to {} ...]\n",
        50_000 - 2 * PART_BYTES,
        path.display()
    )));
}

#[test]
fn a_spill_that_cannot_be_written_is_reported_and_removed() {
    let dir = tempfile::tempdir().expect("temp dir");
    fs::write(dir.path().join("spill"), "not a directory").expect("write");
    let mut spill = spill_in(dir.path(), 16 * MIB, 8 * MIB);
    let data = vec![b'q'; 40_000];
    let capture = captured(&[&data], &mut spill);
    let (text, kept) = capture.render(&spill);
    assert_eq!(kept, None);
    assert!(
        text.contains(&format!(
            "\n[... {} bytes omitted; the full output (40000 bytes) could not be saved: Not a directory (os error 20) ...]\n",
            40_000 - 2 * PART_BYTES
        )),
        "{text}"
    );
}

#[test]
fn older_spill_files_go_first_when_the_session_cap_is_reached() {
    let dir = tempfile::tempdir().expect("temp dir");
    let spill_dir = dir.path().join("spill");
    fs::create_dir(&spill_dir).expect("mkdir");
    let old = |name: &str, secs: u64| {
        let path = spill_dir.join(name);
        fs::write(&path, vec![b'o'; 30_000]).expect("write");
        let file = File::options().write(true).open(&path).expect("open");
        file.set_modified(SystemTime::UNIX_EPOCH + Duration::from_secs(secs))
            .expect("mtime");
    };
    old("b-older.txt", 100);
    old("a-newer.txt", 200);
    old("c-older.txt", 100);
    let mut spill = spill_in(dir.path(), 100_000, 80_000);
    let capture = captured(&[&vec![b'n'; 60_000]], &mut spill);
    assert!(!spill_dir.join("b-older.txt").exists());
    assert!(!spill_dir.join("c-older.txt").exists());
    assert!(spill_dir.join("a-newer.txt").exists());
    assert_eq!(
        capture.render(&spill).1.as_deref(),
        Some("spill/t3-s2-c1.txt")
    );
    assert_eq!(
        fs::metadata(spill_dir.join("t3-s2-c1.txt"))
            .expect("stat")
            .len(),
        60_000
    );
}

#[test]
fn results_end_with_the_status_line() {
    assert_eq!(
        result_text(String::new(), false, Status::Exit(0)),
        "[no output]\n[exit code: 0]"
    );
    assert_eq!(
        result_text("hi".into(), false, Status::Exit(2)),
        "hi\n[exit code: 2]"
    );
    assert_eq!(
        result_text("hi\n".into(), true, Status::Signal(9)),
        "hi\n[a background process still held the output 2 s after sh exited; its later output is lost and its next write gets SIGPIPE. Redirect background output to a file.]\n[killed by signal 9]"
    );
    assert_eq!(
        result_text("x".into(), false, Status::TimedOut(5)),
        "x\n[timed out after 5 s; process group killed]"
    );
    assert_eq!(
        result_text(String::new(), false, Status::TurnTimedOut),
        "[no output]\n[the turn timed out; process group killed]"
    );
    assert_eq!(
        result_text(String::new(), false, Status::Interrupted),
        "[no output]\n[interrupted; process group killed]"
    );
    assert!(Status::Exit(1).ok() && Status::Signal(9).ok());
    assert!(!Status::TimedOut(1).ok() && !Status::Interrupted.ok());
}

#[test]
fn the_live_tail_coalesces_and_keeps_the_last_4_kib() {
    let mut live = LiveTail::default();
    let start = Instant::now();
    assert_eq!(live.take(start, false), None);
    live.add(b"first");
    assert_eq!(live.take(start, false).as_deref(), Some("first"));
    live.add(b"second");
    assert_eq!(live.take(start + Duration::from_millis(50), false), None);
    assert_eq!(
        live.due_at(),
        Some(start + LIVE_EVERY),
        "the next chunk waits 100 ms"
    );
    let mut big = vec![b'a'; 6000];
    big.extend("é".as_bytes());
    live.add(&big);
    let chunk = live
        .take(start + LIVE_EVERY, false)
        .expect("a chunk is due");
    assert_eq!(chunk.len(), LIVE_BYTES);
    assert!(chunk.ends_with('é'));
    assert_eq!(live.sent_tail().len(), LIVE_BYTES);
    assert!(live.sent_tail().ends_with('é'));
}

#[test]
fn an_incomplete_character_waits_for_its_end() {
    let mut live = LiveTail::default();
    let bytes = "aé".as_bytes();
    live.add(&bytes[..2]);
    let now = Instant::now();
    assert_eq!(live.take(now, false).as_deref(), Some("a"));
    live.add(&bytes[2..]);
    assert_eq!(live.take(now + LIVE_EVERY, false).as_deref(), Some("é"));
    live.add(&[0xE2, 0x82]);
    assert_eq!(live.take(now + 2 * LIVE_EVERY, false), None);
    assert_eq!(
        live.take(now + 2 * LIVE_EVERY, true).as_deref(),
        Some("\u{fffd}")
    );
}

#[test]
fn incomplete_utf8_sequences_are_found_at_either_end() {
    assert_eq!(incomplete_suffix(b"abc"), 0);
    assert_eq!(incomplete_suffix(&[b'a', 0xC3]), 1);
    assert_eq!(incomplete_suffix(&[b'a', 0xE2, 0x82]), 2);
    assert_eq!(incomplete_suffix(&[0xE2, 0x82, 0xAC]), 0);
    assert_eq!(incomplete_suffix(&[0xF0, 0x9F, 0x98]), 3);
    assert_eq!(cut_forward(&[0x82, 0xAC, b'x']), b"x");
    assert_eq!(cut_back(&[b'x', 0xF0, 0x9F]), b"x");
}

#[test]
fn the_reader_sends_each_read_then_the_end() {
    let (reader, mut writer) = io::pipe().expect("pipe");
    let (tx, rx) = mpsc::channel();
    let stop = Arc::new(AtomicBool::new(false));
    spawn_reader(
        reader,
        Arc::clone(&stop),
        Backlog::default(),
        64 << 10,
        move |data| tx.send(data).is_ok(),
    )
    .expect("reader starts");
    writer.write_all(b"hello").expect("write");
    let wait = Duration::from_secs(5);
    assert_eq!(
        rx.recv_timeout(wait).expect("data"),
        Some(b"hello".to_vec())
    );
    drop(writer);
    assert_eq!(rx.recv_timeout(wait).expect("end"), None);
}

#[test]
fn a_stopped_reader_closes_the_pipe_without_sending_the_end() {
    let (reader, mut writer) = io::pipe().expect("pipe");
    let (tx, rx) = mpsc::channel();
    let stop = Arc::new(AtomicBool::new(false));
    spawn_reader(
        reader,
        Arc::clone(&stop),
        Backlog::default(),
        64 << 10,
        move |data| tx.send(data).is_ok(),
    )
    .expect("reader starts");
    stop.store(true, Ordering::SeqCst);
    let until = Instant::now() + Duration::from_secs(5);
    loop {
        match writer.write(b"x") {
            Err(e) if e.kind() == io::ErrorKind::BrokenPipe => break,
            _ => {
                assert!(Instant::now() < until, "the read end stayed open");
                thread::sleep(Duration::from_millis(20));
            }
        }
    }
    assert!(rx.try_iter().all(|d| d.is_some()));
}

#[test]
fn a_reader_waits_while_the_backlog_is_full() {
    let (reader, mut writer) = io::pipe().expect("pipe");
    let (tx, rx) = mpsc::channel();
    let stop = Arc::new(AtomicBool::new(false));
    let backlog = Backlog::default();
    spawn_reader(
        reader,
        Arc::clone(&stop),
        backlog.clone(),
        64 << 10,
        move |data| tx.send(data).is_ok(),
    )
    .expect("reader starts");
    let total = 4 * BACKLOG_BYTES;
    let producer = thread::spawn(move || {
        let chunk = vec![b'x'; 64 << 10];
        for _ in 0..total / chunk.len() {
            writer.write_all(&chunk).expect("write");
        }
    });
    let wait = Duration::from_secs(5);
    let until = Instant::now() + wait;
    while !backlog.full() {
        assert!(Instant::now() < until, "the backlog never filled");
        thread::sleep(Duration::from_millis(10));
    }
    thread::sleep(Duration::from_millis(200));
    let queued: Vec<Vec<u8>> = rx.try_iter().map(|d| d.expect("data")).collect();
    let held: usize = queued.iter().map(Vec::len).sum();
    assert!((BACKLOG_BYTES..BACKLOG_BYTES + READ_BYTES).contains(&held));
    assert_eq!(backlog.0.load(Ordering::SeqCst), held);
    assert!(!producer.is_finished());
    backlog.taken(held);
    let mut received = held;
    while let Some(data) = rx.recv_timeout(wait).expect("output") {
        backlog.taken(data.len());
        received += data.len();
    }
    producer.join().expect("producer");
    assert_eq!(received, total);
    assert_eq!(backlog.0.load(Ordering::SeqCst), 0);
}
