use std::assert_matches;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::ffi::OsStr;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::{PoisonError, RwLockReadGuard};
use std::time::{Duration, UNIX_EPOCH};

use serde_json::{Value, json};
use tempfile::TempDir;

use super::lock::SessionLock;
use super::record::{self, Prefix};
use super::segment;
use super::*;
use crate::protocol::{
    CompactionTrigger, Dialect, Effort, ErrorCode, ErrorReason, InlineProvider, ItemRange, Origin,
    Reason, SessionState, Stop, TurnStatus, Usage, WireError,
};

const CONTEXT: &str = "<environment>\n</environment>";

/// A test's temp directory. While it lives, no test forks.
struct Scratch {
    dir: TempDir,
    _forks: RwLockReadGuard<'static, ()>,
}

impl Scratch {
    fn path(&self) -> &Path {
        self.dir.path()
    }
}

fn supervisor(mode: SupervisorMode) -> (Scratch, SupervisorLock) {
    let forks = crate::FORKS.read().unwrap_or_else(PoisonError::into_inner);
    let tmp = Scratch {
        dir: tempfile::tempdir().expect("temp dir"),
        _forks: forks,
    };
    let lock = SupervisorLock::acquire(StateDir::new(tmp.path().join("state")), mode)
        .expect("fresh state directory locks");
    (tmp, lock)
}

fn serve() -> (Scratch, SupervisorLock) {
    supervisor(SupervisorMode::Serve)
}

fn new_session(input: Option<&str>) -> NewSession {
    NewSession {
        initial_told: Told::default(),
        initial_listener: ListenerState::default(),
        parent: None,
        root: None,
        depth: 0,
        cwd: PathBuf::from("/root/src/app"),
        provider: NewProvider::Profile("anthropic".into()),
        model: "claude-sonnet-5-5".into(),
        effort: None,
        system: StoredSystem {
            mode: StoredSystemMode::Default,
            text: None,
        },
        compaction: true,
        subagents: true,
        tools: Vec::new(),
        title: None,
        context: CONTEXT.into(),
        input: input.map(|text| vec![InputPart::Text(text.into())]),
    }
}

fn create_with(sup: &SupervisorLock, new: NewSession) -> String {
    sup.create_session(new)
        .expect("session is created")
        .summary
        .session()
        .to_owned()
}

fn create(sup: &SupervisorLock, input: Option<&str>) -> String {
    create_with(sup, new_session(input))
}

fn child_of(sup: &SupervisorLock, parent: &str, input: Option<&str>) -> String {
    let mut new = new_session(input);
    new.parent = Some(parent.into());
    new.root = Some(parent.into());
    new.depth = 1;
    create_with(sup, new)
}

fn dir(sup: &SupervisorLock, sid: &str) -> PathBuf {
    sup.state().session(sid).expect("valid id")
}

fn transcript(sup: &SupervisorLock, sid: &str) -> PathBuf {
    dir(sup, sid).join(TRANSCRIPT)
}

fn lines(path: &Path) -> Vec<Value> {
    fs::read_to_string(path)
        .expect("transcript reads")
        .lines()
        .map(|l| serde_json::from_str(l).expect("every line is JSON"))
        .collect()
}

fn queued_records(sup: &SupervisorLock, sid: &str) -> Vec<Value> {
    lines(&transcript(sup, sid))
        .into_iter()
        .filter(|r| r["k"] == "queued")
        .collect()
}

fn append_raw(path: &Path, text: &str) {
    OpenOptions::new()
        .append(true)
        .open(path)
        .and_then(|mut f| f.write_all(text.as_bytes()))
        .expect("raw append");
}

fn client(text: &str) -> ClientInput {
    ClientInput {
        origin: Origin::Client,
        parts: vec![InputPart::Text(text.into())],
        provider: None,
        model: None,
        effort: None,
    }
}

fn queued_text(origin: Origin, text: &str) -> QueuedInput {
    QueuedInput {
        origin,
        parts: vec![InputPart::Text(text.into())],
        provider: None,
        model: None,
        effort: None,
        wake: None,
    }
}

fn inline(base_url: &str, key: &str) -> NewProvider {
    NewProvider::Inline(Box::new(
        serde_json::from_value::<InlineProvider>(json!({
            "dialect": "chat", "base_url": base_url, "api_key": key,
        }))
        .expect("inline provider"),
    ))
}

fn user(turn: u64, text: &str, q: Vec<u64>) -> Item {
    Item::User(UserRecord {
        told: Told::default(),
        listener: None,
        for_step: None,
        continuation: None,
        at: String::new(),
        id: 0,
        turn,
        origin: Origin::Client,
        content: vec![StoredPart::Text { text: text.into() }],
        q,
        child: None,
        child_turn: None,
    })
}

fn assistant(turn: u64, calls: &[&str]) -> Item {
    Item::Assistant(AssistantRecord {
        cut_call: false,
        boot_id: None,
        at: String::new(),
        id: 0,
        turn,
        step: 1,
        provider: "anthropic".into(),
        dialect: Dialect::Anthropic,
        base_url: "https://api.anthropic.com".into(),
        model: "claude-sonnet-5-5".into(),
        parts: calls
            .iter()
            .map(|&call_id| NeutralPart::ToolCall {
                call_id: call_id.into(),
                name: "shell".into(),
                args: "{\"command\":\"make\"}".into(),
            })
            .collect(),
        native: Native {
            dialect: Dialect::Anthropic,
            json: json!([]),
        },
        stop: Stop::ToolUse,
        usage: Usage::default(),
        cred: None,
    })
}

fn tool_result(turn: u64, call_id: &str) -> Item {
    Item::ToolResult(ToolResultRecord {
        told: Told::default(),
        at: String::new(),
        id: 0,
        turn,
        call_id: call_id.into(),
        name: "shell".into(),
        ok: true,
        content: vec![StoredPart::Text { text: "ok".into() }],
        spill: None,
    })
}

fn state(state: SessionState, turn: u64) -> StateRecord {
    StateRecord {
        at: String::new(),
        state,
        turn,
        reason: None,
        status: None,
        usage: None,
        totals: Totals {
            turns: u32::try_from(turn).expect("small turn"),
            usage: Usage::default(),
        },
        compact: false,
        wake: true,
    }
}

fn compaction(turn: u64, from: u64, to: u64) -> NewCompaction {
    NewCompaction {
        turn,
        replaces: ItemRange { from, to },
        summary: "1. Task: fix the build.".into(),
        retained_client_messages: Vec::new(),
        trigger: CompactionTrigger::Manual,
        tokens_before: 900,
        tokens_after: 100,
        provider: "anthropic".into(),
        model: "claude-sonnet-5-5".into(),
        turn_continuations: 0,
        turn_stop: None,
        turn_step: 0,
        turn_usage: Usage::default(),
    }
}

/// The bytes of `line` in `text`, without the `\n`.
fn line_bytes(text: &[u8], line: Line) -> &[u8] {
    let at = usize::try_from(line.at).expect("small");
    &text[at..at + line.len]
}

/// The tail record that copies item `id` from the session's active
/// segment.
fn tail_of(sup: &SupervisorLock, sid: &str, id: u64) -> TailRecord {
    let text = fs::read(transcript(sup, sid)).expect("transcript");
    let mut at = 0;
    for line in text.split_inclusive(|&b| b == b'\n') {
        let bytes = line.strip_suffix(b"\n").unwrap_or(line);
        if record::item_id(bytes) == Some(id) {
            return TailRecord::Item {
                id,
                line: Line::new(at, bytes.len()),
            };
        }
        at += line.len() as u64;
    }
    unreachable!("item {id} is in the active segment")
}

fn pending_qs(worker: &WorkerSession) -> Vec<u64> {
    worker.pending_inputs().map(|q| q.q).collect()
}

fn history_ids(sup: &SupervisorLock, sid: &str, after: u64) -> (Vec<u64>, HistoryInfo) {
    read_history(sup.state(), sid, after, Vec::new, |ids, item| {
        ids.push(item.id());
        true
    })
    .expect("history reads")
}

#[test]
fn create_writes_header_context_and_queued_input() {
    let (_tmp, sup) = serve();
    let created = sup
        .create_session(new_session(Some("Fix the failing build")))
        .expect("session is created");
    let sid = created.summary.session().to_owned();
    assert!(is_session_id(&sid), "{sid}");
    assert_eq!(created.queued, Some(QueuedAt { q: 1, position: 1 }));
    let lines = lines(&transcript(&sup, &sid));
    assert_eq!(lines.len(), 3);
    let header = &lines[0];
    assert_eq!(header["k"], "header");
    assert_eq!(header["root"], sid.as_str());
    assert_eq!(header["provider"], json!({"profile": "anthropic"}));
    for field in ["parent", "effort", "title"] {
        assert_eq!(header[field], Value::Null, "{field}");
        assert!(
            header.as_object().expect("object").contains_key(field),
            "{field}"
        );
    }
    assert_eq!(header["preview"], "Fix the failing build");
    assert_eq!(header["segment"], 1);
    assert_eq!(header["q"], 0);
    assert_eq!(header["delivered"], json!({}));
    assert_eq!(header["system"], json!({"mode": "default"}));
    assert_eq!(header["created"], header["at"]);
    assert_eq!(lines[1]["k"], "user");
    assert_eq!(lines[1]["id"], 1);
    assert_eq!(lines[1]["origin"], "context");
    assert_eq!(
        lines[1]["content"],
        json!([{"type": "text", "text": CONTEXT}])
    );
    assert_eq!(lines[2]["k"], "queued");
    assert_eq!(lines[2]["q"], 1);
    assert_eq!(lines[2]["origin"], "client");
    let mode = fs::metadata(dir(&sup, &sid))
        .expect("session dir")
        .permissions()
        .mode();
    assert_eq!(mode & 0o777, 0o700);
}

#[test]
fn failed_create_removes_the_session_directory() {
    let (_tmp, sup) = serve();
    let mut new = new_session(None);
    new.cwd = PathBuf::from(OsStr::from_bytes(b"/root/\xff"));
    assert_matches!(
        sup.create_session(new).map_err(|e| *e),
        Err(StoreErrorKind::Encode(_))
    );
    let left: Vec<_> = fs::read_dir(sup.state().sessions())
        .expect("sessions dir")
        .collect();
    assert!(left.is_empty(), "{left:?}");
}

#[test]
fn a_torn_tail_is_replaced_with_a_repair_record_before_the_next_write() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, None);
    let path = transcript(&sup, &sid);
    let torn = r#"{"k":"state","at":"2026-10-20T14:00:00.000Z","sta"#;
    append_raw(&path, torn);
    let original = fs::File::open(&path).expect("old reader");
    let before = fs::read(&path).expect("torn segment");
    let (worker, loaded) = WorkerSession::open(sup.state(), &sid).expect("worker opens");
    drop(worker);
    assert!(loaded.skipped.is_empty());
    let text = fs::read_to_string(&path).expect("transcript");
    assert!(text.ends_with("}\n"), "{text}");
    let records = lines(&path);
    assert_eq!(records.len(), 3);
    assert_eq!(records[2]["k"], "tail_repaired");
    assert_eq!(records[2]["discarded_bytes"], torn.len());
    assert_eq!(
        io::read_to_string(original)
            .expect("old segment")
            .as_bytes(),
        before
    );
    assert!(
        text.as_bytes()
            .starts_with(&before[..before.len() - torn.len()])
    );
    assert!(!dir(&sup, &sid).join(TRANSCRIPT_TMP).exists());

    append_raw(&path, "{\"k\":\"sta\n");
    let mut session = sup.open_session(&sid, None).expect("supervisor opens");
    session
        .update(Some("Build fix".into()), None)
        .expect("meta");
    drop(session);
    let lines = lines(&path);
    assert_eq!(lines.len(), 5);
    assert_eq!(lines[3]["k"], "tail_repaired");
    assert_eq!(lines[3]["discarded_bytes"], "{\"k\":\"sta\n".len());
    assert_eq!(lines[4]["k"], "meta");
    assert_eq!(lines[4]["title"], "Build fix");
}

#[test]
fn startup_only_removes_abandoned_repair_copies() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, None);
    let d = dir(&sup, &sid);
    let active = d.join(TRANSCRIPT);
    let repair = d.join(segment::REPAIR_TMP);
    let held = SessionLock::try_acquire(sup.state(), &sid).expect("repair lock");
    let bytes = sup.state().session_size(&sid).expect("size");
    fs::copy(&active, &repair).expect("copy");
    sup.scan().expect("scan during copy");
    assert!(repair.exists());
    drop(held);
    assert_eq!(sup.scan().expect("scan after exit").entries[0].size, bytes);
    assert!(!repair.exists());

    fs::rename(&active, &repair).expect("only a repair copy remains");
    let scan = sup.scan().expect("scan without active segment");
    assert!(scan.entries.is_empty());
    assert_eq!(scan.removed, [sid]);
}

#[test]
fn missing_active_segment_is_promoted_from_the_temp_file() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, Some("hello"));
    let d = dir(&sup, &sid);
    fs::rename(d.join(TRANSCRIPT), d.join(TRANSCRIPT_TMP)).expect("rename");
    let (worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker opens");
    assert!(d.join(TRANSCRIPT).exists());
    assert!(!d.join(TRANSCRIPT_TMP).exists());
    assert_eq!(pending_qs(&worker), [1]);
    drop(worker);

    fs::write(d.join(TRANSCRIPT_TMP), "{\"k\":\"header\"").expect("stale temp file");
    drop(sup.open_session(&sid, None).expect("supervisor opens"));
    assert!(!d.join(TRANSCRIPT_TMP).exists());
    assert_eq!(lines(&d.join(TRANSCRIPT)).len(), 3);
}

#[test]
fn leftover_credentials_temp_file_is_removed() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, None);
    let d = dir(&sup, &sid);
    fs::write(d.join(CREDENTIALS_TMP), "{").expect("leftover temp file");
    let mut session = sup.open_session(&sid, None).expect("supervisor opens");
    assert!(!d.join(CREDENTIALS_TMP).exists());
    let mut input = client("use this provider");
    input.provider = Some(inline("https://api.deepseek.com", "sk-one"));
    session.queue_input(input).expect("queued with credentials");
    assert!(d.join(CREDENTIALS).exists());
    assert!(!d.join(CREDENTIALS_TMP).exists());
}

#[test]
fn credentials_are_private_and_replaced_atomically() {
    let (_tmp, sup) = serve();
    let mut new = new_session(Some("hi"));
    new.provider = inline("https://api.deepseek.com", "sk-create");
    let sid = create_with(&sup, new);
    let d = dir(&sup, &sid);
    let path = d.join(CREDENTIALS);
    let mode = |p: &Path| fs::metadata(p).expect("file").permissions().mode() & 0o777;
    let read =
        |p: &Path| -> Value { serde_json::from_slice(&fs::read(p).expect("read")).expect("json") };
    assert_eq!(mode(&path), 0o600);
    assert_eq!(read(&path)["1"]["api_key"], "sk-create");
    let text = fs::read_to_string(transcript(&sup, &sid)).expect("transcript");
    assert!(!text.contains("sk-create"));
    assert_eq!(
        lines(&transcript(&sup, &sid))[0]["provider"],
        json!({"inline": {"dialect": "chat", "base_url": "https://api.deepseek.com", "cred": "1"}})
    );

    let mut session = sup.open_session(&sid, None).expect("supervisor opens");
    let mut input = client("switch");
    input.provider = Some(inline("https://openrouter.ai/api/v1", "sk-queued"));
    session.queue_input(input).expect("queued");
    drop(session);
    assert_eq!(read(&path)["1"]["api_key"], "sk-create");
    assert_eq!(read(&path)["2"]["api_key"], "sk-queued");
    assert_eq!(mode(&path), 0o600);

    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker");
    worker
        .append_item(user(1, "hi switch", vec![1, 2]))
        .expect("user");
    worker
        .append_config(ConfigRecord {
            at: String::new(),
            provider: ProviderRef::Profile("anthropic".into()),
            model: "claude-sonnet-5-5".into(),
            effort: None,
        })
        .expect("config");
    let fresh = serde_json::from_value::<InlineProvider>(json!({
        "dialect": "anthropic", "base_url": "https://api.anthropic.com", "api_key": "sk-new"
    }))
    .expect("provider");
    assert_eq!(
        worker
            .provider_ref(NewProvider::Inline(Box::new(fresh)))
            .expect("written"),
        Some(ProviderRef::Inline(InlineRef {
            dialect: Dialect::Anthropic,
            base_url: "https://api.anthropic.com".into(),
            cred: CredId::new(3),
        }))
    );
    let creds = worker.credentials().expect("read").expect("file exists");
    assert_eq!(creds.keys().copied().collect::<Vec<_>>(), [CredId::new(3)]);
    assert_eq!(mode(&path), 0o600);
}

#[test]
fn an_inline_provider_equal_to_the_next_binding_reuses_its_entry() {
    let (_tmp, sup) = serve();
    let mut new = new_session(None);
    new.provider = inline("https://api.deepseek.com", "sk-one");
    let sid = create_with(&sup, new);
    let path = dir(&sup, &sid).join(CREDENTIALS);
    let keys = || -> Vec<String> {
        let entries: Value = serde_json::from_slice(&fs::read(&path).expect("read")).expect("json");
        entries
            .as_object()
            .expect("an object")
            .keys()
            .cloned()
            .collect()
    };
    let mut session = sup.open_session(&sid, None).expect("supervisor opens");
    let mut same = client("same provider");
    same.provider = Some(inline("https://api.deepseek.com", "sk-one"));
    session.queue_input(same).expect("queued");
    let mut other = client("other key");
    other.provider = Some(inline("https://api.deepseek.com", "sk-two"));
    session.queue_input(other).expect("queued");
    drop(session);
    let queued = queued_records(&sup, &sid);
    assert_eq!(queued[0].get("provider"), None);
    assert_eq!(queued[1]["provider"]["inline"]["cred"], "2");
    assert_eq!(keys(), ["1", "2"]);

    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker");
    assert_eq!(
        worker
            .provider_ref(inline("https://api.deepseek.com", "sk-two"))
            .expect("read"),
        None,
        "the pending input's provider is the one the next turn starts with"
    );
    assert_matches!(
        worker.provider_ref(inline("https://api.deepseek.com", "sk-one")),
        Ok(Some(ProviderRef::Inline(InlineRef { cred, .. }))) if cred == CredId::new(3)
    );
}

#[test]
fn the_next_cred_id_counts_the_ones_assistant_items_reference() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, None);
    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker");
    let Item::Assistant(record) = assistant(1, &[]) else {
        unreachable!("an assistant item");
    };
    worker
        .append_item(Item::Assistant(AssistantRecord {
            provider: "inline".into(),
            cred: Some(CredId::new(7)),
            ..record
        }))
        .expect("assistant");
    drop(worker);
    let mut session = sup.open_session(&sid, None).expect("supervisor opens");
    let mut input = client("switch");
    input.provider = Some(inline("https://api.deepseek.com", "sk-one"));
    session.queue_input(input).expect("queued");
    drop(session);
    let queued = queued_records(&sup, &sid);
    assert_eq!(queued[0]["provider"]["inline"]["cred"], "8");
}

#[test]
fn pending_queued_inputs_drain_into_the_next_turn() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, Some("first"));
    let at = sup
        .open_session(&sid, None)
        .expect("supervisor opens")
        .queue_input(client("second"))
        .expect("queued");
    assert_eq!(at, QueuedAt { q: 2, position: 2 });

    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker");
    let texts: Vec<_> = worker.pending_inputs().map(|q| q.content.clone()).collect();
    let text = |t: &str| vec![StoredPart::Text { text: t.to_owned() }];
    assert_eq!(texts, [text("first"), text("second")]);
    worker
        .append_state(state(SessionState::Running, 1))
        .expect("running");
    let item = worker
        .append_item(user(1, "first\nsecond", vec![1, 2]))
        .expect("user");
    assert_eq!(item.id(), 2);
    assert!(worker.summary().pending().is_empty());
    assert_eq!(worker.pending_inputs().count(), 0);
    drop(worker);

    let (worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker reopens");
    assert_eq!(worker.pending_inputs().count(), 0);
    assert_eq!(worker.summary().state(), SessionState::Running);
}

#[test]
fn pending_inputs_carry_their_binding_switches() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, Some("first"));
    let mut session = sup.open_session(&sid, None).expect("supervisor opens");
    let switch = |model: Option<&str>, effort| ClientInput {
        model: model.map(str::to_owned),
        effort,
        ..client("switch")
    };
    session
        .queue_input(switch(Some("claude-opus-5-5"), Some(Effort::High)))
        .expect("queued");
    session
        .queue_input(switch(None, Some(Effort::Low)))
        .expect("queued");
    let check = |summary: &Summary| {
        let switches: Vec<(Option<&str>, Option<Effort>)> = summary
            .pending()
            .iter()
            .map(|p| (p.model.as_deref(), p.effort))
            .collect();
        assert_eq!(
            switches,
            [
                (None, None),
                (Some("claude-opus-5-5"), Some(Effort::High)),
                (None, Some(Effort::Low))
            ]
        );
        assert_eq!(
            summary.next_binding(),
            BindingRef {
                provider: &ProviderRef::Profile("anthropic".into()),
                model: "claude-opus-5-5",
                effort: Some(Effort::Low),
            }
        );
        assert_eq!(summary.model(), "claude-sonnet-5-5");
    };
    check(session.summary());
    drop(session);
    let scan = sup.scan().expect("scan");
    check(&scan.entries[0].summary);
}

#[test]
fn killed_record_cancels_earlier_queued_inputs() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, Some("first"));
    let mut session = sup.open_session(&sid, None).expect("supervisor opens");
    session.queue_input(client("second")).expect("queued");
    assert!(
        session
            .record_state(SupervisorState::Killed { wake: true })
            .expect("killed")
    );
    assert!(session.summary().pending().is_empty());
    assert!(
        !session
            .record_state(SupervisorState::Killed { wake: true })
            .expect("no-op")
    );
    assert_matches!(
        session.queue_input(client("third")).map_err(|e| *e),
        Err(StoreErrorKind::Ended { .. })
    );
    assert_matches!(
        session.update(None, Some(false)).map_err(|e| *e),
        Err(StoreErrorKind::Ended { .. })
    );
    drop(session);

    let (worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker");
    assert_eq!(worker.pending_inputs().count(), 0);
    assert_eq!(worker.summary().state(), SessionState::Killed);
    drop(worker);
    let scan = sup.scan().expect("scan");
    assert!(scan.entries[0].summary.pending().is_empty());
    assert_eq!(lines(&transcript(&sup, &sid)).len(), 5);
}

#[test]
fn an_interrupt_record_needs_a_turn_in_progress() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, Some("go"));
    let before = lines(&transcript(&sup, &sid)).len();
    let mut session = sup.open_session(&sid, None).expect("supervisor opens");
    assert!(
        !session
            .record_state(SupervisorState::Interrupted)
            .expect("nothing to interrupt")
    );
    drop(session);
    assert_eq!(lines(&transcript(&sup, &sid)).len(), before);

    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker");
    worker
        .append_state(state(SessionState::Running, 1))
        .expect("running");
    worker
        .append_state(state(SessionState::Completed, 1))
        .expect("completed");
    drop(worker);
    let mut session = sup.open_session(&sid, None).expect("supervisor opens");
    assert!(
        !session
            .record_state(SupervisorState::Interrupted)
            .expect("the turn already ended")
    );
    drop(session);

    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker");
    worker
        .append_state(state(SessionState::Running, 2))
        .expect("running");
    drop(worker);
    let mut session = sup.open_session(&sid, None).expect("supervisor opens");
    assert!(
        session
            .record_state(SupervisorState::Interrupted)
            .expect("the open turn ends")
    );
    assert_eq!(session.summary().state(), SessionState::Completed);
    assert_eq!(session.summary().reason(), Some(Reason::Interrupted));
    assert!(
        !session
            .record_state(SupervisorState::Interrupted)
            .expect("no second end")
    );
    drop(session);
    let last = lines(&transcript(&sup, &sid)).pop().expect("a line");
    assert_eq!(last["status"], "interrupted");
    assert_eq!(last["turn"], 2);
}

#[test]
fn supervisor_turn_ends_keep_turn_and_totals() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, Some("go"));
    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker");
    worker
        .append_state(state(SessionState::Running, 4))
        .expect("running");
    drop(worker);
    let mut session = sup.open_session(&sid, None).expect("supervisor opens");
    assert!(
        session
            .record_state(SupervisorState::CrashLoop)
            .expect("crash loop")
    );
    let summary = session.summary();
    assert_eq!(summary.state(), SessionState::Failed);
    assert_eq!(summary.reason(), Some(Reason::CrashLoop));
    assert_eq!(summary.turn(), 4);
    assert_eq!(summary.totals().turns, 4);
    drop(session);
    let last = lines(&transcript(&sup, &sid)).pop().expect("a line");
    assert_eq!(last["status"], "failed");
    assert_eq!(last["reason"], "crash_loop");
}

#[test]
fn failed_append_stops_the_worker_handle() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, None);
    let path = transcript(&sup, &sid);
    let before = fs::read(&path).expect("transcript");
    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker");
    worker.redirect_appends(Path::new("/dev/full"));
    let err = worker
        .append_state(state(SessionState::Running, 1))
        .expect_err("a full device refuses the append");
    let StoreErrorKind::Io { source, .. } = &*err else {
        unreachable!("a write failure is an I/O error: {err}");
    };
    assert_eq!(source.raw_os_error(), Some(28), "{source}");
    assert!(worker.is_stopped());
    assert_matches!(
        worker.append_meta(Meta::default()).map_err(|e| *e),
        Err(StoreErrorKind::Stopped)
    );
    assert_matches!(
        worker
            .queue_input(queued_text(Origin::Client, "x"))
            .map_err(|e| *e),
        Err(StoreErrorKind::Stopped)
    );
    assert_matches!(
        worker
            .rewrite(compaction(1, 2, 2), Vec::new())
            .map_err(|e| *e),
        Err(StoreErrorKind::Stopped)
    );
    assert_eq!(worker.summary().state(), SessionState::Created);
    drop(worker);
    assert_eq!(fs::read(&path).expect("transcript"), before);
}

#[test]
fn interrupted_tool_calls_get_failed_results() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, None);
    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker");
    worker
        .append_item(user(1, "build it", Vec::new()))
        .expect("user");
    worker
        .append_item(assistant(1, &["call_a", "call_b"]))
        .expect("assistant");
    worker
        .append_item(tool_result(1, "call_a"))
        .expect("result");
    drop(worker);

    let (worker, loaded) = WorkerSession::open(sup.state(), &sid).expect("worker reopens");
    let Some(Record::ToolResult(result)) = loaded.records.last() else {
        unreachable!("the repair appends a tool result");
    };
    assert_eq!(result.id, 5);
    assert_eq!(result.call_id, "call_b");
    assert_eq!(result.turn, 1);
    assert!(!result.ok);
    assert_eq!(
        result.content,
        [StoredPart::Text {
            text: INTERRUPTED_CALL.into()
        }]
    );
    drop(worker);
    let (_, loaded) = WorkerSession::open(sup.state(), &sid).expect("third open");
    assert_eq!(loaded.records.len(), 5);
}

#[test]
fn older_compactions_default_to_no_retained_clients() {
    let legacy = json!({
        "at": "", "id": 3, "turn": 1, "replaces": {"from": 2, "to": 2},
        "summary": "finished", "trigger": "manual", "provider": "p", "model": "m",
        "tokens_before": 900, "tokens_after": 100, "turn_step": 0,
        "turn_continuations": 0, "turn_usage": Usage::default()
    });
    let old: CompactionRecord = serde_json::from_value(legacy.clone()).expect("older record");
    assert!(old.retained_client_messages.is_empty());
    assert_eq!(serde_json::to_value(old).expect("serialize"), legacy);
}

#[test]
fn item_ids_and_q_survive_reload_and_rewrite() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, Some("first"));
    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker");
    let second = queued_text(Origin::Client, "second");
    assert_eq!(worker.queue_input(second.clone()).expect("q2").q, 2);
    assert_eq!(worker.summary().first_client_id(), None);
    let consumed = worker
        .append_item(user(1, "first second", vec![1, 2]))
        .expect("user");
    assert_eq!(consumed.id(), 2);
    drop(worker);

    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("reload");
    assert_eq!(worker.summary().next_item_id(), 3);
    assert_eq!(worker.summary().max_q(), 2);
    let id = worker
        .rewrite(compaction(1, 2, 2), Vec::new())
        .expect("rewrite")
        .item
        .id;
    assert_eq!(id, 3);
    assert_eq!(worker.summary().header().q, 2);
    assert_eq!(worker.queue_input(second.clone()).expect("q3").q, 3);
    let third = worker.append_item(user(2, "third", vec![3])).expect("user");
    assert_eq!(third.id(), 4);
    drop(worker);

    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("reload after rewrite");
    assert_eq!(worker.summary().first_client_id(), Some(2));
    assert_eq!(worker.summary().next_item_id(), 5);
    assert_eq!(worker.queue_input(second).expect("q4").q, 4);
}

#[test]
fn stripped_history_survives_an_incomplete_append_and_rotation() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, None);
    let (mut worker, loaded) = WorkerSession::open(sup.state(), &sid).expect("worker");
    assert_eq!(loaded.stripped_through, 0);
    worker.append_item(user(1, "first", vec![])).expect("user");
    worker.append_stripped(2).expect("watermark");
    worker.append_item(user(1, "second", vec![])).expect("user");
    drop(worker);
    let path = dir(&sup, &sid).join(TRANSCRIPT);
    OpenOptions::new()
        .append(true)
        .open(&path)
        .expect("transcript")
        .write_all(br#"{"k":"stripped","stripped_through":3"#)
        .expect("partial line");
    let (mut worker, loaded) = WorkerSession::open(sup.state(), &sid).expect("repair");
    assert_eq!(loaded.stripped_through, 2);
    assert_eq!(worker.summary().stripped_through(), 2);
    worker
        .rewrite(compaction(1, 2, 3), vec![])
        .expect("rewrite");
    drop(worker);
    assert_eq!(lines(&path)[0]["stripped_through"], 2);
    let (worker, loaded) = WorkerSession::open(sup.state(), &sid).expect("reload");
    assert_eq!(worker.summary().stripped_through(), 2);
    assert_eq!(loaded.stripped_through, 2);
}

#[test]
fn rewrite_writes_a_self_describing_segment() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, Some("go"));
    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker");
    worker
        .append_state(state(SessionState::Running, 1))
        .expect("running");
    worker.append_item(user(1, "go", vec![1])).expect("user 2");
    worker
        .append_item(assistant(1, &["call_a"]))
        .expect("assistant 3");
    let result = worker
        .append_item(tool_result(1, "call_a"))
        .expect("result 4");
    assert_eq!(worker.append_clear(4, vec![4]).expect("clear").rewrite, 5);
    worker
        .append_meta(Meta {
            at: String::new(),
            title: Some("Build fix".into()),
            compaction: Some(false),
        })
        .expect("meta");
    worker
        .queue_input(queued_text(Origin::Client, "later"))
        .expect("pending input");
    let tail = vec![
        tail_of(&sup, &sid, result.id()),
        TailRecord::Clear(Clear {
            at: "2026-10-20T14:00:00.000Z".into(),
            rewrite: 5,
            first: 4,
            items: vec![4],
        }),
    ];
    let id = worker
        .rewrite(compaction(1, 2, 3), tail)
        .expect("rewrite")
        .item
        .id;
    assert_eq!(id, 5);
    drop(worker);

    let d = dir(&sup, &sid);
    assert!(d.join("transcript.1.jsonl").exists());
    let active = lines(&d.join(TRANSCRIPT));
    let kinds: Vec<_> = active.iter().map(|l| l["k"].as_str().expect("k")).collect();
    assert_eq!(
        kinds,
        [
            "header",
            "user",
            "compaction",
            "tool_result",
            "clear",
            "state",
            "queued"
        ]
    );
    assert_eq!(active[0]["segment"], 2);
    assert_eq!(active[0]["title"], "Build fix");
    assert_eq!(active[0]["compaction"], false);
    assert_eq!(active[2]["id"], 5);
    let scan = sup.scan().expect("scan");
    let summary = &scan.entries[0].summary;
    assert_eq!(summary.state(), SessionState::Running);
    assert_eq!(summary.turn(), 1);
    assert_eq!(summary.last_item(), 5);
    assert_eq!(summary.title(), Some("Build fix"));
    assert_eq!(
        summary.pending().iter().map(|p| p.q).collect::<Vec<_>>(),
        [2]
    );
}

#[test]
fn rewrite_carries_delivered_and_preview() {
    let (_tmp, sup) = serve();
    let long = "x".repeat(200);
    let mut new = new_session(None);
    new.input = Some(vec![
        InputPart::Image {
            media_type: "image/png".into(),
            file: Attachment {
                n: 1,
                name: "image.png".into(),
                data: vec![0x89, b'P', b'N', b'G'],
            },
        },
        InputPart::Text(long),
    ]);
    let sid = create_with(&sup, new);
    let d = dir(&sup, &sid);
    assert_eq!(
        fs::read(d.join("files/q1-1-image.png")).expect("attachment"),
        [0x89, b'P', b'N', b'G']
    );
    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker");
    let preview = worker.summary().preview().expect("preview").to_owned();
    assert_eq!(preview.chars().count(), 120);
    let first = worker
        .pending_inputs()
        .next()
        .expect("queued input")
        .content
        .clone();
    assert_eq!(
        first[0],
        StoredPart::Image {
            media_type: "image/png".into(),
            file: "files/q1-1-image.png".into()
        }
    );
    let mut input = queued_text(Origin::Wake, "[subagent s1 finished: completed]");
    input.wake = Some(("s019a0000000000000001".into(), 3));
    worker.queue_input(input).expect("wake-up");
    worker
        .append_input(
            1,
            Origin::Wake,
            vec![InputPart::Text("[subagent s2 finished: completed]".into())],
            Some(("s019a0000000000000002".into(), 1)),
        )
        .expect("wake-up item");
    worker
        .append_item(Item::User(UserRecord {
            told: Told::default(),
            listener: None,
            for_step: None,
            continuation: None,
            at: String::new(),
            id: 0,
            turn: 1,
            origin: Origin::Client,
            content: first,
            q: vec![1, 2],
            child: None,
            child_turn: None,
        }))
        .expect("consumes both");
    worker
        .rewrite(compaction(1, 2, 3), Vec::new())
        .expect("rewrite");
    drop(worker);

    let header = &lines(&d.join(TRANSCRIPT))[0];
    assert_eq!(header["preview"], preview.as_str());
    assert_eq!(header["first_client_id"], 3);
    assert_eq!(
        header["delivered"],
        json!({"s019a0000000000000001": 3, "s019a0000000000000002": 1})
    );
    let (worker, _) = WorkerSession::open(sup.state(), &sid).expect("reload");
    let summary = worker.summary();
    assert_eq!(summary.preview(), Some(preview.as_str()));
    assert!(summary.is_delivered("s019a0000000000000001", 3));
    assert!(summary.is_delivered("s019a0000000000000001", 2));
    assert!(!summary.is_delivered("s019a0000000000000001", 4));
    assert!(summary.is_delivered("s019a0000000000000002", 1));
}

#[test]
fn rewrite_is_refused_on_a_killed_session() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, None);
    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker");
    worker
        .append_state(state(SessionState::Killed, 0))
        .expect("killed");
    assert_matches!(
        worker
            .rewrite(compaction(0, 1, 1), Vec::new())
            .map_err(|e| *e),
        Err(StoreErrorKind::Ended { .. })
    );
}

#[test]
fn archives_are_named_by_segment_after_an_archive_was_evicted() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, None);
    let d = dir(&sup, &sid);
    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker");
    worker.append_item(user(1, "a", Vec::new())).expect("item");
    worker
        .rewrite(compaction(1, 2, 2), Vec::new())
        .expect("rotation 1");
    worker
        .rewrite(compaction(1, 3, 3), Vec::new())
        .expect("rotation 2");
    let second = fs::read(d.join("transcript.2.jsonl")).expect("archive 2");
    fs::remove_file(d.join("transcript.1.jsonl")).expect("evicted");
    worker
        .rewrite(compaction(1, 4, 4), Vec::new())
        .expect("rotation 3");
    assert_eq!(
        fs::read(d.join("transcript.2.jsonl")).expect("archive 2"),
        second
    );
    assert_eq!(lines(&d.join("transcript.3.jsonl"))[0]["segment"], 3);
    assert_eq!(lines(&d.join(TRANSCRIPT))[0]["segment"], 4);
    assert!(!d.join("transcript.1.jsonl").exists());
}

#[test]
fn history_reads_every_segment_once_by_ascending_id() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, None);
    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker");
    for text in ["a", "b", "c"] {
        worker.append_item(user(1, text, Vec::new())).expect("item");
    }
    let tail = worker
        .append_item(user(1, "d", Vec::new()))
        .expect("item 5");
    let rewrite = worker
        .rewrite(compaction(1, 2, 4), vec![tail_of(&sup, &sid, tail.id())])
        .expect("rewrite")
        .item
        .id;
    assert_eq!(rewrite, 6);
    worker
        .append_item(user(2, "e", Vec::new()))
        .expect("item 7");
    drop(worker);

    let (ids, info) = history_ids(&sup, &sid, 0);
    assert_eq!(ids, [1, 2, 3, 4, 5, 6, 7]);
    assert_eq!((info.first_item, info.last_item, info.more), (1, 7, false));
    assert_eq!(history_ids(&sup, &sid, 4).0, [5, 6, 7]);

    let (taken, info) = read_history(sup.state(), &sid, 0, Vec::new, |ids, item| {
        if ids.len() == 3 {
            return false;
        }
        ids.push(item.id());
        true
    })
    .expect("history");
    assert_eq!(taken, [1, 2, 3]);
    assert!(info.more);

    fs::remove_file(dir(&sup, &sid).join("transcript.1.jsonl")).expect("evicted");
    let (ids, info) = history_ids(&sup, &sid, 0);
    assert_eq!(ids, [1, 5, 6, 7]);
    assert_eq!(info.first_item, 5);
}

#[test]
fn unknown_kinds_and_bad_middle_lines_are_skipped() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, None);
    let path = transcript(&sup, &sid);
    append_raw(
        &path,
        "{\"k\":\"note\",\"at\":\"2026-10-20T14:00:00.000Z\"}\nnot json\n\
         {\"k\":\"meta\",\"title\":\"no at\"}\n\
         {\"k\":\"meta\",\"at\":\"2099-01-01T00:00:00.000Z\",\"title\":\"kept\"}\n",
    );
    let scan = sup.scan().expect("scan");
    let skipped: Vec<_> = scan.skipped.iter().map(|s| s.at).collect();
    assert_eq!(skipped, [3, 4, 5].map(LineAt::Number));
    assert_eq!(scan.skipped[0].session, sid);
    assert_eq!(scan.skipped[0].file, path);
    let summary = &scan.entries[0].summary;
    assert_eq!(summary.title(), Some("kept"));
    assert_eq!(summary.updated(), "2099-01-01T00:00:00.000Z");

    let (_, loaded) = WorkerSession::open(sup.state(), &sid).expect("worker");
    let lines: Vec<_> = loaded.skipped.iter().map(|s| s.at).collect();
    assert_eq!(lines, [3, 4, 5].map(LineAt::Number));
    let text = fs::read_to_string(&path).expect("transcript");
    let offset = |needle: &str| text.find(needle).expect("the line is there") as u64;
    let read: Vec<_> = history_ids(&sup, &sid, 0)
        .1
        .skipped
        .iter()
        .map(|s| s.at)
        .collect();
    assert_eq!(
        read,
        [offset("{\"k\":\"note\""), offset("not json")].map(LineAt::Offset)
    );
}

fn header_line(sup: &SupervisorLock, sid: &str) -> String {
    fs::read_to_string(transcript(sup, sid))
        .expect("transcript")
        .lines()
        .next()
        .expect("header")
        .to_owned()
}

#[test]
fn scan_removes_an_incomplete_session_directory() {
    let (_tmp, sup) = serve();
    let kept = create(&sup, None);
    let header_only = "s019a00000000aaaaaaaa";
    let empty = "s019a00000000bbbbbbbb";
    let locked = "s019a00000000cccccccc";
    let torn = "s019a00000000dddddddd";
    let first_line = header_line(&sup, &kept);
    for sid in [header_only, empty, locked, torn] {
        fs::create_dir(sup.state().sessions().join(sid)).expect("dir");
    }
    fs::write(
        dir(&sup, header_only).join(TRANSCRIPT),
        format!("{first_line}\n"),
    )
    .expect("header");
    fs::write(
        dir(&sup, torn).join(TRANSCRIPT),
        format!("{first_line}\n{{\"k\":\"user\""),
    )
    .expect("torn context");
    fs::create_dir(dir(&sup, empty).join("files")).expect("files dir");
    let _held = SessionLock::try_acquire(sup.state(), locked).expect("lock");

    let scan = sup.scan().expect("scan");
    let mut removed = scan.removed.clone();
    removed.sort();
    assert_eq!(removed, [header_only, empty, torn]);
    assert!(scan.unreadable.is_empty());
    assert!(!dir(&sup, torn).exists());
    assert_eq!(scan.locked, [locked]);
    assert!(!dir(&sup, header_only).exists());
    assert!(!dir(&sup, empty).exists());
    assert!(dir(&sup, locked).exists());
    let indexed: Vec<_> = scan.entries.iter().map(IndexEntry::session).collect();
    assert_eq!(indexed, [kept.as_str()]);
    assert_eq!(
        scan.entries[0].size,
        sup.state().session_size(&kept).expect("size")
    );
}

#[test]
fn a_misplaced_context_leaves_a_torn_tool_result_untouched() {
    for mode in [SupervisorMode::Serve, SupervisorMode::Stdio] {
        let (_tmp, sup) = supervisor(mode);
        let sid = create(&sup, Some("go"));
        let path = transcript(&sup, &sid);
        let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("open");
        worker.append_item(user(1, "go", vec![1])).expect("input");
        worker
            .append_item(assistant(1, &["a", "b"]))
            .expect("calls");
        drop(worker);
        let row = start_row(&sup, &sid);
        let text = fs::read_to_string(&path).expect("segment");
        let original: Vec<_> = text.lines().collect();
        let mut misplaced = original.clone();
        misplaced.swap(1, 2);
        let wrong_origin = original.join("\n").replacen("\"context\"", "\"client\"", 1);
        for invalid in [misplaced.join("\n"), wrong_origin] {
            let damaged = format!("{invalid}\n{{\"k\":\"tool_result\",\"call_id\":\"a\"");
            fs::write(&path, &damaged).expect("damage segment");
            let scan = sup.scan().expect("scan");
            assert!(scan.entries.is_empty());
            assert_eq!(scan.unreadable.len(), 1);
            assert_eq!(scan.unreadable[0].session, sid);
            assert!(
                sup.read_summary(&sid, Some(&row))
                    .expect("reread")
                    .is_none()
            );
            assert!(
                segment::load_active(&dir(&sup, &sid), &sid)
                    .expect("load")
                    .is_none()
            );
            assert_matches!(
                WorkerSession::open(sup.state(), &sid).map_err(|e| *e),
                Err(StoreErrorKind::Incomplete { .. })
            );
            assert!(sup.open_session(&sid, Some(&row)).is_err());
            assert_eq!(fs::read_to_string(&path).expect("unchanged"), damaged);
        }
    }
}

#[test]
fn scan_leaves_a_session_whose_first_lines_cannot_be_read_untouched() {
    for mode in [SupervisorMode::Serve, SupervisorMode::Stdio] {
        let (_tmp, sup) = supervisor(mode);
        let kept = create(&sup, None);
        let text = fs::read_to_string(transcript(&sup, &kept)).expect("transcript");
        let mut lines = text.lines();
        let header = lines.next().expect("header");
        let context = lines.next().expect("context item");
        let bad_header = "s019a00000000dddddddd";
        let bad_context = "s019a00000000eeeeeeee";
        let header_only = "s019a00000000aaaaaaaa";
        let empty = "s019a00000000bbbbbbbb";
        let written = [
            (bad_header, format!("not json\n{context}\n")),
            (bad_context, format!("{header}\nnot json\n")),
            (header_only, format!("{header}\n")),
        ];
        for (sid, text) in &written {
            fs::create_dir(sup.state().sessions().join(sid)).expect("dir");
            fs::write(dir(&sup, sid).join(TRANSCRIPT), text).expect("transcript");
        }
        fs::create_dir_all(dir(&sup, empty).join("files")).expect("files dir");

        let scan = sup.scan().expect("scan");
        let indexed: Vec<_> = scan.entries.iter().map(IndexEntry::session).collect();
        assert_eq!(indexed, [kept.as_str()], "{mode:?}");
        let mut unreadable: Vec<_> = scan.unreadable.iter().map(|u| u.session.as_str()).collect();
        unreadable.sort_unstable();
        assert_eq!(unreadable, [bad_header, bad_context], "{mode:?}");
        for left in &scan.unreadable {
            let path = transcript(&sup, &left.session);
            assert_eq!(left.file, path);
            assert_eq!(left.size, fs::metadata(&path).expect("transcript").len());
            let warning = left.to_string();
            assert!(
                warning.contains(&left.session)
                    && warning.contains(&path.display().to_string())
                    && warning.contains(&format!(" {} bytes", left.size)),
                "{warning}"
            );
        }
        for (sid, text) in &written[..2] {
            let path = dir(&sup, sid).join(TRANSCRIPT);
            assert_eq!(fs::read_to_string(&path).expect("kept"), *text, "{mode:?}");
            assert!(!dir(&sup, sid).join(LOCK).exists(), "{mode:?}");
        }
        let mut removed = scan.removed.clone();
        removed.sort();
        if mode == SupervisorMode::Serve {
            assert_eq!(removed, [header_only, empty]);
        } else {
            assert!(removed.is_empty());
            assert!(dir(&sup, header_only).exists() && dir(&sup, empty).exists());
        }
    }
}

#[test]
fn stdio_scan_leaves_an_incomplete_session_directory_untouched() {
    let (_tmp, sup) = supervisor(SupervisorMode::Stdio);
    let kept = create(&sup, None);
    let header_only = "s019a00000000aaaaaaaa";
    fs::create_dir(sup.state().sessions().join(header_only)).expect("dir");
    let path = dir(&sup, header_only).join(TRANSCRIPT);
    fs::write(&path, format!("{}\n", header_line(&sup, &kept))).expect("header");
    let before = fs::read(&path).expect("transcript");

    let scan = sup.scan().expect("scan");
    let indexed: Vec<_> = scan.entries.iter().map(IndexEntry::session).collect();
    assert_eq!(indexed, [kept.as_str()]);
    assert!(scan.removed.is_empty() && scan.locked.is_empty());
    assert_eq!(fs::read(&path).expect("transcript"), before);
    assert!(!dir(&sup, header_only).join(LOCK).exists());
}

#[test]
fn scan_indexes_a_session_whose_only_transcript_is_the_temp_file() {
    let (_tmp, sup) = supervisor(SupervisorMode::Stdio);
    let sid = create(&sup, Some("hi"));
    let d = dir(&sup, &sid);
    fs::rename(d.join(TRANSCRIPT), d.join(TRANSCRIPT_TMP)).expect("rotation crash");
    let scan = sup.scan().expect("scan");
    assert_eq!(scan.entries.len(), 1);
    let summary = &scan.entries[0].summary;
    assert_eq!(summary.session(), sid);
    assert_eq!(summary.pending()[0].q, 1);
    assert!(!d.join(TRANSCRIPT).exists());
}

#[test]
fn skipped_item_line_keeps_its_id_from_being_reused() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, None);
    let path = transcript(&sup, &sid);
    append_raw(
        &path,
        "{\"k\":\"assistant\",\"at\":\"2026-10-20T14:00:00.000Z\",\"id\":2}\n\
         {\"k\":\"user\",\"at\":\"2026-10-20T14:00:01.000Z\",\"id\":3}\n",
    );
    assert_eq!(sup.scan().expect("scan").entries[0].summary.last_item(), 3);
    let (mut worker, loaded) = WorkerSession::open(sup.state(), &sid).expect("worker");
    assert_eq!(loaded.skipped.len(), 2);
    let item = worker
        .append_item(user(1, "next", Vec::new()))
        .expect("user");
    assert_eq!(item.id(), 4);
}

fn evict_all(sup: &SupervisorLock, workers: &[&str]) -> (Eviction, Vec<Vec<String>>) {
    let entries = sup.scan().expect("scan").entries;
    let mut announced = Vec::new();
    let eviction = sup
        .evict(
            &entries,
            &HashMap::new(),
            0,
            |sid| Activity {
                worker: workers.contains(&sid),
                scheduled: false,
            },
            |sids| announced.push(sids.to_vec()),
        )
        .expect("eviction");
    (eviction, announced)
}

#[test]
fn eviction_removes_a_whole_root_tree() {
    let (_tmp, sup) = serve();
    let root = create(&sup, None);
    let child = child_of(&sup, &root, None);
    let mut new = new_session(None);
    new.parent = Some(child.clone());
    new.root = Some(root.clone());
    new.depth = 2;
    let grandchild = create_with(&sup, new);
    let (eviction, announced) = evict_all(&sup, &[]);
    assert_eq!(eviction.trees, [vec![grandchild, child, root]]);
    assert_eq!(announced, eviction.trees);
    assert_eq!(eviction.store_bytes, 0);
    assert!(!eviction.over_cap());
    assert!(
        fs::read_dir(sup.state().sessions())
            .expect("dir")
            .next()
            .is_none()
    );
}

#[test]
fn eviction_skips_a_session_whose_lock_is_held() {
    let (_tmp, sup) = serve();
    let held = create(&sup, None);
    let free = create(&sup, None);
    let (worker, _) = WorkerSession::open(sup.state(), &held).expect("another holder");
    let (eviction, _) = evict_all(&sup, &[]);
    assert_eq!(eviction.trees, [vec![free.clone()]]);
    assert!(eviction.over_cap());
    assert!(dir(&sup, &held).exists());
    assert!(!dir(&sup, &free).exists());
    assert_matches!(
        sup.delete_session(&held, &HashMap::new(), |_| {}).map_err(|e| *e),
        Err(StoreErrorKind::OwnedElsewhere { session }) if session == held
    );
    assert_matches!(
        sup.open_session(&held, None).map_err(|e| *e),
        Err(StoreErrorKind::OwnedElsewhere { .. })
    );
    assert!(sup.state().is_locked(&held).expect("probe"));
    drop(worker);
    assert!(!sup.state().is_locked(&held).expect("probe"));
    assert_eq!(
        sup.delete_session(&held, &HashMap::new(), |_| {})
            .expect("deleted"),
        std::slice::from_ref(&held)
    );
    assert!(!dir(&sup, &held).exists());
}

#[test]
fn delete_removes_descendants_created_after_the_index() {
    let (_tmp, sup) = serve();
    let parent = create(&sup, None);
    let other = create(&sup, None);
    let _index = sup.scan().expect("scan").entries;
    let child = child_of(&sup, &parent, None);
    let mut new = new_session(None);
    new.parent = Some(child.clone());
    new.root = Some(parent.clone());
    new.depth = 2;
    let grandchild = create_with(&sup, new);
    let mut announced = Vec::new();
    let removed = sup
        .delete_session(&parent, &HashMap::new(), |sids| announced = sids.to_vec())
        .expect("deleted");
    assert_eq!(removed, [grandchild, child, parent]);
    assert_eq!(announced, removed);
    let left: Vec<_> = fs::read_dir(sup.state().sessions())
        .expect("sessions dir")
        .map(|e| e.expect("entry").file_name().into_string().expect("utf-8"))
        .collect();
    assert_eq!(left, [other]);
    assert_matches!(
        sup.delete_session(&removed[2], &HashMap::new(), |_| {})
            .map_err(|e| *e),
        Err(StoreErrorKind::NotFound { .. })
    );
}

#[test]
fn scan_removes_a_leftover_deleting_directory() {
    let (_tmp, sup) = serve();
    let kept = create(&sup, None);
    let leftover = sup.state().sessions().join("s019a00000000aaaaaaaa.del");
    fs::create_dir_all(leftover.join(FILES)).expect("leftover dir");
    fs::write(
        leftover.join(TRANSCRIPT),
        format!("{}\n", header_line(&sup, &kept)),
    )
    .expect("transcript");
    let scan = sup.scan().expect("scan");
    assert!(!leftover.exists());
    let indexed: Vec<_> = scan.entries.iter().map(IndexEntry::session).collect();
    assert_eq!(indexed, [kept.as_str()]);
    assert!(scan.removed.is_empty());
}

#[test]
fn eviction_skips_a_tree_queued_into_after_the_index() {
    let (_tmp, sup) = serve();
    let root = create(&sup, None);
    let child = child_of(&sup, &root, None);
    let entries = sup.scan().expect("scan").entries;
    assert!(entries.iter().all(|e| e.summary.pending().is_empty()));
    sup.open_session(&child, None)
        .expect("supervisor opens")
        .queue_input(client("more"))
        .expect("queued");
    let eviction = sup
        .evict(
            &entries,
            &HashMap::new(),
            0,
            |_| Activity::default(),
            |_| {},
        )
        .expect("eviction");
    assert!(eviction.trees.is_empty());
    assert!(dir(&sup, &root).exists() && dir(&sup, &child).exists());
}

#[test]
fn eviction_removes_a_child_missing_from_the_index() {
    let (_tmp, sup) = serve();
    let root = create(&sup, None);
    std::thread::sleep(Duration::from_millis(2));
    let other = create(&sup, None);
    let entries = sup.scan().expect("scan").entries;
    let child = child_of(&sup, &root, Some("not in the index"));
    sup.open_session(&child, None)
        .expect("supervisor opens")
        .record_state(SupervisorState::Killed { wake: true })
        .expect("killed");
    assert!(sup.state().session_size(&child).expect("size") > 0);
    let remaining = sup.state().session_size(&other).expect("size");
    let eviction = sup
        .evict(
            &entries,
            &HashMap::new(),
            remaining,
            |_| Activity::default(),
            |_| {},
        )
        .expect("eviction");
    assert_eq!(eviction.trees, [vec![child.clone(), root.clone()]]);
    assert!(!dir(&sup, &child).exists());
    assert!(dir(&sup, &other).exists());
    assert_eq!(eviction.store_bytes, remaining);
    assert!(!eviction.over_cap());
}

#[test]
fn eviction_skips_a_tree_with_pending_input_or_a_worker() {
    let (_tmp, sup) = serve();
    let waiting = create(&sup, None);
    child_of(&sup, &waiting, Some("pending"));
    let running = create(&sup, None);
    let (mut worker, _) = WorkerSession::open(sup.state(), &running).expect("worker");
    worker
        .append_state(state(SessionState::Running, 1))
        .expect("running");
    drop(worker);
    let with_worker = create(&sup, None);
    let idle = create(&sup, None);
    let (eviction, _) = evict_all(&sup, &[&with_worker]);
    assert_eq!(eviction.trees, [vec![idle]]);
    assert!(eviction.over_cap());
    for sid in [&waiting, &running, &with_worker] {
        assert!(dir(&sup, sid).exists(), "{sid}");
    }
}

#[test]
fn eviction_removes_archives_first_and_stops_at_the_cap() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, None);
    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker");
    worker
        .append_item(user(1, &"y".repeat(4000), Vec::new()))
        .expect("item");
    worker
        .rewrite(compaction(1, 2, 2), Vec::new())
        .expect("rotation 1");
    worker
        .append_item(user(1, &"z".repeat(4000), Vec::new()))
        .expect("item");
    worker
        .rewrite(compaction(1, 4, 4), Vec::new())
        .expect("rotation 2");
    drop(worker);
    let d = dir(&sup, &sid);
    let first = fs::metadata(d.join("transcript.1.jsonl"))
        .expect("archive")
        .len();
    let entries = sup.scan().expect("scan").entries;
    let cap = entries[0].size - first;
    let eviction = sup
        .evict(
            &entries,
            &HashMap::new(),
            cap,
            |_| Activity::default(),
            |_| {},
        )
        .expect("eviction");
    assert_eq!(eviction.archives.len(), 1);
    assert_eq!(eviction.archives[0].segment, 1);
    assert_eq!(eviction.store_bytes, cap);
    assert!(eviction.trees.is_empty());
    assert!(!d.join("transcript.1.jsonl").exists());
    assert!(d.join("transcript.2.jsonl").exists());
}

/// A user item holding one image of `bytes` bytes, and its stored path.
fn image_input(worker: &mut WorkerSession, bytes: usize) -> (Item, String) {
    let item = worker
        .append_input(
            1,
            Origin::Client,
            vec![InputPart::Image {
                media_type: "image/png".into(),
                file: Attachment {
                    n: 1,
                    name: "image.png".into(),
                    data: vec![0; bytes],
                },
            }],
            None,
        )
        .expect("input");
    let Item::User(user) = &item else {
        unreachable!("an input is a user item");
    };
    let Some(StoredPart::Image { file, .. }) = user.content.first() else {
        unreachable!("the input holds an image");
    };
    let file = file.clone();
    (item, file)
}

/// A shell result whose output was spilled to `spill`, written with
/// `bytes` bytes.
fn spilled_result(worker: &mut WorkerSession, dir: &Path, spill: &str, bytes: usize) -> Item {
    fs::create_dir_all(dir.join("spill")).expect("spill dir");
    fs::write(dir.join(spill), vec![b'o'; bytes]).expect("spill file");
    worker
        .append_item(Item::ToolResult(ToolResultRecord {
            told: Told::default(),
            spill: Some(spill.into()),
            ..match tool_result(1, "c1") {
                Item::ToolResult(r) => r,
                _ => unreachable!("a tool result"),
            }
        }))
        .expect("result")
}

#[test]
fn evicting_an_archive_removes_the_files_only_it_referenced() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, None);
    let d = dir(&sup, &sid);
    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker");
    let (_, old_image) = image_input(&mut worker, 1000);
    spilled_result(&mut worker, &d, "spill/t1-s1-c1.txt", 2000);
    let (kept_input, kept_image) = image_input(&mut worker, 500);
    let kept_result = spilled_result(&mut worker, &d, "spill/t1-s2-c1.txt", 300);
    worker
        .rewrite(
            compaction(1, 2, 3),
            vec![
                tail_of(&sup, &sid, kept_input.id()),
                tail_of(&sup, &sid, kept_result.id()),
            ],
        )
        .expect("rotation");
    drop(worker);
    let archive = fs::metadata(d.join("transcript.1.jsonl"))
        .expect("archive")
        .len();
    let entries = sup.scan().expect("scan").entries;
    let cap = entries[0].size - 1;
    let eviction = sup
        .evict(
            &entries,
            &HashMap::new(),
            cap,
            |_| Activity::default(),
            |_| {},
        )
        .expect("eviction");
    assert_eq!(eviction.archives.len(), 1);
    assert_eq!(eviction.archives[0].bytes, archive + 1000 + 2000);
    assert_eq!(eviction.store_bytes, entries[0].size - archive - 3000);
    assert!(!d.join(&old_image).exists());
    assert!(!d.join("spill/t1-s1-c1.txt").exists());
    assert!(d.join(&kept_image).exists());
    assert!(d.join("spill/t1-s2-c1.txt").exists());
    assert_eq!(
        sup.state().session_size(&sid).expect("size"),
        eviction.store_bytes
    );
}

#[test]
fn second_session_lock_attempt_fails() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, None);
    let (_worker, _) = WorkerSession::open(sup.state(), &sid).expect("first holder");
    assert_matches!(
        WorkerSession::open(sup.state(), &sid).map_err(|e| *e),
        Err(StoreErrorKind::OwnedElsewhere { session }) if session == sid
    );
    assert_matches!(
        WorkerSession::open(sup.state(), "../escape").map_err(|e| *e),
        Err(StoreErrorKind::NotFound { .. })
    );
}

#[test]
fn stdio_cannot_share_the_state_directory_with_serve() {
    let (tmp, serve) = serve();
    let state = StateDir::new(tmp.path().join("state"));
    let err = SupervisorLock::acquire(state.clone(), SupervisorMode::Stdio)
        .expect_err("serve holds the lock");
    assert_matches!(
        &*err,
        StoreErrorKind::StateDirLocked {
            wanted: SupervisorMode::Stdio,
            ..
        }
    );
    let message = err.to_string();
    assert!(
        message.contains("supervisor.lock") && message.contains("serve"),
        "{message}"
    );
    drop(serve);

    let one = SupervisorLock::acquire(state.clone(), SupervisorMode::Stdio).expect("shared");
    let two = SupervisorLock::acquire(state.clone(), SupervisorMode::Stdio).expect("shared");
    assert_matches!(
        SupervisorLock::acquire(state.clone(), SupervisorMode::Serve).map_err(|e| *e),
        Err(StoreErrorKind::StateDirLocked {
            wanted: SupervisorMode::Serve,
            ..
        })
    );
    drop((one, two));
    SupervisorLock::acquire(state, SupervisorMode::Serve).expect("free again");
}

#[test]
fn attachment_names_cannot_leave_the_files_directory() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, None);
    for name in ["", "a/b", "nul\0"] {
        let mut session = sup.open_session(&sid, None).expect("supervisor opens");
        let input = ClientInput {
            origin: Origin::Client,
            parts: vec![InputPart::File {
                name: name.into(),
                media_type: "text/plain".into(),
                file: Attachment {
                    n: 1,
                    name: name.into(),
                    data: b"hi".to_vec(),
                },
            }],
            provider: None,
            model: None,
            effort: None,
        };
        assert_matches!(
            session.queue_input(input).map_err(|e| *e),
            Err(StoreErrorKind::BadFileName { .. })
        );
    }
    assert!(!dir(&sup, &sid).join(FILES).exists());
}

#[test]
fn store_errors_map_to_wire_codes() {
    let session = || "s0123456789ab".to_owned();
    for (error, code, reason) in [
        (
            StoreErrorKind::OwnedElsewhere { session: session() },
            ErrorCode::Conflict,
            Some(ErrorReason::OwnedElsewhere),
        ),
        (
            StoreErrorKind::NotFound { session: session() },
            ErrorCode::NotFound,
            None,
        ),
        (
            StoreErrorKind::Incomplete { session: session() },
            ErrorCode::NotFound,
            None,
        ),
        (
            StoreErrorKind::Ended { session: session() },
            ErrorCode::Conflict,
            Some(ErrorReason::Ended),
        ),
        (
            StoreErrorKind::BadFileName { name: "a/b".into() },
            ErrorCode::Invalid,
            None,
        ),
        (StoreErrorKind::Stopped, ErrorCode::Internal, None),
    ] {
        let message = error.to_string();
        assert_eq!(
            WireError::from(&StoreError::from(error)),
            WireError::new(code, reason, message)
        );
    }
}

#[test]
fn attachment_file_names_fit_one_path_component() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, None);
    let mut session = sup.open_session(&sid, None).expect("supervisor opens");
    let input = |name: String| ClientInput {
        origin: Origin::Client,
        parts: vec![InputPart::Image {
            media_type: "image/png".into(),
            file: Attachment {
                n: 1,
                name,
                data: b"png".to_vec(),
            },
        }],
        provider: None,
        model: None,
        effort: None,
    };
    let at = session
        .queue_input(input("a".repeat(300)))
        .expect("a long name is cut");
    assert_eq!(at.q, 1);
    let written = format!("q1-1-{}", "a".repeat(250));
    assert_eq!(written.len(), 255);
    assert!(dir(&sup, &sid).join(FILES).join(&written).exists());
    let lines = lines(&transcript(&sup, &sid));
    assert_eq!(
        lines.last().expect("queued record")["content"][0]["file"],
        format!("files/{written}")
    );

    session
        .queue_input(input("\u{e9}".repeat(200)))
        .expect("a long name is cut at a character boundary");
    let written = format!("q2-1-{}", "\u{e9}".repeat(125));
    assert_eq!(written.len(), 255);
    assert!(dir(&sup, &sid).join(FILES).join(written).exists());
}

#[test]
fn spill_caps_follow_the_store_cap() {
    let caps = |cap| {
        let c = SpillCaps::new(cap);
        (c.per_session, c.per_file)
    };
    assert_eq!(caps(8 << 20), (2 << 20, 2 << 20));
    assert_eq!(caps(32 << 20), (8 << 20, 8 << 20));
    assert_eq!(caps(128 << 20), (16 << 20, 8 << 20));
    assert_eq!(caps(3), (0, 0));
}

#[test]
fn store_cap_is_configured_or_derived_from_free_space() {
    let (_tmp, sup) = serve();
    let configured = store_cap(sup.state(), Some(5)).expect("statfs");
    assert_eq!(configured.max_store_bytes, 5);
    let derived = store_cap(sup.state(), None).expect("statvfs");
    assert!(derived.max_store_bytes <= 32 << 20);
    if derived.tmpfs {
        assert!(derived.max_store_bytes <= 8 << 20);
    }
    assert_eq!(derived.tmpfs, configured.tmpfs);
}

#[test]
fn times_are_rfc3339_utc_with_milliseconds() {
    let at = |ms: u64| rfc3339(UNIX_EPOCH + Duration::from_millis(ms));
    assert_eq!(at(0), "1970-01-01T00:00:00.000Z");
    assert_eq!(at(1_700_000_000_123), "2023-11-14T22:13:20.123Z");
    assert_eq!(at(1_709_164_800_000), "2024-02-29T00:00:00.000Z");
    assert_eq!(at(1_798_761_599_999), "2026-12-31T23:59:59.999Z");
    assert_eq!(now().len(), 24);
}

#[test]
fn session_ids_sort_by_creation() {
    let a = new_session_id().expect("id");
    std::thread::sleep(Duration::from_millis(2));
    let b = new_session_id().expect("id");
    assert!(is_session_id(&a) && is_session_id(&b), "{a} {b}");
    assert!(a < b);
    for bad in [
        "",
        "s0192f3a1b2c3d4e5f6a",
        "x0192f3a1b2c3d4e5f6a7",
        "s0192F3A1B2C3D4E5F6A7",
        "s/../../etc/passwd00",
    ] {
        assert!(!is_session_id(bad), "{bad}");
    }
}

#[test]
fn descendants_and_single_session_reads_come_from_disk() {
    let (_tmp, sup) = serve();
    let root = create(&sup, None);
    let child = child_of(&sup, &root, None);
    let grandchild = {
        let mut new = new_session(None);
        new.parent = Some(child.clone());
        new.root = Some(root.clone());
        new.depth = 2;
        create_with(&sup, new)
    };
    let other = create(&sup, None);
    assert_eq!(
        sup.descendants(&root, &HashMap::new())
            .expect("descendants"),
        [grandchild.clone(), child.clone()]
    );
    assert_eq!(
        sup.descendants(&child, &HashMap::new())
            .expect("descendants"),
        [grandchild]
    );
    assert!(
        sup.descendants(&other, &HashMap::new())
            .expect("descendants")
            .is_empty()
    );

    let fold = sup
        .read_summary(&root, None)
        .expect("readable")
        .expect("complete");
    assert_eq!(fold.summary.session(), root);
    assert!(fold.skipped.is_empty());
    let mut session = sup.open_session(&root, None).expect("supervisor opens");
    session
        .queue_input(ClientInput {
            provider: Some(NewProvider::Profile("other".into())),
            ..client("switch")
        })
        .expect("queued");
    drop(session);
    let summary = sup
        .read_summary(&root, None)
        .expect("readable")
        .expect("complete")
        .summary;
    assert_eq!(
        summary.pending()[0].provider,
        Some(ProviderRef::Profile("other".into()))
    );
}

/// The largest `limit_bytes` the default `max_frame_bytes` allows.
fn most_limit_bytes() -> u64 {
    crate::history::item_limit(crate::config::Limits::default().max_frame_bytes)
}

/// A tool result of a few KiB, its text full of characters JSON escapes.
fn bulky_result(turn: u64, call_id: &str) -> Item {
    let mut item = tool_result(turn, call_id);
    if let Item::ToolResult(result) = &mut item {
        result.content = vec![StoredPart::Text {
            text: format!("line \"{turn}\" \u{e9}\\\n").repeat(150),
        }];
    }
    item
}

/// Appends turns `turns`: a user item, an assistant item with a call, its
/// tool result and a turn end each. Returns the items as stored.
fn write_turns(worker: &mut WorkerSession, turns: std::ops::Range<u64>) -> Vec<Item> {
    let mut items = Vec::new();
    for turn in turns {
        let call = format!("call-{turn}");
        let text = format!("turn {turn}: \"go\"");
        for item in [
            user(turn, &text, Vec::new()),
            assistant(turn, &[&call]),
            bulky_result(turn, &call),
        ] {
            items.push(worker.append_item(item).expect("item"));
        }
        worker
            .append_state(state(SessionState::Completed, turn))
            .expect("turn end");
    }
    items
}

/// A session of `turns` turns per segment and one rewrite per entry of
/// `tails`, each keeping that many of the segment's last items.
fn segmented(sup: &SupervisorLock, turns: u64, tails: &[usize]) -> String {
    let sid = create(sup, None);
    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker");
    let mut next = 1;
    let mut items = write_turns(&mut worker, next..next + turns);
    next += turns;
    for &tail in tails {
        let kept = items[items.len() - tail..]
            .iter()
            .map(|item| tail_of(sup, &sid, item.id()))
            .collect();
        let to = items[items.len() - tail - 1].id();
        worker
            .rewrite(compaction(next - 1, 2, to), kept)
            .expect("rewrite");
        items = write_turns(&mut worker, next..next + turns);
        next += turns;
    }
    sid
}

/// Takes items while their stored JSON fits in `limit` bytes, the first
/// one always.
fn paging(limit: u64) -> impl FnMut(&mut (Vec<u64>, u64), Item) -> bool + Copy {
    move |(ids, bytes): &mut (Vec<u64>, u64), item: Item| {
        let id = item.id();
        let len = serde_json::to_vec(&Record::from(item))
            .expect("encodes")
            .len() as u64;
        if !ids.is_empty() && *bytes + 1 + len > limit {
            return false;
        }
        *bytes += len + 1;
        ids.push(id);
        true
    }
}

/// Reads every page of the session, for every `after` from 0 to one past
/// its last item and four page sizes, by the page read and by the full
/// scan, and checks they agree. A read of an `after` in `unseen` that did
/// not fall back to the scan is not checked: the search can step over two
/// lines out of order there without reading them. Returns how many reads
/// fell back to the scan.
fn compare_reads(sup: &SupervisorLock, sid: &str, unseen: std::ops::Range<u64>) -> usize {
    let mut first_len = 0;
    let ((), full) = segment::scan_history(sup.state(), sid, 1, (), |(), item| {
        first_len = serde_json::to_vec(&Record::from(item))
            .expect("encodes")
            .len() as u64;
        false
    })
    .expect("full scan");
    let mut fell_back = 0;
    for after in 0..=full.last_item + 1 {
        for limit in [1, first_len, 262_144, most_limit_bytes()] {
            let case = format!("{sid}: after {after}, limit {limit}");
            let ((read, _), info) =
                read_history(sup.state(), sid, after, || (Vec::new(), 0), paging(limit))
                    .expect("page read");
            let ((scanned, _), expected) =
                segment::scan_history(sup.state(), sid, after, (Vec::new(), 0), paging(limit))
                    .expect("full scan");
            fell_back += usize::from(info.unordered.is_some());
            if info.unordered.is_none() && unseen.contains(&after) {
                assert!(read.iter().all(|&id| id > after), "{case}");
                continue;
            }
            assert_eq!(read, scanned, "{case}");
            assert_eq!(
                (info.more, info.first_item, info.last_item),
                (expected.more, expected.first_item, expected.last_item),
                "{case}"
            );
        }
    }
    fell_back
}

/// Rewrites a segment file line by line.
fn edit_lines(path: &Path, edit: impl FnOnce(&mut Vec<String>)) {
    let text = fs::read_to_string(path).expect("segment");
    let mut lines: Vec<String> = text.lines().map(str::to_owned).collect();
    edit(&mut lines);
    let mut text = lines.join("\n");
    text.push('\n');
    fs::write(path, text).expect("segment written");
}

/// The indexes of the item lines after a segment's first `skip` lines.
fn item_lines(lines: &[String], skip: usize) -> Vec<usize> {
    lines
        .iter()
        .enumerate()
        .skip(skip)
        .filter(|(_, line)| {
            ["user", "assistant", "tool_result", "compaction"]
                .iter()
                .any(|kind| line.starts_with(&format!("{{\"k\":\"{kind}\"")))
        })
        .map(|(i, _)| i)
        .collect()
}

/// The middle item line after a segment's first `skip` lines.
fn middle_item(lines: &[String], skip: usize) -> usize {
    let items = item_lines(lines, skip);
    items[items.len() / 2]
}

/// An item line keeping the `k`, `at` and `id` of `line`, whose record no
/// longer parses.
fn broken_record(line: &str) -> String {
    let value: Value = serde_json::from_str(line).expect("JSON line");
    format!(
        "{{\"k\":{},\"at\":{},\"id\":{},\"turn\":\"late\"}}",
        value["k"], value["at"], value["id"]
    )
}

/// What the page read of `after` 0 with the largest limit reports.
fn whole_read(sup: &SupervisorLock, sid: &str) -> HistoryInfo {
    read_history(
        sup.state(),
        sid,
        0,
        || (Vec::new(), 0),
        paging(most_limit_bytes()),
    )
    .expect("page read")
    .1
}

#[test]
fn the_prefix_places_lines_this_build_writes() {
    let line = |record: &Record| serde_json::to_vec(record).expect("encodes");
    let Item::User(user) = user(3, "hi", Vec::new()).stamped(42, now()) else {
        unreachable!("a user item");
    };
    assert_eq!(
        Prefix::read(&line(&Record::User(user))),
        Prefix::Item(record::Kind::User, 42)
    );
    let Item::ToolResult(result) = tool_result(3, "c").stamped(43, now()) else {
        unreachable!("a tool result");
    };
    assert_eq!(
        Prefix::read(&line(&Record::ToolResult(result))),
        Prefix::Item(record::Kind::ToolResult, 43)
    );
    assert_eq!(
        Prefix::read(&line(&Record::State(state(SessionState::Completed, 1)))),
        Prefix::Other
    );
    for unknown in [
        &br#"{"k":"user","at":"x","id":007,"turn":1}"#[..],
        br#"{"k":"user","at":"x","id":18446744073709551616}"#,
        br#"{"k":"user","at":"x\"y","id":1}"#,
        br#"{"k":"user","at":"x","id":1 }"#,
        br#"{"at":"x","k":"user","id":1}"#,
        br#"{"k":"note","at":"x"}"#,
        b"not json",
    ] {
        assert_eq!(
            Prefix::read(unknown),
            Prefix::Unknown,
            "{}",
            String::from_utf8_lossy(unknown)
        );
    }
    assert_eq!(
        Prefix::read(br#"{"k":"compaction","at":"x","id":0}"#),
        Prefix::Item(record::Kind::Compaction, 0)
    );
}

#[test]
fn page_reads_match_the_full_scan_across_segments_and_rewrites() {
    let (_tmp, sup) = serve();
    for (turns, tails) in [(20, &[][..]), (6, &[1, 3][..]), (6, &[0, 1, 3][..])] {
        let sid = segmented(&sup, turns, tails);
        let archives = segment::archives(&dir(&sup, &sid)).expect("archives");
        assert_eq!(archives.len(), tails.len());
        assert_eq!(compare_reads(&sup, &sid, 0..0), 0, "tails {tails:?}");
        assert!(whole_read(&sup, &sid).skipped.is_empty());
    }
}

#[test]
fn page_reads_match_the_full_scan_after_eviction_and_damage() {
    let (_tmp, sup) = serve();
    let variant = |edit: &dyn Fn(&Path)| {
        let sid = segmented(&sup, 6, &[0, 1, 3]);
        edit(&dir(&sup, &sid));
        sid
    };
    let lowest = variant(&|d| fs::remove_file(d.join("transcript.1.jsonl")).expect("evicted"));
    let two_lowest = variant(&|d| {
        for n in [1, 2] {
            fs::remove_file(d.join(format!("transcript.{n}.jsonl"))).expect("evicted");
        }
    });
    let torn_tail = variant(&|d| {
        append_raw(
            &d.join(TRANSCRIPT),
            r#"{"k":"user","at":"2026-10-22T00:00:00.000Z","id":9999,"turn":30"#,
        );
    });
    for sid in [&lowest, &two_lowest, &torn_tail] {
        assert_eq!(compare_reads(&sup, sid, 0..0), 0, "{sid}");
        assert!(whole_read(&sup, sid).skipped.is_empty());
    }
    assert_eq!(whole_read(&sup, &lowest).first_item, 20);

    let cut_short = variant(&|d| {
        edit_lines(&d.join("transcript.2.jsonl"), |lines| {
            let at = middle_item(lines, 3);
            let line = &mut lines[at];
            let half = line.floor_char_boundary(line.len() / 2);
            line.truncate(half);
        });
    });
    let garbage = variant(&|d| {
        edit_lines(&d.join(TRANSCRIPT), |lines| {
            let at = middle_item(lines, 3);
            lines.insert(at, "garbage".to_owned());
        });
    });
    let unparsed = variant(&|d| {
        edit_lines(&d.join("transcript.2.jsonl"), |lines| {
            let last = *item_lines(lines, 3).last().expect("items");
            lines[last] = broken_record(&lines[last]);
        });
        edit_lines(&d.join("transcript.3.jsonl"), |lines| {
            let at = middle_item(lines, 3);
            lines[at] = broken_record(&lines[at]);
        });
    });
    for sid in [&cut_short, &garbage, &unparsed] {
        assert_eq!(compare_reads(&sup, sid, 0..0), 0, "{sid}");
        let skipped = whole_read(&sup, sid).skipped;
        assert!(!skipped.is_empty(), "{sid}");
        assert!(
            skipped
                .iter()
                .all(|line| matches!(line.at, LineAt::Offset(_))),
            "{skipped:?}"
        );
    }
}

#[test]
fn swapped_item_lines_fall_back_to_the_full_scan() {
    let (_tmp, sup) = serve();
    let sid = segmented(&sup, 6, &[0, 1, 3]);
    let active = transcript(&sup, &sid);
    let mut swapped = 0..0;
    edit_lines(&active, |lines| {
        let items = item_lines(lines, 3);
        let (a, b) = (items[items.len() / 2], items[items.len() / 2 + 1]);
        let id = |line: &str| {
            serde_json::from_str::<Value>(line).expect("JSON line")["id"]
                .as_u64()
                .expect("item id")
        };
        // The search for `after` ends at the line of `after + 1` without
        // reading the lines before it.
        swapped = id(&lines[a]) - 1..id(&lines[b]);
        lines.swap(a, b);
    });
    let unordered = whole_read(&sup, &sid)
        .unordered
        .expect("the read falls back");
    assert_eq!(unordered.session, sid);
    assert_eq!(unordered.file, active);
    let message = unordered.to_string();
    assert!(message.contains(&sid) && message.contains(&format!("byte {}", unordered.at)));
    assert!(compare_reads(&sup, &sid, swapped) > 0);
}

const BLOCK: u64 = 4096;

/// The offset of a line in a segment and its length without the newline.
type Extent = (u64, u64);

/// Every complete line of a segment, with its item id when it is an item
/// line.
fn segment_lines(bytes: &[u8]) -> Vec<(Extent, Option<u64>)> {
    let mut lines = Vec::new();
    let mut offset = 0;
    for line in bytes.split_inclusive(|&b| b == b'\n') {
        if line.last() != Some(&b'\n') {
            break;
        }
        let len = line.len() as u64 - 1;
        let id = match Prefix::read(line) {
            Prefix::Item(_, id) => Some(id),
            _ => None,
        };
        lines.push(((offset, len), id));
        offset += len + 1;
    }
    lines
}

/// The most bytes a page read of a session whose only segment is `bytes`
/// may read for a page of `ids` that refused `refused`: the blocks of lines
/// 1 and 2 and of every line from the page's first item through the
/// refused item, or through the readable end when none is refused, each
/// block once; the blocks of every line longer than 16 KiB between the
/// body's start and the last item line; twice the bytes from the start of
/// the last item line to the end of the file; plus 160 KiB.
fn page_bound(bytes: &[u8], ids: &[u64], refused: Option<u64>) -> u64 {
    let size = bytes.len() as u64;
    let lines = segment_lines(bytes);
    let blocks =
        |&((offset, len), _): &(Extent, Option<u64>)| offset / BLOCK..=(offset + len) / BLOCK;
    let block_bytes = |block: u64| (size - block * BLOCK).min(BLOCK);
    let line_of = |id: u64| {
        lines
            .iter()
            .position(|&(_, item)| item == Some(id))
            .expect("an item line")
    };
    let mut held: BTreeSet<u64> = lines.iter().take(2).flat_map(blocks).collect();
    if let Some(&first) = ids.first() {
        let through = refused.map_or(lines.len() - 1, line_of);
        held.extend(lines[line_of(first)..=through].iter().flat_map(blocks));
    }
    let last = lines
        .iter()
        .rposition(|&(_, item)| item.is_some())
        .expect("an item line");
    let searched: u64 = lines[2..last]
        .iter()
        .filter(|((_, len), _)| *len > 16 << 10)
        .flat_map(blocks)
        .map(block_bytes)
        .sum();
    let tail = 2 * (size - lines[last].0.0);
    held.into_iter().map(block_bytes).sum::<u64>() + searched + tail + (160 << 10)
}

#[test]
fn a_page_reads_whole_blocks_and_little_besides_its_own_lines() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, None);
    let path = transcript(&sup, &sid);
    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker");
    let mut next = history_ids(&sup, &sid, 0).1.last_item + 1;
    let mut n = 0u64;
    while fs::metadata(&path).expect("segment").len() < 8 << 20 {
        let length = 200 + n * 2_347 % 4_301;
        let empty = Record::from(user(1, "", Vec::new()).stamped(next, now()));
        let overhead = serde_json::to_vec(&empty).expect("encodes").len() as u64;
        let text = "x".repeat(usize::try_from(length - overhead).expect("small"));
        next = worker
            .append_item(user(1, &text, Vec::new()))
            .expect("item")
            .id()
            + 1;
        n += 1;
    }
    worker
        .append_state(state(SessionState::Completed, 1))
        .expect("turn end");
    drop(worker);

    let bytes = fs::read(&path).expect("segment");
    let size = bytes.len() as u64;
    let last = next - 1;
    for after in [0, last / 2, last - 40, last] {
        segment::reads::start();
        let ((ids, _), info) = read_history(
            sup.state(),
            &sid,
            after,
            || (Vec::new(), 0),
            paging(262_144),
        )
        .expect("page read");
        let reads = segment::reads::take();
        let ((scanned, _), _) =
            segment::scan_history(sup.state(), &sid, after, (Vec::new(), 0), paging(262_144))
                .expect("full scan");
        assert_eq!(ids, scanned, "after {after}");
        assert!(info.unordered.is_none());
        let refused = info.more.then(|| ids.last().copied().unwrap_or(after) + 1);
        let bound = page_bound(&bytes, &ids, refused);
        let read: u64 = reads.iter().map(|&(_, len)| len as u64).sum();
        assert!(
            read <= bound,
            "after {after}: {read} bytes read in {} reads, bound {bound}",
            reads.len()
        );
        for &(at, len) in &reads {
            let end = at + len as u64;
            assert!(
                at.is_multiple_of(BLOCK)
                    && end - at <= 16 << 10
                    && (end.is_multiple_of(BLOCK) || end == size),
                "after {after}: {len} bytes at {at}"
            );
        }
    }
}

/// Reads the page of each `after` from the single segment of `sid` at the
/// largest page size, checks it against the full scan, and bounds the
/// bytes it read with [`page_bound`]. Returns the ids of each page.
fn assert_bounded_pages(sup: &SupervisorLock, sid: &str, afters: &[u64]) -> Vec<Vec<u64>> {
    let bytes = fs::read(transcript(sup, sid)).expect("segment");
    let mut pages = Vec::new();
    for &after in afters {
        segment::reads::start();
        let ((ids, _), info) = read_history(
            sup.state(),
            sid,
            after,
            || (Vec::new(), 0),
            paging(most_limit_bytes()),
        )
        .expect("page read");
        let reads = segment::reads::take();
        let ((scanned, _), expected) = segment::scan_history(
            sup.state(),
            sid,
            after,
            (Vec::new(), 0),
            paging(most_limit_bytes()),
        )
        .expect("full scan");
        assert_eq!(ids, scanned, "after {after}");
        assert_eq!(
            (info.more, info.first_item, info.last_item),
            (expected.more, expected.first_item, expected.last_item),
            "after {after}"
        );
        assert!(info.unordered.is_none());
        let refused = info.more.then(|| ids.last().copied().unwrap_or(after) + 1);
        let bound = page_bound(&bytes, &ids, refused);
        let read: u64 = reads.iter().map(|&(_, len)| len as u64).sum();
        assert!(
            read <= bound,
            "after {after}: {read} bytes read in {} reads, bound {bound}",
            reads.len()
        );
        pages.push(ids);
    }
    pages
}

/// [`assert_bounded_pages`] on a session whose item `long` is at least 4
/// MiB; each page holds `long` exactly when it starts before it.
fn assert_long_line_pages(sup: &SupervisorLock, sid: &str, long: u64, afters: &[u64]) {
    let bytes = fs::read(transcript(sup, sid)).expect("segment");
    let (extent, _) = segment_lines(&bytes)
        .into_iter()
        .find(|&(_, id)| id == Some(long))
        .expect("the long item line");
    assert!(extent.1 >= 4 << 20);
    for (after, ids) in afters.iter().zip(assert_bounded_pages(sup, sid, afters)) {
        assert_eq!(ids.contains(&long), *after < long, "after {after}");
    }
}

#[test]
fn a_page_holding_a_long_item_line_matches_the_full_scan() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, None);
    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker");
    write_turns(&mut worker, 1..4);
    let long = worker
        .append_item(user(4, &"x".repeat(4 << 20), Vec::new()))
        .expect("long item")
        .id();
    write_turns(&mut worker, 5..8);
    drop(worker);
    assert_long_line_pages(&sup, &sid, long, &[0, long - 1, long, long + 1]);

    let sid = create(&sup, None);
    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker");
    write_turns(&mut worker, 1..4);
    let long = worker
        .append_item(user(4, &"x".repeat(4 << 20), Vec::new()))
        .expect("long item")
        .id();
    worker
        .append_state(state(SessionState::Completed, 4))
        .expect("turn end");
    drop(worker);
    assert_long_line_pages(&sup, &sid, long, &[0, long - 1]);
}

#[test]
fn a_page_reads_past_a_long_queued_record_within_its_bound() {
    let (_tmp, sup) = serve();
    let long_input = || queued_text(Origin::Client, &"x".repeat(1 << 20));

    let sid = create(&sup, None);
    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker");
    let last = write_turns(&mut worker, 1..4).last().expect("items").id();
    worker.queue_input(long_input()).expect("queued");
    drop(worker);
    let bytes = fs::read(transcript(&sup, &sid)).expect("segment");
    let ((_, len), id) = *segment_lines(&bytes).last().expect("lines");
    assert!(
        id.is_none() && len >= 1 << 20,
        "the segment ends with the record"
    );
    let pages = assert_bounded_pages(&sup, &sid, &[0, last - 1, last]);
    assert_eq!(pages[1], [last]);
    assert!(pages[2].is_empty());

    let sid = create(&sup, None);
    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker");
    let before = write_turns(&mut worker, 1..4).last().expect("items").id();
    worker.queue_input(long_input()).expect("queued");
    let last = write_turns(&mut worker, 4..7).last().expect("items").id();
    drop(worker);
    let pages = assert_bounded_pages(&sup, &sid, &[0, before - 1, before, last - 1]);
    assert!(pages[1].starts_with(&[before, before + 1]));
    assert_eq!(pages[2].first(), Some(&(before + 1)));
    assert_eq!(pages[3], [last]);
}

// An unoptimized build needs a larger stack, so this test exists only in release builds.
#[cfg(not(debug_assertions))]
#[test]
fn a_reader_on_the_smallest_stack_serves_items_nested_as_deep_as_serde_json_reads() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, None);
    let nested = |depth: usize| format!("{}{{}}{}", "{\"a\":".repeat(depth), "}".repeat(depth));
    let args = (1..1024)
        .map(nested)
        .take_while(|args| serde_json::from_str::<Value>(args).is_ok())
        .last()
        .expect("nested objects read");
    let deep = |depth: usize| {
        let Item::Assistant(mut record) = assistant(1, &[]) else {
            unreachable!("an assistant item");
        };
        record.parts = vec![NeutralPart::ToolCall {
            call_id: "deep".into(),
            name: "shell".into(),
            args: args.clone(),
        }];
        let mut native = json!([]);
        for _ in 1..depth {
            native = Value::Array(vec![native]);
        }
        record.native.json = native;
        Item::Assistant(record).stamped(2, now())
    };
    let readable = |item: &Item| {
        Record::parse(&serde_json::to_vec(&Record::from(item.clone())).expect("encodes")).is_some()
    };
    let item = (1..1024)
        .map(deep)
        .take_while(readable)
        .last()
        .expect("nested native reads");
    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker");
    worker.append_item(item).expect("deep item");
    drop(worker);
    let state = sup.state().clone();
    let stack = usize::try_from(crate::config::MIN_THREAD_STACK_BYTES).expect("small");
    let reader = std::thread::Builder::new()
        .stack_size(stack)
        .spawn(move || {
            let request = crate::history::PageRequest {
                sid: &sid,
                request_id: "h1",
                after: 1,
                limit_bytes: 262_144,
            };
            crate::history::page(&state, &request, 8 << 20)
                .map(|(frame, _)| frame.as_str().to_owned())
        })
        .expect("reader starts");
    let frame = reader
        .join()
        .expect("the reader returns")
        .expect("the page reads");
    assert!(frame.contains("\"id\":2,"), "{frame}");
    assert!(frame.contains(&format!("\"args\":{args}")));
}

/// A turn-end `state` record of turn `turn`.
fn turn_end(
    turn: u64,
    ended: SessionState,
    status: TurnStatus,
    reason: Option<Reason>,
) -> StateRecord {
    StateRecord {
        status: Some(status),
        reason,
        ..state(ended, turn)
    }
}

/// An assistant item of turn `turn` with one text part.
fn answer(turn: u64, text: &str) -> Item {
    let Item::Assistant(mut record) = assistant(turn, &[]) else {
        unreachable!("an assistant item");
    };
    record.parts = vec![NeutralPart::Text { text: text.into() }];
    record.stop = Stop::End;
    Item::Assistant(record)
}

/// The row the start scan builds from the session's files as they are.
fn start_row(sup: &SupervisorLock, sid: &str) -> Summary {
    sup.read_summary(sid, None)
        .expect("readable")
        .expect("complete")
        .summary
}

/// `row` read on from its fold position: it must equal the start scan's
/// row of the same files. Returns the lines the read skipped.
fn read_on(sup: &SupervisorLock, sid: &str, row: &mut Summary) -> Vec<SkippedLine> {
    let fold = sup
        .read_summary(sid, Some(row))
        .expect("readable")
        .expect("complete");
    assert_eq!(fold.summary, start_row(sup, sid));
    *row = fold.summary;
    fold.skipped
}

/// Turn 1 of a session whose `queued` record 1 holds its input: a tool
/// call, a line that is not JSON, a clear, a title, two inputs queued
/// meanwhile and the turn end. Returns the worker's summary.
fn first_turn(sup: &SupervisorLock, sid: &str) -> Summary {
    let path = transcript(sup, sid);
    let (mut worker, _) = WorkerSession::open(sup.state(), sid).expect("worker");
    worker
        .append_state(state(SessionState::Running, 1))
        .expect("running");
    worker.append_item(user(1, "first", vec![1])).expect("user");
    worker
        .append_item(assistant(1, &["call_a"]))
        .expect("assistant");
    let result = worker
        .append_item(tool_result(1, "call_a"))
        .expect("result");
    append_raw(&path, "not json\n");
    worker
        .append_clear(result.id(), vec![result.id()])
        .expect("clear");
    worker
        .append_meta(Meta {
            at: String::new(),
            title: Some("Build fix".into()),
            compaction: None,
        })
        .expect("meta");
    worker
        .queue_input(queued_text(Origin::Client, "later"))
        .expect("queued");
    let mut input = queued_text(Origin::Wake, "[subagent s1 finished: completed]");
    input.wake = Some(("s019a0000000000000001".into(), 2));
    worker.queue_input(input).expect("wake-up");
    worker
        .append_state(turn_end(
            1,
            SessionState::Completed,
            TurnStatus::Completed,
            None,
        ))
        .expect("turn end");
    worker.summary().clone()
}

#[test]
fn a_row_read_on_from_its_fold_position_equals_the_start_scan() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, Some("first"));
    let path = transcript(&sup, &sid);
    let mut row = start_row(&sup, &sid);
    assert_eq!(
        row.fold_at().offset,
        fs::metadata(&path).expect("transcript").len()
    );

    let written = first_turn(&sup, &sid);
    let skipped = read_on(&sup, &sid, &mut row);
    assert_eq!(skipped.len(), 1);
    assert_eq!(row.pending().len(), 2);
    assert_eq!(row.title(), Some("Build fix"));
    let mut stale = written;
    assert_eq!(read_on(&sup, &sid, &mut stale).len(), 1);
    assert_eq!(
        sup.read_summary(&sid, Some(&row))
            .expect("readable")
            .expect("complete")
            .skipped,
        [],
        "a read on from the end skips nothing"
    );

    let before = row.clone();
    let mut session = sup
        .open_session(&sid, Some(&row))
        .expect("supervisor opens");
    session.queue_input(client("second")).expect("queued");
    session.update(None, Some(false)).expect("session.update");
    let written = session.summary().clone();
    drop(session);
    assert_eq!(written, start_row(&sup, &sid));
    let mut stale = before;
    read_on(&sup, &sid, &mut stale);
    read_on(&sup, &sid, &mut row);
    assert_eq!(row.pending().len(), 3);

    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker");
    worker
        .append_state(state(SessionState::Running, 2))
        .expect("running");
    let kept = worker
        .append_item(user(2, "later second", vec![2, 3, 4]))
        .expect("user");
    worker
        .rewrite(compaction(2, 2, 4), vec![tail_of(&sup, &sid, kept.id())])
        .expect("rewrite");
    worker.append_item(answer(2, "done")).expect("answer");
    worker
        .append_state(turn_end(
            2,
            SessionState::Completed,
            TurnStatus::Completed,
            None,
        ))
        .expect("turn end");
    assert_eq!(worker.summary(), &start_row(&sup, &sid));
    drop(worker);
    read_on(&sup, &sid, &mut row);
    assert_eq!(row.header().segment, 2);
    assert!(row.pending().is_empty());

    append_raw(&path, r#"{"k":"meta","at":"2026-10-22T10:00:00.000Z","ti"#);
    read_on(&sup, &sid, &mut row);
    let mut session = sup
        .open_session(&sid, Some(&row))
        .expect("supervisor opens");
    session
        .update(Some("Cut".into()), None)
        .expect("session.update");
    assert_eq!(session.summary(), &start_row(&sup, &sid));
    drop(session);
    read_on(&sup, &sid, &mut row);
    assert_eq!(row.title(), Some("Cut"));

    append_raw(&path, "not json either\n");
    read_on(&sup, &sid, &mut row);
    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker");
    worker
        .queue_input(queued_text(Origin::Client, "third"))
        .expect("queued");
    assert_eq!(worker.summary(), &start_row(&sup, &sid));
    drop(worker);
    assert_eq!(read_on(&sup, &sid, &mut row), []);
    assert_eq!(
        row.fold_at().offset,
        fs::metadata(&path).expect("transcript").len()
    );
}

/// What a full read of a session's active segment says about its turns.
#[derive(Default)]
struct FullTurns {
    /// Turn ends in file order.
    ends: Vec<TurnEnd>,
    /// The lowest `turn` of any `state` record.
    first: Option<u64>,
    /// The highest `turn` of any `state` record.
    last: Option<u64>,
    /// Per turn, the text of its last assistant item that has some.
    texts: HashMap<u64, String>,
}

impl FullTurns {
    fn read(sup: &SupervisorLock, sid: &str) -> Self {
        let mut full = Self::default();
        let mut compact = HashSet::new();
        let text = fs::read(transcript(sup, sid)).expect("transcript");
        for line in text.split_inclusive(|&b| b == b'\n') {
            let Some(line) = line.strip_suffix(b"\n") else {
                break;
            };
            match Record::parse(line) {
                Some(Record::State(record)) => {
                    full.first = Some(full.first.map_or(record.turn, |t| t.min(record.turn)));
                    full.last = Some(full.last.map_or(record.turn, |t| t.max(record.turn)));
                    if record.compact {
                        compact.insert(record.turn);
                    }
                    if let Some(end) = segment::turn_end(&record) {
                        let compact = compact.contains(&end.turn);
                        full.ends.push(TurnEnd { compact, ..end });
                    }
                }
                Some(Record::Assistant(item)) => {
                    let text: String = item
                        .parts
                        .iter()
                        .filter_map(|part| match part {
                            NeutralPart::Text { text } => Some(text.as_str()),
                            _ => None,
                        })
                        .collect();
                    if !text.is_empty() {
                        full.texts.insert(item.turn, text);
                    }
                }
                _ => {}
            }
        }
        full
    }

    /// The end of turn `turn`: its last turn-end record.
    fn end(&self, turn: u64) -> Option<TurnEnd> {
        self.ends.iter().rev().find(|end| end.turn == turn).copied()
    }

    /// The text of turn `turn`'s last assistant item with non-empty text.
    fn text(&self, turn: u64) -> Option<&str> {
        self.texts.get(&turn).map(String::as_str)
    }

    /// The ends and bodies a reconciliation recovers above turn `after`.
    fn ends_after(&self, after: u64) -> Vec<(TurnEnd, Option<String>)> {
        let mut seen = after;
        let mut ends = Vec::new();
        for end in &self.ends {
            if end.turn <= seen {
                continue;
            }
            seen = end.turn;
            let last = self.end(end.turn).expect("the turn has an end");
            ends.push((last, self.text(end.turn).map(str::to_owned)));
        }
        ends
    }
}

/// Checks the backward reads of `sid` against the full read, for every
/// turn and every last delivered turn.
fn compare_turn_reads(sup: &SupervisorLock, sid: &str) {
    let full = FullTurns::read(sup, sid);
    let last = full.last.expect("the session has turns");
    for turn in 0..=last + 1 {
        let back = read_turn_body(sup.state(), sid, turn).expect("body read");
        assert_eq!(back.end, full.end(turn), "end of turn {turn}");
        assert_eq!(
            back.end.and(back.body.as_deref()),
            full.end(turn).and(full.text(turn)),
            "body of turn {turn}"
        );
    }
    for after in 0..=last + 1 {
        let back = read_turn_ends(sup.state(), sid, after).expect("ends read");
        assert_eq!(back.ends, full.ends_after(after), "ends after {after}");
        let above = |turn: Option<u64>| turn.filter(|&t| t > after);
        assert_eq!(above(back.last), above(full.last), "last after {after}");
        let archived = |first: Option<u64>| first.is_some_and(|f| f > after + 1);
        assert_eq!(
            archived(back.first),
            archived(full.first),
            "archived turns after {after}"
        );
    }
}

/// Appends turn `turn`: its start, a user item, an assistant item with a
/// call and its result, then `text` as the answer when given.
fn tool_turn(worker: &mut WorkerSession, turn: u64, text: Option<&str>) {
    worker
        .append_state(state(SessionState::Running, turn))
        .expect("running");
    worker
        .append_item(user(turn, "go", Vec::new()))
        .expect("user");
    let call = format!("call-{turn}");
    worker
        .append_item(answer(turn, &format!("looking at {turn}")))
        .expect("first answer");
    worker
        .append_item(assistant(turn, &[&call]))
        .expect("assistant");
    worker
        .append_item(tool_result(turn, &call))
        .expect("result");
    if let Some(text) = text {
        worker.append_item(answer(turn, text)).expect("answer");
    }
}

fn completed(worker: &mut WorkerSession, turn: u64) {
    worker
        .append_state(turn_end(
            turn,
            SessionState::Completed,
            TurnStatus::Completed,
            None,
        ))
        .expect("turn end");
}

#[test]
fn backward_turn_reads_match_the_full_read_across_a_rotation_at_a_turn_end() {
    let (_tmp, sup) = serve();
    let parent = create(&sup, None);
    let sid = child_of(&sup, &parent, None);
    let path = transcript(&sup, &sid);
    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker");
    tool_turn(&mut worker, 1, Some("one"));
    completed(&mut worker, 1);
    tool_turn(&mut worker, 2, None);
    append_raw(&path, "not json\n");
    worker
        .append_state(turn_end(
            2,
            SessionState::Failed,
            TurnStatus::Failed,
            Some(Reason::RateLimited),
        ))
        .expect("turn end");
    tool_turn(&mut worker, 3, Some("three"));
    let kept = worker
        .append_item(answer(3, "three again"))
        .expect("answer");
    completed(&mut worker, 3);
    let mut compact = state(SessionState::Running, 4);
    compact.compact = true;
    worker.append_state(compact).expect("compact turn");
    worker
        .rewrite(
            compaction(4, 2, kept.id() - 1),
            vec![tail_of(&sup, &sid, kept.id())],
        )
        .expect("rewrite");
    completed(&mut worker, 4);
    tool_turn(&mut worker, 5, Some("five"));
    append_raw(
        &path,
        "{\"k\":\"state\",\"at\":\"2026-10-22T10:00:00.000Z\",\"turn\":\"five\"}\n",
    );
    completed(&mut worker, 5);
    tool_turn(&mut worker, 6, None);
    drop(worker);
    sup.open_session(&sid, None)
        .and_then(|mut session| session.record_state(SupervisorState::Killed { wake: false }))
        .expect("killed");
    compare_turn_reads(&sup, &sid);
    let back = read_turn_ends(sup.state(), &sid, 3).expect("ends read");
    assert_eq!(
        back.ends
            .iter()
            .map(|(end, _)| (end.turn, end.compact, end.wake))
            .collect::<Vec<_>>(),
        [(4, true, true), (5, false, true), (6, false, false)]
    );
    let text = fs::read_to_string(&path).expect("transcript");
    let broken = text
        .find("\"turn\":\"five\"")
        .and_then(|at| text[..at].rfind('\n'))
        .expect("the broken line");
    assert_eq!(back.skipped.len(), 1);
    assert_eq!(back.skipped[0].at, LineAt::Offset(broken as u64 + 1));
}

#[test]
fn backward_turn_reads_match_the_full_read_across_a_rotation_mid_turn() {
    let (_tmp, sup) = serve();
    let parent = create(&sup, None);
    let sid = child_of(&sup, &parent, None);
    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker");
    tool_turn(&mut worker, 1, Some("one"));
    completed(&mut worker, 1);
    tool_turn(&mut worker, 2, Some("two"));
    completed(&mut worker, 2);
    worker
        .append_state(state(SessionState::Running, 3))
        .expect("running");
    let first = worker.append_item(user(3, "go", Vec::new())).expect("user");
    worker.append_item(answer(3, "partly")).expect("answer");
    let ids: Vec<u64> = (first.id() - 2..=first.id() + 1).collect();
    let tail = ids.iter().map(|&id| tail_of(&sup, &sid, id)).collect();
    worker
        .rewrite(compaction(3, 2, first.id() - 3), tail)
        .expect("rewrite");
    worker
        .append_item(assistant(3, &["call-3b"]))
        .expect("assistant");
    drop(worker);
    sup.open_session(&sid, None)
        .and_then(|mut session| session.record_state(SupervisorState::Interrupted))
        .expect("interrupted");
    let (mut worker, loaded) = WorkerSession::open(sup.state(), &sid).expect("worker");
    let Some(Record::ToolResult(repaired)) = loaded.records.last() else {
        unreachable!("the repair appends a result after the end record");
    };
    assert_eq!(repaired.turn, 3);
    tool_turn(&mut worker, 4, Some("four"));
    completed(&mut worker, 4);
    drop(worker);
    compare_turn_reads(&sup, &sid);
    let back = read_turn_body(sup.state(), &sid, 3).expect("body read");
    assert_eq!(back.body.as_deref(), Some("partly"));
    assert_eq!(
        back.end.map(|end| end.status),
        Some(TurnStatus::Interrupted)
    );
}

#[test]
fn backward_turn_reads_pass_a_long_line_reading_each_byte_at_most_twice() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, None);
    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker");
    tool_turn(&mut worker, 1, Some("one"));
    completed(&mut worker, 1);
    worker
        .append_state(state(SessionState::Running, 2))
        .expect("running");
    worker
        .append_item(assistant(2, &["call-long"]))
        .expect("assistant");
    let Item::ToolResult(mut long) = tool_result(2, "call-long") else {
        unreachable!("a tool result");
    };
    long.content = vec![StoredPart::Text {
        text: "x".repeat(1 << 20),
    }];
    worker
        .append_item(Item::ToolResult(long))
        .expect("long result");
    worker.append_item(answer(2, "two")).expect("answer");
    completed(&mut worker, 2);
    drop(worker);
    compare_turn_reads(&sup, &sid);
    let size = fs::metadata(transcript(&sup, &sid))
        .expect("transcript")
        .len();
    segment::reads::start();
    let back = read_turn_body(sup.state(), &sid, 1).expect("body read");
    let read: u64 = segment::reads::take()
        .iter()
        .map(|&(_, len)| len as u64)
        .sum();
    assert_eq!(back.body.as_deref(), Some("one"));
    assert!(read <= 2 * size, "{read} bytes read of {size}");
}

#[test]
fn the_load_reads_clears_first_and_drops_cleared_content() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, None);
    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker");
    worker
        .append_item(assistant(1, &["call_a", "call_b"]))
        .expect("assistant");
    let a = worker
        .append_item(tool_result(1, "call_a"))
        .expect("result a");
    let b = worker
        .append_item(tool_result(1, "call_b"))
        .expect("result b");
    worker.append_clear(a.id(), vec![a.id()]).expect("clear");
    drop(worker);
    let (_worker, loaded) = WorkerSession::open(sup.state(), &sid).expect("worker reopens");
    assert_eq!(loaded.cleared, HashSet::from([a.id()]));
    let content = |id: u64| {
        loaded.records.iter().find_map(|r| match r {
            Record::ToolResult(r) if r.id == id => Some(r.content.clone()),
            _ => None,
        })
    };
    assert_eq!(content(a.id()), Some(Vec::new()));
    assert_eq!(
        content(b.id()),
        Some(vec![StoredPart::Text { text: "ok".into() }])
    );
    let text = fs::read(transcript(&sup, &sid)).expect("transcript");
    assert_eq!(loaded.lines.len(), loaded.records.len());
    for (record, &line) in loaded.records.iter().zip(&loaded.lines) {
        let id = record.clone().into_item().map(|item| item.id());
        assert_eq!(record::item_id(line_bytes(&text, line)), id);
        assert_eq!(
            text[usize::try_from(line.at).expect("small") + line.len],
            b'\n'
        );
    }
}

#[test]
fn the_load_reads_a_clear_line_in_any_json_layout() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, None);
    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker");
    worker
        .append_item(assistant(1, &["call_a", "call_b"]))
        .expect("assistant");
    let a = worker
        .append_item(tool_result(1, "call_a"))
        .expect("result a");
    let b = worker
        .append_item(tool_result(1, "call_b"))
        .expect("result b");
    drop(worker);
    append_raw(
        &transcript(&sup, &sid),
        &format!(
            "{{\"k\": \"clear\", \"at\": \"2026-10-22T10:00:00.000Z\", \"rewrite\": {}, \
             \"first\": {}, \"items\": [{}]}}\n",
            b.id() + 1,
            a.id(),
            a.id()
        ),
    );
    let (_worker, loaded) = WorkerSession::open(sup.state(), &sid).expect("worker reopens");
    assert_eq!(loaded.cleared, HashSet::from([a.id()]));
    let content = |id: u64| {
        loaded.records.iter().find_map(|r| match r {
            Record::ToolResult(r) if r.id == id => Some(r.content.clone()),
            _ => None,
        })
    };
    assert_eq!(content(a.id()), Some(Vec::new()));
    assert_eq!(
        content(b.id()),
        Some(vec![StoredPart::Text { text: "ok".into() }])
    );
}

#[test]
fn a_rewrite_copies_tail_lines_byte_for_byte_and_refuses_a_wrong_line() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, None);
    let path = transcript(&sup, &sid);
    let raw = r#"{"k": "user", "at": "2026-10-22T10:00:00.000Z", "id": 2, "turn": 1, "origin": "client", "content": [{"type": "text", "text": "spaced"}]}"#;
    append_raw(&path, &format!("{raw}\n"));
    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker");
    let next = worker
        .append_item(user(1, "next", Vec::new()))
        .expect("user");
    assert_eq!(next.id(), 3);
    let line = worker.last_line();
    let before = fs::read(&path).expect("transcript");
    let wrong = worker.rewrite(compaction(1, 2, 2), vec![TailRecord::Item { id: 2, line }]);
    assert_matches!(wrong.map_err(|e| *e), Err(StoreErrorKind::Io { .. }));
    assert_eq!(fs::read(&path).expect("transcript"), before);
    assert!(!dir(&sup, &sid).join("transcript.1.jsonl").exists());
    drop(worker);

    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker reopens");
    let tail = vec![tail_of(&sup, &sid, 2), tail_of(&sup, &sid, 3)];
    let rewritten = worker.rewrite(compaction(1, 1, 1), tail).expect("rewrite");
    let text = fs::read(&path).expect("transcript");
    let line_text =
        |line: Line| String::from_utf8(line_bytes(&text, line).to_vec()).expect("UTF-8");
    let copied: Vec<String> = rewritten.tail.iter().map(|&l| line_text(l)).collect();
    let old = fs::read_to_string(dir(&sup, &sid).join("transcript.1.jsonl")).expect("archive");
    let old: Vec<&str> = old.lines().collect();
    assert_eq!(copied, [raw, old[old.len() - 1]]);
    assert_eq!(
        line_text(rewritten.compaction),
        serde_json::to_string(&Record::Compaction(rewritten.item.clone())).expect("encodes")
    );
    assert_eq!(worker.summary(), &start_row(&sup, &sid));
    assert_eq!(worker.summary().next_item_id(), rewritten.item.id + 1);
}

#[test]
fn only_an_intact_prefix_rules_out_later_calls() {
    let (_tmp, sup) = serve();
    for (answers, intact) in [
        (vec![], true),
        (vec!["a"], true),
        (vec!["b"], false),
        (vec!["a", "c"], false),
        (vec!["a", "a"], false),
        (vec!["b", "a"], false),
        (vec!["unknown"], false),
    ] {
        let sid = create(&sup, None);
        let (mut writer, _) = WorkerSession::open(sup.state(), &sid).expect("open");
        let calls = ["a", "b", "c", "d"];
        writer.append_item(assistant(1, &calls)).expect("calls");
        for id in &answers {
            writer.append_item(tool_result(1, id)).expect("answer");
        }
        drop(writer);
        let (_, loaded) = WorkerSession::open(sup.state(), &sid).expect("recover");
        let unresolved = calls.into_iter().filter(|id| !answers.contains(id));
        let mut results = loaded.records.iter().filter_map(|record| match record {
            Record::ToolResult(r) if !r.ok => Some((r.call_id.as_str(), &r.content)),
            _ => None,
        });
        for (index, id) in unresolved.enumerate() {
            let expected = if intact && index > 0 {
                "[not started: the agent process restarted before this call began.]"
            } else {
                INTERRUPTED_CALL
            };
            let (actual, content) = results.next().expect("missing result");
            assert_eq!(actual, id);
            assert_eq!(
                content,
                &[StoredPart::Text {
                    text: expected.into()
                }],
                "{answers:?}"
            );
        }
        assert!(results.next().is_none());
    }
}

#[test]
fn duplicate_call_ids_leave_ambiguous_results_interrupted() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, None);
    let (mut writer, _) = WorkerSession::open(sup.state(), &sid).expect("open");
    writer
        .append_item(assistant(1, &["a", "a", "b"]))
        .expect("calls");
    writer
        .append_item(tool_result(1, "a"))
        .expect("first answer");
    drop(writer);
    for _ in 0..2 {
        let (_, loaded) = WorkerSession::open(sup.state(), &sid).expect("recover");
        let results: Vec<_> = loaded
            .records
            .iter()
            .filter_map(|record| match record {
                Record::ToolResult(r) if !r.ok => {
                    assert_eq!(
                        r.content,
                        [StoredPart::Text {
                            text: INTERRUPTED_CALL.into()
                        }]
                    );
                    Some(r.call_id.as_str())
                }
                _ => None,
            })
            .collect();
        assert_eq!(results, ["a", "b"]);
    }
}

#[test]
fn duplicate_ids_match_surviving_results_by_tool_name() {
    use std::os::unix::fs::FileExt;

    let (_tmp, sup) = serve();
    let sid = create(&sup, None);
    let (mut writer, _) = WorkerSession::open(sup.state(), &sid).expect("open");
    let Item::Assistant(mut calls) = assistant(1, &["a", "a", "b"]) else {
        unreachable!()
    };
    for (part, tool) in calls.parts.iter_mut().zip(["shell", "write", "edit"]) {
        let NeutralPart::ToolCall { name, .. } = part else {
            unreachable!()
        };
        *name = tool.into();
    }
    writer.append_item(Item::Assistant(calls)).expect("calls");
    writer.append_item(tool_result(1, "a")).expect("shell");
    let shell = writer.last_line();
    let Item::ToolResult(mut result) = tool_result(1, "a") else {
        unreachable!()
    };
    result.name = "write".into();
    writer.append_item(Item::ToolResult(result)).expect("write");
    drop(writer);
    OpenOptions::new()
        .write(true)
        .open(transcript(&sup, &sid))
        .expect("transcript")
        .write_all_at(b"!", shell.at)
        .expect("damage shell result");

    for _ in 0..2 {
        let (_, loaded) = WorkerSession::open(sup.state(), &sid).expect("recover");
        let results: Vec<_> = loaded
            .records
            .iter()
            .filter_map(|record| match record {
                Record::ToolResult(r) => {
                    let text = if r.ok { "ok" } else { INTERRUPTED_CALL };
                    assert_eq!(r.content, [StoredPart::Text { text: text.into() }]);
                    Some((r.name.as_str(), r.call_id.as_str(), r.ok))
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            results,
            [
                ("write", "a", true),
                ("shell", "a", false),
                ("edit", "b", false)
            ]
        );
    }
}

#[test]
fn a_rewrite_keeps_the_open_turns_attempts_and_latest_stop() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, None);
    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("open");
    worker
        .append_state(state(SessionState::Running, 1))
        .expect("start");
    worker.append_item(user(1, "go", vec![])).expect("input");
    drop(worker);
    let mut session = sup.open_session(&sid, None).expect("recovery");
    session
        .record_recovery(RecoveryKind::Attempt)
        .expect("charge");
    drop(session);
    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("resume");
    worker
        .append_state(state(SessionState::WaitingInput, 1))
        .expect("wait");
    worker.graceful_stop().expect("stop");
    worker.rewrite(compaction(1, 2, 2), vec![]).expect("rotate");
    drop(worker);
    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("rotated");
    assert_eq!(
        worker.summary().recovery(),
        Some(Recovery {
            turn: 1,
            attempts: 1,
            latest: RecoveryKind::GracefulStop,
        })
    );
    worker
        .append_state(state(SessionState::Completed, 1))
        .expect("end");
    worker
        .append_state(state(SessionState::Running, 2))
        .expect("new turn");
    assert_eq!(worker.summary().recovery(), None);
    assert_eq!(start_row(&sup, &sid).recovery(), None);
}

#[test]
fn rewrite_keeps_only_the_open_steps_unresolved_outcome() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, None);
    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("open");
    worker
        .append_state(state(SessionState::Running, 1))
        .expect("start");
    let Item::User(mut note) = user(1, "continue", vec![]) else {
        unreachable!("user item");
    };
    note.origin = Origin::Note;
    note.for_step = Some(1);
    note.continuation = Some(1);
    worker
        .append_item(Item::User(note.clone()))
        .expect("first note");
    let usage = Usage {
        output_tokens: 7,
        ..Usage::default()
    };
    worker
        .append_step_outcome(1, 2, usage, Some(Stop::End), PendingStepNote::EmptyReply)
        .expect("outcome");
    let mut rewrite = compaction(1, 2, 2);
    rewrite.turn_step = 2;
    rewrite.turn_usage = usage;
    rewrite.turn_continuations = worker.summary().turn_continuations();
    worker.rewrite(rewrite.clone(), vec![]).expect("rotate");
    assert_eq!(worker.summary().turn_continuations(), 1);
    assert_eq!(
        worker.summary().pending_outcome(),
        start_row(&sup, &sid).pending_outcome()
    );
    drop(worker);
    let (mut worker, loaded) = WorkerSession::open(sup.state(), &sid).expect("reopen");
    assert_matches!(loaded.records.last(), Some(Record::StepOutcome {
        step: 2, turn: 1, pending: PendingStepNote::EmptyReply, stop: Some(Stop::End), usage: spent, ..
    }) if *spent == usage);
    assert_eq!(worker.summary().turn_continuations(), 1);
    note.for_step = Some(2);
    note.continuation = Some(2);
    worker.append_item(Item::User(note)).expect("second note");
    rewrite.turn_continuations = worker.summary().turn_continuations();
    worker.rewrite(rewrite, vec![]).expect("rotate again");
    assert_eq!(worker.summary().turn_continuations(), 2);
    assert!(
        !lines(&transcript(&sup, &sid))
            .iter()
            .any(|r| r["k"] == "step_outcome")
    );
    worker.append_item(assistant(1, &["a"])).expect("calls");
    assert_eq!(worker.summary().turn_continuations(), 0);
    assert_eq!(start_row(&sup, &sid).turn_continuations(), 0);
}

#[test]
fn failed_note_append_leaves_the_outcome_unresolved() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, None);
    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("open");
    worker
        .append_state(state(SessionState::Running, 1))
        .expect("start");
    worker
        .append_step_outcome(
            1,
            1,
            Usage::default(),
            Some(Stop::Length),
            PendingStepNote::CutCall,
        )
        .expect("outcome");
    worker.redirect_appends(Path::new("/dev/full"));
    let Item::User(mut note) = user(1, "smaller calls", vec![]) else {
        unreachable!("user item");
    };
    note.origin = Origin::Note;
    note.for_step = Some(1);
    assert!(worker.append_item(Item::User(note.clone())).is_err());
    assert!(worker.is_stopped());
    drop(worker);
    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("reopen");
    assert_matches!(
        worker.summary().pending_outcome(),
        Some(Record::StepOutcome {
            pending: PendingStepNote::CutCall,
            ..
        })
    );
    worker.append_item(Item::User(note)).expect("retry");
    assert_eq!(worker.summary().pending_outcome(), None);
    assert_eq!(worker.summary().turn_continuations(), 0);
}

#[test]
fn older_items_default_to_no_continuation() {
    let records = [
        r#"{"k":"user","at":"","id":2,"turn":1,"origin":"client","content":[]}"#,
        r#"{"k":"assistant","at":"","id":3,"turn":1,"step":1,"provider":"fake","dialect":"chat","base_url":"","model":"m","parts":[],"native":{"dialect":"chat","json":{}},"stop":"end","usage":{"input_tokens":1,"output_tokens":1,"cache_read_tokens":0,"cache_write_tokens":0}}"#,
        r#"{"k":"compaction","at":"","id":4,"turn":1,"replaces":{"from":2,"to":3},"summary":"s","trigger":"manual","tokens_before":2,"tokens_after":1,"provider":"fake","model":"m"}"#,
    ];
    assert_matches!(Record::parse(records[0].as_bytes()), Some(Record::User(r)) if r.for_step.is_none() && r.continuation.is_none());
    assert_matches!(Record::parse(records[1].as_bytes()), Some(Record::Assistant(r)) if !r.cut_call);
    assert_matches!(Record::parse(records[2].as_bytes()), Some(Record::Compaction(r)) if r.turn_continuations == 0 && r.turn_stop.is_none());
}

#[test]
fn inflated_watermark_records_are_skipped_at_their_position() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, None);
    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker");
    worker.append_item(user(1, "first", vec![])).expect("user");
    worker.append_stripped(2).expect("valid watermark");
    let mut row = worker.summary().clone();
    drop(worker);
    let path = transcript(&sup, &sid);
    append_raw(
        &path,
        "{\"k\":\"stripped\",\"at\":\"2026-01-01T00:00:00Z\",\"stripped_through\":3}\n",
    );
    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker");
    worker.append_item(user(1, "second", vec![])).expect("user");
    drop(worker);
    let skips = read_on(&sup, &sid, &mut row);
    assert_eq!(skips.len(), 1);
    assert_eq!(skips[0].at, LineAt::Number(5));
    assert_eq!(row.stripped_through(), 2);
    let (mut worker, loaded) = WorkerSession::open(sup.state(), &sid).expect("reload");
    assert_eq!(loaded.skipped, skips);
    assert_eq!(loaded.stripped_through, 2);
    assert_eq!(worker.summary().last_item(), 3);
    assert!(worker.append_stripped(9).is_err());
    assert_eq!(lines(&path).len(), 6);
    worker.rewrite(compaction(1, 2, 3), vec![]).expect("rotate");
    assert_eq!(lines(&path)[0]["stripped_through"], 2);
}

#[test]
fn inflated_watermark_headers_are_bounded_by_the_rotation_id() {
    let (_tmp, sup) = serve();
    let sid = create(&sup, None);
    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("worker");
    worker.append_item(user(1, "first", vec![])).expect("user");
    worker.append_item(user(1, "tail", vec![])).expect("tail");
    let tail = TailRecord::Item {
        id: 3,
        line: worker.last_line(),
    };
    worker.append_stripped(3).expect("valid watermark");
    worker
        .rewrite(compaction(1, 2, 2), vec![tail])
        .expect("rotate");
    worker.append_item(user(2, "later", vec![])).expect("later");
    drop(worker);
    let mut row = start_row(&sup, &sid);
    assert_eq!(row.stripped_through(), 3);
    let path = transcript(&sup, &sid);
    edit_lines(&path, |lines| {
        lines[0] = lines[0].replace(r#""stripped_through":3"#, r#""stripped_through":4"#);
    });
    let scan = sup.scan().expect("scan");
    assert_eq!(scan.skipped.len(), 1);
    assert_eq!(scan.skipped[0].at, LineAt::Number(1));
    assert_eq!(scan.entries[0].summary.stripped_through(), 0);
    assert_eq!(read_on(&sup, &sid, &mut row), scan.skipped);
    let (worker, loaded) = WorkerSession::open(sup.state(), &sid).expect("reload");
    assert_eq!(loaded.skipped, scan.skipped);
    assert_eq!(loaded.stripped_through, 0);
    assert_eq!(worker.summary().header().stripped_through, 0);
    assert_eq!(worker.summary().last_item(), 5);
}

#[test]
fn instruction_tracking_limits_count_encoded_bytes_and_recent_reads() {
    let entry = |source| {
        Instruction::new(
            source,
            Visibility::Present(crate::prompt::fingerprint(b"read", 4)),
        )
    };
    let mut tracked = Told::default();
    let skill = |n| PathBuf::from(format!("skills/{n}/SKILL.md"));
    for n in 0..32 {
        tracked.admit(&skill(n), entry(Source::Skill(n)));
    }
    tracked.admit(&skill(0), entry(Source::Skill(32)));
    tracked.admit(&skill(32), entry(Source::Skill(33)));
    assert_eq!(tracked.0.len(), 32);
    assert!(tracked.0.contains_key(&skill(0)));
    assert!(!tracked.0.contains_key(&skill(1)));
    let global = Path::new("config/AGENTS.md");
    tracked.admit(global, entry(Source::Global));
    let mut cwd = PathBuf::new();
    for depth in 1..=16 {
        cwd.push("\"".repeat(180));
        tracked.admit(&cwd.join("AGENTS.md"), entry(Source::Workspace(depth)));
        assert!(serde_json::to_vec(&tracked).expect("snapshot").len() <= 16 << 10);
    }
    assert!(tracked.0.contains_key(global));
    assert!(tracked.0.contains_key(&cwd.join("AGENTS.md")));
    assert!(tracked.0.values().all(|f| f.source > Source::Workspace(1)));
    let before = tracked.clone();
    tracked.admit(Path::new(&"a".repeat(16 << 10)), entry(Source::Global));
    assert_eq!(tracked, before);
    let mut extra = Told::default();
    extra.admit(Path::new(&"b".repeat(14 << 10)), entry(Source::Global));
    let mut rotated = extra.rotation_candidates(&tracked);
    rotated.finish_tail(&tracked);
    assert_eq!(rotated, tracked);
    tracked.0.insert(
        PathBuf::from("a".repeat(16 << 10)),
        entry(Source::Workspace(0)),
    );
    assert!(serde_json::to_vec(&tracked).is_err());
    let oversized = serde_json::to_vec(&tracked.0).expect("raw map");
    assert!(serde_json::from_slice::<Told>(&oversized).is_err());
}

#[test]
fn rotation_replays_surviving_edits_and_preserves_the_listener_across_reopen() {
    let (tmp, sup) = serve();
    let path = tmp.path().join("AGENTS.md");
    fs::write(&path, "first").expect("file");
    let mut new = new_session(None);
    new.cwd = tmp.path().to_owned();
    let config = tmp.path().join("config");
    let addr = "127.0.0.1:9001".parse().expect("address");
    (new.context, new.initial_told) = context_item(&new.cwd, &config, "2026-01-01", Some(addr));
    new.initial_listener = ListenerState::Active(addr);
    let initial = new.initial_told.clone();
    let sid = create_with(&sup, new);
    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("session");
    let context = worker.context_item().clone();
    worker.append_item(user(1, "task", vec![])).expect("input");
    for text in ["second", "third"] {
        fs::write(&path, text).expect("update");
        let (delta, told) =
            crate::prompt::instruction_delta(tmp.path(), &config, &worker.represented);
        let Item::User(mut note) = user(1, &delta, vec![]) else {
            unreachable!()
        };
        note.origin = Origin::Note;
        note.told = told;
        note.listener = Some(ListenerState::Disabled);
        worker.append_item(Item::User(note)).expect("note");
    }
    let latest = worker.represented.clone();
    let tail = vec![tail_of(&sup, &sid, 3), tail_of(&sup, &sid, 4)];
    worker.rewrite(compaction(1, 2, 2), tail).expect("rotate");
    assert_eq!(worker.represented, latest);
    assert_ne!(worker.represented, initial);
    drop(worker);
    let (mut worker, _) = WorkerSession::open(sup.state(), &sid).expect("reload");
    assert_eq!(worker.represented, latest);
    assert_eq!(worker.listener, ListenerState::Disabled);
    worker
        .rewrite(compaction(1, 3, 5), vec![])
        .expect("rotate again");
    assert_eq!(worker.listener, ListenerState::Active(addr));
    drop(worker);
    let (worker, _) = WorkerSession::open(sup.state(), &sid).expect("reload");
    assert_eq!(worker.represented, initial);
    assert_eq!(worker.summary().header().initial_told, initial);
    assert_eq!(worker.context_item(), &context);
    assert_eq!(worker.listener, ListenerState::Active(addr));
}

#[test]
fn a_skill_needs_every_window_after_clear_rotation_and_reopen() {
    let (tmp, sup) = serve();
    let skill = tmp.path().join("SKILL.md");
    let config = tmp.path().join("config");
    for cleared in [Some(3), Some(5), None] {
        fs::write(&skill, "one\ntwo").expect("skill");
        let sid = create(&sup, None);
        let open = || WorkerSession::open(sup.state(), &sid).expect("open").0;
        let mut worker = open();
        worker.append_item(assistant(1, &["a"])).expect("call");
        worker
            .append_item(tool_result(1, "a"))
            .expect("first window");
        worker.append_item(assistant(1, &["b"])).expect("call");
        let Item::ToolResult(mut result) = tool_result(1, "b") else {
            unreachable!()
        };
        result.told.admit(
            &skill,
            Instruction {
                skill_read: None,
                source: Source::Skill(5),
                state: Visibility::Present(crate::prompt::fingerprint(b"one\ntwo", 7)),
                windows: vec![3, 5],
            },
        );
        worker
            .append_item(Item::ToolResult(result))
            .expect("last window");
        let delta = |session: &WorkerSession| {
            crate::prompt::instruction_delta(tmp.path(), &config, &session.represented)
        };
        assert!(delta(&worker).0.is_empty());
        let mut tail = vec![tail_of(&sup, &sid, 4), tail_of(&sup, &sid, 5)];
        if let Some(id) = cleared {
            let clear = worker.append_clear(id, vec![id]).expect("clear");
            assert!(delta(&worker).0.contains("one\ntwo"));
            drop(worker);
            worker = open();
            assert!(delta(&worker).0.contains("one\ntwo"));
            if id == 5 {
                tail.push(TailRecord::Clear(clear));
            }
        }
        worker.rewrite(compaction(1, 2, 3), tail).expect("rotate");
        assert!(delta(&worker).0.contains("one\ntwo"));
        drop(worker);
        let mut worker = open();
        assert!(delta(&worker).0.contains("one\ntwo"));
        fs::remove_file(&skill).expect("delete");
        let (text, changes) = delta(&worker);
        assert!(text.contains("<removed_instructions"));
        let Item::User(mut note) = user(2, &text, vec![]) else {
            unreachable!()
        };
        note.origin = Origin::Note;
        note.told = changes;
        worker.append_item(Item::User(note)).expect("removal");
        assert!(worker.represented.0.is_empty());
        drop(worker);
        assert!(open().represented.0.is_empty());
    }
}

#[test]
fn a_skill_alias_preserves_its_origin_until_a_tail_removal() {
    let (tmp, sup) = serve();
    let path = tmp.path().join("SKILL.md");
    for source in [Source::Global, Source::Workspace(1)] {
        let mut new = new_session(None);
        let state = Visibility::Present(crate::prompt::fingerprint(b"one", 3));
        new.initial_told
            .admit(&path, Instruction::new(source, state.clone()));
        let mut expected = new.initial_told.clone();
        let alias = expected.0.get_mut(&path).expect("alias");
        alias.skill_read = Some(2);
        alias.windows.push(2);
        let sid = create_with(&sup, new);
        let mut worker = WorkerSession::open(sup.state(), &sid).expect("open").0;
        let Item::ToolResult(mut result) = tool_result(1, "read") else {
            unreachable!()
        };
        result
            .told
            .admit(&path, Instruction::new(Source::Skill(2), state));
        worker.append_item(Item::ToolResult(result)).expect("read");
        assert_eq!(worker.represented, expected);
        drop(worker);
        let mut worker = WorkerSession::open(sup.state(), &sid).expect("reload").0;
        assert_eq!(worker.represented, expected);

        let Item::User(mut note) = user(1, "removed", vec![]) else {
            unreachable!()
        };
        note.origin = Origin::Note;
        note.told.admit(
            &path,
            Instruction::new(Source::Skill(2), Visibility::Removed),
        );
        worker.append_item(Item::User(note)).expect("remove");
        assert!(worker.represented.0.is_empty());
        worker
            .rewrite(compaction(1, 2, 2), vec![tail_of(&sup, &sid, 3)])
            .expect("rotate");
        assert!(worker.represented.0.is_empty());
        drop(worker);
        let worker = WorkerSession::open(sup.state(), &sid).expect("reload").0;
        assert!(worker.represented.0.is_empty());
    }
}

#[test]
fn a_rejected_instruction_cannot_displace_a_smaller_skill() {
    let mut told = Told::default();
    told.admit(
        Path::new(&"g".repeat(14 << 10)),
        Instruction::new(Source::Global, Visibility::Rotated),
    );
    told.admit(
        Path::new("first/SKILL.md"),
        Instruction::new(Source::Skill(1), Visibility::Rotated),
    );
    let before = told.clone();
    told.admit(
        Path::new(&"s".repeat(3 << 10)),
        Instruction::new(Source::Skill(2), Visibility::Rotated),
    );
    assert_eq!(told.0.len(), before.0.len());
    assert_eq!(told, before);
}
