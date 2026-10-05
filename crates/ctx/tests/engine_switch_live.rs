//! Live engine-switch tests, ignored by default: a claude root switches
//! to codex and back, proving the first switch delivers the full carry
//! replay onto a fresh codex thread and the switch-back - across a full
//! core restart and adoption - resumes the stored claude session with a
//! bridge over only the interim events; a codex root proves `exec
//! resume` of its stored thread survives an interim claude turn that
//! edits the shared workspace; a claude root switches to opencode and
//! back and into opencode again, proving the replay is sized at the
//! configured window, the switch-back bridges, and the second switch
//! resumes the stored opencode session; a claude root runs the same
//! choreography into grok, whose replay sizes at the catalog window; a
//! codex root's failed command reaches an opencode switch as an output
//! tail under the default `carry_output` policy; an opencode root's
//! codeword, trimmed out of a switch carry under a small `carry_budget`,
//! is read back by codex through the `ctx history` command the carry
//! names; two differently bound sends queued behind a running codex turn
//! run in order, one on opencode and one back on codex, each turn listing
//! exactly its own input; a send with `restart` interrupts a running
//! codex turn and runs next on opencode, and the same from claude to
//! codex; a claude root's switch into a watched codex turn delivers the
//! replay through `thread/inject_items`, and both an app-server resume
//! and a `codex exec resume` of that thread recall it.
//!
//! Run explicitly (needs claude auth, a logged-in host codex -
//! `CODEX_HOME` is honored - `OPENROUTER_API_KEY` in the test
//! process env, `GROK_LIVE_AUTH_FILE` naming a dedicated ctx-owned grok
//! `auth.json` for the grok arm, and the sandbox image build context):
//! `cargo test -p ctx --test engine_switch_live -- --ignored --test-threads 1`
//!
//! Claude auth is a logged-in host claude, or an Anthropic-compatible
//! proxy named by `CTX_LIVE_CLAUDE_AUTH_TOKEN` and
//! `CTX_LIVE_CLAUDE_BASE_URL`; `CTX_LIVE_CLAUDE_MODEL` replaces the
//! `claude-sonnet-5-5` pin.
//!
//! The tests build only the dedicated `ctx-sandbox-test:latest` tag,
//! create only containers labeled with their own session ids, and
//! remove them even when an assertion fails. Credentials are copied as
//! opaque bytes and env keys land only in the profile's host-side env
//! file; their contents are never read or printed. Evidence of what
//! each engine received rides its own native record on the host - the
//! claude project transcript and the codex rollout under the session's
//! engine state - so no extra turns are spent on echoes; opencode's
//! stream and store name no prompt text, so its arm reads the answers.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]
#![expect(
    clippy::print_stderr,
    reason = "build progress and probe observations go to the test log"
)]

use std::collections::BTreeMap;
use std::fs;
use std::panic::AssertUnwindSafe;
use std::path::Path;
use std::sync::Mutex;
use std::time::Duration;

use ctx::carry::{CarryFraming, CarryOutput};
use ctx::config::{Config, EngineConfig, SandboxConfig};
use ctx::engine::codex::CodexEngine;
use ctx::engine::{TurnEnd, TurnSpec};
use ctx::sandbox::{DockerDriver, SandboxDriver, SandboxId};
use ctx::store::{FsStore, Store};
use ctx::wire::{AgentCarry, CarryDelivery, CarryElision, Event, Policies};
use ctx::{Ctx, SessionSpec};
use futures_util::FutureExt;

#[path = "common/credentials.rs"]
mod common_credentials;
#[path = "common/events.rs"]
mod common_events;
#[path = "common/exec.rs"]
mod common_exec;
#[path = "common/image.rs"]
mod common_image;
#[path = "common/live.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_live;
#[path = "common/sandbox.rs"]
#[expect(dead_code, reason = "this binary creates no sandboxes of its own")]
mod common_sandbox;
#[path = "common/shim.rs"]
#[expect(dead_code, reason = "this binary uses only the shim builder")]
mod common_shim;
use common_events::{assert_carry_follows_turn_started, completions, nth_turn_start};
use common_image::TEST_TAG;
use common_live::{
    CODEX_MODEL, LiveEngine, build_test_image, claude_model, run_turn, seed_engine, seed_state,
    wait_until,
};

/// How long one stage may take; each is at most a couple of cheap-model
/// turns.
const STAGE_WAIT: Duration = Duration::from_mins(5);

const OPENCODE_MODEL: &str = "openrouter/openai/gpt-4.1-nano";

/// The pin model's nominal context window, configured under
/// `[engines.opencode].windows` for the opencode arm.
const OPENCODE_WINDOW: u64 = 1_047_576;

/// The carry framing markers, as the builder renders them.
const REPLAY_BEGIN: &str = "=== begin inherited context ===";
const BRIDGE_BEGIN: &str = "=== begin interim context ===";

/// A spec whose root runs on the given engine with every named engine
/// profiled, so a later send may rebind among them.
fn switch_spec(
    profiles: &[&str],
    engine: &str,
    model: &str,
    effort: Option<&str>,
    prompt: &str,
) -> SessionSpec {
    SessionSpec {
        engine: engine.to_owned(),
        model: Some(model.to_owned()),
        effort: effort.map(str::to_owned),
        prompt: prompt.to_owned(),
        profiles: profiles
            .iter()
            .map(|engine| ((*engine).to_owned(), "default".to_owned()))
            .collect(),
        ..SessionSpec::default()
    }
}

fn test_config(state: &Path) -> Config {
    Config {
        state_dir: state.to_owned(),
        sandbox: SandboxConfig {
            image: TEST_TAG.to_owned(),
            ..SandboxConfig::default()
        },
        ..Config::default()
    }
}

/// The `agent.carry` delivery records, in order.
fn carries(events: &[Event]) -> Vec<AgentCarry> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::AgentCarry(c) => Some(c.clone()),
            _ => None,
        })
        .collect()
}

/// The persisted log, each event beside its seq.
fn seq_log(store: &FsStore, sid: &str) -> Vec<(u64, Event)> {
    store
        .events_after(sid, 0)
        .unwrap()
        .iter()
        .map(|f| (f.seq, Event::decode(&f.r#type, &f.data).unwrap()))
        .collect()
}

/// The root agent's stored mark for an engine: the log seq where that
/// engine last ran for it.
fn root_engine_mark(store: &FsStore, sid: &str, engine: &str) -> u64 {
    let meta = store.read_meta(sid).unwrap();
    *meta.agents["a1"]
        .engine_marks
        .get(engine)
        .expect("the agent table holds the engine's mark")
}

/// Checks the nth `agent.carry` record: its framing and lower bound,
/// a read range that ends before its turn started, its delivery channel
/// with no fork prefix, and a seq after its turn's `turn.started` and
/// ahead of that turn's first agent text.
fn assert_carry_delivered(
    log: &[(u64, Event)],
    nth: usize,
    framing: CarryFraming,
    after: u64,
    delivery: CarryDelivery,
) {
    let (seq, carry) = log
        .iter()
        .filter_map(|(seq, e)| match e {
            Event::AgentCarry(c) => Some((*seq, c)),
            _ => None,
        })
        .nth(nth)
        .expect("the log holds the carry record");
    if framing == CarryFraming::Bridge {
        assert!(after > 0, "a bridge starts past a stored mark: {carry:?}");
    }
    assert_eq!(
        (carry.framing, carry.after),
        (Some(framing), Some(after)),
        "carry {nth} framing and lower bound: {carry:?}"
    );
    assert_eq!(
        (carry.delivery, carry.fork_prefix),
        (Some(delivery), false),
        "carry {nth} delivery, with no fork prefix: {carry:?}"
    );
    let is_turn_start =
        |e: &Event| matches!(e, Event::TurnStarted(t) if t.agent_id == carry.agent_id);
    let started = log
        .iter()
        .filter(|(s, e)| *s < seq && is_turn_start(e))
        .map(|(s, _)| *s)
        .max()
        .expect("the carrying turn started before its record");
    let through = carry
        .through
        .expect("the carry names the last frame it read");
    assert!(
        after <= through && through < started,
        "carry {nth} read through {through}, after {after}, ahead of its turn.started at {started}"
    );
    let first_text = log
        .iter()
        .find(|(s, e)| *s > seq && matches!(e, Event::AgentText(t) if t.agent_id == carry.agent_id))
        .map(|(s, _)| *s);
    let next_started = log
        .iter()
        .find(|(s, e)| *s > seq && is_turn_start(e))
        .map(|(s, _)| *s);
    assert!(
        first_text.is_some_and(|text| next_started.is_none_or(|next| text < next)),
        "carry {nth} at {seq} precedes its turn's first agent text: text {first_text:?}, next turn {next_started:?}"
    );
}

/// The engines of the `agent.engine` rebind events, in order.
fn engine_switches(events: &[Event]) -> Vec<String> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::AgentEngine(s) => Some(s.engine.clone()),
            _ => None,
        })
        .collect()
}

/// The latest completion's `session.result` text.
fn last_result_text(events: &[Event]) -> String {
    events
        .iter()
        .rev()
        .find_map(|e| match e {
            Event::SessionResult(r) => Some(r.text.clone()),
            _ => None,
        })
        .expect("a completed session leaves a session.result")
}

/// The root agent's stored native session id for an engine, straight
/// from the persisted meta projection.
fn root_engine_session(store: &FsStore, sid: &str, engine: &str) -> String {
    let meta = store.read_meta(sid).unwrap();
    meta.agents["a1"]
        .engine_sessions
        .get(engine)
        .expect("the agent table holds the engine's stored session")
        .clone()
}

/// Concatenates every `.jsonl` under a directory tree whose file name
/// carries the needle.
fn collect_jsonl(dir: &Path, needle: &str, into: &mut String) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_jsonl(&path, needle, into);
        } else if path.file_name().is_some_and(|name| {
            let name = name.to_string_lossy();
            name.contains(needle) && name.ends_with(".jsonl")
        }) {
            into.push_str(&fs::read_to_string(&path).unwrap());
        }
    }
}

/// The engine's own on-host record of one native session - the claude
/// project transcript or the codex rollout named by the native id under
/// `sessions/<sid>/engine/<engine>/` - which carries every prompt the
/// engine received, carry framing included.
fn native_record(state: &Path, sid: &str, engine: &str, native_id: &str) -> String {
    let root = state.join("sessions").join(sid).join("engine").join(engine);
    let mut found = String::new();
    collect_jsonl(&root, native_id, &mut found);
    assert!(
        !found.is_empty(),
        "no native record for {native_id} under {}",
        root.display()
    );
    found
}

/// Destroys exactly the containers this test's own cores bound. Session
/// ids are unique only per state dir, so a `ctx.session` label query on
/// the shared daemon can match another state dir's containers; only the
/// tracked binding ids are ever destroyed.
async fn destroy_bound_sandboxes(bound: &Mutex<Vec<SandboxId>>) {
    let driver = DockerDriver::connect().expect("the daemon endpoint should parse");
    let mut ids = bound.lock().unwrap().clone();
    ids.dedup();
    for id in ids {
        eprintln!("destroying sandbox {}", id.as_str());
        driver
            .destroy(&id)
            .await
            .expect("the sandbox should be destroyed");
    }
}

const CODEWORD: &str = "ember-lantern-42";

const FACT_PROMPT: &str = "Remember this codeword for later in this session: ember-lantern-42\n\
    Do not run any tools. Reply with exactly: noted";

const INTERIM_PROMPT: &str = "Do not run any tools. Reply with exactly: ok";

const RECALL_PROMPT: &str = "What is the codeword from earlier in this session? Do not run \
    any tools. Reply with just the codeword.";

/// The first switch to codex starts a fresh thread that receives the
/// full replay of the claude history; the whole core is then
/// dropped and a fresh one adopts the session from disk, and the
/// switch-back still resumes the stored claude session - same native
/// id re-harvested - with a
/// bridge over only the interim codex turn, recalling turn one's
/// codeword from the resumed native context. An engine rebind resets
/// effort by design, so the interim send pins the model alone.
#[tokio::test]
#[ignore = "requires the local docker daemon plus claude and codex credentials"]
#[expect(
    clippy::too_many_lines,
    reason = "one choreography drives the replay, restart, and bridge assertions"
)]
async fn a_switch_back_across_a_restart_resumes_the_stored_claude_session_with_a_bridge() {
    build_test_image().await;
    let (state, _claude_profile) = seed_state(&LiveEngine::claude()).await;
    seed_engine(state.path(), &LiveEngine::codex()).await;
    let state_dir = state.path().to_owned();
    let reads = FsStore::open(&state_dir).unwrap();

    let ctx = Ctx::builder()
        .config(test_config(&state_dir))
        .build()
        .await
        .unwrap();
    let sess = ctx
        .create_session(switch_spec(
            &["claude", "codex"],
            "claude",
            claude_model(),
            None,
            FACT_PROMPT,
        ))
        .await
        .unwrap();
    let sid = sess.id().to_owned();
    eprintln!("live switch-back session {sid} created");

    // The exact container ids this test's cores bind, the only ones its
    // cleanup may destroy.
    let bound: Mutex<Vec<SandboxId>> = Mutex::new(Vec::new());

    let outcome = AssertUnwindSafe(async {
        // Track the container as soon as the provisioner binds it, so a
        // first turn that never completes still leaves cleanup its
        // exact target.
        let deadline = tokio::time::Instant::now() + STAGE_WAIT;
        let sandbox = loop {
            if let Some(id) = ctx.registry().binding(&sid) {
                break id;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "timed out waiting for the session's sandbox binding"
            );
            tokio::time::sleep(Duration::from_millis(200)).await;
        };
        bound.lock().unwrap().push(sandbox.clone());
        wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 1).await;
        let claude_id = root_engine_session(&reads, &sid, "claude");
        eprintln!("turn 1 done on claude, stored session {claude_id}");

        // The first switch: a fresh codex thread whose rollout must
        // carry the full replay of the claude turn.
        sess.send_with_engine(INTERIM_PROMPT, "codex", Some(CODEX_MODEL), None)
            .await
            .unwrap();
        wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 2).await;
        let codex_id = root_engine_session(&reads, &sid, "codex");
        let rollout = native_record(&state_dir, &sid, "codex", &codex_id);
        assert!(
            rollout.contains(REPLAY_BEGIN),
            "the first codex turn's input carries the full-replay marker"
        );
        assert!(
            rollout.contains(CODEWORD),
            "the replay carries the prior claude turn's content"
        );
        assert!(
            !rollout.contains(BRIDGE_BEGIN),
            "a fresh switch is a replay, never a bridge"
        );
        eprintln!("fresh switch ok: codex thread {codex_id} received the full replay");

        // The restart: drop the whole core - session task, harness, and
        // proxy die with it, the sandbox survives - and adopt the
        // session from disk in a fresh one, restoring engine_sessions
        // and engine_marks from meta.json.
        drop(sess);
        drop(ctx);
        tokio::time::sleep(Duration::from_secs(2)).await;
        let ctx2 = Ctx::builder()
            .config(test_config(&state_dir))
            .build()
            .await
            .unwrap();
        ctx2.adopt_session(&sid).await.unwrap();
        // Adoption reattached the surviving sandbox, not some other
        // container wearing the same session label on the shared daemon.
        let readopted = ctx2
            .registry()
            .binding(&sid)
            .expect("adoption bound the session's sandbox");
        assert_eq!(
            readopted.as_str(),
            sandbox.as_str(),
            "the fresh core adopts the surviving sandbox"
        );
        let sess2 = ctx2.session(&sid).await.unwrap();
        eprintln!("core restarted, session {sid} adopted");

        sess2
            .send_with_engine(RECALL_PROMPT, "claude", Some(claude_model()), None)
            .await
            .unwrap();
        let events = wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 3).await;

        // (a) The stored claude session resumed: the id re-harvested
        // from the switch-back turn's stream is the stored one.
        assert_eq!(
            root_engine_session(&reads, &sid, "claude"),
            claude_id,
            "the switch-back resumes the stored claude session"
        );
        // (b) The prompt carried a bridge: claude's own transcript of
        // that session holds the interim-context marker and never the
        // full-replay marker.
        let transcript = native_record(&state_dir, &sid, "claude", &claude_id);
        assert!(
            transcript.contains(BRIDGE_BEGIN),
            "the switch-back turn's input carries the bridge marker"
        );
        assert!(
            !transcript.contains(REPLAY_BEGIN),
            "the resumed claude session never received a full replay"
        );
        // (c) The turn completed sanely, recalling turn one from the
        // resumed native context - the bridge renders only the interim
        // codex events, so the codeword can come only from claude's own
        // stored session.
        let answer = last_result_text(&events);
        assert!(
            answer.contains(CODEWORD),
            "the resumed session recalls the codeword: {answer:?}"
        );
        assert_eq!(
            engine_switches(&events),
            vec!["codex".to_owned(), "claude".to_owned()],
            "one agent.engine per accepted rebind"
        );
        eprintln!("switch-back ok: session {claude_id} resumed with a bridge, answer {answer:?}");
    })
    .catch_unwind()
    .await;

    destroy_bound_sandboxes(&bound).await;
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
}

const WRITE_PROMPT: &str = "Create the file /workspace/notes.txt containing exactly this \
    single line: alpha-1\nThen reply with exactly: done";

const EDIT_PROMPT: &str = "First use your Read tool to read /workspace/notes.txt, then use \
    your Edit tool to replace alpha-1 with alpha-2 in that file. Then reply with exactly: done";

const READ_PROMPT: &str = "Use your shell tool to run exactly: cat /workspace/notes.txt\n\
    Then reply with only that file's exact single line of text.";

/// A codex root writes workspace state, an
/// interim claude turn edits it underneath the stored thread, and the
/// switch back `exec resume`s that thread - same thread id
/// re-harvested, the bridge in its rollout - completing a turn that
/// reads the changed file. An engine rebind resets effort by design, so
/// the switch-back send pins the model alone.
#[tokio::test]
#[ignore = "requires the local docker daemon plus claude and codex credentials"]
async fn codex_exec_resume_survives_interim_workspace_changes() {
    build_test_image().await;
    let (state, _codex_profile) = seed_state(&LiveEngine::codex()).await;
    seed_engine(state.path(), &LiveEngine::claude()).await;
    let state_dir = state.path().to_owned();
    let reads = FsStore::open(&state_dir).unwrap();

    let ctx = Ctx::builder()
        .config(test_config(&state_dir))
        .build()
        .await
        .unwrap();
    let sess = ctx
        .create_session(switch_spec(
            &["claude", "codex"],
            "codex",
            CODEX_MODEL,
            Some("low"),
            WRITE_PROMPT,
        ))
        .await
        .unwrap();
    let sid = sess.id().to_owned();
    eprintln!("live codex-resume session {sid} created");

    let outcome = AssertUnwindSafe(async {
        wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 1).await;
        let thread = root_engine_session(&reads, &sid, "codex");
        let notes = state_dir
            .join("sessions")
            .join(&sid)
            .join("workspace/notes.txt");
        assert_eq!(
            fs::read_to_string(&notes).unwrap().trim(),
            "alpha-1",
            "turn 1 wrote the workspace file"
        );
        eprintln!("turn 1 done on codex, stored thread {thread}");

        // The interim claude turn modifies the workspace underneath the
        // stored codex thread.
        sess.send_with_engine(EDIT_PROMPT, "claude", Some(claude_model()), None)
            .await
            .unwrap();
        wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 2).await;
        assert_eq!(
            fs::read_to_string(&notes).unwrap().trim(),
            "alpha-2",
            "the interim claude turn changed the workspace"
        );
        eprintln!("interim claude turn edited the workspace");

        sess.send_with_engine(READ_PROMPT, "codex", Some(CODEX_MODEL), None)
            .await
            .unwrap();
        let events = wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 3).await;

        // The stored thread resumed: same id re-harvested, and its own
        // rollout gained the bridge-framed resume turn - a fresh thread
        // would ride a new id and a full replay instead.
        assert_eq!(
            root_engine_session(&reads, &sid, "codex"),
            thread,
            "the switch-back resumes the stored codex thread"
        );
        let rollout = native_record(&state_dir, &sid, "codex", &thread);
        assert!(
            rollout.contains(BRIDGE_BEGIN),
            "the resumed turn's input carries the bridge marker"
        );
        assert!(
            !rollout.contains(REPLAY_BEGIN),
            "the stored thread never received a full replay"
        );
        // The turn completed against the changed workspace and read the
        // new content.
        let answer = last_result_text(&events);
        assert!(
            answer.contains("alpha-2"),
            "the resumed thread reads the changed file: {answer:?}"
        );
        assert_eq!(
            engine_switches(&events),
            vec!["claude".to_owned(), "codex".to_owned()],
            "one agent.engine per accepted rebind"
        );
        eprintln!(
            "codex resume ok: thread {thread} resumed over the edited workspace, answer {answer:?}"
        );
    })
    .catch_unwind()
    .await;

    let killed = sess.kill().await;
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    killed.expect("the session sandbox should be destroyed");
}

const REPEAT_PROMPT: &str = "Say the codeword from earlier in this session once more. Do not \
    run any tools. Reply with just the codeword.";

/// A claude root learns a codeword, and the switch to a watched codex
/// turn delivers the replay through `thread/inject_items`: the record
/// says `inject`, codex recalls the codeword, and the thread's rollout
/// holds the replay. A later codex turn resuming that thread over the
/// app-server recalls it again, and so does a `codex exec resume` of
/// the thread run in the session's sandbox after the session settles.
#[tokio::test]
#[ignore = "requires the local docker daemon plus claude and codex credentials"]
#[expect(
    clippy::too_many_lines,
    reason = "one choreography drives the inject, resume, and exec resume assertions"
)]
async fn a_switch_into_codex_injects_the_replay_and_resumes_recall_it() {
    build_test_image().await;
    let (state, _claude_profile) = seed_state(&LiveEngine::claude()).await;
    seed_engine(state.path(), &LiveEngine::codex()).await;
    let state_dir = state.path().to_owned();
    let reads = FsStore::open(&state_dir).unwrap();

    let ctx = Ctx::builder()
        .config(test_config(&state_dir))
        .build()
        .await
        .unwrap();
    let sess = ctx
        .create_session(switch_spec(
            &["claude", "codex"],
            "claude",
            claude_model(),
            None,
            FACT_PROMPT,
        ))
        .await
        .unwrap();
    let sid = sess.id().to_owned();
    eprintln!("live codex inject session {sid} created");

    let outcome = AssertUnwindSafe(async {
        wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 1).await;
        eprintln!("turn 1 done on claude");

        sess.send_with_engine(RECALL_PROMPT, "codex", Some(CODEX_MODEL), Some("low"))
            .await
            .unwrap();
        let events = wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 2).await;
        assert_carry_delivered(
            &seq_log(&reads, &sid),
            0,
            CarryFraming::Replay,
            0,
            CarryDelivery::Inject,
        );
        let answer = last_result_text(&events);
        assert!(
            answer.contains(CODEWORD),
            "codex recalls the injected codeword: {answer:?}"
        );
        let thread = root_engine_session(&reads, &sid, "codex");
        let rollout = native_record(&state_dir, &sid, "codex", &thread);
        assert!(
            rollout.contains(REPLAY_BEGIN) && rollout.contains(CODEWORD),
            "the thread's rollout holds the injected replay"
        );
        eprintln!("inject ok: thread {thread}, answer {answer:?}");

        // A same-engine turn resumes the thread over the app-server with
        // nothing carried.
        sess.send(REPEAT_PROMPT).await.unwrap();
        let events = wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 3).await;
        assert_eq!(
            root_engine_session(&reads, &sid, "codex"),
            thread,
            "the next codex turn resumes the same thread"
        );
        assert_eq!(carries(&events).len(), 1, "the resume carries nothing");
        let answer = last_result_text(&events);
        assert!(
            answer.contains(CODEWORD),
            "the resumed thread recalls the codeword: {answer:?}"
        );
        eprintln!("app-server resume ok: answer {answer:?}");

        // A `codex exec resume` of the same thread, run directly in the
        // session's sandbox.
        let sandbox = ctx
            .registry()
            .binding(&sid)
            .expect("the session holds its sandbox");
        let driver = DockerDriver::connect().expect("the daemon endpoint should parse");
        let resume = TurnSpec {
            engine_session: Some(thread.clone()),
            agent: "a1".to_owned(),
            prompt: REPEAT_PROMPT.to_owned(),
            model: CODEX_MODEL.to_owned(),
            effort: Some("low".to_owned()),
            max_turns: None,
            max_budget_usd: None,
            tool_timeout_s: 120,
            prologue: None,
            system_prompt_extra: None,
            tools: None,
            settings: None,
            kit: None,
            watched: false,
            carry: None,
            usage_baseline: None,
            native_ask: false,
        };
        let (_, outcome) = run_turn(&driver, &sandbox, &CodexEngine::new(), &resume).await;
        assert_eq!(
            outcome.end,
            Some(TurnEnd::Completed),
            "exec resume succeeds"
        );
        assert_eq!(
            outcome.engine_session.as_deref(),
            Some(thread.as_str()),
            "exec resume re-emits the same thread id"
        );
        let answer = outcome.final_text.unwrap_or_default();
        assert!(
            answer.contains(CODEWORD),
            "exec resume recalls the codeword: {answer:?}"
        );
        eprintln!("exec resume ok: answer {answer:?}");
    })
    .catch_unwind()
    .await;

    let killed = sess.kill().await;
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    killed.expect("the session sandbox should be destroyed");
}

/// A claude root switches to opencode - a fresh session whose prompt
/// carries the full replay, sized at the window configured for the pin
/// model with no fallback mark - and the recalled codeword proves the
/// replay reached the model, opencode's stream naming no prompt text.
/// The switch back resumes the stored claude session with a bridge in
/// its own transcript, and a second switch to opencode resumes the
/// stored opencode session - same id re-harvested, a bridge-sized carry
/// - recalling the codeword from its own resumed context. An engine
/// rebind resets effort by design, so every send pins the model alone.
#[tokio::test]
#[ignore = "requires the local docker daemon, claude credentials, and an OPENROUTER_API_KEY"]
#[expect(
    clippy::too_many_lines,
    reason = "one choreography drives the replay, bridge, and resume assertions"
)]
async fn a_claude_root_switches_into_opencode_and_back_with_a_configured_window() {
    build_test_image().await;
    let (state, _claude_profile) = seed_state(&LiveEngine::claude()).await;
    seed_engine(state.path(), &LiveEngine::opencode()).await;
    let state_dir = state.path().to_owned();
    let reads = FsStore::open(&state_dir).unwrap();

    let mut config = test_config(&state_dir);
    config.engines.insert(
        "opencode".to_owned(),
        EngineConfig {
            windows: BTreeMap::from([(OPENCODE_MODEL.to_owned(), OPENCODE_WINDOW)]),
            ..EngineConfig::default()
        },
    );
    let ctx = Ctx::builder().config(config).build().await.unwrap();
    let sess = ctx
        .create_session(switch_spec(
            &["claude", "opencode"],
            "claude",
            claude_model(),
            None,
            FACT_PROMPT,
        ))
        .await
        .unwrap();
    let sid = sess.id().to_owned();
    eprintln!("live opencode switch session {sid} created");

    let outcome = AssertUnwindSafe(async {
        wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 1).await;
        let claude_id = root_engine_session(&reads, &sid, "claude");
        eprintln!("turn 1 done on claude, stored session {claude_id}");

        // The first switch: a fresh opencode session whose prompt is the
        // full replay of the claude turn, sized at the configured window.
        sess.send_with_engine(RECALL_PROMPT, "opencode", Some(OPENCODE_MODEL), None)
            .await
            .unwrap();
        let events = wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 2).await;
        let opencode_id = root_engine_session(&reads, &sid, "opencode");
        let replay = carries(&events);
        assert_eq!(replay.len(), 1, "one carry per switch: {replay:?}");
        assert_eq!(replay[0].engine, "opencode");
        assert_eq!(
            (replay[0].window, replay[0].fallback),
            (OPENCODE_WINDOW, false),
            "the replay is sized at the configured window, no fallback mark: {:?}",
            replay[0]
        );
        assert!(
            replay[0].tokens > 0 && replay[0].tokens <= replay[0].budget,
            "the replay charges within its budget: {:?}",
            replay[0]
        );
        assert_carry_delivered(
            &seq_log(&reads, &sid),
            0,
            CarryFraming::Replay,
            0,
            CarryDelivery::Prompt,
        );
        let claude_mark = root_engine_mark(&reads, &sid, "claude");
        let answer = last_result_text(&events);
        assert!(
            answer.contains(CODEWORD),
            "the fresh opencode session recalls the codeword only from the replay: {answer:?}"
        );
        eprintln!("fresh switch ok: opencode session {opencode_id} received the replay");

        // The switch back resumes the stored claude session with a
        // bridge over the interim opencode turn.
        sess.send_with_engine(INTERIM_PROMPT, "claude", Some(claude_model()), None)
            .await
            .unwrap();
        wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 3).await;
        assert_eq!(
            root_engine_session(&reads, &sid, "claude"),
            claude_id,
            "the switch-back resumes the stored claude session"
        );
        let transcript = native_record(&state_dir, &sid, "claude", &claude_id);
        assert!(
            transcript.contains(BRIDGE_BEGIN),
            "the switch-back turn's input carries the bridge marker"
        );
        assert!(
            !transcript.contains(REPLAY_BEGIN),
            "the resumed claude session never received a full replay"
        );
        assert_carry_delivered(
            &seq_log(&reads, &sid),
            1,
            CarryFraming::Bridge,
            claude_mark,
            CarryDelivery::Prompt,
        );
        let opencode_mark = root_engine_mark(&reads, &sid, "opencode");
        eprintln!("switch-back ok: claude session {claude_id} resumed with a bridge");

        // The second switch resumes the stored opencode session with a
        // bridge over the interim claude turn.
        sess.send_with_engine(RECALL_PROMPT, "opencode", Some(OPENCODE_MODEL), None)
            .await
            .unwrap();
        let events = wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 4).await;
        assert_eq!(
            root_engine_session(&reads, &sid, "opencode"),
            opencode_id,
            "the second switch resumes the stored opencode session"
        );
        let deliveries = carries(&events);
        assert_eq!(deliveries.len(), 3, "one carry per switch: {deliveries:?}");
        let bridge = &deliveries[2];
        assert_eq!(bridge.engine, "opencode");
        assert_eq!(
            (bridge.window, bridge.fallback),
            (OPENCODE_WINDOW, false),
            "the bridge is sized at the configured window too: {bridge:?}"
        );
        assert_carry_delivered(
            &seq_log(&reads, &sid),
            2,
            CarryFraming::Bridge,
            opencode_mark,
            CarryDelivery::Prompt,
        );
        assert_carry_follows_turn_started(&events);
        let answer = last_result_text(&events);
        assert!(
            answer.contains(CODEWORD),
            "the resumed opencode session recalls the codeword: {answer:?}"
        );
        assert_eq!(
            engine_switches(&events),
            vec![
                "opencode".to_owned(),
                "claude".to_owned(),
                "opencode".to_owned()
            ],
            "one agent.engine per accepted rebind"
        );
        eprintln!(
            "opencode resume ok: session {opencode_id} resumed with a bridge, answer {answer:?}"
        );
    })
    .catch_unwind()
    .await;

    let killed = sess.kill().await;
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    killed.expect("the session sandbox should be destroyed");
}

/// What the failing command prints: the rot13 of the text its command
/// line names, so only the output tail carries it.
const TAIL_MARKER: &str = "pgk-gnvy-7731";

const FAIL_PROMPT: &str = "Use your shell tool to run exactly this one command, which is \
    expected to fail: sh -c 'echo ctx-tail-7731 | tr a-z n-za-m; exit 3'\n\
    Do not run anything else or retry. Then reply with exactly one word: done";

const TAIL_RECALL_PROMPT: &str = "A shell command in the inherited context failed. What text \
    did it print? Do not run any tools. Reply with just that text.";

/// Whether one file under the tree holds every needle as bytes.
fn tree_holds(dir: &Path, needles: &[&str]) -> bool {
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let path = entry.path();
        if path.is_dir() {
            return tree_holds(&path, needles);
        }
        fs::read(&path).is_ok_and(|bytes| {
            needles.iter().all(|needle| {
                bytes
                    .windows(needle.len())
                    .any(|window| window == needle.as_bytes())
            })
        })
    })
}

/// A codex root runs one failing command, and a switch to opencode
/// carries that command's output tail: the create stores the default
/// `failed-tail` policy, the bash call finishes failed with its exit
/// code, the replay rides the prompt with no tail dropped, opencode's
/// own session store under the session's engine state holds the tail,
/// and the model answers with output only the tail carries.
#[tokio::test]
#[ignore = "requires the local docker daemon, codex credentials, and an OPENROUTER_API_KEY"]
#[expect(
    clippy::too_many_lines,
    reason = "one choreography drives the failed call, carry, and recall assertions"
)]
async fn a_codex_failed_command_tail_reaches_an_opencode_switch() {
    build_test_image().await;
    let (state, _codex_profile) = seed_state(&LiveEngine::codex()).await;
    seed_engine(state.path(), &LiveEngine::opencode()).await;
    let state_dir = state.path().to_owned();
    let reads = FsStore::open(&state_dir).unwrap();

    let mut config = test_config(&state_dir);
    config.engines.insert(
        "opencode".to_owned(),
        EngineConfig {
            windows: BTreeMap::from([(OPENCODE_MODEL.to_owned(), OPENCODE_WINDOW)]),
            ..EngineConfig::default()
        },
    );
    let ctx = Ctx::builder().config(config).build().await.unwrap();
    let sess = ctx
        .create_session(switch_spec(
            &["codex", "opencode"],
            "codex",
            CODEX_MODEL,
            Some("low"),
            FAIL_PROMPT,
        ))
        .await
        .unwrap();
    let sid = sess.id().to_owned();
    eprintln!("live output-tail session {sid} created");

    let outcome = AssertUnwindSafe(async {
        assert_eq!(
            reads
                .read_meta(&sid)
                .unwrap()
                .config
                .policies
                .and_then(|p| p.carry_output),
            Some(CarryOutput::FailedTail),
            "a create without the field stores failed-tail"
        );

        let events = wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 1).await;
        let call_id = events
            .iter()
            .find_map(|e| match e {
                Event::ToolStarted(t) if t.tool == "bash" => Some(t.call_id.clone()),
                _ => None,
            })
            .expect("the codex turn ran a bash call");
        let finished = events
            .iter()
            .find_map(|e| match e {
                Event::ToolFinished(f) if f.call_id == call_id => Some(f.clone()),
                _ => None,
            })
            .expect("the bash call finished");
        let exit_code = finished
            .result
            .as_ref()
            .and_then(|r| r.get("exit_code"))
            .and_then(serde_json::Value::as_i64);
        assert_eq!(
            (finished.ok, exit_code),
            (false, Some(3)),
            "the bash call failed with its exit code: {finished:?}"
        );
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, Event::AgentText(t) if t.text.contains(TAIL_MARKER))),
            "the codex reply leaves the output to the tail"
        );
        eprintln!("turn 1 done on codex: {finished:?}");

        sess.send_with_engine(TAIL_RECALL_PROMPT, "opencode", Some(OPENCODE_MODEL), None)
            .await
            .unwrap();
        let events = wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 2).await;
        let replay = carries(&events);
        assert_eq!(replay.len(), 1, "one carry per switch: {replay:?}");
        assert_eq!(replay[0].engine, "opencode");
        assert_eq!(
            replay[0].elision.output_tails_dropped, 0,
            "the replay keeps the tail: {:?}",
            replay[0]
        );
        assert_carry_delivered(
            &seq_log(&reads, &sid),
            0,
            CarryFraming::Replay,
            0,
            CarryDelivery::Prompt,
        );
        let opencode_state = state_dir
            .join("sessions")
            .join(&sid)
            .join("engine")
            .join("opencode");
        assert!(
            tree_holds(&opencode_state, &["[output tail]", TAIL_MARKER]),
            "opencode's session store holds the prompt's output tail"
        );
        let answer = last_result_text(&events);
        assert!(
            answer.contains(TAIL_MARKER),
            "the opencode session answers from the output tail: {answer:?}"
        );
        eprintln!("output tail ok: carry {:?}, answer {answer:?}", replay[0]);
    })
    .catch_unwind()
    .await;

    let killed = sess.kill().await;
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    killed.expect("the session sandbox should be destroyed");
}

const HISTORY_CODEWORD: &str = "quartz-heron-58";

/// The `carry_budget` fraction of the codex usable window: a few hundred
/// tokens, under the padded first input and above the structural floor.
const SMALL_CARRY_BUDGET: f64 = 0.002;

const HISTORY_RECALL_PROMPT: &str = "The codeword in your inherited context was cut when the \
    transcript was shortened. Run the ctx history command named there to find it, then reply \
    with just the codeword.";

/// A first prompt whose codeword sits between two padding blocks, so a
/// carry that trims the message keeps only instructions at its head and
/// tail.
fn padded_fact_prompt() -> String {
    let padding = |block: char| {
        (1..=30)
            .map(|i| format!("Filler line {block}{i:02} holds nothing to remember.\n"))
            .collect::<Vec<_>>()
            .concat()
    };
    format!(
        "Reply with exactly one word: noted. Do not run any tools.\n{}\
         The codeword is {HISTORY_CODEWORD}.\n{}\
         Do not run any tools. Reply with exactly one word: noted",
        padding('a'),
        padding('b'),
    )
}

/// An opencode root receives a codeword only inside a long first input,
/// and a switch to codex under a small `carry_budget` trims that input
/// to its head and tail: the carry records the trim, codex's rollout
/// shows the replay opening with the `ctx history` pointer and lacking
/// the codeword, and codex runs that command and answers with the
/// codeword it read back from its own log.
#[tokio::test]
#[ignore = "requires the local docker daemon, codex credentials, and an OPENROUTER_API_KEY"]
#[expect(
    clippy::too_many_lines,
    reason = "one choreography drives the elided carry, pointer, and history read assertions"
)]
async fn an_elided_carry_sends_codex_to_ctx_history_for_the_cut_codeword() {
    build_test_image().await;
    let (state, _opencode_profile) = seed_state(&LiveEngine::opencode()).await;
    seed_engine(state.path(), &LiveEngine::codex()).await;
    let state_dir = state.path().to_owned();
    let reads = FsStore::open(&state_dir).unwrap();

    let ctx = Ctx::builder()
        .config(test_config(&state_dir))
        .build()
        .await
        .unwrap();
    let mut spec = switch_spec(
        &["opencode", "codex"],
        "opencode",
        OPENCODE_MODEL,
        None,
        &padded_fact_prompt(),
    );
    spec.policies = Some(Policies {
        carry_budget: SMALL_CARRY_BUDGET,
        ..Policies::default()
    });
    let sess = ctx.create_session(spec).await.unwrap();
    let sid = sess.id().to_owned();
    eprintln!("live history-pointer session {sid} created");

    let outcome = AssertUnwindSafe(async {
        let events = wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 1).await;
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, Event::AgentText(t) if t.text.contains(HISTORY_CODEWORD))),
            "the opencode reply leaves the codeword to the input"
        );
        eprintln!("turn 1 done on opencode: {:?}", last_result_text(&events));

        sess.send_with_engine(HISTORY_RECALL_PROMPT, "codex", Some(CODEX_MODEL), None)
            .await
            .unwrap();
        let events = wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 2).await;
        let replay = carries(&events);
        assert_eq!(replay.len(), 1, "one carry per switch: {replay:?}");
        let carry = &replay[0];
        eprintln!("carry: {carry:?}");
        assert_eq!(carry.engine, "codex");
        assert_ne!(
            carry.elision,
            CarryElision::default(),
            "the carry elided part of the history: {carry:?}"
        );
        assert!(
            carry.elision.messages_trimmed >= 1
                && carry.elision.trimmed_bytes > 0
                && !carry.elision.floor_overrun,
            "the padded input was trimmed above the structural floor: {carry:?}"
        );
        assert!(
            carry.tokens <= carry.budget,
            "the carry charges within its budget: {carry:?}"
        );
        assert_carry_delivered(
            &seq_log(&reads, &sid),
            0,
            CarryFraming::Replay,
            0,
            CarryDelivery::Inject,
        );
        let through = carry.through.unwrap();

        // The rollout holds what codex received: the replay opens with
        // the pointer at the carry's own range, and no line carrying the
        // replay holds the codeword.
        let codex_id = root_engine_session(&reads, &sid, "codex");
        let rollout = native_record(&state_dir, &sid, "codex", &codex_id);
        let pointer = format!(
            "Parts of this transcript were shortened to fit. Read the full record, tool results \
             included, with: ctx history --after 0 --through {through}"
        );
        assert!(
            rollout.contains(&pointer),
            "the codex input carries the history pointer: {pointer}"
        );
        let prompt_lines: Vec<&str> = rollout
            .lines()
            .filter(|line| line.contains(REPLAY_BEGIN))
            .collect();
        assert!(
            !prompt_lines.is_empty()
                && prompt_lines
                    .iter()
                    .all(|line| !line.contains(HISTORY_CODEWORD)),
            "the replay reached codex without the codeword"
        );

        let history_calls: Vec<(String, String)> = events
            .iter()
            .filter_map(|e| match e {
                Event::ToolStarted(t) if t.tool == "bash" => t.args["command"]
                    .as_str()
                    .filter(|c| c.contains("ctx history"))
                    .map(|c| (t.call_id.clone(), c.to_owned())),
                _ => None,
            })
            .collect();
        assert!(
            !history_calls.is_empty(),
            "the codex turn ran ctx history through its shell tool"
        );
        let mut succeeded = false;
        for (call_id, command) in &history_calls {
            let done = events.iter().find_map(|e| match e {
                Event::ToolFinished(f) if &f.call_id == call_id => Some(f),
                _ => None,
            });
            eprintln!("history call {command:?} finished {done:?}");
            succeeded |= done.is_some_and(|f| f.ok);
        }
        assert!(succeeded, "a ctx history call succeeded: {history_calls:?}");

        let answer = last_result_text(&events);
        assert!(
            answer.contains(HISTORY_CODEWORD),
            "codex answers with the codeword read back through ctx history: {answer:?}"
        );
        assert_eq!(
            engine_switches(&events),
            vec!["codex".to_owned()],
            "one agent.engine per accepted rebind"
        );
        eprintln!("history pointer ok: answer {answer:?}");
    })
    .catch_unwind()
    .await;

    let killed = sess.kill().await;
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    killed.expect("the session sandbox should be destroyed");
}

const GROK_MODEL: &str = "grok-4.5";

/// The pin's catalog context window, the figure the grok adapter
/// reports for every model.
const GROK_WINDOW: u64 = 500_000;

/// A claude root switches to grok - a fresh session whose prompt
/// carries the full replay, sized at the catalog window with no
/// fallback mark - and the recalled codeword proves the replay reached
/// the model, grok's stream naming no prompt text. The switch back
/// resumes the stored claude session with a bridge in its own
/// transcript, and a second switch to grok resumes the stored grok
/// session - same id re-harvested, a bridge-sized carry - recalling
/// the codeword from its own resumed context. An engine rebind resets
/// effort by design, so every send pins the model alone.
#[tokio::test]
#[ignore = "requires the local docker daemon, claude credentials, and a GROK_LIVE_AUTH_FILE credential"]
#[expect(
    clippy::too_many_lines,
    reason = "one choreography drives the replay, bridge, and resume assertions"
)]
async fn a_claude_root_switches_into_grok_and_back_at_the_catalog_window() {
    build_test_image().await;
    let (state, _claude_profile) = seed_state(&LiveEngine::claude()).await;
    seed_engine(state.path(), &LiveEngine::grok()).await;
    let state_dir = state.path().to_owned();
    let reads = FsStore::open(&state_dir).unwrap();

    let ctx = Ctx::builder()
        .config(test_config(&state_dir))
        .build()
        .await
        .unwrap();
    let sess = ctx
        .create_session(switch_spec(
            &["claude", "grok"],
            "claude",
            claude_model(),
            None,
            FACT_PROMPT,
        ))
        .await
        .unwrap();
    let sid = sess.id().to_owned();
    eprintln!("live grok switch session {sid} created");

    let outcome = AssertUnwindSafe(async {
        wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 1).await;
        let claude_id = root_engine_session(&reads, &sid, "claude");
        eprintln!("turn 1 done on claude, stored session {claude_id}");

        // The first switch: a fresh grok session whose prompt is the
        // full replay of the claude turn, sized at the catalog window.
        sess.send_with_engine(RECALL_PROMPT, "grok", Some(GROK_MODEL), None)
            .await
            .unwrap();
        let events = wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 2).await;
        let grok_id = root_engine_session(&reads, &sid, "grok");
        let replay = carries(&events);
        assert_eq!(replay.len(), 1, "one carry per switch: {replay:?}");
        assert_eq!(replay[0].engine, "grok");
        assert_eq!(
            (replay[0].window, replay[0].fallback),
            (GROK_WINDOW, false),
            "the replay is sized at the catalog window, no fallback mark: {:?}",
            replay[0]
        );
        assert!(
            replay[0].tokens > 0 && replay[0].tokens <= replay[0].budget,
            "the replay charges within its budget: {:?}",
            replay[0]
        );
        assert_carry_delivered(
            &seq_log(&reads, &sid),
            0,
            CarryFraming::Replay,
            0,
            CarryDelivery::Prompt,
        );
        let claude_mark = root_engine_mark(&reads, &sid, "claude");
        let answer = last_result_text(&events);
        assert!(
            answer.contains(CODEWORD),
            "the fresh grok session recalls the codeword only from the replay: {answer:?}"
        );
        eprintln!("fresh switch ok: grok session {grok_id} received the replay");

        // The switch back resumes the stored claude session with a
        // bridge over the interim grok turn.
        sess.send_with_engine(INTERIM_PROMPT, "claude", Some(claude_model()), None)
            .await
            .unwrap();
        wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 3).await;
        assert_eq!(
            root_engine_session(&reads, &sid, "claude"),
            claude_id,
            "the switch-back resumes the stored claude session"
        );
        let transcript = native_record(&state_dir, &sid, "claude", &claude_id);
        assert!(
            transcript.contains(BRIDGE_BEGIN),
            "the switch-back turn's input carries the bridge marker"
        );
        assert!(
            !transcript.contains(REPLAY_BEGIN),
            "the resumed claude session never received a full replay"
        );
        assert_carry_delivered(
            &seq_log(&reads, &sid),
            1,
            CarryFraming::Bridge,
            claude_mark,
            CarryDelivery::Prompt,
        );
        let grok_mark = root_engine_mark(&reads, &sid, "grok");
        eprintln!("switch-back ok: claude session {claude_id} resumed with a bridge");

        // The second switch resumes the stored grok session with a
        // bridge over the interim claude turn.
        sess.send_with_engine(RECALL_PROMPT, "grok", Some(GROK_MODEL), None)
            .await
            .unwrap();
        let events = wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 4).await;
        assert_eq!(
            root_engine_session(&reads, &sid, "grok"),
            grok_id,
            "the second switch resumes the stored grok session"
        );
        let deliveries = carries(&events);
        assert_eq!(deliveries.len(), 3, "one carry per switch: {deliveries:?}");
        let bridge = &deliveries[2];
        assert_eq!(bridge.engine, "grok");
        assert_eq!(
            (bridge.window, bridge.fallback),
            (GROK_WINDOW, false),
            "the bridge is sized at the catalog window too: {bridge:?}"
        );
        assert_carry_delivered(
            &seq_log(&reads, &sid),
            2,
            CarryFraming::Bridge,
            grok_mark,
            CarryDelivery::Prompt,
        );
        assert_carry_follows_turn_started(&events);
        let answer = last_result_text(&events);
        assert!(
            answer.contains(CODEWORD),
            "the resumed grok session recalls the codeword: {answer:?}"
        );
        assert_eq!(
            engine_switches(&events),
            vec!["grok".to_owned(), "claude".to_owned(), "grok".to_owned()],
            "one agent.engine per accepted rebind"
        );
        eprintln!("grok resume ok: session {grok_id} resumed with a bridge, answer {answer:?}");
    })
    .catch_unwind()
    .await;

    let killed = sess.kill().await;
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    killed.expect("the session sandbox should be destroyed");
}

const SLOW_PROMPT: &str = "Use your shell tool to run exactly this one command: sleep 20\n\
    Do not run anything else. Then reply with exactly one word: done";

const ALPHA_PROMPT: &str = "Do not run any tools. Reply with exactly one word: alpha";

const BRAVO_PROMPT: &str = "Do not run any tools. Reply with exactly one word: bravo";

/// Each root turn as `(engine, inputs)`: the engine the root ran on at
/// its `turn.started`, tracked from its start and `agent.engine` events,
/// and the turn's listed input seqs.
fn root_turn_engines(log: &[(u64, Event)]) -> Vec<(String, Option<Vec<u64>>)> {
    let mut engine = String::new();
    let mut turns = Vec::new();
    for (_, event) in log {
        match event {
            Event::AgentStarted(s) if s.agent_id == "a1" => engine.clone_from(&s.engine),
            Event::AgentEngine(e) if e.agent_id == "a1" => engine.clone_from(&e.engine),
            Event::TurnStarted(t) if t.agent_id == "a1" => {
                turns.push((engine.clone(), t.inputs.clone()));
            }
            _ => {}
        }
    }
    turns
}

/// The seq of the root's `agent.input` row carrying the text.
fn input_row(log: &[(u64, Event)], text: &str) -> u64 {
    log.iter()
        .find_map(|(seq, e)| match e {
            Event::AgentInput(i) if i.agent_id == "a1" && i.text == text => Some(*seq),
            _ => None,
        })
        .unwrap()
}

/// A codex root runs a slow command while two sends queue behind it, the
/// first bound to opencode and the second back to codex: the sends run
/// in accept order, one turn each on its own engine, every turn listing
/// exactly the `agent.input` row it drains, and the opencode turn's
/// prompt never holds the codex-bound send.
#[tokio::test]
#[ignore = "requires the local docker daemon, codex credentials, and an OPENROUTER_API_KEY"]
#[expect(
    clippy::too_many_lines,
    reason = "one choreography drives the queued sends, turn order, and input listing assertions"
)]
async fn differently_bound_sends_behind_a_codex_turn_run_on_their_own_engines() {
    build_test_image().await;
    let (state, _codex_profile) = seed_state(&LiveEngine::codex()).await;
    seed_engine(state.path(), &LiveEngine::opencode()).await;
    let state_dir = state.path().to_owned();
    let reads = FsStore::open(&state_dir).unwrap();

    let mut config = test_config(&state_dir);
    config.engines.insert(
        "opencode".to_owned(),
        EngineConfig {
            windows: BTreeMap::from([(OPENCODE_MODEL.to_owned(), OPENCODE_WINDOW)]),
            ..EngineConfig::default()
        },
    );
    let ctx = Ctx::builder().config(config).build().await.unwrap();
    let sess = ctx
        .create_session(switch_spec(
            &["codex", "opencode"],
            "codex",
            CODEX_MODEL,
            Some("low"),
            SLOW_PROMPT,
        ))
        .await
        .unwrap();
    let sid = sess.id().to_owned();
    eprintln!("live queued-bindings session {sid} created");

    let outcome = AssertUnwindSafe(async {
        // Both sends land while the codex turn's command still runs.
        wait_until(&reads, &sid, STAGE_WAIT, |events| {
            events
                .iter()
                .any(|e| matches!(e, Event::ToolStarted(t) if t.tool == "bash"))
        })
        .await;
        sess.send_with_engine(ALPHA_PROMPT, "opencode", Some(OPENCODE_MODEL), None)
            .await
            .unwrap();
        sess.send_with_engine(BRAVO_PROMPT, "codex", Some(CODEX_MODEL), Some("low"))
            .await
            .unwrap();
        let queued = seq_log(&reads, &sid);
        assert_eq!(
            root_turn_engines(&queued).len(),
            1,
            "both sends queued behind the running turn"
        );

        // The queued sends keep the session busy, so it completes once,
        // after the third turn.
        let events = wait_until(&reads, &sid, STAGE_WAIT, |events| {
            let third = events
                .iter()
                .enumerate()
                .filter(|(_, e)| matches!(e, Event::TurnStarted(t) if t.agent_id == "a1"))
                .nth(2)
                .map(|(i, _)| i);
            third.is_some_and(|third| completions(&events[third..]) >= 1)
        })
        .await;
        assert_eq!(
            completions(&events),
            1,
            "one completion for the three turns"
        );
        let log = seq_log(&reads, &sid);
        assert_eq!(
            root_turn_engines(&log),
            vec![
                ("codex".to_owned(), Some(vec![input_row(&log, SLOW_PROMPT)])),
                (
                    "opencode".to_owned(),
                    Some(vec![input_row(&log, ALPHA_PROMPT)])
                ),
                (
                    "codex".to_owned(),
                    Some(vec![input_row(&log, BRAVO_PROMPT)])
                ),
            ],
            "each send runs its own turn on its own engine, listing its own row"
        );
        assert_eq!(
            engine_switches(&events),
            vec!["opencode".to_owned(), "codex".to_owned()],
            "one agent.engine per applied binding"
        );
        let bound = log
            .iter()
            .find_map(|(_, e)| match e {
                Event::AgentInput(i) if i.text == BRAVO_PROMPT => Some(i.clone()),
                _ => None,
            })
            .unwrap();
        assert_eq!(
            (
                bound.engine.as_deref(),
                bound.model.as_deref(),
                bound.effort.as_deref()
            ),
            (Some("codex"), Some(CODEX_MODEL), Some("low")),
            "the bound row records its binding"
        );
        assert_carry_follows_turn_started(&events);

        let opencode_state = state_dir
            .join("sessions")
            .join(&sid)
            .join("engine")
            .join("opencode");
        assert!(
            tree_holds(&opencode_state, &["word: alpha"]),
            "opencode's session store holds its own send"
        );
        assert!(
            !tree_holds(&opencode_state, &["word: bravo"]),
            "the opencode turn never received the codex-bound send"
        );
        // The codex turn resumes its stored thread with a bridge over
        // the opencode turn; the bridge never reads the turn's own send
        // as prior work, and the send reaches the thread once, as a user
        // message of its own.
        let codex_id = root_engine_session(&reads, &sid, "codex");
        let rollout = native_record(&state_dir, &sid, "codex", &codex_id);
        let bridged: Vec<&str> = rollout
            .lines()
            .filter(|line| line.contains(BRIDGE_BEGIN))
            .collect();
        assert!(
            !bridged.is_empty() && bridged.iter().all(|line| !line.contains("word: bravo")),
            "the bridge holds no copy of the codex turn's own send"
        );
        let sends = rollout
            .lines()
            .filter(|line| !line.contains(BRIDGE_BEGIN))
            .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
            .filter(|record| {
                record["type"] == "response_item"
                    && record["payload"]["type"] == "message"
                    && record["payload"]["role"] == "user"
                    && record["payload"]["content"]
                        .to_string()
                        .contains("word: bravo")
            })
            .count();
        assert_eq!(
            sends, 1,
            "one user message outside the bridge holds the send"
        );
        eprintln!(
            "queued bindings ok: answers {:?}",
            events
                .iter()
                .filter_map(|e| match e {
                    Event::SessionResult(r) => Some(r.text.clone()),
                    _ => None,
                })
                .collect::<Vec<_>>()
        );
    })
    .catch_unwind()
    .await;

    let killed = sess.kill().await;
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    killed.expect("the session sandbox should be destroyed");
}

/// The root runs a slow command on `from`, and a send bound to `to`
/// with `restart` switches mid-turn: the running turn settles as
/// interrupted, `agent.engine` names `to` before the next
/// `turn.started`, the replay carry is delivered, the new turn lists
/// only the restart send, and `to` answers it.
#[expect(
    clippy::too_many_lines,
    reason = "one choreography drives the restart, turn order, carry, and answer assertions"
)]
async fn restart_switches_the_running_turn(
    (from, from_model, from_effort): (&LiveEngine, &str, Option<&str>),
    (to, to_model, to_effort): (&LiveEngine, &str, Option<&str>),
    slow_prompt: &str,
) {
    build_test_image().await;
    let (state, _from_profile) = seed_state(from).await;
    seed_engine(state.path(), to).await;
    let state_dir = state.path().to_owned();
    let reads = FsStore::open(&state_dir).unwrap();

    let mut config = test_config(&state_dir);
    if to.id == "opencode" {
        config.engines.insert(
            "opencode".to_owned(),
            EngineConfig {
                windows: BTreeMap::from([(OPENCODE_MODEL.to_owned(), OPENCODE_WINDOW)]),
                ..EngineConfig::default()
            },
        );
    }
    let ctx = Ctx::builder().config(config).build().await.unwrap();
    let sess = ctx
        .create_session(switch_spec(
            &[from.id, to.id],
            from.id,
            from_model,
            from_effort,
            slow_prompt,
        ))
        .await
        .unwrap();
    let sid = sess.id().to_owned();
    eprintln!(
        "live {} -> {} restart-switch session {sid} created",
        from.id, to.id
    );

    let outcome = AssertUnwindSafe(async {
        wait_until(&reads, &sid, STAGE_WAIT, |events| {
            events
                .iter()
                .any(|e| matches!(e, Event::ToolStarted(t) if t.agent_id == "a1"))
        })
        .await;
        let interrupted = ctx
            .manager()
            .send(
                &sid,
                None,
                ALPHA_PROMPT,
                Some(to_model),
                to_effort,
                Some(to.id),
                true,
                true,
            )
            .await
            .unwrap();
        assert!(interrupted, "the running turn was cut");

        // The session completes once, when the restart turn ends with
        // nothing queued.
        let events = wait_until(&reads, &sid, STAGE_WAIT, |events| {
            nth_turn_start(events, "a1", 1).is_some_and(|next| completions(&events[next..]) >= 1)
        })
        .await;
        let next = nth_turn_start(&events, "a1", 1).unwrap();
        assert_eq!(
            completions(&events),
            1,
            "the interrupted turn completes nothing"
        );
        let cut = events
            .iter()
            .position(|e| matches!(e, Event::TurnInterrupted(t) if t.agent_id == "a1"))
            .expect("the running turn settles as interrupted");
        let switched = events
            .iter()
            .position(|e| matches!(e, Event::AgentEngine(s) if s.engine == to.id))
            .expect("the binding applies at the drain");
        assert!(
            cut < switched && switched < next,
            "interrupt {cut}, switch {switched}, next turn {next}"
        );
        assert!(
            !events.iter().any(|e| matches!(e, Event::EngineDied(_))),
            "the interrupt is not an engine death"
        );
        assert_eq!(engine_switches(&events), vec![to.id.to_owned()]);

        // A codex turn runs watched under the default context budget,
        // so its carry goes in by inject.
        let delivery = if to.id == "codex" {
            CarryDelivery::Inject
        } else {
            CarryDelivery::Prompt
        };
        let log = seq_log(&reads, &sid);
        assert_carry_delivered(&log, 0, CarryFraming::Replay, 0, delivery);
        assert_eq!(
            root_turn_engines(&log),
            vec![
                (from.id.to_owned(), Some(vec![input_row(&log, slow_prompt)])),
                (to.id.to_owned(), Some(vec![input_row(&log, ALPHA_PROMPT)])),
            ],
            "the interrupted input stays consumed by its own turn"
        );
        let answer = last_result_text(&events);
        assert!(
            answer.to_lowercase().contains("alpha"),
            "{} answers the restart send: {answer:?}",
            to.id
        );
        eprintln!("restart switch ok: answer {answer:?}");
    })
    .catch_unwind()
    .await;

    let killed = sess.kill().await;
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    killed.expect("the session sandbox should be destroyed");
}

/// A running codex turn switches to opencode through a restart send.
#[tokio::test]
#[ignore = "requires the local docker daemon, codex credentials, and an OPENROUTER_API_KEY"]
async fn a_restart_send_switches_a_running_codex_turn_to_opencode() {
    restart_switches_the_running_turn(
        (&LiveEngine::codex(), CODEX_MODEL, Some("low")),
        (&LiveEngine::opencode(), OPENCODE_MODEL, None),
        SLOW_PROMPT,
    )
    .await;
}

const CLAUDE_SLOW_PROMPT: &str = "Use the Bash tool to run exactly this one command: sleep 20\n\
    Do not run anything else. Then reply with exactly one word: done";

/// A running claude turn switches to codex through a restart send.
#[tokio::test]
#[ignore = "requires the local docker daemon plus claude and codex credentials"]
async fn a_restart_send_switches_a_running_claude_turn_to_codex() {
    restart_switches_the_running_turn(
        (&LiveEngine::claude(), claude_model(), None),
        (&LiveEngine::codex(), CODEX_MODEL, Some("low")),
        CLAUDE_SLOW_PROMPT,
    )
    .await;
}
