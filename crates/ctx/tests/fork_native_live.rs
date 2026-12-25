//! Live native-fork tests, ignored by default: a two-turn parent forks
//! at its newest boundary, the fork reports the native mechanism, and
//! its first turn resumes the planted transcript carry-free - recalling
//! prefix-only content without any replay delivery. One such test per
//! engine with a native path, claude and codex; on claude a further
//! test checks that the fork's first turn settles its own usage only.
//!
//! Run explicitly (needs claude auth, a logged-in host codex for the
//! codex test, and the sandbox image build context):
//! `cargo test -p ctx --test fork_native_live -- --ignored --test-threads 1`
//!
//! Claude auth is a logged-in host claude, or an Anthropic-compatible
//! proxy named by `CTX_LIVE_CLAUDE_AUTH_TOKEN` and
//! `CTX_LIVE_CLAUDE_BASE_URL`; `CTX_LIVE_CLAUDE_MODEL` replaces the
//! `claude-sonnet-5-5` pin.
//!
//! The test builds only the dedicated `ctx-sandbox-test:latest` tag,
//! creates only containers labeled with its own session ids, and
//! removes them even when an assertion fails. Credentials are copied as
//! opaque bytes; their contents are never read or printed.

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

use ctx::config::{Config, SandboxConfig};
use ctx::engine::TurnUsage;
use ctx::sandbox::{DockerDriver, SandboxDriver, SandboxId};
use ctx::store::{ForkAnchor, FsStore, Store};
use ctx::wire::{Event, ForkMechanism, ForkWorkspace};
use ctx::{Ctx, ForkSpec, Session, SessionSpec};
use futures_util::FutureExt;
use serde_json::Value;

#[path = "common/credentials.rs"]
mod common_credentials;
#[path = "common/events.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_events;
#[path = "common/exec.rs"]
mod common_exec;
#[path = "common/image.rs"]
mod common_image;
#[path = "common/live.rs"]
#[expect(
    dead_code,
    reason = "this binary uses only the image and profile seeding helpers"
)]
mod common_live;
#[path = "common/sandbox.rs"]
#[expect(dead_code, reason = "this binary creates no sandboxes of its own")]
mod common_sandbox;
#[path = "common/shim.rs"]
#[expect(dead_code, reason = "this binary uses only the shim builder")]
mod common_shim;
use common_events::completions;
use common_image::TEST_TAG;
use common_live::{
    CODEX_MODEL, LiveEngine, build_test_image, claude_model, seed_state, wait_until,
};

/// How long one stage may take; each is at most a couple of cheap-model
/// turns.
const STAGE_WAIT: Duration = Duration::from_mins(5);

const CODEX_EFFORT: &str = "low";

const REPLAY_BEGIN: &str = "=== begin inherited context ===";

const CODEWORD: &str = "ember-lantern-42";

const FACT_PROMPT: &str = "Remember this codeword for later in this session: ember-lantern-42\n\
    Do not run any tools. Reply with exactly: noted";

const INTERIM_PROMPT: &str = "Do not run any tools. Reply with exactly: ok";

const RECALL_PROMPT: &str = "What is the codeword from earlier in this session? Do not run \
    any tools. Reply with just the codeword.";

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

fn claude_spec(prompt: &str) -> SessionSpec {
    SessionSpec {
        engine: "claude".to_owned(),
        model: Some(claude_model().to_owned()),
        prompt: prompt.to_owned(),
        profiles: BTreeMap::from([("claude".to_owned(), "default".to_owned())]),
        ..SessionSpec::default()
    }
}

fn codex_spec(prompt: &str) -> SessionSpec {
    SessionSpec {
        engine: "codex".to_owned(),
        model: Some(CODEX_MODEL.to_owned()),
        effort: Some(CODEX_EFFORT.to_owned()),
        prompt: prompt.to_owned(),
        profiles: BTreeMap::from([("codex".to_owned(), "default".to_owned())]),
        ..SessionSpec::default()
    }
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

/// Polls the meta projection until the root agent's newest anchor
/// carries the native extension, returning the anchors.
async fn wait_native_anchor(store: &FsStore, sid: &str, n: usize) -> Vec<ForkAnchor> {
    let deadline = tokio::time::Instant::now() + STAGE_WAIT;
    loop {
        let anchors = store.read_meta(sid).unwrap().agents["a1"].anchors.clone();
        if anchors.len() >= n && anchors.last().unwrap().native_session.is_some() {
            return anchors;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for a native anchor; got {anchors:#?}"
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

/// Runs the seeded parent's interim turn and returns its anchors once
/// two turns settled and the newest carries the native extension.
async fn settle_two_turns(
    ctx: &Ctx,
    reads: &FsStore,
    parent: &Session,
    bound: &Mutex<Vec<SandboxId>>,
) -> Vec<ForkAnchor> {
    let sid = parent.id().to_owned();
    track_binding(ctx, &sid, bound).await;
    wait_until(reads, &sid, STAGE_WAIT, |events| completions(events) >= 1).await;
    parent.send(INTERIM_PROMPT).await.unwrap();
    wait_until(reads, &sid, STAGE_WAIT, |events| completions(events) >= 2).await;
    wait_native_anchor(reads, &sid, 2).await
}

/// Waits for a session's sandbox binding and records it for cleanup.
async fn track_binding(ctx: &Ctx, sid: &str, bound: &Mutex<Vec<SandboxId>>) {
    let deadline = tokio::time::Instant::now() + STAGE_WAIT;
    loop {
        if let Some(id) = ctx.registry().binding(sid) {
            bound.lock().unwrap().push(id);
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for the session's sandbox binding"
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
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

/// The session totals the newest claude `result` line in a session's
/// raw logs reports: input counts every input-side field of every
/// `modelUsage` entry, its cached part is present once one entry has a
/// cache read, cost is `total_cost_usd`.
fn raw_reported_totals(state_dir: &Path, sid: &str) -> TurnUsage {
    let dir = state_dir.join("sessions").join(sid).join("raw");
    let mut turns: Vec<_> = fs::read_dir(&dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    turns.sort();
    let result = turns
        .iter()
        .flat_map(|path| {
            fs::read_to_string(path)
                .unwrap()
                .lines()
                .filter_map(|line| serde_json::from_str::<Value>(line).ok())
                .filter(|record| record["type"] == "result")
                .collect::<Vec<_>>()
        })
        .last()
        .expect("the raw log holds a result line");
    let models = result["modelUsage"].as_object().unwrap().values();
    let field = |entry: &Value, key: &str| entry[key].as_u64().unwrap_or(0);
    TurnUsage {
        input_tokens: models
            .clone()
            .map(|m| {
                field(m, "inputTokens")
                    + field(m, "cacheReadInputTokens")
                    + field(m, "cacheCreationInputTokens")
            })
            .sum(),
        cached_input_tokens: models
            .clone()
            .filter_map(|m| m["cacheReadInputTokens"].as_u64())
            .reduce(|a, b| a + b),
        output_tokens: models.map(|m| field(m, "outputTokens")).sum(),
        cost_usd: result["total_cost_usd"].as_f64(),
    }
}

/// The newest `usage` event the session's root agent settled.
fn last_usage(events: &[Event]) -> TurnUsage {
    events
        .iter()
        .rev()
        .find_map(|e| match e {
            Event::Usage(u) if u.agent_id == "a1" => Some(TurnUsage {
                input_tokens: u.input_tokens,
                cached_input_tokens: u.cached_input_tokens,
                output_tokens: u.output_tokens,
                cost_usd: u.cost_usd,
            }),
            _ => None,
        })
        .expect("a settled turn leaves a usage event")
}

/// Destroys exactly the containers this test's core bound.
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

/// A fork at the parent's newest boundary reports `native`, resumes the
/// preserved native id on its first turn without any carry delivery,
/// and recalls content that exists only in the copied prefix.
#[tokio::test]
#[ignore = "requires the local docker daemon plus claude credentials"]
async fn a_native_fork_resumes_the_planted_transcript_carry_free() {
    build_test_image().await;
    let (state, _profile) = seed_state(&LiveEngine::claude()).await;
    let state_dir = state.path().to_owned();
    let reads = FsStore::open(&state_dir).unwrap();

    let ctx = Ctx::builder()
        .config(test_config(&state_dir))
        .build()
        .await
        .unwrap();
    let parent = ctx.create_session(claude_spec(FACT_PROMPT)).await.unwrap();
    let parent_sid = parent.id().to_owned();
    eprintln!("live fork parent {parent_sid} created");

    let bound: Mutex<Vec<SandboxId>> = Mutex::new(Vec::new());

    let outcome = AssertUnwindSafe(async {
        let anchors = settle_two_turns(&ctx, &reads, &parent, &bound).await;
        let native_id = root_engine_session(&reads, &parent_sid, "claude");
        eprintln!(
            "parent settled two turns; native anchor at seq {}",
            anchors[1].seq
        );

        let fork = ctx
            .fork_session(ForkSpec {
                session: parent_sid.clone(),
                seq: None,
                workspace: ForkWorkspace::Fresh,
                engine: None,
                model: None,
                effort: None,
                profiles: BTreeMap::new(),
            })
            .await
            .unwrap();
        assert_eq!(fork.mechanism, ForkMechanism::Native);
        assert_eq!(fork.seq, anchors[1].seq);
        let fork_sid = fork.session.id().to_owned();
        eprintln!("fork {fork_sid} provisioned native");

        // The planted transcript sits at the engine's own path under
        // the fork's state, under the preserved id.
        let planted = state_dir
            .join("sessions")
            .join(&fork_sid)
            .join("engine")
            .join("claude")
            .join("projects")
            .join("-workspace")
            .join(format!("{native_id}.jsonl"));
        assert!(planted.is_file(), "no planted transcript at {planted:?}");

        fork.session.send(RECALL_PROMPT).await.unwrap();
        track_binding(&ctx, &fork_sid, &bound).await;
        let events = wait_until(&reads, &fork_sid, STAGE_WAIT, |events| {
            completions(events) >= 1
        })
        .await;

        // Carry-free: no delivery record, and the transcript the engine
        // appended to holds no replay framing.
        assert!(
            !events.iter().any(|e| matches!(e, Event::AgentCarry(_))),
            "a native fork's first turn delivers no carry"
        );
        let transcript = fs::read_to_string(&planted).unwrap();
        assert!(
            !transcript.contains(REPLAY_BEGIN),
            "the resumed conversation never received a replay"
        );
        // The resume kept the preserved id and recalled prefix-only
        // content: the codeword exists nowhere in the fork but the
        // copied native conversation.
        assert_eq!(
            root_engine_session(&reads, &fork_sid, "claude"),
            native_id,
            "the first fork turn resumed the preserved native session"
        );
        let answer = last_result_text(&events);
        assert!(
            answer.contains(CODEWORD),
            "the fork recalls the parent's codeword: {answer:?}"
        );
        eprintln!("fork recalled the codeword over the resumed conversation");
    })
    .catch_unwind()
    .await;

    destroy_bound_sandboxes(&bound).await;
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
}

/// A native fork resumes a planted copy of the parent's conversation,
/// so its first turn reports the parent's session totals plus its own
/// request; the parent's totals at the anchor ride the fork as the
/// baseline and the settled usage covers the fork's turn only.
#[tokio::test]
#[ignore = "requires the local docker daemon plus claude credentials"]
async fn a_native_forks_first_turn_settles_its_own_usage_only() {
    build_test_image().await;
    let (state, _profile) = seed_state(&LiveEngine::claude()).await;
    let state_dir = state.path().to_owned();
    let reads = FsStore::open(&state_dir).unwrap();

    let ctx = Ctx::builder()
        .config(test_config(&state_dir))
        .build()
        .await
        .unwrap();
    let parent = ctx.create_session(claude_spec(FACT_PROMPT)).await.unwrap();
    let parent_sid = parent.id().to_owned();
    eprintln!("live fork parent {parent_sid} created");

    let bound: Mutex<Vec<SandboxId>> = Mutex::new(Vec::new());

    let outcome = AssertUnwindSafe(async {
        let anchors = settle_two_turns(&ctx, &reads, &parent, &bound).await;
        let parent_totals = anchors[1]
            .usage_baseline
            .clone()
            .expect("the native anchor carries the parent's session totals");
        assert_eq!(
            parent_totals,
            raw_reported_totals(&state_dir, &parent_sid),
            "the anchor holds the totals the parent's last result reported"
        );

        let fork = ctx
            .fork_session(ForkSpec {
                session: parent_sid.clone(),
                seq: None,
                workspace: ForkWorkspace::Fresh,
                engine: None,
                model: None,
                effort: None,
                profiles: BTreeMap::new(),
            })
            .await
            .unwrap();
        assert_eq!(fork.mechanism, ForkMechanism::Native);
        let fork_sid = fork.session.id().to_owned();

        fork.session.send(INTERIM_PROMPT).await.unwrap();
        track_binding(&ctx, &fork_sid, &bound).await;
        let events = wait_until(&reads, &fork_sid, STAGE_WAIT, |events| {
            completions(events) >= 1
        })
        .await;

        let reported = raw_reported_totals(&state_dir, &fork_sid);
        let settled = last_usage(&events);
        let cost = |u: &TurnUsage| u.cost_usd.expect("claude reports cost");
        eprintln!(
            "parent totals {parent_totals:?}; fork reported {reported:?}, settled {settled:?}"
        );

        assert!(settled.input_tokens < parent_totals.input_tokens);
        assert_eq!(
            settled.input_tokens,
            reported.input_tokens - parent_totals.input_tokens
        );
        let cached = |u: &TurnUsage| u.cached_input_tokens.expect("claude reports cache reads");
        assert_eq!(cached(&settled), cached(&reported) - cached(&parent_totals));
        assert_eq!(
            settled.output_tokens,
            reported.output_tokens - parent_totals.output_tokens
        );
        let diff = cost(&reported) - cost(&parent_totals);
        assert!(
            (cost(&settled) - diff).abs() < 1e-12,
            "settled cost {} != {diff}",
            cost(&settled)
        );
    })
    .catch_unwind()
    .await;

    destroy_bound_sandboxes(&bound).await;
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
}

/// The codex arm: the anchored rollout path is a settle-time scan of
/// the date tree, the plant preserves the path and thread id with no
/// sqlite rows, and the fork's first turn resumes and appends the
/// planted rollout in the sandbox - carry-free, recalling prefix-only
/// content.
#[tokio::test]
#[ignore = "requires the local docker daemon plus codex credentials"]
async fn a_native_codex_fork_resumes_the_planted_rollout_carry_free() {
    build_test_image().await;
    let (state, _profile) = seed_state(&LiveEngine::codex()).await;
    let state_dir = state.path().to_owned();
    let reads = FsStore::open(&state_dir).unwrap();

    let ctx = Ctx::builder()
        .config(test_config(&state_dir))
        .build()
        .await
        .unwrap();
    let parent = ctx.create_session(codex_spec(FACT_PROMPT)).await.unwrap();
    let parent_sid = parent.id().to_owned();
    eprintln!("live codex fork parent {parent_sid} created");

    let bound: Mutex<Vec<SandboxId>> = Mutex::new(Vec::new());

    let outcome = AssertUnwindSafe(async {
        let anchors = settle_two_turns(&ctx, &reads, &parent, &bound).await;
        let native_id = root_engine_session(&reads, &parent_sid, "codex");
        let rel = anchors[1]
            .path
            .clone()
            .expect("the native anchor names the rollout");
        assert!(
            rel.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.ends_with(&format!("-{native_id}.jsonl"))),
            "the anchored rollout names the thread: {rel:?}"
        );
        eprintln!(
            "parent settled two turns; native anchor at seq {} over {}",
            anchors[1].seq,
            rel.display()
        );

        let fork = ctx
            .fork_session(ForkSpec {
                session: parent_sid.clone(),
                seq: None,
                workspace: ForkWorkspace::Fresh,
                engine: None,
                model: None,
                effort: Some(CODEX_EFFORT.to_owned()),
                profiles: BTreeMap::new(),
            })
            .await
            .unwrap();
        assert_eq!(fork.mechanism, ForkMechanism::Native);
        assert_eq!(fork.seq, anchors[1].seq);
        let fork_sid = fork.session.id().to_owned();
        eprintln!("fork {fork_sid} provisioned native");

        // The planted rollout preserves the date-tree path and filename
        // under the fork's state.
        let planted = state_dir
            .join("sessions")
            .join(&fork_sid)
            .join("engine")
            .join("codex")
            .join(&rel);
        assert!(planted.is_file(), "no planted rollout at {planted:?}");
        let planted_len = fs::metadata(&planted).unwrap().len();

        fork.session.send(RECALL_PROMPT).await.unwrap();
        track_binding(&ctx, &fork_sid, &bound).await;
        let events = wait_until(&reads, &fork_sid, STAGE_WAIT, |events| {
            completions(events) >= 1
        })
        .await;

        // Carry-free: no delivery record, and the resumed rollout holds
        // no replay framing.
        assert!(
            !events.iter().any(|e| matches!(e, Event::AgentCarry(_))),
            "a native fork's first turn delivers no carry"
        );
        let transcript = fs::read_to_string(&planted).unwrap();
        assert!(
            !transcript.contains(REPLAY_BEGIN),
            "the resumed conversation never received a replay"
        );
        // The sandboxed engine read and appended the planted rollout,
        // kept the preserved thread, and recalled content that exists
        // nowhere in the fork but the copied conversation.
        assert!(
            fs::metadata(&planted).unwrap().len() > planted_len,
            "the fork's turn appended to the planted rollout"
        );
        assert_eq!(
            root_engine_session(&reads, &fork_sid, "codex"),
            native_id,
            "the first fork turn resumed the preserved thread"
        );
        let answer = last_result_text(&events);
        assert!(
            answer.contains(CODEWORD),
            "the fork recalls the parent's codeword: {answer:?}"
        );
        eprintln!("fork recalled the codeword over the resumed rollout");
    })
    .catch_unwind()
    .await;

    destroy_bound_sandboxes(&bound).await;
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
}
