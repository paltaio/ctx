//! Live effort-rebind tests, ignored by default: a session runs its
//! first turn at one reasoning effort, a `session.send` carrying the
//! same model and a new effort rebinds the agent, and the resumed turn
//! completes at the new binding while continuing the same conversation.
//! One `agent.model` event marks each accepted rebind, carrying the
//! unchanged model beside the new effort. The opencode pin model takes no
//! effort, so its arm covers the refusal and a rebind to a model that does.
//!
//! Run explicitly (needs claude auth, a logged-in host codex -
//! `CODEX_HOME` is honored - `OPENROUTER_API_KEY` and `XAI_API_KEY`
//! in the test process env, and the sandbox image build context):
//! `cargo test -p ctx --test effort_change_live -- --ignored --test-threads 1`
//!
//! Claude auth is a logged-in host claude, or an Anthropic-compatible
//! proxy named by `CTX_LIVE_CLAUDE_AUTH_TOKEN` and
//! `CTX_LIVE_CLAUDE_BASE_URL`; `CTX_LIVE_CLAUDE_MODEL` replaces the
//! `claude-sonnet-5-5` pin.
//!
//! The tests build only the dedicated `ctx-sandbox-test:latest` tag and
//! destroy their sandboxes even when an assertion fails. Credentials
//! are copied as opaque bytes and env keys land only in the profile's
//! host-side env file; their contents are never read or printed.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]
#![expect(
    clippy::print_stderr,
    reason = "build progress and probe observations go to the test log"
)]

use std::collections::BTreeMap;
use std::fs;
use std::panic::AssertUnwindSafe;
use std::path::Path;
use std::time::Duration;

use ctx::config::{Config, SandboxConfig};
use ctx::store::{FsStore, Store};
use ctx::wire::{Event, SessionState};
use ctx::{Ctx, SessionSpec};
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
    reason = "this binary uses only the image and state seeding helpers"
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

/// How long one turn may take; each is a single cheap-model turn.
const STAGE_WAIT: Duration = Duration::from_mins(5);

const CODEWORD: &str = "ember-lantern-42";

const FACT_PROMPT: &str = "Remember this codeword for later in this session: ember-lantern-42\n\
    Do not run any tools. Reply with exactly: noted";

const RECALL_PROMPT: &str = "What is the codeword from earlier in this session? Do not run \
    any tools. Reply with just the codeword.";

/// A spec whose root runs on the given engine at an initial effort.
fn effort_spec(engine: &LiveEngine, model: &str, effort: &str) -> SessionSpec {
    SessionSpec {
        engine: engine.id.to_owned(),
        model: Some(model.to_owned()),
        effort: Some(effort.to_owned()),
        prompt: FACT_PROMPT.to_owned(),
        profiles: BTreeMap::from([(engine.id.to_owned(), "default".to_owned())]),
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

/// The (model, effort) payloads of the `agent.model` rebind events, in
/// order.
fn model_rebinds(events: &[Event]) -> Vec<(String, Option<String>)> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::AgentModel(m) => Some((m.model.clone(), m.effort.clone())),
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

/// The engine's own on-host record of one native session - here the
/// codex rollout named by the native id under
/// `sessions/<sid>/engine/<engine>/` - which carries a `turn_context`
/// line naming the model and effort each turn ran at.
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

/// The (model, effort) pairs of a rollout's `turn_context` lines, in
/// order: codex's own record of the binding each turn ran under.
fn rollout_turn_contexts(rollout: &str) -> Vec<(String, Option<String>)> {
    rollout
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .filter(|v| v.get("type").and_then(Value::as_str) == Some("turn_context"))
        .map(|v| {
            let payload = &v["payload"];
            (
                payload["model"].as_str().unwrap_or_default().to_owned(),
                payload
                    .get("effort")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
            )
        })
        .collect()
}

/// The rebind rides a send carrying the pinned model and a new effort;
/// one `agent.model` fires with the unchanged model and the new effort,
/// and the resumed turn completes on the same conversation. Claude's
/// stream carries no effort field and an invalid `--effort` only warns,
/// so the event reports ctx's binding, not engine confirmation; the
/// verbatim stream still proves the model never moved.
#[tokio::test]
#[ignore = "requires the local docker daemon and claude credentials"]
async fn an_effort_only_send_resumes_the_claude_conversation_at_the_new_effort() {
    build_test_image().await;
    let engine = LiveEngine::claude();
    let (state, _profile_dir) = seed_state(&engine).await;
    let ctx = Ctx::builder()
        .config(test_config(state.path()))
        .build()
        .await
        .unwrap();
    let sess = ctx
        .create_session(effort_spec(&engine, claude_model(), "low"))
        .await
        .unwrap();
    let sid = sess.id().to_owned();
    eprintln!("live claude effort-change session {sid} created");

    let reads = FsStore::open(state.path()).unwrap();
    let outcome = AssertUnwindSafe(async {
        // Turn 1 completes at the initial effort, leaving the root
        // idle and reopenable.
        wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 1).await;

        // The effort-only rebind: same model, new effort.
        sess.send_with_model(RECALL_PROMPT, claude_model(), Some("high"))
            .await
            .unwrap();
        let events = wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 2).await;

        assert_eq!(
            model_rebinds(&events),
            vec![(claude_model().to_owned(), Some("high".to_owned()))],
            "one agent.model per accepted rebind, unchanged model, new effort"
        );

        // The verbatim engine stream names the model each turn ran on:
        // the rebind moved effort alone.
        let raw_dir = state.path().join("sessions").join(&sid).join("raw");
        let mut logs: Vec<_> = fs::read_dir(&raw_dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        logs.sort();
        assert_eq!(logs.len(), 2, "one raw log per turn");
        for log in &logs {
            assert!(
                fs::read_to_string(log).unwrap().contains(claude_model()),
                "every turn runs on the pinned model"
            );
        }

        // The resumed turn completed on the same conversation.
        let answer = last_result_text(&events);
        assert!(
            answer.contains(CODEWORD),
            "the resumed turn recalls the codeword: {answer:?}"
        );
        eprintln!("live claude effort-change ok: rebind event carried, answer {answer:?}");
    })
    .catch_unwind()
    .await;

    let killed = sess.kill().await;
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    killed.expect("the session sandbox should be destroyed");
}

/// The rebind rides a send carrying the pinned model and a new effort;
/// one `agent.model` fires with the unchanged model and the new effort,
/// and the resumed turn completes on the stored thread, whose rollout
/// records one `turn_context` per turn - the initial effort on turn 1,
/// the rebound effort on turn 2, the model unchanged on both.
#[tokio::test]
#[ignore = "requires the local docker daemon and codex credentials"]
async fn an_effort_only_send_resumes_the_codex_thread_at_the_new_effort() {
    build_test_image().await;
    let engine = LiveEngine::codex();
    let (state, _profile_dir) = seed_state(&engine).await;
    let ctx = Ctx::builder()
        .config(test_config(state.path()))
        .build()
        .await
        .unwrap();
    let sess = ctx
        .create_session(effort_spec(&engine, CODEX_MODEL, "low"))
        .await
        .unwrap();
    let sid = sess.id().to_owned();
    eprintln!("live codex effort-change session {sid} created");

    let reads = FsStore::open(state.path()).unwrap();
    let outcome = AssertUnwindSafe(async {
        wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 1).await;
        let thread = root_engine_session(&reads, &sid, "codex");
        eprintln!("turn 1 done at effort low, stored thread {thread}");

        // The effort-only rebind: same model, new effort.
        sess.send_with_model(RECALL_PROMPT, CODEX_MODEL, Some("medium"))
            .await
            .unwrap();
        let events = wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 2).await;

        assert_eq!(
            model_rebinds(&events),
            vec![(CODEX_MODEL.to_owned(), Some("medium".to_owned()))],
            "one agent.model per accepted rebind, unchanged model, new effort"
        );

        // The resumed turn rode the stored thread, and codex's own
        // rollout records the binding each turn actually ran under.
        assert_eq!(
            root_engine_session(&reads, &sid, "codex"),
            thread,
            "the effort rebind resumes the stored thread"
        );
        let rollout = native_record(state.path(), &sid, "codex", &thread);
        let contexts = rollout_turn_contexts(&rollout);
        eprintln!("rollout turn contexts: {contexts:?}");
        assert_eq!(
            contexts,
            vec![
                (CODEX_MODEL.to_owned(), Some("low".to_owned())),
                (CODEX_MODEL.to_owned(), Some("medium".to_owned())),
            ],
            "the rollout runs turn 1 at low and the resumed turn at \
             medium, model unchanged"
        );

        // The resumed turn completed on the same conversation.
        let answer = last_result_text(&events);
        assert!(
            answer.contains(CODEWORD),
            "the resumed thread recalls the codeword: {answer:?}"
        );
        eprintln!("live codex effort-change ok: turn contexts {contexts:?}, answer {answer:?}");
    })
    .catch_unwind()
    .await;

    let killed = sess.kill().await;
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    killed.expect("the session sandbox should be destroyed");
}

/// An opencode model that takes efforts, for the one turn that needs it.
const OPENCODE_EFFORT_MODEL: &str = "openrouter/openai/gpt-oss-120b";

/// Which efforts a model takes is in the pinned binary's catalog, and the
/// pin model takes none. A send that names one fails its turn before
/// anything reaches the provider, with the engine's own words on the log.
/// A send that names a model with that effort then completes on the stored
/// session with its history.
#[tokio::test]
#[ignore = "requires the local docker daemon and an OPENROUTER_API_KEY"]
async fn an_opencode_effort_fails_on_a_model_without_it_and_runs_on_one_with_it() {
    build_test_image().await;
    let engine = LiveEngine::opencode();
    let (state, _profile_dir) = seed_state(&engine).await;
    let ctx = Ctx::builder()
        .config(test_config(state.path()))
        .build()
        .await
        .unwrap();
    let sess = ctx
        .create_session(SessionSpec {
            effort: None,
            ..effort_spec(&engine, engine.model, "")
        })
        .await
        .unwrap();
    let sid = sess.id().to_owned();
    eprintln!("live opencode effort-change session {sid} created");

    let reads = FsStore::open(state.path()).unwrap();
    let outcome = AssertUnwindSafe(async {
        wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 1).await;
        let session = root_engine_session(&reads, &sid, "opencode");
        eprintln!("turn 1 done with no effort, stored session {session}");

        sess.send_with_model(RECALL_PROMPT, engine.model, Some("high"))
            .await
            .unwrap();
        let events = wait_until(&reads, &sid, STAGE_WAIT, |events| {
            completions(events) >= 2
                || events
                    .iter()
                    .any(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Failed))
        })
        .await;
        assert_eq!(completions(&events), 1, "no turn runs at it: {events:#?}");
        let named = events.iter().any(
            |e| matches!(e, Event::Log(log) if log.message.contains("effort not found: high")),
        );
        assert!(named, "the failure names the effort: {events:#?}");

        sess.send_with_model(RECALL_PROMPT, OPENCODE_EFFORT_MODEL, Some("high"))
            .await
            .unwrap();
        let events = wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 2).await;
        assert_eq!(
            model_rebinds(&events),
            vec![
                (engine.model.to_owned(), Some("high".to_owned())),
                (OPENCODE_EFFORT_MODEL.to_owned(), Some("high".to_owned())),
            ],
            "one agent.model per accepted rebind"
        );
        assert_eq!(
            root_engine_session(&reads, &sid, "opencode"),
            session,
            "the stored session survives the failed turn"
        );
        let answer = last_result_text(&events);
        assert!(
            answer.contains(CODEWORD),
            "the resumed session recalls the codeword: {answer:?}"
        );
        eprintln!("live opencode effort-change ok: answer {answer:?}");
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

/// The `reasoning_effort` of the grok session's own `summary.json`,
/// under the url-encoded cwd in the session-side engine state: the
/// engine's record of the effort the session currently runs, since no
/// stream event carries one.
fn grok_session_effort(state: &Path, sid: &str, native_id: &str) -> String {
    let summary = state
        .join("sessions")
        .join(sid)
        .join("engine/grok/sessions/%2Fworkspace")
        .join(native_id)
        .join("summary.json");
    let record: Value = serde_json::from_str(&fs::read_to_string(&summary).unwrap()).unwrap();
    record["reasoning_effort"]
        .as_str()
        .expect("summary.json carries reasoning_effort")
        .to_owned()
}

/// The rebind rides a send carrying the pinned model and a new effort;
/// one `agent.model` fires with the unchanged model and the new effort,
/// the resumed turn completes on the stored session, and the session's
/// own `summary.json` records `reasoning_effort` at the initial value
/// before the rebind and at the new one after it, the model unchanged.
#[tokio::test]
#[ignore = "requires the local docker daemon and an XAI_API_KEY"]
async fn an_effort_only_send_resumes_the_grok_session_at_the_new_effort() {
    build_test_image().await;
    let engine = LiveEngine::grok_env();
    let (state, _profile_dir) = seed_state(&engine).await;
    let ctx = Ctx::builder()
        .config(test_config(state.path()))
        .build()
        .await
        .unwrap();
    let sess = ctx
        .create_session(effort_spec(&engine, GROK_MODEL, "low"))
        .await
        .unwrap();
    let sid = sess.id().to_owned();
    eprintln!("live grok effort-change session {sid} created");

    let reads = FsStore::open(state.path()).unwrap();
    let outcome = AssertUnwindSafe(async {
        wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 1).await;
        let session = root_engine_session(&reads, &sid, "grok");
        assert_eq!(
            grok_session_effort(state.path(), &sid, &session),
            "low",
            "turn 1's engine-side record runs at the initial effort"
        );
        eprintln!("turn 1 done at effort low, stored session {session}");

        // The effort-only rebind: same model, new effort.
        sess.send_with_model(RECALL_PROMPT, GROK_MODEL, Some("medium"))
            .await
            .unwrap();
        let events = wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 2).await;

        assert_eq!(
            model_rebinds(&events),
            vec![(GROK_MODEL.to_owned(), Some("medium".to_owned()))],
            "one agent.model per accepted rebind, unchanged model, new effort"
        );
        assert_eq!(
            root_engine_session(&reads, &sid, "grok"),
            session,
            "the effort rebind resumes the stored session"
        );
        assert_eq!(
            grok_session_effort(state.path(), &sid, &session),
            "medium",
            "the resumed turn's engine-side record moves to the new effort"
        );

        let answer = last_result_text(&events);
        assert!(
            answer.contains(CODEWORD),
            "the resumed session recalls the codeword: {answer:?}"
        );
        eprintln!("live grok effort-change ok: rebind event carried, answer {answer:?}");
    })
    .catch_unwind()
    .await;

    let killed = sess.kill().await;
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    killed.expect("the session sandbox should be destroyed");
}
