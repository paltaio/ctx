//! Live model-rebind tests, ignored by default: a session runs its
//! first turn on one model, a `session.send` carrying a second model
//! rebinds the agent, and the resumed turn runs on the new model while
//! continuing the same conversation. Each engine's own record proves
//! the switch: the verbatim claude stream names the model per turn, the
//! codex rollout records one `turn_context` per turn, opencode's
//! sqlite store keeps each assistant message's model id, and grok's
//! session-dir `summary.json` tracks `current_model_id`.
//!
//! Run explicitly (needs claude auth, a logged-in host codex -
//! `CODEX_HOME` is honored - `OPENROUTER_API_KEY` in the test
//! process env, `GROK_LIVE_AUTH_FILE` naming a dedicated ctx-owned grok
//! `auth.json` for the grok arm, and the sandbox image build context):
//! `cargo test -p ctx --test model_change_live -- --ignored --test-threads 1`
//!
//! Claude auth is a logged-in host claude, or an Anthropic-compatible
//! proxy named by `CTX_LIVE_CLAUDE_AUTH_TOKEN` and
//! `CTX_LIVE_CLAUDE_BASE_URL`; `CTX_LIVE_CLAUDE_MODEL` replaces the
//! `haiku` pin. Through the proxy the claude arm switches to
//! `claude-sonnet-5`; on the host login, to `sonnet`.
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
use std::path::{Path, PathBuf};
use std::time::Duration;

use ctx::config::{Config, SandboxConfig};
use ctx::store::{FsStore, Store};
use ctx::wire::Event;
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
    LiveEngine, build_test_image, claude_model, claude_proxied, seed_state, wait_until,
};

/// How long one turn may take; each is a single cheap-model turn.
const STAGE_WAIT: Duration = Duration::from_mins(5);

const MARKER_PROMPT: &str = "Use your Write tool to create the file /workspace/marker.txt \
    containing exactly this single line: ctx-live-check\nThen reply with exactly: done";

const RECALL_PROMPT: &str = "What is the exact name of the file you created in /workspace earlier in this session? \
    Reply with just the file name.";

/// The model the claude arm switches to: `claude-sonnet-5` through the
/// proxy, the `sonnet` alias on the host login.
fn claude_second_model() -> &'static str {
    if claude_proxied() {
        "claude-sonnet-5"
    } else {
        "sonnet"
    }
}

/// Whether a raw claude log names the model: a full `claude-` id as a
/// whole JSON string, so `claude-sonnet-5` does not match inside
/// `claude-sonnet-5-5`, and an alias anywhere, as it appears inside the
/// served id.
fn names_model(log: &str, model: &str) -> bool {
    if model.starts_with("claude-") {
        log.contains(&format!("\"{model}\""))
    } else {
        log.contains(model)
    }
}

fn session_spec() -> SessionSpec {
    SessionSpec {
        engine: "claude".to_owned(),
        model: Some(claude_model().to_owned()),
        effort: None,
        prompt: MARKER_PROMPT.to_owned(),
        profiles: BTreeMap::from([("claude".to_owned(), "default".to_owned())]),
        ..SessionSpec::default()
    }
}

#[tokio::test]
#[ignore = "requires the local docker daemon and claude credentials"]
async fn a_send_with_a_model_resumes_the_conversation_on_the_new_model() {
    build_test_image().await;
    let (state, _profile_dir) = seed_state(&LiveEngine::claude()).await;
    let config = Config {
        state_dir: state.path().to_owned(),
        sandbox: SandboxConfig {
            image: TEST_TAG.to_owned(),
            ..SandboxConfig::default()
        },
        ..Config::default()
    };
    let ctx = Ctx::builder().config(config).build().await.unwrap();
    let sess = ctx.create_session(session_spec()).await.unwrap();
    let sid = sess.id().to_owned();
    eprintln!("live model-change session {sid} created");

    let reads = FsStore::open(state.path()).unwrap();
    let outcome = AssertUnwindSafe(async {
        let (first_model, second_model) = (claude_model(), claude_second_model());

        // Turn 1 completes on the first model, leaving the root idle and
        // reopenable.
        wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 1).await;

        // The rebind rides the follow-up send: reopen the root on the
        // second model.
        sess.send_with_model(RECALL_PROMPT, second_model, None)
            .await
            .unwrap();
        wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 2).await;

        // The verbatim engine stream names the model each turn actually
        // ran on; the second turn's answer proves the conversation carried
        // across the model switch.
        let raw_dir = state.path().join("sessions").join(&sid).join("raw");
        let mut logs: Vec<_> = fs::read_dir(&raw_dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        logs.sort();
        assert_eq!(logs.len(), 2, "one raw log per turn");
        let first = fs::read_to_string(&logs[0]).unwrap();
        let second = fs::read_to_string(&logs[1]).unwrap();

        assert!(
            names_model(&first, first_model),
            "turn 1 runs on {first_model}"
        );
        assert!(
            !names_model(&first, second_model),
            "turn 1 does not touch {second_model}"
        );
        assert!(
            names_model(&second, second_model),
            "the resumed turn runs on {second_model}"
        );
        assert!(
            second.contains("marker.txt"),
            "the resumed turn recalls the file from turn 1, so the same \
             conversation continued across the model switch"
        );
        eprintln!(
            "live model-change ok: turn 1 {first_model}, turn 2 {second_model}, \
             conversation continuous"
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

const CODEX_FIRST_MODEL: &str = "gpt-5.6-luna";
const CODEX_SECOND_MODEL: &str = "gpt-6-luna";

const CODEX_CODEWORD: &str = "quartz-harbor-7";

const CODEX_FACT_PROMPT: &str = "Remember this codeword for later in this session: \
    quartz-harbor-7\nDo not run any tools. Reply with exactly: noted";

const CODEX_RECALL_PROMPT: &str = "What is the codeword from earlier in this session? Do not \
    run any tools. Reply with just the codeword.";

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

/// The `.jsonl` files under a directory tree whose file name carries
/// the needle.
fn collect_jsonl(dir: &Path, needle: &str, into: &mut Vec<PathBuf>) {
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
            into.push(path);
        }
    }
}

/// The engine's own on-host record of one native session - here the
/// codex rollout named by the native id under
/// `sessions/<sid>/engine/<engine>/` - which carries a `turn_context`
/// line naming the model each turn ran on. Rollout file names carry
/// their start timestamp, so the sorted paths concatenate in
/// chronological order.
fn native_record(state: &Path, sid: &str, engine: &str, native_id: &str) -> String {
    let root = state.join("sessions").join(sid).join("engine").join(engine);
    let mut paths = Vec::new();
    collect_jsonl(&root, native_id, &mut paths);
    assert!(
        !paths.is_empty(),
        "no native record for {native_id} under {}",
        root.display()
    );
    paths.sort();
    paths
        .iter()
        .map(|path| fs::read_to_string(path).unwrap())
        .collect()
}

/// The model slugs of a rollout's `turn_context` lines, in order:
/// codex's own record of the model each turn ran on.
fn rollout_turn_models(rollout: &str) -> Vec<String> {
    rollout
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .filter(|v| v.get("type").and_then(Value::as_str) == Some("turn_context"))
        .map(|v| {
            v["payload"]["model"]
                .as_str()
                .unwrap_or_default()
                .to_owned()
        })
        .collect()
}

/// The rebind rides the follow-up send: one `agent.model` fires with
/// the new model, the resumed turn rides the stored thread, and the
/// rollout's `turn_context` lines record turn 1 on the first model and
/// the resumed turn on the second, the recalled codeword proving the
/// same conversation continued across the switch.
#[tokio::test]
#[ignore = "requires the local docker daemon and codex credentials"]
async fn a_send_with_a_model_resumes_the_codex_thread_on_the_new_model() {
    build_test_image().await;
    let engine = LiveEngine::codex();
    let (state, _profile_dir) = seed_state(&engine).await;
    let config = Config {
        state_dir: state.path().to_owned(),
        sandbox: SandboxConfig {
            image: TEST_TAG.to_owned(),
            ..SandboxConfig::default()
        },
        ..Config::default()
    };
    let ctx = Ctx::builder().config(config).build().await.unwrap();
    let sess = ctx
        .create_session(SessionSpec {
            engine: "codex".to_owned(),
            model: Some(CODEX_FIRST_MODEL.to_owned()),
            effort: Some("low".to_owned()),
            prompt: CODEX_FACT_PROMPT.to_owned(),
            profiles: BTreeMap::from([("codex".to_owned(), "default".to_owned())]),
            ..SessionSpec::default()
        })
        .await
        .unwrap();
    let sid = sess.id().to_owned();
    eprintln!("live codex model-change session {sid} created");

    let reads = FsStore::open(state.path()).unwrap();
    let outcome = AssertUnwindSafe(async {
        // Turn 1 completes on the first model, leaving the root idle
        // and reopenable.
        wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 1).await;
        let thread = root_engine_session(&reads, &sid, "codex");
        eprintln!("turn 1 done on {CODEX_FIRST_MODEL}, stored thread {thread}");

        // The rebind rides the follow-up send: reopen the root on the
        // second model.
        sess.send_with_model(CODEX_RECALL_PROMPT, CODEX_SECOND_MODEL, Some("low"))
            .await
            .unwrap();
        let events = wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 2).await;

        assert_eq!(
            model_rebinds(&events),
            vec![(CODEX_SECOND_MODEL.to_owned(), Some("low".to_owned()))],
            "one agent.model per accepted rebind, carrying the new model"
        );

        // The resumed turn rode the stored thread, and codex's own
        // rollout records the model each turn actually ran on.
        assert_eq!(
            root_engine_session(&reads, &sid, "codex"),
            thread,
            "the model rebind resumes the stored thread"
        );
        let rollout = native_record(state.path(), &sid, "codex", &thread);
        let models = rollout_turn_models(&rollout);
        assert_eq!(
            models,
            vec![CODEX_FIRST_MODEL.to_owned(), CODEX_SECOND_MODEL.to_owned()],
            "the rollout runs turn 1 on the first model and the resumed \
             turn on the second"
        );

        // The resumed turn completed on the same conversation.
        let answer = last_result_text(&events);
        assert!(
            answer.contains(CODEX_CODEWORD),
            "the resumed thread recalls the codeword: {answer:?}"
        );
        eprintln!("live codex model-change ok: turn models {models:?}, answer {answer:?}");
    })
    .catch_unwind()
    .await;

    let killed = sess.kill().await;
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    killed.expect("the session sandbox should be destroyed");
}

/// The second model an opencode rebind lands on; the pin is the first.
/// Both are in the pinned binary's compiled openrouter catalog.
const OPENCODE_SECOND_MODEL: &str = "openrouter/openai/gpt-4.1-mini";

/// The opencode data root under the session engine dir: the sqlite
/// store and its sidecars land here through the profile's shadow links.
const OPENCODE_DATA_ROOT: &str = "engine/opencode/.local/share/opencode";

/// Whether the engine's own store records an assistant message on the
/// model: opencode keeps each message's `modelID` in a JSON `data`
/// column, and a message row is far smaller than a page, so its text
/// sits contiguous in the database file or its `-wal` sidecar. Every
/// file under the session-side data root is scanned bytewise for the
/// serialized field.
fn opencode_store_records_model(state: &Path, sid: &str, model: &str) -> bool {
    let bare = model
        .strip_prefix("openrouter/")
        .expect("opencode models are provider-prefixed slugs");
    let needle = format!(r#""modelID":"{bare}""#);
    let root = state.join("sessions").join(sid).join(OPENCODE_DATA_ROOT);
    let mut files = Vec::new();
    collect_files(&root, &mut files);
    assert!(
        !files.is_empty(),
        "no engine state under {}",
        root.display()
    );
    files.iter().any(|path| {
        let bytes = fs::read(path).unwrap();
        bytes
            .windows(needle.len())
            .any(|window| window == needle.as_bytes())
    })
}

/// The regular files under a directory tree.
fn collect_files(dir: &Path, into: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_files(&path, into);
        } else if path.is_file() {
            into.push(path);
        }
    }
}

/// The rebind rides the follow-up send: one `agent.model` fires with
/// the new model, the resumed turn rides the stored session (`--session`
/// with a new `-m`), the engine's sqlite store records assistant
/// messages on both models, and the recalled codeword proves the same
/// conversation continued across the switch. No stream event carries
/// the served model, so the store is the engine-side record.
#[tokio::test]
#[ignore = "requires the local docker daemon and an OPENROUTER_API_KEY"]
async fn a_send_with_a_model_resumes_the_opencode_session_on_the_new_model() {
    build_test_image().await;
    let engine = LiveEngine::opencode();
    let first_model = engine.model;
    let (state, _profile_dir) = seed_state(&engine).await;
    let config = Config {
        state_dir: state.path().to_owned(),
        sandbox: SandboxConfig {
            image: TEST_TAG.to_owned(),
            ..SandboxConfig::default()
        },
        ..Config::default()
    };
    let ctx = Ctx::builder().config(config).build().await.unwrap();
    let sess = ctx
        .create_session(SessionSpec {
            engine: "opencode".to_owned(),
            model: Some(first_model.to_owned()),
            effort: None,
            prompt: CODEX_FACT_PROMPT.to_owned(),
            profiles: BTreeMap::from([("opencode".to_owned(), "default".to_owned())]),
            ..SessionSpec::default()
        })
        .await
        .unwrap();
    let sid = sess.id().to_owned();
    eprintln!("live opencode model-change session {sid} created");

    let reads = FsStore::open(state.path()).unwrap();
    let outcome = AssertUnwindSafe(async {
        wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 1).await;
        let session = root_engine_session(&reads, &sid, "opencode");
        eprintln!("turn 1 done on {first_model}, stored session {session}");
        assert!(
            opencode_store_records_model(state.path(), &sid, first_model),
            "the store records turn 1's assistant message on {first_model}"
        );

        sess.send_with_model(CODEX_RECALL_PROMPT, OPENCODE_SECOND_MODEL, None)
            .await
            .unwrap();
        let events = wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 2).await;

        assert_eq!(
            model_rebinds(&events),
            vec![(OPENCODE_SECOND_MODEL.to_owned(), None)],
            "one agent.model per accepted rebind, carrying the new model"
        );
        assert_eq!(
            root_engine_session(&reads, &sid, "opencode"),
            session,
            "the model rebind resumes the stored session"
        );
        assert!(
            opencode_store_records_model(state.path(), &sid, OPENCODE_SECOND_MODEL),
            "the store records the resumed turn's assistant message on {OPENCODE_SECOND_MODEL}"
        );

        let answer = last_result_text(&events);
        assert!(
            answer.contains(CODEX_CODEWORD),
            "the resumed session recalls the codeword: {answer:?}"
        );
        eprintln!("live opencode model-change ok: answer {answer:?}");
    })
    .catch_unwind()
    .await;

    let killed = sess.kill().await;
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    killed.expect("the session sandbox should be destroyed");
}

const GROK_FIRST_MODEL: &str = "grok-4.5";

/// The second model a grok rebind lands on, the only other model in
/// the pin's embedded catalog; the switch spends one minimal turn on
/// it, the switch itself being the test subject.
const GROK_SECOND_MODEL: &str = "grok-4.6";

/// The `current_model_id` of the grok session's own `summary.json`,
/// under the url-encoded cwd in the session-side engine state. The
/// stream carries no served-model field, so this file is the
/// engine-side record of the model the session currently runs.
fn grok_current_model(state: &Path, sid: &str, native_id: &str) -> String {
    let summary = state
        .join("sessions")
        .join(sid)
        .join("engine/grok/sessions/%2Fworkspace")
        .join(native_id)
        .join("summary.json");
    let record: Value = serde_json::from_str(&fs::read_to_string(&summary).unwrap()).unwrap();
    record["current_model_id"]
        .as_str()
        .expect("summary.json carries current_model_id")
        .to_owned()
}

/// The rebind rides the follow-up send: one `agent.model` fires with
/// the new model, the resumed turn rides the stored session (`-r` with
/// a new `-m`), and the session's own `summary.json` records
/// `current_model_id` on the first model before the switch and on the
/// second after it, the recalled codeword proving the same
/// conversation continued. No stream event carries the served model,
/// so the summary is the engine-side record.
#[tokio::test]
#[ignore = "requires the local docker daemon and a GROK_LIVE_AUTH_FILE credential"]
async fn a_send_with_a_model_resumes_the_grok_session_on_the_new_model() {
    build_test_image().await;
    let engine = LiveEngine::grok();
    let (state, _profile_dir) = seed_state(&engine).await;
    let config = Config {
        state_dir: state.path().to_owned(),
        sandbox: SandboxConfig {
            image: TEST_TAG.to_owned(),
            ..SandboxConfig::default()
        },
        ..Config::default()
    };
    let ctx = Ctx::builder().config(config).build().await.unwrap();
    let sess = ctx
        .create_session(SessionSpec {
            engine: "grok".to_owned(),
            model: Some(GROK_FIRST_MODEL.to_owned()),
            effort: Some("low".to_owned()),
            prompt: CODEX_FACT_PROMPT.to_owned(),
            profiles: BTreeMap::from([("grok".to_owned(), "default".to_owned())]),
            ..SessionSpec::default()
        })
        .await
        .unwrap();
    let sid = sess.id().to_owned();
    eprintln!("live grok model-change session {sid} created");

    let reads = FsStore::open(state.path()).unwrap();
    let outcome = AssertUnwindSafe(async {
        wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 1).await;
        let session = root_engine_session(&reads, &sid, "grok");
        assert_eq!(
            grok_current_model(state.path(), &sid, &session),
            GROK_FIRST_MODEL,
            "turn 1's engine-side record runs the first model"
        );
        eprintln!("turn 1 done on {GROK_FIRST_MODEL}, stored session {session}");

        sess.send_with_model(CODEX_RECALL_PROMPT, GROK_SECOND_MODEL, Some("low"))
            .await
            .unwrap();
        let events = wait_until(&reads, &sid, STAGE_WAIT, |events| completions(events) >= 2).await;

        assert_eq!(
            model_rebinds(&events),
            vec![(GROK_SECOND_MODEL.to_owned(), Some("low".to_owned()))],
            "one agent.model per accepted rebind, carrying the new model"
        );
        assert_eq!(
            root_engine_session(&reads, &sid, "grok"),
            session,
            "the model rebind resumes the stored session"
        );
        assert_eq!(
            grok_current_model(state.path(), &sid, &session),
            GROK_SECOND_MODEL,
            "the resumed turn's engine-side record moves to the second model"
        );

        let answer = last_result_text(&events);
        assert!(
            answer.contains(CODEX_CODEWORD),
            "the resumed session recalls the codeword: {answer:?}"
        );
        eprintln!("live grok model-change ok: answer {answer:?}");
    })
    .catch_unwind()
    .await;

    let killed = sess.kill().await;
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    killed.expect("the session sandbox should be destroyed");
}
