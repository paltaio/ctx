//! Live shadow-home tests against the local daemon, ignored by default:
//! a real engine turn runs in a sandbox wired with the production
//! profile and session mounts, and its state lands session-owned on the
//! host by traveling through the profile's shadow symlinks - the claude
//! transcript through `projects`, the codex rollout and sqlite state
//! through the full `CODEX_HOME` shadow set, the opencode sqlite store
//! through the nested data-root links under its `HOME`, the grok
//! session tree through its home shadow set, resumed from a freshly
//! created container off the same mounts.
//!
//! Run explicitly (needs a logged-in host claude, a logged-in host
//! codex - `CODEX_HOME` is honored - `OPENROUTER_API_KEY` in the test
//! process env, `GROK_LIVE_AUTH_FILE` naming a dedicated ctx-owned grok
//! `auth.json` for the grok arm, and the sandbox image build context):
//! `cargo test -p ctx --test shadow_live -- --ignored --test-threads 1`
//!
//! The test builds only the dedicated `ctx-sandbox-test:latest` tag,
//! creates only containers labeled with its own random session id plus a
//! `ctx.test` marker, and removes them even when an assertion fails.
//! Credentials are copied as opaque bytes and env keys land only in the
//! profile's host-side env file; their contents are never read or
//! printed.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]
#![expect(
    clippy::print_stderr,
    reason = "build progress and probe observations go to the test log"
)]

use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::time::Duration;

use ctx::engine::codex::CodexEngine;
use ctx::engine::grok::GrokEngine;
use ctx::engine::opencode::OpencodeEngine;
use ctx::engine::{Engine, ExecSpec, ProfileAuth, ShadowKind, TurnEnd, TurnSpec, uuid_v4};
use ctx::sandbox::{SandboxDriver, SandboxId};
use futures_util::FutureExt;

#[path = "common/credentials.rs"]
mod common_credentials;
#[path = "common/exec.rs"]
mod common_exec;
#[path = "common/image.rs"]
mod common_image;
#[path = "common/live.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_live;
#[path = "common/sandbox.rs"]
#[expect(dead_code, reason = "this binary uses only the sid helper")]
mod common_sandbox;
#[path = "common/shim.rs"]
mod common_shim;
use common_exec::run;
use common_live::{
    CLAUDE_MODEL, LiveEngine, bridge_wait_exec, create_sandbox, profile_env, run_turn,
    run_turn_env, with_live_session,
};
use common_shim::BRIDGE_PROXY_URL;

const PROMPT: &str = "Reply with exactly: ok";

fn claude_exec(session_id: &str) -> ExecSpec {
    let argv = [
        "/ctx/engine-bin/claude/claude",
        "-p",
        "--output-format",
        "stream-json",
        "--verbose",
        "--include-partial-messages",
        "--session-id",
        session_id,
        "--disallowedTools",
        "AskUserQuestion,ExitPlanMode",
        "--allowedTools",
        "Bash,Read,Write,Edit,Glob,Grep,WebSearch,WebFetch,TodoWrite,Task,Agent,Workflow",
        "--permission-mode",
        "dontAsk",
        "--setting-sources",
        "",
        "--thinking-display",
        "summarized",
        "--system-prompt-snapshot",
        "off",
        "--model",
        CLAUDE_MODEL,
    ];
    let env = [
        ("CLAUDE_CONFIG_DIR", "/ctx/profile/claude"),
        ("HTTP_PROXY", BRIDGE_PROXY_URL),
        ("HTTPS_PROXY", BRIDGE_PROXY_URL),
        ("NO_PROXY", "127.0.0.1,localhost"),
        ("DISABLE_AUTOUPDATER", "1"),
        ("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1"),
    ];
    ExecSpec::Sandbox {
        argv: argv.iter().map(ToString::to_string).collect(),
        env: env
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect(),
        cwd: Some("/workspace".to_owned()),
        stdin: Some(PROMPT.to_owned()),
        interactive: false,
        tty: false,
    }
}

/// Asserts the turn's transcript traveled through the profile's
/// `projects` symlink into session-owned state on the host.
fn assert_transcript_landed(state: &Path, sid: &str, session_id: &str, profile_dir: &Path) {
    let transcript = state
        .join("sessions")
        .join(sid)
        .join("engine/claude/projects/-workspace")
        .join(format!("{session_id}.jsonl"));
    assert!(
        transcript.is_file(),
        "the transcript should land at {}",
        transcript.display()
    );
    let projects = fs::symlink_metadata(profile_dir.join("projects")).unwrap();
    assert!(
        projects.file_type().is_symlink(),
        "the profile's projects entry should still be a symlink"
    );
}

#[tokio::test]
#[ignore = "requires the local docker daemon and claude credentials"]
async fn a_claude_turn_writes_its_transcript_through_the_shadow_home() {
    with_live_session(&LiveEngine::claude_host(), PROMPT, async |live| {
        let credentials = live.profile_dir.join(".credentials.json");
        let seeded = fs::metadata(&credentials).unwrap();
        let session_id = uuid_v4();

        let (code, stdout, stderr) = tokio::time::timeout(
            Duration::from_mins(5),
            run(&live.driver, &live.sandbox, &claude_exec(&session_id)),
        )
        .await
        .expect("the claude turn should finish within five minutes");
        assert_eq!(code, 0, "claude should exit 0; stderr: {stderr}");
        let result = stdout
            .lines()
            .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
            .find(|v| v["type"] == "result");
        assert!(
            result.is_some(),
            "the stream should carry a result line; stdout: {stdout}"
        );
        let result = result.unwrap();
        assert_eq!(
            result["is_error"], false,
            "the turn should succeed: {result}"
        );
        eprintln!(
            "result subtype {} in {} ms",
            result["subtype"], result["duration_ms"]
        );

        assert_transcript_landed(live.state.path(), &live.sid, &session_id, &live.profile_dir);

        let after = fs::metadata(&credentials).unwrap();
        let untouched = after.ino() == seeded.ino()
            && (after.mtime(), after.mtime_nsec()) == (seeded.mtime(), seeded.mtime_nsec());
        eprintln!(
            "credentials inode {} -> {}, mtime {}.{:09} -> {}.{:09}: {}",
            seeded.ino(),
            after.ino(),
            seeded.mtime(),
            seeded.mtime_nsec(),
            after.mtime(),
            after.mtime_nsec(),
            if untouched { "untouched" } else { "rewritten" }
        );
    })
    .await;
}

fn codex_turn_spec(prompt: &str) -> TurnSpec {
    TurnSpec {
        engine_session: None,
        agent: "a1".to_owned(),
        prompt: prompt.to_owned(),
        model: LiveEngine::codex().model.to_owned(),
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
    }
}

/// Authors the adapter's session-owned files into the session's
/// engine-state dir, as the session manager does before the first turn,
/// so codex reads its pinned config through the profile's shadow
/// symlinks.
fn author_codex_session_files(state: &Path, sid: &str, engine: &CodexEngine) {
    let dir = state.join("sessions").join(sid).join("engine/codex");
    for file in engine.session_files(None, None, &ProfileAuth::default()) {
        fs::write(dir.join(&file.name), file.content).unwrap();
    }
}

/// The `rollout-*.jsonl` transcripts under a directory tree.
fn rollout_files(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            found.extend(rollout_files(&path));
        } else if path.file_name().is_some_and(|name| {
            let name = name.to_string_lossy();
            name.starts_with("rollout-") && name.ends_with(".jsonl")
        }) {
            found.push(path);
        }
    }
    found
}

/// Asserts every shadow entry of the engine still resolves through the
/// profile's symlink into the session engine dir, with the session-side
/// target matching the entry's kind.
fn assert_shadow_resolves(engine: &dyn Engine, state: &Path, sid: &str, profile_dir: &Path) {
    let id = engine.id();
    let engine_dir = state
        .join("sessions")
        .join(sid)
        .join("engine")
        .join(id.as_str());
    for entry in engine.shadow_entries() {
        let link = profile_dir.join(entry.name);
        let meta = fs::symlink_metadata(&link).unwrap();
        assert!(
            meta.file_type().is_symlink(),
            "the profile's {} entry should still be a symlink",
            entry.name
        );
        assert_eq!(
            fs::read_link(&link).unwrap(),
            Path::new("/ctx/engine").join(id.as_str()).join(entry.name),
            "the {} symlink should target the session engine mount",
            entry.name
        );
        let target = engine_dir.join(entry.name);
        match entry.kind {
            ShadowKind::Dir => assert!(
                target.is_dir(),
                "{} should be a session-side directory",
                entry.name
            ),
            ShadowKind::File => assert!(
                target.is_file(),
                "{} should be a session-side file",
                entry.name
            ),
        }
    }
}

/// Session-state files matching the name predicate reachable under a
/// directory without following symlinks.
fn real_session_state(dir: &Path, is_state: &dyn Fn(&str) -> bool) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let meta = fs::symlink_metadata(&path).unwrap();
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            found.extend(real_session_state(&path, is_state));
        } else if path
            .file_name()
            .is_some_and(|name| is_state(&name.to_string_lossy()))
        {
            found.push(path);
        }
    }
    found
}

/// Whether a file name is codex session state: a rollout or a sqlite
/// database.
fn is_codex_state(name: &str) -> bool {
    name.starts_with("rollout-") || name.ends_with(".sqlite")
}

/// Whether a file name is opencode session state: the sqlite store or
/// one of its `-wal`/`-shm` sidecars.
fn is_opencode_state(name: &str) -> bool {
    name.starts_with("opencode.db")
}

#[tokio::test]
#[ignore = "requires the local docker daemon and codex credentials"]
async fn a_codex_turn_writes_its_state_through_the_shadow_home() {
    with_live_session(&LiveEngine::codex(), PROMPT, async |live| {
        let auth = live.profile_dir.join("auth.json");
        let seeded = fs::metadata(&auth).unwrap();
        let engine = CodexEngine::new();
        author_codex_session_files(live.state.path(), &live.sid, &engine);

        let (_, outcome) = run_turn(
            &live.driver,
            &live.sandbox,
            &engine,
            &codex_turn_spec(PROMPT),
        )
        .await;
        assert_eq!(outcome.end, Some(TurnEnd::Completed), "the turn succeeds");

        assert_shadow_resolves(&engine, live.state.path(), &live.sid, &live.profile_dir);

        let engine_dir = live
            .state
            .path()
            .join("sessions")
            .join(&live.sid)
            .join("engine/codex");
        let rollouts = rollout_files(&engine_dir.join("sessions"));
        assert!(
            !rollouts.is_empty(),
            "a rollout should land under the session-side sessions dir"
        );
        eprintln!("rollout landed: {}", rollouts[0].display());

        let sqlite_sizes: Vec<(&str, u64)> = engine
            .shadow_entries()
            .iter()
            .filter(|e| e.name.ends_with(".sqlite"))
            .map(|e| (e.name, fs::metadata(engine_dir.join(e.name)).unwrap().len()))
            .collect();
        assert!(
            sqlite_sizes.iter().any(|(_, size)| *size > 0),
            "the turn should write sqlite state through the shadow symlinks; \
             databases the turn does not touch stay at their pre-created 0 \
             bytes: {sqlite_sizes:?}"
        );
        eprintln!("session-side sqlite sizes: {sqlite_sizes:?}");

        let leaked = real_session_state(&live.profile_dir, &is_codex_state);
        assert!(
            leaked.is_empty(),
            "the profile mount should carry no session state: {leaked:?}"
        );

        let after = fs::metadata(&auth).unwrap();
        let untouched = after.ino() == seeded.ino()
            && (after.mtime(), after.mtime_nsec()) == (seeded.mtime(), seeded.mtime_nsec());
        eprintln!(
            "credentials inode {} -> {}, mtime {}.{:09} -> {}.{:09}: {}",
            seeded.ino(),
            after.ino(),
            seeded.mtime(),
            seeded.mtime_nsec(),
            after.mtime(),
            after.mtime_nsec(),
            if untouched { "untouched" } else { "rewritten" }
        );
    })
    .await;
}

fn opencode_turn_spec(prompt: &str) -> TurnSpec {
    TurnSpec {
        engine_session: None,
        agent: "a1".to_owned(),
        prompt: prompt.to_owned(),
        model: LiveEngine::opencode().model.to_owned(),
        effort: None,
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
    }
}

/// The opencode data root under the engine's `HOME`, the parent every
/// shadow entry but `.local/state/opencode` nests under.
const OPENCODE_DATA_ROOT: &str = ".local/share/opencode";

const OPENCODE_PROMPT: &str = "Do not use any tools. Reply with exactly: ok";

/// A tool-free opencode turn writes its sqlite store into session-owned
/// state through the nested shadow links, whose real-directory parents
/// and every symlink survive the run; the profile keeps no session
/// state and, on the env-kind path, gains no credential artifact.
#[tokio::test]
#[ignore = "requires the local docker daemon and an OPENROUTER_API_KEY"]
async fn an_opencode_turn_writes_its_state_through_the_shadow_home() {
    let live_engine = LiveEngine::opencode();
    with_live_session(&live_engine, OPENCODE_PROMPT, async |live| {
        let engine = OpencodeEngine::new();
        let auth = profile_env(live.state.path(), &live_engine);
        let (_, outcome) = run_turn_env(
            &live.driver,
            &live.sandbox,
            &engine,
            &opencode_turn_spec(OPENCODE_PROMPT),
            &auth,
        )
        .await;
        assert_eq!(outcome.end, Some(TurnEnd::Completed), "the turn succeeds");

        assert_shadow_resolves(&engine, live.state.path(), &live.sid, &live.profile_dir);
        for parent in [".local", ".local/share", OPENCODE_DATA_ROOT, ".local/state"] {
            let meta = fs::symlink_metadata(live.profile_dir.join(parent)).unwrap();
            assert!(
                meta.is_dir() && !meta.file_type().is_symlink(),
                "{parent} should stay a real profile directory"
            );
        }

        let data_root = live
            .state
            .path()
            .join("sessions")
            .join(&live.sid)
            .join("engine/opencode")
            .join(OPENCODE_DATA_ROOT);
        let db = data_root.join("opencode.db");
        let db_len = fs::metadata(&db).unwrap().len();
        assert!(
            db_len > 0,
            "the turn should write the sqlite store through the db symlink"
        );
        eprintln!("session-side store {db_len} bytes");

        let leaked = real_session_state(&live.profile_dir, &is_opencode_state);
        assert!(
            leaked.is_empty(),
            "the profile mount should carry no session state: {leaked:?}"
        );
        for artifact in ["auth.json", "mcp-auth.json"] {
            assert!(
                !live
                    .profile_dir
                    .join(OPENCODE_DATA_ROOT)
                    .join(artifact)
                    .exists(),
                "env-kind auth persists no {artifact} in the profile"
            );
        }
    })
    .await;
}

fn grok_turn_spec(engine_session: Option<&str>, prompt: &str) -> TurnSpec {
    TurnSpec {
        engine_session: engine_session.map(str::to_owned),
        agent: "a1".to_owned(),
        prompt: prompt.to_owned(),
        model: LiveEngine::grok().model.to_owned(),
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
    }
}

/// Authors the grok adapter's session-owned files and the turn's
/// prompt file into the session's engine-state dir, as the session
/// manager does before every exec, then runs the turn in the given
/// sandbox.
async fn run_grok_turn(
    live: &common_live::LiveSession,
    sandbox: &SandboxId,
    engine: &GrokEngine,
    spec: &TurnSpec,
) -> ctx::engine::TurnOutcome {
    let dir = live
        .state
        .path()
        .join("sessions")
        .join(&live.sid)
        .join("engine/grok");
    for file in engine.session_files(None, None, &ProfileAuth::default()) {
        fs::write(dir.join(&file.name), file.content).unwrap();
    }
    for file in engine.turn_files(spec) {
        fs::write(dir.join(&file.name), file.content).unwrap();
    }
    let (_, outcome) = run_turn(&live.driver, sandbox, engine, spec).await;
    outcome
}

/// Whether a file name is grok session state: a session-dir record or
/// the search index.
fn is_grok_state(name: &str) -> bool {
    name.starts_with("chat_history") || name.starts_with("session_search") || name == "summary.json"
}

const GROK_FACT_PROMPT: &str = "Remember this codeword for later in this session: \
    ember-lantern-42\nDo not use any tools. Reply with exactly: noted";

const GROK_RECALL_PROMPT: &str = "What is the codeword from earlier in this session? Do not \
    use any tools. Reply with just the codeword.";

/// A grok turn writes its session tree into session-owned state
/// through the home shadow set, whose symlinks survive the run, and a
/// freshly created container off the same mounts resumes the session
/// locally - the shadow scheme, not the container, carries the state.
#[tokio::test]
#[ignore = "requires the local docker daemon and a GROK_LIVE_AUTH_FILE credential"]
async fn a_grok_turn_writes_its_state_through_the_shadow_home_and_survives_recreation() {
    let live_engine = LiveEngine::grok();
    with_live_session(&live_engine, GROK_FACT_PROMPT, async |live| {
        let engine = GrokEngine::new();
        let outcome = run_grok_turn(
            live,
            &live.sandbox,
            &engine,
            &grok_turn_spec(None, GROK_FACT_PROMPT),
        )
        .await;
        assert_eq!(outcome.end, Some(TurnEnd::Completed), "turn 1 succeeds");
        let session = outcome
            .engine_session
            .expect("end.sessionId settles the engine session");

        assert_shadow_resolves(&engine, live.state.path(), &live.sid, &live.profile_dir);

        let engine_dir = live
            .state
            .path()
            .join("sessions")
            .join(&live.sid)
            .join("engine/grok");
        let summary = engine_dir
            .join("sessions/%2Fworkspace")
            .join(&session)
            .join("summary.json");
        assert!(
            summary.is_file(),
            "the session record should land at {}",
            summary.display()
        );
        let leaked = real_session_state(&live.profile_dir, &is_grok_state);
        assert!(
            leaked.is_empty(),
            "the profile mount should carry no session state: {leaked:?}"
        );
        eprintln!("turn 1 ok: session {session} landed session-side");

        // Container recreation: a second sandbox over the same mounts
        // resumes the stored session locally.
        let profile_map = BTreeMap::from([("grok".to_owned(), "default".to_owned())]);
        let second = create_sandbox(
            &live_engine,
            &live.driver,
            live.state.path(),
            &live.sid,
            &profile_map,
        )
        .await;
        let resumed = async {
            let (code, _, _) = run(&live.driver, &second, &bridge_wait_exec()).await;
            assert_eq!(code, 0, "the second sandbox's shim bridge should come up");
            run_grok_turn(
                live,
                &second,
                &engine,
                &grok_turn_spec(Some(&session), GROK_RECALL_PROMPT),
            )
            .await
        };
        let resumed = std::panic::AssertUnwindSafe(resumed).catch_unwind().await;
        let destroyed = live.driver.destroy(&second).await;
        let outcome = match resumed {
            Ok(outcome) => outcome,
            Err(panic) => std::panic::resume_unwind(panic),
        };
        destroyed.expect("the second sandbox should be destroyed");

        assert_eq!(
            outcome.end,
            Some(TurnEnd::Completed),
            "the resumed turn completes in the recreated container"
        );
        assert_eq!(
            outcome.engine_session.as_deref(),
            Some(session.as_str()),
            "the resumed turn keeps the engine session"
        );
        let answer = outcome.final_text.unwrap_or_default();
        assert!(
            answer.contains("ember-lantern-42"),
            "the recreated container recalls the codeword: {answer:?}"
        );
        assert_shadow_resolves(&engine, live.state.path(), &live.sid, &live.profile_dir);
        eprintln!("recreation ok: session {session} resumed, answer {answer:?}");
    })
    .await;
}
