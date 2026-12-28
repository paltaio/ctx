//! Live shadow-home tests against the local daemon, ignored by default:
//! a real engine turn runs in a sandbox wired with the production
//! profile and session mounts, and its state lands session-owned on the
//! host by traveling through the profile's shadow symlinks - the claude
//! transcript through `projects`, the codex rollout and sqlite state
//! through the full `CODEX_HOME` shadow set, the opencode sqlite store
//! through the nested data-root links under its `HOME`, the grok
//! session tree through its home shadow set, resumed from a freshly
//! created container off the same mounts. Pairs of sessions on both of an
//! engine's drives share one profile without crossing state, and so does
//! a pair of antigravity sessions, whose engine has one drive.
//!
//! Run explicitly (needs a logged-in host claude, a logged-in host
//! codex - `CODEX_HOME` is honored - `OPENROUTER_API_KEY` and
//! `XAI_API_KEY` in the test process env, the antigravity login that
//! `ANTIGRAVITY_LIVE_HOME` and `ANTIGRAVITY_LIVE_PROFILE` name, and the
//! sandbox image build context):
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

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::os::unix::fs::MetadataExt;
use std::panic::AssertUnwindSafe;
use std::path::{Path, PathBuf};
use std::time::Duration;

use ctx::config::{Config, SandboxConfig};
use ctx::engine::antigravity::AntigravityEngine;
use ctx::engine::claude::ClaudeEngine;
use ctx::engine::codex::CodexEngine;
use ctx::engine::grok::GrokEngine;
use ctx::engine::opencode::OpencodeEngine;
use ctx::engine::{Engine, ExecSpec, ProfileAuth, ShadowKind, TurnEnd, TurnSpec, uuid_v4};
use ctx::sandbox::{SandboxDriver, SandboxId};
use ctx::store::{FsStore, Store};
use ctx::wire::{ContextBudget, ContextBudgetPolicy, Event, Policies, SessionState};
use ctx::{Ctx, SessionSpec};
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
#[path = "common/opencode.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_opencode;
#[path = "common/sandbox.rs"]
#[expect(dead_code, reason = "this binary uses only the sid helper")]
mod common_sandbox;
#[path = "common/shim.rs"]
mod common_shim;
use common_exec::run;
use common_image::TEST_TAG;
use common_live::{
    CLAUDE_MODEL, CODEX_MODEL, LiveEngine, bridge_wait_exec, build_test_image, claude_model,
    create_sandbox, profile_env, run_turn, run_turn_env, seed_state, wait_until, with_live_session,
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

/// The `*.jsonl` transcript files under a directory tree.
fn claude_transcripts(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            found.extend(claude_transcripts(&path));
        } else if path
            .file_name()
            .is_some_and(|name| name.to_string_lossy().ends_with(".jsonl"))
        {
            found.push(path);
        }
    }
    found
}

/// Whether a file name is claude session state: a transcript or history
/// jsonl file.
fn is_claude_state(name: &str) -> bool {
    Path::new(name)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("jsonl"))
}

/// Verifies two concurrent claude sessions wrote isolated transcripts
/// under their own session dirs, kept every shadow symlink intact, and
/// leaked no session state into the shared profile dir.
fn assert_isolated_claude_sessions(
    state_dir: &Path,
    profile_dir: &Path,
    reads: &FsStore,
    first_sid: &str,
    second_sid: &str,
) {
    let engine = ClaudeEngine::new();
    assert_shadow_resolves(&engine, state_dir, first_sid, profile_dir);
    assert_shadow_resolves(&engine, state_dir, second_sid, profile_dir);

    let first_projects = state_dir
        .join("sessions")
        .join(first_sid)
        .join("engine/claude/projects");
    let second_projects = state_dir
        .join("sessions")
        .join(second_sid)
        .join("engine/claude/projects");

    let first_files = claude_transcripts(&first_projects);
    let second_files = claude_transcripts(&second_projects);
    assert!(
        !first_files.is_empty(),
        "first session transcript should land under {}",
        first_projects.display()
    );
    assert!(
        !second_files.is_empty(),
        "second session transcript should land under {}",
        second_projects.display()
    );

    let first_names: BTreeSet<String> = first_files
        .iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    let second_names: BTreeSet<String> = second_files
        .iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert!(
        first_names.is_disjoint(&second_names),
        "transcript ids must not cross sessions: first={first_names:?}, second={second_names:?}"
    );

    let first_session = reads.read_meta(first_sid).unwrap().agents["a1"]
        .engine_sessions
        .get("claude")
        .cloned()
        .expect("first session records a claude session id");
    let second_session = reads.read_meta(second_sid).unwrap().agents["a1"]
        .engine_sessions
        .get("claude")
        .cloned()
        .expect("second session records a claude session id");
    assert_ne!(
        first_session, second_session,
        "claude session ids must be distinct"
    );
    assert!(
        first_names.iter().any(|n| n.contains(&first_session))
            && !first_names.iter().any(|n| n.contains(&second_session)),
        "first transcript matches only first id: {first_names:?} vs {first_session}/{second_session}"
    );
    assert!(
        second_names.iter().any(|n| n.contains(&second_session))
            && !second_names.iter().any(|n| n.contains(&first_session)),
        "second transcript matches only second id: {second_names:?} vs {first_session}/{second_session}"
    );

    let leaked = real_session_state(profile_dir, &is_claude_state);
    assert!(
        leaked.is_empty(),
        "shared profile dir carries no session state: {leaked:?}"
    );
    eprintln!(
        "shared claude profile entries: {:?}",
        profile_entries(profile_dir)
    );
}

/// Two concurrent claude sessions sharing one profile: both complete,
/// each writes its transcript under its own session engine dir with no
/// crossed session ids, all shadow symlinks (including `debug`, `plans`,
/// `plugins`, and `rm-guard`) stay intact, and no session state leaks
/// into the shared profile dir.
#[tokio::test]
#[ignore = "requires the local docker daemon and claude credentials"]
async fn two_claude_sessions_share_one_profile_without_crossing_state() {
    build_test_image().await;
    let live_engine = LiveEngine::claude();
    let (state, profile_dir) = seed_state(&live_engine).await;
    let state_dir = state.path().to_owned();
    let reads = FsStore::open(&state_dir).unwrap();
    let ctx = Ctx::builder()
        .config(Config {
            state_dir: state_dir.clone(),
            sandbox: SandboxConfig {
                image: TEST_TAG.to_owned(),
                ..SandboxConfig::default()
            },
            ..Config::default()
        })
        .build()
        .await
        .unwrap();

    let first_spec = SessionSpec {
        engine: "claude".to_owned(),
        model: Some(claude_model().to_owned()),
        prompt: "Do not use any tools. Reply with exactly: first-ok".to_owned(),
        profiles: BTreeMap::from([("claude".to_owned(), "default".to_owned())]),
        ..SessionSpec::default()
    };
    let second_spec = SessionSpec {
        engine: "claude".to_owned(),
        model: Some(claude_model().to_owned()),
        prompt: "Do not use any tools. Reply with exactly: second-ok".to_owned(),
        profiles: BTreeMap::from([("claude".to_owned(), "default".to_owned())]),
        ..SessionSpec::default()
    };

    let (first_sess, second_sess) = create_session_pair(&ctx, first_spec, second_spec)
        .await
        .expect("both concurrent claude sessions should start");
    let first_sid = first_sess.id().to_owned();
    let second_sid = second_sess.id().to_owned();
    eprintln!("concurrent claude sessions created: first={first_sid}, second={second_sid}");

    let wait = Duration::from_mins(5);
    let done = |events: &[Event]| {
        events.iter().any(|e| {
            matches!(
                e,
                Event::SessionState(s)
                    if s.state == SessionState::Completed || s.state == SessionState::Failed
            )
        })
    };

    let outcome = AssertUnwindSafe(async {
        let (first_events, second_events) = tokio::join!(
            wait_until(&reads, &first_sid, wait, done),
            wait_until(&reads, &second_sid, wait, done),
        );
        assert!(
            first_events
                .iter()
                .any(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Completed)),
            "first session should complete: {first_events:#?}"
        );
        assert!(
            second_events
                .iter()
                .any(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Completed)),
            "second session should complete: {second_events:#?}"
        );
        assert_isolated_claude_sessions(&state_dir, &profile_dir, &reads, &first_sid, &second_sid);
    })
    .catch_unwind()
    .await;

    let (killed_first, killed_second) = tokio::join!(first_sess.kill(), second_sess.kill());
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    killed_first.expect("first sandbox should be destroyed");
    killed_second.expect("second sandbox should be destroyed");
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
        base_url: None,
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

/// Sorted list of `(name, kind)` entries directly inside `dir`, without
/// following symlinks or reading file contents.
fn profile_entries(dir: &Path) -> Vec<(String, &'static str)> {
    let mut entries: Vec<_> = fs::read_dir(dir)
        .unwrap()
        .flatten()
        .map(|entry| {
            let meta = fs::symlink_metadata(entry.path()).unwrap();
            let kind = if meta.file_type().is_symlink() {
                "symlink"
            } else if meta.is_dir() {
                "dir"
            } else {
                "file"
            };
            (entry.file_name().to_string_lossy().into_owned(), kind)
        })
        .collect();
    entries.sort();
    entries
}

/// Verifies two concurrent codex sessions (exec and app-server) wrote
/// isolated rollouts and sqlite files under their own session dirs,
/// kept all shadow symlinks intact, and leaked no session state into
/// the shared profile dir.
fn assert_isolated_codex_sessions(
    state_dir: &Path,
    profile_dir: &Path,
    reads: &FsStore,
    exec_sid: &str,
    app_sid: &str,
) {
    let engine = CodexEngine::new();
    assert_shadow_resolves(&engine, state_dir, exec_sid, profile_dir);
    assert_shadow_resolves(&engine, state_dir, app_sid, profile_dir);

    let exec_dir = state_dir
        .join("sessions")
        .join(exec_sid)
        .join("engine/codex");
    let app_dir = state_dir
        .join("sessions")
        .join(app_sid)
        .join("engine/codex");

    let exec_rollouts = rollout_files(&exec_dir.join("sessions"));
    let app_rollouts = rollout_files(&app_dir.join("sessions"));
    assert!(
        !exec_rollouts.is_empty(),
        "exec session rollout should land under {}",
        exec_dir.display()
    );
    assert!(
        !app_rollouts.is_empty(),
        "app-server session rollout should land under {}",
        app_dir.display()
    );

    let exec_names: BTreeSet<String> = exec_rollouts
        .iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    let app_names: BTreeSet<String> = app_rollouts
        .iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert!(
        exec_names.is_disjoint(&app_names),
        "rollout ids must not cross sessions: exec={exec_names:?}, app={app_names:?}"
    );

    let exec_thread = reads.read_meta(exec_sid).unwrap().agents["a1"]
        .engine_sessions
        .get("codex")
        .cloned()
        .expect("exec session records a codex thread id");
    let app_thread = reads.read_meta(app_sid).unwrap().agents["a1"]
        .engine_sessions
        .get("codex")
        .cloned()
        .expect("app-server session records a codex thread id");
    assert_ne!(exec_thread, app_thread, "thread ids must be distinct");
    assert!(
        exec_names.iter().any(|n| n.contains(&exec_thread))
            && !exec_names.iter().any(|n| n.contains(&app_thread)),
        "exec rollout matches only exec thread: {exec_names:?} vs {exec_thread}/{app_thread}"
    );
    assert!(
        app_names.iter().any(|n| n.contains(&app_thread))
            && !app_names.iter().any(|n| n.contains(&exec_thread)),
        "app rollout matches only app thread: {app_names:?} vs {app_thread}/{exec_thread}"
    );

    let sqlite_sizes = |dir: &Path| -> Vec<(&str, u64)> {
        engine
            .shadow_entries()
            .iter()
            .filter(|e| e.name.ends_with(".sqlite"))
            .map(|e| (e.name, fs::metadata(dir.join(e.name)).unwrap().len()))
            .collect()
    };
    let exec_sqlites = sqlite_sizes(&exec_dir);
    let app_sqlites = sqlite_sizes(&app_dir);
    assert!(
        exec_sqlites.iter().any(|(_, size)| *size > 0),
        "exec session writes sqlite state: {exec_sqlites:?}"
    );
    let turn_meta_size = fs::metadata(app_dir.join("turn_metadata_1.sqlite"))
        .unwrap()
        .len();
    assert!(
        turn_meta_size > 0,
        "app-server session writes turn_metadata_1.sqlite through its shadow link: {app_sqlites:?}"
    );
    eprintln!("exec sqlite sizes: {exec_sqlites:?}");
    eprintln!("app-server sqlite sizes: {app_sqlites:?}");

    let leaked = real_session_state(profile_dir, &is_codex_state);
    assert!(
        leaked.is_empty(),
        "shared profile dir carries no session state: {leaked:?}"
    );
    eprintln!(
        "shared codex profile entries: {:?}",
        profile_entries(profile_dir)
    );
}

/// Starts two sessions concurrently and tears down the surviving sandbox
/// if only one succeeds.
async fn create_session_pair(
    ctx: &Ctx,
    exec_spec: SessionSpec,
    app_spec: SessionSpec,
) -> Result<(ctx::Session, ctx::Session), String> {
    let (exec_res, app_res) =
        tokio::join!(ctx.create_session(exec_spec), ctx.create_session(app_spec));
    match (exec_res, app_res) {
        (Ok(exec_sess), Ok(app_sess)) => Ok((exec_sess, app_sess)),
        (Ok(exec_sess), Err(err)) => {
            let _ = exec_sess.kill().await;
            Err(format!("watched session failed to start: {err:?}"))
        }
        (Err(err), Ok(app_sess)) => {
            let _ = app_sess.kill().await;
            Err(format!("unwatched session failed to start: {err:?}"))
        }
        (Err(exec_err), Err(app_err)) => Err(format!(
            "both sessions failed to start: unwatched={exec_err:?}, watched={app_err:?}"
        )),
    }
}

/// Two concurrent codex sessions sharing one profile across both drives
/// (`exec` and `app-server`): both complete, each writes its rollout
/// and sqlite files (including `turn_metadata_1.sqlite` on app-server)
/// under its own session engine dir with no crossed rollout ids, all
/// shadow symlinks stay intact, and no session state leaks into the
/// shared profile dir.
#[tokio::test]
#[ignore = "requires the local docker daemon and codex credentials"]
async fn two_codex_sessions_share_one_profile_across_both_drives() {
    build_test_image().await;
    let live_engine = LiveEngine::codex();
    let (state, profile_dir) = seed_state(&live_engine).await;
    let state_dir = state.path().to_owned();
    let ctx = Ctx::builder()
        .config(Config {
            state_dir: state_dir.clone(),
            sandbox: SandboxConfig {
                image: TEST_TAG.to_owned(),
                ..SandboxConfig::default()
            },
            ..Config::default()
        })
        .build()
        .await
        .unwrap();

    let exec_spec = SessionSpec {
        engine: "codex".to_owned(),
        model: Some(CODEX_MODEL.to_owned()),
        effort: Some("low".to_owned()),
        prompt: "Do not use any tools. Reply with exactly: exec-ok".to_owned(),
        profiles: BTreeMap::from([("codex".to_owned(), "default".to_owned())]),
        policies: Some(Policies {
            context_budget: Some(ContextBudgetPolicy::Off),
            ..Policies::default()
        }),
        ..SessionSpec::default()
    };
    let app_spec = SessionSpec {
        engine: "codex".to_owned(),
        model: Some(CODEX_MODEL.to_owned()),
        effort: Some("low".to_owned()),
        prompt: "Do not use any tools. Reply with exactly: app-ok".to_owned(),
        profiles: BTreeMap::from([("codex".to_owned(), "default".to_owned())]),
        policies: Some(Policies {
            context_budget: Some(ContextBudgetPolicy::On(ContextBudget {
                ceiling: 1.0,
                steps: Vec::new(),
                kill_at: 40.0,
            })),
            ..Policies::default()
        }),
        ..SessionSpec::default()
    };

    let reads = FsStore::open(&state_dir).unwrap();
    let (exec_sess, app_sess) = create_session_pair(&ctx, exec_spec, app_spec)
        .await
        .expect("both concurrent codex sessions should start");
    let exec_sid = exec_sess.id().to_owned();
    let app_sid = app_sess.id().to_owned();
    eprintln!("concurrent codex sessions created: exec={exec_sid}, app={app_sid}");

    let wait = Duration::from_mins(5);
    let done = |events: &[Event]| {
        events.iter().any(|e| {
            matches!(
                e,
                Event::SessionState(s)
                    if s.state == SessionState::Completed || s.state == SessionState::Failed
            )
        })
    };

    let outcome = AssertUnwindSafe(async {
        let (exec_events, app_events) = tokio::join!(
            wait_until(&reads, &exec_sid, wait, done),
            wait_until(&reads, &app_sid, wait, done),
        );
        assert!(
            exec_events
                .iter()
                .any(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Completed)),
            "exec session should complete: {exec_events:#?}"
        );
        assert!(
            app_events
                .iter()
                .any(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Completed)),
            "app-server session should complete: {app_events:#?}"
        );
        assert_isolated_codex_sessions(&state_dir, &profile_dir, &reads, &exec_sid, &app_sid);
    })
    .catch_unwind()
    .await;

    let (killed_exec, killed_app) = tokio::join!(exec_sess.kill(), app_sess.kill());
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    killed_exec.expect("exec sandbox should be destroyed");
    killed_app.expect("app-server sandbox should be destroyed");
}

/// The opencode data root under the engine's `HOME`, the parent every
/// shadow entry but `.local/state/opencode` nests under.
const OPENCODE_DATA_ROOT: &str = ".local/share/opencode";

const OPENCODE_PROMPT: &str = "Do not use any tools. Reply with exactly: ok";

/// What opencode keeps in a profile that sessions share: its config, the
/// helper binaries it unpacks, and its runtime's compile cache.
const OPENCODE_PROFILE_ROOTS: [&str; 3] =
    [".config/opencode", ".cache/opencode", ".bun/install/cache"];

/// Asserts every real file in the profile is under one of
/// [`OPENCODE_PROFILE_ROOTS`]: no session state, and no credential, which
/// env-kind auth never writes.
fn assert_opencode_profile_is_clean(profile_dir: &Path) {
    let files = real_session_state(profile_dir, &|_| true);
    let leaked: Vec<_> = files
        .iter()
        .filter(|path| {
            !OPENCODE_PROFILE_ROOTS
                .iter()
                .any(|root| path.starts_with(profile_dir.join(root)))
        })
        .collect();
    assert!(
        leaked.is_empty(),
        "the shared profile holds files outside {OPENCODE_PROFILE_ROOTS:?}: {leaked:?}"
    );
    eprintln!("opencode profile files: {files:?}");
}

/// A tool-free opencode turn writes its sqlite store into session-owned
/// state through the nested shadow links, whose real-directory parents
/// and every symlink survive the run; the profile keeps no session
/// state and, on the env-kind path, gains no credential artifact.
#[tokio::test]
#[ignore = "requires the local docker daemon and an OPENROUTER_API_KEY"]
async fn an_opencode_turn_writes_its_state_through_the_shadow_home() {
    let live_engine = LiveEngine::opencode();
    with_live_session(&live_engine, OPENCODE_PROMPT, async |live| {
        common_opencode::author_session_files(live, None);
        let engine = OpencodeEngine::new();
        let auth = profile_env(live.state.path(), &live_engine);
        let (_, outcome) = run_turn_env(
            &live.driver,
            &live.sandbox,
            &engine,
            &common_opencode::turn_spec(None, OPENCODE_PROMPT),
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

        assert_opencode_profile_is_clean(&live.profile_dir);
    })
    .await;
}

/// Whether any file under the tree holds the text as bytes.
fn tree_holds(dir: &Path, text: &str) -> bool {
    real_session_state(dir, &|_| true).iter().any(|path| {
        fs::read(path)
            .unwrap()
            .windows(text.len())
            .any(|window| window == text.as_bytes())
    })
}

/// A shell call gives each session output files of its own beside its
/// store.
fn opencode_pair_prompt(word: &str) -> String {
    format!(
        "Use your shell tool to run exactly this single command: echo {word}\n\
         Then reply with exactly: {word}"
    )
}

/// Two concurrent opencode sessions share one env-kind profile, one on
/// `run` and one on `acp`. Both complete, each keeps its store and its
/// shell output under its own session dir, every shadow link stays
/// intact, and the profile gains only what sessions are meant to share.
#[tokio::test]
#[ignore = "requires the local docker daemon and an OPENROUTER_API_KEY"]
async fn two_opencode_sessions_share_one_profile_across_both_drives() {
    build_test_image().await;
    let live_engine = LiveEngine::opencode();
    let (state, profile_dir) = seed_state(&live_engine).await;
    let state_dir = state.path().to_owned();
    let ctx = Ctx::builder()
        .config(Config {
            state_dir: state_dir.clone(),
            sandbox: SandboxConfig {
                image: TEST_TAG.to_owned(),
                ..SandboxConfig::default()
            },
            ..Config::default()
        })
        .build()
        .await
        .unwrap();
    let words = ["run-side-ok", "acp-side-ok"];
    let spec = |word: &str, budget: ContextBudgetPolicy| SessionSpec {
        engine: live_engine.id.to_owned(),
        model: Some(live_engine.model.to_owned()),
        prompt: opencode_pair_prompt(word),
        profiles: BTreeMap::from([(live_engine.id.to_owned(), "default".to_owned())]),
        policies: Some(Policies {
            context_budget: Some(budget),
            ..Policies::default()
        }),
        ..SessionSpec::default()
    };
    // The ladder decides the drive: off runs `run`, armed runs `acp`.
    let armed = ContextBudgetPolicy::On(ContextBudget {
        ceiling: 1.0,
        steps: Vec::new(),
        kill_at: 40.0,
    });
    let (run_sess, acp_sess) = create_session_pair(
        &ctx,
        spec(words[0], ContextBudgetPolicy::Off),
        spec(words[1], armed),
    )
    .await
    .expect("both concurrent opencode sessions should start");
    let sids = [run_sess.id().to_owned(), acp_sess.id().to_owned()];
    eprintln!("concurrent opencode sessions created: {sids:?}");

    let reads = FsStore::open(&state_dir).unwrap();
    let wait = Duration::from_mins(5);
    let done = |events: &[Event]| {
        events.iter().any(|e| {
            matches!(e, Event::SessionState(s)
                if s.state == SessionState::Completed || s.state == SessionState::Failed)
        })
    };
    let outcome = AssertUnwindSafe(async {
        let (run_events, acp_events) = tokio::join!(
            wait_until(&reads, &sids[0], wait, done),
            wait_until(&reads, &sids[1], wait, done),
        );
        for events in [&run_events, &acp_events] {
            let completed = events
                .iter()
                .any(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Completed));
            assert!(completed, "both sessions complete: {events:#?}");
        }

        let engine = OpencodeEngine::new();
        let session_dirs = sids
            .each_ref()
            .map(|sid| state_dir.join("sessions").join(sid));
        let raw = session_dirs
            .each_ref()
            .map(|dir| tree_holds(&dir.join("raw"), "jsonrpc"));
        assert_eq!(raw, [false, true], "one session per drive");
        let native = sids.each_ref().map(|sid| {
            reads.read_meta(sid).unwrap().agents["a1"].engine_sessions["opencode"].clone()
        });
        assert_ne!(native[0], native[1], "engine session ids must be distinct");
        for (own, other) in [(0, 1), (1, 0)] {
            assert_shadow_resolves(&engine, &state_dir, &sids[own], &profile_dir);
            let engine_dir = session_dirs[own].join("engine/opencode");
            assert!(tree_holds(&engine_dir, &native[own]), "its own session");
            assert!(
                !tree_holds(&engine_dir, &native[other]) && !tree_holds(&engine_dir, words[other]),
                "session {} holds state of the other",
                sids[own]
            );
            let shell = engine_dir.join(OPENCODE_DATA_ROOT).join("shell");
            assert!(
                tree_holds(&shell, words[own]),
                "the shell output lands under {}",
                shell.display()
            );
        }
        assert_opencode_profile_is_clean(&profile_dir);
    })
    .catch_unwind()
    .await;

    let (killed_run, killed_acp) = tokio::join!(run_sess.kill(), acp_sess.kill());
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    killed_run.expect("the run sandbox should be destroyed");
    killed_acp.expect("the acp sandbox should be destroyed");
}

fn grok_turn_spec(engine_session: Option<&str>, prompt: &str) -> TurnSpec {
    TurnSpec {
        engine_session: engine_session.map(str::to_owned),
        agent: "a1".to_owned(),
        prompt: prompt.to_owned(),
        model: LiveEngine::grok_env().model.to_owned(),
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
        base_url: None,
    }
}

/// Authors the grok adapter's session-owned files and the turn's
/// prompt file into the session's engine-state dir, as the session
/// manager does before every exec, then runs the turn in the given
/// sandbox with `extra_env` layered onto the exec.
async fn run_grok_turn(
    live: &common_live::LiveSession,
    sandbox: &SandboxId,
    engine: &GrokEngine,
    spec: &TurnSpec,
    extra_env: &[(String, String)],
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
    let (_, outcome) = run_turn_env(&live.driver, sandbox, engine, spec, extra_env).await;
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
#[ignore = "requires the local docker daemon and an XAI_API_KEY"]
async fn a_grok_turn_writes_its_state_through_the_shadow_home_and_survives_recreation() {
    let live_engine = LiveEngine::grok_env();
    with_live_session(&live_engine, GROK_FACT_PROMPT, async |live| {
        let engine = GrokEngine::new();
        let auth = profile_env(live.state.path(), &live_engine);
        let outcome = run_grok_turn(
            live,
            &live.sandbox,
            &engine,
            &grok_turn_spec(None, GROK_FACT_PROMPT),
            &auth,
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
        for artifact in ["auth.json", "auth.json.lock"] {
            assert!(
                !live.profile_dir.join(artifact).exists(),
                "env-kind auth persists no {artifact} in the profile"
            );
        }
        eprintln!(
            "turn 1 ok: session {session} landed session-side; profile entries: {:?}",
            profile_entries(&live.profile_dir)
        );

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
                &auth,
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

/// Verifies two concurrent grok sessions (exec and watched ACP) wrote
/// isolated session trees under their own session dirs, kept every
/// shadow symlink intact, and leaked no session state into the shared
/// profile dir.
fn assert_isolated_grok_sessions(
    state_dir: &Path,
    profile_dir: &Path,
    reads: &FsStore,
    exec_sid: &str,
    acp_sid: &str,
) {
    let engine = GrokEngine::new();
    assert_shadow_resolves(&engine, state_dir, exec_sid, profile_dir);
    assert_shadow_resolves(&engine, state_dir, acp_sid, profile_dir);

    let exec_session = reads.read_meta(exec_sid).unwrap().agents["a1"]
        .engine_sessions
        .get("grok")
        .cloned()
        .expect("exec session records a grok session id");
    let acp_session = reads.read_meta(acp_sid).unwrap().agents["a1"]
        .engine_sessions
        .get("grok")
        .cloned()
        .expect("watched ACP session records a grok session id");
    assert_ne!(
        exec_session, acp_session,
        "grok session ids must be distinct"
    );

    let exec_sessions_dir = state_dir
        .join("sessions")
        .join(exec_sid)
        .join("engine/grok/sessions/%2Fworkspace");
    let acp_sessions_dir = state_dir
        .join("sessions")
        .join(acp_sid)
        .join("engine/grok/sessions/%2Fworkspace");

    assert!(
        exec_sessions_dir
            .join(&exec_session)
            .join("summary.json")
            .is_file(),
        "exec session record should land under {}",
        exec_sessions_dir.display()
    );
    assert!(
        !exec_sessions_dir.join(&acp_session).exists(),
        "exec session dir must not hold the ACP session id {acp_session}"
    );
    assert!(
        acp_sessions_dir
            .join(&acp_session)
            .join("summary.json")
            .is_file(),
        "ACP session record should land under {}",
        acp_sessions_dir.display()
    );
    assert!(
        !acp_sessions_dir.join(&exec_session).exists(),
        "ACP session dir must not hold the exec session id {exec_session}"
    );

    let leaked = real_session_state(profile_dir, &is_grok_state);
    assert!(
        leaked.is_empty(),
        "shared profile dir carries no session state: {leaked:?}"
    );
    for artifact in ["auth.json", "auth.json.lock"] {
        assert!(
            !profile_dir.join(artifact).exists(),
            "env-kind auth persists no {artifact} in the shared profile"
        );
    }
    eprintln!(
        "shared grok profile entries: {:?}",
        profile_entries(profile_dir)
    );
}

/// Two concurrent grok sessions sharing one env-kind profile across
/// both drives (unwatched exec and watched ACP): both complete, each
/// writes its session tree under its own session engine dir with no
/// crossed session ids, every shadow symlink stays intact, and no
/// session state leaks into the shared profile dir.
#[tokio::test]
#[ignore = "requires the local docker daemon and an XAI_API_KEY"]
async fn two_grok_sessions_share_one_profile_across_both_drives() {
    build_test_image().await;
    let live_engine = LiveEngine::grok_env();
    let (state, profile_dir) = seed_state(&live_engine).await;
    let state_dir = state.path().to_owned();
    let ctx = Ctx::builder()
        .config(Config {
            state_dir: state_dir.clone(),
            sandbox: SandboxConfig {
                image: TEST_TAG.to_owned(),
                ..SandboxConfig::default()
            },
            ..Config::default()
        })
        .build()
        .await
        .unwrap();

    let exec_spec = SessionSpec {
        engine: "grok".to_owned(),
        model: Some(live_engine.model.to_owned()),
        effort: Some("low".to_owned()),
        prompt: "Do not use any tools. Reply with exactly: exec-ok".to_owned(),
        profiles: BTreeMap::from([("grok".to_owned(), "default".to_owned())]),
        policies: Some(Policies {
            context_budget: Some(ContextBudgetPolicy::Off),
            ..Policies::default()
        }),
        ..SessionSpec::default()
    };
    let acp_spec = SessionSpec {
        engine: "grok".to_owned(),
        model: Some(live_engine.model.to_owned()),
        effort: Some("low".to_owned()),
        prompt: "Do not use any tools. Reply with exactly: acp-ok".to_owned(),
        profiles: BTreeMap::from([("grok".to_owned(), "default".to_owned())]),
        policies: Some(Policies {
            context_budget: Some(ContextBudgetPolicy::On(ContextBudget {
                ceiling: 1.0,
                steps: Vec::new(),
                kill_at: 40.0,
            })),
            ..Policies::default()
        }),
        ..SessionSpec::default()
    };

    let reads = FsStore::open(&state_dir).unwrap();
    let (exec_sess, acp_sess) = create_session_pair(&ctx, exec_spec, acp_spec)
        .await
        .expect("both concurrent grok sessions should start");
    let exec_sid = exec_sess.id().to_owned();
    let acp_sid = acp_sess.id().to_owned();
    eprintln!("concurrent grok sessions created: exec={exec_sid}, acp={acp_sid}");

    let wait = Duration::from_mins(5);
    let done = |events: &[Event]| {
        events.iter().any(|e| {
            matches!(
                e,
                Event::SessionState(s)
                    if s.state == SessionState::Completed || s.state == SessionState::Failed
            )
        })
    };

    let outcome = AssertUnwindSafe(async {
        let (exec_events, acp_events) = tokio::join!(
            wait_until(&reads, &exec_sid, wait, done),
            wait_until(&reads, &acp_sid, wait, done),
        );
        assert!(
            exec_events
                .iter()
                .any(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Completed)),
            "exec session should complete: {exec_events:#?}"
        );
        assert!(
            acp_events
                .iter()
                .any(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Completed)),
            "ACP session should complete: {acp_events:#?}"
        );
        assert_isolated_grok_sessions(&state_dir, &profile_dir, &reads, &exec_sid, &acp_sid);
    })
    .catch_unwind()
    .await;

    let (killed_exec, killed_acp) = tokio::join!(exec_sess.kill(), acp_sess.kill());
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    killed_exec.expect("exec sandbox should be destroyed");
    killed_acp.expect("ACP sandbox should be destroyed");
}

/// What the antigravity CLI keeps in a profile besides the shadow links. All
/// but the last are files; `cli.log` is a link the CLI makes itself.
const ANTIGRAVITY_PROFILE_FILES: [&str; 8] = [
    ".gemini/antigravity-cli/antigravity-oauth-token",
    ".gemini/antigravity-cli/antigravity-oauth-token-unified",
    ".gemini/antigravity-cli/antigravity-oauth-token-unified-session",
    ".gemini/antigravity-cli/installation_id",
    ".gemini/antigravity-cli/jetski_state.pbtxt",
    ".gemini/config/.migrated",
    ".gemini/config/config.json",
    ".gemini/antigravity-cli/cli.log",
];

/// How long a token has to be good for before two processes start on it at
/// once: both would renew it with the same refresh token otherwise.
const ANTIGRAVITY_TOKEN_LEFT: Duration = Duration::from_mins(10);

/// Every file and link under a directory, relative to it.
fn tree(root: &Path, dir: &Path) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if fs::symlink_metadata(&path).unwrap().is_dir() {
            names.extend(tree(root, &path));
        } else {
            let name = path.strip_prefix(root).unwrap();
            names.insert(name.to_string_lossy().into_owned());
        }
    }
    names
}

/// Renews a token that runs out soon, which one command does alone.
async fn renew_antigravity_token(ctx: &Ctx, engine: &LiveEngine) {
    let left = engine.token_left().expect("the login is leased");
    if left < ANTIGRAVITY_TOKEN_LEFT {
        // The CLI renews a token only once it has expired.
        tokio::time::sleep(left).await;
        ctx.engine_models(engine.id, "default").await.unwrap();
    }
    assert!(engine.token_left() >= Some(ANTIGRAVITY_TOKEN_LEFT));
}

/// Two concurrent antigravity sessions share one profile. Both complete,
/// each keeps its conversation and what its command printed under its own
/// session dir, every shadow link stays intact, and the profile gains only
/// what sessions are meant to share.
#[tokio::test]
#[ignore = "requires the local docker daemon and an antigravity login"]
async fn two_antigravity_sessions_share_one_profile() {
    build_test_image().await;
    let live_engine = LiveEngine::antigravity();
    let (state, profile_dir) = seed_state(&live_engine).await;
    let state_dir = state.path().to_owned();
    let ctx = Ctx::builder()
        .config(Config {
            state_dir: state_dir.clone(),
            sandbox: SandboxConfig {
                image: TEST_TAG.to_owned(),
                ..SandboxConfig::default()
            },
            ..Config::default()
        })
        .build()
        .await
        .unwrap();
    renew_antigravity_token(&ctx, &live_engine).await;
    let words = ["first-side-ok", "second-side-ok"];
    let spec = |word: &str| SessionSpec {
        engine: live_engine.id.to_owned(),
        model: Some(live_engine.model.to_owned()),
        effort: Some("low".to_owned()),
        prompt: format!(
            "Use your run_command tool to run exactly this single command: echo {word}\n\
             Then reply with exactly: {word}"
        ),
        profiles: BTreeMap::from([(live_engine.id.to_owned(), "default".to_owned())]),
        ..SessionSpec::default()
    };
    let (first, second) = create_session_pair(&ctx, spec(words[0]), spec(words[1]))
        .await
        .expect("both concurrent antigravity sessions should start");
    let sids = [first.id().to_owned(), second.id().to_owned()];
    eprintln!("concurrent antigravity sessions created: {sids:?}");

    let reads = FsStore::open(&state_dir).unwrap();
    let wait = Duration::from_mins(5);
    let ended = |events: &[Event], state: SessionState| {
        let ended = |e: &Event| matches!(e, Event::SessionState(s) if s.state == state);
        events.iter().any(ended)
    };
    let done = |events: &[Event]| {
        ended(events, SessionState::Completed) || ended(events, SessionState::Failed)
    };
    let outcome = AssertUnwindSafe(async {
        let (first_events, second_events) = tokio::join!(
            wait_until(&reads, &sids[0], wait, done),
            wait_until(&reads, &sids[1], wait, done),
        );
        for events in [&first_events, &second_events] {
            assert!(ended(events, SessionState::Completed), "{events:#?}");
        }
        let engine = AntigravityEngine::new();
        let native = sids.each_ref().map(|sid| {
            reads.read_meta(sid).unwrap().agents["a1"].engine_sessions["antigravity"].clone()
        });
        assert_ne!(native[0], native[1], "conversation ids must be distinct");
        for (own, other) in [(0, 1), (1, 0)] {
            assert_shadow_resolves(&engine, &state_dir, &sids[own], &profile_dir);
            let dir = state_dir.join("sessions").join(&sids[own]);
            let dir = dir.join("engine/antigravity");
            let conversations = dir.join(".gemini/antigravity-cli/conversations");
            assert!(conversations.join(format!("{}.db", native[own])).is_file());
            assert!(tree_holds(&dir, words[own]), "its own output");
            for foreign in [&native[other][..], words[other]] {
                assert!(!tree_holds(&dir, foreign), "{} holds {foreign}", sids[own]);
            }
        }
        let shadow = engine.shadow_entries().iter().map(|entry| entry.name);
        let known: BTreeSet<&str> = shadow.chain(ANTIGRAVITY_PROFILE_FILES).collect();
        let found = tree(&profile_dir, &profile_dir);
        eprintln!("antigravity profile entries: {found:#?}");
        let leaked: Vec<_> = found
            .iter()
            .filter(|name| !known.contains(name.as_str()))
            .collect();
        assert!(leaked.is_empty(), "the shared profile holds {leaked:?}");
    })
    .catch_unwind()
    .await;

    let (killed_first, killed_second) = tokio::join!(first.kill(), second.kill());
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    killed_first.expect("the first sandbox should be destroyed");
    killed_second.expect("the second sandbox should be destroyed");
}
