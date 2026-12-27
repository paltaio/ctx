//! The stderr seam through the session layer: every stderr line reaches
//! the raw turn log, parsers overriding the default stderr feed
//! normalize meaningful lines into events (codex suppressing its benign
//! lines, opencode and grok stripping ANSI color from every line), and
//! a codex lost-thread failure on a resume clears the stored engine
//! session so the next attempt starts a fresh conversation.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use ctx::harness::HarnessConfig;
use ctx::session::ManagerConfig;
use ctx::store::Store;
use ctx::wire::{EngineDeathPolicy, Event, Policies, SessionState};

#[path = "common/antigravity.rs"]
#[expect(dead_code, reason = "this binary uses only part of the frames")]
mod common_antigravity;
#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
use common_fake::{
    EXIT_OK, Rig, ScriptEngine, create_spec, final_line, lines, rig, sleep_line, wait_state,
    wait_until,
};

/// The codex lost-thread failure as it rides stderr: exit 1 follows,
/// with no terminal event on stdout.
const LOST_STDERR: &str = "#stderr Error: thread/resume: thread/resume failed: no rollout found \
                           for thread id th-1 (code -32600)";

fn codex_rig(scripts: &[String]) -> Rig {
    common_fake::rig_with(
        ScriptEngine::codex_parsed(scripts),
        ManagerConfig::default(),
        HarnessConfig::default(),
    )
}

// Codex-shaped stream lines for the codex-parsed engine.

fn thread_line(id: &str) -> String {
    format!(r#"{{"type":"thread.started","thread_id":"{id}"}}"#)
}

fn message_line(text: &str) -> String {
    format!(
        r#"{{"type":"item.completed","item":{{"id":"m1","type":"agent_message","text":"{text}"}}}}"#
    )
}

const TURN_COMPLETED: &str =
    r#"{"type":"turn.completed","usage":{"input_tokens":1,"output_tokens":1}}"#;

fn completed_turn(thread: &str, text: &str) -> String {
    lines(&[
        thread_line(thread),
        message_line(text),
        TURN_COMPLETED.to_owned(),
    ])
}

/// The verbatim raw log of one turn.
fn raw_log(rig: &Rig, sid: &str, turn: &str) -> String {
    std::fs::read_to_string(
        rig.state_dir()
            .join("sessions")
            .join(sid)
            .join("raw")
            .join(turn),
    )
    .unwrap()
}

fn logs(events: &[Event]) -> Vec<String> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::Log(l) => Some(l.message.clone()),
            _ => None,
        })
        .collect()
}

fn died(events: &[Event]) -> Vec<(u32, String)> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::EngineDied(d) => Some((d.attempt, d.detail.clone())),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn stderr_lines_reach_the_raw_log_and_the_default_feed_stays_silent() {
    let rig = rig(&[lines(&[
        "#stderr oops from the engine",
        &final_line("done"),
        EXIT_OK,
    ])]);
    let sid = rig
        .manager
        .create_session(create_spec("do it"))
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;

    let raw = raw_log(&rig, &sid, "t0001-a1");
    assert!(
        raw.contains("oops from the engine"),
        "stderr must be in the raw log, got:\n{raw}"
    );
    assert!(raw.contains(r#"{"final":"done"}"#), "stdout stays recorded");
    // The fake parser keeps the default no-op stderr feed, so the line
    // yields no event.
    assert!(
        !logs(&events).iter().any(|m| m.contains("oops")),
        "the default stderr feed must yield no events"
    );
}

#[tokio::test]
async fn an_overriding_parser_normalizes_stderr_into_events() {
    let rig = codex_rig(&[lines(&[
        thread_line("th-1"),
        "#stderr Reading prompt from stdin...".to_owned(),
        "#stderr something went sideways".to_owned(),
        message_line("done"),
        TURN_COMPLETED.to_owned(),
    ])]);
    let sid = rig
        .manager
        .create_session(create_spec("do it"))
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;

    let logs = logs(&events);
    assert!(
        logs.iter()
            .any(|m| m == "codex stderr: something went sideways"),
        "meaningful stderr must surface as a log event, got {logs:?}"
    );
    assert!(
        !logs.iter().any(|m| m.contains("Reading prompt")),
        "benign stderr stays suppressed, got {logs:?}"
    );
    // Both lines are forensically recorded whatever normalization drops.
    let raw = raw_log(&rig, &sid, "t0001-a1");
    assert!(raw.contains("Reading prompt from stdin..."));
    assert!(raw.contains("something went sideways"));
}

fn opencode_rig(scripts: &[String]) -> Rig {
    common_fake::rig_with(
        ScriptEngine::opencode_parsed(scripts),
        ManagerConfig::default(),
        HarnessConfig::default(),
    )
}

// Opencode-shaped stream lines for the opencode-parsed engine: every
// event carries the session id, and `step_finish` closes the turn.

fn opencode_line(kind: &str, part: &str) -> String {
    format!(r#"{{"type":"{kind}","timestamp":1,"sessionID":"ses_1","part":{{{part}}}}}"#)
}

/// The permission auto-reject warning as the CLI colors it despite
/// `TERM=dumb`; the one stderr line a clean opencode turn can carry.
const COLORED_STDERR: &str = "#stderr \u{1b}[93m\u{1b}[1m! \u{1b}[0mpermission requested: \
                              external_directory (/tmp/*); auto-rejecting";

#[tokio::test]
async fn the_opencode_parser_strips_ansi_from_stderr_before_surfacing_it() {
    let rig = opencode_rig(&[lines(&[
        opencode_line("step_start", r#""type":"step-start""#),
        COLORED_STDERR.to_owned(),
        opencode_line("text", r#""type":"text","text":"done""#),
        opencode_line(
            "step_finish",
            r#""type":"step-finish","reason":"stop","tokens":{"total":3,"input":1,"output":1,"reasoning":0,"cache":{"write":0,"read":1}},"cost":0.1"#,
        ),
    ])]);
    let sid = rig
        .manager
        .create_session(create_spec("do it"))
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;

    let logs = logs(&events);
    assert!(
        logs.iter().any(|m| m
            == "opencode stderr: ! permission requested: external_directory (/tmp/*); \
                auto-rejecting"),
        "the stderr line surfaces ANSI-stripped as a log event, got {logs:?}"
    );
    assert!(
        !logs.iter().any(|m| m.contains('\u{1b}')),
        "no escape sequence reaches an event, got {logs:?}"
    );
    // The raw log keeps the line verbatim, color included.
    let raw = raw_log(&rig, &sid, "t0001-a1");
    assert!(raw.contains("\u{1b}[93m\u{1b}[1m! \u{1b}[0mpermission requested"));
}

fn grok_rig(scripts: &[String]) -> Rig {
    common_fake::rig_with(
        ScriptEngine::grok_parsed(scripts),
        ManagerConfig::default(),
        HarnessConfig::default(),
    )
}

/// The failed-remote-restore line as it arrives ANSI-colored in the
/// wild; a clean grok run keeps stderr empty, so the mirror shapes are
/// the stderr surface.
const GROK_COLORED_STDERR: &str = "#stderr \u{1b}[31mError: Failed to restore session from \
                                   remote: boom 404 Not Found\u{1b}[0m";

#[tokio::test]
async fn the_grok_parser_strips_ansi_from_stderr_before_surfacing_it() {
    let rig = grok_rig(&[lines(&[
        r#"{"type":"text","data":"done"}"#.to_owned(),
        GROK_COLORED_STDERR.to_owned(),
        r#"{"type":"end","stopReason":"end_turn","sessionId":"a1b2","usage":{"input_tokens":3,"output_tokens":1,"cache_read_input_tokens":0,"cache_creation_input_tokens":0},"num_turns":1,"total_cost_usd":0.001}"#.to_owned(),
    ])]);
    let sid = rig
        .manager
        .create_session(create_spec("do it"))
        .await
        .unwrap();
    // The session completes: the restore-failure text never flags a
    // lost session once stdout carried an owned event.
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;

    let logs = logs(&events);
    assert!(
        logs.iter().any(|m| m
            == "grok stderr: Error: Failed to restore session from remote: boom 404 Not Found"),
        "the stderr line surfaces ANSI-stripped as a log event, got {logs:?}"
    );
    assert!(
        !logs.iter().any(|m| m.contains('\u{1b}')),
        "no escape sequence reaches an event, got {logs:?}"
    );
    // The raw log keeps the line verbatim, color included.
    let raw = raw_log(&rig, &sid, "t0001-a1");
    assert!(raw.contains("\u{1b}[31mError: Failed to restore session from remote"));
}

#[tokio::test]
async fn antigravity_stderr_stays_in_the_raw_log() {
    let mut script = common_antigravity::handshake();
    // Nothing is read once the turn is over, so the line comes while the
    // engine still has requests to wait for.
    script.insert(
        3,
        "#stderr E1227 10:00:00 errorreport.go:271] Error 401, Message: provider said no"
            .to_owned(),
    );
    script.push(common_antigravity::failure(
        1,
        "Error 401, Message: signed out, Status: UNAUTHENTICATED, Details: []",
    ));
    script.push(common_antigravity::ended_unmetered());
    let rig = common_fake::rig_with(
        ScriptEngine::antigravity_acp(&[lines(&script)]),
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let mut spec = create_spec("do it");
    spec.policies = Some(Policies {
        engine_death: Some(EngineDeathPolicy { resume_attempts: 0 }),
        ..Policies::default()
    });
    let sid = rig.manager.create_session(spec).await.unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Failed).await;

    assert!(raw_log(&rig, &sid, "t0001-a1").contains("provider said no"));
    let logs = logs(&events);
    assert!(
        !logs.iter().any(|m| m.contains("provider said no")),
        "the CLI's log must not reach an event, got {logs:?}"
    );
    assert!(
        logs.iter()
            .any(|m| m == "antigravity turn failed: Error 401 UNAUTHENTICATED: signed out"),
        "the turn says why it failed, got {logs:?}"
    );
}

/// Waits until the session has completed `n` times.
async fn wait_completions(rig: &Rig, sid: &str, n: usize) -> Vec<Event> {
    wait_until(&rig.store, sid, |events| {
        events
            .iter()
            .filter(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Completed))
            .count()
            >= n
    })
    .await
}

#[tokio::test]
async fn a_lost_thread_on_a_resume_clears_the_session_and_retries_fresh() {
    // Turn 1 completes on thread th-1; turn 2 resumes it and dies with
    // the lost-thread stderr line and exit 1 (no terminal event); turn 3
    // is the engine-death resume, which must start a fresh conversation.
    let rig = codex_rig(&[
        completed_turn("th-1", "first"),
        lines(&[LOST_STDERR, "#exit 1"]),
        completed_turn("th-2", "second"),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("do it"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    rig.manager
        .send(&sid, None, "pick it back up", None, None, None, true, false)
        .await
        .unwrap();
    let events = wait_completions(&rig, &sid, 2).await;

    // The resume carried the stored thread; the retry after the lost
    // signal did not.
    let sessions: Vec<Option<String>> = rig
        .engine
        .specs()
        .into_iter()
        .map(|s| s.engine_session)
        .collect();
    assert_eq!(
        sessions,
        vec![None, Some("th-1".to_owned()), None],
        "the retry must start a fresh conversation"
    );

    // The death counted once, against the normal budget.
    assert_eq!(
        died(&events),
        vec![(1, "engine process exited with failure".to_owned())]
    );
    // The discontinuity is logged.
    assert!(
        logs(&events)
            .iter()
            .any(|m| m.contains("engine session th-1 no longer exists engine-side")),
        "the discontinuity must be logged, got {:?}",
        logs(&events)
    );
    // The fresh conversation's id is the stored reference now.
    let meta = rig.store.read_meta(&sid).unwrap();
    assert_eq!(
        meta.agents["a1"]
            .engine_sessions
            .get("fake")
            .map(String::as_str),
        Some("th-2")
    );
    // The failure line is forensically recorded.
    assert!(raw_log(&rig, &sid, "t0002-a1").contains("no rollout found"));
}

#[tokio::test]
async fn a_lost_thread_retry_still_carries_the_definition_extra() {
    // A definition-spawned agent loses its thread: the retry's spec has
    // no engine session but keeps the per-agent extra, so the codex
    // adapter re-prepends it to the fresh thread's first turn.
    let rig = codex_rig(&[
        // The root idles long enough for the spawn, then completes.
        lines(&[
            sleep_line(800),
            thread_line("th-root"),
            message_line("rooted"),
            TURN_COMPLETED.to_owned(),
        ]),
        completed_turn("th-child", "first"),
        // The root's follow-up turn consuming the child's notice.
        completed_turn("th-root", "noted"),
        lines(&[
            "#stderr Error: thread/resume: thread/resume failed: no rollout found for thread id th-child (code -32600)",
            "#exit 1",
        ]),
        completed_turn("th-fresh", "second"),
        // The revived child's re-completion revives the root.
        completed_turn("th-root", "settled"),
    ]);
    let mut spec = create_spec("orchestrate");
    spec.agents = Some(std::collections::BTreeMap::from([(
        "worker".to_owned(),
        ctx::wire::AgentDefinition {
            engine: Some("fake".to_owned()),
            model: Some("fake-1".to_owned()),
            effort: None,
            max_turns: None,
            system_prompt_extra: Some("WORKER EXTRA".to_owned()),
            tools: None,
        },
    )]));
    let sid = rig.manager.create_session(spec).await.unwrap();
    rig.manager
        .spawn_agent(
            &sid,
            "a1",
            ctx::session::SpawnSpec {
                engine: None,
                model: None,
                effort: None,
                prompt: "work".to_owned(),
                agent: Some("worker".to_owned()),
            },
        )
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    rig.manager
        .send(
            &sid,
            Some("a2"),
            "pick it back up",
            None,
            None,
            None,
            false,
            false,
        )
        .await
        .unwrap();
    wait_completions(&rig, &sid, 2).await;

    let child: Vec<(Option<String>, Option<String>)> = rig
        .engine
        .specs()
        .into_iter()
        .filter(|s| s.system_prompt_extra.is_some())
        .map(|s| (s.engine_session, s.system_prompt_extra))
        .collect();
    let extra = Some("WORKER EXTRA".to_owned());
    assert_eq!(
        child,
        vec![
            (None, extra.clone()),
            (Some("th-child".to_owned()), extra.clone()),
            (None, extra),
        ],
        "the fresh retry keeps the extra with no thread to resume"
    );
}

#[tokio::test]
async fn a_lost_signal_on_a_first_turn_changes_nothing() {
    // A first turn has no engine session to lose; the lost signal is
    // ignored and the death is handled as any other.
    let rig = codex_rig(&[
        lines(&[LOST_STDERR, "#exit 1"]),
        completed_turn("th-1", "done"),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("do it"))
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;

    assert_eq!(
        died(&events),
        vec![(1, "engine process exited with failure".to_owned())]
    );
    assert!(
        !logs(&events)
            .iter()
            .any(|m| m.contains("no longer exists engine-side")),
        "no discontinuity may be logged for a first turn"
    );
}
