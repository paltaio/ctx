//! Shared plumbing for live grok tests: session-file authoring into the
//! session's engine state, exec-path turn running, and the assertions
//! every grok live binary repeats - the config inoculation, the marker
//! landing, and the leftover-container check.

use std::fs;
use std::path::PathBuf;
use std::time::Duration;

use ctx::engine::grok::GrokEngine;
use ctx::engine::{Engine, ExecSpec, ProfileAuth, TurnOutcome, TurnSpec};
use ctx::sandbox::{DockerDriver, SESSION_LABEL, SandboxDriver};
use ctx::wire::Event;

use crate::common_exec::run;
use crate::common_live::LiveSession;

/// The model every live grok turn pins, always at low effort.
pub(crate) const MODEL: &str = "grok-4.5";

pub(crate) const MARKER_PROMPT: &str = "Use your write tool to create the file \
    /workspace/marker.txt containing exactly this single line: ctx-live-check\n\
    Then reply with exactly: done";

pub(crate) fn turn_spec(engine_session: Option<&str>, prompt: &str) -> TurnSpec {
    TurnSpec {
        engine_session: engine_session.map(str::to_owned),
        agent: "a1".to_owned(),
        prompt: prompt.to_owned(),
        model: MODEL.to_owned(),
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

/// The session's grok engine-state dir on the host, the target of the
/// profile's shadow symlinks.
pub(crate) fn engine_state(live: &LiveSession) -> PathBuf {
    live.state
        .path()
        .join("sessions")
        .join(&live.sid)
        .join("engine/grok")
}

/// Authors the adapter's session-owned files into the session's
/// engine-state dir, as the session manager does before the first turn,
/// so grok reads its authored config through the profile's shadow
/// symlinks.
pub(crate) fn author_session_files(live: &LiveSession, engine: &GrokEngine) {
    let dir = engine_state(live);
    for file in engine.session_files(None, None, &ProfileAuth::default()) {
        fs::write(dir.join(&file.name), file.content).unwrap();
    }
}

/// Materializes the turn's declared files into the session's
/// engine-state dir, as the session manager does before every exec;
/// for a grok exec turn that is the per-agent prompt file the argv
/// names, and a watched turn declares none.
pub(crate) fn write_turn_files(live: &LiveSession, engine: &GrokEngine, spec: &TurnSpec) {
    let dir = engine_state(live);
    for file in engine.turn_files(spec) {
        fs::write(dir.join(&file.name), file.content).unwrap();
    }
}

/// Writes the turn's prompt file, runs the adapter-built exec to
/// completion with extra env pairs layered on, and feeds its stream
/// through the turn's own parser, returning the events, the parser's
/// occupancy snapshot, and the settled outcome.
pub(crate) async fn run_grok_turn(
    live: &LiveSession,
    engine: &GrokEngine,
    spec: &TurnSpec,
    extra_env: &[(String, String)],
) -> (Vec<Event>, Option<u64>, TurnOutcome) {
    write_turn_files(live, engine, spec);
    let mut exec = engine.turn_command(spec);
    if let ExecSpec::Sandbox { env, .. } = &mut exec {
        env.extend(extra_env.iter().cloned());
    }
    let (code, stdout, stderr) = tokio::time::timeout(
        Duration::from_mins(5),
        run(&live.driver, &live.sandbox, &exec),
    )
    .await
    .expect("the turn should finish within five minutes");
    assert_eq!(code, 0, "the engine should exit 0; stderr: {stderr}");
    let mut parser = engine.turn_parser(spec);
    let mut events = Vec::new();
    for line in stdout.lines() {
        events.extend(parser.feed_line(line));
    }
    let occupancy = parser.occupancy();
    (events, occupancy, parser.finish())
}

/// Asserts the authored config inoculated the bootstrap: the
/// session-owned `config.toml` stays byte-identical to the authored
/// content, the profile's `config.toml` entry stays a symlink, and no
/// `.config-init.lock` appeared in the profile home.
pub(crate) fn assert_config_inoculated(live: &LiveSession, engine: &GrokEngine) {
    let content = fs::read_to_string(engine_state(live).join("config.toml")).unwrap();
    let authored = engine
        .session_files(None, None, &ProfileAuth::default())
        .into_iter()
        .find(|file| file.name == "config.toml")
        .expect("the adapter authors config.toml")
        .content;
    assert_eq!(
        content, authored,
        "the bootstrap should leave the authored config byte-identical"
    );
    let link = fs::symlink_metadata(live.profile_dir.join("config.toml")).unwrap();
    assert!(
        link.file_type().is_symlink(),
        "the profile's config.toml entry should still be a symlink"
    );
    assert!(
        !live.profile_dir.join(".config-init.lock").exists(),
        "the bootstrap should not have written config.toml"
    );
}

/// Asserts the marker turn's observable results: a final non-empty
/// `agent.text` on the stream and the marker file in the host-mounted
/// workspace.
pub(crate) fn assert_marker_landed(live: &LiveSession, events: &[Event]) {
    let text = events
        .iter()
        .any(|e| matches!(e, Event::AgentText(t) if t.r#final == Some(true) && !t.text.is_empty()));
    assert!(text, "a final agent.text arrives; events: {events:?}");
    let marker = live
        .state
        .path()
        .join("sessions")
        .join(&live.sid)
        .join("workspace/marker.txt");
    let content = fs::read_to_string(&marker).expect("the file lands in the host workspace");
    assert_eq!(content.trim(), "ctx-live-check");
}

/// Asserts no container of the session survives the run.
pub(crate) async fn assert_no_leftover(sid: &str) {
    let driver = DockerDriver::connect().expect("the daemon endpoint should parse");
    let leftover = driver
        .list(&[format!("{SESSION_LABEL}={sid}")])
        .await
        .expect("the labeled containers should list");
    let ids: Vec<&str> = leftover.iter().map(|info| info.id.as_str()).collect();
    assert!(ids.is_empty(), "containers leaked: {ids:?}");
}
