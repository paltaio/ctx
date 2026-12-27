//! The session state machine against the fake engine, asserting
//! transition sequences from the persisted event log. Turns run the
//! `ctx-fake-engine` binary as real child processes.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use ctx::engine::antigravity::AntigravityEngine;
use ctx::engine::fake::SCRIPT_ENV;
use ctx::engine::grok::GrokEngine;
use ctx::engine::opencode::OpencodeEngine;
use ctx::engine::{Engine, ExecSpec, SteerAdvert, SteerClass, now_unix_ms, rfc3339_utc};
use ctx::harness::{AnswerError, HarnessConfig};
use ctx::sandbox::{
    ExecChunk, ExecHandle, ExecStream, SandboxDriver, SandboxError, SandboxId, SandboxInfo,
    SandboxSpec,
};
use ctx::server::EventHub;
use ctx::session::{
    ManagerConfig, PendingKind, PendingResolution, SandboxProcessRunner, SessionError,
    SessionManager, SpawnSpec,
};
use ctx::store::{AgentMeta, ForkAnchor, FsStore, SessionMeta, Store};
use ctx::wire::{
    AgentStatus, Caps, EgressSpec, EngineDeathPolicy, ErrorCode, Event, Policies, QuestionPolicy,
    RateLimitAction, RateLimitPolicy, RateLimited, RateLimitedAction, SessionState,
};
use nix::sys::stat::Mode;
use nix::unistd::mkfifo;
use serde_json::json;

#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
use common_fake::{
    EXIT_FAILED, EXIT_OK, HoldingRunner, Rig, ScriptEngine, create_spec, decode, final_line,
    held_turn, input_seq, interrupts, lines, listing, overload_line, rate_limit_line, root_turns,
    seq_log, session_line, sleep_line, spawn_spec, text_line, unix_now, usage_line, wait_root_row,
    wait_state, wait_text, wait_until, write_kit,
};
#[path = "common/helper.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_helper;
use common_helper::{call, request};

fn rig_with(scripts: &[String], config: ManagerConfig) -> Rig {
    common_fake::rig_with(ScriptEngine::new(scripts), config, HarnessConfig::default())
}

fn rig(scripts: &[String]) -> Rig {
    rig_with(scripts, ManagerConfig::default())
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "builds the Option-typed caps field"
)]
fn caps(f: impl FnOnce(&mut Caps)) -> Option<Caps> {
    let mut caps = Caps::default();
    f(&mut caps);
    Some(caps)
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "builds the Option-typed policies field"
)]
fn death_policy(resume_attempts: u32) -> Option<Policies> {
    Some(Policies {
        engine_death: Some(EngineDeathPolicy { resume_attempts }),
        ..Policies::default()
    })
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "builds the Option-typed policies field"
)]
fn turn_max_policy(turn_max_s: u64, resume_attempts: u32) -> Option<Policies> {
    Some(Policies {
        turn_max_s,
        engine_death: Some(EngineDeathPolicy { resume_attempts }),
        ..Policies::default()
    })
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "builds the Option-typed policies field"
)]
fn rate_policy(action: RateLimitAction) -> Option<Policies> {
    Some(Policies {
        rate_limit: Some(RateLimitPolicy::All(action)),
        ..Policies::default()
    })
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "builds the Option-typed policies field"
)]
fn wait_budget_policy(rate_limit_wait_max_s: u64) -> Option<Policies> {
    Some(Policies {
        rate_limit_wait_max_s,
        ..Policies::default()
    })
}

/// A manager whose rate-limit waits elapse in milliseconds.
fn fast_rate_config() -> ManagerConfig {
    ManagerConfig {
        rate_limit_unit: Duration::from_millis(2),
        ..ManagerConfig::default()
    }
}

const EXIT_INTERRUPTED: &str = r#"{"exit":"interrupted"}"#;

fn limits(events: &[Event]) -> Vec<&RateLimited> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::RateLimited(r) => Some(r),
            _ => None,
        })
        .collect()
}

// Script building. One line per record, played by ctx-fake-engine.

/// A turn that streams inside the stall window for longer than any short
/// `turn_max_s` ceiling under test, then would exit cleanly.
fn chatty_turn(session: &str) -> String {
    let mut parts = vec![session_line(session)];
    for i in 0..60 {
        parts.push(text_line(&format!("line-{i}")));
        parts.push(sleep_line(100));
    }
    parts.push(EXIT_OK.to_owned());
    lines(&parts)
}

fn delta_text_line(text: &str) -> String {
    format!(
        r#"{{"emit":{{"type":"agent.text","data":{{"agent_id":"engine","text":"{text}","final":false}}}}}}"#
    )
}

// Event log inspection.

fn state_seq(events: &[Event]) -> Vec<(SessionState, Option<String>)> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::SessionState(s) => Some((s.state, s.reason.clone())),
            _ => None,
        })
        .collect()
}

fn states_only(events: &[Event]) -> Vec<SessionState> {
    state_seq(events).into_iter().map(|(s, _)| s).collect()
}

fn results(events: &[Event]) -> Vec<(String, Option<serde_json::Value>)> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::SessionResult(r) => Some((r.text.clone(), r.structured.clone())),
            _ => None,
        })
        .collect()
}

fn finishes(events: &[Event]) -> Vec<(String, AgentStatus, Option<String>)> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::AgentFinished(f) => Some((f.agent_id.clone(), f.status, f.message.clone())),
            _ => None,
        })
        .collect()
}

fn inputs(events: &[Event]) -> Vec<(String, String)> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::AgentInput(i) => Some((i.agent_id.clone(), i.text.clone())),
            _ => None,
        })
        .collect()
}

fn turn_starts(events: &[Event]) -> Vec<String> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::TurnStarted(t) => Some(t.agent_id.clone()),
            _ => None,
        })
        .collect()
}

/// The `nudge` flag of every `turn.started`, in log order.
fn turn_nudges(events: &[Event]) -> Vec<bool> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::TurnStarted(t) => Some(t.nudge),
            _ => None,
        })
        .collect()
}

/// The root agent's queue as the meta projection holds it.
fn projected_queue(store: &FsStore, sid: &str) -> Vec<String> {
    store.read_meta(sid).unwrap().agents["a1"]
        .queue
        .iter()
        .map(|q| q.text.clone())
        .collect()
}

#[tokio::test]
async fn an_engine_denial_is_stored_under_the_managers_agent_id() {
    let rig = rig(&[lines(&[
        session_line("es1"),
        r#"{"emit":{"type":"tool.denied","data":{"agent_id":"","call_id":"c1","tool":"bash","command":"rm -rf ./*","reason":"denied","kind":"rule"}}}"#.to_owned(),
        final_line("done"),
        EXIT_OK.to_owned(),
    ])]);
    let sid = rig
        .manager
        .create_session(create_spec("do it"))
        .await
        .unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert!(
        events.iter().any(|e| matches!(
            e,
            Event::ToolDenied(d) if d.agent_id == "a1" && d.call_id.as_deref() == Some("c1")
        )),
        "{events:?}"
    );
}

#[tokio::test]
async fn a_single_quiet_turn_completes_the_session() {
    let rig = rig(&[lines(&[
        session_line("es1"),
        text_line("done"),
        usage_line(0.01),
        final_line("done"),
        EXIT_OK.to_owned(),
    ])]);
    let sid = rig
        .manager
        .create_session(create_spec("do it"))
        .await
        .unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(
        state_seq(&events),
        vec![
            (SessionState::Created, Some("session created".to_owned())),
            (SessionState::Running, Some("turn started".to_owned())),
            (
                SessionState::Completed,
                Some("root turn ended with the session quiet".to_owned())
            ),
        ]
    );
    assert_eq!(results(&events), vec![("done".to_owned(), None)]);
    assert_eq!(
        finishes(&events),
        vec![("a1".to_owned(), AgentStatus::Completed, None)]
    );
    // Stream events carry the manager's agent attribution, not the
    // engine's own id.
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::AgentText(t) if t.agent_id == "a1" && t.text == "done"))
    );
    assert!(
        events.iter().any(
            |e| matches!(e, Event::Usage(u) if u.agent_id == "a1" && u.cost_usd == Some(0.01))
        )
    );

    let meta = rig.store.read_meta(&sid).unwrap();
    assert_eq!(meta.state, SessionState::Completed);
    assert_eq!(
        meta.agents["a1"]
            .engine_sessions
            .get("fake")
            .map(String::as_str),
        Some("es1"),
        "the engine session id is the recoverable reference"
    );
    assert_eq!(meta.agents["a1"].status, Some(AgentStatus::Completed));
}

#[tokio::test]
async fn delta_text_frames_are_dropped_without_the_opt_in() {
    let script = lines(&[
        delta_text_line("do"),
        delta_text_line("ne"),
        text_line("done"),
        final_line("done"),
        EXIT_OK.to_owned(),
    ]);
    let rig = rig(&[script]);
    let sid = rig
        .manager
        .create_session(create_spec("do it"))
        .await
        .unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, Event::AgentText(t) if t.r#final == Some(false))),
        "no delta frame may be persisted without the opt-in"
    );
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::AgentText(t) if t.r#final == Some(true)))
    );
}

#[tokio::test]
async fn delta_text_frames_are_persisted_with_the_opt_in() {
    let script = lines(&[
        delta_text_line("do"),
        text_line("done"),
        final_line("done"),
        EXIT_OK.to_owned(),
    ]);
    let rig = rig(&[script]);
    let mut spec = create_spec("do it");
    spec.deltas = Some(true);
    let sid = rig.manager.create_session(spec).await.unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert!(events.iter().any(|e| matches!(
        e,
        Event::AgentText(t) if t.r#final == Some(false) && t.text == "do" && t.agent_id == "a1"
    )));
}

#[tokio::test]
async fn an_invalid_external_workspace_is_refused_at_create() {
    let rig = rig(&[]);

    let mut relative = create_spec("do it");
    relative.workspace = Some("projects/here".to_owned());
    assert!(matches!(
        rig.manager.create_session(relative).await.unwrap_err(),
        SessionError::InvalidWorkspace { .. }
    ));

    let mut missing = create_spec("do it");
    missing.workspace = Some("/nonexistent/ctx-test-workspace".to_owned());
    assert!(matches!(
        rig.manager.create_session(missing).await.unwrap_err(),
        SessionError::InvalidWorkspace { .. }
    ));
}

#[tokio::test]
async fn a_benign_session_env_persists_in_the_meta() {
    let rig = rig(&[]);
    let mut spec = create_spec("do it");
    spec.env = BTreeMap::from([("APP_FLAG".to_owned(), "on".to_owned())]);
    let sid = rig.manager.create_session(spec).await.unwrap();

    let meta = rig.store.read_meta(&sid).unwrap();
    assert_eq!(meta.config.env["APP_FLAG"], "on");
}

#[tokio::test]
async fn a_reserved_env_key_is_refused_at_create_naming_it() {
    let rig = rig(&[]);

    for key in ["HTTP_PROXY", "CTX_GUARD"] {
        let mut core = create_spec("do it");
        core.env = BTreeMap::from([(key.to_owned(), "1".to_owned())]);
        let err = rig.manager.create_session(core).await.unwrap_err();
        assert!(
            matches!(err, SessionError::ReservedEnvKey { .. }),
            "got {err:?}"
        );
        assert_eq!(err.to_string(), format!("invalid env: {key} is reserved"));
    }

    let mut declared = create_spec("do it");
    declared.env = BTreeMap::from([(SCRIPT_ENV.to_owned(), "x".to_owned())]);
    let err = rig.manager.create_session(declared).await.unwrap_err();
    assert_eq!(
        err.to_string(),
        format!("invalid env: {SCRIPT_ENV} is reserved")
    );

    // Rejection precedes any resource creation: no session dir exists.
    let sessions = rig.state_dir().join("sessions");
    assert!(
        !sessions.exists() || std::fs::read_dir(&sessions).unwrap().next().is_none(),
        "a rejected create left a session dir"
    );
}

#[tokio::test]
async fn session_env_checks_reserved_keys_across_all_registered_engines() {
    let rig = rig(&[]);
    let beta = ScriptEngine::configured("beta", &[], &[]).with_reserved_key("BETA_TOKEN");
    rig.manager.register_engine(beta as Arc<dyn Engine>);

    // The session's own engine does not reserve BETA_TOKEN; the union
    // across registered engines still refuses it, since session env
    // survives an engine switch onto beta.
    let mut spec = create_spec("do it");
    spec.env = BTreeMap::from([("BETA_TOKEN".to_owned(), "t".to_owned())]);
    let err = rig.manager.create_session(spec).await.unwrap_err();
    assert_eq!(err.to_string(), "invalid env: BETA_TOKEN is reserved");
}

#[tokio::test]
async fn a_registered_opencode_engine_reserves_home_for_every_session() {
    let rig = rig(&[]);
    rig.manager
        .register_engine(Arc::new(OpencodeEngine::new()) as Arc<dyn Engine>);

    // HOME is reserved by the opencode adapter alone; the union across
    // registered engines refuses it on a fake-engine session, since
    // session env survives an engine switch onto opencode.
    let mut spec = create_spec("do it");
    spec.env = BTreeMap::from([("HOME".to_owned(), "/elsewhere".to_owned())]);
    let err = rig.manager.create_session(spec).await.unwrap_err();
    assert_eq!(err.to_string(), "invalid env: HOME is reserved");
}

#[tokio::test]
async fn a_profiled_opencode_engine_seeds_its_provider_domain_into_the_policy() {
    let rig = rig(&[]);
    rig.manager
        .register_engine(Arc::new(OpencodeEngine::new()) as Arc<dyn Engine>);

    // A deny naming the provider domain is accepted but inert: the
    // provider class is evaluated ahead of deny in every mode.
    let mut spec = create_spec("do it");
    spec.profiles
        .insert("opencode".to_owned(), "default".to_owned());
    spec.egress = Some(EgressSpec {
        mode: None,
        allow: Vec::new(),
        deny: vec!["openrouter.ai".to_owned()],
    });
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let policy = rig.manager.egress_policy(&sid).await.unwrap();
    assert!(policy.check_connect("openrouter.ai", 443).is_ok());
    assert!(
        policy.check_connect("openrouter.ai", 8443).is_err(),
        "providers stay pinned to 443 in allowlist mode"
    );
    assert!(policy.check_connect("registry.npmjs.org", 443).is_err());
}

#[tokio::test]
async fn a_profiled_grok_engine_seeds_its_domain_union_into_the_policy() {
    let rig = rig(&[]);
    rig.manager
        .register_engine(Arc::new(GrokEngine::new()) as Arc<dyn Engine>);

    // A deny naming a provider domain is accepted but inert: the
    // provider class is evaluated ahead of deny in every mode.
    let mut spec = create_spec("do it");
    spec.profiles
        .insert("grok".to_owned(), "default".to_owned());
    spec.egress = Some(EgressSpec {
        mode: None,
        allow: Vec::new(),
        deny: vec!["api.x.ai".to_owned()],
    });
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    // The domain union over both credential kinds seeds the policy;
    // the seeding takes no profile-kind input.
    let policy = rig.manager.egress_policy(&sid).await.unwrap();
    for domain in ["cli-chat-proxy.grok.com", "api.x.ai", "auth.x.ai"] {
        assert!(policy.check_connect(domain, 443).is_ok(), "{domain}");
        assert!(
            policy.check_connect(domain, 8443).is_err(),
            "{domain}: providers stay pinned to 443 in allowlist mode"
        );
    }
    assert!(policy.check_connect("x.ai", 443).is_err());
}

#[tokio::test]
async fn a_profiled_antigravity_engine_seeds_its_exact_hosts_into_the_policy() {
    let rig = rig(&[]);
    rig.manager
        .register_engine(Arc::new(AntigravityEngine::new()) as Arc<dyn Engine>);

    let mut spec = create_spec("do it");
    spec.profiles
        .insert("antigravity".to_owned(), "default".to_owned());
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let policy = rig.manager.egress_policy(&sid).await.unwrap();
    for domain in [
        "generativelanguage.googleapis.com",
        "oauth2.googleapis.com",
        "daily-cloudcode-pa.googleapis.com",
        "www.googleapis.com",
    ] {
        assert!(policy.check_connect(domain, 443).is_ok(), "{domain}");
        assert!(
            policy.check_connect(domain, 8443).is_err(),
            "{domain}: providers stay pinned to 443 in allowlist mode"
        );
    }
    for domain in [
        "googleapis.com",
        "storage.googleapis.com",
        "play.googleapis.com",
    ] {
        assert!(policy.check_connect(domain, 443).is_err(), "{domain}");
    }
}

/// The argv, stdin payload, and interactive flag of a sandbox exec.
fn sandbox_parts(spec: &ExecSpec) -> Option<(&[String], Option<&str>, bool)> {
    match spec {
        ExecSpec::Sandbox {
            argv,
            stdin,
            interactive,
            ..
        } => Some((argv, stdin.as_deref(), *interactive)),
        ExecSpec::HostTask => None,
    }
}

fn flag_value<'a>(argv: &'a [String], flag: &str) -> Option<&'a str> {
    argv.iter()
        .position(|a| a == flag)
        .map(|i| argv[i + 1].as_str())
}

const GROK_WATCHED_HEAD: [&str; 6] = [
    "--deny",
    "scheduler_create",
    "--deny",
    "update_goal",
    "agent",
    "--always-approve",
];

#[tokio::test]
async fn a_grok_resume_built_by_the_session_carries_the_prologue_and_runs_the_exec_path() {
    // No grok binary exists in the test bin dir, so each spawn fails
    // after its exec is recorded; the recorded argv is the assertion
    // surface.
    let rig = rig(&[]);
    rig.manager
        .register_engine(Arc::new(GrokEngine::new()) as Arc<dyn Engine>);
    let grok_spec = |prompt: &str| {
        let mut spec = create_spec(prompt);
        spec.engine = "grok".to_owned();
        spec.model = Some("grok-4.5".to_owned());
        spec.profiles = BTreeMap::from([("grok".to_owned(), "default".to_owned())]);
        spec.policies = death_policy(0);
        spec
    };

    // A fresh grok turn is watched: the armed ladder routes it to the
    // ACP drive.
    let fresh = rig
        .manager
        .create_session(grok_spec("start"))
        .await
        .unwrap();
    wait_state(&rig.store, &fresh, SessionState::Failed).await;
    let specs = rig.runner.specs();
    assert_eq!(specs.len(), 1);
    let (argv, _, interactive) = sandbox_parts(&specs[0]).unwrap();
    assert_eq!(argv[1..7], GROK_WATCHED_HEAD);
    assert!(interactive);
    assert_eq!(argv.last().map(String::as_str), Some("stdio"));

    // A root holding a stored grok session resumes it on its next turn.
    let stored = "8f2c1b8e-6d0f-4a4e-9b1c-2f3a4b5c6d7e";
    let meta = SessionMeta {
        owner: None,
        lineage: None,
        ending: None,
        config: grok_spec("earlier work"),
        state: SessionState::Running,
        agents: BTreeMap::from([(
            "a1".to_owned(),
            AgentMeta {
                parent_id: None,
                engine: "grok".to_owned(),
                model: "grok-4.5".to_owned(),
                effort: None,
                definition: None,
                tools: None,
                max_turns: None,
                system_prompt_extra: None,
                depth: 0,
                status: None,
                engine_sessions: BTreeMap::from([("grok".to_owned(), stored.to_owned())]),
                engine_marks: BTreeMap::new(),
                turns_used: 1,
                spent_usd: 0.0,
                native: None,
                anchors: Vec::new(),
                usage_baselines: BTreeMap::new(),
                queue: Vec::new(),
                retry: None,
                rate_waited_s: 0,
                rate_backoff: 0,
                overload_waited_s: 0,
                overload_backoff: 0,
                input_turn: None,
                held: 0,
                unanchored: Vec::new(),
            },
        )]),
        pins: BTreeMap::from([("grok".to_owned(), ctx::image::cache::GROK_PIN.to_owned())]),
        kit: None,
    };
    rig.store
        .create_session("s-grok-resume", &meta, &BTreeMap::new())
        .unwrap();
    rig.manager.adopt_session("s-grok-resume").await.unwrap();
    rig.manager
        .send(
            "s-grok-resume",
            None,
            "carry on",
            None,
            None,
            None,
            true,
            false,
        )
        .await
        .unwrap();
    wait_state(&rig.store, "s-grok-resume", SessionState::Failed).await;

    // The resume composes the harness prologue as its rules value, so
    // it runs the exec path: the stored id rides -r beside --rules, and
    // the drive's session/load and model pin never happen.
    let specs = rig.runner.specs();
    assert_eq!(specs.len(), 2);
    let (argv, stdin, interactive) = sandbox_parts(&specs[1]).unwrap();
    assert_eq!((&*argv[0], &*argv[1]), ("sh", "-c"));
    assert_eq!(
        (&*argv[6], &*argv[7]),
        ("/ctx/engine-bin/grok/grok", "--prompt-file")
    );
    assert!(
        !argv[6..]
            .iter()
            .any(|a| a == "agent" || a == "stdio" || a == "-s")
    );
    assert_eq!(flag_value(&argv[6..], "-r"), Some(stored));
    let rules = flag_value(&argv[6..], "--rules").unwrap();
    assert!(rules.starts_with("ctx harness instructions."), "{rules:?}");
    assert_eq!((stdin, interactive), (None, false));
}

#[tokio::test]
async fn a_create_effort_binds_the_root_agent_and_survives_a_model_rebind() {
    let rig = rig(&[
        lines(&[final_line("one"), EXIT_OK.to_owned()]),
        lines(&[final_line("two"), EXIT_OK.to_owned()]),
    ]);
    let mut spec = create_spec("think hard");
    spec.effort = Some("high".to_owned());
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    rig.manager
        .send(
            &sid,
            None,
            "keep going",
            Some("fake-2"),
            None,
            None,
            true,
            false,
        )
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .filter(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Completed))
            .count()
            == 2
    })
    .await;

    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert_eq!(specs[0].effort.as_deref(), Some("high"));
    assert_eq!(specs[1].model, "fake-2");
    assert_eq!(
        specs[1].effort.as_deref(),
        Some("high"),
        "an effort-less model rebind keeps the bound effort"
    );
    let meta = rig.store.read_meta(&sid).unwrap();
    assert_eq!(meta.agents["a1"].effort.as_deref(), Some("high"));
}

#[tokio::test]
async fn a_live_child_defers_completion_until_its_summary_round_trip() {
    let rig = rig(&[
        // Root turn 1: ends while the child still runs.
        lines(&[sleep_line(300), final_line("phase one"), EXIT_OK.to_owned()]),
        // Child: outlives the root turn, then completes.
        lines(&[
            sleep_line(600),
            final_line("child done"),
            EXIT_OK.to_owned(),
        ]),
        // Root turn 2: the summary follow-up; quiet end.
        lines(&[final_line("all done"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("orchestrate"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.manager
        .spawn_agent(
            &sid,
            "a1",
            SpawnSpec {
                engine: Some("fake".to_owned()),
                model: Some("fake-1".to_owned()),
                effort: Some("low".to_owned()),
                prompt: "help out".to_owned(),
                agent: None,
            },
        )
        .await
        .unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    // The root turn ended first, but the live child held completion open.
    let fins = finishes(&events);
    assert_eq!(
        fins,
        vec![
            ("a2".to_owned(), AgentStatus::Completed, None),
            ("a1".to_owned(), AgentStatus::Completed, None),
        ]
    );
    assert_eq!(results(&events), vec![("all done".to_owned(), None)]);
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 3);
    assert_eq!(specs[2].prompt, "[ctx] Agent a2 completed: child done");
    assert_eq!(specs[0].effort, None, "no create effort stays none");
    assert_eq!(
        specs[1].effort.as_deref(),
        Some("low"),
        "the spawn effort rides the child's turn"
    );
    let meta = rig.store.read_meta(&sid).unwrap();
    assert_eq!(meta.agents["a1"].effort, None);
    assert_eq!(meta.agents["a2"].effort.as_deref(), Some("low"));
}

#[tokio::test]
async fn armed_completion_ends_the_session_and_kills_live_descendants() {
    let rig = rig(&[
        lines(&[sleep_line(400), final_line("submitted"), EXIT_OK.to_owned()]),
        lines(&[sleep_line(30_000), EXIT_OK.to_owned()]),
    ]);
    let mut spec = create_spec("produce a result");
    spec.result_schema = Some(json!({
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
    }));
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.manager
        .spawn_agent(
            &sid,
            "a1",
            SpawnSpec {
                engine: Some("fake".to_owned()),
                model: Some("fake-1".to_owned()),
                effort: None,
                prompt: "slow work".to_owned(),
                agent: None,
            },
        )
        .await
        .unwrap();
    rig.manager
        .submit_result(&sid, "a1", json!({"ok": true}))
        .await
        .unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(
        finishes(&events),
        vec![
            (
                "a2".to_owned(),
                AgentStatus::Killed,
                Some("session completed".to_owned())
            ),
            ("a1".to_owned(), AgentStatus::Completed, None),
        ]
    );
    assert_eq!(
        results(&events),
        vec![("submitted".to_owned(), Some(json!({"ok": true})))]
    );
    let (_, reason) = state_seq(&events).pop().unwrap();
    assert_eq!(
        reason.as_deref(),
        Some("result submitted and root turn ended")
    );

    // The teardown kill queues no terminal notice: nothing revives the
    // completed root, so the session settles at two turns.
    tokio::time::sleep(Duration::from_millis(200)).await;
    let events = decode(&rig.store.events_after(&sid, 0).unwrap());
    assert_eq!(states_only(&events).last(), Some(&SessionState::Completed));
    assert_eq!(rig.engine.specs().len(), 2);
}

#[tokio::test]
async fn a_failed_childs_undelivered_notice_blocks_completion_until_delivered() {
    let mut spec = create_spec("orchestrate");
    spec.policies = death_policy(0);
    let rig = rig(&[
        // Root turn 1: outlives the child's failure, then ends with the
        // notice still queued.
        lines(&[
            sleep_line(1000),
            final_line("phase one"),
            EXIT_OK.to_owned(),
        ]),
        // Child: fails outright, with resumes disabled.
        lines(&[sleep_line(200), EXIT_FAILED.to_owned()]),
        // Root turn 2: the failure notice; quiet end.
        lines(&[final_line("handled"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.manager
        .spawn_agent(&sid, "a1", spawn_spec("fragile work"))
        .await
        .unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert!(finishes(&events).contains(&(
        "a2".to_owned(),
        AgentStatus::Failed,
        Some("engine reported a failed turn".to_owned())
    )));
    // The failed child was gone before the root turn ended, but its
    // undelivered notice held completion open for the delivery turn.
    assert_eq!(
        states_only(&events),
        vec![
            SessionState::Created,
            SessionState::Running,
            SessionState::Completed,
        ]
    );
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 3);
    assert_eq!(
        specs[2].prompt,
        "[ctx] Agent a2 failed: engine reported a failed turn"
    );
    assert_eq!(results(&events), vec![("handled".to_owned(), None)]);
}

#[tokio::test]
async fn a_parents_own_stop_queues_no_notice() {
    let rig = rig(&[
        lines(&[sleep_line(600), final_line("root done"), EXIT_OK.to_owned()]),
        lines(&[sleep_line(30_000), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("orchestrate"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.manager
        .spawn_agent(&sid, "a1", spawn_spec("busywork"))
        .await
        .unwrap();
    rig.manager.stop_agent(&sid, "a1", "a2").await.unwrap();

    // The stop's synchronous exit was the notification: no notice was
    // queued, so the root turn's end finds the session quiet.
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert!(finishes(&events).contains(&(
        "a2".to_owned(),
        AgentStatus::Killed,
        Some("stopped by agent a1".to_owned())
    )));
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert_eq!(results(&events), vec![("root done".to_owned(), None)]);
}

#[tokio::test]
async fn an_ancestors_stop_notifies_the_direct_parent() {
    let rig = rig(&[
        // Root: waits out the subtree, then ends quietly.
        lines(&[
            sleep_line(1500),
            final_line("root done"),
            EXIT_OK.to_owned(),
        ]),
        // Middle child turn 1: ends after the stop lands.
        lines(&[sleep_line(400), final_line("mid done"), EXIT_OK.to_owned()]),
        // Grandchild: killed mid-turn by the root's stop.
        lines(&[sleep_line(30_000), EXIT_OK.to_owned()]),
        // Middle child turn 2: the kill notice; then it completes.
        lines(&[final_line("noted"), EXIT_OK.to_owned()]),
        // Root turn 2: the middle child's summary.
        lines(&[final_line("all done"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("orchestrate"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.manager
        .spawn_agent(&sid, "a1", spawn_spec("middle"))
        .await
        .unwrap();
    rig.manager
        .spawn_agent(&sid, "a2", spawn_spec("leaf"))
        .await
        .unwrap();
    rig.manager.stop_agent(&sid, "a1", "a3").await.unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert!(finishes(&events).contains(&(
        "a3".to_owned(),
        AgentStatus::Killed,
        Some("stopped by agent a1".to_owned())
    )));
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 5);
    assert_eq!(
        specs[3].prompt,
        "[ctx] Agent a3 killed: stopped by agent a1"
    );
    assert_eq!(specs[4].prompt, "[ctx] Agent a2 completed: noted");
}

#[tokio::test]
async fn send_reopens_a_completed_session_and_the_latest_result_wins() {
    let rig = rig(&[
        lines(&[
            session_line("es1"),
            final_line("first answer"),
            EXIT_OK.to_owned(),
        ]),
        lines(&[final_line("second answer"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("answer"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    rig.manager
        .send(&sid, None, "one more thing", None, None, None, true, false)
        .await
        .unwrap();
    // The second result precedes the transition that ends its turn.
    let events = wait_until(&rig.store, &sid, |e| {
        results(e).len() == 2 && states_only(e).last() == Some(&SessionState::Completed)
    })
    .await;
    assert_eq!(
        states_only(&events),
        vec![
            SessionState::Created,
            SessionState::Running,
            SessionState::Completed,
            SessionState::Running,
            SessionState::Completed,
        ]
    );
    assert_eq!(state_seq(&events)[3].1.as_deref(), Some("reopened by send"));
    let all = results(&events);
    assert_eq!(all[0].0, "first answer");
    assert_eq!(all[1].0, "second answer", "the latest result wins");

    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert_eq!(
        specs[1].engine_session.as_deref(),
        Some("es1"),
        "the reopening turn resumes the stored engine session"
    );
    assert_eq!(specs[1].prompt, "one more thing");
}

#[tokio::test]
async fn send_reopens_a_failed_session_through_the_stored_engine_session() {
    // The first turn's stream ends mid-turn (EOF, exit 0, no turn end)
    // with resumes disabled, so the session fails outright.
    let mut spec = create_spec("fragile");
    spec.policies = death_policy(0);
    let rig = rig(&[
        lines(&[session_line("es9")]),
        lines(&[final_line("recovered"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig.manager.create_session(spec).await.unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Failed).await;
    assert!(events.iter().any(|e| matches!(
        e,
        Event::EngineDied(d) if d.agent_id == "a1" && d.detail == "engine stream ended mid-turn"
    )));
    assert_eq!(
        finishes(&events),
        vec![(
            "a1".to_owned(),
            AgentStatus::Failed,
            Some("engine stream ended mid-turn".to_owned())
        )]
    );

    rig.manager
        .send(&sid, None, "try again", None, None, None, true, false)
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(results(&events), vec![("recovered".to_owned(), None)]);
    let specs = rig.engine.specs();
    assert_eq!(specs[1].engine_session.as_deref(), Some("es9"));
}

#[tokio::test]
async fn kill_terminates_a_running_turn_and_later_sends_error() {
    let rig = rig(&[lines(&[sleep_line(30_000), EXIT_OK.to_owned()])]);
    let sid = rig
        .manager
        .create_session(create_spec("long haul"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;

    rig.manager.kill(&sid).await.unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Killed).await;
    assert_eq!(
        finishes(&events),
        vec![(
            "a1".to_owned(),
            AgentStatus::Killed,
            Some("session killed".to_owned())
        )]
    );
    assert_eq!(
        state_seq(&events).pop().unwrap().1.as_deref(),
        Some("killed by caller")
    );

    let err = rig
        .manager
        .send(&sid, None, "hello?", None, None, None, true, false)
        .await
        .unwrap_err();
    assert!(matches!(err, SessionError::Killed { .. }), "got {err:?}");
    // Killed is terminal: no reopen, no further transitions.
    let after = decode(&rig.store.events_after(&sid, 0).unwrap());
    assert_eq!(states_only(&after).pop(), Some(SessionState::Killed));
}

#[tokio::test]
async fn interrupt_cancels_the_running_turn_and_keeps_the_session_alive() {
    let rig = rig(&[held_turn("es1", "working")]);
    let sid = rig
        .manager
        .create_session(create_spec("long haul"))
        .await
        .unwrap();
    wait_text(&rig.store, &sid, "working").await;

    rig.manager.interrupt(&sid, None).await.unwrap();

    // The turn is cut and the session settles to waiting-input, alive.
    let events = wait_state(&rig.store, &sid, SessionState::WaitingInput).await;
    assert_eq!(interrupts(&events), vec!["a1"]);
    // The agent never finished and the session never went terminal.
    assert!(finishes(&events).is_empty());
    assert!(
        !states_only(&events).iter().any(|s| matches!(
            s,
            SessionState::Killed | SessionState::Completed | SessionState::Failed
        )),
        "an interrupt keeps the session alive"
    );
    assert_eq!(
        states_only(&events).last(),
        Some(&SessionState::WaitingInput)
    );

    // The sandbox is never torn down and the engine session survives: no
    // second turn was ever provisioned, and the resume reference is kept.
    assert_eq!(rig.engine.specs().len(), 1, "no new turn was started");
    let meta = rig.store.read_meta(&sid).unwrap();
    assert_eq!(meta.state, SessionState::WaitingInput);
    assert_eq!(
        meta.agents["a1"].status, None,
        "the agent stays live after an interrupt"
    );
    assert_eq!(
        meta.agents["a1"]
            .engine_sessions
            .get("fake")
            .map(String::as_str),
        Some("es1"),
        "the engine session survives for the resume"
    );
}

#[tokio::test]
async fn interrupt_with_no_running_turn_is_a_noop() {
    let rig = rig(&[lines(&[
        session_line("es1"),
        final_line("done"),
        EXIT_OK.to_owned(),
    ])]);
    let sid = rig
        .manager
        .create_session(create_spec("quick"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let before = decode(&rig.store.events_after(&sid, 0).unwrap());

    // Neither a session-wide nor a named interrupt has anything to cut.
    rig.manager.interrupt(&sid, None).await.unwrap();
    rig.manager.interrupt(&sid, Some("a1")).await.unwrap();

    let after = decode(&rig.store.events_after(&sid, 0).unwrap());
    assert_eq!(
        after.len(),
        before.len(),
        "an interrupt with no running turn emits nothing"
    );
    assert!(interrupts(&after).is_empty());
    assert_eq!(
        rig.store.read_meta(&sid).unwrap().state,
        SessionState::Completed
    );
}

#[tokio::test]
async fn interrupt_does_not_count_as_engine_death() {
    let rig = rig(&[lines(&[
        session_line("es1"),
        sleep_line(30_000),
        EXIT_OK.to_owned(),
    ])]);
    // No resume budget: a real engine death would fail the agent at once.
    let mut spec = create_spec("work");
    spec.policies = death_policy(0);
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;

    rig.manager.interrupt(&sid, None).await.unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::WaitingInput).await;

    // A death surfaces as engine.died/retrying/resumed and, with resumes
    // spent, fails the agent; an interrupt does none of that.
    assert!(
        !events.iter().any(|e| matches!(
            e,
            Event::EngineDied(_) | Event::EngineRetrying(_) | Event::EngineResumed(_)
        )),
        "an interrupt is not an engine death"
    );
    assert!(finishes(&events).is_empty(), "the agent is not failed");
}

#[tokio::test]
async fn an_engine_interrupted_turn_with_nothing_queued_is_engine_death() {
    // A clean, engine-self-reported interrupted end with an empty queue
    // and no pending wait routes through engine death, never parking the
    // session in running with no process. With no resume budget the death
    // fails the agent and the session at once.
    let mut spec = create_spec("interrupted and idle");
    spec.policies = death_policy(0);
    let rig = rig(&[lines(&[session_line("es1"), EXIT_INTERRUPTED.to_owned()])]);
    let sid = rig.manager.create_session(spec).await.unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Failed).await;
    assert!(events.iter().any(|e| matches!(
        e,
        Event::EngineDied(d) if d.agent_id == "a1"
            && d.detail == "engine reported an interrupted turn with nothing queued"
    )));
    assert_eq!(
        finishes(&events),
        vec![(
            "a1".to_owned(),
            AgentStatus::Failed,
            Some("engine reported an interrupted turn with nothing queued".to_owned())
        )]
    );
    assert!(
        interrupts(&events).is_empty(),
        "the death path emits no turn.interrupted"
    );
    let meta = rig.store.read_meta(&sid).unwrap();
    assert_eq!(
        meta.state,
        SessionState::Failed,
        "the session never stalls in running with no process"
    );
}

#[tokio::test]
async fn an_engine_interrupted_turn_with_queued_work_continues() {
    // A clean interrupted end with work already queued is not a death:
    // the queued follow-up runs on the same engine session.
    let rig = rig(&[
        lines(&[
            session_line("es1"),
            sleep_line(400),
            EXIT_INTERRUPTED.to_owned(),
        ]),
        lines(&[final_line("caught up"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("work then interrupt"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.manager
        .send(&sid, None, "keep going", None, None, None, true, false)
        .await
        .unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert!(
        !events.iter().any(|e| matches!(e, Event::EngineDied(_))),
        "a queued interrupted turn continues rather than dying"
    );
    assert_eq!(results(&events), vec![("caught up".to_owned(), None)]);
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2, "the queued work ran as a second turn");
    assert_eq!(specs[1].engine_session.as_deref(), Some("es1"));
    assert_eq!(specs[1].prompt, "keep going");
}

#[tokio::test]
async fn an_engine_interrupted_turn_with_a_pending_wait_rests() {
    // A clean interrupted end with an outstanding pending and an empty
    // queue rests the agent on the pending: no death, no resume, and the
    // detached wait suspends the session.
    let rig = rig(&[lines(&[
        session_line("es1"),
        sleep_line(400),
        EXIT_INTERRUPTED.to_owned(),
    ])]);
    let sid = rig
        .manager
        .create_session(create_spec("ask then interrupt"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;

    rig.manager
        .register_pending(&sid, "a1", PendingKind::Question, "q7")
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::WaitingInput).await;
    rig.manager.detach_pending(&sid, "q7").await.unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Suspended).await;
    assert!(
        !events.iter().any(|e| matches!(e, Event::EngineDied(_))),
        "resting on a pending is not an engine death"
    );
    assert!(finishes(&events).is_empty(), "the agent stays live");
    assert!(
        interrupts(&events).is_empty(),
        "the rest path emits no turn.interrupted"
    );
    assert_eq!(
        rig.engine.specs().len(),
        1,
        "no resume turn was provisioned"
    );
}

#[tokio::test]
async fn interrupt_then_send_steers_the_same_conversation() {
    let rig = rig(&[
        // First turn: captures the engine session, then idles until cut.
        held_turn("es1", "working"),
        // Resume turn: the steer message runs on the same conversation.
        lines(&[final_line("steered"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("first direction"))
        .await
        .unwrap();
    wait_text(&rig.store, &sid, "working").await;

    rig.manager.interrupt(&sid, None).await.unwrap();
    wait_until(&rig.store, &sid, |e| !interrupts(e).is_empty()).await;

    rig.manager
        .send(&sid, None, "new direction", None, None, None, true, false)
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2, "the interrupted turn and the steer turn");
    assert_eq!(
        specs[1].engine_session.as_deref(),
        Some("es1"),
        "the steer turn resumes the same conversation"
    );
    assert_eq!(specs[1].prompt, "new direction");
}

#[tokio::test]
async fn interrupt_all_live_agents_when_no_agent_named() {
    let rig = rig(&[
        lines(&[session_line("es1"), sleep_line(30_000), EXIT_OK.to_owned()]),
        lines(&[session_line("es2"), sleep_line(30_000), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("orchestrate"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.manager
        .spawn_agent(&sid, "a1", spawn_spec("help out"))
        .await
        .unwrap();
    // Both the root and the child have a running turn.
    wait_until(&rig.store, &sid, |e| {
        let started = turn_starts(e);
        started.contains(&"a1".to_owned()) && started.contains(&"a2".to_owned())
    })
    .await;

    rig.manager.interrupt(&sid, None).await.unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::WaitingInput).await;
    let mut cut = interrupts(&events);
    cut.sort_unstable();
    assert_eq!(cut, vec!["a1", "a2"]);
    assert!(finishes(&events).is_empty(), "neither agent is finished");
    assert_eq!(
        states_only(&events).last(),
        Some(&SessionState::WaitingInput)
    );
}

#[tokio::test]
async fn interrupt_rejects_unknown_and_killed_sessions() {
    let rig = rig(&[lines(&[sleep_line(30_000), EXIT_OK.to_owned()])]);

    let err = rig.manager.interrupt("nope", None).await.unwrap_err();
    assert!(matches!(err, SessionError::NotFound { .. }), "got {err:?}");

    let sid = rig
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    // A named agent the session does not have is a not-found.
    let err = rig.manager.interrupt(&sid, Some("a9")).await.unwrap_err();
    assert!(
        matches!(err, SessionError::AgentNotFound { .. }),
        "got {err:?}"
    );

    rig.manager.kill(&sid).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Killed).await;
    let err = rig.manager.interrupt(&sid, None).await.unwrap_err();
    assert!(matches!(err, SessionError::Killed { .. }), "got {err:?}");
}

#[tokio::test]
async fn sends_during_a_turn_batch_into_one_follow_up() {
    let rig = rig(&[
        lines(&[sleep_line(400), final_line("busy"), EXIT_OK.to_owned()]),
        lines(&[final_line("caught up"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;

    rig.manager
        .send(&sid, None, "alpha", None, None, None, true, false)
        .await
        .unwrap();
    rig.manager
        .send(&sid, None, "beta", None, None, None, true, false)
        .await
        .unwrap();

    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2, "two messages, one follow-up turn");
    assert_eq!(specs[1].prompt, "alpha\n\nbeta");
}

#[tokio::test]
async fn session_run_enqueues_all_messages_and_runs_one_turn() {
    let rig = rig(&[
        lines(&[final_line("seeded"), EXIT_OK.to_owned()]),
        lines(&[final_line("ran"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("seed"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    rig.manager
        .run(
            &sid,
            None,
            vec!["a".into(), "b".into(), "c".into()],
            None,
            None,
            None,
            true,
            false,
        )
        .await
        .unwrap();
    let events = wait_until(&rig.store, &sid, |e| results(e).len() == 2).await;
    assert_eq!(
        inputs(&events),
        vec![
            ("a1".to_owned(), "seed".to_owned()),
            ("a1".to_owned(), "a".to_owned()),
            ("a1".to_owned(), "b".to_owned()),
            ("a1".to_owned(), "c".to_owned()),
        ],
        "one input event per message, in order"
    );
    assert_eq!(turn_starts(&events), vec!["a1".to_owned(); 2]);

    // Every input lands ahead of the turn that consumes the batch.
    let last_input = events
        .iter()
        .rposition(|e| matches!(e, Event::AgentInput(_)))
        .unwrap();
    let consuming_start = events
        .iter()
        .rposition(|e| matches!(e, Event::TurnStarted(_)))
        .unwrap();
    assert!(last_input < consuming_start);

    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2, "the batch ran as one turn");
    assert_eq!(specs[1].prompt, "a\n\nb\n\nc");
}

#[tokio::test]
async fn session_run_while_busy_defers_to_the_turn_boundary() {
    let rig = rig(&[
        lines(&[sleep_line(400), final_line("busy"), EXIT_OK.to_owned()]),
        lines(&[final_line("caught up"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;

    rig.manager
        .run(
            &sid,
            None,
            vec!["alpha".into(), "beta".into()],
            None,
            None,
            None,
            true,
            false,
        )
        .await
        .unwrap();
    // The batch queued while the turn runs: inputs recorded, no new turn.
    let events = decode(&rig.store.events_after(&sid, 0).unwrap());
    assert_eq!(inputs(&events).len(), 3, "create prompt plus the batch");
    assert_eq!(
        turn_starts(&events).len(),
        1,
        "the running turn is the only one started"
    );

    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let events = decode(&rig.store.events_after(&sid, 0).unwrap());
    assert_eq!(
        turn_starts(&events).len(),
        2,
        "exactly one turn consumed the queued batch"
    );
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert_eq!(specs[1].prompt, "alpha\n\nbeta");
}

#[tokio::test]
async fn turn_started_fires_for_every_turn_and_persists() {
    // The first turn's stream ends mid-turn (EOF, exit 0, no turn end),
    // so the default engine-death policy resumes it with a continuation
    // nudge; a later send reopens the session for a third turn.
    let rig = rig(&[
        lines(&[session_line("es-1")]),
        lines(&[final_line("recovered"), EXIT_OK.to_owned()]),
        lines(&[final_line("again"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("fragile"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    rig.manager
        .send(&sid, None, "one more", None, None, None, true, false)
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |e| results(e).len() == 2).await;

    assert_eq!(rig.engine.specs().len(), 3);
    // A fresh replay from the persisted log carries a turn start for the
    // create prompt's turn, the nudge turn, and the send's turn, while
    // only the external inputs pair with agent.input events.
    let replay = decode(&rig.store.events_after(&sid, 0).unwrap());
    assert_eq!(turn_starts(&replay), vec!["a1".to_owned(); 3]);
    assert_eq!(inputs(&replay).len(), 2);
}

#[tokio::test]
async fn session_run_with_empty_messages_is_a_noop_when_nothing_is_queued() {
    let rig = rig(&[lines(&[final_line("done"), EXIT_OK.to_owned()])]);
    let sid = rig
        .manager
        .create_session(create_spec("quick"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let before = rig.store.events_after(&sid, 0).unwrap().len();

    rig.manager
        .run(&sid, None, vec![], None, None, None, true, false)
        .await
        .unwrap();

    let after = decode(&rig.store.events_after(&sid, 0).unwrap());
    assert_eq!(after.len(), before, "an empty run emitted nothing");
    assert_eq!(states_only(&after).pop(), Some(SessionState::Completed));
    assert_eq!(rig.engine.specs().len(), 1, "no turn ran");
}

#[tokio::test]
async fn session_run_reopens_a_completed_session_like_a_send() {
    let rig = rig(&[
        lines(&[session_line("es2"), final_line("first"), EXIT_OK.to_owned()]),
        lines(&[final_line("second"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("answer"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    rig.manager
        .run(
            &sid,
            None,
            vec!["one more thing".into()],
            None,
            None,
            None,
            true,
            false,
        )
        .await
        .unwrap();
    let events = wait_until(&rig.store, &sid, |e| results(e).len() == 2).await;
    assert_eq!(state_seq(&events)[3].1.as_deref(), Some("reopened by send"));
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert_eq!(
        specs[1].engine_session.as_deref(),
        Some("es2"),
        "the reopening turn resumes the stored engine session"
    );
    assert_eq!(specs[1].prompt, "one more thing");
}

#[tokio::test]
async fn a_detached_wait_suspends_the_session_and_a_late_answer_resumes_it() {
    let rig = rig(&[
        lines(&[sleep_line(400), final_line("asked"), EXIT_OK.to_owned()]),
        lines(&[final_line("acted on answer"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("ask around"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;

    rig.manager
        .register_pending(&sid, "a1", PendingKind::Question, "q7")
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::WaitingInput).await;
    assert_eq!(
        state_seq(&events).pop().unwrap().1.as_deref(),
        Some("wait registered")
    );

    rig.manager.detach_pending(&sid, "q7").await.unwrap();
    // The turn keeps executing after the window lapses, then the session
    // suspends once no engine process runs.
    let events = wait_state(&rig.store, &sid, SessionState::Suspended).await;
    assert_eq!(
        states_only(&events),
        vec![
            SessionState::Created,
            SessionState::Running,
            SessionState::WaitingInput,
            SessionState::Running,
            SessionState::Suspended,
        ]
    );

    let resolution = rig
        .manager
        .resolve_pending(&sid, "q7", "yes, ship it")
        .await
        .unwrap();
    assert_eq!(resolution, PendingResolution::Injected);
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let specs = rig.engine.specs();
    assert_eq!(specs[1].prompt, "[ctx] Answer to question q7: yes, ship it");
}

#[tokio::test]
async fn an_answer_inside_the_blocking_window_injects_nothing() {
    let rig = rig(&[lines(&[
        sleep_line(400),
        final_line("all set"),
        EXIT_OK.to_owned(),
    ])]);
    let sid = rig
        .manager
        .create_session(create_spec("quick question"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;

    rig.manager
        .register_pending(&sid, "a1", PendingKind::Question, "q1")
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::WaitingInput).await;
    let resolution = rig.manager.resolve_pending(&sid, "q1", "no").await.unwrap();
    assert_eq!(resolution, PendingResolution::Blocking);

    wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(rig.engine.specs().len(), 1, "the answer rode the open turn");
}

#[tokio::test]
async fn spawns_beyond_depth_or_live_agent_caps_are_refused() {
    let mut spec = create_spec("orchestrate");
    spec.caps = caps(|c| {
        c.max_depth = 1;
        c.max_live_agents = 2;
    });
    let rig = rig(&[
        lines(&[sleep_line(30_000), EXIT_OK.to_owned()]),
        lines(&[sleep_line(30_000), EXIT_OK.to_owned()]),
    ]);
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;

    rig.manager
        .spawn_agent(&sid, "a1", spawn_spec("first child"))
        .await
        .unwrap();
    let err = rig
        .manager
        .spawn_agent(&sid, "a2", spawn_spec("grandchild"))
        .await
        .unwrap_err();
    assert!(
        matches!(err, SessionError::DepthExceeded { max: 1 }),
        "got {err:?}"
    );
    let err = rig
        .manager
        .spawn_agent(&sid, "a1", spawn_spec("third live agent"))
        .await
        .unwrap_err();
    assert!(
        matches!(err, SessionError::LiveAgentsExceeded { max: 2 }),
        "got {err:?}"
    );
}

#[tokio::test]
async fn spawns_beyond_the_total_spawn_cap_are_refused() {
    let mut spec = create_spec("orchestrate");
    spec.caps = caps(|c| c.max_total_spawns = 1);
    let rig = rig(&[
        lines(&[sleep_line(30_000), EXIT_OK.to_owned()]),
        lines(&[sleep_line(30_000), EXIT_OK.to_owned()]),
    ]);
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;

    rig.manager
        .spawn_agent(&sid, "a1", spawn_spec("only child"))
        .await
        .unwrap();
    let err = rig
        .manager
        .spawn_agent(&sid, "a1", spawn_spec("one too many"))
        .await
        .unwrap_err();
    assert!(
        matches!(err, SessionError::TotalSpawnsExceeded { max: 1 }),
        "got {err:?}"
    );
}

#[tokio::test]
async fn turn_allowance_passes_through_and_exhaustion_finishes_the_agent() {
    let mut spec = create_spec("capped");
    spec.caps = caps(|c| c.max_turns_per_agent = Some(2));
    let rig = rig(&[
        lines(&[sleep_line(400), final_line("one"), EXIT_OK.to_owned()]),
        lines(&[sleep_line(400), final_line("two"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.manager
        .send(&sid, None, "more", None, None, None, true, false)
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |_| rig.engine.specs().len() == 2).await;
    rig.manager
        .send(&sid, None, "even more", None, None, None, true, false)
        .await
        .unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Failed).await;
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2, "no invocation past the cap");
    assert_eq!(specs[0].max_turns, Some(2));
    assert_eq!(specs[1].max_turns, Some(1), "only the remaining allowance");
    assert_eq!(
        finishes(&events),
        vec![(
            "a1".to_owned(),
            AgentStatus::CapExceeded,
            Some("turn cap exhausted".to_owned())
        )]
    );
    assert_eq!(
        state_seq(&events).pop().unwrap().1.as_deref(),
        Some("root agent: turn cap exhausted")
    );
}

#[tokio::test]
async fn budget_allowance_passes_through_and_exhaustion_finishes_the_agent() {
    let mut spec = create_spec("metered");
    spec.caps = caps(|c| c.max_budget_usd = Some(0.05));
    let rig = rig(&[
        lines(&[
            usage_line(0.04),
            sleep_line(400),
            final_line("one"),
            EXIT_OK.to_owned(),
        ]),
        lines(&[
            usage_line(0.02),
            sleep_line(400),
            final_line("two"),
            EXIT_OK.to_owned(),
        ]),
    ]);
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.manager
        .send(&sid, None, "more", None, None, None, true, false)
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |_| rig.engine.specs().len() == 2).await;
    rig.manager
        .send(&sid, None, "even more", None, None, None, true, false)
        .await
        .unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Failed).await;
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert!((specs[0].max_budget_usd.unwrap() - 0.05).abs() < 1e-9);
    assert!(
        (specs[1].max_budget_usd.unwrap() - 0.01).abs() < 1e-9,
        "only the unspent budget passes through, got {:?}",
        specs[1].max_budget_usd
    );
    assert_eq!(
        finishes(&events),
        vec![(
            "a1".to_owned(),
            AgentStatus::CapExceeded,
            Some("budget cap exhausted".to_owned())
        )]
    );
}

#[tokio::test]
async fn engine_death_resumes_with_a_nudge_then_fails_the_session() {
    let mut spec = create_spec("crashy");
    spec.policies = death_policy(1);
    let rig = rig(&[
        lines(&[session_line("es-dead"), "#exit 1".to_owned()]),
        lines(&["#exit 1".to_owned()]),
    ]);
    let sid = rig.manager.create_session(spec).await.unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Failed).await;
    let cycle: Vec<(&str, u32)> = events
        .iter()
        .filter_map(|e| match e {
            Event::EngineDied(a) => Some(("died", a.attempt)),
            Event::EngineResumed(a) => Some(("resumed", a.attempt)),
            _ => None,
        })
        .collect();
    assert_eq!(
        cycle,
        vec![("died", 1), ("resumed", 1), ("died", 2)],
        "one resume, then the second death is final"
    );
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert_eq!(
        specs[1].engine_session.as_deref(),
        Some("es-dead"),
        "the resume targets the harvested engine session"
    );
    assert_eq!(
        specs[1].prompt,
        "[ctx] Your previous turn ended unexpectedly. Continue the task from where it stopped."
    );
    assert_eq!(
        finishes(&events),
        vec![(
            "a1".to_owned(),
            AgentStatus::Failed,
            Some("engine process exited with failure".to_owned())
        )]
    );
    let meta = rig.store.read_meta(&sid).unwrap();
    assert_eq!(meta.state, SessionState::Failed);
    assert_eq!(
        meta.agents["a1"]
            .engine_sessions
            .get("fake")
            .map(String::as_str),
        Some("es-dead")
    );
}

#[tokio::test]
async fn a_stalled_turn_is_engine_death() {
    let mut spec = create_spec("silent");
    spec.policies = death_policy(1);
    let config = ManagerConfig {
        stall_timeout: Duration::from_millis(150),
        ..ManagerConfig::default()
    };
    let rig = rig_with(
        &[
            lines(&[session_line("es-slow"), sleep_line(30_000)]),
            lines(&[sleep_line(30_000)]),
        ],
        config,
    );
    let sid = rig.manager.create_session(spec).await.unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Failed).await;
    let deaths: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            Event::EngineDied(a) => Some(a.detail.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(deaths.len(), 2);
    assert!(
        deaths.iter().all(|d| d.contains("no output for")),
        "got {deaths:?}"
    );
    let specs = rig.engine.specs();
    assert_eq!(specs[1].engine_session.as_deref(), Some("es-slow"));
    assert_eq!(
        finishes(&events)[0].1,
        AgentStatus::Failed,
        "the second stall exhausts the resume attempts"
    );
}

#[tokio::test]
async fn a_turn_past_turn_max_s_is_engine_death() {
    // A turn that keeps emitting inside the stall window still hits the
    // per-invocation wall-clock ceiling; the cut is an engine death, and
    // the resume bound is shared with every other death cause.
    let mut spec = create_spec("chatty");
    spec.policies = turn_max_policy(1, 1);
    let rig = rig(&[chatty_turn("es-loud"), chatty_turn("es-loud")]);
    let sid = rig.manager.create_session(spec).await.unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Failed).await;
    let cycle: Vec<(&str, u32)> = events
        .iter()
        .filter_map(|e| match e {
            Event::EngineDied(a) => Some(("died", a.attempt)),
            Event::EngineResumed(a) => Some(("resumed", a.attempt)),
            _ => None,
        })
        .collect();
    assert_eq!(
        cycle,
        vec![("died", 1), ("resumed", 1), ("died", 2)],
        "one resume, then the second overrun is final"
    );
    let deaths: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            Event::EngineDied(a) => Some(a.detail.as_str()),
            _ => None,
        })
        .collect();
    assert!(
        deaths.iter().all(|d| d.contains("turn ran past")),
        "got {deaths:?}"
    );
    assert!(
        results(&events).is_empty(),
        "an overrun cut delivers no result"
    );
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert_eq!(specs[1].engine_session.as_deref(), Some("es-loud"));
    assert_eq!(
        finishes(&events)[0].1,
        AgentStatus::Failed,
        "the second overrun exhausts the resume attempts"
    );
}

/// Runs a turn that reports its answer and completion, then plays `ends`,
/// with a native transcript in place. Returns how many info lines it
/// logged and its anchor.
async fn end_answered_turn(ends: &[String]) -> (usize, ForkAnchor) {
    let mut spec = create_spec("answer, then end");
    spec.policies = turn_max_policy(2, 0);
    let mut script = vec![
        session_line("es1"),
        sleep_line(500),
        usage_line(0.01),
        final_line("the answer"),
        EXIT_OK.to_owned(),
    ];
    script.extend_from_slice(ends);
    let rig = rig(&[lines(&script)]);
    let sid = rig.manager.create_session(spec).await.unwrap();
    let state = rig.store.engine_state_dir(&sid, "fake").unwrap();
    std::fs::create_dir_all(state.join("transcripts")).unwrap();
    std::fs::write(state.join("transcripts/es1.jsonl"), "{}\n").unwrap();

    let events = wait_until(&rig.store, &sid, |events| !finishes(events).is_empty()).await;
    assert_eq!(finishes(&events)[0].1, AgentStatus::Completed, "{ends:?}");
    assert!(!events.iter().any(|e| matches!(e, Event::EngineDied(_))));
    let usage = events.iter().filter(|e| matches!(e, Event::Usage(_)));
    assert_eq!(usage.count(), 1, "{ends:?}");
    let infos = events
        .iter()
        .filter(|e| matches!(e, Event::Log(l) if l.level == "info"));
    let row = wait_root_row(&rig.store, &sid, |row| !row.anchors.is_empty()).await;
    (infos.count(), row.anchors[0].clone())
}

#[tokio::test]
async fn a_turn_stopped_with_its_answer_completes_and_stamps_a_boundary_only_anchor() {
    let waiting = json!({"answer_waiting": true}).to_string();
    let over = json!({"turn_over": true}).to_string();
    let stopped = json!({"stopped_commands": 1}).to_string();
    let linger = sleep_line(30_000);
    let ceiling = [waiting.clone(), linger.clone()];
    let commands = [stopped, over.clone()];
    let past_the_exit_grace = [waiting, over, linger];
    let ends = tokio::join!(
        end_answered_turn(&ceiling),
        end_answered_turn(&commands),
        end_answered_turn(&past_the_exit_grace),
    );
    for (name, (infos, anchor)) in [
        ("at turn_max_s", ends.0),
        ("with commands left", ends.1),
        ("past the exit grace", ends.2),
    ] {
        assert_eq!(infos, 1, "{name}");
        assert_eq!(anchor.native_session, None, "{name}");
        assert_eq!(anchor.path, None, "{name}");
    }
}

#[tokio::test]
async fn an_answered_turn_whose_process_exits_by_itself_stamps_a_native_anchor() {
    let ends = [
        json!({"answer_waiting": true}).to_string(),
        json!({"turn_over": true}).to_string(),
    ];
    let (infos, anchor) = end_answered_turn(&ends).await;
    assert_eq!(infos, 0);
    assert_eq!(anchor.native_session.as_deref(), Some("es1"));
    assert!(anchor.path.is_some());
}

#[tokio::test]
async fn the_turn_max_s_clock_restarts_on_each_invocation() {
    // The first invocation overruns the ceiling; the resume gets a fresh
    // ceiling of its own and completes well within it, so the session
    // recovers rather than the clock carrying over.
    let mut spec = create_spec("chatty then calm");
    spec.policies = turn_max_policy(1, 2);
    let rig = rig(&[
        chatty_turn("es-loud"),
        lines(&[final_line("recovered"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig.manager.create_session(spec).await.unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    let cycle: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            Event::EngineDied(_) => Some("died"),
            Event::EngineResumed(_) => Some("resumed"),
            _ => None,
        })
        .collect();
    assert_eq!(cycle, vec!["died", "resumed"]);
    assert_eq!(results(&events), vec![("recovered".to_owned(), None)]);
    assert_eq!(
        finishes(&events),
        vec![("a1".to_owned(), AgentStatus::Completed, None)]
    );
}

#[tokio::test]
async fn a_process_that_outlives_its_stream_is_killed_and_the_stream_classifies_the_turn() {
    // The engine reports a completed turn, closes stdout, and never
    // exits: the exit wait is bounded, and the kill that follows is not
    // an engine death because the stream said the turn completed.
    let rig = rig(&[lines(&[
        final_line("done"),
        EXIT_OK.to_owned(),
        "#hang".to_owned(),
    ])]);
    let started = Instant::now();
    let sid = rig
        .manager
        .create_session(create_spec("wedge after eof"))
        .await
        .unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert!(
        started.elapsed() < Duration::from_secs(9),
        "the turn must end within the exit grace plus the kill escalation"
    );
    assert!(
        !events.iter().any(|e| matches!(e, Event::EngineDied(_))),
        "the post-stream kill is not an engine death"
    );
    assert_eq!(results(&events), vec![("done".to_owned(), None)]);
    assert_eq!(
        finishes(&events),
        vec![("a1".to_owned(), AgentStatus::Completed, None)]
    );
}

#[tokio::test]
async fn an_interrupt_during_the_exit_wait_is_honored_promptly() {
    let rig = rig(&[lines(&[text_line("streamed"), "#hang".to_owned()])]);
    let sid = rig
        .manager
        .create_session(create_spec("interrupt the wait"))
        .await
        .unwrap();
    // The text line is out and stdout closes right after it; give the
    // turn a beat to reach the exit wait before interrupting.
    wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .any(|e| matches!(e, Event::AgentText(t) if t.text == "streamed"))
    })
    .await;
    tokio::time::sleep(Duration::from_millis(250)).await;

    let asked = Instant::now();
    rig.manager.interrupt(&sid, None).await.unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::WaitingInput).await;
    assert!(
        asked.elapsed() < Duration::from_secs(4),
        "the interrupt must not ride out the exit grace"
    );
    assert_eq!(interrupts(&events), vec!["a1"]);
    assert!(
        finishes(&events).is_empty(),
        "the agent stays live after the interrupt"
    );
}

#[tokio::test]
async fn an_interrupt_during_the_exit_wait_kills_the_process() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(FsStore::open(dir.path()).unwrap());
    let (manager, killed) = hanging_manager(&store, false);
    let sid = manager
        .create_session(create_spec("interrupt the wait"))
        .await
        .unwrap();
    wait_state(&store, &sid, SessionState::Running).await;
    // The stream is over at once; give the turn a beat to reach the wait.
    tokio::time::sleep(Duration::from_millis(250)).await;
    assert!(!killed.load(Ordering::SeqCst), "the grace has not run out");

    manager.interrupt(&sid, None).await.unwrap();
    let events = wait_state(&store, &sid, SessionState::WaitingInput).await;
    assert_eq!(interrupts(&events), vec!["a1"]);
    assert!(killed.load(Ordering::SeqCst), "the exec may still run");
}

/// A driver whose execs stream a completed fake turn, then never exit:
/// `wait` pends forever, the way a sandbox exec's exit poll can outlive
/// its stream.
struct HangingDriver {
    wait_fails: bool,
    killed: Arc<AtomicBool>,
}

#[async_trait]
impl SandboxDriver for HangingDriver {
    async fn create(&self, _spec: &SandboxSpec) -> Result<SandboxId, SandboxError> {
        Ok(SandboxId::new("sb-hang"))
    }

    async fn exec(
        &self,
        _id: &SandboxId,
        _e: &ExecSpec,
    ) -> Result<Box<dyn ExecHandle>, SandboxError> {
        Ok(Box::new(HangingExec {
            output: Some(lines(&[final_line("done"), EXIT_OK.to_owned()]).into_bytes()),
            wait_fails: self.wait_fails,
            killed: Arc::clone(&self.killed),
        }))
    }

    async fn destroy(&self, _id: &SandboxId) -> Result<(), SandboxError> {
        Ok(())
    }

    async fn list(&self, _label_filters: &[String]) -> Result<Vec<SandboxInfo>, SandboxError> {
        Ok(Vec::new())
    }
}

struct HangingExec {
    /// The scripted stdout, handed out as one chunk; then the stream is
    /// over while the exec lives on.
    output: Option<Vec<u8>>,
    wait_fails: bool,
    killed: Arc<AtomicBool>,
}

#[async_trait]
impl ExecHandle for HangingExec {
    async fn next_chunk(&mut self) -> Result<Option<ExecChunk>, SandboxError> {
        Ok(self.output.take().map(|bytes| ExecChunk {
            stream: ExecStream::Stdout,
            bytes,
        }))
    }

    async fn wait(&mut self) -> Result<i64, SandboxError> {
        if self.wait_fails {
            return Err(SandboxError::NoExitCode);
        }
        std::future::pending().await
    }

    async fn kill(&mut self) {
        self.killed.store(true, Ordering::SeqCst);
    }
}

fn hanging_manager(store: &Arc<FsStore>, wait_fails: bool) -> (SessionManager, Arc<AtomicBool>) {
    let killed = Arc::new(AtomicBool::new(false));
    let driver = Arc::new(HangingDriver {
        wait_fails,
        killed: Arc::clone(&killed),
    });
    let manager = SessionManager::new(
        Arc::clone(store) as Arc<dyn Store>,
        Arc::new(EventHub::default()),
        Arc::new(SandboxProcessRunner::new(
            driver as _,
            SandboxId::new("sb-hang"),
        )),
        ManagerConfig::default(),
    );
    manager.register_engine(ScriptEngine::new(&[]));
    (manager, killed)
}

#[tokio::test]
async fn a_sandbox_exec_whose_exit_cannot_be_read_is_killed() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(FsStore::open(dir.path()).unwrap());
    let (manager, killed) = hanging_manager(&store, true);
    let mut spec = create_spec("lose the exit");
    spec.policies = death_policy(0);
    let sid = manager.create_session(spec).await.unwrap();

    wait_state(&store, &sid, SessionState::Failed).await;
    assert!(killed.load(Ordering::SeqCst), "the exec may still run");
}

#[tokio::test]
async fn a_sandbox_exec_that_outlives_its_stream_is_killed_and_the_stream_classifies_the_turn() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(FsStore::open(dir.path()).unwrap());
    let (manager, killed) = hanging_manager(&store, false);
    let started = Instant::now();
    let sid = manager
        .create_session(create_spec("wedge in the sandbox"))
        .await
        .unwrap();

    let events = wait_state(&store, &sid, SessionState::Completed).await;
    assert!(
        started.elapsed() < Duration::from_secs(9),
        "the turn must end within the exit grace plus the kill escalation"
    );
    assert!(killed.load(Ordering::SeqCst), "the wedged exec was killed");
    assert_eq!(results(&events), vec![("done".to_owned(), None)]);
    assert_eq!(
        finishes(&events),
        vec![("a1".to_owned(), AgentStatus::Completed, None)]
    );
}

/// A stream that outruns the session task: a burst of `first-` text
/// lines, then a paced tail that keeps the process writing for over a
/// second.
fn flooding_turn() -> String {
    let mut parts = vec![session_line("es-first")];
    for i in 0..400 {
        parts.push(text_line(&format!("first-burst-{i}")));
    }
    for i in 0..300 {
        parts.push(sleep_line(5));
        parts.push(text_line(&format!("first-paced-{i}")));
    }
    parts.push(text_line("first-end"));
    parts.push(EXIT_OK.to_owned());
    lines(&parts)
}

fn from_flooding_exec(event: &Event) -> bool {
    matches!(event, Event::AgentText(t) if t.text.starts_with("first-"))
}

#[tokio::test]
async fn a_cut_execs_stream_never_lands_after_the_next_turn_starts() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(FsStore::open(dir.path()).unwrap());
    let runner = HoldingRunner::new();
    let manager = SessionManager::new(
        Arc::clone(&store) as Arc<dyn Store>,
        Arc::new(EventHub::default()),
        Arc::clone(&runner) as _,
        ManagerConfig::default(),
    );
    manager.register_engine(ScriptEngine::new(&[
        flooding_turn(),
        lines(&[
            text_line("second-text"),
            sleep_line(1000),
            final_line("second-done"),
            EXIT_OK.to_owned(),
        ]),
    ]));
    let mut spec = create_spec("flood until cut");
    spec.result_schema = Some(json!({
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
    }));
    spec.caps = caps(|c| c.max_result_retries = 1);
    // The flooding exec's terminate parks until the release below, so
    // the process lives on, still writing, while the next turn starts.
    runner.hold_next_spawn();
    let sid = manager.create_session(spec).await.unwrap();
    wait_until(&store, &sid, |events| events.iter().any(from_flooding_exec)).await;

    // One rejected submit spends the retry budget: the root fails and
    // its turn is cancelled out from under it mid-burst. The reopening
    // send queues right behind it, so the next turn can start before
    // the session drains the cut turn's forwarded lines.
    let (rejected, reopened) = tokio::join!(
        manager.submit_result(&sid, "a1", json!({"nope": 1})),
        manager.send(&sid, None, "carry on", None, None, None, true, false),
    );
    assert!(
        matches!(rejected, Err(SessionError::ResultInvalid { .. })),
        "got {rejected:?}"
    );
    reopened.unwrap();
    wait_until(&store, &sid, |events| turn_starts(events).len() == 2).await;
    // The cut exec keeps writing its paced tail while the next turn runs.
    tokio::time::sleep(Duration::from_millis(300)).await;
    runner.release();
    manager
        .submit_result(&sid, "a1", json!({"ok": true}))
        .await
        .unwrap();
    wait_state(&store, &sid, SessionState::Completed).await;

    let frames = store.events_after(&sid, 0).unwrap();
    let events = decode(&frames);
    let logged = || frames.iter().map(|f| f.seq).zip(&events);
    let (next_start, _) = logged()
        .filter(|(_, e)| matches!(e, Event::TurnStarted(t) if t.agent_id == "a1"))
        .nth(1)
        .unwrap();
    let late: Vec<(u64, &Event)> = logged()
        .filter(|(seq, e)| *seq > next_start && from_flooding_exec(e))
        .collect();
    assert!(
        late.is_empty(),
        "the cut exec's events landed after turn.started at seq {next_start}: {late:#?}"
    );
    assert!(
        logged().any(|(seq, e)| seq > next_start
            && matches!(e, Event::AgentText(t) if t.text == "second-text")),
        "the next exec's stream lands after its turn.started"
    );
    // The cut landed before the flooding exec finished.
    let raw = std::fs::read_to_string(
        dir.path()
            .join("sessions")
            .join(&sid)
            .join("raw")
            .join("t0001-a1"),
    )
    .unwrap();
    assert!(
        !raw.contains("first-end"),
        "the flooding exec ran to its end before the cut"
    );
    let last_read = raw
        .lines()
        .rev()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .find_map(|v| {
            v["emit"]["data"]["text"]
                .as_str()
                .filter(|t| t.starts_with("first-"))
                .map(str::to_owned)
        })
        .unwrap();
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, Event::AgentText(t) if t.text == last_read)),
        "a line read from the cut exec reached the log: {last_read}"
    );
}

#[tokio::test]
async fn engine_death_recovers_when_the_nudged_resume_succeeds() {
    let rig = rig(&[
        lines(&[session_line("es-flaky"), "#exit 1".to_owned()]),
        lines(&[final_line("recovered"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("survive one crash"))
        .await
        .unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    let cycle: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            Event::EngineDied(_) => Some("died"),
            Event::EngineResumed(_) => Some("resumed"),
            _ => None,
        })
        .collect();
    assert_eq!(cycle, vec!["died", "resumed"]);
    assert_eq!(results(&events), vec![("recovered".to_owned(), None)]);
    assert_eq!(
        finishes(&events),
        vec![("a1".to_owned(), AgentStatus::Completed, None)]
    );
    let specs = rig.engine.specs();
    assert_eq!(specs[1].engine_session.as_deref(), Some("es-flaky"));
    assert_eq!(
        specs[1].prompt,
        "[ctx] Your previous turn ended unexpectedly. Continue the task from where it stopped."
    );
}

#[tokio::test]
async fn exhausted_deaths_fail_the_session_with_a_recoverable_reference() {
    let mut spec = create_spec("doomed");
    spec.policies = death_policy(0);
    let rig = rig(&[lines(&[session_line("es-gone"), "#exit 1".to_owned()])]);
    let sid = rig.manager.create_session(spec).await.unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Failed).await;
    let (state, reason) = state_seq(&events).pop().unwrap();
    assert_eq!(state, SessionState::Failed);
    let reason = reason.unwrap();
    assert!(
        reason.contains("recoverable: engine session es-gone"),
        "the failure names the engine session: {reason:?}"
    );
    assert!(
        reason.contains("transcript raw/t0001-a1"),
        "the failure points at the turn transcript: {reason:?}"
    );
    let meta = rig.store.read_meta(&sid).unwrap();
    assert_eq!(
        meta.agents["a1"]
            .engine_sessions
            .get("fake")
            .map(String::as_str),
        Some("es-gone")
    );
}

/// A root whose first turn reports a failed end while a send and a
/// two-message run queue behind it; the one resume runs the
/// continuation nudge and dies mid-stream, failing the root. The third
/// script serves the turn after the reopen.
async fn failed_root_with_queued_inputs() -> (Rig, String) {
    let mut spec = create_spec("fragile");
    spec.policies = death_policy(1);
    let rig = rig(&[
        lines(&[
            session_line("es-q"),
            sleep_line(800),
            EXIT_FAILED.to_owned(),
        ]),
        lines(&[session_line("es-q")]),
        lines(&[final_line("back on track"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_until(&rig.store, &sid, |events| turn_starts(events).len() == 1).await;
    rig.manager
        .send(&sid, None, "queued send", None, None, None, true, false)
        .await
        .unwrap();
    rig.manager
        .run(
            &sid,
            None,
            vec!["batch one".to_owned(), "batch two".to_owned()],
            None,
            None,
            None,
            true,
            false,
        )
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Failed).await;
    (rig, sid)
}

#[tokio::test]
async fn a_failed_root_keeps_inputs_queued_behind_it_and_a_reopen_delivers_them_first() {
    let (rig, sid) = failed_root_with_queued_inputs().await;
    let events = decode(&rig.store.events_after(&sid, 0).unwrap());
    let expected: Vec<(String, String)> = ["fragile", "queued send", "batch one", "batch two"]
        .iter()
        .map(|text| ("a1".to_owned(), (*text).to_owned()))
        .collect();
    assert_eq!(
        inputs(&events),
        expected,
        "every queued message is on the log as an input"
    );
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2, "no turn ran the queued messages yet");
    assert_eq!(
        specs[1].prompt,
        "[ctx] Your previous turn ended unexpectedly. Continue the task from where it stopped.",
        "the resume runs the nudge alone"
    );
    assert_eq!(specs[1].engine_session.as_deref(), Some("es-q"));
    assert_eq!(
        turn_nudges(&events),
        vec![false, true],
        "the resume's turn.started marks it a nudge, so nothing reads the queued inputs as consumed"
    );
    assert_eq!(
        finishes(&events),
        vec![(
            "a1".to_owned(),
            AgentStatus::Failed,
            Some("engine stream ended mid-turn".to_owned())
        )]
    );
    assert_eq!(
        projected_queue(&rig.store, &sid),
        vec!["queued send", "batch one", "batch two"],
        "the failed root keeps its queue in the projection"
    );

    // A reopen revives the root on its stored engine session; the kept
    // messages run first, in accept order, in one turn with the new send.
    rig.manager
        .send(
            &sid,
            None,
            "after the failure",
            None,
            None,
            None,
            true,
            false,
        )
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 3);
    assert_eq!(
        specs[2].prompt,
        "queued send\n\nbatch one\n\nbatch two\n\nafter the failure"
    );
    assert_eq!(specs[2].engine_session.as_deref(), Some("es-q"));
    assert_eq!(turn_nudges(&events), vec![false, true, false]);
    assert!(
        state_seq(&events).contains(&(SessionState::Running, Some("reopened by send".to_owned()))),
        "got {:?}",
        state_seq(&events)
    );
    assert_eq!(results(&events), vec![("back on track".to_owned(), None)]);
    assert!(projected_queue(&rig.store, &sid).is_empty());
}

#[tokio::test]
async fn a_bound_reopen_runs_the_unbound_kept_entries_on_its_binding() {
    let (rig, sid) = failed_root_with_queued_inputs().await;
    rig.manager
        .send(
            &sid,
            None,
            "after the failure",
            Some("fake-2"),
            None,
            None,
            true,
            false,
        )
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 3);
    assert_eq!(
        specs[2].model, "fake-2",
        "the kept entries ride the reopen's binding"
    );
    assert_eq!(
        specs[2].prompt,
        "queued send\n\nbatch one\n\nbatch two\n\nafter the failure"
    );

    // The reopen's turn lists every row it drains, the kept ones first.
    let log = seq_log(&rig.store, &sid);
    let rows: Vec<u64> = ["queued send", "batch one", "batch two", "after the failure"]
        .iter()
        .map(|text| input_seq(&log, text))
        .collect();
    assert_eq!(root_turns(&log).last(), Some(&listing(&rows)));
}

#[tokio::test]
async fn an_empty_create_prompt_is_refused_before_anything_is_created() {
    let rig = rig(&[]);
    let err = rig
        .manager
        .create_session(create_spec(""))
        .await
        .unwrap_err();
    assert!(matches!(err, SessionError::EmptyPrompt), "got {err:?}");
    assert_eq!(err.wire_code(), ErrorCode::Invalid);
    assert!(rig.store.list_sessions().unwrap().sessions.is_empty());
    assert!(rig.engine.specs().is_empty());
}

#[tokio::test]
async fn an_empty_run_revives_a_failed_root_holding_kept_input() {
    let (rig, sid) = failed_root_with_queued_inputs().await;
    rig.manager
        .run(&sid, None, vec![], None, None, None, true, false)
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 3);
    assert_eq!(specs[2].prompt, "queued send\n\nbatch one\n\nbatch two");
    assert_eq!(specs[2].engine_session.as_deref(), Some("es-q"));
    assert!(
        state_seq(&events).contains(&(SessionState::Running, Some("reopened by send".to_owned()))),
        "got {:?}",
        state_seq(&events)
    );
    assert_eq!(inputs(&events).len(), 4, "the empty run adds no input");
    assert!(projected_queue(&rig.store, &sid).is_empty());
}

#[tokio::test]
async fn a_kill_drops_the_queue_behind_a_running_turn() {
    let rig = rig(&[lines(&[sleep_line(5000), EXIT_OK.to_owned()])]);
    let sid = rig
        .manager
        .create_session(create_spec("long"))
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| turn_starts(events).len() == 1).await;
    rig.manager
        .send(&sid, None, "never runs", None, None, None, true, false)
        .await
        .unwrap();
    assert_eq!(
        projected_queue(&rig.store, &sid),
        vec!["never runs"],
        "an accepted send is projected before the reply"
    );

    rig.manager.kill(&sid).await.unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Killed).await;
    assert!(projected_queue(&rig.store, &sid).is_empty());
    assert!(events.iter().any(|e| matches!(e, Event::Log(l)
        if l.level == "info" && l.message == "agent a1 is terminal; 1 queued input(s) discarded")));
    assert_eq!(rig.engine.specs().len(), 1);
}

#[tokio::test]
async fn a_cap_exceeded_finish_drops_its_queue() {
    let rig = rig(&[lines(&[
        sleep_line(400),
        final_line("only turn"),
        EXIT_OK.to_owned(),
    ])]);
    let mut spec = create_spec("capped");
    spec.caps = caps(|c| c.max_turns_per_agent = Some(1));
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_until(&rig.store, &sid, |events| turn_starts(events).len() == 1).await;
    rig.manager
        .send(&sid, None, "over the cap", None, None, None, true, false)
        .await
        .unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Failed).await;
    assert_eq!(
        finishes(&events),
        vec![(
            "a1".to_owned(),
            AgentStatus::CapExceeded,
            Some("turn cap exhausted".to_owned())
        )]
    );
    assert!(projected_queue(&rig.store, &sid).is_empty());
    assert!(events.iter().any(|e| matches!(e, Event::Log(l)
        if l.level == "info" && l.message == "agent a1 is terminal; 1 queued input(s) discarded")));
    assert_eq!(rig.engine.specs().len(), 1);
}

#[tokio::test]
async fn a_failed_childs_kept_queue_leaves_the_session_quiet_and_rides_its_revival() {
    let mut spec = create_spec("orchestrate");
    spec.policies = death_policy(0);
    let rig = rig(&[
        // Root turn 1: outlives the child's failure.
        lines(&[
            sleep_line(1000),
            final_line("phase one"),
            EXIT_OK.to_owned(),
        ]),
        // Child: fails outright while a send waits behind its turn.
        lines(&[session_line("c"), sleep_line(400), EXIT_FAILED.to_owned()]),
        // Root turn 2: the failure notice; quiet end.
        lines(&[final_line("handled"), EXIT_OK.to_owned()]),
        // Child revival turn.
        lines(&[final_line("child redone"), EXIT_OK.to_owned()]),
        // Root turn 3: the revived child's summary.
        lines(&[final_line("all done"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.manager
        .spawn_agent(&sid, "a1", spawn_spec("fragile work"))
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| {
        turn_starts(events).iter().any(|id| id == "a2")
    })
    .await;
    rig.manager
        .send(
            &sid,
            Some("a2"),
            "kept for later",
            None,
            None,
            None,
            true,
            false,
        )
        .await
        .unwrap();

    // The child's kept queue is not outstanding work: the root's notice
    // turn ends quiet and completes the session.
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert!(finishes(&events).contains(&(
        "a2".to_owned(),
        AgentStatus::Failed,
        Some("engine reported a failed turn".to_owned())
    )));
    assert_eq!(
        states_only(&events),
        vec![
            SessionState::Created,
            SessionState::Running,
            SessionState::Completed,
        ]
    );
    assert_eq!(results(&events), vec![("handled".to_owned(), None)]);
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 3, "the kept send ran no turn");
    assert_eq!(
        specs[2].prompt,
        "[ctx] Agent a2 failed: engine reported a failed turn"
    );
    let kept: Vec<String> = rig.store.read_meta(&sid).unwrap().agents["a2"]
        .queue
        .iter()
        .map(|q| q.text.clone())
        .collect();
    assert_eq!(kept, vec!["kept for later"]);

    // A send revives the child: the kept entry runs first, batched with
    // the new text. Its summary revives the root, and the session
    // completes again.
    rig.manager
        .send(
            &sid,
            Some("a2"),
            "after the completion",
            None,
            None,
            None,
            true,
            false,
        )
        .await
        .unwrap();
    let events = wait_until(&rig.store, &sid, |events| {
        results(events).len() == 2 && states_only(events).last() == Some(&SessionState::Completed)
    })
    .await;
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 5);
    assert_eq!(specs[3].agent, "a2");
    assert_eq!(specs[3].prompt, "kept for later\n\nafter the completion");
    assert_eq!(specs[4].prompt, "[ctx] Agent a2 completed: child redone");
    assert!(
        state_seq(&events).contains(&(SessionState::Running, Some("revived by send".to_owned()))),
        "got {:?}",
        state_seq(&events)
    );
    assert_eq!(
        results(&events),
        vec![("handled".to_owned(), None), ("all done".to_owned(), None)]
    );
    assert!(
        rig.store.read_meta(&sid).unwrap().agents["a2"]
            .queue
            .is_empty()
    );
}

#[tokio::test]
async fn a_rate_limited_turn_waits_until_the_reset_and_retries() {
    // The default policy is wait: the failed turn emits rate.limited
    // with the reported reset and retries there instead of burning an
    // engine-death attempt.
    let reset = unix_now() + 2;
    let rig = rig_with(
        &[
            lines(&[
                session_line("es-rl"),
                rate_limit_line(Some(reset), "requests exhausted"),
                EXIT_FAILED.to_owned(),
            ]),
            lines(&[final_line("after the reset"), EXIT_OK.to_owned()]),
        ],
        fast_rate_config(),
    );
    let sid = rig
        .manager
        .create_session(create_spec("press on"))
        .await
        .unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    let limited = limits(&events);
    assert_eq!(limited.len(), 1);
    let reset_at = &limited[0].reset_at;
    assert_eq!(limited[0].action, RateLimitedAction::Waiting);
    assert_eq!(limited[0].engine, "fake");
    assert_eq!(limited[0].profile, "default");
    assert!(
        reset_at.as_deref().is_some_and(|r| r.ends_with('Z')),
        "the parseable reset surfaces as RFC 3339: {reset_at:?}"
    );
    assert!(
        !events.iter().any(|e| matches!(e, Event::EngineDied(_))),
        "a rate-limited death is not an engine death"
    );
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2, "one retry at the reset");
    assert_eq!(specs[1].engine_session.as_deref(), Some("es-rl"));
    assert_eq!(results(&events), vec![("after the reset".to_owned(), None)]);
}

#[tokio::test]
async fn an_exhausted_rate_limit_wait_budget_fails_the_session() {
    let mut spec = create_spec("wait forever");
    spec.policies = wait_budget_policy(5);
    let rig = rig_with(
        &[lines(&[
            session_line("es-wall"),
            rate_limit_line(Some(unix_now() + 3600), "weekly limit reached"),
            EXIT_FAILED.to_owned(),
        ])],
        fast_rate_config(),
    );
    let sid = rig.manager.create_session(spec).await.unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Failed).await;
    let limited = limits(&events);
    assert_eq!(limited.len(), 1);
    assert_eq!(limited[0].action, RateLimitedAction::Failing);
    assert_eq!(limited[0].retry_at, None, "no retry is scheduled");
    assert_eq!(rig.engine.specs().len(), 1, "no retry past the budget");
    let fins = finishes(&events);
    assert_eq!(fins[0].1, AgentStatus::Failed);
    assert!(
        fins[0]
            .2
            .as_deref()
            .is_some_and(|m| m.contains("wait budget of 5s exhausted")),
        "got {fins:?}"
    );
    let (_, reason) = state_seq(&events).pop().unwrap();
    assert!(
        reason
            .as_deref()
            .is_some_and(|r| r.contains("recoverable: engine session es-wall")),
        "got {reason:?}"
    );
}

#[tokio::test]
async fn a_reset_days_away_waits_under_the_default_budget() {
    // Real policy seconds: the retry is due at the reported reset, so
    // retry_at and reset_at name the same instant.
    let reset = unix_now() + 3 * 86_400;
    let rig = rig(&[lines(&[
        session_line("es-week"),
        rate_limit_line(Some(reset), "seven-day limit reached"),
        EXIT_FAILED.to_owned(),
    ])]);
    let sid = rig
        .manager
        .create_session(create_spec("press on"))
        .await
        .unwrap();

    let events = wait_until(&rig.store, &sid, |e| !limits(e).is_empty()).await;
    let limited = limits(&events);
    assert_eq!(limited[0].action, RateLimitedAction::Waiting);
    assert_eq!(limited[0].agent_id, "a1");
    assert_eq!(limited[0].detail, "seven-day limit reached");
    assert!(limited[0].reset_at.is_some());
    assert_eq!(limited[0].retry_at, limited[0].reset_at);

    rig.manager.interrupt(&sid, None).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::WaitingInput).await;
    assert_eq!(rig.engine.specs().len(), 1);
}

/// Whether `retry_at` is `wait_s` seconds after some second in
/// `from..=to`, the window in which the session scheduled the wait.
fn retry_after(retry_at: Option<&str>, from: i64, to: i64, wait_s: i64) -> bool {
    (from..=to).any(|t| retry_at == Some(rfc3339_utc(t + wait_s).as_str()))
}

#[tokio::test]
async fn a_reset_already_past_backs_off_instead() {
    let rig = rig(&[lines(&[
        session_line("es-past"),
        rate_limit_line(Some(unix_now() - 60), "limit reached"),
        EXIT_FAILED.to_owned(),
    ])]);
    let from = unix_now();
    let sid = rig
        .manager
        .create_session(create_spec("press on"))
        .await
        .unwrap();

    let events = wait_until(&rig.store, &sid, |e| !limits(e).is_empty()).await;
    let to = unix_now();
    let limited = limits(&events);
    assert_eq!(limited[0].action, RateLimitedAction::Waiting);
    assert!(limited[0].reset_at.is_some());
    assert_ne!(limited[0].retry_at, limited[0].reset_at);
    assert!(
        retry_after(limited[0].retry_at.as_deref(), from, to, 60),
        "the first backoff step is 60 s: {limited:?}"
    );

    rig.manager.interrupt(&sid, None).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::WaitingInput).await;
}

#[tokio::test]
async fn a_backoff_step_past_the_budget_waits_only_what_is_left() {
    // Real policy seconds: the 60 s first step is cut to the 30 s budget,
    // and the retry is due when the budget runs out.
    let mut spec = create_spec("poll");
    spec.policies = wait_budget_policy(30);
    let rig = rig(&[no_reset_limit()]);
    let from = unix_now();
    let sid = rig.manager.create_session(spec).await.unwrap();

    let events = wait_until(&rig.store, &sid, |e| !limits(e).is_empty()).await;
    let to = unix_now();
    let limited = limits(&events);
    assert_eq!(limited[0].action, RateLimitedAction::Waiting);
    assert!(
        retry_after(limited[0].retry_at.as_deref(), from, to, 30),
        "the wait lasts the 30 s left: {limited:?}"
    );

    rig.manager.interrupt(&sid, None).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::WaitingInput).await;
}

/// A turn that hits a rate limit with no reset.
fn no_reset_limit() -> String {
    lines(&[
        session_line("es-poll"),
        rate_limit_line(None, "usage limit reached"),
        EXIT_FAILED.to_owned(),
    ])
}

#[tokio::test]
async fn no_reset_waits_back_off_and_the_last_step_is_clamped_to_the_budget() {
    // Steps 60, 120, 240, 480, 960, 1920, then 3600 each: a budget of
    // 11080 takes the six doubling steps (3780), two full hours (10980),
    // and a last step cut to the 100 s left. The tenth limit finds
    // nothing left and fails.
    let mut spec = create_spec("poll");
    spec.policies = wait_budget_policy(11_080);
    let config = ManagerConfig {
        rate_limit_unit: Duration::from_micros(100),
        ..ManagerConfig::default()
    };
    let scripts: Vec<String> = std::iter::repeat_n(no_reset_limit(), 10).collect();
    let rig = rig_with(&scripts, config);
    let sid = rig.manager.create_session(spec).await.unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Failed).await;
    let limited = limits(&events);
    let actions: Vec<_> = limited.iter().map(|r| r.action).collect();
    let mut expected = vec![RateLimitedAction::Waiting; 9];
    expected.push(RateLimitedAction::Failing);
    assert_eq!(actions, expected);
    assert!(
        limited[..9]
            .iter()
            .all(|r| r.reset_at.is_none() && r.retry_at.is_some()),
        "every wait names its retry instant: {limited:?}"
    );
    assert_eq!(limited[9].retry_at, None);
    assert_eq!(rig.engine.specs().len(), 10);
    let fins = finishes(&events);
    assert!(
        fins[0]
            .2
            .as_deref()
            .is_some_and(|m| m.contains("wait budget of 11080s exhausted")),
        "got {fins:?}"
    );
}

#[tokio::test]
async fn a_completed_turn_resets_the_backoff_step() {
    // A budget of 180 holds the 60 and 120 steps. After the completed
    // turn the steps restart at 60, so two more waits fit; a step left
    // at 240 would take the whole budget in one wait.
    let mut spec = create_spec("poll");
    spec.policies = wait_budget_policy(180);
    let rig = rig_with(
        &[
            no_reset_limit(),
            no_reset_limit(),
            lines(&[final_line("through"), EXIT_OK.to_owned()]),
            no_reset_limit(),
            no_reset_limit(),
            no_reset_limit(),
        ],
        fast_rate_config(),
    );
    let sid = rig.manager.create_session(spec).await.unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(limits(&events).len(), 2);

    rig.manager
        .send(&sid, None, "again", None, None, None, true, false)
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Failed).await;
    let actions: Vec<_> = limits(&events).iter().map(|r| r.action).collect();
    assert_eq!(
        actions,
        vec![
            RateLimitedAction::Waiting,
            RateLimitedAction::Waiting,
            RateLimitedAction::Waiting,
            RateLimitedAction::Waiting,
            RateLimitedAction::Failing,
        ]
    );
    assert_eq!(rig.engine.specs().len(), 6);
}

#[tokio::test]
async fn the_fail_policy_fails_a_rate_limited_turn_immediately() {
    let mut spec = create_spec("no patience");
    spec.policies = rate_policy(RateLimitAction::Fail);
    let rig = rig_with(
        &[lines(&[
            rate_limit_line(None, "requests exhausted"),
            EXIT_FAILED.to_owned(),
        ])],
        fast_rate_config(),
    );
    let sid = rig.manager.create_session(spec).await.unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Failed).await;
    let limited = limits(&events);
    assert_eq!(limited.len(), 1);
    assert_eq!(limited[0].action, RateLimitedAction::Failing);
    assert_eq!(limited[0].reset_at, None, "no reset was reported");
    assert_eq!(rig.engine.specs().len(), 1, "no retry under fail");
    assert_eq!(
        finishes(&events),
        vec![(
            "a1".to_owned(),
            AgentStatus::Failed,
            Some("rate limited: requests exhausted".to_owned())
        )]
    );
}

#[tokio::test]
async fn the_failover_policy_switches_profile_and_resumes_the_turn() {
    let mut spec = create_spec("switch profiles");
    spec.policies = rate_policy(RateLimitAction::Failover("backup".to_owned()));
    let rig = rig_with(
        &[
            lines(&[
                rate_limit_line(None, "requests exhausted"),
                EXIT_FAILED.to_owned(),
            ]),
            // The resume turn under the fallback profile completes.
            lines(&[final_line("recovered"), EXIT_OK.to_owned()]),
        ],
        fast_rate_config(),
    );
    let sid = rig.manager.create_session(spec).await.unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    let limited = limits(&events);
    assert_eq!(limited.len(), 1);
    assert_eq!(limited[0].action, RateLimitedAction::Failover);

    // The switch is recorded on the timeline and the fallback profile is
    // now the engine's mount.
    let switched = events
        .iter()
        .find_map(|e| match e {
            Event::SessionProfile(p) => Some(p),
            _ => None,
        })
        .expect("a session.profile event");
    assert_eq!(switched.engine, "fake");
    assert_eq!(switched.profile, "backup");
    assert_eq!(
        rig.store.read_meta(&sid).unwrap().config.profiles["fake"],
        "backup"
    );

    // The engine ran a second turn: the resume under the fallback.
    assert_eq!(rig.engine.specs().len(), 2, "the turn was not resumed");
}

/// A rig whose first turn rate-limits with the reset `offset_s` policy
/// seconds out; the second script serves a later resume turn.
fn retry_pending_rig(session: &str, offset_s: u64) -> Rig {
    rig_with(
        &[
            lines(&[
                session_line(session),
                rate_limit_line(
                    Some(unix_now() + i64::try_from(offset_s).unwrap()),
                    "requests exhausted",
                ),
                EXIT_FAILED.to_owned(),
            ]),
            lines(&[final_line("resumed"), EXIT_OK.to_owned()]),
        ],
        fast_rate_config(),
    )
}

#[tokio::test]
async fn interrupt_cancels_a_pending_rate_limit_retry() {
    // Under the wait policy an operator interrupt covers a pending
    // retry, not just a running turn: turn.interrupted fires, the retry
    // never fires at the reset, the session rests at waiting-input, and
    // a later send resumes the same conversation.
    //
    // The reset sits 2000 policy seconds out - a 4s real window at the
    // fast unit between rate.limited and the scheduled retry, so the
    // interrupt always lands first.
    let offset_s = 2000;
    let rig = retry_pending_rig("es-rl-cut", offset_s);
    let sid = rig
        .manager
        .create_session(create_spec("press on"))
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |e| !limits(e).is_empty()).await;

    rig.manager.interrupt(&sid, None).await.unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::WaitingInput).await;
    assert_eq!(interrupts(&events), vec!["a1"]);
    assert!(finishes(&events).is_empty(), "the agent stays live");
    assert!(
        !events.iter().any(|e| matches!(e, Event::EngineDied(_))),
        "an interrupt is not an engine death"
    );

    // Well past the reset, the cancelled retry has fired nothing: the
    // rejected attempt stays the only engine invocation and the session
    // still rests. The retry's sleeper started no earlier than the
    // observed rate.limited event, so its full window plus a margin,
    // slept from here, is past its deadline.
    let full_wait = fast_rate_config().rate_limit_unit * u32::try_from(offset_s).unwrap();
    tokio::time::sleep(full_wait + Duration::from_millis(500)).await;
    assert_eq!(rig.engine.specs().len(), 1, "the retry never fired");
    let after = decode(&rig.store.events_after(&sid, 0).unwrap());
    assert_eq!(
        states_only(&after).last(),
        Some(&SessionState::WaitingInput)
    );

    rig.manager
        .send(&sid, None, "carry on", None, None, None, true, false)
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(results(&events), vec![("resumed".to_owned(), None)]);
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2, "the send ran as a resume turn");
    assert_eq!(
        specs[1].engine_session.as_deref(),
        Some("es-rl-cut"),
        "the resume rides the stored engine session"
    );
    assert_eq!(specs[1].prompt, "carry on");
}

#[tokio::test]
async fn a_named_interrupt_cancels_that_agents_pending_retry() {
    // The reset sits 10000 policy seconds out (20s real, inside the
    // default wait budget): the retry cannot fire within the test, so
    // no bounded sleep is needed and the pre-interrupt window is wide.
    let rig = retry_pending_rig("es-rl-named", 10_000);
    let sid = rig
        .manager
        .create_session(create_spec("press on"))
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |e| !limits(e).is_empty()).await;

    rig.manager.interrupt(&sid, Some("a1")).await.unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::WaitingInput).await;
    assert_eq!(interrupts(&events), vec!["a1"]);
    assert!(finishes(&events).is_empty(), "the agent stays live");

    rig.manager
        .send(&sid, None, "carry on", None, None, None, true, false)
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2, "the send ran as a resume turn");
    assert_eq!(specs[1].engine_session.as_deref(), Some("es-rl-named"));
}

#[tokio::test]
async fn an_interrupt_racing_a_rate_limited_turn_leaves_no_retry() {
    // The turn signals the rate limit mid-stream, then idles until the
    // interrupt cuts it ahead of the scripted failure exit. The stop
    // order wins: no rate.limited action, no scheduled retry, and the
    // session rests for the next send. (The narrower interleaving - the
    // interrupt command processed while the rate-limited turn end is
    // already queued in the session mailbox - cannot be forced from
    // outside the session task; this is the closest deterministic
    // ordering.)
    let rig = rig_with(
        &[
            lines(&[
                session_line("es-race"),
                rate_limit_line(Some(unix_now() + 10), "requests exhausted"),
                text_line("limited"),
                sleep_line(30_000),
                EXIT_FAILED.to_owned(),
            ]),
            lines(&[final_line("resumed"), EXIT_OK.to_owned()]),
        ],
        fast_rate_config(),
    );
    let sid = rig
        .manager
        .create_session(create_spec("press on"))
        .await
        .unwrap();
    // The text after the rate-limit line proves the signal was parsed
    // before the interrupt lands.
    wait_until(&rig.store, &sid, |e| {
        e.iter()
            .any(|ev| matches!(ev, Event::AgentText(t) if t.text == "limited"))
    })
    .await;

    rig.manager.interrupt(&sid, None).await.unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::WaitingInput).await;
    assert_eq!(interrupts(&events), vec!["a1"]);
    assert!(
        limits(&events).is_empty(),
        "the interrupt wins over the rate-limit signal: no action is taken"
    );
    assert!(
        !events.iter().any(|e| matches!(e, Event::EngineDied(_))),
        "an interrupt is not an engine death"
    );
    assert!(finishes(&events).is_empty(), "the agent stays live");

    rig.manager
        .send(&sid, None, "carry on", None, None, None, true, false)
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2, "no retry fired; the send ran the resume");
    assert_eq!(specs[1].engine_session.as_deref(), Some("es-race"));
}

const CAPACITY: &str = "Selected model is at capacity";

/// A turn that fails on a model at capacity.
fn overloaded_turn(session: &str) -> String {
    lines(&[
        session_line(session),
        overload_line(CAPACITY),
        EXIT_FAILED.to_owned(),
    ])
}

/// Each `engine.retrying` as `(agent_id, attempt, detail, retry_at)`.
fn retrying(events: &[Event]) -> Vec<(&str, u32, &str, Option<&str>)> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::EngineRetrying(r) => Some((
                r.agent_id.as_str(),
                r.attempt,
                r.detail.as_str(),
                r.retry_at.as_deref(),
            )),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn an_overloaded_death_waits_30_s_then_resumes_with_the_continuation_nudge() {
    // Waits pass at 50 ms per policy second: the 30 s first step is a
    // 1.5 s window in which the record can be read.
    let config = ManagerConfig {
        rate_limit_unit: Duration::from_millis(50),
        ..ManagerConfig::default()
    };
    let rig = rig_with(
        &[
            overloaded_turn("es-ov"),
            lines(&[final_line("back"), EXIT_OK.to_owned()]),
        ],
        config,
    );
    let from_ms = now_unix_ms();
    let sid = rig
        .manager
        .create_session(create_spec("press on"))
        .await
        .unwrap();

    let row = wait_root_row(&rig.store, &sid, |r| r.retry.is_some()).await;
    let to_ms = now_unix_ms();
    let retry = row.retry.unwrap();
    assert_eq!((retry.kind.as_str(), retry.charged_s), ("overload", 30));
    assert!(
        (from_ms + 1500..=to_ms + 1500).contains(&retry.due_ms),
        "the wait lasts 30 policy seconds: {retry:?}"
    );
    assert_eq!((row.overload_waited_s, row.overload_backoff), (30, 1));
    assert_eq!((row.rate_waited_s, row.rate_backoff), (0, 0));

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    let retry_at = rfc3339_utc(retry.due_ms.div_euclid(1000));
    assert_eq!(
        retrying(&events),
        vec![("a1", 1, CAPACITY, Some(retry_at.as_str()))]
    );
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, Event::EngineDied(_) | Event::EngineResumed(_))),
        "a capacity wait is not an engine death"
    );
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert!(
        specs[1].prompt.contains("Continue the task"),
        "the retry resumes with the continuation nudge: {}",
        specs[1].prompt
    );
    assert_eq!(specs[1].engine_session.as_deref(), Some("es-ov"));
    assert_eq!(results(&events), vec![("back".to_owned(), None)]);
    // The completed turn reset the counters.
    let row = rig.store.read_meta(&sid).unwrap().agents["a1"].clone();
    assert_eq!(
        (row.retry, row.overload_waited_s, row.overload_backoff),
        (None, 0, 0)
    );
}

#[tokio::test]
async fn overload_waits_double_to_the_cap_and_fail_after_an_hour_of_waiting() {
    // Steps 30, 60, 120, 240, 480, then 600 four times, and a tenth cut
    // to the 270 s left of 3600. The eleventh overload finds nothing
    // left and fails.
    let config = ManagerConfig {
        rate_limit_unit: Duration::from_micros(100),
        ..ManagerConfig::default()
    };
    let scripts: Vec<String> = std::iter::repeat_n(overloaded_turn("es-cap"), 11).collect();
    let rig = rig_with(&scripts, config);
    let sid = rig
        .manager
        .create_session(create_spec("press on"))
        .await
        .unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Failed).await;
    let waits = retrying(&events);
    let attempts: Vec<u32> = waits.iter().map(|w| w.1).collect();
    assert_eq!(attempts, (1..=10).collect::<Vec<u32>>());
    assert!(
        waits
            .iter()
            .all(|w| w.0 == "a1" && w.2 == CAPACITY && w.3.is_some()),
        "got {waits:?}"
    );
    assert!(!events.iter().any(|e| matches!(e, Event::EngineDied(_))));
    assert_eq!(rig.engine.specs().len(), 11);
    assert_eq!(
        finishes(&events),
        vec![(
            "a1".to_owned(),
            AgentStatus::Failed,
            Some(format!(
                "overloaded: {CAPACITY}; overload wait of 3600s exhausted"
            ))
        )]
    );
    let row = rig.store.read_meta(&sid).unwrap().agents["a1"].clone();
    assert_eq!((row.overload_waited_s, row.overload_backoff), (3600, 10));
}

#[tokio::test]
async fn an_overload_wait_consumes_no_engine_death_resume_attempt() {
    // One resume attempt: two capacity waits leave it unspent, so the
    // ordinary death after them still resumes.
    let mut spec = create_spec("press on");
    spec.policies = death_policy(1);
    let rig = rig_with(
        &[
            overloaded_turn("es-mix"),
            overloaded_turn("es-mix"),
            lines(&[EXIT_FAILED.to_owned()]),
            lines(&[final_line("done"), EXIT_OK.to_owned()]),
        ],
        fast_rate_config(),
    );
    let sid = rig.manager.create_session(spec).await.unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(retrying(&events).len(), 2);
    let died: Vec<u32> = events
        .iter()
        .filter_map(|e| match e {
            Event::EngineDied(d) => Some(d.attempt),
            _ => None,
        })
        .collect();
    assert_eq!(died, vec![1]);
    assert_eq!(rig.engine.specs().len(), 4);
}

#[tokio::test]
async fn an_overload_death_at_the_turn_cap_finishes_the_agent_without_waiting() {
    let mut spec = create_spec("press on");
    spec.caps = caps(|c| c.max_turns_per_agent = Some(1));
    let rig = rig_with(&[overloaded_turn("es-capped")], fast_rate_config());
    let sid = rig.manager.create_session(spec).await.unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Failed).await;
    assert!(retrying(&events).is_empty(), "no wait past the cap");
    assert_eq!(
        finishes(&events),
        vec![(
            "a1".to_owned(),
            AgentStatus::CapExceeded,
            Some("turn cap exhausted".to_owned())
        )]
    );
    assert_eq!(rig.engine.specs().len(), 1);
    let row = rig.store.read_meta(&sid).unwrap().agents["a1"].clone();
    assert_eq!(
        (row.retry, row.overload_waited_s, row.overload_backoff),
        (None, 0, 0)
    );
}

/// Queues a binding-only run changing the root's model once its turn
/// has started.
async fn queue_model_change(rig: &Rig, sid: &str) {
    wait_until(&rig.store, sid, |e| {
        e.iter().any(|ev| matches!(ev, Event::TurnStarted(_)))
    })
    .await;
    rig.manager
        .run(
            sid,
            None,
            Vec::new(),
            Some("fake-2"),
            None,
            None,
            false,
            false,
        )
        .await
        .unwrap();
}

#[tokio::test]
async fn a_model_change_escapes_an_overload_wait_but_not_a_rate_limit_wait() {
    // Each first turn idles while a binding-only run queues a model
    // change behind it, then fails with a wait of real policy seconds.
    let slow_end = |session: &str, signal: String| {
        lines(&[
            session_line(session),
            sleep_line(300),
            signal,
            EXIT_FAILED.to_owned(),
        ])
    };
    let rig = rig(&[
        slow_end("es-ov", overload_line(CAPACITY)),
        lines(&[final_line("on fake-2"), EXIT_OK.to_owned()]),
        slow_end("es-rl", rate_limit_line(None, "usage limit reached")),
    ]);

    // The capacity wait is escaped at the turn end: the nudge runs at
    // once on the new model.
    let sid = rig
        .manager
        .create_session(create_spec("press on"))
        .await
        .unwrap();
    queue_model_change(&rig, &sid).await;
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(retrying(&events).len(), 1);
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert_eq!(specs[1].model, "fake-2");
    assert!(specs[1].prompt.contains("Continue the task"));
    assert_eq!(specs[1].engine_session.as_deref(), Some("es-ov"));

    // The rate-limit wait holds the queued model change behind it.
    let sid = rig
        .manager
        .create_session(create_spec("press on"))
        .await
        .unwrap();
    queue_model_change(&rig, &sid).await;
    let row = wait_root_row(&rig.store, &sid, |r| r.retry.is_some()).await;
    assert_eq!(row.retry.unwrap().kind, "rate_limit");
    tokio::time::sleep(Duration::from_millis(300)).await;
    let row = rig.store.read_meta(&sid).unwrap().agents["a1"].clone();
    assert_eq!(row.model, "fake-1", "the binding has not applied");
    assert_eq!(row.queue.len(), 1, "the binding entry stays queued");
    assert!(row.retry.is_some());
    assert_eq!(rig.engine.specs().len(), 3);
}

#[tokio::test]
async fn a_send_during_a_wait_queues_behind_the_nudge() {
    // Waits pass at 50 ms per policy second: 3 s for the 60 s
    // rate-limit step, 1.5 s for the 30 s capacity step.
    for signal in [
        rate_limit_line(None, "usage limit reached"),
        overload_line(CAPACITY),
    ] {
        let config = ManagerConfig {
            rate_limit_unit: Duration::from_millis(50),
            ..ManagerConfig::default()
        };
        let rig = rig_with(
            &[
                lines(&[session_line("es-q"), signal.clone(), EXIT_FAILED.to_owned()]),
                lines(&[final_line("nudged"), EXIT_OK.to_owned()]),
                lines(&[final_line("answered"), EXIT_OK.to_owned()]),
            ],
            config,
        );
        let sid = rig
            .manager
            .create_session(create_spec("press on"))
            .await
            .unwrap();
        wait_root_row(&rig.store, &sid, |r| r.retry.is_some()).await;

        rig.manager
            .send(&sid, None, "and this", None, None, None, true, false)
            .await
            .unwrap();
        assert_eq!(
            rig.engine.specs().len(),
            1,
            "the send waits behind the retry: {signal}"
        );
        wait_state(&rig.store, &sid, SessionState::Completed).await;
        let specs = rig.engine.specs();
        assert_eq!(specs.len(), 3);
        assert!(
            specs[1].prompt.contains("Continue the task"),
            "the nudge runs first: {}",
            specs[1].prompt
        );
        assert_eq!(specs[2].prompt, "and this");
    }
}

#[tokio::test]
async fn a_model_binding_send_escapes_an_overload_wait_at_once() {
    // The 30 s wait runs in real policy seconds; the bound send starts
    // its turn on the new model without waiting it out.
    let rig = rig(&[
        overloaded_turn("es-esc"),
        lines(&[final_line("on fake-2"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("press on"))
        .await
        .unwrap();
    wait_root_row(&rig.store, &sid, |r| r.retry.is_some()).await;

    rig.manager
        .send(
            &sid,
            None,
            "switch models",
            Some("fake-2"),
            None,
            None,
            true,
            false,
        )
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    assert_eq!(specs[1].model, "fake-2");
    assert_eq!(specs[1].prompt, "switch models");
}

#[tokio::test]
async fn a_child_notice_during_a_wait_queues_behind_the_nudge() {
    // Waits pass at 50 ms per policy second: the root's 30 s capacity
    // step lasts 1.5 s, and the child finishes inside it.
    let config = ManagerConfig {
        rate_limit_unit: Duration::from_millis(50),
        ..ManagerConfig::default()
    };
    let rig = rig_with(
        &[
            lines(&[
                session_line("es-root"),
                sleep_line(200),
                overload_line(CAPACITY),
                EXIT_FAILED.to_owned(),
            ]),
            lines(&[sleep_line(800), final_line("side done"), EXIT_OK.to_owned()]),
            lines(&[final_line("nudged"), EXIT_OK.to_owned()]),
            lines(&[final_line("handled"), EXIT_OK.to_owned()]),
        ],
        config,
    );
    let sid = rig
        .manager
        .create_session(create_spec("orchestrate"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.manager
        .spawn_agent(&sid, "a1", spawn_spec("side work"))
        .await
        .unwrap();

    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 4);
    assert!(
        specs[2].prompt.contains("Continue the task"),
        "the nudge runs before the notice: {}",
        specs[2].prompt
    );
    assert!(
        specs[3].prompt.contains("Agent a2"),
        "the notice runs after the nudge: {}",
        specs[3].prompt
    );
}

#[tokio::test]
async fn a_turn_flagged_both_rate_limited_and_overloaded_takes_the_rate_limit_path() {
    let rig = rig(&[lines(&[
        session_line("es-both"),
        rate_limit_line(None, "usage limit reached"),
        overload_line(CAPACITY),
        EXIT_FAILED.to_owned(),
    ])]);
    let sid = rig
        .manager
        .create_session(create_spec("press on"))
        .await
        .unwrap();

    let row = wait_root_row(&rig.store, &sid, |r| r.retry.is_some()).await;
    assert_eq!(row.retry.unwrap().kind, "rate_limit");
    assert_eq!((row.overload_waited_s, row.overload_backoff), (0, 0));
    let events = decode(&rig.store.events_after(&sid, 0).unwrap());
    assert_eq!(limits(&events).len(), 1);
    assert!(retrying(&events).is_empty());
}

#[tokio::test]
async fn the_create_prompt_is_persisted_as_agent_input_before_the_first_turn() {
    let rig = rig(&[lines(&[
        text_line("done"),
        final_line("done"),
        EXIT_OK.to_owned(),
    ])]);
    let sid = rig
        .manager
        .create_session(create_spec("count the machines"))
        .await
        .unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(
        inputs(&events),
        vec![("a1".to_owned(), "count the machines".to_owned())]
    );

    // The input lands ahead of the first turn's output.
    let input_at = events
        .iter()
        .position(|e| matches!(e, Event::AgentInput(_)))
        .expect("an agent.input event");
    let text_at = events
        .iter()
        .position(|e| matches!(e, Event::AgentText(_)))
        .expect("an agent.text event");
    assert!(input_at < text_at, "the input did not precede the output");

    // It survives a fresh replay from the persisted log.
    let replay = decode(&rig.store.events_after(&sid, 0).unwrap());
    assert_eq!(
        inputs(&replay),
        vec![("a1".to_owned(), "count the machines".to_owned())]
    );
}

#[tokio::test]
async fn a_send_is_persisted_as_agent_input_for_its_target_agent() {
    let rig = rig(&[
        lines(&[final_line("first"), EXIT_OK.to_owned()]),
        lines(&[final_line("second"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("open"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    rig.manager
        .send(&sid, None, "one more thing", None, None, None, true, false)
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(
        inputs(&events),
        vec![
            ("a1".to_owned(), "open".to_owned()),
            ("a1".to_owned(), "one more thing".to_owned()),
        ]
    );
}

#[tokio::test]
async fn an_injected_notice_is_persisted_as_agent_input_at_queue_time() {
    let rig = rig(&[
        // Root turn 1: outlives the child, closing with its usage total.
        lines(&[
            sleep_line(2000),
            usage_line(0.01),
            final_line("phase one"),
            EXIT_OK.to_owned(),
        ]),
        // Child: completes while root turn 1 still runs.
        lines(&[
            sleep_line(600),
            final_line("child done"),
            EXIT_OK.to_owned(),
        ]),
        // Root turn 2: consumes the injected terminal notice.
        lines(&[final_line("all done"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("orchestrate"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.manager
        .spawn_agent(&sid, "a1", spawn_spec("help out"))
        .await
        .unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    let notice = "[ctx] Agent a2 completed: child done";
    assert_eq!(
        inputs(&events),
        vec![
            ("a1".to_owned(), "orchestrate".to_owned()),
            ("a2".to_owned(), "help out".to_owned()),
            ("a1".to_owned(), notice.to_owned()),
        ],
        "the injected notice is input like any send"
    );

    // Queue time: the input lands with the child's finish, while root
    // turn 1 is still mid-flight - before that turn's own end, not just
    // before the turn that consumes it.
    let finish_at = events
        .iter()
        .position(|e| matches!(e, Event::AgentFinished(f) if f.agent_id == "a2"))
        .unwrap();
    let input_at = events
        .iter()
        .position(|e| matches!(e, Event::AgentInput(i) if i.text == notice))
        .unwrap();
    let running_turn_end = events
        .iter()
        .position(|e| matches!(e, Event::Usage(u) if u.agent_id == "a1"))
        .unwrap();
    let consuming_turn = events
        .iter()
        .rposition(|e| matches!(e, Event::TurnStarted(t) if t.agent_id == "a1"))
        .unwrap();
    assert!(
        finish_at < input_at,
        "the notice queues at the child's finish"
    );
    assert!(
        input_at < running_turn_end,
        "the input is recorded inside the still-running root turn, not at drain"
    );
    assert!(
        input_at < consuming_turn,
        "the input precedes the turn that consumes it"
    );
    assert_eq!(rig.engine.specs()[2].prompt, notice);
}

#[tokio::test]
async fn a_continuation_nudge_is_not_emitted_as_agent_input() {
    // The first turn's stream ends mid-turn (EOF, exit 0, no turn end),
    // so the default engine-death policy resumes it with a continuation
    // nudge; the second turn completes.
    let rig = rig(&[
        lines(&[session_line("es-1")]),
        lines(&[final_line("recovered"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("fragile"))
        .await
        .unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    // Two turns ran, but only the create prompt is external input; the
    // synthetic nudge is not.
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2, "the turn was not resumed");
    assert!(
        specs[1].prompt.starts_with("[ctx] "),
        "the nudge prompt carries the harness prefix: {}",
        specs[1].prompt
    );
    assert_eq!(
        inputs(&events),
        vec![("a1".to_owned(), "fragile".to_owned())]
    );
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "one choreography drives the ask, notify, and multi-wait assertions"
)]
async fn a_form_notify_and_multi_wait_turn_persists_the_golden_stream() {
    let rig = rig(&[
        // Root: idles past the whole helper choreography, then ends
        // quietly.
        lines(&[
            sleep_line(4000),
            final_line("root done"),
            EXIT_OK.to_owned(),
        ]),
        lines(&[
            sleep_line(400),
            final_line("errand one done"),
            EXIT_OK.to_owned(),
        ]),
        lines(&[
            sleep_line(400),
            final_line("errand two done"),
            EXIT_OK.to_owned(),
        ]),
    ]);
    let (sid, socket, token) = rig.start(create_spec("orchestrate")).await;

    let form = json!([
        {
            "id": "scope",
            "prompt": "Which machines?",
            "options": [{"label": "all"}, {"label": "linux-only"}],
            "multi": true,
            "allow_other": true,
            "notes": true,
        },
        {"id": "reason", "prompt": "Ticket ref?", "freeform": true},
    ]);
    let ask = tokio::spawn(call(
        socket.clone(),
        request("ask", &token, json!({"questions": form})),
    ));
    let events = wait_until(&rig.store, &sid, |events| {
        events.iter().any(|e| matches!(e, Event::QuestionAsked(_)))
    })
    .await;
    let question_id = events
        .iter()
        .find_map(|e| match e {
            Event::QuestionAsked(q) => Some(q.question_id.clone()),
            _ => None,
        })
        .unwrap();
    rig.harness
        .answer_question(
            &question_id,
            json!({
                "scope": {"selected": ["all"], "notes": "skip db-3"},
                "reason": {"text": "OPS-441"},
            }),
        )
        .await
        .unwrap();
    let response = ask.await.unwrap();
    assert!(response["ok"].as_bool().unwrap(), "got {response}");

    let response = call(
        socket.clone(),
        request(
            "notify",
            &token,
            json!({"message": "3 of 5 patched", "id": "patch-progress"}),
        ),
    )
    .await;
    assert!(response["ok"].as_bool().unwrap(), "got {response}");

    rig.manager
        .spawn_agent(&sid, "a1", spawn_spec("first errand"))
        .await
        .unwrap();
    rig.manager
        .spawn_agent(&sid, "a1", spawn_spec("second errand"))
        .await
        .unwrap();
    let notice_two = "Agent a2 completed: errand one done";
    let notice_three = "Agent a3 completed: errand two done";
    let response = call(
        socket,
        request("wait", &token, json!({"ids": ["a2", "a3"], "mode": "all"})),
    )
    .await;
    assert!(response["ok"].as_bool().unwrap(), "got {response}");
    assert_eq!(
        response["data"],
        json!({"results": {
            "a2": {"notice": notice_two},
            "a3": {"notice": notice_three},
        }})
    );

    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let frames = rig.store.events_after(&sid, 0).unwrap();
    let type_at = |wanted: &str| -> Vec<usize> {
        frames
            .iter()
            .enumerate()
            .filter(|(_, f)| f.r#type == wanted)
            .map(|(at, _)| at)
            .collect()
    };

    // The ask persisted the validated form unflattened: the questions
    // array beside the ids, with no flat prompt or options keys.
    let asked_at = type_at("question.asked");
    assert_eq!(asked_at.len(), 1);
    assert_eq!(
        frames[asked_at[0]].data,
        json!({
            "question_id": question_id,
            "agent_id": "a1",
            "questions": form,
        })
    );

    // The notify event carries the agent-chosen id verbatim.
    let notify_at = type_at("notify");
    assert_eq!(notify_at.len(), 1);
    assert_eq!(
        frames[notify_at[0]].data,
        json!({
            "agent_id": "a1",
            "level": "info",
            "message": "3 of 5 patched",
            "id": "patch-progress",
        })
    );

    // The multi-wait rode one helper-op bracket: the started args carry
    // the ids array plus the mode the caller sent, and the finished
    // result is the delivered payload.
    let started_at = type_at("tool.started");
    assert_eq!(started_at.len(), 1);
    let started = &frames[started_at[0]].data;
    assert_eq!(started["agent_id"], "a1");
    assert_eq!(started["tool"], "wait");
    assert_eq!(started["args"], json!({"ids": ["a2", "a3"], "mode": "all"}));
    let finished_at = type_at("tool.finished");
    assert_eq!(finished_at.len(), 1);
    let finished = &frames[finished_at[0]].data;
    assert_eq!(finished["call_id"], started["call_id"]);
    assert_eq!(finished["ok"], true);
    assert_eq!(
        finished["result"],
        json!({"results": {
            "a2": {"notice": notice_two},
            "a3": {"notice": notice_three},
        }})
    );

    // The stream orders the turn's helper story: the ask, the notify,
    // then the wait bracket around the delivered notices.
    assert!(asked_at[0] < notify_at[0]);
    assert!(notify_at[0] < started_at[0]);
    assert!(started_at[0] < finished_at[0]);

    // Exactly once per child: the notice queues at its finish, inside the
    // wait bracket, and the delivery consumed the queued copy, so no
    // turn re-injects it at the boundary.
    let events = decode(&frames);
    for (child, notice) in [("a2", notice_two), ("a3", notice_three)] {
        let finish_at = events
            .iter()
            .position(|e| matches!(e, Event::AgentFinished(f) if f.agent_id == child))
            .unwrap();
        let queued: Vec<usize> = events
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                matches!(e, Event::AgentInput(i) if i.agent_id == "a1" && i.text == format!("[ctx] {notice}"))
            })
            .map(|(at, _)| at)
            .collect();
        assert_eq!(queued.len(), 1, "one queued copy of {notice:?}");
        assert!(finish_at < queued[0]);
        assert!(queued[0] < finished_at[0]);
    }
    let mut starts = turn_starts(&events);
    starts.sort();
    assert_eq!(
        starts,
        vec!["a1".to_owned(), "a2".to_owned(), "a3".to_owned()],
        "one turn per agent; no delivery turn follows the consumed notices"
    );
    assert_eq!(rig.engine.specs().len(), 3);
}

#[tokio::test]
async fn create_with_an_unknown_kit_fails_not_found() {
    let rig = rig(&[]);
    let mut spec = create_spec("kitted");
    spec.kit = Some("ghost".to_owned());

    let err = rig.manager.create_session(spec).await.unwrap_err();
    assert!(
        matches!(&err, SessionError::KitNotFound { name } if name == "ghost"),
        "got {err:?}"
    );
    assert!(
        rig.store.list_sessions().unwrap().sessions.is_empty(),
        "no session record survives the failed create"
    );
}

#[tokio::test]
async fn create_with_a_broken_kit_manifest_fails_with_the_kit_error() {
    let rig = rig(&[]);
    write_kit(
        rig.state_dir(),
        "tools",
        "[[mcp]]\nname = \"c7\"\ntransport = \"stdio\"\n",
    );
    let mut spec = create_spec("kitted");
    spec.kit = Some("tools".to_owned());

    let err = rig.manager.create_session(spec).await.unwrap_err();
    assert!(
        matches!(&err, SessionError::InvalidKit { name, .. } if name == "tools"),
        "got {err:?}"
    );
}

#[tokio::test]
async fn a_created_session_records_the_resolved_kit_in_its_meta() {
    let rig = rig(&[lines(&[final_line("done"), EXIT_OK.to_owned()])]);
    write_kit(
        rig.state_dir(),
        "tools",
        "[kit]\nprologue = \"KIT RULES\"\n\n[env]\nAPP_KIT = \"k\"\n",
    );
    let mut spec = create_spec("kitted");
    spec.kit = Some("tools".to_owned());

    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let meta = rig.store.read_meta(&sid).unwrap();
    assert_eq!(meta.config.kit.as_deref(), Some("tools"));
    let kit = meta.kit.expect("the resolved kit rides the meta");
    assert_eq!(kit.name, "tools");
    assert_eq!(kit.manifest.kit.prologue.as_deref(), Some("KIT RULES"));
    assert_eq!(kit.manifest.env["APP_KIT"], "k");
}

#[tokio::test]
async fn a_kit_session_persists_the_redacted_surface_before_the_root_start() {
    let rig = rig(&[lines(&[final_line("done"), EXIT_OK.to_owned()])]);
    write_kit(
        rig.state_dir(),
        "tools",
        "[env]\nAPP_KEY = \"env-secret\"\n\n[[mcp]]\nname = \"exa\"\ntransport = \"http\"\n\
         url = \"https://mcp.exa.ai/mcp?token=sekret\"\nheaders = { Authorization = \"Bearer x\" }\n\
         egress = [\"mcp.exa.ai\"]\n",
    );
    let mut spec = create_spec("kitted");
    spec.kit = Some("tools".to_owned());

    let sid = rig.manager.create_session(spec).await.unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;

    let kit_at: Vec<usize> = events
        .iter()
        .enumerate()
        .filter(|(_, e)| matches!(e, Event::SessionKit(_)))
        .map(|(at, _)| at)
        .collect();
    assert_eq!(kit_at.len(), 1, "one session.kit per session");
    let root_at = events
        .iter()
        .position(|e| matches!(e, Event::AgentStarted(a) if a.agent_id == "a1"))
        .unwrap();
    assert!(kit_at[0] < root_at, "session.kit precedes the root start");
    let Event::SessionKit(kit) = &events[kit_at[0]] else {
        unreachable!();
    };
    assert_eq!(kit.name, "tools");
    assert_eq!(kit.kit.env_keys, ["APP_KEY"]);
    let server = &kit.kit.mcp[0];
    assert_eq!(server.name, "exa");
    assert_eq!(server.url.as_deref(), Some("https://mcp.exa.ai/mcp"));
    assert_eq!(server.header_keys, ["Authorization"]);
    assert_eq!(server.egress, ["mcp.exa.ai"]);
    let raw = serde_json::to_string(&decode_frames(&rig, &sid)).unwrap();
    assert!(
        !raw.contains("env-secret") && !raw.contains("sekret") && !raw.contains("Bearer x"),
        "no manifest value rides the log"
    );
}

/// The session's persisted frames, raw, for value-leak scans.
fn decode_frames(rig: &Rig, sid: &str) -> Vec<serde_json::Value> {
    rig.store
        .events_after(sid, 0)
        .unwrap()
        .into_iter()
        .map(|frame| serde_json::to_value(frame).unwrap())
        .collect()
}

#[tokio::test]
async fn a_kitless_session_emits_no_session_kit() {
    let rig = rig(&[lines(&[final_line("done"), EXIT_OK.to_owned()])]);
    let sid = rig
        .manager
        .create_session(create_spec("plain"))
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert!(!events.iter().any(|e| matches!(e, Event::SessionKit(_))));
}

#[tokio::test]
async fn agent_started_carries_the_pinned_effort_for_root_and_spawn() {
    let rig = rig(&[
        lines(&[sleep_line(600), final_line("root done"), EXIT_OK.to_owned()]),
        lines(&[final_line("child done"), EXIT_OK.to_owned()]),
    ]);
    let mut spec = create_spec("orchestrate");
    spec.effort = Some("high".to_owned());
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    let mut child = spawn_spec("help out");
    child.effort = Some("low".to_owned());
    rig.manager.spawn_agent(&sid, "a1", child).await.unwrap();

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    let efforts: Vec<(String, Option<String>)> = events
        .iter()
        .filter_map(|e| match e {
            Event::AgentStarted(a) => Some((a.agent_id.clone(), a.effort.clone())),
            _ => None,
        })
        .collect();
    assert_eq!(
        efforts,
        vec![
            ("a1".to_owned(), Some("high".to_owned())),
            ("a2".to_owned(), Some("low".to_owned())),
        ]
    );
}

#[tokio::test]
async fn turn_files_are_on_disk_complete_before_each_exec() {
    let engine = ScriptEngine::new(&[
        lines(&[final_line("first done"), EXIT_OK.to_owned()]),
        lines(&[final_line("second done"), EXIT_OK.to_owned()]),
    ])
    .with_turn_files();
    let rig = common_fake::rig_with(engine, ManagerConfig::default(), HarnessConfig::default());
    let sid = rig
        .manager
        .create_session(create_spec("first prompt"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let path = rig
        .store
        .engine_state_dir(&sid, "fake")
        .unwrap()
        .join("prompt-a1.txt");
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "first prompt");

    // The probe snapshots the file as the process spawns: the new
    // turn's prompt there proves the write lands before the exec
    // starts, and that each exec overwrites the previous turn's file.
    rig.runner.probe_file_at_spawn(path.clone());
    rig.manager
        .send(&sid, None, "second prompt", None, None, None, true, false)
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .filter(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Completed))
            .count()
            == 2
    })
    .await;
    assert_eq!(rig.runner.probed(), vec![Some("second prompt".to_owned())]);
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "second prompt");
}

#[tokio::test]
async fn a_turn_file_write_failure_settles_not_run_and_never_spawns() {
    use std::os::unix::fs::PermissionsExt as _;

    let engine = ScriptEngine::new(&[lines(&[final_line("first done"), EXIT_OK.to_owned()])])
        .with_turn_files();
    let mut spec = create_spec("first prompt");
    spec.policies = death_policy(0);
    let rig = common_fake::rig_with(engine, ManagerConfig::default(), HarnessConfig::default());
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let spawned = rig.runner.specs().len();

    let dir = rig.store.engine_state_dir(&sid, "fake").unwrap();
    std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o555)).unwrap();
    rig.manager
        .send(&sid, None, "second prompt", None, None, None, true, false)
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Failed).await;
    std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();

    let died: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            Event::EngineDied(d) => Some(d.detail.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(died.len(), 1, "the failed write rides the death path");
    assert!(
        died[0].contains("cannot write"),
        "the write error is the detail: {died:?}"
    );
    assert_eq!(
        rig.runner.specs().len(),
        spawned,
        "the process never spawns on a failed turn-file write"
    );
    assert_eq!(
        std::fs::read_to_string(dir.join("prompt-a1.txt")).unwrap(),
        "first prompt",
        "the stale file is never handed to an exec"
    );
}

/// The script line surfacing one engine-asked question.
fn ask_line(id: &str, prompt: &str, options: &[&str]) -> String {
    json!({"ask": {"id": id, "prompt": prompt, "options": options}}).to_string()
}

#[tokio::test]
async fn an_engine_asked_question_routes_its_answer_into_the_running_turn() {
    let rig = common_fake::rig(&[lines(&[
        ask_line("nq-1", "Pick a color", &["Blue", "Red"]),
        sleep_line(4_000),
        final_line("done"),
        EXIT_OK.to_owned(),
    ])]);
    let sid = rig.manager.create_session(create_spec("go")).await.unwrap();

    // The engine's ask lands on the ctx question surface: the form
    // registers and question.asked carries it, stamped with the asking
    // agent.
    let events = wait_until(&rig.store, &sid, |events| {
        events.iter().any(|e| matches!(e, Event::QuestionAsked(_)))
    })
    .await;
    let asked = events
        .iter()
        .find_map(|e| match e {
            Event::QuestionAsked(q) => Some(q),
            _ => None,
        })
        .unwrap();
    assert_eq!(asked.question_id, "nq-1");
    assert_eq!(asked.agent_id, "a1");
    assert_eq!(asked.questions[0].prompt, "Pick a color");
    assert!(!asked.r#async);

    // The operator's answer validates against the stored form and
    // rides back into the running turn's parser.
    let resolution = rig
        .harness
        .answer_question("nq-1", json!({"Pick a color": {"selected": ["Blue"]}}))
        .await
        .unwrap();
    assert_eq!(resolution, PendingResolution::Blocking);
    let deadline = Instant::now() + Duration::from_secs(5);
    while rig.engine.question_resolutions().is_empty() {
        assert!(
            Instant::now() < deadline,
            "the answer never reached the parser"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let delivered = rig.engine.question_resolutions();
    assert!(
        delivered[0].starts_with("nq-1=") && delivered[0].contains("\"Blue\""),
        "got {delivered:?}"
    );
    assert!(
        delivered[0].contains("\"source\":\"operator\""),
        "the delivered object is source-stamped: {delivered:?}"
    );

    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, Event::QuestionExpired(_))),
        "an answered question never expires"
    );
}

#[tokio::test]
async fn an_engine_question_still_open_at_the_turn_end_expires_and_late_answers_read_stale() {
    let rig = common_fake::rig(&[lines(&[
        ask_line("nq-2", "Pick a color", &[]),
        final_line("done"),
        EXIT_OK.to_owned(),
    ])]);
    let sid = rig.manager.create_session(create_spec("go")).await.unwrap();

    // The turn ends with the ask outstanding: no answer can reach the
    // engine any more, so the wait expires instead of parking the
    // session forever.
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::QuestionExpired(q) if q.question_id == "nq-2")),
        "the turn's end expires the open question: {events:#?}"
    );
    let err = rig
        .harness
        .answer_question("nq-2", json!("blue"))
        .await
        .unwrap_err();
    assert!(matches!(err, AnswerError::Stale { .. }), "got {err:?}");
    assert!(
        rig.engine.question_resolutions().is_empty(),
        "nothing delivers into a finished turn"
    );
}

#[tokio::test]
async fn a_question_ttl_expiry_resolves_the_engine_ask_mid_turn() {
    let mut spec = create_spec("go");
    spec.policies = Some(Policies {
        question: Some(QuestionPolicy {
            block_s: 120,
            ttl_s: Some(1),
        }),
        ..Policies::default()
    });
    let rig = common_fake::rig(&[lines(&[
        ask_line("nq-3", "Pick a color", &["Blue"]),
        sleep_line(6_000),
        final_line("done"),
        EXIT_OK.to_owned(),
    ])]);
    let sid = rig.manager.create_session(spec).await.unwrap();

    // ctx owns the deadline: the ttl lapses mid-turn, the expiry lands
    // in the event log, and the parser resolves the engine's request
    // as declined so the turn runs on.
    let events = wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .any(|e| matches!(e, Event::QuestionExpired(q) if q.question_id == "nq-3"))
    })
    .await;
    assert!(
        events.iter().any(|e| matches!(e, Event::QuestionAsked(_))),
        "the expiry follows the ask"
    );
    let deadline = Instant::now() + Duration::from_secs(5);
    while rig.engine.question_resolutions().is_empty() {
        assert!(
            Instant::now() < deadline,
            "the expiry never reached the parser"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(rig.engine.question_resolutions(), ["nq-3:expired"]);
    let err = rig
        .harness
        .answer_question("nq-3", json!({"Pick a color": {"selected": ["Blue"]}}))
        .await
        .unwrap_err();
    assert!(matches!(err, AnswerError::Stale { .. }), "got {err:?}");
    wait_state(&rig.store, &sid, SessionState::Completed).await;
}

#[tokio::test]
async fn an_answer_racing_the_question_deadline_still_reaches_the_engine() {
    // The narrow interleave: the waiter's ttl wins its select and it
    // exits after sending the deadline message; the operator's answer
    // claims the watch before the session task processes it. The lost
    // expiry claim must deliver the settled answer itself - the waiter
    // that would have carried it is gone. The gated store parks the
    // session task inside the marked text append, so the deadline
    // message queues behind the park while the answer claims.
    let mut spec = create_spec("go");
    spec.policies = Some(Policies {
        question: Some(QuestionPolicy {
            block_s: 120,
            ttl_s: Some(1),
        }),
        ..Policies::default()
    });
    let rig = common_fake::rig_gated(
        &[lines(&[
            ask_line("nq-4", "Pick a color", &["Blue"]),
            text_line("gate"),
            sleep_line(8_000),
            final_line("done"),
            EXIT_OK.to_owned(),
        ])],
        "gate",
    );
    let sid = rig.manager.create_session(spec).await.unwrap();

    // The question registers before the park: the ask and the marked
    // text ride the same message channel in order.
    let deadline = Instant::now() + Duration::from_secs(5);
    while !rig.gate.parked() {
        assert!(Instant::now() < deadline, "the marked append never parked");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    // The ttl lapses against the parked consumer: the waiter sends the
    // deadline message and exits.
    tokio::time::sleep(Duration::from_secs(2)).await;
    // The answer claims the watch now; its manager half queues behind
    // the park, so the call runs as its own task.
    let harness = Arc::clone(&rig.harness);
    let answer = tokio::spawn(async move {
        harness
            .answer_question("nq-4", json!({"Pick a color": {"selected": ["Blue"]}}))
            .await
    });
    // The claim is synchronous and precedes the blocked manager call:
    // once a probe reads stale, the answer owns the watch.
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let probe = rig.harness.answer_question("nq-4", json!(42)).await;
        if matches!(probe, Err(AnswerError::Stale { .. })) {
            break;
        }
        assert!(Instant::now() < deadline, "the answer never claimed");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    rig.gate.release();

    // The answerer is told the answer landed while the wait blocked.
    let resolution = answer.await.unwrap().unwrap();
    assert_eq!(resolution, PendingResolution::Blocking);
    // The deadline message, processed after the claim, delivers the
    // settled answer into the running turn.
    let deadline = Instant::now() + Duration::from_secs(5);
    while rig.engine.question_resolutions().is_empty() {
        assert!(
            Instant::now() < deadline,
            "the raced answer never reached the parser"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let delivered = rig.engine.question_resolutions();
    assert!(
        delivered[0].starts_with("nq-4=") && delivered[0].contains("\"Blue\""),
        "got {delivered:?}"
    );
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, Event::QuestionExpired(_))),
        "the answered question never expires"
    );
}

#[tokio::test]
async fn a_colliding_engine_question_id_never_clobbers_the_open_watch() {
    let script = |prompt: &str| {
        lines(&[
            ask_line("nq-dup", prompt, &["Blue"]),
            sleep_line(4_000),
            final_line("done"),
            EXIT_OK.to_owned(),
        ])
    };
    let rig = common_fake::rig(&[script("Pick a color"), script("Pick a shape")]);
    let first = rig.manager.create_session(create_spec("go")).await.unwrap();
    wait_until(&rig.store, &first, |events| {
        events.iter().any(|e| matches!(e, Event::QuestionAsked(_)))
    })
    .await;

    // The second session reuses the id: its registration refuses
    // instead of clobbering the open watch, and its parser resolves
    // the ask as expired.
    let second = rig.manager.create_session(create_spec("go")).await.unwrap();
    wait_until(&rig.store, &second, |events| {
        events
            .iter()
            .any(|e| matches!(e, Event::Log(l) if l.message.contains("not registered")))
    })
    .await;
    let deadline = Instant::now() + Duration::from_secs(5);
    while !rig
        .engine
        .question_resolutions()
        .contains(&"nq-dup:expired".to_owned())
    {
        assert!(
            Instant::now() < deadline,
            "the refused ask never resolved as expired"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    // The first session's watch is intact: the answer still routes
    // into its running turn.
    let resolution = rig
        .harness
        .answer_question("nq-dup", json!({"Pick a color": {"selected": ["Blue"]}}))
        .await
        .unwrap();
    assert_eq!(resolution, PendingResolution::Blocking);
    let deadline = Instant::now() + Duration::from_secs(5);
    while !rig
        .engine
        .question_resolutions()
        .iter()
        .any(|r| r.starts_with("nq-dup=") && r.contains("\"Blue\""))
    {
        assert!(
            Instant::now() < deadline,
            "the answer never reached the first session's parser"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    wait_state(&rig.store, &first, SessionState::Completed).await;
    wait_state(&rig.store, &second, SessionState::Completed).await;
}

/// The script line surfacing one async engine-asked question.
fn async_ask_line(id: &str, prompt: &str) -> String {
    json!({"ask": {"id": id, "prompt": prompt, "options": ["Blue", "Red"], "async": true}})
        .to_string()
}

/// The `[ctx]`-prefixed answer an async question's asking agent receives
/// for a `Blue` selection on a `Pick a color` form.
fn async_answer(id: &str) -> String {
    format!(r#"[ctx] Answer to question {id} ("Pick a color"): Blue"#)
}

fn answer_inputs(events: &[Event]) -> Vec<&str> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::AgentInput(i) if i.text.starts_with("[ctx] Answer") => Some(i.text.as_str()),
            _ => None,
        })
        .collect()
}

fn completions(events: &[Event]) -> usize {
    states_only(events)
        .into_iter()
        .filter(|s| *s == SessionState::Completed)
        .count()
}

async fn answer_blue(rig: &Rig, id: &str) -> Result<PendingResolution, AnswerError> {
    rig.harness
        .answer_question(id, json!({"Pick a color": {"selected": ["Blue"]}}))
        .await
}

#[tokio::test]
async fn an_async_question_outlives_the_session_completion_and_its_answer_revives_the_root() {
    let rig = common_fake::rig(&[
        lines(&[
            async_ask_line("nq-a1", "Pick a color"),
            final_line("done"),
            EXIT_OK.to_owned(),
        ]),
        lines(&[final_line("noted"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig.manager.create_session(create_spec("go")).await.unwrap();

    // The question holds nothing open: the quiet root turn completes the
    // session with its result, and the question stays open.
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    let asked = events
        .iter()
        .find_map(|e| match e {
            Event::QuestionAsked(q) => Some(q),
            _ => None,
        })
        .unwrap();
    assert!(asked.r#async);
    assert_eq!(states_only(&events).last(), Some(&SessionState::Completed));
    assert!(
        !states_only(&events)
            .iter()
            .any(|s| matches!(s, SessionState::WaitingInput | SessionState::Suspended)),
        "{events:#?}"
    );
    assert_eq!(results(&events), vec![("done".to_owned(), None)]);

    // The answer is the root's next input: it revives the root and
    // reopens the session.
    assert_eq!(
        answer_blue(&rig, "nq-a1").await.unwrap(),
        PendingResolution::Injected
    );
    let events = wait_until(&rig.store, &sid, |events| completions(events) == 2).await;
    assert_eq!(answer_inputs(&events), [async_answer("nq-a1")]);
    assert!(!events.iter().any(|e| matches!(e, Event::AgentSteered(_))));
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, Event::QuestionExpired(_)))
    );
    assert_eq!(rig.engine.specs()[1].prompt, async_answer("nq-a1"));
    assert!(
        rig.engine.question_resolutions().is_empty(),
        "the parser never resolves an async question"
    );
}

/// An engine whose turns take injected input mid-turn.
fn injecting(scripts: &[String]) -> Arc<ScriptEngine> {
    ScriptEngine::new(scripts).with_steer_advert(SteerAdvert {
        main: Some(SteerClass::Injected),
        native: None,
    })
}

#[tokio::test]
async fn an_async_answer_steers_into_a_running_turn_that_takes_injected_input() {
    let engine = injecting(&[lines(&[
        async_ask_line("nq-a2", "Pick a color"),
        sleep_line(3000),
        final_line("done"),
        EXIT_OK.to_owned(),
    ])]);
    let rig = common_fake::rig_with(engine, ManagerConfig::default(), HarnessConfig::default());
    let sid = rig.manager.create_session(create_spec("go")).await.unwrap();
    wait_until(&rig.store, &sid, |events| {
        events.iter().any(|e| matches!(e, Event::QuestionAsked(_)))
    })
    .await;

    assert_eq!(
        answer_blue(&rig, "nq-a2").await.unwrap(),
        PendingResolution::Injected
    );
    let deadline = Instant::now() + Duration::from_secs(5);
    while rig.engine.steered_texts().is_empty() {
        assert!(
            Instant::now() < deadline,
            "the answer never reached the turn"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(rig.engine.steered_texts(), [async_answer("nq-a2")]);
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(answer_inputs(&events), [async_answer("nq-a2")]);
    assert!(
        events.iter().any(|e| matches!(e, Event::AgentInput(i)
            if i.text == async_answer("nq-a2") && i.injected)),
        "the input records its injection: {events:#?}"
    );
    assert!(!events.iter().any(|e| matches!(e, Event::AgentSteered(_))));
    assert_eq!(
        rig.engine.specs().len(),
        1,
        "the answer rode the running turn"
    );
}

#[tokio::test]
async fn a_refused_async_answer_steer_requeues_for_the_next_turn() {
    let engine = injecting(&[
        lines(&[
            async_ask_line("nq-a3", "Pick a color"),
            sleep_line(1500),
            EXIT_OK.to_owned(),
        ]),
        lines(&[final_line("done"), EXIT_OK.to_owned()]),
    ])
    .refusing_steer();
    let rig = common_fake::rig_with(engine, ManagerConfig::default(), HarnessConfig::default());
    let sid = rig.manager.create_session(create_spec("go")).await.unwrap();
    wait_until(&rig.store, &sid, |events| {
        events.iter().any(|e| matches!(e, Event::QuestionAsked(_)))
    })
    .await;

    answer_blue(&rig, "nq-a3").await.unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(rig.engine.specs()[1].prompt, async_answer("nq-a3"));
    assert_eq!(
        answer_inputs(&events),
        [async_answer("nq-a3")],
        "the requeue records no second input"
    );
}

#[tokio::test]
async fn an_async_question_ttl_expiry_emits_the_expiry_and_injects_nothing() {
    let mut spec = create_spec("go");
    spec.policies = Some(Policies {
        question: Some(QuestionPolicy {
            block_s: 120,
            ttl_s: Some(1),
        }),
        ..Policies::default()
    });
    let rig = common_fake::rig(&[lines(&[
        async_ask_line("nq-a4", "Pick a color"),
        final_line("done"),
        EXIT_OK.to_owned(),
    ])]);
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .any(|e| matches!(e, Event::QuestionExpired(q) if q.question_id == "nq-a4"))
    })
    .await;

    tokio::time::sleep(Duration::from_millis(200)).await;
    let events = decode(&rig.store.events_after(&sid, 0).unwrap());
    assert_eq!(states_only(&events).last(), Some(&SessionState::Completed));
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, Event::AgentInput(i) if i.text.starts_with("[ctx]"))),
        "no expiry notice: {events:#?}"
    );
    assert_eq!(rig.engine.specs().len(), 1);
    let err = answer_blue(&rig, "nq-a4").await.unwrap_err();
    assert!(matches!(err, AnswerError::Stale { .. }), "got {err:?}");
}

#[tokio::test]
async fn an_async_answer_sent_as_the_turn_ends_is_requeued() {
    // The turn's stream ends while its process lingers in the exit
    // grace, so the answer lands on the control channel of a turn that
    // no longer reads it.
    let engine = injecting(&[
        lines(&[
            async_ask_line("nq-a5", "Pick a color"),
            final_line("done"),
            EXIT_OK.to_owned(),
            "#hang".to_owned(),
        ]),
        lines(&[final_line("noted"), EXIT_OK.to_owned()]),
    ]);
    let rig = common_fake::rig_with(engine, ManagerConfig::default(), HarnessConfig::default());
    let sid = rig.manager.create_session(create_spec("go")).await.unwrap();
    wait_until(&rig.store, &sid, |events| {
        events.iter().any(|e| matches!(e, Event::QuestionAsked(_)))
    })
    .await;
    tokio::time::sleep(Duration::from_millis(500)).await;

    answer_blue(&rig, "nq-a5").await.unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert!(rig.engine.steered_texts().is_empty());
    assert_eq!(rig.engine.specs().len(), 2);
    assert_eq!(rig.engine.specs()[1].prompt, async_answer("nq-a5"));
    assert_eq!(answer_inputs(&events), [async_answer("nq-a5")]);
}

#[tokio::test]
async fn a_completion_ends_a_killed_childs_async_question_and_keeps_the_roots() {
    // The root turn waits here until its result has been submitted.
    let dir = tempfile::tempdir().unwrap();
    let gate = dir.path().join("gate");
    mkfifo(&gate, Mode::S_IRWXU).unwrap();
    let rig = common_fake::rig(&[
        lines(&[
            async_ask_line("nq-root", "Pick a color"),
            format!("#replay {}", gate.display()),
        ]),
        lines(&[
            async_ask_line("nq-child", "Pick a color"),
            sleep_line(30_000),
            EXIT_OK.to_owned(),
        ]),
        lines(&[final_line("noted"), EXIT_OK.to_owned()]),
    ]);
    let mut spec = create_spec("produce a result");
    spec.result_schema = Some(json!({"type": "object"}));
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.manager
        .spawn_agent(&sid, "a1", spawn_spec("slow work"))
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .filter(|e| matches!(e, Event::QuestionAsked(_)))
            .count()
            == 2
    })
    .await;
    rig.manager
        .submit_result(&sid, "a1", json!({}))
        .await
        .unwrap();
    let rest = lines(&[final_line("submitted"), EXIT_OK.to_owned()]);
    tokio::task::spawn_blocking(move || std::fs::write(gate, rest).unwrap())
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let err = answer_blue(&rig, "nq-child").await.unwrap_err();
    assert!(
        matches!(
            err,
            AnswerError::Session(SessionError::PendingNotFound { .. })
        ),
        "got {err:?}"
    );
    assert_eq!(
        answer_blue(&rig, "nq-root").await.unwrap(),
        PendingResolution::Injected
    );
    // The answer revives the root into a new turn.
    let events = wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .filter(|e| matches!(e, Event::TurnStarted(t) if t.agent_id == "a1"))
            .count()
            == 2
    })
    .await;
    assert_eq!(answer_inputs(&events), [async_answer("nq-root")]);
    assert_eq!(rig.engine.specs()[2].prompt, async_answer("nq-root"));
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, Event::QuestionExpired(_)))
    );
}

#[tokio::test]
async fn a_session_kill_ends_its_async_questions() {
    let rig = common_fake::rig(&[lines(&[
        async_ask_line("nq-k", "Pick a color"),
        sleep_line(30_000),
        EXIT_OK.to_owned(),
    ])]);
    let sid = rig.manager.create_session(create_spec("go")).await.unwrap();
    wait_until(&rig.store, &sid, |events| {
        events.iter().any(|e| matches!(e, Event::QuestionAsked(_)))
    })
    .await;
    rig.manager.kill(&sid).await.unwrap();
    let err = answer_blue(&rig, "nq-k").await.unwrap_err();
    assert!(
        matches!(err, AnswerError::Session(SessionError::Killed { .. })),
        "got {err:?}"
    );
    let events = decode(&rig.store.events_after(&sid, 0).unwrap());
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, Event::QuestionExpired(_)))
    );
}

#[tokio::test]
async fn a_child_whose_turn_ends_with_only_an_async_question_open_completes() {
    let rig = common_fake::rig(&[
        lines(&[sleep_line(300), final_line("phase one"), EXIT_OK.to_owned()]),
        lines(&[
            async_ask_line("nq-c", "Pick a color"),
            final_line("child done"),
            EXIT_OK.to_owned(),
        ]),
        lines(&[final_line("all done"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig.manager.create_session(create_spec("go")).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.manager
        .spawn_agent(&sid, "a1", spawn_spec("ask and finish"))
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert!(
        finishes(&events).contains(&("a2".to_owned(), AgentStatus::Completed, None)),
        "{events:#?}"
    );
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, Event::QuestionExpired(_)))
    );
}
