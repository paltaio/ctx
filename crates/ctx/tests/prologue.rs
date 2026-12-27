//! Prologue assembly against the fake engine: every turn's [`TurnSpec`]
//! carries the harness prologue, sections appear and disappear with the
//! session config, and remaining caps track usage.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::collections::BTreeMap;
use std::time::Duration;

use ctx::engine::TurnSpec;
use ctx::harness::HarnessConfig;
use ctx::session::{ManagerConfig, SpawnSpec};
use ctx::wire::{AgentDefinition, Caps, SessionState, ToolSpec};
use serde_json::json;

#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
use common_fake::{
    EXIT_OK, ScriptEngine, create_spec, final_line, lines, rig, rig_with, sleep_line, slow_turn,
    spawn_spec, two_engine_rig, two_engine_spec, wait_state, write_kit,
};

/// Waits until the engine has been asked to run `n` turns, then returns
/// the recorded specs.
async fn wait_specs(engine: &ScriptEngine, n: usize) -> Vec<TurnSpec> {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let specs = engine.specs();
        if specs.len() >= n {
            return specs;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for {n} turns; got {}",
            specs.len()
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

#[tokio::test]
async fn every_turn_carries_the_harness_prologue() {
    let rig = rig(&[lines(&[final_line("done"), EXIT_OK.to_owned()])]);
    let sid = rig
        .manager
        .create_session(create_spec("do it"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let specs = rig.engine.specs();
    let prologue = specs[0].prologue.as_deref().expect("a prologue is set");
    assert!(prologue.contains("/workspace"));
    for op in [
        "ctx ask",
        "ctx notify",
        "ctx spawn",
        "ctx send",
        "ctx agents",
        "ctx stop",
        "ctx fetch",
        "ctx result",
        "ctx tool",
        "ctx wait",
        "ctx history",
    ] {
        assert!(prologue.contains(&format!("`{op}")), "missing {op} usage");
    }
    assert!(prologue.contains("engines available: fake"));
    assert!(
        prologue.contains("Remaining caps: 20 spawns, 4 live agent slots, depth 3 below you"),
        "default caps: {prologue}"
    );
    assert!(
        prologue.contains("partition the files"),
        "parallel-edit etiquette is stated"
    );
    assert!(
        !prologue.contains("Registered tools"),
        "no tool section without registrations"
    );
    assert!(
        !prologue.contains("Result contract"),
        "no result contract without a schema"
    );
    assert!(
        !prologue.contains("/ctx/bin"),
        "no helpers line without a mounted helpers dir"
    );
    assert!(
        !prologue.contains("/ctx/memory"),
        "no memory line without a kit"
    );
    assert!(
        prologue.contains("The `ctx` CLI is on PATH at /usr/local/bin/ctx."),
        "the binary location opens the prologue: {prologue}"
    );
    assert!(
        prologue.contains("/workspace is a host directory that outlives this sandbox"),
        "the workspace durable facts are stated: {prologue}"
    );
    assert!(
        prologue.contains("All network egress transits the session proxy under one policy"),
        "the egress fact is stated: {prologue}"
    );
    assert!(
        prologue.contains(
            "Engine-native memory and profile paths are session-scoped and invisible \
             to the embedder; durable notes belong in /workspace."
        ),
        "the durable-state line is unconditional: {prologue}"
    );
    assert!(
        prologue.contains("Inputs prefixed `[ctx]` are delivered by the harness"),
        "the harness-prefix clause is stated: {prologue}"
    );
    assert!(
        prologue.contains("This reference is the complete `ctx` command surface."),
        "the command reference declares itself complete: {prologue}"
    );
    assert!(
        prologue.contains(
            "`--engine` and `--model` are both required unless `--agent` names a \
             definition that supplies them"
        ),
        "spawn documents both required flags: {prologue}"
    );
    assert!(
        prologue.contains("The request body is UTF-8 text"),
        "fetch documents the UTF-8 body contract: {prologue}"
    );
    assert!(
        prologue.contains("Send one before starting work that will take minutes"),
        "the notify behavioral clause is stated: {prologue}"
    );
    assert!(
        prologue.contains("ask instead of ending your turn with the question"),
        "the ask behavioral clause is stated: {prologue}"
    );
}

#[tokio::test]
async fn an_unattested_ceiling_states_no_kill_timer_and_the_turn_bound() {
    // The fake engine attests no shell ceiling.
    let rig = rig(&[lines(&[final_line("done"), EXIT_OK.to_owned()])]);
    let sid = rig
        .manager
        .create_session(create_spec("time-blind"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let specs = rig.engine.specs();
    let prologue = specs[0].prologue.as_deref().unwrap();
    assert!(
        !prologue.contains("A single shell call is killed after"),
        "no numeric timeout without an attestation: {prologue}"
    );
    assert!(
        prologue.contains(
            "No kill timer is imposed on a single shell call; a runaway command is \
             bounded only by the session's turn time limit."
        ),
        "the unattested case states the turn bound governs: {prologue}"
    );
    assert!(
        prologue.contains(
            "Each of your turns runs a fresh engine process: background shells and \
             their state do not survive turn boundaries."
        ),
        "the fresh-process facts stand on their own: {prologue}"
    );
}

#[tokio::test]
async fn an_attested_shell_ceiling_renders_the_numeric_timeout_sentence() {
    let engine = ScriptEngine::new(&[lines(&[final_line("done"), EXIT_OK.to_owned()])])
        .with_shell_ceiling(90);
    let rig = rig_with(engine, ManagerConfig::default(), HarnessConfig::default());
    let sid = rig
        .manager
        .create_session(create_spec("timed"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let specs = rig.engine.specs();
    let prologue = specs[0].prologue.as_deref().unwrap();
    assert!(
        prologue.contains("A single shell call is killed after 90 s."),
        "the attested ceiling renders numerically: {prologue}"
    );
}

#[tokio::test]
async fn the_budget_notice_renders_only_under_a_budget_cap() {
    let rig = rig(&[
        lines(&[final_line("free"), EXIT_OK.to_owned()]),
        lines(&[final_line("capped"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("uncapped"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let mut spec = create_spec("capped");
    spec.caps = Some(Caps {
        max_budget_usd: Some(2.5),
        ..Caps::default()
    });
    let capped_sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &capped_sid, SessionState::Completed).await;

    let specs = rig.engine.specs();
    let free = specs[0].prologue.as_deref().unwrap();
    assert!(
        !free.contains("A spend cap applies to your work."),
        "no budget notice without a cap: {free}"
    );
    let capped = specs[1].prologue.as_deref().unwrap();
    assert!(
        capped.contains(
            "A spend cap applies to your work. What remains under the cap is measured \
             at each turn's start and shrinks across turns - it is not a per-turn \
             allowance; any budget ceiling reported to you is that remaining amount. \
             Near zero, stop taking on new work and record where things stand."
        ),
        "the budget notice renders under a cap: {capped}"
    );
}

/// A spawn onto the beta engine of a two-engine rig.
fn beta_spawn(prompt: &str) -> SpawnSpec {
    SpawnSpec {
        engine: Some("beta".to_owned()),
        model: Some("fake-1".to_owned()),
        effort: None,
        prompt: prompt.to_owned(),
        agent: None,
    }
}

#[tokio::test]
async fn the_budget_notice_skips_agents_on_a_non_cost_engine() {
    let alpha = ScriptEngine::configured("alpha", &[], &[slow_turn("root")]);
    let beta = ScriptEngine::configured(
        "beta",
        &[],
        &[lines(&[final_line("child"), EXIT_OK.to_owned()])],
    )
    .without_cost_reporting();
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let mut spec = two_engine_spec("capped work", "beta");
    spec.caps = Some(Caps {
        max_budget_usd: Some(2.5),
        ..Caps::default()
    });
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.manager
        .spawn_agent(&sid, "a1", beta_spawn("help out"))
        .await
        .unwrap();

    let root = wait_specs(&alpha, 1).await[0].prologue.clone().unwrap();
    assert!(
        root.contains("A spend cap applies to your work."),
        "the cost-reporting root sees the notice: {root}"
    );
    let child = wait_specs(&beta, 1).await[0].prologue.clone().unwrap();
    assert!(
        !child.contains("A spend cap applies to your work."),
        "the non-cost child is not told about the cap: {child}"
    );
}

#[tokio::test]
async fn a_capped_create_on_a_non_cost_root_is_accepted_and_its_cost_child_sees_the_notice() {
    let alpha =
        ScriptEngine::configured("alpha", &[], &[slow_turn("root")]).without_cost_reporting();
    let beta = ScriptEngine::configured(
        "beta",
        &[],
        &[lines(&[final_line("child"), EXIT_OK.to_owned()])],
    );
    let rig = two_engine_rig(
        &alpha,
        &beta,
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let mut spec = two_engine_spec("capped work", "beta");
    spec.caps = Some(Caps {
        max_budget_usd: Some(2.5),
        ..Caps::default()
    });
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.manager
        .spawn_agent(&sid, "a1", beta_spawn("help out"))
        .await
        .unwrap();

    let root = wait_specs(&alpha, 1).await[0].prologue.clone().unwrap();
    assert!(
        !root.contains("A spend cap applies to your work."),
        "the non-cost root is not told about the cap: {root}"
    );
    let child = wait_specs(&beta, 1).await[0].prologue.clone().unwrap();
    assert!(
        child.contains("A spend cap applies to your work."),
        "the cost-reporting child sees the notice: {child}"
    );
}

/// The session's authored `AGENTS.md` for its `fake` engine.
fn authored_agents_md(rig: &common_fake::Rig, sid: &str) -> String {
    std::fs::read_to_string(
        rig.state_dir()
            .join("sessions")
            .join(sid)
            .join("engine/fake/AGENTS.md"),
    )
    .unwrap()
}

#[tokio::test]
async fn the_authored_static_prologue_gates_the_budget_notice_on_cost_reporting() {
    let capped = |prompt: &str| {
        let mut spec = create_spec(prompt);
        spec.caps = Some(Caps {
            max_budget_usd: Some(2.5),
            ..Caps::default()
        });
        spec
    };

    let rig = rig_with(
        ScriptEngine::new(&[lines(&[final_line("done"), EXIT_OK.to_owned()])])
            .with_codex_session_files()
            .without_cost_reporting(),
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let sid = rig
        .manager
        .create_session(capped("capped work"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let agents = authored_agents_md(&rig, &sid);
    assert!(
        !agents.contains("A spend cap applies to your work."),
        "a non-cost engine's authored file carries no budget notice:\n{agents}"
    );

    let rig = rig_with(
        ScriptEngine::new(&[lines(&[final_line("done"), EXIT_OK.to_owned()])])
            .with_codex_session_files(),
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let sid = rig
        .manager
        .create_session(capped("capped work"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let agents = authored_agents_md(&rig, &sid);
    assert!(
        agents.contains("A spend cap applies to your work."),
        "a cost-reporting engine's authored file carries the budget notice:\n{agents}"
    );
}

#[tokio::test]
async fn the_authored_static_prologue_states_the_turn_bound_without_an_attested_ceiling() {
    let rig = rig_with(
        ScriptEngine::new(&[lines(&[final_line("done"), EXIT_OK.to_owned()])])
            .with_codex_session_files(),
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let sid = rig
        .manager
        .create_session(create_spec("time-blind"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let agents = authored_agents_md(&rig, &sid);
    assert!(
        !agents.contains("A single shell call is killed after"),
        "no numeric timeout in the authored file without an attestation:\n{agents}"
    );
    assert!(
        agents.contains(
            "No kill timer is imposed on a single shell call; a runaway command is \
             bounded only by the session's turn time limit."
        ),
        "the authored file states the turn bound governs:\n{agents}"
    );
}

/// The session's authored `prologue.md` for its `fake` engine: the
/// file the opencode adapter's inline config names through
/// `instructions`.
fn authored_prologue_md(rig: &common_fake::Rig, sid: &str) -> String {
    std::fs::read_to_string(
        rig.state_dir()
            .join("sessions")
            .join(sid)
            .join("engine/fake/prologue.md"),
    )
    .unwrap()
}

#[tokio::test]
async fn the_authored_opencode_prologue_file_carries_the_static_prologue() {
    let rig = rig_with(
        ScriptEngine::new(&[lines(&[final_line("done"), EXIT_OK.to_owned()])])
            .with_opencode_session_files(),
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let mut spec = create_spec("capped work");
    spec.caps = Some(Caps {
        max_budget_usd: Some(2.5),
        ..Caps::default()
    });
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let prologue = authored_prologue_md(&rig, &sid);
    assert!(
        prologue.contains("Session caps: 20 total spawns, 5 live agent slots, max depth 3"),
        "the authored file is the session-static prologue:\n{prologue}"
    );
    for op in ["ctx ask", "ctx spawn", "ctx result"] {
        assert!(prologue.contains(&format!("`{op}")), "missing {op} usage");
    }
    assert!(
        prologue.contains(
            "No kill timer is imposed on a single shell call; a runaway command is \
             bounded only by the session's turn time limit."
        ),
        "no ceiling is attested, so the authored file states the turn bound:\n{prologue}"
    );
    assert!(
        prologue.contains("A spend cap applies to your work."),
        "a cost-reporting engine's authored file carries the budget notice:\n{prologue}"
    );
    let engine_dir = rig
        .state_dir()
        .join("sessions")
        .join(&sid)
        .join("engine/fake");
    let mut authored: Vec<String> = std::fs::read_dir(&engine_dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    authored.sort();
    assert_eq!(
        authored,
        ["ctx-turn", "prologue.md"],
        "the prologue file and turn plugin are the authored set"
    );
    assert!(engine_dir.join("ctx-turn/package.json").is_file());
    assert!(engine_dir.join("ctx-turn/index.js").is_file());
}

/// The grok channel is per-exec argv: the prologue rides `--rules` on
/// every turn, so the authored session-file set is the inoculated
/// `config.toml` alone and no prologue text lands in a file.
#[tokio::test]
async fn the_grok_authored_set_is_the_config_alone_with_the_prologue_on_the_spec() {
    let rig = rig_with(
        ScriptEngine::new(&[lines(&[final_line("done"), EXIT_OK.to_owned()])])
            .with_grok_session_files(),
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let sid = rig
        .manager
        .create_session(create_spec("do it"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let engine_dir = rig
        .state_dir()
        .join("sessions")
        .join(&sid)
        .join("engine/fake");
    let authored: Vec<String> = std::fs::read_dir(&engine_dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        authored,
        ["config.toml"],
        "the inoculated config is the whole authored set"
    );
    let config = std::fs::read_to_string(engine_dir.join("config.toml")).unwrap();
    assert!(
        config.contains("default_skills_installs_purged = true"),
        "the authored config carries the bootstrap inoculation:\n{config}"
    );
    assert!(
        !config.contains("`ctx "),
        "no prologue text lands in the authored files:\n{config}"
    );
    let specs = rig.engine.specs();
    let prologue = specs[0].prologue.as_deref().expect("a prologue is set");
    assert!(
        prologue.contains("`ctx ask"),
        "the prologue still reaches the turn spec, the --rules channel: {prologue}"
    );
}

#[tokio::test]
async fn a_mounted_helpers_dir_is_announced_in_the_header() {
    let rig = rig_with(
        ScriptEngine::new(&[lines(&[final_line("done"), EXIT_OK.to_owned()])]),
        ManagerConfig {
            helpers_mounted: true,
            ..ManagerConfig::default()
        },
        HarnessConfig::default(),
    );
    let sid = rig
        .manager
        .create_session(create_spec("use helpers"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let specs = rig.engine.specs();
    let prologue = specs[0].prologue.as_deref().unwrap();
    assert!(
        prologue.contains(
            "Embedder-provided helper CLIs are mounted at /ctx/bin; \
             only those helpers live there."
        ),
        "the helpers mount is announced: {prologue}"
    );
}

#[tokio::test]
async fn the_result_contract_is_root_only() {
    let mut spec = create_spec("typed work");
    spec.result_schema = Some(json!({
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
    }));
    let rig = rig(&[slow_turn("root"), slow_turn("child")]);
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.manager
        .spawn_agent(&sid, "a1", spawn_spec("help out"))
        .await
        .unwrap();

    let specs = wait_specs(&rig.engine, 2).await;
    let root = specs[0].prologue.as_deref().unwrap();
    assert!(root.contains("Result contract"));
    assert!(
        root.contains(r#""required":["ok"]"#),
        "the schema rides the prologue compactly: {root}"
    );
    let child = specs[1].prologue.as_deref().unwrap();
    assert!(
        !child.contains("Result contract"),
        "children get no result contract"
    );
}

#[tokio::test]
async fn registered_tools_appear_in_later_prologues() {
    let rig = rig(&[
        lines(&[sleep_line(800), final_line("first"), EXIT_OK.to_owned()]),
        lines(&[final_line("second"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("use tools"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;

    rig.harness
        .register_tools(
            &sid,
            "w1",
            vec![ToolSpec {
                name: "lookup".to_owned(),
                description: "Finds machine records.".to_owned(),
                json_schema: json!({"type": "object", "properties": {"q": {"type": "string"}}}),
                ask_first: None,
            }],
        )
        .await
        .unwrap();
    rig.manager
        .send(&sid, None, "go on", None, None, None, true, false)
        .await
        .unwrap();

    let specs = wait_specs(&rig.engine, 2).await;
    let first = specs[0].prologue.as_deref().unwrap();
    assert!(!first.contains("Registered tools"));
    let second = specs[1].prologue.as_deref().unwrap();
    assert!(second.contains("Registered tools"));
    assert!(second.contains("lookup: Finds machine records."));
    assert!(
        second.contains(r#""q":{"type":"string"}"#),
        "the tool schema is listed: {second}"
    );
}

#[tokio::test]
async fn system_prompt_extra_lands_verbatim_at_the_end() {
    let mut spec = create_spec("branded");
    spec.system_prompt_extra = Some("EMBEDDER EXTRA: always answer in French.".to_owned());
    let rig = rig(&[lines(&[final_line("done"), EXIT_OK.to_owned()])]);
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let specs = rig.engine.specs();
    let prologue = specs[0].prologue.as_deref().unwrap();
    assert!(
        prologue.ends_with("EMBEDDER EXTRA: always answer in French."),
        "the extra closes the prologue verbatim: {prologue}"
    );
}

#[tokio::test]
async fn a_kit_prologue_is_appended_after_the_session_prologue() {
    let rig = rig(&[lines(&[final_line("done"), EXIT_OK.to_owned()])]);
    write_kit(
        rig.state_dir(),
        "tools",
        "[kit]\nprologue = \"KIT RULES: prefer the bundled skills.\"\n",
    );
    let mut spec = create_spec("kitted");
    spec.system_prompt_extra = Some("EMBEDDER EXTRA: always answer in French.".to_owned());
    spec.kit = Some("tools".to_owned());
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let specs = rig.engine.specs();
    let prologue = specs[0].prologue.as_deref().unwrap();
    assert!(
        prologue.ends_with("KIT RULES: prefer the bundled skills."),
        "the kit prologue closes the text: {prologue}"
    );
    let extra_at = prologue
        .find("EMBEDDER EXTRA")
        .expect("the session extra is still present");
    let kit_at = prologue.find("KIT RULES").unwrap();
    assert!(
        extra_at < kit_at,
        "the kit prologue follows the session prologue: {prologue}"
    );
}

#[tokio::test]
async fn a_kit_session_announces_the_memory_mount_in_the_header() {
    let rig = rig(&[lines(&[final_line("done"), EXIT_OK.to_owned()])]);
    write_kit(rig.state_dir(), "notes", "");
    let mut spec = create_spec("remember");
    spec.kit = Some("notes".to_owned());
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let specs = rig.engine.specs();
    let prologue = specs[0].prologue.as_deref().unwrap();
    assert!(
        prologue.contains("A memory directory is mounted read-write at /ctx/memory"),
        "the memory mount is announced: {prologue}"
    );
}

#[tokio::test]
async fn agent_definitions_are_listed_by_name_with_a_summary() {
    let mut spec = create_spec("catalogued");
    spec.agents = Some(BTreeMap::from([
        (
            "reviewer".to_owned(),
            AgentDefinition {
                engine: Some("fake".to_owned()),
                model: Some("fake-1".to_owned()),
                ..AgentDefinition::default()
            },
        ),
        (
            "scout".to_owned(),
            AgentDefinition {
                effort: Some("low".to_owned()),
                ..AgentDefinition::default()
            },
        ),
    ]));
    let rig = rig(&[lines(&[final_line("done"), EXIT_OK.to_owned()])]);
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let specs = rig.engine.specs();
    let prologue = specs[0].prologue.as_deref().unwrap();
    assert!(
        prologue.contains("Agent definitions, applied with `ctx spawn --agent <name>`:"),
        "the definitions section is present: {prologue}"
    );
    assert!(prologue.contains("- reviewer: fake, model fake-1"));
    assert!(
        prologue.contains("- scout: engine from flags"),
        "a definition without an engine says so: {prologue}"
    );
}

#[tokio::test]
async fn remaining_caps_track_usage_and_depth() {
    let mut spec = create_spec("counted");
    spec.caps = Some(Caps {
        max_depth: 2,
        max_live_agents: 3,
        max_total_spawns: 2,
        ..Caps::default()
    });
    let rig = rig(&[slow_turn("root"), slow_turn("child")]);
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.manager
        .spawn_agent(&sid, "a1", spawn_spec("help out"))
        .await
        .unwrap();

    let specs = wait_specs(&rig.engine, 2).await;
    let root = specs[0].prologue.as_deref().unwrap();
    assert!(
        root.contains("Remaining caps: 2 spawns, 2 live agent slots, depth 2 below you"),
        "root sees the full allowance: {root}"
    );
    let child = specs[1].prologue.as_deref().unwrap();
    assert!(
        child.contains("Remaining caps: 1 spawns, 1 live agent slots, depth 1 below you"),
        "the child sees the spent allowance: {child}"
    );
}

#[tokio::test]
async fn a_bridge_client_attached_before_the_first_turn_adds_the_section() {
    let rig = rig(&[lines(&[final_line("done"), EXIT_OK.to_owned()])]);
    let bridge = rig.manager.bridge_clients();
    // The record precedes the create, so the root turn's author point
    // already sees the client; the id assertion below pins the guess.
    bridge.attach("s1", "conn1");
    let sid = rig
        .manager
        .create_session(create_spec("reach my machine"))
        .await
        .unwrap();
    assert_eq!(sid, "s1");
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let specs = rig.engine.specs();
    let prologue = specs[0].prologue.as_deref().unwrap();
    assert!(
        prologue.contains("Client bridge:"),
        "the bridge section is present: {prologue}"
    );
    assert!(prologue.contains("`ctx client exec [--timeout s] [--cwd PATH] -- <argv...>`"));
    assert!(prologue.contains("`ctx client read <path>`"));
    assert!(prologue.contains("`ctx client write <path>`"));
    assert!(prologue.contains("approved on the client side"));
    assert!(
        prologue.contains("exits 125 with a one-line `bridge ...` message"),
        "the fail-fast contract is stated: {prologue}"
    );
}

#[tokio::test]
async fn the_bridge_section_comes_and_goes_with_the_attached_client() {
    let rig = rig(&[
        lines(&[final_line("first"), EXIT_OK.to_owned()]),
        lines(&[final_line("second"), EXIT_OK.to_owned()]),
        lines(&[final_line("third"), EXIT_OK.to_owned()]),
    ]);
    let sid = rig
        .manager
        .create_session(create_spec("plain start"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let bridge = rig.manager.bridge_clients();
    bridge.attach(&sid, "conn1");
    rig.manager
        .send(
            &sid,
            None,
            "now use my machine",
            None,
            None,
            None,
            true,
            false,
        )
        .await
        .unwrap();
    wait_specs(&rig.engine, 2).await;
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    bridge.detach(&sid, "conn1");
    rig.manager
        .send(
            &sid,
            None,
            "back to the sandbox",
            None,
            None,
            None,
            true,
            false,
        )
        .await
        .unwrap();

    let specs = wait_specs(&rig.engine, 3).await;
    let first = specs[0].prologue.as_deref().unwrap();
    assert!(
        !first.contains("Client bridge:"),
        "no section without an attached client: {first}"
    );
    let second = specs[1].prologue.as_deref().unwrap();
    assert!(
        second.contains("Client bridge:"),
        "the section appears once a client is attached: {second}"
    );
    let third = specs[2].prologue.as_deref().unwrap();
    assert!(
        !third.contains("Client bridge:"),
        "the section is gone after the client detaches: {third}"
    );
}

/// The antigravity settings and hooks are the whole authored set, and no
/// prologue text lands in them: the CLI truncates its instruction files, so
/// ctx writes none.
#[tokio::test]
async fn the_antigravity_authored_set_is_the_settings_and_the_hooks() {
    let rig = rig_with(
        ScriptEngine::new(&[lines(&[final_line("done"), EXIT_OK.to_owned()])])
            .with_antigravity_session_files(),
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let sid = rig
        .manager
        .create_session(create_spec("do it"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;

    let home = rig
        .state_dir()
        .join("sessions")
        .join(&sid)
        .join("engine/fake/.gemini");
    let names = |dir: &std::path::Path| -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    };
    assert_eq!(names(&home), ["antigravity-cli", "config"]);
    assert_eq!(names(&home.join("antigravity-cli")), ["settings.json"]);
    assert_eq!(names(&home.join("config")), ["hooks.json"]);
    let hooks = std::fs::read_to_string(home.join("config/hooks.json")).unwrap();
    assert!(!hooks.contains("`ctx "), "{hooks}");
    let settings = std::fs::read_to_string(home.join("antigravity-cli/settings.json")).unwrap();
    assert!(!settings.contains("`ctx "), "{settings}");
    let specs = rig.engine.specs();
    assert!(
        specs[0].prologue.as_ref().unwrap().contains("`ctx "),
        "the prologue rides the turn spec"
    );
}
