//! Orphan reconciliation, quiesce-then-resume, and the idle-sandbox
//! reaper, driven against a recording in-memory sandbox driver. Turns
//! run the `ctx-fake-engine` binary as real child processes.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use ctx::Ctx;
use ctx::config::Config;
use ctx::engine::now_unix_ms;
use ctx::sandbox::{
    DeploymentScope, SandboxDriver, SandboxId, SandboxInfo, SandboxRegistry, SandboxSpec,
};
use ctx::server::EventHub;
use ctx::session::{
    IdleReaper, LocalProcessRunner, ManagerConfig, ReaperConfig, SessionError, SessionManager,
    SessionSandboxRunner,
};
use ctx::store::{AgentMeta, FsStore, RetryMeta, SessionMeta, Store};
use ctx::wire::{AgentStatus, Caps, EngineDeathPolicy, Event, Policies, SessionState};

#[path = "common/driver.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_driver;
#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
#[path = "common/store.rs"]
mod common_store;

use common_driver::FakeDriver;
use common_fake::{
    EXIT_FAILED, EXIT_OK, ScriptEngine, bin_dir, create_spec, decode, final_line, interrupts,
    lines, rate_limit_line, session_line, sleep_line, wait_root_row, wait_state, wait_until,
};
use common_store::CreateBare;

/// A stored session in the given state, with one live root agent bound
/// to a resumable engine session.
fn stored_meta(state: SessionState, engine_session: Option<&str>) -> SessionMeta {
    SessionMeta {
        owner: None,
        lineage: None,
        ending: None,
        config: create_spec("recover me"),
        state,
        applied_seq: 0,
        stop_cause: None,
        agents: BTreeMap::from([(
            "a1".to_owned(),
            AgentMeta {
                parent_id: None,
                engine: "fake".to_owned(),
                model: "fake-1".to_owned(),
                effort: Some("low".to_owned()),
                definition: None,
                tools: None,
                max_turns: None,
                system_prompt_extra: None,
                depth: 0,
                status: None,
                handoff_triggered: false,
                stop_cause: None,
                engine_sessions: engine_session
                    .map(|s| BTreeMap::from([("fake".to_owned(), s.to_owned())]))
                    .unwrap_or_default(),
                engine_marks: BTreeMap::new(),
                turns_used: 0,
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
        pins: BTreeMap::new(),
        kit: None,
    }
}

/// A container stamped with a deployment's `ctx.state_dir` digest.
fn labeled(container: &str, session: Option<&str>, digest: &str) -> SandboxInfo {
    SandboxInfo {
        id: SandboxId::new(container),
        session: session.map(str::to_owned),
        state_dir: Some(digest.to_owned()),
        mounts: Vec::new(),
        running: true,
    }
}

/// A pre-scheme container: no `ctx.state_dir` label, only its bind-mount
/// host sources to prove ownership.
fn pre_scheme(container: &str, session: &str, mounts: &[&Path]) -> SandboxInfo {
    SandboxInfo {
        id: SandboxId::new(container),
        session: Some(session.to_owned()),
        state_dir: None,
        mounts: mounts.iter().map(|p| p.to_path_buf()).collect(),
        running: true,
    }
}

/// A registry scoped to the deployment owning `state_dir`.
fn registry_for(driver: &Arc<FakeDriver>, state_dir: &Path) -> Arc<SandboxRegistry> {
    Arc::new(SandboxRegistry::new(
        Arc::clone(driver) as _,
        DeploymentScope::resolve(state_dir),
    ))
}

#[tokio::test]
async fn reconcile_marks_live_stored_sessions_orphaned() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(FsStore::open(dir.path()).unwrap());
    store
        .create_bare("s-run", &stored_meta(SessionState::Running, None))
        .unwrap();
    store
        .create_bare("s-susp", &stored_meta(SessionState::Suspended, None))
        .unwrap();

    let driver = Arc::new(FakeDriver::new());
    let digest = DeploymentScope::resolve(dir.path()).digest;
    *driver.listing.lock().unwrap() = vec![
        labeled("c-run", Some("s-run"), &digest),
        labeled("c-susp", Some("s-susp"), &digest),
        labeled("c-ghost", Some("s-ghost"), &digest),
        labeled("c-bare", None, &digest),
    ];
    let registry = registry_for(&driver, dir.path());
    let manager = SessionManager::new(
        Arc::clone(&store) as Arc<dyn Store>,
        Arc::new(EventHub::default()),
        Arc::new(LocalProcessRunner::new()),
        ManagerConfig::default(),
    );

    let orphaned = manager.reconcile_orphans(&registry).await.unwrap();
    assert_eq!(orphaned, vec!["s-run".to_owned()]);
    assert_eq!(
        store.read_meta("s-run").unwrap().state,
        SessionState::Orphaned
    );
    assert_eq!(
        store.read_meta("s-susp").unwrap().state,
        SessionState::Suspended,
        "a suspended session had nothing running and is unaffected"
    );
    let events: Vec<Event> = store
        .events_after("s-run", 0)
        .unwrap()
        .iter()
        .map(|f| Event::decode(&f.r#type, &f.data).unwrap())
        .collect();
    assert!(events.iter().any(
        |e| matches!(e, Event::SessionState(s) if s.state == SessionState::Orphaned
            && s.reason.is_some())
    ));
    // Every stored match is bound for later quiesce, resume, or reaping;
    // nothing was destroyed.
    assert_eq!(registry.binding("s-run").unwrap().as_str(), "c-run");
    assert_eq!(registry.binding("s-susp").unwrap().as_str(), "c-susp");
    assert_eq!(registry.binding("s-ghost"), None);
    assert!(driver.destroyed_ids().is_empty());

    // Marking again is a no-op, not a second transition.
    let again = manager.reconcile_orphans(&registry).await.unwrap();
    assert!(again.is_empty());
}

#[tokio::test]
async fn resuming_an_orphaned_session_quiesces_the_container_first() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(FsStore::open(dir.path()).unwrap());
    store
        .create_bare(
            "s-orph",
            &stored_meta(SessionState::Running, Some("es-orph")),
        )
        .unwrap();

    let driver = Arc::new(FakeDriver::new());
    let digest = DeploymentScope::resolve(dir.path()).digest;
    *driver.listing.lock().unwrap() = vec![labeled("c1", Some("s-orph"), &digest)];
    let registry = registry_for(&driver, dir.path());
    let engine = ScriptEngine::new(&[lines(&[final_line("resumed fine"), EXIT_OK.to_owned()])]);
    let manager = SessionManager::new(
        Arc::clone(&store) as Arc<dyn Store>,
        Arc::new(EventHub::default()),
        Arc::new(SessionSandboxRunner::new(Arc::clone(&registry))),
        ManagerConfig::default(),
    );
    manager.register_engine(Arc::clone(&engine) as Arc<dyn ctx::engine::Engine>);

    let orphaned = manager.reconcile_orphans(&registry).await.unwrap();
    assert_eq!(orphaned, vec!["s-orph".to_owned()]);
    // Without adoption there is no session task to send to.
    let err = manager
        .send("s-orph", None, "hello?", None, None, None, true, false)
        .await
        .unwrap_err();
    assert!(matches!(err, SessionError::NotFound { .. }), "got {err:?}");

    manager
        .resume_orphaned(&registry, "s-orph", "carry on")
        .await
        .unwrap();
    let events = wait_state(&store, "s-orph", SessionState::Completed).await;
    let states: Vec<SessionState> = events
        .iter()
        .filter_map(|e| match e {
            Event::SessionState(s) => Some(s.state),
            _ => None,
        })
        .collect();
    assert_eq!(
        states,
        vec![
            SessionState::Orphaned,
            SessionState::Running,
            SessionState::Completed,
        ]
    );

    // The quiesce kill ran in the bound container before the resume turn
    // execed the engine there.
    let argvs = driver.exec_argvs("c1");
    assert_eq!(argvs.len(), 2, "got {argvs:?}");
    assert_eq!(argvs[0][0], "sh");
    assert!(argvs[0][2].contains("kill -TERM") && argvs[0][2].contains("kill -KILL"));
    assert_eq!(argvs[1][0], "ctx-fake-engine");

    // The resume rode the stored engine session with the caller's text.
    let specs = engine.specs();
    assert_eq!(specs.len(), 1);
    assert_eq!(specs[0].engine_session.as_deref(), Some("es-orph"));
    assert_eq!(specs[0].prompt, "carry on");
    assert_eq!(
        specs[0].effort.as_deref(),
        Some("low"),
        "adoption restores the stored effort"
    );

    // A session that is no longer orphaned refuses the orphan resume.
    let err = manager
        .resume_orphaned(&registry, "s-orph", "again")
        .await
        .unwrap_err();
    assert!(
        matches!(err, SessionError::NotOrphaned { .. }),
        "got {err:?}"
    );
}

#[tokio::test]
async fn adoption_restores_every_engines_stored_session_id() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(FsStore::open(dir.path()).unwrap());
    let mut meta = stored_meta(SessionState::Running, Some("es-fake"));
    meta.agents
        .get_mut("a1")
        .unwrap()
        .engine_sessions
        .insert("other".to_owned(), "es-other".to_owned());
    store.create_bare("s-orph", &meta).unwrap();

    let driver = Arc::new(FakeDriver::new());
    let digest = DeploymentScope::resolve(dir.path()).digest;
    *driver.listing.lock().unwrap() = vec![labeled("c1", Some("s-orph"), &digest)];
    let registry = registry_for(&driver, dir.path());
    let engine = ScriptEngine::new(&[lines(&[final_line("resumed fine"), EXIT_OK.to_owned()])]);
    let manager = SessionManager::new(
        Arc::clone(&store) as Arc<dyn Store>,
        Arc::new(EventHub::default()),
        Arc::new(SessionSandboxRunner::new(Arc::clone(&registry))),
        ManagerConfig::default(),
    );
    manager.register_engine(Arc::clone(&engine) as Arc<dyn ctx::engine::Engine>);
    manager.reconcile_orphans(&registry).await.unwrap();
    manager
        .resume_orphaned(&registry, "s-orph", "carry on")
        .await
        .unwrap();
    wait_state(&store, "s-orph", SessionState::Completed).await;

    // The resume rode the running engine's own slot.
    let specs = engine.specs();
    assert_eq!(specs.len(), 1);
    assert_eq!(specs[0].engine_session.as_deref(), Some("es-fake"));

    // The other engine's id came through disk, adoption, and the meta
    // rewrite intact.
    let meta = store.read_meta("s-orph").unwrap();
    assert_eq!(
        meta.agents["a1"].engine_sessions,
        BTreeMap::from([
            ("fake".to_owned(), "es-fake".to_owned()),
            ("other".to_owned(), "es-other".to_owned()),
        ])
    );
}

#[tokio::test]
async fn adoption_restores_cap_accounting() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(FsStore::open(dir.path()).unwrap());
    let mut meta = stored_meta(SessionState::Running, Some("es-cap"));
    meta.config.caps = Some(Caps {
        max_turns_per_agent: Some(1),
        ..Caps::default()
    });
    meta.agents.get_mut("a1").unwrap().turns_used = 1;
    store.create_bare("s-cap", &meta).unwrap();

    let engine = ScriptEngine::new(&[]);
    let manager = SessionManager::new(
        Arc::clone(&store) as Arc<dyn Store>,
        Arc::new(EventHub::default()),
        Arc::new(LocalProcessRunner::new()),
        ManagerConfig::default(),
    );
    manager.register_engine(Arc::clone(&engine) as Arc<dyn ctx::engine::Engine>);
    manager.adopt_session("s-cap").await.unwrap();

    // The stored turn count already exhausts the cap, so the send must
    // finish the agent instead of re-arming the allowance.
    manager
        .send("s-cap", None, "one more", None, None, None, true, false)
        .await
        .unwrap();
    wait_until(&store, "s-cap", |events| {
        events.iter().any(|e| {
            matches!(e, Event::AgentFinished(f)
                if f.agent_id == "a1" && f.status == AgentStatus::CapExceeded)
        })
    })
    .await;
    assert!(engine.specs().is_empty(), "no engine turn may run");
    assert_eq!(
        store.read_meta("s-cap").unwrap().state,
        SessionState::Failed
    );
}

/// A manager over `store` with the given engine registered, its state
/// dir at `state_dir`.
fn manager_with(
    store: &Arc<FsStore>,
    state_dir: &Path,
    engine: &Arc<ScriptEngine>,
) -> SessionManager {
    let mut config = ManagerConfig::default();
    state_dir.clone_into(&mut config.state_dir);
    manager_with_config(store, engine, config)
}

/// A manager over `store` with the given engine registered and config.
fn manager_with_config(
    store: &Arc<FsStore>,
    engine: &Arc<ScriptEngine>,
    config: ManagerConfig,
) -> SessionManager {
    let manager = SessionManager::new(
        Arc::clone(store) as Arc<dyn Store>,
        Arc::new(EventHub::default()),
        Arc::new(LocalProcessRunner::with_bin_dir(bin_dir())),
        config,
    );
    manager.register_engine(Arc::clone(engine) as Arc<dyn ctx::engine::Engine>);
    manager
}

fn projected_queue(store: &FsStore, sid: &str, agent: &str) -> Vec<String> {
    store.read_meta(sid).unwrap().agents[agent]
        .queue
        .iter()
        .map(|q| q.text.clone())
        .collect()
}

#[tokio::test]
async fn a_failed_roots_queue_survives_a_daemon_restart_and_drains_on_the_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(FsStore::open(dir.path()).unwrap());

    // The first daemon: the root's only turn fails with no resume
    // allowed while two sends wait behind it.
    let before = ScriptEngine::new(&[lines(&[
        session_line("es-r"),
        sleep_line(600),
        r#"{"exit":"failed"}"#.to_owned(),
    ])]);
    let first = manager_with(&store, dir.path(), &before);
    let mut spec = create_spec("start");
    spec.policies = Some(Policies {
        engine_death: Some(EngineDeathPolicy { resume_attempts: 0 }),
        ..Policies::default()
    });
    let sid = first.create_session(spec).await.unwrap();
    wait_until(&store, &sid, |events| {
        events.iter().any(|e| matches!(e, Event::TurnStarted(_)))
    })
    .await;
    for text in ["queued one", "queued two"] {
        first
            .send(&sid, None, text, None, None, None, true, false)
            .await
            .unwrap();
    }
    wait_state(&store, &sid, SessionState::Failed).await;
    assert_eq!(
        projected_queue(&store, &sid, "a1"),
        vec!["queued one", "queued two"]
    );

    // The second daemon adopts the stored session: the queue comes back
    // and nothing starts on its own.
    let after = ScriptEngine::new(&[lines(&[final_line("delivered"), EXIT_OK.to_owned()])]);
    let second = manager_with(&store, dir.path(), &after);
    second.adopt_session(&sid).await.unwrap();
    // A command the task answers runs only after `adopt` has.
    second.session_state(&sid).await.unwrap();
    assert!(after.specs().is_empty(), "adoption starts no turn");
    assert_eq!(
        projected_queue(&store, &sid, "a1"),
        vec!["queued one", "queued two"]
    );

    // The reopen delivers the restored queue ahead of its own text, in
    // one turn on the stored engine session.
    second
        .send(
            &sid,
            None,
            "after the restart",
            None,
            None,
            None,
            true,
            false,
        )
        .await
        .unwrap();
    wait_state(&store, &sid, SessionState::Completed).await;
    let specs = after.specs();
    assert_eq!(specs.len(), 1);
    assert_eq!(
        specs[0].prompt,
        "queued one\n\nqueued two\n\nafter the restart"
    );
    assert_eq!(specs[0].engine_session.as_deref(), Some("es-r"));
    assert!(projected_queue(&store, &sid, "a1").is_empty());
}

#[tokio::test]
async fn a_live_agents_restored_queue_starts_with_the_first_request_after_adoption() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(FsStore::open(dir.path()).unwrap());
    let mut meta = stored_meta(SessionState::Running, Some("es-root"));
    let mut child = meta.agents["a1"].clone();
    child.parent_id = Some("a1".to_owned());
    child.depth = 1;
    child.engine_sessions = BTreeMap::from([("fake".to_owned(), "es-child".to_owned())]);
    child.queue = vec![ctx::store::QueuedInput {
        text: "child work".to_owned(),
        ..ctx::store::QueuedInput::default()
    }];
    meta.agents.insert("a2".to_owned(), child);
    store.create_bare("s-live", &meta).unwrap();

    let engine = ScriptEngine::new(&[
        lines(&[final_line("done"), EXIT_OK.to_owned()]),
        lines(&[final_line("done"), EXIT_OK.to_owned()]),
    ]);
    let manager = manager_with(&store, dir.path(), &engine);
    manager.adopt_session("s-live").await.unwrap();
    // A command the task answers runs only after `adopt` has.
    manager.session_state("s-live").await.unwrap();
    assert!(engine.specs().is_empty(), "adoption starts no turn");
    assert_eq!(projected_queue(&store, "s-live", "a2"), vec!["child work"]);

    // A send to the root starts the restored child alongside it.
    manager
        .send("s-live", None, "root work", None, None, None, true, false)
        .await
        .unwrap();
    let mut prompts: Vec<(String, String, Option<String>)> = engine
        .specs()
        .into_iter()
        .map(|s| (s.agent, s.prompt, s.engine_session))
        .collect();
    prompts.sort();
    assert_eq!(
        prompts,
        vec![
            (
                "a1".to_owned(),
                "root work".to_owned(),
                Some("es-root".to_owned())
            ),
            (
                "a2".to_owned(),
                "child work".to_owned(),
                Some("es-child".to_owned())
            ),
        ]
    );
    assert!(projected_queue(&store, "s-live", "a2").is_empty());
}

#[tokio::test]
async fn the_idle_reaper_destroys_the_sandbox_and_the_next_turn_recreates_it() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(FsStore::open(dir.path()).unwrap());
    let driver = Arc::new(FakeDriver::new());
    let registry = registry_for(&driver, dir.path());
    {
        let driver = Arc::clone(&driver);
        registry.set_provisioner(Box::new(move |sid| {
            let driver = Arc::clone(&driver);
            let spec = SandboxSpec::new("ctx-sandbox-fake", sid, "state");
            Box::pin(async move { driver.create(&spec).await })
        }));
    }
    let engine = ScriptEngine::new(&[
        lines(&[final_line("one"), EXIT_OK.to_owned()]),
        lines(&[final_line("two"), EXIT_OK.to_owned()]),
    ]);
    let manager = Arc::new(SessionManager::new(
        Arc::clone(&store) as Arc<dyn Store>,
        Arc::new(EventHub::default()),
        Arc::new(SessionSandboxRunner::new(Arc::clone(&registry))),
        ManagerConfig::default(),
    ));
    manager.register_engine(Arc::clone(&engine) as Arc<dyn ctx::engine::Engine>);

    let sid = manager
        .create_session(create_spec("work in bursts"))
        .await
        .unwrap();
    wait_state(&store, &sid, SessionState::Completed).await;
    assert_eq!(driver.created.lock().unwrap().len(), 1);
    assert_eq!(registry.binding(&sid).unwrap().as_str(), "sb1");

    let reaper = IdleReaper::spawn(
        Arc::clone(&manager),
        Arc::clone(&registry),
        ReaperConfig {
            idle_sandbox: Duration::from_millis(40),
            poll: Duration::from_millis(10),
            ..ReaperConfig::default()
        },
    );
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while !driver.destroyed_ids().contains(&"sb1".to_owned()) {
        assert!(
            tokio::time::Instant::now() < deadline,
            "the reaper never destroyed the idle sandbox"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(registry.binding(&sid), None, "the binding is dropped");

    // The next turn lazily provisions a fresh container.
    manager
        .send(&sid, None, "more work", None, None, None, true, false)
        .await
        .unwrap();
    wait_until(&store, &sid, |events| {
        events
            .iter()
            .filter(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Completed))
            .count()
            == 2
    })
    .await;
    assert_eq!(driver.created.lock().unwrap().len(), 2);
    assert_eq!(
        driver.exec_argvs("sb2").first().map(|argv| argv[0].clone()),
        Some("ctx-fake-engine".to_owned())
    );
    reaper.stop().await;
}

/// A reconciled orphan: a stored `Running` session bound to a labeled
/// container `c1`, marked `orphaned` by a reconcile pass, with its engine
/// registered so it can be adopted. Returns the store, driver, registry,
/// and manager. The caller owns `dir` to keep the store alive.
async fn reconciled_orphan(
    dir: &tempfile::TempDir,
) -> (
    Arc<FsStore>,
    Arc<FakeDriver>,
    Arc<SandboxRegistry>,
    Arc<SessionManager>,
) {
    let store = Arc::new(FsStore::open(dir.path()).unwrap());
    store
        .create_bare(
            "s-orph",
            &stored_meta(SessionState::Running, Some("es-orph")),
        )
        .unwrap();
    let driver = Arc::new(FakeDriver::new());
    let digest = DeploymentScope::resolve(dir.path()).digest;
    *driver.listing.lock().unwrap() = vec![labeled("c1", Some("s-orph"), &digest)];
    let registry = registry_for(&driver, dir.path());
    let engine = ScriptEngine::new(&[]);
    let manager = Arc::new(SessionManager::new(
        Arc::clone(&store) as Arc<dyn Store>,
        Arc::new(EventHub::default()),
        Arc::new(SessionSandboxRunner::new(Arc::clone(&registry))),
        ManagerConfig::default(),
    ));
    manager.register_engine(Arc::clone(&engine) as Arc<dyn ctx::engine::Engine>);
    let orphaned = manager.reconcile_orphans(&registry).await.unwrap();
    assert_eq!(orphaned, vec!["s-orph".to_owned()]);
    (store, driver, registry, manager)
}

#[tokio::test]
async fn the_reattach_all_config_twin_adopts_orphans_at_start() {
    let dir = tempfile::tempdir().unwrap();
    let (_store, driver, registry, manager) = reconciled_orphan(&dir).await;

    // The config key alone turns wholesale adoption on at daemon start,
    // exactly as `--reattach-all` does.
    let config: Config = toml::from_str("[daemon]\nreattach_all = true\n").unwrap();
    assert!(config.daemon.reattach_all);

    assert!(matches!(
        manager.session_state("s-orph").await,
        Err(SessionError::NotFound { .. })
    ));
    manager.adopt_session("s-orph").await.unwrap();
    manager
        .session_state("s-orph")
        .await
        .expect("the adopted orphan is queryable");
    assert_eq!(registry.binding("s-orph").unwrap().as_str(), "c1");
    assert!(driver.destroyed_ids().is_empty());
}

#[tokio::test]
async fn an_orphan_unadopted_past_the_ttl_is_killed() {
    let dir = tempfile::tempdir().unwrap();
    let (store, driver, registry, manager) = reconciled_orphan(&dir).await;

    let reaper = IdleReaper::spawn(
        Arc::clone(&manager),
        Arc::clone(&registry),
        ReaperConfig {
            orphan_ttl: Some(Duration::from_millis(40)),
            poll: Duration::from_millis(10),
            ..ReaperConfig::default()
        },
    );
    // The orphan's container is destroyed once its window lapses.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while !driver.destroyed_ids().contains(&"c1".to_owned()) {
        assert!(
            tokio::time::Instant::now() < deadline,
            "the orphan was never reaped"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    reaper.stop().await;

    // Kill-equivalence: a Killed transition whose reason names the TTL,
    // the session kept queryable in the store, the binding dropped.
    let meta = store.read_meta("s-orph").unwrap();
    assert_eq!(meta.state, SessionState::Killed);
    let reason = decode(&store.events_after("s-orph", 0).unwrap())
        .iter()
        .find_map(|e| match e {
            Event::SessionState(s) if s.state == SessionState::Killed => s.reason.clone(),
            _ => None,
        })
        .expect("a killed transition is recorded");
    assert!(
        reason.contains("orphan_ttl_s"),
        "the reason names the TTL: {reason}"
    );
    assert_eq!(registry.binding("s-orph"), None, "the binding is dropped");
}

#[tokio::test]
async fn an_adopted_orphan_is_never_reaped() {
    let dir = tempfile::tempdir().unwrap();
    let (store, driver, registry, manager) = reconciled_orphan(&dir).await;

    // An embedder adopts before the window lapses; the orphan now has a
    // live task, so the single-winner claim makes the reaper stand down.
    manager.adopt_session("s-orph").await.unwrap();
    manager.session_state("s-orph").await.unwrap();

    let reaper = IdleReaper::spawn(
        Arc::clone(&manager),
        Arc::clone(&registry),
        ReaperConfig {
            orphan_ttl: Some(Duration::from_millis(20)),
            poll: Duration::from_millis(5),
            ..ReaperConfig::default()
        },
    );
    // Many windows pass; none may fire against the adopted session.
    tokio::time::sleep(Duration::from_millis(200)).await;
    reaper.stop().await;

    assert!(
        driver.destroyed_ids().is_empty(),
        "an adopted session is never reaped"
    );
    manager
        .session_state("s-orph")
        .await
        .expect("the session stays live");
    assert_ne!(
        store.read_meta("s-orph").unwrap().state,
        SessionState::Killed
    );
}

#[tokio::test]
async fn a_reaped_orphan_makes_a_later_adopt_fail_as_killed() {
    let dir = tempfile::tempdir().unwrap();
    let (_store, driver, registry, manager) = reconciled_orphan(&dir).await;

    let reaper = IdleReaper::spawn(
        Arc::clone(&manager),
        Arc::clone(&registry),
        ReaperConfig {
            orphan_ttl: Some(Duration::from_millis(40)),
            poll: Duration::from_millis(10),
            ..ReaperConfig::default()
        },
    );
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while !driver.destroyed_ids().contains(&"c1".to_owned()) {
        assert!(
            tokio::time::Instant::now() < deadline,
            "the orphan was never reaped"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    // Stopping the reaper drains its current poll, so the killed task has
    // been forgotten before we adopt.
    reaper.stop().await;

    let err = manager.adopt_session("s-orph").await.unwrap_err();
    assert!(matches!(err, SessionError::Killed { .. }), "got {err:?}");
}

#[tokio::test]
async fn an_orphan_is_never_destroyed_without_a_ttl() {
    let dir = tempfile::tempdir().unwrap();
    let (store, driver, registry, manager) = reconciled_orphan(&dir).await;

    let reaper = IdleReaper::spawn(
        Arc::clone(&manager),
        Arc::clone(&registry),
        ReaperConfig {
            orphan_ttl: None,
            poll: Duration::from_millis(5),
            ..ReaperConfig::default()
        },
    );
    tokio::time::sleep(Duration::from_millis(200)).await;
    reaper.stop().await;

    assert!(
        driver.destroyed_ids().is_empty(),
        "no ttl means orphans are never destroyed"
    );
    assert_eq!(
        store.read_meta("s-orph").unwrap().state,
        SessionState::Orphaned
    );
}

/// A manager over the store, wired to a sandbox runner on the registry.
fn manager_over(store: &Arc<FsStore>, registry: &Arc<SandboxRegistry>) -> SessionManager {
    SessionManager::new(
        Arc::clone(store) as Arc<dyn Store>,
        Arc::new(EventHub::default()),
        Arc::new(SessionSandboxRunner::new(Arc::clone(registry))),
        ManagerConfig::default(),
    )
}

#[tokio::test]
async fn reconciliation_never_crosses_state_dirs_sharing_a_session_id() {
    // Two deployments on one docker daemon, each holding a session "s1":
    // each reconcile pass must bind only its own container and leave the
    // other deployment's alone.
    let dir_a = tempfile::tempdir().unwrap();
    let dir_b = tempfile::tempdir().unwrap();
    let store_a = Arc::new(FsStore::open(dir_a.path()).unwrap());
    let store_b = Arc::new(FsStore::open(dir_b.path()).unwrap());
    store_a
        .create_bare("s1", &stored_meta(SessionState::Running, None))
        .unwrap();
    store_b
        .create_bare("s1", &stored_meta(SessionState::Running, None))
        .unwrap();

    let driver = Arc::new(FakeDriver::new());
    let digest_a = DeploymentScope::resolve(dir_a.path()).digest;
    let digest_b = DeploymentScope::resolve(dir_b.path()).digest;
    assert_ne!(digest_a, digest_b);
    *driver.listing.lock().unwrap() = vec![
        labeled("c-a", Some("s1"), &digest_a),
        labeled("c-b", Some("s1"), &digest_b),
    ];

    let registry_a = registry_for(&driver, dir_a.path());
    let orphaned = manager_over(&store_a, &registry_a)
        .reconcile_orphans(&registry_a)
        .await
        .unwrap();
    assert_eq!(orphaned, vec!["s1".to_owned()]);
    assert_eq!(registry_a.binding("s1").unwrap().as_str(), "c-a");

    let registry_b = registry_for(&driver, dir_b.path());
    let orphaned = manager_over(&store_b, &registry_b)
        .reconcile_orphans(&registry_b)
        .await
        .unwrap();
    assert_eq!(orphaned, vec!["s1".to_owned()]);
    assert_eq!(registry_b.binding("s1").unwrap().as_str(), "c-b");
    assert!(driver.destroyed_ids().is_empty(), "nothing was destroyed");
}

#[tokio::test]
async fn a_pre_scheme_container_needs_the_store_and_a_matching_mount() {
    let dir = tempfile::tempdir().unwrap();
    let foreign = tempfile::tempdir().unwrap();
    let store = Arc::new(FsStore::open(dir.path()).unwrap());
    store
        .create_bare("s-mine", &stored_meta(SessionState::Running, None))
        .unwrap();
    store
        .create_bare("s-alien", &stored_meta(SessionState::Running, None))
        .unwrap();

    let mine_ws = dir.path().join("sessions/s-mine/workspace");
    std::fs::create_dir_all(&mine_ws).unwrap();
    let alien_ws = foreign.path().join("sessions/s-alien/workspace");
    std::fs::create_dir_all(&alien_ws).unwrap();

    let driver = Arc::new(FakeDriver::new());
    *driver.listing.lock().unwrap() = vec![
        // Store holds the sid and a mount source resolves into this
        // deployment's session dir: matched.
        pre_scheme("c-mine", "s-mine", &[&mine_ws]),
        // Store holds the sid, but every mount source resolves into a
        // foreign state dir: never touched.
        pre_scheme("c-alien", "s-alien", &[&alien_ws]),
        // The mount source no longer exists (the session was deleted
        // from the store, its directory with it): proves nothing, never
        // touched.
        pre_scheme(
            "c-ghost",
            "s-ghost",
            &[&dir.path().join("sessions/s-ghost/workspace")],
        ),
    ];

    let registry = registry_for(&driver, dir.path());
    let orphaned = manager_over(&store, &registry)
        .reconcile_orphans(&registry)
        .await
        .unwrap();
    assert_eq!(orphaned, vec!["s-mine".to_owned()]);
    assert_eq!(registry.binding("s-mine").unwrap().as_str(), "c-mine");
    assert_eq!(registry.binding("s-alien"), None);
    assert_eq!(registry.binding("s-ghost"), None);
    assert_eq!(
        store.read_meta("s-alien").unwrap().state,
        SessionState::Running,
        "the foreign pre-scheme container never orphaned the session"
    );
    assert!(driver.destroyed_ids().is_empty());
}

/// What a killed process leaves of its logins and queries goes at the next
/// start. The containers of sessions and of other state directories stay.
#[tokio::test]
async fn recovery_removes_leftover_login_and_query_sandboxes() {
    let dir = tempfile::tempdir().unwrap();
    let other = tempfile::tempdir().unwrap();
    let store = FsStore::open(dir.path()).unwrap();
    store
        .create_bare("s-run", &stored_meta(SessionState::Running, None))
        .unwrap();
    for left in ["login/login-1", "query/query-1"] {
        std::fs::create_dir_all(dir.path().join(left)).unwrap();
    }

    let driver = Arc::new(FakeDriver::new());
    let mine = DeploymentScope::resolve(dir.path()).digest;
    let foreign = DeploymentScope::resolve(other.path()).digest;
    *driver.listing.lock().unwrap() = vec![
        labeled("c-run", Some("s-run"), &mine),
        labeled("c-ghost", Some("s-ghost"), &mine),
    ];
    *driver.disposable.lock().unwrap() = vec![
        ("ctx.login", labeled("c-login", Some("login-1"), &mine)),
        ("ctx.query", labeled("c-query", Some("query-1"), &mine)),
        ("ctx.query", labeled("c-foreign", Some("query-2"), &foreign)),
        (
            "ctx.login",
            pre_scheme("c-unowned", "login-3", &[&dir.path().join("login")]),
        ),
        ("ctx.other", labeled("c-other", None, &mine)),
    ];
    let config = Config {
        state_dir: dir.path().to_owned(),
        ..Config::default()
    };
    let ctx = Ctx::builder()
        .config(config)
        .driver(Arc::clone(&driver) as Arc<dyn SandboxDriver>)
        .build()
        .await
        .unwrap();

    assert_eq!(ctx.recover().await.unwrap(), ["s-run"]);
    assert_eq!(driver.destroyed_ids(), ["c-login", "c-query"]);
    assert_eq!(ctx.registry().binding("s-run").unwrap().as_str(), "c-run");
    assert!(!dir.path().join("login").exists());
    assert!(!dir.path().join("query").exists());
}

/// A turn that hits a rate limit reporting no reset.
fn no_reset_limit(session: &str) -> String {
    lines(&[
        session_line(session),
        rate_limit_line(None, "usage limit reached"),
        EXIT_FAILED.to_owned(),
    ])
}

/// A stored session in `state` whose root agent sits out a rate-limit
/// wait due at `due_ms`, charged 500 s of a 700 s total, three backoff
/// steps in.
fn waiting_meta(state: SessionState, due_ms: i64) -> SessionMeta {
    let mut meta = stored_meta(state, Some("es-wait"));
    let row = meta.agents.get_mut("a1").unwrap();
    row.retry = Some(RetryMeta {
        kind: "rate_limit".to_owned(),
        due_ms,
        charged_s: 500,
        undelivered: 0,
        nudge: None,
    });
    row.rate_waited_s = 700;
    row.rate_backoff = 3;
    meta
}

fn warnings(events: &[Event]) -> Vec<&str> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::Log(l) if l.level == "warn" => Some(l.message.as_str()),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn a_daemon_restart_mid_wait_re_arms_the_retry_at_its_due_time() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(FsStore::open(dir.path()).unwrap());

    // The first daemon: the limit reports no reset, so the agent waits
    // the first 60 s backoff step, recorded on its row.
    // Rate-limit waits pass at 20 ms per policy second.
    let config = ManagerConfig {
        rate_limit_unit: Duration::from_millis(20),
        state_dir: dir.path().to_owned(),
        ..ManagerConfig::default()
    };
    let before = ScriptEngine::new(&[no_reset_limit("es-wait")]);
    let first = manager_with_config(&store, &before, config.clone());
    let sid = first.create_session(create_spec("press on")).await.unwrap();
    let row = wait_root_row(&store, &sid, |row| row.retry.is_some()).await;
    let retry = row.retry.unwrap();
    assert_eq!(retry.kind, "rate_limit");
    assert_eq!(retry.charged_s, 60);
    assert_eq!((row.rate_waited_s, row.rate_backoff), (60, 1));
    drop(first);

    // The second daemon re-arms the recorded wait for its original due
    // time, and the nudge runs once it passes.
    let after = ScriptEngine::new(&[no_reset_limit("es-wait")]);
    let second = manager_with_config(&store, &after, config);
    second.adopt_session(&sid).await.unwrap();
    second.arm_retries(&sid).await.unwrap();
    wait_until(&store, &sid, |events| {
        events
            .iter()
            .any(|e| matches!(e, Event::TurnStarted(t) if t.nudge))
    })
    .await;
    assert!(now_unix_ms() >= retry.due_ms);
    let specs = after.specs();
    assert!(
        specs[0].prompt.contains("Continue the task"),
        "the retry resumes with the continuation nudge: {}",
        specs[0].prompt
    );
    assert_eq!(specs[0].engine_session.as_deref(), Some("es-wait"));
    assert_eq!(before.specs().len(), 1, "the old daemon never retried");

    // The budget and the step survived the restart: the next limit waits
    // the 120 s second step, charged on top of the first wait.
    let row = wait_root_row(&store, &sid, |row| row.rate_backoff == 2).await;
    assert_eq!(row.rate_waited_s, 180);
    assert_eq!(row.retry.as_ref().map(|r| r.charged_s), Some(120));
}

#[tokio::test]
async fn adoption_restores_a_retry_unarmed_and_an_overdue_one_fires_once_armed() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(FsStore::open(dir.path()).unwrap());
    store
        .create_bare(
            "s-due",
            &waiting_meta(SessionState::Running, now_unix_ms() - 5_000),
        )
        .unwrap();
    let engine = ScriptEngine::new(&[lines(&[final_line("caught up"), EXIT_OK.to_owned()])]);
    let manager = manager_with(&store, dir.path(), &engine);

    manager.adopt_session("s-due").await.unwrap();
    manager.session_state("s-due").await.unwrap();
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(engine.specs().is_empty(), "adoption alone arms nothing");

    manager.arm_retries("s-due").await.unwrap();
    wait_state(&store, "s-due", SessionState::Completed).await;
    let specs = engine.specs();
    assert_eq!(specs.len(), 1);
    assert!(specs[0].prompt.contains("Continue the task"));
    assert_eq!(specs[0].engine_session.as_deref(), Some("es-wait"));
    // The completed turn cleared the record and reset the counters.
    let row = store.read_meta("s-due").unwrap().agents["a1"].clone();
    assert_eq!(row.retry, None);
    assert_eq!((row.rate_waited_s, row.rate_backoff), (0, 0));
}

/// An earlier release reported such a session as completed.
#[tokio::test]
async fn a_completed_session_with_a_stored_retry_runs_until_the_retry_is_through() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(FsStore::open(dir.path()).unwrap());
    let mut meta = waiting_meta(SessionState::Completed, now_unix_ms() - 5_000);
    let mut child = meta.agents["a1"].clone();
    child.parent_id = Some("a1".to_owned());
    child.depth = 1;
    meta.agents.insert("a2".to_owned(), child);
    let root = meta.agents.get_mut("a1").unwrap();
    root.retry = None;
    root.status = Some(AgentStatus::Completed);
    store.create_bare("s-early", &meta).unwrap();
    let done = lines(&[final_line("done"), EXIT_OK.to_owned()]);
    let engine = ScriptEngine::new(&[done.clone(), done]);
    let manager = manager_with(&store, dir.path(), &engine);
    manager.adopt_session("s-early").await.unwrap();
    manager.arm_retries("s-early").await.unwrap();
    let events = wait_state(&store, "s-early", SessionState::Completed).await;
    let running = events
        .iter()
        .position(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Running));
    let turn = events
        .iter()
        .position(|e| matches!(e, Event::TurnStarted(_)));
    assert!(running.unwrap() < turn.unwrap());
    assert_eq!(engine.specs().len(), 2, "the child and its notice");
}

#[tokio::test]
async fn a_restored_retry_on_a_spent_cap_finishes_the_agent() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(FsStore::open(dir.path()).unwrap());
    let mut meta = waiting_meta(SessionState::Running, now_unix_ms() - 5_000);
    meta.config.caps = Some(Caps {
        max_turns_per_agent: Some(1),
        ..Caps::default()
    });
    meta.agents.get_mut("a1").unwrap().turns_used = 1;
    store.create_bare("s-spent", &meta).unwrap();
    let engine = ScriptEngine::new(&[]);
    let manager = manager_with(&store, dir.path(), &engine);
    manager.adopt_session("s-spent").await.unwrap();
    manager.arm_retries("s-spent").await.unwrap();
    wait_state(&store, "s-spent", SessionState::Failed).await;
    let row = store.read_meta("s-spent").unwrap().agents["a1"].clone();
    assert_eq!(row.status, Some(AgentStatus::CapExceeded));
    assert_eq!(row.retry, None);
    assert!(engine.specs().is_empty());
}

#[tokio::test]
async fn an_interrupt_refunds_a_cut_wait_to_the_counter_its_kind_charged() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(FsStore::open(dir.path()).unwrap());
    let engine = ScriptEngine::new(&[]);
    let manager = manager_with(&store, dir.path(), &engine);

    // Both counters hold charges; the cut 500 s wait goes back only to
    // the counter of its own kind, and neither step is refunded. Not yet
    // armed, the restored retry is still the pending one.
    for (kind, after) in [
        ("rate_limit", (200, 3, 900, 2)),
        ("overload", (700, 3, 400, 2)),
    ] {
        let mut meta = waiting_meta(SessionState::Running, now_unix_ms() + 60_000);
        let row = meta.agents.get_mut("a1").unwrap();
        row.retry.as_mut().unwrap().kind = kind.to_owned();
        row.overload_waited_s = 900;
        row.overload_backoff = 2;
        let sid = format!("s-{kind}");
        store.create_bare(&sid, &meta).unwrap();
        manager.adopt_session(&sid).await.unwrap();

        manager.interrupt(&sid, None).await.unwrap();
        let events = wait_state(&store, &sid, SessionState::WaitingInput).await;
        assert_eq!(interrupts(&events), vec!["a1"]);
        let row = store.read_meta(&sid).unwrap().agents["a1"].clone();
        assert_eq!(row.retry, None);
        assert_eq!(
            (
                row.rate_waited_s,
                row.rate_backoff,
                row.overload_waited_s,
                row.overload_backoff
            ),
            after,
            "{kind}"
        );
        manager.arm_retries(&sid).await.unwrap();
    }
    assert!(engine.specs().is_empty());
}

#[tokio::test]
async fn a_send_to_an_adopted_session_waits_behind_its_restored_retry() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(FsStore::open(dir.path()).unwrap());
    store
        .create_bare(
            "s-held",
            &waiting_meta(SessionState::Running, now_unix_ms() - 5_000),
        )
        .unwrap();
    let engine = ScriptEngine::new(&[
        lines(&[final_line("nudged"), EXIT_OK.to_owned()]),
        lines(&[final_line("answered"), EXIT_OK.to_owned()]),
    ]);
    let manager = manager_with(&store, dir.path(), &engine);

    // Adopted, the overdue retry is unarmed but still holds the queue.
    manager.adopt_session("s-held").await.unwrap();
    manager
        .send("s-held", None, "and this", None, None, None, true, false)
        .await
        .unwrap();
    assert!(engine.specs().is_empty(), "the send waits behind the retry");

    manager.arm_retries("s-held").await.unwrap();
    wait_state(&store, "s-held", SessionState::Completed).await;
    let specs = engine.specs();
    assert_eq!(specs.len(), 2);
    assert!(specs[0].prompt.contains("Continue the task"));
    assert_eq!(specs[1].prompt, "and this");
}

#[tokio::test]
async fn adoption_drops_a_retry_of_an_unknown_kind_or_on_a_finished_agent_with_a_warning() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(FsStore::open(dir.path()).unwrap());
    let mut meta = waiting_meta(SessionState::Running, now_unix_ms() - 5_000);
    let mut child = meta.agents["a1"].clone();
    child.parent_id = Some("a1".to_owned());
    child.depth = 1;
    child.status = Some(AgentStatus::Failed);
    meta.agents.insert("a2".to_owned(), child);
    meta.agents
        .get_mut("a1")
        .unwrap()
        .retry
        .as_mut()
        .unwrap()
        .kind = "capacity".to_owned();
    store.create_bare("s-drop", &meta).unwrap();
    let engine = ScriptEngine::new(&[]);
    let manager = manager_with(&store, dir.path(), &engine);

    manager.adopt_session("s-drop").await.unwrap();
    let events = wait_until(&store, "s-drop", |events| warnings(events).len() == 2).await;
    assert_eq!(
        warnings(&events),
        vec![
            "agent a1: pending retry of unknown kind capacity dropped",
            "agent a2: pending retry dropped: the agent runs no turns",
        ]
    );
    // The warnings precede the meta write; a command the task answers
    // runs only after `adopt` has.
    manager.session_state("s-drop").await.unwrap();
    let stored = store.read_meta("s-drop").unwrap();
    assert_eq!(stored.agents["a1"].retry, None);
    assert_eq!(
        (
            stored.agents["a1"].rate_waited_s,
            stored.agents["a1"].rate_backoff
        ),
        (700, 3),
        "the live agent keeps its wait accounting"
    );
    assert_eq!(stored.agents["a2"].retry, None);
    assert_eq!(
        (
            stored.agents["a2"].rate_waited_s,
            stored.agents["a2"].rate_backoff
        ),
        (700, 3),
        "a finished agent keeps its wait accounting for a revival"
    );

    manager.arm_retries("s-drop").await.unwrap();
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(engine.specs().is_empty(), "a dropped retry never fires");
}
