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
use ctx::wire::{AgentStatus, Caps, EngineDeathPolicy, Event, Policies, SessionState, StopCause};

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
                ..AgentMeta::default()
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
    let meta = store.read_meta("s-run").unwrap();
    assert_eq!(meta.state, SessionState::Orphaned);
    assert_eq!(meta.stop_cause, Some(StopCause::Orphaned));
    let log = Arc::clone(&store);
    let last = tokio::task::spawn_blocking(move || log.last_seq("s-run").unwrap())
        .await
        .unwrap();
    assert_eq!(meta.applied_seq, last);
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
            && s.stop_cause == Some(StopCause::Orphaned) && s.reason.is_some())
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
    let events = wait_state(&store, "s-cap", SessionState::Failed).await;
    assert!(events.iter().any(|e| matches!(e, Event::AgentFinished(f)
        if f.agent_id == "a1" && f.status == AgentStatus::CapExceeded
            && f.stop_cause == Some(StopCause::CapExceeded))));
    assert!(engine.specs().is_empty(), "no engine turn may run");
    let meta = store.read_meta("s-cap").unwrap();
    assert_eq!(meta.stop_cause, Some(StopCause::CapExceeded));
    assert_eq!(meta.agents["a1"].stop_cause, meta.stop_cause);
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
    assert_eq!(meta.stop_cause, Some(StopCause::Interrupted));
    assert_eq!(meta.agents["a1"].stop_cause, meta.stop_cause);
    let log = Arc::clone(&store);
    let last = tokio::task::spawn_blocking(move || log.last_seq("s-orph").unwrap())
        .await
        .unwrap();
    assert_eq!(meta.applied_seq, last);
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

async fn restart_with_survivor(dir: &Path, sid: &str) -> Ctx {
    let driver = Arc::new(FakeDriver::new());
    let path = dir.to_owned();
    let digest = tokio::task::spawn_blocking(move || DeploymentScope::resolve(&path).digest)
        .await
        .unwrap();
    driver
        .listing
        .lock()
        .unwrap()
        .push(labeled("survivor", Some(sid), &digest));
    Ctx::builder()
        .config(Config {
            state_dir: dir.to_owned(),
            ..Config::default()
        })
        .driver(driver)
        .build()
        .await
        .unwrap()
}

#[tokio::test]
async fn zero_turn_cap_recovers_before_the_first_projection() {
    let rig = tokio::task::spawn_blocking(|| common_fake::rig_fault(&[]))
        .await
        .unwrap();
    rig.fault
        .crash_after_append(|e| matches!(e, Event::AgentFinished(_)));
    let mut spec = create_spec("never run");
    spec.caps = Some(Caps {
        max_turns_per_agent: Some(0),
        ..Caps::default()
    });
    let sid = rig.manager.create_session(spec).await.unwrap();
    rig.fault.wait_for_crash().await;
    rig.manager.session_state(&sid).await.unwrap();
    assert!(rig.engine.specs().is_empty());
    let dir = rig.dir;
    drop(rig.manager);
    drop(rig.harness);
    check_cap_restart(dir.path(), sid).await;
}

#[tokio::test]
async fn newer_cap_finish_supersedes_an_orphan() {
    let rig = tokio::task::spawn_blocking(|| {
        let rig = common_fake::rig_fault(&[]);
        let mut meta = stored_meta(SessionState::Orphaned, Some("old"));
        meta.config.caps = Some(Caps {
            max_turns_per_agent: Some(1),
            ..Caps::default()
        });
        meta.agents.get_mut("a1").unwrap().turns_used = 1;
        meta.stop_cause = Some(StopCause::Orphaned);
        rig.store.create_bare("s-cap", &meta).unwrap();
        meta.applied_seq = rig
            .store
            .append_event(
                "s-cap",
                &Event::SessionState(ctx::wire::SessionStateChange {
                    state: meta.state,
                    stop_cause: meta.stop_cause,
                    reason: None,
                }),
            )
            .unwrap()
            .seq;
        rig.store.write_meta("s-cap", &meta).unwrap();
        rig
    })
    .await
    .unwrap();
    rig.manager.adopt_session("s-cap").await.unwrap();
    rig.fault
        .crash_after_append(|e| matches!(e, Event::AgentFinished(_)));
    let _ = rig
        .manager
        .send("s-cap", None, "again", None, None, None, true, false)
        .await;
    rig.fault.wait_for_crash().await;
    rig.manager.session_state("s-cap").await.unwrap();
    assert!(rig.engine.specs().is_empty());
    let dir = rig.dir;
    drop(rig.manager);
    drop(rig.harness);
    check_cap_restart(dir.path(), "s-cap".to_owned()).await;
}

async fn check_cap_restart(dir: &Path, sid: String) {
    let ctx = restart_with_survivor(dir, &sid).await;
    assert!(ctx.recover().await.unwrap().is_empty());
    assert!(ctx.recover().await.unwrap().is_empty());
    assert_eq!(ctx.registry().binding(&sid).unwrap().as_str(), "survivor");
    let store = ctx.store();
    tokio::task::spawn_blocking(move || {
        let meta = store.read_meta(&sid).unwrap();
        let cause = Some(StopCause::CapExceeded);
        assert_eq!((meta.state, meta.stop_cause), (SessionState::Failed, cause));
        assert_eq!(meta.agents["a1"].status, Some(AgentStatus::CapExceeded));
        let events = decode(&store.events_after(&sid, 0).unwrap());
        let failures = events
            .iter()
            .filter(|e| matches!(e, Event::SessionState(s) if s.stop_cause == cause));
        assert_eq!(failures.count(), 1);
    })
    .await
    .unwrap();
    ctx.shutdown().await;
}

#[tokio::test]
async fn corrupt_archive_does_not_block_healthy_recovery() {
    let dir = tokio::task::spawn_blocking(|| {
        let dir = tempfile::tempdir().unwrap();
        let store = FsStore::open(dir.path()).unwrap();
        let mut meta = stored_meta(SessionState::Failed, None);
        meta.applied_seq = 1;
        store.create_bare("archive", &meta).unwrap();
        let event = Event::Log(ctx::wire::Log {
            level: "info".into(),
            message: "old".into(),
        });
        for _ in 0..3 {
            store.append_event("archive", &event).unwrap();
        }
        let path = dir.path().join("sessions/archive/events.jsonl");
        let data = std::fs::read_to_string(&path).unwrap();
        let mut lines: Vec<_> = data.lines().collect();
        lines[1] = "broken";
        std::fs::write(path, lines.join("\n") + "\n").unwrap();
        store
            .create_bare("healthy", &stored_meta(SessionState::Running, None))
            .unwrap();
        dir
    })
    .await
    .unwrap();
    let ctx = restart_with_survivor(dir.path(), "healthy").await;
    assert_eq!(ctx.recover().await.unwrap(), ["healthy"]);
    assert!(ctx.recover().await.unwrap().is_empty());
    ctx.shutdown().await;
}

#[tokio::test]
async fn large_archive_replays_only_the_unapplied_suffix() {
    use std::io::Write;
    const COUNT: u64 = 8192;
    let dir = tokio::task::spawn_blocking(|| {
        let dir = tempfile::tempdir().unwrap();
        let store = FsStore::open(dir.path()).unwrap();
        let mut meta = stored_meta(SessionState::Running, Some("old"));
        meta.applied_seq = COUNT;
        store.create_bare("archive", &meta).unwrap();
        let path = dir.path().join("sessions/archive/events.jsonl");
        let mut file = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
        let event = Event::Log(ctx::wire::Log {
            level: "info".into(),
            message: "x".repeat(1024),
        });
        for seq in 1..=COUNT {
            serde_json::to_writer(
                &mut file,
                &ctx::wire::EventFrame::new("archive", seq, &event).unwrap(),
            )
            .unwrap();
            writeln!(file).unwrap();
        }
        file.flush().unwrap();
        store
            .append_event(
                "archive",
                &Event::Usage(ctx::wire::Usage {
                    agent_id: "a1".into(),
                    cost_usd: Some(0.5),
                    input_tokens: 1,
                    output_tokens: 1,
                    cached_input_tokens: None,
                }),
            )
            .unwrap();
        store
            .append_event(
                "archive",
                &Event::AgentFinished(ctx::wire::AgentFinished {
                    agent_id: "a1".into(),
                    status: AgentStatus::Failed,
                    stop_cause: Some(StopCause::Refusal),
                    message: Some("x".repeat(20000)),
                }),
            )
            .unwrap();
        dir
    })
    .await
    .unwrap();
    let ctx = restart_with_survivor(dir.path(), "archive").await;
    assert!(ctx.recover().await.unwrap().is_empty());
    assert!(ctx.recover().await.unwrap().is_empty());
    let store = ctx.store();
    tokio::task::spawn_blocking(move || {
        let meta = store.read_meta("archive").unwrap();
        assert_eq!(meta.applied_seq, COUNT + 3);
        assert_eq!(meta.stop_cause, Some(StopCause::Refusal));
        assert_eq!(meta.agents["a1"].spent_usd.to_bits(), 0.5_f64.to_bits());
    })
    .await
    .unwrap();
    ctx.shutdown().await;
}

#[tokio::test]
async fn recovery_requires_a_current_result_and_no_live_children() {
    let dir = tokio::task::spawn_blocking(|| {
        let dir = tempfile::tempdir().unwrap();
        let store = FsStore::open(dir.path()).unwrap();
        for sid in ["missing-result", "live-child"] {
            let mut meta = stored_meta(SessionState::Running, Some("old"));
            meta.applied_seq = 1;
            store.create_bare(sid, &meta).unwrap();
            let result = Event::SessionResult(ctx::wire::SessionResult {
                text: "old".into(),
                structured: None,
            });
            store.append_event(sid, &result).unwrap();
            store
                .append_event(
                    sid,
                    &Event::SessionState(ctx::wire::SessionStateChange {
                        state: SessionState::Running,
                        stop_cause: None,
                        reason: None,
                    }),
                )
                .unwrap();
            let (status, cause) = if sid == "live-child" {
                let start = Event::AgentStarted(ctx::wire::AgentStarted {
                    agent_id: "a2".into(),
                    parent_id: Some("a1".into()),
                    engine: "fake".into(),
                    model: Some("fake-1".into()),
                    source: ctx::wire::AgentSource::Ctx,
                    depth: 1,
                    effort: None,
                    name: None,
                    definition: None,
                    phase_index: None,
                    phase_title: None,
                });
                store.append_event(sid, &start).unwrap();
                (AgentStatus::Failed, StopCause::Refusal)
            } else {
                (AgentStatus::Completed, StopCause::Completed)
            };
            store
                .append_event(
                    sid,
                    &Event::AgentFinished(ctx::wire::AgentFinished {
                        agent_id: "a1".into(),
                        status,
                        stop_cause: Some(cause),
                        message: None,
                    }),
                )
                .unwrap();
        }
        dir
    })
    .await
    .unwrap();
    let ctx = restart_with_survivor(dir.path(), "live-child").await;
    assert_eq!(ctx.recover().await.unwrap(), ["live-child"]);
    assert!(ctx.recover().await.unwrap().is_empty());
    let store = ctx.store();
    tokio::task::spawn_blocking(move || {
        let missing = store.read_meta("missing-result").unwrap();
        assert_eq!(
            (missing.state, missing.stop_cause),
            (SessionState::Running, None)
        );
        assert_eq!(missing.applied_seq, 3);
        let orphan = store.read_meta("live-child").unwrap();
        assert_eq!(orphan.state, SessionState::Orphaned);
        assert_eq!(orphan.agents["a2"].parent_id.as_deref(), Some("a1"));
        assert_eq!(orphan.agents["a2"].status, None);
    })
    .await
    .unwrap();
    ctx.shutdown().await;
}

async fn corrupt_session() -> tempfile::TempDir {
    tokio::task::spawn_blocking(|| {
        let dir = tempfile::tempdir().unwrap();
        let store = FsStore::open(dir.path()).unwrap();
        let mut meta = stored_meta(SessionState::Running, None);
        meta.applied_seq = 1;
        store.create_bare("broken", &meta).unwrap();
        let event = Event::Log(ctx::wire::Log {
            level: "info".into(),
            message: "start".into(),
        });
        let frame = store.append_event("broken", &event).unwrap();
        let line = serde_json::to_string(&frame).unwrap();
        std::fs::write(
            dir.path().join("sessions/broken/events.jsonl"),
            format!("{line}\nbroken\nbroken\n"),
        )
        .unwrap();
        dir
    })
    .await
    .unwrap()
}

#[tokio::test]
async fn recovery_keeps_the_binding_of_a_corrupt_session() {
    let dir = corrupt_session().await;
    let ctx = restart_with_survivor(dir.path(), "broken").await;
    assert!(ctx.recover().await.unwrap().is_empty());
    assert_eq!(
        ctx.registry().binding("broken").unwrap().as_str(),
        "survivor"
    );
    ctx.shutdown().await;
}

#[tokio::test]
async fn recovery_kill_commits_before_reading_a_damaged_log() {
    check_damaged_kill(corrupt_session().await).await;
}

#[tokio::test]
async fn boundary_legacy_kill() {
    let dir = corrupt_session().await;
    let path = dir.path().join("sessions/broken/meta.json");
    let mut data: serde_json::Value =
        serde_json::from_slice(&tokio::fs::read(&path).await.unwrap()).unwrap();
    data.as_object_mut().unwrap().remove("applied_seq").unwrap();
    tokio::fs::write(path, serde_json::to_vec(&data).unwrap())
        .await
        .unwrap();
    check_damaged_kill(dir).await;
}

async fn check_damaged_kill(dir: tempfile::TempDir) {
    let ctx = restart_with_survivor(dir.path(), "broken").await;
    ctx.manager()
        .kill_with_reason("broken", "stop here")
        .await
        .unwrap();
    let store = ctx.store();
    tokio::task::spawn_blocking(move || {
        let meta = store.read_meta("broken").unwrap();
        assert_eq!(meta.state, SessionState::Killed);
        assert_eq!(meta.ending.as_deref(), Some("stop here"));
    })
    .await
    .unwrap();
    ctx.shutdown().await;
}

async fn revive_child(crash_on_start: bool) -> (common_fake::FaultRig, String) {
    let rig = tokio::task::spawn_blocking(|| {
        let rig = common_fake::rig_fault(&[common_fake::long_turn()]);
        let mut meta = stored_meta(SessionState::Completed, Some("root"));
        meta.stop_cause = Some(StopCause::Completed);
        let root = meta.agents.get_mut("a1").unwrap();
        root.status = Some(AgentStatus::Completed);
        root.stop_cause = meta.stop_cause;
        let mut child = root.clone();
        child.parent_id = Some("a1".into());
        child.depth = 1;
        child.engine_sessions.clear();
        meta.agents.insert("a2".into(), child);
        rig.store.create_bare("tree", &meta).unwrap();
        for id in ["a2", "a1"] {
            let finish = Event::AgentFinished(ctx::wire::AgentFinished {
                agent_id: id.into(),
                status: AgentStatus::Completed,
                stop_cause: meta.stop_cause,
                message: None,
            });
            meta.applied_seq = rig.store.append_event("tree", &finish).unwrap().seq;
        }
        rig.store.write_meta("tree", &meta).unwrap();
        rig
    })
    .await
    .unwrap();
    let sid = String::from("tree");
    rig.manager.adopt_session(&sid).await.unwrap();
    if crash_on_start {
        rig.fault.crash_after_append(
            |e| matches!(e, Event::SessionState(s) if s.state == SessionState::Running),
        );
    }
    let sent = rig
        .manager
        .send(&sid, Some("a2"), "work", None, None, None, false, false)
        .await;
    if !crash_on_start {
        sent.unwrap();
        wait_until(&rig.store, &sid, |events| {
            events
                .iter()
                .any(|e| matches!(e, Event::TurnStarted(t) if t.agent_id == "a2"))
        })
        .await;
        rig.fault
            .crash_after_append(|e| matches!(e, Event::TurnInterrupted(_)));
        rig.manager.interrupt(&sid, Some("a2")).await.unwrap();
    }
    rig.fault.wait_for_crash().await;
    rig.manager.session_state(&sid).await.unwrap();
    (rig, sid)
}

#[tokio::test]
async fn recovery_settles_an_interrupted_revived_child() {
    let (rig, sid) = revive_child(false).await;
    let dir = rig.dir;
    drop(rig.manager);
    drop(rig.harness);
    let ctx = restart_with_survivor(dir.path(), &sid).await;
    assert!(ctx.recover().await.unwrap().is_empty());
    assert!(ctx.recover().await.unwrap().is_empty());
    let store = ctx.store();
    tokio::task::spawn_blocking(move || {
        let meta = store.read_meta(&sid).unwrap();
        assert_eq!(meta.state, SessionState::Completed);
        assert_eq!(meta.stop_cause, Some(StopCause::Completed));
        assert_eq!(meta.agents["a2"].status, None);
        assert_eq!(meta.applied_seq, store.last_seq(&sid).unwrap());
    })
    .await
    .unwrap();
    ctx.shutdown().await;
}

#[tokio::test]
async fn recovery_kills_a_revived_child_before_its_first_input_once() {
    let (rig, sid) = revive_child(true).await;
    drop(rig.manager);
    drop(rig.harness);
    let fault = common_fake::FaultStore::new(Arc::clone(&rig.store));
    fault.fail_next_suffix();
    fault.fail_once(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Killed));
    let manager = SessionManager::new(
        fault,
        Arc::new(EventHub::default()),
        Arc::new(LocalProcessRunner::new()),
        ManagerConfig::default(),
    );
    manager.kill(&sid).await.unwrap();
    let log = Arc::clone(&rig.store);
    let id = sid.clone();
    tokio::task::spawn_blocking(move || {
        let meta = log.read_meta(&id).unwrap();
        assert_eq!(meta.state, SessionState::Killed);
        assert!(meta.ending.is_some());
    })
    .await
    .unwrap();
    let manager = manager_with(&rig.store, rig.dir.path(), &rig.engine);
    manager.kill(&sid).await.unwrap();
    tokio::task::spawn_blocking(move || {
        let events = decode(&rig.store.events_after(&sid, 0).unwrap());
        let finishes: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                Event::AgentFinished(f) if f.agent_id == "a2" => Some(f.status),
                _ => None,
            })
            .collect();
        assert_eq!(finishes, [AgentStatus::Completed, AgentStatus::Killed]);
        let meta = rig.store.read_meta(&sid).unwrap();
        assert_eq!(meta.agents["a1"].status, Some(AgentStatus::Completed));
        assert_eq!(meta.agents["a2"].status, Some(AgentStatus::Killed));
        assert!(meta.ending.is_none());
        std::assert_matches!(events.last(), Some(Event::SessionState(s)) if s.state == SessionState::Killed);
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn adoption_handles_agent_ids_without_a_one_byte_prefix() {
    let rig = tokio::task::spawn_blocking(|| {
        let rig = common_fake::rig_fault(&[]);
        let mut meta = stored_meta(SessionState::Running, None);
        for id in ["", "\u{e9}2"] {
            let mut child = meta.agents["a1"].clone();
            child.parent_id = Some("a1".into());
            child.status = Some(AgentStatus::Completed);
            meta.agents.insert(id.into(), child);
        }
        rig.store.create_bare("ids", &meta).unwrap();
        rig
    })
    .await
    .unwrap();
    rig.manager.adopt_session("ids").await.unwrap();
    assert_eq!(rig.manager.list_agents("ids").await.unwrap().len(), 3);
}

#[tokio::test]
async fn recovery_refunds_an_engine_switch_and_keeps_undelivered_work() {
    let row = recover_switch("rate_limit", Some("second"), true).await;
    assert_eq!(row.engine, "second");
    assert_eq!(row.rate_waited_s, 200);
    assert_eq!(row.retry, None);
    assert_eq!(row.queue[0].text, "send again");
    assert_eq!(row.engine_marks.get("fake"), Some(&0));
}

#[tokio::test]
async fn recovery_replaces_a_failover_on_the_old_engine_with_an_immediate_retry() {
    let row = recover_switch("failover", Some("second"), false).await;
    assert_eq!(row.engine_marks.get("fake"), Some(&0));
    assert_eq!(row.rate_waited_s, 200);
    let retry = row.retry.unwrap();
    assert_eq!(retry.kind, "rate_limit");
    assert_eq!((retry.due_ms, retry.charged_s), (0, 0));
}

#[tokio::test]
async fn recovery_refunds_a_model_switch_out_of_overload() {
    let row = recover_switch("overload", None, false).await;
    assert_eq!(row.model, "fake-2");
    assert_eq!(row.overload_waited_s, 100);
    assert_eq!(row.rate_waited_s, 700);
    let retry = row.retry.unwrap();
    assert_eq!(retry.kind, "overload");
    assert_eq!((retry.due_ms, retry.charged_s), (0, 0));
}

async fn recover_switch(kind: &'static str, engine: Option<&str>, resend: bool) -> AgentMeta {
    let rig = tokio::task::spawn_blocking(move || {
        let rig = common_fake::rig_fault(&[]);
        let mut meta = waiting_meta(SessionState::Running, now_unix_ms() + 600_000);
        meta.config
            .profiles
            .insert("second".into(), "default".into());
        let row = meta.agents.get_mut("a1").unwrap();
        row.engine_sessions.clear();
        row.overload_waited_s = 600;
        let retry = row.retry.as_mut().unwrap();
        kind.clone_into(&mut retry.kind);
        if resend {
            retry.undelivered = 1;
            row.queue.push(ctx::store::QueuedInput {
                text: "send again".into(),
                ..Default::default()
            });
        }
        rig.store.create_bare("switch", &meta).unwrap();
        rig
    })
    .await
    .unwrap();
    let second = ScriptEngine::configured("second", &[], &[]);
    rig.manager.register_engine(second.clone());
    rig.manager.adopt_session("switch").await.unwrap();
    rig.fault
        .crash_after_append(|e| matches!(e, Event::AgentEngine(_) | Event::AgentModel(_)));
    rig.manager
        .run(
            "switch",
            None,
            vec![],
            Some("fake-2"),
            None,
            engine,
            true,
            false,
        )
        .await
        .unwrap();
    rig.fault.wait_for_crash().await;
    drop(rig.manager);
    drop(rig.harness);
    let manager = manager_with(&rig.store, rig.dir.path(), &rig.engine);
    manager.register_engine(second);
    manager.adopt_session("switch").await.unwrap();
    tokio::task::spawn_blocking(move || rig.store.read_meta("switch").unwrap().agents["a1"].clone())
        .await
        .unwrap()
}

#[tokio::test]
async fn recovery_replays_binding_changes_and_skips_injected_input() {
    let (dir, store) = tokio::task::spawn_blocking(|| {
        let dir = tempfile::tempdir().unwrap();
        let store = Arc::new(FsStore::open(dir.path()).unwrap());
        let mut meta = stored_meta(SessionState::Running, None);
        meta.config
            .profiles
            .insert("second".into(), "default".into());
        store.create_bare("binding", &meta).unwrap();
        for event in [
            Event::AgentEngine(ctx::wire::AgentEngine {
                agent_id: "a1".into(),
                engine: "second".into(),
                model: "start".into(),
                effort: None,
            }),
            Event::AgentModel(ctx::wire::AgentModel {
                agent_id: "a1".into(),
                model: "last".into(),
                effort: Some("high".into()),
            }),
            Event::AgentInput(ctx::wire::AgentInput {
                agent_id: "a1".into(),
                text: "already sent".into(),
                injected: true,
                ..ctx::wire::AgentInput::default()
            }),
        ] {
            store.append_event("binding", &event).unwrap();
        }
        (dir, store)
    })
    .await
    .unwrap();
    let manager = manager_with(&store, dir.path(), &ScriptEngine::new(&[]));
    manager.register_engine(ScriptEngine::configured("second", &[], &[]));
    manager.adopt_session("binding").await.unwrap();
    tokio::task::spawn_blocking(move || {
        let meta = store.read_meta("binding").unwrap();
        let row = &meta.agents["a1"];
        assert_eq!(row.engine, "second");
        assert_eq!(row.model, "last");
        assert_eq!(row.effort.as_deref(), Some("high"));
        assert!(row.queue.is_empty());
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn recovery_settles_only_idle_interrupted_children() {
    let (dir, store) = tokio::task::spawn_blocking(|| {
        let dir = tempfile::tempdir().unwrap();
        let store = Arc::new(FsStore::open(dir.path()).unwrap());
        for sid in ["waiting", "suspended", "queued", "active"] {
            let state = if sid == "waiting" {
                SessionState::WaitingInput
            } else {
                SessionState::Suspended
            };
            let mut meta = stored_meta(state, None);
            let root = meta.agents.get_mut("a1").unwrap();
            let mut child = root.clone();
            root.status = Some(AgentStatus::Completed);
            root.stop_cause = Some(StopCause::Completed);
            child.parent_id = Some("a1".into());
            child.depth = 1;
            meta.agents.insert("a2".into(), child);
            store.create_bare(sid, &meta).unwrap();
            store
                .append_event(
                    sid,
                    &Event::TurnInterrupted(ctx::wire::TurnInterrupted {
                        agent_id: "a2".into(),
                    }),
                )
                .unwrap();
            if sid == "queued" {
                store
                    .append_event(
                        sid,
                        &Event::AgentInput(ctx::wire::AgentInput {
                            agent_id: "a2".into(),
                            text: "again".into(),
                            ..ctx::wire::AgentInput::default()
                        }),
                    )
                    .unwrap();
            }
            if sid == "active" {
                store
                    .append_event(
                        sid,
                        &Event::TurnStarted(ctx::wire::TurnStarted {
                            agent_id: "a2".into(),
                            nudge: true,
                            inputs: None,
                        }),
                    )
                    .unwrap();
            }
        }
        (dir, store)
    })
    .await
    .unwrap();
    let manager = manager_with(&store, dir.path(), &ScriptEngine::new(&[]));
    for sid in ["waiting", "suspended", "queued", "active"] {
        manager.adopt_session(sid).await.unwrap();
        let state = manager.session_state(sid).await.unwrap();
        if matches!(sid, "queued" | "active") {
            assert_eq!(state, SessionState::Suspended);
        } else {
            assert_eq!(state, SessionState::Completed);
        }
    }
}

#[tokio::test]
async fn boundary_live_binding() {
    let (rig, driver, registry) = tokio::task::spawn_blocking(|| {
        let rig = common_fake::rig_fault(&[common_fake::long_turn()]);
        let driver = Arc::new(FakeDriver::new());
        let registry = registry_for(&driver, rig.dir.path());
        (rig, driver, registry)
    })
    .await
    .unwrap();
    let sid = rig
        .manager
        .create_session(create_spec("run"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    registry.bind(&sid, SandboxId::new("current"));
    let digest = &registry.scope().digest;
    driver
        .listing
        .lock()
        .unwrap()
        .push(labeled("old", Some(&sid), digest));
    assert!(
        rig.manager
            .reconcile_orphans(&registry)
            .await
            .unwrap()
            .is_empty()
    );
    assert_eq!(registry.binding(&sid).unwrap().as_str(), "current");
}

#[tokio::test]
async fn boundary_failure_with_live_child() {
    failed_tree(AgentStatus::Failed, StopCause::Refusal).await;
}

#[tokio::test]
async fn boundary_cap_with_live_child() {
    failed_tree(AgentStatus::CapExceeded, StopCause::CapExceeded).await;
}

async fn failed_tree(status: AgentStatus, cause: StopCause) {
    let rig = tokio::task::spawn_blocking(move || {
        let end = if status == AgentStatus::Failed {
            common_fake::exit_lines(ctx::engine::TurnEnd::Failed, Some(cause), false)
        } else {
            EXIT_OK.to_owned()
        };
        let root = lines(&[session_line("root"), common_fake::gate_line("end"), end]);
        common_fake::rig_fault(&[root, common_fake::long_turn()])
    })
    .await
    .unwrap();
    let mut spec = create_spec("run");
    if status == AgentStatus::CapExceeded {
        spec.caps = Some(Caps {
            max_turns_per_agent: Some(1),
            ..Caps::default()
        });
    }
    let sid = rig.manager.create_session(spec).await.unwrap();
    wait_state(&rig.store, &sid, SessionState::Running).await;
    rig.manager
        .spawn_agent(&sid, "a1", common_fake::spawn_spec("work"))
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| {
        events
            .iter()
            .any(|e| matches!(e, Event::TurnStarted(t) if t.agent_id == "a2"))
    })
    .await;
    if status == AgentStatus::CapExceeded {
        rig.manager
            .send(&sid, None, "more", None, None, None, true, false)
            .await
            .unwrap();
    }
    rig.fault
        .crash_after_append(|e| matches!(e, Event::AgentFinished(f) if f.agent_id == "a1"));
    rig.runner.open_gate("end");
    rig.fault.wait_for_crash().await;
    rig.manager.session_state(&sid).await.unwrap();
    let dir = rig.dir;
    drop(rig.manager);
    drop(rig.harness);
    let ctx = restart_with_survivor(dir.path(), &sid).await;
    assert_eq!(ctx.recover().await.unwrap(), std::slice::from_ref(&sid));
    assert!(ctx.recover().await.unwrap().is_empty());
    let store = ctx.store();
    tokio::task::spawn_blocking(move || {
        let meta = store.read_meta(&sid).unwrap();
        assert_eq!(meta.agents["a1"].status, Some(status));
        assert_eq!(meta.agents["a2"].status, None);
        let events = decode(&store.events_after(&sid, 0).unwrap());
        std::assert_matches!(events.as_slice(), [.., Event::AgentFinished(f), Event::SessionState(failed), Event::SessionState(orphan)]
            if f.status == status && failed.state == SessionState::Failed && failed.stop_cause == Some(cause) && orphan.state == SessionState::Orphaned);
    }).await.unwrap();
    ctx.shutdown().await;
}

#[tokio::test]
async fn boundary_interrupted_kill_with_durable_result() {
    interrupted_handoff_kill(Some(StopCause::ContextHandoff)).await;
}

#[tokio::test]
async fn boundary_interrupted_kill_with_metadata_only_handoff() {
    interrupted_handoff_kill(None).await;
}

async fn interrupted_handoff_kill(result_cause: Option<StopCause>) {
    let rig = tokio::task::spawn_blocking(move || {
        let rig = common_fake::rig_fault(&[]);
        let mut meta = stored_meta(SessionState::Running, Some("root"));
        meta.agents.get_mut("a1").unwrap().handoff_triggered = result_cause.is_none();
        rig.store.create_bare("result", &meta).unwrap();
        rig.store
            .append_record(
                "result",
                &Event::SessionResult(ctx::wire::SessionResult {
                    text: "answer".into(),
                    structured: None,
                }),
                ctx::store::EventDetails {
                    result_cause,
                    ..ctx::store::EventDetails::default()
                },
            )
            .unwrap();
        meta.state = SessionState::Killed;
        meta.stop_cause = Some(StopCause::Interrupted);
        meta.ending = Some("stop".into());
        rig.store.write_meta("result", &meta).unwrap();
        rig
    })
    .await
    .unwrap();
    rig.fault
        .fail_once(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Killed));
    rig.manager.kill("result").await.unwrap();
    rig.fault.wait_for_append_failure().await;
    let manager = manager_with(&rig.store, rig.dir.path(), &rig.engine);
    manager.kill("result").await.unwrap();
    tokio::task::spawn_blocking(move || {
        let meta = rig.store.read_meta("result").unwrap();
        let root = &meta.agents["a1"];
        assert_eq!(root.status, Some(AgentStatus::Completed));
        assert_eq!(root.stop_cause, Some(StopCause::ContextHandoff));
        let events = decode(&rig.store.events_after("result", 0).unwrap());
        std::assert_matches!(events.as_slice(), [Event::SessionResult(_), Event::AgentFinished(f), Event::SessionState(s)]
            if f.status == AgentStatus::Completed && f.stop_cause == root.stop_cause && s.state == SessionState::Killed);
    }).await.unwrap();
}

#[tokio::test]
async fn boundary_kill_after_a_suffix_read_error_keeps_refusal_and_usage() {
    let rig = tokio::task::spawn_blocking(|| {
        let rig = common_fake::rig_fault(&[]);
        let mut meta = stored_meta(SessionState::Running, Some("root"));
        let usage = Event::Usage(ctx::wire::Usage {
            agent_id: "a1".into(),
            input_tokens: 3,
            cached_input_tokens: None,
            output_tokens: 2,
            cost_usd: Some(0.25),
        });
        rig.store.create_bare("refusal", &meta).unwrap();
        meta.applied_seq = rig.store.append_event("refusal", &usage).unwrap().seq;
        meta.agents.get_mut("a1").unwrap().spent_usd = 0.25;
        rig.store.write_meta("refusal", &meta).unwrap();
        rig.store.append_event("refusal", &usage).unwrap();
        rig.store
            .append_event(
                "refusal",
                &Event::AgentFinished(ctx::wire::AgentFinished {
                    agent_id: "a1".into(),
                    status: AgentStatus::Failed,
                    stop_cause: Some(StopCause::Refusal),
                    message: None,
                }),
            )
            .unwrap();
        rig
    })
    .await
    .unwrap();
    rig.fault.fail_next_suffix();
    rig.manager.kill("refusal").await.unwrap();
    rig.manager.kill("refusal").await.unwrap();
    tokio::task::spawn_blocking(move || {
        let meta = rig.store.read_meta("refusal").unwrap();
        let root = &meta.agents["a1"];
        let events = decode(&rig.store.events_after("refusal", 0).unwrap());
        std::assert_matches!(events.as_slice(), [Event::Usage(_), Event::Usage(_), Event::AgentFinished(f), Event::SessionState(s)]
            if f.status == AgentStatus::Failed && f.stop_cause == Some(StopCause::Refusal) && s.state == SessionState::Killed);
        assert_eq!(root.status, Some(AgentStatus::Failed));
        assert_eq!(root.stop_cause, Some(StopCause::Refusal));
        assert!((root.spent_usd - 0.5).abs() < f64::EPSILON);
        assert_eq!(meta.applied_seq, 4);
        assert!(meta.ending.is_none());
    }).await.unwrap();
}

#[tokio::test]
async fn boundary_interrupted_root_recovers_without_a_sandbox() {
    let rig = tokio::task::spawn_blocking(|| common_fake::rig_fault(&[common_fake::long_turn()]))
        .await
        .unwrap();
    let sid = rig
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    wait_until(&rig.store, &sid, |events| {
        events.iter().any(|e| matches!(e, Event::TurnStarted(_)))
    })
    .await;
    rig.fault
        .crash_after_append(|e| matches!(e, Event::TurnInterrupted(_)));
    rig.manager.interrupt(&sid, None).await.unwrap();
    rig.fault.wait_for_crash().await;
    drop(rig.manager);
    drop(rig.harness);
    let ctx = Ctx::builder()
        .config(Config {
            state_dir: rig.dir.path().to_owned(),
            ..Config::default()
        })
        .driver(Arc::new(FakeDriver::new()))
        .build()
        .await
        .unwrap();
    assert!(ctx.recover().await.unwrap().is_empty());
    assert!(ctx.recover().await.unwrap().is_empty());
    tokio::task::spawn_blocking(move || {
        let meta = rig.store.read_meta(&sid).unwrap();
        assert_eq!(meta.state, SessionState::WaitingInput);
        assert_eq!(meta.agents["a1"].status, None);
        let events = decode(&rig.store.events_after(&sid, 0).unwrap());
        std::assert_matches!(events.as_slice(), [.., Event::TurnInterrupted(_), Event::SessionState(s)] if s.state == SessionState::WaitingInput);
        assert_eq!(meta.applied_seq, rig.store.last_seq(&sid).unwrap());
    }).await.unwrap();
    ctx.shutdown().await;
}

fn usage_record() -> Event {
    Event::Usage(ctx::wire::Usage {
        agent_id: "a1".into(),
        input_tokens: 1,
        cached_input_tokens: None,
        output_tokens: 1,
        cost_usd: Some(0.25),
    })
}

#[tokio::test]
async fn killed_session_replays_late_usage_once() {
    let rig = tokio::task::spawn_blocking(|| {
        let rig = common_fake::rig_fault(&[]);
        rig.store
            .create_bare("late", &stored_meta(SessionState::Running, None))
            .unwrap();
        rig
    })
    .await
    .unwrap();
    rig.manager.kill("late").await.unwrap();
    let store = rig.store.clone();
    let last = tokio::task::spawn_blocking(move || {
        store.append_event("late", &usage_record()).unwrap().seq
    })
    .await
    .unwrap();
    let ctx = restart_with_survivor(rig.dir.path(), "late").await;
    for _ in 0..2 {
        assert!(ctx.recover().await.unwrap().is_empty());
    }
    tokio::task::spawn_blocking(move || {
        let meta = rig.store.read_meta("late").unwrap();
        assert_eq!(meta.applied_seq, last);
        assert_eq!(meta.state, SessionState::Killed);
        assert_eq!(meta.stop_cause, Some(StopCause::Interrupted));
        assert_eq!(meta.agents["a1"].spent_usd.to_bits(), 0.25_f64.to_bits());
    })
    .await
    .unwrap();
    ctx.shutdown().await;
}

#[tokio::test]
async fn legacy_kill_retries_checkpoint_without_charging_usage_twice() {
    let rig = tokio::task::spawn_blocking(|| {
        let rig = common_fake::rig_fault(&[]);
        let mut meta = stored_meta(SessionState::Running, None);
        meta.agents.get_mut("a1").unwrap().spent_usd = 0.25;
        rig.store.create_bare("legacy", &meta).unwrap();
        rig.store.append_event("legacy", &usage_record()).unwrap();
        let mut data = serde_json::to_value(meta).unwrap();
        data.as_object_mut().unwrap().remove("applied_seq");
        std::fs::write(
            rig.dir.path().join("sessions/legacy/meta.json"),
            serde_json::to_vec(&data).unwrap(),
        )
        .unwrap();
        rig
    })
    .await
    .unwrap();
    rig.fault.fail_checkpoint();
    rig.manager.kill("legacy").await.unwrap();
    tokio::task::spawn_blocking(move || {
        let meta = rig.store.read_meta("legacy").unwrap();
        assert_eq!(meta.state, SessionState::Killed);
        assert_eq!(meta.agents["a1"].spent_usd.to_bits(), 0.25_f64.to_bits());
        assert_eq!(meta.applied_seq, rig.store.last_seq("legacy").unwrap());
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn retry_nudge_consumes_the_last_turn_before_restart() {
    let rig = tokio::task::spawn_blocking(|| {
        let rig = common_fake::rig_fault(&[common_fake::long_turn()]);
        let mut meta = waiting_meta(SessionState::Running, now_unix_ms() - 5000);
        meta.config.caps = Some(Caps {
            max_turns_per_agent: Some(1),
            ..Caps::default()
        });
        rig.store.create_bare("retry", &meta).unwrap();
        rig
    })
    .await
    .unwrap();
    rig.manager.adopt_session("retry").await.unwrap();
    rig.fault
        .crash_after_append(|e| matches!(e, Event::TurnStarted(turn) if turn.nudge));
    rig.manager.arm_retries("retry").await.unwrap();
    rig.fault.wait_for_crash().await;
    drop(rig.manager);
    drop(rig.harness);
    let manager = manager_with(&rig.store, rig.dir.path(), &rig.engine);
    manager.adopt_session("retry").await.unwrap();
    let store = rig.store.clone();
    tokio::task::spawn_blocking(move || {
        let meta = store.read_meta("retry").unwrap();
        assert_eq!(meta.agents["a1"].turns_used, 1);
        assert_eq!(meta.agents["a1"].retry, None);
    })
    .await
    .unwrap();
    manager.arm_retries("retry").await.unwrap();
    manager
        .send("retry", None, "continue", None, None, None, false, false)
        .await
        .unwrap();
    let events = wait_state(&rig.store, "retry", SessionState::Failed).await;
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e, Event::TurnStarted(_)))
            .count(),
        1
    );
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::AgentFinished(f) if f.status == AgentStatus::CapExceeded))
    );
}

#[test]
fn equal_tail_with_a_regressing_sequence_is_corrupt() {
    let dir = tempfile::tempdir().unwrap();
    let store = FsStore::open(dir.path()).unwrap();
    store
        .create_bare("bad", &stored_meta(SessionState::Running, None))
        .unwrap();
    let mut bytes = Vec::new();
    for seq in [1, 2, 3, 2] {
        serde_json::to_writer(
            &mut bytes,
            &ctx::wire::EventFrame::new("bad", seq, &usage_record()).unwrap(),
        )
        .unwrap();
        bytes.push(b'\n');
    }
    std::fs::write(dir.path().join("sessions/bad/events.jsonl"), bytes).unwrap();
    std::assert_matches!(
        store.scan_unapplied("bad", 2, &mut |_| true),
        Err(ctx::store::StoreError::Corrupt { .. })
    );
    std::assert_matches!(
        store.append_recovered("bad", &usage_record()),
        Err(ctx::store::StoreError::Corrupt { .. })
    );
}

#[tokio::test]
async fn kill_rebuilds_a_child_started_after_the_checkpoint() {
    let rig = tokio::task::spawn_blocking(|| {
        let rig = common_fake::rig_fault(&[]);
        rig.store
            .create_bare("tree", &stored_meta(SessionState::Running, None))
            .unwrap();
        let start = serde_json::from_value(serde_json::json!({
            "agent_id": "a2", "parent_id": "a1", "engine": "fake", "depth": 1
        }))
        .unwrap();
        rig.store
            .append_event("tree", &Event::AgentStarted(start))
            .unwrap();
        rig
    })
    .await
    .unwrap();
    rig.fault.fail_next_suffix();
    rig.manager.kill("tree").await.unwrap();
    rig.manager.kill("tree").await.unwrap();
    tokio::task::spawn_blocking(move || {
        let meta = rig.store.read_meta("tree").unwrap();
        assert_eq!(meta.agents["a2"].status, Some(AgentStatus::Killed));
        assert_eq!(meta.applied_seq, rig.store.last_seq("tree").unwrap());
        let events = decode(&rig.store.events_after("tree", 0).unwrap());
        assert_eq!(events.iter().filter(|e| matches!(e, Event::AgentFinished(f) if f.agent_id == "a2" && f.stop_cause == Some(StopCause::Interrupted))).count(), 1);
    }).await.unwrap();
}

#[tokio::test]
async fn cancelled_rate_limit_stays_cancelled_after_a_failed_checkpoint() {
    recover_cancelled_retry("rate_limit", (200, 900)).await;
}

#[tokio::test]
async fn cancelled_overload_stays_cancelled_after_a_failed_checkpoint() {
    recover_cancelled_retry("overload", (700, 400)).await;
}

async fn recover_cancelled_retry(kind: &'static str, waited: (u64, u64)) {
    let rig = tokio::task::spawn_blocking(move || {
        let rig = common_fake::rig_fault(&[]);
        let mut meta = waiting_meta(SessionState::Running, 0);
        let row = meta.agents.get_mut("a1").unwrap();
        row.turns_used = 3;
        row.overload_waited_s = 900;
        row.overload_backoff = 2;
        let retry = row.retry.as_mut().unwrap();
        retry.kind = kind.into();
        retry.undelivered = 1;
        row.queue = vec![
            ctx::store::QueuedInput {
                text: "held".into(),
                ..Default::default()
            },
            ctx::store::QueuedInput {
                text: "rest".into(),
                rest: true,
                binding: Some(ctx::store::Binding {
                    engine: "fake".into(),
                    model: "fake-1".into(),
                    effort: None,
                }),
                ..Default::default()
            },
        ];
        rig.store.create_bare("wait", &meta).unwrap();
        rig
    })
    .await
    .unwrap();
    rig.manager.adopt_session("wait").await.unwrap();
    rig.manager.session_state("wait").await.unwrap();
    rig.fault.fail_metas(true);
    rig.fault
        .crash_after_append(|e| matches!(e, Event::TurnInterrupted(_)));
    rig.manager.interrupt("wait", None).await.unwrap();
    rig.fault.wait_for_crash().await;
    drop(rig.manager);
    drop(rig.harness);
    let store = rig.store.clone();
    tokio::task::spawn_blocking(move || {
        assert!(
            store.read_meta("wait").unwrap().agents["a1"]
                .retry
                .is_some()
        );
    })
    .await
    .unwrap();
    let ctx = Ctx::builder()
        .config(Config {
            state_dir: rig.dir.path().to_owned(),
            ..Config::default()
        })
        .engine(rig.engine.clone())
        .driver(Arc::new(FakeDriver::new()))
        .build()
        .await
        .unwrap();
    for _ in 0..2 {
        assert!(ctx.recover().await.unwrap().is_empty());
        assert!(ctx.adopt_pending_retries().await.unwrap().is_empty());
        let store = ctx.store();
        let (meta, events) = tokio::task::spawn_blocking(move || {
            (
                store.read_meta("wait").unwrap(),
                decode(&store.events_after("wait", 0).unwrap()),
            )
        })
        .await
        .unwrap();
        let row = &meta.agents["a1"];
        assert_eq!(row.retry, None);
        assert_eq!(meta.state, SessionState::WaitingInput);
        assert_eq!((row.rate_waited_s, row.overload_waited_s), waited);
        assert_eq!(
            (row.turns_used, row.rate_backoff, row.overload_backoff),
            (3, 3, 2)
        );
        assert_eq!(row.held, 2);
        assert_eq!(
            row.queue
                .iter()
                .map(|q| q.text.as_str())
                .collect::<Vec<_>>(),
            ["held", "rest"]
        );
        assert!(row.queue.iter().all(|q| !q.rest && q.binding.is_none()));
        assert_eq!(interrupts(&events), ["a1"]);
        assert!(!events.iter().any(|e| matches!(e, Event::TurnStarted(_))));
        assert!(rig.engine.specs().is_empty());
    }
    ctx.shutdown().await;
}

async fn surviving_session() -> (common_fake::FaultRig, Arc<SandboxRegistry>) {
    tokio::task::spawn_blocking(|| {
        let rig = common_fake::rig_fault(&[]);
        rig.store
            .create_bare("live", &stored_meta(SessionState::Running, None))
            .unwrap();
        let driver = Arc::new(FakeDriver::new());
        let digest = DeploymentScope::resolve(rig.dir.path()).digest;
        driver
            .listing
            .lock()
            .unwrap()
            .push(labeled("running", Some("live"), &digest));
        let registry = registry_for(&driver, rig.dir.path());
        (rig, registry)
    })
    .await
    .unwrap()
}

async fn check_orphan_repair(rig: common_fake::FaultRig, registry: Arc<SandboxRegistry>) {
    assert_eq!(
        rig.manager.reconcile_orphans(&registry).await.unwrap(),
        ["live"]
    );
    let store = rig.store.clone();
    let listing = tokio::task::spawn_blocking(move || store.list_sessions().unwrap())
        .await
        .unwrap();
    assert_eq!(listing.sessions.len(), 1);
    let (id, meta) = &listing.sessions[0];
    assert_eq!(id, "live");
    assert_eq!(
        (meta.state, meta.stop_cause),
        (SessionState::Orphaned, Some(StopCause::Orphaned))
    );
    assert_eq!(meta.applied_seq, 1);
    assert_eq!(registry.binding("live").unwrap().as_str(), "running");
    assert!(
        rig.manager
            .reconcile_orphans(&registry)
            .await
            .unwrap()
            .is_empty()
    );
    let events =
        tokio::task::spawn_blocking(move || decode(&rig.store.events_after("live", 0).unwrap()))
            .await
            .unwrap();
    std::assert_matches!(events.as_slice(), [Event::SessionState(s)] if s.state == SessionState::Orphaned && s.stop_cause == Some(StopCause::Orphaned));
}

#[tokio::test]
async fn orphan_repair_retries_a_failed_append() {
    let (rig, registry) = surviving_session().await;
    rig.fault.fail_once(|e| matches!(e, Event::SessionState(_)));
    check_orphan_repair(rig, registry).await;
}

#[tokio::test]
async fn orphan_repair_replays_a_lost_append_reply_once() {
    let (rig, registry) = surviving_session().await;
    rig.fault
        .fail_after_write(|e| matches!(e, Event::SessionState(_)));
    check_orphan_repair(rig, registry).await;
}

#[tokio::test]
async fn orphan_repair_retries_a_failed_projection() {
    let (rig, registry) = surviving_session().await;
    rig.fault.fail_next_meta();
    check_orphan_repair(rig, registry).await;
}

#[tokio::test]
async fn orphan_repair_reports_persistent_io_failure() {
    for append in [true, false] {
        let (rig, registry) = surviving_session().await;
        if append {
            rig.fault.fail_appends();
        } else {
            rig.fault.fail_metas(true);
        }
        std::assert_matches!(
            rig.manager.reconcile_orphans(&registry).await,
            Err(SessionError::Store(ctx::store::StoreError::Io { .. }))
        );
        let store = rig.store.clone();
        tokio::task::spawn_blocking(move || {
            assert_eq!(
                store.read_meta("live").unwrap().state,
                SessionState::Running
            );
            assert_eq!(store.last_seq("live").unwrap(), u64::from(!append));
        })
        .await
        .unwrap();
        let manager = manager_with(&rig.store, rig.dir.path(), &rig.engine);
        assert_eq!(
            manager.reconcile_orphans(&registry).await.unwrap(),
            ["live"]
        );
        tokio::task::spawn_blocking(move || assert_eq!(rig.store.last_seq("live").unwrap(), 1))
            .await
            .unwrap();
    }
}

#[tokio::test]
async fn orphan_repair_skips_an_incomplete_session_directory() {
    let (rig, registry) = surviving_session().await;
    let partial = rig.dir.path().join("sessions/incomplete");
    tokio::task::spawn_blocking(move || {
        std::fs::create_dir(&partial).unwrap();
        std::fs::write(partial.join("events.jsonl"), []).unwrap();
    })
    .await
    .unwrap();
    check_orphan_repair(rig, registry).await;
}

#[tokio::test]
async fn orphan_repair_propagates_unreadable_metadata() {
    let (rig, registry) = surviving_session().await;
    let path = rig.dir.path().join("sessions/live/meta.json");
    let saved = path.with_extension("saved");
    tokio::fs::rename(&path, &saved).await.unwrap();
    tokio::fs::create_dir(&path).await.unwrap();
    std::assert_matches!(
        rig.manager.reconcile_orphans(&registry).await,
        Err(SessionError::Store(ctx::store::StoreError::Io { .. }))
    );
    tokio::fs::remove_dir(&path).await.unwrap();
    tokio::fs::rename(&saved, &path).await.unwrap();
    check_orphan_repair(rig, registry).await;
}

#[tokio::test]
async fn failed_retry_cancellation_reports_the_surviving_wait() {
    check_failed_retry_cancellation(false).await;
}

#[tokio::test]
async fn failed_retry_cancellation_on_restart_reports_the_surviving_wait() {
    check_failed_retry_cancellation(true).await;
}

async fn overdue_retry_with_failed_checkpoints() -> common_fake::FaultRig {
    let rig = tokio::task::spawn_blocking(|| {
        let rig = common_fake::rig_fault(&[lines(&[final_line("resumed"), EXIT_OK.to_owned()])]);
        rig.store
            .create_bare("due", &waiting_meta(SessionState::Running, 0))
            .unwrap();
        rig
    })
    .await
    .unwrap();
    rig.manager.adopt_session("due").await.unwrap();
    rig.manager.session_state("due").await.unwrap();
    rig.fault.fail_metas(true);
    rig
}

async fn check_failed_retry_cancellation(restart: bool) {
    let rig = overdue_retry_with_failed_checkpoints().await;
    rig.fault.fail_appends();
    let reply = if restart {
        rig.manager
            .run("due", None, vec![], None, None, None, false, true)
            .await
            .map(|_| ())
    } else {
        rig.manager.interrupt("due", None).await
    };
    drop(rig.manager);
    drop(rig.harness);
    let store = rig.store.clone();
    tokio::task::spawn_blocking(move || {
        assert!(store.read_meta("due").unwrap().agents["a1"].retry.is_some());
        assert!(interrupts(&decode(&store.events_after("due", 0).unwrap())).is_empty());
    })
    .await
    .unwrap();
    let manager = manager_with(&rig.store, rig.dir.path(), &rig.engine);
    manager.adopt_session("due").await.unwrap();
    manager.arm_retries("due").await.unwrap();
    wait_state(&rig.store, "due", SessionState::Completed).await;
    assert_eq!(rig.engine.specs().len(), 1);
    std::assert_matches!(
        reply,
        Err(SessionError::Internal { .. }),
        "restart={restart}"
    );
}

#[tokio::test]
async fn cancelled_retry_restores_drained_input_after_failed_checkpoints() {
    let rig = tokio::task::spawn_blocking(|| {
        common_fake::rig_fault(&[
            lines(&[
                common_fake::gate_line("limit"),
                r#"{"input_undelivered":true}"#.to_owned(),
                rate_limit_line(None, "usage limit reached"),
                EXIT_FAILED.to_owned(),
            ]),
            lines(&[final_line("done"), EXIT_OK.to_owned()]),
        ])
    })
    .await
    .unwrap();
    let sid = rig
        .manager
        .create_session(create_spec("first-message"))
        .await
        .unwrap();
    wait_root_row(&rig.store, &sid, |row| {
        row.queue.is_empty() && row.input_turn.is_some()
    })
    .await;
    rig.fault.fail_metas(true);
    rig.runner.open_gate("limit");
    wait_until(&rig.store, &sid, |events| {
        events.iter().any(|e| matches!(e, Event::RateLimited(_)))
    })
    .await;
    rig.manager.interrupt(&sid, Some("a1")).await.unwrap();
    drop(rig.manager);
    drop(rig.harness);
    let manager = manager_with(&rig.store, rig.dir.path(), &rig.engine);
    manager.adopt_session(&sid).await.unwrap();
    manager.session_state(&sid).await.unwrap();
    let store = rig.store.clone();
    let id = sid.clone();
    let row =
        tokio::task::spawn_blocking(move || store.read_meta(&id).unwrap().agents["a1"].clone())
            .await
            .unwrap();
    assert_eq!(row.held, 1);
    assert_eq!(row.queue.len(), 1);
    assert!(row.input_turn.is_none());
    assert!(row.retry.is_none());
    manager
        .send(&sid, None, "second-message", None, None, None, false, false)
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), 2);
    for text in ["first-message", "second-message"] {
        assert_eq!(specs[1].prompt.matches(text).count(), 1);
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, Event::AgentInput(i) if i.text == text))
                .count(),
            1
        );
    }
    let starts: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            Event::TurnStarted(s) => s.inputs.as_ref(),
            _ => None,
        })
        .collect();
    assert_eq!(starts.len(), 2);
    assert_eq!(row.queue[0].seq, Some(starts[0][0]));
    assert_eq!(starts[1].len(), 2);
    assert_eq!(starts[1][0], starts[0][0]);
}

#[tokio::test]
async fn failed_retry_cancellation_after_queued_input_rejects_restart() {
    for steer in [false, true] {
        let rig = overdue_retry_with_failed_checkpoints().await;
        rig.fault
            .fail_once(|e| matches!(e, Event::TurnInterrupted(_)));
        let reply = if steer {
            rig.manager
                .steer("due", None, "queued", true)
                .await
                .map(|_| ())
        } else {
            rig.manager
                .send("due", None, "queued", None, None, None, false, true)
                .await
                .map(|_| ())
        };
        std::assert_matches!(reply, Err(SessionError::Internal { .. }));
        drop(rig.manager);
        drop(rig.harness);
        let manager = manager_with(&rig.store, rig.dir.path(), &rig.engine);
        manager.adopt_session("due").await.unwrap();
        manager.session_state("due").await.unwrap();
        tokio::task::spawn_blocking(move || {
            assert!(
                rig.store.read_meta("due").unwrap().agents["a1"]
                    .retry
                    .is_some()
            );
            assert_eq!(projected_queue(&rig.store, "due", "a1"), ["queued"]);
            assert!(interrupts(&decode(&rig.store.events_after("due", 0).unwrap())).is_empty());
        })
        .await
        .unwrap();
    }
}
