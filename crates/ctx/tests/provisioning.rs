//! The provisioning gate: different sessions provision concurrently while
//! two turns of one session still dedup to a single container, and a kill
//! during provisioning is observed instead of waiting it out. The
//! installed provisioner mounts the configured helpers directory
//! read-only and fails on an invalid one.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use ctx::Ctx;
use ctx::config::Config;
use ctx::engine::fake::FakeEngine;
use ctx::sandbox::{
    BindMount, DeploymentScope, MountMode, SandboxDriver, SandboxError, SandboxRegistry,
    SandboxSpec,
};
use ctx::server::EventHub;
use ctx::session::{ManagerConfig, SessionManager, SessionSandboxRunner};
use ctx::store::{FsStore, SessionMeta, Store};
use ctx::wire::SessionState;
use tokio::sync::Semaphore;

#[path = "common/driver.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_driver;
#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;

use common_driver::FakeDriver;
use common_fake::{EXIT_OK, ScriptEngine, create_spec, final_line, lines, wait_state};

#[tokio::test]
async fn one_session_provisioning_does_not_block_another() {
    let dir = tempfile::tempdir().unwrap();
    let driver = Arc::new(FakeDriver::new());
    let registry = Arc::new(SandboxRegistry::new(
        Arc::clone(&driver) as _,
        DeploymentScope::resolve(dir.path()),
    ));

    // Session "A" blocks in its provisioner until the test releases this
    // gate; every other session provisions immediately.
    let gate_a = Arc::new(Semaphore::new(0));
    {
        let driver = Arc::clone(&driver);
        let gate_a = Arc::clone(&gate_a);
        registry.set_provisioner(Box::new(move |sid| {
            let driver = Arc::clone(&driver);
            let gate = Arc::clone(&gate_a);
            let sid = sid.to_owned();
            Box::pin(async move {
                if sid == "A" {
                    // Blocks until the test closes the gate; the acquire
                    // result is irrelevant, only the blocking is.
                    let _ = gate.acquire().await;
                }
                let spec = SandboxSpec::new("ctx-sandbox-fake", &sid, "state");
                driver.create(&spec).await
            })
        }));
    }

    // A is parked in provisioning; B must still provision to completion.
    let reg_a = Arc::clone(&registry);
    let ensure_a = tokio::spawn(async move { reg_a.ensure("A").await });
    let b = tokio::time::timeout(Duration::from_secs(2), registry.ensure("B"))
        .await
        .expect("B provisions while A is gated")
        .expect("B provisions ok");
    assert!(
        !ensure_a.is_finished(),
        "A is still gated in provisioning while B has completed"
    );

    // Releasing the gate lets A finish; the two sessions used two
    // containers.
    gate_a.close();
    let a = ensure_a
        .await
        .unwrap()
        .expect("A provisions ok once released");
    assert_ne!(a.as_str(), b.as_str(), "each session got its own container");

    // Same-session dedup still holds: two concurrent turns of one session
    // contend on its gate and create exactly one container between them.
    let before = driver.created.lock().unwrap().len();
    let reg_c1 = Arc::clone(&registry);
    let reg_c2 = Arc::clone(&registry);
    let c1 = tokio::spawn(async move { reg_c1.ensure("C").await });
    let c2 = tokio::spawn(async move { reg_c2.ensure("C").await });
    let c1 = c1.await.unwrap().expect("C provisions ok");
    let c2 = c2.await.unwrap().expect("C provisions ok");
    assert_eq!(
        c1.as_str(),
        c2.as_str(),
        "both turns of C share one container"
    );
    assert_eq!(
        driver.created.lock().unwrap().len() - before,
        1,
        "C provisioned exactly one container"
    );
}

#[tokio::test]
async fn kill_during_provisioning_is_observed() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(FsStore::open(dir.path()).unwrap());
    let driver = Arc::new(FakeDriver::new());
    let registry = Arc::new(SandboxRegistry::new(
        Arc::clone(&driver) as _,
        DeploymentScope::resolve(dir.path()),
    ));
    {
        let driver = Arc::clone(&driver);
        registry.set_provisioner(Box::new(move |sid| {
            let driver = Arc::clone(&driver);
            let spec = SandboxSpec::new("ctx-sandbox-fake", sid, "state");
            Box::pin(async move { driver.create(&spec).await })
        }));
    }
    // Hold every create in provisioning; never released for the life of
    // the test.
    let _gate = driver.gate_creates();

    let engine = ScriptEngine::new(&[lines(&[final_line("unreached"), EXIT_OK.to_owned()])]);
    let manager = Arc::new(SessionManager::new(
        Arc::clone(&store) as Arc<dyn Store>,
        Arc::new(EventHub::default()),
        Arc::new(SessionSandboxRunner::new(Arc::clone(&registry))),
        ManagerConfig::default(),
    ));
    manager.register_engine(Arc::clone(&engine) as Arc<dyn ctx::engine::Engine>);

    let sid = manager
        .create_session(create_spec("gated work"))
        .await
        .unwrap();
    // The turn has started and is now blocked in provisioning.
    wait_state(&store, &sid, SessionState::Running).await;

    manager.kill(&sid).await.unwrap();
    // Resolves while the provisioning gate is still held: the kill was
    // observed during provisioning, not after it.
    wait_state(&store, &sid, SessionState::Killed).await;
    assert!(
        driver.created.lock().unwrap().is_empty(),
        "provisioning never completed; the container was never created"
    );
}

/// A core over the fake driver with the given helpers dir in its
/// `[sandbox]` config.
async fn ctx_with_helpers(state: &Path, helpers: PathBuf, driver: &Arc<FakeDriver>) -> Ctx {
    let mut config = Config {
        state_dir: state.to_owned(),
        ..Config::default()
    };
    config.sandbox.helpers_dir = Some(helpers);
    Ctx::builder()
        .config(config)
        .engine(Arc::new(FakeEngine::new(lines(&[
            final_line("done"),
            EXIT_OK.to_owned(),
        ]))))
        .driver(Arc::clone(driver) as Arc<dyn SandboxDriver>)
        .build()
        .await
        .unwrap()
}

/// Polls until the fake driver has created a sandbox, returning its spec.
async fn created_spec(driver: &FakeDriver) -> SandboxSpec {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        if let Some(spec) = driver.created.lock().unwrap().first().cloned() {
            return spec;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "no sandbox was created"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// Whether a label value is the bounded digest form: 12 lowercase hex
/// characters.
fn is_digest(value: &str) -> bool {
    value.len() == 12
        && value
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
}

#[tokio::test]
async fn a_configured_helpers_dir_mounts_read_only_in_the_created_sandbox() {
    let state = tempfile::tempdir().unwrap();
    let helpers = tempfile::tempdir().unwrap();
    let driver = Arc::new(FakeDriver::new());
    let ctx = ctx_with_helpers(state.path(), helpers.path().to_owned(), &driver).await;

    ctx.create_session(create_spec("mount the helpers"))
        .await
        .unwrap();
    let spec = created_spec(&driver).await;
    let mount = BindMount {
        host: helpers.path().to_owned(),
        container: "/ctx/bin".to_owned(),
        mode: MountMode::ReadOnly,
    };
    assert!(
        spec.mounts.contains(&mount),
        "no helpers mount in {:?}",
        spec.mounts
    );
    assert_eq!(
        spec.state_dir_digest,
        DeploymentScope::resolve(state.path()).digest,
        "the created sandbox carries this deployment's state-dir digest"
    );
}

#[tokio::test]
async fn the_state_label_is_a_digest_of_the_sandbox_config() {
    // One state dir, one stored session, two cores differing only in the
    // helpers mount: the `ctx.state` values are bounded digests and the
    // config difference shows in them.
    let state = tempfile::tempdir().unwrap();
    let helpers = tempfile::tempdir().unwrap();
    let meta = SessionMeta {
        owner: None,
        lineage: None,
        ending: None,
        config: create_spec("digest me"),
        state: SessionState::Created,
        applied_seq: 0,
        stop_cause: None,
        agents: BTreeMap::new(),
        pins: BTreeMap::new(),
        kit: None,
    };

    let with_driver = Arc::new(FakeDriver::new());
    let with_ctx = ctx_with_helpers(state.path(), helpers.path().to_owned(), &with_driver).await;
    with_ctx
        .store()
        .create_session("s1", &meta, &BTreeMap::new())
        .unwrap();
    with_ctx.registry().ensure("s1").await.unwrap();
    let with_helpers = created_spec(&with_driver).await;

    let bare_driver = Arc::new(FakeDriver::new());
    let bare_ctx = Ctx::builder()
        .config(Config {
            state_dir: state.path().to_owned(),
            ..Config::default()
        })
        .engine(Arc::new(FakeEngine::new(lines(&[
            final_line("done"),
            EXIT_OK.to_owned(),
        ]))))
        .driver(Arc::clone(&bare_driver) as Arc<dyn SandboxDriver>)
        .build()
        .await
        .unwrap();
    bare_ctx.registry().ensure("s1").await.unwrap();
    let bare = created_spec(&bare_driver).await;

    assert!(
        is_digest(&with_helpers.state_hash),
        "{}",
        with_helpers.state_hash
    );
    assert!(is_digest(&bare.state_hash), "{}", bare.state_hash);
    assert_ne!(
        with_helpers.state_hash, bare.state_hash,
        "the helpers mount feeds the config digest"
    );
    assert_eq!(
        with_helpers.state_dir_digest, bare.state_dir_digest,
        "the deployment digest is config-independent"
    );
}

#[tokio::test]
async fn a_bad_helpers_dir_fails_provisioning_naming_the_path() {
    let cases: [fn(&Path) -> PathBuf; 2] = [
        |_| PathBuf::from("relative/helpers"),
        |state| state.join("no-such-helpers"),
    ];
    for case in cases {
        let state = tempfile::tempdir().unwrap();
        let helpers = case(state.path());
        let driver = Arc::new(FakeDriver::new());
        let ctx = ctx_with_helpers(state.path(), helpers.clone(), &driver).await;
        ctx.store()
            .create_session(
                "s1",
                &SessionMeta {
                    owner: None,
                    lineage: None,
                    ending: None,
                    config: create_spec("unprovisionable"),
                    state: SessionState::Created,
                    applied_seq: 0,
                    stop_cause: None,
                    agents: BTreeMap::new(),
                    pins: BTreeMap::new(),
                    kit: None,
                },
                &BTreeMap::new(),
            )
            .unwrap();

        let err = ctx.registry().ensure("s1").await.unwrap_err();
        assert!(
            matches!(
                &err,
                SandboxError::Provision { detail }
                    if detail.contains(&helpers.display().to_string())
            ),
            "got {err}"
        );
        assert!(
            driver.created.lock().unwrap().is_empty(),
            "no container is created for a failed provision"
        );
    }
}
