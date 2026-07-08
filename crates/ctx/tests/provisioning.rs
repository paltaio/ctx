//! The provisioning gate: different sessions provision concurrently while
//! two turns of one session still dedup to a single container, and a kill
//! during provisioning is observed instead of waiting it out.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::sync::Arc;
use std::time::Duration;

use ctx::sandbox::{SandboxDriver, SandboxRegistry, SandboxSpec};
use ctx::server::EventHub;
use ctx::session::{ManagerConfig, SessionManager, SessionSandboxRunner};
use ctx::store::{FsStore, Store};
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
    let driver = Arc::new(FakeDriver::new());
    let registry = Arc::new(SandboxRegistry::new(Arc::clone(&driver) as _));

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
    let registry = Arc::new(SandboxRegistry::new(Arc::clone(&driver) as _));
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
