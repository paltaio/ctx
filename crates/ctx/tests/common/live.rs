//! Shared scaffold for live claude-in-sandbox tests: builds the sandbox
//! image, wires a session's profile, credentials, store, egress proxy,
//! and sandbox, waits for the shim's net bridge, and destroys the
//! sandbox even when the test body panics.
//!
//! Including binaries must also declare the sibling `common_*` modules
//! this scaffold builds on.

use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::panic::AssertUnwindSafe;
use std::path::PathBuf;
use std::sync::Arc;

use ctx::egress::EgressPolicy;
use ctx::egress::proxy::EgressProxy;
use ctx::engine::claude::ClaudeEngine;
use ctx::engine::{Engine, ExecSpec};
use ctx::image::{BuildRequest, ImageBuilder};
use ctx::profiles;
use ctx::sandbox::{DockerDriver, SandboxDriver, SandboxId, SandboxSpec};
use ctx::store::{FsStore, SessionMeta, Store};
use ctx::wire::{SessionCreate, SessionState};
use futures_util::FutureExt;

use crate::common_credentials::seed_claude_credentials;
use crate::common_exec::run;
use crate::common_image::{TEST_TAG, repo_root};
use crate::common_sandbox::test_sid;
use crate::common_shim::build_shim;

/// One live claude session wired end to end: state dir, profile,
/// egress proxy, and a running sandbox.
pub(crate) struct LiveSession {
    pub(crate) state: tempfile::TempDir,
    pub(crate) profile_dir: PathBuf,
    pub(crate) sid: String,
    pub(crate) driver: DockerDriver,
    pub(crate) sandbox: SandboxId,
    proxy: Arc<EgressProxy>,
}

fn session_meta(prompt: &str, profiles: &BTreeMap<String, String>) -> SessionMeta {
    SessionMeta {
        config: SessionCreate {
            engine: "claude".into(),
            model: Some("haiku".into()),
            prompt: prompt.into(),
            profiles: profiles.clone(),
            workspace: None,
            caps: None,
            policies: None,
            deltas: None,
            result_schema: None,
            egress_extra: None,
            system_prompt_extra: None,
            context: None,
        },
        state: SessionState::Created,
        agents: BTreeMap::new(),
    }
}

/// Polls until the shim's net bridge accepts connections.
fn bridge_wait_exec() -> ExecSpec {
    ExecSpec::Sandbox {
        argv: vec![
            "bash".to_owned(),
            "-c".to_owned(),
            "for i in $(seq 1 100); do \
               (exec 3<>/dev/tcp/127.0.0.1/18080) 2>/dev/null && exit 0; \
               sleep 0.1; \
             done; exit 1"
                .to_owned(),
        ],
        env: vec![],
        cwd: None,
        stdin: None,
    }
}

async fn create(prompt: &str) -> LiveSession {
    let shim = build_shim();
    let builder = ImageBuilder::connect().expect("the daemon endpoint should parse");
    builder
        .build(
            &BuildRequest {
                tag: TEST_TAG.to_owned(),
                context_dir: repo_root().join("image"),
                shim,
            },
            |line| eprintln!("{line}"),
        )
        .await
        .expect("the image should build");

    let state = tempfile::tempdir().unwrap();
    let profile = profiles::ensure(state.path(), "claude", "default").unwrap();
    seed_claude_credentials(&profile.dir);

    let profile_map = BTreeMap::from([("claude".to_owned(), "default".to_owned())]);
    let sid = test_sid();
    let store = FsStore::open(state.path()).unwrap();
    store
        .create_session(&sid, &session_meta(prompt, &profile_map))
        .unwrap();
    let run_dir = store.run_dir(&sid).unwrap();
    // The production scheme: a world-connectable socket confined by an
    // owner-only run dir.
    fs::set_permissions(&run_dir, fs::Permissions::from_mode(0o700)).unwrap();

    let proxy = Arc::new(EgressProxy::new());
    proxy
        .serve_session(
            &sid,
            &run_dir,
            EgressPolicy::new(ClaudeEngine::new().provider_domains()),
        )
        .await
        .unwrap();

    let driver = DockerDriver::connect().expect("the daemon endpoint should parse");
    let mut spec = SandboxSpec::new(TEST_TAG, &sid, "test-state");
    spec.extra_labels
        .push(("ctx.test".to_owned(), "1".to_owned()));
    spec.mounts = profiles::session_mounts(state.path(), &sid, &profile_map).unwrap();
    let sandbox = driver
        .create(&spec)
        .await
        .expect("the sandbox should create and start");

    LiveSession {
        state,
        profile_dir: profile.dir,
        sid,
        driver,
        sandbox,
        proxy,
    }
}

/// Wires one live claude session, runs the body against it once the
/// shim bridge is up, and destroys the sandbox even when the body
/// panics.
pub(crate) async fn with_live_session(prompt: &str, body: impl AsyncFnOnce(&LiveSession)) {
    let live = create(prompt).await;
    let result = AssertUnwindSafe(async {
        let (code, _, _) = run(&live.driver, &live.sandbox, &bridge_wait_exec()).await;
        assert_eq!(code, 0, "the shim bridge should come up");
        body(&live).await;
    })
    .catch_unwind()
    .await;
    let destroyed = live.driver.destroy(&live.sandbox).await;
    live.proxy.shutdown();
    if let Err(panic) = result {
        std::panic::resume_unwind(panic);
    }
    destroyed.expect("the sandbox should be destroyed");
}
