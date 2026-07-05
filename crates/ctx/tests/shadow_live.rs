//! Live shadow-home test against the local daemon, ignored by default:
//! a real claude turn runs in a sandbox wired with the production
//! profile and session mounts, and its transcript lands in session-owned
//! state on the host by traveling through the profile's shadow symlinks.
//!
//! Run explicitly (needs a logged-in host claude and the sandbox image
//! build context):
//! `cargo test -p ctx --test shadow_live -- --ignored --test-threads 1`
//!
//! The test builds only the dedicated `ctx-sandbox-test:latest` tag,
//! creates only containers labeled with its own random session id plus a
//! `ctx.test` marker, and removes them even when an assertion fails.
//! Credentials are copied as opaque bytes; their contents are never read
//! or printed.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]
#![expect(
    clippy::print_stderr,
    reason = "build progress and probe observations go to the test log"
)]

use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::panic::AssertUnwindSafe;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use ctx::egress::EgressPolicy;
use ctx::egress::proxy::EgressProxy;
use ctx::engine::ExecSpec;
use ctx::image::{BuildRequest, ImageBuilder};
use ctx::profiles;
use ctx::sandbox::{DockerDriver, SandboxDriver, SandboxSpec};
use ctx::store::{FsStore, SessionMeta, Store};
use ctx::wire::{SessionCreate, SessionState};
use futures_util::FutureExt;

#[path = "common/credentials.rs"]
mod common_credentials;
#[path = "common/exec.rs"]
mod common_exec;
#[path = "common/image.rs"]
mod common_image;
#[path = "common/sandbox.rs"]
#[expect(dead_code, reason = "this binary uses only the sid helper")]
mod common_sandbox;
#[path = "common/shim.rs"]
mod common_shim;
use common_credentials::seed_claude_credentials;
use common_exec::run;
use common_image::{TEST_TAG, repo_root};
use common_sandbox::test_sid;
use common_shim::{BRIDGE_PROXY_URL, build_shim};

/// The claude CLI's provider domains: the session's egress allowlist.
const CLAUDE_DOMAINS: [&str; 4] = [
    "api.anthropic.com",
    "claude.ai",
    "platform.claude.com",
    "downloads.claude.ai",
];

fn uuid_v4() -> String {
    use std::fmt::Write as _;

    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes).expect("the OS randomness source should be available");
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    let mut hex = String::with_capacity(32);
    for b in bytes {
        let _ = write!(hex, "{b:02x}");
    }
    format!(
        "{}-{}-{}-{}-{}",
        &hex[0..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..32]
    )
}

fn session_meta(profiles: &BTreeMap<String, String>) -> SessionMeta {
    SessionMeta {
        config: SessionCreate {
            engine: "claude".into(),
            model: Some("haiku".into()),
            prompt: "Reply with exactly: ok".into(),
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

fn claude_exec(session_id: &str) -> ExecSpec {
    let argv = [
        "claude",
        "-p",
        "--output-format",
        "stream-json",
        "--verbose",
        "--include-partial-messages",
        "--session-id",
        session_id,
        "--disallowedTools",
        "Task,AskUserQuestion,ExitPlanMode",
        "--allowedTools",
        "Bash,Read,Write,Edit,Glob,Grep,WebSearch,WebFetch,TodoWrite",
        "--permission-mode",
        "dontAsk",
        "--setting-sources",
        "",
        "--model",
        "haiku",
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
        stdin: Some("Reply with exactly: ok".to_owned()),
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
    let credentials = profile.dir.join(".credentials.json");
    let seeded = fs::metadata(&credentials).unwrap();

    let profile_map = BTreeMap::from([("claude".to_owned(), "default".to_owned())]);
    let sid = test_sid();
    let store = FsStore::open(state.path()).unwrap();
    store
        .create_session(&sid, &session_meta(&profile_map))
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
            EgressPolicy::new(CLAUDE_DOMAINS.map(str::to_owned)),
        )
        .await
        .unwrap();

    let driver = DockerDriver::connect().expect("the daemon endpoint should parse");
    let mut spec = SandboxSpec::new(TEST_TAG, &sid, "test-state");
    spec.extra_labels
        .push(("ctx.test".to_owned(), "1".to_owned()));
    spec.mounts = profiles::session_mounts(state.path(), &sid, &profile_map).unwrap();
    let id = driver
        .create(&spec)
        .await
        .expect("the sandbox should create and start");

    let session_id = uuid_v4();
    let result = AssertUnwindSafe(async {
        let (code, _, _) = run(&driver, &id, &bridge_wait_exec()).await;
        assert_eq!(code, 0, "the shim bridge should come up");

        let (code, stdout, stderr) = tokio::time::timeout(
            Duration::from_mins(5),
            run(&driver, &id, &claude_exec(&session_id)),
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

        assert_transcript_landed(state.path(), &sid, &session_id, &profile.dir);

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
    .catch_unwind()
    .await;

    let destroyed = driver.destroy(&id).await;
    proxy.shutdown();
    if let Err(panic) = result {
        std::panic::resume_unwind(panic);
    }
    destroyed.expect("the sandbox should be destroyed");
}
