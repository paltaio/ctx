//! A turn whose engine writes a line without end. The test has its own
//! binary, so the memory it measures belongs to it alone.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::fs;
use std::process::Command;
use std::sync::Arc;

use ctx::sandbox::SandboxId;
use ctx::server::EventHub;
use ctx::session::{
    LocalProcessRunner, ManagerConfig, ProcessRunner, SandboxProcessRunner, SessionManager,
};
use ctx::store::{FsStore, Store};
use ctx::wire::{EngineDeathPolicy, Event, Policies, SessionState};

#[path = "common/driver.rs"]
#[expect(dead_code, reason = "this binary uses only the exec half")]
mod common_driver;
#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
#[path = "common/process.rs"]
#[expect(dead_code, reason = "this binary only looks processes up")]
mod common_process;
use common_driver::FakeDriver;
use common_fake::{
    EXIT_OK, ScriptEngine, bin_dir, create_spec, final_line, lines, session_line, usage_line,
    wait_state,
};
use common_process::Process;

const MIB: u64 = 1 << 20;

/// glibc returns a freed block to the system for sure only if the block
/// was mapped by itself, and without this it moves the limit for that up
/// as large blocks are freed.
const MAP_THRESHOLD: &str = "MALLOC_MMAP_THRESHOLD_";

/// Runs a turn that reports success, writes the line and stays, and
/// returns the detail of the death the turn ended in, if any.
async fn turn(runner: Arc<dyn ProcessRunner>, stream: &str, bytes: u64) -> Option<String> {
    let dir = tempfile::tempdir().unwrap();
    let pid = dir.path().join("pid");
    let store = Arc::new(FsStore::open(dir.path()).unwrap());
    let manager = SessionManager::new(
        Arc::clone(&store) as Arc<dyn Store>,
        Arc::new(EventHub::default()),
        runner,
        ManagerConfig::default(),
    );
    let endless = bytes > 16 * MIB;
    manager.register_engine(ScriptEngine::new(&[lines(&[
        format!("#pid {}", pid.display()),
        session_line("es1"),
        usage_line(0.01),
        final_line("done"),
        EXIT_OK.to_owned(),
        format!("#endless {stream} {bytes}"),
        format!("#sleep {}", if endless { 600_000 } else { 0 }),
    ])]));
    let mut spec = create_spec("write");
    spec.policies = Some(Policies {
        engine_death: Some(EngineDeathPolicy { resume_attempts: 0 }),
        ..Policies::default()
    });
    let sid = manager.create_session(spec).await.unwrap();
    let state = if endless {
        SessionState::Failed
    } else {
        SessionState::Completed
    };
    let events = wait_state(&store, &sid, state).await;

    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::Usage(u) if u.cost_usd == Some(0.01))),
        "the usage should be recorded: {events:?}"
    );
    let pid = fs::read_to_string(pid).unwrap().trim().parse().unwrap();
    assert_eq!(Process::find(pid), None, "the engine should be gone");
    events.into_iter().find_map(|e| match e {
        Event::EngineDied(died) => Some(died.detail),
        _ => None,
    })
}

/// A memory figure of this process, in bytes.
fn memory(field: &str) -> u64 {
    let status = fs::read_to_string("/proc/self/status").unwrap();
    let line = status.lines().find(|line| line.starts_with(field)).unwrap();
    let kib: u64 = line.split_whitespace().nth(1).unwrap().parse().unwrap();
    kib * 1024
}

#[tokio::test]
async fn an_endless_line_ends_the_turn() {
    if std::env::var_os(MAP_THRESHOLD).is_none() {
        let status = Command::new(std::env::current_exe().unwrap())
            .args(["an_endless_line_ends_the_turn", "--exact", "--nocapture"])
            .env(MAP_THRESHOLD, MIB.to_string())
            .status()
            .unwrap();
        assert!(status.success(), "{status}");
        return;
    }
    let local = Arc::new(LocalProcessRunner::with_bin_dir(bin_dir()));
    let sandbox = SandboxProcessRunner::new(Arc::new(FakeDriver::new()), SandboxId::new("sb1"));
    let runners: [Arc<dyn ProcessRunner>; 2] = [local, Arc::new(sandbox)];

    for runner in &runners {
        for stream in ["stdout", "stderr"] {
            assert_eq!(turn(Arc::clone(runner), stream, MIB / 16).await, None);
        }
    }
    let before = memory("VmRSS:");
    for runner in &runners {
        for stream in ["stdout", "stderr"] {
            let detail = turn(Arc::clone(runner), stream, 20 * MIB).await.unwrap();
            assert!(
                detail.contains(stream) && detail.contains("16 MiB"),
                "{detail}"
            );
        }
    }
    let after = memory("VmRSS:");
    let peak = memory("VmHWM:");
    assert!(
        peak > before + 12 * MIB,
        "the line should have been held: {before} before, {peak} at the peak"
    );
    assert!(
        after < before + 8 * MIB,
        "the line should have been released: {before} before, {after} after"
    );
}
