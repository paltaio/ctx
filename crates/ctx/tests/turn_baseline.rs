//! What two hundred turns leave behind. The test has its own binary, so
//! the descriptors and threads it counts belong to it alone.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::fs;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use ctx::store::Store;
use ctx::wire::Event;
use serde_json::json;
use tokio::time::Instant;

#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
#[path = "common/process.rs"]
#[expect(dead_code, reason = "this binary only counts")]
mod common_process;
use common_fake::{EXIT_OK, Rig, create_spec, final_line, lines, rig, session_line, wait_until};
use common_process::{Counts, assert_back_to};

const TURNS: usize = 200;
const WARM_UP: usize = 5;

/// A turn that holds the limit on silence and has a deadline, a transcript
/// of its own and a node's. In every other one all of them are still open
/// at its end.
fn script(number: usize) -> String {
    let deadline = if number.is_multiple_of(2) {
        json!({"ms": 2, "then": [{"background_wait": false}, {"native_close": {"key": "n", "status": "completed"}}]})
    } else {
        json!({"ms": 3_600_000})
    };
    lines(&[
        session_line("es1"),
        json!({"own_transcript": "own.jsonl"}).to_string(),
        json!({"native_open": {"key": "n", "transcript": "node.jsonl"}}).to_string(),
        json!({"background_wait": true}).to_string(),
        json!({ "deadline": deadline }).to_string(),
        "#sleep 5".to_owned(),
        final_line("done"),
        EXIT_OK.to_owned(),
    ])
}

async fn finished(rig: &Rig, sid: &str, turns: usize) {
    wait_until(&rig.store, sid, |events| {
        let ends = events
            .iter()
            .filter(|e| matches!(e, Event::AgentFinished(f) if f.agent_id == "a1"));
        ends.count() == turns
    })
    .await;
}

/// Runs an hour of the paused clock and returns how often the runtime woke
/// before its end.
async fn timers(wakeups: &Mutex<Vec<Instant>>) -> usize {
    tokio::time::pause();
    let started = Instant::now();
    let hour = Duration::from_hours(1) + Duration::from_mins(1);
    tokio::time::sleep(hour).await;
    let mut seen = wakeups.lock().unwrap().clone();
    seen.retain(|at| *at > started && *at < started + hour);
    seen.dedup();
    seen.len()
}

#[test]
fn turn_loop_returns_to_baseline() {
    let wakeups = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&wakeups);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .on_thread_unpark(move || seen.lock().unwrap().push(Instant::now()))
        .build()
        .unwrap();
    runtime.block_on(async {
        let scripts: Vec<String> = (0..WARM_UP + TURNS).map(script).collect();
        let rig = rig(&scripts);
        let sid = rig.manager.create_session(create_spec("go")).await.unwrap();
        let state = rig.store.engine_state_dir(&sid, "fake").unwrap();
        for file in ["own.jsonl", "node.jsonl"] {
            fs::write(state.join(file), "{\"text\":\"line\"}\n").unwrap();
        }
        finished(&rig, &sid, 1).await;
        let mut baseline = None;
        for turn in 1..WARM_UP + TURNS {
            if turn == WARM_UP {
                baseline = Some(Counts::here());
            }
            rig.manager
                .send(&sid, None, "again", None, None, None, true, false)
                .await
                .unwrap();
            finished(&rig, &sid, turn + 1).await;
        }
        assert_back_to(baseline.unwrap(), Counts::here).await;
        // The timer wheel moves a timer of an hour three levels down before
        // it fires. The deadlines left behind were all an hour ahead, each at
        // its own millisecond.
        let wakeups = timers(&wakeups).await;
        assert!(wakeups <= 3, "{wakeups} wakeups");
    });
}
