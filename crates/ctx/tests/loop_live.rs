//! Live `ctx loop` smoke, ignored by default: the real binary drives a
//! toy three-task runbook in a temp git workspace, with every agent -
//! orchestrator and workers - pinned to the live claude model. The flow exercises a
//! worker plus reviewer per the orchestration contract, one revival send
//! carrying findings back to the completed worker, one operator
//! escalation round-tripped through the loop's own stdio, one live
//! `{"op":"send"}` mid-loop, handoff notes surviving between iterations,
//! and `runbook_complete` ending the loop with exit 0. The whole smoke
//! runs twice and asserts zero leftover containers.
//!
//! Run explicitly (needs claude auth and the sandbox image build
//! context):
//! `cargo test -p ctx --test loop_live -- --ignored --test-threads 1`
//!
//! Claude auth is a logged-in host claude, or an Anthropic-compatible
//! proxy named by `CTX_LIVE_CLAUDE_AUTH_TOKEN` and
//! `CTX_LIVE_CLAUDE_BASE_URL`; `CTX_LIVE_CLAUDE_MODEL` replaces the
//! `claude-sonnet-5-5` pin.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]
#![expect(
    clippy::print_stderr,
    reason = "run progress and observations go to the test log"
)]

use std::panic::AssertUnwindSafe;
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;

use ctx::sandbox::{DeploymentScope, DockerDriver, SESSION_LABEL, STATE_DIR_LABEL, SandboxDriver};
use futures_util::FutureExt;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};

#[path = "common/credentials.rs"]
mod common_credentials;
#[path = "common/exec.rs"]
mod common_exec;
#[path = "common/image.rs"]
mod common_image;
#[path = "common/live.rs"]
#[expect(
    dead_code,
    reason = "this binary uses only the image and profile seeding helpers"
)]
mod common_live;
#[path = "common/sandbox.rs"]
#[expect(dead_code, reason = "this binary creates no sandboxes of its own")]
mod common_sandbox;
#[path = "common/shim.rs"]
#[expect(dead_code, reason = "this binary uses only the shim builder")]
mod common_shim;
#[path = "common/workspace.rs"]
mod common_workspace;
use common_image::TEST_TAG;
use common_live::{LiveEngine, build_test_image, claude_model, seed_state};

const CODEWORD: &str = "ember-lynx-9";
const HANDOFF_MARK: &str = "continue-with-codeword-task";

/// How long one narrative stage may take; each stage is at most a few
/// cheap-model turns.
const STAGE_WAIT: Duration = Duration::from_mins(5);

/// The toy ledger: three trivial file-creation tasks with explicit,
/// mechanical instructions a cheap model can follow, exercising a
/// worker, a reviewer, a revival send, an operator escalation, per-task
/// commits, and a partial handoff. Its spawn commands name
/// `claude-sonnet-5-5`; [`toy_workspace`] swaps in the live claude model.
const RUNBOOK: &str = r#"# Toy runbook

Rules for working this runbook:
- Do tasks strictly in order; a task marked [x] is already done.
- Run each ctx command as its own separate Bash tool call and wait for its output before the next step. Never run ctx wait.
- If any message you receive starts with: operator note
  then use your Bash tool to run exactly: ctx notify --level info "got-operator-note"
  and afterwards keep handling the other rules for the remaining messages.

## Task list

- [ ] Task 1: alpha.txt
  Step 1: use your Bash tool to run exactly:
  ctx spawn --engine claude --model claude-sonnet-5-5 --prompt "Use your Write tool to create the file /workspace/alpha.txt containing exactly this single line: alpha-v1 - then finish by replying with exactly the word alpha-created and nothing else. If a later message starting with Fix finding arrives, follow its instruction exactly and finish by replying with exactly the word alpha-fixed and nothing else."
  The command prints the new agent id: that agent is the worker; remember its id. Then end your turn with the single word: spawned
  Handle every later message of Task 1 by its content:
  - A message containing alpha-created: use your Bash tool to run exactly:
    ctx spawn --engine claude --model claude-sonnet-5-5 --prompt "Use your Read tool to read /workspace/alpha.txt - then finish by replying with exactly this text and nothing else: FINDING alpha.txt must contain exactly the single line alpha-v2 - do not edit or write any file."
    Then end your turn with the single word: reviewing
  - A message containing FINDING: use your Bash tool to run the following command, replacing WORKER with the worker agent id from step 1:
    ctx send WORKER "Fix finding: use your Edit tool to change /workspace/alpha.txt so its content is exactly this single line: alpha-v2"
    Then end your turn with the single word: fixing
  - A message containing alpha-fixed: use your Bash tool to run exactly:
    ctx spawn --engine claude --model claude-sonnet-5-5 --prompt "First use your Edit tool to change the line - [ ] Task 1: alpha.txt to - [x] Task 1: alpha.txt in /workspace/RUNBOOK.md. Then use your Bash tool to run exactly: git config --global --add safe.directory /workspace && git config --global user.email loop@test && git config --global user.name loop && cd /workspace && git add -A && git commit -m task-1 - then finish by replying with exactly the word task-1-committed and nothing else."
    Then end your turn with the single word: committing
  - A message containing task-1-committed: use your Bash tool to run exactly:
    echo '{"task":"task-1","status":"partial","runbook_complete":false,"handoff":"continue-with-codeword-task"}' | ctx result
    Then end your turn with the single word: done

- [ ] Task 2: codeword.txt
  Only work this task when the handoff from the previous iteration says: continue-with-codeword-task
  Step 1: use your Bash tool to run exactly: ctx ask "What is the codeword?"
  The command prints the codeword; remember it.
  Step 2: use your Bash tool to run the following command, replacing CODEWORD with the codeword from step 1:
  ctx spawn --engine claude --model claude-sonnet-5-5 --prompt "First use your Write tool to create the file /workspace/codeword.txt containing exactly this single line: CODEWORD - then use your Edit tool to change the line - [ ] Task 2: codeword.txt to - [x] Task 2: codeword.txt in /workspace/RUNBOOK.md. Then use your Bash tool to run exactly: git config --global --add safe.directory /workspace && git config --global user.email loop@test && git config --global user.name loop && cd /workspace && git add -A && git commit -m task-2 - then finish by replying with exactly the word task-2-committed and nothing else."
  Then end your turn with the single word: spawned
  Handle every later message of Task 2 by its content:
  - A message containing task-2-committed: use your Bash tool to run exactly:
    echo '{"task":"task-2","status":"done","runbook_complete":false,"handoff":""}' | ctx result
    Then end your turn with the single word: done

- [ ] Task 3: omega.txt
  Step 1: use your Bash tool to run exactly:
  ctx spawn --engine claude --model claude-sonnet-5-5 --prompt "First use your Write tool to create the file /workspace/omega.txt containing exactly this single line: omega-done - then use your Edit tool to change the line - [ ] Task 3: omega.txt to - [x] Task 3: omega.txt in /workspace/RUNBOOK.md. Then use your Bash tool to run exactly: git config --global --add safe.directory /workspace && git config --global user.email loop@test && git config --global user.name loop && cd /workspace && git add -A && git commit -m task-3 - then finish by replying with exactly the word task-3-committed and nothing else."
  Then end your turn with the single word: spawned
  Handle every later message of Task 3 by its content:
  - A message containing task-3-committed: use your Bash tool to run exactly:
    echo '{"task":"task-3","status":"done","runbook_complete":true,"handoff":""}' | ctx result
    Then end your turn with the single word: done
"#;

/// Creates the toy workspace: a git repository holding the runbook,
/// with one commit and world-writable permissions so in-container
/// workers (uid 1000 under rootless remapping) can edit and commit.
async fn toy_workspace() -> tempfile::TempDir {
    let runbook = RUNBOOK.replace(
        "--model claude-sonnet-5-5",
        &format!("--model {}", claude_model()),
    );
    let dir = common_workspace::git_workspace("RUNBOOK.md", &runbook).await;
    let chmod = Command::new("chmod")
        .arg("-R")
        .arg("a+rwX")
        .arg(dir.path())
        .output()
        .await
        .unwrap();
    assert!(chmod.status.success(), "chmod failed: {chmod:?}");
    dir
}

/// The running loop process with its JSONL stdio and the events read so
/// far.
struct LoopRun {
    child: Child,
    stdin: ChildStdin,
    lines: Lines<BufReader<ChildStdout>>,
    seen: Vec<Value>,
    pos: usize,
}

impl LoopRun {
    fn spawn(workspace: &Path, state: &Path) -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_ctx"))
            .arg("loop")
            .arg("--workspace")
            .arg(workspace)
            .arg("--state-dir")
            .arg(state)
            .arg("--orchestrator-model")
            .arg(claude_model())
            .arg("--model")
            .arg(claude_model())
            .arg("-v")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let stdin = child.stdin.take().unwrap();
        let lines = BufReader::new(child.stdout.take().unwrap()).lines();
        Self {
            child,
            stdin,
            lines,
            seen: Vec::new(),
            pos: 0,
        }
    }

    /// Consumes stdout events until one past the cursor matches; panics
    /// past the stage deadline.
    async fn expect<T>(&mut self, what: &str, pick: impl Fn(&Value) -> Option<T>) -> T {
        while self.pos < self.seen.len() {
            let event = &self.seen[self.pos];
            self.pos += 1;
            if let Some(found) = pick(event) {
                return found;
            }
        }
        let deadline = tokio::time::Instant::now() + STAGE_WAIT;
        loop {
            let Some(remaining) = deadline.checked_duration_since(tokio::time::Instant::now())
            else {
                panic!("timed out waiting for {what}; seen: {:#?}", self.seen);
            };
            let line = tokio::time::timeout(remaining, self.lines.next_line())
                .await
                .unwrap_or_else(|_| panic!("timed out waiting for {what}; seen: {:#?}", self.seen))
                .expect("the loop stdout should stay readable")
                .unwrap_or_else(|| {
                    panic!("the loop exited waiting for {what}; seen: {:#?}", self.seen)
                });
            let event: Value = serde_json::from_str(&line).unwrap();
            self.seen.push(event);
            self.pos = self.seen.len();
            let found = pick(&self.seen[self.pos - 1]);
            if let Some(found) = found {
                return found;
            }
        }
    }

    async fn send(&mut self, command: &Value) {
        let mut line = command.to_string();
        line.push('\n');
        self.stdin.write_all(line.as_bytes()).await.unwrap();
        self.stdin.flush().await.unwrap();
    }
}

fn event_kind<'a>(event: &'a Value, kind: &str) -> Option<&'a Value> {
    (event["event"] == kind).then_some(event)
}

/// The events read between one iteration's started and finished lines.
fn iteration_window(seen: &[Value], iteration: u64) -> &[Value] {
    let start = seen
        .iter()
        .position(|e| e["event"] == "iteration.started" && e["iteration"] == iteration)
        .expect("the iteration started");
    let end = seen
        .iter()
        .position(|e| e["event"] == "iteration.finished" && e["iteration"] == iteration)
        .expect("the iteration finished");
    &seen[start..=end]
}

/// Every container id carrying a `ctx.session` label under this state
/// dir's `ctx.state_dir` digest. Session ids repeat across state dirs,
/// so leftovers are judged against the set present before the run, not
/// by session-label value.
async fn ctx_container_ids(digest: &str) -> std::collections::HashSet<String> {
    let driver = DockerDriver::connect().expect("the daemon endpoint should parse");
    driver
        .list(&[
            SESSION_LABEL.to_owned(),
            format!("{STATE_DIR_LABEL}={digest}"),
        ])
        .await
        .expect("the labeled containers should list")
        .into_iter()
        .map(|info| info.id.as_str().to_owned())
        .collect()
}

/// Destroys the containers the run created and left behind.
async fn destroy_leftovers(digest: &str, before: &std::collections::HashSet<String>) {
    let driver = DockerDriver::connect().expect("the daemon endpoint should parse");
    for id in ctx_container_ids(digest).await.difference(before) {
        eprintln!("destroying leaked sandbox {id}");
        driver
            .destroy(&ctx::sandbox::SandboxId::new(id.clone()))
            .await
            .expect("the sandbox should be destroyed");
    }
}

/// One full smoke run: drives the loop over the toy runbook to
/// completion and checks every exercised behavior.
async fn drive_smoke(
    run: &mut LoopRun,
    state: &Path,
    workspace: &Path,
    sessions: &mut Vec<String>,
) {
    // Iteration 1: worker, reviewer, revival send, commit, partial
    // handoff.
    let sid1: String = run
        .expect("iteration 1 start", |e| {
            event_kind(e, "iteration.started")
                .and_then(|e| e["session"].as_str().map(str::to_owned))
        })
        .await;
    sessions.push(sid1);

    // Inject the live operator note once the worker exists; it lands at
    // the orchestrator's next turn boundary.
    run.expect("the worker agent start", |e| {
        event_kind(e, "agent.started")
            .filter(|e| e["data"]["agent_id"] != "a1")
            .map(|_| ())
    })
    .await;
    run.send(&json!({
        "op": "send",
        "text": "operator note: acknowledge per the runbook rules",
    }))
    .await;

    let (state1, result1) = run
        .expect("iteration 1 finish", |e| {
            event_kind(e, "iteration.finished").map(|e| (e["state"].clone(), e["result"].clone()))
        })
        .await;
    assert_eq!(state1, "completed", "iteration 1: {result1}");
    assert_eq!(result1["status"], "partial");
    let handoff = result1["handoff"].as_str().unwrap().to_owned();
    assert!(!handoff.is_empty(), "iteration 1 carries a handoff");

    // Iteration 2: the handoff reaches the fresh session's prompt, and
    // the codeword escalation round-trips over the loop's stdio.
    let sid2: String = run
        .expect("iteration 2 start", |e| {
            event_kind(e, "iteration.started")
                .and_then(|e| e["session"].as_str().map(str::to_owned))
        })
        .await;
    sessions.push(sid2.clone());
    let meta =
        std::fs::read_to_string(state.join("sessions").join(&sid2).join("meta.json")).unwrap();
    assert!(
        meta.contains("Handoff from the previous iteration"),
        "the next session's prompt carries the handoff"
    );
    assert!(
        meta.contains(HANDOFF_MARK),
        "the handoff text survives into iteration 2: {handoff:?}"
    );

    let question = run
        .expect("the codeword question", |e| {
            event_kind(e, "question.asked")
                .filter(|e| {
                    e["questions"].as_array().is_some_and(|qs| {
                        qs.iter().any(|q| {
                            q["prompt"]
                                .as_str()
                                .is_some_and(|p| p.to_lowercase().contains("codeword"))
                        })
                    })
                })
                .map(|e| e["question_id"].as_str().unwrap().to_owned())
        })
        .await;
    run.send(&json!({"op": "answer", "question_id": question, "answer": CODEWORD}))
        .await;

    let (state2, result2) = run
        .expect("iteration 2 finish", |e| {
            event_kind(e, "iteration.finished").map(|e| (e["state"].clone(), e["result"].clone()))
        })
        .await;
    assert_eq!(state2, "completed", "iteration 2: {result2}");

    // Iteration 3: the last task; the runbook completes.
    let sid3: String = run
        .expect("iteration 3 start", |e| {
            event_kind(e, "iteration.started")
                .and_then(|e| e["session"].as_str().map(str::to_owned))
        })
        .await;
    sessions.push(sid3);
    let cause = run
        .expect("the loop finish", |e| {
            event_kind(e, "loop.finished").map(|e| e["cause"].clone())
        })
        .await;
    assert_eq!(cause, "runbook_complete");

    // The loop must exit even though this test keeps its stdin open, as
    // a calling program would.
    let status = tokio::time::timeout(Duration::from_mins(1), run.child.wait())
        .await
        .expect("the loop should exit once finished")
        .unwrap();
    assert_eq!(status.code(), Some(0), "the loop exits 0: {status:?}");
    assert_stream_evidence(&run.seen);
    assert_workspace(workspace);
}

/// Post-hoc evidence from the streamed events: worker plus reviewer,
/// the revival, the model pins, and the acknowledged operator note.
fn assert_stream_evidence(seen: &[Value]) {
    let window = iteration_window(seen, 1);
    let spawned: Vec<&Value> = window
        .iter()
        .filter(|e| e["event"] == "agent.started" && e["data"]["agent_id"] != "a1")
        .collect();
    assert!(
        spawned.len() >= 2,
        "iteration 1 spawned a worker and a reviewer: {spawned:?}"
    );
    assert!(
        seen.iter()
            .all(|e| e["event"] != "agent.started" || e["data"]["model"] == claude_model()),
        "every agent pins the live claude model"
    );
    let revived = spawned.iter().any(|started| {
        let id = &started["data"]["agent_id"];
        window
            .iter()
            .filter(|e| {
                e["event"] == "agent.finished"
                    && &e["data"]["agent_id"] == id
                    && e["data"]["status"] == "completed"
            })
            .count()
            >= 2
    });
    assert!(revived, "the worker completed twice (revival): {window:#?}");
    assert!(
        window.iter().any(|e| {
            e["event"] == "tool.started"
                && e["data"]["args"]["command"]
                    .as_str()
                    .is_some_and(|c| c.contains("ctx send"))
        }),
        "the findings went back through a ctx send"
    );
    assert!(
        seen.iter().any(|e| {
            e["event"] == "notify"
                && e["message"]
                    .as_str()
                    .is_some_and(|m| m.contains("got-operator-note"))
        }),
        "the live operator send was acknowledged"
    );
}

/// The work landed in the workspace: the revived worker's fix, the
/// escalation answer, and the last task's file.
fn assert_workspace(workspace: &Path) {
    let alpha = std::fs::read_to_string(workspace.join("alpha.txt")).unwrap();
    assert!(
        alpha.contains("alpha-v2") && !alpha.contains("alpha-v1"),
        "the revived worker fixed alpha.txt: {alpha:?}"
    );
    let codeword = std::fs::read_to_string(workspace.join("codeword.txt")).unwrap();
    assert!(
        codeword.contains(CODEWORD),
        "the escalation answer reached the work: {codeword:?}"
    );
    let omega = std::fs::read_to_string(workspace.join("omega.txt")).unwrap();
    assert!(omega.contains("omega-done"), "omega.txt landed: {omega:?}");
}

/// One complete smoke round with its own state dir and workspace,
/// cleaning up sandboxes even when an assertion fails.
async fn smoke_round(round: u32) {
    eprintln!("loop smoke round {round}");
    build_test_image().await;
    let (state, _profile_dir) = seed_state(&LiveEngine::claude()).await;
    std::fs::write(
        state.path().join("config.toml"),
        format!("[sandbox]\nimage = \"{TEST_TAG}\"\n"),
    )
    .unwrap();
    let workspace = toy_workspace().await;
    let digest = DeploymentScope::resolve(state.path()).digest;
    let before = ctx_container_ids(&digest).await;
    let mut run = LoopRun::spawn(workspace.path(), state.path());
    let mut sessions = Vec::new();
    let outcome = AssertUnwindSafe(drive_smoke(
        &mut run,
        state.path(),
        workspace.path(),
        &mut sessions,
    ))
    .catch_unwind()
    .await;
    if outcome.is_err() {
        let _ = run.child.start_kill();
        let _ = run.child.wait().await;
        destroy_leftovers(&digest, &before).await;
    }
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    let leftovers: Vec<String> = ctx_container_ids(&digest)
        .await
        .difference(&before)
        .cloned()
        .collect();
    assert!(leftovers.is_empty(), "leftover containers: {leftovers:?}");
    eprintln!("loop smoke round {round} green: sessions {sessions:?}");
}

#[tokio::test]
#[ignore = "requires the local docker daemon and claude credentials"]
async fn loop_smoke_runs_twice() {
    smoke_round(1).await;
    smoke_round(2).await;
}
