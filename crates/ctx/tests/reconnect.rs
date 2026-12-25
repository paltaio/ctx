//! Client reconnect across a daemon restart: an attach stream whose
//! daemon is killed mid-turn redials with backoff, re-attaches by seq,
//! and prints every event exactly once across the gap. The daemon runs
//! as a child process (the `fake_daemon` example: the wire server over
//! the fake engine and an in-memory driver), so killing it severs the
//! WS connection the way a real daemon death does; the restart reuses
//! the state dir and port, and startup reconciliation adopts the
//! orphaned session so a send resumes its stream. The same daemon killed
//! while a turn waits to send its input again sends it after the restart.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]

use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Output, Stdio};
use std::time::Duration;

use ctx::store::{AgentMeta, FsStore, Store};
use ctx::wire::{
    AccountAssign, Event, EventFrame, KeyCreate, KeyCreateOk, ProfileCreate, Request, SessionCreate,
};
use serde_json::json;
use tempfile::TempDir;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, BufReader, Lines};
use tokio::process::{Child, ChildStdout};
use tokio::time::timeout;

#[path = "common/wire.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_wire;

/// One stage's budget, slow-machine slack included.
const WAIT: Duration = Duration::from_mins(1);

/// The turn script: three spaced log ticks, a window long enough to
/// kill the daemon mid-turn, then a completing tail. Every turn -
/// including the resume after adoption - plays the same script.
const SCRIPT: &str = concat!(
    "{\"emit\":{\"type\":\"log\",\"data\":{\"level\":\"info\",\"message\":\"tick-a\"}}}\n",
    "#sleep 150\n",
    "{\"emit\":{\"type\":\"log\",\"data\":{\"level\":\"info\",\"message\":\"tick-b\"}}}\n",
    "#sleep 150\n",
    "{\"emit\":{\"type\":\"log\",\"data\":{\"level\":\"info\",\"message\":\"tick-c\"}}}\n",
    "#sleep 5000\n",
    "{\"final\":\"turn done\"}\n",
    "{\"exit\":\"completed\"}\n",
);

/// The `fake_daemon` example binary beside this test's build.
fn daemon_bin() -> PathBuf {
    let mut dir = std::env::current_exe().unwrap();
    dir.pop();
    dir.pop();
    dir.join("examples").join("fake_daemon")
}

/// A loopback port free at reservation time.
fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

/// Boots the fake daemon over the state dir and waits until both its
/// listeners answer; `adopt` names the session and container startup
/// reconciliation recovers.
async fn spawn_daemon(dir: &Path, port: u16, script: &str, adopt: Option<(&str, &str)>) -> Child {
    let mut cmd = tokio::process::Command::new(daemon_bin());
    cmd.arg("--state-dir")
        .arg(dir.join("state"))
        .arg("--socket")
        .arg(dir.join("ctx.sock"))
        .arg("--ws")
        .arg(format!("127.0.0.1:{port}"))
        .env("CTX_FAKE_SCRIPT", script)
        .kill_on_drop(true);
    if let Some((sid, container)) = adopt {
        cmd.arg("--adopt")
            .arg(sid)
            .arg("--container")
            .arg(container);
    }
    let mut daemon = cmd.spawn().unwrap();
    let deadline = tokio::time::Instant::now() + WAIT;
    loop {
        if let Some(status) = daemon.try_wait().unwrap() {
            panic!("the daemon exited during startup: {status}");
        }
        if tokio::net::TcpStream::connect(("127.0.0.1", port))
            .await
            .is_ok()
            && tokio::net::UnixStream::connect(dir.join("ctx.sock"))
                .await
                .is_ok()
        {
            return daemon;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "the daemon never started listening"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// One host-authority request over the unix socket, asserted ok.
async fn host_ok(socket: &Path, id: &str, req: &Request) {
    let mut c = common_wire::connect(socket).await;
    common_wire::hello(&mut c, WAIT).await;
    common_wire::send_req(&mut c, id, req).await;
    let res = common_wire::next_res(&mut c, WAIT).await;
    assert!(res.ok, "{id} failed: {res:?}");
}

/// Mints a key over the host-authority unix socket, bound to profile
/// `default`.
async fn mint_key(socket: &Path) -> KeyCreateOk {
    let mut c = common_wire::connect(socket).await;
    common_wire::hello(&mut c, WAIT).await;
    let create = Request::KeyCreate(KeyCreate {
        name: None,
        scopes: vec!["sessions".to_owned(), "read".to_owned()],
        profile: Some("default".to_owned()),
    });
    common_wire::send_req(&mut c, "mint", &create).await;
    let res = common_wire::next_res(&mut c, WAIT).await;
    assert!(res.ok, "key.create failed: {res:?}");
    serde_json::from_value(res.data.unwrap()).unwrap()
}

/// A CLI invocation against the daemon through the env-pair selection.
fn cli_cmd(dir: &Path, port: u16, token: &str, args: &[&str]) -> tokio::process::Command {
    let mut cmd = tokio::process::Command::new(env!("CARGO_BIN_EXE_ctx"));
    cmd.args(args)
        .env_remove("CTX_REMOTE")
        .env("XDG_CONFIG_HOME", dir.join("config"))
        .env("CTX_REMOTE_URL", format!("ws://127.0.0.1:{port}/ws"))
        .env("CTX_REMOTE_KEY", token)
        .kill_on_drop(true);
    cmd
}

async fn cli(dir: &Path, port: u16, token: &str, args: &[&str]) -> Output {
    timeout(WAIT, cli_cmd(dir, port, token, args).output())
        .await
        .expect("the cli timed out")
        .unwrap()
}

fn assert_ok(output: &Output) -> String {
    assert!(
        output.status.success(),
        "expected success, stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout.clone()).unwrap()
}

/// Reads attach stdout lines as event frames until one matches.
async fn read_until(
    lines: &mut Lines<BufReader<ChildStdout>>,
    events: &mut Vec<EventFrame>,
    stop: impl Fn(&EventFrame) -> bool,
) {
    loop {
        let line = timeout(WAIT, lines.next_line())
            .await
            .expect("timed out reading the attach stream")
            .unwrap()
            .expect("the attach stream ended early");
        let event: EventFrame = serde_json::from_str(&line).unwrap();
        events.push(event);
        if stop(events.last().unwrap()) {
            return;
        }
    }
}

fn is_log(event: &EventFrame, message: &str) -> bool {
    event.r#type == "log" && event.data["message"] == json!(message)
}

#[tokio::test]
async fn an_attach_stream_resumes_gaplessly_across_a_daemon_restart() {
    let dir = TempDir::new().unwrap();
    let port = free_port();
    let mut daemon = spawn_daemon(dir.path(), port, SCRIPT, None).await;
    let socket = dir.path().join("ctx.sock");

    // Keyed creates resolve profile "default" through its account
    // binding; materialize the fake account and bind it host-side.
    host_ok(
        &socket,
        "pc",
        &Request::ProfileCreate(ProfileCreate {
            engine: "fake".into(),
            name: "default".into(),
            kind: None,
        }),
    )
    .await;
    host_ok(
        &socket,
        "aa",
        &Request::AccountAssign(AccountAssign {
            profile: "default".into(),
            engine: "fake".into(),
            account: Some("default".into()),
        }),
    )
    .await;
    let minted = mint_key(&socket).await;

    let out = cli(
        dir.path(),
        port,
        &minted.token,
        &[
            "session", "create", "--engine", "fake", "--model", "fake-1", "--prompt", "go",
        ],
    )
    .await;
    let created: serde_json::Value = serde_json::from_str(assert_ok(&out).trim()).unwrap();
    let sid = created["session"].as_str().unwrap().to_owned();

    let mut attach = cli_cmd(
        dir.path(),
        port,
        &minted.token,
        &["session", "attach", &sid],
    )
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()
    .unwrap();
    let mut lines = BufReader::new(attach.stdout.take().unwrap()).lines();
    let mut events = Vec::new();

    // The stream is live once the third tick lands; the turn then sits
    // in its long sleep, so the kill severs an attached connection.
    read_until(&mut lines, &mut events, |e| is_log(e, "tick-c")).await;
    daemon.kill().await.unwrap();

    // Same state dir, same port; discovery reports the session's
    // container so reconciliation orphans and adopts it.
    let daemon = spawn_daemon(dir.path(), port, SCRIPT, Some((&sid, "sb1"))).await;
    let out = cli(
        dir.path(),
        port,
        &minted.token,
        &["session", "send", &sid, "--text", "carry on"],
    )
    .await;
    assert_ok(&out);

    // The resume turn replays the script and completes, ending the
    // attach; the client rode out the restart in between.
    read_until(&mut lines, &mut events, |e| {
        e.r#type == "session.state" && e.data["state"] == json!("completed")
    })
    .await;
    let status = timeout(WAIT, attach.wait()).await.unwrap().unwrap();
    assert!(status.success(), "attach exited {status}");

    // Every seq exactly once, in order, gapless across the gap.
    for (at, event) in events.iter().enumerate() {
        assert_eq!(event.sid, sid);
        assert_eq!(
            event.seq,
            u64::try_from(at).unwrap() + 1,
            "the stream is gapless and duplicate-free"
        );
    }
    // Both sides of the restart streamed: the first turn's ticks, the
    // orphaned transition, and the resume turn's ticks.
    let ticks = events.iter().filter(|e| is_log(e, "tick-a")).count();
    assert_eq!(ticks, 2, "one tick per turn on each side of the restart");
    assert!(
        events
            .iter()
            .any(|e| e.r#type == "session.state" && e.data["state"] == json!("orphaned")),
        "the restart's orphaned transition rides the stream"
    );

    let mut stderr = String::new();
    attach
        .stderr
        .take()
        .unwrap()
        .read_to_string(&mut stderr)
        .await
        .unwrap();
    assert!(
        stderr.contains("connection lost; reconnecting"),
        "the drop was noticed: {stderr}"
    );
    assert!(
        !stderr.contains(&minted.token),
        "an output leaked the key: {stderr}"
    );
    drop(daemon);
}

/// Polls the stored root row until it matches.
async fn wait_root_row(store: &FsStore, sid: &str, pred: impl Fn(&AgentMeta) -> bool) {
    let deadline = tokio::time::Instant::now() + WAIT;
    while !store
        .read_meta(sid)
        .is_ok_and(|meta| meta.agents.get("a1").is_some_and(&pred))
    {
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting on the root row"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

#[tokio::test]
async fn a_killed_daemon_sends_undelivered_input_again_once_restarted() {
    let dir = TempDir::new().unwrap();
    let port = free_port();
    let undelivered = concat!(
        "{\"input_undelivered\":true}\n",
        "{\"overload\":{\"detail\":\"busy\"}}\n",
        "{\"exit\":\"failed\"}\n",
    );
    let mut daemon = spawn_daemon(dir.path(), port, undelivered, None).await;
    let socket = dir.path().join("ctx.sock");
    let profile = ProfileCreate {
        engine: "fake".into(),
        name: "default".into(),
        kind: None,
    };
    host_ok(&socket, "pc", &Request::ProfileCreate(profile)).await;
    let create = SessionCreate {
        engine: "fake".to_owned(),
        model: Some("fake-1".to_owned()),
        prompt: "do the work".to_owned(),
        profiles: [("fake".to_owned(), "default".to_owned())].into(),
        ..SessionCreate::default()
    };
    host_ok(&socket, "sc", &Request::SessionCreate(Box::new(create))).await;
    let store = FsStore::open(dir.path().join("state")).unwrap();
    let sid = "s1";
    wait_root_row(&store, sid, |row| row.retry.is_some()).await;
    daemon.kill().await.unwrap();

    // The wait is over by the time the next daemon starts.
    let mut meta = store.read_meta(sid).unwrap();
    let row = meta.agents.get_mut("a1").unwrap();
    row.retry.as_mut().unwrap().due_ms = 0;
    store.write_meta(sid, &meta).unwrap();
    let completes = "{\"final\":\"worked\"}\n{\"exit\":\"completed\"}\n";
    let mut daemon = spawn_daemon(dir.path(), port, completes, Some((sid, "sb1"))).await;
    wait_root_row(&store, sid, |row| row.status.is_some()).await;
    daemon.kill().await.unwrap();

    let events = store.events_after(sid, 0).unwrap();
    let work = events.iter().find(|e| e.r#type == "agent.input").unwrap();
    let turns: Vec<(bool, Option<Vec<u64>>)> = events
        .iter()
        .filter_map(|e| match Event::decode(&e.r#type, &e.data).unwrap() {
            Event::TurnStarted(turn) => Some((turn.nudge, turn.inputs)),
            _ => None,
        })
        .collect();
    let sent = (false, Some(vec![work.seq]));
    assert_eq!(turns, [sent.clone(), sent]);
}
