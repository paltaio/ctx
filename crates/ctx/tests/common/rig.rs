//! Shared daemon rig for live wire tests: boots `ctx serve` on a
//! prepared state dir, drives requests and event reads under the live
//! stage budget, and tears the daemon down killing every session the
//! test registered, with direct sandbox destruction as the fallback.
//! Result-text and store-scanning helpers cover the post-run
//! assertions.
//!
//! Including binaries must also declare the sibling `common_image` and
//! `common_wire` modules this rig builds on.

use std::fs;
use std::path::Path;
use std::time::Duration;

use ctx::sandbox::{DeploymentScope, DockerDriver, SESSION_LABEL, STATE_DIR_LABEL, SandboxDriver};
use ctx::wire::{
    Event, Frame, FrameCodec, Hello, ReqFrame, Request, ResFrame, SessionKill, SessionState,
    Shutdown,
};
use futures_util::{SinkExt, StreamExt};
use serde_json::Value;
use tokio::net::UnixStream;
use tokio_util::codec::Framed;

use crate::common_image::TEST_TAG;
use crate::common_wire::{self, send_req};

/// How long one live stage may take; each is at most a few cheap-model
/// turns.
pub(crate) const STAGE_WAIT: Duration = Duration::from_mins(5);

pub(crate) type Client = common_wire::Client<UnixStream>;

/// Waits for the daemon's socket to appear, failing fast when the
/// daemon exits first.
pub(crate) async fn wait_for_socket(socket: &Path, daemon: &mut tokio::process::Child) {
    for _ in 0..600 {
        if socket.exists() {
            return;
        }
        if let Some(status) = daemon.try_wait().unwrap() {
            panic!("the daemon exited before serving: {status:?}");
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    panic!("the daemon socket never appeared");
}

/// Writes the test-image config into the state dir, boots `ctx serve`
/// on it, and waits for its socket at `<state>/ctx.sock`.
pub(crate) async fn spawn_daemon(state_dir: &Path) -> tokio::process::Child {
    fs::write(
        state_dir.join("config.toml"),
        format!("[sandbox]\nimage = \"{TEST_TAG}\"\n"),
    )
    .unwrap();
    let socket = state_dir.join("ctx.sock");
    let mut daemon = tokio::process::Command::new(env!("CARGO_BIN_EXE_ctx"))
        .arg("serve")
        .arg("--socket")
        .arg(&socket)
        .arg("--state-dir")
        .arg(state_dir)
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    wait_for_socket(&socket, &mut daemon).await;
    daemon
}

pub(crate) async fn hello(client: &mut Client) {
    common_wire::hello(client, STAGE_WAIT).await;
}

/// One request on a quiet connection: the next frame is its response.
pub(crate) async fn request(client: &mut Client, id: &str, req: &Request) -> ResFrame {
    send_req(client, id, req).await;
    let res = common_wire::next_res(client, STAGE_WAIT).await;
    assert_eq!(res.id, id);
    res
}

/// Reads the session's event frames until the predicate holds over
/// everything seen, skipping frames from other sessions; panics past
/// the stage deadline.
pub(crate) async fn expect_events(
    client: &mut Client,
    sid: &str,
    what: &str,
    pred: impl Fn(&[Event]) -> bool,
) -> Vec<Event> {
    let deadline = tokio::time::Instant::now() + STAGE_WAIT;
    let mut seen = Vec::new();
    loop {
        if pred(&seen) {
            return seen;
        }
        let Some(remaining) = deadline.checked_duration_since(tokio::time::Instant::now()) else {
            panic!("timed out waiting for {what}; seen: {seen:#?}");
        };
        let frame = tokio::time::timeout(remaining, common_wire::next_frame(client, STAGE_WAIT))
            .await
            .unwrap_or_else(|_| panic!("timed out waiting for {what}; seen: {seen:#?}"));
        match frame {
            Frame::Event(event) if event.sid == sid => {
                seen.push(Event::decode(&event.r#type, &event.data).unwrap());
            }
            Frame::Event(_) => {}
            other => panic!("expected an event frame, got {other:?}"),
        }
    }
}

/// Waits for the session to complete and returns everything seen.
pub(crate) async fn wait_completed(client: &mut Client, sid: &str) -> Vec<Event> {
    expect_events(client, sid, "the completed session", |events| {
        events
            .iter()
            .any(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Completed))
    })
    .await
}

/// The first session.result text.
pub(crate) fn result_text(events: &[Event]) -> String {
    events
        .iter()
        .find_map(|e| match e {
            Event::SessionResult(r) => Some(r.text.clone()),
            _ => None,
        })
        .expect("the completed session leaves a session.result")
}

/// Best-effort cleanup on a fresh connection: kill the sessions'
/// sandboxes, then stop the daemon.
pub(crate) async fn shutdown_daemon(socket: &Path, sids: &[String]) -> Result<(), String> {
    let stream = UnixStream::connect(socket)
        .await
        .map_err(|e| format!("cannot connect for cleanup: {e}"))?;
    let mut client = Framed::new(stream, FrameCodec);
    let mut steps = vec![(
        "h".to_owned(),
        Request::Hello(Hello {
            proto: vec![3],
            ..Hello::default()
        }),
    )];
    for (n, sid) in sids.iter().enumerate() {
        steps.push((
            format!("kill{n}"),
            Request::SessionKill(SessionKill {
                session: sid.clone(),
            }),
        ));
    }
    steps.push(("bye".to_owned(), Request::Shutdown(Shutdown {})));
    for (id, req) in steps {
        let frame =
            Frame::Req(ReqFrame::new(&id, &req).map_err(|e| format!("encode failed: {e}"))?);
        client
            .send(&frame)
            .await
            .map_err(|e| format!("send failed: {e}"))?;
        loop {
            let item = tokio::time::timeout(Duration::from_mins(1), client.next())
                .await
                .map_err(|_| format!("timed out on cleanup {id}"))?
                .ok_or_else(|| format!("connection closed on cleanup {id}"))?
                .map_err(|e| format!("cleanup transport failed: {e}"))?
                .map_err(|e| format!("cleanup frame failed: {e}"))?;
            match item {
                Frame::Res(res) if res.id == id => {
                    if !res.ok {
                        return Err(format!("cleanup {id} refused: {res:?}"));
                    }
                    break;
                }
                _ => {}
            }
        }
    }
    Ok(())
}

/// Destroys any container of this state dir's deployment still carrying
/// a session label, for when the daemon could not be asked to clean up.
pub(crate) async fn destroy_leftover_sandboxes(state_dir: &Path, sids: &[String]) {
    let driver = DockerDriver::connect().expect("the daemon endpoint should parse");
    let digest = DeploymentScope::resolve(state_dir).digest;
    for sid in sids {
        let leftover = driver
            .list(&[
                format!("{SESSION_LABEL}={sid}"),
                format!("{STATE_DIR_LABEL}={digest}"),
            ])
            .await
            .expect("the labeled containers should list");
        for info in leftover {
            eprintln!("destroying leaked sandbox {}", info.id.as_str());
            driver
                .destroy(&info.id)
                .await
                .expect("the sandbox should be destroyed");
        }
    }
}

/// Tears the rig down whatever the body did: asks the daemon to kill
/// every registered session and exit, destroys the labeled sandboxes
/// directly when the daemon cannot be asked, then re-raises the body's
/// panic.
pub(crate) async fn teardown(
    state_dir: &Path,
    daemon: &mut tokio::process::Child,
    sids: &[String],
    outcome: Result<(), Box<dyn std::any::Any + Send>>,
) {
    let cleanup = shutdown_daemon(&state_dir.join("ctx.sock"), sids).await;
    let exited = tokio::time::timeout(Duration::from_mins(1), daemon.wait()).await;
    if exited.is_err() {
        let _ = daemon.start_kill();
        let _ = daemon.wait().await;
    }
    if let Err(reason) = &cleanup {
        eprintln!("daemon cleanup failed ({reason}); destroying sandboxes directly");
        destroy_leftover_sandboxes(state_dir, sids).await;
    }
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
    cleanup.expect("the daemon should kill the sessions and shut down");
    let status = exited
        .expect("the daemon should exit after shutdown")
        .unwrap();
    assert!(
        status.success(),
        "the daemon should exit cleanly: {status:?}"
    );
}

/// Every line of every file under a directory tree whose name carries
/// the needle, parsed as JSON.
pub(crate) fn collect_json_lines(dir: &Path, needle: &str, into: &mut Vec<Value>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_json_lines(&path, needle, into);
        } else if path
            .file_name()
            .is_some_and(|name| name.to_string_lossy().contains(needle))
        {
            into.extend(
                fs::read_to_string(&path)
                    .unwrap_or_default()
                    .lines()
                    .filter_map(|line| serde_json::from_str::<Value>(line).ok()),
            );
        }
    }
}
