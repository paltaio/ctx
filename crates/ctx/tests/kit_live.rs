//! Live kit turns through the wire, ignored by default: a reference kit
//! carrying one http MCP server, one claude skill, and a memory
//! directory is authored into the daemon state dir, and pinned turns on
//! both engines exercise it end to end - the engine's own MCP client
//! transiting the loopback egress proxy under `network_mode: none` with
//! header auth, the per-server tool allowlist admitting the claude
//! call, the codex-native http server mapping in the authored
//! `config.toml`, the kit skill firing through the `Skill` tool, and
//! kit memory persisting across sessions.
//!
//! Run explicitly (needs the local docker daemon, logged-in host claude
//! and codex, the sandbox image build context, and an auth-gated MCP
//! endpoint):
//! `CTX_LIVE_MCP_URL=https://mcp.example/mcp CTX_LIVE_MCP_AUTH='<header value>' \
//!  cargo test -p ctx --test kit_live -- --ignored --test-threads 1`
//!
//! `CTX_LIVE_MCP_URL` is a streamable-http MCP endpoint exposing a
//! `resolve-library-id` tool; `CTX_LIVE_MCP_AUTH` is the literal
//! `Authorization` header value it requires. Both reach the kit
//! manifest on disk and the sandbox only; neither is ever printed.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]
#![expect(
    clippy::print_stderr,
    reason = "build progress and probe observations go to the test log"
)]

use std::collections::BTreeMap;
use std::fs;
use std::panic::AssertUnwindSafe;
use std::path::Path;
use std::time::Duration;

use ctx::sandbox::{DeploymentScope, DockerDriver, SESSION_LABEL, STATE_DIR_LABEL, SandboxDriver};
use ctx::wire::{
    Event, Frame, FrameCodec, Hello, ReqFrame, Request, SessionCreate, SessionKill, SessionState,
    Shutdown, ToolFinished, ToolStarted,
};
use futures_util::{FutureExt, SinkExt, StreamExt};
use serde_json::Value;
use tokio::net::UnixStream;
use tokio_util::codec::Framed;

#[path = "common/credentials.rs"]
mod common_credentials;
#[path = "common/exec.rs"]
mod common_exec;
#[path = "common/image.rs"]
mod common_image;
#[path = "common/live.rs"]
#[expect(
    dead_code,
    reason = "this binary uses only the image builder and profile seeding"
)]
mod common_live;
#[path = "common/sandbox.rs"]
#[expect(dead_code, reason = "this binary creates no sandboxes of its own")]
mod common_sandbox;
#[path = "common/shim.rs"]
#[expect(dead_code, reason = "this binary uses only the shim builder")]
mod common_shim;
#[path = "common/wire.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_wire;
use common_image::TEST_TAG;
use common_live::{LiveEngine, build_test_image, seed_engine};
use common_wire::{connect, send_req};

/// How long one stage may take; each is at most one cheap-model turn.
const STAGE_WAIT: Duration = Duration::from_mins(5);

/// The reference kit and its pieces.
const KIT: &str = "ref";
const SERVER: &str = "docs";
const SKILL: &str = "greet";

/// The marker the kit skill's body instructs the model to reply with;
/// seeing it in the result proves the skill content loaded.
const SKILL_MARKER: &str = "KIT-SKILL-OK";

/// The marker one session writes into kit memory for the next to read.
const MEMORY_MARKER: &str = "kit-memory-ok";

/// The MCP endpoint URL, from the runner's env.
fn mcp_url() -> String {
    std::env::var("CTX_LIVE_MCP_URL")
        .expect("CTX_LIVE_MCP_URL must carry the MCP endpoint URL (streamable http)")
}

/// The literal `Authorization` header value, from the runner's env.
fn mcp_auth() -> String {
    std::env::var("CTX_LIVE_MCP_AUTH")
        .expect("CTX_LIVE_MCP_AUTH must carry the endpoint's Authorization header value")
}

/// The endpoint's host, for the kit's egress allow entry.
fn mcp_host(url: &str) -> String {
    let rest = url.split_once("://").map_or(url, |(_, r)| r);
    let host = rest.split(['/', ':']).next().unwrap_or_default();
    assert!(!host.is_empty(), "CTX_LIVE_MCP_URL carries no host");
    host.to_owned()
}

/// A TOML basic-string literal.
fn toml_string(value: &str) -> String {
    format!("\"{}\"", value.replace('\\', "\\\\").replace('"', "\\\""))
}

/// Authors the reference kit into the state dir: the manifest with one
/// http MCP server (auth header and egress host from the runner's env)
/// and one claude-gated skill, the skill directory, and `memory/`.
fn write_reference_kit(state_dir: &Path, url: &str, auth: &str) {
    let dir = state_dir.join("kits").join(KIT);
    fs::create_dir_all(dir.join("memory")).unwrap();
    let skill_dir = dir.join("skills").join(SKILL);
    fs::create_dir_all(&skill_dir).unwrap();
    fs::write(
        skill_dir.join("SKILL.md"),
        format!(
            "---\nname: {SKILL}\ndescription: A greeting skill. Use when the user asks to run \
             the {SKILL} skill.\n---\n\nWhen invoked, reply with exactly this marker string and \
             nothing else:\n\n{SKILL_MARKER}\n"
        ),
    )
    .unwrap();
    fs::write(
        dir.join("kit.toml"),
        format!(
            "[[skills]]\nname = {skill}\nengines = [\"claude\"]\n\n\
             [[mcp]]\nname = {server}\ntransport = \"http\"\nurl = {url_lit}\n\
             headers = {{ Authorization = {auth} }}\negress = [{host}]\n",
            skill = toml_string(SKILL),
            server = toml_string(SERVER),
            url_lit = toml_string(url),
            auth = toml_string(auth),
            host = toml_string(&mcp_host(url)),
        ),
    )
    .unwrap();
}

type Client = common_wire::Client<UnixStream>;

/// One live daemon on a seeded state dir carrying the reference kit.
struct Rig {
    state: tempfile::TempDir,
    daemon: tokio::process::Child,
}

impl Rig {
    fn socket(&self) -> std::path::PathBuf {
        self.state.path().join("ctx.sock")
    }
}

async fn wait_for_socket(socket: &Path, daemon: &mut tokio::process::Child) {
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

/// Boots `ctx serve` on a fresh state dir seeded with each engine's
/// default profile and pinned binary, the test image tag, and the
/// reference kit.
async fn start_rig(engines: &[LiveEngine]) -> Rig {
    // Both env vars are read before any expensive setup, so a run
    // missing one fails immediately.
    let url = mcp_url();
    let auth = mcp_auth();
    build_test_image().await;
    let state = tempfile::tempdir().unwrap();
    for engine in engines {
        seed_engine(state.path(), engine).await;
    }
    write_reference_kit(state.path(), &url, &auth);
    fs::write(
        state.path().join("config.toml"),
        format!("[sandbox]\nimage = \"{TEST_TAG}\"\n"),
    )
    .unwrap();
    let socket = state.path().join("ctx.sock");
    let mut daemon = tokio::process::Command::new(env!("CARGO_BIN_EXE_ctx"))
        .arg("serve")
        .arg("--socket")
        .arg(&socket)
        .arg("--state-dir")
        .arg(state.path())
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    wait_for_socket(&socket, &mut daemon).await;
    Rig { state, daemon }
}

/// One request on a quiet connection: the next frame is its response.
async fn request(client: &mut Client, id: &str, req: &Request) -> ctx::wire::ResFrame {
    send_req(client, id, req).await;
    let res = common_wire::next_res(client, STAGE_WAIT).await;
    assert_eq!(res.id, id);
    res
}

/// Creates one kitted session on the rig's daemon and returns its id.
async fn create_kit_session(client: &mut Client, engine: &LiveEngine, prompt: &str) -> String {
    let effort = (engine.id == "codex").then(|| "low".to_owned());
    let res = request(
        client,
        "c",
        &Request::SessionCreate(Box::new(SessionCreate {
            engine: engine.id.to_owned(),
            model: Some(engine.model.to_owned()),
            effort,
            prompt: prompt.to_owned(),
            profiles: BTreeMap::from([(engine.id.to_owned(), "default".to_owned())]),
            kit: Some(KIT.to_owned()),
            ..SessionCreate::default()
        })),
    )
    .await;
    assert!(res.ok, "session.create failed: {res:?}");
    res.data.unwrap()["session"].as_str().unwrap().to_owned()
}

/// Reads the session's event frames until the predicate holds over
/// everything seen; panics past the stage deadline.
async fn expect_events(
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
async fn wait_completed(client: &mut Client, sid: &str) -> Vec<Event> {
    expect_events(client, sid, "the completed session", |events| {
        events
            .iter()
            .any(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Completed))
    })
    .await
}

/// The first session.result text.
fn result_text(events: &[Event]) -> String {
    events
        .iter()
        .find_map(|e| match e {
            Event::SessionResult(r) => Some(r.text.clone()),
            _ => None,
        })
        .expect("the completed session leaves a session.result")
}

/// The tool.started events, in order.
fn tool_starts(events: &[Event]) -> Vec<&ToolStarted> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::ToolStarted(t) => Some(t),
            _ => None,
        })
        .collect()
}

/// The tool.finished closing the call id.
fn finish_of<'a>(events: &'a [Event], call_id: &str) -> Option<&'a ToolFinished> {
    events.iter().find_map(|e| match e {
        Event::ToolFinished(f) if f.call_id == call_id => Some(f),
        _ => None,
    })
}

/// Best-effort cleanup on a fresh connection: kill the sessions'
/// sandboxes, then stop the daemon.
async fn shutdown_daemon(socket: &Path, sids: &[String]) -> Result<(), String> {
    let stream = UnixStream::connect(socket)
        .await
        .map_err(|e| format!("cannot connect for cleanup: {e}"))?;
    let mut client = Framed::new(stream, FrameCodec);
    let mut steps = vec![("h".to_owned(), Request::Hello(Hello { proto: vec![2] }))];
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
async fn destroy_leftover_sandboxes(state_dir: &Path, sids: &[String]) {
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

/// Runs the body against a fresh rig and one wire client, then shuts
/// the daemon down whatever the body did, killing every session the
/// body registered.
async fn with_rig(
    engines: &[LiveEngine],
    body: impl AsyncFnOnce(&mut Client, &Rig, &mut Vec<String>),
) {
    let mut rig = start_rig(engines).await;
    let socket = rig.socket();
    let mut client = connect(&socket).await;
    common_wire::hello(&mut client, STAGE_WAIT).await;
    let mut sids = Vec::new();
    let outcome = AssertUnwindSafe(body(&mut client, &rig, &mut sids))
        .catch_unwind()
        .await;
    let cleanup = shutdown_daemon(&socket, &sids).await;
    let exited = tokio::time::timeout(Duration::from_mins(1), rig.daemon.wait()).await;
    if exited.is_err() {
        let _ = rig.daemon.start_kill();
        let _ = rig.daemon.wait().await;
    }
    if let Err(reason) = &cleanup {
        eprintln!("daemon cleanup failed ({reason}); destroying sandboxes directly");
        destroy_leftover_sandboxes(rig.state.path(), &sids).await;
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

/// Every line of every file under a directory tree, parsed as JSON.
fn collect_json_lines(dir: &Path, into: &mut Vec<Value>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_json_lines(&path, into);
        } else {
            into.extend(
                fs::read_to_string(&path)
                    .unwrap_or_default()
                    .lines()
                    .filter_map(|line| serde_json::from_str::<Value>(line).ok()),
            );
        }
    }
}

/// The claude half: the kit MCP server registers from the authored
/// config, the per-server allowlist admits the call under `dontAsk`,
/// the engine's MCP client reaches the auth-gated endpoint through the
/// loopback proxy, and the stream carries the deferred-tool two-step -
/// a `ToolSearch` select, then the real `mcp__<server>__<tool>` call
/// with an ok `tool_result`.
#[tokio::test]
#[ignore = "requires the local docker daemon, claude credentials, CTX_LIVE_MCP_URL, and CTX_LIVE_MCP_AUTH"]
async fn a_claude_kit_turn_calls_the_kit_mcp_tool_through_the_proxy() {
    let engine = LiveEngine::claude();
    with_rig(std::slice::from_ref(&engine), async |client, _rig, sids| {
        let prompt = format!(
            "Use the mcp__{SERVER}__resolve-library-id tool to look up the library id for \
             react. Then reply with exactly: done"
        );
        let sid = create_kit_session(client, &engine, &prompt).await;
        sids.push(sid.clone());
        let events = wait_completed(client, &sid).await;

        let starts = tool_starts(&events);
        let select = starts
            .iter()
            .find(|t| {
                t.tool == "toolsearch" && t.args.to_string().contains(&format!("mcp__{SERVER}__"))
            })
            .unwrap_or_else(|| panic!("no ToolSearch select for the deferred tool: {starts:#?}"));
        let select_finish = finish_of(&events, &select.call_id)
            .expect("the ToolSearch call closes with a tool.finished");
        assert!(select_finish.ok, "ToolSearch failed: {select_finish:?}");
        eprintln!(
            "claude ToolSearch: args {} -> result {:?}",
            select.args, select_finish.result
        );

        let call = starts
            .iter()
            .find(|t| t.tool.starts_with(&format!("mcp__{SERVER}__")))
            .unwrap_or_else(|| panic!("no mcp__{SERVER}__* tool_use in the stream: {starts:#?}"));
        let finish =
            finish_of(&events, &call.call_id).expect("the MCP call closes with a tool.finished");
        assert!(
            finish.ok,
            "the MCP call should succeed through the proxy: {finish:?}"
        );
        assert!(
            finish.result.is_some(),
            "the MCP tool.finished carries a result payload"
        );
        eprintln!(
            "claude MCP call: {} args {} -> ok, result bytes {}",
            call.tool,
            call.args,
            finish.result.as_ref().map_or(0, |r| r.to_string().len())
        );
        eprintln!("claude MCP result text: {:?}", result_text(&events));
    })
    .await;
}

/// The kit skill loads from the authored plugin and fires as a real
/// `Skill` `tool_use` named `<kit>:<skill>`; the reply carrying the skill
/// body's marker proves the content reached the model.
#[tokio::test]
#[ignore = "requires the local docker daemon, claude credentials, CTX_LIVE_MCP_URL, and CTX_LIVE_MCP_AUTH"]
async fn a_claude_kit_turn_invokes_the_kit_skill() {
    let engine = LiveEngine::claude();
    with_rig(std::slice::from_ref(&engine), async |client, _rig, sids| {
        let prompt = format!("Invoke the {KIT}:{SKILL} skill and follow its instructions.");
        let sid = create_kit_session(client, &engine, &prompt).await;
        sids.push(sid.clone());
        let events = wait_completed(client, &sid).await;

        let starts = tool_starts(&events);
        let skill = starts
            .iter()
            .find(|t| t.tool == "skill" && t.args.to_string().contains(SKILL))
            .unwrap_or_else(|| panic!("no Skill tool_use naming {SKILL}: {starts:#?}"));
        eprintln!("claude Skill call: args {}", skill.args);

        let text = result_text(&events);
        assert!(
            text.contains(SKILL_MARKER),
            "the reply carries the skill body's marker: {text:?}"
        );
        eprintln!("claude skill result: {text:?}");
    })
    .await;
}

/// The codex half: the kit server rides the authored `config.toml` as a
/// native streamable-http `mcp_servers` entry, and the engine's MCP
/// client reaches the auth-gated endpoint through the loopback proxy.
/// The call is observed in the raw stream and the rollout; the
/// normalized event stream has no MCP tool vocabulary, so the raw
/// stream is the strongest observable.
#[tokio::test]
#[ignore = "requires the local docker daemon, codex credentials, CTX_LIVE_MCP_URL, and CTX_LIVE_MCP_AUTH"]
async fn a_codex_kit_turn_calls_the_kit_mcp_tool_through_the_proxy() {
    let engine = LiveEngine::codex();
    with_rig(std::slice::from_ref(&engine), async |client, rig, sids| {
        let prompt = format!(
            "Use the resolve-library-id tool from the {SERVER} MCP server to look up the \
             library id for react. Then reply with exactly: done"
        );
        let sid = create_kit_session(client, &engine, &prompt).await;
        sids.push(sid.clone());
        let events = wait_completed(client, &sid).await;
        eprintln!("codex MCP result text: {:?}", result_text(&events));

        let session_dir = rig.state.path().join("sessions").join(&sid);
        let config = fs::read_to_string(session_dir.join("engine/codex/config.toml")).unwrap();
        assert!(
            config.contains(&format!("[mcp_servers.{SERVER}]")),
            "the authored config carries the kit server table"
        );
        assert!(
            config.contains(&mcp_url()),
            "the server entry carries the endpoint URL"
        );
        assert!(
            config.contains(&format!("[mcp_servers.{SERVER}.http_headers]")),
            "the server entry carries the auth header table"
        );

        let mut raw = Vec::new();
        collect_json_lines(&session_dir.join("raw"), &mut raw);
        let calls: Vec<&Value> = raw
            .iter()
            .filter(|v| {
                v.pointer("/params/item/type").and_then(Value::as_str) == Some("mcpToolCall")
            })
            .collect();
        assert!(
            !calls.is_empty(),
            "the raw stream carries an mcpToolCall item"
        );
        let completed = calls
            .iter()
            .any(|v| v.pointer("/params/item/status").and_then(Value::as_str) == Some("completed"));
        assert!(
            completed,
            "an mcpToolCall item completes: {:#?}",
            calls
                .iter()
                .map(|v| v.pointer("/params/item/status"))
                .collect::<Vec<_>>()
        );
        for call in &calls {
            eprintln!(
                "codex mcpToolCall item: server {:?} tool {:?} status {:?}",
                call.pointer("/params/item/server"),
                call.pointer("/params/item/tool"),
                call.pointer("/params/item/status"),
            );
        }
    })
    .await;
}

/// Kit memory is one directory bind-mounted into every session of the
/// kit: a file one session writes under `/ctx/memory` is on the host
/// under the kit's `memory/` and visible to a second session.
#[tokio::test]
#[ignore = "requires the local docker daemon, claude credentials, CTX_LIVE_MCP_URL, and CTX_LIVE_MCP_AUTH"]
async fn kit_memory_written_in_one_session_is_visible_in_a_second() {
    let engine = LiveEngine::claude();
    with_rig(std::slice::from_ref(&engine), async |client, rig, sids| {
        let write_prompt = format!(
            "Run exactly this shell command: echo {MEMORY_MARKER} > /ctx/memory/note.txt\n\
             Then reply with exactly: done"
        );
        let sid = create_kit_session(client, &engine, &write_prompt).await;
        sids.push(sid.clone());
        wait_completed(client, &sid).await;

        let host_note = rig
            .state
            .path()
            .join("kits")
            .join(KIT)
            .join("memory/note.txt");
        let content =
            fs::read_to_string(&host_note).expect("the memory file lands host-side under the kit");
        assert_eq!(content.trim(), MEMORY_MARKER);
        eprintln!("kit memory host-side: {content:?}");

        let read_prompt = "Reply with exactly the contents of the file /ctx/memory/note.txt";
        let sid = create_kit_session(client, &engine, read_prompt).await;
        sids.push(sid.clone());
        let events = wait_completed(client, &sid).await;
        let text = result_text(&events);
        assert!(
            text.contains(MEMORY_MARKER),
            "the second session reads the first session's memory: {text:?}"
        );
        eprintln!("kit memory second-session read: {text:?}");
    })
    .await;
}
