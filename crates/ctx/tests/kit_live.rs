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
//! Run explicitly (needs the local docker daemon, claude auth, a
//! logged-in host codex, the sandbox image build context, and an
//! auth-gated MCP endpoint):
//! `CTX_LIVE_MCP_URL=https://mcp.example/mcp CTX_LIVE_MCP_AUTH='<header value>' \
//!  cargo test -p ctx --test kit_live -- --ignored --test-threads 1`
//!
//! Claude auth is a logged-in host claude, or an Anthropic-compatible
//! proxy named by `CTX_LIVE_CLAUDE_AUTH_TOKEN` and
//! `CTX_LIVE_CLAUDE_BASE_URL`; `CTX_LIVE_CLAUDE_MODEL` replaces the
//! `claude-sonnet-5-5` pin.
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

use ctx::wire::{Event, Request, SessionCreate, ToolFinished, ToolStarted};
use futures_util::FutureExt;
use serde_json::Value;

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
#[path = "common/rig.rs"]
mod common_rig;
#[path = "common/sandbox.rs"]
#[expect(dead_code, reason = "this binary creates no sandboxes of its own")]
mod common_sandbox;
#[path = "common/shim.rs"]
#[expect(dead_code, reason = "this binary uses only the shim builder")]
mod common_shim;
#[path = "common/wire.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_wire;
use common_live::{LiveEngine, build_test_image, claude_proxied, seed_engine};
use common_rig::{
    Client, collect_json_lines, hello, request, result_text, spawn_daemon, teardown, wait_completed,
};
use common_wire::connect;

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
    let daemon = spawn_daemon(state.path()).await;
    Rig { state, daemon }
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
    hello(&mut client).await;
    let mut sids = Vec::new();
    let outcome = AssertUnwindSafe(body(&mut client, &rig, &mut sids))
        .catch_unwind()
        .await;
    teardown(rig.state.path(), &mut rig.daemon, &sids, outcome).await;
}

/// The claude half: the kit MCP server registers from the authored
/// config, the per-server allowlist admits the call under `dontAsk`,
/// the engine's MCP client reaches the auth-gated endpoint through the
/// loopback proxy, and the stream carries the real
/// `mcp__<server>__<tool>` call, labeled with a display name, with an ok
/// `tool_result`. On the host login the call follows a `ToolSearch`
/// select of the deferred tool; through a claude proxy, where claude
/// turns tool search off, no `ToolSearch` call appears.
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
        if claude_proxied() {
            // claude turns tool search off under a custom
            // `ANTHROPIC_BASE_URL`, so the MCP tool is called directly.
            assert!(
                !starts.iter().any(|t| t.tool == "toolsearch"),
                "no ToolSearch call on the proxy route: {starts:#?}"
            );
        } else {
            let select = starts
                .iter()
                .find(|t| {
                    t.tool == "toolsearch"
                        && t.args.to_string().contains(&format!("mcp__{SERVER}__"))
                })
                .unwrap_or_else(|| {
                    panic!("no ToolSearch select for the deferred tool: {starts:#?}")
                });
            let select_finish = finish_of(&events, &select.call_id)
                .expect("the ToolSearch call closes with a tool.finished");
            assert!(select_finish.ok, "ToolSearch failed: {select_finish:?}");
            eprintln!(
                "claude ToolSearch: args {} -> result {:?}",
                select.args, select_finish.result
            );
        }

        let call = starts
            .iter()
            .find(|t| t.tool.starts_with(&format!("mcp__{SERVER}__")))
            .unwrap_or_else(|| panic!("no mcp__{SERVER}__* tool_use in the stream: {starts:#?}"));
        // The label's text depends on the server's tool metadata, so only
        // its presence is fixed.
        let display_name = call
            .display_name
            .as_deref()
            .unwrap_or_else(|| panic!("the MCP tool.started carries a display name: {call:#?}"));
        eprintln!("claude MCP display name: {display_name:?}");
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
/// The turn runs on the app-server drive, which maps the raw
/// `mcpToolCall` item to a `mcp__<server>__<tool>` call with an ok
/// `tool.finished`.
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

        let starts = tool_starts(&events);
        let call = starts
            .iter()
            .find(|t| t.tool.starts_with(&format!("mcp__{SERVER}__")))
            .unwrap_or_else(|| panic!("no mcp__{SERVER}__* call in the stream: {starts:#?}"));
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
            "codex MCP call: {} args {} -> ok, result bytes {}",
            call.tool,
            call.args,
            finish.result.as_ref().map_or(0, |r| r.to_string().len())
        );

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
        collect_json_lines(&session_dir.join("raw"), "", &mut raw);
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
