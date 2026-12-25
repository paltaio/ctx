//! The engines whose provider hosts a session reaches: the profiled
//! ones and the root engine. Requests go through the session's own proxy
//! socket and `ctx fetch`, and only to loopback names, which stand in
//! for the provider hosts.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use ctx::config::Config;
use ctx::egress::EgressMode;
use ctx::engine::Engine;
use ctx::profiles::{self, ProfileEnv};
use ctx::sandbox::SandboxDriver;
use ctx::store::{FsStore, Store};
use ctx::wire::{EgressSpec, ForkWorkspace, SessionState};
use ctx::{Ctx, ForkSpec, SessionSpec};
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixStream;

#[path = "common/core.rs"]
#[expect(dead_code, reason = "this binary scripts its own turns")]
mod common_core;
#[path = "common/driver.rs"]
#[expect(dead_code, reason = "this binary uses only the constructor")]
mod common_driver;
#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
#[path = "common/helper.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_helper;
#[path = "common/http.rs"]
#[expect(dead_code, reason = "this binary uses only the fixed-body origin")]
mod common_http;
use common_core::{harness_socket, root_token};
use common_driver::FakeDriver;
use common_fake::{
    EXIT_OK, ScriptEngine, create_spec, final_line, held_turn, lines, slow_turn, spawn_spec,
    wait_state, wait_text,
};
use common_helper::{call, request};
use common_http::origin;

/// The provider hosts. The origin answers on the first two; nothing
/// listens on the third, so an admitted request to it fails at the dial.
const ALPHA_HOST: &str = "127.0.0.1";
const BETA_HOST: &str = "localhost";
const GAMMA_HOST: &str = "127.0.0.2";

/// The base-URL key alpha declares.
const BASE_URL_KEY: &str = "ALPHA_BASE_URL";

const BODY: &str = "origin answer";

struct Rig {
    ctx: Ctx,
    store: FsStore,
    port: u16,
    dir: TempDir,
}

/// A core serving alpha, beta and gamma beside the engines every core
/// registers. The scripts are alpha's and beta's turns; a turn past them
/// completes at once.
async fn core(state_dir: &Path, alpha: &[String], beta: &[String]) -> Ctx {
    let alpha =
        ScriptEngine::configured("alpha", &[ALPHA_HOST], alpha).with_base_url_keys(&[BASE_URL_KEY]);
    let mut builder = Ctx::builder()
        .config(Config {
            state_dir: state_dir.to_owned(),
            ..Config::default()
        })
        .driver(Arc::new(FakeDriver::new()) as Arc<dyn SandboxDriver>);
    for engine in [
        alpha,
        ScriptEngine::configured("beta", &[BETA_HOST], beta),
        ScriptEngine::configured("gamma", &[GAMMA_HOST], &[]),
    ] {
        builder = builder.engine(engine as Arc<dyn Engine>);
    }
    builder.build().await.unwrap()
}

async fn rig(alpha: &[String], beta: &[String]) -> Rig {
    let dir = tempfile::tempdir().unwrap();
    Rig {
        ctx: core(dir.path(), alpha, beta).await,
        store: FsStore::open(dir.path()).unwrap(),
        port: origin(BODY).await,
        dir,
    }
}

/// A create on the first engine, with a profile for each.
fn spec(engines: &[&str]) -> SessionSpec {
    let mut spec = create_spec("start");
    engines[0].clone_into(&mut spec.engine);
    spec.profiles = engines
        .iter()
        .map(|engine| ((*engine).to_owned(), "default".to_owned()))
        .collect();
    spec
}

impl Rig {
    async fn create(&self, spec: SessionSpec) -> String {
        let session = self.ctx.create_session(spec).await.unwrap();
        session.id().to_owned()
    }

    async fn connection(&self, sid: &str) -> UnixStream {
        let socket = self.ctx.store().run_dir(sid).unwrap().join("proxy.sock");
        UnixStream::connect(socket).await.unwrap()
    }

    /// The proxy's whole answer to a plain request.
    async fn forward(&self, sid: &str, host: &str, port: u16) -> String {
        let mut conn = self.connection(sid).await;
        let request = format!(
            "GET http://{host}:{port}/ HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n"
        );
        conn.write_all(request.as_bytes()).await.unwrap();
        let mut answer = String::new();
        conn.read_to_string(&mut answer).await.unwrap();
        answer
    }

    /// The connection after a CONNECT, and the first bytes of the answer.
    async fn connect(&self, sid: &str, host: &str, port: u16) -> (UnixStream, String) {
        let mut conn = self.connection(sid).await;
        let request = format!("CONNECT {host}:{port} HTTP/1.1\r\nHost: {host}:{port}\r\n\r\n");
        conn.write_all(request.as_bytes()).await.unwrap();
        let mut head = vec![0; 1024];
        let n = conn.read(&mut head).await.unwrap();
        head.truncate(n);
        (conn, String::from_utf8(head).unwrap())
    }

    /// Whether the proxy admits `host`, as (plain request, tunnel). The
    /// tunnel goes to port 443, where an admitted one may still fail to
    /// connect.
    async fn proxied(&self, sid: &str, host: &str) -> (bool, bool) {
        let forward = self.forward(sid, host, self.port).await;
        let (_, tunnel) = self.connect(sid, host, 443).await;
        (admitted(&forward, host), admitted(&tunnel, host))
    }

    async fn fetch(&self, sid: &str, token: &str, url: &str) -> Value {
        call(
            harness_socket(&self.ctx, sid),
            request("fetch", token, json!({ "url": url })),
        )
        .await
    }

    /// Whether `ctx fetch` admits `host`, as (http, https).
    async fn fetched(&self, sid: &str, token: &str, host: &str) -> (bool, bool) {
        let port = self.port;
        let http = self
            .fetch(sid, token, &format!("http://{host}:{port}/"))
            .await;
        let https = self.fetch(sid, token, &format!("https://{host}/")).await;
        (fetch_admitted(&http, host), fetch_admitted(&https, host))
    }
}

fn refusal(host: &str) -> String {
    format!("domain {host} is not in the egress allowlist")
}

/// Whether a proxy answer is anything but the allowlist's refusal.
fn admitted(answer: &str, host: &str) -> bool {
    let refused = answer.starts_with("HTTP/1.1 403");
    assert_eq!(refused, answer.contains(&refusal(host)), "{answer}");
    !refused
}

/// Whether a fetch answer is anything but the allowlist's refusal.
fn fetch_admitted(answer: &Value, host: &str) -> bool {
    let refused = answer["error"]["code"] == "denied";
    assert_eq!(
        refused,
        answer["error"]["message"] == refusal(host).as_str(),
        "{answer}"
    );
    !refused
}

const YES: (bool, bool) = (true, true);
const NO: (bool, bool) = (false, false);

#[tokio::test]
async fn egress_is_scoped_to_session_engines() {
    let rig = rig(&[held_turn("alpha-1", "working")], &[]).await;
    let sid = rig.create(spec(&["alpha"])).await;
    wait_text(&rig.store, &sid, "working").await;
    let token = root_token(&rig.ctx, &sid).await;

    assert!(
        rig.forward(&sid, ALPHA_HOST, rig.port)
            .await
            .ends_with(BODY)
    );
    let own = format!("http://{ALPHA_HOST}:{}/", rig.port);
    assert_eq!(rig.fetch(&sid, &token, &own).await["data"]["body"], BODY);
    assert_eq!(rig.proxied(&sid, ALPHA_HOST).await, YES);
    assert_eq!(rig.fetched(&sid, &token, ALPHA_HOST).await, YES);

    for host in [BETA_HOST, GAMMA_HOST] {
        assert_eq!(rig.proxied(&sid, host).await, NO, "{host}");
        assert_eq!(rig.fetched(&sid, &token, host).await, NO, "{host}");
    }
}

#[tokio::test]
async fn a_spawn_and_a_switch_onto_a_profiled_engine_need_no_policy_refresh() {
    let rig = rig(
        &[held_turn("alpha-1", "root on alpha")],
        &[
            held_turn("beta-1", "child on beta"),
            held_turn("beta-2", "root on beta"),
        ],
    )
    .await;
    let refreshes = Arc::new(AtomicUsize::new(0));
    let manager = rig.ctx.manager();
    manager.set_egress_refresher({
        let refreshes = Arc::clone(&refreshes);
        Box::new(move |_| {
            refreshes.fetch_add(1, Ordering::Relaxed);
        })
    });
    let sid = rig.create(spec(&["alpha", "beta"])).await;
    wait_text(&rig.store, &sid, "root on alpha").await;
    assert_eq!(rig.proxied(&sid, ALPHA_HOST).await, YES);
    assert_eq!(rig.proxied(&sid, BETA_HOST).await, YES);

    let mut child = spawn_spec("help");
    child.engine = Some("beta".to_owned());
    let child = manager.spawn_agent(&sid, "a1", child).await.unwrap();
    wait_text(&rig.store, &sid, "child on beta").await;
    let token = manager.agent_token(&sid, &child).unwrap();
    assert_eq!(rig.proxied(&sid, BETA_HOST).await, YES);
    assert_eq!(rig.fetched(&sid, &token, BETA_HOST).await, YES);

    manager
        .send(
            &sid,
            None,
            "to beta",
            Some("fake-2"),
            None,
            Some("beta"),
            true,
            true,
        )
        .await
        .unwrap();
    wait_text(&rig.store, &sid, "root on beta").await;
    let token = root_token(&rig.ctx, &sid).await;
    for host in [ALPHA_HOST, BETA_HOST] {
        assert_eq!(rig.proxied(&sid, host).await, YES, "{host}");
        assert_eq!(rig.fetched(&sid, &token, host).await, YES, "{host}");
    }
    assert_eq!(rig.proxied(&sid, GAMMA_HOST).await, NO);
    assert_eq!(refreshes.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn a_restart_admits_the_profiled_and_root_engines_and_not_an_unprofiled_agents() {
    let mut rig = rig(
        &[slow_turn("root done")],
        &[lines(&[final_line("child done"), EXIT_OK.to_owned()])],
    )
    .await;
    // Created on gamma, then switched to alpha, with a child on beta.
    let sid = rig.create(spec(&["gamma", "alpha", "beta"])).await;
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    let session = rig.ctx.session(&sid).await.unwrap();
    session
        .send_with_engine("to alpha", "alpha", Some("fake-1"), None)
        .await
        .unwrap();
    drop(session);
    let manager = rig.ctx.manager();
    let mut child = spawn_spec("help");
    child.engine = Some("beta".to_owned());
    manager.spawn_agent(&sid, "a1", child).await.unwrap();
    drop(manager);
    let mut meta = settled(&rig.store, &sid).await;

    // Dropping the core unlinks the socket from a task of its own, which
    // must not hit the next core's socket at the same path.
    let socket = rig.store.run_dir(&sid).unwrap().join("proxy.sock");
    let Rig { ctx, .. } = rig;
    drop(ctx);
    until("the old proxy socket never went away", || !socket.exists()).await;

    // The profiles keep only alpha: gamma stays the session's root engine
    // and beta only the child's.
    assert_eq!(meta.config.engine, "gamma");
    assert_eq!(meta.agents["a1"].engine, "alpha");
    assert_eq!(meta.agents["a2"].engine, "beta");
    meta.config.profiles.retain(|engine, _| engine == "alpha");
    rig.store.write_meta(&sid, &meta).unwrap();

    rig.ctx = core(rig.dir.path(), &[], &[]).await;
    rig.ctx.adopt_session(&sid).await.unwrap();
    assert_eq!(rig.proxied(&sid, BETA_HOST).await, NO);
    for host in [ALPHA_HOST, GAMMA_HOST] {
        assert_eq!(rig.proxied(&sid, host).await, YES, "{host}");
    }
}

#[tokio::test]
async fn a_fork_reaches_the_engine_it_adds_and_its_parent_does_not() {
    let rig = rig(&[], &[]).await;
    let parent = rig.create(spec(&["alpha"])).await;
    wait_state(&rig.store, &parent, SessionState::Completed).await;
    settled(&rig.store, &parent).await;

    let fork = |profiles: BTreeMap<String, String>| {
        rig.ctx.fork_session(ForkSpec {
            session: parent.clone(),
            seq: None,
            workspace: ForkWorkspace::Fresh,
            engine: None,
            model: None,
            effort: None,
            profiles,
        })
    };
    let plain = fork(BTreeMap::new()).await.unwrap();
    let wider = fork(BTreeMap::from([("beta".to_owned(), "default".to_owned())]))
        .await
        .unwrap();
    for (sid, beta) in [
        (plain.session.id(), NO),
        (wider.session.id(), YES),
        (parent.as_str(), NO),
    ] {
        assert_eq!(rig.proxied(sid, ALPHA_HOST).await, YES, "{sid}");
        assert_eq!(rig.proxied(sid, BETA_HOST).await, beta, "{sid}");
        assert_eq!(rig.proxied(sid, GAMMA_HOST).await, NO, "{sid}");
    }
}

#[tokio::test]
async fn a_profile_switch_swaps_the_base_url_and_keeps_the_engines() {
    const OLD_PROXY: &str = "127.0.0.3";
    const NEW_PROXY: &str = "127.0.0.4";
    let rig = rig(&[], &[]).await;
    for (name, host) in [("p1", OLD_PROXY), ("p2", NEW_PROXY)] {
        let env = ProfileEnv {
            env: BTreeMap::from([(BASE_URL_KEY.to_owned(), format!("https://{host}"))]),
            ..ProfileEnv::default()
        };
        profiles::save_env(rig.dir.path(), "alpha", name, &env).unwrap();
    }
    let mut create = spec(&["alpha"]);
    create.profiles = BTreeMap::from([("alpha".to_owned(), "p1".to_owned())]);
    let sid = rig.create(create).await;
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(rig.proxied(&sid, OLD_PROXY).await, YES);
    assert_eq!(rig.proxied(&sid, NEW_PROXY).await, NO);

    let manager = rig.ctx.manager();
    manager.set_profile(&sid, "alpha", "p2").await.unwrap();
    // The proxy takes the new policy from a task of its own.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while rig.proxied(&sid, NEW_PROXY).await != YES {
        assert!(
            tokio::time::Instant::now() < deadline,
            "the switch never reached the proxy"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(rig.proxied(&sid, OLD_PROXY).await, NO);
    assert_eq!(rig.proxied(&sid, ALPHA_HOST).await, YES);
    assert_eq!(rig.proxied(&sid, BETA_HOST).await, NO);
}

#[tokio::test]
async fn a_deny_rule_holds_for_the_host_of_an_engine_out_of_scope() {
    let rig = rig(&[], &[]).await;
    let mut create = spec(&["alpha"]);
    create.egress = Some(EgressSpec {
        mode: Some(EgressMode::Open),
        allow: Vec::new(),
        deny: vec![ALPHA_HOST.to_owned(), BETA_HOST.to_owned()],
    });
    let sid = rig.create(create).await;

    let denied = format!("domain {BETA_HOST} is denied by the egress policy");
    let forward = rig.forward(&sid, BETA_HOST, rig.port).await;
    assert!(forward.starts_with("HTTP/1.1 403"), "{forward}");
    assert!(forward.contains(&denied), "{forward}");
    let (_, tunnel) = rig.connect(&sid, BETA_HOST, rig.port).await;
    assert!(tunnel.starts_with("HTTP/1.1 403"), "{tunnel}");
    assert!(tunnel.contains(&denied), "{tunnel}");

    // The session's own provider host is immune, and open mode still
    // admits a host no rule names.
    let (mut conn, head) = rig.connect(&sid, ALPHA_HOST, rig.port).await;
    assert!(head.starts_with("HTTP/1.1 200"), "{head}");
    conn.write_all(b"GET / HTTP/1.1\r\n\r\n").await.unwrap();
    let mut answer = String::new();
    conn.read_to_string(&mut answer).await.unwrap();
    assert!(answer.ends_with(BODY), "{answer}");
    assert_eq!(rig.proxied(&sid, GAMMA_HOST).await, YES);
}

#[tokio::test]
async fn an_allow_rule_admits_the_host_of_an_engine_out_of_scope() {
    let rig = rig(&[], &[]).await;
    let mut create = spec(&["alpha"]);
    create.egress = Some(EgressSpec {
        mode: None,
        allow: vec![BETA_HOST.to_owned()],
        deny: Vec::new(),
    });
    let sid = rig.create(create).await;
    assert_eq!(rig.proxied(&sid, BETA_HOST).await, YES);
    assert_eq!(rig.proxied(&sid, GAMMA_HOST).await, NO);
}

#[tokio::test]
async fn a_profile_for_an_unregistered_engine_admits_nothing() {
    let rig = rig(&[], &[]).await;
    let sid = rig.create(spec(&["alpha", "ghost"])).await;
    assert_eq!(rig.proxied(&sid, ALPHA_HOST).await, YES);
    assert_eq!(rig.proxied(&sid, BETA_HOST).await, NO);
}

/// Polls until `done` holds; panics with `what` after ten seconds.
async fn until(what: &str, mut done: impl FnMut() -> bool) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while !done() {
        assert!(tokio::time::Instant::now() < deadline, "{what}");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// The stored meta once the session completed with every agent finished
/// and the root's last turn anchored.
async fn settled(store: &FsStore, sid: &str) -> ctx::store::SessionMeta {
    let mut meta = store.read_meta(sid).unwrap();
    until("the session never settled", || {
        meta = store.read_meta(sid).unwrap();
        meta.state == SessionState::Completed
            && !meta.agents["a1"].anchors.is_empty()
            && meta.agents.values().all(|agent| agent.status.is_some())
    })
    .await;
    meta
}
