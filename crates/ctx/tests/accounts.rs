//! The account pool: pool accounts shared across profiles with no
//! artifact copies, keyed-create resolution through profile bindings,
//! private-account visibility, `account.assign` validation, and
//! `profile.delete` clearing registry references.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use ctx::config::Config;
use ctx::engine::fake::FakeEngine;
use ctx::profiles::ProfileKind;
use ctx::remote::AccountOwner;
use ctx::sandbox::SandboxDriver;
use ctx::server::{ServeError, Server};
use ctx::wire::{
    AccountAssign, AccountList, AccountListOk, ErrorCode, Frame, Hello, KeyCreate, KeyCreateOk,
    ProfileCreate, ProfileDelete, Request, ResFrame, SessionList, SessionListOk, WireError,
};
use ctx::{Ctx, SessionSpec};
use serde_json::json;
use tempfile::TempDir;
use tokio::net::UnixStream;
use tokio::task::JoinHandle;

#[path = "common/driver.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_driver;
#[path = "common/wire.rs"]
mod common_wire;

use common_driver::FakeDriver;
use common_wire::{Client, connect};

const WAIT: Duration = Duration::from_secs(10);

/// One fake turn that finishes immediately.
const FAST_SCRIPT: &str = "{\"final\":\"done\"}\n{\"exit\":\"completed\"}\n";

/// A daemon over a full core with the fake engine and driver, on a unix
/// socket over the given state directory.
struct Daemon {
    dir: TempDir,
    socket: PathBuf,
    _task: JoinHandle<Result<(), ServeError>>,
}

impl Daemon {
    fn state_dir(&self) -> PathBuf {
        self.dir.path().join("state")
    }
}

async fn daemon() -> Daemon {
    let dir = TempDir::new().unwrap();
    daemon_over(dir).await
}

async fn daemon_over(dir: TempDir) -> Daemon {
    let socket = dir.path().join("ctx.sock");
    let config = Config {
        state_dir: dir.path().join("state"),
        ..Config::default()
    };
    let ctx = Ctx::builder()
        .config(config)
        .driver(Arc::new(FakeDriver::new()) as Arc<dyn SandboxDriver>)
        .engine(Arc::new(FakeEngine::new(FAST_SCRIPT)))
        .build()
        .await
        .unwrap();
    let server = Server::with_core(&ctx);
    let task = {
        let socket = socket.clone();
        tokio::spawn(async move { server.serve_unix(&socket).await })
    };
    wait_for_socket(&socket).await;
    Daemon {
        dir,
        socket,
        _task: task,
    }
}

async fn wait_for_socket(socket: &Path) {
    for _ in 0..1000 {
        if socket.exists() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!("server socket never appeared");
}

/// A host-authority connection: hello with no key.
async fn host_client(socket: &Path) -> Client<UnixStream> {
    let mut client = connect(socket).await;
    common_wire::hello(&mut client, WAIT).await;
    client
}

/// A keyed connection: hello carrying the token.
async fn keyed_client(socket: &Path, token: &str) -> Client<UnixStream> {
    let mut client = connect(socket).await;
    common_wire::send_req(
        &mut client,
        "h",
        &Request::Hello(Hello {
            proto: vec![3],
            key: Some(token.to_owned()),
            caps: Vec::new(),
        }),
    )
    .await;
    let res = common_wire::next_res(&mut client, WAIT).await;
    assert!(res.ok, "keyed hello failed: {res:?}");
    client
}

/// Sends one request and returns its response, skipping interleaved
/// event frames from streamed sessions.
async fn request(client: &mut Client<UnixStream>, id: &str, req: &Request) -> ResFrame {
    common_wire::send_req(client, id, req).await;
    let mut events = Vec::new();
    let res = common_wire::next_res_collecting(client, &mut events, WAIT).await;
    assert_eq!(res.id, id);
    res
}

/// Mints a key over a host-authority connection.
async fn mint_key(socket: &Path, scopes: &[&str], profile: Option<&str>) -> KeyCreateOk {
    let mut c = host_client(socket).await;
    let res = request(
        &mut c,
        "mint",
        &Request::KeyCreate(KeyCreate {
            name: None,
            scopes: scopes.iter().map(|s| (*s).to_owned()).collect(),
            profile: profile.map(str::to_owned),
        }),
    )
    .await;
    assert!(res.ok, "key.create failed: {res:?}");
    serde_json::from_value(res.data.unwrap()).unwrap()
}

fn error(res: &ResFrame) -> &WireError {
    assert!(!res.ok, "expected an error res: {res:?}");
    res.error.as_ref().unwrap()
}

fn profile_create(engine: &str, name: &str) -> Request {
    Request::ProfileCreate(ProfileCreate {
        engine: engine.into(),
        name: name.into(),
        kind: None,
    })
}

fn assign(profile: &str, engine: &str, account: Option<&str>) -> Request {
    Request::AccountAssign(AccountAssign {
        profile: profile.into(),
        engine: engine.into(),
        account: account.map(str::to_owned),
    })
}

async fn account_list(client: &mut Client<UnixStream>, id: &str) -> AccountListOk {
    let res = request(client, id, &Request::AccountList(AccountList {})).await;
    assert!(res.ok, "account.list failed: {res:?}");
    serde_json::from_value(res.data.unwrap()).unwrap()
}

async fn list_sessions(client: &mut Client<UnixStream>, id: &str) -> SessionListOk {
    let res = request(
        client,
        id,
        &Request::SessionList(SessionList { filter: None }),
    )
    .await;
    assert!(res.ok, "session.list failed: {res:?}");
    serde_json::from_value(res.data.unwrap()).unwrap()
}

/// A keyed create: no profiles map, the key's binding resolves them.
fn keyed_create() -> Request {
    Request::SessionCreate(Box::new(SessionSpec {
        engine: "fake".into(),
        model: Some("fake-1".into()),
        prompt: "do the thing".into(),
        ..SessionSpec::default()
    }))
}

/// Reads the creating connection's stream until the session completes.
async fn wait_completed(client: &mut Client<UnixStream>, sid: &str) {
    loop {
        let Frame::Event(event) = common_wire::next_frame(client, WAIT).await else {
            panic!("expected an event frame");
        };
        if event.sid == sid
            && event.r#type == "session.state"
            && event.data["state"] == json!("completed")
        {
            return;
        }
    }
}

#[tokio::test]
async fn one_pool_account_serves_two_profiles_with_one_directory() {
    let d = daemon().await;
    let mut host = host_client(&d.socket).await;

    let res = request(&mut host, "pc", &profile_create("fake", "work")).await;
    assert!(res.ok, "profile.create failed: {res:?}");
    for (id, profile) in [("a1", "alpha"), ("a2", "beta")] {
        let res = request(&mut host, id, &assign(profile, "fake", Some("work"))).await;
        assert!(res.ok, "{id} failed: {res:?}");
    }

    // One account, pool-owned, referenced by both profiles.
    let listed = account_list(&mut host, "al").await;
    assert_eq!(listed.accounts.len(), 1);
    let entry = &listed.accounts[0];
    assert_eq!(
        (entry.engine.as_str(), entry.name.as_str()),
        ("fake", "work")
    );
    assert_eq!(entry.owner, AccountOwner::Pool);
    assert_eq!(entry.kind, Some(ProfileKind::Oauth));
    let binding = [("fake".to_owned(), "work".to_owned())].into();
    assert_eq!(listed.profiles.get("alpha"), Some(&binding));
    assert_eq!(listed.profiles.get("beta"), Some(&binding));

    // Both tenants run sessions that resolve onto the same account.
    let alpha = mint_key(&d.socket, &["sessions"], Some("alpha")).await;
    let beta = mint_key(&d.socket, &["sessions"], Some("beta")).await;
    for token in [&alpha.token, &beta.token] {
        let mut keyed = keyed_client(&d.socket, token).await;
        let res = request(&mut keyed, "c", &keyed_create()).await;
        assert!(res.ok, "keyed create failed: {res:?}");
        let sid = res.data.unwrap()["session"].as_str().unwrap().to_owned();
        wait_completed(&mut keyed, &sid).await;
    }
    let sessions = list_sessions(&mut host, "ls").await;
    assert_eq!(sessions.sessions.len(), 2);
    for row in &sessions.sessions {
        assert_eq!(row.profiles, binding, "session resolved onto the account");
    }

    // The artifacts exist once: no per-profile copy appeared.
    let engine_dir = d.state_dir().join("profiles").join("fake");
    let dirs: Vec<String> = std::fs::read_dir(&engine_dir)
        .unwrap()
        .filter_map(|entry| {
            let entry = entry.unwrap();
            entry
                .path()
                .is_dir()
                .then(|| entry.file_name().to_string_lossy().into_owned())
        })
        .collect();
    assert_eq!(dirs, ["work"], "one credential directory serves both");
}

#[tokio::test]
async fn an_unbound_engine_fails_the_keyed_create_before_any_session_exists() {
    let d = daemon().await;
    let minted = mint_key(&d.socket, &["sessions"], Some("empty")).await;
    let mut keyed = keyed_client(&d.socket, &minted.token).await;

    let res = request(&mut keyed, "c", &keyed_create()).await;
    let e = error(&res);
    assert_eq!(e.code, ErrorCode::Invalid);
    assert!(e.message.contains("fake"), "names the engine: {e:?}");
    assert!(e.message.contains("empty"), "names the profile: {e:?}");

    // The refusal lands before any session or sandbox work.
    let mut host = host_client(&d.socket).await;
    assert!(list_sessions(&mut host, "ls").await.sessions.is_empty());
}

#[tokio::test]
async fn private_accounts_are_invisible_to_others_and_redacted_for_admin() {
    // A private account of profile alpha, seeded as account.login will
    // land it: an ownership row plus a binding in the registry file.
    let dir = TempDir::new().unwrap();
    let state = dir.path().join("state");
    std::fs::create_dir_all(state.join("profiles").join("fake").join("priv")).unwrap();
    std::fs::write(
        state.join("remote.json"),
        json!({
            "keys": [],
            "accounts": {"fake/priv": {"owner": {"profile": "alpha"}}},
            "profiles": {"alpha": {"fake": "priv"}}
        })
        .to_string(),
    )
    .unwrap();
    let d = daemon_over(dir).await;

    let alpha = mint_key(&d.socket, &["accounts"], Some("alpha")).await;
    let beta = mint_key(&d.socket, &["accounts"], Some("beta")).await;
    let admin = mint_key(&d.socket, &["admin"], None).await;

    // The owner's key sees its account whole, and only its own profile.
    let mut a = keyed_client(&d.socket, &alpha.token).await;
    let listed = account_list(&mut a, "la").await;
    assert_eq!(listed.accounts.len(), 1);
    let entry = &listed.accounts[0];
    assert_eq!(entry.name, "priv");
    assert_eq!(entry.owner, AccountOwner::Profile("alpha".to_owned()));
    assert_eq!(entry.kind, Some(ProfileKind::Oauth));
    assert_eq!(
        listed.profiles.keys().collect::<Vec<_>>(),
        ["alpha"],
        "a tenant sees exactly its own profile"
    );

    // Another profile's key sees neither the account nor the binding.
    let mut b = keyed_client(&d.socket, &beta.token).await;
    let listed = account_list(&mut b, "lb").await;
    assert!(listed.accounts.is_empty(), "{listed:?}");
    assert_eq!(listed.profiles.keys().collect::<Vec<_>>(), ["beta"]);

    // Admin sees existence only: engine, name, owner, created.
    let mut adm = keyed_client(&d.socket, &admin.token).await;
    let listed = account_list(&mut adm, "lm").await;
    assert_eq!(listed.accounts.len(), 1);
    let entry = &listed.accounts[0];
    assert_eq!(entry.owner, AccountOwner::Profile("alpha".to_owned()));
    assert!(!entry.created.is_empty());
    assert_eq!(entry.kind, None, "kind is withheld: {entry:?}");
    assert_eq!(entry.account, None, "identity is withheld: {entry:?}");

    // Host authority is exempt from the redaction.
    let mut host = host_client(&d.socket).await;
    let listed = account_list(&mut host, "lh").await;
    assert_eq!(listed.accounts[0].kind, Some(ProfileKind::Oauth));

    // Binding another profile's private account is refused, denied;
    // binding it to its own profile stands.
    let res = request(&mut adm, "steal", &assign("beta", "fake", Some("priv"))).await;
    assert_eq!(error(&res).code, ErrorCode::Denied);
    let res = request(&mut host, "own", &assign("alpha", "fake", Some("priv"))).await;
    assert!(res.ok, "same-profile assign failed: {res:?}");
}

#[tokio::test]
async fn account_assign_validates_and_gates_by_scope() {
    let d = daemon().await;
    let mut host = host_client(&d.socket).await;

    // A name with no credential directory is not an account.
    let res = request(&mut host, "nx", &assign("alpha", "fake", Some("nope"))).await;
    let e = error(&res);
    assert_eq!(e.code, ErrorCode::Invalid);
    assert!(e.message.contains("fake/nope"), "{e:?}");

    // Last write wins, and null clears the binding.
    for name in ["one", "two"] {
        let res = request(&mut host, name, &profile_create("fake", name)).await;
        assert!(res.ok, "profile.create failed: {res:?}");
    }
    let res = request(&mut host, "b1", &assign("p", "fake", Some("one"))).await;
    assert!(res.ok, "{res:?}");
    let res = request(&mut host, "b2", &assign("p", "fake", Some("two"))).await;
    assert!(res.ok, "{res:?}");
    let listed = account_list(&mut host, "l1").await;
    assert_eq!(
        listed.profiles.get("p"),
        Some(&[("fake".to_owned(), "two".to_owned())].into())
    );
    let res = request(&mut host, "b3", &assign("p", "fake", None)).await;
    assert!(res.ok, "{res:?}");
    let listed = account_list(&mut host, "l2").await;
    assert_eq!(listed.profiles.get("p"), Some(&BTreeMap::new()));

    // account.assign is outside every non-admin scope; account.list
    // needs the accounts scope.
    let accounts_key = mint_key(&d.socket, &["accounts"], Some("p")).await;
    let mut ak = keyed_client(&d.socket, &accounts_key.token).await;
    let res = request(&mut ak, "aa", &assign("p", "fake", Some("two"))).await;
    assert_eq!(error(&res).code, ErrorCode::Denied);
    assert!(account_list(&mut ak, "al").await.accounts.is_empty());

    let sessions_key = mint_key(&d.socket, &["sessions"], Some("p")).await;
    let mut sk = keyed_client(&d.socket, &sessions_key.token).await;
    let res = request(&mut sk, "sl", &Request::AccountList(AccountList {})).await;
    assert_eq!(error(&res).code, ErrorCode::Denied);
}

#[tokio::test]
async fn profile_delete_clears_registry_references_and_completes_after_a_crash() {
    let d = daemon().await;
    let mut host = host_client(&d.socket).await;

    let res = request(&mut host, "pc", &profile_create("fake", "work")).await;
    assert!(res.ok, "{res:?}");
    for (id, profile) in [("a1", "alpha"), ("a2", "beta")] {
        let res = request(&mut host, id, &assign(profile, "fake", Some("work"))).await;
        assert!(res.ok, "{res:?}");
    }

    // The delete removes the directory and every reference before it
    // answers.
    let res = request(
        &mut host,
        "del",
        &Request::ProfileDelete(ProfileDelete {
            engine: "fake".into(),
            name: "work".into(),
        }),
    )
    .await;
    assert!(res.ok, "profile.delete failed: {res:?}");
    let listed = account_list(&mut host, "l1").await;
    assert!(listed.accounts.is_empty(), "{listed:?}");
    assert_eq!(listed.profiles.get("alpha"), Some(&BTreeMap::new()));
    assert_eq!(listed.profiles.get("beta"), Some(&BTreeMap::new()));
    assert!(
        !d.state_dir()
            .join("profiles")
            .join("fake")
            .join("work")
            .exists()
    );

    // A crash between directory removal and registry cleanup leaves a
    // referenced account with no directory; the repeated delete
    // completes the cleanup and answers ok, and only then does the
    // account read gone.
    let res = request(&mut host, "pc2", &profile_create("fake", "gone")).await;
    assert!(res.ok, "{res:?}");
    let res = request(&mut host, "a3", &assign("alpha", "fake", Some("gone"))).await;
    assert!(res.ok, "{res:?}");
    std::fs::remove_dir_all(d.state_dir().join("profiles").join("fake").join("gone")).unwrap();

    let delete = Request::ProfileDelete(ProfileDelete {
        engine: "fake".into(),
        name: "gone".into(),
    });
    let res = request(&mut host, "del2", &delete).await;
    assert!(res.ok, "crash-completion delete failed: {res:?}");
    let listed = account_list(&mut host, "l2").await;
    assert_eq!(listed.profiles.get("alpha"), Some(&BTreeMap::new()));

    // With nothing left on disk or in the registry, the delete is a
    // plain miss.
    let res = request(&mut host, "del3", &delete).await;
    assert_eq!(error(&res).code, ErrorCode::NotFound);
}
