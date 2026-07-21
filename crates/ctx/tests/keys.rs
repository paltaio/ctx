//! Host-side key management over the wire: minting, listing, and
//! revoking against the daemon's key registry, on the host-authority
//! unix socket.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use ctx::Ctx;
use ctx::config::Config;
use ctx::sandbox::SandboxDriver;
use ctx::server::{ServeError, Server};
use ctx::wire::{
    ErrorCode, KeyCreate, KeyCreateOk, KeyList, KeyListOk, KeyRevoke, Request, ResFrame,
};
use serde_json::Value;
use tempfile::TempDir;
use tokio::net::UnixStream;
use tokio::task::JoinHandle;

#[path = "common/driver.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_driver;
#[path = "common/wire.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_wire;

use common_driver::FakeDriver;
use common_wire::{Client, connect};

const WAIT: Duration = Duration::from_secs(5);

/// A daemon over a full core with a fake sandbox driver; key management
/// never touches sandboxes.
struct Daemon {
    _dir: TempDir,
    socket: PathBuf,
    _task: JoinHandle<Result<(), ServeError>>,
}

async fn daemon() -> Daemon {
    let dir = TempDir::new().unwrap();
    let socket = dir.path().join("ctx.sock");
    let config = Config {
        state_dir: dir.path().join("state"),
        ..Config::default()
    };
    let ctx = Ctx::builder()
        .config(config)
        .driver(Arc::new(FakeDriver::new()) as Arc<dyn SandboxDriver>)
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
        _dir: dir,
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

async fn client(d: &Daemon) -> Client<UnixStream> {
    let mut client = connect(&d.socket).await;
    common_wire::hello(&mut client, WAIT).await;
    client
}

async fn request(client: &mut Client<UnixStream>, id: &str, req: &Request) -> ResFrame {
    common_wire::send_req(client, id, req).await;
    let res = common_wire::next_res(client, WAIT).await;
    assert_eq!(res.id, id);
    res
}

fn error_code(res: &ResFrame) -> ErrorCode {
    assert!(!res.ok, "expected an error res: {res:?}");
    res.error.as_ref().unwrap().code
}

fn create_req(name: Option<&str>, scopes: &[&str], profile: Option<&str>) -> Request {
    Request::KeyCreate(KeyCreate {
        name: name.map(str::to_owned),
        scopes: scopes.iter().map(|s| (*s).to_owned()).collect(),
        profile: profile.map(str::to_owned),
    })
}

async fn list_keys(client: &mut Client<UnixStream>, id: &str) -> (KeyListOk, Value) {
    let res = request(client, id, &Request::KeyList(KeyList {})).await;
    assert!(res.ok, "key.list failed: {res:?}");
    let data = res.data.unwrap();
    let ok: KeyListOk = serde_json::from_value(data.clone()).unwrap();
    (ok, data)
}

fn field_names(value: &Value) -> Vec<&str> {
    let mut names: Vec<&str> = value
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    names.sort_unstable();
    names
}

#[tokio::test]
async fn mint_list_and_revoke_round_trip() {
    let d = daemon().await;
    let mut c = client(&d).await;

    let res = request(
        &mut c,
        "mint",
        &create_req(Some("laptop"), &["sessions", "read"], Some("default")),
    )
    .await;
    assert!(res.ok, "key.create failed: {res:?}");
    let data = res.data.unwrap();
    assert_eq!(field_names(&data), ["key", "token"]);
    assert_eq!(
        field_names(&data["key"]),
        ["created", "hint", "id", "name", "profile", "scopes"]
    );
    let minted: KeyCreateOk = serde_json::from_value(data).unwrap();
    assert!(minted.token.starts_with("ctx_"));
    assert_eq!(minted.token.len(), 4 + 64);
    assert_eq!(minted.key.hint, minted.token[..12]);
    assert!(minted.key.id.starts_with("k_"));
    assert_eq!(minted.key.name.as_deref(), Some("laptop"));
    assert_eq!(minted.key.scopes, ["sessions", "read"]);
    assert_eq!(minted.key.profile.as_deref(), Some("default"));

    let (listed, raw) = list_keys(&mut c, "list1").await;
    assert_eq!(listed.keys.len(), 1);
    let row = &listed.keys[0];
    assert_eq!(row.id, minted.key.id);
    assert_eq!(row.hint, minted.key.hint);
    assert_eq!(row.scopes, ["sessions", "read"]);
    assert_eq!(row.created, minted.key.created);
    assert_eq!(row.revoked, None);
    assert_eq!(
        field_names(&raw["keys"][0]),
        [
            "created", "hint", "id", "name", "profile", "revoked", "scopes"
        ]
    );
    let raw_line = serde_json::to_string(&raw).unwrap();
    assert!(!raw_line.contains(&minted.token), "list echoed the token");
    assert!(!raw_line.contains("hash"), "list carried the hash");

    let res = request(
        &mut c,
        "revoke",
        &Request::KeyRevoke(KeyRevoke {
            key: minted.key.id.clone(),
        }),
    )
    .await;
    assert!(res.ok, "key.revoke failed: {res:?}");
    assert_eq!(res.data, None);

    let (listed, _) = list_keys(&mut c, "list2").await;
    assert_eq!(listed.keys.len(), 1, "revoked rows stay listed");
    assert_eq!(listed.keys[0].id, minted.key.id);
    assert!(listed.keys[0].revoked.is_some());

    // Re-revoking is an ok no-op keeping the original stamp.
    let stamp = listed.keys[0].revoked.clone();
    let res = request(
        &mut c,
        "again",
        &Request::KeyRevoke(KeyRevoke {
            key: minted.key.id.clone(),
        }),
    )
    .await;
    assert!(res.ok, "re-revoke failed: {res:?}");
    let (listed, _) = list_keys(&mut c, "list3").await;
    assert_eq!(listed.keys[0].revoked, stamp);
}

#[tokio::test]
async fn key_create_rejects_bad_input_as_invalid() {
    let d = daemon().await;
    let mut c = client(&d).await;

    let res = request(&mut c, "scope", &create_req(None, &["write"], None)).await;
    assert_eq!(error_code(&res), ErrorCode::Invalid);
    assert!(res.error.unwrap().message.contains("write"));

    let res = request(&mut c, "empty", &create_req(None, &[], None)).await;
    assert_eq!(error_code(&res), ErrorCode::Invalid);

    let res = request(
        &mut c,
        "profile",
        &create_req(None, &["read"], Some("../escape")),
    )
    .await;
    assert_eq!(error_code(&res), ErrorCode::Invalid);

    let (listed, _) = list_keys(&mut c, "list").await;
    assert!(listed.keys.is_empty(), "rejected creates mint nothing");
}

#[tokio::test]
async fn key_revoke_of_an_unknown_id_is_not_found() {
    let d = daemon().await;
    let mut c = client(&d).await;

    let res = request(
        &mut c,
        "revoke",
        &Request::KeyRevoke(KeyRevoke {
            key: "k_0000000000000000".to_owned(),
        }),
    )
    .await;
    assert_eq!(error_code(&res), ErrorCode::NotFound);
}

#[tokio::test]
async fn the_token_rides_exactly_one_response() {
    let d = daemon().await;
    let mut c = client(&d).await;

    let res = request(&mut c, "mint", &create_req(None, &["admin"], None)).await;
    assert!(res.ok, "key.create failed: {res:?}");
    let create_line = serde_json::to_string(&res).unwrap();
    let minted: KeyCreateOk = serde_json::from_value(res.data.unwrap()).unwrap();
    assert_eq!(create_line.matches(&minted.token).count(), 1);

    let (_, list_raw) = list_keys(&mut c, "list").await;
    let list_line = serde_json::to_string(&list_raw).unwrap();
    assert_eq!(list_line.matches(&minted.token).count(), 0);
    assert_eq!(list_line.matches(&minted.key.hint).count(), 1);
}

#[tokio::test]
async fn keys_survive_a_daemon_restart() {
    let dir = TempDir::new().unwrap();
    let state_dir = dir.path().join("state");
    let mint = {
        let socket = dir.path().join("ctx1.sock");
        let ctx = Ctx::builder()
            .config(Config {
                state_dir: state_dir.clone(),
                ..Config::default()
            })
            .driver(Arc::new(FakeDriver::new()) as Arc<dyn SandboxDriver>)
            .build()
            .await
            .unwrap();
        let server = Server::with_core(&ctx);
        let task = {
            let server = server.clone();
            let socket = socket.clone();
            tokio::spawn(async move { server.serve_unix(&socket).await })
        };
        wait_for_socket(&socket).await;
        let mut c = connect(&socket).await;
        common_wire::hello(&mut c, WAIT).await;
        let res = request(&mut c, "mint", &create_req(Some("kept"), &["admin"], None)).await;
        assert!(res.ok, "key.create failed: {res:?}");
        let minted: KeyCreateOk = serde_json::from_value(res.data.unwrap()).unwrap();
        server.shutdown();
        task.await.unwrap().unwrap();
        minted
    };

    let socket = dir.path().join("ctx2.sock");
    let ctx = Ctx::builder()
        .config(Config {
            state_dir,
            ..Config::default()
        })
        .driver(Arc::new(FakeDriver::new()) as Arc<dyn SandboxDriver>)
        .build()
        .await
        .unwrap();
    let server = Server::with_core(&ctx);
    let _task = {
        let socket = socket.clone();
        tokio::spawn(async move { server.serve_unix(&socket).await })
    };
    wait_for_socket(&socket).await;
    let mut c = connect(&socket).await;
    common_wire::hello(&mut c, WAIT).await;
    let (listed, _) = list_keys(&mut c, "list").await;
    assert_eq!(listed.keys.len(), 1);
    assert_eq!(listed.keys[0].id, mint.key.id);
    assert_eq!(listed.keys[0].name.as_deref(), Some("kept"));
}
