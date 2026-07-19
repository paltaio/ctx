//! The egress proxy driven by raw HTTP proxy clients over a temp unix
//! socket: allowlisted forwarding, denials naming the domain, the
//! CONNECT port pin, and target-failure 502s.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use ctx::egress::EgressPolicy;
use ctx::egress::proxy::EgressProxy;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, UnixStream};

#[path = "common/http.rs"]
#[expect(dead_code, reason = "this binary uses only the fixed-body origin")]
mod common_http;
use common_http::origin;

struct Proxy {
    server: Arc<EgressProxy>,
    socket: PathBuf,
    _dir: tempfile::TempDir,
}

async fn start(hosts: &[&str]) -> Proxy {
    start_policy(EgressPolicy::new(hosts.iter().map(ToString::to_string))).await
}

async fn start_policy(policy: EgressPolicy) -> Proxy {
    let dir = tempfile::tempdir().unwrap();
    let server = Arc::new(EgressProxy::new());
    let socket = server
        .serve_session("s1", dir.path(), policy)
        .await
        .unwrap();
    Proxy {
        server,
        socket,
        _dir: dir,
    }
}

/// Sends one CONNECT and reads the response head; the connection is
/// dropped without exercising the tunnel, which closes it server-side.
async fn connect_head(socket: &Path, authority: &str) -> String {
    let mut conn = UnixStream::connect(socket).await.unwrap();
    conn.write_all(format!("CONNECT {authority} HTTP/1.1\r\nHost: {authority}\r\n\r\n").as_bytes())
        .await
        .unwrap();
    let mut head = vec![0u8; 1024];
    let n = conn.read(&mut head).await.unwrap();
    String::from_utf8_lossy(&head[..n]).into_owned()
}

/// Sends one proxy request and reads the response until the proxy
/// closes; every request carries `Connection: close` so it does.
async fn roundtrip(socket: &Path, request: &str) -> String {
    let mut conn = UnixStream::connect(socket).await.unwrap();
    conn.write_all(request.as_bytes()).await.unwrap();
    let mut response = Vec::new();
    conn.read_to_end(&mut response).await.unwrap();
    String::from_utf8_lossy(&response).into_owned()
}

#[tokio::test]
async fn an_allowlisted_plain_request_is_forwarded_end_to_end() {
    let port = origin("hello").await;
    let proxy = start(&["127.0.0.1"]).await;
    let response = roundtrip(
        &proxy.socket,
        &format!(
            "GET http://127.0.0.1:{port}/hello HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
        ),
    )
    .await;
    assert!(response.starts_with("HTTP/1.1 200"), "{response}");
    assert!(response.ends_with("hello"), "{response}");
}

#[tokio::test]
async fn a_plain_request_off_the_allowlist_is_a_403_naming_the_domain() {
    let proxy = start(&["allowed.example"]).await;
    let response = roundtrip(
        &proxy.socket,
        "GET http://denied.example/ HTTP/1.1\r\nHost: denied.example\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert!(response.starts_with("HTTP/1.1 403"), "{response}");
    assert!(response.contains("denied.example"), "{response}");
}

#[tokio::test]
async fn a_policy_update_admits_a_previously_refused_host_on_new_connections() {
    let port = origin("hello").await;
    let proxy = start(&["allowed.example"]).await;
    let request = format!(
        "GET http://127.0.0.1:{port}/hello HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
    );
    let refused = roundtrip(&proxy.socket, &request).await;
    assert!(refused.starts_with("HTTP/1.1 403"), "{refused}");
    assert!(
        refused.contains("domain 127.0.0.1 is not in the egress allowlist"),
        "{refused}"
    );
    proxy
        .server
        .update_policy("s1", EgressPolicy::new(["127.0.0.1".to_owned()]));
    let admitted = roundtrip(&proxy.socket, &request).await;
    assert!(admitted.starts_with("HTTP/1.1 200"), "{admitted}");
    assert!(admitted.ends_with("hello"), "{admitted}");
}

#[tokio::test]
async fn connect_off_port_443_is_refused_for_a_bare_allowlist_entry() {
    // A live listener stands in for a real target: the pin must reject
    // its port before any tunnel opens.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let proxy = start(&["127.0.0.1"]).await;
    let response = roundtrip(
        &proxy.socket,
        &format!(
            "CONNECT 127.0.0.1:{port} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
        ),
    )
    .await;
    assert!(response.starts_with("HTTP/1.1 403"), "{response}");
    assert!(
        response.contains(&format!(
            "port {port} on 127.0.0.1 is not in the egress allowlist"
        )),
        "{response}"
    );
}

#[tokio::test]
async fn a_ported_entry_unpins_connect_for_exactly_that_port() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let proxy = start(&[&format!("127.0.0.1:{port}")]).await;
    let response = connect_head(&proxy.socket, &format!("127.0.0.1:{port}")).await;
    assert!(response.starts_with("HTTP/1.1 200"), "{response}");
    // The entry admits its own port only; 443 is not restored.
    let denied = roundtrip(
        &proxy.socket,
        "CONNECT 127.0.0.1:443 HTTP/1.1\r\nHost: 127.0.0.1:443\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert!(denied.starts_with("HTTP/1.1 403"), "{denied}");
}

#[tokio::test]
async fn open_mode_tunnels_connect_to_any_port_of_any_host() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let proxy = start(&["*"]).await;
    let response = connect_head(&proxy.socket, &format!("127.0.0.1:{port}")).await;
    assert!(response.starts_with("HTTP/1.1 200"), "{response}");
}

#[tokio::test]
async fn a_deny_entry_refuses_with_the_deny_wording_in_open_mode() {
    let policy = ctx::egress::EgressPolicy::compose(
        [],
        ctx::egress::EgressMode::Open,
        &[],
        &["denied.example".to_owned()],
    )
    .unwrap();
    let proxy = start_policy(policy).await;
    let response = roundtrip(
        &proxy.socket,
        "GET http://denied.example/ HTTP/1.1\r\nHost: denied.example\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert!(response.starts_with("HTTP/1.1 403"), "{response}");
    assert!(
        response.contains("domain denied.example is denied by the egress policy"),
        "{response}"
    );
}

#[tokio::test]
async fn connect_off_the_allowlist_is_a_403_naming_the_domain() {
    let proxy = start(&["allowed.example"]).await;
    let response = roundtrip(
        &proxy.socket,
        "CONNECT denied.example:443 HTTP/1.1\r\nHost: denied.example:443\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert!(response.starts_with("HTTP/1.1 403"), "{response}");
    assert!(response.contains("denied.example"), "{response}");
}

#[tokio::test]
async fn an_unreachable_target_is_a_502_not_a_hang() {
    // Bind a port and free it, so the dial is refused.
    let port = TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let proxy = start(&["127.0.0.1"]).await;
    let response = roundtrip(
        &proxy.socket,
        &format!(
            "GET http://127.0.0.1:{port}/ HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
        ),
    )
    .await;
    assert!(response.starts_with("HTTP/1.1 502"), "{response}");
}

#[tokio::test]
async fn the_socket_is_world_connectable() {
    let proxy = start(&[]).await;
    let mode = std::fs::metadata(&proxy.socket)
        .unwrap()
        .permissions()
        .mode();
    assert_eq!(mode & 0o777, 0o666);
}

#[tokio::test]
async fn stop_session_tears_the_socket_down() {
    let proxy = start(&["127.0.0.1"]).await;
    proxy.server.stop_session("s1").await;
    assert!(UnixStream::connect(&proxy.socket).await.is_err());
}
