//! `ctx-shim init`: the sandbox's pid 1.
//!
//! Two jobs, both running until the container dies. The reaper collects
//! children re-parented onto pid 1 so no zombie lingers. The net bridge
//! listens on loopback and relays each accepted TCP connection onto the
//! host's proxy socket, which is how engines in a network-less container
//! reach the egress proxy through plain `HTTP_PROXY` env.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use nix::sys::wait::{WaitPidFlag, WaitStatus, waitpid};
use tokio::net::{TcpListener, TcpStream, UnixStream};
use tokio::signal::unix::{SignalKind, signal};
use tokio::task::JoinSet;

/// Where the net bridge listens inside the sandbox.
const DEFAULT_BRIDGE_ADDR: &str = "127.0.0.1:18080";
/// Where the host's egress proxy socket is mounted.
const DEFAULT_PROXY_SOCK: &str = "/ctx/sock/proxy.sock";
/// The env var overriding the bridge listen address.
const BRIDGE_ADDR_ENV: &str = "CTX_BRIDGE_ADDR";
/// The env var overriding the proxy socket path.
const PROXY_SOCK_ENV: &str = "CTX_PROXY_SOCK";

pub(crate) fn run() -> ExitCode {
    let addr = std::env::var(BRIDGE_ADDR_ENV).unwrap_or_else(|_| DEFAULT_BRIDGE_ADDR.to_owned());
    let sock = std::env::var(PROXY_SOCK_ENV).unwrap_or_else(|_| DEFAULT_PROXY_SOCK.to_owned());
    match serve(&addr, PathBuf::from(sock)) {
        // Unreachable in practice: serve runs until the process is killed.
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("ctx-shim: {message}");
            ExitCode::FAILURE
        }
    }
}

#[tokio::main(flavor = "current_thread")]
async fn serve(addr: &str, proxy: PathBuf) -> Result<(), String> {
    let listener = TcpListener::bind(addr)
        .await
        .map_err(|e| format!("cannot listen on {addr}: {e}"))?;
    tokio::join!(bridge(listener, proxy), reap());
    Ok(())
}

/// Accepts loopback connections and relays each onto the proxy socket,
/// forever. A connection that fails only drops itself.
async fn bridge(listener: TcpListener, proxy: PathBuf) {
    let proxy: Arc<Path> = Arc::from(proxy);
    let mut conns = JoinSet::new();
    loop {
        tokio::select! {
            accepted = listener.accept() => match accepted {
                Ok((conn, _)) => {
                    conns.spawn(relay(conn, Arc::clone(&proxy)));
                }
                // Accept failures are transient (fd pressure, aborted
                // handshakes); back off instead of spinning.
                Err(_) => tokio::time::sleep(Duration::from_millis(100)).await,
            },
            Some(_finished) = conns.join_next() => {}
        }
    }
}

/// Shuttles bytes both ways until either side closes.
async fn relay(mut conn: TcpStream, proxy: Arc<Path>) {
    let Ok(mut upstream) = UnixStream::connect(&*proxy).await else {
        return;
    };
    let _ = tokio::io::copy_bidirectional(&mut conn, &mut upstream).await;
}

/// Reaps exited children, forever. `SIGCHLD` wakes the reaper; each wake
/// collects every exited child, so coalesced signals lose nothing.
async fn reap() {
    match signal(SignalKind::child()) {
        Ok(mut sigchld) => loop {
            if sigchld.recv().await.is_none() {
                return poll_reap().await;
            }
            reap_now();
        },
        // No SIGCHLD stream: fall back to polling.
        Err(_) => poll_reap().await,
    }
}

async fn poll_reap() {
    loop {
        tokio::time::sleep(Duration::from_secs(1)).await;
        reap_now();
    }
}

/// Collects every already-exited child without blocking.
fn reap_now() {
    loop {
        match waitpid(None, Some(WaitPidFlag::WNOHANG)) {
            // Still-running children, or (ECHILD) none at all.
            Ok(WaitStatus::StillAlive) | Err(_) => break,
            Ok(_) => {}
        }
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests unwrap on failure")]
mod tests {
    use super::*;

    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::UnixListener;
    use tokio::task::JoinHandle;

    /// An echo server on the proxy socket path. It greets each connection
    /// before reading, proving the unix-to-tcp direction flows without
    /// waiting on client bytes; everything received is echoed back.
    fn spawn_echo(path: &Path) -> JoinHandle<()> {
        let listener = UnixListener::bind(path).unwrap();
        tokio::spawn(async move {
            loop {
                let (mut stream, _) = listener.accept().await.unwrap();
                stream.write_all(b"hi\n").await.unwrap();
                let mut buf = [0u8; 1024];
                loop {
                    let n = stream.read(&mut buf).await.unwrap();
                    if n == 0 {
                        break;
                    }
                    stream.write_all(&buf[..n]).await.unwrap();
                }
            }
        })
    }

    async fn spawn_bridge(proxy: PathBuf) -> (std::net::SocketAddr, JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(bridge(listener, proxy));
        (addr, handle)
    }

    #[tokio::test]
    async fn the_bridge_relays_bytes_both_ways() {
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("proxy.sock");
        let _echo = spawn_echo(&sock);
        let (addr, _bridge) = spawn_bridge(sock).await;

        let mut conn = TcpStream::connect(addr).await.unwrap();
        let mut greeting = [0u8; 3];
        conn.read_exact(&mut greeting).await.unwrap();
        assert_eq!(&greeting, b"hi\n");
        conn.write_all(b"ping").await.unwrap();
        let mut echoed = [0u8; 4];
        conn.read_exact(&mut echoed).await.unwrap();
        assert_eq!(&echoed, b"ping");
    }

    #[tokio::test]
    async fn a_failed_connection_leaves_the_bridge_listening() {
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("proxy.sock");
        let (addr, _bridge) = spawn_bridge(sock.clone()).await;

        // No proxy socket yet: the connection drops without a byte.
        let mut orphan = TcpStream::connect(addr).await.unwrap();
        let mut buf = [0u8; 1];
        let read = orphan.read(&mut buf).await;
        assert!(
            matches!(read, Ok(0) | Err(_)),
            "expected a dropped connection: {read:?}"
        );

        // The listener survives to serve the next connection.
        let _echo = spawn_echo(&sock);
        let mut conn = TcpStream::connect(addr).await.unwrap();
        let mut greeting = [0u8; 3];
        conn.read_exact(&mut greeting).await.unwrap();
        assert_eq!(&greeting, b"hi\n");
    }
}
