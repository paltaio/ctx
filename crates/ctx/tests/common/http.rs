//! Minimal HTTP origins: a fixed-body origin for proxy tests and a mock
//! engine release channel for binary-cache tests.

use std::sync::Arc;
use std::sync::atomic::{AtomicU16, AtomicUsize, Ordering};

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// An HTTP origin on the host loopback answering every request with
/// `body`, returning the port it listens on.
pub(crate) async fn origin(body: &'static str) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("the origin should bind");
    let port = listener
        .local_addr()
        .expect("the origin address should read")
        .port();
    tokio::spawn(async move {
        loop {
            let Ok((mut conn, _)) = listener.accept().await else {
                break;
            };
            tokio::spawn(async move {
                let mut buf = [0u8; 4096];
                let mut read = 0;
                while !buf[..read].windows(4).any(|w| w == b"\r\n\r\n") {
                    let Ok(n) = conn.read(&mut buf[read..]).await else {
                        return;
                    };
                    if n == 0 {
                        return;
                    }
                    read += n;
                }
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = conn.write_all(response.as_bytes()).await;
            });
        }
    });
    port
}

/// An HTTP origin answering every request with `status` (a full status
/// line tail like `200 OK`) and `body`, recording each request's head.
/// Returns the port and the recorded heads.
pub(crate) async fn recording_origin(
    status: &'static str,
    body: &'static str,
) -> (u16, Arc<std::sync::Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("the recording origin should bind");
    let port = listener
        .local_addr()
        .expect("the recording origin address should read")
        .port();
    let heads = Arc::new(std::sync::Mutex::new(Vec::new()));
    let recorded = Arc::clone(&heads);
    tokio::spawn(async move {
        loop {
            let Ok((mut conn, _)) = listener.accept().await else {
                break;
            };
            let recorded = Arc::clone(&recorded);
            tokio::spawn(async move {
                let mut buf = [0u8; 8192];
                let mut read = 0;
                while !buf[..read].windows(4).any(|w| w == b"\r\n\r\n") {
                    let Ok(n) = conn.read(&mut buf[read..]).await else {
                        return;
                    };
                    if n == 0 {
                        return;
                    }
                    read += n;
                }
                recorded
                    .lock()
                    .expect("the head log should lock")
                    .push(String::from_utf8_lossy(&buf[..read]).into_owned());
                let response = format!(
                    "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = conn.write_all(response.as_bytes()).await;
            });
        }
    });
    (port, heads)
}

/// An HTTP origin on the host loopback answering every request with the
/// status code held in the returned atomic (start 200) and `body`. Tests
/// flip the atomic to change the status the next request sees.
pub(crate) async fn switchable_origin(body: &'static str) -> (u16, Arc<AtomicU16>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("the origin should bind");
    let port = listener
        .local_addr()
        .expect("the origin address should read")
        .port();
    let status = Arc::new(AtomicU16::new(200));
    let shared = Arc::clone(&status);
    tokio::spawn(async move {
        loop {
            let Ok((mut conn, _)) = listener.accept().await else {
                break;
            };
            let code = shared.load(Ordering::Relaxed);
            tokio::spawn(async move {
                let mut buf = [0u8; 4096];
                let mut read = 0;
                while !buf[..read].windows(4).any(|w| w == b"\r\n\r\n") {
                    let Ok(n) = conn.read(&mut buf[read..]).await else {
                        return;
                    };
                    if n == 0 {
                        return;
                    }
                    read += n;
                }
                let response = format!(
                    "HTTP/1.1 {code} S\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = conn.write_all(response.as_bytes()).await;
            });
        }
    });
    (port, status)
}

/// A mock engine release channel on the host loopback, shaped like
/// claude's: `/{version}/manifest.json` answers with the given checksum
/// under `platforms["linux-x64"]`, `/{version}/linux-x64/claude` serves
/// the binary bytes, and everything else is 404. Returns the base URL
/// and a counter of binary downloads served.
pub(crate) async fn release_origin(
    version: &str,
    binary: Vec<u8>,
    checksum: &str,
) -> (String, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("the release origin should bind");
    let port = listener
        .local_addr()
        .expect("the release origin address should read")
        .port();
    let manifest = format!(r#"{{"platforms":{{"linux-x64":{{"checksum":"{checksum}"}}}}}}"#);
    let manifest_path = format!("/{version}/manifest.json");
    let binary_path = format!("/{version}/linux-x64/claude");
    let downloads = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&downloads);
    tokio::spawn(async move {
        loop {
            let Ok((mut conn, _)) = listener.accept().await else {
                break;
            };
            let manifest = manifest.clone();
            let manifest_path = manifest_path.clone();
            let binary_path = binary_path.clone();
            let binary = binary.clone();
            let counter = Arc::clone(&counter);
            tokio::spawn(async move {
                let mut buf = [0u8; 4096];
                let mut read = 0;
                while !buf[..read].windows(4).any(|w| w == b"\r\n\r\n") {
                    let Ok(n) = conn.read(&mut buf[read..]).await else {
                        return;
                    };
                    if n == 0 {
                        return;
                    }
                    read += n;
                }
                let request = String::from_utf8_lossy(&buf[..read]);
                let path = request.split_whitespace().nth(1).unwrap_or("");
                let (status, body) = if path == manifest_path {
                    ("200 OK", manifest.into_bytes())
                } else if path == binary_path {
                    counter.fetch_add(1, Ordering::Relaxed);
                    ("200 OK", binary)
                } else {
                    ("404 Not Found", Vec::new())
                };
                let header = format!(
                    "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = conn.write_all(header.as_bytes()).await;
                let _ = conn.write_all(&body).await;
            });
        }
    });
    (format!("http://127.0.0.1:{port}"), downloads)
}
