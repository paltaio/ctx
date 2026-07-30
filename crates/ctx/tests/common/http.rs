//! Minimal HTTP origins: a fixed-body origin for proxy tests and a mock
//! engine release channel for binary-cache tests.

use std::sync::Arc;
use std::sync::atomic::{AtomicU16, AtomicUsize, Ordering};

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// The origin primitive: serves HTTP on a host loopback port, returning
/// the port. Each connection is handled on its own task: the request
/// head is read up to its blank line and passed to `respond`, whose
/// status-line tail (like `200 OK`) and body are answered with
/// Content-Length and `Connection: close`.
pub(crate) async fn responding_origin(
    respond: impl Fn(&str) -> (String, String) + Send + Sync + 'static,
) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("the origin should bind");
    let port = listener
        .local_addr()
        .expect("the origin address should read")
        .port();
    let respond = Arc::new(respond);
    tokio::spawn(async move {
        loop {
            let Ok((mut conn, _)) = listener.accept().await else {
                break;
            };
            let respond = Arc::clone(&respond);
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
                let head = String::from_utf8_lossy(&buf[..read]);
                let (status, body) = respond(&head);
                let response = format!(
                    "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = conn.write_all(response.as_bytes()).await;
            });
        }
    });
    port
}

/// A fixed-body origin: every request is answered with `body` and the
/// status-line tail `status` maps its head to.
async fn serve(body: &'static str, status: impl Fn(&str) -> String + Send + Sync + 'static) -> u16 {
    responding_origin(move |head| (status(head), body.to_owned())).await
}

/// An HTTP origin on the host loopback answering every request with
/// `body`, returning the port it listens on.
pub(crate) async fn origin(body: &'static str) -> u16 {
    serve(body, |_| "200 OK".to_owned()).await
}

/// An HTTP origin answering every request with `status` (a full status
/// line tail like `200 OK`) and `body`, recording each request's head.
/// Returns the port and the recorded heads.
pub(crate) async fn recording_origin(
    status: &'static str,
    body: &'static str,
) -> (u16, Arc<std::sync::Mutex<Vec<String>>>) {
    let heads = Arc::new(std::sync::Mutex::new(Vec::new()));
    let recorded = Arc::clone(&heads);
    let port = serve(body, move |head: &str| {
        recorded
            .lock()
            .expect("the head log should lock")
            .push(head.to_owned());
        status.to_owned()
    })
    .await;
    (port, heads)
}

/// An HTTP origin on the host loopback answering every request with the
/// status code held in the returned atomic (start 200) and `body`. Tests
/// flip the atomic to change the status the next request sees.
pub(crate) async fn switchable_origin(body: &'static str) -> (u16, Arc<AtomicU16>) {
    let status = Arc::new(AtomicU16::new(200));
    let shared = Arc::clone(&status);
    let port = serve(body, move |_| {
        format!("{} S", shared.load(Ordering::Relaxed))
    })
    .await;
    (port, status)
}

/// A switchable origin that also records each request's head. Returns
/// the port, the status atomic (start 200), and the recorded heads.
pub(crate) async fn switchable_recording_origin(
    body: &'static str,
) -> (u16, Arc<AtomicU16>, Arc<std::sync::Mutex<Vec<String>>>) {
    let status = Arc::new(AtomicU16::new(200));
    let heads = Arc::new(std::sync::Mutex::new(Vec::new()));
    let shared = Arc::clone(&status);
    let recorded = Arc::clone(&heads);
    let port = serve(body, move |head: &str| {
        recorded
            .lock()
            .expect("the head log should lock")
            .push(head.to_owned());
        format!("{} S", shared.load(Ordering::Relaxed))
    })
    .await;
    (port, status, heads)
}

/// A mock release channel on the host loopback: `meta_path` answers with
/// the body `meta` builds from the bound port, `file_path` serves `file`
/// and bumps the download counter, and everything else is 404. Returns
/// the base URL, the download counter, and the recorded request heads.
async fn channel_origin(
    meta_path: String,
    meta: impl FnOnce(u16) -> String,
    file_path: String,
    file: Vec<u8>,
) -> (String, Arc<AtomicUsize>, Arc<std::sync::Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("the release origin should bind");
    let port = listener
        .local_addr()
        .expect("the release origin address should read")
        .port();
    let meta = meta(port);
    let downloads = Arc::new(AtomicUsize::new(0));
    let heads = Arc::new(std::sync::Mutex::new(Vec::new()));
    let counter = Arc::clone(&downloads);
    let recorded = Arc::clone(&heads);
    tokio::spawn(async move {
        loop {
            let Ok((mut conn, _)) = listener.accept().await else {
                break;
            };
            let meta = meta.clone();
            let meta_path = meta_path.clone();
            let file_path = file_path.clone();
            let file = file.clone();
            let counter = Arc::clone(&counter);
            let recorded = Arc::clone(&recorded);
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
                let request = String::from_utf8_lossy(&buf[..read]).into_owned();
                let path = request.split_whitespace().nth(1).unwrap_or("").to_owned();
                recorded
                    .lock()
                    .expect("the head log should lock")
                    .push(request);
                let (status, body) = if path == meta_path {
                    ("200 OK", meta.into_bytes())
                } else if path == file_path {
                    counter.fetch_add(1, Ordering::Relaxed);
                    ("200 OK", file)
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
    (format!("http://127.0.0.1:{port}"), downloads, heads)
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
    let manifest = format!(r#"{{"platforms":{{"linux-x64":{{"checksum":"{checksum}"}}}}}}"#);
    let (base, downloads, _) = channel_origin(
        format!("/{version}/manifest.json"),
        |_| manifest,
        format!("/{version}/linux-x64/claude"),
        binary,
    )
    .await;
    (base, downloads)
}

/// A mock GitHub release channel on the host loopback:
/// `/repos/{repo}/releases/tags/{tag}` answers with a release carrying
/// a decoy asset and the `asset_name` asset with the digest and a
/// download URL back on this origin, `/download/{asset_name}` serves
/// the tarball bytes, and everything else is 404. Returns the base URL,
/// a counter of tarball downloads served, and the recorded request
/// heads.
async fn github_release_origin(
    repo: &str,
    tag: &str,
    asset_name: &str,
    tarball: Vec<u8>,
    digest: &str,
) -> (String, Arc<AtomicUsize>, Arc<std::sync::Mutex<Vec<String>>>) {
    let download_path = format!("/download/{asset_name}");
    let release = {
        let tag = tag.to_owned();
        let asset_name = asset_name.to_owned();
        let digest = digest.to_owned();
        let download_path = download_path.clone();
        move |port: u16| {
            format!(
                r#"{{"tag_name":"{tag}","assets":[{{"name":"decoy-darwin-arm64.zip","digest":"sha256:{decoy}","browser_download_url":"http://127.0.0.1:{port}/download/decoy"}},{{"name":"{asset_name}","digest":"sha256:{digest}","browser_download_url":"http://127.0.0.1:{port}{download_path}"}}]}}"#,
                decoy = "0".repeat(64)
            )
        }
    };
    channel_origin(
        format!("/repos/{repo}/releases/tags/{tag}"),
        release,
        download_path,
        tarball,
    )
    .await
}

/// A mock codex release channel: the GitHub origin for `openai/codex`
/// releases tagged `rust-v{version}`.
pub(crate) async fn codex_release_origin(
    version: &str,
    asset_name: &str,
    tarball: Vec<u8>,
    digest: &str,
) -> (String, Arc<AtomicUsize>, Arc<std::sync::Mutex<Vec<String>>>) {
    github_release_origin(
        "openai/codex",
        &format!("rust-v{version}"),
        asset_name,
        tarball,
        digest,
    )
    .await
}

/// A mock opencode release channel: the GitHub origin for
/// `anomalyco/opencode` releases tagged `v{version}`.
pub(crate) async fn opencode_release_origin(
    version: &str,
    asset_name: &str,
    tarball: Vec<u8>,
    digest: &str,
) -> (String, Arc<AtomicUsize>, Arc<std::sync::Mutex<Vec<String>>>) {
    github_release_origin(
        "anomalyco/opencode",
        &format!("v{version}"),
        asset_name,
        tarball,
        digest,
    )
    .await
}
