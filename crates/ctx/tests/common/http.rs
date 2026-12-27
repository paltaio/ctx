//! Minimal HTTP origins: a fixed-body origin for proxy tests and a mock
//! engine release channel for binary-cache tests, which can serve its
//! assets with faults.

use std::ops::Deref;
use std::sync::atomic::{AtomicU16, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::Semaphore;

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

/// How one response of a release channel goes wrong.
#[derive(Debug, Clone)]
pub(crate) enum Fault {
    /// Closes the connection after this many body bytes.
    Cut(usize),
    /// Changes the last body byte.
    Alter,
    /// Declares this many bytes more than the body has, sends the whole
    /// body and closes the connection.
    Overstate(usize),
    /// Accepts the request and sends nothing until released.
    Silent(Until),
    /// Goes silent after this many body bytes, then sends the rest.
    Stall(usize, Until),
    /// Answers with this status-line tail and no body.
    Status(&'static str),
}

/// When a silent response goes on.
#[derive(Debug, Clone)]
pub(crate) enum Until {
    After(Duration),
    /// Once the test calls [`Semaphore::close`].
    Closed(Arc<Semaphore>),
}

impl Until {
    async fn wait(self) {
        match self {
            Self::After(time) => tokio::time::sleep(time).await,
            Self::Closed(gate) => drop(gate.acquire().await),
        }
    }
}

/// The base URL of a mock release channel, with the faults armed on it.
#[derive(Debug, Clone)]
pub(crate) struct Origin {
    url: String,
    /// Faults waiting for a request, as (path suffix, fault).
    faults: Arc<Mutex<Vec<(String, Fault)>>>,
}

impl Deref for Origin {
    type Target = str;

    fn deref(&self) -> &str {
        &self.url
    }
}

impl Origin {
    /// Arms faults. Each request for a path ending in `asset` uses up the
    /// next one; after the last, the asset is served whole again. The
    /// download counter counts faulty responses too.
    pub(crate) fn inject(&self, asset: &str, faults: impl IntoIterator<Item = Fault>) {
        let armed = faults.into_iter().map(|fault| (asset.to_owned(), fault));
        self.faults
            .lock()
            .expect("the faults should lock")
            .extend(armed);
    }

    /// Asserts that requests have used up every armed fault.
    pub(crate) fn assert_faults_used(&self) {
        let left = self.faults.lock().expect("the faults should lock");
        assert!(left.is_empty(), "never requested: {left:?}");
    }

    fn next_fault(&self, path: &str) -> Option<Fault> {
        let mut faults = self.faults.lock().expect("the faults should lock");
        let at = faults
            .iter()
            .position(|(asset, _)| path.ends_with(asset.as_str()))?;
        Some(faults.remove(at).1)
    }
}

/// Sends one response, going wrong as the fault says.
async fn send_response(
    conn: &mut TcpStream,
    mut status: &'static str,
    mut body: Vec<u8>,
    fault: Option<Fault>,
) -> std::io::Result<()> {
    let mut stall = None;
    let mut declared = body.len();
    match fault {
        None => {}
        Some(Fault::Cut(after)) => body.truncate(after),
        Some(Fault::Alter) => {
            if let Some(last) = body.last_mut() {
                *last ^= 1;
            }
        }
        Some(Fault::Overstate(by)) => declared += by,
        Some(Fault::Silent(until)) => until.wait().await,
        Some(Fault::Stall(after, until)) => stall = Some((after, until)),
        Some(Fault::Status(tail)) => {
            status = tail;
            body.clear();
            declared = 0;
        }
    }
    let head =
        format!("HTTP/1.1 {status}\r\nContent-Length: {declared}\r\nConnection: close\r\n\r\n");
    conn.write_all(head.as_bytes()).await?;
    let mut rest = body.as_slice();
    if let Some((after, until)) = stall {
        let (sent, unsent) = body.split_at(after.min(body.len()));
        conn.write_all(sent).await?;
        until.wait().await;
        rest = unsent;
    }
    conn.write_all(rest).await
}

/// A mock release channel on the host loopback: `meta_path` answers with
/// the body `meta` builds from the bound port, each `(path, bytes)` in
/// `files` serves its bytes and bumps the download counter, and
/// everything else is 404. [`Origin::inject`] makes any of these responses go
/// wrong. Returns the base URL, the download counter, and the recorded
/// request heads.
async fn channel_origin(
    meta_path: String,
    meta: impl FnOnce(u16) -> String,
    files: Vec<(String, Vec<u8>)>,
) -> (Origin, Arc<AtomicUsize>, Arc<std::sync::Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("the release origin should bind");
    let port = listener
        .local_addr()
        .expect("the release origin address should read")
        .port();
    let meta = meta(port);
    let base = Origin {
        url: format!("http://127.0.0.1:{port}"),
        faults: Arc::default(),
    };
    let origin = base.clone();
    let files = Arc::new(files);
    let downloads = Arc::new(AtomicUsize::new(0));
    let heads = Arc::new(std::sync::Mutex::new(Vec::new()));
    let counter = Arc::clone(&downloads);
    let recorded = Arc::clone(&heads);
    tokio::spawn(async move {
        loop {
            let Ok((mut conn, _)) = listener.accept().await else {
                break;
            };
            let origin = origin.clone();
            let meta = meta.clone();
            let meta_path = meta_path.clone();
            let files = Arc::clone(&files);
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
                } else if let Some((_, file)) = files.iter().find(|(p, _)| *p == path) {
                    counter.fetch_add(1, Ordering::Relaxed);
                    ("200 OK", file.clone())
                } else {
                    ("404 Not Found", Vec::new())
                };
                let fault = origin.next_fault(&path);
                let _ = send_response(&mut conn, status, body, fault).await;
            });
        }
    });
    (base, downloads, heads)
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
) -> (Origin, Arc<AtomicUsize>) {
    let manifest = format!(r#"{{"platforms":{{"linux-x64":{{"checksum":"{checksum}"}}}}}}"#);
    let (base, downloads, _) = channel_origin(
        format!("/{version}/manifest.json"),
        |_| manifest,
        vec![(format!("/{version}/linux-x64/claude"), binary)],
    )
    .await;
    (base, downloads)
}

/// One asset on a mock GitHub release: its name, its bytes, and the
/// sha256 hex digest the release reports for it.
pub(crate) struct ReleaseAsset {
    pub(crate) name: &'static str,
    pub(crate) body: Vec<u8>,
    pub(crate) digest: String,
}

/// A mock GitHub release channel on the host loopback:
/// `/repos/{repo}/releases/tags/{tag}` answers with a release carrying
/// a decoy asset and each of `assets` with its digest and a download
/// URL back on this origin, `/download/{name}` serves each asset's
/// bytes, and everything else is 404. Returns the base URL, a counter
/// of asset downloads served, and the recorded request heads.
async fn github_release_origin(
    repo: &str,
    tag: &str,
    assets: Vec<ReleaseAsset>,
) -> (Origin, Arc<AtomicUsize>, Arc<std::sync::Mutex<Vec<String>>>) {
    let entries: Vec<(String, String)> = assets
        .iter()
        .map(|asset| (asset.name.to_owned(), asset.digest.clone()))
        .collect();
    let release = {
        let tag = tag.to_owned();
        move |port: u16| {
            let decoy = format!(
                r#"{{"name":"decoy-darwin-arm64.zip","digest":"sha256:{}","browser_download_url":"http://127.0.0.1:{port}/download/decoy"}}"#,
                "0".repeat(64)
            );
            let listed = entries.iter().map(|(name, digest)| {
                format!(
                    r#"{{"name":"{name}","digest":"sha256:{digest}","browser_download_url":"http://127.0.0.1:{port}/download/{name}"}}"#
                )
            });
            let assets: Vec<String> = std::iter::once(decoy).chain(listed).collect();
            format!(r#"{{"tag_name":"{tag}","assets":[{}]}}"#, assets.join(","))
        }
    };
    let files = assets
        .into_iter()
        .map(|asset| (format!("/download/{}", asset.name), asset.body))
        .collect();
    channel_origin(format!("/repos/{repo}/releases/tags/{tag}"), release, files).await
}

/// A mock codex release channel: the GitHub origin for `openai/codex`
/// releases tagged `rust-v{version}` carrying `assets`.
pub(crate) async fn codex_release_origin(
    version: &str,
    assets: Vec<ReleaseAsset>,
) -> (Origin, Arc<AtomicUsize>, Arc<std::sync::Mutex<Vec<String>>>) {
    github_release_origin("openai/codex", &format!("rust-v{version}"), assets).await
}

/// A mock opencode release channel: the GitHub origin for
/// `anomalyco/opencode` releases tagged `v{version}` carrying `assets`.
pub(crate) async fn opencode_release_origin(
    version: &str,
    assets: Vec<ReleaseAsset>,
) -> (Origin, Arc<AtomicUsize>, Arc<std::sync::Mutex<Vec<String>>>) {
    github_release_origin("anomalyco/opencode", &format!("v{version}"), assets).await
}

/// A mock antigravity release channel on the host loopback:
/// `/{version}-{execution_id}/linux-x64/cli_linux_x64.tar.gz` serves the
/// archive and everything else is 404. Returns the base URL and a
/// counter of downloads served.
pub(crate) async fn antigravity_release_origin(
    version: &str,
    execution_id: &str,
    archive: Vec<u8>,
) -> (Origin, Arc<AtomicUsize>) {
    let path = format!("/{version}-{execution_id}/linux-x64/cli_linux_x64.tar.gz");
    let (base, downloads, _) =
        channel_origin(String::new(), |_| String::new(), vec![(path, archive)]).await;
    (base, downloads)
}

/// A mock grok release channel on the host loopback:
/// `/grok-{version}-linux-x86_64` serves the binary bytes and everything
/// else is 404. Returns the base URL and a counter of binary downloads
/// served.
pub(crate) async fn grok_release_origin(
    version: &str,
    binary: Vec<u8>,
) -> (Origin, Arc<AtomicUsize>) {
    let (base, downloads, _) = channel_origin(
        String::new(),
        |_| String::new(),
        vec![(format!("/grok-{version}-linux-x86_64"), binary)],
    )
    .await;
    (base, downloads)
}
