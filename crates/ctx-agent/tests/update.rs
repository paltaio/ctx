//! `ctx-agent update` run from a copy of the built binary against a local
//! HTTP server, replacing that copy.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread;

use ring::digest::{SHA256, digest};
use serde_json::json;
use tempfile::TempDir;

/// Held while a file is open for writing and while a child is spawned: a
/// child forked while another thread holds a binary open for writing would
/// keep it open, and running that binary would fail with `ETXTBSY`.
static SPAWN: Mutex<()> = Mutex::new(());

fn spawn_lock() -> MutexGuard<'static, ()> {
    SPAWN.lock().unwrap_or_else(PoisonError::into_inner)
}

type Routes = Arc<Mutex<HashMap<String, Vec<u8>>>>;

/// An HTTP/1.1 server on loopback answering each path with a fixed
/// response, one request per connection.
struct Server {
    base: String,
    routes: Routes,
}

impl Server {
    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let base = format!("http://{}", listener.local_addr().expect("local address"));
        let routes = Routes::default();
        let shared = Arc::clone(&routes);
        thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let routes = Arc::clone(&shared);
                thread::spawn(move || answer(&stream, &routes));
            }
        });
        Self { base, routes }
    }

    fn url(&self, path: &str) -> String {
        format!("{}{path}", self.base)
    }

    fn route(&self, path: &str, response: Vec<u8>) {
        self.routes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(path.to_owned(), response);
    }

    fn ok(&self, path: &str, body: &[u8]) {
        let mut response = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        )
        .into_bytes();
        response.extend_from_slice(body);
        self.route(path, response);
    }
}

fn answer(stream: &TcpStream, routes: &Routes) {
    let mut reader = BufReader::new(stream);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line).is_err() {
        return;
    }
    loop {
        let mut line = String::new();
        match reader.read_line(&mut line) {
            Ok(0) | Err(_) => return,
            Ok(_) if line == "\r\n" => break,
            Ok(_) => {}
        }
    }
    let path = request_line.split(' ').nth(1).unwrap_or_default();
    let response = routes
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(path)
        .cloned()
        .unwrap_or_else(|| b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n".to_vec());
    let mut stream = stream;
    let _ = stream.write_all(&response);
}

/// A copy of the built binary in a directory of its own.
struct Install {
    dir: TempDir,
    binary: PathBuf,
    version: String,
    triple: String,
}

impl Install {
    fn new() -> Self {
        let dir = tempfile::tempdir().expect("temp dir");
        fs::write(dir.path().join("config.toml"), "").expect("empty config");
        let bin = dir.path().join("bin");
        fs::create_dir(&bin).expect("bin dir");
        let binary = bin.join("ctx-agent");
        {
            let _spawn = spawn_lock();
            fs::copy(env!("CARGO_BIN_EXE_ctx-agent"), &binary).expect("copy the binary");
        }
        let line = run(Command::new(&binary).arg("version")).stdout;
        let line = String::from_utf8(line).expect("utf-8");
        let mut words = line.trim_end().split(' ');
        let (Some("ctx-agent"), Some(version), Some(triple), None) =
            (words.next(), words.next(), words.next(), words.next())
        else {
            unreachable!("unexpected version line {line:?}");
        };
        Self {
            version: version.to_owned(),
            triple: triple.to_owned(),
            dir,
            binary,
        }
    }

    fn update(&self, args: &[&str]) -> Output {
        run(Command::new(&self.binary)
            .arg("update")
            .arg("--config")
            .arg(self.dir.path().join("config.toml"))
            .args(args))
    }

    fn temp_files(&self) -> Vec<String> {
        fs::read_dir(directory(&self.binary))
            .expect("read dir")
            .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
            .filter(|name| name.starts_with(".ctx-agent.update."))
            .collect()
    }

    /// A manifest offering `body` as `version` for this binary's target,
    /// next to an entry for another target that only a selected artifact
    /// would fail.
    fn manifest(&self, version: &str, body: &[u8], sha256: &str) -> Vec<u8> {
        json!({
            "format": 1,
            "name": "ctx-agent",
            "version": version,
            "artifacts": [
                {"target": "other-target", "url": "elsewhere", "size": 0,
                 "sha256": ""},
                {"target": self.triple, "url": "ctx-agent-new", "size": body.len(),
                 "sha256": sha256}
            ]
        })
        .to_string()
        .into_bytes()
    }
}

fn directory(binary: &Path) -> &Path {
    binary.parent().expect("the binary has a directory")
}

fn run(command: &mut Command) -> Output {
    let child = {
        let _spawn = spawn_lock();
        command
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the binary starts")
    };
    child.wait_with_output().expect("the binary exits")
}

fn sha256(bytes: &[u8]) -> String {
    let mut hex = String::new();
    for b in digest(&SHA256, bytes).as_ref() {
        write!(hex, "{b:02x}").expect("writing to a string");
    }
    hex
}

fn script(line: &str) -> Vec<u8> {
    format!("#!/bin/sh\necho '{line}'\n").into_bytes()
}

fn text(bytes: &[u8]) -> &str {
    std::str::from_utf8(bytes).expect("utf-8")
}

#[test]
fn a_newer_release_replaces_the_binary() {
    let install = Install::new();
    let server = Server::start();
    let new = script(&format!("ctx-agent 99.0.0 {}", install.triple));
    server.ok("/release/ctx-agent-new", &new);
    server.ok(
        "/release/manifest.json",
        &install.manifest("99.0.0", &new, &sha256(&new)),
    );
    let mut probe = {
        let _spawn = spawn_lock();
        Command::new("/bin/true").spawn().expect("true starts")
    };
    let dead = probe.id();
    probe.wait().expect("true exits");
    let stale = directory(&install.binary).join(format!(".ctx-agent.update.{dead}"));
    fs::write(&stale, "partial").expect("stale temp file");

    let url = server.url("/release/manifest.json");
    let out = install.update(&["--url", &url]);
    assert_eq!(text(&out.stderr), "");
    assert_eq!(
        text(&out.stdout),
        format!(
            "updated {} -> 99.0.0; restart ctx-agent to run it\n",
            install.version
        )
    );
    assert_eq!(out.status.code(), Some(0));
    assert_eq!(fs::read(&install.binary).expect("read"), new);
    assert_eq!(install.temp_files(), Vec::<String>::new());

    let out = run(Command::new(&install.binary).arg("version"));
    assert_eq!(
        text(&out.stdout),
        format!("ctx-agent 99.0.0 {}\n", install.triple)
    );
}

#[test]
fn check_up_to_date_and_force() {
    let install = Install::new();
    let server = Server::start();
    let old = script(&format!("ctx-agent 0.0.1 {}", install.triple));
    server.ok("/ctx-agent-new", &old);
    server.ok("/m.json", &install.manifest("0.0.1", &old, &sha256(&old)));
    let url = server.url("/m.json");

    let out = install.update(&["--url", &url, "--check"]);
    assert_eq!(
        text(&out.stdout),
        format!("current {}, available 0.0.1\n", install.version)
    );
    assert_eq!(out.status.code(), Some(0));
    let out = install.update(&["--url", &url]);
    assert_eq!(
        text(&out.stdout),
        format!("up to date ({})\n", install.version)
    );
    assert_eq!(out.status.code(), Some(0));
    assert_ne!(fs::read(&install.binary).expect("read"), old);

    let out = install.update(&["--url", &url, "--check", "--force"]);
    assert_eq!(
        text(&out.stderr),
        "ctx-agent update: --check and --force cannot be combined\n"
    );
    assert_eq!(out.status.code(), Some(2));

    let out = install.update(&["--url", &url, "--force"]);
    assert_eq!(
        text(&out.stdout),
        format!(
            "updated {} -> 0.0.1; restart ctx-agent to run it\n",
            install.version
        )
    );
    assert_eq!(out.status.code(), Some(0));
    assert_eq!(fs::read(&install.binary).expect("read"), old);
}

/// Runs an update expected to exit 1, checks that the binary and its
/// directory are as before, and returns the error line's message.
fn fails(install: &Install, url: &str) -> String {
    let before = fs::read(&install.binary).expect("read");
    let out = install.update(&["--url", url]);
    assert_eq!(text(&out.stdout), "");
    assert_eq!(out.status.code(), Some(1), "{}", text(&out.stderr));
    assert_eq!(fs::read(&install.binary).expect("read"), before);
    assert_eq!(install.temp_files(), Vec::<String>::new());
    let stderr = text(&out.stderr);
    stderr
        .strip_prefix("ctx-agent update: ")
        .and_then(|rest| rest.strip_suffix('\n'))
        .unwrap_or_else(|| unreachable!("unexpected stderr {stderr:?}"))
        .to_owned()
}

#[test]
fn a_bad_hash_replaces_nothing() {
    let install = Install::new();
    let server = Server::start();
    let new = script(&format!("ctx-agent 99.0.0 {}", install.triple));
    let wrong = sha256(b"something else");
    server.ok("/ctx-agent-new", &new);
    server.ok("/m.json", &install.manifest("99.0.0", &new, &wrong));
    assert_eq!(
        fails(&install, &server.url("/m.json")),
        format!("artifact sha256 is {}, expected {wrong}", sha256(&new))
    );
}

#[test]
fn a_binary_that_fails_its_test_run_replaces_nothing() {
    let install = Install::new();
    let server = Server::start();
    let url = server.url("/m.json");

    let wrong = script(&format!("ctx-agent 98.0.0 {}", install.triple));
    server.ok("/ctx-agent-new", &wrong);
    server.ok(
        "/m.json",
        &install.manifest("99.0.0", &wrong, &sha256(&wrong)),
    );
    assert_eq!(
        fails(&install, &url),
        format!(
            "new binary failed its test run: exit status: 0, output \"ctx-agent 98.0.0 {}\\n\"",
            install.triple
        )
    );

    let failing = format!(
        "#!/bin/sh\necho 'ctx-agent 99.0.0 {}'\nexit 3\n",
        install.triple
    )
    .into_bytes();
    server.ok("/ctx-agent-new", &failing);
    server.ok(
        "/m.json",
        &install.manifest("99.0.0", &failing, &sha256(&failing)),
    );
    let reason = fails(&install, &url);
    assert!(
        reason.starts_with("new binary failed its test run: exit status: 3, output "),
        "{reason}"
    );
}

#[test]
fn http_failures_replace_nothing() {
    let install = Install::new();
    let server = Server::start();
    let url = server.url("/m.json");
    assert_eq!(fails(&install, &url), format!("{url}: HTTP 404"));

    server.route(
        "/m.json",
        b"HTTP/1.1 302 Found\r\nLocation: https://cdn.example/m.json\r\nContent-Length: 0\r\n\r\n"
            .to_vec(),
    );
    assert_eq!(
        fails(&install, &url),
        format!("{url}: HTTP 302, redirects to https://cdn.example/m.json")
    );

    let new = script(&format!("ctx-agent 99.0.0 {}", install.triple));
    server.ok("/m.json", &install.manifest("99.0.0", &new, &sha256(&new)));
    assert_eq!(
        fails(&install, &url),
        format!("{}: HTTP 404", server.url("/ctx-agent-new"))
    );

    server.ok("/ctx-agent-new", &new[..new.len() - 1]);
    assert_eq!(
        fails(&install, &url),
        format!(
            "artifact is {} bytes, expected {}",
            new.len() - 1,
            new.len()
        )
    );
}
