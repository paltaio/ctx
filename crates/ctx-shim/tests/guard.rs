//! The command guard as the image runs it: the shim behind a symlink
//! named `rm`. Allowed invocations reach the real `rm` with the original
//! argv; a protected operand is refused before `rm` runs and the refusal
//! is reported to the harness socket.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::symlink;
use std::os::unix::net::UnixListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::Value;

/// A scratch tree holding the `rm` symlink, a working directory, and a
/// home directory.
struct Rig {
    dir: tempfile::TempDir,
}

impl Rig {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        fs::create_dir(dir.path().join("bin")).unwrap();
        symlink(
            env!("CARGO_BIN_EXE_ctx-shim"),
            dir.path().join("bin").join("rm"),
        )
        .unwrap();
        fs::create_dir(dir.path().join("work")).unwrap();
        fs::create_dir(dir.path().join("home")).unwrap();
        fs::write(dir.path().join("home").join("keep.txt"), "keep\n").unwrap();
        Self { dir }
    }

    fn path(&self, rel: &str) -> PathBuf {
        self.dir.path().join(rel)
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut command = Command::new(self.path("bin/rm"));
        command
            .args(args)
            .current_dir(self.path("work"))
            .env("HOME", self.path("home"))
            .env_remove("CTX_AGENT")
            .env_remove("CTX_HARNESS_SOCK");
        command
    }

    fn run(&self, args: &[&str]) -> Output {
        self.command(args).output().unwrap()
    }
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

#[test]
fn an_allowed_invocation_runs_the_real_rm() {
    let rig = Rig::new();
    fs::write(rig.path("work/a.txt"), "a\n").unwrap();
    fs::create_dir_all(rig.path("work/sub/deep")).unwrap();
    fs::write(rig.path("work/sub/deep/b.txt"), "b\n").unwrap();

    let out = rig.run(&["a.txt"]);
    assert_eq!(out.status.code(), Some(0), "{}", stderr(&out));
    assert!(!rig.path("work/a.txt").exists());

    let out = rig.run(&["-rf", "sub"]);
    assert_eq!(out.status.code(), Some(0), "{}", stderr(&out));
    assert!(!rig.path("work/sub").exists());
}

#[test]
fn the_real_rm_sees_the_original_argv() {
    let rig = Rig::new();
    let out = rig.run(&["missing.txt"]);
    assert_eq!(out.status.code(), Some(1));
    let err = stderr(&out);
    assert!(err.starts_with("rm: cannot remove 'missing.txt'"), "{err}");
}

#[test]
fn a_protected_operand_is_refused_before_rm_runs() {
    let rig = Rig::new();
    fs::write(rig.path("work/scratch.txt"), "s\n").unwrap();
    let home = rig.path("home");
    let home = home.to_str().unwrap();

    let out = rig
        .command(&["-rf", "scratch.txt", home])
        .env("CTX_AGENT", "tok-1")
        .env("CTX_HARNESS_SOCK", rig.path("absent.sock"))
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert_eq!(
        stderr(&out),
        format!("ctx guard: refused rm of {home}: the home directory\n")
    );
    assert!(rig.path("home/keep.txt").exists());
    assert!(
        rig.path("work/scratch.txt").exists(),
        "no operand of a refused invocation is removed"
    );
}

#[test]
fn a_refusal_is_reported_to_the_harness() {
    let rig = Rig::new();
    let socket = rig.path("harness.sock");
    let listener = UnixListener::bind(&socket).unwrap();
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut line = String::new();
        BufReader::new(&stream).read_line(&mut line).unwrap();
        stream.write_all(b"{\"ok\":true}\n").unwrap();
        serde_json::from_str::<Value>(&line).unwrap()
    });
    let home = rig.path("home");
    let home = home.to_str().unwrap();

    let out = rig
        .command(&["-rf", home])
        .env("CTX_AGENT", "tok-1")
        .env("CTX_HARNESS_SOCK", &socket)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1), "{}", stderr(&out));

    let request = server.join().unwrap();
    assert_eq!(request["op"], "guard");
    assert_eq!(request["token"], "tok-1");
    assert_eq!(
        request["args"]["command"],
        format!("{} -rf {home}", rig.path("bin/rm").display())
    );
    assert_eq!(
        request["args"]["reason"],
        format!("refused rm of {home}: the home directory")
    );
    assert!(Path::new(home).join("keep.txt").exists());
}
