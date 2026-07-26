//! The `ctx client` helper: bridge calls onto the attached client
//! machine, streamed over the harness socket.
//!
//! Unlike the one-line helper ops, a client call holds its connection
//! open: the host relays output as `{"stream","data"}` lines and ends
//! with exactly one terminal line - `{"exit":n}` for exec, `{"ok":true}`
//! for a clean read or write, or `{"error":"..."}`. A write call streams
//! stdin up as `{"data","eof"}` lines once the host says
//! `{"ready":true}`. Bridge-layer failures print their one `bridge ...`
//! line verbatim and exit 125; the remote exit code passes through
//! verbatim otherwise.

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use tokio::sync::mpsc;

use ctx_wire::base64;
use ctx_wire::wire::BRIDGE_CHUNK_MAX;

pub(crate) const USAGE: &str = "\
usage: ctx client exec [--timeout S] [--cwd PATH] -- <argv...>
       ctx client read <path>
       ctx client write <path>";

pub(crate) fn run(args: &[String]) -> ExitCode {
    if args.first().is_some_and(|arg| arg == "--help") {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let call = match build_call(args) {
        Ok(call) => call,
        Err(message) => {
            eprintln!("ctx: {message}");
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    let token = std::env::var(crate::helper::AGENT_TOKEN_ENV)
        .ok()
        .filter(|token| !token.is_empty());
    let Some(token) = token else {
        eprintln!(
            "ctx: {} is not set; helper calls need the agent token",
            crate::helper::AGENT_TOKEN_ENV
        );
        return ExitCode::FAILURE;
    };
    let socket = std::env::var(crate::helper::HARNESS_SOCK_ENV).map_or_else(
        |_| PathBuf::from(crate::helper::DEFAULT_HARNESS_SOCK),
        PathBuf::from,
    );
    drive(&socket, &token, &call)
}

/// One parsed `ctx client` invocation, as the wire args it sends.
#[derive(Debug)]
struct Call {
    args: Value,
}

fn build_call(args: &[String]) -> Result<Call, String> {
    let (op, rest) = args.split_first().ok_or("client needs a subcommand")?;
    match op.as_str() {
        "exec" => {
            let split = rest.iter().position(|arg| arg == "--");
            let Some(split) = split else {
                return Err("exec needs -- before the argv".to_owned());
            };
            let (flags, tail) = rest.split_at(split);
            let cmdline = &tail[1..];
            if cmdline.is_empty() {
                return Err("exec needs a non-empty argv".to_owned());
            }
            let mut timeout = None;
            let mut cwd = None;
            let mut flags = flags.iter();
            while let Some(flag) = flags.next() {
                let (name, inline) = match flag.split_once('=') {
                    Some((name, value)) => (name, Some(value.to_owned())),
                    None => (flag.as_str(), None),
                };
                let slot = match name {
                    "--timeout" => &mut timeout,
                    "--cwd" => &mut cwd,
                    other => return Err(format!("unknown flag {other:?}")),
                };
                let value = match inline {
                    Some(value) => value,
                    None => flags.next().ok_or(format!("{name} needs a value"))?.clone(),
                };
                if slot.replace(value).is_some() {
                    return Err(format!("{name} given twice"));
                }
            }
            let mut body = json!({ "op": "exec", "argv": cmdline });
            if let Some(timeout) = timeout {
                let seconds: u64 = timeout
                    .parse()
                    .map_err(|_| "--timeout needs a whole number of seconds".to_owned())?;
                body["timeout_s"] = json!(seconds);
            }
            if let Some(cwd) = cwd {
                body["cwd"] = json!(cwd);
            }
            Ok(Call { args: body })
        }
        "read" | "write" => {
            let [path] = rest else {
                return Err(format!("client {op} needs exactly one <path>"));
            };
            Ok(Call {
                args: json!({ "op": op, "path": path }),
            })
        }
        other => Err(format!("unknown client subcommand {other:?}")),
    }
}

#[tokio::main(flavor = "current_thread")]
async fn drive(socket: &Path, token: &str, call: &Call) -> ExitCode {
    let stream = match UnixStream::connect(socket).await {
        Ok(stream) => stream,
        Err(e) => {
            eprintln!(
                "ctx: cannot connect to harness socket {}: {e}",
                socket.display()
            );
            return ExitCode::FAILURE;
        }
    };
    let (reader, mut writer) = stream.into_split();
    let mut request = json!({ "op": "client", "token": token, "args": call.args }).to_string();
    request.push('\n');
    if writer.write_all(request.as_bytes()).await.is_err() {
        eprintln!("ctx: cannot send request");
        return ExitCode::FAILURE;
    }
    let mut lines = BufReader::new(reader).lines();
    // Armed once the host says ready; chunks flow until stdin's EOF.
    let mut stdin: Option<mpsc::Receiver<Vec<u8>>> = None;
    let mut stdin_done = false;
    loop {
        tokio::select! {
            line = lines.next_line() => {
                let Ok(Some(line)) = line else {
                    eprintln!("ctx: harness closed the connection without a result");
                    return ExitCode::FAILURE;
                };
                let Ok(value) = serde_json::from_str::<Value>(&line) else {
                    eprintln!("ctx: unparseable line from the harness");
                    return ExitCode::FAILURE;
                };
                if value.get("ready").and_then(Value::as_bool) == Some(true) {
                    stdin = Some(spawn_stdin_pump());
                    continue;
                }
                if let Some(stream) = value.get("stream").and_then(Value::as_str) {
                    if let Some(code) = emit_chunk(stream, &value) {
                        return ExitCode::from(code);
                    }
                    continue;
                }
                return ExitCode::from(terminal(&value));
            }
            chunk = recv_chunk(&mut stdin), if stdin.is_some() && !stdin_done => {
                let (data, eof) = match chunk {
                    Some(bytes) => (base64::encode(&bytes), false),
                    None => (String::new(), true),
                };
                stdin_done = eof;
                let mut line = json!({ "data": data, "eof": eof }).to_string();
                line.push('\n');
                if writer.write_all(line.as_bytes()).await.is_err() {
                    eprintln!("ctx: harness closed the connection without a result");
                    return ExitCode::FAILURE;
                }
            }
        }
    }
}

/// Reads stdin on its own task, one bounded chunk per message; the
/// channel closes at EOF.
fn spawn_stdin_pump() -> mpsc::Receiver<Vec<u8>> {
    let (tx, rx) = mpsc::channel(4);
    tokio::spawn(async move {
        let mut stdin = tokio::io::stdin();
        let mut buf = vec![0u8; BRIDGE_CHUNK_MAX];
        loop {
            match stdin.read(&mut buf).await {
                Ok(0) | Err(_) => return,
                Ok(n) => {
                    if tx.send(buf[..n].to_vec()).await.is_err() {
                        return;
                    }
                }
            }
        }
    });
    rx
}

async fn recv_chunk(rx: &mut Option<mpsc::Receiver<Vec<u8>>>) -> Option<Vec<u8>> {
    match rx {
        Some(rx) => rx.recv().await,
        None => std::future::pending().await,
    }
}

/// Writes one output chunk to the matching local stream; a decode
/// failure is a protocol error.
fn emit_chunk(stream: &str, value: &Value) -> Option<u8> {
    let data = value
        .get("data")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let Ok(bytes) = base64::decode(data) else {
        eprintln!("ctx: unparseable chunk from the harness");
        return Some(1);
    };
    let written = if stream == "stderr" {
        std::io::stderr().write_all(&bytes)
    } else {
        std::io::stdout().write_all(&bytes)
    };
    if written.is_err() {
        return Some(1);
    }
    None
}

/// Maps a terminal line onto the helper's exit: the remote exit code
/// verbatim, 0 for a clean read or write, 125 behind a one-line
/// `bridge ...` stderr message for a bridge-layer failure, and the
/// plain helper error style for anything else.
fn terminal(value: &Value) -> u8 {
    if let Some(exit) = value.get("exit").and_then(Value::as_i64) {
        let _ = std::io::stdout().flush();
        return u8::try_from(exit).unwrap_or(255);
    }
    if value.get("ok").and_then(Value::as_bool) == Some(true) {
        let _ = std::io::stdout().flush();
        return 0;
    }
    match value.get("error") {
        Some(Value::String(message)) => {
            if message.starts_with("bridge ") {
                eprintln!("{message}");
                125
            } else {
                eprintln!("ctx: {message}");
                1
            }
        }
        Some(Value::Object(error)) => {
            let message = error
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("request failed");
            eprintln!("ctx: {message}");
            1
        }
        _ => {
            eprintln!("ctx: unparseable line from the harness");
            1
        }
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests unwrap on failure")]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(ToString::to_string).collect()
    }

    #[test]
    fn exec_builds_argv_flags_and_timeout() {
        let call = build_call(&args(&[
            "exec",
            "--timeout",
            "30",
            "--cwd",
            "/tmp",
            "--",
            "git",
            "status",
        ]))
        .unwrap();
        assert_eq!(
            call.args,
            json!({
                "op": "exec",
                "argv": ["git", "status"],
                "timeout_s": 30,
                "cwd": "/tmp",
            })
        );
    }

    #[test]
    fn exec_requires_the_argv_separator_and_a_command() {
        let err = build_call(&args(&["exec", "git", "status"])).unwrap_err();
        assert!(err.contains("--"), "unexpected error: {err}");
        let err = build_call(&args(&["exec", "--"])).unwrap_err();
        assert!(err.contains("argv"), "unexpected error: {err}");
    }

    #[test]
    fn a_flag_after_the_separator_stays_in_the_argv() {
        let call = build_call(&args(&["exec", "--", "ls", "--cwd"])).unwrap();
        assert_eq!(call.args["argv"], json!(["ls", "--cwd"]));
    }

    #[test]
    fn read_and_write_take_exactly_one_path() {
        let call = build_call(&args(&["read", "/etc/hosts"])).unwrap();
        assert_eq!(call.args, json!({ "op": "read", "path": "/etc/hosts" }));
        let call = build_call(&args(&["write", "/tmp/out"])).unwrap();
        assert_eq!(call.args, json!({ "op": "write", "path": "/tmp/out" }));
        assert!(build_call(&args(&["read"])).is_err());
        assert!(build_call(&args(&["write", "a", "b"])).is_err());
    }

    #[test]
    fn an_unknown_subcommand_is_rejected() {
        let err = build_call(&args(&["copy"])).unwrap_err();
        assert!(err.contains("unknown"), "unexpected error: {err}");
    }

    #[test]
    fn a_bridge_error_line_exits_125_verbatim() {
        let code = terminal(&json!({ "error": "bridge denied: not on my machine" }));
        assert_eq!(code, 125);
        // A remote exit of 125 carries no error line; the exit passes
        // through without the stderr prefix that marks a bridge failure.
        let code = terminal(&json!({ "exit": 125 }));
        assert_eq!(code, 125);
    }

    #[test]
    fn terminal_lines_map_to_exits() {
        assert_eq!(terminal(&json!({ "exit": 7 })), 7);
        assert_eq!(terminal(&json!({ "ok": true })), 0);
        assert_eq!(terminal(&json!({ "error": "invalid args: oops" })), 1);
        assert_eq!(
            terminal(&json!({ "error": { "code": "denied", "message": "unknown agent token" } })),
            1
        );
    }
}
