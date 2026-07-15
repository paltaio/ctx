//! A raw JSONL client for a session's in-sandbox helper socket.

use std::path::PathBuf;

use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixStream;

/// One helper request line.
#[expect(
    clippy::needless_pass_by_value,
    reason = "call sites hand over fresh json! values"
)]
pub(crate) fn request(op: &str, token: &str, args: Value) -> String {
    json!({"op": op, "token": token, "args": args}).to_string()
}

/// Ask args for a one-question freeform form with id `q`.
pub(crate) fn single_freeform(prompt: &str) -> Value {
    json!({"questions": [{"id": "q", "prompt": prompt, "freeform": true}]})
}

/// Connects, writes the given lines, and reads every response line until
/// the server closes the connection.
pub(crate) async fn call_raw(socket: PathBuf, payload: String) -> Vec<Value> {
    let mut stream = UnixStream::connect(&socket).await.unwrap();
    stream.write_all(payload.as_bytes()).await.unwrap();
    let mut buf = String::new();
    stream.read_to_string(&mut buf).await.unwrap();
    buf.lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

/// One helper invocation: one request line, one response line.
pub(crate) async fn call(socket: PathBuf, line: String) -> Value {
    let mut responses = call_raw(socket, line + "\n").await;
    assert_eq!(responses.len(), 1, "expected one response: {responses:?}");
    responses.pop().unwrap()
}
