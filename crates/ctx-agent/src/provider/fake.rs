//! A provider HTTP server for tests. Each request gets the next scripted
//! reply: an SSE stream or a JSON body with any status, optionally delayed,
//! paused between frames or until a file exists, or cut off after a number
//! of body bytes. Every
//! request is captured for assertions. A request with no reply left gets
//! the default reply when one is set, else a 400.
//!
//! SSE replies use chunked transfer encoding with one chunk per frame, so
//! a cut stream ends without the terminating chunk and reads as an error,
//! the way a dropped provider connection does.
//!
//! The file depends on std and `serde_json` alone, so an integration test
//! can include it with `#[path = "../src/provider/fake.rs"] mod fake;`.

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

/// How often idle loops look at the stop flag.
const POLL: Duration = Duration::from_millis(5);
/// A client that sends no complete request within this is dropped.
const READ_TIMEOUT: Duration = Duration::from_secs(10);

/// A running fake provider. Dropping it stops the server and every
/// connection, cutting any reply still being sent.
pub(crate) struct FakeProvider {
    addr: SocketAddr,
    shared: Arc<Shared>,
    accept: Option<JoinHandle<()>>,
}

struct Shared {
    stop: AtomicBool,
    state: Mutex<State>,
    arrived: Condvar,
}

#[derive(Default)]
struct State {
    replies: VecDeque<Reply>,
    /// Served once the scripted replies run out.
    default: Option<Reply>,
    requests: Vec<Request>,
    connections: Vec<JoinHandle<()>>,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl FakeProvider {
    /// Listens on a loopback port with `replies` scripted in order.
    pub(crate) fn start(replies: impl IntoIterator<Item = Reply>) -> Self {
        Self::start_at(SocketAddr::from(([127, 0, 0, 1], 0)), replies)
    }

    /// [`FakeProvider::start`] on `addr`, such as that of an earlier one.
    pub(crate) fn start_at(addr: SocketAddr, replies: impl IntoIterator<Item = Reply>) -> Self {
        let listener = TcpListener::bind(addr).expect("the address");
        listener
            .set_nonblocking(true)
            .expect("a nonblocking listener");
        let addr = listener.local_addr().expect("the listener's address");
        let shared = Arc::new(Shared {
            stop: AtomicBool::new(false),
            state: Mutex::new(State {
                replies: replies.into_iter().collect(),
                ..State::default()
            }),
            arrived: Condvar::new(),
        });
        let accept = {
            let shared = Arc::clone(&shared);
            thread::spawn(move || accept(&listener, &shared))
        };
        Self {
            addr,
            shared,
            accept: Some(accept),
        }
    }

    /// The `base_url` of a provider binding that reaches this server.
    pub(crate) fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }

    /// Scripts one more reply after the ones still queued.
    pub(crate) fn push(&self, reply: Reply) {
        self.shared.lock().replies.push_back(reply);
    }

    /// Sets the reply served once the scripted ones run out; `None` serves
    /// a 400.
    pub(crate) fn set_default(&self, reply: Option<Reply>) {
        self.shared.lock().default = reply;
    }

    /// Scripted replies not served yet.
    pub(crate) fn pending(&self) -> usize {
        self.shared.lock().replies.len()
    }

    /// The requests received so far, in arrival order.
    pub(crate) fn requests(&self) -> Vec<Request> {
        self.shared.lock().requests.clone()
    }

    /// Waits until `count` requests have arrived or `timeout` passes, and
    /// returns every request received.
    pub(crate) fn wait_requests(&self, count: usize, timeout: Duration) -> Vec<Request> {
        let deadline = Instant::now() + timeout;
        let mut state = self.shared.lock();
        while state.requests.len() < count {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break;
            }
            state = match self.shared.arrived.wait_timeout(state, left) {
                Ok((state, _)) => state,
                Err(poisoned) => poisoned.into_inner().0,
            };
        }
        state.requests.clone()
    }
}

impl Drop for FakeProvider {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        if let Some(accept) = self.accept.take() {
            let _ = accept.join();
        }
        let connections = std::mem::take(&mut self.shared.lock().connections);
        for connection in connections {
            let _ = connection.join();
        }
    }
}

fn accept(listener: &TcpListener, shared: &Arc<Shared>) {
    while !shared.stop.load(Ordering::SeqCst) {
        match listener.accept() {
            Ok((stream, _)) => {
                let connection = Arc::clone(shared);
                let handle = thread::spawn(move || serve(&stream, &connection));
                shared.lock().connections.push(handle);
            }
            Err(_) => thread::sleep(POLL),
        }
    }
}

/// Reads one request, answers it with the next reply, and closes the
/// connection.
fn serve(stream: &TcpStream, shared: &Shared) {
    if stream.set_nonblocking(false).is_err()
        || stream.set_read_timeout(Some(READ_TIMEOUT)).is_err()
    {
        return;
    }
    let Ok(request) = read_request(stream) else {
        return;
    };
    let reply = {
        let mut state = shared.lock();
        state.requests.push(request);
        shared.arrived.notify_all();
        state.replies.pop_front().or_else(|| state.default.clone())
    };
    let reply = reply.unwrap_or_else(|| {
        Reply::json(
            400,
            &json!({"error": {"type": "fake_provider", "message": "no reply is scripted"}}),
        )
    });
    let _ = write_reply(stream, &reply, &shared.stop);
    let _ = stream.shutdown(Shutdown::Both);
}

/// One request as the server received it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Request {
    pub(crate) method: String,
    /// The request target: path and query.
    pub(crate) path: String,
    /// Names in lowercase, in the order received.
    pub(crate) headers: Vec<(String, String)>,
    pub(crate) body: Vec<u8>,
}

impl Request {
    /// The first value of a header, its name compared ignoring case.
    pub(crate) fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    }

    /// The body as JSON; `null` when it is not JSON.
    pub(crate) fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or(Value::Null)
    }
}

fn read_request(stream: &TcpStream) -> io::Result<Request> {
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    reader.read_line(&mut line)?;
    let mut words = line.split_whitespace();
    let method = words.next().unwrap_or_default().to_owned();
    let path = words.next().unwrap_or_default().to_owned();
    let mut headers = Vec::new();
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        let header = line.trim_end_matches(['\r', '\n']);
        if header.is_empty() {
            break;
        }
        if let Some((name, value)) = header.split_once(':') {
            headers.push((name.trim().to_ascii_lowercase(), value.trim().to_owned()));
        }
    }
    let mut request = Request {
        method,
        path,
        headers,
        body: Vec::new(),
    };
    let chunked = request
        .header("transfer-encoding")
        .is_some_and(|v| v.eq_ignore_ascii_case("chunked"));
    if chunked {
        request.body = read_chunked(&mut reader)?;
    } else {
        let length = request
            .header("content-length")
            .and_then(|v| v.parse().ok());
        request.body = vec![0; length.unwrap_or(0)];
        reader.read_exact(&mut request.body)?;
    }
    Ok(request)
}

fn read_chunked(reader: &mut impl BufRead) -> io::Result<Vec<u8>> {
    let mut body = Vec::new();
    let mut line = String::new();
    loop {
        line.clear();
        reader.read_line(&mut line)?;
        let size = line
            .split(';')
            .next()
            .and_then(|size| usize::from_str_radix(size.trim(), 16).ok())
            .ok_or(io::ErrorKind::InvalidData)?;
        if size == 0 {
            loop {
                line.clear();
                if reader.read_line(&mut line)? == 0 || line.trim().is_empty() {
                    return Ok(body);
                }
            }
        }
        let start = body.len();
        body.resize(start + size, 0);
        reader.read_exact(&mut body[start..])?;
        line.clear();
        reader.read_line(&mut line)?;
    }
}

/// A scripted response.
#[derive(Debug, Clone)]
pub(crate) struct Reply {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<Piece>,
    chunked: bool,
    delay: Duration,
    cut_after: Option<usize>,
}

#[derive(Debug, Clone)]
enum Piece {
    Bytes(Vec<u8>),
    Pause(Duration),
    /// Nothing is sent until this file exists.
    Gate(PathBuf),
}

impl Reply {
    /// A 200 `text/event-stream` reply sending `frames` in order.
    pub(crate) fn sse(frames: impl IntoIterator<Item = Frame>) -> Self {
        Self {
            status: 200,
            headers: vec![("content-type".into(), "text/event-stream".into())],
            body: frames.into_iter().map(|frame| frame.0).collect(),
            chunked: true,
            delay: Duration::ZERO,
            cut_after: None,
        }
    }

    /// A reply with `status` and a JSON body, such as a provider error.
    pub(crate) fn json(status: u16, body: &Value) -> Self {
        Self::fixed(status, [Frame::raw(body.to_string())])
    }

    /// A fixed-length response whose body can pause between writes.
    pub(crate) fn fixed(status: u16, frames: impl IntoIterator<Item = Frame>) -> Self {
        Self {
            status,
            headers: vec![("content-type".into(), "application/json".into())],
            body: frames.into_iter().map(|frame| frame.0).collect(),
            chunked: false,
            delay: Duration::ZERO,
            cut_after: None,
        }
    }

    /// Adds a response header, such as `retry-after`.
    pub(crate) fn header(mut self, name: &str, value: &str) -> Self {
        self.headers.push((name.to_owned(), value.to_owned()));
        self
    }

    /// Waits this long after reading the request before sending anything.
    pub(crate) fn delay(mut self, delay: Duration) -> Self {
        self.delay = delay;
        self
    }

    /// Closes the connection after `bytes` bytes of the body, without
    /// ending it.
    pub(crate) fn cut_after(mut self, bytes: usize) -> Self {
        self.cut_after = Some(bytes);
        self
    }
}

fn write_reply(mut stream: &TcpStream, reply: &Reply, stop: &AtomicBool) -> io::Result<()> {
    if !pause(reply.delay, stop) {
        return Ok(());
    }
    let mut head = format!("HTTP/1.1 {} Fake\r\n", reply.status);
    if reply.chunked {
        head.push_str("transfer-encoding: chunked\r\n");
    } else {
        let length: usize = reply
            .body
            .iter()
            .map(|piece| match piece {
                Piece::Bytes(bytes) => bytes.len(),
                Piece::Pause(_) | Piece::Gate(_) => 0,
            })
            .sum();
        let _ = write!(head, "content-length: {length}\r\n");
    }
    head.push_str("connection: close\r\n");
    for (name, value) in &reply.headers {
        let _ = write!(head, "{name}: {value}\r\n");
    }
    head.push_str("\r\n");
    stream.write_all(head.as_bytes())?;
    stream.flush()?;
    let mut left = reply.cut_after;
    for piece in &reply.body {
        if left == Some(0) {
            return Ok(());
        }
        match piece {
            Piece::Pause(duration) => {
                if !pause(*duration, stop) {
                    return Ok(());
                }
            }
            Piece::Gate(path) => {
                if !gate(path, stop) {
                    return Ok(());
                }
            }
            Piece::Bytes(bytes) => {
                let take = left.map_or(bytes.len(), |left| left.min(bytes.len()));
                let part = &bytes[..take];
                if reply.chunked && !part.is_empty() {
                    stream.write_all(format!("{:x}\r\n", part.len()).as_bytes())?;
                    stream.write_all(part)?;
                    stream.write_all(b"\r\n")?;
                } else {
                    stream.write_all(part)?;
                }
                stream.flush()?;
                if let Some(left) = &mut left {
                    *left -= take;
                }
            }
        }
    }
    if left == Some(0) {
        return Ok(());
    }
    if reply.chunked {
        stream.write_all(b"0\r\n\r\n")?;
    }
    stream.flush()
}

/// Sleeps for `duration`; `false` when the server stopped first.
fn pause(duration: Duration, stop: &AtomicBool) -> bool {
    let end = Instant::now() + duration;
    loop {
        if stop.load(Ordering::SeqCst) {
            return false;
        }
        let left = end.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return true;
        }
        thread::sleep(left.min(POLL));
    }
}

/// Waits until `path` exists; `false` when the server stopped first.
fn gate(path: &Path, stop: &AtomicBool) -> bool {
    loop {
        if stop.load(Ordering::SeqCst) {
            return false;
        }
        if path.exists() {
            return true;
        }
        thread::sleep(POLL);
    }
}

/// One piece of an SSE body.
#[derive(Debug, Clone)]
pub(crate) struct Frame(Piece);

impl Frame {
    /// `event: <name>` and the data line, as Anthropic and Responses send.
    pub(crate) fn event(name: &str, data: &Value) -> Self {
        Self::raw(format!("event: {name}\ndata: {data}\n\n"))
    }

    /// A data line alone, as Chat Completions sends.
    pub(crate) fn data(data: &Value) -> Self {
        Self::raw(format!("data: {data}\n\n"))
    }

    /// The `data: [DONE]` line that ends a Chat Completions stream.
    pub(crate) fn done() -> Self {
        Self::raw("data: [DONE]\n\n")
    }

    /// A comment line, such as a keep-alive.
    pub(crate) fn comment(text: &str) -> Self {
        Self::raw(format!(": {text}\n\n"))
    }

    /// Bytes sent as they are, for split lines and malformed input.
    pub(crate) fn raw(bytes: impl Into<Vec<u8>>) -> Self {
        Self(Piece::Bytes(bytes.into()))
    }

    /// Sends nothing for `duration`.
    pub(crate) fn pause(duration: Duration) -> Self {
        Self(Piece::Pause(duration))
    }

    /// Sends nothing until `path` exists.
    pub(crate) fn gate(path: impl Into<PathBuf>) -> Self {
        Self(Piece::Gate(path.into()))
    }
}

/// One output block of a scripted step. Text, reasoning and arguments
/// are streamed one delta per fragment.
#[derive(Debug, Clone)]
pub(crate) enum Block {
    Text(Vec<String>),
    /// Anthropic thinking, a Responses reasoning item, or Chat
    /// `reasoning_content`; `signature` is the Anthropic signature or the
    /// Responses `encrypted_content`.
    Thinking {
        fragments: Vec<String>,
        signature: String,
    },
    Call {
        id: String,
        name: String,
        args: Vec<String>,
    },
}

impl Block {
    pub(crate) fn text(fragments: &[&str]) -> Self {
        Self::Text(owned(fragments))
    }

    pub(crate) fn thinking(fragments: &[&str], signature: &str) -> Self {
        Self::Thinking {
            fragments: owned(fragments),
            signature: signature.to_owned(),
        }
    }

    pub(crate) fn call(id: &str, name: &str, args: &[&str]) -> Self {
        Self::Call {
            id: id.to_owned(),
            name: name.to_owned(),
            args: owned(args),
        }
    }
}

fn owned(fragments: &[&str]) -> Vec<String> {
    fragments.iter().map(|&f| f.to_owned()).collect()
}

/// Token counts a scripted step reports, in the provider's own terms:
/// Anthropic's `input` leaves cache tokens out; the other dialects count
/// them in.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Tokens {
    pub(crate) input: u64,
    pub(crate) output: u64,
    pub(crate) cache_read: u64,
    pub(crate) cache_write: u64,
    pub(crate) reasoning: u64,
}

/// An Anthropic Messages stream for one step ending with `stop_reason`.
pub(crate) fn anthropic_stream(blocks: &[Block], stop_reason: &str, tokens: Tokens) -> Vec<Frame> {
    let mut frames = vec![
        Frame::event(
            "message_start",
            &json!({"type": "message_start", "message": {
                "id": "msg_fake", "type": "message", "role": "assistant", "model": "fake",
                "content": [], "stop_reason": null, "stop_sequence": null,
                "usage": {
                    "input_tokens": tokens.input,
                    "cache_read_input_tokens": tokens.cache_read,
                    "cache_creation_input_tokens": tokens.cache_write,
                    "output_tokens": 1
                }
            }}),
        ),
        Frame::event("ping", &json!({"type": "ping"})),
    ];
    for (index, block) in blocks.iter().enumerate() {
        let (start, deltas): (Value, Vec<Value>) = match block {
            Block::Text(fragments) => (
                json!({"type": "text", "text": ""}),
                fragments
                    .iter()
                    .map(|text| json!({"type": "text_delta", "text": text}))
                    .collect(),
            ),
            Block::Thinking {
                fragments,
                signature,
            } => (
                json!({"type": "thinking", "thinking": "", "signature": ""}),
                fragments
                    .iter()
                    .map(|text| json!({"type": "thinking_delta", "thinking": text}))
                    .chain([json!({"type": "signature_delta", "signature": signature})])
                    .collect(),
            ),
            Block::Call { id, name, args } => (
                json!({"type": "tool_use", "id": id, "name": name, "input": {}}),
                args.iter()
                    .map(|fragment| json!({"type": "input_json_delta", "partial_json": fragment}))
                    .collect(),
            ),
        };
        frames.push(Frame::event(
            "content_block_start",
            &json!({"type": "content_block_start", "index": index, "content_block": start}),
        ));
        for delta in deltas {
            frames.push(Frame::event(
                "content_block_delta",
                &json!({"type": "content_block_delta", "index": index, "delta": delta}),
            ));
        }
        frames.push(Frame::event(
            "content_block_stop",
            &json!({"type": "content_block_stop", "index": index}),
        ));
    }
    frames.push(Frame::event(
        "message_delta",
        &json!({
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": null},
            "usage": {"output_tokens": tokens.output}
        }),
    ));
    frames.push(Frame::event(
        "message_stop",
        &json!({"type": "message_stop"}),
    ));
    frames
}

/// A Responses stream for one step that completes.
pub(crate) fn responses_stream(blocks: &[Block], tokens: Tokens) -> Vec<Frame> {
    let mut events = vec![json!({
        "type": "response.created",
        "response": {"id": "resp_fake", "status": "in_progress", "output": []}
    })];
    let mut output = Vec::new();
    for (index, block) in blocks.iter().enumerate() {
        let (added, deltas, done): (Value, Vec<Value>, Value) = match block {
            Block::Text(fragments) => {
                let id = format!("msg_{index}");
                (
                    json!({"id": id, "type": "message", "status": "in_progress",
                           "role": "assistant", "content": []}),
                    fragments
                        .iter()
                        .map(|text| {
                            json!({"type": "response.output_text.delta", "item_id": id,
                                   "output_index": index, "content_index": 0, "delta": text})
                        })
                        .collect(),
                    json!({"id": id, "type": "message", "status": "completed",
                           "role": "assistant", "phase": "final_answer",
                           "content": [{"type": "output_text", "text": fragments.concat(),
                                        "annotations": []}]}),
                )
            }
            Block::Thinking {
                fragments,
                signature,
            } => {
                let id = format!("rs_{index}");
                (
                    json!({"id": id, "type": "reasoning", "summary": []}),
                    fragments
                        .iter()
                        .map(|text| {
                            json!({"type": "response.reasoning_summary_text.delta",
                                   "item_id": id, "output_index": index,
                                   "summary_index": 0, "delta": text})
                        })
                        .collect(),
                    json!({"id": id, "type": "reasoning",
                           "summary": [{"type": "summary_text", "text": fragments.concat()}],
                           "encrypted_content": signature}),
                )
            }
            Block::Call { id, name, args } => {
                let item = format!("fc_{index}");
                (
                    json!({"id": item, "type": "function_call", "status": "in_progress",
                           "call_id": id, "name": name, "arguments": ""}),
                    args.iter()
                        .map(|delta| {
                            json!({"type": "response.function_call_arguments.delta",
                                   "item_id": item, "output_index": index, "delta": delta})
                        })
                        .collect(),
                    json!({"id": item, "type": "function_call", "status": "completed",
                           "call_id": id, "name": name, "arguments": args.concat()}),
                )
            }
        };
        events.push(json!({"type": "response.output_item.added",
                           "output_index": index, "item": added}));
        events.extend(deltas);
        events.push(json!({"type": "response.output_item.done",
                           "output_index": index, "item": done}));
        output.push(done);
    }
    events.push(json!({
        "type": "response.completed",
        "response": {
            "id": "resp_fake", "status": "completed", "output": output,
            "usage": {
                "input_tokens": tokens.input,
                "input_tokens_details": {
                    "cached_tokens": tokens.cache_read,
                    "cache_write_tokens": tokens.cache_write
                },
                "output_tokens": tokens.output,
                "output_tokens_details": {"reasoning_tokens": tokens.reasoning},
                "total_tokens": tokens.input + tokens.output
            }
        }
    }));
    events
        .into_iter()
        .enumerate()
        .map(|(sequence, mut event)| {
            event["sequence_number"] = sequence.into();
            let name = event["type"].as_str().unwrap_or_default().to_owned();
            Frame::event(&name, &event)
        })
        .collect()
}

/// A Chat Completions stream for one step ending with
/// `finish_reason`, then a usage chunk and `[DONE]`.
pub(crate) fn chat_stream(blocks: &[Block], finish_reason: &str, tokens: Tokens) -> Vec<Frame> {
    let chunk = |choices: Value| {
        json!({"id": "chatcmpl-fake", "object": "chat.completion.chunk", "created": 0,
               "model": "fake", "choices": choices})
    };
    let delta = |delta: Value| chunk(json!([{"index": 0, "delta": delta, "finish_reason": null}]));
    let mut chunks = vec![delta(json!({"role": "assistant", "content": ""}))];
    let mut call_index = 0;
    for block in blocks {
        match block {
            Block::Text(fragments) => {
                chunks.extend(fragments.iter().map(|text| delta(json!({"content": text}))));
            }
            Block::Thinking { fragments, .. } => {
                chunks.extend(
                    fragments
                        .iter()
                        .map(|text| delta(json!({"reasoning_content": text}))),
                );
            }
            Block::Call { id, name, args } => {
                let first = args.first().map_or("", String::as_str);
                chunks.push(delta(json!({"tool_calls": [{
                    "index": call_index, "id": id, "type": "function",
                    "function": {"name": name, "arguments": first}
                }]})));
                chunks.extend(args.iter().skip(1).map(|fragment| {
                    delta(json!({"tool_calls": [{
                        "index": call_index, "function": {"arguments": fragment}
                    }]}))
                }));
                call_index += 1;
            }
        }
    }
    chunks.push(chunk(
        json!([{"index": 0, "delta": {}, "finish_reason": finish_reason}]),
    ));
    let mut usage = chunk(json!([]));
    usage["usage"] = json!({
        "prompt_tokens": tokens.input,
        "completion_tokens": tokens.output,
        "total_tokens": tokens.input + tokens.output,
        "prompt_tokens_details": {
            "cached_tokens": tokens.cache_read,
            "cache_write_tokens": tokens.cache_write
        },
        "completion_tokens_details": {"reasoning_tokens": tokens.reasoning}
    });
    chunks.push(usage);
    chunks
        .iter()
        .map(Frame::data)
        .chain([Frame::done()])
        .collect()
}

/// An Anthropic error body, as a non-200 reply or a stream `error` event.
pub(crate) fn anthropic_error(kind: &str, message: &str) -> Value {
    json!({"type": "error", "error": {"type": kind, "message": message}})
}

/// An OpenAI-style error body, as a non-200 reply or a Chat stream chunk.
pub(crate) fn openai_error(kind: &str, code: Option<&str>, message: &str) -> Value {
    json!({"error": {"message": message, "type": kind, "code": code}})
}
