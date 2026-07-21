//! The client side of the bridge: serves `bridge.*` events arriving on
//! an attach stream by applying local policy, running the approved
//! operation on this machine, and answering with `bridge.answer`,
//! `bridge.data`, and `bridge.result` requests over the same connection.

use std::collections::{HashMap, VecDeque};
use std::process::Stdio;

use ctx::base64;
use ctx::wire::{
    BRIDGE_CHUNK_MAX, BridgeAnswer, BridgeChunk, BridgeData, BridgeExec, BridgeOp, BridgeRead,
    BridgeRequest, BridgeResult, Event, EventFrame, Request,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

/// How the client disposes of one bridge request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Verdict {
    Allow,
    /// Allow, and auto-approve every later request on this connection.
    AllowAll,
    Deny,
}

/// Maps one prompt answer onto a verdict; anything unrecognized denies.
pub(crate) fn parse_verdict(answer: &str) -> Verdict {
    match answer.trim() {
        "a" | "allow" | "y" | "yes" => Verdict::Allow,
        "A" | "all" => Verdict::AllowAll,
        _ => Verdict::Deny,
    }
}

/// One request's terminal description. Every caller-controlled string
/// is rendered as a quoted, escape-visible literal: control bytes
/// cannot forge the consent line, and each argv element stays
/// distinguishable.
pub(crate) fn describe(request: &BridgeRequest) -> String {
    match request.op {
        BridgeOp::Exec => {
            let exec = request.exec.as_ref();
            let argv = exec
                .map(|e| {
                    e.argv
                        .iter()
                        .map(|a| format!("{a:?}"))
                        .collect::<Vec<_>>()
                        .join(" ")
                })
                .unwrap_or_default();
            match exec.and_then(|e| e.cwd.as_deref()) {
                Some(cwd) => format!("exec {argv} in {cwd:?}"),
                None => format!("exec {argv}"),
            }
        }
        BridgeOp::Read => format!(
            "read {:?}",
            request.read.as_ref().map_or("", |r| r.path.as_str())
        ),
        BridgeOp::Write => format!(
            "write {:?}",
            request.write.as_ref().map_or("", |w| w.path.as_str())
        ),
    }
}

/// One write call being received: the open target file.
struct PendingWrite {
    file: tokio::fs::File,
}

/// One request queued for the operator's verdict.
struct PendingPrompt {
    bridge: String,
    request: BridgeRequest,
}

/// Spawns one prompt and hands back its answer.
type Ask = Box<dyn Fn(String) -> JoinHandle<String> + Send>;

/// The bridge server riding one attach stream.
pub(crate) struct BridgeServe {
    auto: bool,
    allow_all: bool,
    /// Payload chunks from spawned exec and read tasks, drained by the
    /// attach loop under backpressure.
    out: mpsc::Sender<Request>,
    /// Answers and results the serve sends itself. Unbounded: the
    /// attach loop is this channel's only drain, so an awaited send
    /// from inside its arms would deadlock, and these frames are
    /// bounded by call count, not payload size.
    ctl: mpsc::UnboundedSender<Request>,
    /// Running exec and read tasks, by bridge call id.
    tasks: HashMap<String, JoinHandle<()>>,
    writes: HashMap<String, PendingWrite>,
    /// Requests awaiting a verdict, prompted one at a time in arrival
    /// order.
    queue: VecDeque<PendingPrompt>,
    /// The in-flight prompt for the queue's front request.
    prompting: Option<JoinHandle<String>>,
    ask: Ask,
}

impl BridgeServe {
    pub(crate) fn new(
        auto: bool,
        out: mpsc::Sender<Request>,
        ctl: mpsc::UnboundedSender<Request>,
    ) -> Self {
        Self {
            auto,
            allow_all: false,
            out,
            ctl,
            tasks: HashMap::new(),
            writes: HashMap::new(),
            queue: VecDeque::new(),
            prompting: None,
            ask: Box::new(ask_terminal),
        }
    }

    /// Handles one `bridge.*` event frame from the stream.
    pub(crate) async fn handle(&mut self, frame: EventFrame) {
        let bridge = frame.sid.clone();
        match Event::decode(&frame.r#type, &frame.data) {
            Ok(Event::BridgeRequest(request)) => self.serve(bridge, request).await,
            Ok(Event::BridgeChunk(chunk)) => self.receive(&bridge, &chunk).await,
            Ok(Event::BridgeCancel(_)) => self.cancel(&bridge),
            _ => {}
        }
    }

    /// Aborts everything in flight, prompts included, as a lost
    /// connection settles every call server-side.
    pub(crate) fn reset(&mut self) {
        self.allow_all = false;
        for (_, task) in self.tasks.drain() {
            task.abort();
        }
        self.writes.clear();
        self.queue.clear();
        if let Some(prompting) = self.prompting.take() {
            prompting.abort();
        }
    }

    /// Resolves with the pending prompt's verdict; pends while no
    /// prompt is in flight. Cancel-safe: the prompt stays put until it
    /// answers.
    pub(crate) async fn verdict(&mut self) -> Verdict {
        match &mut self.prompting {
            Some(prompting) => {
                let answer = prompting.await.unwrap_or_default();
                self.prompting = None;
                parse_verdict(&answer)
            }
            None => std::future::pending().await,
        }
    }

    /// Applies one verdict to the queue's front request; an allow-all
    /// also approves everything queued behind it.
    pub(crate) async fn resolve(&mut self, verdict: Verdict) {
        let Some(pending) = self.queue.pop_front() else {
            return;
        };
        if verdict == Verdict::AllowAll {
            self.allow_all = true;
        }
        if verdict == Verdict::Deny {
            self.send(Request::BridgeAnswer(BridgeAnswer {
                bridge: pending.bridge,
                allow: false,
                reason: Some("denied by the operator".to_owned()),
            }));
        } else {
            self.approve(pending.bridge, pending.request).await;
        }
        if self.allow_all {
            while let Some(pending) = self.queue.pop_front() {
                self.approve(pending.bridge, pending.request).await;
            }
        }
        self.ask_front();
    }

    async fn serve(&mut self, bridge: String, request: BridgeRequest) {
        if self.auto || self.allow_all {
            self.approve(bridge, request).await;
            return;
        }
        self.queue.push_back(PendingPrompt { bridge, request });
        self.ask_front();
    }

    /// Starts the front request's prompt when none is in flight.
    fn ask_front(&mut self) {
        if self.prompting.is_none()
            && let Some(pending) = self.queue.front()
        {
            self.prompting = Some((self.ask)(describe(&pending.request)));
        }
    }

    /// Answers one approved request and starts its operation.
    async fn approve(&mut self, bridge: String, request: BridgeRequest) {
        self.send(Request::BridgeAnswer(BridgeAnswer {
            bridge: bridge.clone(),
            allow: true,
            reason: None,
        }));
        match request.op {
            BridgeOp::Exec => {
                let Some(exec) = request.exec else { return };
                let out = self.out.clone();
                let id = bridge.clone();
                self.tasks
                    .insert(bridge, tokio::spawn(run_exec(id, exec, out)));
            }
            BridgeOp::Read => {
                let Some(read) = request.read else { return };
                let out = self.out.clone();
                let id = bridge.clone();
                self.tasks
                    .insert(bridge, tokio::spawn(run_read(id, read, out)));
            }
            BridgeOp::Write => {
                let Some(write) = request.write else { return };
                match tokio::fs::File::create(&write.path).await {
                    Ok(file) => {
                        self.writes.insert(bridge, PendingWrite { file });
                    }
                    Err(e) => {
                        self.send(result_error(
                            bridge,
                            format!("cannot create {}: {e}", write.path),
                        ));
                    }
                }
            }
        }
    }

    /// Lands one write payload chunk; eof settles the call clean.
    async fn receive(&mut self, bridge: &str, chunk: &BridgeChunk) {
        let Some(pending) = self.writes.get_mut(bridge) else {
            return;
        };
        let bytes = match base64::decode(&chunk.data) {
            Ok(bytes) => bytes,
            Err(e) => {
                self.writes.remove(bridge);
                self.send(result_error(bridge.to_owned(), e.to_string()));
                return;
            }
        };
        if let Err(e) = pending.file.write_all(&bytes).await {
            self.writes.remove(bridge);
            self.send(result_error(
                bridge.to_owned(),
                format!("write failed: {e}"),
            ));
            return;
        }
        if chunk.eof {
            let mut pending = self.writes.remove(bridge).expect("checked above");
            if let Err(e) = pending.file.flush().await {
                self.send(result_error(
                    bridge.to_owned(),
                    format!("write failed: {e}"),
                ));
                return;
            }
            self.send(Request::BridgeResult(BridgeResult {
                bridge: bridge.to_owned(),
                exit: None,
                error: None,
            }));
        }
    }

    /// Abandons a cancelled call, killing anything it started.
    fn cancel(&mut self, bridge: &str) {
        if let Some(task) = self.tasks.remove(bridge) {
            task.abort();
        }
        self.writes.remove(bridge);
    }

    fn send(&self, request: Request) {
        let _ = self.ctl.send(request);
    }
}

/// Runs one terminal prompt off the runtime, so frames keep flowing
/// while the operator deliberates.
fn ask_terminal(description: String) -> JoinHandle<String> {
    tokio::task::spawn_blocking(move || prompt(&description))
}

/// Prompts on the terminal for one request's verdict.
fn prompt(description: &str) -> String {
    eprintln!("bridge request: {description}");
    eprint!("[a]llow / [d]eny / allow [A]ll for this connection: ");
    let mut answer = String::new();
    let _ = std::io::stdin().read_line(&mut answer);
    answer
}

fn result_error(bridge: String, error: String) -> Request {
    Request::BridgeResult(BridgeResult {
        bridge,
        exit: None,
        error: Some(error),
    })
}

fn data_chunk(bridge: &str, stream: &str, bytes: &[u8], eof: bool) -> Request {
    Request::BridgeData(BridgeData {
        bridge: bridge.to_owned(),
        stream: stream.to_owned(),
        data: base64::encode(bytes),
        eof,
    })
}

/// Runs an approved exec: the argv directly, no shell, streaming both
/// pipes as chunks and settling with the exit code.
async fn run_exec(bridge: String, exec: BridgeExec, out: mpsc::Sender<Request>) {
    let Some((program, args)) = exec.argv.split_first() else {
        let _ = out
            .send(result_error(bridge, "empty argv".to_owned()))
            .await;
        return;
    };
    let mut command = tokio::process::Command::new(program);
    command
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    if let Some(cwd) = &exec.cwd {
        command.current_dir(cwd);
    }
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(e) => {
            let _ = out
                .send(result_error(bridge, format!("spawn failed: {e}")))
                .await;
            return;
        }
    };
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    tokio::join!(
        pump_stream(&bridge, "stdout", stdout, &out),
        pump_stream(&bridge, "stderr", stderr, &out),
    );
    let result = match child.wait().await {
        Ok(status) => match status.code() {
            Some(code) => Request::BridgeResult(BridgeResult {
                bridge,
                exit: Some(code),
                error: None,
            }),
            None => result_error(bridge, "terminated by signal".to_owned()),
        },
        Err(e) => result_error(bridge, format!("wait failed: {e}")),
    };
    let _ = out.send(result).await;
}

/// Streams one pipe of an exec as bridge chunks, ending with its eof
/// marker.
async fn pump_stream(
    bridge: &str,
    stream: &str,
    pipe: Option<impl tokio::io::AsyncRead + Unpin>,
    out: &mpsc::Sender<Request>,
) {
    let Some(mut pipe) = pipe else { return };
    let mut buf = vec![0u8; BRIDGE_CHUNK_MAX];
    loop {
        match pipe.read(&mut buf).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                if out
                    .send(data_chunk(bridge, stream, &buf[..n], false))
                    .await
                    .is_err()
                {
                    return;
                }
            }
        }
    }
    let _ = out.send(data_chunk(bridge, stream, &[], true)).await;
}

/// Streams an approved read: the file's bytes as chunks, then a clean
/// result.
async fn run_read(bridge: String, read: BridgeRead, out: mpsc::Sender<Request>) {
    let mut file = match tokio::fs::File::open(&read.path).await {
        Ok(file) => file,
        Err(e) => {
            let _ = out
                .send(result_error(
                    bridge,
                    format!("cannot read {}: {e}", read.path),
                ))
                .await;
            return;
        }
    };
    let mut buf = vec![0u8; BRIDGE_CHUNK_MAX];
    loop {
        match file.read(&mut buf).await {
            Ok(0) => break,
            Ok(n) => {
                if out
                    .send(data_chunk(&bridge, "data", &buf[..n], false))
                    .await
                    .is_err()
                {
                    return;
                }
            }
            Err(e) => {
                let _ = out
                    .send(result_error(bridge, format!("read failed: {e}")))
                    .await;
                return;
            }
        }
    }
    let _ = out.send(data_chunk(&bridge, "data", &[], true)).await;
    let _ = out
        .send(Request::BridgeResult(BridgeResult {
            bridge,
            exit: None,
            error: None,
        }))
        .await;
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]
mod tests {
    use super::*;

    /// A write request targeting the given path.
    fn write_request(path: &std::path::Path) -> BridgeRequest {
        BridgeRequest {
            session: "s1".into(),
            agent_id: "a1".into(),
            op: BridgeOp::Write,
            exec: None,
            read: None,
            write: Some(ctx::wire::BridgeWrite {
                path: path.display().to_string(),
            }),
        }
    }

    /// A serve wired to fresh channels: the bounded payload side is
    /// held open unread, and `seen` observes the control side.
    fn serve_pair(auto: bool) -> (BridgeServe, mpsc::Receiver<Request>, ServeSeen) {
        let (out, payload) = mpsc::channel(8);
        let (ctl, seen) = mpsc::unbounded_channel();
        (BridgeServe::new(auto, out, ctl), payload, seen)
    }

    type ServeSeen = mpsc::UnboundedReceiver<Request>;

    /// An ask fed answers through a channel; an unanswered prompt stays
    /// pending.
    fn channel_ask() -> (mpsc::Sender<String>, Ask) {
        let (answers, pending) = mpsc::channel::<String>(8);
        let pending = std::sync::Arc::new(tokio::sync::Mutex::new(pending));
        let ask = Box::new(move |_: String| {
            let pending = std::sync::Arc::clone(&pending);
            tokio::spawn(async move { pending.lock().await.recv().await.unwrap_or_default() })
        });
        (answers, ask)
    }

    #[tokio::test]
    async fn auto_approves_without_prompting() {
        let dir = tempfile::tempdir().unwrap();
        let (mut serve, _payload, mut seen) = serve_pair(true);
        serve.ask = Box::new(|_| panic!("must not prompt"));
        serve
            .serve("b1".to_owned(), write_request(&dir.path().join("f")))
            .await;
        assert!(matches!(
            seen.recv().await.unwrap(),
            Request::BridgeAnswer(BridgeAnswer { allow: true, .. })
        ));
    }

    #[tokio::test]
    async fn an_earlier_allow_all_approves_without_prompting() {
        let dir = tempfile::tempdir().unwrap();
        let (mut serve, _payload, mut seen) = serve_pair(false);
        serve.allow_all = true;
        serve.ask = Box::new(|_| panic!("must not prompt"));
        serve
            .serve("b1".to_owned(), write_request(&dir.path().join("f")))
            .await;
        assert!(matches!(
            seen.recv().await.unwrap(),
            Request::BridgeAnswer(BridgeAnswer { allow: true, .. })
        ));
    }

    #[test]
    fn prompt_answers_map_to_verdicts() {
        assert_eq!(parse_verdict("a\n"), Verdict::Allow);
        assert_eq!(parse_verdict("yes\n"), Verdict::Allow);
        assert_eq!(parse_verdict("A\n"), Verdict::AllowAll);
        assert_eq!(parse_verdict("all\n"), Verdict::AllowAll);
        assert_eq!(parse_verdict("d\n"), Verdict::Deny);
        // Anything unrecognized denies, an empty answer included.
        assert_eq!(parse_verdict("\n"), Verdict::Deny);
        assert_eq!(parse_verdict(""), Verdict::Deny);
    }

    /// While one prompt's verdict is pending, other frames keep being
    /// served: an already-allowed write completes end to end before the
    /// verdict lands.
    #[tokio::test]
    async fn frames_are_served_while_a_prompt_is_pending() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("landed.txt");
        let (mut serve, _payload, mut seen) = serve_pair(false);
        let (answers, ask) = channel_ask();
        serve.ask = ask;

        serve.serve("b1".to_owned(), write_request(&path)).await;
        answers.send("a\n".to_owned()).await.unwrap();
        let verdict = serve.verdict().await;
        serve.resolve(verdict).await;
        assert!(matches!(
            seen.recv().await.unwrap(),
            Request::BridgeAnswer(BridgeAnswer { allow: true, .. })
        ));

        // b2's prompt stays unanswered...
        serve
            .serve("b2".to_owned(), write_request(&dir.path().join("other")))
            .await;
        assert!(seen.try_recv().is_err());

        // ...while b1's payload is served to completion.
        serve
            .receive(
                "b1",
                &BridgeChunk {
                    data: base64::encode(b"hello"),
                    eof: true,
                },
            )
            .await;
        assert!(matches!(
            seen.recv().await.unwrap(),
            Request::BridgeResult(BridgeResult {
                exit: None,
                error: None,
                ..
            })
        ));
        assert_eq!(std::fs::read(&path).unwrap(), b"hello");

        // The pending verdict then lands and denies b2.
        answers.send("d\n".to_owned()).await.unwrap();
        let verdict = serve.verdict().await;
        serve.resolve(verdict).await;
        assert!(matches!(
            seen.recv().await.unwrap(),
            Request::BridgeAnswer(BridgeAnswer { allow: false, .. })
        ));
    }

    /// An allow-all verdict approves the whole queue behind it without
    /// further prompts.
    #[tokio::test]
    async fn an_allow_all_verdict_approves_queued_requests() {
        let dir = tempfile::tempdir().unwrap();
        let (mut serve, _payload, mut seen) = serve_pair(false);
        let (answers, ask) = channel_ask();
        serve.ask = ask;

        serve
            .serve("b1".to_owned(), write_request(&dir.path().join("one")))
            .await;
        serve
            .serve("b2".to_owned(), write_request(&dir.path().join("two")))
            .await;
        answers.send("A\n".to_owned()).await.unwrap();
        let verdict = serve.verdict().await;
        serve.resolve(verdict).await;

        for _ in 0..2 {
            assert!(matches!(
                seen.recv().await.unwrap(),
                Request::BridgeAnswer(BridgeAnswer { allow: true, .. })
            ));
        }
        assert!(serve.allow_all);
        assert!(serve.prompting.is_none());
    }

    #[test]
    fn descriptions_name_the_operation() {
        let request = BridgeRequest {
            session: "s1".into(),
            agent_id: "a1".into(),
            op: BridgeOp::Exec,
            exec: Some(BridgeExec {
                argv: vec!["git".into(), "status".into()],
                cwd: Some("/repo".into()),
                timeout_s: 600,
            }),
            read: None,
            write: None,
        };
        assert_eq!(describe(&request), "exec \"git\" \"status\" in \"/repo\"");
        let request = BridgeRequest {
            session: "s1".into(),
            agent_id: "a1".into(),
            op: BridgeOp::Read,
            exec: None,
            read: Some(BridgeRead {
                path: "/etc/hosts".into(),
            }),
            write: None,
        };
        assert_eq!(describe(&request), "read \"/etc/hosts\"");
    }

    /// An exec request targeting the given argv.
    fn exec_request(argv: &[&str]) -> BridgeRequest {
        BridgeRequest {
            session: "s1".into(),
            agent_id: "a1".into(),
            op: BridgeOp::Exec,
            exec: Some(BridgeExec {
                argv: argv.iter().map(|a| (*a).to_owned()).collect(),
                cwd: None,
                timeout_s: 600,
            }),
            read: None,
            write: None,
        }
    }

    #[test]
    fn descriptions_escape_control_bytes_and_keep_elements_apart() {
        assert_eq!(
            describe(&exec_request(&["echo", "a\nb\x1b[2K"])),
            "exec \"echo\" \"a\\nb\\u{1b}[2K\""
        );
        assert_ne!(
            describe(&exec_request(&["rm", "-rf x"])),
            describe(&exec_request(&["rm", "-rf", "x"]))
        );
    }

    /// A multi-chunk write reassembles byte-identical through the
    /// serve-and-receive path.
    #[tokio::test]
    async fn a_multi_chunk_write_lands_byte_identical() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("landed.bin");
        let (mut serve, _payload, mut seen) = serve_pair(true);
        serve.serve("b1".to_owned(), write_request(&path)).await;
        assert!(matches!(
            seen.recv().await.unwrap(),
            Request::BridgeAnswer(BridgeAnswer { allow: true, .. })
        ));
        let payload: Vec<u8> = (0..(BRIDGE_CHUNK_MAX + 1024))
            .map(|i| u8::try_from(i % 251).unwrap())
            .collect();
        for part in payload.chunks(BRIDGE_CHUNK_MAX) {
            serve
                .receive(
                    "b1",
                    &BridgeChunk {
                        data: base64::encode(part),
                        eof: false,
                    },
                )
                .await;
        }
        serve
            .receive(
                "b1",
                &BridgeChunk {
                    data: String::new(),
                    eof: true,
                },
            )
            .await;
        assert!(matches!(
            seen.recv().await.unwrap(),
            Request::BridgeResult(BridgeResult {
                exit: None,
                error: None,
                ..
            })
        ));
        assert_eq!(std::fs::read(&path).unwrap(), payload);
    }

    /// Answers and results keep flowing while the payload channel sits
    /// at capacity: a second request and its verdict both settle.
    #[tokio::test]
    async fn a_full_payload_channel_never_blocks_answers_or_results() {
        const WAIT: std::time::Duration = std::time::Duration::from_secs(5);
        let dir = tempfile::tempdir().unwrap();
        let (out, _payload) = mpsc::channel(1);
        out.try_send(Request::BridgeResult(BridgeResult {
            bridge: "fill".to_owned(),
            exit: None,
            error: None,
        }))
        .unwrap();
        let (ctl, mut seen) = mpsc::unbounded_channel();
        let (answers, ask) = channel_ask();
        let mut serve = BridgeServe::new(false, out, ctl);
        serve.ask = ask;

        serve
            .serve("b1".to_owned(), write_request(&dir.path().join("one")))
            .await;
        serve
            .serve("b2".to_owned(), write_request(&dir.path().join("two")))
            .await;
        answers.send("a\n".to_owned()).await.unwrap();
        let verdict = tokio::time::timeout(WAIT, serve.verdict()).await.unwrap();
        tokio::time::timeout(WAIT, serve.resolve(verdict))
            .await
            .unwrap();
        assert!(matches!(
            seen.recv().await.unwrap(),
            Request::BridgeAnswer(BridgeAnswer { allow: true, .. })
        ));

        // b1's payload settles clean past the full channel...
        tokio::time::timeout(
            WAIT,
            serve.receive(
                "b1",
                &BridgeChunk {
                    data: base64::encode(b"x"),
                    eof: true,
                },
            ),
        )
        .await
        .unwrap();
        assert!(matches!(
            seen.recv().await.unwrap(),
            Request::BridgeResult(BridgeResult {
                exit: None,
                error: None,
                ..
            })
        ));

        // ...and b2's verdict still lands.
        answers.send("d\n".to_owned()).await.unwrap();
        let verdict = tokio::time::timeout(WAIT, serve.verdict()).await.unwrap();
        tokio::time::timeout(WAIT, serve.resolve(verdict))
            .await
            .unwrap();
        assert!(matches!(
            seen.recv().await.unwrap(),
            Request::BridgeAnswer(BridgeAnswer { allow: false, .. })
        ));
    }

    #[test]
    fn reset_clears_the_allow_all_grant() {
        let (out, _payload) = mpsc::channel(8);
        let (ctl, _seen) = mpsc::unbounded_channel();
        let mut serve = BridgeServe::new(false, out, ctl);
        serve.allow_all = true;
        serve.reset();
        assert!(!serve.allow_all);
    }
}
