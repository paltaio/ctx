//! A turn's stream means the same wherever its reads are cut. Captured
//! streams go through the line reader of the sandbox runner in chunks of
//! many shapes, and from there through the parser of their drive.

#![expect(clippy::unwrap_used, clippy::panic, reason = "tests fail loudly")]

use std::collections::VecDeque;
use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use ctx::engine::antigravity::AntigravityEngine;
use ctx::engine::claude::ClaudeEngine;
use ctx::engine::codex::CodexEngine;
use ctx::engine::grok::GrokEngine;
use ctx::engine::opencode::OpencodeEngine;
use ctx::engine::{Engine, ExecSpec, TurnEnd, TurnOutcome, TurnSpec};
use ctx::sandbox::{
    ExecChunk, ExecHandle, ExecStream, SandboxDriver, SandboxError, SandboxId, SandboxInfo,
    SandboxSpec,
};
use ctx::session::{ProcessRunner, SandboxProcessRunner};
use ctx::wire::Event;

#[path = "common/turn.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_turn;

/// One way an engine runs a turn, with the streams captured from it.
struct Drive {
    name: &'static str,
    engine: fn() -> Box<dyn Engine>,
    /// The turn that makes the engine choose this drive.
    spec: fn() -> TurnSpec,
    /// The directory of the captures under `tests/fixtures`.
    fixtures: &'static str,
    /// Fits a capture to the requests the drive sends.
    prepare: fn(String) -> String,
    /// Whether the parser writes to the engine's stdin.
    writes_stdin: bool,
}

const DRIVES: &[Drive] = &[
    Drive {
        name: "claude",
        engine: || Box::new(ClaudeEngine::new()),
        spec: || common_turn::spec("claude-sonnet-5-5", None),
        fixtures: "claude",
        prepare: |text| text,
        writes_stdin: false,
    },
    Drive {
        name: "grok exec",
        engine: || Box::new(GrokEngine::new()),
        spec: || common_turn::spec("grok-4.5", None),
        fixtures: "grok",
        prepare: |text| text,
        writes_stdin: false,
    },
    Drive {
        name: "grok agent stdio",
        engine: || Box::new(GrokEngine::new()),
        spec: || TurnSpec {
            watched: true,
            ..common_turn::spec("grok-4.5", None)
        },
        fixtures: "grok-acp",
        prepare: |text| {
            let text = answer_as(&text, "sessionId", 2);
            answer_as(&text, "stopReason", 4)
        },
        writes_stdin: true,
    },
    Drive {
        name: "codex exec",
        engine: || Box::new(CodexEngine::new()),
        spec: || common_turn::spec("gpt-6-luna", None),
        fixtures: "codex/exec",
        prepare: |text| text,
        writes_stdin: false,
    },
    Drive {
        name: "codex app-server",
        engine: || Box::new(CodexEngine::new()),
        spec: || TurnSpec {
            watched: true,
            ..common_turn::spec("gpt-6-luna", None)
        },
        fixtures: "codex/app-server",
        prepare: |text| text,
        writes_stdin: true,
    },
    Drive {
        name: "opencode run",
        engine: || Box::new(OpencodeEngine::new()),
        spec: || common_turn::spec("openrouter/openai/gpt-4.1-nano", None),
        fixtures: "opencode",
        prepare: |text| text,
        writes_stdin: false,
    },
    Drive {
        name: "opencode acp",
        engine: || Box::new(OpencodeEngine::new()),
        spec: || TurnSpec {
            watched: true,
            ..common_turn::spec("openrouter/openai/gpt-4.1-nano", None)
        },
        fixtures: "opencode-acp",
        prepare: |text| text,
        writes_stdin: true,
    },
    Drive {
        name: "antigravity acp",
        engine: || Box::new(AntigravityEngine::new()),
        spec: || common_turn::spec("gemini-3.6-flash", None),
        fixtures: "antigravity-acp",
        prepare: |text| text,
        writes_stdin: true,
    },
];

/// Gives the first response whose result starts with `key` the id the
/// drive uses for that request. The client that made the captures
/// numbered its requests in its own way.
fn answer_as(text: &str, key: &str, id: u64) -> String {
    let Some(at) = text.find(&format!(r#","result":{{"{key}""#)) else {
        return text.to_owned();
    };
    let start = text[..at].rfind(':').unwrap() + 1;
    format!("{}{id}{}", &text[..start], &text[at..])
}

/// Whether a chunk ends in front of the byte at this index, which is
/// never the first.
type Cut = fn(&[u8], usize) -> bool;

const WHOLE: Cut = |_, _| false;

const CUTS: [(&str, Cut); 8] = [
    ("at every byte", |_, _| true),
    ("every 4096 bytes", |_, at| at.is_multiple_of(4096)),
    // A colon is never the first or the last byte of a JSON object.
    ("inside every frame", |bytes, at| bytes[at] == b':'),
    ("inside every multi-byte character", |bytes, at| {
        bytes[at] & 0xC0 == 0x80
    }),
    ("one byte before every newline", |bytes, at| {
        bytes.get(at + 1) == Some(&b'\n')
    }),
    ("before every newline", |bytes, at| bytes[at] == b'\n'),
    ("after every newline", |bytes, at| bytes[at - 1] == b'\n'),
    ("one byte after every newline", |bytes, at| {
        at > 1 && bytes[at - 2] == b'\n'
    }),
];

fn chunks(bytes: &[u8], cut: Cut) -> VecDeque<Vec<u8>> {
    let mut chunks = VecDeque::new();
    let mut chunk = Vec::new();
    for (at, byte) in bytes.iter().enumerate() {
        if at > 0 && cut(bytes, at) {
            chunks.push_back(std::mem::take(&mut chunk));
        }
        chunk.push(*byte);
    }
    chunks.push_back(chunk);
    chunks
}

/// A sandbox whose exec writes the given chunks to stdout, one per read.
struct ChunkDriver(Mutex<VecDeque<Vec<u8>>>);

#[async_trait]
impl SandboxDriver for ChunkDriver {
    async fn create(&self, _spec: &SandboxSpec) -> Result<SandboxId, SandboxError> {
        Ok(SandboxId::new("sb1"))
    }

    async fn exec(
        &self,
        _id: &SandboxId,
        _e: &ExecSpec,
    ) -> Result<Box<dyn ExecHandle>, SandboxError> {
        let chunks = std::mem::take(&mut *self.0.lock().unwrap());
        Ok(Box::new(ChunkExec(chunks)))
    }

    async fn destroy(&self, _id: &SandboxId) -> Result<(), SandboxError> {
        Ok(())
    }

    async fn list(&self, _label_filters: &[String]) -> Result<Vec<SandboxInfo>, SandboxError> {
        Ok(Vec::new())
    }
}

struct ChunkExec(VecDeque<Vec<u8>>);

#[async_trait]
impl ExecHandle for ChunkExec {
    async fn next_chunk(&mut self) -> Result<Option<ExecChunk>, SandboxError> {
        let stream = ExecStream::Stdout;
        Ok(self.0.pop_front().map(|bytes| ExecChunk { stream, bytes }))
    }

    async fn wait(&mut self) -> Result<i64, SandboxError> {
        Ok(0)
    }

    async fn kill(&mut self) {}
}

/// What a stream comes to.
struct Parsed {
    lines: usize,
    events: Vec<Event>,
    /// The frames for the engine's stdin, in the order they are written.
    stdin: Vec<String>,
    outcome: TurnOutcome,
}

impl Parsed {
    /// Compares two parses of the same stream, tolerating a 1-second
    /// wall-clock rollover on relative `retryAfterMs`-derived
    /// `rate_limit.reset_unix` timestamps.
    fn matches(&self, other: &Self) -> bool {
        if self.lines != other.lines || self.events != other.events || self.stdin != other.stdin {
            return false;
        }
        let mut a = self.outcome.clone();
        let mut b = other.outcome.clone();
        if let (Some(ra), Some(rb)) = (&mut a.rate_limit, &mut b.rate_limit)
            && let (Some(ta), Some(tb)) = (ra.reset_unix, rb.reset_unix)
            && ta.abs_diff(tb) <= 2
        {
            ra.reset_unix = None;
            rb.reset_unix = None;
        }
        a == b
    }
}

/// Reads the chunks as the stdout of a turn. The turn loop stops at the
/// line that ends the turn; here the parser gets the lines after it too.
async fn parse(drive: &Drive, chunks: VecDeque<Vec<u8>>) -> Parsed {
    let engine = (drive.engine)();
    let spec = (drive.spec)();
    let driver = Arc::new(ChunkDriver(Mutex::new(chunks)));
    let runner = SandboxProcessRunner::new(driver, SandboxId::new("sb1"));
    let mut process = runner
        .spawn("s1", &engine.turn_command(&spec))
        .await
        .unwrap();
    let mut parser = engine.turn_parser(&spec);
    let mut lines = 0;
    let mut events = Vec::new();
    let mut stdin = parser.take_stdin();
    while let Some(line) = process.next_line().await.unwrap() {
        lines += 1;
        events.extend(parser.feed_line(&line.text));
        stdin.extend(parser.take_stdin());
    }
    Parsed {
        lines,
        events,
        stdin,
        outcome: common_turn::finish_replay(parser),
    }
}

fn captures(drive: &Drive) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = fs::read_dir(common_turn::fixture_path(drive.fixtures, ""))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "jsonl"))
        .collect();
    paths.sort();
    paths
}

#[tokio::test]
async fn split_streams_parse_identically() {
    for drive in DRIVES {
        let mut cuts_made = [0; CUTS.len()];
        let mut completed = false;
        let mut wrote_stdin = false;
        for path in captures(drive) {
            let text = (drive.prepare)(fs::read_to_string(&path).unwrap());
            let unterminated = text.strip_suffix('\n').unwrap();
            let whole = parse(drive, chunks(text.as_bytes(), WHOLE)).await;
            assert_eq!(whole.lines, text.matches('\n').count(), "{path:?}");
            completed |= whole.outcome.end == Some(TurnEnd::Completed);
            wrote_stdin |= !whole.stdin.is_empty();

            for (stream, end) in [(text.as_str(), "with"), (unterminated, "without")] {
                let uncut = ("nowhere", WHOLE);
                for (index, (place, cut)) in CUTS.into_iter().chain([uncut]).enumerate() {
                    let chunks = chunks(stream.as_bytes(), cut);
                    if let Some(made) = cuts_made.get_mut(index) {
                        *made += chunks.len() - 1;
                    }
                    let parsed = parse(drive, chunks).await;
                    let mut events = parsed.events.iter().zip(&whole.events);
                    assert!(
                        parsed.matches(&whole),
                        "{}, {path:?} {end} its last newline, cut {place}: \
                         {} lines against {}; first event that differs: {:?}",
                        drive.name,
                        parsed.lines,
                        whole.lines,
                        events.find(|(parsed, whole)| parsed != whole),
                    );
                }
            }
        }
        for ((place, _), made) in CUTS.iter().zip(cuts_made) {
            assert!(made > 0, "{}: no capture is cut {place}", drive.name);
        }
        assert!(completed, "{}: no capture completes a turn", drive.name);
        assert_eq!(wrote_stdin, drive.writes_stdin, "{}", drive.name);
    }
}
