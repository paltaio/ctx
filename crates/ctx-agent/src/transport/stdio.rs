//! The stdio connection: one JSON frame per line on each side.

use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::sync::Arc;
use std::sync::mpsc::Receiver;

use super::hello::{Gate, PRE_HELLO_FRAME_BYTES, Verdict, invalid, too_large};
use super::{Inbound, Out, Outbound, Queue, Settings, deliver, spawn};
use crate::protocol::{Frame, Mode};

/// Serves the stdio connection on the calling thread.
///
/// A line longer than 65,536 bytes before `hello` succeeds, or longer than
/// `max_frame_bytes` after, is dropped up to its newline and answered
/// `invalid`; blank lines are skipped. `handler` runs on the calling
/// thread, so no input is read while it runs. When `input` ends, `handler`
/// receives [`Inbound::Closed`] and output keeps flowing until every
/// [`Outbound`] is dropped or closed; this returns after that. A read error
/// ends the input like end of file and is returned. Once the connection is
/// a slow consumer, lines are read and dropped.
pub fn serve_stdio(
    input: impl Read,
    output: impl Write + Send + 'static,
    settings: &Settings,
    mut handler: impl FnMut(Inbound),
) -> io::Result<()> {
    let (outbound, rx) = Outbound::new(settings);
    let queue = Arc::clone(&outbound.queue);
    let writer = spawn("stdio-writer", settings.thread_stack_bytes, move || {
        write_lines(output, &rx, &queue);
    })?;
    let mut gate = Gate::new(Mode::Stdio, None, settings.limits);
    let mut lines = LineReader::new(BufReader::new(input), PRE_HELLO_FRAME_BYTES);
    let result = loop {
        let line = match lines.next_line() {
            Ok(Some(line)) => line,
            Ok(None) => break Ok(()),
            Err(e) => break Err(e),
        };
        if outbound.is_slow() {
            continue;
        }
        let text = match line {
            Line::TooLong => {
                let _ = outbound.send(&Frame::Res(too_large(lines.max)));
                continue;
            }
            Line::Frame(bytes) => match String::from_utf8(bytes) {
                Ok(text) if text.trim_ascii().is_empty() => continue,
                Ok(text) => text,
                Err(_) => {
                    let _ = outbound.send(&Frame::Res(invalid("", "malformed frame")));
                    continue;
                }
            },
        };
        let verdict = gate.on_text(&text);
        if matches!(verdict, Verdict::Ready(..)) {
            lines.max = settings.limits.max_frame_bytes;
        }
        if let Some(res) = deliver(verdict, &outbound, &mut handler) {
            let _ = outbound.send(&Frame::Res(res));
        }
    };
    handler(Inbound::Closed);
    drop(outbound);
    let _ = writer.join();
    result
}

/// Writes queued frames as lines. Once the connection is a slow consumer
/// nothing more is written.
fn write_lines(output: impl Write, rx: &Receiver<Out>, queue: &Queue) {
    let mut w = BufWriter::new(output);
    for out in rx {
        if queue.is_slow() {
            return;
        }
        match out {
            Out::Text(text) => {
                queue.taken();
                let written = w
                    .write_all(text.as_bytes())
                    .and_then(|()| w.write_all(b"\n"))
                    .and_then(|()| w.flush());
                if written.is_err() {
                    return;
                }
            }
            Out::Close(..) | Out::Done | Out::Slow => return,
            Out::Ping | Out::Pong | Out::Flush => {}
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Line {
    /// A line without its newline, at most the limit long.
    Frame(Vec<u8>),
    /// A line over the limit, already dropped.
    TooLong,
}

/// Splits input at `\n`, holding at most `max` bytes of a line. A new
/// `max` applies from the next line on.
struct LineReader<R> {
    inner: R,
    max: u64,
}

impl<R: BufRead> LineReader<R> {
    fn new(inner: R, max: u64) -> Self {
        Self { inner, max }
    }

    /// The next line; a last line without a newline counts. `None` at end
    /// of input.
    fn next_line(&mut self) -> io::Result<Option<Line>> {
        let mut line = Vec::new();
        let mut too_long = false;
        loop {
            let chunk = match self.inner.fill_buf() {
                Ok(chunk) => chunk,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            };
            if chunk.is_empty() {
                return Ok(match (too_long, line.is_empty()) {
                    (true, _) => Some(Line::TooLong),
                    (false, true) => None,
                    (false, false) => Some(Line::Frame(line)),
                });
            }
            let newline = chunk.iter().position(|&b| b == b'\n');
            let part = &chunk[..newline.unwrap_or(chunk.len())];
            if !too_long {
                if (line.len() + part.len()) as u64 > self.max {
                    too_long = true;
                    line = Vec::new();
                } else {
                    line.extend_from_slice(part);
                }
            }
            let used = newline.map_or(chunk.len(), |i| i + 1);
            self.inner.consume(used);
            if newline.is_some() {
                return Ok(Some(if too_long {
                    Line::TooLong
                } else {
                    Line::Frame(line)
                }));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines(input: &[u8], max: u64) -> Vec<Line> {
        let mut reader = LineReader::new(BufReader::with_capacity(4, input), max);
        let mut out = Vec::new();
        while let Some(line) = reader.next_line().expect("reading a slice") {
            out.push(line);
        }
        out
    }

    #[test]
    fn long_lines_are_dropped_up_to_their_newline() {
        assert_eq!(
            lines(b"12345\n123456\n\n1234567890abc\nab", 5),
            [
                Line::Frame(b"12345".to_vec()),
                Line::TooLong,
                Line::Frame(Vec::new()),
                Line::TooLong,
                Line::Frame(b"ab".to_vec()),
            ]
        );
        assert_eq!(lines(b"123456", 5), [Line::TooLong]);
        assert_eq!(lines(b"", 5), []);
    }
}
