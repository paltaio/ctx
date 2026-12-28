//! A scriptable stand-in for an engine CLI: plays a script to stdout line
//! by line and exits with the scripted code.
//!
//! The script comes from a path argument, or inline from the
//! `CTX_FAKE_SCRIPT` environment variable when no path is given. A
//! `--resume <id>` argument is accepted and ignored, so resume
//! invocations play their script the same way first turns do.
//!
//! A line that starts with one of the directives below runs it. Any other
//! `#` followed by a letter is an error, and every other line is written
//! to stdout verbatim. `<stream>` is `stdout` or `stderr`, and file names
//! hold no spaces.
//!
//! Output:
//!
//! - `#stderr <text>` writes the text to stderr as one line.
//! - `#partial <text>` writes the text to stdout without a newline.
//! - `#chunk <bytes> [<ms>]` cuts all later stdout lines into writes of
//!   that many bytes, across line and character boundaries, pausing after
//!   each one. On a pipe each write waits until the reader has taken the
//!   one before, so a write of up to 4096 bytes arrives as its own read.
//!   Any directive other than `#partial`, `#replay` and `#transcript`
//!   first writes out a chunk still short of its size. `#chunk 0` returns
//!   to whole lines; the pipe stays cut down to one page.
//! - `#endless <stream> <bytes>` writes that many bytes and no newline.
//! - `#flood <stream> <lines> <text>` writes the text that many times,
//!   one line each. Like `#endless`, it ignores `#chunk`.
//! - `#close <stream>` closes the stream; later writes to it vanish.
//!
//! Stdin:
//!
//! - `#stdin` reads one line and echoes it to stdout.
//! - `#drain` reads until the client closes stdin.
//! - `#record <file>` appends everything read from here on to the file.
//! - `#await <method> [<id>]` waits for a JSON-RPC message with that
//!   method. Messages that arrive before it are kept for later waits.
//!   With an id, every response played later under that id carries the id
//!   the client sent instead.
//!
//! Captures:
//!
//! - `#replay <file> [<first>-[<last>]]` plays the file, or the given
//!   lines of it, counted from 1. Bytes stay as captured, except in a
//!   response whose id an earlier `#await` mapped.
//! - `#transcript <file> [<first>-[<last>]]` plays the engine's side of a
//!   two-way JSON-RPC capture. Each line is an object: `d` is `>` for a
//!   message from the client or `<` for one from the engine, and `m` is
//!   the message. A `>` line waits for the client to send a message with
//!   the same method, or the answer to the same engine request; a `<`
//!   line is played, with the id the client chose in a response. Other
//!   keys are ignored.
//!
//! Process:
//!
//! - `#sleep <ms>` pauses with both streams open and silent.
//! - `#hang` closes stdout and stays alive until killed.
//! - `#ignore-term` makes the process survive SIGTERM.
//! - `#setsid` moves the process to its own session.
//! - `#pid <file>` appends the process id to the file as one line.
//! - `#write <file> <text>` replaces the file by one that holds the text
//!   as one line, through a rename.
//! - `#child <file> [setsid] [ignore-term] [hold]` starts a child that
//!   outlives this process and appends its pid to the file. Playback
//!   goes on once the child is set up. With `hold` it keeps the inherited
//!   stdout and stderr open. It exits after ten minutes if nothing kills
//!   it.
//! - `#signal <name>` ends the process by a signal, named like `KILL`.
//! - `#exit <code>` sets the exit code for the end of the script.

#![expect(clippy::print_stderr, reason = "CLI diagnostics go to stderr")]

use std::error::Error;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Write};
use std::os::fd::AsFd;
use std::os::unix::fs::FileTypeExt;
use std::process::{Command, ExitCode, Stdio};
use std::time::{Duration, Instant};
use std::{env, thread};

use nix::errno::Errno;
use nix::fcntl::{FcntlArg, fcntl};
use nix::poll::{PollFd, PollFlags, PollTimeout, poll};
use nix::sys::signal::{SigSet, Signal, raise};
use nix::unistd::{dup2_stderr, dup2_stdout, setsid};
use serde_json::Value;

use client::Client;

mod client;

/// The environment variable an inline script is read from.
const SCRIPT_ENV: &str = "CTX_FAKE_SCRIPT";

/// How long a child gets to report its pid, and a reader to take the
/// output that precedes the first chunk.
const WAIT: Duration = Duration::from_secs(10);

/// How long an unkilled child lives.
const CHILD_LIFE_MS: u32 = 600_000;

type Played<T> = Result<T, Box<dyn Error>>;

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(message) => {
            eprintln!("ctx-fake-engine: {message}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Played<ExitCode> {
    let mut path = None;
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--resume" => {
                args.next().ok_or("--resume needs a session id")?;
            }
            _ if path.is_none() => path = Some(arg),
            _ => return Err(format!("unexpected argument {arg:?}").into()),
        }
    }
    let script = match path {
        Some(path) => {
            fs::read_to_string(&path).map_err(|e| format!("cannot read script {path:?}: {e}"))?
        }
        None => env::var(SCRIPT_ENV)
            .map_err(|_| format!("no script: pass a path or set {SCRIPT_ENV}"))?,
    };

    // A blocked signal stays blocked across exec, so a child of a process
    // that ignores SIGTERM starts out ignoring it too.
    SigSet::from(Signal::SIGTERM).thread_unblock()?;
    let mut player = Player::new()?;
    for line in script.lines() {
        player.step(line).map_err(|e| format!("{line:?}: {e}"))?;
    }
    player.flush()?;
    Ok(ExitCode::from(player.exit))
}

struct Player {
    stdout: File,
    stderr: File,
    /// The write size and the pause after each write.
    chunk: Option<(usize, Duration)>,
    /// Output short of a full chunk.
    pending: Vec<u8>,
    client: Client,
    exit: u8,
}

impl Player {
    fn new() -> io::Result<Self> {
        Ok(Self {
            // std's own handles buffer by line, which would break a chunk
            // at each newline.
            stdout: File::from(io::stdout().as_fd().try_clone_to_owned()?),
            stderr: File::from(io::stderr().as_fd().try_clone_to_owned()?),
            chunk: None,
            pending: Vec::new(),
            client: Client::default(),
            exit: 0,
        })
    }

    fn step(&mut self, line: &str) -> Played<()> {
        let (name, args) = line.split_once(' ').unwrap_or((line, ""));
        let output = matches!(name, "#partial" | "#replay" | "#transcript");
        if name.starts_with('#') && !output {
            self.flush()?;
        }
        match name {
            "#stderr" => writeln!(self.stderr, "{args}")?,
            "#partial" => self.play(args.as_bytes())?,
            "#chunk" => self.set_chunk(args)?,
            "#endless" => {
                let (stream, bytes) = pair(args)?;
                let mut line = io::repeat(b'x').take(bytes.parse()?);
                io::copy(&mut line, self.stream(stream)?)?;
            }
            "#flood" => {
                let (stream, rest) = pair(args)?;
                let (lines, text) = pair(rest)?;
                let mut out = BufWriter::with_capacity(1 << 16, self.stream(stream)?);
                for _ in 0..lines.parse::<u64>()? {
                    writeln!(out, "{text}")?;
                }
                out.flush()?;
            }
            "#close" => self.close(args)?,
            "#stdin" => {
                let line = self.client.read_line()?;
                self.play(line.as_bytes())?;
            }
            "#drain" => while !self.client.read_line()?.is_empty() {},
            "#record" => self.client.record(append(args)?),
            "#await" => {
                let (method, id) = args.split_once(' ').unwrap_or((args, "null"));
                let id: Value = serde_json::from_str(id)?;
                self.client.request(method, &id)?;
            }
            "#replay" => {
                for line in captured(args)? {
                    self.frame(&line)?;
                }
            }
            "#transcript" => {
                for line in captured(args)? {
                    self.exchange(&serde_json::from_slice(&line)?)?;
                }
            }
            "#sleep" => thread::sleep(Duration::from_millis(args.trim().parse()?)),
            "#hang" => {
                self.close("stdout")?;
                loop {
                    thread::park();
                }
            }
            "#ignore-term" => SigSet::from(Signal::SIGTERM).thread_block()?,
            "#setsid" => {
                setsid()?;
            }
            // One write per line, so lines from several processes never mix.
            "#pid" => append(args)?.write_all(format!("{}\n", std::process::id()).as_bytes())?,
            "#write" => {
                let (file, text) = pair(args)?;
                let staged = format!("{file}.staged-{}", std::process::id());
                fs::write(&staged, format!("{text}\n"))?;
                fs::rename(staged, file)?;
            }
            "#child" => start_child(args)?,
            "#signal" => {
                let signal: Signal = format!("SIG{args}").parse()?;
                // The Rust runtime's SIGSEGV and SIGBUS handlers only
                // restore the default action the first time.
                raise(signal)?;
                raise(signal)?;
                return Err("the signal did not end the process".into());
            }
            "#exit" => self.exit = args.trim().parse()?,
            _ if name
                .strip_prefix('#')
                .is_some_and(|word| word.starts_with(|c: char| c.is_ascii_alphabetic())) =>
            {
                return Err("no such directive".into());
            }
            _ => self.frame(format!("{line}\n").as_bytes())?,
        }
        Ok(())
    }

    /// Plays one line of engine output under the client's own id.
    fn frame(&mut self, line: &[u8]) -> io::Result<()> {
        match self.client.readdress(line) {
            Some(line) => self.play(&line),
            None => self.play(line),
        }
    }

    /// One line of a two-way capture.
    fn exchange(&mut self, entry: &Value) -> Played<()> {
        let message = &entry["m"];
        match entry["d"].as_str() {
            Some(">") => {
                self.flush()?;
                match message["method"].as_str() {
                    Some(method) => self.client.request(method, &message["id"]),
                    None => self.client.answer(&message["id"]),
                }
            }
            Some("<") => Ok(self.frame(format!("{message}\n").as_bytes())?),
            _ => Err(format!("no direction in {entry}").into()),
        }
    }

    fn play(&mut self, bytes: &[u8]) -> io::Result<()> {
        let Some((size, pause)) = self.chunk else {
            return self.stdout.write_all(bytes);
        };
        self.pending.extend_from_slice(bytes);
        let full = self.pending.len() - self.pending.len() % size;
        for chunk in self.pending[..full].chunks(size) {
            self.stdout.write_all(chunk)?;
            self.wait_until_read()?;
            thread::sleep(pause);
        }
        self.pending.drain(..full);
        Ok(())
    }

    fn flush(&mut self) -> io::Result<()> {
        if !self.pending.is_empty() {
            self.stdout.write_all(&self.pending)?;
            self.wait_until_read()?;
            self.pending.clear();
        }
        Ok(())
    }

    /// Waits until a chunk has left the pipe, which [`Self::set_chunk`]
    /// made one page long: it takes a write again only once it is empty.
    fn wait_until_read(&self) -> io::Result<()> {
        let mut stdout = [PollFd::new(self.stdout.as_fd(), PollFlags::POLLOUT)];
        poll(&mut stdout, PollTimeout::NONE)?;
        Ok(())
    }

    fn set_chunk(&mut self, args: &str) -> Played<()> {
        let (size, pause) = args.split_once(' ').unwrap_or((args, "0"));
        let size: usize = size.parse()?;
        self.chunk = (size > 0).then_some((size, Duration::from_millis(pause.parse()?)));
        if size > 0 && self.stdout.metadata()?.file_type().is_fifo() {
            let deadline = Instant::now() + WAIT;
            // Busy means the pipe still holds more than fits in one page.
            while let Err(e) = fcntl(&self.stdout, FcntlArg::F_SETPIPE_SZ(4096)) {
                if e != Errno::EBUSY || Instant::now() > deadline {
                    return Err(e.into());
                }
                thread::sleep(Duration::from_millis(1));
            }
            self.wait_until_read()?;
        }
        Ok(())
    }

    fn stream(&mut self, name: &str) -> Played<&mut File> {
        match name {
            "stdout" => Ok(&mut self.stdout),
            "stderr" => Ok(&mut self.stderr),
            _ => Err(format!("no stream {name:?}").into()),
        }
    }

    fn close(&mut self, stream: &str) -> Played<()> {
        let null = File::options().write(true).open("/dev/null")?;
        let copy = self.stream(stream)?;
        // Both the descriptor a child would inherit and the copy this
        // player writes to have to go.
        match stream {
            "stdout" => dup2_stdout(&null)?,
            _ => dup2_stderr(&null)?,
        }
        *copy = null;
        Ok(())
    }
}

fn pair(args: &str) -> Played<(&str, &str)> {
    Ok(args.split_once(' ').ok_or("an argument is missing")?)
}

fn append(path: &str) -> io::Result<File> {
    File::options().create(true).append(true).open(path)
}

/// The lines a `<file> [<first>-[<last>]]` argument names, each with its
/// newline.
fn captured(args: &str) -> Played<Vec<Vec<u8>>> {
    let (path, range) = args.split_once(' ').unwrap_or((args, "1-"));
    let capture = fs::read(path)?;
    let lines: Vec<&[u8]> = capture.split_inclusive(|b| *b == b'\n').collect();
    let (first, last) = range.split_once('-').ok_or("a range is <first>-<last>")?;
    let first: usize = first.parse()?;
    let last = match last {
        "" => lines.len(),
        last => last.parse()?,
    };
    let picked = first
        .checked_sub(1)
        .and_then(|skipped| lines.get(skipped..last))
        .ok_or_else(|| format!("the file has {} lines", lines.len()))?;
    Ok(picked.iter().map(|line| line.to_vec()).collect())
}

/// Starts this program again as a child that outlives it, and returns
/// once the child has listed its pid.
fn start_child(args: &str) -> Played<()> {
    let mut words = args.split_whitespace();
    let file = words.next().ok_or("the pid file is missing")?;
    let mut script = String::new();
    let mut hold = false;
    for word in words {
        match word {
            "setsid" | "ignore-term" => writeln!(script, "#{word}")?,
            "hold" => hold = true,
            _ => return Err(format!("unknown child option {word:?}").into()),
        }
    }
    write!(script, "#pid {file}\n#sleep {CHILD_LIFE_MS}\n")?;
    let output = || {
        if hold {
            Stdio::inherit()
        } else {
            Stdio::null()
        }
    };
    let mut child = Command::new(env::current_exe()?)
        .env(SCRIPT_ENV, script)
        .stdin(Stdio::null())
        .stdout(output())
        .stderr(output())
        .spawn()?;
    let pid = format!("{}\n", child.id());
    let deadline = Instant::now() + WAIT;
    while !fs::read_to_string(file)
        .is_ok_and(|pids| pids.split_inclusive('\n').any(|line| line == pid))
    {
        if Instant::now() > deadline {
            child.kill()?;
            child.wait()?;
            return Err("the child did not start".into());
        }
        thread::sleep(Duration::from_millis(1));
    }
    Ok(())
}
