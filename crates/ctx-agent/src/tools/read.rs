//! The read tool: a text file's numbered lines, in windows.

use std::fmt::Write as _;
use std::io::{self, Read};
use std::path::Path;

use super::Outcome;
use super::args::ReadArgs;
use super::file::{Ledger, open_nonblocking, read_some, resolve, test_pause, unchanged};

/// Longer lines are cut to this many characters.
const LINE_CHARS: usize = 2000;
/// Bytes of a line kept while scanning: enough for `LINE_CHARS`
/// characters and the sign that there are more.
const LINE_KEEP: usize = LINE_CHARS * 4 + 4;
/// The output holds at most this many bytes of numbered lines.
const OUTPUT_BYTES: usize = 50 << 10;
/// A read stops once it has read more than this many bytes.
const SCAN_BYTES: u64 = 64 << 20;
/// A NUL byte this early marks a binary file.
const BINARY_PROBE: u64 = 8 << 10;

pub(super) fn run(
    args: &ReadArgs,
    cwd: &Path,
    ledger: &mut Ledger,
    id: u64,
) -> Result<Outcome, String> {
    let shown = args.path.as_str();
    let path = resolve(cwd, shown);
    let cannot = |e: io::Error| format!("cannot read {shown}: {e}");
    let mut file = open_nonblocking(&path).map_err(|e| match e.kind() {
        io::ErrorKind::NotFound => format!("file not found: {shown}"),
        io::ErrorKind::PermissionDenied => format!("permission denied: {shown}"),
        _ => cannot(e),
    })?;
    let meta = file.metadata().map_err(cannot)?;
    if meta.is_dir() {
        return Err(format!("{shown} is a directory; list it with shell ls"));
    }
    if !meta.is_file() {
        return Err(format!("{shown} is not a regular file; use shell"));
    }
    let skill = path.file_name().is_some_and(|name| name == "SKILL.md");
    let mut bytes = Vec::new();
    let scan = Scan::new(args.offset, args.limit)
        .scan(&mut file, skill.then_some(&mut bytes))
        .map_err(cannot)?;
    if scan.binary {
        return Err(format!(
            "{shown} looks binary ({} bytes); inspect it with shell, for example hexdump -C {shown} | head",
            meta.len()
        ));
    }
    test_pause("CTX_AGENT_TEST_AFTER_SCAN").map_err(cannot)?;
    let closing = file.metadata().map_err(cannot)?;
    let lines = scan.coverage().filter(|_| scan.read == closing.len());
    let eof = scan.count;
    let mut outcome = Outcome::ok(scan.render(shown)?);
    ledger.record_read(&meta, &closing, lines.clone(), eof);
    if skill
        && let Some(lines) = lines
        && unchanged(&meta, &closing)
        && let Ok(canonical) = path.canonicalize()
        && canonical.to_str().is_some()
        && std::fs::metadata(&canonical).is_ok_and(|meta| unchanged(&closing, &meta))
    {
        let fingerprint = crate::prompt::fingerprint(&bytes, closing.len());
        if let Some(windows) =
            ledger.skill_window(&canonical, &closing, &fingerprint, lines, eof, id)
        {
            outcome.skill = Some((canonical, fingerprint, windows));
        }
    }
    Ok(outcome)
}

/// One pass over a file: the lines of the window, formatted, and the
/// count of every line.
#[derive(Debug)]
struct Scan {
    offset: u64,
    limit: u64,
    /// The current line's first bytes and its full length.
    line: Vec<u8>,
    line_len: usize,
    /// Lines finished so far.
    count: u64,
    /// The numbered lines of the window, one per line.
    out: String,
    /// Lines in `out`.
    lines: u64,
    read: u64,
    /// The scan ended at [`SCAN_BYTES`] before the end of the data.
    stopped: bool,
    any_line_truncated: bool,
    binary: bool,
}

impl Scan {
    fn new(offset: u64, limit: u64) -> Self {
        Self {
            offset,
            limit,
            line: Vec::new(),
            line_len: 0,
            count: 0,
            out: String::new(),
            lines: 0,
            read: 0,
            stopped: false,
            any_line_truncated: false,
            binary: false,
        }
    }

    #[cfg(test)]
    fn run(self, file: &mut impl Read) -> io::Result<Self> {
        self.scan(file, None)
    }

    fn scan(mut self, file: &mut impl Read, mut prefix: Option<&mut Vec<u8>>) -> io::Result<Self> {
        let mut buf = vec![0; 64 << 10];
        loop {
            let n = read_some(file, &mut buf)?;
            if n == 0 {
                break;
            }
            let chunk = &buf[..n];
            if let Some(bytes) = &mut prefix {
                let room = crate::prompt::HASH_BYTES.saturating_sub(bytes.len());
                bytes.extend_from_slice(&chunk[..room.min(n)]);
            }
            if self.read < BINARY_PROBE {
                let probe = usize::try_from(BINARY_PROBE - self.read)
                    .unwrap_or(n)
                    .min(n);
                if chunk[..probe].contains(&0) {
                    self.binary = true;
                    return Ok(self);
                }
            }
            self.read += n as u64;
            let mut rest = chunk;
            while let Some(at) = rest.iter().position(|&b| b == b'\n') {
                self.take(&rest[..at]);
                self.finish_line();
                rest = &rest[at + 1..];
            }
            self.take(rest);
            if self.read > SCAN_BYTES {
                self.stopped = true;
                return Ok(self);
            }
        }
        if self.line_len > 0 {
            self.finish_line();
        }
        Ok(self)
    }

    fn take(&mut self, bytes: &[u8]) {
        let room = LINE_KEEP.saturating_sub(self.line.len()).min(bytes.len());
        self.line.extend_from_slice(&bytes[..room]);
        self.line_len += bytes.len();
    }

    fn finish_line(&mut self) {
        self.count += 1;
        let n = self.count;
        let line = std::mem::take(&mut self.line);
        self.line_len = 0;
        // Once a line does not fit, later lines cannot join the window.
        if n.checked_sub(self.offset) != Some(self.lines) || self.lines >= self.limit {
            return;
        }
        let start = self.out.len();
        if self.lines > 0 {
            self.out.push('\n');
        }
        let (text, truncated) = text(&line);
        let _ = write!(self.out, "{n:>6}\t{text}");
        if self.out.len() + 1 > OUTPUT_BYTES {
            self.out.truncate(start);
            return;
        }
        self.lines += 1;
        self.any_line_truncated |= truncated;
    }

    fn coverage(&self) -> Option<std::ops::Range<u64>> {
        if self.stopped || self.any_line_truncated {
            return None;
        }
        let start = if self.read == 0 { 0 } else { self.offset - 1 };
        Some(start..start + self.lines)
    }

    fn render(self, shown: &str) -> Result<String, String> {
        if self.read == 0 {
            return Ok("[empty file]".to_owned());
        }
        if self.lines == 0 && self.stopped {
            let (n, limit) = (self.offset, self.limit);
            return Err(format!(
                "offset {n} is past the first 64 MiB of {shown}; read further with shell, for example tail -n +{n} {shown} | head -n {limit}"
            ));
        }
        if self.lines == 0 {
            return Err(format!(
                "offset {} is past the end of the file ({} lines)",
                self.offset, self.count
            ));
        }
        let first = self.offset;
        let last = first + self.lines - 1;
        let mut text = self.out;
        if last < self.count || self.stopped {
            let total = if self.stopped {
                "?".to_owned()
            } else {
                self.count.to_string()
            };
            let _ = write!(
                text,
                "\n[PARTIAL: lines {first}-{last} of {total}. Read more with offset={}.]",
                last + 1
            );
        }
        Ok(text)
    }
}

/// A line as returned: decoded lossily, one trailing `\r` removed, cut to
/// `LINE_CHARS` characters.
fn text(line: &[u8]) -> (String, bool) {
    let line = line.strip_suffix(b"\r").unwrap_or(line);
    let decoded = String::from_utf8_lossy(line).replace('\0', "\u{fffd}");
    match decoded.char_indices().nth(LINE_CHARS) {
        Some((cut, _)) => (format!("{} [line truncated]", &decoded[..cut]), true),
        None => (decoded, false),
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::os::unix::fs::PermissionsExt;

    use super::*;

    fn read(dir: &Path, path: &str, offset: u64, limit: u64) -> Result<String, String> {
        let args = ReadArgs {
            path: path.into(),
            offset,
            limit,
        };
        run(&args, dir, &mut Ledger::default(), 1).map(|outcome| outcome.text)
    }

    fn numbered(lines: std::ops::RangeInclusive<u64>) -> String {
        lines
            .map(|n| format!("{n:>6}\tline {n}"))
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn file_of_lines(dir: &Path, name: &str, count: u64) {
        let text = (1..=count)
            .map(|n| format!("line {n}\n"))
            .collect::<Vec<_>>()
            .concat();
        fs::write(dir.join(name), text).expect("write");
    }

    #[test]
    fn skill_reads_need_every_line_of_one_version() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("SKILL.md");
        let mut ledger = Ledger::default();
        let mut read = |offset, limit| {
            let args = ReadArgs {
                path: "SKILL.md".into(),
                offset,
                limit,
            };
            run(&args, dir.path(), &mut ledger, 1).expect("read").skill
        };
        fs::write(&path, "x".repeat(3000)).expect("long line");
        assert!(read(1, 1).is_none());
        fs::write(&path, "one\ntwo").expect("two lines");
        assert!(read(1, 1).is_none());
        let updated = "changed\ntwo";
        fs::write(&path, updated).expect("new version");
        assert!(read(2, 1).is_none());
        let (name, fingerprint, _) = read(1, 1).expect("complete read");
        assert_eq!(name, path.canonicalize().expect("path"));
        assert_eq!(
            fingerprint,
            crate::prompt::fingerprint(updated.as_bytes(), updated.len() as u64)
        );
        assert!(read(1, 1).is_none());
        assert!(read(1, 2).is_some());
    }

    #[test]
    fn windows_number_lines_and_point_at_the_next_offset() {
        let dir = tempfile::tempdir().expect("temp dir");
        file_of_lines(dir.path(), "a.txt", 5);
        assert_eq!(read(dir.path(), "a.txt", 1, 2000), Ok(numbered(1..=5)));
        assert_eq!(
            read(dir.path(), "a.txt", 2, 2),
            Ok(format!(
                "{}\n[PARTIAL: lines 2-3 of 5. Read more with offset=4.]",
                numbered(2..=3)
            ))
        );
        assert_eq!(read(dir.path(), "a.txt", 4, 2), Ok(numbered(4..=5)));
        assert_eq!(
            read(dir.path(), "a.txt", 6, 1),
            Err("offset 6 is past the end of the file (5 lines)".into())
        );
    }

    #[test]
    fn crlf_endings_and_a_last_line_without_newline_are_read() {
        let dir = tempfile::tempdir().expect("temp dir");
        fs::write(dir.path().join("a.txt"), "one\r\ntwo\r\r\nthree").expect("write");
        assert_eq!(
            read(dir.path(), "a.txt", 1, 10),
            Ok("     1\tone\n     2\ttwo\r\n     3\tthree".into())
        );
    }

    #[test]
    fn the_output_stops_at_50_kib_of_whole_lines() {
        let dir = tempfile::tempdir().expect("temp dir");
        let line = "x".repeat(1000);
        let text = format!("{line}\n").repeat(100);
        fs::write(dir.path().join("big.txt"), text).expect("write");
        let out = read(dir.path(), "big.txt", 1, 2000).expect("read");
        let body: Vec<&str> = out.lines().collect();
        let kept = body.len() - 1;
        assert!((kept * 1008) <= OUTPUT_BYTES && (kept + 1) * 1008 > OUTPUT_BYTES);
        assert_eq!(
            body[kept],
            format!(
                "[PARTIAL: lines 1-{kept} of 100. Read more with offset={}.]",
                kept + 1
            )
        );
    }

    #[test]
    fn long_lines_are_cut_at_2000_characters() {
        let dir = tempfile::tempdir().expect("temp dir");
        let long = "é".repeat(2500);
        fs::write(dir.path().join("a.txt"), format!("{long}\nshort\n")).expect("write");
        let out = read(dir.path(), "a.txt", 1, 1).expect("read");
        assert_eq!(
            out,
            format!(
                "     1\t{} [line truncated]\n[PARTIAL: lines 1-1 of 2. Read more with offset=2.]",
                "é".repeat(2000)
            )
        );
        let exact = "a".repeat(2000);
        fs::write(dir.path().join("b.txt"), format!("{exact}\r\n")).expect("write");
        assert_eq!(
            read(dir.path(), "b.txt", 1, 1),
            Ok(format!("     1\t{exact}"))
        );
    }

    #[test]
    fn a_scan_stops_after_64_mib_whatever_the_window() {
        let endless = || io::repeat(b'x').take(2 * SCAN_BYTES);
        let scan = Scan::new(2, 10).run(&mut endless()).expect("scan");
        assert!(scan.read > SCAN_BYTES && scan.read <= SCAN_BYTES + (64 << 10));
        assert_eq!(
            scan.render("big.log"),
            Err("offset 2 is past the first 64 MiB of big.log; read further with shell, for example tail -n +2 big.log | head -n 10".into())
        );
        let mut started = (&b"first\n"[..]).chain(endless());
        let scan = Scan::new(1, 10).run(&mut started).expect("scan");
        assert_eq!(scan.coverage(), None);
        assert_eq!(
            scan.render("big.log"),
            Ok("     1\tfirst\n[PARTIAL: lines 1-1 of ?. Read more with offset=2.]".into())
        );
    }

    #[test]
    fn a_change_between_scan_and_close_discards_the_entire_window() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("a");
        fs::write(&path, "one\ntwo").expect("file");
        let mut file = open_nonblocking(&path).expect("open");
        let opening = file.metadata().expect("opening stamp");
        let scan = Scan::new(1, 2).run(&mut file).expect("scan");
        fs::write(&path, "changed\ntwo").expect("change in place");
        let closing = file.metadata().expect("closing stamp");
        let mut ledger = Ledger::default();
        ledger.record_read(&opening, &closing, scan.coverage(), scan.count);
        assert!(ledger.check("a", &closing).is_err());
        assert!(!ledger.full(&closing));
        ledger.record_read(&closing, &closing, Some(1..2), 2);
        assert_eq!(ledger.check("a", &closing), Ok(()));
        assert!(!ledger.full(&closing));
    }

    #[test]
    fn only_truncated_lines_in_the_returned_window_disqualify_coverage() {
        let text = format!("short\n{}\nlast", "x".repeat(3000));
        for (start, limit, expected) in [(1, 1, Some(0..1)), (1, 3, None), (3, 1, Some(2..3))] {
            let scan = Scan::new(start, limit)
                .run(&mut text.as_bytes())
                .expect("scan");
            assert_eq!(scan.coverage(), expected);
        }
    }

    #[test]
    fn nul_at_the_first_byte_after_the_binary_check_is_text() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("sample");
        let mut data = b"abc\n".repeat(2048);
        data.extend_from_slice(b"\0last");
        fs::write(&path, &data).expect("file");
        assert_eq!(
            read(dir.path(), "sample", 2049, 1).expect("text"),
            "  2049\t\u{fffd}last"
        );
        data[8191] = 0;
        fs::write(path, data).expect("file");
        assert!(
            read(dir.path(), "sample", 2049, 1)
                .expect_err("binary")
                .contains("looks binary")
        );
    }

    #[test]
    fn empty_binary_and_invalid_utf8_files() {
        let dir = tempfile::tempdir().expect("temp dir");
        fs::write(dir.path().join("empty"), "").expect("write");
        assert_eq!(read(dir.path(), "empty", 9, 1), Ok("[empty file]".into()));
        let mut binary = vec![b'a'; 100];
        binary[50] = 0;
        fs::write(dir.path().join("bin"), &binary).expect("write");
        assert_eq!(
            read(dir.path(), "bin", 1, 1),
            Err("bin looks binary (100 bytes); inspect it with shell, for example hexdump -C bin | head".into())
        );
        let mut late = vec![b'a'; 9000];
        late[8500] = 0;
        fs::write(dir.path().join("late"), &late).expect("write");
        assert!(read(dir.path(), "late", 1, 1).is_ok());
        fs::write(dir.path().join("latin1"), b"caf\xe9\n").expect("write");
        assert_eq!(
            read(dir.path(), "latin1", 1, 1),
            Ok("     1\tcaf\u{fffd}".into())
        );
    }

    #[test]
    fn missing_files_directories_and_unreadable_paths_have_their_own_texts() {
        let dir = tempfile::tempdir().expect("temp dir");
        assert_eq!(
            read(dir.path(), "nope.txt", 1, 1),
            Err("file not found: nope.txt".into())
        );
        fs::create_dir(dir.path().join("sub")).expect("mkdir");
        assert_eq!(
            read(dir.path(), "sub", 1, 1),
            Err("sub is a directory; list it with shell ls".into())
        );
        let locked = dir.path().join("locked");
        fs::write(&locked, "secret").expect("write");
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).expect("chmod");
        if fs::read(&locked).is_err() {
            assert_eq!(
                read(dir.path(), "locked", 1, 1),
                Err("permission denied: locked".into())
            );
        }
    }

    #[test]
    fn a_fifo_is_refused_without_blocking() {
        let dir = tempfile::tempdir().expect("temp dir");
        let fifo = dir.path().join("fifo");
        nix::unistd::mkfifo(&fifo, nix::sys::stat::Mode::S_IRWXU).expect("mkfifo");
        assert_eq!(
            read(dir.path(), "fifo", 1, 1),
            Err("fifo is not a regular file; use shell".into())
        );
    }

    #[test]
    fn a_read_records_the_file_in_the_ledger() {
        let dir = tempfile::tempdir().expect("temp dir");
        file_of_lines(dir.path(), "a.txt", 3);
        let mut ledger = Ledger::default();
        let args = ReadArgs {
            path: "a.txt".into(),
            offset: 1,
            limit: 1,
        };
        run(&args, dir.path(), &mut ledger, 1).expect("read");
        let meta = fs::metadata(dir.path().join("a.txt")).expect("stat");
        assert_eq!(ledger.check("a.txt", &meta), Ok(()));
        let past = ReadArgs { offset: 9, ..args };
        let mut fresh = Ledger::default();
        assert!(run(&past, dir.path(), &mut fresh, 2).is_err());
        assert!(fresh.check("a.txt", &meta).is_err());
    }
}
