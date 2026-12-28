//! The initial session context and subsequent instruction and listener updates.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashSet};
use std::ffi::OsStr;
use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::{self, Read};
use std::net::SocketAddr;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use nix::fcntl::OFlag;
use nix::sys::utsname::uname;
use nix::unistd::{User, geteuid};

use crate::log;
use crate::provider::cut;
use crate::store::{Fingerprint, Instruction, ListenerState, Source, Told, Visibility};

/// Commands the item says are present or missing, in this order.
const COMMANDS: [&str; 10] = [
    "bash", "git", "python3", "curl", "wget", "timeout", "diff", "patch", "rg", "jq",
];
/// The instruction files' content takes at most this many bytes.
const INSTRUCTIONS_BYTES: usize = 32 << 10;
const INSTRUCTIONS_FILE: &str = "AGENTS.md";

const READ_BUDGET: Duration = Duration::from_millis(500);
type Job = Box<dyn FnOnce() + Send>;

struct Reader {
    jobs: mpsc::SyncSender<Job>,
    ready: mpsc::Receiver<()>,
    pending: Option<PathBuf>,
    _thread: std::thread::JoinHandle<()>,
}

impl Reader {
    fn start() -> io::Result<Self> {
        let (jobs, receiver) = mpsc::sync_channel::<Job>(1);
        let (idle, ready) = mpsc::sync_channel(1);
        let thread = crate::spawn("instructions", 256 << 10, move || {
            while let Ok(job) = receiver.recv() {
                job();
                if idle.send(()).is_err() {
                    break;
                }
            }
        })?;
        Ok(Self {
            jobs,
            ready,
            pending: None,
            _thread: thread,
        })
    }
}

const READERS: usize = 2;

// A blocked syscall owns one slot until it returns. Never submit the
// same path to the other slot, even on a later turn.
fn bounded<T: Send + 'static>(
    start: Instant,
    path: &Path,
    read: impl FnOnce(PathBuf) -> T + Send + 'static,
) -> Option<T> {
    thread_local! {
        static POOL: RefCell<Vec<Reader>> = const { RefCell::new(Vec::new()) };
    }
    let remaining = || READ_BUDGET.saturating_sub(start.elapsed());
    if remaining().is_zero() {
        return None;
    }
    POOL.with_borrow_mut(|pool| {
        for reader in pool.iter_mut() {
            if reader.pending.is_some() && reader.ready.try_recv().is_ok() {
                reader.pending = None;
            }
            if reader.pending.as_deref() == Some(path) {
                return None;
            }
        }
        let reader = if let Some(reader) = pool.iter_mut().find(|r| r.pending.is_none()) {
            reader
        } else if pool.len() < READERS {
            match Reader::start() {
                Ok(reader) => {
                    pool.push(reader);
                    pool.last_mut()?
                }
                Err(e) => {
                    log::warn(format_args!("cannot start instruction reader: {e}"));
                    return None;
                }
            }
        } else {
            return None;
        };
        let (reply, result) = mpsc::sync_channel(1);
        let target = path.to_owned();
        let job = Box::new(move || {
            let _ = reply.send(read(target));
        });
        reader.jobs.try_send(job).ok()?;
        reader.pending = Some(path.to_owned());
        let budget = remaining().min(READ_BUDGET / 2);
        if let Ok(value) = result.recv_timeout(budget) {
            // The reader sends readiness immediately after the reply.
            if reader.ready.recv_timeout(remaining()).is_ok() {
                reader.pending = None;
            }
            return Some(value);
        }
        log::warn(format_args!(
            "instruction read timed out at {}",
            path.display()
        ));
        None
    })
}

/// What the item says about the machine.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Environment {
    cwd: PathBuf,
    os: String,
    hostname: String,
    user: String,
    date: String,
    found: Vec<&'static str>,
    missing: Vec<&'static str>,
    busybox: bool,
    listener: Option<SocketAddr>,
}

/// An instruction file as it goes into the item.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Instructions {
    source: PathBuf,
    origin: &'static str,
    content: String,
}

/// The context item's text for a session working in `cwd`, created on
/// `date` (`YYYY-MM-DD`, UTC). `config_dir` holds the global instruction
/// file.
pub fn context_item(
    cwd: &Path,
    config_dir: &Path,
    date: &str,
    listener: Option<SocketAddr>,
) -> (String, Told) {
    let environment = Environment::detect(cwd, date, listener);
    let start = Instant::now();
    let (paths, _) = discover(start, cwd, config_dir);
    let (files, told) = read_instructions(start, &paths, paths.first().map(PathBuf::as_path));
    (render(&environment, &files), told)
}

impl Environment {
    /// This process's view: `uname`, the effective user and a lookup of
    /// each command in `PATH`.
    fn detect(cwd: &Path, date: &str, listener: Option<SocketAddr>) -> Self {
        let text = |s: &OsStr| s.to_string_lossy().into_owned();
        let (os, hostname) = uname().map_or_else(
            |_| (String::new(), String::new()),
            |names| {
                (
                    format!(
                        "{} {} {}",
                        text(names.sysname()),
                        text(names.release()),
                        text(names.machine())
                    ),
                    text(names.nodename()),
                )
            },
        );
        let path = std::env::var_os("PATH").unwrap_or_default();
        let dirs: Vec<PathBuf> = std::env::split_paths(&path).collect();
        let (found, missing) = COMMANDS
            .into_iter()
            .partition(|name| dirs.iter().any(|dir| executable(&dir.join(name))));
        Self {
            busybox: busybox(&dirs, Path::new("/bin/sh")),
            listener,
            cwd: cwd.to_owned(),
            os,
            hostname,
            user: user(),
            date: date.to_owned(),
            found,
            missing,
        }
    }
}

/// A regular file with an execute bit.
fn executable(path: &Path) -> bool {
    fs::metadata(path).is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
}

/// `<name> (uid <n>)` for the effective uid, or `uid <n>` when the
/// password database has no name for it.
fn user() -> String {
    let uid = geteuid();
    match User::from_uid(uid) {
        Ok(Some(user)) => format!("{} (uid {uid})", user.name),
        _ => format!("uid {uid}"),
    }
}

fn list(names: &[&str]) -> String {
    if names.is_empty() {
        "none".to_owned()
    } else {
        names.join(" ")
    }
}

fn render(environment: &Environment, files: &[Instructions]) -> String {
    let mut text = format!(
        "<environment>\nworking_directory: {}\nos: {}\nhostname: {}\nuser: {}\nshell: /bin/sh\ndate: {} (UTC, session start)\ncommands_found: {}\ncommands_missing: {}\n",
        environment.cwd.display(),
        environment.os,
        environment.hostname,
        environment.user,
        environment.date,
        list(&environment.found),
        list(&environment.missing),
    );
    if environment.busybox {
        text.push_str("busybox available\n");
    }
    if environment.listener.is_some() {
        let _ = writeln!(text, "{}", listener_hint(environment.listener.into()));
    }
    text.push_str("</environment>");
    for file in files {
        let _ = write!(
            text,
            "\n<instructions source=\"{}\" origin=\"{}\">\n{}",
            attribute(&file.source),
            file.origin,
            file.content
        );
        if !file.content.ends_with('\n') {
            text.push('\n');
        }
        text.push_str("</instructions>");
    }
    text
}

fn discover(start: Instant, cwd: &Path, config_dir: &Path) -> (Vec<PathBuf>, bool) {
    let config = config_dir.to_owned();
    bounded(start, cwd, move |dir| instruction_paths(&dir, &config))
        .unwrap_or_else(|| (vec![config_dir.join(INSTRUCTIONS_FILE)], false))
}

/// The global instruction file, then one per directory from the root down
/// to `cwd`. The root is the nearest ancestor of `cwd`, `cwd` included,
/// that holds an entry named `.git`; without one it is `cwd`.
fn instruction_paths(cwd: &Path, config_dir: &Path) -> (Vec<PathBuf>, bool) {
    let mut root = cwd;
    for dir in cwd.ancestors() {
        match fs::symlink_metadata(dir.join(".git")) {
            Ok(_) => {
                root = dir;
                break;
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => {
                log::warn(format_args!(
                    "cannot check repository root at {}: {e}",
                    dir.display()
                ));
                return (vec![config_dir.join(INSTRUCTIONS_FILE)], false);
            }
        }
    }
    let mut walk: Vec<&Path> = cwd
        .ancestors()
        .take_while(|dir| *dir != root)
        .chain([root])
        .collect();
    walk.reverse();
    let paths = std::iter::once(config_dir)
        .chain(walk)
        .map(|dir| dir.join(INSTRUCTIONS_FILE))
        .collect();
    (paths, true)
}

pub(crate) const HASH_BYTES: usize = 1 << 20;

pub(crate) fn fingerprint(bytes: &[u8], len: u64) -> Fingerprint {
    let digest = ring::digest::digest(&ring::digest::SHA256, &bytes[..bytes.len().min(HASH_BYTES)]);
    let mut sha256 = String::with_capacity(64);
    for byte in digest.as_ref() {
        let _ = write!(sha256, "{byte:02x}");
    }
    Fingerprint {
        sha256,
        file_len: len,
    }
}

fn quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

pub(crate) fn listener_hint(listener: ListenerState) -> String {
    let ListenerState::Active(addr) = listener else {
        return "The listener is disabled. The send command is unavailable.".into();
    };
    let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("ctx-agent"));
    let exe = exe.to_string_lossy();
    let bin = quote(exe.trim_end_matches(" (deleted)"));
    format!(
        "Listener {addr}. Send a message to this session with\n{bin} send -- \"$CTX_AGENT_SESSION\" '<text>'\n\
         This uses CTX_AGENT_LISTEN and CTX_AGENT_CONFIG from the session shell. Outside it, put --config '<cfg>' and --listen '<addr>' after send and before --."
    )
}

fn busybox(dirs: &[PathBuf], shell: &Path) -> bool {
    dirs.iter().any(|dir| executable(&dir.join("busybox")))
        || shell
            .canonicalize()
            .is_ok_and(|p| p.file_name() == Some(OsStr::new("busybox")))
}

struct ReadFile {
    path: PathBuf,
    key: (u64, u64),
    content: String,
    fingerprint: Fingerprint,
}

fn read_file(path: &Path) -> io::Result<ReadFile> {
    use std::sync::atomic::{AtomicBool, Ordering};
    static GATE: AtomicBool = AtomicBool::new(false);
    let path = path.canonicalize()?;
    if path.to_str().is_none() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "non-UTF-8 path"));
    }
    let file = OpenOptions::new()
        .read(true)
        .custom_flags((OFlag::O_NONBLOCK | OFlag::O_NOFOLLOW).bits())
        .open(&path)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "not a regular file",
        ));
    }
    if !GATE.swap(true, Ordering::Relaxed) {
        let _ = crate::tools::test_pause("CTX_AGENT_TEST_INSTRUCTION_READ");
    }
    let mut bytes = Vec::new();
    (&file).take(HASH_BYTES as u64).read_to_end(&mut bytes)?;
    let closing = file.metadata()?;
    if meta.len().min(HASH_BYTES as u64) != bytes.len() as u64
        || meta.len() != closing.len()
        || meta.modified()? != closing.modified()?
    {
        return Err(io::Error::other("file changed while reading"));
    }
    let fingerprint = fingerprint(&bytes, meta.len());
    let content = String::from_utf8_lossy(&bytes[..bytes.len().min(INSTRUCTIONS_BYTES + 4)])
        .replace('\0', "\u{fffd}");
    Ok(ReadFile {
        path,
        key: (meta.dev(), meta.ino()),
        content,
        fingerprint,
    })
}

fn source(path: &Path, global: bool) -> Source {
    if global {
        Source::Global
    } else {
        Source::Workspace(path.components().count())
    }
}

fn label(source: Source) -> &'static str {
    if source == Source::Global {
        "global"
    } else {
        "workspace"
    }
}

fn attribute(path: &Path) -> String {
    path.to_string_lossy()
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn read_instructions(
    start: Instant,
    paths: &[PathBuf],
    global: Option<&Path>,
) -> (Vec<Instructions>, Told) {
    let mut taken = HashSet::new();
    let mut files = Vec::new();
    let mut told = Told::default();
    let mut left = INSTRUCTIONS_BYTES;
    for path in paths {
        let file = match bounded(start, path, |path| read_file(&path)) {
            Some(Ok(file)) => file,
            Some(Err(e)) if e.kind() != io::ErrorKind::NotFound => {
                log::warn(format_args!("cannot read {}: {e}", path.display()));
                continue;
            }
            _ => continue,
        };
        if file.content.is_empty() || !taken.insert(file.key) {
            continue;
        }
        let mut content = file.content;
        let truncated = content.len() > left;
        if truncated {
            content.truncate(cut(&content, left).len());
        }
        let source = source(path, Some(path.as_path()) == global);
        if !truncated || files.is_empty() {
            told.admit(
                &file.path,
                Instruction::new(source, Visibility::Present(file.fingerprint)),
            );
        }
        left -= content.len();
        if truncated {
            content.push_str("\n[truncated]");
        }
        files.push(Instructions {
            source: path.clone(),
            origin: label(source),
            content,
        });
        if truncated {
            break;
        }
    }
    (files, told)
}

fn removed(path: &Path) -> io::Result<bool> {
    let mut target = path.to_owned();
    let mut links = HashSet::new();
    while let Ok(link) = fs::read_link(&target) {
        if !links.insert(target.clone()) {
            return Ok(false);
        }
        target.pop();
        target.push(link);
    }
    let Some(parent) = target.parent() else {
        return Ok(false);
    };
    let entries = match fs::read_dir(parent) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        result => result?,
    };
    for entry in entries {
        if Some(entry?.file_name().as_os_str()) == target.file_name() {
            return Ok(false);
        }
    }
    Ok(true)
}

fn block(path: &Path, source: Source, content: Option<&str>) -> String {
    let name = attribute(path);
    let origin = label(source);
    let Some(content) = content else {
        return format!("<removed_instructions source=\"{name}\" origin=\"{origin}\"/>");
    };
    let open = format!("<instructions source=\"{name}\" origin=\"{origin}\">\n");
    let close = "\n</instructions>";
    if open.len() + content.len() + close.len() <= INSTRUCTIONS_BYTES {
        return format!("{open}{content}{close}");
    }
    let marker = format!(
        "\n[truncated: {} exceeds 32 KiB instruction budget]",
        path.display()
    );
    let room = INSTRUCTIONS_BYTES.saturating_sub(open.len() + marker.len() + close.len());
    format!("{open}{}{marker}{close}", cut(content, room))
}

fn confirmed_missing(path: &Path, error: &io::Error) -> bool {
    if error.kind() == io::ErrorKind::NotFound {
        match removed(path) {
            Ok(missing) => return missing,
            Err(e) => log::warn(format_args!(
                "cannot confirm removal of {}: {e}",
                path.display()
            )),
        }
    } else {
        log::warn(format_args!("cannot read {}: {error}", path.display()));
    }
    false
}

enum Lookup {
    Present(ReadFile),
    Missing,
    Unknown,
}

fn lookup(start: Instant, path: &Path) -> Lookup {
    bounded(start, path, |path| match read_file(&path) {
        Ok(file) => Lookup::Present(file),
        Err(e) if confirmed_missing(&path, &e) => Lookup::Missing,
        Err(_) => Lookup::Unknown,
    })
    .unwrap_or(Lookup::Unknown)
}

pub(crate) fn instruction_delta(
    cwd: &Path,
    config_dir: &Path,
    represented: &Told,
) -> (String, Told) {
    let start = Instant::now();
    let (paths, walked) = discover(start, cwd, config_dir);
    let mut unknown = BTreeSet::new();
    let mut targets = HashSet::new();
    let mut candidates = Vec::new();
    for (index, path) in paths.into_iter().enumerate() {
        let origin = source(&path, index == 0);
        match lookup(start, &path) {
            Lookup::Present(file) => {
                if targets.insert(file.path.clone()) {
                    candidates.push((file.path.clone(), origin, file));
                }
            }
            Lookup::Missing => {}
            Lookup::Unknown => {
                unknown.insert(origin);
            }
        }
    }

    let mut delta = Delta {
        next: represented.clone(),
        ..Delta::default()
    };
    for (path, prior) in &represented.0 {
        if targets.contains(path)
            || unknown.contains(&prior.source)
            || (!walked && matches!(prior.source, Source::Workspace(_)))
        {
            continue;
        }
        if let Some(id) = prior.last_read() {
            let origin = Source::Skill(id);
            match lookup(start, path) {
                Lookup::Present(file) => candidates.push((path.clone(), origin, file)),
                Lookup::Missing => delta.push(path, origin, None),
                Lookup::Unknown => {}
            }
        } else {
            delta.push(path, prior.source, None);
        }
    }

    let mut keys = HashSet::new();
    for (path, origin, file) in candidates {
        let prior = represented.0.get(&path);
        if (!keys.insert(file.key) || file.content.is_empty()) && prior.is_none() {
            continue;
        }
        if prior.is_some_and(|old| {
            old.source == origin
                && matches!(&old.state, Visibility::Present(fp) if *fp == file.fingerprint)
        }) {
            continue;
        }
        delta.push(&path, origin, Some(file));
    }
    (delta.text, delta.told)
}

#[derive(Default)]
struct Delta {
    text: String,
    told: Told,
    next: Told,
}

impl Delta {
    fn push(&mut self, path: &Path, source: Source, file: Option<ReadFile>) {
        let rendered = block(path, source, file.as_ref().map(|f| f.content.as_str()));
        if self.text.len() + usize::from(!self.text.is_empty()) + rendered.len()
            > INSTRUCTIONS_BYTES
        {
            return;
        }
        let state = file.map_or(Visibility::Removed, |f| Visibility::Present(f.fingerprint));
        let read = self.next.0.get(path).and_then(Instruction::last_read);
        let instruction = Instruction::new(source, state).with_read(read);
        self.told.0.insert(path.to_owned(), instruction.clone());
        if !self.told.fits() {
            self.told.0.remove(path);
            return;
        }
        if instruction.state == Visibility::Removed {
            self.next.0.remove(path);
        } else if !self.next.admit(path, instruction) {
            self.told.0.remove(path);
            return;
        }
        if !self.text.is_empty() {
            self.text.push('\n');
        }
        self.text.push_str(&rendered);
    }
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::symlink;

    use super::*;

    fn environment(found: Vec<&'static str>, missing: Vec<&'static str>) -> Environment {
        Environment {
            busybox: false,
            listener: None,
            cwd: "workspace".into(),
            os: "Linux 6.1.0 x86_64".into(),
            hostname: "host".into(),
            user: "root (uid 0)".into(),
            date: "2026-10-20".into(),
            found,
            missing,
        }
    }

    #[test]
    fn busybox_and_shell_quoting() {
        let tmp = tempfile::tempdir().expect("temp dir");
        let binary = tmp.path().join("busybox");
        let shell = tmp.path().join("sh");
        assert!(!busybox(&[], &shell));
        fs::write(&binary, "").expect("binary");
        fs::set_permissions(&binary, fs::Permissions::from_mode(0o755)).expect("chmod");
        assert!(busybox(&[tmp.path().to_owned()], &shell));
        symlink(&binary, &shell).expect("sh");
        assert!(busybox(&[], &shell));
        let mut env = environment(Vec::new(), COMMANDS.to_vec());
        env.busybox = true;
        let text = render(&env, &[]);
        assert!(text.contains("busybox"));
        assert!(!text.contains("CTX_AGENT_LISTEN"));
        assert_eq!(quote("a b'c"), r"'a b'\''c'");
    }

    #[test]
    fn a_file_beyond_the_initial_budget_is_still_due() {
        let tmp = tempfile::tempdir().expect("temp dir");
        let cwd = tmp.path().join("repo");
        fs::create_dir(&cwd).expect("repo");
        let global = tmp.path().join(INSTRUCTIONS_FILE);
        let local = cwd.join(INSTRUCTIONS_FILE);
        fs::write(&global, "g".repeat(INSTRUCTIONS_BYTES)).expect("global");
        fs::write(&local, "workspace policy").expect("local");
        let (text, initial) = context_item(&cwd, tmp.path(), "2026-01-01", None);
        assert!(!text.contains("workspace policy"));
        assert_eq!(initial.0.len(), 1);
        assert!(initial.0.contains_key(&global));
        let (text, changes) = instruction_delta(&cwd, tmp.path(), &initial);
        assert!(text.contains("workspace policy"));
        assert!(changes.0.contains_key(&local));
    }

    #[test]
    fn a_partly_delivered_workspace_file_is_due_in_full() {
        let tmp = tempfile::tempdir().expect("temp dir");
        let cwd = tmp.path().join("sub");
        fs::create_dir(&cwd).expect("cwd");
        let local = cwd.join(INSTRUCTIONS_FILE);
        let content = "w".repeat(100);
        fs::write(
            tmp.path().join(INSTRUCTIONS_FILE),
            "g".repeat(INSTRUCTIONS_BYTES - 10),
        )
        .expect("global");
        fs::write(&local, &content).expect("workspace");
        let (text, initial) = context_item(&cwd, tmp.path(), "", None);
        assert!(text.contains("wwwwwwwwww\n[truncated]"));
        assert!(!initial.0.contains_key(&local));
        let (text, changes) = instruction_delta(&cwd, tmp.path(), &initial);
        assert_eq!(text, block(&local, Source::Workspace(1), Some(&content)));
        assert!(changes.0.contains_key(&local));
    }

    #[test]
    fn workspace_links_use_the_walked_path_for_display_and_depth() {
        let tmp = tempfile::tempdir().expect("temp dir");
        let cwd = tmp.path().join("sub");
        fs::create_dir(&cwd).expect("cwd");
        let local = cwd.join(INSTRUCTIONS_FILE);
        let target = tmp.path().join("policy");
        fs::write(&target, "workspace policy").expect("policy");
        symlink(&target, &local).expect("link");
        let (text, initial) = context_item(&cwd, tmp.path(), "", None);
        assert!(text.contains(&block(
            &local,
            Source::Workspace(1),
            Some("workspace policy")
        )));
        assert_eq!(
            initial.0[&target].source,
            Source::Workspace(local.components().count())
        );
        assert!(instruction_delta(&cwd, tmp.path(), &initial).0.is_empty());
    }

    #[test]
    fn a_workspace_link_loop_does_not_hide_an_unrelated_removal() {
        let tmp = tempfile::tempdir().expect("temp dir");
        let cwd = tmp.path().join("sub");
        fs::create_dir(&cwd).expect("cwd");
        fs::create_dir(tmp.path().join(".git")).expect("git");
        let config = tmp.path().join("config");
        let root = tmp.path().join(INSTRUCTIONS_FILE);
        let local = cwd.join(INSTRUCTIONS_FILE);
        fs::write(&root, "root").expect("root");
        fs::write(&local, "local").expect("local");
        let (_, initial) = context_item(&cwd, &config, "", None);
        fs::remove_file(&root).expect("remove");
        fs::remove_file(&local).expect("unlink");
        symlink(&local, &local).expect("loop");
        let (text, _) = instruction_delta(&cwd, &config, &initial);
        assert_eq!(text, block(&root, Source::Workspace(1), None));
    }

    #[test]
    fn a_missing_skill_directory_defers_removal_until_it_returns() {
        let tmp = tempfile::tempdir().expect("temp dir");
        let dir = tmp.path().join("skill");
        let path = dir.join("SKILL.md");
        let mut told = Told::default();
        told.admit(
            &path,
            Instruction::new(Source::Skill(2), Visibility::Rotated),
        );
        assert!(
            instruction_delta(tmp.path(), tmp.path(), &told)
                .0
                .is_empty()
        );
        fs::create_dir(&dir).expect("restore");
        assert_eq!(
            instruction_delta(tmp.path(), tmp.path(), &told).0,
            block(&path, Source::Skill(2), None)
        );
    }

    #[test]
    fn a_tracked_skill_follows_a_replacement_symlink() {
        let tmp = tempfile::tempdir().expect("temp dir");
        let path = tmp.path().join("SKILL.md");
        let target = tmp.path().join("policy");
        fs::write(&path, "first").expect("skill");
        let mut told = Told::default();
        told.admit(
            &path,
            Instruction::new(
                Source::Skill(2),
                Visibility::Present(fingerprint(b"first", 5)),
            ),
        );
        fs::remove_file(&path).expect("unlink");
        fs::write(&target, "replacement").expect("target");
        symlink(&target, &path).expect("link");
        let (text, changes) = instruction_delta(tmp.path(), tmp.path(), &told);
        assert!(text.contains("replacement"));
        told.apply(&changes);
        assert!(
            instruction_delta(tmp.path(), tmp.path(), &told)
                .0
                .is_empty()
        );
        fs::write(&target, "second edit").expect("edit");
        assert!(
            instruction_delta(tmp.path(), tmp.path(), &told)
                .0
                .contains("second edit")
        );
    }

    #[test]
    fn discovery_tracks_retargets_removals_and_new_git_roots() {
        let tmp = tempfile::tempdir().expect("temp dir");
        let root = tmp.path();
        let config = root.join("config");
        let cwd = root.join("sub");
        fs::create_dir(&config).expect("config");
        fs::create_dir(&cwd).expect("cwd");
        fs::create_dir(root.join(".git")).expect("git");
        let global = config.join(INSTRUCTIONS_FILE);
        let workspace = root.join(INSTRUCTIONS_FILE);
        let a = root.join("a");
        let b = root.join("b");
        fs::write(&a, "first").expect("first");
        fs::write(&b, "second").expect("second");
        fs::write(&workspace, "project").expect("workspace");
        symlink(&a, &global).expect("link");
        let (_, mut told) = context_item(&cwd, &config, "", None);
        fs::remove_file(&global).expect("unlink");
        symlink(&b, &global).expect("retarget");
        let (text, changes) = instruction_delta(&cwd, &config, &told);
        assert!(text.contains(&block(&a, Source::Global, None)));
        assert!(text.contains(&block(&b, Source::Global, Some("second"))));
        told.apply(&changes);
        fs::remove_file(&global).expect("unlink");
        fs::create_dir(cwd.join(".git")).expect("nested git");
        let (text, changes) = instruction_delta(&cwd, &config, &told);
        assert!(text.contains(&block(&b, Source::Global, None)));
        assert!(text.contains(&block(&workspace, Source::Workspace(1), None)));
        told.apply(&changes);
        assert!(told.0.is_empty());
    }

    #[test]
    fn a_broken_link_reports_a_confirmed_deletion_but_retries_a_loop() {
        let tmp = tempfile::tempdir().expect("temp dir");
        let cwd = tmp.path().join("sub");
        fs::create_dir(&cwd).expect("cwd");
        let global = tmp.path().join(INSTRUCTIONS_FILE);
        let target = tmp.path().join("policy");
        fs::write(&target, "first").expect("policy");
        symlink("policy", &global).expect("link");
        let (_, mut told) = context_item(&cwd, tmp.path(), "", None);
        fs::remove_file(&target).expect("delete");
        symlink(&global, &target).expect("loop");
        assert!(instruction_delta(&cwd, tmp.path(), &told).0.is_empty());
        fs::remove_file(&target).expect("unlink");
        let (text, changes) = instruction_delta(&cwd, tmp.path(), &told);
        assert_eq!(text, block(&target, Source::Global, None));
        told.apply(&changes);
        fs::write(&target, "second").expect("restore");
        assert_eq!(
            instruction_delta(&cwd, tmp.path(), &told).0,
            block(&target, Source::Global, Some("second"))
        );
    }

    #[test]
    fn empty_files_and_hard_links_only_update_previously_delivered_content() {
        let tmp = tempfile::tempdir().expect("temp dir");
        let cwd = tmp.path().join("sub");
        fs::create_dir(&cwd).expect("cwd");
        let global = tmp.path().join(INSTRUCTIONS_FILE);
        let local = cwd.join(INSTRUCTIONS_FILE);
        fs::write(&global, "a").expect("global");
        fs::write(&local, "").expect("empty");
        let (_, mut told) = context_item(&cwd, tmp.path(), "", None);
        let delta = |told: &Told| instruction_delta(&cwd, tmp.path(), told);
        assert!(delta(&told).0.is_empty());
        fs::write(&local, "b").expect("new");
        told.apply(&delta(&told).1);
        fs::remove_file(&local).expect("unlink");
        fs::hard_link(&global, &local).expect("link");
        let (text, changes) = delta(&told);
        assert_eq!(text, block(&local, Source::Workspace(1), Some("a")));
        told.apply(&changes);
        fs::write(&local, "").expect("truncate");
        let (text, changes) = delta(&told);
        assert!(text.contains(&block(&local, Source::Workspace(1), Some(""))));
        told.apply(&changes);
        assert!(delta(&told).0.is_empty());
    }

    #[test]
    fn large_file_fingerprints_use_raw_prefix_and_length() {
        let tmp = tempfile::tempdir().expect("temp dir");
        let path = tmp.path().join(INSTRUCTIONS_FILE);
        let mut bytes = vec![0xff; HASH_BYTES + 1];
        fs::write(&path, &bytes).expect("file");
        let a = read_file(&path).expect("read").fingerprint;
        bytes[HASH_BYTES] = 0;
        fs::write(&path, &bytes).expect("suffix");
        assert_eq!(read_file(&path).expect("read").fingerprint, a);
        bytes.push(0);
        fs::write(&path, &bytes).expect("extend");
        let b = read_file(&path).expect("read").fingerprint;
        assert_eq!(a.sha256, b.sha256);
        assert_ne!(a.file_len, b.file_len);
        bytes[HASH_BYTES - 1] = 0xfe;
        fs::write(&path, &bytes).expect("prefix");
        assert_ne!(read_file(&path).expect("read").fingerprint.sha256, b.sha256);
        let (text, changes) = instruction_delta(tmp.path(), tmp.path(), &Told::default());
        assert!(text.len() <= INSTRUCTIONS_BYTES);
        assert!(text.contains("exceeds 32 KiB instruction budget]"));
        assert!(
            instruction_delta(tmp.path(), tmp.path(), &changes)
                .0
                .is_empty()
        );
    }

    #[test]
    fn the_environment_block_lists_commands_in_order() {
        let text = render(
            &environment(
                vec!["git"],
                vec![
                    "bash", "python3", "curl", "wget", "timeout", "diff", "patch", "rg", "jq",
                ],
            ),
            &[],
        );
        assert_eq!(
            text,
            "<environment>\nworking_directory: workspace\nos: Linux 6.1.0 x86_64\nhostname: host\nuser: root (uid 0)\nshell: /bin/sh\ndate: 2026-10-20 (UTC, session start)\ncommands_found: git\ncommands_missing: bash python3 curl wget timeout diff patch rg jq\n</environment>"
        );
        let none = render(&environment(COMMANDS.to_vec(), Vec::new()), &[]);
        assert!(none.contains("\ncommands_missing: none\n"), "{none}");
    }

    #[test]
    fn instruction_files_follow_the_environment() {
        let files = [
            Instructions {
                source: "config/AGENTS.md".into(),
                origin: "global",
                content: "global\n".into(),
            },
            Instructions {
                source: "workspace/AGENTS.md".into(),
                origin: "workspace",
                content: "local".into(),
            },
        ];
        let text = render(&environment(Vec::new(), Vec::new()), &files);
        assert!(text.ends_with(
            "</environment>\n<instructions source=\"config/AGENTS.md\" origin=\"global\">\nglobal\n</instructions>\n<instructions source=\"workspace/AGENTS.md\" origin=\"workspace\">\nlocal\n</instructions>"
        ), "{text}");
    }

    #[test]
    fn the_walk_runs_from_the_git_root_down_to_cwd() {
        let tmp = tempfile::tempdir().expect("temp dir");
        let top = tmp.path().join("top");
        let cwd = top.join("repo/sub/deep");
        fs::create_dir_all(&cwd).expect("mkdir");
        fs::write(top.join("repo/.git"), "gitdir: elsewhere").expect("git file");
        let config = tmp.path().join("config");
        assert_eq!(
            instruction_paths(&cwd, &config).0,
            [
                config.join("AGENTS.md"),
                top.join("repo/AGENTS.md"),
                top.join("repo/sub/AGENTS.md"),
                cwd.join("AGENTS.md"),
            ]
        );
        fs::create_dir(cwd.join(".git")).expect("git dir");
        assert_eq!(
            instruction_paths(&cwd, &config).0,
            [config.join("AGENTS.md"), cwd.join("AGENTS.md")]
        );
    }

    #[test]
    fn without_a_git_root_only_cwd_is_read() {
        let tmp = tempfile::tempdir().expect("temp dir");
        let cwd = tmp.path().join("a/b");
        fs::create_dir_all(&cwd).expect("mkdir");
        let config = tmp.path().join("config");
        let (paths, _) = instruction_paths(&cwd, &config);
        if tmp.path().ancestors().all(|d| !d.join(".git").exists()) {
            assert_eq!(paths, [config.join("AGENTS.md"), cwd.join("AGENTS.md")]);
        }
    }

    #[test]
    fn missing_empty_irregular_and_repeated_files_are_skipped() {
        let tmp = tempfile::tempdir().expect("temp dir");
        let dir = tmp.path();
        fs::write(dir.join("a.md"), "first").expect("write");
        fs::write(dir.join("empty.md"), "").expect("write");
        symlink(dir.join("a.md"), dir.join("again.md")).expect("symlink");
        nix::unistd::mkfifo(&dir.join("fifo.md"), nix::sys::stat::Mode::S_IRWXU).expect("mkfifo");
        fs::create_dir(dir.join("dir.md")).expect("mkdir");
        fs::write(dir.join("b.md"), b"caf\xe9").expect("write");
        let paths: Vec<PathBuf> = [
            "missing.md",
            "a.md",
            "empty.md",
            "again.md",
            "fifo.md",
            "dir.md",
            "b.md",
        ]
        .iter()
        .map(|name| dir.join(name))
        .collect();
        let (files, _) = read_instructions(Instant::now(), &paths, None);
        assert_eq!(
            files,
            [
                Instructions {
                    source: dir.join("a.md"),
                    origin: "workspace",
                    content: "first".into()
                },
                Instructions {
                    source: dir.join("b.md"),
                    origin: "workspace",
                    content: "caf\u{fffd}".into()
                },
            ]
        );
    }

    #[test]
    fn the_file_past_32_kib_is_cut_and_later_files_dropped() {
        let tmp = tempfile::tempdir().expect("temp dir");
        let dir = tmp.path();
        fs::write(dir.join("a.md"), "a".repeat(30_000)).expect("write");
        fs::write(dir.join("b.md"), "é".repeat(2_000)).expect("write");
        fs::write(dir.join("c.md"), "c").expect("write");
        let paths: Vec<PathBuf> = ["a.md", "b.md", "c.md"]
            .iter()
            .map(|name| dir.join(name))
            .collect();
        let (files, _) = read_instructions(Instant::now(), &paths, None);
        assert_eq!(files.len(), 2);
        let left = INSTRUCTIONS_BYTES - 30_000;
        assert_eq!(
            files[1].content,
            format!("{}\n[truncated]", "é".repeat(left / 2))
        );
    }

    #[test]
    fn the_budget_counts_decoded_bytes_and_a_file_past_it_keeps_its_block() {
        let tmp = tempfile::tempdir().expect("temp dir");
        let dir = tmp.path();
        fs::write(dir.join("a.md"), vec![0xff; 11_000]).expect("write");
        let (cut, _) = read_instructions(Instant::now(), &[dir.join("a.md")], None);
        assert_eq!(
            cut[0].content,
            format!("{}\n[truncated]", "\u{fffd}".repeat(INSTRUCTIONS_BYTES / 3))
        );
        fs::write(dir.join("full.md"), "f".repeat(INSTRUCTIONS_BYTES)).expect("write");
        fs::write(dir.join("b.md"), "b").expect("write");
        fs::write(dir.join("c.md"), "c").expect("write");
        let paths: Vec<PathBuf> = ["full.md", "b.md", "c.md"]
            .iter()
            .map(|name| dir.join(name))
            .collect();
        let (files, _) = read_instructions(Instant::now(), &paths, None);
        assert_eq!(files.len(), 2);
        assert_eq!(files[0].content.len(), INSTRUCTIONS_BYTES);
        assert_eq!(files[1].content, "\n[truncated]");
        let text = render(&environment(Vec::new(), Vec::new()), &files[1..]);
        assert!(
            text.ends_with(&format!(
                "</environment>\n<instructions source=\"{}\" origin=\"workspace\">\n\n[truncated]\n</instructions>",
                dir.join("b.md").display()
            )),
            "{text}"
        );
    }

    #[test]
    fn a_built_item_names_the_machine() {
        let tmp = tempfile::tempdir().expect("temp dir");
        let (text, _) = context_item(tmp.path(), &tmp.path().join("config"), "2026-10-21", None);
        let names = uname().expect("uname");
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "<environment>");
        assert_eq!(
            lines[1],
            format!("working_directory: {}", tmp.path().display())
        );
        assert_eq!(
            lines[3],
            format!("hostname: {}", names.nodename().to_string_lossy())
        );
        let uid = geteuid();
        assert!(
            lines[4] == format!("user: uid {uid}") || lines[4].ends_with(&format!(" (uid {uid})")),
            "{}",
            lines[4]
        );
        assert_eq!(lines[5], "shell: /bin/sh");
        assert_eq!(lines[6], "date: 2026-10-21 (UTC, session start)");
        assert!(lines[7].starts_with("commands_found: "));
        assert!(lines[8].starts_with("commands_missing: "));
        assert_eq!(lines.last(), Some(&"</environment>"));
    }
}
