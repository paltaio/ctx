//! The session context item: the machine the agent works on and the
//! instruction files that apply to its working directory. It is built
//! once, when the session is created.

use std::collections::HashSet;
use std::ffi::OsStr;
use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

use nix::fcntl::OFlag;
use nix::sys::utsname::uname;
use nix::unistd::{User, geteuid};

use crate::log;
use crate::provider::cut;

/// Commands the item says are present or missing, in this order.
const COMMANDS: [&str; 8] = [
    "bash", "git", "python3", "curl", "wget", "timeout", "diff", "patch",
];
/// The instruction files' content takes at most this many bytes.
const INSTRUCTIONS_BYTES: usize = 32 << 10;
const INSTRUCTIONS_FILE: &str = "AGENTS.md";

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
}

/// An instruction file as it goes into the item.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Instructions {
    /// The path as walked.
    source: PathBuf,
    content: String,
}

/// The context item's text for a session working in `cwd`, created on
/// `date` (`YYYY-MM-DD`, UTC). `config_dir` holds the global instruction
/// file.
pub(crate) fn context_item(cwd: &Path, config_dir: &Path, date: &str) -> String {
    let environment = Environment::probe(cwd, date);
    let files = read_instructions(&instruction_paths(cwd, config_dir));
    render(&environment, &files)
}

impl Environment {
    /// This process's view: `uname`, the effective user and a lookup of
    /// each command in `PATH`.
    fn probe(cwd: &Path, date: &str) -> Self {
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
        "<environment>\nworking_directory: {}\nos: {}\nhostname: {}\nuser: {}\nshell: /bin/sh\ndate: {} (UTC, session start)\ncommands_found: {}\ncommands_missing: {}\n</environment>",
        environment.cwd.display(),
        environment.os,
        environment.hostname,
        environment.user,
        environment.date,
        list(&environment.found),
        list(&environment.missing),
    );
    for file in files {
        let _ = write!(
            text,
            "\n<instructions source=\"{}\">\n{}",
            file.source.display(),
            file.content
        );
        if !file.content.ends_with('\n') {
            text.push('\n');
        }
        text.push_str("</instructions>");
    }
    text
}

/// The global instruction file, then one per directory from the root down
/// to `cwd`. The root is the nearest ancestor of `cwd`, `cwd` included,
/// that holds an entry named `.git`; without one it is `cwd`.
fn instruction_paths(cwd: &Path, config_dir: &Path) -> Vec<PathBuf> {
    let root = cwd
        .ancestors()
        .find(|dir| fs::symlink_metadata(dir.join(".git")).is_ok())
        .unwrap_or(cwd);
    let mut walk: Vec<&Path> = cwd
        .ancestors()
        .take_while(|dir| *dir != root)
        .chain([root])
        .collect();
    walk.reverse();
    std::iter::once(config_dir)
        .chain(walk)
        .map(|dir| dir.join(INSTRUCTIONS_FILE))
        .collect()
}

/// The files of `paths` that exist, are regular, not empty and not
/// already taken, until the content budget runs out: the file that
/// passes it is cut there and the files after it are dropped.
fn read_instructions(paths: &[PathBuf]) -> Vec<Instructions> {
    let mut taken = HashSet::new();
    let mut files = Vec::new();
    let mut left = INSTRUCTIONS_BYTES;
    for path in paths {
        let file = match OpenOptions::new()
            .read(true)
            .custom_flags(OFlag::O_NONBLOCK.bits())
            .open(path)
        {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => {
                log::warn(format_args!("cannot read {}: {e}", path.display()));
                continue;
            }
        };
        let meta = match file.metadata() {
            Ok(meta) => meta,
            Err(e) => {
                log::warn(format_args!("cannot read {}: {e}", path.display()));
                continue;
            }
        };
        if !meta.is_file() || !taken.insert((meta.dev(), meta.ino())) {
            continue;
        }
        // One UTF-8 character past the budget: a file over it reads as over.
        let bytes = match read_up_to(file, left + 4) {
            Ok(bytes) => bytes,
            Err(e) => {
                log::warn(format_args!("cannot read {}: {e}", path.display()));
                continue;
            }
        };
        if bytes.is_empty() {
            continue;
        }
        let mut content = String::from_utf8_lossy(&bytes).into_owned();
        let truncated = content.len() > left;
        if truncated {
            content.truncate(cut(&content, left).len());
            content.push_str("\n[truncated]");
        } else {
            left -= content.len();
        }
        files.push(Instructions {
            source: path.clone(),
            content,
        });
        if truncated {
            break;
        }
    }
    files
}

/// At most `limit` bytes of `file`; a read that would block ends the data.
fn read_up_to(file: File, limit: usize) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    match file.take(limit as u64).read_to_end(&mut bytes) {
        Err(e) if e.kind() != io::ErrorKind::WouldBlock => Err(e),
        _ => Ok(bytes),
    }
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::symlink;

    use super::*;

    fn environment(found: Vec<&'static str>, missing: Vec<&'static str>) -> Environment {
        Environment {
            cwd: "/root/src/app".into(),
            os: "Linux 6.1.0 x86_64".into(),
            hostname: "host".into(),
            user: "root (uid 0)".into(),
            date: "2026-10-20".into(),
            found,
            missing,
        }
    }

    #[test]
    fn the_environment_block_lists_commands_in_order() {
        let text = render(
            &environment(
                vec!["git"],
                vec![
                    "bash", "python3", "curl", "wget", "timeout", "diff", "patch",
                ],
            ),
            &[],
        );
        assert_eq!(
            text,
            "<environment>\nworking_directory: /root/src/app\nos: Linux 6.1.0 x86_64\nhostname: host\nuser: root (uid 0)\nshell: /bin/sh\ndate: 2026-10-20 (UTC, session start)\ncommands_found: git\ncommands_missing: bash python3 curl wget timeout diff patch\n</environment>"
        );
        let none = render(&environment(COMMANDS.to_vec(), Vec::new()), &[]);
        assert!(none.contains("\ncommands_missing: none\n"), "{none}");
    }

    #[test]
    fn instruction_files_follow_the_environment() {
        let files = [
            Instructions {
                source: "/etc/ctx-agent/AGENTS.md".into(),
                content: "global\n".into(),
            },
            Instructions {
                source: "/root/src/app/AGENTS.md".into(),
                content: "local".into(),
            },
        ];
        let text = render(&environment(Vec::new(), Vec::new()), &files);
        assert!(text.ends_with(
            "</environment>\n<instructions source=\"/etc/ctx-agent/AGENTS.md\">\nglobal\n</instructions>\n<instructions source=\"/root/src/app/AGENTS.md\">\nlocal\n</instructions>"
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
            instruction_paths(&cwd, &config),
            [
                config.join("AGENTS.md"),
                top.join("repo/AGENTS.md"),
                top.join("repo/sub/AGENTS.md"),
                cwd.join("AGENTS.md"),
            ]
        );
        fs::create_dir(cwd.join(".git")).expect("git dir");
        assert_eq!(
            instruction_paths(&cwd, &config),
            [config.join("AGENTS.md"), cwd.join("AGENTS.md")]
        );
    }

    #[test]
    fn without_a_git_root_only_cwd_is_read() {
        let tmp = tempfile::tempdir().expect("temp dir");
        let cwd = tmp.path().join("a/b");
        fs::create_dir_all(&cwd).expect("mkdir");
        let config = tmp.path().join("config");
        let paths = instruction_paths(&cwd, &config);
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
        let files = read_instructions(&paths);
        assert_eq!(
            files,
            [
                Instructions {
                    source: dir.join("a.md"),
                    content: "first".into()
                },
                Instructions {
                    source: dir.join("b.md"),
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
        let files = read_instructions(&paths);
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
        let cut = read_instructions(&[dir.join("a.md")]);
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
        let files = read_instructions(&paths);
        assert_eq!(files.len(), 2);
        assert_eq!(files[0].content.len(), INSTRUCTIONS_BYTES);
        assert_eq!(files[1].content, "\n[truncated]");
        let text = render(&environment(Vec::new(), Vec::new()), &files[1..]);
        assert!(
            text.ends_with(&format!(
                "</environment>\n<instructions source=\"{}\">\n\n[truncated]\n</instructions>",
                dir.join("b.md").display()
            )),
            "{text}"
        );
    }

    #[test]
    fn a_built_item_names_the_machine() {
        let tmp = tempfile::tempdir().expect("temp dir");
        let text = context_item(tmp.path(), &tmp.path().join("config"), "2026-10-21");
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
        assert_eq!(lines[9], "</environment>");
    }
}
