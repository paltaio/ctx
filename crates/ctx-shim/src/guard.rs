//! The experimental command guard: the shim run as `rm` from the guard
//! directory a guarded exec puts first on `PATH`.
//!
//! The guard judges the argv after the shell expanded it. An invocation
//! with any operand in the protected set is refused whole: one
//! `ctx guard: refused rm of <operand>: <rule>` line per protected
//! operand on stderr, exit 1, and the real `rm` never runs. Anything
//! else execs `/usr/bin/rm` with the original argv.
//!
//! The protected set is `/`, every single-component absolute path, the
//! home directory (`$HOME` and the account's own), and `/ctx` with its
//! direct children. Each operand is resolved against the working
//! directory with `.` and `..` folded lexically and trailing slashes
//! dropped. Its physical target is judged too: the parent directory
//! with symlinks resolved, plus the final name, or the whole path
//! resolved when a trailing slash makes `rm` follow a final symlink. A
//! relative operand under a working directory that cannot be resolved
//! is refused.
//!
//! A refusal is reported to the harness as one `guard` request, best
//! effort: a failed report changes nothing about the verdict.

use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::Duration;

use serde_json::json;

use crate::helper::harness_target;

/// The real `rm` every allowed invocation execs.
const REAL_RM: &str = "/usr/bin/rm";

/// How long the refusal report may take, per socket operation.
const REPORT_TIMEOUT: Duration = Duration::from_secs(2);

pub(crate) fn run(argv0: &OsStr, args: &[OsString]) -> ExitCode {
    let env = Env {
        cwd: std::env::current_dir().ok(),
        homes: homes(),
    };
    let refusals = judge(args, &env);
    if refusals.is_empty() {
        let err = Command::new(REAL_RM).arg0(argv0).args(args).exec();
        eprintln!("ctx guard: cannot run {REAL_RM}: {err}");
        return ExitCode::from(126);
    }
    for refusal in &refusals {
        eprintln!("ctx guard: {refusal}");
    }
    if let Some(reason) = reason(&refusals) {
        report(&command_line(argv0, args), &reason);
    }
    ExitCode::FAILURE
}

/// What an operand is resolved against.
#[derive(Debug)]
struct Env {
    /// The working directory; `None` when it cannot be resolved.
    cwd: Option<PathBuf>,
    /// The home directories, as absolute folded paths.
    homes: Vec<PathBuf>,
}

/// One refusal line per protected or unresolvable operand, in argv
/// order; empty when the invocation may run.
fn judge(args: &[OsString], env: &Env) -> Vec<String> {
    operands(args)
        .filter_map(|operand| {
            judge_operand(operand, env).map(|why| {
                format!(
                    "refused rm of {}: {why}",
                    Path::new(operand).to_string_lossy()
                )
            })
        })
        .collect()
}

/// The operands of an `rm` argv: every argument but options, which are
/// arguments starting with `-` other than `-` itself, up to a `--`; all
/// arguments after it. rm takes no separate option arguments, and GNU
/// option parsing accepts options after operands.
fn operands(args: &[OsString]) -> impl Iterator<Item = &OsStr> {
    let mut options = true;
    args.iter().filter_map(move |arg| {
        let bytes = arg.as_bytes();
        if options && bytes == b"--" {
            options = false;
            return None;
        }
        if options && bytes.len() > 1 && bytes[0] == b'-' {
            return None;
        }
        Some(arg.as_os_str())
    })
}

/// Why the operand is refused, or `None` when it may be removed.
fn judge_operand(operand: &OsStr, env: &Env) -> Option<String> {
    let absolute = if Path::new(operand).is_absolute() {
        operand.to_owned()
    } else {
        let Some(cwd) = &env.cwd else {
            return Some("the working directory cannot be resolved".to_owned());
        };
        let mut joined = cwd.as_os_str().to_owned();
        joined.push("/");
        joined.push(operand);
        joined
    };
    if let Some(rule) = protected(&fold(Path::new(&absolute)), &env.homes) {
        return Some(rule.to_owned());
    }
    let physical = physical(&absolute)?;
    let rule = protected(&physical, &env.homes)?;
    Some(format!("it resolves to {}, {rule}", physical.display()))
}

/// The path with `.` and `..` folded lexically, rooted at `/`.
fn fold(path: &Path) -> PathBuf {
    let mut out = PathBuf::from("/");
    for component in path.components() {
        match component {
            Component::Normal(name) => out.push(name),
            Component::ParentDir => {
                out.pop();
            }
            Component::RootDir | Component::CurDir | Component::Prefix(_) => {}
        }
    }
    out
}

/// The protected-set rule a folded absolute path matches, if any.
fn protected(path: &Path, homes: &[PathBuf]) -> Option<&'static str> {
    let names: Vec<&OsStr> = path
        .components()
        .filter_map(|component| match component {
            Component::Normal(name) => Some(name),
            _ => None,
        })
        .collect();
    match names.as_slice() {
        [] => Some("the root directory"),
        [_] => Some("a top-level directory"),
        _ if homes.iter().any(|home| home == path) => Some("the home directory"),
        [first, _] if *first == "ctx" => Some("a ctx mount"),
        _ => None,
    }
}

/// What `rm` would actually remove for the absolute operand: the parent
/// directory with symlinks resolved joined with the final name, or the
/// fully resolved path when a trailing slash makes `rm` follow a final
/// symlink. `None` when the parent does not resolve, in which case
/// `rm` cannot remove anything there either, and for operands the
/// lexical judgment already covers (`/`, a final `..`).
fn physical(operand: &OsStr) -> Option<PathBuf> {
    let bytes = operand.as_bytes();
    let end = bytes.iter().rposition(|&b| b != b'/')? + 1;
    let trimmed = Path::new(OsStr::from_bytes(&bytes[..end]));
    if end < bytes.len()
        && let Ok(target) = fs::canonicalize(trimmed)
    {
        return Some(target);
    }
    let name = trimmed.file_name()?;
    let parent = trimmed.parent()?;
    Some(fs::canonicalize(parent).ok()?.join(name))
}

/// The home directories: `$HOME` when absolute, and the account's own
/// from the passwd database.
fn homes() -> Vec<PathBuf> {
    let mut homes = Vec::new();
    if let Some(home) = std::env::var_os("HOME").map(PathBuf::from)
        && home.is_absolute()
    {
        homes.push(fold(&home));
    }
    if let Ok(Some(user)) = nix::unistd::User::from_uid(nix::unistd::getuid())
        && user.dir.is_absolute()
    {
        homes.push(fold(&user.dir));
    }
    homes
}

/// The refused argv joined with spaces.
fn command_line(argv0: &OsStr, args: &[OsString]) -> String {
    std::iter::once(argv0)
        .chain(args.iter().map(OsString::as_os_str))
        .map(|arg| arg.to_string_lossy())
        .collect::<Vec<_>>()
        .join(" ")
}

/// The report's reason: the first refusal, with a count of the rest.
fn reason(refusals: &[String]) -> Option<String> {
    let (first, rest) = refusals.split_first()?;
    Some(if rest.is_empty() {
        first.clone()
    } else {
        format!("{first}; {} more operands refused", rest.len())
    })
}

/// Sends the `guard` request and waits briefly for its response line.
/// Every failure is ignored.
fn report(command: &str, reason: &str) {
    let Some((token, socket)) = harness_target() else {
        return;
    };
    let Ok(mut stream) = UnixStream::connect(socket) else {
        return;
    };
    let _ = stream.set_write_timeout(Some(REPORT_TIMEOUT));
    let _ = stream.set_read_timeout(Some(REPORT_TIMEOUT));
    let mut line = json!({
        "op": "guard",
        "token": token,
        "args": { "command": command, "reason": reason },
    })
    .to_string();
    line.push('\n');
    if stream.write_all(line.as_bytes()).is_err() {
        return;
    }
    let _ = BufReader::new(stream).read_line(&mut String::new());
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests unwrap on failure")]
mod tests {
    use super::*;

    use std::os::unix::fs::symlink;

    fn argv(args: &[&str]) -> Vec<OsString> {
        args.iter().map(OsString::from).collect()
    }

    fn env_at(cwd: &str) -> Env {
        Env {
            cwd: Some(PathBuf::from(cwd)),
            homes: vec![PathBuf::from("/home/agent")],
        }
    }

    fn refused(args: &[&str], env: &Env) -> Vec<String> {
        judge(&argv(args), env)
    }

    #[test]
    fn each_protected_form_is_refused() {
        let env = env_at("/workspace/scratch");
        for (operand, rule) in [
            ("/", "the root directory"),
            ("//", "the root directory"),
            ("/usr", "a top-level directory"),
            ("/tmp/", "a top-level directory"),
            ("/workspace", "a top-level directory"),
            ("/home/agent", "the home directory"),
            ("/home/agent/", "the home directory"),
            ("/ctx", "a top-level directory"),
            ("/ctx/sock", "a ctx mount"),
            ("/ctx/profile/", "a ctx mount"),
        ] {
            assert_eq!(
                refused(&["-rf", operand], &env),
                [format!("refused rm of {operand}: {rule}")],
                "{operand}"
            );
        }
    }

    #[test]
    fn scratch_paths_are_allowed() {
        let env = env_at("/workspace");
        for args in [
            &["-rf", "/workspace/build"][..],
            &["-rf", "scratch", "./out/", "a/b/c"],
            &["/ctx/profile/claude/cache"],
            &["/home/agent/.cache"],
            &["-f", "/tmp/x.log"],
        ] {
            assert!(refused(args, &env).is_empty(), "{args:?}");
        }
    }

    #[test]
    fn relative_operands_resolve_against_the_working_directory() {
        let env = env_at("/workspace");
        assert_eq!(
            refused(&["-rf", "."], &env),
            ["refused rm of .: a top-level directory"]
        );
        assert_eq!(
            refused(&["-rf", ""], &env),
            ["refused rm of : a top-level directory"]
        );
        assert!(refused(&["-rf", "."], &env_at("/workspace/sub")).is_empty());
    }

    #[test]
    fn dot_dot_traversal_into_a_protected_path_is_refused() {
        let env = env_at("/workspace/project");
        assert_eq!(
            refused(&["-rf", "../.."], &env),
            ["refused rm of ../..: the root directory"]
        );
        assert_eq!(
            refused(&["-rf", "/workspace/a/../../usr"], &env),
            ["refused rm of /workspace/a/../../usr: a top-level directory"]
        );
        assert_eq!(
            refused(&["-rf", "../../../../etc/"], &env),
            ["refused rm of ../../../../etc/: a top-level directory"]
        );
        assert!(refused(&["-rf", "../other"], &env).is_empty());
    }

    #[test]
    fn an_empty_variable_glob_refuses_the_whole_invocation() {
        let env = env_at("/workspace");
        let refusals = refused(&["-rf", "/bin", "/etc", "/workspace", "/ctx"], &env);
        assert_eq!(refusals.len(), 4);
        assert_eq!(
            reason(&refusals).unwrap(),
            "refused rm of /bin: a top-level directory; 3 more operands refused"
        );
        let mixed = refused(&["-rf", "/workspace/ok", "/usr"], &env);
        assert_eq!(mixed, ["refused rm of /usr: a top-level directory"]);
    }

    #[test]
    fn a_symlink_to_a_protected_path_is_judged_by_its_target() {
        let dir = tempfile::tempdir().unwrap();
        let root_link = dir.path().join("root");
        symlink("/", &root_link).unwrap();
        let env = Env {
            cwd: Some(dir.path().to_owned()),
            homes: Vec::new(),
        };
        // Without a trailing slash rm removes the link itself.
        assert!(refused(&["-rf", "root"], &env).is_empty());
        assert_eq!(
            refused(&["-rf", "root/"], &env),
            ["refused rm of root/: it resolves to /, the root directory"]
        );
        // A glob through the link names top-level directories.
        assert_eq!(
            refused(&["-rf", "root/usr"], &env),
            ["refused rm of root/usr: it resolves to /usr, a top-level directory"]
        );
        let absolute = root_link.join("etc");
        let absolute = absolute.to_str().unwrap();
        assert_eq!(
            refused(&["-rf", absolute], &env),
            [format!(
                "refused rm of {absolute}: it resolves to /etc, a top-level directory"
            )]
        );
    }

    #[test]
    fn a_missing_parent_is_judged_lexically() {
        let env = env_at("/workspace");
        assert!(refused(&["-f", "/workspace/missing/dir/file"], &env).is_empty());
    }

    #[test]
    fn an_unresolvable_working_directory_refuses_relative_operands() {
        let env = Env {
            cwd: None,
            homes: Vec::new(),
        };
        assert_eq!(
            refused(&["-f", "file"], &env),
            ["refused rm of file: the working directory cannot be resolved"]
        );
        assert!(refused(&["-f", "/workspace/file"], &env).is_empty());
    }

    #[test]
    fn options_are_skipped_in_every_form() {
        let env = env_at("/workspace");
        for args in [&["/", "-rf"][..], &["--interactive=never", "/"]] {
            assert_eq!(
                refused(args, &env),
                ["refused rm of /: the root directory"],
                "{args:?}"
            );
        }
    }

    #[test]
    fn double_dash_ends_options() {
        assert_eq!(
            refused(&["--", "-rf"], &env_at("/")),
            ["refused rm of -rf: a top-level directory"]
        );
    }
}
