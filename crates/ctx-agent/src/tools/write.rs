//! The write tool: creates a file or replaces a whole file.

use std::fs;
use std::io;
use std::path::Path;

use super::args::WriteArgs;
use super::file::{Ledger, MAX_FILE_BYTES, Target, dangling, resolve, store};

pub(super) fn run(args: &WriteArgs, cwd: &Path, ledger: &mut Ledger) -> Result<String, String> {
    let shown = args.path.as_str();
    let size = args.content.len();
    if size as u64 > MAX_FILE_BYTES {
        return Err(format!("content is {size} bytes; the limit is 4 MiB"));
    }
    let path = resolve(cwd, shown);
    let target = match fs::metadata(&path) {
        Ok(meta) if meta.is_dir() => return Err(format!("{shown} is a directory")),
        Ok(meta) if !meta.is_file() => {
            return Err(format!("{shown} is not a regular file; use shell"));
        }
        Ok(meta) => {
            ledger.check_write(shown, &meta)?;
            Target::Existing { path, meta }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            if dangling(&path) {
                return Err(format!("{shown} is a symlink to a missing file"));
            }
            Target::New { path }
        }
        Err(e) => return Err(format!("cannot write {shown}: {e}")),
    };
    let meta = store(shown, &target, args.content.as_bytes())?;
    ledger.record(&meta, true);
    let how = match target {
        Target::Existing { .. } => "replaced",
        Target::New { .. } => "new file",
    };
    Ok(format!("Wrote {size} bytes to {shown} ({how})"))
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::symlink;

    use super::*;
    use crate::tools::args::ReadArgs;
    use crate::tools::read;

    fn write(dir: &Path, ledger: &mut Ledger, path: &str, content: &str) -> Result<String, String> {
        let args = WriteArgs {
            path: path.into(),
            content: content.into(),
        };
        run(&args, dir, ledger)
    }

    fn read_into(dir: &Path, ledger: &mut Ledger, path: &str) {
        let args = ReadArgs {
            path: path.into(),
            offset: 1,
            limit: 1,
        };
        read::run(&args, dir, ledger, 1).expect("read");
    }

    #[test]
    fn a_new_file_needs_no_read_and_a_replace_does() {
        let dir = tempfile::tempdir().expect("temp dir");
        let mut ledger = Ledger::default();
        assert_eq!(
            write(dir.path(), &mut ledger, "sub/a.txt", "hello\n"),
            Ok("Wrote 6 bytes to sub/a.txt (new file)".into())
        );
        assert_eq!(
            write(dir.path(), &mut ledger, "sub/a.txt", "again"),
            Ok("Wrote 5 bytes to sub/a.txt (replaced)".into())
        );
        let mut fresh = Ledger::default();
        assert_eq!(
            write(dir.path(), &mut fresh, "sub/a.txt", "x"),
            Err("sub/a.txt has not been read in this session. Read it before editing.".into())
        );
        read_into(dir.path(), &mut fresh, "sub/a.txt");
        fs::write(dir.path().join("sub/a.txt"), "changed elsewhere").expect("write");
        assert_eq!(
            write(dir.path(), &mut fresh, "sub/a.txt", "x"),
            Err(
                "sub/a.txt changed on disk since it was last read. Read it again before editing."
                    .into()
            )
        );
    }

    #[test]
    fn replacement_requires_every_line_in_full() {
        let dir = tempfile::tempdir().expect("temp dir");
        let mut ledger = Ledger::default();
        let path = dir.path().join("a");
        for content in ["one\ntwo".to_owned(), "x".repeat(3000)] {
            fs::write(&path, &content).expect("file");
            read_into(dir.path(), &mut ledger, "a");
            assert_eq!(
                write(dir.path(), &mut ledger, "a", "new"),
                Err("a was only partially read in this session. Read the full file before replacing it with write.".into())
            );
            assert_eq!(fs::read_to_string(&path).expect("unchanged"), content);
        }
        fs::write(&path, "").expect("empty file");
        read_into(dir.path(), &mut ledger, "a");
        write(dir.path(), &mut ledger, "a", "new").expect("replace empty file");
    }

    #[test]
    fn refusals_name_the_path_as_given() {
        let dir = tempfile::tempdir().expect("temp dir");
        let mut ledger = Ledger::default();
        let big = "x".repeat(4 * 1024 * 1024 + 1);
        assert_eq!(
            write(dir.path(), &mut ledger, "a", &big),
            Err("content is 4194305 bytes; the limit is 4 MiB".into())
        );
        fs::create_dir(dir.path().join("d")).expect("mkdir");
        assert_eq!(
            write(dir.path(), &mut ledger, "d", "x"),
            Err("d is a directory".into())
        );
        symlink(dir.path().join("gone"), dir.path().join("link")).expect("symlink");
        assert_eq!(
            write(dir.path(), &mut ledger, "link", "x"),
            Err("link is a symlink to a missing file".into())
        );
        let fifo = dir.path().join("fifo");
        nix::unistd::mkfifo(&fifo, nix::sys::stat::Mode::S_IRWXU).expect("mkfifo");
        assert_eq!(
            write(dir.path(), &mut ledger, "fifo", "x"),
            Err("fifo is not a regular file; use shell".into())
        );
    }

    #[test]
    fn the_ledger_follows_the_new_inode_so_edits_go_on() {
        let dir = tempfile::tempdir().expect("temp dir");
        let mut ledger = Ledger::default();
        write(dir.path(), &mut ledger, "a.txt", "one").expect("created");
        write(dir.path(), &mut ledger, "a.txt", "two").expect("replaced");
        write(dir.path(), &mut ledger, "a.txt", "three").expect("replaced again");
        assert_eq!(
            fs::read_to_string(dir.path().join("a.txt")).expect("read"),
            "three"
        );
    }
}
