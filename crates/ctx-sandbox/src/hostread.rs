//! Guarded host-side opens inside sandbox-writable mounts. A process in
//! the sandbox can replace any entry there with a symlink to a host path,
//! which a plain open would follow, or with a fifo, which would hold the
//! open up until a writer comes.

use std::fs::File;
use std::io;
use std::os::fd::AsFd;
use std::path::Path;

use nix::errno::Errno;
use nix::fcntl::{OFlag, OpenHow, ResolveFlag, openat2};

/// Why a file inside a sandbox-writable mount was not opened.
#[derive(Debug, thiserror::Error)]
pub enum OpenError {
    /// What sits at the path is nothing the host may read. Trying again
    /// does not help unless the sandbox replaces it.
    #[error("{0}")]
    Refused(&'static str),
    #[error(transparent)]
    Io(#[from] io::Error),
}

/// Opens the regular file `rel` for reading, strictly beneath the
/// directory `root`. `root` itself is trusted. `openat2` with
/// `RESOLVE_BENEATH` and `RESOLVE_NO_SYMLINKS` refuses a symlink at every
/// component below it, `O_NONBLOCK` keeps a fifo from holding up the open,
/// and the check on the opened descriptor leaves only regular files, whose
/// reads never block.
///
/// # Errors
///
/// Returns [`OpenError::Refused`] for a symlink, a path that leaves
/// `root`, and anything but a regular file, and [`OpenError::Io`] for any
/// other failure, a missing file included.
pub fn open_beneath(root: &Path, rel: &Path) -> Result<File, OpenError> {
    let dir = File::open(root)?;
    let how = OpenHow::new()
        .flags(OFlag::O_RDONLY | OFlag::O_NOFOLLOW | OFlag::O_NONBLOCK | OFlag::O_CLOEXEC)
        .resolve(ResolveFlag::RESOLVE_BENEATH | ResolveFlag::RESOLVE_NO_SYMLINKS);
    let fd = openat2(dir.as_fd(), rel, how).map_err(|errno| match errno {
        Errno::ELOOP => OpenError::Refused("symlink in path"),
        // Under RESOLVE_BENEATH, EXDEV is any resolution that would
        // leave the root: an absolute or `..` path, or a mount crossed.
        Errno::EXDEV => OpenError::Refused("path escapes its root"),
        // A socket, or a device without a driver.
        Errno::ENXIO | Errno::ENODEV => OpenError::Refused("not a regular file"),
        // EAGAIN among them: openat2 detected a rename race during
        // RESOLVE_BENEATH resolution and asks for a retry.
        errno => OpenError::Io(errno.into()),
    })?;
    let file = File::from(fd);
    if !file.metadata()?.file_type().is_file() {
        return Err(OpenError::Refused("not a regular file"));
    }
    Ok(file)
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "tests fail loudly")]

    use std::assert_matches;
    use std::io::Read as _;
    use std::os::unix::fs::symlink;

    use super::*;

    #[test]
    fn a_regular_file_beneath_the_root_opens() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("sub")).unwrap();
        std::fs::write(dir.path().join("sub/file"), "content").unwrap();
        let mut read = String::new();
        open_beneath(dir.path(), Path::new("sub/file"))
            .unwrap()
            .read_to_string(&mut read)
            .unwrap();
        assert_eq!(read, "content");
    }

    #[test]
    fn links_special_files_and_paths_out_of_the_root_are_refused() {
        let dir = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let secret = outside.path().join("secret");
        std::fs::write(&secret, "secret").unwrap();
        let root = dir.path();
        symlink(&secret, root.join("link")).unwrap();
        symlink(outside.path(), root.join("tree")).unwrap();
        nix::unistd::mkfifo(&root.join("fifo"), nix::sys::stat::Mode::S_IRWXU).unwrap();
        let _socket = std::os::unix::net::UnixListener::bind(root.join("socket")).unwrap();
        let up = Path::new("..")
            .join(outside.path().file_name().unwrap())
            .join("secret");
        for path in [
            Path::new("link"),
            Path::new("tree/secret"),
            Path::new("fifo"),
            Path::new("socket"),
            Path::new("."),
            &up,
            &secret,
        ] {
            assert_matches!(
                open_beneath(root, path),
                Err(OpenError::Refused(_)),
                "{}",
                path.display()
            );
        }
    }

    #[test]
    fn a_missing_file_is_an_io_error() {
        let dir = tempfile::tempdir().unwrap();
        assert_matches!(
            open_beneath(dir.path(), Path::new("missing")),
            Err(OpenError::Io(e)) if e.kind() == io::ErrorKind::NotFound
        );
    }
}
