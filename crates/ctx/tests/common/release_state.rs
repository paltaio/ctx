//! Loads `fixtures/release-state`, a state directory written by a release
//! binary: one settled session per engine, a fork, a keyed session with a
//! pending retry, the key registry, and each profile with its shadow
//! links. Credentials and account fields hold dummy values, and long
//! engine prompt texts in the native transcripts read `omitted`; the
//! anchors' lengths and digests cover the transcripts as stored here.
//!
//! Left out are the raw turn logs, the engines' native databases, and
//! grok's session files, so a session's `raw` directory is empty here.
//!
//! `layout.json` lists every directory, file mode, and symlink: git keeps
//! neither empty directories nor full modes.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use ctx::store::{FsStore, Store};
use serde::Deserialize;

/// The settled session on each engine, as (sid, engine, pin). The opencode
/// one failed: its provider refused the key.
pub(crate) const ENGINE_SESSIONS: [(&str, &str, &str); 4] = [
    ("s1", "claude", "2.1.286"),
    ("s2", "codex", "0.159.3"),
    ("s3", "opencode", "1.18.34"),
    ("s4", "grok", "1.0.46"),
];

/// A native fork of `s1` with one settled turn of its own.
pub(crate) const FORK: &str = "s5";

/// A claude session on profile `limited`, owned by [`KEY_ID`], with one
/// settled turn and a rate-limit retry pending.
pub(crate) const KEYED: &str = "s6";

/// The registry's one key, bound to profile `tenant`.
pub(crate) const KEY_ID: &str = "k_37b2e9c9a7ca4f3b";

/// The token the registry's digest matches.
pub(crate) const KEY_TOKEN: &str =
    "ctx_0000000000000000000000000000000000000000000000000000000000000000";

/// When [`KEYED`]'s stored retry fires, in unix milliseconds. It is in the
/// past, so a start sweep over the state as stored fires it at once.
pub(crate) const RETRY_DUE_MS: i64 = 1_798_177_901_171;

/// Paths relative to the state directory; modes are octal strings.
#[derive(Deserialize)]
pub(crate) struct Layout {
    pub(crate) dirs: BTreeMap<PathBuf, String>,
    pub(crate) files: BTreeMap<PathBuf, String>,
    pub(crate) links: BTreeMap<PathBuf, PathBuf>,
}

pub(crate) fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/release-state")
}

pub(crate) fn layout() -> Layout {
    serde_json::from_slice(&fs::read(fixture().join("layout.json")).unwrap()).unwrap()
}

/// Writes the fixture into `state_dir`, which must not hold a state yet.
/// Panics when `layout.json` and the stored files disagree.
pub(crate) fn materialize(state_dir: &Path) {
    let source = fixture().join("state");
    let layout = layout();
    let mut stored = BTreeSet::new();
    collect_files(&source, &source, &mut stored);
    let listed: BTreeSet<PathBuf> = layout.files.keys().cloned().collect();
    assert_eq!(stored, listed, "layout.json does not list the stored files");
    for dir in layout.dirs.keys() {
        fs::create_dir_all(state_dir.join(dir)).unwrap();
    }
    for (file, mode) in &layout.files {
        let target = state_dir.join(file);
        fs::copy(source.join(file), &target).unwrap();
        set_mode(&target, mode);
    }
    for (link, target) in &layout.links {
        symlink(target, state_dir.join(link)).unwrap();
    }
    for (dir, mode) in &layout.dirs {
        set_mode(&state_dir.join(dir), mode);
    }
}

/// Moves [`KEYED`]'s retry an hour ahead of now, so a start sweep arms it
/// and the test ends before it fires. Returns the new due time.
pub(crate) fn hold_retry(state_dir: &Path) -> i64 {
    let due = SystemTime::now().duration_since(UNIX_EPOCH).unwrap() + Duration::from_hours(1);
    let due_ms = i64::try_from(due.as_millis()).unwrap();
    let store = FsStore::open(state_dir).unwrap();
    let mut meta = store.read_checkpoint(KEYED).unwrap();
    let agent = meta.agents.get_mut("a1").unwrap();
    agent.retry.as_mut().unwrap().due_ms = due_ms;
    store.write_meta(KEYED, &meta).unwrap();
    due_ms
}

/// Every file under `dir`, as its path below `root`.
fn collect_files(root: &Path, dir: &Path, into: &mut BTreeSet<PathBuf>) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            collect_files(root, &path, into);
        } else {
            into.insert(path.strip_prefix(root).unwrap().to_owned());
        }
    }
}

fn set_mode(path: &Path, mode: &str) {
    let mode = u32::from_str_radix(mode, 8).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
}
