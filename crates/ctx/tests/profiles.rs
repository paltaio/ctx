#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use ctx::engine::antigravity::AntigravityEngine;
use ctx::engine::claude::ClaudeEngine;
use ctx::engine::codex::CodexEngine;
use ctx::engine::grok::GrokEngine;
use ctx::engine::opencode::OpencodeEngine;
use ctx::engine::{Engine, Profile, ShadowEntry, ShadowKind};
use ctx::profiles::{self, ProfileEnv, ProfileError, ProfileKind, ShadowMap};
use ctx::sandbox::{BindMount, MountMode};
use ctx::store::{FsStore, SessionMeta, Store};
use ctx::wire::{SessionCreate, SessionState};
use tempfile::TempDir;

/// The engine-home entries claude redirects into session-owned state.
const CLAUDE_DIRS: &[&str] = &[
    "projects",
    "sessions",
    "session-env",
    "shell-snapshots",
    "statsig",
    "telemetry",
    "logs",
    "file-history",
    "debug",
    "plans",
    "plugins",
    "rm-guard",
];
const CLAUDE_FILES: &[&str] = &["history.jsonl", ".last-cleanup"];

/// The engine-home entries codex redirects into session-owned state.
const CODEX_DIRS: &[&str] = &[
    "sessions",
    "shell_snapshots",
    "skills",
    "log",
    "tmp",
    "thread-writer-locks",
];
const CODEX_FILES: &[&str] = &[
    "config.toml",
    "AGENTS.md",
    "state_5.sqlite",
    "goals_1.sqlite",
    "logs_2.sqlite",
    "memories_1.sqlite",
    "queue_1.sqlite",
    "thread_history_1.sqlite",
    "turn_metadata_1.sqlite",
];

/// The engine-home entries opencode redirects into session-owned
/// state: nested paths under its data and state roots.
const OPENCODE_DIRS: &[&str] = &[
    ".local/share/opencode/log",
    ".local/share/opencode/repos",
    ".local/share/opencode/storage",
    ".local/share/opencode/snapshot",
    ".local/share/opencode/worktree",
    ".local/share/opencode/plans",
    ".local/share/opencode/tool-output",
    ".local/share/opencode/shell",
    ".local/share/opencode/blobs",
    ".local/share/opencode/artifacts",
    ".local/share/opencode/scratch",
    ".local/share/opencode/files",
    ".local/state/opencode",
];
const OPENCODE_FILES: &[&str] = &[".local/share/opencode/opencode.db"];

/// The engine-home entries grok redirects into session-owned state.
const GROK_DIRS: &[&str] = &[
    "sessions",
    "logs",
    "memtrace",
    "worktrees",
    "memory",
    "trace-exports",
    "crash",
    "debug",
    "grove",
    ".local/share/grove",
];
const GROK_FILES: &[&str] = &["config.toml", "worktrees.db"];

/// The engine-home entries antigravity redirects into session-owned
/// state: paths under its data and config roots.
const ANTIGRAVITY_DIRS: &[&str] = &[
    ".gemini/antigravity-cli/conversations",
    ".gemini/antigravity-cli/brain",
    ".gemini/antigravity-cli/implicit",
    ".gemini/antigravity-cli/annotations",
    ".gemini/antigravity-cli/presence",
    ".gemini/antigravity-cli/media_cas",
    ".gemini/antigravity-cli/cache",
    ".gemini/antigravity-cli/log",
    ".gemini/antigravity-cli/crashes",
    ".gemini/antigravity-cli/mcp",
    ".gemini/antigravity-cli/builtin",
    ".gemini/antigravity-cli/bin",
    ".gemini/config/agents",
    ".gemini/config/skills",
    ".gemini/config/plugins",
    ".gemini/config/projects",
];
const ANTIGRAVITY_FILES: &[&str] = &[
    ".gemini/antigravity-cli/conversation_summaries.db",
    ".gemini/antigravity-cli/settings.json",
    ".gemini/config/AGENTS.md",
    ".gemini/config/hooks.json",
    ".gemini/config/mcp_config.json",
];

/// The entries the engine's adapter declares; none for an engine without
/// one.
fn shadow(engine: &str) -> &'static [ShadowEntry] {
    match engine {
        "claude" => ClaudeEngine::new().shadow_entries(),
        "codex" => CodexEngine::new().shadow_entries(),
        "opencode" => OpencodeEngine::new().shadow_entries(),
        "grok" => GrokEngine::new().shadow_entries(),
        "antigravity" => AntigravityEngine::new().shadow_entries(),
        _ => &[],
    }
}

fn ensure(state_dir: &Path, engine: &str, name: &str) -> Result<Profile, ProfileError> {
    profiles::ensure(state_dir, engine, name, shadow(engine))
}

fn create(
    state_dir: &Path,
    engine: &str,
    name: &str,
    kind: ProfileKind,
) -> Result<Profile, ProfileError> {
    profiles::create(state_dir, engine, name, kind, shadow(engine))
}

fn assert_shadow_link(profile_dir: &Path, engine: &str, entry: &str) {
    let link = profile_dir.join(entry);
    let meta = fs::symlink_metadata(&link).unwrap();
    assert!(meta.file_type().is_symlink(), "{entry} should be a symlink");
    assert_eq!(
        fs::read_link(&link).unwrap(),
        PathBuf::from("/ctx/engine").join(engine).join(entry),
        "{entry} should target the container-absolute engine state"
    );
}

#[test]
fn ensure_plants_the_claude_shadow_home() {
    let tmp = TempDir::new().unwrap();
    let profile = ensure(tmp.path(), "claude", "default").unwrap();

    assert_eq!(profile.name, "default");
    assert_eq!(profile.dir, tmp.path().join("profiles/claude/default"));
    let mode = fs::metadata(&profile.dir).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o700);

    for entry in CLAUDE_DIRS.iter().chain(CLAUDE_FILES) {
        assert_shadow_link(&profile.dir, "claude", entry);
    }
    let planted = fs::read_dir(&profile.dir).unwrap().count();
    assert_eq!(planted, CLAUDE_DIRS.len() + CLAUDE_FILES.len());
}

#[test]
fn ensure_plants_the_codex_shadow_home() {
    let tmp = TempDir::new().unwrap();
    let profile = ensure(tmp.path(), "codex", "work").unwrap();

    assert_eq!(profile.dir, tmp.path().join("profiles/codex/work"));
    for entry in CODEX_DIRS.iter().chain(CODEX_FILES) {
        assert_shadow_link(&profile.dir, "codex", entry);
    }
    // auth.json, models_cache.json, and installation_id stay real
    // profile-owned files, never symlinked.
    let planted = fs::read_dir(&profile.dir).unwrap().count();
    assert_eq!(planted, CODEX_DIRS.len() + CODEX_FILES.len());
}

/// Asserts the planted grok home: every shadow link, the real
/// parents of the nested entry, and nothing else at the home root.
fn assert_grok_home(dir: &Path) {
    for entry in GROK_DIRS.iter().chain(GROK_FILES) {
        assert_shadow_link(dir, "grok", entry);
    }
    // The nested entry's parents are real directories, never
    // symlinks.
    for parent in [".local", ".local/share"] {
        let meta = fs::symlink_metadata(dir.join(parent)).unwrap();
        assert!(meta.is_dir(), "{parent} should be a real directory");
    }
    // agent_id, auth.json, and installed-plugins/ stay real
    // profile-owned entries, never planted: the home root holds the
    // top-level links plus the real `.local` parent.
    let mut planted: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    planted.sort();
    let mut expected: Vec<&str> = GROK_DIRS
        .iter()
        .chain(GROK_FILES)
        .map(|entry| entry.split('/').next().unwrap())
        .collect();
    expected.sort_unstable();
    expected.dedup();
    assert_eq!(planted, expected);
}

#[test]
fn ensure_plants_the_grok_shadow_home() {
    let tmp = TempDir::new().unwrap();
    let profile = ensure(tmp.path(), "grok", "work").unwrap();

    assert_eq!(profile.dir, tmp.path().join("profiles/grok/work"));
    assert_grok_home(&profile.dir);

    // A re-ensure over the materialized parents leaves the home as
    // planted.
    ensure(tmp.path(), "grok", "work").unwrap();
    assert_grok_home(&profile.dir);
}

/// The names in a directory, sorted.
fn names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

/// Asserts the planted antigravity home: every shadow link under real
/// parents, beside `kept`, the profile-owned files in the data root.
fn assert_antigravity_home(dir: &Path, kept: &[&str]) {
    let entries = || ANTIGRAVITY_DIRS.iter().chain(ANTIGRAVITY_FILES);
    for entry in entries() {
        assert_shadow_link(dir, "antigravity", entry);
    }
    assert_eq!(names(dir), [".gemini"]);
    assert_eq!(names(&dir.join(".gemini")), ["antigravity-cli", "config"]);
    for (root, kept) in [(".gemini/antigravity-cli", kept), (".gemini/config", &[])] {
        let meta = fs::symlink_metadata(dir.join(root)).unwrap();
        assert!(meta.is_dir(), "{root} should be a real directory");
        let mut expected: Vec<&str> = entries()
            .filter_map(|entry| entry.strip_prefix(root)?.strip_prefix('/'))
            .chain(kept.iter().copied())
            .collect();
        expected.sort_unstable();
        assert_eq!(names(&dir.join(root)), expected);
    }
}

#[test]
fn ensure_plants_the_antigravity_shadow_home_beside_the_login() {
    assert_eq!((ANTIGRAVITY_DIRS.len(), ANTIGRAVITY_FILES.len()), (16, 5));
    let declared = |kind: ShadowKind| -> Vec<&str> {
        let entries = shadow("antigravity").iter();
        entries
            .filter(|entry| entry.kind == kind)
            .map(|entry| entry.name)
            .collect()
    };
    assert_eq!(declared(ShadowKind::Dir), ANTIGRAVITY_DIRS);
    assert_eq!(declared(ShadowKind::File), ANTIGRAVITY_FILES);

    let tmp = TempDir::new().unwrap();
    let profile = ensure(tmp.path(), "antigravity", "work").unwrap();
    assert_eq!(profile.dir, tmp.path().join("profiles/antigravity/work"));
    assert_antigravity_home(&profile.dir, &[]);

    // The files the engine keeps in the profile stay real files through
    // a re-ensure.
    let kept = [
        "antigravity-oauth-token",
        "antigravity-oauth-token-unified",
        "antigravity-oauth-token-unified-session",
        "cli.log",
        "installation_id",
        "jetski_state.pbtxt",
    ];
    for name in kept {
        let path = profile.dir.join(".gemini/antigravity-cli").join(name);
        fs::write(path, name).unwrap();
    }
    ensure(tmp.path(), "antigravity", "work").unwrap();
    assert_antigravity_home(&profile.dir, &kept);
    for name in kept {
        let path = profile.dir.join(".gemini/antigravity-cli").join(name);
        assert!(fs::symlink_metadata(&path).unwrap().is_file(), "{name}");
        assert_eq!(fs::read_to_string(&path).unwrap(), name);
    }
}

/// Asserts the planted opencode home: every shadow link, the real
/// intermediate parents, and only the links in the data root.
fn assert_opencode_home(dir: &Path) {
    for entry in OPENCODE_DIRS.iter().chain(OPENCODE_FILES) {
        assert_shadow_link(dir, "opencode", entry);
    }
    // Intermediate parents are real directories, never symlinks:
    // `.local/share/opencode` holds the profile-owned
    // `auth.json`/`mcp-auth.json` beside the symlinked entries.
    for parent in [
        ".local",
        ".local/share",
        ".local/share/opencode",
        ".local/state",
    ] {
        let meta = fs::symlink_metadata(dir.join(parent)).unwrap();
        assert!(meta.is_dir(), "{parent} should be a real directory");
    }
    // The data root holds exactly the symlinked entries.
    let planted = fs::read_dir(dir.join(".local/share/opencode"))
        .unwrap()
        .count();
    assert_eq!(planted, 13);
}

#[test]
fn ensure_plants_the_opencode_shadow_home_with_real_parents() {
    let tmp = TempDir::new().unwrap();
    let profile = ensure(tmp.path(), "opencode", "default").unwrap();
    assert_opencode_home(&profile.dir);

    // A re-ensure over the materialized parents leaves the home as
    // planted.
    ensure(tmp.path(), "opencode", "default").unwrap();
    assert_opencode_home(&profile.dir);
}

#[test]
fn ensure_refuses_a_symlink_where_a_real_parent_belongs() {
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("profiles/opencode/default");
    fs::create_dir_all(dir.join(".local")).unwrap();
    std::os::unix::fs::symlink("/somewhere/else", dir.join(".local/share")).unwrap();

    let err = ensure(tmp.path(), "opencode", "default").unwrap_err();
    assert!(
        matches!(err, ProfileError::ShadowOccupied { path } if path == dir.join(".local/share"))
    );
}

#[test]
fn ensure_is_idempotent_and_retargets_a_stray_symlink() {
    let tmp = TempDir::new().unwrap();
    let profile = ensure(tmp.path(), "claude", "default").unwrap();

    let stray = profile.dir.join("projects");
    fs::remove_file(&stray).unwrap();
    std::os::unix::fs::symlink("/somewhere/else", &stray).unwrap();

    let again = ensure(tmp.path(), "claude", "default").unwrap();
    assert_eq!(again, profile);
    for entry in CLAUDE_DIRS.iter().chain(CLAUDE_FILES) {
        assert_shadow_link(&profile.dir, "claude", entry);
    }
    let planted = fs::read_dir(&profile.dir).unwrap().count();
    assert_eq!(planted, CLAUDE_DIRS.len() + CLAUDE_FILES.len());
}

/// Sessions that share a profile can start their containers together.
#[test]
fn callers_at_once_all_ensure_the_same_profile() {
    let entries = shadow("opencode");
    for _ in 0..20 {
        let dir = TempDir::new().unwrap();
        let start = std::sync::Barrier::new(8);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    start.wait();
                    ensure(dir.path(), "opencode", "shared").unwrap();
                });
            }
        });
        let profile = dir.path().join("profiles/opencode/shared");
        for entry in entries {
            assert_shadow_link(&profile, "opencode", entry.name);
        }
    }
}

/// Callers that find the same wrong links all succeed, and a container
/// that one of them starts never sees a link missing.
#[test]
fn callers_at_once_all_retarget_the_same_stray_links() {
    let entries = shadow("opencode");
    for _ in 0..20 {
        let dir = TempDir::new().unwrap();
        let profile = ensure(dir.path(), "opencode", "shared").unwrap().dir;
        let links: Vec<PathBuf> = entries.iter().map(|e| profile.join(e.name)).collect();
        for link in &links {
            fs::remove_file(link).unwrap();
            std::os::unix::fs::symlink("/somewhere/else", link).unwrap();
        }
        let start = std::sync::Barrier::new(9);
        let done = AtomicBool::new(false);
        let (failed, missing) = std::thread::scope(|scope| {
            let watcher = scope.spawn(|| {
                start.wait();
                let mut missing = 0;
                while !done.load(Ordering::Relaxed) {
                    missing += links.iter().filter(|l| fs::read_link(l).is_err()).count();
                }
                missing
            });
            let callers: Vec<_> = (0..8)
                .map(|_| {
                    scope.spawn(|| {
                        start.wait();
                        ensure(dir.path(), "opencode", "shared").err()
                    })
                })
                .collect();
            let failed: Vec<ProfileError> = callers
                .into_iter()
                .filter_map(|caller| caller.join().unwrap())
                .collect();
            done.store(true, Ordering::Relaxed);
            (failed, watcher.join().unwrap())
        });
        assert!(failed.is_empty(), "{failed:?}");
        assert_eq!(missing, 0, "a link was missing");
        // Every link is right, and no temporary one is left behind.
        assert_opencode_home(&profile);
        assert_eq!(names(&profile.join(".local/state")), ["opencode"]);
    }
}

#[test]
fn ensure_refuses_a_real_path_where_a_shadow_link_belongs() {
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("profiles/claude/default");
    fs::create_dir_all(dir.join("projects")).unwrap();

    let err = ensure(tmp.path(), "claude", "default").unwrap_err();
    assert!(matches!(err, ProfileError::ShadowOccupied { path } if path == dir.join("projects")));

    fs::remove_dir(dir.join("projects")).unwrap();
    fs::write(dir.join("history.jsonl"), b"{}\n").unwrap();
    let err = ensure(tmp.path(), "claude", "default").unwrap_err();
    assert!(
        matches!(err, ProfileError::ShadowOccupied { path } if path == dir.join("history.jsonl"))
    );
}

#[test]
fn an_engine_without_entries_gets_no_symlinks() {
    let tmp = TempDir::new().unwrap();
    let profile = ensure(tmp.path(), "fake", "work").unwrap();
    assert_eq!(fs::read_dir(&profile.dir).unwrap().count(), 0);
}

#[test]
fn path_escaping_and_bind_breaking_components_are_rejected() {
    let tmp = TempDir::new().unwrap();
    for bad in ["", ".", "..", "a/b", "a\\b", "a:b"] {
        assert!(matches!(
            ensure(tmp.path(), bad, "default").unwrap_err(),
            ProfileError::InvalidName { .. }
        ));
        assert!(matches!(
            ensure(tmp.path(), "claude", bad).unwrap_err(),
            ProfileError::InvalidName { .. }
        ));
        assert!(matches!(
            profiles::session_mounts(
                tmp.path(),
                bad,
                None,
                &BTreeMap::new(),
                &BTreeMap::new(),
                None,
                None
            )
            .unwrap_err(),
            ProfileError::InvalidName { .. }
        ));
        let profiles = BTreeMap::from([(bad.to_owned(), "default".to_owned())]);
        assert!(matches!(
            profiles::session_mounts(
                tmp.path(),
                "s1",
                None,
                &profiles,
                &BTreeMap::new(),
                None,
                None
            )
            .unwrap_err(),
            ProfileError::InvalidName { .. }
        ));
    }
}

#[test]
fn session_mounts_bind_workspace_socket_profile_and_engine_state() {
    let state = Path::new("/state");
    let profiles = BTreeMap::from([("claude".to_owned(), "default".to_owned())]);
    let mounts =
        profiles::session_mounts(state, "s1", None, &profiles, &BTreeMap::new(), None, None)
            .unwrap();

    let rw = |host: &str, container: &str| BindMount {
        host: PathBuf::from(host),
        container: container.to_owned(),
        mode: MountMode::ReadWrite,
    };
    assert_eq!(
        mounts,
        vec![
            rw("/state/sessions/s1/workspace", "/workspace"),
            rw("/state/sessions/s1/run", "/ctx/sock"),
            rw("/state/profiles/claude/default", "/ctx/profile/claude"),
            rw("/state/sessions/s1/engine/claude", "/ctx/engine/claude"),
        ]
    );
}

#[test]
fn a_pinned_engine_gains_a_read_only_engine_bin_mount() {
    let state = Path::new("/state");
    let profiles = BTreeMap::from([("claude".to_owned(), "default".to_owned())]);
    let pins = BTreeMap::from([("claude".to_owned(), "2.1.201".to_owned())]);
    let mounts = profiles::session_mounts(state, "s1", None, &profiles, &pins, None, None).unwrap();

    assert_eq!(
        mounts.last().unwrap(),
        &BindMount {
            host: PathBuf::from("/state/image/bin/claude/2.1.201"),
            container: "/ctx/engine-bin/claude".to_owned(),
            mode: MountMode::ReadOnly,
        }
    );
}

#[test]
fn a_helpers_dir_gains_a_read_only_ctx_bin_mount() {
    let state = Path::new("/state");
    let profiles = BTreeMap::from([("claude".to_owned(), "default".to_owned())]);
    let helpers = Path::new("/opt/ctx-helpers");
    let mounts = profiles::session_mounts(
        state,
        "s1",
        None,
        &profiles,
        &BTreeMap::new(),
        None,
        Some(helpers),
    )
    .unwrap();

    assert_eq!(
        mounts.last().unwrap(),
        &BindMount {
            host: helpers.to_path_buf(),
            container: "/ctx/bin".to_owned(),
            mode: MountMode::ReadOnly,
        }
    );
}

#[test]
fn a_kit_gains_a_read_write_memory_mount() {
    let state = Path::new("/state");
    let profiles = BTreeMap::from([("claude".to_owned(), "default".to_owned())]);
    let mounts = profiles::session_mounts(
        state,
        "s1",
        None,
        &profiles,
        &BTreeMap::new(),
        Some("notes"),
        None,
    )
    .unwrap();

    assert_eq!(
        mounts.last().unwrap(),
        &BindMount {
            host: PathBuf::from("/state/kits/notes/memory"),
            container: "/ctx/memory".to_owned(),
            mode: MountMode::ReadWrite,
        }
    );
}

#[test]
fn a_path_escaping_kit_name_is_rejected() {
    let state = Path::new("/state");
    let profiles = BTreeMap::from([("claude".to_owned(), "default".to_owned())]);
    assert!(matches!(
        profiles::session_mounts(
            state,
            "s1",
            None,
            &profiles,
            &BTreeMap::new(),
            Some("../evil"),
            None,
        )
        .unwrap_err(),
        ProfileError::InvalidName { .. }
    ));
}

#[test]
fn a_pin_for_an_unprofiled_engine_mounts_nothing() {
    let state = Path::new("/state");
    let profiles = BTreeMap::from([("fake".to_owned(), "default".to_owned())]);
    let pins = BTreeMap::from([("claude".to_owned(), "2.1.201".to_owned())]);
    let mounts = profiles::session_mounts(state, "s1", None, &profiles, &pins, None, None).unwrap();

    assert!(
        mounts
            .iter()
            .all(|m| !m.container.starts_with("/ctx/engine-bin/")),
        "no engine-bin row without a profiled pinned engine: {mounts:?}"
    );
}

#[test]
fn a_path_escaping_pin_version_is_rejected() {
    let state = Path::new("/state");
    let profiles = BTreeMap::from([("claude".to_owned(), "default".to_owned())]);
    let pins = BTreeMap::from([("claude".to_owned(), "../evil".to_owned())]);
    assert!(matches!(
        profiles::session_mounts(state, "s1", None, &profiles, &pins, None, None).unwrap_err(),
        ProfileError::InvalidName { .. }
    ));
}

#[test]
fn an_external_workspace_path_mounts_in_place_of_the_session_owned_one() {
    let state = Path::new("/state");
    let profiles = BTreeMap::from([("claude".to_owned(), "default".to_owned())]);
    let external = Path::new("/home/user/project");
    let mounts = profiles::session_mounts(
        state,
        "s1",
        Some(external),
        &profiles,
        &BTreeMap::new(),
        None,
        None,
    )
    .unwrap();

    assert_eq!(
        mounts[0],
        BindMount {
            host: external.to_path_buf(),
            container: "/workspace".to_owned(),
            mode: MountMode::ReadWrite,
        }
    );
}

#[test]
fn every_profiled_engine_gets_its_mount_pair() {
    let state = Path::new("/state");
    let profiles = BTreeMap::from([
        ("claude".to_owned(), "default".to_owned()),
        ("codex".to_owned(), "work".to_owned()),
    ]);
    let mounts =
        profiles::session_mounts(state, "s1", None, &profiles, &BTreeMap::new(), None, None)
            .unwrap();
    let containers: Vec<&str> = mounts.iter().map(|m| m.container.as_str()).collect();
    assert_eq!(
        containers,
        [
            "/workspace",
            "/ctx/sock",
            "/ctx/profile/claude",
            "/ctx/engine/claude",
            "/ctx/profile/codex",
            "/ctx/engine/codex",
        ]
    );
    assert_eq!(mounts[4].host, PathBuf::from("/state/profiles/codex/work"));
}

#[test]
fn profile_env_roundtrips_through_a_sibling_file() {
    let tmp = TempDir::new().unwrap();
    let profile = ensure(tmp.path(), "claude", "work").unwrap();
    let env = ProfileEnv {
        kind: ProfileKind::Env,
        env: BTreeMap::from([
            ("API_KEY".to_owned(), "sk-test".to_owned()),
            ("BASE_URL".to_owned(), "https://proxy.example".to_owned()),
        ]),
    };
    profiles::save_env(tmp.path(), "claude", "work", &env).unwrap();

    // A sibling of the profile directory, outside every mounted path.
    let file = tmp.path().join("profiles/claude/work.env.json");
    assert!(file.is_file());
    assert_eq!(file.parent(), profile.dir.parent());
    assert!(!profile.dir.join("work.env.json").exists());

    let raw = fs::read_to_string(&file).unwrap();
    assert!(
        raw.contains(r#""kind": "env""#),
        "kind should serialize lowercase: {raw}"
    );
    assert_eq!(
        profiles::load_env(tmp.path(), "claude", "work").unwrap(),
        env
    );
}

#[test]
fn create_materializes_an_empty_profile_and_refuses_a_second() {
    let tmp = TempDir::new().unwrap();
    let profile = create(tmp.path(), "claude", "work", ProfileKind::Oauth).unwrap();
    assert!(profile.dir.is_dir());
    // The same materialization a login target gets.
    assert_shadow_link(&profile.dir, "claude", "projects");
    // An oauth create writes no env file; absence means oauth.
    assert!(!tmp.path().join("profiles/claude/work.env.json").exists());

    assert!(matches!(
        create(tmp.path(), "claude", "work", ProfileKind::Oauth).unwrap_err(),
        ProfileError::Exists { .. }
    ));
}

#[test]
fn an_oauth_create_removes_a_stale_sibling_env_file() {
    let tmp = TempDir::new().unwrap();
    // An env file orphaned by an interrupted delete: no profile dir.
    profiles::save_env(
        tmp.path(),
        "fake",
        "work",
        &ProfileEnv {
            kind: ProfileKind::Env,
            env: BTreeMap::from([("K".to_owned(), "stale".to_owned())]),
        },
    )
    .unwrap();
    assert!(!tmp.path().join("profiles/fake/work").exists());

    create(tmp.path(), "fake", "work", ProfileKind::Oauth).unwrap();
    assert!(!tmp.path().join("profiles/fake/work.env.json").exists());
    let env = profiles::load_env(tmp.path(), "fake", "work").unwrap();
    assert_eq!(env.kind, ProfileKind::Oauth);
    assert!(env.env.is_empty());
}

#[test]
fn a_name_aliasing_an_env_file_path_is_rejected() {
    let tmp = TempDir::new().unwrap();
    assert!(matches!(
        create(tmp.path(), "fake", "x.env.json", ProfileKind::Oauth).unwrap_err(),
        ProfileError::InvalidName { .. }
    ));

    // The profile whose env file that name would alias is unaffected.
    create(tmp.path(), "fake", "x", ProfileKind::Oauth).unwrap();
    profiles::set_env(
        tmp.path(),
        "fake",
        "x",
        BTreeMap::from([("K".to_owned(), "v".to_owned())]),
    )
    .unwrap();
    assert_eq!(
        profiles::env_names(tmp.path(), "fake", "x").unwrap(),
        vec!["K".to_owned()]
    );
}

#[test]
fn an_env_kind_create_persists_the_kind_with_an_empty_map() {
    let tmp = TempDir::new().unwrap();
    create(tmp.path(), "fake", "work", ProfileKind::Env).unwrap();
    let env = profiles::load_env(tmp.path(), "fake", "work").unwrap();
    assert_eq!(env.kind, ProfileKind::Env);
    assert!(env.env.is_empty());
}

#[test]
fn set_env_replaces_the_whole_map_and_keeps_the_kind() {
    let tmp = TempDir::new().unwrap();
    create(tmp.path(), "fake", "work", ProfileKind::Env).unwrap();
    profiles::set_env(
        tmp.path(),
        "fake",
        "work",
        BTreeMap::from([
            ("A".to_owned(), "1".to_owned()),
            ("B".to_owned(), "2".to_owned()),
        ]),
    )
    .unwrap();
    profiles::set_env(
        tmp.path(),
        "fake",
        "work",
        BTreeMap::from([("C".to_owned(), "3".to_owned())]),
    )
    .unwrap();

    let env = profiles::load_env(tmp.path(), "fake", "work").unwrap();
    assert_eq!(env.kind, ProfileKind::Env);
    assert_eq!(env.env, BTreeMap::from([("C".to_owned(), "3".to_owned())]));
    assert_eq!(
        profiles::env_names(tmp.path(), "fake", "work").unwrap(),
        vec!["C".to_owned()]
    );
}

#[test]
fn set_env_and_env_names_are_not_found_on_a_missing_profile() {
    let tmp = TempDir::new().unwrap();
    assert!(matches!(
        profiles::set_env(tmp.path(), "fake", "ghost", BTreeMap::new()).unwrap_err(),
        ProfileError::NotFound { .. }
    ));
    assert!(matches!(
        profiles::env_names(tmp.path(), "fake", "ghost").unwrap_err(),
        ProfileError::NotFound { .. }
    ));
}

#[test]
fn delete_removes_the_directory_and_the_sibling_env_file() {
    let tmp = TempDir::new().unwrap();
    create(tmp.path(), "fake", "work", ProfileKind::Env).unwrap();
    profiles::set_env(
        tmp.path(),
        "fake",
        "work",
        BTreeMap::from([("K".to_owned(), "v".to_owned())]),
    )
    .unwrap();
    let file = tmp.path().join("profiles/fake/work.env.json");
    assert!(file.is_file());

    profiles::delete(tmp.path(), "fake", "work").unwrap();
    assert!(!tmp.path().join("profiles/fake/work").exists());
    assert!(!file.exists());

    // A recreated profile inherits neither kind nor env.
    create(tmp.path(), "fake", "work", ProfileKind::Oauth).unwrap();
    let env = profiles::load_env(tmp.path(), "fake", "work").unwrap();
    assert_eq!(env.kind, ProfileKind::Oauth);
    assert!(env.env.is_empty());
}

#[test]
fn deleting_a_missing_profile_is_not_found() {
    let tmp = TempDir::new().unwrap();
    assert!(matches!(
        profiles::delete(tmp.path(), "fake", "ghost").unwrap_err(),
        ProfileError::NotFound { .. }
    ));
}

#[test]
fn a_profile_without_an_env_file_is_oauth_with_no_env() {
    let tmp = TempDir::new().unwrap();
    let env = profiles::load_env(tmp.path(), "claude", "default").unwrap();
    assert_eq!(env.kind, ProfileKind::Oauth);
    assert!(env.env.is_empty());
}

#[test]
fn an_unparseable_env_file_is_an_error_not_a_default() {
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("profiles/claude");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("default.env.json"), b"not json").unwrap();

    let err = profiles::load_env(tmp.path(), "claude", "default").unwrap_err();
    assert!(matches!(err, ProfileError::Json { path, .. } if path == dir.join("default.env.json")));
}

#[test]
fn save_env_clamps_the_file_to_owner_only() {
    let tmp = TempDir::new().unwrap();
    profiles::save_env(tmp.path(), "claude", "default", &ProfileEnv::default()).unwrap();

    let mode = fs::metadata(tmp.path().join("profiles/claude/default.env.json"))
        .unwrap()
        .permissions()
        .mode();
    assert_eq!(mode & 0o777, 0o600);
}

#[test]
fn env_file_names_never_escape_the_profiles_root() {
    let tmp = TempDir::new().unwrap();
    for bad in ["", ".", "..", "a/b", "a\\b"] {
        assert!(matches!(
            profiles::load_env(tmp.path(), bad, "default").unwrap_err(),
            ProfileError::InvalidName { .. }
        ));
        assert!(matches!(
            profiles::save_env(tmp.path(), "claude", bad, &ProfileEnv::default()).unwrap_err(),
            ProfileError::InvalidName { .. }
        ));
    }
}

#[test]
fn session_creation_pre_creates_the_shadow_targets() {
    let tmp = TempDir::new().unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    let meta = SessionMeta {
        owner: None,
        lineage: None,
        ending: None,
        config: SessionCreate {
            engine: "claude".into(),
            model: Some("haiku".into()),
            effort: None,
            prompt: "count the machines".into(),
            profiles: BTreeMap::from([
                ("claude".into(), "default".into()),
                ("codex".into(), "work".into()),
                ("opencode".into(), "work".into()),
                ("grok".into(), "work".into()),
                ("antigravity".into(), "work".into()),
            ]),
            env: BTreeMap::new(),
            workspace: None,
            caps: None,
            policies: None,
            agents: None,
            deltas: None,
            result_schema: None,
            egress_extra: None,
            egress: None,
            system_prompt_extra: None,
            context: None,
            kit: None,
        },
        state: SessionState::Created,
        applied_seq: 0,
        stop_cause: None,
        agents: BTreeMap::new(),
        pins: BTreeMap::new(),
        kit: None,
    };
    let entries: ShadowMap = meta
        .config
        .profiles
        .keys()
        .map(|engine| (engine.clone(), shadow(engine)))
        .collect();
    store.create_session("s1", &meta, &entries).unwrap();

    // Dir targets are made recursively (a dangling directory symlink
    // cannot be mkdir'd through) and file targets are touched (an
    // engine may open one through its symlink before writing).
    for (engine, entries) in entries {
        let engine_dir = tmp.path().join("sessions/s1/engine").join(engine);
        for entry in entries {
            let path = engine_dir.join(entry.name);
            match entry.kind {
                ShadowKind::Dir => assert!(path.is_dir(), "{} should be a real dir", entry.name),
                ShadowKind::File => {
                    assert!(path.is_file(), "{} should be touched", entry.name);
                }
            }
        }
    }
}
