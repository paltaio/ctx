#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

use ctx::profiles::{self, ProfileError, ShadowKind};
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
];
const CLAUDE_FILES: &[&str] = &["history.jsonl", ".last-cleanup"];

/// The engine-home entries codex redirects into session-owned state.
const CODEX_DIRS: &[&str] = &["sessions", "shell_snapshots", "skills", "log", "tmp"];
const CODEX_FILES: &[&str] = &[
    "config.toml",
    "AGENTS.md",
    "state_5.sqlite",
    "goals_1.sqlite",
    "logs_2.sqlite",
    "memories_1.sqlite",
];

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
    let profile = profiles::ensure(tmp.path(), "claude", "default").unwrap();

    assert_eq!(profile.name, "default");
    assert_eq!(profile.dir, tmp.path().join("profiles/claude/default"));
    let mode = fs::metadata(&profile.dir).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o700);

    for entry in CLAUDE_DIRS.iter().chain(CLAUDE_FILES) {
        assert_shadow_link(&profile.dir, "claude", entry);
    }
}

#[test]
fn ensure_plants_the_codex_shadow_home() {
    let tmp = TempDir::new().unwrap();
    let profile = profiles::ensure(tmp.path(), "codex", "work").unwrap();

    assert_eq!(profile.dir, tmp.path().join("profiles/codex/work"));
    for entry in CODEX_DIRS.iter().chain(CODEX_FILES) {
        assert_shadow_link(&profile.dir, "codex", entry);
    }
    // auth.json, models_cache.json, and installation_id stay real
    // profile-owned files, never symlinked.
    let planted = fs::read_dir(&profile.dir).unwrap().count();
    assert_eq!(planted, CODEX_DIRS.len() + CODEX_FILES.len());
}

#[test]
fn ensure_is_idempotent_and_retargets_a_stray_symlink() {
    let tmp = TempDir::new().unwrap();
    let profile = profiles::ensure(tmp.path(), "claude", "default").unwrap();

    let stray = profile.dir.join("projects");
    fs::remove_file(&stray).unwrap();
    std::os::unix::fs::symlink("/somewhere/else", &stray).unwrap();

    let again = profiles::ensure(tmp.path(), "claude", "default").unwrap();
    assert_eq!(again, profile);
    for entry in CLAUDE_DIRS.iter().chain(CLAUDE_FILES) {
        assert_shadow_link(&profile.dir, "claude", entry);
    }
}

#[test]
fn ensure_refuses_a_real_path_where_a_shadow_link_belongs() {
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("profiles/claude/default");
    fs::create_dir_all(dir.join("projects")).unwrap();

    let err = profiles::ensure(tmp.path(), "claude", "default").unwrap_err();
    assert!(matches!(err, ProfileError::ShadowOccupied { path } if path == dir.join("projects")));

    fs::remove_dir(dir.join("projects")).unwrap();
    fs::write(dir.join("history.jsonl"), b"{}\n").unwrap();
    let err = profiles::ensure(tmp.path(), "claude", "default").unwrap_err();
    assert!(
        matches!(err, ProfileError::ShadowOccupied { path } if path == dir.join("history.jsonl"))
    );
}

#[test]
fn an_unknown_engine_gets_no_symlinks() {
    let tmp = TempDir::new().unwrap();
    let profile = profiles::ensure(tmp.path(), "fake", "work").unwrap();
    assert_eq!(fs::read_dir(&profile.dir).unwrap().count(), 0);
}

#[test]
fn path_escaping_components_are_rejected() {
    let tmp = TempDir::new().unwrap();
    for bad in ["", ".", "..", "a/b", "a\\b"] {
        assert!(matches!(
            profiles::ensure(tmp.path(), bad, "default").unwrap_err(),
            ProfileError::InvalidName { .. }
        ));
        assert!(matches!(
            profiles::ensure(tmp.path(), "claude", bad).unwrap_err(),
            ProfileError::InvalidName { .. }
        ));
        assert!(matches!(
            profiles::session_mounts(
                tmp.path(),
                bad,
                None,
                &BTreeMap::new(),
                &BTreeMap::new(),
                None
            )
            .unwrap_err(),
            ProfileError::InvalidName { .. }
        ));
        let profiles = BTreeMap::from([(bad.to_owned(), "default".to_owned())]);
        assert!(matches!(
            profiles::session_mounts(tmp.path(), "s1", None, &profiles, &BTreeMap::new(), None)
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
        profiles::session_mounts(state, "s1", None, &profiles, &BTreeMap::new(), None).unwrap();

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
    let mounts = profiles::session_mounts(state, "s1", None, &profiles, &pins, None).unwrap();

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
fn a_pin_for_an_unprofiled_engine_mounts_nothing() {
    let state = Path::new("/state");
    let profiles = BTreeMap::from([("fake".to_owned(), "default".to_owned())]);
    let pins = BTreeMap::from([("claude".to_owned(), "2.1.201".to_owned())]);
    let mounts = profiles::session_mounts(state, "s1", None, &profiles, &pins, None).unwrap();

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
        profiles::session_mounts(state, "s1", None, &profiles, &pins, None).unwrap_err(),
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
        profiles::session_mounts(state, "s1", None, &profiles, &BTreeMap::new(), None).unwrap();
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
fn session_creation_pre_creates_the_shadow_target_dirs() {
    let tmp = TempDir::new().unwrap();
    let store = FsStore::open(tmp.path()).unwrap();
    let meta = SessionMeta {
        config: SessionCreate {
            engine: "claude".into(),
            model: Some("haiku".into()),
            effort: None,
            prompt: "count the machines".into(),
            profiles: BTreeMap::from([
                ("claude".into(), "default".into()),
                ("codex".into(), "work".into()),
            ]),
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
        },
        state: SessionState::Created,
        agents: BTreeMap::new(),
        pins: BTreeMap::new(),
    };
    store.create_session("s1", &meta).unwrap();

    for engine in ["claude", "codex"] {
        let engine_dir = tmp.path().join("sessions/s1/engine").join(engine);
        for entry in profiles::shadow_entries(engine) {
            let path = engine_dir.join(entry.name);
            match entry.kind {
                ShadowKind::Dir => assert!(path.is_dir(), "{} should be a real dir", entry.name),
                ShadowKind::File => assert!(!path.exists(), "{} needs no target", entry.name),
            }
        }
    }
}
