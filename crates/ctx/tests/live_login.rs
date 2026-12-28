//! The lease of a login that live tests share: which of its two copies
//! wins, what an interrupted run leaves, and that runs take turns.

#![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

use std::fs;
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::json;

#[path = "common/credentials.rs"]
#[expect(
    dead_code,
    clippy::print_stderr,
    reason = "this binary uses only the lease, which reports to the test log"
)]
mod common_credentials;
use common_credentials::LoginLease;

const FILE: &str = "data/token";

struct Rig {
    dir: tempfile::TempDir,
}

impl Rig {
    /// A sign-in and a profile, each with the given token file or none.
    fn new(home: Option<&str>, profile: Option<&str>) -> Self {
        let rig = Self {
            dir: tempfile::tempdir().unwrap(),
        };
        for (path, text) in [(rig.home(), home), (rig.profile(), profile)] {
            fs::create_dir_all(path.join("data")).unwrap();
            if let Some(text) = text {
                fs::write(path.join(FILE), text).unwrap();
            }
        }
        rig
    }

    fn home(&self) -> PathBuf {
        self.dir.path().join("home")
    }

    fn profile(&self) -> PathBuf {
        self.dir.path().join("profile")
    }

    fn take(&self) -> LoginLease {
        LoginLease::take(&self.home(), &self.profile(), FILE)
    }

    fn texts(&self) -> [String; 2] {
        [self.home(), self.profile()].map(|dir| fs::read_to_string(dir.join(FILE)).unwrap())
    }
}

fn token(name: &str, expiry: &str) -> String {
    json!({"token": {"access_token": "a", "refresh_token": name, "expiry": expiry}}).to_string()
}

fn names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

#[test]
fn the_copy_that_expires_later_wins_on_both_ends_of_a_lease() {
    // The fractions differ in length, so the texts sort the other way.
    let old = token("old", "2026-12-25T05:45:08Z");
    let new = token("new", "2026-12-25T05:45:08.5Z");
    for (home, profile) in [(&old, &new), (&new, &old)] {
        let rig = Rig::new(Some(home), Some(profile));
        let lease = rig.take();
        assert_eq!(rig.texts(), [new.clone(), new.clone()]);
        assert_eq!(lease.expiry().unwrap(), "2026-12-25T05:45:08.5Z");

        let renewed = token("renewed", "2026-12-25T06:45:08.25Z");
        fs::write(rig.profile().join(FILE), &renewed).unwrap();
        drop(lease);
        assert_eq!(rig.texts(), [renewed.clone(), renewed]);
        for dir in [rig.home(), rig.profile()] {
            assert_eq!(names(&dir.join("data")), ["token"], "no temporary file");
        }
    }
}

#[test]
fn a_panicking_run_gives_the_renewed_token_back() {
    let rig = Rig::new(Some(&token("old", "2026-01-01T00:00:00Z")), None);
    let renewed = token("renewed", "2026-01-01T01:00:00Z");
    let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _lease = rig.take();
        fs::write(rig.profile().join(FILE), &renewed).unwrap();
        std::panic::resume_unwind(Box::new("a failed run"));
    }));
    assert!(run.is_err());
    assert_eq!(rig.texts(), [renewed.clone(), renewed]);
}

#[test]
fn a_missing_or_broken_copy_is_made_whole_from_the_other() {
    let good = token("good", "2026-01-01T00:00:00Z");
    let no_refresh = r#"{"token": {"access_token": "a", "expiry": "2027-01-01T00:00:00Z"}}"#;
    for broken in [None, Some(""), Some(&good[..20]), Some(no_refresh)] {
        for (home, profile) in [(Some(&good[..]), broken), (broken, Some(&good[..]))] {
            let rig = Rig::new(home, profile);
            // What a run that was killed while it wrote leaves.
            fs::write(rig.profile().join("data/token.sync"), "{").unwrap();
            fs::write(rig.home().join("data/token.sync"), "{").unwrap();
            drop(rig.take());
            assert_eq!(rig.texts(), [good.clone(), good.clone()], "{broken:?}");
            let repaired = if home == broken {
                rig.home()
            } else {
                rig.profile()
            };
            let mode = fs::metadata(repaired.join(FILE))
                .unwrap()
                .permissions()
                .mode();
            assert_eq!(mode & 0o777, 0o600);
            for dir in [rig.home(), rig.profile()] {
                assert_eq!(names(&dir.join("data")), ["token"]);
            }
        }
    }
}

#[test]
fn copies_that_cannot_be_told_apart_by_age_are_left_alone() {
    let utc = token("utc", "2026-01-01T00:00:00Z");
    let offset = token("offset", "2026-01-01T00:00:00+02:00");
    for (home, profile) in [(&utc, &offset), (&offset, &utc)] {
        let rig = Rig::new(Some(home), Some(profile));
        let taken = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(rig.take())));
        assert!(taken.is_err());
        assert_eq!(rig.texts(), [home.clone(), profile.clone()]);
    }
}

#[test]
fn the_time_left_is_that_of_the_profiles_token() {
    for (expiry, left) in [
        ("1970-01-01T00:00:00Z", 0),
        ("2024-02-29T23:59:59.5Z", 0),
        // 9999-12-31T23:59:59 and 2096-03-01T00:00:00 as unix times.
        ("9999-12-31T23:59:59Z", 253_402_300_799),
        ("2096-03-01T00:00:00Z", 3_981_398_400),
    ] {
        let rig = Rig::new(Some(&token("one", expiry)), None);
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();
        let seen = rig.take().time_left().as_secs();
        assert!(
            seen.abs_diff(u64::saturating_sub(left, now)) <= 5,
            "{expiry}: {seen}"
        );
    }
}

#[test]
fn a_second_run_waits_for_the_lease() {
    let rig = Rig::new(Some(&token("one", "2026-01-01T00:00:00Z")), None);
    let first = rig.take();
    let (taken, second) = mpsc::channel();
    std::thread::scope(|threads| {
        threads.spawn(|| {
            let _lease = rig.take();
            taken.send(()).unwrap();
        });
        assert!(second.recv_timeout(Duration::from_millis(600)).is_err());
        drop(first);
        second.recv_timeout(Duration::from_secs(20)).unwrap();
    });
}
