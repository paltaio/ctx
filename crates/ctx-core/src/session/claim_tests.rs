//! Claims on a session under races: one ends only its own hold.

#![expect(clippy::unwrap_used, reason = "tests fail loudly")]

use std::sync::atomic::AtomicBool;

use super::*;
use crate::store::FsStore;

const SID: &str = "s1";

/// A manager over a store with one idle session, which has no agent and so
/// needs no engine.
fn manager() -> (Arc<SessionManager>, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let store = FsStore::open(dir.path()).unwrap();
    let meta = serde_json::json!({
        "config": {"engine": "e", "model": "m", "prompt": "p", "profiles": {}},
        "state": "waiting_input",
    });
    let meta: SessionMeta = serde_json::from_value(meta).unwrap();
    store.create_session(SID, &meta, &ShadowMap::new()).unwrap();
    let manager = SessionManager::new(
        Arc::new(store),
        Arc::new(EventHub::default()),
        Arc::new(LocalProcessRunner::new()),
        ManagerConfig::default(),
    );
    (Arc::new(manager), dir)
}

#[tokio::test]
async fn a_claim_that_has_ended_leaves_the_next_one_alone() {
    let (manager, _dir) = manager();
    let first = manager.claim(SID).await.unwrap();
    // What the start of a task does, and a deletion right behind it.
    let (task, _commands) = mpsc::channel(1);
    lock_slots(&manager.sessions).insert(SID.to_owned(), Slot::Task(task));
    let second = manager.take(&mut manager.sessions_lock(), SID);
    drop(first);
    let held = matches!(manager.sessions_lock().get(SID), Some(Slot::Claimed(_)));
    assert!(held, "the first claim removed the second");
    drop(second);
    assert!(manager.has_session(SID), "the task did not get it back");
}

/// A deletion of a session that is not finished gives it back, whatever
/// moment of an adoption it meets.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn refused_deletions_do_not_lose_a_session_being_adopted() {
    let (manager, _dir) = manager();
    for round in 0..2000 {
        let mut racing = tokio::task::JoinSet::new();
        let adopted = Arc::new(AtomicBool::new(false));
        for _ in 0..3 {
            let (manager, adopted) = (Arc::clone(&manager), Arc::clone(&adopted));
            racing.spawn(async move {
                // One that comes earlier waits behind the adoption's claim;
                // this one comes as that hands the session over.
                while !manager.has_session(SID) && !adopted.load(Ordering::SeqCst) {
                    tokio::task::yield_now().await;
                }
                let claim = manager.claim_finished(SID).await;
                matches!(claim, Err(SessionError::NotFinished { .. }))
            });
        }
        let adopting = Arc::clone(&manager);
        racing.spawn(async move {
            let created = adopting.adopt_session(SID).await.unwrap();
            adopted.store(true, Ordering::SeqCst);
            created
        });
        while let Some(expected) = racing.join_next().await {
            assert!(expected.unwrap(), "round {round}");
        }
        assert!(manager.has_session(SID), "lost in round {round}");
        manager.forget_session(SID).await;
        assert!(!manager.has_session(SID), "round {round}");
    }
}

#[tokio::test]
async fn a_fork_that_fails_leaves_no_slot() {
    let (manager, dir) = manager();
    let meta = manager.store.read_meta(SID).unwrap();
    // A create or a fork holds this until it is over.
    let (sid, _creating) = manager.mint_session(&meta).await.unwrap();
    let held = matches!(manager.sessions_lock().get(&sid), Some(Slot::Creating(_)));
    assert!(held);
    let failed = manager
        .commit_fork(&sid, None, Err(SessionError::EmptyPrompt))
        .await;
    assert!(matches!(failed, Err(SessionError::EmptyPrompt)));
    assert!(!manager.sessions_lock().contains_key(&sid));
    assert!(!dir.path().join(SESSIONS_DIR).join(&sid).exists());
}
