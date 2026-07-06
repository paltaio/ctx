//! A temp git workspace for loop tests: one commit holding a ledger
//! file.

use std::path::Path;

/// Runs git in the workspace with a fixed identity, panicking on
/// failure.
async fn git(dir: &Path, args: &[&str]) {
    let out = tokio::process::Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(["-c", "user.email=loop@test", "-c", "user.name=loop"])
        .args(args)
        .output()
        .await
        .unwrap();
    assert!(out.status.success(), "git {args:?} failed: {out:?}");
}

/// A fresh git repository whose single commit holds the ledger file.
pub(crate) async fn git_workspace(ledger: &str, content: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    tokio::fs::write(dir.path().join(ledger), content)
        .await
        .unwrap();
    git(dir.path(), &["init", "-q"]).await;
    git(dir.path(), &["add", ledger]).await;
    git(dir.path(), &["commit", "-q", "-m", "init"]).await;
    dir
}
