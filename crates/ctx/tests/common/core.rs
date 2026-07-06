//! Shared scaffolding for tests driving a full fake core: the slow fake
//! turn and the root agent's helper-socket coordinates.

use std::path::PathBuf;
use std::time::Duration;

use ctx::Ctx;

/// One fake turn that idles long enough for helper calls.
pub(crate) const SLOW_SCRIPT: &str =
    "#sleep 1500\n{\"final\":\"done\"}\n{\"exit\":\"completed\"}\n";

const TOKEN_WAIT: Duration = Duration::from_secs(10);

/// The root agent's harness token, once the root agent exists.
pub(crate) async fn root_token(ctx: &Ctx, sid: &str) -> String {
    let deadline = tokio::time::Instant::now() + TOKEN_WAIT;
    loop {
        if let Some(token) = ctx.manager().agent_token(sid, "a1") {
            return token;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "the root token never appeared"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

pub(crate) fn harness_socket(ctx: &Ctx, sid: &str) -> PathBuf {
    ctx.store().run_dir(sid).unwrap().join("harness.sock")
}
