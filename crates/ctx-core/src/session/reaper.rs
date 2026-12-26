//! The idle-sandbox reaper: a session whose sandbox stays idle past the
//! window - no running turn, no blocking wait - has its container
//! destroyed. Nothing durable lives in a container, and the registry
//! provisions a fresh one when the next turn needs it. The container that a
//! killed session still has goes at once.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use tokio::time::{Instant, MissedTickBehavior};
use tokio_util::sync::CancellationToken;

use ctx_sandbox::SandboxRegistry;

use super::SessionManager;

/// Reaper tuning.
#[derive(Debug, Clone)]
pub struct ReaperConfig {
    /// How long a sandbox must stay idle before it is destroyed
    /// (`idle_sandbox_s`).
    pub idle_sandbox: Duration,
    /// How long an orphan may stay unadopted before it is killed as
    /// `session.kill` would kill it (`orphan_ttl_s`). Absent, orphans are
    /// never destroyed. The clock is anchored at first observation and
    /// lives only in this process, re-armed from zero on every daemon
    /// start.
    pub orphan_ttl: Option<Duration>,
    /// How often bindings are checked for idleness.
    pub poll: Duration,
}

impl Default for ReaperConfig {
    fn default() -> Self {
        Self {
            idle_sandbox: Duration::from_mins(30),
            orphan_ttl: None,
            poll: Duration::from_secs(30),
        }
    }
}

/// A running reaper loop over one manager and registry.
pub struct IdleReaper {
    cancel: CancellationToken,
    handle: Option<tokio::task::JoinHandle<()>>,
}

impl IdleReaper {
    /// Starts the reaper over every binding in the registry.
    pub fn spawn(
        manager: Arc<SessionManager>,
        registry: Arc<SandboxRegistry>,
        config: ReaperConfig,
    ) -> Self {
        let cancel = CancellationToken::new();
        let token = cancel.clone();
        let handle = tokio::spawn(run(manager, registry, config, token));
        Self {
            cancel,
            handle: Some(handle),
        }
    }

    /// Stops the loop and waits for it to finish.
    pub async fn stop(mut self) {
        self.cancel.cancel();
        if let Some(handle) = self.handle.take() {
            let _ = handle.await;
        }
    }
}

impl Drop for IdleReaper {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

async fn run(
    manager: Arc<SessionManager>,
    registry: Arc<SandboxRegistry>,
    config: ReaperConfig,
    cancel: CancellationToken,
) {
    let mut idle_since: HashMap<String, Instant> = HashMap::new();
    let mut orphan_since: HashMap<String, Instant> = HashMap::new();
    let mut tick = tokio::time::interval(config.poll);
    tick.set_missed_tick_behavior(MissedTickBehavior::Skip);
    loop {
        tokio::select! {
            () = cancel.cancelled() => break,
            _ = tick.tick() => {}
        }
        let now = Instant::now();
        let bindings = registry.bindings();
        idle_since.retain(|sid, _| bindings.iter().any(|(bound, _)| bound == sid));
        orphan_since.retain(|sid, _| bindings.iter().any(|(bound, _)| bound == sid));
        for (sid, _) in bindings {
            // Nothing waits for the container of a killed session, whether
            // or not its task is still there.
            if manager.is_killed(&sid).await {
                idle_since.remove(&sid);
                orphan_since.remove(&sid);
                remove_killed(&registry, &sid).await;
                continue;
            }
            match manager.session_idle(&sid).await {
                Ok(true) => {
                    orphan_since.remove(&sid);
                    let since = *idle_since.entry(sid.clone()).or_insert(now);
                    if now.duration_since(since) >= config.idle_sandbox
                        && registry.destroy_session(&sid).await.is_ok()
                    {
                        idle_since.remove(&sid);
                    }
                }
                // A live task runs a turn or holds a blocking wait: busy,
                // never idle-reaped.
                Ok(false) => {
                    idle_since.remove(&sid);
                    orphan_since.remove(&sid);
                }
                // No live task vouches for this binding. It cannot be
                // idle-reaped, since idleness needs a live task; the
                // opt-in orphan-TTL backstop kills one still unadopted
                // past its window.
                Err(_) => {
                    idle_since.remove(&sid);
                    match config.orphan_ttl {
                        Some(ttl) => {
                            reap_lapsed_orphan(
                                &manager,
                                &registry,
                                &sid,
                                ttl,
                                now,
                                &mut orphan_since,
                            )
                            .await;
                        }
                        None => {
                            orphan_since.remove(&sid);
                        }
                    }
                }
            }
        }
    }
}

/// Removes the container of a killed session: its kill could not, or the
/// daemon died before it did. A failure leaves the binding, and the next
/// poll tries again.
async fn remove_killed(registry: &SandboxRegistry, sid: &str) {
    if let Err(e) = registry.destroy_session(sid).await {
        tracing::warn!(sid, error = %e, "container of a killed session not removed");
    }
}

/// Kills an orphan the operator's `orphan_ttl` has outlived, under the
/// single-winner claim. `orphan_since` anchors the clock at first
/// observation and is never reset while the session stays orphaned; a
/// session that stops being orphaned drops its entry. The claim-and-kill
/// runs only once the window lapses, and only [`SessionManager::reap_orphan`]
/// decides the winner: it kills only a session that no task runs, so an
/// embedder adoption that landed first cancels the kill.
async fn reap_lapsed_orphan(
    manager: &SessionManager,
    registry: &SandboxRegistry,
    sid: &str,
    ttl: Duration,
    now: Instant,
    orphan_since: &mut HashMap<String, Instant>,
) {
    // Adopted, killed, or no longer the store's: not an orphan to reap.
    // Drop the clock so a later re-orphaning restarts it.
    if !matches!(manager.is_orphaned(sid).await, Ok(true)) {
        orphan_since.remove(sid);
        return;
    }
    let since = *orphan_since.entry(sid.to_owned()).or_insert(now);
    if now.duration_since(since) < ttl {
        return;
    }
    let reason = format!("orphan_ttl_s lapsed after {}s unadopted", ttl.as_secs());
    match manager.reap_orphan(sid, &reason).await {
        // Claimed and killed: a later adopt reads the killed meta and fails
        // as killed.
        Ok(true) => {
            remove_killed(registry, sid).await;
            orphan_since.remove(sid);
        }
        // An embedder adoption won the claim; the session is live and no
        // longer an orphan.
        Ok(false) => {
            orphan_since.remove(sid);
        }
        Err(e) => {
            tracing::warn!(sid, error = %e, "orphan reap failed");
        }
    }
}
