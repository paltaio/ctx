//! The idle-sandbox reaper: a session whose sandbox stays idle past the
//! window - no running turn, no blocking wait - has its container
//! destroyed. Nothing durable lives in a container, and the registry
//! provisions a fresh one when the next turn needs it.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use tokio::time::{Instant, MissedTickBehavior};
use tokio_util::sync::CancellationToken;

use crate::sandbox::SandboxRegistry;

use super::SessionManager;

/// Reaper tuning.
#[derive(Debug, Clone)]
pub struct ReaperConfig {
    /// How long a sandbox must stay idle before it is destroyed
    /// (`idle_sandbox_s`).
    pub idle_sandbox: Duration,
    /// How often bindings are checked for idleness.
    pub poll: Duration,
}

impl Default for ReaperConfig {
    fn default() -> Self {
        Self {
            idle_sandbox: Duration::from_mins(30),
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
        for (sid, _) in bindings {
            match manager.session_idle(&sid).await {
                Ok(true) => {
                    let since = *idle_since.entry(sid.clone()).or_insert(now);
                    if now.duration_since(since) >= config.idle_sandbox
                        && registry.destroy_session(&sid).await.is_ok()
                    {
                        idle_since.remove(&sid);
                    }
                }
                // Busy, or without a live task to vouch for it (an orphan
                // not yet adopted): never destroy what cannot be proven
                // idle.
                Ok(false) | Err(_) => {
                    idle_since.remove(&sid);
                }
            }
        }
    }
}
