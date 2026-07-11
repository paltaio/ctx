//! Session keepalive: a periodic task that keeps each logged-in claude
//! profile's rolling five-hour usage window running while the console is
//! up.
//!
//! The subscription window starts on the first message and counts down
//! from there; once it resets it stays idle until the next message. Each
//! poll reads every logged-in profile's OAuth usage report and, when a
//! profile has no active window, runs one minimal haiku turn on it to open
//! a fresh window, then tears the session down. The check keys on
//! `five_hour.resets_at`: a timestamp while a window is running, absent
//! when the countdown has not started.
//!
//! It lives here in the console process, not in the ctx library: it is a
//! consumer of the public `Ctx` API, not core session behaviour.

use std::path::{Path, PathBuf};
use std::time::Duration;

use ctx::wire::{Event, SessionState};
use ctx::{Ctx, Session, SessionSpec};
use serde_json::Value;

/// The one engine keepalive covers. The rolling five-hour window is a
/// claude subscription mechanic, so the loop polls claude profiles
/// only; profiles of other engines never enter it.
const ENGINE: &str = "claude";

/// The credential whose presence marks a claude profile logged in.
const CREDENTIALS_FILE: &str = ".credentials.json";

/// Model for the keepalive turn: the cheapest that still opens the
/// window.
const KEEPALIVE_MODEL: &str = "haiku";

/// The keepalive prompt. One short turn is all it takes to start the
/// countdown; the reply is discarded.
const KEEPALIVE_PROMPT: &str = "Respond with the single word: ok";

/// Ceiling on one keepalive turn, covering sandbox provisioning and the
/// haiku round-trip. A turn that outlives it is abandoned and the session
/// torn down.
const TURN_TIMEOUT: Duration = Duration::from_mins(4);

/// Spawns the keepalive loop. `interval` is the poll cadence; keeping it
/// above the usage cache window (5 minutes) avoids re-reading a stale
/// pre-open report and opening a second window needlessly.
pub fn spawn(ctx: Ctx, state_dir: PathBuf, interval: Duration) {
    let task = Keepalive {
        ctx,
        state_dir,
        interval,
    };
    tokio::spawn(task.run());
}

struct Keepalive {
    ctx: Ctx,
    state_dir: PathBuf,
    interval: Duration,
}

impl Keepalive {
    async fn run(self) {
        // The first tick fires immediately, so an idle window is opened at
        // startup rather than after one full interval.
        let mut ticker = tokio::time::interval(self.interval);
        loop {
            ticker.tick().await;
            if let Err(e) = self.tick().await {
                tracing::warn!(error = %e, "keepalive cycle failed");
            }
        }
    }

    /// One poll across every logged-in claude profile. A failure on one
    /// profile is logged and does not stop the others.
    async fn tick(&self) -> Result<(), String> {
        for name in eligible_profiles(&self.state_dir)? {
            if let Err(e) = self.keep_profile(&name).await {
                tracing::warn!(profile = %name, error = %e, "keepalive: profile cycle failed");
            }
        }
        Ok(())
    }

    /// Reads one profile's usage and opens its window when the countdown
    /// is not running. A stale access token counts: it means no turn has
    /// run recently, so the window is idle, and a turn renews the token in
    /// place while opening the window. Other read failures (rate limit,
    /// network) are not a trigger and are surfaced instead.
    async fn keep_profile(&self, profile: &str) -> Result<(), String> {
        let idle = match self.ctx.engine_usage(ENGINE, profile).await {
            Ok(usage) => !window_active(&usage.detail),
            Err(e) => {
                let message = e.to_string();
                if !is_stale(&message) {
                    return Err(format!("usage read failed: {message}"));
                }
                tracing::info!(
                    profile,
                    "keepalive: usage token stale; a turn will renew it"
                );
                true
            }
        };
        if !idle {
            return Ok(());
        }
        tracing::info!(
            profile,
            "keepalive: opening the five-hour window with a haiku turn"
        );
        let state = self.open_window(profile).await?;
        tracing::info!(profile, state, "keepalive: window opened");
        Ok(())
    }

    /// Runs one keepalive turn to open the profile's window, tearing the
    /// session and its sandbox down afterwards whatever the outcome.
    async fn open_window(&self, profile: &str) -> Result<&'static str, String> {
        let workspace = self.workspace()?;
        let spec = SessionSpec {
            engine: ENGINE.to_owned(),
            model: Some(KEEPALIVE_MODEL.to_owned()),
            effort: None,
            prompt: KEEPALIVE_PROMPT.to_owned(),
            profiles: [(ENGINE.to_owned(), profile.to_owned())].into(),
            workspace: Some(workspace),
            caps: None,
            policies: None,
            deltas: None,
            result_schema: None,
            egress_extra: None,
            system_prompt_extra: None,
            context: None,
        };
        let sess = self
            .ctx
            .create_session(spec)
            .await
            .map_err(|e| format!("session create failed: {e}"))?;
        let sid = sess.id().to_owned();
        let outcome = tokio::time::timeout(TURN_TIMEOUT, wait_terminal(&sess)).await;
        self.teardown(&sess, &sid).await;
        match outcome {
            Ok(result) => result,
            Err(_) => Err(format!("turn did not finish within {TURN_TIMEOUT:?}")),
        }
    }

    /// Kills the session (dropping its sandbox) and deletes it from the
    /// store so keepalive turns do not accumulate. Both are best effort.
    async fn teardown(&self, sess: &Session, sid: &str) {
        if let Err(e) = sess.kill().await {
            tracing::warn!(sid, error = %e, "keepalive: session kill failed");
        }
        if let Err(e) = self.ctx.delete_session(sid).await {
            tracing::warn!(sid, error = %e, "keepalive: session delete failed");
        }
    }

    /// An existing absolute directory to mount as the keepalive turn's
    /// workspace. ctx never creates it, so ensure it here.
    fn workspace(&self) -> Result<String, String> {
        let dir = self.state_dir.join("keepalive");
        std::fs::create_dir_all(&dir)
            .map_err(|e| format!("keepalive workspace {}: {e}", dir.display()))?;
        Ok(dir.to_string_lossy().into_owned())
    }
}

/// The profiles one poll covers: every logged-in claude profile, and
/// nothing from any other engine.
fn eligible_profiles(state_dir: &Path) -> Result<Vec<String>, String> {
    let profiles = ctx::profiles::list(state_dir, Some(ENGINE))
        .map_err(|e| format!("profile list failed: {e}"))?;
    Ok(profiles
        .into_iter()
        .filter(|(_, name)| logged_in(state_dir, name))
        .map(|(_, name)| name)
        .collect())
}

/// Whether the named claude profile has a credential to keep alive.
fn logged_in(state_dir: &Path, profile: &str) -> bool {
    ctx::profiles::profile(state_dir, ENGINE, profile)
        .is_ok_and(|p| p.dir.join(CREDENTIALS_FILE).is_file())
}

/// True when the usage report shows a running five-hour window, i.e.
/// `five_hour.resets_at` carries a timestamp. Absent or null means the
/// countdown has not started.
fn window_active(detail: &Value) -> bool {
    detail
        .get("five_hour")
        .and_then(|window| window.get("resets_at"))
        .is_some_and(|resets_at| !resets_at.is_null())
}

/// Whether a usage read failure is a stale access token, the one failure a
/// keepalive turn resolves by renewing the token in place. Matches the
/// adapter's stale message, the same signal the web quota chip keys on;
/// rate-limit and other failures do not carry it.
fn is_stale(message: &str) -> bool {
    message.contains("stale")
}

/// Consumes a session's events until it reaches a terminal state,
/// returning the state name or the failure reason.
async fn wait_terminal(sess: &Session) -> Result<&'static str, String> {
    let mut events = sess.events();
    while let Some(event) = events.next().await {
        if let Event::SessionState(change) = event {
            match change.state {
                SessionState::Completed => return Ok("completed"),
                SessionState::Failed => {
                    return Err(format!(
                        "session failed: {}",
                        change.reason.as_deref().unwrap_or("no reason")
                    ));
                }
                _ => {}
            }
        }
    }
    Err("event stream closed before the turn ended".to_owned())
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "tests unwrap on failure")]

    use super::{eligible_profiles, is_stale, window_active};
    use serde_json::json;

    #[test]
    fn only_logged_in_claude_profiles_are_eligible() {
        let state = tempfile::TempDir::new().unwrap();
        let dir = state.path();
        let claude = ctx::profiles::ensure(dir, "claude", "default").unwrap();
        std::fs::write(claude.dir.join(".credentials.json"), b"{}").unwrap();
        ctx::profiles::ensure(dir, "claude", "empty").unwrap();
        let codex = ctx::profiles::ensure(dir, "codex", "default").unwrap();
        std::fs::write(codex.dir.join("auth.json"), b"{}").unwrap();

        assert_eq!(eligible_profiles(dir).unwrap(), ["default"]);
    }

    #[test]
    fn a_stale_token_triggers_but_a_rate_limit_does_not() {
        assert!(is_stale(
            "usage request refused (401 Unauthorized); the access token is stale - run a turn or log in again"
        ));
        assert!(!is_stale("usage request answered 429 Too Many Requests"));
    }

    #[test]
    fn a_running_window_carries_a_reset_timestamp() {
        let detail = json!({
            "five_hour": { "utilization": 78.0, "resets_at": "2026-07-09T03:00:00+00:00" }
        });
        assert!(window_active(&detail));
    }

    #[test]
    fn an_idle_window_has_no_reset_and_is_inactive() {
        // No countdown running: resets_at null, the whole object absent,
        // or no report at all all read as idle.
        assert!(!window_active(&json!({
            "five_hour": { "utilization": 0.0, "resets_at": serde_json::Value::Null }
        })));
        assert!(!window_active(
            &json!({ "five_hour": serde_json::Value::Null })
        ));
        assert!(!window_active(&json!({})));
    }
}
