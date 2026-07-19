//! Session keepalive: a periodic task that keeps each logged-in claude
//! profile's rolling five-hour usage window running while the console is
//! up.
//!
//! The subscription window starts on the first message and counts down
//! from there; once it resets it stays idle until the next message. Each
//! poll reads every logged-in profile's OAuth usage report and, when a
//! profile has no active window, runs one minimal haiku turn on it to open
//! a fresh window, then tears the session down. The check keys on
//! `five_hour.resets_at`: the window is active while that timestamp lies
//! in the future; an absent, null, elapsed, or unreadable value reads as
//! idle.
//!
//! It lives here in the console process, not in the ctx library: it is a
//! consumer of the public `Ctx` API, not core session behaviour.

use std::collections::{BTreeMap, HashMap};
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

/// Consecutive failed usage reads on one profile before keepalive stops
/// waiting for a readable report and runs the renewal turn anyway.
const ESCALATE_AFTER: u32 = 3;

/// Spawns the keepalive loop. `interval` is the poll cadence; keeping it
/// above the usage cache window (5 minutes) avoids re-reading a stale
/// pre-open report and opening a second window needlessly.
pub fn spawn(ctx: Ctx, state_dir: PathBuf, interval: Duration) {
    let task = Keepalive {
        ctx,
        state_dir,
        interval,
        failures: FailureCounts::default(),
    };
    tokio::spawn(task.run());
}

struct Keepalive {
    ctx: Ctx,
    state_dir: PathBuf,
    interval: Duration,
    failures: FailureCounts,
}

/// Consecutive usage-read failures per profile, keyed by name. A profile
/// whose report stays unreadable for [`ESCALATE_AFTER`] straight ticks
/// escalates to a renewal turn; a successful read or a stale-token
/// trigger clears its streak.
#[derive(Default)]
struct FailureCounts(HashMap<String, u32>);

impl FailureCounts {
    /// Records one failed read, returning whether the streak reached
    /// [`ESCALATE_AFTER`]. The streak resets when it does.
    fn record_failure(&mut self, profile: &str) -> bool {
        let count = self.0.entry(profile.to_owned()).or_insert(0);
        *count += 1;
        if *count >= ESCALATE_AFTER {
            self.0.remove(profile);
            true
        } else {
            false
        }
    }

    /// Clears the profile's streak.
    fn reset(&mut self, profile: &str) {
        self.0.remove(profile);
    }
}

impl Keepalive {
    async fn run(mut self) {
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
    async fn tick(&mut self) -> Result<(), String> {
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
    /// network) are not a trigger and are surfaced instead - until they
    /// persist: after [`ESCALATE_AFTER`] straight failed reads the turn
    /// runs anyway, since it renews the token and is harmless when a
    /// window is already open.
    async fn keep_profile(&mut self, profile: &str) -> Result<(), String> {
        let idle = match self.ctx.engine_usage(ENGINE, profile).await {
            Ok(usage) => {
                self.failures.reset(profile);
                !window_active(&usage.detail)
            }
            Err(e) => {
                let message = e.to_string();
                if is_stale(&message) {
                    self.failures.reset(profile);
                    tracing::info!(
                        profile,
                        "keepalive: usage token stale; a turn will renew it"
                    );
                } else if self.failures.record_failure(profile) {
                    tracing::info!(
                        profile,
                        count = ESCALATE_AFTER,
                        "keepalive: usage unreadable for consecutive polls; a turn will renew the token"
                    );
                } else {
                    return Err(format!("usage read failed: {message}"));
                }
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
            env: BTreeMap::new(),
            workspace: Some(workspace),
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

/// True when the usage report shows a running five-hour window: a
/// `five_hour.resets_at` timestamp still in the future. Absent or null
/// means the countdown has not started, and a timestamp in the past
/// means it has since lapsed; both read as idle. An unreadable timestamp
/// also reads as idle: the worst case is one spare turn per poll, while
/// reading it as active would silence keepalive for the profile entirely.
fn window_active(detail: &Value) -> bool {
    let Some(resets_at) = detail
        .get("five_hour")
        .and_then(|window| window.get("resets_at"))
        .filter(|value| !value.is_null())
    else {
        return false;
    };
    if let Some(reset) = resets_at.as_str().and_then(parse_rfc3339) {
        reset > now_unix_secs()
    } else {
        tracing::warn!(
            %resets_at,
            "keepalive: unreadable five_hour.resets_at; treating the window as idle"
        );
        false
    }
}

/// The current unix time in seconds.
fn now_unix_secs() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX))
}

/// Parses an RFC 3339 timestamp such as `2026-07-09T03:00:00+00:00` into
/// unix seconds. Fractional seconds are accepted and ignored; the offset
/// is `Z` (either case) or `+HH:MM`/`-HH:MM`.
fn parse_rfc3339(s: &str) -> Option<i64> {
    let b = s.as_bytes();
    if b.len() < 20
        || b[4] != b'-'
        || b[7] != b'-'
        || !matches!(b[10], b'T' | b't')
        || b[13] != b':'
        || b[16] != b':'
    {
        return None;
    }
    let year = digits(s.get(0..4)?)?;
    let month = digits(s.get(5..7)?)?;
    let day = digits(s.get(8..10)?)?;
    let hour = digits(s.get(11..13)?)?;
    let minute = digits(s.get(14..16)?)?;
    let second = digits(s.get(17..19)?)?;
    if !(1..=12).contains(&month)
        || !(1..=days_in_month(year, month)).contains(&day)
        || hour > 23
        || minute > 59
        || second > 60
    {
        return None;
    }
    let mut rest = s.get(19..)?;
    if let Some(fraction) = rest.strip_prefix('.') {
        let len = fraction.bytes().take_while(u8::is_ascii_digit).count();
        if len == 0 {
            return None;
        }
        rest = fraction.get(len..)?;
    }
    let offset = match *rest.as_bytes() {
        [b'Z' | b'z'] => 0,
        [sign @ (b'+' | b'-'), _, _, b':', _, _] => {
            let hours = digits(rest.get(1..3)?)?;
            let minutes = digits(rest.get(4..6)?)?;
            if hours > 23 || minutes > 59 {
                return None;
            }
            let magnitude = hours * 3600 + minutes * 60;
            if sign == b'+' { magnitude } else { -magnitude }
        }
        _ => return None,
    };
    let clock = hour * 3600 + minute * 60 + second;
    Some(days_from_civil(year, month, day) * 86_400 + clock - offset)
}

/// Folds a string of ASCII digits into a number; any other byte fails.
fn digits(s: &str) -> Option<i64> {
    if s.is_empty() {
        return None;
    }
    s.bytes().try_fold(0i64, |acc, b| {
        b.is_ascii_digit().then(|| acc * 10 + i64::from(b - b'0'))
    })
}

/// A proleptic Gregorian date to days since 1970-01-01 (Howard Hinnant's
/// `days_from_civil`).
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = if month > 2 { month - 3 } else { month + 9 };
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// The day count of a month in the proleptic Gregorian calendar. The
/// month must already be validated to lie in `1..=12`.
fn days_in_month(year: i64, month: i64) -> i64 {
    match month {
        2 => {
            if year % 4 == 0 && (year % 100 != 0 || year % 400 == 0) {
                29
            } else {
                28
            }
        }
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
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

    use super::{FailureCounts, eligible_profiles, is_stale, parse_rfc3339, window_active};
    use serde_json::json;

    #[test]
    fn the_third_straight_failure_escalates_and_clears_the_streak() {
        let mut failures = FailureCounts::default();
        assert!(!failures.record_failure("p"));
        assert!(!failures.record_failure("p"));
        assert!(failures.record_failure("p"));
        // The streak restarts after an escalation.
        assert!(!failures.record_failure("p"));
    }

    #[test]
    fn a_reset_clears_the_streak() {
        let mut failures = FailureCounts::default();
        failures.record_failure("p");
        failures.record_failure("p");
        failures.reset("p");
        assert!(!failures.record_failure("p"));
    }

    #[test]
    fn streaks_are_tracked_per_profile() {
        let mut failures = FailureCounts::default();
        failures.record_failure("a");
        failures.record_failure("a");
        assert!(!failures.record_failure("b"));
        assert!(failures.record_failure("a"));
    }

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
    fn a_future_reset_marks_the_window_active() {
        let detail = json!({
            "five_hour": { "utilization": 78.0, "resets_at": "2100-01-01T00:00:00+00:00" }
        });
        assert!(window_active(&detail));
        assert!(window_active(&json!({
            "five_hour": { "resets_at": "2100-01-01T00:00:00Z" }
        })));
    }

    #[test]
    fn an_elapsed_reset_marks_the_window_idle() {
        let detail = json!({
            "five_hour": { "utilization": 78.0, "resets_at": "2000-01-01T00:00:00+00:00" }
        });
        assert!(!window_active(&detail));
        assert!(!window_active(&json!({
            "five_hour": { "resets_at": "2000-01-01T00:00:00Z" }
        })));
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

    #[test]
    fn an_unreadable_reset_reads_as_idle() {
        assert!(!window_active(&json!({
            "five_hour": { "resets_at": "soon" }
        })));
        assert!(!window_active(&json!({
            "five_hour": { "resets_at": 1_783_566_000 }
        })));
    }

    #[test]
    fn parse_rfc3339_handles_offsets_and_fractions() {
        assert_eq!(parse_rfc3339("1970-01-01T00:00:00Z"), Some(0));
        assert_eq!(
            parse_rfc3339("2026-07-09T03:00:00+00:00"),
            Some(1_783_566_000)
        );
        assert_eq!(
            parse_rfc3339("2026-07-09T05:30:00+02:30"),
            Some(1_783_566_000)
        );
        assert_eq!(
            parse_rfc3339("2026-07-09T00:30:00-02:30"),
            Some(1_783_566_000)
        );
        assert_eq!(
            parse_rfc3339("2026-07-09T03:00:00.123456Z"),
            Some(1_783_566_000)
        );
        assert_eq!(parse_rfc3339("2024-02-29T12:30:45z"), Some(1_709_209_845));
    }

    #[test]
    fn parse_rfc3339_rejects_malformed_timestamps() {
        for bad in [
            "",
            "soon",
            "2026-07-09",
            "2026-07-09T03:00:00",
            "2026-13-01T00:00:00Z",
            "2023-02-29T00:00:00Z",
            "2026-07-09T24:00:00Z",
            "2026-07-09T03:00:00.Z",
            "2026-07-09T03:00:00+0200",
            "2026-07-09T03:00:00+02:0x",
            "2026-07-09T03:00:00Zx",
        ] {
            assert_eq!(parse_rfc3339(bad), None, "{bad}");
        }
    }
}
