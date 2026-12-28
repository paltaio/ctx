//! `antigravity models` and `antigravity usage`, each in a disposable
//! sandbox: the CLI alone reads the stored token, and it saves the new one
//! when it renews it.
//!
//! One command runs at a time per profile. Two at once could spend the same
//! refresh token, which works for one of them only. A login does not wait
//! for its turn, since it waits for a person; the number of logins tells
//! what belongs to an earlier one.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, SystemTime};

use serde_json::Value;
use tokio::task::spawn_blocking;
use tokio::time::{Instant, timeout};
use tokio_util::sync::CancellationToken;

use ctx_engine::{
    AuthStatus, EngineError, ExecSpec, LoginEnv, ModelInfo, Scaffold, UsageInfo, credentials_mtime,
    error_message, failed, now_unix_ms, run_scaffold,
};
use ctx_sandbox::{ExecHandle, ExecStream, Purpose, SandboxId};
use ctx_wire::profiles::ProfileKind;
use ctx_wire::wire::error_chain;

use crate::codex_text;

use super::login::scratch_state;
use super::{
    AUTH_KEY, BIN, ENGINE_ID, PROFILE_HOME, PROVIDER_DOMAINS, TOKEN_FILE, antigravity_env,
    login_status, remove_login,
};

/// The most time one command gets, the fetch of the binary and the start of
/// its sandbox included. Its turn behind another command comes on top.
const LIMIT: Duration = Duration::from_secs(30);

/// The least time a command needs. When the fetch of the binary leaves less,
/// no sandbox is started.
const LEAST: Duration = Duration::from_secs(5);

/// How long an answer or a failure is served again.
const WINDOW: Duration = Duration::from_mins(1);

/// The most output that is read.
const OUTPUT_MAX: usize = 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Command {
    Models,
    Usage,
}

impl Command {
    fn args(self) -> &'static [&'static str] {
        match self {
            Self::Models => &["models"],
            Self::Usage => &["usage", "--json"],
        }
    }
}

/// One command to run for a profile.
pub(super) struct Query {
    pub(super) env: LoginEnv,
    pub(super) command: Command,
    pub(super) profile_dir: PathBuf,
    /// The key of an env profile; a login profile has none.
    pub(super) api_key: Option<String>,
}

/// What the CLI printed, and when, in unix milliseconds.
#[derive(Debug, Clone)]
pub(super) struct Answer {
    stdout: String,
    at: i64,
}

/// The commands of every profile, by profile directory.
#[derive(Debug, Default)]
pub(super) struct Queries {
    profiles: Mutex<HashMap<PathBuf, Arc<Slot>>>,
    /// Locked while the binary is fetched: one download serves everyone.
    fetching: Arc<tokio::sync::Mutex<()>>,
}

#[derive(Debug, Default)]
struct Slot {
    /// Locked while a command runs for the profile.
    turn: tokio::sync::Mutex<()>,
    record: Mutex<Record>,
}

/// What is known about a profile. Never locked for longer than it takes to
/// look at a file.
#[derive(Debug, Default)]
struct Record {
    /// How many logins were accepted. Only good for telling whether there
    /// was one while the caller held the slot.
    logins: u64,
    /// The last outcome of each command.
    readings: Vec<Reading>,
}

#[derive(Debug)]
struct Reading {
    command: Command,
    at: Instant,
    login: Login,
    outcome: Result<Answer, String>,
}

/// What a reading belongs to: an env profile, or the token file as it was
/// written last.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Login {
    Env,
    File(Option<SystemTime>),
}

impl Reading {
    fn is_recent(&self) -> bool {
        self.at.elapsed() < WINDOW
    }
}

impl Slot {
    fn record(&self) -> MutexGuard<'_, Record> {
        self.record.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn is_in_use(self: &Arc<Self>) -> bool {
        Arc::strong_count(self) > 1 || self.record().readings.iter().any(Reading::is_recent)
    }

    /// Removes the login, unless one was accepted since there were `logins`.
    /// Returns how many there are.
    async fn remove_login(
        self: &Arc<Self>,
        profile_dir: &Path,
        logins: Option<u64>,
    ) -> Result<u64, EngineError> {
        let (slot, dir) = (Arc::clone(self), profile_dir.to_owned());
        let removal = spawn_blocking(move || {
            let record = slot.record();
            if logins.is_none_or(|logins| logins == record.logins) {
                remove_login(&dir)?;
            }
            Ok(record.logins)
        });
        removal
            .await
            .map_err(|_| failed("the removal of the login panicked"))?
    }
}

impl Record {
    /// The recent outcome of a command for a login. Older readings go.
    fn known(&mut self, command: Command, login: Login) -> Option<Result<Answer, EngineError>> {
        self.readings.retain(Reading::is_recent);
        self.readings
            .iter()
            .find(|r| r.command == command && r.login == login)
            .map(|known| known.outcome.clone().map_err(failed))
    }
}

impl Query {
    async fn login(&self) -> Login {
        match self.api_key {
            Some(_) => Login::Env,
            None => Login::File(credentials_mtime(&self.profile_dir.join(TOKEN_FILE)).await),
        }
    }

    /// Fails when the profile was deleted or has no login a command could
    /// use. Docker would create a deleted directory again, owned by root.
    pub(super) async fn check_profile(&self) -> Result<(), EngineError> {
        let dir = &self.profile_dir;
        if !tokio::fs::try_exists(dir).await.unwrap_or(false) {
            return Err(failed("the profile does not exist"));
        }
        if self.api_key.is_none() && login_status(dir).await? != AuthStatus::Authenticated {
            return Err(failed("the profile has no usable login; log it in first"));
        }
        Ok(())
    }

    /// The directory of the pinned binary, fetched when it is missing. The
    /// download has a limit of its own and goes on past [`LIMIT`], so a slow
    /// one still serves a later query.
    async fn binary(&self, fetching: Arc<tokio::sync::Mutex<()>>) -> Result<PathBuf, EngineError> {
        let fetch = async {
            let fetching = fetching.lock_owned().await;
            let env = self.env.clone();
            let download = async move {
                let _fetching = fetching;
                let fetched = env.binaries.ensure(ENGINE_ID, &env.version, |line| {
                    tracing::debug!(line, "query binary fetch");
                });
                env.cancel
                    .run_until_cancelled(fetched)
                    .await
                    .ok_or_else(|| failed("ctx is shutting down"))?
                    .map_err(|e| failed(error_chain(&e)))
            };
            self.env
                .tasks
                .spawn(download)
                .await
                .map_err(|_| failed("the antigravity download task panicked"))?
        };
        timeout(LIMIT, fetch).await.unwrap_or_else(|_| {
            Err(failed(format!(
                "the antigravity binary was not fetched within {}s; the download goes on",
                LIMIT.as_secs()
            )))
        })
    }

    /// Runs the command and returns what it printed. Sets `ran` once its
    /// process has started.
    async fn run(
        &self,
        binary_dir: &Path,
        limit: Duration,
        ran: &mut bool,
    ) -> Result<Answer, EngineError> {
        let kind = match self.api_key {
            Some(_) => ProfileKind::Env,
            None => ProfileKind::Oauth,
        };
        let scaffold = Scaffold {
            engine: ENGINE_ID,
            purpose: Purpose::Query,
            profile_mount: PROFILE_HOME,
            profile_dir: &self.profile_dir,
            binary_dir,
            domains: &PROVIDER_DOMAINS,
            state: Some(scratch_state(kind)),
            limit: Some(limit),
        };
        run_scaffold(&self.env, &scaffold, async |id, stop| {
            self.exec(id, stop, ran).await
        })
        .await
    }

    async fn exec(
        &self,
        id: &SandboxId,
        stop: &CancellationToken,
        ran: &mut bool,
    ) -> Result<Answer, EngineError> {
        let args = self.command.args();
        let key = self.api_key.iter();
        let spec = ExecSpec::Sandbox {
            argv: std::iter::once(&BIN)
                .chain(args)
                .map(|&arg| arg.to_owned())
                .collect(),
            env: antigravity_env()
                .into_iter()
                .chain(key.map(|key| (AUTH_KEY.to_owned(), key.clone())))
                .collect(),
            cwd: None,
            stdin: None,
            interactive: false,
            tty: false,
        };
        let stopped = || failed("the command was stopped");
        let mut handle = stop
            .run_until_cancelled(self.env.driver.exec(id, &spec))
            .await
            .ok_or_else(stopped)?
            .map_err(|e| failed(error_chain(&e)))?;
        *ran = true;
        let end = stop
            .run_until_cancelled(self.output(handle.as_mut()))
            .await
            .unwrap_or_else(|| Err(stopped()));
        match end {
            Ok((0, stdout, _)) => Ok(Answer {
                stdout,
                at: now_unix_ms(),
            }),
            Ok((code, _, stderr)) => Err(refusal(args[0], code, &stderr)),
            Err(e) => {
                handle.kill().await;
                Err(e)
            }
        }
    }

    /// The exit code of the process, its stdout and its stderr.
    async fn output(
        &self,
        handle: &mut dyn ExecHandle,
    ) -> Result<(i64, String, String), EngineError> {
        let broken = |e| failed(error_chain(&e));
        let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
        while let Some(chunk) = handle.next_chunk().await.map_err(broken)? {
            match chunk.stream {
                ExecStream::Stdout => stdout.extend_from_slice(&chunk.bytes),
                ExecStream::Stderr => stderr.extend_from_slice(&chunk.bytes),
            }
            if stdout.len() + stderr.len() > OUTPUT_MAX {
                return Err(failed(format!(
                    "antigravity {} printed more than {OUTPUT_MAX} bytes",
                    self.command.args()[0]
                )));
            }
        }
        let code = handle.wait().await.map_err(broken)?;
        let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
        Ok((code, text(&stdout), text(&stderr)))
    }
}

impl Queries {
    /// The outcome of a query: one from the last minute, or a new one.
    pub(super) async fn read(&self, query: Query) -> Result<Answer, EngineError> {
        let slot = self.slot(&query.profile_dir);
        {
            let _turn = slot.turn.lock().await;
            let login = query.login().await;
            if let Some(known) = slot.record().known(query.command, login) {
                return known;
            }
        }
        let fetching = Arc::clone(&self.fetching);
        // In its own task: a caller that goes away must not cut the removal
        // of the sandbox short, and the next one gets the answer.
        let tasks = query.env.tasks.clone();
        let run = tasks.spawn(async move {
            // The profile stays free during a download, which a logout does
            // not have to wait for.
            let started = Instant::now();
            let binary = query.binary(fetching).await?;
            let left = LIMIT.saturating_sub(started.elapsed());
            if left < LEAST {
                return Err(failed(
                    "the fetch of the antigravity binary left no time for the command; ask again",
                ));
            }

            let _turn = slot.turn.lock().await;
            let logins = slot.record().logins;
            // The wait can have been long enough for a logout or a deletion.
            query.check_profile().await?;
            let login = query.login().await;
            if let Some(known) = slot.record().known(query.command, login) {
                return known;
            }
            let mut ran = false;
            let result = query.run(&binary, left, &mut ran).await;
            if !ran {
                return result;
            }
            // An answer belongs to the token the command may have renewed.
            // A failure belongs to the one it began with: when another
            // process renewed that, the next call tries the new one.
            let login = if result.is_ok() {
                query.login().await
            } else {
                login
            };
            let mut record = slot.record();
            // Since a new login, the outcome is that of an earlier account.
            if record.logins == logins {
                record.readings.retain(|r| r.command != query.command);
                record.readings.push(Reading {
                    command: query.command,
                    at: Instant::now(),
                    login,
                    outcome: result.as_ref().map(Clone::clone).map_err(error_message),
                });
            }
            result
        });
        run.await
            .map_err(|_| failed("the antigravity query task panicked"))?
    }

    /// Removes the login of a profile, and again once no command runs: a
    /// running one can renew the token and save it. A login accepted
    /// meanwhile stays.
    pub(super) async fn log_out(&self, profile_dir: &Path) -> Result<(), EngineError> {
        let slot = self.slot(profile_dir);
        let logins = slot.remove_login(profile_dir, None).await?;
        let _turn = slot.turn.lock().await;
        slot.remove_login(profile_dir, Some(logins)).await?;
        Ok(())
    }

    /// Records a login the CLI has saved, unless a logout has removed it.
    /// Returns whether it is there.
    pub(super) fn accept_login(&self, profile_dir: &Path) -> bool {
        let slot = self.slot(profile_dir);
        let mut record = slot.record();
        let saved = profile_dir.join(TOKEN_FILE).exists();
        if saved {
            record.logins += 1;
            record.readings.clear();
        }
        saved
    }

    /// The profile's slot. Slots without a use or a recent reading go.
    fn slot(&self, profile_dir: &Path) -> Arc<Slot> {
        let mut profiles = self.profiles.lock().unwrap_or_else(PoisonError::into_inner);
        profiles.retain(|_, slot| slot.is_in_use());
        Arc::clone(profiles.entry(profile_dir.to_owned()).or_default())
    }
}

/// The error of a command that failed, from the first line that names one.
/// What a provider answered can follow it.
fn refusal(command: &str, code: i64, stderr: &str) -> EngineError {
    let cause = stderr
        .lines()
        .find_map(|line| line.trim().strip_prefix("Error: "));
    failed(match cause {
        Some(cause) if cause.contains("sign in") => format!(
            "antigravity {command} failed: the login is missing, expired or refused; log the \
             profile in again"
        ),
        Some(cause) => format!(
            "antigravity {command} failed (exit {code}): {}",
            codex_text::error_text(cause)
        ),
        None => format!("antigravity {command} failed (exit {code})"),
    })
}

/// Reads the listing: a line per model, its id and its name with a tab
/// between them.
pub(super) fn models(answer: &Answer) -> Result<Vec<ModelInfo>, EngineError> {
    let models: Vec<ModelInfo> = answer
        .stdout
        .lines()
        .filter_map(|line| line.split_once('\t'))
        .map(|(id, name)| (id.trim(), name.trim()))
        .filter(|(id, _)| !id.is_empty())
        .map(|(id, name)| ModelInfo {
            id: id.to_owned(),
            display_name: (!name.is_empty()).then(|| name.to_owned()),
        })
        .collect();
    if models.is_empty() {
        return Err(failed("antigravity models listed no model"));
    }
    Ok(models)
}

/// Reads the quota report: groups of models, each with a bucket per window
/// that holds the fraction left and the time it resets.
pub(super) fn usage(answer: &Answer) -> Result<UsageInfo, EngineError> {
    let report = serde_json::from_str::<Value>(&answer.stdout)
        .ok()
        .and_then(|mut report| report.pointer_mut("/command/data").map(Value::take))
        .filter(|data| data["groups"].is_array())
        .ok_or_else(|| failed("antigravity usage printed no quota report"))?;
    Ok(UsageInfo {
        detail: report,
        fetched_at: answer.at,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refusal_names_the_login_or_the_cause() {
        for (stderr, shown) in [
            (
                "Fetching available models...\nError: Please sign in to view available models. \
                 Launch the CLI without arguments to sign in.\n",
                "antigravity models failed: the login is missing, expired or refused; log the \
                 profile in again",
            ),
            (
                "Error: timed out waiting for available models\n",
                "antigravity models failed (exit 1): timed out waiting for available models",
            ),
            (
                "Error: unexpected status 500: <html>leaked</html>\n",
                "antigravity models failed (exit 1): unexpected status 500",
            ),
            (
                "E1227 1 a.go:1] leaked\n",
                "antigravity models failed (exit 1)",
            ),
        ] {
            assert_eq!(error_message(&refusal("models", 1, stderr)), shown);
        }
    }
}
