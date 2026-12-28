//! The consumer login: `antigravity acp --login` in a disposable sandbox.
//!
//! The CLI prints a link, reads the authorization code or the address of
//! the page the browser lands on, trades the code for a token, and exits.
//! Its error text goes on with the raw answer of the token endpoint in
//! lines of their own, so only the line that starts the error is shown.

use std::path::Path;

use tokio_util::sync::CancellationToken;

use ctx_engine::{
    AuthStatus, EngineError, ExecSpec, IoStep, LOGIN_SILENCE_TIMEOUT, LoginEnv, LoginInputs,
    LoginPromptDetail, LoginSink, Scaffold, ScratchState, SilenceDeadline, credentials_fresh,
    credentials_mtime, failed, run_scaffold,
};
use ctx_sandbox::{ExecHandle, ExecStream, Purpose, SandboxId};
use ctx_wire::profiles::ProfileKind;
use ctx_wire::wire::error_chain;

use crate::codex_text;
use crate::helpers::{drain_lines, verification_url};

use super::{
    BIN, ENGINE_ID, PROFILE_HOME, SHADOW, TOKEN_FILE, antigravity_env, login_status, settings_file,
};

/// The hosts a login may reach: the CLI trades the code there, and the
/// browser does the rest.
const AUTH_DOMAINS: [&str; 1] = ["oauth2.googleapis.com"];

/// How the link starts.
const LINK: &str = "https://accounts.google.com/";

/// What the operator is told beside the link.
const INSTRUCTIONS: &str =
    "Open the link, log in, then paste the code or the full address of the page you land on.";

/// How the lines start in which the CLI says why a login failed.
const REFUSALS: [&str; 3] = ["couldn't log in: ", "login cancelled: ", "Error: "];

/// The most a line may hold before its end arrives.
const LINE_MAX: usize = 1024 * 1024;

/// A shorter part of a pasted value is no secret.
const SECRET_MIN: usize = 6;

/// Runs one login flow end to end. `accept` is called once the CLI has saved
/// a usable login, and returns whether the file is still there: a logout can
/// have removed it.
#[doc(hidden)]
pub async fn run_login_flow(
    env: &LoginEnv,
    binary_dir: &Path,
    profile_dir: &Path,
    events: &LoginSink,
    input: &mut LoginInputs,
    cancel: &CancellationToken,
    accept: impl FnOnce() -> bool,
) -> Result<Option<String>, EngineError> {
    let scaffold = Scaffold {
        engine: ENGINE_ID,
        purpose: Purpose::Login,
        profile_mount: PROFILE_HOME,
        profile_dir,
        binary_dir,
        domains: &AUTH_DOMAINS,
        state: Some(scratch_state(ProfileKind::Oauth)),
        limit: None,
    };
    run_scaffold(env, &scaffold, async |id, stop| {
        login_exec(env, id, stop, profile_dir, events, input, cancel).await?;
        if accept() { Ok(None) } else { Err(no_login()) }
    })
    .await
}

/// The state a command outside a session runs on. The CLI replaces a
/// symlink that dangles with a file of its own, and no session could use
/// the profile afterwards.
pub(super) fn scratch_state(kind: ProfileKind) -> ScratchState {
    ScratchState {
        shadow: SHADOW,
        files: vec![settings_file(kind)],
    }
}

/// Runs the login process and judges its end: exit 0 with a new, usable
/// token file is success, and anything else fails.
async fn login_exec(
    env: &LoginEnv,
    id: &SandboxId,
    stop: &CancellationToken,
    profile_dir: &Path,
    events: &LoginSink,
    input: &mut LoginInputs,
    cancel: &CancellationToken,
) -> Result<(), EngineError> {
    let token_file = profile_dir.join(TOKEN_FILE);
    let snapshot = credentials_mtime(&token_file).await;
    let spec = ExecSpec::Sandbox {
        argv: [BIN, "acp", "--login"].map(str::to_owned).to_vec(),
        env: antigravity_env(),
        cwd: None,
        stdin: None,
        interactive: true,
        tty: false,
    };
    let mut handle = env
        .driver
        .exec(id, &spec)
        .await
        .map_err(|e| failed(error_chain(&e)))?;
    let end = tokio::select! {
        end = drive(handle.as_mut(), events, input, cancel) => end,
        () = stop.cancelled() => Err(failed("ctx is shutting down")),
    };
    let (code, refusal) = match end {
        Ok(end) => end,
        Err(e) => {
            handle.kill().await;
            return Err(e);
        }
    };
    if code != 0 {
        let cause = refusal.map(|line| format!(": {line}")).unwrap_or_default();
        return Err(failed(format!(
            "antigravity login failed (exit {code}){cause}"
        )));
    }
    if credentials_fresh(&token_file, snapshot).await
        && login_status(profile_dir).await? == AuthStatus::Authenticated
    {
        return Ok(());
    }
    Err(no_login())
}

fn no_login() -> EngineError {
    failed("antigravity login ended without an error but left no usable login")
}

/// Shows the link once, passes the pasted value on, and waits for the end.
/// Returns the exit code and the line that says why the login failed.
///
/// The process may stay silent for [`LOGIN_SILENCE_TIMEOUT`] while it owes
/// output: before the link, and after the pasted value.
async fn drive(
    handle: &mut dyn ExecHandle,
    events: &LoginSink,
    input: &mut LoginInputs,
    cancel: &CancellationToken,
) -> Result<(i64, Option<String>), EngineError> {
    let broken = |e| failed(error_chain(&e));
    // Apart, because a piece of one stream can arrive inside a line of the
    // other.
    let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
    let mut prompted = false;
    let mut pasted: Option<String> = None;
    let mut refusal: Option<String> = None;
    let mut deadline = SilenceDeadline::start();
    loop {
        let awaiting = prompted && pasted.is_none();
        let step = tokio::select! {
            () = cancel.cancelled() => IoStep::Cancelled,
            value = input.recv(), if awaiting => IoStep::Input(value),
            chunk = handle.next_chunk() => IoStep::Chunk(chunk.map_err(broken)?),
            () = deadline.expired(), if !awaiting => {
                return Err(failed(format!(
                    "antigravity login stalled: no engine output for {}s; the process was killed",
                    LOGIN_SILENCE_TIMEOUT.as_secs()
                )));
            }
        };
        let (ended, buf) = match step {
            // A closed input feed means the caller is gone.
            IoStep::Cancelled | IoStep::Input(None) => return Err(failed("login cancelled")),
            IoStep::Input(Some(value)) => {
                // The CLI ignores an empty line and says nothing.
                let value = value.trim();
                if !value.is_empty() {
                    let line = format!("{value}\n");
                    handle.write_stdin(line.as_bytes()).await.map_err(broken)?;
                    pasted = Some(value.to_owned());
                    deadline.reset();
                }
                continue;
            }
            IoStep::Chunk(Some(chunk)) => {
                deadline.reset();
                let buf = match chunk.stream {
                    ExecStream::Stdout => &mut stdout,
                    ExecStream::Stderr => &mut stderr,
                };
                buf.extend_from_slice(&chunk.bytes);
                (false, buf)
            }
            IoStep::Chunk(None) => {
                stdout.push(b'\n');
                stdout.append(&mut stderr);
                stdout.push(b'\n');
                (true, &mut stdout)
            }
        };
        for line in drain_lines(buf) {
            if !prompted && let Some(url) = login_link(&line) {
                events
                    .prompt(LoginPromptDetail {
                        url: Some(url),
                        user_code: None,
                        instructions: INSTRUCTIONS.to_owned(),
                    })
                    .await;
                prompted = true;
            }
            if refusal.is_none() && REFUSALS.iter().any(|start| line.starts_with(start)) {
                refusal = Some(match &pasted {
                    Some(value) if echoes(&line, value) => {
                        "the provider refused the pasted value".to_owned()
                    }
                    _ => codex_text::error_text(&line),
                });
            }
        }
        if ended {
            return Ok((handle.wait().await.map_err(broken)?, refusal));
        }
        if buf.len() > LINE_MAX {
            return Err(failed("antigravity login printed an endless line"));
        }
    }
}

fn login_link(line: &str) -> Option<String> {
    verification_url(&line[line.find(LINK)?..])
}

/// Whether a line repeats a part of the pasted value, which can be an
/// address with the code in its query.
fn echoes(line: &str, pasted: &str) -> bool {
    let decoded = pasted.replace("%2F", "/").replace("%2f", "/");
    [pasted, &decoded].into_iter().any(|value| {
        value
            .split(['?', '&', '='])
            .filter(|part| part.len() >= SECRET_MIN)
            .any(|part| line.contains(part))
    })
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use super::*;
    use crate::login_rig::{ScriptedLoginExec, login_channels};

    const BANNER: &str = "Open this link in a browser to log in with Google:\n\n  \
        https://accounts.google.com/o/oauth2/auth?access_type=offline&state=s1\n\n\
        Then paste the authorization code, or the full URL of the page you land on, and press \
        Enter:\n";

    fn exec(chunks: Vec<&'static str>, ends: bool, exit_code: i64) -> ScriptedLoginExec {
        ScriptedLoginExec {
            chunks: chunks
                .into_iter()
                .map(|text| (Duration::from_millis(1), text))
                .collect::<VecDeque<_>>(),
            eof_after_script: ends,
            exit_code,
            killed: Arc::new(AtomicBool::new(false)),
            due: None,
        }
    }

    /// Plays the chunks and returns the prompts beside the end.
    async fn play(chunks: Vec<&'static str>) -> (Vec<LoginPromptDetail>, (i64, Option<String>)) {
        let mut handle = exec(chunks, true, 1);
        let mut ch = login_channels();
        ch.input_tx
            .send("dummy-code-1".to_owned())
            .await
            .expect("the feed is open");
        let end = drive(&mut handle, &ch.sink, &mut ch.inputs, &ch.cancel)
            .await
            .expect("the script ends");
        let mut prompts = Vec::new();
        while let Ok(prompt) = ch.prompts.try_recv() {
            prompts.push(prompt);
        }
        (prompts, end)
    }

    #[tokio::test(start_paused = true)]
    async fn the_link_makes_one_prompt_wherever_the_output_is_cut() {
        let link = "https://accounts.google.com/o/oauth2/auth?access_type=offline&state=s1";
        for at in 0..=BANNER.len() {
            let (start, rest) = BANNER.split_at(at);
            let (prompts, _) = play(vec![start, rest, BANNER]).await;
            assert_eq!(prompts.len(), 1, "cut at {at}");
            assert_eq!(prompts[0].url.as_deref(), Some(link), "cut at {at}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_refusal_is_shown_without_the_answer_of_the_provider() {
        for (output, shown) in [
            (
                "\ncouldn't log in: token exchange failed: oauth2: \"invalid_grant\" \"Token has \
                 been expired or revoked.\"\n",
                Some(
                    "couldn't log in: token exchange failed: oauth2: \"invalid_grant\" \"Token \
                     has been expired or revoked.\"",
                ),
            ),
            (
                "\ncouldn't log in: token exchange failed: oauth2: cannot fetch token: 500 \
                 Internal Server Error\nResponse: <html>\nleaked refresh_token=RT\nError: leaked\n",
                Some(
                    "couldn't log in: token exchange failed: oauth2: cannot fetch token: 500 \
                     Internal Server Error",
                ),
            ),
            (
                "couldn't log in: the code dummy-code-1 is malformed",
                Some("the provider refused the pasted value"),
            ),
            ("E1227 23:36:54 1 server.go:407] state\n", None),
        ] {
            let (_, (code, refusal)) = play(vec![BANNER, output]).await;
            assert_eq!((code, refusal.as_deref()), (1, shown));
        }
    }

    #[test]
    fn a_code_inside_an_address_counts_as_repeated() {
        let address = "https://antigravity.google/oauth-callback?code=4%2F0AbCdEf&scope=email";
        assert!(echoes("bad code 4/0AbCdEf", address));
        assert!(echoes("bad code 4%2F0AbCdEf", address));
        assert!(!echoes("bad code for email", address));
    }

    #[tokio::test(start_paused = true)]
    async fn an_empty_line_is_not_passed_on() {
        let mut ch = login_channels();
        let mut handle = exec(vec![BANNER], false, 0);
        let killed = Arc::clone(&handle.killed);
        let (sink, input_tx, cancel) = (ch.sink.clone(), ch.input_tx.clone(), ch.cancel.clone());
        let flow = drive(&mut handle, &sink, &mut ch.inputs, &cancel);
        tokio::pin!(flow);
        input_tx.send("  \n".to_owned()).await.expect("open");
        // Still waiting for a value, so the silence does not count.
        let waited = tokio::time::timeout(LOGIN_SILENCE_TIMEOUT * 3, &mut flow).await;
        assert!(waited.is_err());
        input_tx.send("code".to_owned()).await.expect("open");
        let err = flow.await.expect_err("silent after the value").to_string();
        assert!(err.contains("no engine output for 120s"), "{err}");
        assert!(!killed.load(Ordering::SeqCst), "the caller kills");
    }
}
