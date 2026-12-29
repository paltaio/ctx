//! What a session makes of a turn whose provider or network fails, on
//! every way an engine runs a turn. The streams are captures of the engine
//! against a failing provider. They play through the engine's own parser
//! and end as the engine did: with its exit code, or silent until the
//! stall timeout.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::sync::Arc;
use std::time::Duration;

use ctx::engine::claude::ClaudeParser;
use ctx::engine::codex::CodexEngine;
use ctx::engine::grok::GrokEngine;
use ctx::engine::{Engine, ExecSpec, ProfileAuth, StopCause, TurnEnd, TurnParser};
use ctx::harness::HarnessConfig;
use ctx::session::ManagerConfig;
use ctx::store::Store;
use ctx::wire::{
    AgentStatus, Caps, EngineDeathPolicy, Event, Policies, RateLimited, RateLimitedAction,
    SessionState,
};
use futures_util::future::join_all;
use serde::Deserialize;
use serde_json::Value;

#[path = "common/fake.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_fake;
#[path = "common/turn.rs"]
#[expect(dead_code, reason = "this binary uses only part of the scaffold")]
mod common_turn;

use common_fake::{
    EXIT_FAILED, EXIT_OK, NUDGE, Rig, ScriptEngine, create_spec, exit_lines, final_line, gate_line,
    interrupts, lines, overload_line, rate_limit_line, rig, rig_with, session_line, text_line,
    wait_state, wait_text, wait_until,
};

/// How long a turn may stay silent here: longer than a loaded machine takes
/// to start one.
const STALL: Duration = Duration::from_secs(3);

/// One way an engine runs a turn.
struct Drive {
    name: &'static str,
    /// The captures: one JSON object per case.
    faults: &'static str,
    /// Captures of refusals whose bodies hold [`BODY`] beside the error
    /// message and [`TOKEN`] in it: of a request, the compaction at the
    /// provider, the websocket, a child, and the refresh of the models,
    /// which only stderr reports.
    bodies: &'static str,
    /// Captures of resumes that find no usable conversation, when this
    /// drive supports resuming stored sessions.
    lookups: Option<&'static str>,
    /// The script of a turn that opens the conversation [`THREAD`] and
    /// goes on with `rest`.
    opened: fn(rest: &str) -> String,
    /// What `rest` is for a turn that answers.
    answered: &'static str,
    /// What `rest` is for a turn that fails with a text about a model whose
    /// name reads like a missing conversation.
    odd_failure: &'static str,
    /// Case name for a rate-limit wait that stalls, when the drive exposes one.
    stalled_limit: Option<&'static str>,
    /// Case name for an overload wait, when the drive exposes one.
    stalled_overload: Option<&'static str>,
    /// Checks logs on a turn that recovered and completed.
    check_completed: fn(&str, &[Event]),
    /// Checks logs on proxy refusal cases.
    check_proxy: fn(&str, &[Event]),
    /// Checks expected error and warning logs for each body-redaction case.
    check_body: fn(&str, &[Event]),
    /// An engine that parses its turns as this drive does.
    engine: fn(&[String]) -> Arc<ScriptEngine>,
    /// What the session makes of each case.
    expected: &'static [(End, &'static [&'static str])],
}

/// The engine's id of the conversation the tests resume.
const THREAD: &str = "01a2ab20-0000-7000-8000-000000000001";

const BODY: &str = "BODYMARKER";
const TOKEN: &str = "MARKERTOKEN";

/// How the session settles a turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum End {
    Completed,
    /// It waits for a rate, usage, or spend limit.
    Limited,
    /// It waits for a provider at capacity.
    Overloaded,
    /// An engine death, which the session resumes at once.
    Died,
    Terminal(StopCause),
}

const CODEX_LIMITS: &[&str] = &[
    "usage_reset_far",
    "usage_noreset",
    "quota",
    "credit",
    "org_spend",
    "proj_spend",
    "key_spend",
    "h429",
    "h429_ra",
    "s_rate",
    "slow503",
    // The compaction that a login profile gets runs at the provider, and
    // its errors have a prefix of their own.
    "compact_429",
    "compact_rate",
    // Codex is still waiting for a `Retry-After` as the turn stalls.
    "h429_ra_long",
    "h429_mid_long",
];

const CODEX_OVERLOADS: &[&str] = &[
    "overload503",
    "overload503_ra",
    "policycap",
    "e529",
    "compact_overload",
    "compact_529",
];

/// Failures that name no limit. Codex prints nothing while it waits for a
/// long `Retry-After` of a provider at capacity, so that case looks like a
/// silent provider.
const CODEX_DEATHS: &[&str] = &[
    "h429_then_model",
    "e503",
    "e500",
    "e401",
    "flex",
    "reset",
    "reset_mid",
    "silent",
    "overload503_ra_long",
    "proxy403",
    "refused",
    "nodns",
    "compact_503",
];

const CLAUDE_LIMITS: &[&str] = &["oauth_rejected", "x429", "x429_direct", "x429_stall"];
const CLAUDE_OVERLOADS: &[&str] = &["x529", "x529_direct", "x529_stall"];
const CLAUDE_DEATHS: &[&str] = &[
    "silent",
    "x500",
    "x401",
    "x400",
    "x404",
    "prompt_long",
    "proxy403",
    "refused",
    "nodns",
    "r429_then_500",
];

const GROK_OVERLOADS: &[&str] = &["b_503", "b_529"];

const GROK_DEATHS: &[&str] = &[
    "err400",
    "err401",
    "b_402",
    "b_403",
    "err429",
    "b_429_empty",
    "b_429_openai",
    "b_429_xai",
    "retry_deadline",
    "proxy403",
    "refused",
    "nodns",
    "silent",
];

const GROK_ACP_LIMITS: &[&str] = &["r429", "r429_stall"];

const GROK_ACP_OVERLOADS: &[&str] = &[
    "r503_retrying",
    "r503_failed",
    "r529_retrying",
    "r529_failed",
    "r429_then_503",
];

const GROK_ACP_DEATHS: &[&str] = &[
    "r500_retrying",
    "r500_failed",
    "r502_retrying",
    "r400",
    "r401",
    "r402",
    "r403",
    "r404",
    "ctxlen",
    "r429_then_400",
    "r503_then_400",
    "proxy403",
    "refused",
    "nodns",
    "silent",
];

const OPENCODE_RUN_LIMITS: &[&str] = &["e429", "e429_ra", "r429_stall", "r429_ra_long"];

const OPENCODE_RUN_OVERLOADS: &[&str] = &["e503", "e529", "r503_stall", "r529_stall"];

const OPENCODE_ACP_LIMITS: &[&str] = &[
    "e429",
    "e429_ra",
    "r429_stall",
    "r429_null_stall",
    "r429_ra_long",
];

const OPENCODE_ACP_OVERLOADS: &[&str] = &[
    "e503",
    "e529",
    "r503_stall",
    "r503_null_stall",
    "r529_stall",
    "r529_null_stall",
];

const ANTIGRAVITY_LIMITS: &[&str] = &["x429", "x429_quota", "x429_quota_noreset"];

const ANTIGRAVITY_DEATHS: &[&str] = &[
    "proxy403",
    "refused",
    "nodns",
    "reset",
    "reset_mid",
    "safety",
    "silent",
    "tool_then_401",
    "x400",
    "x401",
    "x403",
    "x404",
    "x500",
];

const OPENCODE_RUN_DEATHS: &[&str] = &[
    "e400",
    "e401",
    "e402",
    "e403",
    "e500",
    "r429_then_500",
    "r429_then_progress_stall",
    "proxy403",
    "refused",
    "nodns",
    "silent",
];

fn check_codex_completed(case: &str, events: &[Event]) {
    assert_eq!(logs(events, "error"), [""; 0], "codex {case}");
    let retries = logs(events, "warn");
    assert_eq!(
        retries,
        [
            "codex: Reconnecting... 1/5 (exceeded retry limit, last status: 429 Too \
             Many Requests)"
        ],
        "codex {case}",
    );
}

fn check_claude_completed(case: &str, events: &[Event]) {
    assert_eq!(logs(events, "error"), [""; 0], "claude {case}");
}

fn check_grok_completed(case: &str, events: &[Event]) {
    assert_eq!(logs(events, "error"), [""; 0], "grok {case}");
}

fn check_opencode_run_completed(case: &str, events: &[Event]) {
    assert_eq!(logs(events, "error"), [""; 0], "opencode run {case}");
    let warnings = logs(events, "warn");
    assert!(
        warnings.iter().any(|w| w.starts_with("opencode retry:")),
        "opencode run {case}: expected retry warning, got {warnings:?}"
    );
}

fn check_codex_proxy(case: &str, events: &[Event]) {
    let reason = "Connection failed: error sending request";
    let retries: Vec<String> = (1..=5)
        .map(|n| format!("codex: Reconnecting... {n}/5 ({reason})"))
        .collect();
    assert_eq!(logs(events, "warn"), retries, "codex {case}");
    assert_eq!(
        logs(events, "error"),
        [format!("codex turn failed: {reason}")],
        "codex {case}",
    );
}

fn check_claude_proxy(case: &str, events: &[Event]) {
    let expected = match case {
        "proxy403" => "ERR_PROXY_TUNNEL",
        "refused" => "ECONNREFUSED",
        "nodns" => "check your internet or DNS (EAI_AGAIN)",
        other => panic!("unexpected proxy case {other}"),
    };
    let errors = logs(events, "error");
    assert_eq!(errors.len(), 1, "claude {case}: {errors:?}");
    assert!(
        errors[0].contains(expected),
        "claude {case}: expected {expected} in {:?}",
        errors[0]
    );
}

fn check_grok_proxy(case: &str, events: &[Event]) {
    let errors = logs(events, "error");
    assert_eq!(errors.len(), 1, "grok {case}: {errors:?}");
    assert!(
        errors[0].contains("headless retry deadline"),
        "grok {case}: expected retry deadline in {:?}",
        errors[0]
    );
}

fn check_grok_acp_proxy(case: &str, events: &[Event]) {
    let expected = match case {
        "proxy403" => "proxy tunnel failed with status 403",
        "refused" => "Connection refused",
        // Only the retries before it name the lookup.
        "nodns" => "error sending request for url",
        other => panic!("unexpected grok ACP proxy case {other}"),
    };
    let errors = logs(events, "error");
    assert_eq!(errors.len(), 1, "grok ACP {case}: {errors:?}");
    assert!(
        errors[0].contains(expected),
        "grok ACP {case}: expected {expected} in {:?}",
        errors[0]
    );
}

/// The CLI tries again for as long as the turn lasts, so no error ends it.
fn check_opencode_lookup(events: &[Event]) {
    assert_eq!(logs(events, "error"), [""; 0]);
    let retries = logs(events, "warn");
    assert_eq!(retries.len(), 3, "{retries:?}");
    for retry in retries {
        assert!(
            retry.starts_with("opencode retry: provider.transport (attempt "),
            "{retry}"
        );
    }
}

fn check_opencode_run_proxy(case: &str, events: &[Event]) {
    if case == "nodns" {
        return check_opencode_lookup(events);
    }
    let expected = match case {
        "proxy403" => "Proxy tunnel failed with status 403",
        "refused" => "ECONNREFUSED",
        other => panic!("unexpected opencode run proxy case {other}"),
    };
    let errors = logs(events, "error");
    assert_eq!(errors.len(), 1, "opencode run {case}: {errors:?}");
    assert!(
        errors[0].contains(expected),
        "opencode run {case}: expected {expected} in {:?}",
        errors[0]
    );
}

fn check_opencode_acp_completed(case: &str, events: &[Event]) {
    assert_eq!(logs(events, "error"), [""; 0], "opencode acp {case}");
    let warnings = logs(events, "warn");
    assert!(
        warnings.iter().any(|w| w.starts_with("opencode retry:")),
        "opencode acp {case}: expected retry warning, got {warnings:?}"
    );
}

fn check_opencode_acp_proxy(case: &str, events: &[Event]) {
    if case == "nodns" {
        return check_opencode_lookup(events);
    }
    let expected = match case {
        "proxy403" => "Proxy tunnel failed with status 403",
        "refused" => "ECONNREFUSED",
        other => panic!("unexpected opencode acp proxy case {other}"),
    };
    let errors = logs(events, "error");
    assert_eq!(errors.len(), 1, "opencode acp {case}: {errors:?}");
    assert!(
        errors[0].contains(expected),
        "opencode acp {case}: expected {expected} in {:?}",
        errors[0]
    );
}

fn check_codex_body(case: &str, events: &[Event]) {
    let sentence = "see [redacted] now";
    let failure = match case {
        "b400" => format!("Bad field, {sentence}"),
        "b404" => format!("The model `x` does not exist, {sentence}"),
        "b401" => "unexpected status 401 Unauthorized".to_owned(),
        "b403html" => "unexpected status 403 Forbidden".to_owned(),
        "b503json" => "unexpected status 503 Service Unavailable".to_owned(),
        "b400html" | "b400detail" => "the provider's answer holds no error message".to_owned(),
        "bsrate" => format!("rate limit exceeded: {sentence}"),
        "bsother" => format!("stream disconnected before completion: {sentence}"),
        "bspend" | "bcontent" => sentence.to_owned(),
        "compact_json" | "compact_array" => {
            format!("Error running remote compact task: Bad field, {sentence}")
        }
        "compact_html" => "Error running remote compact task: unexpected status 503 \
                           Service Unavailable"
            .to_owned(),
        "websocket" | "child_json" | "child_html" | "refresh_json" | "refresh_html" => {
            String::new()
        }
        other => panic!("no text for {other}"),
    };
    let failures: Vec<String> = (!failure.is_empty())
        .then(|| format!("codex turn failed: {failure}"))
        .into_iter()
        .collect();
    assert_eq!(logs(events, "error"), failures, "codex {case}");
    let warning = match case {
        "websocket" => {
            "Falling back from WebSockets to HTTPS transport. unexpected status 403 \
             Forbidden"
        }
        "refresh_json" => "failed to refresh available models: unexpected status 401 Unauthorized",
        "refresh_html" => {
            "failed to refresh available models: unexpected status 503 Service Unavailable"
        }
        _ => return,
    };
    let warnings = logs(events, "warn");
    assert!(
        warnings.iter().any(|text| text.ends_with(warning)),
        "codex {case}: {warnings:#?}",
    );
}

fn check_claude_body(case: &str, events: &[Event]) {
    let expected = match case {
        "b400_json" => "claude turn failed: API Error: 400: Bad field, see [redacted] now",
        "b400_html" => "claude turn failed: API Error: 400",
        "b401_plain" => "claude turn failed: Failed to authenticate. API Error: 401",
        "b429_plain" => "claude turn failed: API Error: Request rejected (429)",
        "b500_html" | "b_retry_and_warn" => "claude turn failed: API Error: 500",
        "b529_plain" => "claude turn failed: API Error: 529",
        "b_child_tagged" => "claude subagent error: API Error: 500",
        other => panic!("no text for claude {other}"),
    };
    assert_eq!(logs(events, "error"), [expected], "claude {case}");
    if case == "b_retry_and_warn" {
        let warnings = logs(events, "warn");
        assert!(
            warnings
                .iter()
                .any(|w| w.contains("https://[redacted]@proxy.example/v1")),
            "claude {case}: expected redacted url warning, got {warnings:?}"
        );
    }
}

fn check_grok_body(case: &str, events: &[Event]) {
    let expected = match case {
        "b400_json" => {
            "grok turn failed: Internal error: API error (status 400 Bad Request): Bad field, see [redacted] now"
        }
        "b400_html" => "grok turn failed: Internal error: API error (status 400 Bad Request)",
        "b401_plain" => {
            "grok turn failed: Internal error: Unauthorized (401) from https://[redacted]@api.x.ai/v1/responses"
        }
        "b429_html" => "grok turn failed: the provider's answer holds no error message",
        "b429_json" => "grok turn failed: slow down, see [redacted] now",
        "b503_plain" => {
            "grok turn failed: Internal error: API error (status 503 Service Unavailable)"
        }
        "b529_html" => {
            "grok turn failed: Internal error: API error (status 529 <unknown status code>)"
        }
        "b_unknown_frame" => {
            "grok turn failed: Internal error: API error (status 500 Internal Server Error)"
        }
        other => panic!("no text for grok {other}"),
    };
    assert_eq!(logs(events, "error"), [expected], "grok {case}");
}

fn check_grok_acp_body(case: &str, events: &[Event]) {
    if case == "b_wake_fail" {
        assert_eq!(logs(events, "error"), [""; 0], "grok ACP {case}");
        let warnings = logs(events, "warn");
        assert!(
            warnings.iter().any(|w| w.contains("grok wake turn failed")),
            "grok ACP {case}: expected scrubbed wake failure warning, got {warnings:?}"
        );
        return;
    }
    let expected = match case {
        "b400_json" => {
            "grok turn failed: session/prompt failed: Internal error: API error (status 400 Bad Request): Bad field, see [redacted] now"
        }
        "b400_html" => {
            "grok turn failed: session/prompt failed: Internal error: API error (status 400 Bad Request)"
        }
        "b401_plain" => {
            "grok turn failed: session/prompt failed: Internal error: Unauthorized (401) from https://[redacted]@api.x.ai/v1/responses"
        }
        "b429_json" => {
            "grok turn failed: session/prompt failed: Rate limited: API error (status 429 Too Many Requests): slow down, see [redacted] now"
        }
        "b503_plain" => {
            "grok turn failed: session/prompt failed: Internal error: API error (status 503 Service Unavailable)"
        }
        "b_unknown_frame" => {
            "grok turn failed: session/prompt failed: Internal error: API error (status 500 Internal Server Error)"
        }
        other => panic!("no text for grok ACP {other}"),
    };
    assert_eq!(logs(events, "error"), [expected], "grok ACP {case}");
}

fn check_opencode_run_body(case: &str, events: &[Event]) {
    let expected = match case {
        "b400_json" => {
            "opencode turn failed: provider.invalid-request: Bad field, see [redacted] now (status 400)"
        }
        "b400_html" => {
            "opencode turn failed: provider.invalid-request: the provider's answer holds no error message (status 400)"
        }
        "b401_userinfo" => {
            "opencode turn failed: provider.auth: GET https://[redacted]@openrouter.ai/api/v1 failed: 401 Unauthorized (status 401)"
        }
        "b429_retry_and_error" => {
            "opencode turn failed: provider.rate-limit: Rate limited, see [redacted] now (status 429)"
        }
        "b_stderr_and_unknown" => {
            "opencode turn failed: provider.internal: HTTP 500 Internal Server Error (status 500)"
        }
        other => panic!("no text for opencode run {other}"),
    };
    assert_eq!(logs(events, "error"), [expected], "opencode run {case}");
    if case == "b401_userinfo" {
        let warnings = logs(events, "warn");
        assert!(
            warnings.contains(&"opencode stderr: Authorization: Bearer [redacted]"),
            "opencode run {case}: expected scrubbed stderr, got {warnings:?}"
        );
    }
    if case == "b429_retry_and_error" {
        let warnings = logs(events, "warn");
        assert_eq!(
            warnings,
            ["opencode retry: provider.rate-limit (attempt 2, next 1798167446549, status 429)"],
            "opencode run {case}"
        );
    }
    if case == "b_stderr_and_unknown" {
        let warnings = logs(events, "warn");
        assert!(
            warnings.contains(&"opencode stderr: unexpected status 500 Internal Server Error"),
            "opencode run {case}: expected scrubbed stderr, got {warnings:?}"
        );
    }
}

fn check_opencode_acp_body(case: &str, events: &[Event]) {
    if case == "b_stderr_500" {
        let warnings = logs(events, "warn");
        assert!(
            warnings.contains(&"opencode stderr: unexpected status 500 Internal Server Error"),
            "opencode acp {case}: expected scrubbed stderr, got {warnings:?}"
        );
        return;
    }
    if case == "b_stderr_auth" {
        let warnings = logs(events, "warn");
        assert!(
            warnings.contains(&"opencode stderr: Authorization: Bearer [redacted]"),
            "opencode acp {case}: expected scrubbed auth header, got {warnings:?}"
        );
        return;
    }
    let expected = match case {
        "b400_rpc_and_child" => {
            "opencode turn failed: provider.invalid-request: Bad field, see [redacted] now (status 400)"
        }
        "b429_retry_and_error" => {
            "opencode turn failed: provider.rate-limit: Rate limited, see [redacted] now (status 429)"
        }
        "b_unknown_frame" => {
            "opencode turn failed: provider.internal: HTTP 500 Internal Server Error (status 500)"
        }
        other => panic!("no text for opencode acp {other}"),
    };
    assert_eq!(logs(events, "error"), [expected], "opencode acp {case}");
    if case == "b429_retry_and_error" {
        let warnings = logs(events, "warn");
        assert_eq!(
            warnings,
            [
                "opencode retry: provider.rate-limit (attempt 2, next 2026-12-25T03:39:04.864Z, status 429)"
            ],
            "opencode acp {case}"
        );
    }
}

/// The CLI retries without a word, and a subagent's failure is only in its
/// log.
fn check_antigravity_completed(case: &str, events: &[Event]) {
    for level in ["error", "warn"] {
        assert_eq!(logs(events, level), [""; 0], "antigravity acp {case}");
    }
}

fn check_antigravity_proxy(case: &str, events: &[Event]) {
    let expected = match case {
        "proxy403" => "Forbidden",
        "refused" | "nodns" => "There was a network issue connecting to the server",
        other => panic!("unexpected antigravity proxy case {other}"),
    };
    let errors = logs(events, "error");
    assert_eq!(errors.len(), 1, "antigravity acp {case}: {errors:?}");
    assert!(
        errors[0].contains(expected),
        "antigravity acp {case}: {errors:?}"
    );
}

fn check_antigravity_body(case: &str, events: &[Event]) {
    let expected = match case {
        "b400_json" => "Error 400 INVALID_ARGUMENT: Bad field, see [redacted] now",
        "b429_json" => "Error 429 RESOURCE_EXHAUSTED: Rate limited, see [redacted] now",
        "b500_html" => "Error 500: the provider's answer holds no error message",
        "b502_plain" => "Error 502: the provider's answer holds no error message",
        "b_rpc" => "session/new was refused: provider said",
        "b_unknown_frame" => "ended without a metered answer",
        other => panic!("no text for antigravity acp {other}"),
    };
    let expected = format!("antigravity turn failed: {expected}");
    assert_eq!(logs(events, "error"), [expected], "antigravity acp {case}");
}

fn claude_engine(scripts: &[String]) -> Arc<ScriptEngine> {
    ScriptEngine::claude_parsed(200_000, scripts)
}

const DRIVES: &[Drive] = &[
    Drive {
        name: "codex exec",
        faults: "codex/provider-faults/exec.jsonl",
        bodies: "codex/provider-faults/exec-bodies.jsonl",
        lookups: Some("codex/lookups/exec.jsonl"),
        opened: |rest| {
            format!(
                r#"{{"type":"thread.started","thread_id":"{THREAD}"}}
{{"type":"turn.started"}}
{rest}
"#
            )
        },
        answered: r#"{"type":"item.completed","item":{"id":"item_0","type":"agent_message","text":"done"}}
{"type":"turn.completed","usage":{"input_tokens":10,"output_tokens":2}}"#,
        odd_failure: r#"{"type":"error","message":"The model `thread-9` does not exist"}
{"type":"turn.failed","error":{"message":"The model `thread-9` does not exist"}}
#exit 1"#,
        stalled_limit: Some("h429_ra_long"),
        stalled_overload: Some("overload503_ra"),
        check_completed: check_codex_completed,
        check_proxy: check_codex_proxy,
        check_body: check_codex_body,
        engine: ScriptEngine::codex_parsed,
        expected: &[
            (End::Completed, &["h429_recovers"]),
            (End::Limited, CODEX_LIMITS),
            (End::Overloaded, CODEX_OVERLOADS),
            // The gateway words this limit itself, and exec sends no type.
            (End::Died, &["usage_spend"]),
            (End::Died, CODEX_DEATHS),
        ],
    },
    Drive {
        name: "codex app-server",
        faults: "codex/provider-faults/app-server.jsonl",
        bodies: "codex/provider-faults/app-server-bodies.jsonl",
        lookups: Some("codex/lookups/app-server.jsonl"),
        opened: |rest| {
            format!(
                r#"{{"id":2,"result":{{"thread":{{"id":"{THREAD}"}}}}}}
{{"id":3,"result":{{"turn":{{"id":"tu-1"}}}}}}
{rest}
"#
            )
        },
        answered: r#"{"method":"item/completed","params":{"item":{"type":"agentMessage","id":"m-1","text":"done"}}}
{"method":"turn/completed","params":{"turn":{"id":"tu-1","status":"completed"}}}"#,
        odd_failure: r#"{"method":"turn/completed","params":{"turn":{"id":"tu-1","status":"failed","error":{"message":"The model `thread-9` does not exist","codexErrorInfo":"modelNotFound"}}}}"#,
        stalled_limit: Some("h429_ra_long"),
        stalled_overload: Some("overload503_ra"),
        check_completed: check_codex_completed,
        check_proxy: check_codex_proxy,
        check_body: check_codex_body,
        engine: ScriptEngine::app_server,
        expected: &[
            (End::Completed, &["h429_recovers"]),
            (End::Limited, &["usage_spend"]),
            (End::Limited, CODEX_LIMITS),
            (End::Overloaded, CODEX_OVERLOADS),
            (End::Died, CODEX_DEATHS),
        ],
    },
    Drive {
        name: "claude",
        faults: "claude/provider-faults/exec.jsonl",
        bodies: "claude/provider-faults/exec-bodies.jsonl",
        lookups: Some("claude/lookups/exec.jsonl"),
        opened: |rest| {
            format!(
                r#"{{"type":"system","subtype":"init","model":"claude-haiku-4-5-20251001","claude_code_version":"2.1.358","session_id":"{THREAD}"}}
{rest}
"#
            )
        },
        answered: r#"{"type":"assistant","message":{"id":"m-1","model":"claude-haiku-4-5-20251001","role":"assistant","content":[{"type":"text","text":"done"}]}}
{"type":"result","subtype":"success","is_error":false,"num_turns":1,"result":"done","session_id":"01a2ab20-0000-7000-8000-000000000001","total_cost_usd":0.01,"modelUsage":{"claude-haiku-4-5-20251001":{"inputTokens":10,"outputTokens":2,"cacheReadInputTokens":0,"cacheCreationInputTokens":0,"contextWindow":200000}}}"#,
        odd_failure: r#"{"type":"result","subtype":"error_during_execution","is_error":true,"num_turns":0,"session_id":"01a2ab20-0000-7000-8000-000000000001","errors":["No conversation found with session ID: 01a2ab20-0000-7000-8000-000000000001"]}
#exit 1"#,
        stalled_limit: Some("x429_stall"),
        stalled_overload: Some("x529_stall"),
        check_completed: check_claude_completed,
        check_proxy: check_claude_proxy,
        check_body: check_claude_body,
        engine: claude_engine,
        expected: &[
            (End::Completed, &["r429", "r529", "cut"]),
            (End::Terminal(StopCause::EmptyReply), &["empty"]),
            (End::Limited, CLAUDE_LIMITS),
            (End::Overloaded, CLAUDE_OVERLOADS),
            (End::Died, CLAUDE_DEATHS),
        ],
    },
    Drive {
        name: "grok exec",
        faults: "grok/provider-faults/exec.jsonl",
        bodies: "grok/provider-faults/exec-bodies.jsonl",
        lookups: Some("grok/lookups/exec.jsonl"),
        opened: |rest| {
            format!(
                r#"{{"type":"available_commands","tools":["run_terminal_command"],"commands":[]}}
{rest}
"#
            )
        },
        answered: r#"{"type":"text","data":"done"}
{"type":"end","stopReason":"end_turn","sessionId":"01a2ab20-0000-7000-8000-000000000001","usage":{"input_tokens":10,"cache_read_input_tokens":0,"cache_creation_input_tokens":0,"output_tokens":2},"total_cost_usd":0.001}"#,
        odd_failure: r#"{"type":"error","message":"No session found with ID: 01a2ab20-0000-7000-8000-000000000001"}
#exit 1"#,
        stalled_limit: None,
        stalled_overload: Some("b_503"),
        check_completed: check_grok_completed,
        check_proxy: check_grok_proxy,
        check_body: check_grok_body,
        engine: ScriptEngine::grok_parsed,
        expected: &[
            (End::Completed, &["err503_once", "reset_midstream"]),
            (End::Overloaded, GROK_OVERLOADS),
            (End::Died, GROK_DEATHS),
        ],
    },
    Drive {
        name: "grok ACP",
        faults: "grok/provider-faults/acp.jsonl",
        bodies: "grok/provider-faults/acp-bodies.jsonl",
        lookups: None,
        opened: |rest| {
            format!(
                r#"{{"jsonrpc":"2.0","id":1,"result":{{"protocolVersion":1}}}}
{{"jsonrpc":"2.0","id":2,"result":{{"sessionId":"{THREAD}"}}}}
{rest}
"#
            )
        },
        answered: r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"01a2ab20-0000-7000-8000-000000000001","update":{"sessionUpdate":"agent_message_chunk","content":{"type":"text","text":"done"}}}}
{"jsonrpc":"2.0","id":4,"result":{"stopReason":"end_turn","_meta":{"sessionId":"01a2ab20-0000-7000-8000-000000000001","inputTokens":10,"usage":{"inputTokens":10,"outputTokens":2,"costUsdTicks":100}}}}"#,
        odd_failure: "",
        stalled_limit: Some("r429_stall"),
        stalled_overload: Some("r503_retrying"),
        check_completed: check_grok_completed,
        check_proxy: check_grok_acp_proxy,
        check_body: check_grok_acp_body,
        engine: ScriptEngine::grok_acp,
        expected: &[
            (
                End::Completed,
                &["r429_once", "rreset", "rstall", "rheaders"],
            ),
            (End::Limited, GROK_ACP_LIMITS),
            (End::Overloaded, GROK_ACP_OVERLOADS),
            (End::Died, GROK_ACP_DEATHS),
        ],
    },
    Drive {
        name: "opencode run",
        faults: "opencode/provider-faults/run.jsonl",
        bodies: "opencode/provider-faults/run-bodies.jsonl",
        lookups: Some("opencode/lookups/run.jsonl"),
        opened: |rest| {
            format!(
                r#"{{"type":"step_start","timestamp":1,"sessionID":"{THREAD}","part":{{"id":"prt_1","type":"step-start"}}}}
{rest}
"#
            )
        },
        answered: r#"{"type":"text","timestamp":2,"sessionID":"01a2ab20-0000-7000-8000-000000000001","part":{"id":"prt_2","type":"text","text":"done"}}
{"type":"step_finish","timestamp":3,"sessionID":"01a2ab20-0000-7000-8000-000000000001","part":{"id":"prt_3","type":"step-finish","reason":"stop","cost":0.0001,"tokens":{"input":10,"output":2,"reasoning":0,"cache":{"read":0,"write":0}}}}"#,
        odd_failure: "#stderr CTX_OPENCODE_SESSION_NOT_FOUND\n#exit 66",
        stalled_limit: Some("r429_stall"),
        stalled_overload: Some("r503_stall"),
        check_completed: check_opencode_run_completed,
        check_proxy: check_opencode_run_proxy,
        check_body: check_opencode_run_body,
        engine: ScriptEngine::opencode_parsed,
        expected: &[
            (End::Completed, &["r429_then_ok", "r503_then_ok"]),
            (End::Limited, OPENCODE_RUN_LIMITS),
            (End::Overloaded, OPENCODE_RUN_OVERLOADS),
            (End::Died, OPENCODE_RUN_DEATHS),
        ],
    },
    Drive {
        name: "opencode acp",
        faults: "opencode/provider-faults/acp.jsonl",
        bodies: "opencode/provider-faults/acp-bodies.jsonl",
        lookups: Some("opencode/lookups/acp.jsonl"),
        opened: |rest| {
            format!(
                r#"{{"jsonrpc":"2.0","id":1,"result":{{"protocolVersion":1}}}}
{{"jsonrpc":"2.0","id":2,"result":{{"sessionId":"{THREAD}"}}}}
{{"jsonrpc":"2.0","method":"session/update","params":{{"sessionId":"{THREAD}","update":{{"sessionUpdate":"available_commands_update","availableCommands":[{{"name":"ctx-turn-hold","description":"2"}}]}}}}}}
{{"jsonrpc":"2.0","id":3,"result":{{"configOptions":[]}}}}
{{"jsonrpc":"2.0","id":5,"error":{{"code":-32603,"message":"Internal error: {{\"queued\":0,\"owed\":0,\"dropped\":0}}","data":{{"service":"command","errorName":"CommandExecutionError"}}}}}}
{rest}
"#
            )
        },
        answered: r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"01a2ab20-0000-7000-8000-000000000001","update":{"sessionUpdate":"agent_message_chunk","messageId":"m1","content":{"type":"text","text":"done"}}}}
{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"01a2ab20-0000-7000-8000-000000000001","update":{"sessionUpdate":"usage_update","used":12,"size":1047576,"cost":{"amount":0.0001,"currency":"USD"}}}}
{"jsonrpc":"2.0","id":6,"result":{"stopReason":"end_turn","usage":{"inputTokens":10,"outputTokens":2,"totalTokens":12}}}
{"jsonrpc":"2.0","id":100,"result":{"outcome":"promptRequired","reason":"noRunningTurn"}}
{"jsonrpc":"2.0","id":101,"error":{"code":-32603,"message":"Internal error: {\"queued\":0,\"owed\":0,\"dropped\":0}","data":{"service":"command","errorName":"CommandExecutionError"}}}"#,
        odd_failure: r#"{"jsonrpc":"2.0","id":6,"error":{"code":-32602,"message":"Invalid params: session not found: 01a2ab20-0000-7000-8000-000000000001","data":{}}}"#,
        stalled_limit: Some("r429_stall"),
        stalled_overload: Some("r503_stall"),
        check_completed: check_opencode_acp_completed,
        check_proxy: check_opencode_acp_proxy,
        check_body: check_opencode_acp_body,
        engine: ScriptEngine::opencode_acp,
        expected: &[
            (End::Completed, &["r429_then_ok", "r503_then_ok"]),
            (End::Limited, OPENCODE_ACP_LIMITS),
            (End::Overloaded, OPENCODE_ACP_OVERLOADS),
            (End::Died, OPENCODE_RUN_DEATHS),
        ],
    },
    Drive {
        name: "antigravity acp",
        faults: "antigravity/provider-faults/acp.jsonl",
        bodies: "antigravity/provider-faults/acp-bodies.jsonl",
        lookups: Some("antigravity/lookups/acp.jsonl"),
        opened: |rest| {
            format!(
                r#"{{"jsonrpc":"2.0","id":1,"result":{{"protocolVersion":1}}}}
{{"jsonrpc":"2.0","id":2,"result":{{"sessionId":"{THREAD}"}}}}
{{"jsonrpc":"2.0","id":3,"result":{{"sessionId":"{THREAD}"}}}}
{{"jsonrpc":"2.0","id":5,"result":{{"configOptions":[]}}}}
{rest}
"#
            )
        },
        answered: r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"01a2ab20-0000-7000-8000-000000000001","update":{"sessionUpdate":"agent_message_chunk","messageId":"step-1","content":{"type":"text","text":"done"}}}}
{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"01a2ab20-0000-7000-8000-000000000001","update":{"sessionUpdate":"usage_update","used":12,"size":1048576,"_meta":{"antigravity":{"turnUsage":{"inputTokens":10,"outputTokens":2,"totalTokens":12}}}}}}
{"jsonrpc":"2.0","id":7,"result":{"stopReason":"end_turn","usage":{"inputTokens":10,"outputTokens":2,"totalTokens":12}}}"#,
        odd_failure: r#"{"jsonrpc":"2.0","id":7,"error":{"code":-32002,"message":"Session not found: 01a2ab20-0000-7000-8000-000000000001"}}"#,
        stalled_limit: None,
        stalled_overload: None,
        check_completed: check_antigravity_completed,
        check_proxy: check_antigravity_proxy,
        check_body: check_antigravity_body,
        engine: ScriptEngine::antigravity_acp,
        expected: &[
            (End::Completed, &["child_429_then_ok", "x503_then_ok"]),
            (End::Limited, ANTIGRAVITY_LIMITS),
            (End::Overloaded, &["x503", "x529"]),
            (End::Died, ANTIGRAVITY_DEATHS),
        ],
    },
];

/// One captured turn.
#[derive(Deserialize)]
struct Fault {
    case: String,
    /// The exit code; `None` when the engine was still waiting.
    exit: Option<i32>,
    stream: Vec<Value>,
    #[serde(default)]
    stderr: Vec<String>,
}

impl Fault {
    /// The turn as a script of the fake engine.
    fn script(&self) -> String {
        let mut script = String::new();
        for line in &self.stream {
            writeln!(script, "{line}").unwrap();
        }
        for line in &self.stderr {
            writeln!(script, "#stderr {line}").unwrap();
        }
        match self.exit {
            Some(code) => writeln!(script, "#exit {code}").unwrap(),
            None => script.push_str("#sleep 600000\n"),
        }
        script
    }
}

fn faults(path: &str) -> BTreeMap<String, Fault> {
    let text = fs::read_to_string(common_turn::fixture_path(".", path)).unwrap();
    text.lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .map(|fault: Fault| (fault.case.clone(), fault))
        .collect()
}

fn policies() -> Policies {
    Policies {
        engine_death: Some(EngineDeathPolicy { resume_attempts: 0 }),
        ..Policies::default()
    }
}

/// Runs the scripts as the turns of one session, its waits cut to a
/// thousandth, until `done`.
async fn run(
    drive: &Drive,
    scripts: &[String],
    caps: Option<Caps>,
    done: impl Fn(&[Event]) -> bool,
) -> (Rig, Vec<Event>) {
    let rig = rig_with(
        (drive.engine)(scripts),
        ManagerConfig {
            rate_limit_unit: Duration::from_millis(1),
            stall_timeout: STALL,
            ..ManagerConfig::default()
        },
        HarnessConfig::default(),
    );
    let mut spec = create_spec("work");
    spec.policies = Some(policies());
    spec.caps = caps;
    let sid = rig.manager.create_session(spec).await.unwrap();
    let events = wait_until(&rig.store, &sid, done).await;
    (rig, events)
}

/// How the turns of a log ended, in order.
fn ends(events: &[Event]) -> Vec<End> {
    let ends = events.iter().filter_map(|event| match event {
        Event::RateLimited(_) => Some(End::Limited),
        Event::EngineRetrying(retry) if retry.retry_at.is_some() => Some(End::Overloaded),
        Event::EngineDied(_) => Some(End::Died),
        Event::AgentFinished(f)
            if f.agent_id == "a1"
                && f.status == AgentStatus::Failed
                && f.stop_cause != Some(StopCause::Error) =>
        {
            f.stop_cause.map(End::Terminal)
        }
        Event::AgentFinished(f) if f.agent_id == "a1" && f.status == AgentStatus::Completed => {
            Some(End::Completed)
        }
        _ => None,
    });
    ends.collect()
}

fn limits(events: &[Event]) -> Vec<&RateLimited> {
    let limits = events.iter().filter_map(|event| match event {
        Event::RateLimited(limit) => Some(limit),
        _ => None,
    });
    limits.collect()
}

fn logs<'a>(events: &'a [Event], level: &str) -> Vec<&'a str> {
    let logs = events.iter().filter_map(|event| match event {
        Event::Log(log) if log.level == level => Some(log.message.as_str()),
        _ => None,
    });
    logs.collect()
}

#[tokio::test]
async fn provider_faults_map_per_engine() {
    for drive in DRIVES {
        let faults = faults(drive.faults);
        let expected: BTreeMap<&str, End> = drive
            .expected
            .iter()
            .flat_map(|(end, cases)| cases.iter().map(|case| (*case, *end)))
            .collect();
        let listed: Vec<&str> = expected.keys().copied().collect();
        let captured: Vec<&str> = faults.keys().map(String::as_str).collect();
        assert_eq!(listed, captured, "{}", drive.name);

        join_all(faults.iter().map(async |(case, fault)| {
            let (_rig, events) = run(drive, &[fault.script()], None, |events| {
                !ends(events).is_empty()
            })
            .await;
            let end = ends(&events)[0];
            assert_eq!(
                end,
                expected[case.as_str()],
                "{} {case}: {events:#?}",
                drive.name
            );
            for message in logs(&events, "warn") {
                assert!(
                    !message.contains("unrecognized engine output"),
                    "{} {case}: {message}",
                    drive.name
                );
            }
            if end == End::Completed {
                (drive.check_completed)(case, &events);
            }
        }))
        .await;
    }
}

/// The reset time of a quota is only in the CLI's log, and a refused login
/// says so beside the failure.
#[tokio::test]
async fn an_antigravity_failure_names_the_reset_and_the_login() {
    let drive = DRIVES.iter().find(|d| d.name == "antigravity acp").unwrap();
    let faults = faults(drive.faults);
    let play = async |case: &str| {
        let script = faults[case].script();
        run(drive, &[script], None, |events| !ends(events).is_empty())
            .await
            .1
    };
    let (quota, plain, bare, login, overload) = tokio::join!(
        play("x429_quota"),
        play("x429"),
        play("x429_quota_noreset"),
        play("x401"),
        play("x503"),
    );
    let reset = |events: &[Event]| limits(events)[0].reset_at.clone();
    assert_eq!(reset(&quota).as_deref(), Some("2099-01-01T00:00:00Z"));
    assert!(reset(&plain).is_some());
    assert_eq!(reset(&bare), None);
    let expired = |events: &[Event]| {
        logs(events, "error")
            .iter()
            .any(|m| m.contains("login expired"))
    };
    assert!(expired(&login), "{login:#?}");
    assert!(!expired(&overload));
}

#[tokio::test]
async fn proxy_refusal_per_engine() {
    // The key without which codex retries an unreachable host for good.
    let files = CodexEngine::new().session_files(None, None, &ProfileAuth::default());
    assert!(
        files[0]
            .content
            .contains("unbounded_connection_retries = false\n")
    );
    // Grok caps retries so overloaded/unreachable turns hand back quickly.
    let ExecSpec::Sandbox { env, .. } =
        GrokEngine::new().turn_command(&common_turn::spec("grok-4.5", None))
    else {
        panic!("expected sandbox exec");
    };
    assert!(
        env.contains(&("GROK_MAX_RETRIES".to_owned(), "4".to_owned())),
        "grok exec must cap retries: {env:?}"
    );

    for drive in DRIVES {
        let faults = faults(drive.faults);
        for case in ["proxy403", "refused", "nodns"] {
            let script = faults[case].script();
            let (_rig, events) =
                run(drive, &[script], None, |events| !ends(events).is_empty()).await;
            let expected = drive
                .expected
                .iter()
                .find(|(_, cases)| cases.contains(&case))
                .unwrap()
                .0;
            assert_eq!(ends(&events), [expected], "{} {case}", drive.name);
            (drive.check_proxy)(case, &events);
        }
    }

    // Without a name lookup opencode never stops trying, and each try is
    // output, so the limit on silence does not end the turn.
    let endless = DRIVES
        .iter()
        .map(|drive| (drive, faults(drive.faults).remove("nodns").unwrap()))
        .filter(|(_, fault)| fault.exit.is_none());
    let ended = join_all(endless.map(async |(drive, fault)| {
        let mut script = String::new();
        for line in &fault.stream {
            writeln!(script, "{line}").unwrap();
        }
        for _ in 0..60 {
            writeln!(script, "#sleep 1000\n{}", fault.stream.last().unwrap()).unwrap();
        }
        let rig = rig_with(
            (drive.engine)(&[script]),
            ManagerConfig {
                stall_timeout: STALL,
                ..ManagerConfig::default()
            },
            HarnessConfig::default(),
        );
        let mut spec = create_spec("work");
        spec.policies = Some(Policies {
            turn_max_s: STALL.as_secs() * 2,
            ..policies()
        });
        let sid = rig.manager.create_session(spec).await.unwrap();
        let events = wait_until(&rig.store, &sid, |events| !ends(events).is_empty()).await;
        assert_eq!(ends(&events), [End::Died], "{}", drive.name);
        let death = events.iter().find_map(|event| match event {
            Event::EngineDied(death) => Some(death.detail.as_str()),
            _ => None,
        });
        assert_eq!(death, Some("turn ran past 6s"), "{}", drive.name);
        drive.name
    }))
    .await;
    assert_eq!(ended, ["opencode run", "opencode acp"]);
}

#[tokio::test]
async fn a_wait_the_engine_was_in_does_not_outlive_its_turn() {
    for drive in DRIVES {
        let Some(stalled_limit) = drive.stalled_limit else {
            continue;
        };
        let mut faults = faults(drive.faults);
        // The turn after it dies without a word.
        faults.get_mut("silent").unwrap().exit = Some(1);
        let scripts = [stalled_limit, "silent"].map(|case| faults[case].script());
        let (rig, events) = run(drive, &scripts, None, |events| ends(events).len() == 2).await;
        assert_eq!(ends(&events), [End::Limited, End::Died], "{}", drive.name);
        assert_eq!(rig.engine.specs().len(), 2, "{}", drive.name);
        let limit = limits(&events)[0];
        assert_eq!(limit.action, RateLimitedAction::Waiting, "{}", drive.name);
        assert_eq!(limit.reset_at, None, "engine states no time while it waits");
        assert!(limit.retry_at.is_some(), "{}", drive.name);
    }
}

#[tokio::test]
async fn a_stalled_wait_under_a_spent_cap_finishes_the_agent() {
    for drive in DRIVES {
        let caps = Caps {
            max_turns_per_agent: Some(1),
            ..Caps::default()
        };
        for case in [drive.stalled_limit, drive.stalled_overload]
            .into_iter()
            .flatten()
        {
            let script = faults(drive.faults)[case].script();
            let finished = |events: &[Event]| {
                events
                    .iter()
                    .any(|e| matches!(e, Event::AgentFinished(f) if f.status == AgentStatus::CapExceeded))
            };
            let (rig, events) = run(drive, &[script], Some(caps.clone()), finished).await;
            assert_eq!(ends(&events), [], "{} {case}", drive.name);
            assert_eq!(rig.engine.specs().len(), 1, "{} {case}", drive.name);
        }
    }
}

#[tokio::test]
async fn engine_errors_carry_no_bodies() {
    for drive in DRIVES {
        join_all(faults(drive.bodies).iter().map(async |(case, fault)| {
            let script = fault.script();
            assert!(script.contains(TOKEN), "{} {case}", drive.name);
            let (rig, events) =
                run(drive, &[script], None, |events| !ends(events).is_empty()).await;
            let clean = |what: &str, text: &str| {
                for marker in [BODY, TOKEN] {
                    assert!(
                        !text.contains(marker),
                        "{} {case}, {what}: {text}",
                        drive.name
                    );
                }
            };
            for event in &events {
                clean("event", &event.to_data().unwrap().to_string());
            }
            // The session answers once it has stored what came before.
            let sessions = rig.store.list_sessions().unwrap().sessions;
            let sid = &sessions[0].0;
            rig.manager.session_state(sid).await.unwrap();
            let meta = rig.store.read_meta(sid).unwrap();
            clean("meta.json", &serde_json::to_string(&meta).unwrap());

            // The part of the engine stays, and the provider's own sentence.
            (drive.check_body)(case, &events);
        }))
        .await;
    }

    // Claude sidechain transcripts carrying synthetic API errors emit
    // scrubbed error logs instead of raw AgentText containing bodies or tokens.
    let mut parser = ClaudeParser::default();
    let sidechain_lines = [
        (
            "json",
            format!(
                r#"{{"type":"assistant","isApiErrorMessage":true,"message":{{"model":"<synthetic>","role":"assistant","content":[{{"type":"text","text":"API Error: 400 {{\"type\":\"error\",\"error\":{{\"message\":\"Bad field, see sk-ant-api03-{TOKEN}0123456789abcdef now\"}},\"detail\":\"{BODY}\"}}"}}]}}}}"#
            ),
            "claude subagent error: API Error: 400: Bad field, see [redacted] now",
        ),
        (
            "html",
            format!(
                r#"{{"type":"assistant","is_api_error_message":true,"message":{{"model":"<synthetic>","role":"assistant","content":[{{"type":"text","text":"API Error: 500 <html><body>{BODY} sk-ant-api03-{TOKEN}0123456789abcdef</body></html>"}}]}}}}"#
            ),
            "claude subagent error: API Error: 500",
        ),
        (
            "plain",
            format!(
                r#"{{"type":"assistant","message":{{"model":"<synthetic>","role":"assistant","content":[{{"type":"text","text":"API Error: 529 {BODY} Authorization: Bearer {TOKEN}0123456789"}}]}}}}"#
            ),
            "claude subagent error: API Error: 529",
        ),
    ];
    for (case, line, expected) in sidechain_lines {
        let events = parser.feed_transcript_line("ag-1", &line);
        assert!(
            !events.iter().any(|e| matches!(e, Event::AgentText(_))),
            "claude sidechain {case}: synthetic error must not emit AgentText: {events:?}"
        );
        for event in &events {
            let serialized = event.to_data().unwrap().to_string();
            for marker in [BODY, TOKEN] {
                assert!(
                    !serialized.contains(marker),
                    "claude sidechain {case}: leaked {marker} in {serialized}"
                );
            }
        }
        assert_eq!(
            logs(&events, "error"),
            [expected],
            "claude sidechain {case}"
        );
    }
}

/// Runs `first` as the root's first turn and then sends "go on", whose
/// turns play the rest. Returns the engine session and the prompt that each
/// turn after the first got.
async fn resumed(
    drive: &Drive,
    first: String,
    rest: &[String],
    turns: usize,
) -> (Vec<Event>, Vec<(Option<String>, String)>) {
    let mut scripts = vec![first];
    scripts.extend_from_slice(rest);
    let rig = rig_with(
        (drive.engine)(&scripts),
        ManagerConfig::default(),
        HarnessConfig::default(),
    );
    let sid = rig
        .manager
        .create_session(create_spec("work"))
        .await
        .unwrap();
    wait_state(&rig.store, &sid, SessionState::Completed).await;
    rig.manager
        .send(&sid, None, "go on", None, None, None, true, false)
        .await
        .unwrap();
    let events = wait_until(&rig.store, &sid, |events| {
        ends(events)
            .iter()
            .filter(|end| **end == End::Completed)
            .count()
            == 2
    })
    .await;
    let specs = rig.engine.specs();
    assert_eq!(specs.len(), turns + 1, "{}: {events:#?}", drive.name);
    let specs = specs.into_iter().skip(1);
    (
        events,
        specs
            .map(|spec| (spec.engine_session, spec.prompt))
            .collect(),
    )
}

#[tokio::test]
async fn lost_session_per_drive() {
    let thread = Some(THREAD.to_owned());
    for drive in DRIVES {
        let Some(lookups_path) = drive.lookups else {
            continue;
        };
        let answered = (drive.opened)(drive.answered);
        let lookups = faults(lookups_path);
        for (case, fault) in &lookups {
            // An empty file is all that is left of a conversation the engine
            // could not save, so there is nothing to go on with.
            let gone = matches!(case.as_str(), "unknown" | "deleted" | "empty_file");
            let rest = [fault.script(), answered.clone()];
            let (events, turns) = resumed(drive, answered.clone(), &rest, 2).await;
            assert_eq!(turns[0], (thread.clone(), "go on".to_owned()));
            let (session, prompt) = &turns[1];
            if gone {
                assert_eq!(*session, None, "{} {case}", drive.name);
                assert!(prompt.ends_with("go on"), "{} {case}: {prompt}", drive.name);
            } else {
                // The conversation is there and only its lookup failed, so
                // the prompt never reached it and goes again on the same thread.
                assert_eq!(*session, thread, "{} {case}", drive.name);
                assert_eq!(prompt, "go on", "{} {case}", drive.name);
                assert_eq!(ends(&events)[1], End::Died, "{} {case}", drive.name);
            }
        }

        // A nudge that finds the conversation gone sends the input it was to
        // go on with.
        let gone = lookups["unknown"].script();
        let cut = (drive.opened)("#exit 1");
        let rest = [cut, gone, answered.clone()];
        let (_, turns) = resumed(drive, answered.clone(), &rest, 3).await;
        assert_eq!(
            turns[1],
            (thread.clone(), NUDGE.to_owned()),
            "{}",
            drive.name
        );
        assert_eq!(turns[2].0, None, "{}", drive.name);
        assert!(
            turns[2].1.ends_with("go on"),
            "{}: {}",
            drive.name,
            turns[2].1
        );

        // A conversation that opened is not lost, whatever the failure says.
        let odd = (drive.opened)(drive.odd_failure);
        let (_, turns) = resumed(drive, answered.clone(), &[odd, answered], 2).await;
        assert_eq!(
            turns[1],
            (thread.clone(), NUDGE.to_owned()),
            "{}",
            drive.name
        );
    }
}

async fn interrupt_before_end_report(script: String, expected: SessionState) {
    let (ready, paused) = tokio::sync::oneshot::channel();
    let (release, resume) = std::sync::mpsc::channel();
    let gate = std::sync::Mutex::new(Some((ready, resume)));
    let engine = ScriptEngine::new(&[script]).before_finish(move || {
        // The process has exited. Hold the report until the interrupt lands.
        if let Some((ready, resume)) = gate.lock().unwrap().take() {
            tokio::task::block_in_place(|| {
                ready.send(()).unwrap();
                resume.recv_timeout(Duration::from_secs(10)).unwrap();
            });
        }
    });
    let rig = tokio::task::spawn_blocking(move || {
        rig_with(engine, ManagerConfig::default(), HarnessConfig::default())
    })
    .await
    .unwrap();
    let sid = rig
        .manager
        .create_session(create_spec("race"))
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(12), paused)
        .await
        .unwrap()
        .unwrap();
    rig.manager.interrupt(&sid, None).await.unwrap();
    release.send(()).unwrap();
    let events = wait_state(&rig.store, &sid, expected).await;
    if expected == SessionState::Completed {
        assert!(interrupts(&events).is_empty());
        assert!(
            events
                .iter()
                .any(|e| matches!(e, Event::SessionResult(r) if r.text == "answer"))
        );
    } else {
        assert_eq!(interrupts(&events), ["a1"]);
        assert!(!events.iter().any(|e| matches!(
            e,
            Event::AgentFinished(_) | Event::EngineDied(_) | Event::SessionResult(_)
        )));
    }
}

async fn submitted_result_after_text(nudge: bool) {
    let first = lines(&[
        session_line("root"),
        gate_line("first"),
        final_line("earlier text"),
        EXIT_OK.to_owned(),
    ]);
    let second = lines(&[
        text_line("submit"),
        gate_line("result"),
        exit_lines(TurnEnd::Failed, Some(StopCause::EmptyReply), true),
    ]);
    let rig = tokio::task::spawn_blocking(move || rig(&[first, second]))
        .await
        .unwrap();
    let mut spec = create_spec("answer");
    spec.result_schema = Some(serde_json::json!({"type":"object"}));
    let sid = rig.manager.create_session(spec).await.unwrap();
    if !nudge {
        wait_state(&rig.store, &sid, SessionState::Running).await;
        rig.manager
            .send(&sid, None, "second", None, None, None, false, false)
            .await
            .unwrap();
    }
    rig.runner.open_gate("first");
    wait_text(&rig.store, &sid, "submit").await;
    rig.manager
        .submit_result(&sid, "a1", serde_json::json!({}))
        .await
        .unwrap();
    rig.runner.open_gate("result");
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    let expected = if nudge { "earlier text" } else { "" };
    assert_eq!(rig.engine.specs()[1].prompt.contains("ctx result"), nudge);
    assert!(events.iter().any(
        |e| matches!(e, Event::SessionResult(r) if r.text == expected && r.structured.is_some())
    ));
    assert_eq!(ends(&events), [End::Completed]);
}

async fn claude_terminal_exits() {
    let drive = DRIVES.iter().find(|d| d.name == "claude").unwrap();
    for (stop, cause) in [
        ("refusal", StopCause::Refusal),
        ("max_tokens", StopCause::OutputLimit),
    ] {
        let result = serde_json::json!({
            "type":"result", "subtype":"success", "is_error":true, "num_turns":1,
            "stop_reason":stop, "terminal_reason":"api_error",
        });
        let script = (drive.opened)(&format!("{result}\n#exit 1"));
        let (_, events) = run(drive, &[script], None, |events| !ends(events).is_empty()).await;
        assert_eq!(ends(&events), [End::Terminal(cause)]);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn explicit_terminal_stop_exit1_bypass_interrupt_race_and_last_text() {
    claude_terminal_exits().await;
    for cause in [
        StopCause::Refusal,
        StopCause::OutputLimit,
        StopCause::MaxTurns,
        StopCause::Unknown,
        StopCause::EmptyReply,
    ] {
        let rig = tokio::task::spawn_blocking(move || {
            rig(&[lines(&[
                session_line("one"),
                exit_lines(TurnEnd::Failed, Some(cause), false),
            ])])
        })
        .await
        .unwrap();
        let sid = rig
            .manager
            .create_session(create_spec("stop"))
            .await
            .unwrap();
        let events = wait_until(&rig.store, &sid, |events| {
            events
                .iter()
                .any(|e| matches!(e, Event::EngineDied(_) | Event::AgentFinished(_)))
        })
        .await;
        assert_eq!(ends(&events), [End::Terminal(cause)]);
        let events = wait_state(&rig.store, &sid, SessionState::Failed).await;
        assert!(events.iter().any(|e| matches!(e, Event::AgentFinished(f) if f.status == AgentStatus::Failed && f.stop_cause == Some(cause))));
        assert!(events.iter().any(|e| matches!(e, Event::SessionState(s) if s.state == SessionState::Failed && s.stop_cause == Some(cause))));
        assert_eq!(rig.engine.specs().len(), 1);
    }
    for (signal, expected) in [
        (rate_limit_line(None, "wait"), End::Limited),
        (overload_line("busy"), End::Overloaded),
    ] {
        let rig = tokio::task::spawn_blocking(move || {
            rig(&[lines(&[
                session_line("busy"),
                signal,
                exit_lines(TurnEnd::Failed, Some(StopCause::Refusal), false),
            ])])
        })
        .await
        .unwrap();
        let sid = rig
            .manager
            .create_session(create_spec("retry"))
            .await
            .unwrap();
        let events = wait_until(&rig.store, &sid, |events| !ends(events).is_empty()).await;
        assert_eq!(ends(&events), [expected]);
    }
    interrupt_before_end_report(
        lines(&[final_line("answer"), EXIT_OK.to_owned()]),
        SessionState::Completed,
    )
    .await;
    interrupt_before_end_report(
        lines(&[exit_lines(TurnEnd::Failed, Some(StopCause::Refusal), false)]),
        SessionState::WaitingInput,
    )
    .await;
    interrupt_before_end_report(
        lines(&[final_line("answer"), EXIT_OK.to_owned(), "#hang".to_owned()]),
        SessionState::WaitingInput,
    )
    .await;
    submitted_result_after_text(false).await;
    submitted_result_after_text(true).await;

    let rig = tokio::task::spawn_blocking(move || {
        rig(&[
            lines(&[
                session_line("retry"),
                final_line("stale"),
                EXIT_FAILED.to_owned(),
            ]),
            lines(&[EXIT_OK]),
        ])
    })
    .await
    .unwrap();
    let sid = rig
        .manager
        .create_session(create_spec("resume"))
        .await
        .unwrap();
    let events = wait_state(&rig.store, &sid, SessionState::Completed).await;
    assert_eq!(rig.engine.specs()[1].prompt, NUDGE);
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::SessionResult(r) if r.text.is_empty()))
    );
}

#[tokio::test]
async fn stalled_and_overrunning_claude_results_keep_their_terminal_cause() {
    let drive = DRIVES.iter().find(|d| d.name == "claude").unwrap();
    join_all(
        [
            ("refusal", StopCause::Refusal, 60),
            ("max_tokens", StopCause::OutputLimit, 60),
            ("refusal", StopCause::Refusal, 1),
            ("max_tokens", StopCause::OutputLimit, 1),
        ]
        .into_iter()
        .map(async |(stop, cause, turn_max_s)| {
            let result = serde_json::json!({
                "type":"result","subtype":"success","is_error":true,"num_turns":1,
                "stop_reason":stop,"terminal_reason":"api_error",
            });
            let script = (drive.opened)(&format!("{result}\n#sleep 30000"));
            let rig = tokio::task::spawn_blocking(move || {
                rig_with(
                    (drive.engine)(&[script]),
                    ManagerConfig {
                        stall_timeout: STALL,
                        ..ManagerConfig::default()
                    },
                    HarnessConfig::default(),
                )
            })
            .await
            .unwrap();
            let mut spec = create_spec("work");
            spec.policies = Some(Policies {
                turn_max_s,
                ..policies()
            });
            let sid = rig.manager.create_session(spec).await.unwrap();
            let events = wait_state(&rig.store, &sid, SessionState::Failed).await;
            assert_eq!(rig.engine.specs().len(), 1);
            assert_eq!(ends(&events), [End::Terminal(cause)]);
            assert!(
                !events
                    .iter()
                    .any(|e| matches!(e, Event::EngineDied(_) | Event::EngineResumed(_)))
            );
            assert!(
                events
                    .iter()
                    .any(|e| matches!(e, Event::SessionState(s) if s.stop_cause == Some(cause)))
            );
        }),
    )
    .await;
}

#[tokio::test]
async fn recovery_backstop_keeps_a_parsed_refusal() {
    let script = lines(&[
        session_line("refused"),
        common_fake::usage_line(0.5),
        serde_json::json!({"exit":"failed","stop_cause":"refusal"}).to_string(),
        common_fake::occupancy_line(520),
        common_fake::sleep_line(30_000),
    ]);
    let rig = tokio::task::spawn_blocking(move || {
        rig_with(
            ScriptEngine::windowed(1000, false, &[script, lines(&[EXIT_OK])]),
            ManagerConfig::default(),
            HarnessConfig::default(),
        )
    })
    .await
    .unwrap();
    let sid = rig
        .manager
        .create_session(common_fake::with_context_budget(create_spec("work")))
        .await
        .unwrap();
    let events = wait_until(&rig.store, &sid, |events| events.iter().any(|e| matches!(e, Event::SessionState(s) if matches!(s.state, SessionState::Failed | SessionState::Completed)))).await;
    assert_eq!(rig.engine.specs().len(), 1);
    assert_eq!(ends(&events), [End::Terminal(StopCause::Refusal)]);
    assert!(!events.iter().any(|e| matches!(e, Event::EngineResumed(_))));
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e, Event::Usage(_)))
            .count(),
        1
    );
    assert!(
        events.iter().any(
            |e| matches!(e, Event::SessionState(s) if s.stop_cause == Some(StopCause::Refusal))
        )
    );
}
