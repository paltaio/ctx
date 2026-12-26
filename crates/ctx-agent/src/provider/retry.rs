//! Provider failures: the class of each one, and how long a step waits
//! before it is sent again.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::Value;

use crate::protocol::{RetryReason, Thinking};

/// Provider messages are kept up to this many bytes.
const MESSAGE_BYTES: usize = 2048;
/// The longest wait between two attempts, `retry-after` aside.
const MAX_BACKOFF: Duration = Duration::from_mins(1);
/// The first wait before connecting again to an endpoint that has answered.
const RECONNECT: Duration = Duration::from_secs(5);
/// Attempts at an endpoint that never answered and cannot be reached: a
/// mistyped host shows within half a minute.
const FIRST_CONTACT: u32 = 6;
/// Retries of a request whose output began. Providers charge for each.
const MAX_CUTS: u32 = 3;

/// Why an attempt failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Failure {
    pub kind: FailureKind,
    pub message: String,
    pub status: Option<u16>,
    pub retry_after: Option<RetryAfter>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FailureKind {
    /// The step is sent again after a delay.
    Retryable(RetryReason),
    /// No connection was made; the step is sent again after a delay.
    Unreached,
    /// The request does not fit the model's context.
    Overflow,
    /// The model takes thinking in another form; the step is sent again
    /// once with this change.
    Thinking(ThinkingFix),
    /// Spend or quota limits.
    Billing,
    Auth,
    /// The provider's content policy refused the request.
    Refusal,
    /// Any other error: the turn fails with the provider's message.
    Other,
}

/// How a request has to change for a model that refused its thinking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThinkingFix {
    Mode(Thinking),
    /// The model binds thinking blocks to the messages before them.
    Bound,
}

/// The time a `retry-after` header points to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetryAfter {
    pub delay: Duration,
    pub at: SystemTime,
}

impl Failure {
    /// Connecting, TLS, sending or reading failed, or the stream broke.
    pub fn network(message: impl Into<String>) -> Self {
        Self {
            kind: FailureKind::Retryable(RetryReason::Network),
            message: message.into(),
            status: None,
            retry_after: None,
        }
    }

    /// The provider sent nothing for `idle`.
    pub fn idle(idle: Duration) -> Self {
        Self {
            kind: FailureKind::Retryable(RetryReason::IdleTimeout),
            message: format!("the provider sent nothing for {} s", idle.as_secs()),
            status: None,
            retry_after: None,
        }
    }

    /// A response that ended at the length limit with no output, which
    /// stands for a request over the context window.
    pub fn length_overflow() -> Self {
        Self {
            kind: FailureKind::Overflow,
            message: "the response ended at the length limit with no output".to_owned(),
            status: None,
            retry_after: None,
        }
    }

    /// An error response: `status`, its body and its `retry-after`.
    pub fn http(status: u16, body: &[u8], retry_after: Option<&str>, now: SystemTime) -> Self {
        let json: Value = serde_json::from_slice(body).unwrap_or(Value::Null);
        let message = match error_message(&json) {
            Some(message) => message.to_owned(),
            None => String::from_utf8_lossy(body).trim().to_owned(),
        };
        let message = if message.is_empty() {
            format!("the provider answered {status}")
        } else {
            cut(&message, MESSAGE_BYTES).to_owned()
        };
        let retry_after = retry_after.and_then(|value| parse_retry_after(value, now));
        Self {
            kind: classify(status, &json, &message, retry_after.is_some()),
            message,
            status: Some(status),
            retry_after,
        }
    }

    /// An error object, sent as a stream event, as the `error` of a Chat
    /// chunk or as a 200 body, classified as a response of the status it
    /// stands for (see [`object_status`]).
    pub fn from_error_body(body: &Value) -> Self {
        let status = object_status(body);
        let body = serde_json::to_vec(body).unwrap_or_default();
        let mut failure = Self::http(status, &body, None, SystemTime::now());
        failure.status = None;
        failure
    }

    /// A 429: a failing turn reports `rate_limited`.
    pub fn is_rate_limit(&self) -> bool {
        self.status == Some(429)
            || matches!(self.kind, FailureKind::Retryable(RetryReason::RateLimited))
    }
}

/// The status an error object stands for, the first that applies: an
/// `error.code` from 400 to 599; the `openrouter.ai` error type, in
/// `error.metadata` or at the top level; a string `error.code` of the
/// Responses error codes; the `error.type`; else 500.
fn object_status(body: &Value) -> u16 {
    if let Some(code) = body
        .pointer("/error/code")
        .and_then(Value::as_u64)
        .and_then(|code| u16::try_from(code).ok())
        .filter(|code| (400..=599).contains(code))
    {
        return code;
    }
    [
        text(body, "/error/metadata/error_type"),
        text(body, "/error_type"),
    ]
    .into_iter()
    .flatten()
    .find_map(router_status)
    .or_else(|| text(body, "/error/code").and_then(code_status))
    .unwrap_or_else(|| error_status(text(body, "/error/type").unwrap_or_default()))
}

/// The status of an `openrouter.ai` error type.
fn router_status(kind: &str) -> Option<u16> {
    Some(match kind {
        "context_length_exceeded"
        | "max_tokens_exceeded"
        | "token_limit_exceeded"
        | "string_too_long"
        | "invalid_request"
        | "invalid_prompt"
        | "invalid_image"
        | "image_too_large"
        | "image_too_small"
        | "unsupported_image_format"
        | "image_download_failed" => 400,
        "authentication" => 401,
        "payment_required" => 402,
        "permission_denied" | "content_policy_violation" | "refusal" => 403,
        "not_found" | "image_not_found" => 404,
        "precondition_failed" => 412,
        "payload_too_large" => 413,
        "unprocessable" => 422,
        "rate_limit_exceeded" => 429,
        "server" | "unmapped" => 500,
        "provider_unavailable" => 502,
        "provider_overloaded" => 503,
        "timeout" => 504,
        _ => return None,
    })
}

/// The status of a Responses error code.
fn code_status(code: &str) -> Option<u16> {
    Some(match code {
        "invalid_prompt"
        | "context_length_exceeded"
        | "data_residency_mismatch"
        | "invalid_image"
        | "invalid_image_format"
        | "invalid_base64_image"
        | "invalid_image_url"
        | "image_too_large"
        | "image_too_small"
        | "image_parse_error"
        | "invalid_image_mode"
        | "image_file_too_large"
        | "unsupported_image_media_type"
        | "empty_image_file"
        | "failed_to_download_image"
        | "image_file_not_found" => 400,
        "invalid_api_key" => 401,
        "rate_limit_exceeded" | "slow_down" => 429,
        code if is_billing_code(code) => 429,
        "server_error" => 500,
        "server_is_overloaded" => 503,
        "vector_store_timeout" => 504,
        _ => return None,
    })
}

/// A Responses error code for spend or quota limits.
fn is_billing_code(code: &str) -> bool {
    matches!(
        code,
        "insufficient_quota"
            | "credit_balance_exhausted"
            | "organization_spend_limit_exceeded"
            | "project_spend_limit_exceeded"
            | "organization_usage_limit_exceeded"
    )
}

/// A Responses error code for a request the content policy refused.
fn is_policy_code(code: &str) -> bool {
    matches!(
        code,
        "bio_policy" | "misalignment_policy_violation" | "image_content_policy_violation"
    )
}

/// The status an Anthropic error type is answered with.
pub(crate) fn error_status(kind: &str) -> u16 {
    match kind {
        "invalid_request_error" => 400,
        "authentication_error" => 401,
        "billing_error" => 402,
        "permission_error" => 403,
        "not_found_error" => 404,
        "conflict_error" => 409,
        "request_too_large" => 413,
        "rate_limit_error" => 429,
        "timeout_error" => 504,
        "overloaded_error" => 529,
        _ => 500,
    }
}

fn error_message(json: &Value) -> Option<&str> {
    text(json, "/error/message")
        .or_else(|| text(json, "/message"))
        .or_else(|| text(json, "/error"))
}

fn text<'a>(json: &'a Value, pointer: &str) -> Option<&'a str> {
    json.pointer(pointer).and_then(Value::as_str)
}

/// The class of an error response.
fn classify(status: u16, json: &Value, message: &str, has_retry_after: bool) -> FailureKind {
    let error_type = text(json, "/error/type");
    let code = text(json, "/error/code");
    let router_type =
        text(json, "/error/metadata/error_type").or_else(|| text(json, "/error_type"));
    if matches!(router_type, Some("content_policy_violation" | "refusal"))
        || code.is_some_and(is_policy_code)
    {
        return FailureKind::Refusal;
    }
    if status == 400 && message.contains("bound to a different conversation") {
        return FailureKind::Thinking(ThinkingFix::Bound);
    }
    if is_overflow(status, message, error_type, code, router_type) {
        return FailureKind::Overflow;
    }
    if status == 400 && message.starts_with("\"thinking.type.enabled\" is not supported") {
        return FailureKind::Thinking(ThinkingFix::Mode(Thinking::Adaptive));
    }
    if status == 400 && message.contains("adaptive thinking is not supported on this model") {
        return FailureKind::Thinking(ThinkingFix::Mode(Thinking::Budget));
    }
    if let Some(reason) = router_retry(router_type) {
        return FailureKind::Retryable(reason);
    }
    let in_flight = text(json, "/error/metadata/limit_source")
        .or_else(|| text(json, "/limit_source"))
        == Some("openrouter_in_flight_budget");
    if status == 402 && in_flight && has_retry_after {
        return FailureKind::Retryable(RetryReason::RateLimited);
    }
    let billing_code = code.is_some_and(is_billing_code)
        || error_type == Some("insufficient_quota")
        || text(json, "/error/details/error_code") == Some("enforced_spend_limit_reached");
    let usage_limit = status == 400
        && message.contains("You have reached your specified")
        && message.contains("API usage limits");
    if (status == 429 && billing_code) || usage_limit || status == 402 {
        return FailureKind::Billing;
    }
    match status {
        401 | 403 => FailureKind::Auth,
        429 => FailureKind::Retryable(RetryReason::RateLimited),
        529 => FailureKind::Retryable(RetryReason::Overloaded),
        408 | 409 | 500 | 502 | 503 | 504 => FailureKind::Retryable(match error_type {
            Some("overloaded_error") => RetryReason::Overloaded,
            _ => RetryReason::Server,
        }),
        _ => FailureKind::Other,
    }
}

/// Error types of `openrouter.ai` that are sent again whatever the status.
fn router_retry(router_type: Option<&str>) -> Option<RetryReason> {
    match router_type? {
        "rate_limit_exceeded" => Some(RetryReason::RateLimited),
        "provider_overloaded" => Some(RetryReason::Overloaded),
        "server" => Some(RetryReason::Server),
        _ => None,
    }
}

fn is_overflow(
    status: u16,
    message: &str,
    error_type: Option<&str>,
    code: Option<&str>,
    router_type: Option<&str>,
) -> bool {
    if router_type == Some("context_length_exceeded") {
        return true;
    }
    if status == 413 && error_type == Some("request_too_large") {
        return true;
    }
    if status != 400 && status != 413 {
        return false;
    }
    if code == Some("context_length_exceeded") || error_type == Some("exceed_context_size_error") {
        return true;
    }
    let message = message.to_ascii_lowercase();
    [
        "prompt is too long",
        "context length",
        "context window",
        "exceeds the context",
        "exceeds the available context",
        "too many tokens",
    ]
    .iter()
    .any(|signal| message.contains(signal))
}

/// `value` cut to at most `max` bytes at a character boundary.
pub(crate) fn cut(value: &str, max: usize) -> &str {
    &value[..value.floor_char_boundary(max)]
}

/// A delay in seconds, or an HTTP date.
fn parse_retry_after(value: &str, now: SystemTime) -> Option<RetryAfter> {
    let value = value.trim();
    if !value.is_empty() && value.bytes().all(|b| b.is_ascii_digit()) {
        let delay = Duration::from_secs(value.parse().ok()?);
        return Some(RetryAfter {
            delay,
            at: now.checked_add(delay)?,
        });
    }
    let at = parse_http_date(value)?;
    Some(RetryAfter {
        delay: at.duration_since(now).unwrap_or_default(),
        at,
    })
}

/// An IMF-fixdate, such as `Sun, 06 Nov 1994 08:49:37 GMT`.
fn parse_http_date(value: &str) -> Option<SystemTime> {
    let rest = value.split_once(", ")?.1;
    let mut fields = rest.split(' ');
    let day: u64 = fields.next()?.parse().ok()?;
    let month = match fields.next()? {
        "Jan" => 1,
        "Feb" => 2,
        "Mar" => 3,
        "Apr" => 4,
        "May" => 5,
        "Jun" => 6,
        "Jul" => 7,
        "Aug" => 8,
        "Sep" => 9,
        "Oct" => 10,
        "Nov" => 11,
        "Dec" => 12,
        _ => return None,
    };
    let year: u64 = fields.next()?.parse().ok()?;
    let mut clock = fields.next()?.split(':');
    let hour: u64 = clock.next()?.parse().ok()?;
    let minute: u64 = clock.next()?.parse().ok()?;
    let second: u64 = clock.next()?.parse().ok()?;
    if fields.next()? != "GMT" || fields.next().is_some() || !(1970..=9999).contains(&year) {
        return None;
    }
    if !(1..=31).contains(&day) || hour > 23 || minute > 59 || second > 60 {
        return None;
    }
    let days = days_from_civil(year, month, day);
    let secs = days * 86_400 + hour * 3600 + minute * 60 + second;
    UNIX_EPOCH.checked_add(Duration::from_secs(secs))
}

/// Days since 1970-01-01 of a proleptic Gregorian date in or after 1970.
fn days_from_civil(year: u64, month: u64, day: u64) -> u64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = year / 400;
    let yoe = year % 400;
    let mp = (month + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// How far a failed attempt came.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reach {
    /// It never connected. `known`: the endpoint has answered before.
    Nowhere { known: bool },
    /// It was refused or lost before any output.
    Provider,
    /// Its output had begun.
    Output,
}

/// The failed attempts of one request.
#[derive(Debug, Clone, Copy, Default)]
pub struct Retries {
    /// Those `retry.max_attempts` counts.
    failed: u32,
    /// Those whose output had begun.
    cut: u32,
    /// Attempts in a row that did not reach a known endpoint.
    unreached: u32,
}

impl Retries {
    /// Counts an attempt that came as far as `reach`, and returns the wait
    /// before the next one, `None` when none is made. `retry_after` is the
    /// least wait; `draw(max)` returns a number from 0 to `max`.
    pub fn next(
        &mut self,
        reach: Reach,
        max_attempts: u32,
        retry_after: Option<Duration>,
        draw: impl FnOnce(u64) -> u64,
    ) -> Option<Duration> {
        if reach == (Reach::Nowhere { known: true }) && max_attempts > 1 {
            let wait = backoff(RECONNECT, self.unreached);
            self.unreached += 1;
            return Some(wait);
        }
        self.unreached = 0;
        self.failed += 1;
        self.cut += u32::from(reach == Reach::Output);
        let most = match reach {
            Reach::Nowhere { .. } => max_attempts.min(FIRST_CONTACT),
            Reach::Provider | Reach::Output => max_attempts,
        };
        if self.failed >= most || self.cut > MAX_CUTS {
            return None;
        }
        let wait = backoff(Duration::from_secs(1), self.failed - 1);
        let half = u64::try_from(wait.as_millis()).unwrap_or(u64::MAX) / 2;
        let wait = Duration::from_millis(half + draw(half).min(half));
        Some(retry_after.map_or(wait, |after| after.max(wait)))
    }
}

/// `first` doubled `n` times, at most [`MAX_BACKOFF`].
fn backoff(first: Duration, n: u32) -> Duration {
    first
        .saturating_mul(1u32.checked_shl(n).unwrap_or(u32::MAX))
        .min(MAX_BACKOFF)
}

/// A uniform draw from 0 to `max`.
pub fn random_draw(max: u64) -> u64 {
    let mut bytes = [0u8; 8];
    if getrandom::fill(&mut bytes).is_err() {
        return max;
    }
    u64::from_le_bytes(bytes) % max.saturating_add(1)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn http(status: u16, body: &Value) -> Failure {
        Failure::http(status, body.to_string().as_bytes(), None, SystemTime::now())
    }

    fn anthropic(kind: &str, message: &str) -> Value {
        json!({"type": "error", "error": {"type": kind, "message": message}})
    }

    #[test]
    fn retryable_statuses_carry_their_reason() {
        for (status, reason) in [
            (408, RetryReason::Server),
            (409, RetryReason::Server),
            (429, RetryReason::RateLimited),
            (500, RetryReason::Server),
            (502, RetryReason::Server),
            (503, RetryReason::Server),
            (504, RetryReason::Server),
            (529, RetryReason::Overloaded),
        ] {
            let failure = http(status, &anthropic("x", "busy"));
            assert_eq!(failure.kind, FailureKind::Retryable(reason), "{status}");
            assert_eq!(failure.message, "busy");
            assert_eq!(failure.status, Some(status));
        }
    }

    #[test]
    fn stream_errors_take_the_status_of_their_type() {
        let overloaded = Failure::from_error_body(&anthropic("overloaded_error", "Overloaded"));
        assert_eq!(
            overloaded.kind,
            FailureKind::Retryable(RetryReason::Overloaded)
        );
        assert_eq!(overloaded.message, "Overloaded");
        assert_eq!(overloaded.status, None);
        let api = Failure::from_error_body(&anthropic("api_error", "Internal"));
        assert_eq!(api.kind, FailureKind::Retryable(RetryReason::Server));
        let unknown = Failure::from_error_body(&anthropic("new_error", "?"));
        assert_eq!(unknown.kind, FailureKind::Retryable(RetryReason::Server));
        let rate = Failure::from_error_body(&anthropic("rate_limit_error", "slow down"));
        assert_eq!(rate.kind, FailureKind::Retryable(RetryReason::RateLimited));
        assert!(rate.is_rate_limit());
        for (kind, expected) in [
            ("invalid_request_error", FailureKind::Other),
            ("authentication_error", FailureKind::Auth),
            ("billing_error", FailureKind::Billing),
            ("permission_error", FailureKind::Auth),
            ("not_found_error", FailureKind::Other),
            ("timeout_error", FailureKind::Retryable(RetryReason::Server)),
            (
                "conflict_error",
                FailureKind::Retryable(RetryReason::Server),
            ),
        ] {
            let failure = Failure::from_error_body(&anthropic(kind, "m"));
            assert_eq!(failure.kind, expected, "{kind}");
        }
        assert_eq!(
            Failure::from_error_body(&anthropic("request_too_large", "big")).kind,
            FailureKind::Overflow
        );
    }

    #[test]
    fn error_objects_take_the_status_of_a_numeric_code() {
        let object = |error: Value| Failure::from_error_body(&json!({ "error": error }));
        for (error, kind) in [
            (
                json!({"code": 429, "message": "x"}),
                FailureKind::Retryable(RetryReason::RateLimited),
            ),
            (json!({"code": 402, "message": "x"}), FailureKind::Billing),
            (json!({"code": 401, "message": "x"}), FailureKind::Auth),
            (json!({"code": 404, "message": "x"}), FailureKind::Other),
            (
                json!({"code": 600, "type": "authentication_error"}),
                FailureKind::Auth,
            ),
            (
                json!({"code": "429", "message": "x"}),
                FailureKind::Retryable(RetryReason::Server),
            ),
            (
                json!({"code": 4.29e2, "message": "x"}),
                FailureKind::Retryable(RetryReason::Server),
            ),
        ] {
            let failure = object(error.clone());
            assert_eq!(failure.kind, kind, "{error}");
            assert_eq!(failure.status, None, "{error}");
        }
    }

    #[test]
    fn error_objects_read_router_types_then_string_codes_then_types() {
        let object = |body: Value| Failure::from_error_body(&body).kind;
        let router = |kind: &str| json!({"error": {"code": "server_error", "message": "x"}, "error_type": kind});
        assert_eq!(object(router("authentication")), FailureKind::Auth);
        assert_eq!(
            object(router("context_length_exceeded")),
            FailureKind::Overflow
        );
        assert_eq!(object(router("payment_required")), FailureKind::Billing);
        assert_eq!(object(router("refusal")), FailureKind::Refusal);
        assert_eq!(
            object(router("timeout")),
            FailureKind::Retryable(RetryReason::Server)
        );
        assert_eq!(
            object(json!({"error": {"code": 401, "message": "x"}, "error_type": "timeout"})),
            FailureKind::Auth
        );
        assert_eq!(
            object(json!({"error": {"code": "server_error", "message": "x",
                                    "metadata": {"error_type": "not_found"}}})),
            FailureKind::Other
        );
        let code = |code: &str| json!({"error": {"code": code, "message": "x"}});
        for (name, kind) in [
            ("invalid_prompt", FailureKind::Other),
            ("invalid_base64_image", FailureKind::Other),
            ("context_length_exceeded", FailureKind::Overflow),
            ("invalid_api_key", FailureKind::Auth),
            ("bio_policy", FailureKind::Refusal),
            ("misalignment_policy_violation", FailureKind::Refusal),
            ("image_content_policy_violation", FailureKind::Refusal),
            (
                "rate_limit_exceeded",
                FailureKind::Retryable(RetryReason::RateLimited),
            ),
            (
                "slow_down",
                FailureKind::Retryable(RetryReason::RateLimited),
            ),
            ("insufficient_quota", FailureKind::Billing),
            ("organization_spend_limit_exceeded", FailureKind::Billing),
            ("server_error", FailureKind::Retryable(RetryReason::Server)),
            (
                "server_is_overloaded",
                FailureKind::Retryable(RetryReason::Server),
            ),
            (
                "vector_store_timeout",
                FailureKind::Retryable(RetryReason::Server),
            ),
        ] {
            assert_eq!(object(code(name)), kind, "{name}");
        }
        assert_eq!(
            object(json!({"error": {"code": "unknown_code", "type": "authentication_error"}})),
            FailureKind::Auth
        );
        assert_eq!(
            object(json!({"error": {"code": "unknown_code"}})),
            FailureKind::Retryable(RetryReason::Server)
        );
    }

    #[test]
    fn policy_and_quota_codes_on_http_errors() {
        let body = |code: &str| json!({"error": {"code": code, "message": "x"}});
        assert_eq!(http(400, &body("bio_policy")).kind, FailureKind::Refusal);
        assert_eq!(
            http(429, &body("insufficient_quota")).kind,
            FailureKind::Billing
        );
    }

    #[test]
    fn openrouter_content_policy_errors_are_refusals() {
        for body in [
            json!({"error": {"code": 403, "message": "flagged",
                             "metadata": {"error_type": "content_policy_violation"}}}),
            json!({"error": {"message": "no"}, "error_type": "refusal"}),
        ] {
            let failure = http(403, &body);
            assert_eq!(failure.kind, FailureKind::Refusal, "{body}");
            assert_eq!(failure.status, Some(403));
        }
        let moderated = Failure::from_error_body(&json!({"error": {"code": 403,
            "message": "flagged", "metadata": {"error_type": "content_policy_violation"}}}));
        assert_eq!(
            (moderated.kind, moderated.message.as_str()),
            (FailureKind::Refusal, "flagged")
        );
        assert_eq!(
            http(403, &json!({"error": {"message": "no"}})).kind,
            FailureKind::Auth
        );
    }

    #[test]
    fn context_overflow_is_read_from_every_signal() {
        let overflows = [
            (
                400,
                anthropic(
                    "invalid_request_error",
                    "prompt is too long: 210000 tokens > 200000 maximum",
                ),
            ),
            (
                413,
                anthropic("request_too_large", "Request exceeds the maximum size"),
            ),
            (
                400,
                json!({"error": {"code": "context_length_exceeded", "message": "x"}}),
            ),
            (
                400,
                json!({"error": {"message": "This model's maximum context length is 8192 tokens"}}),
            ),
            (
                400,
                json!({"error": {"type": "exceed_context_size_error", "message": "x"}}),
            ),
            (
                400,
                json!({"error": {"message": "x", "metadata": {"error_type": "context_length_exceeded"}}}),
            ),
            (
                400,
                json!({"error": {"message": "input exceeds the available context size"}}),
            ),
            (413, json!({"error": {"message": "Too many tokens"}})),
        ];
        for (status, body) in overflows {
            assert_eq!(http(status, &body).kind, FailureKind::Overflow, "{body}");
        }
        assert_eq!(
            http(500, &anthropic("api_error", "prompt is too long")).kind,
            FailureKind::Retryable(RetryReason::Server)
        );
    }

    #[test]
    fn thinking_mode_errors_name_the_mode_to_use() {
        let enabled = anthropic(
            "invalid_request_error",
            "\"thinking.type.enabled\" is not supported for this model. Use \"thinking.type.adaptive\"",
        );
        assert_eq!(
            http(400, &enabled).kind,
            FailureKind::Thinking(ThinkingFix::Mode(Thinking::Adaptive))
        );
        let adaptive = anthropic(
            "invalid_request_error",
            "adaptive thinking is not supported on this model",
        );
        assert_eq!(
            http(400, &adaptive).kind,
            FailureKind::Thinking(ThinkingFix::Mode(Thinking::Budget))
        );
        let bound = anthropic(
            "invalid_request_error",
            "messages.3.content.0: Invalid `signature` in `thinking` block. The block is bound to a different conversation. Remove the block, or set `thinking.block_binding.prefix_mismatch_behavior` to \"drop_block\". Content before this block differs from when it was created, first at `messages.2.content.0`.",
        );
        assert_eq!(
            http(400, &bound).kind,
            FailureKind::Thinking(ThinkingFix::Bound)
        );
    }

    #[test]
    fn billing_auth_and_other_errors_end_the_turn() {
        let spend = json!({"type": "error", "error": {"type": "rate_limit_error", "message": "x",
                          "details": {"error_code": "enforced_spend_limit_reached"}}});
        assert_eq!(http(429, &spend).kind, FailureKind::Billing);
        let quota = json!({"error": {"type": "insufficient_quota", "code": null, "message": "q"}});
        assert_eq!(http(429, &quota).kind, FailureKind::Billing);
        for code in [
            "credit_balance_exhausted",
            "organization_spend_limit_exceeded",
            "project_spend_limit_exceeded",
            "organization_usage_limit_exceeded",
        ] {
            let body = json!({"error": {"type": "requests", "code": code, "message": "x"}});
            assert_eq!(http(429, &body).kind, FailureKind::Billing, "{code}");
        }
        let limits = anthropic(
            "invalid_request_error",
            "You have reached your specified workspace API usage limits.",
        );
        assert_eq!(http(400, &limits).kind, FailureKind::Billing);
        assert_eq!(http(402, &json!({})).kind, FailureKind::Billing);
        assert_eq!(http(401, &json!({})).kind, FailureKind::Auth);
        assert_eq!(http(403, &json!({})).kind, FailureKind::Auth);
        let other = http(404, &anthropic("not_found_error", "model: nope"));
        assert_eq!(other.kind, FailureKind::Other);
        assert_eq!(other.message, "model: nope");
        assert_eq!(http(301, &json!({})).kind, FailureKind::Other);
    }

    #[test]
    fn openrouter_types_and_the_in_flight_budget_are_retried() {
        for (kind, reason) in [
            ("rate_limit_exceeded", RetryReason::RateLimited),
            ("provider_overloaded", RetryReason::Overloaded),
            ("server", RetryReason::Server),
        ] {
            let body = json!({"error": {"message": "x", "metadata": {"error_type": kind}}});
            assert_eq!(
                http(400, &body).kind,
                FailureKind::Retryable(reason),
                "{kind}"
            );
        }
        let budget = json!({"error": {"message": "x",
                           "metadata": {"limit_source": "openrouter_in_flight_budget"}}});
        let failure = Failure::http(
            402,
            budget.to_string().as_bytes(),
            Some("3"),
            SystemTime::now(),
        );
        assert_eq!(
            failure.kind,
            FailureKind::Retryable(RetryReason::RateLimited)
        );
        assert_eq!(http(402, &budget).kind, FailureKind::Billing);
    }

    #[test]
    fn messages_are_cut_and_bodies_without_json_kept() {
        let long = "é".repeat(2000);
        let failure = http(400, &anthropic("invalid_request_error", &long));
        assert_eq!(failure.message.len(), 2048);
        let plain = Failure::http(400, b"  bad gateway text ", None, SystemTime::now());
        assert_eq!(plain.message, "bad gateway text");
        let empty = Failure::http(503, b"", None, SystemTime::now());
        assert_eq!(empty.message, "the provider answered 503");
        let odd = format!("a{long}");
        let failure = http(400, &anthropic("invalid_request_error", &odd));
        assert_eq!(failure.message.len(), 2047);
    }

    #[test]
    fn the_message_falls_back_to_the_first_text_field_then_the_body() {
        for (body, message) in [
            (
                json!({"error": {"message": "inner"}, "message": "outer"}),
                "inner",
            ),
            (
                json!({"error": {"message": 7}, "message": "outer"}),
                "outer",
            ),
            (json!({"error": "flat", "message": {"text": "x"}}), "flat"),
            (json!({"error": {"code": 7}}), r#"{"error":{"code":7}}"#),
        ] {
            assert_eq!(http(502, &body).message, message, "{body}");
        }
    }

    #[test]
    fn retry_after_takes_seconds_or_an_http_date() {
        let now = UNIX_EPOCH + Duration::from_secs(784_111_000);
        let seconds = parse_retry_after("30", now).expect("seconds");
        assert_eq!(seconds.delay, Duration::from_secs(30));
        assert_eq!(seconds.at, now + Duration::from_secs(30));
        let date = parse_retry_after("Sun, 06 Nov 1994 08:49:37 GMT", now).expect("a date");
        assert_eq!(date.at, UNIX_EPOCH + Duration::from_secs(784_111_777));
        assert_eq!(date.delay, Duration::from_secs(777));
        let past = parse_retry_after("Thu, 01 Jan 1970 00:00:00 GMT", now).expect("a date");
        assert_eq!(past.delay, Duration::ZERO);
        for bad in [
            "",
            "soon",
            "-1",
            "1.5",
            "Sun, 06 Nov 1994 08:49:37 UTC",
            "Sun, 32 Nov 1994 08:49:37 GMT",
            "Sun, 06 Nov 99999999999999999 08:49:37 GMT",
        ] {
            assert_eq!(parse_retry_after(bad, now), None, "{bad}");
        }
        let failure = Failure::http(429, b"{}", Some("12"), now);
        assert_eq!(
            failure.retry_after.map(|r| r.delay),
            Some(Duration::from_secs(12))
        );
    }

    /// The waits in seconds until no attempt is made, at most 100, each
    /// attempt coming as far as `reach`.
    fn waits(reach: Reach, max_attempts: u32, draw: fn(u64) -> u64) -> Vec<f32> {
        let mut retries = Retries::default();
        std::iter::from_fn(|| retries.next(reach, max_attempts, None, draw))
            .map(|wait| wait.as_secs_f32())
            .take(100)
            .collect()
    }

    #[test]
    fn a_refused_request_is_sent_ten_times_with_waits_from_half_a_step_up() {
        assert_eq!(
            waits(Reach::Provider, 10, |max| max),
            [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 60.0, 60.0, 60.0]
        );
        assert_eq!(waits(Reach::Provider, 3, |_| 0), [0.5, 1.0]);
        assert!(waits(Reach::Provider, 1, |max| max).is_empty());
    }

    #[test]
    fn a_request_cut_after_its_output_began_is_sent_again_three_times() {
        assert_eq!(waits(Reach::Output, 10, |max| max), [1.0, 2.0, 4.0]);
        assert_eq!(waits(Reach::Output, 2, |max| max), [1.0]);
        let mut mixed = Retries::default();
        for _ in 0..3 {
            assert!(mixed.next(Reach::Output, 10, None, |max| max).is_some());
            assert!(mixed.next(Reach::Provider, 10, None, |max| max).is_some());
        }
        assert_eq!(mixed.next(Reach::Output, 10, None, |max| max), None);
    }

    #[test]
    fn a_known_endpoint_out_of_reach_is_tried_without_end_and_a_new_one_six_times() {
        let known = waits(Reach::Nowhere { known: true }, 10, |max| max);
        assert_eq!(known[..5], [5.0, 10.0, 20.0, 40.0, 60.0]);
        assert_eq!((known.len(), known[99]), (100, 60.0));
        assert!(waits(Reach::Nowhere { known: true }, 1, |max| max).is_empty());
        let new = waits(Reach::Nowhere { known: false }, 10, |max| max);
        assert_eq!(new, [1.0, 2.0, 4.0, 8.0, 16.0]);
    }

    #[test]
    fn an_outage_takes_no_attempt_from_the_requests_that_arrive() {
        let mut retries = Retries::default();
        let mut next = |reach| retries.next(reach, 3, None, |max| max);
        assert!(next(Reach::Provider).is_some());
        for _ in 0..50 {
            assert!(next(Reach::Nowhere { known: true }).is_some());
        }
        assert_eq!(next(Reach::Provider), Some(Duration::from_secs(2)));
        assert_eq!(
            next(Reach::Nowhere { known: true }),
            Some(Duration::from_secs(5))
        );
        assert_eq!(next(Reach::Provider), None);
    }

    #[test]
    fn a_wait_is_at_least_the_retry_after() {
        let wait = |after| {
            Retries::default().next(Reach::Provider, 10, Some(Duration::from_secs(after)), |m| m)
        };
        assert_eq!(wait(5), Some(Duration::from_secs(5)));
        assert_eq!(wait(0), Some(Duration::from_secs(1)));
        for _ in 0..100 {
            assert!(random_draw(1000) <= 1000);
        }
        assert_eq!(random_draw(0), 0);
    }
}
