use serde::{Deserialize, Serialize};

/// The error of a failed response. Messages are human-readable and
/// unstable; clients branch on `code` and `reason` only.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireError {
    pub code: ErrorCode,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<ErrorReason>,
}

impl WireError {
    pub fn new(code: ErrorCode, reason: Option<ErrorReason>, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            reason,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorCode {
    Invalid,
    Unsupported,
    NotFound,
    Stale,
    Denied,
    Conflict,
    Internal,
    /// A code this build does not know; never sent.
    #[serde(other)]
    Unknown,
}

/// Refines a `denied` or `conflict` code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorReason {
    /// With `denied`: a capacity limit was reached.
    AtCapacity,
    /// With `conflict`: a turn is in progress.
    Busy,
    /// With `conflict`: the session was killed.
    Ended,
    /// With `conflict`: another process holds the session lock.
    OwnedElsewhere,
    /// A reason this build does not know; never sent.
    #[serde(other)]
    Unknown,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::tests::value_round_trip;

    #[test]
    fn every_code_and_reason_round_trips() {
        for (code, wire) in [
            (ErrorCode::Invalid, "invalid"),
            (ErrorCode::Unsupported, "unsupported"),
            (ErrorCode::NotFound, "not_found"),
            (ErrorCode::Stale, "stale"),
            (ErrorCode::Denied, "denied"),
            (ErrorCode::Conflict, "conflict"),
            (ErrorCode::Internal, "internal"),
        ] {
            let text = format!(r#"{{"code":"{wire}","message":"m"}}"#);
            let error: WireError = value_round_trip(&text);
            assert_eq!(error.code, code);
        }
        for (reason, wire) in [
            (ErrorReason::AtCapacity, "at_capacity"),
            (ErrorReason::Busy, "busy"),
            (ErrorReason::Ended, "ended"),
            (ErrorReason::OwnedElsewhere, "owned_elsewhere"),
        ] {
            let text = format!(r#"{{"code":"conflict","message":"m","reason":"{wire}"}}"#);
            let error: WireError = value_round_trip(&text);
            assert_eq!(error.reason, Some(reason));
        }
    }
}
