//! Turn pieces that do not depend on the worker's state: the end records,
//! the binding a turn runs with, and the hold that stands in for a turn's
//! steps.

use std::process::{Command, Stdio};

use crate::protocol::{Effort, Reason, SessionState, TurnError, TurnStatus};
use crate::store::{ProviderRef, Queued};

/// Test hook, read from the worker's environment: while no provider runs
/// turns, a turn holds for this many seconds in a `sleep` process group,
/// so tests can interrupt it and watch its group. Unset or zero: the turn
/// ends at once.
const TEST_HOLD_VAR: &str = "CTX_AGENT_TEST_PLACEHOLDER_HOLD_S";

/// The hold in seconds, as `sleep` takes it, when the hook is set to a
/// positive decimal.
pub(super) fn test_hold() -> Option<String> {
    let value = std::env::var(TEST_HOLD_VAR).ok()?;
    let decimal = !value.is_empty()
        && value.bytes().all(|b| b.is_ascii_digit() || b == b'.')
        && value.bytes().filter(|&b| b == b'.').count() <= 1
        && value.bytes().any(|b| matches!(b, b'1'..=b'9'));
    decimal.then_some(value)
}

/// The command a held turn runs as its tool group.
pub(super) fn hold_command(seconds: &str) -> Command {
    let mut command = Command::new("sleep");
    command
        .arg(seconds)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    command
}

/// How a turn ends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum End {
    Completed,
    Failed {
        kind: Reason,
        message: String,
    },
    /// A client or the supervisor interrupted it.
    Interrupted,
    /// The session was ended during the turn.
    Killed,
    /// The transcript showed the turn in progress when the worker started.
    Stale,
}

impl End {
    /// The state, reason and turn status its record carries.
    pub(super) fn record(&self) -> (SessionState, Option<Reason>, TurnStatus) {
        match self {
            Self::Completed => (SessionState::Completed, None, TurnStatus::Completed),
            Self::Failed { kind, .. } => (SessionState::Failed, Some(*kind), TurnStatus::Failed),
            Self::Interrupted | Self::Stale => (
                SessionState::Completed,
                Some(Reason::Interrupted),
                TurnStatus::Interrupted,
            ),
            Self::Killed => (SessionState::Killed, None, TurnStatus::Interrupted),
        }
    }

    /// The `error` of the turn's `turn.finished`.
    pub(super) fn error(&self) -> Option<TurnError> {
        match self {
            Self::Failed { kind, message } => Some(TurnError {
                kind: *kind,
                message: message.clone(),
                http_status: None,
            }),
            _ => None,
        }
    }
}

/// A session binding: provider, model and effort.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Binding {
    pub(super) provider: ProviderRef,
    pub(super) model: String,
    pub(super) effort: Option<Effort>,
}

impl Binding {
    /// Applies the fields an input sets; an absent field changes nothing.
    pub(super) fn apply(
        &mut self,
        provider: Option<&ProviderRef>,
        model: Option<&str>,
        effort: Option<Effort>,
    ) {
        if let Some(provider) = provider {
            self.provider = provider.clone();
        }
        if let Some(model) = model {
            model.clone_into(&mut self.model);
        }
        if effort.is_some() {
            self.effort = effort;
        }
    }

    pub(super) fn apply_queued(&mut self, queued: &Queued) {
        self.apply(
            queued.provider.as_ref(),
            queued.model.as_deref(),
            queued.effort,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn later_inputs_win_per_field() {
        let mut binding = Binding {
            provider: ProviderRef::Profile("a".into()),
            model: "m1".into(),
            effort: Some(Effort::Low),
        };
        binding.apply(None, Some("m2"), None);
        binding.apply(
            Some(&ProviderRef::Profile("b".into())),
            None,
            Some(Effort::High),
        );
        assert_eq!(
            binding,
            Binding {
                provider: ProviderRef::Profile("b".into()),
                model: "m2".into(),
                effort: Some(Effort::High),
            }
        );
    }
}
