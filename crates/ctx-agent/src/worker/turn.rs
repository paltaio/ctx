//! Turn pieces that do not depend on the worker's state: the end records
//! and the binding a turn runs with.

use std::fmt::Write as _;

use crate::protocol::{Effort, Reason, SessionState, TurnError, TurnStatus};
use crate::store::{BindingRef, ProviderRef};

/// How a turn ends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum End {
    Completed,
    Failed {
        kind: Reason,
        message: String,
        /// The status of the provider response that failed it.
        http_status: Option<u16>,
    },
    /// The turn ran longer than `turn_max_s`.
    Timeout {
        limit_s: u32,
        /// The last failure of the provider request it was waiting for.
        cause: Option<String>,
    },
    /// A client or the supervisor interrupted it.
    Interrupted,
    /// The session was ended during the turn. Without `wake`, the end
    /// came from the parent's `agent_cancel`.
    Killed {
        wake: bool,
    },
    /// The transcript showed the turn in progress when the worker started.
    Stale,
}

impl End {
    /// A failure with no provider status.
    pub(super) fn failed(kind: Reason, message: impl Into<String>) -> Self {
        Self::Failed {
            kind,
            message: message.into(),
            http_status: None,
        }
    }

    /// The state, reason and turn status its record carries.
    pub(super) fn record(&self) -> (SessionState, Option<Reason>, TurnStatus) {
        match self {
            Self::Completed => (SessionState::Completed, None, TurnStatus::Completed),
            Self::Failed { kind, .. } => (SessionState::Failed, Some(*kind), TurnStatus::Failed),
            Self::Timeout { .. } => (
                SessionState::Failed,
                Some(Reason::TurnTimeout),
                TurnStatus::Timeout,
            ),
            Self::Interrupted | Self::Stale => (
                SessionState::Completed,
                Some(Reason::Interrupted),
                TurnStatus::Interrupted,
            ),
            Self::Killed { .. } => (SessionState::Killed, None, TurnStatus::Interrupted),
        }
    }

    /// The `error` of the turn's `turn.finished`.
    pub(super) fn error(&self) -> Option<TurnError> {
        match self {
            Self::Failed {
                kind,
                message,
                http_status,
            } => Some(TurnError {
                kind: *kind,
                message: message.clone(),
                http_status: *http_status,
            }),
            Self::Timeout { limit_s, cause } => {
                let mut message = format!("the turn ran longer than turn_max_s ({limit_s} s)");
                if let Some(cause) = cause {
                    let _ = write!(message, "; the last provider attempt failed: {cause}");
                }
                Some(TurnError {
                    kind: Reason::TurnTimeout,
                    message,
                    http_status: None,
                })
            }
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

impl From<BindingRef<'_>> for Binding {
    fn from(binding: BindingRef<'_>) -> Self {
        Self {
            provider: binding.provider.clone(),
            model: binding.model.to_owned(),
            effort: binding.effort,
        }
    }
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
