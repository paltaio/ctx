//! Shared pending-wait watches: the single-winner claim state behind
//! questions and approvals. The harness opens a watch per wait and blocks
//! helpers on it; every resolution path - an answer, a `ttl_s` expiry, a
//! timeout deny, an engine switch expiring the agent's waits - claims the
//! watch under its lock first, so exactly one outcome wins and answers
//! arriving after it read as stale.

use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard, PoisonError};

use serde_json::Value;
use tokio::sync::watch;

use crate::wire::QuestionSpec;

/// How an open question resolved: the delivered answers object, stamped
/// with `source`, or an expiry. Expiry never carries an answer value.
#[derive(Debug, Clone)]
pub enum QuestionOutcome {
    Answer(Value),
    Expired,
}

/// One question form the harness has open: where it lives, the validated
/// form spec answers validate against, and the channel its outcome is
/// delivered through. The watch holds `None` until resolved; blocking
/// helpers and `wait` pollers subscribe to it.
#[derive(Debug)]
pub struct Question {
    pub sid: String,
    pub questions: Vec<QuestionSpec>,
    pub tx: watch::Sender<Option<QuestionOutcome>>,
}

/// An approval's answer.
#[derive(Debug, Clone)]
pub struct Verdict {
    pub allow: bool,
    pub reason: Option<String>,
}

impl Verdict {
    /// The standard timeout deny.
    fn timeout_deny() -> Self {
        Self {
            allow: false,
            reason: Some("approval timed out".to_owned()),
        }
    }

    /// The answer as readable text, used for denial error lines and for
    /// the injected message after a detach.
    pub fn text(&self) -> String {
        match (self.allow, &self.reason) {
            (true, _) => "allowed".to_owned(),
            (false, Some(reason)) => format!("denied: {reason}"),
            (false, None) => "denied".to_owned(),
        }
    }
}

/// One approval the harness has open.
#[derive(Debug)]
pub struct Approval {
    pub sid: String,
    pub tx: watch::Sender<Option<Verdict>>,
}

/// How a claim over one watch resolved.
enum Claim {
    /// This call recorded the outcome; later answers read as stale.
    Won,
    /// An answer was recorded first; its own path settles the wait.
    Lost,
    /// The id has no watch: no helper was ever blocked on it.
    NoWatch,
}

/// The open watches, shared between the harness (which registers them
/// and blocks helpers on them) and the session tasks (whose engine
/// switches expire them).
#[derive(Debug, Default)]
pub struct Waits {
    questions: Mutex<HashMap<String, Question>>,
    approvals: Mutex<HashMap<String, Approval>>,
}

impl Waits {
    pub fn questions(&self) -> MutexGuard<'_, HashMap<String, Question>> {
        self.questions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    pub fn approvals(&self) -> MutexGuard<'_, HashMap<String, Approval>> {
        self.approvals
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Marks a still-open question expired under the questions lock.
    fn mark_expired(&self, id: &str) -> Claim {
        let questions = self.questions();
        match questions.get(id) {
            Some(question) if question.tx.borrow().is_none() => {
                question.tx.send_replace(Some(QuestionOutcome::Expired));
                Claim::Won
            }
            Some(_) => Claim::Lost,
            None => Claim::NoWatch,
        }
    }

    /// Records the standard timeout deny on a still-open approval under
    /// the approvals lock; the verdict returned alongside the claim is
    /// the winning one (a racing answer's, when the claim was lost).
    fn mark_denied(&self, id: &str) -> (Claim, Verdict) {
        let deny = Verdict::timeout_deny();
        let approvals = self.approvals();
        match approvals.get(id) {
            Some(approval) if approval.tx.borrow().is_none() => {
                approval.tx.send_replace(Some(deny.clone()));
                (Claim::Won, deny)
            }
            Some(approval) => (
                Claim::Lost,
                approval
                    .tx
                    .borrow()
                    .clone()
                    .expect("checked to be answered"),
            ),
            None => (Claim::NoWatch, deny),
        }
    }

    /// Claims a `ttl_s` expiry for a question, returning whether this
    /// call won the single-winner claim.
    pub fn claim_expiry(&self, id: &str) -> bool {
        matches!(self.mark_expired(id), Claim::Won)
    }

    /// Claims a question's expiry for an engine switch: as
    /// [`Waits::claim_expiry`], except a question with no watch is
    /// claimed trivially - nothing else can settle it.
    pub fn claim_switch_expiry(&self, id: &str) -> bool {
        !matches!(self.mark_expired(id), Claim::Lost)
    }

    /// Claims the standard timeout deny for an approval: if the watch is
    /// still unanswered this records the deny, making any later answer
    /// stale; if an answer raced in, that answer wins instead. Returns
    /// the winning verdict.
    pub fn claim_timeout_deny(&self, id: &str) -> Verdict {
        self.mark_denied(id).1
    }

    /// Claims the standard timeout deny for an approval whose window
    /// lapsed, as [`Waits::claim_timeout_deny`]: `None` when the deny won
    /// (or the approval has no watch), the recorded answer when one raced
    /// in first.
    pub fn claim_lapse(&self, id: &str) -> Option<Verdict> {
        match self.mark_denied(id) {
            (Claim::Lost, verdict) => Some(verdict),
            (Claim::Won | Claim::NoWatch, _) => None,
        }
    }

    /// Claims an approval's deny for an engine switch: the standard
    /// timeout deny's text when this call wins the claim (an approval
    /// with no watch is claimed trivially), `None` when an answer
    /// already won - that answer's own path settles the wait.
    pub fn claim_switch_deny(&self, id: &str) -> Option<String> {
        match self.mark_denied(id) {
            (Claim::Lost, _) => None,
            (_, verdict) => Some(verdict.text()),
        }
    }
}
