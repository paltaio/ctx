//! Provider requests: the neutral conversation a request is rendered from,
//! the capability set of a model, the fields that carry effort and the
//! output cap, the token accounting that sizes the context, the dialect
//! codecs, and the attempts that carry a step to the provider.

pub mod anthropic;
mod attachment;
mod body;
mod capability;
pub mod chat;
mod codec;
mod effort;
pub mod http;
mod message;
mod response;
pub mod responses;
mod retry;
mod sse;
mod tokens;

#[cfg(test)]
mod canonical_tests;
#[cfg(test)]
pub(crate) mod fake;
#[cfg(test)]
mod fake_tests;
#[cfg(test)]
pub(crate) mod test_support;

pub use capability::{BindingError, CapabilitySet, CapabilitySource, WINDOW_MARGIN, check_binding};
pub(crate) use codec::replace_headers;
pub use effort::{RequestFields, request_fields, sent_max_tokens};
pub use message::{
    AssistantMessage, CLEARED_RESULT, EVENT_HEAD, Emit, Endpoint, Message, Messages, Replay,
    RequestInput, ResultIds, Sent, StepId, StepOutput, StepStop, ToolChoice, ToolDef,
    ToolResultMessage, compaction_text, event_text, parse_arguments, wire_tool_id,
};
pub use response::{Outcome, Response};
pub(crate) use retry::cut;
pub use retry::{Failure, FailureKind, Reach, Retries, RetryAfter, ThinkingFix, random_draw};
pub use tokens::{
    Accounting, Estimate, Projection, ceiling, item_estimate, normalize_usage, request_overhead,
};
