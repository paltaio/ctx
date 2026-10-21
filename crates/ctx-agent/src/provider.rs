//! Provider requests: the neutral conversation a request is rendered from,
//! the capability set of a model, the fields that carry effort and the
//! output cap, and the token accounting that sizes the context.

mod capability;
mod effort;
mod message;
mod tokens;

#[cfg(test)]
pub(crate) mod fake;
#[cfg(test)]
mod fake_tests;

pub use capability::{BindingError, CapabilitySet, CapabilitySource, WINDOW_MARGIN, check_binding};
pub use effort::{RequestFields, request_fields, sent_max_tokens};
pub use message::{
    AssistantMessage, Endpoint, Message, Replay, StepOutput, StepStop, ToolResultMessage,
    anthropic_tool_id, parse_arguments,
};
pub use tokens::{Accounting, Estimate, Projection, ceiling, normalize_usage};
