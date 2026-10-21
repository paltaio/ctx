//! What the Responses and Chat Completions codecs share: the bearer
//! request with its body keys in a fixed order, and the stops of a
//! refusal.

use serde_json::Value;

use super::http::HttpRequest;
use super::message::{StepStop, ToolChoice};
use super::retry::cut;
use crate::protocol::InlineProvider;

/// Refusal messages are kept up to this many bytes.
const REFUSAL_BYTES: usize = 2048;

/// The request that sends `body` to `path` under the binding's base URL
/// with [`bearer_headers`].
pub(super) fn bearer_request(
    provider: &InlineProvider,
    path: &str,
    body: &[(&str, Value)],
) -> HttpRequest {
    HttpRequest {
        url: format!("{}{path}", provider.base_url.trim_end_matches('/')),
        headers: bearer_headers(provider),
        body: object(body).into_bytes(),
    }
}

/// The JSON content type, a bearer `authorization` when the binding has a
/// key, then the binding's own headers, each replacing a header of the
/// same name.
fn bearer_headers(provider: &InlineProvider) -> Vec<(String, String)> {
    let mut headers = vec![("content-type".to_owned(), "application/json".to_owned())];
    if let Some(key) = &provider.api_key {
        headers.push((
            "authorization".to_owned(),
            format!("Bearer {}", key.expose()),
        ));
    }
    for (name, value) in &provider.headers {
        headers.retain(|(set, _)| !set.eq_ignore_ascii_case(name));
        headers.push((name.clone(), value.clone()));
    }
    headers
}

/// A JSON object with its keys in the given order.
fn object(fields: &[(&str, Value)]) -> String {
    let fields: Vec<String> = fields
        .iter()
        .map(|(name, value)| format!("{}:{value}", Value::from(*name)))
        .collect();
    format!("{{{}}}", fields.join(","))
}

/// The `tool_choice` of a request that offers tools.
pub(super) fn tool_choice(choice: ToolChoice) -> Value {
    match choice {
        ToolChoice::Auto => "auto".into(),
        ToolChoice::None => "none".into(),
    }
}

/// The stop of an output the model refused with `text`.
pub(super) fn refusal_stop(text: &str) -> StepStop {
    let message = format!("the model refused the request: {text}");
    StepStop::Refusal {
        message: cut(&message, REFUSAL_BYTES).to_owned(),
    }
}

/// The stop of an output the provider's content filter ended.
pub(super) fn content_filter_stop() -> StepStop {
    StepStop::Refusal {
        message: "the provider's content filter stopped the output".to_owned(),
    }
}
