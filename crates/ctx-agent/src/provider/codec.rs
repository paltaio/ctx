//! What the codecs share: the request, the reading of an event, the tool
//! choice and the stops of a refusal.

use std::collections::BTreeMap;

use serde_json::Value;

use super::http::HttpRequest;
use super::message::{StepStop, ToolChoice};
use super::retry::{Failure, cut};
use crate::protocol::InlineProvider;

/// Refusal messages are kept up to this many bytes.
const REFUSAL_BYTES: usize = 2048;

/// The JSON of a stream event's data.
pub(super) fn event(data: &str) -> Result<Value, Failure> {
    serde_json::from_slice(data.as_bytes())
        .map_err(|_| Failure::network("the stream sent an event that is not JSON"))
}

/// The request that sends the JSON `body` to `path` under the binding's
/// base URL: the content type, `headers`, then the binding's own headers,
/// each replacing a header of the same name.
pub(super) fn json_request(
    provider: &InlineProvider,
    path: &str,
    mut headers: Vec<(String, String)>,
    body: Vec<u8>,
) -> HttpRequest {
    headers.insert(
        0,
        ("content-type".to_owned(), "application/json".to_owned()),
    );
    replace_headers(&mut headers, &provider.headers);
    HttpRequest {
        url: format!("{}{path}", provider.base_url.trim_end_matches('/')),
        headers,
        body,
    }
}

/// Adds each of `extra` in place of a header of the same name, compared
/// ignoring ASCII case.
pub(crate) fn replace_headers(
    headers: &mut Vec<(String, String)>,
    extra: &BTreeMap<String, String>,
) {
    for (name, value) in extra {
        headers.retain(|(set, _)| !set.eq_ignore_ascii_case(name));
        headers.push((name.clone(), value.clone()));
    }
}

/// [`json_request`] with a bearer `authorization` when the binding has a
/// key.
pub(super) fn bearer_request(provider: &InlineProvider, path: &str, body: Vec<u8>) -> HttpRequest {
    let key = provider.api_key.as_ref();
    let bearer = key.map(|key| {
        (
            "authorization".to_owned(),
            format!("Bearer {}", key.expose()),
        )
    });
    json_request(provider, path, bearer.into_iter().collect(), body)
}

/// The `tool_choice` of a request that offers tools.
pub(super) fn tool_choice(choice: ToolChoice) -> &'static str {
    match choice {
        ToolChoice::Auto => "auto",
        ToolChoice::None => "none",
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
