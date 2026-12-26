use std::collections::BTreeMap;
use std::fmt;

use serde::de::{self, Deserializer, MapAccess, Visitor};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::field;
use super::request::Effort;

/// A provider binding: a configured profile by name, or an inline provider
/// object.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub enum ProviderSpec {
    Profile(String),
    Inline(Box<InlineProvider>),
}

impl<'de> Deserialize<'de> for ProviderSpec {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct SpecVisitor;

        impl<'de> Visitor<'de> for SpecVisitor {
            type Value = ProviderSpec;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a provider profile name or an inline provider object")
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<ProviderSpec, E> {
                Ok(ProviderSpec::Profile(v.to_owned()))
            }

            fn visit_string<E: de::Error>(self, v: String) -> Result<ProviderSpec, E> {
                Ok(ProviderSpec::Profile(v))
            }

            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<ProviderSpec, A::Error> {
                let fields = Map::deserialize(de::value::MapAccessDeserializer::new(map))?;
                for key in ["api_key_env", "api_key_file"] {
                    if fields.get(key).is_some_and(|v| !v.is_null()) {
                        return Err(de::Error::custom(format_args!(
                            "{key} is not accepted in an inline provider; send api_key"
                        )));
                    }
                }
                InlineProvider::deserialize(Value::Object(fields))
                    .map(|provider| ProviderSpec::Inline(Box::new(provider)))
                    .map_err(de::Error::custom)
            }
        }

        deserializer.deserialize_any(SpecVisitor)
    }
}

/// A credential string. `Debug` prints `Secret(..)`; on the wire it is the
/// plain string.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Secret(String);

impl Secret {
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    pub fn expose(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for Secret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Secret(..)")
    }
}

/// Formats a header map as the list of its names, leaving the values out.
pub(crate) fn header_names(headers: &BTreeMap<String, String>) -> impl fmt::Debug + '_ {
    fmt::from_fn(|f| f.debug_list().entries(headers.keys()).finish())
}

/// A provider given in full by the client. The key is a literal; in a
/// [`ProviderSpec`], `api_key_env` and `api_key_file` are rejected.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct InlineProvider {
    pub dialect: Dialect,
    pub base_url: String,
    /// Allows a plain-text `base_url` to a host that is not loopback.
    #[serde(
        default,
        deserialize_with = "field::or_default",
        skip_serializing_if = "std::ops::Not::not"
    )]
    pub allow_http: bool,
    /// Absent for keyless local servers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<Secret>,
    /// Anthropic only; `x-api-key` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth: Option<Auth>,
    /// Extra request headers.
    #[serde(
        default,
        deserialize_with = "field::or_default",
        skip_serializing_if = "BTreeMap::is_empty"
    )]
    pub headers: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_model: Option<String>,
    /// Overrides for every model of this provider.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capabilities: Option<Capabilities>,
    /// Per-model overrides keyed by a glob over the full model id.
    #[serde(
        default,
        deserialize_with = "field::or_default",
        skip_serializing_if = "BTreeMap::is_empty"
    )]
    pub models: BTreeMap<String, Capabilities>,
}

impl fmt::Debug for InlineProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InlineProvider")
            .field("dialect", &self.dialect)
            .field("base_url", &self.base_url)
            .field("allow_http", &self.allow_http)
            .field("api_key", &self.api_key)
            .field("auth", &self.auth)
            .field("headers", &header_names(&self.headers))
            .field("default_model", &self.default_model)
            .field("capabilities", &self.capabilities)
            .field("models", &self.models)
            .finish()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Dialect {
    Anthropic,
    Responses,
    Chat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Auth {
    #[serde(rename = "x-api-key")]
    XApiKey,
    #[serde(rename = "bearer")]
    Bearer,
    #[serde(rename = "both")]
    Both,
}

/// Capability overrides; a set field replaces the value it names.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Capabilities {
    /// Context window, in tokens.
    #[serde(
        default,
        deserialize_with = "field::positive_safe_u64",
        skip_serializing_if = "Option::is_none"
    )]
    pub window: Option<u64>,
    /// Compaction ceiling cap in tokens; `0` turns the cap off.
    #[serde(
        default,
        deserialize_with = "field::safe_u64",
        skip_serializing_if = "Option::is_none"
    )]
    pub compact_at: Option<u64>,
    /// Provider output ceiling, in tokens.
    #[serde(
        default,
        deserialize_with = "field::positive_safe_u64",
        skip_serializing_if = "Option::is_none"
    )]
    pub max_output: Option<u64>,
    /// Output cap sent per request, in tokens.
    #[serde(
        default,
        deserialize_with = "field::positive_safe_u64",
        skip_serializing_if = "Option::is_none"
    )]
    pub max_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<Thinking>,
    /// How effort `none` is expressed on Anthropic.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_off: Option<ThinkingOff>,
    /// Anthropic thinking blocks are bound to the unchanged prefix.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub binding: Option<bool>,
    /// Accepted effort values.
    #[serde(
        default,
        deserialize_with = "field::known_efforts",
        skip_serializing_if = "Option::is_none"
    )]
    pub efforts: Option<Vec<Effort>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat_tools: Option<ChatTools>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_input: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pdf_input: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens_field: Option<MaxTokensField>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_role: Option<SystemRole>,
    /// Field written back on replayed Chat assistant messages.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_echo: Option<ReasoningEcho>,
    /// Every replayed Chat assistant message must carry the echo field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_required: Option<bool>,
    /// Responses: send `reasoning.summary: "auto"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_summary: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache: Option<CacheMode>,
    /// Chat: send `stream_options.include_usage`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_usage: Option<bool>,
    /// The server drops old messages instead of failing on overflow.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub silent_truncation: Option<bool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Thinking {
    Adaptive,
    Budget,
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThinkingOff {
    Disabled,
    BetweenTools,
    /// Effort `none` is invalid.
    Never,
}

/// Tool calling on the Chat dialect.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatTools {
    Yes,
    /// Only with `reasoning_effort: "none"`.
    EffortNone,
    No,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaxTokensField {
    MaxTokens,
    MaxCompletionTokens,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SystemRole {
    System,
    Developer,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningEcho {
    None,
    ReasoningContent,
    Reasoning,
    ReasoningDetails,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheMode {
    Anthropic,
    OpenaiKey,
    ChatCacheControl,
    None,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::tests::value_round_trip;

    #[test]
    fn profile_name_and_inline_object_both_parse() {
        assert_eq!(
            value_round_trip::<ProviderSpec>(r#""anthropic""#),
            ProviderSpec::Profile("anthropic".into())
        );
        let spec: ProviderSpec = value_round_trip(
            r#"{
                "dialect": "anthropic",
                "base_url": "https://openrouter.ai/api",
                "allow_http": true,
                "api_key": "sk-test",
                "auth": "x-api-key",
                "headers": {"X-OpenRouter-Title": "glkvm"},
                "default_model": "anthropic/claude-sonnet-5-5",
                "capabilities": {
                    "window": 1000000, "max_output": 128000, "max_tokens": 32000,
                    "thinking": "adaptive", "thinking_off": "between_tools", "binding": true,
                    "efforts": ["low", "medium", "high", "xhigh", "max"],
                    "chat_tools": "effort_none", "image_input": true, "pdf_input": false,
                    "max_tokens_field": "max_completion_tokens", "system_role": "developer",
                    "reasoning_echo": "reasoning_details", "reasoning_required": false,
                    "reasoning_summary": true, "cache": "chat_cache_control",
                    "stream_usage": true, "silent_truncation": false
                },
                "models": {"*haiku*": {"window": 200000, "cache": "openai_key"}}
            }"#,
        );
        let ProviderSpec::Inline(provider) = spec else {
            unreachable!("input is an inline provider");
        };
        assert_eq!(provider.dialect, Dialect::Anthropic);
        assert_eq!(
            provider.api_key.as_ref().map(Secret::expose),
            Some("sk-test")
        );
        assert_eq!(provider.auth, Some(Auth::XApiKey));
        assert_eq!(provider.models["*haiku*"].cache, Some(CacheMode::OpenaiKey));
    }

    #[test]
    fn every_enum_value_round_trips() {
        for text in [
            r#"{"dialect":"responses","base_url":"https://api.openai.com/v1","auth":"bearer","capabilities":{"thinking":"budget","thinking_off":"disabled","chat_tools":"yes","max_tokens_field":"max_tokens","system_role":"system","reasoning_echo":"reasoning_content","cache":"anthropic"}}"#,
            r#"{"dialect":"chat","base_url":"http://localhost:11434/v1","auth":"both","capabilities":{"thinking":"none","thinking_off":"never","chat_tools":"no","reasoning_echo":"reasoning","cache":"none"}}"#,
            r#"{"dialect":"chat","base_url":"https://api.deepseek.com","capabilities":{"reasoning_echo":"none","efforts":["none","minimal"]}}"#,
        ] {
            value_round_trip::<InlineProvider>(text);
        }
    }

    #[test]
    fn key_indirection_is_rejected() {
        for (key, value) in [
            ("api_key_env", "DEEPSEEK_API_KEY"),
            ("api_key_file", "/etc/ctx-agent/deepseek.key"),
        ] {
            let spec = serde_json::json!({
                "dialect": "chat",
                "base_url": "https://api.deepseek.com",
                key: value,
            });
            let err = serde_json::from_value::<ProviderSpec>(spec)
                .expect_err("key indirection must be rejected");
            assert!(err.to_string().contains(key), "{err}");
        }
    }

    #[test]
    fn null_fields_read_as_absent() {
        let spec: ProviderSpec = serde_json::from_value(serde_json::json!({
            "dialect": "chat", "base_url": "https://api.deepseek.com",
            "api_key": null, "api_key_env": null, "headers": null, "models": null,
            "capabilities": {"window": null}
        }))
        .expect("null fields are absent");
        assert_eq!(
            serde_json::to_value(spec).expect("serializes"),
            serde_json::json!({
                "dialect": "chat", "base_url": "https://api.deepseek.com", "capabilities": {}
            })
        );
    }

    #[test]
    fn integers_above_2_pow_53_are_rejected() {
        let window =
            |n: u64| serde_json::from_value::<Capabilities>(serde_json::json!({ "window": n }));
        assert!(window((1 << 53) - 1).is_ok());
        assert!(window(1 << 53).is_err());
    }

    #[test]
    fn token_counts_of_zero_are_rejected() {
        for field in ["window", "max_output", "max_tokens"] {
            let err = serde_json::from_value::<Capabilities>(serde_json::json!({ field: 0 }))
                .expect_err("0 is below the minimum");
            assert!(err.to_string().contains("0 is below 1"), "{field}: {err}");
            assert!(
                serde_json::from_value::<Capabilities>(serde_json::json!({ field: 1 })).is_ok(),
                "{field}"
            );
        }
        let spec = serde_json::json!({
            "dialect": "chat", "base_url": "https://api.deepseek.com",
            "models": {"*": {"window": 0}}
        });
        assert!(serde_json::from_value::<ProviderSpec>(spec).is_err());
    }
}
