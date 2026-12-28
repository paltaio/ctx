//! The top-level request fields that carry a session's effort and the
//! output cap, per dialect.
//!
//! With no session effort, no effort field is sent and the provider's
//! default applies; adaptive Anthropic models still get adaptive thinking
//! with summarized display when reasoning is shown. On a model whose
//! thinking blocks are bound to the unchanged prefix, an `adaptive` or
//! `enabled` thinking object asks the provider to drop a mismatched block,
//! and an adaptive model of that kind always gets a thinking object.

use serde_json::{Map, Value, json};

use super::capability::{BindingError, CapabilitySet};
use crate::protocol::{ChatTools, Dialect, Effort, MaxTokensField, Thinking, ThinkingOff};

/// `max_tokens` is raised to the thinking budget plus this when lower.
const BUDGET_HEADROOM: u64 = 4096;

/// Fields to set on a request body.
#[derive(Debug, Clone, PartialEq)]
pub struct RequestFields {
    pub fields: Map<String, Value>,
    /// The session's effort has no effect on this model: Chat sends `none`
    /// for a model that takes tools only then, and an Anthropic model with
    /// no thinking control gets no effort field. Logged once per session.
    pub effort_ignored: bool,
}

/// The fields for `effort` on a model with `caps`. `show_reasoning` asks
/// for readable reasoning summaries.
pub fn request_fields(
    dialect: Dialect,
    model: &str,
    caps: &CapabilitySet,
    effort: Option<Effort>,
    show_reasoning: bool,
) -> Result<RequestFields, BindingError> {
    let max_tokens = caps.checked_max_tokens(dialect, model, effort)?;
    let mut fields = Map::new();
    let mut effort_ignored = false;
    match dialect {
        Dialect::Anthropic => {
            effort_ignored = caps.thinking == Thinking::None && effort.is_some();
            anthropic(&mut fields, caps, effort, show_reasoning);
            if let Some(max_tokens) = max_tokens {
                fields.insert("max_tokens".into(), max_tokens.into());
            }
        }
        Dialect::Responses => {
            if let Some(max_tokens) = max_tokens {
                fields.insert("max_output_tokens".into(), max_tokens.into());
            }
            let mut reasoning = Map::new();
            if let Some(effort) = effort {
                reasoning.insert("effort".into(), effort.as_str().into());
            }
            if caps.reasoning_summary && show_reasoning && effort != Some(Effort::None) {
                reasoning.insert("summary".into(), "auto".into());
            }
            // A model that takes no effort refuses a `reasoning` object.
            if !reasoning.is_empty() && !caps.efforts.is_empty() {
                fields.insert("reasoning".into(), reasoning.into());
            }
        }
        Dialect::Chat => {
            if let Some(max_tokens) = max_tokens {
                let name = match caps.max_tokens_field {
                    MaxTokensField::MaxTokens => "max_tokens",
                    MaxTokensField::MaxCompletionTokens => "max_completion_tokens",
                };
                fields.insert(name.into(), max_tokens.into());
            }
            let sent = if caps.chat_tools == ChatTools::EffortNone {
                effort_ignored = effort.is_some_and(|e| e != Effort::None);
                Some(Effort::None)
            } else {
                effort
            };
            if let Some(effort) = sent {
                fields.insert("reasoning_effort".into(), effort.as_str().into());
            }
        }
    }
    Ok(RequestFields {
        fields,
        effort_ignored,
    })
}

/// The output cap a request sends, or `None` when it sends no cap.
///
/// # Errors
/// Returns a binding error if the provider cannot fit the thinking
/// budget and the space reserved for the answer.
pub fn sent_max_tokens(
    dialect: Dialect,
    caps: &CapabilitySet,
    effort: Option<Effort>,
) -> Result<Option<u64>, BindingError> {
    let mut tokens = caps.max_tokens;
    if dialect == Dialect::Anthropic
        && caps.thinking == Thinking::Budget
        && let Some(budget) = effort.and_then(thinking_budget)
    {
        let minimum = budget + BUDGET_HEADROOM;
        if let Some(max_output) = caps.max_output
            && max_output < minimum
        {
            return Err(BindingError::ThinkingBudget {
                budget,
                minimum,
                max_output,
            });
        }
        tokens = Some(tokens.unwrap_or(0).max(minimum));
    }
    if let Some(limit) = caps.max_output {
        tokens = tokens.map(|cap| cap.min(limit));
    }
    Ok(tokens)
}

/// The `thinking` and `output_config` fields. Effort `none` with
/// `thinking_off: never` is refused before this runs.
fn anthropic(
    fields: &mut Map<String, Value>,
    caps: &CapabilitySet,
    effort: Option<Effort>,
    show_reasoning: bool,
) {
    let display = if show_reasoning {
        "summarized"
    } else {
        "omitted"
    };
    let adaptive = json!({"type": "adaptive", "display": display});
    let thinking = match (caps.thinking, effort) {
        (Thinking::Adaptive, None) => show_reasoning.then_some(adaptive),
        (Thinking::Adaptive, Some(Effort::None)) => match caps.thinking_off {
            ThinkingOff::Disabled => Some(json!({"type": "disabled"})),
            ThinkingOff::BetweenTools => Some(json!({"type": "between_tools"})),
            ThinkingOff::Never => None,
        },
        (Thinking::Adaptive, Some(effort)) => {
            let sent = if effort == Effort::Minimal {
                Effort::Low
            } else {
                effort
            };
            fields.insert("output_config".into(), json!({"effort": sent.as_str()}));
            Some(adaptive)
        }
        (Thinking::Budget, Some(effort)) => thinking_budget(effort)
            .map(|budget| json!({"type": "enabled", "budget_tokens": budget})),
        (Thinking::Budget | Thinking::None, _) => None,
    };
    let thinking = match thinking {
        None if caps.binding && caps.thinking == Thinking::Adaptive => {
            Some(json!({"type": "adaptive", "display": "omitted"}))
        }
        thinking => thinking,
    };
    if let Some(mut thinking) = thinking {
        // The provider refuses `block_binding` inside `disabled` and
        // `between_tools`.
        let bindable = matches!(thinking["type"].as_str(), Some("adaptive" | "enabled"));
        if caps.binding && bindable {
            thinking["block_binding"] = json!({"prefix_mismatch_behavior": "drop_block"});
        }
        fields.insert("thinking".into(), thinking);
    }
}

/// `budget_tokens` for budget-thinking models; `None` sends no thinking.
fn thinking_budget(effort: Effort) -> Option<u64> {
    match effort {
        Effort::None | Effort::Unknown => None,
        Effort::Minimal => Some(1024),
        Effort::Low => Some(2048),
        Effort::Medium => Some(8192),
        Effort::High => Some(16_384),
        Effort::Xhigh => Some(24_576),
        Effort::Max => Some(31_744),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::provider::CapabilitySource;

    fn caps(dialect: Dialect, base_url: &str, model: &str) -> CapabilitySet {
        let models = BTreeMap::new();
        CapabilitySet::resolve(
            CapabilitySource {
                dialect,
                base_url,
                capabilities: None,
                models: &models,
            },
            model,
        )
    }

    fn fields(
        dialect: Dialect,
        base_url: &str,
        model: &str,
        effort: Option<Effort>,
        show: bool,
    ) -> Value {
        let caps = caps(dialect, base_url, model);
        Value::Object(
            request_fields(dialect, model, &caps, effort, show)
                .expect("effort is accepted")
                .fields,
        )
    }

    const ANTHROPIC: &str = "https://api.anthropic.com";

    const DROP: &str = "drop_block";

    #[test]
    fn adaptive_models_without_prefix_binding() {
        let opus =
            |effort, show| fields(Dialect::Anthropic, ANTHROPIC, "claude-opus-5", effort, show);
        assert_eq!(
            opus(None, true),
            json!({"thinking": {"type": "adaptive", "display": "summarized"}, "max_tokens": 64000})
        );
        assert_eq!(opus(None, false), json!({"max_tokens": 64000}));
        assert_eq!(
            opus(Some(Effort::High), false),
            json!({
                "output_config": {"effort": "high"},
                "thinking": {"type": "adaptive", "display": "omitted"},
                "max_tokens": 64000
            })
        );
        assert_eq!(
            opus(Some(Effort::None), true),
            json!({"thinking": {"type": "disabled"}, "max_tokens": 64000})
        );
        let minimal = opus(Some(Effort::Minimal), true);
        assert_eq!(minimal["output_config"], json!({"effort": "low"}));
        assert_eq!(minimal["thinking"]["type"], "adaptive");
        let older = fields(
            Dialect::Anthropic,
            ANTHROPIC,
            "claude-opus-4-7",
            Some(Effort::None),
            true,
        );
        assert_eq!(older["thinking"], json!({"type": "disabled"}));
    }

    #[test]
    fn prefix_bound_models_ask_adaptive_and_enabled_thinking_to_drop_mismatched_blocks() {
        let block_binding = json!({"prefix_mismatch_behavior": DROP});
        let haiku = fields(
            Dialect::Anthropic,
            ANTHROPIC,
            "claude-haiku-5-5",
            None,
            false,
        );
        assert_eq!(
            haiku["thinking"],
            json!({"type": "adaptive", "display": "omitted", "block_binding": block_binding}),
            "nothing else would be sent"
        );
        let opus = fields(
            Dialect::Anthropic,
            ANTHROPIC,
            "claude-opus-5-5",
            Some(Effort::Max),
            true,
        );
        assert_eq!(
            opus["thinking"],
            json!({"type": "adaptive", "display": "summarized", "block_binding": block_binding})
        );
        assert_eq!(opus["output_config"], json!({"effort": "max"}));
        let disabled = fields(
            Dialect::Anthropic,
            ANTHROPIC,
            "claude-haiku-5-5",
            Some(Effort::None),
            true,
        );
        assert_eq!(
            disabled,
            json!({"thinking": {"type": "disabled"}, "max_tokens": 64000})
        );
        let between = fields(
            Dialect::Anthropic,
            ANTHROPIC,
            "claude-sonnet-5-5",
            Some(Effort::None),
            true,
        );
        assert_eq!(between["thinking"], json!({"type": "between_tools"}));
        assert!(between.get("output_config").is_none());
        let mut budget = caps(Dialect::Anthropic, ANTHROPIC, "claude-sonnet-5-5");
        budget.thinking = Thinking::Budget;
        let sent = request_fields(
            Dialect::Anthropic,
            "claude-sonnet-5-5",
            &budget,
            Some(Effort::Low),
            true,
        )
        .expect("low is accepted");
        assert_eq!(
            sent.fields["thinking"],
            json!({"type": "enabled", "budget_tokens": 2048, "block_binding": block_binding})
        );
    }

    #[test]
    fn budget_anthropic_models() {
        let model = "claude-sonnet-4-5";
        let sonnet = |effort| fields(Dialect::Anthropic, ANTHROPIC, model, effort, true);
        assert_eq!(sonnet(None), json!({"max_tokens": 32000}));
        assert_eq!(sonnet(Some(Effort::None)), json!({"max_tokens": 32000}));
        assert_eq!(
            sonnet(Some(Effort::Minimal)),
            json!({"thinking": {"type": "enabled", "budget_tokens": 1024}, "max_tokens": 32000})
        );
        let budgets = [
            (Effort::Low, 2048),
            (Effort::Medium, 8192),
            (Effort::High, 16_384),
            (Effort::Xhigh, 24_576),
            (Effort::Max, 31_744),
        ];
        for (effort, budget) in budgets {
            assert_eq!(
                sonnet(Some(effort))["thinking"]["budget_tokens"],
                budget,
                "{effort:?}"
            );
        }
        let mut small = caps(Dialect::Anthropic, ANTHROPIC, model);
        small.max_tokens = Some(4096);
        let raised = request_fields(Dialect::Anthropic, model, &small, Some(Effort::High), true)
            .expect("high is accepted");
        assert_eq!(raised.fields["max_tokens"], 16_384 + 4096);
        let kept = request_fields(Dialect::Anthropic, model, &small, Some(Effort::None), true)
            .expect("none is accepted");
        assert_eq!(kept.fields["max_tokens"], 4096);
    }

    #[test]
    fn anthropic_models_without_thinking_control_take_any_listed_effort_and_send_none() {
        let local = "http://127.0.0.1:8080";
        let caps = caps(Dialect::Anthropic, local, "local");
        for effort in [Some(Effort::High), Some(Effort::None), None] {
            let sent = request_fields(Dialect::Anthropic, "local", &caps, effort, true)
                .expect("every listed effort is accepted");
            assert_eq!(Value::Object(sent.fields), json!({"max_tokens": 8192}));
            assert_eq!(sent.effort_ignored, effort.is_some(), "{effort:?}");
        }
    }

    #[test]
    fn budget_models_raise_the_sent_output_cap() {
        let mut caps = caps(Dialect::Anthropic, ANTHROPIC, "claude-sonnet-4-5");
        caps.max_tokens = Some(8192);
        assert_eq!(
            sent_max_tokens(Dialect::Anthropic, &caps, None),
            Ok(Some(8192))
        );
        assert_eq!(
            sent_max_tokens(Dialect::Anthropic, &caps, Some(Effort::Max)),
            Ok(Some(31_744 + 4096))
        );
        assert_eq!(
            sent_max_tokens(Dialect::Chat, &caps, Some(Effort::Max)),
            Ok(Some(8192))
        );
    }

    #[test]
    fn binding_and_request_require_the_same_thinking_headroom() {
        let dialect = Dialect::Anthropic;
        let model = "claude-sonnet-4-5";
        let mut caps = caps(dialect, ANTHROPIC, model);
        let effort = Some(Effort::Max);
        for max_output in [31_743, 31_744, 35_839] {
            caps.max_output = Some(max_output);
            let error = BindingError::ThinkingBudget {
                budget: 31_744,
                minimum: 35_840,
                max_output,
            };
            assert_eq!(caps.check(dialect, model, effort), Err(error.clone()));
            assert_eq!(
                request_fields(dialect, model, &caps, effort, true),
                Err(error)
            );
        }
        caps.max_output = Some(35_840);
        assert_eq!(caps.check(dialect, model, effort), Ok(()));
        let request = request_fields(dialect, model, &caps, effort, true).expect("exact fit");
        assert_eq!(request.fields["max_tokens"], 35_840);
        assert_eq!(request.fields["thinking"]["budget_tokens"], 31_744);

        caps.window = 35_840 + crate::provider::WINDOW_MARGIN;
        let error = caps.check(dialect, model, effort).expect_err("no room");
        assert_eq!(
            request_fields(dialect, model, &caps, effort, true),
            Err(error)
        );
    }

    #[test]
    fn output_limits_only_clamp_caps_that_would_be_sent() {
        let mut caps = caps(Dialect::Anthropic, ANTHROPIC, "claude-sonnet-4-5");
        caps.max_output = Some(4096);
        let effort = Some(Effort::High);
        for dialect in [Dialect::Chat, Dialect::Responses] {
            assert_eq!(sent_max_tokens(dialect, &caps, effort), Ok(Some(4096)));
        }
        for off in [None, Some(Effort::None)] {
            assert_eq!(
                sent_max_tokens(Dialect::Anthropic, &caps, off),
                Ok(Some(4096))
            );
        }
        caps.max_tokens = None;
        assert_eq!(sent_max_tokens(Dialect::Chat, &caps, effort), Ok(None));
    }

    #[test]
    fn responses_models() {
        let openai = "https://api.openai.com/v1";
        let luna = |effort, show| fields(Dialect::Responses, openai, "gpt-6-luna", effort, show);
        assert_eq!(
            luna(Some(Effort::Low), true),
            json!({"max_output_tokens": 64000, "reasoning": {"effort": "low", "summary": "auto"}})
        );
        assert_eq!(
            luna(Some(Effort::Low), false),
            json!({"max_output_tokens": 64000, "reasoning": {"effort": "low"}})
        );
        assert_eq!(
            luna(Some(Effort::None), true),
            json!({"max_output_tokens": 64000, "reasoning": {"effort": "none"}})
        );
        assert_eq!(
            luna(None, true),
            json!({"max_output_tokens": 64000, "reasoning": {"summary": "auto"}})
        );
        let xai = |effort| {
            fields(
                Dialect::Responses,
                "https://api.x.ai/v1",
                "grok",
                effort,
                true,
            )
        };
        assert_eq!(xai(None), json!({"max_output_tokens": 8192}));
        assert_eq!(
            xai(Some(Effort::Minimal))["reasoning"],
            json!({"effort": "minimal"})
        );
        let mut no_efforts = caps(Dialect::Responses, openai, "gpt-4.1");
        no_efforts.efforts.clear();
        let sent = request_fields(Dialect::Responses, "gpt-4.1", &no_efforts, None, true)
            .expect("no effort is accepted");
        assert_eq!(sent.fields.get("reasoning"), None);
    }

    #[test]
    fn chat_models() {
        let openai = "https://api.openai.com/v1";
        let luna = caps(Dialect::Chat, openai, "gpt-6-luna");
        let sent = request_fields(Dialect::Chat, "gpt-6-luna", &luna, Some(Effort::High), true)
            .expect("high is accepted");
        assert_eq!(
            Value::Object(sent.fields),
            json!({"max_completion_tokens": 64000, "reasoning_effort": "none"})
        );
        assert!(sent.effort_ignored);
        for effort in [None, Some(Effort::None)] {
            let sent =
                request_fields(Dialect::Chat, "gpt-6-luna", &luna, effort, true).expect("accepted");
            assert_eq!(sent.fields["reasoning_effort"], "none");
            assert!(!sent.effort_ignored);
        }
        let openrouter = "https://openrouter.ai/api/v1";
        let routed_luna = caps(Dialect::Chat, openrouter, "openai/gpt-6-luna");
        let sent = request_fields(
            Dialect::Chat,
            "openai/gpt-6-luna",
            &routed_luna,
            Some(Effort::Low),
            true,
        )
        .expect("low is accepted");
        assert_eq!(
            Value::Object(sent.fields),
            json!({"max_tokens": 64000, "reasoning_effort": "low"})
        );
        assert!(!sent.effort_ignored);
        let deepseek = |effort| {
            fields(
                Dialect::Chat,
                "https://api.deepseek.com",
                "deepseek-flash",
                effort,
                true,
            )
        };
        assert_eq!(deepseek(None), json!({}));
        assert_eq!(
            deepseek(Some(Effort::Medium)),
            json!({"reasoning_effort": "medium"})
        );
        let routed = fields(
            Dialect::Chat,
            "https://openrouter.ai/api/v1",
            "anthropic/claude-opus-5-5",
            Some(Effort::Xhigh),
            true,
        );
        assert_eq!(
            routed,
            json!({"max_tokens": 64000, "reasoning_effort": "xhigh"})
        );
    }
}
