//! The capability set of a request. Layers, each replacing the fields it
//! sets: the dialect defaults, the built-in row for the provider's host,
//! the built-in row for the model, the provider's `capabilities`, then its
//! `models` entry.
//!
//! Built-in model rows match the part of the model id after its last `/`,
//! with every `.` in the id and in the glob read as `-`, so
//! `anthropic/claude-sonnet-5.5` gets the `claude-sonnet-5-5*` row. A row's `chat_tools` applies only on
//! `api.openai.com`. Provider `models` globs match the full id as written.
//! Among matching globs the longest wins; of two the same length, the
//! earlier one.

use std::collections::BTreeMap;
use std::fmt;

use ureq::http::Uri;

use super::effort::sent_max_tokens;
use crate::config::Profile;
use crate::protocol::{
    CacheMode, Capabilities, ChatTools, Dialect, Effort, InlineProvider, MaxTokensField,
    ReasoningEcho, SystemRole, Thinking, ThinkingOff,
};

/// The window must exceed the output cap by more than this many tokens.
pub const WINDOW_MARGIN: u64 = 8192;

const OPENAI_HOST: &str = "api.openai.com";
/// The port Ollama listens on, on whatever host runs it.
const OLLAMA_PORT: u16 = 11434;

const MINIMAL_TO_MAX: &[Effort] = &[
    Effort::Minimal,
    Effort::Low,
    Effort::Medium,
    Effort::High,
    Effort::Xhigh,
    Effort::Max,
];
const LOW_TO_MAX: &[Effort] = &[
    Effort::Low,
    Effort::Medium,
    Effort::High,
    Effort::Xhigh,
    Effort::Max,
];
const NONE_LOW_TO_MAX: &[Effort] = &[
    Effort::None,
    Effort::Low,
    Effort::Medium,
    Effort::High,
    Effort::Xhigh,
    Effort::Max,
];

/// Every capability with its value for one model of one provider.
#[derive(Debug, Clone, PartialEq, Eq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "each flag is an independent provider capability"
)]
pub struct CapabilitySet {
    /// Context window, in tokens.
    pub window: u64,
    /// Compaction ceiling cap, in tokens; none when absent.
    pub compact_at: Option<u64>,
    /// Provider output ceiling, in tokens; unknown when absent.
    pub max_output: Option<u64>,
    /// Output cap sent per request; Chat sends none when absent.
    pub max_tokens: Option<u64>,
    pub thinking: Thinking,
    pub thinking_off: ThinkingOff,
    pub binding: bool,
    pub efforts: Vec<Effort>,
    pub chat_tools: ChatTools,
    pub image_input: bool,
    pub pdf_input: bool,
    pub max_tokens_field: MaxTokensField,
    pub system_role: SystemRole,
    pub reasoning_echo: ReasoningEcho,
    pub reasoning_required: bool,
    pub reasoning_summary: bool,
    pub cache: CacheMode,
    pub stream_usage: bool,
    pub silent_truncation: bool,
}

/// The provider fields a capability set depends on.
#[derive(Debug, Clone, Copy)]
pub struct CapabilitySource<'a> {
    pub dialect: Dialect,
    pub base_url: &'a str,
    pub capabilities: Option<&'a Capabilities>,
    pub models: &'a BTreeMap<String, Capabilities>,
}

impl<'a> From<&'a InlineProvider> for CapabilitySource<'a> {
    fn from(p: &'a InlineProvider) -> Self {
        Self {
            dialect: p.dialect,
            base_url: &p.base_url,
            capabilities: p.capabilities.as_ref(),
            models: &p.models,
        }
    }
}

impl<'a> From<&'a Profile> for CapabilitySource<'a> {
    fn from(p: &'a Profile) -> Self {
        Self {
            dialect: p.dialect,
            base_url: &p.base_url,
            capabilities: p.capabilities.as_ref(),
            models: &p.models,
        }
    }
}

impl CapabilitySet {
    pub fn defaults(dialect: Dialect) -> Self {
        Self {
            window: 128_000,
            compact_at: None,
            max_output: None,
            max_tokens: match dialect {
                Dialect::Anthropic | Dialect::Responses => Some(8192),
                Dialect::Chat => None,
            },
            thinking: Thinking::None,
            thinking_off: ThinkingOff::Never,
            binding: false,
            efforts: Effort::ALL.to_vec(),
            chat_tools: ChatTools::Yes,
            image_input: false,
            pdf_input: false,
            max_tokens_field: MaxTokensField::MaxTokens,
            system_role: SystemRole::System,
            reasoning_echo: ReasoningEcho::None,
            reasoning_required: false,
            reasoning_summary: false,
            cache: CacheMode::None,
            stream_usage: true,
            silent_truncation: false,
        }
    }

    /// The set for `model` on the provider.
    pub fn resolve(source: CapabilitySource<'_>, model: &str) -> Self {
        let mut set = Self::defaults(source.dialect);
        let dialect_cap = set.max_tokens.take();
        let address = address(source.base_url);
        if let Some(row) = address
            .as_ref()
            .and_then(|(host, port)| host_row(source.dialect, host, *port))
        {
            set.apply(&row);
        }
        let openai = address
            .as_ref()
            .is_some_and(|(host, _)| host == OPENAI_HOST);
        let suffix = model.rsplit_once('/').map_or(model, |(_, name)| name);
        let row = model_row(suffix);
        if let Some(row) = row {
            set.apply(&row.capabilities(openai));
        }
        if let Some(caps) = source.capabilities {
            set.apply(caps);
        }
        let globs = source
            .models
            .iter()
            .map(|(glob, caps)| (glob.as_str(), caps));
        // `models` iterates in byte order, so equal-length ties go to the
        // glob first in that order.
        if let Some(caps) = longest_match(globs, model) {
            set.apply(caps);
        }
        if set.max_tokens.is_none() {
            set.max_tokens = match (row, set.max_output) {
                (None, _) => dialect_cap,
                (Some(_), Some(128_000..)) => Some(64_000),
                (Some(_), Some(limit)) if limit < 32_000 => Some(limit),
                (Some(_), _) => Some(32_000),
            };
        }
        set
    }

    /// Replaces every field `caps` sets.
    pub fn apply(&mut self, caps: &Capabilities) {
        fn set<T: Copy>(slot: &mut T, value: Option<T>) {
            if let Some(value) = value {
                *slot = value;
            }
        }
        set(&mut self.window, caps.window);
        match caps.compact_at {
            Some(0) => self.compact_at = None,
            Some(at) => self.compact_at = Some(at),
            None => {}
        }
        self.max_output = caps.max_output.or(self.max_output);
        self.max_tokens = caps.max_tokens.or(self.max_tokens);
        set(&mut self.thinking, caps.thinking);
        set(&mut self.thinking_off, caps.thinking_off);
        set(&mut self.binding, caps.binding);
        if let Some(efforts) = &caps.efforts {
            self.efforts.clone_from(efforts);
        }
        set(&mut self.chat_tools, caps.chat_tools);
        set(&mut self.image_input, caps.image_input);
        set(&mut self.pdf_input, caps.pdf_input);
        set(&mut self.max_tokens_field, caps.max_tokens_field);
        set(&mut self.system_role, caps.system_role);
        set(&mut self.reasoning_echo, caps.reasoning_echo);
        set(&mut self.reasoning_required, caps.reasoning_required);
        set(&mut self.reasoning_summary, caps.reasoning_summary);
        set(&mut self.cache, caps.cache);
        set(&mut self.stream_usage, caps.stream_usage);
        set(&mut self.silent_truncation, caps.silent_truncation);
    }

    /// Whether a session can run `model` with `effort` on this set: tool
    /// calling on the dialect, the effort, and room in the window for the
    /// output cap the request sends.
    pub fn check(
        &self,
        dialect: Dialect,
        model: &str,
        effort: Option<Effort>,
    ) -> Result<(), BindingError> {
        self.checked_max_tokens(dialect, model, effort).map(|_| ())
    }

    pub(super) fn checked_max_tokens(
        &self,
        dialect: Dialect,
        model: &str,
        effort: Option<Effort>,
    ) -> Result<Option<u64>, BindingError> {
        if dialect == Dialect::Chat && self.chat_tools == ChatTools::No {
            return Err(BindingError::NoChatTools {
                model: model.to_owned(),
            });
        }
        if let Some(effort) = effort {
            self.check_effort(dialect, model, effort)?;
        }
        let cap = sent_max_tokens(dialect, self, effort)?;
        let max_tokens = cap.unwrap_or(0);
        if self.window <= max_tokens.saturating_add(WINDOW_MARGIN) {
            return Err(BindingError::Window {
                model: model.to_owned(),
                window: self.window,
                max_tokens,
            });
        }
        Ok(cap)
    }

    fn check_effort(
        &self,
        dialect: Dialect,
        model: &str,
        effort: Effort,
    ) -> Result<(), BindingError> {
        if !self.efforts.contains(&effort) {
            return Err(BindingError::Effort {
                model: model.to_owned(),
                effort,
                accepted: self.efforts.clone(),
            });
        }
        if effort == Effort::None
            && dialect == Dialect::Anthropic
            && self.thinking == Thinking::Adaptive
            && self.thinking_off == ThinkingOff::Never
        {
            return Err(BindingError::ThinkingAlwaysOn {
                model: model.to_owned(),
            });
        }
        Ok(())
    }
}

/// Runs the binding checks on `model` with `effort` at the provider: at
/// accept, and at a turn's start on the binding its inputs drained into.
pub fn check_binding(
    source: CapabilitySource<'_>,
    model: &str,
    effort: Option<Effort>,
) -> Result<(), BindingError> {
    CapabilitySet::resolve(source, model).check(source.dialect, model, effort)
}

/// Why a model cannot run with the requested binding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BindingError {
    NoChatTools {
        model: String,
    },
    Effort {
        model: String,
        effort: Effort,
        accepted: Vec<Effort>,
    },
    /// Effort `none` on a model whose thinking cannot be turned off.
    ThinkingAlwaysOn {
        model: String,
    },
    ThinkingBudget {
        budget: u64,
        minimum: u64,
        max_output: u64,
    },
    Window {
        model: String,
        window: u64,
        max_tokens: u64,
    },
}

impl fmt::Display for BindingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoChatTools { model } => write!(
                f,
                "model {model} cannot call tools on the chat dialect; use a responses profile"
            ),
            Self::Effort {
                model,
                effort,
                accepted,
            } => {
                let names: Vec<&str> = accepted.iter().map(|e| e.as_str()).collect();
                write!(
                    f,
                    "model {model} does not accept effort {}; accepted: {}",
                    effort.as_str(),
                    if names.is_empty() {
                        "none listed".to_owned()
                    } else {
                        names.join(", ")
                    }
                )
            }
            Self::ThinkingAlwaysOn { model } => write!(
                f,
                "model {model} cannot turn thinking off, so effort none is not accepted"
            ),
            Self::ThinkingBudget {
                budget,
                minimum,
                max_output,
            } => write!(
                f,
                "thinking budget {budget} requires at least {minimum} output tokens, \
                 but max_output is {max_output}. Lower the effort or raise max_output"
            ),
            Self::Window {
                model,
                window,
                max_tokens,
            } => write!(
                f,
                "model {model}: window {window} must be greater than max_tokens {max_tokens} \
                 + {WINDOW_MARGIN}"
            ),
        }
    }
}

impl std::error::Error for BindingError {}

/// Whether `base_url` names `api.openai.com`.
pub(crate) fn is_openai_host(base_url: &str) -> bool {
    address(base_url).is_some_and(|(host, _)| host == OPENAI_HOST)
}

/// The host of `base_url`, lowercased, and its explicit port.
fn address(base_url: &str) -> Option<(String, Option<u16>)> {
    let uri: Uri = base_url.parse().ok()?;
    Some((uri.host()?.to_ascii_lowercase(), uri.port_u16()))
}

/// The built-in values for the provider's `host` and `port`.
fn host_row(dialect: Dialect, host: &str, port: Option<u16>) -> Option<Capabilities> {
    let caps = match (host, dialect) {
        ("api.anthropic.com", _) | ("openrouter.ai", Dialect::Anthropic) => Capabilities {
            cache: Some(CacheMode::Anthropic),
            ..Capabilities::default()
        },
        (OPENAI_HOST, _) => Capabilities {
            cache: Some(CacheMode::OpenaiKey),
            max_tokens_field: Some(MaxTokensField::MaxCompletionTokens),
            system_role: Some(SystemRole::Developer),
            reasoning_summary: Some(true),
            ..Capabilities::default()
        },
        ("api.deepseek.com", _) => Capabilities {
            reasoning_echo: Some(ReasoningEcho::ReasoningContent),
            reasoning_required: Some(true),
            ..Capabilities::default()
        },
        ("openrouter.ai", Dialect::Chat) => Capabilities {
            reasoning_echo: Some(ReasoningEcho::ReasoningDetails),
            ..Capabilities::default()
        },
        ("api.x.ai", Dialect::Responses) => Capabilities {
            cache: Some(CacheMode::OpenaiKey),
            ..Capabilities::default()
        },
        _ if port == Some(OLLAMA_PORT) => Capabilities {
            silent_truncation: Some(true),
            ..Capabilities::default()
        },
        _ => return None,
    };
    Some(caps)
}

/// Every built-in model row also enables image and PDF input.
struct ModelRow {
    globs: &'static [&'static str],
    window: Option<u64>,
    compact_at: Option<u64>,
    max_output: Option<u64>,
    /// Anthropic thinking control: `thinking`, `thinking_off`, `binding`.
    thinking: Option<(Thinking, ThinkingOff, bool)>,
    efforts: &'static [Effort],
    chat_tools: Option<ChatTools>,
}

const CLAUDE_1M_COMPACT_AT: u64 = 370_000;
const HAIKU_5_5_COMPACT_AT: u64 = 90_000;
const GPT_6_COMPACT_AT: u64 = 250_000;

const fn claude(
    globs: &'static [&'static str],
    window: u64,
    compact_at: Option<u64>,
    max_output: u64,
    thinking: (Thinking, ThinkingOff, bool),
    efforts: &'static [Effort],
) -> ModelRow {
    ModelRow {
        globs,
        window: Some(window),
        compact_at,
        max_output: Some(max_output),
        thinking: Some(thinking),
        efforts,
        chat_tools: None,
    }
}

const fn gpt(
    globs: &'static [&'static str],
    limits: Option<(u64, u64)>,
    compact_at: Option<u64>,
    efforts: &'static [Effort],
    chat_tools: ChatTools,
) -> ModelRow {
    let (window, max_output) = match limits {
        Some((window, max_output)) => (Some(window), Some(max_output)),
        None => (None, None),
    };
    ModelRow {
        globs,
        window,
        compact_at,
        max_output,
        thinking: None,
        efforts,
        chat_tools: Some(chat_tools),
    }
}

const ADAPTIVE: Thinking = Thinking::Adaptive;
const DISABLED: ThinkingOff = ThinkingOff::Disabled;
const NEVER: ThinkingOff = ThinkingOff::Never;
const BETWEEN_TOOLS: ThinkingOff = ThinkingOff::BetweenTools;
const BUDGET: Thinking = Thinking::Budget;
const GPT_6: Option<(u64, u64)> = Some((1_050_000, 128_000));

/// The rows for `claude-*` and `gpt-6*` hold what current models take, so a
/// new model works before it has a row. The others are the exceptions.
const MODEL_ROWS: &[ModelRow] = &[
    claude(
        &["claude-*"],
        1_000_000,
        Some(CLAUDE_1M_COMPACT_AT),
        128_000,
        (ADAPTIVE, NEVER, true),
        MINIMAL_TO_MAX,
    ),
    claude(
        &["claude-sonnet-5-5*"],
        1_000_000,
        Some(CLAUDE_1M_COMPACT_AT),
        128_000,
        (ADAPTIVE, BETWEEN_TOOLS, true),
        Effort::ALL,
    ),
    claude(
        &["claude-haiku-5-5*"],
        1_000_000,
        Some(HAIKU_5_5_COMPACT_AT),
        128_000,
        (ADAPTIVE, DISABLED, true),
        Effort::ALL,
    ),
    // Exact ids and dated snapshots: `claude-opus-5*` would take in 5.5 and
    // every later 5.x.
    claude(
        &["claude-opus-5", "claude-opus-5-20*"],
        1_000_000,
        Some(CLAUDE_1M_COMPACT_AT),
        128_000,
        (ADAPTIVE, DISABLED, false),
        Effort::ALL,
    ),
    claude(
        &["claude-sonnet-5", "claude-sonnet-5-20*"],
        1_000_000,
        Some(CLAUDE_1M_COMPACT_AT),
        128_000,
        (ADAPTIVE, NEVER, false),
        MINIMAL_TO_MAX,
    ),
    claude(
        &[
            "claude-opus-4-8*",
            "claude-opus-4-7*",
            "claude-opus-4-6*",
            "claude-sonnet-4-6*",
        ],
        1_000_000,
        Some(CLAUDE_1M_COMPACT_AT),
        128_000,
        (ADAPTIVE, DISABLED, false),
        Effort::ALL,
    ),
    claude(
        &["claude-*-4-5*", "claude-opus-4*", "claude-sonnet-4*"],
        200_000,
        None,
        64_000,
        (BUDGET, DISABLED, false),
        Effort::ALL,
    ),
    gpt(
        &["gpt-6*"],
        GPT_6,
        Some(GPT_6_COMPACT_AT),
        LOW_TO_MAX,
        ChatTools::No,
    ),
    gpt(
        &["gpt-6-sol*", "gpt-6-luna*"],
        GPT_6,
        Some(GPT_6_COMPACT_AT),
        NONE_LOW_TO_MAX,
        ChatTools::EffortNone,
    ),
    gpt(
        &["gpt-6.1-terra*"],
        GPT_6,
        Some(GPT_6_COMPACT_AT),
        NONE_LOW_TO_MAX,
        ChatTools::No,
    ),
    gpt(
        &["gpt-5.4*", "gpt-5.5*", "gpt-5.6*"],
        None,
        None,
        Effort::ALL,
        ChatTools::EffortNone,
    ),
];

impl ModelRow {
    /// The row's values; `chat_tools` only when `openai`.
    fn capabilities(&self, openai: bool) -> Capabilities {
        let (thinking, thinking_off, binding) = match self.thinking {
            Some((thinking, off, binding)) => (Some(thinking), Some(off), Some(binding)),
            None => (None, None, None),
        };
        Capabilities {
            window: self.window,
            compact_at: self.compact_at,
            max_output: self.max_output,
            thinking,
            thinking_off,
            binding,
            efforts: Some(self.efforts.to_vec()),
            chat_tools: self.chat_tools.filter(|_| openai),
            image_input: Some(true),
            pdf_input: Some(true),
            ..Capabilities::default()
        }
    }
}

/// The built-in row for `name`, a `.` in it and in each glob read as `-`.
fn model_row(name: &str) -> Option<&'static ModelRow> {
    let dashed = |text: &str| text.replace('.', "-");
    let globs: Vec<(String, &'static ModelRow)> = MODEL_ROWS
        .iter()
        .flat_map(|row| row.globs.iter().map(move |glob| (dashed(glob), row)))
        .collect();
    let globs = globs.iter().map(|(glob, row)| (glob.as_str(), *row));
    longest_match(globs, &dashed(name))
}

/// The value of the longest glob that matches `name`; of two the same
/// length, the first.
fn longest_match<'a, T>(globs: impl Iterator<Item = (&'a str, T)>, name: &str) -> Option<T> {
    let mut best: Option<(usize, T)> = None;
    for (glob, value) in globs {
        if glob_match(glob, name) && best.as_ref().is_none_or(|(len, _)| glob.len() > *len) {
            best = Some((glob.len(), value));
        }
    }
    best.map(|(_, value)| value)
}

/// Whether `glob` matches all of `name`; `*` matches any run of bytes,
/// every other byte matches itself.
fn glob_match(glob: &str, name: &str) -> bool {
    let (glob, name) = (glob.as_bytes(), name.as_bytes());
    let (mut g, mut n) = (0, 0);
    // The last `*` seen and the name position it was tried at.
    let mut retry: Option<(usize, usize)> = None;
    while n < name.len() {
        match glob.get(g) {
            Some(b'*') => {
                retry = Some((g, n));
                g += 1;
            }
            Some(&b) if b == name[n] => {
                g += 1;
                n += 1;
            }
            _ => match retry {
                Some((star, from)) => {
                    g = star + 1;
                    n = from + 1;
                    retry = Some((star, from + 1));
                }
                None => return false,
            },
        }
    }
    glob[g..].iter().all(|&b| b == b'*')
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::*;

    fn source<'a>(
        dialect: Dialect,
        base_url: &'a str,
        capabilities: Option<&'a Capabilities>,
        models: &'a BTreeMap<String, Capabilities>,
    ) -> CapabilitySource<'a> {
        CapabilitySource {
            dialect,
            base_url,
            capabilities,
            models,
        }
    }

    fn resolve(dialect: Dialect, base_url: &str, model: &str) -> CapabilitySet {
        CapabilitySet::resolve(source(dialect, base_url, None, &BTreeMap::new()), model)
    }

    #[test]
    fn globs_match_whole_names_with_star_as_the_only_wildcard() {
        assert!(glob_match("claude-sonnet-5-5*", "claude-sonnet-5-5"));
        assert!(glob_match(
            "claude-sonnet-5-5*",
            "claude-sonnet-5-5-20260901"
        ));
        assert!(glob_match("claude-*-4-5*", "claude-haiku-4-5"));
        assert!(glob_match("*haiku*", "anthropic/claude-haiku-5-5"));
        assert!(glob_match("a*b*c", "a-b-b-c"));
        assert!(glob_match("*", ""));
        assert!(!glob_match("claude-opus-5*", "anthropic/claude-opus-5"));
        assert!(!glob_match("gpt-6-sol*", "gpt-6.1-sol"));
        assert!(!glob_match("a*b", "a-b-c"));
        assert!(!glob_match("qwen?", "qwen3"));
        assert!(!glob_match("Claude-*", "claude-opus-5"));
    }

    #[test]
    fn the_longest_glob_wins_and_ties_keep_the_first() {
        let globs = [("claude-*", 1), ("claude-opus-5*", 2), ("claude-opus-*", 3)];
        assert_eq!(longest_match(globs.into_iter(), "claude-opus-5-5"), Some(2));
        let ties = [("a*", 1), ("*b", 2)];
        assert_eq!(longest_match(ties.into_iter(), "ab"), Some(1));
        assert_eq!(longest_match(ties.into_iter(), "c"), None);
    }

    #[test]
    fn model_rows_match_the_id_after_its_last_slash() {
        let anthropic = |model| resolve(Dialect::Anthropic, "https://openrouter.ai/api", model);
        let direct = anthropic("claude-sonnet-5-5");
        let routed = anthropic("anthropic/claude-sonnet-5-5");
        assert_eq!(routed, direct);
        assert_eq!(routed.window, 1_000_000);
        assert!(routed.binding);
        assert!(routed.image_input && routed.pdf_input);
        assert_eq!(routed.thinking_off, ThinkingOff::BetweenTools);
        let nested = anthropic("x/anthropic/claude-opus-5-5-20261001");
        assert_eq!(nested.thinking_off, ThinkingOff::Never);
        let chat = resolve(
            Dialect::Chat,
            "https://openrouter.ai/api/v1",
            "openai/gpt-6-luna",
        );
        assert_eq!(chat.chat_tools, ChatTools::Yes);
        assert_eq!(chat.window, 1_050_000);
    }

    #[test]
    fn model_rows_read_a_dot_in_the_id_as_a_dash() {
        let row = |model| resolve(Dialect::Anthropic, "https://openrouter.ai/api", model);
        for (dotted, dashed) in [
            ("anthropic/claude-sonnet-5.5", "claude-sonnet-5-5"),
            ("claude-haiku-5.5", "claude-haiku-5-5"),
            ("claude-fable-5.1", "claude-fable-5-1"),
            ("claude-opus-4.8", "claude-opus-4-8"),
            ("claude-haiku-4.5", "claude-haiku-4-5"),
        ] {
            assert_eq!(row(dotted), row(dashed), "{dotted}");
            assert_ne!(row(dashed), row("no-row"), "{dashed}");
        }

        let gpt = |model| resolve(Dialect::Responses, "https://api.openai.com/v1", model);
        assert_eq!(gpt("openai/gpt-6.1-sol"), gpt("gpt-6-1-sol"));
        assert_ne!(gpt("gpt-6-1-sol"), gpt("no-row"));
        assert_eq!(gpt("openai/gpt-6.1-sol").efforts, LOW_TO_MAX);
        assert_eq!(gpt("openai/gpt-6.1-sol").chat_tools, ChatTools::No);
        assert_eq!(gpt("gpt-6-sol").efforts, NONE_LOW_TO_MAX);
        assert_eq!(gpt("gpt-6-sol").chat_tools, ChatTools::EffortNone);
        let mini = gpt("openai/gpt-5.4-mini");
        assert_eq!(
            (mini.max_tokens, mini.chat_tools),
            (Some(32_000), ChatTools::EffortNone)
        );
    }

    #[test]
    fn profile_globs_match_the_id_as_written() {
        let models = BTreeMap::from([(
            "anthropic/claude-sonnet-5-5*".to_owned(),
            Capabilities {
                window: Some(400_000),
                ..Capabilities::default()
            },
        )]);
        let window = |model| {
            CapabilitySet::resolve(
                source(
                    Dialect::Anthropic,
                    "https://openrouter.ai/api",
                    None,
                    &models,
                ),
                model,
            )
            .window
        };
        assert_eq!(window("anthropic/claude-sonnet-5-5"), 400_000);
        assert_eq!(window("anthropic/claude-sonnet-5.5"), 1_000_000);
    }

    #[test]
    fn longer_rows_beat_family_rows() {
        let row = |model| resolve(Dialect::Anthropic, "https://api.anthropic.com", model);
        assert_eq!(row("claude-opus-5-5").thinking_off, ThinkingOff::Never);
        assert!(row("claude-opus-5-5").binding);
        assert_eq!(row("claude-opus-5").thinking_off, ThinkingOff::Disabled);
        assert!(!row("claude-opus-5").binding);
        assert_eq!(row("claude-sonnet-5").thinking_off, ThinkingOff::Never);
        assert_eq!(row("claude-opus-5-20260724"), row("claude-opus-5"));
        assert_eq!(row("claude-sonnet-5-20260630"), row("claude-sonnet-5"));
        assert!(!row("claude-sonnet-5").binding);
        assert_eq!(row("claude-haiku-5-5").thinking_off, ThinkingOff::Disabled);
        let opus_4_7 = row("claude-opus-4-7");
        assert_eq!(
            (opus_4_7.thinking, opus_4_7.window),
            (Thinking::Adaptive, 1_000_000)
        );
        for budget in [
            "claude-opus-4-5",
            "claude-haiku-4-5-20251001",
            "claude-opus-4-1",
            "claude-sonnet-4-20250514",
        ] {
            let set = row(budget);
            assert_eq!(set.thinking, Thinking::Budget, "{budget}");
            assert_eq!((set.window, set.max_output), (200_000, Some(64_000)));
            assert_eq!(set.efforts, Effort::ALL, "{budget}");
        }
    }

    #[test]
    fn a_claude_model_without_a_row_of_its_own_binds_thinking() {
        let row = |model| resolve(Dialect::Anthropic, "https://api.anthropic.com", model);
        for model in [
            "claude-opus-5-5",
            "claude-opus-5-6",
            "claude-sonnet-5-6",
            "claude-fable-5-1",
            "claude-fable-5-2",
            "claude-mythos-5-1",
            "claude-mythos-5-2",
            "claude-opus-6",
            "claude-next-7-20280101",
        ] {
            let set = row(model);
            assert!(set.binding, "{model}");
            assert_eq!(
                (set.thinking, set.thinking_off, set.window),
                (Thinking::Adaptive, ThinkingOff::Never, 1_000_000),
                "{model}"
            );
            assert_eq!(set.efforts, MINIMAL_TO_MAX, "{model}");
        }
    }

    #[test]
    fn gpt_rows() {
        let row = |model| resolve(Dialect::Responses, "https://api.openai.com/v1", model);
        assert_eq!(row("gpt-6-astra").chat_tools, ChatTools::No);
        assert_eq!(row("gpt-6-astra").efforts, LOW_TO_MAX);
        assert_eq!(row("gpt-6.1-sol").chat_tools, ChatTools::No);
        assert_eq!(row("gpt-6-sol").efforts, NONE_LOW_TO_MAX);
        for later in ["gpt-6.2-sol", "gpt-6.2-astra", "gpt-6.3-astra", "gpt-6.4"] {
            assert_eq!(row(later), row("gpt-6-astra"), "{later}");
        }
        assert_eq!(row("gpt-6-astra").window, 1_050_000);
        let terra = row("gpt-6.1-terra");
        assert_eq!(terra.efforts, NONE_LOW_TO_MAX);
        assert_eq!(terra.chat_tools, ChatTools::No);
        assert_eq!(row("gpt-6-luna-2026").max_output, Some(128_000));
        let older = row("gpt-5.5-mini");
        assert_eq!(older.window, 128_000);
        assert_eq!(older.max_output, None);
        assert_eq!(older.max_tokens, Some(32_000));
        assert_eq!(older.chat_tools, ChatTools::EffortNone);
    }

    #[test]
    fn unknown_models_keep_the_dialect_defaults() {
        let set = resolve(Dialect::Chat, "http://127.0.0.1:8080/v1", "qwen3:8b");
        assert_eq!(set, CapabilitySet::defaults(Dialect::Chat));
        assert_eq!(set.max_tokens, None);
        let anthropic = CapabilitySet::defaults(Dialect::Anthropic);
        assert_eq!(anthropic.max_tokens, Some(8192));
        assert_eq!(
            (anthropic.thinking, anthropic.thinking_off),
            (Thinking::None, ThinkingOff::Never)
        );
        assert_eq!(anthropic.efforts, Effort::ALL);
    }

    #[test]
    fn host_rows() {
        let openai = resolve(Dialect::Chat, "https://API.openai.com/v1", "o-model");
        assert_eq!(openai.cache, CacheMode::OpenaiKey);
        assert_eq!(openai.max_tokens_field, MaxTokensField::MaxCompletionTokens);
        assert_eq!(openai.system_role, SystemRole::Developer);
        assert!(openai.reasoning_summary);
        let deepseek = resolve(Dialect::Chat, "https://api.deepseek.com", "deepseek-flash");
        assert_eq!(deepseek.reasoning_echo, ReasoningEcho::ReasoningContent);
        assert!(deepseek.reasoning_required);
        let routed_chat = resolve(Dialect::Chat, "https://openrouter.ai/api/v1", "x/y");
        assert_eq!(routed_chat.reasoning_echo, ReasoningEcho::ReasoningDetails);
        assert_eq!(routed_chat.cache, CacheMode::None);
        let routed_messages = resolve(Dialect::Anthropic, "https://openrouter.ai/api", "x/y");
        assert_eq!(routed_messages.cache, CacheMode::Anthropic);
        assert_eq!(routed_messages.reasoning_echo, ReasoningEcho::None);
        let xai = |dialect| resolve(dialect, "https://api.x.ai/v1", "grok").cache;
        assert_eq!(xai(Dialect::Responses), CacheMode::OpenaiKey);
        assert_eq!(xai(Dialect::Chat), CacheMode::None);
        let ollama = |url| resolve(Dialect::Chat, url, "qwen3:8b").silent_truncation;
        assert!(ollama("http://localhost:11434/v1"));
        assert!(ollama("http://127.0.0.1:11434/v1"));
        assert!(ollama("http://10.0.0.5:11434/v1"));
        assert!(!ollama("http://localhost:8080/v1"));
        assert!(!ollama("http://10.0.0.5/v1"));
        assert!(!ollama("not a url"));
    }

    #[test]
    fn provider_overrides_apply_after_the_built_in_rows() {
        let all = Capabilities {
            window: Some(500_000),
            cache: Some(CacheMode::None),
            ..Capabilities::default()
        };
        let models = BTreeMap::from([
            (
                "anthropic/*".to_owned(),
                Capabilities {
                    max_tokens: Some(16_000),
                    ..Capabilities::default()
                },
            ),
            (
                "anthropic/claude-sonnet-*".to_owned(),
                Capabilities {
                    window: Some(400_000),
                    efforts: Some(vec![Effort::High]),
                    ..Capabilities::default()
                },
            ),
            (
                "claude-sonnet-*".to_owned(),
                Capabilities {
                    window: Some(1),
                    ..Capabilities::default()
                },
            ),
        ]);
        let set = CapabilitySet::resolve(
            source(
                Dialect::Anthropic,
                "https://openrouter.ai/api",
                Some(&all),
                &models,
            ),
            "anthropic/claude-sonnet-5-5",
        );
        assert_eq!(set.window, 400_000, "the longest full-id glob wins");
        assert_eq!(set.efforts, [Effort::High]);
        assert_eq!(set.max_tokens, Some(64_000), "one models entry applies");
        assert_eq!(set.cache, CacheMode::None, "capabilities beat the host row");
        assert_eq!(set.thinking_off, ThinkingOff::BetweenTools);
        let opus = CapabilitySet::resolve(
            source(
                Dialect::Anthropic,
                "https://openrouter.ai/api",
                Some(&all),
                &models,
            ),
            "anthropic/claude-opus-5-5",
        );
        assert_eq!((opus.window, opus.max_tokens), (500_000, Some(16_000)));
    }

    #[test]
    fn built_in_caps_use_the_final_output_limit() {
        let provider = Capabilities {
            max_output: Some(127_999),
            ..Capabilities::default()
        };
        let models = BTreeMap::from([
            (
                "gpt-5.*".to_owned(),
                Capabilities {
                    max_output: Some(128_000),
                    ..Capabilities::default()
                },
            ),
            (
                "claude-*".to_owned(),
                Capabilities {
                    max_output: Some(31_999),
                    ..Capabilities::default()
                },
            ),
        ]);
        let source = source(Dialect::Responses, "", Some(&provider), &models);
        let cap = |model| CapabilitySet::resolve(source, model).max_tokens;
        assert_eq!(cap("gpt-6-astra"), Some(32_000));
        assert_eq!(cap("gpt-5.5-mini"), Some(64_000));
        assert_eq!(cap("claude-sonnet-5-5"), Some(31_999));
        assert_eq!(cap("unknown"), Some(8192));
    }

    #[test]
    fn explicit_caps_survive_resolution_even_above_the_output_limit() {
        let provider = Capabilities {
            max_tokens: Some(8192),
            ..Capabilities::default()
        };
        let models = BTreeMap::from([(
            "claude-sonnet-*".to_owned(),
            Capabilities {
                max_output: Some(24_000),
                max_tokens: Some(48_000),
                ..Capabilities::default()
            },
        )]);
        let source = source(Dialect::Anthropic, "", Some(&provider), &models);
        let opus = CapabilitySet::resolve(source, "claude-opus-5");
        assert_eq!(opus.max_tokens, Some(8192));
        let sonnet = CapabilitySet::resolve(source, "claude-sonnet-5-5");
        assert_eq!(sonnet.max_tokens, Some(48_000));
        assert_eq!(
            sent_max_tokens(source.dialect, &sonnet, None),
            Ok(Some(24_000))
        );
    }

    #[test]
    fn checks_refuse_missing_chat_tools_and_unlisted_efforts() {
        let defaults = CapabilitySet::defaults(Dialect::Chat);
        assert_eq!(
            defaults.check(Dialect::Chat, "m", Some(Effort::None)),
            Ok(())
        );
        let astra = resolve(Dialect::Chat, "https://api.openai.com/v1", "gpt-6-astra");
        let err = astra
            .check(Dialect::Chat, "gpt-6-astra", None)
            .expect_err("no tools on chat");
        assert_eq!(
            err.to_string(),
            "model gpt-6-astra cannot call tools on the chat dialect; use a responses profile"
        );
        let routed = resolve(
            Dialect::Chat,
            "https://openrouter.ai/api/v1",
            "openai/gpt-6-astra",
        );
        assert_eq!(
            routed.check(Dialect::Chat, "openai/gpt-6-astra", Some(Effort::Low)),
            Ok(())
        );
        assert_eq!(
            astra.check(Dialect::Responses, "gpt-6-astra", Some(Effort::Low)),
            Ok(())
        );
        let err = astra
            .check(Dialect::Responses, "gpt-6-astra", Some(Effort::None))
            .expect_err("astra rejects none");
        assert_eq!(
            err.to_string(),
            "model gpt-6-astra does not accept effort none; accepted: low, medium, high, xhigh, max"
        );
        let luna = resolve(
            Dialect::Responses,
            "https://api.openai.com/v1",
            "gpt-6-luna",
        );
        assert!(
            luna.check(Dialect::Responses, "gpt-6-luna", Some(Effort::Minimal))
                .is_err()
        );
        assert!(
            luna.check(Dialect::Responses, "gpt-6-luna", Some(Effort::Unknown))
                .is_err()
        );
        let opus = resolve(
            Dialect::Anthropic,
            "https://api.anthropic.com",
            "claude-opus-5-5",
        );
        let err = opus
            .check(Dialect::Anthropic, "claude-opus-5-5", Some(Effort::None))
            .expect_err("efforts lack none");
        assert_matches!(err, BindingError::Effort { .. });
    }

    #[test]
    fn effort_none_is_refused_only_where_adaptive_thinking_cannot_turn_off() {
        let mut set = CapabilitySet::defaults(Dialect::Anthropic);
        let none = |set: &CapabilitySet, dialect| set.check(dialect, "local", Some(Effort::None));
        assert_eq!(
            none(&set, Dialect::Anthropic),
            Ok(()),
            "no thinking control"
        );
        set.thinking = Thinking::Budget;
        assert_eq!(none(&set, Dialect::Anthropic), Ok(()));
        set.thinking = Thinking::Adaptive;
        assert_eq!(
            none(&set, Dialect::Anthropic),
            Err(BindingError::ThinkingAlwaysOn {
                model: "local".into()
            })
        );
        assert_eq!(none(&set, Dialect::Chat), Ok(()));
        set.thinking_off = ThinkingOff::Disabled;
        assert_eq!(none(&set, Dialect::Anthropic), Ok(()));
    }

    #[test]
    fn claude_adaptive_rows_list_efforts_by_how_thinking_turns_off() {
        let efforts =
            |model| resolve(Dialect::Anthropic, "https://api.anthropic.com", model).efforts;
        for model in [
            "claude-sonnet-5-5",
            "claude-haiku-5-5",
            "claude-opus-5",
            "claude-opus-4-8",
            "claude-opus-4-6",
            "claude-sonnet-4-6",
        ] {
            assert_eq!(efforts(model), Effort::ALL, "{model}");
        }
        for model in [
            "claude-opus-5-5",
            "claude-fable-5-1",
            "claude-mythos-5-1",
            "claude-sonnet-5",
        ] {
            assert_eq!(efforts(model), MINIMAL_TO_MAX, "{model}");
        }
    }

    #[test]
    fn the_window_must_exceed_max_tokens_plus_the_margin() {
        let mut set = CapabilitySet::defaults(Dialect::Anthropic);
        set.window = 8192 + 8192;
        let err = set
            .check(Dialect::Anthropic, "small", None)
            .expect_err("no room");
        assert_eq!(
            err.to_string(),
            "model small: window 16384 must be greater than max_tokens 8192 + 8192"
        );
        set.window += 1;
        assert_eq!(set.check(Dialect::Anthropic, "small", None), Ok(()));
        let mut chat = CapabilitySet::defaults(Dialect::Chat);
        chat.window = 8192;
        assert!(chat.check(Dialect::Chat, "m", None).is_err());
        chat.window = 8193;
        assert_eq!(chat.check(Dialect::Chat, "m", None), Ok(()));
    }

    #[test]
    fn the_window_check_counts_the_raised_budget_output_cap() {
        let small = Capabilities {
            window: Some(40_000),
            max_tokens: Some(8192),
            ..Capabilities::default()
        };
        let set = CapabilitySet::resolve(
            source(
                Dialect::Anthropic,
                "https://api.anthropic.com",
                Some(&small),
                &BTreeMap::new(),
            ),
            "claude-sonnet-4-5",
        );
        assert_eq!(
            set.check(Dialect::Anthropic, "s", Some(Effort::Low)),
            Ok(())
        );
        assert_eq!(
            set.check(Dialect::Anthropic, "s", Some(Effort::Max)),
            Err(BindingError::Window {
                model: "s".into(),
                window: 40_000,
                max_tokens: 31_744 + 4096,
            })
        );
    }

    #[test]
    fn compact_at_defaults_by_model_and_zero_turns_it_off() {
        let cap =
            |model| resolve(Dialect::Anthropic, "https://api.anthropic.com", model).compact_at;
        for model in [
            "claude-opus-5-6",
            "claude-sonnet-5-6",
            "claude-sonnet-5-5",
            "claude-opus-5",
            "claude-opus-4-6",
            "claude-sonnet-4-6",
        ] {
            assert_eq!(cap(model), Some(370_000), "{model}");
        }
        assert_eq!(cap("claude-haiku-5-5"), Some(90_000));
        assert_eq!(cap("claude-haiku-5-5-20261001"), Some(90_000));
        assert_eq!(cap("claude-sonnet-4-5"), None);
        assert_eq!(cap("claude-opus-4"), None);
        for model in ["gpt-6-astra", "gpt-6.2-sol", "gpt-6-luna", "gpt-6.1-terra"] {
            assert_eq!(
                resolve(Dialect::Responses, "https://api.openai.com/v1", model).compact_at,
                Some(250_000),
                "{model}"
            );
        }
        assert_eq!(
            resolve(Dialect::Responses, "https://api.openai.com/v1", "gpt-5.6").compact_at,
            None
        );
        assert_eq!(
            resolve(Dialect::Chat, "https://api.deepseek.com", "deepseek-flash").compact_at,
            None
        );
        let off = Capabilities {
            compact_at: Some(0),
            ..Capabilities::default()
        };
        assert_eq!(
            CapabilitySet::resolve(
                source(
                    Dialect::Anthropic,
                    "https://api.anthropic.com",
                    Some(&off),
                    &BTreeMap::new(),
                ),
                "claude-opus-5-6",
            )
            .compact_at,
            None
        );
        let custom = Capabilities {
            compact_at: Some(150_000),
            ..Capabilities::default()
        };
        assert_eq!(
            CapabilitySet::resolve(
                source(
                    Dialect::Anthropic,
                    "https://api.anthropic.com",
                    Some(&custom),
                    &BTreeMap::new(),
                ),
                "claude-opus-5-6",
            )
            .compact_at,
            Some(150_000)
        );
    }
}
