//! The checks a request passes before the supervisor accepts it: provider
//! bindings, models, working directories, callback tools and input.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use serde_json::Value;

use super::invalid;
use crate::config::{Live, check_headers, check_http_url};
use crate::input;
use crate::internal::ResolvedProvider;
use crate::protocol::{
    CallbackTool, Content, Effort, InlineProvider, ProviderSpec, SessionCreate, SessionSend,
    SystemMode, WireError,
};
use crate::provider::{CapabilitySource, check_binding};
use crate::store::{InputPart, NewProvider, StoredSystem, StoredSystemMode};

const MAX_TITLE_BYTES: usize = 200;
const MAX_INSTRUCTIONS_BYTES: usize = 4096;
const MAX_SYSTEM_BYTES: usize = 65_536;
const MAX_TOOLS: usize = 32;
const MAX_TOOL_NAME_BYTES: usize = 64;
const MAX_TOOL_DESCRIPTION_BYTES: usize = 4096;
const MAX_TOOL_SCHEMA_BYTES: usize = 16 << 10;
const MAX_TOOL_TIMEOUT_S: u32 = 86_400;
const BUILT_IN_TOOLS: [&str; 8] = [
    "read",
    "write",
    "edit",
    "shell",
    "agent_spawn",
    "agent_status",
    "agent_send",
    "agent_cancel",
];

/// A provider binding that resolved.
#[derive(Debug)]
pub(super) enum Bound {
    /// A profile, with its key read.
    Profile(Box<ResolvedProvider>),
    Inline(Box<InlineProvider>),
}

impl Bound {
    fn provider(&self) -> &InlineProvider {
        match self {
            Self::Profile(resolved) => &resolved.provider,
            Self::Inline(inline) => inline,
        }
    }

    /// What the session records, and the resolved profile the worker gets.
    pub(super) fn into_parts(self) -> (NewProvider, Option<ResolvedProvider>) {
        match self {
            Self::Profile(resolved) => {
                (NewProvider::Profile(resolved.name.clone()), Some(*resolved))
            }
            Self::Inline(inline) => (NewProvider::Inline(inline), None),
        }
    }
}

fn check_capabilities(
    source: CapabilitySource<'_>,
    model: &str,
    effort: Option<Effort>,
) -> Result<(), WireError> {
    check_binding(source, model, effort).map_err(|e| invalid(e.to_string()))
}

/// Resolves a binding: a profile from the config file with its key read
/// now, or an inline provider whose URL and headers pass their checks.
pub(super) fn bind(spec: &ProviderSpec, live: &Live) -> Result<Bound, WireError> {
    match spec {
        ProviderSpec::Profile(name) => {
            let Some(profile) = live.providers.get(name) else {
                let names: Vec<&str> = live.providers.keys().map(String::as_str).collect();
                return Err(invalid(format!(
                    "unknown provider profile {name}; configured: {}",
                    if names.is_empty() {
                        "none".to_owned()
                    } else {
                        names.join(", ")
                    }
                )));
            };
            let provider = profile.resolve(name).map_err(|e| invalid(e.to_string()))?;
            Ok(Bound::Profile(Box::new(ResolvedProvider {
                name: name.clone(),
                provider,
            })))
        }
        ProviderSpec::Inline(inline) => {
            check_http_url(&inline.base_url, inline.allow_http)
                .map_err(|e| invalid(format!("provider base_url: {e}")))?;
            check_headers(&inline.headers)
                .map_err(|(name, e)| invalid(format!("provider header {name}: {e}")))?;
            Ok(Bound::Inline(inline.clone()))
        }
    }
}

/// A `session.create` that passed every check.
#[derive(Debug)]
pub(super) struct NewInput {
    pub(super) bound: Bound,
    pub(super) model: String,
    pub(super) effort: Option<Effort>,
    pub(super) system: StoredSystem,
    pub(super) cwd: PathBuf,
    pub(super) compaction: bool,
    pub(super) subagents: bool,
    pub(super) tools: Vec<CallbackTool>,
    pub(super) title: Option<String>,
    pub(super) input: Option<Vec<InputPart>>,
    pub(super) attach: bool,
}

pub(super) fn create(
    create: SessionCreate,
    live: &Live,
    home: Option<PathBuf>,
    config_path: &Path,
) -> Result<NewInput, WireError> {
    let spec = match create.provider {
        Some(spec) => spec,
        None => ProviderSpec::Profile(live.default_provider.clone().ok_or_else(|| {
            invalid(format!(
                "no provider given and no default_provider is configured in {}",
                config_path.display()
            ))
        })?),
    };
    let bound = bind(&spec, live)?;
    let model = create
        .model
        .or_else(|| bound.provider().default_model.clone())
        .ok_or_else(|| invalid("no model given and the provider has no default_model"))?;
    check_capabilities(bound.provider().into(), &model, create.effort)?;
    let system = match create.system {
        None => StoredSystem {
            mode: StoredSystemMode::Default,
            text: None,
        },
        Some(system) if system.text.len() > MAX_SYSTEM_BYTES => {
            return Err(invalid(format!(
                "system.text is over {MAX_SYSTEM_BYTES} bytes"
            )));
        }
        Some(system) => StoredSystem {
            mode: match system.mode {
                SystemMode::Replace => StoredSystemMode::Replace,
                SystemMode::Append => StoredSystemMode::Append,
            },
            text: Some(system.text),
        },
    };
    let cwd = create
        .cwd
        .or_else(|| live.default_cwd.clone())
        .or(home)
        .ok_or_else(|| invalid("no cwd given, and neither default_cwd nor HOME is set"))?;
    if !cwd.is_absolute() || !cwd.is_dir() {
        return Err(invalid(format!(
            "cwd {} is not an absolute path to a directory",
            cwd.display()
        )));
    }
    check_title(create.title.as_deref())?;
    check_tools(&create.tools).map_err(invalid)?;
    let input = create
        .input
        .map(input::decode)
        .transpose()
        .map_err(|e| invalid(e.to_string()))?;
    Ok(NewInput {
        bound,
        model,
        effort: create.effort,
        system,
        cwd,
        compaction: create.compaction,
        subagents: create.subagents.unwrap_or(live.subagents),
        tools: create.tools,
        title: create.title,
        input,
        attach: create.attach,
    })
}

pub(super) fn check_title(title: Option<&str>) -> Result<(), WireError> {
    match title {
        Some(title) if title.len() > MAX_TITLE_BYTES => {
            Err(invalid(format!("title is over {MAX_TITLE_BYTES} bytes")))
        }
        _ => Ok(()),
    }
}

fn check_tools(tools: &[CallbackTool]) -> Result<(), String> {
    if tools.len() > MAX_TOOLS {
        return Err(format!(
            "tools has {} entries; at most {MAX_TOOLS} callback tools are allowed",
            tools.len()
        ));
    }
    let mut names = HashSet::new();
    for (i, tool) in tools.iter().enumerate() {
        let name = tool.name.as_str();
        let charset = name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
        if name.is_empty() || name.len() > MAX_TOOL_NAME_BYTES || !charset {
            return Err(format!(
                "tools[{i}].name must be 1 to {MAX_TOOL_NAME_BYTES} of A-Z, a-z, 0-9, _ and -"
            ));
        }
        if BUILT_IN_TOOLS.contains(&name) {
            return Err(format!("tools[{i}].name {name} is a built-in tool"));
        }
        if !names.insert(name) {
            return Err(format!("tools[{i}].name {name} is declared twice"));
        }
        if tool.description.is_empty() || tool.description.len() > MAX_TOOL_DESCRIPTION_BYTES {
            return Err(format!(
                "tools[{i}].description must be 1 to {MAX_TOOL_DESCRIPTION_BYTES} bytes"
            ));
        }
        if tool.input_schema.get("type") != Some(&Value::String("object".to_owned())) {
            return Err(format!(
                "tools[{i}].input_schema must have \"type\": \"object\""
            ));
        }
        let schema_bytes = serde_json::to_vec(&tool.input_schema).map_or(usize::MAX, |b| b.len());
        if schema_bytes > MAX_TOOL_SCHEMA_BYTES {
            return Err(format!(
                "tools[{i}].input_schema is over {MAX_TOOL_SCHEMA_BYTES} bytes"
            ));
        }
        if tool.timeout_s == 0 || tool.timeout_s > MAX_TOOL_TIMEOUT_S {
            return Err(format!(
                "tools[{i}].timeout_s must be 1 to {MAX_TOOL_TIMEOUT_S}"
            ));
        }
    }
    Ok(())
}

pub(super) fn check_instructions(instructions: Option<&str>) -> Result<(), WireError> {
    match instructions {
        Some(text) if text.len() > MAX_INSTRUCTIONS_BYTES => Err(invalid(format!(
            "instructions are over {MAX_INSTRUCTIONS_BYTES} bytes"
        ))),
        _ => Ok(()),
    }
}

/// A `session.send` whose binding passed its checks, `model` filled in
/// when it switches provider. Its content is checked by whoever records
/// it.
#[derive(Debug)]
pub(super) struct NewSend {
    pub(super) send: SessionSend,
    pub(super) provider: Option<NewProvider>,
    pub(super) resolved: Option<ResolvedProvider>,
}

/// The binding the session's next turn starts with before a send applies:
/// the current one with its pending inputs' switches.
#[derive(Debug, Clone, Copy)]
pub(super) struct Current<'a> {
    /// The session's provider; `None` when it cannot be read, such as a
    /// profile removed from the config file.
    pub(super) provider: Option<CapabilitySource<'a>>,
    pub(super) model: &'a str,
    pub(super) effort: Option<Effort>,
}

/// A send that changes the binding is checked against the binding it
/// leads to. A live worker owns the queue and checks the resulting binding.
pub(super) fn send(
    mut send: SessionSend,
    live: &Live,
    current: Option<Current<'_>>,
) -> Result<NewSend, WireError> {
    let bound = send
        .provider
        .as_ref()
        .map(|spec| bind(spec, live))
        .transpose()?;
    if let Some(bound) = &bound
        && send.model.is_none()
    {
        send.model =
            Some(bound.provider().default_model.clone().ok_or_else(|| {
                invalid("the new provider has no default_model; send a model too")
            })?);
    }
    if send.changes_binding()
        && let Some(current) = current
    {
        let source = match &bound {
            Some(bound) => Some(bound.provider().into()),
            None => current.provider,
        };
        if let Some(source) = source {
            check_capabilities(
                source,
                send.model.as_deref().unwrap_or(current.model),
                send.effort.or(current.effort),
            )?;
        }
    }
    let (provider, resolved) = match bound.map(Bound::into_parts) {
        Some((provider, resolved)) => (Some(provider), resolved),
        None => (None, None),
    };
    Ok(NewSend {
        send,
        provider,
        resolved,
    })
}

pub(super) fn decode_input(content: Content) -> Result<Vec<InputPart>, WireError> {
    input::decode(content).map_err(|e| invalid(e.to_string()))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use serde_json::json;

    use super::*;
    use crate::config::{KeySource, Profile};
    use crate::protocol::{Capabilities, Dialect, ErrorCode, Secret};

    fn live() -> Live {
        let profile = Profile {
            dialect: Dialect::Chat,
            base_url: "http://127.0.0.1:9/v1".into(),
            allow_http: false,
            key: Some(KeySource::Literal(Secret::new("k"))),
            auth: None,
            headers: BTreeMap::new(),
            default_model: Some("fake-model".into()),
            capabilities: None,
            models: BTreeMap::new(),
        };
        Live {
            default_provider: Some("fake".into()),
            providers: BTreeMap::from([("fake".to_owned(), profile)]),
            ..Live::default()
        }
    }

    fn decode_create(data: Value) -> SessionCreate {
        serde_json::from_value(data).expect("create decodes")
    }

    fn home() -> PathBuf {
        std::env::temp_dir()
    }

    fn config_path() -> &'static Path {
        Path::new("/etc/ctx-agent/config.toml")
    }

    #[test]
    fn create_takes_the_default_provider_and_its_model() {
        let accepted = create(
            decode_create(json!({"input": "hi"})),
            &live(),
            Some(home()),
            config_path(),
        )
        .expect("accepted");
        assert_eq!(accepted.model, "fake-model");
        let (provider, resolved) = accepted.bound.into_parts();
        assert_eq!(provider, NewProvider::Profile("fake".into()));
        let resolved = resolved.expect("resolved profile");
        assert_eq!(resolved.name, "fake");
        assert_eq!(
            resolved.provider.api_key.as_ref().map(Secret::expose),
            Some("k")
        );
        assert_eq!(accepted.input, Some(vec![InputPart::Text("hi".into())]));
        assert!(!accepted.subagents);
        let explicit_on = create(
            decode_create(json!({"subagents": true})),
            &live(),
            Some(home()),
            config_path(),
        )
        .expect("explicit true");
        assert!(explicit_on.subagents);
        let config_on = Live {
            subagents: true,
            ..live()
        };
        assert!(
            create(
                decode_create(json!({})),
                &config_on,
                Some(home()),
                config_path(),
            )
            .expect("config default")
            .subagents
        );
        assert!(
            !create(
                decode_create(json!({"subagents": false})),
                &config_on,
                Some(home()),
                config_path(),
            )
            .expect("explicit false wins")
            .subagents
        );
    }

    #[test]
    fn create_refusals() {
        let refused = |data: Value| {
            create(decode_create(data), &live(), Some(home()), config_path())
                .expect_err("refused")
                .message
        };
        assert!(refused(json!({"provider": "other"})).contains("unknown provider profile other"));
        assert!(
            refused(json!({"provider": {"dialect": "chat", "base_url": "http://example.com"}}))
                .contains("base_url")
        );
        assert!(
            refused(json!({"provider": {"dialect": "chat", "base_url": "https://example.com"}}))
                .contains("no model")
        );
        assert!(refused(json!({"cwd": "relative"})).contains("cwd"));
        assert!(refused(json!({"cwd": "/nonexistent/dir"})).contains("cwd"));
        assert!(refused(json!({"title": "t".repeat(201)})).contains("title"));
        let tool = |name: &str| json!({"name": name, "description": "d", "input_schema": {"type": "object"}});
        assert!(refused(json!({"tools": [tool("shell")]})).contains("built-in"));
        assert!(refused(json!({"tools": [tool("a b")]})).contains("tools[0].name"));
        assert!(refused(json!({"tools": [tool("x"), tool("x")]})).contains("twice"));
        assert!(
            refused(json!({"tools": [{"name": "x", "description": "d",
                                      "input_schema": {"type": "array"}}]}))
            .contains("input_schema")
        );
        assert!(
            refused(
                json!({"input": [{"type": "image", "media_type": "image/bmp",
                                         "data": "aGk="}]})
            )
            .contains("content part 1")
        );
        let no_default = Live {
            default_provider: None,
            ..live()
        };
        let err = create(
            decode_create(json!({})),
            &no_default,
            Some(home()),
            config_path(),
        )
        .expect_err("no provider");
        assert_eq!(err.code, ErrorCode::Invalid);
        assert!(
            err.message.contains("/etc/ctx-agent/config.toml"),
            "{}",
            err.message
        );
    }

    #[test]
    fn callback_tools_are_checked() {
        let refused = |data: Value| {
            create(decode_create(data), &live(), Some(home()), config_path())
                .expect_err("refused")
                .message
        };
        let tool = |name: &str| json!({"name": name, "description": "d", "input_schema": {"type": "object"}});
        assert_eq!(
            refused(json!({"tools": [tool("x"), tool("agent_spawn")]})),
            "tools[1].name agent_spawn is a built-in tool"
        );
        assert!(refused(json!({"tools": [tool("")]})).contains("tools[0].name"));
        assert!(refused(json!({"tools": [tool(&"n".repeat(65))]})).contains("tools[0].name"));
        assert!(
            create(
                decode_create(json!({"tools": [tool(&"n".repeat(64))]})),
                &live(),
                Some(home()),
                config_path(),
            )
            .is_ok()
        );
        let described = |description: String| {
            json!({"tools": [{"name": "x", "description": description,
                              "input_schema": {"type": "object"}}]})
        };
        assert!(refused(described(String::new())).contains("tools[0].description"));
        assert!(refused(described("d".repeat(4097))).contains("tools[0].description"));
        let big = json!({"type": "object", "description": "s".repeat(16 << 10)});
        assert!(
            refused(json!({"tools": [{"name": "x", "description": "d", "input_schema": big}]}))
                .contains("tools[0].input_schema is over")
        );
        let timed = |timeout_s: Value| {
            json!({"tools": [tool("a"), {"name": "x", "description": "d",
                                          "input_schema": {"type": "object"},
                                          "timeout_s": timeout_s}]})
        };
        for bad in [json!(0), json!(86_401), json!(-1), json!(1_u64 << 40)] {
            assert_eq!(refused(timed(bad)), "tools[1].timeout_s must be 1 to 86400");
        }
        assert!(
            create(
                decode_create(timed(json!(86_400))),
                &live(),
                Some(home()),
                config_path(),
            )
            .is_ok()
        );
        let many: Vec<Value> = (0..33).map(|i| tool(&format!("t{i}"))).collect();
        assert_eq!(
            refused(json!({"tools": many})),
            "tools has 33 entries; at most 32 callback tools are allowed"
        );
        let most: Vec<Value> = (0..32).map(|i| tool(&format!("t{i}"))).collect();
        assert!(
            create(
                decode_create(json!({"tools": most})),
                &live(),
                Some(home()),
                config_path(),
            )
            .is_ok()
        );
    }

    #[test]
    fn create_checks_the_model_capabilities() {
        let refused = |data: Value| {
            create(decode_create(data), &live(), Some(home()), config_path())
                .expect_err("refused")
                .message
        };
        let openai = json!({"dialect": "chat", "base_url": "https://api.openai.com/v1"});
        assert_eq!(
            refused(json!({"provider": openai, "model": "gpt-6-astra"})),
            "model gpt-6-astra cannot call tools on the chat dialect; use a responses profile"
        );
        assert!(
            refused(json!({"provider": openai, "model": "gpt-6-luna", "effort": "minimal"}))
                .contains("does not accept effort minimal")
        );
        let routed = json!({"dialect": "anthropic", "base_url": "https://openrouter.ai/api"});
        assert!(
            refused(
                json!({"provider": routed, "model": "anthropic/claude-opus-5-5",
                           "effort": "none"})
            )
            .contains("does not accept effort none")
        );
        let small = json!({"dialect": "anthropic", "base_url": "http://127.0.0.1:8080",
                           "capabilities": {"window": 16384}});
        assert_eq!(
            refused(json!({"provider": small, "model": "local"})),
            "model local: window 16384 must be greater than max_tokens 8192 + 8192"
        );
        let mut profile_limits = live();
        let profile = profile_limits
            .providers
            .get_mut("fake")
            .expect("the fake profile");
        profile.models = BTreeMap::from([(
            "fake-*".to_owned(),
            Capabilities {
                window: Some(8192),
                ..Capabilities::default()
            },
        )]);
        let err = create(
            decode_create(json!({})),
            &profile_limits,
            Some(home()),
            config_path(),
        )
        .expect_err("the profile's window is too small");
        assert!(err.message.contains("window 8192"), "{}", err.message);
        let accepted = create(
            decode_create(
                json!({"provider": routed, "model": "anthropic/claude-sonnet-5-5",
                                 "effort": "none"}),
            ),
            &live(),
            Some(home()),
            config_path(),
        );
        assert!(
            accepted.is_ok(),
            "sonnet 5.5 turns thinking off between tools"
        );
    }

    #[test]
    fn a_send_is_checked_against_the_binding_it_leads_to() {
        let anthropic = InlineProvider {
            dialect: Dialect::Anthropic,
            base_url: "https://api.anthropic.com".into(),
            allow_http: false,
            api_key: None,
            auth: None,
            headers: BTreeMap::new(),
            default_model: None,
            capabilities: Some(Capabilities {
                efforts: Some(vec![Effort::None, Effort::Low]),
                ..Capabilities::default()
            }),
            models: BTreeMap::new(),
        };
        let current = Current {
            provider: Some((&anthropic).into()),
            model: "claude-opus-5-5",
            effort: Some(Effort::Low),
        };
        let send = |data: Value| {
            let send: SessionSend = serde_json::from_value(data).expect("send decodes");
            super::send(send, &live(), Some(current))
        };
        let err = send(json!({"session": "s1", "text": "hi", "effort": "none"}))
            .expect_err("opus 5.5 keeps thinking on");
        assert!(
            err.message.contains("cannot turn thinking off"),
            "{}",
            err.message
        );
        assert!(
            send(
                json!({"session": "s1", "text": "hi", "model": "claude-haiku-5-5",
                            "effort": "none"})
            )
            .is_ok()
        );
        let err = send(
            json!({"session": "s1", "text": "hi", "model": "claude-mythos-5-1",
                              "effort": "none"}),
        )
        .expect_err("mythos keeps thinking on");
        assert!(err.message.contains("claude-mythos-5-1"), "{}", err.message);
        assert!(
            send(json!({"session": "s1", "text": "hi", "provider": "fake", "effort": "none"}))
                .is_ok(),
            "the new provider's model takes effort none"
        );
        let err = send(
            json!({"session": "s1", "text": "hi", "model": "gpt-6-astra",
                              "provider": {"dialect": "chat",
                                           "base_url": "https://api.openai.com/v1"}}),
        )
        .expect_err("astra has no tools on chat");
        assert!(err.message.contains("chat dialect"), "{}", err.message);
        assert!(
            send(json!({"session": "s1", "text": "no binding change"})).is_ok(),
            "a send that changes nothing is not checked"
        );
        let unreadable = Current {
            provider: None,
            ..current
        };
        let send: SessionSend =
            serde_json::from_value(json!({"session": "s1", "text": "hi", "effort": "none"}))
                .expect("send decodes");
        assert!(super::send(send, &live(), Some(unreadable)).is_ok());
    }

    #[test]
    fn a_send_that_switches_provider_gets_its_default_model() {
        let send: SessionSend = serde_json::from_value(json!({
            "session": "s1", "text": "hi", "provider": "fake"
        }))
        .expect("send decodes");
        let accepted = super::send(send, &live(), None).expect("accepted");
        assert_eq!(accepted.send.model.as_deref(), Some("fake-model"));
        assert_eq!(accepted.provider, Some(NewProvider::Profile("fake".into())));
        assert!(accepted.resolved.is_some());

        let inline: SessionSend = serde_json::from_value(json!({
            "session": "s1", "text": "hi",
            "provider": {"dialect": "chat", "base_url": "https://example.com"}
        }))
        .expect("send decodes");
        assert!(super::send(inline, &live(), None).is_err());
    }
}
