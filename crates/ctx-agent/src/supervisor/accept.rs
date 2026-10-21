//! The checks a request passes before the supervisor accepts it: provider
//! bindings, models, working directories, callback tools and input.

use std::collections::HashSet;
use std::path::PathBuf;

use serde_json::Value;

use super::invalid;
use crate::config::{Live, check_headers, check_http_url};
use crate::input;
use crate::internal::ResolvedProvider;
use crate::protocol::{
    CallbackTool, Content, Effort, ProviderSpec, SessionCreate, SessionSend, SystemMode, WireError,
};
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
pub(super) struct Bound {
    pub(super) provider: NewProvider,
    /// The profile with its key, for a profile binding.
    pub(super) resolved: Option<ResolvedProvider>,
    pub(super) default_model: Option<String>,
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
            Ok(Bound {
                provider: NewProvider::Profile(name.clone()),
                default_model: provider.default_model.clone(),
                resolved: Some(ResolvedProvider {
                    name: name.clone(),
                    provider,
                }),
            })
        }
        ProviderSpec::Inline(inline) => {
            check_http_url(&inline.base_url, inline.allow_http)
                .map_err(|e| invalid(format!("provider base_url: {e}")))?;
            check_headers(&inline.headers)
                .map_err(|(name, e)| invalid(format!("provider header {name}: {e}")))?;
            Ok(Bound {
                provider: NewProvider::Inline(inline.clone()),
                resolved: None,
                default_model: inline.default_model.clone(),
            })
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
    pub(super) context: String,
    pub(super) input: Option<Vec<InputPart>>,
    pub(super) attach: bool,
}

pub(super) fn create(
    create: SessionCreate,
    live: &Live,
    home: Option<PathBuf>,
) -> Result<NewInput, WireError> {
    let spec =
        match create.provider {
            Some(spec) => spec,
            None => ProviderSpec::Profile(live.default_provider.clone().ok_or_else(|| {
                invalid("no provider given and no default_provider is configured")
            })?),
        };
    let bound = bind(&spec, live)?;
    let model = create
        .model
        .or_else(|| bound.default_model.clone())
        .ok_or_else(|| invalid("no model given and the provider has no default_model"))?;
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
    let context = format!(
        "<environment>\nworking_directory: {}\n</environment>",
        cwd.display()
    );
    Ok(NewInput {
        bound,
        model,
        effort: create.effort,
        system,
        cwd,
        compaction: create.compaction,
        subagents: create.subagents,
        tools: create.tools,
        title: create.title,
        context,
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
        return Err(format!("at most {MAX_TOOLS} callback tools"));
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

pub(super) fn send(mut send: SessionSend, live: &Live) -> Result<NewSend, WireError> {
    let (provider, resolved) = match &send.provider {
        None => (None, None),
        Some(spec) => {
            let bound = bind(spec, live)?;
            if send.model.is_none() {
                send.model = Some(bound.default_model.clone().ok_or_else(|| {
                    invalid("the new provider has no default_model; send a model too")
                })?);
            }
            (Some(bound.provider), bound.resolved)
        }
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
    use crate::protocol::{Dialect, ErrorCode, Secret};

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

    #[test]
    fn create_takes_the_default_provider_and_its_model() {
        let accepted =
            create(decode_create(json!({"input": "hi"})), &live(), Some(home())).expect("accepted");
        assert_eq!(accepted.model, "fake-model");
        assert_eq!(accepted.bound.provider, NewProvider::Profile("fake".into()));
        let resolved = accepted.bound.resolved.expect("resolved profile");
        assert_eq!(resolved.name, "fake");
        assert_eq!(
            resolved.provider.api_key.as_ref().map(Secret::expose),
            Some("k")
        );
        assert_eq!(accepted.input, Some(vec![InputPart::Text("hi".into())]));
        assert!(accepted.context.contains("working_directory: "));
    }

    #[test]
    fn create_refusals() {
        let refused = |data: Value| {
            create(decode_create(data), &live(), Some(home()))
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
        let err =
            create(decode_create(json!({})), &no_default, Some(home())).expect_err("no provider");
        assert_eq!(err.code, ErrorCode::Invalid);
    }

    #[test]
    fn a_send_that_switches_provider_gets_its_default_model() {
        let send: SessionSend = serde_json::from_value(json!({
            "session": "s1", "text": "hi", "provider": "fake"
        }))
        .expect("send decodes");
        let accepted = super::send(send, &live()).expect("accepted");
        assert_eq!(accepted.send.model.as_deref(), Some("fake-model"));
        assert_eq!(accepted.provider, Some(NewProvider::Profile("fake".into())));
        assert!(accepted.resolved.is_some());

        let inline: SessionSend = serde_json::from_value(json!({
            "session": "s1", "text": "hi",
            "provider": {"dialect": "chat", "base_url": "https://example.com"}
        }))
        .expect("send decodes");
        assert!(super::send(inline, &live()).is_err());
    }
}
