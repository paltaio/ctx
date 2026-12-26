//! The checks a tool call passes before it runs: a tool the request
//! offered, arguments that are a JSON object, and fields of the right
//! type and range.

use std::fmt;

use serde::Deserialize;
use serde::de::{Deserializer, IgnoredAny, MapAccess, Visitor};
use serde_json::{Map, Value};

use crate::protocol::{CallbackTool, Effort};
use crate::provider::{ToolDef, parse_arguments};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ReadArgs {
    pub(crate) path: String,
    pub(crate) offset: u64,
    pub(crate) limit: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct WriteArgs {
    pub(crate) path: String,
    pub(crate) content: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EditArgs {
    pub(crate) path: String,
    pub(crate) old_string: String,
    pub(crate) new_string: String,
    pub(crate) replace_all: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ShellArgs {
    pub(crate) command: String,
    pub(crate) timeout_s: u32,
}

/// A call to a tool that works on one file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum FileCall {
    Read(ReadArgs),
    Write(WriteArgs),
    Edit(EditArgs),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SpawnArgs {
    pub(crate) prompt: String,
    pub(crate) provider: Option<String>,
    pub(crate) model: Option<String>,
    pub(crate) effort: Option<Effort>,
    pub(crate) cwd: Option<String>,
    pub(crate) title: Option<String>,
    pub(crate) system_append: Option<String>,
}

/// A call to a subagent tool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum AgentCall {
    Spawn(SpawnArgs),
    /// One subagent, or all of them without `id`.
    Status {
        id: Option<String>,
    },
    Send {
        id: String,
        message: String,
    },
    Cancel {
        id: String,
    },
}

/// A call whose arguments passed their checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Call {
    File(FileCall),
    Shell(ShellArgs),
    Agent(AgentCall),
    /// A call to a tool the client runs, with its arguments as parsed and
    /// the seconds the client has to answer. The client checks the
    /// arguments against its own schema.
    Callback {
        args: Map<String, Value>,
        timeout_s: u32,
    },
}

#[derive(Debug, Clone, Copy)]
enum Kind {
    String,
    Integer,
    Boolean,
    /// A string naming an effort.
    Effort,
}

#[derive(Debug, Clone, Copy)]
struct Field {
    name: &'static str,
    kind: Kind,
    required: bool,
    min: Option<i128>,
    max: Option<i128>,
}

const fn field(name: &'static str, kind: Kind, required: bool) -> Field {
    Field {
        name,
        kind,
        required,
        min: None,
        max: None,
    }
}

const fn ranged(name: &'static str, min: i128, max: Option<i128>) -> Field {
    Field {
        name,
        kind: Kind::Integer,
        required: false,
        min: Some(min),
        max,
    }
}

const READ: [Field; 3] = [
    field("path", Kind::String, true),
    ranged("offset", 1, None),
    ranged("limit", 1, Some(2000)),
];
const WRITE: [Field; 2] = [
    field("path", Kind::String, true),
    field("content", Kind::String, true),
];
const EDIT: [Field; 4] = [
    field("path", Kind::String, true),
    field("old_string", Kind::String, true),
    field("new_string", Kind::String, true),
    field("replace_all", Kind::Boolean, false),
];
const SHELL: [Field; 2] = [
    field("command", Kind::String, true),
    ranged("timeout_s", 1, Some(3600)),
];

const SPAWN: [Field; 7] = [
    field("prompt", Kind::String, true),
    field("provider", Kind::String, false),
    field("model", Kind::String, false),
    field("effort", Kind::Effort, false),
    field("cwd", Kind::String, false),
    field("title", Kind::String, false),
    field("system_append", Kind::String, false),
];
const STATUS: [Field; 1] = [field("id", Kind::String, false)];
const SEND: [Field; 2] = [
    field("id", Kind::String, true),
    field("message", Kind::String, true),
];
const CANCEL: [Field; 1] = [field("id", Kind::String, true)];

const DEFAULT_LIMIT: u64 = 2000;
const DEFAULT_TIMEOUT_S: u32 = 120;

/// The result of a call to a tool the request did not offer.
fn unknown_tool(name: &str, tools: &[ToolDef]) -> String {
    let names: Vec<&str> = tools.iter().map(|t| t.name.as_str()).collect();
    format!("unknown tool {name}; the tools are {}", names.join(", "))
}

/// Checks a call to tool `name` with argument text `args` against the
/// tools the request offered: the built-ins, the subagent tools and the
/// session's callback tools `callbacks`.
pub(crate) fn prepare(
    name: &str,
    args: &str,
    tools: &[ToolDef],
    callbacks: &[CallbackTool],
) -> Result<Call, String> {
    if !tools.iter().any(|t| t.name == name) {
        return Err(unknown_tool(name, tools));
    }
    let map = parse_arguments(args).map_err(|invalid| invalid.to_string())?;
    let call = match name {
        "read" => {
            let v = check(&READ, map, args)?;
            Call::File(FileCall::Read(ReadArgs {
                path: v.string("path"),
                offset: v.integer("offset").unwrap_or(1),
                limit: v.integer("limit").unwrap_or(DEFAULT_LIMIT),
            }))
        }
        "write" => {
            let v = check(&WRITE, map, args)?;
            Call::File(FileCall::Write(WriteArgs {
                path: v.string("path"),
                content: v.string("content"),
            }))
        }
        "edit" => {
            let v = check(&EDIT, map, args)?;
            Call::File(FileCall::Edit(EditArgs {
                path: v.string("path"),
                old_string: v.string("old_string"),
                new_string: v.string("new_string"),
                replace_all: v.boolean("replace_all"),
            }))
        }
        "shell" => {
            let v = check(&SHELL, map, args)?;
            Call::Shell(ShellArgs {
                command: v.string("command"),
                timeout_s: v.integer("timeout_s").unwrap_or(DEFAULT_TIMEOUT_S),
            })
        }
        "agent_spawn" => {
            let v = check(&SPAWN, map, args)?;
            Call::Agent(AgentCall::Spawn(SpawnArgs {
                prompt: v.string("prompt"),
                provider: v.optional("provider"),
                model: v.optional("model"),
                effort: v.effort("effort"),
                cwd: v.optional("cwd"),
                title: v.optional("title"),
                system_append: v.optional("system_append"),
            }))
        }
        "agent_status" => {
            let v = check(&STATUS, map, args)?;
            Call::Agent(AgentCall::Status {
                id: v.optional("id"),
            })
        }
        "agent_send" => {
            let v = check(&SEND, map, args)?;
            Call::Agent(AgentCall::Send {
                id: v.string("id"),
                message: v.string("message"),
            })
        }
        "agent_cancel" => {
            let v = check(&CANCEL, map, args)?;
            Call::Agent(AgentCall::Cancel { id: v.string("id") })
        }
        _ => match callbacks.iter().find(|tool| tool.name == name) {
            Some(tool) => Call::Callback {
                args: map,
                timeout_s: tool.timeout_s,
            },
            None => return Err(unknown_tool(name, tools)),
        },
    };
    Ok(call)
}

/// Arguments whose fields passed the checks, converted to their kinds.
struct Checked(Map<String, Value>);

impl Checked {
    fn string(&self, name: &str) -> String {
        self.0
            .get(name)
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned()
    }

    fn optional(&self, name: &str) -> Option<String> {
        self.0.get(name).and_then(Value::as_str).map(str::to_owned)
    }

    fn effort(&self, name: &str) -> Option<Effort> {
        self.0
            .get(name)
            .and_then(|value| serde_json::from_value(value.clone()).ok())
    }

    fn integer<T: TryFrom<i64>>(&self, name: &str) -> Option<T> {
        self.0
            .get(name)
            .and_then(Value::as_i64)
            .and_then(|n| T::try_from(n).ok())
    }

    fn boolean(&self, name: &str) -> bool {
        self.0.get(name).and_then(Value::as_bool).unwrap_or(false)
    }
}

/// The first failing check, in order: required fields missing, in schema
/// order; then each present field in schema order, type, range and
/// emptiness; then fields the schema does not name, in the order of the
/// argument text `raw`.
fn check(fields: &[Field], mut args: Map<String, Value>, raw: &str) -> Result<Checked, String> {
    if let Some(missing) = fields
        .iter()
        .find(|f| f.required && !args.contains_key(f.name))
    {
        return Err(format!("missing required field {}", missing.name));
    }
    let mut checked = Map::new();
    for field in fields {
        let Some(value) = args.remove(field.name) else {
            continue;
        };
        checked.insert(field.name.to_owned(), convert(field, value)?);
    }
    if !args.is_empty() {
        let order = key_order(raw);
        let name = order
            .iter()
            .find(|key| args.contains_key(key.as_str()))
            .or_else(|| args.keys().next())
            .map_or("", String::as_str);
        let names: Vec<&str> = fields.iter().map(|f| f.name).collect();
        return Err(format!(
            "unknown field {name}; the fields are {}",
            names.join(", ")
        ));
    }
    Ok(Checked(checked))
}

fn convert(field: &Field, value: Value) -> Result<Value, String> {
    let name = field.name;
    match field.kind {
        Kind::String => match value {
            Value::String(text) if name == "path" && text.is_empty() => {
                Err("field path must not be empty".to_owned())
            }
            Value::String(text) => Ok(Value::String(text)),
            _ => Err(format!("field {name} must be a string")),
        },
        Kind::Effort => match serde_json::from_value::<Effort>(value.clone()) {
            Ok(effort) if effort != Effort::Unknown => Ok(value),
            _ if value.is_string() => {
                let names: Vec<&str> = Effort::ALL.iter().map(|e| e.as_str()).collect();
                Err(format!("field {name} must be one of {}", names.join(", ")))
            }
            _ => Err(format!("field {name} must be a string")),
        },
        Kind::Boolean => match value {
            Value::Bool(b) => Ok(Value::Bool(b)),
            Value::String(text) if text == "true" => Ok(Value::Bool(true)),
            Value::String(text) if text == "false" => Ok(Value::Bool(false)),
            _ => Err(format!("field {name} must be a boolean")),
        },
        Kind::Integer => {
            let n = integer(&value).ok_or_else(|| format!("field {name} must be an integer"))?;
            let min = field.min.unwrap_or(i128::MIN);
            let max = field.max.unwrap_or(i128::MAX);
            if n < min || n > max {
                return Err(match field.max {
                    Some(max) => format!("field {name} must be between {min} and {max}"),
                    None => format!("field {name} must be at least {min}"),
                });
            }
            Ok(Value::from(i64::try_from(n).unwrap_or(i64::MAX)))
        }
    }
}

/// The keys of the JSON object in `raw`, or in the JSON string `raw`
/// holds, in the order they appear.
fn key_order(raw: &str) -> Vec<String> {
    if let Ok(KeyOrder(keys)) = serde_json::from_slice(raw.as_bytes()) {
        return keys;
    }
    serde_json::from_slice::<String>(raw.as_bytes())
        .ok()
        .and_then(|inner| serde_json::from_slice::<KeyOrder>(inner.as_bytes()).ok())
        .map(|KeyOrder(keys)| keys)
        .unwrap_or_default()
}

struct KeyOrder(Vec<String>);

impl<'de> Deserialize<'de> for KeyOrder {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Keys;

        impl<'de> Visitor<'de> for Keys {
            type Value = KeyOrder;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON object")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<KeyOrder, A::Error> {
                let mut keys = Vec::new();
                while let Some((key, IgnoredAny)) = map.next_entry::<String, IgnoredAny>()? {
                    keys.push(key);
                }
                Ok(KeyOrder(keys))
            }
        }

        deserializer.deserialize_map(Keys)
    }
}

/// A number with no fractional part, or a string holding a decimal
/// integer. Values past the range of `i128` saturate.
fn integer(value: &Value) -> Option<i128> {
    match value {
        Value::Number(n) => n
            .as_i64()
            .map(i128::from)
            .or_else(|| n.as_u64().map(i128::from))
            .or_else(|| {
                n.as_f64()
                    .filter(|f| f.is_finite() && f.fract() == 0.0)
                    .map(saturate)
            }),
        Value::String(text) => decimal(text),
        _ => None,
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "a float to integer cast saturates, which is the range check's input"
)]
fn saturate(f: f64) -> i128 {
    f as i128
}

fn decimal(text: &str) -> Option<i128> {
    let (negative, digits) = match text.as_bytes().first()? {
        b'-' => (true, &text[1..]),
        b'+' => (false, &text[1..]),
        _ => (false, text),
    };
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some(match digits.parse::<i128>() {
        Ok(n) if negative => -n,
        Ok(n) => n,
        Err(_) if negative => i128::MIN,
        Err(_) => i128::MAX,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::spec::{built_in, subagent};

    fn call(name: &str, args: &str) -> Result<Call, String> {
        prepare(name, args, &crate::tools::offered(true, &[]), &[])
    }

    fn error(name: &str, args: &str) -> String {
        call(name, args).expect_err("the call is refused")
    }

    #[test]
    fn defaults_fill_the_optional_fields() {
        assert_eq!(
            call("read", r#"{"path": "a.txt"}"#),
            Ok(Call::File(FileCall::Read(ReadArgs {
                path: "a.txt".into(),
                offset: 1,
                limit: 2000
            })))
        );
        assert_eq!(
            call("shell", r#"{"command": "ls"}"#),
            Ok(Call::Shell(ShellArgs {
                command: "ls".into(),
                timeout_s: 120
            }))
        );
        assert_eq!(
            call(
                "edit",
                r#"{"path": "a", "old_string": "x", "new_string": "y"}"#
            ),
            Ok(Call::File(FileCall::Edit(EditArgs {
                path: "a".into(),
                old_string: "x".into(),
                new_string: "y".into(),
                replace_all: false
            })))
        );
    }

    #[test]
    fn integers_and_booleans_also_arrive_as_text() {
        assert_eq!(
            call("read", r#"{"path": "a", "offset": "3", "limit": 5.0}"#),
            Ok(Call::File(FileCall::Read(ReadArgs {
                path: "a".into(),
                offset: 3,
                limit: 5
            })))
        );
        assert_eq!(
            call(
                "edit",
                r#"{"path": "a", "old_string": "x", "new_string": "y", "replace_all": "true"}"#
            ),
            Ok(Call::File(FileCall::Edit(EditArgs {
                path: "a".into(),
                old_string: "x".into(),
                new_string: "y".into(),
                replace_all: true
            })))
        );
        assert_eq!(
            call("shell", r#""{\"command\": \"ls\", \"timeout_s\": 5}""#),
            Ok(Call::Shell(ShellArgs {
                command: "ls".into(),
                timeout_s: 5
            }))
        );
        assert_eq!(
            call("shell", r#"{"command": "make", "timeout_s": 3600}"#),
            Ok(Call::Shell(ShellArgs {
                command: "make".into(),
                timeout_s: 3600
            }))
        );
        assert_eq!(
            call("shell", r#"{"command": "make"}"#),
            Ok(Call::Shell(ShellArgs {
                command: "make".into(),
                timeout_s: 120
            }))
        );
    }

    #[test]
    fn unknown_tools_name_the_tools_in_send_order() {
        assert_eq!(
            error("grep", "{}"),
            "unknown tool grep; the tools are read, write, edit, shell, agent_spawn, \
             agent_status, agent_send, agent_cancel"
        );
        assert_eq!(
            prepare("agent_spawn", "{}", &built_in(), &[]).map(|_| ()),
            Err("unknown tool agent_spawn; the tools are read, write, edit, shell".to_owned())
        );
    }

    #[test]
    fn subagent_calls_take_their_fields() {
        assert_eq!(
            call(
                "agent_spawn",
                r#"{"prompt": "run the tests", "provider": "fast", "effort": "low",
                    "cwd": "sub", "title": "tests", "system_append": "Be brief."}"#
            ),
            Ok(Call::Agent(AgentCall::Spawn(SpawnArgs {
                prompt: "run the tests".into(),
                provider: Some("fast".into()),
                model: None,
                effort: Some(Effort::Low),
                cwd: Some("sub".into()),
                title: Some("tests".into()),
                system_append: Some("Be brief.".into()),
            })))
        );
        assert_eq!(
            call("agent_status", "{}"),
            Ok(Call::Agent(AgentCall::Status { id: None }))
        );
        assert_eq!(
            call("agent_status", r#"{"id": "s1"}"#),
            Ok(Call::Agent(AgentCall::Status {
                id: Some("s1".into())
            }))
        );
        assert_eq!(
            call("agent_send", r#"{"id": "s1", "message": "go on"}"#),
            Ok(Call::Agent(AgentCall::Send {
                id: "s1".into(),
                message: "go on".into()
            }))
        );
        assert_eq!(
            call("agent_cancel", r#"{"id": "s1"}"#),
            Ok(Call::Agent(AgentCall::Cancel { id: "s1".into() }))
        );
    }

    #[test]
    fn subagent_field_errors_follow_the_check_order() {
        let cases = [
            ("agent_spawn", "{}", "missing required field prompt"),
            (
                "agent_spawn",
                r#"{"prompt": 1, "effort": "huge"}"#,
                "field prompt must be a string",
            ),
            (
                "agent_spawn",
                r#"{"prompt": "p", "effort": "huge"}"#,
                "field effort must be one of none, minimal, low, medium, high, xhigh, max",
            ),
            (
                "agent_spawn",
                r#"{"prompt": "p", "effort": 3}"#,
                "field effort must be a string",
            ),
            (
                "agent_spawn",
                r#"{"prompt": "p", "parent": "s1"}"#,
                "unknown field parent; the fields are prompt, provider, model, effort, cwd, \
                 title, system_append",
            ),
            ("agent_status", r#"{"id": 7}"#, "field id must be a string"),
            (
                "agent_status",
                r#"{"all": true}"#,
                "unknown field all; the fields are id",
            ),
            (
                "agent_send",
                r#"{"message": "hi"}"#,
                "missing required field id",
            ),
            (
                "agent_send",
                r#"{"id": "s1"}"#,
                "missing required field message",
            ),
            ("agent_cancel", "{}", "missing required field id"),
        ];
        for (tool, args, expected) in cases {
            assert_eq!(error(tool, args), expected, "{tool} {args}");
        }
    }

    fn pick_file() -> CallbackTool {
        CallbackTool {
            name: "pick_file".into(),
            description: "Ask the user to pick a file.".into(),
            input_schema: Map::new(),
            timeout_s: 600,
        }
    }

    #[test]
    fn callback_tools_take_any_object_and_are_named_among_the_tools() {
        let callbacks = [pick_file()];
        let tools = crate::tools::offered(false, &callbacks);
        let args = r#"{"glob": 3, "extra": true}"#;
        let Ok(Call::Callback { args, timeout_s }) = prepare("pick_file", args, &tools, &callbacks)
        else {
            unreachable!("any object is taken");
        };
        assert_eq!(args["glob"], 3);
        assert_eq!(timeout_s, 600);
        assert_eq!(
            prepare("grep", "{}", &tools, &callbacks).map(|_| ()),
            Err("unknown tool grep; the tools are read, write, edit, shell, pick_file".to_owned())
        );
    }

    #[test]
    fn an_offered_tool_that_is_neither_built_in_nor_declared_is_unknown() {
        let mut tools = built_in();
        tools.push(ToolDef {
            name: "grep".into(),
            description: "Search files.".into(),
            schema: serde_json::json!({"type": "object"}),
        });
        assert_eq!(
            prepare("grep", "{}", &tools, &[pick_file()]).map(|_| ()),
            Err("unknown tool grep; the tools are read, write, edit, shell, grep".to_owned())
        );
    }

    #[test]
    fn argument_text_that_is_not_an_object_is_returned_as_invalid_json() {
        assert_eq!(
            error("read", r#"{"path": "a"#),
            r#"{"INVALID_JSON":"{\"path\": \"a"}"#
        );
        assert_eq!(error("shell", "[1]"), r#"{"INVALID_JSON":"[1]"}"#);
    }

    #[test]
    fn field_errors_follow_the_check_order() {
        let cases = [
            ("read", "{}", "missing required field path"),
            (
                "edit",
                r#"{"path": "a", "new_string": 1}"#,
                "missing required field old_string",
            ),
            (
                "write",
                r#"{"content": 1, "path": 2}"#,
                "field path must be a string",
            ),
            (
                "write",
                r#"{"path": "a", "content": 1}"#,
                "field content must be a string",
            ),
            ("read", r#"{"path": ""}"#, "field path must not be empty"),
            (
                "read",
                r#"{"path": "a", "offset": 0}"#,
                "field offset must be at least 1",
            ),
            (
                "read",
                r#"{"path": "a", "limit": 2001}"#,
                "field limit must be between 1 and 2000",
            ),
            (
                "read",
                r#"{"path": "a", "limit": 1.5}"#,
                "field limit must be an integer",
            ),
            (
                "read",
                r#"{"path": "a", "limit": "ten"}"#,
                "field limit must be an integer",
            ),
            (
                "read",
                r#"{"path": "a", "offset": "-99999999999999999999999999999999999999999"}"#,
                "field offset must be at least 1",
            ),
            (
                "shell",
                r#"{"command": "ls", "timeout_s": -1}"#,
                "field timeout_s must be between 1 and 3600",
            ),
            (
                "shell",
                r#"{"command": "ls", "timeout_s": 3601}"#,
                "field timeout_s must be between 1 and 3600",
            ),
            (
                "shell",
                r#"{"command": "ls", "timeout_s": 1e9}"#,
                "field timeout_s must be between 1 and 3600",
            ),
            (
                "edit",
                r#"{"path": "a", "old_string": "x", "new_string": "y", "replace_all": "yes"}"#,
                "field replace_all must be a boolean",
            ),
            (
                "read",
                r#"{"zz": 1, "path": "a", "aa": 2}"#,
                "unknown field zz; the fields are path, offset, limit",
            ),
            (
                "read",
                r#"{"zz": 1, "path": "a", "limit": 0}"#,
                "field limit must be between 1 and 2000",
            ),
        ];
        for (tool, args, expected) in cases {
            assert_eq!(error(tool, args), expected, "{tool} {args}");
        }
    }

    #[test]
    fn the_schemas_offer_the_fields_bounds_and_defaults_the_checks_apply() {
        let mut tools = built_in();
        tools.extend(subagent());
        let tool = |name: &str| {
            tools
                .iter()
                .find(|t| t.name == name)
                .expect("a built-in tool")
        };
        for (name, fields) in [
            ("read", &READ[..]),
            ("write", &WRITE[..]),
            ("edit", &EDIT[..]),
            ("shell", &SHELL[..]),
            ("agent_spawn", &SPAWN[..]),
            ("agent_status", &STATUS[..]),
            ("agent_send", &SEND[..]),
            ("agent_cancel", &CANCEL[..]),
        ] {
            let schema = &tool(name).schema;
            let properties = schema["properties"].as_object().expect("properties");
            assert_eq!(properties.len(), fields.len(), "{name}");
            let required: Vec<&str> = fields
                .iter()
                .filter(|f| f.required)
                .map(|f| f.name)
                .collect();
            if required.is_empty() {
                assert!(schema.get("required").is_none(), "{name}");
            } else {
                assert_eq!(schema["required"], serde_json::json!(required), "{name}");
            }
            for field in fields {
                let property = properties.get(field.name).expect("a schema property");
                let kind = match field.kind {
                    Kind::String | Kind::Effort => "string",
                    Kind::Integer => "integer",
                    Kind::Boolean => "boolean",
                };
                let bound = |key: &str| property.get(key).and_then(Value::as_i64).map(i128::from);
                assert_eq!(property["type"], kind, "{name} {}", field.name);
                assert_eq!(bound("minimum"), field.min, "{name} {}", field.name);
                assert_eq!(bound("maximum"), field.max, "{name} {}", field.name);
            }
        }
        let ends = |name: &str, field: &str, default: &str| {
            let description = tool(name).schema["properties"][field]["description"].as_str();
            assert!(
                description.is_some_and(|d| d.ends_with(default)),
                "{name} {field}"
            );
        };
        ends("read", "offset", "Default 1.");
        ends("read", "limit", &format!("Default {DEFAULT_LIMIT}."));
        ends("edit", "replace_all", "Default false.");
        ends(
            "shell",
            "timeout_s",
            &format!("Default {DEFAULT_TIMEOUT_S}."),
        );
        let max = SHELL[1].max.expect("a bounded timeout");
        let shell = &tool("shell").description;
        assert!(
            shell.contains(&format!("(default {DEFAULT_TIMEOUT_S} s, max {max} s)")),
            "{shell}"
        );
    }
}
