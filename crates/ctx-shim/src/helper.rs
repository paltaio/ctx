//! The `ctx` helper CLI: one harness-protocol request per invocation.
//!
//! Each run connects to the harness socket, authenticates with the
//! `CTX_AGENT` token from the exec env (which is how calls are attributed
//! to agents), writes one request line, and reads the one response line.
//! Success prints the payload to stdout - raw text where the payload is
//! text, compact JSON for structured data - and exits 0. A lapsed blocking
//! window prints a detach notice with the pollable ids and exits 0. Errors
//! are one line on stderr with a nonzero exit.

use std::fmt::Write as _;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;

/// The env var carrying the caller's agent token.
pub(crate) const AGENT_TOKEN_ENV: &str = "CTX_AGENT";
/// The env var overriding the harness socket path.
pub(crate) const HARNESS_SOCK_ENV: &str = "CTX_HARNESS_SOCK";
/// Where the harness socket is mounted in the sandbox.
pub(crate) const DEFAULT_HARNESS_SOCK: &str = "/ctx/sock/harness.sock";

/// The caller's agent token and the harness socket path, from the exec
/// env; `None` when the token is unset or empty.
pub(crate) fn harness_target() -> Option<(String, PathBuf)> {
    let token = std::env::var(AGENT_TOKEN_ENV)
        .ok()
        .filter(|token| !token.is_empty())?;
    let socket = std::env::var_os(HARNESS_SOCK_ENV)
        .map_or_else(|| PathBuf::from(DEFAULT_HARNESS_SOCK), PathBuf::from);
    Some((token, socket))
}

pub(crate) const USAGE: &str = "\
usage: ctx ask <prompt> [--option TEXT]... [--multi] [--allow-other] [--block S]
       ctx form [--file PATH] [--block S]
       ctx notify [--level LEVEL] [--id ID] <message>
       ctx spawn --prompt TEXT [--agent NAME] [--engine ENGINE] [--model MODEL] [--effort EFFORT]
       ctx send <agent> <text>
       ctx agents
       ctx stop <agent>
       ctx fetch <url> [--method M] [--header NAME:VALUE]... [--data TEXT] [--out PATH] [--proxy URL]
       ctx result [--file PATH]
       ctx tool <name> [--json JSON]
       ctx wait <id>... [--any | --all] [--timeout S]
       ctx history [--agent ID] [--after SEQ] [--through SEQ] [--tail] [--kind TYPE]... [--limit N] [--max-bytes N] [--prefix]
       ctx client exec [--timeout S] [--cwd PATH] -- <argv...>
       ctx client read <path>
       ctx client write <path>";

/// The ops this module serves; `ctx <op> --help` prints usage on stdout
/// and exits 0 only for these, so an unknown op stays a usage error.
const OPS: &[&str] = &[
    "ask", "form", "notify", "spawn", "send", "agents", "stop", "fetch", "result", "tool", "wait",
    "history",
];

pub(crate) fn run(op: &str, args: &[String]) -> ExitCode {
    if OPS.contains(&op) && args.first().is_some_and(|arg| arg == "--help") {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let call = match build_call(op, args, &mut std::io::stdin()) {
        Ok(call) => call,
        Err(message) => {
            eprintln!("ctx: {message}");
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    let Some((token, socket)) = harness_target() else {
        eprintln!("ctx: {AGENT_TOKEN_ENV} is not set; helper calls need the agent token");
        return ExitCode::FAILURE;
    };
    let response = match invoke(&socket, &token, call.op, &call.args) {
        Ok(response) => response,
        Err(message) => {
            eprintln!("ctx: {message}");
            return ExitCode::FAILURE;
        }
    };
    match classify(response) {
        Outcome::Data(data) => {
            if call.op == "history"
                && let Some(data) = &data
            {
                let (lines, more) = render_history(&call.args, data);
                if let Some(lines) = lines {
                    println!("{lines}");
                }
                if let Some(more) = more {
                    eprintln!("{more}");
                }
                return ExitCode::SUCCESS;
            }
            if call.op == "wait"
                && let Some(data) = &data
            {
                return match render_wait(&call.args, data) {
                    Ok(text) => {
                        println!("{text}");
                        ExitCode::SUCCESS
                    }
                    Err(reason) => {
                        eprintln!("ctx: {reason}");
                        ExitCode::FAILURE
                    }
                };
            }
            if let Some(out) = &call.out
                && let Some(data) = &data
            {
                return match write_fetch_out(out, data) {
                    Ok(line) => {
                        println!("{line}");
                        ExitCode::SUCCESS
                    }
                    Err(reason) => {
                        eprintln!("ctx: {reason}");
                        ExitCode::FAILURE
                    }
                };
            }
            if let Some(text) = render(&call, data) {
                println!("{text}");
            }
            ExitCode::SUCCESS
        }
        Outcome::Detached(ids) => {
            println!("{}", detach_line(&ids));
            ExitCode::SUCCESS
        }
        Outcome::Expired(id) => {
            eprintln!("ctx: {}", expired_reason(&id));
            ExitCode::FAILURE
        }
        Outcome::Error(reason) => {
            eprintln!("ctx: {reason}");
            ExitCode::FAILURE
        }
    }
}

/// One harness request: the op and its args, ready for the wire, plus
/// the shim-local `fetch --out` path, which never crosses the socket.
#[derive(Debug)]
struct Call {
    op: &'static str,
    args: Value,
    out: Option<String>,
}

fn build_call(op: &str, args: &[String], stdin: &mut dyn Read) -> Result<Call, String> {
    match op {
        "ask" => ask_call(args),
        "form" => form_call(args, stdin),
        "notify" => notify_call(args),
        "spawn" => spawn_call(args, stdin),
        "send" => send_call(args, stdin),
        "agents" => agents_call(args),
        "stop" => stop_call(args),
        "fetch" => fetch_call(args, stdin),
        "result" => result_call(args),
        "tool" => tool_call(args, stdin),
        "wait" => wait_call(args),
        "history" => history_call(args),
        other => Err(format!("unknown command {other:?}")),
    }
}

/// Expands the `@` argument convention: a value starting with `@` names
/// a path whose content replaces it (`@-` reads stdin to EOF), so text
/// that must begin with a literal `@` comes from a file or stdin. Any
/// other value passes through verbatim, as does the expanded content -
/// no trimming, no trailing-newline strip. An expansion that yields the
/// empty string is an error.
fn expand_at(value: &str, stdin: &mut dyn Read) -> Result<String, String> {
    let Some(path) = value.strip_prefix('@') else {
        return Ok(value.to_owned());
    };
    let content = if path == "-" {
        let mut buf = String::new();
        stdin.read_to_string(&mut buf).map(|_| buf)
    } else {
        std::fs::read_to_string(path)
    }
    .map_err(|e| format!("cannot read {path:?}: {e}"))?;
    if content.is_empty() {
        return Err(format!("empty input from @{path}"));
    }
    Ok(content)
}

/// Sugar for a one-question form: the flags build the single question
/// verbatim, with no combination checks - the host validates the form.
fn ask_call(args: &[String]) -> Result<Call, String> {
    let parsed = scan(
        args,
        &["--multi", "--allow-other"],
        &["--option", "--block"],
    )?;
    let mut question = json!({ "id": "q" });
    let options = parsed.values("--option");
    if options.is_empty() {
        question["freeform"] = json!(true);
    } else {
        question["options"] = options
            .iter()
            .map(|label| json!({ "label": label }))
            .collect();
    }
    if parsed.on("--multi") {
        question["multi"] = json!(true);
    }
    if parsed.on("--allow-other") {
        question["allow_other"] = json!(true);
    }
    let block = match parsed.one("--block")? {
        Some(value) => Some(seconds("--block", value)?),
        None => None,
    };
    let [prompt] = exact(parsed.positionals, ["<prompt>"])?;
    question["prompt"] = json!(prompt);
    let mut body = json!({ "questions": [question] });
    if let Some(block) = block {
        body["block_s"] = json!(block);
    }
    Ok(Call {
        op: "ask",
        args: body,
        out: None,
    })
}

/// Ships a form document as the ask op's args. The document is passed
/// through unparsed beyond well-formedness: it must be a JSON object,
/// and everything else is host-side validation.
fn form_call(args: &[String], stdin: &mut dyn Read) -> Result<Call, String> {
    let parsed = scan(args, &[], &["--file", "--block"])?;
    let block = match parsed.one("--block")? {
        Some(value) => Some(seconds("--block", value)?),
        None => None,
    };
    let file = parsed.one("--file")?.map(str::to_owned);
    exact(parsed.positionals, [])?;
    let content = if let Some(path) = file {
        std::fs::read_to_string(&path).map_err(|e| format!("cannot read {path:?}: {e}"))?
    } else {
        let mut buf = String::new();
        stdin
            .read_to_string(&mut buf)
            .map_err(|e| format!("cannot read stdin: {e}"))?;
        buf
    };
    let mut document: Value = serde_json::from_str(&content)
        .map_err(|e| format!("form document is not valid JSON: {e}"))?;
    if !document.is_object() {
        return Err("form document must be a JSON object".to_owned());
    }
    if let Some(block) = block {
        document["block_s"] = json!(block);
    }
    Ok(Call {
        op: "ask",
        args: document,
        out: None,
    })
}

fn notify_call(args: &[String]) -> Result<Call, String> {
    let parsed = scan(args, &[], &["--level", "--id"])?;
    let mut body = json!({});
    if let Some(level) = parsed.one("--level")? {
        body["level"] = json!(level);
    }
    // An empty --id ships as-is; the host rejects it.
    if let Some(id) = parsed.one("--id")? {
        body["id"] = json!(id);
    }
    let [message] = exact(parsed.positionals, ["<message>"])?;
    body["message"] = json!(message);
    Ok(Call {
        op: "notify",
        args: body,
        out: None,
    })
}

fn spawn_call(args: &[String], stdin: &mut dyn Read) -> Result<Call, String> {
    let parsed = scan(
        args,
        &[],
        &["--engine", "--model", "--effort", "--prompt", "--agent"],
    )?;
    let engine = parsed.one("--engine")?;
    let agent = parsed.one("--agent")?;
    if engine.is_none() && agent.is_none() {
        return Err("spawn needs --engine or --agent".to_owned());
    }
    let prompt = parsed.one("--prompt")?.ok_or("spawn needs --prompt")?;
    let prompt = expand_at(prompt, stdin)?;
    let mut body = json!({ "prompt": prompt });
    if let Some(engine) = engine {
        body["engine"] = json!(engine);
    }
    if let Some(agent) = agent {
        body["agent"] = json!(agent);
    }
    if let Some(model) = parsed.one("--model")? {
        body["model"] = json!(model);
    }
    if let Some(effort) = parsed.one("--effort")? {
        body["effort"] = json!(effort);
    }
    exact(parsed.positionals, [])?;
    Ok(Call {
        op: "spawn",
        args: body,
        out: None,
    })
}

fn send_call(args: &[String], stdin: &mut dyn Read) -> Result<Call, String> {
    let parsed = scan(args, &[], &[])?;
    let [agent, text] = exact(parsed.positionals, ["<agent>", "<text>"])?;
    let text = expand_at(&text, stdin)?;
    Ok(Call {
        op: "send",
        args: json!({ "agent": agent, "text": text }),
        out: None,
    })
}

fn agents_call(args: &[String]) -> Result<Call, String> {
    let parsed = scan(args, &[], &[])?;
    exact(parsed.positionals, [])?;
    Ok(Call {
        op: "agents",
        args: json!({}),
        out: None,
    })
}

fn stop_call(args: &[String]) -> Result<Call, String> {
    let parsed = scan(args, &[], &[])?;
    let [agent] = exact(parsed.positionals, ["<agent>"])?;
    Ok(Call {
        op: "stop",
        args: json!({ "agent": agent }),
        out: None,
    })
}

fn fetch_call(args: &[String], stdin: &mut dyn Read) -> Result<Call, String> {
    let parsed = scan(
        args,
        &[],
        &["--method", "--header", "--data", "--out", "--proxy"],
    )?;
    let mut body = json!({});
    if let Some(method) = parsed.one("--method")? {
        body["method"] = json!(method);
    }
    let headers = parsed.values("--header");
    if !headers.is_empty() {
        body["headers"] = json!(headers);
    }
    if let Some(data) = parsed.one("--data")? {
        body["data"] = json!(expand_at(data, stdin)?);
    }
    if let Some(proxy) = parsed.one("--proxy")? {
        body["proxy"] = json!(proxy);
    }
    let out = parsed.one("--out")?.map(str::to_owned);
    let [url] = exact(parsed.positionals, ["<url>"])?;
    body["url"] = json!(url);
    Ok(Call {
        op: "fetch",
        args: body,
        out,
    })
}

fn result_call(args: &[String]) -> Result<Call, String> {
    let parsed = scan(args, &[], &["--file"])?;
    let content = if let Some(path) = parsed.one("--file")? {
        std::fs::read_to_string(path).map_err(|e| format!("cannot read {path:?}: {e}"))?
    } else {
        let mut buf = String::new();
        std::io::stdin()
            .read_to_string(&mut buf)
            .map_err(|e| format!("cannot read stdin: {e}"))?;
        buf
    };
    exact(parsed.positionals, [])?;
    Ok(Call {
        op: "result",
        args: json!({ "payload": payload(&content) }),
        out: None,
    })
}

fn tool_call(args: &[String], stdin: &mut dyn Read) -> Result<Call, String> {
    let parsed = scan(args, &[], &["--json"])?;
    let mut body = json!({});
    if let Some(raw) = parsed.one("--json")? {
        let raw = expand_at(raw, stdin)?;
        let value: Value =
            serde_json::from_str(&raw).map_err(|e| format!("--json is not valid JSON: {e}"))?;
        body["args"] = value;
    }
    let [name] = exact(parsed.positionals, ["<name>"])?;
    body["name"] = json!(name);
    Ok(Call {
        op: "tool",
        args: body,
        out: None,
    })
}

fn wait_call(args: &[String]) -> Result<Call, String> {
    let parsed = scan(args, &["--any", "--all"], &["--timeout"])?;
    if parsed.on("--any") && parsed.on("--all") {
        return Err("--any and --all are mutually exclusive".to_owned());
    }
    if parsed.positionals.is_empty() {
        return Err("missing <id>".to_owned());
    }
    let mode = if parsed.on("--any") {
        Some("any")
    } else if parsed.on("--all") {
        Some("all")
    } else {
        None
    };
    let timeout = match parsed.one("--timeout")? {
        Some(value) => Some(seconds("--timeout", value)?),
        None => None,
    };
    let mut body = json!({ "ids": parsed.positionals });
    if let Some(mode) = mode {
        body["mode"] = json!(mode);
    }
    if let Some(timeout) = timeout {
        body["timeout_s"] = json!(timeout);
    }
    Ok(Call {
        op: "wait",
        args: body,
        out: None,
    })
}

/// Builds the history op's args, each field only when its flag was
/// given; ranges, kinds, and flag combinations are checked host-side.
fn history_call(args: &[String]) -> Result<Call, String> {
    let parsed = scan(
        args,
        &["--tail", "--prefix"],
        &[
            "--agent",
            "--after",
            "--through",
            "--kind",
            "--limit",
            "--max-bytes",
        ],
    )?;
    let mut body = json!({});
    if let Some(agent) = parsed.one("--agent")? {
        body["agent"] = json!(agent);
    }
    for (flag, field) in [
        ("--after", "after"),
        ("--through", "through"),
        ("--limit", "limit"),
        ("--max-bytes", "max_bytes"),
    ] {
        if let Some(value) = parsed.one(flag)? {
            body[field] = json!(whole_number(flag, value)?);
        }
    }
    if parsed.once("--tail")? {
        body["tail"] = json!(true);
    }
    let kinds = parsed.values("--kind");
    if !kinds.is_empty() {
        body["kinds"] = json!(kinds);
    }
    if parsed.once("--prefix")? {
        body["prefix"] = json!(true);
    }
    exact(parsed.positionals, [])?;
    Ok(Call {
        op: "history",
        args: body,
        out: None,
    })
}

/// Parses a whole-number flag value.
fn whole_number(flag: &str, value: &str) -> Result<u64, String> {
    value
        .parse()
        .map_err(|_| format!("{flag} needs a whole number"))
}

/// A result payload: JSON when the text parses as JSON, raw text
/// otherwise. One trailing newline is shell-pipe residue, not payload.
fn payload(content: &str) -> Value {
    let content = content.strip_suffix('\n').unwrap_or(content);
    serde_json::from_str(content).unwrap_or_else(|_| Value::String(content.to_owned()))
}

/// An op's arguments, split by the flags it accepts: switches take no
/// value, options take one (`--flag value` or `--flag=value`), anything
/// else is positional.
struct Parsed {
    positionals: Vec<String>,
    switches: Vec<String>,
    options: Vec<(String, String)>,
}

impl Parsed {
    fn on(&self, flag: &str) -> bool {
        self.switches.iter().any(|s| s == flag)
    }

    fn values(&self, flag: &str) -> Vec<&str> {
        self.options
            .iter()
            .filter(|(name, _)| name == flag)
            .map(|(_, value)| value.as_str())
            .collect()
    }

    /// Whether the switch was given; repeating it is an error.
    fn once(&self, flag: &str) -> Result<bool, String> {
        match self.switches.iter().filter(|s| *s == flag).count() {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(format!("{flag} given twice")),
        }
    }

    /// The flag's single value; repeating a non-repeatable flag is an
    /// error.
    fn one(&self, flag: &str) -> Result<Option<&str>, String> {
        let values = self.values(flag);
        if values.len() > 1 {
            return Err(format!("{flag} given twice"));
        }
        Ok(values.first().copied())
    }
}

fn scan(args: &[String], switches: &[&str], options: &[&str]) -> Result<Parsed, String> {
    let mut parsed = Parsed {
        positionals: Vec::new(),
        switches: Vec::new(),
        options: Vec::new(),
    };
    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        if !arg.starts_with("--") {
            parsed.positionals.push(arg.clone());
            continue;
        }
        let (flag, inline) = match arg.split_once('=') {
            Some((flag, value)) => (flag, Some(value.to_owned())),
            None => (arg.as_str(), None),
        };
        if switches.contains(&flag) {
            if inline.is_some() {
                return Err(format!("{flag} takes no value"));
            }
            parsed.switches.push(flag.to_owned());
        } else if options.contains(&flag) {
            let value = match inline {
                Some(value) => value,
                None => rest.next().ok_or(format!("{flag} needs a value"))?.clone(),
            };
            parsed.options.push((flag.to_owned(), value));
        } else {
            return Err(format!("unknown flag {arg:?}"));
        }
    }
    Ok(parsed)
}

/// Takes an op's exact positional arguments; `names` label the missing
/// one in the error.
fn exact<const N: usize>(found: Vec<String>, names: [&str; N]) -> Result<[String; N], String> {
    if found.len() < N {
        return Err(format!("missing {}", names[found.len()]));
    }
    <[String; N]>::try_from(found).map_err(|extra| format!("unexpected argument {:?}", extra[N]))
}

/// Parses a whole-seconds flag value.
fn seconds(flag: &str, value: &str) -> Result<u64, String> {
    value
        .parse()
        .map_err(|_| format!("{flag} needs a whole number of seconds"))
}

/// The four shapes a response line can take.
pub(crate) enum Outcome {
    /// `{"ok": true}`, with data when the op returns any.
    Data(Option<Value>),
    /// `{"ok": true, "detached": ...}`: the blocking window lapsed. The
    /// wait op lists its still-pending ids as an array, one-element calls
    /// included; every other op names its one pollable id as a string.
    Detached(Vec<String>),
    /// `{"expired": id}`: the question's `ttl_s` lapsed unanswered.
    Expired(String),
    /// `{"ok": false, "error": {...}}`, reduced to its readable reason.
    Error(String),
}

pub(crate) fn classify(mut response: Value) -> Outcome {
    if let Some(id) = response["expired"].as_str() {
        return Outcome::Expired(id.to_owned());
    }
    if response["ok"].as_bool() == Some(true) {
        match &response["detached"] {
            Value::String(id) => return Outcome::Detached(vec![id.clone()]),
            Value::Array(ids) => {
                return Outcome::Detached(
                    ids.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_owned)
                        .collect(),
                );
            }
            _ => {}
        }
        let data = match response.get_mut("data") {
            Some(data) if !data.is_null() => Some(data.take()),
            _ => None,
        };
        return Outcome::Data(data);
    }
    let error = &response["error"];
    let reason = match (error["code"].as_str(), error["message"].as_str()) {
        (_, Some(message)) if !message.is_empty() => message.to_owned(),
        (Some(code), _) => code.to_owned(),
        _ => "request failed".to_owned(),
    };
    Outcome::Error(reason)
}

/// The stderr reason for a question that expired unanswered, shared by
/// the top-level expiry response and the single-id wait payload.
fn expired_reason(id: &str) -> String {
    format!("question {id} expired with no answer; proceed on your own judgment")
}

/// The detach notice line: the still-pollable ids and how to poll them.
fn detach_line(ids: &[String]) -> String {
    let ids = ids.join(" ");
    format!("detached: {ids} (poll with ctx wait {ids})")
}

/// Shapes an op's response data for stdout; `None` prints nothing.
fn render(call: &Call, data: Option<Value>) -> Option<String> {
    let data = data?;
    match call.op {
        "ask" => Some(render_form_answer(&call.args["questions"], &data)),
        "tool" => Some(render_result(&data)),
        "spawn" => Some(match data.get("agent").and_then(Value::as_str) {
            Some(agent) => agent.to_owned(),
            None => data.to_string(),
        }),
        "agents" => match data.get("agents").and_then(Value::as_array) {
            Some(rows) if rows.is_empty() => None,
            // One compact JSON object per line, so agents can grep and
            // loop over the list in shell.
            Some(rows) => Some(
                rows.iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join("\n"),
            ),
            None => Some(data.to_string()),
        },
        _ => Some(data.to_string()),
    }
}

/// Renders a delivered form answer against the questions this call
/// sent: a single freeform question's answer prints its `text` raw, a
/// single option question's lone selection (no `other`, no `notes`)
/// prints the label raw, and everything else prints the delivered
/// `answers` object as compact JSON. The host-stamped `source` never
/// affects case selection. The questions value is inspected read-only;
/// the host already validated the form, and anything unexpected falls
/// through to the JSON case.
fn render_form_answer(questions: &Value, data: &Value) -> String {
    let Some(answers) = data.get("answers") else {
        return data.to_string();
    };
    if let Some([question]) = questions.as_array().map(Vec::as_slice)
        && let Some(id) = question.get("id").and_then(Value::as_str)
        && let Some(answer) = answers.get(id)
    {
        if question.get("options").is_none()
            && let Some(text) = answer.get("text").and_then(Value::as_str)
        {
            return text.to_owned();
        }
        if question.get("options").is_some()
            && answer.get("other").is_none()
            && answer.get("notes").is_none()
            && let Some(selected) = answer.get("selected").and_then(Value::as_array)
            && let [label] = selected.as_slice()
            && let Some(label) = label.as_str()
        {
            return label.to_owned();
        }
    }
    answers.to_string()
}

/// A tool or wait payload: raw text when the result is text, compact
/// JSON otherwise.
fn render_result(data: &Value) -> String {
    match data.get("result") {
        Some(Value::String(text)) => text.clone(),
        Some(value) => value.to_string(),
        None => data.to_string(),
    }
}

/// Shapes a delivered wait payload against the ids this call sent. With
/// several ids the response's data object prints as compact JSON on one
/// line whatever the mode; a negative outcome inside it is data, not a
/// failure. With exactly one id the result renders by kind: an agent
/// notice raw, an answered question's delivered answers object as
/// compact JSON (the wait holds no form spec, so a single freeform
/// answer prints the same way), a resolved callback via the result
/// rule, while a question expiry or a failed callback becomes the `Err`
/// reason printed to stderr at exit 1.
fn render_wait(args: &Value, data: &Value) -> Result<String, String> {
    let ids = args["ids"].as_array().map_or(&[][..], Vec::as_slice);
    let [id] = ids else {
        return Ok(data.to_string());
    };
    let id = id.as_str().unwrap_or_default();
    let result = data
        .get("results")
        .and_then(|results| results.get(id))
        .unwrap_or(data);
    if let Some(notice) = result.get("notice").and_then(Value::as_str) {
        return Ok(notice.to_owned());
    }
    if let Some(answers) = result.get("answers") {
        return Ok(answers.to_string());
    }
    if result.get("expired").and_then(Value::as_bool) == Some(true) {
        return Err(expired_reason(id));
    }
    if let Some(error) = result.get("error").and_then(Value::as_str) {
        return Err(error.to_owned());
    }
    Ok(render_result(result))
}

/// Shapes a history page: its lines for stdout, one per line and
/// nothing for an empty page, and when more remains the stderr line
/// naming the next page's command - the call's own flags in usage
/// order, then `--after` and `--through` from the page's `next`.
fn render_history(args: &Value, data: &Value) -> (Option<String>, Option<String>) {
    let lines: Vec<&str> = data["lines"]
        .as_array()
        .map(|lines| lines.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let stdout = (!lines.is_empty()).then(|| lines.join("\n"));
    let next = &data["next"];
    let (Some(after), Some(through)) = (next["after"].as_u64(), next["through"].as_u64()) else {
        return (stdout, None);
    };
    let mut more = String::from("more: ctx history");
    if let Some(agent) = args["agent"].as_str() {
        let _ = write!(more, " --agent {agent}");
    }
    if args["tail"].as_bool() == Some(true) {
        more.push_str(" --tail");
    }
    for kind in args["kinds"].as_array().into_iter().flatten() {
        if let Some(kind) = kind.as_str() {
            let _ = write!(more, " --kind {kind}");
        }
    }
    if let Some(limit) = args["limit"].as_u64() {
        let _ = write!(more, " --limit {limit}");
    }
    if let Some(max_bytes) = args["max_bytes"].as_u64() {
        let _ = write!(more, " --max-bytes {max_bytes}");
    }
    if args["prefix"].as_bool() == Some(true) {
        more.push_str(" --prefix");
    }
    let _ = write!(more, " --after {after} --through {through}");
    (stdout, Some(more))
}

/// Writes a fetched body's bytes to the `--out` path and builds the
/// one-line summary: status, content-type (`-` when the header is
/// absent), bytes written, and the path, with a trailing `truncated`
/// token when the harness capped the body.
fn write_fetch_out(path: &str, data: &Value) -> Result<String, String> {
    let body = data["body"].as_str().unwrap_or_default();
    std::fs::write(path, body).map_err(|e| format!("cannot write {path:?}: {e}"))?;
    let content_type = data["headers"]["content-type"].as_str().unwrap_or("-");
    let mut line = format!("{} {content_type} {} -> {path}", data["status"], body.len());
    if data["truncated"].as_bool() == Some(true) {
        line.push_str(" truncated");
    }
    Ok(line)
}

/// Sends one harness request and blocks for its one response line.
#[tokio::main(flavor = "current_thread")]
pub(crate) async fn invoke(
    socket: &Path,
    token: &str,
    op: &str,
    args: &Value,
) -> Result<Value, String> {
    request(socket, token, op, args).await
}

/// Writes the one request line and reads the one response line.
async fn request(socket: &Path, token: &str, op: &str, args: &Value) -> Result<Value, String> {
    let mut stream = UnixStream::connect(socket)
        .await
        .map_err(|e| format!("cannot connect to harness socket {}: {e}", socket.display()))?;
    let mut line = json!({ "op": op, "token": token, "args": args }).to_string();
    line.push('\n');
    stream
        .write_all(line.as_bytes())
        .await
        .map_err(|e| format!("cannot send request: {e}"))?;
    let mut response = String::new();
    let read = BufReader::new(stream)
        .read_line(&mut response)
        .await
        .map_err(|e| format!("cannot read response: {e}"))?;
    if read == 0 {
        return Err("harness closed the connection without a response".to_owned());
    }
    serde_json::from_str(&response).map_err(|e| format!("unparseable response: {e}"))
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "tests unwrap and panic on failure"
)]
mod tests {
    use super::*;

    use std::path::PathBuf;

    use tokio::net::UnixListener;
    use tokio::task::JoinHandle;

    /// Builds a call with stdin at EOF, the shape of every test that
    /// does not exercise `@-`.
    fn build(op: &str, args: &[String]) -> Result<Call, String> {
        build_call(op, args, &mut std::io::empty())
    }

    /// argv for each command that expands `@`, with `value` in the
    /// expanding slot, plus the wire field the result lands in. The
    /// `tool` slot is parsed as JSON after expansion, so content shared
    /// across all four must itself be JSON.
    fn at_slots(value: &str) -> [(&'static str, Vec<String>, &'static str); 4] {
        let v = || value.to_owned();
        [
            (
                "spawn",
                vec![
                    "--engine".to_owned(),
                    "claude".to_owned(),
                    "--prompt".to_owned(),
                    v(),
                ],
                "prompt",
            ),
            ("send", vec!["a1".to_owned(), v()], "text"),
            (
                "tool",
                vec!["lint".to_owned(), "--json".to_owned(), v()],
                "args",
            ),
            (
                "fetch",
                vec!["https://example.com".to_owned(), "--data".to_owned(), v()],
                "data",
            ),
        ]
    }

    /// The wire value each slot carries after expanding `[3]`: the
    /// `tool` slot parses it as JSON, every other slot keeps the raw
    /// string.
    fn expected_for(op: &str) -> Value {
        if op == "tool" {
            json!([3])
        } else {
            json!("[3]")
        }
    }

    /// A one-shot harness stand-in: accepts one connection, reads one
    /// request line, replies with the scripted line, and hands the parsed
    /// request back through its join handle.
    fn scripted_server(dir: &Path, reply: &'static str) -> (PathBuf, JoinHandle<Value>) {
        let path = dir.join("harness.sock");
        let listener = UnixListener::bind(&path).unwrap();
        let handle = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let (read, mut write) = stream.into_split();
            let mut line = String::new();
            BufReader::new(read).read_line(&mut line).await.unwrap();
            write.write_all(reply.as_bytes()).await.unwrap();
            write.shutdown().await.unwrap();
            serde_json::from_str(&line).unwrap()
        });
        (path, handle)
    }

    #[tokio::test]
    async fn a_request_carries_op_token_and_args() {
        let dir = tempfile::tempdir().unwrap();
        let (sock, server) = scripted_server(dir.path(), "{\"ok\":true}\n");
        let call = Call {
            op: "notify",
            args: json!({ "message": "done" }),
            out: None,
        };
        request(&sock, "tok-1", call.op, &call.args).await.unwrap();
        let seen = server.await.unwrap();
        assert_eq!(seen["op"], "notify");
        assert_eq!(seen["token"], "tok-1");
        assert_eq!(seen["args"], json!({ "message": "done" }));
    }

    #[tokio::test]
    async fn an_ok_response_returns_its_data() {
        let dir = tempfile::tempdir().unwrap();
        let (sock, _server) = scripted_server(
            dir.path(),
            "{\"ok\":true,\"data\":{\"answers\":{\"q\":{\"text\":\"yes\",\"source\":\"operator\"}}}}\n",
        );
        let call = build("ask", &["deploy?".to_owned()]).unwrap();
        let response = request(&sock, "tok", call.op, &call.args).await.unwrap();
        let Outcome::Data(data) = classify(response) else {
            panic!("expected data");
        };
        assert_eq!(render(&call, data).unwrap(), "yes");
    }

    #[tokio::test]
    async fn a_detached_response_reports_the_id() {
        let dir = tempfile::tempdir().unwrap();
        let (sock, _server) = scripted_server(dir.path(), "{\"ok\":true,\"detached\":\"q7\"}\n");
        let call = build("ask", &["deploy?".to_owned()]).unwrap();
        let response = request(&sock, "tok", call.op, &call.args).await.unwrap();
        let Outcome::Detached(ids) = classify(response) else {
            panic!("expected a detach notice");
        };
        assert_eq!(ids, ["q7"]);
    }

    #[tokio::test]
    async fn an_error_response_surfaces_its_message() {
        let dir = tempfile::tempdir().unwrap();
        let (sock, _server) = scripted_server(
            dir.path(),
            "{\"ok\":false,\"error\":{\"code\":\"denied\",\"message\":\"unknown agent token\"}}\n",
        );
        let call = Call {
            op: "agents",
            args: json!({}),
            out: None,
        };
        let response = request(&sock, "bad", call.op, &call.args).await.unwrap();
        let Outcome::Error(reason) = classify(response) else {
            panic!("expected an error");
        };
        assert_eq!(reason, "unknown agent token");
    }

    #[tokio::test]
    async fn a_missing_socket_is_a_clear_error() {
        let dir = tempfile::tempdir().unwrap();
        let call = Call {
            op: "agents",
            args: json!({}),
            out: None,
        };
        let err = request(&dir.path().join("gone.sock"), "tok", call.op, &call.args)
            .await
            .unwrap_err();
        assert!(err.contains("cannot connect"), "unexpected error: {err}");
    }

    #[tokio::test]
    async fn a_response_less_close_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("harness.sock");
        let listener = UnixListener::bind(&path).unwrap();
        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let mut line = String::new();
            BufReader::new(stream).read_line(&mut line).await.unwrap();
        });
        let call = Call {
            op: "agents",
            args: json!({}),
            out: None,
        };
        let err = request(&path, "tok", call.op, &call.args)
            .await
            .unwrap_err();
        assert!(
            err.contains("without a response"),
            "unexpected error: {err}"
        );
        server.await.unwrap();
    }

    #[test]
    fn ask_flags_build_a_one_question_form() {
        let args: Vec<String> = [
            "deploy?",
            "--option",
            "yes",
            "--option",
            "no",
            "--multi",
            "--allow-other",
            "--block",
            "30",
        ]
        .iter()
        .map(ToString::to_string)
        .collect();
        let call = build("ask", &args).unwrap();
        assert_eq!(call.op, "ask");
        assert_eq!(
            call.args,
            json!({
                "questions": [{
                    "id": "q",
                    "prompt": "deploy?",
                    "options": [{ "label": "yes" }, { "label": "no" }],
                    "multi": true,
                    "allow_other": true,
                }],
                "block_s": 30,
            })
        );
    }

    #[test]
    fn a_bare_ask_builds_a_freeform_question() {
        let call = build("ask", &["deploy?".to_owned()]).unwrap();
        assert_eq!(
            call.args,
            json!({ "questions": [{ "id": "q", "prompt": "deploy?", "freeform": true }] })
        );
    }

    #[test]
    fn ask_multi_without_options_still_ships() {
        let call = build("ask", &["deploy?".to_owned(), "--multi".to_owned()]).unwrap();
        assert_eq!(
            call.args,
            json!({ "questions": [{
                "id": "q",
                "prompt": "deploy?",
                "freeform": true,
                "multi": true,
            }] })
        );
    }

    #[test]
    fn a_form_document_passes_through_unparsed() {
        let doc = json!({
            "questions": [{ "id": "scope", "mystery": 1 }],
            "ttl_s": 600,
            "extra": "kept",
        });
        let call = build_call("form", &[], &mut doc.to_string().as_bytes()).unwrap();
        assert_eq!(call.op, "ask");
        assert_eq!(call.args, doc);
    }

    #[test]
    fn form_block_overrides_the_document_block_s() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("form.json");
        std::fs::write(&file, "{\"questions\":[],\"block_s\":600,\"ttl_s\":60}").unwrap();
        let args = vec![
            "--file".to_owned(),
            file.display().to_string(),
            "--block".to_owned(),
            "30".to_owned(),
        ];
        let call = build("form", &args).unwrap();
        assert_eq!(
            call.args,
            json!({ "questions": [], "block_s": 30, "ttl_s": 60 })
        );
    }

    #[test]
    fn a_malformed_form_document_is_an_argument_error() {
        let err = build_call("form", &[], &mut "{oops".as_bytes()).unwrap_err();
        assert!(
            err.starts_with("form document is not valid JSON:"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn a_non_object_form_document_is_rejected() {
        let err = build_call("form", &[], &mut "[1,2]".as_bytes()).unwrap_err();
        assert_eq!(err, "form document must be a JSON object");
    }

    #[test]
    fn a_missing_form_file_is_an_argument_error() {
        let args = vec!["--file".to_owned(), "missing-form.json".to_owned()];
        let err = build("form", &args).unwrap_err();
        assert!(
            err.starts_with("cannot read \"missing-form.json\":"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn spawn_requires_engine_and_prompt() {
        let err = build("spawn", &["--engine".to_owned(), "claude".to_owned()]).unwrap_err();
        assert!(err.contains("--prompt"), "unexpected error: {err}");
    }

    #[test]
    fn spawn_needs_an_engine_or_a_definition() {
        let err = build("spawn", &["--prompt".to_owned(), "x".to_owned()]).unwrap_err();
        assert!(
            err.contains("--engine or --agent"),
            "unexpected error: {err}"
        );

        let args: Vec<String> = ["--agent", "reviewer", "--prompt", "x"]
            .iter()
            .map(ToString::to_string)
            .collect();
        let call = build("spawn", &args).unwrap();
        assert_eq!(call.args, json!({ "agent": "reviewer", "prompt": "x" }));
    }

    #[test]
    fn fetch_reads_data_from_a_file() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("body.json");
        std::fs::write(&file, "{\"a\":1}").unwrap();
        let args = vec![
            "https://example.com".to_owned(),
            "--method".to_owned(),
            "POST".to_owned(),
            "--header".to_owned(),
            "content-type: application/json".to_owned(),
            "--data".to_owned(),
            format!("@{}", file.display()),
        ];
        let call = build("fetch", &args).unwrap();
        assert_eq!(
            call.args,
            json!({
                "url": "https://example.com",
                "method": "POST",
                "headers": ["content-type: application/json"],
                "data": "{\"a\":1}",
            })
        );
    }

    #[test]
    fn notify_id_lands_in_args_and_absent_stays_absent() {
        let args: Vec<String> = ["--level", "warn", "--id", "patch-progress", "3 of 5"]
            .iter()
            .map(ToString::to_string)
            .collect();
        let call = build("notify", &args).unwrap();
        assert_eq!(
            call.args,
            json!({ "message": "3 of 5", "level": "warn", "id": "patch-progress" })
        );

        let call = build("notify", &["done".to_owned()]).unwrap();
        assert_eq!(call.args, json!({ "message": "done" }));
    }

    #[test]
    fn an_empty_notify_id_ships_for_the_host_to_reject() {
        let args: Vec<String> = ["--id", "", "done"]
            .iter()
            .map(ToString::to_string)
            .collect();
        let call = build("notify", &args).unwrap();
        assert_eq!(call.args, json!({ "message": "done", "id": "" }));
    }

    #[test]
    fn fetch_out_stays_off_the_wire() {
        let args = vec![
            "https://example.com".to_owned(),
            "--out".to_owned(),
            "page.html".to_owned(),
        ];
        let call = build("fetch", &args).unwrap();
        assert_eq!(call.args, json!({ "url": "https://example.com" }));
        assert_eq!(call.out.as_deref(), Some("page.html"));

        let call = build("fetch", &["https://example.com".to_owned()]).unwrap();
        assert_eq!(call.out, None);
    }

    #[test]
    fn fetch_out_writes_the_body_and_summarizes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("page.html").display().to_string();
        let data = json!({
            "status": 200,
            "headers": { "content-type": "text/html" },
            "body": "<html>ok</html>",
            "truncated": false,
        });
        let line = write_fetch_out(&path, &data).unwrap();
        assert_eq!(line, format!("200 text/html 15 -> {path}"));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "<html>ok</html>");
    }

    #[test]
    fn fetch_out_marks_truncation_and_a_missing_content_type() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("body").display().to_string();
        let data = json!({ "status": 502, "headers": {}, "body": "abc", "truncated": true });
        let line = write_fetch_out(&path, &data).unwrap();
        assert_eq!(line, format!("502 - 3 -> {path} truncated"));
    }

    #[test]
    fn an_unwritable_fetch_out_path_is_a_write_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir
            .path()
            .join("missing-dir/page.html")
            .display()
            .to_string();
        let data = json!({ "status": 200, "headers": {}, "body": "x", "truncated": false });
        let err = write_fetch_out(&path, &data).unwrap_err();
        assert!(
            err.starts_with(&format!("cannot write {path:?}:")),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn fetch_without_out_renders_the_full_response() {
        let call = build("fetch", &["https://example.com".to_owned()]).unwrap();
        let data = json!({ "status": 200, "headers": {}, "body": "ok", "truncated": false });
        assert_eq!(render(&call, Some(data.clone())).unwrap(), data.to_string());
    }

    #[test]
    fn result_parses_json_and_keeps_raw_text() {
        assert_eq!(payload("{\"a\":1}\n"), json!({ "a": 1 }));
        assert_eq!(payload("plain text\n"), json!("plain text"));
    }

    #[test]
    fn tool_rejects_invalid_json() {
        let args = vec!["lint".to_owned(), "--json".to_owned(), "{oops".to_owned()];
        let err = build("tool", &args).unwrap_err();
        assert!(err.contains("not valid JSON"), "unexpected error: {err}");
    }

    #[test]
    fn an_unknown_command_is_rejected() {
        let err = build("frob", &[]).unwrap_err();
        assert!(err.contains("unknown command"), "unexpected error: {err}");
    }

    #[test]
    fn extra_positionals_are_rejected() {
        let err = build("stop", &["a1".to_owned(), "a2".to_owned()]).unwrap_err();
        assert!(
            err.contains("unexpected argument"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn agents_rows_render_one_per_line() {
        let data = json!({ "agents": [
            { "id": "a1", "state": "running" },
            { "id": "a2", "state": "finished" },
        ]});
        let call = build("agents", &[]).unwrap();
        let text = render(&call, Some(data)).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].contains("\"a1\""));
        assert!(lines[1].contains("\"finished\""));
    }

    #[test]
    fn empty_data_renders_nothing() {
        let call = build("notify", &["done".to_owned()]).unwrap();
        assert_eq!(render(&call, None), None);
    }

    /// A form call built from the given document, as `ctx form` on stdin
    /// would.
    fn form(doc: &Value) -> Call {
        build_call("form", &[], &mut doc.to_string().as_bytes()).unwrap()
    }

    #[test]
    fn a_single_freeform_answer_renders_its_text_raw() {
        let ask = build("ask", &["ticket?".to_owned()]).unwrap();
        let data = json!({ "answers": { "q": { "text": "OPS-441", "source": "operator" } } });
        assert_eq!(render(&ask, Some(data)).unwrap(), "OPS-441");

        let via_form = form(&json!({
            "questions": [{ "id": "reason", "prompt": "ticket?", "freeform": true }],
        }));
        let data = json!({ "answers": { "reason": { "text": "OPS-441", "source": "operator" } } });
        assert_eq!(render(&via_form, Some(data)).unwrap(), "OPS-441");
    }

    #[test]
    fn a_single_selected_label_renders_raw() {
        let args: Vec<String> = ["scope?", "--option", "all", "--option", "linux-only"]
            .iter()
            .map(ToString::to_string)
            .collect();
        let ask = build("ask", &args).unwrap();
        let data = json!({ "answers": { "q": { "selected": ["all"], "source": "operator" } } });
        assert_eq!(render(&ask, Some(data)).unwrap(), "all");

        let via_form = form(&json!({
            "questions": [{ "id": "scope", "prompt": "scope?",
                            "options": [{ "label": "all" }, { "label": "linux-only" }] }],
        }));
        let data = json!({ "answers": { "scope": { "selected": ["all"], "source": "operator" } } });
        assert_eq!(render(&via_form, Some(data)).unwrap(), "all");
    }

    #[test]
    fn every_other_answer_renders_as_compact_json() {
        let two_questions = form(&json!({
            "questions": [
                { "id": "scope", "prompt": "scope?", "options": [{ "label": "all" }] },
                { "id": "reason", "prompt": "ticket?", "freeform": true },
            ],
        }));
        let single_select = {
            let args: Vec<String> = ["scope?", "--option", "all", "--option", "linux-only"]
                .iter()
                .map(ToString::to_string)
                .collect();
            build("ask", &args).unwrap()
        };
        let cases = [
            // A multi-question form, even partially answered.
            (
                &two_questions,
                json!({ "reason": { "text": "OPS-441", "source": "operator" } }),
            ),
            // A lone selection with notes riding along.
            (
                &single_select,
                json!({ "q": { "selected": ["all"], "notes": "skip db-3", "source": "operator" } }),
            ),
            // An other answer instead of a selection.
            (
                &single_select,
                json!({ "q": { "other": "windows", "source": "operator" } }),
            ),
            // Multiple selections.
            (
                &single_select,
                json!({ "q": { "selected": ["all", "linux-only"], "source": "operator" } }),
            ),
        ];
        for (call, answers) in cases {
            let rendered = render(call, Some(json!({ "answers": answers }))).unwrap();
            // The delivered object prints verbatim, stamped source included.
            assert_eq!(rendered, answers.to_string());
        }
    }

    #[test]
    fn malformed_shapes_fall_through_to_compact_json() {
        let freeform = build("ask", &["ticket?".to_owned()]).unwrap();
        let single_select = {
            let args: Vec<String> = ["scope?", "--option", "all"]
                .iter()
                .map(ToString::to_string)
                .collect();
            build("ask", &args).unwrap()
        };
        let no_questions = form(&json!({ "block_s": 30 }));
        let questions_not_an_array = form(&json!({ "questions": "scope?" }));
        let cases = [
            // A null answer value.
            (&freeform, json!({ "q": null })),
            // A non-object answer value.
            (&single_select, json!({ "q": "all" })),
            // An empty selected array.
            (&single_select, json!({ "q": { "selected": [] } })),
            // A document with no questions at all.
            (&no_questions, json!({ "q": { "text": "OPS-441" } })),
            // A questions value that is not an array.
            (
                &questions_not_an_array,
                json!({ "q": { "text": "OPS-441" } }),
            ),
        ];
        for (call, answers) in cases {
            let rendered = render(call, Some(json!({ "answers": answers }))).unwrap();
            assert_eq!(rendered, answers.to_string());
        }
    }

    #[test]
    fn an_at_value_expands_from_a_file() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("input");
        std::fs::write(&file, "[3]").unwrap();
        for (op, args, field) in at_slots(&format!("@{}", file.display())) {
            let call = build(op, &args).unwrap();
            assert_eq!(call.args[field], expected_for(op), "{op}");
        }
    }

    #[test]
    fn an_at_dash_expands_from_stdin() {
        for (op, args, field) in at_slots("@-") {
            let call = build_call(op, &args, &mut "[3]".as_bytes()).unwrap();
            assert_eq!(call.args[field], expected_for(op), "{op}");
        }
    }

    #[test]
    fn a_file_named_with_a_leading_at_is_reachable() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("@name");
        std::fs::write(&file, "[3]").unwrap();
        for (op, args, field) in at_slots(&format!("@{}", file.display())) {
            let call = build(op, &args).unwrap();
            assert_eq!(call.args[field], expected_for(op), "{op}");
        }
    }

    #[test]
    fn a_missing_at_file_is_an_argument_error() {
        for (op, args, _) in at_slots("@missing-input") {
            let err = build(op, &args).unwrap_err();
            assert!(
                err.starts_with("cannot read \"missing-input\":"),
                "{op}: {err}"
            );
        }
    }

    #[test]
    fn an_at_dash_with_empty_stdin_is_an_argument_error() {
        for (op, args, _) in at_slots("@-") {
            let err = build_call(op, &args, &mut std::io::empty()).unwrap_err();
            assert_eq!(err, "empty input from @-", "{op}");
        }
    }

    #[test]
    fn expanded_content_passes_verbatim() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("input");
        std::fs::write(&file, "line one\nline two\n").unwrap();
        for (op, args, field) in at_slots(&format!("@{}", file.display())) {
            if op == "tool" {
                // The tool slot is parsed as JSON, not carried raw.
                continue;
            }
            let call = build(op, &args).unwrap();
            assert_eq!(call.args[field], json!("line one\nline two\n"), "{op}");
        }
    }

    #[test]
    fn tool_json_from_a_file_is_validated_after_expansion() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("bad.json");
        std::fs::write(&file, "{oops").unwrap();
        let args = vec![
            "lint".to_owned(),
            "--json".to_owned(),
            format!("@{}", file.display()),
        ];
        let err = build("tool", &args).unwrap_err();
        assert!(err.contains("not valid JSON"), "unexpected error: {err}");
    }

    #[test]
    fn wait_builds_multi_id_args() {
        let args: Vec<String> = ["a1", "q2", "--any", "--timeout", "30"]
            .iter()
            .map(ToString::to_string)
            .collect();
        let call = build("wait", &args).unwrap();
        assert_eq!(call.op, "wait");
        assert_eq!(
            call.args,
            json!({ "ids": ["a1", "q2"], "mode": "any", "timeout_s": 30 })
        );

        let args: Vec<String> = ["a1", "q2", "--all"]
            .iter()
            .map(ToString::to_string)
            .collect();
        let call = build("wait", &args).unwrap();
        assert_eq!(call.args, json!({ "ids": ["a1", "q2"], "mode": "all" }));
    }

    #[test]
    fn a_single_id_wait_sends_a_one_element_array() {
        let call = build("wait", &["a1".to_owned()]).unwrap();
        assert_eq!(call.args, json!({ "ids": ["a1"] }));

        // Either mode flag is legal with a single id.
        let call = build("wait", &["a1".to_owned(), "--any".to_owned()]).unwrap();
        assert_eq!(call.args, json!({ "ids": ["a1"], "mode": "any" }));
    }

    #[test]
    fn wait_any_and_all_are_mutually_exclusive() {
        let args: Vec<String> = ["a1", "--any", "--all"]
            .iter()
            .map(ToString::to_string)
            .collect();
        let err = build("wait", &args).unwrap_err();
        assert_eq!(err, "--any and --all are mutually exclusive");
    }

    #[test]
    fn wait_without_ids_is_a_usage_error() {
        let err = build("wait", &[]).unwrap_err();
        assert_eq!(err, "missing <id>");
    }

    /// The wire args a `ctx wait` on the given argv would send.
    fn wait_args(argv: &[&str]) -> Value {
        let argv: Vec<String> = argv.iter().map(ToString::to_string).collect();
        build("wait", &argv).unwrap().args
    }

    #[test]
    fn a_multi_id_wait_renders_its_data_as_compact_json() {
        let args = wait_args(&["a1", "a2"]);
        let all = json!({ "results": {
            "a1": { "notice": "Agent a1 completed: done" },
            "a2": { "expired": true },
        }});
        assert_eq!(render_wait(&args, &all).unwrap(), all.to_string());

        let any = json!({ "id": "a3", "notice": "Agent a3 completed: done" });
        assert_eq!(render_wait(&args, &any).unwrap(), any.to_string());
    }

    #[test]
    fn a_single_id_wait_prints_an_agent_notice_raw() {
        let args = wait_args(&["a3"]);
        let all = json!({ "results": { "a3": { "notice": "Agent a3 completed: done" } } });
        assert_eq!(
            render_wait(&args, &all).unwrap(),
            "Agent a3 completed: done"
        );

        let any = json!({ "id": "a3", "notice": "Agent a3 completed: done" });
        assert_eq!(
            render_wait(&args, &any).unwrap(),
            "Agent a3 completed: done"
        );
    }

    #[test]
    fn a_single_id_answered_question_prints_compact_json() {
        // A single freeform question included: the wait holds no form
        // spec, so the answers object never renders raw.
        let args = wait_args(&["q7"]);
        let answers = json!({ "q": { "text": "yes", "source": "operator" } });
        let data = json!({ "results": { "q7": { "answers": answers } } });
        assert_eq!(render_wait(&args, &data).unwrap(), answers.to_string());
    }

    #[test]
    fn a_single_id_question_expiry_is_a_failure() {
        let args = wait_args(&["q7"]);
        let data = json!({ "results": { "q7": { "expired": true } } });
        assert_eq!(
            render_wait(&args, &data).unwrap_err(),
            "question q7 expired with no answer; proceed on your own judgment"
        );
    }

    #[test]
    fn a_single_id_callback_result_follows_the_result_rule() {
        let args = wait_args(&["t1"]);
        let text = json!({ "results": { "t1": { "result": "plain text" } } });
        assert_eq!(render_wait(&args, &text).unwrap(), "plain text");

        let structured = json!({ "results": { "t1": { "result": { "a": 1 } } } });
        assert_eq!(render_wait(&args, &structured).unwrap(), "{\"a\":1}");
    }

    #[test]
    fn a_failed_callback_fails_one_id_but_rides_a_multi_payload() {
        let single = wait_args(&["t1"]);
        let data = json!({ "results": { "t1": { "error": "boom" } } });
        assert_eq!(render_wait(&single, &data).unwrap_err(), "boom");

        let multi = wait_args(&["t1", "a2"]);
        let data = json!({ "results": {
            "t1": { "error": "boom" },
            "a2": { "notice": "Agent a2 completed: done" },
        }});
        assert_eq!(render_wait(&multi, &data).unwrap(), data.to_string());
    }

    #[test]
    fn a_wait_detach_lists_the_pending_ids() {
        let response: Value =
            serde_json::from_str("{\"ok\":true,\"detached\":[\"a1\",\"a2\"]}").unwrap();
        let Outcome::Detached(ids) = classify(response) else {
            panic!("expected a detach notice");
        };
        assert_eq!(ids, ["a1", "a2"]);
        assert_eq!(
            detach_line(&ids),
            "detached: a1 a2 (poll with ctx wait a1 a2)"
        );

        let response: Value = serde_json::from_str("{\"ok\":true,\"detached\":[\"q7\"]}").unwrap();
        let Outcome::Detached(ids) = classify(response) else {
            panic!("expected a detach notice");
        };
        assert_eq!(detach_line(&ids), "detached: q7 (poll with ctx wait q7)");
    }

    #[test]
    fn an_expired_response_is_classified_unchanged() {
        let response: Value = serde_json::from_str("{\"expired\":\"q7\"}").unwrap();
        let Outcome::Expired(id) = classify(response) else {
            panic!("expected an expiry");
        };
        assert_eq!(id, "q7");
    }

    fn history_args(argv: &[&str]) -> Result<Call, String> {
        let argv: Vec<String> = argv.iter().map(ToString::to_string).collect();
        build("history", &argv)
    }

    #[test]
    fn history_sends_only_the_flags_given() {
        let call = history_args(&[]).unwrap();
        assert_eq!(call.op, "history");
        assert_eq!(call.args, json!({}));

        let call = history_args(&[
            "--agent",
            "a1",
            "--after",
            "12",
            "--through=40",
            "--tail",
            "--kind",
            "agent.text",
            "--kind",
            "tool.output",
            "--limit",
            "5",
            "--max-bytes",
            "2048",
        ])
        .unwrap();
        assert_eq!(
            call.args,
            json!({
                "agent": "a1",
                "after": 12,
                "through": 40,
                "tail": true,
                "kinds": ["agent.text", "tool.output"],
                "limit": 5,
                "max_bytes": 2048,
            })
        );

        let call = history_args(&["--prefix"]).unwrap();
        assert_eq!(call.args, json!({ "prefix": true }));
    }

    #[test]
    fn history_usage_errors_stay_in_the_shim() {
        for (argv, reason) in [
            (&["--after", "x"][..], "--after needs a whole number"),
            (&["--through", "-1"][..], "--through needs a whole number"),
            (&["--limit", "1.5"][..], "--limit needs a whole number"),
            (
                &["--max-bytes", "8k"][..],
                "--max-bytes needs a whole number",
            ),
            (&["--after", "1", "--after", "2"][..], "--after given twice"),
            (&["--tail", "--tail"][..], "--tail given twice"),
            (&["--prefix", "--prefix"][..], "--prefix given twice"),
            (&["a1"][..], "unexpected argument \"a1\""),
            (&["--since", "3"][..], "unknown flag \"--since\""),
        ] {
            assert_eq!(history_args(argv).unwrap_err(), reason, "{argv:?}");
        }
    }

    #[test]
    fn a_history_page_prints_its_lines_and_the_next_command_on_stderr() {
        let call = history_args(&["--kind", "agent.text", "--max-bytes", "1024"]).unwrap();
        let data = json!({
            "lines": [
                "{\"seq\":3,\"type\":\"agent.text\",\"data\":{}}",
                "{\"seq\":9,\"type\":\"agent.text\",\"data\":{}}",
            ],
            "next": { "after": 9, "through": 1450 },
        });
        let (stdout, stderr) = render_history(&call.args, &data);
        assert_eq!(
            stdout.unwrap(),
            "{\"seq\":3,\"type\":\"agent.text\",\"data\":{}}\n\
             {\"seq\":9,\"type\":\"agent.text\",\"data\":{}}"
        );
        assert_eq!(
            stderr.unwrap(),
            "more: ctx history --kind agent.text --max-bytes 1024 --after 9 --through 1450"
        );

        let call = history_args(&["--agent", "a1", "--tail", "--prefix", "--limit", "2"]).unwrap();
        let data = json!({ "lines": ["{}"], "next": { "after": 0, "through": 7 } });
        let (_, stderr) = render_history(&call.args, &data);
        assert_eq!(
            stderr.unwrap(),
            "more: ctx history --agent a1 --tail --limit 2 --prefix --after 0 --through 7"
        );
    }

    #[test]
    fn an_empty_or_final_history_page_prints_no_continuation() {
        let call = history_args(&[]).unwrap();
        assert_eq!(
            render_history(&call.args, &json!({ "lines": [] })),
            (None, None)
        );
        let (stdout, stderr) = render_history(&call.args, &json!({ "lines": ["{}"] }));
        assert_eq!(stdout.as_deref(), Some("{}"));
        assert_eq!(stderr, None);
    }
}
