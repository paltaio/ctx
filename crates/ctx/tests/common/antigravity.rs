//! The stream of `antigravity acp`, as lines for the fake engine and for
//! the parser alone.

use serde_json::{Value, json};

/// The engine's id of the conversation.
pub(crate) const SID: &str = "01a2ab20-0000-7000-8000-000000000001";

/// The id the drive gives its prompt.
pub(crate) const PROMPT_ID: u64 = 7;

/// The id it gives the first text for the running turn.
pub(crate) const STEER_ID: u64 = 8;

/// A captured exchange with the CLI from the first frame behind the prompt
/// on, as a `#transcript` file.
pub(crate) fn exchange(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/antigravity-acp/two-way")
        .join(format!("{name}.jsonl"))
}

fn result(id: u64, result: &Value) -> String {
    json!({"jsonrpc": "2.0", "id": id, "result": result}).to_string()
}

pub(crate) fn error(id: u64, code: i64, message: &str) -> String {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}}).to_string()
}

/// What `session/load` says about a conversation the CLI could not save
/// when it began, as on a full disk.
pub(crate) fn never_saved() -> String {
    format!(
        "Failed to load session {SID}: failed to ensure trajectory loaded: load trajectory {SID}: \
         open backend /ctx/profile/antigravity/.gemini/antigravity-cli/conversations/{SID}.db: \
         trajectory db is not initialized"
    )
}

pub(crate) fn initialized() -> String {
    result(1, &json!({"protocolVersion": 1}))
}

/// The answer to the request for a new conversation.
pub(crate) fn opened() -> String {
    result(2, &json!({"sessionId": SID}))
}

/// The answer to the request to resume it, which a new conversation gets
/// too when the turn has a prologue.
pub(crate) fn resumed() -> String {
    result(3, &json!({"sessionId": SID}))
}

pub(crate) fn configured() -> String {
    result(5, &json!({"configOptions": []}))
}

/// Everything up to the prompt of a new conversation with a prologue.
pub(crate) fn handshake() -> Vec<String> {
    vec![
        initialized(),
        "#await session/new 2".to_owned(),
        opened(),
        "#await session/resume 3".to_owned(),
        resumed(),
        "#await session/set_config_option 5".to_owned(),
        configured(),
        "#await session/prompt 7".to_owned(),
    ]
}

/// Everything up to the prompt of a stored conversation.
pub(crate) fn resume_handshake() -> Vec<String> {
    let mut lines = handshake();
    lines.drain(1..3);
    lines
}

pub(crate) fn update(update: &Value) -> String {
    json!({
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {"sessionId": SID, "update": update},
    })
    .to_string()
}

pub(crate) fn text(step: u32, text: &str) -> String {
    update(&json!({
        "sessionUpdate": "agent_message_chunk",
        "messageId": format!("step-{step}"),
        "content": {"type": "text", "text": text},
    }))
}

pub(crate) fn thought(step: u32, text: &str) -> String {
    update(&json!({
        "sessionUpdate": "agent_thought_chunk",
        "messageId": format!("step-{step}"),
        "content": {"type": "text", "text": text},
    }))
}

fn usage(input: u64, cached: u64, output: u64) -> Value {
    json!({"inputTokens": input, "cachedReadTokens": cached, "cachedWriteTokens": 0,
        "outputTokens": output, "thoughtTokens": 0, "totalTokens": input + cached + output})
}

/// The running token count of the prompt, which follows each model call.
pub(crate) fn count(input: u64, cached: u64, output: u64) -> String {
    let turn = usage(input, cached, output);
    update(&json!({
        "sessionUpdate": "usage_update",
        "used": input + cached + output,
        "size": 1_048_576,
        "_meta": {"antigravity": {"turnUsage": turn}},
    }))
}

/// A complete answer of 1000 input tokens, 400 of them cached, and 50
/// output tokens.
pub(crate) fn answer(step: u32, words: &str) -> [String; 2] {
    [text(step, words), count(600, 400, 50)]
}

/// The answer to the prompt, with the usage of [`answer`].
pub(crate) fn ended(stop: &str) -> String {
    let usage = usage(600, 400, 50);
    result(PROMPT_ID, &json!({"stopReason": stop, "usage": usage}))
}

/// The answer to the prompt without a usage.
pub(crate) fn ended_unmetered() -> String {
    ended_as(PROMPT_ID, "end_turn")
}

/// The answer to any prompt, without a usage.
pub(crate) fn ended_as(id: u64, stop: &str) -> String {
    result(id, &json!({"stopReason": stop}))
}

/// How the CLI refuses a prompt it cannot add to the running one.
pub(crate) fn refused(id: u64) -> String {
    let message = format!(
        "Can't add this prompt to session {SID}: the running prompt is being cancelled; wait for \
         it to finish, then send this prompt again"
    );
    error(id, -32603, &message)
}

/// The request for an answer to a form with these questions.
pub(crate) fn form(call: &str, questions: &Value) -> String {
    json!({
        "jsonrpc": "2.0",
        "id": "1",
        "method": "elicitation/create",
        "params": {
            "sessionId": SID,
            "toolCallId": call,
            "mode": "form",
            "message": "The agent has a question.",
            "requestedSchema": {"type": "object", "properties": questions},
        },
    })
    .to_string()
}

/// A question with a choice of one, asked by the tool call `call`.
pub(crate) fn asks(call: &str) -> [String; 2] {
    let input = json!({"questions": [{"question": "Proceed?", "options": ["Yes", "No"]}]});
    let question = json!({
        "q1": {"type": "string", "title": "Proceed?",
            "oneOf": [{"const": "1", "title": "Yes"}, {"const": "2", "title": "No"}]},
        "q1_other": {"type": "string", "title": "Other"},
    });
    [tool(call, "ask_question", &input), form(call, &question)]
}

/// The end of the tool call that asked.
pub(crate) fn asked(call: &str, status: &str) -> String {
    update(&json!({"sessionUpdate": "tool_call_update", "toolCallId": call, "status": status}))
}

pub(crate) fn tool(id: &str, name: &str, input: &Value) -> String {
    update(&json!({
        "sessionUpdate": "tool_call",
        "toolCallId": id,
        "name": name,
        "status": "in_progress",
        "title": name,
        "rawInput": input,
    }))
}

/// A command that waits `wait_ms` in the foreground.
pub(crate) fn command(id: &str, wait_ms: u64) -> String {
    tool(
        id,
        "run_command",
        &json!({"CommandLine": "sleep 300", "WaitMsBeforeAsync": wait_ms}),
    )
}

pub(crate) fn command_ended(id: &str, status: &str, exit_code: i64) -> String {
    update(&json!({
        "sessionUpdate": "tool_call_update",
        "toolCallId": id,
        "status": status,
        "rawOutput": {"output": "over", "exit_code": exit_code},
        "content": [{"type": "content", "content": {"type": "text", "text": "over"}}],
    }))
}

/// A subagent starts; its call ends at once.
pub(crate) fn subagent(id: &str) -> [String; 2] {
    [
        tool(
            id,
            "invoke_subagent",
            &json!({"Prompt": "look around", "Role": "Helper", "TypeName": "self"}),
        ),
        update(&json!({
            "sessionUpdate": "tool_call_update",
            "toolCallId": id,
            "status": "completed",
        })),
    ]
}

/// The text the CLI writes when a model call fails for good.
pub(crate) fn failure(step: u32, cause: &str) -> String {
    text(step, &format!("\n\u{26a0} {cause}\n"))
}

/// A turn on a new conversation that answers with `words`.
pub(crate) fn done(words: &str) -> String {
    finished(handshake(), words)
}

/// A turn on a stored conversation that answers with `words`.
pub(crate) fn resumed_done(words: &str) -> String {
    finished(resume_handshake(), words)
}

fn finished(mut lines: Vec<String>, words: &str) -> String {
    lines.extend(answer(1, words));
    lines.push(ended("end_turn"));
    lines.push("#drain".to_owned());
    lines.join("\n") + "\n"
}

/// The id of a subagent.
pub(crate) const CHILD: &str = "01a2ab20-0000-7000-8000-00000000000c";

/// Steps of a transcript as the lines of its file. The CLI numbers them one
/// by one, and the results of an answer's calls follow it in their order.
pub(crate) fn transcript(steps: &[Value]) -> Vec<String> {
    let numbered = (0..).zip(steps).map(|(n, step)| {
        let mut step = step.clone();
        step["step_index"] = json!(n);
        step.to_string()
    });
    numbered.collect()
}

/// The transcript of an answer that calls tools.
pub(crate) fn calls(calls: &[(&str, Value)]) -> Value {
    let calls = calls.iter();
    let calls: Vec<Value> = calls
        .map(|(name, args)| json!({"name": name, "args": args}))
        .collect();
    json!({"source": "MODEL", "type": "PLANNER_RESPONSE", "status": "DONE", "tool_calls": calls})
}

/// The transcript of an answer in words.
pub(crate) fn says(words: &str) -> Value {
    json!({"source": "MODEL", "type": "PLANNER_RESPONSE", "status": "DONE", "content": words})
}

/// The transcript of a tool's result.
pub(crate) fn returned(text: &str) -> Value {
    let times = "Created At: 2026-12-28T01:24:53Z\nCompleted At: 2026-12-28T01:24:53Z\n";
    json!({"source": "MODEL", "type": "GENERIC", "status": "DONE", "content": format!("{times}{text}")})
}

/// The transcript of a call that failed.
pub(crate) fn call_failed(error: &str) -> Value {
    let mut step = returned(&format!("Encountered error in step execution: {error}"));
    step["status"] = json!("ERROR");
    step["error"] = json!(error);
    step
}

/// The transcript of a message that wakes the model.
pub(crate) fn message(sender: &str, words: &str) -> Value {
    let content = format!(
        "<SYSTEM_MESSAGE>\n[Message] timestamp=2026-12-28T01:24:53Z sender={sender} \
         priority=MESSAGE_PRIORITY_HIGH content={words}\n</SYSTEM_MESSAGE>"
    );
    json!({"source": "SYSTEM", "type": "SYSTEM_MESSAGE", "status": "DONE", "content": content})
}

/// The transcript of a started subagent: the call and its result.
pub(crate) fn started(id: &str) -> [Value; 2] {
    let args = json!({"Prompt": "look around", "Role": "Helper", "TypeName": "self"});
    let created =
        format!("Created the following subagent:\n{{\n  \"conversationId\":  \"{id}\"\n}}");
    [calls(&[("invoke_subagent", args)]), returned(&created)]
}

/// The transcript of a subagent's end.
pub(crate) fn idle(id: &str, words: &str) -> Value {
    let told = "has gone idle. This was the subagent's most recent response:";
    message("system", &format!("Subagent {id} {told} {words}"))
}

/// The transcript of a kill and what came of it.
pub(crate) fn kill(ids: &[&str], result: Value) -> [Value; 2] {
    let args = json!({"Action": "kill", "ConversationIds": ids});
    [calls(&[("manage_subagents", args)]), result]
}

pub(crate) fn killed() -> Value {
    returned("Successfully killed 1 subagent(s) and their descendants.")
}

/// Where the CLI writes the transcript of a conversation, relative to the
/// engine's state.
pub(crate) fn transcript_path(id: &str) -> String {
    format!(".gemini/antigravity-cli/brain/{id}/.system_generated/logs/transcript_full.jsonl")
}
