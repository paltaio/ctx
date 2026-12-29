//! The `ctx loop` runbook-iteration driver, built entirely on the crate
//! API: one fresh session per iteration on a shared external workspace,
//! a driver-imposed result schema as the loop control channel, and a
//! bidirectional JSONL surface on the loop process's own stdio.
//!
//! A state dir has one owning ctx process at a time for session
//! lifecycle: running `ctx loop` against a state dir a live daemon or
//! `ctx stdio` child serves is unsupported.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use ctx::config::{Config, LoopSessionConfig, SessionDefaults};
use ctx::store::{Store, StoreError};
use ctx::wire::{Caps, ContextBudget, ContextBudgetPolicy, Event, Policies, SessionState};
use ctx::{Ctx, Session, SessionSpec};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::io::AsyncWriteExt;
use tokio::sync::mpsc;

/// Loop exit: the runbook completed, the target was reached, or the
/// operator stopped the loop.
const EXIT_COMPLETE: u8 = 0;
/// Loop exit: the orchestrator reported the work blocked on a human.
const EXIT_BLOCKED: u8 = 2;
/// Loop exit: the budget or iteration cap bound.
const EXIT_CAPPED: u8 = 3;
/// Loop exit: the workspace HEAD was unchanged across two consecutive
/// iteration ends.
const EXIT_STALLED: u8 = 4;

const DEFAULT_LEDGER: &str = "RUNBOOK.md";
const DEFAULT_ENGINE: &str = "claude";
const DEFAULT_WORKER_MODEL: &str = "opus";
const DEFAULT_ORCHESTRATOR_MODEL: &str = "fable";
const DEFAULT_PROFILE: &str = "default";

/// The `ctx loop` flags, as parsed; config fills what they leave unset.
#[derive(Debug, Default)]
pub(crate) struct LoopArgs {
    pub(crate) workspace: PathBuf,
    pub(crate) ledger: Option<String>,
    pub(crate) prompt_file: Option<PathBuf>,
    pub(crate) engine: Option<String>,
    pub(crate) model: Option<String>,
    pub(crate) orchestrator_model: Option<String>,
    pub(crate) profile: Option<String>,
    pub(crate) until: Option<String>,
    pub(crate) max_iterations: Option<u64>,
    pub(crate) max_budget_usd: Option<f64>,
    pub(crate) question_max_s: Option<u64>,
    pub(crate) state_dir: Option<PathBuf>,
    pub(crate) config: Option<PathBuf>,
    pub(crate) verbose: bool,
}

pub(crate) fn parse(args: &[String]) -> Result<LoopArgs, String> {
    let mut rest: Vec<String> = args.to_vec();
    let before = rest.len();
    rest.retain(|arg| arg != "-v");
    let verbose = rest.len() < before;
    let mut workspace = None;
    let mut ledger = None;
    let mut prompt_file = None;
    let mut engine = None;
    let mut model = None;
    let mut orchestrator_model = None;
    let mut profile = None;
    let mut until = None;
    let mut max_iterations = None;
    let mut max_budget_usd = None;
    let mut question_max_s = None;
    let mut state_dir = None;
    let mut config = None;
    crate::collect_flags(
        &rest,
        &mut [
            ("--workspace", &mut workspace),
            ("--ledger", &mut ledger),
            ("--prompt-file", &mut prompt_file),
            ("--engine", &mut engine),
            ("--model", &mut model),
            ("--orchestrator-model", &mut orchestrator_model),
            ("--profile", &mut profile),
            ("--until", &mut until),
            ("--max-iterations", &mut max_iterations),
            ("--max-budget-usd", &mut max_budget_usd),
            ("--question-max-s", &mut question_max_s),
            ("--state-dir", &mut state_dir),
            ("--config", &mut config),
        ],
    )?;
    let max_iterations = max_iterations
        .map(|v| {
            v.parse::<u64>()
                .map_err(|_| format!("bad --max-iterations {v:?}"))
        })
        .transpose()?;
    let question_max_s = question_max_s
        .map(|v| {
            v.parse::<u64>()
                .map_err(|_| format!("bad --question-max-s {v:?}"))
        })
        .transpose()?;
    let max_budget_usd = max_budget_usd
        .map(|v| {
            v.parse::<f64>()
                .map_err(|_| format!("bad --max-budget-usd {v:?}"))
        })
        .transpose()?;
    Ok(LoopArgs {
        workspace: PathBuf::from(workspace.ok_or("loop needs --workspace")?),
        ledger,
        prompt_file: prompt_file.map(PathBuf::from),
        engine,
        model,
        orchestrator_model,
        profile,
        until,
        max_iterations,
        max_budget_usd,
        question_max_s,
        state_dir: state_dir.map(PathBuf::from),
        config: config.map(PathBuf::from),
        verbose,
    })
}

/// The fully resolved loop: flags merged over `[loop]` config, the
/// assembled orchestration prompt, and the per-iteration session knobs.
#[derive(Debug)]
pub(crate) struct Plan {
    pub(crate) workspace: PathBuf,
    pub(crate) prompt: String,
    pub(crate) engine: String,
    pub(crate) orchestrator_model: String,
    pub(crate) profile: String,
    /// Whether a target is armed; only then does `target_reached` stop
    /// the loop.
    pub(crate) until: bool,
    pub(crate) schema: Value,
    pub(crate) caps: Caps,
    pub(crate) policies: Policies,
    pub(crate) max_iterations: Option<u64>,
    pub(crate) max_budget_usd: Option<f64>,
    /// Bounds the synchronous wait on a pending operator question,
    /// counted from the ask; absent means the wait never times out.
    pub(crate) question_max_s: Option<Duration>,
    pub(crate) verbose: bool,
}

/// Resolves the plan and runs the preflight checks: the workspace must
/// be a git repository and the ledger file must exist (an existence
/// check only; the driver never parses it).
pub(crate) async fn resolve(args: &LoopArgs, config: &Config) -> Result<Plan, String> {
    let cfg = &config.r#loop;
    let workspace = tokio::fs::canonicalize(&args.workspace)
        .await
        .map_err(|e| format!("workspace {}: {e}", args.workspace.display()))?;
    if git(&workspace, &["rev-parse", "--git-dir"]).await.is_none() {
        return Err(format!(
            "workspace {} is not a git repository",
            workspace.display()
        ));
    }
    let ledger = args
        .ledger
        .clone()
        .or_else(|| cfg.ledger.clone())
        .unwrap_or_else(|| DEFAULT_LEDGER.to_owned());
    let ledger_path = workspace.join(&ledger);
    if tokio::fs::metadata(&ledger_path).await.is_err() {
        return Err(format!("ledger {} does not exist", ledger_path.display()));
    }
    let engine = args
        .engine
        .clone()
        .or_else(|| cfg.engine.clone())
        .unwrap_or_else(|| DEFAULT_ENGINE.to_owned());
    let worker_model = args
        .model
        .clone()
        .or_else(|| cfg.worker_model.clone())
        .unwrap_or_else(|| DEFAULT_WORKER_MODEL.to_owned());
    let orchestrator_model = args
        .orchestrator_model
        .clone()
        .or_else(|| cfg.orchestrator_model.clone())
        .unwrap_or_else(|| DEFAULT_ORCHESTRATOR_MODEL.to_owned());
    let profile = args
        .profile
        .clone()
        .or_else(|| cfg.profile.clone())
        .unwrap_or_else(|| DEFAULT_PROFILE.to_owned());
    let until = args.until.clone().or_else(|| cfg.until.clone());
    let mut prompt = match args.prompt_file.clone().or_else(|| cfg.prompt_file.clone()) {
        Some(file) => tokio::fs::read_to_string(&file)
            .await
            .map_err(|e| format!("prompt file {}: {e}", file.display()))?,
        None => built_in_prompt(&ledger, &engine, &worker_model),
    };
    if let Some(target) = &until {
        prompt.push_str(&until_appendix(target));
    }
    let (caps, policies) = session_knobs(&config.defaults, &cfg.session);
    Ok(Plan {
        workspace,
        prompt,
        engine,
        orchestrator_model,
        profile,
        until: until.is_some(),
        schema: result_schema(until.is_some()),
        caps,
        policies,
        max_iterations: args.max_iterations.or(cfg.max_iterations),
        max_budget_usd: args.max_budget_usd.or(cfg.max_budget_usd),
        question_max_s: args
            .question_max_s
            .or(cfg.question_max_s)
            .map(Duration::from_secs),
        verbose: args.verbose,
    })
}

/// The built-in orchestration prompt: read the ledger, pick one task,
/// drive it through spawned workers and reviewers, verify, commit,
/// update the ledger, and submit the typed result.
fn built_in_prompt(ledger: &str, engine: &str, worker_model: &str) -> String {
    format!(
        "You are the orchestrator of one runbook iteration in the shared workspace at \
/workspace. The task ledger is {ledger} at the workspace root. Read it first and establish \
what is already done; git history is the ground truth for progress.\n\
\n\
Do exactly one ledger task this iteration:\n\
1. Pick the single next unfinished task from the ledger.\n\
2. Never write or edit files yourself. Drive all file work through spawned agents:\n\
   - `ctx spawn --engine {engine} --model {worker_model} --prompt \"...\"` starts a worker; \
workers implement.\n\
   - Spawn a reviewer on the same engine and model to review the worker's changes.\n\
   - Send review findings back to the original worker with `ctx send <agent> \"...\"`; a \
completed worker revives on the send and fixes its own work with its context intact. Repeat \
until the review is clean.\n\
3. Verify the work: run the project's tests or gates through a worker and confirm they \
pass.\n\
4. Have a worker commit the work and update the ledger to record the task's new state.\n\
5. Finish by piping your typed result through `ctx result`, for example:\n\
   echo '{{\"task\":\"<task>\",\"status\":\"done\",\"runbook_complete\":false,\
\"handoff\":\"\"}}' | ctx result\n\
   - status is done when the task landed with gates green, partial when you committed safe \
progress and must hand off, blocked when only a human can unblock the work.\n\
   - runbook_complete is true only when every task in the ledger is finished.\n\
   - handoff carries what the next iteration needs to continue; keep it short and \
concrete.\n\
\n\
Decide obvious choices yourself. Use `ctx ask` only for genuinely human-owned decisions \
(breaking changes, access or credentials, irreversible actions): rare, with crisp options \
answerable from a phone.\n"
    )
}

/// The `--until` appendix; the driver never interprets the target text.
fn until_appendix(target: &str) -> String {
    format!(
        "\nTarget: {target}\n\
Work only on tasks on the path to this target. After each task, judge whether the target \
is satisfied and report it in the result's target_reached field. If the target is already \
satisfied when you start, submit your result immediately with target_reached true and do \
no work.\n"
    )
}

/// The driver-imposed result schema; the typed result is the loop
/// control channel.
fn result_schema(until: bool) -> Value {
    let mut properties = json!({
        "task": {"type": "string"},
        "status": {"enum": ["done", "partial", "blocked"]},
        "runbook_complete": {"type": "boolean"},
        "handoff": {"type": "string"},
    });
    let mut required = vec!["task", "status", "runbook_complete", "handoff"];
    if until {
        properties["target_reached"] = json!({"type": "boolean"});
        required.push("target_reached");
    }
    json!({"type": "object", "properties": properties, "required": required})
}

/// The per-iteration session knobs: `[defaults]` with each set
/// `[loop.session]` field replacing its counterpart.
fn session_knobs(defaults: &SessionDefaults, over: &LoopSessionConfig) -> (Caps, Policies) {
    let mut caps = defaults.caps.clone();
    if let Some(v) = over.max_depth {
        caps.max_depth = v;
    }
    if let Some(v) = over.max_live_agents {
        caps.max_live_agents = v;
    }
    if let Some(v) = over.max_total_spawns {
        caps.max_total_spawns = v;
    }
    if let Some(v) = over.max_result_retries {
        caps.max_result_retries = v;
    }
    caps.max_turns_per_agent = over.max_turns_per_agent.or(caps.max_turns_per_agent);
    caps.max_budget_usd = over.max_budget_usd.or(caps.max_budget_usd);
    let mut policies = defaults.policies.clone();
    policies.question = over.question.clone().or(policies.question);
    policies.approval = over.approval.clone().or(policies.approval);
    policies.rate_limit = over.rate_limit.clone().or(policies.rate_limit);
    policies.engine_death = over.engine_death.clone().or(policies.engine_death);
    policies.context_budget = Some(
        over.context_budget
            .clone()
            .or(policies.context_budget)
            .unwrap_or_else(|| ContextBudgetPolicy::On(ContextBudget::default())),
    );
    if let Some(v) = over.carry_budget {
        policies.carry_budget = v;
    }
    if let Some(v) = over.turn_max_s {
        policies.turn_max_s = v;
    }
    if let Some(v) = over.rate_limit_wait_max_s {
        policies.rate_limit_wait_max_s = v;
    }
    if let Some(v) = over.tool_timeout_s {
        policies.tool_timeout_s = v;
    }
    if let Some(v) = over.callback_grace_s {
        policies.callback_grace_s = v;
    }
    (caps, policies)
}

/// Runs the loop end to end: resolves the plan, assembles the core, and
/// bridges the driver to the process's real stdio.
///
/// # Errors
///
/// Returns an error for a bad config, a failed preflight, a core that
/// cannot be assembled, or a failed `session.create` - all driver
/// errors, exiting 1.
pub(crate) async fn run(args: LoopArgs) -> Result<u8, Box<dyn std::error::Error>> {
    let config = crate::load_config(args.state_dir.clone(), args.config.clone())?;
    let plan = resolve(&args, &config).await?;
    let ctx = Ctx::builder().config(config).build().await?;
    let (out_tx, mut out_rx) = mpsc::unbounded_channel::<String>();
    let printer = tokio::spawn(async move {
        let mut stdout = tokio::io::stdout();
        while let Some(line) = out_rx.recv().await {
            let _ = stdout.write_all(line.as_bytes()).await;
            let _ = stdout.write_all(b"\n").await;
            let _ = stdout.flush().await;
        }
    });
    let (in_tx, mut in_rx) = mpsc::unbounded_channel::<String>();
    // stdin rides a plain thread: a tokio stdin read would park a
    // blocking-pool task the runtime's shutdown waits on, hanging the
    // exit whenever the calling program keeps the pipe open.
    std::thread::spawn(move || {
        use std::io::BufRead as _;

        for line in std::io::stdin().lock().lines() {
            let Ok(line) = line else { break };
            if in_tx.send(line).is_err() {
                break;
            }
        }
    });
    let code = drive(&ctx, &plan, &mut in_rx, &out_tx).await;
    drop(out_tx);
    let _ = printer.await;
    Ok(code.map_err(std::io::Error::other)?)
}

/// One iteration's parsed typed result.
#[derive(Debug, Deserialize)]
struct LoopResult {
    status: Status,
    runbook_complete: bool,
    handoff: String,
    target_reached: Option<bool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Status {
    Done,
    Partial,
    Blocked,
}

/// How one iteration's session ended.
struct IterationEnd {
    state: &'static str,
    /// The raw structured result, kept for the iteration.finished line.
    raw: Option<Value>,
    /// The parsed result; `None` is a failed iteration.
    result: Option<LoopResult>,
    /// An operator `stop` arrived mid-iteration.
    stopped: bool,
    /// A pending operator question outlived `question_max_s`; the run
    /// ends blocked.
    blocked: bool,
}

fn emit(out: &mpsc::UnboundedSender<String>, value: &Value) {
    let _ = out.send(value.to_string());
}

fn warn(out: &mpsc::UnboundedSender<String>, message: &str) {
    emit(
        out,
        &json!({"event": "log", "level": "warn", "message": message}),
    );
}

fn finished(out: &mpsc::UnboundedSender<String>, cause: &str, iterations: u64) {
    emit(
        out,
        &json!({"event": "loop.finished", "cause": cause, "iterations": iterations}),
    );
}

/// Drives the loop over an assembled core: a fresh session per
/// iteration, the typed result deciding continuation, and the stall
/// guard and caps bounding repetition. Returns the loop's exit code.
pub(crate) async fn drive(
    ctx: &Ctx,
    plan: &Plan,
    input: &mut mpsc::UnboundedReceiver<String>,
    out: &mpsc::UnboundedSender<String>,
) -> Result<u8, String> {
    let mut spent = 0.0f64;
    let mut iteration: u64 = 0;
    let mut handoff: Option<String> = None;
    // The workspace HEAD at the previous iteration's end; `None` until
    // one iteration has ended.
    let mut prev_head: Option<Option<String>> = None;
    loop {
        // Operator commands between iterations: only stop applies, and
        // anything else is dropped audibly.
        while let Ok(line) = input.try_recv() {
            match parse_command(&line) {
                Some(Command::Stop) => {
                    finished(out, "operator_stop", iteration);
                    return Ok(EXIT_COMPLETE);
                }
                Some(_) => warn(out, &format!("no active session; command dropped: {line}")),
                None => warn(out, &format!("unparseable stdin command: {line}")),
            }
        }
        if let Some(max) = plan.max_iterations
            && iteration >= max
        {
            finished(out, "iteration_cap", iteration);
            return Ok(EXIT_CAPPED);
        }
        if let Some(budget) = plan.max_budget_usd
            && spent >= budget
        {
            finished(out, "budget_cap", iteration);
            return Ok(EXIT_CAPPED);
        }
        iteration += 1;
        let sess = ctx
            .create_session(session_spec(plan, handoff.as_deref()))
            .await
            .map_err(|e| format!("session.create failed: {e}"))?;
        emit(
            out,
            &json!({"event": "iteration.started", "iteration": iteration, "session": sess.id()}),
        );
        let mut seen = 0.0;
        let end = run_iteration(&sess, plan, input, out, &mut seen).await;
        // The iteration's sandbox never outlives it.
        if let Err(e) = sess.kill().await {
            warn(out, &format!("session {} kill failed: {e}", sess.id()));
        }
        spent += match logged_cost(ctx.store(), sess.id().to_owned()).await {
            Ok(cost) => cost,
            Err(e) => {
                let id = sess.id();
                warn(
                    out,
                    &format!("the cost of session {id} cannot be read, {seen} USD counted: {e}"),
                );
                seen
            }
        };
        let end = end?;
        if end.stopped {
            finished(out, "operator_stop", iteration);
            return Ok(EXIT_COMPLETE);
        }
        if end.blocked {
            finished(out, "question_timeout", iteration);
            return Ok(EXIT_BLOCKED);
        }
        emit(
            out,
            &json!({
                "event": "iteration.finished",
                "iteration": iteration,
                "session": sess.id(),
                "state": end.state,
                "result": end.raw.unwrap_or(Value::Null),
            }),
        );
        if let Some(result) = &end.result {
            // A stray target_reached in a result is inert unless the
            // target was armed: without --until the schema does not
            // carry the field, but extra fields still validate.
            if plan.until && result.target_reached == Some(true) {
                finished(out, "target_reached", iteration);
                return Ok(EXIT_COMPLETE);
            }
            if result.runbook_complete {
                finished(out, "runbook_complete", iteration);
                return Ok(EXIT_COMPLETE);
            }
            if result.status == Status::Blocked {
                finished(out, "blocked", iteration);
                return Ok(EXIT_BLOCKED);
            }
            handoff = (!result.handoff.is_empty()).then(|| result.handoff.clone());
        }
        let head = git_head(&plan.workspace).await;
        if let Some(prev) = &prev_head
            && *prev == head
        {
            finished(out, "stall", iteration);
            return Ok(EXIT_STALLED);
        }
        prev_head = Some(head);
    }
}

/// The cost of every agent of a session, read once its turns have ended.
/// The kill logs what the running ones had spent, past the event the
/// iteration ended at.
async fn logged_cost(store: Arc<dyn Store>, sid: String) -> Result<f64, String> {
    let read = move || {
        let mut cost = 0.0;
        store.scan_events(&sid, &mut |frame| {
            if let Ok(Event::Usage(usage)) = Event::decode(&frame.r#type, &frame.data) {
                cost += usage.cost_usd.unwrap_or(0.0);
            }
            true
        })?;
        Ok::<_, StoreError>(cost)
    };
    match tokio::task::spawn_blocking(read).await {
        Ok(cost) => cost.map_err(|e| e.to_string()),
        Err(e) => Err(e.to_string()),
    }
}

/// One iteration's session spec: the orchestration prompt (plus the
/// previous iteration's handoff), the shared workspace, and the typed
/// result schema.
fn session_spec(plan: &Plan, handoff: Option<&str>) -> SessionSpec {
    use std::fmt::Write as _;

    let mut prompt = plan.prompt.clone();
    if let Some(handoff) = handoff {
        let _ = write!(
            prompt,
            "\nHandoff from the previous iteration:\n{handoff}\n"
        );
    }
    SessionSpec {
        engine: plan.engine.clone(),
        model: Some(plan.orchestrator_model.clone()),
        effort: None,
        prompt,
        profiles: BTreeMap::from([(plan.engine.clone(), plan.profile.clone())]),
        env: BTreeMap::new(),
        workspace: Some(plan.workspace.to_string_lossy().into_owned()),
        caps: Some(plan.caps.clone()),
        policies: Some(plan.policies.clone()),
        agents: None,
        deltas: None,
        result_schema: Some(plan.schema.clone()),
        egress_extra: None,
        egress: None,
        system_prompt_extra: None,
        context: None,
        kit: None,
    }
}

/// The absolute instant at which the earliest still-pending question
/// lapses, or `None` when no timeout is armed - the knob is unset or no
/// question is pending. The earliest ask drives the deadline.
fn question_deadline(
    question_max: Option<Duration>,
    pending: &HashMap<String, tokio::time::Instant>,
) -> Option<tokio::time::Instant> {
    let max = question_max?;
    pending.values().min().map(|earliest| *earliest + max)
}

/// The blocked-run end for a question that outlived `question_max_s`.
fn question_timeout_end() -> IterationEnd {
    IterationEnd {
        state: "blocked",
        raw: None,
        result: None,
        stopped: false,
        blocked: true,
    }
}

/// Consumes one session's events until it completes or fails, relaying
/// the stdio surface and applying operator commands as they arrive. `seen`
/// adds up the cost on the way, which counts only when the log cannot be
/// read afterwards.
async fn run_iteration(
    sess: &Session,
    plan: &Plan,
    input: &mut mpsc::UnboundedReceiver<String>,
    out: &mpsc::UnboundedSender<String>,
    seen: &mut f64,
) -> Result<IterationEnd, String> {
    let mut events = sess.events();
    let mut raw: Option<Value> = None;
    let mut result: Option<LoopResult> = None;
    let mut stdin_open = true;
    // Operator questions still awaiting an answer, keyed to the instant
    // the loop observed the ask; the earliest arms the `question_max_s`
    // deadline. Absent knob or empty map leaves the deadline arm inert.
    // An async question holds no agent, so it never arms the deadline.
    let mut pending: HashMap<String, tokio::time::Instant> = HashMap::new();
    // Every question this iteration asked: stdin answers resolve these
    // only, so an answer to an earlier iteration's question never
    // revives that session beside this one.
    let mut asked: HashSet<String> = HashSet::new();
    loop {
        // With no armed deadline this yields `Ready(None)`, which the
        // `Some(())` arm pattern rejects, so the arm stays disabled and
        // the loop waits on events and stdin alone.
        let lapse = futures_util::future::OptionFuture::from(
            question_deadline(plan.question_max_s, &pending).map(tokio::time::sleep_until),
        );
        let event = if stdin_open {
            tokio::select! {
                event = events.next() => event,
                Some(()) = lapse => return Ok(question_timeout_end()),
                line = input.recv() => {
                    let Some(line) = line else {
                        stdin_open = false;
                        continue;
                    };
                    match apply_command(sess, &line, &asked, out).await {
                        Applied::Stop => {
                            return Ok(IterationEnd {
                                state: "killed",
                                raw: None,
                                result: None,
                                stopped: true,
                                blocked: false,
                            });
                        }
                        Applied::Answered(question_id) => {
                            pending.remove(&question_id);
                        }
                        Applied::Other => {}
                    }
                    continue;
                }
            }
        } else {
            tokio::select! {
                event = events.next() => event,
                Some(()) = lapse => return Ok(question_timeout_end()),
            }
        };
        let Some(event) = event else {
            return Err("the session's event log became unreadable".to_owned());
        };
        relay(plan, out, &event);
        match event {
            Event::QuestionAsked(q) => {
                if !q.r#async {
                    pending.insert(q.question_id.clone(), tokio::time::Instant::now());
                }
                asked.insert(q.question_id);
            }
            Event::QuestionExpired(q) => {
                pending.remove(&q.question_id);
            }
            Event::Usage(usage) => *seen += usage.cost_usd.unwrap_or(0.0),
            Event::SessionResult(r) => {
                // Latest wins, matching session.result semantics. A
                // payload the loop schema validated but the driver
                // cannot parse is schema drift: audible, and the
                // iteration counts as result-less.
                result = r.structured.clone().and_then(|value| {
                    match serde_json::from_value::<LoopResult>(value) {
                        Ok(parsed) => Some(parsed),
                        Err(e) => {
                            warn(out, &format!("unusable result; failed iteration: {e}"));
                            None
                        }
                    }
                });
                raw = r.structured;
            }
            Event::SessionState(s) => match s.state {
                SessionState::Completed => {
                    return Ok(IterationEnd {
                        state: "completed",
                        raw,
                        result,
                        stopped: false,
                        blocked: false,
                    });
                }
                SessionState::Failed => {
                    // An iteration ending without a valid result failed;
                    // a result without a completion is no different.
                    return Ok(IterationEnd {
                        state: "failed",
                        raw: None,
                        result: None,
                        stopped: false,
                        blocked: false,
                    });
                }
                _ => {}
            },
            _ => {}
        }
    }
}

/// The operator commands the loop's stdin accepts.
#[derive(Debug, PartialEq, Eq)]
enum Command {
    Answer { question_id: String, answers: Value },
    Send { text: String },
    Stop,
}

fn parse_command(line: &str) -> Option<Command> {
    let value: Value = serde_json::from_str(line).ok()?;
    match value.get("op")?.as_str()? {
        "answer" => Some(Command::Answer {
            question_id: value.get("question_id")?.as_str()?.to_owned(),
            answers: value
                .get("answers")
                .or_else(|| value.get("answer").filter(|v| v.is_string()))?
                .clone(),
        }),
        "send" => Some(Command::Send {
            text: value.get("text")?.as_str()?.to_owned(),
        }),
        "stop" => Some(Command::Stop),
        _ => None,
    }
}

/// The outcome of applying one stdin command against the active session.
enum Applied {
    /// An operator `stop`: the iteration halts and the session is killed.
    Stop,
    /// A successful `answer` for the given question id, which the caller
    /// drops from its pending-question tracking so its lapse deadline
    /// stands down. A failed answer leaves the question pending, so the
    /// deadline keeps counting.
    Answered(String),
    /// Anything else (a `send`, or an unparseable line).
    Other,
}

/// Applies one stdin command against the active session; an answer
/// resolves only a question in `asked`.
async fn apply_command(
    sess: &Session,
    line: &str,
    asked: &HashSet<String>,
    out: &mpsc::UnboundedSender<String>,
) -> Applied {
    match parse_command(line) {
        Some(Command::Answer { question_id, .. }) if !asked.contains(&question_id) => {
            warn(
                out,
                &format!("answer {question_id} refused: not asked in this iteration"),
            );
            Applied::Other
        }
        Some(Command::Answer {
            question_id,
            answers,
        }) => match sess.answer(&question_id, answers).await {
            Ok(()) => Applied::Answered(question_id),
            Err(e) => {
                warn(out, &format!("answer {question_id} failed: {e}"));
                Applied::Other
            }
        },
        Some(Command::Send { text }) => {
            if let Err(e) = sess.send(&text).await {
                warn(out, &format!("send failed: {e}"));
            }
            Applied::Other
        }
        Some(Command::Stop) => Applied::Stop,
        None => {
            warn(out, &format!("unparseable stdin command: {line}"));
            Applied::Other
        }
    }
}

/// Relays one session event onto the loop's stdout surface: questions,
/// notifications, and state transitions always; every event verbatim
/// under `-v`.
fn relay(plan: &Plan, out: &mpsc::UnboundedSender<String>, event: &Event) {
    match event {
        Event::QuestionAsked(q) => {
            let mut line = json!({
                "event": "question.asked",
                "question_id": q.question_id,
                "agent_id": q.agent_id,
                "questions": q.questions,
            });
            if q.r#async {
                line["async"] = json!(true);
            }
            emit(out, &line);
        }
        Event::QuestionExpired(q) => emit(
            out,
            &json!({
                "event": "question.expired",
                "question_id": q.question_id,
                "agent_id": q.agent_id,
            }),
        ),
        Event::Notify(n) => {
            let mut line = json!({"event": "notify", "level": n.level, "message": n.message});
            if let Some(id) = &n.id {
                line["id"] = json!(id);
            }
            emit(out, &line);
        }
        Event::SessionState(s) => emit(
            out,
            &json!({"event": "session.state", "state": s.state, "reason": s.reason}),
        ),
        other if plan.verbose => {
            if let Ok(data) = other.to_data() {
                emit(out, &json!({"event": other.wire_type(), "data": data}));
            }
        }
        _ => {}
    }
}

/// Runs git in the workspace, returning trimmed stdout on success.
async fn git(workspace: &Path, args: &[&str]) -> Option<String> {
    let output = tokio::process::Command::new("git")
        .arg("-C")
        .arg(workspace)
        .args(args)
        .output()
        .await
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

/// The workspace repository's HEAD commit, when one exists.
async fn git_head(workspace: &Path) -> Option<String> {
    git(workspace, &["rev-parse", "HEAD"]).await
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests unwrap on failure")]
mod tests {
    use std::time::Duration;

    use ctx::engine::Engine;
    use ctx::sandbox::SandboxDriver;
    use ctx::store::FsStore;
    use ctx::wire::{EngineDeathPolicy, QuestionPolicy};
    use tokio::task::JoinHandle;

    use super::*;

    use crate::common_driver::FakeDriver;
    use crate::common_fake::{
        EXIT_OK, FaultStore, ScriptEngine, final_line, lines, long_turn, occupancy_line,
        sleep_line, spawn_spec, text_line, usage_line,
    };
    use crate::common_helper::{call, request};

    fn args(pairs: &[&str]) -> Vec<String> {
        pairs.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn loop_flags_parse_and_bad_values_error() {
        let parsed = parse(&args(&[
            "--workspace",
            "/w",
            "--model",
            "haiku",
            "--orchestrator-model",
            "haiku",
            "--until",
            "T3 done",
            "--max-iterations",
            "4",
            "--max-budget-usd",
            "2.5",
            "--question-max-s",
            "900",
            "-v",
        ]))
        .unwrap();
        assert_eq!(parsed.workspace, PathBuf::from("/w"));
        assert_eq!(parsed.model.as_deref(), Some("haiku"));
        assert_eq!(parsed.orchestrator_model.as_deref(), Some("haiku"));
        assert_eq!(parsed.until.as_deref(), Some("T3 done"));
        assert_eq!(parsed.max_iterations, Some(4));
        assert_eq!(parsed.max_budget_usd, Some(2.5));
        assert_eq!(parsed.question_max_s, Some(900));
        assert!(parsed.verbose);

        // Absent by default: the wait never times out.
        assert_eq!(
            parse(&args(&["--workspace", "/w"])).unwrap().question_max_s,
            None
        );

        assert!(parse(&args(&[])).unwrap_err().contains("--workspace"));
        assert!(
            parse(&args(&["--workspace", "/w", "--max-iterations", "soon"]))
                .unwrap_err()
                .contains("--max-iterations")
        );
        assert!(
            parse(&args(&["--workspace", "/w", "--question-max-s", "later"]))
                .unwrap_err()
                .contains("--question-max-s")
        );
        assert!(
            parse(&args(&["--workspace", "/w", "--frobnicate", "x"]))
                .unwrap_err()
                .contains("unknown argument")
        );
    }

    #[test]
    fn the_built_in_prompt_carries_the_orchestration_contract() {
        let prompt = built_in_prompt("RUNBOOK.md", "claude", "opus");
        for needle in [
            "RUNBOOK.md",
            "exactly one ledger task",
            "Never write or edit files yourself",
            "--engine claude --model opus",
            "reviewer",
            "ctx send <agent>",
            "revives on the send",
            "update the ledger",
            "ctx result",
            "runbook_complete",
            "ctx ask",
            "human-owned decisions",
        ] {
            assert!(prompt.contains(needle), "missing {needle:?}:\n{prompt}");
        }
    }

    #[test]
    fn the_result_schema_gains_target_reached_only_with_until() {
        let plain = result_schema(false);
        assert!(plain["properties"].get("target_reached").is_none());
        assert!(
            !plain["required"]
                .as_array()
                .unwrap()
                .iter()
                .any(|v| v == "target_reached")
        );
        let with = result_schema(true);
        assert_eq!(with["properties"]["target_reached"]["type"], "boolean");
        assert!(
            with["required"]
                .as_array()
                .unwrap()
                .iter()
                .any(|v| v == "target_reached")
        );
    }

    #[test]
    fn loop_context_budget_defaults_on() {
        let (_, policies) =
            session_knobs(&SessionDefaults::default(), &LoopSessionConfig::default());
        assert_eq!(
            policies.context_budget,
            Some(ContextBudgetPolicy::On(ContextBudget::default()))
        );
    }

    #[test]
    fn loop_context_budget_preserves_explicit_off() {
        let mut defaults = SessionDefaults::default();
        defaults.policies.context_budget = Some(ContextBudgetPolicy::Off);
        let (_, inherited) = session_knobs(&defaults, &LoopSessionConfig::default());
        assert_eq!(inherited.context_budget, Some(ContextBudgetPolicy::Off));

        defaults.policies.context_budget = Some(ContextBudgetPolicy::On(ContextBudget::default()));
        let over = LoopSessionConfig {
            context_budget: Some(ContextBudgetPolicy::Off),
            ..LoopSessionConfig::default()
        };
        let (_, overridden) = session_knobs(&defaults, &over);
        assert_eq!(overridden.context_budget, Some(ContextBudgetPolicy::Off));
    }

    #[tokio::test]
    async fn loop_iterations_store_and_apply_the_resolved_context_budget() {
        let workspace = git_workspace().await;
        let args = LoopArgs {
            workspace: workspace.path().to_owned(),
            engine: Some("fake".to_owned()),
            orchestrator_model: Some("fake-1".to_owned()),
            max_iterations: Some(1),
            ..LoopArgs::default()
        };
        for (source, expected) in [
            ("", ContextBudgetPolicy::On(ContextBudget::default())),
            (
                "[defaults]\ncontext_budget = \"off\"",
                ContextBudgetPolicy::Off,
            ),
            (
                "[defaults]\ncontext_budget = {}\n[loop.session]\ncontext_budget = \"off\"",
                ContextBudgetPolicy::Off,
            ),
        ] {
            let config: Config = toml::from_str(source).unwrap();
            let plan = resolve(&args, &config).await.unwrap();
            let script = lines(&[occupancy_line(300), slow_turn()]);
            let engine = ScriptEngine::windowed(1000, false, &[script]);
            let state = tokio::task::spawn_blocking(tempfile::tempdir)
                .await
                .unwrap()
                .unwrap();
            let mut lp = start_over(state, None, plan, engine).await;
            let started = next_event(&mut lp.output, "iteration.started").await;
            let sid = started["session"].as_str().unwrap().to_owned();
            submit(&lp.ctx, &sid, done(true)).await;
            assert_eq!(lp.handle.await.unwrap().unwrap(), EXIT_COMPLETE);

            let store = lp.ctx.store();
            tokio::task::spawn_blocking(move || {
                let meta = store.read_meta(&sid).unwrap();
                let budget = meta.config.policies.unwrap().context_budget;
                let events = store.events_after(&sid, 0).unwrap();
                let usage = events.iter().any(|frame| frame.r#type == "context.usage");
                assert_eq!(
                    usage,
                    matches!(expected, ContextBudgetPolicy::On(_)),
                    "{source}"
                );
                assert_eq!(budget, Some(expected), "{source}");
            })
            .await
            .unwrap();
        }
    }

    #[test]
    fn loop_session_overrides_replace_their_defaults_fields() {
        let mut defaults = SessionDefaults::default();
        defaults.caps.max_depth = 2;
        defaults.caps.max_turns_per_agent = Some(10);
        defaults.policies.question = Some(QuestionPolicy {
            block_s: 30,
            ttl_s: None,
        });
        defaults.policies.rate_limit_wait_max_s = 3600;
        let over = LoopSessionConfig {
            max_turns_per_agent: Some(80),
            question: Some(QuestionPolicy {
                block_s: 5,
                ttl_s: None,
            }),
            rate_limit_wait_max_s: Some(86_400),
            ..LoopSessionConfig::default()
        };
        let (caps, policies) = session_knobs(&defaults, &over);
        assert_eq!(caps.max_depth, 2, "unset overrides keep the default");
        assert_eq!(caps.max_turns_per_agent, Some(80));
        assert_eq!(policies.rate_limit_wait_max_s, 86_400);
        let (_, kept) = session_knobs(&defaults, &LoopSessionConfig::default());
        assert_eq!(kept.rate_limit_wait_max_s, 3600, "unset keeps [defaults]");
        assert_eq!(
            policies.question,
            Some(QuestionPolicy {
                block_s: 5,
                ttl_s: None
            })
        );
    }

    #[test]
    fn the_question_deadline_is_the_earliest_ask_plus_the_knob() {
        let base = tokio::time::Instant::now();
        let mut pending = HashMap::new();

        // No knob: never armed, whatever is pending.
        pending.insert("q1".to_owned(), base);
        assert_eq!(question_deadline(None, &pending), None);

        // Knob set but nothing pending: never armed.
        assert_eq!(
            question_deadline(Some(Duration::from_secs(10)), &HashMap::new()),
            None
        );

        // Armed: the earliest ask drives the deadline.
        pending.insert("q2".to_owned(), base + Duration::from_secs(5));
        assert_eq!(
            question_deadline(Some(Duration::from_secs(10)), &pending),
            Some(base + Duration::from_secs(10))
        );
    }

    #[tokio::test]
    async fn the_question_max_flag_overrides_its_config_twin() {
        let workspace = git_workspace().await;
        let mut config = Config::default();
        config.r#loop.question_max_s = Some(600);

        // Config twin used when the flag is absent.
        let from_config = LoopArgs {
            workspace: workspace.path().to_owned(),
            ..LoopArgs::default()
        };
        let plan = resolve(&from_config, &config).await.unwrap();
        assert_eq!(plan.question_max_s, Some(Duration::from_mins(10)));

        // Flag wins over the config twin.
        let from_flag = LoopArgs {
            workspace: workspace.path().to_owned(),
            question_max_s: Some(30),
            ..LoopArgs::default()
        };
        let plan = resolve(&from_flag, &config).await.unwrap();
        assert_eq!(plan.question_max_s, Some(Duration::from_secs(30)));

        // Absent everywhere: the wait never times out.
        let plan = resolve(&from_config, &Config::default()).await.unwrap();
        assert_eq!(plan.question_max_s, None);
    }

    #[test]
    fn relay_surfaces_a_question_expiry() {
        let workspace = tempfile::tempdir().unwrap();
        let (tx, mut rx) = mpsc::unbounded_channel();
        relay(
            &plan(workspace.path()),
            &tx,
            &Event::QuestionExpired(ctx::wire::QuestionExpired {
                question_id: "q7".to_owned(),
                agent_id: "a1".to_owned(),
            }),
        );
        let line = rx.try_recv().unwrap();
        let value: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(value["event"], "question.expired");
        assert_eq!(value["question_id"], "q7");
        assert_eq!(value["agent_id"], "a1");
    }

    #[test]
    fn relay_surfaces_the_question_form_without_flat_keys() {
        let workspace = tempfile::tempdir().unwrap();
        let (tx, mut rx) = mpsc::unbounded_channel();
        relay(
            &plan(workspace.path()),
            &tx,
            &Event::QuestionAsked(ctx::wire::QuestionAsked {
                question_id: "q7".to_owned(),
                agent_id: "a1".to_owned(),
                questions: vec![ctx::wire::QuestionSpec {
                    id: "scope".to_owned(),
                    prompt: "deploy to staging too?".to_owned(),
                    options: Some(vec![
                        ctx::wire::QuestionOption {
                            label: "yes".to_owned(),
                            detail: None,
                        },
                        ctx::wire::QuestionOption {
                            label: "no".to_owned(),
                            detail: None,
                        },
                    ]),
                    freeform: None,
                    multi: None,
                    allow_other: None,
                    notes: None,
                }],
                r#async: false,
            }),
        );
        let value: Value = serde_json::from_str(&rx.try_recv().unwrap()).unwrap();
        assert_eq!(value["event"], "question.asked");
        assert_eq!(value["question_id"], "q7");
        assert_eq!(value["agent_id"], "a1");
        assert_eq!(value["questions"][0]["id"], "scope");
        assert_eq!(value["questions"][0]["options"][1]["label"], "no");
        assert!(value.get("prompt").is_none(), "no flat prompt: {value}");
        assert!(value.get("options").is_none(), "no flat options: {value}");
        assert!(value.get("async").is_none(), "absent unless async: {value}");
    }

    #[test]
    fn relay_carries_the_notify_id_only_when_the_event_does() {
        let workspace = tempfile::tempdir().unwrap();
        let (tx, mut rx) = mpsc::unbounded_channel();
        let notify = |id: Option<&str>| {
            Event::Notify(ctx::wire::Notify {
                agent_id: "a1".to_owned(),
                level: "info".to_owned(),
                message: "3 of 5 patched".to_owned(),
                id: id.map(str::to_owned),
            })
        };
        relay(
            &plan(workspace.path()),
            &tx,
            &notify(Some("patch-progress")),
        );
        let value: Value = serde_json::from_str(&rx.try_recv().unwrap()).unwrap();
        assert_eq!(value["event"], "notify");
        assert_eq!(value["level"], "info");
        assert_eq!(value["message"], "3 of 5 patched");
        assert_eq!(value["id"], "patch-progress");

        relay(&plan(workspace.path()), &tx, &notify(None));
        let value: Value = serde_json::from_str(&rx.try_recv().unwrap()).unwrap();
        assert!(value.get("id").is_none(), "absent stays absent: {value}");
    }

    #[test]
    fn an_answer_command_carrying_both_keys_uses_answers() {
        let both = json!({
            "op": "answer",
            "question_id": "q7",
            "answers": {"q": {"text": "from answers"}},
            "answer": "from legacy",
        });
        assert_eq!(
            parse_command(&both.to_string()),
            Some(Command::Answer {
                question_id: "q7".to_owned(),
                answers: json!({"q": {"text": "from answers"}}),
            })
        );
    }

    #[test]
    fn a_non_string_under_the_legacy_answer_key_does_not_parse() {
        let object = json!({
            "op": "answer",
            "question_id": "q7",
            "answer": {"q": {"text": "wrong key"}},
        });
        assert_eq!(parse_command(&object.to_string()), None);
    }

    /// A committed git repository holding a one-task ledger.
    async fn git_workspace() -> tempfile::TempDir {
        crate::common_workspace::git_workspace("RUNBOOK.md", "- [ ] task one\n").await
    }

    #[tokio::test]
    async fn resolve_checks_the_workspace_and_ledger_and_assembles_the_prompt() {
        let workspace = git_workspace().await;
        let config = Config::default();
        let base = LoopArgs {
            workspace: workspace.path().to_owned(),
            ..LoopArgs::default()
        };
        let plan = resolve(&base, &config).await.unwrap();
        assert_eq!(plan.engine, "claude");
        assert_eq!(plan.orchestrator_model, "fable");
        assert!(plan.prompt.contains("--engine claude --model opus"));
        assert!(plan.schema["properties"].get("target_reached").is_none());

        // --until appends the target and extends the schema.
        let with_until = LoopArgs {
            workspace: workspace.path().to_owned(),
            until: Some("milestone M2".to_owned()),
            ..LoopArgs::default()
        };
        let plan = resolve(&with_until, &config).await.unwrap();
        assert!(plan.prompt.contains("Target: milestone M2"));
        assert!(plan.prompt.contains("target_reached"));
        assert!(plan.schema["properties"].get("target_reached").is_some());

        // --prompt-file replaces the built-in prompt wholesale; --until
        // still appends.
        let custom = workspace.path().join("prompt.txt");
        tokio::fs::write(&custom, "my own contract").await.unwrap();
        let with_file = LoopArgs {
            workspace: workspace.path().to_owned(),
            prompt_file: Some(custom),
            until: Some("milestone M2".to_owned()),
            ..LoopArgs::default()
        };
        let plan = resolve(&with_file, &config).await.unwrap();
        assert!(plan.prompt.starts_with("my own contract"));
        assert!(!plan.prompt.contains("ctx spawn"));
        assert!(plan.prompt.contains("Target: milestone M2"));

        // A missing ledger is a driver error; so is a non-repo workspace.
        let missing = LoopArgs {
            workspace: workspace.path().to_owned(),
            ledger: Some("ABSENT.md".to_owned()),
            ..LoopArgs::default()
        };
        assert!(
            resolve(&missing, &config)
                .await
                .unwrap_err()
                .contains("ledger")
        );
        let bare_dir = tempfile::tempdir().unwrap();
        let not_repo = LoopArgs {
            workspace: bare_dir.path().to_owned(),
            ..LoopArgs::default()
        };
        assert!(
            resolve(&not_repo, &config)
                .await
                .unwrap_err()
                .contains("not a git repository")
        );
    }

    // Driver scaffolding: a core over the fake engine and driver, and a
    // spawned drive with channel stdio.

    struct Loop {
        ctx: Ctx,
        engine: Arc<ScriptEngine>,
        handle: JoinHandle<Result<u8, String>>,
        input: mpsc::UnboundedSender<String>,
        output: mpsc::UnboundedReceiver<String>,
        _state: tempfile::TempDir,
    }

    fn plan(workspace: &Path) -> Plan {
        Plan {
            workspace: workspace.to_owned(),
            prompt: "orchestrate".to_owned(),
            engine: "fake".to_owned(),
            orchestrator_model: "fake-1".to_owned(),
            profile: "default".to_owned(),
            until: false,
            schema: result_schema(false),
            caps: Caps::default(),
            policies: Policies::default(),
            max_iterations: None,
            max_budget_usd: None,
            question_max_s: None,
            verbose: false,
        }
    }

    async fn start(plan: Plan, scripts: &[String]) -> Loop {
        start_over(
            tempfile::tempdir().unwrap(),
            None,
            plan,
            ScriptEngine::new(scripts),
        )
        .await
    }

    /// Starts a loop over a state dir, with its own store when one is given.
    async fn start_over(
        state: tempfile::TempDir,
        store: Option<Arc<FaultStore>>,
        plan: Plan,
        engine: Arc<ScriptEngine>,
    ) -> Loop {
        let mut builder = Ctx::builder();
        if let Some(store) = store {
            builder = builder.store(store);
        }
        let ctx = builder
            .config(Config {
                state_dir: state.path().to_owned(),
                ..Config::default()
            })
            .engine(Arc::clone(&engine) as Arc<dyn Engine>)
            .driver(Arc::new(FakeDriver::new()) as Arc<dyn SandboxDriver>)
            .build()
            .await
            .unwrap();
        let (in_tx, mut in_rx) = mpsc::unbounded_channel();
        let (out_tx, out_rx) = mpsc::unbounded_channel();
        let handle = {
            let ctx = ctx.clone();
            tokio::spawn(async move { drive(&ctx, &plan, &mut in_rx, &out_tx).await })
        };
        Loop {
            ctx,
            engine,
            handle,
            input: in_tx,
            output: out_rx,
            _state: state,
        }
    }

    /// Reads output lines until one carries the given event kind.
    async fn next_event(output: &mut mpsc::UnboundedReceiver<String>, kind: &str) -> Value {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        loop {
            let remaining = deadline
                .checked_duration_since(tokio::time::Instant::now())
                .expect("timed out waiting for a loop event");
            let line = tokio::time::timeout(remaining, output.recv())
                .await
                .expect("timed out waiting for a loop event")
                .expect("the loop output closed");
            let value: Value = serde_json::from_str(&line).unwrap();
            if value["event"] == kind {
                return value;
            }
        }
    }

    async fn submit(ctx: &Ctx, sid: &str, payload: Value) {
        ctx.manager()
            .submit_result(sid, "a1", payload)
            .await
            .unwrap();
    }

    /// A root turn that idles long enough for a result submit.
    fn slow_turn() -> String {
        lines(&[sleep_line(500), final_line("done"), EXIT_OK.to_owned()])
    }

    fn done(runbook_complete: bool) -> Value {
        json!({
            "task": "t1",
            "status": "done",
            "runbook_complete": runbook_complete,
            "handoff": "",
        })
    }

    #[tokio::test]
    async fn a_runbook_complete_result_ends_the_loop_with_exit_0() {
        let workspace = tempfile::tempdir().unwrap();
        let mut lp = start(plan(workspace.path()), &[slow_turn()]).await;
        let started = next_event(&mut lp.output, "iteration.started").await;
        assert_eq!(started["iteration"], 1);
        let sid = started["session"].as_str().unwrap().to_owned();
        submit(&lp.ctx, &sid, done(true)).await;
        let finished = next_event(&mut lp.output, "iteration.finished").await;
        assert_eq!(finished["state"], "completed");
        assert_eq!(finished["result"]["task"], "t1");
        let last = next_event(&mut lp.output, "loop.finished").await;
        assert_eq!(last["cause"], "runbook_complete");
        assert_eq!(lp.handle.await.unwrap().unwrap(), EXIT_COMPLETE);
    }

    #[tokio::test]
    async fn a_target_reached_result_ends_the_loop_and_names_the_cause() {
        let workspace = tempfile::tempdir().unwrap();
        let mut driver_plan = plan(workspace.path());
        driver_plan.until = true;
        driver_plan.schema = result_schema(true);
        let mut lp = start(driver_plan, &[slow_turn()]).await;
        let started = next_event(&mut lp.output, "iteration.started").await;
        let sid = started["session"].as_str().unwrap().to_owned();
        submit(
            &lp.ctx,
            &sid,
            json!({
                "task": "t1",
                "status": "done",
                "runbook_complete": false,
                "handoff": "",
                "target_reached": true,
            }),
        )
        .await;
        let last = next_event(&mut lp.output, "loop.finished").await;
        assert_eq!(last["cause"], "target_reached");
        assert_eq!(lp.handle.await.unwrap().unwrap(), EXIT_COMPLETE);
    }

    #[tokio::test]
    async fn a_stray_target_reached_is_inert_without_until() {
        let workspace = tempfile::tempdir().unwrap();
        let mut driver_plan = plan(workspace.path());
        driver_plan.max_iterations = Some(1);
        let mut lp = start(driver_plan, &[slow_turn()]).await;
        let started = next_event(&mut lp.output, "iteration.started").await;
        let sid = started["session"].as_str().unwrap().to_owned();
        // No --until: the schema has no target_reached, but the extra
        // field still validates and parses.
        submit(
            &lp.ctx,
            &sid,
            json!({
                "task": "t1",
                "status": "done",
                "runbook_complete": false,
                "handoff": "",
                "target_reached": true,
            }),
        )
        .await;
        let last = next_event(&mut lp.output, "loop.finished").await;
        assert_eq!(last["cause"], "iteration_cap", "target_reached is inert");
        assert_eq!(lp.handle.await.unwrap().unwrap(), EXIT_CAPPED);
    }

    #[tokio::test]
    async fn a_blocked_result_exits_2() {
        let workspace = tempfile::tempdir().unwrap();
        let mut lp = start(plan(workspace.path()), &[slow_turn()]).await;
        let started = next_event(&mut lp.output, "iteration.started").await;
        let sid = started["session"].as_str().unwrap().to_owned();
        submit(
            &lp.ctx,
            &sid,
            json!({
                "task": "t1",
                "status": "blocked",
                "runbook_complete": false,
                "handoff": "need prod credentials",
            }),
        )
        .await;
        let last = next_event(&mut lp.output, "loop.finished").await;
        assert_eq!(last["cause"], "blocked");
        assert_eq!(lp.handle.await.unwrap().unwrap(), EXIT_BLOCKED);
    }

    #[tokio::test]
    async fn a_partial_result_feeds_its_handoff_into_the_next_iteration() {
        let workspace = tempfile::tempdir().unwrap();
        let mut lp = start(plan(workspace.path()), &[slow_turn(), slow_turn()]).await;
        let started = next_event(&mut lp.output, "iteration.started").await;
        let sid = started["session"].as_str().unwrap().to_owned();
        submit(
            &lp.ctx,
            &sid,
            json!({
                "task": "t1",
                "status": "partial",
                "runbook_complete": false,
                "handoff": "notes-xyz: resume at step 3",
            }),
        )
        .await;
        let started = next_event(&mut lp.output, "iteration.started").await;
        assert_eq!(started["iteration"], 2);
        let sid = started["session"].as_str().unwrap().to_owned();
        submit(&lp.ctx, &sid, done(true)).await;
        assert_eq!(lp.handle.await.unwrap().unwrap(), EXIT_COMPLETE);

        let specs = lp.engine.specs();
        assert_eq!(specs.len(), 2);
        assert!(!specs[0].prompt.contains("notes-xyz"));
        assert!(
            specs[1].prompt.contains("notes-xyz: resume at step 3"),
            "the handoff reaches the next iteration: {}",
            specs[1].prompt
        );
    }

    #[tokio::test]
    async fn an_iteration_without_a_valid_result_fails_but_does_not_stop_the_loop() {
        let workspace = tempfile::tempdir().unwrap();
        let quick = lines(&[EXIT_OK.to_owned()]);
        // The first iteration burns its turn and the nudge turn without
        // a result; the second completes the runbook.
        let mut lp = start(plan(workspace.path()), &[quick.clone(), quick, slow_turn()]).await;
        next_event(&mut lp.output, "iteration.started").await;
        let finished = next_event(&mut lp.output, "iteration.finished").await;
        assert_eq!(finished["state"], "failed");
        assert_eq!(finished["result"], Value::Null);
        let started = next_event(&mut lp.output, "iteration.started").await;
        assert_eq!(started["iteration"], 2);
        let sid = started["session"].as_str().unwrap().to_owned();
        submit(&lp.ctx, &sid, done(true)).await;
        assert_eq!(lp.handle.await.unwrap().unwrap(), EXIT_COMPLETE);
    }

    #[tokio::test]
    async fn the_iteration_cap_exits_3() {
        let workspace = tempfile::tempdir().unwrap();
        let mut driver_plan = plan(workspace.path());
        driver_plan.max_iterations = Some(1);
        let mut lp = start(driver_plan, &[slow_turn()]).await;
        let started = next_event(&mut lp.output, "iteration.started").await;
        let sid = started["session"].as_str().unwrap().to_owned();
        submit(&lp.ctx, &sid, done(false)).await;
        let last = next_event(&mut lp.output, "loop.finished").await;
        assert_eq!(last["cause"], "iteration_cap");
        assert_eq!(lp.handle.await.unwrap().unwrap(), EXIT_CAPPED);
    }

    #[tokio::test]
    async fn the_cumulative_budget_cap_exits_3() {
        let workspace = tempfile::tempdir().unwrap();
        let mut driver_plan = plan(workspace.path());
        driver_plan.max_budget_usd = Some(0.05);
        let costly = lines(&[
            sleep_line(500),
            r#"{"usage":{"input_tokens":3,"output_tokens":2,"cost_usd":0.1}}"#.to_owned(),
            final_line("done"),
            EXIT_OK.to_owned(),
        ]);
        let mut lp = start(driver_plan, &[costly]).await;
        let started = next_event(&mut lp.output, "iteration.started").await;
        let sid = started["session"].as_str().unwrap().to_owned();
        submit(&lp.ctx, &sid, done(false)).await;
        let last = next_event(&mut lp.output, "loop.finished").await;
        assert_eq!(last["cause"], "budget_cap");
        assert_eq!(lp.handle.await.unwrap().unwrap(), EXIT_CAPPED);
    }

    /// Starts a loop with a cap of 0.05 and returns it with its first
    /// session, once a child of that session has spent 0.1 and still runs.
    async fn over_the_cap(mut driver_plan: Plan, root_end: &[&str]) -> (Loop, String) {
        driver_plan.max_budget_usd = Some(0.05);
        driver_plan.max_iterations = Some(2);
        let mut root = vec![sleep_line(4000)];
        root.extend(root_end.iter().map(|line| (*line).to_owned()));
        let child = lines(&[usage_line(0.1), text_line("spent"), sleep_line(30_000)]);
        let mut lp = start(driver_plan, &[lines(&root), child]).await;
        let started = next_event(&mut lp.output, "iteration.started").await;
        let sid = started["session"].as_str().unwrap().to_owned();
        // The first script is the root's, so its turn has to come first.
        root_token(&lp.ctx, &sid).await;
        while lp.engine.specs().is_empty() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let manager = lp.ctx.manager();
        manager
            .spawn_agent(&sid, "a1", spawn_spec("help"))
            .await
            .unwrap();
        let mut events = lp.ctx.session(&sid).await.unwrap().events();
        while !matches!(events.next().await, Some(Event::AgentText(t)) if t.text == "spent") {}
        (lp, sid)
    }

    async fn assert_budget_cap(mut lp: Loop, iterations: u64) {
        let last = next_event(&mut lp.output, "loop.finished").await;
        assert_eq!(last["cause"], "budget_cap");
        assert_eq!(last["iterations"], iterations);
        assert_eq!(lp.handle.await.unwrap().unwrap(), EXIT_CAPPED);
    }

    #[tokio::test]
    async fn the_cost_of_an_iteration_counts_once_against_the_budget_cap() {
        let workspace = git_workspace().await;
        let mut driver_plan = plan(workspace.path());
        driver_plan.max_budget_usd = Some(0.15);
        driver_plan.max_iterations = Some(3);
        let costly = lines(&[sleep_line(1500), usage_line(0.1), EXIT_OK.to_owned()]);
        let mut lp = start(driver_plan, &[costly.clone(), costly.clone(), costly]).await;
        for _ in 0..2 {
            let started = next_event(&mut lp.output, "iteration.started").await;
            let sid = started["session"].as_str().unwrap().to_owned();
            // A new HEAD per iteration keeps the stall guard quiet.
            let identity = ["-c", "user.email=loop@test", "-c", "user.name=loop"];
            let commit = ["commit", "-q", "--allow-empty", "-m", "work"];
            git(workspace.path(), &[&identity[..], &commit].concat())
                .await
                .unwrap();
            submit(&lp.ctx, &sid, done(false)).await;
        }
        assert_budget_cap(lp, 2).await;
    }

    #[tokio::test]
    async fn the_cost_of_a_child_cut_at_the_end_counts_against_the_budget_cap() {
        let workspace = tempfile::tempdir().unwrap();
        let end = [&final_line("done"), EXIT_OK];
        let (lp, sid) = over_the_cap(plan(workspace.path()), &end).await;
        submit(&lp.ctx, &sid, done(false)).await;
        assert_budget_cap(lp, 1).await;
    }

    /// The child of a failed root runs until the loop kills the session.
    #[tokio::test]
    async fn the_cost_of_a_child_counts_against_the_budget_cap_after_a_rejected_result() {
        let workspace = tempfile::tempdir().unwrap();
        let mut driver_plan = plan(workspace.path());
        driver_plan.caps.max_result_retries = 1;
        let (lp, sid) = over_the_cap(driver_plan, &[EXIT_OK]).await;
        let manager = lp.ctx.manager();
        let rejected = manager.submit_result(&sid, "a1", json!("no")).await;
        rejected.unwrap_err();
        assert_budget_cap(lp, 1).await;
    }

    #[tokio::test]
    async fn the_cost_of_a_child_counts_against_the_budget_cap_after_the_root_engine_died() {
        let workspace = tempfile::tempdir().unwrap();
        let mut driver_plan = plan(workspace.path());
        driver_plan.policies.engine_death = Some(EngineDeathPolicy { resume_attempts: 0 });
        let (lp, _) = over_the_cap(driver_plan, &["#exit 1"]).await;
        assert_budget_cap(lp, 1).await;
    }

    #[tokio::test]
    async fn a_log_that_cannot_be_read_again_keeps_the_cost_seen() {
        let workspace = tempfile::tempdir().unwrap();
        let mut driver_plan = plan(workspace.path());
        driver_plan.max_budget_usd = Some(0.05);
        driver_plan.max_iterations = Some(2);
        let state = tempfile::tempdir().unwrap();
        let store = FaultStore::new(Arc::new(FsStore::open(state.path()).unwrap()));
        store.fail_next_scan();
        let costly = lines(&[sleep_line(500), usage_line(0.1), EXIT_OK.to_owned()]);
        let mut lp = start_over(
            state,
            Some(store),
            driver_plan,
            ScriptEngine::new(&[costly]),
        )
        .await;
        let started = next_event(&mut lp.output, "iteration.started").await;
        let sid = started["session"].as_str().unwrap().to_owned();
        submit(&lp.ctx, &sid, done(false)).await;
        let warning = next_event(&mut lp.output, "log").await;
        let message = warning["message"].as_str().unwrap();
        assert!(message.contains("cannot be read"), "{message}");
        assert_budget_cap(lp, 1).await;
    }

    #[tokio::test]
    async fn an_unchanged_head_across_two_iteration_ends_exits_4() {
        let workspace = git_workspace().await;
        let mut lp = start(plan(workspace.path()), &[slow_turn(), slow_turn()]).await;
        for _ in 0..2 {
            let started = next_event(&mut lp.output, "iteration.started").await;
            let sid = started["session"].as_str().unwrap().to_owned();
            submit(&lp.ctx, &sid, done(false)).await;
            next_event(&mut lp.output, "iteration.finished").await;
        }
        let last = next_event(&mut lp.output, "loop.finished").await;
        assert_eq!(last["cause"], "stall");
        assert_eq!(lp.handle.await.unwrap().unwrap(), EXIT_STALLED);
    }

    /// Polls until the root agent's harness token exists.
    async fn root_token(ctx: &Ctx, sid: &str) -> String {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(token) = ctx.manager().agent_token(sid, "a1") {
                return token;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "the root token never appeared"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    #[tokio::test]
    async fn a_stdin_answer_resolves_a_pending_question_without_tripping_anything() {
        let workspace = tempfile::tempdir().unwrap();
        let script = lines(&[sleep_line(2000), final_line("done"), EXIT_OK.to_owned()]);
        let mut lp = start(plan(workspace.path()), &[script]).await;
        let started = next_event(&mut lp.output, "iteration.started").await;
        let sid = started["session"].as_str().unwrap().to_owned();

        // The orchestrator asks through its helper socket, as an agent
        // in the sandbox would.
        let token = root_token(&lp.ctx, &sid).await;
        let socket = lp.ctx.store().run_dir(&sid).unwrap().join("harness.sock");
        let ask = tokio::spawn(call(
            socket,
            request(
                "ask",
                &token,
                json!({"questions": [{"id": "q", "prompt": "codeword?", "freeform": true}]}),
            ),
        ));
        let question = next_event(&mut lp.output, "question.asked").await;
        assert_eq!(question["questions"][0]["prompt"], "codeword?");
        let qid = question["question_id"].as_str().unwrap();

        // The operator answers over the loop's stdin surface with the
        // bare-string shorthand.
        lp.input
            .send(json!({"op": "answer", "question_id": qid, "answer": "zebra"}).to_string())
            .unwrap();
        let response = ask.await.unwrap();
        assert_eq!(
            response["data"]["answers"]["q"]["text"], "zebra",
            "got {response}"
        );

        submit(&lp.ctx, &sid, done(true)).await;
        assert_eq!(lp.handle.await.unwrap().unwrap(), EXIT_COMPLETE);
    }

    /// Ask args for a one-question option form with id `scope`.
    fn option_form() -> Value {
        json!({"questions": [{
            "id": "scope",
            "prompt": "deploy to staging too?",
            "options": [{"label": "yes"}, {"label": "no"}],
        }]})
    }

    #[tokio::test]
    async fn a_stdin_answers_object_resolves_a_pending_form() {
        let workspace = tempfile::tempdir().unwrap();
        let script = lines(&[sleep_line(2000), final_line("done"), EXIT_OK.to_owned()]);
        let mut lp = start(plan(workspace.path()), &[script]).await;
        let started = next_event(&mut lp.output, "iteration.started").await;
        let sid = started["session"].as_str().unwrap().to_owned();

        let token = root_token(&lp.ctx, &sid).await;
        let socket = lp.ctx.store().run_dir(&sid).unwrap().join("harness.sock");
        let ask = tokio::spawn(call(socket, request("ask", &token, option_form())));
        let question = next_event(&mut lp.output, "question.asked").await;
        let qid = question["question_id"].as_str().unwrap();

        lp.input
            .send(
                json!({
                    "op": "answer",
                    "question_id": qid,
                    "answers": {"scope": {"selected": ["no"]}},
                })
                .to_string(),
            )
            .unwrap();
        let response = ask.await.unwrap();
        assert_eq!(
            response["data"]["answers"]["scope"]["selected"][0], "no",
            "got {response}"
        );

        submit(&lp.ctx, &sid, done(true)).await;
        assert_eq!(lp.handle.await.unwrap().unwrap(), EXIT_COMPLETE);
    }

    #[tokio::test]
    async fn a_bare_string_against_an_option_form_warns_and_stays_pending() {
        let workspace = tempfile::tempdir().unwrap();
        let mut driver_plan = plan(workspace.path());
        driver_plan.question_max_s = Some(Duration::from_secs(1));
        let script = lines(&[sleep_line(10_000), final_line("done"), EXIT_OK.to_owned()]);
        let mut lp = start(driver_plan, &[script]).await;
        let started = next_event(&mut lp.output, "iteration.started").await;
        let sid = started["session"].as_str().unwrap().to_owned();

        let token = root_token(&lp.ctx, &sid).await;
        let socket = lp.ctx.store().run_dir(&sid).unwrap().join("harness.sock");
        let _ask = tokio::spawn(call(socket, request("ask", &token, option_form())));
        let question = next_event(&mut lp.output, "question.asked").await;
        let qid = question["question_id"].as_str().unwrap().to_owned();

        // The shorthand only fits a single-freeform form; the host
        // refuses it and the warn line carries the validation reason.
        lp.input
            .send(json!({"op": "answer", "question_id": qid, "answer": "zebra"}).to_string())
            .unwrap();
        let warned = next_event(&mut lp.output, "log").await;
        assert_eq!(warned["level"], "warn");
        assert_eq!(
            warned["message"],
            format!("answer {qid} failed: invalid answers: form is not a single freeform question")
        );

        // The question stayed pending, so its deadline keeps counting
        // and lapses.
        let last = next_event(&mut lp.output, "loop.finished").await;
        assert_eq!(last["cause"], "question_timeout");
        assert_eq!(lp.handle.await.unwrap().unwrap(), EXIT_BLOCKED);
    }

    #[tokio::test]
    async fn a_question_left_unanswered_past_question_max_s_ends_the_run_blocked() {
        let workspace = tempfile::tempdir().unwrap();
        let mut driver_plan = plan(workspace.path());
        driver_plan.question_max_s = Some(Duration::from_secs(1));
        // The turn idles well past the deadline so the lapse, not the
        // turn ending, resolves the iteration.
        let script = lines(&[sleep_line(10_000), final_line("done"), EXIT_OK.to_owned()]);
        let mut lp = start(driver_plan, &[script]).await;
        let started = next_event(&mut lp.output, "iteration.started").await;
        let sid = started["session"].as_str().unwrap().to_owned();

        // The orchestrator asks and nobody answers.
        let token = root_token(&lp.ctx, &sid).await;
        let socket = lp.ctx.store().run_dir(&sid).unwrap().join("harness.sock");
        let _ask = tokio::spawn(call(
            socket,
            request(
                "ask",
                &token,
                json!({"questions": [{"id": "q", "prompt": "codeword?", "freeform": true}]}),
            ),
        ));
        next_event(&mut lp.output, "question.asked").await;

        // The wait lapses: the run ends blocked, exit 2, the active
        // session killed as on an operator stop.
        let last = next_event(&mut lp.output, "loop.finished").await;
        assert_eq!(last["cause"], "question_timeout");
        assert_eq!(lp.handle.await.unwrap().unwrap(), EXIT_BLOCKED);
        assert_eq!(
            lp.ctx.manager().session_state(&sid).await.unwrap(),
            SessionState::Killed
        );
    }

    #[tokio::test]
    async fn an_async_question_arms_no_deadline_and_answers_only_in_its_iteration() {
        let workspace = tempfile::tempdir().unwrap();
        let mut driver_plan = plan(workspace.path());
        driver_plan.question_max_s = Some(Duration::from_secs(1));
        let ask = json!({"ask": {
            "id": "nq-async",
            "prompt": "Pick a color",
            "options": ["Red", "Blue"],
            "async": true,
        }});
        let asking = lines(&[
            ask.to_string(),
            sleep_line(3000),
            final_line("done"),
            EXIT_OK.to_owned(),
        ]);
        let mut lp = start(driver_plan, &[asking, slow_turn()]).await;
        let started = next_event(&mut lp.output, "iteration.started").await;
        let sid = started["session"].as_str().unwrap().to_owned();
        let question = next_event(&mut lp.output, "question.asked").await;
        assert_eq!(question["async"], true);

        // The question stays open past question_max_s without ending the
        // run; the iteration ends on its result.
        tokio::time::sleep(Duration::from_millis(1500)).await;
        submit(
            &lp.ctx,
            &sid,
            json!({"task": "t1", "status": "partial", "runbook_complete": false, "handoff": ""}),
        )
        .await;
        let finished = next_event(&mut lp.output, "iteration.finished").await;
        assert_eq!(finished["state"], "completed");

        // The next iteration refuses an answer to the earlier question.
        let started = next_event(&mut lp.output, "iteration.started").await;
        let sid = started["session"].as_str().unwrap().to_owned();
        lp.input
            .send(
                json!({
                    "op": "answer",
                    "question_id": "nq-async",
                    "answers": {"Pick a color": {"selected": ["Red"]}},
                })
                .to_string(),
            )
            .unwrap();
        let warned = next_event(&mut lp.output, "log").await;
        assert_eq!(
            warned["message"],
            "answer nq-async refused: not asked in this iteration"
        );
        submit(&lp.ctx, &sid, done(true)).await;
        assert_eq!(lp.handle.await.unwrap().unwrap(), EXIT_COMPLETE);
    }

    #[tokio::test]
    async fn a_stdin_send_reaches_the_orchestrator_at_its_next_turn_boundary() {
        let workspace = tempfile::tempdir().unwrap();
        let first = lines(&[sleep_line(600), EXIT_OK.to_owned()]);
        let mut lp = start(plan(workspace.path()), &[first, slow_turn()]).await;
        let started = next_event(&mut lp.output, "iteration.started").await;
        let sid = started["session"].as_str().unwrap().to_owned();
        lp.input
            .send(json!({"op": "send", "text": "note-abc"}).to_string())
            .unwrap();

        // The queued message opens the root's next turn.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        while lp.engine.specs().len() < 2 {
            assert!(
                tokio::time::Instant::now() < deadline,
                "the follow-up turn never started"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(lp.engine.specs()[1].prompt, "note-abc");
        submit(&lp.ctx, &sid, done(true)).await;
        assert_eq!(lp.handle.await.unwrap().unwrap(), EXIT_COMPLETE);
    }

    #[tokio::test]
    async fn a_stdin_stop_kills_the_active_session_and_exits_0() {
        let workspace = tempfile::tempdir().unwrap();
        let mut lp = start(plan(workspace.path()), &[long_turn()]).await;
        let started = next_event(&mut lp.output, "iteration.started").await;
        let sid = started["session"].as_str().unwrap().to_owned();
        lp.input.send(json!({"op": "stop"}).to_string()).unwrap();
        let last = next_event(&mut lp.output, "loop.finished").await;
        assert_eq!(last["cause"], "operator_stop");
        assert_eq!(lp.handle.await.unwrap().unwrap(), EXIT_COMPLETE);
        assert_eq!(
            lp.ctx.manager().session_state(&sid).await.unwrap(),
            SessionState::Killed
        );
    }
}
