import { useEffect, useReducer } from "preact/hooks";
import type { EngineId } from "./engines";
import { perEngine } from "./engines";
import type {
  AgentEndStatus,
  AgentSource,
  EgressPolicy,
  EngineProfile,
  EventFrame,
  ImageStatus,
  KitRow,
  KitSurface,
  McpSurface,
  ModelChoice,
  QuestionAnswers,
  SessionSummary,
  SkillSurface,
  TaskPhase,
  WireSessionState,
} from "./wire";
import { asAgentEndStatus, asAgentSource, asTaskPhase } from "./wire";

// "live" until the agent's finished event lands.
export type AgentNodeStatus = "live" | AgentEndStatus;

export interface AgentInfo {
  engine: string;
  // absent on native nodes the engine reported no model for
  model?: string;
  // The reasoning effort of the agent's binding: seeded by
  // agent.started when a create or spawn pin recorded one, then kept
  // current by agent.model/agent.engine (null when a rebind carried
  // none). undefined means no event has reported one - the engine
  // default, or an agent whose start predates effort recording.
  effort?: string | null;
  depth: number;
  parentId?: string;
  source: AgentSource;
  // the engine's label for a native node
  name?: string;
  // the workflow phase a native child runs, absent otherwise
  phaseIndex?: number;
  phaseTitle?: string;
  status: AgentNodeStatus;
  // the engine's parting message, from agent.finished
  endMessage?: string;
  startedSeq: number;
  finishedSeq?: number;
}

// Engine-reported resource totals for one task.
export interface TaskUsage {
  tokens: number;
  toolUses: number;
  durationMs: number;
}

// One engine-managed task folded to its latest state: each optional
// field keeps the last value an update carried. `task.update` is
// best-effort - no pairing, ordering, or terminality guarantee - so any
// phase may arrive first or never, and a terminal status may ride an
// updated.
export interface TaskInfo {
  // the agent the latest update attributed the task to
  agentId: string;
  phase: TaskPhase;
  callId?: string;
  status?: string;
  description?: string;
  summary?: string;
  usage?: TaskUsage;
  firstSeq: number;
  lastSeq: number;
}

// The task.update stream read per attributed node: the latest status,
// summary, and usage an update carrying this agent id delivered. Tasks
// can be shared across nodes (a workflow run and its children ride one
// task), so the task-keyed merge cannot answer "what did THIS node
// last report" - this fold can.
export interface TaskView {
  status?: string;
  summary?: string;
  usage?: TaskUsage;
  lastSeq: number;
}

// Live per-turn throughput for the header readout. Input is exact from the
// start: the `turn.usage` event delivers the full uploaded input (including
// cache-read context) as the response begins. Output ticks client-side from
// streamed deltas as a ceil(chars/4) estimate and is reconciled to the exact
// count by the end-of-turn `usage` event.
export interface LiveTurn {
  input: number;
  outputChars: number;
  outputExact?: number;
  running: boolean;
}

// What a carry replay or compaction cut, when itemized; tool lines sum
// the old-turn and recent-tail tiers.
export interface CarryElision {
  outputTailsDropped: number;
  messagesTrimmed: number;
  toolLinesDropped: number;
  turnsCollapsed: number;
  inputsDropped: number;
  floorOverrun: boolean;
}

export interface QuestionOption {
  label: string;
  detail?: string;
}

// One question of an ask form; `options` absent means freeform text.
export interface QuestionSpec {
  id: string;
  prompt: string;
  options?: QuestionOption[];
  multi: boolean;
  allowOther: boolean;
  notes: boolean;
}

export type Item =
  | { kind: "divider"; seq: number; state: WireSessionState; reason?: string }
  | { kind: "interrupted"; seq: number; agentId: string }
  | {
      kind: "agent-start";
      seq: number;
      agentId: string;
      depth: number;
      engine: string;
      model: string;
      parentId?: string;
    }
  | {
      kind: "text";
      seq: number;
      agentId: string;
      depth: number;
      text: string;
      streaming: boolean;
    }
  | { kind: "thinking"; seq: number; agentId: string; depth: number; summary: string }
  | {
      kind: "tool";
      seq: number;
      agentId: string;
      depth: number;
      callId: string;
      tool: string;
      displayName?: string;
      args: unknown;
      output: string;
      done: boolean;
      ok?: boolean;
      result?: unknown;
      error?: string;
    }
  | {
      kind: "callback";
      seq: number;
      agentId: string;
      depth: number;
      callId: string;
      tool: string;
      args: unknown;
    }
  | {
      kind: "question";
      seq: number;
      agentId: string;
      depth: number;
      questionId: string;
      questions: QuestionSpec[];
      async: boolean;
      answered: boolean;
      expired: boolean;
      answers?: QuestionAnswers;
      error?: string;
    }
  | {
      kind: "approval";
      seq: number;
      agentId: string;
      depth: number;
      approvalId: string;
      op: string;
      args: unknown;
      decided: boolean;
      allow?: boolean;
      error?: string;
    }
  | { kind: "notify"; seq: number; agentId: string; level: string; message: string }
  | { kind: "input"; seq: number; agentId: string; depth: number; text: string; pending: boolean }
  | { kind: "profile"; seq: number; engine: string; profile: string }
  | {
      kind: "engine-switch";
      seq: number;
      agentId: string;
      from?: string;
      engine: string;
      model: string;
      effort?: string;
    }
  | {
      kind: "model-diverged";
      seq: number;
      agentId: string;
      requested: string;
      served: string;
    }
  | {
      kind: "carry";
      seq: number;
      agentId: string;
      depth: number;
      engine: string;
      tokens: number;
      budget: number;
      window: number;
      fallback: boolean;
      elision: CarryElision;
    }
  | {
      kind: "compacted";
      seq: number;
      agentId: string;
      depth: number;
      tokensBefore: number;
      tokensAfter: number;
      window: number;
      trigger?: string;
      elision: CarryElision;
    }
  | {
      kind: "login";
      seq: number;
      loginId: string;
      engine: string;
      profile: string;
      url?: string;
      userCode?: string;
      instructions: string;
      done?: { ok: boolean; detail?: string };
    }
  | {
      kind: "agent-end";
      seq: number;
      agentId: string;
      depth: number;
      status: string;
      message?: string;
    }
  | { kind: "result"; seq: number; text: string; structured?: unknown }
  | {
      kind: "usage";
      seq: number;
      agentId: string;
      depth: number;
      input: number;
      output: number;
      cost?: number;
    }
  | {
      kind: "system";
      seq: number;
      sev: "dim" | "warn" | "error";
      label: string;
      text: string;
      isLog: boolean;
    }
  | { kind: "forked"; seq: number; anchorSeq: number; session: string }
  | { kind: "unknown"; seq: number; type: string; data: unknown };

// A fork's ancestry as the timeline holds it: the attach response's
// lineage, enriched with the mechanism when the persisted
// session.lineage event is in view.
export interface LineageInfo {
  parent: string;
  seq: number;
  mechanism?: string;
}

// One fork taken from this session, from a session.forked event in its
// log. `seq` is the event's own log seq; `anchorSeq` is the boundary the
// fork continued from - where the branch marker renders.
export interface ForkMark {
  seq: number;
  anchorSeq: number;
  session: string;
}

export interface Timeline {
  sid: string;
  lastSeq: number;
  state: WireSessionState;
  agents: Record<string, AgentInfo>;
  // agent ids in first-appearance order; child order derives from it
  agentOrder: string[];
  // engine-managed tasks folded from task.update, keyed by task id
  tasks: Record<string, TaskInfo>;
  taskOrder: string[];
  // the same stream folded per attributed agent id
  taskViews: Record<string, TaskView>;
  items: Item[];
  callIdx: Record<string, number>;
  openText: Record<string, number>;
  loginIdx: Record<string, number>;
  resultIdx: number;
  totals: { input: number; output: number; cost: number };
  context?: { tokens: number; window: number; ceiling: number };
  // live throughput of the in-flight turn, keyed by agent id
  liveTurns: Record<string, LiveTurn>;
  // account per engine, updated by the latest session.profile event
  profiles?: Record<string, string>;
  // The kit surface snapshotted at create, from the persisted
  // session.kit event; absent for kit-less sessions and for sessions
  // whose logs predate the event (their name still rides session.list).
  kit?: { name: string; surface: KitSurface };
  // present exactly for forks: from the attach response, and from the
  // backfilled session.lineage event when it is in view
  lineage?: LineageInfo;
  // forks taken from this session, in event order
  forks: ForkMark[];
  // each agent's latest agent.steered since its last agent.input: the
  // accept record the next input pairs with
  steers: Record<string, { text: string; injected: boolean }>;
}

export function emptyTimeline(sid: string): Timeline {
  return {
    sid,
    lastSeq: 0,
    state: "created",
    agents: {},
    agentOrder: [],
    tasks: {},
    taskOrder: [],
    taskViews: {},
    items: [],
    callIdx: {},
    openText: {},
    loginIdx: {},
    resultIdx: -1,
    totals: { input: 0, output: 0, cost: 0 },
    liveTurns: {},
    forks: [],
    steers: {},
  };
}

type TextItem = Extract<Item, { kind: "text" }>;
type ToolItem = Extract<Item, { kind: "tool" }>;
type LoginItem = Extract<Item, { kind: "login" }>;

function str(v: unknown): string {
  return typeof v === "string" ? v : "";
}

function num(v: unknown): number {
  return typeof v === "number" ? v : 0;
}

function decodeElision(v: unknown): CarryElision {
  const e = (v ?? {}) as Record<string, unknown>;
  return {
    outputTailsDropped: num(e.output_tails_dropped),
    messagesTrimmed: num(e.messages_trimmed),
    toolLinesDropped: num(e.old_tool_lines_dropped) + num(e.tail_tool_lines_dropped),
    turnsCollapsed: num(e.turns_collapsed),
    inputsDropped: num(e.inputs_dropped),
    floorOverrun: e.floor_overrun === true,
  };
}

function parseQuestion(v: unknown): QuestionSpec | undefined {
  if (v === null || typeof v !== "object") return undefined;
  const q = v as Record<string, unknown>;
  if (typeof q.id !== "string" || typeof q.prompt !== "string") return undefined;
  let options: QuestionOption[] | undefined;
  if (Array.isArray(q.options)) {
    options = [];
    for (const raw of q.options as unknown[]) {
      if (raw === null || typeof raw !== "object") continue;
      const o = raw as Record<string, unknown>;
      if (typeof o.label !== "string") continue;
      options.push({
        label: o.label,
        detail: typeof o.detail === "string" ? o.detail : undefined,
      });
    }
    if (options.length === 0) options = undefined;
  }
  if (!options && q.freeform !== true) return undefined;
  return {
    id: q.id,
    prompt: q.prompt,
    options,
    multi: options !== undefined && q.multi === true,
    allowOther: options !== undefined && q.allow_other === true,
    notes: options !== undefined && q.notes === true,
  };
}

function parseTaskUsage(v: unknown): TaskUsage | undefined {
  if (v === null || typeof v !== "object") return undefined;
  const u = v as Record<string, unknown>;
  return { tokens: num(u.tokens), toolUses: num(u.tool_uses), durationMs: num(u.duration_ms) };
}

function strArray(v: unknown): string[] {
  return Array.isArray(v) ? v.filter((x): x is string => typeof x === "string") : [];
}

function parseKitSurface(v: unknown): KitSurface | undefined {
  if (v === null || typeof v !== "object") return undefined;
  const k = v as Record<string, unknown>;
  const skills: SkillSurface[] = [];
  for (const raw of Array.isArray(k.skills) ? (k.skills as unknown[]) : []) {
    if (raw === null || typeof raw !== "object") continue;
    const s = raw as Record<string, unknown>;
    if (typeof s.name !== "string") continue;
    skills.push({
      name: s.name,
      engines: Array.isArray(s.engines) ? strArray(s.engines) : undefined,
    });
  }
  const mcp: McpSurface[] = [];
  for (const raw of Array.isArray(k.mcp) ? (k.mcp as unknown[]) : []) {
    if (raw === null || typeof raw !== "object") continue;
    const m = raw as Record<string, unknown>;
    if (typeof m.name !== "string") continue;
    mcp.push({
      name: m.name,
      transport: m.transport === "stdio" ? "stdio" : "http",
      url: typeof m.url === "string" ? m.url : undefined,
      command: typeof m.command === "string" ? m.command : undefined,
      egress: strArray(m.egress),
      header_keys: strArray(m.header_keys),
      env_keys: strArray(m.env_keys),
    });
  }
  return { skills, mcp, env_keys: strArray(k.env_keys) };
}

function parseQuestions(v: unknown): QuestionSpec[] {
  if (!Array.isArray(v)) return [];
  const out: QuestionSpec[] = [];
  for (const q of v) {
    const parsed = parseQuestion(q);
    if (parsed) out.push(parsed);
  }
  return out;
}

// A turn with `inputs` takes the pending inputs whose seqs it lists; a turn
// without it takes every input still pending for its agent. An injected
// steer's input enters consumed, but a turn listing its seq still claims
// it. `t.items` is the caller's fresh copy, so it is updated in place.
function consumePendingInputs(t: Timeline, agentId: string, listed?: number[]): void {
  const seqs = listed === undefined ? undefined : new Set(listed);
  for (let i = 0; i < t.items.length; i++) {
    const it = t.items[i];
    if (
      it &&
      it.kind === "input" &&
      it.agentId === agentId &&
      (seqs === undefined ? it.pending : seqs.has(it.seq))
    ) {
      t.items[i] = { ...it, pending: false };
    }
  }
}

// Closes the open question cards of the agents `pick` selects: nothing can
// answer them any more.
function closeQuestions(t: Timeline, pick: (agentId: string) => boolean): void {
  t.items = t.items.map((it) =>
    it.kind === "question" && !it.answered && pick(it.agentId) ? { ...it, expired: true } : it,
  );
}

export function applyEvent(prev: Timeline, ev: EventFrame): Timeline {
  // Replays and reconnect overlaps are deduped by seq: events apply at most once.
  if (ev.sid !== prev.sid || ev.seq <= prev.lastSeq) return prev;
  const t: Timeline = { ...prev, lastSeq: ev.seq, items: prev.items.slice() };
  const d = ev.data ?? {};
  const agentId = str(d.agent_id);
  const depth = t.agents[agentId]?.depth ?? 0;

  if (ev.type === "agent.steered") {
    t.steers = {
      ...t.steers,
      [agentId]: { text: str(d.text), injected: d.delivery === "injected" },
    };
  }

  switch (ev.type) {
    case "session.state": {
      t.state = str(d.state) as WireSessionState;
      if (t.state === "killed") closeQuestions(t, () => true);
      t.items.push({
        kind: "divider",
        seq: ev.seq,
        state: t.state,
        reason: d.reason === undefined ? undefined : str(d.reason),
      });
      break;
    }
    case "session.kit": {
      // folded state only; the header chip renders it
      const name = str(d.name);
      const surface = parseKitSurface(d.kit);
      if (name && surface) t.kit = { name, surface };
      break;
    }
    case "session.lineage": {
      // folded state only; the lineage banner renders it
      t.lineage = {
        parent: str(d.parent),
        seq: num(d.seq),
        mechanism: d.mechanism === undefined ? t.lineage?.mechanism : str(d.mechanism),
      };
      break;
    }
    case "session.forked": {
      // Folded state only; the branch marker renders at the anchor seq
      // the payload carries, not at this event's own position.
      t.forks = [...t.forks, { seq: ev.seq, anchorSeq: num(d.seq), session: str(d.session) }];
      break;
    }
    case "agent.started": {
      const info: AgentInfo = {
        engine: str(d.engine),
        model: d.model === undefined ? undefined : str(d.model),
        effort: d.effort === undefined ? undefined : str(d.effort),
        depth: num(d.depth),
        parentId: d.parent_id === undefined ? undefined : str(d.parent_id),
        source: asAgentSource(str(d.source)),
        name: d.name === undefined ? undefined : str(d.name),
        phaseIndex: typeof d.phase_index === "number" ? d.phase_index : undefined,
        phaseTitle: d.phase_title === undefined ? undefined : str(d.phase_title),
        status: "live",
        startedSeq: ev.seq,
      };
      if (!(agentId in t.agents)) t.agentOrder = [...t.agentOrder, agentId];
      t.agents = { ...t.agents, [agentId]: info };
      t.items.push({
        kind: "agent-start",
        seq: ev.seq,
        agentId,
        depth: info.depth,
        engine: info.engine,
        model: info.model ?? "",
        parentId: info.parentId,
      });
      break;
    }
    case "agent.model": {
      // the payload is the resulting (model, effort) binding, so an
      // absent effort means the binding carries none
      const info = t.agents[agentId];
      const effort = d.effort === undefined ? null : str(d.effort);
      if (info) {
        t.agents = { ...t.agents, [agentId]: { ...info, model: str(d.model), effort } };
      }
      break;
    }
    case "agent.engine": {
      // an engine rebind resolves the model too; agent.model never fires with it
      const info = t.agents[agentId];
      const engine = str(d.engine);
      const effort = d.effort === undefined ? null : str(d.effort);
      if (info) {
        t.agents = { ...t.agents, [agentId]: { ...info, engine, model: str(d.model), effort } };
      }
      t.items.push({
        kind: "engine-switch",
        seq: ev.seq,
        agentId,
        from: info && info.engine !== engine ? info.engine : undefined,
        engine,
        model: str(d.model),
        effort: effort ?? undefined,
      });
      break;
    }
    case "agent.model_diverged": {
      t.items.push({
        kind: "model-diverged",
        seq: ev.seq,
        agentId,
        requested: str(d.requested),
        served: str(d.served),
      });
      break;
    }
    case "agent.carry": {
      t.items.push({
        kind: "carry",
        seq: ev.seq,
        agentId,
        depth,
        engine: str(d.engine),
        tokens: num(d.tokens),
        budget: num(d.budget),
        window: num(d.window),
        fallback: d.fallback === true,
        elision: decodeElision(d.elision),
      });
      break;
    }
    case "agent.compacted": {
      t.items.push({
        kind: "compacted",
        seq: ev.seq,
        agentId,
        depth,
        tokensBefore: num(d.tokens_before),
        tokensAfter: num(d.tokens_after),
        window: num(d.window),
        trigger: typeof d.trigger === "string" ? d.trigger : undefined,
        elision: decodeElision(d.elision),
      });
      break;
    }
    case "agent.text": {
      const openIdx = t.openText[agentId];
      const open = openIdx === undefined ? undefined : (t.items[openIdx] as TextItem);
      if (d.final === false) {
        const lv = t.liveTurns[agentId];
        if (lv && lv.running) {
          t.liveTurns = {
            ...t.liveTurns,
            [agentId]: { ...lv, outputChars: lv.outputChars + str(d.text).length },
          };
        }
        if (open && openIdx !== undefined) {
          t.items[openIdx] = { ...open, text: open.text + str(d.text) };
        } else {
          t.openText = { ...t.openText, [agentId]: t.items.length };
          t.items.push({
            kind: "text",
            seq: ev.seq,
            agentId,
            depth,
            text: str(d.text),
            streaming: true,
          });
        }
      } else if (d.final === true) {
        // final:true carries the complete block; it REPLACES the accumulated
        // streaming deltas rather than appending to them.
        if (open && openIdx !== undefined) {
          t.items[openIdx] = { ...open, text: str(d.text), streaming: false };
          const rest = { ...t.openText };
          delete rest[agentId];
          t.openText = rest;
        } else {
          t.items.push({
            kind: "text",
            seq: ev.seq,
            agentId,
            depth,
            text: str(d.text),
            streaming: false,
          });
        }
      } else {
        t.items.push({
          kind: "text",
          seq: ev.seq,
          agentId,
          depth,
          text: str(d.text),
          streaming: false,
        });
      }
      break;
    }
    case "agent.reasoning": {
      t.items.push({ kind: "thinking", seq: ev.seq, agentId, depth, summary: str(d.summary) });
      break;
    }
    case "tool.started": {
      t.callIdx = { ...t.callIdx, [str(d.call_id)]: t.items.length };
      t.items.push({
        kind: "tool",
        seq: ev.seq,
        agentId,
        depth,
        callId: str(d.call_id),
        tool: str(d.tool),
        displayName: str(d.display_name) || undefined,
        args: d.args,
        output: "",
        done: false,
      });
      break;
    }
    case "tool.output": {
      const idx = t.callIdx[str(d.call_id)];
      const it = idx === undefined ? undefined : (t.items[idx] as ToolItem);
      if (it && idx !== undefined) {
        t.items[idx] = { ...it, output: it.output + str(d.chunk) };
      }
      break;
    }
    case "tool.finished": {
      const idx = t.callIdx[str(d.call_id)];
      const it = idx === undefined ? undefined : (t.items[idx] as ToolItem);
      if (it && idx !== undefined) {
        t.items[idx] = {
          ...it,
          done: true,
          ok: d.ok === true,
          result: d.result,
          error: d.error === undefined ? undefined : str(d.error),
        };
      }
      break;
    }
    case "task.update": {
      // Folded state only; the task strip renders from `tasks`, not the
      // item list.
      const taskId = str(d.task_id);
      const prevTask = t.tasks[taskId];
      const task: TaskInfo = {
        agentId: agentId || (prevTask?.agentId ?? ""),
        phase: asTaskPhase(str(d.phase)) ?? prevTask?.phase ?? "updated",
        callId: d.call_id === undefined ? prevTask?.callId : str(d.call_id),
        status: d.status === undefined ? prevTask?.status : str(d.status),
        description: d.description === undefined ? prevTask?.description : str(d.description),
        summary: d.summary === undefined ? prevTask?.summary : str(d.summary),
        usage: parseTaskUsage(d.usage) ?? prevTask?.usage,
        firstSeq: prevTask?.firstSeq ?? ev.seq,
        lastSeq: ev.seq,
      };
      if (!prevTask) t.taskOrder = [...t.taskOrder, taskId];
      t.tasks = { ...t.tasks, [taskId]: task };
      if (agentId) {
        const prevView = t.taskViews[agentId];
        t.taskViews = {
          ...t.taskViews,
          [agentId]: {
            status: d.status === undefined ? prevView?.status : str(d.status),
            summary: d.summary === undefined ? prevView?.summary : str(d.summary),
            usage: parseTaskUsage(d.usage) ?? prevView?.usage,
            lastSeq: ev.seq,
          },
        };
      }
      break;
    }
    case "tool.callback": {
      t.items.push({
        kind: "callback",
        seq: ev.seq,
        agentId,
        depth,
        callId: str(d.call_id),
        tool: str(d.tool),
        args: d.args,
      });
      break;
    }
    case "question.asked": {
      const questions = parseQuestions(d.questions);
      if (questions.length === 0) {
        // Backfilled frames from old logs carry flat fields instead of a
        // questions array and can no longer be answered; show the prompt
        // as a plain line instead of an answerable form.
        t.items.push({
          kind: "system",
          seq: ev.seq,
          sev: "dim",
          label: "question",
          text: str(d.prompt),
          isLog: false,
        });
        break;
      }
      t.items.push({
        kind: "question",
        seq: ev.seq,
        agentId,
        depth,
        questionId: str(d.question_id),
        questions,
        async: d.async === true,
        answered: false,
        expired: false,
      });
      break;
    }
    case "question.expired": {
      const questionId = str(d.question_id);
      const idx = t.items.findIndex((it) => it.kind === "question" && it.questionId === questionId);
      const it = t.items[idx];
      if (it?.kind === "question" && !it.answered) {
        t.items[idx] = { ...it, expired: true };
      }
      break;
    }
    case "approval.requested": {
      t.items.push({
        kind: "approval",
        seq: ev.seq,
        agentId,
        depth,
        approvalId: str(d.approval_id),
        op: str(d.op),
        args: d.args,
        decided: false,
      });
      break;
    }
    case "notify": {
      t.items.push({
        kind: "notify",
        seq: ev.seq,
        agentId,
        level: str(d.level),
        message: str(d.message),
      });
      break;
    }
    case "agent.input": {
      // Inputs enqueue; the turn.started that lists an input's seq, or the
      // agent's next one carrying neither `inputs` nor `nudge`, marks it
      // consumed.
      // Native nodes never emit turn.started - their inputs arrive already
      // consumed, as does an input injected into the running turn: one
      // flagged `injected`, or, in older logs, the one paired with the
      // agent's preceding injected agent.steered.
      const text = str(d.text);
      const steer = t.steers[agentId];
      if (steer !== undefined) {
        const rest = { ...t.steers };
        delete rest[agentId];
        t.steers = rest;
      }
      const injected =
        d.injected === true || (steer !== undefined && steer.injected && steer.text === text);
      const pending = t.agents[agentId]?.source !== "native" && !injected;
      t.items.push({ kind: "input", seq: ev.seq, agentId, depth, text, pending });
      break;
    }
    case "turn.started": {
      // a nudge turn consumes no input
      if (d.nudge !== true) {
        const listed = Array.isArray(d.inputs)
          ? d.inputs.filter((x): x is number => typeof x === "number")
          : undefined;
        consumePendingInputs(t, agentId, listed);
      }
      // a new turn begins: restart the live readout for this agent
      t.liveTurns = { ...t.liveTurns, [agentId]: { input: 0, outputChars: 0, running: true } };
      break;
    }
    case "turn.usage": {
      // exact input tokens, delivered as the response begins
      const lv = t.liveTurns[agentId] ?? { input: 0, outputChars: 0, running: true };
      t.liveTurns = { ...t.liveTurns, [agentId]: { ...lv, input: num(d.input_tokens) } };
      break;
    }
    case "turn.interrupted": {
      // an operator stopped this turn; the session settles to idle and the same
      // conversation resumes on the next message.
      t.items.push({ kind: "interrupted", seq: ev.seq, agentId });
      break;
    }
    case "session.profile": {
      t.profiles = { ...t.profiles, [str(d.engine)]: str(d.profile) };
      t.items.push({ kind: "profile", seq: ev.seq, engine: str(d.engine), profile: str(d.profile) });
      break;
    }
    case "login.prompt": {
      t.loginIdx = { ...t.loginIdx, [str(d.login_id)]: t.items.length };
      t.items.push({
        kind: "login",
        seq: ev.seq,
        loginId: str(d.login_id),
        engine: str(d.engine),
        profile: str(d.profile),
        url: d.url === undefined ? undefined : str(d.url),
        userCode: d.user_code === undefined ? undefined : str(d.user_code),
        instructions: str(d.instructions),
      });
      break;
    }
    case "login.done": {
      const idx = t.loginIdx[str(d.login_id)];
      const it = idx === undefined ? undefined : (t.items[idx] as LoginItem);
      const done = {
        ok: d.ok === true,
        detail: d.detail === undefined ? undefined : str(d.detail),
      };
      if (it && idx !== undefined) {
        t.items[idx] = { ...it, done };
      } else {
        t.items.push({
          kind: "system",
          seq: ev.seq,
          sev: done.ok ? "dim" : "error",
          label: "login",
          text: done.ok ? "login completed" : `login failed${done.detail ? `: ${done.detail}` : ""}`,
          isLog: false,
        });
      }
      break;
    }
    case "agent.finished": {
      const info = t.agents[agentId];
      const status = asAgentEndStatus(str(d.status));
      if (info) {
        t.agents = {
          ...t.agents,
          [agentId]: {
            ...info,
            status: status ?? info.status,
            endMessage: d.message === undefined ? info.endMessage : str(d.message),
            finishedSeq: ev.seq,
          },
        };
      }
      t.items.push({
        kind: "agent-end",
        seq: ev.seq,
        agentId,
        depth,
        status: str(d.status),
        message: d.message === undefined ? undefined : str(d.message),
      });
      if (status === "killed" || status === "cap-exceeded") {
        closeQuestions(t, (owner) => owner === agentId);
      }
      break;
    }
    case "session.result": {
      const item: Item = {
        kind: "result",
        seq: ev.seq,
        text: str(d.text),
        structured: d.structured,
      };
      if (t.resultIdx >= 0 && t.items[t.resultIdx]?.kind === "result") {
        t.items[t.resultIdx] = item;
      } else {
        t.resultIdx = t.items.length;
        t.items.push(item);
      }
      break;
    }
    case "usage": {
      const input = num(d.input_tokens);
      const output = num(d.output_tokens);
      const cost = typeof d.cost_usd === "number" ? d.cost_usd : undefined;
      t.totals = {
        input: t.totals.input + input,
        output: t.totals.output + output,
        cost: t.totals.cost + (cost ?? 0),
      };
      // turn ended: snap output from the chars/4 estimate to the exact count and
      // mark the turn done. Input stays as turn.usage set it (the full uploaded
      // input); only fall back to this event's billed-delta input if turn.usage
      // never landed a value.
      const lv = t.liveTurns[agentId];
      if (lv) {
        t.liveTurns = {
          ...t.liveTurns,
          [agentId]: { ...lv, input: lv.input || input, outputExact: output, running: false },
        };
      }
      t.items.push({ kind: "usage", seq: ev.seq, agentId, depth, input, output, cost });
      break;
    }
    case "context.usage": {
      t.context = { tokens: num(d.tokens), window: num(d.window), ceiling: num(d.ceiling) };
      break;
    }
    case "rate.limited": {
      const action = str(d.action);
      const reset = d.reset_at === undefined ? "" : ` (resets ${str(d.reset_at)})`;
      t.items.push({
        kind: "system",
        seq: ev.seq,
        sev: action === "failing" ? "error" : "warn",
        label: "rate limit",
        text: `${str(d.engine)}/${str(d.profile)} rate limited: ${action}${reset}`,
        isLog: false,
      });
      break;
    }
    case "engine.retrying":
    case "engine.died":
    case "engine.resumed": {
      const what = ev.type.slice("engine.".length);
      const attempt = d.attempt === undefined ? "" : ` (attempt ${num(d.attempt)})`;
      const detail = d.detail === undefined ? "" : `: ${str(d.detail)}`;
      t.items.push({
        kind: "system",
        seq: ev.seq,
        sev: ev.type === "engine.died" ? "error" : "dim",
        label: "engine",
        text: `${what}${attempt}${detail}`,
        isLog: false,
      });
      break;
    }
    case "lock.conflict": {
      t.items.push({
        kind: "system",
        seq: ev.seq,
        sev: "warn",
        label: "lock",
        text: `conflict on ${str(d.path)} (held by ${str(d.holder_agent)})`,
        isLog: false,
      });
      break;
    }
    case "log": {
      const level = str(d.level);
      const sev = level === "error" ? "error" : level === "warn" ? "warn" : "dim";
      t.items.push({
        kind: "system",
        seq: ev.seq,
        sev,
        label: level || "log",
        text: str(d.message),
        isLog: true,
      });
      break;
    }
    default: {
      t.items.push({ kind: "unknown", seq: ev.seq, type: ev.type, data: ev.data });
      break;
    }
  }
  return t;
}

// Interleaves the session's branch markers into an item list: each
// marker sits just after the last item at or before its anchor seq -
// the fork point in this session's history.
export function withForkMarks(t: Timeline, items: Item[]): Item[] {
  if (t.forks.length === 0) return items;
  const marks = [...t.forks].sort((a, b) => a.anchorSeq - b.anchorSeq || a.seq - b.seq);
  const out: Item[] = [];
  let next = 0;
  for (const it of items) {
    while (next < marks.length) {
      const m = marks[next];
      if (!m || m.anchorSeq >= it.seq) break;
      out.push({ kind: "forked", seq: m.seq, anchorSeq: m.anchorSeq, session: m.session });
      next++;
    }
    out.push(it);
  }
  for (; next < marks.length; next++) {
    const m = marks[next];
    if (m) out.push({ kind: "forked", seq: m.seq, anchorSeq: m.anchorSeq, session: m.session });
  }
  return out;
}

// The ids of an agent's children (the roots for undefined), in
// first-appearance order.
export function agentChildren(t: Timeline, parentId: string | undefined): string[] {
  return t.agentOrder.filter((id) => t.agents[id]?.parentId === parentId);
}

// The items attributed to one agent, in timeline order.
export function agentItems(t: Timeline, agentId: string): Item[] {
  return t.items.filter((it) => "agentId" in it && it.agentId === agentId);
}

// The ancestor chain from the root down to the agent, both inclusive;
// cycles and missing parents end the walk.
export function agentPath(t: Timeline, agentId: string): string[] {
  const path: string[] = [];
  let cur: string | undefined = agentId;
  while (cur !== undefined && !path.includes(cur)) {
    path.unshift(cur);
    cur = t.agents[cur]?.parentId;
  }
  return path;
}

// A task's settled/running read, on the wire's best-effort terms: a
// terminal status may ride an updated, and a finished phase may never
// arrive, so status strings and the phase both count as evidence.
export type TaskState = "running" | "done" | "failed";

const TASK_FAILED: ReadonlySet<string> = new Set(["failed", "error", "stopped", "killed", "cancelled"]);
const TASK_DONE: ReadonlySet<string> = new Set(["completed", "done", "success"]);

export function taskState(task: TaskInfo): TaskState {
  const s = task.status?.toLowerCase();
  if (s !== undefined && TASK_FAILED.has(s)) return "failed";
  if (task.phase === "finished" || (s !== undefined && TASK_DONE.has(s))) return "done";
  return "running";
}

// The tasks whose latest update attributed them to the agent, in
// first-update order.
export function agentTasks(t: Timeline, agentId: string): { id: string; task: TaskInfo }[] {
  const out: { id: string; task: TaskInfo }[] = [];
  for (const id of t.taskOrder) {
    const task = t.tasks[id];
    if (task && task.agentId === agentId) out.push({ id, task });
  }
  return out;
}

// One phase of a workflow run and the child agents running it.
export interface WorkflowPhase {
  index?: number;
  title?: string;
  agentIds: string[];
}

export interface WorkflowRun {
  // the run node's agent id
  runId: string;
  phases: WorkflowPhase[];
}

// The workflow runs of a session's agent tree: a native node with
// phase-tagged native children is a run, its children grouped by phase.
// Phases order by index (index-less ones after, by first appearance);
// agents within a phase keep first-appearance order.
export function workflowRuns(t: Timeline): WorkflowRun[] {
  const runs: WorkflowRun[] = [];
  for (const runId of t.agentOrder) {
    if (t.agents[runId]?.source !== "native") continue;
    const phases: WorkflowPhase[] = [];
    for (const id of t.agentOrder) {
      const a = t.agents[id];
      if (!a || a.parentId !== runId || a.source !== "native") continue;
      if (a.phaseIndex === undefined && a.phaseTitle === undefined) continue;
      const phase = phases.find((p) => p.index === a.phaseIndex && p.title === a.phaseTitle);
      if (phase) phase.agentIds.push(id);
      else phases.push({ index: a.phaseIndex, title: a.phaseTitle, agentIds: [id] });
    }
    if (phases.length === 0) continue;
    phases.sort((x, y) => (x.index ?? Infinity) - (y.index ?? Infinity));
    runs.push({ runId, phases });
  }
  return runs;
}

export type Screen = "connect" | "boot" | "accounts" | "setup" | "sessions" | "session";

export interface LoginFlow {
  loginId: string;
  engine: EngineId;
  profile: string;
  url?: string;
  userCode?: string;
  instructions: string;
  attempt: number;
  busy: boolean;
  invalid: boolean;
  done?: { ok: boolean; detail?: string };
  error?: string;
}

export interface AppState {
  screen: Screen;
  // why the last connection attempt ended; the key itself never enters
  // the store
  connectError?: string;
  profiles: Record<EngineId, EngineProfile[]>;
  drafts: Record<EngineId, string[]>;
  accountsError?: string;
  // `engine/name` of the account an operation is running on
  accountBusy?: string;
  loginFlow?: LoginFlow;
  image?: ImageStatus;
  imageBusy?: "build" | "fetch";
  imageError?: string;
  sessions: SessionSummary[];
  sessionsError?: string;
  // the egress policy each session was created with; the wire does not
  // report it back, so it is known only for sessions this page created
  sessionEgress: Record<string, EgressPolicy>;
  // kit.list rows for the session form's picker; undefined until
  // fetched, null when the daemon does not serve kit.list and the form
  // falls back to free-text entry
  kits?: KitRow[] | null;
  // live model lists keyed by `engine/profile`, cached for the page's
  // lifetime; null remembers a failed fetch so the form stays free-text
  modelLists: Record<string, ModelChoice[] | null>;
  createBusy: boolean;
  createError?: string;
  active?: string;
  // seeds the composer of a just-opened fork with the message being
  // edited; consumed by the composer on mount
  composerPrefill?: { sid: string; text: string };
  timelines: Record<string, Timeline>;
  wsStatus: "idle" | "connecting" | "open" | "down";
  sendError?: string;
  showSystem: boolean;
}

let state: AppState = {
  screen: "connect",
  profiles: perEngine(() => []),
  drafts: perEngine(() => []),
  sessions: [],
  sessionEgress: {},
  modelLists: {},
  createBusy: false,
  timelines: {},
  wsStatus: "idle",
  showSystem: false,
};

const listeners = new Set<() => void>();

export function getState(): AppState {
  return state;
}

export function update(fn: (s: AppState) => AppState): void {
  state = fn(state);
  for (const l of listeners) l();
}

export function patch(p: Partial<AppState>): void {
  update((s) => ({ ...s, ...p }));
}

function applyLoginFlow(flow: LoginFlow, ev: EventFrame): LoginFlow {
  const d = ev.data ?? {};
  if (ev.type === "login.prompt") {
    return {
      ...flow,
      loginId: str(d.login_id),
      // a repeat prompt means the submitted code was rejected and the previous url is dead
      invalid: flow.attempt > 0,
      attempt: flow.attempt + 1,
      url: d.url === undefined ? undefined : str(d.url),
      userCode: d.user_code === undefined ? undefined : str(d.user_code),
      instructions: str(d.instructions),
      busy: false,
      error: undefined,
    };
  }
  return {
    ...flow,
    busy: false,
    done: { ok: d.ok === true, detail: d.detail === undefined ? undefined : str(d.detail) },
  };
}

export function dispatchEvent(ev: EventFrame): void {
  update((s) => {
    // Web login flows arrive on synthetic l<n> stream ids; route them by
    // login_id to the open dialog, never into a session timeline.
    if (ev.type === "login.prompt" || ev.type === "login.done") {
      const f = s.loginFlow;
      const id = str(ev.data.login_id);
      // the first prompt can outrun the engine.login response that carries login_id
      const mine =
        f &&
        !f.done &&
        (f.loginId === id ||
          (f.loginId === "" &&
            ev.type === "login.prompt" &&
            str(ev.data.engine) === f.engine &&
            str(ev.data.profile) === f.profile));
      if (mine && f) return { ...s, loginFlow: applyLoginFlow(f, ev) };
    }
    // Frames for streams we never attached (e.g. login flows from other clients)
    // are dropped instead of growing phantom timelines.
    const prev = s.timelines[ev.sid];
    if (!prev) return s;
    const next = applyEvent(prev, ev);
    if (next === prev) return s;
    let sessions = s.sessions;
    if (ev.type === "session.state") {
      sessions = s.sessions.map((x) =>
        x.session === ev.sid ? { ...x, state: next.state } : x,
      );
    } else if (ev.type === "session.profile") {
      const engine = str(ev.data.engine);
      const profile = str(ev.data.profile);
      sessions = s.sessions.map((x) =>
        x.session === ev.sid ? { ...x, pins: { ...x.pins, [engine]: profile } } : x,
      );
    }
    return { ...s, sessions, timelines: { ...s.timelines, [ev.sid]: next } };
  });
}

export function updateItem(sid: string, pred: (it: Item) => boolean, fn: (it: Item) => Item): void {
  update((s) => {
    const t = s.timelines[sid];
    if (!t) return s;
    const idx = t.items.findIndex(pred);
    if (idx < 0) return s;
    const items = t.items.slice();
    const cur = items[idx];
    if (!cur) return s;
    items[idx] = fn(cur);
    return { ...s, timelines: { ...s.timelines, [sid]: { ...t, items } } };
  });
}

export function useAppState(): AppState {
  const [, force] = useReducer((c: number) => c + 1, 0);
  useEffect(() => {
    const l = () => force(0);
    listeners.add(l);
    // catch updates that landed between first render and subscription
    l();
    return () => {
      listeners.delete(l);
    };
  }, []);
  return state;
}
