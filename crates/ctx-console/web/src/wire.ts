export interface RequestFrame {
  kind: "req";
  v: 3;
  id: string;
  type: string;
  data: unknown;
}

// Incoming frames carry `v: number`, not a literal: backfilled events
// replay with the stamp they were persisted under.
export interface ResponseOk {
  kind: "res";
  v: number;
  id: string;
  ok: true;
  data: unknown;
}

export interface ResponseErr {
  kind: "res";
  v: number;
  id: string;
  ok: false;
  error: { code: string; message: string };
}

export type Response = ResponseOk | ResponseErr;

export interface EventFrame {
  kind: "event";
  v: number;
  sid: string;
  seq: number;
  type: string;
  data: Record<string, unknown>;
}

export type ServerFrame = Response | EventFrame;

export type WireSessionState =
  | "created"
  | "running"
  | "waiting_input"
  | "suspended"
  | "orphaned"
  | "completed"
  | "failed"
  | "killed";

export const FINISHED_STATES: ReadonlySet<WireSessionState> = new Set([
  "completed",
  "failed",
  "killed",
]);

// Who brought an agent into being: the root and every ctx-driven spawn,
// or an engine-decided observe-only node.
export type AgentSource = "ctx" | "native";

export function asAgentSource(value: string): AgentSource {
  // frames persisted before the field existed carry no source
  return value === "native" ? "native" : "ctx";
}

// How an agent's conversation ended.
export type AgentEndStatus = "completed" | "failed" | "killed" | "cap-exceeded" | "orphaned";

const AGENT_END_STATUSES: ReadonlySet<string> = new Set([
  "completed",
  "failed",
  "killed",
  "cap-exceeded",
  "orphaned",
]);

export function asAgentEndStatus(value: string): AgentEndStatus | undefined {
  return AGENT_END_STATUSES.has(value) ? (value as AgentEndStatus) : undefined;
}

// A task's lifecycle phase: started, updated, or finished.
export type TaskPhase = "started" | "updated" | "finished";

export function asTaskPhase(value: string): TaskPhase | undefined {
  return value === "started" || value === "updated" || value === "finished" ? value : undefined;
}

// A fork's ancestry: the parent session, the boundary seq in the
// parent's log it continued from, and who took the fork.
export interface Lineage {
  parent: string;
  seq: number;
  initiator: string;
}

export function asLineage(v: unknown): Lineage | undefined {
  if (v === null || typeof v !== "object") return undefined;
  const l = v as Record<string, unknown>;
  if (typeof l.parent !== "string" || typeof l.seq !== "number") return undefined;
  return {
    parent: l.parent,
    seq: l.seq,
    initiator: typeof l.initiator === "string" ? l.initiator : "operator",
  };
}

// What a fork's workspace starts as: a new empty directory, or a clone
// of the parent's workspace at fork time.
export type ForkWorkspace = "fresh" | "copy";

// Successful `session.fork`: the new session, the resolved boundary seq
// in the parent's log, and the binding the fork starts under.
export interface SessionForkOk {
  session: string;
  seq: number;
  mechanism: string;
  engine: string;
  model: string;
}

export interface SessionSummary {
  session: string;
  state: WireSessionState;
  engine: string;
  pins?: Record<string, string>;
  // engine -> profile name from the session config
  profiles?: Record<string, string>;
  // the kit named at create; absent for kit-less sessions
  kit?: string;
  // present exactly for forks
  lineage?: Lineage;
}

// How an MCP server is reached.
export type McpTransport = "stdio" | "http";

// One skill on a kit's capability surface; `engines` absent means
// every engine that supports skills.
export interface SkillSurface {
  name: string;
  engines?: string[];
}

// One MCP server on the surface, redacted to its capability shape:
// header and env values never ride the wire, only their key names.
export interface McpSurface {
  name: string;
  transport: McpTransport;
  // scheme, host, port, and path only; http only
  url?: string;
  // stdio only
  command?: string;
  egress?: string[];
  header_keys?: string[];
  env_keys?: string[];
}

// A kit's redacted capability surface, the shape `kit.list` rows and
// the `session.kit` event both carry.
export interface KitSurface {
  skills: SkillSurface[];
  mcp: McpSurface[];
  env_keys?: string[];
}

// One `kit.list` row: exactly one of `kit` and `error` is present, and
// broken kits are listed with their failure, not omitted.
export interface KitRow {
  name: string;
  kit?: KitSurface;
  error?: string;
}

export interface ImageStatus {
  // stale: present but labeled something other than the version the
  // server expects; a rebuild is due
  image: { present: boolean; label?: string; stale: boolean };
  engines: { engine: string; version?: string; present: boolean }[];
}

export type EgressMode = "allowlist" | "open";

export function asEgressMode(value: string): EgressMode | undefined {
  return value === "allowlist" || value === "open" ? value : undefined;
}

// The egress policy sent on `session.create`. `mode` overrides the
// server default; `allow` and `deny` union with the server's configured
// lists, and provider domains are always allowed.
export interface EgressPolicy {
  mode?: EgressMode;
  allow: string[];
  deny: string[];
}

export type ProfileAuthStatus = "authenticated" | "unauthenticated" | "expired";

// How a profile authenticates its engine: `oauth` through credential
// files in the profile directory, `env` through its env var map alone.
export type ProfileKind = "oauth" | "env";

// One profile row in a `profile.list` response.
export interface ProfileSummary {
  engine: string;
  name: string;
  kind: ProfileKind;
}

export interface EngineProfile {
  name: string;
  status: ProfileAuthStatus;
  // merged from `profile.list`; `engine.status` rows carry no kind.
  // Absent when the list could not be fetched; treat as oauth.
  kind?: ProfileKind;
  // account identity fields, each present when the credential
  // artifacts name it; timestamps RFC 3339
  email?: string;
  plan?: string;
  // the paid-through instant: advances on renewal, freezes into the
  // end date after a cancellation - the two are indistinguishable
  paid_until?: string;
  subscribed_since?: string;
}

export interface EngineStatus {
  engine: string;
  profiles: EngineProfile[];
}

// One model row in an `engine.models` response.
export interface ModelChoice {
  id: string;
  display_name?: string;
}

// `engine.models` response: the models the provider offers the
// profile's account.
export interface EngineModels {
  engine: string;
  profile: string;
  models: ModelChoice[];
}

// `engine.usage` response: the provider's quota payload, unnormalized,
// plus when the server fetched it (unix milliseconds).
export interface EngineUsage {
  engine: string;
  profile: string;
  usage: Record<string, unknown>;
  fetched_at: number;
}

export interface SessionRunData {
  session: string;
  agent?: string;
  messages: string[];
  // rebinds the target agent's model at its next turn boundary
  model?: string;
  // rebinds the target agent's reasoning effort at the same boundary
  effort?: string;
  // rebinds the target agent's engine at the same boundary; the model
  // then resolves for the new engine
  engine?: string;
}

export interface SessionInterruptData {
  session: string;
  // omitted stops every running turn in the session
  agent?: string;
}

// One question's answer in a `question.answer` request: `selected`,
// `other`, and `notes` answer an option question; `text` answers a
// freeform question.
export interface QuestionAnswer {
  selected?: string[];
  other?: string;
  notes?: string;
  text?: string;
}

// The `answers` object of a `question.answer` request, keyed by question
// id; questions left unanswered are absent.
export type QuestionAnswers = Record<string, QuestionAnswer>;

// One `fs.list` entry, its RFC 3339 mtime already folded to unix
// seconds.
export interface FileEntry {
  name: string;
  kind: "dir" | "file" | "symlink" | "other";
  size: number;
  mtime: number;
}
