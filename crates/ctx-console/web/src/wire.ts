export interface RequestFrame {
  kind: "req";
  v: 1;
  id: string;
  type: string;
  data: unknown;
}

export interface ResponseOk {
  kind: "res";
  v: 1;
  id: string;
  ok: true;
  data: unknown;
}

export interface ResponseErr {
  kind: "res";
  v: 1;
  id: string;
  ok: false;
  error: { code: string; message: string };
}

export type Response = ResponseOk | ResponseErr;

export interface EventFrame {
  kind: "event";
  v: 1;
  sid: string;
  seq: number;
  type: string;
  data: Record<string, unknown>;
}

export type ServerFrame = Response | EventFrame;

// `turn.usage` event data: exact input tokens emitted as a turn's response begins.
export interface TurnUsageData {
  agent_id: string;
  input_tokens: number;
  output_tokens: number;
}

// `agent.model` event data: a send rebound the agent's model, effective at
// its next turn boundary.
export interface AgentModelData {
  agent_id: string;
  model: string;
}

export type WireSessionState =
  | "created"
  | "running"
  | "waiting_input"
  | "suspended"
  | "orphaned"
  | "completed"
  | "failed"
  | "killed";

export interface SessionSummary {
  session: string;
  state: WireSessionState;
  engine: string;
  pins?: Record<string, string>;
  // engine -> profile name from the session config
  profiles?: Record<string, string>;
}

export interface ImageStatus {
  image: { present: boolean; label?: string };
  engines: { engine: string; version?: string; present: boolean }[];
}

export interface LoginStatus {
  profile: string;
  logged_in: boolean;
  host_login_available: boolean;
}

export type ProfileAuthStatus = "authenticated" | "unauthenticated" | "expired";

export interface EngineProfile {
  name: string;
  status: ProfileAuthStatus;
}

export interface EngineStatus {
  engine: string;
  profiles: EngineProfile[];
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
}

export interface SessionInterruptData {
  session: string;
  // omitted stops every running turn in the session
  agent?: string;
}

export interface FileEntry {
  name: string;
  kind: "dir" | "file";
  size: number;
  mtime: number;
}

export interface FileListing {
  path: string;
  entries: FileEntry[];
}
