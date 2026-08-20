// The engines the console manages. Everything engine-specific in the
// frontend hangs off this table: adding an engine means adding an entry
// here (plus any payload parsing it needs).

export const ENGINE_IDS = ["claude", "codex", "grok", "opencode"] as const;

export type EngineId = (typeof ENGINE_IDS)[number];

export function asEngineId(value: string): EngineId | undefined {
  return (ENGINE_IDS as readonly string[]).includes(value)
    ? (value as EngineId)
    : undefined;
}

// Builds a fully-populated per-engine record.
export function perEngine<T>(make: (id: EngineId) => T): Record<EngineId, T> {
  const out = {} as Record<EngineId, T>;
  for (const id of ENGINE_IDS) out[id] = make(id);
  return out;
}

// One usage window parsed out of a provider quota payload.
export interface QuotaWindow {
  label: string;
  percent: number;
  resetsAt?: string;
}

interface EngineMeta {
  // wire method for `engine.login`; "env" marks an engine whose
  // accounts authenticate through env vars alone - `engine.login` is
  // never called, and the accounts UI offers the env editor instead of
  // a login dialog
  loginMethod: string;
  // present when the login prompt asks for a code pasted back into the
  // dialog; device-auth flows poll on their own and take no input
  codeEntry?: { label: string };
  // prefilled model for a new session; empty sends no model, leaving
  // the daemon's `[engines.<id>] default_model` config to resolve it
  defaultModel: string;
  // env keys prefilled as empty rows when the env editor opens on a
  // profile with no stored keys: the engine's auth surface
  authEnvKeys?: string[];
  // `engine.models` serves the account's live model list, so forms can
  // offer a picker instead of free-text entry
  liveModels?: boolean;
  // how often a displayed quota chip re-reads `engine.usage`; absent
  // means one read when the chip mounts
  quotaRefreshMs?: number;
  // reads the usage windows out of the engine's unnormalized
  // `engine.usage` payload; empty when the payload has none
  quotaWindows: (usage: Record<string, unknown>) => QuotaWindow[];
}

const ENGINE_META: Record<EngineId, EngineMeta> = {
  claude: {
    loginMethod: "oauth",
    codeEntry: { label: "Paste the code from Claude" },
    defaultModel: "haiku",
    liveModels: true,
    quotaRefreshMs: 5 * 60_000,
    quotaWindows: claudeQuotaWindows,
  },
  codex: {
    loginMethod: "device-auth",
    defaultModel: "gpt-5.6-luna",
    liveModels: true,
    quotaRefreshMs: 60_000,
    quotaWindows: codexQuotaWindows,
  },
  grok: {
    loginMethod: "device-auth",
    defaultModel: "grok-4.5",
    authEnvKeys: ["XAI_API_KEY"],
    // `engine.usage` is unsupported, so no chip ever has windows to show
    quotaWindows: () => [],
  },
  opencode: {
    loginMethod: "env",
    defaultModel: "openrouter/openai/gpt-4.1-nano",
    authEnvKeys: ["OPENROUTER_API_KEY"],
    // `engine.usage` is unsupported, so no chip ever has windows to show
    quotaWindows: () => [],
  },
};

export function engineMeta(id: EngineId): EngineMeta {
  return ENGINE_META[id];
}

// Whether the engine's accounts are env-kind only, with no sign-in
// flow to offer.
export function envOnly(id: EngineId): boolean {
  return engineMeta(id).loginMethod === "env";
}

const KIND_LABEL: Record<string, string> = { session: "5h", weekly_all: "7d" };

// Every limit entry gets a label without knowing the model list: the
// window base from its kind/group, plus the scoped model's display name
// when the entry carries one.
function windowLabel(entry: Record<string, unknown>): string {
  const kind = typeof entry.kind === "string" ? entry.kind : "";
  const group = typeof entry.group === "string" ? entry.group : "";
  const base =
    KIND_LABEL[kind] ??
    (group === "session" ? "5h" : group === "weekly" ? "7d" : kind || group || "limit");
  const scope = entry.scope as
    | { model?: { display_name?: unknown; id?: unknown }; surface?: unknown }
    | null
    | undefined;
  const model =
    scope && typeof scope.model?.display_name === "string"
      ? scope.model.display_name
      : scope && typeof scope.model?.id === "string"
        ? scope.model.id
        : undefined;
  return model ? `${base} ${model}` : base;
}

function limitWindows(limits: unknown): QuotaWindow[] {
  if (!Array.isArray(limits)) return [];
  const windows: QuotaWindow[] = [];
  for (const entry of limits) {
    if (!entry || typeof entry !== "object") continue;
    const e = entry as Record<string, unknown>;
    if (typeof e.percent !== "number") continue;
    windows.push({
      label: windowLabel(e),
      percent: e.percent,
      resetsAt: typeof e.resets_at === "string" ? e.resets_at : undefined,
    });
  }
  return windows;
}

// The older payload shape: flat `five_hour` / `seven_day` / `seven_day_*`
// objects, enumerated by key pattern rather than a known model list.
function flatWindows(usage: Record<string, unknown>): QuotaWindow[] {
  const windows: QuotaWindow[] = [];
  for (const [key, value] of Object.entries(usage)) {
    const label =
      key === "five_hour"
        ? "5h"
        : key === "seven_day"
          ? "7d"
          : key.startsWith("seven_day_")
            ? `7d ${key.slice("seven_day_".length).replace(/_/g, " ")}`
            : undefined;
    if (!label || !value || typeof value !== "object") continue;
    const v = value as { utilization?: unknown; resets_at?: unknown };
    if (typeof v.utilization !== "number") continue;
    windows.push({
      label,
      percent: v.utilization,
      resetsAt: typeof v.resets_at === "string" ? v.resets_at : undefined,
    });
  }
  return windows;
}

// Reads every usage window out of the claude payload: the structured
// limits array when present, the flat utilization fields as the fallback.
function claudeQuotaWindows(usage: Record<string, unknown>): QuotaWindow[] {
  const windows = limitWindows(usage.limits);
  return windows.length > 0 ? windows : flatWindows(usage);
}

function fmtWindowMins(mins: number): string {
  if (mins >= 1440) return `${Math.round(mins / 1440)}d`;
  if (mins >= 60) return `${Math.round(mins / 60)}h`;
  return `${mins}m`;
}

// resetsAt arrives as a unix timestamp; older payloads used seconds,
// newer ones milliseconds.
function unixToIso(at: number): string {
  return new Date(at < 1e12 ? at * 1000 : at).toISOString();
}

// Reads the primary/secondary rate-limit windows out of the codex
// payload: `rateLimits.{primary,secondary}` each carry usedPercent,
// windowDurationMins, and resetsAt.
function codexQuotaWindows(usage: Record<string, unknown>): QuotaWindow[] {
  const limits = usage.rateLimits;
  if (!limits || typeof limits !== "object") return [];
  const rec = limits as Record<string, unknown>;
  const windows: QuotaWindow[] = [];
  for (const key of ["primary", "secondary"] as const) {
    const value = rec[key];
    if (!value || typeof value !== "object") continue;
    const w = value as {
      usedPercent?: unknown;
      windowDurationMins?: unknown;
      resetsAt?: unknown;
    };
    if (typeof w.usedPercent !== "number") continue;
    windows.push({
      label: typeof w.windowDurationMins === "number" ? fmtWindowMins(w.windowDurationMins) : key,
      percent: w.usedPercent,
      resetsAt: typeof w.resetsAt === "number" ? unixToIso(w.resetsAt) : undefined,
    });
  }
  return windows;
}
