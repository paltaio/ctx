import { useEffect, useState } from "preact/hooks";
import { fetchAccountQuota } from "../actions";
import type { AccountQuota } from "../actions";
import type { EngineId, QuotaWindow } from "../engines";
import { engineMeta } from "../engines";
import type { EgressPolicy, KitSurface, McpSurface, WireSessionState } from "../wire";
import { fmtTokens } from "../format";

const STATE_LABEL: Record<WireSessionState, string> = {
  created: "created",
  running: "running",
  waiting_input: "waiting for input",
  suspended: "suspended",
  orphaned: "orphaned",
  completed: "completed",
  failed: "failed",
  killed: "killed",
};

export function StateChip({ state }: { state: WireSessionState }) {
  return (
    <span class={`chip chip-${state}`}>
      <span class="chip-dot" aria-hidden="true" />
      {STATE_LABEL[state] ?? state}
    </span>
  );
}

export function Spinner() {
  return <span class="spinner" role="status" aria-label="working" />;
}

export function ContextGauge({
  tokens,
  window: win,
  ceiling,
}: {
  tokens: number;
  window: number;
  ceiling: number;
}) {
  const max = ceiling > 0 ? ceiling : win;
  const frac = max > 0 ? Math.min(tokens / max, 1) : 0;
  const level = frac >= 0.9 ? "hot" : frac >= 0.7 ? "warm" : "ok";
  return (
    <span class="gauge" title={`context: ${tokens} of ${ceiling} tokens (window ${win})`}>
      <span class={`gauge-bar gauge-${level}`}>
        <span class="gauge-fill" style={{ width: `${(frac * 100).toFixed(1)}%` }} />
      </span>
      <span class="gauge-text num">
        {fmtTokens(tokens)} / {fmtTokens(ceiling)}
      </span>
    </span>
  );
}

export function TurnMeter({
  input,
  output,
  running,
}: {
  input: number;
  output: number;
  running: boolean;
}) {
  return (
    <span
      class={`turn-meter${running ? " turn-meter-live" : ""}`}
      aria-label={`${running ? "current" : "last"} turn: ${input} tokens in, ${output} tokens out`}
      title={
        running
          ? "current turn - input tokens and live output estimate"
          : "last turn - exact input and output tokens"
      }
    >
      <span class="turn-meter-dot" aria-hidden="true" />
      <span class="turn-meter-label">turn</span>
      <span class="turn-meter-io">
        <span class="turn-meter-arrow" aria-hidden="true">
          {"↑"}
        </span>
        <span class="num turn-meter-val turn-meter-in">{fmtTokens(input)}</span>
      </span>
      <span class="turn-meter-io">
        <span class="turn-meter-arrow" aria-hidden="true">
          {"↓"}
        </span>
        <span class="num turn-meter-val turn-meter-out">{fmtTokens(output)}</span>
      </span>
    </span>
  );
}

// How often the popover's age label re-renders between fetches.
const QUOTA_AGE_TICK_MS = 30_000;

// The age of the displayed report, from the server's fetch time.
function fmtAge(fetchedAt: number, now: number): string {
  const mins = Math.floor((now - fetchedAt) / 60_000);
  if (mins < 1) return "just now";
  if (mins < 60) return `${mins}m ago`;
  return `${Math.floor(mins / 60)}h ago`;
}

// A countdown with the local clock time for near resets and the weekday
// for far ones; recomputed only on chip re-render (the one-minute
// refresh), so it can lag up to that long.
function fmtReset(resetsAt: string): string | undefined {
  const at = new Date(resetsAt);
  if (Number.isNaN(at.getTime())) return undefined;
  const diff = at.getTime() - Date.now();
  if (diff <= 60_000) return "resets soon";
  const mins = Math.round(diff / 60_000);
  if (mins < 60) return `resets in ${mins}m`;
  const hours = Math.floor(mins / 60);
  if (hours < 48) {
    const rem = mins % 60;
    const clock = at.toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" });
    return `resets in ${hours}h${rem ? ` ${rem}m` : ""} (${clock})`;
  }
  const days = Math.round(hours / 24);
  const when = at.toLocaleString(undefined, {
    weekday: "short",
    hour: "numeric",
    minute: "2-digit",
  });
  return `resets in ${days}d (${when})`;
}

function quotaTitle(windows: QuotaWindow[]): string {
  const parts = windows
    .map((w) => {
      const reset = w.resetsAt ? fmtReset(w.resetsAt) : undefined;
      return reset ? `${w.label} ${reset}` : undefined;
    })
    .filter(Boolean);
  return ["account quota used", ...parts].join("; ");
}

export function QuotaChip({
  engine,
  profile,
  wsUp,
}: {
  engine: EngineId;
  profile: string;
  wsUp: boolean;
}) {
  const [quota, setQuota] = useState<AccountQuota | undefined>(undefined);
  const [now, setNow] = useState(() => Date.now());

  useEffect(() => {
    if (!profile || !wsUp) return;
    let live = true;
    // A fetch that produced nothing keeps the last reading on screen;
    // the popover's age label says how old it is.
    const load = () =>
      void fetchAccountQuota(engine, profile).then((q) => {
        if (live && q) setQuota(q);
      });
    load();
    // the chip re-reads on the engine's cadence; engines without one
    // read once per mount
    const refresh = engineMeta(engine).quotaRefreshMs;
    const timer = refresh === undefined ? undefined : setInterval(load, refresh);
    return () => {
      live = false;
      if (timer !== undefined) clearInterval(timer);
    };
  }, [engine, profile, wsUp]);

  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), QUOTA_AGE_TICK_MS);
    return () => clearInterval(timer);
  }, []);

  if (!quota) return null;
  if (quota.stale) {
    return (
      <span class="quota-chip-wrap">
        <span
          class="quota-chip quota-stale"
          tabIndex={0}
          aria-label="account quota unavailable; the access token is stale"
        >
          quota: token stale
        </span>
        <div class="quota-pop" role="tooltip">
          <div class="quota-pop-title">account quota</div>
          <p class="quota-pop-note">
            The account's access token is stale. It renews when the account runs a turn or logs
            in again.
          </p>
        </div>
      </span>
    );
  }
  const text = quota.windows.map((w) => `${w.label} ${Math.round(w.percent)}%`).join(" · ");
  const worst = Math.max(...quota.windows.map((w) => w.percent));
  const sev = worst >= 95 ? " quota-err" : worst >= 80 ? " quota-warn" : "";
  return (
    <span class="quota-chip-wrap">
      <span class={`quota-chip num${sev}`} tabIndex={0} aria-label={quotaTitle(quota.windows)}>
        {text}
      </span>
      <div class="quota-pop" role="tooltip">
        <div class="quota-pop-title">account quota</div>
        {quota.windows.map((w) => {
          const level = w.percent >= 95 ? "quota-bar-err" : w.percent >= 80 ? "quota-bar-warn" : "";
          const reset = w.resetsAt ? fmtReset(w.resetsAt) : undefined;
          return (
            <div class="quota-pop-row" key={w.label}>
              <div class="quota-pop-head">
                <span class="quota-pop-label mono">{w.label}</span>
                <span class="quota-pop-pct num">{Math.round(w.percent)}%</span>
              </div>
              <span class="quota-bar">
                <span
                  class={`quota-bar-fill ${level}`}
                  style={{ width: `${Math.min(w.percent, 100)}%` }}
                />
              </span>
              {reset && <div class="quota-pop-reset">{reset}</div>}
            </div>
          );
        })}
        {quota.fetchedAt !== undefined && (
          <div class="quota-pop-age">fetched {fmtAge(quota.fetchedAt, now)}</div>
        )}
      </div>
    </span>
  );
}

function EgressEntries({ label, entries }: { label: string; entries: string[] }) {
  if (entries.length === 0) return null;
  return (
    <div class="quota-pop-row">
      <div class="quota-pop-head">
        <span class="quota-pop-label mono">{label}</span>
      </div>
      {entries.map((e) => (
        <div class="mono egress-entry" key={e}>
          {e}
        </div>
      ))}
    </div>
  );
}

// The egress policy the session was created with, read-only. The wire
// does not report a session's policy back, so the chip shows the create
// request; entries configured on the server and the engine's provider
// domains also apply.
export function EgressChip({ policy }: { policy: EgressPolicy }) {
  const mode = policy.mode ?? "default";
  return (
    <span class="quota-chip-wrap">
      <span class="quota-chip" tabIndex={0} aria-label={`egress policy: ${mode} mode`}>
        egress {mode}
      </span>
      <div class="quota-pop" role="tooltip">
        <div class="quota-pop-title">egress policy</div>
        <div class="quota-pop-row">
          <div class="quota-pop-head">
            <span class="quota-pop-label mono">mode</span>
            <span class="quota-pop-pct mono">{mode}</span>
          </div>
        </div>
        <EgressEntries label="allow" entries={policy.allow} />
        <EgressEntries label="deny" entries={policy.deny} />
        <p class="quota-pop-note">
          As requested when the session was created. Hosts allowed or denied by the server
          configuration and the engine's provider domains also apply.
        </p>
      </div>
    </span>
  );
}

// One MCP server's popover line: endpoint, egress, and key names, with
// header and env values redacted to keys server-side.
function McpLine({ server }: { server: McpSurface }) {
  const endpoint = server.url ?? server.command;
  const keyed: string[] = [];
  if (server.egress?.length) keyed.push(`egress ${server.egress.join(", ")}`);
  if (server.header_keys?.length) keyed.push(`headers ${server.header_keys.join(", ")}`);
  if (server.env_keys?.length) keyed.push(`env ${server.env_keys.join(", ")}`);
  return (
    <div class="mono egress-entry">
      {server.name} ({server.transport}
      {endpoint ? ` ${endpoint}` : ""})
      {keyed.length > 0 && <div class="kit-pop-detail">{keyed.join(" · ")}</div>}
    </div>
  );
}

// The kit a session runs under. With a surface (the session.kit event's
// create-time snapshot) the popover lists its capabilities; without one
// (sessions whose logs predate the event) only the name shows.
export function KitChip({ name, surface }: { name: string; surface?: KitSurface }) {
  const envKeys = surface?.env_keys ?? [];
  return (
    <span class="quota-chip-wrap">
      <span class="quota-chip" tabIndex={0} aria-label={`kit ${name}`}>
        kit <span class="mono">{name}</span>
      </span>
      <div class="quota-pop" role="tooltip">
        <div class="quota-pop-title">kit</div>
        <div class="quota-pop-row">
          <span class="mono egress-entry">{name}</span>
        </div>
        {surface ? (
          <>
            {surface.skills.length > 0 && (
              <div class="quota-pop-row">
                <div class="quota-pop-head">
                  <span class="quota-pop-label mono">skills</span>
                </div>
                {surface.skills.map((s) => (
                  <div class="mono egress-entry" key={s.name}>
                    {s.name}
                    {s.engines ? ` (${s.engines.join(", ")})` : ""}
                  </div>
                ))}
              </div>
            )}
            {surface.mcp.length > 0 && (
              <div class="quota-pop-row">
                <div class="quota-pop-head">
                  <span class="quota-pop-label mono">mcp servers</span>
                </div>
                {surface.mcp.map((m) => (
                  <McpLine server={m} key={m.name} />
                ))}
              </div>
            )}
            {envKeys.length > 0 && (
              <div class="quota-pop-row">
                <div class="quota-pop-head">
                  <span class="quota-pop-label mono">env</span>
                </div>
                {envKeys.map((k) => (
                  <div class="mono egress-entry" key={k}>
                    {k}
                  </div>
                ))}
              </div>
            )}
            <div class="quota-pop-row">
              <div class="quota-pop-head">
                <span class="quota-pop-label mono">memory</span>
              </div>
              <div class="egress-entry">persistent, shared by the kit's sessions</div>
            </div>
            <p class="quota-pop-note">
              Resolved and snapshotted when the session was created; later edits to the kit
              directory do not change what this session runs under.
            </p>
          </>
        ) : (
          <p class="quota-pop-note">
            Named when the session was created; no capability snapshot is recorded for this
            session.
          </p>
        )}
      </div>
    </span>
  );
}

export function Wordmark({ cursor = false }: { cursor?: boolean }) {
  return (
    <span class="wordmark">
      <span class="wordmark-ctx">ctx</span> console
      {cursor && <span class="wordmark-cursor" aria-hidden="true" />}
    </span>
  );
}
