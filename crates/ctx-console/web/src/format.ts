export function fmtTokens(n: number): string {
  if (n >= 1_000_000) return `${trim1(n / 1_000_000)}M`;
  if (n >= 1000) return `${trim1(n / 1000)}k`;
  return String(n);
}

function trim1(n: number): string {
  const s = n.toFixed(1);
  return s.endsWith(".0") ? s.slice(0, -2) : s;
}

export function fmtCost(usd: number): string {
  if (usd === 0) return "$0";
  if (usd < 1) return `$${usd.toFixed(4)}`;
  return `$${usd.toFixed(2)}`;
}

export function fmtDuration(ms: number): string {
  if (ms < 1000) return `${Math.round(ms)}ms`;
  const s = ms / 1000;
  if (s < 60) return `${trim1(s)}s`;
  return `${Math.floor(s / 60)}m ${Math.floor(s % 60)}s`;
}

export function fmtBytes(n: number): string {
  if (n >= 1024 * 1024 * 1024) return `${trim1(n / (1024 * 1024 * 1024))} GB`;
  if (n >= 1024 * 1024) return `${trim1(n / (1024 * 1024))} MB`;
  if (n >= 1024) return `${trim1(n / 1024)} kB`;
  return `${n} B`;
}

export function fmtAgo(epochSecs: number): string {
  const d = Math.max(0, Math.floor(Date.now() / 1000) - epochSecs);
  if (d < 60) return "just now";
  if (d < 3600) return `${Math.floor(d / 60)}m ago`;
  if (d < 86400) return `${Math.floor(d / 3600)}h ago`;
  if (d < 30 * 86400) return `${Math.floor(d / 86400)}d ago`;
  return new Date(epochSecs * 1000).toISOString().slice(0, 10);
}

export function prettyJson(v: unknown): string {
  try {
    return JSON.stringify(v, null, 2) ?? String(v);
  } catch {
    return String(v);
  }
}

export function compactJson(v: unknown): string {
  try {
    return JSON.stringify(v) ?? String(v);
  } catch {
    return String(v);
  }
}

export function argsCommand(args: unknown): string | undefined {
  if (typeof args === "object" && args !== null) {
    const cmd = (args as Record<string, unknown>).command;
    if (typeof cmd === "string") return cmd;
  }
  return undefined;
}

export function argsPaths(args: unknown): string[] {
  if (typeof args !== "object" || args === null) return [];
  const rec = args as Record<string, unknown>;
  const out: string[] = [];
  for (const key of ["path", "file_path", "file", "dir", "cwd", "workspace"]) {
    const v = rec[key];
    if (typeof v === "string") out.push(v);
  }
  const paths = rec.paths;
  if (Array.isArray(paths)) {
    for (const p of paths) if (typeof p === "string") out.push(p);
  }
  return out;
}

export function ordinal(n: number): string {
  const mod100 = n % 100;
  if (mod100 >= 11 && mod100 <= 13) return `${n}th`;
  switch (n % 10) {
    case 1:
      return `${n}st`;
    case 2:
      return `${n}nd`;
    case 3:
      return `${n}rd`;
    default:
      return `${n}th`;
  }
}

const MONTHS = [
  "Jan",
  "Feb",
  "Mar",
  "Apr",
  "May",
  "Jun",
  "Jul",
  "Aug",
  "Sep",
  "Oct",
  "Nov",
  "Dec",
] as const;

// "Mar 15, 2027" from an RFC 3339 instant, in UTC; undefined when
// unparseable
export function fmtDateUtc(rfc3339: string): string | undefined {
  const d = new Date(rfc3339);
  if (Number.isNaN(d.getTime())) return undefined;
  return `${MONTHS[d.getUTCMonth()]} ${d.getUTCDate()}, ${d.getUTCFullYear()}`;
}

// the day of month of an RFC 3339 instant, in UTC
export function utcDayOfMonth(rfc3339: string): number | undefined {
  const d = new Date(rfc3339);
  return Number.isNaN(d.getTime()) ? undefined : d.getUTCDate();
}
