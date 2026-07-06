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
