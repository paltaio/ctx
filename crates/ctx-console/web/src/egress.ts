// Client-side checks for egress allow/deny entries, shared by the
// session form and the kit builder. Anything subtler is the server's
// call and surfaces as its `invalid` error.

// Splits an egress field into entries; commas and whitespace both
// separate.
export function egressEntries(raw: string): string[] {
  return raw.split(/[\s,]+/).filter(Boolean);
}

// Checks one egress entry against the wire grammar: a bare host,
// `*.host`, either with `:port`, a bracketed IPv6 with an optional
// port, or a bare `*` in the allow list only.
function egressEntryError(entry: string, list: "allow" | "deny"): string | undefined {
  if (entry === "*") {
    return list === "deny" ? '"*" is not a valid deny entry.' : undefined;
  }
  if (entry.includes("://") || entry.includes("/")) {
    return `"${entry}" must be a bare host, not a URL.`;
  }
  let host = entry;
  if (host.startsWith("*.")) host = host.slice(2);
  if (host.includes("*")) {
    return `"${entry}" may use a wildcard only as a leading "*." label.`;
  }
  if (!host) return `"${entry}" is missing a host.`;
  let port: string | undefined;
  if (host.startsWith("[")) {
    const end = host.indexOf("]");
    if (end < 0) return `"${entry}" has an unclosed "[".`;
    const rest = host.slice(end + 1);
    if (rest.startsWith(":")) port = rest.slice(1);
    else if (rest) return `"${entry}" has text after the "]".`;
  } else if (host.split(":").length === 2) {
    // exactly one colon is host:port; more is a bare IPv6 literal
    const at = host.indexOf(":");
    if (at === 0) return `"${entry}" is missing a host.`;
    port = host.slice(at + 1);
  }
  if (port !== undefined && (!/^\d+$/.test(port) || Number(port) < 1 || Number(port) > 65535)) {
    return `"${entry}" needs a port between 1 and 65535.`;
  }
  return undefined;
}

// The first invalid entry's message, or undefined when all pass.
export function egressListError(raw: string, list: "allow" | "deny"): string | undefined {
  for (const entry of egressEntries(raw)) {
    const err = egressEntryError(entry, list);
    if (err) return err;
  }
  return undefined;
}
