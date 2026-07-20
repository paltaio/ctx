import { useEffect, useRef, useState } from "preact/hooks";
import { createKit, message } from "../actions";
import type { KitDraft, KitMcpDraft, KitSkillDraft } from "../actions";
import { egressEntries, egressListError } from "../egress";
import { ENGINE_IDS } from "../engines";
import type { McpTransport } from "../wire";
import { Spinner } from "./bits";

// Mirrors the server-side kit grammar shared by kit, skill, and MCP
// server names.
const NAME_RE = /^[A-Za-z0-9_-]+$/;

function nameError(kind: string, name: string): string | undefined {
  if (!name) return `Give the ${kind} a name.`;
  if (!NAME_RE.test(name)) {
    return `The ${kind} name "${name}" is invalid: use letters, digits, "_" and "-" only.`;
  }
  return undefined;
}

interface KV {
  id: number;
  key: string;
  value: string;
}

interface SkillForm {
  id: number;
  name: string;
  engines: string[];
  text: string;
}

interface McpForm {
  id: number;
  name: string;
  transport: McpTransport;
  url: string;
  headers: KV[];
  command: string;
  args: string;
  env: KV[];
  egress: string;
}

// Folds key/value rows into a map; blank rows are dropped, half-filled
// or duplicate ones are errors.
function kvMap(rows: KV[], what: string): { map: Record<string, string> } | { error: string } {
  const map: Record<string, string> = {};
  for (const r of rows) {
    const key = r.key.trim();
    if (!key && !r.value) continue;
    if (!key) return { error: `Every ${what} needs a name.` };
    if (!r.value) return { error: `${what} ${key} needs a value.` };
    if (key in map) return { error: `${what} ${key} is set twice.` };
    map[key] = r.value;
  }
  return { map };
}

function KvRows({
  rows,
  what,
  busy,
  onChange,
}: {
  rows: KV[];
  what: string;
  busy: boolean;
  onChange: (rows: KV[]) => void;
}) {
  const nextId = useRef(1);
  const setRow = (id: number, patch: Partial<KV>) =>
    onChange(rows.map((r) => (r.id === id ? { ...r, ...patch } : r)));
  return (
    <div class="env-rows kit-kv-rows">
      {rows.map((r, i) => (
        <div class="env-row" key={r.id}>
          <label class="visually-hidden" for={`kit-kv-key-${what}-${r.id}`}>
            {what} {i + 1} name
          </label>
          <input
            id={`kit-kv-key-${what}-${r.id}`}
            class="input mono env-key"
            placeholder="NAME"
            autocomplete="off"
            spellcheck={false}
            value={r.key}
            disabled={busy}
            onInput={(e) => setRow(r.id, { key: (e.target as HTMLInputElement).value })}
          />
          <label class="visually-hidden" for={`kit-kv-val-${what}-${r.id}`}>
            {what} {i + 1} value
          </label>
          <input
            id={`kit-kv-val-${what}-${r.id}`}
            class="input mono env-val"
            placeholder="value"
            autocomplete="off"
            spellcheck={false}
            value={r.value}
            disabled={busy}
            onInput={(e) => setRow(r.id, { value: (e.target as HTMLInputElement).value })}
          />
          <button
            type="button"
            class="draft-remove"
            aria-label={`remove ${what} ${r.key || i + 1}`}
            disabled={busy}
            onClick={() => onChange(rows.filter((x) => x.id !== r.id))}
          >
            {"\u00D7"}
          </button>
        </div>
      ))}
      <div>
        <button
          type="button"
          class="btn btn-ghost btn-sm"
          disabled={busy}
          onClick={() => onChange([...rows, { id: nextId.current++, key: "", value: "" }])}
        >
          Add {what}
        </button>
      </div>
    </div>
  );
}

// Builds and posts a kit: name, prologue, skills (SKILL.md text per
// engine set), MCP servers with per-transport fields, and kit env.
// Server errors render verbatim; they carry names and paths, never
// header or env values.
export function KitDialog({
  onClose,
  onCreated,
}: {
  onClose: () => void;
  onCreated: (name: string) => void;
}) {
  const [name, setName] = useState("");
  const [prologue, setPrologue] = useState("");
  const [skills, setSkills] = useState<SkillForm[]>([]);
  const [mcps, setMcps] = useState<McpForm[]>([]);
  const [env, setEnv] = useState<KV[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | undefined>(undefined);
  const nextId = useRef(1);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !busy) onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose, busy]);

  const addSkill = () =>
    setSkills((s) => [...s, { id: nextId.current++, name: "", engines: [], text: "" }]);
  const setSkill = (id: number, patch: Partial<SkillForm>) =>
    setSkills((s) => s.map((x) => (x.id === id ? { ...x, ...patch } : x)));
  const addMcp = () =>
    setMcps((m) => [
      ...m,
      {
        id: nextId.current++,
        name: "",
        transport: "http",
        url: "",
        headers: [],
        command: "",
        args: "",
        env: [],
        egress: "",
      },
    ]);
  const setMcp = (id: number, patch: Partial<McpForm>) =>
    setMcps((m) => m.map((x) => (x.id === id ? { ...x, ...patch } : x)));

  // Client-side checks mirror the cheap server rules; everything else
  // is the server's call and its message renders verbatim.
  const build = (): KitDraft | { error: string } => {
    const kitName = name.trim();
    const bad = nameError("kit", kitName);
    if (bad) return { error: bad };
    const skillDrafts: KitSkillDraft[] = [];
    const seenSkills = new Set<string>();
    for (const s of skills) {
      const skillName = s.name.trim();
      const bad = nameError("skill", skillName);
      if (bad) return { error: bad };
      if (seenSkills.has(skillName)) return { error: `Skill ${skillName} is listed twice.` };
      seenSkills.add(skillName);
      if (!s.text.trim()) return { error: `Skill ${skillName} needs SKILL.md content.` };
      skillDrafts.push({
        name: skillName,
        engines: s.engines.length > 0 ? s.engines : undefined,
        files: [{ path: "SKILL.md", content: s.text }],
      });
    }
    const mcpDrafts: KitMcpDraft[] = [];
    const seenMcps = new Set<string>();
    for (const m of mcps) {
      const mcpName = m.name.trim();
      const bad = nameError("MCP server", mcpName);
      if (bad) return { error: bad };
      if (seenMcps.has(mcpName)) return { error: `MCP server ${mcpName} is listed twice.` };
      seenMcps.add(mcpName);
      const badEgress = egressListError(m.egress, "allow");
      if (badEgress) return { error: `MCP server ${mcpName}: ${badEgress}` };
      const egress = egressEntries(m.egress);
      if (m.transport === "http") {
        if (!m.url.trim()) return { error: `MCP server ${mcpName} needs a URL.` };
        const headers = kvMap(m.headers, "header");
        if ("error" in headers) return { error: `MCP server ${mcpName}: ${headers.error}` };
        mcpDrafts.push({
          name: mcpName,
          transport: "http",
          url: m.url.trim(),
          headers: Object.keys(headers.map).length > 0 ? headers.map : undefined,
          egress: egress.length > 0 ? egress : undefined,
        });
      } else {
        if (!m.command.trim()) return { error: `MCP server ${mcpName} needs a command.` };
        const envMap = kvMap(m.env, "env var");
        if ("error" in envMap) return { error: `MCP server ${mcpName}: ${envMap.error}` };
        const args = m.args.split(/\s+/).filter(Boolean);
        mcpDrafts.push({
          name: mcpName,
          transport: "stdio",
          command: m.command.trim(),
          args: args.length > 0 ? args : undefined,
          env: Object.keys(envMap.map).length > 0 ? envMap.map : undefined,
          egress: egress.length > 0 ? egress : undefined,
        });
      }
    }
    const kitEnv = kvMap(env, "env var");
    if ("error" in kitEnv) return { error: kitEnv.error };
    return {
      name: kitName,
      prologue: prologue.trim() || undefined,
      env: Object.keys(kitEnv.map).length > 0 ? kitEnv.map : undefined,
      skills: skillDrafts.length > 0 ? skillDrafts : undefined,
      mcp: mcpDrafts.length > 0 ? mcpDrafts : undefined,
    };
  };

  const submit = (e: Event) => {
    e.preventDefault();
    if (busy) return;
    const draft = build();
    if ("error" in draft) {
      setError(draft.error);
      return;
    }
    setBusy(true);
    setError(undefined);
    createKit(draft)
      .then((err) => {
        setBusy(false);
        if (err) setError(err);
        else onCreated(draft.name);
      })
      .catch((err: unknown) => {
        setBusy(false);
        setError(message(err));
      });
  };

  return (
    <div
      class="modal-scrim"
      onClick={() => {
        if (!busy) onClose();
      }}
    >
      <div
        class="modal modal-kit"
        role="dialog"
        aria-modal="true"
        aria-label="new kit"
        onClick={(e) => e.stopPropagation()}
      >
        <div class="modal-head">
          <h2 class="modal-title">New kit</h2>
        </div>
        <p class="modal-sub">
          A kit bundles skills, MCP servers, and env vars that sessions opt into by name. Every
          kit also carries a persistent <span class="mono">memory/</span> directory shared by
          the sessions that use it.
        </p>
        <form class="env-form" onSubmit={submit}>
          <div class="field">
            <label for="kit-name">Name</label>
            <input
              id="kit-name"
              class="input mono"
              placeholder="research"
              autocomplete="off"
              spellcheck={false}
              value={name}
              disabled={busy}
              onInput={(e) => setName((e.target as HTMLInputElement).value)}
            />
          </div>
          <div class="field">
            <label for="kit-prologue">Prologue (optional, appended to the session prologue)</label>
            <textarea
              id="kit-prologue"
              class="input textarea mono"
              rows={2}
              value={prologue}
              disabled={busy}
              onInput={(e) => setPrologue((e.target as HTMLTextAreaElement).value)}
            />
          </div>

          <div class="kit-section">
            <div class="kit-section-head">
              <span class="kit-section-title">Skills</span>
              <button type="button" class="btn btn-ghost btn-sm" disabled={busy} onClick={addSkill}>
                Add skill
              </button>
            </div>
            {skills.map((s) => (
              <div class="kit-item" key={s.id}>
                <div class="kit-item-row">
                  <label class="visually-hidden" for={`skill-name-${s.id}`}>
                    skill name
                  </label>
                  <input
                    id={`skill-name-${s.id}`}
                    class="input mono"
                    placeholder="skill name"
                    autocomplete="off"
                    spellcheck={false}
                    value={s.name}
                    disabled={busy}
                    onInput={(e) => setSkill(s.id, { name: (e.target as HTMLInputElement).value })}
                  />
                  <span class="kit-engines">
                    {ENGINE_IDS.map((id) => (
                      <label key={id} title="none checked covers every engine that supports skills">
                        <input
                          type="checkbox"
                          checked={s.engines.includes(id)}
                          disabled={busy}
                          onChange={(e) =>
                            setSkill(s.id, {
                              engines: (e.target as HTMLInputElement).checked
                                ? [...s.engines, id]
                                : s.engines.filter((x) => x !== id),
                            })
                          }
                        />
                        {id}
                      </label>
                    ))}
                  </span>
                  <button
                    type="button"
                    class="draft-remove"
                    aria-label={`remove skill ${s.name || s.id}`}
                    disabled={busy}
                    onClick={() => setSkills((all) => all.filter((x) => x.id !== s.id))}
                  >
                    {"\u00D7"}
                  </button>
                </div>
                <label class="visually-hidden" for={`skill-text-${s.id}`}>
                  SKILL.md content
                </label>
                <textarea
                  id={`skill-text-${s.id}`}
                  class="input textarea mono"
                  rows={6}
                  placeholder="# SKILL.md"
                  value={s.text}
                  disabled={busy}
                  onInput={(e) => setSkill(s.id, { text: (e.target as HTMLTextAreaElement).value })}
                />
              </div>
            ))}
          </div>

          <div class="kit-section">
            <div class="kit-section-head">
              <span class="kit-section-title">MCP servers</span>
              <button type="button" class="btn btn-ghost btn-sm" disabled={busy} onClick={addMcp}>
                Add server
              </button>
            </div>
            {mcps.map((m) => (
              <div class="kit-item" key={m.id}>
                <div class="kit-item-row">
                  <label class="visually-hidden" for={`mcp-name-${m.id}`}>
                    server name
                  </label>
                  <input
                    id={`mcp-name-${m.id}`}
                    class="input mono"
                    placeholder="server name"
                    autocomplete="off"
                    spellcheck={false}
                    value={m.name}
                    disabled={busy}
                    onInput={(e) => setMcp(m.id, { name: (e.target as HTMLInputElement).value })}
                  />
                  <label class="visually-hidden" for={`mcp-transport-${m.id}`}>
                    transport
                  </label>
                  <select
                    id={`mcp-transport-${m.id}`}
                    class="input mono kit-transport"
                    value={m.transport}
                    disabled={busy}
                    onChange={(e) =>
                      setMcp(m.id, {
                        transport:
                          (e.target as HTMLSelectElement).value === "stdio" ? "stdio" : "http",
                      })
                    }
                  >
                    <option value="http">http</option>
                    <option value="stdio">stdio</option>
                  </select>
                  <button
                    type="button"
                    class="draft-remove"
                    aria-label={`remove server ${m.name || m.id}`}
                    disabled={busy}
                    onClick={() => setMcps((all) => all.filter((x) => x.id !== m.id))}
                  >
                    {"\u00D7"}
                  </button>
                </div>
                {m.transport === "http" ? (
                  <>
                    <div class="field">
                      <label for={`mcp-url-${m.id}`}>URL</label>
                      <input
                        id={`mcp-url-${m.id}`}
                        class="input mono"
                        placeholder="https://mcp.example.com/mcp"
                        autocomplete="off"
                        spellcheck={false}
                        value={m.url}
                        disabled={busy}
                        onInput={(e) => setMcp(m.id, { url: (e.target as HTMLInputElement).value })}
                      />
                    </div>
                    <div class="field">
                      <label>Headers (optional; values are written to the kit, never shown again)</label>
                      <KvRows
                        rows={m.headers}
                        what="header"
                        busy={busy}
                        onChange={(rows) => setMcp(m.id, { headers: rows })}
                      />
                    </div>
                  </>
                ) : (
                  <>
                    <div class="kit-item-row">
                      <div class="field field-grow">
                        <label for={`mcp-command-${m.id}`}>Command</label>
                        <input
                          id={`mcp-command-${m.id}`}
                          class="input mono"
                          placeholder="server-binary"
                          autocomplete="off"
                          spellcheck={false}
                          value={m.command}
                          disabled={busy}
                          onInput={(e) =>
                            setMcp(m.id, { command: (e.target as HTMLInputElement).value })
                          }
                        />
                      </div>
                      <div class="field field-grow">
                        <label for={`mcp-args-${m.id}`}>Arguments (optional)</label>
                        <input
                          id={`mcp-args-${m.id}`}
                          class="input mono"
                          placeholder="--flag value"
                          autocomplete="off"
                          spellcheck={false}
                          value={m.args}
                          disabled={busy}
                          onInput={(e) =>
                            setMcp(m.id, { args: (e.target as HTMLInputElement).value })
                          }
                        />
                      </div>
                    </div>
                    <div class="field">
                      <label>Env vars (optional; values are written to the kit, never shown again)</label>
                      <KvRows
                        rows={m.env}
                        what="env var"
                        busy={busy}
                        onChange={(rows) => setMcp(m.id, { env: rows })}
                      />
                    </div>
                  </>
                )}
                <div class="field">
                  <label for={`mcp-egress-${m.id}`}>Allowed hosts (optional)</label>
                  <input
                    id={`mcp-egress-${m.id}`}
                    class="input mono"
                    placeholder="mcp.example.com, *.example.org"
                    value={m.egress}
                    disabled={busy}
                    onInput={(e) => setMcp(m.id, { egress: (e.target as HTMLInputElement).value })}
                  />
                </div>
              </div>
            ))}
          </div>

          <div class="kit-section">
            <div class="kit-section-head">
              <span class="kit-section-title">Kit env vars</span>
            </div>
            <p class="kit-note">
              The lowest-precedence env layer of every session that uses the kit. Values are
              written to the kit and never shown again.
            </p>
            <KvRows rows={env} what="env var" busy={busy} onChange={setEnv} />
          </div>

          {error && <p class="form-error">{error}</p>}
          <div class="modal-actions">
            <button type="button" class="btn btn-ghost" disabled={busy} onClick={onClose}>
              Cancel
            </button>
            <button class="btn btn-primary" type="submit" disabled={busy}>
              {busy ? (
                <>
                  <Spinner /> Creating
                </>
              ) : (
                "Create kit"
              )}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
