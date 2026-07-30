import { useEffect, useState } from "preact/hooks";
import {
  createSession,
  deleteSession,
  loadModelList,
  loadSessions,
  message,
  modelKey,
  openSession,
  showAccounts,
} from "../actions";
import { egressEntries, egressListError } from "../egress";
import type { EngineId } from "../engines";
import { ENGINE_IDS, asEngineId, engineMeta } from "../engines";
import type { AppState } from "../store";
import type { EgressMode, SessionSummary } from "../wire";
import { FINISHED_STATES, asEgressMode } from "../wire";
import { Spinner, StateChip, Wordmark } from "./bits";

// The select entry that swaps the model field to free-text entry; no
// model id collides with it.
const CUSTOM_MODEL = "__custom__";

// One session list entry placed in its fork tree: forks nest under
// their parent, roots sit at depth 0.
interface TreeRow {
  sess: SessionSummary;
  depth: number;
}

// Groups forks under their parents by following the rows' lineage
// parent pointers. Forks whose parent is not listed (deleted, or not
// visible) rank as roots; rows unreachable from any root (corrupt
// pointer chains) are appended flat so nothing disappears.
function sessionTree(sessions: SessionSummary[]): TreeRow[] {
  const listed = new Set(sessions.map((x) => x.session));
  const children = new Map<string, SessionSummary[]>();
  const roots: SessionSummary[] = [];
  for (const sess of sessions) {
    const parent = sess.lineage?.parent;
    if (parent !== undefined && parent !== sess.session && listed.has(parent)) {
      const kids = children.get(parent);
      if (kids) kids.push(sess);
      else children.set(parent, [sess]);
    } else {
      roots.push(sess);
    }
  }
  const out: TreeRow[] = [];
  const placed = new Set<string>();
  const walk = (sess: SessionSummary, depth: number) => {
    if (placed.has(sess.session)) return;
    placed.add(sess.session);
    out.push({ sess, depth });
    for (const kid of children.get(sess.session) ?? []) walk(kid, depth + 1);
  };
  for (const root of roots) walk(root, 0);
  for (const sess of sessions) {
    if (!placed.has(sess.session)) out.push({ sess, depth: 0 });
  }
  return out;
}

function SessionRow({ sess, depth }: { sess: SessionSummary; depth: number }) {
  const pins = Object.entries(sess.pins ?? {});
  return (
    <li class="sess-row" style={depth > 0 ? { paddingLeft: `${depth * 22}px` } : undefined}>
      <button class="sess-open" onClick={() => void openSession(sess.session)}>
        {sess.lineage && (
          <span
            class="sess-fork-glyph mono"
            title={`forked from ${sess.lineage.parent} at seq ${sess.lineage.seq}`}
            aria-label={`fork of ${sess.lineage.parent}`}
          >
            {"\u21B3"}
          </span>
        )}
        <span class="mono sess-id" title={sess.session}>
          {sess.session}
        </span>
        <StateChip state={sess.state} />
        <span class="sess-meta">{sess.engine}</span>
        {sess.kit && (
          <span class="mono pin-chip" title="kit">
            {sess.kit}
          </span>
        )}
        {pins.map(([engine, profile]) => (
          <span class="mono pin-chip" key={engine} title={`${engine} account`}>
            {profile}
          </span>
        ))}
      </button>
      <div class="sess-actions">
        <button class="btn btn-ghost btn-sm" onClick={() => void openSession(sess.session)}>
          Attach
        </button>
        {FINISHED_STATES.has(sess.state) && (
          <button class="btn btn-danger btn-sm" onClick={() => void deleteSession(sess.session)}>
            Delete
          </button>
        )}
      </div>
    </li>
  );
}

export function SessionsScreen({ s }: { s: AppState }) {
  const [engine, setEngine] = useState<EngineId>(ENGINE_IDS[0]);
  const [prompt, setPrompt] = useState("");
  const [model, setModel] = useState(engineMeta(ENGINE_IDS[0]).defaultModel);
  const [effort, setEffort] = useState("");
  const [kit, setKit] = useState("");
  const [workspace, setWorkspace] = useState("");
  const [schema, setSchema] = useState("");
  const [profile, setProfile] = useState("");
  const [egressMode, setEgressMode] = useState<EgressMode | "">("");
  const [egressAllow, setEgressAllow] = useState("");
  const [egressDeny, setEgressDeny] = useState("");
  const [promptError, setPromptError] = useState<string | undefined>(undefined);
  const [schemaError, setSchemaError] = useState<string | undefined>(undefined);
  const [allowError, setAllowError] = useState<string | undefined>(undefined);
  const [denyError, setDenyError] = useState<string | undefined>(undefined);

  const [customModel, setCustomModel] = useState(false);

  // kit rows from kit.list; null means the daemon does not serve it
  // and the field stays free-text
  const kitRows = s.kits;
  const brokenKits = Array.isArray(kitRows)
    ? kitRows.filter((k): k is { name: string; error: string } => k.error !== undefined)
    : [];
  // When rows arrive and the field swaps from free text to the select, a
  // typed name matching no row would display "(none)" yet still submit.
  useEffect(() => {
    if (Array.isArray(kitRows) && kit !== "" && !kitRows.some((k) => k.name === kit)) {
      setKit("");
    }
  }, [kitRows]);

  const authed = s.profiles[engine].filter((p) => p.status === "authenticated");
  const expired = s.profiles[engine].filter((p) => p.status === "expired");
  const picked = authed.some((p) => p.name === profile) ? profile : (authed[0]?.name ?? "");

  // account per non-starting engine, named at creation so the session
  // can switch to that engine later; undefined means untouched, "" an
  // explicit none
  const [extra, setExtra] = useState<Partial<Record<EngineId, string>>>({});
  // an untouched pick defaults to the engine's only authenticated
  // account; several (or none) default to none
  const extraPick = (id: EngineId): string => {
    const names = s.profiles[id].filter((p) => p.status === "authenticated").map((p) => p.name);
    const chosen = extra[id];
    if (chosen !== undefined) return names.includes(chosen) ? chosen : "";
    return names.length === 1 ? (names[0] ?? "") : "";
  };
  // engines other than the starting one that have accounts to offer
  const extraEngines = ENGINE_IDS.filter((id) => id !== engine && s.profiles[id].length > 0);

  // the account's live model list, when the engine serves one and it
  // has been fetched; anything else keeps the free-text input
  const list = engineMeta(engine).liveModels && picked ? s.modelLists[modelKey(engine, picked)] : undefined;
  const models = list && list.length > 0 ? list : undefined;

  useEffect(() => {
    if (engineMeta(engine).liveModels && picked) void loadModelList(engine, picked);
  }, [engine, picked]);

  // an untouched model field follows the engine's default
  const pickEngine = (next: EngineId) => {
    if (model === engineMeta(engine).defaultModel) setModel(engineMeta(next).defaultModel);
    setCustomModel(false);
    setEngine(next);
  };

  const submit = (e: Event) => {
    e.preventDefault();
    if (!picked) return;
    if (!prompt.trim()) {
      setPromptError("A prompt is required to start a session.");
      document.getElementById("new-prompt")?.focus();
      return;
    }
    setPromptError(undefined);
    let resultSchema: Record<string, unknown> | undefined;
    if (schema.trim()) {
      let parsed: unknown;
      try {
        parsed = JSON.parse(schema);
      } catch (err) {
        setSchemaError(`Not valid JSON: ${message(err)}`);
        document.getElementById("new-schema")?.focus();
        return;
      }
      if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
        setSchemaError("The result schema must be a JSON object.");
        document.getElementById("new-schema")?.focus();
        return;
      }
      resultSchema = parsed as Record<string, unknown>;
    }
    setSchemaError(undefined);
    const badAllow = egressListError(egressAllow, "allow");
    setAllowError(badAllow);
    if (badAllow) {
      document.getElementById("new-egress-allow")?.focus();
      return;
    }
    const badDeny = egressListError(egressDeny, "deny");
    setDenyError(badDeny);
    if (badDeny) {
      document.getElementById("new-egress-deny")?.focus();
      return;
    }
    const egress = {
      mode: egressMode || undefined,
      allow: egressEntries(egressAllow),
      deny: egressEntries(egressDeny),
    };
    const profiles: Partial<Record<EngineId, string>> = { [engine]: picked };
    for (const id of extraEngines) {
      const p = extraPick(id);
      if (p) profiles[id] = p;
    }
    void createSession({
      engine,
      prompt,
      model,
      effort,
      kit,
      workspace,
      profiles,
      resultSchema,
      egress,
    });
  };

  return (
    <div class="page">
      <header class="topbar">
        <Wordmark />
        <div class="topbar-right">
          {s.image?.image.stale && (
            <span
              class="ws-badge"
              title={`the sandbox image is labeled ${s.image.image.label ?? "nothing"}, not the version the server expects; rebuild it to update`}
            >
              image stale
            </span>
          )}
          {s.wsStatus !== "open" && <span class="ws-badge">reconnecting</span>}
          <button class="btn btn-ghost btn-sm" onClick={() => void loadSessions()}>
            Refresh
          </button>
          <button class="btn btn-ghost btn-sm" onClick={() => void showAccounts()}>
            Accounts
          </button>
        </div>
      </header>
      <main class="page-body">
        <section class="panel">
          <h2 class="panel-title">Sessions</h2>
          {s.sessionsError && <p class="form-error">{s.sessionsError}</p>}
          {s.sessions.length === 0 ? (
            <p class="empty-note">No sessions yet. Start one below.</p>
          ) : (
            <ul class="sess-list">
              {sessionTree(s.sessions).map(({ sess, depth }) => (
                <SessionRow sess={sess} depth={depth} key={sess.session} />
              ))}
            </ul>
          )}
        </section>
        <section class="panel">
          <h2 class="panel-title">New session</h2>
          <form class="new-form" onSubmit={submit}>
            <div class="field">
              <label for="new-prompt">Prompt</label>
              <textarea
                id="new-prompt"
                class="input textarea mono"
                rows={4}
                placeholder="What should the agent do?"
                value={prompt}
                onInput={(e) => setPrompt((e.target as HTMLTextAreaElement).value)}
              />
              {promptError && <p class="form-error">{promptError}</p>}
            </div>
            <div class="field-row">
              <div class="field">
                <label for="new-engine">Engine</label>
                <select
                  id="new-engine"
                  class="input mono"
                  value={engine}
                  onChange={(e) => {
                    const next = asEngineId((e.target as HTMLSelectElement).value);
                    if (next) pickEngine(next);
                  }}
                >
                  {ENGINE_IDS.map((id) => (
                    <option value={id} key={id}>
                      {id}
                    </option>
                  ))}
                </select>
              </div>
              <div class="field">
                <label for="new-model">Model</label>
                {models && !customModel ? (
                  <select
                    id="new-model"
                    class="input mono"
                    value={model}
                    onChange={(e) => {
                      const next = (e.target as HTMLSelectElement).value;
                      if (next === CUSTOM_MODEL) setCustomModel(true);
                      else setModel(next);
                    }}
                  >
                    {!models.some((m) => m.id === model) && (
                      <option value={model}>{model}</option>
                    )}
                    {models.map((m) => (
                      <option value={m.id} key={m.id}>
                        {m.display_name ?? m.id}
                      </option>
                    ))}
                    <option value={CUSTOM_MODEL}>Custom...</option>
                  </select>
                ) : (
                  <div class="model-custom">
                    <input
                      id="new-model"
                      class="input mono"
                      placeholder="engine default"
                      title="blank uses the engine's configured default model"
                      value={model}
                      onInput={(e) => setModel((e.target as HTMLInputElement).value)}
                    />
                    {models && (
                      <button
                        type="button"
                        class="btn btn-ghost btn-sm"
                        onClick={() => setCustomModel(false)}
                      >
                        Pick from list
                      </button>
                    )}
                  </div>
                )}
              </div>
              <div class="field field-effort">
                <label for="new-effort">Effort (optional)</label>
                <input
                  id="new-effort"
                  class="input mono"
                  placeholder="engine default"
                  title="reasoning effort for the root agent; blank keeps the engine default"
                  value={effort}
                  onInput={(e) => setEffort((e.target as HTMLInputElement).value)}
                />
              </div>
              <div class="field field-account">
                <label for="new-account">Account</label>
                <select
                  id="new-account"
                  class="input mono"
                  value={picked}
                  disabled={authed.length === 0}
                  onChange={(e) => setProfile((e.target as HTMLSelectElement).value)}
                >
                  {authed.map((p) => (
                    <option value={p.name} key={p.name}>
                      {p.name}
                    </option>
                  ))}
                  {expired.map((p) => (
                    <option value={p.name} key={p.name} disabled>
                      {p.name} (expired)
                    </option>
                  ))}
                  {authed.length === 0 && expired.length === 0 && (
                    <option value="">none signed in</option>
                  )}
                </select>
              </div>
              <div class="field field-kit">
                <label for="new-kit">Kit (optional)</label>
                <div class="kit-pick">
                  {Array.isArray(kitRows) ? (
                    <select
                      id="new-kit"
                      class="input mono"
                      title="the kit whose manifest the session resolves and snapshots at create"
                      value={kit}
                      onChange={(e) => setKit((e.target as HTMLSelectElement).value)}
                    >
                      <option value="">(none)</option>
                      {kitRows.map((k) => (
                        <option
                          value={k.name}
                          key={k.name}
                          disabled={k.error !== undefined}
                          title={k.error}
                        >
                          {k.error !== undefined ? `${k.name} (broken)` : k.name}
                        </option>
                      ))}
                    </select>
                  ) : (
                    <input
                      id="new-kit"
                      class="input mono"
                      placeholder="kit name"
                      title="the kit whose manifest the session resolves at create; an unknown name fails the create"
                      value={kit}
                      onInput={(e) => setKit((e.target as HTMLInputElement).value)}
                    />
                  )}
                </div>
                {brokenKits.map((k) => (
                  <p class="kit-broken-note" key={k.name}>
                    <span class="mono">{k.name}</span>: {k.error}
                  </p>
                ))}
              </div>
              <div class="field field-grow">
                <label for="new-workspace">Workspace (absolute path, optional)</label>
                <input
                  id="new-workspace"
                  class="input mono"
                  placeholder="/path/to/project"
                  value={workspace}
                  onInput={(e) => setWorkspace((e.target as HTMLInputElement).value)}
                />
              </div>
            </div>
            {extraEngines.length > 0 && (
              <div class="field-row">
                {extraEngines.map((id) => {
                  const ok = s.profiles[id].filter((p) => p.status === "authenticated");
                  const dead = s.profiles[id].filter((p) => p.status === "expired");
                  return (
                    <div class="field" key={id}>
                      <label for={`new-account-${id}`}>
                        Account for {id} (optional, enables switching)
                      </label>
                      <select
                        id={`new-account-${id}`}
                        class="input mono"
                        value={extraPick(id)}
                        onChange={(e) =>
                          setExtra((x) => ({ ...x, [id]: (e.target as HTMLSelectElement).value }))
                        }
                      >
                        <option value="">(none)</option>
                        {ok.map((p) => (
                          <option value={p.name} key={p.name}>
                            {p.name}
                          </option>
                        ))}
                        {dead.map((p) => (
                          <option value={p.name} key={p.name} disabled>
                            {p.name} (expired)
                          </option>
                        ))}
                      </select>
                    </div>
                  );
                })}
              </div>
            )}
            <div class="field-row">
              <div class="field">
                <label for="new-egress-mode">Egress mode</label>
                <select
                  id="new-egress-mode"
                  class="input mono"
                  value={egressMode}
                  onChange={(e) =>
                    setEgressMode(asEgressMode((e.target as HTMLSelectElement).value) ?? "")
                  }
                >
                  <option value="">default</option>
                  <option value="allowlist">allowlist</option>
                  <option value="open">open</option>
                </select>
              </div>
              <div class="field field-grow">
                <label for="new-egress-allow">Extra allowed hosts (optional)</label>
                <input
                  id="new-egress-allow"
                  class="input mono"
                  placeholder="example.com, *.example.org, host:8443"
                  value={egressAllow}
                  onInput={(e) => setEgressAllow((e.target as HTMLInputElement).value)}
                />
                {allowError && <p class="form-error">{allowError}</p>}
              </div>
              <div class="field field-grow">
                <label for="new-egress-deny">Denied hosts (optional)</label>
                <input
                  id="new-egress-deny"
                  class="input mono"
                  placeholder="tracker.example, *.ads.example"
                  value={egressDeny}
                  onInput={(e) => setEgressDeny((e.target as HTMLInputElement).value)}
                />
                {denyError && <p class="form-error">{denyError}</p>}
              </div>
            </div>
            <div class="field">
              <label for="new-schema">Result schema (JSON, optional)</label>
              <textarea
                id="new-schema"
                class="input textarea mono"
                rows={3}
                placeholder={'{"type": "object", "properties": { ... }}'}
                value={schema}
                onInput={(e) => setSchema((e.target as HTMLTextAreaElement).value)}
              />
              {schemaError && <p class="form-error">{schemaError}</p>}
            </div>
            {s.createError && <p class="form-error">{s.createError}</p>}
            {picked ? (
              <div>
                <button class="btn btn-primary" type="submit" disabled={s.createBusy}>
                  {s.createBusy ? (
                    <>
                      <Spinner /> Creating
                    </>
                  ) : (
                    "Create session"
                  )}
                </button>
              </div>
            ) : (
              <div class="no-account-note">
                <span>No {engine} account is signed in, so sessions cannot start.</span>
                <button class="btn btn-primary" type="button" onClick={() => void showAccounts()}>
                  Go to accounts
                </button>
              </div>
            )}
          </form>
        </section>
      </main>
    </div>
  );
}
