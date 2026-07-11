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
import type { EngineId } from "../engines";
import { ENGINE_IDS, asEngineId, engineMeta } from "../engines";
import type { AppState } from "../store";
import type { SessionSummary } from "../wire";
import { FINISHED_STATES } from "../wire";
import { Spinner, StateChip, Wordmark } from "./bits";

// The select entry that swaps the model field to free-text entry; no
// model id collides with it.
const CUSTOM_MODEL = "__custom__";

function SessionRow({ sess }: { sess: SessionSummary }) {
  const pins = Object.entries(sess.pins ?? {});
  return (
    <li class="sess-row">
      <button class="sess-open" onClick={() => void openSession(sess.session)}>
        <span class="mono sess-id" title={sess.session}>
          {sess.session}
        </span>
        <StateChip state={sess.state} />
        <span class="sess-meta">{sess.engine}</span>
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
  const [workspace, setWorkspace] = useState("");
  const [schema, setSchema] = useState("");
  const [profile, setProfile] = useState("");
  const [promptError, setPromptError] = useState<string | undefined>(undefined);
  const [schemaError, setSchemaError] = useState<string | undefined>(undefined);

  const [customModel, setCustomModel] = useState(false);

  const authed = s.profiles[engine].filter((p) => p.status === "authenticated");
  const expired = s.profiles[engine].filter((p) => p.status === "expired");
  const picked = authed.some((p) => p.name === profile) ? profile : (authed[0]?.name ?? "");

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
    void createSession({ engine, prompt, model, workspace, profile: picked, resultSchema });
  };

  return (
    <div class="page">
      <header class="topbar">
        <Wordmark />
        <div class="topbar-right">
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
              {s.sessions.map((sess) => (
                <SessionRow sess={sess} key={sess.session} />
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
