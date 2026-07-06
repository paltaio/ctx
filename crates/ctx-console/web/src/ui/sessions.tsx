import { useState } from "preact/hooks";
import { createSession, deleteSession, loadSessions, logout, openSession } from "../actions";
import type { AppState } from "../store";
import type { SessionSummary } from "../wire";
import { Spinner, StateChip, Wordmark } from "./bits";

const FINISHED = new Set(["completed", "failed", "killed"]);

function pinsText(pins?: Record<string, string>): string {
  if (!pins) return "";
  return Object.entries(pins)
    .map(([k, v]) => `${k}:${v}`)
    .join(" ");
}

function SessionRow({ sess }: { sess: SessionSummary }) {
  return (
    <li class="sess-row">
      <button class="sess-open" onClick={() => void openSession(sess.session)}>
        <span class="mono sess-id" title={sess.session}>
          {sess.session}
        </span>
        <StateChip state={sess.state} />
        <span class="sess-meta">
          {sess.engine}
          {pinsText(sess.pins) && <span class="mono sess-pins"> {pinsText(sess.pins)}</span>}
        </span>
      </button>
      <div class="sess-actions">
        <button class="btn btn-ghost btn-sm" onClick={() => void openSession(sess.session)}>
          Attach
        </button>
        {FINISHED.has(sess.state) && (
          <button class="btn btn-danger btn-sm" onClick={() => void deleteSession(sess.session)}>
            Delete
          </button>
        )}
      </div>
    </li>
  );
}

export function SessionsScreen({ s }: { s: AppState }) {
  const [prompt, setPrompt] = useState("");
  const [model, setModel] = useState("haiku");
  const [workspace, setWorkspace] = useState("");
  const [promptError, setPromptError] = useState<string | undefined>(undefined);

  const submit = (e: Event) => {
    e.preventDefault();
    if (!prompt.trim()) {
      setPromptError("A prompt is required to start a session.");
      document.getElementById("new-prompt")?.focus();
      return;
    }
    setPromptError(undefined);
    void createSession({ prompt, model, workspace });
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
          <button class="btn btn-ghost btn-sm" onClick={() => void logout()}>
            Sign out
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
                <label for="new-model">Model</label>
                <input
                  id="new-model"
                  class="input mono"
                  value={model}
                  onInput={(e) => setModel((e.target as HTMLInputElement).value)}
                />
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
            {s.createError && <p class="form-error">{s.createError}</p>}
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
          </form>
        </section>
      </main>
    </div>
  );
}
