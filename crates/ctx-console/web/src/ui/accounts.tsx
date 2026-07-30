import { useEffect, useRef, useState } from "preact/hooks";
import {
  accountKey,
  addAccount,
  cancelLogin,
  createEnvAccount,
  fetchEnvKeys,
  loadSessions,
  message,
  refreshAccounts,
  removeProfile,
  retryLogin,
  saveProfileEnv,
  startLogin,
  submitLoginCode,
} from "../actions";
import type { EngineId } from "../engines";
import { ENGINE_IDS, engineMeta, envOnly } from "../engines";
import { fmtDateUtc, ordinal, utcDayOfMonth } from "../format";
import type { AppState, LoginFlow } from "../store";
import type { EngineProfile, ProfileAuthStatus } from "../wire";
import { QuotaChip, Spinner, Wordmark } from "./bits";

// The account an env editor is open for.
export interface EnvTarget {
  engine: EngineId;
  name: string;
}

const AUTH_LABEL: Record<ProfileAuthStatus, string> = {
  authenticated: "signed in",
  unauthenticated: "signed out",
  expired: "expired",
};

export function AuthChip({ status }: { status: ProfileAuthStatus }) {
  return (
    <span class={`chip chip-auth-${status}`}>
      <span class="chip-dot" aria-hidden="true" />
      {AUTH_LABEL[status]}
    </span>
  );
}

function RemoveButton({
  engine,
  name,
  disabled,
}: {
  engine: EngineId;
  name: string;
  disabled: boolean;
}) {
  const [armed, setArmed] = useState(false);
  return armed ? (
    <button
      class="btn btn-danger btn-sm"
      disabled={disabled}
      onClick={() => {
        setArmed(false);
        void removeProfile(engine, name);
      }}
      onBlur={() => setArmed(false)}
    >
      Confirm remove
    </button>
  ) : (
    <button class="btn btn-ghost btn-sm" disabled={disabled} onClick={() => setArmed(true)}>
      Remove
    </button>
  );
}

// The muted identity line's middot-separated segments: email, plan,
// then billing. The wording stays neutral because the credential
// artifacts cannot distinguish a renewal date from a cancelled plan's
// end date. Without a paid-through instant, the billing anchor day is
// estimated from the subscription start's day of month.
function identitySegments(acct: EngineProfile): { text: string; title?: string }[] {
  const segments: { text: string; title?: string }[] = [];
  if (acct.email) segments.push({ text: acct.email, title: acct.email });
  if (acct.plan) segments.push({ text: acct.plan });
  if (acct.paid_until) {
    const date = fmtDateUtc(acct.paid_until);
    if (date) segments.push({ text: `paid until ${date}` });
  } else if (acct.subscribed_since) {
    const day = utcDayOfMonth(acct.subscribed_since);
    const since = fmtDateUtc(acct.subscribed_since);
    if (day !== undefined) {
      segments.push({
        text: `billing day ~${ordinal(day)} (est.)`,
        title: since && `subscribed since ${since}`,
      });
    }
  }
  return segments;
}

function AccountRow({
  engine,
  acct,
  busy,
  wsUp,
  onEditEnv,
}: {
  engine: EngineId;
  acct: EngineProfile;
  busy: boolean;
  wsUp: boolean;
  onEditEnv: (target: EnvTarget) => void;
}) {
  const signedOut = acct.status !== "authenticated";
  // env-kind accounts authenticate through their env var map; they have
  // no sign-in flow, so the login affordances yield to the env editor.
  // On an env-only engine every account is env-kind, whatever the
  // profile listing managed to merge in.
  const isEnv = acct.kind === "env" || envOnly(engine);
  const identity = identitySegments(acct);
  return (
    <li class="acct-row">
      <div class="acct-head">
        <span class="mono acct-name" title={acct.name}>
          {acct.name}
        </span>
        {isEnv && (
          <span class="kind-badge" title="authenticates through env vars, not a sign-in flow">
            env
          </span>
        )}
        <AuthChip status={acct.status} />
        {!signedOut && !isEnv && <QuotaChip engine={engine} profile={acct.name} wsUp={wsUp} />}
        {busy && <Spinner />}
        <div class="acct-actions">
          {isEnv && (
            <button
              class={`btn btn-sm ${signedOut ? "btn-primary" : "btn-ghost"}`}
              disabled={busy}
              onClick={() => onEditEnv({ engine, name: acct.name })}
            >
              Edit env vars
            </button>
          )}
          {signedOut && !isEnv && (
            <button
              class="btn btn-primary btn-sm"
              disabled={busy}
              onClick={() => void startLogin(engine, acct.name)}
            >
              Log in
            </button>
          )}
          <RemoveButton engine={engine} name={acct.name} disabled={busy} />
        </div>
      </div>
      {identity.length > 0 && (
        <span class="acct-identity">
          {identity.map((segment, i) => (
            <span key={i} title={segment.title}>
              {i > 0 && " · "}
              {segment.text}
            </span>
          ))}
        </span>
      )}
    </li>
  );
}

function AddAccount({
  engine,
  onEditEnv,
}: {
  engine: EngineId;
  onEditEnv: (target: EnvTarget) => void;
}) {
  // an env-only engine pins the kind: there is no oauth flow to offer
  const fixedEnv = envOnly(engine);
  const [name, setName] = useState("");
  const [kind, setKind] = useState<"oauth" | "env">(fixedEnv ? "env" : "oauth");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | undefined>(undefined);
  const inputId = `acct-name-${engine}`;
  const kindId = `acct-kind-${engine}`;
  const submit = (e: Event) => {
    e.preventDefault();
    const trimmed = name.trim();
    if (!trimmed) {
      setError("Give the account a name.");
      return;
    }
    if (kind === "oauth") {
      const err = addAccount(engine, trimmed);
      setError(err);
      if (!err) setName("");
      return;
    }
    setBusy(true);
    void createEnvAccount(engine, trimmed).then((err) => {
      setBusy(false);
      setError(err);
      if (!err) {
        setName("");
        onEditEnv({ engine, name: trimmed });
      }
    });
  };
  return (
    <form class="acct-add" onSubmit={submit}>
      <div class="acct-add-row">
        <label class="visually-hidden" for={inputId}>
          new {engine} account name
        </label>
        <input
          id={inputId}
          class="input mono"
          placeholder="account name (e.g. work)"
          value={name}
          onInput={(e) => setName((e.target as HTMLInputElement).value)}
        />
        {!fixedEnv && (
          <>
            <label class="visually-hidden" for={kindId}>
              how the new {engine} account authenticates
            </label>
            <select
              id={kindId}
              class="input mono acct-kind-select"
              value={kind}
              title="oauth signs in through the provider; env authenticates through env vars (e.g. an API key)"
              onChange={(e) =>
                setKind((e.target as HTMLSelectElement).value === "env" ? "env" : "oauth")
              }
            >
              <option value="oauth">oauth login</option>
              <option value="env">env vars</option>
            </select>
          </>
        )}
        <button class="btn btn-ghost" type="submit" disabled={busy}>
          {busy ? <Spinner /> : "Add account"}
        </button>
      </div>
      {error && <p class="form-error">{error}</p>}
    </form>
  );
}

function EngineAccounts({
  s,
  engine,
  onEditEnv,
}: {
  s: AppState;
  engine: EngineId;
  onEditEnv: (target: EnvTarget) => void;
}) {
  const drafts: EngineProfile[] = s.drafts[engine].map((name) => ({
    name,
    status: "unauthenticated",
  }));
  const accounts = [...s.profiles[engine], ...drafts];
  return (
    <div class="acct-engine">
      <h3 class="acct-engine-title mono">{engine}</h3>
      {accounts.length === 0 ? (
        <p class="empty-note">
          {envOnly(engine)
            ? "No accounts yet. Add one below, then set its env vars."
            : "No accounts yet. Add one below, then log it in."}
        </p>
      ) : (
        <ul class="acct-list">
          {accounts.map((a) => (
            <AccountRow
              key={a.name}
              engine={engine}
              acct={a}
              busy={s.accountBusy === accountKey(engine, a.name)}
              wsUp={s.wsStatus === "open"}
              onEditEnv={onEditEnv}
            />
          ))}
        </ul>
      )}
      <AddAccount engine={engine} onEditEnv={onEditEnv} />
    </div>
  );
}

// One row of the env editor's key/value grid.
interface EnvRow {
  id: number;
  key: string;
  value: string;
}

// Edits an env-kind account's variable map. Values are write-only on
// the wire, so opening the editor shows the stored key names with empty
// values, and saving replaces the whole map with what is entered here.
// Saving stays gated until the key list has loaded: a save composed
// without it would replace the map while dropping server-held keys the
// client never saw, and the dropped values are unrecoverable.
export function EnvEditor({ target, onClose }: { target: EnvTarget; onClose: () => void }) {
  const [rows, setRows] = useState<EnvRow[] | undefined>(undefined);
  const [loadError, setLoadError] = useState<string | undefined>(undefined);
  const [attempt, setAttempt] = useState(0);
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

  useEffect(() => {
    let live = true;
    setRows(undefined);
    setLoadError(undefined);
    fetchEnvKeys(target.engine, target.name)
      .then((keys) => {
        if (!live) return;
        // a fresh account with nothing stored starts on the engine's
        // auth keys, so the operator sees what to fill in
        const seed = keys.length > 0 ? keys : (engineMeta(target.engine).authEnvKeys ?? []);
        const named = seed.map((key) => ({ id: nextId.current++, key, value: "" }));
        setRows(named.length > 0 ? named : [{ id: nextId.current++, key: "", value: "" }]);
      })
      .catch((err: unknown) => {
        if (!live) return;
        setLoadError(message(err));
      });
    return () => {
      live = false;
    };
  }, [target.engine, target.name, attempt]);

  const setRow = (id: number, patch: Partial<EnvRow>) =>
    setRows((rs) => rs?.map((r) => (r.id === id ? { ...r, ...patch } : r)));

  const submit = (e: Event) => {
    e.preventDefault();
    if (!rows || busy) return;
    const kept = rows
      .map((r) => ({ ...r, key: r.key.trim() }))
      .filter((r) => r.key || r.value);
    const env: Record<string, string> = {};
    for (const r of kept) {
      if (!r.key) {
        setError("Every variable needs a name.");
        return;
      }
      if (!r.value) {
        setError(`${r.key} needs a value; values are never read back, so re-enter it or remove the row.`);
        return;
      }
      if (r.key in env) {
        setError(`${r.key} is set twice.`);
        return;
      }
      env[r.key] = r.value;
    }
    setBusy(true);
    setError(undefined);
    void saveProfileEnv(target.engine, target.name, env).then((err) => {
      setBusy(false);
      if (err) setError(err);
      else onClose();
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
        class="modal"
        role="dialog"
        aria-modal="true"
        aria-label={`env vars for account ${target.name}`}
        onClick={(e) => e.stopPropagation()}
      >
        <div class="modal-head">
          <h2 class="modal-title">
            Env vars for <span class="mono modal-profile">{target.name}</span>
          </h2>
          <span class="modal-engine">{target.engine}</span>
        </div>
        <p class="modal-sub">
          Saving replaces the account's whole variable map. Values are write-only: the server
          never returns them, so fill in every variable you want to keep.
        </p>
        {loadError !== undefined ? (
          <>
            <p class="form-error">
              The stored variable names could not be loaded: {loadError}. Editing is blocked so
              a save cannot drop variables it never saw.
            </p>
            <div class="modal-actions">
              <button type="button" class="btn btn-ghost" onClick={onClose}>
                Cancel
              </button>
              <button type="button" class="btn btn-primary" onClick={() => setAttempt(attempt + 1)}>
                Retry
              </button>
            </div>
          </>
        ) : rows === undefined ? (
          <p class="modal-sub">
            <Spinner /> Loading the stored variable names
          </p>
        ) : (
          <form class="env-form" onSubmit={submit}>
            <div class="env-rows">
              {rows.map((r, i) => (
                <div class="env-row" key={r.id}>
                  <label class="visually-hidden" for={`env-key-${r.id}`}>
                    variable {i + 1} name
                  </label>
                  <input
                    id={`env-key-${r.id}`}
                    class="input mono env-key"
                    placeholder="NAME"
                    autocomplete="off"
                    spellcheck={false}
                    value={r.key}
                    disabled={busy}
                    onInput={(e) => setRow(r.id, { key: (e.target as HTMLInputElement).value })}
                  />
                  <label class="visually-hidden" for={`env-val-${r.id}`}>
                    variable {i + 1} value
                  </label>
                  <input
                    id={`env-val-${r.id}`}
                    class="input mono env-val"
                    type="password"
                    placeholder="value"
                    autocomplete="new-password"
                    spellcheck={false}
                    value={r.value}
                    disabled={busy}
                    onInput={(e) => setRow(r.id, { value: (e.target as HTMLInputElement).value })}
                  />
                  <button
                    type="button"
                    class="draft-remove"
                    aria-label={`remove variable ${r.key || i + 1}`}
                    disabled={busy}
                    onClick={() => setRows((rs) => rs?.filter((x) => x.id !== r.id))}
                  >
                    {"\u00D7"}
                  </button>
                </div>
              ))}
            </div>
            <div>
              <button
                type="button"
                class="btn btn-ghost btn-sm"
                disabled={busy}
                onClick={() =>
                  setRows((rs) => [...(rs ?? []), { id: nextId.current++, key: "", value: "" }])
                }
              >
                Add variable
              </button>
            </div>
            {error && <p class="form-error">{error}</p>}
            <div class="modal-actions">
              <button type="button" class="btn btn-ghost" disabled={busy} onClick={onClose}>
                Cancel
              </button>
              <button class="btn btn-primary" type="submit" disabled={busy}>
                {busy ? (
                  <>
                    <Spinner /> Saving
                  </>
                ) : (
                  "Save"
                )}
              </button>
            </div>
          </form>
        )}
      </div>
    </div>
  );
}

export function AccountsScreen({ s }: { s: AppState }) {
  const [envEdit, setEnvEdit] = useState<EnvTarget | undefined>(undefined);
  return (
    <div class="page">
      <header class="topbar">
        <Wordmark />
        <div class="topbar-right">
          {s.wsStatus !== "open" && <span class="ws-badge">reconnecting</span>}
          <button class="btn btn-ghost btn-sm" onClick={() => void refreshAccounts()}>
            Refresh
          </button>
          <button class="btn btn-ghost btn-sm" onClick={() => void loadSessions()}>
            Sessions {"›"}
          </button>
        </div>
      </header>
      <main class="page-body page-narrow">
        <section class="panel">
          <h2 class="panel-title">Accounts</h2>
          <p class="panel-sub">
            Sessions run under one of these accounts, grouped by engine. Each account is an
            isolated login profile inside the sandbox.
          </p>
          {s.accountsError && <p class="form-error">{s.accountsError}</p>}
          {ENGINE_IDS.map((engine) => (
            <EngineAccounts key={engine} s={s} engine={engine} onEditEnv={setEnvEdit} />
          ))}
        </section>
      </main>
      {envEdit && <EnvEditor target={envEdit} onClose={() => setEnvEdit(undefined)} />}
    </div>
  );
}

function CopyButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);
  useEffect(() => {
    if (!copied) return;
    const t = setTimeout(() => setCopied(false), 1500);
    return () => clearTimeout(t);
  }, [copied]);
  return (
    <button
      class="btn btn-ghost btn-sm"
      onClick={() => {
        void navigator.clipboard.writeText(text).then(() => setCopied(true));
      }}
    >
      {copied ? "Copied" : "Copy"}
    </button>
  );
}

export function LoginDialog({ flow }: { flow: LoginFlow }) {
  const [code, setCode] = useState("");
  const inputRef = useRef<HTMLInputElement>(null);
  const codeEntry = engineMeta(flow.engine).codeEntry;

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") cancelLogin();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  // each prompt (fresh or after a rejected code) starts a clean code entry
  useEffect(() => {
    setCode("");
    if (flow.url && codeEntry) inputRef.current?.focus();
  }, [flow.attempt, flow.url, codeEntry]);

  const submit = (e: Event) => {
    e.preventDefault();
    const value = code.trim();
    if (!value || flow.busy) return;
    void submitLoginCode(value);
  };

  const failed = flow.done && !flow.done.ok;
  const broken = failed || flow.error !== undefined;

  return (
    <div class="modal-scrim" onClick={() => cancelLogin()}>
      <div
        class="modal"
        role="dialog"
        aria-modal="true"
        aria-label={`log in account ${flow.profile}`}
        onClick={(e) => e.stopPropagation()}
      >
        <div class="modal-head">
          <h2 class="modal-title">
            Log in <span class="mono modal-profile">{flow.profile}</span>
          </h2>
          <span class="modal-engine">{flow.engine}</span>
        </div>
        {broken ? (
          <>
            <p class="form-error">
              {failed
                ? `The login did not complete${flow.done?.detail ? `: ${flow.done.detail}` : "."}`
                : flow.error}
            </p>
            <div class="modal-actions">
              <button class="btn btn-ghost" onClick={() => cancelLogin()}>
                Close
              </button>
              <button class="btn btn-primary" onClick={() => retryLogin()}>
                Try again
              </button>
            </div>
          </>
        ) : !flow.url ? (
          <>
            <p class="modal-sub">
              <Spinner /> Starting the sign-in flow
            </p>
            <div class="modal-actions">
              <button class="btn btn-ghost" onClick={() => cancelLogin()}>
                Cancel
              </button>
            </div>
          </>
        ) : (
          <>
            {flow.invalid && (
              <p class="login-invalid">
                That code was not accepted. Use the new link below; the previous one is no
                longer valid.
              </p>
            )}
            {flow.instructions && <p class="modal-sub">{flow.instructions}</p>}
            <div class="login-link-row">
              <a
                class="mono login-link"
                href={flow.url}
                target="_blank"
                rel="noopener noreferrer"
                title={flow.url}
              >
                {flow.url}
              </a>
              <CopyButton text={flow.url} />
            </div>
            {flow.userCode &&
              (codeEntry ? (
                <p class="mono login-code" title="confirm this code matches in the browser">
                  {flow.userCode}
                </p>
              ) : (
                <div class="login-link-row">
                  <span class="mono login-code">{flow.userCode}</span>
                  <CopyButton text={flow.userCode} />
                </div>
              ))}
            {codeEntry ? (
              <form class="field" onSubmit={submit}>
                <label for="login-code-input">{codeEntry.label}</label>
                <div class="login-code-row">
                  <input
                    id="login-code-input"
                    ref={inputRef}
                    class="input mono"
                    autocomplete="off"
                    spellcheck={false}
                    value={code}
                    disabled={flow.busy}
                    onInput={(e) => setCode((e.target as HTMLInputElement).value)}
                  />
                  <button
                    class="btn btn-primary"
                    type="submit"
                    disabled={flow.busy || !code.trim()}
                  >
                    {flow.busy ? (
                      <>
                        <Spinner /> Checking
                      </>
                    ) : (
                      "Submit code"
                    )}
                  </button>
                </div>
              </form>
            ) : (
              <p class="modal-sub">
                <Spinner /> Waiting for the sign-in to finish in the browser
              </p>
            )}
            <div class="modal-actions">
              <button class="btn btn-ghost" onClick={() => cancelLogin()}>
                Cancel
              </button>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
