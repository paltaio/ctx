import { useEffect, useRef, useState } from "preact/hooks";
import {
  accountKey,
  addAccount,
  cancelLogin,
  importProfileLogin,
  loadSessions,
  logoutProfile,
  refreshAccounts,
  removeProfile,
  retryLogin,
  startLogin,
  submitLoginCode,
} from "../actions";
import type { EngineId } from "../engines";
import { ENGINE_IDS, engineMeta } from "../engines";
import { fmtDateUtc, ordinal, utcDayOfMonth } from "../format";
import type { AppState, LoginFlow } from "../store";
import type { EngineProfile, ProfileAuthStatus } from "../wire";
import { QuotaChip, Spinner, Wordmark } from "./bits";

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
  hostImport,
  wsUp,
}: {
  engine: EngineId;
  acct: EngineProfile;
  busy: boolean;
  hostImport: boolean;
  wsUp: boolean;
}) {
  const signedOut = acct.status !== "authenticated";
  const identity = identitySegments(acct);
  return (
    <li class="acct-row">
      <div class="acct-head">
        <span class="mono acct-name" title={acct.name}>
          {acct.name}
        </span>
        <AuthChip status={acct.status} />
        {!signedOut && <QuotaChip engine={engine} profile={acct.name} wsUp={wsUp} />}
        {busy && <Spinner />}
        <div class="acct-actions">
          {signedOut && (
            <button
              class="btn btn-primary btn-sm"
              disabled={busy}
              onClick={() => void startLogin(engine, acct.name)}
            >
              Log in
            </button>
          )}
          {signedOut && hostImport && (
            <button
              class="btn btn-ghost btn-sm"
              disabled={busy}
              onClick={() => void importProfileLogin(engine, acct.name)}
            >
              Import host login
            </button>
          )}
          {!signedOut && (
            <button
              class="btn btn-ghost btn-sm"
              disabled={busy}
              onClick={() => void logoutProfile(engine, acct.name)}
            >
              Sign out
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

function AddAccount({ engine }: { engine: EngineId }) {
  const [name, setName] = useState("");
  const [error, setError] = useState<string | undefined>(undefined);
  const inputId = `acct-name-${engine}`;
  const submit = (e: Event) => {
    e.preventDefault();
    const trimmed = name.trim();
    if (!trimmed) {
      setError("Give the account a name.");
      return;
    }
    const err = addAccount(engine, trimmed);
    setError(err);
    if (!err) setName("");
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
        <button class="btn btn-ghost" type="submit">
          Add account
        </button>
      </div>
      {error && <p class="form-error">{error}</p>}
    </form>
  );
}

function EngineAccounts({ s, engine }: { s: AppState; engine: EngineId }) {
  const drafts: EngineProfile[] = s.drafts[engine].map((name) => ({
    name,
    status: "unauthenticated",
  }));
  const accounts = [...s.profiles[engine], ...drafts];
  return (
    <div class="acct-engine">
      <h3 class="acct-engine-title mono">{engine}</h3>
      {accounts.length === 0 ? (
        <p class="empty-note">No accounts yet. Add one below, then log it in.</p>
      ) : (
        <ul class="acct-list">
          {accounts.map((a) => (
            <AccountRow
              key={a.name}
              engine={engine}
              acct={a}
              busy={s.accountBusy === accountKey(engine, a.name)}
              hostImport={s.hostLogin[engine]}
              wsUp={s.wsStatus === "open"}
            />
          ))}
        </ul>
      )}
      <AddAccount engine={engine} />
    </div>
  );
}

export function AccountsScreen({ s }: { s: AppState }) {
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
            <EngineAccounts key={engine} s={s} engine={engine} />
          ))}
        </section>
      </main>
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
