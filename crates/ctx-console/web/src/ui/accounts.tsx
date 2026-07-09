import { useEffect, useRef, useState } from "preact/hooks";
import {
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

function RemoveButton({ name, disabled }: { name: string; disabled: boolean }) {
  const [armed, setArmed] = useState(false);
  return armed ? (
    <button
      class="btn btn-danger btn-sm"
      disabled={disabled}
      onClick={() => {
        setArmed(false);
        void removeProfile(name);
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

function AccountRow({
  acct,
  busy,
  hostImport,
  wsUp,
}: {
  acct: EngineProfile;
  busy: boolean;
  hostImport: boolean;
  wsUp: boolean;
}) {
  const signedOut = acct.status !== "authenticated";
  return (
    <li class="acct-row">
      <span class="mono acct-name">{acct.name}</span>
      <AuthChip status={acct.status} />
      {!signedOut && <QuotaChip profile={acct.name} wsUp={wsUp} />}
      {busy && <Spinner />}
      <div class="acct-actions">
        {signedOut && (
          <button
            class="btn btn-primary btn-sm"
            disabled={busy}
            onClick={() => void startLogin(acct.name)}
          >
            Log in
          </button>
        )}
        {signedOut && hostImport && (
          <button
            class="btn btn-ghost btn-sm"
            disabled={busy}
            onClick={() => void importProfileLogin(acct.name)}
          >
            Import host login
          </button>
        )}
        {!signedOut && (
          <button
            class="btn btn-ghost btn-sm"
            disabled={busy}
            onClick={() => void logoutProfile(acct.name)}
          >
            Sign out
          </button>
        )}
        <RemoveButton name={acct.name} disabled={busy} />
      </div>
    </li>
  );
}

function AddAccount() {
  const [name, setName] = useState("");
  const [error, setError] = useState<string | undefined>(undefined);
  const submit = (e: Event) => {
    e.preventDefault();
    const trimmed = name.trim();
    if (!trimmed) {
      setError("Give the account a name.");
      return;
    }
    const err = addAccount(trimmed);
    setError(err);
    if (!err) setName("");
  };
  return (
    <form class="acct-add" onSubmit={submit}>
      <div class="acct-add-row">
        <label class="visually-hidden" for="acct-name">
          new account name
        </label>
        <input
          id="acct-name"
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

export function AccountsScreen({ s }: { s: AppState }) {
  const drafts: EngineProfile[] = s.drafts.map((name) => ({
    name,
    status: "unauthenticated",
  }));
  const accounts = [...s.profiles, ...drafts];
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
            Sessions run under one of these Claude accounts. Each account is an isolated login
            profile inside the sandbox.
          </p>
          {s.accountsError && <p class="form-error">{s.accountsError}</p>}
          {accounts.length === 0 ? (
            <p class="empty-note">No accounts yet. Add one below, then log it in.</p>
          ) : (
            <ul class="acct-list">
              {accounts.map((a) => (
                <AccountRow
                  key={a.name}
                  acct={a}
                  busy={s.accountBusy === a.name}
                  hostImport={s.hostLoginAvailable}
                  wsUp={s.wsStatus === "open"}
                />
              ))}
            </ul>
          )}
          <AddAccount />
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
    if (flow.url) inputRef.current?.focus();
  }, [flow.attempt, flow.url]);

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
          <span class="modal-engine">claude</span>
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
            {flow.userCode && (
              <p class="mono login-code" title="confirm this code matches in the browser">
                {flow.userCode}
              </p>
            )}
            <form class="field" onSubmit={submit}>
              <label for="login-code-input">Paste the code from Claude</label>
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
