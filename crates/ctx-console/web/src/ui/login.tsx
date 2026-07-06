import { importLogin, recheckLogin } from "../actions";
import type { AppState } from "../store";
import { Spinner, Wordmark } from "./bits";

export function LoginScreen({ s }: { s: AppState }) {
  const login = s.login;
  const available = login?.host_login_available ?? false;
  return (
    <div class="center-wrap">
      <div class="card auth-card">
        <h1 class="auth-title">
          <Wordmark cursor />
        </h1>
        <p class="auth-sub">
          Profile <span class="mono">{login?.profile ?? "default"}</span> is not signed in.
          Sessions need a Claude login to run.
        </p>
        {available ? (
          <button
            class="btn btn-primary btn-wide"
            disabled={s.loginBusy}
            onClick={() => void importLogin()}
          >
            {s.loginBusy ? (
              <>
                <Spinner /> Importing login
              </>
            ) : (
              "Use this machine's Claude Code login"
            )}
          </button>
        ) : (
          <div class="auth-hint">
            <p>No Claude Code login was found on this machine.</p>
            <p>
              Run <code class="mono">claude login</code> in a terminal on this host, then check
              again.
            </p>
          </div>
        )}
        {s.loginError && <p class="form-error">{s.loginError}</p>}
        <button class="btn btn-ghost btn-wide" onClick={() => void recheckLogin()}>
          Check again
        </button>
      </div>
    </div>
  );
}
