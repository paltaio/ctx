import { boot } from "./actions";
import { useAppState } from "./store";
import type { AppState } from "./store";
import { Spinner, Wordmark } from "./ui/bits";
import { AccountsScreen, LoginDialog } from "./ui/accounts";
import { SessionScreen } from "./ui/session";
import { SessionsScreen } from "./ui/sessions";
import { SetupScreen } from "./ui/setup";

function BootScreen({ error }: { error?: string }) {
  return (
    <div class="center-wrap">
      <div class="card auth-card">
        <h1 class="auth-title">
          <Wordmark />
        </h1>
        {error ? (
          <>
            <p class="form-error">{error}</p>
            <button class="btn btn-primary btn-wide" onClick={() => boot()}>
              Retry
            </button>
          </>
        ) : (
          <p class="auth-sub">
            <Spinner /> Connecting
          </p>
        )}
      </div>
    </div>
  );
}

function screenFor(s: AppState) {
  switch (s.screen) {
    case "boot":
      return <BootScreen error={s.bootError} />;
    case "accounts":
      return <AccountsScreen s={s} />;
    case "setup":
      return <SetupScreen s={s} />;
    case "sessions":
      return <SessionsScreen s={s} />;
    case "session":
      return <SessionScreen s={s} />;
  }
}

export function App() {
  const s = useAppState();
  return (
    <>
      {screenFor(s)}
      {s.loginFlow && <LoginDialog flow={s.loginFlow} />}
    </>
  );
}
