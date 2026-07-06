import { boot } from "./actions";
import { useAppState } from "./store";
import { Spinner, Wordmark } from "./ui/bits";
import { LoginScreen } from "./ui/login";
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
            <button class="btn btn-primary btn-wide" onClick={() => void boot()}>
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

export function App() {
  const s = useAppState();
  switch (s.screen) {
    case "boot":
      return <BootScreen error={s.bootError} />;
    case "login":
      return <LoginScreen s={s} />;
    case "setup":
      return <SetupScreen s={s} />;
    case "sessions":
      return <SessionsScreen s={s} />;
    case "session":
      return <SessionScreen s={s} />;
  }
}
