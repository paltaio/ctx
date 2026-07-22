import { useState } from "preact/hooks";
import { connect, defaultWsUrl, forgetServer, hasSavedKey, storedWsUrl } from "./actions";
import { useAppState } from "./store";
import type { AppState } from "./store";
import { Spinner, Wordmark } from "./ui/bits";
import { AccountsScreen, LoginDialog } from "./ui/accounts";
import { SessionScreen } from "./ui/session";
import { SessionsScreen } from "./ui/sessions";
import { SetupScreen } from "./ui/setup";

// Prompts for the daemon address and an API key. Once the server
// accepts the key, the pair is saved and the next load reconnects
// without landing here.
function ConnectScreen({ error }: { error?: string }) {
  const [url, setUrl] = useState(storedWsUrl());
  const [key, setKey] = useState("");
  const [saved, setSaved] = useState(hasSavedKey());
  const submit = (e: Event) => {
    e.preventDefault();
    if (!url.trim() || !key.trim()) return;
    connect(url.trim(), key.trim());
  };
  const forget = () => {
    forgetServer();
    setSaved(false);
    setUrl(defaultWsUrl());
  };
  return (
    <div class="center-wrap">
      <div class="card auth-card">
        <h1 class="auth-title">
          <Wordmark />
        </h1>
        <form class="env-form" onSubmit={submit}>
          <div class="field">
            <label for="connect-url">Server</label>
            <input
              id="connect-url"
              class="input mono"
              autocomplete="off"
              spellcheck={false}
              value={url}
              onInput={(e) => setUrl((e.target as HTMLInputElement).value)}
            />
          </div>
          <div class="field">
            <label for="connect-key">API key</label>
            <input
              id="connect-key"
              class="input mono"
              type="password"
              autocomplete="off"
              spellcheck={false}
              placeholder="ctx_..."
              value={key}
              onInput={(e) => setKey((e.target as HTMLInputElement).value)}
            />
          </div>
          {error && <p class="form-error">{error}</p>}
          <button
            class="btn btn-primary btn-wide"
            type="submit"
            disabled={!url.trim() || !key.trim()}
          >
            Connect
          </button>
        </form>
        {saved && (
          <button class="btn btn-ghost btn-wide" type="button" onClick={forget}>
            Forget this server
          </button>
        )}
      </div>
    </div>
  );
}

function BootScreen() {
  return (
    <div class="center-wrap">
      <div class="card auth-card">
        <h1 class="auth-title">
          <Wordmark />
        </h1>
        <p class="auth-sub">
          <Spinner /> Connecting
        </p>
      </div>
    </div>
  );
}

function screenFor(s: AppState) {
  switch (s.screen) {
    case "connect":
      return <ConnectScreen error={s.connectError} />;
    case "boot":
      return <BootScreen />;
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
