import { refreshImage, runImageAction, showAccounts } from "../actions";
import { ENGINE_IDS } from "../engines";
import type { AppState } from "../store";
import { Spinner, Wordmark } from "./bits";

function Presence({
  present,
  detail,
  stale,
}: {
  present: boolean;
  detail?: string;
  stale?: boolean;
}) {
  return present ? (
    <span class="presence presence-ok">
      present{detail ? <span class="mono presence-detail">{detail}</span> : null}
      {stale && (
        <span
          class="presence-stale"
          title="labeled something other than the version the server expects; rebuild it to update"
        >
          stale
        </span>
      )}
    </span>
  ) : (
    <span class="presence presence-missing">missing</span>
  );
}

export function SetupScreen({ s }: { s: AppState }) {
  const img = s.image;
  const busy = s.imageBusy;
  return (
    <div class="center-wrap">
      <div class="card auth-card">
        <h1 class="auth-title">
          <Wordmark />
        </h1>
        <p class="auth-sub">The sandbox is not ready yet. Sessions run inside it.</p>
        <ul class="setup-list">
          <li class="setup-row">
            <span>Sandbox image</span>
            <Presence
              present={img?.image.present ?? false}
              detail={img?.image.label}
              stale={img?.image.stale}
            />
          </li>
          {(img?.engines ?? []).map((e) => (
            <li class="setup-row" key={e.engine}>
              <span>
                Engine <span class="mono">{e.engine}</span>
              </span>
              <Presence present={e.present} detail={e.version} />
            </li>
          ))}
          {(img?.engines ?? []).length === 0 &&
            ENGINE_IDS.map((id) => (
              <li class="setup-row" key={id}>
                <span>
                  Engine <span class="mono">{id}</span>
                </span>
                <Presence present={false} />
              </li>
            ))}
        </ul>
        <div class="setup-actions">
          <button
            class="btn btn-primary"
            disabled={busy !== undefined}
            onClick={() => void runImageAction("build")}
          >
            {busy === "build" ? (
              <>
                <Spinner /> Building image
              </>
            ) : (
              "Build sandbox image"
            )}
          </button>
          <button
            class="btn btn-primary"
            disabled={busy !== undefined}
            onClick={() => void runImageAction("fetch")}
          >
            {busy === "fetch" ? (
              <>
                <Spinner /> Fetching binary
              </>
            ) : (
              "Fetch engine binary"
            )}
          </button>
        </div>
        {busy && <p class="auth-hint">This can take several minutes. Leave this page open.</p>}
        {s.imageError && <p class="form-error">{s.imageError}</p>}
        <button
          class="btn btn-ghost btn-wide"
          disabled={busy !== undefined}
          onClick={() => void refreshImage()}
        >
          Re-check status
        </button>
        <button class="btn btn-ghost btn-wide" onClick={() => void showAccounts()}>
          Accounts
        </button>
      </div>
    </div>
  );
}
