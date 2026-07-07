import { useEffect, useLayoutEffect, useRef, useState } from "preact/hooks";
import {
  backToList,
  killSession,
  refreshProfiles,
  sendText,
  setSessionProfile,
  showAccounts,
} from "../actions";
import { fmtCost, fmtTokens } from "../format";
import type { AppState, Item, Timeline } from "../store";
import { patch } from "../store";
import type { EngineProfile } from "../wire";
import { ContextGauge, Spinner, StateChip } from "./bits";
import { FilesPanel } from "./files";
import { TimelineItem } from "./items";

const CLOSED = new Set(["completed", "failed", "killed"]);

function visibleItems(t: Timeline, showSystem: boolean): Item[] {
  if (showSystem) return t.items;
  return t.items.filter((it) => !(it.kind === "system" && it.isLog && it.sev === "dim"));
}

function hasOpenQuestion(t: Timeline): boolean {
  return t.items.some((it) => it.kind === "question" && !it.answered);
}

function KillButton({ sid, disabled }: { sid: string; disabled: boolean }) {
  const [armed, setArmed] = useState(false);
  if (disabled) return null;
  return armed ? (
    <button
      class="btn btn-danger btn-sm"
      onClick={() => {
        setArmed(false);
        void killSession(sid);
      }}
      onBlur={() => setArmed(false)}
    >
      Confirm kill
    </button>
  ) : (
    <button class="btn btn-ghost btn-sm" onClick={() => setArmed(true)}>
      Kill
    </button>
  );
}

function SessionAccount({
  current,
  authed,
  expired,
  value,
  busy,
  disabled,
  onPick,
}: {
  current: string;
  authed: EngineProfile[];
  expired: EngineProfile[];
  value: string;
  busy: boolean;
  disabled: boolean;
  onPick: (name: string) => void;
}) {
  const listed = new Set([...authed, ...expired].map((p) => p.name));
  return (
    <label class="topbar-account" title={`this session runs under ${current || "no account"}; pick another to switch`}>
      <span class="topbar-account-label">account</span>
      <span class="topbar-account-ctl">
        <select
          class="input mono topbar-account-select"
          value={value}
          disabled={disabled || busy}
          aria-label="session account"
          onChange={(e) => onPick((e.target as HTMLSelectElement).value)}
        >
          {current && !listed.has(current) && <option value={current}>{current}</option>}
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
        </select>
        {busy && <Spinner />}
      </span>
    </label>
  );
}

function Composer({ sid, t, wsDown }: { sid: string; t: Timeline; wsDown: boolean }) {
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const ref = useRef<HTMLTextAreaElement>(null);

  const questionOpen = t.state === "waiting_input" && hasOpenQuestion(t);
  // sending to a completed or failed session reopens it; only killed is terminal
  const killed = t.state === "killed";
  const resumable = t.state === "completed" || t.state === "failed";
  const disabled = wsDown || questionOpen || killed || busy;
  const hint = wsDown
    ? "Reconnecting to the server..."
    : questionOpen
      ? "Answer the question above to continue."
      : killed
        ? "Session killed. Input is closed."
        : resumable
          ? "Send a message to resume this session"
          : undefined;

  const submit = () => {
    const value = text.trim();
    if (!value || disabled) return;
    setBusy(true);
    sendText(sid, value)
      .then(() => setText(""))
      .catch(() => undefined)
      .finally(() => {
        setBusy(false);
        ref.current?.focus();
      });
  };

  return (
    <div class="composer">
      <span class="composer-prompt mono" aria-hidden="true">
        {"\u203A"}
      </span>
      <textarea
        ref={ref}
        class="composer-input mono"
        rows={1}
        placeholder={hint ?? "Send a message to the session"}
        aria-label="message to session"
        value={text}
        disabled={disabled}
        onInput={(e) => {
          const el = e.target as HTMLTextAreaElement;
          setText(el.value);
          el.style.height = "auto";
          el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
        }}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            submit();
          }
        }}
      />
      <button class="btn btn-primary btn-sm composer-send" disabled={disabled || !text.trim()} onClick={submit}>
        {busy ? <Spinner /> : "Send"}
      </button>
    </div>
  );
}

export function SessionScreen({ s }: { s: AppState }) {
  const sid = s.active ?? "";
  const t = s.timelines[sid];
  const scrollRef = useRef<HTMLDivElement>(null);
  const stuckRef = useRef(true);
  const [unstuck, setUnstuck] = useState(false);
  const [filesOpen, setFilesOpen] = useState(false);

  const itemCount = t?.items.length ?? 0;
  const lastSeq = t?.lastSeq ?? 0;

  useLayoutEffect(() => {
    const el = scrollRef.current;
    if (el && stuckRef.current) el.scrollTop = el.scrollHeight;
  }, [itemCount, lastSeq]);

  // pins carry the account chosen at create time; a session.profile event
  // (tracked on the timeline) supersedes it after a mid-session switch.
  const pin = s.sessions.find((x) => x.session === sid)?.pins?.claude;
  const current = s.timelines[sid]?.profile ?? pin ?? "";
  const [pendingProfile, setPendingProfile] = useState<string | undefined>(undefined);
  const [profileError, setProfileError] = useState<string | undefined>(undefined);

  useEffect(() => {
    void refreshProfiles();
  }, []);

  // the switch is confirmed once its session.profile event lands; drop the
  // pending marker then so the control settles on the real current account.
  useEffect(() => {
    if (pendingProfile && current === pendingProfile) setPendingProfile(undefined);
  }, [current, pendingProfile]);

  const pickAccount = (name: string) => {
    if (!name || name === current || name === pendingProfile) return;
    setPendingProfile(name);
    setProfileError(undefined);
    void setSessionProfile(sid, name).then((err) => {
      if (err) {
        setPendingProfile(undefined);
        setProfileError(err);
      }
    });
  };

  if (!t) return null;

  const root = Object.values(t.agents).find((a) => a.depth === 0);
  const hiddenLogs = t.items.filter(
    (it) => it.kind === "system" && it.isLog && it.sev === "dim",
  ).length;
  const items = visibleItems(t, s.showSystem);
  const authed = s.profiles.filter((p) => p.status === "authenticated");
  const expired = s.profiles.filter((p) => p.status === "expired");
  const accountValue = pendingProfile ?? current;
  // a killed session is terminal; a lost socket cannot deliver the switch
  const accountLocked = s.wsStatus !== "open" || t.state === "killed";

  const onScroll = () => {
    const el = scrollRef.current;
    if (!el) return;
    const stuck = el.scrollHeight - el.scrollTop - el.clientHeight < 48;
    stuckRef.current = stuck;
    setUnstuck(!stuck);
  };

  return (
    <div class="page session-page">
      <header class="topbar">
        <button class="btn btn-ghost btn-sm" onClick={() => void backToList()}>
          {"\u2039"} Sessions
        </button>
        <span class="mono topbar-sid" title={sid}>
          {sid}
        </span>
        <StateChip state={t.state} />
        {root && (
          <span class="topbar-engine">
            {root.engine}/{root.model}
          </span>
        )}
        <div class="topbar-right">
          <SessionAccount
            current={current}
            authed={authed}
            expired={expired}
            value={accountValue}
            busy={pendingProfile !== undefined}
            disabled={accountLocked}
            onPick={pickAccount}
          />
          {t.context && (
            <ContextGauge
              tokens={t.context.tokens}
              window={t.context.window}
              ceiling={t.context.ceiling}
            />
          )}
          <span class="topbar-stat num" title="total tokens in / out and cost">
            {fmtTokens(t.totals.input)} in {"\u00B7"} {fmtTokens(t.totals.output)} out{" "}
            {"\u00B7"} {fmtCost(t.totals.cost)}
          </span>
          <button
            class={`btn btn-ghost btn-sm${filesOpen ? " btn-toggled" : ""}`}
            aria-pressed={filesOpen}
            onClick={() => setFilesOpen(!filesOpen)}
          >
            Files
          </button>
          <button class="btn btn-ghost btn-sm" onClick={() => void showAccounts()}>
            Accounts
          </button>
          <KillButton sid={sid} disabled={CLOSED.has(t.state)} />
        </div>
      </header>
      {profileError && (
        <div class="account-error-bar" role="alert">
          <span>Account switch failed: {profileError}</span>
          <button
            class="account-error-dismiss"
            aria-label="dismiss"
            onClick={() => setProfileError(undefined)}
          >
            {"×"}
          </button>
        </div>
      )}
      <div class="session-body">
        <div class="session-main">
          <div class="timeline-wrap">
            <div class="timeline" ref={scrollRef} onScroll={onScroll}>
              {items.length === 0 ? (
                <div class="timeline-empty">
                  <Spinner /> Waiting for the first event from this session.
                </div>
              ) : (
                items.map((it) => <TimelineItem sid={sid} item={it} key={it.seq} />)
              )}
            </div>
            {unstuck && (
              <button
                class="btn btn-ghost btn-sm jump-latest"
                onClick={() => {
                  const el = scrollRef.current;
                  if (el) el.scrollTop = el.scrollHeight;
                  stuckRef.current = true;
                  setUnstuck(false);
                }}
              >
                {"\u2193"} Latest
              </button>
            )}
          </div>
          <div class="session-footer">
            <label class="sys-toggle">
              <input
                type="checkbox"
                checked={s.showSystem}
                onChange={(e) => patch({ showSystem: (e.target as HTMLInputElement).checked })}
              />
              system events{hiddenLogs > 0 && !s.showSystem ? ` (${hiddenLogs} hidden)` : ""}
            </label>
            {s.wsStatus !== "open" && <span class="ws-badge">reconnecting</span>}
            {s.sendError && <span class="form-error footer-error">{s.sendError}</span>}
          </div>
          <Composer sid={sid} t={t} wsDown={s.wsStatus !== "open"} />
        </div>
        {filesOpen && (
          <FilesPanel key={sid} sid={sid} sessionState={t.state} onClose={() => setFilesOpen(false)} />
        )}
      </div>
    </div>
  );
}
