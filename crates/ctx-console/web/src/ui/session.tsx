import { useEffect, useLayoutEffect, useRef, useState } from "preact/hooks";
import {
  backToList,
  interruptSession,
  killSession,
  message,
  refreshProfiles,
  runQueued,
  sendText,
  setSessionProfile,
  showAccounts,
  startLogin,
  uploadFile,
} from "../actions";
import { attachmentNote } from "../attachments";
import { ENGINE_IDS, asEngineId } from "../engines";
import { fmtBytes, fmtCost, fmtTokens } from "../format";
import type { AgentInfo, AppState, Item, Timeline } from "../store";
import { agentItems, getState, patch, workflowRuns } from "../store";
import type { EngineProfile } from "../wire";
import { FINISHED_STATES } from "../wire";
import { AgentRail, DrillBar, DrillTasks, TaskStrip, rebased } from "./agents";
import { WorkflowView } from "./workflow";
import { ContextGauge, EgressChip, KitChip, QuotaChip, Spinner, StateChip, TurnMeter } from "./bits";
import { FilesPanel } from "./files";
import { TimelineItem } from "./items";

function visibleItems(t: Timeline, showSystem: boolean): Item[] {
  if (showSystem) return t.items;
  return t.items.filter((it) => !(it.kind === "system" && it.isLog && it.sev === "dim"));
}

function hasOpenQuestion(t: Timeline): boolean {
  return t.items.some((it) => it.kind === "question" && !it.answered);
}

// The effort an agent's binding shows: the last rebind event's value
// once one has been reported (null there meaning the binding carries
// none), the create-time pin before that.
function effortShown(info: AgentInfo | undefined, createEffort?: string): string | undefined {
  if (!info || info.effort === undefined) return createEffort;
  return info.effort ?? undefined;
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

interface Draft {
  id: number;
  text: string;
}

// A file dropped or picked into the composer: uploading until `path`
// (its workspace-relative location) or `error` arrives. `preview` is a
// local object URL for image thumbnails, revoked when the chip goes.
interface Attachment {
  id: number;
  name: string;
  size: number;
  preview?: string;
  path?: string;
  error?: string;
}

function dropPreview(a: Attachment): void {
  if (a.preview) URL.revokeObjectURL(a.preview);
}

function DraftRow({
  index,
  text,
  onCommit,
  onRemove,
}: {
  index: number;
  text: string;
  onCommit: (value: string) => void;
  onRemove: () => void;
}) {
  const [editing, setEditing] = useState(false);
  const [value, setValue] = useState("");
  const editRef = useRef<HTMLTextAreaElement>(null);
  // guards the commit against the unmount blur that follows Enter/Escape
  const doneRef = useRef(false);

  useEffect(() => {
    if (!editing) return;
    const el = editRef.current;
    if (!el) return;
    el.focus();
    el.setSelectionRange(el.value.length, el.value.length);
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  }, [editing]);

  const open = () => {
    doneRef.current = false;
    setValue(text);
    setEditing(true);
  };

  const finish = (save: boolean) => {
    if (doneRef.current) return;
    doneRef.current = true;
    setEditing(false);
    if (!save) return;
    const v = value.trim();
    if (v) onCommit(v);
    else onRemove();
  };

  if (editing) {
    return (
      <div class="draft-row draft-row-editing">
        <span class="draft-idx num">{index + 1}</span>
        <textarea
          ref={editRef}
          class="draft-edit mono"
          rows={1}
          value={value}
          aria-label={`edit draft ${index + 1}`}
          onInput={(e) => {
            const el = e.target as HTMLTextAreaElement;
            setValue(el.value);
            el.style.height = "auto";
            el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
          }}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              finish(true);
            } else if (e.key === "Escape") {
              finish(false);
            }
          }}
          onBlur={() => finish(true)}
        />
      </div>
    );
  }
  return (
    <div
      class="draft-row"
      tabIndex={0}
      title="Double-click to edit"
      onDblClick={open}
      onKeyDown={(e) => {
        if (e.key === "Enter") {
          e.preventDefault();
          open();
        }
      }}
    >
      <span class="draft-idx num">{index + 1}</span>
      <div class="draft-text mono">{text}</div>
      <button class="draft-remove" aria-label={`remove draft ${index + 1}`} onClick={onRemove}>
        {"\u00D7"}
      </button>
    </div>
  );
}

function Composer({
  sid,
  t,
  wsDown,
  namedProfiles,
  createEffort,
}: {
  sid: string;
  t: Timeline;
  wsDown: boolean;
  // engine -> account named at session creation (SessionSummary.profiles)
  namedProfiles?: Record<string, string>;
  // the effort pinned at creation, known only to the creating page; a
  // rebind event's binding supersedes it
  createEffort?: string;
}) {
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [drafts, setDrafts] = useState<Draft[]>([]);
  const [runBusy, setRunBusy] = useState(false);
  const [model, setModel] = useState("");
  const [effort, setEffort] = useState("");
  const [engine, setEngine] = useState("");
  const [attachments, setAttachments] = useState<Attachment[]>([]);
  const [dragOver, setDragOver] = useState(false);
  const nextDraft = useRef(1);
  const nextAttach = useRef(1);
  const dragDepth = useRef(0);
  const ref = useRef<HTMLTextAreaElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  // the engine and model the root agent runs on now; a blank override
  // keeps them, a different one rebinds on the next turn the composer
  // starts. Picking the current engine is not a switch, so it is omitted
  // from the send just like an unchanged model.
  const rootAgent = Object.values(t.agents).find((a) => a.depth === 0);
  const rootModel = rootAgent?.model ?? "";
  const rootEngine = rootAgent?.engine ?? "";
  const rootEffort = effortShown(rootAgent, createEffort) ?? "";
  const rebind = () => {
    const m = model.trim();
    return m && m !== rootModel ? m : undefined;
  };
  const rebindEffort = () => {
    const e = effort.trim();
    return e && e !== rootEffort ? e : undefined;
  };
  const rebindEngine = () => (engine && engine !== rootEngine ? engine : undefined);
  // only engines whose account was named at creation can be switched to;
  // the current engine always stays offered
  const engines = ENGINE_IDS.filter((id) => id === rootEngine || namedProfiles?.[id]);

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

  // files upload as they arrive; a send consumes the ones that finished
  const ready = attachments.filter((a): a is Attachment & { path: string } => a.path !== undefined);
  const uploading = attachments.some((a) => !a.path && !a.error);

  // chips can be gone before their revoke sites run (session switch
  // unmounts the composer), so the leftovers are revoked on unmount
  const attachRef = useRef(attachments);
  attachRef.current = attachments;
  useEffect(() => () => attachRef.current.forEach(dropPreview), []);

  const addFiles = (list: ArrayLike<File>) => {
    if (killed) return;
    for (const file of Array.from(list)) {
      const id = nextAttach.current++;
      const preview = file.type.startsWith("image/") ? URL.createObjectURL(file) : undefined;
      setAttachments((a) => [...a, { id, name: file.name, size: file.size, preview }]);
      uploadFile(sid, file)
        .then((path) => setAttachments((a) => a.map((x) => (x.id === id ? { ...x, path } : x))))
        .catch((err: unknown) => {
          const error = message(err);
          setAttachments((a) => a.map((x) => (x.id === id ? { ...x, error } : x)));
        });
    }
  };

  // the sent message carries the uploaded files as workspace paths the
  // agent reads with its own tools; the timeline parses the note back
  // out and renders the files instead
  const withAttachments = (value: string): string => {
    if (ready.length === 0) return value;
    const note = attachmentNote(ready.map((a) => a.path));
    return value ? `${value}\n\n${note}` : note;
  };

  const removeAttachment = (id: number) =>
    setAttachments((a) => {
      a.filter((x) => x.id === id).forEach(dropPreview);
      return a.filter((x) => x.id !== id);
    });

  const consumeAttachments = () =>
    setAttachments((a) => {
      a.filter((x) => x.path).forEach(dropPreview);
      return a.filter((x) => !x.path);
    });

  const submit = () => {
    const value = text.trim();
    if ((!value && ready.length === 0) || disabled || uploading) return;
    setBusy(true);
    sendText(sid, withAttachments(value), rebind(), rebindEffort(), rebindEngine())
      .then(() => {
        setText("");
        consumeAttachments();
      })
      .catch(() => undefined)
      .finally(() => {
        setBusy(false);
        ref.current?.focus();
      });
  };

  const running = t.state === "running";

  const stop = () => {
    if (!running || wsDown) return;
    void interruptSession(sid).catch(() => undefined);
  };

  // Esc while a turn runs: bare Esc emergency-stops it; Esc with text steers
  // (stop the turn, then send the typed text so it becomes the next turn at
  // once). Returns true when it acted, so the caller suppresses default Escape.
  // Guarded so it never hijacks Escape with the socket down or a login dialog
  // holding the key; when it returns false, normal textarea behavior stands.
  // The steer shares the upload gate with submit and stage: mid-upload, Esc
  // only stops the turn and the typed text stays put.
  const escInterrupt = (): boolean => {
    if (!running || wsDown || getState().loginFlow) return false;
    const typed = text.trim();
    if (typed && !uploading) {
      const steer = withAttachments(typed);
      setText("");
      consumeAttachments();
      const el = ref.current;
      if (el) el.style.height = "auto";
      interruptSession(sid)
        .then(() => sendText(sid, steer, rebind(), rebindEffort(), rebindEngine()))
        .catch(() => undefined)
        .finally(() => ref.current?.focus());
    } else {
      void interruptSession(sid).catch(() => undefined);
    }
    return true;
  };

  // staging is client-side only, so a lost socket does not block it
  const stage = () => {
    const value = text.trim();
    if ((!value && ready.length === 0) || killed || busy || uploading) return;
    setDrafts((d) => [...d, { id: nextDraft.current++, text: withAttachments(value) }]);
    consumeAttachments();
    setText("");
    const el = ref.current;
    if (el) el.style.height = "auto";
    el?.focus();
  };

  const run = () => {
    if (drafts.length === 0 || runBusy || wsDown || killed) return;
    setRunBusy(true);
    runQueued(
      sid,
      drafts.map((d) => d.text),
      rebind(),
      rebindEffort(),
      rebindEngine(),
    )
      .then(() => setDrafts([]))
      .catch(() => undefined)
      .finally(() => setRunBusy(false));
  };

  return (
    <>
      {drafts.length > 0 && (
        <div class="draft-tray">
          <div class="draft-box" role="group" aria-label="staged drafts">
            <div class="draft-head">
              <span class="draft-label">staged drafts</span>
              <button class="btn btn-ghost btn-sm" disabled={runBusy} onClick={() => setDrafts([])}>
                Clear
              </button>
              <button
                class="btn btn-primary btn-sm"
                disabled={runBusy || wsDown || killed}
                onClick={run}
              >
                {runBusy ? <Spinner /> : `Run queued (${drafts.length})`}
              </button>
            </div>
            <div class="draft-list">
              {drafts.map((d, i) => (
                <DraftRow
                  key={d.id}
                  index={i}
                  text={d.text}
                  onCommit={(v) =>
                    setDrafts((ds) => ds.map((x) => (x.id === d.id ? { ...x, text: v } : x)))
                  }
                  onRemove={() => setDrafts((ds) => ds.filter((x) => x.id !== d.id))}
                />
              ))}
            </div>
          </div>
        </div>
      )}
      {attachments.length > 0 && (
        <div class="attach-tray" role="group" aria-label="attached files">
          {attachments.map((a) => (
            <span
              class={`attach-chip${a.error ? " attach-chip-error" : ""}`}
              key={a.id}
              title={a.error ?? (a.path ? `/workspace/${a.path}` : "uploading")}
            >
              {!a.path && !a.error && <Spinner />}
              {a.preview && <img class="attach-thumb" src={a.preview} alt="" />}
              <span class="attach-name">{a.name}</span>
              <span class="attach-size num">{a.error ?? fmtBytes(a.size)}</span>
              <button
                class="draft-remove"
                aria-label={`remove attachment ${a.name}`}
                onClick={() => removeAttachment(a.id)}
              >
                {"\u00D7"}
              </button>
            </span>
          ))}
        </div>
      )}
      <div
        class={`composer${dragOver ? " composer-dragover" : ""}`}
        onDragEnter={(e) => {
          if (killed || !e.dataTransfer?.types.includes("Files")) return;
          e.preventDefault();
          dragDepth.current += 1;
          setDragOver(true);
        }}
        onDragOver={(e) => {
          if (killed || !e.dataTransfer?.types.includes("Files")) return;
          e.preventDefault();
        }}
        onDragLeave={() => {
          if (dragDepth.current > 0) dragDepth.current -= 1;
          if (dragDepth.current === 0) setDragOver(false);
        }}
        onDrop={(e) => {
          if (killed || !e.dataTransfer?.files.length) return;
          e.preventDefault();
          dragDepth.current = 0;
          setDragOver(false);
          addFiles(e.dataTransfer.files);
        }}
      >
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
          onPaste={(e) => {
            const files = e.clipboardData?.files;
            if (files?.length) {
              e.preventDefault();
              addFiles(files);
            }
          }}
          onKeyDown={(e) => {
            if (e.key === "Escape") {
              if (escInterrupt()) e.preventDefault();
              return;
            }
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              submit();
            }
          }}
        />
        {running && (
          <button
            class="btn btn-sm composer-stop"
            disabled={wsDown}
            title="Stop the current response"
            onClick={stop}
          >
            <span aria-hidden="true">{"\u25A0"}</span> Stop <kbd class="kbd">Esc</kbd>
          </button>
        )}
        {engines.length > 1 && (
          <label
            class="composer-engine"
            title={`run the next message on this engine; blank keeps the current engine (${rootEngine || "current"})`}
          >
            <span class="composer-engine-label mono">engine</span>
            <select
              class={`input mono composer-engine-select${engine ? "" : " composer-engine-follow"}`}
              value={engine}
              aria-label="engine for the next message"
              disabled={killed || wsDown}
              onChange={(e) => setEngine((e.target as HTMLSelectElement).value)}
            >
              {/* blank follows the session's engine, like the model input's placeholder */}
              <option value="">{rootEngine ? `${rootEngine} (current)` : "current"}</option>
              {engines.map((id) => (
                <option value={id} key={id}>
                  {id}
                </option>
              ))}
            </select>
          </label>
        )}
        <label
          class="composer-model"
          title={`run the next message on this model; blank keeps the current model (${rootModel || "default"})`}
        >
          <span class="composer-model-label mono">model</span>
          <input
            class="input mono composer-model-input"
            value={model}
            placeholder={rootModel || "current"}
            aria-label="model for the next message"
            disabled={killed || wsDown}
            onInput={(e) => setModel((e.target as HTMLInputElement).value)}
          />
        </label>
        <label
          class="composer-model"
          title={`run the next message at this reasoning effort; blank keeps the current effort (${rootEffort || "engine default"})`}
        >
          <span class="composer-model-label mono">effort</span>
          <input
            class="input mono composer-model-input composer-effort-input"
            value={effort}
            placeholder={rootEffort || "current"}
            aria-label="effort for the next message"
            disabled={killed || wsDown}
            onInput={(e) => setEffort((e.target as HTMLInputElement).value)}
          />
        </label>
        <input
          ref={fileRef}
          type="file"
          multiple
          hidden
          aria-hidden="true"
          onChange={(e) => {
            const el = e.target as HTMLInputElement;
            if (el.files?.length) addFiles(el.files);
            el.value = "";
          }}
        />
        <button
          class="btn btn-ghost btn-sm composer-attach"
          disabled={killed}
          title="Attach files; they upload into the session workspace"
          onClick={() => fileRef.current?.click()}
        >
          Attach
        </button>
        <button
          class="btn btn-ghost btn-sm composer-queue"
          disabled={killed || busy || uploading || (!text.trim() && ready.length === 0)}
          title="Stage this message; staged messages run together"
          onClick={stage}
        >
          Queue
        </button>
        <button
          class="btn btn-primary btn-sm composer-send"
          disabled={disabled || uploading || (!text.trim() && ready.length === 0)}
          onClick={submit}
        >
          {busy ? <Spinner /> : "Send"}
        </button>
      </div>
    </>
  );
}

export function SessionScreen({ s }: { s: AppState }) {
  const sid = s.active ?? "";
  const t = s.timelines[sid];
  const scrollRef = useRef<HTMLDivElement>(null);
  const stuckRef = useRef(true);
  const [unstuck, setUnstuck] = useState(false);
  const [filesOpen, setFilesOpen] = useState(false);
  // the drilled agent's id; undefined shows the whole-session timeline
  const [agentSel, setAgentSel] = useState<string | undefined>(undefined);

  useEffect(() => setAgentSel(undefined), [sid]);

  const itemCount = t?.items.length ?? 0;
  const lastSeq = t?.lastSeq ?? 0;

  useLayoutEffect(() => {
    const el = scrollRef.current;
    if (el && stuckRef.current) el.scrollTop = el.scrollHeight;
  }, [itemCount, lastSeq, agentSel]);

  // The engine whose account this session runs under: the root agent's
  // current engine (it follows a mid-session rebind), or the session
  // list entry's create-time engine until the root agent has started.
  const sess = s.sessions.find((x) => x.session === sid);
  const rootInfo = Object.values(s.timelines[sid]?.agents ?? {}).find((a) => a.depth === 0);
  const engine = asEngineId(rootInfo?.engine ?? "") ?? asEngineId(sess?.engine ?? "");
  // the session config carries the account chosen at create time; a
  // session.profile event (tracked on the timeline) supersedes it after
  // a mid-session switch.
  const created = engine ? sess?.profiles?.[engine] : undefined;
  const current = (engine ? s.timelines[sid]?.profiles?.[engine] : undefined) ?? created ?? "";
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
    if (!engine || !name || name === current || name === pendingProfile) return;
    setPendingProfile(name);
    setProfileError(undefined);
    void setSessionProfile(sid, engine, name).then((err) => {
      if (err) {
        setPendingProfile(undefined);
        setProfileError(err);
      }
    });
  };

  if (!t) return null;

  const rootEntry = Object.entries(t.agents).find(([, a]) => a.depth === 0);
  const root = rootEntry?.[1];
  const rootEffort = effortShown(root, s.sessionEfforts[sid]);
  const live = rootEntry ? t.liveTurns[rootEntry[0]] : undefined;
  const hiddenLogs = t.items.filter(
    (it) => it.kind === "system" && it.isLog && it.sev === "dim",
  ).length;
  // a stale selection (session switch race) falls back to the whole view
  const sel = agentSel !== undefined && t.agents[agentSel] ? agentSel : undefined;
  const selInfo = sel !== undefined ? t.agents[sel] : undefined;
  // drilling into a workflow-run node adds the phase-grouped progress view
  const run = sel !== undefined ? workflowRuns(t).find((r) => r.runId === sel) : undefined;
  const items =
    sel !== undefined
      ? agentItems(t, sel).map((it) => rebased(it, selInfo?.depth ?? 0))
      : visibleItems(t, s.showSystem);
  const pickAgent = (id?: string) => {
    setAgentSel(id);
    // a fresh view starts pinned to the live tail
    stuckRef.current = true;
    setUnstuck(false);
  };
  const authed = engine ? s.profiles[engine].filter((p) => p.status === "authenticated") : [];
  const expired = engine ? s.profiles[engine].filter((p) => p.status === "expired") : [];
  // an env-kind account has no sign-in flow to restart
  const currentIsEnv = engine
    ? s.profiles[engine].find((p) => p.name === current)?.kind === "env"
    : false;
  const egress = s.sessionEgress[sid];
  const kit = s.sessionKits[sid];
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
            {rootEffort ? ` \u00B7 ${rootEffort}` : ""}
          </span>
        )}
        <div class="topbar-right">
          {engine && (
            <>
              <SessionAccount
                current={current}
                authed={authed}
                expired={expired}
                value={accountValue}
                busy={pendingProfile !== undefined}
                disabled={accountLocked}
                onPick={pickAccount}
              />
              {!currentIsEnv && (
                <button
                  class="btn btn-ghost btn-sm"
                  disabled={accountLocked || pendingProfile !== undefined || !current}
                  title={`start a fresh login for ${current || "the session account"}`}
                  onClick={() => void startLogin(engine, current)}
                >
                  Re-auth
                </button>
              )}
              {current && (
                <QuotaChip engine={engine} profile={current} wsUp={s.wsStatus === "open"} />
              )}
            </>
          )}
          {kit && <KitChip name={kit} />}
          {egress && <EgressChip policy={egress} />}
          {t.context && (
            <ContextGauge
              tokens={t.context.tokens}
              window={t.context.window}
              ceiling={t.context.ceiling}
            />
          )}
          {live && (
            <TurnMeter
              input={live.input}
              output={live.outputExact ?? Math.ceil(live.outputChars / 4)}
              running={live.running}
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
          <KillButton sid={sid} disabled={FINISHED_STATES.has(t.state)} />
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
            {"\u00D7"}
          </button>
        </div>
      )}
      <div class="session-body">
        {t.agentOrder.length > 1 && <AgentRail t={t} sel={sel} onPick={pickAgent} />}
        <div class="session-main">
          {sel !== undefined && <DrillBar t={t} sel={sel} onPick={pickAgent} />}
          {/* the run view carries the run's own task readout, so the chip strip yields to it */}
          {sel !== undefined && !run && <DrillTasks t={t} sel={sel} />}
          {run && <WorkflowView t={t} run={run} onPick={pickAgent} />}
          {sel === undefined && <TaskStrip t={t} />}
          <div class="timeline-wrap">
            <div class="timeline" ref={scrollRef} onScroll={onScroll}>
              {items.length === 0 ? (
                sel !== undefined ? (
                  <div class="timeline-empty">
                    {selInfo?.status === "live" && <Spinner />} No events from this agent
                    {selInfo?.status === "live" ? " yet." : "."}
                  </div>
                ) : (
                  <div class="timeline-empty">
                    <Spinner /> Waiting for the first event from this session.
                  </div>
                )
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
            {sel === undefined && (
              <label class="sys-toggle">
                <input
                  type="checkbox"
                  checked={s.showSystem}
                  onChange={(e) => patch({ showSystem: (e.target as HTMLInputElement).checked })}
                />
                system events{hiddenLogs > 0 && !s.showSystem ? ` (${hiddenLogs} hidden)` : ""}
              </label>
            )}
            {s.wsStatus !== "open" && <span class="ws-badge">reconnecting</span>}
            {s.sendError && <span class="form-error footer-error">{s.sendError}</span>}
          </div>
          {/* keyed so drafts staged in one session never leak into another */}
          <Composer
            key={sid}
            sid={sid}
            t={t}
            wsDown={s.wsStatus !== "open"}
            namedProfiles={sess?.profiles}
            createEffort={s.sessionEfforts[sid]}
          />
        </div>
        {filesOpen && (
          <FilesPanel key={sid} sid={sid} sessionState={t.state} onClose={() => setFilesOpen(false)} />
        )}
      </div>
    </div>
  );
}
