import type { EngineId, QuotaWindow } from "./engines";
import { ENGINE_IDS, engineMeta, perEngine } from "./engines";
import {
  dispatchEvent,
  emptyTimeline,
  getState,
  patch,
  update,
  updateItem,
} from "./store";
import type {
  EgressPolicy,
  EngineModels,
  EngineProfile,
  EngineStatus,
  EngineUsage,
  EventFrame,
  FileEntry,
  ForkWorkspace,
  ImageStatus,
  KitRow,
  ProfileSummary,
  QuestionAnswers,
  SessionForkOk,
  SessionInterruptData,
  SessionRunData,
  SessionSummary,
} from "./wire";
import { asLineage } from "./wire";
import { WireClient } from "./ws";

let client: WireClient | null = null;

export function message(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

// The daemon WebSocket listener the connect form prefills: the page's
// host on the listener's default port.
export function defaultWsUrl(): string {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  return `${proto}://${location.hostname}:7433/ws`;
}

// The saved connection. The key field is written only after the
// server accepted the key in hello; an entry without one only
// prefills the address.
interface StoredCreds {
  v: 1;
  url: string;
  key?: string;
}

function isStoredCreds(c: unknown): c is StoredCreds {
  return (
    typeof c === "object" &&
    c !== null &&
    "v" in c &&
    c.v === 1 &&
    "url" in c &&
    typeof c.url === "string" &&
    (!("key" in c) || c.key === undefined || typeof c.key === "string")
  );
}

const CREDS_KEY = "ctx-console.creds";
// earlier builds stored the bare address under this key
const LEGACY_URL_KEY = "ctx-console.ws-url";

function loadCreds(): StoredCreds | undefined {
  try {
    const raw = localStorage.getItem(CREDS_KEY);
    if (raw !== null) {
      const c: unknown = JSON.parse(raw);
      return isStoredCreds(c) ? { v: 1, url: c.url, key: c.key } : undefined;
    }
    const legacy = localStorage.getItem(LEGACY_URL_KEY);
    return legacy === null ? undefined : { v: 1, url: legacy };
  } catch {
    return undefined;
  }
}

function saveCreds(creds: StoredCreds): void {
  try {
    localStorage.setItem(CREDS_KEY, JSON.stringify(creds));
    localStorage.removeItem(LEGACY_URL_KEY);
  } catch {
    /* the connection just won't survive a reload */
  }
}

// The last server address used, for the connect form's prefill.
export function storedWsUrl(): string {
  return loadCreds()?.url ?? defaultWsUrl();
}

// Whether a saved key would reconnect on the next load.
export function hasSavedKey(): boolean {
  return loadCreds()?.key !== undefined;
}

// Drops the saved address and key; the next load prompts again.
export function forgetServer(): void {
  try {
    localStorage.removeItem(CREDS_KEY);
    localStorage.removeItem(LEGACY_URL_KEY);
  } catch {
    /* nothing readable to drop */
  }
}

export function boot(): void {
  const creds = loadCreds();
  if (creds?.key !== undefined) {
    connect(creds.url, creds.key);
    return;
  }
  patch({ screen: "connect", connectError: undefined });
}

function onWireEvent(ev: EventFrame): void {
  dispatchEvent(ev);
  if (ev.type === "login.done") {
    const flow = getState().loginFlow;
    if (flow?.done?.ok) {
      patch({ loginFlow: undefined });
      void refreshAccounts();
    }
  }
}

// Dials the daemon's WebSocket listener. The address and key are saved
// once the server accepts them, so the next load reconnects on its own.
export function connect(url: string, key: string): void {
  client?.stop();
  patch({ screen: "boot", connectError: undefined, wsStatus: "connecting" });
  client = new WireClient(url, key, {
    onEvent: onWireEvent,
    onReady: () => {
      saveCreds({ v: 1, url, key });
      patch({ wsStatus: "open" });
      void afterHello();
    },
    onDown: () => {
      patch({ wsStatus: "down" });
      // a dropped connection kills any in-flight login flow server-side
      update((s) =>
        s.loginFlow && !s.loginFlow.done
          ? {
              ...s,
              loginFlow: {
                ...s.loginFlow,
                busy: false,
                error: "The connection to the server was lost. Start the login again.",
              },
            }
          : s,
      );
    },
    onFail: (failure, keyRefused) => {
      client = null;
      // A refused key is dead (revoked or rotated): rewrite the entry
      // url-only so the next load prompts instead of retrying it. A
      // transient failure never touches a saved pair that has a key;
      // with no saved key, the attempted address is saved for the
      // prefill.
      const saved = loadCreds();
      if (keyRefused || saved?.key === undefined) saveCreds({ v: 1, url });
      patch({ screen: "connect", connectError: failure, wsStatus: "idle" });
    },
  });
  client.start();
}

function req<T>(type: string, data: unknown): Promise<T> {
  if (!client) return Promise.reject(new Error("not connected"));
  return client.request<T>(type, data);
}

function imageReady(img: ImageStatus): boolean {
  if (!img.image.present) return false;
  if (img.engines.length === 0) return false;
  return img.engines.every((e) => e.present);
}

// Merges the fetched engine lists over the current record: an engine
// absent from the fetch keeps its last-known accounts.
function applyProfiles(fetched: Partial<Record<EngineId, EngineProfile[]>>): void {
  update((s) => {
    const profiles = { ...s.profiles, ...fetched };
    return {
      ...s,
      profiles,
      drafts: perEngine((id) =>
        s.drafts[id].filter((d) => !profiles[id].some((p) => p.name === d)),
      ),
    };
  });
}

// One engine.status call per managed engine; only engines that answered
// appear in the result, and any failure contributes the error. Each
// profile's kind is merged in from one profile.list call, since the
// status rows carry none.
async function fetchAllProfiles(): Promise<{
  profiles: Partial<Record<EngineId, EngineProfile[]>>;
  error?: string;
}> {
  const [results, kinds] = await Promise.all([
    Promise.allSettled(
      ENGINE_IDS.map(async (engine) => {
        const es = await req<EngineStatus>("engine.status", { engine });
        return [engine, es.profiles] as const;
      }),
    ),
    req<{ profiles: ProfileSummary[] }>("profile.list", {}).then(
      (r): ProfileSummary[] | string => r.profiles,
      (e: unknown): ProfileSummary[] | string => message(e),
    ),
  ]);
  const profiles: Partial<Record<EngineId, EngineProfile[]>> = {};
  let error = typeof kinds === "string" ? kinds : undefined;
  for (const r of results) {
    if (r.status === "fulfilled") {
      const [engine, rows] = r.value;
      profiles[engine] =
        typeof kinds === "string"
          ? rows
          : rows.map((p) => ({
              ...p,
              kind: kinds.find((k) => k.engine === engine && k.name === p.name)?.kind,
            }));
    } else error = message(r.reason);
  }
  return { profiles, error };
}

async function afterHello(): Promise<void> {
  const s = getState();
  if (s.active) {
    await attach(s.active);
    return;
  }
  const { profiles, error } = await fetchAllProfiles();
  applyProfiles(profiles);
  // a failed engine surfaces on the accounts screen; routing continues
  // on whatever answered
  if (error) patch({ accountsError: error });
  const screen = getState().screen;
  if (screen === "accounts") return;
  if (screen === "sessions") {
    await loadSessions();
    return;
  }
  // initial landing (or reconnect from setup)
  const anyAuthed = Object.values(getState().profiles).some((list) =>
    list.some((p) => p.status === "authenticated"),
  );
  if (!anyAuthed) {
    patch({ screen: "accounts" });
    return;
  }
  try {
    const img = await req<ImageStatus>("image.status", {});
    patch({ image: img });
    if (imageReady(img)) await loadSessions();
    else patch({ screen: "setup" });
  } catch (err) {
    patch({ screen: "setup", imageError: message(err) });
  }
}

export async function refreshAccounts(): Promise<void> {
  const { profiles, error } = await fetchAllProfiles();
  applyProfiles(profiles);
  patch({ accountsError: error });
}

export async function showAccounts(): Promise<void> {
  const sid = getState().active;
  patch({ screen: "accounts", active: undefined });
  if (sid) await detach(sid);
  await refreshAccounts();
}

// The busy-marker key for one engine's account.
export function accountKey(engine: EngineId, name: string): string {
  return `${engine}/${name}`;
}

function accountNameError(engine: EngineId, name: string): string | undefined {
  const s = getState();
  if (!/^[a-z0-9-]+$/.test(name)) {
    return "Use lowercase letters, digits, and dashes only.";
  }
  if (name.length > 32) return "Keep the name under 33 characters.";
  if (s.profiles[engine].some((p) => p.name === name) || s.drafts[engine].includes(name)) {
    return `An account named "${name}" already exists.`;
  }
  return undefined;
}

export function addAccount(engine: EngineId, name: string): string | undefined {
  const err = accountNameError(engine, name);
  if (err) return err;
  const s = getState();
  patch({ drafts: { ...s.drafts, [engine]: [...s.drafts[engine], name] } });
  return undefined;
}

// Creates an env-kind profile server-side at once (unlike oauth drafts,
// which stay client-side until a login materializes them), so the env
// map has a profile to land on.
export async function createEnvAccount(
  engine: EngineId,
  name: string,
): Promise<string | undefined> {
  const err = accountNameError(engine, name);
  if (err) return err;
  try {
    await req("profile.create", { engine, name, kind: "env" });
  } catch (e) {
    return message(e);
  }
  await refreshAccounts();
  return undefined;
}

// The profile's env key names; the values never appear on the wire.
export function fetchEnvKeys(engine: EngineId, name: string): Promise<string[]> {
  return req<{ keys: string[] }>("profile.env", { engine, name }).then((r) => r.keys);
}

// Replaces the profile's env map in full.
export async function saveProfileEnv(
  engine: EngineId,
  name: string,
  env: Record<string, string>,
): Promise<string | undefined> {
  try {
    await req("profile.set_env", { engine, name, env });
  } catch (e) {
    return message(e);
  }
  await refreshAccounts();
  return undefined;
}

async function accountOp(
  engine: EngineId,
  name: string,
  op: () => Promise<void>,
): Promise<void> {
  patch({ accountBusy: accountKey(engine, name), accountsError: undefined });
  try {
    await op();
  } catch (err) {
    patch({ accountsError: message(err) });
  }
  patch({ accountBusy: undefined });
  await refreshAccounts();
}

export function removeProfile(engine: EngineId, name: string): Promise<void> {
  const s = getState();
  if (s.drafts[engine].includes(name)) {
    patch({
      drafts: { ...s.drafts, [engine]: s.drafts[engine].filter((d) => d !== name) },
    });
    return Promise.resolve();
  }
  return accountOp(engine, name, async () => {
    await req("profile.delete", { engine, name });
  });
}

export async function startLogin(engine: EngineId, profile: string): Promise<void> {
  patch({
    loginFlow: {
      loginId: "",
      engine,
      profile,
      instructions: "",
      attempt: 0,
      busy: true,
      invalid: false,
    },
  });
  const mine = (f: { engine: EngineId; profile: string }) =>
    f.engine === engine && f.profile === profile;
  try {
    const r = await req<{ login_id: string }>("engine.login", {
      engine,
      profile,
      method: engineMeta(engine).loginMethod,
    });
    update((s) =>
      s.loginFlow && mine(s.loginFlow) && s.loginFlow.loginId === ""
        ? { ...s, loginFlow: { ...s.loginFlow, loginId: r.login_id } }
        : s,
    );
  } catch (err) {
    update((s) =>
      s.loginFlow && mine(s.loginFlow)
        ? { ...s, loginFlow: { ...s.loginFlow, busy: false, error: message(err) } }
        : s,
    );
  }
}

export async function submitLoginCode(value: string): Promise<void> {
  const flow = getState().loginFlow;
  if (!flow || !flow.loginId || flow.busy) return;
  update((s) =>
    s.loginFlow
      ? { ...s, loginFlow: { ...s.loginFlow, busy: true, invalid: false, error: undefined } }
      : s,
  );
  try {
    await req("login.input", { login_id: flow.loginId, value });
    // stays busy until login.done or a repeat login.prompt arrives
  } catch (err) {
    update((s) =>
      s.loginFlow ? { ...s, loginFlow: { ...s.loginFlow, busy: false, error: message(err) } } : s,
    );
  }
}

export function cancelLogin(): void {
  const flow = getState().loginFlow;
  // Tell the server to tear down the flow so it does not leak a live sandbox.
  // Fire and forget: a not_found just means the flow already ended, and the
  // trailing login.done for a cancelled flow is a no-op once the dialog is gone.
  if (flow && flow.loginId && !flow.done) {
    void req("login.cancel", { login_id: flow.loginId }).catch(() => undefined);
  }
  patch({ loginFlow: undefined });
}

export function retryLogin(): void {
  const flow = getState().loginFlow;
  if (flow) void startLogin(flow.engine, flow.profile);
}

export async function refreshProfiles(): Promise<void> {
  const { profiles } = await fetchAllProfiles();
  applyProfiles(profiles);
}

export interface AccountQuota {
  windows: QuotaWindow[];
  // when the server fetched the report from the provider, unix ms
  fetchedAt?: number;
  // the provider refused the profile's access token; it renews when the
  // account runs a turn or logs in again
  stale?: boolean;
}

// Reads the usage windows out of the provider payload with the engine's
// own parser. Resolves undefined when quota is unavailable; the display
// is best-effort.
export async function fetchAccountQuota(
  engine: EngineId,
  profile: string,
): Promise<AccountQuota | undefined> {
  try {
    const r = await req<EngineUsage>("engine.usage", { engine, profile });
    const windows = engineMeta(engine).quotaWindows(r.usage);
    return windows.length > 0 ? { windows, fetchedAt: r.fetched_at } : undefined;
  } catch (err) {
    return message(err).includes("stale") ? { windows: [], stale: true } : undefined;
  }
}

// The model-list cache key for one engine account.
export function modelKey(engine: EngineId, profile: string): string {
  return `${engine}/${profile}`;
}

const modelFetches = new Set<string>();

// Loads the account's live model list into the store, once per
// engine+profile for the page's lifetime. A failed fetch is remembered
// as null so the form falls back to free-text entry without retrying.
export async function loadModelList(engine: EngineId, profile: string): Promise<void> {
  if (!engineMeta(engine).liveModels || !profile) return;
  const key = modelKey(engine, profile);
  if (modelFetches.has(key) || getState().modelLists[key] !== undefined) return;
  modelFetches.add(key);
  try {
    const r = await req<EngineModels>("engine.models", { engine, profile });
    update((s) => ({ ...s, modelLists: { ...s.modelLists, [key]: r.models } }));
  } catch {
    update((s) => ({ ...s, modelLists: { ...s.modelLists, [key]: null } }));
  } finally {
    modelFetches.delete(key);
  }
}

export async function setSessionProfile(
  sid: string,
  engine: EngineId,
  profile: string,
): Promise<string | undefined> {
  try {
    await req("session.set_profile", { session: sid, engine, profile });
    return undefined;
  } catch (err) {
    return message(err);
  }
}

export async function refreshImage(): Promise<void> {
  try {
    const img = await req<ImageStatus>("image.status", {});
    patch({ image: img, imageError: undefined });
    if (imageReady(img)) await loadSessions();
  } catch (err) {
    patch({ imageError: message(err) });
  }
}

export async function runImageAction(kind: "build" | "fetch"): Promise<void> {
  patch({ imageBusy: kind, imageError: undefined });
  try {
    await req(kind === "build" ? "image.build" : "image.fetch", {});
    patch({ imageBusy: undefined });
    await refreshImage();
  } catch (err) {
    patch({ imageBusy: undefined, imageError: message(err) });
  }
}

export async function loadSessions(): Promise<void> {
  void loadKits();
  try {
    const r = await req<{ sessions: SessionSummary[] }>("session.list", {});
    patch({ sessions: r.sessions, sessionsError: undefined, screen: "sessions" });
  } catch (err) {
    patch({ sessionsError: message(err), screen: "sessions" });
  }
}

// Loads the kit rows for the session form's picker.
export async function loadKits(): Promise<void> {
  try {
    const r = await req<{ kits: KitRow[] }>("kit.list", {});
    patch({ kits: r.kits });
  } catch {
    // a daemon without kit.list answers unsupported; the form falls
    // back to free-text entry
    patch({ kits: null });
  }
}

export async function createSession(form: {
  engine: EngineId;
  prompt: string;
  model: string;
  effort: string;
  kit: string;
  workspace: string;
  // account per engine the session may run on; the starting engine's
  // entry is required, the rest enable a later engine switch
  profiles: Partial<Record<EngineId, string>>;
  resultSchema?: Record<string, unknown>;
  egress: EgressPolicy;
}): Promise<void> {
  patch({ createBusy: true, createError: undefined });
  const data: Record<string, unknown> = {
    engine: form.engine,
    prompt: form.prompt,
    profiles: form.profiles,
    deltas: true,
  };
  const effort = form.effort.trim();
  const kit = form.kit.trim();
  if (form.model.trim()) data.model = form.model.trim();
  if (effort) data.effort = effort;
  if (kit) data.kit = kit;
  if (form.workspace.trim()) data.workspace = form.workspace.trim();
  if (form.resultSchema) data.result_schema = form.resultSchema;
  const { egress } = form;
  if (egress.mode || egress.allow.length > 0 || egress.deny.length > 0) {
    const policy: Record<string, unknown> = {};
    if (egress.mode) policy.mode = egress.mode;
    if (egress.allow.length > 0) policy.allow = egress.allow;
    if (egress.deny.length > 0) policy.deny = egress.deny;
    data.egress = policy;
  }
  try {
    const r = await req<{ session: string }>("session.create", data);
    update((s) => ({
      ...s,
      createBusy: false,
      sessionEgress: { ...s.sessionEgress, [r.session]: egress },
    }));
    // the session screen reads the new session's summary (engine, named
    // profiles) from state.sessions, so refresh the list before opening;
    // screen stays untouched to not fight the navigation
    try {
      const list = await req<{ sessions: SessionSummary[] }>("session.list", {});
      patch({ sessions: list.sessions });
    } catch {
      /* the summary lands with the next list refresh */
    }
    await openSession(r.session);
  } catch (err) {
    patch({ createBusy: false, createError: message(err) });
  }
}

export async function openSession(sid: string): Promise<void> {
  update((s) => ({
    ...s,
    active: sid,
    screen: "session",
    sendError: undefined,
    timelines: s.timelines[sid] ? s.timelines : { ...s.timelines, [sid]: emptyTimeline(sid) },
  }));
  await attach(sid);
}

async function attach(sid: string): Promise<void> {
  const t = getState().timelines[sid];
  try {
    const r = await req<{ last_seq: number; lineage?: unknown }>("session.attach", {
      session: sid,
      after_seq: t?.lastSeq ?? 0,
    });
    const lineage = asLineage(r.lineage);
    if (lineage) {
      // the persisted session.lineage event may have added the
      // mechanism already; keep it
      update((s) => {
        const tl = s.timelines[sid];
        if (!tl) return s;
        const merged = { parent: lineage.parent, seq: lineage.seq, mechanism: tl.lineage?.mechanism };
        return { ...s, timelines: { ...s.timelines, [sid]: { ...tl, lineage: merged } } };
      });
    }
  } catch (err) {
    patch({ sendError: `attach failed: ${message(err)}` });
  }
}

async function detach(sid: string): Promise<void> {
  try {
    await req("session.detach", { session: sid });
  } catch {
    /* detach is best-effort */
  }
}

export async function backToList(): Promise<void> {
  const sid = getState().active;
  patch({ active: undefined, sendError: undefined });
  if (sid) await detach(sid);
  await loadSessions();
}

export async function sendText(
  sid: string,
  text: string,
  model?: string,
  effort?: string,
  engine?: string,
): Promise<void> {
  patch({ sendError: undefined });
  const data: Record<string, unknown> = { session: sid, text };
  if (model?.trim()) data.model = model.trim();
  if (effort?.trim()) data.effort = effort.trim();
  if (engine) data.engine = engine;
  try {
    await req("session.send", data);
  } catch (err) {
    patch({ sendError: message(err) });
    throw err;
  }
}

export async function runQueued(
  sid: string,
  messages: string[],
  model?: string,
  effort?: string,
  engine?: string,
): Promise<void> {
  patch({ sendError: undefined });
  const data: SessionRunData = { session: sid, messages };
  if (model?.trim()) data.model = model.trim();
  if (effort?.trim()) data.effort = effort.trim();
  if (engine) data.engine = engine;
  try {
    await req("session.run", data);
  } catch (err) {
    patch({ sendError: message(err) });
    throw err;
  }
}

// Cancels the running turn(s) without killing the session: it settles to idle
// and the same conversation resumes on the next message. agent omitted stops all.
export async function interruptSession(sid: string, agent?: string): Promise<void> {
  patch({ sendError: undefined });
  const data: SessionInterruptData = { session: sid };
  if (agent) data.agent = agent;
  try {
    await req("session.interrupt", data);
  } catch (err) {
    patch({ sendError: message(err) });
    throw err;
  }
}

// Forks a session at the given boundary (absent means the newest one)
// and opens the fork. `prefill` seeds the fork's composer with the
// message being edited. Resolves to an error message on failure, so the
// dialog that issued the fork can show it.
export async function forkSession(
  sid: string,
  seq: number | undefined,
  workspace: ForkWorkspace,
  prefill?: string,
): Promise<string | undefined> {
  const data: Record<string, unknown> = { session: sid, workspace };
  if (seq !== undefined) data.seq = seq;
  let fork: SessionForkOk;
  try {
    fork = await req<SessionForkOk>("session.fork", data);
  } catch (err) {
    return message(err);
  }
  // the session screen reads the fork's summary from state.sessions, so
  // refresh the list before opening
  try {
    const list = await req<{ sessions: SessionSummary[] }>("session.list", {});
    patch({ sessions: list.sessions });
  } catch {
    /* the summary lands with the next list refresh */
  }
  if (prefill !== undefined) {
    patch({ composerPrefill: { sid: fork.session, text: prefill } });
  }
  await openSession(fork.session);
  return undefined;
}

export async function killSession(sid: string): Promise<void> {
  try {
    await req("session.kill", { session: sid });
  } catch (err) {
    patch({ sendError: `kill failed: ${message(err)}` });
  }
}

export async function deleteSession(sid: string): Promise<void> {
  try {
    await req("session.delete", { session: sid });
    await loadSessions();
  } catch (err) {
    patch({ sessionsError: `delete failed: ${message(err)}` });
  }
}

// One `fs.list` entry as the wire carries it.
interface WireFsEntry {
  name: string;
  kind: "dir" | "file" | "symlink" | "other";
  size: number;
  mtime: string;
}

// Lists one level of the session workspace over `fs.list`, mtimes
// folded to unix seconds for display.
export async function listFiles(sid: string, path: string): Promise<FileEntry[]> {
  const data: Record<string, unknown> = { session: sid };
  if (path) data.path = path;
  const r = await req<{ entries: WireFsEntry[] }>("fs.list", data);
  return r.entries.map((e) => {
    const parsed = Date.parse(e.mtime);
    return { ...e, mtime: Number.isNaN(parsed) ? 0 : Math.floor(parsed / 1000) };
  });
}

// One fs.read window request; the server clamps larger windows anyway.
const FS_WINDOW = 262144;

function decodeBase64(data: string): Uint8Array<ArrayBuffer> {
  const bin = atob(data);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

// A workspace file's bytes, read over repeated `fs.read` windows until
// eof or `maxBytes`, whichever comes first.
export async function readWorkspaceFile(
  sid: string,
  path: string,
  maxBytes: number,
): Promise<{ bytes: Uint8Array<ArrayBuffer>; size: number; truncated: boolean }> {
  const chunks: Uint8Array<ArrayBuffer>[] = [];
  let offset = 0;
  for (;;) {
    const r = await req<{ data: string; eof: boolean; size: number }>("fs.read", {
      session: sid,
      path,
      offset,
      len: FS_WINDOW,
    });
    const chunk = decodeBase64(r.data);
    chunks.push(chunk);
    offset += chunk.length;
    const truncated = !r.eof && offset >= maxBytes;
    if (r.eof || truncated) {
      const bytes = new Uint8Array(offset);
      let at = 0;
      for (const c of chunks) {
        bytes.set(c, at);
        at += c.length;
      }
      return { bytes, size: r.size, truncated };
    }
  }
}

// Downloads a workspace file through the browser: the bytes are read
// over the wire and handed to a one-shot object URL.
export async function downloadWorkspaceFile(sid: string, path: string): Promise<void> {
  const { bytes } = await readWorkspaceFile(sid, path, Number.MAX_SAFE_INTEGER);
  const url = URL.createObjectURL(new Blob([bytes]));
  const a = document.createElement("a");
  a.href = url;
  a.download = path.split("/").pop() ?? path;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 0);
}

export async function answerQuestion(
  sid: string,
  questionId: string,
  answers: QuestionAnswers,
): Promise<void> {
  try {
    await req("question.answer", { question_id: questionId, answers });
    updateItem(
      sid,
      (it) => it.kind === "question" && it.questionId === questionId,
      (it) => (it.kind === "question" ? { ...it, answered: true, answers, error: undefined } : it),
    );
  } catch (err) {
    updateItem(
      sid,
      (it) => it.kind === "question" && it.questionId === questionId,
      (it) => (it.kind === "question" ? { ...it, error: message(err) } : it),
    );
  }
}

export async function answerApproval(
  sid: string,
  approvalId: string,
  allow: boolean,
  reason: string,
): Promise<void> {
  const data: Record<string, unknown> = { approval_id: approvalId, allow };
  if (reason.trim()) data.reason = reason.trim();
  try {
    await req("approval.answer", data);
    updateItem(
      sid,
      (it) => it.kind === "approval" && it.approvalId === approvalId,
      (it) => (it.kind === "approval" ? { ...it, decided: true, allow, error: undefined } : it),
    );
  } catch (err) {
    updateItem(
      sid,
      (it) => it.kind === "approval" && it.approvalId === approvalId,
      (it) => (it.kind === "approval" ? { ...it, error: message(err) } : it),
    );
  }
}
