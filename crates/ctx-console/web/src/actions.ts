import {
  dispatchEvent,
  emptyTimeline,
  getState,
  patch,
  update,
  updateItem,
} from "./store";
import type {
  EngineProfile,
  EngineStatus,
  EngineUsage,
  EventFrame,
  FileListing,
  ImageStatus,
  LoginStatus,
  SessionInterruptData,
  SessionRunData,
  SessionSummary,
} from "./wire";
import { WireClient } from "./ws";

let client: WireClient | null = null;

async function getJson<T>(url: string): Promise<T> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url} returned ${res.status}`);
  return (await res.json()) as T;
}

async function postJson<T>(url: string): Promise<T> {
  const res = await fetch(url, { method: "POST" });
  if (!res.ok) throw new Error(`${url} returned ${res.status}`);
  return (await res.json()) as T;
}

function message(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

export function boot(): void {
  patch({ screen: "boot", bootError: undefined });
  connect();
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

function connect(): void {
  if (client) return;
  patch({ wsStatus: "connecting" });
  client = new WireClient({
    onEvent: onWireEvent,
    onReady: () => {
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

function applyProfiles(profiles: EngineProfile[]): void {
  update((s) => ({
    ...s,
    profiles,
    drafts: s.drafts.filter((d) => !profiles.some((p) => p.name === d)),
  }));
}

async function refreshHostLogin(): Promise<void> {
  try {
    const login = await getJson<LoginStatus>("/api/login");
    patch({ hostLoginAvailable: login.host_login_available });
  } catch {
    /* host import stays hidden when the probe fails */
  }
}

async function afterHello(): Promise<void> {
  const s = getState();
  if (s.active) {
    await attach(s.active);
    return;
  }
  void refreshHostLogin();
  try {
    const es = await req<EngineStatus>("engine.status", { engine: "claude" });
    applyProfiles(es.profiles);
  } catch (err) {
    if (getState().screen === "boot") {
      patch({ screen: "accounts", accountsError: message(err) });
    }
    return;
  }
  const screen = getState().screen;
  if (screen === "accounts") return;
  if (screen === "sessions") {
    await loadSessions();
    return;
  }
  // initial landing (or reconnect from setup)
  if (!getState().profiles.some((p) => p.status === "authenticated")) {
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
  void refreshHostLogin();
  try {
    const es = await req<EngineStatus>("engine.status", { engine: "claude" });
    applyProfiles(es.profiles);
    patch({ accountsError: undefined });
  } catch (err) {
    patch({ accountsError: message(err) });
  }
}

export async function showAccounts(): Promise<void> {
  const sid = getState().active;
  patch({ screen: "accounts", active: undefined });
  if (sid) await detach(sid);
  await refreshAccounts();
}

export function addAccount(name: string): string | undefined {
  const s = getState();
  if (!/^[a-z0-9-]+$/.test(name)) {
    return "Use lowercase letters, digits, and dashes only.";
  }
  if (name.length > 32) return "Keep the name under 33 characters.";
  if (s.profiles.some((p) => p.name === name) || s.drafts.includes(name)) {
    return `An account named "${name}" already exists.`;
  }
  patch({ drafts: [...s.drafts, name] });
  return undefined;
}

async function accountOp(name: string, op: () => Promise<void>): Promise<void> {
  patch({ accountBusy: name, accountsError: undefined });
  try {
    await op();
  } catch (err) {
    patch({ accountsError: message(err) });
  }
  patch({ accountBusy: undefined });
  await refreshAccounts();
}

export function importProfileLogin(name: string): Promise<void> {
  return accountOp(name, async () => {
    const r = await postJson<{ ok: boolean; error?: string }>(
      `/api/login/import?profile=${encodeURIComponent(name)}`,
    );
    if (!r.ok) throw new Error(r.error ?? "import failed");
  });
}

export function logoutProfile(name: string): Promise<void> {
  return accountOp(name, async () => {
    await postJson<{ ok: boolean }>(`/api/logout?profile=${encodeURIComponent(name)}`);
  });
}

export function removeProfile(name: string): Promise<void> {
  const s = getState();
  if (s.drafts.includes(name)) {
    patch({ drafts: s.drafts.filter((d) => d !== name) });
    return Promise.resolve();
  }
  return accountOp(name, async () => {
    await req("profile.delete", { engine: "claude", name });
  });
}

export async function startLogin(profile: string): Promise<void> {
  patch({
    loginFlow: {
      loginId: "",
      engine: "claude",
      profile,
      instructions: "",
      attempt: 0,
      busy: true,
      invalid: false,
    },
  });
  try {
    const r = await req<{ login_id: string }>("engine.login", {
      engine: "claude",
      profile,
      method: "oauth",
    });
    update((s) =>
      s.loginFlow && s.loginFlow.profile === profile && s.loginFlow.loginId === ""
        ? { ...s, loginFlow: { ...s.loginFlow, loginId: r.login_id } }
        : s,
    );
  } catch (err) {
    update((s) =>
      s.loginFlow && s.loginFlow.profile === profile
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
  if (flow) void startLogin(flow.profile);
}

export async function refreshProfiles(): Promise<void> {
  try {
    const es = await req<EngineStatus>("engine.status", { engine: "claude" });
    applyProfiles(es.profiles);
  } catch {
    /* keep the last known account list */
  }
}

export interface QuotaWindow {
  label: string;
  percent: number;
  resetsAt?: string;
}

export interface AccountQuota {
  windows: QuotaWindow[];
  // when the server fetched the report from the provider, unix ms
  fetchedAt?: number;
  // the provider refused the profile's access token; it renews when the
  // account runs a turn or logs in again
  stale?: boolean;
}

const KIND_LABEL: Record<string, string> = { session: "5h", weekly_all: "7d" };

// Every limit entry gets a label without knowing the model list: the
// window base from its kind/group, plus the scoped model's display name
// when the entry carries one.
function windowLabel(entry: Record<string, unknown>): string {
  const kind = typeof entry.kind === "string" ? entry.kind : "";
  const group = typeof entry.group === "string" ? entry.group : "";
  const base =
    KIND_LABEL[kind] ??
    (group === "session" ? "5h" : group === "weekly" ? "7d" : kind || group || "limit");
  const scope = entry.scope as
    | { model?: { display_name?: unknown; id?: unknown }; surface?: unknown }
    | null
    | undefined;
  const model =
    scope && typeof scope.model?.display_name === "string"
      ? scope.model.display_name
      : scope && typeof scope.model?.id === "string"
        ? scope.model.id
        : undefined;
  return model ? `${base} ${model}` : base;
}

function limitWindows(limits: unknown): QuotaWindow[] {
  if (!Array.isArray(limits)) return [];
  const windows: QuotaWindow[] = [];
  for (const entry of limits) {
    if (!entry || typeof entry !== "object") continue;
    const e = entry as Record<string, unknown>;
    if (typeof e.percent !== "number") continue;
    windows.push({
      label: windowLabel(e),
      percent: e.percent,
      resetsAt: typeof e.resets_at === "string" ? e.resets_at : undefined,
    });
  }
  return windows;
}

// The older payload shape: flat `five_hour` / `seven_day` / `seven_day_*`
// objects, enumerated by key pattern rather than a known model list.
function flatWindows(usage: Record<string, unknown>): QuotaWindow[] {
  const windows: QuotaWindow[] = [];
  for (const [key, value] of Object.entries(usage)) {
    const label =
      key === "five_hour"
        ? "5h"
        : key === "seven_day"
          ? "7d"
          : key.startsWith("seven_day_")
            ? `7d ${key.slice("seven_day_".length).replace(/_/g, " ")}`
            : undefined;
    if (!label || !value || typeof value !== "object") continue;
    const v = value as { utilization?: unknown; resets_at?: unknown };
    if (typeof v.utilization !== "number") continue;
    windows.push({
      label,
      percent: v.utilization,
      resetsAt: typeof v.resets_at === "string" ? v.resets_at : undefined,
    });
  }
  return windows;
}

// Reads every usage window out of the provider payload: the structured
// limits array when present, the flat utilization fields as the fallback.
// Resolves undefined when quota is unavailable; the display is
// best-effort.
export async function fetchAccountQuota(profile: string): Promise<AccountQuota | undefined> {
  try {
    const r = await req<EngineUsage>("engine.usage", { engine: "claude", profile });
    const windows = limitWindows(r.usage.limits);
    if (windows.length === 0) windows.push(...flatWindows(r.usage));
    return windows.length > 0 ? { windows, fetchedAt: r.fetched_at } : undefined;
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return message.includes("stale") ? { windows: [], stale: true } : undefined;
  }
}

export async function setSessionProfile(sid: string, profile: string): Promise<string | undefined> {
  try {
    await req("session.set_profile", { session: sid, engine: "claude", profile });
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
  try {
    const r = await req<{ sessions: SessionSummary[] }>("session.list", {});
    patch({ sessions: r.sessions, sessionsError: undefined, screen: "sessions" });
  } catch (err) {
    patch({ sessionsError: message(err), screen: "sessions" });
  }
}

export async function createSession(form: {
  prompt: string;
  model: string;
  workspace: string;
  profile: string;
  resultSchema?: Record<string, unknown>;
}): Promise<void> {
  patch({ createBusy: true, createError: undefined });
  const data: Record<string, unknown> = {
    engine: "claude",
    prompt: form.prompt,
    profiles: { claude: form.profile },
    deltas: true,
  };
  if (form.model.trim()) data.model = form.model.trim();
  if (form.workspace.trim()) data.workspace = form.workspace.trim();
  if (form.resultSchema) data.result_schema = form.resultSchema;
  try {
    const r = await req<{ session: string }>("session.create", data);
    patch({ createBusy: false });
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
    await req("session.attach", { session: sid, after_seq: t?.lastSeq ?? 0 });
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

export async function sendText(sid: string, text: string, model?: string): Promise<void> {
  patch({ sendError: undefined });
  const data: Record<string, unknown> = { session: sid, text };
  if (model?.trim()) data.model = model.trim();
  try {
    await req("session.send", data);
  } catch (err) {
    patch({ sendError: message(err) });
    throw err;
  }
}

export async function runQueued(sid: string, messages: string[], model?: string): Promise<void> {
  patch({ sendError: undefined });
  const data: SessionRunData = { session: sid, messages };
  if (model?.trim()) data.model = model.trim();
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

// Uploads a file into the session workspace; resolves to the
// workspace-relative path it was written under.
export async function uploadFile(sid: string, file: File): Promise<string> {
  const url = `/api/sessions/${encodeURIComponent(sid)}/files/upload?name=${encodeURIComponent(file.name)}`;
  const res = await fetch(url, { method: "POST", body: file });
  const raw: unknown = await res.json().catch(() => undefined);
  let path: string | undefined;
  let error: string | undefined;
  if (raw && typeof raw === "object") {
    if ("path" in raw && typeof raw.path === "string") path = raw.path;
    if ("error" in raw && typeof raw.error === "string") error = raw.error;
  }
  if (!res.ok || !path) throw new Error(error ?? `upload returned ${res.status}`);
  return path;
}

export function listFiles(sid: string, path: string): Promise<FileListing> {
  const q = path ? `?path=${encodeURIComponent(path)}` : "";
  return getJson<FileListing>(`/api/sessions/${encodeURIComponent(sid)}/files${q}`);
}

export function rawFileUrl(sid: string, path: string, download = false): string {
  const base = `/api/sessions/${encodeURIComponent(sid)}/files/raw?path=${encodeURIComponent(path)}`;
  return download ? `${base}&download=1` : base;
}

export async function answerQuestion(
  sid: string,
  questionId: string,
  answer: unknown,
): Promise<void> {
  try {
    await req("question.answer", { question_id: questionId, answer });
    updateItem(
      sid,
      (it) => it.kind === "question" && it.questionId === questionId,
      (it) => (it.kind === "question" ? { ...it, answered: true, answer, error: undefined } : it),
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
