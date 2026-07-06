import {
  dispatchEvent,
  emptyTimeline,
  getState,
  patch,
  update,
  updateItem,
} from "./store";
import type { FileListing, ImageStatus, LoginStatus, SessionSummary } from "./wire";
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

export async function boot(): Promise<void> {
  patch({ screen: "boot", bootError: undefined });
  let login: LoginStatus;
  try {
    login = await getJson<LoginStatus>("/api/login");
  } catch (err) {
    patch({ bootError: `The server is not reachable (${message(err)}).` });
    return;
  }
  patch({ login });
  if (login.logged_in) connect();
  else patch({ screen: "login" });
}

export async function recheckLogin(): Promise<void> {
  patch({ loginError: undefined });
  try {
    const login = await getJson<LoginStatus>("/api/login");
    patch({ login });
    if (login.logged_in) connect();
  } catch (err) {
    patch({ loginError: message(err) });
  }
}

export async function importLogin(): Promise<void> {
  patch({ loginBusy: true, loginError: undefined });
  try {
    const r = await postJson<{ ok: boolean; error?: string }>("/api/login/import");
    if (!r.ok) {
      patch({ loginBusy: false, loginError: r.error ?? "import failed" });
      return;
    }
    patch({ loginBusy: false });
    await recheckLogin();
  } catch (err) {
    patch({ loginBusy: false, loginError: message(err) });
  }
}

export async function logout(): Promise<void> {
  try {
    await postJson<{ ok: boolean }>("/api/logout");
  } catch {
    return;
  }
  client?.stop();
  client = null;
  patch({ screen: "login", wsStatus: "idle", active: undefined });
  await recheckLogin();
}

function connect(): void {
  if (client) return;
  patch({ wsStatus: "connecting" });
  client = new WireClient({
    onEvent: dispatchEvent,
    onReady: () => {
      patch({ wsStatus: "open" });
      void afterHello();
    },
    onDown: () => patch({ wsStatus: "down" }),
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

async function afterHello(): Promise<void> {
  const s = getState();
  if (s.active) {
    await attach(s.active);
    return;
  }
  if (s.screen === "sessions") {
    await loadSessions();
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
  resultSchema?: Record<string, unknown>;
}): Promise<void> {
  patch({ createBusy: true, createError: undefined });
  const data: Record<string, unknown> = {
    engine: "claude",
    prompt: form.prompt,
    profiles: { claude: "default" },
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

export async function backToList(): Promise<void> {
  const sid = getState().active;
  patch({ active: undefined, sendError: undefined });
  if (sid) {
    try {
      await req("session.detach", { session: sid });
    } catch {
      /* detach is best-effort */
    }
  }
  await loadSessions();
}

export async function sendText(sid: string, text: string): Promise<void> {
  patch({ sendError: undefined });
  try {
    await req("session.send", { session: sid, text });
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
