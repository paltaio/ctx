import type { EventFrame, RequestFrame, ServerFrame } from "./wire";

interface Handlers {
  onEvent: (ev: EventFrame) => void;
  onReady: () => void;
  onDown: () => void;
}

interface Pending {
  resolve: (data: unknown) => void;
  reject: (err: Error) => void;
}

export class WireClient {
  private ws: WebSocket | null = null;
  private nextId = 1;
  private pending = new Map<string, Pending>();
  private attempts = 0;
  private stopped = false;
  private timer: ReturnType<typeof setTimeout> | null = null;

  constructor(private handlers: Handlers) {}

  start(): void {
    this.stopped = false;
    this.open();
  }

  stop(): void {
    this.stopped = true;
    if (this.timer) clearTimeout(this.timer);
    this.ws?.close();
    this.ws = null;
    this.failPending(new Error("connection closed"));
  }

  request<T = unknown>(type: string, data: unknown): Promise<T> {
    const ws = this.ws;
    if (!ws || ws.readyState !== WebSocket.OPEN) {
      return Promise.reject(new Error("not connected"));
    }
    const id = String(this.nextId++);
    const promise = new Promise<T>((resolve, reject) => {
      this.pending.set(id, { resolve: resolve as (d: unknown) => void, reject });
    });
    const frame: RequestFrame = { kind: "req", v: 2, id, type, data };
    ws.send(JSON.stringify(frame));
    return promise;
  }

  private open(): void {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws`);
    this.ws = ws;
    ws.onopen = () => {
      // hello must be the first request on every (re)connection
      this.request("hello", { proto: [2] }).then(
        () => {
          this.attempts = 0;
          this.handlers.onReady();
        },
        () => ws.close(),
      );
    };
    ws.onmessage = (msg) => {
      let frame: ServerFrame;
      try {
        frame = JSON.parse(String(msg.data)) as ServerFrame;
      } catch {
        return;
      }
      if (frame.kind === "event") {
        this.handlers.onEvent(frame);
        return;
      }
      if (frame.kind !== "res") return;
      const p = this.pending.get(frame.id);
      if (!p) return;
      this.pending.delete(frame.id);
      if (frame.ok) p.resolve(frame.data);
      else p.reject(new Error(`${frame.error.code}: ${frame.error.message}`));
    };
    ws.onclose = () => {
      if (this.ws === ws) this.ws = null;
      this.failPending(new Error("connection lost"));
      if (this.stopped) return;
      this.handlers.onDown();
      const delay = Math.min(500 * 2 ** this.attempts, 8000);
      this.attempts += 1;
      this.timer = setTimeout(() => this.open(), delay);
    };
  }

  private failPending(err: Error): void {
    for (const p of this.pending.values()) p.reject(err);
    this.pending.clear();
  }
}
