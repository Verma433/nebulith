import { type Connection, streamUrl } from "@/lib/api/client";
import type { Run, RunEvent, StreamMessage } from "@/lib/api/types";

export type StreamState = "connecting" | "live" | "reconnecting" | "ended" | "rejected";

export interface StreamSnapshot {
  run: Run | null;
  events: readonly RunEvent[];
  state: StreamState;
}

const SUBPROTOCOL = "nebulith.v1";
const REJECTED_CODES = new Set([1008, 4404]);
const MAX_BACKOFF_MS = 10000;

export class RunStream {
  private socket: WebSocket | null = null;
  private timer: ReturnType<typeof setTimeout> | undefined;
  private attempts = 0;
  private stopped = true;
  private events: RunEvent[] = [];
  private snapshot: StreamSnapshot = { run: null, events: [], state: "connecting" };
  private readonly listeners = new Set<() => void>();

  constructor(
    private readonly connection: Connection,
    private readonly runId: string,
  ) {}

  start(): void {
    if (!this.stopped) return;
    this.stopped = false;
    if (this.snapshot.state !== "ended") this.open();
  }

  stop(): void {
    this.stopped = true;
    clearTimeout(this.timer);
    this.socket?.close();
    this.socket = null;
  }

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };

  getSnapshot = (): StreamSnapshot => this.snapshot;

  private open(): void {
    const after = this.events.at(-1)?.seq ?? 0;
    const path = `/api/v1/runs/${encodeURIComponent(this.runId)}/events/stream?after_seq=${after}`;
    const protocols = this.connection.token
      ? [SUBPROTOCOL, `bearer.${this.connection.token}`]
      : [SUBPROTOCOL];
    const socket = new WebSocket(streamUrl(this.connection, path), protocols);
    this.socket = socket;
    socket.onopen = () => {
      this.attempts = 0;
      this.publish({ state: "live" });
    };
    socket.onmessage = (message) => this.receive(JSON.parse(String(message.data)) as StreamMessage);
    socket.onclose = (event) => {
      if (this.socket !== socket) return;
      this.socket = null;
      if (this.stopped || this.snapshot.state === "ended") return;
      if (REJECTED_CODES.has(event.code)) {
        this.publish({ state: "rejected" });
        return;
      }
      this.publish({ state: "reconnecting" });
      const delay = Math.min(MAX_BACKOFF_MS, 1000 * 2 ** this.attempts);
      this.attempts += 1;
      this.timer = setTimeout(() => this.open(), delay);
    };
  }

  private receive(message: StreamMessage): void {
    if (message.type === "end") {
      this.publish({ run: message.run, state: "ended" });
      return;
    }
    const last = this.events.at(-1)?.seq ?? 0;
    const fresh = message.events.filter((event) => event.seq > last);
    if (fresh.length) this.events = [...this.events, ...fresh];
    this.publish({ run: message.run, events: this.events });
  }

  private publish(change: Partial<StreamSnapshot>): void {
    this.snapshot = { ...this.snapshot, ...change };
    for (const listener of this.listeners) listener();
  }
}
