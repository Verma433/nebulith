import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Run } from "@/lib/api/types";
import { RunStream } from "./stream";

class FakeSocket {
  static instances: FakeSocket[] = [];
  onopen: (() => void) | null = null;
  onmessage: ((message: { data: string }) => void) | null = null;
  onclose: ((event: { code: number }) => void) | null = null;

  constructor(
    readonly url: string,
    readonly protocols: string[],
  ) {
    FakeSocket.instances.push(this);
  }

  close() {
    this.onclose?.({ code: 1000 });
  }

  send(message: object) {
    this.onmessage?.({ data: JSON.stringify(message) });
  }
}

const run = { id: "r1", status: "running" } as Run;
const event = (seq: number) => ({
  seq,
  ts: "2026-01-01T00:00:00Z",
  type: "metric",
  step: seq,
  data: {},
});

describe("RunStream", () => {
  beforeEach(() => {
    FakeSocket.instances = [];
    vi.stubGlobal("WebSocket", FakeSocket);
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it("authenticates with subprotocols and accumulates events without duplicates", () => {
    const stream = new RunStream({ baseUrl: "http://host:1", token: "secret" }, "r1");
    stream.start();
    const socket = FakeSocket.instances[0] as FakeSocket;
    expect(socket.url).toBe("ws://host:1/api/v1/runs/r1/events/stream?after_seq=0");
    expect(socket.protocols).toEqual(["nebulith.v1", "bearer.secret"]);

    socket.onopen?.();
    socket.send({ type: "update", run, events: [event(1), event(2)] });
    socket.send({ type: "update", run, events: [event(2), event(3)] });
    expect(stream.getSnapshot().events.map((item) => item.seq)).toEqual([1, 2, 3]);
    expect(stream.getSnapshot().state).toBe("live");

    socket.send({ type: "end", run: { ...run, status: "succeeded" } });
    expect(stream.getSnapshot()).toMatchObject({ state: "ended", run: { status: "succeeded" } });
  });

  it("reconnects after a drop and resumes from the last sequence", () => {
    const stream = new RunStream({ baseUrl: "http://host:1", token: "t" }, "r1");
    stream.start();
    const first = FakeSocket.instances[0] as FakeSocket;
    first.send({ type: "update", run, events: [event(1), event(2)] });
    first.onclose?.({ code: 1006 });
    expect(stream.getSnapshot().state).toBe("reconnecting");

    vi.advanceTimersByTime(1000);
    expect(FakeSocket.instances[1]?.url).toContain("after_seq=2");
    stream.stop();
  });

  it("stops retrying when the server rejects the stream", () => {
    const stream = new RunStream({ baseUrl: "http://host:1", token: "t" }, "r1");
    stream.start();
    FakeSocket.instances[0]?.onclose?.({ code: 1008 });
    vi.advanceTimersByTime(20000);
    expect(stream.getSnapshot().state).toBe("rejected");
    expect(FakeSocket.instances).toHaveLength(1);
  });
});
