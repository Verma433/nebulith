import { describe, expect, it } from "vitest";
import type { RunEvent } from "@/lib/api/types";
import { remaining } from "./eta";

let seq = 0;
function event(type: RunEvent["type"], second: number, step?: number): RunEvent {
  seq += 1;
  return { seq, type, step: step ?? null, ts: new Date(second * 1000).toISOString(), data: {} };
}

describe("remaining", () => {
  it("projects the measured step rate onto the steps left", () => {
    const events = [event("run.started", 0), event("metric", 10, 10), event("metric", 30, 30)];
    expect(remaining(events, 100)).toBe(70);
  });

  it("needs two metrics and a step budget", () => {
    expect(remaining([event("metric", 10, 10)], 100)).toBeNull();
    expect(remaining([event("metric", 10, 10), event("metric", 20, 20)], null)).toBeNull();
  });

  it("measures only since the latest start, so restarts do not skew the rate", () => {
    const events = [
      event("run.started", 0),
      event("metric", 10, 10),
      event("metric", 20, 20),
      event("run.started", 500),
      event("metric", 510, 20),
      event("metric", 530, 40),
    ];
    expect(remaining(events, 100)).toBe(60);
  });
});
