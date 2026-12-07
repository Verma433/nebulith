import { describe, expect, it } from "vitest";
import type { RunEvent } from "@/lib/api/types";
import { restartSummary } from "./restarts";

function event(seq: number, type: RunEvent["type"], data: Record<string, unknown> = {}): RunEvent {
  return { seq, ts: "2026-12-06T00:00:00Z", type, step: null, data };
}

describe("restartSummary", () => {
  it("is empty for a run that never restarted", () => {
    expect(restartSummary([event(1, "run.started")])).toEqual({
      count: 0,
      reason: undefined,
      checkpoint: null,
    });
  });

  it("counts restarts and reports the latest reason and checkpoint", () => {
    const summary = restartSummary([
      event(1, "run.started"),
      event(2, "run.restarting", { reason: "preempted", checkpoint: "/c/checkpoint-5" }),
      event(3, "run.started"),
      event(4, "run.restarting", { reason: "node failure" }),
    ]);
    expect(summary).toEqual({ count: 2, reason: "node failure", checkpoint: null });
  });
});
