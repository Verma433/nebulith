import { describe, expect, it } from "vitest";
import type { Run } from "@/lib/api/types";
import { queuePosition, validPriority } from "./queue";

function run(id: string, minute: number, extra: Partial<Run> = {}): Run {
  return {
    id,
    name: id,
    target: "local",
    status: "queued",
    created_at: new Date(minute * 60_000).toISOString(),
    started_at: null,
    finished_at: null,
    last_seq: 0,
    step: null,
    max_steps: null,
    error: null,
    directory: null,
    priority: 0,
    waiting: true,
    gpu_hours: 0,
    ...extra,
  };
}

describe("queuePosition", () => {
  it("orders by priority, then submission time, per target", () => {
    const early = run("a", 1);
    const late = run("b", 2);
    const urgent = run("c", 3, { priority: 5 });
    const elsewhere = run("d", 0, { target: "gpu-box" });
    const runs = [early, late, urgent, elsewhere];

    expect(queuePosition(urgent, runs)).toBe(1);
    expect(queuePosition(early, runs)).toBe(2);
    expect(queuePosition(late, runs)).toBe(3);
    expect(queuePosition(elsewhere, runs)).toBe(1);
  });

  it("is empty for runs the agent already has", () => {
    expect(queuePosition(run("a", 1, { waiting: false, status: "running" }), [])).toBeNull();
  });
});

describe("validPriority", () => {
  it("accepts integers within the API's range", () => {
    expect(validPriority("10")).toBe(10);
    expect(validPriority("-3")).toBe(-3);
    expect(validPriority("1.5")).toBeNull();
    expect(validPriority("5000")).toBeNull();
    expect(validPriority("")).toBeNull();
  });
});
