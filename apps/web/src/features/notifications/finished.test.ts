import { describe, expect, it } from "vitest";
import type { Run, RunStatus } from "@/lib/api/types";
import { finishedRuns, notificationText, statuses } from "./finished";

function run(id: string, status: RunStatus, fields: Partial<Run> = {}): Run {
  return {
    id,
    name: `run-${id}`,
    target: "local",
    status,
    created_at: "2026-12-07T09:00:00Z",
    started_at: null,
    finished_at: null,
    last_seq: 0,
    step: null,
    max_steps: null,
    error: null,
    directory: null,
    ...fields,
  } as Run;
}

describe("finishedRuns", () => {
  it("reports runs that were active and have stopped", () => {
    const before = statuses([run("a", "running"), run("b", "queued"), run("c", "succeeded")]);
    const now = [
      run("a", "succeeded"),
      run("b", "running"),
      run("c", "succeeded"),
      run("d", "failed"),
    ];

    expect(finishedRuns(before, now).map((item) => item.id)).toEqual(["a"]);
  });

  it("ignores runs first seen already stopped", () => {
    expect(finishedRuns(new Map(), [run("a", "failed")])).toEqual([]);
  });
});

describe("notificationText", () => {
  it("names the outcome, the progress and the error", () => {
    const text = notificationText(
      run("a", "failed", { step: 40, max_steps: 100, error: "CUDA out of memory" }),
    );

    expect(text.title).toBe("run-a failed");
    expect(text.body).toBe("CUDA out of memory · Step 40 of 100 · on local");
  });
});
