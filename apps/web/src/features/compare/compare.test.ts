import { describe, expect, it } from "vitest";
import type { RunEvent } from "@/lib/api/types";
import {
  alignedAcross,
  type ComparedRun,
  comparableMetrics,
  metricSeries,
  parseRunIds,
  specDifferences,
  summarize,
} from "./compare";

let seq = 0;
function metric(step: number, data: Record<string, number>): RunEvent {
  seq += 1;
  return { seq, type: "metric", step, ts: new Date(seq * 1000).toISOString(), data };
}

function run(id: string, events: RunEvent[], spec: unknown = {}): ComparedRun {
  return { id, name: id, events, spec };
}

describe("comparison", () => {
  const a = run("a", [metric(10, { loss: 2, learning_rate: 1e-4 }), metric(20, { loss: 1.5 })]);
  const b = run("b", [
    metric(10, { loss: 2.2 }),
    metric(30, { loss: 1.2 }),
    metric(40, { loss: 1.4 }),
  ]);
  const series = metricSeries([a, b]);

  it("aligns one metric of several runs on a shared step axis", () => {
    expect(alignedAcross(series, "loss")).toEqual([
      [10, 20, 30, 40],
      [2, 1.5, null, null],
      [2.2, null, 1.2, 1.4],
    ]);
  });

  it("offers metrics with at least two points in any run, loss first", () => {
    expect(comparableMetrics(series)).toEqual(["loss"]);
  });

  it("reports the final and best values, lower being better for losses", () => {
    expect(summarize(series[1] as never, "loss")).toEqual({ final: 1.4, best: 1.2, bestStep: 30 });
    expect(summarize(series[0] as never, "accuracy")).toEqual({
      final: null,
      best: null,
      bestStep: null,
    });
  });

  it("lists only the spec values that differ", () => {
    const rows = specDifferences([
      { training: { hyperparameters: { learning_rate: 1e-4, epochs: 1 } }, data: { train: [1] } },
      { training: { hyperparameters: { learning_rate: 2e-4, epochs: 1 } }, data: { train: [2] } },
    ]);
    expect(rows).toEqual([
      { path: "data.train", values: ["[1]", "[2]"] },
      { path: "training.hyperparameters.learning_rate", values: ["0.0001", "0.0002"] },
    ]);
  });

  it("reads at most eight unique run ids from the address", () => {
    expect(parseRunIds("a, b,a,,c")).toEqual(["a", "b", "c"]);
    expect(parseRunIds(Array.from({ length: 12 }, (_, i) => `r${i}`).join(","))).toHaveLength(8);
    expect(parseRunIds(undefined)).toEqual([]);
  });
});
