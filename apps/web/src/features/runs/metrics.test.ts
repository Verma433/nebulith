import { describe, expect, it } from "vitest";
import type { RunEvent } from "@/lib/api/types";
import { aligned, chartsFor, collectMetrics, finalMetrics, latest } from "./metrics";

function metricEvent(seq: number, step: number, data: Record<string, unknown>): RunEvent {
  return { seq, ts: new Date(seq * 1000).toISOString(), type: "metric", step, data };
}

const events: RunEvent[] = [
  { seq: 1, ts: "2026-01-01T00:00:00Z", type: "run.started", data: {} },
  metricEvent(2, 1, { loss: 2, learning_rate: 1e-4, epoch: 0.1, custom_score: 0.5 }),
  metricEvent(3, 2, { loss: 1.5, learning_rate: 2e-4, custom_score: 0.6, grad_norm: Number.NaN }),
  metricEvent(4, 2, { eval_loss: 1.7 }),
  metricEvent(5, 3, { loss: 1.2, eval_loss: 1.4, train_runtime: 10, custom_score: 0.7 }),
];

describe("metrics", () => {
  const series = collectMetrics(events);

  it("collects finite numeric values per key", () => {
    expect(series.get("loss")?.values).toEqual([2, 1.5, 1.2]);
    expect(series.has("grad_norm")).toBe(false);
    expect(latest(series, "eval_loss")).toBe(1.4);
    expect(latest(series, "missing")).toBeNull();
  });

  it("groups known metrics and charts unknown ones with enough points", () => {
    const charts = chartsFor(series);
    expect(charts.map((chart) => chart.id)).toEqual(["loss", "lr", "custom_score"]);
    expect(charts[0]?.keys).toEqual(["loss", "eval_loss"]);
  });

  it("lists single-point values as final metrics", () => {
    expect(finalMetrics(series)).toEqual([["train_runtime", 10]]);
  });

  it("aligns series on shared steps with gaps", () => {
    expect(aligned(series, ["loss", "eval_loss"])).toEqual([
      [1, 2, 3],
      [2, 1.5, 1.2],
      [null, 1.7, 1.4],
    ]);
  });
});
