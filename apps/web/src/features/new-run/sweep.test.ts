import { describe, expect, it } from "vitest";
import { buildPlan, emptyRow, parseValues, type SweepRow } from "./sweep";

const row = (change: Partial<SweepRow>): SweepRow => ({ ...emptyRow(), ...change });

describe("sweep plans", () => {
  it("parses numbers, booleans and words", () => {
    expect(parseValues("1e-4, 2e-4 ,true, cosine,")).toEqual([1e-4, 2e-4, true, "cosine"]);
  });

  it("multiplies grid values into the run count", () => {
    const result = buildPlan(
      "grid",
      [row({ values: "1e-4, 2e-4" }), row({ path: "training.adapter.r", values: "8,16,32" })],
      "",
      "0",
    );
    expect(result).toMatchObject({ ok: true, size: 6 });
  });

  it("builds random ranges with a log scale", () => {
    const result = buildPlan(
      "random",
      [row({ mode: "range", min: "1e-5", max: "1e-3", log: true })],
      "12",
      "3",
    );
    expect(result).toEqual({
      ok: true,
      size: 12,
      plan: {
        method: "random",
        trials: 12,
        seed: 3,
        parameters: [
          {
            path: "training.hyperparameters.learning_rate",
            min: 1e-5,
            max: 1e-3,
            scale: "log",
            integer: false,
          },
        ],
      },
    });
  });

  it.each([
    [[row({ values: "" })], "Give values"],
    [[row({ path: "lr", values: "1" })], "not a spec field path"],
    [[row({ values: "1" }), row({ values: "2" })], "once"],
  ])("explains what is missing", (rows, message) => {
    const result = buildPlan("grid", rows, "", "0");
    expect(result.ok).toBe(false);
    expect(result.ok ? "" : result.error).toContain(message);
  });

  it("refuses bad ranges and trial counts", () => {
    const range = [row({ mode: "range", min: "0", max: "1", log: true })];
    expect(buildPlan("random", range, "5", "0")).toMatchObject({ ok: false });
    const fine = [row({ mode: "range", min: "0", max: "1" })];
    expect(buildPlan("random", fine, "0", "0")).toMatchObject({ ok: false });
    expect(buildPlan("random", fine, "5", "0")).toMatchObject({ ok: true });
  });
});
