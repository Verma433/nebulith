import { describe, expect, it } from "vitest";
import { deepEqual, getAt, issuePath, setAt, setDotted, unsetAt } from "./paths";

describe("paths", () => {
  it("sets values immutably, creating containers", () => {
    const original = { data: { train: [{ path: "a" }] } };
    const next = setAt(original, ["data", "train", 0, "format"], "jsonl");
    expect(next).toEqual({ data: { train: [{ path: "a", format: "jsonl" }] } });
    expect(original.data.train[0]).toEqual({ path: "a" });
    expect(setAt({}, ["list", 0], "x")).toEqual({ list: ["x"] });
  });

  it("prunes empty parents above the floor", () => {
    const spec = { training: { hyperparameters: { learning_rate: 1 } }, early: { a: 1 } };
    expect(unsetAt(spec, ["training", "hyperparameters", "learning_rate"])).toEqual({
      early: { a: 1 },
    });
    expect(unsetAt(spec, ["early", "a"], 1)).toEqual({ ...spec, early: {} });
    expect(unsetAt(spec, ["missing", "key"])).toBe(spec);
  });

  it("formats issue paths like the server", () => {
    expect(issuePath(["data", "train", 0, "path"])).toBe("data.train[0].path");
    expect(issuePath([])).toBe("");
  });

  it("reads and writes dotted paths", () => {
    expect(getAt({ a: { b: [1, 2] } }, ["a", "b", 1])).toBe(2);
    expect(getAt({ a: 1 }, ["a", "b"])).toBeUndefined();
    expect(setDotted({}, "training.precision", "fp16")).toEqual({
      training: { precision: "fp16" },
    });
  });

  it("compares deeply", () => {
    expect(deepEqual({ a: [1, { b: 2 }] }, { a: [1, { b: 2 }] })).toBe(true);
    expect(deepEqual({ a: 1 }, { a: 1, b: 2 })).toBe(false);
    expect(deepEqual([1], { 0: 1 })).toBe(false);
  });
});
