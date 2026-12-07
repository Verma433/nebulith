import { describe, expect, it } from "vitest";
import type { Model } from "@/lib/api/types";
import { groupModels, origin, parseTags, trainable } from "./registry";

function model(id: string, name: string, version: number, extra: Partial<Model> = {}): Model {
  return {
    id,
    name,
    version,
    kind: "model",
    run_id: `run-${name}-${version}`,
    target: "local",
    path: `/runs/${id}`,
    bytes: 1,
    base_model: "org/base",
    parent_id: null,
    project: null,
    tags: [],
    description: "",
    created_at: "2026-12-06T00:00:00Z",
    ...extra,
  };
}

describe("model registry", () => {
  it("groups entries by name, newest version first", () => {
    const families = groupModels([
      model("a1", "support", 1),
      model("a2", "support", 2),
      model("a2g", "support", 2, { kind: "gguf" }),
      model("b1", "alpha", 1),
    ]);

    expect(families.map((family) => family.name)).toEqual(["alpha", "support"]);
    expect(families[1]?.versions.map((version) => version.version)).toEqual([2, 1]);
    expect(families[1]?.versions[0]?.entries.map((entry) => entry.kind)).toEqual(["model", "gguf"]);
  });

  it("names the parent version, else the base model", () => {
    const parent = model("a1", "support", 1);
    const child = model("a2", "support", 2, { parent_id: "a1" });

    expect(origin(child, [parent, child])).toBe("support v1");
    expect(origin(parent, [parent, child])).toBe("org/base");
  });

  it("parses comma-separated tags and rejects invalid ones", () => {
    expect(parseTags(" prod, v2 ,prod,")).toEqual(["prod", "v2"]);
    expect(parseTags("has space")).toBeNull();
    expect(parseTags("")).toEqual([]);
  });

  it("offers training only from full weights", () => {
    expect(trainable(model("m", "x", 1))).toBe(true);
    expect(trainable(model("a", "x", 1, { kind: "adapter" }))).toBe(false);
  });
});
