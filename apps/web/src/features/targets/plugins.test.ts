import { describe, expect, it } from "vitest";
import { groupPlugins } from "./plugins-card";

const plugin = (group: string, name: string) => ({
  group,
  name,
  target: `pkg:${name}`,
  builtin: false,
  distribution: null,
  version: null,
  description: "",
  error: null,
});

describe("groupPlugins", () => {
  it("groups plugins by extension point, keeping their order", () => {
    const groups = groupPlugins([
      plugin("nebulith.engines", "torchtitan"),
      plugin("nebulith.exporters", "checksums"),
      plugin("nebulith.engines", "megatron"),
      plugin("acme.custom", "x"),
    ]);
    expect(groups.map(([label, items]) => [label, items.map((item) => item.name)])).toEqual([
      ["Training engines", ["torchtitan", "megatron"]],
      ["Exporters", ["checksums"]],
      ["acme.custom", ["x"]],
    ]);
  });
});
