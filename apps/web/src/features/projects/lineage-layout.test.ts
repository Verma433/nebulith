import { describe, expect, it } from "vitest";
import type { Lineage, LineageNode } from "@/lib/api/types";
import { layers, layout, NODE_WIDTH } from "./lineage-layout";

function node(id: string, kind: LineageNode["kind"]): LineageNode {
  return { id, kind, label: id };
}

const LINEAGE: Lineage = {
  nodes: [
    node("data", "dataset"),
    node("base", "base_model"),
    node("run-a", "run"),
    node("ckpt", "checkpoint"),
    node("run-b", "run"),
    node("model", "model"),
  ],
  edges: [
    { source: "data", target: "run-a", relation: "trained_on" },
    { source: "base", target: "run-a", relation: "started_from" },
    { source: "run-a", target: "ckpt", relation: "saved" },
    { source: "ckpt", target: "run-b", relation: "resume" },
    { source: "run-b", target: "model", relation: "exported" },
  ],
};

describe("lineage layout", () => {
  it("places each node one column after its furthest source", () => {
    expect(Object.fromEntries(layers(LINEAGE))).toEqual({
      data: 0,
      base: 0,
      "run-a": 1,
      ckpt: 2,
      "run-b": 3,
      model: 4,
    });
  });

  it("draws every edge from the right side of its source to the left side of its target", () => {
    const placed = layout(LINEAGE);
    const runA = placed.nodes.find((item) => item.id === "run-a");
    const edge = placed.edges.find((item) => item.source === "data");

    expect(placed.edges).toHaveLength(5);
    expect(edge?.path.startsWith(`M${8 + NODE_WIDTH},`)).toBe(true);
    expect(edge?.path.endsWith(`${runA?.x},${(runA?.y ?? 0) + 22}`)).toBe(true);
    expect(placed.width).toBeGreaterThan(4 * NODE_WIDTH);
  });

  it("survives a cycle", () => {
    const cyclic: Lineage = {
      nodes: [node("a", "run"), node("b", "run")],
      edges: [
        { source: "a", target: "b", relation: "restart" },
        { source: "b", target: "a", relation: "restart" },
      ],
    };

    expect(layout(cyclic).nodes).toHaveLength(2);
  });
});
