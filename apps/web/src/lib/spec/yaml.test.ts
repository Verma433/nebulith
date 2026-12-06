import { describe, expect, it } from "vitest";
import { fromYaml, toYaml } from "./yaml";

describe("yaml", () => {
  it("round-trips a spec", () => {
    const spec = { apiVersion: "nebulith/v1", metadata: { name: "x", tags: ["a"] } };
    expect(fromYaml(toYaml(spec))).toEqual({ ok: true, spec });
  });

  it("reports syntax errors with a line", () => {
    const result = fromYaml("metadata:\n  name: [unclosed\n");
    expect(result.ok).toBe(false);
    if (!result.ok) expect(result.line).toBeGreaterThan(0);
  });

  it("rejects documents that are not mappings", () => {
    expect(fromYaml("- a\n- b\n")).toMatchObject({ ok: false });
  });
});
