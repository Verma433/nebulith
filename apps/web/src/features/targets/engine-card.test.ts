import { describe, expect, it } from "vitest";
import type { EngineStatus } from "@/lib/api/types";
import { engineSummary } from "./engine-card";

function status(ready: boolean, state: "idle" | "running" | "succeeded" | "failed"): EngineStatus {
  return {
    ready,
    torch: ready ? "2.14.1+cu130" : null,
    variant: ready ? "cu130" : null,
    packages: { torch: ready ? "2.14.1+cu130" : null },
    recommended: { variant: "cu130", index_url: null, reason: "test" },
    install: {
      state,
      variant: null,
      started_at: null,
      finished_at: null,
      exit_code: null,
      log_tail: "",
    },
  };
}

describe("engineSummary", () => {
  it("prefers a running install over the package state", () => {
    expect(engineSummary(status(true, "running")).label).toBe("Installing");
  });

  it("reports ready and missing engines", () => {
    expect(engineSummary(status(true, "idle"))).toEqual({ tone: "ok", label: "Ready" });
    expect(engineSummary(status(false, "failed"))).toEqual({
      tone: "warn",
      label: "Not installed",
    });
  });
});
