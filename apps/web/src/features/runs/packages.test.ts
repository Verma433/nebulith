import { describe, expect, it } from "vitest";
import type { RunEvent } from "@/lib/api/types";
import { runPackages } from "./packages";

function artifact(seq: number, data: Record<string, unknown>): RunEvent {
  return { seq, type: "artifact.created", step: null, ts: "2026-12-06T00:00:00Z", data };
}

describe("runPackages", () => {
  it("lists packages and uploads but not weight folders", () => {
    const events = [
      artifact(1, { kind: "model", path: "/runs/a/model", bytes: 10 }),
      artifact(2, { kind: "gguf", path: "/runs/a/gguf", bytes: 5 }),
      artifact(3, { kind: "hub", path: "https://huggingface.co/me/tiny", bytes: 10 }),
    ];

    expect(runPackages(events)).toEqual([
      { kind: "gguf", label: "GGUF", path: "/runs/a/gguf", bytes: 5, link: false },
      {
        kind: "hub",
        label: "Hugging Face Hub",
        path: "https://huggingface.co/me/tiny",
        bytes: 10,
        link: true,
      },
    ]);
  });
});
