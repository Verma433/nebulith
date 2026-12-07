import { describe, expect, it } from "vitest";
import { presetFileName } from "@/features/presets/preset-list";
import type { Provenance, RunEvent } from "@/lib/api/types";
import { pinsOf, provenanceOf } from "./provenance";

const record: Provenance = {
  recorded_at: "2026-12-06T00:00:00Z",
  spec_sha256: "0".repeat(64),
  seed: 42,
  data_seed: 7,
  full_determinism: false,
  datasets: [
    { split: "train", index: 0, path: "/data/a.jsonl", format: "jsonl", sha256: "a".repeat(64) },
    { split: "train", index: 1, path: "org/data", format: "hf", commit: null },
    { split: "validation", index: 0, path: "/data/b.jsonl", format: "jsonl", sha256: null },
  ],
  model: { source: "hf", name: "org/model", revision: "main", commit: "c".repeat(40) },
  software: { nebulith: "0.1.0", python: "3.12", platform: "test" },
  world_size: 1,
};

describe("provenance", () => {
  it("reads the record from the event log", () => {
    const events = [
      { seq: 1, ts: "2026-12-06T00:00:00Z", type: "run.started", data: {} },
      {
        seq: 2,
        ts: "2026-12-06T00:00:01Z",
        type: "run.provenance",
        data: record as unknown as Record<string, unknown>,
      },
    ] as RunEvent[];

    expect(provenanceOf(events)?.seed).toBe(42);
    expect(provenanceOf(events.slice(0, 1))).toBeNull();
  });

  it("lists what a reproduction pins and what it reads as it is now", () => {
    const pins = pinsOf(record);

    expect(pins.map((pin) => pin.pinned)).toEqual([true, true, false, false]);
    expect(pins[0]).toMatchObject({ label: "Model org/model", value: "c".repeat(40) });
    expect(pins[3]?.label).toBe("Validation data 1 /data/b.jsonl");
  });

  it("treats a local model as identified but not pinned", () => {
    const local = pinsOf({
      ...record,
      model: { source: "local", name: "/models/m", fingerprint: "f".repeat(64) },
    });

    expect(local[0]).toMatchObject({ pinned: false, value: "f".repeat(64) });
  });
});

describe("presetFileName", () => {
  it("slugs the preset name", () => {
    expect(presetFileName({ name: "QLoRA on 8 GB!" })).toBe("qlora-on-8-gb.yaml");
    expect(presetFileName({ name: "!!!" })).toBe("preset.yaml");
  });
});
