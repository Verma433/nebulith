import { describe, expect, it } from "vitest";
import type { Quota, QuotaUsage } from "@/lib/api/types";
import { draftOf, GIB, limitSummary, limitsOf, meters, quotaLabel } from "./quota";

const QUOTA: Quota = {
  kind: "group",
  name: "lab",
  max_concurrent_runs: 2,
  gpu_hours_per_month: 100,
  storage_bytes: 50 * GIB,
  per_member: true,
  updated_at: "2026-12-07T00:00:00Z",
};

describe("quota drafts", () => {
  it("round-trips a quota through the form", () => {
    const draft = draftOf(QUOTA);

    expect(draft).toEqual({ concurrent: "2", gpuHours: "100", storageGib: "50", perMember: true });
    expect(limitsOf(draft)).toEqual({
      max_concurrent_runs: 2,
      gpu_hours_per_month: 100,
      storage_bytes: 50 * GIB,
      per_member: true,
    });
  });

  it("treats empty fields as no limit", () => {
    expect(limitsOf(draftOf())).toEqual({
      max_concurrent_runs: null,
      gpu_hours_per_month: null,
      storage_bytes: null,
      per_member: false,
    });
  });

  it("rejects fields that are not numbers", () => {
    expect(limitsOf({ ...draftOf(), concurrent: "1.5" })).toBeNull();
    expect(limitsOf({ ...draftOf(), gpuHours: "-3" })).toBeNull();
    expect(limitsOf({ ...draftOf(), storageGib: "lots" })).toBeNull();
    expect(limitsOf({ ...draftOf(), gpuHours: "0.5" })?.gpu_hours_per_month).toBe(0.5);
  });
});

describe("quota display", () => {
  it("summarizes the limits that are set", () => {
    expect(limitSummary(QUOTA)).toBe(
      "2 concurrent runs · 100 GPU hours a month · 50.0 GiB of storage",
    );
    expect(
      limitSummary({
        ...QUOTA,
        max_concurrent_runs: null,
        gpu_hours_per_month: null,
        storage_bytes: null,
      }),
    ).toBe("No limits");
    expect(quotaLabel(QUOTA)).toBe("Group lab, each member");
    expect(quotaLabel({ ...QUOTA, kind: "user", name: "alice" })).toBe("User alice");
  });

  it("meters each limit against its usage", () => {
    const usage: QuotaUsage = {
      quota: { ...QUOTA, storage_bytes: null },
      used: { concurrent_runs: 2, gpu_hours: 25, storage_bytes: 0 },
      exceeded: [],
    };

    const [concurrent, gpu, ...rest] = meters(usage);

    expect(rest).toEqual([]);
    expect(concurrent).toMatchObject({ used: "2", limit: "2", fraction: 1, reached: true });
    expect(gpu).toMatchObject({ used: "25.0", limit: "100.0", fraction: 0.25, reached: false });
  });

  it("counts a zero limit as reached", () => {
    const usage: QuotaUsage = {
      quota: { ...QUOTA, max_concurrent_runs: null, gpu_hours_per_month: 0, storage_bytes: null },
      used: { concurrent_runs: 0, gpu_hours: 0, storage_bytes: 0 },
      exceeded: [],
    };

    expect(meters(usage)[0]).toMatchObject({ fraction: 1, reached: true });
  });
});
