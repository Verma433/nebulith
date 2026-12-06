import { describe, expect, it } from "vitest";
import { bytes, count, duration, elapsed, metric } from "./format";

describe("format", () => {
  it("formats sizes and counts", () => {
    expect(bytes(512)).toBe("512 B");
    expect(bytes(8 * 1024 ** 3)).toBe("8.00 GiB");
    expect(bytes(null)).toBe("—");
    expect(count(3_310_000)).toBe("3.31M");
    expect(count(950)).toBe("950");
  });

  it("formats metrics compactly", () => {
    expect(metric(9.39215)).toBe("9.392");
    expect(metric(0.0000068)).toBe("6.80e-6");
    expect(metric(1077.94)).toBe("1077.9");
    expect(metric(0)).toBe("0");
  });

  it("formats durations", () => {
    expect(duration(42)).toBe("42s");
    expect(duration(125)).toBe("2m 05s");
    expect(duration(3725)).toBe("1h 02m");
    expect(duration(null)).toBe("—");
    expect(elapsed("2026-01-01T00:00:00Z", "2026-01-01T00:01:00Z")).toBe(60);
  });
});
