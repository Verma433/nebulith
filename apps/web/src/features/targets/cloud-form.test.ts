import { describe, expect, it } from "vitest";
import type { CloudSettings } from "@/lib/api/types";
import { hoursUsed, idleNote } from "./cloud-card";
import { cloudProblems, emptyCloudForm, money, parseOptions, toCloudSettings } from "./cloud-form";
import { targetStatus } from "./targets-page";

const SETTINGS: CloudSettings = {
  provider: "lambda-cloud",
  options: { region: "us-east-1", instance_type: "gpu_1x_a100" },
  user: null,
  python: null,
  work_dir: "/lambda/nfs/runs/nebulith",
  max_concurrent_runs: 2,
  idle_minutes: 30,
  boot_minutes: 20,
  max_hourly_price: 2.5,
  max_hours_per_month: 40,
};

describe("cloud target form", () => {
  it("round-trips stored settings", () => {
    expect(toCloudSettings(emptyCloudForm(SETTINGS))).toEqual(SETTINGS);
  });

  it("starts with the built-in provider and no limits", () => {
    const settings = toCloudSettings(emptyCloudForm());
    expect(settings).toMatchObject({
      provider: "lambda-cloud",
      options: {},
      idle_minutes: 15,
      max_hourly_price: null,
      max_hours_per_month: null,
    });
  });

  it("reads options as a JSON object", () => {
    expect(parseOptions("")).toEqual({});
    expect(parseOptions('{"region": "x"}')).toEqual({ region: "x" });
    expect(parseOptions("[1]")).toBe("Write the options as a JSON object.");
    expect(parseOptions("{region}")).toBe("Not valid JSON.");
  });

  it("rejects values the control plane would refuse", () => {
    const problems = cloudProblems({
      ...emptyCloudForm(),
      provider: "Lambda Cloud",
      options: "{",
      idleMinutes: "0",
      maxHourlyPrice: "-1",
      maxHoursPerMonth: "abc",
    });
    expect(Object.keys(problems).sort()).toEqual([
      "idleMinutes",
      "maxHourlyPrice",
      "maxHoursPerMonth",
      "options",
      "provider",
    ]);
  });
});

describe("cloud instance card", () => {
  it("shows hours against the monthly limit", () => {
    expect(hoursUsed({ public_key: "k", hours_this_month: 1.234 }, SETTINGS)).toBe(
      "1.23 of 40 h this month",
    );
    expect(
      hoursUsed(
        { public_key: "k", hours_this_month: 0 },
        { ...SETTINGS, max_hours_per_month: null },
      ),
    ).toBe("0.00 h this month");
  });

  it("says when an idle instance stops", () => {
    expect(idleNote({ public_key: "k", hours_this_month: 0 }, SETTINGS)).toBe(
      "Stops after 30 idle minutes",
    );
    const since = new Date(Date.now() - 5 * 60_000).toISOString();
    expect(idleNote({ public_key: "k", hours_this_month: 0, idle_since: since }, SETTINGS)).toMatch(
      /idle since/,
    );
  });

  it("labels cloud target states and prices", () => {
    expect(targetStatus({ state: "stopped" }).label).toBe("No instance");
    expect(targetStatus({ state: "provisioning" }).label).toBe("Starting instance");
    expect(money(1.29)).toBe("$1.29");
  });
});
