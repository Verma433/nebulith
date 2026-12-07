import { describe, expect, it } from "vitest";
import { emptyForm, formProblems, TARGET_NAME, toSettings } from "./target-dialog";
import { sshAddress, targetStatus } from "./targets-page";

describe("target form", () => {
  it("starts from defaults and round-trips stored settings", () => {
    expect(emptyForm()).toMatchObject({ port: "22", workDir: "~/.nebulith" });
    const settings = {
      host: "gpu-box.lan",
      port: 2222,
      user: "trainer",
      identity_file: null,
      python: null,
      work_dir: "/scratch/nebulith",
      keepalive_seconds: 45,
      max_concurrent_runs: 4,
    };
    expect(toSettings(emptyForm(settings), 45)).toEqual(settings);
  });

  it("sends empty optional fields as null", () => {
    const settings = toSettings({ ...emptyForm(), host: " box " });
    expect(settings).toMatchObject({ host: "box", user: null, identity_file: null, python: null });
  });

  it("rejects values the control plane would refuse", () => {
    const problems = formProblems({
      ...emptyForm(),
      host: "box; reboot",
      port: "70000",
      user: "-x",
      python: "$(id)",
      workDir: "relative/dir with space",
      maxRuns: "0",
    });
    expect(Object.keys(problems).sort()).toEqual([
      "host",
      "maxRuns",
      "port",
      "python",
      "user",
      "workDir",
    ]);
    expect(formProblems({ ...emptyForm(), host: "10.0.0.5" })).toEqual({});
  });

  it("matches the target name rule", () => {
    expect(TARGET_NAME.test("gpu-box_2")).toBe(true);
    expect(TARGET_NAME.test("GPU")).toBe(false);
    expect(TARGET_NAME.test("-box")).toBe(false);
  });
});

describe("target status", () => {
  it("maps every state to a badge", () => {
    expect(targetStatus({ state: "untrusted" })).toEqual({
      tone: "warn",
      label: "Host key not trusted",
    });
    expect(targetStatus({ state: "connecting" }).tone).toBe("info");
    expect(targetStatus({ state: "offline" }).tone).toBe("bad");
  });

  it("writes addresses the way ssh does", () => {
    const base = {
      identity_file: null,
      python: null,
      work_dir: "~/.nebulith",
      keepalive_seconds: 30,
      max_concurrent_runs: 1,
    };
    expect(sshAddress({ ...base, host: "box", port: 22, user: null })).toBe("box");
    expect(sshAddress({ ...base, host: "box", port: 2200, user: "me" })).toBe("me@box:2200");
  });
});
