import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { defineConfig, devices } from "@playwright/test";

export const E2E_TOKEN = "e2e-token";
const PORT = 8471;
const state = mkdtempSync(join(tmpdir(), "nebulith-e2e-"));

export default defineConfig({
  testDir: "./e2e",
  timeout: 300_000,
  expect: { timeout: 15_000 },
  fullyParallel: false,
  workers: 1,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? "github" : "list",
  use: {
    baseURL: `http://127.0.0.1:${PORT}`,
    trace: "retain-on-failure",
  },
  projects: [
    {
      name: "chromium",
      use: { ...devices["Desktop Chrome"], viewport: { width: 1440, height: 900 } },
    },
  ],
  webServer: {
    command: [
      "uv run nebulith serve",
      `--port ${PORT}`,
      "--web-dir dist",
      `--data-dir "${join(state, "server")}"`,
      `--runs-dir "${join(state, "runs")}"`,
    ].join(" "),
    url: `http://127.0.0.1:${PORT}/api/v1/health`,
    env: { NEBULITH_TOKEN: E2E_TOKEN, PYTHONUTF8: "1" },
    timeout: 120_000,
    reuseExistingServer: false,
  },
});
