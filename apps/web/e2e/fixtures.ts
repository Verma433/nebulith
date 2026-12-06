import { fileURLToPath } from "node:url";
import { test as base, expect, type Page } from "@playwright/test";

export const TOKEN = "e2e-token";
export const TINY_TEXT = fileURLToPath(
  new URL("../../../examples/datasets/tiny-text.jsonl", import.meta.url),
);

export async function connect(page: Page, path = "/") {
  await page.goto(path);
  await page.getByLabel("Access token").fill(TOKEN);
  await page.getByRole("button", { name: "Connect" }).click();
}

export function field(page: Page, path: string) {
  return page.locator(`[id="field-${path}"]`);
}

export const test = base;
export { expect };
