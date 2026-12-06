import { connect, expect, field, TINY_TEXT, test } from "./fixtures";

test("rejects a wrong token and connects with the right one", async ({ page }) => {
  await page.goto("/");
  await page.getByLabel("Access token").fill("wrong");
  await page.getByRole("button", { name: "Connect" }).click();
  await expect(page.getByText("The access token was rejected.")).toBeVisible();

  await connect(page);
  await expect(page.getByRole("heading", { name: "Runs" })).toBeVisible();
  await expect(page.getByText("Connected", { exact: true })).toBeVisible();
});

test("shows the hardware of the local target", async ({ page }) => {
  await connect(page, "/targets");
  await expect(page.getByRole("heading", { name: "local" })).toBeVisible();
  await expect(page.getByText("Processor")).toBeVisible({ timeout: 60_000 });
  await expect(
    page.getByRole("columnheader", { name: "Memory" }).or(page.getByText("No GPU detected")),
  ).toBeVisible();
  await expect(page.getByText("Python", { exact: true })).toBeVisible();
});

test("keeps the form and the YAML editor in step", async ({ page }) => {
  await connect(page, "/new");
  await field(page, "metadata.name").getByRole("textbox").fill("from-form");
  await page.getByRole("tab", { name: "YAML" }).click();
  const editor = page.getByLabel("Job spec YAML");
  await expect(editor).toHaveValue(/name: from-form/);

  await editor.fill((await editor.inputValue()).replace("from-form", "from-yaml"));
  await page.getByRole("tab", { name: "Form" }).click();
  await expect(field(page, "metadata.name").getByRole("textbox")).toHaveValue("from-yaml");

  await page.getByRole("tab", { name: "YAML" }).click();
  await editor.fill("metadata: [broken");
  await expect(page.getByRole("alert")).toContainText("Line");
});

test("validates, estimates, trains and reports a run end to end", async ({ page }) => {
  await connect(page, "/new");
  await page.getByLabel("Start from a template").selectOption("cpu-smoke");
  await expect(page.getByText("data.train[0].path")).toBeVisible();

  await field(page, "data.train[0].path").getByRole("textbox").fill(TINY_TEXT);
  await expect(page.getByText("Spec is valid")).toBeVisible();

  await page.getByRole("button", { name: "Estimate", exact: true }).click();
  await expect(page.getByText(/trainable of/)).toBeVisible({ timeout: 120_000 });

  const acknowledge = page.getByRole("checkbox", { name: /reviewed/ });
  if (await acknowledge.isVisible()) await acknowledge.check();
  await page.getByRole("button", { name: "Start run" }).click();

  await expect(page).toHaveURL(/\/runs\/.+/);
  await expect(page.getByRole("heading", { name: /cpu-smoke-test/ })).toBeVisible();
  await expect(page.getByText("Succeeded", { exact: true })).toBeVisible({ timeout: 240_000 });
  await expect(page.getByRole("img", { name: "Loss chart" })).toBeVisible();
  await expect(page.getByText("step 20 / 20")).toBeVisible();

  await page.getByRole("tab", { name: "Logs" }).click();
  await expect(page.getByLabel("Search logs")).toBeVisible();

  await page.getByRole("tab", { name: /Events/ }).click();
  await expect(page.getByRole("button", { name: /run\.finished/ })).toBeVisible();

  await page.getByRole("tab", { name: "Spec" }).click();
  await expect(page.locator("pre")).toContainText("kind: TrainingJob");

  await page.getByRole("button", { name: "Edit and re-run" }).click();
  await expect(page).toHaveURL(/\/new$/);
  await expect(field(page, "metadata.name").getByRole("textbox")).toHaveValue("cpu-smoke-test");

  await page.getByRole("link", { name: "Runs" }).first().click();
  await expect(page.getByRole("link", { name: "cpu-smoke-test" })).toBeVisible();
});
