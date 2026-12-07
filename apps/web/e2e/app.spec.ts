import { connect, expect, field, TINY_TEXT, test } from "./fixtures";

test("rejects a wrong token and connects with the right one", async ({ page }) => {
  await page.goto("/");
  await page.getByLabel("Access token").fill("wrong");
  await page.getByRole("button", { name: "Connect" }).click();
  await expect(page.getByText("The access token was rejected.")).toBeVisible();

  await connect(page);
  await expect(page.getByRole("heading", { name: "Runs" })).toBeVisible();
  await expect(page.getByText("Connected", { exact: true })).toBeVisible();

  await page.getByRole("link", { name: "Settings" }).click();
  await expect(page.getByRole("heading", { name: "Usage", exact: true })).toBeVisible();
  await expect(page.getByText("No quota applies.")).toBeVisible();
});

test("shows the hardware of the local target", async ({ page }) => {
  await connect(page, "/targets");
  await expect(page.getByRole("heading", { name: "local" })).toBeVisible();
  await expect(page.getByText("Processor")).toBeVisible({ timeout: 60_000 });
  await expect(
    page.getByRole("columnheader", { name: "Memory" }).or(page.getByText("No GPU detected")),
  ).toBeVisible();
  await expect(page.getByText("Python", { exact: true })).toBeVisible();
  await expect(page.getByRole("heading", { name: /^Training engine(?!s)/ })).toBeVisible();
  await expect(page.getByText("Recommended build")).toBeVisible({ timeout: 60_000 });
  await expect(page.getByLabel("PyTorch build")).toHaveValue("recommended");
});

test("adds, reports and removes a remote target", async ({ page }) => {
  await connect(page, "/targets");
  await page.getByRole("button", { name: "Add target" }).click();
  await page.getByLabel("Target name").fill("lab-box");
  await page.getByLabel("Host").fill("127.0.0.1");
  await page.getByLabel("Port").fill("1");
  await page.getByRole("button", { name: "Add target", exact: true }).last().click();

  const panel = page.getByRole("region", { name: "lab-box" });
  await expect(panel.getByText("127.0.0.1:1")).toBeVisible();
  await expect(panel.getByText("Target unreachable")).toBeVisible({ timeout: 30_000 });
  await expect(panel.getByText(/could not connect to 127\.0\.0\.1/)).toBeVisible();

  await panel.getByRole("button", { name: "Remove" }).click();
  await page.getByRole("button", { name: "Remove target" }).click();
  await expect(page.getByRole("heading", { name: "lab-box" })).toHaveCount(0);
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

  await page.getByRole("tab", { name: "Overview" }).click();
  await expect(page.getByRole("button", { name: "Resume from model" })).toBeVisible();
  await expect(page.getByText("Disk space")).toBeVisible();
  await expect(page.getByRole("button", { name: "Delete checkpoints" })).toBeVisible();
  await page.getByRole("link", { name: "Chat with model" }).click();
  await expect(page.getByRole("heading", { name: "Playground" })).toBeVisible();
  await expect(page.getByLabel("Model for column 1")).toHaveValue(/artifacts[\\/]model$/);
  await page.getByLabel("Max new tokens").fill("8");
  await page.getByLabel("Prompt", { exact: true }).fill("Once upon a time");
  await page.getByRole("button", { name: "Send" }).click();
  await expect(page.getByTestId("answer").first()).toContainText(/\d+ tokens/, {
    timeout: 180_000,
  });
  await page.goBack();

  await page.getByRole("button", { name: "Restart" }).click();
  await expect(page.getByText("restart of")).toBeVisible();
  await expect(page.getByRole("link", { name: "cpu-smoke-test" })).toBeVisible();

  await page.getByRole("button", { name: "Edit and re-run" }).click();
  await expect(page).toHaveURL(/\/new$/);
  await expect(field(page, "metadata.name").getByRole("textbox")).toHaveValue("cpu-smoke-test");
  await expect(page.getByText("Linked to an earlier run")).toBeVisible();

  await page.getByRole("link", { name: "Runs" }).first().click();
  await expect(page.getByRole("link", { name: "cpu-smoke-test" }).first()).toBeVisible();
});

test("inspects the dataset and the model before a run", async ({ page }) => {
  await connect(page, "/new");
  await page.getByLabel("Start from a template").selectOption("cpu-smoke");
  const path = field(page, "data.train[0].path");
  await path.getByRole("textbox").fill(TINY_TEXT);

  const details = page.getByRole("region", { name: "Model details" });
  await expect(details).toContainText("llama", { timeout: 30_000 });
  await expect(details).toContainText("≈");

  await page.getByRole("button", { name: "Inspect training dataset 1" }).click();
  const inspector = page.getByRole("dialog", { name: "Inspect dataset" });
  await expect(inspector.getByText("As the model sees it")).toBeVisible();
  await expect(inspector.locator('[data-trained="true"]').first()).toBeVisible({
    timeout: 120_000,
  });
  await expect(inspector.getByText("Median")).toBeVisible();
  await expect(inspector.getByLabel("Schema")).toHaveValue("text");
  await inspector.getByRole("button", { name: "Done" }).click();
  await expect(inspector).toBeHidden();

  await path.getByRole("button", { name: "Browse for path" }).click();
  const picker = page.getByRole("dialog", { name: "Choose a file" });
  await picker.getByRole("button", { name: /tiny-chat\.jsonl/ }).click();
  await picker.getByRole("button", { name: "Select file" }).click();
  await expect(path.getByRole("textbox")).toHaveValue(/tiny-chat\.jsonl$/);

  const remoteCode = field(page, "model.trust_remote_code").getByRole("switch");
  await remoteCode.click();
  const consent = page.getByRole("dialog", { name: "Run code from the model repository?" });
  await expect(consent.getByRole("button", { name: "Enable" })).toBeDisabled();
  await consent.getByRole("button", { name: "Cancel" }).click();
  await expect(remoteCode).toHaveAttribute("aria-checked", "false");
});

test("organizes work into projects and presets and reproduces a run", async ({ page }) => {
  await connect(page, "/projects");
  await page.getByRole("button", { name: "New project" }).first().click();
  const create = page.getByRole("dialog", { name: "New project" });
  await create.getByLabel("Project name").fill("e2e-project");
  await create.getByLabel("Project description").fill("Created by the end-to-end test");
  await create.getByRole("button", { name: "Create project" }).click();
  await expect(page.getByRole("heading", { name: "e2e-project" })).toBeVisible();
  await expect(page.getByText("Created by the end-to-end test")).toBeVisible();

  await page.getByRole("link", { name: "New run" }).first().click();
  await page.getByLabel("Start from a template").selectOption("cpu-smoke");
  await field(page, "data.train[0].path").getByRole("textbox").fill(TINY_TEXT);
  await page.getByRole("button", { name: "e2e-project" }).click();
  await expect(field(page, "metadata.project").getByRole("textbox")).toHaveValue("e2e-project");
  await expect(page.getByText("Spec is valid")).toBeVisible();

  await page.getByRole("button", { name: "Save as preset" }).click();
  const save = page.getByRole("dialog", { name: "Save as preset" });
  await save.getByLabel("Preset name").fill("Smoke preset");
  await expect(save.getByLabel("Preset project")).toHaveValue("e2e-project");
  await save.getByRole("button", { name: "Save preset" }).click();
  await expect(save).toBeHidden();

  const acknowledge = page.getByRole("checkbox", { name: /reviewed/ });
  if (await acknowledge.isVisible()) await acknowledge.check();
  await page.getByRole("button", { name: "Start run" }).click();
  await expect(page.getByRole("link", { name: "e2e-project" })).toBeVisible();
  await expect(page.getByText("Succeeded", { exact: true })).toBeVisible({ timeout: 240_000 });

  await page.getByRole("tab", { name: "Reproducibility" }).click();
  await expect(page.getByText("Seeds and determinism")).toBeVisible();
  await expect(page.getByText("pinned", { exact: true }).first()).toBeVisible();
  await page.getByRole("button", { name: "Reproduce", exact: true }).click();
  await expect(page.getByText("reproduction of")).toBeVisible();
  await expect(page.getByText("Succeeded", { exact: true })).toBeVisible({ timeout: 240_000 });

  await page.getByRole("link", { name: "e2e-project" }).click();
  await expect(page.getByRole("heading", { name: "e2e-project" })).toBeVisible();
  await expect(page.getByRole("progressbar", { name: "cpu-smoke-test progress" })).toHaveCount(2);
  await expect(
    page
      .getByText(/tiny-text\.jsonl/)
      .filter({ visible: true })
      .first(),
  ).toBeVisible();
  await expect(page.getByRole("figure", { name: "Lineage graph" })).toBeVisible();
  await expect(page.getByText("Smoke preset")).toBeVisible();

  await page.getByRole("link", { name: "Presets" }).click();
  await expect(page.getByRole("heading", { name: "Presets" })).toBeVisible();
  await expect(page.getByText("Ready")).toBeVisible();
  await page.getByRole("button", { name: "Use" }).click();
  await expect(page).toHaveURL(/\/new$/);
  await expect(field(page, "metadata.project").getByRole("textbox")).toHaveValue("e2e-project");

  await page.getByRole("link", { name: "Runs" }).first().click();
  const picks = page.getByRole("checkbox", { name: "Compare cpu-smoke-test" });
  await picks.nth(0).check();
  await picks.nth(1).check();
  await page.getByRole("link", { name: "Compare 2" }).click();
  await expect(page.getByRole("heading", { name: "Compare runs" })).toBeVisible();
  await expect(page.getByText("Spec differences")).toBeVisible();
  await expect(page.getByText(/sha256/).first()).toBeVisible();

  await page.getByRole("link", { name: "Models" }).click();
  await expect(page.getByRole("heading", { name: "cpu-smoke-test" })).toBeVisible();
  await expect(page.getByText("v2", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Edit tags of cpu-smoke-test v2" }).click();
  await page.getByLabel("Tags of cpu-smoke-test v2").fill("e2e, smoke");
  await page.getByRole("button", { name: "Save" }).click();
  await expect(page.getByText("smoke", { exact: true })).toBeVisible();
});
