import { act, fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useCallback, useState } from "react";
import { describe, expect, it, vi } from "vitest";
import type { Issue, Spec } from "@/lib/api/types";
import jobSchema from "@/lib/spec/job-spec.schema.json";
import { type Path, setAt, unsetAt } from "@/lib/spec/paths";
import type { JsonSchema } from "@/lib/spec/schema";
import type { FormExtensions } from "./context";
import { SpecForm } from "./spec-form";

const START: Spec = {
  apiVersion: "nebulith/v1",
  kind: "TrainingJob",
  metadata: { name: "demo" },
  model: { source: "hf", id: "org/model" },
  data: { schema: "chat", train: [{ path: "/data/train.jsonl", format: "jsonl" }] },
};

let latest: Spec = START;

function Harness({
  issues = [],
  initial = START,
  extensions,
}: {
  issues?: Issue[];
  initial?: Spec;
  extensions?: FormExtensions;
}) {
  const [spec, setSpec] = useState<Spec>(initial);
  const [collapsed, setCollapsed] = useState<string[]>([]);
  latest = spec;
  const onSet = useCallback(
    (path: Path, value: unknown) => setSpec((current) => setAt(current, path, value)),
    [],
  );
  const onUnset = useCallback(
    (path: Path, floor: number) => setSpec((current) => unsetAt(current, path, floor)),
    [],
  );
  return (
    <SpecForm
      schema={jobSchema as JsonSchema}
      spec={spec}
      issues={issues}
      collapsed={collapsed}
      onToggle={(section) =>
        setCollapsed((current) =>
          current.includes(section)
            ? current.filter((item) => item !== section)
            : [...current, section],
        )
      }
      onSet={onSet}
      onUnset={onUnset}
      extensions={extensions}
    />
  );
}

function row(id: string): HTMLElement {
  const element = document.getElementById(`field-${id}`);
  if (!element) throw new Error(`no field ${id}`);
  return element;
}

describe("SpecForm", () => {
  it("renders every section with schema help and defaults", () => {
    render(<Harness />);
    for (const section of ["Metadata", "Model", "Data", "Training", "Resources", "Tracking"]) {
      expect(screen.getByRole("button", { name: new RegExp(`^${section}`) })).toBeInTheDocument();
    }
    const lr = row("training.hyperparameters.learning_rate");
    expect(within(lr).getByText("Peak learning rate after warmup.")).toBeInTheDocument();
    expect(within(lr).getByText(/Default 0.0002/)).toBeInTheDocument();
    expect(within(lr).getByRole("link", { name: /Docs/ })).toHaveAttribute("target", "_blank");
  });

  it("writes edited numbers and removes values reset to their default", async () => {
    render(<Harness />);
    const input = within(row("training.hyperparameters.learning_rate")).getByRole("textbox");
    await userEvent.type(input, "5e-5");
    expect(latest.training).toEqual({ hyperparameters: { learning_rate: 5e-5 } });

    await userEvent.click(screen.getByRole("button", { name: "Reset learning_rate to default" }));
    expect(latest.training).toBeUndefined();
  });

  it("keeps the discriminator when editing a defaulted union and carries shared keys on switch", async () => {
    render(<Harness />);
    const objective = within(row("training.objective")).getByRole("combobox");
    await userEvent.selectOptions(objective, "dpo");
    expect(latest.training).toEqual({ objective: { type: "dpo" } });

    const beta = within(row("training.objective.beta")).getByRole("textbox");
    await userEvent.clear(beta);
    await userEvent.type(beta, "0.2");
    expect(latest.training).toEqual({ objective: { type: "dpo", beta: 0.2 } });

    await userEvent.selectOptions(objective, "orpo");
    expect((latest.training as { objective: object }).objective).toEqual({
      type: "orpo",
      beta: 0.2,
    });
  });

  it("accepts the string shorthand for unions", async () => {
    render(<Harness initial={{ ...START, training: { objective: "pretrain" } }} />);
    expect(within(row("training.objective")).getByRole("combobox")).toHaveValue("pretrain");
  });

  it("adds and removes list items", async () => {
    render(<Harness />);
    await userEvent.click(screen.getByRole("button", { name: "Add train" }));
    expect((latest.data as { train: unknown[] }).train).toHaveLength(2);
    await userEvent.click(screen.getByRole("button", { name: "Remove train 1" }));
    expect((latest.data as { train: unknown[] }).train).toEqual([{}]);
  });

  it("toggles optional groups and edits tags", async () => {
    render(<Harness />);
    await userEvent.click(screen.getByRole("switch", { name: "Enable Early stopping" }));
    expect(latest.early_stopping).toEqual({});

    const tags = within(row("metadata.tags")).getByRole("textbox");
    await userEvent.type(tags, "lora{Enter}chat{Enter}");
    expect((latest.metadata as { tags: string[] }).tags).toEqual(["lora", "chat"]);
  });

  it("shows server issues inline and counts them per section", () => {
    const issues: Issue[] = [
      {
        path: "model.id",
        message: "required field is missing",
        code: "missing",
        severity: "error",
      },
    ];
    render(<Harness issues={issues} />);
    expect(within(row("model.id")).getByText("required field is missing")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^Model.*1 issue/ })).toBeInTheDocument();
  });

  it("collapses sections", async () => {
    render(<Harness />);
    const header = screen.getByRole("button", { name: /^Tracking/ });
    expect(header).toHaveAttribute("aria-expanded", "true");
    await act(async () => fireEvent.click(header));
    expect(header).toHaveAttribute("aria-expanded", "false");
    expect(document.getElementById("field-tracking.log_every")).toBeNull();
  });

  it("offers a file browser for path fields and writes the pick", async () => {
    const browse = vi.fn<NonNullable<FormExtensions["browse"]>>();
    render(<Harness extensions={{ browse }} />);

    await userEvent.click(
      within(row("data.train[0].path")).getByRole("button", { name: "Browse for path" }),
    );
    expect(browse).toHaveBeenCalledWith(
      expect.objectContaining({ kind: "file", value: "/data/train.jsonl" }),
    );
    act(() => browse.mock.calls[0]?.[0].onPick("/data/other.jsonl"));

    expect(within(row("data.train[0].path")).getByRole("textbox")).toHaveValue("/data/other.jsonl");
  });

  it("renders extension content for list items, unions and sections", () => {
    render(
      <Harness
        extensions={{
          itemActions: (path) => <span>actions for {path.join(".")}</span>,
          after: (path) => (path.join(".") === "model" ? <span>after model</span> : null),
          sectionEnd: (section) => (section === "metadata" ? <span>end of metadata</span> : null),
        }}
      />,
    );

    expect(screen.getByText("actions for data.train.0")).toBeInTheDocument();
    expect(screen.getByText("after model")).toBeInTheDocument();
    expect(screen.getAllByText("end of metadata")).toHaveLength(1);
  });
});
