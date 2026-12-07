import { Link, useNavigate } from "@tanstack/react-router";
import { MessagesSquare, Play } from "lucide-react";
import { useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { buttonClass } from "@/components/ui/button-styles";
import { Callout } from "@/components/ui/callout";
import { Card, CardBody, CardHeader } from "@/components/ui/card";
import { Dialog } from "@/components/ui/dialog";
import { useDraft } from "@/features/new-run/draft";
import { errorMessage } from "@/lib/api/errors";
import { useCheckpoints, useSubmitRun } from "@/lib/api/hooks";
import type { Checkpoint, RunDetail, RunParent, Spec } from "@/lib/api/types";
import { cn } from "@/lib/cn";
import { bytes, relative } from "@/lib/format";
import { getAt, setAt } from "@/lib/spec/paths";
import { fromYaml } from "@/lib/spec/yaml";

export type ResumeMode = "full" | "weights";

export function CheckpointList({
  run,
  revision,
  onResume,
}: {
  run: RunDetail;
  revision: number;
  onResume: (checkpoint: Checkpoint) => void;
}) {
  const checkpoints = useCheckpoints(run.id, revision);
  const items = checkpoints.data ?? [];
  const saved = items.filter((item) => item.kind === "checkpoint");
  const exported = items.filter((item) => item.kind === "artifact");

  return (
    <Card>
      <CardHeader
        title="Checkpoints and exports"
        description={items.length ? `${items.length} on disk` : undefined}
      />
      <CardBody className="space-y-4">
        {checkpoints.isError ? (
          <p className="text-xs text-bad">{errorMessage(checkpoints.error)}</p>
        ) : items.length === 0 ? (
          <p className="text-xs text-muted">
            {checkpoints.isPending ? "Looking for checkpoints…" : "No checkpoints on disk yet."}
          </p>
        ) : (
          <>
            <Group title="Checkpoints" items={saved} run={run} onResume={onResume} />
            <Group title="Exports" items={exported} run={run} onResume={onResume} />
          </>
        )}
      </CardBody>
    </Card>
  );
}

function Group({
  title,
  items,
  run,
  onResume,
}: {
  title: string;
  items: Checkpoint[];
  run: RunDetail;
  onResume: (checkpoint: Checkpoint) => void;
}) {
  if (items.length === 0) return null;
  return (
    <section>
      <h4 className="mb-1.5 text-[11px] font-semibold tracking-wide text-faint uppercase">
        {title}
      </h4>
      <ul className="space-y-2">
        {[...items].reverse().map((item) => (
          <li key={item.path} className="text-xs">
            <div className="flex items-center gap-2">
              <span className="truncate font-medium" title={item.path}>
                {item.step != null ? `step ${item.step.toLocaleString()}` : item.name}
              </span>
              <Badge tone="neutral" className="px-1.5 py-0 text-[10px]">
                {item.weights}
              </Badge>
              <span className="tabular ml-auto text-faint">{bytes(item.size_bytes)}</span>
              <Link
                to="/runs/$runId/playground"
                params={{ runId: run.id }}
                search={{ checkpoint: item.path }}
                className={buttonClass("ghost", "icon", "h-6 w-6")}
                aria-label={`Chat with ${item.name}`}
                title="Open in the playground"
              >
                <MessagesSquare />
              </Link>
              <Button
                size="icon"
                variant="ghost"
                className="h-6 w-6"
                aria-label={`Resume from ${item.name}`}
                title="Start a new run from here"
                onClick={() => onResume(item)}
              >
                <Play />
              </Button>
            </div>
            <p className="truncate font-mono text-[11px] text-muted" title={item.path}>
              {item.name} · saved {relative(item.modified_at)}
            </p>
          </li>
        ))}
      </ul>
    </section>
  );
}

const MODES: { value: ResumeMode; title: string; description: string }[] = [
  {
    value: "full",
    title: "Continue training",
    description:
      "Restores the weights, optimizer, learning-rate schedule and step counter. Changes to the schedule, batch size or data order are partly overridden by the saved state.",
  },
  {
    value: "weights",
    title: "New schedule from these weights",
    description:
      "Loads only the model or adapter weights and starts again at step 0, so every changed hyperparameter takes full effect.",
  },
];

export function resumeSpec(spec: Spec, checkpoint: Checkpoint, mode: ResumeMode): Spec {
  const withPath = setAt(spec, ["checkpointing", "resume_from"], checkpoint.path);
  return setAt(withPath, ["checkpointing", "resume_mode"], mode);
}

export function ResumeDialog({
  run,
  checkpoint,
  onClose,
}: {
  run: RunDetail;
  checkpoint: Checkpoint | null;
  onClose: () => void;
}) {
  return (
    <Dialog
      open={checkpoint != null}
      onClose={onClose}
      title="Start a new run from this checkpoint"
      description={
        checkpoint && <span className="font-mono text-xs break-all">{checkpoint.path}</span>
      }
    >
      {checkpoint && <ResumeForm run={run} checkpoint={checkpoint} onClose={onClose} />}
    </Dialog>
  );
}

function ResumeForm({
  run,
  checkpoint,
  onClose,
}: {
  run: RunDetail;
  checkpoint: Checkpoint;
  onClose: () => void;
}) {
  const navigate = useNavigate();
  const replaceDraft = useDraft((state) => state.replace);
  const submit = useSubmitRun();
  const exported = checkpoint.kind === "artifact";
  const [mode, setMode] = useState<ResumeMode>(exported ? "weights" : "full");
  const parsed = fromYaml(run.spec);
  if (!parsed.ok) {
    return (
      <Callout tone="bad" title="The run's spec could not be read">
        {parsed.error}
      </Callout>
    );
  }
  const spec = resumeSpec(parsed.spec, checkpoint, mode);
  const parent: RunParent = { id: run.id, relation: "resume", checkpoint: checkpoint.path };
  const outputDir = getAt(parsed.spec, ["output", "dir"]);
  const maxSteps = getAt(parsed.spec, ["training", "hyperparameters", "max_steps"]);
  const atEnd =
    mode === "full" &&
    typeof maxSteps === "number" &&
    checkpoint.step != null &&
    checkpoint.step >= maxSteps;

  function edit() {
    replaceDraft(spec, parent, run.target);
    onClose();
    void navigate({ to: "/new" });
  }

  function start() {
    submit.mutate(
      { spec, target: run.target, parent },
      {
        onSuccess: (created) => {
          onClose();
          void navigate({ to: "/runs/$runId", params: { runId: created.id } });
        },
      },
    );
  }

  return (
    <div className="space-y-4 text-sm">
      <fieldset className="space-y-2">
        <legend className="sr-only">How to use the checkpoint</legend>
        {MODES.map((option) => (
          <label
            key={option.value}
            className={cn(
              "flex cursor-pointer gap-3 rounded-lg border p-3 transition-colors has-[:disabled]:cursor-not-allowed has-[:disabled]:opacity-50",
              mode === option.value
                ? "border-accent bg-accent-soft"
                : "border-line hover:border-line-strong",
            )}
          >
            <input
              type="radio"
              name="resume-mode"
              value={option.value}
              checked={mode === option.value}
              disabled={exported && option.value === "full"}
              onChange={() => setMode(option.value)}
              className="mt-1 accent-[var(--accent)]"
            />
            <span>
              <span className="block font-medium text-fg">{option.title}</span>
              <span className="mt-0.5 block text-xs text-muted">{option.description}</span>
            </span>
          </label>
        ))}
      </fieldset>
      {exported && (
        <p className="text-xs text-muted">
          Exports keep no optimizer state, so they can only seed a new schedule.
        </p>
      )}
      {atEnd && (
        <p className="text-xs text-warn">
          This checkpoint is at the last step ({maxSteps.toLocaleString()}). Raise max_steps under
          Edit settings first, or training ends immediately.
        </p>
      )}
      {typeof outputDir === "string" && outputDir && (
        <Callout tone="warn" title="Shared output folder">
          This spec writes to <span className="font-mono">{outputDir}</span>, the same folder as the
          original run. Choose another folder under Edit settings to keep both runs' checkpoints.
        </Callout>
      )}
      {submit.isError && (
        <Callout tone="bad" title="The run was not started">
          {errorMessage(submit.error)}
        </Callout>
      )}
      <div className="flex justify-end gap-2 border-t border-line pt-4">
        <Button onClick={edit}>Edit settings first</Button>
        <Button variant="primary" onClick={start} disabled={submit.isPending}>
          {submit.isPending ? "Starting…" : "Start run"}
        </Button>
      </div>
    </div>
  );
}
