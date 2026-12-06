import { useNavigate } from "@tanstack/react-router";
import { Download, FileCode2, ListTree, RotateCcw, Upload } from "lucide-react";
import { useCallback, useMemo, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Callout } from "@/components/ui/callout";
import { Select } from "@/components/ui/input";
import { PageHeader, Spinner } from "@/components/ui/misc";
import { Tabs } from "@/components/ui/tabs";
import { ApiError, errorMessage } from "@/lib/api/errors";
import {
  useEstimate,
  useHardware,
  useSpecSchema,
  useSubmitRun,
  useTargets,
  useValidation,
} from "@/lib/api/hooks";
import type { Issue, Spec } from "@/lib/api/types";
import { download } from "@/lib/download";
import { deepEqual, type Path, setDotted } from "@/lib/spec/paths";
import { fromYaml, toYaml } from "@/lib/spec/yaml";
import { useDraft } from "./draft";
import { SpecForm, sectionOf } from "./form/spec-form";
import { capacityOf, EstimateCard, SubmitCard, TargetCard, ValidationCard } from "./panels";
import { STARTER, TEMPLATES } from "./templates";
import { YamlEditor } from "./yaml-editor";

type Mode = "form" | "yaml";

export function NewRunPage() {
  const navigate = useNavigate();
  const schema = useSpecSchema();
  const targets = useTargets();
  const { spec, target, collapsed, set, unset, replace, setTarget, toggle, reveal } = useDraft();
  const [mode, setMode] = useState<Mode>("form");
  const [importError, setImportError] = useState<string | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);

  const validation = useValidation(spec);
  const estimate = useEstimate();
  const [estimatedFor, setEstimatedFor] = useState<Spec | null>(null);
  const submit = useSubmitRun();
  const [submittedFor, setSubmittedFor] = useState<Spec | null>(null);

  const selectedTarget = targets.data?.find((item) => item.name === target);
  const hardware = useHardware(target, selectedTarget?.connected === true);

  const submitIssues =
    submit.error instanceof ApiError && deepEqual(submittedFor, spec) ? submit.error.issues : [];
  const issues = useMemo<Issue[]>(
    () => [...(validation.data?.issues ?? []), ...submitIssues],
    [validation.data, submitIssues],
  );
  const errors = issues.filter((issue) => issue.severity === "error").length;
  const advisoryWarnings =
    (estimate.data && deepEqual(estimatedFor, spec)
      ? estimate.data.advice.filter((a) => a.level === "warning").length
      : 0) + issues.filter((issue) => issue.severity === "warning").length;

  const onSet = useCallback((path: Path, value: unknown) => set(path, value), [set]);
  const onUnset = useCallback((path: Path, floor: number) => unset(path, floor), [unset]);

  function selectIssue(issue: Issue) {
    setMode("form");
    reveal(sectionOf(issue.path));
    requestAnimationFrame(() => focusIssue(issue.path));
  }

  function applyChanges(changes: Record<string, unknown>) {
    replace(
      Object.entries(changes).reduce<Spec>(
        (next, [path, value]) => setDotted(next, path, value),
        spec,
      ),
    );
  }

  async function importFile(file: File) {
    const parsed = fromYaml(await file.text());
    if (!parsed.ok) {
      setImportError(`${file.name}: ${parsed.error}`);
      return;
    }
    setImportError(null);
    replace(parsed.spec);
  }

  const blocked = !validation.settled
    ? "Waiting for validation…"
    : errors > 0
      ? "Fix the errors before starting."
      : selectedTarget && !selectedTarget.connected
        ? "The selected target is offline."
        : null;

  if (schema.isPending) return <Spinner className="m-8" label="Loading the job spec schema" />;
  if (schema.isError)
    return (
      <Callout tone="bad" title="Could not load the job spec schema">
        {errorMessage(schema.error)}
      </Callout>
    );

  const name =
    typeof (spec.metadata as { name?: unknown })?.name === "string"
      ? (spec.metadata as { name: string }).name
      : "job";

  return (
    <div>
      <PageHeader
        title="New run"
        description="Every parameter is editable. Help, defaults and docs links come from the job spec schema."
        actions={
          <>
            <Select
              aria-label="Start from a template"
              className="h-9 w-48"
              value=""
              onChange={(event) => {
                const template = TEMPLATES.find((item) => item.id === event.target.value);
                if (template) replace(template.spec);
              }}
            >
              <option value="" disabled>
                Start from template…
              </option>
              {TEMPLATES.map((template) => (
                <option key={template.id} value={template.id} title={template.description}>
                  {template.name}
                </option>
              ))}
            </Select>
            <input
              ref={fileInput}
              type="file"
              accept=".yaml,.yml,application/yaml,text/yaml"
              className="hidden"
              aria-label="Import a YAML job spec"
              onChange={(event) => {
                const file = event.target.files?.[0];
                if (file) void importFile(file);
                event.target.value = "";
              }}
            />
            <Button onClick={() => fileInput.current?.click()}>
              <Upload />
              Import
            </Button>
            <Button onClick={() => download(`${name}.yaml`, toYaml(spec), "application/yaml")}>
              <Download />
              Export
            </Button>
            <Button
              variant="ghost"
              onClick={() => replace(STARTER.spec)}
              title="Start over from the default template"
            >
              <RotateCcw />
              Reset
            </Button>
          </>
        }
      />

      {importError && (
        <Callout tone="bad" title="Import failed" className="mb-4">
          {importError}
        </Callout>
      )}

      <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_340px]">
        <div className="min-w-0">
          <Tabs
            label="Editor mode"
            className="mb-4"
            value={mode}
            onChange={setMode}
            items={[
              {
                value: "form",
                label: (
                  <>
                    <ListTree className="size-4" aria-hidden />
                    Form
                  </>
                ),
              },
              {
                value: "yaml",
                label: (
                  <>
                    <FileCode2 className="size-4" aria-hidden />
                    YAML
                  </>
                ),
              },
            ]}
          />
          {mode === "form" ? (
            <SpecForm
              schema={schema.data}
              spec={spec}
              issues={issues}
              collapsed={collapsed}
              onToggle={toggle}
              onSet={onSet}
              onUnset={onUnset}
            />
          ) : (
            <YamlEditor spec={spec} onChange={replace} />
          )}
        </div>

        <aside className="space-y-4 lg:sticky lg:top-6 lg:self-start" aria-label="Run checks">
          <TargetCard targets={targets.data} value={target} onChange={setTarget} />
          <ValidationCard
            issues={issues}
            checking={!validation.settled}
            failed={validation.isError}
            onSelect={selectIssue}
          />
          <EstimateCard
            estimate={estimate.data}
            stale={estimate.data != null && !deepEqual(estimatedFor, spec)}
            pending={estimate.isPending}
            error={estimate.error ? errorMessage(estimate.error) : null}
            capacity={capacityOf(spec, hardware.data)}
            disabled={errors > 0 || !selectedTarget?.connected}
            onEstimate={() => {
              setEstimatedFor(spec);
              estimate.mutate({ spec, target });
            }}
            onApply={applyChanges}
          />
          <SubmitCard
            blocked={blocked}
            warnings={advisoryWarnings}
            pending={submit.isPending}
            error={
              submit.error && deepEqual(submittedFor, spec) ? errorMessage(submit.error) : null
            }
            onSubmit={() => {
              setSubmittedFor(spec);
              submit.mutate(
                { spec, target },
                {
                  onSuccess: (run) =>
                    void navigate({ to: "/runs/$runId", params: { runId: run.id } }),
                },
              );
            }}
          />
        </aside>
      </div>
    </div>
  );
}

function focusIssue(path: string) {
  let candidate = path;
  while (candidate) {
    const element = document.getElementById(`field-${candidate}`);
    if (element) {
      element.scrollIntoView({ behavior: "smooth", block: "center" });
      const input = document.getElementById(`${element.id}-input`);
      (input ?? element).focus({ preventScroll: true });
      return;
    }
    candidate = candidate.replace(/(\.[^.[\]]+|\[\d+\])$/, "");
  }
  document.getElementById(`section-${sectionOf(path)}`)?.scrollIntoView({ behavior: "smooth" });
}
