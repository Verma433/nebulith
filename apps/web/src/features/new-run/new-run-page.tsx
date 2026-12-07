import { Link, useNavigate } from "@tanstack/react-router";
import {
  Bookmark,
  Download,
  FileCode2,
  ListTree,
  RotateCcw,
  ScanSearch,
  Upload,
} from "lucide-react";
import { useCallback, useMemo, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Callout } from "@/components/ui/callout";
import { Select } from "@/components/ui/input";
import { PageHeader, Spinner } from "@/components/ui/misc";
import { Tabs } from "@/components/ui/tabs";
import { FilePicker, type PickRequest } from "@/features/files/file-picker";
import { PresetDialog, type PresetEditing } from "@/features/presets/preset-dialog";
import { ParentLink } from "@/features/runs/lineage";
import { ApiError, errorMessage } from "@/lib/api/errors";
import {
  useEngine,
  useEstimate,
  useHardware,
  usePresets,
  useProjects,
  useSpecSchema,
  useSubmitRun,
  useTargets,
  useValidation,
} from "@/lib/api/hooks";
import type { Issue, Spec } from "@/lib/api/types";
import { download } from "@/lib/download";
import { deepEqual, type Path, setDotted } from "@/lib/spec/paths";
import { isRecord } from "@/lib/spec/schema";
import { fromYaml, toYaml } from "@/lib/spec/yaml";
import { useDraft } from "./draft";
import type { FormExtensions } from "./form/context";
import { SpecForm, sectionOf } from "./form/spec-form";
import { type CodeConsent, ConfirmCode, consentFor } from "./inspect/confirm-code";
import { DatasetInspector } from "./inspect/dataset-inspector";
import { ModelPanel } from "./inspect/model-panel";
import { capacityOf, EstimateCard, SubmitCard, TargetCard, ValidationCard } from "./panels";
import { SweepCard } from "./sweep-card";
import { STARTER, TEMPLATES } from "./templates";
import { YamlEditor } from "./yaml-editor";

type Mode = "form" | "yaml";

export function NewRunPage() {
  const navigate = useNavigate();
  const schema = useSpecSchema();
  const targets = useTargets();
  const presets = usePresets();
  const projects = useProjects();
  const [savingPreset, setSavingPreset] = useState<PresetEditing | null>(null);
  const {
    spec,
    target,
    origin,
    collapsed,
    set,
    unset,
    replace,
    setTarget,
    toggle,
    reveal,
    unlink,
  } = useDraft();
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
  const engine = useEngine(
    target,
    selectedTarget?.connected === true && usesManagedEnvironment(spec),
  );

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

  const [picker, setPicker] = useState<PickRequest | null>(null);
  const [inspecting, setInspecting] = useState<Path | null>(null);
  const [consent, setConsent] = useState<CodeConsent | null>(null);
  const specRef = useRef(spec);
  specRef.current = spec;

  const onSet = useCallback(
    (path: Path, value: unknown) => {
      const needed = value === true ? consentFor(path, modelName(specRef.current)) : null;
      if (needed) setConsent(needed);
      else set(path, value);
    },
    [set],
  );
  const onUnset = useCallback((path: Path, floor: number) => unset(path, floor), [unset]);

  const extensions = useMemo<FormExtensions>(
    () => ({
      browse: setPicker,
      itemActions: (path) =>
        isDatasetSource(path) ? (
          <Button
            size="sm"
            variant="ghost"
            className="text-accent"
            aria-label={datasetLabel(path)}
            onClick={() => setInspecting(path)}
          >
            <ScanSearch />
            Inspect
          </Button>
        ) : null,
      sectionEnd: (section) =>
        section === "metadata" ? (
          <ProjectPicker
            projects={projects.data?.map((project) => project.name) ?? []}
            current={projectOf(spec)}
            onPick={(name) => set(["metadata", "project"], name)}
          />
        ) : null,
      after: (path) =>
        path.length === 1 && path[0] === "model" ? (
          <ModelPanel
            target={target}
            spec={spec}
            onAllowRemoteCode={() =>
              setConsent(consentFor(["model", "trust_remote_code"], modelName(spec)))
            }
          />
        ) : null,
    }),
    [target, spec, projects.data, set],
  );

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
      origin,
    );
  }

  function startFrom(value: string) {
    if (value.startsWith(PRESET_PREFIX)) {
      const preset = presets.data?.find((item) => `${PRESET_PREFIX}${item.id}` === value);
      const parsed = preset ? fromYaml(preset.spec) : null;
      if (parsed?.ok) replace(parsed.spec);
      else if (parsed) setImportError(`${preset?.name}: ${parsed.error}`);
      return;
    }
    const template = TEMPLATES.find((item) => item.id === value);
    if (template) replace(template.spec);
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
              onChange={(event) => startFrom(event.target.value)}
            >
              <option value="" disabled>
                Start from…
              </option>
              <optgroup label="Templates">
                {TEMPLATES.map((template) => (
                  <option key={template.id} value={template.id} title={template.description}>
                    {template.name}
                  </option>
                ))}
              </optgroup>
              {presets.data && presets.data.length > 0 && (
                <optgroup label="Saved presets">
                  {presets.data.map((preset) => (
                    <option
                      key={preset.id}
                      value={`${PRESET_PREFIX}${preset.id}`}
                      title={preset.description}
                    >
                      {preset.project ? `${preset.name} (${preset.project})` : preset.name}
                    </option>
                  ))}
                </optgroup>
              )}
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
              onClick={() =>
                setSavingPreset({
                  draft: { name, description: "", project: projectOf(spec), spec },
                })
              }
            >
              <Bookmark />
              Save as preset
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

      {origin && (
        <Callout tone="info" title="Linked to an earlier run" className="mb-4">
          <span className="flex flex-wrap items-center gap-x-3 gap-y-1">
            <span>
              This run will be recorded as <ParentLink parent={origin} />.
            </span>
            <Button size="sm" variant="ghost" onClick={unlink}>
              Unlink
            </Button>
          </span>
        </Callout>
      )}
      {engine.data && !engine.data.ready && (
        <Callout
          tone="warn"
          title={`The training engine is not installed on ${target}`}
          className="mb-4"
        >
          {engine.data.install?.state === "running"
            ? "It is being installed now. Runs can start once it finishes."
            : "Runs need PyTorch and the training libraries. "}
          {engine.data.install?.state !== "running" && (
            <Link to="/targets" className="font-medium underline">
              Install it on the Targets page
            </Link>
          )}
        </Callout>
      )}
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
              extensions={extensions}
            />
          ) : (
            <YamlEditor spec={spec} onChange={(next) => replace(next, origin)} />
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
            onSubmit={(priority) => {
              setSubmittedFor(spec);
              submit.mutate(
                { spec, target, parent: origin, priority },
                {
                  onSuccess: (run) =>
                    void navigate({ to: "/runs/$runId", params: { runId: run.id } }),
                },
              );
            }}
          />
          <SweepCard
            spec={spec}
            target={target}
            blocked={blocked}
            onStarted={(sweep) =>
              void navigate({
                to: "/compare",
                search: { runs: sweep.runs.map((run) => run.id).join(",") },
              })
            }
          />
        </aside>
      </div>

      <FilePicker target={target} request={picker} onClose={() => setPicker(null)} />
      <PresetDialog
        editing={savingPreset}
        title="Save as preset"
        onClose={() => setSavingPreset(null)}
      />
      <DatasetInspector
        target={target}
        path={inspecting}
        spec={spec}
        onSet={onSet}
        onUnset={onUnset}
        onClose={() => setInspecting(null)}
      />
      <ConfirmCode
        consent={consent}
        onClose={() => setConsent(null)}
        onConfirm={(granted) => {
          set(granted.path, true);
          setConsent(null);
        }}
      />
    </div>
  );
}

const PRESET_PREFIX = "preset:";

function usesManagedEnvironment(spec: Spec): boolean {
  const resources = isRecord(spec.resources) ? spec.resources : {};
  const environment = isRecord(resources.environment) ? resources.environment : {};
  return (environment.type ?? "managed") === "managed";
}

function projectOf(spec: Spec): string | null {
  const metadata = isRecord(spec.metadata) ? spec.metadata : {};
  return typeof metadata.project === "string" && metadata.project ? metadata.project : null;
}

function ProjectPicker({
  projects,
  current,
  onPick,
}: {
  projects: string[];
  current: string | null;
  onPick: (name: string) => void;
}) {
  const choices = projects.filter((name) => name !== current);
  if (choices.length === 0) return null;
  return (
    <div className="flex flex-wrap items-center gap-1.5 pb-2 text-xs text-muted">
      <span>Existing projects:</span>
      {choices.map((name) => (
        <Button
          key={name}
          size="sm"
          variant="ghost"
          className="h-6 px-2 text-accent"
          onClick={() => onPick(name)}
        >
          {name}
        </Button>
      ))}
    </div>
  );
}

function isDatasetSource(path: Path): boolean {
  const key = path.slice(0, -1).join(".");
  return (
    (key === "data.train" || key === "data.validation.sources") && typeof path.at(-1) === "number"
  );
}

function datasetLabel(path: Path): string {
  const kind = path.includes("validation") ? "validation" : "training";
  return `Inspect ${kind} dataset ${Number(path.at(-1)) + 1}`;
}

function modelName(spec: Spec): string {
  const model = isRecord(spec.model) ? spec.model : {};
  const name = model.id ?? model.path;
  return typeof name === "string" && name.trim() ? name : "this model";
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
