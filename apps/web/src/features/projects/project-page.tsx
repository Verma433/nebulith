import { Link, useNavigate } from "@tanstack/react-router";
import { ChevronRight, Download, Pencil, Plus, Trash2 } from "lucide-react";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Callout } from "@/components/ui/callout";
import { Card, CardBody, CardHeader } from "@/components/ui/card";
import { ConfirmDialog } from "@/components/ui/confirm";
import { Textarea } from "@/components/ui/input";
import { PageHeader, Spinner, Stat } from "@/components/ui/misc";
import { useDraft } from "@/features/new-run/draft";
import { PresetList } from "@/features/presets/preset-list";
import { RunsTable } from "@/features/runs/runs-table";
import { useAccess } from "@/features/session/use-access";
import { errorMessage } from "@/lib/api/errors";
import {
  useDeleteProject,
  useExportProject,
  usePresets,
  useProject,
  useRuns,
  useUpdateProject,
} from "@/lib/api/hooks";
import { isTerminal, type ProjectDetail } from "@/lib/api/types";
import { downloadBlob } from "@/lib/download";
import { bytes, relative, timestamp } from "@/lib/format";
import { useNow } from "@/lib/use-now";
import { LineageCard } from "./lineage-card";
import { MembersCard } from "./members-card";

export function ProjectPage({ name }: { name: string }) {
  const project = useProject(name);
  const runs = useRuns();
  const presets = usePresets();
  const navigate = useNavigate();
  const setDraft = useDraft((state) => state.set);
  const remove = useDeleteProject(name);
  const exporting = useExportProject(name);
  const access = useAccess();
  const manage = access.canManageProject(name);
  const [deleting, setDeleting] = useState(false);

  const projectRuns = (runs.data ?? []).filter((run) => run.project === name);
  const projectPresets = (presets.data ?? []).filter((preset) => preset.project === name);
  const now = useNow(projectRuns.some((run) => !isTerminal(run.status)));

  if (project.isPending) return <Spinner className="m-8" label="Loading project" />;
  if (project.isError) {
    return (
      <Callout tone="bad" title="Could not load this project">
        {errorMessage(project.error)}
      </Callout>
    );
  }
  const detail = project.data;
  const empty = detail.runs === 0 && detail.presets === 0;

  function newRun() {
    setDraft(["metadata", "project"], name);
    void navigate({ to: "/new" });
  }

  return (
    <div>
      <nav aria-label="Breadcrumb" className="mb-3 flex items-center gap-1 text-xs text-muted">
        <Link to="/projects" className="hover:text-fg">
          Projects
        </Link>
        <ChevronRight className="size-3" aria-hidden />
        <span className="truncate text-fg">{name}</span>
      </nav>
      <PageHeader
        title={name}
        description={`Created ${relative(detail.created_at, now)}`}
        actions={
          <>
            <Button
              variant="ghost"
              disabled={exporting.isPending}
              title="Download the runs, events, presets and model records as a bundle"
              onClick={() =>
                exporting.mutate(undefined, {
                  onSuccess: (blob) => downloadBlob(`${name}.nebulith.zip`, blob),
                })
              }
            >
              <Download />
              Export
            </Button>
            {manage && (
              <Button
                variant="ghost"
                onClick={() => setDeleting(true)}
                disabled={!empty}
                title={empty ? "Delete this project" : "Only empty projects can be deleted"}
              >
                <Trash2 />
                Delete
              </Button>
            )}
            {access.canContribute(name) && (
              <Button variant="primary" onClick={newRun}>
                <Plus />
                New run in project
              </Button>
            )}
          </>
        }
      />
      <Description project={detail} editable={manage} />

      <dl className="mb-6 grid grid-cols-2 gap-4 rounded-lg border border-line bg-surface p-4 sm:grid-cols-5">
        <Stat label="Runs" value={detail.runs} />
        <Stat label="Active" value={detail.active_runs} />
        <Stat label="Presets" value={detail.presets} />
        <Stat label="Dataset versions" value={detail.datasets?.length ?? 0} />
        <Stat label="Models" value={detail.models?.length ?? 0} />
      </dl>

      <section className="mb-8">
        <h2 className="mb-2 text-sm font-semibold">Runs</h2>
        {projectRuns.length > 0 ? (
          <RunsTable runs={projectRuns} now={now} showProject={false} />
        ) : (
          <p className="text-sm text-muted">
            No runs yet. Runs whose spec sets metadata.project to {name} appear here.
          </p>
        )}
      </section>

      <LineageCard project={name} />

      <section className="mb-8">
        <h2 className="mb-2 text-sm font-semibold">Presets</h2>
        {projectPresets.length > 0 ? (
          <PresetList presets={projectPresets} showProject={false} />
        ) : (
          <p className="text-sm text-muted">
            No presets in this project. Save one from the new-run page; your personal presets are
            available here too.
          </p>
        )}
      </section>

      <div className="grid gap-4 xl:grid-cols-2">
        <DatasetsCard project={detail} />
        <ModelsCard project={detail} />
        {access.multiUser && <MembersCard project={name} manage={manage} />}
      </div>

      <ConfirmDialog
        open={deleting}
        title="Delete project"
        confirmLabel="Delete project"
        pending={remove.isPending}
        error={remove.isError ? errorMessage(remove.error) : undefined}
        onClose={() => setDeleting(false)}
        onConfirm={() =>
          remove.mutate(undefined, { onSuccess: () => void navigate({ to: "/projects" }) })
        }
      >
        <p>
          Delete the empty project <strong>{name}</strong>?
        </p>
      </ConfirmDialog>
    </div>
  );
}

function Description({ project, editable }: { project: ProjectDetail; editable: boolean }) {
  const update = useUpdateProject(project.name);
  const [editing, setEditing] = useState(false);
  const [text, setText] = useState(project.description);

  if (!editing) {
    return (
      <div className="-mt-3 mb-6 flex items-start gap-2 text-sm">
        <p className={project.description ? "text-fg" : "text-muted"}>
          {project.description || "No description."}
        </p>
        {editable && (
          <Button
            size="icon"
            variant="ghost"
            className="h-6 w-6"
            aria-label="Edit description"
            onClick={() => {
              setText(project.description);
              setEditing(true);
            }}
          >
            <Pencil />
          </Button>
        )}
      </div>
    );
  }
  return (
    <div className="-mt-3 mb-6 space-y-2">
      <Textarea
        aria-label="Project description"
        rows={3}
        value={text}
        onChange={(event) => setText(event.target.value)}
      />
      {update.isError && <p className="text-xs text-bad">{errorMessage(update.error)}</p>}
      <div className="flex gap-2">
        <Button
          size="sm"
          variant="primary"
          disabled={update.isPending}
          onClick={() => update.mutate(text, { onSuccess: () => setEditing(false) })}
        >
          Save
        </Button>
        <Button size="sm" onClick={() => setEditing(false)}>
          Cancel
        </Button>
      </div>
    </div>
  );
}

function DatasetsCard({ project }: { project: ProjectDetail }) {
  const datasets = project.datasets ?? [];
  return (
    <Card className="overflow-x-auto">
      <CardHeader
        title="Datasets"
        description="Every dataset version the project's runs trained on, from their provenance records."
      />
      {datasets.length === 0 ? (
        <CardBody>
          <p className="text-xs text-muted">No runs have recorded their datasets yet.</p>
        </CardBody>
      ) : (
        <table className="mt-2 w-full text-left text-xs">
          <thead className="text-muted">
            <tr className="border-b border-line">
              <th className="px-4 py-2 font-medium">Path</th>
              <th className="px-4 py-2 font-medium">Version</th>
              <th className="px-4 py-2 text-right font-medium">Runs</th>
            </tr>
          </thead>
          <tbody>
            {datasets.map((dataset) => (
              <tr
                key={`${dataset.path}-${dataset.sha256 ?? dataset.commit ?? ""}`}
                className="border-b border-line last:border-0"
              >
                <td className="max-w-xs px-4 py-2">
                  <div className="font-mono break-all">{dataset.path}</div>
                  <div className="text-faint">
                    {dataset.format}
                    {dataset.bytes != null ? ` · ${bytes(dataset.bytes)}` : ""} · last used{" "}
                    <span title={timestamp(dataset.last_used)}>{relative(dataset.last_used)}</span>
                  </div>
                </td>
                <td className="px-4 py-2 font-mono" title={dataset.sha256 ?? dataset.commit ?? ""}>
                  {(dataset.sha256 ?? dataset.commit)?.slice(0, 12) ?? (
                    <span className="font-sans text-faint">not hashed</span>
                  )}
                </td>
                <td className="tabular px-4 py-2 text-right">{dataset.runs.length}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </Card>
  );
}

function ModelsCard({ project }: { project: ProjectDetail }) {
  const models = project.models ?? [];
  return (
    <Card className="overflow-x-auto">
      <CardHeader title="Models" description="Exports produced by the project's runs." />
      {models.length === 0 ? (
        <CardBody>
          <p className="text-xs text-muted">No exports yet.</p>
        </CardBody>
      ) : (
        <ul className="mt-2 divide-y divide-line text-xs">
          {models.map((model) => (
            <li key={`${model.run_id}-${model.path}`} className="px-4 py-2">
              <div className="flex items-center gap-2">
                <span className="font-medium">{model.kind}</span>
                <span className="text-faint">from</span>
                <Link
                  to="/runs/$runId"
                  params={{ runId: model.run_id }}
                  className="text-accent hover:underline"
                >
                  {model.run_name}
                </Link>
                <span className="tabular ml-auto text-muted">
                  {model.bytes != null ? bytes(model.bytes) : ""}
                </span>
              </div>
              <div className="font-mono break-all text-muted">{model.path}</div>
            </li>
          ))}
        </ul>
      )}
    </Card>
  );
}
