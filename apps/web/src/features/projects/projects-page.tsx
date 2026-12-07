import { Link, useNavigate } from "@tanstack/react-router";
import { FolderKanban, Plus, Upload } from "lucide-react";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Callout } from "@/components/ui/callout";
import { Card } from "@/components/ui/card";
import { EmptyState, PageHeader, Spinner } from "@/components/ui/misc";
import { errorMessage } from "@/lib/api/errors";
import { useProjects } from "@/lib/api/hooks";
import { relative } from "@/lib/format";
import { ImportProjectDialog, NewProjectDialog } from "./project-dialog";

export function ProjectsPage() {
  const projects = useProjects();
  const navigate = useNavigate();
  const [creating, setCreating] = useState(false);
  const [importing, setImporting] = useState(false);

  return (
    <div>
      <PageHeader
        title="Projects"
        description="Group runs, presets, datasets and models. A run joins the project named in its spec."
        actions={
          <>
            <Button variant="ghost" onClick={() => setImporting(true)}>
              <Upload />
              Import
            </Button>
            <Button variant="primary" onClick={() => setCreating(true)}>
              <Plus />
              New project
            </Button>
          </>
        }
      />
      {projects.isPending && <Spinner label="Loading projects" />}
      {projects.isError && (
        <Callout tone="bad" title="Could not load projects">
          {errorMessage(projects.error)}
        </Callout>
      )}
      {projects.data && projects.data.length === 0 && (
        <Card>
          <EmptyState
            icon={<FolderKanban />}
            title="No projects yet"
            description="Create a project, or set metadata.project in a run's spec to create one when the run starts."
            action={
              <Button variant="primary" onClick={() => setCreating(true)}>
                <Plus />
                New project
              </Button>
            }
          />
        </Card>
      )}
      {projects.data && projects.data.length > 0 && (
        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
          {projects.data.map((project) => (
            <Link
              key={project.name}
              to="/projects/$name"
              params={{ name: project.name }}
              className="group rounded-lg border border-line bg-surface p-4 shadow-xs transition-colors hover:border-accent"
            >
              <h2 className="font-semibold group-hover:text-accent">{project.name}</h2>
              <p className="mt-1 line-clamp-2 min-h-10 text-sm text-muted">
                {project.description || "No description."}
              </p>
              <dl className="tabular mt-3 flex gap-4 text-xs text-muted">
                <div>
                  <dt className="sr-only">Runs</dt>
                  <dd>
                    {project.runs} {project.runs === 1 ? "run" : "runs"}
                    {project.active_runs ? `, ${project.active_runs} active` : ""}
                  </dd>
                </div>
                <div>
                  <dt className="sr-only">Presets</dt>
                  <dd>
                    {project.presets} {project.presets === 1 ? "preset" : "presets"}
                  </dd>
                </div>
                <div className="ml-auto">
                  <dt className="sr-only">Last activity</dt>
                  <dd>{relative(project.last_activity ?? project.created_at)}</dd>
                </div>
              </dl>
            </Link>
          ))}
        </div>
      )}
      <NewProjectDialog
        open={creating}
        onClose={() => setCreating(false)}
        onCreated={(project) => {
          setCreating(false);
          void navigate({ to: "/projects/$name", params: { name: project.name } });
        }}
      />
      <ImportProjectDialog
        open={importing}
        onClose={() => setImporting(false)}
        onImported={(project) => {
          setImporting(false);
          void navigate({ to: "/projects/$name", params: { name: project.name } });
        }}
      />
    </div>
  );
}
