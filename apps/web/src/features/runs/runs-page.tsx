import { Link } from "@tanstack/react-router";
import { FlaskConical, GitCompareArrows, Plus } from "lucide-react";
import { useState } from "react";
import { buttonClass } from "@/components/ui/button-styles";
import { Callout } from "@/components/ui/callout";
import { Card } from "@/components/ui/card";
import { Select } from "@/components/ui/input";
import { EmptyState, PageHeader, Spinner } from "@/components/ui/misc";
import { errorMessage } from "@/lib/api/errors";
import { useRuns } from "@/lib/api/hooks";
import { isTerminal } from "@/lib/api/types";
import { useNow } from "@/lib/use-now";
import { RunsTable } from "./runs-table";

const ALL = "";
const NONE = "_none";

export function RunsPage() {
  const runs = useRuns();
  const [project, setProject] = useState(ALL);
  const [selected, setSelected] = useState<ReadonlySet<string>>(new Set());
  const active = runs.data?.filter((run) => !isTerminal(run.status)).length ?? 0;
  const now = useNow(active > 0);
  const projects = [...new Set((runs.data ?? []).flatMap((run) => run.project ?? []))].sort();
  const shown = (runs.data ?? []).filter(
    (run) => project === ALL || (project === NONE ? !run.project : run.project === project),
  );

  return (
    <div>
      <PageHeader
        title="Runs"
        description={
          runs.data
            ? `${runs.data.length} ${runs.data.length === 1 ? "run" : "runs"}${active ? `, ${active} active` : ""}`
            : undefined
        }
        actions={
          <>
            {projects.length > 0 && (
              <Select
                aria-label="Filter by project"
                className="w-48"
                value={project}
                onChange={(event) => setProject(event.target.value)}
              >
                <option value={ALL}>All projects</option>
                {projects.map((name) => (
                  <option key={name} value={name}>
                    {name}
                  </option>
                ))}
                <option value={NONE}>No project</option>
              </Select>
            )}
            {selected.size >= 2 && (
              <Link
                to="/compare"
                search={{ runs: [...selected].join(",") }}
                className={buttonClass()}
              >
                <GitCompareArrows />
                Compare {selected.size}
              </Link>
            )}
            <Link to="/new" className={buttonClass("primary")}>
              <Plus />
              New run
            </Link>
          </>
        }
      />
      {runs.isPending && <Spinner label="Loading runs" />}
      {runs.isError && (
        <Callout tone="bad" title="Could not load runs">
          {errorMessage(runs.error)}
        </Callout>
      )}
      {runs.data && runs.data.length === 0 && (
        <Card>
          <EmptyState
            icon={<FlaskConical />}
            title="No runs yet"
            description="Configure a job spec, check it against your hardware and start training."
            action={
              <Link to="/new" className={buttonClass("primary")}>
                <Plus />
                Configure your first run
              </Link>
            }
          />
        </Card>
      )}
      {shown.length > 0 && (
        <RunsTable
          runs={shown}
          now={now}
          showProject={projects.length > 0}
          selected={selected}
          onSelect={(id, checked) =>
            setSelected((current) => {
              const next = new Set(current);
              if (checked) next.add(id);
              else next.delete(id);
              return next;
            })
          }
        />
      )}
    </div>
  );
}
