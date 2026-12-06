import { Link } from "@tanstack/react-router";
import { FlaskConical, Plus } from "lucide-react";
import { buttonClass } from "@/components/ui/button-styles";
import { Callout } from "@/components/ui/callout";
import { Card } from "@/components/ui/card";
import { EmptyState, PageHeader, Spinner } from "@/components/ui/misc";
import { Progress } from "@/components/ui/progress";
import { errorMessage } from "@/lib/api/errors";
import { useRuns } from "@/lib/api/hooks";
import { isTerminal } from "@/lib/api/types";
import { duration, elapsed, relative, timestamp } from "@/lib/format";
import { useNow } from "@/lib/use-now";
import { progressTone, StatusBadge } from "./status";

export function RunsPage() {
  const runs = useRuns();
  const active = runs.data?.filter((run) => !isTerminal(run.status)).length ?? 0;
  const now = useNow(active > 0);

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
          <Link to="/new" className={buttonClass("primary")}>
            <Plus />
            New run
          </Link>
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
      {runs.data && runs.data.length > 0 && (
        <Card className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="text-xs text-muted">
              <tr className="border-b border-line">
                <th className="px-4 py-2.5 font-medium">Run</th>
                <th className="px-4 py-2.5 font-medium">Status</th>
                <th className="w-56 px-4 py-2.5 font-medium">Progress</th>
                <th className="px-4 py-2.5 font-medium">Target</th>
                <th className="px-4 py-2.5 font-medium">Created</th>
                <th className="px-4 py-2.5 text-right font-medium">Duration</th>
              </tr>
            </thead>
            <tbody>
              {runs.data.map((run) => {
                const progress = run.max_steps ? (run.step ?? 0) / run.max_steps : null;
                return (
                  <tr
                    key={run.id}
                    className="border-b border-line last:border-0 hover:bg-raised/50"
                  >
                    <td className="px-4 py-3">
                      <Link
                        to="/runs/$runId"
                        params={{ runId: run.id }}
                        className="font-medium text-fg hover:text-accent"
                      >
                        {run.name}
                      </Link>
                      <div className="font-mono text-[11px] text-faint">{run.id}</div>
                    </td>
                    <td className="px-4 py-3">
                      <StatusBadge status={run.status} />
                    </td>
                    <td className="px-4 py-3">
                      <div className="flex items-center gap-2">
                        <Progress
                          value={progress ?? (isTerminal(run.status) ? 1 : null)}
                          tone={progressTone(run.status)}
                          label={`${run.name} progress`}
                        />
                        <span className="tabular w-16 shrink-0 text-right text-xs text-muted">
                          {run.max_steps ? `${run.step ?? 0}/${run.max_steps}` : "—"}
                        </span>
                      </div>
                    </td>
                    <td className="px-4 py-3 text-muted">{run.target}</td>
                    <td className="px-4 py-3 text-muted" title={timestamp(run.created_at)}>
                      {relative(run.created_at, now)}
                    </td>
                    <td className="tabular px-4 py-3 text-right text-muted">
                      {duration(elapsed(run.started_at, run.finished_at, now))}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </Card>
      )}
    </div>
  );
}
