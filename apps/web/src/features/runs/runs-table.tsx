import { Link } from "@tanstack/react-router";
import { Card } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { MAX_COMPARED } from "@/features/compare/compare";
import { isTerminal, type Run } from "@/lib/api/types";
import { duration, elapsed, relative, timestamp } from "@/lib/format";
import { progressTone, StatusBadge } from "./status";

export function RunsTable({
  runs,
  now,
  showProject = true,
  selected,
  onSelect,
}: {
  runs: readonly Run[];
  now: number;
  showProject?: boolean;
  selected?: ReadonlySet<string>;
  onSelect?: (id: string, checked: boolean) => void;
}) {
  return (
    <Card className="overflow-x-auto">
      <table className="w-full text-left text-sm">
        <thead className="text-xs text-muted">
          <tr className="border-b border-line">
            {onSelect && (
              <th className="w-10 py-2.5 pl-4">
                <span className="sr-only">Select for comparison</span>
              </th>
            )}
            <th className="px-4 py-2.5 font-medium">Run</th>
            <th className="px-4 py-2.5 font-medium">Status</th>
            <th className="w-56 px-4 py-2.5 font-medium">Progress</th>
            {showProject && <th className="px-4 py-2.5 font-medium">Project</th>}
            <th className="px-4 py-2.5 font-medium">Target</th>
            <th className="px-4 py-2.5 font-medium">Created</th>
            <th className="px-4 py-2.5 text-right font-medium">Duration</th>
          </tr>
        </thead>
        <tbody>
          {runs.map((run) => {
            const progress = run.max_steps ? (run.step ?? 0) / run.max_steps : null;
            return (
              <tr key={run.id} className="border-b border-line last:border-0 hover:bg-raised/50">
                {onSelect && (
                  <td className="py-3 pl-4">
                    <input
                      type="checkbox"
                      className="accent-[var(--accent)]"
                      aria-label={`Compare ${run.name}`}
                      checked={selected?.has(run.id) ?? false}
                      disabled={!selected?.has(run.id) && (selected?.size ?? 0) >= MAX_COMPARED}
                      onChange={(event) => onSelect(run.id, event.target.checked)}
                    />
                  </td>
                )}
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
                  {run.waiting && (
                    <div className="mt-1 text-[11px] text-faint">
                      {run.hold_reason ? "held by a quota" : "waiting for a slot"}
                      {run.priority ? ` · priority ${run.priority}` : ""}
                    </div>
                  )}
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
                {showProject && (
                  <td className="px-4 py-3 text-muted">
                    {run.project ? (
                      <Link
                        to="/projects/$name"
                        params={{ name: run.project }}
                        className="hover:text-accent"
                      >
                        {run.project}
                      </Link>
                    ) : (
                      "—"
                    )}
                  </td>
                )}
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
  );
}
