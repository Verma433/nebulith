import { Link } from "@tanstack/react-router";
import { GitCompareArrows } from "lucide-react";
import { useMemo, useState } from "react";
import { buttonClass } from "@/components/ui/button-styles";
import { Callout } from "@/components/ui/callout";
import { Card, CardBody, CardHeader } from "@/components/ui/card";
import { Select } from "@/components/ui/input";
import { EmptyState, PageHeader, Spinner } from "@/components/ui/misc";
import { MetricChart } from "@/features/runs/metric-chart";
import { StatusBadge } from "@/features/runs/status";
import { errorMessage } from "@/lib/api/errors";
import { useComparedRuns } from "@/lib/api/hooks";
import { metric as formatMetric } from "@/lib/format";
import { fromYaml } from "@/lib/spec/yaml";
import {
  alignedAcross,
  COMPARE_COLORS,
  type ComparedRun,
  comparableMetrics,
  lowerIsBetter,
  metricSeries,
  specDifferences,
  summarize,
} from "./compare";

export function ComparePage({ ids }: { ids: string[] }) {
  const compared = useComparedRuns(ids);
  const runs: ComparedRun[] = useMemo(
    () =>
      compared.data.map(({ run, events }) => {
        const parsed = fromYaml(run.spec);
        return { id: run.id, name: run.name, events, spec: parsed.ok ? parsed.spec : {} };
      }),
    [compared.data],
  );

  if (ids.length < 2) {
    return (
      <Card>
        <EmptyState
          icon={<GitCompareArrows />}
          title="Choose runs to compare"
          description="Select two to eight runs in the runs list, then choose Compare."
          action={
            <Link to="/runs" className={buttonClass("primary")}>
              Go to runs
            </Link>
          }
        />
      </Card>
    );
  }

  return (
    <div>
      <PageHeader
        title="Compare runs"
        description={`${ids.length} runs · metrics from their stored events`}
      />
      {compared.error && (
        <Callout tone="bad" title="A run could not be loaded" className="mb-4">
          {errorMessage(compared.error)}
        </Callout>
      )}
      {compared.pending && <Spinner label="Loading runs" />}
      {!compared.pending && runs.length > 0 && (
        <Comparison runs={runs} statuses={compared.data.map(({ run }) => run.status)} />
      )}
    </div>
  );
}

function Comparison({
  runs,
  statuses,
}: {
  runs: ComparedRun[];
  statuses: Parameters<typeof StatusBadge>[0]["status"][];
}) {
  const series = useMemo(() => metricSeries(runs), [runs]);
  const metrics = useMemo(() => comparableMetrics(series), [series]);
  const [chosen, setChosen] = useState<string | null>(null);
  const metric = chosen && metrics.includes(chosen) ? chosen : (metrics[0] ?? null);
  const differences = useMemo(() => specDifferences(runs.map((run) => run.spec)), [runs]);

  return (
    <div className="space-y-4">
      {metric ? (
        <>
          <div className="flex items-center justify-end gap-2">
            <label htmlFor="compare-metric" className="text-xs text-muted">
              Metric
            </label>
            <Select
              id="compare-metric"
              className="w-56"
              value={metric}
              onChange={(event) => setChosen(event.target.value)}
            >
              {metrics.map((key) => (
                <option key={key} value={key}>
                  {key}
                </option>
              ))}
            </Select>
          </div>
          <MetricChart
            title={metric}
            data={alignedAcross(series, metric)}
            series={runs.map((run, index) => ({
              key: run.id,
              label: run.name,
              color: COMPARE_COLORS[index % COMPARE_COLORS.length] as string,
            }))}
            format={formatMetric}
          />
        </>
      ) : (
        <Callout tone="info" title="No metrics to chart yet">
          None of these runs has logged a metric twice.
        </Callout>
      )}

      <Card className="overflow-x-auto">
        <table className="w-full text-left text-sm">
          <thead className="text-xs text-muted">
            <tr className="border-b border-line">
              <th className="px-4 py-2.5 font-medium">Run</th>
              <th className="px-4 py-2.5 font-medium">Status</th>
              <th className="px-4 py-2.5 text-right font-medium">Final {metric ?? ""}</th>
              <th className="px-4 py-2.5 text-right font-medium">
                Best {metric ? (lowerIsBetter(metric) ? "(lowest)" : "(highest)") : ""}
              </th>
            </tr>
          </thead>
          <tbody>
            {runs.map((run, index) => {
              const summary = metric ? summarize(series[index] ?? new Map(), metric) : null;
              return (
                <tr key={run.id} className="border-b border-line last:border-0">
                  <td className="px-4 py-3">
                    <span className="inline-flex items-center gap-2">
                      <span
                        className="size-2 rounded-full"
                        style={{ background: `var(${COMPARE_COLORS[index]})` }}
                      />
                      <Link
                        to="/runs/$runId"
                        params={{ runId: run.id }}
                        className="font-medium hover:text-accent"
                      >
                        {run.name}
                      </Link>
                    </span>
                    <div className="font-mono text-[11px] text-faint">{run.id}</div>
                  </td>
                  <td className="px-4 py-3">
                    {statuses[index] && <StatusBadge status={statuses[index]} />}
                  </td>
                  <td className="tabular px-4 py-3 text-right">
                    {summary?.final == null ? "—" : formatMetric(summary.final)}
                  </td>
                  <td className="tabular px-4 py-3 text-right">
                    {summary?.best == null ? (
                      "—"
                    ) : (
                      <>
                        {formatMetric(summary.best)}
                        <span className="ml-1 text-xs text-muted">step {summary.bestStep}</span>
                      </>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </Card>

      <Card>
        <CardHeader
          title="Spec differences"
          description={
            differences.length
              ? `${differences.length} ${differences.length === 1 ? "setting differs" : "settings differ"}`
              : "The specs are identical."
          }
        />
        {differences.length > 0 && (
          <CardBody className="overflow-x-auto p-0">
            <table className="w-full text-left text-xs">
              <thead className="text-muted">
                <tr className="border-b border-line">
                  <th className="px-4 py-2 font-medium">Setting</th>
                  {runs.map((run) => (
                    <th key={run.id} className="px-4 py-2 font-medium">
                      {run.name}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {differences.map((row) => (
                  <tr key={row.path} className="border-b border-line last:border-0">
                    <td className="px-4 py-2 font-mono text-muted">{row.path}</td>
                    {row.values.map((value, index) => (
                      <td
                        // biome-ignore lint/suspicious/noArrayIndexKey: one cell per compared run, in run order
                        key={index}
                        className="max-w-64 truncate px-4 py-2 font-mono"
                        title={value}
                      >
                        {value}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </CardBody>
        )}
      </Card>
    </div>
  );
}
