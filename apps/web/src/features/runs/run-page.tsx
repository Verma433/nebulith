import { useQueryClient } from "@tanstack/react-query";
import { Link, useNavigate } from "@tanstack/react-router";
import { ChevronRight, Copy, FileDown, Repeat, Square } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Callout } from "@/components/ui/callout";
import { Card, CardBody, CardHeader } from "@/components/ui/card";
import { CopyButton, EmptyState, PageHeader, Spinner, Stat } from "@/components/ui/misc";
import { Progress } from "@/components/ui/progress";
import { Tabs } from "@/components/ui/tabs";
import { useDraft } from "@/features/new-run/draft";
import { errorMessage } from "@/lib/api/errors";
import { keys, useCancelRun, useRun } from "@/lib/api/hooks";
import { isTerminal, type Run, type RunEvent } from "@/lib/api/types";
import { download } from "@/lib/download";
import { bytes, count, duration, elapsed, metric, relative, timestamp } from "@/lib/format";
import { fromYaml } from "@/lib/spec/yaml";
import { useNow } from "@/lib/use-now";
import { EventsTable } from "./events-table";
import { LogViewer } from "./log-viewer";
import { MetricChart } from "./metric-chart";
import {
  aligned,
  chartsFor,
  collectMetrics,
  finalMetrics,
  latest,
  SERIES_COLORS,
  type Series,
} from "./metrics";
import { progressTone, StatusBadge } from "./status";
import { useRunStream } from "./use-run-stream";

type Tab = "overview" | "logs" | "events" | "spec";

export function RunPage({ runId }: { runId: string }) {
  const detail = useRun(runId);
  const stream = useRunStream(runId);
  const queries = useQueryClient();
  const navigate = useNavigate();
  const replaceDraft = useDraft((state) => state.replace);
  const cancel = useCancelRun(runId);
  const [tab, setTab] = useState<Tab>("overview");

  const run: Run | undefined = stream.run ?? detail.data;
  const live = run != null && !isTerminal(run.status);
  const now = useNow(live);
  const series = useMemo(() => collectMetrics(stream.events), [stream.events]);

  useEffect(() => {
    if (stream.state !== "ended" || !stream.run) return;
    queries.setQueryData(
      keys.run(runId),
      (current: object | undefined) => current && { ...current, ...stream.run },
    );
    void queries.invalidateQueries({ queryKey: keys.runs, exact: true });
  }, [stream.state, stream.run, runId, queries]);

  if (detail.isPending) return <Spinner className="m-8" label="Loading run" />;
  if (detail.isError || !run) {
    return (
      <Callout tone="bad" title="Could not load this run">
        {errorMessage(detail.error)}
      </Callout>
    );
  }

  const spec = detail.data.spec;

  function rerun() {
    const parsed = fromYaml(spec);
    if (!parsed.ok) return;
    replaceDraft(parsed.spec);
    void navigate({ to: "/new" });
  }

  return (
    <div>
      <nav aria-label="Breadcrumb" className="mb-3 flex items-center gap-1 text-xs text-muted">
        <Link to="/runs" className="hover:text-fg">
          Runs
        </Link>
        <ChevronRight className="size-3" aria-hidden />
        <span className="truncate text-fg">{run.name}</span>
      </nav>
      <PageHeader
        title={
          <span className="flex flex-wrap items-center gap-3">
            {run.name}
            <StatusBadge status={run.status} />
            {stream.state === "reconnecting" && <Badge tone="warn">Reconnecting…</Badge>}
          </span>
        }
        description={
          <span className="flex flex-wrap items-center gap-x-2">
            <code className="font-mono text-xs">{run.id}</code>
            <span aria-hidden>·</span>
            <span>on {run.target}</span>
            <span aria-hidden>·</span>
            <span title={timestamp(run.created_at)}>created {relative(run.created_at, now)}</span>
          </span>
        }
        actions={
          <>
            {live && (
              <Button variant="danger" onClick={() => cancel.mutate()} disabled={cancel.isPending}>
                <Square />
                Cancel
              </Button>
            )}
            <Button onClick={rerun}>
              <Repeat />
              Edit and re-run
            </Button>
          </>
        }
      />

      {cancel.isError && (
        <Callout tone="bad" title="Cancel failed" className="mb-4">
          {errorMessage(cancel.error)}
        </Callout>
      )}
      {stream.state === "rejected" && (
        <Callout tone="warn" title="Live updates are unavailable" className="mb-4">
          The server refused the event stream. Reconnect from Settings if the token changed.
        </Callout>
      )}
      <Failure run={run} events={stream.events} />
      <Summary run={run} series={series} events={stream.events} now={now} />

      <Tabs
        label="Run views"
        className="mt-6 mb-4"
        value={tab}
        onChange={setTab}
        items={[
          { value: "overview", label: "Overview" },
          { value: "logs", label: "Logs" },
          {
            value: "events",
            label: (
              <>
                Events <span className="tabular text-xs text-faint">{stream.events.length}</span>
              </>
            ),
          },
          { value: "spec", label: "Spec" },
        ]}
      />
      {tab === "overview" && <Overview run={run} series={series} events={stream.events} />}
      {tab === "logs" && <LogViewer runId={run.id} live={live} />}
      {tab === "events" && <EventsTable events={stream.events} />}
      {tab === "spec" && <SpecView name={run.name} spec={spec} />}
    </div>
  );
}

function Failure({ run, events }: { run: Run; events: readonly RunEvent[] }) {
  const diagnoses = events.filter((event) => event.type === "diagnosis");
  if (run.status !== "failed" && diagnoses.length === 0) return null;
  return (
    <div className="mb-4 space-y-2">
      {run.status === "failed" && (
        <Callout tone="bad" title="The run failed">
          {run.error ?? "The runner stopped without a reason."}
        </Callout>
      )}
      {diagnoses.map((event) => {
        const data = event.data as { code?: string; message?: string; suggestion?: string };
        return (
          <Callout key={event.seq} tone="warn" title={data.message ?? data.code ?? "Diagnosis"}>
            {data.suggestion}
          </Callout>
        );
      })}
    </div>
  );
}

function Summary({
  run,
  series,
  events,
  now,
}: {
  run: Run;
  series: Map<string, Series>;
  events: readonly RunEvent[];
  now: number;
}) {
  const train = events.find((event) => event.type === "train.started")?.data as
    | { total_parameters?: number; trainable_parameters?: number }
    | undefined;
  const step = run.step ?? 0;
  const progress = run.max_steps ? step / run.max_steps : null;
  const seconds = elapsed(run.started_at, run.finished_at, now);
  const eta = !isTerminal(run.status) ? remaining(events, run.max_steps) : null;
  const loss = latest(series, "loss");
  const evalLoss = latest(series, "eval_loss");

  return (
    <Card>
      <CardBody className="space-y-4">
        <div className="flex items-center gap-3">
          <Progress
            value={
              run.status === "running" ? progress : isTerminal(run.status) ? (progress ?? 1) : null
            }
            tone={progressTone(run.status)}
            label="Training progress"
          />
          <span className="tabular shrink-0 text-xs text-muted">
            step {step.toLocaleString()} / {run.max_steps?.toLocaleString() ?? "—"}
          </span>
        </div>
        <dl className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-6">
          <Stat
            label="Loss"
            value={metric(loss)}
            hint={evalLoss != null ? `eval ${metric(evalLoss)}` : undefined}
          />
          <Stat label="Learning rate" value={metric(latest(series, "learning_rate"))} />
          <Stat label="Tokens / s" value={metric(latest(series, "tokens_per_second"))} />
          <Stat
            label="Elapsed"
            value={duration(seconds)}
            hint={eta != null ? `~${duration(eta)} left` : undefined}
          />
          <Stat
            label="Trainable"
            value={count(train?.trainable_parameters)}
            hint={train?.total_parameters ? `of ${count(train.total_parameters)}` : undefined}
          />
          <Stat
            label="GPU memory"
            value={bytes(latest(series, "gpu_memory_reserved_peak"))}
            hint="peak reserved"
          />
        </dl>
      </CardBody>
    </Card>
  );
}

function remaining(events: readonly RunEvent[], maxSteps: number | null): number | null {
  if (!maxSteps) return null;
  const metrics = events.filter((event) => event.type === "metric" && event.step != null);
  const first = metrics[0];
  const last = metrics.at(-1);
  if (!first || !last || last === first || last.step == null || first.step == null) return null;
  const seconds = (Date.parse(last.ts) - Date.parse(first.ts)) / 1000;
  const steps = last.step - first.step;
  if (seconds <= 0 || steps <= 0) return null;
  return ((maxSteps - last.step) * seconds) / steps;
}

function Overview({
  run,
  series,
  events,
}: {
  run: Run;
  series: Map<string, Series>;
  events: readonly RunEvent[];
}) {
  const charts = chartsFor(series);
  const finals = finalMetrics(series);
  const environment = events.find((event) => event.type === "run.started")?.data as
    | Record<string, unknown>
    | undefined;
  const checkpoints = events.filter((event) => event.type === "checkpoint.saved");
  const artifacts = events.filter((event) => event.type === "artifact.created");

  return (
    <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_320px]">
      <div className="grid content-start gap-4 lg:grid-cols-2">
        {charts.length === 0 ? (
          <Card className="lg:col-span-2">
            <EmptyState
              title="No metrics yet"
              description="Charts appear once the runner logs its first steps."
            />
          </Card>
        ) : (
          charts.map((chart) => (
            <MetricChart
              key={chart.id}
              title={chart.title}
              format={chart.format}
              axis={chart.axis}
              data={aligned(series, chart.keys)}
              series={chart.keys.map((key, index) => ({
                key,
                color: SERIES_COLORS[index % SERIES_COLORS.length] as string,
              }))}
            />
          ))
        )}
      </div>
      <div className="space-y-4">
        <Card>
          <CardHeader title="Details" />
          <CardBody>
            <dl className="space-y-2 text-xs">
              <Detail label="Target" value={run.target} />
              <Detail label="Started" value={timestamp(run.started_at)} />
              <Detail label="Finished" value={timestamp(run.finished_at)} />
              {environment &&
                ["device", "host", "torch", "transformers", "trl", "cuda", "python"].map((key) =>
                  environment[key] != null ? (
                    <Detail key={key} label={key} value={String(environment[key])} />
                  ) : null,
                )}
              {run.directory && <Detail label="Directory" value={run.directory} mono copy />}
            </dl>
          </CardBody>
        </Card>
        {finals.length > 0 && (
          <Card>
            <CardHeader title="Final metrics" />
            <CardBody>
              <dl className="space-y-1.5 text-xs">
                {finals.map(([key, value]) => (
                  <Detail key={key} label={key} value={metric(value)} mono />
                ))}
              </dl>
            </CardBody>
          </Card>
        )}
        <PathList title="Checkpoints" empty="No checkpoints saved yet." events={checkpoints} />
        <PathList
          title="Artifacts"
          empty="Exports appear when training finishes."
          events={artifacts}
        />
      </div>
    </div>
  );
}

function PathList({ title, empty, events }: { title: string; empty: string; events: RunEvent[] }) {
  return (
    <Card>
      <CardHeader
        title={title}
        description={events.length ? `${events.length} total` : undefined}
      />
      <CardBody>
        {events.length === 0 ? (
          <p className="text-xs text-muted">{empty}</p>
        ) : (
          <ul className="space-y-2">
            {events
              .slice(-8)
              .reverse()
              .map((event) => {
                const data = event.data as { path?: string; kind?: string; bytes?: number };
                return (
                  <li key={event.seq} className="text-xs">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-medium">
                        {data.kind ?? `step ${event.step ?? "—"}`}
                      </span>
                      {data.bytes != null && (
                        <span className="tabular text-faint">{bytes(data.bytes)}</span>
                      )}
                    </div>
                    <p className="truncate font-mono text-[11px] text-muted" title={data.path}>
                      {data.path}
                    </p>
                  </li>
                );
              })}
          </ul>
        )}
      </CardBody>
    </Card>
  );
}

function Detail({
  label,
  value,
  mono,
  copy,
}: {
  label: string;
  value: string;
  mono?: boolean;
  copy?: boolean;
}) {
  return (
    <div className="flex items-start justify-between gap-3">
      <dt className="shrink-0 text-muted">{label}</dt>
      <dd className={`min-w-0 text-right break-all ${mono ? "font-mono text-[11px]" : ""}`}>
        {value}
        {copy && (
          <button
            type="button"
            aria-label={`Copy ${label}`}
            className="ml-1 align-middle text-faint hover:text-fg"
            onClick={() => void navigator.clipboard.writeText(value)}
          >
            <Copy className="inline size-3" />
          </button>
        )}
      </dd>
    </div>
  );
}

function SpecView({ name, spec }: { name: string; spec: string }) {
  return (
    <Card>
      <CardHeader
        title="Job spec"
        description="The spec as the control plane accepted it."
        actions={
          <>
            <CopyButton text={spec} />
            <Button
              size="sm"
              variant="ghost"
              onClick={() => download(`${name}.yaml`, spec, "application/yaml")}
            >
              <FileDown />
              Download
            </Button>
          </>
        }
      />
      <CardBody>
        <pre className="max-h-[60vh] overflow-auto rounded-md bg-canvas/60 p-3 font-mono text-xs leading-5">
          {spec}
        </pre>
      </CardBody>
    </Card>
  );
}
