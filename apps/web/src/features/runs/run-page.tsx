import { useQueryClient } from "@tanstack/react-query";
import { Link, useNavigate } from "@tanstack/react-router";
import {
  ChevronRight,
  Copy,
  FileDown,
  MessagesSquare,
  Pause,
  Play,
  Repeat,
  RotateCcw,
  Square,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { buttonClass } from "@/components/ui/button-styles";
import { Callout } from "@/components/ui/callout";
import { Card, CardBody, CardHeader } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { CopyButton, EmptyState, PageHeader, Spinner, Stat } from "@/components/ui/misc";
import { Progress } from "@/components/ui/progress";
import { Tabs } from "@/components/ui/tabs";
import { useDraft } from "@/features/new-run/draft";
import { hours } from "@/features/quotas/quota";
import { useAccess } from "@/features/session/use-access";
import { errorMessage } from "@/lib/api/errors";
import {
  keys,
  useCancelRun,
  usePauseRun,
  usePrioritizeRun,
  useRestartRun,
  useResumeRun,
  useRun,
  useRuns,
} from "@/lib/api/hooks";
import {
  type Checkpoint,
  isTerminal,
  type Run,
  type RunDetail,
  type RunEvent,
} from "@/lib/api/types";
import { download } from "@/lib/download";
import { bytes, count, duration, elapsed, metric, relative, timestamp } from "@/lib/format";
import { fromYaml } from "@/lib/spec/yaml";
import { useNow } from "@/lib/use-now";
import { CheckpointList, ResumeDialog } from "./checkpoints";
import { remaining } from "./eta";
import { EventsTable } from "./events-table";
import { LinkedRuns, ParentLink } from "./lineage";
import { LogViewer } from "./log-viewer";
import { MetricChart } from "./metric-chart";
import {
  aligned,
  chartsFor,
  collectMetrics,
  collectSystem,
  finalMetrics,
  latest,
  SERIES_COLORS,
  type Series,
} from "./metrics";
import { runPackages } from "./packages";
import { ProvenancePanel } from "./provenance";
import { queuePosition, validPriority } from "./queue";
import { restartSummary } from "./restarts";
import { progressTone, StatusBadge } from "./status";
import { StorageCard } from "./storage-card";
import { SystemChartGrid, SystemPanel } from "./system";
import { useRunStream } from "./use-run-stream";

type Tab = "overview" | "logs" | "events" | "spec" | "provenance";

export function RunPage({ runId }: { runId: string }) {
  const detail = useRun(runId);
  const stream = useRunStream(runId);
  const queries = useQueryClient();
  const navigate = useNavigate();
  const replaceDraft = useDraft((state) => state.replace);
  const cancel = useCancelRun(runId);
  const pause = usePauseRun(runId);
  const resume = useResumeRun(runId);
  const restart = useRestartRun(runId);
  const access = useAccess();
  const [tab, setTab] = useState<Tab>("overview");

  const run: Run | undefined = stream.run ?? detail.data;
  const status = run?.status;
  const live = status != null && !isTerminal(status) && status !== "paused";
  const now = useNow(live);
  const series = useMemo(() => collectMetrics(stream.events), [stream.events]);
  const logged = useMemo(
    () => stream.events.filter((event) => event.type !== "system"),
    [stream.events],
  );
  const resetPause = pause.reset;

  useEffect(() => {
    if (status !== "running") resetPause();
  }, [status, resetPause]);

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
  const control = access.canChange(run.project, run.owner);
  const contribute = access.canContribute(run.project);
  const pausing = pause.isPending || (pause.isSuccess && run.status === "running");
  const actionError = [cancel, pause, resume, restart].find((action) => action.isError)?.error;

  function rerun() {
    const parsed = fromYaml(spec);
    if (!parsed.ok || !run) return;
    replaceDraft(parsed.spec, { id: run.id, relation: "rerun", checkpoint: null }, run.target);
    void navigate({ to: "/new" });
  }

  function startAgain() {
    restart.mutate(undefined, {
      onSuccess: (created) => void navigate({ to: "/runs/$runId", params: { runId: created.id } }),
    });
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
            {run.project && (
              <>
                <span aria-hidden>·</span>
                <span>
                  in{" "}
                  <Link
                    to="/projects/$name"
                    params={{ name: run.project }}
                    className="text-accent hover:underline"
                  >
                    {run.project}
                  </Link>
                </span>
              </>
            )}
            {run.owner && (
              <>
                <span aria-hidden>·</span>
                <span>by {run.owner}</span>
              </>
            )}
            <span aria-hidden>·</span>
            <span title={timestamp(run.created_at)}>created {relative(run.created_at, now)}</span>
            {run.parent && (
              <>
                <span aria-hidden>·</span>
                <ParentLink parent={run.parent} />
              </>
            )}
          </span>
        }
        actions={
          <>
            {control && run.status === "running" && (
              <Button onClick={() => pause.mutate()} disabled={pausing}>
                <Pause />
                {pausing ? "Pausing…" : "Pause"}
              </Button>
            )}
            {control && run.status === "paused" && (
              <Button variant="primary" onClick={() => resume.mutate()} disabled={resume.isPending}>
                <Play />
                Resume
              </Button>
            )}
            {control && !isTerminal(run.status) && (
              <Button variant="danger" onClick={() => cancel.mutate()} disabled={cancel.isPending}>
                <Square />
                Cancel
              </Button>
            )}
            {contribute && isTerminal(run.status) && (
              <Button onClick={startAgain} disabled={restart.isPending}>
                <RotateCcw />
                Restart
              </Button>
            )}
            {contribute && (
              <Link
                to="/runs/$runId/playground"
                params={{ runId: run.id }}
                className={buttonClass()}
              >
                <MessagesSquare />
                Playground
              </Link>
            )}
            {contribute && (
              <Button onClick={rerun}>
                <Repeat />
                Edit and re-run
              </Button>
            )}
          </>
        }
      />

      {actionError && (
        <Callout tone="bad" title="The action failed" className="mb-4">
          {errorMessage(actionError)}
        </Callout>
      )}
      {pausing && (
        <Callout tone="info" title="Pausing" className="mb-4">
          The runner saves a checkpoint at the end of the current step, then stops.
        </Callout>
      )}
      <Waiting run={run} editable={control} />
      <Paused run={run} events={stream.events} />
      <Restarts run={run} events={stream.events} />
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
                Events <span className="tabular text-xs text-faint">{logged.length}</span>
              </>
            ),
          },
          { value: "spec", label: "Spec" },
          { value: "provenance", label: "Reproducibility" },
        ]}
      />
      {tab === "overview" && (
        <Overview
          run={run}
          detail={detail.data}
          series={series}
          events={stream.events}
          now={now}
          editable={control}
        />
      )}
      {tab === "logs" && <LogViewer runId={run.id} live={live} />}
      {tab === "events" && <EventsTable events={logged} />}
      {tab === "spec" && <SpecView name={run.name} spec={spec} />}
      {tab === "provenance" && <ProvenancePanel run={run} events={stream.events} />}
    </div>
  );
}

function Waiting({ run, editable }: { run: Run; editable: boolean }) {
  const runs = useRuns();
  const prioritize = usePrioritizeRun(run.id);
  const [text, setText] = useState(String(run.priority ?? 0));
  if (!run.waiting) return null;
  const position = queuePosition(run, runs.data ?? [run]);
  const priority = validPriority(text);
  const held = run.hold_reason;
  return (
    <Callout
      tone={held ? "warn" : "info"}
      title={held ? "Held back by a quota" : `Waiting for a free slot on ${run.target}`}
      className="mb-4"
    >
      {held ? (
        <p>
          {held.charAt(0).toUpperCase() + held.slice(1)}. It starts once the quota allows it and the
          target has a free slot.
        </p>
      ) : (
        <p>
          {position === 1 ? "Next in the queue." : `Position ${position} in the queue.`} It starts
          when a run on this target finishes, pauses or is cancelled.
        </p>
      )}
      {editable && (
        <form
          className="mt-2 flex items-center gap-2"
          onSubmit={(event) => {
            event.preventDefault();
            if (priority !== null) prioritize.mutate(priority);
          }}
        >
          <label htmlFor="queue-priority" className="text-xs text-muted">
            Priority
          </label>
          <Input
            id="queue-priority"
            inputMode="numeric"
            className="h-7 w-20 text-right"
            aria-invalid={priority === null}
            value={text}
            onChange={(event) => setText(event.target.value)}
          />
          <Button
            size="sm"
            type="submit"
            disabled={priority === null || priority === run.priority || prioritize.isPending}
          >
            Set
          </Button>
          {prioritize.error && (
            <span className="text-xs text-bad">{errorMessage(prioritize.error)}</span>
          )}
        </form>
      )}
    </Callout>
  );
}

function Paused({ run, events }: { run: Run; events: readonly RunEvent[] }) {
  if (run.status !== "paused") return null;
  const paused = events.findLast((event) => event.type === "run.paused");
  const checkpoint = (paused?.data as { checkpoint?: string } | undefined)?.checkpoint;
  return (
    <Callout
      tone="info"
      title={`Paused at step ${paused?.step?.toLocaleString() ?? "—"}`}
      className="mb-4"
    >
      The run released its GPU. Resume continues from the checkpoint saved when it paused
      {checkpoint && (
        <>
          : <span className="font-mono text-xs break-all">{checkpoint}</span>
        </>
      )}
      .
    </Callout>
  );
}

function Restarts({ run, events }: { run: Run; events: readonly RunEvent[] }) {
  const { count, reason, checkpoint } = restartSummary(events);
  if (count === 0) return null;
  const waiting = run.status === "queued";
  return (
    <Callout
      tone={waiting ? "warn" : "info"}
      title={
        waiting
          ? `Restarting automatically (attempt ${count})`
          : `Restarted automatically ${count === 1 ? "once" : `${count} times`}`
      }
      className="mb-4"
    >
      {reason && <>Last reason: {reason}. </>}
      {checkpoint ? (
        <>
          Training continues from <span className="font-mono text-xs break-all">{checkpoint}</span>.
        </>
      ) : (
        "Training continues from the latest checkpoint, or from the start if none was saved."
      )}
    </Callout>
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
  const eta = run.status === "running" ? remaining(events, run.max_steps) : null;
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

function Overview({
  run,
  detail,
  series,
  events,
  now,
  editable,
}: {
  run: Run;
  detail: RunDetail;
  editable: boolean;
  series: Map<string, Series>;
  events: readonly RunEvent[];
  now: number;
}) {
  const charts = chartsFor(series);
  const finals = finalMetrics(series);
  const system = useMemo(() => collectSystem(events), [events]);
  const [resuming, setResuming] = useState<Checkpoint | null>(null);
  const environment = events.find((event) => event.type === "run.started")?.data as
    | Record<string, unknown>
    | undefined;
  const lastSample = events.findLast((event) => event.type === "system");
  const revision =
    events.filter((event) => event.type === "checkpoint.saved" || event.type === "artifact.created")
      .length + (isTerminal(run.status) || run.status === "paused" ? 1 : 0);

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
        <SystemChartGrid system={system} />
      </div>
      <div className="space-y-4">
        <Card>
          <CardHeader title="Details" />
          <CardBody>
            <dl className="space-y-2 text-xs">
              <Detail label="Target" value={run.target} />
              <Detail label="Started" value={timestamp(run.started_at)} />
              <Detail label="Finished" value={timestamp(run.finished_at)} />
              {run.gpu_hours > 0 && <Detail label="GPU hours" value={hours(run.gpu_hours)} />}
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
        {system.latest && lastSample && (
          <SystemPanel
            sample={system.latest}
            live={run.status === "running"}
            sampledAt={relative(lastSample.ts, now)}
          />
        )}
        <CheckpointList run={detail} revision={revision} onResume={setResuming} />
        <StorageCard run={run} editable={editable} />
        <Packages events={events} />
        <LinkedRuns run={run} />
      </div>
      <ResumeDialog
        run={{ ...detail, ...run }}
        checkpoint={resuming}
        onClose={() => setResuming(null)}
      />
    </div>
  );
}

function Packages({ events }: { events: readonly RunEvent[] }) {
  const packages = runPackages(events);
  if (packages.length === 0) return null;
  return (
    <Card>
      <CardHeader title="Packages" description="Built after training, on the target." />
      <CardBody>
        <ul className="space-y-2 text-xs">
          {packages.map((item) => (
            <li key={item.kind}>
              <div className="flex items-baseline justify-between gap-2">
                <span className="font-medium">{item.label}</span>
                {item.bytes != null && (
                  <span className="tabular text-muted">{bytes(item.bytes)}</span>
                )}
              </div>
              {item.link ? (
                <a
                  href={item.path}
                  target="_blank"
                  rel="noreferrer"
                  className="font-mono text-[11px] break-all text-accent hover:underline"
                >
                  {item.path}
                </a>
              ) : (
                <div className="flex items-start gap-1 font-mono text-[11px] break-all text-muted">
                  {item.path}
                  <CopyButton text={item.path} label={`Copy ${item.label} path`} />
                </div>
              )}
            </li>
          ))}
        </ul>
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
