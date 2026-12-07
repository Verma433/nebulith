import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Gauge,
  Info,
  Loader2,
  Play,
  Wand2,
  XCircle,
} from "lucide-react";
import { useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Callout } from "@/components/ui/callout";
import { Card, CardBody, CardHeader } from "@/components/ui/card";
import { Input, Select } from "@/components/ui/input";
import { validPriority } from "@/features/runs/queue";
import type { Estimate, Hardware, Issue, Spec, Target, Throughput } from "@/lib/api/types";
import { cn } from "@/lib/cn";
import { bytes, count, duration } from "@/lib/format";

export function TargetCard({
  targets,
  value,
  onChange,
}: {
  targets: Target[] | undefined;
  value: string;
  onChange: (name: string) => void;
}) {
  const selected = targets?.find((target) => target.name === value);
  return (
    <Card>
      <CardHeader
        title="Compute target"
        description="Where the run executes. Paths in the spec refer to this machine."
      />
      <CardBody className="space-y-2">
        <Select
          aria-label="Compute target"
          value={value}
          onChange={(event) => onChange(event.target.value)}
        >
          {(targets ?? [{ name: value, kind: "local", connected: false }]).map((target) => (
            <option key={target.name} value={target.name}>
              {target.name} ({target.kind}){target.connected ? "" : " · offline"}
            </option>
          ))}
        </Select>
        {selected && !selected.connected && (
          <p className="text-xs text-bad">{selected.error ?? "This target is not reachable."}</p>
        )}
      </CardBody>
    </Card>
  );
}

export function ValidationCard({
  issues,
  checking,
  failed,
  onSelect,
}: {
  issues: Issue[];
  checking: boolean;
  failed: boolean;
  onSelect: (issue: Issue) => void;
}) {
  const errors = issues.filter((issue) => issue.severity === "error");
  const warnings = issues.filter((issue) => issue.severity === "warning");
  const status = failed
    ? { icon: XCircle, tone: "text-bad", text: "Could not validate the spec" }
    : checking
      ? { icon: Loader2, tone: "text-muted animate-spin", text: "Checking…" }
      : errors.length
        ? {
            icon: XCircle,
            tone: "text-bad",
            text: `${errors.length} ${errors.length === 1 ? "error" : "errors"} to fix`,
          }
        : warnings.length
          ? {
              icon: AlertTriangle,
              tone: "text-warn",
              text: `Valid, ${warnings.length} ${warnings.length === 1 ? "warning" : "warnings"}`,
            }
          : { icon: CheckCircle2, tone: "text-ok", text: "Spec is valid" };
  const Icon = status.icon;

  return (
    <Card>
      <CardHeader title="Validation" />
      <CardBody className="space-y-3">
        <p aria-live="polite" className="flex items-center gap-2 text-sm font-medium">
          <Icon className={cn("size-4", status.tone)} aria-hidden />
          {status.text}
        </p>
        {issues.length > 0 && (
          <ul className="max-h-72 space-y-1 overflow-auto">
            {[...errors, ...warnings].map((issue) => (
              <li key={`${issue.path}-${issue.code}-${issue.message}`}>
                <button
                  type="button"
                  onClick={() => onSelect(issue)}
                  className="w-full rounded-md px-2 py-1.5 text-left hover:bg-raised"
                >
                  <span
                    className={cn(
                      "block truncate font-mono text-[11px]",
                      issue.severity === "error" ? "text-bad" : "text-warn",
                    )}
                  >
                    {issue.path || "spec"}
                  </span>
                  <span className="block text-xs text-muted">{issue.message}</span>
                </button>
              </li>
            ))}
          </ul>
        )}
      </CardBody>
    </Card>
  );
}

const SEGMENTS = [
  { key: "weights_bytes", label: "Weights", color: "var(--chart-1)" },
  { key: "gradients_bytes", label: "Gradients", color: "var(--chart-2)" },
  { key: "optimizer_bytes", label: "Optimizer", color: "var(--chart-3)" },
  { key: "activations_bytes", label: "Activations", color: "var(--chart-4)" },
  { key: "overhead_bytes", label: "Overhead", color: "var(--faint)" },
] as const;

export function capacityOf(
  spec: Spec,
  hardware: Hardware | undefined,
): { bytes: number; label: string } | null {
  if (!hardware) return null;
  const resources = (spec.resources ?? {}) as { gpus_per_node?: number };
  const gpu = hardware.gpus[0];
  if ((resources.gpus_per_node ?? 1) > 0 && gpu) {
    return { bytes: gpu.memory_total_bytes, label: gpu.name };
  }
  return { bytes: hardware.memory.total_bytes, label: "system memory" };
}

export function EstimateCard({
  estimate,
  stale,
  pending,
  error,
  capacity,
  disabled,
  onEstimate,
  onApply,
}: {
  estimate: Estimate | undefined;
  stale: boolean;
  pending: boolean;
  error: string | null;
  capacity: { bytes: number; label: string } | null;
  disabled: boolean;
  onEstimate: () => void;
  onApply: (changes: Record<string, unknown>) => void;
}) {
  const total = estimate?.estimate.per_device_bytes ?? 0;
  const scale = Math.max(total, capacity?.bytes ?? 0) || 1;
  const fits = capacity ? total <= capacity.bytes : null;

  return (
    <Card>
      <CardHeader
        title="Memory estimate"
        description="Advisory. You can run any configuration."
        actions={
          <Button size="sm" onClick={onEstimate} disabled={disabled || pending}>
            {pending ? <Loader2 className="animate-spin" /> : <Gauge />}
            {estimate ? "Re-estimate" : "Estimate"}
          </Button>
        }
      />
      <CardBody className="space-y-3">
        {error && <p className="text-xs text-bad">{error}</p>}
        {!estimate && !error && (
          <p className="text-xs text-muted">
            Estimates peak memory per device for this spec on the selected target and suggests
            changes that fit.
          </p>
        )}
        {estimate && (
          <>
            {stale && <p className="text-xs text-warn">The spec changed since this estimate.</p>}
            <div className="flex items-baseline justify-between gap-2">
              <span className="tabular text-2xl font-semibold">{bytes(total)}</span>
              {capacity && (
                <span className={cn("text-xs font-medium", fits ? "text-ok" : "text-bad")}>
                  {fits ? "fits" : "exceeds"} {bytes(capacity.bytes)}
                </span>
              )}
            </div>
            <div className="relative h-3 overflow-hidden rounded-full bg-raised" aria-hidden>
              <div className="flex h-full">
                {SEGMENTS.map((segment) => (
                  <div
                    key={segment.key}
                    style={{
                      width: `${(estimate.estimate[segment.key] / scale) * 100}%`,
                      background: segment.color,
                    }}
                  />
                ))}
              </div>
              {capacity && (
                <div
                  className="absolute inset-y-0 w-0.5 bg-fg"
                  style={{ left: `${(capacity.bytes / scale) * 100}%` }}
                />
              )}
            </div>
            <dl className="grid grid-cols-2 gap-x-4 gap-y-1 text-xs">
              {SEGMENTS.map((segment) => (
                <div key={segment.key} className="flex items-center justify-between gap-2">
                  <dt className="flex items-center gap-1.5 text-muted">
                    <span className="size-2 rounded-sm" style={{ background: segment.color }} />
                    {segment.label}
                  </dt>
                  <dd className="tabular font-medium">{bytes(estimate.estimate[segment.key])}</dd>
                </div>
              ))}
            </dl>
            <p className="tabular text-xs text-muted">
              {count(estimate.estimate.trainable_parameters)} trainable of{" "}
              {count(estimate.estimate.total_parameters)} parameters
              {capacity && <> · capacity from {capacity.label}</>}
            </p>
            {estimate.throughput && <SpeedEstimate throughput={estimate.throughput} />}
            {estimate.advice.length > 0 && (
              <ul className="space-y-2 border-t border-line pt-3">
                {estimate.advice.map((advice) => {
                  const changes = advice.changes ?? {};
                  const hasChanges = Object.keys(changes).length > 0;
                  return (
                    <li key={advice.code + advice.message} className="flex gap-2 text-xs">
                      {advice.level === "warning" ? (
                        <AlertTriangle
                          className="mt-0.5 size-3.5 shrink-0 text-warn"
                          aria-label="Warning"
                        />
                      ) : (
                        <Info
                          className="mt-0.5 size-3.5 shrink-0 text-info"
                          aria-label="Suggestion"
                        />
                      )}
                      <div className="min-w-0 flex-1">
                        <p className="text-fg">{advice.message}</p>
                        {hasChanges && (
                          <div className="mt-1 flex flex-wrap items-center gap-1.5">
                            {Object.entries(changes).map(([path, value]) => (
                              <code
                                key={path}
                                className="rounded bg-raised px-1 py-0.5 font-mono text-[10px] text-muted"
                              >
                                {path}: {JSON.stringify(value)}
                              </code>
                            ))}
                            <Button
                              size="sm"
                              variant="ghost"
                              className="h-6 px-1.5 text-accent"
                              onClick={() => onApply(changes)}
                            >
                              <Wand2 />
                              Apply
                            </Button>
                          </div>
                        )}
                      </div>
                    </li>
                  );
                })}
              </ul>
            )}
          </>
        )}
      </CardBody>
    </Card>
  );
}

export function SubmitCard({
  blocked,
  warnings,
  pending,
  error,
  onSubmit,
}: {
  blocked: string | null;
  warnings: number;
  pending: boolean;
  error: string | null;
  onSubmit: (priority: number) => void;
}) {
  const [acknowledged, setAcknowledged] = useState(false);
  const [priorityText, setPriorityText] = useState("0");
  const priority = validPriority(priorityText);
  const needsAck = warnings > 0 && !acknowledged;

  return (
    <Card>
      <CardBody className="space-y-3">
        {warnings > 0 && (
          <label className="flex items-start gap-2 text-xs text-muted">
            <input
              type="checkbox"
              className="mt-0.5 accent-[var(--accent)]"
              checked={acknowledged}
              onChange={(event) => setAcknowledged(event.target.checked)}
            />
            <span>
              I reviewed the {warnings} {warnings === 1 ? "warning" : "warnings"} and want to run
              this configuration anyway.
            </span>
          </label>
        )}
        <div className="flex items-center justify-between gap-3 text-xs text-muted">
          <label
            htmlFor="submit-priority"
            title="When the target is busy, higher priorities leave the queue first."
          >
            Queue priority
          </label>
          <Input
            id="submit-priority"
            inputMode="numeric"
            className="h-7 w-20 text-right"
            aria-invalid={priority === null}
            value={priorityText}
            onChange={(event) => setPriorityText(event.target.value)}
          />
        </div>
        <Button
          variant="primary"
          className="w-full justify-center"
          disabled={blocked != null || needsAck || pending || priority === null}
          onClick={() => priority !== null && onSubmit(priority)}
        >
          {pending ? <Loader2 className="animate-spin" /> : <Play />}
          Start run
        </Button>
        {blocked && (
          <p className="flex items-center gap-1.5 text-xs text-muted">
            <Cpu className="size-3.5" aria-hidden />
            {blocked}
          </p>
        )}
        {error && (
          <Callout tone="bad" title="The run was not started">
            {error}
          </Callout>
        )}
        {!blocked && !error && <Badge tone="ok">Ready</Badge>}
      </CardBody>
    </Card>
  );
}

function SpeedEstimate({ throughput }: { throughput: Throughput }) {
  const run =
    throughput.seconds != null && throughput.steps != null
      ? `${throughput.upper_bound ? "at most " : ""}${duration(throughput.seconds)} for ${throughput.steps.toLocaleString()} steps`
      : "unknown: set max_steps or use local line-based datasets";
  return (
    <div className="space-y-1 border-t border-line pt-3 text-xs">
      <p className="font-medium text-fg">Speed (rough)</p>
      <dl className="grid grid-cols-2 gap-x-4 gap-y-1">
        <dt className="text-muted">Tokens / s</dt>
        <dd className="tabular text-right font-medium">
          {Math.round(throughput.tokens_per_second).toLocaleString()}
        </dd>
        <dt className="text-muted">Per step</dt>
        <dd className="tabular text-right font-medium">{stepTime(throughput.seconds_per_step)}</dd>
        <dt className="text-muted">Run</dt>
        <dd className="tabular text-right font-medium">{run}</dd>
      </dl>
      <p className="text-muted">
        {throughput.basis}, {Math.round(throughput.utilization * 100)}% utilization assumed. The run
        page measures the real rate once training starts.
      </p>
    </div>
  );
}

function stepTime(seconds: number): string {
  return seconds < 1 ? `${Math.round(seconds * 1000)} ms` : duration(seconds);
}
