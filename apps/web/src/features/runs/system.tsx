import type { ReactNode } from "react";
import { Card, CardBody, CardHeader } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import type { GpuSample, SystemSample } from "@/lib/api/types";
import { bytes } from "@/lib/format";
import { MetricChart } from "./metric-chart";
import { aligned, SERIES_COLORS, type SystemCharts } from "./metrics";

export function SystemPanel({
  sample,
  live,
  sampledAt,
}: {
  sample: SystemSample;
  live: boolean;
  sampledAt: string;
}) {
  return (
    <Card>
      <CardHeader
        title="System"
        description={live ? "Live, sampled by the runner" : `Last sample ${sampledAt}`}
      />
      <CardBody className="space-y-4">
        {sample.gpus.length === 0 && <p className="text-xs text-muted">No GPU in use.</p>}
        {sample.gpus.map((gpu) => (
          <Gpu key={gpu.index} gpu={gpu} />
        ))}
        <dl className="grid grid-cols-2 gap-3 border-t border-line pt-3 text-xs">
          <Reading label="CPU" value={percent(sample.cpu_percent)} />
          <Reading
            label="RAM"
            value={`${bytes(sample.memory_used_bytes)} / ${bytes(sample.memory_total_bytes)}`}
          />
        </dl>
      </CardBody>
    </Card>
  );
}

function Gpu({ gpu }: { gpu: GpuSample }) {
  const memory =
    gpu.memory_used_bytes != null && gpu.memory_total_bytes
      ? gpu.memory_used_bytes / gpu.memory_total_bytes
      : null;
  return (
    <section aria-label={`GPU ${gpu.index}`} className="space-y-2">
      <p className="truncate text-xs font-medium" title={gpu.name}>
        <span className="text-faint">GPU {gpu.index}</span> {gpu.name}
      </p>
      <Meter label="Utilization" value={gpu.utilization == null ? null : gpu.utilization / 100}>
        {percent(gpu.utilization)}
      </Meter>
      <Meter label="Memory" value={memory}>
        {bytes(gpu.memory_used_bytes)} / {bytes(gpu.memory_total_bytes)}
      </Meter>
      <dl className="grid grid-cols-2 gap-3 text-xs">
        <Reading
          label="Temperature"
          value={gpu.temperature == null ? "—" : `${Math.round(gpu.temperature)} °C`}
        />
        <Reading
          label="Power"
          value={
            gpu.power_watts == null
              ? "—"
              : `${Math.round(gpu.power_watts)}${
                  gpu.power_limit_watts ? ` / ${Math.round(gpu.power_limit_watts)}` : ""
                } W`
          }
        />
      </dl>
    </section>
  );
}

function Meter({
  label,
  value,
  children,
}: {
  label: string;
  value: number | null;
  children: ReactNode;
}) {
  return (
    <div className="space-y-1">
      <div className="flex justify-between text-[11px]">
        <span className="text-muted">{label}</span>
        <span className="tabular font-medium">{children}</span>
      </div>
      <Progress
        label={label}
        value={value}
        tone={value != null && value > 0.9 ? "warn" : "accent"}
      />
    </div>
  );
}

function Reading({ label, value }: { label: string; value: string }) {
  return (
    <div className="min-w-0">
      <dt className="text-muted">{label}</dt>
      <dd className="tabular truncate font-medium">{value}</dd>
    </div>
  );
}

function percent(value: number | null | undefined): string {
  return value == null ? "—" : `${Math.round(value)}%`;
}

export function SystemChartGrid({ system }: { system: SystemCharts }) {
  if (system.charts.length === 0) return null;
  return (
    <>
      <h2 className="pt-2 text-sm font-semibold text-muted lg:col-span-2">System</h2>
      {system.charts.map((chart) => (
        <MetricChart
          key={chart.id}
          title={chart.title}
          format={chart.format}
          axis={chart.axis}
          x="time"
          data={aligned(system.series, chart.keys)}
          series={chart.keys.map((key, index) => ({
            key,
            label: system.labels[key],
            color: SERIES_COLORS[index % SERIES_COLORS.length] as string,
          }))}
        />
      ))}
    </>
  );
}
