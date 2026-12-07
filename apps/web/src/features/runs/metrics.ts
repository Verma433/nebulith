import type { GpuSample, RunEvent, SystemSample } from "@/lib/api/types";
import { bytes, metric } from "@/lib/format";
import { humanize } from "@/lib/spec/schema";

export interface Series {
  steps: number[];
  values: number[];
}

export interface ChartSpec {
  id: string;
  title: string;
  keys: string[];
  format: (value: number) => string;
  axis?: (value: number) => string;
}

export type AlignedData = [number[], ...(number | null)[][]];

const KNOWN: ChartSpec[] = [
  { id: "loss", title: "Loss", keys: ["loss", "eval_loss"], format: metric },
  { id: "perplexity", title: "Perplexity", keys: ["eval_perplexity"], format: metric },
  { id: "lr", title: "Learning rate", keys: ["learning_rate"], format: metric, axis: metric },
  { id: "grad", title: "Gradient norm", keys: ["grad_norm"], format: metric },
  { id: "throughput", title: "Tokens per second", keys: ["tokens_per_second"], format: metric },
  {
    id: "gpu-memory",
    title: "GPU memory (peak)",
    keys: ["gpu_memory_allocated_peak", "gpu_memory_reserved_peak"],
    format: bytes,
    axis: bytes,
  },
];

const IGNORED = new Set([
  "epoch",
  "tokens_seen",
  "num_tokens",
  "num_input_tokens_seen",
  "total_flos",
  "train_loss",
]);
const IGNORED_SUFFIXES = ["_runtime", "_samples_per_second", "_steps_per_second"];

export const SERIES_COLORS = ["--chart-1", "--chart-2", "--chart-3", "--chart-4"];

export function collectMetrics(events: readonly RunEvent[]): Map<string, Series> {
  const series = new Map<string, Series>();
  for (const event of events) {
    if (event.type !== "metric" || event.step == null) continue;
    for (const [key, value] of Object.entries(event.data ?? {})) {
      if (typeof value !== "number" || !Number.isFinite(value)) continue;
      let entry = series.get(key);
      if (!entry) {
        entry = { steps: [], values: [] };
        series.set(key, entry);
      }
      entry.steps.push(event.step);
      entry.values.push(value);
    }
  }
  return series;
}

function charted(key: string): boolean {
  return !IGNORED.has(key) && !IGNORED_SUFFIXES.some((suffix) => key.endsWith(suffix));
}

export function chartsFor(series: Map<string, Series>): ChartSpec[] {
  const plottable = (key: string) => (series.get(key)?.steps.length ?? 0) >= 2;
  const known = KNOWN.map((chart) => ({ ...chart, keys: chart.keys.filter(plottable) })).filter(
    (chart) => chart.keys.length > 0,
  );
  const claimed = new Set(KNOWN.flatMap((chart) => chart.keys));
  const extra = [...series.keys()]
    .filter((key) => !claimed.has(key) && charted(key) && plottable(key))
    .sort()
    .map((key) => ({ id: key, title: humanize(key), keys: [key], format: metric }));
  return [...known, ...extra];
}

export function finalMetrics(series: Map<string, Series>): [string, number][] {
  return [...series.entries()]
    .filter(([key, entry]) => entry.steps.length === 1 && key !== "epoch")
    .map(([key, entry]) => [key, entry.values[0] as number]);
}

export function aligned(series: Map<string, Series>, keys: string[]): AlignedData {
  const steps = [...new Set(keys.flatMap((key) => series.get(key)?.steps ?? []))].sort(
    (a, b) => a - b,
  );
  const index = new Map(steps.map((step, position) => [step, position]));
  const columns = keys.map((key) => {
    const column: (number | null)[] = new Array(steps.length).fill(null);
    const entry = series.get(key);
    entry?.steps.forEach((step, position) => {
      column[index.get(step) as number] = entry.values[position] as number;
    });
    return column;
  });
  return [steps, ...columns];
}

export function latest(series: Map<string, Series>, key: string): number | null {
  const values = series.get(key)?.values;
  return values?.length ? (values[values.length - 1] as number) : null;
}

export interface SystemCharts {
  series: Map<string, Series>;
  charts: ChartSpec[];
  labels: Record<string, string>;
  latest: SystemSample | null;
}

const percent = (value: number) => `${Math.round(value)}%`;
const celsius = (value: number) => `${Math.round(value)} °C`;
const watts = (value: number) => `${Math.round(value)} W`;

const GPU_FIELDS: {
  field: keyof GpuSample;
  id: string;
  title: string;
  format: ChartSpec["format"];
}[] = [
  { field: "utilization", id: "utilization", title: "GPU utilization", format: percent },
  { field: "memory_used_bytes", id: "memory", title: "GPU memory used", format: bytes },
  { field: "temperature", id: "temperature", title: "GPU temperature", format: celsius },
  { field: "power_watts", id: "power", title: "GPU power", format: watts },
];

export function collectSystem(events: readonly RunEvent[]): SystemCharts {
  const series = new Map<string, Series>();
  const labels: Record<string, string> = {};
  let latest: SystemSample | null = null;
  const push = (key: string, time: number, value: number | null | undefined) => {
    if (value == null || !Number.isFinite(value)) return;
    let entry = series.get(key);
    if (!entry) {
      entry = { steps: [], values: [] };
      series.set(key, entry);
    }
    entry.steps.push(time);
    entry.values.push(value);
  };
  for (const event of events) {
    if (event.type !== "system") continue;
    const sample = event.data as unknown as SystemSample;
    const time = Date.parse(event.ts) / 1000;
    latest = sample;
    for (const gpu of sample.gpus ?? []) {
      for (const { field, id } of GPU_FIELDS) {
        const key = `gpu${gpu.index}.${id}`;
        labels[key] = `GPU ${gpu.index}`;
        push(key, time, gpu[field] as number | null | undefined);
      }
    }
    push("cpu", time, sample.cpu_percent);
    push("memory", time, sample.memory_used_bytes);
  }
  labels.cpu = "CPU";
  labels.memory = "RAM";
  const keysOf = (id: string) =>
    [...series.keys()].filter((key) => key.startsWith("gpu") && key.endsWith(`.${id}`)).sort();
  const charts: ChartSpec[] = [
    ...GPU_FIELDS.map(({ id, title, format }) => ({
      id: `system-${id}`,
      title,
      keys: keysOf(id),
      format,
      axis: format,
    })),
    { id: "system-cpu", title: "CPU utilization", keys: ["cpu"], format: percent, axis: percent },
    {
      id: "system-memory",
      title: "Host memory used",
      keys: ["memory"],
      format: bytes,
      axis: bytes,
    },
  ].filter((chart) => chart.keys.some((key) => (series.get(key)?.steps.length ?? 0) >= 2));
  return { series, charts, labels, latest };
}
