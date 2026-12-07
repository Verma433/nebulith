import type { AlignedData, Series } from "@/features/runs/metrics";
import { collectMetrics } from "@/features/runs/metrics";
import type { RunEvent } from "@/lib/api/types";

export const MAX_COMPARED = 8;
export const COMPARE_COLORS = [
  "--chart-1",
  "--chart-2",
  "--chart-3",
  "--chart-4",
  "--chart-5",
  "--chart-6",
  "--chart-7",
  "--chart-8",
];

const PREFERRED = ["loss", "eval_loss", "eval_perplexity", "learning_rate", "grad_norm"];
const LOWER_IS_BETTER = /loss|perplexity|ppl|error|grad_norm/;

export interface ComparedRun {
  id: string;
  name: string;
  events: readonly RunEvent[];
  spec: unknown;
}

export interface MetricSummary {
  final: number | null;
  best: number | null;
  bestStep: number | null;
}

export interface SpecDifference {
  path: string;
  values: string[];
}

export function parseRunIds(value: string | undefined): string[] {
  const ids = (value ?? "")
    .split(",")
    .map((id) => id.trim())
    .filter(Boolean);
  return [...new Set(ids)].slice(0, MAX_COMPARED);
}

export function metricSeries(runs: readonly ComparedRun[]): Map<string, Series>[] {
  return runs.map((run) => collectMetrics(run.events));
}

export function comparableMetrics(series: readonly Map<string, Series>[]): string[] {
  const keys = new Set<string>();
  for (const map of series) {
    for (const [key, entry] of map) if (entry.steps.length >= 2) keys.add(key);
  }
  const preferred = PREFERRED.filter((key) => keys.has(key));
  const rest = [...keys].filter((key) => !PREFERRED.includes(key)).sort();
  return [...preferred, ...rest];
}

export function alignedAcross(series: readonly Map<string, Series>[], metric: string): AlignedData {
  const steps = [...new Set(series.flatMap((map) => map.get(metric)?.steps ?? []))].sort(
    (a, b) => a - b,
  );
  const index = new Map(steps.map((step, position) => [step, position]));
  const columns = series.map((map) => {
    const column: (number | null)[] = new Array(steps.length).fill(null);
    const entry = map.get(metric);
    entry?.steps.forEach((step, position) => {
      column[index.get(step) as number] = entry.values[position] as number;
    });
    return column;
  });
  return [steps, ...columns];
}

export function lowerIsBetter(metric: string): boolean {
  return LOWER_IS_BETTER.test(metric);
}

export function summarize(series: Map<string, Series>, metric: string): MetricSummary {
  const entry = series.get(metric);
  if (!entry || entry.values.length === 0) return { final: null, best: null, bestStep: null };
  const lower = lowerIsBetter(metric);
  let bestIndex = 0;
  entry.values.forEach((value, position) => {
    const best = entry.values[bestIndex] as number;
    if (lower ? value < best : value > best) bestIndex = position;
  });
  return {
    final: entry.values.at(-1) ?? null,
    best: entry.values[bestIndex] ?? null,
    bestStep: entry.steps[bestIndex] ?? null,
  };
}

export function specDifferences(specs: readonly unknown[]): SpecDifference[] {
  const flat = specs.map((spec) => flatten(spec));
  const paths = [...new Set(flat.flatMap((map) => [...map.keys()]))].sort();
  return paths
    .map((path) => ({ path, values: flat.map((map) => map.get(path) ?? "—") }))
    .filter((row) => new Set(row.values).size > 1);
}

function flatten(value: unknown, prefix = "", into = new Map<string, string>()) {
  if (value !== null && typeof value === "object" && !Array.isArray(value)) {
    for (const [key, child] of Object.entries(value)) {
      flatten(child, prefix ? `${prefix}.${key}` : key, into);
    }
  } else if (prefix) {
    into.set(prefix, typeof value === "string" ? value : JSON.stringify(value));
  }
  return into;
}
