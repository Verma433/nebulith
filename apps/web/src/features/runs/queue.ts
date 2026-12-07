import type { Run } from "@/lib/api/types";

export const MIN_PRIORITY = -1000;
export const MAX_PRIORITY = 1000;

export function queuePosition(run: Run, runs: readonly Run[]): number | null {
  if (!run.waiting) return null;
  const ahead = runs.filter(
    (other) => other.waiting && other.target === run.target && before(other, run),
  );
  return ahead.length + 1;
}

export function validPriority(value: string): number | null {
  if (!/^-?\d+$/.test(value.trim())) return null;
  const priority = Number(value);
  return priority >= MIN_PRIORITY && priority <= MAX_PRIORITY ? priority : null;
}

function before(a: Run, b: Run): boolean {
  if (a.id === b.id) return false;
  if ((a.priority ?? 0) !== (b.priority ?? 0)) return (a.priority ?? 0) > (b.priority ?? 0);
  if (a.created_at !== b.created_at) return Date.parse(a.created_at) < Date.parse(b.created_at);
  return a.id < b.id;
}
