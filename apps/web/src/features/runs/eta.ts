import type { RunEvent } from "@/lib/api/types";

const RESTARTS = new Set(["run.started", "run.resumed"]);

export function remaining(events: readonly RunEvent[], maxSteps: number | null): number | null {
  if (!maxSteps) return null;
  const since = events.findLast((event) => RESTARTS.has(event.type))?.seq ?? 0;
  const metrics = events.filter(
    (event) => event.type === "metric" && event.step != null && event.seq > since,
  );
  const first = metrics[0];
  const last = metrics.at(-1);
  if (!first || !last || last === first || last.step == null || first.step == null) return null;
  const seconds = (Date.parse(last.ts) - Date.parse(first.ts)) / 1000;
  const steps = last.step - first.step;
  if (seconds <= 0 || steps <= 0) return null;
  return (Math.max(maxSteps - last.step, 0) * seconds) / steps;
}
