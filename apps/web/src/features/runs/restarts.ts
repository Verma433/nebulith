import type { RunEvent } from "@/lib/api/types";

export function restartSummary(events: readonly RunEvent[]) {
  const restarts = events.filter((event) => event.type === "run.restarting");
  const last = restarts.at(-1)?.data as { reason?: string; checkpoint?: string | null } | undefined;
  return { count: restarts.length, reason: last?.reason, checkpoint: last?.checkpoint ?? null };
}
