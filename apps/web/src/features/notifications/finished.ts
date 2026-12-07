import { isTerminal, type Run, type RunStatus } from "@/lib/api/types";

export function finishedRuns(previous: ReadonlyMap<string, RunStatus>, runs: Run[]): Run[] {
  return runs.filter((run) => {
    const before = previous.get(run.id);
    return before !== undefined && !isTerminal(before) && isTerminal(run.status);
  });
}

export function statuses(runs: Run[]): Map<string, RunStatus> {
  return new Map(runs.map((run) => [run.id, run.status]));
}

const OUTCOME: Partial<Record<RunStatus, string>> = {
  succeeded: "finished",
  failed: "failed",
  cancelled: "was cancelled",
};

export function notificationText(run: Run): { title: string; body: string } {
  const steps =
    run.step != null ? `Step ${run.step}${run.max_steps ? ` of ${run.max_steps}` : ""}` : "";
  const body = [run.error ?? "", steps, `on ${run.target}`].filter(Boolean).join(" · ");
  return { title: `${run.name} ${OUTCOME[run.status] ?? run.status}`, body };
}
