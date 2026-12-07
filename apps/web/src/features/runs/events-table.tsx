import { useMemo, useState } from "react";
import { Badge, type Tone } from "@/components/ui/badge";
import { EmptyState } from "@/components/ui/misc";
import type { EventType, RunEvent } from "@/lib/api/types";
import { cn } from "@/lib/cn";

const TONES: Partial<Record<EventType, Tone>> = {
  "run.started": "info",
  "train.started": "info",
  "checkpoint.saved": "accent",
  "artifact.created": "ok",
  diagnosis: "warn",
  "run.finished": "ok",
  "run.failed": "bad",
  "run.cancelled": "neutral",
  "run.restarting": "warn",
};

const LIMIT = 500;

export function EventsTable({ events }: { events: readonly RunEvent[] }) {
  const types = useMemo(() => [...new Set(events.map((event) => event.type))], [events]);
  const [hidden, setHidden] = useState<Set<EventType>>(() => new Set(["metric"]));
  const shown = useMemo(
    () =>
      events
        .filter((event) => !hidden.has(event.type))
        .slice(-LIMIT)
        .reverse(),
    [events, hidden],
  );

  if (events.length === 0)
    return (
      <EmptyState
        title="No events yet"
        description="Lifecycle, checkpoint and metric events appear as the run reports them."
      />
    );

  return (
    <div className="overflow-hidden rounded-lg border border-line bg-surface shadow-xs">
      <fieldset className="flex flex-wrap gap-1.5 border-b border-line p-2">
        <legend className="sr-only">Event types</legend>
        {types.map((type) => {
          const on = !hidden.has(type);
          return (
            <button
              key={type}
              type="button"
              aria-pressed={on}
              onClick={() => {
                const next = new Set(hidden);
                if (on) next.add(type);
                else next.delete(type);
                setHidden(next);
              }}
              className={cn(
                "rounded-full border px-2.5 py-0.5 font-mono text-xs transition-colors",
                on
                  ? "border-accent/40 bg-accent-soft text-accent"
                  : "border-line text-faint hover:text-fg",
              )}
            >
              {type}{" "}
              <span className="tabular">
                {events.filter((event) => event.type === type).length}
              </span>
            </button>
          );
        })}
      </fieldset>
      <div className="max-h-[60vh] overflow-auto">
        <table className="w-full text-left text-xs">
          <thead className="sticky top-0 bg-surface text-muted">
            <tr className="border-b border-line">
              <th className="px-3 py-2 font-medium">Seq</th>
              <th className="px-3 py-2 font-medium">Time</th>
              <th className="px-3 py-2 font-medium">Type</th>
              <th className="px-3 py-2 font-medium">Step</th>
              <th className="px-3 py-2 font-medium">Data</th>
            </tr>
          </thead>
          <tbody>
            {shown.map((event) => {
              const data = JSON.stringify(event.data ?? {});
              return (
                <tr
                  key={event.seq}
                  className="border-b border-line last:border-0 hover:bg-raised/50"
                >
                  <td className="tabular px-3 py-1.5 text-faint">{event.seq}</td>
                  <td className="tabular px-3 py-1.5 whitespace-nowrap text-muted">
                    {new Date(event.ts).toLocaleTimeString()}
                  </td>
                  <td className="px-3 py-1.5">
                    <Badge tone={TONES[event.type] ?? "neutral"} className="font-mono">
                      {event.type}
                    </Badge>
                  </td>
                  <td className="tabular px-3 py-1.5 text-muted">{event.step ?? "—"}</td>
                  <td className="max-w-xl truncate px-3 py-1.5 font-mono text-muted" title={data}>
                    {data === "{}" ? "" : data}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
