import { Link } from "@tanstack/react-router";
import { Card, CardBody, CardHeader } from "@/components/ui/card";
import { useRuns } from "@/lib/api/hooks";
import type { Run, RunParent, RunRelation } from "@/lib/api/types";
import { StatusBadge } from "./status";

const PARENT_LABEL: Record<RunRelation, string> = {
  restart: "restart of",
  rerun: "edited from",
  resume: "resumed from",
  reproduce: "reproduction of",
};

const CHILD_LABEL: Record<RunRelation, string> = {
  restart: "Restart",
  rerun: "Edited copy",
  resume: "Resumed",
  reproduce: "Reproduction",
};

export function ParentLink({ parent }: { parent: RunParent }) {
  const runs = useRuns();
  const name = runs.data?.find((run) => run.id === parent.id)?.name ?? parent.id;
  const checkpoint = parent.checkpoint?.split(/[\\/]/).at(-1);
  return (
    <span>
      {PARENT_LABEL[parent.relation]}{" "}
      <Link to="/runs/$runId" params={{ runId: parent.id }} className="text-accent hover:underline">
        {name}
      </Link>
      {checkpoint && <span className="font-mono text-xs"> · {checkpoint}</span>}
    </span>
  );
}

export function LinkedRuns({ run }: { run: Run }) {
  const runs = useRuns();
  const children = (runs.data ?? []).filter((item) => item.parent?.id === run.id);
  if (children.length === 0) return null;
  return (
    <Card>
      <CardHeader title="Linked runs" description="Runs started from this one." />
      <CardBody>
        <ul className="space-y-2 text-xs">
          {children.map((child) => (
            <li key={child.id} className="flex items-center gap-2">
              <Link
                to="/runs/$runId"
                params={{ runId: child.id }}
                className="min-w-0 truncate font-medium text-accent hover:underline"
              >
                {child.name}
              </Link>
              <span className="text-faint">
                {child.parent ? CHILD_LABEL[child.parent.relation] : null}
              </span>
              <StatusBadge status={child.status} className="ml-auto" />
            </li>
          ))}
        </ul>
      </CardBody>
    </Card>
  );
}
