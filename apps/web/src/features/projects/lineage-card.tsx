import { Link } from "@tanstack/react-router";
import type { CSSProperties, ReactNode } from "react";
import { Card, CardBody, CardHeader } from "@/components/ui/card";
import { Spinner } from "@/components/ui/misc";
import { errorMessage } from "@/lib/api/errors";
import { useProjectLineage } from "@/lib/api/hooks";
import type { LineageNode } from "@/lib/api/types";
import { cn } from "@/lib/cn";
import { layout, NODE_HEIGHT, NODE_WIDTH, type PlacedNode } from "./lineage-layout";

const KIND: Record<LineageNode["kind"], { label: string; color: string }> = {
  dataset: { label: "Dataset", color: "var(--info)" },
  base_model: { label: "Base model", color: "var(--faint)" },
  run: { label: "Run", color: "var(--accent)" },
  checkpoint: { label: "Checkpoint", color: "var(--warn)" },
  artifact: { label: "Export", color: "var(--muted)" },
  model: { label: "Model", color: "var(--ok)" },
};

const RELATION: Record<string, string> = {
  trained_on: "trained on",
  validated_on: "validated on",
  started_from: "started from",
  saved: "saved",
  exported: "exported",
  fine_tuned: "fine-tuned into",
  restart: "restarted as",
  rerun: "edited into",
  resume: "resumed as",
  reproduce: "reproduced as",
};

export function LineageCard({ project }: { project: string }) {
  const lineage = useProjectLineage(project);
  return (
    <Card className="mb-8">
      <CardHeader
        title="Lineage"
        description="Datasets and base models, the runs that used them, their checkpoints and the models they produced."
      />
      <CardBody>
        {lineage.isPending ? (
          <Spinner />
        ) : lineage.error ? (
          <p className="text-xs text-bad">{errorMessage(lineage.error)}</p>
        ) : lineage.data.nodes.length === 0 ? (
          <p className="text-xs text-muted">Runs of this project appear here once they start.</p>
        ) : (
          <LineageGraph nodes={lineage.data.nodes} edges={lineage.data.edges} />
        )}
      </CardBody>
    </Card>
  );
}

function LineageGraph(props: Parameters<typeof layout>[0]) {
  const placed = layout(props);
  const names = new Map(placed.nodes.map((node) => [node.id, node.label]));
  return (
    <>
      <Legend />
      <div className="overflow-x-auto">
        <figure
          className="relative m-0"
          style={{ width: placed.width, height: placed.height }}
          aria-label="Lineage graph"
        >
          <svg
            className="absolute inset-0 text-line-strong"
            width={placed.width}
            height={placed.height}
            aria-hidden
          >
            {placed.edges.map((edge) => (
              <path
                key={`${edge.source}>${edge.target}`}
                d={edge.path}
                fill="none"
                stroke="currentColor"
                strokeWidth={1.25}
                strokeDasharray={edge.relation === "validated_on" ? "4 3" : undefined}
              >
                <title>
                  {`${names.get(edge.source)} ${RELATION[edge.relation] ?? edge.relation} ${names.get(edge.target)}`}
                </title>
              </path>
            ))}
          </svg>
          {placed.nodes.map((node) => (
            <NodeBox key={node.id} node={node} />
          ))}
        </figure>
      </div>
    </>
  );
}

function NodeBox({ node }: { node: PlacedNode }) {
  const style: CSSProperties = {
    left: node.x,
    top: node.y,
    width: NODE_WIDTH,
    height: NODE_HEIGHT,
    borderLeftColor: KIND[node.kind].color,
  };
  const className = cn(
    "absolute flex flex-col justify-center rounded-md border border-l-4 border-line bg-surface px-2 text-left",
    node.kind === "run" && "hover:bg-raised",
  );
  const content: ReactNode = (
    <>
      <span className="truncate text-xs font-medium" title={node.path ?? node.label}>
        {node.label}
      </span>
      <span className="truncate text-[11px] text-muted">
        {KIND[node.kind].label}
        {node.status ? ` · ${node.status}` : ""}
        {node.detail ? ` · ${node.detail}` : ""}
      </span>
    </>
  );
  if (node.kind === "run" && node.run_id) {
    return (
      <Link to="/runs/$runId" params={{ runId: node.run_id }} className={className} style={style}>
        {content}
      </Link>
    );
  }
  return (
    <div className={className} style={style}>
      {content}
    </div>
  );
}

function Legend() {
  return (
    <ul className="mb-3 flex flex-wrap gap-3 text-[11px] text-muted">
      {Object.values(KIND).map((kind) => (
        <li key={kind.label} className="flex items-center gap-1.5">
          <span className="inline-block size-2.5 rounded-sm" style={{ background: kind.color }} />
          {kind.label}
        </li>
      ))}
    </ul>
  );
}
