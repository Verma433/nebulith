import type { Lineage, LineageEdge, LineageNode } from "@/lib/api/types";

export const NODE_WIDTH = 172;
export const NODE_HEIGHT = 44;
const COLUMN_GAP = 64;
const ROW_GAP = 14;
const PADDING = 8;

export interface PlacedNode extends LineageNode {
  x: number;
  y: number;
  layer: number;
}

export interface PlacedEdge extends LineageEdge {
  path: string;
}

export interface LineageLayout {
  nodes: PlacedNode[];
  edges: PlacedEdge[];
  width: number;
  height: number;
}

export function layers(lineage: Lineage): Map<string, number> {
  const incoming = new Map<string, string[]>();
  for (const edge of lineage.edges) {
    incoming.set(edge.target, [...(incoming.get(edge.target) ?? []), edge.source]);
  }
  const depth = new Map<string, number>();
  const visiting = new Set<string>();
  const visit = (id: string): number => {
    const known = depth.get(id);
    if (known !== undefined) return known;
    if (visiting.has(id)) return 0;
    visiting.add(id);
    const parents = incoming.get(id) ?? [];
    const value = parents.length ? Math.max(...parents.map(visit)) + 1 : 0;
    visiting.delete(id);
    depth.set(id, value);
    return value;
  };
  for (const node of lineage.nodes) visit(node.id);
  return depth;
}

export function layout(lineage: Lineage): LineageLayout {
  const depth = layers(lineage);
  const columns: LineageNode[][] = [];
  for (const node of lineage.nodes) {
    const layer = depth.get(node.id) ?? 0;
    columns[layer] = [...(columns[layer] ?? []), node];
  }
  const parents = new Map<string, string[]>();
  for (const edge of lineage.edges) {
    parents.set(edge.target, [...(parents.get(edge.target) ?? []), edge.source]);
  }
  const row = new Map<string, number>();
  const placed: PlacedNode[] = [];
  columns.forEach((column = [], layer) => {
    const center = (node: LineageNode) => {
      const rows = (parents.get(node.id) ?? []).flatMap((id) => row.get(id) ?? []);
      return rows.length ? rows.reduce((sum, value) => sum + value, 0) / rows.length : 0;
    };
    const ordered = [...column].sort((a, b) => center(a) - center(b));
    ordered.forEach((node, index) => {
      row.set(node.id, index);
      placed.push({
        ...node,
        layer,
        x: PADDING + layer * (NODE_WIDTH + COLUMN_GAP),
        y: PADDING + index * (NODE_HEIGHT + ROW_GAP),
      });
    });
  });
  const byId = new Map(placed.map((node) => [node.id, node]));
  const edges = lineage.edges.flatMap((edge) => {
    const source = byId.get(edge.source);
    const target = byId.get(edge.target);
    if (!source || !target) return [];
    const x1 = source.x + NODE_WIDTH;
    const y1 = source.y + NODE_HEIGHT / 2;
    const x2 = target.x;
    const y2 = target.y + NODE_HEIGHT / 2;
    const bend = Math.max(24, (x2 - x1) / 2);
    return [{ ...edge, path: `M${x1},${y1} C${x1 + bend},${y1} ${x2 - bend},${y2} ${x2},${y2}` }];
  });
  const width = Math.max(0, ...placed.map((node) => node.x + NODE_WIDTH)) + PADDING;
  const height = Math.max(0, ...placed.map((node) => node.y + NODE_HEIGHT)) + PADDING;
  return { nodes: placed, edges, width, height };
}
