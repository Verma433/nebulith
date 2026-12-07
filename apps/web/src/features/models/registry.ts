import type { Model } from "@/lib/api/types";

const TAG = /^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$/;
const FULL_WEIGHTS = new Set(["model", "merged"]);

export interface ModelVersion {
  version: number;
  runId: string;
  createdAt: string;
  entries: Model[];
}

export interface ModelFamily {
  name: string;
  versions: ModelVersion[];
}

export function groupModels(models: readonly Model[]): ModelFamily[] {
  const families = new Map<string, Map<number, ModelVersion>>();
  for (const model of models) {
    const versions = families.get(model.name) ?? new Map<number, ModelVersion>();
    families.set(model.name, versions);
    const version = versions.get(model.version) ?? {
      version: model.version,
      runId: model.run_id,
      createdAt: model.created_at,
      entries: [],
    };
    version.entries.push(model);
    versions.set(model.version, version);
  }
  return [...families.entries()]
    .map(([name, versions]) => ({
      name,
      versions: [...versions.values()].sort((a, b) => b.version - a.version),
    }))
    .sort((a, b) => a.name.localeCompare(b.name));
}

export function parseTags(text: string): string[] | null {
  const tags = text
    .split(",")
    .map((tag) => tag.trim())
    .filter(Boolean);
  return tags.every((tag) => TAG.test(tag)) ? [...new Set(tags)] : null;
}

export function trainable(model: Model): boolean {
  return FULL_WEIGHTS.has(model.kind);
}

export function origin(model: Model, models: readonly Model[]): string {
  const parent = models.find((other) => other.id === model.parent_id);
  if (parent) return `${parent.name} v${parent.version}`;
  return model.base_model ?? "unknown";
}
