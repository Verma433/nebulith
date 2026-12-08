import type { DatasetInspection, ModelInspection, Spec } from "@/lib/api/types";
import { getAt, type Path } from "@/lib/spec/paths";
import { isRecord } from "@/lib/spec/schema";

export const SCHEMA_FIELDS: Record<string, { required: string[]; optional: string[] }> = {
  text: { required: ["text"], optional: [] },
  prompt_completion: { required: ["prompt", "completion"], optional: [] },
  instruction: { required: ["instruction", "output"], optional: ["input"] },
  chat: { required: ["messages"], optional: ["images", "audio", "videos"] },
  preference: { required: ["prompt", "chosen", "rejected"], optional: [] },
  unpaired_preference: { required: ["prompt", "completion", "label"], optional: [] },
  prompt: { required: ["prompt"], optional: [] },
  transcription: { required: ["audio", "text"], optional: [] },
};

export const SAMPLE_SIZES = [200, 1000, 5000, 20000] as const;

export function modelOf(spec: Spec): Record<string, unknown> | null {
  const model = spec.model;
  if (!isRecord(model)) return null;
  const filled = (key: string) =>
    typeof model[key] === "string" && String(model[key]).trim() !== "";
  switch (model.source) {
    case "hf":
      return filled("id") ? model : null;
    case "local":
      return filled("path") ? model : null;
    case "config":
      return model.config ? model : null;
    default:
      return null;
  }
}

export function datasetRequest(
  spec: Spec,
  path: Path,
  sampleRows: number,
): DatasetInspection | null {
  const source = getAt(spec, path);
  if (!isRecord(source) || typeof source.path !== "string" || !source.path.trim()) return null;
  if (typeof source.format !== "string") return null;
  const data = isRecord(spec.data) ? spec.data : {};
  const request: Record<string, unknown> = {
    source,
    sample_rows: sampleRows,
    preview_rows: 25,
    tokenizer: isRecord(spec.tokenizer) ? spec.tokenizer : {},
    preprocessing: isRecord(data.preprocessing) ? data.preprocessing : {},
  };
  if (typeof data.schema === "string") request.schema = data.schema;
  const model = modelOf(spec);
  if (model) request.model = model;
  return request as unknown as DatasetInspection;
}

export function modelRequest(spec: Spec): ModelInspection | null {
  const model = modelOf(spec);
  if (!model) return null;
  const tokenizer = isRecord(spec.tokenizer) ? spec.tokenizer : {};
  return { model, tokenizer } as unknown as ModelInspection;
}

export function mappedColumn(
  columns: Record<string, string>,
  field: string,
  available: readonly string[],
): string {
  return columns[field] ?? (available.includes(field) ? field : "");
}
