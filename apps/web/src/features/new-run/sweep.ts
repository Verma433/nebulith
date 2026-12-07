import type { SweepParameter, SweepPlan } from "@/lib/api/types";

export type SweepMethod = "grid" | "random";

export type SweepRow = {
  path: string;
  mode: "values" | "range";
  values: string;
  min: string;
  max: string;
  log: boolean;
  integer: boolean;
};

export const COMMON_PATHS = [
  "training.hyperparameters.learning_rate",
  "training.hyperparameters.per_device_batch_size",
  "training.hyperparameters.gradient_accumulation_steps",
  "training.hyperparameters.warmup_ratio",
  "training.hyperparameters.weight_decay",
  "training.hyperparameters.epochs",
  "training.hyperparameters.seed",
  "training.adapter.r",
  "training.adapter.alpha",
  "training.adapter.dropout",
  "data.preprocessing.max_seq_length",
];

export function emptyRow(): SweepRow {
  return {
    path: COMMON_PATHS[0] ?? "",
    mode: "values",
    values: "",
    min: "",
    max: "",
    log: false,
    integer: false,
  };
}

export function parseValue(text: string): string | number | boolean {
  const trimmed = text.trim();
  if (trimmed === "true" || trimmed === "false") return trimmed === "true";
  const number = Number(trimmed);
  return trimmed !== "" && Number.isFinite(number) ? number : trimmed;
}

export function parseValues(text: string): (string | number | boolean)[] {
  return text
    .split(",")
    .map((part) => part.trim())
    .filter((part) => part !== "")
    .map(parseValue);
}

export type PlanResult = { ok: true; plan: SweepPlan; size: number } | { ok: false; error: string };

export function buildPlan(
  method: SweepMethod,
  rows: SweepRow[],
  trials: string,
  seed: string,
): PlanResult {
  if (rows.length === 0) return { ok: false, error: "Add a field to sweep." };
  const parameters: SweepParameter[] = [];
  for (const row of rows) {
    const path = row.path.trim();
    if (!/^[a-z_][a-z0-9_]*(\.[a-z_][a-z0-9_]*)+$/.test(path)) {
      return { ok: false, error: `“${path || "(empty)"}” is not a spec field path.` };
    }
    if (row.mode === "values" || method === "grid") {
      const values = parseValues(row.values);
      if (values.length === 0) return { ok: false, error: `Give values for ${path}.` };
      parameters.push({ path, values, scale: "linear", integer: false });
      continue;
    }
    const min = Number(row.min);
    const max = Number(row.max);
    if (row.min.trim() === "" || row.max.trim() === "" || !(min < max)) {
      return { ok: false, error: `The range of ${path} needs a minimum below its maximum.` };
    }
    if (row.log && min <= 0) return { ok: false, error: `A log range of ${path} must be above 0.` };
    parameters.push({ path, min, max, scale: row.log ? "log" : "linear", integer: row.integer });
  }
  if (new Set(parameters.map((parameter) => parameter.path)).size !== parameters.length) {
    return { ok: false, error: "Each field can be swept once." };
  }
  const seedNumber = seed.trim() === "" ? 0 : Number(seed);
  if (!Number.isInteger(seedNumber) || seedNumber < 0) {
    return { ok: false, error: "The seed must be a whole number." };
  }
  if (method === "random") {
    const count = Number(trials);
    if (!Number.isInteger(count) || count < 1 || count > 1000) {
      return { ok: false, error: "Random sweeps need 1 to 1000 trials." };
    }
    return { ok: true, plan: { method, trials: count, seed: seedNumber, parameters }, size: count };
  }
  const size = parameters.reduce((total, parameter) => total * (parameter.values?.length ?? 0), 1);
  if (size > 1000) return { ok: false, error: `The grid has ${size} combinations; at most 1000.` };
  return { ok: true, plan: { method, seed: seedNumber, parameters }, size };
}
