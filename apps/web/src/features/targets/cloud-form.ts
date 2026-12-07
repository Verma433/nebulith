import type { CloudSettings } from "@/lib/api/types";
import {
  DEFAULT_WORK_DIR,
  MAX_CONCURRENT_RUNS,
  REMOTE_PATH,
  USER,
  wholeNumber,
} from "./form-rules";

export const PLUGIN_NAME = /^[a-z0-9][a-z0-9_.-]{0,63}$/;
export const DEFAULT_PROVIDER = "lambda-cloud";

export type CloudForm = {
  provider: string;
  options: string;
  user: string;
  python: string;
  workDir: string;
  maxRuns: string;
  idleMinutes: string;
  bootMinutes: string;
  maxHourlyPrice: string;
  maxHoursPerMonth: string;
};

export function emptyCloudForm(settings?: CloudSettings | null): CloudForm {
  const options = settings?.options ?? {};
  return {
    provider: settings?.provider ?? DEFAULT_PROVIDER,
    options: Object.keys(options).length ? JSON.stringify(options, null, 2) : "",
    user: settings?.user ?? "",
    python: settings?.python ?? "",
    workDir: settings?.work_dir ?? DEFAULT_WORK_DIR,
    maxRuns: String(settings?.max_concurrent_runs ?? 1),
    idleMinutes: String(settings?.idle_minutes ?? 15),
    bootMinutes: String(settings?.boot_minutes ?? 20),
    maxHourlyPrice: settings?.max_hourly_price?.toString() ?? "",
    maxHoursPerMonth: settings?.max_hours_per_month?.toString() ?? "",
  };
}

export function parseOptions(text: string): Record<string, unknown> | string {
  if (!text.trim()) return {};
  try {
    const value: unknown = JSON.parse(text);
    if (value && typeof value === "object" && !Array.isArray(value)) {
      return value as Record<string, unknown>;
    }
    return "Write the options as a JSON object.";
  } catch {
    return "Not valid JSON.";
  }
}

function positive(text: string): boolean {
  return text.trim() === "" || Number(text) > 0;
}

export function cloudProblems(form: CloudForm): Partial<Record<keyof CloudForm, string>> {
  const problems: Partial<Record<keyof CloudForm, string>> = {};
  if (!PLUGIN_NAME.test(form.provider)) problems.provider = "The name of a provider plugin.";
  const options = parseOptions(form.options);
  if (typeof options === "string") problems.options = options;
  if (form.user && !USER.test(form.user)) problems.user = "Not a valid login name.";
  if (form.python && !REMOTE_PATH.test(form.python))
    problems.python = "An absolute path or one starting with ~/.";
  if (!REMOTE_PATH.test(form.workDir))
    problems.workDir = "An absolute path or one starting with ~/.";
  if (!wholeNumber(form.maxRuns, 1, MAX_CONCURRENT_RUNS))
    problems.maxRuns = `1 to ${MAX_CONCURRENT_RUNS}.`;
  if (!wholeNumber(form.idleMinutes, 1, 1440)) problems.idleMinutes = "1 to 1440 minutes.";
  if (!wholeNumber(form.bootMinutes, 1, 240)) problems.bootMinutes = "1 to 240 minutes.";
  if (!positive(form.maxHourlyPrice)) problems.maxHourlyPrice = "A price above 0, or empty.";
  if (!positive(form.maxHoursPerMonth)) problems.maxHoursPerMonth = "Hours above 0, or empty.";
  return problems;
}

function optionalNumber(text: string): number | null {
  return text.trim() === "" ? null : Number(text);
}

export function toCloudSettings(form: CloudForm): CloudSettings {
  const options = parseOptions(form.options);
  return {
    provider: form.provider.trim(),
    options: typeof options === "string" ? {} : options,
    user: form.user.trim() || null,
    python: form.python.trim() || null,
    work_dir: form.workDir.trim(),
    max_concurrent_runs: Number(form.maxRuns),
    idle_minutes: Number(form.idleMinutes),
    boot_minutes: Number(form.bootMinutes),
    max_hourly_price: optionalNumber(form.maxHourlyPrice),
    max_hours_per_month: optionalNumber(form.maxHoursPerMonth),
  };
}

export function money(value: number): string {
  return `$${value.toFixed(2)}`;
}
