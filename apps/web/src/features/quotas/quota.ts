import type { Quota, QuotaLimits, QuotaUsage, Usage } from "@/lib/api/types";
import { bytes } from "@/lib/format";

export const GIB = 1024 ** 3;

export interface QuotaDraft {
  concurrent: string;
  gpuHours: string;
  storageGib: string;
  perMember: boolean;
}

export interface Meter {
  label: string;
  used: string;
  limit: string;
  fraction: number;
  reached: boolean;
}

export function draftOf(quota?: Quota): QuotaDraft {
  return {
    concurrent: quota?.max_concurrent_runs?.toString() ?? "",
    gpuHours: quota?.gpu_hours_per_month?.toString() ?? "",
    storageGib:
      quota?.storage_bytes == null ? "" : String(Number((quota.storage_bytes / GIB).toFixed(3))),
    perMember: quota?.per_member ?? false,
  };
}

/** The limits a draft sets, or null when a field is not a number; an empty field sets none. */
export function limitsOf(draft: QuotaDraft): QuotaLimits | null {
  const concurrent = parse(draft.concurrent, true);
  const gpuHours = parse(draft.gpuHours, false);
  const storageGib = parse(draft.storageGib, false);
  if (concurrent === undefined || gpuHours === undefined || storageGib === undefined) return null;
  return {
    max_concurrent_runs: concurrent,
    gpu_hours_per_month: gpuHours,
    storage_bytes: storageGib === null ? null : Math.round(storageGib * GIB),
    per_member: draft.perMember,
  };
}

export function limitSummary(quota: Quota): string {
  const parts = [
    quota.max_concurrent_runs != null && `${quota.max_concurrent_runs} concurrent runs`,
    quota.gpu_hours_per_month != null && `${quota.gpu_hours_per_month} GPU hours a month`,
    quota.storage_bytes != null && `${bytes(quota.storage_bytes)} of storage`,
  ].filter((part): part is string => Boolean(part));
  return parts.length ? parts.join(" · ") : "No limits";
}

export function meters(usage: QuotaUsage): Meter[] {
  const { quota, used } = usage;
  const result: Meter[] = [];
  if (quota.max_concurrent_runs != null) {
    result.push(meter("Concurrent runs", used.concurrent_runs, quota.max_concurrent_runs, String));
  }
  if (quota.gpu_hours_per_month != null) {
    result.push(meter("GPU hours this month", used.gpu_hours, quota.gpu_hours_per_month, hours));
  }
  if (quota.storage_bytes != null) {
    result.push(meter("Storage", used.storage_bytes, quota.storage_bytes, bytes));
  }
  return result;
}

export function hours(value: number): string {
  return value >= 10 ? value.toFixed(1) : value.toFixed(2);
}

export function usageSummary(used: Usage): string {
  return `${used.concurrent_runs} running · ${hours(used.gpu_hours)} GPU hours · ${bytes(used.storage_bytes)}`;
}

export function quotaLabel(quota: Pick<Quota, "kind" | "name" | "per_member">): string {
  if (quota.kind === "user") return `User ${quota.name}`;
  return `Group ${quota.name}${quota.per_member ? ", each member" : ""}`;
}

function meter(
  label: string,
  used: number,
  limit: number,
  format: (value: number) => string,
): Meter {
  return {
    label,
    used: format(used),
    limit: format(limit),
    fraction: limit > 0 ? used / limit : 1,
    reached: used >= limit,
  };
}

function parse(text: string, whole: boolean): number | null | undefined {
  const trimmed = text.trim();
  if (trimmed === "") return null;
  const pattern = whole ? /^\d+$/ : /^\d+(\.\d+)?$/;
  return pattern.test(trimmed) ? Number(trimmed) : undefined;
}
