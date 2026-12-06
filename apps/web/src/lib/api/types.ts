import type { Readable } from "openapi-typescript-helpers";
import type { components } from "./schema";

type Schemas = { [Name in keyof components["schemas"]]: Readable<components["schemas"][Name]> };

export type Run = Schemas["RunOut"];
export type RunDetail = Schemas["RunDetail"];
export type RunStatus = Schemas["RunStatus"];
export type RunEvent = Schemas["Event"];
export type EventType = Schemas["EventType"];
export type Target = Schemas["TargetOut"];
export type Hardware = Schemas["HardwareSnapshot"];
export type Estimate = Schemas["EstimateReport"];
export type Advice = Schemas["AdviceItem"];
export type Issue = Schemas["Issue"];
export type ValidationReport = Schemas["ValidationReport"];
export type LogTail = Schemas["LogTail"];
export type Health = Schemas["Health"];

export type Spec = Record<string, unknown>;

export const TERMINAL_STATUSES: ReadonlySet<RunStatus> = new Set([
  "succeeded",
  "failed",
  "cancelled",
]);

export function isTerminal(status: RunStatus): boolean {
  return TERMINAL_STATUSES.has(status);
}

export type StreamMessage =
  | { type: "update"; run: Run; events: RunEvent[] }
  | { type: "end"; run: Run };
