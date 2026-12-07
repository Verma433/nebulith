import type { Readable } from "openapi-typescript-helpers";
import type { components } from "./schema";

type Schemas = { [Name in keyof components["schemas"]]: Readable<components["schemas"][Name]> };

export type Run = Schemas["RunOut"];
export type Model = Schemas["ModelOut"];
export type ModelUpdate = Schemas["ModelUpdate"];
export type RunDetail = Schemas["RunDetail"];
export type RunStatus = Schemas["RunStatus"];
export type RunEvent = Schemas["Event"];
export type EventType = Schemas["EventType"];
export type Target = Schemas["TargetOut"];
export type TargetState = Schemas["TargetState"];
export type SshSettings = Schemas["SshSettings"];
export type CloudSettings = Schemas["CloudSettings"];
export type CloudStatus = Schemas["CloudStatus"];
export type TargetUpdate = Schemas["TargetUpdate"];
export type NewTarget = components["schemas"]["TargetIn"];
export type Hardware = Schemas["HardwareSnapshot"];
export type Estimate = Schemas["EstimateReport"];
export type Throughput = Schemas["ThroughputReport"];
export type Advice = Schemas["AdviceItem"];
export type Issue = Schemas["Issue"];
export type ValidationReport = Schemas["ValidationReport"];
export type LogTail = Schemas["LogTail"];
export type Health = Schemas["Health"];
export type DirectoryListing = Schemas["DirectoryListing"];
export type DirectoryEntry = Schemas["DirectoryEntry"];
export type DatasetReport = Schemas["DatasetReport"];
export type DatasetSample = Schemas["DatasetSample"];
export type SampleView = Schemas["SampleView"];
export type TokenStats = Schemas["TokenStats"];
export type ColumnProfile = Schemas["ColumnProfile"];
export type Finding = Schemas["Finding"];
export type ModelReport = Schemas["ModelReport"];
export type Checkpoint = Schemas["CheckpointInfo"];
export type RunParent = Schemas["RunParent"];
export type RunRelation = Schemas["RunRelation"];
export type ChatMessage = Schemas["ChatMessage"];
export type GenerationSettings = Schemas["GenerationSettings"];
export type Project = Schemas["ProjectOut"];
export type ProjectDetail = Schemas["ProjectDetail"];
export type Lineage = Schemas["Lineage"];
export type LineageNode = Schemas["LineageNode"];
export type LineageEdge = Schemas["LineageEdge"];
export type ProjectDataset = Schemas["ProjectDataset"];
export type ProjectModel = Schemas["ProjectModel"];
export type Preset = Schemas["PresetOut"];
export type Provenance = Schemas["Provenance"];
export type DatasetDigest = Schemas["DatasetDigest"];
export type EngineStatus = Schemas["EngineStatus"];
export type InstalledPlugin = Schemas["InstalledPlugin"];
export type EngineInstall = Schemas["EngineInstall"];
export type TorchVariant = Schemas["TorchVariant"];
export type GenerationRequest = components["schemas"]["GenerationRequest"];
export type DatasetInspection = components["schemas"]["DatasetInspection"];
export type ModelInspection = components["schemas"]["ModelInspection"];
export type SessionInfo = Schemas["SessionOut"];
export type SignInProvider = Schemas["ProviderOut"];
export type SessionUser = Schemas["SessionUser"];
export type Role = Schemas["Role"];
export type ProjectRole = Schemas["ProjectRole"];
export type User = Schemas["UserOut"];
export type NewUser = components["schemas"]["UserIn"];
export type UserUpdate = components["schemas"]["UserUpdate"];
export type Group = Schemas["GroupOut"];
export type NewGroup = components["schemas"]["GroupIn"];
export type GroupUpdate = components["schemas"]["GroupUpdate"];
export type ProjectMember = Schemas["ProjectMember"];
export type MemberKind = Schemas["MemberKind"];
export type TargetAccess = Schemas["TargetAccess"];
export type ApiToken = Schemas["ApiTokenOut"];
export type CreatedApiToken = Schemas["ApiTokenCreated"];
export type NewApiToken = components["schemas"]["ApiTokenIn"];
export type AuditEvent = Schemas["AuditEventOut"];
export type AuditVerification = Schemas["AuditVerification"];
export type Quota = Schemas["QuotaOut"];
export type QuotaLimits = components["schemas"]["QuotaIn"];
export type AccountUsage = Schemas["AccountUsage"];
export type QuotaUsage = Schemas["QuotaUsage"];
export type Usage = Schemas["Usage"];
export type FileScope = Schemas["FileScope"];
export type FreeSpaceResult = Schemas["FreeSpaceResult"];

export type Spec = Record<string, unknown>;

export const TERMINAL_STATUSES: ReadonlySet<RunStatus> = new Set([
  "succeeded",
  "failed",
  "cancelled",
]);

export function isTerminal(status: RunStatus): boolean {
  return TERMINAL_STATUSES.has(status);
}

export interface GenerationChunk {
  type: "queued" | "loading" | "started" | "text" | "done" | "error";
  text?: string;
  position?: number;
  prompt_tokens?: number;
  load_seconds?: number;
  completion_tokens?: number;
  seconds?: number;
  finish_reason?: "stop" | "length" | "cancelled";
  message?: string;
}

export interface GpuSample {
  index: number;
  name: string;
  utilization?: number | null;
  memory_used_bytes?: number | null;
  memory_total_bytes?: number | null;
  temperature?: number | null;
  power_watts?: number | null;
  power_limit_watts?: number | null;
}

export interface SystemSample {
  gpus: GpuSample[];
  cpu_percent?: number | null;
  memory_used_bytes?: number | null;
  memory_total_bytes?: number | null;
}

export type StreamMessage =
  | { type: "update"; run: Run; events: RunEvent[] }
  | { type: "end"; run: Run };
export type SweepPlan = Schemas["SweepPlan"];
export type SweepParameter = Schemas["SweepParameter"];
export type SweepPreview = Schemas["SweepPreview"];
export type SweepOut = Schemas["SweepOut"];
