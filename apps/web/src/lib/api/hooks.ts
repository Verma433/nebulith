import {
  keepPreviousData,
  useMutation,
  useQueries,
  useQuery,
  useQueryClient,
} from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { useApi } from "@/features/connection/api-context";
import type { JsonSchema } from "@/lib/spec/schema";
import { unwrap } from "./client";
import {
  type DatasetInspection,
  type FileScope,
  isTerminal,
  type ModelInspection,
  type ModelUpdate,
  type NewTarget,
  type Preset,
  type Run,
  type RunDetail,
  type RunEvent,
  type RunParent,
  type Spec,
  type SweepPlan,
  type Target,
  type TargetUpdate,
  type TorchVariant,
} from "./types";

export const keys = {
  health: ["health"] as const,
  schema: ["schema"] as const,
  runs: ["runs"] as const,
  projects: ["projects"] as const,
  project: (name: string) => ["projects", name] as const,
  presets: ["presets"] as const,
  models: ["models"] as const,
  run: (id: string) => ["runs", id] as const,
  logs: (id: string) => ["runs", id, "logs"] as const,
  events: (id: string) => ["runs", id, "events"] as const,
  checkpoints: (id: string) => ["runs", id, "checkpoints"] as const,
  targets: ["targets"] as const,
  hardware: (name: string) => ["targets", name, "hardware"] as const,
  plugins: (name: string) => ["targets", name, "plugins"] as const,
  engine: (name: string) => ["targets", name, "engine"] as const,
  validation: (spec: string) => ["validation", spec] as const,
  files: (target: string, path: string | null) => ["targets", target, "files", path] as const,
  dataset: (target: string, request: string | null) =>
    ["targets", target, "datasets", request] as const,
  model: (target: string, request: string | null) =>
    ["targets", target, "models", request] as const,
};

const ACTIVE_POLL_MS = 2000;
const IDLE_POLL_MS = 15000;
const VALIDATE_DEBOUNCE_MS = 350;
const MODEL_DEBOUNCE_MS = 700;
export const LOG_TAIL_BYTES = 2 * 1024 * 1024;
const EVENT_PAGE = 10_000;

export function useHealth() {
  const { client } = useApi();
  return useQuery({
    queryKey: keys.health,
    queryFn: () => unwrap(client.GET("/api/v1/health")),
    refetchInterval: 30000,
  });
}

export function useSpecSchema() {
  const { client } = useApi();
  return useQuery({
    queryKey: keys.schema,
    queryFn: async () => (await unwrap(client.GET("/api/v1/specs/schema"))) as JsonSchema,
    staleTime: Number.POSITIVE_INFINITY,
  });
}

export function useRuns() {
  const { client } = useApi();
  return useQuery({
    queryKey: keys.runs,
    queryFn: () => unwrap(client.GET("/api/v1/runs")),
    refetchInterval: (query) =>
      query.state.data?.some((run) => !isTerminal(run.status)) ? ACTIVE_POLL_MS : IDLE_POLL_MS,
  });
}

export function useRun(id: string) {
  const { client } = useApi();
  return useQuery({
    queryKey: keys.run(id),
    queryFn: () =>
      unwrap(client.GET("/api/v1/runs/{run_id}", { params: { path: { run_id: id } } })),
  });
}

export function useLogs(id: string, live: boolean) {
  const { client } = useApi();
  return useQuery({
    queryKey: keys.logs(id),
    queryFn: () =>
      unwrap(
        client.GET("/api/v1/runs/{run_id}/logs", {
          params: { path: { run_id: id }, query: { tail_bytes: LOG_TAIL_BYTES } },
        }),
      ),
    refetchInterval: live ? ACTIVE_POLL_MS : false,
  });
}

type RunAction = "cancel" | "pause" | "resume";

function useRunAction(id: string, action: RunAction) {
  const { client } = useApi();
  const queries = useQueryClient();
  return useMutation({
    mutationFn: () =>
      unwrap(client.POST(`/api/v1/runs/{run_id}/${action}`, { params: { path: { run_id: id } } })),
    onSuccess: (run: Run) => {
      queries.setQueryData(
        keys.run(id),
        (current: object | undefined) => current && { ...current, ...run },
      );
      void queries.invalidateQueries({ queryKey: keys.runs });
    },
  });
}

export function useCancelRun(id: string) {
  return useRunAction(id, "cancel");
}

export function usePrioritizeRun(id: string) {
  const { client } = useApi();
  const queries = useQueryClient();
  return useMutation({
    mutationFn: (priority: number) =>
      unwrap(
        client.PATCH("/api/v1/runs/{run_id}", {
          params: { path: { run_id: id } },
          body: { priority },
        }),
      ),
    onSuccess: (run: Run) => {
      queries.setQueryData(
        keys.run(id),
        (current: object | undefined) => current && { ...current, ...run },
      );
      void queries.invalidateQueries({ queryKey: keys.runs });
    },
  });
}

export function usePauseRun(id: string) {
  return useRunAction(id, "pause");
}

export function useResumeRun(id: string) {
  return useRunAction(id, "resume");
}

export function useReproduceRun(id: string) {
  const { client } = useApi();
  const queries = useQueryClient();
  return useMutation({
    mutationFn: () =>
      unwrap(client.POST("/api/v1/runs/{run_id}/reproduce", { params: { path: { run_id: id } } })),
    onSuccess: () => void queries.invalidateQueries({ queryKey: keys.runs }),
  });
}

export function useRestartRun(id: string) {
  const { client } = useApi();
  const queries = useQueryClient();
  return useMutation({
    mutationFn: () =>
      unwrap(client.POST("/api/v1/runs/{run_id}/restart", { params: { path: { run_id: id } } })),
    onSuccess: () => void queries.invalidateQueries({ queryKey: keys.runs }),
  });
}

export function useFreeSpace(id: string) {
  const { client } = useApi();
  const queries = useQueryClient();
  return useMutation({
    mutationFn: (scope: FileScope) =>
      unwrap(
        client.POST("/api/v1/runs/{run_id}/free-space", {
          params: { path: { run_id: id } },
          body: { scope },
        }),
      ),
    onSuccess: (result) => {
      queries.setQueryData(
        keys.run(id),
        (current: object | undefined) => current && { ...current, ...result.run },
      );
      void queries.invalidateQueries({ queryKey: keys.runs });
      void queries.invalidateQueries({ queryKey: keys.models });
      void queries.invalidateQueries({ queryKey: keys.checkpoints(id) });
      void queries.invalidateQueries({ queryKey: ["usage"] });
    },
  });
}

export function useCheckpoints(id: string, revision: number) {
  const { client } = useApi();
  return useQuery({
    queryKey: [...keys.checkpoints(id), revision],
    queryFn: () =>
      unwrap(client.GET("/api/v1/runs/{run_id}/checkpoints", { params: { path: { run_id: id } } })),
    placeholderData: keepPreviousData,
  });
}

export function useSubmitRun() {
  const { client } = useApi();
  const queries = useQueryClient();
  return useMutation({
    mutationFn: ({
      spec,
      target,
      parent,
      priority = 0,
    }: {
      spec: Spec;
      target: string;
      parent?: RunParent | null;
      priority?: number;
    }) =>
      unwrap(
        client.POST("/api/v1/runs", { body: { spec, target, parent: parent ?? null, priority } }),
      ),
    onSuccess: () => {
      void queries.invalidateQueries({ queryKey: keys.runs });
      void queries.invalidateQueries({ queryKey: keys.projects });
    },
  });
}

type SweepVariables = { spec: Spec; target: string; plan: SweepPlan; name?: string | null };

export function usePreviewSweep() {
  const { client } = useApi();
  return useMutation({
    mutationFn: ({ spec, target, plan, name }: SweepVariables) =>
      unwrap(
        client.POST("/api/v1/sweeps/preview", {
          body: { spec, target, plan, name: name ?? null, priority: 0 },
        }),
      ),
  });
}

export function useSubmitSweep() {
  const { client } = useApi();
  const queries = useQueryClient();
  return useMutation({
    mutationFn: ({
      spec,
      target,
      plan,
      name,
      priority = 0,
    }: SweepVariables & { priority?: number }) =>
      unwrap(
        client.POST("/api/v1/sweeps", {
          body: { spec, target, plan, name: name ?? null, priority },
        }),
      ),
    onSuccess: () => {
      void queries.invalidateQueries({ queryKey: keys.runs });
      void queries.invalidateQueries({ queryKey: keys.projects });
    },
  });
}

export function useProjects() {
  const { client } = useApi();
  return useQuery({
    queryKey: keys.projects,
    queryFn: () => unwrap(client.GET("/api/v1/projects")),
  });
}

export function useProject(name: string) {
  const { client } = useApi();
  return useQuery({
    queryKey: keys.project(name),
    queryFn: () => unwrap(client.GET("/api/v1/projects/{name}", { params: { path: { name } } })),
  });
}

export function useProjectLineage(name: string) {
  const { client } = useApi();
  return useQuery({
    queryKey: [...keys.project(name), "lineage"],
    queryFn: () =>
      unwrap(client.GET("/api/v1/projects/{name}/lineage", { params: { path: { name } } })),
  });
}

export function useExportProject(name: string) {
  const { client } = useApi();
  return useMutation({
    mutationFn: async () => {
      const blob = await unwrap(
        client.GET("/api/v1/projects/{name}/bundle", {
          params: { path: { name } },
          parseAs: "blob",
        }),
      );
      return blob as Blob;
    },
  });
}

export function useImportProject() {
  const { client } = useApi();
  const queries = useQueryClient();
  return useMutation({
    mutationFn: ({ file, name }: { file: File; name?: string }) =>
      unwrap(
        client.POST("/api/v1/projects/import", {
          params: { query: name ? { name } : {} },
          body: file as unknown as string,
          bodySerializer: (body: unknown) => body as BodyInit,
          headers: { "Content-Type": "application/zip" },
        }),
      ),
    onSuccess: () => void queries.invalidateQueries({ queryKey: keys.projects }),
  });
}

export function useCreateProject() {
  const { client } = useApi();
  const queries = useQueryClient();
  return useMutation({
    mutationFn: (body: { name: string; description: string }) =>
      unwrap(client.POST("/api/v1/projects", { body })),
    onSuccess: () => void queries.invalidateQueries({ queryKey: keys.projects }),
  });
}

export function useUpdateProject(name: string) {
  const { client } = useApi();
  const queries = useQueryClient();
  return useMutation({
    mutationFn: (description: string) =>
      unwrap(
        client.PATCH("/api/v1/projects/{name}", {
          params: { path: { name } },
          body: { description },
        }),
      ),
    onSuccess: () => void queries.invalidateQueries({ queryKey: keys.projects }),
  });
}

export function useDeleteProject(name: string) {
  const { client } = useApi();
  const queries = useQueryClient();
  return useMutation({
    mutationFn: () =>
      unwrap(client.DELETE("/api/v1/projects/{name}", { params: { path: { name } } })),
    onSuccess: () => void queries.invalidateQueries({ queryKey: keys.projects }),
  });
}

export function usePresets() {
  const { client } = useApi();
  return useQuery({
    queryKey: keys.presets,
    queryFn: () => unwrap(client.GET("/api/v1/presets")),
  });
}

export interface PresetDraft {
  name: string;
  description: string;
  project: string | null;
  spec: Spec | string;
}

export function useSavePreset() {
  const { client } = useApi();
  const queries = useQueryClient();
  return useMutation({
    mutationFn: ({ id, body }: { id?: string; body: PresetDraft }): Promise<Preset> =>
      id
        ? unwrap(
            client.PUT("/api/v1/presets/{preset_id}", {
              params: { path: { preset_id: id } },
              body,
            }),
          )
        : unwrap(client.POST("/api/v1/presets", { body })),
    onSuccess: () => {
      void queries.invalidateQueries({ queryKey: keys.presets });
      void queries.invalidateQueries({ queryKey: keys.projects });
    },
  });
}

export function useDeletePreset() {
  const { client } = useApi();
  const queries = useQueryClient();
  return useMutation({
    mutationFn: (id: string) =>
      unwrap(client.DELETE("/api/v1/presets/{preset_id}", { params: { path: { preset_id: id } } })),
    onSuccess: () => {
      void queries.invalidateQueries({ queryKey: keys.presets });
      void queries.invalidateQueries({ queryKey: keys.projects });
    },
  });
}

export function useUnloadPlayground(target: string) {
  const { client } = useApi();
  return useMutation({
    mutationFn: () =>
      unwrap(
        client.POST("/api/v1/targets/{name}/playground/unload", {
          params: { path: { name: target } },
        }),
      ),
  });
}

export function useTargets() {
  const { client } = useApi();
  return useQuery({
    queryKey: keys.targets,
    queryFn: () => unwrap(client.GET("/api/v1/targets")),
    refetchInterval: (query) =>
      query.state.data?.some(
        (target: Target) => target.state === "connecting" || target.state === "provisioning",
      )
        ? ACTIVE_POLL_MS
        : IDLE_POLL_MS,
  });
}

function useTargetMutation<Input>(request: (input: Input) => Promise<unknown>) {
  const queries = useQueryClient();
  return useMutation({
    mutationFn: request,
    onSettled: () => void queries.invalidateQueries({ queryKey: keys.targets }),
  });
}

export function useAddTarget() {
  const { client } = useApi();
  return useTargetMutation((body: NewTarget) => unwrap(client.POST("/api/v1/targets", { body })));
}

export function useUpdateTarget(name: string) {
  const { client } = useApi();
  return useTargetMutation((body: TargetUpdate) =>
    unwrap(client.PUT("/api/v1/targets/{name}", { params: { path: { name } }, body })),
  );
}

export function useTerminateTarget(name: string) {
  const { client } = useApi();
  return useTargetMutation(() =>
    unwrap(client.POST("/api/v1/targets/{name}/terminate", { params: { path: { name } } })),
  );
}

export function useRemoveTarget(name: string) {
  const { client } = useApi();
  return useTargetMutation(() =>
    unwrap(client.DELETE("/api/v1/targets/{name}", { params: { path: { name } } })),
  );
}

export function useReconnectTarget(name: string) {
  const { client } = useApi();
  return useTargetMutation(() =>
    unwrap(client.POST("/api/v1/targets/{name}/connect", { params: { path: { name } } })),
  );
}

export function useTrustTarget(name: string) {
  const { client } = useApi();
  return useTargetMutation((fingerprint: string) =>
    unwrap(
      client.POST("/api/v1/targets/{name}/trust", {
        params: { path: { name } },
        body: { fingerprint },
      }),
    ),
  );
}

export function useHardware(name: string, enabled = true) {
  const { client } = useApi();
  return useQuery({
    queryKey: keys.hardware(name),
    queryFn: () =>
      unwrap(client.GET("/api/v1/targets/{name}/hardware", { params: { path: { name } } })),
    enabled,
    staleTime: 60000,
  });
}

export function usePlugins(name: string, enabled = true) {
  const { client } = useApi();
  return useQuery({
    queryKey: keys.plugins(name),
    queryFn: () =>
      unwrap(client.GET("/api/v1/targets/{name}/plugins", { params: { path: { name } } })),
    enabled,
    staleTime: 60000,
  });
}

const INSTALL_POLL_MS = 1500;

export function useEngine(name: string, enabled = true) {
  const { client } = useApi();
  return useQuery({
    queryKey: keys.engine(name),
    queryFn: () =>
      unwrap(client.GET("/api/v1/targets/{name}/engine", { params: { path: { name } } })),
    enabled,
    staleTime: 60000,
    refetchInterval: (query) =>
      query.state.data?.install?.state === "running" ? INSTALL_POLL_MS : false,
  });
}

export function useInstallEngine(name: string) {
  const { client } = useApi();
  const queries = useQueryClient();
  return useMutation({
    mutationFn: (variant: TorchVariant | null) =>
      unwrap(
        client.POST("/api/v1/targets/{name}/engine/install", {
          params: { path: { name } },
          body: { variant },
        }),
      ),
    onSuccess: () => void queries.invalidateQueries({ queryKey: keys.engine(name) }),
  });
}

export function useEstimate() {
  const { client } = useApi();
  return useMutation({
    mutationFn: ({ spec, target }: { spec: Spec; target: string }) =>
      unwrap(
        client.POST("/api/v1/targets/{name}/estimate", {
          params: { path: { name: target } },
          body: { spec },
        }),
      ),
  });
}

export function useValidation(spec: Spec) {
  const { client } = useApi();
  const serialized = useDebounced(JSON.stringify(spec), VALIDATE_DEBOUNCE_MS);
  const query = useQuery({
    queryKey: keys.validation(serialized),
    queryFn: () =>
      unwrap(
        client.POST("/api/v1/specs/validate", { body: { spec: JSON.parse(serialized) as Spec } }),
      ),
    placeholderData: keepPreviousData,
    staleTime: Number.POSITIVE_INFINITY,
  });
  const settled = serialized === JSON.stringify(spec) && !query.isFetching;
  return { ...query, settled };
}

export function useDirectory(target: string, path: string | null) {
  const { client } = useApi();
  return useQuery({
    queryKey: keys.files(target, path),
    queryFn: () =>
      unwrap(
        client.GET("/api/v1/targets/{name}/files", {
          params: { path: { name: target }, query: path ? { path } : {} },
        }),
      ),
    placeholderData: keepPreviousData,
  });
}

export function useDatasetReport(target: string, request: DatasetInspection | null) {
  const { client } = useApi();
  const serialized = request ? JSON.stringify(request) : null;
  return useQuery({
    queryKey: keys.dataset(target, serialized),
    queryFn: () =>
      unwrap(
        client.POST("/api/v1/targets/{name}/datasets/inspect", {
          params: { path: { name: target } },
          body: JSON.parse(serialized ?? "null") as DatasetInspection,
        }),
      ),
    enabled: serialized != null,
    placeholderData: keepPreviousData,
    staleTime: Number.POSITIVE_INFINITY,
  });
}

export function useModelReport(target: string, request: ModelInspection | null) {
  const { client } = useApi();
  const serialized = useDebounced(request ? JSON.stringify(request) : null, MODEL_DEBOUNCE_MS);
  return useQuery({
    queryKey: keys.model(target, serialized),
    queryFn: () =>
      unwrap(
        client.POST("/api/v1/targets/{name}/models/inspect", {
          params: { path: { name: target } },
          body: JSON.parse(serialized ?? "null") as ModelInspection,
        }),
      ),
    enabled: serialized != null,
    placeholderData: keepPreviousData,
    staleTime: 5 * 60_000,
  });
}

function useDebounced<T>(value: T, delay: number): T {
  const [current, setCurrent] = useState(value);
  useEffect(() => {
    const timer = setTimeout(() => setCurrent(value), delay);
    return () => clearTimeout(timer);
  }, [value, delay]);
  return current;
}

export function useComparedRuns(ids: readonly string[]) {
  const { client } = useApi();
  return useQueries({
    queries: ids.map((id) => ({
      queryKey: keys.events(id),
      queryFn: async () => {
        const path = { run_id: id };
        const run = await unwrap(client.GET("/api/v1/runs/{run_id}", { params: { path } }));
        const events: RunEvent[] = [];
        for (;;) {
          const page = await unwrap(
            client.GET("/api/v1/runs/{run_id}/events", {
              params: {
                path,
                query: { after_seq: events.at(-1)?.seq ?? 0, limit: EVENT_PAGE },
              },
            }),
          );
          events.push(...page);
          if (page.length < EVENT_PAGE) break;
        }
        return { run, events };
      },
      refetchInterval: (query: { state: { data?: ComparedRunData } }) =>
        query.state.data && !isTerminal(query.state.data.run.status) ? IDLE_POLL_MS : false,
    })),
    combine: combineCompared,
  });
}

type ComparedRunData = { run: RunDetail; events: RunEvent[] };

function combineCompared(
  results: { data?: ComparedRunData; isPending: boolean; error: Error | null }[],
) {
  return {
    data: results.flatMap((result) => (result.data ? [result.data] : [])),
    pending: results.some((result) => result.isPending),
    error: results.find((result) => result.error)?.error ?? null,
  };
}

export function useModels() {
  const { client } = useApi();
  return useQuery({
    queryKey: keys.models,
    queryFn: () => unwrap(client.GET("/api/v1/models")),
  });
}

export function useUpdateModel(id: string) {
  const { client } = useApi();
  const queries = useQueryClient();
  return useMutation({
    mutationFn: (body: ModelUpdate) =>
      unwrap(
        client.PATCH("/api/v1/models/{model_id}", { params: { path: { model_id: id } }, body }),
      ),
    onSuccess: () => void queries.invalidateQueries({ queryKey: keys.models }),
  });
}

export function useDeleteModel(id: string) {
  const { client } = useApi();
  const queries = useQueryClient();
  return useMutation({
    mutationFn: () =>
      unwrap(client.DELETE("/api/v1/models/{model_id}", { params: { path: { model_id: id } } })),
    onSuccess: () => void queries.invalidateQueries({ queryKey: keys.models }),
  });
}
