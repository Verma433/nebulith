import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { useApi } from "@/features/connection/api-context";
import type { JsonSchema } from "@/lib/spec/schema";
import { unwrap } from "./client";
import { isTerminal, type Run, type Spec } from "./types";

export const keys = {
  health: ["health"] as const,
  schema: ["schema"] as const,
  runs: ["runs"] as const,
  run: (id: string) => ["runs", id] as const,
  logs: (id: string) => ["runs", id, "logs"] as const,
  targets: ["targets"] as const,
  hardware: (name: string) => ["targets", name, "hardware"] as const,
  validation: (spec: string) => ["validation", spec] as const,
};

const ACTIVE_POLL_MS = 2000;
const IDLE_POLL_MS = 15000;
const VALIDATE_DEBOUNCE_MS = 350;
export const LOG_TAIL_BYTES = 2 * 1024 * 1024;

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

export function useCancelRun(id: string) {
  const { client } = useApi();
  const queries = useQueryClient();
  return useMutation({
    mutationFn: () =>
      unwrap(client.POST("/api/v1/runs/{run_id}/cancel", { params: { path: { run_id: id } } })),
    onSuccess: (run: Run) => {
      queries.setQueryData(
        keys.run(id),
        (current: object | undefined) => current && { ...current, ...run },
      );
      void queries.invalidateQueries({ queryKey: keys.runs });
    },
  });
}

export function useSubmitRun() {
  const { client } = useApi();
  const queries = useQueryClient();
  return useMutation({
    mutationFn: ({ spec, target }: { spec: Spec; target: string }) =>
      unwrap(client.POST("/api/v1/runs", { body: { spec, target } })),
    onSuccess: () => void queries.invalidateQueries({ queryKey: keys.runs }),
  });
}

export function useTargets() {
  const { client } = useApi();
  return useQuery({
    queryKey: keys.targets,
    queryFn: () => unwrap(client.GET("/api/v1/targets")),
    refetchInterval: IDLE_POLL_MS,
  });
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

function useDebounced<T>(value: T, delay: number): T {
  const [current, setCurrent] = useState(value);
  useEffect(() => {
    const timer = setTimeout(() => setCurrent(value), delay);
    return () => clearTimeout(timer);
  }, [value, delay]);
  return current;
}
