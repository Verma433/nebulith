import { useInfiniteQuery, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useApi } from "@/features/connection/api-context";
import { unwrap } from "./client";
import { keys } from "./hooks";
import type {
  AuditEvent,
  MemberKind,
  NewApiToken,
  NewGroup,
  NewUser,
  ProjectMember,
  QuotaLimits,
  TargetAccess,
  UserUpdate,
} from "./types";

export const accountKeys = {
  session: ["session"] as const,
  tokens: ["auth", "tokens"] as const,
  users: ["users"] as const,
  groups: ["groups"] as const,
  members: (project: string) => ["projects", project, "members"] as const,
  audit: (filters: AuditFilters) => ["audit", filters] as const,
  quotas: ["quotas"] as const,
  usage: (username: string | null) => ["usage", username] as const,
};

export interface AuditFilters {
  actor?: string;
  action?: string;
}

const AUDIT_PAGE = 100;

export function useSession() {
  const { client } = useApi();
  return useQuery({
    queryKey: accountKeys.session,
    queryFn: () => unwrap(client.GET("/api/v1/auth/session")),
    staleTime: 60_000,
  });
}

export function useSignOut() {
  const { client } = useApi();
  return useMutation({ mutationFn: () => unwrap(client.POST("/api/v1/auth/logout")) });
}

export function useChangePassword() {
  const { client } = useApi();
  return useMutation({
    mutationFn: (body: { current: string; new: string }) =>
      unwrap(client.POST("/api/v1/auth/password", { body })),
  });
}

export function useApiTokens() {
  const { client } = useApi();
  return useQuery({
    queryKey: accountKeys.tokens,
    queryFn: () => unwrap(client.GET("/api/v1/auth/tokens")),
  });
}

export function useCreateApiToken() {
  const { client } = useApi();
  const queries = useQueryClient();
  return useMutation({
    mutationFn: (body: NewApiToken) => unwrap(client.POST("/api/v1/auth/tokens", { body })),
    onSuccess: () => void queries.invalidateQueries({ queryKey: accountKeys.tokens }),
  });
}

export function useRevokeApiToken() {
  const { client } = useApi();
  const queries = useQueryClient();
  return useMutation({
    mutationFn: (id: string) =>
      unwrap(
        client.DELETE("/api/v1/auth/tokens/{token_id}", { params: { path: { token_id: id } } }),
      ),
    onSuccess: () => void queries.invalidateQueries({ queryKey: accountKeys.tokens }),
  });
}

export function useUsers(enabled = true) {
  const { client } = useApi();
  return useQuery({
    queryKey: accountKeys.users,
    queryFn: () => unwrap(client.GET("/api/v1/users")),
    enabled,
  });
}

export function useCreateUser() {
  const { client } = useApi();
  const queries = useQueryClient();
  return useMutation({
    mutationFn: (body: NewUser) => unwrap(client.POST("/api/v1/users", { body })),
    onSuccess: () => void queries.invalidateQueries({ queryKey: accountKeys.users }),
  });
}

export function useUpdateUser(username: string) {
  const { client } = useApi();
  const queries = useQueryClient();
  return useMutation({
    mutationFn: (body: UserUpdate) =>
      unwrap(client.PATCH("/api/v1/users/{username}", { params: { path: { username } }, body })),
    onSuccess: () => void queries.invalidateQueries({ queryKey: accountKeys.users }),
  });
}

export function useGroups(enabled = true) {
  const { client } = useApi();
  return useQuery({
    queryKey: accountKeys.groups,
    queryFn: () => unwrap(client.GET("/api/v1/groups")),
    enabled,
  });
}

function useGroupMutation<Input>(request: (input: Input) => Promise<unknown>) {
  const queries = useQueryClient();
  return useMutation({
    mutationFn: request,
    onSuccess: () => {
      void queries.invalidateQueries({ queryKey: accountKeys.groups });
      void queries.invalidateQueries({ queryKey: accountKeys.users });
    },
  });
}

export function useCreateGroup() {
  const { client } = useApi();
  return useGroupMutation((body: NewGroup) => unwrap(client.POST("/api/v1/groups", { body })));
}

export function useUpdateGroup(name: string) {
  const { client } = useApi();
  return useGroupMutation((members: string[]) =>
    unwrap(
      client.PATCH("/api/v1/groups/{name}", { params: { path: { name } }, body: { members } }),
    ),
  );
}

export function useDeleteGroup(name: string) {
  const { client } = useApi();
  return useGroupMutation(() =>
    unwrap(client.DELETE("/api/v1/groups/{name}", { params: { path: { name } } })),
  );
}

export function useProjectMembers(project: string, enabled = true) {
  const { client } = useApi();
  return useQuery({
    queryKey: accountKeys.members(project),
    queryFn: () =>
      unwrap(
        client.GET("/api/v1/projects/{name}/members", { params: { path: { name: project } } }),
      ),
    enabled,
  });
}

export function useSetProjectMember(project: string) {
  const { client } = useApi();
  const queries = useQueryClient();
  return useMutation({
    mutationFn: (body: ProjectMember) =>
      unwrap(
        client.PUT("/api/v1/projects/{name}/members", {
          params: { path: { name: project } },
          body,
        }),
      ),
    onSuccess: () => void queries.invalidateQueries({ queryKey: accountKeys.members(project) }),
  });
}

export function useRemoveProjectMember(project: string) {
  const { client } = useApi();
  const queries = useQueryClient();
  return useMutation({
    mutationFn: ({ kind, name }: { kind: MemberKind; name: string }) =>
      unwrap(
        client.DELETE("/api/v1/projects/{name}/members/{kind}/{member}", {
          params: { path: { name: project, kind, member: name } },
        }),
      ),
    onSuccess: () => void queries.invalidateQueries({ queryKey: accountKeys.members(project) }),
  });
}

export function useShareTarget(name: string) {
  const { client } = useApi();
  const queries = useQueryClient();
  return useMutation({
    mutationFn: (body: TargetAccess) =>
      unwrap(client.PUT("/api/v1/targets/{name}/access", { params: { path: { name } }, body })),
    onSettled: () => void queries.invalidateQueries({ queryKey: keys.targets }),
  });
}

export function useAuditEvents(filters: AuditFilters) {
  const { client } = useApi();
  return useInfiniteQuery({
    queryKey: accountKeys.audit(filters),
    initialPageParam: undefined as number | undefined,
    queryFn: ({ pageParam }) =>
      unwrap(
        client.GET("/api/v1/audit", {
          params: {
            query: {
              actor: filters.actor || undefined,
              action: filters.action || undefined,
              before_seq: pageParam,
              limit: AUDIT_PAGE,
            },
          },
        }),
      ),
    getNextPageParam: (page: AuditEvent[]) =>
      page.length === AUDIT_PAGE ? page.at(-1)?.seq : undefined,
  });
}

export function useVerifyAudit() {
  const { client } = useApi();
  return useMutation({ mutationFn: () => unwrap(client.GET("/api/v1/audit/verify")) });
}

export function useQuotas() {
  const { client } = useApi();
  return useQuery({
    queryKey: accountKeys.quotas,
    queryFn: () => unwrap(client.GET("/api/v1/quotas")),
  });
}

export interface QuotaKey {
  kind: MemberKind;
  name: string;
}

function useQuotaMutation<Input>(request: (input: Input) => Promise<unknown>) {
  const queries = useQueryClient();
  return useMutation({
    mutationFn: request,
    onSuccess: () => {
      void queries.invalidateQueries({ queryKey: accountKeys.quotas });
      void queries.invalidateQueries({ queryKey: ["usage"] });
    },
  });
}

export function useSetQuota() {
  const { client } = useApi();
  return useQuotaMutation(({ kind, name, limits }: QuotaKey & { limits: QuotaLimits }) =>
    unwrap(
      client.PUT("/api/v1/quotas/{kind}/{name}", {
        params: { path: { kind, name } },
        body: limits,
      }),
    ),
  );
}

export function useRemoveQuota() {
  const { client } = useApi();
  return useQuotaMutation(({ kind, name }: QuotaKey) =>
    unwrap(client.DELETE("/api/v1/quotas/{kind}/{name}", { params: { path: { kind, name } } })),
  );
}

export function useUsage(username: string | null = null) {
  const { client } = useApi();
  return useQuery({
    queryKey: accountKeys.usage(username),
    queryFn: () =>
      unwrap(
        username === null
          ? client.GET("/api/v1/usage")
          : client.GET("/api/v1/usage/{username}", { params: { path: { username } } }),
      ),
    refetchInterval: 30_000,
  });
}
