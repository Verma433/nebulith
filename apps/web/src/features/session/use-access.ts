import { useMemo } from "react";
import { useSession } from "@/lib/api/account-hooks";
import { useProjects } from "@/lib/api/hooks";
import type { ProjectRole } from "@/lib/api/types";
import { canChange, canContribute, canCreateProject, canManageProject } from "./access";

export interface Access {
  multiUser: boolean;
  admin: boolean;
  username: string | null;
  canChange: (project: string | null | undefined, owner: string | null | undefined) => boolean;
  canContribute: (project: string | null | undefined) => boolean;
  canManageProject: (project: string) => boolean;
  canCreateProject: boolean;
}

const PERMISSIVE: Access = {
  multiUser: false,
  admin: true,
  username: null,
  canChange: () => true,
  canContribute: () => true,
  canManageProject: () => true,
  canCreateProject: true,
};

export function useAccess(): Access {
  const session = useSession();
  const projects = useProjects();
  return useMemo(() => {
    const user = session.data?.user ?? null;
    if (!session.data || !user) return PERMISSIVE;
    const roles = new Map<string, ProjectRole | null>(
      (projects.data ?? []).map((project) => [project.name, project.role ?? null]),
    );
    const role = (project: string | null | undefined) =>
      project ? (roles.get(project) ?? null) : null;
    return {
      multiUser: session.data.mode === "multi",
      admin: user.role === "admin",
      username: user.username,
      canChange: (project, owner) => canChange(user, role(project), project, owner),
      canContribute: (project) => canContribute(user, role(project), project),
      canManageProject: (project) => canManageProject(user, role(project)),
      canCreateProject: canCreateProject(user),
    };
  }, [session.data, projects.data]);
}
