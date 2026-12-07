import type { ProjectRole, SessionUser } from "@/lib/api/types";

export function canChange(
  user: SessionUser | null,
  role: ProjectRole | null,
  project: string | null | undefined,
  owner: string | null | undefined,
): boolean {
  if (!user) return false;
  if (user.role === "admin") return true;
  if (user.role === "viewer") return false;
  if (!project) return !!owner && owner === user.username;
  return role === "maintainer" || (role === "user" && owner === user.username);
}

export function canContribute(
  user: SessionUser | null,
  role: ProjectRole | null,
  project: string | null | undefined,
): boolean {
  if (!user) return false;
  if (user.role === "admin") return true;
  if (user.role === "viewer") return false;
  if (!project) return true;
  return role === "user" || role === "maintainer";
}

export function canManageProject(user: SessionUser | null, role: ProjectRole | null): boolean {
  return !!user && user.role !== "viewer" && role === "maintainer";
}

export function canCreateProject(user: SessionUser | null): boolean {
  return user?.role === "admin" || user?.role === "maintainer";
}
