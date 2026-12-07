import { describe, expect, it } from "vitest";
import type { Role, SessionUser } from "@/lib/api/types";
import { canChange, canContribute, canCreateProject, canManageProject } from "./access";

function user(role: Role, username = "ada"): SessionUser {
  return { username, display_name: "", role, groups: [], source: "local" };
}

describe("canChange", () => {
  it("lets admins change anything", () => {
    expect(canChange(user("admin"), null, "vision", "bob")).toBe(true);
    expect(canChange(user("admin"), null, null, "bob")).toBe(true);
  });

  it("never lets viewers change", () => {
    expect(canChange(user("viewer"), "maintainer", "vision", "ada")).toBe(false);
  });

  it("limits personal items to their owner", () => {
    expect(canChange(user("user"), null, null, "ada")).toBe(true);
    expect(canChange(user("user"), null, null, "bob")).toBe(false);
    expect(canChange(user("user"), null, null, null)).toBe(false);
  });

  it("lets project users change their own items and maintainers all of them", () => {
    expect(canChange(user("user"), "user", "vision", "ada")).toBe(true);
    expect(canChange(user("user"), "user", "vision", "bob")).toBe(false);
    expect(canChange(user("user"), "maintainer", "vision", "bob")).toBe(true);
    expect(canChange(user("user"), "viewer", "vision", "ada")).toBe(false);
  });

  it("refuses without a session", () => {
    expect(canChange(null, "maintainer", "vision", "ada")).toBe(false);
  });
});

describe("canContribute", () => {
  it("follows the project role", () => {
    expect(canContribute(user("user"), "user", "vision")).toBe(true);
    expect(canContribute(user("user"), "viewer", "vision")).toBe(false);
    expect(canContribute(user("user"), null, "vision")).toBe(false);
  });

  it("allows personal work for everyone but viewers", () => {
    expect(canContribute(user("user"), null, null)).toBe(true);
    expect(canContribute(user("viewer"), null, null)).toBe(false);
    expect(canContribute(user("admin"), null, "vision")).toBe(true);
  });
});

describe("project management", () => {
  it("needs the maintainer role in the project", () => {
    expect(canManageProject(user("user"), "maintainer")).toBe(true);
    expect(canManageProject(user("user"), "user")).toBe(false);
    expect(canManageProject(user("viewer"), "maintainer")).toBe(false);
    expect(canManageProject(null, "maintainer")).toBe(false);
  });

  it("lets admins and maintainers create projects", () => {
    expect(canCreateProject(user("admin"))).toBe(true);
    expect(canCreateProject(user("maintainer"))).toBe(true);
    expect(canCreateProject(user("user"))).toBe(false);
    expect(canCreateProject(null)).toBe(false);
  });
});
