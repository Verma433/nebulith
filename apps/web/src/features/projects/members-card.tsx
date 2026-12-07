import { Plus, UserMinus } from "lucide-react";
import { type FormEvent, useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardBody, CardHeader } from "@/components/ui/card";
import { Select } from "@/components/ui/input";
import { Spinner } from "@/components/ui/misc";
import {
  useGroups,
  useProjectMembers,
  useRemoveProjectMember,
  useSetProjectMember,
  useUsers,
} from "@/lib/api/account-hooks";
import { errorMessage } from "@/lib/api/errors";
import type { MemberKind, ProjectRole } from "@/lib/api/types";

const PROJECT_ROLES: ProjectRole[] = ["maintainer", "user", "viewer"];

export function MembersCard({ project, manage }: { project: string; manage: boolean }) {
  const members = useProjectMembers(project);
  const remove = useRemoveProjectMember(project);

  return (
    <Card>
      <CardHeader
        title="Members"
        description="Viewers read the project, users also run in it, maintainers manage it."
      />
      <CardBody className="space-y-3">
        {members.isPending && <Spinner />}
        {members.data?.length === 0 && <p className="text-sm text-muted">No members yet.</p>}
        {members.data && members.data.length > 0 && (
          <ul className="divide-y divide-line rounded-md border border-line">
            {members.data.map((member) => (
              <li
                key={`${member.kind}:${member.name}`}
                className="flex items-center justify-between gap-2 px-3 py-1.5 text-sm"
              >
                <span className="flex min-w-0 items-center gap-2">
                  <Badge>{member.kind}</Badge>
                  <span className="truncate font-mono text-xs">{member.name}</span>
                </span>
                <span className="flex items-center gap-2">
                  <Badge tone={member.role === "maintainer" ? "accent" : "neutral"}>
                    {member.role}
                  </Badge>
                  {manage && (
                    <Button
                      size="icon"
                      variant="ghost"
                      aria-label={`Remove ${member.name}`}
                      disabled={remove.isPending}
                      onClick={() => remove.mutate({ kind: member.kind, name: member.name })}
                    >
                      <UserMinus />
                    </Button>
                  )}
                </span>
              </li>
            ))}
          </ul>
        )}
        {remove.isError && <p className="text-xs text-bad">{errorMessage(remove.error)}</p>}
        {manage && <AddMember project={project} />}
      </CardBody>
    </Card>
  );
}

function AddMember({ project }: { project: string }) {
  const users = useUsers();
  const groups = useGroups();
  const add = useSetProjectMember(project);
  const [kind, setKind] = useState<MemberKind>("user");
  const [name, setName] = useState("");
  const [role, setRole] = useState<ProjectRole>("user");
  const names =
    kind === "user"
      ? (users.data ?? []).filter((user) => user.active).map((user) => user.username)
      : (groups.data ?? []).map((group) => group.name);

  function submit(event: FormEvent) {
    event.preventDefault();
    add.mutate({ kind, name, role }, { onSuccess: () => setName("") });
  }

  return (
    <form onSubmit={submit} className="flex flex-wrap items-center gap-2">
      <Select
        aria-label="Member kind"
        className="h-8 w-28"
        value={kind}
        onChange={(event) => {
          setKind(event.target.value as MemberKind);
          setName("");
        }}
      >
        <option value="user">User</option>
        <option value="group">Group</option>
      </Select>
      <Select
        aria-label="Member"
        className="h-8 min-w-40 flex-1"
        value={name}
        onChange={(event) => setName(event.target.value)}
      >
        <option value="">Choose…</option>
        {names.map((item) => (
          <option key={item} value={item}>
            {item}
          </option>
        ))}
      </Select>
      <Select
        aria-label="Project role"
        className="h-8 w-32"
        value={role}
        onChange={(event) => setRole(event.target.value as ProjectRole)}
      >
        {PROJECT_ROLES.map((item) => (
          <option key={item} value={item}>
            {item}
          </option>
        ))}
      </Select>
      <Button size="sm" type="submit" disabled={!name || add.isPending}>
        <Plus />
        Add
      </Button>
      {add.isError && <p className="w-full text-xs text-bad">{errorMessage(add.error)}</p>}
    </form>
  );
}
