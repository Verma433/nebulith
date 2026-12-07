import { Plus, Trash2, Users } from "lucide-react";
import { type FormEvent, useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Callout } from "@/components/ui/callout";
import { Card, CardBody, CardHeader } from "@/components/ui/card";
import { ConfirmDialog } from "@/components/ui/confirm";
import { Dialog } from "@/components/ui/dialog";
import { FormField } from "@/components/ui/field";
import { Input, Textarea } from "@/components/ui/input";
import { PageHeader, Spinner } from "@/components/ui/misc";
import {
  useCreateGroup,
  useDeleteGroup,
  useGroups,
  useUpdateGroup,
  useUsers,
} from "@/lib/api/account-hooks";
import { errorMessage } from "@/lib/api/errors";
import type { Group } from "@/lib/api/types";
import { USERNAME } from "./users-page";

export function GroupsPage() {
  const groups = useGroups();
  const [creating, setCreating] = useState(false);

  return (
    <div>
      <PageHeader
        title="Groups"
        description="Share targets with groups and add them to projects. Everyone holds every active user."
        actions={
          <Button variant="primary" onClick={() => setCreating(true)}>
            <Plus />
            New group
          </Button>
        }
      />
      {groups.isPending && <Spinner />}
      {groups.isError && (
        <Callout tone="bad" title="Groups could not be loaded">
          {errorMessage(groups.error)}
        </Callout>
      )}
      <div className="grid gap-4 md:grid-cols-2">
        {groups.data?.map((group) => (
          <GroupCard key={group.name} group={group} />
        ))}
      </div>
      <Dialog open={creating} onClose={() => setCreating(false)} title="New group">
        {creating && <NewGroupForm onDone={() => setCreating(false)} />}
      </Dialog>
    </div>
  );
}

function GroupCard({ group }: { group: Group }) {
  const [editing, setEditing] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const remove = useDeleteGroup(group.name);

  return (
    <Card>
      <CardHeader
        title={
          <span className="flex items-center gap-2">
            <Users className="size-4 text-muted" aria-hidden />
            {group.name}
            {group.builtin && <Badge>built in</Badge>}
          </span>
        }
        description={group.description || undefined}
        actions={
          !group.builtin && (
            <>
              <Button size="sm" onClick={() => setEditing(true)}>
                Members
              </Button>
              <Button
                size="icon"
                variant="ghost"
                aria-label={`Delete ${group.name}`}
                onClick={() => setDeleting(true)}
              >
                <Trash2 />
              </Button>
            </>
          )
        }
      />
      <CardBody>
        {group.members.length === 0 ? (
          <p className="text-sm text-muted">No members.</p>
        ) : (
          <span className="flex flex-wrap gap-1">
            {group.members.map((member) => (
              <Badge key={member} className="font-mono">
                {member}
              </Badge>
            ))}
          </span>
        )}
      </CardBody>
      <Dialog open={editing} onClose={() => setEditing(false)} title={`Members of ${group.name}`}>
        {editing && <MembersForm group={group} onDone={() => setEditing(false)} />}
      </Dialog>
      <ConfirmDialog
        open={deleting}
        title={`Delete ${group.name}?`}
        confirmLabel="Delete group"
        pending={remove.isPending}
        error={remove.isError ? errorMessage(remove.error) : undefined}
        onConfirm={() => remove.mutate(undefined, { onSuccess: () => setDeleting(false) })}
        onClose={() => setDeleting(false)}
      >
        <p>Its members lose what the group was given: project roles and shared targets.</p>
      </ConfirmDialog>
    </Card>
  );
}

function MembersForm({ group, onDone }: { group: Group; onDone: () => void }) {
  const users = useUsers();
  const update = useUpdateGroup(group.name);
  const [members, setMembers] = useState(new Set(group.members));

  function toggle(username: string, checked: boolean) {
    const next = new Set(members);
    if (checked) next.add(username);
    else next.delete(username);
    setMembers(next);
  }

  return (
    <div className="space-y-4 text-sm">
      {users.isPending && <Spinner />}
      <fieldset className="max-h-80 space-y-1 overflow-y-auto">
        <legend className="sr-only">Members</legend>
        {users.data?.map((user) => (
          <label
            key={user.username}
            className="flex items-center gap-2 rounded px-2 py-1 hover:bg-raised"
          >
            <input
              type="checkbox"
              className="accent-[var(--accent)]"
              checked={members.has(user.username)}
              onChange={(event) => toggle(user.username, event.target.checked)}
            />
            <span className="font-mono text-xs">{user.username}</span>
            {user.display_name && <span className="text-muted">{user.display_name}</span>}
          </label>
        ))}
      </fieldset>
      {update.isError && (
        <Callout tone="bad" title="The members were not saved">
          {errorMessage(update.error)}
        </Callout>
      )}
      <div className="flex justify-end gap-2 border-t border-line pt-4">
        <Button onClick={onDone}>Cancel</Button>
        <Button
          variant="primary"
          disabled={update.isPending}
          onClick={() => update.mutate([...members].sort(), { onSuccess: onDone })}
        >
          Save members
        </Button>
      </div>
    </div>
  );
}

function NewGroupForm({ onDone }: { onDone: () => void }) {
  const create = useCreateGroup();
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const valid = USERNAME.test(name) && name !== "everyone";

  function submit(event: FormEvent) {
    event.preventDefault();
    create.mutate({ name, description, members: [] }, { onSuccess: onDone });
  }

  return (
    <form onSubmit={submit} className="space-y-4 text-sm">
      <FormField label="Name" hint="Lowercase letters, digits, dots, dashes and underscores.">
        {(id) => (
          <Input
            id={id}
            aria-invalid={name !== "" && !valid}
            placeholder="vision-team"
            value={name}
            onChange={(event) => setName(event.target.value.trim().toLowerCase())}
          />
        )}
      </FormField>
      <FormField label="Description">
        {(id) => (
          <Textarea
            id={id}
            rows={2}
            value={description}
            onChange={(event) => setDescription(event.target.value)}
          />
        )}
      </FormField>
      {create.isError && (
        <Callout tone="bad" title="The group was not created">
          {errorMessage(create.error)}
        </Callout>
      )}
      <div className="flex justify-end gap-2 border-t border-line pt-4">
        <Button onClick={onDone}>Cancel</Button>
        <Button type="submit" variant="primary" disabled={!valid || create.isPending}>
          Create group
        </Button>
      </div>
    </form>
  );
}
