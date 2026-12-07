import { KeyRound, UserPlus } from "lucide-react";
import { type FormEvent, useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Callout } from "@/components/ui/callout";
import { Card } from "@/components/ui/card";
import { Dialog } from "@/components/ui/dialog";
import { FormField } from "@/components/ui/field";
import { Input, Select } from "@/components/ui/input";
import { EmptyState, PageHeader, Spinner } from "@/components/ui/misc";
import { Switch } from "@/components/ui/switch";
import { MIN_PASSWORD } from "@/features/session/account-page";
import { useCreateUser, useUpdateUser, useUsers } from "@/lib/api/account-hooks";
import { errorMessage } from "@/lib/api/errors";
import type { Role, User } from "@/lib/api/types";

export const ROLES: { value: Role; label: string; description: string }[] = [
  { value: "admin", label: "Admin", description: "Everything, including accounts and targets." },
  { value: "maintainer", label: "Maintainer", description: "Creates projects." },
  { value: "user", label: "User", description: "Runs in the projects they belong to." },
  { value: "viewer", label: "Viewer", description: "Reads the projects they belong to." },
];

export const USERNAME = /^[a-z0-9][a-z0-9._-]{0,63}$/;

export function UsersPage() {
  const users = useUsers();
  const [adding, setAdding] = useState(false);
  const [resetting, setResetting] = useState<string | null>(null);

  return (
    <div>
      <PageHeader
        title="Users"
        description="Accounts of this server. Deactivated accounts keep their runs and audit entries."
        actions={
          <Button variant="primary" onClick={() => setAdding(true)}>
            <UserPlus />
            Add user
          </Button>
        }
      />
      {users.isPending && <Spinner />}
      {users.isError && (
        <Callout tone="bad" title="Users could not be loaded">
          {errorMessage(users.error)}
        </Callout>
      )}
      {users.data?.length === 0 && <EmptyState title="No users yet" />}
      {users.data && users.data.length > 0 && (
        <Card className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead className="border-b border-line text-left text-xs text-muted">
              <tr>
                <th className="px-4 py-2 font-medium">User</th>
                <th className="px-4 py-2 font-medium">Role</th>
                <th className="px-4 py-2 font-medium">Groups</th>
                <th className="px-4 py-2 font-medium">Active</th>
                <th className="px-4 py-2" />
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {users.data.map((user) => (
                <UserRow key={user.username} user={user} onReset={setResetting} />
              ))}
            </tbody>
          </table>
        </Card>
      )}
      <Dialog open={adding} onClose={() => setAdding(false)} title="Add user">
        {adding && <NewUserForm onDone={() => setAdding(false)} />}
      </Dialog>
      <Dialog
        open={resetting !== null}
        onClose={() => setResetting(null)}
        title={`Reset the password of ${resetting ?? ""}`}
      >
        {resetting && <ResetForm username={resetting} onDone={() => setResetting(null)} />}
      </Dialog>
    </div>
  );
}

function UserRow({ user, onReset }: { user: User; onReset: (username: string) => void }) {
  const update = useUpdateUser(user.username);
  return (
    <tr className={user.active ? undefined : "text-muted"}>
      <td className="px-4 py-2">
        <p className="flex items-center gap-1.5 font-mono text-xs">
          {user.username}
          {user.source !== "local" && <Badge>{user.source}</Badge>}
        </p>
        {user.display_name && <p className="text-xs text-muted">{user.display_name}</p>}
        {update.isError && <p className="text-xs text-bad">{errorMessage(update.error)}</p>}
      </td>
      <td className="px-4 py-2">
        <Select
          aria-label={`Role of ${user.username}`}
          className="h-8 w-36"
          value={user.role}
          disabled={update.isPending}
          onChange={(event) => update.mutate({ role: event.target.value as Role })}
        >
          {ROLES.map((role) => (
            <option key={role.value} value={role.value}>
              {role.label}
            </option>
          ))}
        </Select>
      </td>
      <td className="px-4 py-2">
        <span className="flex flex-wrap gap-1">
          {user.groups.map((group) => (
            <Badge key={group}>{group}</Badge>
          ))}
        </span>
      </td>
      <td className="px-4 py-2">
        <Switch
          label={`${user.username} may sign in`}
          checked={user.active}
          disabled={update.isPending}
          onChange={(active) => update.mutate({ active })}
        />
      </td>
      <td className="px-4 py-2 text-right">
        <Button size="sm" variant="ghost" onClick={() => onReset(user.username)}>
          <KeyRound />
          Reset password
        </Button>
      </td>
    </tr>
  );
}

function NewUserForm({ onDone }: { onDone: () => void }) {
  const create = useCreateUser();
  const [username, setUsername] = useState("");
  const [displayName, setDisplayName] = useState("");
  const [role, setRole] = useState<Role>("user");
  const [password, setPassword] = useState("");
  const valid = USERNAME.test(username) && password.length >= MIN_PASSWORD;

  function submit(event: FormEvent) {
    event.preventDefault();
    create.mutate({ username, display_name: displayName, role, password }, { onSuccess: onDone });
  }

  return (
    <form onSubmit={submit} className="space-y-4 text-sm">
      <FormField label="Username" hint="Lowercase letters, digits, dots, dashes and underscores.">
        {(id) => (
          <Input
            id={id}
            autoComplete="off"
            aria-invalid={username !== "" && !USERNAME.test(username)}
            value={username}
            onChange={(event) => setUsername(event.target.value.trim().toLowerCase())}
          />
        )}
      </FormField>
      <FormField label="Display name">
        {(id) => (
          <Input
            id={id}
            maxLength={128}
            value={displayName}
            onChange={(event) => setDisplayName(event.target.value)}
          />
        )}
      </FormField>
      <FormField label="Role" hint={ROLES.find((item) => item.value === role)?.description}>
        {(id) => (
          <Select id={id} value={role} onChange={(event) => setRole(event.target.value as Role)}>
            {ROLES.map((item) => (
              <option key={item.value} value={item.value}>
                {item.label}
              </option>
            ))}
          </Select>
        )}
      </FormField>
      <FormField
        label="Initial password"
        hint={`At least ${MIN_PASSWORD} characters; ask them to change it after signing in.`}
      >
        {(id) => (
          <Input
            id={id}
            type="password"
            autoComplete="new-password"
            value={password}
            onChange={(event) => setPassword(event.target.value)}
          />
        )}
      </FormField>
      {create.isError && (
        <Callout tone="bad" title="The user was not added">
          {errorMessage(create.error)}
        </Callout>
      )}
      <div className="flex justify-end gap-2 border-t border-line pt-4">
        <Button onClick={onDone}>Cancel</Button>
        <Button type="submit" variant="primary" disabled={!valid || create.isPending}>
          Add user
        </Button>
      </div>
    </form>
  );
}

function ResetForm({ username, onDone }: { username: string; onDone: () => void }) {
  const update = useUpdateUser(username);
  const [password, setPassword] = useState("");

  function submit(event: FormEvent) {
    event.preventDefault();
    update.mutate({ password }, { onSuccess: onDone });
  }

  return (
    <form onSubmit={submit} className="space-y-4 text-sm">
      <p className="text-muted">Their sessions end; API tokens keep working.</p>
      <FormField label="New password" hint={`At least ${MIN_PASSWORD} characters.`}>
        {(id) => (
          <Input
            id={id}
            type="password"
            autoComplete="new-password"
            value={password}
            onChange={(event) => setPassword(event.target.value)}
          />
        )}
      </FormField>
      {update.isError && (
        <Callout tone="bad" title="The password was not reset">
          {errorMessage(update.error)}
        </Callout>
      )}
      <div className="flex justify-end gap-2 border-t border-line pt-4">
        <Button onClick={onDone}>Cancel</Button>
        <Button
          type="submit"
          variant="primary"
          disabled={password.length < MIN_PASSWORD || update.isPending}
        >
          Reset password
        </Button>
      </div>
    </form>
  );
}
