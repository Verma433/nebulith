import { KeyRound, Plus, Trash2 } from "lucide-react";
import { type FormEvent, type ReactNode, useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Callout } from "@/components/ui/callout";
import { Card, CardBody, CardHeader } from "@/components/ui/card";
import { FormField } from "@/components/ui/field";
import { Input, Select } from "@/components/ui/input";
import { CopyButton, EmptyState, PageHeader, Spinner } from "@/components/ui/misc";
import { UsageCard } from "@/features/quotas/usage-card";
import {
  useApiTokens,
  useChangePassword,
  useCreateApiToken,
  useRevokeApiToken,
  useSession,
} from "@/lib/api/account-hooks";
import { errorMessage } from "@/lib/api/errors";
import type { CreatedApiToken, SessionInfo } from "@/lib/api/types";
import { relative, timestamp } from "@/lib/format";

export const MIN_PASSWORD = 12;

const EXPIRIES: { value: string; label: string }[] = [
  { value: "30", label: "30 days" },
  { value: "90", label: "90 days" },
  { value: "365", label: "1 year" },
  { value: "", label: "No expiry" },
];

export function AccountPage() {
  const session = useSession();
  const user = session.data?.user;

  if (session.isPending) return <Spinner />;
  if (session.data?.mode !== "multi" || !user) {
    return (
      <div className="max-w-3xl">
        <PageHeader title="Account" />
        <Callout title="This server has no accounts">
          It runs in single-user mode, where the access token stands for you. Start it with{" "}
          <code className="font-mono text-xs">nebulith serve --multi-user</code> to share it with
          others.
        </Callout>
      </div>
    );
  }

  return (
    <div className="max-w-3xl space-y-4">
      <PageHeader title="Account" description="Your profile, password and API tokens." />
      <Card>
        <CardHeader title="Profile" />
        <CardBody>
          <dl className="grid gap-3 text-sm sm:grid-cols-2">
            <Detail label="Username" value={<span className="font-mono">{user.username}</span>} />
            <Detail label="Name" value={user.display_name || "—"} />
            <Detail label="Role" value={<Badge tone="accent">{user.role}</Badge>} />
            <Detail
              label="Signs in with"
              value={
                user.source === "local"
                  ? "a Nebulith password"
                  : providerLabel(session.data, user.source)
              }
            />
            <Detail
              label="Groups"
              value={
                <span className="flex flex-wrap gap-1">
                  {user.groups.map((group) => (
                    <Badge key={group}>{group}</Badge>
                  ))}
                </span>
              }
            />
          </dl>
        </CardBody>
      </Card>
      <UsageCard />
      {user.source === "local" ? (
        <PasswordCard />
      ) : (
        <Callout title="Your password is managed elsewhere">
          You sign in through {providerLabel(session.data, user.source)}. Change your password
          there.
        </Callout>
      )}
      <TokensCard />
    </div>
  );
}

function providerLabel(session: SessionInfo | undefined, id: string): string {
  return session?.providers?.find((provider) => provider.id === id)?.label ?? id;
}

function Detail({ label, value }: { label: string; value: ReactNode }) {
  return (
    <div>
      <dt className="text-xs font-medium text-muted">{label}</dt>
      <dd className="mt-1">{value}</dd>
    </div>
  );
}

function PasswordCard() {
  const change = useChangePassword();
  const [current, setCurrent] = useState("");
  const [next, setNext] = useState("");
  const [repeat, setRepeat] = useState("");
  const mismatch = repeat !== "" && next !== repeat;
  const valid = current !== "" && next.length >= MIN_PASSWORD && next === repeat;

  function submit(event: FormEvent) {
    event.preventDefault();
    change.mutate(
      { current, new: next },
      {
        onSuccess: () => {
          setCurrent("");
          setNext("");
          setRepeat("");
        },
      },
    );
  }

  return (
    <Card>
      <CardHeader
        title="Password"
        description={`At least ${MIN_PASSWORD} characters. Changing it signs out your other sessions.`}
      />
      <CardBody>
        <form onSubmit={submit} className="grid gap-3 sm:grid-cols-3">
          <FormField label="Current password">
            {(id) => (
              <Input
                id={id}
                type="password"
                autoComplete="current-password"
                value={current}
                onChange={(event) => setCurrent(event.target.value)}
              />
            )}
          </FormField>
          <FormField label="New password">
            {(id) => (
              <Input
                id={id}
                type="password"
                autoComplete="new-password"
                value={next}
                onChange={(event) => setNext(event.target.value)}
              />
            )}
          </FormField>
          <FormField label="Repeat new password">
            {(id) => (
              <Input
                id={id}
                type="password"
                autoComplete="new-password"
                aria-invalid={mismatch}
                value={repeat}
                onChange={(event) => setRepeat(event.target.value)}
              />
            )}
          </FormField>
          <div className="flex items-center gap-3 sm:col-span-3">
            <Button type="submit" variant="primary" disabled={!valid || change.isPending}>
              <KeyRound />
              Change password
            </Button>
            {change.isSuccess && <span className="text-sm text-ok">Password changed.</span>}
            {mismatch && <span className="text-sm text-bad">The new passwords differ.</span>}
          </div>
          {change.isError && (
            <Callout tone="bad" title="The password was not changed" className="sm:col-span-3">
              {errorMessage(change.error)}
            </Callout>
          )}
        </form>
      </CardBody>
    </Card>
  );
}

function TokensCard() {
  const tokens = useApiTokens();
  const create = useCreateApiToken();
  const revoke = useRevokeApiToken();
  const [name, setName] = useState("");
  const [expiry, setExpiry] = useState("90");
  const [created, setCreated] = useState<CreatedApiToken | null>(null);

  function submit(event: FormEvent) {
    event.preventDefault();
    create.mutate(
      { name: name.trim(), expires_days: expiry ? Number(expiry) : null },
      {
        onSuccess: (token) => {
          setCreated(token);
          setName("");
        },
      },
    );
  }

  return (
    <Card>
      <CardHeader
        title="API tokens"
        description="For scripts and the CLI. Send one as a bearer token; it acts with your permissions."
      />
      <CardBody className="space-y-4">
        <form onSubmit={submit} className="flex flex-wrap items-end gap-2">
          <div className="min-w-48 flex-1">
            <FormField label="Name">
              {(id) => (
                <Input
                  id={id}
                  placeholder="laptop"
                  maxLength={128}
                  value={name}
                  onChange={(event) => setName(event.target.value)}
                />
              )}
            </FormField>
          </div>
          <FormField label="Expires">
            {(id) => (
              <Select id={id} value={expiry} onChange={(event) => setExpiry(event.target.value)}>
                {EXPIRIES.map((option) => (
                  <option key={option.value} value={option.value}>
                    {option.label}
                  </option>
                ))}
              </Select>
            )}
          </FormField>
          <Button type="submit" disabled={!name.trim() || create.isPending}>
            <Plus />
            Create token
          </Button>
        </form>
        {created && (
          <Callout
            tone="ok"
            title={`Token ${created.name} created`}
            actions={<CopyButton text={created.token} />}
          >
            <p>Copy it now; it is not shown again.</p>
            <code className="mt-2 block break-all font-mono text-xs">{created.token}</code>
          </Callout>
        )}
        {(create.isError || revoke.isError) && (
          <Callout tone="bad" title="The token was not changed">
            {errorMessage(create.error ?? revoke.error)}
          </Callout>
        )}
        {tokens.data?.length === 0 && <EmptyState title="No API tokens" className="py-6" />}
        {tokens.data && tokens.data.length > 0 && (
          <ul className="divide-y divide-line rounded-md border border-line">
            {tokens.data.map((token) => (
              <li key={token.id} className="flex items-center justify-between gap-3 px-3 py-2">
                <div className="min-w-0 text-sm">
                  <p className="font-medium">{token.name}</p>
                  <p className="text-xs text-muted">
                    Created {relative(token.created_at)} ·{" "}
                    {token.expires_at ? `expires ${timestamp(token.expires_at)}` : "never expires"}{" "}
                    · {token.last_used_at ? `used ${relative(token.last_used_at)}` : "never used"}
                  </p>
                </div>
                <Button
                  size="sm"
                  variant="danger"
                  aria-label={`Revoke ${token.name}`}
                  disabled={revoke.isPending}
                  onClick={() => revoke.mutate(token.id)}
                >
                  <Trash2 />
                  Revoke
                </Button>
              </li>
            ))}
          </ul>
        )}
      </CardBody>
    </Card>
  );
}
