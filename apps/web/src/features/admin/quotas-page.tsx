import { Gauge, Pencil, Plus, Trash2 } from "lucide-react";
import { type FormEvent, useState } from "react";
import { Button } from "@/components/ui/button";
import { Callout } from "@/components/ui/callout";
import { Card, CardBody, CardHeader } from "@/components/ui/card";
import { ConfirmDialog } from "@/components/ui/confirm";
import { Dialog } from "@/components/ui/dialog";
import { FormField } from "@/components/ui/field";
import { Input, Select } from "@/components/ui/input";
import { EmptyState, PageHeader, Spinner } from "@/components/ui/misc";
import { Segmented } from "@/components/ui/segmented";
import { Switch } from "@/components/ui/switch";
import {
  draftOf,
  limitSummary,
  limitsOf,
  type QuotaDraft,
  quotaLabel,
} from "@/features/quotas/quota";
import { UsageCard } from "@/features/quotas/usage-card";
import {
  useGroups,
  useQuotas,
  useRemoveQuota,
  useSetQuota,
  useUsers,
} from "@/lib/api/account-hooks";
import { errorMessage } from "@/lib/api/errors";
import type { MemberKind, Quota } from "@/lib/api/types";
import { relative } from "@/lib/format";

type Editing = { quota?: Quota } | null;

export function QuotasPage() {
  const quotas = useQuotas();
  const users = useUsers();
  const [editing, setEditing] = useState<Editing>(null);
  const [removing, setRemoving] = useState<Quota | null>(null);
  const [inspected, setInspected] = useState("");

  return (
    <div className="space-y-6">
      <PageHeader
        title="Quotas"
        description="Limit concurrent runs, GPU hours a month and storage for users and groups. A quota on Everyone covers all users together."
        actions={
          <Button variant="primary" onClick={() => setEditing({})}>
            <Plus />
            New quota
          </Button>
        }
      />
      {quotas.isPending && <Spinner />}
      {quotas.isError && (
        <Callout tone="bad" title="Quotas could not be loaded">
          {errorMessage(quotas.error)}
        </Callout>
      )}
      {quotas.data?.length === 0 && (
        <EmptyState
          title="No quotas"
          description="Without quotas every user may use every slot, GPU hour and byte the targets have."
        />
      )}
      {quotas.data && quotas.data.length > 0 && (
        <Card className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead className="border-b border-line text-left text-xs text-muted">
              <tr>
                <th className="px-4 py-2 font-medium">Applies to</th>
                <th className="px-4 py-2 font-medium">Limits</th>
                <th className="px-4 py-2 font-medium">Changed</th>
                <th className="px-4 py-2" />
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {quotas.data.map((quota) => (
                <tr key={`${quota.kind}:${quota.name}`}>
                  <td className="px-4 py-2">
                    <span className="flex items-center gap-2">
                      <Gauge className="size-4 text-muted" aria-hidden />
                      {quotaLabel(quota)}
                    </span>
                  </td>
                  <td className="px-4 py-2 text-muted">{limitSummary(quota)}</td>
                  <td className="px-4 py-2 text-xs text-muted">{relative(quota.updated_at)}</td>
                  <td className="px-4 py-2">
                    <span className="flex justify-end gap-1">
                      <Button
                        size="icon"
                        variant="ghost"
                        aria-label={`Edit the quota of ${quota.kind} ${quota.name}`}
                        onClick={() => setEditing({ quota })}
                      >
                        <Pencil />
                      </Button>
                      <Button
                        size="icon"
                        variant="ghost"
                        aria-label={`Remove the quota of ${quota.kind} ${quota.name}`}
                        onClick={() => setRemoving(quota)}
                      >
                        <Trash2 />
                      </Button>
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      )}
      <Card>
        <CardHeader
          title="Usage of a user"
          description="What one user uses against every quota that applies to them."
        />
        <CardBody>
          <Select
            aria-label="User to inspect"
            value={inspected}
            onChange={(event) => setInspected(event.target.value)}
            className="max-w-xs"
          >
            <option value="">Choose a user…</option>
            {users.data?.map((user) => (
              <option key={user.username} value={user.username}>
                {user.username}
              </option>
            ))}
          </Select>
        </CardBody>
      </Card>
      {inspected && <UsageCard username={inspected} />}
      <Dialog
        open={editing !== null}
        onClose={() => setEditing(null)}
        title={editing?.quota ? `Quota of ${quotaLabel(editing.quota)}` : "New quota"}
      >
        {editing && <QuotaForm quota={editing.quota} onDone={() => setEditing(null)} />}
      </Dialog>
      <RemoveQuota quota={removing} onClose={() => setRemoving(null)} />
    </div>
  );
}

function RemoveQuota({ quota, onClose }: { quota: Quota | null; onClose: () => void }) {
  const remove = useRemoveQuota();
  return (
    <ConfirmDialog
      open={quota !== null}
      title={quota ? `Remove the quota of ${quotaLabel(quota)}?` : ""}
      confirmLabel="Remove quota"
      pending={remove.isPending}
      error={remove.isError ? errorMessage(remove.error) : undefined}
      onConfirm={() => quota && remove.mutate(quota, { onSuccess: onClose })}
      onClose={onClose}
    >
      <p>Waiting runs it held back start once their target has a free slot.</p>
    </ConfirmDialog>
  );
}

function QuotaForm({ quota, onDone }: { quota?: Quota; onDone: () => void }) {
  const users = useUsers();
  const groups = useGroups();
  const save = useSetQuota();
  const [kind, setKind] = useState<MemberKind>(quota?.kind ?? "user");
  const [name, setName] = useState(quota?.name ?? "");
  const [draft, setDraft] = useState<QuotaDraft>(draftOf(quota));
  const limits = limitsOf(draft);
  const names =
    kind === "user"
      ? (users.data ?? []).map((user) => user.username)
      : (groups.data ?? []).map((group) => group.name);

  function change(patch: Partial<QuotaDraft>) {
    setDraft({ ...draft, ...patch });
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    if (limits && name) save.mutate({ kind, name, limits }, { onSuccess: onDone });
  }

  return (
    <form onSubmit={submit} className="space-y-4 text-sm">
      {!quota && (
        <>
          <Segmented
            legend="Applies to"
            options={[
              { value: "user", label: "User" },
              { value: "group", label: "Group" },
            ]}
            value={kind}
            onChange={(value) => {
              setKind(value);
              setName("");
            }}
          />
          <FormField label={kind === "user" ? "User" : "Group"}>
            {(id) => (
              <Select id={id} value={name} onChange={(event) => setName(event.target.value)}>
                <option value="">Choose…</option>
                {names.map((option) => (
                  <option key={option} value={option}>
                    {option}
                  </option>
                ))}
              </Select>
            )}
          </FormField>
        </>
      )}
      <p className="text-xs text-muted">Leave a field empty for no limit.</p>
      <FormField
        label="Concurrent runs"
        hint="Runs holding a slot at once; more wait in the queue."
      >
        {(id) => (
          <Input
            id={id}
            inputMode="numeric"
            value={draft.concurrent}
            onChange={(event) => change({ concurrent: event.target.value })}
          />
        )}
      </FormField>
      <FormField
        label="GPU hours a month"
        hint="GPUs times hours active, per calendar month (UTC). CPU runs are not limited."
      >
        {(id) => (
          <Input
            id={id}
            inputMode="decimal"
            value={draft.gpuHours}
            onChange={(event) => change({ gpuHours: event.target.value })}
          />
        )}
      </FormField>
      <FormField label="Storage (GiB)" hint="Disk space of checkpoints and outputs on the targets.">
        {(id) => (
          <Input
            id={id}
            inputMode="decimal"
            value={draft.storageGib}
            onChange={(event) => change({ storageGib: event.target.value })}
          />
        )}
      </FormField>
      {kind === "group" && (
        <div className="flex items-center justify-between gap-4">
          <div>
            <p className="font-medium">Each member separately</p>
            <p className="text-xs text-muted">
              Off: the members share these limits. On: every member gets them.
            </p>
          </div>
          <Switch
            checked={draft.perMember}
            onChange={(perMember) => change({ perMember })}
            label="Each member separately"
          />
        </div>
      )}
      {!limits && <p className="text-xs text-bad">Limits must be numbers of zero or more.</p>}
      {save.isError && (
        <Callout tone="bad" title="The quota was not saved">
          {errorMessage(save.error)}
        </Callout>
      )}
      <div className="flex justify-end gap-2 border-t border-line pt-4">
        <Button onClick={onDone}>Cancel</Button>
        <Button type="submit" variant="primary" disabled={!limits || !name || save.isPending}>
          Save quota
        </Button>
      </div>
    </form>
  );
}
