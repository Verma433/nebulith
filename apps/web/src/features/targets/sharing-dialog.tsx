import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Callout } from "@/components/ui/callout";
import { Dialog } from "@/components/ui/dialog";
import { FormField } from "@/components/ui/field";
import { Textarea } from "@/components/ui/input";
import { Spinner } from "@/components/ui/misc";
import { useGroups, useShareTarget } from "@/lib/api/account-hooks";
import { errorMessage } from "@/lib/api/errors";
import type { Target, TargetAccess } from "@/lib/api/types";

const DATA_ROOT = /^(~|\/|[A-Za-z]:[\\/]|\\\\)/;

export function parseRoots(text: string): string[] | null {
  const roots = text
    .split("\n")
    .map((line) => line.trim())
    .filter(Boolean);
  return roots.every((root) => DATA_ROOT.test(root)) ? roots : null;
}

export function SharingDialog({
  target,
  open,
  onClose,
}: {
  target: Target;
  open: boolean;
  onClose: () => void;
}) {
  return (
    <Dialog
      open={open}
      onClose={onClose}
      title={`Share ${target.name}`}
      description="Members of these groups may run on the target, browse its files and inspect data."
    >
      {open && (
        <SharingForm
          name={target.name}
          access={target.access ?? { groups: [], roots: [] }}
          onDone={onClose}
        />
      )}
    </Dialog>
  );
}

function SharingForm({
  name,
  access,
  onDone,
}: {
  name: string;
  access: TargetAccess;
  onDone: () => void;
}) {
  const groups = useGroups();
  const share = useShareTarget(name);
  const [chosen, setChosen] = useState(new Set(access.groups ?? []));
  const [rootsText, setRootsText] = useState((access.roots ?? []).join("\n"));
  const roots = parseRoots(rootsText);

  function toggle(group: string, checked: boolean) {
    const next = new Set(chosen);
    if (checked) next.add(group);
    else next.delete(group);
    setChosen(next);
  }

  return (
    <div className="space-y-4 text-sm">
      {groups.isPending && <Spinner />}
      <fieldset className="space-y-1">
        <legend className="mb-1 text-xs font-medium text-muted">Groups</legend>
        {groups.data?.map((group) => (
          <label
            key={group.name}
            className="flex items-center gap-2 rounded px-2 py-1 hover:bg-raised"
          >
            <input
              type="checkbox"
              className="accent-[var(--accent)]"
              checked={chosen.has(group.name)}
              onChange={(event) => toggle(group.name, event.target.checked)}
            />
            <span className="font-mono text-xs">{group.name}</span>
            <span className="text-muted">
              {group.members.length} member{group.members.length === 1 ? "" : "s"}
            </span>
          </label>
        ))}
      </fieldset>
      <FormField
        label="Data folders"
        hint="One absolute folder per line. Non-administrators can then only browse, inspect and train from paths under them. Leave empty for no limit."
      >
        {(id) => (
          <Textarea
            id={id}
            rows={3}
            className="font-mono text-xs"
            placeholder="/data/shared"
            aria-invalid={roots === null}
            value={rootsText}
            onChange={(event) => setRootsText(event.target.value)}
          />
        )}
      </FormField>
      <Callout tone="warn" title="Runs execute as the target's account">
        Folders narrow what the interface offers. Groups that must not read each other's data need
        separate targets with separate accounts.
      </Callout>
      {share.isError && (
        <Callout tone="bad" title="Sharing was not saved">
          {errorMessage(share.error)}
        </Callout>
      )}
      <div className="flex justify-end gap-2 border-t border-line pt-4">
        <Button onClick={onDone}>Cancel</Button>
        <Button
          variant="primary"
          disabled={roots === null || share.isPending}
          onClick={() =>
            roots && share.mutate({ groups: [...chosen].sort(), roots }, { onSuccess: onDone })
          }
        >
          Save sharing
        </Button>
      </div>
    </div>
  );
}
