import { HardDrive } from "lucide-react";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Card, CardBody, CardHeader } from "@/components/ui/card";
import { ConfirmDialog } from "@/components/ui/confirm";
import { errorMessage } from "@/lib/api/errors";
import { useFreeSpace } from "@/lib/api/hooks";
import { type FileScope, isTerminal, type Run } from "@/lib/api/types";
import { bytes } from "@/lib/format";

const CONFIRM: Record<FileScope, { title: string; label: string; text: string }> = {
  checkpoints: {
    title: "Delete the checkpoints?",
    label: "Delete checkpoints",
    text: "The run can no longer be resumed or continued from them. The exported model stays.",
  },
  outputs: {
    title: "Delete all outputs?",
    label: "Delete outputs",
    text: "This deletes the checkpoints, the exported model, adapters and tokenizer, and removes the run's models from the registry. The spec, logs, events and provenance stay.",
  },
};

export function StorageCard({ run, editable }: { run: Run; editable: boolean }) {
  const free = useFreeSpace(run.id);
  const [scope, setScope] = useState<FileScope | null>(null);
  if (!run.directory) return null;
  const finished = isTerminal(run.status);
  const confirm = scope ? CONFIRM[scope] : null;

  return (
    <Card>
      <CardHeader
        title={
          <span className="flex items-center gap-2">
            <HardDrive className="size-4 text-muted" aria-hidden />
            Disk space
          </span>
        }
        description={
          run.storage_bytes == null
            ? "Measured when the run saves files and when it stops."
            : undefined
        }
      />
      <CardBody className="space-y-3 text-sm">
        <p className="tabular text-lg font-semibold">{bytes(run.storage_bytes)}</p>
        {free.isSuccess && (
          <p className="text-xs text-ok">
            Freed {bytes(free.data.freed_bytes)}
            {free.data.models_removed > 0 &&
              `; ${free.data.models_removed} registry ${free.data.models_removed === 1 ? "entry" : "entries"} removed`}
            .
          </p>
        )}
        {editable && finished && (
          <div className="flex flex-wrap gap-2">
            <Button size="sm" onClick={() => setScope("checkpoints")}>
              Delete checkpoints
            </Button>
            <Button size="sm" variant="danger" onClick={() => setScope("outputs")}>
              Delete outputs
            </Button>
          </div>
        )}
      </CardBody>
      <ConfirmDialog
        open={confirm !== null}
        title={confirm?.title ?? ""}
        confirmLabel={confirm?.label ?? ""}
        pending={free.isPending}
        error={free.isError ? errorMessage(free.error) : undefined}
        onConfirm={() => scope && free.mutate(scope, { onSuccess: () => setScope(null) })}
        onClose={() => setScope(null)}
      >
        <p>{confirm?.text}</p>
      </ConfirmDialog>
    </Card>
  );
}
