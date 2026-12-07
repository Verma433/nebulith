import { Cloud, Square } from "lucide-react";
import type { ReactNode } from "react";
import { Button } from "@/components/ui/button";
import { Card, CardBody, CardHeader } from "@/components/ui/card";
import { errorMessage } from "@/lib/api/errors";
import { useTerminateTarget } from "@/lib/api/hooks";
import type { CloudSettings, CloudStatus } from "@/lib/api/types";
import { relative, timestamp } from "@/lib/format";
import { money } from "./cloud-form";

export function hoursUsed(status: CloudStatus, settings: CloudSettings): string {
  const used = status.hours_this_month.toFixed(2);
  const limit = settings.max_hours_per_month;
  return limit ? `${used} of ${limit} h this month` : `${used} h this month`;
}

export function idleNote(status: CloudStatus, settings: CloudSettings): string {
  const after = `Stops after ${settings.idle_minutes} idle minutes`;
  return status.idle_since ? `${after}; idle since ${relative(status.idle_since)}` : after;
}

function Row({ label, children }: { label: string; children: ReactNode }) {
  return (
    <>
      <dt className="text-muted">{label}</dt>
      <dd className="min-w-0 break-all">{children}</dd>
    </>
  );
}

export function CloudCard({
  name,
  settings,
  status,
  manage,
}: {
  name: string;
  settings: CloudSettings;
  status: CloudStatus;
  manage: boolean;
}) {
  const terminate = useTerminateTarget(name);
  const instance = status.instance;
  return (
    <Card>
      <CardHeader
        title={
          <span className="flex items-center gap-2">
            <Cloud className="size-4" aria-hidden />
            Cloud instance
          </span>
        }
        description={`${settings.provider} · ${hoursUsed(status, settings)}`}
        actions={
          manage &&
          instance && (
            <Button
              size="sm"
              variant="ghost"
              onClick={() => terminate.mutate(undefined)}
              disabled={terminate.isPending}
            >
              <Square />
              Stop instance
            </Button>
          )
        }
      />
      <CardBody className="space-y-3 text-sm">
        <dl className="grid grid-cols-[9rem_1fr] gap-x-4 gap-y-1.5">
          {instance ? (
            <>
              <Row label="Instance">
                <span className="font-mono text-xs">{instance.id}</span> · {instance.state}
                {instance.message ? ` (${instance.message})` : ""}
              </Row>
              {instance.host && (
                <Row label="Address">
                  <span className="font-mono text-xs">{instance.host}</span>
                </Row>
              )}
              {instance.hourly_price != null && (
                <Row label="Price">{money(instance.hourly_price)} an hour</Row>
              )}
              <Row label="Started">{timestamp(instance.launched_at)}</Row>
            </>
          ) : (
            <Row label="Instance">None. One starts when a run waits for this target.</Row>
          )}
          <Row label="Idle">{idleNote(status, settings)}</Row>
          <Row label="Public key">
            <code className="font-mono text-xs">{status.public_key}</code>
          </Row>
        </dl>
        <p className="text-xs text-muted">
          Stopping an instance deletes the files on it, unless the work folder is on a persistent
          file system. Push results to the Hub or export them before it stops.
        </p>
        {terminate.isError && <p className="text-bad">{errorMessage(terminate.error)}</p>}
      </CardBody>
    </Card>
  );
}
