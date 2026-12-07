import { ShieldCheck } from "lucide-react";
import { useDeferredValue, useState } from "react";
import { Badge, type Tone } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Callout } from "@/components/ui/callout";
import { Card } from "@/components/ui/card";
import { FormField } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { EmptyState, PageHeader, Spinner } from "@/components/ui/misc";
import { useAuditEvents, useVerifyAudit } from "@/lib/api/account-hooks";
import { errorMessage } from "@/lib/api/errors";
import type { AuditEvent } from "@/lib/api/types";
import { timestamp } from "@/lib/format";

const OUTCOME_TONES: Record<string, Tone> = { ok: "ok", denied: "warn", failed: "bad" };
const ACTION = /^[a-z_.]*$/;

export function AuditPage() {
  const [actor, setActor] = useState("");
  const [action, setAction] = useState("");
  const deferredActor = useDeferredValue(actor.trim());
  const deferredAction = useDeferredValue(ACTION.test(action.trim()) ? action.trim() : "");
  const events = useAuditEvents({ actor: deferredActor, action: deferredAction });
  const verify = useVerifyAudit();
  const rows = events.data?.pages.flat() ?? [];

  return (
    <div>
      <PageHeader
        title="Audit log"
        description="Sign-ins, account and target changes, runs, data access and exports. Entries cannot be changed."
        actions={
          <Button onClick={() => verify.mutate()} disabled={verify.isPending}>
            <ShieldCheck />
            Verify the chain
          </Button>
        }
      />
      {verify.data && (
        <Callout
          className="mb-4"
          tone={verify.data.valid ? "ok" : "bad"}
          title={
            verify.data.valid
              ? `All ${verify.data.entries} entries are intact`
              : `The chain breaks at entry ${verify.data.broken_at}`
          }
        >
          {verify.data.valid
            ? "Every entry still matches the hash recorded after it."
            : "An entry was changed or removed outside Nebulith. Entries after it cannot be trusted."}
        </Callout>
      )}
      {verify.isError && (
        <Callout className="mb-4" tone="bad" title="The chain was not checked">
          {errorMessage(verify.error)}
        </Callout>
      )}
      <div className="mb-4 grid max-w-xl grid-cols-2 gap-3">
        <FormField label="Actor">
          {(id) => (
            <Input
              id={id}
              placeholder="username"
              value={actor}
              onChange={(event) => setActor(event.target.value)}
            />
          )}
        </FormField>
        <FormField label="Action" hint="A full action or a prefix, such as run or auth.login.">
          {(id) => (
            <Input
              id={id}
              placeholder="run"
              aria-invalid={!ACTION.test(action.trim())}
              value={action}
              onChange={(event) => setAction(event.target.value)}
            />
          )}
        </FormField>
      </div>
      {events.isPending && <Spinner />}
      {events.isError && (
        <Callout tone="bad" title="The audit log could not be loaded">
          {errorMessage(events.error)}
        </Callout>
      )}
      {events.isSuccess && rows.length === 0 && <EmptyState title="No matching entries" />}
      {rows.length > 0 && (
        <Card className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead className="border-b border-line text-left text-xs text-muted">
              <tr>
                <th className="px-3 py-2 font-medium">#</th>
                <th className="px-3 py-2 font-medium">Time</th>
                <th className="px-3 py-2 font-medium">Actor</th>
                <th className="px-3 py-2 font-medium">Action</th>
                <th className="px-3 py-2 font-medium">Resource</th>
                <th className="px-3 py-2 font-medium">Outcome</th>
                <th className="px-3 py-2 font-medium">Details</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {rows.map((event) => (
                <AuditRow key={event.seq} event={event} />
              ))}
            </tbody>
          </table>
        </Card>
      )}
      {events.hasNextPage && (
        <div className="mt-4 flex justify-center">
          <Button onClick={() => void events.fetchNextPage()} disabled={events.isFetchingNextPage}>
            Load older entries
          </Button>
        </div>
      )}
    </div>
  );
}

function AuditRow({ event }: { event: AuditEvent }) {
  const details = Object.entries(event.details);
  return (
    <tr className="align-top">
      <td className="tabular px-3 py-2 text-xs text-faint">{event.seq}</td>
      <td className="tabular whitespace-nowrap px-3 py-2 text-xs">{timestamp(event.ts)}</td>
      <td className="px-3 py-2 font-mono text-xs">
        {event.actor}
        {event.address && <span className="block text-faint">{event.address}</span>}
      </td>
      <td className="px-3 py-2 font-mono text-xs">{event.action}</td>
      <td className="max-w-56 truncate px-3 py-2 font-mono text-xs" title={event.resource}>
        {event.resource || "—"}
      </td>
      <td className="px-3 py-2">
        <Badge tone={OUTCOME_TONES[event.outcome] ?? "neutral"}>{event.outcome}</Badge>
      </td>
      <td className="px-3 py-2 text-xs text-muted">
        {details.map(([key, value]) => (
          <span key={key} className="block max-w-80 truncate" title={JSON.stringify(value)}>
            {key}: {typeof value === "string" ? value : JSON.stringify(value)}
          </span>
        ))}
      </td>
    </tr>
  );
}
