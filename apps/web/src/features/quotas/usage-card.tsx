import { Callout } from "@/components/ui/callout";
import { Card, CardBody, CardHeader } from "@/components/ui/card";
import { Spinner, Stat } from "@/components/ui/misc";
import { Progress } from "@/components/ui/progress";
import { useUsage } from "@/lib/api/account-hooks";
import { errorMessage } from "@/lib/api/errors";
import type { QuotaUsage } from "@/lib/api/types";
import { bytes } from "@/lib/format";
import { hours, meters, quotaLabel } from "./quota";

export function UsageCard({ username = null }: { username?: string | null }) {
  const usage = useUsage(username);
  const title = username ? `Usage of ${username}` : "Usage";

  return (
    <Card>
      <CardHeader
        title={title}
        description={
          usage.data
            ? `GPU hours count in ${usage.data.period} (UTC). Storage is measured on the targets.`
            : undefined
        }
      />
      <CardBody className="space-y-5">
        {usage.isPending && <Spinner />}
        {usage.isError && (
          <Callout tone="bad" title="Usage could not be loaded">
            {errorMessage(usage.error)}
          </Callout>
        )}
        {usage.data && (
          <>
            <dl className="grid grid-cols-3 gap-4">
              <Stat label="Running now" value={usage.data.used.concurrent_runs} />
              <Stat label="GPU hours" value={hours(usage.data.used.gpu_hours)} hint="this month" />
              <Stat label="Storage" value={bytes(usage.data.used.storage_bytes)} />
            </dl>
            {usage.data.quotas.length === 0 ? (
              <p className="text-sm text-muted">No quota applies.</p>
            ) : (
              usage.data.quotas.map((quota) => (
                <QuotaMeters key={`${quota.quota.kind}:${quota.quota.name}`} usage={quota} />
              ))
            )}
          </>
        )}
      </CardBody>
    </Card>
  );
}

function QuotaMeters({ usage }: { usage: QuotaUsage }) {
  const label = quotaLabel(usage.quota);
  const shared = usage.quota.kind === "group" && !usage.quota.per_member;
  return (
    <section aria-label={`Quota of ${label}`} className="space-y-2">
      <h3 className="text-sm font-medium text-fg">
        {label}
        {shared && (
          <span className="ml-2 text-xs font-normal text-muted">shared by its members</span>
        )}
      </h3>
      {meters(usage).map((meter) => (
        <div key={meter.label} className="space-y-1">
          <div className="flex justify-between text-xs">
            <span className="text-muted">{meter.label}</span>
            <span className={meter.reached ? "tabular text-bad" : "tabular text-fg"}>
              {meter.used} of {meter.limit}
            </span>
          </div>
          <Progress
            value={meter.fraction}
            tone={meter.reached ? "bad" : meter.fraction >= 0.8 ? "warn" : "accent"}
            label={`${meter.label} of ${label}`}
          />
        </div>
      ))}
      {usage.exceeded.map((reason) => (
        <p key={reason} className="text-xs text-bad">
          {reason.charAt(0).toUpperCase() + reason.slice(1)}.
        </p>
      ))}
    </section>
  );
}
