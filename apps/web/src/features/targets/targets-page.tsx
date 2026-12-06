import { Cpu, HardDrive, MemoryStick, RefreshCw, Server } from "lucide-react";
import type { ReactNode } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Callout } from "@/components/ui/callout";
import { Card, CardBody, CardHeader } from "@/components/ui/card";
import { EmptyState, PageHeader, Spinner } from "@/components/ui/misc";
import { Progress } from "@/components/ui/progress";
import { errorMessage } from "@/lib/api/errors";
import { useHardware, useTargets } from "@/lib/api/hooks";
import type { Hardware, Target } from "@/lib/api/types";
import { cn } from "@/lib/cn";
import { bytes, timestamp } from "@/lib/format";

export function TargetsPage() {
  const targets = useTargets();
  return (
    <div>
      <PageHeader
        title="Compute targets"
        description="Machines that run training. Hardware is detected on each target; recommendations stay advisory."
      />
      {targets.isPending && <Spinner label="Loading targets" />}
      {targets.isError && (
        <Callout tone="bad" title="Could not load targets">
          {errorMessage(targets.error)}
        </Callout>
      )}
      {targets.data?.length === 0 && (
        <Card>
          <EmptyState
            icon={<Server />}
            title="No targets"
            description="The control plane has no compute targets registered."
          />
        </Card>
      )}
      <div className="space-y-6">
        {targets.data?.map((target) => (
          <TargetPanel key={target.name} target={target} />
        ))}
      </div>
    </div>
  );
}

function TargetPanel({ target }: { target: Target }) {
  const hardware = useHardware(target.name, target.connected);
  return (
    <section aria-labelledby={`target-${target.name}`}>
      <div className="mb-3 flex flex-wrap items-center gap-3">
        <h2 id={`target-${target.name}`} className="text-base font-semibold">
          {target.name}
        </h2>
        <Badge>{target.kind}</Badge>
        <Badge tone={target.connected ? "ok" : "bad"}>
          <span className="size-1.5 rounded-full bg-current" aria-hidden />
          {target.connected ? "Connected" : "Offline"}
        </Badge>
        {target.connected && (
          <Button
            size="sm"
            variant="ghost"
            className="ml-auto"
            onClick={() => void hardware.refetch()}
            disabled={hardware.isFetching}
          >
            <RefreshCw className={cn(hardware.isFetching && "animate-spin")} />
            Re-detect
          </Button>
        )}
      </div>
      {!target.connected && (
        <Callout tone="bad" title="Target unreachable">
          {target.error ?? "No connection to the agent."}
        </Callout>
      )}
      {target.connected && hardware.isPending && (
        <Card>
          <CardBody className="flex items-center gap-2 text-sm text-muted">
            <Spinner /> Detecting hardware…
          </CardBody>
        </Card>
      )}
      {hardware.isError && (
        <Callout tone="bad" title="Hardware detection failed">
          {errorMessage(hardware.error)}
        </Callout>
      )}
      {hardware.data && <HardwareView hardware={hardware.data} />}
    </section>
  );
}

export function HardwareView({ hardware }: { hardware: Hardware }) {
  const { memory } = hardware;
  return (
    <div className="grid gap-4 lg:grid-cols-3">
      <Card className="lg:col-span-3">
        <CardHeader
          title={
            <span className="flex items-center gap-2">
              <GpuIcon />
              Accelerators
            </span>
          }
          description={
            hardware.gpus.length
              ? [
                  hardware.gpu_driver_version && `driver ${hardware.gpu_driver_version}`,
                  hardware.cuda_driver_version && `CUDA ${hardware.cuda_driver_version}`,
                ]
                  .filter(Boolean)
                  .join(" · ") || undefined
              : "No GPU detected. Runs on this target train on the CPU."
          }
        />
        <CardBody>
          {hardware.gpus.length > 0 && (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead className="text-xs text-muted">
                  <tr className="border-b border-line">
                    <th className="py-2 pr-4 font-medium">#</th>
                    <th className="py-2 pr-4 font-medium">Device</th>
                    <th className="py-2 pr-4 font-medium">Backend</th>
                    <th className="py-2 pr-4 font-medium">Compute capability</th>
                    <th className="w-64 py-2 font-medium">Memory</th>
                  </tr>
                </thead>
                <tbody>
                  {hardware.gpus.map((gpu) => {
                    const used =
                      gpu.memory_free_bytes != null
                        ? gpu.memory_total_bytes - gpu.memory_free_bytes
                        : null;
                    return (
                      <tr key={gpu.index} className="border-b border-line last:border-0">
                        <td className="tabular py-2.5 pr-4 text-muted">{gpu.index}</td>
                        <td className="py-2.5 pr-4 font-medium">{gpu.name}</td>
                        <td className="py-2.5 pr-4 font-mono text-xs uppercase text-muted">
                          {gpu.accelerator}
                        </td>
                        <td className="tabular py-2.5 pr-4 text-muted">
                          {gpu.compute_capability?.join(".") ?? "—"}
                        </td>
                        <td className="py-2.5">
                          <Usage
                            used={used}
                            total={gpu.memory_total_bytes}
                            label={`GPU ${gpu.index} memory`}
                          />
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </CardBody>
      </Card>
      <InfoCard icon={<Cpu />} title="Processor">
        <Row label="Model" value={hardware.cpu.name} />
        <Row label="Architecture" value={hardware.cpu.architecture} />
        <Row
          label="Cores"
          value={`${hardware.cpu.physical_cores} physical, ${hardware.cpu.logical_cores} logical`}
        />
      </InfoCard>
      <InfoCard icon={<MemoryStick />} title="Memory">
        <Usage
          used={memory.total_bytes - memory.available_bytes}
          total={memory.total_bytes}
          label="System memory"
        />
        <Row label="Available" value={bytes(memory.available_bytes)} />
      </InfoCard>
      <InfoCard icon={<Server />} title="System">
        <Row label="Host" value={hardware.hostname} />
        <Row label="OS" value={`${hardware.os} ${hardware.os_version}`} />
        <Row label="Python" value={hardware.python_version} />
        <Row label="Detected" value={timestamp(hardware.captured_at)} />
      </InfoCard>
      {hardware.disks.length > 0 && (
        <InfoCard icon={<HardDrive />} title="Storage" className="lg:col-span-3">
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {hardware.disks.map((disk) => (
              <div key={disk.path}>
                <p className="mb-1 truncate font-mono text-xs text-muted" title={disk.path}>
                  {disk.path}
                </p>
                <Usage
                  used={disk.total_bytes - disk.free_bytes}
                  total={disk.total_bytes}
                  label={`Disk ${disk.path}`}
                />
              </div>
            ))}
          </div>
        </InfoCard>
      )}
    </div>
  );
}

function InfoCard({
  icon,
  title,
  children,
  className,
}: {
  icon: ReactNode;
  title: string;
  children: ReactNode;
  className?: string;
}) {
  return (
    <Card className={className}>
      <CardHeader
        title={
          <span className="flex items-center gap-2 [&_svg]:size-4 [&_svg]:text-muted">
            {icon}
            {title}
          </span>
        }
      />
      <CardBody className="space-y-2 text-sm">{children}</CardBody>
    </Card>
  );
}

function Row({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-start justify-between gap-3 text-xs">
      <span className="text-muted">{label}</span>
      <span className="text-right break-words">{value}</span>
    </div>
  );
}

function Usage({ used, total, label }: { used: number | null; total: number; label: string }) {
  const share = used == null ? null : used / total;
  return (
    <div>
      <Progress
        value={share ?? 0}
        tone={share != null && share > 0.9 ? "warn" : "accent"}
        label={label}
      />
      <p className="tabular mt-1 text-xs text-muted">
        {used == null ? `${bytes(total)} total` : `${bytes(used)} used of ${bytes(total)}`}
      </p>
    </div>
  );
}

function GpuIcon() {
  return (
    <svg
      viewBox="0 0 24 24"
      className="size-4 text-muted"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      aria-hidden
    >
      <rect x="2" y="6" width="20" height="12" rx="2" />
      <circle cx="9" cy="12" r="2.5" />
      <path d="M15 10h3M15 14h3M6 18v2M18 18v2" />
    </svg>
  );
}
