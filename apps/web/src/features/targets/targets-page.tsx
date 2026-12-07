import {
  Cpu,
  HardDrive,
  KeyRound,
  MemoryStick,
  Pencil,
  Plug,
  Plus,
  RefreshCw,
  Server,
  Share2,
  Trash2,
} from "lucide-react";
import { type ReactNode, useState } from "react";
import { Badge, type Tone } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Callout } from "@/components/ui/callout";
import { Card, CardBody, CardHeader } from "@/components/ui/card";
import { ConfirmDialog } from "@/components/ui/confirm";
import { EmptyState, PageHeader, Spinner } from "@/components/ui/misc";
import { Progress } from "@/components/ui/progress";
import { useAccess } from "@/features/session/use-access";
import { CloudCard } from "@/features/targets/cloud-card";
import { EngineCard } from "@/features/targets/engine-card";
import { PluginsCard } from "@/features/targets/plugins-card";
import { SharingDialog } from "@/features/targets/sharing-dialog";
import { TargetDialog } from "@/features/targets/target-dialog";
import { errorMessage } from "@/lib/api/errors";
import {
  useHardware,
  useReconnectTarget,
  useRemoveTarget,
  useTargets,
  useTrustTarget,
} from "@/lib/api/hooks";
import type { Hardware, SshSettings, Target, TargetState } from "@/lib/api/types";
import { cn } from "@/lib/cn";
import { bytes, timestamp } from "@/lib/format";

const STATUS: Record<TargetState, { tone: Tone; label: string }> = {
  connected: { tone: "ok", label: "Connected" },
  connecting: { tone: "info", label: "Connecting" },
  offline: { tone: "bad", label: "Offline" },
  untrusted: { tone: "warn", label: "Host key not trusted" },
  stopped: { tone: "neutral", label: "No instance" },
  provisioning: { tone: "info", label: "Starting instance" },
};

export function targetStatus(target: Pick<Target, "state">) {
  return STATUS[target.state ?? "connected"];
}

export function sshAddress(ssh: SshSettings) {
  const user = ssh.user ? `${ssh.user}@` : "";
  const port = ssh.port === 22 ? "" : `:${ssh.port}`;
  return `${user}${ssh.host}${port}`;
}

export function TargetsPage() {
  const targets = useTargets();
  const access = useAccess();
  const [adding, setAdding] = useState(false);
  return (
    <div>
      <PageHeader
        title="Compute targets"
        description="Machines that run training. Hardware is detected on each target; recommendations stay advisory."
        actions={
          access.admin && (
            <Button variant="primary" onClick={() => setAdding(true)}>
              <Plus />
              Add target
            </Button>
          )
        }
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
            description={
              access.admin
                ? "Add a Linux machine you can reach over SSH to train on it."
                : "No target is shared with you yet. Ask an administrator."
            }
          />
        </Card>
      )}
      <div className="space-y-8">
        {targets.data?.map((target) => (
          <TargetPanel key={target.name} target={target} />
        ))}
      </div>
      <TargetDialog open={adding} onClose={() => setAdding(false)} />
    </div>
  );
}

function TargetPanel({ target }: { target: Target }) {
  const hardware = useHardware(target.name, target.connected);
  const reconnect = useReconnectTarget(target.name);
  const access = useAccess();
  const [editing, setEditing] = useState(false);
  const [removing, setRemoving] = useState(false);
  const [sharing, setSharing] = useState(false);
  const status = targetStatus(target);
  const state = target.state ?? "connected";
  const waiting = state === "connecting" || state === "provisioning";
  const canReconnect = !waiting && !target.connected && state !== "stopped";
  return (
    <section aria-labelledby={`target-${target.name}`}>
      <div className="mb-3 flex flex-wrap items-center gap-3">
        <h2 id={`target-${target.name}`} className="text-base font-semibold">
          {target.name}
        </h2>
        <Badge>{target.kind}</Badge>
        <Badge tone={status.tone}>
          {waiting ? (
            <Spinner />
          ) : (
            <span className="size-1.5 rounded-full bg-current" aria-hidden />
          )}
          {status.label}
        </Badge>
        {target.ssh && (
          <span className="font-mono text-xs text-muted">{sshAddress(target.ssh)}</span>
        )}
        {target.cloud && (
          <span className="font-mono text-xs text-muted">{target.cloud.provider}</span>
        )}
        <div className="ml-auto flex flex-wrap items-center gap-1">
          {target.connected && (
            <Button
              size="sm"
              variant="ghost"
              onClick={() => void hardware.refetch()}
              disabled={hardware.isFetching}
            >
              <RefreshCw className={cn(hardware.isFetching && "animate-spin")} />
              Re-detect
            </Button>
          )}
          {canReconnect && (
            <Button
              size="sm"
              variant="ghost"
              onClick={() => reconnect.mutate(undefined)}
              disabled={reconnect.isPending}
            >
              <Plug />
              Reconnect
            </Button>
          )}
          {access.admin && access.multiUser && (
            <Button size="sm" variant="ghost" onClick={() => setSharing(true)}>
              <Share2 />
              Share
            </Button>
          )}
          {access.admin && !target.builtin && (
            <>
              <Button size="sm" variant="ghost" onClick={() => setEditing(true)}>
                <Pencil />
                Edit
              </Button>
              <Button size="sm" variant="ghost" onClick={() => setRemoving(true)}>
                <Trash2 />
                Remove
              </Button>
            </>
          )}
        </div>
      </div>
      {access.admin && access.multiUser && target.access && (
        <p className="mb-3 text-xs text-muted">
          {target.access.groups?.length
            ? `Shared with ${target.access.groups.join(", ")}`
            : "Shared with nobody; only administrators use it."}
          {target.access.roots?.length ? ` · data folders ${target.access.roots.join(", ")}` : ""}
        </p>
      )}
      {state === "untrusted" && access.admin && <TrustCallout target={target} />}
      {state === "connecting" && (
        <Card>
          <CardBody className="flex items-center gap-2 text-sm text-muted">
            <Spinner />
            {target.builtin
              ? "Starting the agent…"
              : "Connecting. The first connection installs the agent on the target and can take a few minutes."}
          </CardBody>
        </Card>
      )}
      {state === "stopped" && target.error && (
        <Callout tone="warn" title="No instance is running">
          <p className="whitespace-pre-wrap">{target.error}</p>
        </Callout>
      )}
      {target.cloud && target.cloud_status && (
        <div className="mb-4">
          <CloudCard
            name={target.name}
            settings={target.cloud}
            status={target.cloud_status}
            manage={access.admin}
          />
        </div>
      )}
      {state === "offline" && (
        <Callout tone="bad" title="Target unreachable">
          <p className="whitespace-pre-wrap">{target.error ?? "No connection to the agent."}</p>
          {!target.builtin && (
            <p className="mt-2">Nebulith keeps retrying. Reconnect now after fixing the cause.</p>
          )}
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
      {target.connected && hardware.data && <HardwareView hardware={hardware.data} />}
      {target.connected && (
        <div className="mt-4">
          <EngineCard target={target.name} manage={access.admin} />
        </div>
      )}
      {target.connected && (
        <div className="mt-4">
          <PluginsCard target={target.name} />
        </div>
      )}
      <TargetDialog open={editing} target={target} onClose={() => setEditing(false)} />
      <RemoveTarget target={target} open={removing} onClose={() => setRemoving(false)} />
      <SharingDialog target={target} open={sharing} onClose={() => setSharing(false)} />
    </section>
  );
}

function TrustCallout({ target }: { target: Target }) {
  const trust = useTrustTarget(target.name);
  const fingerprint = target.fingerprint ?? "";
  return (
    <Callout tone="warn" title="Confirm the host key">
      <div className="space-y-3">
        <p>
          This is the first connection to <strong>{target.ssh?.host}</strong>. Check that the key it
          presented is the one on the machine before trusting it, for example by running{" "}
          <code className="font-mono text-xs">
            ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub
          </code>{" "}
          on the target.
        </p>
        <p className="flex items-center gap-2 break-all font-mono text-xs">
          <KeyRound className="size-4 shrink-0" aria-hidden />
          <span data-testid="host-fingerprint">{fingerprint}</span>
        </p>
        {trust.isError && <p className="text-bad">{errorMessage(trust.error)}</p>}
        <Button
          size="sm"
          variant="primary"
          onClick={() => trust.mutate(fingerprint)}
          disabled={!fingerprint || trust.isPending}
        >
          Trust this key and connect
        </Button>
      </div>
    </Callout>
  );
}

function RemoveTarget({
  target,
  open,
  onClose,
}: {
  target: Target;
  open: boolean;
  onClose: () => void;
}) {
  const remove = useRemoveTarget(target.name);
  return (
    <ConfirmDialog
      open={open}
      title="Remove target"
      confirmLabel="Remove target"
      pending={remove.isPending}
      error={remove.isError ? errorMessage(remove.error) : undefined}
      onClose={onClose}
      onConfirm={() => remove.mutate(undefined, { onSuccess: onClose })}
    >
      <p>
        Remove <strong>{target.name}</strong> from Nebulith? Runs and checkpoints in the work folder
        on the target stay in place; its agent is stopped.
      </p>
    </ConfirmDialog>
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
