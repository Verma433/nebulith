import { Badge, type Tone } from "@/components/ui/badge";
import type { RunStatus } from "@/lib/api/types";
import { cn } from "@/lib/cn";

const STATUS: Record<RunStatus, { tone: Tone; label: string; pulse?: boolean }> = {
  queued: { tone: "neutral", label: "Queued" },
  provisioning: { tone: "warn", label: "Starting", pulse: true },
  running: { tone: "accent", label: "Running", pulse: true },
  paused: { tone: "info", label: "Paused" },
  succeeded: { tone: "ok", label: "Succeeded" },
  failed: { tone: "bad", label: "Failed" },
  cancelled: { tone: "neutral", label: "Cancelled" },
};

export function StatusBadge({ status, className }: { status: RunStatus; className?: string }) {
  const { tone, label, pulse } = STATUS[status];
  return (
    <Badge tone={tone} className={className}>
      <span
        className={cn("size-1.5 rounded-full bg-current", pulse && "animate-pulse")}
        aria-hidden
      />
      {label}
    </Badge>
  );
}

export function progressTone(status: RunStatus): "accent" | "ok" | "bad" | "muted" | "warn" {
  if (status === "succeeded") return "ok";
  if (status === "failed") return "bad";
  if (status === "cancelled" || status === "queued") return "muted";
  if (status === "provisioning" || status === "paused") return "warn";
  return "accent";
}
