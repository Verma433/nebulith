import { AlertTriangle, CheckCircle2, Info, XCircle } from "lucide-react";
import type { ReactNode } from "react";
import { cn } from "@/lib/cn";

type Tone = "info" | "ok" | "warn" | "bad";

const STYLES: Record<Tone, { box: string; icon: typeof Info }> = {
  info: { box: "border-info/30 bg-info-soft text-info", icon: Info },
  ok: { box: "border-ok/30 bg-ok-soft text-ok", icon: CheckCircle2 },
  warn: { box: "border-warn/30 bg-warn-soft text-warn", icon: AlertTriangle },
  bad: { box: "border-bad/30 bg-bad-soft text-bad", icon: XCircle },
};

export function Callout({
  tone = "info",
  title,
  children,
  actions,
  className,
}: {
  tone?: Tone;
  title: ReactNode;
  children?: ReactNode;
  actions?: ReactNode;
  className?: string;
}) {
  const { box, icon: Icon } = STYLES[tone];
  return (
    <div
      role={tone === "bad" ? "alert" : "status"}
      className={cn("flex gap-3 rounded-lg border p-3", box, className)}
    >
      <Icon className="mt-0.5 size-4 shrink-0" aria-hidden />
      <div className="min-w-0 flex-1 text-sm">
        <p className="font-medium">{title}</p>
        {children && <div className="mt-1 text-fg/80">{children}</div>}
      </div>
      {actions && <div className="flex shrink-0 items-start gap-2">{actions}</div>}
    </div>
  );
}
