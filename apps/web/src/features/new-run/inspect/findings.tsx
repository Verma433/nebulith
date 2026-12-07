import { AlertTriangle, Info, XCircle } from "lucide-react";
import type { ReactNode } from "react";
import type { Finding } from "@/lib/api/types";
import { cn } from "@/lib/cn";

const ICONS = {
  error: { icon: XCircle, tone: "text-bad", label: "Error" },
  warning: { icon: AlertTriangle, tone: "text-warn", label: "Warning" },
  info: { icon: Info, tone: "text-info", label: "Note" },
} as const;

export function FindingsList({
  findings,
  empty,
  action,
}: {
  findings: readonly Finding[];
  empty?: ReactNode;
  action?: (finding: Finding) => ReactNode;
}) {
  if (findings.length === 0) return empty ?? null;
  return (
    <ul className="space-y-2">
      {findings.map((finding) => {
        const { icon: Icon, tone, label } = ICONS[finding.severity];
        const rows = finding.rows ?? [];
        const total = finding.count ?? 1;
        return (
          <li key={finding.code} className="flex gap-2 text-xs">
            <Icon className={cn("mt-0.5 size-3.5 shrink-0", tone)} aria-label={label} />
            <div className="min-w-0 flex-1">
              <p className="text-fg">{finding.message}</p>
              {(total > 1 || rows.length > 0) && (
                <p className="tabular mt-0.5 text-faint">
                  {total > 1 && `${total.toLocaleString()} records`}
                  {total > 1 && rows.length > 0 && " · "}
                  {rows.length > 0 &&
                    `record ${rows.join(", ")}${total > rows.length ? ", …" : ""}`}
                </p>
              )}
              {action?.(finding)}
            </div>
          </li>
        );
      })}
    </ul>
  );
}
