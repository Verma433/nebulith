import { cn } from "@/lib/cn";

export function Progress({
  value,
  label,
  tone = "accent",
  className,
}: {
  value: number | null;
  label: string;
  tone?: "accent" | "ok" | "warn" | "bad" | "muted";
  className?: string;
}) {
  const bar = {
    accent: "bg-accent",
    ok: "bg-ok",
    warn: "bg-warn",
    bad: "bg-bad",
    muted: "bg-faint",
  }[tone];
  const clamped = value == null ? null : Math.min(1, Math.max(0, value));
  return (
    <div
      role="progressbar"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={clamped == null ? undefined : Math.round(clamped * 100)}
      className={cn("h-1.5 w-full overflow-hidden rounded-full bg-raised", className)}
    >
      <div
        className={cn(
          "h-full rounded-full transition-[width] duration-500",
          bar,
          clamped == null && "w-1/3 animate-pulse",
        )}
        style={clamped == null ? undefined : { width: `${clamped * 100}%` }}
      />
    </div>
  );
}
