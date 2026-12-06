import { cn } from "@/lib/cn";

export function Switch({
  checked,
  onChange,
  disabled,
  id,
  label,
  className,
}: {
  checked: boolean;
  onChange: (checked: boolean) => void;
  disabled?: boolean;
  id?: string;
  label?: string;
  className?: string;
}) {
  return (
    <button
      id={id}
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={label}
      disabled={disabled}
      onClick={() => onChange(!checked)}
      className={cn(
        "relative inline-flex h-5 w-9 shrink-0 items-center rounded-full border transition-colors",
        "disabled:opacity-50",
        checked ? "border-accent bg-accent" : "border-line-strong bg-raised",
        className,
      )}
    >
      <span
        className={cn(
          "inline-block size-3.5 rounded-full shadow-sm transition-transform",
          checked ? "translate-x-[18px] bg-on-accent" : "translate-x-[2px] bg-surface",
        )}
      />
    </button>
  );
}
