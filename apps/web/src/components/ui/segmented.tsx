import { type ReactNode, useId } from "react";
import { cn } from "@/lib/cn";

export interface SegmentOption<T extends string> {
  value: T;
  label: ReactNode;
}

export function Segmented<T extends string>({
  legend,
  options,
  value,
  onChange,
  disabled,
  variant = "pill",
  className,
}: {
  legend: string;
  options: SegmentOption<T>[];
  value: T;
  onChange: (value: T) => void;
  disabled?: boolean;
  variant?: "pill" | "tiles";
  className?: string;
}) {
  const name = useId();
  const tiles = variant === "tiles";
  return (
    <fieldset
      disabled={disabled}
      className={cn(
        tiles
          ? "grid grid-cols-3 gap-2"
          : "inline-flex rounded-md border border-line bg-raised p-0.5",
        className,
      )}
    >
      <legend className="sr-only">{legend}</legend>
      {options.map((option) => {
        const selected = option.value === value;
        return (
          <label
            key={option.value}
            className={cn(
              "cursor-pointer transition-colors has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-accent has-[:disabled]:cursor-default",
              tiles
                ? "flex flex-col items-center gap-1.5 rounded-lg border px-3 py-3 text-sm [&_svg]:size-4"
                : "rounded px-2.5 py-1 font-mono text-xs",
              tiles
                ? selected
                  ? "border-accent bg-accent-soft text-accent"
                  : "border-line text-muted hover:border-line-strong hover:text-fg"
                : selected
                  ? "bg-surface text-fg shadow-xs"
                  : "text-muted hover:text-fg",
            )}
          >
            <input
              type="radio"
              name={name}
              value={option.value}
              checked={selected}
              onChange={() => onChange(option.value)}
              className="sr-only"
            />
            {option.label}
          </label>
        );
      })}
    </fieldset>
  );
}
