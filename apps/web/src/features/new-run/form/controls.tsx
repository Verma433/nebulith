import { Plus, X } from "lucide-react";
import { type KeyboardEvent, useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { Input, Select, Textarea } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";
import { cn } from "@/lib/cn";
import { deepEqual } from "@/lib/spec/paths";
import type { Field } from "@/lib/spec/schema";
import { isRecord } from "@/lib/spec/schema";

export interface ControlProps<T = unknown> {
  id: string;
  field: Field;
  value: T | undefined;
  invalid: boolean;
  disabled?: boolean;
  label: string;
  onCommit: (value: T | undefined) => void;
}

export function placeholderOf(field: Field): string {
  if (!field.info.hasDefault || field.info.default == null) return "Not set";
  return typeof field.info.default === "object"
    ? JSON.stringify(field.info.default)
    : String(field.info.default);
}

export function TextControl({
  id,
  field,
  value,
  invalid,
  disabled,
  onCommit,
}: ControlProps<string>) {
  return (
    <Input
      id={id}
      value={value ?? ""}
      placeholder={placeholderOf(field)}
      aria-invalid={invalid}
      disabled={disabled}
      spellCheck={false}
      onChange={(event) => onCommit(event.target.value === "" ? undefined : event.target.value)}
    />
  );
}

export function NumberControl({
  id,
  field,
  value,
  invalid,
  disabled,
  onCommit,
}: ControlProps<number>) {
  const [text, setText] = useState(value == null ? "" : String(value));

  useEffect(() => {
    setText((current) =>
      Number(current) === value && current !== "" ? current : value == null ? "" : String(value),
    );
  }, [value]);

  return (
    <Input
      id={id}
      inputMode="decimal"
      className="tabular font-mono"
      value={text}
      placeholder={placeholderOf(field)}
      aria-invalid={invalid}
      disabled={disabled}
      onChange={(event) => {
        const next = event.target.value;
        setText(next);
        if (next.trim() === "") onCommit(undefined);
        else if (Number.isFinite(Number(next))) onCommit(Number(next));
      }}
    />
  );
}

export function BooleanControl({
  id,
  field,
  value,
  disabled,
  label,
  onCommit,
}: ControlProps<boolean>) {
  const checked = value ?? field.info.default === true;
  return <Switch id={id} label={label} checked={checked} disabled={disabled} onChange={onCommit} />;
}

export function EnumControl({
  id,
  field,
  value,
  invalid,
  disabled,
  onCommit,
}: ControlProps<string | number>) {
  if (field.kind !== "enum") return null;
  const current = value ?? field.info.default;
  return (
    <Select
      id={id}
      value={current == null ? "" : String(current)}
      aria-invalid={invalid}
      disabled={disabled}
      onChange={(event) => {
        const option = field.options.find((item) => String(item) === event.target.value);
        onCommit(option);
      }}
    >
      {current == null && (
        <option value="" disabled>
          Select…
        </option>
      )}
      {field.options.map((option) => (
        <option key={String(option)} value={String(option)}>
          {String(option)}
          {field.info.default === option ? " (default)" : ""}
        </option>
      ))}
    </Select>
  );
}

export function TagsControl({
  id,
  value,
  invalid,
  disabled,
  label,
  onCommit,
}: ControlProps<string[]>) {
  const [draft, setDraft] = useState("");
  const tags = value ?? [];

  function add() {
    const next = draft.trim();
    if (next && !tags.includes(next)) onCommit([...tags, next]);
    setDraft("");
  }

  function onKeyDown(event: KeyboardEvent<HTMLInputElement>) {
    if (event.key === "Enter" || event.key === ",") {
      event.preventDefault();
      add();
    } else if (event.key === "Backspace" && draft === "" && tags.length) {
      onCommit(tags.slice(0, -1));
    }
  }

  return (
    <div
      className={cn(
        "flex min-h-9 w-full flex-wrap items-center gap-1.5 rounded-md border border-line bg-surface px-1.5 py-1",
        "focus-within:border-accent focus-within:ring-2 focus-within:ring-accent/20",
        invalid && "border-bad",
      )}
    >
      {tags.map((tag) => (
        <span
          key={tag}
          className="inline-flex items-center gap-1 rounded bg-raised px-1.5 py-0.5 font-mono text-xs"
        >
          {tag}
          <button
            type="button"
            aria-label={`Remove ${tag}`}
            disabled={disabled}
            className="text-faint hover:text-fg"
            onClick={() => onCommit(tags.filter((item) => item !== tag))}
          >
            <X className="size-3" />
          </button>
        </span>
      ))}
      <input
        id={id}
        aria-label={label}
        value={draft}
        disabled={disabled}
        placeholder={tags.length ? "" : "Type and press Enter"}
        className="h-6 min-w-24 flex-1 bg-transparent px-1 text-sm outline-none placeholder:text-faint"
        onChange={(event) => setDraft(event.target.value)}
        onKeyDown={onKeyDown}
        onBlur={add}
      />
    </div>
  );
}

export function MapControl({
  id,
  value,
  disabled,
  onCommit,
}: ControlProps<Record<string, string>>) {
  const entries = Object.entries(value ?? {});
  const [pending, setPending] = useState({ key: "", value: "" });

  function update(next: [string, string][]) {
    onCommit(next.length ? Object.fromEntries(next) : undefined);
  }

  return (
    <div className="space-y-1.5">
      {entries.map(([key, item], index) => (
        <div key={key} className="flex items-center gap-1.5">
          <Input
            aria-label="Field"
            className="font-mono text-xs"
            defaultValue={key}
            disabled={disabled}
            onBlur={(event) => {
              const renamed = event.target.value.trim();
              if (renamed && renamed !== key) {
                update(entries.map((entry, i) => (i === index ? [renamed, entry[1]] : entry)));
              }
            }}
          />
          <span className="text-faint">→</span>
          <Input
            aria-label={`Column for ${key}`}
            className="font-mono text-xs"
            value={item}
            disabled={disabled}
            onChange={(event) =>
              update(
                entries.map((entry, i) => (i === index ? [entry[0], event.target.value] : entry)),
              )
            }
          />
          <Button
            size="icon"
            variant="ghost"
            aria-label={`Remove ${key}`}
            disabled={disabled}
            onClick={() => update(entries.filter((_, i) => i !== index))}
          >
            <X />
          </Button>
        </div>
      ))}
      <div className="flex items-center gap-1.5">
        <Input
          id={id}
          aria-label="New field"
          placeholder="field"
          className="font-mono text-xs"
          value={pending.key}
          disabled={disabled}
          onChange={(event) => setPending({ ...pending, key: event.target.value })}
        />
        <span className="text-faint">→</span>
        <Input
          aria-label="New column"
          placeholder="column"
          className="font-mono text-xs"
          value={pending.value}
          disabled={disabled}
          onChange={(event) => setPending({ ...pending, value: event.target.value })}
        />
        <Button
          size="icon"
          variant="ghost"
          aria-label="Add mapping"
          disabled={disabled || !pending.key.trim()}
          onClick={() => {
            update([...entries, [pending.key.trim(), pending.value]]);
            setPending({ key: "", value: "" });
          }}
        >
          <Plus />
        </Button>
      </div>
    </div>
  );
}

export function JsonControl({ id, value, invalid, disabled, onCommit }: ControlProps) {
  const [text, setText] = useState(() => stringify(value));
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setText((current) => (deepEqual(safeParse(current), value) ? current : stringify(value)));
  }, [value]);

  return (
    <div>
      <Textarea
        id={id}
        rows={Math.min(14, Math.max(3, text.split("\n").length))}
        className="font-mono text-xs"
        value={text}
        aria-invalid={invalid || error != null}
        disabled={disabled}
        spellCheck={false}
        onChange={(event) => setText(event.target.value)}
        onBlur={() => {
          if (text.trim() === "") {
            setError(null);
            onCommit(undefined);
            return;
          }
          try {
            const parsed: unknown = JSON.parse(text);
            setError(null);
            onCommit(parsed);
          } catch (cause) {
            setError(cause instanceof Error ? cause.message : "Invalid JSON");
          }
        }}
      />
      {error && <p className="mt-1 text-xs text-bad">{error}</p>}
    </div>
  );
}

function stringify(value: unknown): string {
  if (value === undefined) return "";
  return isRecord(value) || Array.isArray(value)
    ? JSON.stringify(value, null, 2)
    : JSON.stringify(value);
}

function safeParse(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return Symbol("invalid");
  }
}
