import { useEffect, useRef, useState } from "react";
import { Textarea } from "@/components/ui/input";
import type { Spec } from "@/lib/api/types";
import { deepEqual } from "@/lib/spec/paths";
import { fromYaml, toYaml } from "@/lib/spec/yaml";

export function YamlEditor({ spec, onChange }: { spec: Spec; onChange: (spec: Spec) => void }) {
  const [text, setText] = useState(() => toYaml(spec));
  const [error, setError] = useState<{ message: string; line?: number } | null>(null);
  const lastEmitted = useRef<Spec>(spec);

  useEffect(() => {
    if (deepEqual(spec, lastEmitted.current)) return;
    lastEmitted.current = spec;
    setText(toYaml(spec));
    setError(null);
  }, [spec]);

  function edit(next: string) {
    setText(next);
    const parsed = fromYaml(next);
    if (!parsed.ok) {
      setError({ message: parsed.error, line: parsed.line });
      return;
    }
    setError(null);
    lastEmitted.current = parsed.spec;
    onChange(parsed.spec);
  }

  const lines = text.split("\n").length;

  return (
    <div className="overflow-hidden rounded-lg border border-line bg-surface shadow-xs">
      <div className="flex">
        <div
          aria-hidden
          className="tabular select-none border-r border-line bg-raised/60 px-2 py-2 text-right font-mono text-xs leading-5 text-faint"
        >
          {Array.from({ length: lines }, (_, index) => (
            // biome-ignore lint/suspicious/noArrayIndexKey: line numbers are positional
            <div key={index} className={error?.line === index + 1 ? "text-bad" : undefined}>
              {index + 1}
            </div>
          ))}
        </div>
        <Textarea
          aria-label="Job spec YAML"
          aria-invalid={error != null}
          value={text}
          spellCheck={false}
          wrap="off"
          rows={Math.max(24, lines + 2)}
          onChange={(event) => edit(event.target.value)}
          onKeyDown={(event) => {
            if (event.key !== "Tab") return;
            event.preventDefault();
            const target = event.currentTarget;
            const { selectionStart, selectionEnd } = target;
            edit(`${text.slice(0, selectionStart)}  ${text.slice(selectionEnd)}`);
            requestAnimationFrame(() =>
              target.setSelectionRange(selectionStart + 2, selectionStart + 2),
            );
          }}
          className="resize-none rounded-none border-0 font-mono text-xs leading-5 shadow-none focus:ring-0"
        />
      </div>
      {error && (
        <p role="alert" className="border-t border-line bg-bad-soft px-3 py-2 text-xs text-bad">
          {error.line ? `Line ${error.line}: ` : ""}
          {error.message}
        </p>
      )}
    </div>
  );
}
