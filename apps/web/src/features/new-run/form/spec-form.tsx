import { ChevronDown } from "lucide-react";
import { useMemo } from "react";
import { Badge } from "@/components/ui/badge";
import type { Issue, Spec } from "@/lib/api/types";
import { cn } from "@/lib/cn";
import type { Path } from "@/lib/spec/paths";
import { humanize, type JsonSchema, properties, resolve } from "@/lib/spec/schema";
import { FormContext, type FormContextValue, type FormExtensions, groupIssues } from "./context";
import { FieldNode } from "./field-node";

const HIDDEN = new Set(["apiVersion", "kind"]);

export function sectionOf(path: string): string {
  return path.split(/[.[]/)[0] ?? "";
}

export function SpecForm({
  schema,
  spec,
  issues,
  collapsed,
  onToggle,
  onSet,
  onUnset,
  extensions,
}: {
  schema: JsonSchema;
  spec: Spec;
  issues: readonly Issue[];
  collapsed: readonly string[];
  onToggle: (section: string) => void;
  onSet: (path: Path, value: unknown) => void;
  onUnset: (path: Path, floor: number) => void;
  extensions?: FormExtensions;
}) {
  const grouped = useMemo(() => groupIssues(issues), [issues]);
  const context = useMemo<FormContextValue>(
    () => ({ root: schema, spec, issues: grouped, set: onSet, unset: onUnset, extensions }),
    [schema, spec, grouped, onSet, onUnset, extensions],
  );
  const sections = properties(schema).filter((property) => !HIDDEN.has(property.key));
  const counts = useMemo(() => {
    const result = new Map<string, number>();
    for (const issue of issues) {
      if (issue.severity !== "error") continue;
      const section = sectionOf(issue.path);
      result.set(section, (result.get(section) ?? 0) + 1);
    }
    return result;
  }, [issues]);

  return (
    <FormContext.Provider value={context}>
      <nav
        aria-label="Spec sections"
        className="sticky top-0 z-10 -mx-1 mb-4 flex flex-wrap gap-1 bg-canvas/90 px-1 py-2 backdrop-blur"
      >
        {sections.map(({ key }) => (
          <a
            key={key}
            href={`#section-${key}`}
            className="inline-flex items-center gap-1.5 rounded-md px-2 py-1 text-xs font-medium text-muted hover:bg-raised hover:text-fg"
          >
            {humanize(key)}
            {counts.get(key) ? (
              <span className="rounded-full bg-bad-soft px-1.5 text-[10px] text-bad">
                {counts.get(key)}
              </span>
            ) : null}
          </a>
        ))}
      </nav>
      <div className="space-y-4">
        {sections.map((property) => {
          const open = !collapsed.includes(property.key);
          const description = resolve(property.schema, schema).description;
          const errors = counts.get(property.key) ?? 0;
          return (
            <section
              key={property.key}
              id={`section-${property.key}`}
              aria-labelledby={`section-${property.key}-title`}
              className="scroll-mt-14 rounded-lg border border-line bg-surface shadow-xs"
            >
              <h2 id={`section-${property.key}-title`}>
                <button
                  type="button"
                  aria-expanded={open}
                  onClick={() => onToggle(property.key)}
                  className="flex w-full items-center gap-3 px-4 py-3 text-left"
                >
                  <ChevronDown
                    className={cn(
                      "size-4 shrink-0 text-faint transition-transform",
                      !open && "-rotate-90",
                    )}
                    aria-hidden
                  />
                  <span className="text-sm font-semibold text-fg">{humanize(property.key)}</span>
                  {property.required && <Badge>required</Badge>}
                  {description && (
                    <span className="hidden truncate text-xs text-muted sm:inline">
                      {description}
                    </span>
                  )}
                  {errors > 0 && (
                    <Badge tone="bad" className="ml-auto">
                      {errors} {errors === 1 ? "issue" : "issues"}
                    </Badge>
                  )}
                </button>
              </h2>
              {open && (
                <div className="border-t border-line px-4 pb-2">
                  <FieldNode
                    path={[property.key]}
                    schema={property.schema}
                    required={property.required}
                    floor={0}
                  />
                  {extensions?.sectionEnd?.(property.key)}
                </div>
              )}
            </section>
          );
        })}
      </div>
    </FormContext.Provider>
  );
}
