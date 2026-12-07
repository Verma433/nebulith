import { createContext, type ReactNode, useContext } from "react";
import type { Issue, Spec } from "@/lib/api/types";
import type { Path } from "@/lib/spec/paths";
import type { Browse, JsonSchema } from "@/lib/spec/schema";

export interface BrowseRequest {
  kind: Browse;
  value: string | undefined;
  onPick: (path: string) => void;
}

export interface FormExtensions {
  browse?: (request: BrowseRequest) => void;
  itemActions?: (path: Path) => ReactNode;
  after?: (path: Path) => ReactNode;
  sectionEnd?: (section: string) => ReactNode;
}

export interface FormContextValue {
  root: JsonSchema;
  spec: Spec;
  issues: ReadonlyMap<string, Issue[]>;
  set: (path: Path, value: unknown) => void;
  unset: (path: Path, floor: number) => void;
  extensions?: FormExtensions;
}

export const FormContext = createContext<FormContextValue | null>(null);

export function useForm(): FormContextValue {
  const value = useContext(FormContext);
  if (!value) throw new Error("useForm must be used inside a spec form");
  return value;
}

export function groupIssues(issues: readonly Issue[]): Map<string, Issue[]> {
  const grouped = new Map<string, Issue[]>();
  for (const issue of issues) {
    grouped.set(issue.path, [...(grouped.get(issue.path) ?? []), issue]);
  }
  return grouped;
}
