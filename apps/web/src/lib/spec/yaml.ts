import { parse, stringify, YAMLParseError } from "yaml";
import type { Spec } from "@/lib/api/types";
import { isRecord } from "./schema";

export type ParseResult = { ok: true; spec: Spec } | { ok: false; error: string; line?: number };

export function toYaml(spec: Spec): string {
  return stringify(spec, { lineWidth: 0, aliasDuplicateObjects: false });
}

export function fromYaml(text: string): ParseResult {
  try {
    const value: unknown = parse(text);
    if (!isRecord(value))
      return { ok: false, error: "The document must be a mapping of spec sections." };
    return { ok: true, spec: value };
  } catch (error) {
    if (error instanceof YAMLParseError) {
      return {
        ok: false,
        error: error.message.split("\n")[0] ?? error.message,
        line: error.linePos?.[0]?.line,
      };
    }
    return { ok: false, error: String(error) };
  }
}
