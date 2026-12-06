import { isRecord } from "./schema";

export type Path = readonly (string | number)[];

export function getAt(value: unknown, path: Path): unknown {
  let node = value;
  for (const key of path) {
    if (node == null || typeof node !== "object") return undefined;
    node = (node as Record<string | number, unknown>)[key];
  }
  return node;
}

export function setAt<T>(value: T, path: Path, next: unknown): T {
  if (path.length === 0) return next as T;
  const [key, ...rest] = path as [string | number, ...(string | number)[]];
  const container = cloneContainer(value, typeof key === "number");
  const child = (container as Record<string | number, unknown>)[key];
  (container as Record<string | number, unknown>)[key] = setAt(child, rest, next);
  return container as T;
}

export function unsetAt<T>(value: T, path: Path, floor = 0): T {
  if (path.length === 0 || getAt(value, path.slice(0, -1)) == null) return value;
  const parentPath = path.slice(0, -1);
  const key = path[path.length - 1] as string | number;
  const parent = cloneContainer(getAt(value, parentPath), typeof key === "number");
  if (Array.isArray(parent) && typeof key === "number") parent.splice(key, 1);
  else delete (parent as Record<string | number, unknown>)[key];
  const updated = setAt(value, parentPath, parent);
  const empty = isRecord(parent) && Object.keys(parent).length === 0;
  return empty && parentPath.length > floor ? unsetAt(updated, parentPath, floor) : updated;
}

export function issuePath(path: Path): string {
  return path.reduce<string>(
    (text, key) => (typeof key === "number" ? `${text}[${key}]` : text ? `${text}.${key}` : key),
    "",
  );
}

export function fieldId(path: Path): string {
  return `field-${issuePath(path) || "root"}`;
}

export function setDotted<T>(value: T, dotted: string, next: unknown): T {
  return setAt(value, dotted.split("."), next);
}

export function deepEqual(a: unknown, b: unknown): boolean {
  if (Object.is(a, b)) return true;
  if (typeof a !== "object" || typeof b !== "object" || a === null || b === null) return false;
  if (Array.isArray(a) !== Array.isArray(b)) return false;
  const keysA = Object.keys(a);
  const keysB = Object.keys(b);
  if (keysA.length !== keysB.length) return false;
  return keysA.every((key) =>
    deepEqual((a as Record<string, unknown>)[key], (b as Record<string, unknown>)[key]),
  );
}

function cloneContainer(value: unknown, asArray: boolean): unknown {
  if (Array.isArray(value)) return [...value];
  if (isRecord(value)) return { ...value };
  return asArray ? [] : {};
}
