export interface JsonSchema {
  $ref?: string;
  $defs?: Record<string, JsonSchema>;
  type?: string;
  title?: string;
  description?: string;
  docs?: string;
  browse?: Browse;
  default?: unknown;
  const?: unknown;
  enum?: (string | number)[];
  properties?: Record<string, JsonSchema>;
  required?: string[];
  items?: JsonSchema;
  additionalProperties?: boolean | JsonSchema;
  anyOf?: JsonSchema[];
  oneOf?: JsonSchema[];
  discriminator?: { propertyName: string; mapping?: Record<string, string> };
  minimum?: number;
  maximum?: number;
  exclusiveMinimum?: number;
  exclusiveMaximum?: number;
  minLength?: number;
  pattern?: string;
  minItems?: number;
}

export type Browse = "file" | "directory";

export interface FieldInfo {
  description?: string;
  docs?: string;
  browse?: Browse;
  hasDefault: boolean;
  default?: unknown;
  nullable: boolean;
}

export interface Property {
  key: string;
  schema: JsonSchema;
  required: boolean;
}

export interface Variant {
  value: string;
  label: string;
  schema: JsonSchema;
}

export type FieldKind =
  | { kind: "text"; schema: JsonSchema }
  | { kind: "number"; integer: boolean; schema: JsonSchema }
  | { kind: "boolean" }
  | { kind: "enum"; options: (string | number)[] }
  | { kind: "const"; value: unknown }
  | { kind: "object"; properties: Property[] }
  | { kind: "union"; discriminator: string; variants: Variant[] }
  | { kind: "list"; items: JsonSchema }
  | { kind: "map"; values: JsonSchema }
  | { kind: "choice"; options: JsonSchema[] }
  | { kind: "json" };

export type Field = FieldKind & { info: FieldInfo };

const ANNOTATIONS = ["description", "docs", "browse", "default"] as const;

export function resolve(node: JsonSchema, root: JsonSchema): JsonSchema {
  if (!node.$ref) return node;
  const name = node.$ref.replace(/^#\/\$defs\//, "");
  const target = root.$defs?.[name];
  if (!target) throw new Error(`unknown schema reference ${node.$ref}`);
  const { $ref: _ref, ...annotations } = node;
  return { ...resolve(target, root), ...annotations };
}

export function classify(node: JsonSchema, root: JsonSchema): Field {
  const schema = resolve(node, root);
  const info: FieldInfo = {
    description: schema.description,
    docs: schema.docs,
    browse: schema.browse,
    hasDefault: "default" in schema,
    default: schema.default,
    nullable: false,
  };

  if (schema.anyOf) {
    const alternatives = schema.anyOf.filter((option) => option.type !== "null");
    info.nullable = alternatives.length < schema.anyOf.length;
    const [only] = alternatives;
    if (alternatives.length === 1 && only) {
      const inner = classify(withAnnotations(only, schema), root);
      return { ...inner, info: { ...inner.info, nullable: info.nullable } };
    }
    return { kind: "choice", options: alternatives.map((option) => resolve(option, root)), info };
  }

  if (schema.oneOf && schema.discriminator) {
    const discriminator = schema.discriminator.propertyName;
    const variants = schema.oneOf.map((option) => {
      const variant = resolve(option, root);
      const tag = variant.properties?.[discriminator];
      const value = String(tag?.const ?? "");
      return { value, label: sentence(tag?.description) ?? value, schema: variant };
    });
    return { kind: "union", discriminator, variants, info };
  }

  if ("const" in schema) return { kind: "const", value: schema.const, info };
  if (schema.enum) return { kind: "enum", options: schema.enum, info };

  switch (schema.type) {
    case "string":
      return { kind: "text", schema, info };
    case "integer":
    case "number":
      return { kind: "number", integer: schema.type === "integer", schema, info };
    case "boolean":
      return { kind: "boolean", info };
    case "array":
      return schema.items ? { kind: "list", items: schema.items, info } : { kind: "json", info };
    case "object":
      if (schema.properties) return { kind: "object", properties: properties(schema), info };
      if (typeof schema.additionalProperties === "object") {
        return { kind: "map", values: schema.additionalProperties, info };
      }
      return { kind: "json", info };
    default:
      return { kind: "json", info };
  }
}

export function properties(schema: JsonSchema): Property[] {
  const required = new Set(schema.required ?? []);
  return Object.entries(schema.properties ?? {}).map(([key, value]) => ({
    key,
    schema: value,
    required: required.has(key),
  }));
}

export function variantOf(field: Extract<Field, { kind: "union" }>, value: unknown): Variant {
  const tag =
    typeof value === "string"
      ? value
      : isRecord(value)
        ? value[field.discriminator]
        : isRecord(field.info.default)
          ? field.info.default[field.discriminator]
          : undefined;
  return field.variants.find((variant) => variant.value === tag) ?? (field.variants[0] as Variant);
}

export function matches(option: JsonSchema, value: unknown): boolean {
  if ("const" in option) return value === option.const;
  switch (option.type) {
    case "string":
      return typeof value === "string";
    case "integer":
    case "number":
      return typeof value === "number";
    case "boolean":
      return typeof value === "boolean";
    case "array":
      return Array.isArray(value);
    case "object":
      return isRecord(value);
    default:
      return false;
  }
}

export function optionLabel(option: JsonSchema): string {
  if ("const" in option) return String(option.const);
  if (option.type === "array") return "list";
  if (option.type === "object") return "inline";
  if (option.type === "string") return "path";
  return option.type ?? "value";
}

export function emptyValue(node: JsonSchema, root: JsonSchema): unknown {
  const field = classify(node, root);
  switch (field.kind) {
    case "union": {
      const first = field.variants[0];
      return first ? { [field.discriminator]: first.value } : {};
    }
    case "object":
    case "map":
    case "json":
      return {};
    case "list":
      return [];
    case "boolean":
      return false;
    case "number":
      return 0;
    case "enum":
      return field.options[0];
    case "const":
      return field.value;
    case "choice":
      return field.options[0] ? emptyValue(field.options[0], root) : null;
    default:
      return "";
  }
}

export function rangeHint(schema: JsonSchema): string | null {
  const parts: string[] = [];
  if (schema.minimum != null) parts.push(`≥ ${schema.minimum}`);
  if (schema.exclusiveMinimum != null) parts.push(`> ${schema.exclusiveMinimum}`);
  if (schema.maximum != null) parts.push(`≤ ${schema.maximum}`);
  if (schema.exclusiveMaximum != null) parts.push(`< ${schema.exclusiveMaximum}`);
  return parts.length ? parts.join(", ") : null;
}

export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

const WORDS: Record<string, string> = {
  id: "ID",
  gpus: "GPUs",
  gpu: "GPU",
  cpu: "CPU",
  lr: "LR",
  dir: "directory",
  fsdp: "FSDP",
  hf: "HF",
  rslora: "rsLoRA",
  qos: "QoS",
  url: "URL",
  bf16: "bf16",
  r: "rank (r)",
};

export function humanize(key: string): string {
  const words = key.split("_").map((word) => WORDS[word] ?? word);
  const [first = "", ...rest] = words;
  const head =
    first === first.toUpperCase() ? first : first.charAt(0).toUpperCase() + first.slice(1);
  return [head, ...rest].join(" ");
}

function sentence(text: string | undefined): string | undefined {
  return text?.replace(/\.$/, "");
}

function withAnnotations(node: JsonSchema, outer: JsonSchema): JsonSchema {
  const merged: JsonSchema = { ...node };
  for (const key of ANNOTATIONS) {
    if (key in outer) (merged as Record<string, unknown>)[key] = outer[key];
  }
  return merged;
}
