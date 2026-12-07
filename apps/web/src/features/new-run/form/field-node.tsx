import { ExternalLink, FolderOpen, Plus, RotateCcw, Trash2 } from "lucide-react";
import { type ReactNode, useMemo } from "react";
import { Button } from "@/components/ui/button";
import { Select } from "@/components/ui/input";
import { Segmented } from "@/components/ui/segmented";
import { Switch } from "@/components/ui/switch";
import { cn } from "@/lib/cn";
import { deepEqual, fieldId, getAt, issuePath, type Path } from "@/lib/spec/paths";
import {
  classify,
  emptyValue,
  type Field,
  humanize,
  isRecord,
  type JsonSchema,
  matches,
  optionLabel,
  rangeHint,
  variantOf,
} from "@/lib/spec/schema";
import { FormContext, type FormContextValue, useForm } from "./context";
import {
  BooleanControl,
  type ControlProps,
  EnumControl,
  JsonControl,
  MapControl,
  NumberControl,
  TagsControl,
  TextControl,
} from "./controls";

interface NodeProps {
  path: Path;
  schema: JsonSchema;
  required: boolean;
  floor: number;
}

export function FieldNode(props: NodeProps) {
  const { root } = useForm();
  const field = useMemo(() => classify(props.schema, root), [props.schema, root]);

  switch (field.kind) {
    case "const":
      return null;
    case "object":
      if (field.info.nullable) return <OptionalGroup {...props} field={field} />;
      return props.path.length === 1 ? (
        <ObjectFields {...props} field={field} />
      ) : (
        <Group path={props.path} field={field}>
          <ObjectFields {...props} field={field} />
        </Group>
      );
    case "union":
      return <UnionField {...props} field={field} />;
    case "list": {
      const items = classify(field.items, root);
      if (items.kind === "object" || items.kind === "union") {
        return <ListField {...props} field={field} />;
      }
      return <ScalarField {...props} field={field} />;
    }
    default:
      return <ScalarField {...props} field={field} />;
  }
}

export function ObjectFields({
  path,
  field,
  floor,
}: NodeProps & { field: Extract<Field, { kind: "object" }> }) {
  return (
    <>
      {field.properties.map((property) => (
        <FieldNode
          key={property.key}
          path={[...path, property.key]}
          schema={property.schema}
          required={property.required}
          floor={floor}
        />
      ))}
    </>
  );
}

function ScalarField({ path, required, floor, field }: NodeProps & { field: Field }) {
  const form = useForm();
  const value = getAt(form.spec, path);
  const id = `${fieldId(path)}-input`;
  const label = humanize(String(path.at(-1)));
  const issues = form.issues.get(issuePath(path)) ?? [];
  const isNull = value === null && field.info.nullable && field.info.default !== null;
  const browse = field.kind === "text" ? field.info.browse : undefined;
  const picker = form.extensions?.browse;

  function commit(next: unknown) {
    const removable =
      !required &&
      (next === undefined || (field.info.hasDefault && deepEqual(next, field.info.default)));
    if (removable) form.unset(path, floor);
    else form.set(path, next);
  }

  return (
    <FieldRow
      path={path}
      field={field}
      required={required}
      modified={value !== undefined}
      onReset={() => form.unset(path, floor)}
      controlId={id}
      extra={
        <>
          {browse && picker && (
            <Button
              size="icon"
              className="h-9 w-9"
              aria-label={`Browse for ${label.toLowerCase()}`}
              title={browse === "directory" ? "Choose a folder" : "Choose a file"}
              disabled={isNull}
              onClick={() =>
                picker({
                  kind: browse,
                  value: typeof value === "string" ? value : undefined,
                  onPick: commit,
                })
              }
            >
              <FolderOpen />
            </Button>
          )}
          {field.info.nullable && field.info.default !== null && field.info.hasDefault && (
            <label className="inline-flex items-center gap-1.5 text-xs text-muted">
              <input
                type="checkbox"
                className="accent-[var(--accent)]"
                checked={isNull}
                onChange={(event) =>
                  event.target.checked ? form.set(path, null) : form.unset(path, floor)
                }
              />
              null
            </label>
          )}
        </>
      }
    >
      {renderControl({
        id,
        field,
        value: isNull ? undefined : value,
        invalid: issues.some((issue) => issue.severity === "error"),
        disabled: isNull,
        label,
        onCommit: commit,
      })}
    </FieldRow>
  );
}

export function renderControl(props: ControlProps): ReactNode {
  switch (props.field.kind) {
    case "text":
      return <TextControl {...(props as ControlProps<string>)} />;
    case "number":
      return <NumberControl {...(props as ControlProps<number>)} />;
    case "boolean":
      return <BooleanControl {...(props as ControlProps<boolean>)} />;
    case "enum":
      return <EnumControl {...(props as ControlProps<string | number>)} />;
    case "list":
      return <TagsControl {...(props as ControlProps<string[]>)} />;
    case "map":
      return <MapControl {...(props as ControlProps<Record<string, string>>)} />;
    case "choice":
      return <ChoiceControl {...props} />;
    default:
      return <JsonControl {...props} />;
  }
}

function ChoiceControl(props: ControlProps) {
  const { root } = useForm();
  const field = props.field;
  if (field.kind !== "choice") return null;
  const current = props.value ?? field.info.default;
  const active = field.options.find((option) => matches(option, current)) ?? field.options[0];
  if (!active) return null;
  const inner = classify(active, root);

  return (
    <div className="space-y-2">
      <Segmented
        legend={props.label}
        disabled={props.disabled}
        value={optionLabel(active)}
        onChange={(label) => {
          const option = field.options.find((item) => optionLabel(item) === label);
          if (option && option !== active) props.onCommit(emptyValue(option, root));
        }}
        options={field.options.map((option) => ({
          value: optionLabel(option),
          label: optionLabel(option),
        }))}
      />
      {inner.kind !== "const" &&
        renderControl({
          ...props,
          field: inner,
          value: matches(active, props.value) ? props.value : undefined,
        })}
    </div>
  );
}

function FieldRow({
  path,
  field,
  required,
  modified,
  onReset,
  controlId,
  name,
  extra,
  children,
}: {
  path: Path;
  field: Field;
  required: boolean;
  modified: boolean;
  onReset: () => void;
  controlId: string;
  name?: string;
  extra?: ReactNode;
  children: ReactNode;
}) {
  const { issues } = useForm();
  const key = name ?? String(path.at(-1));
  const found = issues.get(issuePath(path)) ?? [];
  const range = "schema" in field ? rangeHint(field.schema) : null;
  const defaultText = describeDefault(field);
  const resettable = modified && (!required || field.info.hasDefault);

  return (
    <div
      id={fieldId(path)}
      className="grid scroll-mt-24 gap-x-6 gap-y-2 border-t border-line py-3 first:border-t-0 md:grid-cols-[minmax(0,5fr)_minmax(0,6fr)]"
    >
      <div className="min-w-0">
        <div className="flex items-center gap-2">
          <label htmlFor={controlId} className="text-sm font-medium text-fg">
            {humanize(key)}
            {required && (
              <span className="ml-0.5 text-bad" aria-hidden>
                *
              </span>
            )}
          </label>
          <code className="truncate font-mono text-[11px] text-faint">{key}</code>
          {modified && (
            <span
              className="size-1.5 shrink-0 rounded-full bg-accent"
              title="Changed from default"
            />
          )}
        </div>
        {field.info.description && (
          <p className="mt-0.5 text-xs leading-relaxed text-muted">
            {field.info.description}
            {field.info.docs && (
              <a
                href={field.info.docs}
                target="_blank"
                rel="noreferrer"
                className="ml-1 inline-flex items-center gap-0.5 text-accent hover:underline"
              >
                Docs
                <ExternalLink className="size-3" aria-hidden />
              </a>
            )}
          </p>
        )}
      </div>
      <div className="min-w-0">
        <div className="flex items-start gap-2">
          <div className="min-w-0 flex-1">{children}</div>
          {extra}
          <Button
            size="icon"
            variant="ghost"
            aria-label={`Reset ${key} to default`}
            title="Reset to default"
            className={cn("h-9", !resettable && "invisible")}
            onClick={onReset}
          >
            <RotateCcw />
          </Button>
        </div>
        {(defaultText || range) && (
          <p className="tabular mt-1 text-[11px] text-faint">
            {defaultText && <>Default {defaultText}</>}
            {defaultText && range && " · "}
            {range}
          </p>
        )}
        {found.map((issue) => (
          <p
            key={`${issue.code}-${issue.message}`}
            className={cn("mt-1 text-xs", issue.severity === "error" ? "text-bad" : "text-warn")}
          >
            {issue.message}
          </p>
        ))}
      </div>
    </div>
  );
}

function Group({
  path,
  field,
  children,
  header,
}: {
  path: Path;
  field: Field;
  children?: ReactNode;
  header?: ReactNode;
}) {
  const { issues } = useForm();
  const found = issues.get(issuePath(path)) ?? [];
  return (
    <fieldset
      id={fieldId(path)}
      className="scroll-mt-24 border-t border-line py-3 first:border-t-0"
    >
      <div className="flex items-start justify-between gap-4">
        <div className="min-w-0">
          <legend className="text-sm font-semibold text-fg">
            {humanize(String(path.at(-1)))}
            <code className="ml-2 font-mono text-[11px] font-normal text-faint">
              {String(path.at(-1))}
            </code>
          </legend>
          {field.info.description && (
            <p className="mt-0.5 text-xs text-muted">{field.info.description}</p>
          )}
        </div>
        {header}
      </div>
      {found.map((issue) => (
        <p
          key={issue.message}
          className={cn("mt-1 text-xs", issue.severity === "error" ? "text-bad" : "text-warn")}
        >
          {issue.message}
        </p>
      ))}
      {children && <div className="mt-2 border-l-2 border-line pl-4">{children}</div>}
    </fieldset>
  );
}

function OptionalGroup(props: NodeProps & { field: Extract<Field, { kind: "object" }> }) {
  const form = useForm();
  const value = getAt(form.spec, props.path);
  const enabled = isRecord(value);
  return (
    <Group
      path={props.path}
      field={props.field}
      header={
        <Switch
          label={`Enable ${humanize(String(props.path.at(-1)))}`}
          checked={enabled}
          onChange={(on) => (on ? form.set(props.path, {}) : form.unset(props.path, props.floor))}
        />
      }
    >
      {enabled && <ObjectFields {...props} floor={props.path.length} />}
    </Group>
  );
}

function UnionField({
  path,
  required,
  floor,
  field,
}: NodeProps & { field: Extract<Field, { kind: "union" }> }) {
  const form = useForm();
  const value = getAt(form.spec, path);
  const variant = variantOf(field, value);
  const id = `${fieldId(path)}-input`;
  const discriminator = field.discriminator;

  const scoped = useMemo<FormContextValue>(() => {
    const ensureTagged = () => {
      if (!isRecord(getAt(form.spec, path))) form.set(path, { [discriminator]: variant.value });
    };
    return {
      ...form,
      set: (target, next) => {
        ensureTagged();
        form.set(target, next);
      },
    };
  }, [form, path, discriminator, variant.value]);

  function choose(tag: string) {
    const next = field.variants.find((item) => item.value === tag);
    if (!next) return;
    const kept = isRecord(value)
      ? Object.fromEntries(
          Object.entries(value).filter(([key]) => key in (next.schema.properties ?? {})),
        )
      : {};
    form.set(path, { ...kept, [discriminator]: tag });
  }

  const rest = Object.entries(variant.schema.properties ?? {}).filter(
    ([key]) => key !== discriminator,
  );
  const requiredKeys = new Set(variant.schema.required ?? []);

  return (
    <div>
      <FieldRow
        path={path}
        field={field}
        required={required}
        modified={value !== undefined}
        onReset={() => form.unset(path, floor)}
        controlId={id}
        name={path.length === 1 ? discriminator : undefined}
      >
        <Select id={id} value={variant.value} onChange={(event) => choose(event.target.value)}>
          {field.variants.map((item) => (
            <option key={item.value} value={item.value}>
              {item.value} — {item.label}
            </option>
          ))}
        </Select>
      </FieldRow>
      {form.extensions?.after?.(path)}
      {rest.length > 0 && (
        <div className="mb-2 border-l-2 border-accent/30 pl-4">
          <FormContext.Provider value={scoped}>
            {rest.map(([key, schema]) => (
              <FieldNode
                key={`${variant.value}-${key}`}
                path={[...path, key]}
                schema={schema}
                required={requiredKeys.has(key)}
                floor={path.length}
              />
            ))}
          </FormContext.Provider>
        </div>
      )}
    </div>
  );
}

function ListField({ path, field }: NodeProps & { field: Extract<Field, { kind: "list" }> }) {
  const form = useForm();
  const value = getAt(form.spec, path);
  const items = Array.isArray(value) ? value : [];
  const itemField = classify(field.items, form.root);
  const noun = humanize(String(path.at(-1)))
    .replace(/s$/, "")
    .toLowerCase();

  return (
    <Group path={path} field={field}>
      <div className="space-y-3 py-1">
        {items.map((_, index) => {
          const itemPath = [...path, index];
          return (
            // biome-ignore lint/suspicious/noArrayIndexKey: items have no identity beyond position
            <div key={index} className="rounded-md border border-line bg-canvas/50 px-3 pb-1">
              <div className="flex items-center justify-between gap-2 pt-2">
                <span className="mr-auto text-xs font-medium text-muted">
                  {humanize(noun)} {index + 1}
                </span>
                {form.extensions?.itemActions?.(itemPath)}
                <Button
                  size="sm"
                  variant="ghost"
                  aria-label={`Remove ${noun} ${index + 1}`}
                  onClick={() =>
                    form.set(
                      path,
                      items.filter((__, i) => i !== index),
                    )
                  }
                >
                  <Trash2 />
                  Remove
                </Button>
              </div>
              {itemField.kind === "union" ? (
                <UnionField
                  path={itemPath}
                  schema={field.items}
                  required
                  floor={itemPath.length}
                  field={itemField}
                />
              ) : itemField.kind === "object" ? (
                <ObjectFields
                  path={itemPath}
                  schema={field.items}
                  required
                  floor={itemPath.length}
                  field={itemField}
                />
              ) : null}
            </div>
          );
        })}
        <Button
          size="sm"
          onClick={() => form.set(path, [...items, emptyValue(field.items, form.root)])}
        >
          <Plus />
          Add {noun}
        </Button>
      </div>
    </Group>
  );
}

function describeDefault(field: Field): string | null {
  if (!field.info.hasDefault || field.kind === "boolean" || field.kind === "enum") return null;
  const value = field.info.default;
  if (value == null || value === "") return null;
  if (Array.isArray(value)) return value.length ? value.join(", ") : null;
  if (typeof value === "object") return Object.keys(value).length ? JSON.stringify(value) : null;
  return String(value);
}
