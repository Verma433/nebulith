import { CheckCircle2, RefreshCw, Wand2 } from "lucide-react";
import { type ReactNode, useMemo, useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Callout } from "@/components/ui/callout";
import { Dialog } from "@/components/ui/dialog";
import { Select } from "@/components/ui/input";
import { Spinner, Stat } from "@/components/ui/misc";
import { errorMessage } from "@/lib/api/errors";
import { useDatasetReport } from "@/lib/api/hooks";
import type { DatasetReport, Spec } from "@/lib/api/types";
import { bytes, count } from "@/lib/format";
import { getAt, type Path } from "@/lib/spec/paths";
import { humanize, isRecord } from "@/lib/spec/schema";
import { FindingsList } from "./findings";
import { datasetRequest, mappedColumn, SAMPLE_SIZES, SCHEMA_FIELDS } from "./request";
import { SampleViewer, TokenHistogram } from "./samples";

interface Props {
  target: string;
  path: Path | null;
  spec: Spec;
  onSet: (path: Path, value: unknown) => void;
  onUnset: (path: Path, floor: number) => void;
  onClose: () => void;
}

export function DatasetInspector(props: Props) {
  const source = props.path ? getAt(props.spec, props.path) : undefined;
  const location = isRecord(source) && typeof source.path === "string" ? source.path : "";
  return (
    <Dialog
      open={props.path != null}
      onClose={props.onClose}
      size="xl"
      title="Inspect dataset"
      description={<span className="font-mono">{location || "No path set"}</span>}
      footer={<Button onClick={props.onClose}>Done</Button>}
    >
      {props.path && <Inspector {...props} path={props.path} />}
    </Dialog>
  );
}

function Inspector({ target, path, spec, onSet, onUnset }: Props & { path: Path }) {
  const [sampleRows, setSampleRows] = useState(1000);
  const request = useMemo(() => datasetRequest(spec, path, sampleRows), [spec, path, sampleRows]);
  const inspection = useDatasetReport(target, request);
  const report = inspection.data;

  if (!request) {
    return (
      <Callout tone="info" title="Nothing to inspect yet">
        Set the dataset path and format first.
      </Callout>
    );
  }

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end gap-x-8 gap-y-3">
        {report && <Summary report={report} />}
        <div className="ml-auto flex items-center gap-2">
          {inspection.isFetching && <Spinner label="Inspecting" />}
          <Select
            aria-label="Records to sample"
            className="h-8 w-40"
            value={String(sampleRows)}
            onChange={(event) => setSampleRows(Number(event.target.value))}
          >
            {SAMPLE_SIZES.map((size) => (
              <option key={size} value={size}>
                {count(size)} records
              </option>
            ))}
          </Select>
          <Button
            size="sm"
            onClick={() => void inspection.refetch()}
            disabled={inspection.isFetching}
          >
            <RefreshCw />
            Re-read
          </Button>
        </div>
      </div>

      {inspection.isError && (
        <Callout tone="bad" title="Could not inspect the dataset">
          {errorMessage(inspection.error)}
        </Callout>
      )}
      {!report && inspection.isFetching && (
        <p className="text-sm text-muted">
          Reading records and loading the tokenizer. The first inspection of a Hub model downloads
          its tokenizer.
        </p>
      )}

      {report && (
        <div className="grid gap-6 lg:grid-cols-[minmax(0,22rem)_minmax(0,1fr)]">
          <div className="space-y-6">
            <Section title="Findings">
              <FindingsList
                findings={report.findings}
                empty={
                  <p className="flex items-center gap-2 text-sm text-ok">
                    <CheckCircle2 className="size-4" aria-hidden />
                    No problems in the sampled records.
                  </p>
                }
              />
            </Section>
            <Mapping report={report} spec={spec} path={path} onSet={onSet} onUnset={onUnset} />
          </div>
          <div className="min-w-0 space-y-6">
            <Section
              title="Token lengths"
              aside={report.tokens && <span className="truncate">{report.tokens.tokenizer}</span>}
            >
              {report.tokens ? (
                <div className="space-y-4">
                  <dl className="grid grid-cols-3 gap-4 sm:grid-cols-6">
                    <Stat label="Mean" value={count(Math.round(report.tokens.mean))} />
                    <Stat label="Median" value={count(report.tokens.p50)} />
                    <Stat label="p90" value={count(report.tokens.p90)} />
                    <Stat label="p99" value={count(report.tokens.p99)} />
                    <Stat label="Max" value={count(report.tokens.max)} />
                    <Stat
                      label="Truncated"
                      value={`${Math.round((report.tokens.truncated / report.tokens.count) * 100)}%`}
                      hint={`${count(report.tokens.truncated)} records`}
                    />
                  </dl>
                  <TokenHistogram stats={report.tokens} />
                </div>
              ) : (
                <p className="text-sm text-muted">
                  {report.tokenizer_error ??
                    "Token counts appear once the records can be formatted."}
                </p>
              )}
            </Section>
            <Section
              title="As the model sees it"
              aside={
                report.conversational != null && (
                  <span>
                    {report.conversational ? "Chat template applied" : "Plain text, no template"}
                  </span>
                )
              }
            >
              <SampleViewer samples={report.samples} specialTokens={report.special_tokens} />
            </Section>
          </div>
        </div>
      )}
    </div>
  );
}

function Summary({ report }: { report: DatasetReport }) {
  const rows = report.complete
    ? count(report.total_rows ?? report.rows_scanned)
    : report.total_rows != null
      ? `${count(report.rows_scanned)} of ${count(report.total_rows)}`
      : report.estimated_rows != null
        ? `${count(report.rows_scanned)} of ≈${count(report.estimated_rows)}`
        : `${count(report.rows_scanned)}+`;
  return (
    <dl className="flex flex-wrap gap-x-8 gap-y-3">
      <Stat label="Records" value={rows} hint={report.complete ? "all read" : "sampled"} />
      <Stat label="Files" value={count(report.files.length)} hint={report.format} />
      {report.size_bytes != null && <Stat label="Size" value={bytes(report.size_bytes)} />}
      <Stat
        label="Schema"
        value={report.schema ? humanize(report.schema) : "Unknown"}
        hint={report.schema_detected ? "detected" : report.schema ? "from the spec" : undefined}
      />
    </dl>
  );
}

function Mapping({
  report,
  spec,
  path,
  onSet,
  onUnset,
}: {
  report: DatasetReport;
  spec: Spec;
  path: Path;
  onSet: Props["onSet"];
  onUnset: Props["onUnset"];
}) {
  const source = getAt(spec, path);
  const columns: Record<string, string> =
    isRecord(source) && isRecord(source.columns) ? (source.columns as Record<string, string>) : {};
  const available = report.columns.map((column) => column.name);
  const schema = report.schema ?? "";
  const fields = SCHEMA_FIELDS[schema];
  const suggestions = Object.keys(report.suggested_columns).length > 0;
  const columnsPath = [...path, "columns"];

  function write(next: Record<string, string>) {
    if (Object.keys(next).length === 0) onUnset(columnsPath, path.length);
    else onSet(columnsPath, next);
  }

  function choose(field: string, column: string) {
    const next = { ...columns };
    if (!column || column === field) delete next[field];
    else next[field] = column;
    write(next);
  }

  return (
    <Section title="Schema and columns">
      <div className="space-y-4">
        <div className="space-y-1">
          <label htmlFor="inspect-schema" className="text-xs font-medium text-muted">
            Schema{" "}
            <span className="font-normal text-faint">· applies to every dataset in the run</span>
          </label>
          <Select
            id="inspect-schema"
            value={schema}
            onChange={(event) => onSet(["data", "schema"], event.target.value)}
          >
            {!schema && <option value="">Choose a schema…</option>}
            {Object.keys(SCHEMA_FIELDS).map((name) => (
              <option key={name} value={name}>
                {humanize(name)}
              </option>
            ))}
          </Select>
        </div>

        {fields && (
          <div className="space-y-2">
            {[...fields.required, ...fields.optional].map((field) => {
              const suggestion = report.suggested_columns[field];
              return (
                <div key={field} className="grid grid-cols-[7rem_minmax(0,1fr)] items-center gap-2">
                  <label htmlFor={`map-${field}`} className="truncate font-mono text-xs">
                    {field}
                    {fields.optional.includes(field) && (
                      <span className="font-sans text-faint"> (optional)</span>
                    )}
                  </label>
                  <div className="min-w-0">
                    <Select
                      id={`map-${field}`}
                      className="h-8"
                      value={mappedColumn(columns, field, available)}
                      onChange={(event) => choose(field, event.target.value)}
                    >
                      <option value="">Not mapped</option>
                      {available.map((name) => (
                        <option key={name} value={name}>
                          {name}
                        </option>
                      ))}
                    </Select>
                    {suggestion && (
                      <p className="mt-0.5 text-[11px] text-accent">Suggested: {suggestion}</p>
                    )}
                  </div>
                </div>
              );
            })}
            {suggestions && (
              <Button
                size="sm"
                variant="primary"
                onClick={() => write({ ...columns, ...report.suggested_columns })}
              >
                <Wand2 />
                Apply suggested mapping
              </Button>
            )}
          </div>
        )}

        <div className="overflow-hidden rounded-md border border-line">
          <table className="w-full table-fixed text-xs">
            <thead className="bg-raised text-left text-muted">
              <tr>
                <th className="w-1/3 px-2 py-1.5 font-medium">Column</th>
                <th className="w-1/4 px-2 py-1.5 font-medium">Type</th>
                <th className="px-2 py-1.5 font-medium">Example</th>
              </tr>
            </thead>
            <tbody>
              {report.columns.map((column) => (
                <tr key={column.name} className="border-t border-line align-top">
                  <td className="truncate px-2 py-1.5 font-mono" title={column.name}>
                    {column.name}
                  </td>
                  <td className="px-2 py-1.5">
                    {column.types.join(", ")}
                    {column.empty > 0 && (
                      <Badge tone="warn" className="mt-1 px-1.5 py-0 text-[10px]">
                        {count(column.empty)} empty
                      </Badge>
                    )}
                  </td>
                  <td className="truncate px-2 py-1.5 text-muted" title={column.examples[0]}>
                    {column.examples[0] ?? "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </Section>
  );
}

function Section({
  title,
  aside,
  children,
}: {
  title: string;
  aside?: ReactNode;
  children: ReactNode;
}) {
  return (
    <section className="space-y-3">
      <div className="flex items-baseline justify-between gap-3 border-b border-line pb-1.5">
        <h3 className="text-sm font-semibold">{title}</h3>
        {aside && <div className="min-w-0 truncate text-xs text-faint">{aside}</div>}
      </div>
      {children}
    </section>
  );
}
