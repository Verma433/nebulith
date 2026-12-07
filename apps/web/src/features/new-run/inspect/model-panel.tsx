import { RefreshCw, ShieldAlert } from "lucide-react";
import { useMemo } from "react";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/misc";
import { errorMessage } from "@/lib/api/errors";
import { useModelReport } from "@/lib/api/hooks";
import type { ModelReport, Spec } from "@/lib/api/types";
import { bytes, count } from "@/lib/format";
import { FindingsList } from "./findings";
import { modelRequest } from "./request";

export function ModelPanel({
  target,
  spec,
  onAllowRemoteCode,
}: {
  target: string;
  spec: Spec;
  onAllowRemoteCode: () => void;
}) {
  const request = useMemo(() => modelRequest(spec), [spec]);
  const inspection = useModelReport(target, request);
  const report = request ? inspection.data : undefined;

  return (
    <section
      aria-label="Model details"
      className="mb-3 ml-4 rounded-md border border-line bg-canvas/60 p-3"
    >
      <div className="mb-2 flex items-center gap-2">
        <h4 className="text-xs font-semibold tracking-wide text-muted uppercase">Model details</h4>
        {inspection.isFetching && <Spinner className="size-3.5" label="Inspecting the model" />}
        {request && (
          <Button
            size="icon"
            variant="ghost"
            className="ml-auto h-6 w-6"
            aria-label="Inspect the model again"
            onClick={() => void inspection.refetch()}
          >
            <RefreshCw />
          </Button>
        )}
      </div>
      {!request ? (
        <p className="text-xs text-muted">
          Enter a model to see its architecture, size and license.
        </p>
      ) : inspection.isError ? (
        <p className="text-xs text-bad">{errorMessage(inspection.error)}</p>
      ) : report ? (
        <div className="space-y-3">
          <Facts report={report} />
          <FindingsList
            findings={report.findings}
            action={(finding) =>
              finding.code === "remote_code" && finding.severity === "error" ? (
                <Button size="sm" className="mt-1.5" onClick={onAllowRemoteCode}>
                  <ShieldAlert />
                  Review and allow remote code…
                </Button>
              ) : null
            }
          />
        </div>
      ) : (
        <p className="text-xs text-muted">Reading the model configuration…</p>
      )}
    </section>
  );
}

function Facts({ report }: { report: ModelReport }) {
  const facts: [string, string][] = [
    ["Architecture", report.architectures[0] ?? report.model_type ?? "—"],
    [
      "Parameters",
      report.parameters == null
        ? "—"
        : `${report.parameters_exact ? "" : "≈"}${count(report.parameters)}`,
    ],
    ["Context", report.context_length ? `${count(report.context_length)} tokens` : "—"],
    ["Vocabulary", count(report.vocab_size)],
    ["Layers", count(report.num_layers)],
    ["Data type", report.dtype ?? "—"],
    [
      "Weights",
      report.weights === "none"
        ? "none"
        : `${report.weights}${report.size_bytes ? ` · ${bytes(report.size_bytes)}` : ""}`,
    ],
    ["License", report.license ?? "—"],
    ["Chat template", report.chat_template == null ? "—" : report.chat_template ? "yes" : "no"],
  ];
  if (report.gated != null) facts.push(["Gated", report.gated ? "yes" : "no"]);
  return (
    <dl className="grid grid-cols-2 gap-x-4 gap-y-1.5 text-xs sm:grid-cols-3">
      {facts.map(([label, value]) => (
        <div key={label} className="min-w-0">
          <dt className="text-faint">{label}</dt>
          <dd className="tabular truncate font-medium" title={value}>
            {value}
          </dd>
        </div>
      ))}
    </dl>
  );
}
