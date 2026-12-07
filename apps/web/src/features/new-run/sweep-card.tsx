import { Eye, Loader2, Plus, Shuffle, Trash2 } from "lucide-react";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Card, CardBody, CardHeader } from "@/components/ui/card";
import { Input, Select } from "@/components/ui/input";
import { errorMessage } from "@/lib/api/errors";
import { usePreviewSweep, useSubmitSweep } from "@/lib/api/hooks";
import type { Spec, SweepOut } from "@/lib/api/types";
import { buildPlan, COMMON_PATHS, emptyRow, type SweepMethod, type SweepRow } from "./sweep";

export function SweepCard({
  spec,
  target,
  blocked,
  onStarted,
}: {
  spec: Spec;
  target: string;
  blocked: string | null;
  onStarted: (sweep: SweepOut) => void;
}) {
  const [method, setMethod] = useState<SweepMethod>("grid");
  const [rows, setRows] = useState<SweepRow[]>([emptyRow()]);
  const [trials, setTrials] = useState("8");
  const [seed, setSeed] = useState("0");
  const preview = usePreviewSweep();
  const submit = useSubmitSweep();
  const built = buildPlan(method, rows, trials, seed);

  const update = (index: number, change: Partial<SweepRow>) => {
    setRows((current) => current.map((row, at) => (at === index ? { ...row, ...change } : row)));
    preview.reset();
  };

  return (
    <Card>
      <CardHeader
        title="Sweep"
        description="Start one run per combination of values, named after this run and tagged sweep."
      />
      <CardBody className="space-y-3">
        <div className="flex items-center gap-2 text-xs">
          <Select
            aria-label="Sweep method"
            className="h-7 w-28"
            value={method}
            onChange={(event) => {
              setMethod(event.target.value as SweepMethod);
              preview.reset();
            }}
          >
            <option value="grid">Grid</option>
            <option value="random">Random</option>
          </Select>
          {method === "random" && (
            <>
              <Input
                aria-label="Trials"
                inputMode="numeric"
                className="h-7 w-16 text-right"
                value={trials}
                onChange={(event) => setTrials(event.target.value)}
              />
              <span className="text-muted">trials, seed</span>
              <Input
                aria-label="Seed"
                inputMode="numeric"
                className="h-7 w-14 text-right"
                value={seed}
                onChange={(event) => setSeed(event.target.value)}
              />
            </>
          )}
        </div>
        <datalist id="sweep-paths">
          {COMMON_PATHS.map((path) => (
            <option key={path} value={path} />
          ))}
        </datalist>
        {rows.map((row, index) => (
          <SweepRowEditor
            // biome-ignore lint/suspicious/noArrayIndexKey: rows have no identity besides position
            key={index}
            row={row}
            random={method === "random"}
            onChange={(change) => update(index, change)}
            onRemove={() => setRows((current) => current.filter((_, at) => at !== index))}
          />
        ))}
        <Button
          size="sm"
          variant="ghost"
          onClick={() => setRows((current) => [...current, emptyRow()])}
        >
          <Plus /> Add field
        </Button>
        {!built.ok && <p className="text-xs text-bad">{built.error}</p>}
        {preview.data && (
          <ul className="max-h-32 space-y-0.5 overflow-auto font-mono text-[11px] text-muted">
            {preview.data.trials.map((trial) => (
              <li key={trial.index}>
                {trial.name}:{" "}
                {Object.entries(trial.values)
                  .map(([path, value]) => `${path.split(".").pop()}=${String(value)}`)
                  .join(", ")}
              </li>
            ))}
          </ul>
        )}
        {(preview.error || submit.error) && (
          <p className="text-xs text-bad">{errorMessage(preview.error ?? submit.error)}</p>
        )}
        <div className="flex gap-2">
          <Button
            size="sm"
            disabled={!built.ok || blocked != null || preview.isPending}
            onClick={() => built.ok && preview.mutate({ spec, target, plan: built.plan })}
          >
            {preview.isPending ? <Loader2 className="animate-spin" /> : <Eye />}
            Preview
          </Button>
          <Button
            size="sm"
            variant="primary"
            className="flex-1 justify-center"
            disabled={!built.ok || blocked != null || submit.isPending}
            onClick={() =>
              built.ok &&
              submit.mutate({ spec, target, plan: built.plan }, { onSuccess: onStarted })
            }
          >
            {submit.isPending ? <Loader2 className="animate-spin" /> : <Shuffle />}
            {built.ok ? `Start ${built.size} ${built.size === 1 ? "run" : "runs"}` : "Start sweep"}
          </Button>
        </div>
      </CardBody>
    </Card>
  );
}

function SweepRowEditor({
  row,
  random,
  onChange,
  onRemove,
}: {
  row: SweepRow;
  random: boolean;
  onChange: (change: Partial<SweepRow>) => void;
  onRemove: () => void;
}) {
  const ranged = random && row.mode === "range";
  return (
    <div className="space-y-1.5 rounded-md border border-line p-2">
      <div className="flex gap-1.5">
        <Input
          aria-label="Field path"
          list="sweep-paths"
          className="h-7 flex-1 font-mono text-[11px]"
          value={row.path}
          onChange={(event) => onChange({ path: event.target.value })}
        />
        <Button size="sm" variant="ghost" aria-label="Remove field" onClick={onRemove}>
          <Trash2 />
        </Button>
      </div>
      {random && (
        <Select
          aria-label="Value kind"
          className="h-7"
          value={row.mode}
          onChange={(event) => onChange({ mode: event.target.value as SweepRow["mode"] })}
        >
          <option value="values">Pick from values</option>
          <option value="range">Sample from a range</option>
        </Select>
      )}
      {ranged ? (
        <div className="flex items-center gap-1.5 text-xs text-muted">
          <Input
            aria-label="Minimum"
            className="h-7 w-20"
            value={row.min}
            onChange={(event) => onChange({ min: event.target.value })}
          />
          to
          <Input
            aria-label="Maximum"
            className="h-7 w-20"
            value={row.max}
            onChange={(event) => onChange({ max: event.target.value })}
          />
          <label className="flex items-center gap-1">
            <input
              type="checkbox"
              className="accent-[var(--accent)]"
              checked={row.log}
              onChange={(event) => onChange({ log: event.target.checked })}
            />
            log
          </label>
          <label className="flex items-center gap-1">
            <input
              type="checkbox"
              className="accent-[var(--accent)]"
              checked={row.integer}
              onChange={(event) => onChange({ integer: event.target.checked })}
            />
            whole
          </label>
        </div>
      ) : (
        <Input
          aria-label="Values"
          placeholder="Comma-separated, e.g. 1e-4, 2e-4, 5e-4"
          className="h-7 font-mono text-[11px]"
          value={row.values}
          onChange={(event) => onChange({ values: event.target.value })}
        />
      )}
    </div>
  );
}
