import { useNavigate } from "@tanstack/react-router";
import { FileDown, Fingerprint, ShieldCheck } from "lucide-react";
import { type ReactNode, useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Callout } from "@/components/ui/callout";
import { Card, CardBody, CardHeader } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { CopyButton, EmptyState } from "@/components/ui/misc";
import { HardwareView } from "@/features/targets/targets-page";
import { errorMessage } from "@/lib/api/errors";
import { useReproduceRun } from "@/lib/api/hooks";
import {
  type DatasetDigest,
  isTerminal,
  type Provenance,
  type Run,
  type RunEvent,
} from "@/lib/api/types";
import { download } from "@/lib/download";
import { bytes, timestamp } from "@/lib/format";

export function provenanceOf(events: readonly RunEvent[]): Provenance | null {
  const event = events.find((item) => item.type === "run.provenance");
  return event ? (event.data as unknown as Provenance) : null;
}

export interface Pin {
  label: string;
  value: string | null;
  pinned: boolean;
}

export function pinsOf(provenance: Provenance): Pin[] {
  const model = provenance.model;
  const modelPin: Pin =
    model.source === "hf"
      ? { label: `Model ${model.name}`, value: model.commit ?? null, pinned: model.commit != null }
      : { label: `Model ${model.name}`, value: model.fingerprint ?? null, pinned: false };
  return [
    modelPin,
    ...provenance.datasets.map((dataset) => ({
      label: `${datasetLabel(dataset)} ${dataset.path}`,
      value: (dataset.format === "hf" ? dataset.commit : dataset.sha256) ?? null,
      pinned: (dataset.format === "hf" ? dataset.commit : dataset.sha256) != null,
    })),
  ];
}

function datasetLabel(dataset: DatasetDigest): string {
  return `${dataset.split === "train" ? "Training" : "Validation"} data ${dataset.index + 1}`;
}

export function ProvenancePanel({ run, events }: { run: Run; events: readonly RunEvent[] }) {
  const provenance = provenanceOf(events);
  if (!provenance) {
    return (
      <Card>
        <EmptyState
          icon={<Fingerprint />}
          title="No provenance recorded yet"
          description="The runner records dataset hashes, the model revision, library versions and hardware once the model and data are loaded."
        />
      </Card>
    );
  }
  return (
    <div className="grid gap-4 xl:grid-cols-2">
      <ReproduceCard run={run} provenance={provenance} />
      <Card>
        <CardHeader title="Seeds and determinism" />
        <CardBody>
          <dl className="grid grid-cols-2 gap-x-6 gap-y-2 text-sm">
            <Field label="Seed" value={provenance.seed} />
            <Field label="Data seed" value={provenance.data_seed} />
            <Field
              label="Deterministic kernels"
              value={provenance.full_determinism ? "on" : "off"}
            />
            <Field label="Processes" value={provenance.world_size} />
            <Field label="Visible devices" value={provenance.visible_devices ?? "all"} />
            <Field label="Spec SHA-256" value={<Hash value={provenance.spec_sha256} />} />
            <Field label="Recorded" value={timestamp(provenance.recorded_at)} />
          </dl>
        </CardBody>
      </Card>
      <DatasetsCard datasets={provenance.datasets} />
      <ModelCard provenance={provenance} />
      <SoftwareCard provenance={provenance} />
      {provenance.hardware && (
        <section className="xl:col-span-2">
          <h3 className="mb-2 text-sm font-semibold">Hardware at launch</h3>
          <HardwareView hardware={provenance.hardware} />
        </section>
      )}
    </div>
  );
}

function ReproduceCard({ run, provenance }: { run: Run; provenance: Provenance }) {
  const navigate = useNavigate();
  const reproduce = useReproduceRun(run.id);
  const pins = pinsOf(provenance);
  const loose = pins.filter((pin) => !pin.pinned);

  function start() {
    reproduce.mutate(undefined, {
      onSuccess: (created) => void navigate({ to: "/runs/$runId", params: { runId: created.id } }),
    });
  }

  return (
    <Card className="xl:col-span-2">
      <CardHeader
        title="Reproduce this run"
        description="Starts a new run from the stored spec with the recorded model commit and dataset hashes pinned. A pinned dataset that has changed stops the run before training."
        actions={
          <>
            <Button
              onClick={() =>
                download(
                  `${run.name}-provenance.json`,
                  JSON.stringify(provenance, null, 2),
                  "application/json",
                )
              }
            >
              <FileDown />
              Download record
            </Button>
            <Button
              variant="primary"
              onClick={start}
              disabled={!isTerminal(run.status) || reproduce.isPending}
              title={isTerminal(run.status) ? undefined : "Available once the run has stopped"}
            >
              <ShieldCheck />
              {reproduce.isPending ? "Starting…" : "Reproduce"}
            </Button>
          </>
        }
      />
      <CardBody className="space-y-3">
        <ul className="space-y-1.5 text-xs">
          {pins.map((pin) => (
            <li key={pin.label} className="flex items-center gap-2">
              <Badge tone={pin.pinned ? "ok" : "warn"} className="shrink-0">
                {pin.pinned ? "pinned" : "not pinned"}
              </Badge>
              <span className="min-w-0 truncate" title={pin.label}>
                {pin.label}
              </span>
              {pin.value && (
                <code className="ml-auto shrink-0 font-mono text-[11px] text-muted">
                  {pin.value.slice(0, 12)}
                </code>
              )}
            </li>
          ))}
        </ul>
        {loose.length > 0 && (
          <p className="text-xs text-muted">
            Items marked not pinned are used as they are now: Hub revisions that could not be
            resolved, datasets recorded without hashing, and local models, which are identified by a
            fingerprint but read from their directory.
          </p>
        )}
        {reproduce.isError && (
          <Callout tone="bad" title="The reproduction was not started">
            {errorMessage(reproduce.error)}
          </Callout>
        )}
      </CardBody>
    </Card>
  );
}

function DatasetsCard({ datasets }: { datasets: DatasetDigest[] }) {
  return (
    <Card className="xl:col-span-2 overflow-x-auto">
      <CardHeader title="Datasets" description={`${datasets.length} sources`} />
      <table className="w-full text-left text-xs">
        <thead className="text-muted">
          <tr className="border-b border-line">
            <th className="px-4 py-2 font-medium">Source</th>
            <th className="px-4 py-2 font-medium">Path</th>
            <th className="px-4 py-2 font-medium">Version</th>
            <th className="px-4 py-2 text-right font-medium">Size</th>
          </tr>
        </thead>
        <tbody>
          {datasets.map((dataset) => (
            <tr
              key={`${dataset.split}-${dataset.index}`}
              className="border-b border-line last:border-0"
            >
              <td className="px-4 py-2 whitespace-nowrap">{datasetLabel(dataset)}</td>
              <td className="max-w-md px-4 py-2 font-mono break-all">
                {dataset.path} <span className="text-faint">({dataset.format})</span>
              </td>
              <td className="px-4 py-2">
                {dataset.sha256 ? (
                  <Hash value={dataset.sha256} prefix="sha256" />
                ) : dataset.commit ? (
                  <Hash value={dataset.commit} prefix={dataset.revision ?? "commit"} />
                ) : (
                  <span className="text-faint">not recorded</span>
                )}
              </td>
              <td className="tabular px-4 py-2 text-right whitespace-nowrap text-muted">
                {dataset.bytes != null ? bytes(dataset.bytes) : "—"}
                {dataset.files != null && dataset.files > 1 ? ` · ${dataset.files} files` : ""}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </Card>
  );
}

function ModelCard({ provenance }: { provenance: Provenance }) {
  const model = provenance.model;
  return (
    <Card>
      <CardHeader title="Model" />
      <CardBody>
        <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-6 gap-y-2 text-sm">
          <Field label="Source" value={model.source} />
          <Field label="Name" value={<span className="font-mono break-all">{model.name}</span>} />
          {model.revision && <Field label="Requested revision" value={model.revision} />}
          {model.source === "hf" && (
            <Field
              label="Commit"
              value={model.commit ? <Hash value={model.commit} /> : "could not be resolved"}
            />
          )}
          {model.fingerprint && (
            <Field label="Fingerprint" value={<Hash value={model.fingerprint} />} />
          )}
          {model.bytes != null && (
            <Field label="Size" value={`${bytes(model.bytes)} in ${model.files} files`} />
          )}
          {provenance.tokenizer && (
            <Field
              label="Tokenizer"
              value={<span className="font-mono break-all">{provenance.tokenizer}</span>}
            />
          )}
        </dl>
      </CardBody>
    </Card>
  );
}

function SoftwareCard({ provenance }: { provenance: Provenance }) {
  const software = provenance.software;
  const [filter, setFilter] = useState("");
  const packages = Object.entries(software.packages ?? {}).filter(([name]) =>
    name.includes(filter.trim().toLowerCase()),
  );
  return (
    <Card>
      <CardHeader title="Software" />
      <CardBody className="space-y-3">
        <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-6 gap-y-2 text-sm">
          <Field label="Nebulith" value={software.nebulith} />
          <Field label="Python" value={software.python} />
          <Field label="Platform" value={software.platform} />
          {software.torch && (
            <Field
              label="PyTorch"
              value={[
                software.torch,
                software.cuda && `CUDA ${software.cuda}`,
                software.cudnn && `cuDNN ${software.cudnn}`,
              ]
                .filter(Boolean)
                .join(" · ")}
            />
          )}
          {Object.entries(software.libraries ?? {}).map(([name, version]) => (
            <Field key={name} label={name} value={version} />
          ))}
        </dl>
        <details className="text-xs">
          <summary className="cursor-pointer text-muted hover:text-fg">
            All installed packages ({Object.keys(software.packages ?? {}).length})
          </summary>
          <Input
            aria-label="Filter packages"
            placeholder="Filter packages"
            className="mt-2 h-8"
            value={filter}
            onChange={(event) => setFilter(event.target.value)}
          />
          <ul className="mt-2 max-h-64 overflow-y-auto font-mono">
            {packages.map(([name, version]) => (
              <li key={name} className="flex justify-between gap-4 py-0.5">
                <span>{name}</span>
                <span className="text-muted">{version}</span>
              </li>
            ))}
          </ul>
        </details>
      </CardBody>
    </Card>
  );
}

function Field({ label, value }: { label: string; value: ReactNode }) {
  return (
    <>
      <dt className="text-muted">{label}</dt>
      <dd className="min-w-0 truncate">{value}</dd>
    </>
  );
}

function Hash({ value, prefix }: { value: string; prefix?: string }) {
  return (
    <span className="inline-flex items-center gap-1">
      <code className="font-mono text-xs" title={value}>
        {prefix ? `${prefix}:` : ""}
        {value.slice(0, 16)}…
      </code>
      <CopyButton text={value} label="Copy" />
    </span>
  );
}
