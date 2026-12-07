import { Download } from "lucide-react";
import { useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Callout } from "@/components/ui/callout";
import { Card, CardBody, CardHeader } from "@/components/ui/card";
import { ConfirmDialog } from "@/components/ui/confirm";
import { FormField } from "@/components/ui/field";
import { Select } from "@/components/ui/input";
import { Spinner } from "@/components/ui/misc";
import { errorMessage } from "@/lib/api/errors";
import { useEngine, useInstallEngine } from "@/lib/api/hooks";
import type { EngineStatus, TorchVariant } from "@/lib/api/types";

const RECOMMENDED = "recommended";

export const TORCH_VARIANTS: { value: TorchVariant; label: string }[] = [
  { value: "cu130", label: "CUDA 13.0 (NVIDIA, driver 580 or newer)" },
  { value: "cu132", label: "CUDA 13.2 (NVIDIA, newest drivers)" },
  { value: "cu126", label: "CUDA 12.6 (NVIDIA, older GPUs and drivers)" },
  { value: "rocm7.2", label: "ROCm 7.2 (AMD on Linux)" },
  { value: "xpu", label: "XPU (Intel GPUs)" },
  { value: "cpu", label: "CPU only" },
  { value: "pypi", label: "Default PyPI build (macOS)" },
];

export function engineSummary(engine: EngineStatus): {
  tone: "ok" | "warn" | "info";
  label: string;
} {
  if (engine.install?.state === "running") return { tone: "info", label: "Installing" };
  if (engine.ready) return { tone: "ok", label: "Ready" };
  return { tone: "warn", label: "Not installed" };
}

export function EngineCard({ target, manage = true }: { target: string; manage?: boolean }) {
  const engine = useEngine(target);
  const install = useInstallEngine(target);
  const [choice, setChoice] = useState<string>(RECOMMENDED);
  const [confirming, setConfirming] = useState(false);

  if (engine.isPending) {
    return (
      <Card>
        <CardBody className="flex items-center gap-2 text-sm text-muted">
          <Spinner /> Checking the training engine…
        </CardBody>
      </Card>
    );
  }
  if (engine.isError) {
    return (
      <Callout tone="bad" title="Could not check the training engine">
        {errorMessage(engine.error)}
      </Callout>
    );
  }

  const status = engine.data;
  const progress = status.install;
  const running = progress?.state === "running";
  const summary = engineSummary(status);
  const variant = choice === RECOMMENDED ? null : (choice as TorchVariant);
  const missing = Object.entries(status.packages).filter(([, version]) => !version);

  return (
    <Card>
      <CardHeader
        title={
          <span className="flex items-center gap-2">
            Training engine <Badge tone={summary.tone}>{summary.label}</Badge>
          </span>
        }
        description="PyTorch and the training libraries in the target's environment. Installing downloads several gigabytes, so it only happens when you ask."
      />
      <CardBody className="space-y-4 text-sm">
        <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-6 gap-y-2">
          <dt className="text-muted">PyTorch</dt>
          <dd>
            {status.torch ?? <span className="text-faint">not installed</span>}
            {status.variant && <span className="text-muted"> ({status.variant})</span>}
          </dd>
          <dt className="text-muted">Recommended build</dt>
          <dd>
            <span className="font-medium">{status.recommended.variant}</span>
            <span className="text-muted">: {status.recommended.reason}</span>
          </dd>
          {missing.length > 0 && (
            <>
              <dt className="text-muted">Missing</dt>
              <dd className="font-mono text-xs">{missing.map(([name]) => name).join(", ")}</dd>
            </>
          )}
        </dl>

        <div className={manage ? "flex flex-wrap items-end gap-2" : "hidden"}>
          <div className="min-w-64 flex-1">
            <FormField label="PyTorch build">
              {(id) => (
                <Select
                  id={id}
                  value={choice}
                  onChange={(event) => setChoice(event.target.value)}
                  disabled={running}
                >
                  <option value={RECOMMENDED}>Recommended ({status.recommended.variant})</option>
                  {TORCH_VARIANTS.map((item) => (
                    <option key={item.value} value={item.value}>
                      {item.label}
                    </option>
                  ))}
                </Select>
              )}
            </FormField>
          </div>
          <Button variant="primary" onClick={() => setConfirming(true)} disabled={running}>
            <Download />
            {running ? "Installing…" : status.ready ? "Reinstall engine" : "Install engine"}
          </Button>
        </div>

        <details className="text-xs">
          <summary className="cursor-pointer text-muted hover:text-fg">
            Engine packages ({Object.keys(status.packages).length})
          </summary>
          <ul className="mt-2 font-mono">
            {Object.entries(status.packages).map(([name, version]) => (
              <li key={name} className="flex justify-between gap-4 py-0.5">
                <span>{name}</span>
                <span className={version ? "text-muted" : "text-warn"}>{version ?? "missing"}</span>
              </li>
            ))}
          </ul>
        </details>

        {progress && progress.state !== "idle" && (
          <div className="space-y-2">
            {progress.state === "succeeded" && (
              <Callout tone="ok" title="The training engine is installed">
                New runs use it straight away. Restart Nebulith if it upgraded packages the app had
                already loaded.
              </Callout>
            )}
            {progress.state === "failed" && (
              <Callout tone="bad" title="The install failed">
                It exited with code {progress.exit_code}. The log below shows why.
              </Callout>
            )}
            <pre
              data-testid="engine-install-log"
              className="max-h-64 overflow-auto rounded-md border border-line bg-raised p-3 font-mono text-[11px] whitespace-pre-wrap"
            >
              {progress.log_tail || "Starting…"}
            </pre>
          </div>
        )}
      </CardBody>

      <ConfirmDialog
        open={confirming}
        title="Install the training engine"
        confirmLabel="Download and install"
        pending={install.isPending}
        error={install.isError ? errorMessage(install.error) : undefined}
        onClose={() => setConfirming(false)}
        onConfirm={() => install.mutate(variant, { onSuccess: () => setConfirming(false) })}
      >
        <p>
          Install PyTorch <strong>{variant ?? status.recommended.variant}</strong> and the training
          libraries on <strong>{target}</strong>. This downloads several gigabytes from
          download.pytorch.org and PyPI. Runs cannot start until it finishes.
        </p>
      </ConfirmDialog>
    </Card>
  );
}
