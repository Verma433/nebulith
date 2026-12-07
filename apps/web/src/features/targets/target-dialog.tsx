import { type FormEvent, useState } from "react";
import { Button } from "@/components/ui/button";
import { Callout } from "@/components/ui/callout";
import { Dialog } from "@/components/ui/dialog";
import { FormField } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { Segmented } from "@/components/ui/segmented";
import { errorMessage } from "@/lib/api/errors";
import { useAddTarget, useUpdateTarget } from "@/lib/api/hooks";
import type { SshSettings, Target } from "@/lib/api/types";
import { CloudFields } from "./cloud-fields";
import { type CloudForm, cloudProblems, emptyCloudForm, toCloudSettings } from "./cloud-form";
import {
  DEFAULT_WORK_DIR,
  MAX_CONCURRENT_RUNS,
  REMOTE_PATH,
  USER,
  wholeNumber,
} from "./form-rules";

export const TARGET_NAME = /^[a-z0-9][a-z0-9_-]{0,62}$/;
const HOST = /^[A-Za-z0-9._:-]+$/;
const DEFAULT_KEEPALIVE = 30;

type Kind = "ssh" | "cloud";

export type SshForm = {
  host: string;
  port: string;
  user: string;
  identityFile: string;
  python: string;
  workDir: string;
  maxRuns: string;
};

export function emptyForm(settings?: SshSettings | null): SshForm {
  return {
    host: settings?.host ?? "",
    port: String(settings?.port ?? 22),
    user: settings?.user ?? "",
    identityFile: settings?.identity_file ?? "",
    python: settings?.python ?? "",
    workDir: settings?.work_dir ?? DEFAULT_WORK_DIR,
    maxRuns: String(settings?.max_concurrent_runs ?? 1),
  };
}

export function formProblems(form: SshForm): Partial<Record<keyof SshForm, string>> {
  const problems: Partial<Record<keyof SshForm, string>> = {};
  if (!HOST.test(form.host)) problems.host = "Enter a host name, an IP address or an SSH alias.";
  if (!wholeNumber(form.port, 1, 65535)) problems.port = "1 to 65535.";
  if (form.user && !USER.test(form.user)) problems.user = "Not a valid login name.";
  if (form.python && !REMOTE_PATH.test(form.python))
    problems.python = "An absolute path or one starting with ~/.";
  if (!REMOTE_PATH.test(form.workDir))
    problems.workDir = "An absolute path or one starting with ~/.";
  if (!wholeNumber(form.maxRuns, 1, MAX_CONCURRENT_RUNS))
    problems.maxRuns = `1 to ${MAX_CONCURRENT_RUNS}.`;
  return problems;
}

export function toSettings(form: SshForm, keepalive = DEFAULT_KEEPALIVE): SshSettings {
  return {
    host: form.host.trim(),
    port: Number(form.port),
    user: form.user.trim() || null,
    identity_file: form.identityFile.trim() || null,
    python: form.python.trim() || null,
    work_dir: form.workDir.trim(),
    keepalive_seconds: keepalive,
    max_concurrent_runs: Number(form.maxRuns),
  };
}

export function TargetDialog({
  open,
  target,
  onClose,
}: {
  open: boolean;
  target?: Target;
  onClose: () => void;
}) {
  return (
    <Dialog open={open} onClose={onClose} title={target ? `Edit ${target.name}` : "Add a target"}>
      {open && <TargetForm target={target} onClose={onClose} />}
    </Dialog>
  );
}

function TargetForm({ target, onClose }: { target?: Target; onClose: () => void }) {
  const add = useAddTarget();
  const update = useUpdateTarget(target?.name ?? "");
  const mutation = target ? update : add;
  const [name, setName] = useState(target?.name ?? "");
  const [kind, setKind] = useState<Kind>(target?.kind === "cloud" ? "cloud" : "ssh");
  const [form, setForm] = useState(() => emptyForm(target?.ssh));
  const [cloud, setCloud] = useState(() => emptyCloudForm(target?.cloud));
  const problems = formProblems(form);
  const cloudIssues = cloudProblems(cloud);
  const nameValid = target !== undefined || TARGET_NAME.test(name);
  const valid = nameValid && Object.keys(kind === "ssh" ? problems : cloudIssues).length === 0;

  function set(field: keyof SshForm) {
    return (event: { target: { value: string } }) =>
      setForm((current) => ({ ...current, [field]: event.target.value }));
  }

  function setCloudField(field: keyof CloudForm) {
    return (event: { target: { value: string } }) =>
      setCloud((current) => ({ ...current, [field]: event.target.value }));
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    const settings =
      kind === "ssh"
        ? { ssh: toSettings(form, target?.ssh?.keepalive_seconds) }
        : { cloud: toCloudSettings(cloud) };
    if (target) update.mutate(settings, { onSuccess: onClose });
    else add.mutate({ name, kind, ...settings }, { onSuccess: onClose });
  }

  return (
    <form onSubmit={submit} className="space-y-4 text-sm">
      {!target && (
        <Segmented
          legend="Kind of target"
          value={kind}
          onChange={setKind}
          options={[
            { value: "ssh", label: "SSH machine" },
            { value: "cloud", label: "Cloud instances" },
          ]}
        />
      )}
      {!target && (
        <FormField label="Name" hint="Lowercase letters, digits, dashes and underscores.">
          {(id) => (
            <Input
              id={id}
              aria-label="Target name"
              aria-invalid={name !== "" && !nameValid}
              placeholder="gpu-box"
              value={name}
              onChange={(event) => setName(event.target.value.trim())}
            />
          )}
        </FormField>
      )}
      {kind === "cloud" ? (
        <CloudFields form={cloud} problems={cloudIssues} set={setCloudField} />
      ) : (
        <SshFields form={form} problems={problems} set={set} />
      )}
      {mutation.isError && (
        <Callout tone="bad" title="The target was not saved">
          {errorMessage(mutation.error)}
        </Callout>
      )}
      <div className="flex justify-end gap-2 border-t border-line pt-4">
        <Button type="button" onClick={onClose}>
          Cancel
        </Button>
        <Button type="submit" variant="primary" disabled={!valid || mutation.isPending}>
          {target ? "Save and reconnect" : "Add target"}
        </Button>
      </div>
    </form>
  );
}

function SshFields({
  form,
  problems,
  set,
}: {
  form: SshForm;
  problems: Partial<Record<keyof SshForm, string>>;
  set: (field: keyof SshForm) => (event: { target: { value: string } }) => void;
}) {
  return (
    <>
      <p className="text-muted">
        A Linux machine you can reach with SSH keys. Nebulith installs its agent in the work folder
        on first connection; training data and checkpoints stay on that machine.
      </p>
      <div className="grid grid-cols-[1fr_7rem] gap-3">
        <FormField label="Host" hint={form.host && problems.host}>
          {(id) => (
            <Input
              id={id}
              aria-label="Host"
              aria-invalid={form.host !== "" && problems.host !== undefined}
              placeholder="gpu-box.lan"
              value={form.host}
              onChange={set("host")}
            />
          )}
        </FormField>
        <FormField label="Port" hint={problems.port}>
          {(id) => (
            <Input
              id={id}
              aria-label="Port"
              inputMode="numeric"
              aria-invalid={problems.port !== undefined}
              value={form.port}
              onChange={set("port")}
            />
          )}
        </FormField>
      </div>
      <FormField label="User" hint={problems.user ?? "Empty uses your SSH config or local name."}>
        {(id) => (
          <Input
            id={id}
            aria-label="User"
            aria-invalid={problems.user !== undefined}
            value={form.user}
            onChange={set("user")}
          />
        )}
      </FormField>
      <FormField
        label="Identity file"
        hint="Private key on this computer. Empty uses your SSH agent and default keys."
      >
        {(id) => (
          <Input
            id={id}
            aria-label="Identity file"
            placeholder="~/.ssh/id_ed25519"
            value={form.identityFile}
            onChange={set("identityFile")}
          />
        )}
      </FormField>
      <details className="rounded-md border border-line px-3 py-2">
        <summary className="cursor-pointer text-xs font-medium text-muted">Advanced</summary>
        <div className="mt-3 space-y-4">
          <FormField
            label="Existing Python"
            hint={
              problems.python ??
              "An interpreter on the target with the same nebulith[agent] installed. Empty creates a managed environment."
            }
          >
            {(id) => (
              <Input
                id={id}
                aria-label="Existing Python"
                aria-invalid={problems.python !== undefined}
                placeholder="/opt/nebulith/bin/python"
                value={form.python}
                onChange={set("python")}
              />
            )}
          </FormField>
          <FormField
            label="Work folder"
            hint={problems.workDir ?? "Agent, environment and runs on the target."}
          >
            {(id) => (
              <Input
                id={id}
                aria-label="Work folder"
                aria-invalid={problems.workDir !== undefined}
                value={form.workDir}
                onChange={set("workDir")}
              />
            )}
          </FormField>
          <FormField
            label="Concurrent runs"
            hint={
              problems.maxRuns ??
              "Runs handed to this target at once; more wait in the queue. Raise it for Slurm clusters."
            }
          >
            {(id) => (
              <Input
                id={id}
                aria-label="Concurrent runs"
                inputMode="numeric"
                aria-invalid={problems.maxRuns !== undefined}
                value={form.maxRuns}
                onChange={set("maxRuns")}
              />
            )}
          </FormField>
        </div>
      </details>
    </>
  );
}
