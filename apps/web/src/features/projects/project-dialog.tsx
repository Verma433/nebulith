import { type FormEvent, useState } from "react";
import { Button } from "@/components/ui/button";
import { Callout } from "@/components/ui/callout";
import { Dialog } from "@/components/ui/dialog";
import { FormField } from "@/components/ui/field";
import { Input, Textarea } from "@/components/ui/input";
import { errorMessage } from "@/lib/api/errors";
import { useCreateProject, useImportProject } from "@/lib/api/hooks";
import type { Project } from "@/lib/api/types";

export const PROJECT_NAME = /^[a-z0-9][a-z0-9._-]{0,127}$/;

export function NewProjectDialog({
  open,
  onClose,
  onCreated,
}: {
  open: boolean;
  onClose: () => void;
  onCreated: (project: Project) => void;
}) {
  return (
    <Dialog open={open} onClose={onClose} title="New project">
      {open && <NewProjectForm onClose={onClose} onCreated={onCreated} />}
    </Dialog>
  );
}

function NewProjectForm({
  onClose,
  onCreated,
}: {
  onClose: () => void;
  onCreated: (project: Project) => void;
}) {
  const create = useCreateProject();
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const valid = PROJECT_NAME.test(name);

  function submit(event: FormEvent) {
    event.preventDefault();
    create.mutate({ name, description }, { onSuccess: onCreated });
  }

  return (
    <form onSubmit={submit} className="space-y-4 text-sm">
      <FormField
        label="Name"
        hint="Lowercase letters, digits, dots, dashes and underscores. Runs join the project through metadata.project in their spec."
      >
        {(id) => (
          <Input
            id={id}
            aria-label="Project name"
            aria-invalid={name !== "" && !valid}
            placeholder="customer-support"
            value={name}
            onChange={(event) => setName(event.target.value.trim())}
          />
        )}
      </FormField>
      <FormField label="Description">
        {(id) => (
          <Textarea
            id={id}
            aria-label="Project description"
            rows={3}
            value={description}
            onChange={(event) => setDescription(event.target.value)}
          />
        )}
      </FormField>
      {create.isError && (
        <Callout tone="bad" title="The project was not created">
          {errorMessage(create.error)}
        </Callout>
      )}
      <div className="flex justify-end gap-2 border-t border-line pt-4">
        <Button type="button" onClick={onClose}>
          Cancel
        </Button>
        <Button type="submit" variant="primary" disabled={!valid || create.isPending}>
          Create project
        </Button>
      </div>
    </form>
  );
}

export function ImportProjectDialog({
  open,
  onClose,
  onImported,
}: {
  open: boolean;
  onClose: () => void;
  onImported: (project: Project) => void;
}) {
  return (
    <Dialog open={open} onClose={onClose} title="Import project">
      {open && <ImportProjectForm onClose={onClose} onImported={onImported} />}
    </Dialog>
  );
}

function ImportProjectForm({
  onClose,
  onImported,
}: {
  onClose: () => void;
  onImported: (project: Project) => void;
}) {
  const importing = useImportProject();
  const [file, setFile] = useState<File | null>(null);
  const [name, setName] = useState("");
  const valid = file != null && (name === "" || PROJECT_NAME.test(name));

  function submit(event: FormEvent) {
    event.preventDefault();
    if (file) importing.mutate({ file, name: name || undefined }, { onSuccess: onImported });
  }

  return (
    <form onSubmit={submit} className="space-y-4 text-sm">
      <FormField
        label="Bundle"
        hint="A .nebulith.zip file exported from a project. Weights stay where the runs wrote them; the bundle carries runs, events, presets and model records."
      >
        {(id) => (
          <input
            id={id}
            type="file"
            accept=".zip,application/zip"
            aria-label="Project bundle"
            className="block w-full text-xs"
            onChange={(event) => setFile(event.target.files?.[0] ?? null)}
          />
        )}
      </FormField>
      <FormField label="Name" hint="Leave empty to keep the name in the bundle.">
        {(id) => (
          <Input
            id={id}
            aria-label="Imported project name"
            aria-invalid={name !== "" && !PROJECT_NAME.test(name)}
            value={name}
            onChange={(event) => setName(event.target.value.trim())}
          />
        )}
      </FormField>
      {importing.error && (
        <Callout tone="bad" title="Could not import the project">
          {errorMessage(importing.error)}
        </Callout>
      )}
      <div className="flex justify-end gap-2">
        <Button type="button" variant="ghost" onClick={onClose}>
          Cancel
        </Button>
        <Button type="submit" variant="primary" disabled={!valid || importing.isPending}>
          Import
        </Button>
      </div>
    </form>
  );
}
