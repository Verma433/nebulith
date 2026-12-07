import { type FormEvent, useState } from "react";
import { Button } from "@/components/ui/button";
import { Callout } from "@/components/ui/callout";
import { Dialog } from "@/components/ui/dialog";
import { FormField } from "@/components/ui/field";
import { Input, Select, Textarea } from "@/components/ui/input";
import { errorMessage } from "@/lib/api/errors";
import { type PresetDraft, useProjects, useSavePreset } from "@/lib/api/hooks";
import type { Preset } from "@/lib/api/types";

export interface PresetEditing {
  id?: string;
  draft: PresetDraft;
}

export function PresetDialog({
  editing,
  title,
  onClose,
  onSaved,
}: {
  editing: PresetEditing | null;
  title: string;
  onClose: () => void;
  onSaved?: (preset: Preset) => void;
}) {
  return (
    <Dialog open={editing != null} onClose={onClose} title={title}>
      {editing && <PresetForm editing={editing} onClose={onClose} onSaved={onSaved} />}
    </Dialog>
  );
}

function PresetForm({
  editing,
  onClose,
  onSaved,
}: {
  editing: PresetEditing;
  onClose: () => void;
  onSaved?: (preset: Preset) => void;
}) {
  const projects = useProjects();
  const save = useSavePreset();
  const [name, setName] = useState(editing.draft.name);
  const [description, setDescription] = useState(editing.draft.description);
  const [project, setProject] = useState(editing.draft.project ?? "");

  function submit(event: FormEvent) {
    event.preventDefault();
    save.mutate(
      {
        id: editing.id,
        body: { ...editing.draft, name, description, project: project || null },
      },
      {
        onSuccess: (preset) => {
          onSaved?.(preset);
          onClose();
        },
      },
    );
  }

  const names = new Set((projects.data ?? []).map((item) => item.name));
  if (project) names.add(project);

  return (
    <form onSubmit={submit} className="space-y-4 text-sm">
      <FormField label="Name">
        {(id) => (
          <Input
            id={id}
            aria-label="Preset name"
            required
            maxLength={128}
            value={name}
            onChange={(event) => setName(event.target.value)}
          />
        )}
      </FormField>
      <FormField label="Description">
        {(id) => (
          <Textarea
            id={id}
            aria-label="Preset description"
            rows={3}
            value={description}
            onChange={(event) => setDescription(event.target.value)}
          />
        )}
      </FormField>
      <FormField label="Available in">
        {(id) => (
          <Select
            id={id}
            aria-label="Preset project"
            value={project}
            onChange={(event) => setProject(event.target.value)}
          >
            <option value="">All projects</option>
            {[...names].sort().map((item) => (
              <option key={item} value={item}>
                Project {item}
              </option>
            ))}
          </Select>
        )}
      </FormField>
      {save.isError && (
        <Callout tone="bad" title="The preset was not saved">
          {errorMessage(save.error)}
        </Callout>
      )}
      <div className="flex justify-end gap-2 border-t border-line pt-4">
        <Button type="button" onClick={onClose}>
          Cancel
        </Button>
        <Button type="submit" variant="primary" disabled={save.isPending || !name.trim()}>
          {save.isPending ? "Saving…" : "Save preset"}
        </Button>
      </div>
    </form>
  );
}
