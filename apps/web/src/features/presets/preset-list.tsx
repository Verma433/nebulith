import { useNavigate } from "@tanstack/react-router";
import { Copy, FileDown, Pencil, Play, Trash2 } from "lucide-react";
import { useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { ConfirmDialog } from "@/components/ui/confirm";
import { useDraft } from "@/features/new-run/draft";
import { useAccess } from "@/features/session/use-access";
import { errorMessage } from "@/lib/api/errors";
import { useDeletePreset, useSavePreset } from "@/lib/api/hooks";
import type { Preset } from "@/lib/api/types";
import { download } from "@/lib/download";
import { relative } from "@/lib/format";
import { fromYaml } from "@/lib/spec/yaml";
import { PresetDialog, type PresetEditing } from "./preset-dialog";

export function presetFileName(preset: Pick<Preset, "name">): string {
  const slug = preset.name
    .toLowerCase()
    .replace(/[^a-z0-9._-]+/g, "-")
    .replace(/^-+|-+$/g, "");
  return `${slug || "preset"}.yaml`;
}

export function PresetList({
  presets,
  showProject = true,
}: {
  presets: readonly Preset[];
  showProject?: boolean;
}) {
  const navigate = useNavigate();
  const replaceDraft = useDraft((state) => state.replace);
  const duplicate = useSavePreset();
  const remove = useDeletePreset();
  const access = useAccess();
  const [editing, setEditing] = useState<PresetEditing | null>(null);
  const [deleting, setDeleting] = useState<Preset | null>(null);
  const [problem, setProblem] = useState<string | null>(null);

  function use(preset: Preset) {
    const parsed = fromYaml(preset.spec);
    if (!parsed.ok) {
      setProblem(`${preset.name}: ${parsed.error}`);
      return;
    }
    replaceDraft(parsed.spec);
    void navigate({ to: "/new" });
  }

  function copy(preset: Preset) {
    duplicate.mutate(
      {
        body: {
          name: `${preset.name} copy`,
          description: preset.description,
          project: preset.project,
          spec: preset.spec,
        },
      },
      { onError: (error) => setProblem(errorMessage(error)) },
    );
  }

  return (
    <>
      {problem && <p className="mb-2 text-xs text-bad">{problem}</p>}
      <Card className="overflow-x-auto">
        <table className="w-full text-left text-sm">
          <thead className="text-xs text-muted">
            <tr className="border-b border-line">
              <th className="px-4 py-2.5 font-medium">Preset</th>
              {showProject && <th className="px-4 py-2.5 font-medium">Available in</th>}
              <th className="px-4 py-2.5 font-medium">Spec</th>
              <th className="px-4 py-2.5 font-medium">Updated</th>
              <th className="px-4 py-2.5 text-right font-medium">
                <span className="sr-only">Actions</span>
              </th>
            </tr>
          </thead>
          <tbody>
            {presets.map((preset) => (
              <tr key={preset.id} className="border-b border-line last:border-0">
                <td className="max-w-md px-4 py-3">
                  <div className="font-medium">{preset.name}</div>
                  {preset.description && (
                    <div className="truncate text-xs text-muted" title={preset.description}>
                      {preset.description}
                    </div>
                  )}
                </td>
                {showProject && (
                  <td className="px-4 py-3 text-muted">{preset.project ?? "All projects"}</td>
                )}
                <td className="px-4 py-3">
                  <Badge tone={preset.valid ? "ok" : "warn"}>
                    {preset.valid ? "Ready" : "Incomplete"}
                  </Badge>
                </td>
                <td className="px-4 py-3 text-muted">{relative(preset.updated_at)}</td>
                <td className="px-4 py-3">
                  <div className="flex justify-end gap-1">
                    <Button size="sm" variant="primary" onClick={() => use(preset)}>
                      <Play />
                      Use
                    </Button>
                    {access.canChange(preset.project, preset.owner) && (
                      <Button
                        size="icon"
                        variant="ghost"
                        aria-label={`Edit ${preset.name}`}
                        title="Rename or move"
                        onClick={() =>
                          setEditing({
                            id: preset.id,
                            draft: {
                              name: preset.name,
                              description: preset.description,
                              project: preset.project,
                              spec: preset.spec,
                            },
                          })
                        }
                      >
                        <Pencil />
                      </Button>
                    )}
                    <Button
                      size="icon"
                      variant="ghost"
                      aria-label={`Duplicate ${preset.name}`}
                      title="Duplicate"
                      onClick={() => copy(preset)}
                      disabled={duplicate.isPending}
                    >
                      <Copy />
                    </Button>
                    <Button
                      size="icon"
                      variant="ghost"
                      aria-label={`Export ${preset.name}`}
                      title="Export as a YAML job spec"
                      onClick={() =>
                        download(presetFileName(preset), preset.spec, "application/yaml")
                      }
                    >
                      <FileDown />
                    </Button>
                    {access.canChange(preset.project, preset.owner) && (
                      <Button
                        size="icon"
                        variant="ghost"
                        aria-label={`Delete ${preset.name}`}
                        title="Delete"
                        onClick={() => setDeleting(preset)}
                      >
                        <Trash2 />
                      </Button>
                    )}
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </Card>
      <PresetDialog editing={editing} title="Edit preset" onClose={() => setEditing(null)} />
      <ConfirmDialog
        open={deleting != null}
        title="Delete preset"
        confirmLabel="Delete"
        pending={remove.isPending}
        error={remove.isError ? errorMessage(remove.error) : undefined}
        onClose={() => {
          setDeleting(null);
          remove.reset();
        }}
        onConfirm={() =>
          deleting && remove.mutate(deleting.id, { onSuccess: () => setDeleting(null) })
        }
      >
        <p>
          Delete <strong>{deleting?.name}</strong>? Runs started from it are not affected.
        </p>
      </ConfirmDialog>
    </>
  );
}
