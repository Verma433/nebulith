import { Link } from "@tanstack/react-router";
import { Bookmark, Upload } from "lucide-react";
import { useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { buttonClass } from "@/components/ui/button-styles";
import { Callout } from "@/components/ui/callout";
import { Card } from "@/components/ui/card";
import { Select } from "@/components/ui/input";
import { EmptyState, PageHeader, Spinner } from "@/components/ui/misc";
import { errorMessage } from "@/lib/api/errors";
import { usePresets, useSavePreset } from "@/lib/api/hooks";
import { fromYaml } from "@/lib/spec/yaml";
import { PresetList } from "./preset-list";

const ALL = "";
const SHARED = "_shared";

export function PresetsPage() {
  const presets = usePresets();
  const save = useSavePreset();
  const fileInput = useRef<HTMLInputElement>(null);
  const [scope, setScope] = useState(ALL);
  const [importError, setImportError] = useState<string | null>(null);
  const projects = [...new Set((presets.data ?? []).flatMap((p) => p.project ?? []))].sort();
  const shown = (presets.data ?? []).filter(
    (preset) =>
      scope === ALL || (scope === SHARED ? preset.project == null : preset.project === scope),
  );

  async function importFile(file: File) {
    const text = await file.text();
    const parsed = fromYaml(text);
    if (!parsed.ok) {
      setImportError(`${file.name}: ${parsed.error}`);
      return;
    }
    setImportError(null);
    save.mutate(
      {
        body: {
          name: file.name.replace(/\.ya?ml$/i, ""),
          description: `Imported from ${file.name}`,
          project: null,
          spec: text,
        },
      },
      { onError: (error) => setImportError(`${file.name}: ${errorMessage(error)}`) },
    );
  }

  return (
    <div>
      <PageHeader
        title="Presets"
        description="Saved job specs to start runs from. Export a preset to share it as a YAML file; import one from a colleague."
        actions={
          <>
            {projects.length > 0 && (
              <Select
                aria-label="Filter presets"
                className="w-48"
                value={scope}
                onChange={(event) => setScope(event.target.value)}
              >
                <option value={ALL}>All presets</option>
                <option value={SHARED}>Shared presets</option>
                {projects.map((name) => (
                  <option key={name} value={name}>
                    Project {name}
                  </option>
                ))}
              </Select>
            )}
            <input
              ref={fileInput}
              type="file"
              accept=".yaml,.yml,application/yaml,text/yaml"
              className="hidden"
              aria-label="Import a preset from YAML"
              onChange={(event) => {
                const file = event.target.files?.[0];
                if (file) void importFile(file);
                event.target.value = "";
              }}
            />
            <Button onClick={() => fileInput.current?.click()} disabled={save.isPending}>
              <Upload />
              Import
            </Button>
          </>
        }
      />
      {importError && (
        <Callout tone="bad" title="Import failed" className="mb-4">
          {importError}
        </Callout>
      )}
      {presets.isPending && <Spinner label="Loading presets" />}
      {presets.isError && (
        <Callout tone="bad" title="Could not load presets">
          {errorMessage(presets.error)}
        </Callout>
      )}
      {presets.data && presets.data.length === 0 && (
        <Card>
          <EmptyState
            icon={<Bookmark />}
            title="No presets yet"
            description="On the new-run page, choose Save as preset to keep a configuration for later."
            action={
              <Link to="/new" className={buttonClass("primary")}>
                Configure a run
              </Link>
            }
          />
        </Card>
      )}
      {shown.length > 0 && <PresetList presets={shown} />}
    </div>
  );
}
