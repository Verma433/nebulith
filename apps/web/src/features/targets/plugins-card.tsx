import { Puzzle } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Callout } from "@/components/ui/callout";
import { Card, CardBody, CardHeader } from "@/components/ui/card";
import { Spinner } from "@/components/ui/misc";
import { errorMessage } from "@/lib/api/errors";
import { usePlugins } from "@/lib/api/hooks";
import type { InstalledPlugin } from "@/lib/api/types";

const EXTENSION_POINTS: Record<string, string> = {
  "nebulith.engines": "Training engines",
  "nebulith.data_loaders": "Data loaders",
  "nebulith.exporters": "Exporters",
  "nebulith.trackers": "Trackers",
  "nebulith.schedulers": "Schedulers",
  "nebulith.providers": "Cloud providers",
};

export function groupPlugins(plugins: readonly InstalledPlugin[]) {
  const groups = new Map<string, InstalledPlugin[]>();
  for (const plugin of plugins) {
    const label = EXTENSION_POINTS[plugin.group] ?? plugin.group;
    groups.set(label, [...(groups.get(label) ?? []), plugin]);
  }
  return [...groups.entries()];
}

export function PluginsCard({ target }: { target: string }) {
  const plugins = usePlugins(target);

  if (plugins.isPending) {
    return (
      <Card>
        <CardBody className="flex items-center gap-2 text-sm text-muted">
          <Spinner /> Listing plugins…
        </CardBody>
      </Card>
    );
  }
  if (plugins.isError) {
    return (
      <Callout tone="bad" title="Could not list the plugins">
        {errorMessage(plugins.error)}
      </Callout>
    );
  }

  return (
    <Card>
      <CardHeader
        title={
          <span className="flex items-center gap-2">
            <Puzzle className="size-4" /> Plugins
          </span>
        }
        description="Engines, data loaders, exporters, trackers and schedulers this target offers. Name them in a spec to use them."
      />
      <CardBody className="space-y-4 text-sm">
        {groupPlugins(plugins.data).map(([label, items]) => (
          <div key={label}>
            <h3 className="mb-1 font-medium">{label}</h3>
            <ul className="divide-y divide-border">
              {items.map((plugin) => (
                <li key={plugin.name} className="flex flex-wrap items-baseline gap-x-3 py-1.5">
                  <span className="font-mono">{plugin.name}</span>
                  {plugin.builtin ? (
                    <Badge tone="info">built in</Badge>
                  ) : (
                    <span className="text-xs text-muted">
                      {plugin.distribution} {plugin.version}
                    </span>
                  )}
                  {plugin.error ? (
                    <span className="text-bad">{plugin.error}</span>
                  ) : (
                    <span className="text-muted">{plugin.description}</span>
                  )}
                </li>
              ))}
            </ul>
          </div>
        ))}
      </CardBody>
    </Card>
  );
}
