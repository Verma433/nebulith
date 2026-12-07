import { Link, useNavigate } from "@tanstack/react-router";
import { Boxes, Pencil, Play, Trash2 } from "lucide-react";
import { type FormEvent, useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Callout } from "@/components/ui/callout";
import { Card, CardHeader } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { CopyButton, EmptyState, PageHeader, Spinner } from "@/components/ui/misc";
import { useDraft } from "@/features/new-run/draft";
import { useAccess } from "@/features/session/use-access";
import { errorMessage } from "@/lib/api/errors";
import { useDeleteModel, useModels, useUpdateModel } from "@/lib/api/hooks";
import type { Model } from "@/lib/api/types";
import { bytes, relative, timestamp } from "@/lib/format";
import { groupModels, origin, parseTags, trainable } from "./registry";

export function ModelsPage() {
  const models = useModels();
  const families = groupModels(models.data ?? []);
  const now = Date.now();

  return (
    <div>
      <PageHeader
        title="Models"
        description="Every version your runs exported, with where it came from. Files stay on their target."
      />
      {models.isPending && <Spinner label="Loading models" />}
      {models.isError && (
        <Callout tone="bad" title="Could not load models">
          {errorMessage(models.error)}
        </Callout>
      )}
      {models.data && families.length === 0 && (
        <Card>
          <EmptyState
            icon={<Boxes />}
            title="No models yet"
            description="Models appear here when a run finishes and saves its weights."
          />
        </Card>
      )}
      <div className="space-y-4">
        {families.map((family) => (
          <Card key={family.name} className="overflow-x-auto">
            <CardHeader
              title={family.name}
              description={`${family.versions.length} ${family.versions.length === 1 ? "version" : "versions"}`}
            />
            <table className="w-full text-left text-sm">
              <thead className="text-xs text-muted">
                <tr className="border-y border-line">
                  <th className="px-4 py-2 font-medium">Version</th>
                  <th className="px-4 py-2 font-medium">Artifacts</th>
                  <th className="px-4 py-2 font-medium">From</th>
                  <th className="px-4 py-2 font-medium">Tags</th>
                  <th className="px-4 py-2 font-medium">Created</th>
                </tr>
              </thead>
              <tbody>
                {family.versions.map((version) => (
                  <tr
                    key={version.version}
                    className="border-b border-line align-top last:border-0"
                  >
                    <td className="px-4 py-3">
                      <div className="font-medium">v{version.version}</div>
                      <Link
                        to="/runs/$runId"
                        params={{ runId: version.runId }}
                        className="font-mono text-[11px] text-faint hover:text-accent"
                      >
                        {version.runId}
                      </Link>
                    </td>
                    <td className="px-4 py-3">
                      <ul className="space-y-2">
                        {version.entries.map((entry) => (
                          <ArtifactRow key={entry.id} model={entry} />
                        ))}
                      </ul>
                    </td>
                    <td className="px-4 py-3 text-xs text-muted">
                      {origin(version.entries[0] as Model, models.data ?? [])}
                    </td>
                    <td className="px-4 py-3">
                      <Tags model={version.entries[0] as Model} />
                    </td>
                    <td
                      className="px-4 py-3 text-xs text-muted"
                      title={timestamp(version.createdAt)}
                    >
                      {relative(version.createdAt, now)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Card>
        ))}
      </div>
    </div>
  );
}

function ArtifactRow({ model }: { model: Model }) {
  const navigate = useNavigate();
  const setDraft = useDraft((state) => state.set);
  const setTarget = useDraft((state) => state.setTarget);
  const remove = useDeleteModel(model.id);
  const access = useAccess();
  const changeable = access.canChange(model.project, model.owner);
  const [confirming, setConfirming] = useState(false);

  function trainFrom() {
    setDraft(["model"], { source: "local", path: model.path });
    setTarget(model.target);
    void navigate({ to: "/new" });
  }

  return (
    <li className="text-xs">
      <div className="flex flex-wrap items-center gap-2">
        <Badge>{model.kind}</Badge>
        {model.bytes != null && <span className="tabular text-muted">{bytes(model.bytes)}</span>}
        <span className="text-faint">on {model.target}</span>
        {trainable(model) && access.canContribute(null) && (
          <Button size="sm" variant="ghost" className="h-6 px-1.5" onClick={trainFrom}>
            <Play />
            Train from this
          </Button>
        )}
        {!changeable ? null : confirming ? (
          <>
            <Button
              size="sm"
              variant="ghost"
              className="h-6 px-1.5 text-bad"
              disabled={remove.isPending}
              onClick={() => remove.mutate()}
            >
              Remove from registry
            </Button>
            <Button
              size="sm"
              variant="ghost"
              className="h-6 px-1.5"
              onClick={() => setConfirming(false)}
            >
              Keep
            </Button>
          </>
        ) : (
          <Button
            size="sm"
            variant="ghost"
            className="h-6 px-1.5"
            aria-label={`Remove ${model.kind} of ${model.name} v${model.version} from the registry`}
            onClick={() => setConfirming(true)}
          >
            <Trash2 />
          </Button>
        )}
      </div>
      <div className="mt-0.5 flex items-start gap-1 font-mono text-[11px] break-all text-muted">
        {model.path}
        <CopyButton text={model.path} label={`Copy ${model.kind} path`} />
      </div>
    </li>
  );
}

function Tags({ model }: { model: Model }) {
  const update = useUpdateModel(model.id);
  const access = useAccess();
  const [editing, setEditing] = useState(false);
  const [text, setText] = useState(model.tags?.join(", ") ?? "");
  const tags = parseTags(text);

  function save(event: FormEvent) {
    event.preventDefault();
    if (tags) update.mutate({ tags }, { onSuccess: () => setEditing(false) });
  }

  if (!editing) {
    return (
      <div className="flex flex-wrap items-center gap-1">
        {(model.tags ?? []).map((tag) => (
          <Badge key={tag} tone="info">
            {tag}
          </Badge>
        ))}
        {access.canChange(model.project, model.owner) && (
          <Button
            size="sm"
            variant="ghost"
            className="h-6 px-1.5"
            aria-label={`Edit tags of ${model.name} v${model.version}`}
            onClick={() => setEditing(true)}
          >
            <Pencil />
          </Button>
        )}
      </div>
    );
  }
  return (
    <form onSubmit={save} className="flex items-center gap-1">
      <Input
        aria-label={`Tags of ${model.name} v${model.version}`}
        className="h-7 w-40"
        aria-invalid={tags === null}
        placeholder="prod, v2"
        value={text}
        onChange={(event) => setText(event.target.value)}
      />
      <Button size="sm" type="submit" disabled={tags === null || update.isPending}>
        Save
      </Button>
      {update.error && <span className="text-xs text-bad">{errorMessage(update.error)}</span>}
    </form>
  );
}
