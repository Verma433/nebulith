import { ArrowUp, File, Folder, FolderOpen, House, Search } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Button } from "@/components/ui/button";
import { Callout } from "@/components/ui/callout";
import { Dialog } from "@/components/ui/dialog";
import { Input, Select } from "@/components/ui/input";
import { Spinner } from "@/components/ui/misc";
import { errorMessage } from "@/lib/api/errors";
import { useDirectory } from "@/lib/api/hooks";
import type { DirectoryEntry } from "@/lib/api/types";
import { cn } from "@/lib/cn";
import { bytes, relative } from "@/lib/format";
import type { Browse } from "@/lib/spec/schema";

export interface PickRequest {
  kind: Browse;
  value: string | undefined;
  onPick: (path: string) => void;
}

export function FilePicker({
  target,
  request,
  onClose,
}: {
  target: string;
  request: PickRequest | null;
  onClose: () => void;
}) {
  return (
    <Dialog
      open={request != null}
      onClose={onClose}
      size="lg"
      title={request?.kind === "directory" ? "Choose a folder" : "Choose a file"}
      description={`Browsing ${target}. Paths refer to that machine.`}
    >
      {request && (
        <Browser
          target={target}
          request={request}
          onDone={(path) => {
            request.onPick(path);
            onClose();
          }}
          onCancel={onClose}
        />
      )}
    </Dialog>
  );
}

function Browser({
  target,
  request,
  onDone,
  onCancel,
}: {
  target: string;
  request: PickRequest;
  onDone: (path: string) => void;
  onCancel: () => void;
}) {
  const start = useMemo(() => startingFolder(request), [request]);
  const [path, setPath] = useState<string | null>(start);
  const [typed, setTyped] = useState(start ?? "");
  const [filter, setFilter] = useState("");
  const [selected, setSelected] = useState<string | null>(
    request.kind === "file" ? (request.value ?? null) : null,
  );
  const listing = useDirectory(target, path);
  const data = listing.data;

  useEffect(() => {
    if (listing.isError && path === start && start != null) setPath(null);
  }, [listing.isError, path, start]);

  useEffect(() => {
    if (data) setTyped(data.path);
  }, [data]);

  const entries = useMemo(() => {
    const needle = filter.trim().toLowerCase();
    return (data?.entries ?? []).filter((entry) => entry.name.toLowerCase().includes(needle));
  }, [data, filter]);

  function open(next: string) {
    setPath(next);
    setFilter("");
    setSelected(null);
  }

  function activate(entry: DirectoryEntry) {
    if (entry.kind === "directory") open(entry.path);
    else if (request.kind === "file") setSelected(entry.path);
  }

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-2">
        <Button
          size="icon"
          aria-label="Parent folder"
          disabled={!data?.parent}
          onClick={() => data?.parent && open(data.parent)}
        >
          <ArrowUp />
        </Button>
        <Button size="icon" aria-label="Home folder" onClick={() => data && open(data.home)}>
          <House />
        </Button>
        {data && data.roots.length > 1 && (
          <Select
            aria-label="Drive"
            className="h-8 w-20"
            value={data.roots.find((root) => data.path.startsWith(root)) ?? ""}
            onChange={(event) => open(event.target.value)}
          >
            {data.roots.map((root) => (
              <option key={root} value={root}>
                {root}
              </option>
            ))}
          </Select>
        )}
        <form
          className="min-w-0 flex-1"
          onSubmit={(event) => {
            event.preventDefault();
            if (typed.trim()) open(typed.trim());
          }}
        >
          <Input
            aria-label="Folder path"
            className="h-8 font-mono text-xs"
            value={typed}
            onChange={(event) => setTyped(event.target.value)}
            spellCheck={false}
          />
        </form>
      </div>

      <div className="relative">
        <Search className="pointer-events-none absolute top-2 left-2.5 size-4 text-faint" />
        <Input
          aria-label="Filter"
          placeholder="Filter this folder"
          className="h-8 pl-8"
          value={filter}
          onChange={(event) => setFilter(event.target.value)}
        />
      </div>

      {listing.isError && (
        <Callout tone="bad" title="Cannot open this folder">
          {errorMessage(listing.error)}
        </Callout>
      )}

      <div className="h-80 overflow-auto rounded-md border border-line">
        {listing.isPending ? (
          <Spinner className="m-4" label="Loading folder" />
        ) : entries.length === 0 ? (
          <p className="p-4 text-sm text-muted">This folder is empty.</p>
        ) : (
          <ul aria-label="Folder contents">
            {entries.map((entry) => (
              <li key={entry.path}>
                <button
                  type="button"
                  onClick={() => activate(entry)}
                  onDoubleClick={() => entry.kind === "file" && onDone(entry.path)}
                  aria-pressed={entry.kind === "file" ? samePath(selected, entry.path) : undefined}
                  className={cn(
                    "flex w-full items-center gap-2 px-3 py-1.5 text-left text-sm hover:bg-raised",
                    samePath(selected, entry.path) && "bg-accent-soft hover:bg-accent-soft",
                    entry.kind === "file" && request.kind === "directory" && "text-faint",
                  )}
                >
                  {entry.kind === "directory" ? (
                    <Folder className="size-4 shrink-0 text-accent" aria-hidden />
                  ) : (
                    <File className="size-4 shrink-0 text-faint" aria-hidden />
                  )}
                  <span className="min-w-0 flex-1 truncate">{entry.name}</span>
                  <span className="tabular w-20 shrink-0 text-right text-xs text-faint">
                    {entry.size_bytes != null ? bytes(entry.size_bytes) : ""}
                  </span>
                  <span className="hidden w-24 shrink-0 text-right text-xs text-faint sm:block">
                    {entry.modified ? relative(entry.modified) : ""}
                  </span>
                </button>
              </li>
            ))}
          </ul>
        )}
      </div>
      {data?.truncated && (
        <p className="text-xs text-muted">
          Only the first 5,000 entries are shown. Use the filter.
        </p>
      )}

      <div className="flex flex-wrap items-center justify-end gap-2 border-t border-line pt-3">
        <p className="mr-auto min-w-0 truncate font-mono text-xs text-muted">
          {request.kind === "file" ? (selected ?? "No file selected") : data?.path}
        </p>
        <Button variant="ghost" onClick={onCancel}>
          Cancel
        </Button>
        {request.kind === "file" ? (
          <>
            <Button disabled={!data} onClick={() => data && onDone(data.path)}>
              <FolderOpen />
              Use this folder
            </Button>
            <Button
              variant="primary"
              disabled={!selected}
              onClick={() => selected && onDone(selected)}
            >
              Select file
            </Button>
          </>
        ) : (
          <Button variant="primary" disabled={!data} onClick={() => data && onDone(data.path)}>
            Select this folder
          </Button>
        )}
      </div>
    </div>
  );
}

function samePath(a: string | null, b: string): boolean {
  return a != null && a.replaceAll("\\", "/") === b.replaceAll("\\", "/");
}

function startingFolder(request: PickRequest): string | null {
  const value = request.value?.trim();
  if (!value || !/^([a-zA-Z]:[\\/]|[\\/]|~)/.test(value)) return null;
  if (request.kind === "directory") return value;
  const parent = value.replace(/[\\/][^\\/]*$/, "");
  return /^[a-zA-Z]:$/.test(parent) ? `${parent}\\` : parent || "/";
}
