import { useVirtualizer } from "@tanstack/react-virtual";
import { ArrowDownToLine, Download, RefreshCw, Search } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Callout } from "@/components/ui/callout";
import { Input } from "@/components/ui/input";
import { EmptyState, Spinner } from "@/components/ui/misc";
import { errorMessage } from "@/lib/api/errors";
import { useLogs } from "@/lib/api/hooks";
import { cn } from "@/lib/cn";
import { download } from "@/lib/download";
import { bytes } from "@/lib/format";

const ROW_HEIGHT = 20;

export function LogViewer({ runId, live }: { runId: string; live: boolean }) {
  const logs = useLogs(runId, live);
  const [query, setQuery] = useState("");
  const [follow, setFollow] = useState(true);
  const scroller = useRef<HTMLDivElement>(null);

  const lines = useMemo(() => {
    const text = logs.data?.text ?? "";
    return (text.endsWith("\n") ? text.slice(0, -1) : text).split(/\r?\n/);
  }, [logs.data]);

  const visible = useMemo(() => {
    const needle = query.trim().toLowerCase();
    const numbered = lines.map((line, index) => ({ line, number: index + 1 }));
    return needle ? numbered.filter((item) => item.line.toLowerCase().includes(needle)) : numbered;
  }, [lines, query]);

  const virtualizer = useVirtualizer({
    count: visible.length,
    getScrollElement: () => scroller.current,
    estimateSize: () => ROW_HEIGHT,
    overscan: 30,
  });

  useEffect(() => {
    if (follow && visible.length) virtualizer.scrollToIndex(visible.length - 1, { align: "end" });
  }, [follow, visible.length, virtualizer]);

  if (logs.isPending) return <Spinner className="m-6" label="Loading logs" />;
  if (logs.isError)
    return (
      <Callout tone="bad" title="Could not load the logs">
        {errorMessage(logs.error)}
      </Callout>
    );

  const truncated = logs.data.size > new TextEncoder().encode(logs.data.text).length;
  const empty = logs.data.size === 0;

  return (
    <div className="overflow-hidden rounded-lg border border-line bg-surface shadow-xs">
      <div className="flex flex-wrap items-center gap-2 border-b border-line p-2">
        <div className="relative min-w-48 flex-1">
          <Search
            className="pointer-events-none absolute top-2.5 left-2.5 size-4 text-faint"
            aria-hidden
          />
          <Input
            aria-label="Search logs"
            placeholder="Search logs"
            className="pl-8"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
          />
        </div>
        {query && (
          <span className="tabular text-xs text-muted">
            {visible.length} of {lines.length} lines
          </span>
        )}
        <Button
          size="sm"
          variant={follow ? "primary" : "secondary"}
          aria-pressed={follow}
          onClick={() => setFollow(!follow)}
        >
          <ArrowDownToLine />
          Follow
        </Button>
        <Button
          size="sm"
          variant="ghost"
          onClick={() => void logs.refetch()}
          aria-label="Refresh logs"
        >
          <RefreshCw className={cn(logs.isFetching && "animate-spin")} />
        </Button>
        <Button size="sm" variant="ghost" onClick={() => download(`${runId}.log`, logs.data.text)}>
          <Download />
          Download
        </Button>
      </div>
      {truncated && (
        <p className="border-b border-line bg-raised/60 px-3 py-1.5 text-xs text-muted">
          Showing the end of the log ({bytes(new TextEncoder().encode(logs.data.text).length)} of{" "}
          {bytes(logs.data.size)}).
        </p>
      )}
      {empty ? (
        <EmptyState title="No output yet" description="The runner's console output appears here." />
      ) : (
        <div
          ref={scroller}
          className="h-[60vh] overflow-auto bg-canvas/40 font-mono text-xs"
          onWheel={(event) => event.deltaY < 0 && setFollow(false)}
        >
          <div className="relative w-full" style={{ height: virtualizer.getTotalSize() }}>
            {virtualizer.getVirtualItems().map((row) => {
              const item = visible[row.index];
              if (!item) return null;
              return (
                <div
                  key={row.key}
                  className="absolute left-0 flex w-full whitespace-pre"
                  style={{ top: row.start, height: ROW_HEIGHT, lineHeight: `${ROW_HEIGHT}px` }}
                >
                  <span className="tabular w-14 shrink-0 select-none pr-3 text-right text-faint">
                    {item.number}
                  </span>
                  <span className="pr-4 text-fg/90">{highlight(item.line, query)}</span>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}

function highlight(line: string, query: string) {
  const needle = query.trim();
  if (!needle) return line;
  const index = line.toLowerCase().indexOf(needle.toLowerCase());
  if (index < 0) return line;
  return (
    <>
      {line.slice(0, index)}
      <mark className="rounded-sm bg-warn-soft text-warn">
        {line.slice(index, index + needle.length)}
      </mark>
      {line.slice(index + needle.length)}
    </>
  );
}
