import { ChevronLeft, ChevronRight } from "lucide-react";
import { Fragment, useMemo, useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Segmented } from "@/components/ui/segmented";
import { Switch } from "@/components/ui/switch";
import type { DatasetSample, TokenStats } from "@/lib/api/types";
import { cn } from "@/lib/cn";
import { count } from "@/lib/format";

export function SampleViewer({
  samples,
  specialTokens,
}: {
  samples: readonly DatasetSample[];
  specialTokens: readonly string[];
}) {
  const [index, setIndex] = useState(0);
  const [viewIndex, setViewIndex] = useState(0);
  const [raw, setRaw] = useState(false);
  const pattern = useMemo(() => specialPattern(specialTokens), [specialTokens]);

  if (samples.length === 0) {
    return <p className="text-sm text-muted">No records to preview.</p>;
  }
  const position = Math.min(index, samples.length - 1);
  const sample = samples[position] as DatasetSample;
  const views = sample.views;
  const view = views[Math.min(viewIndex, views.length - 1)];
  const showRaw = raw || !view;

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-2">
        <Button
          size="icon"
          aria-label="Previous record"
          disabled={position === 0}
          onClick={() => setIndex(position - 1)}
        >
          <ChevronLeft />
        </Button>
        <span className="tabular text-xs text-muted">
          Record {sample.row} · {position + 1} of {samples.length}
        </span>
        <Button
          size="icon"
          aria-label="Next record"
          disabled={position === samples.length - 1}
          onClick={() => setIndex(position + 1)}
        >
          <ChevronRight />
        </Button>
        {views.length > 1 && !showRaw && (
          <Segmented
            legend="Sequence"
            className="ml-2"
            value={String(Math.min(viewIndex, views.length - 1))}
            onChange={(value) => setViewIndex(Number(value))}
            options={views.map((item, i) => ({ value: String(i), label: item.label }))}
          />
        )}
        <div className="ml-auto inline-flex items-center gap-2 text-xs text-muted">
          <span aria-hidden>Raw record</span>
          <Switch label="Raw record" checked={showRaw} disabled={!view} onChange={setRaw} />
        </div>
      </div>

      {showRaw ? (
        <pre className="literal max-h-[28rem] overflow-auto rounded-md border border-line bg-canvas p-3 font-mono text-xs leading-relaxed whitespace-pre-wrap break-words">
          {JSON.stringify(sample.raw, null, 2)}
        </pre>
      ) : (
        view && (
          <>
            <pre className="literal max-h-[28rem] overflow-auto rounded-md border border-line bg-canvas p-3 font-mono text-xs leading-relaxed whitespace-pre-wrap break-words">
              {view.segments.map((segment, i) => (
                <span
                  // biome-ignore lint/suspicious/noArrayIndexKey: segments are positional
                  key={i}
                  data-trained={segment.trained}
                  className={cn(
                    segment.trained
                      ? "rounded-sm bg-accent/15 box-decoration-clone text-fg"
                      : "text-muted",
                  )}
                >
                  <Highlighted text={segment.text} pattern={pattern} />
                </span>
              ))}
              {view.clipped && <span className="text-faint"> … (clipped)</span>}
            </pre>
            <div className="flex flex-wrap items-center gap-3 text-xs text-muted">
              <span className="inline-flex items-center gap-1.5">
                <span className="size-2.5 rounded-sm bg-accent/15 ring-1 ring-accent/40" />
                Trained on
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="size-2.5 rounded-sm bg-raised ring-1 ring-line" />
                Context only
              </span>
              {view.tokens != null && (
                <span className="tabular ml-auto">{count(view.tokens)} tokens</span>
              )}
              {view.truncated && <Badge tone="warn">Truncated</Badge>}
            </div>
          </>
        )
      )}
    </div>
  );
}

function Highlighted({ text, pattern }: { text: string; pattern: RegExp | null }) {
  if (!pattern) return <>{text}</>;
  const parts = text.split(pattern);
  return (
    <>
      {parts.map((part, i) =>
        i % 2 === 1 ? (
          // biome-ignore lint/suspicious/noArrayIndexKey: parts are positional
          <span key={i} className="rounded bg-info-soft px-0.5 text-info">
            {part}
          </span>
        ) : (
          // biome-ignore lint/suspicious/noArrayIndexKey: parts are positional
          <Fragment key={i}>{part}</Fragment>
        ),
      )}
    </>
  );
}

function specialPattern(tokens: readonly string[]): RegExp | null {
  const usable = tokens.filter((token) => token.length > 1);
  if (usable.length === 0) return null;
  const escaped = [...usable]
    .sort((a, b) => b.length - a.length)
    .map((token) => token.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  return new RegExp(`(${escaped.join("|")})`, "g");
}

export function TokenHistogram({ stats }: { stats: TokenStats }) {
  const peak = Math.max(1, ...stats.histogram.map((bin) => bin.count));
  const lower = stats.histogram[0]?.start ?? 0;
  const upper = stats.histogram.at(-1)?.end ?? stats.max_seq_length;
  const inside = stats.max_seq_length > lower && stats.max_seq_length < upper;
  const marker = ((stats.max_seq_length - lower) / (upper - lower)) * 100;
  return (
    <figure className="space-y-1.5">
      <div
        role="img"
        aria-label={`Token lengths from ${stats.min} to ${stats.max}; ${stats.truncated} records exceed ${stats.max_seq_length}`}
        className="relative flex h-28 items-end gap-px"
      >
        {stats.histogram.map((bin) => (
          <div
            key={bin.start}
            title={`${bin.start}–${bin.end} tokens: ${bin.count}`}
            className={cn(
              "flex-1 rounded-t-sm",
              bin.start >= stats.max_seq_length ? "bg-warn" : "bg-[var(--chart-1)]",
              bin.count === 0 && "opacity-0",
            )}
            style={{ height: `${Math.max(2, (bin.count / peak) * 100)}%` }}
          />
        ))}
        {inside && (
          <div
            className="absolute inset-y-0 border-l border-dashed border-fg/60"
            style={{ left: `${marker}%` }}
          />
        )}
      </div>
      <figcaption className="tabular flex justify-between gap-3 text-[11px] text-faint">
        <span>{count(lower)}</span>
        <span>
          max_seq_length {count(stats.max_seq_length)}
          {stats.max_seq_length >= upper && " · every record fits"}
        </span>
        <span>{count(upper)} tokens</span>
      </figcaption>
    </figure>
  );
}
