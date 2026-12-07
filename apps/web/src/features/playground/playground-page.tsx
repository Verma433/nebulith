import { Link } from "@tanstack/react-router";
import { ChevronRight, Eraser, MemoryStick, Plus, Send, Square, X } from "lucide-react";
import { type KeyboardEvent, useEffect, useMemo, useReducer, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Callout } from "@/components/ui/callout";
import { Card } from "@/components/ui/card";
import { Input, Select, Textarea } from "@/components/ui/input";
import { PageHeader, Spinner } from "@/components/ui/misc";
import { Switch } from "@/components/ui/switch";
import { useApi } from "@/features/connection/api-context";
import { errorMessage } from "@/lib/api/errors";
import { useCheckpoints, useRun, useRuns, useUnloadPlayground } from "@/lib/api/hooks";
import type { Checkpoint } from "@/lib/api/types";
import { cn } from "@/lib/cn";
import { metric } from "@/lib/format";
import { getAt } from "@/lib/spec/paths";
import { fromYaml } from "@/lib/spec/yaml";
import {
  type Column,
  DEFAULT_SETTINGS,
  type Phase,
  reduce,
  requestFor,
  type Settings,
  type Turn,
  tokensPerSecond,
} from "./conversation";
import { generate } from "./stream";

const MAX_COLUMNS = 4;
const BASE = "";

export function PlaygroundPage({ runId, checkpoint }: { runId: string; checkpoint?: string }) {
  const detail = useRun(runId);
  const checkpoints = useCheckpoints(runId, 0);

  const fresh = checkpoints.isFetchedAfterMount || checkpoints.isError;
  if (detail.isPending || !fresh) {
    return <Spinner className="m-8" label="Loading the run" />;
  }
  if (detail.isError) {
    return (
      <Callout tone="bad" title="Could not load this run">
        {errorMessage(detail.error)}
      </Callout>
    );
  }
  const parsed = fromYaml(detail.data.spec);
  const hasBase = !(parsed.ok && getAt(parsed.spec, ["model", "source"]) === "config");
  return (
    <Playground
      runId={runId}
      name={detail.data.name}
      target={detail.data.target}
      hasBase={hasBase}
      checkpoints={checkpoints.data ?? []}
      checkpointsError={checkpoints.isError ? errorMessage(checkpoints.error) : null}
      preferred={checkpoint}
    />
  );
}

function initialColumns(
  hasBase: boolean,
  checkpoints: Checkpoint[],
  preferred: string | undefined,
): Column[] {
  const latest = checkpoints.filter((item) => item.kind === "checkpoint").at(-1);
  const compare = checkpoints.find((item) => item.path === preferred) ?? latest ?? checkpoints[0];
  const models = [hasBase ? null : undefined, compare?.path].filter(
    (value): value is string | null => value !== undefined,
  );
  return models.map((model, index) => ({
    id: `column-${index}`,
    checkpoint: model,
    turns: [],
    phase: "idle",
  }));
}

function Playground({
  runId,
  name,
  target,
  hasBase,
  checkpoints,
  checkpointsError,
  preferred,
}: {
  runId: string;
  name: string;
  target: string;
  hasBase: boolean;
  checkpoints: Checkpoint[];
  checkpointsError: string | null;
  preferred: string | undefined;
}) {
  const { connection } = useApi();
  const runs = useRuns();
  const unload = useUnloadPlayground(target);
  const [columns, dispatch] = useReducer(reduce, undefined, () =>
    initialColumns(hasBase, checkpoints, preferred),
  );
  const [settings, setSettings] = useState<Settings>(DEFAULT_SETTINGS);
  const [prompt, setPrompt] = useState("");
  const controllers = useRef(new Map<string, AbortController>());
  const nextId = useRef(columns.length);
  const busy = columns.some((column) => column.phase !== "idle");
  const training = (runs.data ?? []).some(
    (run) => run.target === target && (run.status === "running" || run.status === "provisioning"),
  );

  useEffect(() => {
    const active = controllers.current;
    return () => {
      for (const controller of active.values()) controller.abort();
    };
  }, []);

  async function consume(column: Column) {
    const controller = new AbortController();
    controllers.current.set(column.id, controller);
    try {
      const request = requestFor(column, settings);
      for await (const chunk of generate(connection, runId, request, controller.signal)) {
        dispatch({ type: "chunk", id: column.id, chunk });
      }
    } catch (error) {
      dispatch({ type: "fail", id: column.id, message: errorMessage(error) });
    } finally {
      controllers.current.delete(column.id);
      if (controller.signal.aborted) dispatch({ type: "stopped", id: column.id });
    }
  }

  function send() {
    const text = prompt.trim();
    if (!text || busy || columns.length === 0) return;
    const next = reduce(columns, { type: "send", prompt: text });
    dispatch({ type: "send", prompt: text });
    setPrompt("");
    for (const column of next) void consume(column);
  }

  function stop() {
    for (const controller of controllers.current.values()) controller.abort();
  }

  function onKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
      event.preventDefault();
      send();
    }
  }

  function addColumn() {
    const used = new Set(columns.map((column) => column.checkpoint));
    const unused = checkpoints.find((item) => !used.has(item.path));
    const checkpoint = unused?.path ?? (hasBase ? null : (checkpoints[0]?.path ?? null));
    dispatch({ type: "add", id: `column-${nextId.current++}`, checkpoint });
  }

  return (
    <div className="flex min-h-[calc(100vh-3rem)] flex-col">
      <nav aria-label="Breadcrumb" className="mb-3 flex items-center gap-1 text-xs text-muted">
        <Link to="/runs" className="hover:text-fg">
          Runs
        </Link>
        <ChevronRight className="size-3" aria-hidden />
        <Link to="/runs/$runId" params={{ runId }} className="truncate hover:text-fg">
          {name}
        </Link>
        <ChevronRight className="size-3" aria-hidden />
        <span className="text-fg">Playground</span>
      </nav>
      <PageHeader
        title="Playground"
        description={`Send one prompt to the base model and checkpoints of ${name} and compare the answers.`}
        actions={
          <Button
            onClick={() => unload.mutate()}
            disabled={unload.isPending || busy}
            title="Unload every model the playground holds on this target"
          >
            <MemoryStick />
            {unload.isSuccess ? "Memory freed" : "Free GPU memory"}
          </Button>
        }
      />
      {training && (
        <Callout tone="warn" title="A training run is active on this target" className="mb-4">
          The playground shares its GPU. Large models may run out of memory until training finishes
          or is paused.
        </Callout>
      )}
      {checkpointsError && (
        <Callout tone="warn" title="Checkpoints could not be listed" className="mb-4">
          {checkpointsError}
        </Callout>
      )}
      {unload.isError && (
        <Callout tone="bad" title="Could not free memory" className="mb-4">
          {errorMessage(unload.error)}
        </Callout>
      )}

      <div className="grid flex-1 gap-4 lg:grid-cols-[17rem_minmax(0,1fr)]">
        <SettingsPanel settings={settings} onChange={setSettings} disabled={busy} />
        <div className="flex min-w-0 flex-col gap-4">
          <div
            className={cn(
              "grid min-h-[24rem] flex-1 gap-4",
              columns.length > 1 && "md:grid-cols-2",
              columns.length > 2 && "2xl:grid-cols-3",
              columns.length > 3 && "2xl:grid-cols-4",
            )}
          >
            {columns.map((column, index) => (
              <ColumnView
                key={column.id}
                column={column}
                index={index}
                hasBase={hasBase}
                checkpoints={checkpoints}
                disabled={busy}
                removable={columns.length > 1}
                onChoose={(checkpoint) => dispatch({ type: "choose", id: column.id, checkpoint })}
                onRemove={() => dispatch({ type: "remove", id: column.id })}
              />
            ))}
            {columns.length === 0 && (
              <Card className="grid place-items-center p-8 text-sm text-muted">
                This run has no base weights and no checkpoints yet.
              </Card>
            )}
          </div>
          <Card className="p-3">
            <label htmlFor="playground-prompt" className="sr-only">
              Prompt
            </label>
            <Textarea
              id="playground-prompt"
              rows={3}
              value={prompt}
              placeholder="Ask something. Ctrl+Enter sends to every column."
              onChange={(event) => setPrompt(event.target.value)}
              onKeyDown={onKeyDown}
              className="resize-y border-0 shadow-none focus:ring-0"
            />
            <div className="mt-2 flex flex-wrap items-center gap-2">
              <Button
                size="sm"
                variant="ghost"
                onClick={addColumn}
                disabled={busy || columns.length >= MAX_COLUMNS}
              >
                <Plus />
                Add model
              </Button>
              <Button
                size="sm"
                variant="ghost"
                onClick={() => dispatch({ type: "clear" })}
                disabled={busy}
              >
                <Eraser />
                Clear
              </Button>
              <div className="ml-auto flex gap-2">
                {busy && (
                  <Button size="sm" variant="danger" onClick={stop}>
                    <Square />
                    Stop
                  </Button>
                )}
                <Button
                  size="sm"
                  variant="primary"
                  onClick={send}
                  disabled={busy || !prompt.trim() || columns.length === 0}
                >
                  <Send />
                  Send
                </Button>
              </div>
            </div>
          </Card>
        </div>
      </div>
    </div>
  );
}

function modelLabel(checkpoint: Checkpoint): string {
  if (checkpoint.kind === "artifact") return `Export: ${checkpoint.name} (${checkpoint.weights})`;
  return `Step ${checkpoint.step?.toLocaleString() ?? "?"} (${checkpoint.weights})`;
}

function ColumnView({
  column,
  index,
  hasBase,
  checkpoints,
  disabled,
  removable,
  onChoose,
  onRemove,
}: {
  column: Column;
  index: number;
  hasBase: boolean;
  checkpoints: Checkpoint[];
  disabled: boolean;
  removable: boolean;
  onChoose: (checkpoint: string | null) => void;
  onRemove: () => void;
}) {
  const transcript = useRef<HTMLDivElement>(null);
  const last = column.turns.at(-1);

  // biome-ignore lint/correctness/useExhaustiveDependencies: scroll whenever the answer grows
  useEffect(() => {
    const element = transcript.current;
    if (element) element.scrollTop = element.scrollHeight;
  }, [last?.content, column.turns.length]);

  return (
    <Card className="flex min-h-0 min-w-0 flex-col" aria-label={`Column ${index + 1}`}>
      <div className="flex items-center gap-2 border-b border-line p-2">
        <Select
          aria-label={`Model for column ${index + 1}`}
          className="h-8 text-xs"
          value={column.checkpoint ?? BASE}
          disabled={disabled}
          onChange={(event) => onChoose(event.target.value || null)}
        >
          {hasBase && <option value={BASE}>Base model</option>}
          {checkpoints.map((item) => (
            <option key={item.path} value={item.path}>
              {modelLabel(item)}
            </option>
          ))}
        </Select>
        {removable && (
          <Button
            size="icon"
            variant="ghost"
            className="h-7 w-7"
            aria-label={`Remove column ${index + 1}`}
            disabled={disabled}
            onClick={onRemove}
          >
            <X />
          </Button>
        )}
      </div>
      <div
        ref={transcript}
        className="max-h-[60vh] min-h-48 flex-1 space-y-3 overflow-y-auto p-3 text-sm"
        aria-live="polite"
      >
        {column.turns.length === 0 && (
          <p className="text-xs text-faint">Answers from this model appear here.</p>
        )}
        {column.turns.map((turn, position) => (
          <TurnView
            // biome-ignore lint/suspicious/noArrayIndexKey: turns are append-only
            key={position}
            turn={turn}
            phase={position === column.turns.length - 1 ? column.phase : "idle"}
            position={column.position}
          />
        ))}
      </div>
    </Card>
  );
}

function TurnView({
  turn,
  phase,
  position,
}: {
  turn: Turn;
  phase: Phase;
  position: number | undefined;
}) {
  if (turn.role === "user") {
    return (
      <div className="ml-6 rounded-lg bg-accent-soft px-3 py-2 whitespace-pre-wrap text-fg">
        {turn.content}
      </div>
    );
  }
  const waiting =
    phase === "queued"
      ? position
        ? `Waiting for ${position} request${position === 1 ? "" : "s"} ahead…`
        : "Waiting…"
      : phase === "loading"
        ? "Loading the model…"
        : null;
  return (
    <div className="space-y-1" data-testid="answer">
      {waiting && !turn.content && (
        <p className="flex items-center gap-2 text-xs text-muted">
          <Spinner className="size-3.5" label={waiting} />
          {waiting}
        </p>
      )}
      {(turn.content || phase === "streaming") && (
        <p className="literal whitespace-pre-wrap text-fg">
          {turn.content}
          {phase === "streaming" && (
            <span className="ml-0.5 inline-block h-4 w-1.5 animate-pulse bg-accent align-text-bottom" />
          )}
        </p>
      )}
      {turn.error && <p className="text-xs text-bad">{turn.error}</p>}
      {turn.stats && phase === "idle" && <StatsLine turn={turn} />}
    </div>
  );
}

function StatsLine({ turn }: { turn: Turn }) {
  const stats = turn.stats;
  if (!stats) return null;
  const rate = tokensPerSecond(stats);
  const parts = [
    stats.completionTokens != null && `${stats.completionTokens} tokens`,
    rate != null && `${metric(rate)} tok/s`,
    stats.loadSeconds != null &&
      stats.loadSeconds >= 0.5 &&
      `loaded in ${stats.loadSeconds.toFixed(1)} s`,
    stats.finish === "length" && "hit max tokens",
    stats.finish === "cancelled" && "stopped",
  ].filter(Boolean);
  return <p className="tabular text-[11px] text-faint">{parts.join(" · ")}</p>;
}

function SettingsPanel({
  settings,
  onChange,
  disabled,
}: {
  settings: Settings;
  onChange: (settings: Settings) => void;
  disabled: boolean;
}) {
  const set = <K extends keyof Settings>(key: K, value: Settings[K]) =>
    onChange({ ...settings, [key]: value });
  const changed = useMemo(
    () => JSON.stringify(settings) !== JSON.stringify(DEFAULT_SETTINGS),
    [settings],
  );

  return (
    <Card className="h-fit space-y-4 p-4" aria-label="Generation settings">
      <div className="flex items-center justify-between">
        <h2 className="text-sm font-semibold">Generation</h2>
        {changed && (
          <Button size="sm" variant="ghost" onClick={() => onChange(DEFAULT_SETTINGS)}>
            Reset
          </Button>
        )}
      </div>
      <fieldset disabled={disabled} className="space-y-4">
        <div className="space-y-1">
          <label htmlFor="setting-system" className="text-xs font-medium text-muted">
            System prompt
          </label>
          <Textarea
            id="setting-system"
            rows={3}
            value={settings.system_prompt}
            placeholder="Optional instruction for every column"
            onChange={(event) => set("system_prompt", event.target.value)}
            className="text-xs"
          />
        </div>
        <NumberField
          id="setting-temperature"
          label="Temperature"
          hint="0 always picks the likeliest token"
          value={settings.temperature}
          min={0}
          max={5}
          step={0.05}
          onChange={(value) => set("temperature", value)}
        />
        <NumberField
          id="setting-top-p"
          label="Top-p"
          value={settings.top_p}
          min={0.01}
          max={1}
          step={0.01}
          onChange={(value) => set("top_p", value)}
        />
        <NumberField
          id="setting-top-k"
          label="Top-k"
          hint="0 turns it off"
          value={settings.top_k}
          min={0}
          max={10000}
          step={1}
          onChange={(value) => set("top_k", Math.round(value))}
        />
        <NumberField
          id="setting-max-tokens"
          label="Max new tokens"
          value={settings.max_new_tokens}
          min={1}
          max={32768}
          step={1}
          onChange={(value) => set("max_new_tokens", Math.round(value))}
        />
        <NumberField
          id="setting-repetition"
          label="Repetition penalty"
          hint="1 means no penalty"
          value={settings.repetition_penalty}
          min={0.5}
          max={3}
          step={0.05}
          onChange={(value) => set("repetition_penalty", value)}
        />
        <div className="space-y-1">
          <label htmlFor="setting-seed" className="text-xs font-medium text-muted">
            Seed
          </label>
          <Input
            id="setting-seed"
            type="number"
            min={0}
            className="h-8 text-xs"
            placeholder="Random"
            value={settings.seed ?? ""}
            onChange={(event) =>
              set(
                "seed",
                event.target.value === "" ? null : Math.max(0, Number(event.target.value)),
              )
            }
          />
        </div>
        <div className="flex items-center justify-between gap-3">
          <label htmlFor="setting-template" className="text-xs font-medium text-muted">
            Use the chat template
          </label>
          <Switch
            id="setting-template"
            checked={settings.chat_template}
            onChange={(value) => set("chat_template", value)}
            disabled={disabled}
          />
        </div>
      </fieldset>
    </Card>
  );
}

function NumberField({
  id,
  label,
  hint,
  value,
  min,
  max,
  step,
  onChange,
}: {
  id: string;
  label: string;
  hint?: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (value: number) => void;
}) {
  return (
    <div className="space-y-1">
      <div className="flex items-baseline justify-between gap-2">
        <label htmlFor={id} className="text-xs font-medium text-muted">
          {label}
        </label>
        {hint && <span className="text-[11px] text-faint">{hint}</span>}
      </div>
      <Input
        id={id}
        type="number"
        className="h-8 text-xs"
        value={value}
        min={min}
        max={max}
        step={step}
        onChange={(event) => {
          const next = Number(event.target.value);
          if (event.target.value !== "" && Number.isFinite(next)) {
            onChange(Math.min(max, Math.max(min, next)));
          }
        }}
      />
    </div>
  );
}
