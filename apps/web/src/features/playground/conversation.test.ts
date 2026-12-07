import { describe, expect, it } from "vitest";
import type { GenerationChunk } from "@/lib/api/types";
import {
  type Column,
  DEFAULT_SETTINGS,
  history,
  reduce,
  requestFor,
  tokensPerSecond,
} from "./conversation";
import { readChunks } from "./stream";

const empty: Column[] = [
  { id: "base", checkpoint: null, turns: [], phase: "idle" },
  { id: "tuned", checkpoint: "/runs/r/checkpoints/checkpoint-10", turns: [], phase: "idle" },
];

function stream(...chunks: GenerationChunk[]): (columns: Column[]) => Column[] {
  return (columns) =>
    chunks.reduce((state, chunk) => reduce(state, { type: "chunk", id: "tuned", chunk }), columns);
}

describe("playground conversation", () => {
  it("sends one prompt to every column and streams answers separately", () => {
    const sent = reduce(empty, { type: "send", prompt: "Hi" });
    const answered = stream(
      { type: "queued", position: 1 },
      { type: "loading" },
      { type: "started", prompt_tokens: 4, load_seconds: 2 },
      { type: "text", text: "Hel" },
      { type: "text", text: "lo" },
      { type: "done", completion_tokens: 2, seconds: 0.5, finish_reason: "stop" },
    )(sent);

    const [base, tuned] = answered as [Column, Column];
    expect(base.phase).toBe("queued");
    expect(base.turns.at(-1)).toEqual({ role: "assistant", content: "" });
    expect(tuned.phase).toBe("idle");
    expect(tuned.turns.at(-1)).toMatchObject({
      content: "Hello",
      stats: { promptTokens: 4, loadSeconds: 2, completionTokens: 2, finish: "stop" },
    });
    expect(tokensPerSecond(tuned.turns.at(-1)?.stats)).toBe(4);
  });

  it("keeps each column's own answers in its history and skips failed turns", () => {
    let columns = reduce(empty, { type: "send", prompt: "First" });
    columns = stream({ type: "error", message: "out of memory" })(columns);
    columns = reduce(columns, { type: "send", prompt: "Second" });
    columns = stream({ type: "text", text: "Answer" }, { type: "done" })(columns);
    columns = reduce(columns, { type: "send", prompt: "Third" });

    const tuned = columns[1] as Column;
    expect(history(tuned)).toEqual([
      { role: "user", content: "Second" },
      { role: "assistant", content: "Answer" },
      { role: "user", content: "Third" },
    ]);
    expect(tuned.turns[1]?.error).toBe("out of memory");
  });

  it("builds requests with the column's weights and trims an empty system prompt", () => {
    const columns = reduce(empty, { type: "send", prompt: "Hi" });

    const request = requestFor(columns[1] as Column, { ...DEFAULT_SETTINGS, system_prompt: "  " });

    expect(request.checkpoint).toBe("/runs/r/checkpoints/checkpoint-10");
    expect(request.messages).toEqual([{ role: "user", content: "Hi" }]);
    expect(request.settings?.system_prompt).toBeNull();
  });

  it("changing a column's model starts its conversation over", () => {
    const columns = reduce(reduce(empty, { type: "send", prompt: "Hi" }), {
      type: "choose",
      id: "base",
      checkpoint: "/x",
    });

    expect(columns[0]).toMatchObject({ checkpoint: "/x", turns: [] });
    expect(columns[1]?.turns).toHaveLength(2);
  });
});

describe("readChunks", () => {
  it("parses newline-delimited chunks split across reads", async () => {
    const encoder = new TextEncoder();
    const parts = ['{"type":"text","te', 'xt":"a"}\n{"type":"done"}', "\n"];
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        for (const part of parts) controller.enqueue(encoder.encode(part));
        controller.close();
      },
    });

    const chunks: GenerationChunk[] = [];
    for await (const chunk of readChunks(body)) chunks.push(chunk);

    expect(chunks).toEqual([{ type: "text", text: "a" }, { type: "done" }]);
  });
});
