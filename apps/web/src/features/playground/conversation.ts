import type { ChatMessage, GenerationChunk, GenerationRequest } from "@/lib/api/types";

export interface Settings {
  system_prompt: string;
  max_new_tokens: number;
  temperature: number;
  top_p: number;
  top_k: number;
  repetition_penalty: number;
  seed: number | null;
  chat_template: boolean;
}

export const DEFAULT_SETTINGS: Settings = {
  system_prompt: "",
  max_new_tokens: 256,
  temperature: 0.7,
  top_p: 0.95,
  top_k: 50,
  repetition_penalty: 1,
  seed: null,
  chat_template: true,
};

export interface Stats {
  promptTokens?: number;
  completionTokens?: number;
  seconds?: number;
  loadSeconds?: number;
  finish?: GenerationChunk["finish_reason"];
}

export interface Turn {
  role: "user" | "assistant";
  content: string;
  stats?: Stats;
  error?: string;
}

export type Phase = "idle" | "queued" | "loading" | "streaming";

export interface Column {
  id: string;
  checkpoint: string | null;
  turns: Turn[];
  phase: Phase;
  position?: number;
}

export type Action =
  | { type: "add"; id: string; checkpoint: string | null }
  | { type: "remove"; id: string }
  | { type: "choose"; id: string; checkpoint: string | null }
  | { type: "send"; prompt: string }
  | { type: "chunk"; id: string; chunk: GenerationChunk }
  | { type: "fail"; id: string; message: string }
  | { type: "stopped"; id: string }
  | { type: "clear" };

export function reduce(columns: Column[], action: Action): Column[] {
  switch (action.type) {
    case "add":
      return [
        ...columns,
        { id: action.id, checkpoint: action.checkpoint, turns: [], phase: "idle" },
      ];
    case "remove":
      return columns.filter((column) => column.id !== action.id);
    case "choose":
      return columns.map((column) =>
        column.id === action.id ? { ...column, checkpoint: action.checkpoint, turns: [] } : column,
      );
    case "send":
      return columns.map((column) => ({
        ...column,
        phase: "queued",
        position: undefined,
        turns: [
          ...column.turns,
          { role: "user", content: action.prompt },
          { role: "assistant", content: "" },
        ],
      }));
    case "chunk":
      return columns.map((column) =>
        column.id === action.id ? applyChunk(column, action.chunk) : column,
      );
    case "fail":
      return columns.map((column) =>
        column.id === action.id && column.phase !== "idle"
          ? {
              ...updateAnswer(column, (turn) => ({ ...turn, error: action.message })),
              phase: "idle",
            }
          : column,
      );
    case "stopped":
      return columns.map((column) =>
        column.id === action.id && column.phase !== "idle"
          ? {
              ...updateAnswer(column, (turn) => ({
                ...turn,
                stats: { ...turn.stats, finish: "cancelled" },
              })),
              phase: "idle",
            }
          : column,
      );
    case "clear":
      return columns.map((column) => ({ ...column, turns: [], phase: "idle" }));
  }
}

export function applyChunk(column: Column, chunk: GenerationChunk): Column {
  switch (chunk.type) {
    case "queued":
      return { ...column, phase: "queued", position: chunk.position };
    case "loading":
      return { ...column, phase: "loading" };
    case "started":
      return {
        ...updateAnswer(column, (turn) => ({
          ...turn,
          stats: { promptTokens: chunk.prompt_tokens, loadSeconds: chunk.load_seconds },
        })),
        phase: "streaming",
      };
    case "text":
      return updateAnswer(column, (turn) => ({
        ...turn,
        content: turn.content + (chunk.text ?? ""),
      }));
    case "done":
      return {
        ...updateAnswer(column, (turn) => ({
          ...turn,
          stats: {
            ...turn.stats,
            completionTokens: chunk.completion_tokens,
            seconds: chunk.seconds,
            finish: chunk.finish_reason,
          },
        })),
        phase: "idle",
      };
    case "error":
      return {
        ...updateAnswer(column, (turn) => ({
          ...turn,
          error: chunk.message ?? "Generation failed",
        })),
        phase: "idle",
      };
  }
}

function updateAnswer(column: Column, update: (turn: Turn) => Turn): Column {
  const last = column.turns.at(-1);
  if (last?.role !== "assistant") return column;
  return { ...column, turns: [...column.turns.slice(0, -1), update(last)] };
}

export function history(column: Column): ChatMessage[] {
  const messages: ChatMessage[] = [];
  const turns =
    column.turns.at(-1)?.role === "assistant" ? column.turns.slice(0, -1) : column.turns;
  for (let index = 0; index < turns.length; index += 1) {
    const turn = turns[index] as Turn;
    const answer = turns[index + 1];
    if (turn.role === "user" && answer && (answer.error || !answer.content)) {
      index += 1;
      continue;
    }
    messages.push({ role: turn.role, content: turn.content });
  }
  return messages;
}

export function requestFor(column: Column, settings: Settings): GenerationRequest {
  return {
    checkpoint: column.checkpoint,
    messages: history(column),
    settings: {
      ...settings,
      system_prompt: settings.system_prompt.trim() || null,
    },
  };
}

export function tokensPerSecond(stats: Stats | undefined): number | null {
  if (!stats?.completionTokens || !stats.seconds) return null;
  return stats.completionTokens / stats.seconds;
}
