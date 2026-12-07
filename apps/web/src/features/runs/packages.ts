import type { RunEvent } from "@/lib/api/types";

const LABELS: Record<string, string> = {
  evaluation: "Evaluation answers",
  gguf: "GGUF",
  ollama: "Ollama Modelfile",
  vllm: "vLLM script",
  hub: "Hugging Face Hub",
};

export interface RunPackage {
  kind: string;
  label: string;
  path: string;
  bytes: number | null;
  link: boolean;
}

export function runPackages(events: readonly RunEvent[]): RunPackage[] {
  return events.flatMap((event) => {
    if (event.type !== "artifact.created") return [];
    const data = event.data as { kind?: string; path?: string; bytes?: number } | undefined;
    const kind = data?.kind;
    if (!kind || !(kind in LABELS) || !data?.path) return [];
    return [
      {
        kind,
        label: LABELS[kind] as string,
        path: data.path,
        bytes: typeof data.bytes === "number" ? data.bytes : null,
        link: kind === "hub" && data.path.startsWith("https://"),
      },
    ];
  });
}
