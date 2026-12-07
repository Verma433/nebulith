import { authHeaders, type Connection } from "@/lib/api/client";
import { ApiError, NetworkError } from "@/lib/api/errors";
import type { GenerationChunk, GenerationRequest } from "@/lib/api/types";

export async function* readChunks(
  body: ReadableStream<Uint8Array>,
): AsyncGenerator<GenerationChunk> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let pending = "";
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      pending += decoder.decode(value, { stream: true });
      const lines = pending.split("\n");
      pending = lines.pop() ?? "";
      for (const line of lines) {
        if (line.trim()) yield JSON.parse(line) as GenerationChunk;
      }
    }
    if (pending.trim()) yield JSON.parse(pending) as GenerationChunk;
  } finally {
    reader.releaseLock();
  }
}

export async function* generate(
  connection: Connection,
  runId: string,
  request: GenerationRequest,
  signal: AbortSignal,
): AsyncGenerator<GenerationChunk> {
  let response: Response;
  try {
    response = await fetch(`${connection.baseUrl}/api/v1/runs/${runId}/generate`, {
      method: "POST",
      headers: { ...authHeaders(connection, "POST"), "Content-Type": "application/json" },
      body: JSON.stringify(request),
      signal,
    });
  } catch (cause) {
    if (signal.aborted) return;
    throw new NetworkError(cause);
  }
  if (!response.ok || !response.body) {
    const detail = await response.json().then(
      (payload: { detail?: unknown }) => payload.detail ?? null,
      () => null,
    );
    throw new ApiError(response.status, detail);
  }
  try {
    yield* readChunks(response.body);
  } catch (cause) {
    if (!signal.aborted) throw cause;
  }
}
