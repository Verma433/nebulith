import createClient, { type Client } from "openapi-fetch";
import { ApiError, NetworkError } from "./errors";
import type { paths } from "./schema";

export type ApiClient = Client<paths>;

export interface Connection {
  baseUrl: string;
  token: string;
}

export function createApiClient(connection: Connection): ApiClient {
  const client = createClient<paths>({
    baseUrl: connection.baseUrl,
    fetch: async (request) => {
      try {
        return await globalThis.fetch(request);
      } catch (cause) {
        throw new NetworkError(cause);
      }
    },
  });
  client.use({
    onRequest({ request }) {
      request.headers.set("Authorization", `Bearer ${connection.token}`);
      return request;
    },
  });
  return client;
}

interface FetchResult<T> {
  data?: T;
  error?: unknown;
  response: Response;
}

export async function unwrap<T>(pending: Promise<FetchResult<T>>): Promise<T> {
  const { data, error, response } = await pending;
  if (!response.ok) {
    const detail =
      error && typeof error === "object" && "detail" in error ? error.detail : (error ?? null);
    throw new ApiError(response.status, detail);
  }
  return data as T;
}

export function streamUrl(connection: Connection, path: string): string {
  const base = connection.baseUrl || window.location.origin;
  return `${base.replace(/^http/, "ws")}${path}`;
}
