import type { Issue } from "./types";

export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly detail: unknown,
  ) {
    super(describe(status, detail));
    this.name = "ApiError";
  }

  get issues(): Issue[] {
    return Array.isArray(this.detail) && this.detail.every(isIssue) ? this.detail : [];
  }

  get unauthorized(): boolean {
    return this.status === 401;
  }
}

export class NetworkError extends Error {
  constructor(cause: unknown) {
    super("Cannot reach the Nebulith server. Check that it is running and the address is right.");
    this.name = "NetworkError";
    this.cause = cause;
  }
}

function isIssue(value: unknown): value is Issue {
  return typeof value === "object" && value !== null && "path" in value && "message" in value;
}

function describe(status: number, detail: unknown): string {
  if (status === 401) return "The access token was rejected.";
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail) && detail.every(isIssue)) {
    return detail.map((issue) => `${issue.path || "spec"}: ${issue.message}`).join("; ");
  }
  if (status === 503) return "The compute target is not reachable right now.";
  return `The server answered with status ${status}.`;
}

export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}
