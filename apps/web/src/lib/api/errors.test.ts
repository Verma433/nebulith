import { describe, expect, it } from "vitest";
import { ApiError } from "./errors";

describe("ApiError", () => {
  it("exposes spec issues and joins them into the message", () => {
    const error = new ApiError(422, [
      { path: "model.id", message: "required", code: "missing", severity: "error" },
    ]);
    expect(error.issues).toHaveLength(1);
    expect(error.message).toBe("model.id: required");
  });

  it("explains common statuses", () => {
    expect(new ApiError(401, null).unauthorized).toBe(true);
    expect(new ApiError(503, null).message).toContain("not reachable");
    expect(new ApiError(404, "unknown run x").message).toBe("unknown run x");
  });
});
