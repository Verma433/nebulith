import { describe, expect, it } from "vitest";
import { startUrl } from "./sign-in-page";

describe("startUrl", () => {
  it("starts single sign-on and returns to the current page", () => {
    expect(startUrl("corp", "/runs/abc?tab=logs")).toBe(
      "/api/v1/auth/sso/corp/start?next=%2Fruns%2Fabc%3Ftab%3Dlogs",
    );
  });
});
