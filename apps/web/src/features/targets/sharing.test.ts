import { describe, expect, it } from "vitest";
import { parseRoots } from "./sharing-dialog";

describe("parseRoots", () => {
  it("keeps absolute folders and drops blank lines", () => {
    expect(parseRoots("/data/shared\n\n  ~/datasets  \nD:\\corpora\n\\\\nas\\share")).toEqual([
      "/data/shared",
      "~/datasets",
      "D:\\corpora",
      "\\\\nas\\share",
    ]);
  });

  it("treats empty text as no limit", () => {
    expect(parseRoots("  \n")).toEqual([]);
  });

  it("rejects relative folders", () => {
    expect(parseRoots("/data\nrelative/path")).toBeNull();
    expect(parseRoots("D:corpora")).toBeNull();
  });
});
