import { describe, expect, it } from "vitest";
import type { Spec } from "@/lib/api/types";
import { datasetRequest, mappedColumn, modelOf, modelRequest } from "./request";

const SPEC: Spec = {
  model: { source: "hf", id: "org/model" },
  tokenizer: { chat_template: "{{ x }}" },
  data: {
    schema: "chat",
    train: [{ path: "/data/train.jsonl", format: "jsonl", columns: { messages: "dialog" } }],
    preprocessing: { max_seq_length: 512 },
  },
};

describe("inspection requests", () => {
  it("builds a dataset request from the draft", () => {
    expect(datasetRequest(SPEC, ["data", "train", 0], 1000)).toEqual({
      source: { path: "/data/train.jsonl", format: "jsonl", columns: { messages: "dialog" } },
      schema: "chat",
      model: { source: "hf", id: "org/model" },
      tokenizer: { chat_template: "{{ x }}" },
      preprocessing: { max_seq_length: 512 },
      sample_rows: 1000,
      preview_rows: 25,
    });
  });

  it("needs a path and leaves out incomplete models", () => {
    const empty = { ...SPEC, data: { train: [{ path: " ", format: "jsonl" }] } };
    const noModel = { ...SPEC, model: { source: "hf", id: "" } };

    expect(datasetRequest(empty, ["data", "train", 0], 10)).toBeNull();
    expect(datasetRequest(noModel, ["data", "train", 0], 10)).not.toHaveProperty("model");
    expect(modelRequest(noModel)).toBeNull();
  });

  it("recognizes complete models of every source", () => {
    expect(modelOf({ model: { source: "local", path: "/m" } })).not.toBeNull();
    expect(
      modelOf({ model: { source: "config", config: { model_type: "llama" } } }),
    ).not.toBeNull();
    expect(modelOf({ model: { source: "local" } })).toBeNull();
  });

  it("resolves the column a field reads", () => {
    expect(mappedColumn({ messages: "dialog" }, "messages", ["dialog"])).toBe("dialog");
    expect(mappedColumn({}, "text", ["text", "id"])).toBe("text");
    expect(mappedColumn({}, "prompt", ["question"])).toBe("");
  });
});
