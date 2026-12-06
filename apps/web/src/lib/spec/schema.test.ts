import { describe, expect, it } from "vitest";
import jobSchema from "./job-spec.schema.json";
import {
  classify,
  emptyValue,
  humanize,
  type JsonSchema,
  matches,
  rangeHint,
  resolve,
  variantOf,
} from "./schema";

const root = jobSchema as JsonSchema;
const defs = root.$defs as Record<string, JsonSchema>;

function property(definition: string, key: string): JsonSchema {
  const schema = defs[definition]?.properties?.[key];
  if (!schema) throw new Error(`${definition}.${key} missing`);
  return schema;
}

describe("classify", () => {
  it("resolves references and keeps property annotations", () => {
    const field = classify(property("Hyperparameters", "lr_scheduler"), root);
    expect(field.kind).toBe("enum");
    expect(field.info.default).toBe("cosine");
    expect(field.info.docs).toContain("huggingface.co");
  });

  it("treats anyOf with null as a nullable inner field", () => {
    const field = classify(property("Hyperparameters", "max_steps"), root);
    expect(field).toMatchObject({
      kind: "number",
      integer: true,
      info: { nullable: true, default: null },
    });
  });

  it("recognises discriminated unions with labelled variants and factory defaults", () => {
    const field = classify(property("Training", "objective"), root);
    if (field.kind !== "union") throw new Error("expected union");
    expect(field.discriminator).toBe("type");
    expect(field.variants.map((variant) => variant.value)).toContain("dpo");
    expect(field.variants.find((variant) => variant.value === "dpo")?.label).toBe(
      "Direct Preference Optimization",
    );
    expect(field.info.default).toEqual({ type: "sft" });
  });

  it("classifies the remaining shapes", () => {
    expect(classify(property("Metadata", "tags"), root).kind).toBe("list");
    expect(classify(property("DatasetSource", "columns"), root).kind).toBe("map");
    expect(classify(property("Adapter", "target_modules"), root).kind).toBe("choice");
    expect(classify(property("Memory", "cpu_offload"), root).kind).toBe("boolean");
    expect(classify(root.properties?.apiVersion as JsonSchema, root).kind).toBe("const");
    expect(classify(property("Checkpointing", "keep_best"), root)).toMatchObject({
      kind: "object",
      info: { nullable: true },
    });
  });

  it("rejects unknown references", () => {
    expect(() => resolve({ $ref: "#/$defs/Nope" }, root)).toThrow("unknown schema reference");
  });
});

describe("helpers", () => {
  const objective = classify(property("Training", "objective"), root);

  it("picks the union variant from objects, string shorthand or the default", () => {
    if (objective.kind !== "union") throw new Error("expected union");
    expect(variantOf(objective, { type: "kto" }).value).toBe("kto");
    expect(variantOf(objective, "pretrain").value).toBe("pretrain");
    expect(variantOf(objective, undefined).value).toBe("sft");
  });

  it("matches choice options by value shape", () => {
    expect(matches({ const: "all-linear" }, "all-linear")).toBe(true);
    expect(matches({ type: "array" }, ["q_proj"])).toBe(true);
    expect(matches({ type: "object" }, [])).toBe(false);
  });

  it("builds empty values for new list items", () => {
    expect(emptyValue(property("Output", "exports").items as JsonSchema, root)).toEqual({
      type: "adapter",
    });
    expect(emptyValue(property("DataConfig", "train").items as JsonSchema, root)).toEqual({});
  });

  it("describes ranges and labels", () => {
    expect(rangeHint({ minimum: 0, exclusiveMaximum: 1 })).toBe("≥ 0, < 1");
    expect(rangeHint({})).toBeNull();
    expect(humanize("gpus_per_node")).toBe("GPUs per node");
    expect(humanize("learning_rate")).toBe("Learning rate");
  });
});
