import type { Spec } from "@/lib/api/types";

export interface Template {
  id: string;
  name: string;
  description: string;
  spec: Spec;
}

const HEADER = { apiVersion: "nebulith/v1", kind: "TrainingJob" } as const;

export const TEMPLATES: Template[] = [
  {
    id: "lora-sft",
    name: "LoRA fine-tune",
    description: "Supervised fine-tuning of a Hub model on chat data with a LoRA adapter.",
    spec: {
      ...HEADER,
      metadata: { name: "lora-sft" },
      model: { source: "hf", id: "Qwen/Qwen3-0.6B" },
      data: { schema: "chat", train: [{ path: "", format: "jsonl" }] },
      training: { objective: { type: "sft" }, adapter: { type: "lora" } },
    },
  },
  {
    id: "qlora-small-gpu",
    name: "QLoRA on a small GPU",
    description: "4-bit quantized base weights with LoRA, sized for 8 GB of VRAM.",
    spec: {
      ...HEADER,
      metadata: { name: "qlora-sft" },
      model: {
        source: "hf",
        id: "Qwen/Qwen3-1.7B",
        quantization: { method: "bitsandbytes", bits: 4 },
      },
      data: {
        schema: "chat",
        train: [{ path: "", format: "jsonl" }],
        preprocessing: { max_seq_length: 1024 },
      },
      training: {
        objective: { type: "sft" },
        adapter: { type: "lora", r: 16, alpha: 32 },
        hyperparameters: { per_device_batch_size: 2, gradient_accumulation_steps: 8 },
      },
    },
  },
  {
    id: "cpu-smoke",
    name: "CPU smoke test",
    description: "Pretrain a tiny random model for a few steps to check the setup end to end.",
    spec: {
      ...HEADER,
      metadata: { name: "cpu-smoke-test" },
      model: {
        source: "config",
        dtype: "float32",
        config: {
          model_type: "llama",
          hidden_size: 64,
          intermediate_size: 172,
          num_hidden_layers: 2,
          num_attention_heads: 4,
          num_key_value_heads: 2,
          vocab_size: 50257,
          max_position_embeddings: 256,
          tie_word_embeddings: true,
        },
      },
      tokenizer: { path: "openai-community/gpt2" },
      data: {
        schema: "text",
        train: [{ path: "", format: "jsonl" }],
        preprocessing: { max_seq_length: 128 },
      },
      training: {
        objective: { type: "pretrain" },
        adapter: { type: "none" },
        hyperparameters: { max_steps: 20, learning_rate: 0.001, optimizer: "adamw_torch" },
        precision: "fp32",
        memory: { gradient_checkpointing: false },
      },
      resources: { gpus_per_node: 0 },
      tracking: { log_every: 1 },
    },
  },
];

export const STARTER = TEMPLATES[0] as Template;
