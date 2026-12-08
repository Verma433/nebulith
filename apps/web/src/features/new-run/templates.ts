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
    id: "vision-lora",
    name: "Vision-language LoRA",
    description: "Fine-tune an image-text-to-text model on chats with an images column.",
    spec: {
      ...HEADER,
      metadata: { name: "vision-lora" },
      model: { source: "hf", id: "HuggingFaceTB/SmolVLM-256M-Instruct", architecture: "vision" },
      data: {
        schema: "chat",
        train: [{ path: "", format: "jsonl" }],
        preprocessing: { max_seq_length: 4096 },
      },
      training: {
        objective: { type: "sft" },
        adapter: { type: "lora" },
        hyperparameters: { per_device_batch_size: 2 },
      },
    },
  },
  {
    id: "video-lora",
    name: "Video chat LoRA",
    description: "Fine-tune a vision model on chats with a videos column, sampled to 8 frames.",
    spec: {
      ...HEADER,
      metadata: { name: "video-lora" },
      model: {
        source: "hf",
        id: "HuggingFaceTB/SmolVLM2-256M-Video-Instruct",
        architecture: "vision",
      },
      data: {
        schema: "chat",
        train: [{ path: "", format: "jsonl" }],
        media: { video_frames: 8 },
        preprocessing: { max_seq_length: 8192 },
      },
      training: {
        objective: { type: "sft" },
        adapter: { type: "lora" },
        hyperparameters: { per_device_batch_size: 1 },
      },
    },
  },
  {
    id: "audio-chat-qlora",
    name: "Audio chat QLoRA",
    description: "Fine-tune a chat model that hears audio on chats with an audio column.",
    spec: {
      ...HEADER,
      metadata: { name: "audio-chat-qlora" },
      model: {
        source: "hf",
        id: "Qwen/Qwen2-Audio-7B-Instruct",
        architecture: "multimodal",
        quantization: { method: "bitsandbytes", bits: 4 },
      },
      data: {
        schema: "chat",
        train: [{ path: "", format: "jsonl" }],
        preprocessing: { max_seq_length: 2048, completion_only_loss: true },
      },
      training: {
        objective: { type: "sft" },
        adapter: { type: "lora" },
        hyperparameters: { per_device_batch_size: 1, gradient_accumulation_steps: 8 },
      },
    },
  },
  {
    id: "speech-lora",
    name: "Speech recognition LoRA",
    description: "Teach a Whisper model your recordings, from audio files and their transcripts.",
    spec: {
      ...HEADER,
      metadata: { name: "speech-lora" },
      model: { source: "hf", id: "openai/whisper-small", architecture: "speech" },
      data: {
        schema: "transcription",
        train: [{ path: "", format: "jsonl" }],
        preprocessing: { max_seq_length: 448 },
      },
      training: {
        objective: { type: "sft" },
        adapter: { type: "lora", target_modules: ["q_proj", "v_proj"] },
        hyperparameters: { per_device_batch_size: 8 },
      },
    },
  },
  {
    id: "grpo-lora",
    name: "GRPO with rewards",
    description: "Online RL from prompts: sample completions and learn from reward functions.",
    spec: {
      ...HEADER,
      metadata: { name: "grpo-lora" },
      model: { source: "hf", id: "Qwen/Qwen2.5-0.5B-Instruct" },
      data: {
        schema: "prompt",
        train: [{ path: "", format: "jsonl" }],
        preprocessing: { max_seq_length: 512 },
      },
      training: {
        objective: {
          type: "grpo",
          num_generations: 4,
          rewards: [
            { type: "match", column: "answer" },
            { type: "length", target: 64, weight: 0.1 },
          ],
        },
        adapter: { type: "lora" },
        hyperparameters: { per_device_batch_size: 4, learning_rate: 0.00001 },
      },
    },
  },
  {
    id: "reward-model",
    name: "Reward model",
    description: "Train a model that scores responses from chosen and rejected pairs.",
    spec: {
      ...HEADER,
      metadata: { name: "reward-model" },
      model: { source: "hf", id: "Qwen/Qwen2.5-0.5B-Instruct" },
      data: { schema: "preference", train: [{ path: "", format: "jsonl" }] },
      training: {
        objective: { type: "reward" },
        adapter: { type: "lora" },
        hyperparameters: { per_device_batch_size: 4 },
      },
      output: { exports: [{ type: "merged" }] },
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
