# ADR-0026: Vision-language models

- **Status:** Accepted
- **Date:** 2026-12-07
- **Refines:** [ADR-0004](0004-wrap-existing-training-engines.md), [ADR-0022](0022-seq2seq-scratch-models-tokenizers-and-streaming.md)

## Context

MOD-6 asks for vision-language models. These image-text-to-text models pair a vision encoder with a language model, for example Qwen2.5-VL, Gemma 3, SmolVLM, Idefics and LLaVA.

Fine-tuning them differs from text models in three places:

- **Loading.** They load through `AutoModelForImageTextToText`.
- **Processing.** A processor turns images and text into model inputs; a tokenizer alone is not enough.
- **Data.** Each sample carries images.

TRL's `SFTTrainer` handles all three when it is given a processor and an `images` column. A prototype with TRL 1.19 confirmed it on CPU.

## Decision

### `model.architecture: vision`

- **Loading.** A third architecture value loads the model with `AutoModelForImageTextToText`, and its processor with `AutoProcessor`. The processor comes from the model folder or repository, or from `tokenizer.path` when that is set.
- **Tokenizer settings.** `chat_template`, `pad_token` and `truncation_side` apply to the processor's tokenizer.
- **Padding.** It is set on the text configuration, so composite configurations such as LLaVA's work.
- **Adapters.** LoRA, DoRA and IA³ attach as for causal models. `all-linear` also adapts the vision tower and projector.

### Images are paths in an optional `images` column

- **Schema.** `chat` gains an optional `images` field, mapped like the others.
- **Values.** A row's `images` is a list of paths, or one path. Relative paths are resolved against the dataset's folder, so a dataset and its images move together.
- **Loading.** The column is cast to images, which are decoded when a batch needs them, also when streaming. Hub datasets whose column is already an image feature are used as they are.
- **No downloads.** URLs and missing files are refused with a data error naming the dataset. A run never fetches images from the network, matching how other data paths stay on the target.
- **Text-only runs.** Causal and seq2seq runs drop an `images` column, so a dataset with images can also train a text model.
- **Placement.** Content may be text or a list of parts with image placeholders. TRL places the images in the first user turn when the content is text.

### Scope of this release

- **Supported.** Rules allow `sft` on `chat` data from pretrained weights, with or without `completion_only_loss`.
- **Refused by rules.**
  - Models built from a configuration, and tokenizer training: a new vision model needs a trained processor, and that is out of scope.
  - Packing.
  - Evaluation sets and benchmarks: both score text-only generation.
  - GGUF, Ollama and vLLM exports. Their vision support is specific to each model family.
- **Exports.** Adapter, merged and Hub exports save the processor next to the weights. The model card shows how to load them with `AutoModelForImageTextToText` and `AutoProcessor`.
- **Inspection.** It recognizes a configuration with a `vision_config`, and suggests the vision architecture.
- **Playground.** It loads vision models and chats with them in text. Sending images from the playground is left for later.

## Consequences

- Teams can adapt open vision-language models to their own image and document data from the same form, queue and targets as text models.
- **Estimates.** The memory estimate reads the language model's sizes from `text_config`. The vision encoder is not counted, typically under a billion parameters, so estimates for vision runs are a little low.
- **Image tokens.** They count towards `max_seq_length`, and truncating them fails the step. The documentation says to keep the limit generous.
- **Tests.**
  - A CPU integration test builds a tiny LLaVA (a CLIP vision tower and a Llama text model) with its processor. It fine-tunes it with LoRA on the example `tiny-vision.jsonl`, with and without completion-only loss. It then exports the adapter and merged weights with the processor.
  - Unit tests cover image path resolution, refusal of URLs and missing files, dropping images for text models, the spec rules and the inspection hint.
