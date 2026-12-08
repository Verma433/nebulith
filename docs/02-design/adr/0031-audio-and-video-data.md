# ADR-0031: Audio and video data

- **Status:** Accepted
- **Date:** 2026-12-08
- **Refines:** [ADR-0026](0026-vision-language-models.md), [ADR-0022](0022-seq2seq-scratch-models-tokenizers-and-streaming.md)

## Context

MOD-12 and MOD-13 ask for models that learn from audio and video. Three families cover what teams fine-tune today:

| Family | Examples | Loads through | Data |
| --- | --- | --- | --- |
| Speech recognition | Whisper, Moonshine, Granite Speech | `AutoModelForSpeechSeq2Seq` | A recording and its transcript |
| Multimodal chat | Qwen2-Audio, Qwen2.5-Omni, Voxtral, Phi-4-multimodal | `AutoModelForMultimodalLM` | Chats with audio, images or video |
| Video chat | Qwen2.5-VL, SmolVLM2, LLaVA-OneVision | `AutoModelForImageTextToText` | Chats with video |

Prototypes with Transformers 5.26 trained a tiny Whisper, Qwen2-Audio and Qwen2-VL on CPU. They showed:

- **Chat templates do the model-specific work.** `processor.apply_chat_template(..., tokenize=True)` expands audio, image and video parts into each model's placeholder tokens and features. It accepts media that is already decoded.
- **TRL does not batch audio or video.** Its vision collator handles images only.
- **Decoding needs native libraries.**
  - `datasets` decodes audio and video through torchcodec, which needs FFmpeg installed separately.
  - `soundfile` and `soxr` decode and resample audio from self-contained wheels; Transformers uses the same pair when torchcodec is missing.
  - PyAV ships FFmpeg in its wheels.
  - Every video processor in Transformers 5 needs torchvision.
- **TRL's SFT trainer calls media models in a way they do not accept.** It asks the model for a fused loss head, which audio and video chat models in Transformers 5 do not support.
- **Some templates write frame timestamps.** SmolVLM2 labels each frame with its time in the video. Without the video's frame rate, the processor assumes 24 frames per second and writes wrong times.

## Decision

### Two new architectures

| `model.architecture` | Loads | Trains on |
| --- | --- | --- |
| `speech` | `AutoModelForSpeechSeq2Seq` with its processor | The new `transcription` schema |
| `multimodal` | `AutoModelForMultimodalLM` with its processor | `chat` with `images`, `audio` and `videos` |
| `vision` (existing) | `AutoModelForImageTextToText` with its processor | `chat` with `images`, and now `videos` |

- **Processor.** Both new architectures take their processor from the model, or from `tokenizer.path` when that is set, as vision models do.
- **Adapters.** LoRA, DoRA and IA³ attach as for vision models. A speech model's adapter is not tied to a PEFT task type, so the encoder receives audio features rather than token IDs.

### Media are paths in optional columns

- **Columns.** `chat` gains optional `audio` and `videos` columns next to `images`. The new `transcription` schema has a required `audio` column and a required `text` column.
- **Values.** As for images: a path or a list of paths, relative to the dataset's folder. URLs and missing files are refused with a data error naming the dataset, and runs never download media.
- **Hub datasets.** Audio and video features are read undecoded, and their bytes are decoded by Nebulith.
- **Text-only models.** Causal and seq2seq runs drop media columns, so one dataset can train both kinds of model.
- **Wrong kind of media.** A column the model cannot take, such as `audio` for a vision model, stops the run with a data error that names the architecture to use.

### Nebulith decodes and batches the media

- **Decoding.**
  - Audio is decoded with `soundfile`, mixed to mono and resampled with `soxr` to the rate of the model's feature extractor.
  - Video is decoded with PyAV, and `data.media.video_frames` frames are taken at even intervals.
  - The processor's own frame sampling is turned off, so every model sees the frames the spec asks for.
  - Each video carries its frame rate, length and the indices of the chosen frames to the processor, so templates that write timestamps write true ones.
- **Chats.** A media collator builds each conversation and lets the processor's chat template render, tokenize and extract features in one call.
  - **Placement.** Media fill the `audio`, `image` and `video` parts of a message in order. When the content is plain text, they are placed in the first user turn, as TRL does for images.
  - **Labels.** Padding and the media placeholder tokens are excluded from the loss. With `completion_only_loss`, the tokens of the prompt (the chat without its last assistant turn) are excluded as well.
  - **Length.** A sample longer than `max_seq_length` loses tokens from its end. If cutting would remove media tokens, the run fails with a data error that asks for a larger limit, because a model cannot match half a recording.
- **Vision models too.** The collator replaces TRL's image collator for `vision`, so images and videos are batched the same way.
- **Trainer.** Chats with media train with the Transformers trainer, which receives the collator and keeps the media columns. TRL's SFT trainer still trains text models.
- **Speech.** A speech collator turns recordings into the feature extractor's inputs and transcripts into labels. It trains with the Transformers sequence-to-sequence trainer.
  - **Language and task.** `data.transcription.language` and `data.transcription.task` (`transcribe` or `translate`) set the prefix tokens of multilingual models such as Whisper, and are saved in the generation settings of the exported model.

### New settings

```yaml
data:
  media:
    video_frames: 8          # frames sampled from each video
  transcription:
    language: hindi          # optional; speech models only
    task: transcribe
```

Both blocks are optional, with defaults that keep 1.0 specs unchanged ([ADR-0030](0030-stability-promises-for-1x.md)).

### Dependencies

`soundfile`, `soxr`, `av`, `torchvision` and `num2words` join the `engine` extra.

- **torchvision** comes from the same PyTorch index as torch. The engine installer installs the two in one step, so their builds match.
- **num2words** is needed by the SmolVLM processors, the smallest video chat models.
- **No system packages.** All of them install from wheels that bundle their native libraries, so targets need no FFmpeg.

### Scope of this release

- **Supported.** Rules allow `sft` from pretrained weights, with or without `completion_only_loss` for chats, with adapters or full fine-tuning.
- **Refused by rules**, as for vision models:
  - models built from a configuration, and tokenizer training;
  - packing;
  - evaluation sets and benchmarks: they score text generation, so speech and multimodal runs report validation loss;
  - GGUF, Ollama and vLLM exports;
  - the `transcription` schema with any model but `speech`, and `completion_only_loss` on transcripts, which have no prompt.
- **Exports.** Adapter, merged and Hub exports save the processor. The model card shows how to load the model with its Auto class and processor.
- **Inspection.** It recognizes audio encoders (`audio_config`) and speech recognizers (sequence-to-sequence models with mel-spectrogram inputs), and suggests the architecture.
- **Playground.** It chats with multimodal models in text and does not load speech models. Attaching media in the playground is left for a later iteration.

## Consequences

- Teams can fine-tune speech recognizers on their own recordings and adapt audio and video chat models, from the same form, queue and targets as text models.
- **Engine size.** The engine environment grows by about 60 MB, mostly PyAV and its FFmpeg build.
- **Memory.** Estimates do not count audio and vision encoders, and a video adds frames × patches tokens. The documentation advises few frames and a generous `max_seq_length`.
- **Throughput.** Media are decoded in the collator on every step, in the training process. For long videos, decoding can take a noticeable share of each step.
- **Tests.**
  - CPU integration tests build a tiny Whisper, a tiny Qwen2-Audio and a tiny Qwen2-VL. They fine-tune them with LoRA on generated recordings and clips, then export the adapter and merged weights with the processor.
  - The tiny LLaVA test keeps covering images, now through the media collator.
  - Unit tests cover decoding, frame sampling, media placement, label masking, truncation, column checks and the rules.
