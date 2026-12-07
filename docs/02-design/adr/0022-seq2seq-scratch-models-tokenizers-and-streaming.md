# ADR-0022: Seq2seq models, models from scratch, trained tokenizers and streamed data

- **Status:** Accepted
- **Date:** 2026-12-07
- **Refines:** [ADR-0004](0004-wrap-existing-training-engines.md), [ADR-0006](0006-declarative-job-spec.md)

## Context

v0.3 widens what can be trained:

- **MOD-5:** encoder-decoder (seq2seq) models such as T5 and BART.
- **MOD-7, CFG-5:** a model initialized from a configuration and pretrained from scratch.
- **MOD-9:** a custom tokenizer, including one trained by Nebulith.
- **DAT-11:** datasets larger than memory or disk, sharded and remote.

v0.1 already builds a model from `model.source: config` with the `pretrain` objective, and loads a tokenizer from `tokenizer.path`. Every model is loaded as a causal language model, and every dataset is loaded into an Arrow table before training.

## Decision

### `model.architecture` selects the model class

- **Values.** `causal` (default) or `seq2seq`. The engine loads the model with `AutoModelForCausalLM` or `AutoModelForSeq2SeqLM`. The same choice applies to merged exports, the playground and the code in model cards.
- **Training seq2seq.** Seq2seq models train with `sft` on `prompt_completion` or `instruction` data:
  - The prompt is the encoder input and the completion is the decoder labels, each truncated to `max_seq_length`.
  - Training uses the Transformers `Seq2SeqTrainer` with `DataCollatorForSeq2Seq`. It accepts the same arguments as the other objectives, so precision, distribution, checkpointing, evaluation and callbacks are unchanged.
  - LoRA and IA3 use the `SEQ_2_SEQ_LM` task type.
- **What the rules refuse for seq2seq:**
  - other objectives and schemas;
  - packing;
  - GGUF, Ollama and vLLM exports, whose runtimes target decoder-only models.
- **Generation.** Evaluation sets and the playground decode the whole generated sequence of an encoder-decoder model, because it does not repeat the prompt.
- **Inspection.** It reports an encoder-decoder model as an informational finding that names the setting, instead of as "not a causal language model".

### Models from a configuration

- **Overrides.** `model.overrides` replaces values of `model.config`, inline or from a file. Starting from a published architecture and changing its depth or width is one line.
- **Tokenizer alignment.** A new model takes `vocab_size` and the BOS, EOS and padding token IDs from its tokenizer, unless the configuration sets them.

### `tokenizer.train` learns a tokenizer before the model is built

- **Settings.**
  - Algorithms: byte-level BPE (default), Unigram or WordPiece.
  - `vocab_size`, `min_frequency` and `max_samples`.
  - The BOS, EOS, padding and unknown tokens, and extra special tokens. The four named tokens take the first IDs.
- **When it runs.** The runner trains the tokenizer from the training sources with the Hugging Face `tokenizers` library, reading them as a stream.
  - The text of a sample is its string fields and its message contents, whatever the schema.
  - The tokenizer is written to `tokenizer/` in the run's output folder. The run then continues as if `tokenizer.path` named that folder, so exports and provenance include it.
- **Restarts and ranks.** A restart reuses the trained tokenizer. In multi-process runs, rank 0 trains it and the other ranks wait for the finished folder. The folder is staged and renamed, so a half-written tokenizer is never read.
- **Rules.** `tokenizer.train` applies only to `model.source: config`, because a pretrained model's embeddings belong to its own tokenizer. It excludes `tokenizer.path`, and it must fit a `vocab_size` set in the configuration.
- **Command line.** `nebulith data train-tokenizer` trains the same way from files, globs or URLs, for use with `tokenizer.path`.

### `data.streaming` and remote, sharded sources

- **Paths.**
  - A source path may be an `https://` or `hf://` URL, read through the `datasets` file system layer.
  - One `{first..last}` range in a path expands to numbered shards and keeps zero padding, so `train-{00000..00255}.parquet` names 256 files. At most 100,000 shards.
  - Globs work as before for local and `hf://` paths.
- **Streaming.** `data.streaming: true` loads every source as an `IterableDataset`:
  - Column mapping, schema conversion and weighted mixing apply lazily.
  - Shuffling uses a 10,000-sample buffer.
  - TRL and Transformers consume the stream directly.
- **What streaming requires and refuses.** A stream has no length or random access, so the rules:
  - require `max_steps`;
  - refuse `validation.split_ratio` (separate validation sources still work), `deduplicate` and the `documents` format;
  - limit streaming to `pretrain`, `continued_pretrain` and `sft`, the objectives whose trainers accept iterable datasets.
- **Remote files.**
  - They cannot be pinned by `sha256`. An `hf://` URL pins with `@revision`.
  - They are not hashed into provenance, which records the URL.
  - They are not paths on the compute target, so data-root checks and path resolution skip them.
  - Inspection previews them by streaming the first rows.

## Consequences

- One spec format covers decoder-only fine-tuning, seq2seq fine-tuning and pretraining from scratch with a new tokenizer and a streamed corpus.
- **No new dependencies.** `tokenizers` and the `datasets` URL support are already in the engine extra. `s3://` and `gs://` would need `s3fs` or `gcsfs` and are left for later.
- **Seq2seq pretraining** (span corruption from scratch) is not covered. Seq2seq models start from pretrained weights.
- **Streamed runs** have no exact epoch count and no row count in the model card, and resuming restarts the stream from the beginning of each source.
- **Tests.**
  - Unit tests cover the new rules, shard expansion, streamed loading with column mapping, the three tokenizer algorithms and the command.
  - CPU integration tests pretrain a tiny model from a configuration with overrides, a trained tokenizer and streamed shards.
  - Another CPU integration test fine-tunes a tiny local T5 with LoRA through evaluation sets, adapter and merged exports.

## Alternatives considered

- **Detecting seq2seq from the model's configuration.** This needs the configuration before validation, which the control plane does not load. An explicit setting is also visible in the form and in reviews.
- **SentencePiece for tokenizer training.** It is an extra native dependency. The Unigram model of `tokenizers` covers the same algorithm.
- **Downloading remote data to the target first.** That defeats DAT-11 for corpora larger than disk. Non-streamed runs can still read remote files, which `datasets` caches.
