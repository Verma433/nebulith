# ADR-0010: Datasets and models are inspected on the agent, in a worker process

- **Status:** Accepted
- **Date:** 2026-12-06
- **Refines:** [ADR-0005](0005-agent-and-event-log.md), [ADR-0008](0008-agent-transport-and-protocol.md)

## Context

SRS DAT-4, DAT-5 and DAT-6 require a column-mapping UI, a validation report with token-length statistics, and a preview of samples "exactly as the model will see them". MOD-3, MOD-8 and MOD-11 require model metadata, a confirmation before running repository code, and a clear refusal of formats that cannot be trained (GGUF, GPTQ and AWQ builds).

Three things make this harder than it looks:

- Dataset paths, model directories and the Hugging Face cache live on the **compute target**, not on the machine running the control plane. The control plane may not import the engine or read target files ([ADR-0008](0008-agent-transport-and-protocol.md)).
- A preview is only trustworthy if it is produced by the **same code** that prepares data for training: column mapping, ShareGPT conversion, the instruction template, the completion-only split, the tokenizer's chat template and the EOS rule.
- Loading a tokenizer can execute repository code (`trust_remote_code`), and tokenizing thousands of records holds the GIL. The agent process supervises running jobs and must stay responsive.

## Decision

- **Shared preparation code.** Row-level conversions and tokenizer loading move from `engine.data` and `engine.models` into a new lightweight package, `nebulith.data` (no heavy imports at module level). The engine and the inspector both call it, so the preview and training cannot drift.
- **Inspection on the agent.** A new package, `nebulith.inspection`, reads a bounded sample of a source (JSONL, JSON, CSV/TSV, text, Parquet, Arrow, Hub streaming), profiles columns, detects the schema and suggests a column mapping, validates records, renders samples with the tokenizer's chat template, and counts tokens. Model inspection reads `config.json`, safetensors headers (exact parameter counts) or Hub metadata, without downloading weights. The agent exposes `GET /v1/files`, `POST /v1/datasets/inspect` and `POST /v1/models/inspect`; the control plane forwards them per target.
- **Isolated worker.** Dataset inspection runs in one spawned worker process per agent (`inspection.Inspector`), reused between calls to keep imports warm and replaced if it dies. Model inspection reads metadata only and runs in a thread. Directory listing runs in a thread.
- **Bounded work.** Inspection reads at most `sample_rows` records (default 1,000, at most 20,000) and returns at most 100 rendered previews, each clipped to 20,000 characters. Row totals are exact when cheap (complete reads, Parquet metadata) and otherwise estimated from bytes read.
- **Line-level errors.** Local files are read by Nebulith's own streaming readers rather than `datasets.load_dataset`, so invalid JSON, invalid UTF-8 and ragged CSV rows are reported with file and line, which the training loader cannot do.
- **Code consent in the UI.** Setting `model.trust_remote_code` or `model.hub_kernels` from the form opens a confirmation that names the model and explains the risk (MOD-8). The setting stays in the spec, where validation also warns about it.

## Consequences

- The `inspection` layer sits between `agent` and `hardware`; `data` sits beside `protocol`. `server` may import neither (enforced by import-linter).
- Inspection is as faithful as the shared code: features the engine handles inside TRL (packing, DPO tokenization details) are shown as their inputs, not as packed batches.
- The first dataset inspection on an agent pays for importing `transformers` and loading the tokenizer (a few seconds); later ones reuse the worker.
- **File access.** `GET /v1/files` lists any directory the agent's OS user can read, and dataset inspection returns record contents. This is the same reach the training runner already has, and only holders of the session token can call it. Server mode (v0.3) must restrict browsing and inspection to configured roots per user before it is offered to multiple users.
