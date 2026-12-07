# ADR-0023: Benchmarks, sweeps and an OpenAI-compatible model server

- **Status:** Accepted
- **Date:** 2026-12-07
- **Refines:** [ADR-0006](0006-declarative-job-spec.md), [ADR-0017](0017-evaluation-sets-and-model-packaging.md)

## Context

v0.3 adds three ways to compare and use trained models:

- **EVL-3:** standard benchmarks such as HellaSwag, ARC and MMLU, also on machines without internet access.
- **CFG-14:** hyperparameter sweeps that start many runs from one spec.
- **EXP-7:** a local endpoint that existing OpenAI clients can call.

v0.2 evaluates a trained model on the user's own evaluation sets ([ADR-0017](0017-evaluation-sets-and-model-packaging.md)). It compares runs side by side and has a playground that answers through the agent.

## Decision

### `evaluation.benchmarks` runs lm-evaluation-harness after training

- **Settings.**
  - `tasks`: harness task or group names.
  - `num_fewshot`, `batch_size` and `apply_chat_template`.
  - `limit`: a count of examples per task, or a fraction below 1.
  - `include_path`: a folder of custom task YAML files.
  - `offline`: turns off Hugging Face downloads.
- **When it runs.** After evaluation sets, on the primary process, against the trained model in memory. The harness wraps the model with `HFLM`, using the `causal` or `seq2seq` backend. The training seed seeds every random source of the harness.
- **Offline.** Turning off downloads means setting the Hub and `datasets` offline flags, both in the environment and in the already imported modules. Task data must then come from the local cache or from `include_path` tasks that read local files. This is how air-gapped targets run benchmarks.
- **Results.**
  - The harness results are written to `artifacts/benchmarks/results.json`.
  - Each numeric metric becomes a run metric named `bench_<task>_<metric>`, without standard errors. Run comparison and charts therefore show benchmark scores like any other metric.
- **Dependency.** The harness is the optional extra `nebulith[benchmarks]`. A run that asks for benchmarks without it fails before the model loads, naming the extra.
- **Not supported.** Sharded (FSDP or DeepSpeed) runs skip benchmarks with a diagnosis, as they skip evaluation sets.

### Sweeps expand into ordinary runs

- **Plan.** A sweep plan names dotted spec fields and the values they take:
  - `grid` tries every combination of listed values.
  - `random` samples a fixed number of trials from listed values or from `min`/`max` ranges, linear or logarithmic, optionally rounded to whole numbers. Sampling is seeded.
  - A plan has at most 1,000 trials, and cannot change `apiVersion`, `kind` or `metadata`.
- **Expansion.** The plan expands into one complete job spec per trial:
  - Trials are named `<name>-01`, `<name>-02`, and so on.
  - Each trial is tagged `sweep` and `sweep:<name>`.
  - Each spec is validated with every rule. If one trial is invalid, the whole sweep is refused with the trial's values and errors.
- **API.** `POST /sweeps/preview` lists the trials. `POST /sweeps` checks the caller may submit every trial, queues them as ordinary runs at the given priority, and audits `sweep.submitted`.
- **Interface.** The New run page has a Sweep card next to Start. After starting, it opens run comparison on the trials.
- **Command line.** `nebulith sweep expand sweep.yaml -o specs/` writes the trial specs from a `kind: Sweep` file that points at a base spec, for scripts and schedulers.
- **Scheduling.** The queue, priorities and concurrency limits schedule the trials like any runs. There is no early stopping between trials.

### `nebulith serve-model` serves a model on an OpenAI-compatible API

- **Input.** An exported model folder, or a LoRA adapter folder that is merged into its base model when loaded. Encoder-decoder models load with their own class.
- **Endpoints.**
  - `GET /v1/models`.
  - `POST /v1/chat/completions`, which renders messages with the tokenizer's chat template.
  - `POST /v1/completions`.
- **Requests.** They accept `max_tokens` or `max_completion_tokens`, `temperature` (0 is greedy), `top_p`, `stop`, `seed` and `stream`.
  - Streaming sends server-sent events ending with `data: [DONE]`.
  - Responses report token usage and `finish_reason`.
  - Requests for several choices (`n` above 1) are refused. Unknown fields are ignored, so clients that send extra options still work.
- **Concurrency.** One generation runs at a time. Requests wait their turn.
- **Security.**
  - The server binds to loopback by default.
  - Any other address requires `--api-key` or `NEBULITH_MODEL_API_KEY`. The key is then checked as a bearer token on every route, in constant time.
- **Placement.** The server lives in the playground layer. It runs on the machine that has the model and does not need the control plane.

## Consequences

- Benchmark scores join run comparison without a separate view.
- Sweeps need no new storage. A sweep is its tag, so the Runs page filters it and comparison shows its trials.
- Any OpenAI client library, or a tool that takes a custom base URL, can use a trained model locally.
- **Tests.**
  - Unit tests cover the plan validation, grid and random expansion, invalid trials, the API with permissions, and the score extraction.
  - A CPU integration test runs an offline custom harness task on a tiny model.
  - The model server is tested against a tiny model for the routes, streaming, stop sequences, adapters and API keys.

## Alternatives considered

- **Bayesian or early-stopping sweeps** (Optuna, ASHA). These need a controller that watches metrics across runs. Grid and random search cover CFG-14 and keep each trial an ordinary, reproducible run.
- **Serving through vLLM or llama.cpp.** Nebulith already exports to both for production. The built-in server needs nothing beyond the engine extra and serves adapters and seq2seq models as trained.
- **Benchmarks as a separate run type.** Running in the training process reuses the loaded model, and the scores appear on the run that produced them.
