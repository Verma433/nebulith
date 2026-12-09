# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [1.1.1] - 2026-12-09

Fixes from a code review and test pass of 1.1.0.

### Fixed

- Chat data where only some rows have audio or videos loads instead of failing, and media may be given as `{"path": ...}`. Hub datasets with lists of audio or video load undecoded.
- A media column the model's processor cannot take, such as videos for an audio-only model, stops the run before training instead of being dropped silently.
- Transcription rows with a list of recordings, recordings longer than the model hears (30 s for Whisper), and message parts that name their own file are reported as data errors instead of failing mid-run or training on mismatched audio. Dataset inspection flags transcription rows with a list of recordings.
- Speech transcripts are cut at the model's decoder length (448 tokens for Whisper), which the default `max_seq_length` exceeded.
- Short videos repeat their frames evenly instead of repeating the last frame.
- Deduplication compares images, audio and video by file instead of by decoded object, so duplicate media rows are removed.
- Memory estimates for Whisper and BART-family models no longer count a gated MLP.
- The container image label, the README and the user guides name the current version; 1.1.0 left them at 1.0.0.

## [1.1.0] - 2026-12-08

Audio and video data, built in iterations 26 and 27 of [v1.1-plan.md](docs/01-requirements/v1.1-plan.md).

### Added

- Audio and video (MOD-12, MOD-13; [ADR-0031](docs/02-design/adr/0031-audio-and-video-data.md)).
  - `model.architecture: speech` fine-tunes speech recognizers such as Whisper on the new `transcription` schema: an `audio` recording and its `text`. `data.transcription.language` and `task` (`transcribe` or `translate`) set the prefix of multilingual models and are saved with exports.
  - `model.architecture: multimodal` fine-tunes chat models that take audio, such as Qwen2-Audio and Qwen2.5-Omni.
  - Chat data takes optional `audio` and `videos` columns of paths, like `images`. `vision` models now take videos too. `data.media.video_frames` (default 8) sets how many frames are sampled from each video, with their timestamps.
  - Nebulith decodes the media itself: audio with soundfile and soxr, video with PyAV. Hub audio and video features work without FFmpeg. A column the model cannot take, a missing file or a URL is a data error before training starts.
  - Images, audio and video share one collator that renders chats with the processor's template, leaves padding and media tokens out of the loss, and supports completion-only loss.
  - Model inspection recognizes audio chat models and speech recognizers, and memory estimates count encoder and decoder layers. Model cards show how to load the processor.
  - New templates "Speech recognition LoRA", "Audio chat QLoRA" and "Video chat LoRA"; example specs `speech-whisper-lora.yaml`, `audio-chat-lora.yaml` and `video-sft-lora.yaml`; example datasets `tiny-transcription.jsonl`, `tiny-audio-chat.jsonl` and `tiny-video.jsonl` with their recordings and clips.
  - The engine extra adds `soundfile`, `soxr`, `av`, `torchvision` and `num2words`. The engine installer installs torch and torchvision together from the same index.

### Changed

- Image chats train with the Transformers trainer and Nebulith's media collator instead of TRL's SFT trainer. Specs are unchanged.
- The playground refuses speech models, which transcribe instead of chatting.
- The Windows installers carry the Nebulith brand: the Nebulith icon, artwork on the welcome, finish and header areas, and Segoe UI text. The welcome and finish pages credit Dharmendra Verma @ Aerota Inc. The publisher is Aerota Inc., and the copyright reads "Copyright © 2026 Aerota Inc. All rights reserved." `scripts/installer_art.py` renders the artwork from the logo.

## [1.0.0] - 2026-12-07

Scale and ecosystem: quotas, vision-language models, reward models and online RL, a public plugin SDK with torchtitan and Megatron-LM engines, and cloud GPU instances. The job spec, the API and the plugin API are now stable for 1.x. Built in iterations 20 to 25 of [v1.0-plan.md](docs/01-requirements/v1.0-plan.md).

### Added

- Quotas (ADM-6; [ADR-0025](docs/02-design/adr/0025-quotas-on-gpu-hours-concurrent-runs-and-storage.md)).
  - Admins limit concurrent runs, GPU hours per calendar month (UTC) and storage, per user or per group. Group limits are shared by the members unless they apply to each member separately. A quota on `everyone` caps the whole server. Managed on the new Quotas page or through `/quotas`, and audited.
  - GPU time is accounted for every run: GPUs times the time it was active, split across months. Runs report `gpu_hours`.
  - The agent measures each run's disk space (`/v1/runs/{id}/usage`) after checkpoints and exports and when the run stops. Runs report `storage_bytes`.
  - Waiting runs over a concurrency or GPU-hour limit stay queued and report a `hold_reason`, while other users' runs go ahead. Submissions are refused when storage, or GPU hours for GPU runs, are used up, and resumes when a quota would hold the run. Running runs are never stopped.
  - `/usage` and `/usage/{username}` report usage against every quota that applies. The Account page shows it, or Settings in single-user mode.
  - Finished runs can free their space: `POST /runs/{id}/free-space` deletes the checkpoints, or every output together with the run's registry entries, keeping the spec, logs, events and provenance. **Delete checkpoints** and **Delete outputs** on the run page. Audited as `run.files_deleted`.

- Vision-language models (MOD-6; [ADR-0026](docs/02-design/adr/0026-vision-language-models.md)).
  - `model.architecture: vision` fine-tunes image-text-to-text models such as Qwen2.5-VL, Gemma 3, SmolVLM and LLaVA, loaded with their processor.
  - Chat data takes an optional `images` column of paths, resolved against the dataset's folder. URLs and missing files are refused. Text-only runs ignore the column.
  - Supervised fine-tuning with or without completion-only loss, with LoRA, DoRA, IA³ or full weights. Adapter, merged and Hub exports include the processor, and the model card shows how to load them.
  - Model inspection recognizes vision-language models. The playground chats with them in text.
  - New "Vision-language LoRA" template, example spec `vision-sft-lora.yaml` and example dataset `tiny-vision.jsonl` with images.

- Reward models and online RL (CFG-4; [ADR-0027](docs/02-design/adr/0027-reward-models-and-online-rl.md)).
  - Objective `reward` trains a reward model on preference pairs. With an adapter, the score head is trained and saved too, and the merged export is a ready sequence classifier.
  - Objectives `grpo` and `rloo` learn online: they sample several completions per prompt and learn from their rewards. They expose the number of generations, completion length, sampling, KL penalty, clipping and iterations, and for GRPO the loss and reward scaling.
  - Weighted rewards: `length`, `format` (regular expression), `match` (against a dataset column), `model` (a reward model, such as a reward run's export) and `python` (your own function in a file on the target). Each is logged as `rewards/<name>/mean`.
  - New `prompt` data schema, which keeps every other column for the rewards. Text prompts become a user turn for chat models.
  - Rules check that each step samples whole groups of completions. Estimates count the reference model only when the KL penalty is on. PPO is not offered, because TRL removed it.
  - New "GRPO with rewards" and "Reward model" templates, example spec `grpo-math-local.yaml`, example reward `examples/rewards/arithmetic.py`, and datasets `tiny-math-prompts.jsonl` and `tiny-preference.jsonl`.

- Plugin SDK and large-scale engine adapters (MNT-2, C-5; [ADR-0028](docs/02-design/adr/0028-plugin-sdk-and-engine-adapters.md), [plugin guide](docs/02-design/plugins.md)).
  - `nebulith.plugins` is the public SDK. Packages register training engines, data loaders, exporters, trackers and schedulers as entry points. Each plugin validates its own `options` and can check the whole spec.
  - Specs name plugins: `training.engine` with `engine_options`, data sources with `format: plugin` and `loader`, exports `{type: plugin}`, `tracking.plugins`, and schedulers `{type: plugin}`.
  - The agent requires scheduler plugins at submission. The runner requires the others before training.
  - Tracker plugins receive every metric from any engine. Exporter plugins run after the built-in exports. Failures of either are reported as diagnoses.
  - Built-in torchtitan and Megatron-LM engines run the engines' own entry points in each process under Nebulith's launchers, so multi-GPU, Slurm, PBS, Kubernetes and auto-resume work unchanged. Their log lines become metrics, and their checkpoints are tracked.
  - `nebulith plugins`, `GET /targets/{name}/plugins` and a Plugins card on the Targets page list what each target offers.
  - Example plugin package `examples/plugins/nebulith-example-plugins`: an SQLite loader, a checksum exporter, a CSV tracker and a background-process scheduler. Example spec `pretrain-torchtitan-slurm.yaml`.
  - Runs on plugin engines cannot pause; they restart from their own checkpoints.

- Cloud GPU instances (EXE-6; [ADR-0029](docs/02-design/adr/0029-cloud-gpu-instances-through-provider-plugins.md)).
  - Targets of kind `cloud` name a provider plugin and its options. When a run waits for one, the control plane launches an instance and connects to it over SSH with the target's own key. It starts the agent, runs the queue, and stops the instance after `idle_minutes` without unfinished runs on it.
  - Provider plugins implement `CloudProvider` (`launch`, `describe`, `terminate`) in the `nebulith.providers` group and run in the control plane. Credentials stay in its environment.
  - Built-in `lambda-cloud` provider for Lambda Cloud's API v1, with the key from `LAMBDA_API_KEY`. The example package adds `loopback`, which uses an SSH server you already run.
  - Limits per target: a price ceiling per hour, instance hours per calendar month, and a boot timeout after which the instance is replaced. User GPU-hour quotas still apply, and a held run never starts an instance.
  - Waiting runs report the instance's progress as their hold reason. Runs on a lost instance, for example a preempted one, fail with the provider's reason. A restarted control plane re-attaches to its instance.
  - `POST /targets/{name}/terminate` and a Stop button stop an instance. Removing a cloud target stops its instance first. Target states gain `stopped` and `provisioning`, and targets report `cloud_status`.
  - The target dialog adds cloud targets. The Targets page shows a Cloud instance card with the instance, its price, the hours used this month and the target's public key.
  - Runs are handed to any target as soon as its agent connects, instead of at the next dispatch round.

- Stability for 1.x ([ADR-0030](docs/02-design/adr/0030-stability-promises-for-1x.md)).
  - The job spec `nebulith/v1`, the REST API `/api/v1`, plugin API 1, the command line and server data change only compatibly in 1.x.
  - The 1.0 contracts are frozen under `packages/nebulith/tests/contracts/v1.0/`. A test fails on any breaking change: a removed field, route or plugin name, a new required field, a narrower limit, a lost enum value or variant, or a changed plugin signature.
- [Support matrix](docs/02-design/support-matrix.md): what 1.0 supports against the SRS target, and how each entry is verified.
- `SECURITY.md` lists the supported versions and covers the built-in plugins.

### Changed

- The training stack is capped below its next major versions: Transformers 6, TRL 2, PEFT 1, Accelerate 2, Datasets 6 and PyTorch 3. 1.x installs stay on versions it was tested with.
- PPO from the SRS support matrix is not offered, because TRL removed it. GRPO and RLOO are the online RL methods.

### Fixed

- Registry entries for exports over 2 GiB failed on PostgreSQL, whose `models.bytes` column was 32-bit. The column is now 64-bit.
- `with_changes` placed the caller's own lists and dictionaries in the spec, so a later dotted change in the same call modified the caller's data. It now copies them.

## [0.3.0] - 2026-12-07

Teams and institutions: accounts, single sign-on and server deployment, PBS and Kubernetes, pretraining from scratch and seq2seq models, benchmarks, sweeps and a local OpenAI-compatible endpoint, lineage, project bundles, notifications and personal data redaction. Built in iterations 14 to 19 of [v0.3-plan.md](docs/01-requirements/v0.3-plan.md).

### Added

- Server mode with accounts (ADM-2, ADM-3, ADM-5, ADM-7, SEC-6; [ADR-0019](docs/02-design/adr/0019-server-mode-accounts-roles-and-audit.md)).
  - `nebulith serve --multi-user` requires signing in. Single-user mode stays the default and is what the desktop app starts. Both modes go through the same permission checks.
  - `nebulith users add|list|set-password|update` manages accounts from the command line, including the first admin. Passwords can be read from standard input.
  - Instance roles `admin`, `maintainer`, `user` and `viewer`; project roles `maintainer`, `user` and `viewer`, given to users directly or through groups. Items without a project are personal.
  - Hidden resources answer `404` and forbidden actions `403`. A test sends every route to an outsider.
  - Groups, including the built-in `everyone`, and project members, managed through the API and the interface.
  - Shared targets: admins manage targets and share each one with groups, optionally limited to data folders. The local target is shared with nobody by default.
  - Sessions use a `__Host-` cookie that is `HttpOnly`, `Secure` and `SameSite=Strict`, with a CSRF token. Sessions end after 30 idle minutes or 12 hours (`--session-idle-minutes`, `--session-hours`). WebSockets authenticated by the cookie check the origin.
  - API tokens (`nbt_…`) for scripts, with an expiry of up to a year. Only hashes of session and API tokens are stored.
  - Sign-in throttling per username and per address. Unknown usernames take as long as wrong passwords.
  - Password policy: 12 to 128 characters, not a common password, not containing the username, and an optional `--password-blocklist`. Passwords are stored as scrypt hashes and upgraded when the parameters change.
  - Append-only audit log covering sign-ins, account, group, member and target changes, run actions, data browsing and inspection, exports and refused requests. Entries are hash-chained, database triggers refuse changes, and `/audit/verify` checks the chain.
- Interface: sign-in page, Account page (password and API tokens), Users, Groups and Audit log pages for admins, a Members card on projects, target sharing, run owners, and controls shown only to those who may use them.
- Runs, presets and models record their `owner`. Projects report the caller's `role`.

- Single sign-on (ADM-4; [ADR-0020](docs/02-design/adr/0020-single-sign-on-postgresql-and-server-deployment.md)).
  - `nebulith serve --auth-config auth.yaml` adds OpenID Connect, SAML 2.0 and LDAP or Active Directory providers. Secrets come from environment variables named in the file. HTTP issuers and unencrypted LDAP are refused.
  - OIDC uses the authorization code flow with PKCE, a nonce and ID tokens checked against the provider's keys. Only asymmetric algorithms are accepted.
  - SAML signs in with signed responses or assertions. Values are read only from the signed element. Responses with several assertions, document types, the wrong audience, recipient, request or time are refused.
  - LDAP searches with a service account, then binds as the user. Usernames are escaped and empty passwords refused.
  - Sign-in requests are single-use and bound to the browser by a short-lived cookie. They return only to paths on the server.
  - The first sign-in creates an account unless one with that name exists. `nebulith users link` links an existing account. Provider groups map to roles and Nebulith groups on every sign-in, and `password_login: false` leaves only the providers.
  - The sign-in page offers the providers. The Account and Users pages show how each account signs in.
- PostgreSQL. `--database-url postgresql://…` uses asyncpg (`nebulith[postgres]`), with the same migrations and an audit log that is append-only there too, `TRUNCATE` included. Audit writes from several processes keep one chain. `pytest --postgres` runs the server tests against a real PostgreSQL started by pgserver.
- Container image (`Dockerfile`; POR-2): built from the lockfile with hashes required. It includes the web UI, runs as an unprivileged user, has a health check, and is configured by `NEBULITH_*` variables.
- Helm chart (`deploy/helm/nebulith`):
  - one replica, non-root, read-only root filesystem, a persistent data volume;
  - PostgreSQL through a secret, single sign-on configuration from values, an optional ingress, and a test hook.
- `nebulith serve --forwarded-allow-ips` trusts a reverse proxy's `X-Forwarded-*` headers, so throttling and the audit log see client addresses.
- [Running Nebulith for a team](docs/03-user-guide/server.md), an administrator guide.
- PBS and Kubernetes execution (EXE-4, EXE-5; [ADR-0021](docs/02-design/adr/0021-pbs-and-kubernetes-launchers.md)).
  - `resources.scheduler.type` picks `slurm`, `pbs` or `kubernetes`. A scheduler without a type is Slurm, as before.
  - PBS Professional, OpenPBS and Torque: `qsub` scripts with queue, account, walltime, modules and extra directives; `pbsdsh` starts torchrun on every node of a multi-node run.
  - Kubernetes: a Job per attempt, or a Kubeflow PyTorchJob for several nodes, built from the spec's container image. Settings cover shared PersistentVolumeClaims, GPU resource, CPU, memory, `/dev/shm`, node selector, tolerations, service account, priority class, pull secrets and a time limit. The agent uses its own `kubectl` configuration.
  - Cancel, adoption after an agent restart, and automatic resume work as on Slurm. On PBS and Kubernetes the agent submits each restart as a new attempt.
- Seq2seq models, models from scratch, trained tokenizers and streamed data (MOD-5, MOD-7, MOD-9, CFG-5, DAT-11; [ADR-0022](docs/02-design/adr/0022-seq2seq-scratch-models-tokenizers-and-streaming.md)).
  - `model.architecture: seq2seq` fine-tunes encoder-decoder models such as T5 and BART with `sft`, with LoRA, evaluation sets, merged exports and the playground.
  - `model.overrides` changes values of a model configuration. A model built from a configuration takes its vocabulary size and special token IDs from its tokenizer.
  - `tokenizer.train` learns a byte-level BPE, Unigram or WordPiece tokenizer from the training data before a new model is built. `nebulith data train-tokenizer` does the same from files.
  - `data.streaming` reads training data as a stream for corpora larger than memory or disk. Source paths can be `https://` and `hf://` URLs, and `{00000..00255}` expands to numbered shards.
  - Model inspection recognizes encoder-decoder models.
- Example specs for pretraining from scratch with streamed shards on Kubernetes, and seq2seq fine-tuning on PBS.
- Benchmarks, sweeps and a local OpenAI-compatible endpoint (EVL-3, CFG-14, EXP-7; [ADR-0023](docs/02-design/adr/0023-benchmarks-sweeps-and-openai-compatible-serving.md)).
  - `evaluation.benchmarks` runs lm-evaluation-harness tasks on the trained model, including custom tasks from `include_path`. `offline: true` runs without network access. Scores are run metrics named `bench_<task>_<metric>`, and the results are saved under `artifacts/benchmarks/`. The harness is the optional extra `nebulith[benchmarks]`.
  - Sweeps: grid or seeded random search over any spec fields, with linear or log ranges. `POST /sweeps/preview` and `POST /sweeps` validate every trial and queue them as runs tagged `sweep:<name>`. The New run page has a Sweep card that opens run comparison on the trials. `nebulith sweep expand` writes the trial specs from a `kind: Sweep` file.
  - `nebulith serve-model PATH` serves an exported model or a LoRA adapter on `/v1/models`, `/v1/chat/completions` and `/v1/completions`, with streaming, stop sequences and token usage. It binds to loopback, and any other address needs `--api-key`.
- Lineage, project bundles, notifications and personal data redaction (PRJ-4, PRJ-5, MON-7, DAT-12; [ADR-0024](docs/02-design/adr/0024-lineage-bundles-notifications-and-pii.md)).
  - The Project page draws a lineage graph from datasets and base models through runs and checkpoints to exported and registered models, including restarts, resumes and models fine-tuned from other models (`GET /projects/{name}/lineage`).
  - **Export** on a project downloads a `.nebulith.zip` bundle with its runs, event logs, presets and model records; **Import** on the Projects page recreates it on any server, optionally under a new name. Weights stay where the runs wrote them.
  - Desktop notifications when a run finishes, fails or is cancelled, switched on in Settings. `notifications.email` in a spec e-mails the listed addresses when the server has `NEBULITH_SMTP_HOST`; SMTP needs STARTTLS or TLS, and recipients can be limited to allowed domains.
  - `data.preprocessing.pii` redacts or reports e-mail addresses, phone numbers, IP addresses, card numbers, IBANs and US social security numbers before training, with checksum checks against false positives. Runs report the counts, dataset inspection warns about personal data, and `nebulith data pii` cleans files.

### Changed

- `nebulith serve` no longer requires a token in multi-user mode, and prints none.
- The release script checks that the Helm chart and the Dockerfile carry the package version.
- `--multi-user`, `--auth-config` and `--forwarded-allow-ips` can be set through `NEBULITH_MULTI_USER`, `NEBULITH_AUTH_CONFIG` and `NEBULITH_FORWARDED_ALLOW_IPS`.
- Database migration `0007` adds the account, session, token, target access and audit tables and the owner columns. Migration `0008` adds linked identities, pending sign-in requests and each account's sign-in source.
- The standalone Alembic environment runs on the async drivers, so `alembic upgrade` works with PostgreSQL URLs.

### Fixed

- The preemption integration test no longer races a six-step run against the preemption request.

## [0.2.0] - 2026-12-06

Remote and cluster training, a run queue, evaluation sets, model packaging and a model registry.

### Added

- Remote targets over SSH (EXE-2, EXE-8, EXE-13; [ADR-0014](docs/02-design/adr/0014-remote-targets-over-ssh.md)).
  - Targets are stored in the database. The API and the Targets page add, edit, reconnect, trust and remove them.
  - On first connection the control plane installs the agent on the Linux host: uv, Python 3.12 and the Nebulith wheel, without root, in `~/.nebulith`. An existing interpreter can be named instead.
  - The agent is started detached and bound to loopback, and is reached through an SSH tunnel. A restarted control plane reuses it.
  - Host keys are checked against `~/.ssh/known_hosts` and Nebulith's own `known_hosts`. Unknown keys wait for the user to confirm the fingerprint, and changed keys are refused.
  - Each target reconnects with backoff when its agent stops answering.
- Remote tests (`remote` marker, `NEBULITH_TEST_REMOTE=1`) run the whole SSH path against an asyncssh test server whose commands run in bash, or in WSL on Windows.
- Slurm (EXE-3; [ADR-0015](docs/02-design/adr/0015-batch-schedulers-containers-and-auto-resume.md)).
  - A spec with `resources.scheduler` is submitted with `sbatch`, using a batch script rendered from the spec with partition, account, QoS, time limit, modules and extra directives.
  - Multi-node runs use `torch.distributed.run` through `srun` with a c10d rendezvous.
  - The agent polls `squeue` and `sacct`, cancels with `scancel`, and adopts jobs after a restart.
- Apptainer and Docker environments (EXE-8): the runner command is wrapped with GPU access, the run and data folders mounted at the same paths, and the runner's variables passed by name.
- Automatic resume (EXE-11). With `checkpointing.auto_resume` (and `max_restarts`), a run that stops early continues from its latest checkpoint as the same run, recorded by a new `run.restarting` event. This covers preemption, the scheduler's time limit (`USR1`, then a checkpoint and a requeue), node failures, transient errors and a killed local runner.
  - The run page shows how often and why a run restarted.
  - `nebulith run` follows restarts the runner asks for.
- Sharded checkpoints (CKP-4): FSDP saves `SHARDED_STATE_DICT` checkpoints by default (`checkpointing.sharded`). The final export is always a full model.
- Run queue (EXE-9; [ADR-0016](docs/02-design/adr/0016-run-queue-and-time-estimates.md)).
  - The control plane holds runs until their target has a free slot: one by default, `nebulith serve --max-concurrent-runs` for the local target and `max_concurrent_runs` for SSH targets.
  - Runs carry a `priority`; higher goes first, then the earlier submission. `PATCH /runs/{id}` changes it while the run waits.
  - Waiting runs report `waiting: true`. Cancelling one never involves the agent, and an agent that is busy installing the engine leaves runs waiting instead of failing them.
  - The runs list marks waiting runs. The run page shows the queue position and edits the priority, and the new-run page sets it.
- Speed estimates (HW-3): the estimate report gains `throughput`, with tokens per second, time per step and the run's duration from model FLOPs, the GPU's peak BF16 throughput and an assumed utilization. `nebulith estimate` and the new-run page show it with its basis. During a run, the time remaining comes from the step rate measured since the latest start or resume.
- Run comparison (MON-5): `/compare?runs=` charts one metric of up to eight runs on a shared step axis, lists final and best values, and shows the spec settings that differ. Runs are selected in the runs list.
- Evaluation sets (EVL-2; [ADR-0017](docs/02-design/adr/0017-evaluation-sets-and-model-packaging.md)): `evaluation.sets` lists JSONL files of prompts and references. After training, the model answers them and the run reports exact match, BLEU, ROUGE-L and regular-expression scores as `eval_<set>_<metric>` metrics, with every answer saved to `artifacts/evaluations`.
- Packaging (EXP-3, EXP-4):
  - The `gguf` export converts with llama.cpp at the chosen quantization, from the folder in `llama_cpp`, `LLAMA_CPP_DIR` or `PATH`.
  - `ollama` writes a Modelfile for the GGUF file, and `vllm` writes a script that serves the full weights.
  - Exports that need full weights merge an adapter first. A missing tool or a failed conversion is a diagnosis, not a failed run.
- Hugging Face Hub upload (EXP-5): the opt-in `hub` export creates a repository, private by default, and uploads the merged or trained weights, or the GGUF file, with a token from a secret reference or `HF_TOKEN`.
- Model cards (EXP-6): a `README.md` next to the weights describes the base model and its revision, the training data with hashes, the configuration, the final metrics and the license (`output.license`). Turn it off with `output.model_card: false`.
- The run page lists packages, evaluation answers and Hub uploads.
- `tracking` extra with TensorBoard, MLflow and Weights & Biases (MON-6).
- Model registry (MOD-10; [ADR-0018](docs/02-design/adr/0018-model-registry-and-document-corpora.md)).
  - The control plane registers the weights, merged models and GGUF files that runs export, versioned by run name.
  - Lineage records the Hub base model, and the registered model a run trained from when its `model.path` points at one.
  - The Models page lists the versions with their artifacts, lineage and tags. It edits tags, removes entries and starts a new run from a full-weights version.
  - API: `/models`.
- Document corpora (DAT-10): the `documents` dataset format reads PDF, DOCX, HTML, Markdown and text files, one text row per document, for continued pretraining. `nebulith data extract` writes them to a JSONL corpus. PDF support uses `pypdf`, in the engine extra and the new `documents` extra. A tracker that is turned on but missing stops the run before the model loads, with the package to install.

### Changed

- `GET /targets` reports `state`, `fingerprint`, `builtin` and the SSH settings of each target.
- A submitted run reaches the agent only when its target has a free slot, so a second run on a busy target waits instead of competing for the GPU. Resuming a paused run needs a free slot too.
- Exports run in a fixed order (merged, GGUF, Ollama, vLLM, Hub) whatever their order in the spec. A spec that exports the same type twice, or asks for Ollama without GGUF, is rejected.
- The time remaining on the run page restarts its measurement after an automatic restart as well as after a resume.

## [0.1.0] - 2026-12-06

The first release: local training on Windows from an installer, plus the CLI and Python package on Windows, Linux and macOS.

### Added

- Software Requirements Specification, architecture document, job spec design and ADRs 0001–0007.
- `nebulith.spec`: typed, strict job spec (`apiVersion: nebulith/v1`) with semantic rules, YAML I/O, JSON Schema export and secret references.
- `nebulith.hardware`: hardware probing (NVIDIA, Apple Silicon, CPU), capability detection, model profiles from `config.json`, memory estimator and configuration advisor with a combined fit plan.
- `nebulith` CLI: `validate`, `schema`, `hw`, `estimate`, `run`, `serve`, `agent`.
- `nebulith.server`: control plane API (`/api/v1`) with spec validation and schema, targets, hardware and estimates per target, run submission, cancellation, stored events, logs and a WebSocket event stream; SQLite storage with Alembic migrations; per-session bearer token; a local agent started on a random loopback port.
- Agent HTTP API with long-polled events, cancellation with kill escalation, adoption of runners that outlived a previous agent, and an exclusive lock on the runs directory.
- `nebulith.protocol`: wire models shared by agent and control plane; `nebulith.events.RunState`, the run status reducer both sides use.
- API design document and ADR-0008 (HTTP long-polling between control plane and agent).
- `nebulith.engine`: training runner for pretraining, continued pretraining, SFT, DPO, KTO, ORPO and SimPO with LoRA, DoRA, IA3 and QLoRA, timed and best-checkpoint handling, early stopping, adapter and merged exports, and failure diagnosis (out of memory, data errors, missing packages, gated models, NCCL timeouts).
- `nebulith.events`: append-only, sequence-numbered run event log with a crash-tolerant tail reader.
- `nebulith.agent`: local launcher that prepares run directories, starts the runner (single process or `torch.distributed.run`), follows events and handles cancellation.
- Spec fields `model.hub_kernels` (opt-in, with a warning) and `tracking.log_every`; relative paths now resolve against the spec file's directory.
- Example specs and datasets for tiny CPU pretraining and small-GPU QLoRA SFT; end-to-end CPU and GPU training tests.
- Example job specs for local QLoRA, Slurm FSDP DPO and tiny CPU pretraining.
- Web UI (`apps/web`, React and TypeScript): run list, a run page with live metrics, logs and events over the WebSocket stream, a new-run page with a form generated from the job spec schema kept in sync with a YAML editor, server-side validation, memory estimates with one-click advice, templates, import and export, hardware per target, and light and dark themes.
- Desktop shell (`apps/desktop`, Tauri 2) that starts the control plane with a per-session token, restarts it on crash and stops it on exit.
- TypeScript API client and spec schema generated from the OpenAPI document (`pnpm codegen`, `scripts/codegen.py --check`).
- `nebulith serve --web-dir` serves the built UI with a strict Content Security Policy; `--allow-origin` enables CORS for given origins.
- ADR-0009 (schema-driven UI) and the UI design document.
- Dataset inspector: reads a sample of a dataset on its target, detects the schema and suggests a column mapping, reports invalid JSON, invalid UTF-8 and ragged rows by line, empty and mistyped fields, malformed conversations and duplicates, shows token-length statistics against `max_seq_length`, and previews records exactly as the trainer formats them, with trained text highlighted.
- Model details: architecture, exact parameter count from safetensors headers or Hub metadata, context length, license, chat template, weights format and size, with clear refusals for GGUF files, pre-quantized GPTQ or AWQ builds, encoder-only models, gated repositories without access and repository code without `trust_remote_code`.
- File browser for paths on a target, and a confirmation dialog before enabling `trust_remote_code` or `hub_kernels`.
- API: `GET /targets/{name}/files`, `POST /targets/{name}/datasets/inspect`, `POST /targets/{name}/models/inspect`, served by the agent; dataset inspection runs in an isolated worker process (ADR-0010).
- `nebulith.data`: row conversions and tokenizer loading shared by training and inspection.
- ShareGPT conversations (`from`/`value`, `human`/`gpt`) are accepted by the chat schema.
- Run control: pause saves a checkpoint and stops the runner, resume continues the same run from it, and paused runs can be cancelled. API: `POST /runs/{id}/pause`, `/resume`, `/restart` (ADR-0011).
- Linked runs: restart, edit-and-re-run and resume from a checkpoint record their parent run and checkpoint; `POST /runs` accepts `parent`.
- Checkpoints: `GET /runs/{id}/checkpoints` lists retained checkpoints and exports; any of them can start a new run, continuing training or with a new schedule from the weights only (`checkpointing.resume_mode`).
- Playground: chat with the base model and up to three checkpoints side by side, with streamed answers, generation settings, stop and a button to free GPU memory. `POST /runs/{id}/generate` streams NDJSON from a worker process on the agent that keeps two models loaded and shares a base model across LoRA adapters.
- System metrics: the runner samples GPU utilization, memory, temperature and power plus host CPU and memory (`tracking.system_metrics_every`), shown as meters and time charts on the run page.
- Projects: a run belongs to the project named in `metadata.project`, created on first use. Project pages list the project's runs, presets, every dataset version its runs trained on and the models they exported. API: `/projects` (ADR-0012).
- Presets: save the draft spec under a name, for one project or for all, then use, rename, duplicate, export as YAML, import or delete it. The new-run page lists presets next to the templates. API: `/presets`.
- Provenance: every run records its seeds, the SHA-256 of each local dataset, the resolved commit of Hub models and datasets or a fingerprint of a local model, the Python packages and versions, and the hardware at launch, in `provenance.json` and a `run.provenance` event. The run page's Reproducibility tab shows it and downloads it. API: `GET /runs/{id}/provenance`.
- Reproduce: `POST /runs/{id}/reproduce` starts a linked run from the stored spec with the model commit and dataset hashes pinned. Dataset sources accept `sha256` and `revision`; a pinned dataset that has changed stops the run before training with a `dataset_changed` diagnosis.
- Spec fields `tracking.hash_datasets` and `training.hyperparameters.full_determinism`.
- Windows installers: a per-user NSIS installer (`.exe`) and an MSI. Both bundle a relocatable Python 3.12 with the control plane, so Nebulith starts offline after installation. On first start the desktop shell creates a per-user environment on top of the bundled Python, and recreates it when an upgrade changes the runtime (ADR-0013).
- Training engine provisioning:
  - `nebulith engine status` lists the engine packages and recommends a PyTorch build from the NVIDIA driver's CUDA version and the GPUs' compute capability.
  - `nebulith engine install` installs PyTorch from its variant index, then the training libraries. It accepts `--torch` to choose the build, `--wheelhouse` for offline installs, `--constraints` for pinned versions and `--dry-run`.
  - The Targets page shows the engine with an install button, the chosen build and the install log. The new-run page warns when the engine is missing.
  - API: `GET /targets/{name}/engine` and `POST /targets/{name}/engine/install`. The agent refuses an install while a run is active, and new runs while an install is running.
- Release tooling:
  - `scripts/release.py` builds the wheel, the source distribution and the installers, and writes CycloneDX SBOMs for the Python, JavaScript and Rust dependencies plus `SHA256SUMS`. It signs the installers when a certificate is configured.
  - `scripts/desktop_runtime.py` builds the bundled runtime and the engine constraints from `uv.lock`.
- CI on Linux, Windows and macOS with formatting, linting, strict type checking, architecture contracts, tests and dependency audit.

### Changed

- API and database dependencies are in the `agent` and `server` extras; the base install stays small for compute targets.
- `training.adapter.alpha` is an integer.
- Pretraining from a config requires `tokenizer.path`.
- Hardware snapshots and estimate reports are typed wire models in `nebulith.protocol`, so the OpenAPI document describes them.
- The JSON Schema export includes defaults produced by factories, such as `training.objective`.
- `metadata.project` follows the same naming rule as `metadata.name`.
- The event writer is safe to use from several threads and syncs `run.paused` to disk.
- Data type and quantization settings are shared by training, export and the playground (`nebulith.data.weights`).
- Release builds of the desktop shell run Nebulith from the bundled runtime. `NEBULITH_PYTHON` still overrides it, and `NEBULITH_DESKTOP_DIR` moves the shell's state folder.
- `packaging` is a direct dependency.

### Fixed

- Disk probing uses the nearest existing parent when the runs directory does not exist yet.
- KTO labels are cast to booleans instead of keeping the source column's integer type.
- Token throughput no longer spikes on the first log after resuming from a checkpoint.
