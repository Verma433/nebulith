# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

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
- CI on Linux, Windows and macOS with formatting, linting, strict type checking, architecture contracts, tests and dependency audit.

### Changed

- API and database dependencies are in the `agent` and `server` extras; the base install stays small for compute targets.
- `training.adapter.alpha` is an integer.
- Pretraining from a config requires `tokenizer.path`.
- Hardware snapshots and estimate reports are typed wire models in `nebulith.protocol`, so the OpenAPI document describes them.
- The JSON Schema export includes defaults produced by factories, such as `training.objective`.

### Fixed

- Disk probing uses the nearest existing parent when the runs directory does not exist yet.
- KTO labels are cast to booleans instead of keeping the source column's integer type.
