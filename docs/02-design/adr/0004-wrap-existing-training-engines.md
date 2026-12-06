# ADR-0004: Wrap Hugging Face engines instead of writing a trainer

- **Status:** Accepted
- **Date:** 2026-12-06

## Context

Users expect support for any model architecture and many training methods (SRS MOD-4, CFG-1…5). Writing and maintaining training loops, distributed strategies and quantization is a research-team-sized effort.

## Decision

The runner maps the job spec onto established libraries: Transformers (models), TRL (objectives), PEFT (adapters), Accelerate (distribution via DDP, FSDP, DeepSpeed), Datasets (data) and bitsandbytes (quantization). Each objective is a small adapter module in `engine.objectives`. Alternative engines (Unsloth, MLX, large-scale pretraining frameworks) are added as plugins behind the same interface.

## Consequences

- New model architectures work as soon as Transformers supports them.
- Nebulith's code focuses on orchestration, validation, UX and reproducibility.
- Upstream API churn is a risk: versions are pinned per release, and a nightly job tests against upstream releases.
- Behaviour is limited by what the libraries support; gaps are documented rather than patched locally.

## Alternatives considered

- **Custom training loop:** full control, but enormous scope and slower adoption of new methods.
- **Wrap Axolotl or LLaMA-Factory:** quick start, but couples Nebulith to another project's config format and release cycle.
