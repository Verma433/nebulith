# Nebulith

Train and fine-tune large language models on your own data, on your own hardware, without writing code.

Nebulith is an open-source platform with a graphical interface for the complete training workflow: load any supported model, import your dataset, configure every training parameter, run it on a workstation, a remote server, an HPC cluster or a cloud GPU, monitor it live, and export the result. Your data and weights never leave your infrastructure.

> **Status:** version 1.0.0. The job spec (`nebulith/v1`), the REST API (`/api/v1`) and the plugin API are stable for every 1.x release ([ADR-0030](docs/02-design/adr/0030-stability-promises-for-1x.md)). The [support matrix](docs/02-design/support-matrix.md) shows what is supported and how each entry is verified.

## Highlights

- **Full control.** Every technical parameter is exposed and validated, never hidden.
- **Every common method.** Pretraining from scratch, continued pretraining, supervised fine-tuning, DPO, ORPO, KTO, SimPO, reward models, and online RL with GRPO and RLOO. Full weights, LoRA, QLoRA, DoRA or IA³.
- **Many model types.** Causal language models, seq2seq models and vision-language models.
- **Runs anywhere.** Local GPU, remote servers over SSH, Slurm, PBS and Kubernetes clusters, and cloud GPU instances that start when runs wait and stop when idle.
- **Scales up.** DDP, FSDP, DeepSpeed and multi-node launches, with torchtitan and Megatron-LM engines for large pretraining runs.
- **For teams.** Accounts, roles, groups, single sign-on, shared targets, quotas on GPU hours, runs and storage, an audit log, PostgreSQL and a Helm chart.
- **Compare and serve.** Evaluation sets, benchmarks, hyperparameter sweeps and a local OpenAI-compatible endpoint for trained models. Exports as GGUF, for Ollama or vLLM, or to the Hugging Face Hub.
- **Reproducible.** Each run is a portable YAML job spec that also runs headless from the CLI, and its lineage links data, runs, checkpoints and models.
- **Extensible.** A public plugin SDK for training engines, data loaders, exporters, trackers, schedulers and cloud providers.
- **Private by design.** Offline and air-gapped operation, personal data redaction, no telemetry.
- **Built on proven engines.** PyTorch, Hugging Face Transformers, TRL, PEFT and Accelerate.

## Install

On Windows, download `Nebulith_1.0.0_x64-setup.exe` (per user, no administrator rights) or `Nebulith_1.0.0_x64_en-US.msi` (per machine) from the release page. Check it against `SHA256SUMS`, then start Nebulith from the Start menu. New to training models? Follow the [beginner guide](docs/03-user-guide/index.html).

The installer contains Python and the control plane, but not PyTorch, because GPU builds are several gigabytes. Open **Targets** and choose **Install engine**. Nebulith picks the PyTorch build that matches your GPU and driver. You can also choose a build yourself, or install from a local wheel folder with `nebulith engine install --wheelhouse DIR`.

## Try it from source

```sh
uv sync
uv run nebulith validate examples/specs/pretrain-tiny-cpu.yaml
uv run nebulith run examples/specs/pretrain-tiny-cpu.yaml
uv run nebulith serve          # API on http://127.0.0.1:8470/api/v1, prints its access token
```

The graphical interface needs Node.js and pnpm; the desktop shell also needs Rust.

```sh
pnpm install
pnpm --filter @nebulith/web build
uv run nebulith serve --web-dir apps/web/dist   # open the printed URL and enter the token
pnpm --filter @nebulith/desktop dev             # or run it as a desktop app
```

To share one server with a team, create the first admin and start it in multi-user mode behind HTTPS (the session cookie is `Secure`):

```sh
uv run nebulith users add alice --role admin
uv run nebulith serve --multi-user --host 0.0.0.0 --web-dir apps/web/dist
```

Admins then add accounts and groups in the interface and share targets with groups. For PostgreSQL, single sign-on, the container image and the Helm chart, see [Running Nebulith for a team](docs/03-user-guide/server.md).

## Documentation

| Phase | Documents |
| --- | --- |
| Requirements | [Software Requirements Specification](docs/01-requirements/SRS.md) · [v0.3 plan](docs/01-requirements/v0.3-plan.md) · [v1.0 plan](docs/01-requirements/v1.0-plan.md) |
| Using Nebulith | [Beginner guide](docs/03-user-guide/index.html): an illustrated walkthrough from installing to your own model · [Running Nebulith for a team](docs/03-user-guide/server.md) |
| Design | [Architecture](docs/02-design/architecture.md) · [Job spec](docs/02-design/job-spec.md) · [API](docs/02-design/api.md) · [User interface](docs/02-design/ui.md) · [Plugins](docs/02-design/plugins.md) · [Support matrix](docs/02-design/support-matrix.md) · [Decision records](docs/02-design/adr/) · [Dev environment](docs/02-design/dev-environment.md) |

## License

[Apache License 2.0](LICENSE)
