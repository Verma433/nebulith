# Nebulith

Train and fine-tune large language models on your own data, on your own hardware, without writing code.

Nebulith is an open-source platform with a graphical interface for the complete training workflow: load any supported model, import your dataset, configure every training parameter, run it on a workstation, a remote server or an HPC cluster, monitor it live, and export the result. Your data and weights never leave your infrastructure.

> **Status:** early development. The job spec, hardware advisor, training engine, agent, control plane API, CLI, web UI and Windows desktop shell work on a local machine. Remote targets and installers are next.

## Highlights

- **Full control.** Every technical parameter is exposed and validated, never hidden.
- **Runs anywhere.** Local GPU, remote servers over SSH, Slurm and PBS clusters, Kubernetes.
- **Reproducible.** Each run is a portable YAML job spec that also runs headless from the CLI.
- **Private by design.** Offline and air-gapped operation, no telemetry.
- **Built on proven engines.** PyTorch, Hugging Face Transformers, TRL, PEFT and Accelerate.

## Try it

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

## Documentation

| Phase | Documents |
| --- | --- |
| Requirements | [Software Requirements Specification](docs/01-requirements/SRS.md) |
| Design | [Architecture](docs/02-design/architecture.md) · [Job spec](docs/02-design/job-spec.md) · [API](docs/02-design/api.md) · [User interface](docs/02-design/ui.md) · [Decision records](docs/02-design/adr/) · [Dev environment](docs/02-design/dev-environment.md) |

## License

[Apache License 2.0](LICENSE)
