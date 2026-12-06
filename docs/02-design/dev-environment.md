# Development Environment

| Field | Value |
| --- | --- |
| Document | Development environment and test hardware |
| Version | 0.1 |
| Date | 2026-12-06 |

---

## 1. Reference development machine

| Component | Value | Relevance |
| --- | --- | --- |
| OS | Windows 11 Pro + WSL2 (Ubuntu) | Windows desktop target; WSL2 serves as the Linux / SSH target |
| GPU | NVIDIA GeForce RTX 4060, 8 GB VRAM | CUDA test target |
| Compute capability | 8.9 (Ada Lovelace) | bf16, Flash Attention 2, fp8-capable hardware |
| NVIDIA driver | 617.42 | Supports current CUDA 12.x/13.x PyTorch wheels |
| CPU | Intel Core i9-14900KF, 24 cores / 32 threads | CPU test target; no integrated GPU |
| RAM | 128 GB | CPU-offload and large-dataset preprocessing tests |
| Disk | ~900 GB free (C:), ~400 GB free (E:) | Model cache and checkpoints |

### 1.1 What this machine can validate

| Accelerator | Scenario | Realistic scale |
| --- | --- | --- |
| CPU | Unit, integration and engine smoke tests on tiny models | Any |
| CUDA (8 GB) | QLoRA 4-bit | Up to ~7–8B parameters with short sequences, batch 1, gradient checkpointing |
| CUDA (8 GB) | LoRA in bf16 | ~1–3B parameters |
| CUDA (8 GB) | Full fine-tuning | ~0.5B parameters |
| CUDA + CPU RAM | DeepSpeed ZeRO offload (in WSL2) | Larger models, slower |
| WSL2 Linux | SSH target, Linux-only libraries (DeepSpeed), launcher tests | — |

Multi-GPU, multi-node and Slurm paths are validated with mocks and a containerized Slurm cluster until real cluster access is available.

## 2. Prerequisites

| Tool | Version | Status on reference machine | Install |
| --- | --- | --- | --- |
| Git | 2.40+ | Installed | — |
| uv | latest | Installed | — |
| Python | 3.12 (managed by uv) | Installed by uv | `uv python install 3.12` |
| Node.js | 22 LTS or newer | Installed (26.x) | — |
| pnpm | 10+ | Installed (12.x) | `npm install -g pnpm` |
| Rust | stable, via rustup | Installed (1.100); add `%USERPROFILE%\.cargo\bin` to `PATH` | `winget install Rustlang.Rustup` |
| MSVC C++ Build Tools | 2022 or newer | Installed (Visual Studio 2026) | `winget install Microsoft.VisualStudio.2022.BuildTools` with the "Desktop development with C++" workload |
| WebView2 | Evergreen | Built into Windows 11 | — |
| CUDA Toolkit | not required | — | PyTorch wheels bundle the CUDA runtime |
| Docker | optional, later | Missing | Needed only for containerized Slurm tests |

Rust and MSVC are needed only to build the desktop shell. Backend and web UI work requires only uv, Python, Node.js and pnpm.

## 3. Everyday commands

```bash
uv sync                                   # Python workspace
pnpm install                              # web UI and desktop shell
pnpm codegen                              # regenerate API types after changing the API or the spec
pnpm dev                                  # web UI on http://localhost:5173, proxying /api to port 8470
NEBULITH_TOKEN=dev uv run nebulith serve  # control plane for the dev server (enter the token in the UI)
pnpm --filter @nebulith/web check         # Biome, tsc, Vitest
pnpm --filter @nebulith/web e2e           # production build + Playwright against a real control plane
pnpm --filter @nebulith/desktop dev       # desktop shell; starts the control plane through `uv run`
```

`VITE_NEBULITH_TOKEN` in `apps/web/.env.local` skips the connect screen during development. Release builds of the desktop shell need `NEBULITH_PYTHON` to point at an interpreter with `nebulith[server]` until the installer provisions Python (POR-4).

## 4. Test markers

| Marker | Meaning | Default CI |
| --- | --- | --- |
| *(none)* | CPU-only, fast | Runs |
| `slow` | Longer CPU tests (engine smoke) | Runs |
| `gpu` | Requires a CUDA GPU | Skipped; run locally on the reference machine |
| `remote` | Requires an SSH target (WSL2 or container) | Nightly |

Example:

```bash
uv run pytest                     # CPU tests
uv run pytest -m gpu              # GPU tests on the RTX 4060
uv run pytest -m "remote"         # SSH target tests against WSL2
```
