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

`VITE_NEBULITH_TOKEN` in `apps/web/.env.local` skips the connect screen during development.

Release builds of the desktop shell choose how to run Nebulith in this order:

1. `NEBULITH_PYTHON`, when it is set;
2. the bundled runtime under the install folder's `runtime` directory;
3. an error naming the missing runtime.

`NEBULITH_DESKTOP_DIR` moves the shell's state folder (its log and the per-user environment) away from `%LOCALAPPDATA%`. Set it, together with `NEBULITH_HOME`, to try a build without touching your own data.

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

## 5. Releases

```bash
uv run python scripts/release.py                    # everything, into dist/release/<version>/
uv run python scripts/release.py --skip-installer   # wheel, sdist, SBOMs and checksums only
uv run python scripts/desktop_runtime.py            # only the bundled runtime, into dist/desktop-runtime/
```

`scripts/release.py` runs these steps:

1. Checks that `tauri.conf.json` and the Python package carry the same version.
2. Builds the wheel and the source distribution.
3. Builds the bundled runtime from that wheel.
4. Runs `tauri build` with `src-tauri/tauri.release.conf.json`, which adds the runtime to the bundle. The first build downloads the NSIS and WiX toolsets.
5. Copies the NSIS and MSI installers next to the Python artifacts.
6. Writes the release metadata files:
   - `nebulith-<version>-python.cdx.json` from `uv.lock`, through `uv export --format cyclonedx1.5`;
   - `nebulith-<version>-javascript.cdx.json` from `pnpm sbom`;
   - `nebulith-<version>-rust.cdx.json` from `cargo metadata`;
   - `SHA256SUMS`, covering every file above.

The installers' look lives in `apps/desktop/src-tauri/installer/`: `hooks.nsh` sets the NSIS font, page text and credit line, and the bitmaps come from `uv run python scripts/installer_art.py`, which renders them from `icons/source.png`. Rerun it after changing the logo.

Set `NEBULITH_SIGN_THUMBPRINT` to the thumbprint of the publisher's Authenticode certificate in the Windows certificate store to sign the installers. Without it the build is unsigned and the script says so.

Before tagging a release:

1. Set the version in `packages/nebulith/pyproject.toml`, `apps/desktop/src-tauri/tauri.conf.json`, `apps/desktop/src-tauri/Cargo.toml`, both `package.json` files, `deploy/helm/nebulith/Chart.yaml` (`version` and `appVersion`) and the `Dockerfile` label. `scripts/release.py` refuses to build while they differ.
2. Run `uv lock` and `pnpm codegen`.
3. Move the `Unreleased` entries in `CHANGELOG.md` under the new version.
4. Run every check in section 3. The test suite includes the contract check of [ADR-0030](adr/0030-stability-promises-for-1x.md): a 1.x release must accept every earlier spec, keep every route and response field, and keep the plugin API.
5. For a minor release, freeze its contracts next to the earlier ones: `uv run python packages/nebulith/tests/support/contract_checks.py packages/nebulith/tests/contracts/v1.<minor>`.
