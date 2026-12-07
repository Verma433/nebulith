# ADR-0013: Windows installer, bundled Python and training engine provisioning

- **Status:** Accepted
- **Date:** 2026-12-06
- **Refines:** [ADR-0002](0002-desktop-shell-tauri-react.md), [ADR-0003](0003-python-fastapi-backend.md)

## Context

The last MVP iteration delivers the first release:

- **POR-1:** desktop installers, starting with Windows (MSI and EXE).
- **POR-4:** the installer detects the GPU and driver and installs the matching PyTorch build automatically.
- **SEC-1:** installation works offline, including from an offline bundle.
- **SEC-2:** no network access unless the user asks for it.
- **SEC-7:** release artifacts come with published checksums and an SBOM. Signing needs the publisher's certificate.
- **USE-4:** a first-time user launches a local LoRA run in under ten minutes.

Until now the release build of the desktop shell needed `NEBULITH_PYTHON` to point at an interpreter that already had Nebulith installed. The feasibility study (SRS 7.1) notes that GPU builds of PyTorch are several gigabytes, so they cannot sit inside the installer.

## Decision

### The installer carries Python and the control plane, not the training engine

- **Formats.** The Tauri bundler produces an NSIS installer (`.exe`) and an MSI.
  - The NSIS installer installs per user by default and needs no administrator rights.
  - The MSI installs per machine for managed deployments.
- **Bundled runtime.** The installer bundles a relocatable CPython 3.12 from python-build-standalone, installed with `uv python install --install-dir`. Nebulith and its `server` extra are installed into that Python at build time. A copy of `uv` sits next to it. The control plane therefore starts offline straight after installation.
- **Size.** Unused parts of the standard library (Tk, IDLE, the test suite) are removed before bundling.

### A per-user environment layers the engine on top

- **Environment.** On first start the shell creates a virtual environment in the user's app data folder, based on the bundled Python with `--system-site-packages`. The control plane, agent and runner run from it.
- **Why a separate environment.** The bundled Python can live in a read-only Program Files folder (MSI). The environment is always writable. Upgrading the application replaces the bundled Python and keeps the environment and its engine.
- **Other launch options.** `NEBULITH_PYTHON` still overrides the bundled runtime. Development builds still use `uv run`.

### The engine is installed on request, matched to the hardware

- **Status.** The agent reports a training engine status: which engine packages are installed, the installed PyTorch build, and the recommended build with the reason for it. It reads package metadata and does not import PyTorch. A missing engine is shown on the Targets page and the new-run page.
- **Installation.** Installing is an explicit user action, because it downloads several gigabytes (SEC-2). The agent runs `nebulith engine install` as a background process with its own log and refuses while a run is active. The same command works without the GUI on any target.
- **Matching rule.** The build follows the highest CUDA version the NVIDIA driver supports (NVML), checked against the published PyTorch variants:

  | Hardware | Build |
  | --- | --- |
  | NVIDIA, driver supports CUDA 13 or newer, all GPUs compute capability 7.5 or newer | `cu130` |
  | NVIDIA, driver supports CUDA 12, or any GPU older than compute capability 7.5 | `cu126` |
  | NVIDIA Blackwell (compute capability 10 or newer) with a driver below CUDA 13 | CPU, with advice to update the driver |
  | AMD on Linux | `rocm7.2` |
  | Apple Silicon or other macOS | the default PyPI build |
  | No supported GPU | `cpu` |

  `--torch` (or the matching UI choice) overrides the recommendation, for example to pick `cu132` or `xpu`.
- **Install order.** PyTorch is installed first from its variant index. The remaining engine packages follow from PyPI, which leaves the chosen PyTorch build in place.
- **Offline.** `--wheelhouse DIR` installs everything from a local folder of wheels, so an air-gapped site can prepare one wheelhouse per CUDA version (SEC-1).

### Releases are built by one script

- **`scripts/release.py`.** The script runs these steps:
  - Builds the wheel and source distribution.
  - Builds the web UI and the bundled runtime.
  - Runs `tauri build` for the installers.
  - Collects every artifact into `dist/release/<version>/`.
  - Writes `SHA256SUMS` and CycloneDX SBOMs: Python from `uv.lock`, JavaScript from `pnpm-lock.yaml`, and Rust from `cargo metadata`.
- **Signing.** Signing uses the publisher's Authenticode certificate when one is configured. Unsigned local builds are labelled as such.

## Consequences

- **Installer size.** The installer grows by the bundled runtime, tens of megabytes compressed. The engine download happens once per environment and survives application upgrades.
- **Updating the matching rule.** The table depends on the PyTorch variants published at release time. It lives in one module and is updated with each PyTorch upgrade.
- **Package upgrades.** Installing the engine into the environment the control plane runs from is safe for new packages. An upgrade of a package the server has loaded takes effect at the next start, so the UI asks for a restart after installing.
- **macOS and Linux.** These installers follow with the same runtime layout. Only the Python download target and the bundle formats differ.
