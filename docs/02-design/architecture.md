# Software Architecture Document

| Field | Value |
| --- | --- |
| Product | Nebulith |
| Document | Software Architecture Document (SAD) |
| Version | 0.1 (Draft) |
| Date | 2026-12-06 |
| Implements | [SRS v0.2](../01-requirements/SRS.md) |

---

## 1. Goals and Constraints

The architecture is driven by these requirements:

| Driver | Source | Architectural response |
| --- | --- | --- |
| Run anywhere: local, SSH, HPC, Kubernetes, cloud | EXE-1…6 | Control plane and execution are separate processes connected by a narrow protocol |
| GUI is never the only way to train | C-2, EXE-12 | Declarative job spec is the single source of truth; GUI and CLI both produce it |
| Data never leaves the compute target | EXE-13 | Agent on the target reads data and writes weights locally; only events travel back |
| Survive disconnects and preemption | REL-1, REL-3, EXE-11 | Append-only event log on the target's disk; resumable streaming by sequence number |
| Offline and air-gapped | SEC-1, C-3 | No required network services; all dependencies installable from a local bundle |
| Any model, any method | MOD-4, CFG-1…5 | Thin adapters over Hugging Face Transformers / TRL / PEFT / Accelerate |
| Same codebase for desktop and server | ADM-1, ADM-2 | Web UI served by the control plane; desktop shell embeds it |

---

## 2. System Context

```text
         ┌──────────────┐        ┌──────────────┐        ┌──────────────┐
         │ Desktop user │        │ Browser user │        │  Automation  │
         └──────┬───────┘        └──────┬───────┘        └──────┬───────┘
                │ Tauri webview         │ HTTPS                 │ REST / CLI
                ▼                       ▼                       ▼
         ┌──────────────────────────────────────────────────────────────┐
         │                     Nebulith Control Plane                    │
         └───────┬──────────────────────┬───────────────────────┬───────┘
                 │ local process        │ SSH tunnel            │ SSH tunnel / K8s API
                 ▼                      ▼                       ▼
         ┌──────────────┐       ┌──────────────┐        ┌──────────────┐
         │ Local agent  │       │ Remote agent │        │ Cluster agent│
         │ workstation  │       │ GPU server   │        │ Slurm login  │
         └──────────────┘       └──────────────┘        └──────┬───────┘
                                                               │ sbatch / srun
                                                               ▼
                                                        ┌──────────────┐
                                                        │ Compute nodes│
                                                        └──────────────┘

External, optional: Hugging Face Hub · experiment trackers · identity provider (OIDC/SAML/LDAP)
```

---

## 3. Containers

| Container | Technology | Runs on | Responsibility |
| --- | --- | --- | --- |
| **Web UI** | React, TypeScript, Vite | Browser or Tauri webview | All user interaction |
| **Desktop shell** | Tauri 2 (Rust) | User's machine | Native window, starts and supervises the control plane, OS keychain access |
| **Control plane** | Python, FastAPI | User's machine or a server | REST/WebSocket API, projects, run records, job spec validation, target registry, event aggregation |
| **Metadata store** | SQLite (desktop) / PostgreSQL (server) | Same host as the control plane | Projects, runs, targets, presets, audit log |
| **Agent** | Python, FastAPI | Each compute target (login node for clusters) | Hardware probing, environment management, launching runs, tailing event logs, serving files |
| **Runner** | Python, PyTorch + Hugging Face stack | GPU process(es) launched by the agent | Executes one resolved job spec: load model and data, train, checkpoint, export, emit events |
| **CLI** | Python, Typer | Anywhere | Headless validate / run / inspect / serve |

### 3.1 Why three Python processes

- **Control plane ↔ Agent split:** the control plane may be on a laptop while training is on a cluster. Compute nodes usually accept no inbound connections, and login nodes allow only SSH. The agent lives where the data lives.
- **Agent ↔ Runner split:** training runs under `accelerate launch` / `torchrun` with N worker processes, may crash with CUDA errors, and is killed by schedulers. The agent must outlive it to report what happened and to resume.
- **UI never trains:** no heavy work in the UI process (PRF-2).

---

## 4. Process and Communication Model

### 4.1 Desktop mode

```text
Tauri shell ──spawns──▶ Control plane (127.0.0.1:<random>, session token)
                             │
                             └──spawns──▶ Local agent (127.0.0.1:<random>, session token)
                                              │
                                              └──launches──▶ Runner (accelerate / torchrun)
```

- Ports are random and bound to loopback only. A per-session bearer token is generated at startup and passed to the webview through a Tauri command, never through the URL.
- The shell restarts the control plane on crash, on the same port so the open window reconnects; running jobs are unaffected because they belong to the agent.
- The control plane exits when the shell's process ends (`--parent-pid`), and its agent follows; runners keep going and are adopted on the next start.

### 4.2 Remote and cluster targets

1. The control plane opens an SSH connection (key or agent auth, strict host-key checking).
2. If the agent is missing or outdated on the target, it is bootstrapped without root into `~/.nebulith/agent` from the bundled wheel.
3. The agent is started bound to `127.0.0.1` on the target. Its port is forwarded through the SSH channel.
4. All traffic travels inside SSH. No ports are opened on the target (SEC-4).

On Slurm/PBS the agent runs on the login node and submits a batch script. Runners on compute nodes write events to the run directory on the shared filesystem; the agent tails them.

### 4.3 Event log protocol

Every run directory contains an append-only `events.jsonl`, written by rank 0 of the runner:

```json
{"seq": 1842, "ts": "2026-12-06T10:21:07.412Z", "type": "metric", "step": 600, "data": {"loss": 1.284, "lr": 1.9e-4, "grad_norm": 0.71, "tokens_per_s": 5120}}
```

| Event type | Emitted when |
| --- | --- |
| `run.started` / `run.finished` / `run.failed` | Lifecycle transitions, with exit reason |
| `metric` | Every logging step (training and evaluation) |
| `system` | GPU/CPU/memory sample, every N seconds |
| `log` | Captured stdout/stderr line |
| `checkpoint.saved` / `checkpoint.deleted` | Checkpoint lifecycle |
| `artifact.created` | Export finished |
| `diagnosis` | A known failure was recognized (OOM, NaN loss, NCCL timeout) |

- The agent tails the file; the control plane long-polls it over HTTP (ADR-0008) and pushes events to the UI over WebSocket.
- The control plane persists the last acknowledged `seq` per run. After any disconnect it resumes with `?after_seq=<n>`, so no event is lost or duplicated (REL-1, REL-3).
- The file is the durable record. The database holds a summary and a downsampled copy for fast charts.

### 4.4 Run submission sequence

```mermaid
sequenceDiagram
    participant UI as Web UI
    participant CP as Control plane
    participant AG as Agent
    participant RN as Runner
    UI->>CP: POST /runs (job spec)
    CP->>CP: validate, resolve defaults, persist Run(queued)
    CP->>AG: POST /runs (resolved spec)
    AG->>AG: ensure environment, write spec to run dir
    AG->>RN: launch (accelerate / sbatch / k8s Job)
    AG-->>CP: 202 Accepted (run handle)
    RN->>RN: append events.jsonl
    AG-->>CP: WS events (seq ordered)
    CP-->>UI: WS events
    RN->>RN: run.finished
    AG-->>CP: final events + artifact list
    CP->>CP: Run(succeeded)
```

### 4.5 Run state machine

```mermaid
stateDiagram-v2
    [*] --> draft
    draft --> queued: submit
    queued --> provisioning: target accepts
    provisioning --> running: runner started
    running --> paused: pause (checkpoint + stop)
    paused --> queued: resume
    running --> succeeded
    running --> failed
    running --> preempted: scheduler / node loss
    preempted --> queued: auto-resume from checkpoint
    queued --> cancelled
    provisioning --> cancelled
    running --> cancelled
    succeeded --> [*]
    failed --> [*]
    cancelled --> [*]
```

---

## 5. Components

### 5.1 Python package layout

One distribution, `nebulith`, with optional extras so each machine installs only what it needs:

| Extra | Installs | Used on |
| --- | --- | --- |
| *(base)* | `spec`, `events`, `hardware`, `cli` | Everywhere |
| `agent` | Agent API, launchers, environment manager | Compute targets |
| `engine` | PyTorch, Transformers, TRL, PEFT, Accelerate, Datasets | Inside the training environment |
| `server` | Control plane API, database, SSH connectors | Desktop or server host |

### 5.2 Module dependency rules

Enforced in CI by `import-linter`. Arrows mean "may import".

```text
            cli
             │
   ┌─────────┼──────────┐
   ▼         ▼          ▼
 server    agent      engine
   │         │          │
   │         ▼          │
   │      hardware      │
   │         │          │
   └───▶ protocol       │
             │          │
             ▼          │
           spec ◀───────┘
          events
          common
```

- `server` never imports `agent` or `engine`; it talks to agents over HTTP only.
- `agent` never imports `engine`; it launches the runner as a subprocess.
- `spec`, `events` and `common` import nothing above them. With `protocol` (the agent wire models) they are the shared contract.

### 5.3 Module responsibilities

| Module | Responsibility |
| --- | --- |
| `spec` | Pydantic models of the job spec, field metadata for UI help, JSON Schema export, validation rules, version migrations |
| `events` | Event types, `events.jsonl` writer and tailer, run state reducer |
| `protocol` | Wire models shared by the agent and the control plane |
| `hardware` | Hardware probes (NVML, ROCm SMI, Metal, psutil), feature detection, memory and throughput estimator, configuration advisor |
| `engine.models` | Model and tokenizer loading, quantization, adapter attachment, from-config initialization |
| `engine.data` | Format readers, schema mappers, chat templating, packing, splitting, hashing |
| `engine.objectives` | One module per objective (`pretrain`, `sft`, `dpo`, `orpo`, `kto`, …) mapping the spec to a trainer |
| `engine.callbacks` | Event emission, checkpoint retention, early stopping, failure diagnosis |
| `engine.export` | Adapter save, merge, GGUF conversion, model card |
| `agent.api` | Agent HTTP endpoints |
| `agent.registry` | Tracks runs in the runs directory, reconciles process exits, adopts orphaned runners |
| `agent.launchers` | `local`, `slurm`, `pbs`, `kubernetes`: build and submit the launch command, query status, cancel |
| `agent.environments` | Managed `uv` environments with the correct PyTorch build per accelerator |
| `server.api` | Versioned REST and WebSocket routers (`/api/v1`) |
| `server.domain` | Entities and services: projects, datasets, models, runs, presets, targets |
| `server.db` | SQLAlchemy models, repositories, Alembic migrations |
| `server.connectors` | Reach agents: `local` (spawn), `ssh` (tunnel + bootstrap) |
| `server.auth` | Session tokens (desktop); users, roles, OIDC/SAML/LDAP (server mode) |
| `cli` | `nebulith validate`, `run`, `hw`, `serve`, `agent`, `export` |

### 5.4 Extension points

Plugins register through Python entry points, so third parties extend Nebulith without forking:

| Entry-point group | Extends |
| --- | --- |
| `nebulith.objectives` | Training objectives |
| `nebulith.launchers` | Compute target types |
| `nebulith.data_formats` | Dataset readers |
| `nebulith.exporters` | Export formats |
| `nebulith.trackers` | Experiment trackers |

---

## 6. Data Architecture

### 6.1 Metadata entities

| Entity | Key fields |
| --- | --- |
| `Project` | id, name, description, created_at |
| `Target` | id, name, kind (local/ssh/slurm/pbs/k8s), connection settings, last hardware snapshot |
| `Dataset` / `DatasetVersion` | id, project, location on target, schema, column mapping, content hash, row and token statistics |
| `ModelRef` | id, source (local/hf/config), location, revision, architecture, parameter count, license |
| `Preset` | id, name, partial job spec |
| `Run` | id, project, target, status, submitted spec, resolved spec, environment lock, hardware snapshot, timings, last event seq, parent run |
| `Checkpoint` | id, run, step, metrics, path on target, retained |
| `Artifact` | id, run, kind (adapter/merged/gguf/card), path on target, size, checksum |
| `User`, `Role`, `AuditEvent` | Server mode only |

Large binaries (datasets, weights, checkpoints) are **never** stored in the database or copied to the control plane. The database stores their location on the target and a checksum.

### 6.2 Filesystem layout on a target

```text
~/.nebulith/                      overridable by NEBULITH_HOME
├── agent/                        agent installation
├── envs/<lock-hash>/             managed training environments
├── cache/huggingface/            model and dataset cache (HF_HOME)
└── runs/<run-id>/
    ├── spec.yaml                 resolved job spec
    ├── environment.lock          exact package versions
    ├── hardware.json             hardware snapshot
    ├── events.jsonl              event log
    ├── logs/                     raw stdout/stderr per rank
    ├── checkpoints/step-<n>/
    └── artifacts/
```

---

## 7. Technology Stack

Selection criteria, in order: **security, correctness, performance, maintainability, ecosystem maturity**.

### 7.1 Backend (control plane, agent, runner)

| Concern | Choice | Reason |
| --- | --- | --- |
| Language | Python 3.12 | The ML ecosystem is Python; one language across control plane, agent and runner. 3.12 has the widest wheel support across PyTorch, bitsandbytes and DeepSpeed |
| Web framework | FastAPI + Uvicorn | Async, among the fastest Python frameworks, typed, generates OpenAPI automatically |
| Validation | Pydantic v2 (strict mode, `extra="forbid"`) | Rust-backed validation core; one model definition gives runtime validation, JSON Schema and UI metadata |
| Serialization | orjson | Fastest JSON encoder for event streams |
| Database | SQLAlchemy 2 (async) + Alembic; SQLite WAL / PostgreSQL | One code path for both deployment modes; versioned migrations |
| SSH | asyncssh | Pure-Python, async, maintained, supports tunnels and agent forwarding |
| YAML | ruamel.yaml | Round-trips user comments and formatting in job specs |
| CLI | Typer | Typed and consistent with the Pydantic models |
| Logging | structlog (JSON) | Structured, machine-parseable logs |
| Secrets | keyring (desktop), encrypted store (server) | OS keychain; secrets never in specs or logs |
| Hardware | nvidia-ml-py, psutil | Official NVML bindings; cross-platform system info |

### 7.2 Training engine

| Concern | Choice |
| --- | --- |
| Framework | PyTorch |
| Models | Hugging Face Transformers |
| Objectives | TRL (SFT, DPO, ORPO, KTO, reward modeling, GRPO); Transformers `Trainer` for pretraining |
| Adapters | PEFT (LoRA, DoRA, rsLoRA, IA3) |
| Quantization | bitsandbytes (4-bit NF4, 8-bit) |
| Distribution | Accelerate driving DDP, FSDP2, DeepSpeed ZeRO |
| Data | Hugging Face Datasets (Arrow, memory-mapped, streaming) |
| Speed | Flash Attention 2 / SDPA, Liger kernels, sequence packing, fused optimizers; Unsloth as an optional single-GPU plugin |
| Apple Silicon | MLX adapter (later release) |
| Export | safetensors, llama.cpp conversion for GGUF |

### 7.3 Frontend

| Concern | Choice | Reason |
| --- | --- | --- |
| Language | TypeScript (strict) | Type safety end to end |
| Framework | React 19 + Vite | Mature ecosystem, fast builds |
| Routing / server state | TanStack Router, TanStack Query | Type-safe routes; caching and retries for API data |
| Client state | Zustand | Small and explicit |
| Components | In-house components on native elements + Tailwind CSS ([ADR-0009](adr/0009-schema-driven-ui.md)) | Accessible, owned as source code (USE-3); Radix added when a primitive needs it |
| Forms | Renderer driven by the job spec JSON Schema; server-side validation ([ADR-0009](adr/0009-schema-driven-ui.md)) | One source of truth for fields and rules |
| API client | openapi-typescript + openapi-fetch | Generated from the FastAPI OpenAPI spec, so the frontend and backend cannot drift |
| Live charts | uPlot | Renders hundreds of thousands of points smoothly |
| Logs | TanStack Virtual | Virtualized rendering for very large logs |
| YAML editor | Plain editor with server validation; Monaco + monaco-yaml planned for CFG-13 | Schema-aware completion later |

### 7.4 Desktop shell

| Concern | Choice | Reason |
| --- | --- | --- |
| Shell | Tauri 2 | ~10 MB shell vs. ~150 MB for Electron; Rust core; capability-based permission model limits what the webview can do |
| Python runtime | python-build-standalone, provisioned with uv | Relocatable Python; no system Python required |

### 7.5 Tooling

| Concern | Python | TypeScript |
| --- | --- | --- |
| Package manager | uv (with `uv.lock`) | pnpm (with `pnpm-lock.yaml`) |
| Lint and format | Ruff | Biome |
| Type checking | Pyright (strict) | `tsc --noEmit` |
| Tests | pytest, pytest-asyncio, Hypothesis | Vitest, Testing Library, Playwright |
| Architecture rules | import-linter | Biome `noRestrictedImports` per feature folder |
| Supply chain | pip-audit, Dependabot, SBOM | pnpm audit, Dependabot |

---

## 8. Security Architecture

| Threat | Control |
| --- | --- |
| Other local processes calling the API | Loopback binding, random port, per-session bearer token |
| Network exposure of compute targets | Agents bind to loopback; access only through SSH tunnels |
| Malicious model code | `trust_remote_code` off by default; per-model confirmation (MOD-8) |
| Malicious pickle weights | Prefer safetensors; `torch.load(weights_only=True)`; warning on `.bin` files |
| Command injection in launchers | Commands built as argument lists, never shell strings; Slurm scripts rendered from escaped templates |
| Credential leaks | OS keychain; spec references secrets as `${secret:name}`; log redaction filter |
| Path traversal in file APIs | Agent file access restricted to `NEBULITH_HOME` and registered dataset roots |
| Webview compromise | Tauri capabilities allow only required commands; strict Content Security Policy |
| Supply-chain attacks | Lockfiles, hash-pinned installs, dependency audits in CI, signed releases with SBOM |
| Server-mode web attacks | OWASP ASVS L2: CSRF protection, secure cookies, rate limiting, RBAC checks in the domain layer |

---

## 9. Deployment Views

### 9.1 Desktop (personal, MVP)

One installer contains the Tauri shell, the web UI build and the Nebulith wheel. On first run it provisions Python and the training environment matched to the detected GPU and driver.

### 9.2 Server (team / institution, v0.3)

```text
Browser ──HTTPS──▶ Reverse proxy (TLS) ──▶ Control plane container ──▶ PostgreSQL
                                                   │
                                                   └──SSH──▶ Agents on GPU servers / HPC login nodes
```

Distributed as an OCI image and a Helm chart. The control plane serves the web UI as static files.

### 9.3 Air-gapped

An offline bundle contains the installer, agent wheel and a wheelhouse of engine dependencies for each supported CUDA/ROCm version. Models and datasets are loaded from local paths.

---

## 10. Cross-Cutting Concerns

| Concern | Approach |
| --- | --- |
| Configuration | `pydantic-settings`; precedence: CLI flags > environment variables (`NEBULITH_*`) > config file > defaults |
| Errors | Domain exceptions map to RFC 9457 `application/problem+json` responses with a stable error code |
| API versioning | URL prefix `/api/v1`; additive changes only within a major version |
| Job spec versioning | `apiVersion` field; migrations upgrade older specs on load (MNT-5) |
| Observability | Structured logs; `/healthz` and `/readyz` endpoints; optional Prometheus metrics in server mode |
| Time | UTC everywhere; ISO 8601 on the wire |
| Identifiers | UUIDv7 (time-ordered) |
| Internationalization | UI strings externalized from the start |

---

## 11. Repository Structure

```text
nebulith/
├── apps/
│   ├── desktop/                     Tauri shell
│   │   └── src-tauri/
│   │       ├── src/                 Rust: sidecar supervision, keychain commands
│   │       ├── capabilities/
│   │       └── tauri.conf.json
│   └── web/                         React UI
│       ├── src/
│       │   ├── app/                 router, providers, layout
│       │   ├── features/            projects, datasets, models, runs, targets, settings
│       │   ├── components/ui/       design system
│       │   ├── lib/api/             generated API client
│       │   └── lib/spec/            generated job spec types and schemas
│       └── tests/
├── packages/
│   └── nebulith/                    Python distribution
│       ├── src/nebulith/
│       │   ├── spec/
│       │   ├── events/
│       │   ├── common/
│       │   ├── hardware/
│       │   ├── engine/
│       │   │   ├── models/
│       │   │   ├── data/
│       │   │   ├── objectives/
│       │   │   ├── callbacks/
│       │   │   └── export/
│       │   ├── agent/
│       │   │   ├── api/
│       │   │   ├── launchers/
│       │   │   └── environments/
│       │   ├── server/
│       │   │   ├── api/v1/
│       │   │   ├── domain/
│       │   │   ├── db/migrations/
│       │   │   ├── connectors/
│       │   │   └── auth/
│       │   └── cli/
│       ├── tests/
│       │   ├── unit/
│       │   ├── integration/
│       │   └── e2e/
│       └── pyproject.toml
├── examples/
│   ├── specs/                       sample job specs
│   └── datasets/                    tiny sample datasets
├── deploy/
│   ├── docker/
│   └── helm/
├── docs/
│   ├── 01-requirements/
│   ├── 02-design/
│   │   └── adr/
│   ├── 03-testing/
│   └── 04-deployment/
├── scripts/                         dev automation (codegen, release)
├── .github/workflows/
├── package.json                     JS workspace root
├── pnpm-workspace.yaml
├── pyproject.toml                   uv workspace root
├── LICENSE
├── README.md
├── CONTRIBUTING.md
├── SECURITY.md
└── CHANGELOG.md
```

---

## 12. Testing Strategy

| Level | Scope | Runs on |
| --- | --- | --- |
| Unit | Spec validation, estimator math, mappers, launch-command builders, domain services | Every commit, CPU |
| Integration | API ↔ database, control plane ↔ agent over a real loopback connection, Slurm script rendering | Every commit, CPU |
| Engine smoke | Train a tiny randomly initialized model for a few steps on CPU for each objective | Every commit, CPU |
| GPU | QLoRA, bf16, Flash Attention, memory estimator accuracy against measured peak | Developer RTX 4060 (local) and self-hosted runner later |
| Remote | SSH target against WSL2 Ubuntu / a container with sshd; Slurm against a containerized Slurm cluster | Nightly |
| UI | Component tests (Vitest), end-to-end flows (Playwright) against a real backend | Every commit |

Test markers: `gpu`, `slow`, `remote`. Default CI excludes `gpu`.

---

## 13. Architecture Decision Records

| ADR | Decision |
| --- | --- |
| [0001](adr/0001-monorepo.md) | Single monorepo for UI, desktop shell and Python |
| [0002](adr/0002-desktop-shell-tauri-react.md) | Web UI in React, desktop shell in Tauri |
| [0003](adr/0003-python-fastapi-backend.md) | Python + FastAPI for control plane and agent |
| [0004](adr/0004-wrap-existing-training-engines.md) | Wrap Hugging Face engines instead of a custom trainer |
| [0005](adr/0005-agent-and-event-log.md) | Agent on each target with a file-based event log |
| [0006](adr/0006-declarative-job-spec.md) | Declarative YAML job spec as the single source of truth |
| [0007](adr/0007-apache-2-license.md) | Apache License 2.0 |
| [0008](adr/0008-agent-transport-and-protocol.md) | HTTP long-polling between control plane and agent; shared protocol package |
| [0009](adr/0009-schema-driven-ui.md) | Schema-driven job spec form; the server is the validation authority |
