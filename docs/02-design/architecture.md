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

1. The control plane opens an SSH connection with asyncssh: key or agent auth, and host keys checked against `~/.ssh/known_hosts` and Nebulith's own `known_hosts`. An unknown key waits for the user to confirm its fingerprint; a changed key is refused.
2. If the agent environment for this Nebulith version is missing, it is bootstrapped without root into `~/.nebulith/agent/<version>`: uv (installed if absent), Python 3.12 and the wheel uploaded over the SSH session.
3. A live agent that accepts the target's token is reused. Otherwise the agent is started detached, bound to `127.0.0.1` on the target, with its token read from a mode-600 file. Its port is forwarded through the SSH connection.
4. All traffic travels inside SSH. No ports are opened on the target (SEC-4).
5. Each target has a connection task that checks the agent every 30 s and reconnects with backoff. Runs continue on the target while the link is down ([ADR-0014](adr/0014-remote-targets-over-ssh.md)).

On Slurm the agent runs on the login node and submits `job.sbatch`, rendered from the spec with every value quoted. Runners on compute nodes write events to the run directory on the shared filesystem; the agent tails them and polls `squeue` and `sacct` at most every 10 s. Multi-node runs start `torch.distributed.run` on each node through `srun`, with the c10d rendezvous on the first node. The script asks for `USR1` two minutes before the time limit, has the runner checkpoint, and requeues the job ([ADR-0015](adr/0015-batch-schedulers-containers-and-auto-resume.md)).

PBS works the same way with a `qsub` script, `pbsdsh` for multi-node runs and `qstat -x -f` for polling. On Kubernetes the agent creates one Job per attempt, or a Kubeflow PyTorchJob for several nodes, from the spec's container image, with the run directory on a shared PersistentVolumeClaim, and polls it with `kubectl`. On both, restarts are new attempts submitted by the agent ([ADR-0021](adr/0021-pbs-and-kubernetes-launchers.md)).

The control plane queues runs per target and hands them to the agent while the target has a free slot: one by default, `--max-concurrent-runs` for `local` and `max_concurrent_runs` for SSH targets. Higher priority goes first, then the earlier submission. It dispatches on submission, when a run pauses or ends, and every 5 s ([ADR-0016](adr/0016-run-queue-and-time-estimates.md)).

### 4.3 Event log protocol

Every run directory contains an append-only `events.jsonl`, written by rank 0 of the runner:

```json
{"seq": 1842, "ts": "2026-12-06T10:21:07.412Z", "type": "metric", "step": 600, "data": {"loss": 1.284, "lr": 1.9e-4, "grad_norm": 0.71, "tokens_per_s": 5120}}
```

| Event type | Emitted when |
| --- | --- |
| `run.started` / `run.finished` / `run.failed` / `run.cancelled` | Lifecycle transitions, with exit reason |
| `run.paused` / `run.resumed` | The runner stopped after saving a checkpoint; the agent relaunched it from that checkpoint ([ADR-0011](adr/0011-run-control-lineage-and-playground.md)) |
| `run.restarting` | The run stopped early (preemption, time limit, node failure, a transient error) and continues from its latest checkpoint as the same run ([ADR-0015](adr/0015-batch-schedulers-containers-and-auto-resume.md)) |
| `run.provenance` | Once per run, after loading the model and data: seeds, dataset hashes, model commit or fingerprint, software versions and hardware ([ADR-0012](adr/0012-projects-presets-and-provenance.md)) |
| `metric` | Every logging step (training and evaluation) |
| `system` | Per-GPU utilization, memory, temperature and power plus host CPU and memory, every `tracking.system_metrics_every` seconds |
| `log` | Captured stdout/stderr line |
| `checkpoint.saved` / `checkpoint.deleted` | Checkpoint lifecycle |
| `artifact.created` | Weights, an export, a package (`gguf`, `ollama`, `vllm`), evaluation answers (`evaluation`) or a Hub upload (`hub`, with the repository URL as `path`) finished |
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
    paused --> running: resume from the pause checkpoint
    paused --> cancelled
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
   ┌───────────┼───────────┐
   ▼           ▼           ▼
 server      agent       engine
   │           │           │
   │  inspection·playground │
   │        provision       │
   │           │           │
   │        hardware       │
   │           │           │
   └───▶ protocol · data ◀─┘
               │
               ▼
         spec · events
             common
```

- `server` never imports `agent`, `engine`, `inspection`, `playground` or `data`; it talks to agents over HTTP only.
- `agent` never imports `engine`; it launches the runner as a subprocess.
- `data` holds the row conversions and tokenizer loading that both training and inspection use, so a preview cannot differ from what the trainer receives ([ADR-0010](adr/0010-inspection-on-the-agent.md)).
- `spec`, `events` and `common` import nothing above them. With `protocol` (the agent wire models) they are the shared contract.

### 5.3 Module responsibilities

| Module | Responsibility |
| --- | --- |
| `spec` | Pydantic models of the job spec, field metadata for UI help, JSON Schema export, validation rules, version migrations |
| `events` | Event types, `events.jsonl` writer and tailer, run state reducer |
| `protocol` | Wire models shared by the agent and the control plane |
| `data` | Text extraction from PDF, DOCX, HTML and Markdown documents, column mapping and schema detection, row conversions (ShareGPT, instruction, completion-only split, labels), tokenizer and chat template loading, dataset hashes and model fingerprints |
| `inspection` | Directory listing, streaming sample readers, dataset reports (columns, findings, token lengths, rendered samples), model reports (metadata, exact parameters, trainability); run in a worker process |
| `playground` | Text generation for side-by-side comparison in one worker process: model cache (base plus named LoRA adapters), streaming, cancellation ([ADR-0011](adr/0011-run-control-lineage-and-playground.md)) |
| `provision` | Training engine status from package metadata, the PyTorch build matching a hardware snapshot, and the install plan (PyTorch from its variant index, then the other engine packages, optionally offline or pinned by constraints) ([ADR-0013](adr/0013-windows-installer-and-engine-provisioning.md)) |
| `hardware` | Hardware probes (NVML, ROCm SMI, Metal, psutil), feature detection, memory and throughput estimator, configuration advisor |
| `engine.models` | Model and tokenizer loading, quantization, adapter attachment, from-config initialization |
| `engine.data` | Dataset loading, mixing, splitting and deduplication on top of `data` |
| `engine.objectives` | One module per objective (`pretrain`, `sft`, `dpo`, `orpo`, `kto`, …) mapping the spec to a trainer |
| `engine.callbacks` | Event emission, checkpoint retention, early stopping, pause requests, failure diagnosis |
| `engine.monitor` | Samples GPU, CPU and memory into `system` events while the runner works |
| `engine.provenance` | Hashes datasets and checks pinned hashes before loading, resolves Hub commits, records the provenance of a run |
| `engine.export` | Adapter save, merge, GGUF conversion, Ollama and vLLM packages, model card, Hub upload, in dependency order |
| `engine.evaluation` | Evaluation sets: greedy generation with the trained model, scored by `engine.scoring` (exact match, BLEU, ROUGE-L, regex) |
| `agent.api` | Agent HTTP endpoints |
| `agent.engine` | Runs `nebulith engine install` in the background, reports its state and log, and blocks runs and installs from overlapping |
| `agent.registry` | Tracks runs in the runs directory, reconciles process exits, adopts orphaned runners, pauses and resumes runs, lists retained checkpoints |
| `agent.launchers` | `local`, `slurm`, `pbs` and `kubernetes` behind one interface: build the runner command, wrap it for Apptainer or Docker, submit, poll, cancel and adopt |
| `agent.environments` | Managed `uv` environments with the correct PyTorch build per accelerator |
| `server.api` | Versioned REST and WebSocket routers (`/api/v1`) |
| `server.runs`, `server.projects`, `server.presets` | Run lifecycle and monitoring, reproduction from provenance; projects with datasets and models derived from their runs; stored presets |
| `server.db` | SQLAlchemy models, repositories, Alembic migrations |
| `server.targets` | Built-in and stored targets, one reconnecting connection task each, host-key trust |
| `server.connectors` | Reach agents: `local` (spawn), `ssh` (bootstrap over SSH, then a tunnel); the Nebulith wheel to install remotely |
| `server.auth`, `server.sessions` | Who is calling: the session token (single-user mode), session cookies with CSRF tokens, and API tokens; sign-in throttling. OIDC/SAML/LDAP later |
| `server.access`, `server.accounts` | Principals, instance and project roles, visibility of personal and project items, target sharing and data roots; users, groups, project members and passwords (scrypt) |
| `server.audit` | Append-only, hash-chained audit log with verification; serialized across processes on PostgreSQL |
| `server.sso` | Single sign-on: provider configuration, OIDC (PKCE, JWKS), SAML 2.0 service provider (signxml), LDAP search-then-bind; single-use, browser-bound sign-in requests |
| `cli` | `nebulith validate`, `run`, `hw`, `serve`, `agent`, `export`, `users` |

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
| `Project` | name, description, created_at; runs and presets refer to it by name |
| `Target` | id, name, kind (local/ssh/slurm/pbs/k8s), connection settings, last hardware snapshot |
| `Dataset` / `DatasetVersion` | id, project, location on target, schema, column mapping, content hash, row and token statistics |
| `ModelRef` | id, source (local/hf/config), location, revision, architecture, parameter count, license |
| `Preset` | id, name, description, project (or shared), job spec as YAML text, timestamps |
| `Run` | id, project, target, status, resolved spec, timings, last event seq, parent run and relation; provenance and hardware come from its stored events |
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
    ├── provenance.json           dataset hashes, model commit, software versions
    ├── events.jsonl              event log
    ├── logs/                     raw stdout/stderr per rank
    ├── pause.request             present while a pause is pending
    ├── preempt.request           the scheduler's time limit is near; checkpoint and restart
    ├── restart.request           the runner asked to be started again (exit code 75)
    ├── cancel.request            a cancel came from Nebulith, not from the scheduler
    ├── job.sbatch, slurm.json    batch script and job record of a Slurm or PBS run
    ├── job.node.sh, pbs.out      per-node script and scheduler output of a multi-node PBS run
    ├── kubernetes.json           Job or PyTorchJob manifest of the current attempt
    ├── checkpoints/checkpoint-<n>/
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
| Malicious model code | `trust_remote_code` and `hub_kernels` off by default; the UI asks for confirmation naming the model (MOD-8); tokenizers load in an isolated inspection worker |
| Malicious pickle weights | Prefer safetensors; `torch.load(weights_only=True)`; warning on `.bin` files |
| Command injection in launchers | Commands built as argument lists, never shell strings; Slurm and PBS scripts rendered from escaped templates; Kubernetes manifests built as data, never parsed by a shell |
| Credential leaks | OS keychain; spec references secrets as `${secret:name}`; log redaction filter |
| Path traversal in file APIs | Desktop: browsing and inspection reach what the agent's OS user can read, like the runner, behind the session token. In multi-user mode only admins and members of the target's groups reach them, limited to the target's data roots for non-admins ([ADR-0010](adr/0010-inspection-on-the-agent.md), [ADR-0019](adr/0019-server-mode-accounts-roles-and-audit.md)) |
| Arbitrary weights in the playground | Generation loads only the run's own base model and the checkpoint or export directories the agent lists for that run, with the run's remote-code consent |
| Webview compromise | Tauri capabilities allow only required commands; strict Content Security Policy |
| Supply-chain attacks | Lockfiles, hash-pinned installs, dependency audits in CI, signed releases with SBOM |
| Server-mode web attacks | OWASP ASVS L2: `__Host-` cookies (`HttpOnly`, `Secure`, `SameSite=Strict`), CSRF tokens, origin checks on WebSockets, sign-in throttling, hashed tokens, role checks on every route, hidden resources answering `404` ([ADR-0019](adr/0019-server-mode-accounts-roles-and-audit.md)) |

---

## 9. Deployment Views

### 9.1 Desktop (personal, MVP)

The Windows installer contains three parts ([ADR-0013](adr/0013-windows-installer-and-engine-provisioning.md)):

- the Tauri shell;
- the web UI build;
- a relocatable CPython 3.12 with `nebulith[server]` installed, `uv`, and the engine constraints locked for the release.

```text
<install dir>/runtime/python/         bundled Python with Nebulith and its server extra
<install dir>/runtime/uv.exe          installs the training engine
<install dir>/runtime/engine-constraints.txt
%LOCALAPPDATA%/dev.nebulith.desktop/env/    per-user environment (--system-site-packages)
%LOCALAPPDATA%/dev.nebulith.desktop/control-plane.log
```

1. **First start.** The shell creates the per-user environment and starts `nebulith serve` from it.
2. **Engine install.** The engine is PyTorch and the training libraries. It is installed into that environment when the user asks, from the Targets page or with `nebulith engine install`. The PyTorch build is matched to the detected GPU and driver.
3. **Upgrades.** An upgrade that changes the bundled runtime makes the shell recreate the environment, and the engine is installed again. Downloads come from the uv cache when it still holds them.

### 9.2 Server (team / institution, v0.3)

```text
Browser ──HTTPS──▶ Reverse proxy (TLS) ──▶ Control plane container ──▶ PostgreSQL
                                                   │
                                                   └──SSH──▶ Agents on GPU servers / HPC login nodes
```

Distributed as an OCI image and a Helm chart. The control plane serves the web UI as static files.

### 9.3 Air-gapped

An offline bundle contains the installer, the agent wheel, and a wheelhouse of engine dependencies for each supported CUDA or ROCm version. `nebulith engine install --wheelhouse DIR` installs from such a wheelhouse without network access. Models and datasets are loaded from local paths.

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
│       │   ├── plugins/             public plugin SDK, torchtitan and Megatron-LM adapters,
│       │   │                        Lambda Cloud provider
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
│       │   │   ├── cloud.py         cloud targets: instances, ledger, idle stop
│       │   │   └── auth/
│       │   └── cli/
│       ├── tests/
│       │   ├── unit/
│       │   ├── integration/
│       │   └── e2e/
│       └── pyproject.toml
├── examples/
│   ├── specs/                       sample job specs
│   ├── datasets/                    tiny sample datasets
│   ├── rewards/                     sample reward functions for online RL
│   └── plugins/                     an example plugin package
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
| Remote | SSH target through an asyncssh test server whose commands run in bash, or in WSL2 Ubuntu on Windows (`NEBULITH_TEST_REMOTE=1`); Slurm against a containerized Slurm cluster | Nightly |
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
| [0010](adr/0010-inspection-on-the-agent.md) | Datasets and models are inspected on the agent, in a worker process, with the training code |
| [0011](adr/0011-run-control-lineage-and-playground.md) | Pause and resume within a run, linked runs, runner-sampled system metrics, playground worker on the agent |
| [0012](adr/0012-projects-presets-and-provenance.md) | Projects named in the spec, presets as stored specs, provenance recorded by the runner, reproduction by pinning |
| [0013](adr/0013-windows-installer-and-engine-provisioning.md) | Windows installers with a bundled Python, a per-user environment, the training engine installed on request and matched to the hardware, and a release script with checksums and SBOMs |
| [0014](adr/0014-remote-targets-over-ssh.md) | Remote targets over SSH: stored targets, confirmed host keys, agent bootstrapped into a managed environment |
| [0015](adr/0015-batch-schedulers-containers-and-auto-resume.md) | Slurm batch scripts, Apptainer and Docker wrappers, automatic resume as a restart event, sharded FSDP checkpoints |
| [0016](adr/0016-run-queue-and-time-estimates.md) | Per-target run queue with priorities and slots in the control plane, FLOP-based speed estimates refined by the measured step rate, run comparison, optional trackers |
| [0017](adr/0017-evaluation-sets-and-model-packaging.md) | Evaluation sets scored in pure Python after training, exports ordered by dependency, GGUF through llama.cpp, Ollama and vLLM packages, model cards, opt-in Hub upload |
| [0018](adr/0018-model-registry-and-document-corpora.md) | Model registry with versions, lineage and tags in the control plane; documents as a dataset format with pure-Python extraction plus pypdf |
| [0020](adr/0020-single-sign-on-postgresql-and-server-deployment.md) | OIDC, SAML and LDAP sign-in with linked identities and mapped roles and groups; PostgreSQL through asyncpg; hash-pinned OCI image and a hardened single-replica Helm chart |
| [0022](adr/0022-seq2seq-scratch-models-tokenizers-and-streaming.md) | `model.architecture` for seq2seq models, configuration overrides, tokenizers trained by the runner, streamed and sharded remote datasets |
| [0023](adr/0023-benchmarks-sweeps-and-openai-compatible-serving.md) | lm-evaluation-harness benchmarks after training, offline-capable; grid and random sweeps expanded into ordinary runs; `nebulith serve-model` OpenAI-compatible endpoint |
| [0024](adr/0024-lineage-bundles-notifications-and-pii.md) | Lineage graph derived from provenance, checkpoint, export and registry records; project bundles of records without weights; browser and SMTP notifications; pattern-based PII redaction |
| [0025](adr/0025-quotas-on-gpu-hours-concurrent-runs-and-storage.md) | Quotas per user or group on concurrent runs, monthly GPU hours (a ledger of active intervals) and storage measured by the agent; enforced at submission, dispatch and resume, never by stopping runs; freeing space of finished runs |
| [0026](adr/0026-vision-language-models.md) | `architecture: vision` loads image-text-to-text models and their processor; images are paths in an optional `images` column of chat data, resolved against the dataset folder and never downloaded; SFT through TRL |
| [0027](adr/0027-reward-models-and-online-rl.md) | `reward` trains a one-output sequence classifier on preference pairs; `grpo` and `rloo` learn online from a `prompt` schema that keeps extra columns, with weighted length, format, match, reward-model and Python rewards; PPO is not offered because TRL removed it |
| [0028](adr/0028-plugin-sdk-and-engine-adapters.md) | Public plugin SDK: entry point groups for engines, data loaders, exporters, trackers, schedulers and cloud providers, with typed options and checks at the agent and runner; torchtitan and Megatron-LM adapters run the engines' own entry points in-process under Nebulith's launchers |
| [0029](adr/0029-cloud-gpu-instances-through-provider-plugins.md) | Cloud targets: a provider plugin in the control plane starts one GPU instance per target when runs wait and stops it when idle; the agent is reached over SSH; an instance ledger bounds monthly hours, with a price ceiling and lost-instance handling |
| [0030](adr/0030-stability-promises-for-1x.md) | Stability for 1.x: the job spec `nebulith/v1`, the REST API `/api/v1`, plugin API 1, the CLI and server data change only compatibly; contract snapshots of 1.0 and a backward-compatibility check enforce it |
| [0031](adr/0031-audio-and-video-data.md) | Audio and video: `speech` and `multimodal` architectures, a `transcription` schema, `audio` and `videos` chat columns; Nebulith decodes media with soundfile, soxr and PyAV and batches them through the processor's chat template |
| [0021](adr/0021-pbs-and-kubernetes-launchers.md) | Scheduler as a tagged union; PBS scripts with pbsdsh for multi-node; Kubernetes Jobs and Kubeflow PyTorchJobs over shared claims; restarts owned by the agent |
| [0019](adr/0019-server-mode-accounts-roles-and-audit.md) | Single-user and multi-user modes behind one permission model; instance and project roles, groups, shared targets with data roots; cookie sessions with CSRF, API tokens; hash-chained audit log |
