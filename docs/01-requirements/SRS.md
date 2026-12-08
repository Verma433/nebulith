# Software Requirements Specification

| Field | Value |
| --- | --- |
| Product | Nebulith |
| Document | Software Requirements Specification (SRS) |
| Version | 0.3 (Draft) |
| Date | 2026-12-08 |
| Status | For review |

## Revision History

| Version | Date | Change |
| --- | --- | --- |
| 0.1 | 2026-12-05 | Initial draft |
| 0.2 | 2026-12-06 | Product named Nebulith; open decisions D-1 to D-5 resolved |
| 0.3 | 2026-12-08 | MOD-12 and MOD-13: audio and video data, planned for v1.1 |

---

## 1. Introduction

### 1.1 Purpose

This document defines the functional and non-functional requirements for a GUI-based platform that lets users train and fine-tune large language models on their own data, on their own infrastructure, without writing code.

### 1.2 Product Vision

> Full control over LLM training, without writing code, on any infrastructure the user owns.

The platform does **not** hide technical concepts. It exposes the full training configuration (method, precision, hyperparameters, distribution strategy) through validated forms. Users are expected to understand or look up what each parameter means. The platform removes the *engineering* burden (environment setup, scripting, distributed launch, checkpointing, monitoring, export), not the *decision-making*.

### 1.3 Scope

In scope:

- Fine-tuning, continued pretraining, preference alignment and pretraining from scratch of transformer language models.
- Execution on local machines, remote servers, HPC clusters and cloud instances.
- Dataset ingestion, validation, mapping and preprocessing.
- Hardware discovery and resource estimation (advisory only).
- Run monitoring, checkpointing, evaluation, export and local inference for testing.

Out of scope: see [Section 8](#8-out-of-scope).

### 1.4 Definitions

| Term | Meaning |
| --- | --- |
| Base model | A pretrained model supplied by the user (local path or hub ID) |
| Run | One execution of a training job |
| Job spec | A declarative, versioned file (YAML) that fully describes a run |
| Compute target | A place where a run executes: local, SSH host, Slurm/PBS cluster, Kubernetes, cloud VM |
| Agent | A lightweight process on the compute target that executes job specs and reports back |
| Control plane | The GUI and backend that author, submit and observe runs |
| PEFT | Parameter-efficient fine-tuning (LoRA, QLoRA, DoRA, etc.) |
| Air-gapped | A system with no internet access |

### 1.5 References

- IEEE 29148-2018: Requirements engineering
- Hugging Face Transformers, PEFT, TRL, Accelerate documentation
- PyTorch FSDP, DeepSpeed documentation
- Slurm and PBS Pro workload manager documentation

---

## 2. Overall Description

### 2.1 Product Perspective

The platform is an orchestration layer on top of proven open-source training engines. It does not reimplement training algorithms. It has three logical parts:

```text
┌──────────────────────────┐      job spec       ┌──────────────────────────┐
│      Control Plane        │ ─────────────────▶  │     Compute Target        │
│  GUI · API · Job Store    │                     │  Agent · Training Engine  │
│  Config · Validation      │ ◀─────────────────  │  GPUs · Storage           │
└──────────────────────────┘   metrics · logs    └──────────────────────────┘
                                 artifacts
```

The control plane and compute target may be the same machine (personal use) or separate (lab, university, enterprise).

### 2.2 User Classes and Personas

| Persona | Context | Primary needs |
| --- | --- | --- |
| **Research scientist** (national lab) | Air-gapped HPC, Slurm/PBS, hundreds of GPUs | Multi-node training, reproducibility, compliance, offline operation |
| **Academic** (professor, PhD student) | Shared university cluster, quotas, mixed GPU generations | Slurm submission, experiment tracking, teaching use |
| **Enterprise ML engineer** | Cloud or on-prem GPUs, team of users | Multi-user access, RBAC, audit, SSO, data governance |
| **Independent developer** | Single workstation, 8–24 GB GPU or Apple Silicon | Simple local runs, PEFT, low-memory methods, export to local runtimes |
| **Platform administrator** | Operates the server deployment | Installation, user management, compute target registration, quotas |

### 2.3 Operating Environment

| Component | Supported environments |
| --- | --- |
| Control plane (desktop) | Windows 10/11, macOS 13+, Ubuntu 22.04+ |
| Control plane (server) | Linux (container or native), accessed through a modern browser |
| Compute target | Linux x86_64/aarch64 (primary), Windows via WSL2, macOS (Apple Silicon) |
| Accelerators | NVIDIA CUDA (primary), AMD ROCm, Apple Metal (MPS/MLX), CPU (testing only) |

### 2.4 Design and Implementation Constraints

- **C-1** Training must run on established engines (PyTorch ecosystem). No custom training framework.
- **C-2** Every run must be fully described by a job spec. The GUI produces job specs; it is never the only way to run one.
- **C-3** The platform must operate with no internet access once dependencies and models are present.
- **C-4** No telemetry or outbound network calls unless the user explicitly enables them.
- **C-5** Third-party integrations (experiment trackers, model hubs, cloud APIs) are optional plugins.
- **C-6** Model support is bounded by the underlying engines. "Any model" means any architecture the selected engine can load.

### 2.5 Assumptions and Dependencies

- Users understand or can look up machine-learning terminology.
- Users hold the rights to their data and comply with the base model's license.
- Compute targets have compatible GPU drivers installed by their administrators.
- For HPC targets, users have scheduler accounts and allocations.

---

## 3. Functional Requirements

Priority uses MoSCoW: **M** Must, **S** Should, **C** Could. Release maps to [Section 9](#9-release-plan).

### 3.1 Model Management (MOD)

| ID | Requirement | Priority | Release |
| --- | --- | --- | --- |
| MOD-1 | Load a base model from a local directory path (safetensors, PyTorch `.bin`). | M | MVP |
| MOD-2 | Load a base model by Hugging Face Hub ID, with optional access token. | M | MVP |
| MOD-3 | Read and display model metadata: architecture, parameter count, context length, vocabulary size, dtype, license. | M | MVP |
| MOD-4 | Support decoder-only causal LMs from any architecture supported by Transformers. | M | MVP |
| MOD-5 | Support encoder-decoder (seq2seq) models. | S | v0.3 |
| MOD-6 | Support vision-language models. | C | v1.0 |
| MOD-7 | Initialize a model from a config file (architecture, layers, hidden size, heads) for pretraining from scratch. | S | v0.3 |
| MOD-8 | Allow models with custom code (`trust_remote_code`) only after explicit, per-model user confirmation with a security warning. | M | MVP |
| MOD-9 | Load and train a custom or user-supplied tokenizer. | S | v0.3 |
| MOD-10 | Maintain a local model registry with versions, lineage (base → fine-tuned) and tags. | S | v0.2 |
| MOD-11 | Detect formats that cannot be trained directly (GGUF, GPTQ/AWQ inference builds) and tell the user why. | M | MVP |
| MOD-12 | Support models that learn from audio: speech recognition (recordings with transcripts) and chat models that take audio. | S | v1.1 |
| MOD-13 | Support models that learn from video: chats with video clips, sampled to a configurable number of frames. | S | v1.1 |

### 3.2 Dataset Management (DAT)

| ID | Requirement | Priority | Release |
| --- | --- | --- | --- |
| DAT-1 | Import datasets in JSONL, JSON, CSV, TSV, Parquet, Arrow and plain text. | M | MVP |
| DAT-2 | Import Hugging Face datasets by ID or from a local `datasets` directory. | M | MVP |
| DAT-3 | Support dataset schemas: raw text, prompt–completion, instruction (Alpaca-style), chat messages (OpenAI/ShareGPT-style), preference (prompt/chosen/rejected). | M | MVP |
| DAT-4 | Provide a column-mapping UI that maps source fields to the selected schema. | M | MVP |
| DAT-5 | Validate datasets before training: schema, empty rows, encoding errors, token-length distribution, truncation impact. Show a report. | M | MVP |
| DAT-6 | Preview samples rendered exactly as the model will see them, with the chat template applied. | M | MVP |
| DAT-7 | Configure train/validation/test split by ratio, count, or separate files. | M | MVP |
| DAT-8 | Configure preprocessing: max sequence length, truncation side, sequence packing, deduplication, shuffling with seed. | M | MVP |
| DAT-9 | Support multiple datasets in one run with sampling weights. | S | v0.2 |
| DAT-10 | Extract text from PDF, DOCX, HTML and Markdown for continued pretraining corpora. | S | v0.2 |
| DAT-11 | Stream datasets larger than local memory or disk (sharded, remote). | S | v0.3 |
| DAT-12 | Optional PII detection and redaction pass. | C | v0.3 |
| DAT-13 | Record a content hash for every dataset version used in a run. | M | MVP |

### 3.3 Training Configuration (CFG)

| ID | Requirement | Priority | Release |
| --- | --- | --- | --- |
| CFG-1 | Training methods: full fine-tuning, LoRA, QLoRA, supervised fine-tuning (SFT), continued pretraining. | M | MVP |
| CFG-2 | Additional PEFT variants: DoRA, rsLoRA, IA3. | S | v0.2 |
| CFG-3 | Preference and alignment methods: DPO, ORPO, KTO, SimPO. | S | v0.2 |
| CFG-4 | Reward modeling and RL-based methods (PPO, GRPO). | C | v1.0 |
| CFG-5 | Pretraining from scratch. | S | v0.3 |
| CFG-6 | Expose all standard hyperparameters as editable fields: epochs, max steps, learning rate, scheduler, warmup, optimizer, weight decay, batch size, gradient accumulation, gradient clipping, seed, and method-specific parameters (e.g. LoRA rank, alpha, dropout, target modules). | M | MVP |
| CFG-7 | Precision options: fp32, fp16, bf16, fp8 (where supported); 4-bit/8-bit quantized loading for QLoRA. | M | MVP |
| CFG-8 | Memory options: gradient checkpointing, Flash Attention / SDPA selection, CPU offload. | M | MVP |
| CFG-9 | Each parameter has a one-line description, valid range, default and a link to upstream documentation. | M | MVP |
| CFG-10 | Validate the configuration before submission: type and range checks, incompatible combinations (e.g. fp8 on unsupported GPU), missing fields. | M | MVP |
| CFG-11 | Save, load, duplicate and share configurations as named presets. | M | MVP |
| CFG-12 | Import and export the full configuration as a YAML job spec. | M | MVP |
| CFG-13 | Advanced mode: raw YAML editor with schema validation alongside the form view. | S | v0.2 |
| CFG-14 | Define hyperparameter sweeps (grid, random) that expand into multiple runs. | C | v0.3 |

### 3.4 Hardware Discovery and Resource Advisor (HW)

| ID | Requirement | Priority | Release |
| --- | --- | --- | --- |
| HW-1 | Detect hardware on each compute target: GPU model, count, VRAM, compute capability, driver/runtime version, CPU, RAM, free disk, interconnect (NVLink, InfiniBand) where detectable. | M | MVP |
| HW-2 | Estimate peak memory per GPU for a given model, method, precision, batch size, sequence length and distribution strategy. | M | MVP |
| HW-3 | Estimate throughput and time to completion; refine the estimate after the first training steps. | S | v0.2 |
| HW-4 | Suggest configurations that fit the detected hardware (e.g. "enable QLoRA", "reduce batch size to 4", "use FSDP across 8 GPUs"). | M | MVP |
| HW-5 | Suggestions are **advisory only**. The user can always proceed with any configuration after acknowledging the warning. | M | MVP |
| HW-6 | Show feature availability per target (bf16, fp8, Flash Attention, bitsandbytes) based on hardware and installed software. | M | MVP |

### 3.5 Compute Targets and Execution (EXE)

| ID | Requirement | Priority | Release |
| --- | --- | --- | --- |
| EXE-1 | Run jobs on the local machine. | M | MVP |
| EXE-2 | Run jobs on a remote Linux host over SSH (key-based auth). | M | v0.2 |
| EXE-3 | Submit jobs to Slurm clusters: partition, account, QoS, nodes, GPUs per node, time limit, modules, container. | M | v0.2 |
| EXE-4 | Submit jobs to PBS Pro / Torque clusters. | S | v0.3 |
| EXE-5 | Submit jobs to Kubernetes (Job / PyTorchJob). | S | v0.3 |
| EXE-6 | Provision and run on cloud GPU instances through provider plugins. | C | v1.0 |
| EXE-7 | Single-GPU, multi-GPU (DDP, FSDP, DeepSpeed ZeRO 1/2/3) and multi-node distributed training. | M | MVP (single/multi-GPU), v0.2 (multi-node) |
| EXE-8 | Execution environment options per target: managed Python environment, existing Conda/venv, Apptainer/Singularity, Docker. | M | v0.2 |
| EXE-9 | Queue runs locally, with priority and concurrency limits per target. | S | v0.2 |
| EXE-10 | Pause, resume, cancel and restart runs. | M | MVP |
| EXE-11 | Automatically resume from the latest checkpoint after preemption, node failure or scheduler time limit. | M | v0.2 |
| EXE-12 | Provide a headless CLI that runs any job spec without the GUI (`<cli> run job.yaml`). | M | MVP |
| EXE-13 | Training data and model weights stay on the compute target. Only metrics, logs and small artifacts return to the control plane. | M | v0.2 |

### 3.6 Monitoring and Logging (MON)

| ID | Requirement | Priority | Release |
| --- | --- | --- | --- |
| MON-1 | Live metrics: training/validation loss, learning rate, gradient norm, tokens/s, samples/s, step and epoch progress, ETA. | M | MVP |
| MON-2 | Live system metrics per GPU: utilization, memory, temperature, power. | M | MVP |
| MON-3 | Live and archived stdout/stderr logs with search and download. | M | MVP |
| MON-4 | Translate common failures into clear messages with likely causes (OOM, NaN loss, NCCL timeout, driver mismatch). | M | MVP |
| MON-5 | Compare metrics across multiple runs on one chart. | S | v0.2 |
| MON-6 | Optional export to TensorBoard, MLflow, Weights & Biases (plugins, off by default). | S | v0.2 |
| MON-7 | Desktop and/or email notifications on completion or failure. | C | v0.3 |

### 3.7 Checkpointing (CKP)

| ID | Requirement | Priority | Release |
| --- | --- | --- | --- |
| CKP-1 | Save checkpoints by step interval, epoch or wall-clock time. | M | MVP |
| CKP-2 | Retention policy: keep last N, keep best by a chosen metric. | M | MVP |
| CKP-3 | Resume any run from any retained checkpoint, including with modified hyperparameters (creates a new linked run). | M | MVP |
| CKP-4 | Sharded checkpoints for distributed runs. | M | v0.2 |
| CKP-5 | Early stopping on a monitored metric. | S | v0.2 |

### 3.8 Evaluation (EVL)

| ID | Requirement | Priority | Release |
| --- | --- | --- | --- |
| EVL-1 | Report validation loss and perplexity. | M | MVP |
| EVL-2 | Run user-defined evaluation sets with metrics (exact match, BLEU/ROUGE, custom regex). | S | v0.2 |
| EVL-3 | Run standard benchmarks through an integrated evaluation harness (e.g. lm-evaluation-harness), offline-capable. | S | v0.3 |
| EVL-4 | Side-by-side playground comparing base model and one or more checkpoints on the same prompt. | M | MVP |
| EVL-5 | Generation settings exposed: temperature, top-p, top-k, max tokens, repetition penalty, system prompt. | M | MVP |

### 3.9 Export and Deployment (EXP)

| ID | Requirement | Priority | Release |
| --- | --- | --- | --- |
| EXP-1 | Export LoRA/PEFT adapters separately. | M | MVP |
| EXP-2 | Merge adapters into base weights and export as safetensors. | M | MVP |
| EXP-3 | Convert to GGUF with selectable quantization levels. | S | v0.2 |
| EXP-4 | Generate packages for local runtimes (Ollama Modelfile, vLLM-ready directory). | S | v0.2 |
| EXP-5 | Push to a Hugging Face Hub repository (public or private), opt-in. | C | v0.2 |
| EXP-6 | Generate a model card with base model, data summary, configuration, metrics and license. | S | v0.2 |
| EXP-7 | Serve a trained model through a local OpenAI-compatible API for testing. | C | v0.3 |

### 3.10 Projects, Reproducibility and Lineage (PRJ)

| ID | Requirement | Priority | Release |
| --- | --- | --- | --- |
| PRJ-1 | Organize work into projects containing datasets, configurations, runs and models. | M | MVP |
| PRJ-2 | Every run stores: job spec, resolved defaults, seed, dataset hashes, base model revision, software and library versions, hardware snapshot. | M | MVP |
| PRJ-3 | Re-run any past run exactly from its stored record. | M | MVP |
| PRJ-4 | Visual lineage graph: dataset → run → checkpoint → exported model. | S | v0.3 |
| PRJ-5 | Archive and import whole projects as a portable bundle. | S | v0.3 |

### 3.11 Users, Access and Administration (ADM)

Applies to the server deployment mode.

| ID | Requirement | Priority | Release |
| --- | --- | --- | --- |
| ADM-1 | Single-user desktop mode with no login. | M | MVP |
| ADM-2 | Multi-user server mode with local accounts. | M | v0.3 |
| ADM-3 | Role-based access control: admin, maintainer, user, viewer; per-project permissions. | M | v0.3 |
| ADM-4 | SSO via OIDC, SAML and LDAP/Active Directory. | S | v0.3 |
| ADM-5 | Immutable audit log of logins, job submissions, data access and exports. | M | v0.3 |
| ADM-6 | Per-user and per-group quotas on GPU hours, concurrent runs and storage. | S | v1.0 |
| ADM-7 | Administrators register compute targets and share them with groups. | M | v0.3 |

---

## 4. Non-Functional Requirements

### 4.1 Security and Privacy (SEC)

| ID | Requirement |
| --- | --- |
| SEC-1 | Fully functional offline/air-gapped, including installation from an offline bundle. |
| SEC-2 | No telemetry, analytics or update checks unless explicitly enabled. |
| SEC-3 | Credentials (SSH keys, hub tokens, cloud keys) stored in the OS keychain or an encrypted secret store; never written to logs or job specs. |
| SEC-4 | All control plane ↔ agent traffic encrypted (TLS or SSH tunnel) and mutually authenticated. |
| SEC-5 | Execution of remote model code requires explicit opt-in (see MOD-8). |
| SEC-6 | Server mode follows OWASP ASVS Level 2. |
| SEC-7 | Signed installers and release artifacts with published checksums and an SBOM. |

### 4.2 Performance (PRF)

| ID | Requirement |
| --- | --- |
| PRF-1 | Platform overhead on training throughput ≤ 3% compared with running the same engine directly. |
| PRF-2 | GUI stays responsive (< 100 ms interaction latency) during training; training never runs in the UI process. |
| PRF-3 | Live metrics reach the GUI within 5 seconds of being logged. |
| PRF-4 | Control plane handles at least 100 concurrent runs and 50 concurrent users in server mode. |

### 4.3 Scalability (SCL)

| ID | Requirement |
| --- | --- |
| SCL-1 | Same job spec scales from 1 GPU to multi-node clusters by changing only the resource section. |
| SCL-2 | No hard limit on model size, dataset size or GPU count imposed by the platform itself. |

### 4.4 Reliability (REL)

| ID | Requirement |
| --- | --- |
| REL-1 | A control plane crash or disconnect does not stop running jobs; state reconciles on reconnect. |
| REL-2 | Project and run metadata writes are transactional; no corruption on power loss. |
| REL-3 | Agents survive network interruptions and buffer metrics until reconnected. |

### 4.5 Usability (USE)

| ID | Requirement |
| --- | --- |
| USE-1 | Every parameter field has inline help (description, range, default, doc link). |
| USE-2 | Errors state what failed, the likely cause and a suggested action. |
| USE-3 | Light and dark themes; keyboard navigation; WCAG 2.1 AA contrast. |
| USE-4 | A first-time user can launch a local LoRA run on a sample dataset in under 10 minutes. |

### 4.6 Portability and Installation (POR)

| ID | Requirement |
| --- | --- |
| POR-1 | Desktop installers for Windows (MSI/EXE), macOS (DMG, signed and notarized), Linux (AppImage, DEB). |
| POR-2 | Server distribution as an OCI container image and a Helm chart. |
| POR-3 | Agent installable without root privileges, as needed on shared HPC systems. |
| POR-4 | Installer detects the GPU/driver and installs the matching PyTorch build automatically. |

### 4.7 Maintainability and Extensibility (MNT)

| ID | Requirement |
| --- | --- |
| MNT-1 | Layered architecture with clear boundaries: UI, API, domain, engine adapters, compute adapters. |
| MNT-2 | Plugin interfaces for training engines, compute targets, data loaders, exporters and trackers. |
| MNT-3 | Automated tests: ≥ 80% line coverage on domain and API layers; an end-to-end CI test that trains a tiny model. |
| MNT-4 | Static analysis and formatting enforced in CI (linters, type checkers). |
| MNT-5 | Job spec schema is versioned with automatic migration of older specs. |
| MNT-6 | Public API documented with OpenAPI. |

### 4.8 Compliance and Licensing (CMP)

| ID | Requirement |
| --- | --- |
| CMP-1 | Display the base model's license and flag restrictive terms before training and export. |
| CMP-2 | The platform's own license and all third-party licenses are listed in the application. |
| CMP-3 | Audit log and data-residency guarantees support institutional compliance reviews. |

---

## 5. External Interface Requirements

| Interface | Description |
| --- | --- |
| GUI | Desktop application and browser-based UI sharing one codebase |
| CLI | Headless command-line tool for running, validating and inspecting job specs |
| REST API | Versioned HTTP API used by the GUI, CLI and third-party automation |
| Event stream | WebSocket/SSE channel for live metrics and logs |
| Job spec | Versioned YAML schema, published as JSON Schema |
| Agent protocol | Authenticated channel between control plane and agents |
| Scheduler adapters | Slurm (`sbatch`/`squeue`/`scancel` or REST), PBS (`qsub`/`qstat`), Kubernetes API |
| Engine adapters | Transformers/TRL/PEFT/Accelerate (core); DeepSpeed, FSDP; MLX (Apple); large-scale engines (e.g. torchtitan, Megatron-based) as later plugins |

---

## 6. Support Matrix (Target for v1.0)

| Dimension | Supported |
| --- | --- |
| Model sources | Local path, Hugging Face Hub, model config (from scratch) |
| Weight formats | safetensors, PyTorch `.bin`, sharded checkpoints |
| Model types | Causal LM, seq2seq, vision-language |
| Methods | Full FT, LoRA, QLoRA, DoRA, SFT, continued pretraining, pretraining, DPO, ORPO, KTO, SimPO, reward modeling, PPO/GRPO |
| Data formats | JSONL, JSON, CSV, TSV, Parquet, Arrow, TXT, HF datasets, PDF/DOCX/HTML/MD (text extraction) |
| Data schemas | Raw text, prompt–completion, instruction, chat, preference |
| Precision | fp32, fp16, bf16, fp8, 8-bit, 4-bit (NF4) |
| Distribution | Single GPU, DDP, FSDP, DeepSpeed ZeRO 1/2/3, multi-node |
| Compute targets | Local, SSH, Slurm, PBS, Kubernetes, cloud |
| Accelerators | NVIDIA CUDA, AMD ROCm, Apple Metal, CPU |
| Export | Adapter, merged safetensors, GGUF, Ollama, vLLM, HF Hub |

---

## 7. Feasibility Assessment

### 7.1 Technical Feasibility

| Area | Assessment |
| --- | --- |
| Training engines | **Feasible.** Mature open-source engines already implement every listed method. The platform orchestrates them. |
| "Any model" support | **Feasible within limits.** Coverage equals what the engines support, which includes hundreds of architectures. Unsupported or custom architectures need `trust_remote_code` or a plugin. |
| Pretraining from scratch | **Feasible** for users with adequate compute (labs, enterprises). The platform does not limit it; cost and compute are the user's concern. |
| Memory estimation | **Feasible, approximate.** Analytic estimates are typically within 10–20%; refined by measurement during the first steps. |
| Multi-target execution | **Feasible, highest engineering effort.** Each scheduler and environment has its own edge cases. |
| Native Windows training | **Limited.** Several libraries (DeepSpeed, some quantization and attention kernels) have weak Windows support. WSL2 or a Linux target is the recommended path. |
| Packaging | **Hard.** GPU-specific PyTorch builds are multi-GB; solved by installing the engine on first run or per target, not inside the desktop installer. |

### 7.2 Key Risks

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Rapid churn in upstream libraries | Breakages on upgrade | Pin versions per release; adapter layer; nightly compatibility CI |
| Scope too large for the team | Delayed delivery | Strict phased releases; MVP limited to local execution |
| Hardware diversity | Untested combinations fail | Feature detection over assumptions; community-reported compatibility matrix |
| Security of remote code models | Code execution on lab systems | Opt-in with warnings; sandboxed execution option |
| Competing tools (LLaMA-Factory, Axolotl, H2O LLM Studio, Transformer Lab) | Reduced adoption | Differentiate on multi-target HPC/cloud execution, reproducible job specs, air-gapped and enterprise readiness |

### 7.3 Verdict

The product is technically feasible. The core value is orchestration, reproducibility and multi-environment execution, all built on proven engines. The main challenges are engineering scope and environment diversity, not unsolved research problems. A phased delivery starting with local execution is recommended.

---

## 8. Out of Scope

- Implementing new training algorithms or a custom deep-learning framework.
- Training closed or proprietary models (e.g. hosted API models) whose weights are not available.
- Managed hosting or a SaaS offering by the vendor.
- Production inference serving at scale (export to dedicated serving tools instead).
- Data labeling and annotation tooling beyond dataset review and editing.
- Automatic hyperparameter selection that overrides user choices.

---

## 9. Release Plan

| Release | Theme | Contents |
| --- | --- | --- |
| **MVP (v0.1)** | Local, single machine | Desktop app; local execution; causal LMs; full FT, LoRA, QLoRA, SFT, continued pretraining; core data formats and schemas; hardware detection and memory advisor; single- and multi-GPU on one node; monitoring; checkpoints; adapter and merged export; playground; CLI; job specs |
| **v0.2** | Remote and distributed | SSH and Slurm targets; multi-node; containers; auto-resume; preference methods; multi-dataset mixing; GGUF/Ollama export; run comparison; tracker plugins |
| **v0.3** | Teams and institutions | Server mode; multi-user; RBAC; SSO; audit log; PBS and Kubernetes; pretraining from scratch; seq2seq; benchmarks; sweeps; lineage graph |
| **v1.0** | Scale and ecosystem | Cloud provisioning; quotas; vision-language models; RL methods; public plugin SDK; large-scale engine adapters |
| **v1.1** | Audio and video | Speech recognition; chat models with audio; video chat models |

---

## 10. Decisions

| ID | Decision | Resolution | Record |
| --- | --- | --- | --- |
| D-1 | UI technology | Web UI in React + TypeScript, embedded in a Tauri 2 desktop shell | [ADR-0002](../02-design/adr/0002-desktop-shell-tauri-react.md) |
| D-2 | Backend language | Python 3.12 + FastAPI for control plane, agent and runner | [ADR-0003](../02-design/adr/0003-python-fastapi-backend.md) |
| D-3 | Metadata store | SQLite (desktop) and PostgreSQL (server) behind SQLAlchemy | [Architecture §6](../02-design/architecture.md#6-data-architecture) |
| D-4 | Product name and license | **Nebulith**, open source under Apache License 2.0 | [ADR-0007](../02-design/adr/0007-apache-2-license.md) |
| D-5 | Development and test hardware | NVIDIA RTX 4060 (8 GB, CUDA) and Intel i9-14900KF (CPU); WSL2 Ubuntu as Linux target | [Dev environment](../02-design/dev-environment.md) |

---

## Approval

| Role | Name | Signature | Date |
| --- | --- | --- | --- |
| Product owner | | | |
| Technical lead | | | |
