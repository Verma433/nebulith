# ADR-0012: Projects, presets and run provenance

- **Status:** Accepted
- **Date:** 2026-12-06
- **Refines:** [ADR-0005](0005-agent-and-event-log.md), [ADR-0006](0006-declarative-job-spec.md), [ADR-0011](0011-run-control-lineage-and-playground.md)

## Context

The MVP requirements still open after iteration 6 are:

- **PRJ-1:** organize work into projects containing datasets, configurations, runs and models.
- **CFG-11:** save, load, duplicate and share configurations as named presets.
- **PRJ-2:** every run stores its job spec, resolved defaults, seed, dataset hashes, base model revision, software and library versions, and a hardware snapshot.
- **DAT-13:** record a content hash for every dataset version used in a run.
- **PRJ-3:** re-run any past run exactly from its stored record.

The job spec must stay portable and GUI-independent (ADR-0006). Datasets and models live on the compute target, so only the target can hash them.

## Decision

### Projects are named in the job spec

- **Membership.** A run belongs to the project named in `metadata.project`. The spec stays the only source of truth, so a spec run from the CLI or moved to another machine keeps its project.
- **Storage.** The control plane keeps a `projects` table (name, description, creation time) and copies the project name into an indexed column of each run at submission.
- **Implicit creation.** Submitting a run that names an unknown project creates the project. Specs from the CLI, the API or an imported file then work without a setup step. The UI offers the existing projects.
- **Contents.** A project's runs and presets are queried directly. Its datasets and models are derived from its runs: datasets from provenance records, models from `artifact.created` events. Separate registries would duplicate what the runs already record and could drift from it.
- **Deletion.** A project can be deleted only when no run or preset refers to it.

### Presets are stored job specs

- **Storage.** A preset has a name, a description, an optional project and a job spec stored as YAML text. A preset without a project is available everywhere.
- **Validity.** A preset may be incomplete, such as a template with no dataset path. It only has to parse as a YAML mapping. Whether it is a valid spec is reported each time presets are listed, so validity follows the current schema.
- **Names.** Names are unique within a scope: a project, or the shared scope.
- **Sharing.** A preset is exported as a plain job spec file and imported from one. No preset-specific file format is introduced. Duplicating is a copy made by the client.

### The runner records provenance on the target

- **Where.** The runner builds the record after loading the model and data and before the first step. It writes `provenance.json` to the run directory and emits a `run.provenance` event with the same content. The control plane stores the event, so the record outlives the target and the run directory. It is recorded once per run, not again when a paused run resumes.
- **Contents.**
  - Seeds.
  - The SHA-256 of the stored spec file.
  - One entry per dataset source: path, format, content hash, size and file count, and the resolved commit for Hub datasets.
  - The model source with the requested revision and the resolved commit for Hub models, or a fingerprint for local directories.
  - Software: Nebulith, Python, platform, PyTorch with its CUDA and cuDNN versions, the training libraries, and every installed distribution with its version.
  - The hardware snapshot taken at launch.
  - The visible devices and world size.
- **Dataset hashes.** A single file is hashed as its bytes, so `sha256sum` gives the same value. A directory or glob is hashed as the SHA-256 of a `sha256sum`-style manifest of its files in sorted order. `tracking.hash_datasets` (on by default) can turn hashing off for corpora too large to read twice. A source with a pinned hash is always hashed.
- **Model fingerprint.** Hashing many gigabytes of weights at every launch is too slow. A local model directory is fingerprinted from every file's relative path and size plus the content of files up to 16 MiB: configuration, tokenizer and the safetensors index.
- **Hub revisions.** Revisions are resolved to commits with `huggingface_hub`. When the target is offline, the local cache is used. A revision that cannot be resolved is recorded as unresolved, not guessed.

### Reproduction pins the record into an ordinary spec

- **Pinning fields.** Dataset sources gain `sha256` (local files) and `revision` (Hub datasets). The runner hashes pinned sources before training and fails with a clear diagnosis when the content differs.
- **Reproduce.** `POST /runs/{id}/reproduce` takes the stored spec and pins it from the provenance record:
  - `model.revision` set to the resolved commit.
  - Hub dataset revisions set to their commits.
  - Local dataset `sha256` set to the recorded hashes.

  It submits the result to the same target as a linked run with the relation `reproduce`.
- **Portability.** The pinned values are ordinary spec fields, so the reproduction spec also runs from the CLI.
- **Restart stays as it is.** Restart reuses the spec with whatever data and model revision are current.
- **Determinism.** `training.hyperparameters.full_determinism` exposes deterministic kernels. It is off by default because it is slower and some kernels refuse it. Without it, the same spec, data and commit give statistically equivalent runs, not bit-identical ones.

## Consequences

- Projects need no migration of existing specs. Runs without `metadata.project` simply have no project.
- The provenance record adds one event of a few tens of kilobytes per run. Hashing adds start-up time proportional to dataset size, which `tracking.hash_datasets` bounds for very large corpora.
- A local model's fingerprint can miss an in-place edit of a weight file that keeps its size. This is documented, and the full weights can still be pinned by copying the model to a new directory.
- Hub tokenizers given by repository ID are recorded but not pinned, since `tokenizer.path` has no revision field.
