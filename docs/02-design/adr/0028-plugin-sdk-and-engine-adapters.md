# ADR-0028: Plugin SDK and large-scale engine adapters

- **Status:** Accepted
- **Date:** 2026-12-07
- **Refines:** [ADR-0004](0004-wrap-existing-training-engines.md), [ADR-0015](0015-batch-schedulers-containers-and-auto-resume.md)

## Context

- **Requirements.**
  - MNT-2 asks for plugin interfaces for training engines, compute targets, data loaders, exporters and trackers.
  - C-5 makes third-party integrations optional plugins.
  - The release plan adds large-scale engine adapters, such as torchtitan or Megatron-LM.
- **Before this.** Every integration was built in: the Hugging Face engine, the Slurm, PBS and Kubernetes launchers, the file formats, the exports, and the three trackers. Adding one meant changing Nebulith.
- **Cloud providers.** Iteration 24 adds cloud providers. They should be the first users of a public interface, not another built-in.

## Decision

### Plugins are classes registered under entry point groups

- **Registration.** A plugin package declares entry points in its `pyproject.toml`, one group per extension point. Nebulith discovers them with `importlib.metadata`. There is no configuration file and no plugin directory, so installing or removing a package is all it takes.

  | Group | Base class | Named in the spec by |
  | --- | --- | --- |
  | `nebulith.engines` | `TrainingEngine` | `training.engine`, with `training.engine_options` |
  | `nebulith.data_loaders` | `DataLoader` | `format: plugin` and `loader` on a data source, with `options` |
  | `nebulith.exporters` | `Exporter` | `output.exports: [{type: plugin, plugin, options}]` |
  | `nebulith.trackers` | `Tracker` | `tracking.plugins: [{plugin, options}]` |
  | `nebulith.schedulers` | `Scheduler` | `resources.scheduler: {type: plugin, plugin, options}` |
  | `nebulith.providers` | `CloudProvider` | Cloud targets ([ADR-0029](0029-cloud-gpu-instances-through-provider-plugins.md)) |

- **Base classes.** An entry point names a subclass of the group's base class. Nebulith creates it once per process, without arguments.
- **Settings.** A plugin may declare `Options`, a Pydantic model. Its settings are validated against that model, so mistakes are reported with their path, such as `data.train[0].options.query`. A plugin may also add its own checks of the whole spec.
- **Public SDK.** `nebulith.plugins` is the public module. It holds the base classes, the contexts they receive (`TrainingContext`, `ExportContext`, `SchedulerContext`) and the registry. It also has helpers for wrapping external engines: `follow_output` and `run_entry_point`. Everything else in Nebulith stays internal.
- **Versioning.** Plugins declare `api_version`. The registry refuses a plugin built for another major version of the plugin API, with a message naming both versions. Version 1 is frozen with Nebulith 1.0.

### Checking where it matters

Plugins are installed where they run. Engines, data loaders, exporters and trackers run in the runner, on the compute target. Schedulers run in the agent. The spec stays portable: it names plugins and holds their options, and these are checked in three places.

| Where | What it checks |
| --- | --- |
| Spec rules, everywhere | That references are complete. Examples: `format: plugin` needs a loader, and `engine_options` needs a plugin engine. |
| Agent, on submission | Scheduler plugins must be installed with the agent. Other plugins are checked only if present, because the runner may use another environment, such as a container. |
| Runner, before training | Every plugin the run needs must be installed, with valid options, or the run fails before any model loads. |

- **The CLI.** `nebulith validate` warns about plugins missing from the local environment instead of failing.
- **Listing.** `nebulith plugins`, `GET /v1/plugins` on the agent and `GET /targets/{name}/plugins` on the control plane list the installed plugins. Each entry has its package, its version and any load error. The Targets page shows them.

### How each extension point is wired

- **Engines.**
  - `transformers` is the built-in engine and stays the default.
  - A plugin engine receives a `TrainingContext`: the spec, its options, the run's checkpoint and artifact folders, the resume point and the event log. It returns the final step and the weights folder.
  - The runner keeps provenance, system metrics, tracker plugins and plugin exports for plugin engines, and records the outcome.
  - Built-in exports, evaluation sets and benchmarks need the Hugging Face model in memory, so the rules limit plugin engines to exporter plugins.
- **Data loaders.** They return a Hugging Face `Dataset` or `IterableDataset`. Column mapping, PII redaction, mixing and the rest of data preparation then apply as for files. The source path is handed to the loader as written. It is neither resolved nor hashed, and `sha256` pins are refused.
- **Exporters.** They run after the built-in exports, in spec order. They receive the trained and merged weights folders, and a folder of their own under `artifacts/`. A failing exporter is reported as a diagnosis and the run still succeeds, as the built-in exports do.
- **Trackers.** They wrap the run's event log, so they receive every metric from any engine, then the outcome. A tracker that raises is turned off with a diagnosis rather than stopping training.
- **Schedulers.** They submit the runner command with its environment, poll for its exit code and cancel it. They plug into the agent's launcher next to Slurm, PBS and Kubernetes. Each submission is recorded in the run folder, so an agent restart re-attaches to the job.

### Engine adapters for torchtitan and Megatron-LM, built on the SDK

Both adapters ship with Nebulith as built-in plugins. They use only the public SDK, so they also show how to write an engine.

- **In-process.** An adapter runs the engine's own entry point in each process the launcher starts: `torchtitan.train`, or Megatron-LM's `pretrain_gpt.py` from a checkout named in the options. It runs them with `runpy`, as their command lines would. Launching, `torchrun` across GPUs and nodes, Slurm and PBS scripts, containers and auto-resume after preemption are unchanged. No second launcher is involved.
- **Mapping from the spec.**
  - The adapters map steps, batch size and accumulation, learning rate, warmup, weight decay, clipping, precision, sequence length, seed, checkpoint interval and retention, and the tokenizer.
  - torchtitan gets a TOML file. Its model comes from `model` and `flavor` in the options, from torchtitan's registry.
  - Megatron-LM gets command-line flags. Its model sizes come from the spec's Llama-style `model.config`.
  - Parallelism degrees, and anything else either engine offers, are options. `config` (torchtitan) and `arguments` (Megatron-LM) pass the rest through.
- **Progress.** Their log lines, printed or logged, are parsed into metrics: loss, gradient norm, throughput, memory and MFU. New checkpoint folders are announced. Both engines keep their checkpoints in the run's `checkpoints/` folder and resume from them on restart.
- **Scope.**
  - torchtitan: `pretrain`, and `continued_pretrain` from local Hugging Face weights.
  - Megatron-LM: `pretrain` on data already preprocessed into its indexed format.
  - Neither takes adapters, PII redaction or a validation split.
  - Their checkpoints stay in each engine's own format. They are announced as `torchtitan` or `megatron` artifacts, not registered as Hugging Face models; converting them is left to exporter plugins.

### Pause is for the built-in engine

- **Built-in engine.** It pauses at the next optimizer step through a callback, and resumes from the exact checkpoint.
- **External engines.** They offer no such hook, and stopping one process of a multi-node job would hang the rest. The control plane therefore refuses to pause runs on plugin engines, with an explanation. These runs still restart from their latest checkpoint after a preemption or a failure.

## Consequences

- Institutions can add their own scheduler, storage format, model registry or tracker without forking Nebulith, and keep it private.
- Large models can be pretrained with torchtitan's or Megatron-LM's parallelism from the same specs, queue, quotas and targets.
- **Plugin trust.** Plugins run with the permissions of the runner or agent, like any installed Python package. Installing one is an administrator's decision on each target.
- **Not verified on the development machine.** Neither torchtitan nor Megatron-LM is installed there. The adapters were tested against stand-ins that read the same configuration and command line, log in the engines' formats and save checkpoint folders the same way. Real runs need a target with these engines, and their option names may move between engine releases.
- **Tests.**
  - Registry: the example plugin package is installed as distribution metadata on the path. It is discovered with its version, and broken plugins are reported as such: wrong base class, wrong API version, or a reserved name.
  - Options and checks: missing plugins warn or fail depending on the group, and plugin options and checks report their paths.
  - Each extension point:
    - an SQLite data loader feeds a real tiny training run;
    - a CSV tracker receives its metrics and outcome, and a broken tracker is turned off;
    - a checksum exporter packages the weights, and a failing exporter is diagnosed;
    - a background-process scheduler runs a job through the agent API.
  - Engines: the torchtitan TOML and the Megatron-LM flags are checked against the spec, and both log formats are parsed. Each adapter then runs end to end against its stand-in through the local launcher, reporting metrics, checkpoints and artifacts.
  - The control plane lists a target's plugins, and refuses to pause a run on a plugin engine.
