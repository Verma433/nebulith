# ADR-0016: Run queue, time estimates and run comparison

- **Status:** Accepted
- **Date:** 2026-12-06

## Context

The rest of v0.2's run management:

- **EXE-9:** queue runs, with a priority and a concurrency limit per target.
- **HW-3:** estimate throughput and time to completion, and refine the estimate once training runs.
- **MON-5:** compare the metrics of several runs on one chart.
- **MON-6:** export to TensorBoard, MLflow or Weights & Biases, off by default.

Until now a submitted run went straight to its target's agent, so two submissions trained at once and competed for the same GPU.

## Decision

### The control plane queues runs per target

- **Storage.** A run is stored with a `priority` (an integer, 0 by default; higher goes first) and starts `queued`. It is handed to the agent when the target has a free slot.
- **Order.** Priority, then submission time.
- **Slots.** A run uses a slot from the moment the agent accepts it until it is paused or reaches a terminal state, including while it waits to restart.
  - The local target allows `--max-concurrent-runs` runs (1 by default).
  - An SSH target sets `max_concurrent_runs` in its settings. A cluster target can allow many, because Slurm queues the jobs itself.
- **Dispatching.** The control plane dispatches when a run is submitted, when a run frees its slot, and every few seconds. The periodic pass also covers a target that comes back online and an agent that refused a run while it installed the engine.
- **Submitting.** A submission with a free slot reaches the agent before the request returns, so spec and launch errors still answer the request directly.
  - A submission to a busy target returns the queued run.
  - A submission to an unreachable target still fails with `503`.
  - When a queued run is later refused by the agent, it is marked failed with the reason.
- **Changes while queued.** The priority can change (`PATCH /runs/{id}`). Cancelling a queued run never involves the agent.

### Time estimates

- **Before the run.** The agent's estimate gains a throughput part:
  - **Training cost.** Floating-point operations per token: about 6 × parameters for full training and 4 × parameters with an adapter, plus attention, plus a forward pass for gradient checkpointing or a reference model.
  - **Hardware speed.** The peak dense BF16 throughput of the detected GPU, from a table of common models with a fallback by compute capability, times an assumed utilization: 40 % for full training, 30 % with LoRA and 20 % with QLoRA. CPU training uses a per-core figure.
  - **Run length.** Steps come from `max_steps`. Otherwise they come from the line count of local JSONL, CSV and text datasets, assuming every example fills `max_seq_length`, which makes the time an upper bound.
  - **Presentation.** The report states the basis, so the UI can say how rough the figure is.
- **During the run.** The run page measures the step rate from the metric events since the last start or resume and projects the remaining steps. It replaces the advance estimate as soon as two metric events exist.

### Comparison

- **Comparison page.** `/compare?runs=…` charts any metric of up to eight runs on one step axis. Below the chart:
  - a table of the spec values that differ between the runs;
  - the final and best value of the chosen metric for each run.
- **Data.** It reads the stored events of each run, so it works for finished runs and for runs on targets that are offline.

### Trackers stay optional

- **Spec fields.** `tracking.tensorboard`, `tracking.mlflow` and `tracking.wandb` map to the trainer's `report_to`, with their settings exported to the runner.
- **Packages.** They are not part of the engine extra. A new `tracking` extra installs them.
- **Missing package.** A missing tracker package is diagnosed as such, with the package to install, before the model is loaded.

## Consequences

- **Approximate estimates.** The advance estimate can be off by a factor of two, because utilization depends on sequence length, kernels and data loading. The live estimate corrects it within the first logging interval.
- **Queue lives in the control plane.** Runs submitted to an agent directly, through the CLI or another control plane, are not counted against the limit.
