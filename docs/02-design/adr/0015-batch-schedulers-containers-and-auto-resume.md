# ADR-0015: Batch schedulers, containers and automatic resume

- **Status:** Accepted
- **Date:** 2026-12-06
- **Refines:** [ADR-0005](0005-agent-and-event-log.md), [ADR-0014](0014-remote-targets-over-ssh.md)

## Context

v0.2 also brings cluster execution:

- **EXE-3:** submit to Slurm with partition, account, QoS, nodes, GPUs per node, time limit, modules and a container.
- **EXE-8:** run in an Apptainer or Docker image as well as in a managed or existing Python environment.
- **EXE-11:** resume from the latest checkpoint after preemption, node failure or the scheduler's time limit.
- **CKP-4:** sharded checkpoints for distributed runs.

The agent already launches the runner, adopts runners that outlive it, and treats `events.jsonl` in the run directory as the only record of a run (ADR-0005). The job spec already has `resources.scheduler` and `resources.environment`.

## Decision

### The agent picks a launcher per run

- A spec with `resources.scheduler` is submitted to Slurm. Without one the runner starts as a local process, as before.
- Both launchers build the same runner command, so a container or an existing interpreter works the same way on a workstation and on a cluster.
- Run control (cancel, pause, resume, adoption after an agent restart) goes through one process interface. A Slurm job is a process whose ID is the job ID:
  - Polling uses `squeue`, then `sacct` once the job has left the queue.
  - Terminating writes a cancel marker in the run directory and calls `scancel`.
  - Killing calls `scancel --signal=KILL`.
  - The job ID is recorded in `slurm.json` in the run directory, so a restarted agent adopts the job.

### Slurm batch scripts are rendered from the spec

The agent writes `job.sbatch` to the run directory and submits it with `sbatch --parsable`. The agent runs on the login node, and the runner on the compute nodes writes events to the shared run directory as usual (ADR-0005).

- **Directives.** The script sets the job name, the runner log (opened for append), `--nodes`, one task per node, `--gpus-per-node`, partition, account, QoS, time limit and the spec's extra directives.
  - Every value is quoted.
  - Extra directives must be single `--option[=value]` tokens.
- **Modules.** `module load` lines come before the runner starts.
- **Launch.** `srun` starts the runner on each node. More than one GPU or node uses `torch.distributed.run` with the c10d rendezvous on the first node of the allocation.
- **Signals.** The script runs `srun` in the background, so it can handle `USR1` while waiting. `--signal=B:USR1@120` asks Slurm for that signal two minutes before the time limit.

### Automatic resume is a restart event, not a new run

- **Spec.** `checkpointing.auto_resume` (off by default) and `checkpointing.max_restarts` (3) control it.
- **Event.** A new event, `run.restarting`, records the attempt, the reason and the checkpoint. It moves the run back to `queued`. The next `run.started` moves it to `running`. The run keeps its ID, its events and its metrics history.
- **Restart count.** The `run.restarting` events in the log are the count, so the agent, the runner and the batch script agree on it without extra state.

| Cause | Who notices | What happens |
| --- | --- | --- |
| Slurm time limit approaching | Batch script (`USR1`) | Writes `preempt.request`. The runner saves a checkpoint at the next step, writes `run.restarting` and exits with code 75. The script requeues the job |
| Preemption by the scheduler (`SIGTERM` without a cancel marker) | Runner | Writes `run.restarting` and exits with 75. Slurm requeues the job, because it was submitted with `--requeue` |
| Node failure | Slurm | Requeues the job. On start, the runner finds that the previous attempt ended without a terminal event and writes `run.restarting` |
| Transient failure (NCCL timeout, a lost connection) | Runner | Writes the diagnosis and `run.restarting`, then exits with 75 |
| Local runner killed (OOM killer, crash) | Agent | Writes `run.restarting` and starts the runner again |
| Out of memory, data or configuration errors | Runner | Fail at once: a restart would fail the same way |

- **Resuming.** A restarted runner resumes from the latest checkpoint in its output folder. With no checkpoint yet, it starts over.
- **Giving up.** Once `max_restarts` is used up, the next failure is final.

### Containers wrap the runner command

- **Apptainer.** `apptainer exec` with `--nv` when GPUs are requested, binding the run directory and the folders of every local path in the spec.
- **Docker.** `docker run --rm` with `--gpus all`, `--ipc=host`, the same folders mounted at the same paths, the runner's environment variables passed by name, and a container name derived from the run ID.
- **Image contents.** The image must contain Nebulith with its `engine` extra, at the agent's version. `environment.python` names the interpreter inside the image.

### Sharded checkpoints

- **FSDP.** Checkpoints are saved as `SHARDED_STATE_DICT` by default, so no rank gathers the full model to save. `checkpointing.sharded: false` switches back to full state dicts.
- **Final export.** Before the artifacts are written, the state dict type switches to `FULL_STATE_DICT`, so the exported model and adapter load anywhere.
- **DeepSpeed.** ZeRO checkpoints are already sharded per rank, and are exported the same way.

## Consequences

- **Slurm only.** PBS and Kubernetes keep the same launcher interface and are left for later.
- **Container images.** The user maintains them. A mismatched Nebulith version inside the image fails at start-up with the runner's error in the log.
- **Testing.** Slurm is tested against fake `sbatch`, `squeue`, `sacct` and `scancel` commands that record their calls, plus a check of the rendered script. Container commands are tested as argument lists. Neither is exercised against a real cluster or container runtime in CI.
- **Sharded checkpoints.** They need the same world size to resume from. Restarts keep it, because the spec fixes the nodes and GPUs.
