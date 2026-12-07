# ADR-0021: PBS and Kubernetes launchers

- **Status:** Accepted
- **Date:** 2026-12-07
- **Refines:** [ADR-0015](0015-batch-schedulers-containers-and-auto-resume.md)

## Context

v0.3 adds two execution backends next to Slurm:

- **EXE-4:** submit to PBS Professional, OpenPBS or Torque.
- **EXE-5:** run as a Kubernetes Job, or as a Kubeflow PyTorchJob for distributed training.

ADR-0015 already defines how a scheduled run works:

- The agent renders a job, submits it, and polls, cancels and adopts it through the same process interface as a local runner.
- The runner writes events to a run directory on storage shared with the agent.
- Automatic resume is a `run.restarting` event followed by a new attempt.

Slurm is still the only implementation, and `resources.scheduler` holds Slurm fields only.

## Decision

### `resources.scheduler` becomes a tagged union

- `scheduler.type` is one of `slurm`, `pbs` or `kubernetes`, and each type has its own fields.
- A scheduler without `type` is Slurm, so v0.2 specs and run directories stay valid.
- The JSON schema carries the discriminator, so the spec form shows a type picker and only that type's fields (ADR-0009).
- `slurm.json` in the run directory now records `{"scheduler": ..., ...}`. A record without the key is a Slurm job.
- The agent's launcher chooses the backend from the spec when it starts a run, and from the record when it adopts one.

### PBS mirrors the Slurm launcher

- **Script.** The agent writes a `qsub` script to the run directory and submits it.
  - `-N`, `-j oe` and `-r n` are always set.
  - Resources: `-l select=N:mpiprocs=1:ngpus=G`, plus `-l place=scatter` on more than one node. Torque uses `-l nodes=N:gpus=G`.
  - Optional: walltime, queue, account, modules, and extra directives of the form `-x [value]`.
  - Every value is restricted to safe characters, and every value is quoted.
- **Logs.** PBS copies a job's output only when the job ends, so the script redirects its own output into the runner log. The PBS output file is kept separately as `pbs.out`.
- **Launch.**
  - On one node, the script starts the runner in the background and waits for it.
  - On more than one node, `pbsdsh` starts `job.node.sh` on each node. That script runs `torch.distributed.run` with a c10d rendezvous on the first host in `$PBS_NODEFILE`.
- **Signals.** When PBS sends `SIGTERM`, through preemption or `qdel`, the script writes `preempt.request` and forwards the signal to the runner.
- **Polling.**
  - The agent runs `qstat -x -f` (`qstat -f` on Torque) at most every 10 s.
  - A job is finished in state `F` or `C`, and its `exit_status` is the runner's exit code.
  - "Unknown job id" means the job was forgotten, so its exit is unknown.
- **Cancel and kill.** Cancel writes `cancel.request` and calls `qdel`. Kill calls `qdel -W force`.

### Kubernetes runs as one Job, or one PyTorchJob, per attempt

- **Requirements.**
  - The spec must use a container environment naming the image, so the image is set once for every backend.
  - The scheduler lists PersistentVolumeClaims and the path each one is mounted at, in the pods and on the agent.
  - The run directory must be on one of the writable claims. The agent refuses the run otherwise, because events, checkpoints and logs travel through that storage, as on Slurm.
- **One node.** The agent writes a `batch/v1` Job:
  - `backoffLimit: 0`, `restartPolicy: Never`, `activeDeadlineSeconds` from `time_limit`, and a finished-job TTL of one day.
  - More than one GPU runs `torch.distributed.run --standalone`.
- **More than one node.** The agent writes a Kubeflow `kubeflow.org/v1` PyTorchJob:
  - One Master and `nodes - 1` Workers, with `nprocPerNode` set to the GPUs per node.
  - `cleanPodPolicy: None`, so exit codes can still be read.
  - `torch.distributed.run` reads the node count, the rank and the master address from the `PET_*` variables that the training operator sets. This requires the Kubeflow training operator on the cluster.
- **Pods.**
  - The container command is `/bin/sh -c 'exec "$0" "$@" >>"$NEBULITH_LOG" 2>&1'` followed by the runner command as separate arguments. Nothing from the spec is parsed by a shell.
  - The GPU extended resource, CPU and memory requests, node selector, tolerations, service account, priority class and image pull secrets come from the spec.
  - `/dev/shm` is a memory-backed `emptyDir` of `shm_size`.
  - The grace period is 120 s, so a preempted runner has time to checkpoint.
- **Names.**
  - Each attempt gets a fresh name: `nebulith-<run id>-<8 hex>`, at most 63 characters.
  - A restart therefore never collides with the previous attempt, which the agent deletes before it creates the new one.
  - The manifest is kept in the run directory as `kubernetes.json` and submitted with `kubectl create -f`.
- **Polling.**
  - `kubectl get <kind> <name> -o json` at most every 10 s.
  - A `Complete` or `Succeeded` condition is exit 0.
  - On a `Failed` condition, the exit code is the first nonzero `terminated.exitCode` of the pods' runner containers, or 1.
  - `NotFound` is an unknown exit. Connection errors leave the run running.
- **Cancel and kill.** Cancel writes `cancel.request` and deletes the object with `--wait=false`. Kill adds `--grace-period=0 --force`.

### Restarts belong to the agent

- **No in-job retry.** PBS jobs are submitted with `-r n`, and Kubernetes objects with a backoff limit of 0. A rerun that the agent cannot see would race the agent's own restart.
- **Preemption.** The runner treats `SIGTERM` without a cancel marker as preemption on any scheduled run. The launchers set `NEBULITH_SCHEDULER` in the runner's environment for this purpose.
- **Resubmission.** When the job ends, the agent sees the `run.restarting` event or a nonzero exit, and submits a new attempt with `--resume-from latest` (ADR-0015).

### Commands are injectable

- `qsub`, `qstat`, `qdel` and `kubectl` run through the same `Commands` callable as the Slurm tools, with a 60 s timeout.
- The agent uses the `kubectl` configuration of the account it runs as, so cluster access is granted per agent and never stored by Nebulith.

## Consequences

- One spec runs on a workstation, on Slurm, on PBS or on Kubernetes by changing `resources` only.
- Kubernetes needs shared ReadWriteMany storage visible to the agent at the same path. An agent running in the cluster, with the claim mounted, meets this.
- Multi-node Kubernetes needs the Kubeflow training operator. Single-node Jobs need nothing beyond Kubernetes.
- **Testing.**
  - Unit tests check the rendered scripts and manifests, injection safety and the polling rules, against fake command runners.
  - The PBS script also runs in bash with fake `pbsdsh` and runner programs.
  - Real PBS and Kubernetes clusters are covered by manual and nightly checks only.

## Alternatives considered

- **Kubernetes API client instead of `kubectl`.** That needs the `kubernetes` package and its own configuration handling. `kubectl` honours the existing kubeconfig, contexts and auth plugins, and needs no new dependency.
- **Indexed Jobs with a headless Service for multi-node.** This works without an operator but duplicates rendezvous and failure handling that PyTorchJob already has. It can be added later as a second multi-node mode.
- **Job-level retries (`backoffLimit`, PBS rerun).** Rejected because the agent's restart count would no longer match the attempts.
