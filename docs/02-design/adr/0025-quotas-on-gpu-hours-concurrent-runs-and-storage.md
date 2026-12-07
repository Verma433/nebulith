# ADR-0025: Quotas on GPU hours, concurrent runs and storage

- **Status:** Accepted
- **Date:** 2026-12-07
- **Refines:** [ADR-0016](0016-run-queue-and-time-estimates.md), [ADR-0019](0019-server-mode-accounts-roles-and-audit.md)

## Context

ADM-6 asks for quotas on GPU hours, concurrent runs and storage, per user and per group. Before this:

- **Concurrency.** The only limit on concurrent runs was each target's slot count, shared by everyone.
- **GPU time.** Nothing recorded the GPU time a run used.
- **Storage.** Nothing measured the disk space of run folders. Checkpoints and exports could only be removed by hand on the target.

Quotas also have to exist before Nebulith starts cloud instances that cost money (iteration 24).

## Decision

### Quotas belong to users and groups, and apply in multi-user mode

- **Records.** A quota is stored per user or per group, keyed by kind and name. It has three optional limits:
  - `max_concurrent_runs`;
  - `gpu_hours_per_month`;
  - `storage_bytes`.

  An empty limit means no limit.
- **Group quotas.** By default the members share the group's limits as one pool. With `per_member`, each member gets them separately.
- **Everyone.** A quota on the built-in `everyone` group is the pool of all users, so it caps the whole server.
- **Several quotas.** Every quota that applies to a user must allow an action: their own, and those of each of their groups.
- **Modes.** Single-user mode has no owners, so quotas don't apply there. The usage view still works and counts every run.
- **Administration.** Admins manage quotas. Changes are audited as `quota.set` and `quota.removed`. Deleting a group removes its quota.

### What is counted

- **Concurrent runs.** Runs handed to their target that are neither paused nor finished, the same runs that hold a target slot.
- **GPU hours.**
  - **Allocation.** At submission a run records its GPUs: `nodes × gpus_per_node`.
  - **Active intervals.** An interval opens on `run.started` or `run.resumed`, and closes on `run.paused`, `run.restarting`, an outcome, or a failure the control plane records itself.
  - **Ledger.** Each closed interval adds GPUs × seconds to a ledger (`gpu_usage`) under the owner, the calendar month (UTC) and the run. An interval that spans months is split at the boundary.
  - **Live accrual.** Usage is the ledger of the current month plus the open intervals of active runs, so a long run counts while it trains.
  - **Allocation, not utilization.** This counts reserved GPUs, not how busy they were. That is what a scheduler or a cloud bill charges for, and it needs no sampling.
- **Storage.**
  - **Measurement.** The agent measures a run's folder, and its output folder when that lies elsewhere: `GET /v1/runs/{id}/usage`. Symbolic links are not followed.
  - **When it is measured.** After checkpoint or artifact events, at most once a minute per run, and whenever a run pauses or stops. The control plane stores the result on the run.
  - **Sum.** Storage use is the sum over the owner's runs.

### When quotas are enforced

- **At submission.** A run is refused (`403`) when its owner has no storage left, or no GPU hours left and the run asks for GPUs. Refusals are audited like other forbidden requests. CPU runs are not limited by GPU hours.
- **At dispatch.** The queue skips waiting runs whose owner is at a concurrency limit or out of GPU hours. It records why as the run's `hold_reason`, which the interface shows. Other users' runs go ahead. Held runs start once the quota allows it, at the latest on the next periodic dispatch.
- **On resume.** Resuming a paused run is refused while a quota would hold it.
- **Running runs are never stopped.** Crossing a GPU-hour limit mid-run lets the run finish. Stopping training halfway would waste the hours already spent and lose work. The overshoot is bounded by the runs already active.

### Freeing space

- **Action.** `POST /runs/{id}/free-space` with scope `checkpoints` deletes the checkpoints of a finished run. Scope `outputs` also deletes the exported model, adapters and tokenizer, and removes the run's registry entries.
- **Kept.** The spec, events, logs and provenance stay, so the run's record and lineage survive.
- **Who.** Only someone who may change the run can free its space, and only once it has stopped. The agent refuses a run that is still active.
- **Links.** Linked folders are unlinked, never followed.
- **Audit.** Each deletion is audited as `run.files_deleted` with the bytes freed.

### Interface

- **Quotas page.** Admins list, add, edit and remove quotas, and look up any user's usage.
- **Usage card.** Shows what the caller uses and a meter for each quota that applies, on the Account page, or in Settings in single-user mode.
- **Run page.** Shows GPU hours and disk space. Finished runs offer **Delete checkpoints** and **Delete outputs**. Waiting runs say which quota holds them.

## Consequences

- Institutions can share one server fairly. They can cap concurrency, monthly GPU time and storage per person, per team or for everyone, and these caps will apply to cloud instances too.
- GPU hours become visible to every user, even without quotas.
- The schema migration also widens `models.bytes` to a 64-bit integer. On PostgreSQL the 32-bit column could not hold exports over 2 GiB.
- **Not covered.**
  - Storage outside a run's folders, such as datasets, cached base models and playground downloads, is not counted.
  - Usage on a target shared with other tools is only what Nebulith ran.
  - Quotas are not applied per project. A project's runs count against their owners.
- **Tests.**
  - Agent tests measure the files of a run, delete checkpoints and then outputs, refuse deletion while a run is active, and check that a linked folder's contents survive.
  - A unit test splits intervals across month and year boundaries.
  - Multi-user control-plane tests manage quotas as admin and are refused as a user. They also:
    - hold a second run at a concurrency limit and start it when the first ends;
    - pool a group quota, then apply it per member;
    - account GPU time of a paused run;
    - refuse GPU runs and resumes once the hours are used, while CPU runs still pass;
    - measure storage, refuse submissions over the limit, free checkpoints and outputs, and check that registry entries go with them.
  - The outsider matrix covers the new routes, and the PostgreSQL suite runs the migration.
