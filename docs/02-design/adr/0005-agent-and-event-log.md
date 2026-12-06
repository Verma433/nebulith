# ADR-0005: Agent on each target with a file-based event log

- **Status:** Accepted
- **Date:** 2026-12-06

## Context

Runs execute on workstations, remote servers and HPC clusters. Cluster compute nodes usually accept no inbound connections, login nodes allow only SSH, jobs can be preempted, and the user's laptop may sleep mid-run. Data must stay on the target (EXE-13).

## Decision

- A lightweight **agent** runs on each target (on the login node for clusters), installed without root and reachable only through an SSH tunnel or loopback.
- The **runner** (rank 0) appends typed events with monotonically increasing sequence numbers to `runs/<id>/events.jsonl`.
- The agent tails the file and streams events to the control plane, which resumes from the last acknowledged sequence number after any disconnect.

## Consequences

- Works on shared filesystems without any network path from compute nodes.
- No event is lost when the control plane, the network or the agent restarts; the file is the durable record.
- Runs keep going when the desktop app is closed.
- Each scheduler needs a launcher implementation (local, Slurm, PBS, Kubernetes).
- Event latency is bounded by file polling (target: under 2 seconds).

## Alternatives considered

- **Runner pushes metrics directly to the control plane:** fails when compute nodes have no network route.
- **Message broker (Redis, NATS):** extra service to deploy and secure, which is unacceptable for air-gapped labs and personal installs.
