# ADR-0014: Remote targets over SSH

- **Status:** Accepted
- **Date:** 2026-12-06
- **Refines:** [ADR-0008](0008-agent-transport-and-protocol.md)

## Context

v0.2 opens with remote execution:

- **EXE-2:** run jobs on a remote Linux host over SSH with key-based authentication.
- **EXE-8:** offer a managed Python environment or an existing one per target.
- **EXE-13:** training data and model weights stay on the compute target. Only metrics, logs and small artifacts reach the control plane.

The control plane already talks to its agent only over HTTP, with long-polling (ADR-0008). Until now the only connector started a local agent process, and the target list was fixed at start-up.

## Decision

### Targets are records the user manages

- **Storage.** Targets are stored in the control plane database: a name, a kind and a JSON configuration.
  - `local` is built in and cannot be removed.
  - An `ssh` target records the host, port, user, an optional identity file, an optional existing interpreter, the remote work folder (`~/.nebulith` by default) and SSH keepalive settings.
- **API and UI.** The API and the Targets page add, edit, remove, reconnect and trust targets.
- **Lifetime.** Each target has its own connection task. It connects, keeps the connection open, and reconnects with backoff when the link drops. Runs keep going on the target in the meantime, and the run monitor resumes from the last stored event.

### SSH with the system's keys, and host keys the user confirms

- **Library.** The connector uses asyncssh. It authenticates with the target's identity file, or with the keys and agent the user's SSH setup already offers. Nebulith never stores passwords or passphrases; a protected key is used through the SSH agent.
- **Host keys.** Host keys are checked against the user's `~/.ssh/known_hosts` and Nebulith's own `known_hosts` in its data folder.
  - An unknown key stops the connection. The target reports the key's SHA-256 fingerprint.
  - The user trusts the key from the UI. The control plane fetches the key again and records it only when the fingerprint still matches.
  - A changed key is never trusted automatically.

### The control plane installs and starts the agent on the target

Everything lives in the target's work folder:

```text
~/.nebulith/bin/uv                    uv, installed if the host has none
~/.nebulith/agent/<version>/          managed environment with nebulith[agent]
~/.nebulith/wheels/                   the Nebulith wheel uploaded by the control plane
~/.nebulith/runs/                     run directories
~/.nebulith/agent.token               agent token, mode 600
~/.nebulith/agent.ready.json          host, port and PID of the running agent
~/.nebulith/agent.log
```

1. **Check the host.** `uname -sm` must report Linux on x86_64 or aarch64.
2. **Find an interpreter.**
   - **Existing environment.** When the target names an interpreter, Nebulith checks that it runs the same Nebulith version, and refuses otherwise.
   - **Managed environment.** Nebulith checks `~/.nebulith/agent/<version>`. If it is missing:
     - It finds uv on the host, or installs it from astral.sh.
     - It uploads the wheel of the running Nebulith over the SSH session's standard input.
     - It creates the environment with Python 3.12 and installs the wheel with its `agent` extra.
   - **The wheel.** It comes from `NEBULITH_WHEEL`, from the desktop runtime, or is built from the source checkout in development.
3. **Start or reuse the agent.**
   - If the ready file names a live agent that accepts the target's token, it is reused.
   - Otherwise the connector writes a new token file and starts the agent detached with `setsid nohup`. The agent binds to 127.0.0.1 only, and reads its token from the file through the environment, so the token never appears in a process list.
   - Runs, the run directory lock and runner adoption work as on a local machine, so an agent can restart without losing runs.
4. **Tunnel.** A local port forward through the SSH connection carries the agent's HTTP API. The `AgentClient` is the same as for the local agent.
5. **Engine.** The engine (ADR-0013) is installed on the target from the Targets page, as locally. The control plane uploads the release's engine constraints when it has them.

The token is generated per target and stored in the control plane database, so a restarted control plane reconnects to the same agent.

### Data stays on the target

- **Paths.** Specs submitted to a remote target name paths on that target. The file browser, dataset and model inspection, and the playground already run on the agent, so they work on remote paths unchanged.
- **What crosses the tunnel.** Only events, logs, inspection reports, generated text and checkpoint listings. Checkpoints and exports stay in the target's run directory. This meets EXE-13.

## Consequences

- **First connection.** It needs network access on the target for uv, Python 3.12 and the agent's dependencies, unless the target names an existing interpreter. Air-gapped hosts install `nebulith[agent]` themselves and point the target at it.
- **Upgrades.** A new control plane version installs a new agent environment next to the old one. The new agent takes over the run directory once the old one has exited.
- **Windows targets.** They are not supported remotely. A Windows machine runs its own agent and control plane.
- **Testing.** Remote tests use an asyncssh test server. It runs commands in a local Linux shell, or in WSL on Windows, so the full bootstrap, tunnel and training path is exercised without a real server.
