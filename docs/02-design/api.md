# API Design

| | |
| --- | --- |
| **Document** | API design |
| **Version** | 0.1 |
| **Status** | Draft |
| **Related** | [architecture.md](architecture.md), [ADR-0005](adr/0005-agent-and-event-log.md), [ADR-0008](adr/0008-agent-transport-and-protocol.md) |

Nebulith exposes two HTTP APIs. The **control plane API** is what the web UI, the desktop shell and scripts use. The **agent API** is internal: only the control plane calls it.

## 1. Conventions

- JSON bodies; timestamps are ISO 8601 in UTC.
- Every request outside `/health`, `/auth/session`, `/auth/login` and the single sign-on endpoints is authenticated (3.8):
  - With `Authorization: Bearer <token>`: the session token in single-user mode, or an account's API token (`nbt_…`) in multi-user mode.
  - Or, in multi-user mode, with the session cookie. Unsafe methods must then send `X-CSRF-Token`.
- Browsers cannot set headers on WebSocket upgrades, so UI streams send a token as the WebSocket subprotocol pair `nebulith.v1, bearer.<token>`, or rely on the session cookie, in which case the `Origin` must be allowed. The server answers with `nebulith.v1`. Tokens never appear in URLs.
- `401` means not authenticated; `403` means the caller can see the resource but may not do this; resources the caller may not see answer `404`.
- Both servers bind to `127.0.0.1` by default. In desktop mode the port is random and announced through a ready file.
- Errors use a `detail` field. Spec problems return `422` with `detail` as a list of issues: `{"path", "message", "code", "severity"}`.
- Run IDs match `^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$`, so they can never escape the runs directory.

## 2. Run status

```text
queued ──▶ provisioning ──▶ running ──▶ succeeded | failed | cancelled
                                │  ▲
                          pause ▼  │ resume
                               paused ──▶ cancelled
```

| Status | Meaning | Set by |
| --- | --- | --- |
| `queued` | Waiting in the control plane's queue for a free slot on its target (`waiting: true`, see 3.5); or waiting to start again after `run.restarting` | Control plane, event |
| `provisioning` | The agent has launched the runner; no `run.started` event yet | Agent |
| `running` | `run.started` or `run.resumed` received | Event |
| `paused` | `run.paused` received: a checkpoint was saved and the runner exited. Not terminal | Event |
| `succeeded` / `failed` / `cancelled` | Terminal event received | Event |

Status is derived from the event log by one reducer (`nebulith.events.RunState`), used by both the agent and the control plane. A runner that exits without a terminal event gets one written by the agent: `run.cancelled` if a cancel was requested, otherwise `run.failed`.

With `checkpointing.auto_resume`, a run that stops early is restarted instead ([ADR-0015](adr/0015-batch-schedulers-containers-and-auto-resume.md)):

- `run.restarting` (`attempt`, `reason`, `checkpoint`) moves it back to `queued`.
- The next `run.started` moves it to `running`; `RunState.restarts` counts the restarts.
- Once `checkpointing.max_restarts` is used up, the next failure is final.

## 3. Control plane API (`/api/v1`)

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Liveness and version. No token needed |
| `GET` | `/specs/schema` | JSON Schema of the job spec, with field help and docs links |
| `POST` | `/specs/validate` | Validate a spec; returns errors and warnings without submitting |
| `GET` | `/targets` | Compute targets with their connection state (3.4) |
| `POST` | `/targets` | Add an SSH target, `{"name", "ssh": {...}}`, or a cloud target, `{"name", "kind": "cloud", "cloud": {...}}`. `201`; `409` if the name exists; `422` if the provider plugin is missing or refuses the options ([ADR-0029](adr/0029-cloud-gpu-instances-through-provider-plugins.md)) |
| `GET` / `PUT` | `/targets/{name}` | Read a target, or replace its settings (`{"ssh": {...}}` or `{"cloud": {...}}`, of the target's kind) and reconnect it. `409` for built-in targets, or to change the provider while an instance runs |
| `DELETE` | `/targets/{name}` | Remove an SSH or cloud target; a cloud target's instance is stopped first. `204`; `409` for built-in targets, while unfinished runs use it, or if the instance cannot be stopped |
| `POST` | `/targets/{name}/connect` | Reconnect now instead of waiting for the next retry |
| `POST` | `/targets/{name}/terminate` | Stop a cloud target's instance now, deleting its files. Admins only. `409` while unfinished runs are on it |
| `POST` | `/targets/{name}/trust` | Trust the host key with the fingerprint the target reported: `{"fingerprint"}`. `409` if the key presented now differs, or another key is already trusted for the host |
| `GET` | `/targets/{name}/hardware` | Hardware snapshot of a target |
| `GET` | `/targets/{name}/plugins` | Plugins installed with the target's agent and runner ([ADR-0028](adr/0028-plugin-sdk-and-engine-adapters.md)) |
| `GET` | `/targets/{name}/engine` | Training engine status: engine packages and versions, the installed PyTorch build, the recommended build and why, and the last install's state and log tail (3.3) |
| `POST` | `/targets/{name}/engine/install` | Start installing the engine: `{"variant": null}` for the recommended PyTorch build, or a build such as `"cu126"`. `202`; `409` while a run is active or an install is running |
| `POST` | `/targets/{name}/estimate` | Memory estimate, advice and a rough speed estimate (`throughput`) for a spec on that target |
| `GET` | `/targets/{name}/files?path=` | Directory listing on the target, folders first; home and drives included |
| `POST` | `/targets/{name}/datasets/inspect` | Dataset report: columns, detected schema, suggested mapping, findings, token lengths, rendered samples |
| `POST` | `/targets/{name}/models/inspect` | Model report: architecture, parameters, context, license, weights format, trainability and findings |
| `POST` | `/runs` | Submit a spec to a target. `201` with the run, which may still be waiting in the queue (3.5). A `metadata.project` that does not exist yet is created |
| `GET` | `/runs?project=` | Runs, newest first, optionally of one project |
| `GET` | `/runs/{id}` | One run |
| `PATCH` | `/runs/{id}` | Change the `priority` of a waiting run. `409` once it has left the queue |
| `POST` | `/runs/{id}/cancel` | Request cancellation; a paused or waiting run is cancelled at once |
| `POST` | `/runs/{id}/pause` | Ask a running run to save a checkpoint and stop. `409` unless running |
| `POST` | `/runs/{id}/resume` | Continue a paused run from its pause checkpoint. `409` unless paused, or while the target has no free slot |
| `POST` | `/runs/{id}/restart` | Submit the same spec again as a new run linked with relation `restart`. `201`; `409` while the run is active |
| `POST` | `/runs/{id}/reproduce` | Submit the stored spec with the recorded model commit and dataset hashes pinned, as a run linked with relation `reproduce`. `201`; `409` while active or without a provenance record |
| `GET` | `/runs/{id}/provenance` | The run's provenance record (see 3.2). `404` until the runner has recorded it |
| `GET` | `/runs/{id}/checkpoints` | Checkpoints and exports that still exist on the target, oldest step first |
| `POST` | `/runs/{id}/free-space` | Delete files of a finished run: `{"scope": "checkpoints" \| "outputs"}`. `outputs` also deletes the exported model, adapters and tokenizer and removes the run's registry entries. Returns `{"run", "freed_bytes", "models_removed"}`; `409` while the run is active (3.9) |
| `POST` | `/runs/{id}/generate` | Generate with the run's base model or one of its checkpoints. Streams `application/x-ndjson` (see 3.1) |
| `POST` | `/targets/{name}/playground/unload` | Stop the target's playground worker and free its memory. `204` |
| `GET` | `/runs/{id}/events?after_seq=&limit=` | Stored events after a sequence number |
| `GET` | `/runs/{id}/logs?tail_bytes=` | End of the runner's console log |
| `WS` | `/runs/{id}/events/stream?after_seq=` | Stored events, then live events until the run ends |
| `GET` | `/projects` | Projects with run, active-run and preset counts and last activity |
| `POST` | `/projects` | Create a project: `{"name", "description"}`. `201`; `409` if the name exists |
| `GET` | `/projects/{name}` | A project with its dataset versions (from provenance records) and models (from `artifact.created` events) |
| `PATCH` | `/projects/{name}` | Change the description |
| `DELETE` | `/projects/{name}` | Delete an empty project. `204`; `409` while runs or presets refer to it |
| `GET` | `/presets?project=` | Presets, most recently updated first, optionally of one project. Each reports whether its spec is currently valid |
| `POST` | `/presets` | Save a preset: `{"name", "description", "project", "spec"}`. `201`; `409` if the name exists in that scope; `422` if the spec is not a YAML mapping |
| `GET` / `PUT` / `DELETE` | `/presets/{id}` | Read, replace or delete a preset |
| `GET` | `/models?name=&tag=&project=` | Registered model versions, by name and newest version first (3.7) |
| `GET` | `/models/{id}` | One registered artifact with its `ancestors`: the models it trained from |
| `PATCH` | `/models/{id}` | Change `tags` and `description` |
| `DELETE` | `/models/{id}` | Remove the entry; the files stay on the target. `204` |
| `GET` | `/auth/session` | The mode (`single` or `multi`), the sign-in `providers` and whether `password_login` is allowed, and, when signed in, the user (with its `source`), the CSRF token and the expiry. No token needed |
| `POST` | `/auth/login` | Sign in: `{"username", "password", "provider"}`; `provider` names an LDAP provider, empty for a local account. Sets the session cookie. `401` on bad credentials, `429` with `Retry-After` when throttled. No token needed |
| `GET` | `/auth/sso/{provider}/start?next=` | Start OIDC or SAML sign-in: sets the `__Host-nebulith_sso` cookie and redirects (`303`) to the provider. `next` must be a path on this server. No token needed |
| `GET` | `/auth/oidc/{provider}/callback` | Where the OIDC provider returns. Answers an HTML page that sets the session cookie and continues to `next`, or explains the failure (`401`) |
| `POST` | `/auth/saml/{provider}/acs` | Where the SAML provider posts its response (HTTP-POST binding); answers like the OIDC callback |
| `GET` | `/auth/saml/{provider}/metadata` | SAML service provider metadata to register at the identity provider |
| `POST` | `/auth/logout` | End the current session. `204` |
| `POST` | `/auth/password` | Change one's own password: `{"current", "new"}`. Other sessions end |
| `GET` / `POST` | `/auth/tokens` | One's API tokens, or create one: `{"name", "expires_days"}` (1–365, `null` for none, 90 by default). The token is returned once |
| `DELETE` | `/auth/tokens/{id}` | Revoke an API token. `204` |
| `GET` / `POST` | `/users` | Accounts; adding one is admin-only: `{"username", "display_name", "role", "password"}` |
| `GET` / `PATCH` | `/users/{username}` | One account; changing `display_name`, `role`, `active` or `password` is admin-only. `409` for changes that would leave no active admin |
| `GET` / `POST` | `/groups` | Groups, including the built-in `everyone`; creating one is admin-only |
| `GET` / `PATCH` / `DELETE` | `/groups/{name}` | One group; changes are admin-only. `everyone` cannot be changed or deleted |
| `GET` / `PUT` | `/projects/{name}/members` | A project's members, or add or change one: `{"kind": "user" \| "group", "name", "role"}`. Changes need the maintainer role |
| `DELETE` | `/projects/{name}/members/{kind}/{member}` | Remove a member. `204` |
| `GET` / `PUT` | `/targets/{name}/access` | Who may use a target: `{"groups", "roots"}`. Changes are admin-only |
| `GET` | `/audit?actor=&action=&since=&until=&before_seq=&limit=` | Audit entries, newest first. `action` matches exactly or as a prefix (`run` matches `run.submitted`). Admin-only |
| `GET` | `/audit/verify` | Check the hash chain: `{"valid", "entries", "broken_at"}`. Admin-only |
| `GET` | `/quotas` | Every quota. Admin-only (3.9) |
| `PUT` / `DELETE` | `/quotas/{kind}/{name}` | Set or remove the quota of a user or group: `{"max_concurrent_runs", "gpu_hours_per_month", "storage_bytes", "per_member"}`, `null` for no limit. Admin-only; `404` for unknown users and groups |
| `GET` | `/usage` | The caller's usage this month and each quota that applies, with the limits reached |
| `GET` | `/usage/{username}` | The same for any user. Admin-only |

`POST /runs` and `POST /specs/validate` take `{"spec": <object or YAML string>}`; `POST /runs` also takes `"target"` (default `local`), `"priority"` (−1000 to 1000, default 0) and an optional `"parent": {"id", "relation", "checkpoint"}` with relation `restart`, `rerun`, `resume` or `reproduce`. The parent must exist. Runs report it back as `parent`. Paths inside the spec refer to the target's filesystem and must be absolute.

### 3.1 Generation

```json
{
  "checkpoint": "/home/me/.nebulith/runs/r1/checkpoints/checkpoint-500",
  "messages": [{"role": "user", "content": "What is 17 + 25?"}],
  "settings": {
    "system_prompt": null, "max_new_tokens": 256, "temperature": 0.7, "top_p": 0.95,
    "top_k": 50, "repetition_penalty": 1.0, "seed": null, "chat_template": true
  }
}
```

`checkpoint` is `null` for the base model, or a `path` from `/runs/{id}/checkpoints`. Anything else returns `404`; a run trained from a config has no base model (`422`). The response is one JSON object per line:

| `type` | Fields |
| --- | --- |
| `queued` | `position`: requests ahead in the target's playground |
| `loading` | The worker started on this request and is loading weights if needed |
| `started` | `prompt_tokens`, `load_seconds` |
| `text` | `text`: the next piece of the answer |
| `done` | `completion_tokens`, `seconds`, `finish_reason` (`stop`, `length` or `cancelled`) |
| `error` | `message` |

`temperature: 0` decodes greedily. With `chat_template: false`, or for a tokenizer without a template, the system prompt and turns are joined as plain text and the model continues it. Closing the response stops generation at the next token.

### 3.2 Provenance

The runner records a run's provenance on the target once the model and data are loaded ([ADR-0012](adr/0012-projects-presets-and-provenance.md)):

| Field | Contents |
| --- | --- |
| `seed`, `data_seed`, `full_determinism` | The values the trainer used |
| `spec_sha256` | SHA-256 of the run's `spec.yaml` |
| `datasets[]` | `split`, `index`, `path`, `format`; `sha256`, `bytes` and `files` for local data; `revision` and resolved `commit` for Hub datasets |
| `model` | `source` and `name`; `revision` and resolved `commit` for Hub models; `fingerprint`, `bytes` and `files` for local directories |
| `software` | Nebulith, Python, platform, PyTorch with CUDA and cuDNN, key libraries, and every installed package |
| `hardware` | The snapshot taken at launch |
| `visible_devices`, `world_size` | Devices and processes the run used |

A file's hash is its SHA-256. A directory or glob hashes a `sha256sum`-style manifest of its files in sorted order.

### 3.3 Training engine

The control plane needs no PyTorch. The engine is the `engine` extra of the installed Nebulith: PyTorch, Transformers, TRL, PEFT, Accelerate, Datasets, bitsandbytes and safetensors. It is installed per target, on request ([ADR-0013](adr/0013-windows-installer-and-engine-provisioning.md)).

- **Status.** The agent reads package metadata and never imports PyTorch.
- **Recommended build.** It follows the NVIDIA driver's highest supported CUDA version and the oldest GPU's compute capability: `cu130`, `cu126`, or `cpu` with a reason. AMD on Linux gets `rocm7.2`, and macOS gets the default PyPI build.
- **Install.**
  - The agent runs `nebulith engine install --torch <variant>` as a background process and writes its log to `<runs>/.engine/install.log`.
  - Run submissions answer `409` until the install finishes.
  - When `NEBULITH_ENGINE_CONSTRAINTS` names a constraints file, every package is pinned to the versions the release was tested with. The desktop installer sets it.

| `install.state` | Meaning |
| --- | --- |
| `idle` | No install since the agent started |
| `running` | The install process is running; poll the status |
| `succeeded`, `failed` | Finished with `exit_code`; `log_tail` holds the end of the log |

### 3.4 Targets

`local` is built in. SSH targets are stored in the database with their own agent token ([ADR-0014](adr/0014-remote-targets-over-ssh.md)).

| `ssh` field | Meaning |
| --- | --- |
| `host`, `port`, `user` | Where to connect. An empty `user` falls back to the SSH config, then the local user name |
| `identity_file` | Private key on the control plane's machine. Empty uses the SSH agent and default keys |
| `python` | An interpreter on the target that already has the same `nebulith[agent]`. Empty creates a managed environment |
| `work_dir` | Agent, environment, token and runs on the target; `~/.nebulith` by default |
| `keepalive_seconds` | SSH keepalive interval |

| `state` | Meaning |
| --- | --- |
| `connecting` | Connecting, or installing and starting the agent; the first connection can take minutes |
| `connected` | The agent answers; requests to the target work |
| `offline` | Connecting failed or the agent stopped answering; `error` says why. Retried with backoff up to a minute, except after a changed host key |
| `untrusted` | The host key is unknown; `fingerprint` holds its SHA-256 fingerprint until the user trusts it |
| `stopped` | Cloud targets: no instance runs. One starts when a run waits; `error` says why an instance stopped or why none may start |
| `provisioning` | Cloud targets: the provider is starting an instance |

| `max_concurrent_runs` | Runs handed to the target's agent at once (1 by default, up to 64); more wait in the queue |

Requests to a target that is not `connected` answer `503` with the reason.

**Cloud targets** ([ADR-0029](adr/0029-cloud-gpu-instances-through-provider-plugins.md)) start one GPU instance through a provider plugin when a run waits, and stop it after `idle_minutes` without runs on it. Runs queue for them while no instance exists.

| `cloud` field | Meaning |
| --- | --- |
| `provider`, `options` | Provider plugin, such as `lambda-cloud`, and its settings, such as `region` and `instance_type`. Never credentials: providers read those from the control plane's environment |
| `user`, `python`, `work_dir`, `max_concurrent_runs` | As for SSH targets. `user` defaults to the provider's login name. Put `work_dir` on a persistent file system to keep run files when the instance stops |
| `idle_minutes` | Minutes without unfinished runs on the instance before it stops (15) |
| `boot_minutes` | Minutes an instance has to start before it is replaced (20) |
| `max_hourly_price` | US dollars. A pricier instance stops at once, and no other starts until the settings change |
| `max_hours_per_month` | Instance hours per calendar month (UTC). Once used, waiting runs are held |

`cloud_status` reports the target's `public_key`, which instances accept, the `instance` (`id`, `state`, `host`, `hourly_price`, `launched_at`, `message`), `hours_this_month` and `idle_since`. A waiting run's `hold_reason` follows the instance as it starts. When an instance disappears, the runs on it fail with the provider's reason. Instances are stopped only while the control plane runs; one left running across a shutdown is re-attached at the next start.

### 3.5 Queue

The control plane queues runs per target ([ADR-0016](adr/0016-run-queue-and-time-estimates.md)).

- **Slots.** A run holds one of its target's slots from the moment the agent accepts it until it pauses or ends, including while it waits to restart. `local` has `nebulith serve --max-concurrent-runs` slots (1 by default); an SSH target has `max_concurrent_runs`.
- **Order.** Higher `priority` first, then the earlier submission.
- **Dispatching.** On submission, when a run frees its slot, and every 5 seconds. A run that finds a free slot reaches the agent before `POST /runs` answers, so spec and launch errors still answer that request.
- **Waiting runs** have `status: queued`, `waiting: true` and no `directory`. Cancelling one never involves the agent. An agent that answers `409` (for example while it installs the engine) leaves the run waiting; a later refusal marks it `failed` with the reason.
- **Unreachable target.** Submitting to a target that is not `connected` still answers `503`.

### 3.6 Estimates

`throughput` in the estimate report is a rough figure: `tokens_per_second`, `seconds_per_step`, `steps` and `seconds` (empty when the length is unknown), `peak_tflops`, the assumed `utilization` and a `basis` such as `1 x NVIDIA GeForce RTX 4060`. `upper_bound` is true when the steps were derived from the line count of the training data, assuming every example fills `max_seq_length`.

### 3.7 Model registry

The control plane registers every `adapter`, `model`, `merged` and `gguf` artifact as it ingests the `artifact.created` event ([ADR-0018](adr/0018-model-registry-and-document-corpora.md)).

- **Versions.** Entries are grouped by the run's `metadata.name`. Each run that exports under a name gets the next `version`, shared by its artifacts.
- **Lineage.** `base_model` is the Hub id, the local path or `config`. `parent_id` names the registered full-weights model a run trained from, when its `model.path` is that model's path on the same target.
- **Tags** start as the run's `metadata.tags`.

### 3.8 Accounts and access

`nebulith serve` runs in one of two modes ([ADR-0019](adr/0019-server-mode-accounts-roles-and-audit.md)). Both go through the same permission checks.

- **Single user** (default, and what the desktop app starts). The session token stands for the built-in admin `local`. Items it creates have no owner.
- **Multi-user** (`--multi-user`). Callers sign in with an account. The first admin is created with `nebulith users add`.

**Roles.** An account has an instance role, and project roles directly or through groups; the highest applies.

| Instance role | May |
| --- | --- |
| `admin` | Everything: accounts, groups, targets, every project, the audit log |
| `maintainer` | Create projects, which makes them the project's maintainer |
| `user` | Run in projects where they are at least `user`, and in their personal space |
| `viewer` | Read projects where they are a member; never more than a project viewer |

| Project role | May |
| --- | --- |
| `viewer` | Read the project's runs, presets and models |
| `user` | Also submit runs and save presets, and change their own |
| `maintainer` | Also change everyone's items, the description and the members |

- Items without a project are personal: only their owner and admins see them.
- Runs, presets and models report their `owner`, and projects the caller's `role`.

**Targets.** Admins add, change, trust and remove targets and install engines. A target is used by admins and by members of its `access.groups`; `local` is shared with nobody by default. With `access.roots`, other callers may only browse, inspect and train from paths under those folders. Runs still execute as the target's account, so roots narrow what the interface offers rather than isolating data.

**Sessions.** The cookie `__Host-nebulith_session` is `HttpOnly`, `Secure` and `SameSite=Strict`, so multi-user mode needs HTTPS in front of the server. Sessions end after 30 idle minutes or 12 hours (`--session-idle-minutes`, `--session-hours`). The database keeps only hashes of session and API tokens.

**Sign-in throttling.** Five failures for one username, or twenty from one address, within 15 minutes answer `429` for 15 minutes.

**Passwords.** 12 to 128 characters after NFKC normalisation, not a common password, not containing the username; `--password-blocklist` adds more. They are stored as scrypt hashes.

**Single sign-on.** `nebulith serve --auth-config auth.yaml` adds OIDC, SAML 2.0 and LDAP providers ([ADR-0020](adr/0020-single-sign-on-postgresql-and-server-deployment.md)). A provider's identity (provider, subject) is linked to one account. The first sign-in creates the account unless one with that name exists already; `nebulith users link` links existing accounts. `mapping.roles` and `mapping.groups` keep roles and group memberships in step with the provider's groups. OIDC and SAML sign-ins are single-use and bound to the browser that started them.

**Audit log.** Sign-ins, account, group, member and target changes, run actions, data browsing and inspection, exports and refused requests are appended to `audit_events`. Each entry holds the SHA-256 hash of the one before it, and database triggers refuse updates and deletes.

### 3.9 Quotas

Admins limit concurrent runs, GPU hours per calendar month (UTC) and storage, per user or per group ([ADR-0025](adr/0025-quotas-on-gpu-hours-concurrent-runs-and-storage.md)). Quotas apply in multi-user mode.

- **Group quotas.** The members share the limits as one pool unless `per_member` is set. A quota on `everyone` caps all users together. Every quota that applies must allow an action.
- **GPU hours.** The run's GPUs (`nodes × gpus_per_node`) times the time it was active, from `run.started` or `run.resumed` until it pauses, restarts or ends. Runs report it as `gpu_hours`.
- **Storage.** The agent measures each run's files after checkpoints and exports and when the run stops. Runs report it as `storage_bytes`.
- **Enforcement.**
  - **Submission.** Submitting is refused with `403` when storage is used up, or when GPU hours are used up and the run asks for GPUs.
  - **Queue.** Waiting runs over a concurrency or GPU-hour limit stay queued, and report why in `hold_reason`.
  - **Resume.** Resuming is refused while a quota would hold the run.
  - **Running runs.** They are never stopped.

## 4. Agent API (`/v1`)

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/info` | Agent version, host and runs directory |
| `GET` | `/hardware` | Hardware snapshot |
| `GET` | `/plugins` | Installed plugins, with package, version and load errors |
| `POST` | `/estimate` | Memory estimate and advice for a spec |
| `GET` | `/engine` | Training engine status (3.3) |
| `POST` | `/engine/install` | Start `nebulith engine install` in the background. `202`; `409` while a run is active or an install is running |
| `GET` | `/files?path=` | Directory listing |
| `POST` | `/datasets/inspect` | Dataset report, computed in the inspection worker |
| `POST` | `/models/inspect` | Model report |
| `POST` | `/runs` | Launch a run: `{"run_id", "spec"}`. `202` with the run |
| `GET` | `/runs` | All runs in the runs directory, including ones started from the CLI |
| `GET` | `/runs/{id}` | One run |
| `POST` | `/runs/{id}/cancel` | Terminate the runner; escalate to kill after a grace period |
| `POST` | `/runs/{id}/pause` | Write `pause.request`; the runner checkpoints at the end of the step and emits `run.paused` |
| `POST` | `/runs/{id}/resume` | Append `run.resumed`, then relaunch the runner with `--resume-from` the pause checkpoint |
| `GET` | `/runs/{id}/checkpoints` | Retained `checkpoints/checkpoint-<n>` and `artifacts/{adapter,model,merged}` directories, with weights kind and size |
| `GET` | `/runs/{id}/usage` | Disk space of the run folder and of an output folder outside it: `{"bytes", "files", "checkpoint_bytes"}`. Links are not followed |
| `DELETE` | `/runs/{id}/files?scope=` | Delete `checkpoints`, or every output (`outputs`: checkpoints, artifacts, tokenizer), of a finished run, unlinking rather than following links. Returns the new usage; `409` while the run is active |
| `POST` | `/runs/{id}/generate` | Stream generation from the playground worker (3.1) |
| `POST` | `/playground/unload` | Stop the playground worker |
| `GET` | `/runs/{id}/events?after_seq=&wait=&limit=` | Long-poll for events; the response includes the run state |
| `GET` | `/runs/{id}/logs?tail_bytes=` | End of the runner's console log |

The agent is started with its token in `NEBULITH_AGENT_TOKEN` (never on the command line) and holds an exclusive lock on its runs directory, so two agents cannot manage the same runs. On start-up it adopts runners that outlived a previous agent, identified by PID and process start time in `runs/<id>/runner.json`.

### 4.1 Inspection

A dataset inspection request names one source and the parts of the spec that change what the model sees:

```json
{
  "source": {"path": "/data/chat.jsonl", "format": "jsonl", "columns": {"messages": "dialog"}},
  "schema": "chat",
  "model": {"source": "hf", "id": "Qwen/Qwen3-0.6B"},
  "tokenizer": {},
  "preprocessing": {"max_seq_length": 2048, "completion_only_loss": true},
  "sample_rows": 1000,
  "preview_rows": 25
}
```

`schema` may be omitted to detect it. The report's `columns_used` is the mapping training would apply; `suggested_columns` fills fields the spec leaves unmapped and is used for the preview until it is applied. Each sample has one view per training sequence (two for preference data); each view is a list of segments marked `trained` or context, as the trainer masks them. Findings carry a severity, a count and example record numbers. A source that cannot be read at all returns `422` with the reason; a target without the `engine` extra can still be browsed and read, but reports no token counts.

Model reports never download weights: local models are read from `config.json` and safetensors headers; Hub models from the Hub API and `config.json`. `trainable` is false when a finding is an error: GGUF files, pre-quantized GPTQ or AWQ builds, missing weights or config, encoder-only architectures, gated repositories without access, or repository code without `trust_remote_code`.

## 5. Serving the web UI

| `nebulith serve` option | Effect |
| --- | --- |
| `--web-dir <dist>` | Serves the built web UI at `/`. Unknown paths outside `/api` return `index.html` for client-side routes; responses carry a strict Content Security Policy |
| `--allow-origin <origin>` | Allows a browser origin to call the API (CORS). The desktop shell passes its webview origins |
| `--parent-pid <pid>` | Hidden. Exits when that process ends; the desktop shell passes its own PID |

The TypeScript client in `apps/web/src/lib/api` is generated from this API's OpenAPI document by `pnpm codegen`. The hardware snapshot and estimate report are typed wire models in `nebulith.protocol`, so they appear in the generated types.

## 6. Ingestion

For every run that is not terminal, the control plane keeps one long-poll loop: it requests events after the last stored `seq`, stores them and the new state in one transaction, then publishes them to UI subscribers. Connection errors back off from 1 to 10 seconds and resume from the stored `seq`. On start-up the control plane resumes a loop for every non-terminal run.
