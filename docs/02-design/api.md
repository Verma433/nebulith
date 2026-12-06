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
- Every request carries `Authorization: Bearer <token>`. Browsers cannot set headers on WebSocket upgrades, so UI streams send the token as the WebSocket subprotocol pair `nebulith.v1, bearer.<token>`; the server answers with `nebulith.v1`. Tokens never appear in URLs.
- Both servers bind to `127.0.0.1` by default. In desktop mode the port is random and announced through a ready file.
- Errors use a `detail` field. Spec problems return `422` with `detail` as a list of issues: `{"path", "message", "code", "severity"}`.
- Run IDs match `^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$`, so they can never escape the runs directory.

## 2. Run status

```text
queued ──▶ provisioning ──▶ running ──▶ succeeded | failed | cancelled
```

| Status | Meaning | Set by |
| --- | --- | --- |
| `queued` | Stored by the control plane, not yet accepted by an agent | Control plane |
| `provisioning` | The agent has launched the runner; no `run.started` event yet | Agent |
| `running` | `run.started` received | Event |
| `succeeded` / `failed` / `cancelled` | Terminal event received | Event |

Status is derived from the event log by one reducer (`nebulith.events.RunState`), used by both the agent and the control plane. A runner that exits without a terminal event gets one written by the agent: `run.cancelled` if a cancel was requested, otherwise `run.failed`.

## 3. Control plane API (`/api/v1`)

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Liveness and version. No token needed |
| `GET` | `/specs/schema` | JSON Schema of the job spec, with field help and docs links |
| `POST` | `/specs/validate` | Validate a spec; returns errors and warnings without submitting |
| `GET` | `/targets` | Registered compute targets and whether they are reachable |
| `GET` | `/targets/{name}/hardware` | Hardware snapshot of a target |
| `POST` | `/targets/{name}/estimate` | Memory estimate and advice for a spec on that target |
| `POST` | `/runs` | Submit a spec to a target. `201` with the run |
| `GET` | `/runs` | Runs, newest first |
| `GET` | `/runs/{id}` | One run |
| `POST` | `/runs/{id}/cancel` | Request cancellation |
| `GET` | `/runs/{id}/events?after_seq=&limit=` | Stored events after a sequence number |
| `GET` | `/runs/{id}/logs?tail_bytes=` | End of the runner's console log |
| `WS` | `/runs/{id}/events/stream?after_seq=` | Stored events, then live events until the run ends |

`POST /runs` and `POST /specs/validate` take `{"spec": <object or YAML string>}`; `POST /runs` also takes `"target"` (default `local`). Paths inside the spec refer to the target's filesystem and must be absolute.

## 4. Agent API (`/v1`)

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/info` | Agent version, host and runs directory |
| `GET` | `/hardware` | Hardware snapshot |
| `POST` | `/estimate` | Memory estimate and advice for a spec |
| `POST` | `/runs` | Launch a run: `{"run_id", "spec"}`. `202` with the run |
| `GET` | `/runs` | All runs in the runs directory, including ones started from the CLI |
| `GET` | `/runs/{id}` | One run |
| `POST` | `/runs/{id}/cancel` | Terminate the runner; escalate to kill after a grace period |
| `GET` | `/runs/{id}/events?after_seq=&wait=&limit=` | Long-poll for events; the response includes the run state |
| `GET` | `/runs/{id}/logs?tail_bytes=` | End of the runner's console log |

The agent is started with its token in `NEBULITH_AGENT_TOKEN` (never on the command line) and holds an exclusive lock on its runs directory, so two agents cannot manage the same runs. On start-up it adopts runners that outlived a previous agent, identified by PID and process start time in `runs/<id>/runner.json`.

## 5. Serving the web UI

| `nebulith serve` option | Effect |
| --- | --- |
| `--web-dir <dist>` | Serves the built web UI at `/`. Unknown paths outside `/api` return `index.html` for client-side routes; responses carry a strict Content Security Policy |
| `--allow-origin <origin>` | Allows a browser origin to call the API (CORS). The desktop shell passes its webview origins |
| `--parent-pid <pid>` | Hidden. Exits when that process ends; the desktop shell passes its own PID |

The TypeScript client in `apps/web/src/lib/api` is generated from this API's OpenAPI document by `pnpm codegen`. The hardware snapshot and estimate report are typed wire models in `nebulith.protocol`, so they appear in the generated types.

## 6. Ingestion

For every run that is not terminal, the control plane keeps one long-poll loop: it requests events after the last stored `seq`, stores them and the new state in one transaction, then publishes them to UI subscribers. Connection errors back off from 1 to 10 seconds and resume from the stored `seq`. On start-up the control plane resumes a loop for every non-terminal run.
