# ADR-0008: HTTP long-polling between control plane and agent; shared protocol package

- **Status:** Accepted
- **Date:** 2026-12-06
- **Refines:** [ADR-0005](0005-agent-and-event-log.md)

## Context

ADR-0005 has the agent stream events to the control plane. The first implementation must choose a transport, and the control plane must parse agent responses even though `server` never imports `agent` (architecture §5.2).

## Decision

- The control plane reads events with HTTP long-polling: `GET /v1/runs/{id}/events?after_seq=<n>&wait=<seconds>`. The agent answers as soon as events after `n` exist, when the run reaches a terminal state, or when `wait` expires. Each response carries the run's current state.
- WebSocket remains the transport between the control plane and the web UI, where many small pushes to a browser matter.
- Wire models shared by agent and control plane live in `nebulith.protocol`, which imports only `spec`, `events` and `common`.
- The agent reconciles run state lazily on each request (process exit, missing terminal event) instead of running background watchers, so its state is a pure function of the run directory and the live processes.

## Consequences

- One request type, plain HTTP, travels through the SSH tunnel; no WebSocket upgrade through port forwards.
- Resuming after any disconnect is the same call with the last stored `seq`, so exactly-once ingestion needs no extra protocol.
- The agent can be tested in-process with an ASGI transport.
- Latency is one poll interval of the agent's file tail (250 ms) plus a round trip, within the 2-second target of ADR-0005.
- A run whose exit nobody asks about is recorded at the next request or at agent start-up; the control plane polls active runs continuously, so this is not observable in practice.

## Alternatives considered

- **WebSocket from agent to control plane:** needs reconnect and resume logic on both ends and a WebSocket-capable client in the control plane, for no gain at metric rates of a few events per second.
- **Server-sent events:** one-way and resumable, but adds a streaming parser and still needs a separate path for state.
- **Wire models inside `agent`:** would force `server` to import `agent`, breaking the layer rule.
