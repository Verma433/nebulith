# ADR-0003: Python and FastAPI for the control plane and agent

- **Status:** Accepted
- **Date:** 2026-12-06

## Context

The training runner must be Python because the ML ecosystem is Python. The control plane and agent could be written in another language (Go, Rust) for raw speed. Requirements emphasize safety and speed.

## Decision

Write the control plane and agent in Python 3.12 with FastAPI, Pydantic v2 and Uvicorn.

## Consequences

- The job spec is defined once in Pydantic and used by the control plane, agent and runner. No cross-language schema duplication, which is the most common source of validation bugs.
- Pydantic v2's Rust core gives fast, strict validation; FastAPI generates OpenAPI, from which the TypeScript client is generated.
- Control plane throughput is not the bottleneck: training time is dominated by GPU work, and the control plane handles at most hundreds of event streams.
- Async I/O (Uvicorn, asyncssh, async SQLAlchemy) handles many concurrent streams in one process.
- Strict typing (Pyright strict) and Ruff compensate for Python's dynamic nature.

## Alternatives considered

- **Go control plane + Python runner:** faster and single-binary, but the job spec would be defined twice and kept in sync by hand.
- **Rust control plane:** maximum performance and memory safety, but much slower development and the same schema duplication problem.
