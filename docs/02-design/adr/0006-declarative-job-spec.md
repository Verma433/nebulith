# ADR-0006: Declarative YAML job spec as the single source of truth

- **Status:** Accepted
- **Date:** 2026-12-06

## Context

Labs and universities need reproducible runs and must often submit work headless on clusters (C-2, EXE-12, PRJ-2). A GUI that holds configuration in its own state cannot meet either need.

## Decision

Every run is described by a versioned YAML document (`apiVersion: nebulith/v1`, `kind: TrainingJob`) defined by Pydantic models in `nebulith.spec`. The GUI is an editor for this document. The CLI runs it directly. The control plane stores both the submitted and the fully resolved spec with each run.

See [job-spec.md](../job-spec.md) for the format.

## Consequences

- Any run can be reproduced, diffed, reviewed in version control and shared between users.
- GUI and CLI cannot drift: both produce and consume the same document.
- The schema becomes a public contract: breaking changes require a new `apiVersion` and a migration.

## Alternatives considered

- **GUI-only configuration stored in the database:** simpler at first, but no headless path and no portable reproducibility.
- **Pass-through of raw library arguments:** maximum flexibility, but ties users to library internals and prevents validation.
