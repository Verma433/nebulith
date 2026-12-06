# ADR-0001: Single monorepo

- **Status:** Accepted
- **Date:** 2026-12-06

## Context

Nebulith has a web UI, a desktop shell and a Python package. They share one contract: the job spec schema and the REST API. Changes often span all three.

## Decision

Keep everything in one repository: `apps/web`, `apps/desktop`, `packages/nebulith`. Use a uv workspace for Python and a pnpm workspace for TypeScript. Generate the TypeScript API client and job spec types from the Python source in the same commit that changes them.

## Consequences

- One pull request changes the schema, the API and the UI together; CI catches drift.
- One version number and one changelog.
- CI must be path-aware to avoid running every job on every change.

## Alternatives considered

- **Separate repositories:** independent release cycles, but contract changes need coordinated releases across repositories.
