# ADR-0030: Stability promises for Nebulith 1.x

- **Status:** Accepted
- **Date:** 2026-12-07

## Context

- **The plan.** The v1.0 plan ends by freezing the job spec, the API and the plugin interfaces, so that 1.0 can promise stability.
- **Who relies on what.**
  - Specs are kept in projects, bundles and the provenance of finished runs, and are re-run months later.
  - Scripts and other tools call the REST API.
  - Plugins are written and kept private by other teams ([ADR-0028](0028-plugin-sdk-and-engine-adapters.md)).
- **What a promise needs.** Each of these needs a written rule for what may change in 1.x, and a check that catches a breaking change before it is released.

## Decision

### What 1.x keeps stable

| Interface | Promise for every 1.x release |
| --- | --- |
| Job spec `nebulith/v1` | A spec that 1.0 accepts is accepted, and trains the same way. |
| REST API `/api/v1` | Routes and methods remain. Requests that 1.0 accepts are accepted. Responses keep their fields and status codes. The event stream keeps its subprotocol and message types. |
| Plugin API 1 | The names in `nebulith.plugins.__all__` remain. Base classes keep their methods and signatures. Contexts and results keep their fields. |
| Command line | Commands and options remain. `--json` output keeps its fields. |
| Server data | The database upgrades itself on start, forward only. A 1.x control plane opens any earlier 1.x database. |

### What may change in 1.x

- **Additions.**
  - New optional spec fields whose default keeps the 1.0 behavior.
  - New enum values, new union variants and new routes.
  - New response fields: clients ignore fields they do not know, as the generated clients do.
  - New plugin groups, and optional methods with a default implementation.
- **Relaxations.** Wider limits, and fewer required fields in requests.
- **Checks.** New warnings. New errors only for specs that could not have trained, such as a combination that always crashed. Fixing a bug is not a break.
- **Deprecations.** A field or route may be deprecated: marked so in the schema and the documentation, and reported by a warning. It keeps working until 2.0.

### What is not covered

- **Internal modules.** Everything outside `nebulith.plugins`.
- **The agent protocol.** The control plane installs the agent of its own version on each target and refuses other versions ([ADR-0014](0014-remote-targets-over-ssh.md)), so the two always match.
- **Presentation.** The web interface, the desktop app, human-readable CLI output and the generated TypeScript types.

A change outside these promises needs `nebulith/v2`, `/api/v2` or plugin API 2. Version 2 of the spec would ship with a converter from `v1`.

### Contract snapshots enforce the promise

- **Snapshots.** At the 1.0 release, the job spec's JSON Schema, the OpenAPI document and a description of the plugin API are stored under `packages/nebulith/tests/contracts/v1.0/`.
- **The check.** It compares the current contracts with the snapshots and fails on a breaking change. It runs with every test run, and so before every release:

  | Contract | Breaking changes the check finds |
  | --- | --- |
  | Spec and request bodies | A removed field. A new required field. A removed enum value or union variant. A type that accepts less. A narrower limit (minimum, maximum, length, item count). |
  | Responses | A removed field. |
  | Routes | A removed route or method. A new required parameter. |
  | Plugin API | A removed public name. A changed method signature. A removed context field. |

- **What it cannot see.** It compares structure, not meaning. Behavior is covered by the test suite and by review: for example, that a default still means the same.
- **After a minor release.** New snapshots may be added next to the 1.0 ones, with `python packages/nebulith/tests/support/contract_checks.py packages/nebulith/tests/contracts/v1.1`. Every 1.x release is still checked against all of them.

## Consequences

- Users can rely on specs, scripts and plugins across 1.x upgrades. Release notes call out deprecations.
- Contributors find out in the test run when a change breaks a contract, with the path of the field, route or name.
- Some improvements must wait for 2.0, or arrive as additions next to what they replace.
