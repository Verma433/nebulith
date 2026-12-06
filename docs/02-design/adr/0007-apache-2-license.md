# ADR-0007: Apache License 2.0

- **Status:** Accepted
- **Date:** 2026-12-06

## Context

Nebulith will be open source. Target users include national labs, universities and companies, whose legal departments review licenses before adoption.

## Decision

License Nebulith under the Apache License 2.0. Accept contributions under the same license using the Developer Certificate of Origin (DCO sign-off).

## Consequences

- Permissive terms with an explicit patent grant, which institutional legal teams generally pre-approve.
- Compatible with the core dependencies (PyTorch BSD, Transformers/TRL/PEFT/Accelerate Apache 2.0, bitsandbytes MIT, Tauri MIT/Apache 2.0).
- Others may build closed products on Nebulith; the project relies on community and trademark rather than license terms for protection.
- GPL-licensed dependencies cannot be bundled in distributions; dependency licenses are checked in CI.

## Alternatives considered

- **MIT:** simpler, but no explicit patent grant.
- **AGPL-3.0:** protects against closed SaaS forks, but many companies and labs forbid AGPL software.
