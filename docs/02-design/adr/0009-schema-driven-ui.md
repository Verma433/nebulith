# ADR-0009: Schema-driven job spec form; the server is the validation authority

- **Status:** Accepted
- **Date:** 2026-12-06
- **Refines:** [ADR-0002](0002-desktop-shell-tauri-react.md), [ADR-0006](0006-declarative-job-spec.md)

## Context

The job spec has more than 150 parameters across unions (model source, objective, environment, exports), nullable sections and lists. SRS CFG-6, CFG-9 and USE-1 require every parameter to be editable, with a description, range, default and documentation link. Architecture §7.3 planned React Hook Form with Zod schemas generated from the JSON Schema, and Monaco for YAML.

Generating Zod schemas would duplicate the spec's semantic rules (for example "fp16 with bfloat16 weights") in TypeScript, and the two copies would drift.

## Decision

- The form is rendered from the JSON Schema the control plane publishes at `/api/v1/specs/schema`. A classifier maps each schema node to a field kind: text, number, boolean, enum, object, discriminated union, list, map, choice or raw JSON. Adding a spec field needs no UI change.
- The schema publishes the defaults of union and collection fields built by factories, so the form shows what an omitted value means.
- The draft spec holds only values the user set. Choosing a value equal to its default removes it, so exported YAML stays minimal.
- Validation runs on the server through `/api/v1/specs/validate`, debounced while editing. Issue paths (`data.train[0].path`) map to fields. The UI does no validation of its own.
- The YAML editor and the form edit the same draft. YAML uses a plain editor with line-numbered parse errors; Monaco with schema completion is deferred to CFG-13 (v0.2).
- Components are written in-house on native elements (`<select>`, `<input type="radio">`, `<fieldset>`) with Tailwind, instead of adding Radix, until a primitive needs it.
- In server mode the control plane serves the built UI (`nebulith serve --web-dir`) with a strict Content Security Policy. The desktop shell loads the UI from its own origin and calls the control plane over loopback, allowed by `--allow-origin`.

## Consequences

- One source of truth for fields, help text, defaults and rules: the Python spec models.
- Every edit costs a validation round trip (~5 ms on loopback). Acceptable for a local or LAN control plane.
- Generic labels come from field keys (`gpus_per_node` → "GPUs per node"); a few acronyms are mapped by hand.
- Generated artifacts (`openapi.json`, `job-spec.schema.json`, `schema.d.ts`) are checked into `apps/web` and verified by a test and by CI, so the UI cannot drift from the API.
