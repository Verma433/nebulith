# Web UI Design

| | |
| --- | --- |
| **Document** | Web UI design |
| **Version** | 0.1 |
| **Status** | Draft |
| **Related** | [architecture.md](architecture.md), [api.md](api.md), [ADR-0002](adr/0002-desktop-shell-tauri-react.md), [ADR-0009](adr/0009-schema-driven-ui.md) |

## 1. Pages

| Route | Page | Purpose | Requirements |
| --- | --- | --- | --- |
| `/runs` | Runs | All runs with status, progress, target and duration; polls while any run is active | EXE-1, MON-1 |
| `/runs/{id}` | Run | Live summary, charts for every logged metric, logs, events, the accepted spec; cancel and edit-and-re-run | MON-1, MON-3, MON-4, EXE-10, PRJ-3 |
| `/new` | New run | Form and YAML editor for the job spec, validation, memory estimate with applicable advice, submission | CFG-6, CFG-9, CFG-10, CFG-12, HW-2, HW-4, HW-5 |
| `/targets` | Targets | Connection state and detected hardware per target | HW-1 |
| `/settings` | Settings | Theme, connection, about and licenses | USE-3, CMP-2 |

A connect screen asks for the access token when the UI is opened in a browser. The desktop shell supplies the connection itself.

## 2. Structure

```text
apps/web/src/
├── app/                 router, shell layout, providers
├── components/ui/       design system: buttons, inputs, cards, tabs, callouts, segmented control
├── features/
│   ├── connection/      connection store, connect page, desktop bridge
│   ├── new-run/         draft store, templates, schema form, YAML editor, side panels
│   ├── runs/            runs list, run page, event stream, metric charts, log viewer
│   ├── targets/         targets and hardware
│   ├── settings/        settings page
│   └── theme/           theme preference
└── lib/
    ├── api/             generated OpenAPI types, client, query hooks, errors
    └── spec/            generated job spec schema, schema classifier, path and YAML helpers
```

## 3. Data flow

- **Server state** goes through TanStack Query with one hook per endpoint (`lib/api/hooks.ts`). A 401 from any request clears the stored connection.
- **Live runs** use one WebSocket per open run page (`features/runs/stream.ts`). The token travels as the `bearer.<token>` subprotocol. After a drop the stream reconnects with exponential backoff and resumes from the last sequence number, so events are never duplicated or lost.
- **Client state** is in Zustand: the connection (session storage, or local storage when remembered), the theme (local storage) and the draft spec (session storage, so it survives navigation).
- **Charts** derive series from metric events. Known metrics are grouped (training and evaluation loss share a chart); any other numeric metric with two or more points gets its own chart; single values are listed as final metrics.

## 4. Accessibility and theming

- Light and dark themes from CSS variables, following the operating system by default. Colors meet WCAG 2.1 AA contrast for text.
- Every control has a label; tabs, segmented controls and switches support the keyboard; validation issues focus the field they refer to; a skip link leads to the main content.
- No web fonts or remote assets are loaded, so the UI works offline (SEC-1).

## 5. Testing

| Level | Tool | Scope |
| --- | --- | --- |
| Unit | Vitest | Schema classifier, path and YAML helpers, formatting, metric extraction, event stream reconnection |
| Component | Vitest + Testing Library | Spec form: rendering from the real schema, editing, unions, lists, optional groups, issues |
| End to end | Playwright | Real `nebulith serve` with the production build: connect, hardware, form and YAML sync, a CPU training run from template to charts, logs, events and re-run |
