# Web UI Design

| | |
| --- | --- |
| **Document** | Web UI design |
| **Version** | 0.1 |
| **Status** | Draft |
| **Related** | [architecture.md](architecture.md), [api.md](api.md), [ADR-0002](adr/0002-desktop-shell-tauri-react.md), [ADR-0009](adr/0009-schema-driven-ui.md), [ADR-0010](adr/0010-inspection-on-the-agent.md), [ADR-0011](adr/0011-run-control-lineage-and-playground.md), [ADR-0012](adr/0012-projects-presets-and-provenance.md) |

## 1. Pages

| Route | Page | Purpose | Requirements |
| --- | --- | --- | --- |
| `/runs` | Runs | All runs with status, queue state, progress, project, target and duration, filterable by project; select runs to compare; polls while any run is active | EXE-1, EXE-9, MON-1 |
| `/compare?runs=` | Compare | One metric of two to eight runs on a shared step axis, their final and best values, and the spec settings that differ | MON-5 |
| `/runs/{id}` | Run | Live summary, charts for every logged metric, GPU and host load, checkpoints, linked runs, logs, events, the accepted spec, the provenance record, GPU hours and disk space; pause, resume, cancel, restart, reproduce and edit-and-re-run; delete the checkpoints or outputs of a finished run; why a quota holds a waiting run | MON-1–MON-4, EXE-10, CKP-3, PRJ-2, PRJ-3, DAT-13, ADM-6 |
| `/runs/{id}/playground` | Playground | Chat with the base model and the run's checkpoints side by side | EVL-4, EVL-5 |
| `/new` | New run | Form and YAML editor for the job spec, validation, memory and speed estimate with applicable advice, queue priority, model details, dataset inspector, file browser, presets, submission | CFG-6, CFG-11, CFG-9, CFG-10, CFG-12, HW-2, HW-3, HW-4, HW-5, DAT-3–DAT-6, MOD-2, MOD-3, MOD-8, MOD-11 |
| `/projects` | Projects | Projects with run and preset counts; create a project | PRJ-1 |
| `/projects/{name}` | Project | The project's runs, presets, dataset versions and models; edit the description; start a run in the project | PRJ-1 |
| `/models` | Models | Registered model versions grouped by name, with artifacts, lineage, tags, size and target; edit tags, remove entries, start a run from a full-weights version | MOD-10 |
| `/presets` | Presets | Saved job specs: use, rename, move, duplicate, export as YAML, import, delete | CFG-11 |
| `/targets` | Targets | Connection state, detected hardware and the training engine per target, with engine installation; add, edit, trust, reconnect and remove SSH targets | HW-1, POR-4, EXE-2 |
| `/settings` | Settings | Theme, connection, notifications, about and licenses; usage in single-user mode | USE-3, CMP-2 |
| `/account` | Account | Multi-user mode: one's profile, roles and groups, usage against quotas, password change and API tokens | ADM-2, ADM-6, SEC-6 |
| `/admin/users` | Users | Admins: add accounts, change roles, deactivate, reset passwords | ADM-2, ADM-3 |
| `/admin/groups` | Groups | Admins: create groups, choose their members, delete them | ADM-3 |
| `/admin/quotas` | Quotas | Admins: limits on concurrent runs, GPU hours a month and storage per user or group; any user's usage | ADM-6 |
| `/admin/audit` | Audit log | Admins: entries filtered by actor and action, older pages on demand, chain verification | ADM-7 |

When the UI is opened in a browser it asks `/auth/session` which mode the server runs in. A multi-user server shows a sign-in page; a single-user server shows a connect screen that asks for the access token. The desktop shell supplies the connection itself.

### 1.0 Accounts and permissions

- **Sign-in.** The sign-in page lists the server's OIDC and SAML providers as buttons that start single sign-on and return to the page that was open. A select chooses between a Nebulith account and LDAP directories for the password form. Accounts from a provider see on the Account page that their password is managed there.
- **Navigation.** In multi-user mode the sidebar adds Account, an Administration section for admins and a footer with the signed-in user, their role and Sign out. Viewers do not see New run.
- **Gating.** Controls follow the same rules as the server (`features/session/access.ts`): run controls, preset and model edits, project settings and members, and target management show only to those who may use them. The server still checks every request; hiding a control is a convenience, not the protection.
- **Ownership.** Runs show who started them. Projects show the caller's role and, for maintainers, a Members card that adds users or groups with a project role.
- **Target sharing.** Admins share a target with groups and limit it to data folders from the Targets page. Other users see only the targets shared with them, without the management controls.
- **API tokens.** A new token is shown once with a copy button; the list shows names, creation, last use and expiry, and revokes tokens.

### 1.1 Preparing data and models

- **File browser.** Spec fields marked `browse` in the schema (dataset path, local model, tokenizer, chat template, output directory) get a button that browses the selected target's filesystem. Datasets can be a file or a whole folder.
- **Model details.** Under the model source, a panel shows architecture, parameter count (exact from safetensors, `≈` when estimated), context length, vocabulary, layers, data type, weights format and size, license, chat template and gating, refreshed as the model changes. Findings explain why a model cannot be trained.
- **Dataset inspector.** Each dataset in the form has an Inspect button. The dialog shows record counts, findings with example record numbers, the schema and a column mapping editor with suggestions, token-length statistics and a histogram against `max_seq_length`, and samples rendered as the model sees them: trained text highlighted, prompt context muted, special tokens marked, ligatures off. Changing the mapping or schema writes to the draft and re-inspects.
- **Code consent.** Turning on `trust_remote_code` or `hub_kernels` opens a dialog that names the model and the risk, and needs an explicit acknowledgement.

### 1.2 Controlling and comparing runs

- **Run controls.** Pause saves a checkpoint at the end of the current step and shows "Pausing…" until the runner exits; Resume continues the same run. Cancel works in any non-terminal state. Restart submits the same spec as a new linked run and opens it. Edit and re-run loads the spec into the new-run page, linked to this run.
- **Queue.** A run waiting for a free slot shows "waiting for a slot" in the runs list. Its page shows its position in the target's queue and lets the user change its priority; Cancel removes it from the queue. The new-run page sets the priority at submission.
- **Time remaining.** While a run trains, the summary projects the remaining time from the step rate measured since the latest start or resume. Before the run, the estimate panel shows a rough speed and duration with the basis and the utilization it assumes; durations derived from the data's line count are marked "at most".
- **Comparison.** Checkboxes in the runs list select up to eight runs, and "Compare" opens them. The page charts the chosen metric for every run, lists the final and the best value with its step (lowest for losses and perplexity, highest otherwise) and shows a table of the spec settings that differ. It reads stored events, so finished runs and runs on offline targets compare too.
- **System panel.** GPU utilization, memory, temperature and power per device, plus host CPU and memory, from the runner's `system` events. Values a device does not report show as "—". Charts of the same series use a time axis.
- **Checkpoints and exports.** Retained `checkpoint-<n>` folders and final exports, newest first, with weights kind and size. Each row opens the playground on that checkpoint or starts a new run from it. The resume dialog offers continuing training (full state) or a new schedule from the weights only; exports offer weights only. It warns when the checkpoint is already at `max_steps` and when both runs would share an output folder, and can open the spec for editing first.
- **Lineage.** A run started from another shows "restart of", "edited from" or "resumed from" with a link to its parent and the checkpoint. The parent lists its linked runs. On the new-run page a banner shows the pending link and can remove it.
- **Reproducibility.** The run page's Reproducibility tab shows the provenance record: seeds, dataset hashes, model commit or fingerprint, software and the hardware at launch. It lists what a reproduction pins and what it reads as it is now, downloads the record as JSON and starts the reproduction.
- **Projects and presets.** On the new-run page, existing projects can be picked under metadata, "Save as preset" stores the draft, and the starter menu lists templates and saved presets. A preset that is not a complete spec is marked Incomplete.
- **Remote targets.** "Add target" opens a dialog for an SSH target: name, host, port, user, identity file, and under Advanced an existing interpreter, the work folder and the number of concurrent runs. Each target shows a state badge: Connected, Connecting (with a note that the first connection installs the agent), Offline with the reason, or Host key not trusted. An untrusted target shows the key's fingerprint, how to check it on the machine, and a button to trust it. SSH targets can be edited (which reconnects them), reconnected and removed; removal is confirmed and refused while runs on the target are unfinished.
- **Training engine.** Each connected target on the Targets page has an Engine card. It shows Ready, Not installed or Installing, the installed PyTorch build, the recommended build with its reason, and the engine packages. Installing is a confirmed action, because it downloads several gigabytes. A select overrides the recommended build. While the install runs, the card polls and shows the end of its log, and it reports success or the exit code. The new-run page warns when the selected target has no engine and the spec uses the managed environment.
- **Plugins.** Below it, a Plugins card lists the target's plugins by extension point: the built-in torchtitan and Megatron-LM engines, and those of installed packages, with package, version and any load error.
- **Cloud targets.** The target dialog adds SSH machines or cloud instances. For cloud targets it asks for the provider, its options as JSON, a price limit per hour, instance hours per month, the idle minutes before the instance stops and, under Advanced, the work folder, login name, interpreter, concurrent runs and start timeout ([ADR-0029](adr/0029-cloud-gpu-instances-through-provider-plugins.md)). The target shows No instance or Starting instance while it has no agent, and a Cloud instance card: the instance with its state and message, address, price, start time, hours against the monthly limit, the idle stop, and the public key. Admins stop the instance from the card. The card warns that stopping deletes the instance's files.
- **Playground.** Up to four columns, each the base model or a checkpoint, answer the same conversation. Generation settings (system prompt, max new tokens, temperature, top-p, top-k, repetition penalty, seed, chat template) apply to every column. Answers stream with token counts and throughput; Stop cancels, Clear resets, and "Free GPU memory" stops the target's playground worker. A warning appears while a run is training on the same target.

## 2. Structure

```text
apps/web/src/
├── app/                 router, shell layout, providers
├── components/ui/       design system: buttons, inputs, cards, tabs, callouts, segmented control, dialog
├── features/
│   ├── admin/           users, groups, quotas and audit log pages
│   ├── connection/      connection store, connect page, desktop bridge
│   ├── files/           file browser dialog for paths on a target
│   ├── new-run/         draft store, templates, schema form, YAML editor, side panels,
│   │                    inspect/ (dataset inspector, model panel, code consent)
│   ├── playground/      conversation state, NDJSON stream reader, playground page
│   ├── presets/         presets page, list and save dialog
│   ├── projects/        projects list, project page and new-project dialog
│   ├── quotas/          quota form helpers and the usage card
│   ├── runs/            runs list, run page, event stream, metric and system charts, log viewer,
│   │                    checkpoints and resume dialog, lineage, reproducibility tab
│   ├── session/         sign-in page, account page, permission helpers
│   ├── targets/         targets and hardware, sharing dialog
│   ├── settings/        settings page
│   └── theme/           theme preference
└── lib/
    ├── api/             generated OpenAPI types, client, query hooks, errors
    └── spec/            generated job spec schema, schema classifier, path and YAML helpers
```

## 3. Data flow

- **Server state** goes through TanStack Query with one hook per endpoint (`lib/api/hooks.ts`, and `lib/api/account-hooks.ts` for accounts). A 401 from any request clears the stored connection, or returns to the sign-in page in multi-user mode.
- **Sessions.** In multi-user mode the server serves the UI, so same-origin requests carry the session cookie, and unsafe methods add `X-CSRF-Token` from `/auth/session`. No token is kept in the browser.
- **Generation** streams NDJSON over `fetch` (`features/playground/stream.ts`), one request per column; aborting the request stops generation.
- **Live runs** use one WebSocket per open run page (`features/runs/stream.ts`). The token travels as the `bearer.<token>` subprotocol; with a session the cookie authenticates the upgrade. After a drop the stream reconnects with exponential backoff and resumes from the last sequence number, so events are never duplicated or lost.
- **Client state** is in Zustand: the connection (session storage, or local storage when remembered), the theme (local storage) and the draft spec (session storage, so it survives navigation).
- **Charts** derive series from metric events. Known metrics are grouped (training and evaluation loss share a chart); any other numeric metric with two or more points gets its own chart; single values are listed as final metrics.

## 4. Accessibility and theming

- Light and dark themes from CSS variables, following the operating system by default. Colors meet WCAG 2.1 AA contrast for text.
- Every control has a label; tabs, segmented controls and switches support the keyboard; validation issues focus the field they refer to; a skip link leads to the main content.
- No web fonts or remote assets are loaded, so the UI works offline (SEC-1).

## 5. Testing

| Level | Tool | Scope |
| --- | --- | --- |
| Unit | Vitest | Schema classifier, path and YAML helpers, formatting, metric extraction, event stream reconnection, inspection requests, playground conversation state, reproduction pins, engine status summary |
| Component | Vitest + Testing Library | Spec form: rendering from the real schema, editing, unions, lists, optional groups, issues, browse and extension slots |
| End to end | Playwright | Real `nebulith serve` with the production build: connect, hardware and engine status, form and YAML sync, a CPU training run from template to charts, logs, events, the playground, restart and linked re-run, projects, presets and reproduction, dataset and model inspection, file browser, code consent |
