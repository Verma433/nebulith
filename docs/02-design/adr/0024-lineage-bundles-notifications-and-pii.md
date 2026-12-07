# ADR-0024: Lineage graph, project bundles, notifications and PII redaction

- **Status:** Accepted
- **Date:** 2026-12-07
- **Refines:** [ADR-0006](0006-declarative-job-spec.md), [ADR-0012](0012-projects-presets-and-provenance.md), [ADR-0018](0018-model-registry-and-document-corpora.md)

## Context

The last v0.3 iteration covers four requirements:

- **PRJ-4:** a visual lineage graph, from dataset to run to checkpoint to exported model.
- **PRJ-5:** archiving a whole project and importing it as a portable bundle.
- **MON-7:** desktop or e-mail notifications when a run completes or fails.
- **DAT-12:** an optional pass that detects and redacts personal data.

Most of what these need is already recorded:

- Runs record their provenance (datasets with hashes or commits, base model) as an event.
- Checkpoints and exports are announced as events.
- The model registry links models to the runs that exported them and to their parent models.
- Runs link to the run they were restarted, resumed or reproduced from.

## Decision

### The lineage graph is derived, not stored

- **API.** `GET /projects/{name}/lineage` builds the graph on request from runs, their provenance, checkpoint and artifact events, and registered models.
- **Nodes.** Datasets (one per path and content version), base models, runs, checkpoints, exports and registered model versions.
- **Edges.**
  - `trained_on` and `validated_on`: dataset to run.
  - `started_from`: base model to run, or registered model to run when a run starts from a model folder the registry knows.
  - `saved`: run to checkpoint.
  - `exported`: run to export or registered model.
  - `fine_tuned`: parent model to child model.
  - The run relation (`restart`, `rerun`, `resume`, `reproduce`) links a run to its parent run, or to the checkpoint it resumed from.
- **Checkpoints.** Each run shows its 8 most recent checkpoints, plus any checkpoint another run started from, so long runs do not flood the graph.
- **Interface.** The Project page draws the graph with a layered layout. Each node sits one column after its furthest source, and nodes are ordered by their sources' positions. Run nodes link to the run.
- **Why derived.** Nothing new is written, so the graph covers runs recorded before this version, and it can never disagree with the records it summarizes.

### Project bundles carry records, not weights

- **Export.** `GET /projects/{name}/bundle` returns a zip with:
  - `manifest.json`: format, version, project name and description, Nebulith version, export time;
  - `runs.jsonl`, `presets.jsonl`, `models.jsonl`;
  - `events/<run>.jsonl`, the full event log of each run.

  Anyone who can view the project can export it. Exports are audited.
- **Import.** `POST /projects/import` takes the zip as the request body, optionally with `name` to import under another name. It needs the right to create projects.
  - Runs, presets and models get new IDs. Parent links within the bundle are remapped, and links to records outside it are dropped.
  - Specs are rewritten to the new project name.
  - The importer becomes the owner and the project's maintainer.
  - Runs that were not finished are recorded as cancelled, because no agent of this server runs them.
  - An existing project name is a conflict.
- **Limits.** The importer refuses:
  - bundles over 512 MiB or that unpack to over 4 GiB;
  - more than 100,000 files;
  - unknown formats and newer bundle versions;
  - malformed records.

  It reads known entries in memory and never extracts paths to disk.
- **Weights stay on their targets.** Checkpoint and export paths are kept as references. Weights can be tens of gigabytes and already live on shared storage or the Hub, and the provenance in the bundle pins what is needed to rebuild them.
- **Members are not exported.** Accounts and groups belong to the server. The importer adds members on the new server.

### Notifications: browser notifications and e-mail from the server

- **Desktop.** Settings has a switch for desktop notifications, which asks the browser or desktop app for permission.
  - While the window is open, the interface watches the run list. It announces each run that moves from active to succeeded, failed or cancelled.
  - The notification names the outcome, progress and error. Clicking it opens the run.
  - The setting is stored per browser.
- **E-mail.**
  - **Recipients.** `notifications.email` in a job spec lists up to 10 recipients, and `notifications.on` lists the outcomes (succeeded and failed by default).
  - **Sending.** When a run reaches one of those outcomes, the server sends one message. This covers runs that fail on the agent, runs the control plane fails, and queued runs that are cancelled. Sending happens in the background, and failures are logged, never raised.
  - **SMTP settings.** SMTP is configured through `NEBULITH_SMTP_*` variables: host, port, security, username, password, sender, allowed recipient domains and the public URL used for links.
  - **Security.**
    - The connection uses STARTTLS or TLS with certificate checks.
    - Plain SMTP is allowed only to a relay on the same machine, and never with a password.
    - Administrators can limit recipients to their domains, so a spec cannot make the server mail arbitrary addresses.
- **Why not native desktop notifications.** A native notification plugin in the desktop shell would add a Rust dependency, and it would do nothing for browser users of a shared server. The web Notification API works in browsers and in the desktop app's webview.

### `data.preprocessing.pii` detects and redacts personal data

- **Kinds.** E-mail addresses, phone numbers, IPv4 addresses, card numbers, IBANs and US social security numbers.
- **How it detects.** Regular expressions with checks that cut false positives:
  - Luhn for card numbers and mod-97 for IBANs;
  - valid SSN ranges;
  - octet ranges for IP addresses;
  - digit counts and separators for phone numbers, so dates, versions and plain numbers do not match.
- **Actions.**
  - `redact` (the default) replaces matches with a placeholder (`[EMAIL]`) in every string of a sample, including message contents, before formatting and tokenization. Streamed datasets are redacted lazily.
  - `report` only counts.
- **Reporting.** In both modes, the runner scans the first 10,000 training samples and reports a diagnosis with the counts per kind.
- **Inspection.** Dataset inspection always looks for personal data in the sample it reads. It shows a warning, or a note when redaction is on.
- **Command line.** `nebulith data pii` counts matches in a file and can write a redacted copy, for cleaning data before it is shared.
- **Why patterns and not a model.** Named-entity models (Presidio, spaCy) would find names and addresses too, but they add large dependencies and models that must be downloaded. That conflicts with offline targets. The pattern set covers structured identifiers deterministically, and the spec leaves room for more kinds.

## Consequences

- A project can be moved between servers, archived before cleanup, or shared with a collaborator, with its full history and lineage.
- Users learn about finished runs without watching the interface, and teams can route results to e-mail.
- Training data can be cleaned of common identifiers without leaving Nebulith. Names, postal addresses and free-form identifiers are not detected; the documentation says so.
- The release bumps every version to 0.3.0, and the release script now refuses a build whose Helm chart or Dockerfile carries another version.
- **Tests.**
  - Unit tests cover detection, including lookalikes that must not match, redaction of nested messages, settings parsing and SMTP restrictions, the notification message, lineage building with checkpoints and registered models, and the layout.
  - Control-plane tests send an e-mail through a stub when a run finishes, check the lineage of a restarted run with exports, round-trip a project through a bundle under a new name, and refuse broken bundles.
  - A CPU integration test redacts e-mail addresses during training and checks the reported counts.
