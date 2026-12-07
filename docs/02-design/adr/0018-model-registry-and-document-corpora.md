# ADR-0018: Model registry and document corpora

- **Status:** Accepted
- **Date:** 2026-12-06

## Context

Two v0.2 requirements remain:

- **MOD-10:** a local model registry with versions, lineage from base to fine-tuned model, and tags.
- **DAT-10:** text extracted from PDF, DOCX, HTML and Markdown for continued pretraining.

Projects already list the artifacts their runs exported, but that list is derived from events each time. It has no versions or tags, and it cannot say which model a run started from.

## Decision

### The control plane registers models as runs export them

- **Storage.** A `models` table records each `artifact.created` event of kind `adapter`, `model`, `merged` or `gguf` as it is ingested. Each entry holds:
  - the run, target, kind, path and size;
  - the project;
  - tags, seeded from `metadata.tags`;
  - a description.
- **Versions.** Entries are grouped by the run's `metadata.name`. Every run that exports under a name gets the next version number, shared by all its artifacts.
- **Lineage.**
  - **Base model.** `base_model` is the Hub id, the local path or `config`.
  - **Parent.** When a run trains from a local path that is a registered full-weights model on the same target, `parent_id` points to that entry. The chain from any version back to its Hub base model follows from this.
- **Scope.** The registry holds references, not copies.
  - Deleting an entry leaves the files on the target.
  - Runs from before the registry existed are not added.
- **API.**
  - `GET /models` filters by name, tag and project.
  - `GET /models/{id}` returns the entry and its ancestors.
  - `PATCH /models/{id}` changes the tags and description.
  - `DELETE /models/{id}` removes the entry.
- **UI.**
  - A Models page groups versions by name and shows their lineage.
  - Tags can be edited.
  - "Train from this" starts a new-run draft from a full-weights version on its target.

### Documents are a dataset format

- **Format.** `format: documents` reads one file, or every PDF, DOCX, HTML, Markdown and text file under a folder. It yields one `text` row per document, so it needs the text schema.
- **Extraction.**
  - **Pure Python.** DOCX is read from its XML with the standard library. HTML is read with the standard library parser, skipping scripts and styles. Markdown markup is stripped.
  - **PDF.** PDF uses `pypdf`, part of the engine extra and of a new `documents` extra. Password-protected PDFs are refused.
- **CLI.** `nebulith data extract <path> -o corpus.jsonl` writes the same rows, with each document's relative path, so a corpus can be checked and versioned before training.
- **Inspection.** The dataset inspector previews documents like any other format.

## Consequences

- **Registry contents.** The registry fills as v0.2 runs finish. Moving or deleting files on a target leaves stale entries until they are removed.
- **Extraction quality.** It is plain text: scanned PDFs without a text layer yield nothing, and layout such as columns or tables is flattened. A corpus that needs OCR or layout analysis should be prepared with other tools and given as JSONL or text.
