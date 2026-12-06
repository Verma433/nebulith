from collections.abc import Iterator
from pathlib import Path
from typing import Any

from nebulith.spec.changes import with_changes
from nebulith.spec.data import DataFormat, DatasetSource
from nebulith.spec.issues import SpecIssue
from nebulith.spec.job import TrainingJob
from nebulith.spec.model import ConfigModel, LocalModel


def resolve_paths(job: TrainingJob, base: Path) -> TrainingJob:
    def absolute(path: str) -> str:
        candidate = Path(path).expanduser()
        return str(candidate if candidate.is_absolute() else (base / candidate).resolve())

    def sources(items: list[DatasetSource]) -> list[dict[str, Any]]:
        return [
            item.model_dump(mode="json")
            | ({} if item.format is DataFormat.HF else {"path": absolute(item.path)})
            for item in items
        ]

    changes: dict[str, Any] = {"data.train": sources(job.data.train)}
    if job.data.validation.sources:
        changes["data.validation.sources"] = sources(job.data.validation.sources)
    match job.model:
        case LocalModel(path=path):
            changes["model.path"] = absolute(path)
        case ConfigModel(config=str() as path):
            changes["model.config"] = absolute(path)
        case _:
            pass
    tokenizer_path = job.tokenizer.path
    if tokenizer_path and tokenizer_path.startswith((".", "~")):
        changes["tokenizer.path"] = absolute(tokenizer_path)
    if job.output.dir:
        changes["output.dir"] = absolute(job.output.dir)
    return with_changes(job, changes)


def relative_paths(job: TrainingJob) -> list[SpecIssue]:
    return [
        SpecIssue(location, "must be an absolute path on the compute target", "relative_path")
        for location, value in _filesystem_paths(job)
        if not (value.startswith("~") or Path(value).is_absolute())
    ]


def _filesystem_paths(job: TrainingJob) -> Iterator[tuple[str, str]]:
    groups = [
        ("data.train", job.data.train),
        ("data.validation.sources", job.data.validation.sources),
    ]
    for prefix, items in groups:
        for index, item in enumerate(items):
            if item.format is not DataFormat.HF:
                yield f"{prefix}[{index}].path", item.path
    match job.model:
        case LocalModel(path=path):
            yield "model.path", path
        case ConfigModel(config=str() as path):
            yield "model.config", path
        case _:
            pass
    if job.tokenizer.path and job.tokenizer.path.startswith("."):
        yield "tokenizer.path", job.tokenizer.path
    if job.output.dir:
        yield "output.dir", job.output.dir
