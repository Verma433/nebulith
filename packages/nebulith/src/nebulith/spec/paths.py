from collections.abc import Iterator
from pathlib import Path
from typing import Any

from nebulith.spec.changes import with_changes
from nebulith.spec.data import DatasetSource
from nebulith.spec.issues import SpecIssue
from nebulith.spec.job import TrainingJob
from nebulith.spec.model import ConfigModel, LocalModel
from nebulith.spec.output import GgufExport
from nebulith.spec.training import Grpo, ModelReward, PythonReward, Rloo


def resolve_paths(job: TrainingJob, base: Path) -> TrainingJob:
    def absolute(path: str) -> str:
        candidate = Path(path).expanduser()
        return str(candidate if candidate.is_absolute() else (base / candidate).resolve())

    def sources(items: list[DatasetSource]) -> list[dict[str, Any]]:
        return [
            item.model_dump(mode="json") | ({"path": absolute(item.path)} if item.on_target else {})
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
    benchmarks = job.evaluation.benchmarks
    if benchmarks is not None and benchmarks.include_path:
        changes["evaluation.benchmarks.include_path"] = absolute(benchmarks.include_path)
    if job.evaluation.sets:
        changes["evaluation.sets"] = [
            item.model_dump(mode="json") | {"path": absolute(item.path)}
            for item in job.evaluation.sets
        ]
    if any(isinstance(export, GgufExport) and export.llama_cpp for export in job.output.exports):
        changes["output.exports"] = [
            export.model_dump(mode="json")
            | (
                {"llama_cpp": absolute(export.llama_cpp)}
                if isinstance(export, GgufExport) and export.llama_cpp
                else {}
            )
            for export in job.output.exports
        ]
    objective = job.training.objective
    if isinstance(objective, Grpo | Rloo):
        changes["training.objective.rewards"] = [
            reward.model_dump(mode="json")
            | (
                {"path": absolute(reward.path)}
                if isinstance(reward, PythonReward)
                or (isinstance(reward, ModelReward) and reward.path.startswith((".", "~")))
                else {}
            )
            for reward in objective.rewards
        ]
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
            if item.on_target:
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
    for index, item in enumerate(job.evaluation.sets):
        yield f"evaluation.sets[{index}].path", item.path
    benchmarks = job.evaluation.benchmarks
    if benchmarks is not None and benchmarks.include_path:
        yield "evaluation.benchmarks.include_path", benchmarks.include_path
    for index, export in enumerate(job.output.exports):
        if isinstance(export, GgufExport) and export.llama_cpp:
            yield f"output.exports[{index}].llama_cpp", export.llama_cpp
    yield from _reward_paths(job)


def _reward_paths(job: TrainingJob) -> Iterator[tuple[str, str]]:
    objective = job.training.objective
    if not isinstance(objective, Grpo | Rloo):
        return
    for index, reward in enumerate(objective.rewards):
        location = f"training.objective.rewards[{index}].path"
        match reward:
            case PythonReward(path=path):
                yield location, path
            case ModelReward(path=path) if path.startswith("."):
                yield location, path
            case _:
                pass


def local_paths(job: TrainingJob) -> list[str]:
    """Paths on the compute target that the spec reads or writes."""
    return [value for _location, value in _filesystem_paths(job)]
