import importlib
import json
import math
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from importlib.util import find_spec
from pathlib import Path
from typing import Any, cast

from transformers import PreTrainedModel, PreTrainedTokenizerBase

from nebulith.engine.evaluation import SHARDED
from nebulith.events import EventSink, EventType
from nebulith.spec.evaluation import Benchmarks
from nebulith.spec.job import TrainingJob
from nebulith.spec.model import ModelArchitecture

BENCHMARKS_EXTRA = "nebulith[benchmarks]"
RESULTS_FILE = "results.json"
OFFLINE_VARIABLES = ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE")
_SKIPPED_KEYS = frozenset({"alias", "name", "sample_len", "samples"})


class MissingBenchmarkHarnessError(ImportError):
    def __init__(self) -> None:
        super().__init__(
            f"evaluation.benchmarks needs lm-evaluation-harness; install {BENCHMARKS_EXTRA}",
            name="lm_eval",
        )


def require_harness(job: TrainingJob) -> None:
    """Fail before the model loads when benchmarks are asked for but cannot run."""
    if job.evaluation.benchmarks is not None and find_spec("lm_eval") is None:
        raise MissingBenchmarkHarnessError


def run_benchmarks(
    job: TrainingJob,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    directory: Path,
    events: EventSink,
    *,
    step: int,
) -> dict[str, float]:
    """Score the trained model on lm-evaluation-harness tasks and report each metric."""
    settings = job.evaluation.benchmarks
    if settings is None:
        return {}
    if job.resources.effective_distribution in SHARDED:
        events.emit(
            EventType.DIAGNOSIS,
            {
                "code": "benchmarks_skipped",
                "message": "Benchmarks do not run with sharded (FSDP or DeepSpeed) training.",
                "suggestion": "Benchmark the exported model in a single-GPU run.",
            },
        )
        return {}
    with offline(enabled=settings.offline):
        results = _evaluate(job, settings, model, tokenizer)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / RESULTS_FILE
    path.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    scores = benchmark_scores(results.get("results", {}))
    events.emit(EventType.METRIC, scores, step=step)
    events.emit(
        EventType.ARTIFACT_CREATED,
        {"kind": "benchmarks", "path": str(directory), "bytes": path.stat().st_size},
    )
    return scores


def benchmark_scores(results: Mapping[str, Any]) -> dict[str, float]:
    """bench_<task>_<metric> for each numeric metric, without standard errors."""
    scores: dict[str, float] = {}
    for task, metrics in results.items():
        for key, value in cast(Mapping[str, Any], metrics).items():
            metric, _, _filter = str(key).partition(",")
            usable = isinstance(value, int | float) and not isinstance(value, bool)
            if metric in _SKIPPED_KEYS or metric.endswith("_stderr") or not usable:
                continue
            if math.isfinite(value):
                scores[f"bench_{_name(task)}_{_name(metric)}"] = round(float(value), 4)
    return scores


@contextmanager
def offline(*, enabled: bool) -> Iterator[None]:
    """Turns off Hugging Face downloads for the duration, also in already imported libraries."""
    if not enabled:
        yield
        return
    import datasets.config  # noqa: PLC0415
    import huggingface_hub.constants  # noqa: PLC0415

    saved_environment = {name: os.environ.get(name) for name in OFFLINE_VARIABLES}
    modules: list[Any] = [huggingface_hub.constants, datasets.config]
    saved_flags = [getattr(module, "HF_HUB_OFFLINE", None) for module in modules]
    os.environ.update(dict.fromkeys(OFFLINE_VARIABLES, "1"))
    for module in modules:
        module.HF_HUB_OFFLINE = True
    try:
        yield
    finally:
        for name, value in saved_environment.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        for module, flag in zip(modules, saved_flags, strict=True):
            module.HF_HUB_OFFLINE = flag


def _evaluate(
    job: TrainingJob,
    settings: Benchmarks,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, Any]:
    harness: Any = importlib.import_module("lm_eval")
    models: Any = importlib.import_module("lm_eval.models.huggingface")
    tasks: Any = importlib.import_module("lm_eval.tasks")
    seq2seq = job.model.architecture is ModelArchitecture.SEQ2SEQ
    harness_model = models.HFLM(
        pretrained=model,
        tokenizer=cast(Any, tokenizer),
        backend="seq2seq" if seq2seq else "causal",
        batch_size=settings.batch_size,
        max_length=job.data.preprocessing.max_seq_length,
    )
    limit = settings.limit
    was_training = model.training
    model.eval()
    try:
        results = harness.simple_evaluate(
            model=harness_model,
            tasks=list(settings.tasks),
            num_fewshot=settings.num_fewshot,
            limit=int(limit) if limit is not None and limit >= 1 else limit,
            log_samples=False,
            apply_chat_template=settings.apply_chat_template,
            task_manager=tasks.TaskManager(include_path=settings.include_path),
            random_seed=job.training.hyperparameters.seed,
            numpy_random_seed=job.training.hyperparameters.seed,
            torch_random_seed=job.training.hyperparameters.seed,
            fewshot_random_seed=job.training.hyperparameters.seed,
        )
    finally:
        model.train(was_training)
    if results is None:
        return {}
    kept = ("results", "groups", "configs", "versions", "n-shot", "n-samples", "higher_is_better")
    return {key: results[key] for key in kept if key in results}


def _name(text: str) -> str:
    return "".join(character if character.isalnum() else "_" for character in text).strip("_")
