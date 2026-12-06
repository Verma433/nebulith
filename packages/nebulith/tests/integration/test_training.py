from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from nebulith.agent.launchers import LocalLauncher
from nebulith.events import Event, EventType
from nebulith.spec import TrainingJob, load_spec, with_changes
from nebulith.spec.paths import resolve_paths

EXAMPLES = Path(__file__).parents[4] / "examples"

pytestmark = pytest.mark.slow

TinyJob = Callable[[dict[str, Any], str], TrainingJob]


def _run(job: TrainingJob, runs: Path) -> tuple[list[Event], Path]:
    run = LocalLauncher(runs).submit(job)
    events = list(run.follow(interval=0.2))
    return events, run.directory.root


def _types(events: list[Event]) -> list[EventType]:
    return [event.type for event in events]


def _log(root: Path) -> str:
    return (root / "logs" / "runner.log").read_text(encoding="utf-8", errors="replace")


def test_tiny_pretraining_runs_end_to_end_on_cpu(tiny_job: TinyJob, tmp_path: Path) -> None:
    job = tiny_job(
        {
            "schema": "text",
            "train": [{"path": "../datasets/tiny-text.jsonl", "format": "jsonl"}],
            "preprocessing": {"max_seq_length": 64},
        },
        "pretrain",
    )

    events, root = _run(job, tmp_path / "runs")

    assert events[-1].type is EventType.RUN_FINISHED, _log(root)
    assert _types(events)[:2] == [EventType.RUN_STARTED, EventType.TRAIN_STARTED]
    losses = [e.data["loss"] for e in events if e.type is EventType.METRIC and "loss" in e.data]
    assert len(losses) >= 4
    artifacts = [e.data for e in events if e.type is EventType.ARTIFACT_CREATED]
    assert [artifact["kind"] for artifact in artifacts] == ["model"]
    assert (Path(artifacts[0]["path"]) / "config.json").is_file()
    assert [e.seq for e in events] == list(range(1, len(events) + 1))


def test_missing_data_fails_with_a_diagnosis(tiny_job: TinyJob, tmp_path: Path) -> None:
    job = tiny_job(
        {"schema": "text", "train": [{"path": str(tmp_path / "absent.jsonl"), "format": "jsonl"}]},
        "missing",
    )

    events, _ = _run(job, tmp_path / "runs")

    assert _types(events)[-2:] == [EventType.DIAGNOSIS, EventType.RUN_FAILED]
    assert events[-2].data["code"] == "data_error"


@pytest.mark.gpu
def test_qlora_sft_trains_and_exports_adapter(tmp_path: Path) -> None:
    spec = EXAMPLES / "specs" / "qlora-sft-small-gpu.yaml"
    job = with_changes(
        resolve_paths(load_spec(spec), spec.parent),
        {
            "training.hyperparameters.max_steps": 4,
            "evaluation.strategy": "no",
            "checkpointing.every": 1000,
            "output.exports": [{"type": "adapter"}],
        },
    )

    events, root = _run(job, tmp_path / "runs")

    assert events[-1].type is EventType.RUN_FINISHED, _log(root)
    started = next(e.data for e in events if e.type is EventType.TRAIN_STARTED)
    assert 0 < started["trainable_parameters"] < started["total_parameters"] / 10
    artifacts = [e.data for e in events if e.type is EventType.ARTIFACT_CREATED]
    assert [artifact["kind"] for artifact in artifacts] == ["adapter"]
    assert (Path(artifacts[0]["path"]) / "adapter_config.json").is_file()
