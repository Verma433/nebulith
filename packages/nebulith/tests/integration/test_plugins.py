import json
import os
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from plugin_packages import install_engine_stubs

from nebulith.agent.launchers import LocalLauncher
from nebulith.events import Event, EventType
from nebulith.spec import TrainingJob, with_changes

pytestmark = pytest.mark.slow

TinyJob = Callable[[dict[str, Any], str], TrainingJob]
EXAMPLES = Path(__file__).parents[4] / "examples"
TEXT = {"schema": "text", "train": [{"path": "x", "format": "jsonl"}]}


def _run(job: TrainingJob, runs: Path) -> tuple[list[Event], Path]:
    run = LocalLauncher(runs).submit(job)
    events = list(run.follow(interval=0.2))
    return events, run.directory.root


def _log(root: Path) -> str:
    return (root / "run.log").read_text(encoding="utf-8", errors="replace")[-4000:]


def _of(events: list[Event], kind: EventType) -> list[Event]:
    return [event for event in events if event.type is kind]


@pytest.fixture
def engine_stubs(tmp_path: Path, example_plugins: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    del example_plugins
    folder, megatron = install_engine_stubs(tmp_path / "engines")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(folder), os.environ["PYTHONPATH"]]))
    return megatron


def test_loader_tracker_and_exporter_plugins_join_a_transformers_run(
    tiny_job: TinyJob, example_plugins: Path, tmp_path: Path
) -> None:
    del example_plugins
    database = tmp_path / "corpus.db"
    rows = [
        json.loads(line)["text"]
        for line in (EXAMPLES / "datasets" / "tiny-text.jsonl").read_text("utf-8").splitlines()
    ]
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE documents (body TEXT)")
        connection.executemany("INSERT INTO documents VALUES (?)", [(row,) for row in rows])
    metrics = tmp_path / "metrics.csv"
    job = with_changes(
        tiny_job(TEXT, "plugins"),
        {
            "data.train": [
                {
                    "path": str(database),
                    "format": "plugin",
                    "loader": "sqlite",
                    "options": {"query": "SELECT body AS text FROM documents"},
                }
            ],
            "tracking.plugins": [{"plugin": "csv", "options": {"path": str(metrics)}}],
            "output.exports": [{"type": "plugin", "plugin": "checksums"}],
        },
    )

    events, root = _run(job, tmp_path / "runs")

    assert events[-1].type is EventType.RUN_FINISHED, _log(root)
    logged = metrics.read_text(encoding="utf-8").splitlines()
    assert any(",loss," in line for line in logged)
    assert logged[-1].endswith(",outcome_finished,1.0")
    (manifest,) = [
        e for e in _of(events, EventType.ARTIFACT_CREATED) if e.data["kind"] == "checksums"
    ]
    assert "model.safetensors" in Path(manifest.data["path"]).read_text(encoding="utf-8")


def test_torchtitan_runs_from_the_spec_and_reports_its_progress(
    tiny_job: TinyJob, engine_stubs: Path, tmp_path: Path
) -> None:
    del engine_stubs
    job = with_changes(
        tiny_job(TEXT, "torchtitan"),
        {
            "data.train": [
                {"path": str(EXAMPLES / "datasets" / "tiny-text.jsonl"), "format": "jsonl"}
            ],
            "training.engine": "torchtitan",
            "training.engine_options": {"flavor": "debugmodel", "dataset": "c4_test"},
            "checkpointing.strategy": "steps",
            "checkpointing.every": 2,
            "output.exports": [{"type": "plugin", "plugin": "checksums"}],
        },
    )

    events, root = _run(job, tmp_path / "runs")

    assert events[-1].type is EventType.RUN_FINISHED, _log(root)
    assert events[-1].data["global_step"] == 4
    losses = [(e.step, e.data["loss"]) for e in _of(events, EventType.METRIC) if "loss" in e.data]
    assert losses == [(1, 7.5), (2, 7.0), (3, 6.5), (4, 6.0)]
    assert [e.step for e in _of(events, EventType.CHECKPOINT_SAVED)] == [2, 4]
    kinds = {e.data["kind"]: e.data["path"] for e in _of(events, EventType.ARTIFACT_CREATED)}
    assert Path(kinds["torchtitan"]).name == "step-4"
    assert "model.pt" in Path(kinds["checksums"]).read_text(encoding="utf-8")
    assert (root / "torchtitan.toml").is_file()


def test_megatron_runs_from_the_spec_and_reports_its_progress(
    tiny_job: TinyJob, engine_stubs: Path, tmp_path: Path
) -> None:
    job = with_changes(
        tiny_job(TEXT, "megatron"),
        {
            "data.train": [{"path": str(tmp_path / "corpus_text_document"), "format": "text"}],
            "training.engine": "megatron",
            "training.engine_options": {"megatron_path": str(engine_stubs)},
            "training.hyperparameters.max_steps": 4,
            "tracking.log_every": 2,
            "checkpointing.strategy": "steps",
            "checkpointing.every": 2,
            "resources.gpus_per_node": 1,
        },
    )

    events, root = _run(job, tmp_path / "runs")

    assert events[-1].type is EventType.RUN_FINISHED, _log(root)
    losses = [(e.step, e.data["loss"]) for e in _of(events, EventType.METRIC) if "loss" in e.data]
    assert losses == [(2, 7.0), (4, 6.5)]
    assert [e.step for e in _of(events, EventType.CHECKPOINT_SAVED)] == [2, 4]
    arguments = json.loads((root / "megatron-arguments.json").read_text(encoding="utf-8"))
    assert arguments[arguments.index("--data-path") + 1] == str(tmp_path / "corpus_text_document")
