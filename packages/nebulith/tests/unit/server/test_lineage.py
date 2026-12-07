from datetime import UTC, datetime
from typing import Any

from nebulith.events import EventType
from nebulith.server.db import ModelRecord, RunRecord
from nebulith.server.lineage import MAX_CHECKPOINTS_PER_RUN, build_lineage

NOW = datetime(2026, 12, 7, tzinfo=UTC)


def _run(run_id: str, **fields: Any) -> RunRecord:
    return RunRecord(id=run_id, name=run_id, status="succeeded", created_at=NOW, **fields)


def _checkpoint(run_id: str, step: int) -> tuple[str, str, datetime, int | None, dict[str, Any]]:
    path = f"/runs/{run_id}/checkpoints/checkpoint-{step}"
    return (run_id, EventType.CHECKPOINT_SAVED.value, NOW, step, {"path": path})


def _model(model_id: str, run_id: str, path: str, **fields: Any) -> ModelRecord:
    return ModelRecord(
        id=model_id, name=run_id, version=1, kind="merged", run_id=run_id, path=path, **fields
    )


def _edges(lineage: Any) -> dict[tuple[str, str], str]:
    return {(edge.source, edge.target): edge.relation for edge in lineage.edges}


def test_a_resumed_run_starts_from_the_checkpoint_it_names() -> None:
    parent = _run("a")
    child = _run(
        "b",
        parent_id="a",
        parent_relation="resume",
        parent_checkpoint="/runs/a/checkpoints/checkpoint-2",
    )

    lineage = build_lineage([parent, child], [_checkpoint("a", 2), _checkpoint("a", 4)], [])

    edges = _edges(lineage)
    assert edges[("run:a", "checkpoint:a:checkpoint-2")] == "saved"
    assert edges[("checkpoint:a:checkpoint-2", "run:b")] == "resume"
    assert ("run:a", "run:b") not in edges


def test_only_recent_and_referenced_checkpoints_are_kept() -> None:
    steps = range(1, MAX_CHECKPOINTS_PER_RUN + 5)
    child = _run("b", parent_id="a", parent_relation="resume", parent_checkpoint="checkpoint-1")

    lineage = build_lineage([_run("a"), child], [_checkpoint("a", step) for step in steps], [])

    kept = sorted(node.label for node in lineage.nodes if node.kind == "checkpoint")
    assert len(kept) == MAX_CHECKPOINTS_PER_RUN + 1
    assert "checkpoint-1" in kept


def test_a_run_from_a_registered_model_continues_its_lineage() -> None:
    provenance = {
        "recorded_at": NOW.isoformat(),
        "spec_sha256": "0" * 64,
        "seed": 1,
        "data_seed": 1,
        "full_determinism": False,
        "datasets": [],
        "model": {"source": "local", "name": "D:\\models\\a\\merged\\"},
        "software": {"nebulith": "t", "python": "3.12", "platform": "t"},
    }
    events = [
        ("a", EventType.ARTIFACT_CREATED.value, NOW, None, {"kind": "merged", "path": "/m/a"}),
        ("b", EventType.RUN_PROVENANCE.value, NOW, None, provenance),
    ]
    models = [_model("m1", "a", "D:/models/a/merged"), _model("m2", "b", "/m/b", parent_id="m1")]

    lineage = build_lineage([_run("a"), _run("b")], events, models)

    edges = _edges(lineage)
    assert edges[("model:m1", "run:b")] == "started_from"
    assert edges[("model:m1", "model:m2")] == "fine_tuned"
    assert ("run:a", "artifact:a:merged:/m/a") in edges
