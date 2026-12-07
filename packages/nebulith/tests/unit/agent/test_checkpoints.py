import json
from pathlib import Path

from nebulith.agent.checkpoints import list_checkpoints
from nebulith.common.runs import RunDirectory
from nebulith.protocol import CheckpointKind
from nebulith.spec import TrainingJob, with_changes


def _weights(path: Path, marker: str) -> None:
    path.mkdir(parents=True)
    (path / marker).write_text(json.dumps({}), encoding="utf-8")
    (path / "weights.safetensors").write_bytes(b"0" * 10)


def test_checkpoints_and_artifacts_are_listed_in_step_order(
    job: TrainingJob, tmp_path: Path
) -> None:
    run = RunDirectory(tmp_path / "run")
    _weights(run.root / "checkpoints" / "checkpoint-1000", "adapter_config.json")
    _weights(run.root / "checkpoints" / "checkpoint-500", "adapter_config.json")
    _weights(run.root / "artifacts" / "adapter", "adapter_config.json")
    _weights(run.root / "artifacts" / "merged", "config.json")
    (run.root / "checkpoints" / "checkpoint-1500").mkdir()
    (run.root / "checkpoints" / "runs").mkdir()

    listed = list_checkpoints(run, job)

    assert [(item.name, item.step, item.kind, item.weights) for item in listed] == [
        ("checkpoint-500", 500, CheckpointKind.CHECKPOINT, "adapter"),
        ("checkpoint-1000", 1000, CheckpointKind.CHECKPOINT, "adapter"),
        ("adapter", None, CheckpointKind.ARTIFACT, "adapter"),
        ("merged", None, CheckpointKind.ARTIFACT, "full"),
    ]
    assert listed[0].size_bytes == 12


def test_checkpoints_follow_a_configured_output_directory(job: TrainingJob, tmp_path: Path) -> None:
    output = tmp_path / "elsewhere"
    _weights(output / "checkpoints" / "checkpoint-7", "config.json")

    listed = list_checkpoints(
        RunDirectory(tmp_path / "run"), with_changes(job, {"output.dir": str(output)})
    )

    assert [item.path for item in listed] == [str(output / "checkpoints" / "checkpoint-7")]
