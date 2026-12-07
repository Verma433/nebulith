import re
from datetime import UTC, datetime
from pathlib import Path

from nebulith.common.runs import RunDirectory
from nebulith.protocol import CheckpointInfo, CheckpointKind
from nebulith.spec import TrainingJob

_CHECKPOINT = re.compile(r"^checkpoint-(\d+)$")
ARTIFACT_NAMES = ("adapter", "model", "merged")


def list_checkpoints(directory: RunDirectory, job: TrainingJob) -> list[CheckpointInfo]:
    output = directory.output_root(job.output.dir)
    found: list[CheckpointInfo] = []
    checkpoints = output / "checkpoints"
    if checkpoints.is_dir():
        for path in checkpoints.iterdir():
            match = _CHECKPOINT.match(path.name)
            if match and (info := _describe(path, CheckpointKind.CHECKPOINT, int(match[1]))):
                found.append(info)
    found.sort(key=lambda info: info.step or 0)
    for name in ARTIFACT_NAMES:
        info = _describe(output / "artifacts" / name, CheckpointKind.ARTIFACT, None)
        if info is not None:
            found.append(info)
    return found


def _describe(path: Path, kind: CheckpointKind, step: int | None) -> CheckpointInfo | None:
    if (path / "adapter_config.json").is_file():
        weights = "adapter"
    elif (path / "config.json").is_file():
        weights = "full"
    else:
        return None
    files = [file.stat() for file in path.rglob("*") if file.is_file()]
    return CheckpointInfo(
        name=path.name,
        path=str(path),
        kind=kind,
        step=step,
        weights=weights,
        size_bytes=sum(stat.st_size for stat in files),
        modified_at=datetime.fromtimestamp(max(stat.st_mtime for stat in files), UTC),
    )
