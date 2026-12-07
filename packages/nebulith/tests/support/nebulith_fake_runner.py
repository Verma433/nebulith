import argparse
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from nebulith.common.runs import RunDirectory
from nebulith.data.digest import DatasetChangedError, dataset_digest, file_sha256, verify
from nebulith.events import EventSink, EventType, EventWriter
from nebulith.protocol import DatasetDigest, ModelProvenance, Provenance, SoftwareVersions
from nebulith.spec import TrainingJob, load_spec
from nebulith.spec.model import HubModel

CRASH_EXIT_CODE = 3
RESTART_EXIT_CODE = 75
FAKE_COMMIT = "0123456789abcdef0123456789abcdef01234567"
STEP_SECONDS = 0.05
MAX_PAUSABLE_STEPS = 2000
CHECKPOINT_BYTES = 3000
ARTIFACT_BYTES = 2000


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume-from")
    arguments = parser.parse_args()
    directory = RunDirectory(arguments.run_dir)
    job = load_spec(directory.spec)
    behaviour = job.metadata.name
    with EventWriter(directory.events) as events:
        events.emit(EventType.RUN_STARTED, {"pid": os.getpid()})
        if behaviour == "crash":
            return CRASH_EXIT_CODE
        first_attempt = arguments.resume_from is None
        if behaviour == "flaky" and first_attempt:
            return CRASH_EXIT_CODE
        if behaviour == "requests-restart" and first_attempt:
            events.emit(EventType.RUN_RESTARTING, {"attempt": 1, "reason": "test"})
            directory.restart_marker.touch()
            return RESTART_EXIT_CODE
        if behaviour == "hang":
            time.sleep(600)
            return 0
        if arguments.resume_from is None:
            try:
                events.emit(EventType.RUN_PROVENANCE, _provenance(job, directory))
            except DatasetChangedError as error:
                events.emit(
                    EventType.RUN_FAILED, {"error": "DatasetChanged", "message": str(error)}
                )
                return 1
        if behaviour == "pausable" and arguments.resume_from is None:
            return _train_until_paused(directory, events)
        resumed = arguments.resume_from not in {None, "latest"}
        start = int(str(arguments.resume_from).rsplit("-", 1)[1]) if resumed else 0
        events.emit(EventType.TRAIN_STARTED, {"max_steps": start + 3})
        for step in range(start + 1, start + 4):
            events.emit(EventType.METRIC, {"loss": 1.0 / step}, step=step)
        if behaviour == "exports":
            checkpoint = directory.root / "checkpoints" / f"checkpoint-{start + 3}"
            checkpoint.mkdir(parents=True, exist_ok=True)
            (checkpoint / "weights.bin").write_bytes(bytes(CHECKPOINT_BYTES))
            events.emit(EventType.CHECKPOINT_SAVED, {"path": str(checkpoint)}, step=start + 3)
            for kind in ("model", "gguf"):
                path = directory.root / "artifacts" / kind
                path.mkdir(parents=True, exist_ok=True)
                (path / "weights.bin").write_bytes(bytes(ARTIFACT_BYTES))
                events.emit(
                    EventType.ARTIFACT_CREATED,
                    {"kind": kind, "path": str(path), "bytes": ARTIFACT_BYTES},
                )
        events.emit(EventType.RUN_FINISHED, {"global_step": start + 3})
    return 0


def _provenance(job: TrainingJob, directory: RunDirectory) -> dict[str, object]:
    datasets = []
    for index, source in enumerate(job.data.train):
        digest = (
            verify(source.path, source.sha256) if source.sha256 else dataset_digest(source.path)
        )
        datasets.append(
            DatasetDigest(
                split="train",
                index=index,
                path=source.path,
                format=source.format.value,
                sha256=digest.sha256 if digest else None,
            )
        )
    model = job.model
    recorded = (
        ModelProvenance(source="hf", name=model.id, revision=model.revision, commit=FAKE_COMMIT)
        if isinstance(model, HubModel)
        else ModelProvenance(source=model.source, name="fake")
    )
    provenance = Provenance(
        recorded_at=datetime.now(UTC),
        spec_sha256=file_sha256(directory.spec),
        seed=job.training.hyperparameters.seed,
        data_seed=job.data.preprocessing.shuffle_seed,
        full_determinism=False,
        datasets=datasets,
        model=recorded,
        software=SoftwareVersions(nebulith="test", python="3.12", platform="test"),
    )
    return provenance.model_dump(mode="json")


def _train_until_paused(directory: RunDirectory, events: EventSink) -> int:
    events.emit(EventType.TRAIN_STARTED, {"max_steps": MAX_PAUSABLE_STEPS})
    step = 0
    while not directory.pause_request.exists() and step < MAX_PAUSABLE_STEPS:
        step += 1
        events.emit(EventType.METRIC, {"loss": 1.0 / step}, step=step)
        time.sleep(STEP_SECONDS)
    checkpoint = directory.root / "checkpoints" / f"checkpoint-{step}"
    checkpoint.mkdir(parents=True)
    (checkpoint / "config.json").write_text("{}", encoding="utf-8")
    events.emit(EventType.CHECKPOINT_SAVED, {"path": str(checkpoint)}, step=step)
    directory.pause_request.unlink()
    events.emit(EventType.RUN_PAUSED, {"checkpoint": str(checkpoint)}, step=step)
    return 0


if __name__ == "__main__":
    sys.exit(main())
