import importlib.metadata
import os
import platform
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import torch
from huggingface_hub import HfApi, constants
from pydantic import ValidationError

from nebulith import __version__
from nebulith.common.runs import RunDirectory
from nebulith.data.digest import Digest, dataset_digest, directory_fingerprint, file_sha256, verify
from nebulith.events import EventSink, EventType
from nebulith.protocol import (
    DatasetDigest,
    HardwareSnapshot,
    ModelProvenance,
    Provenance,
    SoftwareVersions,
)
from nebulith.spec import TrainingJob
from nebulith.spec.data import DataFormat, DatasetSource
from nebulith.spec.model import ConfigModel, HubModel, LocalModel
from nebulith.spec.secrets import secret_env_var

LIBRARIES = (
    "accelerate",
    "bitsandbytes",
    "datasets",
    "huggingface-hub",
    "peft",
    "safetensors",
    "tokenizers",
    "transformers",
    "trl",
)


def hash_datasets(job: TrainingJob) -> list[DatasetDigest]:
    """Hashes local datasets and checks pinned ones; raises DatasetChangedError on a mismatch."""
    groups = (("train", job.data.train), ("validation", job.data.validation.sources))
    return [
        _dataset(split, index, source, hashing=job.tracking.hash_datasets)
        for split, sources in groups
        for index, source in enumerate(sources)
    ]


def build_provenance(
    job: TrainingJob, directory: RunDirectory, datasets: Sequence[DatasetDigest]
) -> Provenance:
    hyperparameters = job.training.hyperparameters
    return Provenance(
        recorded_at=datetime.now(UTC),
        spec_sha256=file_sha256(directory.spec),
        seed=hyperparameters.seed,
        data_seed=job.data.preprocessing.shuffle_seed,
        full_determinism=hyperparameters.full_determinism,
        datasets=[_with_commit(digest) for digest in datasets],
        model=model_provenance(job),
        tokenizer=job.tokenizer.path,
        software=software_versions(),
        hardware=_hardware(directory.hardware),
        visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        world_size=int(os.environ.get("WORLD_SIZE", "1")),
    )


def record_provenance(events: EventSink, directory: RunDirectory, provenance: Provenance) -> None:
    directory.provenance.write_text(provenance.model_dump_json(indent=2), encoding="utf-8")
    events.emit(EventType.RUN_PROVENANCE, provenance.model_dump(mode="json"))


def model_provenance(job: TrainingJob) -> ModelProvenance:
    match job.model:
        case HubModel(id=repo_id, revision=revision, token=token):
            secret = os.environ.get(secret_env_var(token)) if token else None
            commit = resolve_commit(repo_id, revision, repo_type="model", token=secret)
            return ModelProvenance(source="hf", name=repo_id, revision=revision, commit=commit)
        case LocalModel(path=path):
            fingerprint = directory_fingerprint(Path(path).expanduser())
            return ModelProvenance(
                source="local",
                name=path,
                fingerprint=fingerprint.sha256,
                bytes=fingerprint.bytes,
                files=fingerprint.files,
            )
        case ConfigModel(config=config):
            return ModelProvenance(
                source="config", name=config if isinstance(config, str) else "inline"
            )


def resolve_commit(
    repo_id: str, revision: str | None, *, repo_type: str, token: str | None = None
) -> str | None:
    try:
        resolved = HfApi().resolve_revision(
            repo_id,
            repo_type=repo_type,
            revision=revision,
            local_files_only=constants.HF_HUB_OFFLINE,
            token=token,
        )
    except Exception:  # an unresolvable revision is recorded as unknown
        return None
    return resolved.resolved


def software_versions() -> SoftwareVersions:
    packages = _installed_packages()
    cuda = torch.cuda.is_available()
    cudnn = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
    return SoftwareVersions(
        nebulith=__version__,
        python=platform.python_version(),
        platform=platform.platform(),
        torch=torch.__version__,
        cuda=torch.version.cuda if cuda else None,
        cudnn=str(cudnn) if cudnn is not None else None,
        libraries={name: packages[name] for name in LIBRARIES if name in packages},
        packages=packages,
    )


def _dataset(split: str, index: int, source: DatasetSource, *, hashing: bool) -> DatasetDigest:
    entry = DatasetDigest(
        split="train" if split == "train" else "validation",
        index=index,
        path=source.path,
        format=source.format.value,
        revision=source.revision,
    )
    if not source.on_target:
        return entry
    digest: Digest | None
    if source.sha256 is not None:
        digest = verify(source.path, source.sha256)
    elif hashing:
        digest = dataset_digest(source.path)
    else:
        return entry
    if digest is None:
        return entry
    return entry.model_copy(
        update={"sha256": digest.sha256, "bytes": digest.bytes, "files": digest.files}
    )


def _with_commit(digest: DatasetDigest) -> DatasetDigest:
    if digest.format != DataFormat.HF.value:
        return digest
    commit = resolve_commit(digest.path, digest.revision, repo_type="dataset")
    return digest.model_copy(update={"commit": commit})


def _hardware(path: Path) -> HardwareSnapshot | None:
    try:
        return HardwareSnapshot.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError):
        return None


def _installed_packages() -> dict[str, str]:
    found: dict[str, str] = {}
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata["Name"]
        if name:
            found[name.lower().replace("_", "-")] = distribution.version
    return dict(sorted(found.items()))
