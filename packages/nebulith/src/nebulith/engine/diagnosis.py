from dataclasses import dataclass

import torch

from nebulith.data.digest import DatasetChangedError
from nebulith.engine.errors import DataError, UnsupportedFeatureError
from nebulith.engine.trackers import TRACKING_EXTRA, MissingTrackerError

_ESTIMATE_HINT = "Run `nebulith estimate` on the spec and apply the suggested changes."


TRANSIENT_CODES = frozenset({"nccl_timeout", "connection_lost"})


@dataclass(frozen=True, slots=True)
class Diagnosis:
    code: str
    message: str
    suggestion: str

    @property
    def transient(self) -> bool:
        return self.code in TRANSIENT_CODES


def diagnose(error: BaseException) -> Diagnosis | None:
    text = str(error)
    lowered = text.lower()
    if isinstance(error, torch.OutOfMemoryError) or "out of memory" in lowered:
        return Diagnosis(
            "oom",
            "The GPU ran out of memory.",
            "Reduce per_device_batch_size or max_seq_length, enable gradient checkpointing, "
            f"or use QLoRA. {_ESTIMATE_HINT}",
        )
    if isinstance(error, DatasetChangedError):
        return Diagnosis(
            "dataset_changed",
            text,
            "Restore the original data, or remove sha256 from the dataset to train on what is "
            "there now.",
        )
    if isinstance(error, DataError):
        return Diagnosis("data_error", text, "Check data paths, formats and column mappings.")
    if isinstance(error, UnsupportedFeatureError):
        return Diagnosis("unsupported", text, "Choose a supported option for this release.")
    if isinstance(error, MissingTrackerError):
        return Diagnosis(
            "missing_package",
            f"{error.tracker} is enabled in tracking but not installed in the training "
            "environment.",
            f"Install {error.tracker} or {TRACKING_EXTRA} there, or turn the tracker off.",
        )
    if isinstance(error, ImportError):
        package = error.name or "a required package"
        return Diagnosis(
            "missing_package",
            f"{package} is not installed in the training environment.",
            f"Install {package}, or disable the option that needs it.",
        )
    if any(marker in lowered for marker in ("gated repo", "401", "403", "restricted")):
        return Diagnosis(
            "access_denied",
            "The model or dataset requires authentication.",
            "Accept the license on the Hub, then set model.token to a secret reference "
            "or export HF_TOKEN.",
        )
    if "nccl" in lowered and "timeout" in lowered:
        return Diagnosis(
            "nccl_timeout",
            "GPUs stopped communicating (NCCL timeout).",
            "Check that every node can reach the others and that all ranks started.",
        )
    if isinstance(error, ConnectionError | TimeoutError):
        return Diagnosis(
            "connection_lost",
            f"A network connection failed: {text}",
            "Check the network of the compute target, or enable checkpointing.auto_resume.",
        )
    return None
