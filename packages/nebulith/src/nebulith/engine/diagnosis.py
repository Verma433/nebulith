from dataclasses import dataclass

import torch

from nebulith.engine.errors import DataError, UnsupportedFeatureError

_ESTIMATE_HINT = "Run `nebulith estimate` on the spec and apply the suggested changes."


@dataclass(frozen=True, slots=True)
class Diagnosis:
    code: str
    message: str
    suggestion: str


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
    if isinstance(error, DataError):
        return Diagnosis("data_error", text, "Check data paths, formats and column mappings.")
    if isinstance(error, UnsupportedFeatureError):
        return Diagnosis("unsupported", text, "Choose a supported option for this release.")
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
    return None
