from pathlib import Path
from typing import Any

import pytest
import torch

from nebulith.engine.diagnosis import diagnose
from nebulith.engine.errors import DataError, UnsupportedFeatureError
from nebulith.engine.trainers import training_arguments
from nebulith.spec import TrainingJob, with_changes


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (torch.OutOfMemoryError("CUDA out of memory"), "oom"),
        (RuntimeError("CUDA error: out of memory"), "oom"),
        (DataError("bad column"), "data_error"),
        (UnsupportedFeatureError("fp8"), "unsupported"),
        (ModuleNotFoundError("missing", name="bitsandbytes"), "missing_package"),
        (OSError("401 Client Error: gated repo"), "access_denied"),
        (RuntimeError("NCCL watchdog timeout"), "nccl_timeout"),
        (ConnectionResetError("connection reset by peer"), "connection_lost"),
    ],
)
def test_known_failures_are_diagnosed(error: BaseException, code: str) -> None:
    diagnosis = diagnose(error)

    assert diagnosis is not None
    assert diagnosis.code == code
    assert diagnosis.suggestion


def test_unknown_failures_are_not_diagnosed() -> None:
    assert diagnose(ValueError("something else")) is None


def _arguments(job: TrainingJob, changes: dict[str, Any] | None = None) -> dict[str, Any]:
    return training_arguments(with_changes(job, changes or {}), Path("out"))


def test_hyperparameters_map_to_training_arguments(job: TrainingJob) -> None:
    arguments = _arguments(
        job,
        {
            "training.hyperparameters.max_steps": 30,
            "training.hyperparameters.learning_rate": 1e-4,
            "training.hyperparameters.optimizer": "paged_adamw_8bit",
            "tracking.log_every": 5,
            "resources.gpus_per_node": 0,
        },
    )

    assert arguments["max_steps"] == 30
    assert arguments["learning_rate"] == 1e-4
    assert arguments["optim"] == "paged_adamw_8bit"
    assert arguments["logging_steps"] == 5
    assert arguments["use_cpu"] is True
    assert arguments["output_dir"] == "out"


def test_unset_max_steps_trains_by_epochs(job: TrainingJob) -> None:
    assert _arguments(job)["max_steps"] == -1


def test_keep_best_selects_the_monitored_metric(job: TrainingJob) -> None:
    arguments = _arguments(
        job,
        {
            "data.validation.split_ratio": 0.1,
            "evaluation.strategy": "steps",
            "checkpointing.keep_best": {"metric": "eval_loss", "mode": "min"},
        },
    )

    assert arguments["metric_for_best_model"] == "eval_loss"
    assert arguments["greater_is_better"] is False


def test_fp8_is_rejected(job: TrainingJob) -> None:
    with pytest.raises(UnsupportedFeatureError):
        _arguments(job, {"training.precision": "fp8"})


def test_only_transient_failures_allow_a_restart() -> None:
    transient = diagnose(RuntimeError("NCCL watchdog timeout"))
    permanent = diagnose(torch.OutOfMemoryError("CUDA out of memory"))

    assert transient is not None
    assert transient.transient
    assert permanent is not None
    assert not permanent.transient


@pytest.mark.parametrize(
    ("sharded", "expected"), [(None, "SHARDED_STATE_DICT"), (False, "FULL_STATE_DICT")]
)
def test_fsdp_checkpoints_are_sharded_unless_disabled(
    job: TrainingJob, sharded: bool | None, expected: str
) -> None:
    arguments = _arguments(
        job,
        {
            "resources.gpus_per_node": 4,
            "resources.distribution": "fsdp",
            "checkpointing.sharded": sharded,
        },
    )

    assert arguments["fsdp_config"]["state_dict_type"] == expected
    assert arguments["fsdp"].startswith("full_shard")
