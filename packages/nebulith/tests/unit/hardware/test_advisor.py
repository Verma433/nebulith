from collections.abc import Callable

import pytest

from nebulith.hardware import (
    Advice,
    AdviceLevel,
    HardwareSnapshot,
    ModelProfile,
    advise,
    estimate_memory,
)
from nebulith.spec import TrainingJob, with_changes

Snapshot = Callable[..., HardwareSnapshot]


def _codes(advice: list[Advice]) -> set[str]:
    return {item.code for item in advice}


def _find(advice: list[Advice], code: str) -> Advice:
    return next(item for item in advice if item.code == code)


@pytest.fixture
def full_fine_tune(job: TrainingJob) -> TrainingJob:
    return with_changes(
        job,
        {"training.adapter.type": "none", "training.hyperparameters.per_device_batch_size": 4},
    )


def test_fitting_run_has_no_warnings(
    job: TrainingJob, llama3_8b: ModelProfile, snapshot: Snapshot
) -> None:
    qlora = with_changes(
        job,
        {"model.quantization.method": "bitsandbytes", "data.preprocessing.max_seq_length": 1024},
    )

    advice = advise(qlora, llama3_8b, snapshot(gpu_memory_gib=24))

    assert all(item.level is AdviceLevel.INFO for item in advice)


def test_oversized_run_gets_a_plan_that_fits(
    full_fine_tune: TrainingJob, llama3_8b: ModelProfile, snapshot: Snapshot
) -> None:
    capacity_gib = 24
    advice = advise(full_fine_tune, llama3_8b, snapshot(gpu_memory_gib=capacity_gib))
    plan = _find(advice, "fit_plan")

    planned = estimate_memory(with_changes(full_fine_tune, plan.changes), llama3_8b)

    assert _find(advice, "memory_exceeded").level is AdviceLevel.WARNING
    assert planned.per_device_bytes <= capacity_gib * 1024**3
    assert "data.preprocessing.max_seq_length" not in plan.changes


def test_plan_keeps_full_fine_tuning_when_possible(
    full_fine_tune: TrainingJob, llama3_8b: ModelProfile, snapshot: Snapshot
) -> None:
    advice = advise(full_fine_tune, llama3_8b, snapshot(gpus=8, gpu_memory_gib=80))
    plan = _find(advice, "fit_plan")

    assert "training.adapter.type" not in plan.changes


def test_impossible_run_says_so(
    job: TrainingJob, llama3_8b: ModelProfile, snapshot: Snapshot
) -> None:
    advice = advise(job, llama3_8b, snapshot(gpu_memory_gib=1))

    assert "no_fit" in _codes(advice)


def test_every_suggestion_applies_cleanly(
    full_fine_tune: TrainingJob, llama3_8b: ModelProfile, snapshot: Snapshot
) -> None:
    advice = advise(full_fine_tune, llama3_8b, snapshot(gpu_memory_gib=8))

    for item in advice:
        with_changes(full_fine_tune, item.changes)


def test_bf16_on_turing_suggests_fp16(
    job: TrainingJob, llama3_8b: ModelProfile, snapshot: Snapshot
) -> None:
    advice = advise(job, llama3_8b, snapshot(compute_capability=(7, 5)))

    assert _find(advice, "bf16_unsupported").changes == {
        "training.precision": "fp16",
        "model.dtype": "float16",
    }


def test_deepspeed_on_windows_suggests_fsdp(
    job: TrainingJob, llama3_8b: ModelProfile, snapshot: Snapshot
) -> None:
    deepspeed = with_changes(
        job,
        {"resources.distribution": "deepspeed", "resources.deepspeed": {"stage": 2}},
    )

    advice = advise(deepspeed, llama3_8b, snapshot(os_name="Windows"))

    assert _find(advice, "deepspeed_unsupported").changes["resources.distribution"] == "fsdp"


def test_requesting_more_gpus_than_available(
    job: TrainingJob, llama3_8b: ModelProfile, snapshot: Snapshot
) -> None:
    advice = advise(with_changes(job, {"resources.gpus_per_node": 4}), llama3_8b, snapshot(gpus=2))

    assert _find(advice, "insufficient_gpus").changes == {"resources.gpus_per_node": 2}


def test_cpu_run_on_gpu_machine_is_flagged(
    job: TrainingJob, llama3_8b: ModelProfile, snapshot: Snapshot
) -> None:
    advice = advise(with_changes(job, {"resources.gpus_per_node": 0}), llama3_8b, snapshot())

    assert "gpu_unused" in _codes(advice)
