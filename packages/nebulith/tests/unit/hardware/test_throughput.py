from collections.abc import Callable
from pathlib import Path

import pytest

from nebulith.hardware import HardwareSnapshot, ModelProfile, estimate_throughput
from nebulith.hardware.throughput import count_rows, flops_per_token, peak_tflops
from nebulith.protocol.hardware import Accelerator, GpuInfo
from nebulith.spec import TrainingJob, with_changes

Snapshot = Callable[..., HardwareSnapshot]


def gpu(name: str, capability: tuple[int, int] | None = None) -> GpuInfo:
    return GpuInfo(
        index=0,
        name=name,
        accelerator=Accelerator.CUDA,
        memory_total_bytes=1,
        compute_capability=capability,
    )


@pytest.mark.parametrize(
    ("device", "tflops"),
    [
        (gpu("NVIDIA H100 80GB HBM3"), 756.0),
        (gpu("NVIDIA GeForce RTX 4060"), 30.0),
        (gpu("NVIDIA L40S"), 362.0),
        (gpu("NVIDIA L4"), 121.0),
        (gpu("Some Future GPU", (9, 0)), 750.0),
        (gpu("Unknown", None), 20.0),
    ],
)
def test_peak_throughput_by_name_then_capability(device: GpuInfo, tflops: float) -> None:
    assert peak_tflops(device) == tflops


def test_adapters_and_checkpointing_change_the_cost_per_token(
    job: TrainingJob, llama3_8b: ModelProfile
) -> None:
    lora = with_changes(job, {"training.memory.gradient_checkpointing": False})
    full = with_changes(lora, {"training.adapter.type": "none"})
    recompute = with_changes(full, {"training.memory.gradient_checkpointing": True})

    attention = flops_per_token(lora, llama3_8b) - 4 * llama3_8b.parameters
    assert flops_per_token(full, llama3_8b) - flops_per_token(lora, llama3_8b) == pytest.approx(
        2 * llama3_8b.parameters
    )
    assert flops_per_token(recompute, llama3_8b) - flops_per_token(full, llama3_8b) == (
        pytest.approx(2 * llama3_8b.parameters)
    )
    assert attention > 0


def test_max_steps_give_a_duration(
    job: TrainingJob, llama3_8b: ModelProfile, snapshot: Snapshot
) -> None:
    fixed = with_changes(job, {"training.hyperparameters.max_steps": 100})
    estimate = estimate_throughput(fixed, llama3_8b, snapshot(gpus=1))

    assert estimate.steps == 100
    assert estimate.seconds == pytest.approx(100 * estimate.seconds_per_step)
    assert not estimate.upper_bound
    assert estimate.basis == "1 x Test GPU"


def test_more_gpus_are_faster_but_not_linearly(
    job: TrainingJob, llama3_8b: ModelProfile, snapshot: Snapshot
) -> None:
    one = estimate_throughput(job, llama3_8b, snapshot(gpus=1))
    four = estimate_throughput(
        with_changes(job, {"resources.gpus_per_node": 4}), llama3_8b, snapshot(gpus=4)
    )

    assert one.tokens_per_second * 3 < four.tokens_per_second < one.tokens_per_second * 4


def test_epochs_over_local_data_give_an_upper_bound(
    job: TrainingJob, llama3_8b: ModelProfile, snapshot: Snapshot, tmp_path: Path
) -> None:
    data = tmp_path / "train.jsonl"
    data.write_bytes(b'{"messages": []}\n' * 100)
    epochs = with_changes(
        job,
        {
            "data.train": [{"path": str(data), "format": "jsonl"}],
            "training.hyperparameters.epochs": 2,
            "training.hyperparameters.per_device_batch_size": 4,
            "training.hyperparameters.gradient_accumulation_steps": 5,
        },
    )

    estimate = estimate_throughput(epochs, llama3_8b, snapshot(gpus=1))

    assert estimate.steps == 10
    assert estimate.upper_bound


def test_rows_are_unknown_for_hub_datasets(job: TrainingJob) -> None:
    hub = with_changes(job, {"data.train": [{"path": "org/data", "format": "hf"}]})
    assert count_rows(hub) is None


def test_cpu_runs_use_the_core_count(
    job: TrainingJob, llama3_8b: ModelProfile, snapshot: Snapshot
) -> None:
    cpu = with_changes(job, {"resources.gpus_per_node": 0})
    estimate = estimate_throughput(cpu, llama3_8b, snapshot(gpus=0))

    assert estimate.basis == "CPU (8 cores)"
