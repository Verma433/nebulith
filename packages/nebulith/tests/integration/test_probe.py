from pathlib import Path

import pytest

from nebulith.hardware import Accelerator, capabilities, probe


def test_probe_reports_cpu_memory_and_disk(tmp_path: Path) -> None:
    snapshot = probe([tmp_path])

    assert snapshot.cpu.logical_cores >= snapshot.cpu.physical_cores >= 1
    assert snapshot.cpu.name
    assert 0 < snapshot.memory.available_bytes <= snapshot.memory.total_bytes
    assert snapshot.disks[0].free_bytes > 0


def test_snapshot_serializes_to_json() -> None:
    snapshot = probe()

    assert type(snapshot).model_validate_json(snapshot.model_dump_json()) == snapshot


@pytest.mark.gpu
def test_detects_nvidia_gpu() -> None:
    snapshot = probe()
    gpu = snapshot.gpus[0]

    assert gpu.accelerator is Accelerator.CUDA
    assert gpu.memory_total_bytes > 0
    assert gpu.compute_capability is not None
    assert snapshot.cuda_driver_version is not None
    assert capabilities(gpu, snapshot.os).bitsandbytes
