from collections.abc import Callable
from pathlib import Path

import pytest

from nebulith.protocol import Accelerator, GpuInfo, HardwareSnapshot, TorchVariant
from nebulith.provision import (
    build_for,
    engine_requirements,
    engine_status,
    install_plan,
    recommend,
)

Snapshot = Callable[..., HardwareSnapshot]


def _with_driver(snapshot: HardwareSnapshot, cuda: str | None) -> HardwareSnapshot:
    return snapshot.model_copy(update={"cuda_driver_version": cuda})


@pytest.mark.parametrize(
    ("cuda", "capability", "variant"),
    [
        ("13.4", (8, 9), TorchVariant.CU130),
        ("13.0", (12, 0), TorchVariant.CU130),
        ("12.8", (8, 6), TorchVariant.CU126),
        ("13.2", (7, 0), TorchVariant.CU126),
        ("12.8", (12, 0), TorchVariant.CPU),
        ("11.8", (8, 6), TorchVariant.CPU),
        (None, (8, 6), TorchVariant.CPU),
    ],
)
def test_cuda_builds_follow_the_driver_and_the_oldest_gpu(
    snapshot: Snapshot, cuda: str | None, capability: tuple[int, int], variant: TorchVariant
) -> None:
    build = recommend(_with_driver(snapshot(compute_capability=capability), cuda))

    assert build.variant is variant
    assert build.reason


def test_blackwell_on_an_old_driver_asks_for_a_driver_update(snapshot: Snapshot) -> None:
    build = recommend(_with_driver(snapshot(compute_capability=(12, 0)), "12.8"))

    assert "update the driver" in build.reason


@pytest.mark.parametrize(
    ("os_name", "accelerator", "variant"),
    [
        ("Linux", Accelerator.ROCM, TorchVariant.ROCM),
        ("Windows", Accelerator.ROCM, TorchVariant.CPU),
        ("Darwin", Accelerator.MPS, TorchVariant.PYPI),
        ("Windows", Accelerator.CPU, TorchVariant.CPU),
    ],
)
def test_other_platforms(
    snapshot: Snapshot, os_name: str, accelerator: Accelerator, variant: TorchVariant
) -> None:
    gpu = GpuInfo(index=0, name="gpu", accelerator=accelerator, memory_total_bytes=1)
    machine = snapshot(os_name=os_name).model_copy(
        update={"gpus": [] if accelerator is Accelerator.CPU else [gpu]}
    )

    assert recommend(machine).variant is variant


def test_variant_index_urls() -> None:
    assert build_for(TorchVariant.CU126, "x").index_url == "https://download.pytorch.org/whl/cu126"
    assert build_for(TorchVariant.PYPI, "x").index_url is None


def test_engine_requirements_come_from_the_engine_extra() -> None:
    names = {requirement.name for requirement in engine_requirements()}

    assert {"torch", "transformers", "peft", "trl"} <= names
    assert "fastapi" not in names


def test_install_plan_puts_torch_first_from_its_index() -> None:
    torch, rest = install_plan(build_for(TorchVariant.CU130, "x"), python="py", uv="uv")

    assert torch[:5] == ["uv", "pip", "install", "--python", "py"]
    assert any(item.startswith("torch") for item in torch)
    assert any(item.startswith("torchvision") for item in torch)
    assert torch[-2:] == ["--index-url", "https://download.pytorch.org/whl/cu130"]
    assert not any(item.startswith("torch") for item in rest)
    assert any(item.startswith("transformers") for item in rest)


def test_install_plan_without_uv_or_network(tmp_path: Path) -> None:
    plan = install_plan(build_for(TorchVariant.CPU, "x"), python="py", wheelhouse=tmp_path)

    for command in plan:
        assert command[:4] == ["py", "-m", "pip", "install"]
        assert command[-3:] == ["--no-index", "--find-links", str(tmp_path)]


def test_install_plan_applies_release_constraints(tmp_path: Path) -> None:
    constraints = tmp_path / "engine-constraints.txt"

    plan = install_plan(
        build_for(TorchVariant.CPU, "x"), python="py", uv="uv", constraints=constraints
    )

    for command in plan:
        assert command[5:7] == ["--constraint", str(constraints)]


def test_status_reports_installed_packages(snapshot: Snapshot) -> None:
    status = engine_status(_with_driver(snapshot(), "13.0"))

    assert set(status.packages) == {requirement.name for requirement in engine_requirements()}
    assert status.ready == all(status.packages.values())
    assert status.recommended.variant is TorchVariant.CU130
