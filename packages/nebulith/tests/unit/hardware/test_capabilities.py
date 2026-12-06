import pytest

from nebulith.hardware import Accelerator, GpuInfo, capabilities


def _cuda(major: int, minor: int) -> GpuInfo:
    return GpuInfo(
        index=0,
        name="gpu",
        accelerator=Accelerator.CUDA,
        memory_total_bytes=1,
        compute_capability=(major, minor),
    )


@pytest.mark.parametrize(
    ("cc", "bf16", "fp8", "flash"),
    [((7, 5), False, False, False), ((8, 0), True, False, True), ((8, 9), True, True, True)],
)
def test_cuda_features_follow_compute_capability(
    cc: tuple[int, int], bf16: bool, fp8: bool, flash: bool
) -> None:
    caps = capabilities(_cuda(*cc), "Linux")

    assert (caps.bf16, caps.fp8, caps.flash_attention_2) == (bf16, fp8, flash)
    assert caps.bitsandbytes


def test_deepspeed_requires_linux() -> None:
    assert capabilities(_cuda(8, 9), "Linux").deepspeed
    assert not capabilities(_cuda(8, 9), "Windows").deepspeed


def test_cpu_has_no_gpu_features() -> None:
    caps = capabilities(None, "Windows")

    assert caps.accelerator is Accelerator.CPU
    assert not caps.fp16
    assert not caps.bitsandbytes
    assert not caps.flash_attention_2


def test_apple_silicon_lacks_cuda_only_features() -> None:
    mps = GpuInfo(index=0, name="M3", accelerator=Accelerator.MPS, memory_total_bytes=1)

    caps = capabilities(mps, "Darwin")

    assert caps.bf16
    assert not caps.bitsandbytes
    assert not caps.deepspeed
