# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportMissingTypeStubs=false
from dataclasses import dataclass, field

import pynvml

from nebulith.protocol.hardware import Accelerator, GpuInfo


@dataclass(frozen=True, slots=True)
class NvidiaReport:
    gpus: list[GpuInfo] = field(default_factory=list[GpuInfo])
    driver_version: str | None = None
    cuda_driver_version: str | None = None


def probe_nvidia() -> NvidiaReport:
    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError:
        return NvidiaReport()
    try:
        return NvidiaReport(
            gpus=[_device(i) for i in range(pynvml.nvmlDeviceGetCount())],
            driver_version=_text(pynvml.nvmlSystemGetDriverVersion()),
            cuda_driver_version=_cuda_version(pynvml.nvmlSystemGetCudaDriverVersion()),
        )
    finally:
        pynvml.nvmlShutdown()


def _device(index: int) -> GpuInfo:
    handle = pynvml.nvmlDeviceGetHandleByIndex(index)
    memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
    major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
    return GpuInfo(
        index=index,
        name=_text(pynvml.nvmlDeviceGetName(handle)),
        accelerator=Accelerator.CUDA,
        memory_total_bytes=int(memory.total),
        memory_free_bytes=int(memory.free),
        compute_capability=(int(major), int(minor)),
        uuid=_text(pynvml.nvmlDeviceGetUUID(handle)),
    )


def _text(value: str | bytes) -> str:
    return value.decode() if isinstance(value, bytes) else value


def _cuda_version(encoded: int) -> str:
    return f"{encoded // 1000}.{encoded % 1000 // 10}"
