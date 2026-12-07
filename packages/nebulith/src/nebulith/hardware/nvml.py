# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportMissingTypeStubs=false
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import pynvml

from nebulith.protocol.hardware import Accelerator, GpuInfo, GpuSample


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


class GpuSampler:
    def __init__(self, visible: str | None) -> None:
        self._handles: list[tuple[int, Any, str]] = []
        try:
            pynvml.nvmlInit()
        except pynvml.NVMLError:
            self._initialized = False
            return
        self._initialized = True
        handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())]
        uuids = [_text(pynvml.nvmlDeviceGetUUID(handle)) for handle in handles]
        for index in visible_devices(visible, uuids):
            handle = handles[index]
            self._handles.append((index, handle, _text(pynvml.nvmlDeviceGetName(handle))))

    def sample(self) -> list[GpuSample]:
        return [self._sample(index, handle, name) for index, handle, name in self._handles]

    def close(self) -> None:
        if self._initialized:
            self._initialized = False
            pynvml.nvmlShutdown()

    @staticmethod
    def _sample(index: int, handle: Any, name: str) -> GpuSample:
        memory = _read(pynvml.nvmlDeviceGetMemoryInfo, handle)
        power = _read(pynvml.nvmlDeviceGetPowerUsage, handle)
        limit = _read(pynvml.nvmlDeviceGetEnforcedPowerLimit, handle)
        utilization = _read(pynvml.nvmlDeviceGetUtilizationRates, handle)
        temperature = _read(pynvml.nvmlDeviceGetTemperature, handle, pynvml.NVML_TEMPERATURE_GPU)
        return GpuSample(
            index=index,
            name=name,
            utilization=float(utilization.gpu) if utilization is not None else None,
            memory_used_bytes=int(memory.used) if memory is not None else None,
            memory_total_bytes=int(memory.total) if memory is not None else None,
            temperature=float(temperature) if temperature is not None else None,
            power_watts=power / 1000 if power is not None else None,
            power_limit_watts=limit / 1000 if limit is not None else None,
        )


def visible_devices(visible: str | None, uuids: Sequence[str]) -> list[int]:
    if visible is None:
        return list(range(len(uuids)))
    selected: list[int] = []
    for entry in (item.strip() for item in visible.split(",")):
        if entry.isdigit() and int(entry) < len(uuids):
            index = int(entry)
        elif entry.startswith(("GPU-", "MIG-")) and entry in uuids:
            index = uuids.index(entry)
        else:
            break
        if index not in selected:
            selected.append(index)
    return selected


def _read(reader: Callable[..., Any], *arguments: Any) -> Any:
    try:
        return reader(*arguments)
    except pynvml.NVMLError:
        return None
