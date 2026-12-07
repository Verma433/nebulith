from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict


class Accelerator(StrEnum):
    CUDA = "cuda"
    ROCM = "rocm"
    MPS = "mps"
    CPU = "cpu"


class _Snapshot(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class GpuInfo(_Snapshot):
    index: int
    name: str
    accelerator: Accelerator
    memory_total_bytes: int
    memory_free_bytes: int | None = None
    compute_capability: tuple[int, int] | None = None
    uuid: str | None = None


class CpuInfo(_Snapshot):
    name: str
    architecture: str
    physical_cores: int
    logical_cores: int


class MemoryInfo(_Snapshot):
    total_bytes: int
    available_bytes: int


class DiskInfo(_Snapshot):
    path: str
    total_bytes: int
    free_bytes: int


class HardwareSnapshot(_Snapshot):
    hostname: str
    os: str
    os_version: str
    python_version: str
    cpu: CpuInfo
    memory: MemoryInfo
    disks: list[DiskInfo]
    gpus: list[GpuInfo]
    gpu_driver_version: str | None = None
    cuda_driver_version: str | None = None
    captured_at: datetime

    @property
    def accelerator(self) -> Accelerator:
        return self.gpus[0].accelerator if self.gpus else Accelerator.CPU


class GpuSample(_Snapshot):
    index: int
    name: str
    utilization: float | None = None
    memory_used_bytes: int | None = None
    memory_total_bytes: int | None = None
    temperature: float | None = None
    power_watts: float | None = None
    power_limit_watts: float | None = None


class SystemSample(_Snapshot):
    gpus: list[GpuSample]
    cpu_percent: float | None = None
    memory_used_bytes: int | None = None
    memory_total_bytes: int | None = None
