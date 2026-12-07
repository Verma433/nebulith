from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class TorchVariant(StrEnum):
    CU132 = "cu132"
    CU130 = "cu130"
    CU126 = "cu126"
    ROCM = "rocm7.2"
    XPU = "xpu"
    CPU = "cpu"
    PYPI = "pypi"


class InstallState(StrEnum):
    IDLE = "idle"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True)


class TorchBuild(_Model):
    variant: TorchVariant
    index_url: str | None
    reason: str


class EngineInstall(_Model):
    state: InstallState = InstallState.IDLE
    variant: TorchVariant | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    exit_code: int | None = None
    log_tail: str = ""


class EngineStatus(_Model):
    ready: bool
    torch: str | None
    variant: str | None
    packages: dict[str, str | None]
    recommended: TorchBuild
    install: EngineInstall = Field(default_factory=EngineInstall)


class EngineInstallRequest(_Model):
    variant: TorchVariant | None = None
