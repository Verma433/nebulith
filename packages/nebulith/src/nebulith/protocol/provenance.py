from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from nebulith.protocol.hardware import HardwareSnapshot


class _Record(BaseModel):
    model_config = ConfigDict(frozen=True)


class DatasetDigest(_Record):
    split: Literal["train", "validation"]
    index: int
    path: str
    format: str
    sha256: str | None = None
    bytes: int | None = None
    files: int | None = None
    revision: str | None = None
    commit: str | None = None


class ModelProvenance(_Record):
    source: Literal["hf", "local", "config"]
    name: str
    revision: str | None = None
    commit: str | None = None
    fingerprint: str | None = None
    bytes: int | None = None
    files: int | None = None


class SoftwareVersions(_Record):
    nebulith: str
    python: str
    platform: str
    torch: str | None = None
    cuda: str | None = None
    cudnn: str | None = None
    libraries: dict[str, str] = Field(default_factory=dict[str, str])
    packages: dict[str, str] = Field(default_factory=dict[str, str])


class Provenance(_Record):
    recorded_at: datetime
    spec_sha256: str
    seed: int
    data_seed: int
    full_determinism: bool
    datasets: list[DatasetDigest]
    model: ModelProvenance
    tokenizer: str | None = None
    software: SoftwareVersions
    hardware: HardwareSnapshot | None = None
    visible_devices: str | None = None
    world_size: int = 1
