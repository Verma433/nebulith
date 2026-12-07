from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class AdviceLevel(StrEnum):
    INFO = "info"
    WARNING = "warning"


class _Report(BaseModel):
    model_config = ConfigDict(frozen=True)


class MemoryBreakdown(_Report):
    total_parameters: int
    trainable_parameters: int
    weights_bytes: int
    gradients_bytes: int
    optimizer_bytes: int
    activations_bytes: int
    overhead_bytes: int
    cpu_offload_bytes: int
    per_device_bytes: int


class AdviceItem(_Report):
    code: str
    level: AdviceLevel
    message: str
    changes: dict[str, Any] = Field(default_factory=dict[str, Any])


class ThroughputReport(_Report):
    tokens_per_second: float
    seconds_per_step: float
    steps: int | None
    seconds: float | None
    peak_tflops: float
    utilization: float
    basis: str
    upper_bound: bool


class EstimateReport(_Report):
    estimate: MemoryBreakdown
    advice: list[AdviceItem]
    throughput: ThroughputReport | None = None
