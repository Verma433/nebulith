import math
from dataclasses import dataclass
from pathlib import Path

from nebulith.hardware.profile import ModelProfile
from nebulith.protocol.hardware import Accelerator, GpuInfo, HardwareSnapshot
from nebulith.spec.data import DataFormat
from nebulith.spec.job import TrainingJob
from nebulith.spec.training import PAIRED_PREFERENCE_OBJECTIVES, uses_reference_model

TERA = 1e12
CPU_FLOPS_PER_CORE = 2e10
MULTI_GPU_EFFICIENCY = 0.9
COUNTED_FORMATS = frozenset({DataFormat.JSONL, DataFormat.CSV, DataFormat.TSV, DataFormat.TEXT})
HEADER_FORMATS = frozenset({DataFormat.CSV, DataFormat.TSV})
MAX_COUNTED_BYTES = 4 * 1024**3

PEAK_BF16_TFLOPS: tuple[tuple[str, float], ...] = (
    ("B200", 2250.0),
    ("H200", 989.0),
    ("H100", 756.0),
    ("GH200", 989.0),
    ("A100", 312.0),
    ("L40S", 362.0),
    ("L40", 181.0),
    ("L4", 121.0),
    ("A6000", 155.0),
    ("A40", 150.0),
    ("A30", 165.0),
    ("A10", 125.0),
    ("V100", 125.0),
    ("T4", 65.0),
    ("RTX 5090", 210.0),
    ("RTX 5080", 113.0),
    ("RTX 4090", 165.0),
    ("RTX 4080", 97.0),
    ("RTX 4070", 58.0),
    ("RTX 4060", 30.0),
    ("RTX 3090", 71.0),
    ("RTX 3080", 60.0),
    ("RTX 3070", 41.0),
    ("RTX 3060", 25.0),
    ("MI300", 1307.0),
    ("MI250", 362.0),
)
PEAK_BY_CAPABILITY: tuple[tuple[tuple[int, int], float], ...] = (
    ((10, 0), 1000.0),
    ((9, 0), 750.0),
    ((8, 9), 60.0),
    ((8, 6), 40.0),
    ((8, 0), 300.0),
    ((7, 5), 40.0),
    ((7, 0), 100.0),
)
APPLE_TFLOPS = 15.0
UNKNOWN_GPU_TFLOPS = 20.0


@dataclass(frozen=True, slots=True, kw_only=True)
class ThroughputEstimate:
    tokens_per_second: float
    seconds_per_step: float
    steps: int | None
    seconds: float | None
    peak_tflops: float
    utilization: float
    basis: str
    upper_bound: bool


def estimate_throughput(
    job: TrainingJob, profile: ModelProfile, hardware: HardwareSnapshot
) -> ThroughputEstimate:
    """Rough training speed and duration from model FLOPs and the hardware's peak (ADR-0016)."""
    resources = job.resources
    gpus = hardware.gpus[: max(resources.gpus_per_node, 0)] if resources.gpus_per_node else []
    if gpus:
        peak = peak_tflops(gpus[0])
        devices = len(gpus) * resources.nodes
        basis = f"{len(gpus)} x {gpus[0].name}" + (
            f" on {resources.nodes} nodes" if resources.nodes > 1 else ""
        )
    else:
        peak = hardware.cpu.physical_cores * CPU_FLOPS_PER_CORE / TERA
        devices = 1
        basis = f"CPU ({hardware.cpu.physical_cores} cores)"
    utilization = _utilization(job, on_gpu=bool(gpus))
    scaling = MULTI_GPU_EFFICIENCY if devices > 1 else 1.0
    effective = peak * TERA * utilization * devices * scaling
    tokens_per_second = effective / flops_per_token(job, profile)
    step_tokens = tokens_per_step(job, devices)
    seconds_per_step = step_tokens / tokens_per_second
    steps, upper_bound = planned_steps(job, devices)
    return ThroughputEstimate(
        tokens_per_second=tokens_per_second,
        seconds_per_step=seconds_per_step,
        steps=steps,
        seconds=None if steps is None else steps * seconds_per_step,
        peak_tflops=peak * devices,
        utilization=utilization,
        basis=basis,
        upper_bound=upper_bound,
    )


def peak_tflops(gpu: GpuInfo) -> float:
    name = gpu.name.upper()
    for marker, tflops in PEAK_BF16_TFLOPS:
        if marker in name:
            return tflops
    if gpu.accelerator is Accelerator.MPS:
        return APPLE_TFLOPS
    if gpu.compute_capability is not None:
        for capability, tflops in PEAK_BY_CAPABILITY:
            if gpu.compute_capability >= capability:
                return tflops
    return UNKNOWN_GPU_TFLOPS


def flops_per_token(job: TrainingJob, profile: ModelProfile) -> float:
    parameters = profile.parameters
    training = job.training
    passes = 4.0 if training.adapter.enabled else 6.0
    if training.memory.gradient_checkpointing:
        passes += 2.0
    if uses_reference_model(training.objective):
        passes += 2.0
    sequence = job.data.preprocessing.max_seq_length
    attention = 6.0 * profile.num_layers * profile.hidden_size * sequence
    return passes * parameters + attention


def tokens_per_step(job: TrainingJob, devices: int) -> int:
    hyperparameters = job.training.hyperparameters
    sequences = 2 if job.training.objective.type in PAIRED_PREFERENCE_OBJECTIVES else 1
    examples = hyperparameters.per_device_batch_size * hyperparameters.gradient_accumulation_steps
    return examples * devices * sequences * job.data.preprocessing.max_seq_length


def planned_steps(job: TrainingJob, devices: int) -> tuple[int | None, bool]:
    hyperparameters = job.training.hyperparameters
    if hyperparameters.max_steps:
        return hyperparameters.max_steps, False
    rows = count_rows(job)
    if rows is None:
        return None, False
    ratio = job.data.validation.split_ratio or 0.0
    batch = (
        hyperparameters.per_device_batch_size
        * hyperparameters.gradient_accumulation_steps
        * devices
    )
    per_epoch = math.ceil(rows * (1 - ratio) / batch)
    return max(math.ceil(per_epoch * hyperparameters.epochs), 1), True


def count_rows(job: TrainingJob) -> int | None:
    """Examples in the training data, when every source is a local line-based file."""
    total = 0
    for source in job.data.train:
        path = Path(source.path).expanduser()
        if source.format not in COUNTED_FORMATS or not path.is_file():
            return None
        if path.stat().st_size > MAX_COUNTED_BYTES:
            return None
        with path.open("rb") as file:
            lines = sum(chunk.count(b"\n") for chunk in iter(lambda: file.read(1 << 20), b""))
        total += max(lines - 1, 0) if source.format in HEADER_FORMATS else lines
    return total


def _utilization(job: TrainingJob, *, on_gpu: bool) -> float:
    if not on_gpu:
        return 0.5
    if job.model.quantization.enabled:
        return 0.2
    return 0.3 if job.training.adapter.enabled else 0.4
