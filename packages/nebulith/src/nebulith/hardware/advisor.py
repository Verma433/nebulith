from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

from nebulith.hardware.capabilities import Capabilities, capabilities
from nebulith.hardware.estimator import GIB, estimate_memory
from nebulith.hardware.profile import ModelProfile
from nebulith.protocol.estimate import AdviceLevel
from nebulith.protocol.hardware import HardwareSnapshot
from nebulith.spec.changes import with_changes
from nebulith.spec.job import TrainingJob
from nebulith.spec.model import AttentionImplementation, ConfigModel, DType
from nebulith.spec.resources import Distribution
from nebulith.spec.training import Optimizer, Precision

LOW_UTILIZATION = 0.5
MIN_SEQUENCE_TO_HALVE = 512
FULL_PRECISION_OPTIMIZERS = frozenset(
    {Optimizer.ADAMW_TORCH, Optimizer.ADAMW_TORCH_FUSED, Optimizer.PAGED_ADAMW_32BIT}
)


@dataclass(frozen=True, slots=True)
class Advice:
    code: str
    level: AdviceLevel
    message: str
    changes: Mapping[str, Any] = field(default_factory=dict[str, Any])


def advise(job: TrainingJob, profile: ModelProfile, hardware: HardwareSnapshot) -> list[Advice]:
    gpus = hardware.gpus[: job.resources.gpus_per_node]
    caps = capabilities(gpus[0] if gpus else None, hardware.os)
    return [
        *_gpu_count(job, hardware),
        *_feature_support(job, caps),
        *_memory(job, profile, hardware, caps),
    ]


def _gpu_count(job: TrainingJob, hardware: HardwareSnapshot) -> Iterator[Advice]:
    requested, available = job.resources.gpus_per_node, len(hardware.gpus)
    if requested > available:
        yield Advice(
            "insufficient_gpus",
            AdviceLevel.WARNING,
            f"{requested} GPUs per node requested, {available} detected.",
            {"resources.gpus_per_node": available},
        )
    elif requested == 0 and available:
        yield Advice(
            "gpu_unused",
            AdviceLevel.INFO,
            f"Training on CPU although {available} GPU(s) are available.",
            {"resources.gpus_per_node": 1},
        )
    elif requested == 0:
        yield Advice(
            "cpu_training",
            AdviceLevel.INFO,
            "CPU training is very slow; it suits tiny models and tests.",
        )


def _feature_support(job: TrainingJob, caps: Capabilities) -> Iterator[Advice]:
    precision, model = job.training.precision, job.model
    device = caps.accelerator.upper()
    if precision is Precision.BF16 and not caps.bf16:
        changes: dict[str, Any] = {"training.precision": "fp16"}
        if model.dtype is DType.BFLOAT16:
            changes["model.dtype"] = "float16"
        if model.quantization.enabled:
            changes["model.quantization.compute_dtype"] = "float16"
        yield Advice(
            "bf16_unsupported", AdviceLevel.WARNING, f"{device} lacks bf16 support.", changes
        )
    if precision is Precision.FP16 and not caps.fp16:
        yield Advice(
            "fp16_unsupported",
            AdviceLevel.WARNING,
            f"{device} lacks fp16 training support.",
            {"training.precision": "bf16", "model.dtype": "bfloat16"},
        )
    if precision is Precision.FP8 and not caps.fp8:
        yield Advice(
            "fp8_unsupported",
            AdviceLevel.WARNING,
            "fp8 needs an NVIDIA GPU with compute capability 8.9 or newer.",
            {"training.precision": "bf16" if caps.bf16 else "fp16"},
        )
    if model.attn_implementation is AttentionImplementation.FLASH_ATTENTION_2 and (
        not caps.flash_attention_2
    ):
        yield Advice(
            "flash_attention_unsupported",
            AdviceLevel.WARNING,
            f"Flash Attention 2 is unavailable on {device}.",
            {"model.attn_implementation": "sdpa"},
        )
    if model.quantization.enabled and not caps.bitsandbytes:
        yield Advice(
            "bitsandbytes_unsupported",
            AdviceLevel.WARNING,
            f"bitsandbytes quantization is unavailable on {device}.",
        )
    deepspeed = job.resources.effective_distribution is Distribution.DEEPSPEED
    if deepspeed and not caps.deepspeed:
        yield Advice(
            "deepspeed_unsupported",
            AdviceLevel.WARNING,
            "DeepSpeed requires Linux. Use FSDP or run on a Linux target (WSL2 works).",
            {"resources.distribution": "fsdp", "resources.deepspeed": None},
        )


def _memory(
    job: TrainingJob, profile: ModelProfile, hardware: HardwareSnapshot, caps: Capabilities
) -> Iterator[Advice]:
    on_cpu = job.resources.gpus_per_node == 0 or not hardware.gpus
    gpus = hardware.gpus[: job.resources.gpus_per_node]
    capacity = hardware.memory.total_bytes if on_cpu else min(g.memory_total_bytes for g in gpus)
    device = "system RAM" if on_cpu else gpus[0].name
    required = estimate_memory(job, profile).per_device_bytes

    if required <= capacity:
        if required < capacity * LOW_UTILIZATION:
            yield Advice(
                "memory_headroom",
                AdviceLevel.INFO,
                f"Estimated peak {_gib(required)} of {_gib(capacity)} on {device}; "
                "a larger per_device_batch_size may improve throughput.",
            )
        return

    yield Advice(
        "memory_exceeded",
        AdviceLevel.WARNING,
        f"Estimated peak {_gib(required)} per device exceeds {_gib(capacity)} on {device}.",
    )
    savers = list(_memory_savers(job, caps))
    for saver in savers:
        reduced = estimate_memory(with_changes(job, saver.changes), profile).per_device_bytes
        if reduced < required:
            verdict = "fits" if reduced <= capacity else "still too large"
            yield Advice(
                saver.code,
                AdviceLevel.INFO,
                f"{saver.description}: ~{_gib(reduced)} ({verdict}).",
                saver.changes,
            )
    yield _combined_plan(job, profile, capacity, savers)


@dataclass(frozen=True, slots=True)
class _Saver:
    code: str
    description: str
    changes: dict[str, Any]
    preserves_results: bool = True


def _combined_plan(
    job: TrainingJob, profile: ModelProfile, capacity: int, savers: list[_Saver]
) -> Advice:
    def peak(plan: list[_Saver]) -> int:
        merged = {path: value for saver in plan for path, value in saver.changes.items()}
        return estimate_memory(with_changes(job, merged), profile).per_device_bytes

    plan: list[_Saver] = []
    reduced = estimate_memory(job, profile).per_device_bytes
    for saver in (s for s in savers if s.preserves_results):
        plan.append(saver)
        reduced = peak(plan)
        if reduced <= capacity:
            for candidate in reversed(plan[:-1]):
                trimmed = [s for s in plan if s is not candidate]
                if peak(trimmed) <= capacity:
                    plan = trimmed
            reduced = peak(plan)
            changes = {path: value for saver in plan for path, value in saver.changes.items()}
            return Advice(
                "fit_plan",
                AdviceLevel.INFO,
                f"Combined plan: apply these together for ~{_gib(reduced)} (fits).",
                changes,
            )
    return Advice(
        "no_fit",
        AdviceLevel.WARNING,
        f"Even combined, the run needs ~{_gib(reduced)} per device. Use a smaller model, "
        "shorter sequences, more GPUs or a GPU with more memory.",
    )


def _memory_savers(job: TrainingJob, caps: Capabilities) -> Iterator[_Saver]:
    training, hp = job.training, job.training.hyperparameters
    trains_from_scratch = isinstance(job.model, ConfigModel)

    if not training.memory.gradient_checkpointing:
        yield _Saver(
            "enable_gradient_checkpointing",
            "Enable gradient checkpointing",
            {"training.memory.gradient_checkpointing": True},
        )
    if job.model.attn_implementation is AttentionImplementation.EAGER:
        yield _Saver("use_sdpa", "Use SDPA attention", {"model.attn_implementation": "sdpa"})
    if hp.per_device_batch_size > 1:
        steps = hp.per_device_batch_size * hp.gradient_accumulation_steps
        yield _Saver(
            "reduce_batch_size",
            f"Batch size 1 with {steps} accumulation steps (same effective batch)",
            {
                "training.hyperparameters.per_device_batch_size": 1,
                "training.hyperparameters.gradient_accumulation_steps": steps,
            },
        )
    if hp.optimizer in FULL_PRECISION_OPTIMIZERS and caps.bitsandbytes:
        yield _Saver(
            "use_8bit_optimizer",
            "Use the paged 8-bit AdamW optimizer",
            {"training.hyperparameters.optimizer": "paged_adamw_8bit"},
        )
    unsharded = job.resources.effective_distribution in {Distribution.NONE, Distribution.DDP}
    if job.resources.world_size > 1 and unsharded:
        yield _Saver("use_fsdp", "Shard model state with FSDP", {"resources.distribution": "fsdp"})
    if not training.memory.cpu_offload and caps.deepspeed:
        yield _Saver(
            "offload_optimizer",
            "Offload optimizer states to CPU RAM",
            {"training.memory.cpu_offload": True},
        )
    if not training.adapter.enabled and not trains_from_scratch:
        yield _Saver("use_lora", "Train a LoRA adapter", {"training.adapter.type": "lora"})
    if not job.model.quantization.enabled and not trains_from_scratch and caps.bitsandbytes:
        adapter = training.adapter.type if training.adapter.enabled else "lora"
        yield _Saver(
            "use_qlora",
            "Load base weights in 4-bit (QLoRA)",
            {
                "training.adapter.type": adapter,
                "model.quantization.method": "bitsandbytes",
                "model.quantization.bits": 4,
            },
        )
    seq = job.data.preprocessing.max_seq_length
    if seq >= MIN_SEQUENCE_TO_HALVE:
        yield _Saver(
            "reduce_sequence_length",
            f"Reduce max_seq_length to {seq // 2}",
            {"data.preprocessing.max_seq_length": seq // 2},
            preserves_results=False,
        )


def _gib(value: float) -> str:
    return f"{value / GIB:.1f} GiB"
