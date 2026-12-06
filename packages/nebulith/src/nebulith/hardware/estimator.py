from dataclasses import dataclass

from nebulith.hardware.profile import ModelProfile
from nebulith.spec.job import TrainingJob
from nebulith.spec.model import AttentionImplementation
from nebulith.spec.resources import DeepSpeed, Distribution, Fsdp, FsdpSharding, Resources
from nebulith.spec.training import (
    PAIRED_PREFERENCE_OBJECTIVES,
    REFERENCE_MODEL_OBJECTIVES,
    Adapter,
    AdapterType,
    Optimizer,
    Precision,
)

GIB = 1024**3
CUDA_CONTEXT_BYTES = 800 * 1024**2
ALLOCATOR_OVERHEAD = 0.10
ADAPTER_PARAM_BYTES = 4
QUANTIZED_PARAM_BYTES = {4: 0.55, 8: 1.05}


@dataclass(frozen=True, slots=True, kw_only=True)
class MemoryEstimate:
    total_parameters: int
    trainable_parameters: int
    weights_bytes: int
    gradients_bytes: int
    optimizer_bytes: int
    activations_bytes: int
    overhead_bytes: int
    cpu_offload_bytes: int

    @property
    def per_device_bytes(self) -> int:
        return (
            self.weights_bytes
            + self.gradients_bytes
            + self.optimizer_bytes
            + self.activations_bytes
            + self.overhead_bytes
        )


@dataclass(frozen=True, slots=True)
class _Sharding:
    weights: int = 1
    gradients: int = 1
    optimizer: int = 1


def estimate_memory(job: TrainingJob, profile: ModelProfile) -> MemoryEstimate:
    model, training = job.model, job.training
    total = profile.parameters
    trainable = trainable_parameters(training.adapter, profile)

    if training.adapter.enabled:
        base_bytes = (
            QUANTIZED_PARAM_BYTES[model.quantization.bits]
            if model.quantization.enabled
            else model.dtype.bytes
        )
        weights = total * base_bytes + trainable * ADAPTER_PARAM_BYTES
        trainable_bytes = ADAPTER_PARAM_BYTES
    else:
        weights = total * model.dtype.bytes
        trainable_bytes = model.dtype.bytes
        if training.objective.type in REFERENCE_MODEL_OBJECTIVES:
            weights *= 2

    gradients = trainable * trainable_bytes
    optimizer = trainable * optimizer_state_bytes(
        training.hyperparameters.optimizer, trainable_bytes
    )

    sharding = _sharding(job.resources)
    weights /= sharding.weights
    gradients /= sharding.gradients
    optimizer /= sharding.optimizer

    offloaded = 0.0
    if _offloads_optimizer(job):
        offloaded += optimizer
        optimizer = 0.0
    if _offloads_parameters(job.resources):
        offloaded += weights
        weights = 0.0

    activations = _activation_bytes(job, profile)
    subtotal = weights + gradients + optimizer + activations
    context = CUDA_CONTEXT_BYTES if job.resources.gpus_per_node > 0 else 0
    return MemoryEstimate(
        total_parameters=total,
        trainable_parameters=trainable,
        weights_bytes=round(weights),
        gradients_bytes=round(gradients),
        optimizer_bytes=round(optimizer),
        activations_bytes=round(activations),
        overhead_bytes=round(context + subtotal * ALLOCATOR_OVERHEAD),
        cpu_offload_bytes=round(offloaded),
    )


def trainable_parameters(adapter: Adapter, profile: ModelProfile) -> int:
    if not adapter.enabled:
        return profile.parameters
    modules = profile.linear_modules()
    if adapter.target_modules != "all-linear":
        fallback = (profile.hidden_size, profile.hidden_size, 1)
        modules = {name: modules.get(name, fallback) for name in adapter.target_modules}
    match adapter.type:
        case AdapterType.LORA:
            per_layer = sum(adapter.r * (i + o) * n for i, o, n in modules.values())
        case AdapterType.DORA:
            per_layer = sum((adapter.r * (i + o) + o) * n for i, o, n in modules.values())
        case AdapterType.IA3 | AdapterType.NONE:
            per_layer = sum(o * n for _, o, n in modules.values())
    return per_layer * profile.num_layers


def optimizer_state_bytes(optimizer: Optimizer, param_bytes: float) -> float:
    match optimizer:
        case Optimizer.ADAMW_TORCH | Optimizer.ADAMW_TORCH_FUSED:
            return 2 * param_bytes
        case Optimizer.PAGED_ADAMW_32BIT:
            return 8
        case Optimizer.ADAMW_BNB_8BIT | Optimizer.PAGED_ADAMW_8BIT:
            return 2
        case Optimizer.LION_32BIT:
            return 4
        case Optimizer.LION_8BIT:
            return 1
        case Optimizer.ADAFACTOR | Optimizer.SGD:
            return 0


def _activation_bytes(job: TrainingJob, profile: ModelProfile) -> float:
    seq = job.data.preprocessing.max_seq_length
    tokens = seq * job.training.hyperparameters.per_device_batch_size
    if job.training.objective.type in PAIRED_PREFERENCE_OBJECTIVES:
        tokens *= 2
    width = 4 if job.training.precision is Precision.FP32 else 2
    scale = width / 2

    h = profile.hidden_size
    mlp_width = profile.intermediate_size * profile.experts_per_token
    mlp = 19 * mlp_width / 4 * (1.5 if profile.gated_mlp else 1.0)
    per_token = (15 * h + mlp) * scale
    if job.model.attn_implementation is AttentionImplementation.EAGER:
        per_token += 5 * profile.num_attention_heads * seq * scale
    full_layer = tokens * per_token

    if job.training.memory.gradient_checkpointing:
        stored = profile.num_layers * tokens * h * width + full_layer
    else:
        stored = profile.num_layers * full_layer
    logits = tokens * profile.vocab_size * (width + 8)
    return stored + logits


def _sharding(resources: Resources) -> _Sharding:
    n = resources.world_size
    match resources.effective_distribution:
        case Distribution.FSDP:
            fsdp = resources.fsdp or Fsdp()
            match fsdp.sharding:
                case FsdpSharding.FULL_SHARD:
                    return _Sharding(n, n, n)
                case FsdpSharding.HYBRID_SHARD:
                    per_node = max(resources.gpus_per_node, 1)
                    return _Sharding(per_node, per_node, per_node)
                case FsdpSharding.SHARD_GRAD_OP:
                    return _Sharding(1, n, n)
                case FsdpSharding.NO_SHARD:
                    return _Sharding()
        case Distribution.DEEPSPEED:
            stage = (resources.deepspeed or DeepSpeed()).stage
            return _Sharding(n if stage == 3 else 1, n if stage >= 2 else 1, n)
        case Distribution.AUTO | Distribution.NONE | Distribution.DDP:
            return _Sharding()


def _offloads_optimizer(job: TrainingJob) -> bool:
    resources = job.resources
    return (
        job.training.memory.cpu_offload
        or (resources.deepspeed is not None and resources.deepspeed.offload_optimizer)
        or (resources.fsdp is not None and resources.fsdp.cpu_offload)
    )


def _offloads_parameters(resources: Resources) -> bool:
    return (resources.deepspeed is not None and resources.deepspeed.offload_parameters) or (
        resources.fsdp is not None and resources.fsdp.cpu_offload
    )
