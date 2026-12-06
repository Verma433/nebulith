from enum import StrEnum
from typing import Annotated, Literal

from pydantic import Field

from nebulith.spec._base import (
    ACCELERATE_DEEPSPEED_DOCS,
    ACCELERATE_FSDP_DOCS,
    SLURM_SBATCH_DOCS,
    SpecModel,
    param,
)

TARGET_NAME_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,62}$"


class Distribution(StrEnum):
    AUTO = "auto"
    NONE = "none"
    DDP = "ddp"
    FSDP = "fsdp"
    DEEPSPEED = "deepspeed"


class FsdpSharding(StrEnum):
    FULL_SHARD = "full_shard"
    SHARD_GRAD_OP = "shard_grad_op"
    HYBRID_SHARD = "hybrid_shard"
    NO_SHARD = "no_shard"


class Fsdp(SpecModel):
    sharding: FsdpSharding = param(
        FsdpSharding.FULL_SHARD,
        description="What FSDP shards across GPUs.",
        docs=ACCELERATE_FSDP_DOCS,
    )
    auto_wrap: Literal["transformer_layer", "size"] = param(
        "transformer_layer", description="How the model is split into FSDP units."
    )
    cpu_offload: bool = param(default=False, description="Offload parameters to CPU RAM.")


class DeepSpeed(SpecModel):
    stage: Literal[1, 2, 3] = param(
        2,
        description="ZeRO stage: 1 shards optimizer, 2 adds gradients, 3 adds parameters.",
        docs=ACCELERATE_DEEPSPEED_DOCS,
    )
    offload_optimizer: bool = param(default=False, description="Offload optimizer to CPU RAM.")
    offload_parameters: bool = param(
        default=False, description="Offload parameters to CPU RAM. Requires stage 3."
    )


class Scheduler(SpecModel):
    partition: str | None = param(None, description="Partition or queue.", docs=SLURM_SBATCH_DOCS)
    account: str | None = param(None, description="Allocation account to charge.")
    qos: str | None = param(None, description="Quality of service.")
    time_limit: str | None = param(
        None,
        description="Wall-clock limit as [days-]hours:minutes:seconds.",
        pattern=r"^(\d+-)?\d{1,3}:\d{2}:\d{2}$",
    )
    modules: list[str] = param(
        default_factory=list, description="Environment modules to load before launch."
    )
    extra_directives: list[str] = param(
        default_factory=list, description="Additional scheduler directives, e.g. --exclusive."
    )


class ManagedEnvironment(SpecModel):
    type: Literal["managed"] = param(
        description="Nebulith creates and caches a matching Python environment."
    )


class ExistingEnvironment(SpecModel):
    type: Literal["existing"] = param(description="Use a Python environment you manage.")
    python: str = param(description="Path to the Python interpreter.", min_length=1)


class ContainerEnvironment(SpecModel):
    type: Literal["container"] = param(description="Run inside a container image.")
    image: str = param(description="Image reference or .sif file path.", min_length=1)
    runtime: Literal["apptainer", "docker"] = param("apptainer", description="Container runtime.")


EnvironmentSpec = Annotated[
    ManagedEnvironment | ExistingEnvironment | ContainerEnvironment,
    Field(discriminator="type"),
]


class Resources(SpecModel):
    target: str = param(
        "local", description="Registered compute target name.", pattern=TARGET_NAME_PATTERN
    )
    nodes: int = param(1, description="Number of machines.", ge=1)
    gpus_per_node: int = param(1, description="GPUs per machine. 0 trains on CPU.", ge=0)
    distribution: Distribution = param(
        Distribution.AUTO, description="Multi-GPU strategy. auto picks DDP for multiple GPUs."
    )
    fsdp: Fsdp | None = param(None, description="FSDP settings when distribution is fsdp.")
    deepspeed: DeepSpeed | None = param(
        None, description="DeepSpeed settings when distribution is deepspeed."
    )
    scheduler: Scheduler | None = param(None, description="Batch scheduler settings.")
    environment: EnvironmentSpec = param(
        default_factory=lambda: ManagedEnvironment(type="managed"),
        description="Software environment for the run.",
    )

    @property
    def world_size(self) -> int:
        return self.nodes * max(self.gpus_per_node, 1)

    @property
    def effective_distribution(self) -> Distribution:
        if self.distribution is not Distribution.AUTO:
            return self.distribution
        return Distribution.DDP if self.world_size > 1 else Distribution.NONE
