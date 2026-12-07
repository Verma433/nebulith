from enum import StrEnum
from typing import Annotated, Any, Literal, cast

from pydantic import Field, StringConstraints, model_validator

from nebulith.spec._base import (
    ACCELERATE_DEEPSPEED_DOCS,
    ACCELERATE_FSDP_DOCS,
    KUBERNETES_JOB_DOCS,
    PLUGIN_NAME_PATTERN,
    SLURM_SBATCH_DOCS,
    SpecModel,
    param,
)

TARGET_NAME_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,62}$"
SLURM_DIRECTIVE_PATTERN = r"^--[A-Za-z][A-Za-z0-9-]*(=[A-Za-z0-9._:,/@%+=-]+)?$"
MODULE_PATTERN = r"^[A-Za-z0-9._/+-]+$"
HOST_PATH_PATTERN = r"^/[A-Za-z0-9._/+-]*$"
SCHEDULER_NAME_PATTERN = r"^[A-Za-z0-9._,:@+-]+$"
PBS_DIRECTIVE_PATTERN = r"^-[A-Za-z]( [A-Za-z0-9._:=,/@%+-]+)?$"
KUBERNETES_NAME_PATTERN = r"^[a-z0-9]([-a-z0-9]{0,61}[a-z0-9])?$"
KUBERNETES_QUANTITY_PATTERN = r"^[0-9]+(\.[0-9]+)?(m|k|Ki|M|Mi|G|Gi|T|Ti)?$"
LABEL_KEY_PATTERN = (
    r"^([a-z0-9]([-a-z0-9.]{0,251}[a-z0-9])?/)?[A-Za-z0-9]([-A-Za-z0-9_.]{0,61}[A-Za-z0-9])?$"
)
LABEL_VALUE_PATTERN = r"^([A-Za-z0-9]([-A-Za-z0-9_.]{0,61}[A-Za-z0-9])?)?$"
TIME_LIMIT_PATTERN = r"^(\d+-)?\d{1,3}:\d{2}:\d{2}$"

SlurmDirective = Annotated[str, StringConstraints(pattern=SLURM_DIRECTIVE_PATTERN)]
PbsDirective = Annotated[str, StringConstraints(pattern=PBS_DIRECTIVE_PATTERN)]
KubernetesName = Annotated[str, StringConstraints(pattern=KUBERNETES_NAME_PATTERN)]
LabelKey = Annotated[str, StringConstraints(pattern=LABEL_KEY_PATTERN)]
LabelValue = Annotated[str, StringConstraints(pattern=LABEL_VALUE_PATTERN)]
ModuleName = Annotated[str, StringConstraints(pattern=MODULE_PATTERN)]
HostPath = Annotated[str, StringConstraints(pattern=HOST_PATH_PATTERN)]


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


class SlurmScheduler(SpecModel):
    type: Literal["slurm"] = param("slurm", description="Batch scheduler.", docs=SLURM_SBATCH_DOCS)
    partition: str | None = param(
        None,
        description="Partition or queue.",
        docs=SLURM_SBATCH_DOCS,
        pattern=SCHEDULER_NAME_PATTERN,
    )
    account: str | None = param(
        None, description="Allocation account to charge.", pattern=SCHEDULER_NAME_PATTERN
    )
    qos: str | None = param(None, description="Quality of service.", pattern=SCHEDULER_NAME_PATTERN)
    time_limit: str | None = param(
        None,
        description="Wall-clock limit as [days-]hours:minutes:seconds.",
        pattern=TIME_LIMIT_PATTERN,
    )
    modules: list[ModuleName] = param(
        default_factory=list, description="Environment modules to load before launch."
    )
    extra_directives: list[SlurmDirective] = param(
        default_factory=list,
        description="Additional sbatch options, one --option or --option=value each, e.g. "
        "--exclusive.",
    )


class PbsScheduler(SpecModel):
    type: Literal["pbs"] = param(description="PBS Professional, OpenPBS or Torque.")
    flavor: Literal["pbspro", "torque"] = param(
        "pbspro",
        description="pbspro also covers OpenPBS and uses select; torque uses nodes and ppn.",
    )
    queue: str | None = param(
        None, description="Queue to submit to.", pattern=SCHEDULER_NAME_PATTERN
    )
    account: str | None = param(
        None, description="Allocation account to charge.", pattern=SCHEDULER_NAME_PATTERN
    )
    time_limit: str | None = param(
        None, description="Walltime as hours:minutes:seconds.", pattern=r"^\d{1,4}:\d{2}:\d{2}$"
    )
    modules: list[ModuleName] = param(
        default_factory=list, description="Environment modules to load before launch."
    )
    extra_directives: list[PbsDirective] = param(
        default_factory=list,
        description="Additional qsub options, one -x or -x value each, e.g. -l place=excl.",
    )


class KubernetesVolume(SpecModel):
    claim: KubernetesName = param(description="PersistentVolumeClaim to mount.")
    path: HostPath = param(
        description="Where the claim is mounted, in the pod and where the agent sees it."
    )
    read_only: bool = param(default=False, description="Mount the claim read-only.")


class KubernetesToleration(SpecModel):
    key: LabelKey = param(description="Taint key to tolerate.")
    operator: Literal["Exists", "Equal"] = param("Exists", description="How the taint matches.")
    value: LabelValue | None = param(None, description="Taint value when operator is Equal.")
    effect: Literal["NoSchedule", "PreferNoSchedule", "NoExecute"] | None = param(
        None, description="Taint effect to tolerate; empty tolerates all."
    )


class KubernetesScheduler(SpecModel):
    type: Literal["kubernetes"] = param(
        description="Kubernetes: a Job, or a Kubeflow PyTorchJob for several nodes.",
        docs=KUBERNETES_JOB_DOCS,
    )
    namespace: KubernetesName = param("default", description="Namespace the job runs in.")
    volumes: list[KubernetesVolume] = param(
        description="Shared claims mounted at the same path in the pods and the agent. The runs "
        "directory and the data must be on them.",
        min_length=1,
    )
    service_account: KubernetesName | None = param(None, description="Service account of the pods.")
    gpu_resource: str = param(
        "nvidia.com/gpu",
        description="Extended resource that requests GPUs.",
        pattern=LABEL_KEY_PATTERN,
    )
    cpu: str | None = param(
        None,
        description="CPU request per pod, e.g. 8 or 7500m.",
        pattern=KUBERNETES_QUANTITY_PATTERN,
    )
    memory: str | None = param(
        None,
        description="Memory request and limit per pod, e.g. 64Gi.",
        pattern=KUBERNETES_QUANTITY_PATTERN,
    )
    shm_size: str = param(
        "8Gi",
        description="Size of /dev/shm for data loader workers.",
        pattern=KUBERNETES_QUANTITY_PATTERN,
    )
    node_selector: dict[LabelKey, LabelValue] = param(
        default_factory=dict, description="Node labels the pods must run on."
    )
    tolerations: list[KubernetesToleration] = param(
        default_factory=list, description="Taints the pods tolerate, e.g. of GPU nodes."
    )
    priority_class: KubernetesName | None = param(None, description="Pod priority class.")
    image_pull_secrets: list[KubernetesName] = param(
        default_factory=list, description="Secrets for pulling the image."
    )
    time_limit: str | None = param(
        None,
        description="Wall-clock limit as [days-]hours:minutes:seconds.",
        pattern=TIME_LIMIT_PATTERN,
    )


class PluginScheduler(SpecModel):
    type: Literal["plugin"] = param(description="A scheduler plugin installed with the agent.")
    plugin: str = param(description="Name of the scheduler plugin.", pattern=PLUGIN_NAME_PATTERN)
    options: dict[str, Any] = param(
        default_factory=dict, description="Settings of the scheduler plugin."
    )


SchedulerSpec = Annotated[
    SlurmScheduler | PbsScheduler | KubernetesScheduler | PluginScheduler,
    Field(discriminator="type"),
]
Scheduler = SlurmScheduler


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
    python: str = param(
        "python3",
        description="Python interpreter inside the image, with Nebulith and its engine extra.",
        min_length=1,
    )
    binds: list[HostPath] = param(
        default_factory=list,
        description="Extra host folders to mount at the same path. The run directory and the "
        "folders of local paths in the spec are mounted automatically.",
    )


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
    scheduler: SchedulerSpec | None = param(
        None,
        description="Batch scheduler or cluster settings: Slurm, PBS, Kubernetes or a plugin.",
    )
    environment: EnvironmentSpec = param(
        default_factory=lambda: ManagedEnvironment(type="managed"),
        description="Software environment for the run.",
    )

    @model_validator(mode="before")
    @classmethod
    def _slurm_by_default(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        fields = cast(dict[str, Any], data)
        scheduler = fields.get("scheduler")
        if isinstance(scheduler, dict) and "type" not in scheduler:
            return {**fields, "scheduler": {"type": "slurm", **cast(dict[str, Any], scheduler)}}
        return fields

    @property
    def world_size(self) -> int:
        return self.nodes * max(self.gpus_per_node, 1)

    @property
    def effective_distribution(self) -> Distribution:
        if self.distribution is not Distribution.AUTO:
            return self.distribution
        return Distribution.DDP if self.world_size > 1 else Distribution.NONE
