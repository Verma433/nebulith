from enum import StrEnum
from typing import Literal

from nebulith.spec._base import SpecModel, param


class CheckpointStrategy(StrEnum):
    STEPS = "steps"
    EPOCH = "epoch"
    MINUTES = "minutes"


class ResumeMode(StrEnum):
    FULL = "full"
    WEIGHTS = "weights"


class KeepBest(SpecModel):
    metric: str = param("eval_loss", description="Metric used to rank checkpoints.", min_length=1)
    mode: Literal["min", "max"] = param("min", description="Whether lower or higher is better.")


class Checkpointing(SpecModel):
    strategy: CheckpointStrategy = param(
        CheckpointStrategy.STEPS, description="Unit of the checkpoint interval."
    )
    every: int = param(500, description="Interval between checkpoints in the chosen unit.", ge=1)
    keep_last: int | None = param(
        3, description="Most recent checkpoints to keep. null keeps all.", ge=1
    )
    keep_best: KeepBest | None = param(
        None, description="Also keep the best checkpoint by a metric."
    )
    resume_from: str | None = param(
        None, description="latest, a checkpoint ID, or a checkpoint path to resume from."
    )
    resume_mode: ResumeMode = param(
        ResumeMode.FULL,
        description="full restores weights, optimizer, scheduler and step and continues the "
        "schedule. weights loads only the model or adapter weights and starts a new schedule "
        "at step 0, so changed hyperparameters take full effect.",
    )
    auto_resume: bool = param(
        default=False,
        description="Continue from the latest checkpoint after preemption, a node failure, the "
        "scheduler's time limit or a transient error, instead of failing the run.",
    )
    max_restarts: int = param(
        3, description="Automatic restarts allowed before a failure is final.", ge=0, le=100
    )
    sharded: bool | None = param(
        None,
        description="Save FSDP checkpoints as one shard per GPU. null shards whenever FSDP is "
        "used; the final export is always a full model.",
    )

    def may_restart(self, restarts: int) -> bool:
        return self.auto_resume and restarts < self.max_restarts
