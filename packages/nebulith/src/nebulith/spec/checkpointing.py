from enum import StrEnum
from typing import Literal

from nebulith.spec._base import SpecModel, param


class CheckpointStrategy(StrEnum):
    STEPS = "steps"
    EPOCH = "epoch"
    MINUTES = "minutes"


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
