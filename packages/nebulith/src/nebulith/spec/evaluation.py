from enum import StrEnum
from typing import Literal

from nebulith.spec._base import HF_TRAINING_ARGS_DOCS, SpecModel, param


class EvaluationStrategy(StrEnum):
    NO = "no"
    STEPS = "steps"
    EPOCH = "epoch"


class Evaluation(SpecModel):
    strategy: EvaluationStrategy = param(
        EvaluationStrategy.NO,
        description="When to evaluate on validation data.",
        docs=HF_TRAINING_ARGS_DOCS,
    )
    every: int = param(500, description="Steps between evaluations when strategy is steps.", ge=1)
    metrics: list[Literal["loss", "perplexity"]] = param(
        default_factory=lambda: ["loss"], description="Metrics computed at each evaluation."
    )

    @property
    def enabled(self) -> bool:
        return self.strategy is not EvaluationStrategy.NO


class EarlyStopping(SpecModel):
    metric: str = param("eval_loss", description="Metric to monitor.", min_length=1)
    mode: Literal["min", "max"] = param("min", description="Whether lower or higher is better.")
    patience: int = param(3, description="Evaluations without improvement before stopping.", ge=1)
    min_delta: float = param(0.0, description="Minimum change that counts as improvement.", ge=0)
