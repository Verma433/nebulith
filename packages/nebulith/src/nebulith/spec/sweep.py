import itertools
import math
import random
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, Self

from pydantic import Field, model_validator

from nebulith.spec._base import SpecModel, param
from nebulith.spec.io import validate_spec
from nebulith.spec.issues import SpecIssue
from nebulith.spec.job import NAME_PATTERN, TrainingJob

MAX_TRIALS = 1000
SWEEP_PATH_PATTERN = r"^[a-z_][a-z0-9_]*(\.[a-z_][a-z0-9_]*)+$"
FIXED_PATHS = ("api_version", "apiVersion", "kind", "metadata")
SWEEP_TAG = "sweep"

SweepValue = str | int | float | bool


class SweepParameter(SpecModel):
    path: str = param(
        description="Dotted spec field to vary, e.g. training.hyperparameters.learning_rate.",
        pattern=SWEEP_PATH_PATTERN,
    )
    values: list[SweepValue] | None = param(
        None, description="Values to try. Grid sweeps need them.", min_length=1
    )
    min: float | None = param(None, description="Lowest value of a random range.")
    max: float | None = param(None, description="Highest value of a random range.")
    scale: Literal["linear", "log"] = param(
        "linear", description="log samples evenly in orders of magnitude, e.g. learning rates."
    )
    integer: bool = param(default=False, description="Round sampled values to whole numbers.")

    @model_validator(mode="after")
    def _one_kind_of_range(self) -> Self:
        ranged = self.min is not None or self.max is not None
        if (self.values is None) == (not ranged):
            raise ValueError("give either values, or min and max")
        if ranged:
            if self.min is None or self.max is None or self.min >= self.max:
                raise ValueError("min must be below max")
            if self.scale == "log" and self.min <= 0:
                raise ValueError("a log range must be above 0")
        if self.path.split(".")[0] in FIXED_PATHS:
            raise ValueError(f"{self.path} cannot be swept")
        return self


class SweepPlan(SpecModel):
    method: Literal["grid", "random"] = param(
        "grid", description="grid tries every combination; random samples trials combinations."
    )
    trials: int | None = param(
        None, description="Number of random combinations.", ge=1, le=MAX_TRIALS
    )
    seed: int = param(0, description="Seed of random sampling.", ge=0)
    parameters: list[SweepParameter] = Field(
        min_length=1, description="Fields to vary and the values they take."
    )

    @model_validator(mode="after")
    def _expandable(self) -> Self:
        paths = [parameter.path for parameter in self.parameters]
        if len(set(paths)) != len(paths):
            raise ValueError("each field can be swept once")
        if self.method == "random":
            if self.trials is None:
                raise ValueError("random sweeps need trials")
            return self
        if any(parameter.values is None for parameter in self.parameters):
            raise ValueError("grid sweeps need values for every parameter; use random for ranges")
        if self.size > MAX_TRIALS:
            raise ValueError(f"the grid has {self.size} combinations; at most {MAX_TRIALS}")
        return self

    @property
    def size(self) -> int:
        if self.method == "random":
            return self.trials or 0
        return math.prod(len(parameter.values or []) for parameter in self.parameters)


class SweepDocument(SweepPlan):
    api_version: Literal["nebulith/v1"] = Field(alias="apiVersion", description="Format version.")
    kind: Literal["Sweep"] = Field(description="Document type.")
    name: str = param(description="Prefix of the trial run names.", pattern=NAME_PATTERN)
    base: str = param(
        description="Job spec file the sweep varies, relative to this file.", min_length=1
    )


@dataclass(frozen=True, slots=True)
class Trial:
    index: int
    values: dict[str, SweepValue]
    job: TrainingJob


class SweepError(ValueError):
    def __init__(self, trial: int, values: Mapping[str, SweepValue], issues: list[SpecIssue]):
        detail = "; ".join(f"{issue.path}: {issue.message}" for issue in issues[:3])
        assigned = ", ".join(f"{path}={value!r}" for path, value in values.items())
        super().__init__(f"trial {trial} ({assigned}) is not a valid spec: {detail}")
        self.trial = trial
        self.issues = issues


def combinations(plan: SweepPlan) -> list[dict[str, SweepValue]]:
    """The values of each trial, in a stable order."""
    if plan.method == "grid":
        grids = [parameter.values or [] for parameter in plan.parameters]
        paths = [parameter.path for parameter in plan.parameters]
        return [dict(zip(paths, chosen, strict=True)) for chosen in itertools.product(*grids)]
    generator = random.Random(plan.seed)  # noqa: S311
    return [
        {parameter.path: _sample(parameter, generator) for parameter in plan.parameters}
        for _ in range(plan.trials or 0)
    ]


def expand(job: TrainingJob, plan: SweepPlan, *, name: str | None = None) -> list[Trial]:
    """One validated spec per trial, named <name>-<n> and tagged sweep and sweep:<name>."""
    stem = name or job.metadata.name
    width = max(2, len(str(plan.size)))
    base = job.model_dump(mode="json", by_alias=True)
    tags = [*job.metadata.tags, SWEEP_TAG, f"{SWEEP_TAG}:{stem}"]
    trials: list[Trial] = []
    for index, values in enumerate(combinations(plan), start=1):
        data = _assign(base, values)
        data["metadata"] = data["metadata"] | {
            "name": f"{stem}-{index:0{width}d}",
            "tags": list(dict.fromkeys(tags)),
        }
        result = validate_spec(data)
        if result.job is None or result.errors:
            raise SweepError(index, values, list(result.errors))
        trials.append(Trial(index, values, result.job))
    return trials


def _sample(parameter: SweepParameter, generator: random.Random) -> SweepValue:
    if parameter.values is not None:
        return generator.choice(parameter.values)
    low, high = parameter.min or 0.0, parameter.max or 0.0
    if parameter.scale == "log":
        value = math.exp(generator.uniform(math.log(low), math.log(high)))
    else:
        value = generator.uniform(low, high)
    return round(value) if parameter.integer else float(f"{value:.6g}")


def _assign(base: Mapping[str, Any], values: Mapping[str, SweepValue]) -> dict[str, Any]:
    data: dict[str, Any] = _copy(base)
    for dotted, value in values.items():
        *parents, leaf = dotted.split(".")
        node = data
        for key in parents:
            if not isinstance(node.get(key), dict):
                node[key] = {}
            node = node[key]
        node[leaf] = value
    return data


def _copy(value: Any) -> Any:
    if isinstance(value, Mapping):
        mapping: Mapping[str, Any] = value  # pyright: ignore[reportUnknownVariableType]
        return {key: _copy(item) for key, item in mapping.items()}
    if isinstance(value, list):
        return [_copy(item) for item in value]  # pyright: ignore[reportUnknownVariableType]
    return value
