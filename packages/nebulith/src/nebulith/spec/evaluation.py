import re
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import StringConstraints, field_validator

from nebulith.spec._base import HF_TRAINING_ARGS_DOCS, LM_EVAL_DOCS, SpecModel, param


class EvaluationStrategy(StrEnum):
    NO = "no"
    STEPS = "steps"
    EPOCH = "epoch"


EVALUATION_SET_PATTERN = r"^[a-z0-9][a-z0-9_]{0,39}$"
BENCHMARK_TASK_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$"

BenchmarkTask = Annotated[str, StringConstraints(pattern=BENCHMARK_TASK_PATTERN)]


class Benchmarks(SpecModel):
    tasks: list[BenchmarkTask] = param(
        description="lm-evaluation-harness tasks or groups, e.g. hellaswag, arc_easy, mmlu.",
        docs=LM_EVAL_DOCS,
        min_length=1,
    )
    num_fewshot: int | None = param(
        None, description="Examples shown before each question. Defaults to each task's own.", ge=0
    )
    limit: float | None = param(
        None,
        description="Examples per task: a count, or a fraction of the task below 1. Defaults "
        "to all.",
        gt=0,
    )
    batch_size: int = param(8, description="Examples scored at once.", ge=1)
    include_path: str | None = param(
        None,
        description="Folder of your own task YAML files, for private or offline benchmarks.",
        browse="directory",
    )
    offline: bool = param(
        default=False,
        description="Use only datasets already in the Hugging Face cache or on the target; "
        "never download.",
    )
    apply_chat_template: bool = param(
        default=False, description="Format prompts with the tokenizer's chat template."
    )


class ScoreMetric(StrEnum):
    EXACT_MATCH = "exact_match"
    BLEU = "bleu"
    ROUGE_L = "rouge_l"
    REGEX = "regex"


class EvaluationSet(SpecModel):
    name: str = param(
        description="Short name used in metric names (eval_<name>_<metric>).",
        pattern=EVALUATION_SET_PATTERN,
    )
    path: str = param(
        description="JSONL file with one example per line, on the target.",
        min_length=1,
        browse="file",
    )
    prompt_field: str = param("prompt", description="Field holding the prompt.", min_length=1)
    reference_field: str = param(
        "reference", description="Field holding the expected answer.", min_length=1
    )
    metrics: list[ScoreMetric] = param(
        default_factory=lambda: [ScoreMetric.EXACT_MATCH],
        description="Scores computed from the model's answers.",
        min_length=1,
    )
    regex: str | None = param(
        None, description="Pattern an answer must contain to pass the regex metric."
    )
    max_new_tokens: int = param(128, description="Longest answer generated.", ge=1, le=4096)
    limit: int | None = param(None, description="Evaluate at most this many examples.", ge=1)
    batch_size: int = param(8, description="Prompts generated together.", ge=1, le=256)

    @field_validator("regex")
    @classmethod
    def _compiles(cls, value: str | None) -> str | None:
        if value is not None:
            try:
                re.compile(value)
            except re.error as exc:
                raise ValueError(f"not a valid regular expression: {exc}") from exc
        return value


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
    sets: list[EvaluationSet] = param(
        default_factory=list,
        description="Your own evaluation sets, answered by the trained model after training.",
    )
    benchmarks: Benchmarks | None = param(
        None,
        description="Standard benchmarks run with lm-evaluation-harness after training.",
        docs=LM_EVAL_DOCS,
    )

    @property
    def enabled(self) -> bool:
        return self.strategy is not EvaluationStrategy.NO


class EarlyStopping(SpecModel):
    metric: str = param("eval_loss", description="Metric to monitor.", min_length=1)
    mode: Literal["min", "max"] = param("min", description="Whether lower or higher is better.")
    patience: int = param(3, description="Evaluations without improvement before stopping.", ge=1)
    min_delta: float = param(0.0, description="Minimum change that counts as improvement.", ge=0)
