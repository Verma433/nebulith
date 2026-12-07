from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from nebulith.plugins.api import TrainingContext, TrainingEngine, TrainingResult
from nebulith.plugins.output import follow_output, run_entry_point
from nebulith.spec.issues import SpecIssue
from nebulith.spec.job import TrainingJob

Parsed = tuple[int, dict[str, float]] | None


@dataclass
class _Progress:
    context: TrainingContext
    parse: Callable[[str], Parsed]
    find: Callable[[], dict[int, Path]]
    step: int = 0
    announced: set[int] = field(default_factory=set[int])

    def line(self, text: str) -> None:
        parsed = self.parse(text)
        if parsed is None:
            return
        step, values = parsed
        self.step = max(self.step, step)
        self.context.metrics(values, step)
        self.announce()

    def announce(self) -> None:
        for step, path in sorted(self.find().items()):
            if step not in self.announced:
                self.announced.add(step)
                self.context.checkpoint(path, step)


class ExternalEngine(TrainingEngine):
    """An engine whose own training entry point runs in each process the launcher starts.

    Launch, distribution across GPUs and nodes, and restarts stay with Nebulith's launchers;
    the engine reads a command line, and its log lines become metrics.
    """

    artifact_kind: ClassVar[str] = "checkpoint"

    def command(self, context: TrainingContext) -> tuple[list[str], str | None, Path | None]:
        """The arguments, and the module or script to run them with."""
        raise NotImplementedError

    def parse_line(self, line: str) -> Parsed:
        raise NotImplementedError

    def checkpoints(self, context: TrainingContext) -> dict[int, Path]:
        raise NotImplementedError

    def train(self, context: TrainingContext) -> TrainingResult:
        context.checkpoints.mkdir(parents=True, exist_ok=True)
        argv, module, script = self.command(context)
        progress = _Progress(context, self.parse_line, lambda: self.checkpoints(context))
        with follow_output(progress.line):
            run_entry_point(argv, module=module, script=script)
        progress.announce()
        saved = self.checkpoints(context)
        weights = saved[max(saved)] if saved else None
        if weights is not None:
            context.artifact(self.artifact_kind, weights)
        return TrainingResult(global_step=progress.step, weights=weights)


def common_issues(job: TrainingJob, engine: str, objectives: frozenset[str]) -> list[SpecIssue]:
    """What every engine adapter needs from the spec: steps, full weights and its objectives."""
    training = job.training
    issues: list[SpecIssue] = []
    if training.objective.type not in objectives:
        issues.append(
            SpecIssue(
                "training.objective",
                f"{engine} trains with {' or '.join(sorted(objectives))}",
                "conflict",
            )
        )
    if training.hyperparameters.max_steps is None:
        issues.append(
            SpecIssue(
                "training.hyperparameters.max_steps",
                f"{engine} counts training in steps; set max_steps",
                "missing_dependency",
            )
        )
    if training.adapter.enabled:
        issues.append(
            SpecIssue("training.adapter.type", f"{engine} trains all weights; use none", "conflict")
        )
    if job.data.preprocessing.pii is not None:
        issues.append(
            SpecIssue(
                "data.preprocessing.pii",
                f"{engine} reads the data itself; redact it before training",
                "conflict",
            )
        )
    return issues


def data_parallel_size(job: TrainingJob, model_parallel: int) -> int:
    return max(job.resources.world_size // max(model_parallel, 1), 1)
