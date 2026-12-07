from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from nebulith.plugins.api import Group
from nebulith.plugins.registry import PluginError, load
from nebulith.spec.data import DataFormat
from nebulith.spec.issues import Severity, SpecIssue
from nebulith.spec.job import TrainingJob
from nebulith.spec.output import PluginExport
from nebulith.spec.resources import PluginScheduler

RUNTIME_GROUPS = frozenset({Group.ENGINES, Group.DATA_LOADERS, Group.EXPORTERS, Group.TRACKERS})


@dataclass(frozen=True, slots=True)
class PluginReference:
    group: Group
    name: str
    location: str
    options: Mapping[str, Any]
    options_location: str


def references(job: TrainingJob) -> Iterator[PluginReference]:
    """Every plugin a spec names, with where it names it."""
    training = job.training
    if not training.builtin_engine:
        yield PluginReference(
            Group.ENGINES,
            training.engine,
            "training.engine",
            training.engine_options,
            "training.engine_options",
        )
    groups = (
        ("data.train", job.data.train),
        ("data.validation.sources", job.data.validation.sources),
    )
    for prefix, sources in groups:
        for index, source in enumerate(sources):
            if source.format is DataFormat.PLUGIN and source.loader:
                location = f"{prefix}[{index}]"
                yield PluginReference(
                    Group.DATA_LOADERS,
                    source.loader,
                    f"{location}.loader",
                    source.options,
                    f"{location}.options",
                )
    for index, export in enumerate(job.output.exports):
        if isinstance(export, PluginExport):
            location = f"output.exports[{index}]"
            yield PluginReference(
                Group.EXPORTERS,
                export.plugin,
                f"{location}.plugin",
                export.options,
                f"{location}.options",
            )
    for index, tracker in enumerate(job.tracking.plugins):
        location = f"tracking.plugins[{index}]"
        yield PluginReference(
            Group.TRACKERS,
            tracker.plugin,
            f"{location}.plugin",
            tracker.options,
            f"{location}.options",
        )
    scheduler = job.resources.scheduler
    if isinstance(scheduler, PluginScheduler):
        yield PluginReference(
            Group.SCHEDULERS,
            scheduler.plugin,
            "resources.scheduler.plugin",
            scheduler.options,
            "resources.scheduler.options",
        )


def check(job: TrainingJob, *, require: Collection[Group] = ()) -> list[SpecIssue]:
    """Problems with the plugins a spec names, as far as this environment can tell.

    A plugin of a required group must be installed here. Others are checked only when present,
    because they may be installed where the run executes rather than where it is checked.
    """
    issues: list[SpecIssue] = []
    for reference in references(job):
        try:
            plugin = load(reference.group, reference.name)
        except PluginError as exc:
            if reference.group in require or "not installed" not in str(exc):
                issues.append(SpecIssue(reference.location, str(exc), "plugin_unavailable"))
            else:
                issues.append(
                    SpecIssue(
                        reference.location,
                        f"{exc} here; the compute target must have it",
                        "plugin_unavailable",
                        Severity.WARNING,
                    )
                )
            continue
        try:
            options = plugin.parse_options(reference.options)
        except ValidationError as exc:
            issues.extend(_option_issues(reference.options_location, exc))
            continue
        issues.extend(plugin.check(job, options))
    return issues


def _option_issues(location: str, error: ValidationError) -> Iterator[SpecIssue]:
    for detail in error.errors():
        path = ".".join([location, *(str(part) for part in detail["loc"])])
        yield SpecIssue(path, detail["msg"], "invalid_option")
