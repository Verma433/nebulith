from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import BaseModel

from nebulith.events import EventSink, EventType
from nebulith.spec.data import DatasetSource
from nebulith.spec.issues import SpecIssue
from nebulith.spec.job import TrainingJob

if TYPE_CHECKING:
    from datasets import Dataset, IterableDataset

PLUGIN_API_VERSION = 1


class Group(StrEnum):
    """Entry point groups, one per extension point."""

    ENGINES = "nebulith.engines"
    DATA_LOADERS = "nebulith.data_loaders"
    EXPORTERS = "nebulith.exporters"
    TRACKERS = "nebulith.trackers"
    SCHEDULERS = "nebulith.schedulers"
    PROVIDERS = "nebulith.providers"


class Plugin:
    """Base of every plugin. An entry point names a subclass, created without arguments."""

    api_version: ClassVar[int] = PLUGIN_API_VERSION
    description: ClassVar[str] = ""
    Options: ClassVar[type[BaseModel] | None] = None

    def parse_options(self, raw: Mapping[str, Any]) -> Any:
        """The plugin's settings from the spec, validated by its Options model when it has one."""
        return dict(raw) if self.Options is None else self.Options.model_validate(dict(raw))

    def check(self, job: TrainingJob, options: Any) -> Iterable[SpecIssue]:  # noqa: ARG002
        """Problems with a spec that uses this plugin, beyond its Options model."""
        return ()


def _size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


@dataclass(frozen=True, slots=True, kw_only=True)
class TrainingContext:
    """What a training engine receives: the spec, its folders and the run's event log."""

    job: TrainingJob
    options: Any
    run_directory: Path
    checkpoints: Path
    artifacts: Path
    resume_from: str | None
    events: EventSink
    primary: bool = True

    def metrics(self, values: Mapping[str, float], step: int) -> None:
        if self.primary and values:
            self.events.emit(EventType.METRIC, dict(values), step=step)

    def checkpoint(self, path: Path, step: int) -> None:
        if self.primary:
            self.events.emit(EventType.CHECKPOINT_SAVED, {"path": str(path)}, step=step)

    def artifact(self, kind: str, path: Path) -> None:
        if self.primary:
            self.events.emit(
                EventType.ARTIFACT_CREATED, {"kind": kind, "path": str(path), "bytes": _size(path)}
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class TrainingResult:
    global_step: int
    weights: Path | None = None
    metrics: Mapping[str, float] = field(default_factory=dict[str, float])


class TrainingEngine(Plugin):
    """Trains a model from a spec. It runs in every process the launcher starts."""

    def train(self, context: TrainingContext) -> TrainingResult:
        raise NotImplementedError


class DataLoader(Plugin):
    """Reads a data source whose format is plugin, as a Hugging Face dataset."""

    def load(
        self, source: DatasetSource, options: Any, *, streaming: bool
    ) -> "Dataset | IterableDataset":
        raise NotImplementedError


@dataclass(frozen=True, slots=True, kw_only=True)
class ExportContext:
    job: TrainingJob
    options: Any
    weights: Path | None
    merged: Path | None
    directory: Path


class Exporter(Plugin):
    """Packages or publishes the trained weights. Returns the folder, file or URL it made."""

    def export(self, context: ExportContext) -> Path | str:
        raise NotImplementedError


class Tracker(Plugin):
    """Receives every metric a run logs, from any engine."""

    def start(self, job: TrainingJob, options: Any, run_id: str) -> None:
        pass

    def log(self, metrics: Mapping[str, float], step: int | None) -> None:
        raise NotImplementedError

    def finish(self, outcome: str) -> None:
        pass


@dataclass(frozen=True, slots=True, kw_only=True)
class SchedulerContext:
    job: TrainingJob
    options: Any
    run_directory: Path
    command: list[str]
    environment: Mapping[str, str]
    log_file: Path


class Scheduler(Plugin):
    """Runs the runner command on a compute target the agent reaches, such as a batch system."""

    def submit(self, context: SchedulerContext) -> str:
        raise NotImplementedError

    def poll(self, job_id: str, options: Any) -> int | None:
        """The exit code once the job has ended, None while it is queued or running."""
        raise NotImplementedError

    def cancel(self, job_id: str, options: Any) -> None:
        raise NotImplementedError


class InstanceState(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    TERMINATED = "terminated"


class CloudProviderError(Exception):
    """A provider refused or failed a request; the message is shown to users as written."""


@dataclass(frozen=True, slots=True, kw_only=True)
class InstanceRequest:
    """One GPU instance for a cloud target. It must accept SSH logins with the public key."""

    target: str
    name: str
    ssh_public_key: str
    options: Any


@dataclass(frozen=True, slots=True, kw_only=True)
class Instance:
    id: str
    state: InstanceState
    host: str | None = None
    port: int = 22
    user: str | None = None
    host_key: str | None = None
    hourly_price: float | None = None
    message: str | None = None


class CloudProvider(Plugin):
    """Starts and stops the GPU instances of cloud targets. It runs in the control plane.

    The methods block; the control plane calls them outside its event loop. Credentials come
    from the control plane's environment or the provider's own configuration, never options.
    """

    def launch(self, request: InstanceRequest) -> Instance:
        raise NotImplementedError

    def describe(self, instance_id: str, options: Any) -> Instance:
        """The instance's current state; TERMINATED once it is gone, for whatever reason."""
        raise NotImplementedError

    def terminate(self, instance_id: str, options: Any) -> None:
        """Deletes the instance and its disks. An instance that no longer exists is not an error."""
        raise NotImplementedError
