"""Example Nebulith plugins, one per extension point (see docs/02-design/plugins.md)."""

import csv
import hashlib
import os
import sqlite3
import subprocess
import uuid
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from datasets import Dataset, IterableDataset
from nebulith.plugins import (
    CloudProvider,
    DataLoader,
    ExportContext,
    Exporter,
    Instance,
    InstanceRequest,
    InstanceState,
    Scheduler,
    SchedulerContext,
    Tracker,
)
from nebulith.spec import SpecIssue, TrainingJob
from nebulith.spec.data import DatasetSource
from pydantic import BaseModel, ConfigDict, Field


class SqliteOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(description="SELECT statement whose columns are the dataset's columns.")


class SqliteLoader(DataLoader):
    """Reads training samples from an SQLite database: path is the database file."""

    description = "Training samples from an SQLite query."
    Options = SqliteOptions

    def check(self, job: TrainingJob, options: Any) -> Iterable[SpecIssue]:
        if not options.query.lstrip().lower().startswith("select"):
            yield SpecIssue(
                "data.train", "the sqlite loader runs SELECT queries only", "invalid_option"
            )

    def load(
        self, source: DatasetSource, options: Any, *, streaming: bool
    ) -> Dataset | IterableDataset:
        with sqlite3.connect(Path(source.path).expanduser()) as connection:
            connection.row_factory = sqlite3.Row
            rows = [dict(row) for row in connection.execute(options.query)]
        dataset = Dataset.from_list(rows)
        return dataset.to_iterable_dataset() if streaming else dataset


class ChecksumExporter(Exporter):
    """Writes a SHA256SUMS manifest of the trained weights."""

    description = "A SHA256SUMS manifest of the exported weights."

    def export(self, context: ExportContext) -> Path:
        weights = context.merged or context.weights
        if weights is None:
            raise ValueError("the run produced no weights")
        context.directory.mkdir(parents=True, exist_ok=True)
        files = sorted(file for file in weights.rglob("*") if file.is_file())
        lines = [f"{_sha256(file)}  {file.relative_to(weights).as_posix()}" for file in files]
        manifest = context.directory / "SHA256SUMS"
        manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return manifest


class CsvOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(description="CSV file the metrics are appended to.")


class CsvTracker(Tracker):
    """Appends every metric to a CSV file: run, step, name, value."""

    description = "Metrics appended to a CSV file."
    Options = CsvOptions

    def start(self, job: TrainingJob, options: Any, run_id: str) -> None:
        self._path = Path(options.path).expanduser()
        self._run = run_id
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, metrics: Mapping[str, float], step: int | None) -> None:
        with self._path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            for name, value in metrics.items():
                writer.writerow([self._run, step, name, value])

    def finish(self, outcome: str) -> None:
        self.log({f"outcome_{outcome}": 1.0}, None)


class BackgroundScheduler(Scheduler):
    """Starts the run as a background process on the agent's machine; a scheduler template."""

    description = "Runs jobs as background processes of the agent's machine."

    def __init__(self) -> None:
        self._processes: dict[str, subprocess.Popen[bytes]] = {}

    def submit(self, context: SchedulerContext) -> str:
        log = context.log_file.open("ab")
        process = subprocess.Popen(  # noqa: S603
            context.command,
            env=_inherited() | dict(context.environment),
            stdout=log,
            stderr=subprocess.STDOUT,
            cwd=context.run_directory,
        )
        job_id = str(process.pid)
        self._processes[job_id] = process
        return job_id

    def poll(self, job_id: str, options: Any) -> int | None:
        process = self._processes.get(job_id)
        return None if process is None else process.poll()

    def cancel(self, job_id: str, options: Any) -> None:
        process = self._processes.get(job_id)
        if process is not None and process.poll() is None:
            process.terminate()


class LoopbackOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    host: str = "localhost"
    port: int = Field(default=22, ge=1, le=65535)
    user: str | None = None


class LoopbackProvider(CloudProvider):
    """Hands out an SSH server you already run as the instance; a cloud provider template.

    Add the target's public key, shown on the Targets page, to that server's authorized_keys.
    """

    description = "Uses an existing SSH server as the instance, to try cloud targets for free."
    Options = LoopbackOptions

    def __init__(self) -> None:
        self._terminated: set[str] = set()

    def launch(self, request: InstanceRequest) -> Instance:
        return self._instance(f"loopback-{uuid.uuid4().hex[:8]}", request.options)

    def describe(self, instance_id: str, options: Any) -> Instance:
        if instance_id in self._terminated:
            return Instance(id=instance_id, state=InstanceState.TERMINATED, message="terminated")
        return self._instance(instance_id, options)

    def terminate(self, instance_id: str, options: Any) -> None:
        self._terminated.add(instance_id)

    @staticmethod
    def _instance(instance_id: str, options: LoopbackOptions) -> Instance:
        return Instance(
            id=instance_id,
            state=InstanceState.RUNNING,
            host=options.host,
            port=options.port,
            user=options.user,
            hourly_price=0.0,
        )


def _inherited() -> dict[str, str]:
    keep = ("PATH", "PYTHONPATH", "SYSTEMROOT", "HOME", "USERPROFILE", "TEMP", "TMP")
    return {name: os.environ[name] for name in keep if name in os.environ}


def _sha256(file: Path) -> str:
    return hashlib.sha256(file.read_bytes()).hexdigest()
