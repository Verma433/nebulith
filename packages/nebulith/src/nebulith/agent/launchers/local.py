import json
import os
import subprocess
import sys
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import psutil

from nebulith.agent.launchers.container import container_command
from nebulith.common.ids import new_id
from nebulith.common.runs import RunDirectory, default_runs_root
from nebulith.events import Event, EventTail, EventType, EventWriter, read_events
from nebulith.hardware import probe
from nebulith.spec import TrainingJob, dumps_spec
from nebulith.spec.resources import ContainerEnvironment, ExistingEnvironment, ManagedEnvironment

RUNNER_MODULE = "nebulith.engine.runner"
_HANDED_OVER = frozenset({EventType.RUN_PAUSED, EventType.RUN_RESTARTING})
CANCEL_GRACE_SECONDS = 30.0


class LaunchError(RuntimeError):
    pass


@dataclass
class LocalRun:
    directory: RunDirectory
    process: subprocess.Popen[bytes]
    cancelled: bool = field(default=False, init=False)

    @property
    def exit_code(self) -> int | None:
        return self.process.poll()

    def cancel(self, grace_seconds: float = CANCEL_GRACE_SECONDS) -> None:
        self.cancelled = True
        if self.process.poll() is not None:
            return
        self.process.terminate()
        try:
            self.process.wait(timeout=grace_seconds)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()

    def follow(self, interval: float = 0.5) -> Iterator[Event]:
        tail = EventTail(self.directory.events)
        settled = False
        while True:
            exited = self.process.poll() is not None
            for event in tail.poll():
                settled = event.terminal or event.type in _HANDED_OVER
                yield event
            if exited:
                if not settled:
                    yield self._record_exit()
                return
            time.sleep(interval)

    def _record_exit(self) -> Event:
        recorded = record_exit(
            self.directory, cancelled=self.cancelled, returncode=self.process.returncode
        )
        return recorded or read_events(self.directory.events)[-1]


class LocalLauncher:
    def __init__(self, runs_root: Path | None = None, *, runner: str = RUNNER_MODULE) -> None:
        self._runs_root = runs_root or default_runs_root()
        self._runner = runner

    @property
    def runs_root(self) -> Path:
        return self._runs_root

    def submit(self, job: TrainingJob) -> LocalRun:
        directory = self.prepare(job)
        return self.start(job, directory)

    def prepare(self, job: TrainingJob, run_id: str | None = None) -> RunDirectory:
        directory = RunDirectory(self._runs_root / (run_id or new_id()))
        if directory.root.exists():
            raise LaunchError(f"run {directory.run_id} already exists")
        directory.create()
        directory.spec.write_text(dumps_spec(job), encoding="utf-8")
        snapshot = probe([self._runs_root])
        directory.hardware.write_text(snapshot.model_dump_json(indent=2), encoding="utf-8")
        return directory

    def start(
        self, job: TrainingJob, directory: RunDirectory, *, resume_from: str | None = None
    ) -> LocalRun:
        environment = runner_environment(job, os.environ)
        command = launch_command(
            job, directory, python=interpreter(job), runner=self._runner, resume_from=resume_from
        )
        with directory.log_file.open("ab") as log:
            process = subprocess.Popen(  # noqa: S603
                container_command(job, directory, command, environment),
                stdout=log,
                stderr=subprocess.STDOUT,
                env=environment,
                cwd=directory.root,
            )
        record_process(directory, process.pid)
        return LocalRun(directory, process)


def record_process(directory: RunDirectory, pid: int) -> None:
    try:
        started = psutil.Process(pid).create_time()
    except psutil.Error:
        return
    directory.process.write_text(json.dumps({"pid": pid, "create_time": started}), "utf-8")


def record_exit(
    directory: RunDirectory, *, cancelled: bool, returncode: int | None
) -> Event | None:
    if any(event.terminal for event in read_events(directory.events)):
        return None
    event_type = EventType.RUN_CANCELLED if cancelled else EventType.RUN_FAILED
    message = (
        "runner stopped while no agent was watching it"
        if returncode is None
        else f"runner exited with code {returncode}"
    )
    with EventWriter(directory.events) as writer:
        return writer.write(event_type, {"error": "ProcessExited", "message": message})


def interpreter(job: TrainingJob) -> str:
    match job.resources.environment:
        case ManagedEnvironment():
            return sys.executable
        case ExistingEnvironment(python=python):
            return python
        case ContainerEnvironment(python=python):
            if sys.platform != "linux":
                raise LaunchError("container environments need a Linux compute target")
            return python


def launch_command(
    job: TrainingJob,
    directory: RunDirectory,
    *,
    python: str,
    runner: str = RUNNER_MODULE,
    resume_from: str | None = None,
) -> list[str]:
    arguments = ["-m", runner, "--run-dir", str(directory.root)]
    if resume_from is not None:
        arguments += ["--resume-from", resume_from]
    gpus = job.resources.gpus_per_node
    if gpus > 1:
        return [
            python,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={gpus}",
            *arguments,
        ]
    return [python, *arguments]


def runner_environment(job: TrainingJob, base: Mapping[str, str]) -> dict[str, str]:
    environment = dict(base) | {
        "PYTHONUTF8": "1",
        "PYTHONUNBUFFERED": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
        "TRL_EXPERIMENTAL_SILENCE": "1",
    }
    if job.resources.gpus_per_node == 0:
        environment["CUDA_VISIBLE_DEVICES"] = "-1"
    return environment
