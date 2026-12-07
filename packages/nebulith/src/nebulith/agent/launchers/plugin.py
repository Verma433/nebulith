import time
import zlib
from dataclasses import dataclass, field
from typing import Any

from nebulith.agent.launchers.batch import POLL_CACHE_SECONDS, record_job
from nebulith.agent.launchers.container import container_command
from nebulith.agent.launchers.local import (
    RUNNER_MODULE,
    LaunchError,
    interpreter,
    launch_command,
    runner_environment,
)
from nebulith.common.runs import SCHEDULER_ENV, RunDirectory
from nebulith.plugins import Group, PluginError, Scheduler, SchedulerContext, load
from nebulith.spec import TrainingJob
from nebulith.spec.resources import PluginScheduler

SCHEDULER = "plugin"


@dataclass
class PluginJob:
    """A job a scheduler plugin submitted, polled and cancelled like a local runner process."""

    job_id: str
    directory: RunDirectory
    scheduler: Scheduler
    options: Any
    _checked: float = field(default=0.0, init=False)
    _exit: int | None = field(default=None, init=False)

    @property
    def pid(self) -> int:
        return int(self.job_id) if self.job_id.isdigit() else zlib.crc32(self.job_id.encode())

    def poll(self) -> int | None:
        if self._exit is not None:
            return self._exit
        now = time.monotonic()
        if now - self._checked < POLL_CACHE_SECONDS:
            return None
        self._checked = now
        self._exit = self.scheduler.poll(self.job_id, self.options)
        return self._exit

    def terminate(self) -> None:
        self.directory.cancel_request.touch()
        self.scheduler.cancel(self.job_id, self.options)

    def kill(self) -> None:
        self.terminate()


class PluginLauncher:
    def __init__(self, *, runner: str = RUNNER_MODULE) -> None:
        self._runner = runner

    def start(
        self, job: TrainingJob, directory: RunDirectory, *, resume_from: str | None = None
    ) -> PluginJob:
        reference = job.resources.scheduler
        if not isinstance(reference, PluginScheduler):
            raise LaunchError("the spec has no scheduler plugin")
        scheduler, options = _scheduler(reference.plugin, reference.options)
        environment = runner_environment(job, {}) | {SCHEDULER_ENV: f"plugin:{reference.plugin}"}
        tokens = launch_command(
            job, directory, python=interpreter(job), runner=self._runner, resume_from=resume_from
        )
        command = container_command(job, directory, list(tokens), environment)
        directory.cancel_request.unlink(missing_ok=True)
        try:
            job_id = scheduler.submit(
                SchedulerContext(
                    job=job,
                    options=options,
                    run_directory=directory.root,
                    command=[str(token) for token in command],
                    environment=environment,
                    log_file=directory.log_file,
                )
            )
        except Exception as exc:
            raise LaunchError(
                f"scheduler plugin {reference.plugin} refused the job: {exc}"
            ) from exc
        record_job(
            directory, SCHEDULER, plugin=reference.plugin, options=reference.options, job_id=job_id
        )
        return PluginJob(str(job_id), directory, scheduler, options)

    def adopt(self, record: dict[str, Any], directory: RunDirectory) -> PluginJob | None:
        try:
            scheduler, options = _scheduler(str(record["plugin"]), dict(record.get("options", {})))
            return PluginJob(str(record["job_id"]), directory, scheduler, options)
        except (KeyError, LaunchError, ValueError):
            return None


def _scheduler(name: str, raw: dict[str, Any]) -> tuple[Scheduler, Any]:
    try:
        plugin = load(Group.SCHEDULERS, name)
    except PluginError as exc:
        raise LaunchError(str(exc)) from exc
    if not isinstance(plugin, Scheduler):
        raise LaunchError(f"{name} is not a scheduler plugin")
    return plugin, plugin.parse_options(raw)
