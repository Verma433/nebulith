from pathlib import Path
from typing import Protocol

from nebulith.agent.launchers.batch import Commands, read_job, run_command
from nebulith.agent.launchers.container import container_command, mounts
from nebulith.agent.launchers.kubernetes import KubernetesJob, KubernetesLauncher, manifest
from nebulith.agent.launchers.local import (
    RUNNER_MODULE,
    LaunchError,
    LocalLauncher,
    LocalRun,
    interpreter,
    launch_command,
    record_exit,
    record_process,
    runner_environment,
)
from nebulith.agent.launchers.pbs import PbsJob, PbsLauncher, pbs_script
from nebulith.agent.launchers.plugin import PluginJob, PluginLauncher
from nebulith.agent.launchers.slurm import SlurmJob, SlurmLauncher, batch_script
from nebulith.common.runs import RunDirectory
from nebulith.spec import TrainingJob
from nebulith.spec.resources import (
    KubernetesScheduler,
    PbsScheduler,
    PluginScheduler,
    SlurmScheduler,
)


class RunProcess(Protocol):
    @property
    def pid(self) -> int: ...

    def poll(self) -> int | None: ...

    def terminate(self) -> None: ...

    def kill(self) -> None: ...


class Launcher:
    """Starts a run locally, or through the scheduler its spec names (ADR-0015, ADR-0021)."""

    def __init__(
        self,
        runs_root: Path | None = None,
        *,
        runner: str = RUNNER_MODULE,
        slurm_commands: Commands = run_command,
        pbs_commands: Commands = run_command,
        kubectl_commands: Commands = run_command,
    ) -> None:
        self.local = LocalLauncher(runs_root, runner=runner)
        self.slurm = SlurmLauncher(runner=runner, commands=slurm_commands)
        self.pbs = PbsLauncher(runner=runner, commands=pbs_commands)
        self.kubernetes = KubernetesLauncher(runner=runner, commands=kubectl_commands)
        self.plugin = PluginLauncher(runner=runner)

    @property
    def runs_root(self) -> Path:
        return self.local.runs_root

    def prepare(self, job: TrainingJob, run_id: str | None = None) -> RunDirectory:
        return self.local.prepare(job, run_id)

    def start(
        self, job: TrainingJob, directory: RunDirectory, *, resume_from: str | None = None
    ) -> RunProcess:
        match job.resources.scheduler:
            case None:
                return self.local.start(job, directory, resume_from=resume_from).process
            case SlurmScheduler():
                return self.slurm.start(job, directory, resume_from=resume_from)
            case PbsScheduler():
                return self.pbs.start(job, directory, resume_from=resume_from)
            case KubernetesScheduler():
                return self.kubernetes.start(job, directory, resume_from=resume_from)
            case PluginScheduler():
                return self.plugin.start(job, directory, resume_from=resume_from)

    def adopt(self, directory: RunDirectory) -> RunProcess | None:
        record = read_job(directory)
        if record is None:
            return None
        match record["scheduler"]:
            case "slurm":
                return self.slurm.adopt(record, directory)
            case "pbs":
                return self.pbs.adopt(record, directory)
            case "kubernetes":
                return self.kubernetes.adopt(record, directory)
            case "plugin":
                return self.plugin.adopt(record, directory)
            case _:
                return None


__all__ = [
    "RUNNER_MODULE",
    "Commands",
    "KubernetesJob",
    "KubernetesLauncher",
    "LaunchError",
    "Launcher",
    "LocalLauncher",
    "LocalRun",
    "PbsJob",
    "PbsLauncher",
    "PluginJob",
    "PluginLauncher",
    "RunProcess",
    "SlurmJob",
    "SlurmLauncher",
    "batch_script",
    "container_command",
    "interpreter",
    "launch_command",
    "manifest",
    "mounts",
    "pbs_script",
    "record_exit",
    "record_process",
    "run_command",
    "runner_environment",
]
