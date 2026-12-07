import shlex
import time
from collections.abc import Mapping
from dataclasses import dataclass, field

from nebulith.agent.launchers.batch import (
    CANCELLED_EXIT_CODE,
    POLL_CACHE_SECONDS,
    RENDEZVOUS_PORT,
    UNKNOWN_EXIT_CODE,
    Commands,
    Expand,
    Token,
    job_name,
    join,
    no_spaces,
    record_job,
    resume_lines,
    run_command,
)
from nebulith.agent.launchers.container import container_command
from nebulith.agent.launchers.local import (
    RUNNER_MODULE,
    LaunchError,
    interpreter,
    runner_environment,
)
from nebulith.common.runs import RunDirectory
from nebulith.spec import TrainingJob
from nebulith.spec.resources import SlurmScheduler

PREEMPT_WARNING_SECONDS = 120

__all__ = [
    "CANCELLED_EXIT_CODE",
    "POLL_CACHE_SECONDS",
    "UNKNOWN_EXIT_CODE",
    "Commands",
    "SlurmJob",
    "SlurmLauncher",
    "batch_script",
    "run_command",
]


@dataclass
class SlurmJob:
    """A submitted batch job, polled and cancelled like a local runner process."""

    job_id: int
    directory: RunDirectory
    commands: Commands
    _checked: float = field(default=0.0, init=False)
    _exit: int | None = field(default=None, init=False)

    @property
    def pid(self) -> int:
        return self.job_id

    def poll(self) -> int | None:
        if self._exit is not None:
            return self._exit
        now = time.monotonic()
        if now - self._checked < POLL_CACHE_SECONDS:
            return None
        self._checked = now
        queued = self.commands(["squeue", "--noheader", "--jobs", str(self.job_id), "--format=%T"])
        if queued.returncode == 0 and queued.stdout.strip():
            return None
        if queued.returncode != 0 and "invalid job id" not in queued.stderr.lower():
            return None
        accounted = self.commands(
            [
                "sacct",
                "--noheader",
                "--allocations",
                "--parsable2",
                "--jobs",
                str(self.job_id),
                "--format=State,ExitCode",
            ]
        )
        if accounted.returncode != 0:
            return None
        self._exit = _exit_code(accounted.stdout)
        return self._exit

    def terminate(self) -> None:
        self.directory.cancel_request.touch()
        self.commands(["scancel", str(self.job_id)])

    def kill(self) -> None:
        self.commands(["scancel", "--signal=KILL", "--full", str(self.job_id)])


class SlurmLauncher:
    def __init__(self, *, runner: str = RUNNER_MODULE, commands: Commands = run_command) -> None:
        self._runner = runner
        self._commands = commands

    def start(
        self, job: TrainingJob, directory: RunDirectory, *, resume_from: str | None = None
    ) -> SlurmJob:
        script = batch_script(
            job, directory, python=interpreter(job), runner=self._runner, resume_from=resume_from
        )
        directory.batch_script.write_bytes(script.encode())
        directory.cancel_request.unlink(missing_ok=True)
        submitted = self._commands(["sbatch", "--parsable", str(directory.batch_script)])
        if submitted.returncode != 0:
            detail = submitted.stderr.strip() or submitted.stdout.strip()
            raise LaunchError(f"sbatch refused the job: {detail}")
        try:
            job_id = int(submitted.stdout.strip().split(";")[0])
        except ValueError as exc:
            raise LaunchError(f"sbatch printed no job ID: {submitted.stdout.strip()}") from exc
        record_job(directory, "slurm", job_id=job_id)
        return SlurmJob(job_id, directory, self._commands)

    def adopt(self, record: dict[str, object], directory: RunDirectory) -> SlurmJob | None:
        try:
            return SlurmJob(int(str(record["job_id"])), directory, self._commands)
        except (ValueError, KeyError):
            return None


def batch_script(
    job: TrainingJob,
    directory: RunDirectory,
    *,
    python: str,
    runner: str = RUNNER_MODULE,
    resume_from: str | None = None,
) -> str:
    """The sbatch script for a run (ADR-0015); every value from the spec is shell-quoted."""
    resources = job.resources
    scheduler = resources.scheduler
    if not isinstance(scheduler, SlurmScheduler):
        raise LaunchError("the spec has no Slurm scheduler")
    environment = runner_environment(job, {})
    command = container_command(
        job, directory, _runner_tokens(job, directory, python, runner), environment
    )
    root = shlex.quote(str(directory.root))
    lines = ["#!/bin/bash", *(f"#SBATCH {directive}" for directive in _directives(job, directory))]
    lines += ["set -uo pipefail", f"cd {root}"]
    lines += [f"module load {shlex.quote(module)}" for module in scheduler.modules]
    lines += [f"export {name}={shlex.quote(value)}" for name, value in environment.items()]
    lines += [
        'MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"',
        "export MASTER_ADDR",
        resume_lines(resume_from, '[ "${SLURM_RESTART_COUNT:-0}" -gt 0 ]'),
        f"trap 'touch {shlex.quote(str(directory.preempt_request))}' USR1",
        f'srun --kill-on-bad-exit=1 {join(command)} ${{RESUME[@]+"${{RESUME[@]}}"}} &',
        "child=$!",
        "while true; do",
        '  wait "$child"',
        "  status=$?",
        '  kill -0 "$child" 2>/dev/null || break',
        "done",
        f"if [ -f {shlex.quote(str(directory.restart_marker))} ]; then",
        '  scontrol requeue "$SLURM_JOB_ID" && exit 0',
        "fi",
        'exit "$status"',
        "",
    ]
    return "\n".join(lines)


def _directives(job: TrainingJob, directory: RunDirectory) -> list[str]:
    resources = job.resources
    scheduler = resources.scheduler
    assert isinstance(scheduler, SlurmScheduler)  # noqa: S101
    no_spaces(directory, "Slurm")
    directives = [
        f"--job-name={job_name(job.metadata.name)}",
        f"--output={directory.log_file}",
        "--open-mode=append",
        f"--nodes={resources.nodes}",
        "--ntasks-per-node=1",
    ]
    if resources.gpus_per_node > 0:
        directives.append(f"--gpus-per-node={resources.gpus_per_node}")
    optional: Mapping[str, str | None] = {
        "partition": scheduler.partition,
        "account": scheduler.account,
        "qos": scheduler.qos,
        "time": scheduler.time_limit,
    }
    directives += [f"--{key}={value}" for key, value in optional.items() if value]
    directives.append(f"--signal=B:USR1@{PREEMPT_WARNING_SECONDS}")
    directives.append("--requeue" if job.checkpointing.auto_resume else "--no-requeue")
    directives += scheduler.extra_directives
    return directives


def _runner_tokens(
    job: TrainingJob, directory: RunDirectory, python: str, runner: str
) -> list[Token]:
    resources = job.resources
    arguments: list[Token] = ["-m", runner, "--run-dir", str(directory.root)]
    if resources.world_size == 1:
        return [python, *arguments]
    return [
        python,
        "-m",
        "torch.distributed.run",
        Expand("--nnodes=$SLURM_NNODES"),
        f"--nproc-per-node={max(resources.gpus_per_node, 1)}",
        "--rdzv-backend=c10d",
        Expand(f"--rdzv-endpoint=$MASTER_ADDR:{RENDEZVOUS_PORT}"),
        Expand("--rdzv-id=$SLURM_JOB_ID"),
        *arguments,
    ]


def _exit_code(accounting: str) -> int:
    line = next((line for line in accounting.splitlines() if line.strip()), "")
    if not line:
        return UNKNOWN_EXIT_CODE
    state, _, exit_code = line.partition("|")
    state = state.split()[0] if state.split() else ""
    try:
        code = int(exit_code.split(":")[0])
    except ValueError:
        code = UNKNOWN_EXIT_CODE
    if state == "COMPLETED":
        return code
    if state.startswith("CANCELLED"):
        return CANCELLED_EXIT_CODE
    return code or 1
