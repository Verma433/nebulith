import re
import shlex
import time
from dataclasses import dataclass, field
from pathlib import Path

from nebulith.agent.launchers.batch import (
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
from nebulith.common.runs import SCHEDULER_ENV, RunDirectory
from nebulith.spec import TrainingJob
from nebulith.spec.resources import PbsScheduler

NODE_SCRIPT = "job.node.sh"
SCHEDULER_OUTPUT = "pbs.out"
FINISHED_STATES = {"F", "C"}
GONE = ("unknown job id", "job has finished")
_ATTRIBUTE = re.compile(r"^\s*([A-Za-z_.]+)\s*=\s*(.*)$")


def node_script_path(directory: RunDirectory) -> Path:
    return directory.root / NODE_SCRIPT


@dataclass
class PbsJob:
    """A PBS Professional, OpenPBS or Torque job, polled and cancelled like a runner process."""

    job_id: str
    directory: RunDirectory
    commands: Commands
    flavor: str = "pbspro"
    _checked: float = field(default=0.0, init=False)
    _exit: int | None = field(default=None, init=False)

    @property
    def pid(self) -> int:
        digits = re.match(r"\d+", self.job_id)
        return int(digits[0]) if digits else 0

    def poll(self) -> int | None:
        if self._exit is not None:
            return self._exit
        now = time.monotonic()
        if now - self._checked < POLL_CACHE_SECONDS:
            return None
        self._checked = now
        history = ["-x"] if self.flavor == "pbspro" else []
        status = self.commands(["qstat", *history, "-f", self.job_id])
        if status.returncode != 0:
            if any(text in status.stderr.lower() for text in GONE):
                self._exit = UNKNOWN_EXIT_CODE
            return self._exit
        attributes = _attributes(status.stdout)
        if attributes.get("job_state") not in FINISHED_STATES:
            return None
        try:
            self._exit = int(attributes.get("exit_status", ""))
        except ValueError:
            self._exit = UNKNOWN_EXIT_CODE
        return self._exit

    def terminate(self) -> None:
        self.directory.cancel_request.touch()
        self.commands(["qdel", self.job_id])

    def kill(self) -> None:
        self.commands(["qdel", "-W", "force", self.job_id])


class PbsLauncher:
    def __init__(self, *, runner: str = RUNNER_MODULE, commands: Commands = run_command) -> None:
        self._runner = runner
        self._commands = commands

    def start(
        self, job: TrainingJob, directory: RunDirectory, *, resume_from: str | None = None
    ) -> PbsJob:
        scheduler = _scheduler(job)
        python = interpreter(job)
        script = pbs_script(
            job, directory, python=python, runner=self._runner, resume_from=resume_from
        )
        directory.batch_script.write_bytes(script.encode())
        if job.resources.nodes > 1:
            node = node_script(job, directory, python=python, runner=self._runner)
            node_script_path(directory).write_bytes(node.encode())
        directory.cancel_request.unlink(missing_ok=True)
        submitted = self._commands(["qsub", str(directory.batch_script)])
        job_id = (
            submitted.stdout.strip().splitlines()[-1].strip() if submitted.stdout.strip() else ""
        )
        if submitted.returncode != 0 or not job_id:
            detail = submitted.stderr.strip() or submitted.stdout.strip()
            raise LaunchError(f"qsub refused the job: {detail}")
        record_job(directory, "pbs", job_id=job_id, flavor=scheduler.flavor)
        return PbsJob(job_id, directory, self._commands, scheduler.flavor)

    def adopt(self, record: dict[str, object], directory: RunDirectory) -> PbsJob | None:
        job_id = record.get("job_id")
        if not isinstance(job_id, str) or not job_id:
            return None
        return PbsJob(job_id, directory, self._commands, str(record.get("flavor", "pbspro")))


def pbs_script(
    job: TrainingJob,
    directory: RunDirectory,
    *,
    python: str,
    runner: str = RUNNER_MODULE,
    resume_from: str | None = None,
) -> str:
    """The qsub script for a run (ADR-0021); every value from the spec is shell-quoted."""
    scheduler = _scheduler(job)
    no_spaces(directory, "PBS")
    environment = runner_environment(job, {}) | {SCHEDULER_ENV: "pbs"}
    root = shlex.quote(str(directory.root))
    lines = ["#!/bin/bash", *(f"#PBS {directive}" for directive in _directives(job, directory))]
    log = shlex.quote(str(directory.log_file))
    lines += ["set -uo pipefail", f"cd {root}", f"exec >>{log} 2>&1"]
    lines += [f"module load {shlex.quote(module)}" for module in scheduler.modules]
    lines += [f"export {name}={shlex.quote(value)}" for name, value in environment.items()]
    lines += [
        'MASTER_ADDR="$(head -n 1 "$PBS_NODEFILE")"',
        'NNODES="$(sort -u "$PBS_NODEFILE" | wc -l)"',
        "export MASTER_ADDR NNODES",
        resume_lines(resume_from, "false"),
        f"trap 'touch {shlex.quote(str(directory.preempt_request))}; "
        'kill -TERM "$child" 2>/dev/null\' TERM',
    ]
    if job.resources.nodes > 1:
        unique = "-u " if scheduler.flavor == "torque" else ""
        node = shlex.quote(str(node_script_path(directory)))
        lines.append(
            f'pbsdsh {unique}-- /bin/bash {node} "$MASTER_ADDR" "$NNODES" "$PBS_JOBID" '
            '${RESUME[@]+"${RESUME[@]}"} &'
        )
    else:
        tokens: list[Token] = [python, "-m", runner, "--run-dir", str(directory.root)]
        command = container_command(job, directory, tokens, environment)
        lines.append(f'{join(command)} ${{RESUME[@]+"${{RESUME[@]}}"}} &')
    lines += [
        "child=$!",
        "while true; do",
        '  wait "$child"',
        "  status=$?",
        '  kill -0 "$child" 2>/dev/null || break',
        "done",
        'exit "$status"',
        "",
    ]
    return "\n".join(lines)


def node_script(
    job: TrainingJob, directory: RunDirectory, *, python: str, runner: str = RUNNER_MODULE
) -> str:
    """What pbsdsh starts on every node of a multi-node run: one torchrun each."""
    scheduler = _scheduler(job)
    environment = runner_environment(job, {}) | {SCHEDULER_ENV: "pbs"}
    tokens: list[Token] = [
        python,
        "-m",
        "torch.distributed.run",
        Expand("--nnodes=$NNODES"),
        f"--nproc-per-node={max(job.resources.gpus_per_node, 1)}",
        "--rdzv-backend=c10d",
        Expand(f"--rdzv-endpoint=$MASTER_ADDR:{RENDEZVOUS_PORT}"),
        Expand("--rdzv-id=$JOB_ID"),
        "-m",
        runner,
        "--run-dir",
        str(directory.root),
    ]
    command = container_command(job, directory, tokens, environment)
    log = shlex.quote(str(directory.log_file))
    root = shlex.quote(str(directory.root))
    lines = ["#!/bin/bash", "set -uo pipefail", f"cd {root}", f"exec >>{log} 2>&1"]
    lines += [f"module load {shlex.quote(module)}" for module in scheduler.modules]
    lines += [f"export {name}={shlex.quote(value)}" for name, value in environment.items()]
    lines += [
        'MASTER_ADDR="$1" NNODES="$2" JOB_ID="$3"',
        "export MASTER_ADDR NNODES JOB_ID",
        "shift 3",
        f'exec {join(command)} "$@"',
        "",
    ]
    return "\n".join(lines)


def _scheduler(job: TrainingJob) -> PbsScheduler:
    scheduler = job.resources.scheduler
    if not isinstance(scheduler, PbsScheduler):
        raise LaunchError("the spec has no PBS scheduler")
    return scheduler


def _directives(job: TrainingJob, directory: RunDirectory) -> list[str]:
    resources = job.resources
    scheduler = _scheduler(job)
    gpus = resources.gpus_per_node
    if scheduler.flavor == "torque":
        chunk = f"nodes={resources.nodes}" + (f":gpus={gpus}" if gpus else "")
    else:
        chunk = f"select={resources.nodes}:mpiprocs=1" + (f":ngpus={gpus}" if gpus else "")
    directives = [
        f"-N {job_name(job.metadata.name)[:236]}",
        f"-o {directory.root / SCHEDULER_OUTPUT}",
        "-j oe",
        f"-l {chunk}",
    ]
    if resources.nodes > 1 and scheduler.flavor == "pbspro":
        directives.append("-l place=scatter")
    if scheduler.time_limit:
        directives.append(f"-l walltime={scheduler.time_limit}")
    if scheduler.queue:
        directives.append(f"-q {scheduler.queue}")
    if scheduler.account:
        directives.append(f"-A {scheduler.account}")
    directives.append("-r n")
    directives += scheduler.extra_directives
    return directives


def _attributes(text: str) -> dict[str, str]:
    found: dict[str, str] = {}
    for line in text.splitlines():
        match = _ATTRIBUTE.match(line)
        if match:
            found[match[1].lower()] = match[2].strip()
    return found
