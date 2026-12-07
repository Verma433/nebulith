import subprocess
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import cast

import pytest

from nebulith.agent.launchers import batch_script
from nebulith.common.runs import RunDirectory
from nebulith.spec import TrainingJob, with_changes

FAKE_SRUN = """#!/bin/sh
while [ "${1#--}" != "$1" ]; do shift; done
exec "$@"
"""
FAKE_SCONTROL = """#!/bin/sh
echo "scontrol $*" >> "$BASE/calls.log"
[ "$1" = show ] && echo node1
exit 0
"""
FAKE_RUNNER = """#!/bin/bash
echo "runner $*" >> "$BASE/calls.log"
case "$MODE" in
  ok) exit 0 ;;
  fail) exit 1 ;;
  restart) touch "$RUN/restart.request"; exit 75 ;;
  wait)
    for i in $(seq 200); do
      if [ -f "$RUN/preempt.request" ]; then touch "$RUN/restart.request"; exit 75; fi
      sleep 0.05
    done
    exit 1 ;;
esac
"""

Shell = tuple[Callable[[str], list[str]], str]


def _install(shell: Callable[[str], list[str]], base: str, job: TrainingJob) -> str:
    run = PurePosixPath(base) / "run"
    script = batch_script(
        job, RunDirectory(cast("Path", run)), python=f"{base}/bin/fake-runner", runner="runner"
    )
    files = {
        "bin/srun": FAKE_SRUN,
        "bin/scontrol": FAKE_SCONTROL,
        "bin/fake-runner": FAKE_RUNNER,
        "run/job.sbatch": script,
    }
    setup = [f'mkdir -p "{base}/bin" "{run}/logs"']
    for name, content in files.items():
        setup.append(f"cat > \"{base}/{name}\" <<'NEBULITH_EOF'\n{content}NEBULITH_EOF")
    setup.append(f'chmod +x "{base}"/bin/*')
    subprocess.run(shell("\n".join(setup) + "\n"), check=True)  # noqa: S603
    return str(run)


def _execute(bash: Shell, job: TrainingJob, mode: str, *, signal: bool = False, restarts: int = 0):
    shell, base = bash
    run = _install(shell, base, job)
    environment = (
        f'export BASE="{base}" RUN="{run}" MODE={mode} PATH="{base}/bin:$PATH" '
        f"SLURM_JOB_ID=42 SLURM_JOB_NODELIST=node1 SLURM_NNODES=1 SLURM_RESTART_COUNT={restarts}"
    )
    if signal:
        command = (
            f'{environment}; bash "{run}/job.sbatch" & job=$!; sleep 1; kill -USR1 $job; '
            'wait $job; echo "exit=$?"'
        )
    else:
        command = f'{environment}; bash "{run}/job.sbatch"; echo "exit=$?"'
    completed = subprocess.run(shell(command), capture_output=True, check=False)  # noqa: S603
    calls = subprocess.run(  # noqa: S603
        shell(f'cat "{base}/calls.log"'), capture_output=True, check=False
    )
    return completed.stdout.decode().strip().splitlines()[-1], calls.stdout.decode().splitlines()


@pytest.fixture
def resumable(job: TrainingJob) -> TrainingJob:
    return with_changes(
        job,
        {"resources.scheduler": {"partition": "gpu"}, "checkpointing.auto_resume": True},
    )


def test_a_finished_runner_ends_the_job(bash: Shell, resumable: TrainingJob) -> None:
    status, calls = _execute(bash, resumable, "ok")

    assert status == "exit=0"
    assert "scontrol show hostnames node1" in calls
    assert not any("requeue" in call for call in calls)
    assert any(call.startswith("runner -m runner --run-dir") for call in calls)
    assert not any("--resume-from" in call for call in calls)


def test_a_failed_runner_fails_the_job(bash: Shell, resumable: TrainingJob) -> None:
    status, calls = _execute(bash, resumable, "fail")

    assert status == "exit=1"
    assert not any("requeue" in call for call in calls)


def test_a_restart_request_requeues_the_job(bash: Shell, resumable: TrainingJob) -> None:
    status, calls = _execute(bash, resumable, "restart")

    assert status == "exit=0"
    assert "scontrol requeue 42" in calls


def test_the_time_limit_warning_preempts_the_runner(bash: Shell, resumable: TrainingJob) -> None:
    status, calls = _execute(bash, resumable, "wait", signal=True)

    assert status == "exit=0"
    assert "scontrol requeue 42" in calls


def test_a_requeued_job_resumes_from_the_latest_checkpoint(
    bash: Shell, resumable: TrainingJob
) -> None:
    _status, calls = _execute(bash, resumable, "ok", restarts=1)

    assert any(call.endswith("--resume-from latest") for call in calls)
