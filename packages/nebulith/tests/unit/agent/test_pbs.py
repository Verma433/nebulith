import json
import subprocess
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any, cast

import pytest
from pydantic import ValidationError

from nebulith.agent.launchers import Launcher, LaunchError, PbsJob, PbsLauncher, pbs_script
from nebulith.agent.launchers.batch import POLL_CACHE_SECONDS, UNKNOWN_EXIT_CODE
from nebulith.agent.launchers.pbs import node_script
from nebulith.common.runs import RunDirectory
from nebulith.spec import TrainingJob, with_changes

RUN = PurePosixPath("/scratch/runs/run-1")
SCHEDULER = {"type": "pbs", "queue": "gpu", "account": "lab", "time_limit": "12:00:00"}
FINISHED = "Job Id: 1234.head\n    job_state = F\n    Exit_status = {code}\n"


class FakePbs:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.status = "Job Id: 1234.head\n    job_state = Q\n"
        self.status_error = ""

    def __call__(self, argv: list[str]) -> subprocess.CompletedProcess[str]:
        self.calls.append(argv)
        match argv[0]:
            case "qsub":
                return subprocess.CompletedProcess(argv, 0, "1234.head\n", "")
            case "qstat" if self.status_error:
                return subprocess.CompletedProcess(argv, 35, "", self.status_error)
            case "qstat":
                return subprocess.CompletedProcess(argv, 0, self.status, "")
            case _:
                return subprocess.CompletedProcess(argv, 0, "", "")

    def ran(self, command: str) -> list[list[str]]:
        return [call for call in self.calls if call[0] == command]


def posix_directory(path: PurePosixPath = RUN) -> RunDirectory:
    return RunDirectory(cast("Path", path))


def scheduled(
    job: TrainingJob, scheduler: dict[str, Any] | None = None, /, **changes: Any
) -> TrainingJob:
    return with_changes(job, {"resources.scheduler": SCHEDULER | (scheduler or {}), **changes})


def test_a_single_node_script_runs_the_runner_in_the_background(job: TrainingJob) -> None:
    script = pbs_script(scheduled(job), posix_directory(), python="/env/bin/python")
    lines = script.splitlines()

    for directive in [
        "#PBS -N nebulith-test-run",
        f"#PBS -o {RUN}/pbs.out",
        "#PBS -j oe",
        "#PBS -l select=1:mpiprocs=1:ngpus=1",
        "#PBS -l walltime=12:00:00",
        "#PBS -q gpu",
        "#PBS -A lab",
        "#PBS -r n",
    ]:
        assert directive in lines
    assert f"exec >>{RUN}/logs/runner.log 2>&1" in lines
    assert "export NEBULITH_SCHEDULER=pbs" in lines
    assert any(line.startswith("/env/bin/python -m nebulith.engine.runner") for line in lines)
    assert "pbsdsh" not in script
    assert f"trap 'touch {RUN}/preempt.request; kill -TERM \"$child\" 2>/dev/null' TERM" in lines


def test_torque_uses_nodes_and_gpus(job: TrainingJob) -> None:
    torque = scheduled(job, {"flavor": "torque"}, **{"resources.gpus_per_node": 4})
    script = pbs_script(torque, posix_directory(), python="python")

    assert "#PBS -l nodes=1:gpus=4" in script.splitlines()
    assert "select=" not in script


def test_cpu_jobs_request_no_gpus(job: TrainingJob) -> None:
    script = pbs_script(
        scheduled(job, **{"resources.gpus_per_node": 0}), posix_directory(), python="p"
    )
    assert "#PBS -l select=1:mpiprocs=1" in script.splitlines()


def test_multi_node_runs_start_torchrun_on_every_node(job: TrainingJob) -> None:
    multi = scheduled(job, **{"resources.nodes": 2, "resources.gpus_per_node": 4})
    script = pbs_script(multi, posix_directory(), python="python")
    node = node_script(multi, posix_directory(), python="python")

    assert "#PBS -l select=2:mpiprocs=1:ngpus=4" in script.splitlines()
    assert "#PBS -l place=scatter" in script.splitlines()
    assert f'pbsdsh -- /bin/bash {RUN}/job.node.sh "$MASTER_ADDR" "$NNODES" "$PBS_JOBID"' in script
    assert '"--nnodes=$NNODES" --nproc-per-node=4 --rdzv-backend=c10d' in node
    assert '"--rdzv-endpoint=$MASTER_ADDR:29500" "--rdzv-id=$JOB_ID"' in node
    assert node.splitlines()[-1].endswith('--run-dir /scratch/runs/run-1 "$@"')


def test_an_explicit_checkpoint_is_resumed(job: TrainingJob) -> None:
    script = pbs_script(scheduled(job), posix_directory(), python="p", resume_from="/ckpt/c-10")
    assert "RESUME=(--resume-from /ckpt/c-10)" in script


def test_modules_and_extra_directives_are_rendered(job: TrainingJob) -> None:
    configured = scheduled(
        job, {"modules": ["cuda/12.4"], "extra_directives": ["-l place=excl", "-V"]}
    )
    script = pbs_script(configured, posix_directory(), python="python")

    assert "module load cuda/12.4" in script
    assert "#PBS -l place=excl\n#PBS -V" in script


@pytest.mark.parametrize(
    "scheduler",
    [
        {"extra_directives": ["-l place=excl\n#PBS -u root"]},
        {"extra_directives": ["--wrap"]},
        {"extra_directives": ["-l $(id)"]},
        {"queue": "gpu\nrm -rf /"},
        {"modules": ["cuda; reboot"]},
        {"time_limit": "forever"},
        {"flavor": "lsf"},
    ],
)
def test_scheduler_values_cannot_inject_shell(job: TrainingJob, scheduler: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        scheduled(job, scheduler)


def test_a_runs_directory_with_spaces_is_refused(job: TrainingJob) -> None:
    with pytest.raises(LaunchError, match="without spaces"):
        pbs_script(scheduled(job), posix_directory(PurePosixPath("/my runs/x")), python="p")


def test_submission_records_the_job_for_adoption(job: TrainingJob, tmp_path: Path) -> None:
    pbs = FakePbs()
    launcher = Launcher(tmp_path / "runs", pbs_commands=pbs)
    directory = launcher.prepare(scheduled(job, {"flavor": "torque"}), "run-1")

    started = launcher.start(scheduled(job, {"flavor": "torque"}), directory)
    adopted = launcher.adopt(directory)

    assert isinstance(started, PbsJob)
    assert started.pid == 1234
    assert pbs.ran("qsub") == [["qsub", str(directory.batch_script)]]
    assert json.loads(directory.scheduler_job.read_text(encoding="utf-8")) == {
        "scheduler": "pbs",
        "job_id": "1234.head",
        "flavor": "torque",
    }
    assert isinstance(adopted, PbsJob)
    assert (adopted.job_id, adopted.flavor) == ("1234.head", "torque")


def test_multi_node_submission_writes_the_node_script(job: TrainingJob, tmp_path: Path) -> None:
    directory = RunDirectory(tmp_path / "run").create()
    multi = scheduled(job, **{"resources.nodes": 3})
    PbsLauncher(commands=FakePbs()).start(multi, directory)
    assert (directory.root / "job.node.sh").read_bytes().startswith(b"#!/bin/bash\n")


def test_a_refused_submission_is_a_launch_error(job: TrainingJob, tmp_path: Path) -> None:
    def refuse(argv: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(argv, 1, "", "qsub: Unknown queue")

    with pytest.raises(LaunchError, match="Unknown queue"):
        PbsLauncher(commands=refuse).start(scheduled(job), RunDirectory(tmp_path).create())


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (FINISHED.format(code=0), 0),
        (FINISHED.format(code=1), 1),
        (FINISHED.format(code=271), 271),
        ("Job Id: 1\n    job_state = C\n    exit_status = 2\n", 2),
        ("Job Id: 1\n    job_state = F\n", UNKNOWN_EXIT_CODE),
    ],
)
def test_finished_jobs_report_an_exit_code(tmp_path: Path, status: str, code: int) -> None:
    pbs = FakePbs()
    pbs.status = status
    assert PbsJob("1234.head", RunDirectory(tmp_path), pbs).poll() == code


def test_pbspro_reads_the_job_history(tmp_path: Path) -> None:
    pbs = FakePbs()
    PbsJob("1.h", RunDirectory(tmp_path), pbs).poll()
    PbsJob("1.h", RunDirectory(tmp_path), pbs, "torque").poll()
    assert pbs.ran("qstat") == [["qstat", "-x", "-f", "1.h"], ["qstat", "-f", "1.h"]]


def test_queued_jobs_are_polled_sparingly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pbs = FakePbs()
    clock = iter([100.0, 101.0, 100.0 + POLL_CACHE_SECONDS + 1])
    monkeypatch.setattr("nebulith.agent.launchers.pbs.time.monotonic", lambda: next(clock))
    job = PbsJob("1234.head", RunDirectory(tmp_path), pbs)

    assert job.poll() is None
    assert job.poll() is None
    pbs.status = FINISHED.format(code=0)
    assert job.poll() == 0
    assert len(pbs.ran("qstat")) == 2


def test_a_forgotten_job_has_an_unknown_exit(tmp_path: Path) -> None:
    pbs = FakePbs()
    pbs.status_error = "qstat: Unknown Job Id 1234.head"
    assert PbsJob("1234.head", RunDirectory(tmp_path), pbs).poll() == UNKNOWN_EXIT_CODE


def test_an_unreachable_server_keeps_the_job_running(tmp_path: Path) -> None:
    pbs = FakePbs()
    pbs.status_error = "Connection refused"
    assert PbsJob("1234.head", RunDirectory(tmp_path), pbs).poll() is None


def test_cancelling_marks_the_run_and_calls_qdel(tmp_path: Path) -> None:
    pbs = FakePbs()
    directory = RunDirectory(tmp_path)
    job = PbsJob("9.head", directory, pbs)

    job.terminate()
    job.kill()

    assert directory.cancel_request.exists()
    assert pbs.ran("qdel") == [["qdel", "9.head"], ["qdel", "-W", "force", "9.head"]]


FAKE_PBSDSH = """#!/bin/sh
while [ "$1" != "--" ]; do shift; done
shift
exec "$@"
"""
FAKE_RUNNER = """#!/bin/bash
echo "runner $*" >> "$BASE/calls.log"
trap '[ -f "$RUN/preempt.request" ] && exit 75; exit 143' TERM
case "$MODE" in
  ok) exit 0 ;;
  fail) exit 3 ;;
  wait) for i in $(seq 200); do sleep 0.05; done; exit 1 ;;
esac
"""

Shell = tuple[Callable[[str], list[str]], str]


def _execute(
    bash: Shell, job: TrainingJob, mode: str, *, signal: bool = False
) -> tuple[str, list[str]]:
    shell, base = bash
    run = PurePosixPath(base) / "run"
    directory = RunDirectory(cast("Path", run))
    python = f"{base}/bin/fake-runner"
    files = {
        "bin/pbsdsh": FAKE_PBSDSH,
        "bin/fake-runner": FAKE_RUNNER,
        "nodes": "node1\nnode1\n",
        "run/job.sbatch": pbs_script(job, directory, python=python, runner="runner"),
        "run/job.node.sh": node_script(job, directory, python=python, runner="runner"),
    }
    setup = [f'mkdir -p "{base}/bin" "{run}/logs"']
    for name, content in files.items():
        setup.append(f"cat > \"{base}/{name}\" <<'NEBULITH_EOF'\n{content}NEBULITH_EOF")
    setup.append(f'chmod +x "{base}"/bin/*')
    subprocess.run(shell("\n".join(setup) + "\n"), check=True)  # noqa: S603
    environment = (
        f'export BASE="{base}" RUN="{run}" MODE={mode} PATH="{base}/bin:$PATH" '
        f'PBS_JOBID=7.head PBS_NODEFILE="{base}/nodes"'
    )
    script = f'bash "{run}/job.sbatch"'
    if signal:
        command = f"{environment}; {script} & job=$!; sleep 1; kill -TERM $job; wait $job"
    else:
        command = f"{environment}; {script}"
    completed = subprocess.run(  # noqa: S603
        shell(f'{command}; echo "exit=$?"'), capture_output=True, check=False
    )
    calls = subprocess.run(  # noqa: S603
        shell(f'cat "{base}/calls.log"; ls "{run}"'), capture_output=True, check=False
    )
    return completed.stdout.decode().strip().splitlines()[-1], calls.stdout.decode().splitlines()


def test_a_finished_runner_ends_the_job(bash: Shell, job: TrainingJob) -> None:
    status, calls = _execute(bash, scheduled(job), "ok")
    assert status == "exit=0"
    assert any(call.startswith("runner -m runner --run-dir") for call in calls)


def test_a_failed_runner_fails_the_job(bash: Shell, job: TrainingJob) -> None:
    status, _calls = _execute(bash, scheduled(job), "fail")
    assert status == "exit=3"


def test_a_scheduler_signal_preempts_the_runner(bash: Shell, job: TrainingJob) -> None:
    status, calls = _execute(bash, scheduled(job), "wait", signal=True)
    assert status == "exit=75"
    assert "preempt.request" in calls


def test_multi_node_jobs_run_the_node_script(bash: Shell, job: TrainingJob) -> None:
    multi = scheduled(job, **{"resources.nodes": 2, "resources.gpus_per_node": 2})
    status, calls = _execute(
        bash,
        multi,
        "ok",
    )
    assert status == "exit=0"
    runner = next(call for call in calls if call.startswith("runner"))
    assert "--nnodes=1 --nproc-per-node=2" in runner
    assert "--rdzv-endpoint=node1:29500 --rdzv-id=7.head" in runner
