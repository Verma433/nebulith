import json
import subprocess
from pathlib import Path, PurePosixPath
from typing import Any, cast

import pytest
from pydantic import ValidationError

from nebulith.agent.launchers import (
    Launcher,
    LaunchError,
    SlurmJob,
    SlurmLauncher,
    batch_script,
    container_command,
    mounts,
)
from nebulith.agent.launchers.batch import read_job
from nebulith.agent.launchers.slurm import CANCELLED_EXIT_CODE, POLL_CACHE_SECONDS
from nebulith.common.runs import RunDirectory
from nebulith.spec import TrainingJob, with_changes

RUN = PurePosixPath("/scratch/runs/run-1")
SCHEDULER = {"partition": "gpu", "account": "lab", "time_limit": "12:00:00"}


class FakeSlurm:
    """Records Slurm commands and answers them from a script of responses."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.queue: list[str] = []
        self.accounting = "COMPLETED|0:0"
        self.next_job = 4242

    def __call__(self, argv: list[str]) -> subprocess.CompletedProcess[str]:
        self.calls.append(argv)
        match argv[0]:
            case "sbatch":
                self.queue.append("PENDING")
                return subprocess.CompletedProcess(argv, 0, f"{self.next_job};cluster\n", "")
            case "squeue":
                if self.queue:
                    return subprocess.CompletedProcess(argv, 0, f"{self.queue[0]}\n", "")
                return subprocess.CompletedProcess(
                    argv, 1, "", "slurm_load_jobs error: Invalid job id"
                )
            case "sacct":
                return subprocess.CompletedProcess(argv, 0, f"{self.accounting}\n", "")
            case _:
                return subprocess.CompletedProcess(argv, 0, "", "")

    def ran(self, command: str) -> list[list[str]]:
        return [call for call in self.calls if call[0] == command]


def posix_directory(path: PurePosixPath = RUN) -> RunDirectory:
    return RunDirectory(cast("Path", path))


def scheduled(job: TrainingJob, **changes: Any) -> TrainingJob:
    return with_changes(job, {"resources.scheduler": SCHEDULER, **changes})


def test_a_single_gpu_script_runs_the_runner_under_srun(job: TrainingJob) -> None:
    script = batch_script(scheduled(job), posix_directory(), python="/env/bin/python")

    assert script.startswith("#!/bin/bash\n")
    for directive in [
        "#SBATCH --job-name=nebulith-test-run",
        f"#SBATCH --output={RUN}/logs/runner.log",
        "#SBATCH --open-mode=append",
        "#SBATCH --nodes=1",
        "#SBATCH --gpus-per-node=1",
        "#SBATCH --partition=gpu",
        "#SBATCH --account=lab",
        "#SBATCH --time=12:00:00",
        "#SBATCH --signal=B:USR1@120",
        "#SBATCH --no-requeue",
    ]:
        assert directive in script.splitlines()
    assert "srun --kill-on-bad-exit=1 /env/bin/python -m nebulith.engine.runner" in script
    assert "torch.distributed.run" not in script
    assert f"trap 'touch {RUN}/preempt.request' USR1" in script
    assert 'scontrol requeue "$SLURM_JOB_ID"' in script


def test_multi_node_runs_use_torchrun_with_a_slurm_rendezvous(job: TrainingJob) -> None:
    multi = scheduled(job, **{"resources.nodes": 2, "resources.gpus_per_node": 4})
    script = batch_script(multi, posix_directory(), python="python")

    assert "#SBATCH --nodes=2" in script
    assert "#SBATCH --gpus-per-node=4" in script
    assert "-m torch.distributed.run" in script
    assert '"--nnodes=$SLURM_NNODES" --nproc-per-node=4 --rdzv-backend=c10d' in script
    assert '"--rdzv-endpoint=$MASTER_ADDR:29500" "--rdzv-id=$SLURM_JOB_ID"' in script


def test_auto_resume_requeues_and_resumes_from_the_latest_checkpoint(job: TrainingJob) -> None:
    resumable = scheduled(job, **{"checkpointing.auto_resume": True})
    script = batch_script(resumable, posix_directory(), python="python")

    assert "#SBATCH --requeue" in script.splitlines()
    assert 'if [ "${SLURM_RESTART_COUNT:-0}" -gt 0 ]; then RESUME=(--resume-from latest); fi' in (
        script
    )


def test_an_explicit_checkpoint_is_always_resumed(job: TrainingJob) -> None:
    script = batch_script(
        scheduled(job), posix_directory(), python="python", resume_from="/ckpt/checkpoint-10"
    )
    assert "RESUME=(--resume-from /ckpt/checkpoint-10)" in script


def test_modules_and_extra_directives_are_rendered(job: TrainingJob) -> None:
    configured = with_changes(
        job,
        {
            "resources.scheduler": SCHEDULER
            | {"modules": ["cuda/12.4", "gcc"], "extra_directives": ["--exclusive", "--mem=0"]}
        },
    )
    script = batch_script(configured, posix_directory(), python="python")

    assert "module load cuda/12.4\nmodule load gcc" in script
    assert "#SBATCH --exclusive\n#SBATCH --mem=0" in script


@pytest.mark.parametrize(
    "scheduler",
    [
        {"extra_directives": ["--exclusive\n#SBATCH --uid=0"]},
        {"extra_directives": ["exclusive"]},
        {"extra_directives": ["--wrap=$(id)"]},
        {"partition": "gpu\nrm -rf /"},
        {"modules": ["cuda; reboot"]},
    ],
)
def test_scheduler_values_cannot_inject_shell(job: TrainingJob, scheduler: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        with_changes(job, {"resources.scheduler": scheduler})


def test_a_runs_directory_with_spaces_is_refused(job: TrainingJob) -> None:
    with pytest.raises(LaunchError, match="without spaces"):
        batch_script(scheduled(job), posix_directory(PurePosixPath("/my runs/x")), python="py")


def test_containers_mount_the_run_and_the_data_folders(job: TrainingJob) -> None:
    contained = with_changes(
        job,
        {
            "data.train": [{"path": "/data/sets/train.jsonl", "format": "jsonl"}],
            "output.dir": "/scratch/out",
            "resources.environment": {
                "type": "container",
                "image": "/images/nebulith.sif",
                "binds": ["/data", "/models"],
            },
        },
    )
    directory = posix_directory()

    assert mounts(contained, directory) == ["/data", "/models", "/scratch/out", str(RUN)]
    command = container_command(contained, directory, ["python3", "-m", "x"], {})
    assert command[:4] == ["apptainer", "exec", "--nv", "--pwd"]
    assert command[-4:] == ["/images/nebulith.sif", "python3", "-m", "x"]
    assert command.count("--bind") == 4


def test_docker_passes_variables_by_name_and_uses_host_networking(job: TrainingJob) -> None:
    contained = with_changes(
        job,
        {
            "resources.environment": {
                "type": "container",
                "image": "nebulith:0.2",
                "runtime": "docker",
            }
        },
    )
    environment = {"HF_TOKEN": "secret", "PYTHONUTF8": "1", "PATH": "/bin", "HOME": "/root"}
    command = container_command(contained, posix_directory(), ["python3"], environment)

    assert command[:5] == ["docker", "run", "--rm", "--name", "nebulith-run-1"]
    assert command[5:7] == ["--gpus", "all"]
    assert "--network=host" in command
    assert command[command.index("HF_TOKEN") - 1 : command.index("HF_TOKEN") + 1] == [
        "--env",
        "HF_TOKEN",
    ]
    assert "secret" not in command
    assert "PATH" not in command
    assert command[-2:] == ["nebulith:0.2", "python3"]


def test_a_container_script_wraps_srun_tasks(job: TrainingJob) -> None:
    contained = scheduled(
        job, **{"resources.environment": {"type": "container", "image": "/i.sif"}}
    )
    script = batch_script(contained, posix_directory(), python="python3")
    assert "srun --kill-on-bad-exit=1 apptainer exec --nv" in script
    assert "/i.sif python3 -m nebulith.engine.runner" in script


def test_submission_records_the_job_for_adoption(job: TrainingJob, tmp_path: Path) -> None:
    slurm = FakeSlurm()
    directory = RunDirectory(tmp_path / "run").create()
    launcher = SlurmLauncher(commands=slurm)

    started = launcher.start(scheduled(job), directory)
    adopted = launcher.adopt(read_job(directory) or {}, directory)

    assert started.pid == 4242
    assert slurm.ran("sbatch") == [["sbatch", "--parsable", str(directory.batch_script)]]
    assert directory.batch_script.read_bytes().startswith(b"#!/bin/bash\n")
    assert json.loads(directory.scheduler_job.read_text(encoding="utf-8")) == {
        "scheduler": "slurm",
        "job_id": 4242,
    }
    assert adopted is not None
    assert adopted.pid == 4242


def test_a_refused_submission_is_a_launch_error(job: TrainingJob, tmp_path: Path) -> None:
    def refuse(argv: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(argv, 1, "", "Invalid account or partition")

    with pytest.raises(LaunchError, match="Invalid account"):
        SlurmLauncher(commands=refuse).start(scheduled(job), RunDirectory(tmp_path).create())


@pytest.mark.parametrize(
    ("accounting", "code"),
    [
        ("COMPLETED|0:0", 0),
        ("FAILED|1:0", 1),
        ("CANCELLED by 1000|0:15", CANCELLED_EXIT_CODE),
        ("TIMEOUT|0:0", 1),
        ("NODE_FAIL|0:0", 1),
        ("OUT_OF_MEMORY|0:125", 1),
        ("", -1),
    ],
)
def test_finished_jobs_report_an_exit_code(tmp_path: Path, accounting: str, code: int) -> None:
    slurm = FakeSlurm()
    slurm.accounting = accounting
    assert SlurmJob(1, RunDirectory(tmp_path), slurm).poll() == code


def test_queued_jobs_are_polled_sparingly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    slurm = FakeSlurm()
    slurm.queue = ["PENDING"]
    clock = iter([100.0, 101.0, 100.0 + POLL_CACHE_SECONDS + 1])
    monkeypatch.setattr("nebulith.agent.launchers.slurm.time.monotonic", lambda: next(clock))
    job = SlurmJob(7, RunDirectory(tmp_path), slurm)

    assert job.poll() is None
    assert job.poll() is None
    assert len(slurm.ran("squeue")) == 1
    slurm.queue = []
    assert job.poll() == 0
    assert len(slurm.ran("squeue")) == 2


def test_an_unreachable_controller_keeps_the_job_running(tmp_path: Path) -> None:
    def down(argv: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(argv, 1, "", "Unable to contact slurm controller")

    assert SlurmJob(7, RunDirectory(tmp_path), down).poll() is None


def test_cancelling_marks_the_run_and_calls_scancel(tmp_path: Path) -> None:
    slurm = FakeSlurm()
    directory = RunDirectory(tmp_path)
    job = SlurmJob(9, directory, slurm)

    job.terminate()
    job.kill()

    assert directory.cancel_request.exists()
    assert slurm.ran("scancel") == [["scancel", "9"], ["scancel", "--signal=KILL", "--full", "9"]]


def test_the_launcher_picks_slurm_only_for_scheduled_specs(
    job: TrainingJob, tmp_path: Path
) -> None:
    slurm = FakeSlurm()
    launcher = Launcher(tmp_path / "runs", slurm_commands=slurm)
    directory = launcher.prepare(scheduled(job), "run-1")

    process = launcher.start(scheduled(job), directory)

    assert isinstance(process, SlurmJob)
    assert launcher.adopt(directory) is not None
    assert launcher.adopt(RunDirectory(tmp_path / "other")) is None


def test_records_without_a_scheduler_are_slurm_jobs(job: TrainingJob, tmp_path: Path) -> None:
    launcher = Launcher(tmp_path / "runs", slurm_commands=FakeSlurm())
    directory = launcher.prepare(job, "run-1")
    directory.scheduler_job.write_text('{"job_id": 77}', encoding="utf-8")

    adopted = launcher.adopt(directory)

    assert isinstance(adopted, SlurmJob)
    assert adopted.pid == 77
