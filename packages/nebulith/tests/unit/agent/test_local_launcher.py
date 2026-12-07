import sys
from pathlib import Path

import pytest

from nebulith.agent.launchers import LaunchError
from nebulith.agent.launchers.local import (
    RUNNER_MODULE,
    interpreter,
    launch_command,
    runner_environment,
)
from nebulith.common.runs import RunDirectory
from nebulith.spec import TrainingJob, with_changes


@pytest.fixture
def directory(tmp_path: Path) -> RunDirectory:
    return RunDirectory(tmp_path / "run")


def test_single_process_runs_the_runner_module(job: TrainingJob, directory: RunDirectory) -> None:
    command = launch_command(job, directory, python="python")

    assert command == ["python", "-m", RUNNER_MODULE, "--run-dir", str(directory.root)]


def test_multiple_gpus_use_torchrun(job: TrainingJob, directory: RunDirectory) -> None:
    job = with_changes(job, {"resources.gpus_per_node": 4, "resources.distribution": "ddp"})

    command = launch_command(job, directory, python="python")

    assert command[1:5] == ["-m", "torch.distributed.run", "--standalone", "--nproc-per-node=4"]
    assert command[-3:] == [RUNNER_MODULE, "--run-dir", str(directory.root)]


def test_cpu_runs_hide_gpus(job: TrainingJob) -> None:
    environment = runner_environment(
        with_changes(job, {"resources.gpus_per_node": 0}), {"PATH": "x"}
    )

    assert environment["CUDA_VISIBLE_DEVICES"] == "-1"
    assert environment["PYTHONUTF8"] == "1"
    assert environment["PATH"] == "x"


def test_gpu_runs_keep_device_selection(job: TrainingJob) -> None:
    environment = runner_environment(job, {"CUDA_VISIBLE_DEVICES": "1"})

    assert environment["CUDA_VISIBLE_DEVICES"] == "1"


def test_interpreter_follows_environment(job: TrainingJob) -> None:
    existing = with_changes(
        job, {"resources.environment": {"type": "existing", "python": "/opt/py/bin/python"}}
    )
    container = with_changes(
        job, {"resources.environment": {"type": "container", "image": "nebulith:latest"}}
    )

    assert interpreter(job) == sys.executable
    assert interpreter(existing) == "/opt/py/bin/python"
    if sys.platform == "linux":
        assert interpreter(container) == "python3"
    else:
        with pytest.raises(LaunchError, match="Linux"):
            interpreter(container)
