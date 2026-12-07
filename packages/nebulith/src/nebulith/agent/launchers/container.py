from collections.abc import Iterable, Mapping, Sequence
from pathlib import PurePosixPath

from nebulith.common.runs import RunDirectory
from nebulith.spec import TrainingJob, local_paths
from nebulith.spec.resources import ContainerEnvironment

PASSED_PREFIXES = ("NEBULITH_", "HF_", "WANDB_", "MLFLOW_", "NCCL_", "TORCH_", "MASTER_")
PASSED_NAMES = frozenset(
    {
        "PYTHONUTF8",
        "PYTHONUNBUFFERED",
        "TOKENIZERS_PARALLELISM",
        "TRL_EXPERIMENTAL_SILENCE",
        "CUDA_VISIBLE_DEVICES",
    }
)


def mounts(job: TrainingJob, directory: RunDirectory) -> list[str]:
    """Host folders the runner needs inside the container, mounted at the same paths."""
    folders = {str(directory.root)}
    environment = job.resources.environment
    if isinstance(environment, ContainerEnvironment):
        folders.update(environment.binds)
    for path in local_paths(job):
        if path.startswith("~"):
            continue
        candidate = PurePosixPath(path)
        folders.add(str(candidate if candidate.suffix == "" else candidate.parent))
    return _outermost(folders)


def container_command[Token](
    job: TrainingJob,
    directory: RunDirectory,
    command: Sequence[Token],
    environment: Mapping[str, str],
) -> list[str | Token]:
    """Wraps the runner command for the job's container runtime, or returns it unchanged."""
    settings = job.resources.environment
    if not isinstance(settings, ContainerEnvironment):
        return list(command)
    folders = mounts(job, directory)
    gpus = job.resources.gpus_per_node > 0
    if settings.runtime == "apptainer":
        binds = [argument for folder in folders for argument in ("--bind", folder)]
        return [
            "apptainer",
            "exec",
            *(["--nv"] if gpus else []),
            "--pwd",
            str(directory.root),
            *binds,
            settings.image,
            *command,
        ]
    volumes = [argument for folder in folders for argument in ("--volume", f"{folder}:{folder}")]
    variables = [argument for name in passed(environment) for argument in ("--env", name)]
    return [
        "docker",
        "run",
        "--rm",
        "--name",
        f"nebulith-{directory.run_id}",
        *(["--gpus", "all"] if gpus else []),
        "--ipc=host",
        "--network=host",
        "--workdir",
        str(directory.root),
        *volumes,
        *variables,
        settings.image,
        *command,
    ]


def passed(environment: Mapping[str, str]) -> list[str]:
    """Variables the runner reads, handed to Docker by name so their values stay off argv."""
    return sorted(
        name for name in environment if name in PASSED_NAMES or name.startswith(PASSED_PREFIXES)
    )


def _outermost(folders: Iterable[str]) -> list[str]:
    kept: list[str] = []
    for folder in sorted(folders, key=len):
        if not any(PurePosixPath(folder).is_relative_to(parent) for parent in kept):
            kept.append(folder)
    return sorted(kept)
