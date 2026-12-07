import json
import re
import secrets
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any, cast

from nebulith.agent.launchers.batch import (
    POLL_CACHE_SECONDS,
    UNKNOWN_EXIT_CODE,
    Commands,
    read_job,
    record_job,
    run_command,
)
from nebulith.agent.launchers.local import RUNNER_MODULE, LaunchError, runner_environment
from nebulith.common.runs import SCHEDULER_ENV, RunDirectory
from nebulith.spec import TrainingJob
from nebulith.spec.resources import ContainerEnvironment, KubernetesScheduler

MANIFEST = "kubernetes.json"
CONTAINER = "pytorch"
RUN_LABEL = "nebulith.dev/run"
JOB_LABEL = "nebulith.dev/job"
ROLE_LABEL = "nebulith.dev/role"
GRACE_SECONDS = 120
KEEP_FINISHED_SECONDS = 86_400
LOG_ENV = "NEBULITH_LOG"
SUCCEEDED = frozenset({"Complete", "Succeeded"})
FAILED = frozenset({"Failed"})
_UNSAFE = re.compile(r"[^a-z0-9-]+")
_KINDS = {"job": "batch/v1", "pytorchjob": "kubeflow.org/v1"}


def posix_root(directory: RunDirectory) -> PurePosixPath:
    return PurePosixPath(directory.root.as_posix())


@dataclass
class KubernetesJob:
    """A Kubernetes Job or Kubeflow PyTorchJob, polled and cancelled like a runner process."""

    name: str
    kind: str
    namespace: str
    directory: RunDirectory
    commands: Commands
    _checked: float = field(default=0.0, init=False)
    _exit: int | None = field(default=None, init=False)

    @property
    def pid(self) -> int:
        return 0

    def poll(self) -> int | None:
        if self._exit is not None:
            return self._exit
        now = time.monotonic()
        if now - self._checked < POLL_CACHE_SECONDS:
            return None
        self._checked = now
        found = self._kubectl("get", self.kind, self.name, "-o", "json")
        if found.returncode != 0:
            if _not_found(found.stderr):
                self._exit = UNKNOWN_EXIT_CODE
            return self._exit
        conditions = _true_conditions(_json(found.stdout))
        if conditions & SUCCEEDED:
            self._exit = 0
        elif conditions & FAILED:
            self._exit = self._failed_exit_code()
        return self._exit

    def terminate(self) -> None:
        self.directory.cancel_request.touch()
        self.delete()

    def kill(self) -> None:
        self.delete("--grace-period=0", "--force")

    def delete(self, *flags: str) -> None:
        self._kubectl("delete", self.kind, self.name, "--wait=false", "--ignore-not-found", *flags)

    def _failed_exit_code(self) -> int:
        pods = self._kubectl("get", "pods", "-l", f"{JOB_LABEL}={self.name}", "-o", "json")
        codes = _exit_codes(_json(pods.stdout)) if pods.returncode == 0 else []
        return next((code for code in codes if code != 0), 1)

    def _kubectl(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        return self.commands(["kubectl", *arguments, "--namespace", self.namespace])


class KubernetesLauncher:
    def __init__(self, *, runner: str = RUNNER_MODULE, commands: Commands = run_command) -> None:
        self._runner = runner
        self._commands = commands

    def start(
        self, job: TrainingJob, directory: RunDirectory, *, resume_from: str | None = None
    ) -> KubernetesJob:
        scheduler = _scheduler(job)
        self._remove_previous(directory)
        name = object_name(directory)
        document = manifest(job, directory, name=name, runner=self._runner, resume_from=resume_from)
        path = directory.root / MANIFEST
        path.write_text(json.dumps(document, indent=2), encoding="utf-8")
        directory.cancel_request.unlink(missing_ok=True)
        created = self._commands(
            ["kubectl", "create", "-f", str(path), "--namespace", scheduler.namespace]
        )
        if created.returncode != 0:
            detail = created.stderr.strip() or created.stdout.strip()
            raise LaunchError(f"kubectl refused the job: {detail}")
        kind = document["kind"].lower()
        record_job(directory, "kubernetes", name=name, kind=kind, namespace=scheduler.namespace)
        return KubernetesJob(name, kind, scheduler.namespace, directory, self._commands)

    def adopt(self, record: dict[str, object], directory: RunDirectory) -> KubernetesJob | None:
        name, kind, namespace = record.get("name"), record.get("kind"), record.get("namespace")
        if not (isinstance(name, str) and isinstance(namespace, str) and kind in _KINDS):
            return None
        return KubernetesJob(name, str(kind), namespace, directory, self._commands)

    def _remove_previous(self, directory: RunDirectory) -> None:
        record = read_job(directory)
        previous = self.adopt(record, directory) if record else None
        if previous is not None:
            previous.delete()


def object_name(directory: RunDirectory) -> str:
    """A DNS-1123 name, unique per attempt so a restart never collides with the last one."""
    stem = _UNSAFE.sub("-", directory.run_id.lower()).strip("-")
    return f"nebulith-{stem}"[:54].rstrip("-") + f"-{secrets.token_hex(4)}"


def manifest(
    job: TrainingJob,
    directory: RunDirectory,
    *,
    name: str,
    runner: str = RUNNER_MODULE,
    resume_from: str | None = None,
) -> dict[str, Any]:
    """The Job, or PyTorchJob for several nodes, that runs one attempt (ADR-0021)."""
    scheduler = _scheduler(job)
    root = posix_root(directory)
    _require_shared(root, scheduler)
    nodes = job.resources.nodes
    deadline = _seconds(scheduler.time_limit) if scheduler.time_limit else None
    metadata = {"name": name, "labels": {RUN_LABEL: _label(directory.run_id)}}
    if nodes == 1:
        spec: dict[str, Any] = {
            "backoffLimit": 0,
            "ttlSecondsAfterFinished": KEEP_FINISHED_SECONDS,
            "template": _pod(
                job, directory, name=name, role="master", runner=runner, resume_from=resume_from
            ),
        }
        if deadline:
            spec["activeDeadlineSeconds"] = deadline
        return {"apiVersion": _KINDS["job"], "kind": "Job", "metadata": metadata, "spec": spec}
    run_policy: dict[str, Any] = {
        "backoffLimit": 0,
        "cleanPodPolicy": "None",
        "ttlSecondsAfterFinished": KEEP_FINISHED_SECONDS,
    }
    if deadline:
        run_policy["activeDeadlineSeconds"] = deadline
    replicas = {
        "Master": {
            "replicas": 1,
            "restartPolicy": "Never",
            "template": _pod(
                job, directory, name=name, role="master", runner=runner, resume_from=resume_from
            ),
        },
        "Worker": {
            "replicas": nodes - 1,
            "restartPolicy": "Never",
            "template": _pod(
                job, directory, name=name, role="worker", runner=runner, resume_from=resume_from
            ),
        },
    }
    spec = {
        "nprocPerNode": str(max(job.resources.gpus_per_node, 1)),
        "runPolicy": run_policy,
        "pytorchReplicaSpecs": replicas,
    }
    return {
        "apiVersion": _KINDS["pytorchjob"],
        "kind": "PyTorchJob",
        "metadata": metadata,
        "spec": spec,
    }


def _pod(
    job: TrainingJob,
    directory: RunDirectory,
    *,
    name: str,
    role: str,
    runner: str,
    resume_from: str | None,
) -> dict[str, Any]:
    scheduler = _scheduler(job)
    environment = job.resources.environment
    assert isinstance(environment, ContainerEnvironment)  # noqa: S101
    root = posix_root(directory)
    log = root / directory.log_file.relative_to(directory.root).as_posix()
    variables = runner_environment(job, {}) | {SCHEDULER_ENV: "kubernetes", LOG_ENV: str(log)}
    container: dict[str, Any] = {
        "name": CONTAINER,
        "image": environment.image,
        "command": [
            "/bin/sh",
            "-c",
            f'exec "$0" "$@" >>"${LOG_ENV}" 2>&1',
            *_runner_command(job, environment.python, runner, root, resume_from),
        ],
        "workingDir": str(root),
        "env": [{"name": key, "value": value} for key, value in sorted(variables.items())],
        "resources": _resources(job, scheduler),
        "volumeMounts": [
            *(
                {"name": f"shared-{index}", "mountPath": volume.path, "readOnly": volume.read_only}
                for index, volume in enumerate(scheduler.volumes)
            ),
            {"name": "shm", "mountPath": "/dev/shm"},  # noqa: S108
        ],
    }
    volumes: list[dict[str, Any]] = [
        {
            "name": f"shared-{index}",
            "persistentVolumeClaim": {"claimName": volume.claim, "readOnly": volume.read_only},
        }
        for index, volume in enumerate(scheduler.volumes)
    ]
    volumes.append(
        {"name": "shm", "emptyDir": {"medium": "Memory", "sizeLimit": scheduler.shm_size}}
    )
    pod: dict[str, Any] = {
        "restartPolicy": "Never",
        "terminationGracePeriodSeconds": GRACE_SECONDS,
        "containers": [container],
        "volumes": volumes,
    }
    if scheduler.service_account:
        pod["serviceAccountName"] = scheduler.service_account
    if scheduler.priority_class:
        pod["priorityClassName"] = scheduler.priority_class
    if scheduler.node_selector:
        pod["nodeSelector"] = dict(scheduler.node_selector)
    if scheduler.tolerations:
        pod["tolerations"] = [
            toleration.model_dump(exclude_none=True) for toleration in scheduler.tolerations
        ]
    if scheduler.image_pull_secrets:
        pod["imagePullSecrets"] = [{"name": secret} for secret in scheduler.image_pull_secrets]
    labels = {RUN_LABEL: _label(directory.run_id), JOB_LABEL: name, ROLE_LABEL: role}
    return {"metadata": {"labels": labels}, "spec": pod}


def _runner_command(
    job: TrainingJob, python: str, runner: str, root: PurePosixPath, resume_from: str | None
) -> list[str]:
    arguments = ["-m", runner, "--run-dir", str(root)]
    if resume_from is not None:
        arguments += ["--resume-from", resume_from]
    gpus = max(job.resources.gpus_per_node, 1)
    if job.resources.nodes > 1:
        return [python, "-m", "torch.distributed.run", f"--nproc-per-node={gpus}", *arguments]
    if job.resources.gpus_per_node > 1:
        return [
            python,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={gpus}",
            *arguments,
        ]
    return [python, *arguments]


def _resources(job: TrainingJob, scheduler: KubernetesScheduler) -> dict[str, dict[str, str]]:
    limits: dict[str, str] = {}
    requests: dict[str, str] = {}
    if job.resources.gpus_per_node:
        limits[scheduler.gpu_resource] = str(job.resources.gpus_per_node)
    if scheduler.cpu:
        requests["cpu"] = scheduler.cpu
    if scheduler.memory:
        requests["memory"] = limits["memory"] = scheduler.memory
    return {key: value for key, value in (("limits", limits), ("requests", requests)) if value}


def _scheduler(job: TrainingJob) -> KubernetesScheduler:
    scheduler = job.resources.scheduler
    if not isinstance(scheduler, KubernetesScheduler):
        raise LaunchError("the spec has no Kubernetes scheduler")
    if not isinstance(job.resources.environment, ContainerEnvironment):
        raise LaunchError("Kubernetes runs need a container environment")
    return scheduler


def _require_shared(root: PurePosixPath, scheduler: KubernetesScheduler) -> None:
    writable = [PurePosixPath(volume.path) for volume in scheduler.volumes if not volume.read_only]
    if not any(root.is_relative_to(path) for path in writable):
        raise LaunchError(
            f"the run directory {root} is not on a writable volume of the Kubernetes scheduler; "
            "put the runs directory on a shared claim mounted at the same path"
        )


def _seconds(limit: str) -> int:
    days, _, clock = limit.rpartition("-")
    hours, minutes, seconds = (int(part) for part in clock.split(":"))
    return ((int(days or 0) * 24 + hours) * 60 + minutes) * 60 + seconds


def _label(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "-", value)[:63].strip("-_.")


def _not_found(stderr: str) -> bool:
    return "notfound" in stderr.lower().replace(" ", "")


def _json(text: str) -> dict[str, Any]:
    try:
        return _object(json.loads(text))
    except ValueError:
        return {}


def _object(value: object) -> dict[str, Any]:
    return cast(dict[str, Any], value) if isinstance(value, dict) else {}


def _items(value: object) -> list[dict[str, Any]]:
    return [_object(item) for item in cast(list[object], value)] if isinstance(value, list) else []


def _true_conditions(document: dict[str, Any]) -> set[str]:
    conditions = _items(_object(document.get("status")).get("conditions"))
    return {str(item.get("type")) for item in conditions if item.get("status") == "True"}


def _exit_codes(document: dict[str, Any]) -> list[int]:
    codes: list[int] = []
    for pod in _items(document.get("items")):
        for status in _items(_object(pod.get("status")).get("containerStatuses")):
            terminated = _object(_object(status.get("state")).get("terminated"))
            code = terminated.get("exitCode")
            if status.get("name") == CONTAINER and isinstance(code, int):
                codes.append(code)
    return codes
