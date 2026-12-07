import json
import subprocess
from pathlib import Path, PurePosixPath
from typing import Any, cast

import pytest
from pydantic import ValidationError

from nebulith.agent.launchers import KubernetesJob, Launcher, LaunchError, manifest
from nebulith.agent.launchers.batch import UNKNOWN_EXIT_CODE
from nebulith.common.runs import RunDirectory
from nebulith.spec import TrainingJob, with_changes
from nebulith.spec.rules import check

RUN = PurePosixPath("/shared/runs/0190a1b2-c3d4-7e5f-8a9b-0c1d2e3f4a5b")
CONTAINER = {"type": "container", "image": "ghcr.io/example/trainer:1", "python": "python3"}
SCHEDULER: dict[str, Any] = {
    "type": "kubernetes",
    "namespace": "ml",
    "volumes": [
        {"claim": "shared", "path": "/shared"},
        {"claim": "models", "path": "/models", "read_only": True},
    ],
}


class FakeKubectl:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.conditions: list[dict[str, str]] = []
        self.missing = False
        self.exit_codes: list[int] = []

    def __call__(self, argv: list[str]) -> subprocess.CompletedProcess[str]:
        self.calls.append(argv)
        verb, kind = argv[1], argv[2]
        if verb == "get" and kind == "pods":
            items = [
                {
                    "status": {
                        "containerStatuses": [
                            {"name": "pytorch", "state": {"terminated": {"exitCode": code}}}
                        ]
                    }
                }
                for code in self.exit_codes
            ]
            return subprocess.CompletedProcess(argv, 0, json.dumps({"items": items}), "")
        if verb == "get" and self.missing:
            message = f'Error from server (NotFound): jobs.batch "{argv[3]}" not found'
            return subprocess.CompletedProcess(argv, 1, "", message)
        if verb == "get":
            document = {"status": {"conditions": self.conditions}}
            return subprocess.CompletedProcess(argv, 0, json.dumps(document), "")
        return subprocess.CompletedProcess(argv, 0, "", "")

    def ran(self, verb: str) -> list[list[str]]:
        return [call for call in self.calls if call[1] == verb]


def posix_directory(path: PurePosixPath = RUN) -> RunDirectory:
    return RunDirectory(cast("Path", path))


def on_kubernetes(
    job: TrainingJob, scheduler: dict[str, Any] | None = None, /, **changes: Any
) -> TrainingJob:
    return with_changes(
        job,
        {
            "resources.scheduler": SCHEDULER | (scheduler or {}),
            "resources.environment": CONTAINER,
            **changes,
        },
    )


def pod_of(document: dict[str, Any]) -> dict[str, Any]:
    if document["kind"] == "Job":
        return document["spec"]["template"]
    return document["spec"]["pytorchReplicaSpecs"]["Master"]["template"]


def test_a_single_node_run_is_a_job(job: TrainingJob) -> None:
    document = manifest(on_kubernetes(job), posix_directory(), name="nebulith-x-1")
    template = pod_of(document)
    container = template["spec"]["containers"][0]

    assert (document["apiVersion"], document["kind"]) == ("batch/v1", "Job")
    assert document["spec"]["backoffLimit"] == 0
    assert "activeDeadlineSeconds" not in document["spec"]
    assert template["metadata"]["labels"]["nebulith.dev/job"] == "nebulith-x-1"
    assert template["spec"]["restartPolicy"] == "Never"
    assert container["image"] == "ghcr.io/example/trainer:1"
    assert container["command"][:3] == ["/bin/sh", "-c", 'exec "$0" "$@" >>"$NEBULITH_LOG" 2>&1']
    assert container["command"][3:] == [
        "python3",
        "-m",
        "nebulith.engine.runner",
        "--run-dir",
        str(RUN),
    ]
    assert container["workingDir"] == str(RUN)
    assert container["resources"] == {"limits": {"nvidia.com/gpu": "1"}}
    variables = {item["name"]: item["value"] for item in container["env"]}
    assert variables["NEBULITH_SCHEDULER"] == "kubernetes"
    assert variables["NEBULITH_LOG"] == f"{RUN}/logs/runner.log"
    mounts = {mount["name"]: mount for mount in container["volumeMounts"]}
    assert mounts["shared-1"] == {"name": "shared-1", "mountPath": "/models", "readOnly": True}
    assert mounts["shm"]["mountPath"] == "/dev/shm"  # noqa: S108
    volumes = {volume["name"]: volume for volume in template["spec"]["volumes"]}
    assert volumes["shared-0"]["persistentVolumeClaim"] == {
        "claimName": "shared",
        "readOnly": False,
    }
    assert volumes["shm"]["emptyDir"] == {"medium": "Memory", "sizeLimit": "8Gi"}


def test_several_gpus_on_one_node_use_standalone_torchrun(job: TrainingJob) -> None:
    document = manifest(
        on_kubernetes(job, **{"resources.gpus_per_node": 4}), posix_directory(), name="n"
    )
    command = pod_of(document)["spec"]["containers"][0]["command"]
    assert command[3:8] == [
        "python3",
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node=4",
    ]


def test_several_nodes_are_a_pytorchjob(job: TrainingJob) -> None:
    multi = on_kubernetes(job, **{"resources.nodes": 3, "resources.gpus_per_node": 8})
    document = manifest(multi, posix_directory(), name="n", resume_from="latest")
    replicas = document["spec"]["pytorchReplicaSpecs"]
    command = replicas["Worker"]["template"]["spec"]["containers"][0]["command"]

    assert (document["apiVersion"], document["kind"]) == ("kubeflow.org/v1", "PyTorchJob")
    assert document["spec"]["nprocPerNode"] == "8"
    assert document["spec"]["runPolicy"]["backoffLimit"] == 0
    assert (replicas["Master"]["replicas"], replicas["Worker"]["replicas"]) == (1, 2)
    assert replicas["Worker"]["template"]["metadata"]["labels"]["nebulith.dev/role"] == "worker"
    assert command[3:7] == ["python3", "-m", "torch.distributed.run", "--nproc-per-node=8"]
    assert command[-2:] == ["--resume-from", "latest"]


def test_scheduling_settings_reach_the_pod(job: TrainingJob) -> None:
    settings = {
        "service_account": "trainer",
        "cpu": "16",
        "memory": "128Gi",
        "shm_size": "32Gi",
        "gpu_resource": "amd.com/gpu",
        "node_selector": {"nvidia.com/gpu.product": "H100"},
        "tolerations": [{"key": "nvidia.com/gpu", "effect": "NoSchedule"}],
        "priority_class": "batch-low",
        "image_pull_secrets": ["registry"],
        "time_limit": "1-02:00:30",
    }
    document = manifest(on_kubernetes(job, settings), posix_directory(), name="n")
    pod = pod_of(document)["spec"]

    assert document["spec"]["activeDeadlineSeconds"] == 26 * 3600 + 30
    assert pod["serviceAccountName"] == "trainer"
    assert pod["priorityClassName"] == "batch-low"
    assert pod["nodeSelector"] == {"nvidia.com/gpu.product": "H100"}
    assert pod["tolerations"] == [
        {"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule"}
    ]
    assert pod["imagePullSecrets"] == [{"name": "registry"}]
    assert pod["containers"][0]["resources"] == {
        "limits": {"amd.com/gpu": "1", "memory": "128Gi"},
        "requests": {"cpu": "16", "memory": "128Gi"},
    }


def test_the_run_directory_must_be_on_a_writable_volume(job: TrainingJob) -> None:
    with pytest.raises(LaunchError, match="not on a writable volume"):
        manifest(on_kubernetes(job), posix_directory(PurePosixPath("/models/runs/x")), name="n")
    with pytest.raises(LaunchError, match="not on a writable volume"):
        manifest(on_kubernetes(job), posix_directory(PurePosixPath("/elsewhere/x")), name="n")


def test_kubernetes_needs_a_container_environment(job: TrainingJob) -> None:
    issues = check(with_changes(job, {"resources.scheduler": SCHEDULER}))
    assert [(issue.path, issue.message) for issue in issues] == [
        ("resources.environment", "Kubernetes runs need a container environment naming the image")
    ]
    assert check(on_kubernetes(job)) == []


@pytest.mark.parametrize(
    "scheduler",
    [
        {"namespace": "ML Team"},
        {"volumes": []},
        {"volumes": [{"claim": "shared", "path": "relative"}]},
        {"memory": "lots"},
        {"node_selector": {"bad key!": "x"}},
        {"tolerations": [{"key": "a", "effect": "Sometimes"}]},
        {"time_limit": "2 days"},
    ],
)
def test_invalid_settings_are_refused(job: TrainingJob, scheduler: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        on_kubernetes(job, scheduler)


def _launcher(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Launcher, FakeKubectl]:
    monkeypatch.setattr(
        "nebulith.agent.launchers.kubernetes.posix_root",
        lambda directory: PurePosixPath("/shared/runs") / directory.run_id,
    )
    kubectl = FakeKubectl()
    return Launcher(tmp_path / "runs", kubectl_commands=kubectl), kubectl


def test_submission_creates_the_job_and_records_it(
    job: TrainingJob, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher, kubectl = _launcher(tmp_path, monkeypatch)
    spec = on_kubernetes(job)
    directory = launcher.prepare(spec, "run-1")

    started = launcher.start(spec, directory)
    record = json.loads(directory.scheduler_job.read_text(encoding="utf-8"))
    adopted = launcher.adopt(directory)

    assert isinstance(started, KubernetesJob)
    assert started.name.startswith("nebulith-run-1-")
    assert len(started.name) <= 63
    path = directory.root / "kubernetes.json"
    assert kubectl.ran("create") == [["kubectl", "create", "-f", str(path), "--namespace", "ml"]]
    assert json.loads(path.read_text(encoding="utf-8"))["metadata"]["name"] == started.name
    assert record == {
        "scheduler": "kubernetes",
        "name": started.name,
        "kind": "job",
        "namespace": "ml",
    }
    assert isinstance(adopted, KubernetesJob)
    assert (adopted.name, adopted.kind, adopted.namespace) == (started.name, "job", "ml")


def test_a_restart_replaces_the_previous_attempt(
    job: TrainingJob, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher, kubectl = _launcher(tmp_path, monkeypatch)
    spec = on_kubernetes(job)
    directory = launcher.prepare(spec, "run-1")

    first = launcher.start(spec, directory)
    second = launcher.start(spec, directory, resume_from="latest")

    assert isinstance(first, KubernetesJob)
    assert isinstance(second, KubernetesJob)

    assert first.name != second.name
    assert kubectl.ran("delete") == [
        [
            "kubectl",
            "delete",
            "job",
            first.name,
            "--wait=false",
            "--ignore-not-found",
            "--namespace",
            "ml",
        ]
    ]


def test_a_refused_submission_is_a_launch_error(
    job: TrainingJob, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher, _ = _launcher(tmp_path, monkeypatch)

    def refuse(argv: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(argv, 1, "", 'namespaces "ml" not found')

    launcher.kubernetes = type(launcher.kubernetes)(commands=refuse)
    spec = on_kubernetes(job)
    with pytest.raises(LaunchError, match="not found"):
        launcher.start(spec, launcher.prepare(spec, "run-1"))


@pytest.mark.parametrize(
    ("conditions", "codes", "expected"),
    [
        ([], [], None),
        ([{"type": "Complete", "status": "True"}], [], 0),
        ([{"type": "Succeeded", "status": "True"}], [], 0),
        ([{"type": "Failed", "status": "True"}], [0, 3], 3),
        ([{"type": "Failed", "status": "True"}], [], 1),
        ([{"type": "Failed", "status": "False"}], [], None),
    ],
)
def test_job_conditions_decide_the_exit(
    tmp_path: Path, conditions: list[dict[str, str]], codes: list[int], expected: int | None
) -> None:
    kubectl = FakeKubectl()
    kubectl.conditions, kubectl.exit_codes = conditions, codes
    assert KubernetesJob("n", "job", "ml", RunDirectory(tmp_path), kubectl).poll() == expected


def test_a_deleted_job_has_an_unknown_exit(tmp_path: Path) -> None:
    kubectl = FakeKubectl()
    kubectl.missing = True
    assert (
        KubernetesJob("n", "pytorchjob", "ml", RunDirectory(tmp_path), kubectl).poll()
        == UNKNOWN_EXIT_CODE
    )
    assert kubectl.ran("get")[0][:4] == ["kubectl", "get", "pytorchjob", "n"]


def test_an_unreachable_cluster_keeps_the_job_running(tmp_path: Path) -> None:
    def down(argv: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(argv, 1, "", "Unable to connect to the server")

    assert KubernetesJob("n", "job", "ml", RunDirectory(tmp_path), down).poll() is None


def test_cancelling_marks_the_run_and_deletes_the_job(tmp_path: Path) -> None:
    kubectl = FakeKubectl()
    directory = RunDirectory(tmp_path)
    job = KubernetesJob("n", "job", "ml", directory, kubectl)

    job.terminate()
    job.kill()

    assert directory.cancel_request.exists()
    assert [call[4:] for call in kubectl.ran("delete")] == [
        ["--wait=false", "--ignore-not-found", "--namespace", "ml"],
        ["--wait=false", "--ignore-not-found", "--grace-period=0", "--force", "--namespace", "ml"],
    ]


def test_unknown_records_are_not_adopted(job: TrainingJob, tmp_path: Path) -> None:
    launcher = Launcher(tmp_path / "runs", kubectl_commands=FakeKubectl())
    directory = launcher.prepare(job, "run-1")
    for record in [
        {"scheduler": "kubernetes", "name": "n", "kind": "deployment", "namespace": "ml"},
        {"scheduler": "lsf", "job_id": 1},
    ]:
        directory.scheduler_job.write_text(json.dumps(record), encoding="utf-8")
        assert launcher.adopt(directory) is None
