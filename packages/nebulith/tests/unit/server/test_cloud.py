import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict, Field

from nebulith.agent.api import create_app as create_agent_app
from nebulith.agent.launchers import Launcher
from nebulith.agent.registry import RunRegistry
from nebulith.plugins import CloudProvider, Instance, InstanceRequest, InstanceState
from nebulith.server.agents import AgentClient, HostKeyUntrustedError
from nebulith.server.app import create_app
from nebulith.server.cloud import CloudConnector, CloudTargetError, InstanceLedger
from nebulith.server.connectors import AgentConnector
from nebulith.server.schemas import CloudSettings, SshSettings
from nebulith.server.services import Services
from nebulith.server.settings import ServerSettings
from nebulith.server.targets import CloudFactory

TOKEN = "server-token"
AGENT_TOKEN = "agent-token"
FAKE_RUNNER = "nebulith_fake_runner"
FINGERPRINT = "SHA256:instancehostkeyfingerprint"
TARGET = "cloud-gpu"

SpecFactory = Callable[[str], dict[str, Any]]


class FakeOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    instance_type: str = "gpu_1x"
    price: float = 1.25
    boots: int = Field(default=1, ge=0)


class FakeProvider(CloudProvider):
    """Instances in memory: each boots for a few polls, then answers on 10.0.0.<n>."""

    description = "In-memory instances for tests."
    Options = FakeOptions

    def __init__(self) -> None:
        self.requests: list[InstanceRequest] = []
        self.terminated: list[str] = []
        self.gone: set[str] = set()
        self._polls: dict[str, int] = {}

    def launch(self, request: InstanceRequest) -> Instance:
        self.requests.append(request)
        instance_id = f"i-{len(self.requests)}"
        self._polls[instance_id] = 0
        return Instance(id=instance_id, state=InstanceState.PENDING, user="ubuntu")

    def describe(self, instance_id: str, options: Any) -> Instance:
        settings = cast(FakeOptions, options)
        if instance_id in self.gone:
            return Instance(id=instance_id, state=InstanceState.TERMINATED, message="preempted")
        polls = self._polls.get(instance_id, settings.boots)
        self._polls[instance_id] = polls + 1
        if polls < settings.boots:
            return Instance(
                id=instance_id,
                state=InstanceState.PENDING,
                message="booting",
                hourly_price=settings.price,
            )
        return Instance(
            id=instance_id,
            state=InstanceState.RUNNING,
            host=f"10.0.0.{instance_id.removeprefix('i-')}",
            user="ubuntu",
            hourly_price=settings.price,
        )

    def terminate(self, instance_id: str, options: Any) -> None:
        del options
        self.terminated.append(instance_id)
        self.gone.add(instance_id)


class AgentHost:
    def __init__(self, runs_root: Path) -> None:
        registry = RunRegistry(Launcher(runs_root, runner=FAKE_RUNNER), grace_seconds=2)
        self.app = create_agent_app(registry, token=AGENT_TOKEN)

    def client(self) -> AgentClient:
        return AgentClient(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=self.app),
                base_url="http://agent",
                headers={"Authorization": f"Bearer {AGENT_TOKEN}"},
            )
        )

    def cancel(self, run_id: str) -> None:
        with TestClient(self.app, headers={"Authorization": f"Bearer {AGENT_TOKEN}"}) as agent:
            agent.post(f"/v1/runs/{run_id}/cancel")


class LocalConnector:
    kind = "local"

    def __init__(self, host: AgentHost) -> None:
        self._host = host

    async def connect(self) -> AgentClient:
        return self._host.client()

    async def close(self) -> None:
        pass


class FakeSsh:
    """An SSH login that asks to trust each new instance's host key, as a real one would."""

    kind = "ssh"

    def __init__(
        self, host: AgentHost, settings: SshSettings, known_hosts: Path, logins: list[SshSettings]
    ) -> None:
        self._host = host
        self._settings = settings
        self._known_hosts = known_hosts
        self._logins = logins

    async def connect(self) -> AgentClient:
        known = self._known_hosts.read_text("utf-8") if self._known_hosts.is_file() else ""
        if self._settings.host not in known:
            raise HostKeyUntrustedError(self._settings.host, FINGERPRINT)
        self._logins.append(self._settings)
        return self._host.client()

    async def trust(self, fingerprint: str) -> None:
        self._known_hosts.write_text(f"{self._settings.host} {fingerprint}\n", encoding="utf-8")

    async def close(self) -> None:
        pass


@dataclass
class Cloud:
    host: AgentHost
    folder: Path
    provider: FakeProvider = field(default_factory=FakeProvider)
    logins: list[SshSettings] = field(default_factory=list[SshSettings])
    connectors: dict[str, CloudConnector] = field(default_factory=dict[str, CloudConnector])

    def factory(self) -> CloudFactory:
        def make(
            name: str, settings: CloudSettings, token: str, ledger: InstanceLedger
        ) -> CloudConnector:
            del token
            if settings.provider != "fake":
                raise CloudTargetError(f"provider plugin {settings.provider!r} is not installed")

            def ssh(login: SshSettings, known_hosts: Path) -> AgentConnector:
                return FakeSsh(self.host, login, known_hosts, self.logins)

            connector = CloudConnector(
                name,
                settings,
                provider=self.provider,
                ledger=ledger,
                folder=self.folder / name,
                ssh=ssh,
                poll_interval=0.01,
            )
            self.connectors[name] = connector
            return connector

        return make


@pytest.fixture
def settings(tmp_path: Path, fake_runner_path: None, database_url: str | None) -> ServerSettings:
    del fake_runner_path
    return ServerSettings(
        token=TOKEN,
        data_dir=tmp_path / "server",
        runs_root=tmp_path / "runs",
        database_url=database_url,
    )


@pytest.fixture
def cloud(settings: ServerSettings) -> Cloud:
    return Cloud(AgentHost(settings.runs_root), settings.data_dir / "cloud")


def _client(settings: ServerSettings, cloud: Cloud) -> TestClient:
    app = create_app(settings, {"local": LocalConnector(cloud.host)}, cloud=cloud.factory())
    return TestClient(app, headers={"Authorization": f"Bearer {TOKEN}"})


@pytest.fixture
def client(settings: ServerSettings, cloud: Cloud) -> Iterator[TestClient]:
    with _client(settings, cloud) as test_client:
        yield test_client


@pytest.fixture
def cloud_spec(runnable_spec: SpecFactory) -> SpecFactory:
    def build(behaviour: str) -> dict[str, Any]:
        spec = runnable_spec(behaviour)
        spec["resources"]["target"] = TARGET
        return spec

    return build


def _add(client: TestClient, **settings: object) -> dict[str, Any]:
    cloud = {"provider": "fake", "options": {"instance_type": "gpu_8x"}, "work_dir": "/data/n"}
    response = client.post(
        "/api/v1/targets", json={"name": TARGET, "kind": "cloud", "cloud": cloud | settings}
    )
    assert response.status_code == 201, response.text
    return response.json()


def _target(client: TestClient) -> dict[str, Any]:
    return client.get(f"/api/v1/targets/{TARGET}").json()


def _submit(client: TestClient, spec: dict[str, Any]) -> dict[str, Any]:
    response = client.post("/api/v1/runs", json={"spec": spec})
    assert response.status_code == 201, response.text
    return response.json()


def _until(
    client: TestClient, path: str, check: Callable[[dict[str, Any]], bool], timeout: float = 20
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    body = client.get(path).json()
    while not check(body):
        if time.monotonic() > deadline:
            raise AssertionError(f"{path} never matched; last: {body}")
        time.sleep(0.05)
        body = client.get(path).json()
    return body


def _run(client: TestClient, run_id: str, *statuses: str) -> dict[str, Any]:
    return _until(client, f"/api/v1/runs/{run_id}", lambda run: run["status"] in statuses)


def _tend(client: TestClient) -> None:
    services = cast(Services, cast(FastAPI, client.app).state.services)
    assert client.portal is not None
    client.portal.call(services.runs.tend_instances)


def test_a_waiting_run_starts_an_instance_and_runs_on_it(
    client: TestClient, cloud: Cloud, cloud_spec: SpecFactory
) -> None:
    added = _add(client)
    assert added["state"] == "stopped"
    assert added["cloud_status"]["instance"] is None
    public_key = added["cloud_status"]["public_key"]
    assert public_key.startswith("ssh-ed25519 ")

    run = _submit(client, cloud_spec("succeed"))

    assert run["status"] == "queued"
    assert run["hold_reason"] == "starting a cloud instance on fake"
    assert _run(client, run["id"], "succeeded", "failed")["status"] == "succeeded"
    (request,) = cloud.provider.requests
    assert request.target == TARGET
    assert request.ssh_public_key == public_key
    assert request.options == FakeOptions(instance_type="gpu_8x")
    target = _target(client)
    assert target["state"] == "connected"
    instance = target["cloud_status"]["instance"]
    assert (instance["id"], instance["state"], instance["host"]) == ("i-1", "running", "10.0.0.1")
    assert instance["hourly_price"] == 1.25
    (login,) = cloud.logins
    assert (login.host, login.user, login.work_dir) == ("10.0.0.1", "ubuntu", "/data/n")
    assert str(login.identity_file).endswith("id_ed25519")
    assert FINGERPRINT in (cloud.folder / TARGET / "known_hosts").read_text("utf-8")


def test_an_idle_instance_stops_and_its_hours_are_counted(
    client: TestClient, cloud: Cloud, cloud_spec: SpecFactory
) -> None:
    _add(client, idle_minutes=5)
    run = _submit(client, cloud_spec("succeed"))
    _run(client, run["id"], "succeeded")

    _tend(client)
    assert cloud.provider.terminated == []
    connector = cloud.connectors[TARGET]
    assert connector.idle_since is not None
    connector.idle_since = datetime.now(UTC) - timedelta(minutes=6)
    _tend(client)

    assert cloud.provider.terminated == ["i-1"]
    target = _target(client)
    assert target["state"] == "stopped"
    assert target["cloud_status"]["instance"] is None
    assert target["cloud_status"]["hours_this_month"] > 0
    assert not (cloud.folder / TARGET / "known_hosts").exists()

    second = _submit(client, cloud_spec("succeed"))
    _run(client, second["id"], "succeeded")
    assert len(cloud.provider.requests) == 2
    assert _target(client)["cloud_status"]["instance"]["id"] == "i-2"


def test_a_lost_instance_fails_the_runs_on_it(
    client: TestClient, cloud: Cloud, cloud_spec: SpecFactory
) -> None:
    _add(client)
    run = _submit(client, cloud_spec("hang"))
    _run(client, run["id"], "running")

    cloud.provider.gone.add("i-1")
    client.post(f"/api/v1/targets/{TARGET}/connect")
    _until(client, f"/api/v1/targets/{TARGET}", lambda target: target["state"] == "stopped")
    _tend(client)

    failed = _run(client, run["id"], "failed")
    assert failed["error"] == "cloud instance i-1 ended: preempted"
    cloud.host.cancel(run["id"])


def test_runs_wait_once_the_monthly_hours_are_used(
    client: TestClient, cloud_spec: SpecFactory
) -> None:
    _add(client, max_hours_per_month=0.0004)
    first = _submit(client, cloud_spec("succeed"))
    _run(client, first["id"], "succeeded")
    deadline = time.monotonic() + 10
    while _target(client)["cloud_status"]["hours_this_month"] < 0.0005:
        assert time.monotonic() < deadline
        time.sleep(0.2)
        _tend(client)

    second = _submit(client, cloud_spec("succeed"))

    assert second["status"] == "queued"
    assert second["hold_reason"] == f"target {TARGET} has used its 0.0004 instance hours this month"


def test_an_instance_priced_above_the_limit_is_stopped(
    client: TestClient, cloud: Cloud, cloud_spec: SpecFactory
) -> None:
    _add(client, max_hourly_price=1.0)
    run = _submit(client, cloud_spec("succeed"))

    target = _until(
        client, f"/api/v1/targets/{TARGET}", lambda target: target["state"] == "stopped"
    )

    assert "above the target's limit of $1" in target["error"]
    assert cloud.provider.terminated == ["i-1"]
    held = _until(
        client,
        f"/api/v1/runs/{run['id']}",
        lambda run: run["hold_reason"] != ("starting a cloud instance on fake"),
    )
    assert "above the target's limit" in held["hold_reason"]
    assert len(cloud.provider.requests) == 1
    client.post(f"/api/v1/runs/{run['id']}/cancel")


def test_the_control_plane_reattaches_to_its_instance_after_a_restart(
    settings: ServerSettings, cloud: Cloud, cloud_spec: SpecFactory
) -> None:
    with _client(settings, cloud) as first:
        _add(first)
        run = _submit(first, cloud_spec("succeed"))
        _run(first, run["id"], "succeeded")

    with _client(settings, cloud) as second:
        target = _until(
            second, f"/api/v1/targets/{TARGET}", lambda target: target["state"] == "connected"
        )

    assert target["cloud_status"]["instance"]["id"] == "i-1"
    assert len(cloud.provider.requests) == 1


def test_an_instance_stops_on_request_once_its_runs_end(
    client: TestClient, cloud: Cloud, cloud_spec: SpecFactory
) -> None:
    _add(client)
    run = _submit(client, cloud_spec("hang"))
    _run(client, run["id"], "running")

    refused = client.post(f"/api/v1/targets/{TARGET}/terminate")
    client.post(f"/api/v1/runs/{run['id']}/cancel")
    _run(client, run["id"], "cancelled")
    stopped = client.post(f"/api/v1/targets/{TARGET}/terminate")

    assert refused.status_code == 409
    assert stopped.status_code == 200, stopped.text
    assert stopped.json()["state"] == "stopped"
    assert cloud.provider.terminated == ["i-1"]


def test_removing_a_cloud_target_stops_its_instance(
    client: TestClient, cloud: Cloud, cloud_spec: SpecFactory
) -> None:
    _add(client)
    run = _submit(client, cloud_spec("succeed"))
    _run(client, run["id"], "succeeded")

    response = client.delete(f"/api/v1/targets/{TARGET}")

    assert response.status_code == 204
    assert cloud.provider.terminated == ["i-1"]


@pytest.mark.parametrize(
    ("cloud_settings", "message"),
    [
        ({"provider": "absent"}, "'absent' is not installed"),
        ({"provider": "fake", "options": {"boots": -1}}, "invalid fake options: boots:"),
        ({"provider": "fake", "options": {"region": "x"}}, "region: Extra inputs"),
    ],
)
def test_cloud_targets_need_their_provider_and_valid_options(
    client: TestClient, cloud_settings: dict[str, Any], message: str
) -> None:
    response = client.post(
        "/api/v1/targets", json={"name": TARGET, "kind": "cloud", "cloud": cloud_settings}
    )

    assert response.status_code == 422
    assert message in response.json()["detail"]
    assert client.get(f"/api/v1/targets/{TARGET}").status_code == 404


def test_a_target_has_the_settings_of_its_kind(client: TestClient) -> None:
    response = client.post(
        "/api/v1/targets", json={"name": TARGET, "kind": "cloud", "ssh": {"host": "box"}}
    )
    assert response.status_code == 422
