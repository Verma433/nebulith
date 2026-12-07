import asyncio
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from nebulith.agent.api import create_app as create_agent_app
from nebulith.agent.launchers import Launcher
from nebulith.agent.registry import RunRegistry
from nebulith.server.agents import (
    AgentClient,
    AgentError,
    AgentUnavailableError,
    HostKeyChangedError,
    HostKeyUntrustedError,
)
from nebulith.server.app import create_app
from nebulith.server.connectors import AgentConnector
from nebulith.server.schemas import SshSettings, TargetState
from nebulith.server.settings import ServerSettings
from nebulith.server.targets import Targets

TOKEN = "server-token"
FAKE_RUNNER = "nebulith_fake_runner"
FINGERPRINT = "SHA256:fakefingerprintofthehostkey"
SSH = {"host": "gpu-box.lan", "port": 2222, "user": "trainer"}

SpecFactory = Callable[[str], dict[str, Any]]


class AgentHost:
    """An agent served in process, standing in for the one a connector would reach."""

    def __init__(self, runs_root: Path) -> None:
        registry = RunRegistry(Launcher(runs_root, runner=FAKE_RUNNER), grace_seconds=2)
        self.app = create_agent_app(registry, token="agent-token")

    def client(self) -> AgentClient:
        transport = httpx.ASGITransport(app=self.app)
        headers = {"Authorization": "Bearer agent-token"}
        return AgentClient(
            httpx.AsyncClient(transport=transport, base_url="http://agent", headers=headers)
        )


class LocalConnector:
    kind = "local"

    def __init__(self, host: AgentHost) -> None:
        self._host = host

    async def connect(self) -> AgentClient:
        return self._host.client()

    async def close(self) -> None:
        pass


class FakeSshConnector:
    kind = "ssh"

    def __init__(self, host: AgentHost, settings: SshSettings, *, trusted: set[str]) -> None:
        self._host = host
        self._settings = settings
        self._trusted = trusted

    async def connect(self) -> AgentClient:
        if self._settings.host == "unreachable.lan":
            raise AgentUnavailableError("could not connect to unreachable.lan")
        if self._settings.host not in self._trusted:
            raise HostKeyUntrustedError(self._settings.host, FINGERPRINT)
        return self._host.client()

    async def close(self) -> None:
        pass

    async def trust(self, fingerprint: str) -> None:
        if fingerprint != FINGERPRINT:
            raise HostKeyChangedError(f"the host key is now {FINGERPRINT}")
        self._trusted.add(self._settings.host)


class Factory:
    def __init__(self, host: AgentHost, trusted: set[str]) -> None:
        self.host = host
        self.trusted = trusted
        self.calls: list[tuple[str, SshSettings, str]] = []

    def __call__(self, name: str, settings: SshSettings, token: str) -> AgentConnector:
        self.calls.append((name, settings, token))
        return FakeSshConnector(self.host, settings, trusted=self.trusted)


@pytest.fixture
def settings(tmp_path: Path, fake_runner_path: None, database_url: str | None) -> ServerSettings:
    return ServerSettings(
        token=TOKEN,
        data_dir=tmp_path / "server",
        runs_root=tmp_path / "runs",
        database_url=database_url,
    )


@pytest.fixture
def host(settings: ServerSettings) -> AgentHost:
    return AgentHost(settings.runs_root)


@pytest.fixture
def factory(host: AgentHost) -> Factory:
    return Factory(host, trusted={SSH["host"]})


def _client(settings: ServerSettings, host: AgentHost, factory: Factory) -> TestClient:
    app = create_app(settings, {"local": LocalConnector(host)}, factory)
    return TestClient(app, headers={"Authorization": f"Bearer {TOKEN}"})


@pytest.fixture
def client(settings: ServerSettings, host: AgentHost, factory: Factory) -> Iterator[TestClient]:
    with _client(settings, host, factory) as test_client:
        yield test_client


def _add(client: TestClient, name: str = "gpu-box", **ssh: object) -> dict[str, Any]:
    response = client.post("/api/v1/targets", json={"name": name, "ssh": SSH | ssh})
    assert response.status_code == 201, response.text
    return response.json()


def _settle(client: TestClient, name: str, state: str, timeout: float = 10) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        target = client.get(f"/api/v1/targets/{name}").json()
        if target["state"] == state:
            return target
        time.sleep(0.05)
    raise AssertionError(f"target {name} never became {state}")


def test_an_added_target_connects_and_serves_requests(client: TestClient) -> None:
    added = _add(client)
    target = _settle(client, "gpu-box", "connected")
    listing = client.get("/api/v1/targets").json()
    files = client.get("/api/v1/targets/gpu-box/files")

    assert added["kind"] == "ssh"
    assert added["builtin"] is False
    assert target["connected"] is True
    assert target["ssh"] == {
        "host": "gpu-box.lan",
        "port": 2222,
        "user": "trainer",
        "identity_file": None,
        "python": None,
        "work_dir": "~/.nebulith",
        "keepalive_seconds": 30,
        "max_concurrent_runs": 1,
    }
    assert [item["name"] for item in listing] == ["local", "gpu-box"]
    assert files.status_code == 200


def test_target_names_and_settings_are_validated(client: TestClient) -> None:
    clash = client.post("/api/v1/targets", json={"name": "local", "ssh": SSH})
    bad_host = client.post("/api/v1/targets", json={"name": "x", "ssh": {"host": "a b; rm"}})
    bad_dir = client.post(
        "/api/v1/targets", json={"name": "x", "ssh": SSH | {"work_dir": "$(reboot)"}}
    )
    _add(client)
    duplicate = client.post("/api/v1/targets", json={"name": "gpu-box", "ssh": SSH})

    assert clash.status_code == 409
    assert bad_host.status_code == 422
    assert bad_dir.status_code == 422
    assert duplicate.status_code == 409


def test_an_unknown_host_key_waits_for_the_user(client: TestClient) -> None:
    _add(client, host="new-box.lan")
    untrusted = _settle(client, "gpu-box", "untrusted")
    unavailable = client.get("/api/v1/targets/gpu-box/hardware")
    wrong = client.post("/api/v1/targets/gpu-box/trust", json={"fingerprint": "SHA256:other"})
    trusted = client.post("/api/v1/targets/gpu-box/trust", json={"fingerprint": FINGERPRINT})
    connected = _settle(client, "gpu-box", "connected")

    assert untrusted["fingerprint"] == FINGERPRINT
    assert unavailable.status_code == 503
    assert wrong.status_code == 409
    assert trusted.status_code == 200
    assert connected["fingerprint"] is None


def test_a_built_in_target_has_no_host_key(client: TestClient) -> None:
    response = client.post("/api/v1/targets/local/trust", json={"fingerprint": FINGERPRINT})
    assert response.status_code == 409


def test_an_unreachable_target_is_offline_with_the_reason(client: TestClient) -> None:
    _add(client, host="unreachable.lan")
    target = _settle(client, "gpu-box", "offline")

    assert target["connected"] is False
    assert "could not connect" in target["error"]


def test_editing_keeps_the_target_token(client: TestClient, factory: Factory) -> None:
    _add(client, host="unreachable.lan")
    response = client.put("/api/v1/targets/gpu-box", json={"ssh": SSH | {"port": 22}})
    _settle(client, "gpu-box", "connected")
    builtin = client.put("/api/v1/targets/local", json={"ssh": SSH})

    assert response.json()["ssh"]["port"] == 22
    assert factory.calls[0][2] == factory.calls[1][2]
    assert builtin.status_code == 409


def test_targets_and_their_tokens_survive_a_restart(
    settings: ServerSettings, host: AgentHost, factory: Factory
) -> None:
    with _client(settings, host, factory) as first:
        _add(first)
    with _client(settings, host, factory) as second:
        target = _settle(second, "gpu-box", "connected")

    assert target["ssh"]["host"] == "gpu-box.lan"
    assert factory.calls[0][2] == factory.calls[1][2]


def test_removing_a_target(client: TestClient, runnable_spec: SpecFactory) -> None:
    _add(client)
    _settle(client, "gpu-box", "connected")
    run = client.post("/api/v1/runs", json={"spec": runnable_spec("hang"), "target": "gpu-box"})
    busy = client.delete("/api/v1/targets/gpu-box")
    client.post(f"/api/v1/runs/{run.json()['id']}/cancel")
    deadline = time.monotonic() + 30
    while client.get(f"/api/v1/runs/{run.json()['id']}").json()["status"] != "cancelled":
        assert time.monotonic() < deadline
        time.sleep(0.1)
    removed = client.delete("/api/v1/targets/gpu-box")

    assert run.status_code == 201
    assert busy.status_code == 409
    assert removed.status_code == 204
    assert client.get("/api/v1/targets/gpu-box").status_code == 404
    assert client.delete("/api/v1/targets/local").status_code == 409
    assert client.delete("/api/v1/targets/nowhere").status_code == 404


class FlakyConnector:
    kind = "ssh"

    def __init__(self, host: AgentHost) -> None:
        self._host = host
        self.connects = 0
        self.broken = False

    async def connect(self) -> AgentClient:
        self.connects += 1
        if self.broken:
            self.broken = False
            return AgentClient(httpx.AsyncClient(base_url="http://127.0.0.1:9"))
        return self._host.client()

    async def close(self) -> None:
        pass


def test_a_target_reconnects_when_its_agent_stops_answering(host: AgentHost) -> None:
    async def scenario() -> None:
        connector = FlakyConnector(host)
        connector.broken = True
        targets = Targets({"box": connector}, health_interval=0.01)
        await targets.start()
        try:
            assert targets.get("box").state is TargetState.CONNECTED
            deadline = time.monotonic() + 10
            while connector.connects < 2 or targets.get("box").state is not TargetState.CONNECTED:
                assert time.monotonic() < deadline
                await asyncio.sleep(0.01)
            await targets.client("box").info()
        finally:
            await targets.close()

    asyncio.run(scenario())


def test_a_changed_host_key_stops_reconnecting(host: AgentHost) -> None:
    class Changed:
        kind = "ssh"
        connects = 0

        async def connect(self) -> AgentClient:
            self.connects += 1
            raise HostKeyChangedError("the host key changed; connecting is refused")

        async def close(self) -> None:
            pass

    async def scenario() -> int:
        connector = Changed()
        targets = Targets({"box": connector}, health_interval=0.01)
        await targets.start()
        await asyncio.sleep(1.5)
        described = targets.get("box")
        await targets.close()
        assert described.state is TargetState.OFFLINE
        assert described.error is not None
        assert "refused" in described.error
        return connector.connects

    assert asyncio.run(scenario()) == 1


def test_failures_are_reported_as_agent_errors() -> None:
    assert issubclass(HostKeyUntrustedError, AgentError)
    assert issubclass(HostKeyChangedError, AgentError)
