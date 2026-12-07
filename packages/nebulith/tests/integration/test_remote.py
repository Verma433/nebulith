import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from nebulith.server.app import create_app
from nebulith.server.settings import ServerSettings

pytestmark = pytest.mark.remote

TOKEN = "server-token"
BOOTSTRAP_TIMEOUT = 900


def _client(settings: ServerSettings) -> TestClient:
    app = create_app(settings, connectors={})
    return TestClient(app, headers={"Authorization": f"Bearer {TOKEN}"})


def _settle(client: TestClient, states: set[str], timeout: float) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    target: dict[str, Any] = {}
    while time.monotonic() < deadline:
        target = client.get("/api/v1/targets/remote").json()
        if target["state"] in states:
            return target
        time.sleep(0.5)
    raise AssertionError(f"target never reached {states}: {target}")


def _agent_pid(shell: Callable[[str], list[str]], home: str) -> str:
    completed = subprocess.run(  # noqa: S603
        shell(f'cat "{home}/.nebulith/agent.ready.json"'), capture_output=True, check=True
    )
    return completed.stdout.decode().split('"pid":')[1].strip(" }\n")


def test_a_remote_target_is_bootstrapped_tunnelled_and_reused(
    tmp_path: Path,
    remote_home: tuple[Callable[[str], list[str]], str],
    ssh_server: Callable[..., Any],
) -> None:
    shell, home = remote_home
    server = ssh_server(shell)
    settings = ServerSettings(token=TOKEN, data_dir=tmp_path / "server", runs_root=tmp_path / "r")
    ssh = {"host": "127.0.0.1", "port": server.port}

    with _client(settings) as client:
        added = client.post("/api/v1/targets", json={"name": "remote", "ssh": ssh})
        untrusted = _settle(client, {"untrusted"}, 60)
        client.post("/api/v1/targets/remote/trust", json={"fingerprint": untrusted["fingerprint"]})
        connected = _settle(client, {"connected", "offline"}, BOOTSTRAP_TIMEOUT)
        assert connected["state"] == "connected", connected["error"]
        hardware = client.get("/api/v1/targets/remote/hardware").json()
        files = client.get("/api/v1/targets/remote/files", params={"path": f"{home}/.nebulith"})
        engine = client.get("/api/v1/targets/remote/engine").json()
        first_pid = _agent_pid(shell, home)

    with _client(settings) as client:
        reconnected = _settle(client, {"connected", "offline"}, 120)
        second_pid = _agent_pid(shell, home)
        removed = client.delete("/api/v1/targets/remote")
        alive = subprocess.run(shell(f"kill -0 {second_pid}"), check=False)  # noqa: S603

    assert added.status_code == 201
    assert untrusted["fingerprint"] == server.fingerprint
    assert hardware["os"] == "Linux"
    names = {entry["name"] for entry in files.json()["entries"]}
    assert {"agent", "runs", "agent.token", "agent.ready.json"} <= names
    assert engine["ready"] is False
    assert reconnected["state"] == "connected", reconnected["error"]
    assert first_pid == second_pid
    assert removed.status_code == 204
    assert alive.returncode != 0
