import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from nebulith.agent.api import create_app
from nebulith.agent.launchers import Launcher
from nebulith.agent.registry import RunRegistry
from nebulith.events import RunStatus
from nebulith.protocol import AgentRun, EventPage, InstalledPlugin

TOKEN = "test-token"
FAKE_RUNNER = "nebulith_fake_runner"


@pytest.fixture
def client(
    tmp_path: Path, fake_runner_path: None, example_plugins: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[TestClient]:
    del fake_runner_path, example_plugins
    monkeypatch.setattr("nebulith.agent.launchers.plugin.POLL_CACHE_SECONDS", 0.0)
    registry = RunRegistry(Launcher(tmp_path / "runs", runner=FAKE_RUNNER), grace_seconds=2)
    app = create_app(registry, token=TOKEN)
    with TestClient(app, headers={"Authorization": f"Bearer {TOKEN}"}) as test_client:
        yield test_client


def test_the_agent_lists_its_plugins(client: TestClient) -> None:
    response = client.get("/v1/plugins")

    plugins = [InstalledPlugin.model_validate(item) for item in response.json()]
    names = {(plugin.group, plugin.name) for plugin in plugins}
    assert {("nebulith.engines", "torchtitan"), ("nebulith.schedulers", "background")} <= names


def test_a_missing_scheduler_plugin_is_refused(
    client: TestClient, runnable_spec: Callable[[str], dict[str, Any]]
) -> None:
    spec = runnable_spec("scheduled")
    spec["resources"]["scheduler"] = {"type": "plugin", "plugin": "absent"}

    response = client.post("/v1/runs", json={"run_id": "run-absent", "spec": spec})

    assert response.status_code == 422
    assert response.json()["detail"][0]["path"] == "resources.scheduler.plugin"


def test_a_scheduler_plugin_runs_the_job(
    client: TestClient, runnable_spec: Callable[[str], dict[str, Any]]
) -> None:
    spec = runnable_spec("scheduled")
    spec["resources"]["scheduler"] = {"type": "plugin", "plugin": "background"}

    response = client.post("/v1/runs", json={"run_id": "run-scheduled", "spec": spec})
    assert response.status_code == 202, response.text
    run = AgentRun.model_validate(response.json())

    deadline = time.monotonic() + 60
    page = EventPage.model_validate(client.get(f"/v1/runs/{run.id}/events").json())
    while not page.state.terminal and time.monotonic() < deadline:
        page = EventPage.model_validate(
            client.get(f"/v1/runs/{run.id}/events", params={"wait": 5}).json()
        )
    assert page.state.status is RunStatus.SUCCEEDED
    record = Path(run.directory) / "slurm.json"
    assert '"plugin": "background"' in record.read_text(encoding="utf-8")
