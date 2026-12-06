import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from nebulith.agent.api import create_app as create_agent_app
from nebulith.agent.launchers import LocalLauncher
from nebulith.agent.registry import RunRegistry
from nebulith.server.agents import AgentClient, AgentError
from nebulith.server.app import create_app
from nebulith.server.settings import ServerSettings
from nebulith.spec import dumps_spec, parse_spec

TOKEN = "server-token"
AGENT_TOKEN = "agent-token"
FAKE_RUNNER = "nebulith_fake_runner"
STREAM_PROTOCOLS = ["nebulith.v1", f"bearer.{TOKEN}"]

SpecFactory = Callable[[str], dict[str, Any]]


class InProcessConnector:
    kind = "local"

    def __init__(self, runs_root: Path) -> None:
        registry = RunRegistry(LocalLauncher(runs_root, runner=FAKE_RUNNER), grace_seconds=2)
        self._app = create_agent_app(registry, token=AGENT_TOKEN)

    async def connect(self) -> AgentClient:
        transport = httpx.ASGITransport(app=self._app)
        headers = {"Authorization": f"Bearer {AGENT_TOKEN}"}
        return AgentClient(
            httpx.AsyncClient(transport=transport, base_url="http://agent", headers=headers)
        )

    async def close(self) -> None:
        pass


class OfflineConnector:
    kind = "local"

    async def connect(self) -> AgentClient:
        raise AgentError("agent failed to start")

    async def close(self) -> None:
        pass


@pytest.fixture
def settings(tmp_path: Path, fake_runner_path: None) -> ServerSettings:
    return ServerSettings(token=TOKEN, data_dir=tmp_path / "server", runs_root=tmp_path / "runs")


@pytest.fixture
def connector(settings: ServerSettings) -> InProcessConnector:
    return InProcessConnector(settings.runs_root)


def _client(settings: ServerSettings, connector: Any) -> TestClient:
    app = create_app(settings, {"local": connector})
    return TestClient(app, headers={"Authorization": f"Bearer {TOKEN}"})


@pytest.fixture
def client(settings: ServerSettings, connector: InProcessConnector) -> Iterator[TestClient]:
    with _client(settings, connector) as test_client:
        yield test_client


def _submit(client: TestClient, spec: dict[str, Any] | str) -> dict[str, Any]:
    response = client.post("/api/v1/runs", json={"spec": spec})
    assert response.status_code == 201, response.text
    return response.json()


def _wait(
    client: TestClient, run_id: str, statuses: set[str], timeout: float = 30
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        run = client.get(f"/api/v1/runs/{run_id}").json()
        if run["status"] in statuses:
            return run
        time.sleep(0.1)
    raise AssertionError(f"run {run_id} never reached {statuses}")


def _stream(client: TestClient, run_id: str) -> list[dict[str, Any]]:
    messages = []
    path = f"/api/v1/runs/{run_id}/events/stream"
    with client.websocket_connect(path, subprotocols=STREAM_PROTOCOLS) as websocket:
        while not messages or messages[-1]["type"] != "end":
            messages.append(websocket.receive_json())
    return messages


def test_health_is_public_and_the_rest_needs_the_token(client: TestClient) -> None:
    assert client.get("/api/v1/health", headers={"Authorization": ""}).json()["status"] == "ok"
    assert client.get("/api/v1/runs", headers={"Authorization": "Bearer nope"}).status_code == 401


def test_spec_schema_and_validation(client: TestClient, runnable_spec: SpecFactory) -> None:
    spec = runnable_spec("succeed")

    schema = client.get("/api/v1/specs/schema").json()
    valid = client.post("/api/v1/specs/validate", json={"spec": spec}).json()
    from_yaml = client.post(
        "/api/v1/specs/validate", json={"spec": dumps_spec(parse_spec(spec))}
    ).json()
    invalid = client.post("/api/v1/specs/validate", json={"spec": spec | {"extra": 1}}).json()

    assert "properties" in schema
    assert valid == {"valid": True, "issues": []}
    assert from_yaml["valid"] is True
    assert invalid["valid"] is False
    assert invalid["issues"][0]["path"] == "extra"


def test_targets_report_connection(client: TestClient) -> None:
    assert client.get("/api/v1/targets").json() == [
        {"name": "local", "kind": "local", "connected": True, "error": None}
    ]


def test_run_is_ingested_and_stored(client: TestClient, runnable_spec: SpecFactory) -> None:
    submitted = _submit(client, runnable_spec("succeed"))

    run = _wait(client, submitted["id"], {"succeeded"})
    events = client.get(f"/api/v1/runs/{submitted['id']}/events").json()

    assert submitted["status"] in {"provisioning", "running", "succeeded"}
    assert submitted["name"] == "succeed"
    assert (run["step"], run["max_steps"], run["last_seq"]) == (3, 3, 6)
    assert run["started_at"] is not None
    assert "kind: TrainingJob" in run["spec"]
    assert [event["seq"] for event in events] == list(range(1, 7))
    assert [item["id"] for item in client.get("/api/v1/runs").json()] == [submitted["id"]]


def test_stream_replays_a_finished_run(client: TestClient, runnable_spec: SpecFactory) -> None:
    run_id = _submit(client, runnable_spec("succeed"))["id"]
    _wait(client, run_id, {"succeeded"})

    messages = _stream(client, run_id)

    assert [message["type"] for message in messages] == ["update", "end"]
    assert [event["seq"] for event in messages[0]["events"]] == list(range(1, 7))
    assert messages[-1]["run"]["status"] == "succeeded"


def test_stream_follows_a_live_run_until_cancelled(
    client: TestClient, runnable_spec: SpecFactory
) -> None:
    run_id = _submit(client, runnable_spec("hang"))["id"]
    _wait(client, run_id, {"running"})
    path = f"/api/v1/runs/{run_id}/events/stream"

    with client.websocket_connect(path, subprotocols=STREAM_PROTOCOLS) as websocket:
        first = websocket.receive_json()
        client.post(f"/api/v1/runs/{run_id}/cancel")
        messages = [first]
        while messages[-1]["type"] != "end":
            messages.append(websocket.receive_json())

    seqs = [event["seq"] for message in messages for event in message.get("events", [])]
    assert seqs == list(range(1, len(seqs) + 1))
    assert messages[-1]["run"]["status"] == "cancelled"


def test_stream_requires_the_token(client: TestClient, runnable_spec: SpecFactory) -> None:
    run_id = _submit(client, runnable_spec("succeed"))["id"]

    with (
        pytest.raises(WebSocketDisconnect) as rejected,
        client.websocket_connect(
            f"/api/v1/runs/{run_id}/events/stream", headers={"Authorization": "Bearer wrong"}
        ) as ws,
    ):
        ws.receive_json()

    assert rejected.value.code == 1008


def test_rejected_specs_leave_no_run(client: TestClient, runnable_spec: SpecFactory) -> None:
    relative = runnable_spec("succeed")
    relative["data"]["train"][0]["path"] = "train.jsonl"

    agent_rejection = client.post("/api/v1/runs", json={"spec": relative})
    local_rejection = client.post("/api/v1/runs", json={"spec": {"kind": "TrainingJob"}})

    assert agent_rejection.status_code == 422
    assert agent_rejection.json()["detail"][0]["code"] == "relative_path"
    assert local_rejection.status_code == 422
    assert client.get("/api/v1/runs").json() == []


def test_unknown_resources(client: TestClient, runnable_spec: SpecFactory) -> None:
    payload = {"spec": runnable_spec("succeed"), "target": "cluster"}

    assert client.post("/api/v1/runs", json=payload).status_code == 404
    assert client.get("/api/v1/runs/missing").status_code == 404
    assert client.get("/api/v1/runs/bad$id").status_code == 422


def test_logs_come_from_the_target(
    client: TestClient, runnable_spec: SpecFactory, settings: ServerSettings
) -> None:
    run_id = _submit(client, runnable_spec("succeed"))["id"]
    _wait(client, run_id, {"succeeded"})
    log = settings.runs_root / run_id / "logs" / "runner.log"
    log.write_bytes(b"first\nsecond\n")

    tail = client.get(f"/api/v1/runs/{run_id}/logs", params={"tail_bytes": 7}).json()

    assert tail == {"text": "second\n", "size": 13}


def test_monitoring_resumes_after_restart(
    settings: ServerSettings, connector: InProcessConnector, runnable_spec: SpecFactory
) -> None:
    with _client(settings, connector) as first:
        run_id = _submit(first, runnable_spec("hang"))["id"]
        _wait(first, run_id, {"running"})

    with _client(settings, connector) as second:
        assert second.get(f"/api/v1/runs/{run_id}").json()["status"] == "running"
        second.post(f"/api/v1/runs/{run_id}/cancel")
        run = _wait(second, run_id, {"cancelled"})

    assert run["finished_at"] is not None


def test_offline_target_is_reported(settings: ServerSettings, runnable_spec: SpecFactory) -> None:
    with _client(settings, OfflineConnector()) as client:
        targets = client.get("/api/v1/targets").json()
        response = client.post("/api/v1/runs", json={"spec": runnable_spec("succeed")})

    assert targets[0]["connected"] is False
    assert targets[0]["error"] == "agent failed to start"
    assert response.status_code == 503


def test_hardware_and_estimate_are_typed(
    client: TestClient, runnable_spec: SpecFactory, tmp_path: Path
) -> None:
    spec = runnable_spec("succeed") | {
        "model": {
            "source": "config",
            "dtype": "float32",
            "config": {
                "model_type": "llama",
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "vocab_size": 1000,
            },
        },
        "tokenizer": {"path": str(tmp_path / "tokenizer")},
        "data": {
            "schema": "text",
            "train": [{"path": str(tmp_path / "train.jsonl"), "format": "jsonl"}],
        },
        "training": {"objective": "pretrain", "adapter": {"type": "none"}},
    }

    hardware = client.get("/api/v1/targets/local/hardware").json()
    response = client.post("/api/v1/targets/local/estimate", json={"spec": spec})
    estimate = response.json()

    assert response.status_code == 200, response.text
    assert hardware["cpu"]["logical_cores"] > 0
    assert estimate["estimate"]["per_device_bytes"] > estimate["estimate"]["weights_bytes"] > 0
    assert all({"code", "level", "message", "changes"} <= set(item) for item in estimate["advice"])
