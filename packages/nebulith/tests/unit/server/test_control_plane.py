import hashlib
import io
import json
import sys
import time
import zipfile
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import replace
from email.message import EmailMessage
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from nebulith_fake_runner import ARTIFACT_BYTES, CHECKPOINT_BYTES
from starlette.websockets import WebSocketDisconnect

from nebulith.agent.api import create_app as create_agent_app
from nebulith.agent.engine import EngineInstaller
from nebulith.agent.launchers import Launcher
from nebulith.agent.registry import RunRegistry
from nebulith.playground import Playground
from nebulith.protocol import ChunkType, GenerationChunk, GenerationRequest
from nebulith.server import notifications
from nebulith.server.agents import AgentClient, AgentError
from nebulith.server.app import create_app
from nebulith.server.notifications import SmtpSettings
from nebulith.server.settings import ServerSettings
from nebulith.spec import dumps_spec, parse_spec, read_yaml

TOKEN = "server-token"
AGENT_TOKEN = "agent-token"
FAKE_RUNNER = "nebulith_fake_runner"
STREAM_PROTOCOLS = ["nebulith.v1", f"bearer.{TOKEN}"]

SpecFactory = Callable[[str], dict[str, Any]]


class InProcessConnector:
    kind = "local"

    def __init__(self, runs_root: Path, install: str = "print('installed')") -> None:
        registry = RunRegistry(Launcher(runs_root, runner=FAKE_RUNNER), grace_seconds=2)
        installer = EngineInstaller(
            runs_root, command=lambda _variant: [sys.executable, "-c", install]
        )
        self._app = create_agent_app(
            registry, token=AGENT_TOKEN, playground=EchoPlayground(), installer=installer
        )

    async def connect(self) -> AgentClient:
        transport = httpx.ASGITransport(app=self._app)
        headers = {"Authorization": f"Bearer {AGENT_TOKEN}"}
        return AgentClient(
            httpx.AsyncClient(transport=transport, base_url="http://agent", headers=headers)
        )

    async def close(self) -> None:
        pass


class EchoPlayground(Playground):
    async def generate(
        self,
        spec: dict[str, Any],
        weights: str | None,
        *,
        adapter: bool,
        request: GenerationRequest,
    ) -> AsyncIterator[GenerationChunk]:
        yield GenerationChunk(type=ChunkType.STARTED, prompt_tokens=len(request.messages))
        model = weights or spec["model"]["id"]
        yield GenerationChunk(type=ChunkType.TEXT, text=f"{model}: {request.messages[-1].content}")
        yield GenerationChunk(type=ChunkType.DONE, completion_tokens=1)


class OfflineConnector:
    kind = "local"

    async def connect(self) -> AgentClient:
        raise AgentError("agent failed to start")

    async def close(self) -> None:
        pass


@pytest.fixture
def settings(tmp_path: Path, fake_runner_path: None, database_url: str | None) -> ServerSettings:
    return ServerSettings(
        token=TOKEN,
        data_dir=tmp_path / "server",
        runs_root=tmp_path / "runs",
        database_url=database_url,
    )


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
        {
            "name": "local",
            "kind": "local",
            "connected": True,
            "state": "connected",
            "error": None,
            "fingerprint": None,
            "builtin": True,
            "ssh": None,
            "cloud": None,
            "cloud_status": None,
            "access": {"groups": [], "roots": []},
        }
    ]


def test_run_is_ingested_and_stored(client: TestClient, runnable_spec: SpecFactory) -> None:
    submitted = _submit(client, runnable_spec("succeed"))

    run = _wait(client, submitted["id"], {"succeeded"})
    events = client.get(f"/api/v1/runs/{submitted['id']}/events").json()

    assert submitted["status"] in {"provisioning", "running", "succeeded"}
    assert submitted["name"] == "succeed"
    assert (run["step"], run["max_steps"], run["last_seq"]) == (3, 3, 7)
    assert run["started_at"] is not None
    assert "kind: TrainingJob" in run["spec"]
    assert [event["seq"] for event in events] == list(range(1, 8))
    assert [item["id"] for item in client.get("/api/v1/runs").json()] == [submitted["id"]]


def test_stream_replays_a_finished_run(client: TestClient, runnable_spec: SpecFactory) -> None:
    run_id = _submit(client, runnable_spec("succeed"))["id"]
    _wait(client, run_id, {"succeeded"})

    messages = _stream(client, run_id)

    assert [message["type"] for message in messages] == ["update", "end"]
    assert [event["seq"] for event in messages[0]["events"]] == list(range(1, 8))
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


def test_engine_status_and_install_go_through_the_target(client: TestClient) -> None:
    status = client.get("/api/v1/targets/local/engine")
    install = client.post("/api/v1/targets/local/engine/install", json={"variant": "cpu"})

    assert status.status_code == 200, status.text
    assert "torch" in status.json()["packages"]
    assert install.status_code == 202, install.text
    assert install.json()["variant"] == "cpu"


def test_inspection_is_forwarded_to_the_target(client: TestClient, tmp_path: Path) -> None:
    data = tmp_path / "data.jsonl"
    data.write_text(json.dumps({"prompt": "a", "completion": "b"}) + "\n", encoding="utf-8")

    listing = client.get("/api/v1/targets/local/files", params={"path": str(tmp_path)})
    report = client.post(
        "/api/v1/targets/local/datasets/inspect",
        json={"source": {"path": str(data), "format": "jsonl"}, "preview_rows": 1},
    )
    model = client.post(
        "/api/v1/targets/local/models/inspect",
        json={
            "model": {
                "source": "config",
                "config": {
                    "model_type": "llama",
                    "hidden_size": 8,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 2,
                    "vocab_size": 10,
                },
            }
        },
    )
    unknown = client.get("/api/v1/targets/cluster/files")

    assert listing.json()["path"] == str(tmp_path)
    assert report.json()["schema"] == "prompt_completion"
    assert report.json()["samples"][0]["views"][0]["segments"][1]["text"] == "b"
    assert model.json()["parameters"] > 0
    assert unknown.status_code == 404


def test_restart_creates_a_linked_run(client: TestClient, runnable_spec: SpecFactory) -> None:
    parent = _submit(client, runnable_spec("succeed"))
    _wait(client, parent["id"], {"succeeded"})

    response = client.post(f"/api/v1/runs/{parent['id']}/restart")
    child = _wait(client, response.json()["id"], {"succeeded"})

    assert response.status_code == 201
    assert child["parent"] == {"id": parent["id"], "relation": "restart", "checkpoint": None}
    assert child["spec"] == client.get(f"/api/v1/runs/{parent['id']}").json()["spec"]
    assert client.get(f"/api/v1/runs/{parent['id']}").json()["parent"] is None


def test_only_stopped_runs_restart(client: TestClient, runnable_spec: SpecFactory) -> None:
    run_id = _submit(client, runnable_spec("hang"))["id"]
    _wait(client, run_id, {"running"})

    response = client.post(f"/api/v1/runs/{run_id}/restart")
    client.post(f"/api/v1/runs/{run_id}/cancel")

    assert response.status_code == 409
    _wait(client, run_id, {"cancelled"})


def test_pause_resume_and_resume_from_a_checkpoint(
    client: TestClient, runnable_spec: SpecFactory
) -> None:
    run_id = _submit(client, runnable_spec("pausable"))["id"]
    _wait(client, run_id, {"running"})

    assert client.post(f"/api/v1/runs/{run_id}/pause").status_code == 200
    _wait(client, run_id, {"paused"})
    checkpoints = client.get(f"/api/v1/runs/{run_id}/checkpoints").json()
    deadline = time.monotonic() + 30
    while (resumed := client.post(f"/api/v1/runs/{run_id}/resume")).status_code == 409:
        assert time.monotonic() < deadline, resumed.text
        time.sleep(0.1)
    finished = _wait(client, run_id, {"succeeded"})
    linked = client.post(
        "/api/v1/runs",
        json={
            "spec": runnable_spec("succeed"),
            "parent": {"id": run_id, "relation": "resume", "checkpoint": checkpoints[0]["path"]},
        },
    ).json()

    types = [event["type"] for event in client.get(f"/api/v1/runs/{run_id}/events").json()]
    assert resumed.status_code == 200
    assert resumed.json()["status"] == "running"
    assert types.count("run.paused") == types.count("run.resumed") == 1
    assert finished["step"] == checkpoints[0]["step"] + 3
    assert linked["parent"]["checkpoint"] == checkpoints[0]["path"]


def test_a_linked_run_needs_an_existing_parent(
    client: TestClient, runnable_spec: SpecFactory
) -> None:
    response = client.post(
        "/api/v1/runs",
        json={"spec": runnable_spec("succeed"), "parent": {"id": "nope", "relation": "rerun"}},
    )

    assert response.status_code == 404
    assert client.get("/api/v1/runs").json() == []


def test_generation_streams_from_the_target(client: TestClient, runnable_spec: SpecFactory) -> None:
    run_id = _submit(client, runnable_spec("succeed"))["id"]
    _wait(client, run_id, {"succeeded"})
    body = {"messages": [{"role": "user", "content": "hello"}]}

    response = client.post(f"/api/v1/runs/{run_id}/generate", json=body)
    missing = client.post(
        f"/api/v1/runs/{run_id}/generate", json=body | {"checkpoint": "/not/a/checkpoint"}
    )

    chunks = [json.loads(line) for line in response.text.splitlines()]
    assert response.headers["content-type"].startswith("application/x-ndjson")
    assert [chunk["type"] for chunk in chunks] == ["started", "text", "done"]
    assert chunks[1]["text"] == "org/model: hello"
    assert missing.status_code == 404
    assert "not a retained checkpoint" in missing.json()["detail"]


def _train_file(tmp_path: Path, text: str = '{"messages": []}\n') -> str:
    (tmp_path / "train.jsonl").write_bytes(text.encode())
    return hashlib.sha256(text.encode()).hexdigest()


def test_runs_join_the_project_named_in_their_spec(
    client: TestClient, runnable_spec: SpecFactory, tmp_path: Path
) -> None:
    digest = _train_file(tmp_path)
    spec = runnable_spec("succeed")
    spec["metadata"]["project"] = "alpha"

    run = _submit(client, spec)
    _wait(client, run["id"], {"succeeded"})
    projects = client.get("/api/v1/projects").json()
    detail = client.get("/api/v1/projects/alpha").json()

    assert run["project"] == "alpha"
    assert [(p["name"], p["runs"], p["active_runs"]) for p in projects] == [("alpha", 1, 0)]
    assert detail["datasets"][0]["sha256"] == digest
    assert detail["datasets"][0]["runs"] == [run["id"]]
    assert [r["id"] for r in client.get("/api/v1/runs?project=alpha").json()] == [run["id"]]
    assert client.get("/api/v1/runs?project=beta").json() == []
    assert client.delete("/api/v1/projects/alpha").status_code == 409


def test_projects_are_created_described_and_deleted(client: TestClient) -> None:
    created = client.post("/api/v1/projects", json={"name": "beta", "description": "first"})
    duplicate = client.post("/api/v1/projects", json={"name": "beta"})
    invalid = client.post("/api/v1/projects", json={"name": "Not Valid"})
    updated = client.patch("/api/v1/projects/beta", json={"description": "second"})
    deleted = client.delete("/api/v1/projects/beta")

    assert created.status_code == 201
    assert duplicate.status_code == 409
    assert invalid.status_code == 422
    assert updated.json()["description"] == "second"
    assert deleted.status_code == 204
    assert client.get("/api/v1/projects/beta").status_code == 404


def test_presets_store_specs_by_scope(client: TestClient, runnable_spec: SpecFactory) -> None:
    client.post("/api/v1/projects", json={"name": "gamma"})
    shared = client.post("/api/v1/presets", json={"name": "Base", "spec": runnable_spec("a")})
    draft = client.post(
        "/api/v1/presets",
        json={"name": "Draft", "project": "gamma", "spec": "metadata:\n  name: draft\n"},
    )
    same_name_other_scope = client.post(
        "/api/v1/presets", json={"name": "Base", "project": "gamma", "spec": runnable_spec("b")}
    )
    clash = client.post("/api/v1/presets", json={"name": "Base", "spec": runnable_spec("c")})
    broken = client.post("/api/v1/presets", json={"name": "Broken", "spec": "metadata: ["})
    unknown = client.post(
        "/api/v1/presets", json={"name": "X", "project": "missing", "spec": runnable_spec("d")}
    )

    assert shared.status_code == 201
    assert shared.json()["valid"] is True
    assert "name: a" in shared.json()["spec"]
    assert draft.json()["valid"] is False
    assert draft.json()["spec"] == "metadata:\n  name: draft\n"
    assert same_name_other_scope.status_code == 201
    assert clash.status_code == 409
    assert broken.status_code == 422
    assert unknown.status_code == 404
    assert len(client.get("/api/v1/presets").json()) == 3
    assert {p["name"] for p in client.get("/api/v1/presets?project=gamma").json()} == {
        "Draft",
        "Base",
    }
    assert client.get("/api/v1/projects/gamma").json()["presets"] == 2

    preset_id = shared.json()["id"]
    renamed = client.put(
        f"/api/v1/presets/{preset_id}",
        json={"name": "Renamed", "description": "notes", "spec": runnable_spec("a")},
    )
    assert renamed.json()["name"] == "Renamed"
    assert renamed.json()["description"] == "notes"
    assert client.delete(f"/api/v1/presets/{preset_id}").status_code == 204
    assert client.get(f"/api/v1/presets/{preset_id}").status_code == 404


def test_reproduce_pins_the_recorded_data_and_model(
    client: TestClient, runnable_spec: SpecFactory, tmp_path: Path
) -> None:
    digest = _train_file(tmp_path)
    original = _submit(client, runnable_spec("succeed"))
    _wait(client, original["id"], {"succeeded"})

    provenance = client.get(f"/api/v1/runs/{original['id']}/provenance").json()
    response = client.post(f"/api/v1/runs/{original['id']}/reproduce")
    copy = response.json()
    spec = client.get(f"/api/v1/runs/{copy['id']}").json()["spec"]

    assert provenance["datasets"][0]["sha256"] == digest
    assert response.status_code == 201
    assert copy["parent"] == {"id": original["id"], "relation": "reproduce", "checkpoint": None}
    assert f"sha256: {digest}" in spec
    assert f"revision: {provenance['model']['commit']}" in spec
    _wait(client, copy["id"], {"succeeded"})

    _train_file(tmp_path, '{"messages": [{"role": "user", "content": "changed"}]}\n')
    changed = client.post(f"/api/v1/runs/{original['id']}/reproduce").json()
    failed = _wait(client, changed["id"], {"failed"})
    assert "changed" in failed["error"]


def test_reproduce_needs_a_stopped_run_with_provenance(
    client: TestClient, runnable_spec: SpecFactory
) -> None:
    crashed = _submit(client, runnable_spec("crash"))
    _wait(client, crashed["id"], {"failed"})
    hanging = _submit(client, runnable_spec("hang"))

    assert client.get(f"/api/v1/runs/{crashed['id']}/provenance").status_code == 404
    assert client.post(f"/api/v1/runs/{crashed['id']}/reproduce").status_code == 409
    assert client.post(f"/api/v1/runs/{hanging['id']}/reproduce").status_code == 409
    client.post(f"/api/v1/runs/{hanging['id']}/cancel")


def test_the_submitted_target_is_the_one_validated(
    client: TestClient, runnable_spec: SpecFactory
) -> None:
    spec = runnable_spec("succeed")
    spec["resources"] |= {"nodes": 2, "scheduler": {"partition": "gpu"}}

    on_local = client.post("/api/v1/runs", json={"spec": spec})
    on_cluster = client.post("/api/v1/runs", json={"spec": spec, "target": "cluster"})

    assert on_local.status_code == 422
    assert on_local.json()["detail"][0]["path"] == "resources.nodes"
    assert on_cluster.status_code == 404


def _queue(client: TestClient, spec: dict[str, Any], priority: int = 0) -> dict[str, Any]:
    response = client.post("/api/v1/runs", json={"spec": spec, "priority": priority})
    assert response.status_code == 201, response.text
    return response.json()


def test_a_busy_target_queues_runs_by_priority(
    client: TestClient, runnable_spec: SpecFactory
) -> None:
    first = _queue(client, runnable_spec("hang"))
    low = _queue(client, runnable_spec("hang"))
    high = _queue(client, runnable_spec("hang"), priority=5)

    assert not first["waiting"]
    assert low["waiting"]
    assert high["waiting"]
    assert low["status"] == "queued"
    assert high["priority"] == 5

    client.post(f"/api/v1/runs/{first['id']}/cancel")
    _wait(client, high["id"], {"running"})

    waiting = client.get(f"/api/v1/runs/{low['id']}").json()
    assert waiting["waiting"]
    cancelled = client.post(f"/api/v1/runs/{low['id']}/cancel").json()
    assert cancelled["status"] == "cancelled"
    assert cancelled["directory"] is None
    client.post(f"/api/v1/runs/{high['id']}/cancel")
    _wait(client, high["id"], {"cancelled"})


def test_priority_changes_only_while_waiting(
    client: TestClient, runnable_spec: SpecFactory
) -> None:
    running = _queue(client, runnable_spec("hang"))
    waiting = _queue(client, runnable_spec("hang"))

    raised = client.patch(f"/api/v1/runs/{waiting['id']}", json={"priority": 10})
    refused = client.patch(f"/api/v1/runs/{running['id']}", json={"priority": 10})
    out_of_range = client.patch(f"/api/v1/runs/{waiting['id']}", json={"priority": 5000})

    assert raised.json()["priority"] == 10
    assert refused.status_code == 409
    assert out_of_range.status_code == 422
    for run in (waiting, running):
        client.post(f"/api/v1/runs/{run['id']}/cancel")
    _wait(client, running["id"], {"cancelled"})


def test_the_concurrency_limit_is_configurable(
    settings: ServerSettings, connector: InProcessConnector, runnable_spec: SpecFactory
) -> None:
    roomy = ServerSettings(
        token=TOKEN,
        data_dir=settings.data_dir,
        runs_root=settings.runs_root,
        database_url=settings.database_url,
        max_concurrent_runs=2,
    )
    with _client(roomy, connector) as client:
        runs = [_queue(client, runnable_spec("hang")) for _ in range(3)]

        assert [run["waiting"] for run in runs] == [False, False, True]
        for run in runs:
            client.post(f"/api/v1/runs/{run['id']}/cancel")
        for run in runs:
            _wait(client, run["id"], {"cancelled"})


def test_queued_runs_wait_for_an_agent_that_is_busy_installing(
    settings: ServerSettings, runnable_spec: SpecFactory
) -> None:
    slow = InProcessConnector(settings.runs_root, install="import time; time.sleep(2)")
    with _client(settings, slow) as client:
        install = client.post("/api/v1/targets/local/engine/install", json={})
        assert install.status_code in {200, 202}, install.text

        run = _queue(client, runnable_spec("succeed"))

        assert run["waiting"]
        _wait(client, run["id"], {"succeeded"})


def test_exported_models_are_registered_with_versions_and_lineage(
    client: TestClient, runnable_spec: SpecFactory
) -> None:
    first = runnable_spec("exports")
    first["metadata"]["tags"] = ["baseline"]
    run = _submit(client, first)
    _wait(client, run["id"], {"succeeded"})
    models = client.get("/api/v1/models", params={"name": "exports"}).json()
    base = next(model for model in models if model["kind"] == "model")

    second = runnable_spec("exports")
    second["model"] = {"source": "local", "path": base["path"]}
    follow_up = _submit(client, second)
    _wait(client, follow_up["id"], {"succeeded"})
    versions = client.get("/api/v1/models", params={"name": "exports"}).json()
    child = next(m for m in versions if m["kind"] == "model" and m["version"] == 2)
    detail = client.get(f"/api/v1/models/{child['id']}").json()

    assert sorted((m["version"], m["kind"]) for m in versions) == [
        (1, "gguf"),
        (1, "model"),
        (2, "gguf"),
        (2, "model"),
    ]
    assert base["tags"] == ["baseline"]
    assert base["base_model"] == first["model"]["id"]
    assert child["parent_id"] == base["id"]
    assert child["base_model"] == base["base_model"]
    assert [ancestor["id"] for ancestor in detail["ancestors"]] == [base["id"]]

    tagged = client.patch(f"/api/v1/models/{child['id']}", json={"tags": ["prod", "prod"]})
    assert tagged.json()["tags"] == ["prod"]
    assert [m["id"] for m in client.get("/api/v1/models", params={"tag": "prod"}).json()] == [
        child["id"]
    ]
    assert client.delete(f"/api/v1/models/{child['id']}").status_code == 204
    assert client.get(f"/api/v1/models/{child['id']}").status_code == 404


SWEEP = {
    "method": "grid",
    "parameters": [
        {"path": "training.hyperparameters.learning_rate", "values": [1e-4, 3e-4]},
        {"path": "training.adapter.r", "values": [8, 16]},
    ],
}


def test_a_sweep_preview_lists_the_trials(client: TestClient, runnable_spec: SpecFactory) -> None:
    response = client.post(
        "/api/v1/sweeps/preview", json={"spec": runnable_spec("lr"), "plan": SWEEP}
    )

    assert response.status_code == 200, response.text
    preview = response.json()
    assert preview["size"] == 4
    assert [trial["name"] for trial in preview["trials"]] == ["lr-01", "lr-02", "lr-03", "lr-04"]
    assert preview["trials"][1]["values"] == {
        "training.hyperparameters.learning_rate": 1e-4,
        "training.adapter.r": 16,
    }


def test_a_sweep_queues_one_tagged_run_per_trial(
    client: TestClient, runnable_spec: SpecFactory
) -> None:
    response = client.post(
        "/api/v1/sweeps", json={"spec": runnable_spec("succeed"), "plan": SWEEP, "name": "grid"}
    )

    assert response.status_code == 201, response.text
    sweep = response.json()
    assert sweep["name"] == "grid"
    assert [run["name"] for run in sweep["runs"]] == ["grid-01", "grid-02", "grid-03", "grid-04"]
    for run in sweep["runs"]:
        _wait(client, run["id"], {"succeeded"})
    detail = client.get(f"/api/v1/runs/{sweep['runs'][3]['id']}").json()
    stored = read_yaml(detail["spec"])
    assert stored["training"]["hyperparameters"]["learning_rate"] == 3e-4
    assert stored["training"]["adapter"]["r"] == 16
    assert {"sweep", "sweep:grid"} <= set(stored["metadata"]["tags"])


@pytest.mark.parametrize(
    ("plan", "fragment"),
    [
        ({"parameters": [{"path": "training.adapter.r", "values": [0]}]}, "trial 1"),
        ({"parameters": [{"path": "training.nothing", "values": [1]}]}, "trial 1"),
        ({"method": "random", "parameters": [{"path": "a.b", "min": 1, "max": 2}]}, "trials"),
    ],
)
def test_invalid_sweeps_queue_nothing(
    client: TestClient, runnable_spec: SpecFactory, plan: dict[str, Any], fragment: str
) -> None:
    response = client.post("/api/v1/sweeps", json={"spec": runnable_spec("x"), "plan": plan})

    assert response.status_code == 422
    assert fragment in response.text
    assert client.get("/api/v1/runs").json() == []


def test_a_finished_run_e_mails_the_addresses_in_its_spec(
    settings: ServerSettings,
    connector: InProcessConnector,
    runnable_spec: SpecFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[EmailMessage] = []
    monkeypatch.setattr(notifications, "send_smtp", lambda _smtp, message: sent.append(message))
    smtp = SmtpSettings(host="smtp.example.org", sender="nebulith@example.org")
    spec = runnable_spec("succeed") | {"notifications": {"email": ["ana@example.org"]}}

    with _client(replace(settings, smtp=smtp), connector) as client:
        run = _submit(client, spec)
        _wait(client, run["id"], {"succeeded"})
        deadline = time.monotonic() + 10
        while not sent and time.monotonic() < deadline:
            time.sleep(0.05)

    assert [message["Subject"] for message in sent] == ["Nebulith: run succeed succeeded"]
    assert sent[0]["To"] == "ana@example.org"


def test_the_lineage_links_data_runs_and_models(
    client: TestClient, runnable_spec: SpecFactory, tmp_path: Path
) -> None:
    digest = _train_file(tmp_path)
    spec = runnable_spec("exports")
    spec["metadata"]["project"] = "alpha"
    first = _submit(client, spec)
    _wait(client, first["id"], {"succeeded"})
    restarted = client.post(f"/api/v1/runs/{first['id']}/restart").json()
    _wait(client, restarted["id"], {"succeeded"})

    lineage = client.get("/api/v1/projects/alpha/lineage").json()

    nodes = {node["id"]: node for node in lineage["nodes"]}
    edges = {(edge["source"], edge["target"]): edge["relation"] for edge in lineage["edges"]}
    run, child = f"run:{first['id']}", f"run:{restarted['id']}"
    dataset = next(key for key, node in nodes.items() if node["kind"] == "dataset")
    base = next(key for key, node in nodes.items() if node["kind"] == "base_model")
    models = [key for key, node in nodes.items() if node["kind"] == "model"]
    assert dataset.endswith(digest)
    assert edges[(dataset, run)] == "trained_on"
    assert edges[(base, run)] == "started_from"
    assert edges[(run, child)] == "restart"
    assert len(models) == 4
    assert {edges[(run, model)] for model in models if (run, model) in edges} == {"exported"}
    assert client.get("/api/v1/projects/missing/lineage").status_code == 404


def test_projects_round_trip_through_a_bundle(
    client: TestClient, runnable_spec: SpecFactory, tmp_path: Path
) -> None:
    _train_file(tmp_path)
    spec = runnable_spec("exports")
    spec["metadata"]["project"] = "alpha"
    first = _submit(client, spec)
    _wait(client, first["id"], {"succeeded"})
    child = client.post(f"/api/v1/runs/{first['id']}/restart").json()
    _wait(client, child["id"], {"succeeded"})
    client.post("/api/v1/presets", json={"name": "base", "project": "alpha", "spec": spec})

    exported = client.get("/api/v1/projects/alpha/bundle")
    taken = client.post(
        "/api/v1/projects/import",
        content=exported.content,
        headers={"Content-Type": "application/zip"},
    )
    imported = client.post(
        "/api/v1/projects/import?name=beta",
        content=exported.content,
        headers={"Content-Type": "application/zip"},
    )

    assert exported.headers["content-type"] == "application/zip"
    assert 'filename="alpha.nebulith.zip"' in exported.headers["content-disposition"]
    assert taken.status_code == 409
    assert imported.status_code == 201, imported.text
    assert (imported.json()["name"], imported.json()["runs"]) == ("beta", 2)
    runs = client.get("/api/v1/runs?project=beta").json()
    assert {run["id"] for run in runs}.isdisjoint({first["id"], child["id"]})
    copied = next(run for run in runs if run["parent"] is not None)
    original = next(run for run in runs if run["parent"] is None)
    assert copied["parent"] == {"id": original["id"], "relation": "restart", "checkpoint": None}
    detail = client.get(f"/api/v1/runs/{original['id']}").json()
    assert "project: beta" in detail["spec"]
    events = client.get(f"/api/v1/runs/{original['id']}/events").json()
    assert events[-1]["type"] == "run.finished"
    models = client.get("/api/v1/models?project=beta").json()
    assert len(models) == 4
    assert {model["run_id"] for model in models} == {run["id"] for run in runs}
    presets = [p for p in client.get("/api/v1/presets").json() if p["project"] == "beta"]
    assert [preset["name"] for preset in presets] == ["base"]
    assert client.get("/api/v1/projects/beta/lineage").json()["edges"]


def test_broken_bundles_are_refused(client: TestClient) -> None:
    def post(content: bytes) -> Any:
        headers = {"Content-Type": "application/zip"}
        return client.post("/api/v1/projects/import", content=content, headers=headers)

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(
            "manifest.json", json.dumps({"format": "other", "version": 1, "project": "x"})
        )

    assert post(b"not a zip").status_code == 422
    assert "project bundle" in post(buffer.getvalue()).json()["detail"]
    assert client.get("/api/v1/projects/missing/bundle").status_code == 404


def test_single_user_usage_counts_every_run_and_applies_no_quotas(
    client: TestClient, runnable_spec: SpecFactory
) -> None:
    run = _submit(client, runnable_spec("exports"))
    _wait(client, run["id"], {"succeeded"})
    deadline = time.monotonic() + 30
    while client.get(f"/api/v1/runs/{run['id']}").json()["storage_bytes"] is None:
        assert time.monotonic() < deadline, "the run's files were never measured"
        time.sleep(0.1)

    usage = client.get("/api/v1/usage").json()
    freed = client.post(f"/api/v1/runs/{run['id']}/free-space", json={"scope": "checkpoints"})

    assert usage["username"] == "local"
    assert usage["quotas"] == []
    assert usage["used"]["storage_bytes"] >= CHECKPOINT_BYTES + 2 * ARTIFACT_BYTES
    assert freed.status_code == 200, freed.text
    assert freed.json()["freed_bytes"] == CHECKPOINT_BYTES
    after = client.get("/api/v1/usage").json()["used"]["storage_bytes"]
    assert after == usage["used"]["storage_bytes"] - CHECKPOINT_BYTES


def test_runs_on_plugin_engines_do_not_pause(
    client: TestClient, runnable_spec: SpecFactory
) -> None:
    spec = runnable_spec("pausable")
    spec["training"] = {"engine": "custom-engine"}
    run_id = _submit(client, spec)["id"]
    _wait(client, run_id, {"running"})

    response = client.post(f"/api/v1/runs/{run_id}/pause")

    assert response.status_code == 409
    assert "custom-engine engine cannot pause" in response.json()["detail"]
    client.post(f"/api/v1/runs/{run_id}/cancel")
    _wait(client, run_id, {"cancelled"})


def test_targets_report_their_plugins(client: TestClient) -> None:
    plugins = client.get("/api/v1/targets/local/plugins").json()

    engines = {plugin["name"] for plugin in plugins if plugin["group"] == "nebulith.engines"}
    assert {"torchtitan", "megatron"} <= engines
