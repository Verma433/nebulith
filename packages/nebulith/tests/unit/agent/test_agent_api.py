import json
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from nebulith.agent.api import create_app
from nebulith.agent.launchers import LocalLauncher
from nebulith.agent.registry import RunRegistry
from nebulith.events import EventType, RunStatus
from nebulith.protocol import AgentRun, EventPage

TOKEN = "test-token"
FAKE_RUNNER = "nebulith_fake_runner"

SpecFactory = Callable[[str], dict[str, Any]]


def _registry(root: Path) -> RunRegistry:
    return RunRegistry(LocalLauncher(root, runner=FAKE_RUNNER), grace_seconds=2)


@pytest.fixture
def runs_root(tmp_path: Path, fake_runner_path: None) -> Path:
    return tmp_path / "runs"


@pytest.fixture
def client(runs_root: Path) -> Iterator[TestClient]:
    app = create_app(_registry(runs_root), token=TOKEN)
    with TestClient(app, headers={"Authorization": f"Bearer {TOKEN}"}) as test_client:
        yield test_client


def _submit(client: TestClient, run_id: str, spec: dict[str, Any]) -> AgentRun:
    response = client.post("/v1/runs", json={"run_id": run_id, "spec": spec})
    assert response.status_code == 202, response.text
    return AgentRun.model_validate(response.json())


def _drain(client: TestClient, run_id: str, timeout: float = 60) -> EventPage:
    deadline = time.monotonic() + timeout
    events = []
    while time.monotonic() < deadline:
        after = events[-1].seq if events else 0
        response = client.get(f"/v1/runs/{run_id}/events", params={"after_seq": after, "wait": 5})
        page = EventPage.model_validate(response.json())
        events.extend(page.events)
        if page.state.terminal:
            return EventPage(events=events, state=page.state)
    raise AssertionError(f"run {run_id} did not finish")


def _wait_for_start(client: TestClient, run_id: str) -> None:
    response = client.get(f"/v1/runs/{run_id}/events", params={"wait": 30})
    assert EventPage.model_validate(response.json()).state.status is RunStatus.RUNNING


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer wrong"}])
def test_requests_need_the_token(client: TestClient, headers: dict[str, str]) -> None:
    client.headers.pop("Authorization")

    response = client.get("/v1/info", headers=headers)

    assert response.status_code == 401


def test_info_reports_runs_root(client: TestClient, runs_root: Path) -> None:
    assert client.get("/v1/info").json()["runs_root"] == str(runs_root)


def test_successful_run_streams_all_events(client: TestClient, runnable_spec: SpecFactory) -> None:
    submitted = _submit(client, "run-ok", runnable_spec("succeed"))

    page = _drain(client, "run-ok")

    assert submitted.state.status is RunStatus.PROVISIONING
    assert [event.seq for event in page.events] == list(range(1, 7))
    assert page.state.status is RunStatus.SUCCEEDED
    assert (page.state.step, page.state.max_steps) == (3, 3)
    listed = [AgentRun.model_validate(item) for item in client.get("/v1/runs").json()]
    assert [(run.id, run.state.status) for run in listed] == [("run-ok", RunStatus.SUCCEEDED)]


def test_events_page_from_a_sequence_number(client: TestClient, runnable_spec: SpecFactory) -> None:
    _submit(client, "run-page", runnable_spec("succeed"))
    _drain(client, "run-page")

    page = client.get("/v1/runs/run-page/events", params={"after_seq": 2, "limit": 3}).json()

    assert [event["seq"] for event in page["events"]] == [3, 4, 5]


def test_runner_crash_is_recorded_as_failure(
    client: TestClient, runnable_spec: SpecFactory
) -> None:
    _submit(client, "run-crash", runnable_spec("crash"))

    page = _drain(client, "run-crash")

    assert page.events[-1].type is EventType.RUN_FAILED
    assert page.state.status is RunStatus.FAILED
    assert page.state.error == "runner exited with code 3"


def test_cancel_stops_a_running_run(client: TestClient, runnable_spec: SpecFactory) -> None:
    _submit(client, "run-hang", runnable_spec("hang"))
    _wait_for_start(client, "run-hang")

    cancelled = client.post("/v1/runs/run-hang/cancel").json()
    page = _drain(client, "run-hang")

    assert cancelled["cancel_requested"] is True
    assert page.state.status is RunStatus.CANCELLED


def test_long_poll_waits_then_returns_empty(client: TestClient, runnable_spec: SpecFactory) -> None:
    _submit(client, "run-wait", runnable_spec("hang"))
    _wait_for_start(client, "run-wait")

    started = time.monotonic()
    page = client.get("/v1/runs/run-wait/events", params={"after_seq": 1, "wait": 0.6}).json()

    assert page["events"] == []
    assert time.monotonic() - started >= 0.5
    client.post("/v1/runs/run-wait/cancel")
    _drain(client, "run-wait")


def test_logs_return_the_end_of_the_console_log(
    client: TestClient, runnable_spec: SpecFactory, runs_root: Path
) -> None:
    _submit(client, "run-logs", runnable_spec("succeed"))
    _drain(client, "run-logs")
    (runs_root / "run-logs" / "logs" / "runner.log").write_text("0123456789", encoding="utf-8")

    tail = client.get("/v1/runs/run-logs/logs", params={"tail_bytes": 4}).json()

    assert tail == {"text": "6789", "size": 10}


def test_relative_data_paths_are_rejected(client: TestClient, runnable_spec: SpecFactory) -> None:
    spec = runnable_spec("succeed")
    spec["data"]["train"][0]["path"] = "train.jsonl"

    response = client.post("/v1/runs", json={"run_id": "run-rel", "spec": spec})

    assert response.status_code == 422
    assert [(i["path"], i["code"]) for i in response.json()["detail"]] == [
        ("data.train[0].path", "relative_path")
    ]


def test_invalid_specs_are_rejected(client: TestClient, runnable_spec: SpecFactory) -> None:
    spec = runnable_spec("succeed") | {"unexpected": True}

    response = client.post("/v1/runs", json={"run_id": "run-bad", "spec": spec})

    assert response.status_code == 422
    assert response.json()["detail"][0]["path"] == "unexpected"


def test_duplicate_run_ids_conflict(client: TestClient, runnable_spec: SpecFactory) -> None:
    _submit(client, "run-dup", runnable_spec("succeed"))

    response = client.post("/v1/runs", json={"run_id": "run-dup", "spec": runnable_spec("ok")})

    assert response.status_code == 409
    _drain(client, "run-dup")


def test_unknown_and_malformed_run_ids(client: TestClient) -> None:
    assert client.get("/v1/runs/missing").status_code == 404
    assert client.get("/v1/runs/bad$id").status_code == 422


def test_restarted_agent_adopts_running_runner(
    client: TestClient, runnable_spec: SpecFactory, runs_root: Path
) -> None:
    _submit(client, "run-adopt", runnable_spec("hang"))
    _wait_for_start(client, "run-adopt")

    restarted = create_app(_registry(runs_root), token=TOKEN)
    with TestClient(restarted, headers={"Authorization": f"Bearer {TOKEN}"}) as second:
        adopted = second.get("/v1/runs/run-adopt").json()
        second.post("/v1/runs/run-adopt/cancel")
        page = _drain(second, "run-adopt")

    assert adopted["pid"] is not None
    assert adopted["state"]["status"] == "running"
    assert page.state.status is RunStatus.CANCELLED
    _drain(client, "run-adopt")


def test_runner_lost_while_agent_was_down_is_failed(
    client: TestClient, runnable_spec: SpecFactory, runs_root: Path
) -> None:
    _submit(client, "run-lost", runnable_spec("succeed"))
    _drain(client, "run-lost")
    lost = runs_root / "run-lost-copy"
    lost.mkdir()
    (lost / "spec.yaml").write_bytes((runs_root / "run-lost" / "spec.yaml").read_bytes())
    (lost / "runner.json").write_text(json.dumps({"pid": 2**22 - 1, "create_time": 0}), "utf-8")

    run = client.get("/v1/runs").json()[0]

    assert run["id"] == "run-lost-copy"
    assert run["state"]["status"] == "failed"
    assert run["state"]["error"] == "runner stopped while no agent was watching it"
