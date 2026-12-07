import json
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from nebulith_fake_runner import ARTIFACT_BYTES, CHECKPOINT_BYTES

from nebulith.agent.api import create_app
from nebulith.agent.engine import EngineInstaller
from nebulith.agent.launchers import Launcher
from nebulith.agent.registry import RunRegistry
from nebulith.events import EventType, RunStatus
from nebulith.inspection import Inspector
from nebulith.protocol import (
    AgentRun,
    EngineInstall,
    EngineStatus,
    EventPage,
    InstallState,
    RunUsage,
)

TOKEN = "test-token"
FAKE_RUNNER = "nebulith_fake_runner"

SpecFactory = Callable[[str], dict[str, Any]]


def _registry(root: Path) -> RunRegistry:
    return RunRegistry(Launcher(root, runner=FAKE_RUNNER), grace_seconds=2)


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
    assert [event.seq for event in page.events] == list(range(1, 8))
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


def test_inspection_runs_in_a_worker(
    runs_root: Path, tmp_path: Path, offline_tokenizer: Path
) -> None:
    data = tmp_path / "data.jsonl"
    data.write_text(json.dumps({"text": "first second"}) + "\n", encoding="utf-8")
    inspector = Inspector()
    app = create_app(_registry(runs_root), token=TOKEN, inspector=inspector)
    try:
        with TestClient(app, headers={"Authorization": f"Bearer {TOKEN}"}) as client:
            listing = client.get("/v1/files", params={"path": str(tmp_path)})
            report = client.post(
                "/v1/datasets/inspect",
                json={
                    "source": {"path": str(data), "format": "jsonl"},
                    "tokenizer": {"path": str(offline_tokenizer)},
                },
            )
            missing = client.post(
                "/v1/datasets/inspect",
                json={"source": {"path": str(tmp_path / "absent.jsonl"), "format": "jsonl"}},
            )
            model = client.post(
                "/v1/models/inspect", json={"model": {"source": "local", "path": str(tmp_path)}}
            )
            not_a_directory = client.get("/v1/files", params={"path": str(data)})
    finally:
        inspector.close()

    assert "data.jsonl" in [entry["name"] for entry in listing.json()["entries"]]
    assert report.status_code == 200, report.text
    assert (report.json()["schema"], report.json()["tokens"]["count"]) == ("text", 1)
    assert missing.status_code == 422
    assert "does not exist" in missing.json()["detail"]
    assert model.json()["trainable"] is False
    assert not_a_directory.status_code == 422


def _wait_for_status(client: TestClient, run_id: str, status: RunStatus) -> AgentRun:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        run = AgentRun.model_validate(client.get(f"/v1/runs/{run_id}").json())
        if run.state.status is status:
            return run
        time.sleep(0.05)
    raise AssertionError(f"run {run_id} never became {status}")


def _resume(client: TestClient, run_id: str) -> AgentRun:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        response = client.post(f"/v1/runs/{run_id}/resume")
        if response.status_code != 409:
            assert response.status_code == 200, response.text
            return AgentRun.model_validate(response.json())
        time.sleep(0.1)
    raise AssertionError(f"run {run_id} could not be resumed")


def test_paused_run_resumes_from_its_checkpoint(
    client: TestClient, runnable_spec: SpecFactory
) -> None:
    _submit(client, "run-pause", runnable_spec("pausable"))
    _wait_for_start(client, "run-pause")

    requested = AgentRun.model_validate(client.post("/v1/runs/run-pause/pause").json())
    _wait_for_status(client, "run-pause", RunStatus.PAUSED)
    listed = client.get("/v1/runs/run-pause/checkpoints").json()
    resumed = _resume(client, "run-pause")
    page = _drain(client, "run-pause")

    paused = next(event for event in page.events if event.type is EventType.RUN_PAUSED)
    restarted = next(event for event in page.events if event.type is EventType.RUN_RESUMED)
    assert requested.pause_requested
    assert [item["path"] for item in listed] == [paused.data["checkpoint"]]
    assert listed[0]["kind"] == "checkpoint"
    assert listed[0]["weights"] == "full"
    assert resumed.state.status is RunStatus.RUNNING
    assert restarted.data["checkpoint"] == paused.data["checkpoint"]
    assert [event.type for event in page.events].count(EventType.RUN_STARTED) == 2
    assert [event.seq for event in page.events] == list(range(1, len(page.events) + 1))
    assert page.state.status is RunStatus.SUCCEEDED
    assert page.state.step == (paused.step or 0) + 3


def test_cancelling_a_paused_run_needs_no_process(
    client: TestClient, runnable_spec: SpecFactory
) -> None:
    _submit(client, "run-park", runnable_spec("pausable"))
    _wait_for_start(client, "run-park")
    client.post("/v1/runs/run-park/pause")
    _wait_for_status(client, "run-park", RunStatus.PAUSED)

    client.post("/v1/runs/run-park/cancel")
    page = _drain(client, "run-park")

    assert page.state.status is RunStatus.CANCELLED
    assert page.events[-1].data["message"] == "cancelled while paused"


def test_only_running_runs_pause_and_only_paused_runs_resume(
    client: TestClient, runnable_spec: SpecFactory
) -> None:
    _submit(client, "run-done", runnable_spec("succeed"))
    _drain(client, "run-done")

    paused = client.post("/v1/runs/run-done/pause")
    resumed = client.post("/v1/runs/run-done/resume")

    assert paused.status_code == resumed.status_code == 409
    assert "only running runs pause" in paused.json()["detail"]


def _fake_installer(root: Path, seconds: float) -> EngineInstaller:
    script = "import sys, time; print('installing', sys.argv[1]); time.sleep(float(sys.argv[2]))"

    def command(variant: object) -> list[str]:
        return [sys.executable, "-c", script, str(variant or "auto"), str(seconds)]

    return EngineInstaller(root, command=command)


def _engine_client(root: Path, seconds: float) -> TestClient:
    app = create_app(_registry(root), token=TOKEN, installer=_fake_installer(root, seconds))
    return TestClient(app, headers={"Authorization": f"Bearer {TOKEN}"})


def _install_finished(client: TestClient) -> EngineInstall:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        install = EngineStatus.model_validate(client.get("/v1/engine").json()).install
        if install.state is not InstallState.RUNNING:
            return install
        time.sleep(0.1)
    raise AssertionError("the install did not finish")


def test_engine_status_lists_the_engine_packages(client: TestClient) -> None:
    status = EngineStatus.model_validate(client.get("/v1/engine").json())

    assert "torch" in status.packages
    assert status.recommended.reason
    assert status.install.state is InstallState.IDLE


def test_engine_install_runs_in_the_background(runs_root: Path) -> None:
    with _engine_client(runs_root, 0) as client:
        response = client.post("/v1/engine/install", json={"variant": "cu126"})
        install = _install_finished(client)

    assert response.status_code == 202, response.text
    assert install.state is InstallState.SUCCEEDED
    assert install.exit_code == 0
    assert install.variant == "cu126"
    assert "installing cu126" in install.log_tail


def test_runs_wait_for_the_engine_install(runs_root: Path, runnable_spec: SpecFactory) -> None:
    with _engine_client(runs_root, 5) as client:
        client.post("/v1/engine/install", json={})
        again = client.post("/v1/engine/install", json={})
        run = client.post(
            "/v1/runs", json={"run_id": "run-blocked", "spec": runnable_spec("succeed")}
        )

    assert again.status_code == 409
    assert run.status_code == 409
    assert "being installed" in run.json()["detail"]


def test_engine_install_waits_for_active_runs(runs_root: Path, runnable_spec: SpecFactory) -> None:
    with _engine_client(runs_root, 0) as client:
        _submit(client, "run-busy", runnable_spec("hang"))
        _wait_for_start(client, "run-busy")
        response = client.post("/v1/engine/install", json={})
        client.post("/v1/runs/run-busy/cancel")
        _drain(client, "run-busy")

    assert response.status_code == 409
    assert "active runs" in response.json()["detail"]


def test_auto_resume_restarts_a_runner_that_died(
    client: TestClient, runnable_spec: SpecFactory
) -> None:
    spec = runnable_spec("flaky")
    spec["checkpointing"] = {"auto_resume": True, "max_restarts": 1}
    _submit(client, "flaky-1", spec)

    page = _drain(client, "flaky-1")
    types = [event.type for event in page.events]

    assert page.state.status is RunStatus.SUCCEEDED
    assert page.state.restarts == 1
    assert types.count(EventType.RUN_STARTED) == 2
    restart = next(event for event in page.events if event.type is EventType.RUN_RESTARTING)
    assert restart.data["reason"] == "the runner exited with code 3"


def test_a_runner_can_ask_for_its_own_restart(
    client: TestClient, runnable_spec: SpecFactory
) -> None:
    spec = runnable_spec("requests-restart")
    spec["checkpointing"] = {"auto_resume": True}
    _submit(client, "restart-1", spec)

    page = _drain(client, "restart-1")
    restarts = [event for event in page.events if event.type is EventType.RUN_RESTARTING]

    assert page.state.status is RunStatus.SUCCEEDED
    assert [event.data["reason"] for event in restarts] == ["test"]


def test_without_auto_resume_a_dead_runner_fails_the_run(
    client: TestClient, runnable_spec: SpecFactory
) -> None:
    _submit(client, "flaky-2", runnable_spec("flaky"))

    page = _drain(client, "flaky-2")

    assert page.state.status is RunStatus.FAILED
    assert page.state.restarts == 0


def test_restarts_stop_at_the_limit(client: TestClient, runnable_spec: SpecFactory) -> None:
    spec = runnable_spec("crash")
    spec["checkpointing"] = {"auto_resume": True, "max_restarts": 2}
    _submit(client, "crash-1", spec)

    page = _drain(client, "crash-1")

    assert page.state.status is RunStatus.FAILED
    assert page.state.restarts == 2


def test_usage_counts_the_run_files_and_deletion_frees_them(
    client: TestClient, runnable_spec: SpecFactory
) -> None:
    _submit(client, "run-files", runnable_spec("exports"))
    _drain(client, "run-files")

    usage = RunUsage.model_validate(client.get("/v1/runs/run-files/usage").json())
    assert usage.checkpoint_bytes == CHECKPOINT_BYTES
    assert usage.bytes >= CHECKPOINT_BYTES + 2 * ARTIFACT_BYTES

    response = client.delete("/v1/runs/run-files/files", params={"scope": "checkpoints"})
    assert response.status_code == 200, response.text
    without_checkpoints = RunUsage.model_validate(response.json())
    assert without_checkpoints.checkpoint_bytes == 0
    assert without_checkpoints.bytes == usage.bytes - CHECKPOINT_BYTES

    response = client.delete("/v1/runs/run-files/files", params={"scope": "outputs"})
    emptied = RunUsage.model_validate(response.json())
    assert emptied.bytes == without_checkpoints.bytes - 2 * ARTIFACT_BYTES
    assert client.get("/v1/runs/run-files/events").json()["events"]


def test_files_of_an_active_run_stay(client: TestClient, runnable_spec: SpecFactory) -> None:
    _submit(client, "run-active", runnable_spec("pausable"))
    _wait_for_start(client, "run-active")

    response = client.delete("/v1/runs/run-active/files", params={"scope": "outputs"})

    assert response.status_code == 409
    client.post("/v1/runs/run-active/cancel")
    _drain(client, "run-active")


def test_deleting_outputs_leaves_linked_folders_intact(
    client: TestClient, runnable_spec: SpecFactory, tmp_path: Path
) -> None:
    _submit(client, "run-linked", runnable_spec("succeed"))
    _drain(client, "run-linked")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "keep.bin").write_bytes(b"keep")
    run_root = Path(client.get("/v1/runs/run-linked").json()["directory"])
    try:
        (run_root / "artifacts").symlink_to(elsewhere, target_is_directory=True)
    except OSError:
        pytest.skip("this system does not allow symbolic links")

    response = client.delete("/v1/runs/run-linked/files", params={"scope": "outputs"})

    assert response.status_code == 200
    assert not (run_root / "artifacts").exists()
    assert (elsewhere / "keep.bin").read_bytes() == b"keep"
