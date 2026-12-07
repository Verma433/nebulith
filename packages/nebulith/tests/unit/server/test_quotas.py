import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from multi_user import Server, User, audit_entries, running_server, share, wait_for
from nebulith_fake_runner import ARTIFACT_BYTES, CHECKPOINT_BYTES

from nebulith.server import passwords
from nebulith.server.quotas import split_by_month
from nebulith.server.settings import ServerSettings

SpecFactory = Callable[[str], dict[str, Any]]


@pytest.fixture(autouse=True)
def cheap_hashing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(passwords, "SCRYPT_N", 2**4)


@pytest.fixture
def server(tmp_path: Path, fake_runner_path: None, database_url: str | None) -> Iterator[Server]:
    settings = ServerSettings(
        data_dir=tmp_path / "server",
        runs_root=tmp_path / "runs",
        multi_user=True,
        database_url=database_url,
        max_concurrent_runs=4,
    )
    with running_server(settings) as running:
        share(running, ["everyone"])
        yield running


def _set_quota(server: Server, kind: str, name: str, **limits: Any) -> dict[str, Any]:
    response = server.request(server.users["admin"], "PUT", f"/quotas/{kind}/{name}", json=limits)
    assert response.status_code == 200, response.text
    return response.json()


def _submit(server: Server, user: User, spec: dict[str, Any]) -> Any:
    return server.post(user, "/runs", json={"spec": spec})


def _cancel_all(server: Server, user: User, runs: list[dict[str, Any]]) -> None:
    for run in runs:
        server.post(user, f"/runs/{run['id']}/cancel")
    for run in runs:
        wait_for(server, user, run["id"], {"cancelled", "succeeded", "failed"})


def _gpu(spec: dict[str, Any]) -> dict[str, Any]:
    return spec | {"resources": {"gpus_per_node": 1}}


def _measured(server: Server, user: User, run_id: str) -> dict[str, Any]:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        run = server.get(user, f"/runs/{run_id}").json()
        if run["storage_bytes"] is not None:
            return run
        time.sleep(0.1)
    raise AssertionError(f"the files of run {run_id} were never measured")


def test_an_interval_is_split_at_month_boundaries() -> None:
    start = datetime(2026, 12, 31, 23, 0, tzinfo=UTC)
    end = datetime(2027, 2, 1, 1, 0, tzinfo=UTC)

    parts = split_by_month(start, end)

    assert [period for period, _ in parts] == ["2026-12", "2027-01", "2027-02"]
    assert parts[0][1] == 3600
    assert parts[1][1] == 31 * 86400
    assert parts[2][1] == 3600
    assert split_by_month(end, start) == []


def test_admins_manage_quotas(server: Server) -> None:
    alice = server.add_user("alice")

    created = _set_quota(server, "user", "alice", max_concurrent_runs=2, storage_bytes=10**9)
    group = _set_quota(server, "group", "everyone", gpu_hours_per_month=100, per_member=True)
    personal = _set_quota(server, "user", "admin", per_member=True)

    assert created["max_concurrent_runs"] == 2
    assert group["per_member"]
    assert not personal["per_member"]
    listed = server.get(server.users["admin"], "/quotas").json()
    assert [(quota["kind"], quota["name"]) for quota in listed] == [
        ("group", "everyone"),
        ("user", "admin"),
        ("user", "alice"),
    ]
    assert server.get(alice, "/quotas").status_code == 403
    assert server.request(alice, "PUT", "/quotas/user/alice", json={}).status_code == 403
    missing = server.request(server.users["admin"], "PUT", "/quotas/user/nobody", json={})
    assert missing.status_code == 404
    removed = server.request(server.users["admin"], "DELETE", "/quotas/user/alice")
    assert removed.status_code == 204
    again = server.request(server.users["admin"], "DELETE", "/quotas/user/alice")
    assert again.status_code == 404
    actions = [entry["action"] for entry in audit_entries(server, action="quota.set")]
    assert len(actions) == 3
    assert audit_entries(server, action="quota.removed")


def test_a_concurrency_quota_holds_runs_back(server: Server, runnable_spec: SpecFactory) -> None:
    alice = server.add_user("alice")
    _set_quota(server, "user", "alice", max_concurrent_runs=1)

    first = _submit(server, alice, runnable_spec("hang")).json()
    second = _submit(server, alice, runnable_spec("hang")).json()

    assert not first["waiting"]
    assert second["waiting"]
    assert "allows 1 concurrent runs" in second["hold_reason"]
    usage = server.get(alice, "/usage").json()
    assert usage["used"]["concurrent_runs"] == 1
    assert usage["quotas"][0]["exceeded"]

    server.post(alice, f"/runs/{first['id']}/cancel")
    started = wait_for(server, alice, second["id"], {"running"})
    assert started["hold_reason"] is None
    _cancel_all(server, alice, [second])


def test_a_group_quota_is_a_pool_unless_it_applies_per_member(
    server: Server, runnable_spec: SpecFactory
) -> None:
    alice = server.add_user("alice")
    bob = server.add_user("bob")
    response = server.post(
        server.users["admin"], "/groups", json={"name": "lab", "members": ["alice", "bob"]}
    )
    assert response.status_code == 201, response.text
    _set_quota(server, "group", "lab", max_concurrent_runs=1)

    first = _submit(server, alice, runnable_spec("hang")).json()
    held = _submit(server, bob, runnable_spec("hang")).json()

    assert not first["waiting"]
    assert "group lab" in held["hold_reason"]
    _cancel_all(server, bob, [held])
    _set_quota(server, "group", "lab", max_concurrent_runs=1, per_member=True)
    own = _submit(server, bob, runnable_spec("hang")).json()
    assert not own["waiting"]
    _cancel_all(server, alice, [first])
    _cancel_all(server, bob, [own])
    server.request(server.users["admin"], "DELETE", "/groups/lab")
    assert server.get(server.users["admin"], "/quotas").json() == []


def test_gpu_time_is_accounted_and_limits_new_gpu_runs(
    server: Server, runnable_spec: SpecFactory
) -> None:
    alice = server.add_user("alice")
    run = _submit(server, alice, _gpu(runnable_spec("pausable"))).json()
    wait_for(server, alice, run["id"], {"running"})
    time.sleep(0.3)
    server.post(alice, f"/runs/{run['id']}/pause")
    paused = wait_for(server, alice, run["id"], {"paused"})

    assert paused["gpu_hours"] >= 0.3 / 3600
    usage = server.get(alice, "/usage").json()
    assert usage["used"]["gpu_hours"] == pytest.approx(paused["gpu_hours"])
    assert usage["period"] == datetime.now(UTC).strftime("%Y-%m")

    _set_quota(server, "user", "alice", gpu_hours_per_month=0)
    refused = _submit(server, alice, _gpu(runnable_spec("succeed")))
    assert refused.status_code == 403
    assert "GPU hours" in refused.json()["detail"]
    assert server.post(alice, f"/runs/{run['id']}/resume").status_code == 403
    assert _submit(server, alice, runnable_spec("succeed")).status_code == 201
    denied = audit_entries(server, action="access.denied")
    assert any("GPU hours" in entry["details"]["reason"] for entry in denied)
    server.post(alice, f"/runs/{run['id']}/cancel")


def test_storage_is_measured_freed_and_limited(server: Server, runnable_spec: SpecFactory) -> None:
    alice = server.add_user("alice")
    run = _submit(server, alice, runnable_spec("exports")).json()
    wait_for(server, alice, run["id"], {"succeeded"})
    measured = _measured(server, alice, run["id"])
    stored = measured["storage_bytes"]
    assert stored >= CHECKPOINT_BYTES + 2 * ARTIFACT_BYTES
    assert len(server.get(alice, "/models").json()) == 2

    _set_quota(server, "user", "alice", storage_bytes=stored - 1)
    refused = _submit(server, alice, runnable_spec("succeed"))
    assert refused.status_code == 403
    assert "storage" in refused.json()["detail"]

    freed = server.post(alice, f"/runs/{run['id']}/free-space", json={"scope": "checkpoints"})
    assert freed.status_code == 200, freed.text
    assert freed.json()["freed_bytes"] == CHECKPOINT_BYTES
    assert freed.json()["models_removed"] == 0
    outputs = server.post(alice, f"/runs/{run['id']}/free-space", json={"scope": "outputs"})
    assert outputs.json()["freed_bytes"] == 2 * ARTIFACT_BYTES
    assert outputs.json()["models_removed"] == 2
    assert outputs.json()["run"]["storage_bytes"] == stored - CHECKPOINT_BYTES - 2 * ARTIFACT_BYTES
    assert server.get(alice, "/models").json() == []
    assert _submit(server, alice, runnable_spec("succeed")).status_code == 201
    entries = audit_entries(server, action="run.files_deleted")
    assert [entry["details"]["scope"] for entry in entries] == ["outputs", "checkpoints"]


def test_only_finished_runs_free_space_and_only_their_changers(
    server: Server, runnable_spec: SpecFactory
) -> None:
    alice = server.add_user("alice")
    viewer = server.add_user("val", role="viewer")
    run = _submit(server, alice, runnable_spec("hang")).json()

    active = server.post(alice, f"/runs/{run['id']}/free-space", json={"scope": "outputs"})
    assert active.status_code == 409
    hidden = server.post(viewer, f"/runs/{run['id']}/free-space", json={"scope": "outputs"})
    assert hidden.status_code == 404
    _cancel_all(server, alice, [run])


def test_admins_see_the_usage_of_any_user(server: Server) -> None:
    server.add_user("alice")
    bob = server.add_user("bob")
    _set_quota(server, "group", "everyone", max_concurrent_runs=5)

    usage = server.get(server.users["admin"], "/usage/alice").json()

    assert usage["username"] == "alice"
    assert usage["quotas"][0]["quota"]["name"] == "everyone"
    assert usage["quotas"][0]["exceeded"] == []
    assert server.get(bob, "/usage/alice").status_code == 403
    assert server.get(server.users["admin"], "/usage/nobody").status_code == 404
