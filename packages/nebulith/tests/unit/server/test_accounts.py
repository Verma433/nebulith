import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from multi_user import (
    BASE_URL,
    COOKIE,
    PASSWORD,
    Server,
    User,
    audit_entries,
    running_server,
    share,
    wait_for,
)
from starlette.websockets import WebSocketDisconnect

from nebulith.server import passwords
from nebulith.server.settings import ServerSettings

SpecFactory = Callable[[str], dict[str, Any]]


@pytest.fixture(autouse=True)
def cheap_hashing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(passwords, "SCRYPT_N", 2**4)


@pytest.fixture
def settings(tmp_path: Path, fake_runner_path: None, database_url: str | None) -> ServerSettings:
    return ServerSettings(
        data_dir=tmp_path / "server",
        runs_root=tmp_path / "runs",
        multi_user=True,
        database_url=database_url,
    )


@pytest.fixture
def server(settings: ServerSettings) -> Iterator[Server]:
    with running_server(settings) as running:
        yield running


def test_signing_in_sets_a_hardened_session_cookie(server: Server) -> None:
    anonymous = server.get(None, "/auth/session").json()
    response = server.post(None, "/auth/login", json={"username": "ADMIN", "password": PASSWORD})
    cookie = response.headers["set-cookie"]
    session = server.get(server.users["admin"], "/auth/session").json()

    assert anonymous == {
        "mode": "multi",
        "user": None,
        "csrf_token": None,
        "expires_at": None,
        "providers": [],
        "password_login": True,
    }
    assert response.status_code == 200
    assert cookie.startswith(f"{COOKIE}=")
    for attribute in ("HttpOnly", "Secure", "SameSite=strict", "Path=/"):
        assert attribute.lower() in cookie.lower()
    assert session["user"]["role"] == "admin"
    assert session["user"]["groups"] == ["everyone"]
    assert session["csrf_token"] == server.users["admin"].headers["X-CSRF-Token"]
    assert [entry["action"] for entry in audit_entries(server, action="auth")][:2] == [
        "auth.login",
        "auth.login",
    ]


def test_requests_need_an_account(server: Server) -> None:
    assert server.get(None, "/runs").status_code == 401
    assert server.get(None, "/runs", headers={"Authorization": "Bearer guess"}).status_code == 401
    assert server.get(None, "/health").status_code == 200


def test_changes_made_with_the_cookie_need_the_csrf_token(server: Server) -> None:
    admin = server.users["admin"]
    without = server.post(
        None, "/projects", json={"name": "vision"}, headers={"Cookie": admin.headers["Cookie"]}
    )
    wrong = server.post(
        None,
        "/projects",
        json={"name": "vision"},
        headers={"Cookie": admin.headers["Cookie"], "X-CSRF-Token": "forged"},
    )
    with_token = server.post(admin, "/projects", json={"name": "vision"})

    assert without.status_code == 403
    assert wrong.status_code == 403
    assert with_token.status_code == 201
    assert audit_entries(server, action="access.denied")[0]["details"]["reason"] == (
        "missing or invalid CSRF token"
    )


def test_failed_sign_ins_are_throttled_without_revealing_accounts(server: Server) -> None:
    unknown = server.post(None, "/auth/login", json={"username": "nobody", "password": "x" * 12})
    attempts = [
        server.post(None, "/auth/login", json={"username": "admin", "password": "wrong " * 3})
        for _ in range(5)
    ]
    blocked = server.post(None, "/auth/login", json={"username": "admin", "password": PASSWORD})

    assert unknown.status_code == 401
    assert unknown.json() == attempts[0].json() == {"detail": "invalid username or password"}
    assert all(attempt.status_code == 401 for attempt in attempts)
    assert blocked.status_code == 429
    assert blocked.headers["retry-after"] == "900"
    failures = audit_entries(server, action="auth.login_failed")
    assert failures[0]["outcome"] == "denied"
    assert {entry["actor"] for entry in failures} == {"admin", "nobody"}


def test_logging_out_ends_the_session(server: Server) -> None:
    ada = server.add_user("ada")

    assert server.post(ada, "/auth/logout").status_code == 204
    assert server.get(ada, "/runs").status_code == 401


def test_api_tokens_are_shown_once_and_can_be_revoked(server: Server) -> None:
    ada = server.add_user("ada")
    created = server.post(ada, "/auth/tokens", json={"name": "laptop", "expires_days": 30})
    token = created.json()["token"]
    bearer = User("ada", {"Authorization": f"Bearer {token}"})
    listed = server.get(bearer, "/auth/tokens").json()
    no_csrf_needed = server.post(bearer, "/presets", json={"name": "p", "spec": "a: 1\n"})
    revoked = server.request(ada, "DELETE", f"/auth/tokens/{created.json()['id']}")

    assert created.status_code == 201
    assert token.startswith("nbt_")
    assert [item["name"] for item in listed] == ["laptop"]
    assert "token" not in listed[0]
    assert no_csrf_needed.status_code == 201
    assert revoked.status_code == 204
    assert server.get(bearer, "/runs").status_code == 401


def test_deactivated_accounts_lose_access(server: Server) -> None:
    ada = server.add_user("ada")
    token = server.post(ada, "/auth/tokens", json={"name": "ci"}).json()["token"]
    server.request(server.users["admin"], "PATCH", "/users/ada", json={"active": False})

    assert server.get(ada, "/runs").status_code == 401
    assert (
        server.get(None, "/runs", headers={"Authorization": f"Bearer {token}"}).status_code == 401
    )
    assert (
        server.post(None, "/auth/login", json={"username": "ada", "password": PASSWORD}).status_code
        == 401
    )


def test_the_last_administrator_stays(server: Server) -> None:
    admin = server.users["admin"]
    demoted = server.request(admin, "PATCH", "/users/admin", json={"role": "user"})
    server.add_user("root", "admin")
    allowed = server.request(admin, "PATCH", "/users/admin", json={"role": "maintainer"})

    assert demoted.status_code == 409
    assert allowed.status_code == 200


def test_passwords_follow_the_policy_and_changing_one_ends_other_sessions(server: Server) -> None:
    admin = server.users["admin"]
    weak = server.post(admin, "/users", json={"username": "ben", "password": "password1234"})
    ada = server.add_user("ada")
    elsewhere = server.login("ada")
    wrong = server.post(ada, "/auth/password", json={"current": "nope", "new": "x" * 20})
    changed = server.post(
        ada, "/auth/password", json={"current": PASSWORD, "new": "a much better passphrase"}
    )

    assert weak.status_code == 422
    assert wrong.status_code == 403
    assert changed.status_code == 204
    assert server.get(ada, "/runs").status_code == 200
    assert server.get(elsewhere, "/runs").status_code == 401


def test_only_administrators_manage_accounts_and_targets(server: Server) -> None:
    ada = server.add_user("ada", "maintainer")

    assert (
        server.post(ada, "/users", json={"username": "x", "password": PASSWORD}).status_code == 403
    )
    assert server.post(ada, "/groups", json={"name": "team"}).status_code == 403
    assert server.get(ada, "/audit").status_code == 403
    assert server.request(ada, "PUT", "/targets/local/access", json={}).status_code == 403
    assert server.get(ada, "/users").status_code == 200


def test_targets_are_shared_with_groups(server: Server, runnable_spec: SpecFactory) -> None:
    admin = server.users["admin"]
    ada = server.add_user("ada")
    hidden = server.get(ada, "/targets").json()
    refused = server.post(ada, "/runs", json={"spec": runnable_spec("quick")})
    server.post(admin, "/groups", json={"name": "vision-team", "members": ["ada"]})
    share(server, ["vision-team"])
    shared = server.get(ada, "/targets").json()
    as_admin = server.get(admin, "/targets").json()

    assert hidden == []
    assert refused.status_code == 404
    assert [target["name"] for target in shared] == ["local"]
    assert shared[0]["access"] is None
    assert as_admin[0]["access"] == {"groups": ["vision-team"], "roots": []}
    assert server.post(ada, "/runs", json={"spec": runnable_spec("quick")}).status_code == 201


def test_data_roots_limit_what_users_reach(
    server: Server, runnable_spec: SpecFactory, tmp_path: Path
) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    (allowed / "train.jsonl").write_text("{}\n", encoding="utf-8")
    ada = server.add_user("ada")
    share(server, ["everyone"], [str(allowed)])
    listing = server.get(ada, "/targets/local/files")
    outside = server.get(ada, "/targets/local/files", params={"path": str(tmp_path)})
    escape = server.get(ada, "/targets/local/files", params={"path": f"{allowed}/../"})
    spec = runnable_spec("quick")
    outside_run = server.post(ada, "/runs", json={"spec": spec})
    spec["data"]["train"][0]["path"] = str(allowed / "train.jsonl")
    inside_run = server.post(ada, "/runs", json={"spec": spec})
    as_admin = server.get(
        server.users["admin"], "/targets/local/files", params={"path": str(tmp_path)}
    )

    assert listing.status_code == 200
    assert Path(listing.json()["path"]).resolve() == allowed.resolve()
    assert outside.status_code == 403
    assert escape.status_code == 403
    assert outside_run.status_code == 403
    assert inside_run.status_code == 201
    assert as_admin.status_code == 200


def test_project_roles_decide_who_runs_and_controls(
    server: Server, runnable_spec: SpecFactory
) -> None:
    admin = server.users["admin"]
    share(server, ["everyone"])
    lead = server.add_user("lead", "maintainer")
    ben = server.add_user("ben")
    cy = server.add_user("cy")
    dana = server.add_user("dana")
    server.post(admin, "/groups", json={"name": "reviewers", "members": ["cy"]})
    assert server.post(lead, "/projects", json={"name": "vision"}).status_code == 201
    server.request(
        lead,
        "PUT",
        "/projects/vision/members",
        json={"kind": "user", "name": "ben", "role": "user"},
    )
    server.request(
        lead,
        "PUT",
        "/projects/vision/members",
        json={"kind": "group", "name": "reviewers", "role": "viewer"},
    )

    def spec(name: str) -> dict[str, Any]:
        data = runnable_spec(name)
        data["metadata"]["project"] = "vision"
        return data

    bens = server.post(ben, "/runs", json={"spec": spec("hang")}).json()
    leads = server.post(lead, "/runs", json={"spec": spec("hang")}).json()

    assert bens["owner"] == "ben"
    assert server.post(cy, "/runs", json={"spec": spec("quick")}).status_code == 403
    assert server.get(cy, f"/runs/{bens['id']}").status_code == 200
    assert server.post(cy, f"/runs/{bens['id']}/cancel").status_code == 403
    assert server.get(dana, f"/runs/{bens['id']}").status_code == 404
    assert server.get(dana, "/runs").json() == []
    assert server.get(dana, "/projects/vision").status_code == 404
    assert server.post(ben, f"/runs/{leads['id']}/cancel").status_code == 403
    assert server.post(lead, f"/runs/{bens['id']}/cancel").status_code == 200
    assert server.post(ben, f"/runs/{leads['id']}/cancel").status_code == 403
    assert server.post(admin, f"/runs/{leads['id']}/cancel").status_code == 200
    assert server.get(cy, "/projects/vision").json()["role"] == "viewer"
    assert server.get(ben, "/projects").json()[0]["role"] == "user"
    assert (
        server.request(ben, "PATCH", "/projects/vision", json={"description": "x"}).status_code
        == 403
    )
    members = server.get(ben, "/projects/vision/members").json()
    assert {(m["kind"], m["name"], m["role"]) for m in members} == {
        ("user", "lead", "maintainer"),
        ("user", "ben", "user"),
        ("group", "reviewers", "viewer"),
    }


def test_users_cannot_create_projects_by_submitting(
    server: Server, runnable_spec: SpecFactory
) -> None:
    share(server, ["everyone"])
    ada = server.add_user("ada")
    lead = server.add_user("lead", "maintainer")
    spec = runnable_spec("quick")
    spec["metadata"]["project"] = "brand-new"

    assert server.post(ada, "/runs", json={"spec": spec}).status_code == 404
    assert server.post(lead, "/runs", json={"spec": spec}).status_code == 201
    assert server.get(lead, "/projects/brand-new").json()["role"] == "maintainer"


def test_personal_items_stay_private(server: Server, runnable_spec: SpecFactory) -> None:
    share(server, ["everyone"])
    ada = server.add_user("ada")
    ben = server.add_user("ben")
    preset = server.post(ada, "/presets", json={"name": "mine", "spec": "a: 1\n"}).json()
    same_name = server.post(ben, "/presets", json={"name": "mine", "spec": "a: 2\n"})
    run = server.post(ada, "/runs", json={"spec": runnable_spec("quick")}).json()

    assert same_name.status_code == 201
    assert server.get(ben, f"/presets/{preset['id']}").status_code == 404
    assert [item["owner"] for item in server.get(ben, "/presets").json()] == ["ben"]
    assert server.get(ben, f"/runs/{run['id']}").status_code == 404
    assert server.get(server.users["admin"], f"/runs/{run['id']}").status_code == 200


def test_exports_are_registered_and_audited_with_the_owner(
    server: Server, runnable_spec: SpecFactory
) -> None:
    share(server, ["everyone"])
    ada = server.add_user("ada")
    run = server.post(ada, "/runs", json={"spec": runnable_spec("exports")}).json()
    wait_for(server, ada, run["id"], {"succeeded"})
    models = server.get(ada, "/models").json()
    exported = audit_entries(server, action="model.exported")

    assert models
    assert {model["owner"] for model in models} == {"ada"}
    assert {entry["actor"] for entry in exported} == {"ada"}
    assert server.get(server.add_user("ben"), "/models").json() == []


def test_the_audit_log_records_actions_and_verifies(
    server: Server, runnable_spec: SpecFactory
) -> None:
    share(server, ["everyone"])
    ada = server.add_user("ada")
    run = server.post(ada, "/runs", json={"spec": runnable_spec("quick")}).json()
    server.get(ada, "/targets/local/files")
    server.get(ada, "/audit")
    actions = [entry["action"] for entry in audit_entries(server, actor="ada")]
    verification = server.get(server.users["admin"], "/audit/verify").json()

    assert "run.submitted" in actions
    assert "data.browsed" in actions
    assert "access.denied" in actions
    assert audit_entries(server, action="run.submitted")[0]["resource"] == f"run:{run['id']}"
    assert verification["valid"] is True
    assert verification["entries"] >= len(actions)


def test_streams_refuse_other_sites_and_hidden_runs(
    server: Server, runnable_spec: SpecFactory
) -> None:
    share(server, ["everyone"])
    ada = server.add_user("ada")
    ben = server.add_user("ben")
    run = server.post(ada, "/runs", json={"spec": runnable_spec("quick")}).json()
    path = f"/api/v1/runs/{run['id']}/events/stream"

    def close_code(user: User, origin: str) -> int | None:
        server.client.cookies.clear()
        headers = {"cookie": user.headers["Cookie"], "origin": origin}
        try:
            with server.client.websocket_connect(path, headers=headers) as socket:
                socket.receive_json()
        except WebSocketDisconnect as closed:
            return closed.code
        return None

    assert close_code(ada, "https://evil.example") == 1008
    assert close_code(ben, BASE_URL) == 4404
    assert close_code(ada, BASE_URL) is None


SWEEP_PLAN = {"parameters": [{"path": "training.hyperparameters.seed", "values": [1, 2]}]}


def test_outsiders_reach_nothing_of_others(server: Server, runnable_spec: SpecFactory) -> None:
    admin = server.users["admin"]
    server.post(admin, "/projects", json={"name": "classified-work"})
    spec = runnable_spec("exports")
    spec["metadata"]["project"] = "classified-work"
    run = server.post(admin, "/runs", json={"spec": spec}).json()
    wait_for(server, admin, run["id"], {"succeeded"})
    preset = server.post(
        admin, "/presets", json={"name": "p", "spec": "a: 1\n", "project": "classified-work"}
    ).json()
    model = server.get(admin, "/models").json()[0]
    server.post(admin, "/groups", json={"name": "insiders", "members": ["admin"]})
    token = server.post(admin, "/auth/tokens", json={"name": "t"}).json()
    outsider = server.add_user("outsider")
    secrets = {run["id"], preset["id"], model["id"], "classified-work", token["id"]}
    values = {
        "run_id": run["id"],
        "preset_id": preset["id"],
        "model_id": model["id"],
        "name": "classified-work",
        "token_id": token["id"],
        "username": "admin",
        "kind": "user",
        "member": "admin",
        "provider": "corp",
    }
    bodies: dict[tuple[str, str], Any] = {
        ("POST", "/runs"): {"spec": spec},
        ("POST", "/sweeps"): {"spec": spec, "plan": SWEEP_PLAN},
        ("POST", "/sweeps/preview"): {"spec": spec, "plan": SWEEP_PLAN},
        ("PATCH", "/runs/{run_id}"): {"priority": 1},
        ("POST", "/runs/{run_id}/generate"): {"messages": [{"role": "user", "content": "hi"}]},
        ("PUT", "/presets/{preset_id}"): {"name": "p", "spec": "a: 2\n"},
        ("PATCH", "/models/{model_id}"): {"tags": ["x"]},
        ("PATCH", "/projects/{name}"): {"description": "x"},
        ("PUT", "/projects/{name}/members"): {
            "kind": "user",
            "name": "outsider",
            "role": "maintainer",
        },
        ("PUT", "/targets/{name}/access"): {"groups": ["everyone"]},
        ("PUT", "/targets/{name}"): {"ssh": {"host": "x"}},
        ("POST", "/targets/{name}/trust"): {"fingerprint": "SHA256:abcdefgh"},
        ("POST", "/targets/{name}/estimate"): {"spec": spec},
        ("PATCH", "/users/{username}"): {"role": "user"},
        ("PATCH", "/groups/{name}"): {"members": ["outsider"]},
        ("POST", "/runs/{run_id}/free-space"): {"scope": "outputs"},
        ("PUT", "/quotas/{kind}/{name}"): {"max_concurrent_runs": 0},
    }
    harmless = {
        ("GET", "/auth/session"),
        ("POST", "/auth/logout"),
        ("GET", "/auth/tokens"),
        ("POST", "/auth/tokens"),
        ("GET", "/specs/schema"),
        ("POST", "/specs/validate"),
        ("GET", "/runs"),
        ("GET", "/projects"),
        ("GET", "/presets"),
        ("GET", "/models"),
        ("GET", "/targets"),
        ("GET", "/users"),
        ("GET", "/users/{username}"),
        ("GET", "/groups"),
        ("GET", "/groups/{name}"),
        ("GET", "/usage"),
        ("GET", "/health"),
    }
    reached: list[str] = []
    checked = 0
    document: dict[str, Any] = server.client.app.openapi()  # type: ignore[attr-defined]
    for full_path, operations in document["paths"].items():
        template = full_path.removeprefix("/api/v1")
        for method in (operation.upper() for operation in operations):
            if template in {"/auth/logout", "/auth/login"}:
                continue
            path = re.sub(r"\{(\w+)\}", lambda match: values[match[1]], template)
            if template.startswith("/targets/"):
                path = path.replace("classified-work", "local")
            if template.startswith("/groups/"):
                path = path.replace("classified-work", "insiders")
            response = server.request(
                outsider, method, path, json=bodies.get((method, template), {})
            )
            checked += 1
            if (method, template) in harmless:
                assert not any(secret in response.text for secret in secrets), (method, template)
            elif response.is_success:
                reached.append(f"{method} {template}")

    assert reached == []
    assert checked > 50
