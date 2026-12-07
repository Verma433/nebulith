import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from nebulith.agent.api import create_app as create_agent_app
from nebulith.agent.launchers import Launcher
from nebulith.agent.registry import RunRegistry
from nebulith.cli import app as cli_app
from nebulith.server.agents import AgentClient
from nebulith.server.app import create_app
from nebulith.server.settings import ServerSettings

PASSWORD = "correct horse battery staple"
BASE_URL = "https://testserver"
FAKE_RUNNER = "nebulith_fake_runner"
COOKIE = "__Host-nebulith_session"


class LocalConnector:
    kind = "local"

    def __init__(self, runs_root: Path) -> None:
        registry = RunRegistry(Launcher(runs_root, runner=FAKE_RUNNER), grace_seconds=2)
        self._app = create_agent_app(registry, token="agent-token")

    async def connect(self) -> AgentClient:
        transport = httpx.ASGITransport(app=self._app)
        headers = {"Authorization": "Bearer agent-token"}
        return AgentClient(
            httpx.AsyncClient(transport=transport, base_url="http://agent", headers=headers)
        )

    async def close(self) -> None:
        pass


@dataclass
class User:
    name: str
    headers: dict[str, str] = field(default_factory=dict[str, str])


@dataclass
class Server:
    client: TestClient
    users: dict[str, User] = field(default_factory=dict[str, User])

    def request(self, user: User | None, method: str, path: str, **kwargs: Any) -> Any:
        self.client.cookies.clear()
        headers = (user.headers if user else {}) | kwargs.pop("headers", {})
        return self.client.request(method, f"/api/v1{path}", headers=headers, **kwargs)

    def get(self, user: User | None, path: str, **kwargs: Any) -> Any:
        return self.request(user, "GET", path, **kwargs)

    def post(self, user: User | None, path: str, **kwargs: Any) -> Any:
        return self.request(user, "POST", path, **kwargs)

    def login(self, name: str, password: str = PASSWORD) -> User:
        response = self.post(None, "/auth/login", json={"username": name, "password": password})
        assert response.status_code == 200, response.text
        cookie = response.cookies[COOKIE]
        user = User(
            name,
            {"Cookie": f"{COOKIE}={cookie}", "X-CSRF-Token": response.json()["csrf_token"]},
        )
        self.users[name] = user
        return user

    def add_user(self, name: str, role: str = "user") -> User:
        admin = self.users["admin"]
        response = self.post(
            admin, "/users", json={"username": name, "role": role, "password": PASSWORD}
        )
        assert response.status_code == 201, response.text
        return self.login(name)


def cli(*args: str, password: str | None = None) -> Any:
    return CliRunner().invoke(
        cli_app, list(args), input=f"{password}\n" if password is not None else None
    )


@contextmanager
def running_server(settings: ServerSettings) -> Iterator[Server]:
    """A multi-user server with an admin account, signed in as admin."""
    created = cli(
        "users",
        "add",
        "admin",
        "--role",
        "admin",
        "--password-stdin",
        "--data-dir",
        str(settings.data_dir),
        *(["--database-url", settings.database_url] if settings.database_url else []),
        password=PASSWORD,
    )
    assert created.exit_code == 0, created.output
    app = create_app(settings, {"local": LocalConnector(settings.runs_root)})
    with TestClient(app, base_url=BASE_URL) as client:
        running = Server(client)
        running.login("admin")
        yield running


def share(server: Server, groups: list[str], roots: list[str] | None = None) -> None:
    response = server.request(
        server.users["admin"],
        "PUT",
        "/targets/local/access",
        json={"groups": groups, "roots": roots or []},
    )
    assert response.status_code == 200, response.text


def wait_for(
    server: Server, user: User, run_id: str, statuses: set[str], timeout: float = 30
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        run = server.get(user, f"/runs/{run_id}").json()
        if run["status"] in statuses:
            return run
        time.sleep(0.1)
    raise AssertionError(f"run {run_id} never reached {statuses}")


def audit_entries(server: Server, **params: str) -> list[dict[str, Any]]:
    response = server.get(server.users["admin"], "/audit", params=params)
    assert response.status_code == 200, response.text
    return response.json()
