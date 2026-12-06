import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from nebulith.server.app import create_app
from nebulith.server.openapi import openapi_document
from nebulith.server.settings import ServerSettings
from nebulith.server.web import WebApp

ROOT = Path(__file__).parents[5]
TOKEN = "web-token"


@pytest.fixture
def web_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "dist"
    (directory / "assets").mkdir(parents=True)
    (directory / "index.html").write_text("<!doctype html><div id=root></div>", "utf-8")
    (directory / "assets" / "app.js").write_text("console.log(1)", "utf-8")
    return directory


def _client(
    tmp_path: Path, *, web_dir: Path | None = None, allowed_origins: tuple[str, ...] = ()
) -> TestClient:
    settings = ServerSettings(
        token=TOKEN,
        data_dir=tmp_path / "server",
        runs_root=tmp_path / "runs",
        web_dir=web_dir,
        allowed_origins=allowed_origins,
    )
    return TestClient(create_app(settings, connectors={}))


def test_web_ui_is_served_with_client_side_routes(tmp_path: Path, web_dir: Path) -> None:
    client = _client(tmp_path, web_dir=web_dir)

    index = client.get("/")
    deep_link = client.get("/runs/abc")
    asset = client.get("/assets/app.js")

    assert index.status_code == deep_link.status_code == asset.status_code == 200
    assert deep_link.text == index.text
    assert "default-src 'self'" in index.headers["content-security-policy"]
    assert asset.text == "console.log(1)"


def test_unknown_api_paths_stay_404(tmp_path: Path, web_dir: Path) -> None:
    client = _client(tmp_path, web_dir=web_dir)

    assert client.get("/api/v1/nope").status_code == 404
    assert client.get("/api/v1/health").json()["status"] == "ok"


def test_web_dir_without_a_build_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="build the web UI"):
        WebApp(tmp_path)


def test_cors_allows_only_configured_origins(tmp_path: Path) -> None:
    client = _client(tmp_path, allowed_origins=("tauri://localhost",))
    preflight = {
        "Access-Control-Request-Method": "GET",
        "Access-Control-Request-Headers": "authorization",
    }

    allowed = client.options("/api/v1/runs", headers={"Origin": "tauri://localhost", **preflight})
    denied = client.options("/api/v1/runs", headers={"Origin": "https://evil.example", **preflight})

    assert allowed.headers["access-control-allow-origin"] == "tauri://localhost"
    assert "access-control-allow-origin" not in denied.headers


def test_openapi_types_hardware_and_estimates() -> None:
    document = openapi_document()
    schemas = document["components"]["schemas"]
    hardware = document["paths"]["/api/v1/targets/{name}/hardware"]["get"]["responses"]["200"]

    assert {"HardwareSnapshot", "EstimateReport", "RunOut", "Event"} <= set(schemas)
    assert hardware["content"]["application/json"]["schema"]["$ref"].endswith("HardwareSnapshot")


def test_generated_web_contracts_are_current() -> None:
    result = subprocess.run(  # noqa: S603
        [sys.executable, str(ROOT / "scripts" / "codegen.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, f"run scripts/codegen.py and commit the result:\n{result.stdout}"
