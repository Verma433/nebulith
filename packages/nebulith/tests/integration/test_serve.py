import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import psutil
import pytest
from websockets.sync.client import connect

from nebulith.spec import TrainingJob

TOKEN = "e2e-token"
pytestmark = pytest.mark.slow


@dataclass(frozen=True)
class Server:
    process: subprocess.Popen[bytes]
    base_url: str
    data_dir: Path

    def client(self) -> httpx.Client:
        return httpx.Client(
            base_url=f"{self.base_url}/api/v1",
            headers={"Authorization": f"Bearer {TOKEN}"},
            timeout=60,
        )

    def agent_pid(self) -> int:
        ready = self.data_dir / "agent" / "agent.ready.json"
        return int(json.loads(ready.read_text(encoding="utf-8"))["pid"])


def _wait_for_file(path: Path, process: subprocess.Popen[bytes], timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while not path.is_file():
        if process.poll() is not None or time.monotonic() > deadline:
            raise AssertionError(f"server did not start (exit code {process.poll()})")
        time.sleep(0.1)


@pytest.fixture
def server(tmp_path: Path) -> Iterator[Server]:
    ready = tmp_path / "server.ready.json"
    data_dir = tmp_path / "server"
    command = [
        sys.executable,
        "-m",
        "nebulith",
        "serve",
        "--port",
        "0",
        "--data-dir",
        str(data_dir),
        "--runs-dir",
        str(tmp_path / "runs"),
        "--ready-file",
        str(ready),
    ]
    environment = os.environ | {"NEBULITH_TOKEN": TOKEN, "PYTHONUTF8": "1"}
    with (tmp_path / "server.log").open("wb") as log:
        process = subprocess.Popen(  # noqa: S603
            command, stdout=log, stderr=subprocess.STDOUT, env=environment
        )
    try:
        _wait_for_file(ready, process, timeout=60)
        port = json.loads(ready.read_text(encoding="utf-8"))["port"]
        server = Server(process, f"http://127.0.0.1:{port}", data_dir)
        with server.client() as client:
            deadline = time.monotonic() + 60
            while not any(t["connected"] for t in _targets(client)):
                assert time.monotonic() < deadline, (tmp_path / "server.log").read_text()
                time.sleep(0.2)
        yield server
    finally:
        process.kill()
        process.wait()


def _targets(client: httpx.Client) -> list[dict[str, Any]]:
    try:
        return client.get("/targets").json()
    except httpx.TransportError:
        return []


def test_serve_trains_streams_and_cleans_up(
    server: Server, tiny_job: Callable[[dict[str, Any], str], TrainingJob]
) -> None:
    job = tiny_job(
        {
            "schema": "text",
            "train": [{"path": "../datasets/tiny-text.jsonl", "format": "jsonl"}],
            "preprocessing": {"max_seq_length": 64},
        },
        "served",
    )

    with server.client() as client:
        run = client.post("/runs", json={"spec": job.model_dump(mode="json", by_alias=True)})
        assert run.status_code == 201, run.text
        run_id = run.json()["id"]

        url = server.base_url.replace("http", "ws") + f"/api/v1/runs/{run_id}/events/stream"
        messages = []
        with connect(url, subprotocols=["nebulith.v1", f"bearer.{TOKEN}"]) as websocket:  # type: ignore[list-item]
            while not messages or messages[-1]["type"] != "end":
                messages.append(json.loads(websocket.recv(timeout=180)))

        stored = client.get(f"/runs/{run_id}/events").json()
        hardware = client.get("/targets/local/hardware").json()

    streamed = [event for message in messages for event in message.get("events", [])]
    assert messages[-1]["run"]["status"] == "succeeded", messages[-1]
    assert [event["seq"] for event in streamed] == [event["seq"] for event in stored]
    assert any(event["type"] == "artifact.created" for event in streamed)
    assert hardware["cpu"]["logical_cores"] > 0

    agent = psutil.Process(server.agent_pid())
    server.process.kill()
    server.process.wait()
    agent.wait(timeout=15)
