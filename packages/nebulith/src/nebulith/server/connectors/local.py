import asyncio
import json
import os
import secrets
import subprocess
import sys
import time
from pathlib import Path

import httpx

from nebulith.protocol import TOKEN_ENV
from nebulith.server.agents import AgentClient, AgentError

STARTUP_TIMEOUT_SECONDS = 60.0
STOP_TIMEOUT_SECONDS = 10.0
_POLL_SECONDS = 0.1
_LOG_TAIL_BYTES = 4000


class LocalAgentConnector:
    kind = "local"

    def __init__(
        self,
        runs_root: Path,
        state_dir: Path,
        *,
        python: str = sys.executable,
        startup_timeout: float = STARTUP_TIMEOUT_SECONDS,
    ) -> None:
        self._runs_root = runs_root
        self._state_dir = state_dir
        self._python = python
        self._startup_timeout = startup_timeout
        self._process: subprocess.Popen[bytes] | None = None
        self._client: AgentClient | None = None

    @property
    def log_file(self) -> Path:
        return self._state_dir / "agent.log"

    async def connect(self) -> AgentClient:
        self._state_dir.mkdir(parents=True, exist_ok=True)
        ready_file = self._state_dir / "agent.ready.json"
        ready_file.unlink(missing_ok=True)
        token = secrets.token_urlsafe(32)
        self._process = self._spawn(ready_file, token)
        host, port = await self._wait_until_ready(ready_file)
        http = httpx.AsyncClient(
            base_url=f"http://{host}:{port}", headers={"Authorization": f"Bearer {token}"}
        )
        self._client = AgentClient(http)
        await self._client.info()
        return self._client

    async def close(self) -> None:
        if self._client is not None:
            await self._client.close()
            self._client = None
        process, self._process = self._process, None
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            await asyncio.to_thread(process.wait, STOP_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            process.kill()

    def _spawn(self, ready_file: Path, token: str) -> subprocess.Popen[bytes]:
        command = [
            self._python,
            "-m",
            "nebulith",
            "agent",
            "--runs-dir",
            str(self._runs_root),
            "--ready-file",
            str(ready_file),
            "--parent-pid",
            str(os.getpid()),
        ]
        environment = os.environ | {TOKEN_ENV: token, "PYTHONUTF8": "1"}
        with self.log_file.open("ab") as log:
            return subprocess.Popen(  # noqa: S603
                command, stdout=log, stderr=subprocess.STDOUT, env=environment
            )

    async def _wait_until_ready(self, ready_file: Path) -> tuple[str, int]:
        deadline = time.monotonic() + self._startup_timeout
        while time.monotonic() < deadline:
            if ready_file.is_file():
                announced = json.loads(ready_file.read_text(encoding="utf-8"))
                return str(announced["host"]), int(announced["port"])
            if self._process is not None and self._process.poll() is not None:
                raise AgentError(f"local agent exited during start-up:\n{self._log_tail()}")
            await asyncio.sleep(_POLL_SECONDS)
        await self.close()
        raise AgentError(f"local agent did not start within {self._startup_timeout:.0f} s")

    def _log_tail(self) -> str:
        data = self.log_file.read_bytes() if self.log_file.is_file() else b""
        return data[-_LOG_TAIL_BYTES:].decode("utf-8", errors="replace")
