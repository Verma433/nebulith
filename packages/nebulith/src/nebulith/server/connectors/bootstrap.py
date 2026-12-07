import asyncio
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from nebulith.protocol import TOKEN_ENV
from nebulith.server.agents import AgentError

PYTHON_VERSION = "3.12"
UV_INSTALLER = "https://astral.sh/uv/install.sh"
SUPPORTED_MACHINES = frozenset({"x86_64", "aarch64"})
COMMAND_TIMEOUT = 60.0
INSTALL_TIMEOUT = 900.0
STARTUP_TIMEOUT = 90.0
_POLL_SECONDS = 0.5
_LOG_LINES = 40


@dataclass(frozen=True, slots=True)
class CommandResult:
    exit_status: int
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        return self.exit_status == 0


class RemoteShell(Protocol):
    async def run(
        self, command: str, *, stdin: bytes | None = None, timeout: float = COMMAND_TIMEOUT
    ) -> CommandResult: ...


@dataclass(frozen=True, slots=True)
class RunningAgent:
    port: int
    pid: int


def remote_path(path: str) -> str:
    """A work folder for use inside double quotes, with a leading ~ expanded by the shell."""
    return "$HOME/" + path[2:] if path.startswith("~/") else path


class Bootstrap:
    """Prepares the agent on a remote Linux host (ADR-0014)."""

    def __init__(
        self,
        shell: RemoteShell,
        *,
        work_dir: str,
        version: str,
        python: str | None,
        wheel: Callable[[], Path],
        constraints: Path | None = None,
    ) -> None:
        self._shell = shell
        self._root = remote_path(work_dir)
        self._version = version
        self._python = python
        self._wheel = wheel
        self._constraints = constraints

    def path(self, *parts: str) -> str:
        return "/".join([self._root, *parts])

    async def check_platform(self) -> None:
        result = await self._shell.run("uname -sm")
        system, _, machine = result.stdout.strip().partition(" ")
        if not result.ok or system != "Linux" or machine not in SUPPORTED_MACHINES:
            found = result.stdout.strip() or result.stderr.strip()
            raise AgentError(f"remote targets must be Linux on x86_64 or aarch64, found {found}")

    async def interpreter(self) -> str:
        if self._python is not None:
            python = remote_path(self._python)
            found = await self._nebulith_version(python)
            if found != self._version:
                raise AgentError(
                    f"{self._python} runs nebulith {found or 'not at all'}; install "
                    f"nebulith[agent]=={self._version} there or leave the interpreter empty "
                    "for a managed environment"
                )
            return python
        python = self.path("agent", self._version, "bin", "python")
        if await self._nebulith_version(python) == self._version:
            return python
        await self._install(python)
        return python

    async def upload_constraints(self) -> str | None:
        if self._constraints is None:
            return None
        destination = self.path("engine-constraints.txt")
        await self._write(destination, self._constraints.read_bytes())
        return destination

    async def running_agent(self) -> RunningAgent | None:
        ready = await self._shell.run(f'cat "{self.path("agent.ready.json")}"')
        if not ready.ok:
            return None
        try:
            announced = json.loads(ready.stdout)
            agent = RunningAgent(port=int(announced["port"]), pid=int(announced["pid"]))
        except (ValueError, KeyError, TypeError):
            return None
        alive = await self._shell.run(f"kill -0 {agent.pid}")
        return agent if alive.ok else None

    async def stop_agent(self, agent: RunningAgent) -> None:
        pid = agent.pid
        await self._shell.run(
            f"kill {pid}; for i in $(seq 50); do kill -0 {pid} 2>/dev/null || exit 0; "
            f"sleep 0.2; done; kill -9 {pid}"
        )

    async def start_agent(self, python: str, token: str, constraints: str | None) -> RunningAgent:
        ready = self.path("agent.ready.json")
        await self._write(self.path("agent.token"), token.encode(), private=True)
        environment = f'{TOKEN_ENV}="$(cat "{self.path("agent.token")}")"'
        if constraints is not None:
            environment += f' NEBULITH_ENGINE_CONSTRAINTS="{constraints}"'
        runs = self.path("runs")
        command = (
            f'rm -f "{ready}" && mkdir -p "{runs}" && cd "{self._root}" && '
            f'{environment} setsid -f nohup "{python}" -m nebulith agent --runs-dir "{runs}" '
            f'--host 127.0.0.1 --port 0 --ready-file "{ready}" '
            f'>> "{self.path("agent.log")}" 2>&1 < /dev/null'
        )
        started = await self._shell.run(command)
        if not started.ok:
            raise AgentError(f"could not start the remote agent: {started.stderr.strip()}")
        deadline = time.monotonic() + STARTUP_TIMEOUT
        while time.monotonic() < deadline:
            agent = await self.running_agent()
            if agent is not None:
                return agent
            await asyncio.sleep(_POLL_SECONDS)
        raise AgentError(f"the remote agent did not start:\n{await self.log_tail()}")

    async def log_tail(self) -> str:
        result = await self._shell.run(f'tail -n {_LOG_LINES} "{self.path("agent.log")}"')
        return result.stdout.strip() or result.stderr.strip()

    async def _nebulith_version(self, python: str) -> str | None:
        result = await self._shell.run(f'"{python}" -m nebulith --version')
        return result.stdout.strip() if result.ok else None

    async def _install(self, python: str) -> None:
        uv = await self._uv()
        wheel = await asyncio.to_thread(self._wheel)
        remote_wheel = self.path("wheels", wheel.name)
        await self._write(remote_wheel, wheel.read_bytes())
        environment = self.path("agent", self._version)
        steps = [
            f'"{uv}" venv --python {PYTHON_VERSION} --allow-existing "{environment}"',
            f'"{uv}" pip install --python "{python}" "{remote_wheel}[agent]"',
        ]
        for step in steps:
            result = await self._shell.run(step, timeout=INSTALL_TIMEOUT)
            if not result.ok:
                raise AgentError(f"installing the remote agent failed: {_last_lines(result)}")
        if await self._nebulith_version(python) != self._version:
            raise AgentError("the remote agent environment did not install correctly")

    async def _uv(self) -> str:
        found = await self._shell.run(
            f'command -v uv || {{ test -x "{self.path("bin", "uv")}" && '
            f'echo "{self.path("bin", "uv")}"; }}'
        )
        if found.ok and found.stdout.strip():
            return found.stdout.strip().splitlines()[0]
        directory = self.path("bin")
        installer = (
            f'mkdir -p "{directory}" && '
            f"{{ curl -LsSf {UV_INSTALLER} || wget -qO- {UV_INSTALLER}; }} | "
            f'env UV_INSTALL_DIR="{directory}" UV_NO_MODIFY_PATH=1 sh'
        )
        result = await self._shell.run(installer, timeout=INSTALL_TIMEOUT)
        if not result.ok:
            raise AgentError(
                "uv is missing on the target and could not be installed; install uv there or "
                f"name an existing interpreter: {_last_lines(result)}"
            )
        return self.path("bin", "uv")

    async def _write(self, destination: str, data: bytes, *, private: bool = False) -> None:
        folder = destination.rsplit("/", 1)[0]
        mask = "umask 077 && " if private else ""
        command = f'{mask}mkdir -p "{folder}" && cat > "{destination}"'
        result = await self._shell.run(command, stdin=data)
        if not result.ok:
            raise AgentError(f"could not write {destination}: {result.stderr.strip()}")


def _last_lines(result: CommandResult) -> str:
    text = (result.stderr or result.stdout).strip().splitlines()
    return "\n".join(text[-_LOG_LINES:])


__all__ = ["Bootstrap", "CommandResult", "RemoteShell", "RunningAgent", "remote_path"]
