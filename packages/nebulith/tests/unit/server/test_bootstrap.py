import asyncio
import json
from collections.abc import Callable
from pathlib import Path

import pytest

from nebulith.server.agents import AgentError
from nebulith.server.connectors.bootstrap import (
    COMMAND_TIMEOUT,
    Bootstrap,
    CommandResult,
    RunningAgent,
    remote_path,
)

VERSION = "9.9.9"
ROOT = "$HOME/.nebulith"
OK = CommandResult(0, "", "")
FAILED = CommandResult(1, "", "not found")

Handler = Callable[[str, bytes | None], CommandResult | None]


class FakeShell:
    def __init__(self, *handlers: Handler) -> None:
        self.handlers = list(handlers)
        self.commands: list[str] = []
        self.files: dict[str, bytes] = {}

    async def run(
        self, command: str, *, stdin: bytes | None = None, timeout: float = COMMAND_TIMEOUT
    ) -> CommandResult:
        self.commands.append(command)
        if stdin is not None and "cat >" in command:
            self.files[command.rsplit('cat > "', 1)[1].rstrip('"')] = stdin
        for handler in self.handlers:
            result = handler(command, stdin)
            if result is not None:
                return result
        return FAILED

    def ran(self, fragment: str) -> list[str]:
        return [command for command in self.commands if fragment in command]


def answer(fragment: str, result: CommandResult) -> Handler:
    return lambda command, _stdin: result if fragment in command else None


def writes() -> Handler:
    return lambda command, _stdin: OK if "cat >" in command else None


@pytest.fixture
def wheel(tmp_path: Path) -> Path:
    path = tmp_path / f"nebulith-{VERSION}-py3-none-any.whl"
    path.write_bytes(b"wheel bytes")
    return path


def bootstrap(shell: FakeShell, wheel: Path, **options: object) -> Bootstrap:
    settings: dict[str, object] = {
        "work_dir": "~/.nebulith",
        "version": VERSION,
        "python": None,
        "wheel": lambda: wheel,
    }
    return Bootstrap(shell, **(settings | options))  # pyright: ignore[reportArgumentType]


def test_remote_paths_expand_the_home_folder() -> None:
    assert remote_path("~/.nebulith") == ROOT
    assert remote_path("/scratch/nebulith") == "/scratch/nebulith"


@pytest.mark.parametrize("platform", ["Darwin arm64", "Linux armv7l", ""])
def test_only_linux_on_64_bit_is_supported(wheel: Path, platform: str) -> None:
    shell = FakeShell(answer("uname", CommandResult(0, platform, "")))
    with pytest.raises(AgentError, match="must be Linux"):
        asyncio.run(bootstrap(shell, wheel).check_platform())


def test_linux_passes_the_platform_check(wheel: Path) -> None:
    shell = FakeShell(answer("uname", CommandResult(0, "Linux aarch64\n", "")))
    asyncio.run(bootstrap(shell, wheel).check_platform())


def test_an_existing_interpreter_must_run_the_same_version(wheel: Path) -> None:
    shell = FakeShell(answer("--version", CommandResult(0, "0.0.1\n", "")))
    with pytest.raises(AgentError, match=r"runs nebulith 0\.0\.1"):
        asyncio.run(bootstrap(shell, wheel, python="/opt/env/bin/python").interpreter())


def test_an_existing_interpreter_is_used_as_is(wheel: Path) -> None:
    shell = FakeShell(answer("--version", CommandResult(0, f"{VERSION}\n", "")))
    python = asyncio.run(bootstrap(shell, wheel, python="~/env/bin/python").interpreter())

    assert python == "$HOME/env/bin/python"
    assert not shell.ran("pip install")


def test_a_ready_managed_environment_is_reused(wheel: Path) -> None:
    shell = FakeShell(answer("--version", CommandResult(0, VERSION, "")))
    python = asyncio.run(bootstrap(shell, wheel).interpreter())

    assert python == f"{ROOT}/agent/{VERSION}/bin/python"
    assert not shell.ran("pip install")


def test_the_managed_environment_installs_uv_and_the_uploaded_wheel(wheel: Path) -> None:
    installed: list[bool] = []

    def version(command: str, _stdin: bytes | None) -> CommandResult | None:
        if "--version" not in command:
            return None
        return CommandResult(0, VERSION, "") if installed else FAILED

    def pip(command: str, _stdin: bytes | None) -> CommandResult | None:
        if "pip install" not in command:
            return None
        installed.append(True)
        return OK

    shell = FakeShell(
        version, pip, writes(), answer("astral.sh", OK), answer("venv --python 3.12", OK)
    )
    python = asyncio.run(bootstrap(shell, wheel).interpreter())

    uv = f"{ROOT}/bin/uv"
    remote_wheel = f"{ROOT}/wheels/{wheel.name}"
    assert python == f"{ROOT}/agent/{VERSION}/bin/python"
    assert shell.files[remote_wheel] == b"wheel bytes"
    assert shell.ran(f'env UV_INSTALL_DIR="{ROOT}/bin"')
    assert shell.ran(f'"{uv}" venv --python 3.12 --allow-existing "{ROOT}/agent/{VERSION}"')
    assert shell.ran(f'"{uv}" pip install --python "{python}" "{remote_wheel}[agent]"')


def test_an_existing_uv_on_the_host_is_used(wheel: Path) -> None:
    installed: list[bool] = []

    def version(command: str, _stdin: bytes | None) -> CommandResult | None:
        if "--version" not in command:
            return None
        return CommandResult(0, VERSION, "") if installed else FAILED

    def pip(command: str, _stdin: bytes | None) -> CommandResult | None:
        if "pip install" in command:
            installed.append(True)
            return OK
        return None

    shell = FakeShell(
        version,
        pip,
        writes(),
        answer("command -v uv", CommandResult(0, "/usr/local/bin/uv\n", "")),
        answer("venv", OK),
    )
    asyncio.run(bootstrap(shell, wheel).interpreter())

    assert not shell.ran("astral.sh")
    assert shell.ran('"/usr/local/bin/uv" venv')


def test_a_failed_install_reports_the_installer_output(wheel: Path) -> None:
    shell = FakeShell(
        answer("--version", FAILED),
        writes(),
        answer("command -v uv", CommandResult(0, "/usr/bin/uv", "")),
        answer("venv", CommandResult(2, "", "no Python 3.12 download for this host")),
    )
    with pytest.raises(AgentError, match=r"no Python 3\.12 download"):
        asyncio.run(bootstrap(shell, wheel).interpreter())


def test_the_agent_starts_detached_with_its_token_in_a_private_file(wheel: Path) -> None:
    started: list[bool] = []
    ready = json.dumps({"host": "127.0.0.1", "port": 41000, "pid": 4242})

    def start(command: str, _stdin: bytes | None) -> CommandResult | None:
        if "nohup" in command:
            started.append(True)
            return OK
        return None

    def read_ready(command: str, _stdin: bytes | None) -> CommandResult | None:
        if "agent.ready.json" in command and command.startswith("cat"):
            return CommandResult(0, ready, "") if started else FAILED
        return None

    shell = FakeShell(start, read_ready, writes(), answer("kill -0 4242", OK))
    agent = asyncio.run(
        bootstrap(shell, wheel).start_agent("/env/python", "secret-token", "/c.txt")
    )

    assert agent == RunningAgent(port=41000, pid=4242)
    assert shell.files[f"{ROOT}/agent.token"] == b"secret-token"
    assert shell.ran("umask 077")[0].endswith(f'cat > "{ROOT}/agent.token"')
    command = shell.ran("nohup")[0]
    assert "secret-token" not in command
    assert "setsid -f nohup" in command
    assert "--host 127.0.0.1 --port 0" in command
    assert 'NEBULITH_ENGINE_CONSTRAINTS="/c.txt"' in command


@pytest.mark.parametrize(
    ("ready", "alive"),
    [
        (CommandResult(0, '{"port": 1, "pid": 7}', ""), FAILED),
        (CommandResult(0, "not json", ""), OK),
        (CommandResult(0, '{"port": 1}', ""), OK),
        (FAILED, OK),
    ],
)
def test_a_dead_or_unreadable_agent_is_not_reused(
    wheel: Path, ready: CommandResult, alive: CommandResult
) -> None:
    shell = FakeShell(answer("agent.ready.json", ready), answer("kill -0", alive))
    assert asyncio.run(bootstrap(shell, wheel).running_agent()) is None


def test_constraints_are_uploaded_when_the_release_has_them(wheel: Path, tmp_path: Path) -> None:
    constraints = tmp_path / "engine-constraints.txt"
    constraints.write_bytes(b"torch==2.14.1\n")
    shell = FakeShell(writes())

    uploaded = asyncio.run(bootstrap(shell, wheel, constraints=constraints).upload_constraints())

    assert uploaded == f"{ROOT}/engine-constraints.txt"
    assert shell.files[f"{ROOT}/engine-constraints.txt"] == b"torch==2.14.1\n"
    assert asyncio.run(bootstrap(FakeShell(), wheel).upload_constraints()) is None
