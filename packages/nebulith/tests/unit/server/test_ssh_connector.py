import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from nebulith.server.agents import AgentError, HostKeyChangedError, HostKeyUntrustedError
from nebulith.server.connectors.ssh import SshAgentConnector
from nebulith.server.schemas import SshSettings


@pytest.fixture(autouse=True)
def isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "user"
    (home / ".ssh").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: home))
    return home


def connector(server: Any, known_hosts: Path) -> SshAgentConnector:
    return SshAgentConnector(
        SshSettings.model_validate({"host": "127.0.0.1", "port": server.port}),
        token="agent-token",
        known_hosts=known_hosts,
        wheel=lambda: known_hosts,
    )


def test_an_unknown_host_key_is_reported_with_its_fingerprint(
    ssh_server: Callable[..., Any], tmp_path: Path
) -> None:
    server = ssh_server()
    with pytest.raises(HostKeyUntrustedError) as raised:
        asyncio.run(connector(server, tmp_path / "known_hosts").connect())

    assert raised.value.fingerprint == server.fingerprint
    assert raised.value.fingerprint.startswith("SHA256:")


def test_a_trusted_key_lets_the_connection_through(
    ssh_server: Callable[..., Any], tmp_path: Path
) -> None:
    server = ssh_server()
    known_hosts = tmp_path / "known_hosts"
    ssh = connector(server, known_hosts)

    async def scenario() -> None:
        await ssh.trust(server.fingerprint)
        try:
            await ssh.connect()
        finally:
            await ssh.close()

    with pytest.raises(AgentError, match="must be Linux"):
        asyncio.run(scenario())
    assert known_hosts.read_text(encoding="utf-8").startswith(f"[127.0.0.1]:{server.port} ")


def test_a_key_is_only_trusted_with_the_fingerprint_it_presents(
    ssh_server: Callable[..., Any], tmp_path: Path
) -> None:
    server = ssh_server()
    known_hosts = tmp_path / "known_hosts"
    with pytest.raises(HostKeyChangedError, match="changed while you were confirming"):
        asyncio.run(connector(server, known_hosts).trust("SHA256:something-else"))

    assert not known_hosts.exists() or known_hosts.read_text(encoding="utf-8") == ""


def test_a_changed_host_key_is_refused(
    ssh_server: Callable[..., Any], tmp_path: Path, isolated_home: Path
) -> None:
    import asyncssh  # noqa: PLC0415

    server = ssh_server()
    previous = asyncssh.generate_private_key("ssh-ed25519").export_public_key("openssh").decode()
    (isolated_home / ".ssh" / "known_hosts").write_text(
        f"[127.0.0.1]:{server.port} {previous}", encoding="utf-8"
    )
    ssh = connector(server, tmp_path / "known_hosts")

    with pytest.raises(HostKeyChangedError, match="connecting is refused"):
        asyncio.run(ssh.connect())
    with pytest.raises(HostKeyChangedError, match="already has a different trusted key"):
        asyncio.run(ssh.trust(server.fingerprint))
