import asyncio
import os
import shlex
import warnings
from collections.abc import Callable
from pathlib import Path

import httpx

from nebulith import __version__
from nebulith.server.agents import (
    AgentClient,
    AgentError,
    AgentRejectedError,
    AgentUnavailableError,
    HostKeyChangedError,
    HostKeyUntrustedError,
)
from nebulith.server.connectors.bootstrap import COMMAND_TIMEOUT, Bootstrap, CommandResult
from nebulith.server.schemas import SshSettings

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import asyncssh

CONNECT_TIMEOUT_SECONDS = 20.0
HTTP_UNAUTHORIZED = 401
_SIGNALLED = 255


class AsyncsshShell:
    """Runs POSIX shell commands over an SSH connection, whatever the user's login shell."""

    def __init__(self, connection: asyncssh.SSHClientConnection) -> None:
        self._connection = connection

    async def run(
        self, command: str, *, stdin: bytes | None = None, timeout: float = COMMAND_TIMEOUT
    ) -> CommandResult:
        try:
            result = await asyncio.wait_for(
                self._connection.run(
                    f"sh -c {shlex.quote(command)}", input=stdin, encoding=None, check=False
                ),
                timeout,
            )
        except TimeoutError as exc:
            raise AgentError(f"a command on the target timed out after {timeout:.0f} s") from exc
        except (OSError, asyncssh.Error) as exc:
            raise AgentUnavailableError(f"the SSH connection failed: {exc}") from exc
        return CommandResult(
            exit_status=_SIGNALLED if result.exit_status is None else result.exit_status,
            stdout=_text(result.stdout),
            stderr=_text(result.stderr),
        )


class SshAgentConnector:
    """Connects to an agent on a remote Linux host through an SSH tunnel (ADR-0014)."""

    kind = "ssh"

    def __init__(
        self,
        settings: SshSettings,
        *,
        token: str,
        known_hosts: Path,
        wheel: Callable[[], Path],
        constraints: Path | None = None,
        version: str = __version__,
        user_known_hosts: bool = True,
    ) -> None:
        self._settings = settings
        self._user_known_hosts = user_known_hosts
        self._token = token
        self._known_hosts = known_hosts
        self._wheel = wheel
        self._constraints = constraints
        self._version = version
        self._connection: asyncssh.SSHClientConnection | None = None
        self._listener: asyncssh.SSHListener | None = None
        self._client: AgentClient | None = None

    async def connect(self) -> AgentClient:
        await self.close()
        connection = await self._open()
        self._connection = connection
        bootstrap = self._bootstrap(connection)
        await bootstrap.check_platform()
        python = await bootstrap.interpreter()
        constraints = await bootstrap.upload_constraints()
        running = await bootstrap.running_agent()
        if running is not None:
            client = await self._attach(running.port)
            if client is not None:
                return client
            await bootstrap.stop_agent(running)
        started = await bootstrap.start_agent(python, self._token, constraints)
        client = await self._attach(started.port)
        if client is None:
            raise AgentError(f"the remote agent did not answer:\n{await bootstrap.log_tail()}")
        return client

    async def close(self) -> None:
        client, self._client = self._client, None
        if client is not None:
            await client.close()
        listener, self._listener = self._listener, None
        if listener is not None:
            listener.close()
        connection, self._connection = self._connection, None
        if connection is not None:
            connection.close()
            await connection.wait_closed()

    async def stop_agent(self) -> None:
        """Stops the remote agent, for a target that is being removed."""
        connection = self._connection
        if connection is None:
            return
        bootstrap = self._bootstrap(connection)
        running = await bootstrap.running_agent()
        if running is not None:
            await bootstrap.stop_agent(running)

    async def host_key_fingerprint(self) -> str:
        key = await self._server_key()
        return key.get_fingerprint("sha256")

    async def trust(self, fingerprint: str) -> None:
        """Records the host key if it still has the fingerprint the user confirmed."""
        key = await self._server_key()
        presented = key.get_fingerprint("sha256")
        if presented != fingerprint:
            raise HostKeyChangedError(
                f"the host key changed while you were confirming it; it is now {presented}"
            )
        if self._has_other_key():
            raise HostKeyChangedError(
                f"{self._settings.host} already has a different trusted key; remove the old "
                "entry from known_hosts if the change is expected"
            )
        self._known_hosts.parent.mkdir(parents=True, exist_ok=True)
        line = f"{self._host_pattern()} {key.export_public_key('openssh').decode().strip()}\n"
        with self._known_hosts.open("a", encoding="utf-8") as file:
            file.write(line)

    def _bootstrap(self, connection: asyncssh.SSHClientConnection) -> Bootstrap:
        return Bootstrap(
            AsyncsshShell(connection),
            work_dir=self._settings.work_dir,
            version=self._version,
            python=self._settings.python,
            wheel=self._wheel,
            constraints=self._constraints,
        )

    async def _open(self) -> asyncssh.SSHClientConnection:
        settings = self._settings
        options: dict[str, object] = {
            "port": settings.port,
            "known_hosts": self._known_hosts_files(),
            "keepalive_interval": settings.keepalive_seconds,
            "connect_timeout": CONNECT_TIMEOUT_SECONDS,
        }
        if settings.user:
            options["username"] = settings.user
        if settings.identity_file:
            options["client_keys"] = [str(Path(settings.identity_file).expanduser())]
        try:
            return await asyncssh.connect(settings.host, **options)  # pyright: ignore[reportArgumentType]
        except asyncssh.HostKeyNotVerifiable as exc:
            if self._has_other_key():
                raise HostKeyChangedError(
                    f"the host key of {settings.host} changed; connecting is refused"
                ) from exc
            raise HostKeyUntrustedError(settings.host, await self.host_key_fingerprint()) from exc
        except asyncssh.PermissionDenied as exc:
            raise AgentError(
                f"{settings.host} refused the SSH keys; add your public key to "
                "~/.ssh/authorized_keys on the target or set the identity file"
            ) from exc
        except (OSError, asyncssh.Error) as exc:
            raise AgentUnavailableError(f"could not connect to {settings.host}: {exc}") from exc

    async def _attach(self, port: int) -> AgentClient | None:
        connection = self._connection
        if connection is None:
            raise AgentUnavailableError("the SSH connection closed")
        listener = await connection.forward_local_port("127.0.0.1", 0, "127.0.0.1", port)
        client = AgentClient(
            httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{listener.get_port()}",
                headers={"Authorization": f"Bearer {self._token}"},
            )
        )
        try:
            info = await client.info()
        except AgentRejectedError as exc:
            if exc.status_code != HTTP_UNAUTHORIZED:
                raise
            info = None
        except AgentUnavailableError:
            info = None
        if info is None or info.version != self._version:
            await client.close()
            listener.close()
            return None
        self._listener, self._client = listener, client
        return client

    async def _server_key(self) -> asyncssh.SSHKey:
        try:
            key = await asyncssh.get_server_host_key(self._settings.host, self._settings.port)
        except (OSError, asyncssh.Error) as exc:
            raise AgentUnavailableError(
                f"could not reach {self._settings.host} to read its host key: {exc}"
            ) from exc
        if key is None:
            raise AgentUnavailableError(f"{self._settings.host} presented no host key")
        return key

    def _known_hosts_files(self) -> list[str]:
        self._known_hosts.parent.mkdir(parents=True, exist_ok=True)
        self._known_hosts.touch(exist_ok=True)
        files = [self._known_hosts]
        if self._user_known_hosts:
            files.insert(0, Path.home() / ".ssh" / "known_hosts")
        return [str(path) for path in files if path.is_file()]

    def _has_other_key(self) -> bool:
        settings = self._settings
        for path in self._known_hosts_files():
            try:
                trusted = asyncssh.read_known_hosts(path).match(settings.host, "", settings.port)
            except (OSError, ValueError, asyncssh.Error):
                continue
            if trusted[0]:
                return True
        return False

    def _host_pattern(self) -> str:
        host, port = self._settings.host, self._settings.port
        return host if port == 22 else f"[{host}]:{port}"


def ensure_key_pair(private: Path) -> str:
    """The OpenSSH public key of a key pair kept at this path, created when missing."""
    public = private.with_name(f"{private.name}.pub")
    if not private.is_file() or not public.is_file():
        private.parent.mkdir(parents=True, exist_ok=True)
        key = asyncssh.generate_private_key("ssh-ed25519", comment="nebulith")  # pyright: ignore[reportUnknownMemberType]
        key.write_private_key(str(private))  # pyright: ignore[reportUnknownMemberType]
        if os.name == "posix":
            private.chmod(0o600)
        public.write_bytes(key.export_public_key("openssh"))
    return public.read_text(encoding="utf-8").strip()


def _text(data: object) -> str:
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return data if isinstance(data, str) else ""
