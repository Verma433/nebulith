"""Cloud targets: GPU instances that a provider plugin starts when runs wait (ADR-0029)."""

import asyncio
import contextlib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol, cast, runtime_checkable

from pydantic import ValidationError
from sqlalchemy import delete, select

from nebulith.plugins import (
    CloudProvider,
    Group,
    Instance,
    InstanceRequest,
    InstanceState,
    PluginError,
    load,
)
from nebulith.server.agents import (
    AgentClient,
    AgentError,
    AgentUnavailableError,
    HostKeyUntrustedError,
)
from nebulith.server.connectors import AgentConnector
from nebulith.server.connectors.ssh import ensure_key_pair
from nebulith.server.db import CloudInstanceRecord, Database
from nebulith.server.quotas import month_start
from nebulith.server.schemas import CloudInstance, CloudSettings, CloudStatus, SshSettings

POLL_SECONDS = 10.0
PROVIDER_TIMEOUT_SECONDS = 120.0
KEY_FILE = "id_ed25519"
MAX_INSTANCE_NAME = 64

SshFactory = Callable[[SshSettings, Path], AgentConnector]
ProviderLookup = Callable[[str], CloudProvider]


class CloudTargetError(ValueError):
    """Cloud settings this control plane cannot use, such as a missing provider plugin."""


class InstanceStoppedError(AgentError):
    """The target has no instance and should not start one now."""


@runtime_checkable
class _Trusting(Protocol):
    async def trust(self, fingerprint: str) -> None: ...


@dataclass(frozen=True, slots=True, kw_only=True)
class OpenInstance:
    id: str
    launched_at: datetime
    state: InstanceState = InstanceState.PENDING
    host: str | None = None
    port: int = 22
    user: str | None = None
    host_key: str | None = None
    hourly_price: float | None = None
    message: str | None = None

    def describe(self) -> CloudInstance:
        return CloudInstance(
            id=self.id,
            state=self.state.value,
            host=self.host,
            hourly_price=self.hourly_price,
            launched_at=self.launched_at,
            message=self.message,
        )


def registry_provider(name: str) -> CloudProvider:
    try:
        return cast(CloudProvider, load(Group.PROVIDERS, name))
    except PluginError as exc:
        raise CloudTargetError(str(exc)) from exc


class InstanceLedger:
    """Every instance a cloud target started, with when it started and stopped."""

    def __init__(self, db: Database) -> None:
        self._db = db

    async def current(self, target: str) -> OpenInstance | None:
        query = select(CloudInstanceRecord).where(
            CloudInstanceRecord.target == target, CloudInstanceRecord.terminated_at.is_(None)
        )
        async with self._db.session() as session:
            record = (await session.scalars(query)).first()
        if record is None:
            return None
        return OpenInstance(
            id=record.instance_id,
            launched_at=record.launched_at,
            host=record.host,
            port=record.port,
            user=record.user,
            host_key=record.host_key,
            hourly_price=record.hourly_price,
        )

    async def launched(self, target: str, provider: str, instance: Instance, at: datetime) -> None:
        async with self._db.session() as session:
            session.add(
                CloudInstanceRecord(
                    target=target,
                    instance_id=instance.id,
                    provider=provider,
                    host=instance.host,
                    port=instance.port,
                    user=instance.user,
                    host_key=instance.host_key,
                    hourly_price=instance.hourly_price,
                    launched_at=at,
                )
            )
            await session.commit()

    async def running(self, target: str, instance: Instance) -> None:
        async with self._db.session() as session:
            record = await session.get(CloudInstanceRecord, (target, instance.id))
            if record is not None:
                record.host = instance.host
                record.port = instance.port
                record.user = instance.user or record.user
                record.host_key = instance.host_key
                record.hourly_price = instance.hourly_price
                await session.commit()

    async def terminated(self, target: str, instance_id: str, at: datetime) -> None:
        async with self._db.session() as session:
            record = await session.get(CloudInstanceRecord, (target, instance_id))
            if record is not None and record.terminated_at is None:
                record.terminated_at = at
                await session.commit()

    async def hours(self, target: str, since: datetime, now: datetime) -> float:
        query = select(CloudInstanceRecord).where(
            CloudInstanceRecord.target == target,
            (CloudInstanceRecord.terminated_at.is_(None))
            | (CloudInstanceRecord.terminated_at > since),
        )
        async with self._db.session() as session:
            records = (await session.scalars(query)).all()
        seconds = 0.0
        for record in records:
            start = max(record.launched_at, since)
            end = min(record.terminated_at or now, now)
            seconds += max((end - start).total_seconds(), 0.0)
        return seconds / 3600

    async def forget(self, target: str) -> None:
        async with self._db.session() as session:
            await session.execute(
                delete(CloudInstanceRecord).where(CloudInstanceRecord.target == target)
            )
            await session.commit()


class CloudConnector:
    """Reaches the agent on the target's instance, starting the instance when it is wanted."""

    kind = "cloud"

    def __init__(
        self,
        target: str,
        settings: CloudSettings,
        *,
        provider: CloudProvider,
        ledger: InstanceLedger,
        folder: Path,
        ssh: SshFactory,
        poll_interval: float = POLL_SECONDS,
    ) -> None:
        try:
            self.options: Any = provider.parse_options(settings.options)
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(part) for part in error['loc']) or 'options'}: {error['msg']}"
                for error in exc.errors()
            )
            raise CloudTargetError(f"invalid {settings.provider} options: {problems}") from exc
        self.target = target
        self.settings = settings
        self.wanted = False
        self.provisioning = False
        self.instance: OpenInstance | None = None
        self.hours = 0.0
        self.idle_since: datetime | None = None
        self.lost: str | None = None
        self.refused: str | None = None
        self._provider = provider
        self._ledger = ledger
        self._folder = folder
        self._ssh = ssh
        self._poll_interval = poll_interval
        self._connector: AgentConnector | None = None
        self.public_key = ensure_key_pair(folder / KEY_FILE)

    @property
    def known_hosts(self) -> Path:
        return self._folder / "known_hosts"

    async def restore(self) -> None:
        self.instance = await self._ledger.current(self.target)
        self.wanted = self.instance is not None
        await self.refresh_usage()

    async def refresh_usage(self) -> None:
        now = _now()
        self.hours = await self._ledger.hours(self.target, month_start(now), now)

    def refusal(self) -> str | None:
        """Why the target starts no instance: a price above its limit, or its used-up hours."""
        if self.refused is not None:
            return self.refused
        limit = self.settings.max_hours_per_month
        if limit is None or self.hours < limit:
            return None
        return f"target {self.target} has used its {limit:g} instance hours this month"

    def status(self) -> CloudStatus:
        return CloudStatus(
            public_key=self.public_key,
            instance=self.instance.describe() if self.instance else None,
            hours_this_month=round(self.hours, 4),
            idle_since=self.idle_since,
        )

    def take_lost(self) -> str | None:
        lost, self.lost = self.lost, None
        return lost

    async def connect(self) -> AgentClient:
        await self.close()
        instance = await self._ready()
        if instance.host_key and not self.known_hosts.is_file():
            pattern = instance.host if instance.port == 22 else f"[{instance.host}]:{instance.port}"
            self.known_hosts.write_text(f"{pattern} {instance.host_key}\n", encoding="utf-8")
        connector = self._ssh(self._ssh_settings(instance), self.known_hosts)
        self._connector = connector
        try:
            return await connector.connect()
        except HostKeyUntrustedError as exc:
            if instance.host_key or not isinstance(connector, _Trusting):
                raise
            await connector.trust(exc.fingerprint)
            return await connector.connect()

    async def close(self) -> None:
        connector, self._connector = self._connector, None
        if connector is not None:
            await connector.close()

    async def terminate(self) -> None:
        """Stops the instance and deletes it, with every file it holds."""
        await self.close()
        self.wanted = False
        instance = self.instance
        if instance is None:
            return
        try:
            await _call(self._provider.terminate, instance.id, self.options)
        except Exception as exc:
            raise AgentUnavailableError(
                f"{self.settings.provider} could not stop instance {instance.id}: {exc}"
            ) from exc
        self.instance = None
        await self._ledger.terminated(self.target, instance.id, _now())
        with contextlib.suppress(OSError):
            self.known_hosts.unlink(missing_ok=True)

    async def _ready(self) -> OpenInstance:
        if self.instance is None:
            if not self.wanted:
                raise InstanceStoppedError("no instance is running; one starts when a run waits")
            if (reason := self.refusal()) is not None:
                self.wanted = False
                raise InstanceStoppedError(reason)
            await self._launch()
        self.provisioning = True
        try:
            return await self._wait_until_running()
        finally:
            self.provisioning = False

    async def _launch(self) -> None:
        now = _now()
        name = f"nebulith-{self.target}-{now:%Y%m%d%H%M%S}"[-MAX_INSTANCE_NAME:]
        request = InstanceRequest(
            target=self.target, name=name, ssh_public_key=self.public_key, options=self.options
        )
        try:
            launched = await _call(self._provider.launch, request)
        except Exception as exc:
            raise AgentUnavailableError(
                f"{self.settings.provider} could not start an instance: {exc}"
            ) from exc
        with contextlib.suppress(OSError):
            self.known_hosts.unlink(missing_ok=True)
        await self._ledger.launched(self.target, self.settings.provider, launched, now)
        self.instance = _open(launched, now)

    async def _wait_until_running(self) -> OpenInstance:
        deadline = timedelta(minutes=self.settings.boot_minutes)
        while True:
            current = cast(OpenInstance, self.instance)
            try:
                described = await _call(self._provider.describe, current.id, self.options)
            except Exception as exc:
                raise AgentUnavailableError(
                    f"{self.settings.provider} could not describe instance {current.id}: {exc}"
                ) from exc
            if described.state is InstanceState.TERMINATED:
                await self._ended(current, described.message or "the provider stopped it")
            ceiling = self.settings.max_hourly_price
            price = described.hourly_price
            if ceiling is not None and price is not None and price > ceiling:
                await self.terminate()
                self.refused = (
                    f"{self.settings.provider} prices instance {current.id} at ${price:g} an "
                    f"hour, above the target's limit of ${ceiling:g}; it was stopped. Change the "
                    "instance type or the limit"
                )
                raise InstanceStoppedError(self.refused)
            if described.state is InstanceState.RUNNING and described.host:
                await self._ledger.running(self.target, described)
                running = _open(described, current.launched_at, fallback=current)
                self.instance = running
                return running
            self.instance = _open(described, current.launched_at, fallback=current)
            if _now() - current.launched_at > deadline:
                await self.terminate()
                self.wanted = True
                raise AgentError(
                    f"instance {current.id} did not start within {self.settings.boot_minutes} "
                    "minutes; it was stopped and another one will be started"
                )
            await asyncio.sleep(self._poll_interval)

    async def _ended(self, instance: OpenInstance, message: str) -> None:
        await self._ledger.terminated(self.target, instance.id, _now())
        self.instance = None
        self.wanted = False
        text = f"cloud instance {instance.id} ended: {message}"
        if instance.host is not None:
            self.lost = text
        raise InstanceStoppedError(text)

    def _ssh_settings(self, instance: OpenInstance) -> SshSettings:
        settings = self.settings
        return SshSettings(
            host=cast(str, instance.host),
            port=instance.port,
            user=settings.user or instance.user,
            identity_file=str(self._folder / KEY_FILE),
            python=settings.python,
            work_dir=settings.work_dir,
            max_concurrent_runs=settings.max_concurrent_runs,
        )


def _open(
    instance: Instance, launched_at: datetime, fallback: OpenInstance | None = None
) -> OpenInstance:
    return OpenInstance(
        id=instance.id,
        launched_at=launched_at,
        state=instance.state,
        host=instance.host,
        port=instance.port,
        user=instance.user or (fallback.user if fallback else None),
        host_key=instance.host_key,
        hourly_price=(
            instance.hourly_price
            if instance.hourly_price is not None
            else (fallback.hourly_price if fallback else None)
        ),
        message=instance.message,
    )


async def _call[**P, R](function: Callable[P, R], *args: P.args, **kwargs: P.kwargs) -> R:
    """Runs a blocking provider method in a thread, giving up when it takes too long."""
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(function, *args, **kwargs), PROVIDER_TIMEOUT_SECONDS
        )
    except TimeoutError as exc:
        raise TimeoutError(
            f"the provider did not answer within {PROVIDER_TIMEOUT_SECONDS:.0f} s"
        ) from exc


def _now() -> datetime:
    return datetime.now(UTC)
