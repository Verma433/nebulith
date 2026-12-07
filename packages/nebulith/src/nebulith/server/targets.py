import asyncio
import contextlib
import logging
import secrets
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from typing import Protocol, cast, runtime_checkable

from sqlalchemy import select

from nebulith.server.agents import (
    AgentClient,
    AgentError,
    HostKeyChangedError,
    HostKeyUntrustedError,
)
from nebulith.server.cloud import (
    CloudConnector,
    CloudTargetError,
    InstanceLedger,
    InstanceStoppedError,
)
from nebulith.server.connectors import AgentConnector
from nebulith.server.db import Database, TargetRecord
from nebulith.server.errors import ConflictError
from nebulith.server.schemas import (
    CloudSettings,
    SshSettings,
    TargetIn,
    TargetKind,
    TargetOut,
    TargetState,
    TargetUpdate,
)

logger = logging.getLogger(__name__)

HEALTH_INTERVAL_SECONDS = 30.0
HEALTH_FAILURES = 3
MAX_BACKOFF_SECONDS = 60.0

Listener = Callable[[str], None]
ConnectorFactory = Callable[[str, SshSettings, str], AgentConnector]
CloudFactory = Callable[[str, CloudSettings, str, InstanceLedger], CloudConnector]
Settings = SshSettings | CloudSettings


class TargetNotFoundError(LookupError):
    pass


class TargetUnavailableError(RuntimeError):
    pass


class TargetConflictError(ConflictError):
    pass


@runtime_checkable
class TrustingConnector(Protocol):
    async def trust(self, fingerprint: str) -> None: ...


@runtime_checkable
class StoppingConnector(Protocol):
    async def stop_agent(self) -> None: ...


class _Unavailable:
    """Stands in for a stored target this control plane cannot reach, so it can be removed."""

    def __init__(self, kind: str, message: str) -> None:
        self.kind = kind
        self._message = message

    async def connect(self) -> AgentClient:
        raise AgentError(self._message)

    async def close(self) -> None:
        pass


class _Slot:
    """Keeps one target connected, reconnecting with backoff when its agent stops answering."""

    def __init__(
        self,
        name: str,
        connector: AgentConnector,
        *,
        settings: Settings | None,
        health_interval: float,
        listeners: list[Listener],
    ) -> None:
        self.name = name
        self.connector = connector
        self.settings = settings
        self.state = TargetState.CONNECTING
        self.error: str | None = None
        self.fingerprint: str | None = None
        self.client: AgentClient | None = None
        self.waiting = False
        self._health_interval = health_interval
        self._listeners = listeners
        self._task: asyncio.Task[None] | None = None

    @property
    def builtin(self) -> bool:
        return self.settings is None

    @property
    def cloud(self) -> CloudConnector | None:
        return self.connector if isinstance(self.connector, CloudConnector) else None

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    def describe(self) -> TargetOut:
        cloud = self.cloud
        state = self.state
        if cloud is not None and cloud.provisioning and state is TargetState.CONNECTING:
            state = TargetState.PROVISIONING
        return TargetOut(
            name=self.name,
            kind=self.connector.kind,
            connected=state is TargetState.CONNECTED,
            state=state,
            error=self.error,
            fingerprint=self.fingerprint,
            builtin=self.builtin,
            ssh=self.settings if isinstance(self.settings, SshSettings) else None,
            cloud=self.settings if isinstance(self.settings, CloudSettings) else None,
            cloud_status=cloud.status() if cloud is not None else None,
        )

    async def start(self, *, wait: bool, immediate: bool = False) -> None:
        await self.stop()
        self.waiting = False
        cloud = self.cloud
        if cloud is not None and not cloud.wanted:
            self.state, self.error = TargetState.STOPPED, None
            return
        connected = await self._attempt() if wait else False
        if not self.waiting:
            self._task = asyncio.create_task(
                self._run(connected, immediate=immediate), name=f"target-{self.name}"
            )

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self.client = None
        await self.connector.close()

    async def _run(self, connected: bool, *, immediate: bool) -> None:
        delay = 1.0
        if immediate:
            connected = await self._attempt()
            if self.waiting:
                return
        while True:
            if connected:
                delay = 1.0
                await self._watch()
                self.client = None
                self.state = TargetState.OFFLINE
                self.error = "the agent stopped answering; reconnecting"
                logger.warning("target %s lost its agent", self.name)
                await self.connector.close()
            else:
                await asyncio.sleep(delay)
                delay = min(delay * 2, MAX_BACKOFF_SECONDS)
            connected = await self._attempt()
            if self.waiting:
                return

    async def _attempt(self) -> bool:
        self.state = TargetState.CONNECTING
        try:
            self.client = await self.connector.connect()
        except HostKeyUntrustedError as exc:
            self.state, self.error, self.fingerprint = (
                TargetState.UNTRUSTED,
                str(exc),
                exc.fingerprint,
            )
            self.waiting = True
            return False
        except HostKeyChangedError as exc:
            self.state, self.error, self.waiting = TargetState.OFFLINE, str(exc), True
            logger.error("target %s: %s", self.name, exc)
            return False
        except InstanceStoppedError as exc:
            self.state, self.error, self.waiting = TargetState.STOPPED, str(exc), True
            return False
        except AgentError as exc:
            self.state, self.error = TargetState.OFFLINE, str(exc)
            logger.error("target %s is unavailable: %s", self.name, exc)
            return False
        self.state, self.error, self.fingerprint = TargetState.CONNECTED, None, None
        for listener in self._listeners:
            listener(self.name)
        return True

    async def _watch(self) -> None:
        failures = 0
        while failures < HEALTH_FAILURES:
            await asyncio.sleep(self._health_interval)
            client = self.client
            if client is None:
                return
            try:
                await client.info()
            except AgentError:
                failures += 1
            else:
                failures = 0


class Targets:
    """The compute targets: built-in connectors plus the SSH and cloud targets in the database."""

    def __init__(
        self,
        connectors: Mapping[str, AgentConnector],
        *,
        db: Database | None = None,
        factory: ConnectorFactory | None = None,
        cloud: CloudFactory | None = None,
        health_interval: float = HEALTH_INTERVAL_SECONDS,
        local_capacity: int = 1,
    ) -> None:
        self._db = db
        self._local_capacity = local_capacity
        self._factory = factory
        self._cloud = cloud
        self._ledger = InstanceLedger(db) if db is not None else None
        self._health_interval = health_interval
        self._listeners: list[Listener] = []
        self._slots: dict[str, _Slot] = {
            name: _Slot(
                name,
                connector,
                settings=None,
                health_interval=health_interval,
                listeners=self._listeners,
            )
            for name, connector in connectors.items()
        }
        self._lock = asyncio.Lock()

    async def start(self) -> None:
        for slot in list(self._slots.values()):
            await slot.start(wait=True)
        if self._db is None or self._factory is None:
            return
        async with self._db.session() as session:
            records = (await session.scalars(select(TargetRecord))).all()
        for record in records:
            if record.name in self._slots:
                logger.warning("stored target %s clashes with a built-in target", record.name)
                continue
            slot = await self._stored(record)
            self._slots[record.name] = slot
            await slot.start(wait=False)

    async def close(self) -> None:
        for slot in self._slots.values():
            await slot.stop()

    def on_connected(self, listener: Listener) -> None:
        """Calls the listener with a target's name each time its agent connects."""
        self._listeners.append(listener)

    def client(self, name: str) -> AgentClient:
        slot = self._get(name)
        if slot.client is None:
            raise TargetUnavailableError(slot.error or f"target {name} is not connected")
        return slot.client

    def describe(self) -> list[TargetOut]:
        return [slot.describe() for slot in self._slots.values()]

    def names(self) -> list[str]:
        return list(self._slots)

    def capacity(self, name: str) -> int:
        slot = self._get(name)
        if slot.settings is None:
            return self._local_capacity
        return slot.settings.max_concurrent_runs

    def require(self, name: str) -> None:
        """Raises unless runs can be queued for the target: connected, or started on demand."""
        slot = self._get(name)
        if slot.client is None and slot.cloud is None:
            raise TargetUnavailableError(slot.error or f"target {name} is not connected")

    def on_demand(self, name: str) -> bool:
        slot = self._slots.get(name)
        return slot is not None and slot.cloud is not None

    def cloud_targets(self) -> list[str]:
        return [name for name, slot in self._slots.items() if slot.cloud is not None]

    def pending(self, name: str) -> str | None:
        """Why the next run waits for a cloud target that is not connected yet."""
        slot = self._slots.get(name)
        cloud = slot.cloud if slot is not None else None
        if slot is None or cloud is None or slot.client is not None:
            return None
        instance = cloud.instance
        if instance is None or slot.state is TargetState.STOPPED:
            reason = f"starting a cloud instance on {cloud.settings.provider}"
        elif cloud.provisioning:
            detail = f" ({instance.message})" if instance.message else ""
            reason = f"waiting for cloud instance {instance.id} to start{detail}"
        elif slot.state is TargetState.OFFLINE:
            reason = f"cloud instance {instance.id} is unavailable: {slot.error}"
        else:
            reason = f"starting the agent on cloud instance {instance.id}"
        return reason

    def blocked(self, name: str) -> str | None:
        """Why no run may start on a cloud target, such as its used-up monthly hours."""
        slot = self._slots.get(name)
        cloud = slot.cloud if slot is not None else None
        return cloud.refusal() if cloud is not None else None

    async def wake(self, name: str) -> None:
        """Starts the cloud target's instance, unless it is starting already."""
        slot = self._get(name)
        cloud = slot.cloud
        if cloud is None:
            return
        cloud.idle_since = None
        if (cloud.wanted and slot.running) or cloud.refusal() is not None:
            return
        cloud.wanted = True
        await slot.start(wait=False, immediate=True)

    async def settle(self, name: str, *, busy: bool) -> str | None:
        """Stops an idle cloud instance; returns why the instance was lost, if it was."""
        slot = self._slots.get(name)
        cloud = slot.cloud if slot is not None else None
        if slot is None or cloud is None:
            return None
        await cloud.refresh_usage()
        lost = cloud.take_lost()
        if busy or (cloud.instance is None and not cloud.wanted):
            cloud.idle_since = None
            return lost
        now = datetime.now(UTC)
        cloud.idle_since = cloud.idle_since or now
        if now - cloud.idle_since >= timedelta(minutes=cloud.settings.idle_minutes):
            async with self._lock:
                try:
                    await self._stop_instance(slot)
                except AgentError as exc:
                    logger.error("could not stop the idle instance of %s: %s", name, exc)
            await cloud.refresh_usage()
        return lost

    async def terminate(self, name: str) -> TargetOut:
        """Stops the cloud target's instance now."""
        slot = self._get(name)
        if slot.cloud is None:
            raise TargetConflictError(f"target {name} is not a cloud target")
        async with self._lock:
            try:
                await self._stop_instance(slot)
            except AgentError as exc:
                raise TargetConflictError(str(exc)) from exc
        await slot.cloud.refresh_usage()
        return slot.describe()

    def get(self, name: str) -> TargetOut:
        return self._get(name).describe()

    async def add(self, payload: TargetIn) -> TargetOut:
        settings = cast(Settings, payload.ssh or payload.cloud)
        async with self._lock:
            if payload.name in self._slots:
                raise TargetConflictError(f"a target named {payload.name} already exists")
            database = self._database()
            token = secrets.token_urlsafe(32)
            slot = await self._slot(payload.name, settings, token)
            now = datetime.now(UTC)
            async with database.session() as session:
                session.add(
                    TargetRecord(
                        name=payload.name,
                        kind=payload.kind.value,
                        settings=settings.model_dump(mode="json"),
                        token=token,
                        created_at=now,
                        updated_at=now,
                    )
                )
                await session.commit()
            self._slots[payload.name] = slot
        await slot.start(wait=False)
        return slot.describe()

    async def update(self, name: str, payload: TargetUpdate) -> TargetOut:
        settings = cast(Settings, payload.ssh or payload.cloud)
        async with self._lock:
            current = self._editable(name)
            async with self._database().session() as session:
                record = await session.get(TargetRecord, name)
                if record is None:
                    raise TargetNotFoundError(name)
                if record.kind != payload.kind.value:
                    raise TargetConflictError(
                        f"target {name} is a {record.kind} target; remove it and add it again "
                        f"as a {payload.kind.value} target"
                    )
                previous = current.cloud
                if (
                    previous is not None
                    and previous.instance is not None
                    and isinstance(settings, CloudSettings)
                    and settings.provider != previous.settings.provider
                ):
                    raise TargetConflictError(
                        f"target {name} has a running instance; stop it before changing provider"
                    )
                slot = await self._slot(name, settings, record.token)
                record.settings = settings.model_dump(mode="json")
                record.updated_at = datetime.now(UTC)
                await session.commit()
            await current.stop()
            self._slots[name] = slot
        await slot.start(wait=False)
        return slot.describe()

    async def remove(self, name: str) -> None:
        async with self._lock:
            slot = self._editable(name)
            if slot.cloud is not None:
                try:
                    await self._stop_instance(slot)
                except AgentError as exc:
                    raise TargetConflictError(f"{exc}; the target was kept") from exc
                if self._ledger is not None:
                    await self._ledger.forget(name)
            async with self._database().session() as session:
                record = await session.get(TargetRecord, name)
                if record is not None:
                    await session.delete(record)
                    await session.commit()
            del self._slots[name]
        if slot.client is not None and isinstance(slot.connector, StoppingConnector):
            try:
                await slot.connector.stop_agent()
            except AgentError as exc:
                logger.warning("could not stop the agent of removed target %s: %s", name, exc)
        await slot.stop()

    async def reconnect(self, name: str) -> TargetOut:
        slot = self._get(name)
        slot.fingerprint = None
        await slot.start(wait=False)
        return slot.describe()

    async def trust(self, name: str, fingerprint: str) -> TargetOut:
        slot = self._get(name)
        if not isinstance(slot.connector, TrustingConnector):
            raise TargetConflictError(f"target {name} has no host key to trust")
        try:
            await slot.connector.trust(fingerprint)
        except HostKeyChangedError as exc:
            raise TargetConflictError(str(exc)) from exc
        return await self.reconnect(name)

    def _get(self, name: str) -> _Slot:
        slot = self._slots.get(name)
        if slot is None:
            raise TargetNotFoundError(name)
        return slot

    def _editable(self, name: str) -> _Slot:
        slot = self._get(name)
        if slot.builtin:
            raise TargetConflictError(f"target {name} is built in and cannot be changed")
        return slot

    async def _slot(self, name: str, settings: Settings, token: str) -> _Slot:
        connector: AgentConnector
        if isinstance(settings, SshSettings):
            if self._factory is None:
                raise TargetConflictError("this control plane cannot connect to remote targets")
            connector = self._factory(name, settings, token)
        else:
            if self._cloud is None or self._ledger is None:
                raise TargetConflictError("this control plane cannot start cloud instances")
            cloud = self._cloud(name, settings, token, self._ledger)
            await cloud.restore()
            connector = cloud
        return _Slot(
            name,
            connector,
            settings=settings,
            health_interval=self._health_interval,
            listeners=self._listeners,
        )

    async def _stored(self, record: TargetRecord) -> _Slot:
        settings: Settings
        if record.kind == TargetKind.CLOUD.value:
            settings = CloudSettings.model_validate(record.settings)
        else:
            settings = SshSettings.model_validate(record.settings)
        try:
            return await self._slot(record.name, settings, record.token)
        except (CloudTargetError, TargetConflictError) as exc:
            logger.error("target %s cannot be used: %s", record.name, exc)
            connector = _Unavailable(record.kind, str(exc))
            return _Slot(
                record.name,
                connector,
                settings=settings,
                health_interval=self._health_interval,
                listeners=self._listeners,
            )

    @staticmethod
    async def _stop_instance(slot: _Slot) -> None:
        cloud = cast(CloudConnector, slot.cloud)
        await slot.stop()
        try:
            await cloud.terminate()
        except AgentError as exc:
            slot.state, slot.error = TargetState.OFFLINE, str(exc)
            raise
        cloud.idle_since = None
        slot.state, slot.error = TargetState.STOPPED, None

    def _database(self) -> Database:
        if self._db is None:
            raise TargetConflictError("this control plane does not store targets")
        return self._db
