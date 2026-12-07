import asyncio
import logging
from collections.abc import AsyncIterator, Coroutine, Sequence
from datetime import UTC, datetime
from typing import Any, cast

from pydantic import TypeAdapter, ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from nebulith.common.ids import new_id
from nebulith.events import TERMINAL_EVENTS, Event, EventType, RunState, RunStatus
from nebulith.protocol import (
    AgentRun,
    CheckpointInfo,
    FileScope,
    GenerationRequest,
    Issue,
    LogTail,
    Provenance,
)
from nebulith.server.access import LOCAL_USER, Visibility, visible
from nebulith.server.agents import (
    AgentClient,
    AgentError,
    AgentRejectedError,
    AgentUnavailableError,
)
from nebulith.server.audit import AuditLog
from nebulith.server.db import Database, EventRecord, ModelRecord, RunRecord
from nebulith.server.errors import ConflictError, NotFoundError
from nebulith.server.hub import EventHub, RunUpdate
from nebulith.server.notifications import Notifier
from nebulith.server.projects import ProjectService
from nebulith.server.provenance import pinned_spec
from nebulith.server.quotas import QuotaExceededError, QuotaService, close_interval
from nebulith.server.registry import ModelRegistry
from nebulith.server.schemas import FreeSpaceResult, RunDetail, RunOut, RunParent, RunRelation
from nebulith.server.specs import SpecRejectedError, accepted_job
from nebulith.server.targets import TargetNotFoundError, Targets, TargetUnavailableError
from nebulith.spec import dumps_spec, read_yaml
from nebulith.spec.training import BUILTIN_ENGINE

logger = logging.getLogger(__name__)

POLL_WAIT_SECONDS = 20.0
MAX_BACKOFF_SECONDS = 10.0
DISPATCH_INTERVAL_SECONDS = 5.0
MAX_HOLD_REASON = 256
MEASURE_INTERVAL_SECONDS = 60.0
IDLE = [status.value for status in RunStatus if status.terminal or status is RunStatus.PAUSED]
_TERMINAL = [status.value for status in RunStatus if status.terminal]
_ISSUES = TypeAdapter(list[Issue])
_OPENS_INTERVAL = frozenset({EventType.RUN_STARTED, EventType.RUN_RESUMED})
_CLOSES_INTERVAL = frozenset({EventType.RUN_PAUSED, EventType.RUN_RESTARTING, *TERMINAL_EVENTS})
_WRITES_FILES = frozenset({EventType.CHECKPOINT_SAVED, EventType.ARTIFACT_CREATED})


class RunNotFoundError(NotFoundError):
    def __init__(self, run_id: str) -> None:
        super().__init__("run", run_id)


class RunConflictError(ConflictError):
    pass


class ProvenanceNotFoundError(NotFoundError):
    def __init__(self, run_id: str) -> None:
        super().__init__("provenance record for run", run_id)


class RunService:
    def __init__(
        self,
        db: Database,
        targets: Targets,
        hub: EventHub,
        projects: ProjectService,
        *,
        audit: AuditLog | None = None,
        notifier: Notifier | None = None,
        quotas: QuotaService | None = None,
        poll_wait: float = POLL_WAIT_SECONDS,
        dispatch_interval: float = DISPATCH_INTERVAL_SECONDS,
        measure_interval: float = MEASURE_INTERVAL_SECONDS,
    ) -> None:
        self._db = db
        self._targets = targets
        self._hub = hub
        self._projects = projects
        self._audit = audit
        self._notifier = notifier
        self._quotas = quotas
        self._poll_wait = poll_wait
        self._dispatch_interval = dispatch_interval
        self._measure_interval = measure_interval
        self._monitors: dict[str, asyncio.Task[None]] = {}
        self._dispatching: dict[str, asyncio.Lock] = {}
        self._background: set[asyncio.Task[None]] = set()

    async def start(self) -> None:
        async with self._db.session() as session:
            active = await session.scalars(
                select(RunRecord.id).where(
                    RunRecord.status.not_in(IDLE), RunRecord.directory.is_not(None)
                )
            )
            for run_id in active.all():
                self._watch(run_id)
        self._targets.on_connected(self._connected)
        self._spawn(self._dispatch_periodically(), "dispatch")

    async def stop(self) -> None:
        tasks = [*self._monitors.values(), *self._background]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def submit(
        self,
        spec: dict[str, Any] | str,
        target: str | None,
        parent: RunParent | None = None,
        priority: int = 0,
        owner: str | None = None,
    ) -> RunOut:
        """Queue a run; when its target has a free slot it reaches the agent before returning."""
        job = accepted_job(spec, target)
        target = job.resources.target
        self._targets.require(target)
        if parent is not None:
            await self.get(parent.id)
        record = RunRecord(
            id=new_id(),
            name=job.metadata.name,
            target=target,
            spec=dumps_spec(job),
            status=RunStatus.QUEUED.value,
            created_at=datetime.now(UTC),
            last_seq=0,
            parent_id=parent.id if parent else None,
            parent_relation=parent.relation.value if parent else None,
            parent_checkpoint=parent.checkpoint if parent else None,
            project=job.metadata.project,
            priority=priority,
            owner=owner,
            gpus=job.resources.nodes * job.resources.gpus_per_node,
        )
        async with self._db.session() as session:
            if job.metadata.project is not None:
                await self._projects.ensure(session, job.metadata.project, owner)
            session.add(record)
            await session.commit()
        await self._dispatch(target, submitted=record.id)
        return await self.get(record.id)

    async def prioritize(self, run_id: str, priority: int) -> RunOut:
        async with self._db.session() as session:
            record = await self._load(session, run_id)
            if record.status != RunStatus.QUEUED.value or record.directory is not None:
                raise RunConflictError(
                    f"run {run_id} has left the queue; only waiting runs change priority"
                )
            record.priority = priority
            await session.commit()
            run = RunOut.of(record)
        self._hub.publish(RunUpdate(run=run, events=[]))
        return run

    async def list_runs(
        self, project: str | None = None, visibility: Visibility | None = None
    ) -> list[RunOut]:
        query = (
            select(RunRecord)
            .where(visible(visibility, RunRecord.project, RunRecord.owner))
            .order_by(RunRecord.created_at.desc())
        )
        if project is not None:
            query = query.where(RunRecord.project == project)
        async with self._db.session() as session:
            return [RunOut.of(record) for record in (await session.scalars(query)).all()]

    async def occupied(self, target: str) -> int:
        """Runs holding a slot: handed to the agent and neither paused nor finished."""
        query = select(RunRecord.id).where(
            RunRecord.target == target,
            RunRecord.status.not_in(IDLE),
            RunRecord.directory.is_not(None),
        )
        async with self._db.session() as session:
            return len((await session.scalars(query)).all())

    async def active_on(self, target: str) -> int:
        query = select(RunRecord.id).where(
            RunRecord.target == target, RunRecord.status.not_in(_TERMINAL)
        )
        async with self._db.session() as session:
            return len((await session.scalars(query)).all())

    async def held_on(self, target: str) -> list[str]:
        """Runs whose files are on the target: handed to its agent and not finished."""
        query = select(RunRecord.id).where(
            RunRecord.target == target,
            RunRecord.status.not_in(_TERMINAL),
            RunRecord.directory.is_not(None),
        )
        async with self._db.session() as session:
            return list((await session.scalars(query)).all())

    async def get(self, run_id: str) -> RunOut:
        async with self._db.session() as session:
            return RunOut.of(await self._load(session, run_id))

    async def detail(self, run_id: str) -> RunDetail:
        async with self._db.session() as session:
            return RunDetail.of(await self._load(session, run_id))

    async def events(
        self, run_id: str, after_seq: int = 0, limit: int | None = None
    ) -> list[Event]:
        async with self._db.session() as session:
            await self._load(session, run_id)
            query = (
                select(EventRecord)
                .where(EventRecord.run_id == run_id, EventRecord.seq > after_seq)
                .order_by(EventRecord.seq)
                .limit(limit)
            )
            return [_event(record) for record in (await session.scalars(query)).all()]

    async def cancel(self, run_id: str) -> RunOut:
        run = await self.get(run_id)
        if run.status.terminal:
            return run
        if run.waiting:
            async with self._lock(run.target):
                return await self._withdraw(run_id)
        await self._targets.client(run.target).cancel(run_id)
        return await self.get(run_id)

    async def restart(self, run_id: str, owner: str | None = None) -> RunOut:
        run = await self.detail(run_id)
        if not run.status.terminal:
            raise RunConflictError(f"run {run_id} is {run.status}; restart it once it has stopped")
        return await self.submit(
            run.spec, run.target, RunParent(id=run_id, relation=RunRelation.RESTART), owner=owner
        )

    async def provenance(self, run_id: str) -> Provenance:
        async with self._db.session() as session:
            await self._load(session, run_id)
            query = select(EventRecord.data).where(
                EventRecord.run_id == run_id,
                EventRecord.type == EventType.RUN_PROVENANCE.value,
            )
            data = (await session.scalars(query.order_by(EventRecord.seq))).first()
        if data is None:
            raise ProvenanceNotFoundError(run_id)
        return Provenance.model_validate(data)

    async def reproduce(self, run_id: str, owner: str | None = None) -> RunOut:
        run = await self.detail(run_id)
        if not run.status.terminal:
            raise RunConflictError(
                f"run {run_id} is {run.status}; reproduce it once it has stopped"
            )
        try:
            provenance = await self.provenance(run_id)
        except ProvenanceNotFoundError as exc:
            raise RunConflictError(
                f"run {run_id} recorded no provenance; restart it to run the same spec again"
            ) from exc
        job = pinned_spec(accepted_job(run.spec), provenance)
        return await self.submit(
            job.model_dump(mode="json", by_alias=True),
            run.target,
            RunParent(id=run_id, relation=RunRelation.REPRODUCE),
            owner=owner,
        )

    async def pause(self, run_id: str) -> RunOut:
        run = await self.get(run_id)
        if run.status is not RunStatus.RUNNING:
            raise RunConflictError(f"run {run_id} is {run.status}; only running runs pause")
        async with self._db.session() as session:
            engine = _engine(read_yaml((await self._load(session, run_id)).spec))
        if engine != BUILTIN_ENGINE:
            raise RunConflictError(
                f"runs on the {engine} engine cannot pause; they restart from their own "
                "checkpoints after a preemption"
            )
        await self._targets.client(run.target).pause(run_id)
        return run

    async def resume(self, run_id: str) -> RunOut:
        run = await self.get(run_id)
        if run.status is not RunStatus.PAUSED:
            raise RunConflictError(f"run {run_id} is {run.status}; only paused runs resume")
        if await self.occupied(run.target) >= self._targets.capacity(run.target):
            raise RunConflictError(
                f"target {run.target} has no free slot; resume the run once another one stops"
            )
        if self._quotas is not None:
            async with self._db.session() as session:
                gpus = (await self._load(session, run_id)).gpus
            reason = await self._quotas.hold_reason(run.owner, gpus=gpus > 0)
            if reason is not None:
                raise QuotaExceededError(f"{reason}; the run stays paused")
        await self._targets.client(run.target).resume(run_id)
        async with self._db.session() as session:
            record = await self._load(session, run_id)
            record.status = RunStatus.RUNNING.value
            await session.commit()
            run = RunOut.of(record)
        self._hub.publish(RunUpdate(run=run, events=[]))
        self._watch(run_id)
        return run

    async def free_space(self, run_id: str, scope: FileScope) -> FreeSpaceResult:
        """Delete the checkpoints, or all outputs, of a finished run on its target."""
        run = await self.get(run_id)
        if not run.status.terminal:
            raise RunConflictError(f"run {run_id} is {run.status}; free space once it has stopped")
        if run.directory is None:
            raise RunConflictError(f"run {run_id} never reached its target and has no files")
        client = self._targets.client(run.target)
        before = await client.usage(run_id)
        after = await client.delete_files(run_id, scope)
        async with self._db.session() as session:
            record = await self._load(session, run_id)
            record.storage_bytes = after.bytes
            record.storage_measured_at = datetime.now(UTC)
            removed: list[ModelRecord] = []
            if scope is FileScope.OUTPUTS:
                query = select(ModelRecord).where(ModelRecord.run_id == run_id)
                removed = list((await session.scalars(query)).all())
                for model in removed:
                    await session.delete(model)
            await session.commit()
            run = RunOut.of(record)
        self._hub.publish(RunUpdate(run=run, events=[]))
        return FreeSpaceResult(
            run=run, freed_bytes=max(before.bytes - after.bytes, 0), models_removed=len(removed)
        )

    async def checkpoints(self, run_id: str) -> list[CheckpointInfo]:
        run = await self.get(run_id)
        return await self._targets.client(run.target).checkpoints(run_id)

    async def generate(self, run_id: str, request: GenerationRequest) -> AsyncIterator[bytes]:
        run = await self.get(run_id)
        return await self._targets.client(run.target).generate(run_id, request)

    async def logs(self, run_id: str, tail_bytes: int) -> LogTail:
        run = await self.get(run_id)
        return await self._targets.client(run.target).logs(run_id, tail_bytes)

    async def _dispatch(self, target: str, *, submitted: str | None = None) -> None:
        """Hand waiting runs to the target while it has free slots, highest priority first."""
        async with self._lock(target):
            while (run_id := await self._next(target)) is not None:
                try:
                    client = self._targets.client(target)
                except (TargetNotFoundError, TargetUnavailableError) as exc:
                    if self._targets.on_demand(target):
                        await self._targets.wake(target)
                        return
                    if run_id == submitted:
                        await self._fail(run_id, str(exc))
                        raise
                    return
                if not await self._hand_over(client, run_id, raising=run_id == submitted):
                    return

    async def _next(self, target: str) -> str | None:
        try:
            capacity = self._targets.capacity(target)
        except TargetNotFoundError:
            return None
        if await self.occupied(target) >= capacity:
            return None
        blocked = self._targets.blocked(target)
        pending = self._targets.pending(target)
        query = (
            select(RunRecord)
            .where(
                RunRecord.target == target,
                RunRecord.status == RunStatus.QUEUED.value,
                RunRecord.directory.is_(None),
            )
            .order_by(RunRecord.priority.desc(), RunRecord.created_at, RunRecord.id)
        )
        async with self._db.session() as session:
            waiting = list(
                (await session.scalars(query.limit(1 if self._quotas is None else None))).all()
            )
        chosen: str | None = None
        held: dict[str, str | None] = {}
        reasons: dict[tuple[str, bool], str | None] = {}
        for record in waiting:
            reason = blocked
            if reason is None and self._quotas is not None and record.owner is not None:
                key = (record.owner, record.gpus > 0)
                if key not in reasons:
                    reasons[key] = await self._quotas.hold_reason(record.owner, gpus=key[1])
                reason = reasons[key]
            shown = pending if reason is None else reason
            if shown is not None:
                shown = shown[:MAX_HOLD_REASON]
            if shown != record.hold_reason:
                held[record.id] = shown
            if reason is None:
                chosen = record.id
                break
        if held:
            await self._hold(held)
        return chosen

    async def _hold(self, reasons: dict[str, str | None]) -> None:
        async with self._db.session() as session:
            records = [await self._load(session, run_id) for run_id in reasons]
            for record in records:
                record.hold_reason = reasons[record.id]
            await session.commit()
            updates = [RunOut.of(record) for record in records]
        for run in updates:
            self._hub.publish(RunUpdate(run=run, events=[]))

    async def _hand_over(self, client: AgentClient, run_id: str, *, raising: bool) -> bool:
        """Submit one run; False when the agent cannot take runs now and the queue should wait."""
        async with self._db.session() as session:
            spec = (await self._load(session, run_id)).spec
        try:
            job = accepted_job(spec)
        except SpecRejectedError as exc:
            await self._fail(run_id, f"the stored spec is no longer valid: {exc}")
            return True
        try:
            accepted = await client.submit(run_id, job.model_dump(mode="json", by_alias=True))
        except AgentRejectedError as exc:
            if exc.status_code == 409:
                adopted = await self._existing(client, run_id)
                if adopted is None:
                    return False
                accepted = adopted
            else:
                await self._refused(run_id, exc, raising=raising)
                return True
        except AgentUnavailableError as exc:
            if raising:
                await self._fail(run_id, str(exc))
                raise
            return False
        async with self._db.session() as session:
            stored = await self._load(session, run_id)
            stored.status = accepted.state.status.value
            stored.directory = accepted.directory
            stored.hold_reason = None
            await session.commit()
            update = RunUpdate(run=RunOut.of(stored), events=[])
        self._hub.publish(update)
        self._watch(run_id)
        return True

    @staticmethod
    async def _existing(client: AgentClient, run_id: str) -> AgentRun | None:
        try:
            return await client.run(run_id)
        except (AgentRejectedError, AgentUnavailableError):
            return None

    async def _refused(self, run_id: str, exc: AgentRejectedError, *, raising: bool) -> None:
        issues = _issues(exc.detail)
        if raising and exc.status_code < 500:
            await self._delete(run_id)
            if issues is not None:
                raise SpecRejectedError(issues) from exc
            raise exc
        message = str(SpecRejectedError(issues)) if issues is not None else str(exc)
        await self._fail(run_id, message)
        if raising:
            raise exc

    async def _withdraw(self, run_id: str) -> RunOut:
        async with self._db.session() as session:
            record = await self._load(session, run_id)
            if record.directory is None and record.status == RunStatus.QUEUED.value:
                record.status = RunStatus.CANCELLED.value
                record.finished_at = datetime.now(UTC)
                record.hold_reason = None
                await session.commit()
                self._notify(RunOut.of(record), record.spec)
            run = RunOut.of(record)
        self._hub.publish(RunUpdate(run=run, events=[]))
        return run

    async def _dispatch_periodically(self) -> None:
        while True:
            await asyncio.sleep(self._dispatch_interval)
            for target in await self._waiting_targets():
                await self._dispatch_quietly(target)
            await self.tend_instances()

    async def tend_instances(self) -> None:
        """Stops idle cloud instances, and fails the runs of instances that were lost."""
        for target in self._targets.cloud_targets():
            try:
                held = await self.held_on(target)
                lost = await self._targets.settle(target, busy=bool(held))
                if lost is not None:
                    for run_id in held:
                        await self._fail(run_id, lost)
            except Exception:
                logger.exception("managing the cloud instance of %s failed", target)

    def _connected(self, target: str) -> None:
        self._spawn(self._dispatch_quietly(target), f"dispatch-{target}")

    async def _waiting_targets(self) -> list[str]:
        query = (
            select(RunRecord.target)
            .where(RunRecord.status == RunStatus.QUEUED.value, RunRecord.directory.is_(None))
            .distinct()
        )
        async with self._db.session() as session:
            return list((await session.scalars(query)).all())

    async def _dispatch_quietly(self, target: str) -> None:
        try:
            await self._dispatch(target)
        except Exception:
            logger.exception("dispatching runs to %s failed", target)

    def _lock(self, target: str) -> asyncio.Lock:
        return self._dispatching.setdefault(target, asyncio.Lock())

    def _notify(self, run: RunOut, spec: str) -> None:
        if self._notifier is not None and self._notifier.enabled:
            self._spawn(self._notifier.run_ended(run, spec), f"notify-{run.id}")

    def _spawn(self, work: Coroutine[Any, Any, None], name: str) -> None:
        task = asyncio.create_task(work, name=name)
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    def _watch(self, run_id: str) -> None:
        if run_id in self._monitors:
            return
        task = asyncio.create_task(self._follow(run_id), name=f"monitor-{run_id}")
        self._monitors[run_id] = task
        task.add_done_callback(lambda done: self._finished(run_id, done))

    async def _follow(self, run_id: str) -> None:
        await self._monitor(run_id)
        run = await self.get(run_id)
        self._spawn(self._dispatch_quietly(run.target), f"dispatch-{run.target}")

    def _finished(self, run_id: str, task: asyncio.Task[None]) -> None:
        self._monitors.pop(run_id, None)
        if not task.cancelled() and (error := task.exception()) is not None:
            logger.error("monitor for run %s stopped", run_id, exc_info=error)

    async def _monitor(self, run_id: str) -> None:
        delay = 1.0
        while True:
            run = await self.get(run_id)
            if run.status.terminal or run.status is RunStatus.PAUSED:
                return
            try:
                client = self._targets.client(run.target)
                page = await client.events(run_id, after_seq=run.last_seq, wait=self._poll_wait)
            except TargetNotFoundError:
                await self._fail(run_id, f"target {run.target} is not configured")
                return
            except AgentRejectedError as exc:
                if exc.status_code == 404:
                    await self._fail(run_id, "the target no longer has this run")
                    return
                logger.warning("polling run %s failed: %s", run_id, exc)
            except (AgentUnavailableError, TargetUnavailableError) as exc:
                logger.warning("polling run %s failed: %s", run_id, exc)
            else:
                delay = 1.0
                if page.events:
                    await self._record(run_id, page.events)
                continue
            await asyncio.sleep(delay)
            delay = min(delay * 2, MAX_BACKOFF_SECONDS)

    async def _record(self, run_id: str, events: Sequence[Event]) -> None:
        async with self._db.session() as session:
            record = await self._load(session, run_id)
            fresh = [event for event in events if event.seq > record.last_seq]
            if not fresh:
                return
            was_terminal = RunStatus(record.status).terminal
            was_idle = record.status in IDLE
            state = _state(record).apply_all(fresh)
            session.add_all(_event_record(run_id, event) for event in fresh)
            exported = await ModelRegistry.register(session, record, fresh)
            await _account_gpu_time(session, record, fresh)
            _store_state(record, state)
            measure = self._measure_due(record, fresh, was_idle=was_idle)
            if measure:
                record.storage_measured_at = datetime.now(UTC)
            await session.commit()
            update = RunUpdate(run=RunOut.of(record), events=fresh)
            owner = record.owner
            if not was_terminal and state.status.terminal:
                self._notify(update.run, record.spec)
        self._hub.publish(update)
        if measure:
            self._spawn(self._measure(run_id), f"measure-{run_id}")
        if self._audit is not None:
            for model in exported:
                await self._audit.record(
                    owner or LOCAL_USER,
                    "model.exported",
                    f"model:{model.id}",
                    details={"run": run_id, "kind": model.kind, "path": model.path},
                )

    async def _fail(self, run_id: str, message: str) -> None:
        async with self._db.session() as session:
            record = await self._load(session, run_id)
            was_terminal = RunStatus(record.status).terminal
            now = datetime.now(UTC)
            record.status = RunStatus.FAILED.value
            record.error = message
            record.finished_at = now
            record.hold_reason = None
            await close_interval(session, record, now)
            await session.commit()
            update = RunUpdate(run=RunOut.of(record), events=[])
            if not was_terminal:
                self._notify(update.run, record.spec)
        self._hub.publish(update)

    def _measure_due(self, record: RunRecord, fresh: Sequence[Event], *, was_idle: bool) -> bool:
        if record.status in IDLE:
            return not was_idle
        if not any(event.type in _WRITES_FILES for event in fresh):
            return False
        measured = record.storage_measured_at
        return (
            measured is None
            or (datetime.now(UTC) - measured).total_seconds() >= self._measure_interval
        )

    async def _measure(self, run_id: str) -> None:
        try:
            run = await self.get(run_id)
            usage = await self._targets.client(run.target).usage(run_id)
        except (AgentError, RunNotFoundError, TargetNotFoundError, TargetUnavailableError) as exc:
            logger.info("measuring the files of run %s failed: %s", run_id, exc)
            return
        async with self._db.session() as session:
            record = await self._load(session, run_id)
            record.storage_bytes = usage.bytes
            record.storage_measured_at = datetime.now(UTC)
            await session.commit()
            run = RunOut.of(record)
        self._hub.publish(RunUpdate(run=run, events=[]))

    async def _delete(self, run_id: str) -> None:
        async with self._db.session() as session:
            await session.delete(await self._load(session, run_id))
            await session.commit()

    @staticmethod
    async def _load(session: AsyncSession, run_id: str) -> RunRecord:
        record = await session.get(RunRecord, run_id)
        if record is None:
            raise RunNotFoundError(run_id)
        return record


async def _account_gpu_time(
    session: AsyncSession, record: RunRecord, events: Sequence[Event]
) -> None:
    """Open the run's active interval when it starts or resumes; close it when it stops."""
    for event in events:
        if event.type in _OPENS_INTERVAL and record.active_since is None:
            record.active_since = event.ts
        elif event.type in _CLOSES_INTERVAL:
            await close_interval(session, record, event.ts)


def _state(record: RunRecord) -> RunState:
    return RunState(
        status=RunStatus(record.status),
        last_seq=record.last_seq,
        started_at=record.started_at,
        finished_at=record.finished_at,
        step=record.step,
        max_steps=record.max_steps,
        error=record.error,
    )


def _store_state(record: RunRecord, state: RunState) -> None:
    record.status = state.status.value
    record.last_seq = state.last_seq
    record.started_at = state.started_at
    record.finished_at = state.finished_at
    record.step = state.step
    record.max_steps = state.max_steps
    record.error = state.error


def _event_record(run_id: str, event: Event) -> EventRecord:
    return EventRecord(
        run_id=run_id,
        seq=event.seq,
        ts=event.ts,
        type=event.type.value,
        step=event.step,
        data=event.data,
    )


def _event(record: EventRecord) -> Event:
    return Event(
        seq=record.seq,
        ts=record.ts,
        type=EventType(record.type),
        step=record.step,
        data=record.data,
    )


def _issues(detail: object) -> list[Issue] | None:
    try:
        return _ISSUES.validate_python(detail)
    except ValidationError:
        return None


def _engine(spec: dict[str, Any]) -> str:
    training: object = spec.get("training")
    if not isinstance(training, dict):
        return BUILTIN_ENGINE
    engine: object = cast("dict[str, object]", training).get("engine")
    return str(engine) if engine else BUILTIN_ENGINE
