import asyncio
import logging
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from pydantic import TypeAdapter, ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from nebulith.common.ids import new_id
from nebulith.events import Event, EventType, RunState, RunStatus
from nebulith.protocol import Issue, LogTail
from nebulith.server.agents import AgentRejectedError, AgentUnavailableError
from nebulith.server.db import Database, EventRecord, RunRecord
from nebulith.server.hub import EventHub, RunUpdate
from nebulith.server.schemas import RunDetail, RunOut
from nebulith.server.specs import SpecRejectedError, accepted_job
from nebulith.server.targets import TargetNotFoundError, Targets, TargetUnavailableError
from nebulith.spec import dumps_spec

logger = logging.getLogger(__name__)

POLL_WAIT_SECONDS = 20.0
MAX_BACKOFF_SECONDS = 10.0
TERMINAL = [status.value for status in RunStatus if status.terminal]
_ISSUES = TypeAdapter(list[Issue])


class RunNotFoundError(LookupError):
    pass


class RunService:
    def __init__(
        self,
        db: Database,
        targets: Targets,
        hub: EventHub,
        *,
        poll_wait: float = POLL_WAIT_SECONDS,
    ) -> None:
        self._db = db
        self._targets = targets
        self._hub = hub
        self._poll_wait = poll_wait
        self._monitors: dict[str, asyncio.Task[None]] = {}

    async def start(self) -> None:
        async with self._db.session() as session:
            active = await session.scalars(
                select(RunRecord.id).where(RunRecord.status.not_in(TERMINAL))
            )
            for run_id in active.all():
                self._watch(run_id)

    async def stop(self) -> None:
        tasks = list(self._monitors.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def submit(self, spec: dict[str, Any] | str, target: str) -> RunOut:
        job = accepted_job(spec)
        client = self._targets.client(target)
        record = RunRecord(
            id=new_id(),
            name=job.metadata.name,
            target=target,
            spec=dumps_spec(job),
            status=RunStatus.QUEUED.value,
            created_at=datetime.now(UTC),
            last_seq=0,
        )
        async with self._db.session() as session:
            session.add(record)
            await session.commit()

        try:
            accepted = await client.submit(record.id, job.model_dump(mode="json", by_alias=True))
        except AgentRejectedError as exc:
            if exc.status_code >= 500:
                await self._fail(record.id, str(exc))
                raise
            await self._delete(record.id)
            issues = _issues(exc.detail)
            if issues is not None:
                raise SpecRejectedError(issues) from exc
            raise
        except AgentUnavailableError as exc:
            await self._fail(record.id, str(exc))
            raise

        async with self._db.session() as session:
            stored = await self._load(session, record.id)
            stored.status = accepted.state.status.value
            stored.directory = accepted.directory
            await session.commit()
            run = RunOut.of(stored)
        self._watch(record.id)
        return run

    async def list_runs(self) -> list[RunOut]:
        async with self._db.session() as session:
            records = await session.scalars(select(RunRecord).order_by(RunRecord.created_at.desc()))
            return [RunOut.of(record) for record in records.all()]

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
        await self._targets.client(run.target).cancel(run_id)
        return await self.get(run_id)

    async def logs(self, run_id: str, tail_bytes: int) -> LogTail:
        run = await self.get(run_id)
        return await self._targets.client(run.target).logs(run_id, tail_bytes)

    def _watch(self, run_id: str) -> None:
        if run_id in self._monitors:
            return
        task = asyncio.create_task(self._monitor(run_id), name=f"monitor-{run_id}")
        self._monitors[run_id] = task
        task.add_done_callback(lambda done: self._finished(run_id, done))

    def _finished(self, run_id: str, task: asyncio.Task[None]) -> None:
        self._monitors.pop(run_id, None)
        if not task.cancelled() and (error := task.exception()) is not None:
            logger.error("monitor for run %s stopped", run_id, exc_info=error)

    async def _monitor(self, run_id: str) -> None:
        delay = 1.0
        while True:
            run = await self.get(run_id)
            if run.status.terminal:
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
            state = _state(record).apply_all(fresh)
            session.add_all(_event_record(run_id, event) for event in fresh)
            _store_state(record, state)
            await session.commit()
            update = RunUpdate(run=RunOut.of(record), events=fresh)
        self._hub.publish(update)

    async def _fail(self, run_id: str, message: str) -> None:
        async with self._db.session() as session:
            record = await self._load(session, run_id)
            record.status = RunStatus.FAILED.value
            record.error = message
            record.finished_at = datetime.now(UTC)
            await session.commit()
            update = RunUpdate(run=RunOut.of(record), events=[])
        self._hub.publish(update)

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
