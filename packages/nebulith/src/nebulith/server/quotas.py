from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import ColumnElement, and_, delete, func, or_, select, true
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import InstrumentedAttribute

from nebulith.events import RunStatus
from nebulith.server.access import EVERYONE, ForbiddenError
from nebulith.server.accounts import GroupNotFoundError, UserNotFoundError
from nebulith.server.db import (
    Database,
    GpuUsageRecord,
    GroupMemberRecord,
    GroupRecord,
    QuotaRecord,
    RunRecord,
    UserRecord,
)
from nebulith.server.errors import NotFoundError
from nebulith.server.schemas import (
    AccountUsage,
    MemberKind,
    QuotaIn,
    QuotaOut,
    QuotaUsage,
    Usage,
)

LOCAL_LEDGER = ""
_IDLE = [status.value for status in RunStatus if status.terminal or status is RunStatus.PAUSED]

Scope = frozenset[str] | None


class QuotaExceededError(ForbiddenError):
    pass


class QuotaNotFoundError(NotFoundError):
    def __init__(self, kind: MemberKind, name: str) -> None:
        super().__init__(f"{kind.value} quota", name)


@dataclass(frozen=True, slots=True)
class _Applicable:
    quota: QuotaOut
    scope: Scope


class QuotaService:
    """Limits on concurrent runs, monthly GPU hours and storage per user or group (ADR-0025)."""

    def __init__(self, db: Database) -> None:
        self._db = db

    async def list_quotas(self) -> list[QuotaOut]:
        async with self._db.session() as session:
            records = await session.scalars(
                select(QuotaRecord).order_by(QuotaRecord.kind, QuotaRecord.name)
            )
            return [_quota(record) for record in records.all()]

    async def set_quota(self, kind: MemberKind, name: str, payload: QuotaIn) -> QuotaOut:
        async with self._db.session() as session:
            await _ensure_member(session, kind, name)
            record = await session.get(QuotaRecord, (kind.value, name))
            if record is None:
                record = QuotaRecord(kind=kind.value, name=name)
                session.add(record)
            record.max_concurrent_runs = payload.max_concurrent_runs
            record.gpu_hours_per_month = payload.gpu_hours_per_month
            record.storage_bytes = payload.storage_bytes
            record.per_member = payload.per_member and kind is MemberKind.GROUP
            record.updated_at = datetime.now(UTC)
            await session.commit()
            return _quota(record)

    async def remove_quota(self, kind: MemberKind, name: str) -> None:
        async with self._db.session() as session:
            record = await session.get(QuotaRecord, (kind.value, name))
            if record is None:
                raise QuotaNotFoundError(kind, name)
            await session.delete(record)
            await session.commit()

    async def forget(self, kind: MemberKind, name: str) -> None:
        """Drop the quota of a user or group that no longer exists."""
        async with self._db.session() as session:
            await session.execute(
                delete(QuotaRecord).where(QuotaRecord.kind == kind.value, QuotaRecord.name == name)
            )
            await session.commit()

    async def usage(self, username: str, owner: str | None) -> AccountUsage:
        """What a user has used, and how it compares with every quota that applies to them."""
        now = datetime.now(UTC)
        async with self._db.session() as session:
            used = await _used(session, None if owner is None else frozenset({owner}), now)
            quotas: list[QuotaUsage] = []
            if owner is not None:
                for applicable in await _applicable(session, owner):
                    counted = await _used(session, applicable.scope, now)
                    quotas.append(
                        QuotaUsage(
                            quota=applicable.quota,
                            used=counted,
                            exceeded=_exceeded(applicable.quota, counted),
                        )
                    )
        return AccountUsage(username=username, period=period_of(now), used=used, quotas=quotas)

    async def check_submission(self, owner: str | None, *, gpus: bool) -> None:
        """Refuse a new run when the owner has no GPU hours or storage left."""
        reasons = await self._reasons(owner, concurrency=False, gpus=gpus)
        if reasons:
            raise QuotaExceededError(f"{reasons[0]}; the run was not submitted")

    async def hold_reason(self, owner: str | None, *, gpus: bool) -> str | None:
        """Why a waiting run may not start now, or None when its owner's quotas allow it."""
        reasons = await self._reasons(owner, concurrency=True, gpus=gpus, storage=False)
        return reasons[0] if reasons else None

    async def _reasons(
        self, owner: str | None, *, concurrency: bool, gpus: bool, storage: bool = True
    ) -> list[str]:
        if owner is None:
            return []
        now = datetime.now(UTC)
        reasons: list[str] = []
        async with self._db.session() as session:
            for applicable in await _applicable(session, owner):
                used = await _used(session, applicable.scope, now)
                reasons += _exceeded(
                    applicable.quota, used, concurrency=concurrency, gpus=gpus, storage=storage
                )
        return reasons


def period_of(moment: datetime) -> str:
    return f"{moment.year:04d}-{moment.month:02d}"


def month_start(moment: datetime) -> datetime:
    return moment.astimezone(UTC).replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def split_by_month(start: datetime, end: datetime) -> list[tuple[str, float]]:
    """Seconds of an interval in each calendar month (UTC) it spans."""
    parts: list[tuple[str, float]] = []
    cursor = start.astimezone(UTC)
    end = end.astimezone(UTC)
    while cursor < end:
        boundary = _next_month(month_start(cursor))
        stop = min(boundary, end)
        parts.append((period_of(cursor), (stop - cursor).total_seconds()))
        cursor = stop
    return parts


async def close_interval(session: AsyncSession, record: RunRecord, end: datetime) -> None:
    """Move the GPU time of a run's active interval into the monthly ledger."""
    start = record.active_since
    record.active_since = None
    if start is None or not record.gpus:
        return
    owner = record.owner or LOCAL_LEDGER
    for period, seconds in split_by_month(start, end):
        used = record.gpus * seconds
        entry = await session.get(GpuUsageRecord, (owner, period, record.id))
        if entry is None:
            session.add(
                GpuUsageRecord(owner=owner, period=period, run_id=record.id, gpu_seconds=used)
            )
        else:
            entry.gpu_seconds += used
        record.gpu_seconds = (record.gpu_seconds or 0.0) + used


async def _ensure_member(session: AsyncSession, kind: MemberKind, name: str) -> None:
    if kind is MemberKind.USER:
        if await session.get(UserRecord, name) is None:
            raise UserNotFoundError(name)
    elif name != EVERYONE and await session.get(GroupRecord, name) is None:
        raise GroupNotFoundError(name)


async def _applicable(session: AsyncSession, username: str) -> list[_Applicable]:
    groups = {
        *(
            await session.scalars(
                select(GroupMemberRecord.group).where(GroupMemberRecord.username == username)
            )
        ).all(),
        EVERYONE,
    }
    records = await session.scalars(
        select(QuotaRecord)
        .where(
            or_(
                and_(QuotaRecord.kind == MemberKind.USER.value, QuotaRecord.name == username),
                and_(QuotaRecord.kind == MemberKind.GROUP.value, QuotaRecord.name.in_(groups)),
            )
        )
        .order_by(QuotaRecord.kind.desc(), QuotaRecord.name)
    )
    applicable: list[_Applicable] = []
    for record in records.all():
        scope: Scope = frozenset({username})
        if record.kind == MemberKind.GROUP.value and not record.per_member:
            scope = None if record.name == EVERYONE else await _members(session, record.name)
        applicable.append(_Applicable(_quota(record), scope))
    return applicable


async def _members(session: AsyncSession, group: str) -> frozenset[str]:
    members = await session.scalars(
        select(GroupMemberRecord.username).where(GroupMemberRecord.group == group)
    )
    return frozenset(members.all())


async def _used(session: AsyncSession, scope: Scope, now: datetime) -> Usage:
    concurrent = await session.scalar(
        select(func.count(RunRecord.id)).where(
            _owned(RunRecord.owner, scope),
            RunRecord.status.not_in(_IDLE),
            RunRecord.directory.is_not(None),
        )
    )
    ledger = await session.scalar(
        select(func.coalesce(func.sum(GpuUsageRecord.gpu_seconds), 0.0)).where(
            _owned(GpuUsageRecord.owner, scope), GpuUsageRecord.period == period_of(now)
        )
    )
    active = await session.scalars(
        select(RunRecord).where(_owned(RunRecord.owner, scope), RunRecord.active_since.is_not(None))
    )
    live = sum(_live(record, now) for record in active.all())
    storage = await session.scalar(
        select(func.coalesce(func.sum(RunRecord.storage_bytes), 0)).where(
            _owned(RunRecord.owner, scope)
        )
    )
    return Usage(
        concurrent_runs=int(concurrent or 0),
        gpu_hours=(float(ledger or 0.0) + live) / 3600,
        storage_bytes=int(storage or 0),
    )


def _live(record: RunRecord, now: datetime) -> float:
    if record.active_since is None or not record.gpus:
        return 0.0
    since = max(record.active_since, month_start(now))
    return record.gpus * max((now - since).total_seconds(), 0.0)


def _owned(column: InstrumentedAttribute[Any], scope: Scope) -> ColumnElement[bool]:
    return true() if scope is None else column.in_(scope)


def _exceeded(
    quota: QuotaOut,
    used: Usage,
    *,
    concurrency: bool = True,
    gpus: bool = True,
    storage: bool = True,
) -> list[str]:
    label = _label(quota)
    reasons: list[str] = []
    limit = quota.max_concurrent_runs
    if concurrency and limit is not None and used.concurrent_runs >= limit:
        reasons.append(
            f"{label} allows {limit} concurrent runs and {used.concurrent_runs} are running"
        )
    hours = quota.gpu_hours_per_month
    if gpus and hours is not None and used.gpu_hours >= hours:
        reasons.append(
            f"{label} allows {hours:g} GPU hours a month and {used.gpu_hours:.2f} are used"
        )
    space = quota.storage_bytes
    if storage and space is not None and used.storage_bytes >= space:
        reasons.append(
            f"{label} allows {_size(space)} of storage and {_size(used.storage_bytes)} are used"
        )
    return reasons


def _label(quota: QuotaOut) -> str:
    if quota.kind is MemberKind.USER:
        return f"the quota of user {quota.name}"
    each = " for each member" if quota.per_member else ""
    return f"the quota of group {quota.name}{each}"


def _size(count: int) -> str:
    value = float(count)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024:
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TiB"


def _quota(record: QuotaRecord) -> QuotaOut:
    return QuotaOut(
        kind=MemberKind(record.kind),
        name=record.name,
        max_concurrent_runs=record.max_concurrent_runs,
        gpu_hours_per_month=record.gpu_hours_per_month,
        storage_bytes=record.storage_bytes,
        per_member=record.per_member,
        updated_at=record.updated_at,
    )


def _next_month(start: datetime) -> datetime:
    if start.month == 12:
        return start.replace(year=start.year + 1, month=1)
    return start.replace(month=start.month + 1)
