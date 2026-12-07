import asyncio
import hashlib
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from nebulith.server.db import AuditRecord, Database
from nebulith.server.schemas import AuditEventOut, AuditVerification

GENESIS = "0" * 64
VERIFY_BATCH = 1000
WRITE_ATTEMPTS = 5
ADVISORY_LOCK = 0x6E65_6275_6C69  # "nebuli": serializes writers across processes


class AuditOutcome(StrEnum):
    OK = "ok"
    DENIED = "denied"
    FAILED = "failed"


class AuditLog:
    """Append-only, hash-chained record of who did what (ADR-0019)."""

    def __init__(self, db: Database) -> None:
        self._db = db
        self._lock = asyncio.Lock()

    async def record(
        self,
        actor: str,
        action: str,
        resource: str = "",
        *,
        outcome: AuditOutcome = AuditOutcome.OK,
        address: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        entry = {
            "actor": actor[:64],
            "action": action,
            "resource": resource[:256],
            "outcome": outcome.value,
            "address": address[:64] if address else None,
            "details": _plain(details or {}),
        }
        async with self._lock:
            for attempt in range(WRITE_ATTEMPTS):
                async with self._db.session() as session:
                    try:
                        await self._append(session, entry)
                    except IntegrityError:
                        if attempt == WRITE_ATTEMPTS - 1:
                            raise
                        continue
                    return

    @staticmethod
    async def _append(session: AsyncSession, entry: dict[str, Any]) -> None:
        if session.get_bind().dialect.name == "postgresql":
            await session.execute(
                text("SELECT pg_advisory_xact_lock(:key)"), {"key": ADVISORY_LOCK}
            )
        last = (
            await session.execute(
                select(AuditRecord.seq, AuditRecord.hash).order_by(AuditRecord.seq.desc()).limit(1)
            )
        ).first()
        seq, prev_hash = (last[0] + 1, last[1]) if last else (1, GENESIS)
        record = AuditRecord(seq=seq, ts=datetime.now(UTC), prev_hash=prev_hash, hash="", **entry)
        record.hash = digest(record)
        session.add(record)
        await session.commit()

    async def entries(
        self,
        *,
        actor: str | None = None,
        action: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        before_seq: int | None = None,
        limit: int = 200,
    ) -> list[AuditEventOut]:
        query = select(AuditRecord).order_by(AuditRecord.seq.desc()).limit(limit)
        if actor is not None:
            query = query.where(AuditRecord.actor == actor)
        if action is not None:
            query = query.where(
                AuditRecord.action == action
                if "." in action
                else AuditRecord.action.startswith(f"{action}.")
            )
        if since is not None:
            query = query.where(AuditRecord.ts >= _aware(since))
        if until is not None:
            query = query.where(AuditRecord.ts < _aware(until))
        if before_seq is not None:
            query = query.where(AuditRecord.seq < before_seq)
        async with self._db.session() as session:
            return [_out(record) for record in (await session.scalars(query)).all()]

    async def verify(self) -> AuditVerification:
        expected_prev, expected_seq, checked = GENESIS, 1, 0
        async with self._db.session() as session:
            while True:
                batch: Sequence[AuditRecord] = (
                    await session.scalars(
                        select(AuditRecord)
                        .where(AuditRecord.seq >= expected_seq)
                        .order_by(AuditRecord.seq)
                        .limit(VERIFY_BATCH)
                    )
                ).all()
                if not batch:
                    return AuditVerification(valid=True, entries=checked)
                for record in batch:
                    if (
                        record.seq != expected_seq
                        or record.prev_hash != expected_prev
                        or record.hash != digest(record)
                    ):
                        return AuditVerification(
                            valid=False, entries=checked, broken_at=expected_seq
                        )
                    expected_prev, expected_seq, checked = record.hash, record.seq + 1, checked + 1


def digest(record: AuditRecord) -> str:
    content = {
        "seq": record.seq,
        "ts": record.ts.astimezone(UTC).isoformat(),
        "actor": record.actor,
        "action": record.action,
        "resource": record.resource,
        "outcome": record.outcome,
        "address": record.address,
        "details": record.details,
    }
    payload = json.dumps(content, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(f"{record.prev_hash}{payload}".encode()).hexdigest()


def _aware(moment: datetime) -> datetime:
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


def _plain(details: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(details, default=str))


def _out(record: AuditRecord) -> AuditEventOut:
    return AuditEventOut(
        seq=record.seq,
        ts=record.ts,
        actor=record.actor,
        action=record.action,
        resource=record.resource,
        outcome=record.outcome,
        address=record.address,
        details=record.details,
    )
