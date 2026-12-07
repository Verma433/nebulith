import hashlib
import secrets
import time
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import delete, select

from nebulith.common.ids import new_id
from nebulith.server.db import ApiTokenRecord, Database, SessionRecord
from nebulith.server.errors import NotFoundError
from nebulith.server.schemas import ApiTokenCreated, ApiTokenIn, ApiTokenOut

SESSION_COOKIE = "__Host-nebulith_session"
CSRF_HEADER = "X-CSRF-Token"
TOKEN_PREFIX = "nbt_"  # noqa: S105
TOUCH_INTERVAL = timedelta(seconds=60)
MAX_TRACKED = 10_000

Clock = Callable[[], datetime]


def _utcnow() -> datetime:
    return datetime.now(UTC)


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class OpenedSession:
    token: str
    csrf_token: str
    expires_at: datetime


@dataclass(frozen=True, slots=True)
class ActiveSession:
    username: str
    csrf_token: str
    expires_at: datetime


class Sessions:
    """Browser sessions and personal API tokens; only hashes of their secrets are stored."""

    def __init__(
        self,
        db: Database,
        *,
        idle: timedelta = timedelta(minutes=30),
        lifetime: timedelta = timedelta(hours=12),
        clock: Clock = _utcnow,
    ) -> None:
        self._db = db
        self._idle = idle
        self._lifetime = lifetime
        self._clock = clock

    async def open(self, username: str, address: str | None) -> OpenedSession:
        token = secrets.token_urlsafe(32)
        csrf = secrets.token_urlsafe(32)
        now = self._clock()
        expires = now + self._lifetime
        async with self._db.session() as session:
            session.add(
                SessionRecord(
                    token_hash=token_hash(token),
                    username=username,
                    csrf_token=csrf,
                    created_at=now,
                    last_seen_at=now,
                    expires_at=expires,
                    address=address,
                )
            )
            await session.commit()
        return OpenedSession(token=token, csrf_token=csrf, expires_at=expires)

    async def resolve(self, token: str) -> ActiveSession | None:
        now = self._clock()
        async with self._db.session() as session:
            record = await session.get(SessionRecord, token_hash(token))
            if record is None:
                return None
            if now >= record.expires_at or now - record.last_seen_at >= self._idle:
                await session.delete(record)
                await session.commit()
                return None
            if now - record.last_seen_at >= TOUCH_INTERVAL:
                record.last_seen_at = now
                await session.commit()
            return ActiveSession(record.username, record.csrf_token, record.expires_at)

    async def close(self, token: str) -> str | None:
        async with self._db.session() as session:
            record = await session.get(SessionRecord, token_hash(token))
            if record is None:
                return None
            await session.delete(record)
            await session.commit()
            return record.username

    async def close_all(self, username: str, *, keep: str | None = None) -> None:
        query = delete(SessionRecord).where(SessionRecord.username == username)
        if keep is not None:
            query = query.where(SessionRecord.token_hash != token_hash(keep))
        async with self._db.session() as session:
            await session.execute(query)
            await session.commit()

    async def purge(self) -> None:
        now = self._clock()
        async with self._db.session() as session:
            await session.execute(
                delete(SessionRecord).where(
                    (SessionRecord.expires_at <= now)
                    | (SessionRecord.last_seen_at <= now - self._idle)
                )
            )
            await session.commit()

    async def create_token(self, username: str, payload: ApiTokenIn) -> ApiTokenCreated:
        token = f"{TOKEN_PREFIX}{secrets.token_urlsafe(32)}"
        now = self._clock()
        record = ApiTokenRecord(
            id=new_id(),
            token_hash=token_hash(token),
            username=username,
            name=payload.name,
            created_at=now,
            expires_at=now + timedelta(days=payload.expires_days) if payload.expires_days else None,
            last_used_at=None,
        )
        async with self._db.session() as session:
            session.add(record)
            await session.commit()
        return ApiTokenCreated.model_validate(_token(record).model_dump() | {"token": token})

    async def tokens(self, username: str) -> list[ApiTokenOut]:
        async with self._db.session() as session:
            records = (
                await session.scalars(
                    select(ApiTokenRecord)
                    .where(ApiTokenRecord.username == username)
                    .order_by(ApiTokenRecord.created_at.desc())
                )
            ).all()
        return [_token(record) for record in records]

    async def revoke_token(self, username: str, token_id: str) -> ApiTokenOut:
        async with self._db.session() as session:
            record = await session.get(ApiTokenRecord, token_id)
            if record is None or record.username != username:
                raise NotFoundError("API token", token_id)
            await session.delete(record)
            await session.commit()
        return _token(record)

    async def token_owner(self, token: str) -> str | None:
        now = self._clock()
        async with self._db.session() as session:
            record = await session.scalar(
                select(ApiTokenRecord).where(ApiTokenRecord.token_hash == token_hash(token))
            )
            if record is None or (record.expires_at is not None and now >= record.expires_at):
                return None
            if record.last_used_at is None or now - record.last_used_at >= TOUCH_INTERVAL:
                record.last_used_at = now
                await session.commit()
            return record.username


class LoginThrottle:
    """Blocks a username or an address after repeated failed logins (ASVS 2.2.1)."""

    def __init__(
        self,
        *,
        per_user: int = 5,
        per_address: int = 20,
        window_seconds: float = 15 * 60,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._limits = {"user": per_user, "address": per_address}
        self._window = window_seconds
        self._clock = clock
        self._failures: defaultdict[tuple[str, str], deque[float]] = defaultdict(deque)

    def blocked(self, username: str, address: str | None) -> bool:
        return any(
            len(self._recent(key)) >= self._limits[key[0]] for key in _keys(username, address)
        )

    def failed(self, username: str, address: str | None) -> None:
        now = self._clock()
        if len(self._failures) > MAX_TRACKED:
            for key in list(self._failures):
                if not self._recent(key):
                    del self._failures[key]
        for key in _keys(username, address):
            self._recent(key).append(now)

    def succeeded(self, username: str) -> None:
        self._failures.pop(("user", username.casefold()), None)

    def _recent(self, key: tuple[str, str]) -> deque[float]:
        failures = self._failures[key]
        horizon = self._clock() - self._window
        while failures and failures[0] <= horizon:
            failures.popleft()
        return failures


def _keys(username: str, address: str | None) -> list[tuple[str, str]]:
    keys = [("user", username.casefold())]
    if address:
        keys.append(("address", address))
    return keys


def _token(record: ApiTokenRecord) -> ApiTokenOut:
    return ApiTokenOut(
        id=record.id,
        name=record.name,
        created_at=record.created_at,
        expires_at=record.expires_at,
        last_used_at=record.last_used_at,
    )
